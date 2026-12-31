# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contract checks for particle block preconditioners of the Monolithic PCG (a helper module, not a test file).

Every particle block preconditioner (``preconditioner_api``) must pass these on an assembled system:

- M^-1 reads only the particle rows of r and is symmetric positive definite on them
  (``assert_symmetric_positive_definite``); an application writes only the particle rows of z
  (``assert_particle_rows_only``, which needs a system with other rows) and does not depend on their
  previous content (``assert_independent_of_initial_z``); it is linear (``assert_linear``);
- the masked application changes nothing while the solve is disabled, equals the unmasked one while it is
  enabled (``assert_respects_mask``) and raises the error flag to ``NONFINITE_ITERATION`` on a non-finite
  result (``assert_flags_nonfinite``);
- two applications, and two factorizations, of the same input are bit-identical (``assert_repeatable``,
  ``assert_factor_repeatable``); on CUDA the captured factorization (the actor factors with the particle
  factor, as the solver's factor graph holds them) replays to the eager result, also after the assembled
  values changed, and a captured application replays to the eager result, also after its input and the
  regularization changed (``assert_graph_matches_eager``);
- a particle block that is not positive definite fails the factorization with ``NON_POSITIVE_PIVOT``, and the
  workspace then refuses to apply the preconditioner instead of falling back (``assert_reports_factor_failure``);
- on the same assembled system an FP32 application agrees with the FP64 one to the rounding of FP32
  (``assert_precisions_agree``, which takes one workspace of each precision with the same matrix pattern).

A check takes a linear workspace whose actor factors are current, so the preconditioner is the one built from
its ``preconditioner`` option (``workspace._particle_preconditioner``). The mixed system of
``test_monolithic_linear_assembly._ready_system`` has articulation rows before the particle rows but no tet
topology, so a method that prepares tables from it (``prepare``) is checked on a solver's workspace
(``current_workspace``); a pure tet solver has particle rows only.
"""

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import pcg_production as production
from newton._src.solvers.monolithic.linear_types import MonolithicLinearStatus
from newton._src.solvers.monolithic.segment_graph import capture_graph

NONFINITE = int(MonolithicLinearStatus.NONFINITE_ITERATION.value)
"""The error code of a non-finite application, which the production PCG reports as a non-finite solve."""


@wp.kernel
def _disable(state: wp.array[production._DeviceResult]):
    s = state[0]
    s.enabled = 0
    state[0] = s


def current_workspace(solver):
    """The linear workspace of ``solver`` after a step, refactored at its last assembly and regularization."""
    workspace = solver._linear
    refactor(workspace)
    return workspace


def refactor(workspace, regularization=None):
    """Factor the workspace again at its current assembly, with ``regularization`` when given."""
    if regularization is not None:
        status = workspace.set_regularization(regularization, generation=workspace._generation)
        if status.name != "SUCCESS":
            raise AssertionError(f"Regularization {regularization} was refused: {status.name}")
    status = workspace.factor_actor_preconditioner(generation=workspace._generation, pivot_tolerance=0.0)
    if status.name != "SUCCESS" or not workspace._factor_is_current():
        raise AssertionError(f"The current assembly cannot be refactored: {status.name}")


def particle_rows(workspace):
    """Scalar rows of the dynamic particles."""
    start = workspace.layout.x_scalar_offset
    return np.arange(start, start + 3 * workspace.layout.dynamic_particle_count)


def other_rows(workspace):
    """Scalar rows that belong to the actor blocks, not to the dynamic particles."""
    return np.setdiff1d(np.arange(workspace.layout.scalar_dof_count), particle_rows(workspace))


def device_state(device, *, enabled):
    """A production PCG state packet as a solve has it: running and enabled, or running after the solve was
    disabled (a converged or failed solve keeps launching its remaining slots); the error flag clear."""
    state = wp.zeros(1, dtype=production._DeviceResult, device=device)
    error = wp.zeros(1, dtype=int, device=device)
    scalars = wp.zeros(3, dtype=float, device=device)
    wp.launch(production._initialize_state, 1, [state, error, scalars, 1], device=device)
    if not enabled:
        wp.launch(_disable, 1, [state], device=device)
    return state, error


def apply(workspace, r, *, enabled=None, initial=None):
    """Host copy of ``z`` and the error flag after one application; unmasked when ``enabled`` is None."""
    vector = wp.array(np.asarray(r, dtype=workspace._native), dtype=workspace.dtype, device=workspace.device)
    z = wp.array(
        np.zeros(vector.size, dtype=workspace._native) if initial is None else np.asarray(initial, workspace._native),
        dtype=workspace.dtype,
        device=workspace.device,
    )
    if enabled is None:
        workspace._particle_preconditioner.apply(vector, z)
        return z.numpy(), 0
    state, error = device_state(workspace.device, enabled=enabled)
    workspace._particle_preconditioner.apply(vector, z, state=state, error=error)
    return z.numpy(), int(error.numpy()[0])


def dense_inverse(workspace):
    """The particle rows of M^-1 applied to every unit vector: an FP64 host matrix of shape (particle rows, n)."""
    rows = particle_rows(workspace)
    n = workspace.layout.scalar_dof_count
    columns = []
    for column in range(n):
        unit = np.zeros(n)
        unit[column] = 1.0
        columns.append(apply(workspace, unit)[0][rows].astype(np.float64))
    return np.column_stack(columns)


def assert_symmetric_positive_definite(test, workspace, *, rtol):
    """M^-1 reads only the particle rows of r (every other column is exactly zero) and is symmetric to ``rtol``
    of its largest entry on them, with eigenvalues above the rounding of the largest one."""
    rows = particle_rows(workspace)
    inverse = dense_inverse(workspace)
    others = other_rows(workspace)
    if others.size:
        test.assertEqual(
            np.count_nonzero(inverse[:, others]), 0, "M^-1 maps a non-particle row of r into the particle rows"
        )
    block = inverse[:, rows]
    scale = np.abs(block).max()
    test.assertGreater(scale, 0.0)
    np.testing.assert_allclose(block, block.T, rtol=0, atol=rtol * scale)
    eigenvalues = np.linalg.eigvalsh(0.5 * (block + block.T))
    floor = len(rows) * np.finfo(workspace._native).eps * eigenvalues.max()
    test.assertGreater(eigenvalues.min(), floor, f"M^-1 has an eigenvalue {eigenvalues.min()} at or below {floor}")
    return block


def assert_particle_rows_only(test, workspace, r):
    """An application writes the particle rows and leaves every other row of z as it was."""
    others = other_rows(workspace)
    test.assertGreater(others.size, 0, "the check needs a system with non-particle rows")
    rows = particle_rows(workspace)
    sentinel = np.full(len(r), 7.0)
    for enabled in (None, True):
        z, _ = apply(workspace, r, enabled=enabled, initial=sentinel)
        np.testing.assert_array_equal(z[others], sentinel[others].astype(z.dtype))
        test.assertFalse(np.array_equal(z[rows], sentinel[rows].astype(z.dtype)))


def assert_independent_of_initial_z(test, workspace, r):
    """The particle rows of z do not depend on what z held before, masked or not."""
    rows = particle_rows(workspace)
    sentinel = np.random.default_rng(3).normal(size=len(r))
    for enabled in (None, True):
        clean, _ = apply(workspace, r, enabled=enabled)
        dirty, _ = apply(workspace, r, enabled=enabled, initial=sentinel)
        np.testing.assert_array_equal(dirty[rows], clean[rows])


def assert_linear(test, workspace, r, *, rtol):
    """M^-1 (a r + b s) equals a M^-1 r + b M^-1 s to ``rtol`` of the result's largest entry."""
    rows = particle_rows(workspace)
    s = np.random.default_rng(5).normal(size=len(r))
    a, b = 1.75, -0.5
    combined = apply(workspace, a * np.asarray(r, dtype=np.float64) + b * s)[0][rows].astype(np.float64)
    separate = a * apply(workspace, r)[0][rows].astype(np.float64) + b * apply(workspace, s)[0][rows].astype(np.float64)
    np.testing.assert_allclose(combined, separate, rtol=0, atol=rtol * np.abs(separate).max())


def assert_respects_mask(test, workspace, r):
    """Disabled: z and the error flag stay untouched. Enabled: z equals the unmasked application bit for bit."""
    sentinel = np.full(len(r), 7.0)
    disabled, error = apply(workspace, r, enabled=False, initial=sentinel)
    np.testing.assert_array_equal(disabled, sentinel.astype(disabled.dtype))
    test.assertEqual(error, 0)
    enabled, error = apply(workspace, r, enabled=True)
    unmasked, _ = apply(workspace, r)
    rows = particle_rows(workspace)
    np.testing.assert_array_equal(enabled[rows], unmasked[rows])
    test.assertEqual(error, 0)


def assert_flags_nonfinite(test, workspace, r):
    """A non-finite particle entry of r raises the error flag while the solve is enabled, not while disabled."""
    bad = np.array(r, dtype=np.float64)
    bad[particle_rows(workspace)[0]] = np.nan
    test.assertEqual(apply(workspace, bad, enabled=True)[1], NONFINITE, "a non-finite result did not flag NONFINITE")
    test.assertEqual(apply(workspace, bad, enabled=False)[1], 0)


def assert_repeatable(test, workspace, r):
    """Two applications of the same input are bit-identical, masked and unmasked."""
    for enabled in (None, True):
        np.testing.assert_array_equal(apply(workspace, r, enabled=enabled)[0], apply(workspace, r, enabled=enabled)[0])


def _owned(workspace):
    return [np.array(buffer.numpy(), copy=True) for buffer in workspace._particle_preconditioner.buffers()]


def assert_factor_repeatable(test, workspace, r):
    """Factoring the same assembly again gives the same owned buffers and applications bit for bit."""
    before, z = _owned(workspace), apply(workspace, r)[0]
    refactor(workspace)
    for left, right in zip(before, _owned(workspace), strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(apply(workspace, r)[0], z)


def _assert_owned_equal(left, right):
    for a, b in zip(left, right, strict=True):
        np.testing.assert_array_equal(a, b)


def assert_graph_matches_eager(test, workspace, r):
    """On CUDA: the captured factorization replays to the eager one, also after the assembled values changed (the
    solver replays its factor graph after every assembly); a captured masked application replays to the eager
    result, also after its input and the regularization (so every factor) changed."""
    device = workspace.device
    if not device.is_cuda:
        return
    particle = workspace._particle_preconditioner
    eager_owned, eager = _owned(workspace), apply(workspace, r, enabled=True)[0]  # Also loads every kernel module.
    with capture_graph(device=device) as factor_graph:
        workspace._factor_actor_device(0.0)
    wp.capture_launch(factor_graph.graph)
    test.assertEqual(int(workspace._status.numpy()[0]), 0)
    _assert_owned_equal(eager_owned, _owned(workspace))
    np.testing.assert_array_equal(apply(workspace, r, enabled=True)[0], eager)
    native = workspace._native
    vector = wp.array(np.asarray(r, dtype=native), dtype=workspace.dtype, device=device)
    z = wp.zeros_like(vector)
    state, error = device_state(device, enabled=True)
    with capture_graph(device=device) as apply_graph:
        particle.apply(vector, z, state=state, error=error)
    wp.capture_launch(apply_graph.graph)
    np.testing.assert_array_equal(z.numpy(), eager)
    values = workspace.k_global_scalar_bsr.values
    saved, regularization = values.numpy().copy(), workspace._lambda
    try:
        # A new assembly under the same factor graph.
        values.assign(saved * 1.5)
        wp.capture_launch(factor_graph.graph)
        test.assertEqual(int(workspace._status.numpy()[0]), 0)
        replayed_owned, replayed = _owned(workspace), apply(workspace, r, enabled=True)[0]
        test.assertFalse(np.array_equal(replayed, eager), "the new assembly left the application unchanged")
        refactor(workspace)
        _assert_owned_equal(replayed_owned, _owned(workspace))
        np.testing.assert_array_equal(apply(workspace, r, enabled=True)[0], replayed)
        values.assign(saved)
        # New input and new factors under the same application graph.
        other = np.random.default_rng(11).normal(size=len(r))
        refactor(workspace, regularization + 0.5)
        expected, _ = apply(workspace, other, enabled=True)
        vector.assign(np.asarray(other, dtype=native))
        z.zero_()
        scalars = wp.zeros(3, dtype=float, device=device)
        wp.launch(production._initialize_state, 1, [state, error, scalars, 1], device=device)
        wp.capture_launch(apply_graph.graph)
        np.testing.assert_array_equal(z.numpy(), expected)
    finally:
        values.assign(saved)
        refactor(workspace, regularization)


def _diagonal_entry(workspace, row):
    matrix = workspace.k_global_scalar_bsr
    offsets, columns = matrix.offsets.numpy(), matrix.columns.numpy()
    hits = np.flatnonzero(columns[offsets[row] : offsets[row + 1]] == row)
    if hits.size != 1:
        raise AssertionError(f"row {row} has no diagonal entry")
    return int(offsets[row] + hits[0])


def assert_reports_factor_failure(test, workspace):
    """A first particle row with a negative diagonal fails the unregularized factorization with
    ``NON_POSITIVE_PIVOT``; the workspace then refuses to apply the actor preconditioner (no fallback). The report
    does not depend on the factor history: it is the same when the particle Cholesky factors are still the zeros of a
    new workspace, as for a pivot that never factored (P10d PR4 review 1)."""
    values = workspace.k_global_scalar_bsr.values
    saved, regularization = values.numpy().copy(), workspace._lambda
    factors = workspace._x_cholesky
    saved_factors = factors.numpy().copy()
    entry = _diagonal_entry(workspace, int(particle_rows(workspace)[0]))
    try:
        broken = saved.copy()
        broken[entry] = -1.0 - abs(float(saved[entry]))
        values.assign(broken)
        test.assertEqual(
            workspace.set_regularization(0.0, generation=workspace._generation).name, "SUCCESS", "lambda = 0 refused"
        )
        for history in ("factored", "never factored"):
            if history == "never factored":
                factors.zero_()
            status = workspace.factor_actor_preconditioner(generation=workspace._generation, pivot_tolerance=0.0)
            test.assertEqual(
                status, MonolithicLinearStatus.NON_POSITIVE_PIVOT, f"a non-positive pivot was not reported ({history})"
            )
            test.assertFalse(workspace._factor_is_current())
            x = wp.zeros(workspace.layout.scalar_dof_count, dtype=workspace.dtype, device=workspace.device)
            with test.assertRaisesRegex(ValueError, "refactored"):
                workspace.preconditioner.matvec(x, x, x, 1.0, 0.0)
    finally:
        values.assign(saved)
        factors.assign(saved_factors)
        refactor(workspace, regularization)


def assert_precisions_agree(test, single, double, r, *, rtol):
    """On the same system, the FP32 application agrees with the FP64 one to ``rtol`` of its largest entry. The FP64
    workspace's matrix, scaling and regularization are copied into the FP32 one (same layout and matrix pattern),
    which is refactored; its own values are restored afterwards."""
    test.assertEqual((single.dtype, double.dtype), (wp.float32, wp.float64))
    test.assertEqual(single.layout, double.layout)
    left, right = single.k_global_scalar_bsr, double.k_global_scalar_bsr
    for name in ("offsets", "columns"):
        end = int(right.offsets.numpy()[-1])
        np.testing.assert_array_equal(
            getattr(left, name).numpy()[: end if name == "columns" else None],
            getattr(right, name).numpy()[: end if name == "columns" else None],
            err_msg="the two workspaces hold different matrix patterns",
        )
    saved_values, saved_scale, regularization = left.values.numpy().copy(), single.scale.numpy().copy(), single._lambda
    try:
        left.values.assign(right.values.numpy().astype(np.float32))
        single.scale.assign(double.scale.numpy().astype(np.float32))
        refactor(single, double._lambda)
        rows = particle_rows(double)
        expected = apply(double, r)[0][rows]
        result = apply(single, r)[0][rows].astype(np.float64)
        np.testing.assert_allclose(result, expected, rtol=0, atol=rtol * np.abs(expected).max())
    finally:
        left.values.assign(saved_values)
        single.scale.assign(saved_scale)
        refactor(single, regularization)
