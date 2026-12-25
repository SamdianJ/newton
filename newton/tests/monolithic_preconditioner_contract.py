# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contract checks for particle block preconditioners of the Monolithic PCG (a helper module, not a test file).

Every particle block preconditioner (``preconditioner_api``) must pass these on a small assembled system:

- M^-1 is symmetric positive definite on the particle rows and leaves every other row to the actor blocks;
- the masked application changes nothing while the solve is disabled and equals the unmasked one while it is
  enabled;
- two applications of the same input are bit-identical, and a CUDA graph replay equals the eager launch.

A check takes a linear workspace whose actor factors are current, so the preconditioner is the one a solver
built from its ``preconditioner`` option (``workspace._particle_preconditioner``).
"""

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import pcg_production as production


def current_workspace(solver):
    """The linear workspace of ``solver`` after a step, refactored at its last assembly and regularization."""
    workspace = solver._linear
    status = workspace.factor_actor_preconditioner(generation=workspace._generation, pivot_tolerance=0.0)
    if status.name != "SUCCESS" or not workspace._factor_is_current():
        raise AssertionError(f"The last assembly of the solver cannot be refactored: {status.name}")
    return workspace


def particle_rows(workspace):
    """Scalar rows of the dynamic particles."""
    start = workspace.layout.x_scalar_offset
    return np.arange(start, start + 3 * workspace.layout.dynamic_particle_count)


def device_state(device, *, enabled):
    """A production PCG state packet with the solve enabled or disabled, and a clear error flag."""
    state = wp.zeros(1, dtype=production._DeviceResult, device=device)
    error = wp.zeros(1, dtype=int, device=device)
    if enabled:
        scalars = wp.zeros(3, dtype=float, device=device)
        wp.launch(production._initialize_state, 1, [state, error, scalars, 1], device=device)
    return state, error


def apply(workspace, r, *, enabled=None, initial=None):
    """Host copy of ``z`` after one application; unmasked when ``enabled`` is None."""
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
    """M^-1 restricted to the particle rows, column by column from unit vectors (FP64 host copy)."""
    rows = particle_rows(workspace)
    n = workspace.layout.scalar_dof_count
    columns = []
    for row in rows:
        unit = np.zeros(n)
        unit[row] = 1.0
        columns.append(apply(workspace, unit)[0][rows].astype(np.float64))
    return np.column_stack(columns)


def assert_symmetric_positive_definite(test, workspace, *, rtol):
    """M^-1 on the particle rows is symmetric to ``rtol`` of its largest entry and has positive eigenvalues."""
    inverse = dense_inverse(workspace)
    scale = np.abs(inverse).max()
    test.assertGreater(scale, 0.0)
    np.testing.assert_allclose(inverse, inverse.T, rtol=0, atol=rtol * scale)
    eigenvalues = np.linalg.eigvalsh(0.5 * (inverse + inverse.T))
    test.assertGreater(eigenvalues.min(), 0.0, f"M^-1 has a nonpositive eigenvalue {eigenvalues.min()}")
    return inverse


def assert_particle_rows_only(test, workspace, r):
    """An application writes the particle rows and leaves every other row of z as it was."""
    rows = particle_rows(workspace)
    others = np.setdiff1d(np.arange(len(r)), rows)
    sentinel = np.full(len(r), 7.0)
    z, _ = apply(workspace, r, initial=sentinel)
    np.testing.assert_array_equal(z[others], sentinel[others].astype(z.dtype))
    test.assertFalse(np.array_equal(z[rows], sentinel[rows].astype(z.dtype)))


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


def assert_repeatable(test, workspace, r):
    """Two applications of the same input are bit-identical, masked and unmasked."""
    for enabled in (None, True):
        np.testing.assert_array_equal(apply(workspace, r, enabled=enabled)[0], apply(workspace, r, enabled=enabled)[0])


def assert_graph_matches_eager(test, workspace, r):
    """On CUDA, a captured masked application replays to the eager result bit for bit."""
    device = workspace.device
    if not device.is_cuda:
        return
    eager, _ = apply(workspace, r, enabled=True)  # Also loads every kernel module before the capture.
    vector = wp.array(np.asarray(r, dtype=workspace._native), dtype=workspace.dtype, device=device)
    z = wp.zeros_like(vector)
    state, error = device_state(device, enabled=True)
    with wp.ScopedCapture(device=device) as capture:
        workspace._particle_preconditioner.apply(vector, z, state=state, error=error)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(z.numpy(), eager)
