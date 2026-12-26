# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``"chebyshev"`` particle preconditioner: a Chebyshev polynomial of the block Jacobi preconditioned tet-mesh block.

These tests check the option, the positivity of the odd polynomials (and the sign change that rules out even ones), the
neighbor lists, the device coefficients against the host recurrence, the eigenvalue estimate against the dense
lambda_max, the application against a dense NumPy Chebyshev in both precisions and degrees, the contract of
``monolithic_preconditioner_contract`` on a twisting beam and on a solver-built mixed scene, definiteness under an
underestimated lambda_max and on an indefinite mesh block, the factor failures of a non-finite coupling or estimate,
the regularization ladder, checkpoints across methods, the storage bindings and solver runs that repeat and replay.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import preconditioner_api as api
from newton._src.solvers.monolithic import tet_chebyshev_preconditioner as cheb
from newton._src.solvers.monolithic import tet_sgs_preconditioner as sgs
from newton._src.solvers.monolithic.linear_types import MonolithicLinearStatus
from newton.tests import monolithic_preconditioner_contract as contract
from newton.tests import test_monolithic_linear_assembly as fixtures
from newton.tests.test_monolithic_linear_preconditioner_interface import (
    PRECISION_AGREEMENT,
    _meets_the_contract,
    _residual,
)
from newton.tests.test_monolithic_linear_preconditioner_sgs import FAN_RING, _beam, _fan, _frames, _mixed
from newton.tests.unittest_utils import add_function_test, get_test_devices

PRECISIONS = ("fp64", "fp32")
DEGREES = cheb.DEGREES
REFERENCE = {"fp64": 1e-12, "fp32": 2e-5}
"""Application against the dense FP64 Chebyshev with the same coefficients, relative to its largest entry."""
COEFFICIENTS = {"fp64": 1e-13, "fp32": 1e-6}
"""Device coefficients against the host recurrence of the same lmax, relative."""


def _option(degree):
    return {"method": "chebyshev", "degree": degree}


def _stepped_beam(device, precision, degree):
    beam = _beam(device, precision, _option(degree))
    stats = beam.step()
    if not stats.converged:
        raise AssertionError(f"the beam did not converge: {stats.status}")
    return beam


def _polynomial(mu, coefficients, degree):
    """p(mu) of the recurrence with the given coefficients, D = 1 (elementwise over mu)."""
    x = coefficients[0] * np.ones_like(mu)
    d, residual = x.copy(), np.ones_like(mu)
    for j in range(1, degree):
        residual = residual - mu * d
        d = coefficients[2 * j] * d + coefficients[2 * j + 1] * residual
        x = x + d
    return x


def _dense(workspace):
    """The particle rows of Khat restricted to the diagonal and mesh-neighbor blocks (FP64), and its block diagonal."""
    particle = workspace._particle_preconditioner
    starts, neighbors = particle.starts.numpy(), particle.neighbors.numpy()
    oracle = workspace.densify_for_test(generation=workspace._generation)
    rows = contract.particle_rows(workspace)
    a = oracle.scaled_matrix[np.ix_(rows, rows)]
    diagonal, mesh = np.zeros_like(a), np.zeros_like(a)
    for i in range(len(starts) - 1):
        block = slice(3 * i, 3 * i + 3)
        diagonal[block, block] = mesh[block, block] = a[block, block]
        for j in neighbors[starts[i] : starts[i + 1]]:
            mesh[block, 3 * j : 3 * j + 3] = a[block, 3 * j : 3 * j + 3]
    return mesh, diagonal


def _dense_chebyshev(workspace, r):
    """The dense FP64 Chebyshev application with the coefficients of the device's lmax."""
    particle = workspace._particle_preconditioner
    mesh, diagonal = _dense(workspace)
    inverse = np.linalg.inv(diagonal)
    c = cheb.coefficients_reference(particle.lmax, particle.degree)
    rp = np.asarray(r, dtype=np.float64)[contract.particle_rows(workspace)]
    x = c[0] * (inverse @ rp)
    d, residual = x.copy(), rp.copy()
    for j in range(1, particle.degree):
        residual = residual - mesh @ d
        d = c[2 * j] * d + c[2 * j + 1] * (inverse @ residual)
        x = x + d
    return x


def _lambda_max(workspace):
    """The largest eigenvalue of D^-1 A of the dense mesh block (FP64)."""
    mesh, diagonal = _dense(workspace)
    root = np.linalg.inv(np.linalg.cholesky(diagonal))
    return float(np.linalg.eigvalsh(root @ mesh @ root.T).max())


def _set_lmax(workspace, lmax):
    """Overwrite the device coefficients with those of ``lmax``, as the factor would write them."""
    particle = workspace._particle_preconditioner
    particle.coefficients.assign(cheb.coefficients_reference(lmax, particle.degree).astype(workspace._native))


class TestTetChebyshevPreconditioner(unittest.TestCase):
    def test_option(self):
        """``degree`` defaults to 5 and accepts 3 or 5; even and other values name the bad input."""
        self.assertEqual(api.parse_preconditioner("chebyshev").as_dict(), {"method": "chebyshev", "degree": 5})
        self.assertEqual(api.parse_preconditioner(_option(3)).as_dict(), {"method": "chebyshev", "degree": 3})
        self.assertEqual(
            api.parse_preconditioner({"method": "chebyshev", "degree": np.int64(3)}).parameters, (("degree", 3),)
        )
        for degree in (4, 2, 1, 7, True, 5.0, "5"):
            with self.subTest(degree=degree):
                with self.assertRaisesRegex(
                    ValueError, rf"chebyshev degree must be one of \(3, 5\) \(odd, .*\), not {degree!r}"
                ):
                    api.parse_preconditioner({"method": "chebyshev", "degree": degree})
        with self.assertRaisesRegex(
            ValueError, r"Unknown chebyshev preconditioner keys \['kappa'\]; allowed keys: degree"
        ):
            api.parse_preconditioner({"method": "chebyshev", "kappa": 30.0})

    def test_scene_checks(self):
        """Chebyshev acts on the dynamic tet particles of one world."""
        option = api.parse_preconditioner("chebyshev")
        api.check_scene(option, dynamic_particle_count=8, world_count=1)
        with self.assertRaisesRegex(ValueError, "The chebyshev preconditioner acts on dynamic tet particles"):
            api.check_scene(option, dynamic_particle_count=0, world_count=1)
        with self.assertRaisesRegex(ValueError, "The chebyshev preconditioner supports one world"):
            api.check_scene(option, dynamic_particle_count=8, world_count=2)

    def test_odd_polynomials_stay_positive(self):
        """p(mu) > 0 for every mu, negative and far above lmax, for the odd degrees; an even degree changes sign at
        mu = lmax (1 + 1 / KAPPA), which is why it is not offered."""
        lmax = 2.0
        mu = np.concatenate([np.linspace(-10.0, 0.0, 1001), np.geomspace(1e-9, 200.0, 4001)])
        for degree in (*DEGREES, 4):
            with self.subTest(degree=degree):
                p = _polynomial(mu, cheb.coefficients_reference(lmax, degree), degree)
                # The recurrence is the Chebyshev residual polynomial, against numpy's T_k (an independent oracle).
                lmin = lmax / cheb.KAPPA
                theta, delta = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
                t_k = [0.0] * degree + [1.0]
                residual = np.polynomial.chebyshev.chebval((theta - mu) / delta, t_k) / np.polynomial.chebyshev.chebval(
                    theta / delta, t_k
                )
                np.testing.assert_allclose(1.0 - mu * p, residual, rtol=1e-10, atol=1e-12)
                if degree % 2:
                    self.assertGreater(p.min(), 0.0)
                else:
                    edge = lmax * (1.0 + 1.0 / cheb.KAPPA)
                    self.assertTrue(np.all(p[mu < 0.999 * edge] > 0.0))
                    self.assertTrue(np.all(p[mu > 1.001 * edge] < 0.0))

    def test_a_bare_workspace_is_refused(self):
        """Without the solver's tet topology the preconditioner refuses to factor rather than act as another
        method."""
        with self.assertRaisesRegex(ValueError, "The chebyshev preconditioner has no tet topology"):
            fixtures._ready_system("cpu", heterogeneous=True, preconditioner="chebyshev")


def test_neighbor_lists_follow_the_mesh(test, device):
    """Every particle lists its mesh neighbors among the dynamic particles once, sorted, without itself."""
    for name, solver in (
        ("beam", _stepped_beam(device, "fp32", 3).solver),
        ("mixed", _mixed(device, "fp32", "chebyshev")),
    ):
        with test.subTest(scene=name):
            particle = solver._linear._particle_preconditioner
            count = solver._linear.layout.dynamic_particle_count
            offsets, neighbors = sgs.mesh_adjacency(
                solver.model.tet_indices.numpy().reshape(-1, 4), solver._particle_mapping.numpy(), count
            )
            np.testing.assert_array_equal(particle.starts.numpy(), offsets)
            np.testing.assert_array_equal(particle.neighbors.numpy(), neighbors)
            np.testing.assert_array_equal(particle.order.numpy(), np.arange(count))
            test.assertGreater(len(neighbors), 0)
            for i in range(count):
                row = neighbors[offsets[i] : offsets[i + 1]]
                test.assertTrue(np.all(np.diff(row) > 0))
                test.assertNotIn(i, row)


def test_estimate_and_coefficients(test, device):
    """lmax is SAFETY times the last power-step norm and covers the dense lambda_max of D^-1 A on the beam and the
    fan, within 10 %; the device coefficients equal the host recurrence for that lmax."""
    for precision in PRECISIONS:
        for scene in ("beam", "fan"):
            with test.subTest(precision=precision, scene=scene):
                if scene == "fan":
                    workspace = contract.current_workspace(_fan(device, precision, _option(5)))
                else:
                    workspace = contract.current_workspace(_stepped_beam(device, precision, 5).solver)
                particle = workspace._particle_preconditioner
                norms = particle.norms.numpy().astype(np.float64)
                lmax = particle.lmax
                np.testing.assert_allclose(lmax, cheb.SAFETY * norms[cheb.POWER_STEPS], rtol=COEFFICIENTS[precision])
                test.assertAlmostEqual(norms[0], 1.0, delta=100 * np.finfo(workspace._native).eps)
                true = _lambda_max(workspace)
                test.assertGreaterEqual(lmax, true)
                test.assertLess(lmax, 1.1 * true)
                np.testing.assert_allclose(
                    particle.coefficients.numpy(),
                    cheb.coefficients_reference(lmax, particle.degree),
                    rtol=COEFFICIENTS[precision],
                )


def test_application_matches_the_dense_chebyshev(test, device):
    """Degrees 3 and 5 equal the dense FP64 Chebyshev of the assembled mesh block with the device's coefficients, in
    both precisions: on the beam, on the beam with lambda > 0 (lambda enters D only), and on the fan mesh, whose center
    has more neighbors than a CUDA warp has lanes. Masked and unmasked applications agree bit for bit."""
    for precision in PRECISIONS:
        for degree in DEGREES:
            beam = contract.current_workspace(_stepped_beam(device, precision, degree).solver)
            for scene in ("beam", "beam-lambda", "fan"):
                with test.subTest(precision=precision, degree=degree, scene=scene):
                    if scene == "fan":
                        workspace = contract.current_workspace(_fan(device, precision, _option(degree)))
                        test.assertEqual(np.diff(workspace._particle_preconditioner.starts.numpy()).max(), FAN_RING + 2)
                    else:
                        workspace = beam
                    regularization = workspace._lambda
                    r = _residual(workspace)
                    rows = contract.particle_rows(workspace)
                    try:
                        if scene == "beam-lambda":
                            unregularized = contract.apply(workspace, r)[0]
                            contract.refactor(workspace, regularization + 0.5)
                        expected = _dense_chebyshev(workspace, r)
                        z = contract.apply(workspace, r)[0][rows].astype(np.float64)
                        atol = REFERENCE[precision] * np.abs(expected).max()
                        np.testing.assert_allclose(z, expected, rtol=0, atol=atol)
                        if scene == "beam-lambda":
                            test.assertFalse(np.allclose(unregularized[rows], z))
                        masked, error = contract.apply(workspace, r, enabled=True)
                        np.testing.assert_array_equal(masked[rows], z.astype(masked.dtype))
                        test.assertEqual(error, 0)
                    finally:
                        contract.refactor(workspace, regularization)


def test_chebyshev_meets_the_contract(test, device):
    """Chebyshev passes the contract on the beam (particle rows only) in both precisions and degrees and on the mixed
    scene, where other actor rows surround the tet rows; FP32 agrees with FP64 on the beam's FP64 system."""
    for degree in DEGREES:
        pair = {}
        for precision in PRECISIONS:
            with test.subTest(scene="beam", precision=precision, degree=degree):
                pair[precision] = contract.current_workspace(_stepped_beam(device, precision, degree).solver)
                _meets_the_contract(test, pair[precision], precision, mixed=False)
        with test.subTest(scene="beam", check="precision", degree=degree):
            contract.assert_precisions_agree(
                test, pair["fp32"], pair["fp64"], _residual(pair["fp64"]), rtol=PRECISION_AGREEMENT
            )
    for precision in PRECISIONS:
        with test.subTest(scene="mixed", precision=precision):
            workspace = contract.current_workspace(_mixed(device, precision, _option(5)))
            _meets_the_contract(test, workspace, precision, mixed=True)


def test_definite_under_an_underestimate_and_an_indefinite_block(test, device):
    """With lmax a quarter of the dense lambda_max, and with the neighbor couplings scaled until the mesh block is
    indefinite (1.5 times the smallest such factor), both degrees stay positive definite: the dense M^-1 of the
    applications has positive eigenvalues and r^T z > 0 for the extreme eigenvector directions. Degree 4 with the same
    underestimate would not (host check)."""
    for precision in PRECISIONS:
        for degree in DEGREES:
            workspace = contract.current_workspace(_stepped_beam(device, precision, degree).solver)
            rows = contract.particle_rows(workspace)
            matrix = workspace.k_global_scalar_bsr
            saved = matrix.values.numpy().copy()
            for case in ("underestimate", "indefinite"):
                with test.subTest(precision=precision, degree=degree, case=case):
                    try:
                        if case == "indefinite":
                            mesh, diagonal = _dense(workspace)
                            root = np.linalg.inv(np.linalg.cholesky(diagonal))
                            coupling = np.linalg.eigvalsh(root @ (mesh - diagonal) @ root.T).min()
                            test.assertLess(coupling, -1e-3)
                            f = 1.5 / -coupling
                            offsets, columns = matrix.offsets.numpy(), matrix.columns.numpy()
                            start, count = workspace.layout.x_scalar_offset, workspace.layout.dynamic_particle_count
                            scaled = saved.copy()
                            for row in range(start, start + 3 * count):
                                for k in range(offsets[row], offsets[row + 1]):
                                    column = columns[k]
                                    if (
                                        start <= column < start + 3 * count
                                        and (column - start) // 3 != (row - start) // 3
                                    ):
                                        scaled[k] = f * saved[k]
                            matrix.values.assign(scaled)
                            contract.refactor(workspace)
                        mesh, diagonal = _dense(workspace)
                        root = np.linalg.inv(np.linalg.cholesky(diagonal))
                        values, vectors = np.linalg.eigh(root @ mesh @ root.T)
                        if case == "underestimate":
                            lmax = 0.25 * values.max()
                            _set_lmax(workspace, lmax)
                            p4 = _polynomial(values, cheb.coefficients_reference(lmax, 4), 4)
                            test.assertLess(p4.min(), 0.0)
                        else:
                            test.assertLess(values.min(), 0.0)
                        block = contract.dense_inverse(workspace)[:, rows]
                        eigenvalues = np.linalg.eigvalsh(0.5 * (block + block.T))
                        test.assertGreater(eigenvalues.min(), 0.0)
                        for direction in (root.T @ vectors[:, 0], root.T @ vectors[:, -1]):
                            rhs = np.zeros(workspace.layout.scalar_dof_count)
                            rhs[rows] = direction
                            z = contract.apply(workspace, rhs)[0][rows].astype(np.float64)
                            test.assertGreater(float(direction @ z), 0.0)
                    finally:
                        matrix.values.assign(saved)
                        contract.refactor(workspace)


def test_factor_failures(test, device):
    """A non-finite mesh coupling fails the factorization with NONFINITE_ITERATION and leaves no current factor, and
    Chebyshev stays the particle method; a non-finite power estimate reports NONFINITE_ITERATION and a zero one
    NON_POSITIVE_PIVOT, without writing coefficients."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision, case="coupling"):
            workspace = contract.current_workspace(_stepped_beam(device, precision, 5).solver)
            particle = workspace._particle_preconditioner
            starts, neighbors = particle.starts.numpy(), particle.neighbors.numpy()
            i = int(np.flatnonzero(np.diff(starts) > 0)[0])
            j = int(neighbors[starts[i]])
            matrix = workspace.k_global_scalar_bsr
            offsets, columns = matrix.offsets.numpy(), matrix.columns.numpy()
            start = workspace.layout.x_scalar_offset
            row, column = start + 3 * i, start + 3 * j
            entry = offsets[row] + int(np.flatnonzero(columns[offsets[row] : offsets[row + 1]] == column)[0])
            saved = matrix.values.numpy().copy()
            broken = saved.copy()
            broken[entry] = np.inf
            try:
                matrix.values.assign(broken)
                status = workspace.factor_actor_preconditioner(generation=workspace._generation, pivot_tolerance=0.0)
                test.assertEqual(status, MonolithicLinearStatus.NONFINITE_ITERATION)
                test.assertFalse(workspace._factor_is_current())
                test.assertIs(workspace._particle_preconditioner, particle)
            finally:
                matrix.values.assign(saved)
                contract.refactor(workspace)
        dtype = wp.float64 if precision == "fp64" else wp.float32
        for estimate, expected in (
            (np.nan, MonolithicLinearStatus.NONFINITE_ITERATION),
            (0.0, MonolithicLinearStatus.NON_POSITIVE_PIVOT),
        ):
            with test.subTest(precision=precision, estimate=estimate):
                norms = wp.array(np.full(cheb.POWER_STEPS + 1, estimate), dtype=dtype, device=device)
                coefficients = wp.full(2 * 5 + 1, 7.0, dtype=dtype, device=device)
                status = wp.zeros(1, dtype=int, device=device)
                wp.launch(
                    cheb._coefficients,
                    1,
                    [norms, cheb.POWER_STEPS, 5, dtype(cheb.SAFETY), dtype(cheb.KAPPA), coefficients, status],
                    device=device,
                )
                test.assertEqual(int(status.numpy()[0]), int(expected))
                np.testing.assert_array_equal(coefficients.numpy(), 7.0)
        # A factorization that already failed (a pivot that never factored, so the power steps were not finite)
        # keeps its status and writes no coefficients (P10d PR4 review 1).
        with test.subTest(precision=precision, estimate="after a failed pivot"):
            norms = wp.array(np.full(cheb.POWER_STEPS + 1, np.nan), dtype=dtype, device=device)
            coefficients = wp.full(2 * 5 + 1, 7.0, dtype=dtype, device=device)
            pivot = int(MonolithicLinearStatus.NON_POSITIVE_PIVOT)
            status = wp.full(1, pivot, dtype=int, device=device)
            wp.launch(
                cheb._coefficients,
                1,
                [norms, cheb.POWER_STEPS, 5, dtype(cheb.SAFETY), dtype(cheb.KAPPA), coefficients, status],
                device=device,
            )
            test.assertEqual(int(status.numpy()[0]), pivot)
            np.testing.assert_array_equal(coefficients.numpy(), 7.0)


def test_failed_pivot_climbs_the_ladder(test, device):
    """A non-positive pivot in the first Chebyshev factorization fails that attempt: the step solves on the next
    regularization value with Chebyshev, and its Stats count the failed attempt."""
    original = cheb.ParticleChebyshev.factor
    calls = []

    def factor(self, workspace, tolerance):
        original(self, workspace, tolerance)
        calls.append(tolerance)
        if len(calls) == 1:
            workspace._status.fill_(int(MonolithicLinearStatus.NON_POSITIVE_PIVOT.value))

    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            calls.clear()
            with mock.patch.object(cheb.ParticleChebyshev, "factor", factor):
                stats = _beam(device, precision, "chebyshev").step()
            test.assertTrue(stats.converged, stats.status)
            test.assertEqual(stats.preconditioner_kind, "chebyshev")
            test.assertEqual(stats.factor_failure_count, 1)
            test.assertEqual(stats.factor_setup_count, len(calls))
            test.assertGreaterEqual(stats.regularization_retries, 1)


def test_checkpoints_cross_methods(test, device):
    """A checkpoint saved with block Jacobi or Chebyshev loads into a solver of the other method, which saves it again
    unchanged; resumed with the saving method its next step is bit for bit, and the other method steps on from it."""
    methods = ("block_jacobi", "chebyshev")
    for precision in PRECISIONS:
        for saver, other in (methods, methods[::-1]):
            with test.subTest(precision=precision, saver=saver), tempfile.TemporaryDirectory() as directory:
                first = _beam(device, precision, saver)
                first.step()
                path, again = Path(directory) / "first.npz", Path(directory) / "again.npz"
                first.solver.save_checkpoint(first.state, path)
                reference = _frames(first, 1)
                crossing = _beam(device, precision, other)
                crossing.solver.load_checkpoint(crossing.state, path)
                crossing.solver.save_checkpoint(crossing.state, again)
                with np.load(path) as left, np.load(again) as right:
                    test.assertEqual(sorted(left.files), sorted(right.files))
                    for name in left.files:
                        np.testing.assert_array_equal(left[name], right[name], err_msg=name)
                resumed = _beam(device, precision, saver)
                resumed.solver.load_checkpoint(resumed.state, again)
                test.assertEqual(_frames(resumed, 1), reference)
                for status, _q, _qd in _frames(crossing, 1):
                    test.assertEqual(status, crossing.solver.Status.SUCCESS)


def test_storage_bindings(test, device):
    """Replacing storage Chebyshev owns invalidates the PCG plan bound to it ("Particle preconditioner storage
    changed"): factor storage (the coefficients) also keys a new factor graph on CUDA, application scratch (the
    residual) only the plan. The solver steps on with a new plan."""
    for name in ("coefficients", "residual"):
        with test.subTest(storage=name):
            beam = _beam(device, "fp32", "chebyshev", use_cuda_graph=wp.get_device(device).is_cuda)
            beam.step()
            linear = beam.solver._linear
            plan = linear._masked_pcg_plan
            particle = linear._particle_preconditioner
            replaced = getattr(particle, name)
            setattr(particle, name, wp.zeros_like(replaced))
            particle._arrays = tuple(getattr(particle, name) if a is replaced else a for a in particle._arrays)
            particle._scratch = tuple(getattr(particle, name) if a is replaced else a for a in particle._scratch)
            test.assertEqual(name == "coefficients", any(a is getattr(particle, name) for a in particle.buffers()))
            with test.assertRaisesRegex(ValueError, "Particle preconditioner storage changed"):
                plan.set_solve_parameters(regularization=linear._lambda)
            graphs = linear._segment_graphs
            captures = graphs.captures["factor"] if graphs is not None else 0
            stats = beam.step()
            test.assertTrue(stats.converged, stats.status)
            test.assertIsNot(linear._masked_pcg_plan, plan)
            if graphs is not None and graphs.enabled and name == "coefficients":
                test.assertGreater(graphs.captures["factor"], captures)


def test_runs_repeat_and_graphs_replay(test, device):
    """Two Chebyshev runs of the beam give bit-identical frames, and on CUDA a run with graphs equals the eager run."""
    graphs = (False, True) if wp.get_device(device).is_cuda else (False,)
    for degree in DEGREES:
        with test.subTest(degree=degree):
            runs = [_frames(_beam(device, "fp32", _option(degree), use_cuda_graph=g), 2) for g in graphs]
            test.assertEqual(_frames(_beam(device, "fp32", _option(degree)), 2), runs[0])
            for run in runs[1:]:
                test.assertEqual(run, runs[0])


devices = get_test_devices()
for _test in (
    test_neighbor_lists_follow_the_mesh,
    test_estimate_and_coefficients,
    test_application_matches_the_dense_chebyshev,
    test_chebyshev_meets_the_contract,
    test_definite_under_an_underestimate_and_an_indefinite_block,
    test_factor_failures,
    test_failed_pivot_climbs_the_ladder,
    test_checkpoints_cross_methods,
    test_storage_bindings,
    test_runs_repeat_and_graphs_replay,
):
    add_function_test(TestTetChebyshevPreconditioner, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
