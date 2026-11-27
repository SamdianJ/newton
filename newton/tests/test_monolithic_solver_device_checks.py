# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check device validation of mutable continuation state."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import articulation
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.test_monolithic_rigid_dynamics import rigid_scene, rigid_solver
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, scene, snapshot, solver
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws


def test_device_validation(test, device):
    """Validate bound states without copying state or history payloads to the host."""
    for precision in ("fp64", "fp32"):
        run = solver(scene(device, fixed=True), precision=precision, mode="production", graph=device.is_cuda)
        state = run.create_state(dt=0.001)
        history = state._monolithic_coupled
        arrays = [value for owner in (state, history) for value in vars(owner).values() if isinstance(value, wp.array)]
        pointers = {a.ptr for a in arrays if a.size}
        numpy = wp.array.numpy

        def read(array, *args, pointers=pointers, numpy=numpy, **kwargs):
            if array.size and array.ptr in pointers:
                raise AssertionError("Validation read a state/history payload")
            return numpy(array, *args, **kwargs)

        for _ in range(2):
            with patch.object(wp.array, "numpy", read):
                run._states.validate(state)
        # Invalid values must still be rejected after graph replay and recover.
        for array, value in (
            (state.particle_f, float("nan")),
            (history.bound_q, 0.25),
            (history.valid, 0),
            (history.config_digest, 0),
            (history.precision, 16),
            (history.force_generation, -1),
        ):
            old = array.numpy().copy()
            array.fill_(array.dtype(value))
            with patch.object(wp.array, "numpy", read), test.assertRaises(ValueError):
                run._states.validate(state)
            array.assign(old)
            with patch.object(wp.array, "numpy", read):
                run._states.validate(state)
        x = state.particle_q.numpy().copy()
        changed = x.copy()
        changed[0, 0] += 1
        state.particle_q.assign(changed)
        history.bound_x.assign(changed)
        with patch.object(wp.array, "numpy", read), test.assertRaises(ValueError):
            run._states.validate(state)
        state.particle_q.assign(x)
        history.bound_x.assign(x)


def test_step_state_validation(test, device):
    """Reject edited input and output states after valid in-place or two-buffer steps."""
    for precision in ("fp64", "fp32"):
        model = scene(device)
        for alias, invalid_output in ((True, False), (False, False), (False, True)):
            with test.subTest(precision=precision, alias=alias, invalid_output=invalid_output):
                run = solver(model, precision=precision, mode="production", graph=device.is_cuda)
                state = run.create_state(dt=0.001)
                out = state if alias else run.create_state(dt=0.001)
                control = model.control()
                run.step(state, out, control, dt=0.001)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                target = out if invalid_output else state
                bound = target._monolithic_coupled.bound_qd
                original = bound.numpy().copy()
                changed = original.copy()
                changed[-1] += 0.01
                bound.assign(changed)
                before, after = snapshot(state), snapshot(out)
                with test.assertRaisesRegex(ValueError, "Coordinates/rates changed"):
                    run.step(state, out, control, dt=0.001)
                assert_snapshot(test, state, before)
                assert_snapshot(test, out, after)
                bound.assign(original)
                run.step(state, out, control, dt=0.001)
                test.assertTrue(run.last_stats.converged, run.last_stats)


def test_device_iteration(test, device):
    """Keep nonlinear vectors on device throughout production iteration."""
    for precision in ("fp64", "fp32"):
        run = solver(scene(device), precision=precision, mode="production", graph=device.is_cuda)
        state = run.create_state(dt=0.001)
        original = run._iterate_articulation
        numpy = wp.array.numpy
        pointers = {
            a.ptr
            for a in (
                run._complete_r,
                run._linear.scale,
                run._delta,
                run._post_error,
                run._accepted_r,
                run._reference_device,
                run._effective_device,
                run._stats_residual,
                run._complete_a,
                run._coordinates,
                run._criterion.magnitude,
                run._criterion.tau,
                run._criterion.squares,
            )
        }

        def read(array, *args, pointers=pointers, numpy=numpy, **kwargs):
            if array.size and array.ptr in pointers:
                raise AssertionError("Nonlinear iteration read a complete vector")
            return numpy(array, *args, **kwargs)

        def iterate(dt, original=original, read=read, run=run, pointers=pointers):
            pointers.update(a.ptr for state in (run._accepted, run._trial) for a in (state.joint_q, state.particle_q))
            with patch.object(wp.array, "numpy", read):
                return original(dt)

        with patch.object(run, "_iterate_articulation", iterate):
            run.step(state, state, run.model.control(), dt=0.001)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        test.assertIsInstance(run.last_stats.variational["residual"], np.ndarray)
        test.assertEqual(len(run.last_stats.variational["residual"]), run._complete_r.size)


def test_failed_iteration_stats(test, device):
    """Preserve the last reported residual if a later assembly fails."""
    run = solver(scene(device), mode="production", graph=device.is_cuda)
    state = run.create_state(dt=0.001)
    assemble = run._assemble
    expected = {}

    def fail(iteration, **kwargs):
        if iteration == 1:
            expected["residual"] = run._stats_residual.numpy().copy()
            raise _StepFailure(run.Status.NONFINITE, "injected later assembly failure")
        return assemble(iteration, **kwargs)

    with patch.object(run, "_assemble", fail):
        run.step(state, state, run.model.control(), dt=0.001)
    test.assertTrue(run.last_stats.rolled_back)
    test.assertIn("residual", expected)
    np.testing.assert_array_equal(run.last_stats.variational["residual"], expected["residual"])


def test_free_coordinate_history(test, device):
    """Check all FREE position/rate history entries with unequal 7/6 lengths."""
    run = rigid_solver(rigid_scene(device, before=True, contact=False), mode="production", graph=device.is_cuda)
    state = run.create_state(dt=0.001)
    test.assertGreater(state.joint_q.size, state.joint_qd.size)
    history = state._monolithic_coupled
    for name in ("bound_q", "bound_qd"):
        array = getattr(history, name)
        saved = array.numpy().copy()
        changed = saved.copy()
        changed[-1] += 0.01
        array.assign(changed)
        with test.assertRaisesRegex(ValueError, "Coordinates/rates changed"):
            run._states.validate(state)
        array.assign(saved)
        run._states.validate(state)


INERTIA_MESSAGE = "Articulation inertia must be positive definite on every free DOF"


def _positive(device, matrices, dtype, *, worlds=None):
    """Run the device positivity check on the given tree matrices; return the flag of every world."""
    native = np.float32 if dtype == wp.float32 else np.float64
    sizes = [len(matrix) for matrix in matrices]
    largest = max(sizes)
    packed = np.full((len(matrices), largest, largest), np.nan, dtype=native)
    for tree, matrix in enumerate(matrices):
        # Only the lower triangle is given; the kernel must not read the rest.
        packed[tree, : len(matrix), : len(matrix)] = np.where(np.tril(np.ones_like(matrix)) > 0, matrix, np.nan)
    worlds = np.zeros(len(matrices), dtype=np.int32) if worlds is None else np.asarray(worlds, dtype=np.int32)
    flags = wp.zeros(int(worlds.max()) + 1, dtype=int, device=device)
    wp.launch(
        articulation._tree_inertia_positive,
        len(matrices),
        [
            wp.array(packed, dtype=dtype, device=device),
            wp.array(np.r_[0, np.cumsum(sizes)].astype(np.int32), device=device),
            wp.array(worlds, device=device),
            flags,
        ],
        device=device,
    )
    return flags.numpy()


def test_inertia_positivity(test, device):
    """The device check decides positive definiteness as the host eigenvalues do, away from the threshold."""
    rng = np.random.default_rng(3)
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        eps = np.finfo(native).eps

        def spd(n, smallest, rng=rng, native=native):
            """A symmetric matrix with eigenvalues from ``smallest`` up to 1 in a random basis."""
            basis, _ = np.linalg.qr(rng.normal(size=(n, n)))
            values = np.geomspace(1.0, abs(smallest), n) if n > 1 else np.array([abs(smallest)])
            values[-1] = smallest
            return ((basis * values) @ basis.T).astype(native)

        # name: (matrix, whether it is positive definite)
        clear = {
            "identity": (np.eye(4, dtype=native), True),
            "one row": (np.array([[2.0]], dtype=native), True),
            "well conditioned": (spd(6, 1e-2), True),
            "ill conditioned": (spd(8, 1e3 * eps), True),
            "large": (spd(23, 1e-3), True),
            "indefinite": (spd(6, -1e-2), False),
            "barely indefinite": (spd(8, -1e3 * eps), False),
            "negative entry": (np.array([[-1.0]], dtype=native), False),
            "zero row and column": (np.diag([1.0, 0.0, 2.0]).astype(native), False),
            "zero matrix": (np.zeros((3, 3), dtype=native), False),
            "rank one": (np.ones((3, 3), dtype=native), False),
            "nonfinite": (np.array([[1.0, 0.0], [np.nan, 1.0]], dtype=native), False),
            "infinite": (np.array([[np.inf]], dtype=native), False),
        }
        for name, (matrix, expected) in clear.items():
            with test.subTest(dtype=native.__name__, case=name):
                test.assertEqual(bool(_positive(device, [matrix], dtype)[0]), not expected)
                if np.isfinite(matrix).all() and name not in ("zero row and column", "zero matrix", "rank one"):
                    # The host rule the check replaces: finite, and the smallest eigenvalue above zero.
                    test.assertEqual(np.linalg.eigvalsh(matrix).min() > 0, expected)
        # Exactly singular matrices: the factorization meets a pivot that is exactly zero and rejects
        # them, while the host eigenvalues are zero up to rounding of either sign. Counted, not required.
        singular = {name: clear[name][0] for name in ("zero row and column", "zero matrix", "rank one")}
        host = {name: bool(np.linalg.eigvalsh(matrix).min() > 0) for name, matrix in singular.items()}
        test.assertFalse(any(_positive(device, [matrix], dtype)[0] == 0 for matrix in singular.values()), host)
        # At the threshold the two rules may differ: matrices whose smallest eigenvalue is within a
        # few rounding units of zero. The count of disagreements is reported by the PR record's probe;
        # here only the clear side of each rule is required.
        for scale in (64.0, 1024.0):
            for sign in (1.0, -1.0):
                matrix = spd(8, sign * scale * 8 * eps)
                with test.subTest(dtype=native.__name__, case="near", scale=scale, sign=sign):
                    test.assertEqual(bool(_positive(device, [matrix], dtype)[0]), sign < 0)
        # Several trees: a failure is flagged in the world of the failing tree, and only there.
        good, bad = spd(5, 1e-2), spd(3, -1e-2)
        flags = _positive(device, [good, bad, good, spd(2, 0.5)], dtype, worlds=[2, 0, 1, 0])
        with test.subTest(dtype=native.__name__, case="worlds"):
            np.testing.assert_array_equal(flags, [1, 0, 0])
        flags = _positive(device, [bad, good, good], dtype, worlds=[1, 0, 2])
        with test.subTest(dtype=native.__name__, case="worlds, first tree"):
            np.testing.assert_array_equal(flags, [0, 1, 0])


def test_inertia_matrix(test, device):
    """The device forms each tree's joint-space inertia as the host reference does, and reads once."""
    for precision in ("fp64", "fp32"):
        for kind in ("basic", "floating"):
            model = mws.build_model(kind, [0], device=device)
            run = mws.make_solver(model, kind, precision=precision, use_cuda_graph=device.is_cuda)
            control, state = run.create_control(), run.create_state(dt=mws.DT)
            for step in range(3):
                mws.set_control(control, kind, [0], step)
                run.step(state, state, control, dt=mws.DT)
            k = run._kinematics
            reference = k.effective_inertia()
            k.inertia_matrix.fill_(float("nan"))
            reads, numpy = [], wp.array.numpy

            def read(array, *args, reads=reads, numpy=numpy, **kwargs):
                reads.append(array)
                return numpy(array, *args, **kwargs)

            with patch.object(wp.array, "numpy", read):
                k.validate_inertia()
            with test.subTest(precision=precision, kind=kind):
                # One read, of the flags: no Jacobian or rotation payload crosses to the host.
                test.assertEqual(len(reads), 1)
                test.assertIs(reads[0], k.inertia_flags)
                test.assertEqual(len(reference), k.tree_count)
                test.assertGreater(k.tree_count, 0)
                factors = k.inertia_matrix.numpy()
                tolerance = 1e-12 if precision == "fp64" else 2e-5
                for tree, matrix in enumerate(reference):
                    count = len(matrix)
                    test.assertGreater(np.linalg.eigvalsh(matrix).min(), 0)
                    lower = np.tril(factors[tree, :count, :count])
                    # The device factored the matrix it formed: L L^T is the host's matrix.
                    np.testing.assert_allclose(
                        lower @ lower.T, matrix, rtol=tolerance, atol=tolerance * abs(matrix).max()
                    )
                    # Entries above the diagonal and beyond the tree's size are never written.
                    test.assertTrue(np.isnan(factors[tree][np.triu_indices(k.max_dofs, 1)]).all())
            # A link without mass, inertia or armature has no inertia on its joint: rejected, as on the host.
            flags = k.inertia_flags
            old_mass, old_inertia, old_armature = (
                a.numpy().copy() for a in (k.mass, k.body_inertia, k.inertia_armature)
            )
            mass, inertia, armature = old_mass.copy(), old_inertia.copy(), old_armature.copy()
            mass[-1], inertia[-1], armature[-1] = 0, 0, 0
            for array, values in ((k.mass, mass), (k.body_inertia, inertia), (k.inertia_armature, armature)):
                array.assign(values)
            with test.subTest(precision=precision, kind=kind, case="massless link"):
                with test.assertRaisesRegex(ValueError, INERTIA_MESSAGE):
                    k.validate_inertia()
                test.assertEqual(int(flags.numpy()[0]), 1)
            for array, values in (
                (k.mass, old_mass),
                (k.body_inertia, old_inertia),
                (k.inertia_armature, old_armature),
            ):
                array.assign(values)
            k.validate_inertia()
            test.assertEqual(int(flags.numpy()[0]), 0)
            # A nonfinite Jacobian entry is rejected.
            jacobian = k.jw.numpy().copy()
            poisoned = jacobian.copy()
            poisoned.reshape(-1, 3)[0, 0] = np.nan
            k.jw.assign(poisoned)
            with test.subTest(precision=precision, kind=kind, case="nonfinite"):
                with test.assertRaisesRegex(ValueError, INERTIA_MESSAGE):
                    k.validate_inertia()
            k.jw.assign(jacobian)
            k.validate_inertia()


class TestDeviceChecks(unittest.TestCase):
    pass


add_function_test(TestDeviceChecks, "test_device_validation", test_device_validation, devices=get_test_devices())

add_function_test(
    TestDeviceChecks, "test_step_state_validation", test_step_state_validation, devices=get_test_devices()
)

add_function_test(TestDeviceChecks, "test_device_iteration", test_device_iteration, devices=get_test_devices())

add_function_test(
    TestDeviceChecks, "test_failed_iteration_stats", test_failed_iteration_stats, devices=get_test_devices()
)

add_function_test(
    TestDeviceChecks, "test_free_coordinate_history", test_free_coordinate_history, devices=get_test_devices()
)
add_function_test(TestDeviceChecks, "test_inertia_positivity", test_inertia_positivity, devices=get_test_devices())
add_function_test(TestDeviceChecks, "test_inertia_matrix", test_inertia_matrix, devices=get_test_devices())

if __name__ == "__main__":
    unittest.main()
