# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check device validation of mutable continuation state."""

import itertools
import os
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import articulation, articulation_state, state_checks
from newton._src.solvers.monolithic.floating import ROOT_STATE_MESSAGES
from newton._src.solvers.monolithic.rigid import RIGID_STATE_MESSAGES, _close
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.test_monolithic_rigid_dynamics import apply_wrench, rigid_scene, rigid_solver
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, scene, snapshot, solver
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws


@wp.kernel
def _close_values(values: wp.array[Any], expected: wp.array[Any], tolerance: Any, close: wp.array[int]):
    i = wp.tid()
    if _close(values[i], expected[i], tolerance):
        close[i] = 1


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
            # A zero pivot with nothing after it: only the pivot test can reject these.
            "zero entry": (np.array([[0.0]], dtype=native), False),
            "zero last pivot": (np.diag([1.0, 2.0, 0.0]).astype(native), False),
            "nonfinite": (np.array([[1.0, 0.0], [np.nan, 1.0]], dtype=native), False),
            "infinite": (np.array([[np.inf]], dtype=native), False),
        }
        singular_names = ("zero row and column", "zero matrix", "rank one", "zero entry", "zero last pivot")
        for name, (matrix, expected) in clear.items():
            with test.subTest(dtype=native.__name__, case=name):
                test.assertEqual(bool(_positive(device, [matrix], dtype)[0]), not expected)
                if np.isfinite(matrix).all() and name not in singular_names:
                    # The host rule the check replaces: finite, and the smallest eigenvalue above zero.
                    test.assertEqual(np.linalg.eigvalsh(matrix).min() > 0, expected)
        # Exactly singular matrices: the factorization meets a pivot that is exactly zero and rejects
        # them, while the host eigenvalues are zero up to rounding of either sign. Counted, not required.
        singular = {name: clear[name][0] for name in singular_names}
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
        flags = _positive(device, [good, clear["nonfinite"][0], good], dtype, worlds=[0, 2, 1])
        with test.subTest(dtype=native.__name__, case="worlds, nonfinite"):
            np.testing.assert_array_equal(flags, [0, 0, 1])


def _two_roots(device, precision, steps=3):
    """Two floating trees of different sizes (6 and 8 coordinates); the second root is driven."""
    from newton.tests.test_monolithic_joint_floating_base import make_solver  # noqa: PLC0415
    from newton.tests.test_monolithic_joint_floating_drive import H, _drive_terms_options, driven_chain  # noqa: PLC0415

    def other_tree(builder):
        body = builder.add_link(mass=0.3, inertia=wp.diag(wp.vec3(1e-3)), label="other_root")
        child = builder.add_link(mass=0.1, inertia=wp.diag(wp.vec3(1e-4)), label="other_child")
        builder.add_articulation(
            [builder.add_joint_free(body, label="other_free"), builder.add_joint_fixed(body, child, label="other_weld")]
        )

    model = driven_chain(device, prefix=other_tree)
    run = make_solver(model, precision=precision, **_drive_terms_options())
    control, state = run.create_control(), run.create_state(dt=H)
    for _ in range(steps):
        run.step(state, state, control, dt=H)
    return model, run, control, state, H


def _checked_run(device, precision, kind, steps=3):
    """A small solver after a few steps: ``(model, run, control, state, dt)``."""
    if kind == "two roots":
        return _two_roots(device, precision, steps)
    model = mws.build_model(kind, [0], device=device)
    run = mws.make_solver(model, kind, precision=precision, use_cuda_graph=device.is_cuda)
    control, state = run.create_control(), run.create_state(dt=mws.DT)
    for step in range(steps):
        mws.set_control(control, kind, [0], step)
        run.step(state, state, control, dt=mws.DT)
    return model, run, control, state, mws.DT


def test_inertia_matrix(test, device):
    """The device forms each tree's joint-space inertia as the host reference does, and reads once."""
    rng = np.random.default_rng(11)
    for precision in ("fp64", "fp32"):
        for kind in ("basic", "floating", "two roots"):
            _model, run, _control, state, _dt = _checked_run(device, precision, kind)
            k = run._kinematics
            test.assertEqual(k.tree_count, 2 if kind == "two roots" else 1)
            # Every coordinate gets its own armature, so a term taken from another coordinate or
            # tree shows in the matrix. The host reference reads the same values.
            host_armature = k.values["joint_armature"]
            old_host_armature = host_armature.copy()
            host_armature[:] = rng.uniform(1e-4, 2e-4, k.count)
            k.inertia_armature.assign(host_armature.astype(k.numpy_dtype))
            k.evaluate_state(state)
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
                # The state validation makes the check itself (the flags are clear before it) ...
                test.assertEqual(int(flags.numpy()[0]), 0)
                test.assertEqual(_message(run._states.validate, state), INERTIA_MESSAGE)
                # ... and so does the check of a candidate.
                flags.zero_()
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
            host_armature[:] = old_host_armature
            k.inertia_armature.assign(old_host_armature.astype(k.numpy_dtype))
            run._states.validate(state)


def _message(check, *args, **kwargs):
    """The message a validation raises for its arguments, or ``None``."""
    try:
        check(*args, **kwargs)
    except ValueError as error:
        return str(error)
    return None


def test_rigid_state_validation(test, device):
    """The device validation of the rigid state raises what the host validation raises, with one read."""
    for precision in ("fp64", "fp32"):
        model = rigid_scene(device, contact=False)
        run = rigid_solver(model, precision=precision, mode="production", graph=device.is_cuda)
        state, control = run.create_state(dt=0.001), model.control()
        for step in range(4):
            apply_wrench(run, state, control, step)
            run.step(state, state, control, dt=0.001)
            test.assertFalse(run.last_stats.rolled_back, run.last_stats)
        rigid, history = run._rigid, state._monolithic_coupled
        tolerance = 1e-10 if precision == "fp64" else 1e-6
        test.assertGreaterEqual(rigid.count, 2)
        test.assertGreater(np.abs(history.rigid_omega.numpy()).max(), 1e-3)
        reads, numpy = [], wp.array.numpy

        def read(array, *args, reads=reads, numpy=numpy, **kwargs):
            reads.append(array)
            return numpy(array, *args, **kwargs)

        with patch.object(wp.array, "numpy", read):
            rigid.validate(state)
        with test.subTest(precision=precision, check="reads"):
            # One read, of the flags: no pose, rate or mirror payload crosses to the host.
            test.assertEqual(len(reads), 1)
            test.assertIs(reads[0], rigid.state_flags)
        rigid.validate_host(state)
        arrays = {
            "rotation": history.rigid_rotation,
            "bound_rotation": history.rigid_bound_rotation,
            "com": history.rigid_com,
            "bound_com": history.rigid_bound_com,
            "vsym": history.rigid_vsym,
            "omega": history.rigid_omega,
            "last_dt": history.last_dt,
            "force_valid": history.force_valid,
            "joint_q": state.joint_q,
            "joint_qd": state.joint_qd,
        }
        saved = {name: array.numpy().copy() for name, array in arrays.items()}
        body = rigid.count - 1  # Not the first body: a check that looks at body 0 only misses it.
        q0, v0 = int(rigid.qs.numpy()[body]), int(rigid.vs.numpy()[body])

        def scaled_rotation(factor, saved=saved, body=body):
            values = saved["rotation"].copy()
            values[body] *= factor
            return {"rotation": values, "bound_rotation": values}

        def changed(name, index, value=None, delta=None, saved=saved):
            values = saved[name].copy()
            values[index] = value if delta is None else values[index] + delta
            return {name: values}

        def flipped_joint_quaternion(saved=saved, q0=q0):
            values = saved["joint_q"].copy()
            values[q0 + 3 : q0 + 7] *= -1
            return {"joint_q": values}

        unit, history_, pose, mirror = RIGID_STATE_MESSAGES
        nan = float("nan")
        # name: (arrays to overwrite, the message, or None where the state stays valid)
        cases = {
            "valid": ({}, None),
            "quaternion longer, within tolerance": (scaled_rotation(1 + 0.25 * tolerance), None),
            "quaternion longer": (scaled_rotation(1 + 4 * tolerance), unit),
            "quaternion shorter": (scaled_rotation(1 - 4 * tolerance), unit),
            "symmetric rate": (changed("vsym", (body, 3), delta=30.0), history_),
            "angular rate": (changed("omega", (body, 1), delta=40.0), history_),
            "nonfinite symmetric rate": (changed("vsym", (body, 0), nan), history_),
            "timestep": (changed("last_dt", 0, 0.5), history_),
            "center of mass": (changed("com", (body, 2), delta=1e-3), pose),
            "rotation sign": (
                {"rotation": np.where(np.arange(rigid.count)[:, None] == body, -1, 1) * saved["rotation"]},
                pose,
            ),
            "nonfinite rotation": (scaled_rotation(nan), pose),
            "mirror position": (changed("joint_q", q0 + 1, delta=1e-3), mirror),
            "mirror quaternion": (changed("joint_q", q0 + 4, delta=1e-2), mirror),
            "mirror quaternion sign": (flipped_joint_quaternion(), None),
            "mirror rate": (changed("joint_qd", v0 + 4, delta=1e-2), mirror),
            "nonfinite mirror": (changed("joint_q", q0, nan), mirror),
            # An infinite native position equals its bound copy; its mirror is nonfinite and nothing mirrors it.
            "infinite center of mass": (
                {name: changed("com", (body, 2), float("inf"))["com"] for name in ("com", "bound_com")},
                mirror,
            ),
            # Two failures at once: the first check in order is reported.
            "quaternion and mirror": (
                {**scaled_rotation(1 + 4 * tolerance), **changed("joint_qd", v0, delta=1.0)},
                unit,
            ),
            "pose and mirror": ({**changed("com", (body, 0), delta=1e-3), **changed("joint_qd", v0, delta=1.0)}, pose),
        }
        for name, (overwrite, expected) in cases.items():
            for key, values in overwrite.items():
                arrays[key].assign(np.asarray(values).astype(saved[key].dtype))
            with test.subTest(precision=precision, case=name):
                host = _message(rigid.validate_host, state)
                test.assertEqual(host, expected)
                test.assertEqual(_message(rigid.validate, state), host)
                if name in ("valid", "symmetric rate", "angular rate", "timestep"):
                    # The coupled state validation, which the step calls, reaches this check and raises
                    # the same. (Its earlier checks catch the other cases: a nonfinite value, or
                    # coordinates that differ from the bound ones.)
                    test.assertEqual(_message(run._states.validate, state), host)
            for key in overwrite:
                arrays[key].assign(saved[key])
        rigid.validate(state)
        # The mirror check through the coupled validation the step calls: the FREE coordinate and its
        # bound copy move together, so the checks before it pass.
        bound_q = history.bound_q.numpy().copy()
        moved_q, moved_bound = saved["joint_q"].copy(), bound_q.copy()
        moved_q[q0 + 1] += 1e-3
        moved_bound[q0 + 1] = moved_q[q0 + 1]
        state.joint_q.assign(moved_q)
        history.bound_q.assign(moved_bound)
        with test.subTest(precision=precision, case="mirror, coupled validation"):
            test.assertEqual(_message(run._states.validate, state), mirror)
        state.joint_q.assign(saved["joint_q"])
        history.bound_q.assign(bound_q)
        run._states.validate(state)
        # The predictor's sign: whatever the host concludes for the other sign, the device concludes.
        arrays["force_valid"].assign(1 - saved["force_valid"])
        with test.subTest(precision=precision, case="predictor sign"):
            test.assertEqual(_message(rigid.validate, state), _message(rigid.validate_host, state))
        arrays["force_valid"].assign(saved["force_valid"])
        # A failure is flagged in the world of the failing body, and only there. Every check is
        # evaluated, so a later check may be flagged with it; the first in order is the one raised.
        flags, world = rigid.state_flags, rigid.world
        rigid.state_flags = wp.zeros((3, len(RIGID_STATE_MESSAGES)), dtype=int, device=device)
        rigid.world = wp.array(np.r_[np.full(rigid.count - 1, 2), 1].astype(np.int32), device=device)
        # The time step and the predictor's sign are held per world: three worlds have three of each.
        # World 0 holds no body; its values are wrong and must not be read.
        per_world = {"last_dt": history.last_dt, "force_valid": history.force_valid}
        history.last_dt = wp.array(
            np.r_[0.5, np.tile(saved["last_dt"], 2)].astype(saved["last_dt"].dtype),
            dtype=history.last_dt.dtype,
            device=device,
        )
        history.force_valid = wp.array(
            np.r_[1 - saved["force_valid"], np.tile(saved["force_valid"], 2)].astype(np.int32), dtype=int, device=device
        )
        try:
            rigid.check_state(state)
            with test.subTest(precision=precision, case="worlds", failed=None):
                np.testing.assert_array_equal(rigid.state_flags.numpy(), 0)
            for message in RIGID_STATE_MESSAGES:
                name = next(n for n, (_, expected) in cases.items() if expected == message)
                overwrite = cases[name][0]
                for key, values in overwrite.items():
                    arrays[key].assign(np.asarray(values).astype(saved[key].dtype))
                rigid.check_state(state)
                index = RIGID_STATE_MESSAGES.index(message)
                with test.subTest(precision=precision, case="worlds", failed=message):
                    result = rigid.state_flags.numpy()
                    np.testing.assert_array_equal(result[[0, 2]], 0)
                    np.testing.assert_array_equal(result[1, : index + 1], [0] * index + [1])
                for key in overwrite:
                    arrays[key].assign(saved[key])
        finally:
            rigid.state_flags, rigid.world = flags, world
            history.last_dt, history.force_valid = per_world["last_dt"], per_world["force_valid"]
        rigid.validate(state)


def test_floating_root_validation(test, device):
    """The device validation of the floating roots raises what the host validation raises."""
    for scalar, kind in itertools.product(("fp64", "fp32"), ("floating", "two roots")):
        _model, run, _control, state, _dt = _checked_run(device, scalar, kind, steps=4)
        test.assertFalse(run.last_stats.rolled_back, run.last_stats)
        roots, history = run._floating, state._monolithic_coupled
        tolerance = 1e-10 if scalar == "fp64" else 1e-6
        # With two roots the edited one is the second: a check of the first root alone misses it.
        test.assertEqual(roots.count, 2 if kind == "two roots" else 1)
        precision = f"{scalar}, {kind}"
        reads, counted = _counted_reads()
        with counted:
            roots.validate(state)
        with test.subTest(precision=precision, check="reads"):
            # One read, of the flags: no pose or mirror payload crosses to the host.
            test.assertEqual(len(reads), 1)
            test.assertIs(reads[0], roots.state_flags)
        roots.validate_host(state)
        arrays = {
            "rotation": history.floating_rotation,
            "bound_rotation": history.floating_bound_rotation,
            "com": history.floating_com,
            "bound_com": history.floating_bound_com,
            "joint_q": state.joint_q,
        }
        saved = {name: array.numpy().copy() for name, array in arrays.items()}
        root = roots.count - 1
        q0 = int(roots.qs.numpy()[root])

        def scaled_rotation(factor, saved=saved, root=root):
            values = saved["rotation"].copy()
            values[root] *= factor
            return {"rotation": values, "bound_rotation": values}

        def changed(name, index, value=None, delta=None, saved=saved):
            values = saved[name].copy()
            values[index] = value if delta is None else values[index] + delta
            return {name: values}

        def flipped_joint_quaternion(saved=saved, q0=q0):
            values = saved["joint_q"].copy()
            values[q0 + 3 : q0 + 7] *= -1
            return {"joint_q": values}

        unit, pose, mirror = ROOT_STATE_MESSAGES
        nan = float("nan")
        cases = {
            "valid": ({}, None),
            "quaternion longer, within tolerance": (scaled_rotation(1 + 0.25 * tolerance), None),
            "quaternion longer": (scaled_rotation(1 + 4 * tolerance), unit),
            "quaternion shorter": (scaled_rotation(1 - 4 * tolerance), unit),
            "center of mass": (changed("com", (root, 2), delta=1e-3), pose),
            "rotation sign": (
                {"rotation": np.where(np.arange(roots.count)[:, None] == root, -1, 1) * saved["rotation"]},
                pose,
            ),
            "nonfinite rotation": (scaled_rotation(nan), pose),
            "mirror position": (changed("joint_q", q0 + 1, delta=1e-3), mirror),
            "mirror quaternion": (changed("joint_q", q0 + 4, delta=1e-2), mirror),
            "mirror quaternion sign": (flipped_joint_quaternion(), None),
            "nonfinite mirror": (changed("joint_q", q0, nan), mirror),
            # An infinite native position equals its bound copy; its mirror is nonfinite and nothing mirrors it.
            "infinite center of mass": (
                {name: changed("com", (root, 2), float("inf"))["com"] for name in ("com", "bound_com")},
                mirror,
            ),
            "quaternion and mirror": (
                {**scaled_rotation(1 + 4 * tolerance), **changed("joint_q", q0, delta=1.0)},
                unit,
            ),
        }
        for name, (overwrite, expected) in cases.items():
            for key, values in overwrite.items():
                arrays[key].assign(np.asarray(values).astype(saved[key].dtype))
            with test.subTest(precision=precision, case=name):
                host = _message(roots.validate_host, state)
                test.assertEqual(host, expected)
                test.assertEqual(_message(roots.validate, state), host)
            for key in overwrite:
                arrays[key].assign(saved[key])
        roots.validate(state)
        # The mirror check through the coupled validation the step calls: the root's coordinate and its
        # bound copy move together, so the checks before it pass.
        bound_q = history.bound_q.numpy().copy()
        moved_q, moved_bound = saved["joint_q"].copy(), bound_q.copy()
        moved_q[q0 + 1] += 1e-3
        moved_bound[q0 + 1] = moved_q[q0 + 1]
        state.joint_q.assign(moved_q)
        history.bound_q.assign(moved_bound)
        with test.subTest(precision=precision, case="mirror, coupled validation"):
            test.assertEqual(_message(run._states.validate, state), mirror)
        state.joint_q.assign(saved["joint_q"])
        history.bound_q.assign(bound_q)
        run._states.validate(state)
        # A failure is flagged in the world of the failing root, and only there.
        flags, world = roots.state_flags, roots.world
        roots.state_flags = wp.zeros((3, len(ROOT_STATE_MESSAGES)), dtype=int, device=device)
        roots.world = wp.array(np.r_[np.ones(roots.count - 1), 2].astype(np.int32), device=device)
        try:
            for message in ROOT_STATE_MESSAGES:
                name = next(n for n, (_, expected) in cases.items() if expected == message)
                overwrite = cases[name][0]
                for key, values in overwrite.items():
                    arrays[key].assign(np.asarray(values).astype(saved[key].dtype))
                roots.check_state(state)
                index = ROOT_STATE_MESSAGES.index(message)
                with test.subTest(precision=precision, case="worlds", failed=message):
                    result = roots.state_flags.numpy()
                    np.testing.assert_array_equal(result[[0, 1]], 0)
                    np.testing.assert_array_equal(result[2, : index + 1], [0] * index + [1])
                for key in overwrite:
                    arrays[key].assign(saved[key])
        finally:
            roots.state_flags, roots.world = flags, world
        roots.validate(state)


def test_state_validation_reads_once(test, device):
    """One validation of a coupled state reads one packet, whatever checks it holds, and reports in order."""
    for precision in ("fp64", "fp32"):
        for kind in ("basic", "floating"):
            model = mws.build_model(kind, [0], device=device)
            run = mws.make_solver(model, kind, precision=precision, use_cuda_graph=device.is_cuda)
            control, state = run.create_control(), run.create_state(dt=mws.DT)
            for step in range(2):
                mws.set_control(control, kind, [0], step)
                run.step(state, state, control, dt=mws.DT)
            states, history = run._states, state._monolithic_coupled
            reads, numpy = [], wp.array.numpy

            def read(array, *args, reads=reads, numpy=numpy, **kwargs):
                reads.append(array)
                return numpy(array, *args, **kwargs)

            for _ in range(2):
                reads.clear()
                with patch.object(wp.array, "numpy", read):
                    states.validate(state)
                with test.subTest(precision=precision, kind=kind, check="reads"):
                    test.assertEqual(len(reads), 1, [array.shape for array in reads])
            floating = kind == "floating"
            test.assertEqual(bool(run._floating.count), floating)
            test.assertEqual(bool(run._rigid.count), floating)
            # One failure per check, each in turn: the message of that check is raised.
            failures = [
                (state.body_f, float("nan"), "Nonfinite articulation state: body_f"),
                (history.bound_q, 0.25, "Coordinates/rates changed; explicitly reset articulation history"),
            ]
            if model.particle_count:
                failures.append(
                    (history.bound_x, 7.0, "Particle coordinates/rates changed; explicitly reset coupled history")
                )
            if floating:
                failures += [
                    (history.rigid_bound_com, 3.0, "Rigid pose changed; explicitly reset history"),
                    (history.floating_bound_com, 3.0, "Floating root pose changed; explicitly reset history"),
                ]
            test.assertGreaterEqual(len(failures), 3)
            for array, value, message in failures:
                old = array.numpy().copy()
                array.fill_(array.dtype(value))
                with test.subTest(precision=precision, kind=kind, failed=message):
                    reads.clear()
                    with patch.object(wp.array, "numpy", read):
                        test.assertEqual(_message(states.validate, state), message)
                    test.assertEqual(len(reads), 1)
                array.assign(old)
                states.validate(state)
            # Two checks fail at once: the earlier one in the order of the checks is reported.
            k = run._kinematics
            layout = "Incompatible actor layout: layout_version"
            hinge = np.full(state.joint_q.shape, np.nan)
            pairs = {
                # A nonfinite hinge coordinate also leaves a nonfinite inertia; the coordinate is named.
                "finite before inertia": ([(state.joint_q, hinge)], "Nonfinite articulation state: joint_q"),
                "layout alone": ([(history.layout_version, 99)], layout),
            }
            if model.particle_count:
                pairs["history before particles"] = (
                    [(history.bound_q, 0.25), (history.bound_x, 7.0)],
                    "Coordinates/rates changed; explicitly reset articulation history",
                )
                pairs["particles before layout"] = (
                    [(history.bound_x, 7.0), (history.layout_version, 99)],
                    "Particle coordinates/rates changed; explicitly reset coupled history",
                )
            if floating:
                pairs["rigid before floating"] = (
                    [(history.floating_bound_com, 3.0), (history.rigid_bound_com, 3.0)],
                    "Rigid pose changed; explicitly reset history",
                )
                pairs["floating before layout"] = (
                    [(history.floating_bound_com, 3.0), (history.layout_version, 99)],
                    "Floating root pose changed; explicitly reset history",
                )
            for name, (edits, message) in pairs.items():
                olds = [(array, array.numpy().copy()) for array, _ in edits]
                for array, value in edits:
                    if isinstance(value, np.ndarray):
                        array.assign(value.astype(array.numpy().dtype))
                    else:
                        array.fill_(array.dtype(value))
                with test.subTest(precision=precision, kind=kind, failed=name):
                    test.assertEqual(_message(states.validate, state), message)
                    if name == "finite before inertia":
                        test.assertTrue(k.inertia_flags.numpy().any())
                for array, old in olds:
                    array.assign(old)
                states.validate(state)
            # The inertia comes before the checks of the coupled state: a link without inertia and
            # particles (or a rigid pose) that changed.
            olds = [(a, a.numpy().copy()) for a in (k.mass, k.body_inertia, k.inertia_armature)]
            later = history.bound_x if model.particle_count else history.rigid_bound_com
            olds.append((later, later.numpy().copy()))
            for array, old in olds[:3]:
                values = old.copy()
                values[-1] = 0
                array.assign(values)
            later.fill_(later.dtype(7.0))
            with test.subTest(precision=precision, kind=kind, failed="inertia before the coupled checks"):
                test.assertEqual(_message(states.validate, state), INERTIA_MESSAGE)
            for array, old in olds:
                array.assign(old)
            states.validate(state)


def test_flag_packet(test, device):
    """A flag packet returns every staged array's values in its shape from one read, and rejects other arrays."""
    packet = state_checks.FlagPacket(wp.get_device(device))
    arrays = [
        wp.array(np.array([1, 0, 3], dtype=np.int32), device=device),
        wp.zeros(0, dtype=int, device=device),
        wp.array(np.arange(8, dtype=np.int32).reshape(2, 4), device=device),
        wp.array(np.array([9], dtype=np.int32), device=device),
    ]
    reads, numpy = [], wp.array.numpy

    def read(array, *args, **kwargs):
        reads.append(array)
        return numpy(array, *args, **kwargs)

    for _ in range(2):
        with patch.object(wp.array, "numpy", read):
            values = packet.read(arrays)
        test.assertEqual([value.shape for value in values], [(3,), (0,), (2, 4), (1,)])
        for value, array in zip(values, arrays, strict=True):
            np.testing.assert_array_equal(value, numpy(array))
    test.assertEqual(len(reads), 2)
    # The values are copies: a later read does not change them.
    first = packet.read(arrays)[0]
    arrays[0].fill_(5)
    np.testing.assert_array_equal(packet.read(arrays)[0], 5)
    np.testing.assert_array_equal(first, [1, 0, 3])
    # Groups are staged one after another, each copied when it is staged: the array may be written
    # again before the read. One read brings every group.
    flags = wp.zeros((2, 3), dtype=int, device=device)
    packet.begin()
    groups = []
    for step in range(40):  # More than the first buffer holds: staged values survive its growth.
        flags.fill_(step)
        groups.append(packet.stage([flags, arrays[3]]))
    flags.fill_(-1)
    reads.clear()
    with patch.object(wp.array, "numpy", read):
        values = packet.read()
    test.assertEqual(len(reads), 1)
    test.assertEqual(groups, list(range(40)))
    for step, group in enumerate(groups):
        np.testing.assert_array_equal(values[group][0], np.full((2, 3), step))
        np.testing.assert_array_equal(values[group][1], [9])
    # A read discards what was staged; an empty packet reads nothing.
    reads.clear()
    with patch.object(wp.array, "numpy", read):
        test.assertEqual(packet.read(), [])
    test.assertEqual(len(reads), 0)
    with test.assertRaisesRegex(ValueError, "int32 arrays on the packet's device"):
        packet.read([wp.zeros(2, dtype=wp.float32, device=device)])


def _floating_run(device, precision, steps=3):
    return _checked_run(device, precision, "floating", steps)[:4]


def _counted_reads():
    reads, numpy = [], wp.array.numpy

    def read(array, *args, **kwargs):
        reads.append(array)
        return numpy(array, *args, **kwargs)

    return reads, patch.object(wp.array, "numpy", read)


def test_root_coordinate_validation(test, device):
    """The device check of the roots' public coordinates raises what the host check raises, with one read."""
    finite, unit = (
        "Floating root coordinates and rates must be finite",
        "Floating root coordinates require unit quaternions",
    )
    for scalar, kind in itertools.product(("fp64", "fp32"), ("floating", "two roots")):
        _model, run, _control, state, dt = _checked_run(device, scalar, kind, steps=1)
        roots = run._floating
        # With two roots the edited one is the second: a check of the first root alone misses it.
        test.assertEqual(roots.count, 2 if kind == "two roots" else 1)
        precision = f"{scalar}, {kind}"
        q0, v0 = int(roots.qs.numpy()[-1]), int(roots.vs.numpy()[-1])
        saved = {"joint_q": state.joint_q.numpy().copy(), "joint_qd": state.joint_qd.numpy().copy()}

        def edited(name, index, value=None, scale=None, saved=saved):
            values = saved[name].copy()
            values[index] = value if scale is None else values[index] * np.float32(scale)
            return {name: values}

        quaternion = slice(q0 + 3, q0 + 7)
        nan, inf = float("nan"), float("inf")
        cases = {
            "valid": ({}, None),
            "position nan": (edited("joint_q", q0 + 2, nan), finite),
            "quaternion inf": (edited("joint_q", q0 + 5, inf), finite),
            "linear rate inf": (edited("joint_qd", v0 + 1, -inf), finite),
            "angular rate nan": (edited("joint_qd", v0 + 5, nan), finite),
            # The limit is 1e-5 on the norm; the stored coordinates are single precision.
            "quaternion longer, within tolerance": (edited("joint_q", quaternion, scale=1 + 5e-6), None),
            "quaternion longer": (edited("joint_q", quaternion, scale=1 + 2e-5), unit),
            "quaternion shorter, within tolerance": (edited("joint_q", quaternion, scale=1 - 5e-6), None),
            "quaternion shorter": (edited("joint_q", quaternion, scale=1 - 2e-5), unit),
            "zero quaternion": (edited("joint_q", quaternion, 0.0), unit),
            # Two failures: the first check in order is reported.
            "nonfinite rate and quaternion": (
                {**edited("joint_q", quaternion, scale=1.5), **edited("joint_qd", v0, nan)},
                finite,
            ),
        }

        def device_check(state, roots=roots):
            roots.check_coordinates(state)
            roots.report_coordinates(roots.coordinate_flags.numpy())

        for name, (overwrite, expected) in cases.items():
            for key, values in overwrite.items():
                getattr(state, key).assign(values)
            with test.subTest(precision=precision, case=name):
                host = _message(roots.coordinates_host, state)
                test.assertEqual(host, expected)
                test.assertEqual(_message(device_check, state), host)
                # ``reset_state`` reaches the check through ``initialize`` and raises the same.
                if expected is not None:
                    before = snapshot(state)
                    test.assertEqual(_message(run.reset_state, state, dt=dt), host)
                    assert_snapshot(test, state, before)
            for key in overwrite:
                getattr(state, key).assign(saved[key])
        # One read, of the flags: the coordinates do not cross to the host.
        scratch = run._states._copy_unchecked(state)
        reads, counted = _counted_reads()
        with counted:
            roots.initialize(scratch)
        with test.subTest(precision=precision, check="reads"):
            test.assertEqual(len(reads), 1)
            test.assertIs(reads[0], roots.coordinate_flags)
        # A failure is flagged in the world of the failing root, and only there.
        flags, world = roots.coordinate_flags, roots.world
        roots.coordinate_flags = wp.zeros((3, 2), dtype=int, device=device)
        roots.world = wp.array(np.r_[np.ones(roots.count - 1), 2].astype(np.int32), device=device)
        try:
            state.joint_q.assign(edited("joint_q", quaternion, scale=1.5)["joint_q"])
            roots.check_coordinates(state)
            with test.subTest(precision=precision, case="worlds"):
                np.testing.assert_array_equal(roots.coordinate_flags.numpy(), [[0, 0], [0, 0], [0, 1]])
        finally:
            roots.coordinate_flags, roots.world = flags, world
            state.joint_q.assign(saved["joint_q"])


def test_initial_rate_validation(test, device):
    """The device check of ``dt * |omega| < 1`` in a reset concludes what the host check concludes."""
    message = "Initial angular velocity requires dt * |omega| < 1"
    # A nonfinite rate is rejected before this check, by the checks a reset makes first.
    earlier = {
        "basic": "Nonfinite articulation state: joint_qd",
        "floating": "Floating root coordinates and rates must be finite",
    }
    h = mws.DT
    for precision in ("fp64", "fp32"):
        for kind in ("basic", "floating"):
            model = mws.build_model(kind, [0], device=device)
            run = mws.make_solver(model, kind, precision=precision, use_cuda_graph=device.is_cuda)
            state = run.create_state(dt=h)
            states, k = run._states, run._kinematics
            saved = state.joint_qd.numpy().copy()
            nan, inf = float("nan"), float("inf")
            if kind == "basic":
                # DOFs: a prismatic joint, then two revolute joints about y and x.
                cases = {
                    "zero": ({}, True),
                    "revolute 0.5": ({1: 0.5 / h}, True),
                    "revolute 0.99": ({2: -0.99 / h}, True),
                    "revolute 1.01": ({2: -1.01 / h}, False),
                    "revolute 2": ({1: 2.0 / h}, False),
                    # Each rate is admissible; the tip's angular velocity, their sum, is not.
                    "two revolutes 0.8": ({1: 0.8 / h, 2: 0.8 / h}, False),
                    "two revolutes 0.6": ({1: 0.6 / h, 2: 0.6 / h}, True),
                    # A prismatic rate is not an angular velocity.
                    "prismatic 5": ({0: 5.0 / h}, True),
                    "revolute inf": ({2: inf}, False),
                    "revolute nan": ({1: nan}, False),
                }
            else:
                d = int(run._floating.vs.numpy()[0])
                # DOFs of the tree: the root's linear and angular velocity, then two hinges about y.
                cases = {
                    "zero": ({}, True),
                    "root angular 0.5": ({d + 4: 0.5 / h}, True),
                    "root angular 2": ({d + 3: 2.0 / h}, False),
                    "root 0.7 and hinge 0.7 about the same axis": ({d + 4: 0.7 / h, d + 6: 0.7 / h}, False),
                    "root 0.7 and hinge -0.7": ({d + 4: 0.7 / h, d + 7: -0.7 / h}, True),
                    "root linear 5": ({d + 1: 5.0 / h}, True),
                    "hinge 1.2": ({d + 7: 1.2 / h}, False),
                    "root angular nan": ({d + 5: nan}, False),
                }
            for name, (rates, valid) in cases.items():
                values = saved.copy()
                for index, value in rates.items():
                    values[index] = value
                state.joint_qd.assign(values)
                with test.subTest(precision=precision, kind=kind, case=name):
                    qd = k.gather_qd(state)
                    k.evaluate_state(state)
                    test.assertEqual(states.rates_valid_host(qd, k.timestep(h)), valid)
                    states.check_rates(qd, k.timestep(h))
                    test.assertEqual(not states._rate_flags.numpy().any(), valid)
                    before = snapshot(state)
                    raised = _message(run.reset_state, state, dt=h)
                    finite = np.isfinite(values).all()
                    test.assertEqual(raised, None if valid else message if finite else earlier[kind])
                    if not valid:
                        assert_snapshot(test, state, before)
                state.joint_qd.assign(saved)
                run.reset_state(state, dt=h)
            # The check reads its flags only: no Jacobian or rate payload crosses to the host.
            qd = k.gather_qd(state)
            reads, counted = _counted_reads()
            with counted:
                states.check_rates(qd, k.timestep(h))
                states.report_rates(states._rate_flags.numpy())
            with test.subTest(precision=precision, kind=kind, check="reads"):
                test.assertEqual(len(reads), 1)
                test.assertIs(reads[0], states._rate_flags)
            # A reset reads the rate flags once and neither Jacobian.
            reads, counted = _counted_reads()
            with counted:
                run.reset_state(state, dt=h)
            with test.subTest(precision=precision, kind=kind, check="reads of a reset"):
                test.assertEqual(sum(read is states._rate_flags for read in reads), 1)
                test.assertFalse(any(read is k.jw or read is k.jt for read in reads))
            # A failure is flagged in the world of the failing link or coordinate, and only there.
            values = saved.copy()
            # The last coordinate of the tree: the second revolute joint, or the second hinge.
            values[2 if kind == "basic" else int(run._floating.vs.numpy()[0]) + 7] = 2.0 / h
            state.joint_qd.assign(values)
            qd = k.gather_qd(state)
            k.evaluate_state(state)
            olds = states._rate_flags, k.link_world, k.dof_world
            try:
                for links, dofs, expected in (
                    # The last coordinate turns the last link only: the link check flags the link's world
                    # and the coordinate check the coordinate's.
                    (np.r_[np.zeros(k.bodies - 1), 1], np.zeros(k.count), [1, 1, 0]),
                    (np.r_[np.zeros(k.bodies - 1), 1], np.r_[np.zeros(k.count - 1), 2], [0, 1, 1]),
                    (np.r_[np.zeros(k.bodies - 1), 2], np.r_[np.zeros(k.count - 1), 2], [0, 0, 1]),
                ):
                    states._rate_flags = wp.zeros(3, dtype=int, device=device)
                    k.link_world = wp.array(links.astype(np.int32), device=device)
                    k.dof_world = wp.array(dofs.astype(np.int32), device=device)
                    states.check_rates(qd, k.timestep(h))
                    with test.subTest(precision=precision, kind=kind, case="worlds", dofs=dofs.tolist()):
                        np.testing.assert_array_equal(states._rate_flags.numpy(), expected)
            finally:
                states._rate_flags, k.link_world, k.dof_world = olds
                state.joint_qd.assign(saved)


def test_step_input_checks(test, device):
    """The step reads the outcome of its input checks once and raises what the separate checks raised."""
    for precision in ("fp64", "fp32"):
        _model, run, control, state = _floating_run(device, precision)
        roots, rigid = run._floating, run._rigid
        d, rd = int(roots.vs.numpy()[0]), int(rigid.vs.numpy()[0])
        names = ("joint_f", "joint_target_q", "joint_target_qd")
        control.joint_f.zero_()
        saved = {name: getattr(control, name).numpy().copy() for name in names}
        body_f = state.body_f.numpy().copy()
        nan = float("nan")
        cases = {
            # name: (edits, message, (root torque, rigid torque) after a valid step)
            "no torque": ([("joint_f", d + 1, 0.01)], None, (False, False)),
            "root torque": ([("joint_f", d + 4, 1e-6)], None, (True, False)),
            "rigid torque": ([("joint_f", rd + 5, -1e-6)], None, (False, True)),
            "both torques": ([("joint_f", d + 3, 1e-6), ("joint_f", rd + 3, 1e-6)], None, (True, True)),
            # The flags of the step before are not kept.
            "no torque after torques": ([("joint_f", rd + 1, 0.01)], None, (False, False)),
            "hinge joint_f nan": ([("joint_f", d + 7, nan)], "Invalid articulation control: joint_f", None),
            "rigid joint_f nan": ([("joint_f", rd + 1, nan)], "Invalid articulation control: joint_f", None),
            # The root's own check flags this too; the articulation's check is made first.
            "root joint_f nan": ([("joint_f", d + 2, nan)], "Invalid articulation control: joint_f", None),
            "target nan": ([("joint_target_q", 1, nan)], "Invalid articulation control: joint_target_q", None),
            "target rate nan": (
                [("joint_target_qd", d + 2, nan)],
                "Invalid articulation control: joint_target_qd",
                None,
            ),
            "body torque": ([("body_f", 4, 1.0)], "Articulation requires finite forces and zero spatial torque", None),
            # Two inputs fail: the check made first is the one reported.
            "target nan and body torque": (
                [("joint_target_q", 1, nan), ("body_f", 4, 1.0)],
                "Invalid articulation control: joint_target_q",
                None,
            ),
        }
        for name, (edits, expected, torques) in cases.items():
            for array, index, value in edits:
                target = state.body_f if array == "body_f" else getattr(control, array)
                values = target.numpy()
                values.reshape(-1)[index] = value
                target.assign(values)
            trial = run.create_state(dt=mws.DT)
            trial.assign(state)
            reads, counted = _counted_reads()
            with test.subTest(precision=precision, case=name):
                with counted:
                    raised = _message(run.step, state, trial, control, dt=mws.DT)
                test.assertEqual(raised, expected)
                # None of the input outcomes is read alone ...
                for array in (
                    run._input_status,
                    run._joint_terms.status,
                    roots.control_flags,
                    roots.status,
                    rigid._torque_flag,
                    roots.saturation,
                ):
                    test.assertFalse(any(read is array for read in reads))
                # ... one packet holds the four: input status, joint terms, root flags, rigid torque.
                test.assertEqual(sum(read is run._input_packet._buffer for read in reads), 1)
                if expected is None:
                    test.assertEqual((roots.has_torque, rigid.has_torque), torques)
                    test.assertEqual(run._conservative_energy(), not any(torques) and run._contact.conservative_energy)
            state.body_f.assign(body_f)
            for key, values in saved.items():
                getattr(control, key).assign(values)
    # Control flags per world: [invalid controls, a root torque], in the world of the root. Two roots,
    # and the edited one is the second.
    for precision in ("fp64", "fp32"):
        _model, run, control, _state, _dt = _two_roots(device, precision, steps=1)
        roots = run._floating
        test.assertEqual(roots.count, 2)
        starts = roots.vs.numpy()
        saved = control.joint_f.numpy().copy()
        flags, world = roots.control_flags, roots.world
        roots.control_flags = wp.zeros((3, 2), dtype=int, device=device)
        roots.world = wp.array(np.array([1, 2], dtype=np.int32), device=device)
        try:
            for name, root, offset, value, expected in (
                ("torque, second root", 1, 4, 1e-6, [[0, 0], [0, 0], [0, 1]]),
                ("nonfinite, second root", 1, 1, float("nan"), [[0, 0], [0, 0], [1, 0]]),
                ("torque, first root", 0, 3, -1e-6, [[0, 0], [0, 1], [0, 0]]),
                ("nonfinite, first root", 0, 5, float("inf"), [[0, 0], [1, 1], [0, 0]]),
            ):
                values = saved.copy()
                values[int(starts[root]) + offset] = value
                control.joint_f.assign(values)
                roots.check_controls(control, run._objective)
                with test.subTest(precision=precision, case="worlds", edit=name):
                    np.testing.assert_array_equal(roots.control_flags.numpy(), expected)
        finally:
            roots.control_flags, roots.world = flags, world
            control.joint_f.assign(saved)


def test_driven_root_input_checks(test, device):
    """A driven root's invalid target is named from one more read; its saturation comes with the validation."""
    from newton.tests.test_monolithic_joint_floating_base import make_solver, root_offsets  # noqa: PLC0415
    from newton.tests.test_monolithic_joint_floating_drive import H, _drive_terms_options, driven_chain  # noqa: PLC0415

    # A weak force limit against gravity: the translational drive saturates.
    model = driven_chain(device, force=1e-3, gravity=(0.0, 0.0, -9.81))
    run = make_solver(model, **_drive_terms_options())
    roots = run._floating
    t = root_offsets(model)[3]
    state, control = run.create_state(dt=H), run.create_control()
    for _ in range(2):
        reads, counted = _counted_reads()
        with counted:
            run.step(state, state, control, dt=H)
        test.assertFalse(run.last_stats.rolled_back, run.last_stats)
        for array in (roots.saturation, roots.status, roots.control_flags, run._joint_terms.status):
            test.assertFalse(any(read is array for read in reads))
        report = run.last_stats.variational["floating_root_saturation"]
        test.assertEqual(report, roots.saturation_report())
        test.assertTrue(report[0]["force_limited"])
    # The joint terms hold the targets of the step's control, as a separate snapshot gathers them.
    terms = run._joint_terms
    targets = control.joint_target_q.numpy()
    targets[t + 7 :] = 0.3
    control.joint_target_q.assign(targets)
    run.step(state, state, control, dt=H)
    gathered = terms.target_q.numpy().copy()
    terms.target_q.zero_()
    terms.snapshot_targets(control)
    test.assertGreater(np.abs(terms.target_q.numpy()).max(), 0.0)
    np.testing.assert_array_equal(gathered, terms.target_q.numpy())
    saved = {name: getattr(control, name).numpy().copy() for name in ("joint_f", "joint_target_q")}
    body_f = state.body_f.numpy().copy()
    unit = "Floating root joint 'free': a driven root's target quaternion must be unit (within 1e-5)"
    for name, edits, expected in (
        ("target quaternion", [("joint_target_q", t + 6, 2.0)], unit),
        # The checks in their order: the joint terms, the roots, then the body torque.
        ("target quaternion and body torque", [("joint_target_q", t + 6, 2.0), ("body_f", 4, 1.0)], unit),
        ("body torque", [("body_f", 4, 1.0)], "Articulation requires finite forces and zero spatial torque"),
    ):
        for array, index, value in edits:
            target = state.body_f if array == "body_f" else getattr(control, array)
            values = target.numpy()
            values.reshape(-1)[index] = value
            target.assign(values)
        before = snapshot(state)
        reads, counted = _counted_reads()
        with test.subTest(case=name):
            with counted:
                test.assertEqual(_message(run.step, state, state, control, dt=H), expected)
            # Naming the root and the field takes one more read, of the per-root status.
            test.assertEqual(sum(read is roots.status for read in reads), int(expected == unit))
            assert_snapshot(test, state, before)
        state.body_f.assign(body_f)
        for key, values in saved.items():
            getattr(control, key).assign(values)
    run.step(state, state, control, dt=H)
    test.assertFalse(run.last_stats.rolled_back, run.last_stats)
    # The joint terms are reported before the roots: a driven hinge with joint_f, and a root target
    # that is not a unit quaternion.
    import newton  # noqa: PLC0415

    model = driven_chain(device)
    for name, value in (("joint_target_ke", 5.0), ("joint_effort_limit", 10.0)):
        values = getattr(model, name).numpy()
        values[6] = value
        getattr(model, name).assign(values)
    modes = model.joint_target_mode.numpy()
    modes[6] = int(newton.JointTargetMode.POSITION_VELOCITY)
    model.joint_target_mode.assign(modes)
    run = make_solver(model, **_drive_terms_options())
    t = root_offsets(model)[3]
    state, control = run.create_state(dt=H), run.create_control()
    efforts, targets = control.joint_f.numpy(), control.joint_target_q.numpy()
    targets[t + 6] = 2.0
    control.joint_target_q.assign(targets)
    with test.subTest(case="root target alone"):
        test.assertEqual(_message(run.step, state, state, control, dt=H), unit)
    efforts[6] = 0.5
    control.joint_f.assign(efforts)
    with test.subTest(case="joint terms before the roots"):
        test.assertEqual(_message(run.step, state, state, control, dt=H), "Duplicate driven joint_f")


def test_checks_take_worlds_from_the_partition(test, device):
    """Every check flags into the worlds of the state's partition; there is no second map to keep in step."""
    from newton._src.solvers.monolithic.world_fields import WorldPartition  # noqa: PLC0415

    _model, run, _control, _state, _dt = _checked_run(device, "fp32", "floating", steps=1)
    worlds, k, rigid, roots, terms = run._states.worlds, run._kinematics, run._rigid, run._floating, run._joint_terms
    test.assertIs(k.tree_world, worlds.world("tree"))
    test.assertIs(k.link_world, worlds.world("link"))
    test.assertIs(k.dof_world, worlds.world("tree_dof"))
    test.assertIs(rigid.world, worlds.world("rigid"))
    test.assertIs(roots.world, worlds.world("floating_root"))
    test.assertIs(terms.dof_world, worlds.world("joint_dof"))
    for flags in (
        k.inertia_flags,
        run._states._rate_flags,
        run._states._particle_status,
        run._states._layout_status,
        run._states._validation_status,
        rigid.state_flags,
        rigid._torque_flag,
        roots.state_flags,
        roots.coordinate_flags,
        roots.control_flags,
        terms.status,
        run._input_status,
    ):
        test.assertEqual(flags.shape[0], worlds.count)
    # A partition of three worlds gives every check three rows of flags and its own maps.
    sizes = {
        "tree": k.tree_count,
        "link": k.bodies,
        "tree_dof": k.count,
        "rigid": rigid.count,
        "floating_root": roots.count,
        "joint_dof": run.model.joint_dof_count,
    }
    # The trees stay in the world of their bodies (world 0 of the three): the kinematics refuse another
    # (``test_tree_partition_follows_the_bodies``). The other classes are spread over the worlds.
    trees = k.element_worlds(3)
    partition = WorldPartition(3, device=device)
    for element_class, size in sizes.items():
        partition.declare(element_class, size, trees.get(element_class, np.arange(size) % 3))
    bound = [(k, ("inertia_flags",)), (rigid, ("state_flags", "_torque_flag")), (terms, ("status",))]
    bound.append((roots, ("state_flags", "coordinate_flags", "control_flags")))
    try:
        for owner, names in bound:
            owner.bind_worlds(partition)
            test.assertEqual(owner.world_count, 3)
            for name in names:
                test.assertEqual(getattr(owner, name).shape[0], 3, name)
        test.assertIs(k.tree_world, partition.world("tree"))
        test.assertIs(rigid.world, partition.world("rigid"))
        test.assertIs(roots.world, partition.world("floating_root"))
        test.assertIs(terms.dof_world, partition.world("joint_dof"))
        # A partition that does not hold the checked elements is refused.
        other = WorldPartition(3, device=device)
        for element_class, size in sizes.items():
            other.declare(element_class, size + 1, np.arange(size + 1) % 3)
        for owner, _ in bound:
            with test.assertRaisesRegex(ValueError, "World partition does not hold"):
                owner.bind_worlds(other)
        for owner, _ in bound:
            with test.assertRaisesRegex(ValueError, "World partition does not hold"):
                owner.bind_worlds(WorldPartition(3, device=device))
    finally:
        for owner, _ in bound:
            owner.bind_worlds(worlds)
    test.assertIs(k.tree_world, worlds.world("tree"))


def test_tree_partition_follows_the_bodies(test, device):
    """The partition bound to the tree kinematics puts every tree in the world of its bodies, or is refused."""
    from newton._src.solvers.monolithic.world_fields import WorldPartition  # noqa: PLC0415

    batch = [2, 0, 1]
    model = mws.build_model("floating", batch, device=device)
    run = mws.make_solver(model, "floating", precision="fp32", use_cuda_graph=False)
    k, worlds = run._kinematics, run._states.worlds
    expected = k.element_worlds(len(batch))
    # The fixture: one tree in each world, and the solver's partition is the one of the bodies.
    test.assertEqual(sorted(expected["tree"].tolist()), list(range(len(batch))))
    for element_class in ("tree", "link", "tree_dof"):
        np.testing.assert_array_equal(worlds.world(element_class).numpy(), expected[element_class])

    def partition(changed=None):
        """A partition of the trees' elements, with one class moved to the next world."""
        result = WorldPartition(len(batch), device=device)
        for element_class, values in expected.items():
            if element_class != "tree_joint":
                moved = (values + 1) % len(batch) if element_class == changed else values
                result.declare(element_class, len(values), moved)
        return result

    try:
        # A partition that names the same worlds is taken, whoever made it.
        same = partition()
        k.bind_worlds(same)
        test.assertIs(k.tree_world, same.world("tree"))
        for element_class in ("tree", "link", "tree_dof"):
            with test.subTest(moved=element_class):
                message = f"World partition puts a {element_class} element of the trees in another world"
                with test.assertRaisesRegex(ValueError, message):
                    k.bind_worlds(partition(element_class))
                # A refused partition leaves the bound one in place.
                test.assertIs(k.tree_world, same.world("tree"))
    finally:
        k.bind_worlds(worlds)
    # One world holds every tree, whatever worlds the Model gives its bodies.
    single = mws.make_solver(mws.build_model("floating", [2], device=device), "floating", precision="fp32")
    np.testing.assert_array_equal(single._kinematics.tree_world.numpy(), 0)


def test_check_launches_use_class_worlds(test, device):
    """Every check is launched with the world map of its elements' class and the element's width."""
    from newton._src.solvers.monolithic import coupled_kernels, floating, joint_parameters, rigid  # noqa: PLC0415
    from newton._src.solvers.monolithic.world_fields import STANDARD  # noqa: PLC0415
    from newton.tests.test_monolithic_joint_floating_base import make_solver  # noqa: PLC0415
    from newton.tests.test_monolithic_joint_floating_drive import H, _drive_terms_options, driven_chain  # noqa: PLC0415

    launch = wp.launch

    def recorded(call):
        """The (kernel, inputs) of every launch ``call`` makes."""
        launches = []

        def record(kernel, dim, inputs=(), *args, **kwargs):
            launches.append((kernel, list(inputs)))
            return launch(kernel, dim, inputs, *args, **kwargs)

        with patch.object(wp, "launch", record):
            call()
        return launches

    def of(launches, kernel):
        found = [inputs for launched, inputs in launches if launched is kernel]
        test.assertTrue(found, kernel.key)
        return found

    # One world, and three in an order that is not that of their indices: the same launches, each with
    # the map of its class over all the worlds.
    for batch in ([0], [2, 0, 1]):
        # Without graphs every validation launches its kernels (a captured graph replays them).
        model = mws.build_model("floating", batch, device=device)
        run = mws.make_solver(model, "floating", precision="fp32", use_cuda_graph=False)
        control, state = run.create_control(), run.create_state(dt=mws.DT)
        mws.set_control(control, "floating", batch, 0)
        run.step(state, state, control, dt=mws.DT)
        states, worlds, history = run._states, run._states.worlds, state._monolithic_coupled
        launches = recorded(lambda states=states, state=state: states.validate(state))
        arrays = {name: value for name, value in vars(history).items() if isinstance(value, wp.array)}
        arrays.update({name: getattr(state, name) for name in STANDARD if getattr(state, name, None) is not None})
        fields = {array.ptr: (name, array) for name, array in arrays.items() if array.size}
        seen = set()
        for values, width, world, _flags, _slot in of(launches, state_checks.finite_in_world):
            name, array = fields[values.ptr]
            element_class = states.classes.get(name) or STANDARD[name]
            with test.subTest(worlds=len(batch), field=name):
                test.assertIs(world, worlds.world(element_class))
                # The map names every world of the batch: no class is left on one world.
                test.assertEqual(sorted(set(world.numpy().tolist())), list(range(len(batch))))
                # The values of one element: the scalars of its type, times the columns of a 2-D field.
                test.assertEqual(width * array.shape[0], values.size)
                test.assertEqual(world.shape[0], array.shape[0])
            seen.add(element_class)
        test.assertLessEqual(
            {"joint_coord", "joint_dof", "body", "tree_joint", "link", "rigid", "floating_root", "world"}, seen
        )
        (inputs,) = of(launches, state_checks.history_check)
        test.assertIs(inputs[6], state.joint_q)
        test.assertIs(inputs[7], state.joint_qd)
        test.assertIs(inputs[10], worlds.world("joint_coord"))
        test.assertIs(inputs[11], worlds.world("joint_dof"))
        (inputs,) = of(launches, state_checks.particle_check)
        test.assertIs(inputs[11], worlds.world("particle"))
        (inputs,) = of(launches, articulation._tree_inertia_positive)
        test.assertIs(inputs[2], worlds.world("tree"))
        (inputs,) = of(launches, rigid._validate_state)
        test.assertIs(inputs[16], worlds.world("rigid"))
        (inputs,) = of(launches, floating._validate_roots)
        test.assertIs(inputs[8], worlds.world("floating_root"))
        # The checks before a step starts.
        launches = recorded(lambda run=run, state=state, control=control: run.step(state, state, control, dt=mws.DT))
        (inputs,) = of(launches, coupled_kernels.freeze_step_forces)
        test.assertIs(inputs[6], control.joint_f)
        test.assertIs(inputs[7], control.joint_target_q)
        test.assertIs(inputs[11], worlds.world("joint_dof"))
        test.assertEqual(control.joint_target_q.size, model.joint_coord_count)
        test.assertNotEqual(model.joint_coord_count, model.joint_dof_count)
        test.assertIs(inputs[12], worlds.world("joint_coord"))
        test.assertIs(inputs[13], worlds.world("body"))
        (inputs,) = of(launches, floating._snapshot_controls)
        test.assertIs(inputs[13], worlds.world("floating_root"))
        (inputs,) = of(launches, rigid._freeze_forces)
        test.assertIs(inputs[9], worlds.world("rigid"))
    # Joint terms, on a chain with driven joints; and the checks of a reset.
    driven = make_solver(driven_chain(device), precision="fp32", use_cuda_graph=False, **_drive_terms_options())
    control, state = driven.create_control(), driven.create_state(dt=H)
    worlds = driven._states.worlds
    launches = recorded(lambda: driven.step(state, state, control, dt=H))
    (inputs,) = of(launches, joint_parameters._validate_joint_term_inputs)
    test.assertIs(inputs[6], worlds.world("joint_dof"))
    launches = recorded(lambda: driven.reset_state(state, dt=H))
    (inputs,) = of(launches, articulation_state._check_link_rates)
    test.assertIs(inputs[6], worlds.world("link"))
    (inputs,) = of(launches, articulation_state._check_revolute_rates)
    test.assertIs(inputs[4], worlds.world("tree_dof"))
    (inputs,) = of(launches, floating._validate_coordinates)
    test.assertIs(inputs[4], worlds.world("floating_root"))


def test_state_checks_flag_their_world(test, device):
    """Each state and input check kernel flags a failure in the world of its element, on three worlds."""
    from newton._src.solvers.monolithic import coupled_kernels, joint_parameters, rigid  # noqa: PLC0415

    def ints(values):
        return wp.array(np.asarray(values, dtype=np.int32), dtype=int, device=device)

    def flags_of(kernel, dim, inputs, shape):
        flags = wp.zeros(shape, dtype=int, device=device)
        wp.launch(kernel, dim, [*inputs, flags], device=device)
        return flags.numpy()

    def rows(shape, entries):
        expected = np.zeros(shape, dtype=np.int32)
        for index, value in entries.items():
            expected[index] = value
        return expected

    nan = float("nan")
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        vector = wp.vec3d if dtype == wp.float64 else wp.vec3

        def reals(values, dtype=dtype, native=native):
            return wp.array(np.asarray(values, dtype=native), dtype=dtype, device=device)

        def vectors(values, vector=vector, native=native):
            return wp.array(np.asarray(values, dtype=native).reshape(-1, 3), dtype=vector, device=device)

        with test.subTest(dtype=native.__name__, kernel="finite"):
            # Four elements of three values; the element with the NaN is the last, in world 1.
            values = np.arange(12.0)
            values[10] = nan
            world = ints([2, 0, 0, 1])
            for slot in (0, 4):
                result = wp.zeros((3, 5), dtype=int, device=device)
                wp.launch(state_checks.finite_in_world, 12, [reals(values), 3, world, result, slot], device=device)
                np.testing.assert_array_equal(result.numpy(), rows((3, 5), {(1, slot): 1}))
            # The world is the element's, not the value's: value 4 is in the second element, of world 0.
            second = np.arange(12.0)
            second[4] = float("inf")
            result = wp.zeros((3, 5), dtype=int, device=device)
            wp.launch(state_checks.finite_in_world, 12, [reals(second), 3, world, result, 1], device=device)
            np.testing.assert_array_equal(result.numpy(), rows((3, 5), {(0, 1): 1}))
            result = wp.zeros((3, 5), dtype=int, device=device)
            wp.launch(state_checks.finite_in_batch, 12, [reals(values), result, 2], device=device)
            np.testing.assert_array_equal(result.numpy(), rows((3, 5), {(slice(None), 2): 1}))
            wp.launch(state_checks.finite_in_world, 12, [reals(np.arange(12.0)), 3, world, result, 2], device=device)
            np.testing.assert_array_equal(result.numpy(), rows((3, 5), {(slice(None), 2): 1}))

        with test.subTest(dtype=native.__name__, kernel="history"):
            digest = np.arange(32, dtype=np.uint8)
            q, qd = np.arange(7.0), np.arange(5.0) + 10.0
            coord_world, dof_world = ints([0, 0, 1, 1, 1, 2, 2]), ints([0, 1, 1, 2, 2])
            valid = {
                "version": [3],
                "valid": [1, 1, 1],
                "dt": [1e-3, 1e-3, 1e-3],
                "digest": digest,
                "bound_q": q,
                "bound_qd": qd,
            }
            base = 2
            for name, edit, expected in (
                ("valid", {}, {}),
                ("version", {"version": [4]}, {(slice(None), base): 1}),
                ("valid flag of world 2", {"valid": [1, 1, 0]}, {(2, base): 1}),
                ("time step of world 1", {"dt": [1e-3, 0.0, 1e-3]}, {(1, base + 1): 1}),
                ("digest", {"digest": digest[::-1]}, {(slice(None), base + 1): 1}),
                ("coordinate of world 1", {"bound_q": np.where(np.arange(7) == 4, -1.0, q)}, {(1, base + 2): 1}),
                ("rate of world 2", {"bound_qd": np.where(np.arange(5) == 3, -1.0, qd)}, {(2, base + 2): 1}),
                ("nan coordinate of world 2", {"bound_q": np.where(np.arange(7) == 6, nan, q)}, {(2, base + 2): 1}),
            ):
                v = {**valid, **edit}
                result = wp.zeros((3, base + 3), dtype=int, device=device)
                wp.launch(
                    state_checks.history_check,
                    32,
                    [
                        ints(v["version"]),
                        ints(v["valid"]),
                        reals(v["dt"]),
                        wp.array(np.ascontiguousarray(v["digest"]), dtype=wp.uint8, device=device),
                        wp.array(digest, dtype=wp.uint8, device=device),
                        3,
                        reals(q),
                        reals(qd),
                        reals(v["bound_q"]),
                        reals(v["bound_qd"]),
                        coord_world,
                        dof_world,
                        result,
                        base,
                    ],
                    device=device,
                )
                np.testing.assert_array_equal(result.numpy(), rows((3, base + 3), expected), err_msg=name)

        with test.subTest(dtype=native.__name__, kernel="particles"):
            x = np.arange(18.0).reshape(6, 3)
            v = np.zeros((6, 3))
            v[1] = (0.5, 0.0, 0.0)
            particle_world = ints([0, 0, 1, 1, 2, 2])
            ids, fixed = [3, 4], x[[3, 4]]
            valid = {
                "x": x,
                "v": v,
                "fixed": fixed,
                "bound_x": x,
                "bound_v": v,
                "precision": [64],
                "valid": [1, 0, 1],
                "generation": [5, 0, 2],
            }
            moved = x.copy()
            moved[4, 1] += 1.0
            fast = v.copy()
            fast[3, 2] = 0.25
            for name, edit, expected in (
                ("valid", {}, {}),
                # A fixed particle that moved has also left its bound position.
                ("fixed particle of world 2 moved", {"x": moved}, {(2, 0): 1, (2, 2): 1}),
                ("fixed particle of world 1 has a velocity", {"v": fast}, {(1, 0): 1, (1, 2): 1}),
                ("precision", {"precision": [32]}, {(slice(None), 1): 1}),
                ("bound position of world 0", {"bound_x": np.where(np.arange(6)[:, None] == 1, -1.0, x)}, {(0, 2): 1}),
                ("bound velocity of world 2", {"bound_v": np.where(np.arange(6)[:, None] == 5, 9.0, v)}, {(2, 2): 1}),
                ("force record of world 1", {"valid": [1, 2, 1], "generation": [5, 3, 2]}, {(1, 3): 1}),
                ("generation of world 2", {"generation": [5, 0, 0]}, {(2, 3): 1}),
                ("negative generation of world 1", {"generation": [5, -1, 2]}, {(1, 3): 1}),
            ):
                a = {**valid, **edit}
                result = wp.zeros((3, 4), dtype=int, device=device)
                wp.launch(
                    state_checks.particle_check,
                    6,
                    [
                        vectors(a["x"]),
                        vectors(a["v"]),
                        ints(ids),
                        vectors(a["fixed"]),
                        vectors(a["bound_x"]),
                        vectors(a["bound_v"]),
                        ints(a["precision"]),
                        64,
                        ints(a["valid"]),
                        wp.array(np.asarray(a["generation"], dtype=np.int64), dtype=wp.int64, device=device),
                        True,
                        particle_world,
                        result,
                    ],
                    device=device,
                )
                np.testing.assert_array_equal(result.numpy(), rows((3, 4), expected), err_msg=name)

        with test.subTest(dtype=native.__name__, kernel="equal"):
            result = wp.zeros((3, 2), dtype=int, device=device)
            wp.launch(
                state_checks.equal_in_batch, 4, [ints([1, 2, 3, 4]), ints([1, 2, 3, 4]), result, 1], device=device
            )
            np.testing.assert_array_equal(result.numpy(), 0)
            wp.launch(
                state_checks.equal_in_batch, 4, [ints([1, 2, 0, 4]), ints([1, 2, 3, 4]), result, 1], device=device
            )
            np.testing.assert_array_equal(result.numpy(), rows((3, 2), {(slice(None), 1): 1}))

        with test.subTest(dtype=native.__name__, kernel="step inputs"):
            # Three worlds of one body and two DOFs; targets follow the DOFs here. The trees list the
            # Model's bodies in another order: the world is the Model body's.
            dof_world, body_world = ints([0, 0, 1, 1, 2, 2]), ints([0, 1, 2])
            target_world = ints([2, 2, 1, 1, 0, 0])
            valid = {
                "body_f": np.zeros((3, 6), dtype=np.float32),
                "gravity": np.tile((0.0, 0.0, -9.81), (3, 1)).astype(np.float32),
                "joint_f": np.zeros(6, dtype=np.float32),
                "target_q": np.zeros(6, dtype=np.float32),
                "target_qd": np.zeros(6, dtype=np.float32),
            }

            def edited(name, index, value, valid=valid):
                values = valid[name].copy()
                values[index] = value
                return {name: values}

            for name, edit, expected in (
                ("valid", {}, {}),
                ("joint_f of world 1", edited("joint_f", 3, nan), {(1, 0): 1}),
                ("target of world 2", edited("target_q", 1, nan), {(2, 1): 1}),
                ("target rate of world 2", edited("target_qd", 5, float("inf")), {(2, 2): 1}),
                ("gravity of world 1", edited("gravity", (1, 2), nan), {(1, 3): 1}),
                ("body force of world 2", edited("body_f", (2, 0), nan), {(2, 3): 1}),
                ("body torque of world 1", edited("body_f", (1, 4), 0.5), {(1, 3): 1}),
            ):
                a = {**valid, **edit}
                force = wp.zeros(3, dtype=vector, device=device)
                joint_force = wp.zeros(6, dtype=dtype, device=device)
                result = wp.zeros((3, 4), dtype=int, device=device)
                wp.launch(
                    coupled_kernels.freeze_step_forces,
                    6,
                    [
                        wp.array(a["body_f"], dtype=wp.spatial_vector, device=device),
                        wp.array(a["gravity"], dtype=wp.vec3, device=device),
                        reals([1.0, 2.0, 3.0]),
                        ints([0, 1, 2]),
                        ints([2, 0, 1]),
                        ints(np.arange(6)),
                        wp.array(a["joint_f"], dtype=float, device=device),
                        wp.array(a["target_q"], dtype=float, device=device),
                        wp.array(a["target_qd"], dtype=float, device=device),
                        force,
                        joint_force,
                        dof_world,
                        target_world,
                        body_world,
                        result,
                    ],
                    device=device,
                )
                np.testing.assert_array_equal(result.numpy(), rows((3, 4), expected), err_msg=name)

        with test.subTest(dtype=native.__name__, kernel="joint terms"):
            # Four terms on DOFs 1, 2, 4, 5 of six; the DOFs of world 0 carry no term.
            dof_map, target_map, driven = ints([1, 2, 4, 5]), ints([1, 2, 4, 5]), ints([0, 1, 0, 1])
            dof_world = ints([0, 0, 1, 1, 2, 2])
            for name, edit, expected in (
                ("valid", {}, [0, 0, 0]),
                ("target of world 2", {"q": (4, nan)}, [0, 0, 1]),
                ("target rate of world 1", {"v": (2, nan)}, [0, 1, 0]),
                ("joint_f of world 0, not a term", {"f": (0, nan)}, [0, 0, 0]),
                ("joint_f on a driven DOF of world 2", {"f": (5, 0.5)}, [0, 0, 2]),
                ("joint_f on a free DOF of world 2", {"f": (4, 0.5)}, [0, 0, 0]),
                ("nonfinite in world 1, duplicate in world 2", {"v": (2, nan), "f": (5, 0.5)}, [0, 1, 2]),
            ):
                arrays = {key: np.zeros(6, dtype=np.float32) for key in ("q", "v", "f")}
                for key, (index, value) in edit.items():
                    arrays[key][index] = value
                result = flags_of(
                    joint_parameters._validate_joint_term_inputs,
                    4,
                    [
                        *(wp.array(arrays[key], dtype=float, device=device) for key in ("q", "v", "f")),
                        target_map,
                        dof_map,
                        driven,
                        dof_world,
                    ],
                    3,
                )
                np.testing.assert_array_equal(result, expected, err_msg=name)

        with test.subTest(dtype=native.__name__, kernel="step inputs, more gravity entries than worlds"):
            # A Model of three Newton worlds whose actors the solver holds as one world.
            gravity = np.tile((0.0, 0.0, -9.81), (3, 1)).astype(np.float32)
            gravity[2, 1] = nan
            result = wp.zeros((1, 4), dtype=int, device=device)
            wp.launch(
                coupled_kernels.freeze_step_forces,
                6,
                [
                    wp.array(np.zeros((3, 6), dtype=np.float32), dtype=wp.spatial_vector, device=device),
                    wp.array(gravity, dtype=wp.vec3, device=device),
                    reals([1.0, 2.0, 3.0]),
                    ints([0, 1, 2]),
                    ints([2, 0, 1]),
                    ints(np.arange(6)),
                    *(wp.zeros(6, dtype=float, device=device) for _ in range(3)),
                    wp.zeros(3, dtype=vector, device=device),
                    wp.zeros(6, dtype=dtype, device=device),
                    ints(np.zeros(6)),
                    ints(np.zeros(6)),
                    ints(np.zeros(3)),
                    result,
                ],
                device=device,
            )
            np.testing.assert_array_equal(result.numpy(), [[0, 0, 0, 1]])

        with test.subTest(dtype=native.__name__, kernel="rigid history"):
            # Three bodies in worlds 1, 2, 0. Every world has its own time step and predictor sign,
            # and each body's symmetric rate makes its relative rotation orthogonal for its world's.
            body_world = [1, 2, 0]
            steps, published = np.array([1e-3, 0.2, 0.05]), np.array([0, 1, 1])
            axes = np.array([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])
            omega, vsym = np.zeros((3, 3)), np.zeros((3, 6))
            for body, world in enumerate(body_world):
                h, sign = steps[world], -1.0 if published[world] else 1.0
                rate = 0.1 / h * axes[body]
                cross = np.array([[0, -rate[2], rate[1]], [rate[2], 0, -rate[0]], [-rate[1], rate[0], 0]])
                symmetric = sign * h * (cross @ cross) / (1 + np.sqrt(1 - h * h * rate @ rate))
                relative = np.eye(3) + sign * h * (cross + symmetric)
                np.testing.assert_allclose(relative @ relative.T, np.eye(3), atol=1e-13)
                # The other sign, or twice the step, is far from orthogonal.
                for other in (
                    np.eye(3) - sign * h * (cross + symmetric),
                    np.eye(3) + sign * 2 * h * (cross + symmetric),
                ):
                    test.assertGreater(abs(other @ other.T - np.eye(3)).max(), 1e-3)
                omega[body] = rate
                vsym[body] = [symmetric[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
            quaternion = wp.quatd if dtype == wp.float64 else wp.quat
            identity = np.tile((0.0, 0.0, 0.0, 1.0), (3, 1))
            centers = np.arange(9.0).reshape(3, 3)
            mirror = np.hstack([centers, identity])

            def history_flags(
                step_of_world,
                published_of_world,
                dtype=dtype,
                state=(identity, centers, mirror, vsym, omega, body_world, quaternion, native),
            ):
                identity, centers, mirror, vsym, omega, body_world, quaternion, native = state
                rotations = wp.array(identity.astype(native), dtype=quaternion, device=device)
                com = vectors(centers)
                tolerance = 1e-10 if dtype == wp.float64 else 1e-6
                flags = wp.zeros((3, 4), dtype=int, device=device)
                wp.launch(
                    rigid._validate_state,
                    3,
                    [
                        rotations,
                        com,
                        rotations,
                        com,
                        wp.array(vsym.astype(native), dtype=dtype, device=device),
                        vectors(omega),
                        reals(step_of_world),
                        ints(published_of_world),
                        wp.array(mirror.astype(native), dtype=dtype, device=device),
                        wp.zeros((3, 6), dtype=dtype, device=device),
                        reals(mirror.ravel()),
                        reals(np.zeros(18)),
                        ints([0, 7, 14]),
                        ints([0, 6, 12]),
                        dtype(tolerance),
                        wp.float64(tolerance),
                        ints(body_world),
                        flags,
                    ],
                    device=device,
                )
                return flags.numpy()

            np.testing.assert_array_equal(history_flags(steps, published), 0)
            # The step of world 2 doubled: only its body, the second, fails.
            np.testing.assert_array_equal(history_flags(steps * [1, 1, 2], published), rows((3, 4), {(2, 1): 1}))
            # The predictor sign of world 1 flipped: only its body, the first, fails.
            np.testing.assert_array_equal(history_flags(steps, [0, 0, 1]), rows((3, 4), {(1, 1): 1}))
            np.testing.assert_array_equal(history_flags(steps, [1, 1, 1]), rows((3, 4), {(0, 1): 1}))

        with test.subTest(dtype=native.__name__, kernel="rigid forces"):
            # Three rigid bodies on Model bodies 2, 0, 1, each with six DOFs.
            bodies, dofs, rigid_world = ints([2, 0, 1]), ints([12, 0, 6]), ints([1, 2, 0])
            for name, body_f, joint_f, expected in (
                ("valid", None, None, [0, 0, 0]),
                ("force only", (0, 1, 2.0), (12, 3.0), [0, 0, 0]),
                ("body torque on the second body", (0, 4, 0.5), None, [0, 0, 1]),
                ("joint torque on the third body", None, (6 + 5, -0.5), [1, 0, 0]),
                ("joint torque on the first body", None, (12 + 3, 1e-6), [0, 1, 0]),
            ):
                wrench, efforts = np.zeros((3, 6), dtype=np.float32), np.zeros(18, dtype=np.float32)
                if body_f is not None:
                    wrench[body_f[0], body_f[1]] = body_f[2]
                if joint_f is not None:
                    efforts[joint_f[0]] = joint_f[1]
                result = flags_of(
                    rigid._freeze_forces,
                    3,
                    [
                        wp.array(wrench, dtype=wp.spatial_vector, device=device),
                        wp.array(efforts, dtype=float, device=device),
                        wp.array(np.zeros((1, 3), dtype=np.float32), dtype=wp.vec3, device=device),
                        ints([0, 0, 0]),
                        bodies,
                        dofs,
                        reals([1.0, 2.0, 3.0]),
                        wp.zeros(3, dtype=vector, device=device),
                        wp.zeros(3, dtype=vector, device=device),
                        rigid_world,
                    ],
                    3,
                )
                np.testing.assert_array_equal(result, expected, err_msg=name)


def test_step_start_checks(test, device):
    """A step reads the checks of its states and inputs once and raises them in the order they are made."""
    state_nan = "Nonfinite articulation state: body_f"
    output_nan = "Nonfinite articulation state: joint_qd"
    control_nan = "Invalid articulation control: joint_f"
    for precision, kind in itertools.product(("fp64", "fp32"), ("basic", "floating")):
        _model, run, control, state, dt = _checked_run(device, precision, kind)
        saved = control.joint_f.numpy().copy()

        def poisoned(array, index=0):
            values = array.numpy()
            values.reshape(-1)[index] = np.nan
            array.assign(values)

        # name: (incoming state, output state, control), each None, "nan" or "structure"; the message
        cases = {
            "valid": ((None, None, None), None),
            "incoming state": (("nan", None, None), state_nan),
            "output state": ((None, "nan", None), output_nan),
            "control": ((None, None, "nan"), control_nan),
            "incoming before output": (("nan", "nan", None), state_nan),
            "incoming before control": (("nan", None, "nan"), state_nan),
            "output before control": ((None, "nan", "nan"), output_nan),
            "incoming before the output's structure": (("nan", "structure", None), state_nan),
            "the output's structure": ((None, "structure", "nan"), "Invalid articulation state array: body_qd"),
            "incoming before the control's shape": (("nan", None, "structure"), state_nan),
            "output before the control's shape": ((None, "nan", "structure"), output_nan),
            "the control's shape": ((None, None, "structure"), control_nan),
        }
        for name, ((bad_in, bad_out, bad_control), expected) in cases.items():
            source, target = run.create_state(dt=dt), run.create_state(dt=dt)
            source.assign(state)
            target.assign(state)
            if bad_in:
                poisoned(source.body_f)
            if bad_out == "nan":
                poisoned(target.joint_qd, 1)
            elif bad_out:
                target.body_qd = wp.zeros(1, dtype=wp.spatial_vector, device=device)
            given = control
            if bad_control == "nan":
                poisoned(control.joint_f, 1)
            elif bad_control:
                given = run.create_control()
                given.joint_f = wp.zeros(control.joint_f.size + 1, dtype=float, device=device)
            before = snapshot(target)
            reads, counted = _counted_reads()
            with test.subTest(precision=precision, kind=kind, case=name):
                with counted:
                    raised = _message(run.step, source, target, given, dt=dt)
                test.assertEqual(raised, expected)
                # One read before the step starts, whatever is checked: two states and the inputs.
                test.assertEqual(sum(read is run._input_packet._buffer for read in reads), 1)
                if expected is not None:
                    # Nothing but the packet is read, and the output state is not touched.
                    test.assertEqual(len(reads), 1)
                    if bad_out != "structure":
                        assert_snapshot(test, target, before)
            control.joint_f.assign(saved)
        # After the rejections a step of the untouched state still succeeds.
        run.step(state, state, control, dt=dt)
        test.assertFalse(run.last_stats.rolled_back, run.last_stats)


def test_material_history_after_device_checks(test, device):
    """The host check of the material history is made after the device checks have passed."""
    from newton.tests.test_monolithic_material_state import scene as material_scene  # noqa: PLC0415

    _, run = material_scene(
        mechanical=True,
        rigid=True,
        tet=True,
        precision="fp32",
        device=device,
        pcg_mode="production",
        use_cuda_graph=device.is_cuda,
    )
    state, control = run.create_state(dt=0.001), run.create_control()
    run.step(state, state, control, dt=0.001)
    states, history = run._states, state._monolithic_coupled
    states.validate(state)
    cable = "Cable coordinates/frames changed; explicitly reset coupled history"
    particles = "Particle coordinates/rates changed; explicitly reset coupled history"
    theta, bound_x = history.cable_bound_theta.numpy().copy(), history.bound_x.numpy().copy()
    history.cable_bound_theta.assign(theta + 1.0)
    test.assertEqual(_message(states.validate, state), cable)
    history.bound_x.fill_(history.bound_x.dtype(7.0))
    test.assertEqual(_message(states.validate, state), particles)
    # The step makes the same checks in the same order, before it starts.
    test.assertEqual(_message(run.step, state, state, control, dt=0.001), particles)
    history.bound_x.assign(bound_x)
    test.assertEqual(_message(run.step, state, state, control, dt=0.001), cable)
    history.cable_bound_theta.assign(theta)
    # With a distinct output state: the incoming state's material history comes before anything of
    # the output state, and the output state's before the shape of a control array.
    wrong_shape = run.create_control()
    wrong_shape.joint_f = wp.zeros(control.joint_f.size + 1, dtype=float, device=device)
    for name, edit_source, edit_target, given, expected in (
        ("incoming history, output values", "cable", "nan", control, cable),
        ("incoming history, output structure", "cable", "structure", control, cable),
        ("output history, control shape", None, "cable", wrong_shape, cable),
        ("output values, control shape", None, "nan", wrong_shape, "Nonfinite articulation state: body_f"),
        ("control shape alone", None, None, wrong_shape, "Invalid articulation control: joint_f"),
    ):
        source, target = run.create_state(dt=0.001), run.create_state(dt=0.001)
        source.assign(state)
        target.assign(state)
        for edited, kind in ((source, edit_source), (target, edit_target)):
            if kind == "cable":
                edited._monolithic_coupled.cable_bound_theta.assign(theta + 1.0)
            elif kind == "nan":
                values = edited.body_f.numpy()
                values.reshape(-1)[0] = np.nan
                edited.body_f.assign(values)
            elif kind == "structure":
                edited.body_qd = wp.zeros(1, dtype=wp.spatial_vector, device=device)
        with test.subTest(case=name):
            test.assertEqual(_message(run.step, source, target, given, dt=0.001), expected)
    run.step(state, state, control, dt=0.001)
    test.assertFalse(run.last_stats.rolled_back, run.last_stats)


def test_close_is_isclose(test, device):
    """The mirror comparison of the device checks is ``numpy.isclose``, nonfinite values included."""
    for dtype, native, tolerance in ((wp.float64, np.float64, 1e-10), (wp.float32, np.float32, 1e-6)):
        inf, nan = float("inf"), float("nan")
        scale = 1.0 + tolerance
        points = [0.0, 0.5 * tolerance, 3 * tolerance, 1.0, 1.0 + 0.5 * tolerance, 1.0 + 6 * tolerance, -1.0]
        points += [1e8, 1e8 * scale, 1e8 * (1.0 + 8 * tolerance), inf, -inf, nan]
        values, expected = (grid.ravel().astype(native) for grid in np.meshgrid(points, points, indexing="ij"))
        close = wp.zeros(values.size, dtype=int, device=device)
        wp.launch(
            _close_values,
            values.size,
            [
                wp.array(values, dtype=dtype, device=device),
                wp.array(expected, dtype=dtype, device=device),
                dtype(tolerance),
                close,
            ],
            device=device,
        )
        with np.errstate(invalid="ignore"):
            reference = np.isclose(values, expected, rtol=native(tolerance), atol=native(tolerance))
        with test.subTest(dtype=native.__name__):
            np.testing.assert_array_equal(close.numpy().astype(bool), reference)
            # The table holds both outcomes for finite and for infinite expected values.
            infinite = np.isinf(expected)
            for subset in (infinite, ~infinite & np.isfinite(values)):
                test.assertTrue(reference[subset].any() and not reference[subset].all())
            test.assertFalse(reference[np.isnan(values) | np.isnan(expected)].any())
            # An infinite expected value is close to itself only: not to a finite value.
            test.assertFalse(reference[infinite & np.isfinite(values)].any())


def test_reports_read_every_world(test, device):
    """A failure flagged in any world is raised: the reports do not look at the first world only."""
    _model, run, control, state, _dt = _checked_run(device, "fp32", "floating", steps=2)
    states, k, rigid, roots, terms = run._states, run._kinematics, run._rigid, run._floating, run._joint_terms

    def third_world(flags, column=None):
        """Flags of three worlds with a failure in the last one only."""
        values = np.zeros((3, *flags.shape[1:]), dtype=np.int32)
        values[(2, *([] if column is None else [column]))] = 1
        return values

    _history, checks = states._check(state, bound=True)
    test.assertEqual(len(checks), 6)
    for (flags, report), message in zip(
        checks,
        (
            "Nonfinite articulation state",
            INERTIA_MESSAGE,
            "Fixed particles must retain their position and zero velocity",
            RIGID_STATE_MESSAGES[0],
            ROOT_STATE_MESSAGES[0],
            "Incompatible actor layout: layout_version",
        ),
        strict=True,
    ):
        with test.subTest(report=message):
            report(np.zeros((3, *flags.shape[1:]), dtype=np.int32))
            test.assertIn(message, _message(report, third_world(flags, None if flags.ndim == 1 else 0)))
    for column, message in enumerate(RIGID_STATE_MESSAGES):
        test.assertEqual(_message(rigid.report_state, third_world(rigid.state_flags, column)), message)
    for column, message in enumerate(ROOT_STATE_MESSAGES):
        test.assertEqual(_message(roots.report_state, third_world(roots.state_flags, column)), message)
    test.assertIn("must be finite", _message(roots.report_coordinates, third_world(roots.coordinate_flags, 0)))
    test.assertIn("unit quaternions", _message(roots.report_coordinates, third_world(roots.coordinate_flags, 1)))
    test.assertIn("dt * |omega| < 1", _message(states.report_rates, np.array([0, 0, 1])))
    test.assertEqual(_message(k.report_inertia, np.array([0, 0, 1])), INERTIA_MESSAGE)
    # The step's input status: a check failed when it failed in any world.
    status = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 1]])
    np.testing.assert_array_equal(run._failed_inputs(status), [False, True, False, True])
    np.testing.assert_array_equal(run._failed_inputs(np.zeros((3, 4), dtype=int)), False)
    test.assertEqual(_message(terms.report_targets, np.array([0, 0, 1])), "Nonfinite joint control")
    test.assertEqual(_message(terms.report_targets, np.array([0, 1, 2])), "Duplicate driven joint_f")
    test.assertIsNone(_message(terms.report_targets, np.array([0, 0, 0])))
    # A torque in any world makes the step's energy nonconservative.
    for owner, torque in ((roots, third_world(roots.control_flags, 1)), (rigid, np.array([0, 0, 1]))):
        owner.has_torque = False
        if owner is roots:
            roots.report_controls(torque)
        else:
            rigid.prepare(state, control, 1e-3, torque=torque)
        test.assertTrue(owner.has_torque)


def test_step_reads_each_layer_once(test, device):
    """A step's input checks and its publication each read one packet; preparation reads none."""
    import traceback  # noqa: PLC0415

    _model, run, control, state, dt = _checked_run(device, "fp32", "floating", steps=2)
    reads, numpy = [], wp.array.numpy

    def read(array, *args, **kwargs):
        frame = traceback.extract_stack()[-2]
        reads.append((os.path.basename(frame.filename), frame.name))
        return numpy(array, *args, **kwargs)

    with patch.object(wp.array, "numpy", read):
        mws.set_control(control, "floating", [0], 2)
        run.step(state, state, control, dt=dt)

    def count(reason):
        return sum(1 for where in reads if where == reason)

    with test.subTest(check="packets"):
        # The step-start packet (input state, output state and the inputs) and the publication's.
        test.assertEqual(count(("state_checks.py", "read")), 2, reads)
    # The layer's own readers no longer read: the values come with a packet above.
    for reason in (
        ("solver_monolithic.py", "_prepare_step"),
        ("articulation.py", "validate_inertia"),
        ("solver_monolithic.py", "_finish_candidate"),
        ("articulation_state.py", "validate"),
    ):
        with test.subTest(reader=reason[1]):
            test.assertEqual(count(reason), 0, reads)


def test_step_generation_continues_from_both_states(test, device):
    """The step's generation passes the largest one either state carries; beyond int32 it is refused."""
    _model, run, control, state, dt = _checked_run(device, "fp32", "basic", steps=1)
    out = run.create_state(dt=dt)
    out.assign(state)
    history = out._monolithic_coupled
    history.force_generation.fill_(77)
    run.step(state, out, control, dt=dt)
    with test.subTest(check="max"):
        test.assertGreater(run.last_stats.step_generation, 77)
    # A generation beyond the range the step's input packet carries is refused, not continued from wrapped.
    history.force_generation.fill_(2**31)
    with test.subTest(check="range"):
        raised = _message(run.step, out, state, control, dt=dt)
        test.assertEqual(raised, "Force generation exceeds the range staged with the step's checks (int32)")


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
add_function_test(
    TestDeviceChecks, "test_rigid_state_validation", test_rigid_state_validation, devices=get_test_devices()
)
for _function in (
    test_floating_root_validation,
    test_state_validation_reads_once,
    test_flag_packet,
    test_root_coordinate_validation,
    test_initial_rate_validation,
    test_step_input_checks,
    test_driven_root_input_checks,
    test_checks_take_worlds_from_the_partition,
    test_tree_partition_follows_the_bodies,
    test_check_launches_use_class_worlds,
    test_state_checks_flag_their_world,
    test_step_start_checks,
    test_material_history_after_device_checks,
    test_close_is_isclose,
    test_reports_read_every_world,
    test_step_reads_each_layer_once,
    test_step_generation_continues_from_both_states,
):
    add_function_test(TestDeviceChecks, _function.__name__, _function, devices=get_test_devices())

if __name__ == "__main__":
    unittest.main()
