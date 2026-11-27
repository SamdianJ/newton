# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check device validation of mutable continuation state."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import articulation, state_checks
from newton._src.solvers.monolithic.floating import ROOT_STATE_MESSAGES
from newton._src.solvers.monolithic.rigid import RIGID_STATE_MESSAGES
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.test_monolithic_rigid_dynamics import apply_wrench, rigid_scene, rigid_solver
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
        try:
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
            if floating:
                olds = [(a, a.numpy().copy()) for a in (history.floating_bound_com, history.rigid_bound_com)]
                for array, _ in olds:
                    array.fill_(array.dtype(3.0))
                with test.subTest(precision=precision, kind=kind, failed="rigid before floating"):
                    test.assertEqual(_message(states.validate, state), "Rigid pose changed; explicitly reset history")
                for array, old in olds:
                    array.assign(old)
                states.validate(state)


def test_flag_packet(test, device):
    """A flag packet returns every array's values in its shape from one read, and rejects other arrays."""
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
    # The packet of one combination of checks is allocated once.
    test.assertEqual(len(packet._packets), 1)
    arrays[0].fill_(5)
    np.testing.assert_array_equal(packet.read(arrays)[0], 5)
    test.assertEqual([value.shape for value in packet.read(arrays[:1])], [(3,)])
    test.assertEqual(len(packet._packets), 2)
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
                packet = run._input_packet._packets[(4, 1, 2, 1)]
                test.assertEqual(sum(read is packet for read in reads), 1)
                if expected is None:
                    test.assertEqual((roots.has_torque, rigid.has_torque), torques)
                    test.assertEqual(run._conservative_energy(), not any(torques) and run._contact.conservative_energy)
            state.body_f.assign(body_f)
            for key, values in saved.items():
                getattr(control, key).assign(values)
        # Control flags per world: [invalid controls, a root torque], in the world of the root.
        flags, world = roots.control_flags, roots.world
        roots.control_flags = wp.zeros((3, 2), dtype=int, device=device)
        roots.world = wp.array(np.r_[np.zeros(roots.count - 1), 2].astype(np.int32), device=device)
        try:
            values = saved["joint_f"].copy()
            values[d + 4] = 1e-6
            control.joint_f.assign(values)
            roots.check_controls(control, run._objective)
            with test.subTest(precision=precision, case="worlds, torque"):
                np.testing.assert_array_equal(roots.control_flags.numpy(), [[0, 0], [0, 0], [0, 1]])
            values[d + 4], values[d + 1] = 0.0, nan
            control.joint_f.assign(values)
            roots.check_controls(control, run._objective)
            with test.subTest(precision=precision, case="worlds, nonfinite"):
                np.testing.assert_array_equal(roots.control_flags.numpy(), [[0, 0], [0, 0], [1, 0]])
        finally:
            roots.control_flags, roots.world = flags, world
            control.joint_f.assign(saved["joint_f"])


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
):
    add_function_test(TestDeviceChecks, _function.__name__, _function, devices=get_test_devices())

if __name__ == "__main__":
    unittest.main()
