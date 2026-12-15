# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check constrained joint dynamics through the public step and state API."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.mujoco.enums import EqType
from newton._src.solvers.mujoco.equality import _add_equality_constraint, _register_equality_constraint_attributes
from newton._src.solvers.mujoco.utils import mjc_add_equality_loop_joint
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices


def sliders(count=2):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    root = builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
    joints = [builder.add_joint_fixed(-1, root)]
    for i in range(count):
        body = builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
        joints.append(builder.add_joint_prismatic(root, body, axis="x", limit_ke=0, limit_kd=0, label=f"slider{i}"))
    builder.add_articulation(joints)
    return builder, joints[1:]


def test_mimic_load(test, device):
    """Transfer a follower load to both unit masses and recover its reaction."""
    builder, (leader, follower) = sliders()
    builder.add_constraint_mimic(follower, leader)
    model = builder.finalize(device=device)
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        solver = SolverMonolithic(model, friction_velocity_scale=0.01, precision=precision)
        state = solver.create_state(dt=0.01)
        control = model.control()
        control.joint_f.assign([0, 1])
        for i in range(1, 101):
            solver.step(state, state, control, dt=0.01)
            test.assertEqual(solver.last_stats.status, solver.Status.SUCCESS)
            np.testing.assert_allclose(state.joint_q.numpy(), 0.000025 * i * (i + 1), rtol=1e-5)
            np.testing.assert_allclose(state.joint_qd.numpy(), 0.005 * i, rtol=1e-5)
            np.testing.assert_allclose(state._monolithic_coupled.mimic_force.numpy(), [-0.5], rtol=1e-5)


def test_equality_import(test, device):
    """Keep an active geometric equality alongside a native mimic."""
    kind = EqType.WELD
    builder, _ = sliders()
    _register_equality_constraint_attributes(builder)
    _add_equality_constraint(builder, kind, body1=1, body2=2, label="closure")
    solver = SolverMonolithic(builder.finalize(device=device), friction_velocity_scale=0.01)
    test.assertEqual(len(solver._connections.rows), 1)


def test_chain_and_checkpoint(test, device):
    """Reduce chained negative ratios, offsets and locked followers, then reject a corrupt checkpoint."""
    builder, (root, mid, tip, locked) = sliders(4)
    builder.add_constraint_mimic(tip, mid, -0.125, 0.5)
    builder.add_constraint_mimic(mid, root, 0.25, -2)
    builder.add_constraint_mimic(locked, tip, 0.0625, 0)
    builder.joint_q[:] = [0, 0.25, 0, 0.0625]
    model = builder.finalize(device=device)
    solver = SolverMonolithic(model, friction_velocity_scale=0.01)
    state = solver.create_state(dt=0.01)
    control = model.control()
    control.joint_f.assign([0, 0, 6, 1])
    solver.step(state, state, control, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    np.testing.assert_allclose(state.joint_qd.numpy(), [-0.01, 0.02, 0.01, 0], atol=1e-8)
    np.testing.assert_allclose(solver.get_mimic_forces(state)["force"], [-5, -0.5, -1], atol=1e-6)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.npz"
        solver.save_checkpoint(state, path)
        with np.load(path) as saved:
            data = dict(saved)
        for key in ("joint_q", "history.bound_q"):
            data[key][1] += 0.01
        np.savez(path, **data)
        before = state.joint_q.numpy().copy()
        with test.assertRaisesRegex(ValueError, "mimic"):
            solver.load_checkpoint(state, path)
        np.testing.assert_array_equal(state.joint_q.numpy(), before)


def test_checkpoint_rejects_other_transmissions(test, device):
    """A checkpoint loads only into a solver with the same mimic relations; the target state is left unchanged."""

    def build(ratio=1.0, mimic=True):
        builder, (leader, follower) = sliders()
        if mimic:
            builder.add_constraint_mimic(follower, leader, coef1=ratio)
        return builder.finalize(device=device)

    solver = SolverMonolithic(build(), friction_velocity_scale=0.01)
    state = solver.create_state(dt=0.01)
    control = solver.model.control()
    control.joint_f.assign([0, 1])
    solver.step(state, state, control, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.npz"
        solver.save_checkpoint(state, path)
        for label, model, message in (
            ("ratio -1", build(ratio=-1.0), "Incompatible articulation state configuration"),
            ("no mimic", build(mimic=False), "complete articulation state"),
        ):
            with test.subTest(target=label):
                other = SolverMonolithic(model, friction_velocity_scale=0.01)
                target = other.create_state(dt=0.01)
                before = target.joint_q.numpy().copy()
                with test.assertRaisesRegex(ValueError, message):
                    other.load_checkpoint(target, path)
                np.testing.assert_array_equal(target.joint_q.numpy(), before)
        same = SolverMonolithic(build(), friction_velocity_scale=0.01)
        restored = same.create_state(dt=0.01)
        same.load_checkpoint(restored, path)
        np.testing.assert_array_equal(restored.joint_q.numpy(), state.joint_q.numpy())


def test_import_paths(test, device):
    """Apply an affine MJCF equality exactly once with and without its projected mimic."""
    xml = """<mujoco><option gravity="0 0 0"/><worldbody><body name="base"><geom type="sphere" size=".1"/>
    <body name="a"><joint name="leader" type="slide" axis="1 0 0" ref=".2"/>
    <geom type="sphere" size=".1" mass="1"/></body>
    <body name="b"><joint name="follower" type="slide" axis="1 0 0" ref="-.1"/>
    <geom type="sphere" size=".1" mass="1"/></body></body></worldbody>
    <equality><joint name="gear" joint1="follower" joint2="leader" polycoef="0 -2 0 0 0"/></equality></mujoco>"""
    for convert in (False, True):
        builder = newton.ModelBuilder()
        _register_equality_constraint_attributes(builder)
        builder.add_mjcf(xml, convert_mjc_equality_constraints=convert, floating=False)
        builder.shape_flags[:] = [0] * len(builder.shape_flags)
        builder.joint_limit_ke[:] = builder.joint_limit_kd[:] = [0] * builder.joint_dof_count
        model = builder.finalize(device=device)
        solver = SolverMonolithic(model, friction_velocity_scale=0.01)
        state = solver.create_state(dt=0.01)
        ctrl = model.control()
        ctrl.joint_f.assign([5, 0])
        solver.step(state, state, ctrl, dt=0.01)
        test.assertTrue(solver.last_stats.converged)
        np.testing.assert_allclose(state.joint_qd.numpy(), [0.01, -0.02], atol=1e-7)
        np.testing.assert_allclose(solver.get_mimic_forces(state)["force"], [-2], rtol=1e-5)


def test_invalid_relations(test, device):
    """Identify topology, position, velocity, and limit conflicts before stepping."""
    for why in ("Cyclic", "Conflicting", "positions", "velocities", "intersection"):
        b, (l, f) = sliders()
        b.add_constraint_mimic(f, l)
        if why == "Cyclic":
            b.add_constraint_mimic(l, f)
        elif why == "Conflicting":
            b.add_constraint_mimic(f, l)
        elif why == "positions":
            b.joint_q[1] = 0.05
        elif why == "velocities":
            b.joint_qd[0] = 1
        else:
            b.joint_limit_upper[0], b.joint_limit_lower[1] = 0, 1
        with test.assertRaisesRegex(ValueError, why):
            SolverMonolithic(b.finalize(device=device), friction_velocity_scale=0.01)


def test_disabled_constraints(test, device):
    """Skip disabled extra relations while preserving the open-chain step."""
    b, (l, f) = sliders()
    b.add_constraint_mimic(f, l, enabled=False)
    b.add_joint_ball(1, 2, enabled=False)
    _register_equality_constraint_attributes(b)
    _add_equality_constraint(b, EqType.WELD, body1=1, body2=2, enabled=False)
    model = b.finalize(device=device)
    solver = SolverMonolithic(model, friction_velocity_scale=0.01)
    state = solver.create_state(dt=0.01)
    ctrl = model.control()
    force = ctrl.joint_f.numpy().copy()
    force[0] = 1
    ctrl.joint_f.assign(force)
    solver.step(state, state, ctrl, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    np.testing.assert_allclose(state.joint_q.numpy()[:2], [0.0001, 0], atol=1e-9)


def test_follower_impedance(test, device):
    """Reflect follower inertia, damping and a saturated drive into the independent coordinate."""
    b, (leader, follower) = sliders()
    b.add_constraint_mimic(follower, leader, coef1=-2)
    b.joint_armature[1], b.joint_damping[1] = 2, 10
    b.joint_target_mode[1] = int(newton.JointTargetMode.POSITION)
    b.joint_target_ke[1], b.joint_effort_limit[1] = 8, 0.5
    model = b.finalize(device=device)
    solver = SolverMonolithic(
        model, friction_velocity_scale=0.01, joint_terms=SolverMonolithic.JointTerms(implicit_pd=True)
    )
    state = solver.create_state(dt=0.01)
    ctrl = model.control()
    ctrl.joint_target_q.assign([0, 2])
    solver.step(state, state, ctrl, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    # M = 1 + 4*(1+2), D = 4*10, Q = -2*0.5.
    rate = -0.01 / (13 + 0.01 * 40)
    np.testing.assert_allclose(state.joint_qd.numpy(), [rate, -2 * rate], rtol=1e-5)


def test_massless_follower(test, device):
    """Accept positive independent inertia when the full tree inertia is singular."""
    b, (leader, follower) = sliders()
    b.body_mass[2], b.body_inertia[2] = 0, wp.mat33(0)
    b.add_constraint_mimic(follower, leader)
    model = b.finalize(device=device)
    solver = SolverMonolithic(model, friction_velocity_scale=0.01)
    state = solver.create_state(dt=0.01)
    ctrl = model.control()
    ctrl.joint_f.assign([0, 1])
    solver.step(state, state, ctrl, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    np.testing.assert_allclose(state.joint_q.numpy(), [0.0001, 0.0001], rtol=1e-5)


def test_inertia_check_with_a_mimic_tree(test, device):
    """Beside a plain tree, a tree whose follower is massless: its projected inertia P^T M P passes (the full M is
    singular) and is checked on the host in the solver precision; the plain tree is checked on the device. A
    non-positive armature in either tree is rejected with the same message."""
    from unittest.mock import patch  # noqa: PLC0415

    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    _hinges(builder, 1)
    root = builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
    joints = [builder.add_joint_fixed(-1, root)]
    for i in range(2):
        body = builder.add_link(mass=0 if i else 1, inertia=wp.mat33(0) if i else wp.diag(wp.vec3(1)))
        joints.append(builder.add_joint_prismatic(root, body, axis="x", limit_ke=0, limit_kd=0, label=f"slider{i}"))
    builder.add_articulation(joints)
    builder.add_constraint_mimic(joints[2], joints[1])
    model = builder.finalize(device=device)
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.value):
            solver = SolverMonolithic(model, friction_velocity_scale=0.01, precision=precision)
            k = solver._kinematics
            np.testing.assert_array_equal(k._inertia_on_device.numpy(), [1, 0])
            eigen = np.linalg.eigvalsh
            with patch("numpy.linalg.eigvalsh", wraps=eigen) as checked:
                k.validate_inertia()
            test.assertEqual(checked.call_count, 1)
            test.assertEqual(checked.call_args.args[0].dtype, k.numpy_dtype)
            starts = k._tree_dofs.numpy()
            armature = k._armature.numpy().copy()
            broken = armature.copy()
            broken[starts[0]] = -1e3
            k._armature.assign(broken)
            with test.assertRaisesRegex(ValueError, k.INERTIA_MESSAGE):
                k.validate_inertia()
            k._armature.assign(armature)
            host = k.values["joint_armature"]
            saved = host.copy()
            host[starts[1]] = -1e3
            with test.assertRaisesRegex(ValueError, k.INERTIA_MESSAGE):
                k.validate_inertia()
            host[:] = saved
            k.validate_inertia()


def test_cross_tree_raw_rows(test, device):
    """Transmit load across two initially independent slider trees through a raw MJCF equality."""
    kind = EqType.JOINT
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    for _ in range(2):
        body = b.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
        b.add_articulation([b.add_joint_prismatic(-1, body, axis="x", limit_ke=0, limit_kd=0)])
    _register_equality_constraint_attributes(b)
    _add_equality_constraint(b, kind, body1=0, body2=1, joint1=0, joint2=1, polycoef=[0, 1, 0, 0, 0], label="cross")
    model = b.finalize(device=device)
    solver = SolverMonolithic(model, friction_velocity_scale=0.01)
    state = solver.create_state(dt=0.01)
    ctrl = model.control()
    ctrl.joint_f.assign([2, 0])
    solver.step(state, state, ctrl, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    np.testing.assert_allclose(state.joint_q.numpy(), [1e-4, 1e-4], atol=1e-9)
    np.testing.assert_allclose(solver.get_mimic_forces(state)["force"], [-1], atol=1e-6)


def test_equal_labels(test, device):
    """Retain two independent MJCF rows carrying the same label."""
    b, (leader, a, b_joint) = sliders(3)
    _register_equality_constraint_attributes(b)
    for follower in (a, b_joint):
        _add_equality_constraint(
            b, EqType.JOINT, joint1=follower, joint2=leader, polycoef=[0, 1, 0, 0, 0], label="gear"
        )
    model = b.finalize(device=device)
    solver = SolverMonolithic(model, friction_velocity_scale=0.01)
    state = solver.create_state(dt=0.01)
    ctrl = model.control()
    ctrl.joint_f.assign([3, 0, 0])
    solver.step(state, state, ctrl, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    np.testing.assert_allclose(state.joint_qd.numpy(), [0.01] * 3, rtol=1e-5)
    reactions = solver.get_mimic_forces(state)
    test.assertEqual(len(set(reactions["sources"])), 2)
    np.testing.assert_allclose(reactions["force"], [1, 1], rtol=1e-5)


def test_projected_closures(test, device):
    """Report the authoring row when a geometric equality also produced a loop joint."""
    kind = EqType.WELD
    b, _ = sliders()
    _register_equality_constraint_attributes(b)
    mjc_add_equality_loop_joint(b, kind, 1, 2, wp.vec3(0), wp.transform_identity(), 1, "closure", True, {})
    solver = SolverMonolithic(b.finalize(device=device), friction_velocity_scale=0.01)
    test.assertEqual(len(solver._connections.rows), 1)
    test.assertIn("MJCF WELD", solver._connections.rows[0].source)


def test_offset_wrench(test, device):
    """Match a point load applied at a fixed child to its equivalent parent COM wrench."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    bodies = [b.add_link(mass=1, inertia=wp.diag(wp.vec3(1))) for _ in range(2)]
    b.add_articulation(
        [
            b.add_joint_revolute(-1, bodies[0], axis="z", limit_ke=0, limit_kd=0),
            b.add_joint_fixed(*bodies, parent_xform=wp.transform((0.2, 0, 0), wp.quat_identity())),
        ]
    )
    b.joint_q[0], b.joint_qd[0] = 0.37, 0.5
    model = b.finalize(device=device)
    solver = SolverMonolithic(model, friction_velocity_scale=0.01)
    point, com = (solver.create_state(dt=0.0001) for _ in range(2))
    arm = point.body_q.numpy()[1, :3] - point.body_q.numpy()[0, :3]
    force = np.array([-1.0, 2.0, 0.0])
    torque = np.cross(arm, force)
    twist = point.body_qd.numpy()
    np.testing.assert_allclose(force @ twist[1, :3], force @ twist[0, :3] + torque @ twist[0, 3:], rtol=1e-6)
    point.body_f.assign([np.zeros(6), np.r_[force, np.zeros(3)]])
    com.body_f.assign([np.r_[force, torque], np.zeros(6)])
    for state in (point, com):
        solver.step(state, state, model.control(), dt=0.0001)
        test.assertTrue(solver.last_stats.converged)
    # The world's point-force moment arm rotates during the implicit step.
    # Its first-order change in torque is bounded by |r| |F| |delta angle|.
    speed_delta = abs(point.joint_qd.numpy()[0] - com.joint_qd.numpy()[0])
    test.assertLess(speed_delta, 0.0001 * np.linalg.norm(arm) * np.linalg.norm(force) * 0.00006)


def test_scalar_modes(test, device):
    """Compare single-mode, combined and explicit efforts against one implicit Euler step."""
    modes = newton.JointTargetMode
    for mode, expected in (
        (modes.POSITION, 0.01 * 10 / 1.021),
        (modes.VELOCITY, 0.01 * 2 / 1.02),
        (modes.POSITION_VELOCITY, 0.01 * 12 / 1.021),
        (modes.EFFORT, 0.01 * 3),
    ):
        b, _ = sliders(1)
        b.joint_target_mode[0] = int(mode)
        b.joint_target_ke[0], b.joint_target_kd[0] = 10, 2
        model = b.finalize(device=device)
        solver = SolverMonolithic(
            model, friction_velocity_scale=0.01, joint_terms=SolverMonolithic.JointTerms(implicit_pd=True)
        )
        state = solver.create_state(dt=0.01)
        ctrl = model.control()
        ctrl.joint_target_q.fill_(1 if mode != modes.VELOCITY else -100)
        ctrl.joint_target_qd.fill_(1 if mode != modes.POSITION else -100)
        if mode == modes.EFFORT:
            ctrl.joint_f.fill_(3)
        solver.step(state, state, ctrl, dt=0.01)
        test.assertTrue(solver.last_stats.converged)
        np.testing.assert_allclose(state.joint_qd.numpy(), [expected], rtol=1e-6)


def test_link_torque(test, device):
    """Transmit a fixed child's pure world torque through its parent hinge."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    a, c = [b.add_link(mass=1, inertia=wp.diag(wp.vec3(1))) for _ in range(2)]
    b.add_articulation([b.add_joint_revolute(-1, a, axis="z", limit_ke=0, limit_kd=0), b.add_joint_fixed(a, c)])
    model = b.finalize(device=device)
    solver = SolverMonolithic(model, friction_velocity_scale=0.01)
    state = solver.create_state(dt=0.01)
    state.body_f.assign([[0] * 6, [0, 0, 0, 0, 0, 2]])
    solver.step(state, state, model.control(), dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    np.testing.assert_allclose(state.joint_qd.numpy(), [0.01], rtol=1e-6)
    test.assertEqual(solver.last_stats.variational["energy_acceptance"], "heuristic")


def _hinges(builder, count):
    """A fixed root with ``count`` revolute links about z; unit mass and inertia at each joint origin."""
    root = builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
    joints = [builder.add_joint_fixed(-1, root)]
    for i in range(count):
        body = builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
        joints.append(builder.add_joint_revolute(root, body, axis="z", limit_ke=0, limit_kd=0, label=f"hinge{i}"))
    builder.add_articulation(joints)
    return joints[1:]


def test_revolute_mimic_in_second_tree(test, device):
    """A revolute transmission (ratio -2) in the second of two trees carries a follower torque analytically.

    Reduced inertia I_l + 4 I_f = 5 kg m^2 and reduced torque (-2)(-1 N m) give the leader 0.4 rad/s^2; the
    reaction on the follower is I_f qdd_f - tau_f = -0.8 + 1 = 0.2 N m.
    """
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    _hinges(builder, 1)
    leader, follower = _hinges(builder, 2)
    builder.add_constraint_mimic(follower, leader, coef0=0.0, coef1=-2.0)
    model = builder.finalize(device=device)
    l, f = (model.joint_qd_start.numpy()[j] for j in (leader, follower))
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.value):
            solver = SolverMonolithic(model, friction_velocity_scale=0.01, precision=precision)
            state = solver.create_state(dt=0.01)
            control = model.control()
            load = np.zeros(model.joint_dof_count, dtype=np.float32)
            load[f] = -1.0
            control.joint_f.assign(load)
            for i in range(1, 51):
                solver.step(state, state, control, dt=0.01)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                q, v = state.joint_q.numpy(), state.joint_qd.numpy()
                # The analytic constant-acceleration backward-Euler solution is exact for a slider. For hinges the
                # rotation update differs by O(step angle^2): a single unconstrained hinge at 0.2 rad/s deviates
                # 4.9e-5 relative (measured, CPU, P11 PR-02), the follower here at 0.4 rad/s up to 1.7e-4.
                np.testing.assert_allclose(q[[l, f]], [2e-5 * i * (i + 1), -4e-5 * i * (i + 1)], rtol=1e-3)
                np.testing.assert_allclose(v[[l, f]], [0.004 * i, -0.008 * i], rtol=1e-3)
                np.testing.assert_allclose(q[f], -2.0 * q[l], rtol=1e-6)
                test.assertEqual(q[0], 0.0)
                np.testing.assert_allclose(solver.get_mimic_forces(state)["force"], [0.2], rtol=0, atol=5e-4)


def test_follower_limit(test, device):
    """A follower joint limit stops the transmission; the limit carries the leader torque through the ratio.

    With q_f = -2 q_l and +1 N m on the leader, static balance in the reduced coordinate needs a follower limit
    torque of +0.5 N m, so the reaction on the follower (constraint force) is -0.5 N m.
    """
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    _hinges(builder, 1)
    root = builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
    joints = [builder.add_joint_fixed(-1, root)]
    for lower in (-0.5, -0.004):
        body = builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
        joints.append(
            builder.add_joint_revolute(
                root, body, axis="z", limit_lower=lower, limit_upper=0.5, limit_ke=1e4, limit_kd=0
            )
        )
    builder.add_articulation(joints)
    leader, follower = joints[1:]
    builder.add_constraint_mimic(follower, leader, coef0=0.0, coef1=-2.0)
    model = builder.finalize(device=device)
    l, f = (model.joint_qd_start.numpy()[j] for j in (leader, follower))
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.value):
            solver = SolverMonolithic(
                model,
                friction_velocity_scale=0.01,
                precision=precision,
                joint_terms=SolverMonolithic.JointTerms(limits=True, limit_width=(1e-3,) * model.joint_dof_count),
            )
            state = solver.create_state(dt=0.01)
            control = model.control()
            load = np.zeros(model.joint_dof_count, dtype=np.float32)
            load[l] = 1.0
            control.joint_f.assign(load)
            for _ in range(400):
                solver.step(state, state, control, dt=0.01)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
            q, v = state.joint_q.numpy(), state.joint_qd.numpy()
            test.assertLess(q[f], -0.004)
            test.assertGreater(q[f], -0.006)
            np.testing.assert_allclose(q[f], -2.0 * q[l], rtol=1e-6)
            test.assertLess(float(np.max(np.abs(v[[l, f]]))), 1e-4)
            np.testing.assert_allclose(solver.get_mimic_forces(state)["force"], [-0.5], rtol=1e-3)


def test_follower_contact(test, device):
    """Contact on the follower alone supports both links: the transmission carries the leader's weight.

    Two vertical sliders (ratio 1) under gravity; only the follower has a sphere, pressed into the ground. Every
    published backward-Euler step balances momentum with a = (v_i - v_{i-1}) / h: the ground force on the follower
    is (m_l + m_f)(a + g) and the reaction on the follower is -m_l (a + g). Masses include the sphere's density.
    """
    builder = newton.ModelBuilder()
    root = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
    joints = [builder.add_joint_fixed(-1, root, parent_xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))]
    links = []
    for offset in (-0.03, 0.03):
        link = builder.add_link(mass=0.1, inertia=wp.diag(wp.vec3(1e-4)))
        joints.append(
            builder.add_joint_prismatic(
                root,
                link,
                axis="z",
                parent_xform=wp.transform((offset, 0.0, 0.0), wp.quat_identity()),
                limit_ke=0,
                limit_kd=0,
            )
        )
        links.append(link)
    # A sphere is a smooth source. It was chosen while the guard rejected any positive alignment, which a box
    # met where its nearest face switches (S003-F5); the guard now rejects only a clear crossing (S-006).
    builder.add_shape_sphere(links[1], radius=0.01)
    builder.add_articulation(joints)
    leader, follower = joints[1:]
    builder.add_constraint_mimic(follower, leader)
    builder.joint_q[:] = [-0.0401, -0.0401]
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    gravity, dt = 9.81, 0.001
    mass_l, mass_f = (float(model.body_mass.numpy()[b]) for b in links)
    for precision, tolerance in ((SolverMonolithic.Precision.FP64, 1e-6), (SolverMonolithic.Precision.FP32, 1e-3)):
        with test.subTest(precision=precision.value):
            # Contact stiffness is per unit area [Pa/m].
            solver = SolverMonolithic(model, friction_velocity_scale=0.01, contact_stiffness=1e8, precision=precision)
            state = solver.create_state(dt=dt)
            previous, loaded = 0.0, 0
            for _ in range(200):
                solver.step(state, state, model.control(), dt=dt)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                q, v = state.joint_q.numpy(), state.joint_qd.numpy()
                test.assertEqual(q[0], q[1])
                acceleration, previous = (float(v[1]) - previous) / dt, float(v[1])
                forces = solver.get_contact_forces(state)
                test.assertTrue(forces.force_valid)
                np.testing.assert_allclose(forces.body_wrench[links[0]], 0.0, atol=1e-12)
                ground = float(forces.body_wrench[links[1], 2])
                loaded += ground > 0.1
                test.assertAlmostEqual(ground, (mass_l + mass_f) * (acceleration + gravity), delta=tolerance)
                reaction = float(solver.get_mimic_forces(state)["force"][0])
                test.assertAlmostEqual(reaction, -mass_l * (acceleration + gravity), delta=tolerance)
            test.assertGreater(loaded, 150)


def _spinning_gripper(device, *, mimic=True, omega=1.0):
    """Hinge arm about z at 1 rad/s carrying two 0.03 kg fingers opened to +-0.04 m at 0.5 m reach; no gravity."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    arm = b.add_link(mass=2.0, inertia=wp.diag(wp.vec3(0.1)))
    joints = [b.add_joint_revolute(-1, arm, axis="z", limit_ke=0, limit_kd=0, label="arm")]
    for axis in ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0)):
        finger = b.add_link(mass=0.03, inertia=wp.diag(wp.vec3(1e-6)))
        joints.append(
            b.add_joint_prismatic(
                arm,
                finger,
                axis=axis,
                parent_xform=wp.transform((0.5, 0.0, 0.0), wp.quat_identity()),
                limit_ke=0,
                limit_kd=0,
            )
        )
    b.add_articulation(joints)
    leader, follower = joints[1:]
    b.joint_qd[0] = omega
    b.joint_q[1] = b.joint_q[2] = 0.04
    # Leader-only drive, as the production Franka mimic hand; independent fingers drive both.
    for dof, driven in ((1, True), (2, not mimic)):
        mode = newton.JointTargetMode.POSITION_VELOCITY if driven else newton.JointTargetMode.NONE
        b.joint_target_mode[dof] = int(mode)
        b.joint_target_ke[dof], b.joint_target_kd[dof] = (2000.0, 10.0) if driven else (0.0, 0.0)
    if mimic:
        b.add_constraint_mimic(follower, leader)
    return b.finalize(device=device)


def _solver_and_control(model, precision):
    solver = SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        precision=precision,
        joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
    )
    control = model.control()
    control.joint_target_q.assign(np.array([0.0, 0.04, 0.04], dtype=np.float32))
    control.joint_f.assign(np.array([0.03, 0.0, 0.0], dtype=np.float32))
    return solver, control


def _member_magnitudes(solver):
    """Rounding magnitude of every unreduced q row: summed contributions plus |B| |u| of the unrestricted tangent."""
    objective = solver._objective
    tangent = objective.tangent.numpy().astype(np.float64)
    rows = solver._linear.q_rows.numpy()
    coordinates = solver._coordinates.numpy().astype(np.float64)[rows]
    return objective.absolute.numpy().astype(np.float64) + np.abs(tangent) @ coordinates, rows


def test_symmetric_gripper_on_moving_arm(test, device):
    """Every step of a leader-driven symmetric gripper on a moving arm converges in both precisions.

    Before the P11 fix the FP32 steps stopped at NONLINEAR_MAX_ITERATIONS from the first step, with the leader row
    1.2-15 times its tolerance while the arm row stayed below 0.02 of its own; FP64 and two driven fingers converged.
    """
    model = _spinning_gripper(device)
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.value):
            solver, control = _solver_and_control(model, precision)
            state = solver.create_state(dt=1e-3)
            for _ in range(30):
                solver.step(state, state, control, dt=1e-3)
                stats = solver.last_stats
                test.assertTrue(stats.converged, (stats.status, stats.variational.get("convergence_groups")))
                q = state.joint_q.numpy()
                test.assertEqual(q[1], q[2])


def test_reduced_rounding_magnitude(test, device):
    """A reduced leader row's rounding magnitude bounds the |ratio|-weighted magnitudes of its member rows.

    The residual's absolute contributions are reduced as sum |a_k| m_k (mimic._reduce); the |B| |u| part must be
    reduced the same way and not taken from the restricted matrix P^T B P, whose leader row sums signed couplings.
    Before the P11 fix the leader magnitude was about 1e-3 of the bound in this scene (production Franka, FP32:
    6.6e-6 N against 1.1e-2 N).
    """
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.value):
            # Oracle check: without a mimic the reconstruction reproduces the solver's own row magnitudes.
            solver, control = _solver_and_control(_spinning_gripper(device, mimic=False), precision)
            state = solver.create_state(dt=1e-3)
            solver.step(state, state, control, dt=1e-3)
            test.assertTrue(solver.last_stats.converged)
            members, rows = _member_magnitudes(solver)
            np.testing.assert_allclose(solver._criterion.magnitude.numpy()[rows], members, rtol=1e-5)

            solver, control = _solver_and_control(_spinning_gripper(device), precision)
            state = solver.create_state(dt=1e-3)
            solver.step(state, state, control, dt=1e-3)
            members, rows = _member_magnitudes(solver)
            leader = rows[1]
            bound = members[1] + members[2]
            magnitude = float(solver._criterion.magnitude.numpy()[leader])
            # Contact-free: no entry has triplets of opposite sign, so the bound is attained, not exceeded.
            test.assertGreaterEqual(magnitude, (1 - 1e-5) * bound, (magnitude, bound))
            test.assertLessEqual(magnitude, (1 + 1e-5) * bound, (magnitude, bound))


def test_reduced_rounding_negative_ratio_two_followers(test, device):
    """With two followers of one leader, one at ratio -1, the leader magnitude bounds sum |a_k| m_k of all three rows.

    Leader and first follower slide along +y (ratio -1, so they open symmetrically), the second follower along -y
    (ratio +1). On a spinning arm their couplings to the arm sum to minus one finger's, a third of the bound.
    """
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    arm = builder.add_link(mass=2.0, inertia=wp.diag(wp.vec3(0.1)))
    joints = [builder.add_joint_revolute(-1, arm, axis="z", limit_ke=0, limit_kd=0, label="arm")]
    fingers = (((0.0, 1.0, 0.0), 1.0), ((0.0, 1.0, 0.0), -1.0), ((0.0, -1.0, 0.0), 1.0))
    for axis, _ in fingers:
        finger = builder.add_link(mass=0.03, inertia=wp.diag(wp.vec3(1e-6)))
        joints.append(
            builder.add_joint_prismatic(
                arm,
                finger,
                axis=axis,
                parent_xform=wp.transform((0.5, 0.0, 0.0), wp.quat_identity()),
                limit_ke=0,
                limit_kd=0,
            )
        )
    builder.add_articulation(joints)
    leader = joints[1]
    for joint, (_, ratio) in zip(joints[2:], fingers[1:], strict=True):
        builder.add_constraint_mimic(joint, leader, coef1=ratio)
    builder.joint_qd[0] = 1.0
    builder.joint_q[1:4] = [0.04 * ratio for _, ratio in fingers]
    builder.joint_target_mode[1] = int(newton.JointTargetMode.POSITION_VELOCITY)
    builder.joint_target_ke[1], builder.joint_target_kd[1] = 2000.0, 10.0
    model = builder.finalize(device=device)
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.value):
            solver = SolverMonolithic(
                model,
                friction_velocity_scale=0.01,
                precision=precision,
                joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
            )
            control = model.control()
            control.joint_target_q.assign(np.array([0.0, 0.04, -0.04, 0.04], dtype=np.float32))
            control.joint_f.assign(np.array([0.03, 0.0, 0.0, 0.0], dtype=np.float32))
            state = solver.create_state(dt=1e-3)
            solver.step(state, state, control, dt=1e-3)
            members, rows = _member_magnitudes(solver)
            bound = sum(abs(ratio) * members[1 + k] for k, (_, ratio) in enumerate(fingers))
            magnitude = float(solver._criterion.magnitude.numpy()[rows[1]])
            test.assertGreaterEqual(magnitude, (1 - 1e-5) * bound, (magnitude, bound))
            test.assertLessEqual(magnitude, (1 + 1e-5) * bound, (magnitude, bound))
            q = state.joint_q.numpy()
            test.assertEqual(q[2], -q[1])
            test.assertEqual(q[3], q[1])


class TestMonolithicJointMimic(unittest.TestCase):
    pass


for fn in (
    test_mimic_load,
    test_equality_import,
    test_chain_and_checkpoint,
    test_import_paths,
    test_invalid_relations,
    test_disabled_constraints,
    test_follower_impedance,
    test_massless_follower,
    test_inertia_check_with_a_mimic_tree,
    test_cross_tree_raw_rows,
    test_equal_labels,
    test_projected_closures,
    test_offset_wrench,
    test_scalar_modes,
    test_link_torque,
    test_revolute_mimic_in_second_tree,
    test_follower_limit,
    test_follower_contact,
    test_checkpoint_rejects_other_transmissions,
    test_symmetric_gripper_on_moving_arm,
    test_reduced_rounding_magnitude,
    test_reduced_rounding_negative_ratio_two_followers,
):
    add_function_test(TestMonolithicJointMimic, fn.__name__, fn, devices=get_test_devices())
