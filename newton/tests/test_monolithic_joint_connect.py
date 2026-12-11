# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check point connections against independent momentum and point-kinematics references."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.solver_monolithic import _StepFailure
from newton.tests.test_monolithic_joint_ball import reference
from newton.tests.test_monolithic_joint_floating_base import make_solver, rotation_matrix
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices


def slider_model(device, route):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    active = "false" if route == "disabled" else "true"
    duplicate = '<connect name="second_pin" body1="a" body2="b" anchor=".11 .18 -.24"/>' if route == "redundant" else ""
    xml = f"""<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="a"><joint name="a_slide" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/></body>
      <body name="b" pos="0 .32 -.13"><joint name="b_slide" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/></body>
      </worldbody><equality><connect name="pin" body1="a" body2="b" active="{active}" anchor=".11 .18 -.24"/>
      {duplicate}</equality></mujoco>"""
    builder.add_mjcf(
        xml, skip_equality_constraints=route == "native", convert_mjc_equality_constraints=route == "converted"
    )
    if route == "native":
        builder.add_joint_ball(
            0,
            1,
            label="pin",
            parent_xform=wp.transform((0.11, 0.18, -0.24), wp.quat_identity()),
            child_xform=wp.transform((0.11, -0.14, -0.11), wp.quat_identity()),
        )
    builder.joint_limit_ke[:] = builder.joint_limit_kd[:] = [0.0] * builder.joint_dof_count
    return builder.finalize(device=device)


def slider_control(model, load):
    control = model.control()
    force = np.zeros(model.joint_dof_count)
    force[0] = load
    control.joint_f.assign(force)
    return control


def test_cross_tree_sliders(test, device):
    """Compare an active rank-one connection and a disabled row under an external 1 N load."""
    h = 0.01
    for route in ("raw", "converted", "native", "disabled", "redundant"):
        with test.subTest(route=route):
            model = slider_model(device, route)
            solver = make_solver(model)
            state = solver.create_state(dt=h)
            control = slider_control(model, 1)
            coupled = route != "disabled"
            acceleration = np.array([0.5, 0.5]) if coupled else np.array([1.0, 0.0])
            previous = np.zeros(2)
            for n in range(1, 101 if route == "raw" else 3):
                solver.step(state, state, control, dt=h)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                q, v = state.joint_q.numpy()[:2], state.joint_qd.numpy()[:2]
                np.testing.assert_allclose(
                    q, h * h * n * (n + 1) / 2 * acceleration, rtol=0, atol=3e-6 if n > 1 else 2e-8
                )
                np.testing.assert_allclose(v, n * h * acceleration, rtol=0, atol=2e-6)
                np.testing.assert_allclose(v.sum(), n * h, rtol=0, atol=2e-5)
                forces = solver.get_constraint_forces(state)
                test.assertTrue(forces["valid"])
                count = 2 if route == "redundant" else int(coupled)
                test.assertEqual(len(set(forces["sources"])), count)
                test.assertEqual(forces["force"].shape, (count, 3))
                if coupled:
                    # The identifiable total X force is shared equally by identical rows
                    # in the minimum-norm solution. Verify both bodies' momentum balances.
                    np.testing.assert_allclose(forces["force"][:, 0], 0.5 / count, atol=3e-4)
                    f = forces["force"][:, 0].sum()
                    np.testing.assert_allclose((v - previous) / h - [1, 0], [-f, f], atol=3e-4)
                    test.assertLess(abs(q[1] - q[0]), 5e-7)
                previous = v.copy()


def spatial_model(device):
    """Two independently mobile, tilted D6 bodies joined at one offset world point."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    poses = [
        wp.transform((-0.36, 0.26, -0.17), wp.quat_rpy(0.25, -0.31, 0.12)),
        wp.transform((0.43, -0.28, 0.21), wp.quat_rpy(-0.19, 0.36, 0.24)),
    ]
    world_point = wp.vec3(0.09, 0.04, 0.11)
    anchors = [wp.transform_point(wp.transform_inverse(pose), world_point) for pose in poses]
    specs = [(1.3, (0.08, -0.06, 0.03), (0.21, 0.21, 0.21)), (0.84, (-0.11, 0.04, 0.05), (0.13, 0.17, 0.19))]
    for pose, (mass, com, inertia) in zip(poses, specs, strict=True):
        body = builder.add_link(xform=pose, mass=mass, com=com, inertia=wp.diag(wp.vec3(inertia)))
        axes = [
            builder.JointDofConfig(axis=wp.vec3(axis), armature=0, damping=0, limit_ke=0, limit_kd=0)
            for axis in np.eye(3)
        ]
        joint = builder.add_joint_d6(-1, body, parent_xform=pose, linear_axes=axes, angular_axes=axes)
        builder.add_articulation([joint])
    builder.add_joint_ball(
        0,
        1,
        parent_xform=wp.transform(anchors[0], wp.quat_identity()),
        child_xform=wp.transform(anchors[1], wp.quat_identity()),
        label="pin",
    )
    return builder.finalize(device=device), np.asarray(anchors)


def endpoint_kinematics(poses, anchors, local_com):
    points = []
    # The columns map world COM twists to endpoint velocities, ordered A then B.
    blocks = []
    for pose, anchor, com in zip(poses, anchors, local_com, strict=True):
        rot = rotation_matrix(pose[3:].astype(float))
        arm = rot @ (anchor - com)
        points.append(pose[:3] + rot @ anchor)
        blocks.append(np.column_stack((np.eye(3), np.cross(np.eye(3), arm).T)))
    return points[1] - points[0], np.column_stack((-blocks[0], blocks[1]))


def test_spatial_reaction(test, device):
    """Compare FK, virtual power, both COM wrenches and the unrestrained spin about the lever."""
    h = 0.001
    model, anchors = spatial_model(device)
    solver = make_solver(model)
    state = solver.create_state(dt=h)
    local_com = model.body_com.numpy()
    poses = state.body_q.numpy()
    _, point_jac = endpoint_kinematics(poses, anchors, local_com)
    M = np.zeros((12, 12))
    for b, (p, m, I) in enumerate(zip(poses, model.body_mass.numpy(), model.body_inertia.numpy(), strict=True)):
        R = rotation_matrix(p[3:].astype(float))
        i = 6 * b
        M[i : i + 3, i : i + 3] = m * np.eye(3)
        M[i + 3 : i + 6, i + 3 : i + 6] = R @ I @ R.T
    effective_inverse_mass = point_jac @ np.linalg.solve(M, point_jac.T)
    test.assertEqual(np.linalg.matrix_rank(effective_inverse_mass), 3)
    # Compare a virtual world twist with the derivative of the public FK endpoint gap.
    q = model.joint_q.numpy()
    rate = np.zeros(model.joint_dof_count)
    rate[:12] = np.linspace(-0.37, 0.51, 12)
    dq = np.zeros_like(q)
    dq[:12] = 0.002 * rate[:12]
    gaps = [endpoint_kinematics(reference(model, q + s * dq, rate)[0], anchors, local_com)[0] for s in (-1, 1)]
    _, virtual = reference(model, q, rate)
    point_speed = point_jac @ virtual.ravel()
    np.testing.assert_allclose((gaps[1] - gaps[0]) / 0.004, point_speed, atol=2e-4)

    force = np.array([[1.25, -0.86, 0.73, 0.17, 0.44, -0.35], [-0.21, 0.63, 0.39, 0.15, -0.24, 0.16]])
    spin = np.zeros_like(force)
    arm = rotation_matrix(poses[0, 3:].astype(float)) @ (anchors[0] - local_com[0])
    spin[0, 3:] = 0.35 * arm / np.linalg.norm(arm)
    for label, applied in (("offset wrench", force), ("free spin", spin)):
        with test.subTest(load=label):
            state = solver.create_state(dt=h)
            state.body_f.assign(applied)
            free_acc = np.linalg.solve(M, applied.ravel())
            expected = np.linalg.solve(effective_inverse_mass, -point_jac @ free_acc)
            expected_acc = free_acc + np.linalg.solve(M, point_jac.T @ expected)
            solver.step(state, state, model.control(), dt=h)
            test.assertTrue(solver.last_stats.converged, solver.last_stats)
            reported = solver.get_constraint_forces(state)
            test.assertTrue(reported["valid"])
            test.assertEqual(reported["force"].shape, (1, 3))
            f = reported["force"][0]
            observed_acc = state.body_qd.numpy().ravel() / h
            np.testing.assert_allclose(f, expected, rtol=3e-3, atol=1e-4)
            test.assertLess(np.linalg.norm(observed_acc - expected_acc) / np.linalg.norm(expected_acc), 2e-3)
            # Infer the two COM reactions independently from linear/angular momentum.
            observed_wrench = M @ observed_acc - applied.ravel()
            np.testing.assert_allclose(observed_wrench, point_jac.T @ f, atol=2e-3)
            np.testing.assert_allclose(observed_wrench @ virtual.ravel(), f @ point_speed, atol=2e-3)
            gap, current_jac = endpoint_kinematics(state.body_q.numpy(), anchors, local_com)
            test.assertLess(np.linalg.norm(gap), 1e-6)
            test.assertLess(np.linalg.norm(current_jac @ state.body_qd.numpy().ravel()), 2e-4)
            # The tree-external BALL mirrors the relative orientation and angular
            # rate. Its two anchor frames have identity rotation in their bodies.
            ra, rb = [rotation_matrix(p[3:].astype(float)) for p in state.body_q.numpy()]
            qa = model.joint_q_start.numpy()[2]
            va = model.joint_qd_start.numpy()[2]
            np.testing.assert_allclose(rotation_matrix(state.joint_q.numpy()[qa : qa + 4]), ra.T @ rb, atol=3e-7)
            relative_omega = ra.T @ (state.body_qd.numpy()[1, 3:] - state.body_qd.numpy()[0, 3:])
            np.testing.assert_allclose(state.joint_qd.numpy()[va : va + 3], relative_omega, atol=2e-7)
            if label == "free spin":
                test.assertLess(np.linalg.norm(f), 2e-3)
                test.assertGreater(np.linalg.norm(observed_acc[3:6] - observed_acc[9:12]), 1.0)


def test_checkpoint_and_rollback(test, device):
    """Restore signed force feedback and changed-dt motion; a rejected candidate must preserve both."""
    model = slider_model(device, "raw")
    solver = make_solver(model)
    state = solver.create_state(dt=0.01)
    positive, negative = slider_control(model, 1.0), slider_control(model, -2.0)
    solver.step(state, state, positive, dt=0.01)
    test.assertTrue(solver.last_stats.converged)
    saved = solver.get_constraint_forces(state)
    np.testing.assert_allclose(saved["force"][:, 0], [0.5], atol=3e-4)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "connect.npz"
        solver.save_checkpoint(state, path)

        def advance():
            solver.step(state, state, negative, dt=0.006)
            test.assertTrue(solver.last_stats.converged)
            f = solver.get_constraint_forces(state)
            np.testing.assert_allclose(f["force"][:, 0], [-1.0], atol=3e-4)
            return np.r_[state.joint_q.numpy(), state.joint_qd.numpy(), f["force"].ravel()]

        expected = advance()
        solver.load_checkpoint(state, path)
        restored = solver.get_constraint_forces(state)
        test.assertTrue(restored["valid"])
        test.assertEqual(restored["generation"], saved["generation"])
        np.testing.assert_array_equal(restored["force"], saved["force"])
        np.testing.assert_allclose(advance(), expected, rtol=0, atol=1e-12)
    before = snapshot(state)
    prior = solver.get_constraint_forces(state)
    with patch.object(
        solver, "_validate_final", side_effect=_StepFailure(solver.Status.NONFINITE, "invalid final candidate")
    ):
        solver.step(state, state, positive, dt=0.008)
    test.assertTrue(solver.last_stats.rolled_back)
    assert_snapshot(test, state, before)
    after = solver.get_constraint_forces(state)
    test.assertEqual(after["generation"], prior["generation"])
    test.assertEqual(after["valid"], prior["valid"])
    np.testing.assert_array_equal(after["force"], prior["force"])


def test_distinct_site_anchors(test, device):
    """Preserve two authored sites even when their initial separation is incompatible."""
    xml = """<mujoco><worldbody>
      <body name="a"><joint name="slide_a" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/><site name="sa" pos=".1 -.05 .17"/></body>
      <body name="b" pos="0 .3 .2"><joint name="slide_b" type="slide" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/><site name="sb" pos=".19 -.13 .03"/></body>
      </worldbody><equality><connect name="offset_sites" site1="sa" site2="sb"/></equality></mujoco>"""
    for convert in (False, True):
        with test.subTest(convert=convert):
            builder = newton.ModelBuilder(gravity=(0, 0, 0))
            builder.add_mjcf(xml, convert_mjc_equality_constraints=convert)
            builder.joint_limit_ke[:] = builder.joint_limit_kd[:] = [0.0] * builder.joint_dof_count
            model = builder.finalize(device=device)
            row = model.mujoco
            test.assertTrue(row.equality_constraint_has_anchor2.numpy()[0])
            a, b = [0.1, -0.05, 0.17], [0.19, -0.13, 0.03]
            np.testing.assert_allclose(row.equality_constraint_anchor.numpy()[0], a, atol=1e-7)
            np.testing.assert_allclose(row.equality_constraint_anchor2.numpy()[0], b, atol=1e-7)
            if convert:
                joint = int(row.equality_constraint_target.numpy()[0])
                np.testing.assert_allclose(model.joint_X_p.numpy()[joint, :3], a, atol=1e-7)
                np.testing.assert_allclose(model.joint_X_c.numpy()[joint, :3], b, atol=1e-7)
            solver = make_solver(model)
            with test.assertRaisesRegex(ValueError, "Incompatible initial.*offset_sites"):
                solver.create_state(dt=0.001)


def test_world_pinned_rigid_actor(test, device):
    """Pin an offset point of a standalone FREE body and measure the world constraint force on it."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    pose = wp.transform((0.31, -0.27, 0.40), wp.quat_rpy(0.22, -0.42, 0.13))
    mass, com, inertia = 1.4, np.array([0.12, -0.08, 0.05]), np.diag([0.14, 0.18, 0.21])
    body = builder.add_body(xform=pose, mass=mass, com=com, inertia=wp.mat33(inertia))
    anchor = np.array([-0.22, 0.16, 0.31])
    world_point = wp.transform_point(pose, wp.vec3(anchor))
    builder.add_joint_ball(
        -1,
        body,
        parent_xform=wp.transform(world_point, wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(anchor), wp.quat_identity()),
        label="world_pin",
    )
    model = builder.finalize(device=device)
    solver = make_solver(model)
    h = 0.001
    state = solver.create_state(dt=h)
    control = model.control()
    initial_pose = state.body_q.numpy()[body].astype(float).copy()
    R = rotation_matrix(initial_pose[3:])
    arm = R @ (anchor - com)
    jac = np.column_stack((np.eye(3), np.cross(np.eye(3), arm).T))
    M = np.zeros((6, 6))
    M[:3, :3], M[3:, 3:] = mass * np.eye(3), R @ inertia @ R.T
    applied = np.array([0.75, -1.25, 0.6, 0.25, 0.1, -0.18])
    expected = -np.linalg.solve(jac @ np.linalg.solve(M, jac.T), jac @ np.linalg.solve(M, applied))
    previous = np.zeros(3)
    for n in range(12):
        state.body_f.assign([applied])
        solver.step(state, state, control, dt=h)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        pose_now = state.body_q.numpy()[body].astype(float)
        twist = state.body_qd.numpy()[body].astype(float)
        R = rotation_matrix(pose_now[3:])
        gap = pose_now[:3] + R @ anchor - np.asarray(world_point)
        speed = twist[:3] + np.cross(twist[3:], R @ (anchor - com))
        test.assertLess(np.linalg.norm(gap), 1e-6)
        test.assertLess(np.linalg.norm(speed), 2e-4)
        publication = solver.get_constraint_forces(state)
        test.assertTrue(publication["valid"])
        test.assertEqual(publication["force"].shape, (1, 3))
        f = publication["force"][0]
        np.testing.assert_allclose(f, mass * (twist[:3] - previous) / h - applied[:3], atol=2e-3)
        if n == 0:
            np.testing.assert_allclose(f, expected, rtol=3e-3, atol=1e-4)
            torque = M[3:, 3:] @ (twist[3:] / h) - applied[3:]
            np.testing.assert_allclose(torque, np.cross(arm, f), atol=2e-3)
        previous = twist[:3].copy()
    test.assertGreater(np.linalg.norm(twist[3:]), 1e-3)


def test_pinned_sliders_with_disparate_masses(test, device):
    """Retain each independent X pin when their inverse masses differ by five orders of magnitude."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    builder.add_mjcf(
        """<mujoco><option gravity="0 0 0"/><worldbody>
          <body name="light"><joint type="slide" axis="1 0 0"/>
            <inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/></body>
          <body name="heavy" pos="0 1 0"><joint type="slide" axis="1 0 0"/>
            <inertial pos="0 0 0" mass="100000" diaginertia="20000 20000 20000"/></body>
          </worldbody><equality><connect name="light_pin" body1="light" anchor="0 0 0"/>
          <connect name="heavy_pin" body1="heavy" anchor="0 0 0"/></equality></mujoco>""",
        convert_mjc_equality_constraints=False,
    )
    builder.joint_limit_ke[:] = builder.joint_limit_kd[:] = [0.0] * builder.joint_dof_count
    model = builder.finalize(device=device)
    control = model.control()
    control.joint_f.assign([0, 1e5])
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            solver = make_solver(model, precision=precision)
            state = solver.create_state(dt=0.01)
            solver.step(state, state, control, dt=0.01)
            test.assertTrue(solver.last_stats.converged, solver.last_stats)
            np.testing.assert_allclose(state.joint_q.numpy(), 0, atol=5e-7)
            np.testing.assert_allclose(state.joint_qd.numpy(), 0, atol=5e-6)
            # For both raw rows endpoint B is world. The heavy slider transmits +100000 N to it.
            published = solver.get_constraint_forces(state)
            test.assertTrue(published["valid"])
            test.assertEqual(published["force"].shape, (2, 3))
            np.testing.assert_allclose(published["force"][:, 0], [0, 1e5], rtol=2e-5, atol=3e-4)


def serial_mimic_slides():
    """Create two unit masses whose serial X slide coordinates coincide."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    base, tip = [builder.add_link(mass=1, inertia=wp.diag(wp.vec3(1))) for _ in range(2)]
    leader = builder.add_joint_prismatic(-1, base, axis="x", limit_ke=0, limit_kd=0, label="leader")
    follower = builder.add_joint_prismatic(base, tip, axis="x", limit_ke=0, limit_kd=0, label="follower")
    builder.add_articulation([leader, follower])
    builder.add_constraint_mimic(follower, leader)
    return builder, tip


def test_mimic_and_endpoint_force_balance(test, device):
    """Include endpoint forces and velocity corrections in the full-coordinate follower reaction."""
    builder, tip = serial_mimic_slides()
    builder.add_joint_ball(-1, tip, label="tip_pin")
    model = builder.finalize(device=device)
    solver = make_solver(model)
    state = solver.create_state(dt=0.01)
    solver.step(state, state, slider_control(model, 1), dt=0.01)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    np.testing.assert_allclose(state.joint_q.numpy()[:2], 0, atol=5e-7)
    np.testing.assert_allclose(state.joint_qd.numpy()[:2], 0, atol=5e-6)
    pin = solver.get_constraint_forces(state)
    mimic = solver.get_mimic_forces(state)
    test.assertTrue(pin["valid"] and mimic["valid"])
    pin_x, follower_x = pin["force"][0, 0], mimic["force"][0]
    np.testing.assert_allclose([pin_x, follower_x], [-0.5, 0.5], atol=3e-4)
    # Both coordinates move the tip. The mimic exerts opposite generalized forces on them.
    np.testing.assert_allclose([1 + pin_x - follower_x, pin_x + follower_x], 0, atol=3e-4)

    # The moving free body's COM circles its local anchor. Both slides and
    # their pin start with zero anchor velocity but develop a centripetal load.
    builder, tip = serial_mimic_slides()
    body = builder.add_body(
        xform=wp.transform((1.0, 0.0, 0.0), wp.quat_identity()), mass=1, inertia=wp.diag(wp.vec3(0.3))
    )
    free_start = builder.joint_qd_start[-1]
    builder.joint_qd[free_start : free_start + 6] = [0, 1, 0, 0, 0, 1]
    builder.add_joint_ball(
        tip, body, child_xform=wp.transform((-1.0, 0.0, 0.0), wp.quat_identity()), label="moving_pin"
    )
    model = builder.finalize(device=device)
    solver = make_solver(model)
    h = 0.01
    state = solver.create_state(dt=h)
    control = model.control()
    for _ in range(2):
        before = float(state.joint_qd.numpy()[0])
        solver.step(state, state, control, dt=h)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        leader_rate, follower_rate = state.joint_qd.numpy()[:2]
        np.testing.assert_allclose(follower_rate, leader_rate, atol=1e-7)
        force_on_b = solver.get_constraint_forces(state)
        mimic = solver.get_mimic_forces(state)
        test.assertTrue(force_on_b["valid"] and mimic["valid"])
        # The tip's world acceleration is twice the leader's. Its X forces
        # are +mimic and the opposite of the reported force on body B.
        expected = 2.0 * (leader_rate - before) / h + force_on_b["force"][0, 0]
        test.assertGreater(abs(expected), 1e-2)
        np.testing.assert_allclose(mimic["force"][0], expected, rtol=2e-3, atol=3e-4)


def _preloaded_loop(device, angle=0.3, arm=0.37, offset=0.61):
    """A root hinge carrying a slide and a hinge, closed by a BALL; the slide's drive preloads the loop.

    The second hinge's arm to the anchor is parallel to the slide, so in static equilibrium the loop
    carries the drive force along the slide while every coordinate stays at zero.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    direction = np.array((np.cos(angle), np.sin(angle), 0.0))
    slide_origin = arm * direction
    hinge_origin = offset * np.array((-direction[1], direction[0], 0.0))
    anchor = slide_origin + hinge_origin
    identity = wp.quat_identity()
    inertia = wp.diag(wp.vec3(0.01))
    options = {"limit_ke": 0, "limit_kd": 0, "armature": 0, "damping": 0, "friction": 0}
    base = builder.add_link(mass=1.0, inertia=inertia)
    slider = builder.add_link(xform=wp.transform(wp.vec3(*slide_origin), identity), mass=0.2, inertia=inertia)
    arm_link = builder.add_link(xform=wp.transform(wp.vec3(*hinge_origin), identity), mass=0.2, inertia=inertia)
    joints = [
        builder.add_joint_revolute(-1, base, axis="z", **options),
        builder.add_joint_prismatic(
            base, slider, axis=tuple(direction), parent_xform=wp.transform(wp.vec3(*slide_origin), identity), **options
        ),
        builder.add_joint_revolute(
            base, arm_link, axis="z", parent_xform=wp.transform(wp.vec3(*hinge_origin), identity), **options
        ),
    ]
    builder.add_articulation(joints)
    builder.add_joint_ball(
        slider,
        arm_link,
        parent_xform=wp.transform(wp.vec3(*(anchor - slide_origin)), identity),
        child_xform=wp.transform(wp.vec3(*(anchor - hinge_origin)), identity),
        label="loop",
    )
    return builder.finalize(device=device), direction, anchor, hinge_origin


def test_same_tree_load_rounding_magnitude(test, device):
    """Loop load terms that cancel within a row still bound its rounding error.

    On the root hinge the two endpoints' terms cancel; on the second hinge the two components of
    (arm x force) cancel because the arm is parallel to the force. Before P11 the rows counted
    |J^T lambda|: about 1e-16 of the products here, so their tolerance fell to the absolute floor.
    FP32 at 100 N then failed every step; FP64 at 1e4 N still converged.
    """
    for precision, push in (("fp32", 100.0), ("fp64", 1e4)):
        with test.subTest(precision=precision):
            model, direction, anchor, hinge_origin = _preloaded_loop(device)
            solver = make_solver(model, precision=precision)
            state = solver.create_state(dt=1e-3)
            control = slider_control(model, 0.0)
            force = np.zeros(model.joint_dof_count)
            force[1] = push
            control.joint_f.assign(force)
            rows = np.asarray(solver._layout.articulation_indices())
            for _ in range(3):
                solver.step(state, state, control, dt=1e-3)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                published = solver.get_constraint_forces(state)
                test.assertTrue(published["valid"])
                np.testing.assert_allclose(published["force"][0], push * direction, rtol=1e-5)
                # Independent products |column_k force_k| of each hinge column at the anchor.
                on_b = push * direction
                root = 2.0 * np.abs(np.cross((0.0, 0.0, 1.0), anchor) * on_b).sum()
                hinge = np.abs(np.cross((0.0, 0.0, 1.0), anchor - hinge_origin) * on_b).sum()
                magnitude = solver._criterion.magnitude.numpy()[rows[[0, 2]]]
                np.testing.assert_allclose(magnitude, [root, hinge], rtol=1e-5)


# The tool rotates (x, y, z) into (z, x, y); its site and the world site both lie at (1.5, 2.25, -0.5).
CONNECTED_MODEL = """<mujoco><option gravity="0 0 0"/><worldbody>
  <site name="support" pos="1.5 2.25 -.5"/>
  <body name="tool" pos="1 2 -1" quat=".5 .5 .5 .5"><freejoint/>
    <inertial pos="0 0 0" mass="1" diaginertia=".2 .3 .4"/>
    <site name="tool_site" pos=".25 .5 .5"/>
  </body></worldbody><equality>
    <connect name="world_body" body1="world" body2="tool" anchor="1.5 2.25 -.5"/>
    <connect name="tool_body" body1="tool" body2="world" anchor=".25 .5 .5"/>
    <connect name="world_B" site1="tool_site" site2="support"/>
    <connect name="world_A" site1="support" site2="tool_site"/>
  </equality></mujoco>"""


def test_world_connect_placement(test, device):
    """World-side CONNECT points move with add_mjcf, add_builder and add_world placements."""

    def check(model, placements):
        solver = make_solver(model)
        state = solver.create_state(dt=1e-3)
        force = np.array([0.8, -0.6, 1.2])
        wrenches = []
        for placement in placements:
            point = np.asarray(wp.transform_point(placement, wp.vec3(1.5, 2.25, -0.5)))
            com = np.asarray(wp.transform_point(placement, wp.vec3(1.0, 2.0, -1.0)))
            np.testing.assert_allclose(state.body_q.numpy()[len(wrenches), :3], com, atol=1e-6)
            # No moment about the pivot: the tool stays at rest and the pins carry the force.
            wrenches.append(np.r_[force, np.cross(point - com, force)])
        state.body_f.assign(np.asarray(wrenches))
        solver.step(state, state, model.control(), dt=1e-3)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        np.testing.assert_allclose(state.body_qd.numpy(), 0.0, atol=1e-6)
        reaction = solver.get_constraint_forces(state)
        test.assertEqual(len(reaction["sources"]), 4 * len(placements))
        # The world is the second endpoint of tool_body and world_B: it receives +force.
        signs = np.tile([[-1], [1], [1], [-1]], (len(placements), 1))
        np.testing.assert_allclose(reaction["force"], signs * force / 4, atol=2e-5)

    placement = wp.transform((3.0, 2.0, 1.0), wp.quat(0.5, -0.5, 0.5, 0.5))
    second = wp.transform((-1.0, 0.25, 2.0), wp.quat(-0.5, 0.5, 0.5, 0.5))
    for converted in (False, True):
        options = {"convert_mjc_equality_constraints": converted}
        with test.subTest(route="import", converted=converted):
            direct = newton.ModelBuilder(gravity=(0, 0, 0))
            direct.add_mjcf(CONNECTED_MODEL, xform=placement, **options)
            check(direct.finalize(device=device), [placement])
        source = newton.ModelBuilder(gravity=(0, 0, 0))
        source.add_mjcf(CONNECTED_MODEL, **options)
        with test.subTest(route="add_builder", converted=converted):
            copies = newton.ModelBuilder(gravity=(0, 0, 0))
            copies.add_builder(source, xform=placement, label_prefix="one")
            copies.add_builder(source, xform=second, label_prefix="two")
            check(copies.finalize(device=device), [placement, second])
        with test.subTest(route="add_world", converted=converted):
            world = newton.ModelBuilder(gravity=(0, 0, 0))
            world.add_world(source, xform=second)
            check(world.finalize(device=device), [second])
        with test.subTest(route="original", converted=converted):
            check(source.finalize(device=device), [wp.transform_identity()])


class TestConnectJoint(unittest.TestCase):
    pass


for fn in (
    test_cross_tree_sliders,
    test_spatial_reaction,
    test_checkpoint_and_rollback,
    test_distinct_site_anchors,
    test_world_pinned_rigid_actor,
    test_pinned_sliders_with_disparate_masses,
    test_mimic_and_endpoint_force_balance,
    test_same_tree_load_rounding_magnitude,
    test_world_connect_placement,
):
    add_function_test(TestConnectJoint, fn.__name__, fn, devices=get_test_devices())
