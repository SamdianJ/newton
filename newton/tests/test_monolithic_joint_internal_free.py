# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise passive internal FREE motion with moving ancestors and tilted anchors."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact_sweep import _ArticulationSweep
from newton.tests.test_monolithic_joint_ball import left_rotate, reference
from newton.tests.test_monolithic_joint_floating_base import make_solver, rotation_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices


def add_chain(builder, *, floating=False):
    """Build a movable parent, an internal FREE child and an offset fixed descendant."""
    parent, child, tip = [
        builder.add_link(mass=m, com=com, inertia=wp.diag(wp.vec3(0.12, 0.16, 0.19)))
        for m, com in ((0.9, (-0.06, 0.13, 0.07)), (1.4, (0.21, -0.13, 0.11)), (0.5, (0.12, 0.06, -0.17)))
    ]
    frame = wp.transform((0.1, -0.3, 0.2), wp.quat_rpy(0.42, 0.27, -0.32))
    root = (
        builder.add_joint_free(parent, parent_xform=frame)
        if floating
        else builder.add_joint_revolute(-1, parent, axis="z", parent_xform=frame, limit_ke=0.0, limit_kd=0.0)
    )
    joint = builder.add_joint_free(
        child,
        parent=parent,
        label=f"internal_{child}",
        parent_xform=wp.transform((-0.2, 0.16, 0.32), wp.quat_rpy(-0.37, 0.31, 0.58)),
        child_xform=wp.transform((0.17, 0.19, -0.23), wp.quat_rpy(0.41, -0.21, 0.14)),
    )
    end = builder.add_joint_fixed(
        child, tip, parent_xform=wp.transform((0.16, -0.22, 0.3), wp.quat_rpy(0.1, 0.3, -0.4))
    )
    builder.add_articulation([root, joint, end])
    if not floating:
        builder.joint_q[builder.joint_q_start[root]] = 0.43
    s = builder.joint_q_start[joint]
    builder.joint_q[s : s + 7] = [0.24, -0.36, 0.11, *wp.quat_rpy(-0.32, 0.41, 0.23)]
    return joint, child, tip


def rotation(q):
    return rotation_matrix(q / np.linalg.norm(q))


def test_kinematics(test, device):
    """Compare all six columns with Newton basis twists and independent COM/rotation differences."""
    b = newton.ModelBuilder()
    joint, child, tip = add_chain(b)
    velocity = np.array([0.47, 0.41, -0.26, 0.15, -0.34, 0.2, 0.32])
    b.joint_qd[:] = velocity.tolist()
    model = b.finalize(device=device)
    run = make_solver(model)
    state = run.create_state(dt=1e-3)
    k, obj = run._kinematics, run._objective
    q = state.joint_q.numpy().copy()
    pose, twist = reference(model, q, velocity)
    np.testing.assert_allclose(k.poses.numpy()[:, :3], pose[:, :3], atol=3e-7)
    np.testing.assert_allclose(k.rotations.numpy(), [rotation(r[3:].astype(float)) for r in pose], atol=3e-7)
    np.testing.assert_allclose(state.body_qd.numpy(), twist, atol=3e-7)
    jt, jw = k.jt.numpy().copy(), k.jw.numpy().copy()
    rn = k.rotations.numpy().copy()
    xc = model.joint_X_c.numpy()[joint].astype(float)
    lever = rotation(xc[3:]).T @ (model.body_com.numpy()[child] - xc[:3])
    s = int(model.joint_q_start.numpy()[joint])
    v = int(model.joint_qd_start.numpy()[joint])
    quat = q[s + 3 : s + 7]
    start = wp.clone(k.gather_q(state))
    obj.begin(start)

    def move(step):
        moved = q.copy()
        moved[0] += step[0]
        phi = step[v + 3 : v + 6]
        angle = np.linalg.norm(phi)
        r = left_rotate(quat, phi / angle, angle) if angle else quat
        moved[s : s + 3] += step[v : v + 3] + (rotation(quat) - rotation(r)) @ lever
        moved[s + 3 : s + 7] = r
        state.joint_q.assign(moved)
        k.evaluate_state(state)
        return k.com.numpy().copy(), k.rotations.numpy().copy()

    for i in range(v, v + 6):
        axis = np.eye(k.count)[i]
        _, basis = reference(model, q, axis)
        np.testing.assert_allclose(np.c_[jt[:, i], jw[:, i]], basis, atol=5e-7)
        eps = 2e-6
        cp, rp = move(eps * axis)
        cm, rm = move(-eps * axis)
        skew = (rp - rm) @ rn.transpose(0, 2, 1) / (2 * eps)
        np.testing.assert_allclose((cp - cm) / (2 * eps), jt[:, i], atol=5e-9)
        np.testing.assert_allclose(skew[:, [2, 0, 1], [1, 2, 0]], jw[:, i], atol=5e-9)

    sweep = _ArticulationSweep(k, np.full(k.bodies, 0.31))
    sweep_step = 1.4 * velocity
    for step in (1e-8 * velocity, sweep_step):
        com, r = move(step)
        current = k.gather_q(state)
        k.coordinate_difference(current, start, obj.step)
        np.testing.assert_allclose(obj.step.numpy(), step, atol=1e-14)
        k.evaluate_step(current, obj.step, obj.rn, obj.axes_n)
        np.testing.assert_allclose(k.com_steps.numpy(), com - obj.tn.numpy(), atol=1e-14)
        np.testing.assert_allclose(k.rotation_steps.numpy() @ rn, r - rn, atol=1e-14)
    sweep.update(start, current)
    test.assertEqual(int(sweep.status.numpy()[0]), 0)
    bound = (sweep.displacement.numpy() + sweep.numerical.numpy())[tip]
    local = np.array([0.23, -0.13, 0.11])
    for t in np.linspace(0, 1, 17):
        _, r = move(t * sweep_step)
        point = k.poses.numpy()[tip, :3] + r[tip] @ local
        if t == 0:
            initial = point.copy()
        test.assertLessEqual(np.linalg.norm(point - initial), bound)


def test_wrench_projection(test, device):
    """Recover generalized acceleration from independent world COM wrenches and Newton basis twists."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joint, child, tip = add_chain(b)
    model = b.finalize(device=device)
    n = model.joint_dof_count
    q = model.joint_q.numpy()
    pose, _ = reference(model, q, np.zeros(n))
    jac = np.stack([reference(model, q, e)[1] for e in np.eye(n)], axis=-1).astype(float)
    mass = np.zeros((n, n))
    for i, (m, inertia) in enumerate(zip(model.body_mass.numpy(), model.body_inertia.numpy(), strict=True)):
        t, w = jac[i, :3], jac[i, 3:]
        r = rotation(pose[i, 3:].astype(float))
        mass += m * t.T @ t + w.T @ r @ inertia @ r.T @ w
    wrench = np.array([-0.31, 0.42, 0.56, 0.23, -0.39, 0.51])
    run = make_solver(model)
    h = 1e-3
    start = model.joint_qd_start.numpy()[joint]
    for body, joint_load in ((child, True), (child, False), (tip, False)):
        state, ctrl = run.create_state(dt=h), model.control()
        if joint_load:
            force = np.zeros(n)
            force[start : start + 6] = wrench
            ctrl.joint_f.assign(force)
        else:
            forces = np.zeros((model.body_count, 6))
            forces[body] = wrench
            state.body_f.assign(forces)
        tau = jac[body].T @ wrench
        test.assertGreater(abs(tau[0]), 0.1)
        run.step(state, state, ctrl, dt=h)
        test.assertTrue(run.last_stats.converged)
        np.testing.assert_allclose(state.joint_qd.numpy() / h, np.linalg.solve(mass, tau), atol=2e-5, rtol=8e-5)


def test_stationary_free_children(test, device):
    """Publish zero world twist for free children at rest under a rotating parent."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    parent, child, tip = [b.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.2))) for _ in range(3)]
    hinge = b.add_joint_revolute(-1, parent, axis="z", limit_ke=0.0, limit_kd=0.0)
    first = b.add_joint_free(child, parent=parent)
    second = b.add_joint_free(tip, parent=child)
    b.add_articulation([hinge, first, second])
    b.joint_q[b.joint_q_start[first]] = 1.0
    b.joint_q[b.joint_q_start[second] + 1] = 0.5
    omega = 3.0
    b.joint_qd[:7] = [omega, 0.0, -omega, 0.0, 0.0, 0.0, -omega]
    model = b.finalize(device=device)
    run = make_solver(model)
    h = 0.02
    state = run.create_state(dt=h)
    initial = state.body_q.numpy()[1:].copy()
    for _ in range(3):
        run.step(state, state, model.control(), dt=h)
        test.assertTrue(run.last_stats.converged)
        np.testing.assert_allclose(state.body_q.numpy()[1:], initial, atol=2e-7)
        np.testing.assert_allclose(state.body_qd.numpy()[1:], 0.0, atol=2e-7)
        _, twist = reference(model, state.joint_q.numpy(), state.joint_qd.numpy())
        np.testing.assert_allclose(twist[1:], 0.0, atol=8e-7)


def test_packed_trees(test, device):
    """Keep relative FREE coordinates and controls distinct from floating roots in a multi-tree model."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    first, _, _ = add_chain(b, floating=True)
    second, _, _ = add_chain(b)
    model = b.finalize(device=device)
    run = make_solver(model)
    h = 1e-3
    state, ctrl = run.create_state(dt=h), model.control()
    force = ctrl.joint_f.numpy()
    for joint, scale in ((first, 1.0), (second, -0.5)):
        v = model.joint_qd_start.numpy()[joint]
        force[v : v + 6] = scale * np.array([0.21, -0.11, 0.24, 0.18, 0.52, -0.16])
    ctrl.joint_f.assign(force)
    run.step(state, state, ctrl, dt=h)
    test.assertTrue(run.last_stats.converged)
    # Both parents are dynamically free to stay at rest under loads applied only to their children.
    np.testing.assert_allclose(state.body_qd.numpy()[[0, 3]], 0.0, atol=5e-8)
    pose, twist = reference(model, state.joint_q.numpy(), state.joint_qd.numpy())
    np.testing.assert_allclose(state.body_q.numpy(), pose, atol=8 * np.finfo(np.float32).eps)
    np.testing.assert_allclose(state.body_qd.numpy(), twist, atol=3e-7)
    q = state.joint_q.numpy()
    s = model.joint_q_start.numpy()[second]
    q[s + 3 : s + 7] = 0
    state.joint_q.assign(q)
    with test.assertRaisesRegex(ValueError, "unit quaternion"):
        run.reset_state(state, dt=h)
    armature = model.joint_armature.numpy()
    armature[-1] = 0.1
    model.joint_armature.assign(armature)
    with test.assertRaisesRegex(ValueError, "Passive FREE joint 'internal_4'.*armature"):
        make_solver(model)


def _combined_tree(device):
    """One floating tree: a mimic leader, an internal FREE below it, then a BALL, a three-angle D6 with a slide and
    the mimic follower at the tip; the root and the tip touch the ground."""
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    inertia = wp.diag(wp.vec3(0.004, 0.005, 0.006))
    base, arm, mid, ball_child, d6_child, finger = (
        b.add_link(mass=m, com=c, inertia=inertia)
        for m, c in (
            (1.5, (0.01, -0.02, 0.0)),
            (0.4, (0.05, 0.0, 0.01)),
            (0.3, (0.02, 0.03, -0.01)),
            (0.25, (-0.01, 0.02, 0.03)),
            (0.2, (0.03, -0.01, 0.02)),
            (0.15, (0.0, 0.02, -0.02)),
        )
    )

    def axis(value):
        return b.JointDofConfig(axis=value, limit_ke=0, limit_kd=0)

    root = b.add_joint_free(base)
    leader = b.add_joint_revolute(
        base,
        arm,
        axis=(0, 1, 0),
        limit_ke=0,
        limit_kd=0,
        label="leader",
        parent_xform=wp.transform((0.1, 0, 0), wp.quat_rpy(0.1, 0.2, -0.1)),
    )
    free = b.add_joint_free(
        mid,
        parent=arm,
        label="inner_free",
        parent_xform=wp.transform((0.12, 0.02, -0.03), wp.quat_rpy(0.3, -0.2, 0.4)),
        child_xform=wp.transform((-0.02, 0.03, 0.01), wp.quat_rpy(-0.1, 0.25, 0.15)),
    )
    ball = b.add_joint_ball(
        mid, ball_child, label="ball", parent_xform=wp.transform((0.06, -0.02, 0.01), wp.quat_rpy(0.2, 0.1, 0.3))
    )
    d6 = b.add_joint_d6(
        ball_child,
        d6_child,
        linear_axes=[axis((1, 0, 0))],
        angular_axes=[axis("x"), axis("z"), axis("y")],
        parent_xform=wp.transform((0.05, 0.03, -0.02), wp.quat_rpy(-0.2, 0.3, 0.1)),
        label="wrist",
    )
    follower = b.add_joint_revolute(
        d6_child,
        finger,
        axis=(0, 0, 1),
        limit_ke=0,
        limit_kd=0,
        label="follower",
        parent_xform=wp.transform((0.04, 0, 0), wp.quat_identity()),
    )
    b.add_articulation([root, leader, free, ball, d6, follower])
    b.add_constraint_mimic(follower, leader, coef0=0.05, coef1=-0.8)
    q = b.joint_q
    q[b.joint_q_start[root] + 2] = 0.151
    b.joint_qd[b.joint_qd_start[root] + 2] = -0.5
    b.joint_qd[b.joint_qd_start[leader]] = 0.4
    b.joint_qd[b.joint_qd_start[follower]] = -0.32
    q[b.joint_q_start[leader]] = 0.2
    s = b.joint_q_start[free]
    q[s : s + 7] = [0.03, -0.02, 0.04, *wp.quat_rpy(0.2, -0.1, 0.3)]
    s = b.joint_q_start[ball]
    q[s : s + 4] = list(wp.quat_rpy(-0.15, 0.2, 0.1))
    s = b.joint_q_start[d6]
    q[s : s + 4] = [0.01, 0.3, -0.25, 0.2]
    q[b.joint_q_start[follower]] = 0.05 - 0.8 * 0.2
    shape = b.ShapeConfig(density=0, margin=1e-4)
    b.add_shape_sphere(base, radius=0.15, cfg=shape)
    b.add_shape_sphere(finger, radius=0.03, cfg=shape)
    b.add_ground_plane(cfg=shape)
    return b.finalize(device=device), (leader, follower)


def test_combined_joints_with_contact(test, device):
    """Mimic across an internal FREE, with BALL and three-angle D6 below it, under gravity and ground contact.

    Each step converges; published link poses and twists equal Newton FK of the published coordinates; the mimic
    relation holds; the generalized contact force equals J^T w of the published wrenches; checkpoint replay is exact.
    """
    for precision, tolerance in (("fp64", 1e-6), ("fp32", 2e-6)):
        with test.subTest(precision=precision):
            model, (leader, follower) = _combined_tree(device)
            starts = model.joint_q_start.numpy()
            run = make_solver(model, precision=precision, contact_stiffness=1e6)
            h = 1e-3
            state, control = run.create_state(dt=h), model.control()
            loaded = 0
            for _ in range(8):
                run.step(state, state, control, dt=h)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                q = state.joint_q.numpy()
                pose, twist = reference(model, q.astype(np.float32), state.joint_qd.numpy().astype(np.float32))
                np.testing.assert_allclose(state.body_q.numpy(), pose, atol=tolerance)
                np.testing.assert_allclose(state.body_qd.numpy(), twist, atol=tolerance)
                test.assertLess(abs(q[starts[follower]] - (0.05 - 0.8 * q[starts[leader]])), 1e-8)
                reaction = run.get_contact_forces(state)
                loaded += bool(np.abs(reaction.body_wrench).max() > 0)
                basis = np.eye(model.joint_dof_count)
                projected = [np.sum(reference(model, q.astype(np.float32), e)[1] * reaction.body_wrench) for e in basis]
                scale = max(1e-12, float(np.abs(projected).max()))
                np.testing.assert_allclose(reaction.joint_force, projected, atol=1e-6 * scale)
            test.assertGreaterEqual(loaded, 6)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "state.npz"
                run.save_checkpoint(state, path)
                run.step(state, state, control, dt=h)
                expected = [a.copy() for a in (state.joint_q.numpy(), state.joint_qd.numpy(), state.body_qd.numpy())]
                run.load_checkpoint(state, path)
                run.step(state, state, control, dt=h)
                for value, reference_value in zip(
                    (state.joint_q.numpy(), state.joint_qd.numpy(), state.body_qd.numpy()), expected, strict=True
                ):
                    np.testing.assert_array_equal(value, reference_value)


class TestInternalFreeJoint(unittest.TestCase):
    pass


for fn in (
    test_kinematics,
    test_wrench_projection,
    test_stationary_free_children,
    test_packed_trees,
    test_combined_joints_with_contact,
):
    add_function_test(TestInternalFreeJoint, fn.__name__, fn, devices=get_test_devices())
