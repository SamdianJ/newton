# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Spherical joint motion and virtual work in tilted parent and child frames."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact_sweep import _ArticulationSweep
from newton._src.solvers.monolithic.convergence import Unit
from newton.tests.test_monolithic_joint_floating_base import make_solver, rotation_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices


def add_chain(builder, *, floating=False):
    """An upstream moving joint and a prismatic descendant with an offset COM."""
    parent, child, tip = [
        builder.add_link(mass=m, com=com, inertia=wp.diag(wp.vec3(0.12, 0.15, 0.17)))
        for m, com in ((0.8, (0.11, -0.07, 0.15)), (1.3, (-0.22, 0.13, 0.09)), (0.5, (0.07, 0.14, -0.21)))
    ]
    frame = wp.transform((0.27, -0.19, 0.61), wp.quat_rpy(-0.42, 0.31, 0.52))
    parent_frame = wp.transform((0.13, 0.22, -0.17), wp.quat_rpy(0.31, -0.56, 0.43))
    root = (
        builder.add_joint_free(parent, parent_xform=frame)
        if floating
        else builder.add_joint_revolute(-1, parent, parent_xform=frame, axis="y", limit_ke=0.0, limit_kd=0.0)
    )
    ball = builder.add_joint_ball(
        parent,
        child,
        parent_xform=parent_frame,
        child_xform=wp.transform((-0.18, 0.09, 0.12), wp.quat_rpy(-0.27, 0.19, -0.41)),
        label="shoulder",
    )
    slider = builder.add_joint_prismatic(child, tip, axis="z", limit_ke=0.0, limit_kd=0.0)
    builder.add_articulation([root, ball, slider])
    s = builder.joint_q_start[ball]
    # Nonidentity orientation close to pi, with a nonzero scalar joint on each side.
    axis = np.array([2.0, -1.0, 3.0]) / np.sqrt(14.0)
    builder.joint_q[s : s + 4] = [*axis * np.sin(1.57), np.cos(1.57)]
    if not floating:
        builder.joint_q[builder.joint_q_start[root]] = 0.39
    builder.joint_q[builder.joint_q_start[slider]] = 0.14
    return ball, tip


def left_rotate(q, axis, angle):
    v = np.asarray(axis) * np.sin(angle / 2)
    w = np.cos(angle / 2)
    return np.r_[w * q[:3] + q[3] * v + np.cross(v, q[:3]), w * q[3] - v @ q[:3]]


def reference(model, q, v):
    state = model.state()
    newton.eval_fk(
        model, wp.array(q, dtype=float, device=model.device), wp.array(v, dtype=float, device=model.device), state
    )
    return state.body_q.numpy(), state.body_qd.numpy()


def test_anchor_columns(test, device):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joint, tip = add_chain(b)
    model = b.finalize(device=device)
    run = make_solver(model)
    state = run.create_state(dt=0.001)
    k = run._kinematics
    np.testing.assert_array_equal(run._criterion.rows.units, [Unit.TORQUE] * 4 + [Unit.FORCE])
    qs, vs = model.joint_q_start.numpy()[joint], model.joint_qd_start.numpy()[joint]
    q = state.joint_q.numpy().copy()
    jt, jw, rn = (a.numpy().copy() for a in (k.jt, k.jw, k.rotations))
    eps = 1e-6
    ref, _ = reference(model, q, np.zeros(k.count))
    np.testing.assert_allclose(k.poses.numpy()[:, :3], ref[:, :3], atol=2e-7)
    quats = ref[:, 3:].astype(float)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    np.testing.assert_allclose(rn, [rotation_matrix(r) for r in quats], atol=4e-7)
    sweep = _ArticulationSweep(k, np.full(k.bodies, 0.35))
    start = wp.clone(k.gather_q(state))

    def evaluate(axis, angle):
        trial = q.copy()
        trial[qs : qs + 4] = left_rotate(q[qs : qs + 4], axis, angle)
        state.joint_q.assign(trial)
        k.evaluate_state(state)
        return k.com.numpy().copy(), k.rotations.numpy().copy()

    def point(axis, angle):
        _, rot = evaluate(axis, angle)
        return k.poses.numpy()[tip, :3] + rot[tip] @ np.array([0.21, -0.14, 0.19])

    for i, axis in enumerate(np.eye(3)):
        _, twist = reference(model, q, np.eye(k.count)[vs + i])
        np.testing.assert_allclose(jt[:, vs + i], twist[:, :3], atol=8 * np.finfo(np.float32).eps)
        np.testing.assert_allclose(jw[:, vs + i], twist[:, 3:], atol=8 * np.finfo(np.float32).eps)

        cp, rp = evaluate(axis, eps)
        cm, rm = evaluate(axis, -eps)
        np.testing.assert_allclose((cp - cm) / (2 * eps), jt[:, vs + i], atol=2e-9)
        skew = (rp - rm) @ rn.transpose(0, 2, 1) / (2 * eps)
        np.testing.assert_allclose(skew[:, [2, 0, 1], [1, 2, 0]], jw[:, vs + i], atol=2e-9)
        evaluate(axis, 0.7)
        sweep.update(start, k.gather_q(state))
        bound = sweep.displacement.numpy()[tip] + sweep.numerical.numpy()[tip]

        p0 = point(axis, 0)
        for t in np.linspace(0.0, 0.7, 13):
            test.assertLessEqual(np.linalg.norm(point(axis, t) - p0), bound)


def test_relative_step(test, device):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joint, _ = add_chain(b)
    model = b.finalize(device=device)
    run = make_solver(model)
    state = run.create_state(dt=0.001)
    k, obj = run._kinematics, run._objective
    q = state.joint_q.numpy().copy()
    s = model.joint_q_start.numpy()[joint]
    obj.begin(k.gather_q(state))
    rn = obj.rn.numpy()
    axis = np.array([-2.0, 3.0, 1.0]) / np.sqrt(14.0)
    for angle in (0.43, 1e-9):
        # Simultaneous, noncommuting motion of the upstream hinge and BALL.
        step = np.r_[0.6 * angle, axis * angle, -0.3 * angle]
        moved = q.copy()
        moved[0] += step[0]
        moved[s : s + 4] = left_rotate(q[s : s + 4], axis, angle)
        moved[-1] += step[-1]
        state.joint_q.assign(moved)
        current = k.gather_q(state)
        k.evaluate(current)
        k.evaluate_step(current, wp.array(step, dtype=k.dtype, device=device), obj.rn, obj.axes_n)
        np.testing.assert_allclose(k.com_steps.numpy(), k.com.numpy() - obj.tn.numpy(), atol=6e-15)
        np.testing.assert_allclose(k.rotation_steps.numpy() @ rn, k.rotations.numpy() - rn, atol=6e-15)


def test_torque_projection(test, device):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    joint, tip = add_chain(b)
    model = b.finalize(device=device)
    q = model.joint_q.numpy()
    n = model.joint_dof_count
    # Independent mass matrix and generalized load from Newton basis twists.
    pose, _ = reference(model, q, np.zeros(n))
    J = np.stack([reference(model, q, basis)[1] for basis in np.eye(n)], axis=-1).astype(float)
    M = np.zeros((n, n))
    for i, (mass, inertia) in enumerate(zip(model.body_mass.numpy(), model.body_inertia.numpy(), strict=True)):
        R = rotation_matrix(pose[i, 3:].astype(float))
        linear, angular = J[i, :3], J[i, 3:]
        M += mass * linear.T @ linear + angular.T @ R @ inertia @ R.T @ angular
    wrench = np.array([0.34, -0.28, 0.19, 0.25, 0.31, -0.17])
    tau = J[tip].T @ wrench
    run = make_solver(model)
    h = 0.001
    outputs = []
    for body_load in (True, False):
        state, control = run.create_state(dt=h), model.control()
        if body_load:
            forces = np.zeros((model.body_count, 6))
            forces[tip] = wrench
            state.body_f.assign(forces)
        else:
            # Same physical pose with opposite quaternion sign.
            initial = state.joint_q.numpy()
            s = model.joint_q_start.numpy()[joint]
            initial[s : s + 4] *= -1
            state.joint_q.assign(initial)
            run.reset_state(state, dt=h)
            control.joint_f.assign(tau)
        run.step(state, state, control, dt=h)
        test.assertTrue(run.last_stats.converged)
        acceleration = state.joint_qd.numpy() / h
        np.testing.assert_allclose(acceleration, np.linalg.solve(M, tau), rtol=8e-5, atol=2e-5)
        outputs.append(acceleration)
    np.testing.assert_allclose(outputs[0], outputs[1], rtol=8e-5, atol=2e-5)


def test_packed_trees_and_reset(test, device):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    first, _ = add_chain(b, floating=True)
    second, _ = add_chain(b)
    model = b.finalize(device=device)
    run = make_solver(model)
    h = 0.001
    state, ctrl = run.create_state(dt=h), model.control()
    force = ctrl.joint_f.numpy()
    for joint, load in ((first, (0.21, -0.17, 0.33)), (second, (-0.12, 0.29, 0.08))):
        s = model.joint_qd_start.numpy()[joint]
        force[s : s + 3] = load
    ctrl.joint_f.assign(force)
    run.step(state, state, ctrl, dt=h)
    test.assertTrue(run.last_stats.converged)
    pose, twist = reference(model, state.joint_q.numpy(), state.joint_qd.numpy())
    np.testing.assert_allclose(state.body_q.numpy()[:, :3], pose[:, :3], atol=3e-7)
    np.testing.assert_allclose(state.body_qd.numpy(), twist, atol=3e-7)
    s = model.joint_q_start.numpy()[second]
    q = state.joint_q.numpy().copy()
    q[s : s + 4] = 0.0
    state.joint_q.assign(q)
    before = state._monolithic_coupled.bound_q.numpy().copy()
    with test.assertRaisesRegex(ValueError, "unit quaternion"):
        run.reset_state(state, dt=h)
    np.testing.assert_array_equal(before, state._monolithic_coupled.bound_q.numpy())
    np.testing.assert_array_equal(q, state.joint_q.numpy())


def test_contact_projection(test, device):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _, tip = add_chain(b)
    local = np.array([0.16, 0.08, 0.02])
    radius = 0.08
    probe = b.finalize(device="cpu")
    initial, _ = reference(probe, probe.joint_q.numpy(), probe.joint_qd.numpy())
    center = initial[tip, :3] + rotation_matrix(initial[tip, 3:]) @ local
    b.add_shape_sphere(
        tip, xform=wp.transform(local, wp.quat_identity()), radius=radius, cfg=b.ShapeConfig(density=0.0, margin=0.0)
    )
    b.add_ground_plane(height=float(center[2] - radius + 0.0012))
    model = b.finalize(device=device)
    run = make_solver(model, friction_coefficient=0.0, contact_stiffness=1e6)
    h = 0.001
    state, control = run.create_state(dt=h), model.control()
    run.step(state, state, control, dt=h)
    test.assertTrue(run.last_stats.converged)
    reaction = run.get_contact_forces(state)
    test.assertTrue(reaction.force_valid)
    test.assertGreater(reaction.body_wrench[tip, 2], 1e-4)
    q = state.joint_q.numpy()
    expected = [np.sum(reference(model, q, unit)[1] * reaction.body_wrench) for unit in np.eye(model.joint_dof_count)]
    np.testing.assert_allclose(reaction.joint_force, expected, atol=1e-6, rtol=2e-5)


def test_passive_parameters(test, device):
    b = newton.ModelBuilder()
    joint, _ = add_chain(b)
    model = b.finalize(device=device)
    dof = model.joint_qd_start.numpy()[joint] + 2
    for name, value in (("joint_target_kd", 0.5), ("joint_armature", 0.1), ("joint_limit_upper", 0.4)):
        field = getattr(model, name)
        original = field.numpy().copy()
        modified = original.copy()
        modified[dof] = value
        field.assign(modified)
        with test.assertRaisesRegex(ValueError, "BALL joint.*shoulder"):
            make_solver(model)
        field.assign(original)


class TestBallJoint(unittest.TestCase):
    pass


for fn in (
    test_anchor_columns,
    test_relative_step,
    test_torque_projection,
    test_packed_trees_and_reset,
    test_contact_projection,
    test_passive_parameters,
):
    add_function_test(TestBallJoint, fn.__name__, fn, devices=get_test_devices())
