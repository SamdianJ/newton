# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Five locked directions and the signed free coordinate of native scalar loop joints."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import constraints
from newton.tests.test_monolithic_joint_ball import left_rotate
from newton.tests.test_monolithic_joint_connect import endpoint_kinematics
from newton.tests.test_monolithic_joint_floating_base import make_solver, rotation_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices


def pair_model(device, kind):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    axis = np.array([1.0, 2.0, -2.0]) / 3.0
    parent = wp.quat(0.5, 0.5, -0.5, 0.5)
    world_axis = rotation_matrix(np.array(parent)) @ axis
    anchors = np.array([[0.125, -0.0625, 0.25], [-0.25, 0.125, -0.0625]])
    origin = np.array([0.25, -0.125, 0.375])
    slide = kind == newton.JointType.PRISMATIC
    travel = 0.375 if slide else 0.65
    child = parent if slide else parent * wp.quat_from_axis_angle(wp.vec3(axis), travel)
    points = [origin, origin + travel * world_axis if slide else origin]
    for i, (rot, point) in enumerate(zip((parent, child), points, strict=True)):
        body_origin = point - rotation_matrix(np.array(rot)) @ anchors[i]
        builder.add_body(
            xform=wp.transform(body_origin, rot),
            mass=1.25 - 0.5 * i,
            com=(0.0625, 0.125, -0.0625),
            inertia=wp.diag(wp.vec3(0.25, 0.30, 0.35)),
        )
    add = builder.add_joint_prismatic if slide else builder.add_joint_revolute
    joint = add(
        0,
        1,
        axis=axis,
        parent_xform=wp.transform(anchors[0], wp.quat_identity()),
        child_xform=wp.transform(anchors[1], wp.quat_identity()),
        armature=0,
        friction=0,
        damping=0,
        limit_ke=0,
        limit_kd=0,
        label="guide",
    )
    builder.joint_q[builder.joint_q_start[joint]] = travel
    return builder.finalize(device=device), anchors, world_axis, travel


def test_loaded_loop(test, device):
    """Infer B's anchor force and pure couple from independent COM equations."""
    h = 0.001
    applied = np.array([[1.2, -0.83, 0.61, 0.27, 0.47, -0.31], [-0.19, 0.62, 0.33, -0.12, 0.23, 0.17]])
    for kind in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC):
        with test.subTest(kind=kind):
            slide = kind == newton.JointType.PRISMATIC
            m, anchors, axis, travel = pair_model(device, kind)
            solver = make_solver(m)
            state = solver.create_state(dt=h)
            np.testing.assert_allclose(state.joint_q.numpy()[-1], travel, atol=1e-6)
            poses = state.body_q.numpy().astype(float)
            d, point_jac = endpoint_kinematics(poses, anchors, m.body_com.numpy())
            angular = np.zeros((3, 12))
            angular[:, 3:6], angular[:, 9:12] = -np.eye(3), np.eye(3)
            _, _, vh = np.linalg.svd(axis.reshape(1, 3))
            normals = vh[1:]
            linear_rows, angular_rows = (normals, np.eye(3)) if slide else (np.eye(3), normals)
            if slide:
                # d/dt in A's rotating frame, including a finite guide extension.
                point_jac[:, 3:6] -= np.cross(np.eye(3), d).T
            G = np.vstack((linear_rows @ point_jac, angular_rows @ angular))
            test.assertEqual(np.linalg.matrix_rank(G), 5)
            mass = np.zeros((12, 12))
            for i, pose in enumerate(poses):
                rot = rotation_matrix(pose[3:])
                block = slice(6 * i, 6 * i + 3)
                spin = slice(6 * i + 3, 6 * i + 6)
                mass[block, block] = np.eye(3) * m.body_mass.numpy()[i]
                mass[spin, spin] = rot @ m.body_inertia.numpy()[i] @ rot.T
            free = np.linalg.solve(mass, applied.ravel())
            response = np.linalg.solve(mass, G.T)
            lag = np.linalg.solve(G @ response, -G @ free)
            force = linear_rows.T @ lag[: len(linear_rows)]
            moment = angular_rows.T @ lag[len(linear_rows) :]
            expected = free + response @ lag
            state.body_f.assign(applied)
            solver.step(state, state, m.control(), dt=h)
            test.assertTrue(solver.last_stats.converged, solver.last_stats)
            reported = solver.get_constraint_forces(state)
            test.assertTrue(reported["valid"])
            np.testing.assert_allclose(reported["force"][0], force, rtol=4e-3, atol=6e-4)
            np.testing.assert_allclose(reported["torque"][0], moment, rtol=4e-3, atol=6e-4)
            twist = state.body_qd.numpy().astype(float).ravel()
            np.testing.assert_allclose(twist / h, expected, rtol=4e-3, atol=2e-3)
            free_rate = axis @ ((point_jac if slide else angular) @ twist)
            test.assertGreater(abs(free_rate), 1e-5)
            np.testing.assert_allclose(state.joint_qd.numpy()[-1], free_rate, atol=1e-7)
            free_load = force if slide else moment
            np.testing.assert_allclose(axis @ free_load, 0, atol=1e-8)
            # Compare the two physical endpoint powers with virtual work of the five rows.
            virtual = np.linspace(-0.9, 0.7, 12)
            _, raw_point_jac = endpoint_kinematics(poses, anchors, m.body_com.numpy())
            power = force @ raw_point_jac @ virtual + moment @ angular @ virtual
            if slide:
                power -= np.cross(d, force) @ virtual[3:6]
                test.assertGreater(np.linalg.norm(np.cross(d, force)), 0.05)
            np.testing.assert_allclose(power, lag @ G @ virtual, atol=1e-12)


def test_finite_pose_jacobian(test, device):
    """Differentiate accepted geometry off the manifold, including the moving rail frame."""
    h = 2e-5
    for kind in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC):
        with test.subTest(kind=kind):
            m, _, _, _ = pair_model(device, kind)
            solver = make_solver(m)
            state = solver.create_state(dt=0.001)
            history = state._monolithic_coupled
            eq = solver._connections
            centers, rotations = history.rigid_com.numpy().copy(), history.rigid_rotation.numpy().copy()
            centers[1] += [0.07, -0.02, 0.09]
            rotations[1] = left_rotate(rotations[1], np.array([0.0, 1.0, 0.0]), 0.70)
            history.rigid_rotation.assign(rotations)
            history.rigid_com.assign(centers)
            _, jac = eq.evaluate(state)
            for i, rows in enumerate(eq.rigid.rows_numpy):
                for j in range(6):
                    axis = np.eye(3)[j % 3]
                    values = []
                    for delta in (h, -h):
                        com, rot = centers.copy(), rotations.copy()
                        if j < 3:
                            com[i] += axis * delta
                        else:
                            rot[i] = left_rotate(rot[i], axis, delta)
                        history.rigid_com.assign(com)
                        history.rigid_rotation.assign(rot)
                        values.append(eq.evaluate(state)[0].ravel())
                    np.testing.assert_allclose(jac[:, rows[j]], (values[0] - values[1]) / (2 * h), atol=3e-8)
            if kind == newton.JointType.PRISMATIC:
                # A common global spin changes the two world anchor velocities at finite separation.
                # The parent-frame translation is invariant under this simultaneous rigid motion.
                omega = np.array([0.37, -0.51, 0.25])
                virtual = np.zeros(jac.shape[1])
                for center, rows in zip(centers, eq.rigid.rows_numpy, strict=True):
                    virtual[rows] = np.r_[np.cross(omega, center), omega]
                np.testing.assert_allclose(jac @ virtual, 0, atol=1e-10)


def test_hinge_angle_crossing(test, device):
    """A positive physical moment advances a previously unwrapped signed coordinate across pi."""
    h = 0.01
    angle = np.pi - 4e-4
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    carrier = b.add_body(mass=1.0, inertia=wp.diag(wp.vec3(0.25)))
    body = b.add_body(
        xform=wp.transform((0, 0, 0), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), angle)),
        mass=1.0,
        inertia=wp.diag(wp.vec3(0.25)),
    )
    joint = b.add_joint_revolute(
        carrier, body, axis=(0, 0, 1), armature=0, damping=0, friction=0, limit_ke=0, limit_kd=0, label="wheel"
    )
    seed = 2 * np.pi + angle
    b.joint_q[b.joint_q_start[joint]] = seed
    model = b.finalize(device=device)
    solver = make_solver(model)
    state = solver.create_state(dt=h)
    previous = state.joint_q.numpy()[-1]
    np.testing.assert_allclose(previous, seed, atol=1e-6)
    for k in range(1, 5):
        state.body_f.assign([[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1]])
        solver.step(state, state, model.control(), dt=h)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        q, qd = state.joint_q.numpy()[-1], state.joint_qd.numpy()[-1]
        test.assertTrue(previous < q < previous + 0.01)
        np.testing.assert_allclose(qd, 4 * k * h, atol=3e-5)
        previous = q
    test.assertGreater(previous, 3 * np.pi)


def test_reversed_hinge_assembly(test, device):
    """Coincident pins with opposite local axes do not form an assembled revolute joint."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    for _ in range(2):
        b.add_body(mass=1.0, inertia=wp.diag(wp.vec3(0.25)))
    b.add_joint_revolute(
        0,
        1,
        axis=(0, 0, 1),
        child_xform=wp.transform((0, 0, 0), wp.quat(1, 0, 0, 0)),
        armature=0,
        damping=0,
        friction=0,
        limit_ke=0,
        limit_kd=0,
        label="opposed_wheel",
    )
    with test.assertRaisesRegex(ValueError, "opposed_wheel"):
        make_solver(b.finalize(device=device)).create_state(dt=0.001)


def test_reversed_hinge_trial_is_rejected(test, device):
    """A line-search trial on the reversed-axis singularity of a hinge loop is rejected, not raised."""
    model, _, _, _ = pair_model(device, newton.JointType.REVOLUTE)
    solver = make_solver(model)
    state = solver.create_state(dt=1e-3)
    state.body_f.assign([[0.0, 0.0, 0.0, 0.3, -0.2, 0.1], [0.0, 0.0, 0.0, -0.1, 0.2, 0.25]])
    evaluate = constraints.PointConnections.evaluate
    hits = []

    def singular_first_trial(self, state_):
        if state_ is solver._trial and not hits:
            hits.append(True)
            raise getattr(constraints, "_ReversedHingeAxes", ValueError)(
                f"Reversed hinge axes for {self.rows[0].source}"
            )
        return evaluate(self, state_)

    with patch.object(constraints.PointConnections, "evaluate", singular_first_trial):
        solver.step(state, state, model.control(), dt=1e-3)
    test.assertTrue(hits)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    rejected = [t for t in solver.last_stats.variational["trials"] if "domain_failure" in t]
    test.assertEqual(len(rejected), 1)
    test.assertIn("Reversed hinge axes for Newton REVOLUTE 'guide'", rejected[0]["domain_failure"])


def test_constrained_direction_failure_is_named(test, device):
    """A step whose constrained direction cannot be formed names the hard constraint and the cause."""
    model, _, _, _ = pair_model(device, newton.JointType.REVOLUTE)
    solver = make_solver(model)
    state = solver.create_state(dt=1e-3)
    state.body_f.assign([[0.0, 0.0, 0.0, 0.3, -0.2, 0.1], [0.0, 0.0, 0.0, -0.1, 0.2, 0.25]])

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("Matrix is not positive definite")

    with patch.object(constraints, "_schur_direction", singular):
        solver.step(state, state, model.control(), dt=1e-3)
    stats = solver.last_stats
    test.assertFalse(stats.converged)
    test.assertEqual(stats.status, solver.Status.REGULARIZATION_EXHAUSTED)
    test.assertIn("constraint_schur_factorization", stats.failure_reason)
    test.assertIn("Newton REVOLUTE 'guide'", stats.failure_reason)
    attempts = stats.variational["linear_direction_attempts"]
    test.assertTrue(attempts)
    test.assertTrue(all(str(a["failure_reason"]).startswith("constraint_schur_factorization") for a in attempts))


class TestScalarLoopJoint(unittest.TestCase):
    pass


for fn in (
    test_loaded_loop,
    test_finite_pose_jacobian,
    test_hinge_angle_crossing,
    test_reversed_hinge_assembly,
    test_reversed_hinge_trial_is_rejected,
    test_constrained_direction_failure_is_named,
):
    add_function_test(TestScalarLoopJoint, fn.__name__, fn, devices=get_test_devices())
