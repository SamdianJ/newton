# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mixed-axis D6 coordinates, moving pivots and work-conjugate loads."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact_sweep import _ArticulationSweep
from newton._src.solvers.monolithic.convergence import Unit
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_joint_ball import reference
from newton.tests.test_monolithic_joint_floating_base import make_solver, rotation_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices


def chain(device, linear, angular, *, floating=False, gains=False, contact=False):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    parent, child, tip = [
        b.add_link(mass=mass, com=com, inertia=wp.diag(wp.vec3(0.21, 0.35, 0.42)))
        for mass, com in ((0.9, (0.13, -0.08, 0.16)), (1.4, (-0.11, 0.13, -0.23)), (0.6, (0.17, 0.05, 0.14)))
    ]
    root = b.add_joint_free(parent) if floating else b.add_joint_revolute(-1, parent, axis="y", limit_ke=0, limit_kd=0)

    def config(axis):
        return b.JointDofConfig(
            axis=axis,
            limit_ke=0,
            limit_kd=0,
            target_ke=2 if gains else 0,
            actuator_mode=newton.JointTargetMode.POSITION if gains else newton.JointTargetMode.NONE,
        )

    d6 = b.add_joint_d6(
        parent,
        child,
        linear_axes=[config(a) for a in linear],
        angular_axes=[config(a) for a in angular],
        parent_xform=wp.transform((0.3, -0.14, 0.27), wp.quat_rpy(0.35, -0.51, 0.62)),
        child_xform=wp.transform((-0.11, 0.19, 0.15), wp.quat_rpy(-0.47, 0.16, 0.29)),
        label="wrist",
    )
    # A zero-axis D6 is a weld. Its offset also makes the descendant wrench sensitive to the pivot.
    weld = b.add_joint_d6(child, tip, parent_xform=wp.transform((0.21, -0.19, 0.14), wp.quat_rpy(-0.27, 0.44, 0.31)))
    b.add_articulation([root, d6, weld])
    if not floating:
        b.joint_q[0] = 0.36
    start = b.joint_q_start[d6]
    b.joint_q[start:] = [0.29, -0.18, 0.21][: len(linear)] + [0.48, -0.39, 0.59][: len(angular)]
    if contact:
        probe = b.finalize(device="cpu")
        initial, _ = reference(probe, probe.joint_q.numpy(), probe.joint_qd.numpy())
        point = np.array([0.16, -0.09, 0.13])
        height = (initial[tip, :3] + rotation_matrix(initial[tip, 3:]) @ point)[2]
        b.add_shape_sphere(
            tip, xform=wp.transform(point, wp.quat_identity()), radius=0.08, cfg=b.ShapeConfig(density=0, margin=0)
        )
        b.add_ground_plane(height=float(height - 0.08 + 0.0012))
    return b.finalize(device=device)


LINEAR = ((1, 0, 0), (0, 2, 1), (0, -1, 2))
# Include an odd permutation and a two-axis basis that Newton maps through its offset quaternion.
ANGULAR = ("x", "z", "y")
OBLIQUE = ((1, 1, 0), (0, 1, -2))


def native_pose_at(k, state, coordinates):
    state.joint_q.assign(coordinates)
    k.evaluate_state(state)
    return k.com.numpy().copy(), k.rotations.numpy().copy()


def test_fk_and_columns(test, device):
    """Compare projected twists with Newton FK and differentiate each coordinate independently."""
    # This valid oblique pair puts the offset matrix trace on Newton's FP32 branch boundary.
    boundary = ((-0.7313190698623657, 0.682035505771637, 0), (-0.953382670879364, 0.30176401138305664, 0))
    for nt, angles in ((0, ()), (2, ()), (0, OBLIQUE), (0, boundary), (1, ("z",)), (2, OBLIQUE), (3, ANGULAR)):
        with test.subTest(linear=nt, angular=angles):
            model = chain(device, LINEAR[:nt], angles)
            run = make_solver(model)
            state = run.create_state(dt=0.001)
            k = run._kinematics
            q = state.joint_q.numpy().copy()
            poses, _ = reference(model, q, np.zeros(k.count))
            np.testing.assert_allclose(state.body_q.numpy()[:, :3], poses[:, :3], atol=5e-7)
            expected_rotation = [rotation_matrix(r / np.linalg.norm(r)) for r in poses[:, 3:].astype(float)]
            rn = k.rotations.numpy().copy()
            np.testing.assert_allclose(rn, expected_rotation, atol=7e-7)
            np.testing.assert_equal(
                run._criterion.rows.units, [Unit.TORQUE] + [Unit.FORCE] * nt + [Unit.TORQUE] * len(angles)
            )
            jt, jw = k.jt.numpy().copy(), k.jw.numpy().copy()
            eps = 1e-6
            for i, basis in enumerate(np.eye(k.count)):
                _, twist = reference(model, q, basis)
                np.testing.assert_allclose(np.hstack((jt[:, i], jw[:, i])), twist, atol=1.2e-6)

                cp, rp = native_pose_at(k, state, q + eps * basis)
                cm, rm = native_pose_at(k, state, q - eps * basis)
                np.testing.assert_allclose((cp - cm) / (2 * eps), jt[:, i], atol=2e-9)
                skew = (rp - rm) @ rn.transpose(0, 2, 1) / (2 * eps)
                np.testing.assert_allclose(skew[:, [2, 0, 1], [1, 2, 0]], jw[:, i], atol=2e-9)


def test_step_and_sweep(test, device):
    """Check finite link increments and enclose the unwrapped coordinate path."""
    model = chain(device, LINEAR[:2], ANGULAR)
    run = make_solver(model)
    state = run.create_state(dt=0.001)
    k, obj = run._kinematics, run._objective
    q0 = state.joint_q.numpy().copy()
    obj.begin(k.gather_q(state))
    rn, cn = obj.rn.numpy(), obj.tn.numpy()
    delta = np.array([0.37, -0.23, 0.51, 0.48, -0.67, 0.32])
    for step in (delta, delta * 1e-9):
        state.joint_q.assign(q0 + step)
        q = k.gather_q(state)
        k.evaluate(q)
        k.evaluate_step(q, wp.array(step, dtype=k.dtype, device=device), obj.rn, obj.axes_n)
        np.testing.assert_allclose(k.rotation_steps.numpy() @ rn, k.rotations.numpy() - rn, atol=4e-14)
        np.testing.assert_allclose(k.com_steps.numpy(), k.com.numpy() - cn, atol=4e-14)
    sweep = _ArticulationSweep(k, np.full(k.bodies, 0.35))
    # Use full revolutions. An endpoint-only quaternion bound would miss the intervening motion.
    delta[3:] = [2 * np.pi, -2 * np.pi, 0.3]
    state.joint_q.assign(q0 + delta)
    sweep.update(obj.qn, k.gather_q(state))
    bound = sweep.displacement.numpy() + sweep.numerical.numpy()
    local = np.array([0.18, -0.20, 0.14])
    for t in np.linspace(0.0, 1.0, 41):
        state.joint_q.assign(q0 + t * delta)
        k.evaluate_state(state)
        points = k.poses.numpy()[:, :3] + k.rotations.numpy() @ local
        if t == 0:
            start = points.copy()
        test.assertTrue(np.all(np.linalg.norm(points - start, axis=1) <= bound))


def test_virtual_work_and_load(test, device):
    """Compare an offset descendant wrench with its equivalent generalized load."""
    model = chain(device, LINEAR[:2], ANGULAR)
    n = model.joint_dof_count
    q = model.joint_q.numpy()
    poses, _ = reference(model, q, np.zeros(n))
    J = np.stack([reference(model, q, unit)[1] for unit in np.eye(n)], axis=-1).astype(float)
    mass = np.zeros((n, n))
    for j, (m, inertia) in enumerate(zip(model.body_mass.numpy(), model.body_inertia.numpy(), strict=True)):
        R = rotation_matrix(poses[j, 3:].astype(float))
        lin, ang = J[j, :3], J[j, 3:]
        mass += m * lin.T @ lin + ang.T @ R @ inertia @ R.T @ ang
    wrench = np.array([0.34, -0.48, 0.25, 0.19, 0.28, -0.17])
    tau = J[-1].T @ wrench
    run = make_solver(model)
    h = 0.001
    for body_load in (True, False):
        state, control = run.create_state(dt=h), model.control()
        if body_load:
            forces = state.body_f.numpy().copy()
            forces[-1] = wrench
            state.body_f.assign(forces)
        else:
            control.joint_f.assign(tau)
        run.step(state, state, control, dt=h)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        np.testing.assert_allclose(state.joint_qd.numpy() / h, np.linalg.solve(mass, tau), atol=8e-6, rtol=3e-5)


def test_rank_and_chart(test, device):
    """Reject dependent axis groups and trials that cross the Euler singularity."""
    for axes in ((("x", "x"), ()), ((), ("y", "y")), ((), ("x", "z", "x"))):
        with test.assertRaisesRegex(ValueError, "wrist.*independent axes"):
            make_solver(chain(device, *axes))
    model = chain(device, LINEAR[:2], ANGULAR)
    q = model.joint_q.numpy().copy()
    q[-2] = np.pi / 2
    model.joint_q.assign(q)
    with test.assertRaisesRegex(ValueError, "D6 angular axes are singular"):
        make_solver(model)
    q[-2] = np.pi / 2 - 0.07
    model.joint_q.assign(q)
    run = make_solver(model)
    state = run.create_state(dt=0.001)
    k, obj = run._kinematics, run._objective
    run.step(state, state, model.control(), dt=0.001)
    test.assertTrue(run.last_stats.converged)
    obj.begin(k.gather_q(state))
    for angle, allowed in ((np.pi / 2 - 0.01, True), (np.pi / 2, False), (np.pi / 2 + 0.01, False)):
        moved = q.copy()
        moved[-2] = angle
        state.joint_q.assign(moved)
        k.evaluate_state(state)
        test.assertEqual(run._domain(state), allowed)


def test_gimbal_lock_is_not_crossed(test, device):
    """A torque driving the middle Euler angle into pi/2 never publishes a step across the singular chart.

    The chart cannot represent the crossing, so the step that would cross is rejected and rolled back, reported
    with a status and reason that say no trial passed; the published state keeps the middle angle below pi/2.
    """
    model = chain(device, LINEAR[:2], ANGULAR)
    q = model.joint_q.numpy().copy()
    q[-2] = np.pi / 2 - 0.02
    model.joint_q.assign(q)
    run = make_solver(model)
    h = 0.001
    state, control = run.create_state(dt=h), model.control()
    load = np.zeros(model.joint_dof_count, dtype=np.float32)
    load[-2] = 50.0
    control.joint_f.assign(load)
    rejected = None
    for _ in range(200):
        before = state.joint_q.numpy().copy()
        run.step(state, state, control, dt=h)
        test.assertLess(float(state.joint_q.numpy()[-2]), np.pi / 2)
        if not run.last_stats.converged:
            rejected = run.last_stats
            np.testing.assert_array_equal(state.joint_q.numpy(), before)
            break
    test.assertIsNotNone(rejected, "the middle angle never reached the singular chart")
    test.assertNotEqual(rejected.status, run.Status.NONFINITE)
    test.assertIn(rejected.status, (run.Status.REGULARIZATION_EXHAUSTED, run.Status.NONLINEAR_MAX_ITERATIONS))


def test_floating_drives_and_replay(test, device):
    """Verify per-axis targets, relative angular history and checkpoint replay below a FREE root."""
    model = chain(device, LINEAR[:2], OBLIQUE, floating=True, gains=True)
    h = 0.001
    rates = model.joint_qd.numpy().copy()
    rates[-4:] = [0.28, -0.16, 0.31, 0.24]
    model.joint_qd.assign(rates)
    run = make_solver(model, joint_terms=SolverMonolithic.JointTerms(implicit_pd=True))
    state, control = run.create_state(dt=h), model.control()
    # This FREE root puts position, velocity, and target offsets on different layouts.
    target = control.joint_target_q.numpy().copy()
    ds = model.joint_target_q_start.numpy()[1]
    target[ds : ds + 4] = [-0.19, 0.14, 0.27, -0.58]
    control.joint_target_q.assign(target)
    q = state.joint_q.numpy()
    _, twist = reference(model, q, rates)
    np.testing.assert_allclose(state.body_qd.numpy(), twist, atol=6e-7)
    anchor_R = rotation_matrix(model.joint_X_p.numpy()[1, 3:].astype(float))
    history = state._monolithic_coupled
    np.testing.assert_allclose(history.joint_omega.numpy()[1], anchor_R.T @ twist[1, 3:], atol=6e-7)
    for _ in range(3):
        run.step(state, state, control, dt=h)
        test.assertTrue(run.last_stats.converged)
    published = run.last_stats.joint_pd_force
    np.testing.assert_allclose(published[-4:], 2 * (target[ds : ds + 4] - state.joint_q.numpy()[-4:]), atol=2e-7)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "mixed.npz"
        run.save_checkpoint(state, checkpoint)

        def advance():
            run.step(state, state, control, dt=0.7 * h)
            test.assertTrue(run.last_stats.converged)
            return np.r_[state.joint_q.numpy(), state.joint_qd.numpy(), state.body_qd.numpy().ravel()]

        expected = advance()
        run.load_checkpoint(state, checkpoint)
        np.testing.assert_allclose(advance(), expected, atol=1e-12, rtol=1e-10)


def test_multitree_layout(test, device):
    """Check per-tree DOF and position offsets in a model with FREE, BALL and D6 joints."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    loose, ball_body, first, second = [b.add_link(mass=1, inertia=wp.diag(wp.vec3(0.3, 0.4, 0.5))) for _ in range(4)]
    b.add_articulation([b.add_joint_free(loose)])

    def axis(name):
        return b.JointDofConfig(axis=name, limit_ke=0, limit_kd=0)

    shoulder = b.add_joint_ball(-1, ball_body)
    wrist = b.add_joint_d6(ball_body, first, linear_axes=[axis("z")], angular_axes=[axis("x"), axis("y")])
    b.add_articulation([shoulder, wrist])
    root = b.add_joint_d6(-1, second, linear_axes=[axis("x"), axis("z")], angular_axes=[axis("y")])
    b.add_articulation([root])
    for j, q in ((wrist, (0.25, -0.47, 0.28)), (root, (-0.21, 0.35, 0.59))):
        s = b.joint_q_start[j]
        b.joint_q[s : s + 3] = q
    model = b.finalize(device=device)
    run = make_solver(model)
    state, control = run.create_state(dt=0.001), model.control()
    forces = control.joint_f.numpy().copy()
    forces[-6:] = [0.31, -0.19, 0.27, -0.14, 0.33, -0.29]
    control.joint_f.assign(forces)
    run.step(state, state, control, dt=0.001)
    test.assertTrue(run.last_stats.converged)
    pose, velocity = reference(model, state.joint_q.numpy(), state.joint_qd.numpy())
    np.testing.assert_allclose(state.body_q.numpy()[:, :3], pose[:, :3], atol=5e-7)
    np.testing.assert_allclose(state.body_qd.numpy(), velocity, atol=5e-7)
    np.testing.assert_array_equal(state.joint_qd.numpy()[:6], 0)


def test_contact_work(test, device):
    """Project a descendant contact wrench onto the mixed axes at the published pose."""
    model = chain(device, LINEAR[:2], ANGULAR, contact=True)
    run = make_solver(model, friction_coefficient=0.0, contact_stiffness=1e6)
    h = 0.001
    state = run.create_state(dt=h)
    run.step(state, state, model.control(), dt=h)
    test.assertTrue(run.last_stats.converged)
    reaction = run.get_contact_forces(state)
    test.assertTrue(reaction.force_valid)
    test.assertGreater(reaction.body_wrench[-1, 2], 1e-4)
    q = state.joint_q.numpy()
    projected = [np.sum(reference(model, q, unit)[1] * reaction.body_wrench) for unit in np.eye(model.joint_dof_count)]
    np.testing.assert_allclose(reaction.joint_force, projected, atol=1e-6, rtol=2e-5)


class TestMultiAxisD6(unittest.TestCase):
    pass


for fn in (
    test_fk_and_columns,
    test_step_and_sweep,
    test_virtual_work_and_load,
    test_rank_and_chart,
    test_floating_drives_and_replay,
    test_contact_work,
    test_multitree_layout,
    test_gimbal_lock_is_not_crossed,
):
    add_function_test(TestMultiAxisD6, fn.__name__, fn, devices=get_test_devices())
