# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Single-axis D6 motion, loads and contact in fixed- and floating-base trees."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact_sweep import _ArticulationSweep
from newton._src.solvers.monolithic.convergence import Unit
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_contact_static import static_scene, static_solver, static_terms
from newton.tests.test_monolithic_joint_floating_base import rotation_matrix
from newton.tests.unittest_utils import USD_AVAILABLE, add_function_test, get_test_devices


def paired_chains(device):
    """Two coincident, contact-free trees with identical hinge/slider motion and offset COMs."""
    b = newton.ModelBuilder(gravity=(0, 0, -1))
    for d6 in (True, False):
        joints = []
        parent = -1
        for angular in (True, False):
            body = b.add_link(mass=1, inertia=wp.diag(wp.vec3(0.08)), com=(0.03, -0.04, 0.02))
            frames = {
                "parent_xform": wp.transform((0.1, 0.04, 0.13), wp.quat_rpy(0.4, -0.2, 0.3)),
                "child_xform": wp.transform((-0.08, -0.02, 0.04), wp.quat_rpy(-0.3, 0.5, 0.1)),
            }
            axis = b.JointDofConfig(
                axis=(1, 2, -1) if angular else (-2, 1, 1),
                target_ke=4,
                target_kd=0.8,
                limit_lower=-0.2,
                limit_upper=0.2,
                limit_ke=50,
                limit_kd=1,
                actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
            )
            if d6:
                axes = {"angular_axes": [axis]} if angular else {"linear_axes": [axis]}
                joint = b.add_joint_d6(parent, body, **axes, **frames)
            else:
                add = b.add_joint_revolute if angular else b.add_joint_prismatic
                joint = add(parent, body, axis=axis, **frames)
            joints.append(joint)
            parent = body
        b.add_articulation(joints)
    b.joint_q[:] = [0.14, -0.06] * 2
    b.joint_qd[:] = [0.21, 0.07] * 2
    return b.finalize(device=device)


def make_solver(model, precision="fp64"):
    return SolverMonolithic(
        model,
        precision=precision,
        friction_velocity_scale=0.01,
        joint_terms=SolverMonolithic.JointTerms(implicit_pd=True, limits=True, limit_width=(0.01,) * 4),
        pcg_mode="production",
        use_cuda_graph=model.device.is_cuda,
    )


def test_kinematics(test, device):
    model = paired_chains(device)
    run = make_solver(model)
    state = run.create_state(dt=0.001)
    k = run._kinematics
    k.evaluate_state(state)
    q = state.joint_q.numpy()
    reference = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, reference)
    np.testing.assert_allclose(state.body_q.numpy(), reference.body_q.numpy(), atol=3e-7)
    np.testing.assert_allclose(state.body_qd.numpy(), reference.body_qd.numpy(), atol=3e-7)
    np.testing.assert_array_equal(model.joint_type.numpy()[:2], [newton.JointType.D6] * 2)
    np.testing.assert_array_equal(run._criterion.rows.units, [Unit.TORQUE, Unit.FORCE] * 2)

    # Differentiate Newton's world COM and orientation, independently of Monolithic's scalar dispatch.
    com = model.body_com.numpy()[:2]
    jt = k.jt.numpy().reshape(4, 2, 3)[:2]
    jw = k.jw.numpy().reshape(4, 2, 3)[:2]
    eps = 0.001
    for dof in range(2):
        samples = []
        for sign in (-1, 1):
            displaced = q.copy()
            displaced[dof] += sign * eps
            reference.joint_q.assign(displaced)
            newton.eval_fk(model, reference.joint_q, model.joint_qd, reference)
            poses = reference.body_q.numpy()[:2]
            rot = np.stack([rotation_matrix(quat.astype(float)) for quat in poses[:, 3:]])
            samples.append((poses[:, :3] + np.einsum("bij,bj->bi", rot, com), rot))
        (xm, rm), (xp, rp) = samples
        dr = rp @ rm.transpose(0, 2, 1)
        skew = (dr - dr.transpose(0, 2, 1)) / (4 * eps)
        np.testing.assert_allclose(jt[:, dof], (xp - xm) / (2 * eps), atol=6e-5)
        np.testing.assert_allclose(jw[:, dof], skew[:, [2, 0, 1], [1, 2, 0]], atol=1.5e-4)


def test_sweep_and_identity(test, device):
    """The trial sweep follows the angular path even when its two endpoint rotations coincide."""
    model = paired_chains(device)
    k = make_solver(model)._kinematics
    start = model.joint_q.numpy().astype(np.float64)
    end = start + [2 * np.pi, 0.12] * 2
    sweep = _ArticulationSweep(k, np.full(4, 0.2))
    sweep.update(wp.array(start, dtype=k.dtype, device=device), wp.array(end, dtype=k.dtype, device=device))
    test.assertEqual(sweep.status.numpy()[0], 0)
    bounds = sweep.displacement.numpy()
    np.testing.assert_array_equal(bounds[:2], bounds[2:])
    test.assertGreater(bounds[0], 0.39)

    # Raw type and dimensions remain part of the state/checkpoint configuration.
    types = model.joint_type.numpy()
    types[:2] = types[2:]
    model.joint_type.assign(types)
    with test.assertRaisesRegex(ValueError, "configuration changed: joint_type"):
        k.validate_identity()
    test.assertNotEqual(k.digest, make_solver(model)._kinematics.digest)


def check_loaded_trajectory(test, device, precision, steps):
    """Compare all published coordinates, poses and velocities under gravity, a drive and a tip load."""
    model = paired_chains(device)
    run = make_solver(model, precision)
    state, control = run.create_state(dt=0.001), model.control()
    start = state.joint_q.numpy().copy()
    control.joint_target_q.assign([0.35, 0.28] * 2)
    state.body_f.assign([[0] * 6, [0.4, -0.2, 0.1, 0.03, 0.02, 0.04]] * 2)
    for step in range(steps):
        run.step(state, state, control, dt=0.001)
        test.assertTrue(run.last_stats.converged, (step, run.last_stats.failure_reason))
        for array in (state.joint_q, state.joint_qd, state.body_q, state.body_qd):
            left, right = np.split(array.numpy(), 2)
            np.testing.assert_allclose(left, right, atol=2e-6, rtol=2e-6, err_msg=f"step {step + 1}")
    test.assertTrue(np.all(abs(state.joint_q.numpy()[:2] - start[:2]) > 1e-5))


def test_loaded_trajectory(test, device):
    for precision in ("fp32", "fp64"):
        with test.subTest(precision=precision):
            check_loaded_trajectory(test, device, precision, 8)


@unittest.skipUnless(USD_AVAILABLE, "USD not available")
def test_usd_pendulum(test, device):
    b = newton.ModelBuilder(gravity=(0, 0, -9.81))
    b.add_usd(
        str(Path(__file__).parent / "assets" / "pendulum_revolute_vs_d6.usda"), only_load_enabled_rigid_bodies=False
    )
    test.assertCountEqual(b.joint_type, [newton.JointType.FIXED, newton.JointType.REVOLUTE, newton.JointType.D6])
    # The USD drive has no authored force limit. Give both drives the same finite torque rating.
    b.joint_effort_limit[:] = [5.0, 5.0]
    b.joint_q[:] = [0.2, 0.2]
    model = b.finalize(device=device)
    run = SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        joint_terms=SolverMonolithic.JointTerms(implicit_pd=True, limits=True, limit_width=(0.01, 0.01)),
    )
    state, ctrl = run.create_state(dt=0.001), model.control()
    for _ in range(10):
        run.step(state, state, ctrl, dt=0.001)
        test.assertTrue(run.last_stats.converged)
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        np.testing.assert_allclose([q[0], v[0]], [q[1], v[1]], atol=1e-8)
    test.assertGreater(abs(q[0] - 0.2), 1e-4)


def test_contact_reaction(test, device):
    """An offset box on a hinge/slide chain transfers a force and a moment from the plane."""
    reference, source, target = static_scene(device)
    model, _, _ = static_scene(device, d6=True)
    run = static_solver(model, pcg_mode="production", use_cuda_graph=device.is_cuda)
    state = run.create_state(dt=0.001)
    qn = state.joint_q.numpy().copy()
    run.step(state, state, model.control(), dt=0.001)
    test.assertTrue(run.last_stats.converged)
    _, residual, _, wrench = static_terms(reference, source, target, state.joint_q.numpy(), qn)
    contact = run.get_contact_forces(state)
    test.assertTrue(contact.force_valid)
    test.assertTrue(np.all(abs(residual) > 1e-5))
    np.testing.assert_allclose(contact.joint_force, -residual, rtol=2e-8, atol=1e-8)
    np.testing.assert_allclose(contact.body_wrench[-1], wrench, rtol=2e-8, atol=1e-8)


def test_floating_mimic(test, device):
    """A floating root shifts the coordinate indices of a prismatic leader and its D6 follower."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    root, left, right = [b.add_link(mass=1, inertia=wp.diag(wp.vec3(1))) for _ in range(3)]
    axis = b.JointDofConfig(axis="x", limit_ke=0, limit_kd=0)
    free = b.add_joint_free(root)
    leader = b.add_joint_prismatic(root, left, axis=axis)
    follower = b.add_joint_d6(root, right, linear_axes=[axis])
    b.add_articulation([free, leader, follower])
    b.add_constraint_mimic(follower, leader)
    model = b.finalize(device=device)
    run = SolverMonolithic(model, friction_velocity_scale=0.01)
    state, ctrl = run.create_state(dt=0.01), model.control()
    ctrl.joint_f.assign([0] * 7 + [1])
    run.step(state, state, ctrl, dt=0.01)
    test.assertTrue(run.last_stats.converged)
    q = state.joint_q.numpy()
    test.assertGreater(q[7], 0)
    test.assertEqual(q[7], q[8])
    np.testing.assert_allclose(run.get_mimic_forces(state)["force"], [-0.5], atol=1e-6)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "floating.npz"
        run.save_checkpoint(state, path)
        run.step(state, state, ctrl, dt=0.01)
        test.assertTrue(run.last_stats.converged)
        expected = state.joint_q.numpy().copy()
        run.load_checkpoint(state, path)
        run.step(state, state, ctrl, dt=0.01)
        test.assertTrue(run.last_stats.converged)
        np.testing.assert_allclose(state.joint_q.numpy(), expected, rtol=1e-9, atol=1e-12)


def test_axis_counts(test, device):
    for linear, angular in ((4, 0), (0, 4), (1, 4)):
        with test.subTest(linear=linear, angular=angular):
            b = newton.ModelBuilder()
            body = b.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
            axes = [b.JointDofConfig(axis=axis) for axis in ("x", "y", "z", "x")]
            joint = b.add_joint_d6(-1, body, linear_axes=axes[:linear], angular_axes=axes[:angular], label="probe")
            b.add_articulation([joint])
            with test.assertRaisesRegex(ValueError, f"Joint 'probe'.*D6 with {linear} linear and {angular} angular"):
                SolverMonolithic(b.finalize(device=device), friction_velocity_scale=0.01)
    model = paired_chains(device)
    axes = model.joint_axis.numpy()
    axes[0] = (2, 0, 0)
    model.joint_axis.assign(axes)
    with test.assertRaisesRegex(ValueError, "unit directions"):
        make_solver(model)


class TestSingleAxisD6(unittest.TestCase):
    pass


for fn in (
    test_axis_counts,
    test_kinematics,
    test_loaded_trajectory,
    test_usd_pendulum,
    test_contact_reaction,
    test_floating_mimic,
    test_sweep_and_identity,
):
    add_function_test(TestSingleAxisD6, fn.__name__, fn, devices=get_test_devices())
