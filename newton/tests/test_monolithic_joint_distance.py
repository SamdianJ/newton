# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Hard distance constraints against independent rail momentum and impact references."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.solver_monolithic import _StepFailure
from newton.tests.test_monolithic_joint_floating_base import make_solver, rotation_matrix
from newton.tests.test_monolithic_joint_scalar_constraints import slider_builder
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices


def rails(device, separation, lower, upper, speed=0.0, enabled=True, extra_limits=()):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    for position in (0.0, separation):
        pose = wp.transform((position, 0.0, 0.0), wp.quat_identity())
        body = builder.add_link(xform=pose, mass=1.0, inertia=wp.diag(wp.vec3(0.2)))
        joint = builder.add_joint_prismatic(
            -1, body, parent_xform=pose, axis="x", armature=0.0, limit_ke=0.0, limit_kd=0.0
        )
        builder.add_articulation([joint])
    builder.joint_qd[1] = speed
    builder.add_joint_distance(0, 1, min_distance=lower, max_distance=upper, label="tether", enabled=enabled)
    for index, (lo, hi) in enumerate(extra_limits):
        builder.add_joint_distance(0, 1, min_distance=lo, max_distance=hi, label=f"redundant_{index}")
    return builder.finalize(device=device)


def control_b(model, force):
    control = model.control()
    forces = np.zeros(model.joint_dof_count)
    forces[1] = force
    control.joint_f.assign(forces)
    return control


def advance(test, solver, state, control, h=0.01):
    velocity = state.joint_qd.numpy()[:2].copy()
    solver.step(state, state, control, dt=h)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    reaction = solver.get_constraint_forces(state)
    test.assertTrue(reaction["valid"])
    new_velocity = state.joint_qd.numpy()[:2]
    fx = reaction["force"].sum(axis=0)[0]
    np.testing.assert_allclose(
        (new_velocity - velocity) / h, [-fx, fx + control.joint_f.numpy()[1]], atol=3e-4, rtol=8e-5
    )
    np.testing.assert_allclose(reaction["force"][:, 1:], 0, atol=2e-7)
    return fx


def test_interval(test, device):
    cases = [
        (0.75, 0.5, 1.0, 1.0, 0.0),
        (1.0, 0.5, 1.0, 1.0, -0.5),
        (0.5, 0.5, 1.0, -1.0, 0.5),
        (1.0, -1.0, 1.0, -1.0, 0.0),
        (0.5, 0.5, -1.0, 1.0, 0.0),
        (1.0, 1.0, 1.0, -1.0, 0.5),
        (1.0, 1.0, 1.0, 1.0, -0.5),
        (0.0, -1.0, 0.0, 1.0, -0.5),
        (0.75, -1.0, -1.0, 1.0, 0.0),
    ]
    for precision in ("fp64", "fp32"):
        for length, lo, hi, force, expected in cases:
            with test.subTest(precision=precision, bounds=(lo, hi), length=length, force=force):
                model = rails(device, length, lo, hi)
                solver = make_solver(model, precision)
                state = solver.create_state(dt=0.01)
                fx = advance(test, solver, state, control_b(model, force))
                np.testing.assert_allclose(fx, expected, atol=3e-4)
                measurement = solver.get_distance_limits(state)
                test.assertTrue(measurement["valid"])
                np.testing.assert_allclose(measurement["bounds"], [[lo, hi]])
                separation = np.diff(state.body_q.numpy()[:, 0])[0]
                np.testing.assert_allclose(measurement["length"], abs(separation), atol=2e-7)
                if length > 0:
                    np.testing.assert_allclose(measurement["tension"], -expected, atol=3e-4)
                    np.testing.assert_allclose(
                        measurement["radial_speed"], np.diff(state.joint_qd.numpy()[:2]), atol=2e-7
                    )
                p = state.body_q.numpy()
                q = state.joint_q.numpy()
                np.testing.assert_allclose(q[2:5], p[1, :3] - p[0, :3], atol=2e-7)
                np.testing.assert_allclose(
                    state.joint_qd.numpy()[2], state.joint_qd.numpy()[1] - state.joint_qd.numpy()[0], atol=2e-7
                )


def test_impact_and_release(test, device):
    for start, lo, hi, speed, stop in (
        (0.98, -1.0, 1.0, 4.0, 1.0),
        (0.56, 0.5, -1.0, -14.0, 0.5),
        (0.60, 0.5, -1.0, -130.0, 0.5),
    ):
        with test.subTest(speed=speed):
            model = rails(device, start, lo, hi, speed)
            solver = make_solver(model)
            state = solver.create_state(dt=0.01)
            fx = advance(test, solver, state, control_b(model, 0))
            np.testing.assert_allclose(fx, -0.5 * speed / 0.01, rtol=3e-5)
            np.testing.assert_allclose(state.joint_qd.numpy()[:2], speed / 2, atol=2e-6)
            np.testing.assert_allclose(np.diff(state.body_q.numpy()[:, 0]), stop, atol=3e-7)
            fx = advance(test, solver, state, control_b(model, -np.sign(speed)), h=0.006)
            np.testing.assert_allclose(fx, 0, atol=3e-4)


def test_distance_restart(test, device):
    model = rails(device, 1.0, 0.5, 1.0)
    solver = make_solver(model)
    state = solver.create_state(dt=0.01)
    advance(test, solver, state, control_b(model, 1.0))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "distance.npz"
        solver.save_checkpoint(state, path)
        reference = solver.get_constraint_forces(state)
        old_normal = state._monolithic_coupled.distance_normal.numpy().copy()
        advance(test, solver, state, control_b(model, -1.0), h=0.006)
        target = state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()
        solver.load_checkpoint(state, path)
        np.testing.assert_array_equal(solver.get_constraint_forces(state)["force"], reference["force"])
        np.testing.assert_array_equal(state._monolithic_coupled.distance_normal.numpy(), old_normal)
        advance(test, solver, state, control_b(model, -1.0), h=0.006)
        for array, saved in zip((state.joint_q, state.joint_qd), target, strict=True):
            np.testing.assert_array_equal(array.numpy(), saved)
    before = snapshot(state)
    with patch.object(
        solver, "_validate_final", side_effect=_StepFailure(solver.Status.NONFINITE, "invalid final candidate")
    ):
        solver.step(state, state, control_b(model, 1.0), dt=0.004)
    test.assertTrue(solver.last_stats.rolled_back)
    assert_snapshot(test, state, before)


def test_distance_input(test, device):
    solver = make_solver(rails(device, 0.0, 0.5, 1.0))
    with test.assertRaisesRegex(ValueError, "coincident endpoints.*tether"):
        solver.create_state(dt=0.01)
    with test.assertRaisesRegex(ValueError, "DISTANCE bounds.*tether"):
        make_solver(rails(device, 1.0, 2.0, 1.0))
    model = rails(device, 1.0, 2.0, 1.0, enabled=False)
    solver = make_solver(model)
    state = solver.create_state(dt=0.01)
    np.testing.assert_allclose(advance(test, solver, state, control_b(model, 1.0)), 0.0)


def test_distance_with_scalar_and_free_loop(test, device):
    """An unrestricted D6 omits both groups before a tether and a cross-tree gear."""
    for sign in (1.0, -1.0):
        builder = slider_builder([0, -2, 0, 0, 0])
        axes = [builder.JointDofConfig(axis=a, armature=0, damping=0, limit_ke=0, limit_kd=0) for a in np.eye(3)]
        builder.add_joint_d6(-1, 1, linear_axes=axes, angular_axes=axes, label="bearing")
        builder.add_joint_distance(
            -1,
            1,
            parent_xform=wp.transform((-1.0, 0.0, 0.0), wp.quat_identity()),
            min_distance=-1.0,
            max_distance=1.0,
            label="tether",
        )
        model = builder.finalize(device=device)
        solver = make_solver(model)
        state = solver.create_state(dt=0.01)
        applied = np.zeros(model.joint_dof_count)
        applied[:2] = sign * np.array([-2.0, 4.0])
        control = model.control()
        control.joint_f.assign(applied)
        solver.step(state, state, control, dt=0.01)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        leader = 0.0 if sign > 0 else 10.0 / 14
        follower = -2 * leader
        gear = 1.0 if sign > 0 else 3 * follower - applied[1]
        tension = 5.0 if sign > 0 else 0.0
        np.testing.assert_allclose(state.joint_qd.numpy()[:2], 0.01 * np.array([leader, follower]), atol=1e-7)
        np.testing.assert_allclose(solver.get_mimic_forces(state)["force"], [gear], atol=3e-5)
        np.testing.assert_allclose(
            solver.get_constraint_forces(state)["force"], [[0.0, 0.0, 0.0], [-tension, 0.0, 0.0]], atol=3e-5
        )
        np.testing.assert_allclose(solver.get_distance_limits(state)["tension"], [tension], atol=3e-5)


def test_grazing_chord(test, device):
    """A same-hemisphere crossing hits the sphere; the exact tangent passes without an impulse."""
    radius, h = 0.5, 0.01
    for height in (0.45, 0.5):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        start = np.array([-0.4, height, 0.0])
        initial_velocity = np.array([80.0, 0.0, 0.0])
        pose = wp.transform(wp.vec3(start), wp.quat_identity())
        body = builder.add_link(xform=pose, mass=1.0, inertia=wp.diag(wp.vec3(0.2)))
        axes = [builder.JointDofConfig(axis=ax, armature=0, damping=0, limit_ke=0, limit_kd=0) for ax in np.eye(3)[:2]]
        rail = builder.add_joint_d6(-1, body, parent_xform=pose, linear_axes=axes)
        builder.add_articulation([rail])
        builder.joint_qd[:2] = initial_velocity[:2]
        builder.add_joint_distance(-1, body, min_distance=radius, max_distance=-1.0, label="keep_out")
        model = builder.finalize(device=device)
        solver = make_solver(model)
        state = solver.create_state(dt=h)
        solver.step(state, state, model.control(), dt=h)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        impact = np.array([-np.sqrt(radius**2 - height**2), height, 0.0])
        normal = impact / radius
        predicted = start + h * initial_velocity
        end = predicted + normal * max(radius - normal @ predicted, 0.0)
        velocity = initial_velocity - normal * min(initial_velocity @ normal, 0.0)
        np.testing.assert_allclose(state.body_q.numpy()[0, :3], end, atol=4e-7)
        np.testing.assert_allclose(state.body_qd.numpy()[0, :3], velocity, atol=5e-5)
        np.testing.assert_allclose(
            solver.get_constraint_forces(state)["force"][0], (velocity - initial_velocity) / h, rtol=2e-5, atol=3e-4
        )
        actual = state.body_q.numpy()[0, :3]
        chord = actual - start
        t = np.clip(-start @ chord / (chord @ chord), 0.0, 1.0)
        test.assertGreaterEqual(np.linalg.norm(start + t * chord), radius - 2e-7)


def test_overlapping_bounds(test, device):
    """The tighter bound arrests the impact. Identical taut tethers share the measured impulse."""
    for extra, fractions in ((1.02, [1.0, 0.0]), (1.0, [0.5, 0.5])):
        model = rails(device, 0.99, -0.1, 1.0, speed=4.0, extra_limits=[(-1.0, extra)])
        solver = make_solver(model)
        state = solver.create_state(dt=0.01)
        advance(test, solver, state, control_b(model, 0.0))
        tension = -solver.get_constraint_forces(state)["force"][:, 0]
        np.testing.assert_allclose(tension, 200.0 * np.asarray(fractions), atol=3e-4, rtol=2e-5)
        np.testing.assert_allclose(np.diff(state.body_q.numpy()[:, 0]), 1.0, atol=3e-7)


def test_spatial_tension(test, device):
    """Check a free rigid endpoint's off-center pure torque against a scalar radial Schur complement."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    pose = wp.transform((0.2, 0.3, -0.1), wp.quat_rpy(0.18, -0.23, 0.34))
    mass, inertia, com = 1.7, np.diag([0.17, 0.23, 0.27]), np.array([-0.04, 0.02, 0.11])
    body = builder.add_body(xform=pose, mass=mass, com=com, inertia=wp.mat33(inertia))
    local = np.array([0.31, 0.22, -0.14])
    point = np.asarray(wp.transform_point(pose, wp.vec3(local)), dtype=float)
    radius = 0.75
    n = np.array([2.0, -1.0, 2.0]) / 3.0
    anchor_world = point - radius * n
    builder.add_joint_distance(
        -1,
        body,
        parent_xform=wp.transform(wp.vec3(anchor_world), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(local), wp.quat_identity()),
        min_distance=radius,
        max_distance=radius,
        label="world_tether",
    )
    model = builder.finalize(device=device)
    solver = make_solver(model)
    h = 0.001
    state = solver.create_state(dt=h)
    R = rotation_matrix(np.asarray(pose.q, dtype=float))
    arm = R @ (local - com)
    g = np.r_[n, np.cross(arm, n)]
    inverse = np.zeros((6, 6))
    inverse[:3, :3] = np.eye(3) / mass
    inverse[3:, 3:] = np.linalg.inv(R @ inertia @ R.T)
    wrench = np.array([0.0, 0.0, 0.0, 0.91, -0.37, 1.6])
    scalar = -(g @ inverse @ wrench) / (g @ inverse @ g)
    test.assertGreater(abs(scalar), 0.01)
    state.body_f.assign([wrench])
    solver.step(state, state, model.control(), dt=h)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    published = solver.get_constraint_forces(state)
    np.testing.assert_allclose(published["force"][0], scalar * n, rtol=0.003, atol=2e-4)
    np.testing.assert_allclose(published["torque"][0], 0.0, atol=2e-8)
    np.testing.assert_allclose(state.body_qd.numpy()[0] / h, inverse @ (wrench + g * scalar), rtol=0.003, atol=3e-4)
    np.testing.assert_allclose(
        state.joint_q.numpy()[-7:-4],
        state.body_q.numpy()[0, :3] + rotation_matrix(state.body_q.numpy()[0, 3:]) @ local - anchor_world,
        atol=3e-7,
    )


def test_graph_distance(test, device):
    if not device.is_cuda:
        test.skipTest("CUDA graph capture requires a CUDA device")
    model = rails(device, 1.0, 0.5, 1.0)
    solver = make_solver(model, "fp32", pcg_mode="production", use_cuda_graph=True, linear_max_iterations=8)
    state = solver.create_state(dt=0.01)
    for force in (1.0, 1.0, -1.0, -1.0):
        advance(test, solver, state, control_b(model, force))
    counts = solver._graphs.summary()["segments"]
    test.assertGreater(sum(s["captures"] for s in counts.values()), 0)
    test.assertGreater(sum(s["replays"] - s["captures"] for s in counts.values()), 0)


class TestDistanceJoint(unittest.TestCase):
    pass


for fn in (
    test_interval,
    test_impact_and_release,
    test_distance_restart,
    test_distance_input,
    test_spatial_tension,
    test_overlapping_bounds,
    test_distance_with_scalar_and_free_loop,
    test_grazing_chord,
    test_graph_distance,
):
    add_function_test(TestDistanceJoint, fn.__name__, fn, devices=get_test_devices())
