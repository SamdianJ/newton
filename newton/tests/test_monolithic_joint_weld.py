# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify geometric welds and their signed world wrenches at the second anchor."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.test_monolithic_joint_ball import left_rotate
from newton.tests.test_monolithic_joint_connect import endpoint_kinematics, slider_control
from newton.tests.test_monolithic_joint_floating_base import _quat, make_solver, rotation_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices


def numbers(values):
    return " ".join(f"{float(v):.12g}" for v in values)


def mjcf_quat(q):
    return numbers([q[3], *q[:3]])


def pair_model(device, route, *, target="default", torquescale=1.0, scale=1.0):
    """Author two free bodies with distinct poses and matching offset, tilted anchor frames."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    poses = [
        wp.transform((0.25, -0.5, 0.125), wp.quat(0.5, 0.5, 0.5, 0.5)),
        wp.transform((1.0, 0.25, -0.375), wp.quat(0.5, -0.5, 0.5, 0.5)),
    ]
    b = wp.transform((0.25, -0.125, 0.375), wp.quat(0.5, 0.5, -0.5, 0.5))
    a = wp.transform_inverse(poses[0]) * poses[1] * b
    frames = [a, b]
    relative_q = wp.quat_inverse(poses[0].q) * poses[1].q
    if target in ("bad site1 position", "bad site2 orientation"):
        if target == "bad site1 position":
            frames[0] = wp.transform(a.p + wp.vec3(0.2, -0.1, 0.3), a.q)
        else:
            frames[1] = wp.transform(b.p, b.q * wp.quat_rpy(0.32, -0.17, 0.14))
    inertials = [
        (1.25, (0.125, -0.0625, 0.03125), (0.25, 0.3, 0.35)),
        (0.75, (-0.09375, 0.0625, 0.125), (0.14, 0.19, 0.21)),
    ]
    bodies = []
    for i, (pose, frame, (mass, com, inertia)) in enumerate(zip(poses, frames, inertials, strict=True)):
        bodies.append(
            f'<body name="b{i}" pos="{numbers(pose.p)}" quat="{mjcf_quat(pose.q)}"><freejoint/>'
            f'<inertial pos="{numbers(com)}" mass="{mass}" diaginertia="{numbers(inertia)}"/>'
            f'<site name="s{i}" pos="{numbers(frame.p)}" quat="{mjcf_quat(frame.q)}"/></body>'
        )
    settings = f'body1="b0" body2="b1" anchor="{numbers(b.p)}"'
    if target in ("explicit", "bad explicit position", "bad explicit orientation"):
        translation = a.p + wp.vec3(0.1, 0.0, 0.0) if target == "bad explicit position" else a.p
        q = relative_q * wp.quat_rpy(0.32, -0.17, 0.14) if target == "bad explicit orientation" else relative_q
        settings += f' relpose="{numbers(translation)} {mjcf_quat(q)}"'
    elif target == "zero quaternion":
        settings += ' relpose="17 -5 23 0 0 0 0"'
    elif target in ("sites", "bad site1 position", "bad site2 orientation"):
        settings = 'site1="s0" site2="s1"'
    xml = (
        '<mujoco><option gravity="0 0 0"/><worldbody>' + "".join(bodies) + "</worldbody>"
        f'<equality><weld name="seam" {settings} torquescale="{torquescale}"/></equality></mujoco>'
    )
    builder.add_mjcf(
        xml,
        skip_equality_constraints=route == "native",
        convert_mjc_equality_constraints=route == "converted",
        scale=scale,
    )
    scaled = [wp.transform(frame.p * scale, frame.q) for frame in frames]
    if route == "native":
        builder.add_joint_fixed(0, 1, parent_xform=scaled[0], child_xform=scaled[1], label="seam")
    return builder.finalize(device=device), scaled


def test_slider_weld(test, device):
    """One independent X row shares a 1 N load between two world-root sliders."""
    for route in ("raw", "converted", "native"):
        with test.subTest(route=route):
            builder = newton.ModelBuilder(gravity=(0, 0, 0))
            builder.add_mjcf(
                """<mujoco><option gravity="0 0 0"/><worldbody>
              <body name="a"><joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/></body>
              <body name="b"><joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/></body>
              </worldbody><equality><weld name="seam" body1="a" body2="b" anchor=".25 -.125 .375"/></equality></mujoco>""",
                skip_equality_constraints=route == "native",
                convert_mjc_equality_constraints=route == "converted",
            )
            builder.joint_limit_ke[:] = builder.joint_limit_kd[:] = [0.0] * builder.joint_dof_count
            if route == "native":
                frame = wp.transform((0.25, -0.125, 0.375), wp.quat_identity())
                builder.add_joint_fixed(0, 1, parent_xform=frame, child_xform=frame, label="seam")
            model = builder.finalize(device=device)
            solver = make_solver(model)
            h = 0.01
            state = solver.create_state(dt=h)
            control = slider_control(model, 1.0)
            for n in range(1, 101 if route == "raw" else 3):
                solver.step(state, state, control, dt=h)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                np.testing.assert_allclose(
                    state.joint_q.numpy()[:2], 0.25 * h * h * n * (n + 1), rtol=0, atol=3e-6 if n > 1 else 2e-8
                )
                np.testing.assert_allclose(state.joint_qd.numpy()[:2], 0.5 * h * n, rtol=0, atol=2e-6)
                feedback = solver.get_constraint_forces(state)
                test.assertTrue(feedback["valid"])
                test.assertEqual(feedback["force"].shape, (1, 3))
                test.assertEqual(feedback["torque"].shape, (1, 3))
                np.testing.assert_allclose(feedback["force"][0, 0], 0.5, atol=3e-4)


def test_spatial_wrench(test, device):
    """Compare independent COM accelerations with F and the pure couple at B's welded anchor."""
    mixed = np.array([[1.25, -0.86, 0.73, 0.17, 0.44, -0.35], [-0.21, 0.63, 0.39, 0.15, -0.24, 0.16]])
    pure = np.array([[0, 0, 0, 0.37, -0.51, 0.28], np.zeros(6)])
    # A positive rotational row scale only rescales the multiplier. Zero releases rotation.
    cases = (
        ("raw", "default", 1.0, mixed),
        ("converted", "explicit", 2.7, pure),
        ("native", "default", 1.0, pure),
        ("raw", "sites", 0.4, mixed),
        ("converted", "sites", 1.0, mixed),
        ("raw", "explicit", 0.0, pure),
        ("converted", "explicit", 0.0, pure),
    )
    for route, target, scale, wrench in cases:
        with test.subTest(route=route, target=target, torquescale=scale):
            model, frames = pair_model(device, route, target=target, torquescale=scale)
            solver = make_solver(model)
            h = 0.001
            state = solver.create_state(dt=h)
            poses = state.body_q.numpy().astype(float).copy()
            anchors = np.asarray([s.p for s in frames])
            local_com = model.body_com.numpy()
            _, point_jac = endpoint_kinematics(poses, anchors, local_com)
            angular_jac = np.column_stack((np.zeros((3, 3)), -np.eye(3), np.zeros((3, 3)), np.eye(3)))
            J = np.vstack((point_jac, angular_jac)) if scale else point_jac
            M = np.zeros((12, 12))
            for i, (pose, mass, inertia) in enumerate(
                zip(poses, model.body_mass.numpy(), model.body_inertia.numpy(), strict=True)
            ):
                R = rotation_matrix(pose[3:])
                s = 6 * i
                M[s : s + 3, s : s + 3] = mass * np.eye(3)
                M[s + 3 : s + 6, s + 3 : s + 6] = R @ inertia @ R.T
            free = np.linalg.solve(M, wrench.ravel())
            reaction = np.linalg.solve(J @ np.linalg.solve(M, J.T), -J @ free)
            expected = free + np.linalg.solve(M, J.T @ reaction)
            pure_couple = reaction[3:] if scale else np.zeros(3)
            for n in range(8 if route == "native" else 1):
                state.body_f.assign(wrench)
                solver.step(state, state, model.control(), dt=h)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                poses = state.body_q.numpy().astype(float)
                twist = state.body_qd.numpy().astype(float).ravel()
                gap, point_jac_now = endpoint_kinematics(poses, anchors, local_com)
                test.assertLess(np.linalg.norm(gap), 1e-6)
                test.assertLess(np.linalg.norm(point_jac_now @ twist), 2e-4)
                if scale:
                    orientation = [
                        rotation_matrix(p[3:]) @ rotation_matrix(np.array(s.q))
                        for p, s in zip(poses, frames, strict=True)
                    ]
                    np.testing.assert_allclose(orientation[0], orientation[1], atol=2e-6)
                    test.assertLess(np.linalg.norm(angular_jac @ twist), 2e-4)
                else:
                    test.assertGreater(np.linalg.norm(angular_jac @ twist), 1e-4)
                if n == 0:
                    result = solver.get_constraint_forces(state)
                    test.assertTrue(result["valid"])
                    test.assertEqual(result["force"].shape, (1, 3))
                    test.assertEqual(result["torque"].shape, (1, 3))
                    force, couple = result["force"][0], result["torque"][0]
                    np.testing.assert_allclose(force, reaction[:3], rtol=4e-3, atol=3e-4)
                    np.testing.assert_allclose(couple, pure_couple, rtol=4e-3, atol=3e-4)
                    test.assertLess(np.linalg.norm(twist / h - expected) / np.linalg.norm(expected), 3e-3)
                    inferred = M @ (twist / h) - wrench.ravel()
                    np.testing.assert_allclose(inferred, point_jac.T @ force + angular_jac.T @ couple, atol=2e-3)


def test_weld_frame_compatibility(test, device):
    """Accept authored matching frames; report displaced or rotated frames instead of refitting them."""
    for route in ("raw", "converted"):
        for target in (
            "zero quaternion",
            "explicit",
            "bad explicit position",
            "bad explicit orientation",
            "bad site1 position",
            "bad site2 orientation",
        ):
            with test.subTest(route=route, target=target):
                model, _ = pair_model(device, route, target=target, scale=2.0)
                solver = make_solver(model)
                if target.startswith("bad"):
                    with test.assertRaisesRegex(ValueError, "(?i)(incompatible|inconsistent).*seam"):
                        solver.create_state(dt=0.001)
                else:
                    solver.create_state(dt=0.001)
    for target in ("bad site1 position", "bad site2 orientation"):
        with test.subTest(route="native", target=target):
            model, _ = pair_model(device, "native", target=target)
            solver = make_solver(model)
            with test.assertRaisesRegex(ValueError, "(?i)(incompatible|inconsistent).*seam"):
                solver.create_state(dt=0.001)


def test_world_support_wrench(test, device):
    """World is raw endpoint B and native endpoint A; public force and couple follow the authored order."""
    # World site and body site describe exactly the same translated, tilted frame.
    pose = wp.transform((0.25, -0.5, 0.125), wp.quat(0.5, 0.5, 0.5, 0.5))
    local = wp.transform((0.25, -0.125, 0.375), wp.quat(0.5, 0.5, -0.5, 0.5))
    world = pose * local
    com = np.array([0.125, -0.0625, 0.03125])
    applied = np.array([0.75, -1.25, 0.6, 0.25, 0.1, -0.18])
    arm = rotation_matrix(np.array(pose.q)) @ (np.array(local.p) - com)
    world_couple = applied[3:] - np.cross(arm, applied[:3])
    for route, source, world_second in (
        ("raw", "sites", True),
        ("converted", "sites", True),
        ("raw", "sites", False),
        ("converted", "sites", False),
        ("raw", "body", True),
        ("converted", "body", True),
        ("native", "sites", False),
    ):
        with test.subTest(route=route, source=source, world_second=world_second):
            builder = newton.ModelBuilder(gravity=(0, 0, 0))
            ends = 'site1="body_site" site2="support"' if world_second else 'site1="support" site2="body_site"'
            if source == "body":
                # Raw anchor is in endpoint B (world); explicit relpose.xyz is in body A.
                ends = (
                    f'body1="moving" anchor="{numbers(world.p)}" '
                    f'relpose="{numbers(local.p)} {mjcf_quat(wp.quat_inverse(pose.q))}"'
                )
            xml = (
                f'<mujoco><option gravity="0 0 0"/><worldbody><site name="support" pos="{numbers(world.p)}" quat="{mjcf_quat(world.q)}"/>'
                f'<body name="moving" pos="{numbers(pose.p)}" quat="{mjcf_quat(pose.q)}"><freejoint/>'
                f'<inertial pos="{numbers(com)}" mass="1.25" diaginertia=".25 .3 .35"/>'
                f'<site name="body_site" pos="{numbers(local.p)}" quat="{mjcf_quat(local.q)}"/></body></worldbody>'
                f'<equality><weld {ends} name="support_weld"/></equality></mujoco>'
            )
            builder.add_mjcf(
                xml, skip_equality_constraints=route == "native", convert_mjc_equality_constraints=route == "converted"
            )
            if route == "native":
                builder.add_joint_fixed(-1, 0, parent_xform=world, child_xform=local, label="support_weld")
            model = builder.finalize(device=device)
            solver = make_solver(model)
            state = solver.create_state(dt=0.001)
            initial = state.body_q.numpy().copy()
            state.body_f.assign([applied])
            solver.step(state, state, model.control(), dt=0.001)
            test.assertTrue(solver.last_stats.converged, solver.last_stats)
            np.testing.assert_allclose(state.body_q.numpy(), initial, atol=5e-7)
            np.testing.assert_allclose(state.body_qd.numpy(), 0, atol=5e-6)
            row = solver.get_constraint_forces(state)
            test.assertTrue(row["valid"])
            sign = 1 if world_second else -1
            np.testing.assert_allclose(row["force"][0], sign * applied[:3], atol=3e-4)
            np.testing.assert_allclose(row["torque"][0], sign * world_couple, atol=3e-4)


def test_off_manifold_rotation_columns(test, device):
    """Differentiate the canonical relative-quaternion residual under independent world rotations."""
    model, frames = pair_model(device, "native")
    solver = make_solver(model)
    state = solver.create_state(dt=0.001)
    equations = solver._connections
    solver._kinematics.evaluate_state(state)
    rotations = state._monolithic_coupled.rigid_rotation
    current = rotations.numpy().astype(float).copy()
    perturbations = ([2.0, -1.0, 3.0], [-1.0, 4.0, 1.0])
    for i, (axis, angle) in enumerate(zip(perturbations, (0.68, -0.35), strict=True)):
        current[i] = left_rotate(current[i], axis / np.linalg.norm(axis), angle)
    rotations.assign(current)
    gap, jac = equations.evaluate(state)

    def residual(q):
        U, V = [
            rotation_matrix(body) @ rotation_matrix(np.array(frame.q)) for body, frame in zip(q, frames, strict=True)
        ]
        return 2.0 * _quat(V.T @ U)[:3]

    np.testing.assert_allclose(gap[-1], residual(current), atol=2e-10)
    test.assertGreater(np.linalg.norm(gap[-1]), 0.3)
    eps = 2e-5
    for body, row in enumerate(equations.rigid.rows_numpy):
        for j, axis in enumerate(np.eye(3)):
            plus, minus = current.copy(), current.copy()
            plus[body] = left_rotate(current[body], axis, eps)
            minus[body] = left_rotate(current[body], axis, -eps)
            derivative = (residual(plus) - residual(minus)) / (2 * eps)
            np.testing.assert_allclose(jac[-3:, row[3 + j]], derivative, atol=2e-8)
    current[1] *= -1
    rotations.assign(current)
    flipped, flipped_jac = equations.evaluate(state)
    np.testing.assert_allclose(flipped[-1], gap[-1], atol=1e-12)
    np.testing.assert_allclose(flipped_jac[-3:], jac[-3:], atol=1e-12)


class TestWeldJoint(unittest.TestCase):
    def test_unknown_equality_endpoints(self):
        for kind in ("weld", "connect"):
            for converted in (False, True):
                for refs, unknown in (
                    ('body1="link" body2="typo" anchor="0 0 0"', "typo"),
                    ('body1="typo" body2="link" anchor="0 0 0"', "typo"),
                    ('site1="mark" site2="typo"', "typo"),
                    ('site1="typo" site2="mark"', "typo"),
                ):
                    with self.subTest(kind=kind, converted=converted, refs=refs):
                        xml = (
                            '<mujoco><worldbody><body name="link"><freejoint/>'
                            '<geom type="sphere" size="0.1"/><site name="mark"/></body></worldbody>'
                            f'<equality><{kind} name="seam" {refs}/></equality></mujoco>'
                        )
                        with self.assertRaisesRegex(ValueError, f"seam.*{unknown}"):
                            newton.ModelBuilder().add_mjcf(xml, convert_mjc_equality_constraints=converted)


for fn in (
    test_slider_weld,
    test_spatial_wrench,
    test_weld_frame_compatibility,
    test_world_support_wrench,
    test_off_manifold_rotation_columns,
):
    add_function_test(TestWeldJoint, fn.__name__, fn, devices=get_test_devices())
