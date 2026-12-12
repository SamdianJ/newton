# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A relative DISTANCE owner and an independent rigid endpoint must obey the same hard law."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_joint_ball import reference
from newton.tests.test_monolithic_joint_floating_base import make_solver
from newton.tests.unittest_utils import add_function_test, get_test_devices


def chain(device, route, *, independent=None, upper_only=False):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    parent, child = [
        builder.add_link(mass=m, com=c, inertia=wp.diag(wp.vec3(0.18, 0.24, 0.29)))
        for m, c in ((1.25, (-0.06, 0.12, 0.07)), (0.83, (0.14, -0.09, 0.11)))
    ]
    pivot = wp.transform((0.17, -0.24, 0.36), wp.quat_rpy(0.27, -0.35, 0.41))
    a = wp.transform((-0.21, 0.18, 0.14), wp.quat_rpy(-0.31, 0.22, 0.53))
    b = wp.transform((0.13, 0.19, -0.21), wp.quat_rpy(0.24, -0.39, 0.31))
    root = builder.add_joint_revolute(-1, parent, parent_xform=pivot, axis="z", limit_ke=0.0, limit_kd=0.0)
    kwargs = {"parent_xform": a, "child_xform": b}
    lower, upper = (-1.0, 0.5) if upper_only else (0.5, 0.5)
    if route == "owned":
        radial = joint = builder.add_joint_distance(
            parent, child, **kwargs, min_distance=lower, max_distance=upper, label="rope"
        )
    elif route == "parallel":
        joint = builder.add_joint_free(child, parent=parent, **kwargs, label="relative")
    else:
        joint = builder.add_joint_free(child, label="endpoint")
    if route == "detached":
        builder.add_articulation([root])
        builder.add_articulation([joint])
    else:
        builder.add_articulation([root, joint])
    if route != "owned":
        radial = builder.add_joint_distance(
            parent, child, **kwargs, min_distance=lower, max_distance=upper, label="rope"
        )
    builder.joint_q[0] = 0.39
    builder.joint_qd[0] = 0.34
    if independent is None:
        builder.joint_q[1:8] = [0.5, 0.0, 0.0, *wp.quat_rpy(-0.27, 0.38, 0.17)]
    else:
        body_pose, body_twist = independent
        builder.joint_q[1:8] = body_pose
        builder.joint_qd[1:7] = body_twist
    return builder.finalize(device=device), radial


def test_moving_parent(test, device):
    h = 0.002
    for precision in ("fp64", "fp32"):
        model, joint = chain(device, "owned")
        pose, twist = reference(model, model.joint_q.numpy(), model.joint_qd.numpy())
        rigs = []
        for route in ("owned", "parallel", "detached"):
            if route != "owned":
                model, joint = chain(device, route, independent=(pose[1], twist[1]) if route == "detached" else None)
            solver = make_solver(model, precision)
            state = solver.create_state(dt=h)
            np.testing.assert_allclose(state.body_q.numpy(), pose, atol=4e-7)
            np.testing.assert_allclose(state.body_qd.numpy(), twist, atol=5e-7)
            # Both moving bodies occur exactly once in the mechanical actors.
            owners = [b for a in solver._actors.actors for b in a.body_indices]
            test.assertCountEqual(owners, [0, 1])
            test.assertEqual(solver._actors.scalar_dof_count, 7)
            control = model.control()
            f = np.zeros(model.joint_dof_count)
            f[1:7] = [2.3, -0.7, 1.4, 0.45, -0.31, 0.62]
            control.joint_f.assign(f)
            rigs.append((solver, state, control, joint))

        def advance(dt, rigs):
            outputs = []
            for solver, state, control, joint in rigs:
                state.body_f.assign([[0.5, -0.8, 0.2, 0.25, 0.13, -0.19], [0.2, 0.4, -0.17, -0.13, 0.2, 0.14]])
                solver.step(state, state, control, dt=dt)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                bounds = solver.get_distance_limits(state)
                test.assertTrue(bounds["valid"])
                np.testing.assert_allclose(bounds["length"], 0.5, atol=7e-7)
                np.testing.assert_allclose(bounds["radial_speed"], 0.0, atol=3e-6)
                test.assertGreater(abs(bounds["tension"][0]), 0.2)
                start = int(solver.model.joint_q_start.numpy()[joint])
                speed = int(solver.model.joint_qd_start.numpy()[joint])
                outputs.append(
                    (
                        state.body_q.numpy().copy(),
                        state.body_qd.numpy().copy(),
                        bounds["tension"].copy(),
                        state.joint_q.numpy()[start : start + 7].copy(),
                        state.joint_qd.numpy()[speed : speed + 6].copy(),
                    )
                )
            for other in outputs[1:]:
                for actual, expected, tol in zip(other, outputs[0], (3e-6, 6e-5, 4e-3, 3e-6, 6e-5), strict=True):
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=tol)
            return outputs

        for _ in range(3):
            advance(h, rigs)
        with tempfile.TemporaryDirectory() as directory:
            for i, (s, st, _, _) in enumerate(rigs):
                s.save_checkpoint(st, Path(directory) / f"owner{i}.npz")
            expected = advance(0.0015, rigs)
            for i, (s, st, _, _) in enumerate(rigs):
                s.load_checkpoint(st, Path(directory) / f"owner{i}.npz")
            replay = advance(0.0015, rigs)
            for old, new in zip(expected, replay, strict=True):
                for a, b in zip(old, new, strict=True):
                    np.testing.assert_array_equal(a, b)


def test_root_distance(test, device):
    # FP32: the active-set and crossing-plane tolerances of the rope, both directions of the load.
    tolerances = {"fp64": (2e-5, 2e-7, 1e-5, 2e-6), "fp32": (2e-4, 2e-6, 1e-4, 2e-5)}
    for precision, (tension_tol, rest_tol, slack_tol, rate_tol) in tolerances.items():
        for has_tip in (False, True):
            with test.subTest(precision=precision, has_tip=has_tip):
                builder = newton.ModelBuilder(gravity=(0, 0, 0))
                body = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.2)))
                root = builder.add_joint_distance(-1, body, min_distance=-1.0, max_distance=1.0, label="root_rope")
                joints = [root]
                if has_tip:
                    tip = builder.add_link(mass=0.5, inertia=wp.diag(wp.vec3(0.1)))
                    joints.append(builder.add_joint_fixed(body, tip))
                builder.add_articulation(joints)
                builder.joint_q[:3] = [1.0, 0.0, 0.0]
                model = builder.finalize(device=device)
                solver = make_solver(model, precision)
                state = solver.create_state(dt=0.01)
                ctrl = model.control()
                ctrl.joint_f.assign([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                solver.step(state, state, ctrl, dt=0.01)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                reaction = solver.get_distance_limits(state)
                np.testing.assert_allclose(reaction["tension"], 2.0, atol=tension_tol)
                np.testing.assert_allclose(state.joint_qd.numpy(), 0.0, atol=rest_tol)
                ctrl.joint_f.assign([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                solver.step(state, state, ctrl, dt=0.01)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
                np.testing.assert_allclose(solver.get_distance_limits(state)["tension"], 0.0, atol=slack_tol)
                np.testing.assert_allclose(state.joint_qd.numpy()[0], -0.01 / (1.0 + 0.5 * has_tip), atol=rate_tol)


def test_tree_distance_lower_with_scalar_limits(test, device):
    # The public first-axis lower bound controls radial separation even though
    # both the signed X coordinate and the upper-bound sentinel are negative.
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    parent = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.2)))
    child = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.2)))
    root = builder.add_joint_prismatic(-1, parent, axis="x", limit_ke=0.0, limit_kd=0.0)
    joint = builder.add_joint_distance(parent, child, min_distance=0.5, max_distance=-np.inf, label="strut")
    builder.add_articulation([root, joint])
    builder.joint_q[1] = -0.5
    model = builder.finalize(device=device)
    config = SolverMonolithic.JointTerms(limits=True, limit_width=(0.01,) * 7)
    solver = make_solver(model, joint_terms=config)
    state = solver.create_state(dt=0.01)
    control = model.control()
    control.joint_f.assign([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    solver.step(state, state, control, dt=0.01)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    np.testing.assert_allclose(state.body_qd.numpy()[:, :3], [[0.005, 0.0, 0.0], [0.005, 0.0, 0.0]], atol=2e-7)
    np.testing.assert_allclose(solver.get_distance_limits(state)["tension"], -0.5, atol=1e-5)


def test_tree_distance_graph(test, device):
    if not device.is_cuda:
        test.skipTest("CUDA graph capture requires a CUDA device")
    model, _ = chain(device, "owned", upper_only=True)
    solver = make_solver(model, "fp32", pcg_mode="production", use_cuda_graph=True, linear_max_iterations=16)
    st = solver.create_state(dt=0.002)
    ctrl = model.control()
    initial = solver.get_distance_limits(st)
    n = initial["normal"][0].astype(float)
    for direction in (-1.0, -1.0, 1.0, 1.0):
        wrench = np.zeros(model.joint_dof_count)
        wrench[1:4] = direction * 3.0 * n
        ctrl.joint_f.assign(wrench)
        solver.step(st, st, ctrl, dt=0.002)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        measure = solver.get_distance_limits(st)
        test.assertLessEqual(measure["length"][0], 0.5 + 6e-7)
        if direction < 0:
            test.assertGreater(measure["tension"][0], 0.2)
        else:
            np.testing.assert_allclose(measure["tension"], 0, atol=0.002)
    counters = solver._graphs.summary()["segments"].values()
    test.assertGreater(sum(g["captures"] for g in counters), 0)
    test.assertGreater(sum(g["replays"] - g["captures"] for g in counters), 0)


class TestTreeDistance(unittest.TestCase):
    pass


for fn in (
    test_moving_parent,
    test_root_distance,
    test_tree_distance_lower_with_scalar_limits,
    test_tree_distance_graph,
):
    add_function_test(TestTreeDistance, fn.__name__, fn, devices=get_test_devices())
