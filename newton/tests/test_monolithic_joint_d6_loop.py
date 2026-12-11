# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check allowed D6 twists and constrained motion against independent rigid-body statics."""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.test_monolithic_joint_ball import left_rotate
from newton.tests.test_monolithic_joint_connect import endpoint_kinematics
from newton.tests.test_monolithic_joint_floating_base import make_solver, rotation_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices


def fixture(device, linear, angular, values):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    n = len(linear)
    xyz = np.asarray(values[:n]) @ np.asarray(linear).reshape(n, 3)
    initial = wp.quat(0.5, -0.5, 0.5, 0.5)
    parent = rotation_matrix(np.array(initial))
    q = initial
    rotation_axes = []
    for axis, angle in zip(angular, values[n:], strict=True):
        rotation_axes.append(rotation_matrix(np.array(q)) @ np.array(axis))
        q = q * wp.quat_from_axis_angle(wp.vec3(axis), float(angle))
    anchors = np.array([[0.125, 0.0625, -0.0625], [-0.125, 0.0, 0.0625]])
    for i, (r, pos) in enumerate(((initial, np.zeros(3)), (q, parent @ xyz))):
        origin = pos - rotation_matrix(np.array(r)) @ anchors[i]
        builder.add_body(xform=wp.transform(origin, r), mass=1.25 + i * 0.25, inertia=wp.diag(wp.vec3(0.3, 0.4, 0.45)))

    def config(axes):
        return [builder.JointDofConfig(axis=a, armature=0, friction=0, damping=0, limit_ke=0, limit_kd=0) for a in axes]

    j = builder.add_joint_d6(
        0,
        1,
        linear_axes=config(linear),
        angular_axes=config(angular),
        parent_xform=wp.transform(anchors[0], wp.quat_identity()),
        child_xform=wp.transform(anchors[1], wp.quat_identity()),
        label="coupler",
    )
    return (
        builder.finalize(device=device),
        anchors,
        np.asarray(linear).reshape(n, 3) @ parent.T,
        np.asarray(rotation_axes).reshape(-1, 3),
        j,
    )


def test_d6_reaction(test, device):
    x, y, z = np.eye(3)
    oblique = (x + y) / np.sqrt(2)
    h = 0.001
    loads = np.array([[1.1, -0.3, 0.5, 0.7, -0.4, 0.2], [-0.3, 0.6, -0.8, 0.2, 0.1, -0.5]])
    cases = (
        ([z], [z], [0.25, -0.7]),  # cylindrical
        ([], [x, y], [0.38, -0.53]),  # universal
        ([x, oblique], [x, y], [0.21, -0.11, 0.4, 0.52]),
        ([z], [oblique, z, x], [0.25, -0.31, 0.56, 0.44]),
        ([y], [x, z, y], [0.16, 0.23, -0.62, 0.53]),  # left-handed intrinsic angles
        ([x, y, z], [x, z, y], [-0.21, 0.18, 0.24, 0.39, -0.32, 0.46]),
        ([x, y], [], [0.22, 0.17]),
    )

    def complement(axes):
        _, _, vh = np.linalg.svd(axes, full_matrices=True)
        return vh[len(axes) :]

    # FP32 bounds: coordinates by the 5e-7 m feasibility and FP32 rounding of the angles; reactions and
    # accelerations by FP32 Newton's 1e-4 relative row tolerance.
    tolerances = {
        "fp64": {"q": 4e-7, "load": 2e-4, "twist": 4e-4, "rate": 5e-8, "free": 3e-6},
        "fp32": {"q": 4e-6, "load": 1e-3, "twist": 2e-3, "rate": 2e-5, "free": 3e-5},
    }
    for (linear, angular, q0), precision in itertools.product(cases, tolerances):
        tol = tolerances[precision]
        with test.subTest(linear=len(linear), angular=len(angular), precision=precision):
            model, anchors, lt, at, j = fixture(device, linear, angular, q0)
            solver = make_solver(model, precision)
            st = solver.create_state(dt=h)
            qs, vs = model.joint_q_start.numpy()[j], model.joint_qd_start.numpy()[j]
            np.testing.assert_allclose(st.joint_q.numpy()[qs:], q0, atol=tol["q"])
            poses = st.body_q.numpy().astype(float)
            travel, pj = endpoint_kinematics(poses, anchors, model.body_com.numpy())
            pj[:, 3:6] -= np.cross(np.eye(3), travel).T
            aj = np.zeros((3, 12))
            aj[:, 3:6], aj[:, 9:12] = -np.eye(3), np.eye(3)
            pl, pa = complement(lt), complement(at)
            g = np.vstack((pl @ pj, pa @ aj))
            mass = np.zeros((12, 12))
            for i, pose in enumerate(poses):
                rr = rotation_matrix(pose[3:])
                v, w = slice(6 * i, 6 * i + 3), slice(6 * i + 3, 6 * i + 6)
                mass[v, v] = model.body_mass.numpy()[i] * np.eye(3)
                mass[w, w] = rr @ model.body_inertia.numpy()[i] @ rr.T
            free = np.linalg.solve(mass, loads.ravel())
            response = np.linalg.solve(mass, g.T)
            lamb = np.linalg.solve(g @ response, -g @ free)
            force, torque = pl.T @ lamb[: len(pl)], pa.T @ lamb[len(pl) :]
            st.body_f.assign(loads)
            solver.step(st, st, model.control(), dt=h)
            test.assertTrue(solver.last_stats.converged, solver.last_stats)
            reaction = solver.get_constraint_forces(st)
            np.testing.assert_allclose(reaction["force"][0], force, atol=tol["load"])
            np.testing.assert_allclose(reaction["torque"][0], torque, atol=tol["load"])
            twist = st.body_qd.numpy().astype(float).ravel()
            np.testing.assert_allclose(twist / h, free + response @ lamb, atol=tol["twist"])
            rates = np.r_[
                np.linalg.lstsq(lt.T, pj @ twist, rcond=None)[0], np.linalg.lstsq(at.T, aj @ twist, rcond=None)[0]
            ]
            np.testing.assert_allclose(st.joint_qd.numpy()[vs:], rates, atol=tol["rate"])
            np.testing.assert_allclose(lt @ reaction["force"][0], 0, atol=tol["free"])
            np.testing.assert_allclose(at @ reaction["torque"][0], 0, atol=tol["free"])
            if not len(g):
                test.assertEqual(solver._connections.dlambda.size, 0)


def test_universal_differential(test, device):
    x, y, z = np.eye(3)
    model, *_ = fixture(device, [x, (x + y) / np.sqrt(2)], [y, z], [0.21, -0.13, 0.4, -0.6])
    solver = make_solver(model)
    state = solver.create_state(dt=0.001)
    hist = state._monolithic_coupled
    centers = hist.rigid_com.numpy().copy()
    rotations = hist.rigid_rotation.numpy().copy()
    rotations[0] = left_rotate(rotations[0], np.array([1.0, 0.0, 0.0]), 0.28)
    centers[1] += np.array([0.02, 0.08, -0.07])
    hist.rigid_com.assign(centers)
    hist.rigid_rotation.assign(rotations)
    eq = solver._connections
    residual, jac = eq.evaluate(state)
    test.assertGreater(np.linalg.norm(residual), 0.05)
    h = 2e-5
    for i, rows in enumerate(eq.rigid.rows_numpy):
        for col, axis in enumerate(np.tile(np.eye(3), (2, 1))):
            gaps = []
            for step in (h, -h):
                com, rot = centers.copy(), rotations.copy()
                if col < 3:
                    com[i] += axis * step
                else:
                    rot[i] = left_rotate(rot[i], axis, step)
                hist.rigid_com.assign(com)
                hist.rigid_rotation.assign(rot)
                gaps.append(eq.evaluate(state)[0].ravel())
            np.testing.assert_allclose(jac[:, rows[col]], (gaps[0] - gaps[1]) / (2 * h), atol=3e-8)


def test_universal_half_turns(test, device):
    x, y, _ = np.eye(3)
    model, *_, j = fixture(device, [], [x, y], [np.pi, np.pi])
    solver = make_solver(model)
    state = solver.create_state(dt=0.001)
    q = state.joint_q.numpy()[model.joint_q_start.numpy()[j] :]
    np.testing.assert_allclose(abs(q), [np.pi, np.pi], atol=5e-7)


def test_oblique_universal_coordinates(test, device):
    # Newton orthonormalizes this authored pair using its device-specific joint basis.
    directions = ((0.6, 0.8, 0.0), (0.0, 0.8, 0.6))
    anchor = wp.transform((0.125, 0.0, -0.0625), wp.quat(0.5, -0.5, 0.5, 0.5))

    def config(builder):
        return [builder.JointDofConfig(axis=d, limit_ke=0.0, limit_kd=0.0) for d in directions]

    tree = newton.ModelBuilder(gravity=(0, 0, 0))
    child = tree.add_link(mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
    tree.add_articulation([tree.add_joint_d6(-1, child, angular_axes=config(tree), parent_xform=anchor)])
    open_model = tree.finalize(device=device)
    open_model.joint_q.assign([0.43, -0.72])
    state = open_model.state()
    newton.eval_fk(open_model, open_model.joint_q, open_model.joint_qd, state)
    pose = state.body_q.numpy()[0]
    loop = newton.ModelBuilder(gravity=(0, 0, 0))
    p = loop.add_body(mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
    c = loop.add_body(xform=wp.transform(pose[:3], pose[3:]), mass=1.0, inertia=wp.diag(wp.vec3(1.0)))
    j = loop.add_joint_d6(p, c, angular_axes=config(loop), parent_xform=anchor)
    m = loop.finalize(device=device)
    s = make_solver(m).create_state(dt=0.001)
    np.testing.assert_allclose(s.joint_q.numpy()[m.joint_q_start.numpy()[j] :], [0.43, -0.72], atol=3e-7)


def test_d6_singular_axes(test, device):
    x, y, z = np.eye(3)
    m, *_ = fixture(device, [x, x], [], [0.1, 0.2])
    with test.assertRaisesRegex(ValueError, "coupler.*independent"):
        make_solver(m)
    m, *_ = fixture(device, [], [x, y, z], [0, np.pi / 2, 0])
    with test.assertRaisesRegex(ValueError, "singular"):
        make_solver(m).create_state(dt=0.001)


class TestD6Loop(unittest.TestCase):
    pass


for fn in (
    test_d6_reaction,
    test_universal_differential,
    test_universal_half_turns,
    test_oblique_universal_coordinates,
    test_d6_singular_axes,
):
    add_function_test(TestD6Loop, fn.__name__, fn, devices=get_test_devices())
