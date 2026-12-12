# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Hard scalar transmission checks against an independently reduced two-mass integrator."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.mujoco.enums import EqType
from newton._src.solvers.mujoco.equality import _add_equality_constraint
from newton.tests.test_monolithic_joint_floating_base import make_solver
from newton.tests.unittest_utils import add_function_test, get_test_devices


def slider_builder(coefficients, *, converted=False, single=False):
    bodies = "".join(
        f'<body name="{name}"><joint name="{name}" type="slide" axis="1 0 0" ref="{ref}"/>'
        f'<inertial pos="0 0 0" mass="{mass}" diaginertia=".1 .1 .1"/></body>'
        for name, mass, ref in (("lead", 2, 0.625), ("follow", 3, -0.25))
    )
    independent = "" if single else 'joint2="lead"'
    coefs = " ".join(str(v) for v in coefficients)
    xml = (
        f'<mujoco><option gravity="0 0 0"/><worldbody>{bodies}</worldbody><equality>'
        f'<joint name="gear" joint1="follow" {independent} polycoef="{coefs}"/></equality></mujoco>'
    )
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    b.add_mjcf(xml, convert_mjc_equality_constraints=converted)
    b.joint_limit_ke[:] = b.joint_limit_kd[:] = [0.0] * b.joint_dof_count
    return b


def reference(q, v, h, applied, polynomial):
    """Minimize the step energy in x alone, then project the secant velocities onto y'=P'(x)x'."""
    mass = np.array([2.0, 3.0])
    predicted = q + h * v + h**2 * applied / mass
    dp, ddp = polynomial.deriv(), polynomial.deriv(2)
    x = q[0]
    for _ in range(10):
        boundary = polynomial(x) - predicted[1]
        residual = mass[0] * (x - predicted[0]) + mass[1] * dp(x) * boundary
        x -= residual / (mass[0] + mass[1] * (dp(x) ** 2 + ddp(x) * boundary))
    next_q = np.array([x, polynomial(x)])
    secant = (next_q - q) / h
    tangent = np.array([1.0, dp(x)])
    next_v = tangent * (np.dot(tangent * mass, secant) / np.dot(tangent**2, mass))
    force = mass * (next_v - v) / h - applied
    return next_q, next_v, force


def test_cross_tree_polynomial(test, device):
    coefs = [0.125, -1.5, 0.75, -0.5, 0.25]
    p = np.polynomial.Polynomial(coefs)
    for converted, precision in ((False, "fp64"), (True, "fp64"), (True, "fp32")):
        with test.subTest(converted=converted, precision=precision):
            b = slider_builder(coefs, converted=converted)
            x, speed = 0.5, 0.375
            b.joint_q[:] = [x, p(x)]
            b.joint_qd[:] = [speed, p.deriv()(x) * speed]
            m = b.finalize(device=device)
            s = make_solver(m, precision=precision)
            st = s.create_state(dt=0.02)
            q, v = np.array(b.joint_q), np.array(b.joint_qd)
            ctrl = m.control()
            for i, h in enumerate((0.02, 0.015, 0.01, 0.02)):
                ext = np.array([1.5 - 0.25 * i, -0.75 + 0.5 * i])
                ctrl.joint_f.assign(ext)
                q, v, force = reference(q, v, h, ext, p)
                s.step(st, st, ctrl, dt=h)
                test.assertTrue(s.last_stats.converged, s.last_stats)
                result = s.get_mimic_forces(st)
                test.assertTrue(result["valid"])
                test.assertEqual(len(result["sources"]), 1)
                np.testing.assert_allclose(st.joint_q.numpy(), q, atol=2e-6)
                np.testing.assert_allclose(st.joint_qd.numpy(), v, atol=2e-5)
                tol = 4e-5 if precision == "fp64" else 3e-3
                np.testing.assert_allclose([result["leader_force"][0], result["force"][0]], force, atol=tol)
                np.testing.assert_allclose(result["position_error"], [0], atol=6e-7)
                np.testing.assert_allclose(result["velocity_error"], [0], atol=1e-6)


def test_single_joint_and_restart(test, device):
    for converted in (True, False):
        with test.subTest(converted=converted):
            b = slider_builder([0.25, 4, 1, -2, 0.5], single=True, converted=converted)
            b.joint_q[1] = 0.25
            m = b.finalize(device=device)
            s = make_solver(m)
            st = s.create_state(dt=0.01)
            control = m.control()
            control.joint_f.assign([1, 7])
            s.step(st, st, control, dt=0.01)
            test.assertTrue(s.last_stats.converged)
            f = s.get_mimic_forces(st)
            np.testing.assert_allclose((f["force"][0], f["leader_force"][0]), (-7, 0), atol=1e-7)
            np.testing.assert_allclose(st.joint_q.numpy(), [0.00005, 0.25], atol=1e-8)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "held.npz"
                s.save_checkpoint(st, path)
                control.joint_f.assign([0.5, -2])
                s.step(st, st, control, dt=0.005)
                test.assertTrue(s.last_stats.converged)
                expected = st.joint_q.numpy().copy()
                s.load_checkpoint(st, path)
                np.testing.assert_array_equal(s.get_mimic_forces(st)["force"], f["force"])
                s.step(st, st, control, dt=0.005)
                np.testing.assert_array_equal(st.joint_q.numpy(), expected)
                np.testing.assert_allclose(s.get_mimic_forces(st)["force"], [2], atol=1e-7)


def test_native_with_eliminated_endpoint(test, device):
    """A hard cross-tree row whose leader is the follower of an eliminated same-tree mimic, both precisions."""
    for precision, tol in (("fp64", 1e-6), ("fp32", 2e-5)):
        with test.subTest(precision=precision):
            _eliminated_endpoint(test, device, precision, tol)


def _eliminated_endpoint(test, device, precision, tol):
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    root = b.add_link()
    fixed = b.add_joint_fixed(-1, root)
    sliders = []
    for parent in (root, root, -1):
        body = b.add_link(mass=1, inertia=wp.diag(wp.vec3(1)))
        sliders.append(b.add_joint_prismatic(parent, body, axis="x", limit_ke=0, limit_kd=0))
    a, follower, c = sliders
    b.add_articulation([fixed, a, follower])
    b.add_articulation([c])
    b.add_constraint_mimic(c, follower, coef1=-0.5, label="cross")
    b.add_constraint_mimic(follower, a, coef1=2, label="same")
    m = b.finalize(device=device)
    s = make_solver(m, precision=precision)
    st = s.create_state(dt=0.01)
    ctrl = m.control()
    ctrl.joint_f.assign([6, 0, 0])
    s.step(st, st, ctrl, dt=0.01)
    test.assertTrue(s.last_stats.converged)
    np.testing.assert_allclose(st.joint_qd.numpy(), [0.01, 0.02, -0.01], atol=tol)
    result = s.get_mimic_forces(st)
    test.assertIn("cross", result["sources"][0])
    test.assertIn("same", result["sources"][1])
    np.testing.assert_allclose(result["force"], [-1, 2.5], atol=tol)
    np.testing.assert_allclose(result["leader_force"], [-0.5, -5], atol=tol)


def test_invalid_scalar_and_rollback(test, device):
    for q, v in (((0.0, 0.1), (0.0, 0.0)), ((0.0, 0.0), (1.0, 0.0))):
        with test.subTest(q=q, v=v):
            b = slider_builder([0, -2, 3, 0, 1])
            b.joint_q[:], b.joint_qd[:] = q, v
            s = make_solver(b.finalize(device=device))
            with test.assertRaisesRegex(ValueError, "Incompatible scalar constraint.*gear"):
                s.create_state(dt=0.01)
    with test.assertRaisesRegex(ValueError, "Nonfinite scalar coefficients.*gear"):
        make_solver(slider_builder([0, 1, float("inf"), 0, 0]).finalize(device=device))

    # This large step along a parabola needs more than one Newton update to close.
    m = slider_builder([0, 0, 1, 0, 0]).finalize(device=device)
    s = make_solver(m, newton_max_iterations=1, publish_policy="current_iterate")
    st = s.create_state(dt=0.1)
    ctrl = m.control()
    ctrl.joint_f.assign([0, 1])
    s.step(st, st, ctrl, dt=0.1)
    test.assertTrue(s.last_stats.converged)
    q, v = st.joint_q.numpy().copy(), st.joint_qd.numpy().copy()
    before = s.get_mimic_forces(st)
    ctrl.joint_f.assign([20, 1])
    s.step(st, st, ctrl, dt=0.1)
    test.assertTrue(s.last_stats.rolled_back, s.last_stats)
    after = s.get_mimic_forces(st)
    np.testing.assert_array_equal(st.joint_q.numpy(), q)
    np.testing.assert_array_equal(st.joint_qd.numpy(), v)
    np.testing.assert_array_equal(before["force"], after["force"])
    test.assertEqual(before["generation"], after["generation"])
    test.assertTrue(after["valid"])


def test_world_support_and_scalar(test, device):
    """Hold y at a world anchor while its polynomial transmission balances a load on x."""
    b = slider_builder([0, -2, 0.5, -0.25, 0.125], converted=True)
    b.add_joint_ball(-1, 1, label="support")
    m = b.finalize(device=device)
    s = make_solver(m, pcg_mode="production", use_cuda_graph=device.is_cuda)
    st, ctrl = s.create_state(dt=0.01), m.control()
    for applied in ((2, 4), (-3, 7)):
        ctrl.joint_f.assign((*applied, 0, 0, 0))
        s.step(st, st, ctrl, dt=0.01)
        test.assertTrue(s.last_stats.converged, s.last_stats)
        scalar, support = s.get_mimic_forces(st), s.get_constraint_forces(st)
        follower_force = -applied[0] / 2
        np.testing.assert_allclose(scalar["force"], [follower_force], atol=1e-6)
        np.testing.assert_allclose(scalar["leader_force"], [-applied[0]], atol=1e-6)
        np.testing.assert_allclose(support["force"], [[-applied[1] - follower_force, 0, 0]], atol=1e-6)
        np.testing.assert_allclose(st.joint_q.numpy()[:2], [0, 0], atol=1e-8)
        test.assertEqual(scalar["generation"], support["generation"])


def test_sliding_to_rotating_polynomial(test, device):
    """Same-tree nonlinear transmission maps a slider force in N to a hinge torque in N m."""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    base = b.add_link()
    slider = b.add_link(mass=2, inertia=wp.diag(wp.vec3(0.25)))
    rotor = b.add_link(mass=1, inertia=wp.diag(wp.vec3(2, 2, 3)))
    fixed = b.add_joint_fixed(-1, base)
    x = b.add_joint_prismatic(base, slider, axis="x", limit_ke=0, limit_kd=0)
    y = b.add_joint_revolute(base, rotor, axis="z", limit_ke=0, limit_kd=0)
    b.add_articulation([fixed, x, y])
    p = np.polynomial.Polynomial([0, -0.75, 0.5, 0, 0.25])
    _add_equality_constraint(b, EqType.JOINT, joint1=y, joint2=x, polycoef=p.coef.tolist(), label="transmission")
    m = b.finalize(device=device)
    s = make_solver(m)
    h = 0.001
    st, ctrl = s.create_state(dt=h), m.control()
    applied = np.array([2.0, 0.0])
    q, v, force = reference(np.zeros(2), np.zeros(2), h, applied, p)
    ctrl.joint_f.assign(applied)
    s.step(st, st, ctrl, dt=h)
    test.assertTrue(s.last_stats.converged)
    np.testing.assert_allclose(st.joint_q.numpy(), q, atol=1e-10)
    np.testing.assert_allclose(st.joint_qd.numpy(), v, atol=1e-7)
    result = s.get_mimic_forces(st)
    np.testing.assert_allclose([result["leader_force"][0], result["force"][0]], force, atol=2e-5)


def test_d6_and_scalar_row_packing(test, device):
    """The scalar multiplier follows the constrained D6 groups, even when all six directions are free."""
    for free_x in (False, True):
        with test.subTest(free_x=free_x):
            b = slider_builder([0, -2, 0, 0, 0])
            axes = [
                b.JointDofConfig(axis=a, armature=0, damping=0, friction=0, limit_ke=0, limit_kd=0) for a in np.eye(3)
            ]
            b.add_joint_d6(-1, 1, linear_axes=axes if free_x else axes[1:], angular_axes=axes, label="bearing")
            m = b.finalize(device=device)
            s, h = make_solver(m), 0.01
            st, ctrl = s.create_state(dt=h), m.control()
            load = np.zeros(m.joint_dof_count)
            load[:2] = [2, 4]
            ctrl.joint_f.assign(load)
            s.step(st, st, ctrl, dt=h)
            test.assertTrue(s.last_stats.converged, s.last_stats)
            # In the released case, effective inertia is 2 + 3*(-2)^2 and force is 2 - 2*4.
            acceleration = -6 / 14 if free_x else 0
            follower = -2 * acceleration
            scalar_force = 3 * follower - 4 if free_x else -1
            support = s.get_constraint_forces(st)
            np.testing.assert_allclose(st.joint_qd.numpy()[:2], h * np.array([acceleration, follower]), atol=1e-7)
            np.testing.assert_allclose(s.get_mimic_forces(st)["force"], [scalar_force], atol=1e-6)
            np.testing.assert_allclose(support["force"], [[0 if free_x else -3, 0, 0]], atol=1e-6)
            np.testing.assert_allclose(support["torque"], [[0, 0, 0]], atol=1e-6)


class TestScalarConstraints(unittest.TestCase):
    pass


for fn in (
    test_cross_tree_polynomial,
    test_single_joint_and_restart,
    test_native_with_eliminated_endpoint,
    test_invalid_scalar_and_rollback,
    test_world_support_and_scalar,
    test_sliding_to_rotating_polynomial,
    test_d6_and_scalar_row_packing,
):
    add_function_test(TestScalarConstraints, fn.__name__, fn, devices=get_test_devices())
