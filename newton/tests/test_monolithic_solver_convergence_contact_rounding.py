# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P9f-TAU-01: a resting contact must not hide a small load from the FP32 row tolerance.

A contact's gap reads its local point, so the rounding of the gap grows with the length of that point (over the
gap's derivatives). That length bounds the rounding of the contact's own gap entries. It used to be written into
the coordinate magnitudes of every column the contact reads, so it multiplied the whole assembled row: cable EA/L
through the material operator, inertia and friction stiffness, which read step increments. In FP32 the resulting
row tolerance exceeded the residual of a small load, and the inertial prediction was accepted at iteration 0.

- Cable: a frictionless upper cable settled on a fixed lower one, pulled along x by 0.35 of its weight. Contact is
  along z, so x is free and implicit Euler from rest moves the mean x by a dt^2 N (N + 1) / 2 after N steps
  (x-row tolerance 0.053 N against a 3.3e-4 N pull per particle before the fix).
- Sphere (friction recipe E3 v2 roll scene, shortened): a sphere settled on a box at contact stiffness 5e9 rolls
  at 0.08 m/s against rolling resistance mu_r N; the analytic deceleration is mu_r N r / (I + m r^2) (force-row
  tolerance 0.35 N against a 0.08 N residual, torque row 6.7e-3 N m against 1.3e-3 N m before the fix). Raising the
  rounding length only for the contact's own entries is not enough here: its friction entries read the slip, a step
  increment, and multiplied by the length they still hid the rolling resistance.

Both scenes take every FP32 step at iteration 0 before the fix; FP64 passes before and after.

- Box on a sphere (mask policy): a 20 mm box (8 g) settles on a static 0.1 m sphere. The torque row about the contact
  normal is balanced by cancelling sample torques; its reference residual is near zero, so its tolerance is the
  absolute target plus the row's rounding. Under the guard and mask policies the shape contact reported only its
  summed residual as that rounding, and once the contact lengths no longer multiplied the whole row, FP32 Newton
  bounced on the twist row (its measured rounding 4 to 18 times the tolerance): 8 iterations in the third step. The
  per-record magnitudes, summed before the samples cancel, now bound it under every policy.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import cable_contact_solver, strands
from newton.tests.test_monolithic_contact_negative_curvature import DENSITY, HALF
from newton.tests.test_monolithic_contact_negative_curvature import RADIUS as SPHERE_RADIUS
from newton.tests.unittest_utils import add_function_test, get_test_devices

PRECISIONS = (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32)


def pulled_resting_cable(precision, *, settle=40, steps=6, dt=1e-3, ratio=0.35, device="cpu"):
    points, chains = strands(count=12, overlap=0.0)
    lower, upper = list(chains[0]), list(chains[1])
    solver, state = cable_contact_solver(
        points,
        chains,
        fixed=lower,
        gravity=(0.0, 0.0, -9.81),
        config={"self": False, "inter": True},  # frictionless: x is free
        precision=precision,
        device=device,
    )
    mass = solver.model.particle_mass.numpy().astype(np.float64)
    control = solver.create_control()
    for _ in range(settle):
        solver.step(state, state, control, dt=dt)
        if solver.last_stats.rolled_back:
            raise AssertionError(f"settle: {solver.last_stats.status.value} {solver.last_stats.failure_reason}")
        state.particle_qd.zero_()
        solver.reset_state(state, dt=dt)
    force = np.zeros_like(state.particle_q.numpy())
    force[upper, 0] = ratio * 9.81 * mass[upper]
    x0 = state.particle_q.numpy()[upper, 0].astype(np.float64).mean()
    iterations = []
    for _ in range(steps):
        state.particle_f.assign(force)
        solver.step(state, state, control, dt=dt)
        iterations.append((solver.last_stats.status.value, solver.last_stats.nonlinear_iterations))
    dx = state.particle_q.numpy()[upper, 0].astype(np.float64).mean() - x0
    expected = ratio * 9.81 * dt * dt * steps * (steps + 1) / 2
    return iterations, dx, expected


# E3 v2 ``roll`` (scripts/monolithic_reference/fixtures/friction_e3_spin_roll_v2.json) with the frozen method v1.
RADIUS, MASS, INERTIA = 0.02, 0.1, 1.6e-05
MU, MU_ROLLING, STIFFNESS, DT, SPEED = 0.5, 0.0004, 5.0e9, 0.002, 0.08


def rolling_sphere(precision, *, settle=25, steps=20, device="cpu"):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = builder.ShapeConfig(density=0.0, mu=MU, mu_torsional=0.0, mu_rolling=MU_ROLLING)
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0), wp.quat_identity()), hx=1.0, hy=1.0, hz=0.05, cfg=cfg)
    link = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + RADIUS), wp.quat_identity()),
        mass=MASS,
        inertia=wp.diag(wp.vec3(INERTIA, INERTIA, INERTIA)),
    )
    builder.add_shape_sphere(link, radius=RADIUS, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(link)])
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        contact_stiffness=STIFFNESS,
        friction_velocity_scale=0.001,
        angular_friction_velocity_scale=0.1,
        contact_friction={"source": "model"},
        precision=precision,
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        publish_policy="last_accepted",
    )
    state, control = solver.create_state(dt=DT), solver.create_control()
    for _ in range(settle):
        solver.step(state, state, control, dt=DT)
        if not solver.last_stats.converged:
            raise AssertionError(f"settle: {solver.last_stats.status.value} {solver.last_stats.failure_reason}")
    qd = np.zeros(6)
    qd[0] = SPEED
    qd[4] = SPEED / RADIUS  # rolling without slip along +x: omega = n x v / r about +y
    state.joint_qd.assign(qd)
    solver.reset_state(state, dt=DT)
    iterations = []
    for _ in range(steps):
        solver.step(state, state, control, dt=DT)
        iterations.append((solver.last_stats.status.value, solver.last_stats.nonlinear_iterations))
    v = float(state.joint_qd.numpy().astype(np.float64)[0])
    deceleration = (v - SPEED) / (steps * DT)
    expected = -MU_ROLLING * MASS * 9.81 * RADIUS / (INERTIA + MASS * RADIUS * RADIUS)
    return iterations, deceleration, expected


def test_pulled_resting_cable_moves(test, device):
    """Every pulled step takes a Newton update and the cable moves by the implicit Euler distance."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision.value):
            iterations, dx, expected = pulled_resting_cable(precision, device=device)
            test.assertTrue(all(status == "success" for status, _ in iterations), iterations)
            test.assertTrue(all(n >= 1 for _, n in iterations), f"zero-iteration steps: {iterations}")
            test.assertLess(abs(dx / expected - 1), 1e-2, f"dx {dx:.4g} m, expected {expected:.4g} m")


def test_rolling_sphere_feels_its_rolling_resistance(test, device):
    """Every rolling step takes a Newton update and the sphere decelerates by its rolling resistance."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision.value):
            iterations, deceleration, expected = rolling_sphere(precision, device=device)
            test.assertTrue(all(status == "success" for status, _ in iterations), iterations)
            test.assertTrue(all(n >= 1 for _, n in iterations), f"zero-iteration steps: {iterations}")
            test.assertLess(
                abs(deceleration / expected - 1), 0.1, f"deceleration {deceleration:.4g}, analytic {expected:.4g}"
            )


def box_on_sphere(device, precision):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_shape_sphere(
        body=-1,
        radius=SPHERE_RADIUS,
        cfg=builder.ShapeConfig(margin=0.0, density=0.0, mu=0.5, has_particle_collision=False),
    )
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, SPHERE_RADIUS + HALF - 2e-4), wp.quat_identity()))
    builder.add_articulation([builder.add_joint_free(body)])
    builder.add_shape_box(
        body,
        hx=HALF,
        hy=HALF,
        hz=HALF,
        cfg=builder.ShapeConfig(margin=0.0, density=DENSITY, mu=0.5, has_particle_collision=False),
    )
    model = builder.finalize(device=device)
    return SolverMonolithic(
        model,
        precision=precision,
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        friction_velocity_scale=0.01,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        alignment_policy="mask",
        publish_policy="current_iterate",
        newton_max_iterations=20,
    )


def test_resting_box_on_sphere_converges_without_twist_stall(test, device):
    """After the first (impact) step every step of the settling window converges within 3 Newton iterations."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision.value):
            solver = box_on_sphere(device, precision)
            state, control = solver.create_state(dt=1.0 / 120.0), solver.create_control()
            iterations = []
            for _ in range(12):
                solver.step(state, state, control, dt=1.0 / 120.0)
                stats = solver.last_stats
                test.assertTrue(stats.converged, f"{stats.status.value}: {stats.failure_reason}")
                iterations.append(int(stats.nonlinear_iterations))
            test.assertLessEqual(max(iterations[1:]), 3, f"Newton iterations per step: {iterations}")
            z = float(np.asarray(state.joint_q.numpy(), dtype=np.float64)[2])
            test.assertGreater(z, SPHERE_RADIUS + HALF - 1e-3)


def _pool(solver, producer):
    if producer.name == "contact":
        return solver._contact.pool
    if producer.name == "angular_friction":
        return producer.friction.pool
    return producer.contact.pool


def _check_pool_rounding(test, solver, precision):
    """Each pool row adds, per contact, |w f_r| sum_c |f_c| L for the first ``rounding_factors`` factors at the
    contact's rounding length L, summed over contacts; an empty pool adds none. Returns the factor counts of the
    pools holding contacts, by producer."""
    factors = {}
    for producer in solver._problem.interactions:
        pool = _pool(solver, producer)
        records = pool.records
        count = int(records.count.numpy()[0])
        supports = records.support_offsets.numpy()
        offsets = records.factor_offsets.numpy()
        columns = records.factor_columns.numpy()
        values = np.abs(records.factor_values.numpy().astype(np.float64))
        weights = np.abs(records.factor_weights.numpy().astype(np.float64))
        lengths = records.rounding.numpy().astype(np.float64)
        expected = np.zeros(pool.row_count)
        for contact in range(count):
            k = supports[contact + 1] - supports[contact]
            for component in range(pool.rounding_factors):
                begin = offsets[3 * contact + component]
                f = values[begin : begin + k]
                np.add.at(
                    expected,
                    columns[begin : begin + k],
                    weights[3 * contact + component] * f * f.sum() * lengths[contact],
                )
        if not count:
            test.assertEqual(float(np.abs(pool.rounding_magnitude.numpy()).max(initial=0.0)), 0.0, producer.name)
            continue
        factors[producer.name] = pool.rounding_factors
        test.assertGreater(float(expected.max()), 0.0, producer.name)
        tolerance = 1e-12 if precision == SolverMonolithic.Precision.FP64 else 1e-5
        np.testing.assert_allclose(
            pool.rounding_magnitude.numpy().astype(np.float64),
            expected,
            rtol=tolerance,
            atol=tolerance * float(expected.max()),
            err_msg=producer.name,
        )
    return factors


def test_gap_rounding_matches_the_records(test, device):
    """The pool rows of a sphere on a box (shape contact: the gap factor; angular friction: all three factors) and of
    a cable resting on a cable (the gap factor) match a recomputation from the records."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision.value, scene="sphere"):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
            cfg = builder.ShapeConfig(density=0.0, mu=MU, mu_torsional=0.0, mu_rolling=MU_ROLLING)
            builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0), wp.quat_identity()), hx=1.0, hy=1.0, hz=0.05)
            link = builder.add_link(
                xform=wp.transform(wp.vec3(0.3, 0.2, 0.05 + RADIUS - 1e-5), wp.quat_identity()),
                mass=MASS,
                inertia=wp.diag(wp.vec3(INERTIA, INERTIA, INERTIA)),
            )
            builder.add_shape_sphere(link, radius=RADIUS, cfg=cfg)
            builder.add_articulation([builder.add_joint_free(link)])
            solver = SolverMonolithic(
                builder.finalize(device=device),
                contact_stiffness=STIFFNESS,
                friction_velocity_scale=0.001,
                angular_friction_velocity_scale=0.1,
                contact_friction={"source": "model"},
                precision=precision,
            )
            state = solver.create_state(dt=DT)
            solver.step(state, state, solver.create_control(), dt=DT)
            test.assertFalse(solver.last_stats.rolled_back, solver.last_stats.failure_reason)
            test.assertEqual(_check_pool_rounding(test, solver, precision), {"contact": 1, "angular_friction": 3})
        with test.subTest(precision=precision.value, scene="cable"):
            points, chains = strands(count=12, overlap=0.0)
            solver, state = cable_contact_solver(
                points,
                chains,
                fixed=list(chains[0]),
                gravity=(0.0, 0.0, -9.81),
                config={"self": False, "inter": True},
                precision=precision,
                device=device,
            )
            for _ in range(3):
                solver.step(state, state, solver.create_control(), dt=1e-3)
                test.assertFalse(solver.last_stats.rolled_back, solver.last_stats.failure_reason)
            test.assertEqual(_check_pool_rounding(test, solver, precision), {"cable_contact": 1})


class TestMonolithicConvergenceContactRounding(unittest.TestCase):
    pass


for _test in (
    test_pulled_resting_cable_moves,
    test_rolling_sphere_feels_its_rolling_resistance,
    test_gap_rounding_matches_the_records,
    test_resting_box_on_sphere_converges_without_twist_stall,
):
    add_function_test(TestMonolithicConvergenceContactRounding, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
