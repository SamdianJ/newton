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
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import cable_contact_solver, strands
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


class TestMonolithicConvergenceContactRounding(unittest.TestCase):
    pass


for _test in (test_pulled_resting_cable_moves, test_rolling_sphere_feels_its_rolling_resistance):
    add_function_test(TestMonolithicConvergenceContactRounding, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
