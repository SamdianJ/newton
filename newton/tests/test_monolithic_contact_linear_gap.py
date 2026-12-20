# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A settled FP32 box stack converges at every step.

Two columns of four 10 g boxes (the 64-box nightly recipe's spacing) on a ground plane. Box-box gaps were read at the
full local point, about 0.02 m, whose FP32 ulp (1.9e-9 m) times the per-sample normal stiffness left the vertical rows
on a ~2e-5 N floor that Newton steps below it could not move. The steps answering it kept a fixed size, and the contact
tangent, which omits the turning of a target-frame contact force with the target body (dF = dtheta_t x F), turned each
of them into ~1e-9 N of lateral imbalance, above the lateral row tolerance (~5e-11 N): the stack stopped at
NONLINEAR_MAX_ITERATIONS at step 149 on CPU (141 on CUDA) once the contact rounding no longer inflated that tolerance.
A plane, and a box within one face region, is linear in the local point, so its gap is now read as the step-start gap
plus the slip along the shared gradient, which rounds at eps |slip| and lets the steps shrink as in FP64.
"""

import unittest

import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices

HALF, MASS, GAP, PITCH, DT, STEPS = 0.02, 0.01, 0.0005, 0.0405, 0.001, 160


def _stack(device, precision):
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    cfg = builder.ShapeConfig(density=0, margin=0, has_particle_collision=False)
    for column, x in enumerate((0.0, PITCH)):
        for layer in range(4):
            z = HALF + GAP + layer * (2 * HALF + GAP)
            body = builder.add_link(
                xform=wp.transform((x, 0.0, z), wp.quat_identity()),
                mass=MASS,
                inertia=wp.diag(wp.vec3(MASS * (2 * HALF) ** 2 / 6)),
                label=f"box_{column}_{layer}",
            )
            builder.add_articulation([builder.add_joint_free(body)])
            builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    builder.add_shape_plane(body=-1, width=0, length=0, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        pcg_mode="production",
        use_cuda_graph=model.device.is_cuda,
        precision=precision,
        publish_policy="strict",
        contact_candidate_capacity=147456,
        contact_factor_capacity=3 * 32768,
    )
    return model, solver


def test_settled_fp32_stack_converges(test, device):
    model, solver = _stack(device, "fp32")
    state, control = solver.create_state(dt=DT), model.control()
    for step in range(1, STEPS + 1):
        solver.step(state, state, control, dt=DT)
        stats = solver.last_stats
        test.assertTrue(stats.converged, f"step {step}: {stats.status} after {stats.nonlinear_iterations} iterations")


class TestMonolithicContactLinearGap(unittest.TestCase):
    pass


add_function_test(
    TestMonolithicContactLinearGap,
    "test_settled_fp32_stack_converges",
    test_settled_fp32_stack_converges,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
