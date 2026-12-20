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
from typing import Any

import numpy as np
import warp as wp

import newton
from newton._src.geometry.sdf_texture import TextureSDFData
from newton._src.geometry.types import GeoType
from newton._src.solvers.monolithic.contact_geometry import _linear_gap, _shape64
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


@wp.kernel
def _gaps(
    geo: int,
    scale: Any,
    starts: wp.array[Any],
    slips: wp.array[Any],
    table: wp.array[TextureSDFData],
    start_gaps: wp.array[Any],
    full: wp.array[Any],
    linear: wp.array[Any],
    gradients: wp.array[Any],
):
    i = wp.tid()
    start_value, _start_gradient = _shape64(geo, scale, starts[i], 0, table)
    point = starts[i] + slips[i]
    value, gradient = _shape64(geo, scale, point, 0, table)
    start_gaps[i] = start_value
    full[i] = value
    gradients[i] = gradient
    linear[i] = _linear_gap(geo, scale, starts[i], slips[i], value, gradient, 0, table)


SCALE = (0.05, 0.03, 0.02)
# (name, step-start local point, slip, whether the gap reads the step-start gap and the slip)
CASES = (
    ("exterior face", (0.01, 0.005, 0.0201), (1e-4, -2e-4, -3e-5), True),
    ("exterior to interior, same face", (0.01, 0.005, 0.0201), (0.0, 0.0, -2e-4), True),
    ("interior, nearest face", (0.0, 0.0, 0.0195), (2e-4, 1e-4, 1e-4), True),
    ("negative side", (0.01, -0.0298, 0.0), (0.0, -3e-4, 1e-4), True),
    ("slip below the point's rounding", (0.01, 0.005, 0.0201), (0.0, 0.0, 1e-10), True),
    ("interior, side changes", (0.0, 0.0, 1e-4), (0.0, 0.0, -2e-4), False),
    ("interior, nearest face changes", (0.0, 0.0195, 0.0), (0.0, -0.0145, 0.0), False),
    ("face into an edge region", (0.0, 0.0299, 0.0201), (0.0, 2e-4, 0.0), False),
    ("edge region", (0.0, 0.0301, 0.0201), (1e-4, 1e-5, -1e-5), False),
    ("corner region", (0.0501, 0.0301, 0.0201), (-1e-5, 1e-5, 1e-5), False),
)


def test_linear_gap_reads_the_slip_within_a_face_region(test, device):
    """Within one face region of a (non-cubic) box the gap is the step-start gap plus the slip along the shared unit
    axis, bitwise; on every change of face, side or region, and on other shapes, it is the full evaluation, bitwise. A
    slip below the rounding of the local point still moves the gap, which the full evaluation cannot."""
    table = wp.empty(0, dtype=TextureSDFData, device=device)
    for precision, scalar, vector in (("fp64", wp.float64, wp.vec3d), ("fp32", wp.float32, wp.vec3f)):
        native = np.float64 if precision == "fp64" else np.float32
        starts = wp.array([c[1] for c in CASES], dtype=vector, device=device)
        slips = wp.array([c[2] for c in CASES], dtype=vector, device=device)
        outputs = [wp.zeros(len(CASES), dtype=scalar, device=device) for _ in range(3)]
        gradients = wp.zeros(len(CASES), dtype=vector, device=device)
        for geo in (GeoType.BOX, GeoType.PLANE, GeoType.SPHERE):
            wp.launch(
                _gaps,
                len(CASES),
                [int(geo), vector(*SCALE), starts, slips, table, *outputs, gradients],
                device=device,
            )
            start, full, linear = (a.numpy() for a in outputs)
            g = gradients.numpy()
            for i, (name, _start, slip, reads_slip) in enumerate(CASES):
                with test.subTest(precision=precision, shape=GeoType(geo).name, case=name):
                    if geo == GeoType.BOX and reads_slip:
                        expected = native(start[i]) + native(g[i] @ np.asarray(slip, dtype=native))
                        test.assertEqual(linear[i], expected)
                        # It agrees with the full evaluation to the rounding of the local point.
                        size = float(np.abs(np.asarray(_start) + np.asarray(slip)).max())
                        test.assertLessEqual(abs(float(linear[i]) - float(full[i])), 4 * np.finfo(native).eps * size)
                    else:
                        test.assertEqual(linear[i], full[i])
        if precision == "fp32":
            below = [c[0] for c in CASES].index("slip below the point's rounding")
            wp.launch(
                _gaps,
                len(CASES),
                [int(GeoType.BOX), vector(*SCALE), starts, slips, table, *outputs, gradients],
                device=device,
            )
            start, full, linear = (a.numpy() for a in outputs)
            test.assertEqual(full[below], start[below])
            test.assertAlmostEqual(float(linear[below]) - float(start[below]), 1e-10, delta=1e-11)


class TestMonolithicContactLinearGap(unittest.TestCase):
    pass


add_function_test(
    TestMonolithicContactLinearGap,
    "test_linear_gap_reads_the_slip_within_a_face_region",
    test_linear_gap_reads_the_slip_within_a_face_region,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicContactLinearGap,
    "test_settled_fp32_stack_converges",
    test_settled_fp32_stack_converges,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
