# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The friction load of a shape-contact sample is its normal load at the step start.

C-IE lags the friction load: within a step it is the sample's penalty load at the step-start point and
does not depend on the iterate. The law used to estimate that load from the current iterate, carrying the
current gap back over the step's slip along the current target gradient. On a flat target that is the
step-start gap. Where the gradient turns within the slip (outside a box edge, on a ball or a capsule) it
is not, and inside the penalty's smoothing band a few tens of micrometres of gap change the load a
hundredfold: a sample passing under the edge of a sliding box held it back with many times the box's
weight for one step (P9f-EDGE-01, the ``stack_slide`` case of the friction benchmark).

The law now reads the gap the same sample had at the step start, as angular friction already did.

Scene (stiffness 5e9 N/m^3, friction 0.33, zero margins, dt 2 ms): a 30 mm box of 0.05 kg slides at
0.3 m/s along +x on a free plate (0.4 x 0.06 x 0.01 m, 0.5 kg) that lies on the ground plane. Both ride
inside the 0.1 mm smoothing band. One sample of the plate's top face, at (-66.7, -20) mm in the plate's
frame, lies on the box's path, 2 mm ahead of the box's leading face. Each such sample carries a 2e-3 m^2
patch of the plate, 1e7 N/m.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact import _geometry_type, _law, _response, _slip_history
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices

PRECISIONS = ("fp64", "fp32")
UNSET = 2147483647
SMOOTHING = 1.0e-4
MU = 0.33
#: Stiffness times area of the hand-built sample [N/m], that of one top-face sample of the scene's plate.
SAMPLE_STIFFNESS = 1.0e7
#: Friction regularization length [m]: a velocity scale of 1e-3 m/s over a 2 ms step.
FALLOFF = 2.0e-6


def penalty_load(gap, stiffness):
    """The C-IE normal load [N] at a gap [m], stated here independently of the solver."""
    u = -gap
    if u >= SMOOTHING:
        return stiffness * u
    if u <= -SMOOTHING:
        return 0.0
    t = (u + SMOOTHING) / (2.0 * SMOOTHING)
    return stiffness * (SMOOTHING * t**3 * (2.0 - t)) * (t * t * (3.0 - 2.0 * t))


def one_sample(device, precision, distance, gradient, slip, *, soft_normal=(0.0, 0.0, -1.0), start=False):
    """One hand-built sample. A step-start record has no rounding magnitudes, as in the contact batch."""
    dtype, vector = (wp.float64, wp.vec3d) if precision == "fp64" else (wp.float32, wp.vec3f)
    geometry = _geometry_type(dtype)()
    for name, value in (
        ("y", [0.0, 0.0, distance]),
        ("slip", slip),
        ("gradient", gradient),
        ("soft_normal", soft_normal),
    ):
        setattr(geometry, name, wp.array([value], dtype=vector, device=device))
    for name in ("gradient_magnitude", "normal_magnitude", "slip_magnitude"):
        setattr(geometry, name, wp.zeros(0 if start else 1, dtype=vector, device=device))
    geometry.distance = wp.array([distance], dtype=dtype, device=device)
    geometry.uncertified = wp.zeros(1, dtype=int, device=device)
    for name in ("orientation", "orientation_magnitude", "orientation_condition"):
        setattr(geometry, name, wp.zeros(1, dtype=dtype, device=device))
    geometry.field_magnitude = wp.zeros(0 if start else 1, dtype=dtype, device=device)
    return geometry, dtype, vector


def law(
    device,
    precision,
    *,
    gap,
    gradient,
    slip,
    start_gap,
    mu=MU,
    direct=3,
    offset=0.0,
    radius=0.0,
    margin=0.0,
    policy=0,
    weight=1.0,
    soft_normal=(0.0, 0.0, -1.0),
    start_uncertified=False,
):
    """Launch the contact law for one hand-built sample.

    The sample is at ``gap`` with the target's ``gradient`` after a ``slip`` from a step start where its gap
    was ``start_gap``. ``direct`` is the batch's mode: 3 and 4 take the gap as the field value minus the
    sample's own ``offset``, 2 as the field value minus ``radius`` and the target's ``margin``. ``policy``
    0 is guard, 1 mask and 2 frozen with the step-start orientation ``weight``. Returns the flags, the local
    residual [N] and the two energies [J].
    """
    shift = radius + margin if direct == 2 else offset
    current, dtype, vector = one_sample(device, precision, gap + shift, gradient, slip, soft_normal=soft_normal)
    # The step start faces the target as the iterate does: the mask is decided there. Its gradient is not the
    # iterate's, so a law reading it for anything else (the slip's plane, the force direction) changes the result.
    start, _, _ = one_sample(
        device, precision, start_gap + shift, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], soft_normal=soft_normal, start=True
    )
    start.orientation = wp.array([weight], dtype=dtype, device=device)
    start.uncertified = wp.array([int(start_uncertified)], dtype=int, device=device)
    flags = wp.array([0, UNSET, 0], dtype=int, device=device)
    ints = wp.zeros(1, dtype=int, device=device)
    energy = wp.zeros((1, 2), dtype=dtype, device=device)
    local_r = wp.zeros(1, dtype=vector, device=device)
    declared = set(_law.overloads)
    wp.launch(
        _law,
        1,
        [
            current,
            start,
            ints,
            wp.array([margin], dtype=dtype, device=device),
            wp.ones(1, dtype=dtype, device=device),
            dtype(radius),
            # Mode 2 divides the stiffness by three, one sample of a face.
            wp.array([SAMPLE_STIFFNESS * (3.0 if direct == 2 else 1.0)], dtype=dtype, device=device),
            dtype(SMOOTHING),
            wp.array([mu], dtype=dtype, device=device),
            dtype(FALLOFF),
            policy,
            flags,
            energy,
            wp.empty(0, dtype=dtype, device=device),
            wp.zeros(1, dtype=vector, device=device),
            wp.zeros(1, dtype=vector, device=device),
            wp.zeros((1, 3), dtype=dtype, device=device),
            local_r,
            wp.zeros((1, 4), dtype=dtype, device=device),
            wp.zeros(1, dtype=int, device=device),
            direct,
            0,
            # Mode 2 does not read the sample's own offset: give it another value than its radius and margin.
            wp.array([7.0e-5 if direct == 2 else offset], dtype=dtype, device=device),
            ints,
            ints,
            wp.empty(0, dtype=vector, device=device),
            wp.array([1], dtype=int, device=device),
            _response(dtype, 1, device),
            wp.zeros((1, 2), dtype=dtype, device=device),
            wp.zeros((1, 2), dtype=dtype, device=device),
            dtype(np.finfo(np.float64 if precision == "fp64" else np.float32).eps),
            wp.empty(0, dtype=wp.uint64, device=device),
            _slip_history(dtype, 0, device),
        ],
        device=device,
    )
    if set(_law.overloads) != declared:
        # A launch outside the overloads declared at import rebuilds the contact module.
        raise AssertionError("_law launched with undeclared types")
    return flags.numpy().tolist(), local_r.numpy()[0].astype(float), energy.numpy()[0].astype(float)


def friction_force(residual, gap, gradient, weight=1.0):
    """The friction part [N] of a local residual: what remains beside the normal force along the gradient."""
    return residual + weight * penalty_load(gap, SAMPLE_STIFFNESS) * np.asarray(gradient, float)


# The measured step: a plate sample 7.6 um outside the trailing edge of the sliding box, where the box's
# distance gradient tilts. The gap carried back along that gradient is 51.7 um; the sample started at 81.0 um.
TILTED = np.array([-0.0887, 0.0, -0.9961]) / np.linalg.norm([-0.0887, 0.0, -0.9961])
GAP, START_GAP = 85.2e-6, 81.0e-6
SLIP = np.array([-334.0e-6, 0.0, -3.9e-6])


def test_friction_load_is_the_step_start_load(test, device):
    """The friction force of a sliding sample is mu times its load at the step-start gap, whatever the
    current gap, the current gradient and the slip along that gradient are."""
    carried = GAP - TILTED @ SLIP
    test.assertAlmostEqual(carried, 51.7e-6, delta=0.2e-6)
    wanted = MU * penalty_load(START_GAP, SAMPLE_STIFFNESS)
    test.assertGreater(MU * penalty_load(carried, SAMPLE_STIFFNESS), 80.0 * wanted)
    tangential = SLIP - (TILTED @ SLIP) * TILTED
    rho = np.linalg.norm(tangential)
    measured = {"gap": GAP, "gradient": TILTED, "slip": SLIP, "start_gap": START_GAP}
    for precision in PRECISIONS:
        tolerance = 1e-10 if precision == "fp64" else 2e-4

        def case(name, precision=precision):
            return test.subTest(precision=precision, case=name)

        with case("measured step"):
            flags, residual, energy = law(device, precision, **measured)
            test.assertEqual(flags, [0, UNSET, 0])
            friction = friction_force(residual, GAP, TILTED)
            np.testing.assert_allclose(friction, wanted * tangential / rho, rtol=tolerance, atol=tolerance * wanted)
            test.assertAlmostEqual(energy[1], wanted * (rho - FALLOFF / 3.0), delta=tolerance * wanted * rho)

        # The same step start, other iterates: the load does not move with the gradient or the slip.
        for gradient, moved in (
            ([0.0, 0.0, -1.0], [-334.0e-6, 0.0, 0.0]),
            ([0.6, 0.0, -0.8], [-100.0e-6, 50.0e-6, 40.0e-6]),
            (TILTED, [-50.0e-6, 0.0, -30.0e-6]),
        ):
            with case(f"other iterate {np.round(gradient, 3).tolist()}"):
                _, residual, _ = law(device, precision, gap=GAP, gradient=gradient, slip=moved, start_gap=START_GAP)
                size = float(np.linalg.norm(friction_force(residual, GAP, gradient)))
                test.assertAlmostEqual(size, wanted, delta=tolerance * wanted)

        with case("comes under load within the step"):
            # Outside the smoothing band at the step start: no friction in this step.
            entering = {"gap": 65.3e-6, "gradient": [0.316, 0.0, -0.949], "slip": [270.0e-6, 0.0, 5.0e-6]}
            flags, residual, energy = law(device, precision, **entering, start_gap=1.5e-4)
            test.assertEqual(flags, [0, UNSET, 0])
            np.testing.assert_allclose(friction_force(residual, 65.3e-6, entering["gradient"]), 0.0, atol=tolerance)
            test.assertEqual(energy[1], 0.0)

        with case("leaves the band within the step"):
            # It keeps the friction of its step-start load.
            _, residual, _ = law(
                device, precision, gap=1.2e-4, gradient=[-0.6, 0.0, -0.8], slip=[-300.0e-6, 0.0, 0.0], start_gap=60.0e-6
            )
            kept = MU * penalty_load(60.0e-6, SAMPLE_STIFFNESS)
            test.assertAlmostEqual(float(np.linalg.norm(residual)), kept, delta=tolerance * kept)

        with case("flat target"):
            # The gap carried back along the gradient of a flat target is the step-start gap: this case reads
            # the same under either definition.
            flat, moved = [0.0, 0.0, -1.0], np.array([-334.0e-6, 0.0, 12.0e-6])
            _, residual, _ = law(device, precision, gap=58.0e-6, gradient=flat, slip=moved, start_gap=70.0e-6)
            same = MU * penalty_load(70.0e-6, SAMPLE_STIFFNESS)
            size = float(np.linalg.norm(friction_force(residual, 58.0e-6, flat)))
            test.assertAlmostEqual(size, same, delta=tolerance * same)

        with case("no friction"):
            _, residual, energy = law(device, precision, **measured, mu=0.0)
            np.testing.assert_allclose(friction_force(residual, GAP, TILTED), 0.0, atol=tolerance * wanted)
            test.assertEqual(energy[1], 0.0)

        # The step-start gap takes the offsets the current gap takes, in each of the batch's three modes.
        offsets = 5e-4 if precision == "fp32" else tolerance
        for name, options in (
            ("actor sample with an offset", {"direct": 3, "offset": 1.0e-3}),
            (
                "material sample with an offset",
                {"direct": 4, "offset": 2.0e-4, "policy": 1, "soft_normal": (0.0, 0.0, 1.0)},
            ),
            ("tet surface sample", {"direct": 2, "radius": 2.0e-4, "margin": 1.0e-3}),
        ):
            with case(name):
                flags, residual, _ = law(device, precision, **measured, **options)
                test.assertEqual(flags, [0, UNSET, 0])
                size = float(np.linalg.norm(friction_force(residual, GAP, TILTED)))
                test.assertAlmostEqual(size, wanted, delta=offsets * wanted)

        with case("mask"):
            # A sample facing the target is kept whole; one facing away is left out whole.
            _, residual, _ = law(device, precision, **measured, policy=1, soft_normal=(0.0, 0.0, 1.0))
            size = float(np.linalg.norm(friction_force(residual, GAP, TILTED)))
            test.assertAlmostEqual(size, wanted, delta=tolerance * wanted)
            _, residual, energy = law(device, precision, **measured, policy=1)
            np.testing.assert_array_equal(residual, 0.0)
            np.testing.assert_array_equal(energy, 0.0)

        with case("frozen"):
            # The stored orientation weight scales the same step-start load.
            flags, residual, energy = law(device, precision, **measured, policy=2, weight=0.5)
            test.assertEqual(flags, [0, UNSET, 0])
            friction = friction_force(residual, GAP, TILTED, weight=0.5)
            np.testing.assert_allclose(
                friction, 0.5 * wanted * tangential / rho, rtol=tolerance, atol=tolerance * wanted
            )
            test.assertAlmostEqual(energy[1], 0.5 * wanted * (rho - FALLOFF / 3.0), delta=tolerance * wanted * rho)

        with case("uncertified step start"):
            # A step-start field value outside its certified domain may not carry friction load. Where it
            # carries none the sample is fine, whatever the current iterate would have suggested.
            flags, _, _ = law(device, precision, **measured, start_uncertified=True)
            test.assertEqual(flags, [5, 0, 1 << 5])
            flags, residual, _ = law(
                device, precision, gap=GAP, gradient=TILTED, slip=SLIP, start_gap=1.5e-4, start_uncertified=True
            )
            test.assertEqual(flags, [0, UNSET, 0])
            np.testing.assert_allclose(friction_force(residual, GAP, TILTED), 0.0, atol=tolerance * wanted)


def rest_gap(force, stiffness):
    """The gap [m] at which one sample of the given stiffness [N/m] carries ``force`` [N]."""
    low, high = 0.0, SMOOTHING
    for _ in range(80):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if penalty_load(middle, stiffness) > force else (low, middle)
    return 0.5 * (low + high)


PLATE_HALF = (0.2, 0.03, 0.005)
BOX_HALF = 0.015
PLATE_MASS, BOX_MASS = 0.5, 0.05
STIFFNESS = 5.0e9
SPEED = 0.3
DT = 2.0e-3
GRAVITY = 9.81


def box_on_plate(device, precision):
    """The box 2 mm before the plate's top-face sample at (-66.7, -20) mm, both at their resting gaps."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))

    def cfg(density):
        return builder.ShapeConfig(density=density, margin=0.0, has_particle_collision=False)

    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=cfg(0.0))
    # Six samples of the plate's bottom face carry both bodies. Six of the box's bottom face carry the box,
    # at half weight because the two bodies sample each other.
    plate_gap = rest_gap((PLATE_MASS + BOX_MASS) * GRAVITY / 6.0, STIFFNESS * 4.0 * PLATE_HALF[0] * PLATE_HALF[1] / 6.0)
    box_gap = rest_gap(BOX_MASS * GRAVITY / 6.0, STIFFNESS * 4.0 * BOX_HALF * BOX_HALF / 6.0 / 2.0)

    def free(position, half, mass, velocity=(0.0, 0.0, 0.0)):
        pose = wp.transform(wp.vec3(*position), wp.quat_identity())
        body = builder.add_link(xform=pose)
        joint = builder.add_joint_free(body, parent_xform=pose)
        builder.add_articulation([joint])
        builder.add_shape_box(
            body, hx=half[0], hy=half[1], hz=half[2], cfg=cfg(mass / (8.0 * half[0] * half[1] * half[2]))
        )
        start = builder.joint_qd_start[joint]
        builder.joint_qd[start : start + 3] = velocity

    free((0.0, 0.0, plate_gap + PLATE_HALF[2]), PLATE_HALF, PLATE_MASS)
    sample_x = -PLATE_HALF[0] / 3.0
    free(
        (sample_x - 2.0e-3 - BOX_HALF, -0.01, plate_gap + 2.0 * PLATE_HALF[2] + box_gap + BOX_HALF),
        (BOX_HALF,) * 3,
        BOX_MASS,
        (SPEED, 0.0, 0.0),
    )
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        precision=precision,
        contact_stiffness=STIFFNESS,
        friction_coefficient=MU,
        friction_velocity_scale=1.0e-3,
        publish_policy="last_accepted",
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
    )
    test_options = {"alignment_policy": solver._contact.alignment_policy}
    assert test_options == {"alignment_policy": "guard"}
    return solver, sample_x


def test_box_sliding_over_a_plate_sample_keeps_coulomb_friction(test, device):
    """A box sliding on a plate decelerates at mu g while a sample of the plate comes under its leading
    edge: every step converges and no step brakes it harder than the edge's own normal force explains."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, sample_x = box_on_plate(device, precision)
            state, control = solver.create_state(dt=DT), solver.create_control()
            h = state._monolithic_coupled
            speeds, converged, lead = [SPEED], [], []
            for _ in range(12):
                solver.step(state, state, control, dt=DT)
                stats = solver.last_stats
                test.assertFalse(stats.rolled_back, stats.failure_reason)
                converged.append(bool(stats.converged))
                speeds.append(float(h.rigid_v_com.numpy()[1][0]))
                lead.append(float(h.rigid_com.numpy()[1][0]) + BOX_HALF - sample_x)
            # The premise: the leading face passes the sample within the window.
            test.assertLess(lead[0], 0.0)
            test.assertGreater(lead[-1], 2.0e-3)
            deceleration = -np.diff(speeds) / DT
            test.assertTrue(all(converged), converged)
            test.assertAlmostEqual(float(deceleration.mean()) / (MU * GRAVITY), 1.0, delta=0.02)
            test.assertLess(float(deceleration.max()), 1.3 * MU * GRAVITY, deceleration)


class TestMonolithicContactFrictionLoad(unittest.TestCase):
    pass


for _test in (
    test_friction_load_is_the_step_start_load,
    test_box_sliding_over_a_plate_sample_keeps_coulomb_friction,
):
    add_function_test(TestMonolithicContactFrictionLoad, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
