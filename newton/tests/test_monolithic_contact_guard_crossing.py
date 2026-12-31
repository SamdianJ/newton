# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``guard`` alignment policy rejects a crossing, not a lateral contact.

A penetrating sample whose own normal and the target's distance gradient have a positive dot product
used to be invalid geometry whatever the size of that product. Such samples are ordinary next to an edge:
beside an interior medial plane of a box target the nearest face turns to the side face, and on the wall
next to an indenting edge the target's gradient leans toward the wall's normal. Rejecting them stopped
rigid scenes for good (S003-F5, RIGID-FREEZE-01): every trial across the medial plane was refused, the
step restarted from its start, accepted no trial and rolled back, and the next step did the same.

The guard now rejects a penetrating sample only when the unit dot product exceeds ``GUARD_ALIGNMENT``
(0.55): the nearest target surface faces within 57 degrees of the sample's own direction. The contact law
of every accepted sample is unchanged. The threshold is below 1/sqrt(3) = 0.577, so a box corner pushed
past the mid-plane of a thin target, each of whose faces meets the far side at that product, is still a
crossing. The guard is no continuous collision check: a body that travels more than half a target's
thickness in one step can pass it without being seen inside
(``test_one_step_through_a_thin_plate_is_not_caught``).

Scenes (stiffness 1e7 N/m^3, friction 0.5, 20 Newton iterations, ``current_iterate``, zero margins):

- box pair: a 40 mm half-extent box, yawed 20 degrees and offset 10 mm, reaches a 50 mm half-extent box
  at 1 m/s; one top-face sample of the lower box lies 0.7 mm inside the upper box's side face;
- ball: a 40 mm ball at its resting depth on a static box, 4 mm from the box's end edge, sliding off it;
- capsule: a box edge dropped across a lying capsule;
- round targets: a finely sampled box pressed flat onto a ball or a lying capsule, one side face a
  chosen distance beyond the round body's centre line;
- thin plate: a 40 or 60 mm box with a 3 mm face grid reaching a static plate 2 to 4 mm thick at 1 m/s
  (2 mm per step), corner down or face down;
- soft cube: a 40 mm tet cube (6x6x6 cells, E = 10 kPa) reaching the ground plane at 1.28 m/s with
  dt = 1 ms, whose second prediction leaves side-face samples under the plane with normals tilted
  slightly up (the tet surface samples' own guard path, P9e-GND-01).
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact import _geometry_type, _law, _response, _slip_history, _validate_start
from newton._src.solvers.monolithic.contact_batch import _ContactBatch
from newton.examples.softbody.monolithic_soft_cube import generate_cube
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices

PRECISIONS = ("fp64", "fp32")
UNSET = 2147483647
#: The guard's threshold on the unit dot product, stated here independently of the solver.
GUARD_ALIGNMENT = 0.55
#: Particle radius [m] of the soft cube, the offset of its surface samples' gap.
CUBE_RADIUS = 2e-4


def _builder():
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=_cfg(builder, 0.0))
    return builder


def _cfg(builder, density=1000.0):
    return builder.ShapeConfig(density=density, margin=0.0, has_particle_collision=False)


def _free(builder, pos, quat, add, velocity=(0.0, 0.0, 0.0)):
    pose = wp.transform(wp.vec3(*pos), wp.quat(*quat))
    body = builder.add_link(xform=pose)
    joint = builder.add_joint_free(body, parent_xform=pose)
    builder.add_articulation([joint])
    add(body)
    start = builder.joint_qd_start[joint]
    builder.joint_qd[start : start + 3] = velocity
    return body


def _axis(axis, degrees):
    half = np.deg2rad(degrees) / 2
    return (*(np.asarray(axis, float) * np.sin(half)), np.cos(half))


def _solver(builder, device, precision, **options):
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        precision=precision,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        friction_velocity_scale=0.01,
        publish_policy="current_iterate",
        newton_max_iterations=20,
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
        **options,
    )
    test_options = {"alignment_policy": solver._contact.alignment_policy}
    assert test_options == {"alignment_policy": "guard"}
    return solver


def _times(first, second):
    """The quaternion (xyzw) of rotation ``second`` followed by rotation ``first``."""
    x1, y1, z1, w1 = first
    x2, y2, z2, w2 = second
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def box_pair(device, precision, *, upper_z=0.142, speed=1.0, prismatic=False, tilt=0.0):
    """The offset pair; by default the upper box is 2 mm above the lower one and moving down. ``tilt``
    [rad] turns the free upper box about its own x axis before its yaw."""
    builder = _builder()
    _free(
        builder,
        (0.0, 0.0, 0.05),
        (0, 0, 0, 1),
        lambda b: builder.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05, cfg=_cfg(builder)),
    )
    pose = (0.01, 0.0, upper_z)
    if prismatic:
        xform = wp.transform(wp.vec3(*pose), wp.quat(*_axis((0, 0, 1), 20.0)))
        link = builder.add_link(xform=xform)
        joint = builder.add_joint_prismatic(
            -1, link, axis=(0.0, 0.0, 1.0), parent_xform=xform, limit_ke=0.0, limit_kd=0.0
        )
        builder.add_articulation([joint])
        builder.add_shape_box(link, hx=0.04, hy=0.04, hz=0.04, cfg=_cfg(builder))
        builder.joint_qd[builder.joint_qd_start[joint]] = -speed
    else:
        _free(
            builder,
            pose,
            _times(_axis((0, 0, 1), 20.0), _axis((1, 0, 0), np.rad2deg(tilt))),
            lambda b: builder.add_shape_box(b, hx=0.04, hy=0.04, hz=0.04, cfg=_cfg(builder)),
            (0.0, 0.0, -speed),
        )
    return _solver(builder, device, precision)


def ball_on_table(device, precision):
    builder = _builder()
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()),
        hx=0.1,
        hy=0.1,
        hz=0.02,
        cfg=_cfg(builder, 0.0),
    )
    # Resting depth of this ball under its weight: sqrt(m g / (pi R k)) = 1.4467 mm.
    _free(
        builder,
        (0.096, 0.0, 0.22 + 0.04 - 1.4467e-3),
        (0, 0, 0, 1),
        lambda b: builder.add_shape_sphere(b, radius=0.04, cfg=_cfg(builder)),
        (0.5, 0.0, 0.0),
    )
    return _solver(builder, device, precision)


def edge_on_capsule(device, precision):
    builder = _builder()
    lying = (0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5))
    _free(
        builder,
        (0.0, 0.0, 0.025),
        lying,
        lambda b: builder.add_shape_capsule(b, radius=0.025, half_height=0.06, cfg=_cfg(builder)),
    )
    # One edge down (45 degrees about x), yawed 12 degrees, 1 mm above the capsule and 6 mm off its axis.
    x1, y1, z1, w1 = _axis((0, 0, 1), 12.0)
    x2, y2, z2, w2 = _axis((1, 0, 0), 45.0)
    quat = (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )
    _free(
        builder,
        (0.0, 0.006, 0.05 + 0.03 * np.sqrt(2.0) + 0.001),
        quat,
        lambda b: builder.add_shape_box(b, hx=0.03, hy=0.03, hz=0.03, cfg=_cfg(builder)),
    )
    return _solver(builder, device, precision)


def box_on_round(device, precision, target, fraction):
    """A box with a 4 mm face grid pressed flat into a ball or a capsule lying along y. The box's +x face
    is ``fraction`` of the radius beyond the round body's centre line and its bottom edge 3 mm inside the
    round surface there, so wall samples above that edge are inside the round target, whose radial
    gradient at them leans toward the wall's normal by about ``fraction``."""
    builder = _builder()
    radius = 0.04 if target == "sphere" else 0.025
    offset = fraction * radius
    depth = radius * (1.0 - np.sqrt(1.0 - fraction * fraction)) + 0.003
    if target == "sphere":
        _free(
            builder,
            (0.0, 0.0, radius),
            (0, 0, 0, 1),
            lambda b: builder.add_shape_sphere(b, radius=radius, cfg=_cfg(builder)),
        )
    else:
        # Lying along y. Its own surface samples have facets at exactly 60 degrees to the box's wall, a unit
        # dot product of 0.5 +- one rounding: lateral samples under this threshold.
        lying = _axis((1, 0, 0), 90.0)
        _free(
            builder,
            (0.0, 0.0, radius),
            lying,
            lambda b: builder.add_shape_capsule(b, radius=radius, half_height=0.06, cfg=_cfg(builder)),
        )
    _free(
        builder,
        (offset - 0.03, 0.0, 2 * radius - depth + 0.03),
        (0, 0, 0, 1),
        lambda b: builder.add_shape_box(b, hx=0.03, hy=0.03, hz=0.03, cfg=_cfg(builder)),
    )
    return _solver(builder, device, precision, box_sample_spacing=0.004)


def box_over_plate(device, precision, *, corner, thickness, gap, speed=0.0, half=0.03, spacing=0.003, density=1000.0):
    """A box over a static plate whose top face is the plane z = 0.2 m: corner down, each of its three
    lower faces at a unit dot product of 1/sqrt(3) = 0.577 with the gradient of the plate's far face, or
    face down. Its lowest point is ``gap`` above the plate's top face and it moves down at ``speed``.
    Returns the solver and the height of the box's centre over its lowest point."""
    builder = _builder()
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.2 - thickness / 2), wp.quat_identity()),
        hx=0.05,
        hy=0.05,
        hz=thickness / 2,
        cfg=_cfg(builder, 0.0),
    )
    if corner:
        # The body diagonal (1, 1, 1) turned onto -z. A free joint's linear rate is in its own frame.
        axis = np.cross([1.0, 1.0, 1.0], [0.0, 0.0, -1.0])
        quat = _axis(axis / np.linalg.norm(axis), np.degrees(np.arccos(-1.0 / np.sqrt(3.0))))
        reach, velocity = half * np.sqrt(3.0), (speed / np.sqrt(3.0),) * 3
    else:
        quat, reach, velocity = (0, 0, 0, 1), half, (0.0, 0.0, -speed)
    _free(
        builder,
        (0.0, 0.0, 0.2 + gap + reach),
        quat,
        lambda b: builder.add_shape_box(b, hx=half, hy=half, hz=half, cfg=_cfg(builder, density)),
        velocity,
    )
    return _solver(builder, device, precision, box_sample_spacing=spacing), reach


def tilted_box_on_edge(device, precision, degrees, *, gap=-0.002, inset=0.001, spacing=0.004):
    """A 60 mm box turned ``degrees`` about x over a 100 mm box resting on the ground: the upper box's lowest
    edge is ``inset`` inside the lower box's +y top edge and ``-gap`` below its top face. The upper box's
    bottom face, outward normal (0, sin a, -cos a), reaches over that edge; its samples inside the lower box
    next to the +y side face see that side face nearest, at a unit dot product of sin a."""
    builder = _builder()
    _free(
        builder,
        (0.0, 0.0, 0.05),
        (0, 0, 0, 1),
        lambda b: builder.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05, cfg=_cfg(builder)),
    )
    quat = _axis((1, 0, 0), degrees)
    corners = np.array(np.meshgrid(*[[-0.03, 0.03]] * 3)).reshape(3, -1).T @ rotations(np.array([quat]))[0].T
    lowest = corners[np.argmin(corners[:, 2])]
    center = np.array([0.0, 0.05 - inset, 0.1 + gap]) - [0.0, lowest[1], lowest[2]]
    _free(
        builder,
        tuple(center),
        quat,
        lambda b: builder.add_shape_box(b, hx=0.03, hy=0.03, hz=0.03, cfg=_cfg(builder)),
    )
    return _solver(builder, device, precision, box_sample_spacing=spacing)


def fall_onto_plate(solver, reach, steps):
    """Step in place. Returns per step whether it rolled back, its failure reason, how far the box's
    lowest point is below the plate's top face [m] and whether it converged."""
    state, control = solver.create_state(dt=2e-3), solver.create_control()
    rows = []
    for _ in range(steps):
        solver.step(state, state, control, dt=2e-3)
        stats = solver.last_stats
        below = 0.2 - (float(state._monolithic_coupled.rigid_com.numpy()[0][2]) - reach)
        rows.append((bool(stats.rolled_back), stats.failure_reason or "", below, bool(stats.converged)))
    return rows


def sunk_boxes(device, precision):
    """The upper box sunk through the lower box's top face until its own top face is 5 mm above it."""
    builder = _builder()
    for half, z in ((0.05, 0.05), (0.04, 0.065)):
        _free(
            builder,
            (0.0, 0.0, z),
            (0, 0, 0, 1),
            lambda b, h=half: builder.add_shape_box(b, hx=h, hy=h, hz=h, cfg=_cfg(builder)),
        )
    return _solver(builder, device, precision)


def start_geometry(solver, state):
    """Step-start flags of a batch holding every sample, each penetrating sample's unit dot product
    (``-inf`` for the others) and the target-local gradients."""
    batch = getattr(solver, "_test_batch", None)
    if batch is None:
        batch = solver._test_batch = _ContactBatch(solver._contact, batch_capacity=solver._contact.count, capacity=None)
    k, h = solver._kinematics, state._monolithic_coupled
    k.evaluate(k.gather_q(state))
    batch.begin_step(
        state.particle_q, k.poses, k.com, k.jt, k.jw, rigid_com=h.rigid_com, rigid_rotation=h.rigid_rotation
    )
    count = solver._contact.count
    gradient = batch.start.gradient.numpy()[:count].astype(float)
    normal = batch.start.soft_normal.numpy()[:count].astype(float)
    gap = batch.start.distance.numpy()[:count].astype(float) - batch.samples.gaps.numpy()[:count].astype(float)
    length = np.linalg.norm(gradient, axis=1)
    dot = np.sum(normal * gradient, axis=1) / np.where(length > 0, length, 1.0)
    return batch.start_flags.numpy().tolist(), np.where(gap < 0, dot, -np.inf), gradient


def lateral(dot):
    """Penetrating samples the old sign test rejected and the guard accepts."""
    return (dot > 0) & (dot <= GUARD_ALIGNMENT)


def run(test, solver, steps, dt):
    """Step in place; every step must publish. Returns the per-step Stats and whether a published
    state held a lateral sample."""
    state, control = solver.create_state(dt=dt), solver.create_control()
    stats, seen = [], False
    for index in range(steps):
        solver.step(state, state, control, dt=dt)
        stats.append(solver.last_stats)
        test.assertFalse(stats[-1].rolled_back, f"step {index + 1}: {stats[-1].failure_reason}")
        flags, dot, _ = start_geometry(solver, state)
        test.assertEqual(flags, [0, UNSET, 0], f"step {index + 1}")
        seen = seen or bool(lateral(dot).any())
    return state, stats, seen


def rotations(q):
    x, y, z, w = (q[:, i] for i in range(4))
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def box_overlap(state):
    """Overlap depth [m] of the 50 mm and 40 mm boxes by separating axes, independent of the sampler."""
    h = state._monolithic_coupled
    p, r = h.rigid_com.numpy().astype(float), rotations(h.rigid_rotation.numpy().astype(float))
    a, b = r[0], r[1]
    axes = np.vstack((a.T, b.T, np.cross(a.T[:, None], b.T[None]).reshape(9, 3)))
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-12]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    extent = 0.05 * np.abs(axes @ a).sum(axis=1) + 0.04 * np.abs(axes @ b).sum(axis=1)
    return float(np.min(extent - np.abs(axes @ (p[0] - p[1]))))


def test_lateral_sample_beside_a_box_edge_is_accepted(test, device):
    """A top-face sample of the lower box 0.7 mm inside the upper box's side face: once the upper box's
    bottom face is deeper than that, the nearest face is the side face and the dot product is a few
    thousandths, of either sign. Both signs are valid step starts."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = box_pair(device, precision)
            state = solver.create_state(dt=2e-3)
            h = state._monolithic_coupled
            com, rotation = h.rigid_com.numpy().copy(), h.rigid_rotation.numpy().copy()
            yaw = np.array(_axis((0, 0, 1), 20.0))
            seen = set()
            for tilt in (-1e-3, 1e-3):
                # The upper box 1 mm into the lower one, tilted about its own x axis by 1 mrad.
                x1, y1, z1, w1 = yaw
                x2, y2, z2, w2 = _axis((1, 0, 0), np.rad2deg(tilt))
                rotation[1] = (
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                )
                com[1] = (0.01, 0.0, 0.1 - 0.001 + 0.04)
                h.rigid_com.assign(com)
                h.rigid_rotation.assign(rotation)
                flags, dot, gradient = start_geometry(solver, state)
                side = np.flatnonzero(np.isfinite(dot) & (np.abs(dot) < 0.01))
                test.assertGreater(side.size, 0, "no sample beside the side face")
                # The premise: those samples see a side face of the upper box, not its bottom face.
                test.assertTrue(np.all(np.abs(gradient[side, 2]) < 0.01), gradient[side])
                seen.add(bool((dot[side] > 0).any()))
                test.assertEqual(flags, [0, UNSET, 0], f"tilt {tilt}: dot {dot[side]}")
            test.assertEqual(seen, {False, True}, "both signs of the dot product must occur")


def test_crossing_threshold_on_round_targets(test, device):
    """A wall sample inside a ball or a capsule has a unit dot product of about offset / radius: the
    guard accepts it up to ``GUARD_ALIGNMENT`` and rejects it above."""
    for precision in PRECISIONS:
        for target in ("sphere", "capsule"):
            with test.subTest(precision=precision, target=target):
                outcomes = set()
                for fraction in (0.2, 0.35, 0.5, 0.6, 0.75):
                    solver = box_on_round(device, precision, target, fraction)
                    flags, dot, _ = start_geometry(solver, solver.create_state(dt=2e-3))
                    largest = float(dot.max())
                    test.assertGreater(largest, 0.5 * fraction, f"offset fraction {fraction}: no wall sample")
                    # Keep every penetrating sample clear of the threshold: the kernel compares in the
                    # solver's precision, this test in double. FP32 rounds these products at about 1e-7.
                    clearance = np.abs(dot[np.isfinite(dot)] - GUARD_ALIGNMENT).min()
                    test.assertGreater(float(clearance), 1e-4, f"offset fraction {fraction}")
                    crossing = np.flatnonzero(dot > GUARD_ALIGNMENT)
                    if crossing.size:
                        test.assertEqual(flags, [2, int(crossing[0]), 1 << 2], f"offset fraction {fraction}")
                    else:
                        test.assertEqual(flags, [0, UNSET, 0], f"offset fraction {fraction}: dot {largest}")
                    outcomes.add((bool(crossing.size), bool(lateral(dot).any())))
                # Accepted states with lateral samples and rejected ones both occur.
                test.assertIn((False, True), outcomes)
                test.assertTrue(any(rejected for rejected, _ in outcomes), outcomes)


def test_clear_crossing_is_rejected_and_rolled_back(test, device):
    """Samples nearest a face that looks their own way (unit dot 1) are still invalid: the step rolls
    back without a trial and leaves the state untouched."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = sunk_boxes(device, precision)
            state, control = solver.create_state(dt=2e-3), solver.create_control()
            flags, dot, _ = start_geometry(solver, state)
            test.assertEqual(flags[0], 2)
            test.assertGreater(float(dot.max()), 0.99)
            h = state._monolithic_coupled
            names = ("rigid_com", "rigid_rotation", "rigid_v_com", "rigid_omega")
            before = [getattr(h, name).numpy().copy() for name in names] + [state.joint_q.numpy().copy()]
            solver.step(state, state, control, dt=2e-3)
            stats = solver.last_stats
            test.assertTrue(stats.rolled_back)
            test.assertIn("Invalid contact geometry", stats.failure_reason)
            test.assertEqual(stats.line_search_iterations, 0)
            after = [getattr(h, name).numpy() for name in names] + [state.joint_q.numpy()]
            for old, new in zip(before, after, strict=True):
                np.testing.assert_array_equal(old, new)


def test_box_corner_past_a_thin_plate_is_rejected(test, device):
    """A box corner past the mid-plane of a thin plate is a crossing: its three lower faces make a unit dot
    product of 1/sqrt(3) with the gradient of the plate's far face, above the threshold. Such a state is
    an invalid step start, and a box arriving corner first is rolled back, not published through the
    plate. The face grid must be fine for the plate: the sample nearest the corner is its spacing over
    2 sqrt(3) above the vertex, 0.6 mm for the 2 mm grid and 0.9 mm for the 3 mm grid, on a plate 4 mm
    thick."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            # Step starts on a 4 mm plate: the corner 1.5 mm below the top face, short of the mid-plane, and
            # 3.5 mm below it, where samples of the three faces are nearest the far face.
            deep = {"corner": True, "thickness": 0.004, "half": 0.02, "spacing": 0.002}
            solver, _ = box_over_plate(device, precision, gap=-0.0015, **deep)
            flags, dot, gradient = start_geometry(solver, solver.create_state(dt=2e-3))
            inside = np.isfinite(dot)
            test.assertGreater(int(inside.sum()), 0)
            test.assertLess(float(dot[inside].max()), 0.0)
            test.assertEqual(flags, [0, UNSET, 0])
            solver, _ = box_over_plate(device, precision, gap=-0.0035, **deep)
            flags, dot, gradient = start_geometry(solver, solver.create_state(dt=2e-3))
            crossing = np.flatnonzero(dot > 0.0)
            test.assertGreater(crossing.size, 0)
            test.assertTrue(np.all(gradient[crossing, 2] < -0.99), gradient[crossing])
            np.testing.assert_allclose(dot[crossing], 1.0 / np.sqrt(3.0), atol=1e-6)
            test.assertEqual(flags, [2, int(crossing[0]), 1 << 2])

            # Arriving at 1 m/s, 2 mm per step, the corner would be past the far face in the third step.
            # Which step first rolls back depends on the line search; that one does, and for the guard's
            # reason, is the point.
            solver, reach = box_over_plate(
                device, precision, corner=True, thickness=0.004, gap=5e-4, speed=1.0, half=0.02
            )
            rows = fall_onto_plate(solver, reach, 4)
            test.assertFalse(rows[0][0], rows)
            refused = [row[1] for row in rows if row[0]]
            test.assertGreater(len(refused), 0, rows)
            test.assertTrue(all("Invalid contact geometry" in reason for reason in refused), refused)
            test.assertTrue(all(0.0 < row[2] < 0.004 for row in rows), rows)


def test_one_step_through_a_thin_plate_is_not_caught(test, device):
    """A known limit, recorded here so that a change to it is noticed: the guard sees states, not paths.

    The guard rejects a sample only between a target's mid-plane and its far face. A box arrives face
    down at 1 m/s, 2 mm per step, on a plate 2 mm thick. The first step ends with its bottom face inside
    the plate, short of the mid-plane; the second ends with that face beyond the far face. Every step
    converges and nothing reports the passage. (The sign test on any positive product stopped this scene
    inside the plate: measured on the trunk, not asserted here.) A plate 4 mm thick holds this box.

    A plate thicker than the travel per step is not enough: the same box eight times as dense passes
    through a plate 3 mm thick in the same way. What the travel must stay under is half the thickness.
    """
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            for thickness, density in ((0.002, 1000.0), (0.003, 8000.0)):
                solver, reach = box_over_plate(
                    device, precision, corner=False, thickness=thickness, gap=5e-4, speed=1.0, density=density
                )
                rows = fall_onto_plate(solver, reach, 2)
                # Converged, not rolled back, and without a word: nothing tells the user.
                test.assertEqual([(row[0], row[1], row[3]) for row in rows], [(False, "", True)] * 2, rows)
                test.assertTrue(0.0 < rows[0][2] < thickness / 2, rows)
                test.assertGreater(rows[1][2], thickness, rows)

            solver, reach = box_over_plate(device, precision, corner=False, thickness=0.004, gap=5e-4, speed=1.0)
            rows = fall_onto_plate(solver, reach, 3)
            test.assertFalse(any(row[0] for row in rows), rows)
            test.assertTrue(all(row[2] < 0.002 for row in rows), rows)
            test.assertLess(rows[2][2], rows[1][2], rows)


def test_tilted_face_beside_an_edge(test, device):
    """A source face tilted beside a target edge (known limit S006-F2): at 30 degrees its samples next to the
    target's side face are lateral (unit dot product sin 30 = 0.5) and the step start is valid; at 45 degrees
    the same samples make 0.707, above the threshold, so the step start is invalid, the step rolls back and
    the next step from the same input reports the repeat. A change that accepts the 45-degree face must
    update this test."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = tilted_box_on_edge(device, precision, 30.0)
            flags, dot, gradient = start_geometry(solver, solver.create_state(dt=2e-3))
            test.assertEqual(flags, [0, UNSET, 0])
            side = np.flatnonzero(lateral(dot))
            test.assertGreater(side.size, 0)
            np.testing.assert_allclose(dot[side], 0.5, atol=1e-6)
            # Samples of the upper box see the lower box's +y side face (and samples of the lower box's top
            # face see the upper box's faces at the same product).
            test.assertTrue(np.any(np.all(np.abs(gradient[side] - [0.0, 1.0, 0.0]) < 1e-6, axis=1)))

            solver = tilted_box_on_edge(device, precision, 45.0)
            state, control = solver.create_state(dt=2e-3), solver.create_control()
            flags, dot, gradient = start_geometry(solver, state)
            crossing = np.flatnonzero(dot > GUARD_ALIGNMENT)
            test.assertGreater(crossing.size, 0)
            np.testing.assert_allclose(dot[crossing], np.sqrt(0.5), atol=1e-6)
            test.assertTrue(np.any(np.all(np.abs(gradient[crossing] - [0.0, 1.0, 0.0]) < 1e-6, axis=1)))
            test.assertEqual(flags[0], 2)
            test.assertIn(flags[1], crossing.tolist())
            h = state._monolithic_coupled
            names = ("rigid_com", "rigid_rotation", "rigid_v_com", "rigid_omega")
            before = [getattr(h, name).numpy().copy() for name in names] + [state.joint_q.numpy().copy()]
            for repeat in (None, 1):
                solver.step(state, state, control, dt=2e-3)
                stats = solver.last_stats
                # Refused at the step start: no trial, the state handed back bit for bit.
                test.assertTrue(stats.rolled_back)
                test.assertEqual(stats.line_search_iterations, 0)
                test.assertIn("Invalid contact geometry", stats.failure_reason)
                test.assertEqual((stats.variational.get("repeated_rollback") or {}).get("count"), repeat)
                after = [getattr(h, name).numpy() for name in names] + [state.joint_q.numpy()]
                for old, new in zip(before, after, strict=True):
                    np.testing.assert_array_equal(old, new)


def test_box_edge_impact_advances(test, device):
    """The offset pair passes its impact: no rollback, the overlap stays under 2 mm, and published
    states hold the lateral sample the old test rejected.

    The upper box arrives tilted by 5 mrad about its own x axis (its lowest corner still 2 mm above the
    lower box). Arriving level, the lateral sample's dot product is the pair's relative tilt after the
    impact, some 1e-4 of either sign, and a positive one is a matter of micrometres of sliding. The tilt
    makes it positive at a few thousandths.
    """
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = box_pair(device, precision, tilt=-5.0e-3, upper_z=0.142 + 2.6e-4)
            state, control = solver.create_state(dt=2e-3), solver.create_control()
            peak, seen = 0.0, False
            for index in range(12):
                solver.step(state, state, control, dt=2e-3)
                stats = solver.last_stats
                test.assertFalse(stats.rolled_back, f"step {index + 1}: {stats.failure_reason}")
                test.assertTrue(stats.converged, f"step {index + 1}: {stats.status.value}")
                flags, dot, _ = start_geometry(solver, state)
                test.assertEqual(flags, [0, UNSET, 0])
                seen = seen or bool((lateral(dot) & (dot > 1.0e-3)).any())
                peak = max(peak, box_overlap(state))
            test.assertTrue(seen, "the impact never reached the side face")
            test.assertGreater(peak, 1.0e-3)
            test.assertLess(peak, 2.0e-3)


def test_jointed_box_edge_impact_advances(test, device):
    """The same impact with the upper box on a prismatic joint converges every step."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = box_pair(device, precision, prismatic=True)
            state, control = solver.create_state(dt=2e-3), solver.create_control()
            for index in range(12):
                solver.step(state, state, control, dt=2e-3)
                stats = solver.last_stats
                test.assertFalse(stats.rolled_back, f"step {index + 1}: {stats.failure_reason}")
                test.assertTrue(stats.converged, f"step {index + 1}: {stats.status.value}")


def test_ball_beside_a_table_edge_advances(test, device):
    """A ball resting 4 mm from the end edge of a static box is a valid state, and it slides off."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = ball_on_table(device, precision)
            state, stats, seen = run(test, solver, 10, 2e-3)
            test.assertTrue(all(s.converged for s in stats), [s.status.value for s in stats])
            test.assertTrue(seen, "no ball sample beside the end face")
            test.assertGreater(float(state._monolithic_coupled.rigid_com.numpy()[0, 0]), 0.1)


def test_box_edge_on_a_capsule_advances(test, device):
    """A box edge pressing a capsule beside the box's end faces keeps publishing."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            _state, _stats, seen = run(test, edge_on_capsule(device, precision), 6, 1.0 / 120.0)
            test.assertTrue(seen, "no capsule sample beside an end face")


def soft_cube_on_plane(device, precision):
    """The soft cube one step before first contact with the ground plane, falling at 1.2753 m/s."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_shape_plane(width=0.0, length=0.0, cfg=builder.ShapeConfig(density=0.0, margin=0.0))
    builder.add_soft_mesh(
        pos=wp.vec3(0.0, 0.0, 4.678517e-4 + 0.02),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, -1.2753),
        mesh=generate_cube(2),
        particle_radius=CUBE_RADIUS,
        add_surface_mesh_edges=False,
    )
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        precision=precision,
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
        tet_rest_density=wp.full(model.tet_count, 1000.0, dtype=float, device=model.device),
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        friction_velocity_scale=0.01,
        normal_smoothing=1e-4,
        material_model="smith_log_stabilized",
        mass_mode="consistent",
        min_det_f_guard=0.2,
        newton_max_iterations=20,
        line_search_max_iterations=8,
        linear_max_iterations=300,
        publish_policy="current_iterate",
    )
    return model, solver


def plane_alignment(model, x):
    """Unit dot products with the plane's gradient (0, 0, 1) of the cube's surface quadrature samples
    (2/3, 1/6, 1/6) that are under the plane z = 0 by more than the particle radius."""
    x = np.asarray(x, dtype=np.float64)
    centre = x.mean(axis=0)
    found = []
    for ids in model.tri_indices.numpy():
        v = x[ids]
        n = np.cross(v[1] - v[0], v[2] - v[0])
        n /= np.linalg.norm(n) * (1.0 if np.dot(n, v.mean(axis=0) - centre) > 0 else -1.0)
        for slot in range(3):
            weights = np.full(3, 1.0 / 6.0)
            weights[slot] = 2.0 / 3.0
            if (weights @ v)[2] - CUBE_RADIUS < 0.0:
                found.append(n[2])
    return np.asarray(found)


def test_tet_surface_lateral_samples_are_accepted(test, device):
    """A soft cube's impact needs no restart for its lateral samples: the second step's prediction leaves
    side-face samples under the plane with normals tilted up by about a degree, the step starts from that
    prediction, converges, and the contact keeps decelerating the cube."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            model, solver = soft_cube_on_plane(device, precision)
            state, control = solver.create_state(dt=1e-3), solver.create_control()
            solver.step(state, state, control, dt=1e-3)
            first = solver.last_stats
            test.assertTrue(first.converged, first.failure_reason)
            x = state.particle_q.numpy().astype(np.float64)
            v = state.particle_qd.numpy().astype(np.float64)
            test.assertEqual(int(np.sum(plane_alignment(model, x) > 0)), 0, "the step start holds no lateral sample")
            # The premise: the prediction holds lateral samples, far below the threshold, and no crossing.
            predicted = plane_alignment(model, x + 1e-3 * v)
            lateral = predicted[predicted > 0]
            test.assertGreater(len(lateral), 0, "the prediction no longer reaches the side faces")
            test.assertLess(float(lateral.max()), 0.05)
            speed, predicted_depth = -float(v[:, 2].mean()), CUBE_RADIUS - float((x + 1e-3 * v)[:, 2].min())

            solver.step(state, state, control, dt=1e-3)
            stats = solver.last_stats
            test.assertFalse(stats.rolled_back, stats.failure_reason)
            test.assertTrue(stats.converged, stats.status.value)
            test.assertEqual(stats.predictor_fallbacks, 0)
            x = state.particle_q.numpy().astype(np.float64)
            v = state.particle_qd.numpy().astype(np.float64)
            test.assertEqual(int(np.sum(plane_alignment(model, x) > 0)), 0, "the published state is face-on")
            # The plane held the cube: it is shallower than the free prediction and slower than before.
            depth = CUBE_RADIUS - float(x[:, 2].min())
            test.assertGreater(depth, 0.0)
            test.assertLess(depth, 0.75 * predicted_depth)
            test.assertLess(-float(v[:, 2].mean()), speed - 0.05)


def one_sample(device, precision, length, alignment, distance):
    """One hand-built sample: a target gradient of ``length`` along +z and a unit source normal whose z
    component is ``alignment``, so the unit dot product is ``alignment`` exactly."""
    dtype, vector = (wp.float64, wp.vec3d) if precision == "fp64" else (wp.float32, wp.vec3f)
    geometry = _geometry_type(dtype)()
    for name, value in (
        ("y", [0.0, 0.0, distance]),
        ("slip", [0.0, 0.0, 0.0]),
        ("gradient", [0.0, 0.0, length]),
        ("soft_normal", [np.sqrt(1.0 - alignment**2), 0.0, alignment]),
        ("gradient_magnitude", [0.0, 0.0, 0.0]),
        ("normal_magnitude", [0.0, 0.0, 0.0]),
        ("slip_magnitude", [0.0, 0.0, 0.0]),
    ):
        setattr(geometry, name, wp.array([value], dtype=vector, device=device))
    geometry.distance = wp.array([distance], dtype=dtype, device=device)
    geometry.uncertified = wp.zeros(1, dtype=int, device=device)
    for name in ("orientation", "orientation_magnitude", "orientation_condition", "field_magnitude"):
        setattr(geometry, name, wp.zeros(1, dtype=dtype, device=device))
    return geometry, dtype, vector


def start_flags(device, precision, length, alignment, *, distance=-1.0e-3, smoothing=0.0, policy=0):
    """Step-start flags of the hand-built sample; ``policy`` 0 is guard and 1 is mask."""
    geometry, dtype, _vector = one_sample(device, precision, length, alignment, distance)
    flags = wp.array([0, UNSET, 0], dtype=int, device=device)
    declared = set(_validate_start.overloads)
    wp.launch(
        _validate_start,
        1,
        [
            geometry,
            wp.zeros(1, dtype=int, device=device),
            wp.zeros(1, dtype=dtype, device=device),
            dtype(0.0),
            dtype(smoothing),
            policy,
            flags,
            False,
            wp.array([1], dtype=int, device=device),
        ],
        device=device,
    )
    if set(_validate_start.overloads) != declared:
        # A launch outside the overloads declared at import rebuilds the contact module.
        raise AssertionError("_validate_start launched with undeclared types")
    return flags.numpy().tolist()


def law_flags(device, precision, length, alignment, *, distance=-1.0e-3, smoothing=0.0, policy=0):
    """The contact law's flags for the hand-built sample as a loaded actor sample (unit stiffness and
    area, no friction), evaluated at its own step start."""
    geometry, dtype, vector = one_sample(device, precision, length, alignment, distance)
    flags = wp.array([0, UNSET, 0], dtype=int, device=device)
    ints = wp.zeros(1, dtype=int, device=device)
    vectors = wp.zeros(1, dtype=vector, device=device)
    declared = set(_law.overloads)
    wp.launch(
        _law,
        1,
        [
            geometry,
            geometry,
            ints,
            wp.zeros(1, dtype=dtype, device=device),
            wp.ones(1, dtype=dtype, device=device),
            dtype(0.0),
            wp.ones(1, dtype=dtype, device=device),
            dtype(smoothing),
            wp.zeros(1, dtype=dtype, device=device),
            dtype(1.0e-5),
            policy,
            flags,
            wp.zeros((1, 2), dtype=dtype, device=device),
            wp.empty(0, dtype=dtype, device=device),
            wp.zeros_like(vectors),
            wp.zeros_like(vectors),
            wp.zeros((1, 3), dtype=dtype, device=device),
            vectors,
            wp.zeros((1, 4), dtype=dtype, device=device),
            wp.zeros(1, dtype=int, device=device),
            3,
            0,
            wp.zeros(1, dtype=dtype, device=device),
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
        raise AssertionError("_law launched with undeclared types")
    return flags.numpy().tolist()


# Published FP32 poses (COM, xyzw) of the rigid-pile preset's two boxes after its impact step, from the P10c
# test of the step-start face: the lower box, the upper box, and the lower box again nearly half turned.
# Lifting the lower box by 10 um carries one of its top-face samples across the medial plane between the
# upper box's bottom and side faces. The old guard rejected the lifted states.
EDGE_LOWER = (2.54110855e-5, -6.30602472e-6, 0.0497067869, 7.84244839e-5, 0.000360575388, -1.68575627e-6, 1.0)
EDGE_UPPER = (0.0100054527, 4.5138504e-6, 0.138930276, -0.000400314282, -0.000562654575, 0.173648417, 0.984807491)
EDGE_LOWER_TURNED = (2.54110855e-5, -6.30602472e-6, 0.049703877, 2.5240277e-4, -5.4897137e-5, 1.0, 1.6857563e-6)


def edge_state(solver, state, lower, lift):
    """Put the two boxes at the published poses, the lower one lifted by ``lift`` [m]."""
    h = state._monolithic_coupled
    com, rotation = h.rigid_com.numpy().copy(), h.rigid_rotation.numpy().copy()
    com[0], rotation[0] = lower[:3], lower[3:]
    com[1], rotation[1] = EDGE_UPPER[:3], EDGE_UPPER[3:]
    com[0, 2] = lower[2] + lift
    h.rigid_com.assign(com)
    h.rigid_rotation.assign(rotation)


def normal_energy(solver, state):
    """The batch's normal contact energy [J] at the state, evaluated at zero slip from its own step start."""
    flags, _dot, gradient = start_geometry(solver, state)
    batch = solver._test_batch
    k, h = solver._kinematics, state._monolithic_coupled
    batch.evaluate(
        state.particle_q, k.poses, k.com, k.jt, k.jw, dt=2e-3, rigid_com=h.rigid_com, rigid_rotation=h.rigid_rotation
    )
    return flags, batch.flags.numpy().tolist(), gradient, float(batch.pool.energy.result.numpy()[0])


def test_original_edge_poses_are_accepted(test, device):
    """The two published poses whose 10 um lift the old guard rejected are valid step starts, and the
    contact energy is continuous where the nearest face switches.

    FP32 only: the poses are FP32 numbers. Their quaternions are unit to 7e-8, inside the FP32 tolerance
    (1e-6) and outside the FP64 one (1e-10), and normalizing them in FP64 would move the sample by more
    than its few nanometres of margin to the medial plane. Both precisions accept lateral samples beside
    a box edge in ``test_lateral_sample_beside_a_box_edge_is_accepted``.
    """
    solver = box_pair(device, "fp32")
    state = solver.create_state(dt=2e-3)
    keys = solver._contact.actor_samples.keys
    for lower, sample in ((EDGE_LOWER, (1, 2, 11, 1)), (EDGE_LOWER_TURNED, (1, 2, 10, 2))):
        key = keys.index(sample)
        with test.subTest(sample=sample):
            for lift in (0.0, 1.0e-5):
                edge_state(solver, state, lower, lift)
                flags, dot, gradient = start_geometry(solver, state)
                test.assertEqual(flags, [0, UNSET, 0], f"lift {lift}")
            # Lifted, the sample sees a side face of the upper box at a dot product of about a thousandth.
            test.assertEqual(abs(float(gradient[key, 1])), 1.0)
            test.assertGreater(float(dot[key]), 0.0)
            test.assertLess(float(dot[key]), 0.01)

    # The half-turned pose is on the bottom face and one micrometre higher on the side face.
    key = keys.index((1, 2, 10, 2))
    energies, axes = [], []
    for lift in (0.0, 1.0e-6, 2.0e-6):
        edge_state(solver, state, EDGE_LOWER_TURNED, lift)
        start, evaluated, gradient, energy = normal_energy(solver, state)
        test.assertEqual((start, evaluated), ([0, UNSET, 0], [0, UNSET, 0]), f"lift {lift}")
        energies.append(energy)
        axes.append(int(np.argmax(np.abs(gradient[key]))))
    test.assertEqual(axes, [2, 1, 1], "the nearest face must switch within the first micrometre")
    across, beside = energies[1] - energies[0], energies[2] - energies[1]
    test.assertGreater(beside, 0.0)
    # Pressing 1 um deeper costs the same energy with the face switch as without it (measured ratio 0.99;
    # the slope grows with depth by about 1 % per micrometre).
    test.assertLess(abs(across / beside - 1.0), 0.05, (across, beside))


def test_guard_compares_the_unit_dot_product(test, device):
    """The threshold applies to the dot product divided by the gradient's length, which is not 1 on a
    mesh target: 0.5 and 0.55 are accepted and 0.577 and 0.7 are rejected whatever that length, at the
    step start and in the contact law alike."""
    for precision in PRECISIONS:
        for length in (0.5, 1.0, 2.0):
            for name, flags in (("step start", start_flags), ("contact law", law_flags)):
                with test.subTest(precision=precision, length=length, kernel=name):
                    test.assertEqual(flags(device, precision, length, 0.5), [0, UNSET, 0])
                    # At the threshold as the solver's precision rounds it: not a crossing. The normal's
                    # component and the constant round alike and scale by the same exact length.
                    test.assertEqual(flags(device, precision, length, GUARD_ALIGNMENT), [0, UNSET, 0])
                    # The faces at a box corner, 1/sqrt(3), are a crossing.
                    test.assertEqual(flags(device, precision, length, 0.577), [2, 0, 1 << 2])
                    test.assertEqual(flags(device, precision, length, 0.7), [2, 0, 1 << 2])
                    if precision == "fp64":
                        # The constant is a double in the FP64 kernels: rounded to single it would be
                        # 0.55 + 1.2e-8 and accept this sample.
                        test.assertEqual(flags(device, precision, length, GUARD_ALIGNMENT + 1e-9), [2, 0, 1 << 2])
                    # Only the guard policy rejects, and only a penetrating sample: one inside the
                    # smoothing width but not yet under the surface carries load and is no crossing.
                    test.assertEqual(flags(device, precision, length, 0.7, policy=1), [0, UNSET, 0])
                    loaded = {"distance": 5.0e-4, "smoothing": 1.0e-3}
                    test.assertEqual(flags(device, precision, length, 0.7, **loaded), [0, UNSET, 0])
                    test.assertEqual(flags(device, precision, length, 0.7, smoothing=1.0e-3), [2, 0, 1 << 2])


class TestMonolithicContactGuardCrossing(unittest.TestCase):
    pass


for _test in (
    test_lateral_sample_beside_a_box_edge_is_accepted,
    test_crossing_threshold_on_round_targets,
    test_clear_crossing_is_rejected_and_rolled_back,
    test_box_corner_past_a_thin_plate_is_rejected,
    test_one_step_through_a_thin_plate_is_not_caught,
    test_tilted_face_beside_an_edge,
    test_tet_surface_lateral_samples_are_accepted,
    test_guard_compares_the_unit_dot_product,
    test_original_edge_poses_are_accepted,
    test_box_edge_impact_advances,
    test_jointed_box_edge_impact_advances,
    test_ball_beside_a_table_edge_advances,
    test_box_edge_on_a_capsule_advances,
):
    add_function_test(TestMonolithicContactGuardCrossing, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
