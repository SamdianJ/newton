# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact between different tet bodies inside the monolithic transaction (P9e PR3a): configuration, sample
weights, candidates, response, pool lifecycle and the initial intersection rule.

Plan items (dev/monolithic/P9e/plan.md, PR3a): 1 capacity overflow rolls back, 2 checkpoint identity, 3 graph
matches eager (CUDA only), 4 slot order, 5 disabled and far-apart scenes, 6 with cloth and cable contact, 7 invalid
configuration, 8 initial intersections, 9 energy, residual and Gauss-Newton tangent, 10 frozen candidates within
trials, 11 the existing pools keep 15 force terms. Also: the vertex-sample weight rule against the PR2 planar press
and half-triangle translation configurations, a fully fixed tet as an obstacle (K4), and the flags at a deep
inertial predictor.
"""

import itertools
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact_pool import _ContactPool
from newton._src.solvers.monolithic.tet_contact import VERTEX_FRACTION, sample_weights
from newton._src.solvers.monolithic.tet_contact_geometry import P1Q3, TetIntersectionError
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import DENSITY, cable_input, strands
from newton.tests.test_monolithic_contact_tet_geometry import fixture_body, grid_body, rotation
from newton.tests.test_monolithic_material_state import snapshot
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

DT = 1.0e-3
EPS = 5.0e-4  # contact thickness [m]
K = 1.0e6  # face stiffness [Pa/m]
SMOOTHING = 1.0e-4  # solver normal_smoothing [m]
MATERIAL = {"density": 1000.0, "k_mu": 3846.1538, "k_lambda": 5769.231, "k_damp": 0.0}
CONFIG = {"normal_stiffness": K, "thickness": EPS, "candidate_capacity": 4096}
#: ``tilted_pair`` with a 2 mm thickness: face, edge and vertex contacts in both directions (32 loaded).
TILTED = {**CONFIG, "thickness": 2.0e-3}
PRECISIONS = ("fp64", "fp32")
#: Config digest of ``cubes()`` without tet contact, captured at P9e PR2 HEAD 5cb3d120 (whose step path is PR1's
#: 6f488074), CPU, ``PYTHONPATH`` pointing to an export of that commit: tet contact off must not change it.
DISABLED_DIGEST = {
    "fp64": "b7abf2a7146baa2d32bfebd8c433dd7b82f682943099b80e04b73c7f41bf3e3f",
    "fp32": "2df2710f9c200af2ea93b639493400b6980440499f8020da99cd2f2d5421660a",
}


# ---- scenes ---------------------------------------------------------------------------------------------------


def cube(origin, cells=(2, 2, 2), spacing=5.0e-3, frame=None):
    vertices, tets = grid_body(cells, spacing, origin=origin)
    if frame is not None:
        centre = vertices.mean(axis=0)
        vertices = (vertices - centre) @ np.asarray(frame).T + centre
    return vertices, tets


def cubes(gap=2.0e-3, shift=(1.0e-3, 5.0e-4)):
    """A 10 mm cube and a second one ``gap`` above it, shifted sideways (two different tets)."""
    return [cube((0.0, 0.0, 0.0)), cube((shift[0], shift[1], 1.0e-2 + gap))]


def plates(gap):
    """Two aligned 20 x 20 x 5 mm plates (5 mm cells) at ``gap``: the PR2 planar press configuration."""
    return [cube((0.0, 0.0, 0.0), (4, 4, 1)), cube((0.0, 0.0, 5.0e-3 + gap), (4, 4, 1))]


def tilted_pair():
    """A cube over another, turned so a corner and two edges come within eps of the lower top face (no overlap)."""
    upper = cube((0.0, 0.0, 0.0), frame=rotation((1.0, -0.6, 0.0), 20.0))
    vertices, tets = upper
    lowest = vertices[:, 2].min()
    vertices = vertices + np.array([1.5e-3, 2.0e-3, 1.0e-2 + 2.0e-4 - lowest])
    return [cube((0.0, 0.0, 0.0)), (vertices, tets)]


def tet_model(
    device, bodies, *, ground=False, gravity=(0.0, 0.0, 0.0), fixed=(), velocity=None, cable=False, cloth=False
):
    """Bodies as soft meshes (optionally fixed or moving), with a ground plane, a far pressed cable pair (the lower
    strand fixed) and a far pressed cloth pair. Returns (model, particle ranges, cable inputs, cloth inputs)."""
    builder = newton.ModelBuilder(gravity=gravity)
    if ground:
        builder.add_shape_plane(width=0.0, length=0.0, cfg=builder.ShapeConfig(density=0.0, margin=0.0))
    ranges = []
    for k, (vertices, tets) in enumerate(bodies):
        first = builder.particle_count
        vel = (0.0, 0.0, 0.0) if velocity is None else tuple(velocity[k])
        builder.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=vel,
            vertices=np.asarray(vertices).tolist(),
            indices=np.asarray(tets).ravel().tolist(),
            particle_radius=0.0,
            add_surface_mesh_edges=False,
            **MATERIAL,
        )
        if k in fixed:
            for i in range(first, builder.particle_count):
                builder.particle_mass[i] = 0.0
        ranges.append((first, builder.particle_count))
    cables, cloths = [], []
    if cable:
        # Touching within the penalty smoothing band, so the upper strand settles instead of bouncing off.
        points, chains = strands(overlap=1.0e-5)
        points = points + np.array([0.0, -0.2, 0.1])
        mass = np.zeros(len(points))
        for chain in chains:
            ids = list(chain)
            half = np.linalg.norm(np.diff(points[ids], axis=0), axis=1) * DENSITY / 2
            mass[ids[:-1]] += half
            mass[ids[1:]] += half
        # The lower strand is fixed, so under gravity the upper one keeps pressing on it.
        mass[list(chains[0])] = 0.0
        base = builder.particle_count
        for point, value in zip(points, mass, strict=True):
            builder.add_particle(tuple(point), (0.0, 0.0, 0.0), mass=float(value))
        global_points = np.vstack([np.zeros((base, 3)), points])
        cables = [cable_input([base + i for i in chain], global_points) for chain in chains]
    if cloth:
        faces = []
        for z in (0.1, 0.105):
            first = builder.particle_count
            for x, y in ((0.2, 0.05), (0.23, 0.05), (0.2, 0.08)):
                builder.add_particle(wp.vec3(x, y, z), wp.vec3(0.0), 0.00015)
            faces.append(builder.tri_count)
            builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0)
        cloths = [
            SolverMonolithic.ClothInput(triangle_ids=(f,), bending=(0.01, 0.01), thickness=0.01, surface_density=1)
            for f in faces
        ]
    return builder.finalize(device=device), ranges, cables, cloths


def make_solver(model, *, precision="fp64", tet_contact=None, graph=False, cables=(), cloths=(), **options):
    return SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        normal_smoothing=SMOOTHING,
        mass_mode="lumped",
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        use_cuda_graph=graph,
        precision=SolverMonolithic.Precision(precision),
        cable_inputs=cables,
        cloth_inputs=cloths,
        tet_contact=tet_contact,
        **options,
    )


def contact_solver(device, bodies, *, precision="fp64", config=CONFIG, quiet=True, **options):
    """``tet_model`` and ``make_solver`` with tet contact, and a fresh state (pre-compression warnings muted)."""
    model_options = {
        key: options.pop(key) for key in ("ground", "gravity", "fixed", "velocity", "cable", "cloth") if key in options
    }
    model, ranges, cables, cloths = tet_model(device, bodies, **model_options)
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore", RuntimeWarning)
        solver = make_solver(model, precision=precision, tet_contact=config, cables=cables, cloths=cloths, **options)
    return solver, solver.create_state(dt=DT), ranges


def evaluate_at(solver, state, steps=None):
    """Refresh at ``state`` and evaluate the tet contact at ``state + steps`` (zero steps by default)."""
    contact = solver._tet_contact
    contact.begin_step(state)
    increments = wp.zeros_like(state.particle_q)
    if steps is not None:
        increments.assign(np.asarray(steps, dtype=state.particle_q.numpy().dtype))
    contact.evaluate(increments, DT)
    return contact


def slot_weights(contact, samples):
    """Sample weight [m^2] of each slot's sample."""
    triangles = 3 * contact.triangle_count
    triangle, vertex = contact.weights["triangle"], contact.weights["vertex"]
    return np.array([triangle[s // 3] if s < triangles else vertex[s - triangles] for s in samples])


def slot_loads(contact):
    """(sample, target tet, normal load) of every frozen contact slot; inert slots carry 0."""
    count = contact._candidate_count
    entries = contact.contacts.numpy()[:count]
    candidates = contact.pool.candidates
    forces = candidates.forces.numpy()[:count].astype(np.float64)
    used = candidates.force_counts.numpy()[:count]
    triangles = 3 * contact.triangle_count
    loads = np.zeros(count)
    for i, (s, _target, _begin, _end) in enumerate(entries):
        if used[i]:
            vertices = 3 if s < triangles else 1
            loads[i] = np.linalg.norm(forces[i, : 3 * vertices].reshape(vertices, 3).sum(axis=0))
    return entries[:, 0], entries[:, 1], loads


def face_and_rim(vertices, tets, plane_z):
    """(A, R) of a body's boundary on the plane z = plane_z, from the mesh alone (FP64 on the given positions): A
    the area of the boundary triangles in the plane, R the rim shares of the weight rule, i.e. A_t / 3 of every
    other boundary triangle t for each of its vertices in the plane."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    key = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    area, rim = 0.0, 0.0
    for tri in faces[counts[inverse.ravel()] == 1]:
        a, b, c = vertices[tri]
        size = np.linalg.norm(np.cross(b - a, c - a)) / 2.0
        on = vertices[tri, 2] == plane_z
        if on.all():
            area += size
        else:
            rim += on.sum() * size / 3.0
    return area, rim


# ---- weight rule ----------------------------------------------------------------------------------------------


def test_sample_weights_partition_the_area(test, device):
    """The weight rule: per body the samples sum to half its rest area; each triangle sample carries
    0.5 (1 - alpha) A / 3 and each vertex sample 0.5 alpha (lumped area), alpha = 1/7."""
    solver, _state, _ranges = contact_solver(device, cubes())
    tables = solver._tet_contact.host_tables
    triangle, vertex = sample_weights(tables)
    test.assertEqual(VERTEX_FRACTION, 1.0 / 7.0)
    vertex_tet = tables.triangle_tet[tables.ring_triangle[tables.ring_start[:-1]]]
    for k in range(tables.tet_count):
        rows = tables.triangle_tet == k
        area = tables.rest_area[rows].sum()
        total = 3.0 * triangle[rows].sum() + vertex[vertex_tet == k].sum()
        test.assertAlmostEqual(total / (0.5 * area), 1.0, delta=1e-14)
    np.testing.assert_allclose(triangle, 0.5 * (6.0 / 7.0) * tables.rest_area / 3.0, rtol=1e-15)
    lumped = np.zeros(len(vertex))
    for t, corners in enumerate(tables.corner_vertex):
        lumped[corners] += tables.rest_area[t] / 3.0
    np.testing.assert_allclose(vertex, 0.5 / 7.0 * lumped, rtol=1e-15)


def test_planar_press_load(test, device):
    """PR2 planar press with the vertex samples: two aligned 20 x 20 mm plates at gap g < eps. Each direction loads
    exactly k (eps - g) 0.5 (A + alpha R), A the facing face area and R the rim shares of the side triangles, both
    from the mesh alone on the Model's (FP32-rounded) positions: its triangle samples carry
    k (eps - g) 0.5 (1 - alpha) A and its vertex samples k (eps - g) 0.5 alpha (A + R), so the face area is counted
    once and only the rim vertices add their side shares (R = A / 2 here). Every load is normal to the plates and
    only the facing samples (192 triangle, 50 vertex) are loaded."""
    gap = 2.5e-4
    bodies = plates(gap)
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, ranges = contact_solver(device, bodies, precision=precision)
            x = solver.model.particle_q.numpy().astype(np.float64)
            lower, upper = (x[a:b] for a, b in ranges)
            top, bottom = lower[:, 2].max(), upper[:, 2].min()
            (area_l, rim_l), (area_u, rim_u) = (
                face_and_rim(lower, bodies[0][1], top),
                face_and_rim(upper, bodies[1][1], bottom),
            )
            test.assertAlmostEqual(area_l / 4.0e-4, 1.0, delta=1e-6)
            test.assertAlmostEqual(rim_l / area_l, 0.5, delta=1e-6)
            contact = evaluate_at(solver, state)
            test.assertEqual(tuple(int(v) for v in contact.pool.status.numpy()), (0, 0, 0))
            samples, targets, loads = slot_loads(contact)
            triangles = samples < 3 * contact.triangle_count
            alpha = VERTEX_FRACTION
            scale = K * (EPS - (bottom - top))
            tolerance = 1e-12 if precision == "fp64" else 2e-5
            for target, area, rim in ((1, area_l, rim_l), (0, area_u, rim_u)):
                mine = targets == target
                test.assertAlmostEqual(loads[mine].sum() / (scale * 0.5 * (area + alpha * rim)), 1.0, delta=tolerance)
                test.assertAlmostEqual(
                    loads[mine & triangles].sum() / (scale * 0.5 * (1.0 - alpha) * area), 1.0, delta=tolerance
                )
                test.assertAlmostEqual(
                    loads[mine & ~triangles].sum() / (scale * 0.5 * alpha * (area + rim)), 1.0, delta=tolerance
                )
            test.assertEqual(int((loads[triangles] > 0).sum()), 192)
            test.assertEqual(int((loads[~triangles] > 0).sum()), 50)
            force = contact.pool.force.result.numpy().reshape(-1, 3).astype(np.float64)
            lower_force, upper_force = (force[a:b] for a, b in ranges)
            test.assertAlmostEqual(-lower_force[:, 2].sum() / loads.sum(), 1.0, delta=tolerance)
            test.assertAlmostEqual(upper_force[:, 2].sum() / loads.sum(), 1.0, delta=tolerance)
            test.assertLessEqual(np.abs(force[:, :2]).max(), 1e-6 * np.abs(force).max())


def test_translation_changes_load_boundedly(test, device):
    """PR2 half-triangle translation with the vertex samples: a 10 x 10 mm plate at gap g over the 40 mm cube_r1
    top face, also turned 30 degrees, shifted by half a 10 mm target triangle. Plate-to-cube load is unchanged
    (every plate sample, vertex samples included, sees the flat face at d = g); the cube-to-plate load changes at
    most by k eps sum(w) over the cube's top samples (triangle and vertex samples) that are neither under the plate
    footprint at both positions nor at least eps outside it at both (a sample under it keeps d = g, one at least eps
    outside has d >= eps and no load, and every load is at most k w eps since d >= 0). The plate-to-cube load also
    equals k (eps - g) 0.5 (A + alpha R) of the plate's bottom face from its (FP32-rounded) mesh alone, so it differs
    between the two positions only by the rounding of the plate's rest area."""
    gap = 2.0e-4
    lower = fixture_body("soft_cube_40mm/cube_r1.npz")
    half = 5.0e-3
    vertex_strips = 0
    for degrees in (0.0, 30.0):
        plate_vertices, plate_tets = grid_body((2, 2, 1), 5.0e-3, origin=(-5.0e-3, -5.0e-3, 0.0))
        plate_vertices = plate_vertices @ rotation((0, 0, 1), degrees).T + (1.3e-3, -2.2e-3, 2.0e-2 + gap)
        for shift in ((half, 0.0, 0.0), (0.0, half, 0.0), (half, half, 0.0)):
            loads, points, expected = [], [], []
            for offset in (np.zeros(3), np.asarray(shift)):
                solver, state, ranges = contact_solver(device, [lower, (plate_vertices + offset, plate_tets)])
                contact = evaluate_at(solver, state)
                test.assertEqual(tuple(int(v) for v in contact.pool.status.numpy()), (0, 0, 0))
                _samples, targets, slot = slot_loads(contact)
                loads.append({k: float(slot[targets == k].sum()) for k in (0, 1)})
                points.append((solver, state))
                x = solver.model.particle_q.numpy().astype(np.float64)
                plate = x[ranges[1][0] : ranges[1][1]]
                bottom = plate[:, 2].min()
                area, rim = face_and_rim(plate, plate_tets, bottom)
                cube_top = x[ranges[0][0] : ranges[0][1], 2].max()
                expected.append(K * (EPS - (bottom - cube_top)) * 0.5 * (area + VERTEX_FRACTION * rim))
            with test.subTest(degrees=degrees, shift=shift):
                # Target 0 (the cube) receives the plate's samples.
                for load, value in zip(loads, expected, strict=True):
                    test.assertAlmostEqual(load[0] / value, 1.0, delta=1e-12)
                test.assertAlmostEqual(loads[1][0] / loads[0][0], 1.0, delta=1e-6)
                solver, state = points[0]
                tables = solver._tet_contact.host_tables
                x = state.particle_q.numpy().astype(np.float64)
                triangle_weight, vertex_weight = sample_weights(tables)
                tri = x[tables.triangles]
                sample_points = np.einsum("qi,tij->tqj", P1Q3, tri).reshape(-1, 3)
                weights = np.r_[np.repeat(triangle_weight, 3), vertex_weight]
                tets = np.r_[
                    np.repeat(tables.triangle_tet, 3), tables.triangle_tet[tables.ring_triangle[tables.ring_start[:-1]]]
                ]
                all_points = np.r_[sample_points, x[tables.vertex_particle]]
                own = (tets == 0) & (np.abs(all_points[:, 2] - 2.0e-2) < 1e-6)
                frame = rotation((0, 0, 1), degrees)[:2, :2]
                chebyshev = [
                    np.max(np.abs((all_points[:, :2] - (1.3e-3, -2.2e-3) - offset[:2]) @ frame), axis=1) - 5.0e-3
                    for offset in (np.zeros(3), np.asarray(shift))
                ]
                unchanged = ((chebyshev[0] < 0) & (chebyshev[1] < 0)) | ((chebyshev[0] >= EPS) & (chebyshev[1] >= EPS))
                strip = own & ~unchanged
                test.assertGreater(int(strip.sum()), 0)
                vertex_strips += int(strip[3 * len(tri) :].sum())
                bound = K * EPS * weights[strip].sum()
                test.assertLessEqual(abs(loads[1][1] - loads[0][1]), bound)
    # The bound is exercised with cube vertex samples in the strip.
    test.assertGreater(vertex_strips, 0)


# ---- plan tests -----------------------------------------------------------------------------------------------


def falling_scene(device, precision, config, *, cable=False, graph=False, gap=2.0e-3, speed=0.6):
    """A cube resting on the ground and a second one ``gap`` above it falling at ``speed``: by default no candidate
    in the first step (ground contact only), candidates from the second step on."""
    velocity = [(0.0, 0.0, 0.0), (0.0, 0.0, -speed)]
    return contact_solver(
        device,
        cubes(gap),
        precision=precision,
        config=config,
        ground=True,
        gravity=(0.0, 0.0, -9.81),
        velocity=velocity,
        cable=cable,
        newton_max_iterations=20,
        graph=graph,
        **({"cable_contact": {}} if cable else {}),
    )


#: Samples of ``cubes()`` (two 2 x 2 x 2 cubes: 48 triangles and 26 vertices each): sample_count * (tets - 1) is the
#: largest possible number of contacts, so this candidate capacity can only overflow its pair buffer.
CUBES_SAMPLES = 2 * (3 * 48 + 26)


def test_capacity_overflow_rolls_back(test, device):
    """Too few contact slots, pair-buffer slots or support slots report CONTACT_OVERFLOW naming the full buffer and
    restore state_out, the force generation and every published history, written nonzero by the steps before
    (ground and cable contact forces). The first step has no tet candidate; a support overflow needs loaded
    contacts, so the cube falls until one fails. The pair buffer alone overflows with candidate_capacity equal to
    the largest possible contact count (samples x (tets - 1)) and a 20 mm padding, so each sample sees many
    triangles of the other cube (the cube starts 30 mm up and falls at 5 m/s)."""
    cases = (
        # With capacity 0 the pair buffer is empty too: its overflow drops every sample before contacts are counted.
        ({"candidate_capacity": 0}, {}, "beyond the pair buffer 0"),
        ({"candidate_capacity": 1}, {}, "beyond (candidate_capacity 1|the pair buffer 16)"),
        ({"support_capacity": 1}, {}, "dropped beyond support_capacity 1"),
        (
            {"candidate_capacity": CUBES_SAMPLES, "candidate_padding": 2.0e-2},
            {"gap": 3.0e-2, "speed": 5.0},
            "beyond the pair buffer",
        ),
    )
    for precision, (options, scene, message) in itertools.product(PRECISIONS, cases):
        with test.subTest(precision=precision, options=options):
            solver, state, _ranges = falling_scene(device, precision, {**CONFIG, **options}, cable=True, **scene)
            contact = solver._tet_contact
            test.assertEqual(contact.sample_count * (contact.tet_count - 1), CUBES_SAMPLES)
            control = solver.create_control()
            solver.step(state, state, control, dt=DT)
            test.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
            test.assertEqual(contact._candidate_count, 0)
            for _ in range(8):
                before = snapshot(state)
                solver.step(state, state, control, dt=DT)
                if solver.last_stats.rolled_back:
                    break
            generation = int(before["history.force_generation"][0])
            test.assertGreaterEqual(generation, 1)
            test.assertGreater(np.abs(before["history.contact_particle_force"]).max(), 0.0)
            test.assertGreater(np.abs(before["history.cable_contact_particle_force"]).max(), 0.0)
            test.assertEqual(solver.last_stats.status, solver.Status.CONTACT_OVERFLOW)
            test.assertTrue(solver.last_stats.rolled_back)
            test.assertRegex(solver.last_stats.failure_reason, "^Incomplete tet contact evaluation: .*" + message)
            overflow, dropped, flags = (int(v) for v in contact.pool.status.numpy())
            test.assertEqual(flags, 0)
            test.assertGreater(overflow + dropped, 0)
            slots, pairs = (int(v) for v in contact.excess.numpy())
            if slots and pairs:
                # Samples whose pairs overflow emit no contact: the slot excess is then a lower bound.
                test.assertIn(
                    f"at least {slots} contact(s) beyond candidate_capacity", solver.last_stats.failure_reason
                )
            if message == "beyond the pair buffer":
                test.assertEqual(slots, 0)
                test.assertGreater(pairs, 0)
                test.assertNotIn("beyond candidate_capacity", solver.last_stats.failure_reason)
            for name, value in before.items():
                np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)


def test_far_coordinates_fail_as_nonfinite(test, device):
    """A body moved 1e7 m away along x puts its coordinates beyond 2^29 grid cells (its y and z extents keep the
    grid width at about 6.1 mm); the query flags it (3) in FP64 and FP32. In FP64 the step then fails as NONFINITE
    ("Invalid tet contact geometry: [3]") and rolls back. In FP32 the 1 m spacing of floats at 1e7 m collapses the
    far body's x coordinates to one value, so its elements are flat and the tet check, which comes first, fails the
    step as TET_INVERSION (also rolled back). The query-mismatch flag (4) guards an internal invariant (the counting
    and the filling pass enumerate the same grid with the same predicate) and is not reachable from inputs."""
    for precision, status, reason in (
        ("fp64", "NONFINITE", "Invalid tet contact geometry: [3]"),
        ("fp32", "TET_INVERSION", "Invalid tet candidate: [1]"),
    ):
        with test.subTest(precision=precision):
            solver, state, ranges = contact_solver(device, cubes(), precision=precision)
            x = state.particle_q.numpy()
            x[ranges[1][0] : ranges[1][1], 0] += 1.0e7
            state.particle_q.assign(x)
            solver.reset_state(state, dt=DT)
            contact = evaluate_at(solver, state)
            test.assertEqual(int(contact.flags.numpy()[0]), 3)
            before = snapshot(state)
            solver.step(state, state, solver.create_control(), dt=DT)
            test.assertEqual(solver.last_stats.status, getattr(solver.Status, status))
            test.assertIn(reason, solver.last_stats.failure_reason)
            test.assertTrue(solver.last_stats.rolled_back)
            for name, value in before.items():
                np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)


def device_pairs(contact):
    """(sample, triangle) pairs of the frozen candidates, with their contact slots' consistency checked."""
    count = contact._candidate_count
    entries = contact.contacts.numpy()[:count]
    pairs = contact.pairs.numpy()
    triangle_tet = contact.host_tables.triangle_tet
    found, keys = [], set()
    for s, target, begin, end in entries:
        triangles = pairs[begin:end]
        if not end > begin:
            raise AssertionError(f"contact (sample {s}, tet {target}) has an empty triangle list")
        if not (np.diff(triangles) > 0).all():
            raise AssertionError(f"contact (sample {s}, tet {target}) triangles not sorted or repeated: {triangles}")
        if not (triangle_tet[triangles] == target).all():
            raise AssertionError(f"contact (sample {s}, tet {target}) lists triangles of other tets: {triangles}")
        if (int(s), int(target)) in keys:
            raise AssertionError(f"contact (sample {s}, tet {target}) appears twice")
        keys.add((int(s), int(target)))
        found.extend((int(s), int(t)) for t in triangles)
    return found


def host_pairs(tables, fixed, positions, growth, band, width=None):
    """Brute-force (sample, triangle) candidates from the definition: different tets, not both fixed, and the
    sample (P1Q3 point in anchor form, or surface vertex) inside the triangle's box grown by ``growth`` at either
    position set. Returns (definite, ambiguous, offsets): pairs inside by more than ``band`` at a position set;
    pairs within ``band`` of a box face there and not definitely inside at the other; and, with the grid
    ``width``, the set of neighbour-cell offsets (centroid cell minus sample cell, in the first position set where
    the pair is definite) the definite pairs need."""
    triangles = tables.triangles
    vertex_tet = tables.triangle_tet[tables.ring_triangle[tables.ring_start[:-1]]]
    sample_tet = np.r_[np.repeat(tables.triangle_tet, 3), vertex_tet]
    allowed = sample_tet[:, None] != tables.triangle_tet[None, :]
    allowed &= ~(fixed[sample_tet][:, None] & fixed[tables.triangle_tet][None, :])
    inside_any = np.zeros(allowed.shape, dtype=bool)
    near_any = np.zeros(allowed.shape, dtype=bool)
    offsets = set()
    for x in positions:
        tri = x[triangles]
        b = P1Q3
        points = tri[:, None, 0] + b[None, :, 1:2] * (tri[:, None, 1] - tri[:, None, 0])
        points = points + b[None, :, 2:3] * (tri[:, None, 2] - tri[:, None, 0])
        points = np.r_[points.reshape(-1, 3), x[tables.vertex_particle]]
        lo, hi = tri.min(axis=1) - growth, tri.max(axis=1) + growth
        margin = np.minimum(points[:, None, :] - lo[None], hi[None] - points[:, None, :]).min(axis=2)
        new = allowed & (margin > band) & ~inside_any
        if width is not None:
            s, k = np.nonzero(new)
            cells = np.floor(points[s] / width) - np.floor(tri[k].mean(axis=1) / width)
            offsets |= {tuple(int(v) for v in -c) for c in cells}
        inside_any |= margin > band
        near_any |= np.abs(margin) <= band
    definite = {(int(s), int(t)) for s, t in zip(*np.nonzero(allowed & inside_any), strict=True)}
    ambiguous = {(int(s), int(t)) for s, t in zip(*np.nonzero(allowed & near_any & ~inside_any), strict=True)}
    return definite, ambiguous, offsets


def test_candidate_query_matches_brute_force(test, device):
    """The device query finds exactly the brute-force (sample, triangle) set (no duplicate, one contact per sample
    and target tet, sorted triangle lists), FP64 and FP32.

    Random scene: four tets of very different triangle sizes (2.5 mm, 5 mm and 40 mm cells), two of them fixed
    (their pairs excluded, their pairs with the moving tets kept), randomly deformed and moved, with step-start and
    current positions that differ: the fine cube meets the coarse one only at the step start, where the coarse
    cube's triangles are 40 mm (it is shrunk to 4 mm now, so the grid width must come from both position sets), and
    meets the fixed ones only now. The growth thickness + normal_smoothing + candidate_padding has a 1 mm smoothing
    part. Each trial moves the whole scene by a random offset, and the trials together need all 27 neighbour cells
    (asserted with the device's grid width). Pairs within the rounding band of a box face (``band``) may go either
    way and are counted. Dyadic scene: 2^-8 m cells and a dyadic growth, one cube exactly ``growth`` above another
    (its bottom samples lie on the grown boxes' faces: inside, inclusive) and one cube 2^-16 m higher (outside):
    exact set equality."""
    rng = np.random.default_rng(3)
    config = {"normal_stiffness": K, "thickness": 1.0e-3, "candidate_padding": 1.0e-3, "normal_smoothing": 1.0e-3}
    growth = 3.0e-3
    rest = [
        cube((0.0, 0.0, 0.0), (4, 4, 4), 2.5e-3),
        cube((0.03, 0.0, 0.0), (1, 1, 1), 4.0e-2),
        cube((0.0, 0.05, 0.0)),
        cube((0.0, 0.05, 1.2e-2)),
    ]
    vector_types = {"fp64": (wp.vec3d, np.float64, 2.0**-53), "fp32": (wp.vec3, np.float32, 2.0**-24)}
    for precision in PRECISIONS:
        vector, numpy_type, unit = vector_types[precision]
        solver, _state, ranges = contact_solver(device, rest, precision=precision, config=config, fixed=(2, 3))
        contact = solver._tet_contact
        tables = contact.host_tables
        test.assertEqual(list(contact.tet_fixed), [False, False, True, True])
        x_rest = solver.model.particle_q.numpy().astype(np.float64)
        (a0, a1), (b0, b1), (c0, _c1), (d0, d1) = ranges
        sample_tet = np.r_[
            np.repeat(tables.triangle_tet, 3), tables.triangle_tet[tables.ring_triangle[tables.ring_start[:-1]]]
        ]
        offsets, ambiguous_counts = set(), []
        for trial in range(9):
            # Trials 0-2: the step start has the 40 mm triangles; trials 3-8: every triangle is at most 5 mm in both
            # position sets (a grid width of 8 mm, so that pairs cross cell boundaries in all directions).
            big = trial < 3
            current, start = x_rest.copy(), x_rest.copy()
            centre_b = x_rest[b0:b1].mean(axis=0)
            # Now: B shrunk to 4 mm, 2 mm beside A in x; the fixed C 1.5 mm beside A in y, the fixed D 1 mm on C.
            current[b0:b1] = (0.014, 0.005, 0.005) + 0.1 * (x_rest[b0:b1] - centre_b)
            current[c0:d1] += (0.0, -0.0385, 0.0)
            current[d0:d1, 2] -= 1.0e-3
            if big:
                # Step start: A beside the -x face of the full-size B (2.5 mm), near its far corner; C, D 2 mm apart.
                start[a0:a1] += (0.0175, 0.026 + 0.001 * trial, 0.027)
            else:
                # Step start: the current scene with each body moved by up to 1 mm.
                start = current.copy()
                for a, b in ranges:
                    start[a:b] += rng.uniform(-1.0e-3, 1.0e-3, 3)
            shift = rng.uniform(-0.05, 0.05, 3)
            current += shift + rng.uniform(-3.0e-4, 3.0e-4, current.shape)
            start += shift + rng.uniform(-3.0e-4, 3.0e-4, start.shape)
            current, start = current.astype(numpy_type).astype(np.float64), start.astype(numpy_type).astype(np.float64)
            wp.copy(contact.start, wp.array(start.astype(numpy_type), dtype=vector, device=device))
            contact.refresh(wp.array(current.astype(numpy_type), dtype=vector, device=device))
            test.assertEqual(int(contact.query_flags.numpy()[0]), 0)
            test.assertEqual(int(contact.pool.candidates.overflow.numpy()[0]), 0)
            found = device_pairs(contact)
            band = 16 * unit * (np.abs(np.r_[current, start]).max() + growth)
            width = float(contact.width.numpy()[0])
            definite, ambiguous, needed = host_pairs(tables, contact.tet_fixed, (current, start), growth, band, width)
            offsets |= needed
            with test.subTest(precision=precision, trial=trial):
                test.assertEqual(len(found), len(set(found)))
                found = set(found)
                test.assertEqual(definite - found, set())
                test.assertEqual(found - definite - ambiguous, set())
                ambiguous_counts.append(len(ambiguous))
                test.assertLessEqual(len(ambiguous), 2, f"{len(ambiguous)} pairs within the rounding band")
                # Step-start-only pairs, pairs within the smoothing part of the growth, and every tet pairing except
                # the fixed-fixed one.
                current_only = host_pairs(tables, contact.tet_fixed, (current,), growth, band)[0]
                test.assertGreater(len(definite - current_only), 20 if big else 0)
                smooth = host_pairs(tables, contact.tet_fixed, (current, start), growth - 1.0e-3, band)[0]
                test.assertGreater(len(definite - smooth), 20)
                pairings = {(int(sample_tet[s]), int(tables.triangle_tet[t])) for s, t in found}
                test.assertTrue({(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0)} <= pairings)
                test.assertFalse({(2, 3), (3, 2)} & pairings)
        with test.subTest(precision=precision, neighbours=True):
            test.assertEqual(offsets, set(itertools.product((-1, 0, 1), repeat=3)))
        # The measured count of pairs within the rounding band, per trial (stderr; asserted above).
        sys.stderr.write(
            f"tet query brute force {precision} ({device}): ambiguous pairs per trial {ambiguous_counts}\n"
        )
    # Dyadic scene: exact boundaries.
    cell = 2.0**-8
    dyadic = {"normal_stiffness": K, "thickness": 2.0**-10, "candidate_padding": 2.0**-10, "normal_smoothing": 2.0**-11}
    growth = 2.0**-9 + 2.0**-11
    top = 2 * cell
    bodies = [
        cube((0.0, 0.0, 0.0), (2, 2, 2), cell),
        cube((cell / 2, cell / 2, top + growth), (1, 1, 1), cell),
        cube((-cell, cell, top + growth + 2.0**-16), (1, 1, 1), cell),
    ]
    for precision in PRECISIONS:
        solver, state, ranges = contact_solver(device, bodies, precision=precision, config=dyadic)
        contact = evaluate_at(solver, state)
        x = state.particle_q.numpy().astype(np.float64)
        definite, ambiguous, _offsets = host_pairs(contact.host_tables, contact.tet_fixed, (x, x), growth, 0.0)
        found = device_pairs(contact)
        with test.subTest(precision=precision, dyadic=True):
            test.assertEqual(len(found), len(set(found)))
            test.assertEqual(set(found), definite | ambiguous)
            # B's bottom vertices lie exactly on the grown boxes of A's top triangles (inside); C's lie 2^-16 m above.
            tables = contact.host_tables
            vertices, offset = tables.vertex_particle, 3 * contact.triangle_count
            to_a = [(s, t) for s, t in found if s >= offset and tables.triangle_tet[t] == 0]
            owners = [next(k for k, (a, b) in enumerate(ranges) if a <= vertices[s - offset] < b) for s, _t in to_a]
            test.assertGreater(owners.count(1), 0)
            test.assertEqual(owners.count(2), 0)


def test_configuration_enters_the_checkpoint_identity(test, device):
    """Enabling tet contact or changing any key changes the configuration digest and rejects an older checkpoint;
    without tet contact the digest equals the PR2 HEAD capture (the PR1 step path)."""
    digests = {}
    base = {"normal_stiffness": K, "thickness": EPS}
    variants = {
        "off": None,
        "base": base,
        "normal_stiffness": {**base, "normal_stiffness": 2.0 * K},
        "thickness": {**base, "thickness": 2.0 * EPS},
        "candidate_capacity": {**base, "candidate_capacity": 1000},
        "support_capacity": {**base, "support_capacity": 1000},
        "candidate_padding": {**base, "candidate_padding": 1.0e-4},
        "normal_smoothing": {**base, "normal_smoothing": 2.0e-4},
    }
    solvers = {}
    for name, config in variants.items():
        solver, state, _ranges = contact_solver(device, cubes(), config=config)
        solvers[name] = (solver, state)
        digests[name] = solver._kinematics.digest.hex()
    test.assertEqual(len(set(digests.values())), len(variants), digests)
    test.assertNotIn("tet_contact", solvers["off"][0]._coupled_config)
    test.assertIsNone(solvers["off"][0]._tet_contact)
    test.assertNotIn("tet_contact", [p.name for p in solvers["off"][0]._problem.producers])
    test.assertEqual(digests["off"], DISABLED_DIGEST["fp64"])
    off_fp32, _state, _ranges = contact_solver(device, cubes(), config=None, precision="fp32")
    test.assertEqual(off_fp32._kinematics.digest.hex(), DISABLED_DIGEST["fp32"])
    solver, state = solvers["base"]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tet.npz"
        solver.save_checkpoint(state, path)
        for name, accepted in (("base", True), ("normal_stiffness", False), ("off", False)):
            other, target = contact_solver(device, cubes(), config=variants[name])[:2]
            before = snapshot(target)
            with test.subTest(checkpoint=name):
                if accepted:
                    other.load_checkpoint(target, path)
                else:
                    with test.assertRaises(ValueError):
                        other.load_checkpoint(target, path)
                    for key, value in before.items():
                        np.testing.assert_array_equal(snapshot(target)[key], value, err_msg=key)


def test_graph_matches_eager(test, device):
    """CUDA production graphs and eager launches give the same steps bit for bit, FP32 and FP64."""
    for precision in PRECISIONS:
        results = {}
        for graph in (False, True):
            solver, state, _ranges = falling_scene(device, precision, CONFIG, graph=graph)
            control = solver.create_control()
            for _ in range(4):
                solver.step(state, state, control, dt=DT)
                test.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
            test.assertGreater(solver._tet_contact._candidate_count, 0)
            results[graph] = snapshot(state)
            if graph:
                segments = solver._tet_contact.graphs.summary()["segments"]
                for name in ("tet_contact_query", "tet_contact_response"):
                    test.assertGreater(segments[name]["replays"], 0, name)
        for name, value in results[False].items():
            with test.subTest(precision=precision, array=name):
                np.testing.assert_array_equal(results[True][name], value, err_msg=name)


def test_slot_order_does_not_change_results(test, device):
    """Permuting the frozen contact slots and reversing each contact's triangle list leaves residual, magnitude,
    force and energy unchanged bit for bit (identity-ordered reductions; order-free nearest triangle)."""
    for precision in PRECISIONS:
        solver, state, _ranges = contact_solver(device, tilted_pair(), precision=precision, config=TILTED)
        contact = evaluate_at(solver, state)
        count = contact._candidate_count
        test.assertGreater(count, 10)
        results = []
        for seed in (None, 1, 2):
            if seed is not None:
                entries = contact.contacts.numpy()
                pairs = contact.pairs.numpy()
                for _s, _target, begin, end in entries[:count]:
                    pairs[begin:end] = pairs[begin:end][::-1]
                entries[:count] = entries[:count][np.random.default_rng(seed).permutation(count)]
                contact.contacts.assign(entries)
                contact.pairs.assign(pairs)
            contact.evaluate(wp.zeros_like(state.particle_q), DT)
            test.assertEqual(tuple(int(v) for v in contact.pool.status.numpy()), (0, 0, 0))
            results.append(
                [
                    a.numpy().copy()
                    for a in (
                        contact.pool.residual.result,
                        contact.pool.magnitude,
                        contact.pool.force.result,
                        contact.pool.energy.result,
                    )
                ]
            )
        test.assertGreater(np.abs(results[0][0]).max(), 0.0)
        for other in results[1:]:
            for expected, actual in zip(results[0], other, strict=True):
                np.testing.assert_array_equal(actual, expected)


def test_far_apart_matches_disabled(test, device):
    """Two cubes 5 mm apart falling side by side (never within reach) step bit for bit as without tet contact."""
    bodies = [cube((0.0, 0.0, 0.0)), cube((1.5e-2, 0.0, 0.0))]
    for precision in PRECISIONS:
        results = []
        for config in (None, CONFIG):
            solver, state, _ranges = contact_solver(
                device, bodies, precision=precision, config=config, gravity=(0.0, 0.0, -9.81)
            )
            control = solver.create_control()
            for _ in range(3):
                solver.step(state, state, control, dt=DT)
                test.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
            if config is not None:
                test.assertEqual(solver._tet_contact._candidate_count, 0)
            results.append({name: getattr(state, name).numpy().copy() for name in ("particle_q", "particle_qd")})
        for name, value in results[0].items():
            with test.subTest(precision=precision, array=name):
                np.testing.assert_array_equal(results[1][name], value)


def test_with_cloth_and_cable_contact(test, device):
    """Tet, cloth and cable contact construct and step together; the tet contact pairs only tet samples with tet
    triangles, and neither cloth nor cable contact touches a tet particle."""
    solver, state, ranges = contact_solver(
        device,
        tilted_pair(),
        config=TILTED,
        cable=True,
        cloth=True,
        cloth_contact={"radius": 0.02, "normal_stiffness": 1e3, "candidate_capacity": 64},
        cable_contact={},
    )
    names = [p.name for p in solver._problem.producers]
    test.assertEqual(names[-3:], ["cloth_contact", "cable_contact", "tet_contact"])
    solver.step(state, state, solver.create_control(), dt=DT)
    test.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
    tet_particles = set(range(ranges[0][0], ranges[-1][1]))
    contact = solver._tet_contact
    count = contact._candidate_count
    test.assertGreater(count, 0)
    candidates = contact.pool.candidates
    used = candidates.force_counts.numpy()[:count]
    rows = candidates.force_rows.numpy()[:count]
    touched = {int(r) // 3 for i in range(count) for r in rows[i, : used[i]]}
    test.assertTrue(touched and touched <= tet_particles)
    test.assertGreater(solver._cable_contact._candidate_count, 0)
    cable_rows = solver._cable_contact.pool.candidates
    cable_used = cable_rows.force_counts.numpy()[: solver._cable_contact._candidate_count]
    cable_touched = {int(r) // 3 for i, n in enumerate(cable_used) for r in cable_rows.force_rows.numpy()[i, :n]}
    test.assertFalse(cable_touched & tet_particles)
    cloth = solver._cloth_contact
    cloth_used = cloth.pool.candidates.force_counts.numpy()[: cloth._candidate_count]
    cloth_touched = {
        int(r) // 3 for i, n in enumerate(cloth_used) for r in cloth.pool.candidates.force_rows.numpy()[i, :n]
    }
    test.assertGreater(cloth._candidate_count, 0)
    test.assertFalse(cloth_touched & tet_particles)


def test_invalid_configuration_names_the_field(test, device):
    """Fewer than two tets, unknown keys and invalid values are rejected at construction naming the field."""
    one, _ranges, _cables, _cloths = tet_model(device, [cube((0.0, 0.0, 0.0))])
    with test.assertRaisesRegex(ValueError, "at least two tet bodies; the Model has 1"):
        make_solver(one, tet_contact=CONFIG)
    model, _ranges, _cables, _cloths = tet_model(device, cubes())
    base = {"normal_stiffness": K, "thickness": EPS}
    for config, pattern, precision in (
        ("on", "dict", "fp64"),
        ({**base, "mu": 0.1}, r"Unknown tet contact fields: \['mu'\]", "fp64"),
        ({"thickness": EPS}, "requires normal_stiffness", "fp64"),
        ({"normal_stiffness": K}, "requires thickness", "fp64"),
        ({**base, "normal_stiffness": 0.0}, "normal_stiffness", "fp64"),
        ({**base, "normal_stiffness": -1.0}, "normal_stiffness", "fp64"),
        ({**base, "normal_stiffness": float("nan")}, "normal_stiffness", "fp64"),
        ({**base, "normal_stiffness": True}, "normal_stiffness", "fp64"),
        ({**base, "normal_stiffness": 1e300}, "normal_stiffness", "fp32"),
        ({**base, "thickness": 0.0}, "thickness", "fp64"),
        ({**base, "thickness": "0.5 mm"}, "thickness", "fp64"),
        ({**base, "candidate_padding": -1.0e-3}, "candidate_padding", "fp64"),
        ({**base, "normal_smoothing": -1.0e-4}, "normal_smoothing", "fp64"),
        ({**base, "candidate_capacity": -1}, "candidate_capacity", "fp64"),
        ({**base, "candidate_capacity": 1.5}, "candidate_capacity", "fp64"),
        ({**base, "candidate_capacity": 2**30}, "candidate_capacity", "fp64"),
        ({**base, "support_capacity": -1}, "support_capacity", "fp64"),
        ({**base, "support_capacity": True}, "support_capacity", "fp64"),
    ):
        with test.subTest(config=config), test.assertRaisesRegex(ValueError, pattern):
            make_solver(model, tet_contact=config, precision=precision)
    # Zero padding and zero capacities are accepted (zero capacity reports any contact as overflow).
    make_solver(model, tet_contact={**base, "candidate_padding": 0.0, "candidate_capacity": 0, "support_capacity": 0})


def test_initial_intersections(test, device):
    """Intersecting bodies are rejected at construction, create_state(source=...) and reset_state naming tets,
    triangles and depth (reset leaves the state unchanged); pre-compressed samples are reported, with a warning at
    construction."""
    overlapping = cubes(gap=-1.0e-3)
    model, _ranges, _cables, _cloths = tet_model(device, overlapping)
    with test.assertRaises(TetIntersectionError) as raised:
        make_solver(model, tet_contact=CONFIG)
    message = str(raised.exception)
    for word in ("tet 1", "tet 0", "triangle", "depth", "must start with a gap"):
        test.assertIn(word, message)
    solver, state, ranges = contact_solver(device, cubes(gap=2.0e-3))
    test.assertEqual(solver.tet_contact_report, ())
    moved = model.state()
    x = state.particle_q.numpy().astype(np.float64)
    shifted = x.copy()
    shifted[ranges[1][0] : ranges[1][1], 2] -= 3.0e-3
    moved.particle_q.assign(shifted.astype(np.float32))
    with test.assertRaisesRegex(TetIntersectionError, "tet 1 .*intersect|intersect.* tet 1"):
        solver.create_state(dt=DT, source=moved)
    before = snapshot(state)
    state.particle_q.assign(shifted.astype(state.particle_q.numpy().dtype))
    edited = snapshot(state)
    with test.assertRaisesRegex(TetIntersectionError, "tet"):
        solver.reset_state(state, dt=DT)
    for name, value in edited.items():
        np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)
    state.particle_q.assign(before["particle_q"])
    solver.reset_state(state, dt=DT)
    # Pre-compressed: the planar press at 0.25 mm lists every facing sample (192 triangle, 50 vertex) at d = g.
    gap = 2.5e-4
    model, _ranges, _cables, _cloths = tet_model(device, plates(gap))
    with test.assertWarnsRegex(RuntimeWarning, "242 sample"):
        pressed = make_solver(model, tet_contact=CONFIG)
    report = pressed.tet_contact_report
    test.assertEqual(len(report), 242)
    test.assertEqual({(row["source_tet"], row["target_tet"]) for row in report}, {(0, 1), (1, 0)})
    distances = np.array([row["distance_m"] for row in report])
    np.testing.assert_allclose(distances, gap, rtol=1e-4)
    test.assertEqual(sum(row["sample"] >= 3 * pressed._tet_contact.triangle_count for row in report), 50)
    pressed.create_state(dt=DT)
    test.assertEqual(len(pressed.tet_contact_report), 242)


def test_energy_residual_and_tangent(test, device):
    """FP64: the producer's energy and residual match central differences over every dynamic coordinate of the
    contact supports; the assembled tangent is the non-negative Gauss-Newton sum of w J J^T (symmetric positive
    semidefinite) and every contact's weights are (w >= 0, 0, 0)."""
    solver, state, _ranges = contact_solver(device, tilted_pair(), config=TILTED)
    contact = evaluate_at(solver, state)
    count = contact._candidate_count
    candidates = contact.pool.candidates
    weights = candidates.weights.numpy()[:count]
    test.assertTrue((weights[:, 0] >= 0).all())
    test.assertTrue((weights[:, 1:] == 0).all())
    _samples, _targets, loads = slot_loads(contact)
    test.assertGreater(int((loads > 0).sum()), 20)
    residual = contact.pool.residual.result.numpy().copy()
    rows = np.asarray(solver._actors.maps["particle_to_global"])
    particles = np.unique(
        [
            int(r) // 3
            for i in range(count)
            for r in candidates.force_rows.numpy()[i, : candidates.force_counts.numpy()[i]]
        ]
    )
    h = 1.0e-9
    steps = np.zeros((solver.model.particle_count, 3))
    checked = 0
    for p in particles:
        for axis in range(3):
            if rows[p] < 0:
                continue
            energies = []
            for sign in (1.0, -1.0):
                steps[p, axis] = sign * h
                contact.evaluate(wp.array(steps, dtype=wp.vec3d, device=device), DT)
                energies.append(float(contact.energy.numpy()[0]))
            steps[p, axis] = 0.0
            expected = (energies[0] - energies[1]) / (2.0 * h)
            actual = residual[rows[p] + axis]
            test.assertAlmostEqual(actual, expected, delta=1e-6 * max(abs(expected), 1e-9) + 1e-12)
            checked += 1
    test.assertGreater(checked, 20)
    contact.evaluate(wp.zeros_like(state.particle_q), DT)
    records = contact.pool.records
    n = int(records.triplet_count.numpy()[0])
    size = solver._layout.scalar_dof_count
    matrix = np.zeros((size, size))
    np.add.at(
        matrix,
        (records.triplet_rows.numpy()[:n], records.triplet_columns.numpy()[:n]),
        records.triplet_values.numpy()[:n],
    )
    expected = np.zeros((size, size))
    columns = candidates.columns.numpy()[:count]
    factors = candidates.factors.numpy()[:count, 0]
    supports = candidates.support_counts.numpy()[:count]
    for i in range(count):
        k = supports[i]
        j = factors[i, :k]
        expected[np.ix_(columns[i, :k], columns[i, :k])] += weights[i, 0] * np.outer(j, j)
    np.testing.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max())
    np.testing.assert_allclose(matrix, matrix.T, rtol=0.0, atol=1e-12 * np.abs(matrix).max())
    test.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(), -1e-9 * np.abs(matrix).max())


def test_candidates_stay_frozen_within_trials(test, device):
    """Candidates refresh only at Newton iterates, never during a line-search trial: every evaluation of one
    candidate generation sees the same contact slots and triangle lists."""
    solver, state, _ranges = contact_solver(
        device,
        cubes(2.0e-4),
        gravity=(0.0, 0.0, -9.81),
        velocity=[(0.0, 0.0, 0.0), (0.0, 0.0, -0.3)],
        fixed=(0,),
        newton_max_iterations=20,
    )
    contact = solver._tet_contact
    calls = {"trials": 0, "refreshes": 0, "refreshes_in_trial": 0, "in_trial": False}
    trial, refresh, evaluate = solver._problem.evaluate_trial, contact.refresh, contact.evaluate
    seen = {}

    def recording(steps, dt):
        count = contact._candidate_count
        entries = contact.contacts.numpy()[:count].copy()
        lists = [contact.pairs.numpy()[b:e].copy() for _s, _t, b, e in entries]
        seen.setdefault(contact.candidate_generation, []).append((entries, lists))
        evaluate(steps, dt)

    def trial_evaluation(*args, **kwargs):
        calls["trials"] += 1
        calls["in_trial"] = True
        try:
            return trial(*args, **kwargs)
        finally:
            calls["in_trial"] = False

    def counted_refresh(x):
        calls["refreshes"] += 1
        calls["refreshes_in_trial"] += int(calls["in_trial"])
        return refresh(x)

    with (
        mock.patch.object(solver._problem, "evaluate_trial", trial_evaluation),
        mock.patch.object(contact, "refresh", counted_refresh),
        mock.patch.object(contact, "evaluate", recording),
    ):
        solver.step(state, state, solver.create_control(), dt=DT)
    test.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
    test.assertGreater(calls["trials"], 0)
    test.assertGreater(calls["refreshes"], 1)
    test.assertEqual(calls["refreshes_in_trial"], 0)
    test.assertGreater(max(len(items) for items in seen.values()), 1)
    for generation, items in seen.items():
        entries, lists = items[0]
        test.assertGreater(len(entries), 0)
        for other_entries, other_lists in items[1:]:
            np.testing.assert_array_equal(other_entries, entries, err_msg=str(generation))
            for a, b in zip(other_lists, lists, strict=True):
                np.testing.assert_array_equal(a, b)


def test_existing_pools_keep_fifteen_force_terms(test, device):
    """The pool's force width defaults to 15 (spatial, cloth and cable pools unchanged) and is a validated
    parameter; the tet contact pool has 18 support columns and 18 force terms."""
    for dtype in (wp.float32, wp.float64):
        pool = _ContactPool(4, 6, 5, 8, 3, 64, dtype, device)
        test.assertEqual(pool.force_terms, 15)
        test.assertEqual(pool.candidates.force_rows.shape, (5, 15))
        test.assertEqual(pool.records.f_values.shape, (75,))
        wide = _ContactPool(4, 6, 5, 8, 3, 64, dtype, device, force_terms=18)
        test.assertEqual(wide.candidates.forces.shape, (5, 18))
        for value in (0, -1, 1.5, True):
            with test.subTest(force_terms=value), test.assertRaisesRegex(ValueError, "force_terms"):
                _ContactPool(4, 6, 5, 8, 3, 64, dtype, device, force_terms=value)
    solver, _state, _ranges = contact_solver(device, cubes())
    test.assertEqual((solver._tet_contact.pool.max_support, solver._tet_contact.pool.force_terms), (18, 18))
    test.assertEqual(solver._contact.pool.force_terms, 15)


def test_fixed_tet_is_an_obstacle(test, device):
    """A fully fixed tet takes part as an obstacle: its samples and triangles act, but supports and residual lie
    on the moving tet's rows only (forces on fixed particles are still reported); two fixed tets get no
    candidates (plan K4)."""
    bodies = cubes(gap=2.0e-4)
    solver, state, ranges = contact_solver(device, bodies, fixed=(0,))
    contact = evaluate_at(solver, state)
    count = contact._candidate_count
    _samples, targets, loads = slot_loads(contact)
    test.assertTrue({0, 1} <= set(targets[loads > 0].tolist()))
    rows = np.asarray(solver._actors.maps["particle_to_global"])
    columns = contact.pool.candidates.columns.numpy()[:count]
    supports = contact.pool.candidates.support_counts.numpy()[:count]
    moving = {int(r) + a for r in rows[ranges[1][0] : ranges[1][1]] for a in range(3)}
    used = {int(c) for i in range(count) for c in columns[i, : supports[i]]}
    test.assertTrue(used and used <= moving)
    force = contact.pool.force.result.numpy().reshape(-1, 3)
    test.assertGreater(np.abs(force[ranges[0][0] : ranges[0][1]]).max(), 0.0)
    # A third, moving cube far away keeps a dynamic tet in the scene.
    both, both_state, _ranges = contact_solver(device, [*bodies, cube((0.1, 0.0, 0.0))], fixed=(0, 1))
    evaluate_at(both, both_state)
    test.assertEqual(both._tet_contact._candidate_count, 0)


def test_deep_predictor_sets_no_flag(test, device):
    """A valid but deep inertial predictor (the upper cube moving 2.5 mm into the lower one within one step) sets
    no tet contact flag at iteration 0: samples inside the other tet keep their winding-number sign and are pushed
    out, samples beyond the candidate reach carry no force, and the step does not fail on tet contact geometry."""
    solver, state, _ranges = contact_solver(
        device,
        cubes(gap=5.0e-4),
        velocity=[(0.0, 0.0, 0.0), (0.0, 0.0, -3.0)],
        fixed=(0,),
        newton_max_iterations=20,
        publish_policy="current_iterate",
    )
    contact = solver._tet_contact
    first = {}
    evaluate = contact.evaluate

    def recording(steps, dt):
        evaluate(steps, dt)
        if not first:
            first["flags"] = int(contact.flags.numpy()[0])
            first["status"] = tuple(int(v) for v in contact.pool.status.numpy())
            samples, _targets, loads = slot_loads(contact)
            first["loaded"] = int((loads > 0).sum())
            # load = k w (eps - d) beyond the smoothing band, so load > k w eps means d < 0 (inside the other tet).
            first["inside"] = int((loads > K * EPS * slot_weights(contact, samples)).sum())

    with mock.patch.object(contact, "evaluate", recording):
        solver.step(state, state, solver.create_control(), dt=DT)
    test.assertEqual(first["flags"], 0)
    test.assertEqual(first["status"], (0, 0, 0))
    test.assertGreater(first["loaded"], 0)
    test.assertGreater(first["inside"], 0)
    reason = solver.last_stats.failure_reason or ""
    test.assertNotIn("tet contact", reason)
    test.assertNotEqual(solver.last_stats.status, solver.Status.NONFINITE)


class TestMonolithicContactTet(unittest.TestCase):
    pass


devices = get_test_devices()
for _test in (
    test_sample_weights_partition_the_area,
    test_planar_press_load,
    test_translation_changes_load_boundedly,
    test_capacity_overflow_rolls_back,
    test_far_coordinates_fail_as_nonfinite,
    test_candidate_query_matches_brute_force,
    test_configuration_enters_the_checkpoint_identity,
    test_slot_order_does_not_change_results,
    test_far_apart_matches_disabled,
    test_with_cloth_and_cable_contact,
    test_invalid_configuration_names_the_field,
    test_initial_intersections,
    test_energy_residual_and_tangent,
    test_candidates_stay_frozen_within_trials,
    test_existing_pools_keep_fifteen_force_terms,
    test_fixed_tet_is_an_obstacle,
    test_deep_predictor_sets_no_flag,
):
    add_function_test(TestMonolithicContactTet, _test.__name__, _test, devices=devices)
add_function_test(
    TestMonolithicContactTet, "test_graph_matches_eager", test_graph_matches_eager, devices=get_cuda_test_devices()
)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
