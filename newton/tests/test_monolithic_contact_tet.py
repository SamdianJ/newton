# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact between different tet bodies inside the monolithic transaction (P9e PR3a, PR3s): configuration,
sample weights, candidates, the soft-minimum response, pool lifecycle and the initial intersection rule.

Plan items (dev/monolithic/P9e/plan.md, PR3a): 1 capacity overflow rolls back, 2 checkpoint identity, 3 graph
matches eager (CUDA only), 4 slot order, 5 disabled and far-apart scenes, 6 with cloth and cable contact, 7 invalid
configuration, 8 initial intersections, 9 energy, residual and tangent, 10 frozen candidates within trials, 11 the
existing pools keep 15 force terms. Also: the vertex-sample weight rule against the PR2 planar press and
half-triangle translation configurations, a fully fixed tet as an obstacle (K4), and the flags at a deep inertial
predictor. PR3s (soft-minimum distance): 1 the concave crease converges, 3 one-term windows equal PR3a bit for bit,
4 the soft minimum against the FP64 oracle with continuity and finite differences, 9 merged support columns, the
support width and the truncation counter.
"""

import gc
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import tet_contact as tet_contact_module
from newton._src.solvers.monolithic.contact_pool import _ContactPool
from newton._src.solvers.monolithic.tet_contact import (
    DISTANCE_SMOOTHING,
    DISTANCE_TAPER,
    DISTANCE_TERMS,
    DISTANCE_WINDOW,
    SUPPORT_WIDTH,
    TARGET_VERTICES,
    VERTEX_FRACTION,
    _term_point,
    _window,
    sample_weights,
)
from newton._src.solvers.monolithic.tet_contact_geometry import P1Q3, TetIntersectionError
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import DENSITY, cable_input, strands
from newton.tests.test_monolithic_contact_tet_geometry import fixture_body, grid_body, rotation
from newton.tests.test_monolithic_material_state import snapshot
from newton.tests.test_monolithic_tet_attachment import capture, dense_tangent
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices
from scripts.monolithic_reference import tet_contact_criteria
from scripts.monolithic_reference import tet_contact_oracle as oracle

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
#: Soft-minimum constants for the oracle (``tet_contact_oracle.soft_min``).
SOFTMIN = {"kappa": DISTANCE_SMOOTHING, "window": DISTANCE_WINDOW, "terms": DISTANCE_TERMS, "taper": DISTANCE_TAPER}
#: Pool records of the one-term contacts of ``tilted_pair`` (TILTED; ``one_term_digest``) captured at PR3a HEAD
#: 0c76d2f2 on the CPU (``PYTHONPATH`` at an export of that commit) for the 29 contacts the PR3s code finds with one
#: window term, keyed by the Warp version whose CPU code generator compiled the kernels and the machine architecture:
#: a digest pins the compiled arithmetic, so another Warp version, architecture (or a GPU, whose ptxas may contract
#: differently per architecture) is not compared with it.
ONE_TERM_DIGEST_CPU = {
    ("1.17.0", "x86_64"): {
        "fp64": "9ba37d6a2c27e6f8c5935b67a852b9dcf953de68f5c8e8d3d50a39a7d0d8c6b2",
        "fp32": "7723b887e056316fe22f7abe1a02c1b8fadb321a34a52a354b88edbec383ee43",
    },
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
    device,
    bodies,
    *,
    ground=False,
    gravity=(0.0, 0.0, 0.0),
    fixed=(),
    fixed_particles=(),
    velocity=None,
    cable=False,
    cloth=False,
):
    """Bodies as soft meshes (optionally fixed bodies, fixed particles or moving bodies), with a ground plane, a far pressed cable pair (the lower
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
    for i in fixed_particles:
        builder.particle_mass[i] = 0.0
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
    # Solvers hold reference cycles: free the earlier ones first, so the file keeps a bounded footprint (a tet
    # contact pool of 4096 slots reserves about 0.9 GB of triplets on the CPU).
    gc.collect()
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
        key: options.pop(key)
        for key in ("ground", "gravity", "fixed", "fixed_particles", "velocity", "cable", "cloth")
        if key in options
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


def slot_sample(contact, s):
    """(particles, barycentrics, weight) of sample s."""
    triangles = 3 * contact.triangle_count
    tables = contact.host_tables
    if s < triangles:
        return tables.triangles[s // 3], P1Q3[s % 3], contact.weights["triangle"][s // 3]
    return [tables.vertex_particle[s - triangles]], [1.0], contact.weights["vertex"][s - triangles]


def contact_references(contact, bodies, ranges, x):
    """FP64 oracle response (``tet_contact_oracle.soft_min_response``) of every frozen contact at positions x, on
    its frozen triangle list, the sign from the target body's winding number, over the solver's dynamic particles."""
    count = contact._candidate_count
    entries = contact.contacts.numpy()[:count]
    pairs = contact.pairs.numpy()
    x = np.asarray(x, dtype=np.float64)
    targets = [oracle.Body(x[a:b], tets) for (a, b), (_vertices, tets) in zip(ranges, bodies, strict=True)]
    dynamic = np.flatnonzero(contact.rows.numpy() >= 0)
    references = []
    for s, target, begin, end in entries:
        particles, beta, weight = slot_sample(contact, s)
        point = np.asarray(beta, dtype=np.float64) @ x[np.atleast_1d(particles)]
        a, b = ranges[target]
        sign = -1.0 if oracle.winding_number(point[None], x[a:b], targets[target])[0] > 0.5 else 1.0
        triangles = contact.host_tables.triangles[pairs[begin:end]]
        references.append(
            oracle.soft_min_response(
                particles,
                beta,
                x,
                triangles,
                sign,
                weight,
                contact.thickness,
                contact.stiffness,
                contact.smoothing,
                dynamic=dynamic,
                **SOFTMIN,
            )
        )
    return references


def reference_slot_load(reference):
    """``slot_loads``' value of a contact from its oracle response: |load sum_j beta_j J_j| over the sample's own
    particles, i.e. load |sum_t c_t e_t|."""
    return reference["load"] * np.linalg.norm(reference["jacobian"][: reference["own"]].sum(axis=0))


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
    """PR2 planar press with the vertex samples: two aligned 20 x 20 mm plates at gap g < eps. Every loaded slot
    carries k w (eps - D), D the soft minimum over its frozen triangles (oracle). The triangle samples see one
    triangle (D = g), so each direction's triangle samples load exactly k (eps - g) 0.5 (1 - alpha) A, A the facing
    face area from the mesh alone on the Model's (FP32-rounded) positions. Each vertex sample faces a vertex of the
    other plate, whose triangles tie at d = g: D = g - kappa log m (plan K19, no merging of ties), so the vertex
    samples load k (eps - g) 0.5 alpha (A + R) plus k sum w (g - D) with 0 <= g - D <= kappa log m; R are the rim
    shares of the side triangles (R = A / 2 here). Every load is normal to the plates and only the facing samples
    (192 triangle, 50 vertex) are loaded."""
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
            loaded = loads > 0
            references = contact_references(contact, bodies, ranges, x)
            soft = np.array([r["D"] for r in references])
            terms = np.array([len(r["rows"]) for r in references])
            weights = slot_weights(contact, samples)
            alpha = VERTEX_FRACTION
            g = bottom - top
            scale = K * (EPS - g)
            tolerance = 1e-12 if precision == "fp64" else 2e-5
            np.testing.assert_allclose(loads[loaded], K * weights[loaded] * (EPS - soft[loaded]), rtol=tolerance)
            test.assertTrue((terms[loaded & triangles] == 1).all())
            test.assertTrue((terms[loaded & ~triangles] >= 2).all())
            offset = g - soft[loaded & ~triangles]
            bound = DISTANCE_SMOOTHING * np.log(terms[loaded & ~triangles])
            test.assertTrue((offset >= -1e-12 * g).all() and (offset <= bound + 1e-12 * g).all())
            for target, area, rim in ((1, area_l, rim_l), (0, area_u, rim_u)):
                mine = targets == target
                vertex = mine & ~triangles & loaded
                test.assertAlmostEqual(
                    loads[mine & triangles].sum() / (scale * 0.5 * (1.0 - alpha) * area), 1.0, delta=tolerance
                )
                expected = scale * 0.5 * alpha * (area + rim) + K * (weights[vertex] * (g - soft[vertex])).sum()
                test.assertAlmostEqual(loads[vertex].sum() / expected, 1.0, delta=tolerance)
            test.assertEqual(int((loads[triangles] > 0).sum()), 192)
            test.assertEqual(int((loads[~triangles] > 0).sum()), 50)
            force = contact.pool.force.result.numpy().reshape(-1, 3).astype(np.float64)
            lower_force, upper_force = (force[a:b] for a, b in ranges)
            test.assertAlmostEqual(-lower_force[:, 2].sum() / loads.sum(), 1.0, delta=tolerance)
            test.assertAlmostEqual(upper_force[:, 2].sum() / loads.sum(), 1.0, delta=tolerance)
            test.assertLessEqual(np.abs(force[:, :2]).max(), 1e-6 * np.abs(force).max())


def test_translation_changes_load_boundedly(test, device):
    """PR2 half-triangle translation with the vertex samples: a 10 x 10 mm plate at gap g over the 40 mm cube_r1
    top face, also turned 30 degrees, shifted by half a 10 mm target triangle. Every slot's load (the force on the
    sample's particles) equals the oracle's k w phi'(eps - D) |sum_t c_t e_t| on its frozen triangles.
    Plate-to-cube: every plate sample, vertex samples included, sees the flat face at nearest distance g, and the
    soft minimum lies within kappa log m below it, so the penalty loads k w (eps - D) (from the energies, all in the
    linear band) sum to between k (eps - g) 0.5 (A + alpha R) of the plate's bottom face from its (FP32-rounded)
    mesh alone and that plus k kappa log M 0.5 (A + alpha R) (M = ``DISTANCE_TERMS``); between the two positions
    they differ by at most that offset and the rounding of the plate's rest area. (A sample near a triangle edge of
    the flat face also sees the neighbour triangle, whose direction is tilted: its force tilts by a small angle.)
    Cube-to-plate: the load changes at most
    by k eps sum(w) over the cube's top samples (triangle and vertex samples) that are neither under the plate
    footprint at both positions nor at least eps outside it at both (a sample under it keeps nearest distance g,
    one at least eps outside has nearest distance >= eps and no load, and every load is at most k w eps since
    d >= 0), plus 2 k kappa log M sum(w) over the others (the soft minimum moves D by at most kappa log M and the
    penalty's slope is at most 1.5)."""
    gap = 2.0e-4
    lower = fixture_body("soft_cube_40mm/cube_r1.npz")
    half = 5.0e-3
    vertex_strips = 0
    offset_bound = DISTANCE_SMOOTHING * np.log(DISTANCE_TERMS)
    for degrees in (0.0, 30.0):
        plate_vertices, plate_tets = grid_body((2, 2, 1), 5.0e-3, origin=(-5.0e-3, -5.0e-3, 0.0))
        plate_vertices = plate_vertices @ rotation((0, 0, 1), degrees).T + (1.3e-3, -2.2e-3, 2.0e-2 + gap)
        for shift in ((half, 0.0, 0.0), (0.0, half, 0.0), (half, half, 0.0)):
            loads, points, expected = [], [], []
            for offset in (np.zeros(3), np.asarray(shift)):
                bodies = [lower, (plate_vertices + offset, plate_tets)]
                solver, state, ranges = contact_solver(device, bodies)
                contact = evaluate_at(solver, state)
                test.assertEqual(tuple(int(v) for v in contact.pool.status.numpy()), (0, 0, 0))
                samples, targets, slot = slot_loads(contact)
                x = solver.model.particle_q.numpy().astype(np.float64)
                references = contact_references(contact, bodies, ranges, x)
                np.testing.assert_allclose(slot, [reference_slot_load(r) for r in references], rtol=1e-12, atol=0.0)
                # Penalty load k w (eps - d) = sqrt(2 E w k) in the linear band.
                energy = contact.pool.candidates.energy.numpy()[: contact._candidate_count, 0].astype(np.float64)
                penalty = np.sqrt(2.0 * energy * slot_weights(contact, samples) * K)
                loads.append({0: float(penalty[targets == 0].sum()), 1: float(slot[targets == 1].sum())})
                points.append((solver, state))
                plate = x[ranges[1][0] : ranges[1][1]]
                bottom = plate[:, 2].min()
                area, rim = face_and_rim(plate, plate_tets, bottom)
                cube_top = x[ranges[0][0] : ranges[0][1], 2].max()
                expected.append((K * (EPS - (bottom - cube_top)), 0.5 * (area + VERTEX_FRACTION * rim)))
            with test.subTest(degrees=degrees, shift=shift):
                # Target 0 (the cube) receives the plate's samples.
                for load, (scale, weight) in zip(loads, expected, strict=True):
                    test.assertGreaterEqual(load[0], scale * weight * (1.0 - 1e-12))
                    test.assertLessEqual(load[0], (scale + K * offset_bound) * weight * (1.0 + 1e-12))
                test.assertLessEqual(
                    abs(loads[1][0] - loads[0][0]), K * offset_bound * expected[0][1] + 1e-6 * loads[0][0]
                )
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
                bound = K * EPS * weights[strip].sum() + 2.0 * K * offset_bound * weights[own & unchanged].sum()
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
            slots, pairs, support = (int(v) for v in contact.excess.numpy())
            test.assertEqual(support, 0)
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


def test_far_coordinates_fail_and_roll_back(test, device):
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
    # The soft-minimum constants (module constants, not keys) are part of the identity (plan K16).
    identity = json.loads(bytes(solvers["base"][0]._tet_contact.identity).decode())
    test.assertEqual(
        {key: identity[key] for key in ("distance_smoothing", "distance_window", "distance_terms", "distance_taper")},
        {
            "distance_smoothing": DISTANCE_SMOOTHING,
            "distance_window": DISTANCE_WINDOW,
            "distance_terms": DISTANCE_TERMS,
            "distance_taper": DISTANCE_TAPER,
        },
    )
    test.assertEqual(identity["support_width"], SUPPORT_WIDTH)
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
            # Loaded contacts with several soft-minimum terms take part (plan PR3s test 10).
            test.assertGreaterEqual(solver._tet_contact.window_statistics()["max_terms"], 2)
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
    force and energy unchanged bit for bit (identity-ordered reductions; order-free nearest triangle and soft-minimum
    window, summed in triangle order), with loaded contacts of up to six window terms in the scene."""
    for precision in PRECISIONS:
        solver, state, _ranges = contact_solver(device, tilted_pair(), precision=precision, config=TILTED)
        contact = evaluate_at(solver, state)
        count = contact._candidate_count
        test.assertGreater(count, 10)
        test.assertEqual(contact.window_statistics()["max_terms"], DISTANCE_TERMS)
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


def test_averaged_exact_tets_beside_contact_and_cloth(test, device):
    """FP64: tet contact adds the same energy, residual and tangent to volume-averaged tets with the exact tangent as
    to plain ones, beside a compressed cloth with its own exact tangent; without the contact, whose tangent is
    Gauss-Newton, the whole tangent is the derivative of the residual, the cloth's rows included. Steps with all of
    them converge in both precisions."""
    config = {**TILTED, "candidate_capacity": 1024}
    exact = {"tet_search_tangent": "exact", "cloth_search_tangent": "exact"}
    model, ranges, _, cloths = tet_model(device, tilted_pair(), cloth=True)
    rng = np.random.default_rng(1)
    source = model.state()
    positions, tets = source.particle_q.numpy(), slice(ranges[0][0], ranges[-1][1])
    positions[tets] += rng.uniform(-1.0e-4, 1.0e-4, positions[tets].shape).astype(np.float32)
    sheets = positions[tets.stop :].reshape(-1, 3, 3)
    sheets += 0.05 * (sheets.mean(axis=1, keepdims=True) - sheets)  # 5 % shorter: the membrane pushes
    source.particle_q.assign(positions)

    def assembled(average, contact, **forms):
        solver = make_solver(
            model, tet_contact=config if contact else None, cloths=cloths, tet_volume_average=average, **exact | forms
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # pre-compressed samples
            capture(solver, solver.create_state(dt=DT, source=source), DT)
        problem, count = solver._problem, solver._layout.scalar_dof_count
        energy, residual, _ = problem.evaluate_accepted(DT)
        energy, residual = float(energy), residual.numpy().copy()
        problem.linearize(0, search=True)
        operator = solver._linear._material_operator
        test.assertEqual(operator is not None, average)
        tangent = dense_tangent(solver) + (operator.dense() if average else 0.0)
        if not contact and not forms:
            step, direction = 1.0e-8, np.random.default_rng(2).uniform(-1, 1, count)
            values = []
            for sign in (1.0, -1.0):
                solver._delta.assign(sign * step * direction)
                solver._take_trial(1.0, DT)
                values.append(problem.evaluate(solver._trial, DT, build_tangent=False)[1].numpy().copy())
            expected = (values[0] - values[1]) / (2 * step)
            np.testing.assert_allclose(tangent @ direction, expected, rtol=0, atol=1e-9 * np.abs(expected).max())
        return energy, residual, tangent

    both, averaged, touching, plain = (
        assembled(average, contact) for average, contact in ((True, True), (True, False), (False, True), (False, False))
    )
    projected = assembled(False, False, cloth_search_tangent="projected")[2]
    changed = np.abs(projected - plain[2])
    rows = slice(3 * tets.stop, None)
    test.assertGreater(changed[rows, rows].max(), 1e-3 * np.abs(plain[2][rows, rows]).max())
    test.assertEqual(changed[: rows.start].max(), 0.0)
    for name, *parts in zip(("energy", "residual", "tangent"), both, averaged, touching, plain, strict=True):
        with_both, with_average, with_contact, without = (np.asarray(part) for part in parts)
        added = with_contact - without
        scale = np.abs(with_both).max()
        with test.subTest(quantity=name):
            test.assertGreater(np.abs(added).max(), 0.01 * scale)
            test.assertGreater(np.abs(with_average - without).max(), 0.01 * scale)
            np.testing.assert_allclose(with_both - with_average, added, rtol=0, atol=1e-12 * scale)
    for precision in PRECISIONS:
        solver = make_solver(
            model, precision=precision, tet_contact=config, cloths=cloths, tet_volume_average=True, **exact
        )
        with warnings.catch_warnings(), test.subTest(precision=precision):
            warnings.simplefilter("ignore", RuntimeWarning)
            state, control = solver.create_state(dt=DT, source=source), solver.create_control()
            for _ in range(5):
                solver.step(state, state, control, dt=DT)
                test.assertTrue(solver.last_stats.converged, solver.last_stats)
            test.assertGreater(solver._tet_contact._candidate_count, 0)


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
    contact supports. The assembled tangent is the sum over contacts of w_k f_k f_k^T: the non-negative Gauss-Newton
    term w phi'' J J^T (factor 0) and, outside the target (s > 0) with several window terms, the soft minimum's
    curvature (tau load / kappa) Cov_p(J_t) (factors 1 and 2, plan K17); it equals the oracle's Gauss-Newton term
    plus the positive semidefinite part it keeps, and it is symmetric positive semidefinite. Factor weights are
    >= 0; factors 1 and 2 are zero for a sample inside the target or with one window term."""
    bodies = tilted_pair()
    solver, state, ranges = contact_solver(device, bodies, config=TILTED)
    contact = evaluate_at(solver, state)
    count = contact._candidate_count
    candidates = contact.pool.candidates
    weights = candidates.weights.numpy()[:count]
    terms = contact.window_terms.numpy()[:count]
    references = contact_references(contact, bodies, ranges, state.particle_q.numpy())
    outside = np.array([r["d"] > 0 for r in references])
    test.assertTrue((weights >= 0).all())
    curved = (weights[:, 1:] > 0).any(axis=1)
    test.assertGreater(int(curved.sum()), 0)
    test.assertFalse((curved & ~(outside & (terms >= 2))).any())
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
    # kappa / 100: small against the soft-minimum scale; at 1e-9 the energy's rounding (~1e-21 J) reaches 1e-12.
    h = 1.0e-8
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
    factors = candidates.factors.numpy()[:count]
    supports = candidates.support_counts.numpy()[:count]
    for i in range(count):
        k = supports[i]
        for component in range(3):
            f = factors[i, component, :k]
            expected[np.ix_(columns[i, :k], columns[i, :k])] += weights[i, component] * np.outer(f, f)
    scale = np.abs(expected).max()
    np.testing.assert_allclose(matrix, expected, rtol=1e-12, atol=1e-12 * scale)
    reference = np.zeros((size, size))
    for r in references:
        dofs = np.array([rows[v] + axis if rows[v] >= 0 else -1 for v in r["support"] for axis in range(3)])
        dynamic = dofs >= 0
        block = r["coefficient"] * np.outer(r["jacobian"].ravel(), r["jacobian"].ravel()) + r["curvature"]
        reference[np.ix_(dofs[dynamic], dofs[dynamic])] += block[np.ix_(dynamic, dynamic)]
    np.testing.assert_allclose(matrix, reference, rtol=0.0, atol=1e-11 * scale)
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
    parameter; the tet contact pool is one pool of ``SUPPORT_WIDTH`` support columns and force terms for both sample
    kinds (plan K20, K21)."""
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
    pool = solver._tet_contact.pool
    test.assertEqual((pool.max_support, pool.force_terms), (SUPPORT_WIDTH, SUPPORT_WIDTH))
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


#: Tet contact of the crease fixture: a stiff contact, so the pre-compressed apex is pushed up hard.
CREASE = {"normal_stiffness": 1.0e7, "thickness": EPS, "candidate_capacity": 4096}


def crease_scene(slope, offset, gap=3.0e-4):
    """A fixed 10 mm cube (2 x 2 x 2 Kuhn cells) whose top-face vertices are raised by ``slope`` |x - y|: a valley
    (``slope`` > 0) or a ridge (< 0) along the Kuhn diagonal x = y, every top triangle still planar. Above it a steep
    square pyramid of four tets with its apex down above the middle of the crease edge (2.5, 2.5) mm, moved by
    ``offset`` across the crease along (1, -1)/sqrt(2), at ``gap`` (< eps: pre-compressed); its base is fixed and its
    apex free, so the apex vertex sample is pushed up by contact and held laterally by the tets. Mirror-symmetric
    about x = y when ``offset`` is 0."""
    lower, lower_tets = grid_body((2, 2, 2), 5.0e-3)
    top = lower[:, 2] == lower[:, 2].max()
    lower[top, 2] += slope * np.abs(lower[top, 0] - lower[top, 1])
    centre, half, height = np.array([2.5e-3, 2.5e-3]), 3.0e-3, 8.0e-3
    apex = np.array([*(centre + offset * np.array([1.0, -1.0]) / np.sqrt(2.0)), 1.0e-2 + gap])
    base_z = apex[2] + height
    ring = [centre + half * np.array(v) for v in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    upper = np.array([apex, [*centre, base_z], *[[*q, base_z] for q in ring]])
    upper_tets = np.array([[0, 1, 2 + i, 2 + (i + 1) % 4] for i in range(4)], dtype=np.int64)
    for tet in upper_tets:
        q = upper[tet]
        if np.dot(q[1] - q[0], np.cross(q[2] - q[0], q[3] - q[0])) < 0:
            tet[2], tet[3] = tet[3], tet[2]
    return [(lower, lower_tets), (upper, upper_tets)]


def test_vertex_sample_on_concave_crease_converges(test, device):
    """A loaded vertex sample above a concave crease, where two face regions of the target meet with different
    normals (the medial axis of the nearest-triangle distance), converges: on the medial plane and 2e-6 m off it,
    FP64 and FP32. The convex control (a ridge: the nearest point is the shared edge, the gradient is continuous)
    converges too. Before the smooth minimum (PR3s) the nearest triangle alternated between the two crease
    triangles at every Newton iterate and the concave cases ended HARD_FAILURE or STOPPED (P9e-VTX-01)."""
    for precision in PRECISIONS:
        for name, slope, offset in (("convex", -0.05, 0.0), ("concave", 0.05, 0.0), ("concave", 0.05, 2.0e-6)):
            with test.subTest(precision=precision, crease=name, offset=offset):
                bodies = crease_scene(slope, offset)
                lower = len(bodies[0][0])
                # The cube and the pyramid base are fixed; only the apex (the first pyramid particle) moves.
                base = range(lower + 1, lower + len(bodies[1][0]))
                solver, state, ranges = contact_solver(
                    device, bodies, precision=precision, config=CREASE, fixed=(0,), fixed_particles=base
                )
                rows = np.asarray(solver._actors.maps["particle_to_global"])
                test.assertEqual(np.flatnonzero(rows >= 0).tolist(), [ranges[1][0]])
                solver.step(state, state, solver.create_control(), dt=DT)
                stats = solver.last_stats
                status = stats.variational.get("publication_status")
                test.assertEqual(
                    status,
                    "CONVERGED",
                    f"{status} ({stats.failure_reason}) after {stats.nonlinear_iterations} iterations",
                )


def test_vertex_sample_on_concave_crease_near_the_surface_converges(test, device):
    """A loaded vertex sample on the medial plane of a concave crease, starting 5e-5 m above the target surface,
    converges in FP64 and FP32 with normal_stiffness 1e5 and 1e6 N/m^3 (softer than CREASE). Inside the d ~ 0 taper
    band the gradient keeps the nearest triangle's own gradient at the weight 1 - tau - tau' kappa L, and its jump on
    the medial plane returns at that fraction: with the band 100 kappa (1e-4 m) the nearest triangle alternated at
    every iterate and these cases ended HARD_FAILURE, as the pole vertex samples of E2 did at d_min 5.5e-5 to 7.3e-5 m
    (PR3s windows). The apex must end between the band and 1e-4 m (it ends near 5.3e-5 and 8.1e-5 m), so the case
    stays where the former band failed. Inside the band (within DISTANCE_TAPER kappa of the surface) part of the jump
    remains; that region is not covered here. The convex ridge and the concave crease at 2e-4 m are controls."""
    band = DISTANCE_TAPER * DISTANCE_SMOOTHING
    tilt = np.cos(np.arctan(np.sqrt(2.0) * 0.05))
    for precision in PRECISIONS:
        for stiffness in (1.0e5, 1.0e6):
            for name, slope, gap in (("concave", 0.05, 5.0e-5), ("convex", -0.05, 5.0e-5), ("concave", 0.05, 2.0e-4)):
                with test.subTest(precision=precision, stiffness=stiffness, crease=name, gap=gap):
                    bodies = crease_scene(slope, 0.0, gap=gap)
                    lower = len(bodies[0][0])
                    base = range(lower + 1, lower + len(bodies[1][0]))
                    config = dict(CREASE, normal_stiffness=stiffness)
                    solver, state, ranges = contact_solver(
                        device, bodies, precision=precision, config=config, fixed=(0,), fixed_particles=base
                    )
                    apex = ranges[1][0]
                    test.assertAlmostEqual(float(state.particle_q.numpy()[apex, 2]) - 1.0e-2, gap, delta=1.0e-6)
                    solver.step(state, state, solver.create_control(), dt=DT)
                    stats = solver.last_stats
                    status = stats.variational.get("publication_status")
                    test.assertEqual(
                        status,
                        "CONVERGED",
                        f"{status} ({stats.status}, {stats.failure_reason}) after {stats.nonlinear_iterations} "
                        "iterations",
                    )
                    if name == "concave" and gap < 1.0e-4:
                        # On the medial plane the distance to either crease face is the height times cos(theta).
                        end = (float(state.particle_q.numpy()[apex, 2]) - 1.0e-2) * tilt
                        test.assertGreater(end, band)
                        test.assertLess(end, 1.0e-4)


def one_term_digest(contact, identities):
    """SHA-256 over the pool records of the contacts with the given identities, in identity order: support and
    force counts, columns, residual, magnitude, the three factors, weights, energy, energy magnitude, force rows,
    forces and rounding (the capture of ``ONE_TERM_DIGEST_CPU``)."""
    candidates = contact.pool.candidates
    count = contact._candidate_count
    ids = candidates.identities.numpy()[:count]
    names = (
        "support_counts",
        "force_counts",
        "columns",
        "residual",
        "magnitude",
        "factors",
        "weights",
        "energy",
        "energy_magnitude",
        "force_rows",
        "forces",
        "rounding",
    )
    a = {name: getattr(candidates, name).numpy() for name in names}
    digest = hashlib.sha256()
    for i in np.argsort(ids):
        if int(ids[i]) not in identities:
            continue
        k, f = int(a["support_counts"][i]), int(a["force_counts"][i])
        for part in (
            ids[i : i + 1],
            a["support_counts"][i : i + 1],
            a["force_counts"][i : i + 1],
            a["columns"][i, :k],
            a["residual"][i, :k],
            a["magnitude"][i, :k],
            a["factors"][i, :, :k],
            a["weights"][i],
            a["energy"][i],
            a["energy_magnitude"][i],
            a["force_rows"][i, :f],
            a["forces"][i, :f],
            a["rounding"][i : i + 1],
        ):
            digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


def test_one_term_windows_match_pr3a(test, device):
    """One-term soft-minimum windows (plan PR3s test 3), on the tilted-cube pair (face, edge and vertex contacts,
    loaded and inert), FP64 and FP32.

    On every device: the one-term contacts' pool records equal, bit for bit, those of the same run with the window
    closed (``DISTANCE_WINDOW`` 0: every window one term), and the closed window changes the multi-term contacts. A
    one-term window takes the nearest-triangle branch, which never reads the window, so this holds by construction:
    it shows that the response of a one-term contact does not depend on the window (and is deterministic), not that
    it equals PR3a's. That equality is checked against the capture at PR3a HEAD 0c76d2f2 on the CPU when Warp and the
    machine architecture are those of the capture (``ONE_TERM_DIGEST_CPU``; otherwise that subtest is skipped with
    the reason), and on a GPU by the diagnostic capture of ``gpu-pr3s.sh`` (export-0c76d2f2 against this checkout on
    the same machine). Single-tet and contact-off scenes are checked against 0c76d2f2 by the X2 and X2' traces."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, _ranges = contact_solver(device, tilted_pair(), precision=precision, config=TILTED)
            contact = evaluate_at(solver, state)
            count = contact._candidate_count
            terms = contact.window_terms.numpy()[:count]
            ids = contact.pool.candidates.identities.numpy()[:count]
            energy = contact.pool.candidates.energy.numpy()[:count, 0]
            one = terms == 1
            test.assertGreater(int(one.sum()), 20)
            test.assertGreater(int((one & (energy > 0)).sum()), 0)
            test.assertEqual(contact.window_statistics()["max_terms"], DISTANCE_TERMS)
            single = {int(v) for v in ids[one]}
            several = {int(v) for v in ids[~one]}
            reference, multi = one_term_digest(contact, single), one_term_digest(contact, several)
            with mock.patch.object(tet_contact_module, "DISTANCE_WINDOW", 0.0):
                contact.evaluate(wp.zeros_like(state.particle_q), DT)
            test.assertTrue((contact.window_terms.numpy()[:count] == 1).all())
            test.assertEqual(one_term_digest(contact, single), reference)
            test.assertNotEqual(one_term_digest(contact, several), multi)
        if wp.get_device(device).is_cpu:
            with test.subTest(precision=precision, against="0c76d2f2 capture"):
                key = (wp.config.version, platform.machine())
                captured = ONE_TERM_DIGEST_CPU.get(key)
                if captured is None:
                    test.skipTest(f"the 0c76d2f2 CPU captures are for {sorted(ONE_TERM_DIGEST_CPU)}, this is {key}")
                test.assertEqual(int(one.sum()), 29)
                test.assertEqual(reference, captured[precision])


def test_soft_minimum_matches_oracle(test, device):
    """FP64, tilted-cube pair (plan PR3s test 4 and 9): every frozen contact's window size, energy, Jacobian, forces
    and curvature equal the FP64 oracle (``soft_min_response``) on its frozen triangle list, and its support holds
    each particle once: the sample's particles and the window's distinct target particles (merged columns; fixed
    particles carry forces but no column). The soft minimum the device used (recovered from the penalty energy in
    the linear band) lies in [d_min - kappa log m, d_min], and exactly kappa log m below d_min where m triangles tie
    at a shared vertex or edge (plan K19)."""
    bodies = tilted_pair()
    solver, state, ranges = contact_solver(device, bodies, config=TILTED)
    contact = evaluate_at(solver, state)
    count = contact._candidate_count
    candidates = contact.pool.candidates
    x = state.particle_q.numpy().astype(np.float64)
    references = contact_references(contact, bodies, ranges, x)
    rows = np.asarray(solver._actors.maps["particle_to_global"])
    terms = contact.window_terms.numpy()[:count]
    energy = candidates.energy.numpy()[:count, 0]
    supports = candidates.support_counts.numpy()[:count]
    columns = candidates.columns.numpy()[:count]
    factors = candidates.factors.numpy()[:count]
    weights = candidates.weights.numpy()[:count]
    force_counts = candidates.force_counts.numpy()[:count]
    force_rows = candidates.force_rows.numpy()[:count]
    forces = candidates.forces.numpy()[:count]
    samples = contact.contacts.numpy()[:count, 0]
    sample_weight = slot_weights(contact, samples)
    loaded, ties = 0, 0
    for i, r in enumerate(references):
        with test.subTest(contact=i):
            test.assertEqual(terms[i], r["count"])
            if r["load"] == 0.0 and r["coefficient"] == 0.0:
                test.assertEqual(energy[i], 0.0)
                continue
            loaded += 1
            test.assertAlmostEqual(energy[i] / r["energy"], 1.0, delta=1e-12)
            index = {v: n for n, v in enumerate(r["support"])}
            dynamic = [v for v in r["support"] if rows[v] >= 0]
            k = supports[i]
            test.assertEqual(k, 3 * len(dynamic))
            test.assertEqual(sorted(columns[i, :k].tolist()), sorted(rows[v] + a for v in dynamic for a in range(3)))
            dofs = [3 * index[v] + a for v in dynamic for a in range(3)]
            order = np.argsort(columns[i, :k])
            mine = np.argsort([rows[v] + a for v in dynamic for a in range(3)])
            jacobian = r["jacobian"].ravel()[np.asarray(dofs)[mine]]
            scale = np.abs(r["jacobian"]).max()
            np.testing.assert_allclose(factors[i, 0, :k][order], jacobian, rtol=0.0, atol=1e-12 * scale)
            test.assertEqual(force_counts[i], 3 * len(r["support"]))
            expected = [
                r["load"] * r["jacobian"][index[int(row) // 3], int(row) % 3]
                for row in force_rows[i, : force_counts[i]]
            ]
            np.testing.assert_allclose(forces[i, : force_counts[i]], expected, rtol=0.0, atol=1e-12 * r["load"] * scale)
            curvature = sum(weights[i, c] * np.outer(factors[i, c, :k], factors[i, c, :k]) for c in (1, 2))
            reference = r["curvature"][np.ix_(np.asarray(dofs)[mine], np.asarray(dofs)[mine])]
            bound = max(np.abs(reference).max(), weights[i, 0] * scale * scale)
            np.testing.assert_allclose(curvature[np.ix_(order, order)], reference, rtol=0.0, atol=1e-12 * bound)
            # The device's soft minimum from its energy w k (eps - d)^2 / 2 (linear band only).
            u = np.sqrt(2.0 * energy[i] / (sample_weight[i] * contact.stiffness))
            if u >= contact.smoothing:
                soft = abs(contact.thickness - u)
                m = len(r["rows"])
                slack = 1e-12 * contact.thickness
                test.assertLessEqual(soft, r["d_min"] + slack)
                test.assertGreaterEqual(soft, r["d_min"] - DISTANCE_SMOOTHING * np.log(m) - slack)
                if m >= 2 and np.all(r["distance"] == r["d_min"]):
                    ties += 1
                    test.assertAlmostEqual(soft, r["d_min"] - DISTANCE_SMOOTHING * np.log(m), delta=slack)
    test.assertGreater(loaded, 20)
    test.assertGreater(ties, 0)


def test_judge_energy_equals_pool_energy(test, device):
    """The offline judge recomputes the solver's tet-tet penalty (P9e plan section 5, PR3b): on the tilted-cube
    pair (contacts with up to six window terms) at the start, FP64, the judge's energy from the recorded topology,
    positions and the solver's resolved configuration (``tet_contact_criteria.tet_tet_penalty`` over both
    directions) equals the pool energy to 1e-10. The judge builds its own samples, weights, candidates and soft
    minimum; only the configuration is shared."""
    bodies = tilted_pair()
    solver, state, ranges = contact_solver(device, bodies, precision="fp64", config=TILTED)
    contact = evaluate_at(solver, state)
    test.assertGreaterEqual(int(contact.window_terms.numpy()[: contact._candidate_count].max()), 2)
    pool = float(contact.energy.numpy()[0])
    test.assertGreater(pool, 0.0)
    tet_ranges, start = [], 0
    for _vertices, tets in bodies:
        tet_ranges.append((start, start + len(tets)))
        start += len(tets)
    # As the runner records them (``run_tet_contact._topology``): the model's rest positions and tets.
    topology = {
        "rest_positions": solver.model.particle_q.numpy().astype(np.float64),
        "tet_indices": solver.model.tet_indices.numpy().astype(np.int64),
        "particle_ranges": np.asarray(ranges),
        "tet_ranges": np.asarray(tet_ranges),
    }
    judged = tet_contact_criteria.make_bodies(topology)
    config = json.loads(json.dumps(contact.config))
    reach = config["thickness"] + config["candidate_padding"]
    x = state.particle_q.numpy().astype(np.float64)
    energy = sum(
        tet_contact_criteria.tet_tet_penalty(src, dst, x, reach, config)
        for src, dst in itertools.permutations(judged, 2)
    )
    test.assertAlmostEqual(energy, pool, delta=1e-10 * pool)


# ---- state, publication and diagnostics (P9e PR3b) -----------------------------------------------------------


def _soft_meshes(builder, bodies):
    """Add tet bodies to a builder as ``tet_model`` does; returns their particle ranges."""
    ranges = []
    for vertices, tets in bodies:
        first = builder.particle_count
        builder.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            vertices=np.asarray(vertices).tolist(),
            indices=np.asarray(tets).ravel().tolist(),
            particle_radius=0.0,
            add_surface_mesh_edges=False,
            **MATERIAL,
        )
        ranges.append((first, builder.particle_count))
    return ranges


def test_state_schema_and_fields(test, device):
    """Plan K2: tet contact adds 200 to the checkpoint schema version and exactly the fields
    ``tet_contact_particle_force`` (n native vectors) and ``tet_contact_summary`` (5 native scalars), alone, with
    cloth and cable contact, and with a floating base; a checkpoint written with tet contact is rejected without
    it."""
    from newton.tests.test_monolithic_joint_floating_base import floating_chain  # noqa: PLC0415

    cloth_contact = {"radius": 0.02, "normal_stiffness": 1e3, "candidate_capacity": 64}

    def build(kind, contact):
        if kind == "plain":
            model, _ranges, _cables, _cloths = tet_model(device, plates(2.0e-4))
            return make_solver(model, tet_contact=CONFIG if contact else None)
        if kind == "cloth and cable contact":
            model, _ranges, cables, cloths = tet_model(device, tilted_pair(), cable=True, cloth=True)
            options = {"cables": cables, "cloths": cloths, "cloth_contact": cloth_contact, "cable_contact": {}}
            return make_solver(model, tet_contact=TILTED if contact else None, **options)
        far = [(v + np.array([2.0, 0.0, 0.0]), t) for v, t in plates(2.0e-4)]
        model = floating_chain(device, gravity=(0.0, 0.0, 0.0), edit=lambda builder: _soft_meshes(builder, far))
        return make_solver(model, tet_contact=CONFIG if contact else None)

    for kind in ("plain", "cloth and cable contact", "floating base"):
        with test.subTest(scene=kind), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            off, on = build(kind, False), build(kind, True)
            test.assertEqual(on._states.version, off._states.version + 200)
            if kind == "floating base":
                test.assertGreaterEqual(on._states.version, 300)
            test.assertEqual(
                set(on._states.schema) - set(off._states.schema), {"tet_contact_particle_force", "tet_contact_summary"}
            )
            n = on.model.particle_count
            test.assertEqual(on._states.schema["tet_contact_particle_force"], ((n,), wp.vec3d))
            test.assertEqual(on._states.schema["tet_contact_summary"], ((5,), wp.float64))
            if kind == "plain":
                state = on.create_state(dt=DT)
                with tempfile.TemporaryDirectory() as name:
                    path = os.path.join(name, "checkpoint.npz")
                    on.save_checkpoint(state, path)
                    on.load_checkpoint(on.create_state(dt=DT), path)
                    with test.assertRaisesRegex(ValueError, "schema version|identity|layout|config"):
                        off.load_checkpoint(off.create_state(dt=DT), path)


def test_publication_adds_the_split_force(test, device):
    """The published ``contact_particle_force`` is the shape contact force plus the tet contact split field; here
    without shapes it equals the split, which nets to zero over the two bodies and pushes them apart."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, ranges = contact_solver(device, plates(2.0e-4), precision=precision, fixed=(0,))
            solver.step(state, state, solver.create_control(), dt=DT)
            test.assertEqual(solver.last_stats.variational.get("publication_status"), "CONVERGED")
            history = state._monolithic_coupled
            split = history.tet_contact_particle_force.numpy().astype(np.float64)
            total = solver.get_contact_forces(state).particle_force.astype(np.float64)
            np.testing.assert_array_equal(total, split)
            scale = np.abs(split).sum()
            test.assertGreater(scale, 0.0)
            tolerance = (1e-12 if precision == "fp64" else 1e-5) * scale
            test.assertLess(np.abs(split.sum(axis=0)).max(), tolerance)
            (a0, a1), (b0, b1) = ranges
            test.assertLess(split[a0:a1, 2].sum(), 0.0)
            test.assertGreater(split[b0:b1, 2].sum(), 0.0)


def test_summary_matches_the_reference(test, device):
    """The five summary values equal an FP64 reference at the same positions: frozen candidates, loaded contacts
    and the summed normal load and largest intrusion from the oracle response of each contact, and the samples
    inside the other body by its winding number. Planar press, and the same press with one upper vertex pushed
    0.6 mm down into the lower plate."""
    for precision in PRECISIONS:
        for pushed in (False, True):
            with test.subTest(precision=precision, pushed=pushed):
                bodies = plates(2.0e-4)
                solver, state, ranges = contact_solver(device, bodies, precision=precision, fixed=(0,))
                x = state.particle_q.numpy().astype(np.float64)
                steps = np.zeros_like(x)
                (b0, b1) = ranges[1]
                if pushed:
                    lowest = b0 + int(
                        np.argmin(x[b0:b1, 2] + 1e-6 * np.abs(x[b0:b1, 0] - 0.01) + 1e-6 * np.abs(x[b0:b1, 1] - 0.01))
                    )
                    steps[lowest, 2] = -6.0e-4
                contact = evaluate_at(solver, state, steps)
                test.assertEqual(int(contact.flags.numpy()[0]), 0)
                contact.count_inside(wp.array(x + steps, dtype=state.particle_q.dtype, device=device))
                summary = contact.summary.numpy().astype(np.float64)
                references = contact_references(contact, bodies, ranges, x + steps)
                loads = np.array([r["load"] for r in references])
                intrusion = max([0.0, *(contact.thickness - r["d"] for r in references)])
                targets = [
                    oracle.Body((x + steps)[a:b], tets) for (a, b), (_v, tets) in zip(ranges, bodies, strict=True)
                ]
                tables = contact.host_tables
                inside = 0
                for k in range(len(ranges)):
                    other = 1 - k
                    points = np.vstack(
                        [
                            np.einsum("q,tqk->tk", P1Q3[q], (x + steps)[tables.triangles[tables.triangle_tet == k]])
                            for q in range(3)
                        ]
                        + [(x + steps)[np.unique(tables.triangles[tables.triangle_tet == k])]]
                    )
                    oa, ob = ranges[other]
                    inside += int((oracle.winding_number(points, (x + steps)[oa:ob], targets[other]) > 0.5).sum())
                tolerance = 1e-10 if precision == "fp64" else 1e-4
                test.assertEqual(summary[0], contact._candidate_count)
                test.assertEqual(summary[1], int((loads > 0).sum()))
                test.assertAlmostEqual(summary[2], loads.sum(), delta=tolerance * loads.sum())
                test.assertAlmostEqual(summary[3], intrusion, delta=tolerance * contact.thickness)
                test.assertEqual(summary[4], inside)
                test.assertEqual(inside > 0, pushed)
                if pushed:
                    test.assertGreater(summary[3], contact.thickness)


def test_failed_evaluation_leaves_the_summary_zero(test, device):
    """An evaluation that sets a flag publishes nothing: the first four summary values are zero (the fifth is written
    at publication only), the ordered load reduction reduces none of the stale slots, and its flags stay clear. The
    flag here is the query's (a nonfinite coordinate would set the same flag)."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, _ranges = contact_solver(device, plates(2.0e-4), precision=precision)
            contact = evaluate_at(solver, state)
            before = contact.summary.numpy().astype(np.float64)
            test.assertGreater(before[1], 0.0)
            test.assertGreater(before[2], 0.0)
            contact.query_flags.fill_(1)
            contact.evaluate(wp.zeros_like(state.particle_q), DT)
            test.assertNotEqual(int(contact.flags.numpy()[0]), 0)
            np.testing.assert_array_equal(contact.summary.numpy()[:4], np.zeros(4))
            test.assertEqual(int(contact.summary_flags.numpy()[0]), 0)


def test_reset_and_failed_step_keep_the_published_fields(test, device):
    """``reset_state`` zeroes the tet contact fields; a failed step leaves them at the last published values."""
    from newton._src.solvers.monolithic.solver_types import _StepFailure  # noqa: PLC0415

    solver, state, _ranges = contact_solver(device, plates(2.0e-4), fixed=(0,))
    solver.step(state, state, solver.create_control(), dt=DT)
    history = state._monolithic_coupled
    published = (history.tet_contact_particle_force.numpy().copy(), history.tet_contact_summary.numpy().copy())
    test.assertGreater(np.abs(published[0]).sum(), 0.0)
    producer = next(p for p in solver._problem.producers if p.name == "tet_contact")
    failure = _StepFailure(solver.Status.CONTACT_OVERFLOW, "injected tet contact failure")
    with mock.patch.object(producer, "evaluate", side_effect=failure):
        solver.step(state, state, solver.create_control(), dt=DT)
    test.assertTrue(solver.last_stats.rolled_back)
    np.testing.assert_array_equal(history.tet_contact_particle_force.numpy(), published[0])
    np.testing.assert_array_equal(history.tet_contact_summary.numpy(), published[1])
    solver.reset_state(state, dt=DT)
    test.assertFalse(np.any(history.tet_contact_particle_force.numpy()))
    test.assertFalse(np.any(history.tet_contact_summary.numpy()))


def test_tet_contact_diagnostics(test, device):
    """``get_tet_contact_diagnostics``: off returns the disabled marker; on, the published summary under its plan K3
    names, the split force and the configuration."""
    model, _ranges, _cables, _cloths = tet_model(device, plates(2.0e-4))
    off = make_solver(model)
    test.assertEqual(off.get_tet_contact_diagnostics(off.create_state(dt=DT)), {"method": "off", "enabled": False})
    solver, state, _ranges = contact_solver(device, plates(2.0e-4), fixed=(0,))
    solver.step(state, state, solver.create_control(), dt=DT)
    diagnostics = solver.get_tet_contact_diagnostics(state)
    test.assertEqual(diagnostics["method"], "tet-contact")
    test.assertTrue(diagnostics["enabled"] and diagnostics["force_valid"])
    summary = state._monolithic_coupled.tet_contact_summary.numpy()
    for k, name in enumerate(("candidates", "active", "compressive_load_n", "max_intrusion_m", "inside_samples")):
        test.assertEqual(diagnostics[name], type(diagnostics[name])(summary[k]))
    test.assertGreater(diagnostics["active"], 0)
    test.assertEqual(diagnostics["inside_samples"], 0)
    np.testing.assert_array_equal(
        diagnostics["particle_force_N"], state._monolithic_coupled.tet_contact_particle_force.numpy()
    )
    test.assertEqual(diagnostics["configuration"], solver._tet_contact.config)
    # The Stats report the tet contact segment and pool graph caches (captures, replays, evictions).
    graphs = solver.last_stats.variational["tet_contact_graphs"]
    test.assertEqual(set(graphs), {"query_response", "pool"})
    off_variational = (off.last_stats.variational if off.last_stats is not None else None) or {}
    test.assertNotIn("tet_contact_graphs", off_variational)


def apex_path(device, slope, displacements):
    """Crease fixture (``crease_scene(slope, 0)``, FP64, candidates frozen at the start): at the apex displaced by
    each row of ``displacements``, the contact energy, the apex's residual (the energy gradient), the window size of
    the apex vertex sample's contact and the relative difference of that contact's energy from the oracle (every
    20th point)."""
    bodies = crease_scene(slope, 0.0)
    lower = len(bodies[0][0])
    base = range(lower + 1, lower + len(bodies[1][0]))
    solver, state, ranges = contact_solver(device, bodies, config=CREASE, fixed=(0,), fixed_particles=base)
    contact = solver._tet_contact
    contact.begin_step(state)
    apex = ranges[1][0]
    row = int(np.asarray(solver._actors.maps["particle_to_global"])[apex])
    tables = contact.host_tables
    sample = 3 * contact.triangle_count + int(np.flatnonzero(tables.vertex_particle == apex)[0])
    entries = contact.contacts.numpy()[: contact._candidate_count]
    slot = int(np.flatnonzero((entries[:, 0] == sample) & (entries[:, 1] == 0))[0])
    _s, _t, begin, end = entries[slot]
    triangles = tables.triangles[contact.pairs.numpy()[begin:end]]
    x0 = state.particle_q.numpy().astype(np.float64)
    target = oracle.Body(x0[ranges[0][0] : ranges[0][1]], bodies[0][1])
    steps = np.zeros_like(x0)
    energy, gradient, terms, errors = [], [], [], []
    for k, u in enumerate(displacements):
        steps[apex] = u
        contact.evaluate(wp.array(steps, dtype=wp.vec3d, device=device), DT)
        test_status = tuple(int(v) for v in contact.pool.status.numpy())
        if test_status != (0, 0, 0):
            raise AssertionError(f"tet contact status {test_status} at apex displacement {u}")
        energy.append(float(contact.energy.numpy()[0]))
        gradient.append(contact.pool.residual.result.numpy()[row : row + 3].astype(np.float64))
        terms.append(int(contact.window_terms.numpy()[slot]))
        if k % 20 == 0:
            x = x0 + steps
            point = x[apex]
            a, b = ranges[0]
            sign = -1.0 if oracle.winding_number(point[None], x[a:b], target)[0] > 0.5 else 1.0
            r = oracle.soft_min_response(
                [apex],
                [1.0],
                x,
                triangles,
                sign,
                contact.weights["vertex"][sample - 3 * contact.triangle_count],
                contact.thickness,
                contact.stiffness,
                contact.smoothing,
                **SOFTMIN,
            )
            device_energy = float(contact.pool.candidates.energy.numpy()[slot, 0])
            errors.append(abs(device_energy - r["energy"]) / max(abs(r["energy"]), 1e-300))
    return np.asarray(energy), np.asarray(gradient), np.asarray(terms), max(errors)


def test_soft_minimum_is_smooth_along_paths(test, device):
    """FP64, crease fixture, the apex moved along four paths (plan PR3s test 4): across the medial plane of the
    concave crease (where the nearest-triangle gradient jumps by load |n_a - n_b|), across the window boundary
    (the second crease triangle leaves the window at d_t - d_min = 40 kappa), across the face/edge region boundaries
    of the convex ridge, and down through the taper band into the target (d_min from 1.5e-4 m, 5 times the 30 kappa
    band, to -20 kappa: the sign flips). Along each path the energy agrees with the trapezoid rule on the residual, the
    residual changes by at most 5 % of its largest value between neighbouring points (no jump), and the apex contact's
    energy equals the oracle to 1e-12. On the taper path, inside the band the normal force stays outward, and along the
    path it falls by at most 3 % as the apex goes deeper: D'' = -tau'' kappa L grows as 1 / band^2 and makes the normal
    energy non-convex inside a narrow band (measured 2.0 % at 30 kappa, 11.5 % at 10 kappa). The 3 % is a regression
    margin over the measured 2.0 %, not a physical limit; it fails for a band of about 20 kappa or less."""
    kappa = DISTANCE_SMOOTHING
    across = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    down = np.array([0.0, 0.0, -1.0])
    # Cross-section of the concave crease through the apex at height H above the valley line, offset across it:
    # the faces rise at tan(theta) = sqrt(2) slope. The near face is at H cos(theta) - offset sin(theta); the far
    # triangle at H cos(theta) + offset sin(theta) while its foot stays in it, then at the valley edge.
    height, theta = 3.0e-4, np.arctan(np.sqrt(2.0) * 0.05)

    def excess(offset):
        near = height * np.cos(theta) - offset * np.sin(theta)
        if offset <= height * np.tan(theta):
            return 2.0 * offset * np.sin(theta)
        return np.hypot(height, offset) - near

    # The window boundary: the offset where the far triangle's excess reaches DISTANCE_WINDOW kappa (bisection).
    lo, hi = 0.0, 1.0e-3
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if excess(mid) < DISTANCE_WINDOW * kappa else (lo, mid)
    edge = 0.5 * (lo + hi)
    tilt = np.cos(theta)
    paths = {
        "medial": (0.05, across, np.linspace(-30.0 * kappa, 30.0 * kappa, 601)),
        "window": (0.05, across, np.linspace(edge - 20.0 * kappa, edge + 20.0 * kappa, 401)),
        "region": (-0.05, across, np.linspace(-4.0e-5, 4.0e-5, 401)),
        "taper": (0.05, down, np.linspace(height - 1.5e-4 / tilt, height + 2.0e-5 / tilt, 681)),
    }
    for name, (slope, direction, offsets) in paths.items():
        with test.subTest(path=name):
            displacements = offsets[:, None] * direction[None, :]
            if name == "taper":
                # 2 kappa off the medial plane, so the apex crosses the surface inside a face, with both crease
                # triangles in the window: on the crease line itself the signed nearest distance has a gradient
                # jump at d = 0 (cos(theta) above, 1 below), which no smoothing of the minimum removes.
                displacements = displacements + 2.0 * kappa * across
            energy, gradient, terms, error = apex_path(device, slope, displacements)
            h = offsets[1] - offsets[0]
            along = gradient @ direction
            largest = np.abs(along).max()
            test.assertGreater(largest, 0.0)
            trapezoid = np.diff(energy) - 0.5 * h * (along[1:] + along[:-1])
            test.assertLessEqual(np.abs(trapezoid).max(), 1e-3 * h * largest)
            test.assertLessEqual(np.abs(np.diff(gradient, axis=0)).max(), 0.05 * np.abs(gradient).max())
            test.assertLessEqual(error, 1e-12)
            if name in ("medial", "taper"):
                test.assertTrue((terms >= 2).all())
            if name == "window":
                test.assertGreater(int(terms[0]), int(terms[-1]))
            if name == "taper":
                # Going down is going deeper: the outward force is the energy gradient along the path. Inside the
                # band (the apex 2 kappa off the medial plane, at about its height times cos(theta) from the faces):
                inside = (height - offsets) * tilt <= DISTANCE_TAPER * kappa
                inside &= (height - offsets) * tilt > 0.0
                test.assertGreater(int(inside.sum()), 10)
                test.assertGreater(along[inside].min(), 0.0)
                peak = np.maximum.accumulate(along)
                test.assertLessEqual(((peak - along) / peak).max(), 0.03)


@wp.kernel
def _window_probe(
    surface: Any,
    start: wp.array[Any],
    steps: wp.array[Any],
    pairs: wp.array[int],
    begin: int,
    end: int,
    anchor: int,
    nearest: int,
    reach: Any,
    kept: wp.array[int],
    counts: wp.array[int],
):
    # A vertex sample: the anchor-relative sample point is zero.
    p = start[anchor] - start[anchor]
    q, _bary, _region = _term_point(p, start, steps, anchor, surface, nearest)
    count, size, ids, _lengths = _window(
        p, start, steps, anchor, surface, pairs, begin, end, nearest, wp.length(p - q), reach
    )
    counts[0] = count
    counts[1] = size
    for k in range(DISTANCE_TERMS):
        kept[k] = ids[k]


def window_of(contact, state, begin, end, particle, nearest):
    """``_window`` of the vertex sample of ``particle`` over ``pairs[begin:end]`` at the refresh state, with
    ``nearest`` given as its nearest triangle: (kept triangles, (window size, kept count))."""
    kept = wp.zeros(DISTANCE_TERMS, dtype=int, device=contact.device)
    counts = wp.zeros(2, dtype=int, device=contact.device)
    wp.launch(
        _window_probe,
        1,
        [
            contact.surface,
            contact.start,
            wp.zeros_like(state.particle_q),
            contact.pairs,
            begin,
            end,
            int(particle),
            int(nearest),
            contact.dtype(DISTANCE_WINDOW * DISTANCE_SMOOTHING),
            kept,
            counts,
        ],
        device=contact.device,
    )
    size = int(counts.numpy()[1])
    return [int(t) for t in kept.numpy()[:size]], (int(counts.numpy()[0]), size)


def bipyramid(radius=5.0e-3, height=2.0e-3, ring=8):
    """An octagonal bipyramid: its top vertex has ``ring`` boundary triangles (more than a full ring of
    ``DISTANCE_TERMS``)."""
    angles = 2.0 * np.pi * np.arange(ring) / ring
    vertices = np.array(
        [[0.0, 0.0, height], *[[radius * np.cos(a), radius * np.sin(a), 0.0] for a in angles], [0.0, 0.0, -height]]
    )
    tets = np.array([[0, 1 + i, 1 + (i + 1) % ring, ring + 1] for i in range(ring)], dtype=np.int64)
    for tet in tets:
        q = vertices[tet]
        if np.dot(q[1] - q[0], np.cross(q[2] - q[0], q[3] - q[0])) < 0:
            tet[2], tet[3] = tet[3], tet[2]
    return vertices, tets


def test_support_width_and_truncation(test, device):
    """A tet vertex directly above the top vertex of an octagonal bipyramid ties all eight top triangles: the window
    is truncated to ``DISTANCE_TERMS`` (counted, plan K18), whose triangles touch more than ``TARGET_VERTICES``
    target particles. Loaded (gap < eps), the evaluation reports CONTACT_OVERFLOW naming the support width and the
    step rolls back (plan K20); unloaded (beyond the penalty band but within the candidate reach) the contact is
    inert and nothing overflows. The truncated window always keeps the nearest triangle: ``_window`` is given each of
    the eight tied triangles in turn as the nearest (rounding of the square root can make a triangle with a larger
    squared distance compare equal to the nearest), and the kept six always contain it."""
    lower = bipyramid()
    top = lower[0][0]
    for precision in PRECISIONS:
        for gap, loaded in ((2.0e-4, True), (8.0e-4, False)):
            with test.subTest(precision=precision, gap=gap):
                apex = top + np.array([0.0, 0.0, gap])
                ring = [np.array([3.0e-3 * np.cos(a), 3.0e-3 * np.sin(a), 5.0e-3]) for a in (0.0, 2.1, 4.2)]
                upper = np.array([apex, *[apex + corner for corner in ring]])
                tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
                if np.dot(upper[1] - upper[0], np.cross(upper[2] - upper[0], upper[3] - upper[0])) < 0:
                    tets = np.array([[0, 1, 3, 2]], dtype=np.int64)
                solver, state, ranges = contact_solver(device, [lower, (upper, tets)], precision=precision)
                contact = evaluate_at(solver, state)
                statistics = contact.window_statistics()
                # The apex vertex sample's contact with the bipyramid: every tied triangle as the given nearest.
                tables = contact.host_tables
                sample = 3 * contact.triangle_count + int(np.flatnonzero(tables.vertex_particle == ranges[1][0])[0])
                entries = contact.contacts.numpy()[: contact._candidate_count]
                _s, _t, begin, end = entries[(entries[:, 0] == sample) & (entries[:, 1] == 0)][0]
                tied = [int(t) for t in contact.pairs.numpy()[begin:end] if 0 in tables.triangles[t]]
                test.assertEqual(len(tied), 8)
                for nearest in tied:
                    kept, counts = window_of(contact, state, int(begin), int(end), ranges[1][0], nearest)
                    test.assertEqual(counts, (8, DISTANCE_TERMS))
                    test.assertIn(nearest, kept, f"nearest triangle {nearest} dropped from the window {kept}")
                overflow, dropped, flags = (int(v) for v in contact.pool.status.numpy())
                test.assertEqual((dropped, flags), (0, 0))
                test.assertEqual(int(contact.window_terms.numpy()[: contact._candidate_count].max()), 8)
                if not loaded:
                    test.assertEqual(overflow, 0)
                    test.assertEqual((statistics["truncated"], statistics["support"]), (0, 0))
                    continue
                test.assertEqual(overflow, 1)
                test.assertEqual(tuple(int(v) for v in contact.excess.numpy()), (0, 0, 1))
                test.assertEqual(statistics["max_terms"], 8)
                test.assertGreaterEqual(statistics["truncated"], 1)
                test.assertGreaterEqual(statistics["support"], 1)
                message = contact.overflow_message(0)
                test.assertIn(f"1 loaded contact(s) beyond the support width {SUPPORT_WIDTH}", message)
                test.assertIn(f"more than {TARGET_VERTICES} distinct target vertices", message)
                before = snapshot(state)
                solver.step(state, state, solver.create_control(), dt=DT)
                test.assertEqual(solver.last_stats.status, solver.Status.CONTACT_OVERFLOW)
                test.assertTrue(solver.last_stats.rolled_back)
                test.assertIn(f"beyond the support width {SUPPORT_WIDTH}", solver.last_stats.failure_reason)
                for key, value in before.items():
                    np.testing.assert_array_equal(snapshot(state)[key], value, err_msg=key)


def test_dense_vertex_warns_and_overflows(test, device):
    """A target boundary vertex with seven triangles (more than ``TARGET_VERTICES - 1``) is named in a warning at
    construction, and a loaded contact above it overflows the support width (``DISTANCE_TERMS`` of its triangles
    touch eight target vertices); with six triangles there is no warning and no overflow."""
    for ring in (6, 7):
        with test.subTest(ring=ring):
            lower = bipyramid(ring=ring)
            apex = lower[0][0] + np.array([0.0, 0.0, 2.0e-4])
            corners = [np.array([3.0e-3 * np.cos(a), 3.0e-3 * np.sin(a), 5.0e-3]) for a in (0.0, 2.1, 4.2)]
            upper = np.array([apex, *[apex + corner for corner in corners]])
            tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
            if np.dot(upper[1] - upper[0], np.cross(upper[2] - upper[0], upper[3] - upper[0])) < 0:
                tets = np.array([[0, 1, 3, 2]], dtype=np.int64)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                solver, state, ranges = contact_solver(device, [lower, (upper, tets)], quiet=False)
            dense = [str(w.message) for w in caught if "more than 6 triangles" in str(w.message)]
            contact = evaluate_at(solver, state)
            overflow = int(contact.pool.status.numpy()[0])
            if ring == 6:
                test.assertEqual(dense, [])
                test.assertEqual(contact.dense_vertices, ())
                test.assertEqual(overflow, 0)
                continue
            # Both apexes of the bipyramid have seven triangles: particles 0 and ring + 1 of the lower body.
            test.assertEqual(len(dense), 1)
            test.assertIn("tet 0 particle 0 (7 triangles)", dense[0])
            test.assertEqual(sorted(p for _t, p, _n in contact.dense_vertices), [ranges[0][0], ranges[0][0] + ring + 1])
            test.assertEqual(overflow, 1)
            test.assertEqual(tuple(int(v) for v in contact.excess.numpy()), (0, 0, 1))


#: FP32 bound on the sample Jacobian against the FP64 oracle in the coplanar sweeps: FP32 directions and softmax
#: weights carry the rounding of anchor-relative positions (~1e-9 m) relative to kappa; measured at most 2.2e-6.
JACOBIAN_TOLERANCE_FP32 = 1.0e-5


def flat_target(origin=(0.0, 0.0, 0.0)):
    """A 10 x 10 x 5 mm plate (2 x 2 x 1 Kuhn cells): its top face is flat, with interior edges shared by coplanar
    triangles and one interior vertex. Returns (vertices, tets, interior top edges, top-face valence per vertex)."""
    vertices, tets = grid_body((2, 2, 1), 5.0e-3, origin=origin)
    top = vertices[:, 2].max()
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = faces[counts[inverse.ravel()] == 1]
    faces = boundary[np.all(vertices[boundary][:, :, 2] == top, axis=1)]
    shared = {}
    for face in faces:
        for i in range(3):
            edge = tuple(sorted((int(face[i]), int(face[(i + 1) % 3]))))
            shared[edge] = shared.get(edge, 0) + 1
    edges = sorted(edge for edge, n in shared.items() if n == 2)
    return vertices, tets, edges, np.bincount(faces.ravel(), minlength=len(vertices))


def probe_tet(apex):
    """A single tet pointing down: its lowest vertex (the first particle) at ``apex``, the rest 5 mm higher."""
    ring = [np.array([3.0e-3 * np.cos(a), 3.0e-3 * np.sin(a), 5.0e-3]) for a in (0.3, 2.4, 4.5)]
    vertices = np.array([apex, *[apex + corner for corner in ring]])
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    if np.dot(vertices[1] - vertices[0], np.cross(vertices[2] - vertices[0], vertices[3] - vertices[0])) < 0:
        tets = np.array([[0, 1, 3, 2]], dtype=np.int64)
    return vertices, tets


def plate_tet(point, height):
    """A single tet with a horizontal bottom triangle at ``height`` whose P1Q3 point (2/3, 1/6, 1/6) is ``point``."""
    u1, u2 = np.array([np.cos(0.4), np.sin(0.4)]), np.array([np.cos(2.3), np.sin(2.3)])
    corners = [point - 0.5e-3 * (u1 + u2), point + 2.0e-3 * u1, point + 2.0e-3 * u2]
    vertices = np.array([*[[*c, height] for c in corners], [*point, height + 5.0e-3]])
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    if np.dot(vertices[1] - vertices[0], np.cross(vertices[2] - vertices[0], vertices[3] - vertices[0])) < 0:
        tets = np.array([[0, 1, 3, 2]], dtype=np.int64)
    return vertices, tets


def sweep_ratio(device, precision, target, probe, sample_point, direction, offsets):
    """|F_t| / F_n of the contact of the probe body's sample at ``sample_point`` on the flat target (normal +z), the
    probe moved rigidly by each of ``offsets`` along ``direction`` (candidates frozen at the start), its window sizes,
    and the largest difference of the sample's Jacobian columns from the oracle's (every 5th point). F is the force on
    the sample's own particles, load sum_t c_t e_t."""
    solver, state, ranges = contact_solver(device, [target, probe], precision=precision)
    contact = solver._tet_contact
    contact.begin_step(state)
    tables = contact.host_tables
    triangles = contact.triangle_count
    x = state.particle_q.numpy().astype(np.float64)
    points = np.r_[np.einsum("qi,tij->tqj", P1Q3, x[tables.triangles]).reshape(-1, 3), x[tables.vertex_particle]]
    probe_sample = (
        np.r_[np.repeat(tables.triangle_tet, 3), tables.triangle_tet[tables.ring_triangle[tables.ring_start[:-1]]]] == 1
    )
    sample = int(np.argmin(np.where(probe_sample, np.linalg.norm(points - sample_point, axis=1), np.inf)))
    entries = contact.contacts.numpy()[: contact._candidate_count]
    slot = int(np.flatnonzero((entries[:, 0] == sample) & (entries[:, 1] == 0))[0])
    own = 3 if sample < 3 * triangles else 1
    particles, beta, weight = slot_sample(contact, sample)
    _s, _t, begin, end = entries[slot]
    candidates = tables.triangles[contact.pairs.numpy()[begin:end]]
    steps = np.zeros_like(x)
    ratios, terms, error = [], [], 0.0
    for k, offset in enumerate(offsets):
        steps[ranges[1][0] : ranges[1][1], :2] = offset * np.asarray(direction)
        contact.evaluate(wp.array(steps, dtype=state.particle_q.dtype, device=device), DT)
        force = contact.pool.candidates.forces.numpy()[slot, : 3 * own].astype(np.float64).reshape(own, 3).sum(axis=0)
        ratios.append(np.hypot(force[0], force[1]) / force[2])
        terms.append(int(contact.window_terms.numpy()[slot]))
        if k % 5 == 0:
            # The sample's Jacobian columns (factor 0, the probe is dynamic) against the oracle at these positions.
            reference = oracle.soft_min_response(
                particles,
                beta,
                x + steps,
                candidates,
                1.0,
                weight,
                contact.thickness,
                contact.stiffness,
                contact.smoothing,
                **SOFTMIN,
            )
            jacobian = contact.pool.candidates.factors.numpy()[slot, 0, : 3 * own].astype(np.float64)
            error = max(error, float(np.abs(jacobian - reference["jacobian"][:own].ravel()).max()))
    return np.asarray(ratios), np.asarray(terms), error


def edge_bound(h):
    """B(h) = max over l of (l / h) / (1 + exp(Delta / kappa)), Delta = sqrt(h^2 + l^2) - h (fine grid)."""
    width = np.sqrt(2.0 * h * DISTANCE_SMOOTHING)
    l = np.linspace(width * 1e-6, 12.0 * width, 200001)
    return float(np.max((l / h) / (1.0 + np.exp((np.hypot(h, l) - h) / DISTANCE_SMOOTHING))))


def coplanar_neighbour_tilt(test, device, heights, *, edge_points, vertex_points):
    """Sweep the edge (vertex and P1Q3 samples, ``edge_points`` offsets) and the valence-6 vertex (two directions,
    ``vertex_points`` offsets) of the flat plate at each of ``heights`` in FP64 and FP32; see
    ``test_coplanar_neighbour_tilts_the_force_boundedly_long`` for the bounds."""
    vertices, tets, edges, valence = flat_target()
    top = vertices[:, 2].max()
    a, b = (vertices[i, :2] for i in edges[0])
    middle = 0.5 * (a + b)
    along = (b - a) / np.linalg.norm(b - a)
    across = np.array([-along[1], along[0]])
    centre = int(np.flatnonzero(valence == 6)[0])
    lines = []
    jacobian_tolerance = {"fp64": 1e-12, "fp32": JACOBIAN_TOLERANCE_FP32}
    for precision in PRECISIONS:
        for h in heights:
            bound = edge_bound(h)
            width = np.sqrt(2.0 * h * DISTANCE_SMOOTHING)
            sample = np.array([*middle, top + h])
            for kind, probe in (("vertex", probe_tet(sample)), ("P1Q3", plate_tet(middle, top + h))):
                with test.subTest(precision=precision, h=h, sample=kind, near="edge"):
                    ratios, terms, error = sweep_ratio(
                        device,
                        precision,
                        (vertices, tets),
                        probe,
                        sample,
                        across,
                        np.linspace(-3, 3, edge_points) * width,
                    )
                    test.assertTrue((terms == 2).all())
                    test.assertLessEqual(error, jacobian_tolerance[precision])
                    lines.append(
                        f"{precision} h={h:g} {kind} edge: max {ratios.max():.6f}, B {bound:.6f}, J error {error:.2e}"
                    )
                    test.assertLessEqual(ratios.max(), bound * (1.0 + 1e-4))
                    test.assertGreaterEqual(ratios.max(), 0.98 * bound)
            apex = np.array([*vertices[centre, :2], top + h])
            for angle in (0.0, 2.356):
                with test.subTest(precision=precision, h=h, near="vertex", angle=angle):
                    direction = np.array([np.cos(angle), np.sin(angle)])
                    ratios, terms, error = sweep_ratio(
                        device,
                        precision,
                        (vertices, tets),
                        probe_tet(apex),
                        apex,
                        direction,
                        np.linspace(-3, 3, vertex_points) * width,
                    )
                    test.assertEqual(int(terms.max()), 6)
                    test.assertLessEqual(error, jacobian_tolerance[precision])
                    lines.append(
                        f"{precision} h={h:g} vertex {angle}: max {ratios.max():.6f} = {ratios.max() / bound:.3f} B, "
                        f"J error {error:.2e}"
                    )
                    test.assertLessEqual(ratios.max(), 2.0 * bound)
    print("tet contact coplanar tilt (" + str(device) + "):\n  " + "\n  ".join(lines), file=sys.stderr)


def test_coplanar_neighbour_tilts_the_force_boundedly(test, device):
    """Shortened ``test_coplanar_neighbour_tilts_the_force_boundedly_long``: only h = 0.1 mm (the largest bound and
    the largest FP32 error), with 61 points over +-3 sqrt(2 h kappa) in the edge and the vertex sweeps (offset 0
    included).

    Keeps every assertion of the long test at that height, in FP64 and FP32, for both sample kinds swept across the
    edge (two window terms everywhere, the Jacobian columns equal to the oracle's at every 5th point, the largest
    ratio within [0.98 B, B]) and both directions through the valence-6 vertex (six terms, the Jacobian, below
    2 B). Only the long version checks h = 0.25 and 0.4 mm and resolves the sweeps finely (241 and 121 points),
    which keeps more margin on the 0.98 B lower check (61 points reach about 0.992 B)."""
    coplanar_neighbour_tilt(test, device, (1.0e-4,), edge_points=61, vertex_points=61)


def test_coplanar_neighbour_tilts_the_force_boundedly_long(test, device):
    """Plan PR3s review round 1, MAJOR 1 (measurement): on a flat target the soft minimum also takes the coplanar
    neighbour of the nearest triangle into the window, and the force tilts away from the shared edge.

    Bound. A sample at height h over triangle a, at lateral distance l from its edge with b: d_a = h (face region,
    direction n), d_b = sqrt(h^2 + l^2) (the edge), direction e_b tilted from n by theta, tan(theta) = l / h. The
    softmax weights are p_a : p_b = 1 : x, x = exp(-Delta / kappa), Delta = d_b - h ~ l^2 / (2 h). The force is
    load (p_a n + p_b e_b), so |F_t| / F_n = p_b sin(theta) / (p_a + p_b cos(theta)) <= x tan(theta) / (1 + x) =
    (l / h) / (1 + exp(Delta / kappa)). With u = l^2 / (2 h kappa) this is sqrt(2 kappa / h) sqrt(u) / (1 + e^u),
    largest at u = 0.738: B(h) ~ 0.278 sqrt(2 kappa / h) (3.9 % at h = 0.1 mm, 2.5 % at 0.25 mm, 2.0 % at 0.4 mm);
    the test computes B(h) exactly over l. Near a vertex every other window triangle t adds at most
    x_t tan(theta_t) / (1 + x_t) <= B(h) (the same steps with the other terms dropped from the denominator), so
    |F_t| / F_n <= (m - 1) B(h) for m window terms. Through the plate's valence-6 vertex the sweeps reach 1.92 B (a
    probe over 24 directions found no larger value), so the test bounds them by 2 B.

    Measured: a vertex sample and a P1Q3 sample swept across an interior top edge of a plate at h = 0.1, 0.25 and
    0.4 mm (241 points over +-3 sqrt(2 h kappa)), FP64 and FP32: the largest ratio lies within 2 % below B(h) (the
    sweep's resolution) and not above it. A vertex sample swept through the plate's valence-6 vertex along two
    directions stays below 2 B(h). At every 5th point the sample's Jacobian columns equal the oracle's
    (``soft_min_response``; 1e-12 in FP64, ``JACOBIAN_TOLERANCE_FP32`` in FP32). The measured ratios are written to
    stderr."""
    coplanar_neighbour_tilt(test, device, (1.0e-4, 2.5e-4, 4.0e-4), edge_points=241, vertex_points=121)


def funnel(radius=3.0e-3, depth=1.5e-4, height=3.0e-3, ring=6):
    """A body whose top is a shallow concave hexagonal funnel around its top vertex (valence 6, depth / radius =
    0.05), closed by a cone below."""
    angles = 2.0 * np.pi * np.arange(ring) / ring
    vertices = np.array(
        [[0.0, 0.0, -depth], *[[radius * np.cos(a), radius * np.sin(a), 0.0] for a in angles], [0.0, 0.0, -height]]
    )
    tets = np.array([[0, 1 + i, 1 + (i + 1) % ring, ring + 1] for i in range(ring)], dtype=np.int64)
    for tet in tets:
        q = vertices[tet]
        if np.dot(q[1] - q[0], np.cross(q[2] - q[0], q[3] - q[0])) < 0:
            tet[2], tet[3] = tet[3], tet[2]
    return vertices, tets


def test_truncated_curvature_matches_reference(test, device):
    """Plan PR3s review round 1, MAJOR 2: a tet vertex 0.3 mm above the bottom of a concave hexagonal funnel, 10.8
    kappa off its axis, has six window terms at different distances whose directions and target barycentrics differ:
    the soft minimum's covariance has rank >= 3 on the dynamic coordinates. The solver's curvature factors 1 and 2
    equal the oracle's truncation (``numpy.linalg.eigh``, the two largest directions) and differ from the full
    covariance by the dropped part; the window statistics count the drop and report the oracle's dropped share of
    the trace and dropped stiffness relative to the Gauss-Newton term (to 1e-9 in FP64, 1e-3 in FP32). FP64 and FP32
    (the curvature looser by the FP32 rounding of the directions). A second variant fixes particle 7 (the apex of the
    cone that closes the funnel below) and every other rim vertex, so the covariance, its truncation and |J|^2 are
    restricted to the dynamic columns, compared with the oracle's ``dynamic=`` path; the oracle's dropped stiffness
    with all particles dynamic differs from the restricted one by far more than the tolerance, so the restriction is
    tested. The measured relative deviations of the statistics are written to stderr."""
    kappa = DISTANCE_SMOOTHING
    lower = funnel()
    apex = np.array([10.0 * kappa, 4.0 * kappa, lower[0][0, 2] + 3.0e-4])
    bodies = [lower, probe_tet(apex)]
    cases = itertools.product(
        (("fp64", 1e-12, 1e-9), ("fp32", 1e-4, 1e-3)), (("all dynamic", ()), ("fixed", (1, 3, 5, 7)))
    )
    deviations = []
    for (precision, tolerance, statistics_tolerance), (name, fixed) in cases:
        with test.subTest(precision=precision, target=name):
            solver, state, ranges = contact_solver(device, bodies, precision=precision, fixed_particles=fixed)
            contact = evaluate_at(solver, state)
            count = contact._candidate_count
            terms = contact.window_terms.numpy()[:count]
            i = int(np.argmax(terms))
            test.assertEqual(int(terms[i]), DISTANCE_TERMS)
            test.assertEqual(int((terms > 3).sum()), 1)
            x = state.particle_q.numpy().astype(np.float64)
            r = contact_references(contact, bodies, ranges, x)[i]
            test.assertGreater(r["d"], 0.0)
            test.assertEqual(len(set(np.round(r["distance"] / kappa, 3))), DISTANCE_TERMS)
            rows = np.asarray(solver._actors.maps["particle_to_global"])
            held = [v for v in fixed if v in r["support"]]
            test.assertEqual(len(held), 3 if fixed else 0)
            test.assertTrue(all(rows[v] < 0 for v in held))
            dynamic = [3 * k + a for k, v in enumerate(r["support"]) if rows[v] >= 0 for a in range(3)]
            eigenvalues = np.sort(np.linalg.eigvalsh(r["curvature"][np.ix_(dynamic, dynamic)]))[::-1]
            test.assertGreater(eigenvalues[2], 1e-4 * eigenvalues[0])
            candidates = contact.pool.candidates
            k = int(candidates.support_counts.numpy()[i])
            columns = candidates.columns.numpy()[i, :k]
            factors = candidates.factors.numpy()[i, :, :k].astype(np.float64)
            weights = candidates.weights.numpy()[i].astype(np.float64)
            index = {v: n for n, v in enumerate(r["support"])}
            particle = {int(rows[v]): v for v in r["support"] if rows[v] >= 0}
            dofs = [3 * index[particle[int(c) - int(c) % 3]] + int(c) % 3 for c in columns]
            device_curvature = sum(weights[c] * np.outer(factors[c], factors[c]) for c in (1, 2))
            truncated = r["curvature_top2"][np.ix_(dofs, dofs)]
            full = r["curvature"][np.ix_(dofs, dofs)]
            scale = np.abs(full).max()
            np.testing.assert_allclose(device_curvature, truncated, rtol=0.0, atol=tolerance * scale)
            test.assertGreater(np.abs(full - truncated).max(), 5.0 * tolerance * scale)
            statistics = contact.window_statistics()
            test.assertEqual(statistics["curvature_dropped"], 1)
            test.assertAlmostEqual(
                statistics["curvature_dropped_fraction"] / r["dropped_fraction"], 1.0, delta=statistics_tolerance
            )
            test.assertAlmostEqual(
                statistics["curvature_dropped_stiffness"] / r["dropped_stiffness"], 1.0, delta=statistics_tolerance
            )
            deviations.append(
                f"{precision} {name}: dropped fraction {statistics['curvature_dropped_fraction'] / r['dropped_fraction'] - 1:+.2e}, "
                f"dropped stiffness {statistics['curvature_dropped_stiffness'] / r['dropped_stiffness'] - 1:+.2e} "
                f"(tolerance {statistics_tolerance:g})"
            )
            if fixed:
                s, _target, begin, end = contact.contacts.numpy()[i]
                particles, beta, weight = slot_sample(contact, s)
                # The reference's sign comes from the winding number; d = sign D with D > 0 recovers it, so the two
                # oracle calls differ only in the dynamic restriction.
                sign = float(np.sign(r["d"]))
                test.assertNotEqual(sign, 0.0)
                everything = oracle.soft_min_response(
                    particles,
                    beta,
                    x,
                    contact.host_tables.triangles[contact.pairs.numpy()[begin:end]],
                    sign,
                    weight,
                    contact.thickness,
                    contact.stiffness,
                    contact.smoothing,
                    **SOFTMIN,
                )
                test.assertGreater(
                    abs(r["dropped_stiffness"] / everything["dropped_stiffness"] - 1.0), 100.0 * statistics_tolerance
                )
    print("tet contact truncated curvature (" + str(device) + "):\n  " + "\n  ".join(deviations), file=sys.stderr)


def test_zero_distance_with_tied_triangles(test, device):
    """Plan PR3s review round 1, MINOR 1: a tet vertex moved exactly onto the interior vertex of a flat top face (d_min
    = 0, the six triangles around the vertex all at distance 0) takes the nearest-triangle response: no curvature,
    support on the nearest triangle only, force load n with load = w k eps and n the vertex's pseudo-normal +z. Just
    above and just below (d = +-1e-9 m, inside the taper band with tau ~ 4e-13) the soft-minimum response agrees with
    it to the load's change k w 1e-9 and the taper's slope term (relative tau' kappa log 6 ~ 2e-9). Positions are
    exact binary fractions, so the anchor-relative distance is 0."""
    vertices, tets, _edges, valence = flat_target(origin=(-5.0e-3, -5.0e-3, -5.0e-3))
    centre = int(np.flatnonzero(valence == 6)[0])
    test.assertEqual(tuple(vertices[centre]), (0.0, 0.0, 0.0))
    lift = 2.0**-12
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, ranges = contact_solver(
                device, [(vertices, tets), probe_tet(np.array([0.0, 0.0, lift]))], precision=precision
            )
            contact = solver._tet_contact
            contact.begin_step(state)
            tables = contact.host_tables
            sample = 3 * contact.triangle_count + int(np.flatnonzero(tables.vertex_particle == ranges[1][0])[0])
            entries = contact.contacts.numpy()[: contact._candidate_count]
            slot = int(np.flatnonzero((entries[:, 0] == sample) & (entries[:, 1] == 0))[0])
            weight = contact.weights["vertex"][sample - 3 * contact.triangle_count]
            responses = {}
            for name, gap in (("zero", 0.0), ("above", 1.0e-9), ("below", -1.0e-9)):
                steps = np.zeros_like(state.particle_q.numpy())
                steps[ranges[1][0] : ranges[1][1], 2] = gap - lift
                contact.evaluate(wp.array(steps, dtype=state.particle_q.dtype, device=device), DT)
                candidates = contact.pool.candidates
                count = int(candidates.force_counts.numpy()[slot])
                rows = candidates.force_rows.numpy()[slot, :count]
                forces = candidates.forces.numpy()[slot, :count].astype(np.float64)
                responses[name] = {
                    "terms": int(contact.window_terms.numpy()[slot]),
                    "own": forces[:3],
                    "target": np.bincount(rows[3:] // 3, minlength=len(vertices)) > 0,
                    "target_force": forces[3:].reshape(-1, 3).sum(axis=0),
                    "weights": candidates.weights.numpy()[slot].astype(np.float64),
                }
            zero = responses["zero"]
            test.assertEqual(zero["terms"], int(valence[centre]))
            test.assertEqual(int(zero["target"].sum()), 3)
            test.assertEqual(tuple(zero["weights"][1:]), (0.0, 0.0))
            load = weight * K * EPS
            tolerance = 1e-12 if precision == "fp64" else 1e-6
            np.testing.assert_allclose(zero["own"], [0.0, 0.0, load], rtol=tolerance, atol=tolerance * load)
            np.testing.assert_allclose(zero["target_force"], -zero["own"], rtol=0.0, atol=tolerance * load)
            # The load changes by k w 1e-9; J also carries the taper's slope, a factor 1 - tau' kappa log 6 on the force.
            taper = DISTANCE_TAPER * DISTANCE_SMOOTHING
            r = 1.0e-9 / taper
            slope = 30.0 * r * r * (1.0 - r) ** 2 / taper * DISTANCE_SMOOTHING * np.log(int(valence[centre]))
            for name in ("above", "below"):
                test.assertEqual(responses[name]["terms"], int(valence[centre]))
                change = K * weight * 1.0e-9 + load * slope + tolerance * load
                np.testing.assert_allclose(responses[name]["own"], zero["own"], rtol=0.0, atol=change)
                np.testing.assert_allclose(responses[name]["target_force"], zero["target_force"], rtol=0.0, atol=change)


#: Run in a fresh interpreter: the generic tet contact kernels' overloads at import, and after the tilted-cube pair
#: (with contacts) is built and evaluated by an FP64 and an FP32 solver on the CPU; every tet contact kernel launched
#: per precision (``wp.launch`` wrapped), and the frozen contact count.
_OVERLOAD_PROBE = """
import json
import warp as wp
from newton._src.solvers.monolithic import tet_contact

module = wp.get_module(tet_contact.__name__)


def overloads():
    return {name: sorted(kernel.overloads) for name, kernel in module.kernels.items() if kernel.is_generic}


before = overloads()
launched = set()
launch = wp.launch


def recording(kernel, *args, **kwargs):
    if getattr(kernel, "module", None) is module:
        launched.add(kernel.key)
    return launch(kernel, *args, **kwargs)


wp.launch = recording
from newton.tests.test_monolithic_contact_tet import TILTED, contact_solver, evaluate_at, tilted_pair

runs = {}
for precision in ("fp64", "fp32"):
    launched.clear()
    solver, state, _ranges = contact_solver("cpu", tilted_pair(), precision=precision, config=TILTED)
    contact = evaluate_at(solver, state)
    contact.count_inside(state.particle_q)  # the publication-time count
    runs[precision] = {"contacts": int(contact._candidate_count), "launched": sorted(launched)}
print("OVERLOADS " + json.dumps({"before": before, "after": overloads(), "runs": runs}))
"""


def test_kernel_overloads_are_declared_at_import(test, device):
    """A generic kernel overload first created at launch changes the tet contact module, which is then rebuilt with
    all earlier overloads (16 builds, 2.2 h of CUDA compile from a cold cache before b76926c1). The FP32 and FP64
    overloads of every generic kernel of the module are declared at import, so building and evaluating the tilted-cube
    pair (111 frozen contacts, asserted) with an FP64 and an FP32 solver in a fresh interpreter, and counting the
    samples inside other tets as publication does, launches every generic kernel of the module, the response kernel
    included, and adds no overload: one module build covers both precisions.
    The probe's report is written to stderr. Host-side bookkeeping, the same on every device, so the probe runs on
    the CPU."""
    result = subprocess.run(
        [sys.executable, "-c", _OVERLOAD_PROBE],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        timeout=3600,
        check=False,
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("OVERLOADS ")]
    test.assertEqual(result.returncode, 0, result.stderr[-2000:])
    test.assertEqual(len(lines), 1, result.stdout[-2000:])
    print(f"tet contact overload probe: {lines[0]}", file=sys.stderr)
    report = json.loads(lines[0][len("OVERLOADS ") :])
    generic = sorted(report["before"])
    test.assertIn("_respond", generic)
    for precision, run in report["runs"].items():
        with test.subTest(precision=precision):
            # The fixture's frozen contact count at the start (as test 3 pins its 29 one-term contacts).
            test.assertEqual(run["contacts"], 111, run)
            test.assertTrue(set(generic) <= set(run["launched"]), run["launched"])
    test.assertEqual(report["after"], report["before"])
    test.assertTrue(all(len(keys) == 2 for keys in report["before"].values()), report["before"])


class TestMonolithicContactTet(unittest.TestCase):
    pass


devices = get_test_devices()
for _test in (
    test_sample_weights_partition_the_area,
    test_planar_press_load,
    test_translation_changes_load_boundedly,
    test_capacity_overflow_rolls_back,
    test_far_coordinates_fail_and_roll_back,
    test_candidate_query_matches_brute_force,
    test_configuration_enters_the_checkpoint_identity,
    test_slot_order_does_not_change_results,
    test_far_apart_matches_disabled,
    test_with_cloth_and_cable_contact,
    test_averaged_exact_tets_beside_contact_and_cloth,
    test_invalid_configuration_names_the_field,
    test_initial_intersections,
    test_energy_residual_and_tangent,
    test_candidates_stay_frozen_within_trials,
    test_existing_pools_keep_fifteen_force_terms,
    test_fixed_tet_is_an_obstacle,
    test_deep_predictor_sets_no_flag,
    test_vertex_sample_on_concave_crease_converges,
    test_vertex_sample_on_concave_crease_near_the_surface_converges,
    test_soft_minimum_matches_oracle,
    test_soft_minimum_is_smooth_along_paths,
    test_judge_energy_equals_pool_energy,
    test_state_schema_and_fields,
    test_publication_adds_the_split_force,
    test_summary_matches_the_reference,
    test_failed_evaluation_leaves_the_summary_zero,
    test_reset_and_failed_step_keep_the_published_fields,
    test_tet_contact_diagnostics,
    test_support_width_and_truncation,
    test_dense_vertex_warns_and_overflows,
    test_coplanar_neighbour_tilts_the_force_boundedly,
    test_coplanar_neighbour_tilts_the_force_boundedly_long,
    test_truncated_curvature_matches_reference,
    test_zero_distance_with_tied_triangles,
    test_one_term_windows_match_pr3a,
):
    add_function_test(TestMonolithicContactTet, _test.__name__, _test, devices=devices)
add_function_test(
    TestMonolithicContactTet, "test_graph_matches_eager", test_graph_matches_eager, devices=get_cuda_test_devices()
)
add_function_test(
    TestMonolithicContactTet,
    "test_kernel_overloads_are_declared_at_import",
    test_kernel_overloads_are_declared_at_import,
    devices=[d for d in devices if d.is_cpu],
)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
