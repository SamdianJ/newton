# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Several disjoint tet bodies in one Monolithic scene (P9e PR1).

Each connected tet component is one tet actor ``Actor("tet", k)``, ``k`` ascending by the
smallest particle id. The tet actors are contiguous in the DoF order and share one tet
objective, producer, triplet pattern and 3x3 preconditioner blocks; each tet is its own
convergence group (``tet_<k>_x``). One tet keeps the trunk names and layout.
"""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import contact_pipeline, pcg_common
from newton._src.solvers.monolithic.actors import ActorTable, TetBoundaryError
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices

DT = 1e-3
GRID = {
    "dim_x": 2,
    "dim_y": 1,
    "dim_z": 1,
    "cell_x": 0.01,
    "cell_y": 0.01,
    "cell_z": 0.01,
    "density": 1000.0,
    "k_mu": 3846.1538,
    "k_lambda": 5769.231,
    "k_damp": 0.0,
    "add_surface_mesh_edges": False,
}
OFFSETS = (0.0, 0.1)


def add_grid(builder, x, *, z=0.0, radius=0.0, **options):
    """A 2x1x1-cell soft grid (12 particles, 10 tets) at ``(x, 0, z)``."""
    builder.add_soft_grid(
        pos=wp.vec3(x, 0.0, z),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        particle_radius=radius,
        **GRID,
        **options,
    )


def tet_builder(offsets=OFFSETS, *, gravity=(0.0, 0.0, -9.81), ground=False, link=False, cable=False, **options):
    """Disjoint soft grids, optionally on a ground plane, with a prismatic link or a far cable."""
    builder = newton.ModelBuilder(gravity=gravity)
    shape = builder.ShapeConfig(density=0.0, margin=0.0)
    if ground:
        builder.add_shape_plane(width=0.0, length=0.0, cfg=shape)
    if link:
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.5, 0.5), wp.quat_identity()), mass=1.0, inertia=wp.diag(wp.vec3(0.01))
        )
        joint = builder.add_joint_prismatic(
            -1,
            body,
            axis=newton.Axis.X,
            parent_xform=wp.transform(wp.vec3(0.0, 0.5, 0.5), wp.quat_identity()),
            limit_ke=0.0,
            limit_kd=0.0,
        )
        builder.add_articulation([joint])
    cables = []
    if cable:
        ids = tuple(
            builder.add_particle(wp.vec3(0.0, -0.3 - 0.02 * k, 0.1), wp.vec3(0.0), mass)
            for k, mass in enumerate((0.0, 1e-3, 5e-4))
        )
        cables.append(
            SolverMonolithic.CableInput(
                particle_ids=ids,
                EA=10.0,
                bending=((2e-3, 0.0), (0.0, 1e-3)),
                GJ=1e-3,
                radius=0.002,
                linear_density=0.05,
                rest_theta=(0.0, 0.0),
                rest_director=((0, 0, 1), (0, 0, 1)),
                fixed_theta=(True, False),
            )
        )
    for x in offsets:
        add_grid(builder, x, **options)
    return builder, cables


def make_solver(model, precision="fp64", **options):
    options.setdefault("pcg_mode", SolverMonolithic.PCGMode.PRODUCTION)
    return SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        mass_mode="lumped",
        precision=SolverMonolithic.Precision(precision),
        **options,
    )


def tet_solver(device, offsets=OFFSETS, precision="fp64", *, solver_options=None, **options):
    builder, cables = tet_builder(offsets, **options)
    model = builder.finalize(device=device)
    return make_solver(model, precision, cable_inputs=cables, **(solver_options or {}))


def displacement(start):
    """A smooth, nonuniform displacement field of the rest positions [m]."""
    x, y, z = start[:, 0], start[:, 1], start[:, 2]
    return 1e-3 * np.stack((np.sin(37 * x + 11 * y), np.cos(23 * y + 7 * z), np.sin(13 * z + 5 * x)), axis=1)


def evaluate_system(solver):
    """E, r and the raw matrix B at x_n + displacement(x_n), after one step binds the step-start state."""
    state = solver.create_state(dt=DT)
    solver.step(state, state, solver.create_control(), dt=DT)
    start = solver._original.particle_q.numpy().astype(np.float64)
    dx = displacement(start)
    solver._trial.particle_q.assign(start + dx)
    solver._displacement(solver._trial).assign(dx)
    energy, residual, _ = solver._evaluate(solver._trial, DT)
    solver._assemble(0)
    matrix = solver._linear.densify_for_test(generation=solver._generation).raw_matrix
    return float(energy), np.asarray(residual).copy(), np.asarray(matrix).copy()


def tet_actors(solver):
    return [actor for actor in solver._actors.actors if actor.kind == "tet"]


def interleaved_model(device, **options):
    """The two grids of ``tet_builder`` with interleaved particle ids: tet 0 even, tet 1 odd (after any cable
    particles); ``options`` (ground, cable) as in ``tet_builder``. Returns (model, cable inputs)."""
    parts = []
    for x in OFFSETS:
        part = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        add_grid(part, x)
        parts.append(part)
    builder, cables = tet_builder((), **options)
    base, count = builder.particle_count, len(parts[0].particle_q)
    for i in range(count):
        for part in parts:
            builder.add_particle(
                part.particle_q[i], part.particle_qd[i], part.particle_mass[i], part.particle_radius[i]
            )
    for c, part in enumerate(parts):
        for tet, material in zip(part.tet_indices, part.tet_materials, strict=True):
            builder.add_tetrahedron(*(base + 2 * i + c for i in tet), *material)
    for c, part in enumerate(parts):
        for tri in part.tri_indices:
            builder.add_triangle(
                *(base + 2 * i + c for i in tri), tri_ke=0.0, tri_ka=0.0, tri_kd=0.0, tri_drag=0.0, tri_lift=0.0
            )
    return builder.finalize(device=device), cables


def interleaved_ids(base, count=12):
    """Interleaved particle id of each contiguous id ``base + 12 c + i`` (tet c, local i)."""
    return np.array([base + 2 * i + c for c in range(2) for i in range(count)])


def face_tet_by_position(model):
    """Tet of each triangle from its rest position (grid k spans x in [OFFSETS[k], OFFSETS[k] + 0.02]), independent
    of the solver's tables; -1 for a triangle outside both grids."""
    x = model.particle_q.numpy()[model.tri_indices.numpy()][:, :, 0].mean(axis=1)
    result = np.full(len(x), -1)
    for k, offset in enumerate(OFFSETS):
        result[(x >= offset - 1e-9) & (x <= offset + 0.02 + 1e-9)] = k
    return result


def element_interleaved_model(device, *, mirror_tet1=False):
    """The two grids of ``tet_builder`` with contiguous particles but tets added alternately from grid 0 and grid 1
    (element order 0, 1, 0, 1, ...); ``mirror_tet1`` mirrors grid 1's start positions (det F = -1)."""
    parts = []
    for x in OFFSETS:
        part = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        add_grid(part, x)
        parts.append(part)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    bases = []
    for part in parts:
        bases.append(builder.particle_count)
        for i in range(len(part.particle_q)):
            builder.add_particle(
                part.particle_q[i], part.particle_qd[i], part.particle_mass[i], part.particle_radius[i]
            )
    for row in range(len(parts[0].tet_indices)):
        for part, base in zip(parts, bases, strict=True):
            builder.add_tetrahedron(*(base + i for i in part.tet_indices[row]), *part.tet_materials[row])
    for part, base in zip(parts, bases, strict=True):
        for tri in part.tri_indices:
            builder.add_triangle(
                *(base + i for i in tri), tri_ke=0.0, tri_ka=0.0, tri_kd=0.0, tri_drag=0.0, tri_lift=0.0
            )
    model = builder.finalize(device=device)
    if mirror_tet1:
        positions = model.particle_q.numpy()
        center = positions[bases[1] :].mean(axis=0)
        positions[bases[1] :, 0] = 2 * center[0] - positions[bases[1] :, 0]
        model.particle_q.assign(positions)
    return model


def test_two_tets_are_adjacent_actors(test, device):
    """Two disjoint tets: two adjacent actors, correct particle_to_global, E/r/B of the two separate scenes."""
    both = tet_solver(device)
    actors = tet_actors(both)
    test.assertEqual([(a.kind, a.source_index) for a in actors], [("tet", 0), ("tet", 1)])
    test.assertEqual(actors[1].dof_start, actors[0].dof_start + actors[0].dof_count)
    rows = both._actors.maps["particle_to_global"]
    for actor in actors:
        for i, particle in enumerate(actor.dynamic_particle_indices):
            test.assertEqual(rows[particle], actor.dof_start + 3 * i)
    test.assertEqual(set(actors[0].particle_indices).intersection(actors[1].particle_indices), set())
    test.assertEqual(
        both._layout.indices("tet").tolist(), list(range(actors[0].dof_start, both._layout.scalar_dof_count))
    )
    np.testing.assert_array_equal(both._actors.element_tet, np.repeat([0, 1], both.model.tet_count // 2))
    energy, residual, matrix = evaluate_system(both)
    parts = [evaluate_system(tet_solver(device, (x,))) for x in OFFSETS]
    n = len(parts[0][1])
    test.assertAlmostEqual(energy, parts[0][0] + parts[1][0], delta=1e-12 * max(1.0, abs(energy)))
    np.testing.assert_array_equal(residual, np.concatenate((parts[0][1], parts[1][1])))
    np.testing.assert_array_equal(matrix[:n, :n], parts[0][2])
    np.testing.assert_array_equal(matrix[n:, n:], parts[1][2])
    test.assertFalse(matrix[:n, n:].any() or matrix[n:, :n].any())


def test_interleaved_particle_ids(test, device):
    """Interleaved ids (tet 0 even, tet 1 odd): mapping, residual and tangent equal the contiguous scene."""
    interleaved = make_solver(interleaved_model(device)[0])
    actors = tet_actors(interleaved)
    test.assertEqual([a.particle_indices for a in actors], [tuple(range(0, 24, 2)), tuple(range(1, 24, 2))])
    rows = interleaved._actors.maps["particle_to_global"]
    for actor in actors:
        for i, particle in enumerate(actor.dynamic_particle_indices):
            test.assertEqual(rows[particle], actor.dof_start + 3 * i)
    np.testing.assert_array_equal(interleaved._tet.ids.numpy(), [*range(0, 24, 2), *range(1, 24, 2)])
    expected = evaluate_system(tet_solver(device))
    energy, residual, matrix = evaluate_system(interleaved)
    test.assertEqual(energy, expected[0])
    np.testing.assert_array_equal(residual, expected[1])
    np.testing.assert_array_equal(matrix, expected[2])


def test_interleaved_elements(test, device):
    """Tets of two bodies added alternately: one element run per element (with a warning), residual and tangent
    bit for bit those of the contiguous scene, and an inversion of tet 1 attributed to tet 1 only."""
    with test.assertWarnsRegex(RuntimeWarning, r"20 contiguous runs for 2 tets \(more than 4 per tet\)"):
        interleaved = make_solver(element_interleaved_model(device))
    test.assertEqual(len(interleaved._tet._element_runs), interleaved.model.tet_count)
    np.testing.assert_array_equal(interleaved._actors.element_tet, np.tile([0, 1], interleaved.model.tet_count // 2))
    expected = evaluate_system(tet_solver(device))
    energy, residual, matrix = evaluate_system(interleaved)
    test.assertAlmostEqual(energy, expected[0], delta=1e-12 * max(1.0, abs(energy)))
    np.testing.assert_array_equal(residual, expected[1])
    np.testing.assert_array_equal(matrix, expected[2])
    with test.assertWarns(RuntimeWarning):
        mirrored = make_solver(element_interleaved_model(device, mirror_tet1=True))
    state = mirrored.create_state(dt=DT)
    mirrored.step(state, state, mirrored.create_control(), dt=DT)
    stats = mirrored.last_stats
    test.assertEqual(stats.status, SolverMonolithic.Status.TET_INVERSION)
    test.assertRegex(stats.failure_reason, r"det F below the guard 0\.2 in tet 1 \(min det F -1")
    test.assertNotIn("tet 0 (", stats.failure_reason)
    per_tet = stats.variational["per_tet_min_det_f"]
    test.assertAlmostEqual(per_tet[0], 1.0, delta=1e-6)
    test.assertAlmostEqual(per_tet[1], -1.0, delta=1e-6)


def test_component_boundary_is_validated(test, device):
    """A missing or an extra face of tet 1 is rejected, and the subreason names tet 1."""
    builder, _ = tet_builder()
    model = builder.finalize(device=device)
    faces = model.tri_indices.numpy()
    first_particle = len(tet_actors(make_solver(model))[0].particle_indices)
    tet1 = np.flatnonzero(faces.min(axis=1) >= first_particle)
    missing = np.delete(faces, tet1[0], axis=0)
    # An interior face of tet 1 (shared by two of its tets) is not a boundary face.
    tets = model.tet_indices.numpy()
    shared = {}
    for tet in tets[tets.min(axis=1) >= first_particle]:
        for opposite in range(4):
            key = tuple(sorted(np.delete(tet, opposite)))
            shared[key] = shared.get(key, 0) + 1
    interior = next(face for face, count in shared.items() if count == 2)
    extra = np.vstack((faces, interior))
    for name, triangles, pattern in (
        ("missing", missing, r"missing_or_extra_faces: boundary faces missing \(tet 1\)"),
        ("extra", extra, r"missing_or_extra_faces: extra triangles \(tet 1\)"),
    ):
        with test.subTest(name):
            broken = builder.finalize(device=device)
            broken.tri_indices = wp.array(triangles, dtype=int, device=device)
            with test.assertRaisesRegex(TetBoundaryError, "INVALID_BOUNDARY: " + pattern):
                ActorTable.from_model(broken)


def test_actor_order_keeps_tets_contiguous(test, device):
    """actor_order may move the tet block but not split it or reorder tets inside it (K10)."""
    builder, _ = tet_builder(link=True)
    model = builder.finalize(device=device)
    canonical = ActorTable.from_model(model)
    test.assertEqual(
        [(a.kind, a.source_index) for a in canonical.actors], [("articulation", 0), ("tet", 0), ("tet", 1)]
    )
    moved = ActorTable.from_model(model, actor_order=(1, 2, 0))
    test.assertEqual([(a.kind, a.source_index) for a in moved.actors], [("tet", 0), ("tet", 1), ("articulation", 0)])
    for order, pattern in (
        ((1, 0, 2), "position 2 holds tet 1, expected tet 1 at position 1"),
        ((0, 2, 1), "position 1 holds tet 1, expected tet 0 at position 1"),
        ((2, 1, 0), "position 0 holds tet 1, expected tet 0 at position 0"),
    ):
        with test.subTest(order=order):
            with test.assertRaisesRegex(ValueError, "contiguous in ascending tet order; " + pattern):
                ActorTable.from_model(model, actor_order=order)


def _loaded_tau(device, offsets, *, load):
    """Frozen per-row tolerances after one step without gravity; ``load`` pushes the particles of the first grid."""
    builder, _ = tet_builder(offsets, gravity=(0.0, 0.0, 0.0), fix_left=True)
    solver = make_solver(builder.finalize(device=device))
    state = solver.create_state(dt=DT)
    if load:
        force = np.zeros((solver.model.particle_count, 3), dtype=np.float32)
        force[: len(tet_actors(solver)[0].particle_indices), 2] = -0.5
        state.particle_f.assign(force)
    solver.step(state, state, solver.create_control(), dt=DT)
    test_stats = solver.last_stats
    return solver, test_stats, solver._criterion.tau.numpy().copy()


def test_per_tet_convergence_groups(test, device):
    """One loaded and one resting tet: each tet's tolerance uses only its own reference residual (K6 names)."""
    both, stats, tau = _loaded_tau(device, OFFSETS, load=True)
    test.assertTrue(stats.converged, stats)
    _, _, tau_loaded = _loaded_tau(device, OFFSETS[:1], load=True)
    _, _, tau_resting = _loaded_tau(device, OFFSETS[1:], load=False)
    actors = tet_actors(both)
    first = slice(actors[0].dof_start, actors[0].dof_start + actors[0].dof_count)
    second = slice(actors[1].dof_start, actors[1].dof_start + actors[1].dof_count)
    np.testing.assert_array_equal(tau[first], tau_loaded)
    np.testing.assert_array_equal(tau[second], tau_resting)
    # The resting tet is not judged relative to the loaded one.
    test.assertLess(tau[second].max(), 1e-3 * tau[first].max())
    test.assertEqual([name for name, _, _ in both._layout.groups], ["global", "tet_0_x", "tet_1_x"])
    test.assertEqual(both._criterion.rows.names, ("tet_0_x", "tet_1_x"))
    test.assertEqual([name for name, _ in both._problem.blocks], ["global", "tet_0_x", "tet_1_x"])
    blocks = stats.variational["tet_blocks"]
    test.assertEqual(set(blocks), {"tet_0_x", "tet_1_x"})
    for name, values in blocks.items():
        test.assertIn("convergence_ratio_" + name, values)
    test.assertNotIn("convergence_ratio_x", both._metrics)
    _, aliases = pcg_common.group_data(both._layout)
    test.assertEqual(aliases.tolist(), [0, -1, -1])
    floors, _ = pcg_common.group_policy(both._layout, both._config)
    test.assertEqual(floors[1:], [both._config.residual_floor_x] * 2)


def _ground_pairs(test, solver):
    """One step on the ground; returns the tet-shape pair records after checking each against its samples, with
    the face -> tet map derived from rest positions (not from the solver's face_tet)."""
    state = solver.create_state(dt=DT)
    solver.step(state, state, solver.create_control(), dt=DT)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    pairs = [p for p in solver.last_stats.variational["actor_contact_pairs"] if p["source"] == -1]
    test.assertEqual([(p["target"], p["tet"], p["kind"]) for p in pairs], [(0, 0, "tet-shape"), (0, 1, "tet-shape")])
    contact = solver._contact
    records = contact.pool.records
    count = int(records.count.numpy()[0])
    identities, values = records.identities.numpy()[:count], records.pairs.numpy()[:count].astype(np.float64)
    samples = contact._batch.all_samples
    sources, faces = samples.sources.numpy(), samples.faces.numpy()
    face_tet = face_tet_by_position(solver.model)
    sums, counted = np.zeros((2, 2, 6)), np.zeros(2, dtype=int)
    for key, value in zip(identities.astype(np.int64), values, strict=True):
        if key >= contact.legacy_count and sources[key] == -1:
            sums[face_tet[faces[key]]] += value
            counted[face_tet[faces[key]]] += 1
    test.assertTrue((counted > 0).all())
    for pair in pairs:
        wrench = np.asarray(pair["world_wrench"])
        test.assertGreater(wrench[0, 2], 0.0)  # each tet rests on the ground
        np.testing.assert_allclose(wrench, sums[pair["tet"]], rtol=1e-12, atol=1e-15)
    return state, pairs


def test_tet_shape_pairs_split_by_tet(test, device):
    """Two tets on the ground: the tet-shape pair splits into one record per tet, each the sum of its samples;
    with interleaved particle ids the contact rows (particle_to_global) give the same step bit for bit."""
    builder, cables = tet_builder(ground=True, cable=True)
    contiguous = make_solver(builder.finalize(device=device), cable_inputs=cables)
    state, pairs = _ground_pairs(test, contiguous)
    # The two identical tets, side by side, carry the same normal load (up to the rounding of their offsets).
    loads = [pair["world_wrench"][0][2] for pair in pairs]
    test.assertAlmostEqual(loads[0], loads[1], delta=1e-6 * loads[0])
    model, cables = interleaved_model(device, ground=True, cable=True)
    interleaved = make_solver(model, cable_inputs=cables)
    other, other_pairs = _ground_pairs(test, interleaved)
    base = len(cables[0].particle_ids)
    ids = interleaved_ids(base)
    for name in ("particle_q", "particle_qd"):
        np.testing.assert_array_equal(getattr(other, name).numpy()[ids], getattr(state, name).numpy()[base:])
    np.testing.assert_array_equal(
        other._monolithic_coupled.contact_particle_force.numpy()[ids],
        state._monolithic_coupled.contact_particle_force.numpy()[base:],
    )
    for a, b in zip(pairs, other_pairs, strict=True):
        test.assertEqual(a["world_wrench"], b["world_wrench"])


def test_tet_sample_on_a_face_of_no_tet_raises(test, device):
    """With several tets, a tet-shape sample whose face belongs to no tet has no record to add to: refuse it."""
    builder, cables = tet_builder(ground=True, cable=True)
    solver = make_solver(builder.finalize(device=device), cable_inputs=cables)
    samples = solver._contact.actor_samples
    _, keys, labels, records = contact_pipeline._pair_wrench_tables(samples, solver.model.shape_count)
    split = [(label, k) for label, (a, _, _, k) in zip(labels, records, strict=True) if a == -1]
    test.assertEqual([k for _, k in split], [0, 1])
    test.assertEqual(set(keys[samples.source_shapes == -1]), {label for label, _ in split})
    sample = int(np.flatnonzero(samples.source_shapes == -1)[0])
    for face in (-1, len(solver._actors.face_tet)):
        with test.subTest(face=face):
            orphan = copy.copy(samples)
            orphan.faces = samples.faces.copy()
            orphan.faces[sample] = face
            with test.assertRaisesRegex(ValueError, f"sample {sample} lies on face {face}, which belongs to no tet"):
                contact_pipeline._pair_wrench_tables(orphan, solver.model.shape_count)


def test_forced_stop_reports_each_tet(test, device):
    """A STOPPED_ACCEPTED two-tet step lists each tet group in the stopped candidate's final ratios."""
    builder, _ = tet_builder(gravity=(0.0, 0.0, 0.0), fix_left=True)
    solver = make_solver(builder.finalize(device=device), newton_max_iterations=1, publish_policy="current_iterate")
    state = solver.create_state(dt=DT)
    force = np.zeros((solver.model.particle_count, 3), dtype=np.float32)
    force[:, 2] = -2.0
    state.particle_f.assign(force)
    solver.step(state, state, solver.create_control(), dt=DT)
    stats = solver.last_stats
    test.assertFalse(stats.converged)
    test.assertFalse(stats.rolled_back, stats.failure_reason)
    test.assertEqual(stats.variational["publication_status"], "STOPPED_ACCEPTED")
    ratios = stats.variational["stopped_candidate"]["final_ratios"]
    test.assertIn("tet_0_x", ratios)
    test.assertIn("tet_1_x", ratios)
    test.assertNotIn("x", ratios)
    test.assertEqual(ratios["tet_0_x"], stats.variational["tet_blocks"]["tet_0_x"]["convergence_ratio_tet_0_x"])


def test_radius_and_world_rules(test, device):
    """All tet particles share one radius (the error names both tets) and one world."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    add_grid(builder, 0.0, radius=0.0)
    add_grid(builder, 0.1, radius=0.001)
    with test.assertRaisesRegex(ValueError, r"tet 0 has 0 m and tet 1 has 0\.00100000005 m"):
        make_solver(builder.finalize(device=device))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    for world, x in enumerate(OFFSETS):
        builder.begin_world()
        add_grid(builder, x)
        builder.end_world()
        test.assertEqual(world, builder.world_count - 1)
    with test.assertRaisesRegex(ValueError, "Actors must share one valid world"):
        make_solver(builder.finalize(device=device))


def test_inversion_names_the_tet(test, device):
    """An inverted tet 1 fails with TET_INVERSION naming tet 1 and its min det F; Stats carry min det F per tet."""
    builder, _ = tet_builder(gravity=(0.0, 0.0, 0.0))
    model = builder.finalize(device=device)
    solver = make_solver(model)
    first = len(tet_actors(solver)[0].particle_indices)
    positions = model.particle_q.numpy()
    center = positions[first:].mean(axis=0)
    positions[first:, 0] = 2 * center[0] - positions[first:, 0]  # mirror tet 1: det F = -1 in every element
    model.particle_q.assign(positions)
    solver = make_solver(model)
    state = solver.create_state(dt=DT)
    solver.step(state, state, solver.create_control(), dt=DT)
    stats = solver.last_stats
    test.assertTrue(stats.rolled_back)
    test.assertEqual(stats.status, SolverMonolithic.Status.TET_INVERSION)
    test.assertRegex(stats.failure_reason, r"det F below the guard 0\.2 in tet 1 \(min det F -1")
    test.assertNotIn("tet 0 (", stats.failure_reason)
    per_tet = stats.variational["per_tet_min_det_f"]
    test.assertEqual(len(per_tet), 2)
    # Rest poses are float32: det F is 1 (and -1 mirrored) to float32 rounding.
    test.assertAlmostEqual(per_tet[0], 1.0, delta=1e-6)
    test.assertAlmostEqual(per_tet[1], -1.0, delta=1e-6)
    # Nonfinite inputs and a moved fixed node take precedence in the flag: no det F attribution, though tet 1 is
    # inverted as well.
    from newton._src.solvers.monolithic.solver_types import _StepFailure  # noqa: PLC0415

    for case in ("nan_force", "moved_fixed_node"):
        with test.subTest(case=case):
            builder, _ = tet_builder(gravity=(0.0, 0.0, 0.0), fix_left=True)
            model = builder.finalize(device=device)
            model.particle_q.assign(positions)
            failing = make_solver(model)
            state = failing.create_state(dt=DT)
            failing.step(state, state, failing.create_control(), dt=DT)
            test.assertEqual(failing.last_stats.status, SolverMonolithic.Status.TET_INVERSION)
            start = failing._original.particle_q.numpy()
            failing._trial.particle_q.assign(start)
            failing._displacement(failing._trial).zero_()
            if case == "nan_force":
                forces = failing._frozen_force.numpy()
                forces[0, 2] = np.nan
                failing._frozen_force.assign(forces)
            else:
                fixed = int(np.flatnonzero(model.particle_inv_mass.numpy() == 0)[0])
                moved = start.copy()
                moved[fixed, 2] += 1e-3
                failing._trial.particle_q.assign(moved)
                delta = np.zeros_like(start)
                delta[fixed, 2] = 1e-3
                failing._displacement(failing._trial).assign(delta)
            with test.assertRaises(_StepFailure) as raised:
                failing._evaluate(failing._trial, DT)
            test.assertEqual(raised.exception.status, SolverMonolithic.Status.NONFINITE)
            test.assertEqual(str(raised.exception), f"Invalid tet candidate: [{2 if case == 'nan_force' else 3}]")
    # A healthy step reports both values and the global minimum (an independent per-element check is in
    # test_monolithic_tooling_inspection.test_several_tets_capture).
    healthy = tet_solver(device)
    state = healthy.create_state(dt=DT)
    healthy.step(state, state, healthy.create_control(), dt=DT)
    values = healthy.last_stats.variational["per_tet_min_det_f"]
    test.assertEqual(len(values), 2)
    test.assertEqual(min(values), healthy.last_stats.min_det_f)


def test_checkpoint_round_trip(test, device):
    """A multi-tet checkpoint round-trips; another actor layout of the same Model rejects it."""
    builder, _ = tet_builder(link=True)
    model = builder.finalize(device=device)
    canonical = make_solver(model)
    table = ActorTable.from_model(model, actor_order=(1, 2, 0))
    with patch.object(ActorTable, "from_model", return_value=table):
        other = make_solver(model)
    state = canonical.create_state(dt=DT)
    canonical.step(state, state, canonical.create_control(), dt=DT)
    test.assertTrue(canonical.last_stats.converged, canonical.last_stats)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.npz"
        canonical.save_checkpoint(state, path)
        with np.load(path) as saved:
            test.assertEqual(saved["history.layout_version"].tolist(), [1])  # K1: unchanged
        restored = canonical.create_state(dt=DT)
        canonical.load_checkpoint(restored, path)
        for name in ("particle_q", "particle_qd", "joint_q", "joint_qd"):
            np.testing.assert_array_equal(getattr(restored, name).numpy(), getattr(state, name).numpy())
        target = other.create_state(dt=DT)
        before = target.particle_q.numpy().copy()
        with test.assertRaises(ValueError):
            other.load_checkpoint(target, path)
        np.testing.assert_array_equal(target.particle_q.numpy(), before)


def test_graph_matches_eager_fp32(test, device):
    """CUDA FP32: two tets on the ground step bitwise alike with and without CUDA graphs."""
    runs = [
        tet_solver(device, precision="fp32", ground=True, solver_options={"use_cuda_graph": graph})
        for graph in (False, True)
    ]
    states = [run.create_state(dt=DT) for run in runs]
    for _ in range(5):
        for run, state in zip(runs, states, strict=True):
            run.step(state, state, run.create_control(), dt=DT)
            test.assertFalse(run.last_stats.rolled_back, run.last_stats)
    for name in ("particle_q", "particle_qd"):
        np.testing.assert_array_equal(getattr(states[1], name).numpy(), getattr(states[0], name).numpy())
    np.testing.assert_array_equal(
        states[1]._monolithic_coupled.contact_particle_force.numpy(),
        states[0]._monolithic_coupled.contact_particle_force.numpy(),
    )
    segments = runs[1].last_stats.variational["graphs"]["segments"].values()
    test.assertGreater(sum(int(segment.get("replays", 0)) for segment in segments), 0)


class TestMonolithicTetMultibody(unittest.TestCase):
    pass


for device in get_test_devices():
    for name in (
        "test_two_tets_are_adjacent_actors",
        "test_interleaved_particle_ids",
        "test_interleaved_elements",
        "test_component_boundary_is_validated",
        "test_actor_order_keeps_tets_contiguous",
        "test_per_tet_convergence_groups",
        "test_tet_shape_pairs_split_by_tet",
        "test_forced_stop_reports_each_tet",
        "test_radius_and_world_rules",
        "test_inversion_names_the_tet",
        "test_checkpoint_round_trip",
    ):
        add_function_test(TestMonolithicTetMultibody, name, globals()[name], devices=[device])
    if device.is_cpu:  # host tables only
        add_function_test(
            TestMonolithicTetMultibody,
            "test_tet_sample_on_a_face_of_no_tet_raises",
            test_tet_sample_on_a_face_of_no_tet_raises,
            devices=[device],
        )
    if device.is_cuda:
        add_function_test(
            TestMonolithicTetMultibody, "test_graph_matches_eager_fp32", test_graph_matches_eager_fp32, devices=[device]
        )


if __name__ == "__main__":
    unittest.main()
