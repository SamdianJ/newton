# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Assemble cloth into constant matrix slots and merge the other triplets, against dense host sums."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import cloth_preconditioner
from newton._src.solvers.monolithic.bsr_merge import _MergedScalarBsrReduction
from newton._src.solvers.monolithic.bsr_reduction import _FixedScalarBsrReduction
from newton._src.solvers.monolithic.cloth_system import ClothBatch
from newton._src.solvers.monolithic.linear_types import MonolithicLinearGeneration, MonolithicLinearStatus
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cloth_batching import DT, _Triplets, alone, sheets
from newton.tests.test_monolithic_contact_lazy_force import DT as CONTACT_DT
from newton.tests.test_monolithic_contact_lazy_force import layers
from newton.tests.test_monolithic_joint_mimic import sliders
from newton.tests.test_monolithic_linear_reduction import _tree
from newton.tests.test_monolithic_material_state import scene, snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices

SIZE = 17
# Two joint rows, two cloths of two and one free vertices, four free rows, one cloth vertex, one last row.
BLOCKS = np.array([(2, 2), (2, 5), (5, 2), (5, 5), (8, 8), (13, 13)]).T


def triplets(entries, capacity, dtype, device, *, count=None):
    """A buffer whose first entries are ``(row, column, value)`` and whose tail is poisoned."""
    rows, columns, values = np.full(capacity, -7), np.full(capacity, SIZE + 3), np.full(capacity, np.nan)
    for i, (row, column, value) in enumerate(entries):
        rows[i], columns[i], values[i] = row, column, value
    return SimpleNamespace(
        rows=wp.array(rows, dtype=int, device=device),
        columns=wp.array(columns, dtype=int, device=device),
        values=wp.array(values, dtype=dtype, device=device),
        count=wp.array([len(entries) if count is None else count], dtype=int, device=device),
        status=wp.zeros(1, dtype=int, device=device),
    )


def merged(device, dtype, capacity=512, blocks=BLOCKS):
    """The reduction, with a value per slot that names its place, some of them zero."""
    reduction = _MergedScalarBsrReduction(
        SIZE, capacity, *blocks, device, use_cuda_graph=wp.get_device(device).is_cuda, dtype=dtype
    )
    generator = np.random.default_rng(11)
    dense = np.zeros((SIZE, SIZE), dtype=wp.dtype_to_numpy(dtype))
    values = np.zeros(reduction.slot_count, dtype=dense.dtype)
    slots, widths = reduction.block_slots.numpy(), reduction.block_widths.numpy()
    for block, (row, column) in enumerate(blocks.T):
        entries = generator.normal(size=(3, 3)) * (generator.random((3, 3)) > 0.3)
        dense[row : row + 3, column : column + 3] = entries
        for i in range(3):
            values[slots[block] + i * widths[block] : slots[block] + i * widths[block] + 3] = entries[i]
    reduction.fixed_values.assign(values)
    return reduction, dense


def read(matrix):
    """The published rows, columns and values, after checking that the columns of each row increase strictly."""
    offsets = matrix.offsets.numpy()
    rows = np.repeat(np.arange(matrix.nrow), np.diff(offsets))
    columns, values = matrix.columns.numpy()[: offsets[-1]], matrix.values.numpy()[: offsets[-1]]
    assert np.all(np.diff(rows * matrix.ncol + columns) > 0), "columns must increase strictly within each row"
    return rows, columns, values


def expected(dense, pattern, rows, columns, values):
    """Each position's pairwise sum in input order, added to its slot, and the stored positions."""
    result, stored = dense.copy(), pattern.copy()
    order = np.lexsort((columns, rows))  # stable
    rows, columns, values = rows[order], columns[order], values[order]
    ends = np.flatnonzero(np.r_[(np.diff(rows) != 0) | (np.diff(columns) != 0), len(rows) > 0]) + 1
    for first, last in itertools.pairwise([0, *ends]):
        result[rows[first], columns[first]] += _tree(values[first:last])
        stored[rows[first], columns[first]] |= bool(np.any(values[first:last] != 0))
    return result, stored


def random_entries(generator, choose, count):
    """``count`` triplets on the positions that ``choose(row, column)`` admits, with many duplicates and zeros."""
    positions = [(row, column) for row in range(SIZE) for column in range(SIZE) if choose(row, column)]
    picks = generator.integers(len(positions), size=count)
    values = generator.normal(size=count) * 10.0 ** generator.integers(-3, 4, size=count)
    values[generator.random(count) < 0.2] = 0
    return [(*positions[pick], value) for pick, value in zip(picks, values, strict=True)]


def test_merge_is_the_dense_sum(test, device):
    """Fixed blocks alone, with triplets inside, outside or on both sides of the pattern, and none again after many:
    the matrix has the positions and, bit for bit, the sums of a host evaluation."""
    inside = np.zeros((SIZE, SIZE), dtype=bool)
    for row, column in BLOCKS.T:
        inside[row : row + 3, column : column + 3] = True
    for dtype in (wp.float32, wp.float64):
        reduction, dense = merged(device, dtype)
        generator = np.random.default_rng(7)
        cases = {
            "none": [],
            "inside": random_entries(generator, lambda r, c: inside[r, c], 300),
            "outside": random_entries(generator, lambda r, c: not inside[r, c], 300),
            "both": random_entries(generator, lambda r, c: True, 512),
            "one": [(SIZE - 1, 0, 3.0)],
            "zero": [(0, 0, 0.0), (0, 0, 0.0), (2, 2, 0.0)],
            "cancelled": [(0, 1, 2.0), (0, 1, -2.0), (1, 0, 1.0)],
            "none again": [],
        }
        for name, entries in cases.items():
            with test.subTest(dtype=dtype.__name__, case=name):
                buffer = triplets(entries, 512, dtype, device)
                published = []
                for _ in range(2):
                    reduction.build(buffer, active_count=len(entries))
                    test.assertEqual(int(buffer.status.numpy()[0]), 0)
                    published.append(read(reduction.matrix))
                for first, second in zip(*published, strict=True):
                    np.testing.assert_array_equal(first, second)
                rows, columns, values = published[0]
                listed = np.array(entries, dtype=[("row", int), ("column", int), ("value", dense.dtype)])
                reference, stored = expected(dense, inside, listed["row"], listed["column"], listed["value"])
                np.testing.assert_array_equal(np.c_[rows, columns], np.argwhere(stored))
                np.testing.assert_array_equal(values, reference[stored])


def test_long_sums(test, device):
    """Thousands of terms at one position, as from the contacts of one body, keep the pairwise error bound."""
    generator = np.random.default_rng(3)
    for dtype in (wp.float32, wp.float64):
        reduction, dense = merged(device, dtype, capacity=5000)
        for row, column in ((3, 4), (12, 12)):
            values = np.r_[1e6, generator.random(4998), -1e6].astype(dense.dtype)
            buffer = triplets([(row, column, value) for value in values], 5000, dtype, device)
            reduction.build(buffer, active_count=5000)
            rows, columns, stored = read(reduction.matrix)
            value = stored[(rows == row) & (columns == column)]
            test.assertEqual(value.tolist(), [dense[row, column] + _tree(values)])


def test_failed_builds(test, device):
    """A bad index, value or count is reported, publishes an empty matrix, and does not spoil the next build."""
    good = [(0, 0, 1.0), (2, 3, 2.0)]
    cases = (
        ("row", [*good, (SIZE, 0, 1.0)], None, MonolithicLinearStatus.TRIPLET_INDEX_OUT_OF_RANGE),
        ("column", [*good, (0, -1, 1.0)], None, MonolithicLinearStatus.TRIPLET_INDEX_OUT_OF_RANGE),
        ("nan", [*good, (4, 4, np.nan)], None, MonolithicLinearStatus.NONFINITE_CONTRIBUTION),
        ("infinite", [*good, (0, 4, np.inf)], None, MonolithicLinearStatus.NONFINITE_CONTRIBUTION),
        ("too many", good, 9, MonolithicLinearStatus.GLOBAL_TRIPLET_OVERFLOW),
        ("negative", good, -1, MonolithicLinearStatus.GLOBAL_TRIPLET_OVERFLOW),
    )
    for dtype in (wp.float32, wp.float64):
        reduction, _ = merged(device, dtype, capacity=8)
        largest = float(np.finfo(wp.dtype_to_numpy(dtype)).max)
        overflow = ("sum", [(0, 0, largest), (0, 0, largest)], None, MonolithicLinearStatus.NONFINITE_CONTRIBUTION)
        for name, entries, count, status in (*cases, overflow):
            with test.subTest(dtype=dtype.__name__, case=name):
                buffer = triplets(entries, 8, dtype, device, count=count)
                reduction.build(buffer)
                test.assertEqual(int(buffer.status.numpy()[0]), int(status))
                np.testing.assert_array_equal(reduction.matrix.offsets.numpy(), 0)
                buffer = triplets(good, 8, dtype, device)
                reduction.build(buffer)
                test.assertEqual(int(buffer.status.numpy()[0]), 0)
                test.assertEqual(len(read(reduction.matrix)[0]), 9 * BLOCKS.shape[1] + 1)
        # A count above the caller's, over keys of the larger build before.
        five = [(row, 0, 1.0) for row in range(5)]
        reduction.build(triplets(five, 8, dtype, device), active_count=5)
        buffer = triplets(five, 8, dtype, device)
        reduction.build(buffer, active_count=2)
        test.assertEqual(int(buffer.status.numpy()[0]), int(MonolithicLinearStatus.GLOBAL_TRIPLET_OVERFLOW))
        np.testing.assert_array_equal(reduction.matrix.offsets.numpy(), 0)
        # The device count above the caller's while a wide matrix leaves older keys out of order: no write past ``live``.
        wide = _MergedScalarBsrReduction(300, 8, [0], [0], device, use_cuda_graph=True, dtype=dtype)
        guard = wp.zeros(9, dtype=int, device=device)
        wide.live = guard[:8]
        older = [(0, 5, 1.0), (218, 142, 1.0), (0, 7, 1.0), (0, 8, 1.0)]
        wide.build(triplets(older, 8, dtype, device), active_count=4)
        buffer = triplets([*older, *older], 8, dtype, device)
        wide.build(buffer, active_count=2)
        test.assertEqual(int(buffer.status.numpy()[0]), int(MonolithicLinearStatus.GLOBAL_TRIPLET_OVERFLOW))
        test.assertEqual(int(guard.numpy()[8]), 0)
        buffer = triplets([(0, 1, 2.0)], 8, dtype, device)
        wide.build(buffer, active_count=1)
        test.assertEqual(int(buffer.status.numpy()[0]), 0)
        test.assertEqual(float(wide.matrix.values.numpy()[1]), 2.0)
        # A failure before the build stays reported.
        buffer = triplets(good, 8, dtype, device)
        buffer.status.fill_(int(MonolithicLinearStatus.CONTACT_FACTOR_OVERFLOW))
        reduction.build(buffer)
        test.assertEqual(int(buffer.status.numpy()[0]), int(MonolithicLinearStatus.CONTACT_FACTOR_OVERFLOW))
        np.testing.assert_array_equal(reduction.matrix.offsets.numpy(), 0)


def test_no_other_triplets(test, device):
    """A scene whose only rows are cloth has no triplet capacity at all."""
    reduction, dense = merged(device, wp.float64, capacity=0)
    buffer = triplets([], 0, wp.float64, device)
    reduction.build(buffer, active_count=0)
    rows, columns, values = read(reduction.matrix)
    test.assertEqual(len(rows), 9 * BLOCKS.shape[1])
    np.testing.assert_array_equal(values, dense[rows, columns])


def pyramid(device, precision):
    """Three triangles around one vertex: the vertex opposite two edges of a triangle is the same, so one face couples
    a pair of vertices several times."""
    builder = newton.ModelBuilder()
    for x, y, z in ((0, 0, 0.03), (0.1, 0, 0), (-0.05, 0.08, 0), (-0.05, -0.08, 0)):
        builder.add_particle(wp.vec3(x, y, z), wp.vec3(), 0.01)
    faces = ((0, 1, 2), (0, 2, 3), (0, 3, 1))
    for face in faces:
        builder.add_triangle(*face, tri_ke=50, tri_ka=20, tri_kd=0, tri_drag=0, tri_lift=0)
    model = builder.finalize(device=device)
    points = model.particle_q.numpy().astype(float)
    areas = [np.linalg.norm(np.cross(points[b] - points[a], points[c] - points[a])) / 2 for a, b, c in faces]
    mass = np.zeros(4)
    for face, area in zip(faces, areas, strict=True):
        mass[list(face)] += area / 3
    model.particle_mass.assign(mass.astype(np.float32))
    model.particle_inv_mass.assign((1 / mass).astype(np.float32))
    cloth = SolverMonolithic.ClothInput(triangle_ids=(0, 1, 2), bending=(1e-3, 1e-3), thickness=1e-3, surface_density=1)
    solver = SolverMonolithic(model, cloth_inputs=[cloth], friction_velocity_scale=0.1, precision=precision)
    stencils = solver._cloth_batch.objective.stencils.numpy()
    assert any(len(set(stencil[stencil >= 0])) < np.count_nonzero(stencil >= 0) for stencil in stencils)
    return solver, solver.create_state(dt=DT)


def evaluated(device, precision, build):
    """Cloths evaluated away from rest."""
    solver, state = build(device, precision)
    generator, count = np.random.default_rng(5), solver.model.particle_count
    batch = solver._cloth_batch
    step = wp.array(1e-3 * generator.normal(size=(count, 3)), dtype=batch.step.dtype, device=device)
    residual = wp.zeros(solver._layout.scalar_dof_count, dtype=solver._dtype, device=device)
    batch.begin_step(state, wp.zeros(count, dtype=wp.vec3, device=device))
    batch.evaluate(step, solver.model.gravity, DT, residual, build_tangent=True)
    return solver, step, state, residual


def test_cloth_slots_hold_the_triplet_sums(test, device):
    """Every coupling and inertia entry of several sheets reaches its slot; pairs that share no face have none."""
    for build, precision in itertools.product((sheets, pyramid), ("fp32", "fp64")):
        solver, step, state, residual = evaluated(device, precision, build)
        batch, size = solver._cloth_batch, solver._layout.scalar_dof_count
        reduction = solver._linear._fixed_bsr[0]
        test.assertIsInstance(reduction, _MergedScalarBsrReduction)
        dt = wp.array([DT], dtype=solver._dtype, device=device)
        batch.assemble(None, DT, dt_buffer=dt)
        dense = np.zeros((size, size))
        rows = np.repeat(np.arange(size), np.diff(reduction.fixed_offsets.numpy()))
        columns = reduction.fixed_columns.numpy()
        np.testing.assert_array_equal(rows, reduction.fixed_rows.numpy())
        dense[rows, columns] = reduction.fixed_values.numpy()
        # The same sheets through the triplets that a scene with mimic joints still uses.
        reference, magnitude, terms = np.zeros((3, size, size))
        for single in alone(solver):
            single.begin_step(state, wp.zeros(solver.model.particle_count, dtype=wp.vec3, device=device))
            single.evaluate(step, solver.model.gravity, DT, residual, build_tangent=True)
            matrix = _Triplets(len(single.triplet_rows), single.dtype, device)
            single.assemble(matrix, DT, dt_buffer=dt)
            values = matrix.values.numpy().astype(float)
            for target, value in ((reference, values), (magnitude, abs(values)), (terms, np.ones(len(values)))):
                np.add.at(target, (single.triplet_rows, single.triplet_columns), value)
        np.testing.assert_array_equal(np.argwhere(terms > 0), np.c_[rows, columns])
        unit = np.finfo(wp.dtype_to_numpy(solver._dtype)).eps / 2
        test.assertTrue(np.all(abs(dense - reference) <= 1.01 * terms * unit * magnitude))
        test.assertGreater(np.count_nonzero(dense), 0.9 * len(rows))


def test_nonfinite_slots_fail_the_assembly(test, device):
    """A cloth entry that overflows is found in the built matrix, as a sum of finite triplets that overflows is."""
    for value in (np.nan, np.inf):
        solver, state = sheets(device, "fp32")
        solver.step(state, state, solver.create_control(), dt=DT)
        test.assertTrue(solver.last_stats.converged, solver.last_stats)
        linear, reduction = solver._linear, solver._linear._fixed_bsr[0]
        for sequence, spoiled in ((1, False), (2, True), (3, False)):
            generation = MonolithicLinearGeneration(10**6, 0, 1, sequence)
            linear.begin_assembly(generation)
            # Without the cloth's producer its slots are zero, not those of the last assembly.
            test.assertFalse(reduction.fixed_values.numpy().any())
            reduction.fixed_values.fill_(1)
            reduction.fixed_values[-1:].fill_(value if spoiled else 1)
            status = linear.finalize_assembly(generation=generation).status
            expected = MonolithicLinearStatus.NONFINITE_CONTRIBUTION if spoiled else MonolithicLinearStatus.SUCCESS
            test.assertEqual(status, expected)
        # In a step, whose assembly judges its values with a later read.
        solver, state = sheets(device, "fp32")
        before, assemble = snapshot(state), solver._cloth_batch.assemble

        def spoil(*args, reduction=solver._linear._fixed_bsr[0], assemble=assemble, value=value, **kwargs):
            assemble(*args, **kwargs)
            reduction.fixed_values[-1:].fill_(value)

        with patch.object(solver._cloth_batch, "assemble", spoil):
            solver.step(state, state, solver.create_control(), dt=DT)
        test.assertTrue(solver.last_stats.rolled_back)
        test.assertEqual(solver.last_stats.status, solver.Status.NONFINITE, solver.last_stats)
        for name, array in snapshot(state).items():
            np.testing.assert_array_equal(array, before[name], err_msg=name)


def triplet_route(build):
    """What ``build`` returns when the solver keeps cloth in the triplet buffer, as with mimic joints."""
    empty = (np.empty(0, dtype=int),) * 5
    with patch.object(ClothBatch, "tangent_blocks", lambda batch: empty):
        return build()


def dense_matrix(solver):
    matrix = solver._linear.k_global_scalar_bsr
    rows, columns, values = read(matrix)
    dense = np.zeros((matrix.nrow, matrix.ncol))
    dense[rows, columns] = values
    return dense


def check_against_buffers(test, solver):
    """The published matrix is, bit for bit, the host sum of the cloth's slots and the triplets of the assembly."""
    linear, reduction = solver._linear, solver._linear._fixed_bsr[0]
    count = int(linear._global.count.numpy()[0])
    listed = [getattr(linear._global, name).numpy()[:count] for name in ("rows", "columns", "values")]
    dense = np.zeros((reduction.size, reduction.size), dtype=listed[2].dtype)
    slots = reduction.fixed_rows.numpy(), reduction.fixed_columns.numpy()
    pattern = np.zeros(dense.shape, dtype=bool)
    dense[slots], pattern[slots] = reduction.fixed_values.numpy(), True
    reference, stored = expected(dense, pattern, *listed)
    rows, columns, values = read(reduction.matrix)
    np.testing.assert_array_equal(np.c_[rows, columns], np.argwhere(stored))
    np.testing.assert_array_equal(values, reference[stored])


def mixed(device, precision):
    """Cloth with a joint, a free body, a cable and a tet."""
    _, solver = scene(
        cables=1,
        mechanical=True,
        rigid=True,
        tet=True,
        precision=precision,
        device=device,
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
    )
    return solver, solver.create_state(dt=CONTACT_DT)


def landing(device, precision):
    """A free box lands on two sheets: shape and cloth contact couple rows outside the constant slots."""
    return layers(device, precision, body=True, speed=2.0)


def check_solver_matrix(test, device, build, steps):
    """The matrix after some steps in FP64 is that of the triplet route up to rounding, and so is the motion; the FP32
    steps converge."""
    for precision in ("fp64", "fp32"):
        solver, state = build(device, precision)
        test.assertIsInstance(solver._linear._fixed_bsr[0], _MergedScalarBsrReduction)
        runs = [(solver, state)]
        if precision == "fp64":
            other, other_state = triplet_route(lambda precision=precision: build(device, precision))
            test.assertIs(type(other._linear._fixed_bsr[0]), _FixedScalarBsrReduction)
            test.assertLess(solver._linear._global.capacity, other._linear._global.capacity)
            runs.append((other, other_state))
        for run, run_state in runs:
            for _ in range(steps):
                run.step(run_state, run_state, run.create_control(), dt=CONTACT_DT)
                test.assertTrue(run.last_stats.converged, run.last_stats)
        check_against_buffers(test, solver)
        if precision == "fp64":
            matrix, reference = dense_matrix(solver), dense_matrix(other)
            scale = np.sqrt(np.outer(reference.diagonal(), reference.diagonal()))
            test.assertTrue(np.all(abs(matrix - reference) <= 1e-9 * scale))
            np.testing.assert_allclose(state.particle_q.numpy(), other_state.particle_q.numpy(), rtol=0, atol=1e-9)
        if build is landing:
            for producer in (solver._contact, solver._cloth_contact):
                test.assertGreater(int(producer.pool.records.triplet_count.numpy()[0]), 0)
            rows = solver._contact.pool.records.r_rows.numpy()
            test.assertTrue(np.isin(rows, solver._rigid.rows_numpy).any())


def test_candidate_order_does_not_change_the_matrix(test, device):
    """The query of cloth contact lists its pairs in any order on CUDA; the matrix has the same bits for each."""
    for precision in ("fp32", "fp64"):
        solver, state = landing(device, precision)
        for _ in range(3):
            solver.step(state, state, solver.create_control(), dt=CONTACT_DT)
        problem, contact = solver._problem, solver._cloth_contact
        problem.refresh()
        count, pairs = int(contact.pool.candidates.count.numpy()[0]), contact.pairs.numpy()
        test.assertGreater(count, 20)
        generator, matrices = np.random.default_rng(2), []
        for order in (np.arange(count), np.arange(count)[::-1], generator.permutation(count)):
            shuffled = pairs.copy()
            shuffled[:count] = pairs[order]
            contact.pairs.assign(shuffled)
            problem.evaluate(solver._accepted, CONTACT_DT, build_tangent=True)
            solver._assemble(0)
            solver._checks.run()
            matrices.append(read(solver._linear.k_global_scalar_bsr))
            check_against_buffers(test, solver)
        test.assertGreater(int(contact.pool.records.count.numpy()[0]), 5)
        for matrix in matrices[1:]:
            for first, second in zip(matrices[0], matrix, strict=True):
                np.testing.assert_array_equal(first, second)


def test_other_scenes_keep_their_reduction(test, device):
    """Without cloth, with only held cloth, or with cloth and a mimic joint, the scalar matrix is built from triplets
    as before."""
    graph = {"pcg_mode": "production", "use_cuda_graph": wp.get_device(device).is_cuda}
    _, solver = scene(cloth=False, cables=1, rigid=True, tet=True, precision="fp32", device=device, **graph)
    builder, (leader, follower) = sliders()
    builder.add_constraint_mimic(follower, leader)
    first = builder.particle_count
    for position in ((0, 0, 5), (1, 0, 5), (0, 1, 5)):
        builder.add_particle(wp.vec3(*position), wp.vec3(0, 0, 0.1), 1 / 6)
    builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0, tri_drag=0, tri_lift=0)
    cloth = SolverMonolithic.ClothInput(triangle_ids=(0,), bending=(1, 2), thickness=0.01, surface_density=1)
    mimic = SolverMonolithic(
        builder.finalize(device=device), cloth_inputs=[cloth], friction_velocity_scale=0.1, precision="fp32", **graph
    )
    _, held = scene(cables=1, fixed_particles=(1, 2), precision="fp32", device=device, **graph)
    test.assertEqual(len(held._cloth_batch.tangent_blocks()[0]), 0)
    for run, absolute in ((solver, False), (held, False), (mimic, True)):
        reduction = run._linear._fixed_bsr[0]
        test.assertIs(type(reduction), _FixedScalarBsrReduction)
        test.assertEqual(reduction.absolute, absolute)
        state = run.create_state(dt=0.001)
        run.step(state, state, run.create_control(), dt=0.001)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        if wp.get_device(device).is_cuda:
            segments = str(reduction.graphs.summary())
            test.assertIn("fixed_scalar_bsr", segments)
            test.assertNotIn("merged_scalar_bsr", segments)
    dense = dense_matrix(mimic)
    np.testing.assert_allclose(dense[-9:, -9:].diagonal(), dense[-9:, -9:].diagonal().max(), rtol=1e-3)


def test_cloth_preconditioner_ignores_stored_zeros(test, device):
    """The vertex factors read the same blocks from the matrix with and without the stored zeros of a flat sheet."""
    solver, state = sheets(device, "fp64")
    solver.step(state, state, solver.create_control(), dt=DT)
    linear, matrix = solver._linear, solver._linear.k_global_scalar_bsr
    # A flat sheet at rest does not couple its plane with the normal.
    rows, columns, values = read(matrix)
    values = np.where((rows % 3 == 2) == (columns % 3 == 2), values, 0)
    kept = values != 0
    test.assertGreater(np.count_nonzero(~kept), 0.3 * len(values))
    factors = []
    for r, c, v in ((rows, columns, values), (rows[kept], columns[kept], values[kept])):
        view = SimpleNamespace(
            offsets=wp.array(np.r_[0, np.cumsum(np.bincount(r, minlength=matrix.nrow))], dtype=int, device=device),
            columns=wp.array(c, dtype=int, device=device),
            values=wp.array(v, dtype=wp.float64, device=device),
        )
        workspace = SimpleNamespace(
            k_global_scalar_bsr=view,
            scale=linear.scale,
            _lambda=linear._lambda,
            _status=wp.zeros(1, dtype=int, device=device),
        )
        preconditioner = cloth_preconditioner.ClothPreconditioner(linear.layout, device=device, dtype=wp.float64)
        preconditioner.factor(workspace, 1e-12)
        test.assertEqual(int(workspace._status.numpy()[0]), 0)
        factors.append(preconditioner.factors.numpy())
    test.assertGreater(abs(factors[0]).min(axis=0)[0, 0], 0)
    np.testing.assert_array_equal(*factors)


class TestClothAssembly(unittest.TestCase):
    def test_invalid_patterns(self):
        """Overlapping or outlying blocks, and rows that do not hold a block at one spacing, are refused."""

        def build(blocks, size=SIZE, capacity=8):
            blocks = np.array(blocks).reshape(-1, 2).T
            return _MergedScalarBsrReduction(size, capacity, *blocks, "cpu", use_cuda_graph=False)

        for blocks, message in (
            ([], "in-range"),
            ([(0, SIZE - 2)], "in-range"),
            ([(-1, 0)], "in-range"),
            ([(0, 0), (0, 0)], "overlap"),
            ([(0, 0), (0, 2)], "overlap"),
            ([(0, 6), (2, 0)], "slot spacing"),
        ):
            with self.subTest(blocks=blocks), self.assertRaisesRegex(ValueError, message):
                build(blocks)
        with self.assertRaisesRegex(ValueError, "size or capacity"):
            build([(0, 0)], capacity=2**30)
        reduction = build([(0, 0)])
        for bad in (
            triplets([], 7, wp.float32, "cpu"),
            triplets([], 8, wp.float64, "cpu"),
        ):
            with self.assertRaisesRegex(ValueError, "triplets"):
                reduction.build(bad)
        with self.assertRaisesRegex(ValueError, "active count"):
            reduction.build(triplets([], 8, wp.float32, "cpu"), active_count=9)


for function in (
    test_merge_is_the_dense_sum,
    test_long_sums,
    test_failed_builds,
    test_no_other_triplets,
    test_cloth_slots_hold_the_triplet_sums,
    test_nonfinite_slots_fail_the_assembly,
    test_candidate_order_does_not_change_the_matrix,
    test_other_scenes_keep_their_reduction,
    test_cloth_preconditioner_ignores_stored_zeros,
):
    add_function_test(TestClothAssembly, function.__name__, function, devices=get_test_devices())
for build, steps in ((mixed, 2), (landing, 4)):
    add_function_test(
        TestClothAssembly,
        f"test_solver_matrix_is_that_of_the_triplet_route_{build.__name__}",
        check_solver_matrix,
        devices=get_test_devices(),
        build=build,
        steps=steps,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
