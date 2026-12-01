# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that a PCG plan of several worlds solves every world as that world's plan alone does."""

import dataclasses
import unittest
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import warp as wp
from warp import sparse

from newton._src.solvers.monolithic import bsr, preconditioner, tet_rows
from newton._src.solvers.monolithic import pcg_production as impl
from newton._src.solvers.monolithic import pcg_production_kernels as kernels
from newton._src.solvers.monolithic.bsr_reduction import (
    _FixedInternalBsrReduction,
    _FixedScalarBsrReduction,
    _ScalarBsrReduction,
)
from newton._src.solvers.monolithic.linear import MonolithicLinearWorkspace
from newton._src.solvers.monolithic.linear_types import (
    MonolithicLinearCapacities,
    MonolithicLinearGeneration,
    MonolithicLinearLayout,
    MonolithicLinearStatus,
    MonolithicPcgConfig,
    MonolithicPcgWarmStart,
)
from newton._src.solvers.monolithic.pcg_common import group_data, group_policy, row_worlds, world_group_data
from newton.tests.unittest_utils import add_function_test, get_test_devices

PRECISIONS = ((wp.float32, np.float32), (wp.float64, np.float64))
BAND = 3
# Written to the output before a solve: a world that does not publish leaves it.
SENTINEL = 7.0
STATUS = impl.ProductionStatus


def system(seed, rows, *, margin=0.05, scale=1.0, zero_rhs=False):
    """One world's banded symmetric matrix, positive definite by diagonal dominance, and its right-hand side.

    A smaller ``margin`` leaves the matrix closer to singular, so that worlds
    of one batch need different numbers of iterations.
    """
    rng = np.random.default_rng(seed)
    matrix = np.zeros((rows, rows))
    for offset in range(1, min(BAND, rows - 1) + 1):
        band = rng.uniform(-1.0, 1.0, rows - offset)
        matrix += np.diag(band, offset) + np.diag(band, -offset)
    matrix += np.diag(np.abs(matrix).sum(axis=1) * (1.0 + margin) + 1e-3)
    rhs = np.zeros(rows) if zero_rhs else rng.normal(size=rows)
    return scale * matrix, scale * rhs


def layout_of(worlds, rows):
    """Identical worlds of ``rows`` rows: a short articulation, then six-row rigid actors."""
    tree = rows % 6
    actors, rigid, trees = [], [], []
    for world in range(worlds):
        start = world * rows
        if tree:
            actors.append(("articulation", start, tree))
            trees.append((world, start, tree))
        for row in range(start + tree, start + rows, 6):
            actors.append(("rigid", row, 6))
            rigid.append((len(rigid), row))
    return MonolithicLinearLayout(
        tree * worlds,
        0,
        actor_ranges=tuple(actors),
        rigid_ranges=tuple(rigid),
        world_segments=tuple(range(0, worlds * rows + 1, rows)),
        articulation_ranges=tuple(trees),
    )


def plan_of(device, systems, dtype, config, *, factors=None):
    """Plan the block-diagonal system of the given worlds, preconditioned by each actor's own block.

    ``factors`` replaces the matrices the actor factors are taken from, for
    worlds whose own matrix has no Cholesky factor.
    """
    native = np.float32 if dtype == wp.float32 else np.float64
    worlds, rows = len(systems), len(systems[0][1])
    layout = layout_of(worlds, rows)
    tree = rows % 6
    offsets, columns, values, trees, bodies, body_rows = [0], [], [], [], [], []
    for world, (matrix, _) in enumerate(systems):
        base = world * rows
        for row in range(rows):
            first, last = max(0, row - BAND), min(rows, row + BAND + 1)
            columns.extend(range(base + first, base + last))
            values.extend(matrix[row, first:last])
            offsets.append(len(columns))
        source = matrix if factors is None else factors[world]
        if tree:
            trees.append(np.linalg.cholesky(source[:tree, :tree]))
        for start in range(tree, rows, 6):
            bodies.append(np.linalg.cholesky(source[start : start + 6, start : start + 6]))
            body_rows.append(np.arange(base + start, base + start + 6))
    if not tree:
        q_cholesky = np.zeros((0, 0))
    elif worlds == 1:
        q_cholesky = trees[0]
    else:
        q_cholesky = np.concatenate([lower.reshape(-1) for lower in trees]).reshape(-1, 1)
    count = len(bodies)
    plan = impl.MaskedPcgPlan(
        offsets=wp.array(np.asarray(offsets, dtype=np.int32), device=device),
        columns=wp.array(np.asarray(columns, dtype=np.int32), device=device),
        values=wp.array(np.asarray(values, dtype=native), dtype=dtype, device=device),
        scale=wp.ones(worlds * rows, dtype=dtype, device=device),
        q_cholesky=wp.array(q_cholesky.astype(native).reshape(layout.q_matrix_shape), dtype=dtype, device=device),
        x_cholesky=wp.zeros(0, dtype=wp.mat33 if dtype == wp.float32 else wp.mat33d, device=device),
        rhs_hat=wp.array(np.concatenate([rhs for _, rhs in systems]).astype(native), dtype=dtype, device=device),
        y=wp.zeros(worlds * rows, dtype=dtype, device=device),
        layout=layout,
        rigid_cholesky=wp.array(np.asarray(bodies, dtype=native).reshape(count, 6, 6), dtype=dtype, device=device),
        rigid_rows=wp.array(np.asarray(body_rows, dtype=np.int32).reshape(count, 6), device=device),
        config=config,
    )
    plan.delta.fill_(SENTINEL)
    return plan


class Solved(NamedTuple):
    """What one solve leaves, world by world."""

    results: tuple
    y: Any
    delta: Any
    norms: Any
    """Per world: the true-residual, gap, right-hand-side and ``|A| |y|`` norms of its groups."""


def solve(plan, graph, *, tolerances=None, corrupt=None):
    """Solve once and return every world's result, solution, published output and group norms."""
    if tolerances is not None:
        plan.absolute_tolerance.assign(np.asarray(tolerances, dtype=np.float32))
    if corrupt is not None:
        corrupt(plan)
    plan.set_solve_parameters(regularization=0.0, zero_initial_guess=True)
    if graph:
        if plan.graph is None:
            plan.capture()
        plan.replay()
    else:
        plan.enqueue_solve()
    results = plan.collect_results()
    worlds = plan.world_count
    # Worlds of one layout have the same groups, so the four norm blocks split evenly.
    norms = plan.norms.numpy().reshape(4, worlds, -1).transpose(1, 0, 2).copy()
    return Solved(
        results, plan.y.numpy().reshape(worlds, -1).copy(), plan.delta.numpy().reshape(worlds, -1).copy(), norms
    )


def same_result(a, b):
    """Equality of two world results, with a NaN ratio equal to a NaN ratio."""
    for name, left in dataclasses.asdict(a).items():
        right = getattr(b, name)
        if not np.array_equal(np.asarray(left), np.asarray(right), equal_nan=isinstance(left, tuple)):
            return f"{name}: {left} != {right}"
    return None


def assert_world(test, batch, world, alone, label):
    """World ``world`` of a batch solve is, bit for bit, the solve of that world alone."""
    test.assertIsNone(same_result(batch.results[world], alone.results[0]), label)
    test.assertEqual(batch.y[world].tobytes(), alone.y[0].tobytes(), label)
    test.assertEqual(batch.delta[world].tobytes(), alone.delta[0].tobytes(), label)
    # The norms the direction's posterior check reads, including those of groups outside the ratios.
    test.assertEqual(batch.norms[world].tobytes(), alone.norms[0].tobytes(), label)


def modes(device):
    """Direct execution everywhere; the captured graph, with its conditional batches, on CUDA."""
    return (False, True) if device.is_cuda else (False,)


CONFIG = impl.MaskedPcgConfig(maximum_iterations=60, true_residual_interval=5, linear_tolerance=1e-6)
# A loose relative tolerance checked at every slot, so that a tighter limit shows in the iteration count.
LOOSE = dataclasses.replace(CONFIG, linear_tolerance=1e-2, true_residual_interval=1)
# A budget that is not a multiple of the checkpoint interval: the last three slots are the remainder
# batch of a captured graph.
REMAINDER = dataclasses.replace(CONFIG, maximum_iterations=18)


def mixed_systems(rows):
    """Five worlds that stop at different checkpoints: a zero right-hand side, easy and hard matrices."""
    return [
        system(11, rows, margin=0.6),
        system(12, rows, margin=0.004, scale=30.0),
        system(13, rows, zero_rhs=True),
        system(14, rows, margin=0.03, scale=1e-2),
        system(15, rows, margin=0.2),
    ]


def test_worlds_solve_as_alone(test, device):
    """Every world of a batch gets the solution, counts and conclusion of its own plan, wherever it stands."""
    for dtype, native in PRECISIONS:
        # 2052 rows per world do not fit a tile: on CUDA those worlds take the chunk reduction.
        for rows, config in ((14, CONFIG), (303, CONFIG), (303, REMAINDER), (2052, CONFIG)):
            systems = mixed_systems(rows)
            if config is REMAINDER:
                # A world that is not converged at slot 15, the last checkpoint before the remainder.
                systems[1] = system(24, rows, margin=1e-5, scale=50.0)
            for graph in modes(device):
                alone = [solve(plan_of(device, [each], dtype, config), graph) for each in systems]
                label = {"dtype": native.__name__, "rows": rows, "graph": graph, "budget": config.maximum_iterations}
                with test.subTest(**label, check="fixture"):
                    # The worlds stop at different checkpoints, so later slots run with worlds frozen.
                    last = [each.results[0].last_true_slot for each in alone]
                    test.assertGreater(len(set(last)), 1 if rows == 14 else 2, last)
                    test.assertEqual(alone[2].results[0].iterations, 0)
                    if config is REMAINDER:
                        # One world stops in the remainder batch, the others before it.
                        test.assertEqual(max(last), 18, last)
                        test.assertEqual(sorted(last)[-2], 15, last)
                    else:
                        test.assertEqual({each.results[0].status for each in alone}, {STATUS.SUCCESS})
                    for (matrix, rhs), each in zip(systems, alone, strict=True):
                        if each.results[0].status == STATUS.SUCCESS:
                            np.testing.assert_allclose(each.y[0], np.linalg.solve(matrix, rhs), rtol=2e-3, atol=1e-4)
                            test.assertEqual(each.delta[0].tobytes(), each.y[0].tobytes())
                # Batches of two and five worlds, in two orders each: a world's position and its
                # neighbours do not enter its result.
                orders = ((0, 1), (1, 0), (3, 4), (0, 1, 2, 3, 4), (4, 2, 0, 3, 1))
                for order in orders if rows < 2052 else orders[1::3]:
                    batch = solve(plan_of(device, [systems[k] for k in order], dtype, config), graph)
                    for world, k in enumerate(order):
                        with test.subTest(**label, order=order, world=world):
                            assert_world(test, batch, world, alone[k], (order, world))
                if rows == 2052:
                    test.assertEqual(plan_of(device, systems[:2], dtype, config)._products_kernel, None)
                    continue
                # A second solve on the same plan and graph resets every world.
                plan = plan_of(device, systems, dtype, config)
                first = solve(plan, graph)
                plan.delta.fill_(SENTINEL)
                second = solve(plan, graph)
                with test.subTest(**label, check="repeat"):
                    for world in range(len(systems)):
                        assert_world(test, second, world, alone[world], world)
                        test.assertIsNone(same_result(first.results[world], second.results[world]))


def _nan_rigid_factor(world):
    """Make one rigid factor of ``world`` nonfinite: its solve fails after the first checkpoint."""

    def corrupt(plan):
        factors = plan.rigid_cholesky.numpy()
        per_world = factors.shape[0] // plan.world_count
        factors[world * per_world + per_world // 2] = np.nan
        plan.rigid_cholesky.assign(factors)

    return corrupt


def _nan_tree_factor(world):
    """Make the tree factor of ``world`` nonfinite."""

    def corrupt(plan):
        factors = plan.q_cholesky.numpy()
        factors.reshape(plan.world_count, -1)[world] = np.nan
        plan.q_cholesky.assign(factors)

    return corrupt


def test_world_failures_stay_in_their_world(test, device):
    """A world that fails, at any point of its solve, leaves the other worlds as they are alone."""
    rows = 303
    for dtype, native in PRECISIONS:
        # The first and the last are easy enough for the short budget of the budget case.
        clean = [system(21, rows, margin=2.0), system(22, rows, margin=0.05), system(23, rows, margin=4.0)]
        positive, rhs = clean[1]
        poisoned = positive.copy()
        poisoned[150, 151] = np.nan
        # A solution too large for the precision while every product stays finite: with identity
        # factors the first update overflows.
        large, small = (1e17, 1e-24) if native is np.float32 else (1e150, 1e-161)
        overflowing = (small * positive, large * rhs)
        # name: (system, config, status, slot of the failure, matrix of the actor factors, corruption)
        cases = {
            # The matrix is negative definite; the actor factors stay those of its positive part.
            "curvature": ((-positive, rhs), CONFIG, STATUS.NON_POSITIVE_CURVATURE, 1, positive, None),
            # A nonfinite matrix entry: the matrix-vector product of the first checkpoint.
            "matrix": ((poisoned, rhs), CONFIG, STATUS.NONFINITE_ITERATION, 0, positive, None),
            "rigid factor": (clean[1], CONFIG, STATUS.NONFINITE_ITERATION, 0, None, _nan_rigid_factor),
            "tree factor": (clean[1], CONFIG, STATUS.NONFINITE_ITERATION, 0, None, _nan_tree_factor),
            "update": (overflowing, CONFIG, STATUS.NONFINITE_ITERATION, 1, np.eye(rows), None),
            # A budget the hard world cannot meet and the easy worlds can.
            "budget": (
                system(24, rows, margin=1e-5, scale=50.0),
                dataclasses.replace(CONFIG, maximum_iterations=15),
                STATUS.MAX_ITERATIONS,
                -1,
                None,
                None,
            ),
        }
        for name, (bad, config, status, slot, factors, corruption) in cases.items():
            for graph in modes(device):
                label = {"dtype": native.__name__, "case": name, "graph": graph}
                alone_bad = solve(
                    plan_of(device, [bad], dtype, config, factors=None if factors is None else [factors]),
                    graph,
                    corrupt=None if corruption is None else corruption(0),
                )
                alone = [solve(plan_of(device, [each], dtype, config), graph) for each in clean]
                with test.subTest(**label, check="fixture"):
                    test.assertIs(alone_bad.results[0].status, status)
                    test.assertEqual(alone_bad.results[0].failure_slot, slot)
                    test.assertFalse(alone_bad.results[0].output_valid)
                    np.testing.assert_array_equal(alone_bad.delta, SENTINEL)
                    test.assertEqual({each.results[0].status for each in alone}, {STATUS.SUCCESS})
                # The failing world first, in the middle and last.
                for place in range(3):
                    order = [clean[0], clean[2]]
                    order.insert(place, bad)
                    sources = None
                    if factors is not None:
                        sources = [each[0] for each in order]
                        sources[place] = factors
                    batch = solve(
                        plan_of(device, order, dtype, config, factors=sources),
                        graph,
                        corrupt=None if corruption is None else corruption(place),
                    )
                    others = iter((alone[0], alone[2]))
                    for world in range(3):
                        with test.subTest(**label, place=place, world=world):
                            assert_world(test, batch, world, alone_bad if world == place else next(others), world)
                    with test.subTest(**label, place=place, check="output"):
                        test.assertEqual(
                            [result.output_valid for result in batch.results], [w != place for w in range(3)]
                        )
                        np.testing.assert_array_equal(batch.delta[place], SENTINEL)
                        test.assertFalse((np.delete(batch.delta, place, axis=0) == SENTINEL).any())


def test_world_tolerances(test, device):
    """Every world stops by its own absolute tolerance and its own groups' limits."""
    rows = 303
    for dtype, native in PRECISIONS:
        systems = [system(31, rows, margin=0.05), system(32, rows, margin=0.05), system(33, rows, margin=0.05)]
        for graph in modes(device):
            strict = [solve(plan_of(device, [each], dtype, CONFIG), graph) for each in systems]
            loose = solve(plan_of(device, [systems[1]], dtype, CONFIG), graph, tolerances=[1e30])
            label = {"dtype": native.__name__, "graph": graph}
            with test.subTest(**label, check="fixture"):
                test.assertGreater(strict[1].results[0].iterations, 0)
                test.assertEqual(loose.results[0].iterations, 0)
            # A tolerance the first residual meets, for the middle world only.
            batch = solve(plan_of(device, systems, dtype, CONFIG), graph, tolerances=[1e-6, 1e30, 1e-6])
            for world, alone in enumerate((strict[0], loose, strict[2])):
                with test.subTest(**label, world=world, by="absolute tolerance"):
                    assert_world(test, batch, world, alone, world)
            # A tighter limit on one actor group of the last world only: that world iterates longer.
            relaxed = [solve(plan_of(device, [each], dtype, LOOSE), graph) for each in systems]
            plan = plan_of(device, systems, dtype, LOOSE)
            table = plan.layout.world_groups
            first = min(index for index, row in enumerate(table) if row[0] == 2)
            group = max(index for index, row in enumerate(table) if row[0] == 2)
            limits = np.full(len(table), np.inf, dtype=np.float32)
            limits[group] = 1e-4
            plan.residual_norm_limits.assign(limits)
            batch = solve(plan, graph)
            single = plan_of(device, [systems[2]], dtype, LOOSE)
            limits = np.full(len(single.layout.world_groups), np.inf, dtype=np.float32)
            limits[group - first] = 1e-4
            single.residual_norm_limits.assign(limits)
            limited = solve(single, graph)
            with test.subTest(**label, by="group limit"):
                test.assertIs(limited.results[0].status, STATUS.SUCCESS)
                test.assertGreater(limited.results[0].iterations, relaxed[2].results[0].iterations)
                for world, alone in enumerate((relaxed[0], relaxed[1], limited)):
                    assert_world(test, batch, world, alone, world)


def test_world_groups(test, device):
    """Residual groups are ordered world by world, each world as a layout of that world alone."""
    single, batch = layout_of(1, 14), layout_of(3, 14)
    test.assertEqual(single.world_groups, tuple((0, *group) for group in single.groups))
    names = [name for _, name, _, _ in single.world_groups]
    test.assertEqual(names[:2], ["global", "articulation"])
    table = batch.world_groups
    test.assertEqual(len(table), 3 * len(names))
    for world in range(3):
        part = table[world * len(names) : (world + 1) * len(names)]
        test.assertEqual({row[0] for row in part}, {world})
        # Positions, sizes and the names the stopping rule reads are those of the world alone.
        test.assertEqual(
            [(start - 14 * world, count) for _, _, start, count in part], [g[2:] for g in single.world_groups]
        )
        test.assertEqual([name for _, name, _, _ in part][:2], ["global", "articulation"])
    membership, aliases = group_data(batch)
    alone_membership, alone_aliases = group_data(single)
    # Each world's aliases and row membership are those of the world alone, moved to its groups.
    shift = len(names) * np.arange(3)[:, None]
    np.testing.assert_array_equal(aliases.reshape(3, 3), np.where(alone_aliases >= 0, alone_aliases + shift, -1))
    np.testing.assert_array_equal(membership.reshape(3, 14), alone_membership + shift)
    np.testing.assert_array_equal(alone_aliases, [0, 1, -1])
    worlds, starts = world_group_data(batch)
    np.testing.assert_array_equal(worlds, np.repeat(np.arange(3), len(names)))
    np.testing.assert_array_equal(starts, len(names) * np.arange(4))
    np.testing.assert_array_equal(row_worlds(batch), np.repeat(np.arange(3), 14))
    floors, limits = group_policy(batch, impl.MaskedPcgConfig(), require_limits=False)
    test.assertEqual((len(floors), len(limits)), (len(table), len(table)))
    # A plan of several worlds has one result per world.
    plan = plan_of(device, [system(41, 14), system(42, 14)], wp.float64, CONFIG)
    test.assertEqual((plan.world_count, plan.state.shape, plan.error.shape), (2, (2,), (2,)))
    test.assertEqual((plan.products.shape, plan.scalars.shape, plan.absolute_tolerance.shape), ((2,), (6,), (2,)))
    test.assertEqual(len(solve(plan, False).results), 2)
    plan.set_solve_parameters(regularization=0.0)
    plan.enqueue_solve()
    with test.assertRaisesRegex(ValueError, "A plan of 2 worlds has one result per world"):
        plan.collect_result()
    test.assertEqual(len(plan.collect_results()), 2)


def test_batch_summary(test, device):
    """The one result a batch reports to single-result callers is decided by any world that did not succeed."""
    plan = plan_of(device, [system(51, 14), system(52, 14, zero_rhs=True)], wp.float64, CONFIG)
    first, second = solve(plan, False).results
    summary = impl._batch_result((first, second))
    test.assertIs(summary.status, STATUS.SUCCESS)
    test.assertTrue(summary.output_valid)
    test.assertEqual(summary.iterations, max(first.iterations, second.iterations))
    test.assertGreater(first.iterations, second.iterations)
    failed = dataclasses.replace(second, status=STATUS.NONFINITE_ITERATION, output_valid=False, failure_slot=3)
    for results in ((first, failed), (failed, first)):
        summary = impl._batch_result(results)
        test.assertIs(summary.status, STATUS.NONFINITE_ITERATION)
        test.assertFalse(summary.output_valid)
        test.assertEqual((summary.failure_slot, summary.convergence_slot), (3, -1))
    stale = dataclasses.replace(second, ratios=(float("nan"),) * 3, residual_matches_y=False)
    summary = impl._batch_result((first, stale))
    test.assertTrue(np.isnan(summary.ratios).all())
    test.assertFalse(summary.residual_matches_y)


GENERATION = MonolithicLinearGeneration(1, 0, 1, 1)
WORKSPACE_ROWS = 14  # A tree of two rows and two rigid actors per world.
WORKSPACE_CONFIG = MonolithicPcgConfig(60, 5, 1e-6, 1e-12, 1e-12, 1e-12, linear_absolute_tolerance=0.0)
SUCCESS = MonolithicLinearStatus.SUCCESS


def _fill_assembly(workspace, native, dense, internal, failed):
    """Write the parts of an assembly that are not scalar triplets: dense tree blocks, particle blocks and a
    status some producer left for one world."""
    if dense is not None:
        workspace.aq_actor_dense.assign(np.asarray(dense, dtype=native).reshape(workspace.aq_actor_dense.shape))
    if internal is not None:
        rows, columns, blocks = internal
        triplets = workspace._internal
        if triplets.rows.shape[0] != len(rows):
            raise AssertionError("The particle block storage does not hold exactly the given blocks")
        triplets.rows.assign(np.asarray(rows, dtype=np.int32))
        triplets.columns.assign(np.asarray(columns, dtype=np.int32))
        triplets.values.assign(np.asarray(blocks, dtype=native))
        triplets.count.fill_(len(rows))
    for world, code, *buffer in failed or ():
        # In the scalar triplets, or in the particle blocks when named.
        triplets = workspace._internal if buffer == ["internal"] else workspace._global
        status = triplets.status.numpy()
        status[world] = int(code)
        triplets.status.assign(status)


def workspace_of(
    device,
    systems,
    dtype,
    *,
    layout=None,
    particles=0,
    extra=(),
    require=True,
    dense=None,
    internal=None,
    failed=None,
):
    """Assemble the block-diagonal system of the given worlds in a linear workspace.

    ``extra`` appends ``(row, column, value)`` entries; ``dense`` gives the
    dense tree blocks, ``internal`` the particle blocks as ``(rows, columns,
    blocks)`` and ``failed`` the ``(world, status)`` pairs some producer left
    before the assembly is finalized (``(world, status, "internal")`` for the
    particle blocks). The result of the assembly is kept in
    ``assembly_result``, its status in ``assembly_status``; the status must be
    a success unless ``require`` is cleared.
    """
    native = np.float32 if dtype == wp.float32 else np.float64
    starts = np.cumsum([0] + [len(rhs) for _, rhs in systems])
    entries = [
        (start + i, start + j, matrix[i, j])
        for start, (matrix, _) in zip(starts, systems, strict=False)
        for i in range(len(matrix))
        for j in range(len(matrix))
        if matrix[i, j] != 0.0
    ]
    entries.extend(extra)
    workspace = MonolithicLinearWorkspace(
        layout_of(len(systems), len(systems[0][1])) if layout is None else layout,
        MonolithicLinearCapacities(len(entries) + 8, 1 if internal is None else len(internal[0]), 0, 80, 82),
        wp.array(np.arange(particles, dtype=np.int32), dtype=int, device=device),
        device=device,
        dtype=dtype,
        pcg_mode="production",
        use_cuda_graph=device.is_cuda,
    )
    workspace.begin_assembly(GENERATION)
    triplets = workspace._global
    capacity = triplets.rows.shape[0]
    packed = [np.zeros(capacity, dtype=kind) for kind in (np.int32, np.int32, native)]
    for target, values in zip(packed, zip(*entries, strict=True), strict=True):
        target[: len(entries)] = values
    for array, values in zip((triplets.rows, triplets.columns, triplets.values), packed, strict=True):
        array.assign(values)
    triplets.count.fill_(len(entries))
    _fill_assembly(workspace, native, dense, internal, failed)
    workspace.assembly_result = workspace.finalize_assembly(generation=GENERATION)
    workspace.assembly_status = workspace.assembly_result.status
    if require and workspace.assembly_status != SUCCESS:
        raise AssertionError(f"The fixture did not assemble: {workspace.assembly_status}")
    return workspace


def prepare(workspace):
    """Scale and factor; return the two summary statuses and every world's status after each."""
    n = workspace.layout.scalar_dof_count
    dynamic = wp.ones(n, dtype=workspace.dtype, device=workspace.device)
    scaling = workspace.build_scaling(dynamic, epsilon_d=1e-8, generation=GENERATION)
    scaled = workspace.world_statuses
    if scaling != SUCCESS:
        return (scaling, None), (scaled, None)
    factor = workspace.factor_actor_preconditioner(generation=GENERATION, pivot_tolerance=0.0)
    return (scaling, factor), (scaled, workspace.world_statuses)


def world_arrays(workspace):
    """Per world of a layout of identical worlds: the row scaling, the rigid factors and the tree factor."""
    worlds = workspace.layout.world_count
    return tuple(
        array.numpy().reshape(worlds, -1)
        for array in (workspace.scale, workspace._rigid_cholesky, workspace._q_cholesky)
    )


def solve_workspace(workspace, systems, native):
    """Solve the assembled worlds; return the result, the solution and the published output of all rows."""
    n = workspace.layout.scalar_dof_count
    rhs = np.concatenate([rhs for _, rhs in systems]).astype(native) * workspace.scale.numpy()
    # The solve starts from zero, whatever the solution array holds; a world that does not solve keeps it.
    y = wp.full(n, SENTINEL, dtype=workspace.dtype, device=workspace.device)
    delta = wp.full(n, SENTINEL, dtype=workspace.dtype, device=workspace.device)
    result = workspace.solve_pcg(
        wp.array(rhs.astype(native), dtype=workspace.dtype, device=workspace.device),
        y,
        generation=GENERATION,
        warm_start=MonolithicPcgWarmStart.ZERO,
        config=WORKSPACE_CONFIG,
        delta=delta,
    )
    return result, y.numpy().copy(), delta.numpy().copy()


def test_workspace_worlds(test, device):
    """A workspace of several worlds scales, factors and solves every world as its own workspace does."""
    rows = WORKSPACE_ROWS
    for dtype, native in PRECISIONS:
        systems = [
            system(61, rows, margin=0.3),
            system(62, rows, margin=0.02, scale=40.0),
            system(63, rows, zero_rhs=True),
            system(64, rows, margin=0.1, scale=1e-2),
        ]
        alone = []
        for each in systems:
            workspace = workspace_of(device, [each], dtype)
            test.assertEqual(prepare(workspace)[0], (SUCCESS,) * 2)
            arrays = world_arrays(workspace)
            test.assertTrue(all(array.size for array in arrays))
            alone.append((workspace, arrays, *solve_workspace(workspace, [each], native)))
        for order in ((0, 1), (1, 0), (0, 1, 2, 3), (3, 1, 2, 0)):
            batch = workspace_of(device, [systems[k] for k in order], dtype)
            statuses, worlds = prepare(batch)
            label = {"dtype": native.__name__, "order": order}
            with test.subTest(**label, check="statuses"):
                test.assertEqual(statuses, (SUCCESS,) * 2)
                test.assertEqual(worlds, ((SUCCESS,) * len(order),) * 2)
            arrays = world_arrays(batch)
            result, y, delta = solve_workspace(batch, [systems[k] for k in order], native)
            test.assertEqual(len(result.world_results), len(order))
            for world, k in enumerate(order):
                single_workspace, single_arrays, single, single_y, single_delta = alone[k]
                part = slice(world * rows, (world + 1) * rows)
                with test.subTest(**label, world=world):
                    for found, expected in zip(arrays, single_arrays, strict=True):
                        test.assertEqual(found[world].tobytes(), expected[0].tobytes())
                    test.assertIsNone(
                        same_result(result.world_results[world], single_workspace._last_masked_pcg_result)
                    )
                    test.assertEqual(y[part].tobytes(), single_y.tobytes())
                    test.assertEqual(delta[part].tobytes(), single_delta.tobytes())
                    test.assertEqual(single.world_results, ())
            with test.subTest(**label, check="summary"):
                # The single result of the batch: every world succeeded; counts are the largest.
                test.assertIs(result.status, SUCCESS)
                test.assertTrue(result.output_valid)
                test.assertEqual(result.iterations, max(alone[k][2].iterations for k in order))
                if 2 in order:
                    # The world with a zero right-hand side stops at once; the others iterate.
                    test.assertGreater(len({alone[k][2].iterations for k in order}), 1)


def _without_factor(matrix, i, j):
    """Couple rows ``i`` and ``j`` so strongly that their block has no Cholesky factor; the diagonal stays positive."""
    matrix = matrix.copy()
    matrix[i, j] = matrix[j, i] = 10.0 * np.sqrt(matrix[i, i] * matrix[j, j])
    return matrix


def test_workspace_world_statuses(test, device):
    """A world whose rows cannot be scaled or whose block cannot be factored fails alone, with its own code."""
    rows = WORKSPACE_ROWS
    for dtype, native in PRECISIONS:
        clean = [system(71, rows, margin=0.3), system(72, rows, margin=0.1), system(73, rows, margin=0.2)]
        negative = clean[1][0].copy()
        negative[4, 4] = -1.0
        pivot = MonolithicLinearStatus.NON_POSITIVE_PIVOT
        # name: (matrix, stage that fails: 0 scaling or 1 factorization, status)
        cases = {
            "diagonal": (negative, 0, MonolithicLinearStatus.INVALID_DIAGONAL),
            "tree pivot": (_without_factor(clean[1][0], 0, 1), 1, pivot),
            "rigid pivot": (_without_factor(clean[1][0], 8, 9), 1, pivot),
        }
        references = []
        for each in clean:
            workspace = workspace_of(device, [each], dtype)
            prepare(workspace)
            references.append(world_arrays(workspace))
        for name, (matrix, stage, code) in cases.items():
            bad = (matrix, clean[1][1])
            single = workspace_of(device, [bad], dtype)
            statuses, worlds = prepare(single)
            label = {"dtype": native.__name__, "case": name}
            with test.subTest(**label, check="alone"):
                test.assertIs(statuses[stage], code)
                test.assertEqual(worlds[stage], (code,))
            for place in range(3):
                order = [clean[0], clean[2]]
                order.insert(place, bad)
                batch = workspace_of(device, order, dtype)
                statuses, worlds = prepare(batch)
                expected = [SUCCESS] * 3
                expected[place] = code
                with test.subTest(**label, place=place):
                    # The summary is the failing world's code wherever it stands; the others succeed.
                    test.assertIs(statuses[stage], code)
                    test.assertEqual(worlds[stage], tuple(expected))
                    if stage:
                        test.assertEqual(worlds[0], (SUCCESS,) * 3)
                    arrays = world_arrays(batch)
                    others = iter((references[0], references[2]))
                    for world in range(3):
                        if world == place:
                            continue
                        # The other worlds' scaling, and their factors if factorization ran, are as alone.
                        for found, reference in list(zip(arrays, next(others), strict=True))[: 3 if stage else 1]:
                            test.assertEqual(found[world].tobytes(), reference[0].tobytes(), world)


def test_workspace_participation(test, device):
    """A solve leaves out the worlds it is not asked for and those whose scaling or factors failed.

    The other worlds solve as they do alone, bit for bit; a world left out
    keeps its output and reports why it did not take part.
    """
    rows, count = WORKSPACE_ROWS, 3
    pivot = MonolithicLinearStatus.NON_POSITIVE_PIVOT
    diagonal = MonolithicLinearStatus.INVALID_DIAGONAL
    for dtype, native in PRECISIONS:
        clean = [
            system(91, rows, margin=0.3),
            system(95, rows, margin=0.0005, scale=3.0),
            system(93, rows, margin=0.1, scale=1e-2),
        ]
        alone = []
        for each in clean:
            workspace = workspace_of(device, [each], dtype)
            test.assertEqual(prepare(workspace)[0], (SUCCESS,) * 2)
            alone.append((workspace, *solve_workspace(workspace, [each], native)))
        # The worlds stop at different checkpoints, so one that stops does not hide another.
        test.assertGreater(len({entry[1].iterations for entry in alone}), 1)

        def prepared(systems, dtype=dtype):
            """Scale and factor whatever the outcome; return the workspace and the two statuses."""
            workspace = workspace_of(device, systems, dtype)
            dynamic = wp.ones(workspace.layout.scalar_dof_count, dtype=dtype, device=device)
            scaling = workspace.build_scaling(dynamic, epsilon_d=1e-8, generation=GENERATION)
            factor = workspace.factor_actor_preconditioner(generation=GENERATION, pivot_tolerance=0.0)
            return workspace, scaling, factor

        def check(label, systems, result, y, delta, left_out, alone=alone, native=native):
            """Worlds of ``left_out`` (world: status) did not take part; the others are as alone."""
            for world in range(count):
                part = slice(world * rows, (world + 1) * rows)
                found = result.world_results[world]
                with test.subTest(**label, world=world):
                    if world in left_out:
                        test.assertEqual(int(found.status), int(left_out[world]))
                        test.assertEqual(
                            (found.entered, found.enabled, found.output_valid, found.iterations, found.iteration_slots),
                            (False, False, False, 0, 0),
                        )
                        untouched = np.full(rows, SENTINEL, dtype=native).tobytes()
                        test.assertEqual((y[part].tobytes(), delta[part].tobytes()), (untouched, untouched))
                    else:
                        single_workspace, _, single_y, single_delta = alone[world]
                        test.assertIsNone(same_result(found, single_workspace._last_masked_pcg_result))
                        test.assertTrue(found.entered)
                        test.assertEqual(y[part].tobytes(), single_y.tobytes())
                        test.assertEqual(delta[part].tobytes(), single_delta.tobytes())
            solved = [alone[world][1] for world in range(count) if world not in left_out]
            failed = [status for status in left_out.values() if status != STATUS.IDLE]
            with test.subTest(**label, check="summary"):
                test.assertIs(result.status, failed[0] if failed else SUCCESS)
                test.assertEqual(result.output_valid, bool(solved) and not failed)
                test.assertEqual(result.iterations, max((each.iterations for each in solved), default=0))
                test.assertEqual(result.entered, bool(solved))

        for place in range(count):
            label = {"dtype": native.__name__, "place": place}
            # The scaling of one world fails: the factorization and the solve go on for the others.
            negative = clean[place][0].copy()
            negative[4, 4] = -1.0
            systems = list(clean)
            systems[place] = (negative, clean[place][1])
            workspace, scaling, factor = prepared(systems)
            expected = tuple(diagonal if world == place else SUCCESS for world in range(count))
            with test.subTest(**label, case="scaling"):
                # The failed world keeps the scaling's status through the factorization.
                test.assertEqual((scaling, factor), (diagonal, diagonal))
                test.assertEqual(workspace.world_statuses, expected)
            check(
                {**label, "case": "scaling"}, systems, *solve_workspace(workspace, systems, native), {place: diagonal}
            )
            # The block of one world has no factor.
            systems = list(clean)
            systems[place] = (_without_factor(clean[place][0], 8, 9), clean[place][1])
            workspace, scaling, factor = prepared(systems)
            with test.subTest(**label, case="factor"):
                test.assertEqual((scaling, factor), (SUCCESS, pivot))
                test.assertEqual(workspace.factor_last_status, pivot)
                test.assertEqual(workspace.factor_failure_count, 1)
            check({**label, "case": "factor"}, systems, *solve_workspace(workspace, systems, native), {place: pivot})
            # The same world is also left out of the solve: that is what it reports, and nothing failed.
            workspace.participation.assign(np.array([world != place for world in range(count)], dtype=np.int32))
            outcome = solve_workspace(workspace, systems, native)
            check({**label, "case": "factor, left out"}, systems, *outcome, {place: STATUS.IDLE})

        # One plan, solved again and again with other worlds taking part: the captured solve reads the mask.
        workspace, scaling, factor = prepared(clean)
        test.assertEqual((scaling, factor), (SUCCESS, SUCCESS))
        n = workspace.layout.scalar_dof_count
        rhs = np.concatenate([rhs for _, rhs in clean]).astype(native) * workspace.scale.numpy()
        rhs = wp.array(rhs.astype(native), dtype=dtype, device=device)
        y = wp.zeros(n, dtype=dtype, device=device)
        delta = wp.zeros(n, dtype=dtype, device=device)
        plans = set()
        for mask in ((1, 1, 1), (0, 1, 1), (1, 0, 0), (0, 0, 0), (1, 1, 0), (1, 1, 1)):
            workspace.participation.assign(np.array(mask, dtype=np.int32))
            y.fill_(SENTINEL)
            delta.fill_(SENTINEL)
            result = workspace.solve_pcg(
                rhs,
                y,
                generation=GENERATION,
                warm_start=MonolithicPcgWarmStart.ZERO,
                config=WORKSPACE_CONFIG,
                delta=delta,
            )
            plans.add(id(workspace._masked_pcg_plan))
            idle = {world: STATUS.IDLE for world in range(count) if not mask[world]}
            check({"dtype": native.__name__, "mask": mask}, clean, result, y.numpy(), delta.numpy(), idle)
        test.assertEqual(len(plans), 1)
        if device.is_cuda:
            test.assertFalse(workspace._masked_pcg_plan is None or workspace._masked_pcg_plan.graph is None)

        # A warm start keeps the solution of the worlds that solved last time. World 1 sat out: it starts
        # from zero and solves as it does alone; the others start at their solution and stop at once.
        workspace.participation.assign(np.array((1, 0, 1), dtype=np.int32))
        cold = workspace.solve_pcg(
            rhs, y, generation=GENERATION, warm_start=MonolithicPcgWarmStart.ZERO, config=WORKSPACE_CONFIG, delta=delta
        )
        workspace.participation.fill_(1)
        y.assign(np.where(np.arange(n) // rows == 1, SENTINEL, y.numpy()).astype(native))
        warm = workspace.solve_pcg(
            rhs,
            y,
            generation=GENERATION,
            warm_start=MonolithicPcgWarmStart.SAME_GENERATION,
            config=WORKSPACE_CONFIG,
            delta=delta,
        )
        with test.subTest(dtype=native.__name__, case="warm start by world"):
            test.assertEqual([r.entered for r in cold.world_results], [True, False, True])
            test.assertIs(warm.status, SUCCESS)
            test.assertEqual(y.numpy()[rows : 2 * rows].tobytes(), alone[1][2].tobytes())
            test.assertEqual(warm.world_results[1].iterations, alone[1][1].iterations)
            for world in (0, 2):
                test.assertLess(warm.world_results[world].iterations, alone[world][1].iterations)
        # After a solve in which no world took part there is nothing to start from.
        workspace.participation.zero_()
        workspace.solve_pcg(
            rhs, y, generation=GENERATION, warm_start=MonolithicPcgWarmStart.ZERO, config=WORKSPACE_CONFIG, delta=delta
        )
        workspace.participation.fill_(1)
        stale = workspace.solve_pcg(
            rhs,
            y,
            generation=GENERATION,
            warm_start=MonolithicPcgWarmStart.SAME_GENERATION,
            config=WORKSPACE_CONFIG,
            delta=delta,
        )
        with test.subTest(dtype=native.__name__, case="no world to warm start"):
            test.assertIs(stale.status, MonolithicLinearStatus.STALE_GENERATION)

        # Scaling and factorization that leave their outcome on the device: no read until the solve, whose
        # packet reports both. A world failed by the scaling, another by the factorization, a third solves.
        negative = clean[0][0].copy()
        negative[4, 4] = -1.0
        systems = [(negative, clean[0][1]), (_without_factor(clean[1][0], 8, 9), clean[1][1]), clean[2]]
        workspace = workspace_of(device, systems, dtype)
        dynamic = wp.ones(workspace.layout.scalar_dof_count, dtype=dtype, device=device)
        reads = []
        original = wp.array.numpy

        def counted(array, *args, reads=reads, original=original, **kwargs):
            reads.append(array)
            return original(array, *args, **kwargs)

        wp.array.numpy = counted
        try:
            scaling = workspace.build_scaling(dynamic, epsilon_d=1e-8, generation=GENERATION, read=False)
            factor = workspace.factor_actor_preconditioner(generation=GENERATION, pivot_tolerance=0.0, read=False)
            before = len(reads)
        finally:
            wp.array.numpy = original
        with test.subTest(dtype=native.__name__, case="statuses left on the device"):
            test.assertEqual((scaling, factor, before), (SUCCESS, SUCCESS, 0))
            test.assertEqual(workspace.factor_failure_count, 0)
        outcome = solve_workspace(workspace, systems, native)
        check({"dtype": native.__name__, "case": "no read"}, systems, *outcome, {0: diagonal, 1: pivot})
        with test.subTest(dtype=native.__name__, case="statuses with the solve"):
            test.assertEqual(workspace.world_statuses, (diagonal, pivot, SUCCESS))
            test.assertEqual([r.scaling_status for r in outcome[0].world_results], [int(diagonal), 0, 0])
            test.assertEqual(outcome[0].world_results[1].factor_status, int(pivot))
            test.assertEqual((workspace.factor_last_status, workspace.factor_failure_count), (diagonal, 1))
        # A factorization that reads after a scaling that did not: it reads the scaling's outcome too.
        workspace = workspace_of(device, systems, dtype)
        workspace.build_scaling(dynamic, epsilon_d=1e-8, generation=GENERATION, read=False)
        factor = workspace.factor_actor_preconditioner(generation=GENERATION, pivot_tolerance=0.0)
        with test.subTest(dtype=native.__name__, case="read at the factorization"):
            test.assertIs(factor, diagonal)
            test.assertEqual(workspace.world_statuses, (diagonal, pivot, SUCCESS))

        # One world: left out, the solve has no output and no failure; a failed factorization still stops
        # the solve at its entry, as it did.
        single = workspace_of(device, [clean[0]], dtype)
        test.assertEqual(prepare(single)[0], (SUCCESS,) * 2)
        single.participation.zero_()
        result, _, delta = solve_workspace(single, [clean[0]], native)
        with test.subTest(dtype=native.__name__, case="one world left out"):
            test.assertEqual((result.status, result.output_valid, result.entered), (SUCCESS, False, False))
            test.assertEqual(result.iterations, 0)
            test.assertEqual(delta.tobytes(), np.full(rows, SENTINEL, dtype=native).tobytes())
        single, scaling, factor = prepared([(_without_factor(clean[0][0], 8, 9), clean[0][1])])
        result, _, _ = solve_workspace(single, [clean[0]], native)
        with test.subTest(dtype=native.__name__, case="one world without factors"):
            test.assertEqual((scaling, factor), (SUCCESS, pivot))
            test.assertIs(result.status, MonolithicLinearStatus.PRECONDITIONER_NOT_FACTORED)
        # Every world failed: there is nothing to solve with.
        systems = [(_without_factor(matrix, 8, 9), rhs) for matrix, rhs in clean]
        workspace, scaling, factor = prepared(systems)
        result, _, _ = solve_workspace(workspace, systems, native)
        with test.subTest(dtype=native.__name__, case="no world with factors"):
            test.assertEqual(workspace.world_statuses, (pivot,) * count)
            test.assertIs(result.status, MonolithicLinearStatus.PRECONDITIONER_NOT_FACTORED)


def _mixed_layout(tet_first):
    """Two worlds of six rows: one rigid actor in one, two particles of a tet in the other."""
    tet, rigid = (0, 6) if tet_first else (6, 0)
    actors = (("tet", tet, 6), ("rigid", rigid, 6))
    return MonolithicLinearLayout(
        0,
        2,
        tet_scalar_offset=tet,
        actor_ranges=tuple(sorted(actors, key=lambda actor: actor[1])),
        rigid_ranges=((0, rigid),),
        world_segments=(0, 6, 12),
    )


def test_workspace_particle_world(test, device):
    """The world that holds the particles factors, fails and solves as its own workspace does."""
    for dtype, native in PRECISIONS:
        rigid, tet = system(81, 6, margin=0.2), system(82, 6, margin=0.1)
        bad = (_without_factor(tet[0], 0, 1), tet[1])
        alone = {}
        for name, each, layout, particles in (
            ("rigid", rigid, layout_of(1, 6), 0),
            ("tet", tet, MonolithicLinearLayout(0, 2), 2),
        ):
            workspace = workspace_of(device, [each], dtype, layout=layout, particles=particles)
            test.assertEqual(prepare(workspace)[0], (SUCCESS,) * 2)
            alone[name] = (workspace, workspace.scale.numpy().copy(), *solve_workspace(workspace, [each], native))
        test.assertEqual([name for _, name, _, _ in alone["tet"][0].layout.world_groups], ["global", "tet"])
        for tet_first in (False, True):
            order = ("tet", "rigid") if tet_first else ("rigid", "tet")
            label = {"dtype": native.__name__, "order": order}
            systems = [tet, rigid] if tet_first else [rigid, tet]
            batch = workspace_of(device, systems, dtype, layout=_mixed_layout(tet_first), particles=2)
            statuses, worlds = prepare(batch)
            with test.subTest(**label, check="statuses"):
                test.assertEqual(statuses, (SUCCESS,) * 2)
                test.assertEqual(worlds, ((SUCCESS,) * 2,) * 2)
            scale = batch.scale.numpy()
            result, y, delta = solve_workspace(batch, systems, native)
            for world, name in enumerate(order):
                workspace, single_scale, single, single_y, single_delta = alone[name]
                part = slice(6 * world, 6 * world + 6)
                with test.subTest(**label, world=name):
                    test.assertEqual(scale[part].tobytes(), single_scale.tobytes())
                    test.assertIsNone(same_result(result.world_results[world], workspace._last_masked_pcg_result))
                    test.assertGreater(single.iterations, 0)
                    test.assertEqual(y[part].tobytes(), single_y.tobytes())
                    test.assertEqual(delta[part].tobytes(), single_delta.tobytes())
            # A particle block without a factor fails the world of the particles, wherever it stands.
            failing = workspace_of(
                device, [bad, rigid] if tet_first else [rigid, bad], dtype, layout=_mixed_layout(tet_first), particles=2
            )
            statuses, worlds = prepare(failing)
            expected = [SUCCESS, SUCCESS]
            expected[order.index("tet")] = MonolithicLinearStatus.NON_POSITIVE_PIVOT
            with test.subTest(**label, check="particle pivot"):
                test.assertIs(statuses[1], MonolithicLinearStatus.NON_POSITIVE_PIVOT)
                test.assertEqual(worlds[1], tuple(expected))


def _tet_worlds_layout(worlds, tet_first, particles=3):
    """Worlds of a rigid actor and ``particles`` tet particles, in either order.

    Three particles give nine tet rows beside six others, so that the tet
    rows of a world and the rows between two worlds' tet rows differ in number.
    """
    block = 3 * particles
    rows = block + 6
    tet, rigid = (0, block) if tet_first else (6, 0)
    actors = []
    for world in range(worlds):
        pair = (("tet", rows * world + tet, block), ("rigid", rows * world + rigid, 6))
        actors.extend(sorted(pair, key=lambda actor: actor[1]))
    return MonolithicLinearLayout(
        0,
        particles * worlds,
        tet_scalar_offset=tet,
        actor_ranges=tuple(actors),
        rigid_ranges=tuple((world, rows * world + rigid) for world in range(worlds)),
        world_segments=tuple(range(0, rows * worlds + 1, rows)),
    )


def test_workspace_tets_in_every_world(test, device):
    """Worlds that each hold tet rows factor, fail, precondition and solve as their own workspaces do."""
    worlds, particles, rows = 3, 3, 15
    for dtype, native in PRECISIONS:
        systems = [system(91 + world, rows, margin=0.1 + 0.2 * world) for world in range(worlds)]
        for tet_first in (False, True):
            first = 0 if tet_first else 6
            single = _tet_worlds_layout(1, tet_first)
            test.assertEqual(single.tet_row_step(), (particles, 0))
            test.assertEqual(single.particle_rows().tolist(), [first + 3 * k for k in range(particles)])
            layout = _tet_worlds_layout(worlds, tet_first)
            test.assertEqual(layout.tet_row_step(), (particles, 6))
            test.assertEqual(
                layout.particle_rows().tolist(),
                [rows * world + first + 3 * k for world in range(worlds) for k in range(particles)],
            )
            alone = []
            for each in systems:
                workspace = workspace_of(device, [each], dtype, layout=single, particles=particles)
                test.assertEqual(prepare(workspace)[0], (SUCCESS,) * 2)
                alone.append((workspace, workspace.scale.numpy().copy(), *solve_workspace(workspace, [each], native)))
            batch = workspace_of(device, systems, dtype, layout=layout, particles=particles * worlds)
            label = {"dtype": native.__name__, "tet_first": tet_first}
            statuses, by_world = prepare(batch)
            with test.subTest(**label, check="statuses"):
                test.assertEqual(statuses, (SUCCESS,) * 2)
                test.assertEqual(by_world, ((SUCCESS,) * worlds,) * 2)
                test.assertEqual(
                    batch._particle_world.numpy().tolist(), np.repeat(np.arange(worlds), particles).tolist()
                )
            scale = batch.scale.numpy()
            factors = batch._x_cholesky.numpy()
            # The actor preconditioner applied to one vector: each world's rows are those of its own workspace.
            rng = np.random.default_rng(17)
            vector = rng.normal(size=rows * worlds).astype(native)
            applied = _preconditioned(batch, vector)
            result, y, delta = solve_workspace(batch, systems, native)
            for world, (workspace, single_scale, single_result, single_y, single_delta) in enumerate(alone):
                part = slice(rows * world, rows * world + rows)
                with test.subTest(**label, world=world):
                    test.assertEqual(scale[part].tobytes(), single_scale.tobytes())
                    test.assertEqual(
                        factors[particles * world : particles * (world + 1)].tobytes(),
                        workspace._x_cholesky.numpy().tobytes(),
                    )
                    test.assertEqual(applied[part].tobytes(), _preconditioned(workspace, vector[part]).tobytes())
                    test.assertIsNone(same_result(result.world_results[world], workspace._last_masked_pcg_result))
                    test.assertGreater(single_result.iterations, 0)
                    test.assertEqual(y[part].tobytes(), single_y.tobytes())
                    test.assertEqual(delta[part].tobytes(), single_delta.tobytes())
            # A particle block without a factor fails the world that holds it, whichever world that is.
            for place in range(worlds):
                bad = list(systems)
                bad[place] = (_without_factor(systems[place][0], first, first + 1), systems[place][1])
                failing = workspace_of(device, bad, dtype, layout=layout, particles=particles * worlds)
                statuses, by_world = prepare(failing)
                expected = [SUCCESS] * worlds
                expected[place] = MonolithicLinearStatus.NON_POSITIVE_PIVOT
                with test.subTest(**label, check="particle pivot", place=place):
                    test.assertIs(statuses[1], MonolithicLinearStatus.NON_POSITIVE_PIVOT)
                    test.assertEqual(by_world[1], tuple(expected))
    # Tet rows of several worlds that are not equal blocks at equal distances are refused.
    uneven = MonolithicLinearLayout(
        0,
        3,
        actor_ranges=(("tet", 0, 6), ("rigid", 6, 6), ("tet", 12, 3)),
        rigid_ranges=((0, 6),),
        world_segments=(0, 12, 15),
    )
    with test.assertRaisesRegex(ValueError, "Tet rows in separate blocks must be equal blocks at equal distances"):
        uneven.tet_row_step()
    # Equal blocks at unequal distances: the third world holds its tet rows after its rigid actor.
    ranges = (("tet", 0, 6), ("rigid", 6, 6), ("tet", 12, 6), ("rigid", 18, 6), ("rigid", 24, 6), ("tet", 30, 6))
    shifted = MonolithicLinearLayout(
        0, 6, actor_ranges=ranges, rigid_ranges=((0, 6), (1, 18), (2, 24)), world_segments=(0, 12, 24, 36)
    )
    with test.assertRaisesRegex(ValueError, r"found \(start, rows\) \[\(0, 6\), \(12, 6\), \(30, 6\)\]"):
        shifted.tet_row_step()
    with test.assertRaisesRegex(ValueError, "Tet rows in separate blocks must be equal blocks"):
        shifted.indices("tet")
    # One world whose tet rows are two equal blocks: the row list and the particle rows are one table.
    split = MonolithicLinearLayout(
        0, 4, actor_ranges=(("tet", 0, 6), ("rigid", 6, 6), ("tet", 12, 6)), rigid_ranges=((0, 6),)
    )
    test.assertEqual(split.particle_rows().tolist(), [0, 3, 12, 15])
    test.assertEqual(split.indices("tet").tolist(), [*range(6), *range(12, 18)])
    # Unequal blocks in one world have no such table and are refused, by the row list as by the row step.
    ragged = MonolithicLinearLayout(
        0, 3, actor_ranges=(("tet", 0, 6), ("rigid", 6, 6), ("tet", 12, 3)), rigid_ranges=((0, 6),)
    )
    with test.assertRaisesRegex(ValueError, r"separate blocks .* found \(start, rows\) \[\(0, 6\), \(12, 3\)\]"):
        ragged.indices("tet")


def _preconditioned(workspace, vector):
    """Apply the factored actor preconditioner of ``workspace`` to ``vector``."""
    x = wp.array(vector, dtype=workspace.dtype, device=workspace.device)
    z = wp.zeros_like(x)
    preconditioner._monolithic_preconditioner_matvec(workspace, x, z, z, 1.0, 0.0)
    return z.numpy().copy()


def test_tet_row_functions(test, device):
    """The device row of a particle and of a scalar, and the scalar of a row, are those of the layout."""
    layouts = [_tet_worlds_layout(worlds, tet_first) for worlds in (1, 3) for tet_first in (False, True)]
    layouts.append(_tet_worlds_layout(4, False, particles=2))
    layouts.append(MonolithicLinearLayout(4, 5))
    layouts.append(MonolithicLinearLayout(3, 0))

    @wp.kernel
    def particle_rows(start: int, step: wp.vec2i, out: wp.array[int]):
        out[wp.tid()] = tet_rows.particle_row(start, wp.tid(), step)

    @wp.kernel
    def scalar_rows(start: int, step: wp.vec2i, out: wp.array[int]):
        out[wp.tid()] = tet_rows.scalar_row(start, wp.tid(), step)

    @wp.kernel
    def row_scalars(start: int, step: wp.vec2i, scalars: int, out: wp.array[int]):
        out[wp.tid()] = tet_rows.row_scalar(start, wp.tid(), step, scalars)

    for layout in layouts:
        count, n = layout.dynamic_particle_count, layout.scalar_dof_count
        start, step = layout.x_scalar_offset, wp.vec2i(*layout.tet_row_step())
        # The rows the actor ranges give the tets, which neither the row step nor the functions are made from.
        ranges = sorted((start, rows) for kind, start, rows in layout.actor_ranges if kind == "tet")
        expected = np.array([row for start, rows in ranges for row in range(start, start + rows)], dtype=np.int64)
        test.assertEqual(layout.indices("tet").tolist(), expected.tolist())
        test.assertEqual(layout.particle_rows().tolist(), expected[::3].tolist())
        first = wp.zeros(count, dtype=int, device=device)
        rows = wp.zeros(3 * count, dtype=int, device=device)
        # Rows past the layout too: none of them is a tet row.
        scalars = wp.zeros(n + 30, dtype=int, device=device)
        wp.launch(particle_rows, count, [start, step, first], device=device)
        wp.launch(scalar_rows, 3 * count, [start, step, rows], device=device)
        wp.launch(row_scalars, n + 30, [start, step, 3 * count, scalars], device=device)
        inverse = np.full(n + 30, -1)
        inverse[expected] = np.arange(3 * count)
        with test.subTest(worlds=layout.world_count, offset=start, particles=count):
            test.assertEqual(first.numpy().tolist(), expected[::3].tolist())
            test.assertEqual(rows.numpy().tolist(), expected.tolist())
            test.assertEqual(scalars.numpy().tolist(), inverse.tolist())


def test_materials_need_one_world(test, device):
    """A layout of several worlds with cloth or cable actors is rejected: their preconditioners act on one world."""
    layout = MonolithicLinearLayout(
        0,
        0,
        actor_ranges=(("cloth", 0, 9), ("rigid", 9, 6)),
        rigid_ranges=((0, 9),),
        material_ranges=(("cloth", 0, 0, 9, 0),),
        world_segments=(0, 9, 15),
    )
    test.assertEqual(layout.world_count, 2)
    with test.assertRaisesRegex(ValueError, "linear workspace of 2 worlds does not support cloth or cable"):
        MonolithicLinearWorkspace(
            layout,
            MonolithicLinearCapacities(32, 1, 0, 80, 82),
            wp.zeros(0, dtype=int, device=device),
            device=device,
        )
    vector = wp.zeros(15, dtype=float, device=device)
    empty = wp.zeros(0, dtype=float, device=device)
    with test.assertRaisesRegex(ValueError, "PCG plan of 2 worlds does not support cloth or cable"):
        impl.MaskedPcgPlan(
            offsets=wp.zeros(16, dtype=int, device=device),
            columns=wp.zeros(1, dtype=int, device=device),
            values=wp.zeros(1, dtype=float, device=device),
            scale=vector,
            q_cholesky=empty.reshape((0, 0)),
            x_cholesky=wp.zeros(0, dtype=wp.mat33, device=device),
            rhs_hat=vector,
            y=wp.zeros(15, dtype=float, device=device),
            layout=layout,
        )


def _kernel_state(device, worlds, dtype):
    """Running, enabled worlds with clean error words."""
    state = wp.zeros(worlds, dtype=kernels._DeviceResult, device=device)
    error = wp.zeros(worlds, dtype=int, device=device)
    scalars = wp.zeros(3 * worlds, dtype=dtype, device=device)
    wp.launch(kernels._initialize_state, worlds, [state, error, scalars, 10], device=device)
    return state, error, scalars


def test_error_words_by_world(test, device):
    """Every row kernel of the solve reports a nonfinite value to the world of the row that produced it."""
    # Three worlds of six rows whose order is not that of the rows: rows 0-5 are world 1, 6-11 world 2, 12-17 world 0.
    n, order = 18, (1, 2, 0)
    code = int(kernels._NONFINITE)
    for dtype, native in PRECISIONS:
        row_world = wp.array(np.repeat(order, 6).astype(np.int32), device=device)

        def array(values, kind=None, dtype=dtype, native=native):
            return wp.array(np.asarray(values, dtype=native), dtype=dtype if kind is None else kind, device=device)

        def check(name, error, world, native=native):
            expected = [0, 0, 0]
            expected[world] = code
            with test.subTest(dtype=native.__name__, kernel=name):
                np.testing.assert_array_equal(error.numpy(), expected)

        ones, zeros = np.ones(n), np.zeros(n)
        # Tree solve: three trees of two rows; the factor of the first (rows 0 and 1, world 1) is nonfinite.
        state, error, scalars = _kernel_state(device, 3, dtype)
        lower = np.tile(np.eye(2).reshape(-1), 3)
        lower[:4] = np.nan
        blocks = wp.array(np.array([[0, 2, 0], [6, 2, 4], [12, 2, 8]], dtype=np.int32), dtype=wp.vec3i, device=device)
        z = array(zeros)
        inputs = [array(lower), blocks, array(ones), array(zeros), z, state, error, row_world]
        wp.launch(kernels._masked_q_solve, 3, inputs, device=device)
        check("tree solve", error, 1)
        np.testing.assert_array_equal(z.numpy()[[6, 7, 12, 13]], 1)
        # Rigid solve: the factor of the second body (rows 6-11, world 2).
        state, error, scalars = _kernel_state(device, 3, dtype)
        factor = np.tile(np.eye(6), (3, 1, 1))
        factor[1] = np.nan
        rows = wp.array(np.arange(n, dtype=np.int32).reshape(3, 6), device=device)
        z = array(zeros)
        wp.launch(
            kernels._masked_rigid_solve,
            3,
            [array(factor), rows, array(ones), z, state, error, row_world],
            device=device,
        )
        check("rigid solve", error, 2)
        np.testing.assert_array_equal(z.numpy()[[0, 5, 12, 17]], 1)
        # Particle solve: six particles from row 0; the block of the third (rows 6-8, world 2).
        state, error, scalars = _kernel_state(device, 3, dtype)
        blocks3 = np.tile(np.eye(3), (6, 1, 1))
        blocks3[2] = np.nan
        matrix_type = wp.mat33 if dtype == wp.float32 else wp.mat33d
        z = array(zeros)
        inputs = [array(blocks3, matrix_type), 0, wp.vec2i(6, 0), array(ones), z, state, error, row_world]
        wp.launch(kernels._masked_x_solve, 6, inputs, device=device)
        check("particle solve", error, 2)
        np.testing.assert_array_equal(z.numpy()[[0, 5, 9, 17]], 1)
        # Chunk products: one chunk per world; a nonfinite entry in row 7 (world 2).
        state, error, scalars = _kernel_state(device, 3, dtype)
        values = ones.copy()
        values[7] = np.nan
        starts = wp.array(np.array([0, 6, 12], dtype=np.int32), device=device)
        ends = wp.array(np.array([6, 12, 18], dtype=np.int32), device=device)
        partials = array(np.zeros(3))
        wp.launch(
            kernels._chunk_products,
            3,
            [array(values), array(ones), starts, ends, partials, state, error, row_world],
            device=device,
        )
        check("chunk products", error, 2)
        np.testing.assert_array_equal(partials.numpy()[[0, 2]], 6)
        # Update: every world steps by its own alpha; row 1 (world 1) overflows.
        state, error, scalars = _kernel_state(device, 3, dtype)
        packed = np.zeros(9)
        packed[1::3] = (2.0, 3.0, 5.0)  # alpha of worlds 0, 1 and 2
        scalars.assign(packed.astype(native))
        direction = ones.copy()
        direction[1] = np.inf
        y = array(zeros)
        inputs = [y, array(zeros), array(direction), array(zeros), scalars, state, error, row_world]
        wp.launch(kernels._masked_update, n, inputs, device=device)
        check("update", error, 1)
        np.testing.assert_array_equal(y.numpy(), np.r_[3, 0, [3] * 4, [5] * 6, [2] * 6])
        # Direction: every world combines by its own beta; row 7 (world 2) is nonfinite.
        state, error, scalars = _kernel_state(device, 3, dtype)
        packed = np.zeros(9)
        packed[2::3] = (2.0, 3.0, 5.0)  # beta of worlds 0, 1 and 2
        scalars.assign(packed.astype(native))
        residual = ones.copy()
        residual[7] = np.nan
        p = array(ones)
        wp.launch(kernels._masked_direction, n, [array(residual), p, scalars, state, error, row_world], device=device)
        check("direction", error, 2)
        np.testing.assert_array_equal(np.delete(p.numpy(), 7), np.r_[[4] * 6, [6] * 5, [3] * 6])
        # Residual and maxima: a nonfinite right-hand side in row 6 (world 2). Two groups per world;
        # world 1 owns groups 0 and 1, world 2 groups 2 and 3, world 0 groups 4 and 5.
        state, error, scalars = _kernel_state(device, 3, dtype)
        group_world = wp.array(np.array([1, 1, 2, 2, 0, 0], dtype=np.int32), device=device)
        group_start = wp.array(np.array([4, 0, 2, 6], dtype=np.int32), device=device)
        row_group = wp.array(np.repeat([1, 3, 5], 6).astype(np.int32), device=device)
        rhs = ones.copy()
        rhs[6] = np.nan
        maxima = array(np.zeros(24))
        inputs = [array(rhs), array(zeros), array(zeros), array(zeros), array(zeros), array(zeros), maxima]
        inputs += [state, error, row_group, row_world, group_start, True]
        wp.launch(kernels._residual_and_maxima, n, inputs, device=device)
        check("residual", error, 2)
        # The whole groups of the clean worlds (groups 0 and 4) hold their own rows' maxima.
        np.testing.assert_array_equal(maxima.numpy()[[0, 1, 4, 5]], 1)
        # Norms: a nonfinite maximum in group 2 (world 2).
        state, error, scalars = _kernel_state(device, 3, dtype)
        scales = np.ones(24)
        scales[2] = np.inf
        norms = array(np.zeros(24))
        inputs = [array(scales), array(np.ones(24)), norms, state, error, group_world, True]
        wp.launch(kernels._finish_norms, 24, inputs, device=device)
        check("norms", error, 2)
        # Recovery: every world has succeeded; the scaled solution of row 0 (world 1) overflows.
        state, error, scalars = _kernel_state(device, 3, dtype)
        packed = state.numpy()
        packed["status"] = int(kernels._SUCCESS)
        state.assign(packed)
        solution = ones.copy()
        solution[0] = np.inf
        candidate = array(zeros)
        wp.launch(
            kernels._recover_candidate,
            n,
            [array(ones), array(solution), candidate, state, error, row_world],
            device=device,
        )
        check("recovery", error, 1)
        np.testing.assert_array_equal(candidate.numpy()[1:], 1)


def test_factor_kernels_by_world(test, device):
    """The factorization and mixed-scaling kernels report a failure to the world of the failing block or row."""
    for dtype, native in PRECISIONS:

        def array(values, kind=None, dtype=dtype, native=native):
            return wp.array(np.asarray(values, dtype=native), dtype=dtype if kind is None else kind, device=device)

        good, bad = np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([[1.0, 2.0], [2.0, 1.0]])
        # Three trees of two rows each, in worlds 2, 0 and 1; the last tree fails.
        row_world = wp.array(np.repeat([2, 0, 1], 2).astype(np.int32), device=device)
        blocks = wp.array(np.array([[0, 2, 0], [2, 2, 4], [4, 2, 8]], dtype=np.int32), dtype=wp.vec3i, device=device)
        for failing, code in ((bad, 12), (np.full((2, 2), np.nan), 16)):
            matrix = array(np.concatenate([good, good, failing]).reshape(-1))
            status = wp.zeros(3, dtype=int, device=device)
            inputs = [matrix, wp.zeros_like(matrix), blocks, dtype(0.0), status, row_world]
            wp.launch(preconditioner._factor_monolithic_q_cholesky, 3, inputs, device=device)
            with test.subTest(dtype=native.__name__, kernel="tree", code=code):
                np.testing.assert_array_equal(status.numpy(), [0, code, 0])
        # Three rigid bodies in worlds 1, 2 and 0; the first fails.
        spd6 = np.diag(np.arange(2.0, 8.0))
        rows = wp.array(np.arange(18, dtype=np.int32).reshape(3, 6), device=device)
        body_world = wp.array(np.repeat([1, 2, 0], 6).astype(np.int32), device=device)
        for failing, code in ((-spd6, 12), (np.full((6, 6), np.nan), 16)):
            matrix = array(np.array([failing, spd6, spd6]))
            factor = wp.zeros_like(matrix)
            status = wp.zeros(3, dtype=int, device=device)
            inputs = [matrix, factor, dtype(0.0), status, rows, body_world]
            wp.launch(preconditioner._factor_rigid_cholesky, 3, inputs, device=device)
            with test.subTest(dtype=native.__name__, kernel="rigid", code=code):
                np.testing.assert_array_equal(status.numpy(), [0, code, 0])
                np.testing.assert_allclose(factor.numpy()[1], np.sqrt(spd6), rtol=1e-6)
        # Four particles from row 3, in worlds 1, 2, 2 and 0; the second fails.
        matrix_type = wp.mat33 if dtype == wp.float32 else wp.mat33d
        spd = np.diag([2.0, 3.0, 4.0])
        particle_world = wp.array(np.r_[[0, 0, 0], np.repeat([1, 2, 2, 0], 3)].astype(np.int32), device=device)
        for failing, code in ((-spd, 12), (np.full((3, 3), np.nan), 16)):
            status = wp.zeros(3, dtype=int, device=device)
            inputs = [array(np.array([spd, failing, spd, spd]), matrix_type)]
            inputs += [wp.zeros(4, dtype=matrix_type, device=device), dtype(0.0), status, 3, wp.vec2i(4, 0)]
            inputs.append(particle_world)
            wp.launch(preconditioner._factor_monolithic_x_cholesky, 4, inputs, device=device)
            with test.subTest(dtype=native.__name__, kernel="particle", code=code):
                np.testing.assert_array_equal(status.numpy(), [0, 0, code])
        # Mixed scaling, two rows per world: a coordinate-scaled row with a zero scale in world 1 and a
        # negative diagonal in world 2.
        outputs = [wp.zeros(6, dtype=dtype, device=device) for _ in range(3)]
        status = wp.zeros(3, dtype=int, device=device)
        inputs = [array([1.0, 2.0, 3.0, 4.0, -5.0, 6.0]), array(np.ones(6)), array([1.0, 1.0, 0.0, 1.0, 1.0, 1.0])]
        inputs += [wp.array(np.array([0, 0, 1, 0, 0, 0], dtype=np.int32), device=device), dtype(1e-8), *outputs]
        inputs += [wp.zeros(1, dtype=int, device=device), status]
        inputs += [wp.array(np.repeat([0, 1, 2], 2).astype(np.int32), device=device)]
        wp.launch(bsr._build_mixed_scaling, 6, inputs, device=device)
        with test.subTest(dtype=native.__name__, kernel="mixed scaling"):
            np.testing.assert_array_equal(status.numpy(), [0, 10, 10])
            # The rows of world 0 and the good rows of the others are scaled.
            np.testing.assert_allclose(outputs[2].numpy()[[0, 1, 3, 5]], 1 / np.sqrt([1.0, 2.0, 4.0, 6.0]), rtol=1e-6)


def fixed_workspace_of(
    device,
    systems,
    dtype,
    *,
    layout=None,
    particles=0,
    extra=(),
    require=True,
    dense=None,
    internal=None,
    failed=None,
):
    """Assemble the given worlds through the fixed-pattern storage the solver uses: every entry has its own slot.

    The options are those of :func:`workspace_of`; an ``extra`` entry and a
    particle block each get a slot of their own.
    """
    native = np.float32 if dtype == wp.float32 else np.float64
    starts = np.cumsum([0] + [len(rhs) for _, rhs in systems])
    entries = [
        (start + i, start + j, matrix[i, j])
        for start, (matrix, _) in zip(starts, systems, strict=False)
        for i in range(len(matrix))
        for j in range(len(matrix))
        if matrix[i, j] != 0.0
    ]
    entries.extend(extra)
    empty = np.zeros(0, dtype=np.int32)
    internal_rows, internal_columns = (empty, empty) if internal is None else internal[:2]
    workspace = MonolithicLinearWorkspace(
        layout_of(len(systems), len(systems[0][1])) if layout is None else layout,
        MonolithicLinearCapacities(len(entries) + 8, len(internal_rows), 0, 80, 82),
        wp.array(np.arange(particles, dtype=np.int32), dtype=int, device=device),
        device=device,
        dtype=dtype,
        pcg_mode="production",
        use_cuda_graph=device.is_cuda,
    )
    slot_rows, slot_columns, values = (np.array(part) for part in zip(*entries, strict=True))
    workspace._set_fixed_triplet_pattern(
        global_rows=slot_rows,
        global_columns=slot_columns,
        internal_rows=np.asarray(internal_rows),
        internal_columns=np.asarray(internal_columns),
    )
    workspace._enable_fixed_bsr_storage()
    workspace.begin_assembly(GENERATION)
    workspace._global.values[: len(entries)].assign(values.astype(native))
    _fill_assembly(workspace, native, dense, internal, failed)
    workspace.assembly_result = workspace.finalize_assembly(generation=GENERATION)
    workspace.assembly_status = status = workspace.assembly_result.status
    if require and status != SUCCESS:
        raise AssertionError(f"The fixed fixture did not assemble: {status}")
    return workspace


def test_fixed_workspace_worlds(test, device):
    """A fixed-storage workspace reduces, scales, factors and solves every world as its own workspace does."""
    rows = WORKSPACE_ROWS
    for dtype, native in PRECISIONS:
        systems = [
            system(95, rows, margin=0.3),
            system(96, rows, margin=0.05, scale=20.0),
            system(97, rows, margin=0.1),
        ]
        alone = []
        for each in systems:
            workspace = fixed_workspace_of(device, [each], dtype)
            test.assertEqual(prepare(workspace)[0], (SUCCESS,) * 2)
            matrix = workspace.k_global_scalar_bsr
            count = int(matrix.offsets.numpy()[-1])
            sparse_part = (
                matrix.offsets.numpy().copy(),
                matrix.columns.numpy()[:count].copy(),
                matrix.values.numpy()[:count].copy(),
            )
            alone.append((workspace, sparse_part, world_arrays(workspace), *solve_workspace(workspace, [each], native)))
        for order in ((0, 1, 2), (2, 0, 1)):
            batch = fixed_workspace_of(device, [systems[k] for k in order], dtype)
            reduction = batch._fixed_bsr[0]
            label = {"dtype": native.__name__, "order": order}
            with test.subTest(**label, check="storage"):
                # The reduction knows the worlds: its output holds each world's block and no more.
                test.assertEqual(reduction.world_count, 3)
                test.assertEqual(reduction.output_capacity, min(reduction.capacity, 3 * rows * rows))
                test.assertEqual(prepare(batch), ((SUCCESS,) * 2, ((SUCCESS,) * 3,) * 2))
            matrix = batch.k_global_scalar_bsr
            offsets, columns, values = matrix.offsets.numpy(), matrix.columns.numpy(), matrix.values.numpy()
            arrays = world_arrays(batch)
            result, y, delta = solve_workspace(batch, [systems[k] for k in order], native)
            for world, k in enumerate(order):
                _, (single_offsets, single_columns, single_values), single_arrays, single, single_y, single_delta = (
                    alone[k]
                )
                first, last = offsets[world * rows], offsets[(world + 1) * rows]
                part = slice(world * rows, (world + 1) * rows)
                with test.subTest(**label, world=world):
                    np.testing.assert_array_equal(
                        offsets[world * rows : (world + 1) * rows + 1] - first, single_offsets
                    )
                    np.testing.assert_array_equal(columns[first:last] - world * rows, single_columns)
                    test.assertEqual(values[first:last].tobytes(), single_values.tobytes())
                    for found, expected in zip(arrays, single_arrays, strict=True):
                        test.assertEqual(found[world].tobytes(), expected[0].tobytes())
                    test.assertIsNone(same_result(result.world_results[world], alone[k][0]._last_masked_pcg_result))
                    test.assertGreater(single.iterations, 0)
                    test.assertEqual(y[part].tobytes(), single_y.tobytes())
                    test.assertEqual(delta[part].tobytes(), single_delta.tobytes())


def _triplets(device, capacity, rows, columns, values, native, dtype):
    """Scalar triplet storage holding the given entries."""
    packed = [np.zeros(capacity, dtype=kind) for kind in (np.int32, np.int32, native)]
    for target, source in zip(packed, (rows, columns, values), strict=True):
        target[: len(source)] = source
    return SimpleNamespace(
        rows=wp.array(packed[0], dtype=int, device=device),
        columns=wp.array(packed[1], dtype=int, device=device),
        values=wp.array(packed[2], dtype=dtype, device=device),
        count=wp.array(np.array([len(rows)], dtype=np.int32), dtype=int, device=device),
        status=wp.zeros(1, dtype=int, device=device),
    )


def _world_entries(seed, size):
    """Entries of one world with many duplicates per coordinate, whose sums depend on their order."""
    rng = np.random.default_rng(seed)
    count = 40 * size
    rows, columns = rng.integers(0, size, count), rng.integers(0, size, count)
    values = rng.standard_normal(count) * np.exp(rng.uniform(-8, 8, count))
    return rows.astype(np.int32), columns.astype(np.int32), values


def test_fixed_bsr_worlds(test, device):
    """The fixed scalar reduction sums a coordinate from its own entries, and stores each world's block only."""
    size, worlds = 5, 3
    for dtype, native in PRECISIONS:
        entries = [_world_entries(91 + world, size) for world in range(worlds)]
        capacity = sum(len(rows) for rows, _, _ in entries) + 3
        alone = []
        for rows, columns, values in entries:
            owner = _FixedScalarBsrReduction(size, capacity, device, use_cuda_graph=device.is_cuda, dtype=dtype)
            owner.build(_triplets(device, capacity, rows, columns, values.astype(native), native, dtype))
            test.assertEqual(int(owner.status.numpy()[0]), 0)
            count = owner.matrix.nnz_sync()
            alone.append(
                (
                    owner.matrix.offsets.numpy().copy(),
                    owner.matrix.columns.numpy()[:count].copy(),
                    owner.matrix.values.numpy()[:count].copy(),
                )
            )
        segments = tuple(range(0, worlds * size + 1, size))
        rng = np.random.default_rng(7)
        for order in ("by world", "interleaved", "permuted"):
            # The same entries of every world: world after world, mixed with the other worlds' while each
            # world keeps its own order, or in any order at all. The reduction sorts by value and then
            # stably by coordinate, so a coordinate's sum depends only on the values it is given.
            packed = [
                np.concatenate([part[k] + (world * size if k < 2 else 0) for world, part in enumerate(entries)])
                for k in range(3)
            ]
            world_of = np.repeat(np.arange(worlds), [len(rows) for rows, _, _ in entries])
            if order == "interleaved":
                # A stable shuffle across worlds: each world's entries keep their own order.
                slots = np.argsort(rng.permutation(len(world_of)))
                target = np.empty(len(world_of), dtype=np.int64)
                for world in range(worlds):
                    target[world_of == world] = np.sort(slots[world_of == world])
                packed = [np.asarray(part)[np.argsort(target)] for part in packed]
            elif order == "permuted":
                shuffled = rng.permutation(len(world_of))
                packed = [np.asarray(part)[shuffled] for part in packed]
            owner = _FixedScalarBsrReduction(
                worlds * size, capacity, device, use_cuda_graph=device.is_cuda, dtype=dtype, world_segments=segments
            )
            owner.build(_triplets(device, capacity, packed[0], packed[1], packed[2].astype(native), native, dtype))
            with test.subTest(dtype=native.__name__, order=order):
                test.assertEqual(int(owner.status.numpy()[0]), 0)
                offsets, columns, values = (
                    a.numpy() for a in (owner.matrix.offsets, owner.matrix.columns, owner.matrix.values)
                )
                for world, (single_offsets, single_columns, single_values) in enumerate(alone):
                    first, last = offsets[world * size], offsets[(world + 1) * size]
                    np.testing.assert_array_equal(
                        offsets[world * size : (world + 1) * size + 1] - first, single_offsets
                    )
                    np.testing.assert_array_equal(columns[first:last] - world * size, single_columns)
                    test.assertEqual(values[first:last].tobytes(), single_values.tobytes(), world)
        # The output holds each world's full block and no more.
        with test.subTest(dtype=native.__name__, check="capacity"):
            big = 10_000
            for count in (1, 3, 8):
                segments = tuple(range(0, count * size + 1, size))
                owner = _FixedScalarBsrReduction(
                    count * size, big, device, use_cuda_graph=False, dtype=dtype, world_segments=segments
                )
                test.assertEqual(owner.output_capacity, count * size * size)
                test.assertEqual(owner.world_count, count)
                test.assertEqual(owner.payload_bytes, sum(a.capacity for a in owner.buffers() if a.device == device))
            whole = _FixedScalarBsrReduction(8 * size, big, device, use_cuda_graph=False, dtype=dtype)
            test.assertEqual((whole.output_capacity, whole.world_count), ((8 * size) ** 2, 1))
            uneven = _FixedScalarBsrReduction(
                7, big, device, use_cuda_graph=False, dtype=dtype, world_segments=(0, 2, 7)
            )
            test.assertEqual(uneven.output_capacity, 4 + 25)
            for bad in ((0, 4), (1, 7), (0, 5, 3, 7), (0, 3, 3, 7), (7,)):
                with test.assertRaisesRegex(ValueError, "do not partition the 7 rows"):
                    _FixedScalarBsrReduction(7, big, device, use_cuda_graph=False, dtype=dtype, world_segments=bad)
        # Entries that couple two worlds are refused. Both worlds' blocks are full, so the output has no
        # room for one coordinate more.
        with test.subTest(dtype=native.__name__, check="coupling"):
            block = np.arange(size * size)
            rows = np.r_[block // size, size + block // size, 1, 6]
            columns = np.r_[block % size, size + block % size, size + 2, 2]
            count, capacity = 2 * size * size, 64
            owner = _FixedScalarBsrReduction(
                2 * size,
                capacity,
                device,
                use_cuda_graph=device.is_cuda,
                dtype=dtype,
                world_segments=(0, size, 2 * size),
            )
            test.assertEqual(owner.output_capacity, count)

            def build(length, owner=owner, rows=rows, columns=columns, capacity=capacity, native=native, dtype=dtype):
                values = np.ones(length, dtype=native)
                owner.build(_triplets(device, capacity, rows[:length], columns[:length], values, native, dtype))
                return int(owner.status.numpy()[0])

            test.assertEqual(build(count + 2), int(MonolithicLinearStatus.TRIPLET_INDEX_OUT_OF_RANGE))
            # The refused entries get no coordinate: the coordinates still fit the output.
            padding = np.uint64(np.iinfo(np.uint64).max)
            test.assertEqual(int((owner.keys.numpy()[: count + 2] != padding).sum()), count)
            # A failed build leaves an empty matrix.
            np.testing.assert_array_equal(owner.matrix.offsets.numpy(), 0)
            np.testing.assert_array_equal(owner.matrix.values.numpy(), 0)
            # The same entries without the two that couple the worlds build.
            test.assertEqual(build(count), 0)
            test.assertEqual(owner.matrix.nnz_sync(), count)
            # A world map that does not match the segments lets the coupling entries through, with two
            # coordinates more than the output holds: the build fails and writes nothing past its storage.
            owner.row_world.zero_()
            test.assertEqual(build(count + 2), int(MonolithicLinearStatus.BSR_BUILD_FAILURE))
            np.testing.assert_array_equal(owner.matrix.offsets.numpy(), 0)
            np.testing.assert_array_equal(owner.matrix.values.numpy(), 0)
            owner.row_world.assign(np.repeat([0, 1], size).astype(np.int32))
            test.assertEqual(build(count), 0)
            test.assertEqual(owner.matrix.nnz_sync(), count)


def test_coupling_entries_are_refused(test, device):
    """An assembled entry that couples two worlds fails the assembly, with or without fixed storage."""
    rows = WORKSPACE_ROWS
    status = MonolithicLinearStatus.TRIPLET_INDEX_OUT_OF_RANGE
    for dtype, native in PRECISIONS:
        systems = [system(98, rows, margin=0.3), system(99, rows, margin=0.2)]
        # The legacy builders sort whatever they get: the validation they wait for refuses the entry.
        for extra in ((1, rows + 2, 0.5), (rows + 3, 4, -0.25)):
            workspace = workspace_of(device, systems, dtype, extra=[extra], require=False)
            with test.subTest(dtype=native.__name__, storage="legacy", entry=extra[:2]):
                test.assertIs(workspace.assembly_status, status)
                test.assertFalse(workspace._valid)
        test.assertIs(workspace_of(device, systems, dtype, extra=[(1, 2, 0.5)], require=False).assembly_status, SUCCESS)
        # The same check on its own: an index map that is not the identity of the rows.
        triplets = _triplets(device, 8, [0, 1, 2, 3], [1, 0, 3, 2], np.ones(4), native, dtype)
        for worlds, expected in (([0, 0, 1, 1], 0), ([0, 1, 1, 0], 3), ([2, 2, 2, 2], 0)):
            word = wp.zeros(1, dtype=int, device=device)
            inputs = [triplets.rows, triplets.columns, triplets.values, 4]
            inputs += [wp.array(np.array(worlds, dtype=np.int32), device=device), word]
            wp.launch(bsr._validate_triplets, 4, inputs, device=device)
            with test.subTest(dtype=native.__name__, storage="kernel", worlds=worlds):
                test.assertEqual(int(word.numpy()[0]), expected)
        # Fixed storage names the entry when its pattern is set, before anything is assembled.
        workspace = MonolithicLinearWorkspace(
            layout_of(2, rows),
            MonolithicLinearCapacities(16, 0, 0, 80, 82),
            wp.zeros(0, dtype=int, device=device),
            device=device,
            dtype=dtype,
        )
        empty = np.zeros(0, dtype=np.int32)
        message = rf"global triplet pattern entry 2 at \({rows + 1}, 3\) couples worlds 1 and 0"
        with test.assertRaisesRegex(ValueError, message):
            workspace._set_fixed_triplet_pattern(
                global_rows=np.array([0, rows + 1, rows + 1]),
                global_columns=np.array([1, rows + 2, 3]),
                internal_rows=empty,
                internal_columns=empty,
            )
        test.assertIsNone(workspace._fixed_patterns)
        workspace._set_fixed_triplet_pattern(
            global_rows=np.array([0, rows + 1]),
            global_columns=np.array([1, rows + 2]),
            internal_rows=empty,
            internal_columns=empty,
        )


def _matrix_rows(matrix, first, last, shift):
    """Rows ``[first, last)`` of a BSR matrix as stored: row lengths, columns less ``shift`` and value bytes."""
    offsets, columns, values = (a.numpy() for a in (matrix.offsets, matrix.columns, matrix.values))
    begin, end = int(offsets[first]), int(offsets[last])
    return (
        (offsets[first : last + 1] - begin).tolist(),
        (columns[begin:end] - shift).tolist(),
        values[begin:end].tobytes(),
    )


def _row_values(matrix, first, last):
    """Stored values of rows ``[first, last)`` of a BSR matrix."""
    offsets, values = matrix.offsets.numpy(), matrix.values.numpy()
    return values[int(offsets[first]) : int(offsets[last])]


def test_assembly_failures_stay_in_their_world(test, device):
    """An entry that is not finite, or a sum that overflows, fails the assembly of its world alone."""
    rows = WORKSPACE_ROWS
    nonfinite, outside = (
        MonolithicLinearStatus.NONFINITE_CONTRIBUTION,
        MonolithicLinearStatus.TRIPLET_INDEX_OUT_OF_RANGE,
    )
    for dtype, native in PRECISIONS:
        systems = [system(131 + world, rows, margin=0.2 + 0.1 * world) for world in range(3)]
        large = float(np.finfo(native).max / 1.5)
        for storage, build in (("legacy", workspace_of), ("fixed", fixed_workspace_of)):
            alone = []
            for each in systems:
                workspace = build(device, [each], dtype)
                test.assertEqual(workspace.assembly_statuses, (SUCCESS,))
                test.assertEqual(prepare(workspace)[0], (SUCCESS,) * 2)
                alone.append((_matrix_rows(workspace.k_global_scalar_bsr, 0, rows, 0), workspace.scale.numpy().copy()))

            def check(workspace, place, code, label, alone=alone):
                """World ``place`` failed with ``code`` and keeps no value; the others are as they are alone."""
                expected = tuple(code if world == place else SUCCESS for world in range(3))
                with test.subTest(**label):
                    test.assertIs(workspace.assembly_status, code)
                    test.assertEqual(workspace.assembly_statuses, expected)
                    # The other worlds are assembled and can go on; the failed one stays failed through the
                    # scaling, with the status of its assembly.
                    test.assertTrue(workspace._valid)
                    # The stored entries are reported: the matrices serve the worlds that assembled.
                    test.assertGreater(workspace.assembly_result.global_nnz, 0)
                    statuses, by_world = prepare(workspace)
                    test.assertEqual((statuses[0], by_world[0]), (code, expected))
                    matrix, scale = workspace.k_global_scalar_bsr, workspace.scale.numpy()
                    for world in range(3):
                        first, last = world * rows, (world + 1) * rows
                        if world == place:
                            test.assertFalse(_row_values(matrix, first, last).any())
                        else:
                            test.assertEqual(_matrix_rows(matrix, first, last, first), alone[world][0])
                            test.assertEqual(scale[first:last].tobytes(), alone[world][1].tobytes())

            for place in range(3):
                row = place * rows + 2
                for kind, extra in (
                    ("nonfinite", [(row, row, float("nan"))]),
                    ("sum", [(row, row + 1, large), (row, row + 1, large)]),
                ):
                    label = {"dtype": native.__name__, "storage": storage, "place": place, "kind": kind}
                    check(build(device, systems, dtype, extra=extra, require=False), place, nonfinite, label)
                # A producer that failed one world before the assembly is finalized: its block alone is empty.
                label = {"dtype": native.__name__, "storage": storage, "place": place, "kind": "failed before"}
                workspace = build(device, systems, dtype, failed=[(place, nonfinite)], require=False)
                check(workspace, place, nonfinite, label)
                # The mixed scaling keeps the failure too, although it takes the failed world's rows from
                # coordinate units and never looks at its empty block.
                workspace = build(device, systems, dtype, failed=[(place, nonfinite)], require=False)
                mask = np.zeros(3 * rows, dtype=np.int32)
                mask[place * rows : (place + 1) * rows] = 1
                mixed = workspace.build_mixed_scaling(
                    wp.ones(3 * rows, dtype=dtype, device=device),
                    wp.ones(3 * rows, dtype=dtype, device=device),
                    wp.array(mask, dtype=wp.int32, device=device),
                    epsilon_d=1e-8,
                    generation=GENERATION,
                )
                with test.subTest(**label, check="mixed scaling"):
                    test.assertIs(mixed, nonfinite)
                    expected = tuple(nonfinite if world == place else SUCCESS for world in range(3))
                    test.assertEqual(workspace.world_statuses, expected)
            # Every world failed before the assembly is finalized, each with a status of its own: nothing is
            # built, and each world reports its own.
            codes = (nonfinite, outside, MonolithicLinearStatus.INVALID_ARGUMENT)
            workspace = build(device, systems, dtype, failed=list(enumerate(codes)), require=False)
            with test.subTest(dtype=native.__name__, storage=storage, kind="all failed before"):
                test.assertEqual(workspace.assembly_statuses, codes)
                test.assertIs(workspace.assembly_status, nonfinite)
                test.assertFalse(workspace._valid)
                test.assertEqual(workspace.assembly_result.global_nnz, 0)
            workspace = build(device, systems, dtype, failed=[(2, nonfinite)], require=False)
            # A scaling that does not read the matrix refuses to go on with a failed world.
            ones = np.ones(3 * rows)
            test.assertIs(workspace.build_coordinate_scaling(ones, generation=GENERATION), nonfinite)
            whole = build(device, systems, dtype)
            test.assertIs(whole.build_coordinate_scaling(ones, generation=GENERATION), SUCCESS)
        # An entry that couples two worlds fails both and gets no coordinate; an entry outside the matrix
        # belongs to no world and fails all. The fixed storage refuses such entries when its pattern is set.
        workspace = workspace_of(device, systems, dtype, extra=[(1, rows + 2, 0.5)], require=False)
        with test.subTest(dtype=native.__name__, kind="coupling"):
            test.assertEqual(workspace.assembly_statuses, (outside, outside, SUCCESS))
            test.assertTrue(workspace._valid)
            matrix = workspace.k_global_scalar_bsr
            columns = matrix.columns.numpy()[: int(matrix.offsets.numpy()[-1])]
            owner = np.repeat(np.arange(3 * rows), np.diff(matrix.offsets.numpy()))
            test.assertTrue(np.array_equal(owner // rows, columns // rows))
            reference = workspace_of(device, [systems[2]], dtype)
            test.assertEqual(
                _matrix_rows(matrix, 2 * rows, 3 * rows, 2 * rows),
                _matrix_rows(reference.k_global_scalar_bsr, 0, rows, 0),
            )
        # Every world fails the validation of its entries, not all for the same reason: each reports its own.
        extra = [(2, 2, float("nan")), (rows + 1, 2 * rows + 2, 0.5)]
        workspace = workspace_of(device, systems, dtype, extra=extra, require=False)
        with test.subTest(dtype=native.__name__, kind="all failed their validation"):
            test.assertEqual(workspace.assembly_statuses, (nonfinite, outside, outside))
            test.assertIs(workspace.assembly_status, nonfinite)
            test.assertFalse(workspace._valid)
        workspace = workspace_of(device, systems, dtype, extra=[(3 * rows + 1, 0, 1.0)], require=False)
        with test.subTest(dtype=native.__name__, kind="outside"):
            test.assertEqual(workspace.assembly_statuses, (outside,) * 3)
            test.assertFalse(workspace._valid)


def test_fixed_reduction_fails_by_world(test, device):
    """The fixed scalar reduction with a status per world: a coupling entry fails its two worlds, a third is
    as it is alone; building again from the same storage gives the same; a good build recovers."""
    size, worlds = 5, 3
    outside = int(MonolithicLinearStatus.TRIPLET_INDEX_OUT_OF_RANGE)
    nonfinite = int(MonolithicLinearStatus.NONFINITE_CONTRIBUTION)
    for dtype, native in PRECISIONS:
        entries = [_world_entries(171 + world, size) for world in range(worlds)]
        packed = [
            np.concatenate([part[k] + (world * size if k < 2 else 0) for world, part in enumerate(entries)])
            for k in range(3)
        ]
        count = len(packed[0])
        capacity = count + 4
        alone = []
        for rows, columns, values in entries:
            owner = _FixedScalarBsrReduction(size, capacity, device, use_cuda_graph=False, dtype=dtype)
            owner.build(_triplets(device, capacity, rows, columns, values.astype(native), native, dtype))
            alone.append(_matrix_rows(owner.matrix, 0, size, 0))
        segments = tuple(range(0, worlds * size + 1, size))
        owner = _FixedScalarBsrReduction(
            worlds * size, capacity, device, use_cuda_graph=device.is_cuda, dtype=dtype, world_segments=segments
        )
        triplets = _triplets(device, capacity, packed[0], packed[1], packed[2].astype(native), native, dtype)
        triplets.status = wp.zeros(worlds, dtype=int, device=device)
        rows, columns, values = (a.numpy().copy() for a in (triplets.rows, triplets.columns, triplets.values))

        def build(
            extra,
            expected,
            owner=owner,
            triplets=triplets,
            rows=rows,
            columns=columns,
            values=values,
            count=count,
            alone=alone,
        ):
            """Build the worlds' entries with ``extra`` appended, twice from the same storage."""
            current = [rows.copy(), columns.copy(), values.copy()]
            for slot, entry in enumerate(extra, start=count):
                for array, value in zip(current, entry, strict=True):
                    array[slot] = value
            for array, data in zip((triplets.rows, triplets.columns, triplets.values), current, strict=True):
                array.assign(data)
            triplets.count.fill_(count + len(extra))
            for _ in range(2):
                triplets.status.zero_()
                owner.build(triplets)
                test.assertEqual(owner.status.numpy().tolist(), expected)
                test.assertEqual(triplets.status.numpy().tolist(), expected)
                for world in range(worlds):
                    first, last = world * size, (world + 1) * size
                    if expected[world]:
                        test.assertFalse(_row_values(owner.matrix, first, last).any())
                    else:
                        test.assertEqual(_matrix_rows(owner.matrix, first, last, first), alone[world])

        with test.subTest(dtype=native.__name__):
            build([], [0, 0, 0])
            build([(1, size + 2, 0.5)], [outside, outside, 0])
            build([(2 * size + 1, size + 2, 0.5)], [0, outside, outside])
            build([(size + 1, size + 1, float("nan"))], [0, nonfinite, 0])
            build([], [0, 0, 0])
            if device.is_cuda:
                test.assertEqual(owner.graphs.captures["fixed_scalar_bsr"], 1)
            # One status for all worlds: any failure is every world's and leaves an empty matrix, on the first
            # build as on the next.
            triplets.status = wp.zeros(1, dtype=int, device=device)
            triplets.values.assign(np.r_[values[:count], [np.nan], values[count + 1 :]].astype(native))
            triplets.rows.assign(np.r_[rows[:count], [size + 1], rows[count + 1 :]])
            triplets.columns.assign(np.r_[columns[:count], [size + 1], columns[count + 1 :]])
            triplets.count.fill_(count + 1)
            for _ in range(2):
                triplets.status.zero_()
                owner.build(triplets)
                test.assertEqual(triplets.status.numpy().tolist(), [nonfinite])
                test.assertEqual(owner.status.numpy().tolist(), [nonfinite] * worlds)
                np.testing.assert_array_equal(owner.matrix.offsets.numpy(), 0)
        # The sorting reduction needs the rows' worlds when its status is kept per world.
        legacy = _ScalarBsrReduction(8, device, use_cuda_graph=False, dtype=dtype)
        matrix = sparse.bsr_zeros(worlds * size, worlds * size, dtype, device=device)
        several = _triplets(device, 8, [0], [0], np.ones(1), native, dtype)
        several.status = wp.zeros(worlds, dtype=int, device=device)
        with test.assertRaisesRegex(ValueError, "status per world needs the world of every row"):
            legacy.build(matrix, several, 1, layout_identity="", graphs=None)


def test_dense_blocks_fail_by_world(test, device):
    """A dense tree block that is not finite fails the world of its tree, for one tree and for packed trees."""
    rows = WORKSPACE_ROWS
    nonfinite = MonolithicLinearStatus.NONFINITE_CONTRIBUTION
    for dtype, native in PRECISIONS:
        rng = np.random.default_rng(41)
        # Packed: every world has a tree of two rows, four dense entries each, world after world.
        systems = [system(151 + world, rows, margin=0.2 + 0.1 * world) for world in range(3)]
        for storage, build in (("legacy", workspace_of), ("fixed", fixed_workspace_of)):
            alone = [_matrix_rows(build(device, [each], dtype).k_global_scalar_bsr, 0, rows, 0) for each in systems]
            dense = rng.uniform(0.5, 2.0, 12).astype(native)
            whole = build(device, systems, dtype, dense=dense)
            test.assertEqual(whole.aq_actor_dense.shape, (12, 1))
            test.assertEqual(whole._dense_world.numpy().tolist(), np.repeat(np.arange(3), 4).tolist())
            test.assertEqual(whole.aq_actor_dense.numpy().tobytes(), dense.tobytes())
            for place in range(3):
                bad = dense.copy()
                bad[4 * place + 1] = np.nan
                workspace = build(device, systems, dtype, dense=bad, require=False)
                with test.subTest(dtype=native.__name__, storage=storage, trees="packed", place=place):
                    expected = tuple(nonfinite if world == place else SUCCESS for world in range(3))
                    test.assertEqual(workspace.assembly_statuses, expected)
                    found = workspace.aq_actor_dense.numpy().ravel()
                    for world in range(3):
                        part = found[4 * world : 4 * world + 4]
                        first, last = world * rows, (world + 1) * rows
                        if world == place:
                            test.assertFalse(part.any())
                            test.assertFalse(_row_values(workspace.k_global_scalar_bsr, first, last).any())
                        else:
                            test.assertEqual(part.tobytes(), dense[4 * world : 4 * world + 4].tobytes())
                            test.assertEqual(
                                _matrix_rows(workspace.k_global_scalar_bsr, first, last, first), alone[world]
                            )
                # A world that failed elsewhere, in the scalar entries or in the particle blocks, keeps no
                # dense block either; the other worlds' blocks are untouched.
                for where in ((), ("internal",)):
                    failed = [(place, nonfinite, *where)]
                    workspace = build(device, systems, dtype, dense=dense, failed=failed, require=False)
                    with test.subTest(
                        dtype=native.__name__, storage=storage, trees="packed", place=place, failed=where or "scalar"
                    ):
                        expected = tuple(nonfinite if world == place else SUCCESS for world in range(3))
                        test.assertEqual(workspace.assembly_statuses, expected)
                        found = workspace.aq_actor_dense.numpy().ravel()
                        for world in range(3):
                            part = found[4 * world : 4 * world + 4]
                            if world == place:
                                test.assertFalse(part.any())
                            else:
                                test.assertEqual(part.tobytes(), dense[4 * world : 4 * world + 4].tobytes())
        # One tree: the dense block is the tree's square, wherever the tree's world stands.
        for tree_world in (0, 1):
            if tree_world == 0:
                actors = (("articulation", 0, 2), ("rigid", 2, 6), ("rigid", 8, 6))
                segments, sizes = (0, 8, 14), (8, 6)
            else:
                actors = (("rigid", 0, 6), ("articulation", 6, 2), ("rigid", 8, 6))
                segments, sizes = (0, 6, 14), (6, 8)
            tree = next(start for kind, start, _ in actors if kind == "articulation")
            layout = MonolithicLinearLayout(
                2,
                0,
                q_scalar_offset=tree,
                actor_ranges=actors,
                rigid_ranges=tuple((k, start) for k, (_, start, _) in enumerate(a for a in actors if a[0] == "rigid")),
                world_segments=segments,
                articulation_ranges=((0, tree, 2),),
            )
            parts = [system(161 + world, size, margin=0.2) for world, size in enumerate(sizes)]
            bad = rng.uniform(0.5, 2.0, 4).astype(native)
            bad[2] = np.inf
            workspace = workspace_of(device, parts, dtype, layout=layout, dense=bad, require=False)
            with test.subTest(dtype=native.__name__, trees="one", tree_world=tree_world):
                test.assertEqual(workspace.aq_actor_dense.shape, (2, 2))
                test.assertEqual(workspace._dense_world.numpy().tolist(), [tree_world] * 2)
                expected = tuple(nonfinite if world == tree_world else SUCCESS for world in range(2))
                test.assertEqual(workspace.assembly_statuses, expected)
                test.assertFalse(workspace.aq_actor_dense.numpy().any())
                other = 1 - tree_world
                reference = workspace_of(device, [parts[other]], dtype, layout=layout_of(1, sizes[other]))
                test.assertEqual(
                    _matrix_rows(workspace.k_global_scalar_bsr, segments[other], segments[other + 1], segments[other]),
                    _matrix_rows(reference.k_global_scalar_bsr, 0, sizes[other], 0),
                )


@wp.kernel
def _append_scalar(triplets: Any, rows: wp.array[int], columns: wp.array[int], values: wp.array[Any]):
    i = wp.tid()
    bsr._append_monolithic_scalar_triplet(triplets, rows[i], columns[i], values[i])


def test_appended_entries_fail_every_world(test, device):
    """An entry refused when it is appended fails every world: the append does not know the worlds of rows."""
    worlds, size = 3, 4
    for dtype, native in PRECISIONS:
        struct = bsr.ASSEMBLY_STRUCTS[dtype].scalar
        token = wp.ones(1, dtype=int, device=device)
        cases = {
            "not finite": ([(5, 5, float("nan"))], 2, 7),
            "outside": ([(worlds * size, 0, 1.0)], 2, 3),
            "overflow": ([(1, 1, 1.0), (5, 5, 2.0), (9, 9, 3.0)], 2, 4),
            "accepted": ([(1, 1, 1.0), (9, 9, 3.0)], 2, 0),
        }
        for name, (entries, capacity, code) in cases.items():
            triplets = bsr._create_triplets(struct, capacity, worlds * size, dtype, device, token, 1, worlds=worlds)
            rows, columns, values = zip(*entries, strict=True)
            wp.launch(
                _append_scalar,
                len(entries),
                [
                    triplets,
                    wp.array(rows, dtype=int, device=device),
                    wp.array(columns, dtype=int, device=device),
                    wp.array(np.array(values, dtype=native), dtype=dtype, device=device),
                ],
                device=device,
            )
            with test.subTest(dtype=native.__name__, case=name):
                test.assertEqual(triplets.status.numpy().tolist(), [code] * worlds)


def _particle_pattern(worlds, particles):
    """Particle blocks of every world: three blocks on the first diagonal coordinate, one on each other
    diagonal coordinate and both off-diagonal blocks of the first two particles."""
    local_rows = np.array([0, 0, 0, *range(1, particles), 0, 1])
    local_columns = np.array([0, 0, 0, *range(1, particles), 1, 0])
    rows = np.concatenate([local_rows + world * particles for world in range(worlds)])
    columns = np.concatenate([local_columns + world * particles for world in range(worlds)])
    return local_rows, local_columns, rows, columns


def test_particle_blocks_fail_by_world(test, device):
    """The particle-block reduction fails the world of a block that is not finite, or whose sum is not."""
    worlds, particles = 3, 2
    local_rows, local_columns, rows, columns = _particle_pattern(worlds, particles)
    blocks = len(local_rows)
    nonfinite = int(MonolithicLinearStatus.NONFINITE_CONTRIBUTION)
    for dtype, native in PRECISIONS:
        block = wp.mat33 if dtype == wp.float32 else wp.mat33d
        rng = np.random.default_rng(23)
        shape = (worlds, blocks, 3, 3)
        if device.is_cuda:
            # Values of very different sizes: the sum of three blocks depends on the order they are added in,
            # which the device reduction fixes by the blocks' own order.
            values = (rng.standard_normal(shape) * np.exp(rng.uniform(-8, 8, shape))).astype(native)
        else:
            # The CPU builder is Warp's own. Its sort leaves the order of the blocks of one coordinate open,
            # and that order follows the whole input: with values like those above a world's sum differs in
            # the last bit between a batch and the world alone (measured before this change as well). Small
            # integers sum exactly in any order.
            values = rng.integers(-8, 9, shape).astype(native)

        def triplets(rows, columns, blocks, count, block=block):
            return SimpleNamespace(
                rows=wp.array(rows.astype(np.int32), dtype=int, device=device),
                columns=wp.array(columns.astype(np.int32), dtype=int, device=device),
                values=wp.array(blocks, dtype=block, device=device),
                count=wp.full(1, len(rows), dtype=int, device=device),
                status=wp.zeros(count, dtype=int, device=device),
            )

        alone = []
        for world in range(worlds):
            owner = _FixedInternalBsrReduction(
                particles, local_rows, local_columns, device, use_cuda_graph=device.is_cuda, dtype=dtype
            )
            owner.build(triplets(local_rows, local_columns, values[world], 1))
            test.assertEqual(owner.status.numpy().tolist(), [0])
            test.assertEqual(owner.payload_bytes, sum(a.capacity for a in owner.buffers()))
            alone.append(_matrix_rows(owner.matrix, 0, particles, 0))
        owner = _FixedInternalBsrReduction(
            worlds * particles,
            rows,
            columns,
            device,
            use_cuda_graph=device.is_cuda,
            dtype=dtype,
            row_world=np.repeat(np.arange(worlds), particles),
            world_count=worlds,
        )
        test.assertEqual(owner.payload_bytes, sum(a.capacity for a in owner.buffers()))
        large = native(np.finfo(native).max / 1.5)
        inputs = triplets(rows, columns, values.reshape(-1, 3, 3), worlds)
        for place in (None, 0, 1, 2, None):
            for kind in ("nonfinite", "sum"):
                current = values.copy()
                if place is not None and kind == "nonfinite":
                    current[place, 3, 1, 1] = np.nan
                elif place is not None:
                    # Two of the three blocks of the first diagonal coordinate sum past the largest value.
                    current[place, 0, 0, 0] = current[place, 1, 0, 0] = large
                inputs.values.assign(current.reshape(-1, 3, 3))
                expected = [nonfinite if world == place else 0 for world in range(worlds)]
                # Twice from the same storage: the second build replays the captured graph on CUDA.
                for round_ in range(2):
                    inputs.status.zero_()
                    owner.build(inputs)
                    with test.subTest(dtype=native.__name__, place=place, kind=kind, round=round_):
                        test.assertEqual(owner.status.numpy().tolist(), expected)
                        test.assertEqual(inputs.status.numpy().tolist(), expected)
                        for world in range(worlds):
                            first, last = world * particles, (world + 1) * particles
                            if world == place:
                                test.assertFalse(_row_values(owner.matrix, first, last).any())
                            else:
                                test.assertEqual(_matrix_rows(owner.matrix, first, last, first), alone[world])
        if device.is_cuda:
            test.assertEqual(owner.graphs.captures["fixed_internal_bsr"], 1)
        # One status for all worlds: any failure is every world's and leaves an empty matrix.
        current = values.copy()
        current[1, 3, 1, 1] = np.nan
        single = triplets(rows, columns, current.reshape(-1, 3, 3), 1)
        for _ in range(2):
            single.status.zero_()
            owner.build(single)
            test.assertEqual(single.status.numpy().tolist(), [nonfinite])
            test.assertEqual(owner.status.numpy().tolist(), [nonfinite] * worlds)
            np.testing.assert_array_equal(owner.matrix.offsets.numpy(), 0)
        with test.assertRaisesRegex(ValueError, "row_world must name a world in 0..1 for each of the 6 rows"):
            _FixedInternalBsrReduction(
                worlds * particles,
                rows,
                columns,
                device,
                use_cuda_graph=False,
                dtype=dtype,
                row_world=np.repeat(np.arange(worlds), particles),
                world_count=2,
            )


def test_particle_blocks_in_the_workspace(test, device):
    """A particle block that fails in an assembly fails its world in every matrix of the workspace."""
    worlds, particles, rows = 3, 3, 15
    local_rows, local_columns, block_rows, block_columns = _particle_pattern(worlds, particles)
    blocks = len(local_rows)
    nonfinite = MonolithicLinearStatus.NONFINITE_CONTRIBUTION
    for dtype, native in PRECISIONS:
        rng = np.random.default_rng(57)
        # Small integers: the sum of a coordinate's blocks is exact in any order (see the reduction's test).
        values = rng.integers(1, 9, (worlds, blocks, 3, 3)).astype(native)
        large = native(np.finfo(native).max / 1.5)
        systems = [system(181 + world, rows, margin=0.2 + 0.1 * world) for world in range(worlds)]
        layout, single = _tet_worlds_layout(worlds, False), _tet_worlds_layout(1, False)
        for storage, build in (("legacy", workspace_of), ("fixed", fixed_workspace_of)):
            alone = []
            for world, each in enumerate(systems):
                workspace = build(
                    device,
                    [each],
                    dtype,
                    layout=single,
                    particles=particles,
                    internal=(local_rows, local_columns, values[world]),
                )
                alone.append(
                    (
                        _matrix_rows(workspace.k_global_scalar_bsr, 0, rows, 0),
                        _matrix_rows(workspace.ax_internal_bsr3, 0, particles, 0),
                    )
                )
            for place in range(worlds):
                for kind in ("nonfinite", "sum", "failed before"):
                    current = values.copy()
                    if kind == "nonfinite":
                        current[place, 3, 1, 1] = np.nan
                    elif kind == "sum":
                        current[place, 0, 0, 0] = current[place, 1, 0, 0] = large
                    workspace = build(
                        device,
                        systems,
                        dtype,
                        layout=layout,
                        particles=worlds * particles,
                        internal=(block_rows, block_columns, current.reshape(-1, 3, 3)),
                        # A producer that failed the world in the particle blocks before the assembly is finalized.
                        failed=[(place, nonfinite, "internal")] if kind == "failed before" else None,
                        require=False,
                    )
                    expected = tuple(nonfinite if world == place else SUCCESS for world in range(worlds))
                    with test.subTest(dtype=native.__name__, storage=storage, place=place, kind=kind):
                        test.assertEqual(workspace.assembly_statuses, expected)
                        test.assertTrue(workspace._valid)
                        scalar, internal = workspace.k_global_scalar_bsr, workspace.ax_internal_bsr3
                        for world in range(worlds):
                            first, last = world * rows, (world + 1) * rows
                            head, tail = world * particles, (world + 1) * particles
                            if world == place:
                                # The world keeps no value in either matrix.
                                test.assertFalse(_row_values(scalar, first, last).any())
                                test.assertFalse(_row_values(internal, head, tail).any())
                            else:
                                test.assertEqual(_matrix_rows(scalar, first, last, first), alone[world][0])
                                test.assertEqual(_matrix_rows(internal, head, tail, head), alone[world][1])


class TestMonolithicLinearMultiWorld(unittest.TestCase):
    pass


for function in (
    test_worlds_solve_as_alone,
    test_world_failures_stay_in_their_world,
    test_world_tolerances,
    test_world_groups,
    test_batch_summary,
    test_workspace_worlds,
    test_workspace_world_statuses,
    test_workspace_participation,
    test_workspace_particle_world,
    test_workspace_tets_in_every_world,
    test_tet_row_functions,
    test_materials_need_one_world,
    test_factor_kernels_by_world,
    test_error_words_by_world,
    test_fixed_bsr_worlds,
    test_fixed_workspace_worlds,
    test_coupling_entries_are_refused,
    test_assembly_failures_stay_in_their_world,
    test_appended_entries_fail_every_world,
    test_fixed_reduction_fails_by_world,
    test_dense_blocks_fail_by_world,
    test_particle_blocks_fail_by_world,
    test_particle_blocks_in_the_workspace,
):
    add_function_test(TestMonolithicLinearMultiWorld, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
