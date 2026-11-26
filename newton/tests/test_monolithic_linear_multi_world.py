# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that a PCG plan of several worlds solves every world as that world's plan alone does."""

import dataclasses
import unittest

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import bsr, preconditioner
from newton._src.solvers.monolithic import pcg_production as impl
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


def solve(plan, graph, *, tolerances=None):
    """Solve once and return every world's result with its solution and published output."""
    if tolerances is not None:
        plan.absolute_tolerance.assign(np.asarray(tolerances, dtype=np.float32))
    plan.set_solve_parameters(regularization=0.0, zero_initial_guess=True)
    if graph:
        if plan.graph is None:
            plan.capture()
        plan.replay()
    else:
        plan.enqueue_solve()
    results = plan.collect_results()
    rows = plan.n // plan.world_count
    return results, plan.y.numpy().reshape(-1, rows).copy(), plan.delta.numpy().reshape(-1, rows).copy()


def same_result(a, b):
    """Equality of two world results, with a NaN ratio equal to a NaN ratio."""
    for name, left in dataclasses.asdict(a).items():
        right = getattr(b, name)
        if not np.array_equal(np.asarray(left), np.asarray(right), equal_nan=isinstance(left, tuple)):
            return f"{name}: {left} != {right}"
    return None


def assert_world(test, batch, world, alone, label):
    """World ``world`` of a batch solve is, bit for bit, the solve of that world alone."""
    results, y, delta = batch
    (single,), single_y, single_delta = alone
    test.assertIsNone(same_result(results[world], single), label)
    test.assertEqual(y[world].tobytes(), single_y[0].tobytes(), label)
    test.assertEqual(delta[world].tobytes(), single_delta[0].tobytes(), label)


def modes(device):
    """Direct execution everywhere; the captured graph, with its conditional batches, on CUDA."""
    return (False, True) if device.is_cuda else (False,)


CONFIG = impl.MaskedPcgConfig(maximum_iterations=60, true_residual_interval=5, linear_tolerance=1e-6)
# A loose relative tolerance checked at every slot, so that a tighter limit shows in the iteration count.
LOOSE = dataclasses.replace(CONFIG, linear_tolerance=1e-2, true_residual_interval=1)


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
        for rows in (14, 303):
            systems = mixed_systems(rows)
            for graph in modes(device):
                alone = [solve(plan_of(device, [each], dtype, CONFIG), graph) for each in systems]
                label = {"dtype": native.__name__, "rows": rows, "graph": graph}
                with test.subTest(**label, check="fixture"):
                    # The worlds stop at different checkpoints, so later slots run with worlds frozen.
                    slots = {result.iteration_slots if graph else result.last_true_slot for (result,), _, _ in alone}
                    test.assertGreater(len(slots), 1 if rows == 14 else 2, slots)
                    test.assertEqual({result.status for (result,), _, _ in alone}, {STATUS.SUCCESS})
                    test.assertEqual(alone[2][0][0].iterations, 0)
                    for (matrix, rhs), (_, y, delta) in zip(systems, alone, strict=True):
                        np.testing.assert_allclose(y[0], np.linalg.solve(matrix, rhs), rtol=2e-3, atol=1e-4)
                        test.assertEqual(delta[0].tobytes(), y[0].tobytes())
                # Batches of two and five worlds, in two orders each: a world's position and its
                # neighbours do not enter its result.
                for order in ((0, 1), (1, 0), (3, 4), (0, 1, 2, 3, 4), (4, 2, 0, 3, 1)):
                    batch = solve(plan_of(device, [systems[k] for k in order], dtype, CONFIG), graph)
                    for world, k in enumerate(order):
                        with test.subTest(**label, order=order, world=world):
                            assert_world(test, batch, world, alone[k], (order, world))
                # A second solve on the same plan and graph resets every world.
                plan = plan_of(device, systems, dtype, CONFIG)
                first = solve(plan, graph)
                plan.delta.fill_(SENTINEL)
                second = solve(plan, graph)
                with test.subTest(**label, check="repeat"):
                    for world in range(len(systems)):
                        assert_world(test, second, world, alone[world], world)
                        test.assertIsNone(same_result(first[0][world], second[0][world]))


def test_world_failures_stay_in_their_world(test, device):
    """A world that fails, by curvature, a nonfinite value or its budget, leaves the other worlds as they are alone."""
    rows = 303
    for dtype, native in PRECISIONS:
        # The first and the last are easy enough for the short budget of the last case.
        clean = [system(21, rows, margin=2.0), system(22, rows, margin=0.05), system(23, rows, margin=4.0)]
        positive = clean[1][0]
        poisoned = positive.copy()
        poisoned[150, 151] = np.nan
        cases = {
            # The matrix is negative definite; the actor factors stay those of its positive part.
            "curvature": ((-positive, clean[1][1]), CONFIG, STATUS.NON_POSITIVE_CURVATURE),
            "nonfinite": ((poisoned, clean[1][1]), CONFIG, STATUS.NONFINITE_ITERATION),
            # A budget the hard world cannot meet and the easy worlds can.
            "budget": (
                system(24, rows, margin=1e-5, scale=50.0),
                dataclasses.replace(CONFIG, maximum_iterations=15),
                STATUS.MAX_ITERATIONS,
            ),
        }
        for name, (bad, config, status) in cases.items():
            factors = None if name == "budget" else positive
            for graph in modes(device):
                label = {"dtype": native.__name__, "case": name, "graph": graph}
                alone_bad = solve(
                    plan_of(device, [bad], dtype, config, factors=None if factors is None else [factors]), graph
                )
                alone = [solve(plan_of(device, [each], dtype, config), graph) for each in clean]
                with test.subTest(**label, check="fixture"):
                    test.assertIs(alone_bad[0][0].status, status)
                    test.assertFalse(alone_bad[0][0].output_valid)
                    np.testing.assert_array_equal(alone_bad[2], SENTINEL)
                    test.assertEqual({result.status for (result,), _, _ in alone}, {STATUS.SUCCESS})
                # The failing world first, in the middle and last.
                for place in range(3):
                    order = [clean[0], clean[2]]
                    order.insert(place, bad)
                    sources = None
                    if factors is not None:
                        sources = [each[0] for each in order]
                        sources[place] = factors
                    batch = solve(plan_of(device, order, dtype, config, factors=sources), graph)
                    others = iter((alone[0], alone[2]))
                    for world in range(3):
                        with test.subTest(**label, place=place, world=world):
                            assert_world(test, batch, world, alone_bad if world == place else next(others), world)
                    with test.subTest(**label, place=place, check="output"):
                        results, _, delta = batch
                        test.assertEqual([result.output_valid for result in results], [w != place for w in range(3)])
                        np.testing.assert_array_equal(delta[place], SENTINEL)
                        test.assertFalse((np.delete(delta, place, axis=0) == SENTINEL).any())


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
                test.assertGreater(strict[1][0][0].iterations, 0)
                test.assertEqual(loose[0][0].iterations, 0)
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
                test.assertIs(limited[0][0].status, STATUS.SUCCESS)
                test.assertGreater(limited[0][0].iterations, relaxed[2][0][0].iterations)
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
    solve_results, _, _ = solve(plan, False)
    test.assertEqual(len(solve_results), 2)
    plan.set_solve_parameters(regularization=0.0)
    plan.enqueue_solve()
    with test.assertRaisesRegex(ValueError, "A plan of 2 worlds has one result per world"):
        plan.collect_result()
    test.assertEqual(len(plan.collect_results()), 2)


def test_batch_summary(test, device):
    """The one result a batch reports to single-result callers is decided by any world that did not succeed."""
    plan = plan_of(device, [system(51, 14), system(52, 14, zero_rhs=True)], wp.float64, CONFIG)
    (first, second), _, _ = solve(plan, False)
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
WORKSPACE_ROWS = 12  # Two rigid actors per world.
WORKSPACE_CONFIG = MonolithicPcgConfig(60, 5, 1e-6, 1e-12, 1e-12, 1e-12, linear_absolute_tolerance=0.0)


def workspace_of(device, systems, dtype):
    """Assemble the block-diagonal system of the given worlds in a linear workspace."""
    native = np.float32 if dtype == wp.float32 else np.float64
    worlds, rows = len(systems), len(systems[0][1])
    entries = [
        (world * rows + i, world * rows + j, matrix[i, j])
        for world, (matrix, _) in enumerate(systems)
        for i in range(rows)
        for j in range(rows)
        if matrix[i, j] != 0.0
    ]
    workspace = MonolithicLinearWorkspace(
        layout_of(worlds, rows),
        MonolithicLinearCapacities(len(entries) + 8, 1, 0, 80, 82),
        wp.zeros(0, dtype=int, device=device),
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
    status = workspace.finalize_assembly(generation=GENERATION).status
    if status != MonolithicLinearStatus.SUCCESS:
        raise AssertionError(f"The fixture did not assemble: {status}")
    return workspace


def prepare(workspace):
    """Scale and factor; return the two summary statuses and every world's status after each."""
    n = workspace.layout.scalar_dof_count
    dynamic = wp.ones(n, dtype=workspace.dtype, device=workspace.device)
    scaling = workspace.build_scaling(dynamic, epsilon_d=1e-8, generation=GENERATION)
    scaled = workspace.world_statuses
    if scaling != MonolithicLinearStatus.SUCCESS:
        return (scaling, None), (scaled, None)
    factor = workspace.factor_actor_preconditioner(generation=GENERATION, pivot_tolerance=0.0)
    return (scaling, factor), (scaled, workspace.world_statuses)


def world_arrays(workspace):
    """Per world: the row scaling and the rigid factors."""
    worlds = workspace.layout.world_count
    scale = workspace.scale.numpy().reshape(worlds, -1)
    factors = workspace._rigid_cholesky.numpy().reshape(worlds, -1)
    return scale, factors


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
            test.assertEqual(prepare(workspace)[0], (MonolithicLinearStatus.SUCCESS,) * 2)
            alone.append((workspace, *world_arrays(workspace), *solve_workspace(workspace, [each], native)))
        for order in ((0, 1), (1, 0), (0, 1, 2, 3), (3, 1, 2, 0)):
            batch = workspace_of(device, [systems[k] for k in order], dtype)
            statuses, worlds = prepare(batch)
            label = {"dtype": native.__name__, "order": order}
            with test.subTest(**label, check="statuses"):
                test.assertEqual(statuses, (MonolithicLinearStatus.SUCCESS,) * 2)
                test.assertEqual(worlds, ((MonolithicLinearStatus.SUCCESS,) * len(order),) * 2)
            scale, factors = world_arrays(batch)
            result, y, delta = solve_workspace(batch, [systems[k] for k in order], native)
            test.assertEqual(len(result.world_results), len(order))
            for world, k in enumerate(order):
                _, single_scale, single_factors, single, single_y, single_delta = alone[k]
                with test.subTest(**label, world=world):
                    test.assertEqual(scale[world].tobytes(), single_scale[0].tobytes())
                    test.assertEqual(factors[world].tobytes(), single_factors[0].tobytes())
                    test.assertIsNone(same_result(result.world_results[world], alone[k][0]._last_masked_pcg_result))
                    test.assertEqual(y[world].tobytes(), single_y[0].tobytes())
                    test.assertEqual(delta[world].tobytes(), single_delta[0].tobytes())
                    test.assertEqual(single.world_results, ())
            with test.subTest(**label, check="summary"):
                # The single result of the batch: every world succeeded; counts are the largest.
                test.assertIs(result.status, MonolithicLinearStatus.SUCCESS)
                test.assertTrue(result.output_valid)
                test.assertEqual(result.iterations, max(alone[k][3].iterations for k in order))
                if 2 in order:
                    # The world with a zero right-hand side stops at once; the others iterate.
                    test.assertGreater(len({alone[k][3].iterations for k in order}), 1)


def solve_workspace(workspace, systems, native):
    """Solve the assembled worlds; return the result with every world's solution and published output."""
    n = workspace.layout.scalar_dof_count
    scale = workspace.scale.numpy()
    rhs = np.concatenate([rhs for _, rhs in systems]).astype(native) * scale
    y = wp.zeros(n, dtype=workspace.dtype, device=workspace.device)
    delta = wp.full(n, SENTINEL, dtype=workspace.dtype, device=workspace.device)
    result = workspace.solve_pcg(
        wp.array(rhs.astype(native), dtype=workspace.dtype, device=workspace.device),
        y,
        generation=GENERATION,
        warm_start=MonolithicPcgWarmStart.ZERO,
        config=WORKSPACE_CONFIG,
        delta=delta,
    )
    worlds = workspace.layout.world_count
    return result, y.numpy().reshape(worlds, -1).copy(), delta.numpy().reshape(worlds, -1).copy()


def test_workspace_world_statuses(test, device):
    """A world whose rows cannot be scaled or whose block cannot be factored fails alone, with its own code."""
    rows = WORKSPACE_ROWS
    for dtype, native in PRECISIONS:
        clean = [system(71, rows, margin=0.3), system(72, rows, margin=0.1), system(73, rows, margin=0.2)]
        negative = clean[1][0].copy()
        negative[4, 4] = -1.0
        indefinite = clean[1][0].copy()
        # A positive diagonal whose second rigid block has no Cholesky factor.
        indefinite[6, 7] = indefinite[7, 6] = 10.0 * np.sqrt(indefinite[6, 6] * indefinite[7, 7])
        cases = {
            "diagonal": (negative, 0, MonolithicLinearStatus.INVALID_DIAGONAL),
            "pivot": (indefinite, 1, MonolithicLinearStatus.NON_POSITIVE_PIVOT),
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
                expected = [MonolithicLinearStatus.SUCCESS] * 3
                expected[place] = code
                with test.subTest(**label, place=place):
                    # The summary is the failing world's code wherever it stands; the others succeed.
                    test.assertIs(statuses[stage], code)
                    test.assertEqual(worlds[stage], tuple(expected))
                    if stage:
                        test.assertEqual(worlds[0], (MonolithicLinearStatus.SUCCESS,) * 3)
                    scale, factors = world_arrays(batch)
                    others = iter((references[0], references[2]))
                    for world in range(3):
                        if world == place:
                            continue
                        single_scale, single_factors = next(others)
                        test.assertEqual(scale[world].tobytes(), single_scale[0].tobytes(), world)
                        if stage:
                            test.assertEqual(factors[world].tobytes(), single_factors[0].tobytes(), world)


def test_factor_kernels_by_world(test, device):
    """The tree, particle and mixed-scaling kernels report a failure to the world of the failing block or row."""
    for dtype, native in PRECISIONS:
        good, bad = np.array([[4.0, 1.0], [1.0, 3.0]]), np.array([[1.0, 2.0], [2.0, 1.0]])
        row_world = wp.array(np.repeat([2, 0, 1], 2).astype(np.int32), device=device)
        for failing, code in ((bad, 12), (np.full((2, 2), np.nan), 16)):
            # Three trees of two rows each, in worlds 2, 0 and 1; the last tree fails.
            blocks = wp.array(
                np.array([[0, 2, 0], [2, 2, 4], [4, 2, 8]], dtype=np.int32), dtype=wp.vec3i, device=device
            )
            matrix = wp.array(
                np.concatenate([good, good, failing]).reshape(-1).astype(native), dtype=dtype, device=device
            )
            status = wp.zeros(3, dtype=int, device=device)
            wp.launch(
                preconditioner._factor_monolithic_q_cholesky,
                3,
                [matrix, wp.zeros_like(matrix), blocks, dtype(0.0), status, row_world],
                device=device,
            )
            with test.subTest(dtype=native.__name__, kernel="tree", code=code):
                np.testing.assert_array_equal(status.numpy(), [0, code, 0])
        matrix_type = wp.mat33 if dtype == wp.float32 else wp.mat33d
        spd = np.diag([2.0, 3.0, 4.0])
        particles = np.array([spd, -spd, spd, spd]).astype(native)
        status = wp.zeros(3, dtype=int, device=device)
        # Rows 3 to 14 hold four particles; worlds 1, 2, 2 and 0.
        particle_world = wp.array(np.r_[[0, 0, 0], np.repeat([1, 2, 2, 0], 3)].astype(np.int32), device=device)
        wp.launch(
            preconditioner._factor_monolithic_x_cholesky,
            4,
            [
                wp.array(particles, dtype=matrix_type, device=device),
                wp.zeros(4, dtype=matrix_type, device=device),
                dtype(0.0),
                status,
                3,
                particle_world,
            ],
            device=device,
        )
        with test.subTest(dtype=native.__name__, kernel="particle"):
            np.testing.assert_array_equal(status.numpy(), [0, 0, 12])
        # Mixed scaling: one coordinate-scaled row with a zero scale in world 0, one bad diagonal in world 2.
        n = 6
        arrays = {
            "matrix": np.array([1.0, 2.0, 3.0, 4.0, -5.0, 6.0]),
            "dynamic": np.ones(n),
            "coordinate": np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
        }
        device_arrays = {k: wp.array(v.astype(native), dtype=dtype, device=device) for k, v in arrays.items()}
        outputs = [wp.zeros(n, dtype=dtype, device=device) for _ in range(3)]
        status = wp.zeros(3, dtype=int, device=device)
        wp.launch(
            bsr._build_mixed_scaling,
            n,
            [
                device_arrays["matrix"],
                device_arrays["dynamic"],
                device_arrays["coordinate"],
                wp.array(np.array([0, 1, 0, 0, 0, 0], dtype=np.int32), device=device),
                dtype(1e-8),
                *outputs,
                wp.zeros(1, dtype=int, device=device),
                status,
                wp.array(np.repeat([0, 1, 2], 2).astype(np.int32), device=device),
            ],
            device=device,
        )
        with test.subTest(dtype=native.__name__, kernel="mixed scaling"):
            np.testing.assert_array_equal(status.numpy(), [10, 0, 10])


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
    test_factor_kernels_by_world,
):
    add_function_test(TestMonolithicLinearMultiWorld, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
