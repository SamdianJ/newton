# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Several tet bodies under the per-world evaluation: det F minima, residual groups and the contact producer."""

import gc
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import world_fields
from newton._src.solvers.monolithic.actors import ActorTable
from newton._src.solvers.monolithic.linear_types import MonolithicLinearLayout
from newton._src.solvers.monolithic.problem import _MonolithicProblem
from newton._src.solvers.monolithic.tet_precision import TetObjective
from newton.tests.test_monolithic_solver_step_control import _Reads
from newton.tests.test_monolithic_tet_multibody import (
    DT,
    displacement,
    make_solver,
    tet_actors,
    tet_builder,
    tet_solver,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _stretched(solver, factors):
    """Evaluate the trial state with tet k stretched along x by ``factors[k]``; return the reads it made."""
    state = solver.create_state(dt=DT)
    solver.step(state, state, solver.create_control(), dt=DT)
    start = solver._original.particle_q.numpy().astype(np.float64)
    dx = displacement(start)
    for actor, factor in zip(tet_actors(solver), factors, strict=True):
        ids = list(actor.particle_indices)
        dx[ids, 0] += (factor - 1.0) * (start[ids, 0] - start[ids, 0].min())
    solver._trial.particle_q.assign(start + dx)
    solver._displacement(solver._trial).assign(dx)
    with _Reads() as reads:
        solver._evaluate(solver._trial, DT)
    return reads


def test_per_tet_det_f_in_the_evaluation_read(test, device):
    """The smallest det F of each tet comes with the one read of an evaluation, and each world's is their minimum."""
    for precision in ("fp64", "fp32"):
        solver = tet_solver(device, offsets=(0.0, 0.1, 0.2), precision=precision, gravity=(0.0, 0.0, 0.0))
        test.assertEqual(len(tet_actors(solver)), 3)
        # The second tet is compressed most: the minimum is not that of the first or the last tet.
        reads = _stretched(solver, (1.2, 0.7, 0.9))
        per_tet = solver._tet.tet_min_det_f.numpy()
        with test.subTest(precision=precision):
            # One read for the evaluation, none for the tets (a read of their own at every evaluation before).
            test.assertEqual(reads.count("problem.py", "tet_precision.py", "producers.py"), 1, reads.sites)
            reported = solver._variational["per_tet_min_det_f"]
            test.assertEqual(reported, tuple(float(value) for value in per_tet))
            test.assertEqual(int(np.argmin(per_tet)), 1)
            test.assertLess(per_tet[1], 0.8)
            test.assertGreater(per_tet[0], 1.1)
            # The world's minimum is taken on the device from the tets and is exact.
            world = solver._tet.min_det_f.numpy()
            test.assertEqual(world.shape, (1,))
            test.assertEqual(world[0], per_tet.min())
            test.assertEqual(solver._metrics["min_det_f"], float(per_tet.min()))
        # One tet: no per-tet array, the same single read, and no per-tet entry.
        single = tet_solver(device, offsets=(0.0,), precision=precision, gravity=(0.0, 0.0, 0.0))
        reads = _stretched(single, (0.8,))
        with test.subTest(precision=precision, tets=1):
            test.assertIsNone(single._tet.tet_min_det_f)
            test.assertEqual(reads.count("problem.py", "tet_precision.py", "producers.py"), 1, reads.sites)
            test.assertNotIn("per_tet_min_det_f", single._variational)
            test.assertLess(single._metrics["min_det_f"], 0.9)


def test_inversion_of_one_tet_in_the_control_record(test, device):
    """An inverted tet among several fails the step as TET_INVERSION in the device record as in the Stats."""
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
    test.assertIs(stats.status, solver.Status.TET_INVERSION)
    test.assertRegex(stats.failure_reason, r"in tet 1 \(min det F -1")
    record = solver._control.read()
    test.assertEqual(record.shape, (1,))
    test.assertFalse(solver._control.failed)
    test.assertIs(solver._control.statuses[record["status"][0]], solver.Status.TET_INVERSION)
    test.assertFalse(bool(record["published"][0]))
    test.assertEqual(int(record["step_generation"][0]), stats.step_generation)
    # The failed evaluation published no det F to the Stats; the record holds what the Stats hold, and the tets'
    # own minima name the inverted one.
    np.testing.assert_array_equal(record["min_det_f"][0], np.float64(stats.min_det_f))
    per_tet = stats.variational["per_tet_min_det_f"]
    test.assertLess(per_tet[1], 0.0)
    test.assertGreater(per_tet[0], 0.9)


def test_several_tets_in_several_worlds(test, device):
    """Each (world, tet) keeps its smallest det F; a world's minimum is that of its own tets."""
    builder, _ = tet_builder(gravity=(0.0, 0.0, 0.0))
    model = builder.finalize(device=device)
    count = model.tet_count
    element_tet = np.repeat([0, 1], count // 2).astype(np.int32)
    options = {"material_model": "kim_stable_no_log", "mass_mode": "lumped"}
    objective = TetObjective(model, element_tet=element_tet, **options)
    test.assertEqual(objective.tet_min_det_f.shape, (2,))
    # One tet per world is the multi-world form of one tet: no per-tet array is involved.
    worlds = TetObjective(model, tet_world=element_tet, world_count=2, **options)
    test.assertIsNone(worlds.tet_min_det_f)
    test.assertEqual(worlds.min_det_f.shape, (2,))
    # A tet number whose elements lie in two worlds is refused.
    with test.assertRaisesRegex(ValueError, r"Tet 0 has elements in worlds \[0, 1\]; a tet lies in one world"):
        TetObjective(
            model, tet_world=element_tet, world_count=2, element_tet=np.zeros(count, dtype=np.int32), **options
        )
    # Three worlds of two tets: tets are numbered world by world.
    batch = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    batch.replicate(builder, 3)
    model = batch.finalize(device=device)
    table = ActorTable.from_model(model)
    test.assertEqual((table.world_count, table.tet_count, len(table.tets)), (3, 2, 6))
    tet_world = model.particle_world.numpy()[model.tet_indices.numpy()[:, 0]]
    with test.assertRaisesRegex(ValueError, "tet_world differs from Model.particle_world: element 0 is in world 2"):
        TetObjective(model, tet_world=tet_world[::-1].copy(), world_count=3, **options)
    # The tet scope of several worlds: every tet particle in a world, no element across two.
    several = {"tet_world": tet_world, "world_count": 3, "element_tet": table.element_tet, **options}
    labels, elements = model.particle_world.numpy().copy(), model.tet_indices.numpy().copy()
    outside = labels.copy()
    outside[elements[0, 0]] = -1
    model.particle_world.assign(outside)
    with test.assertRaisesRegex(ValueError, f"every tet particle must belong to a world: particle {elements[0, 0]} "):
        TetObjective(model, **several)
    model.particle_world.assign(labels)
    joined = elements.copy()
    joined[0, 3] = elements[-1, 3]
    model.tet_indices.assign(joined)
    with test.assertRaisesRegex(ValueError, r"Tet element 0 joins particles of worlds \[0, 2\]"):
        TetObjective(model, **several)
    model.tet_indices.assign(elements)
    start = model.particle_q.numpy().astype(np.float64)
    factors = (1.2, 0.9, 0.7, 1.1, 1.05, 0.8)
    for dtype in (wp.float64, wp.float32):
        objective = TetObjective(
            model,
            actor=table.tet_actor(),
            tet_world=tet_world,
            world_count=3,
            element_tet=table.element_tet,
            dtype=dtype,
            **options,
        )
        test.assertEqual(objective.tet_min_det_f.shape, (6,))
        test.assertEqual(objective._world_of_tet.numpy().tolist(), [0, 0, 1, 1, 2, 2])
        moved = start.copy()
        for actor, factor in zip(table.tets, factors, strict=True):
            ids = list(actor.particle_indices)
            moved[ids, 0] = start[ids, 0].min() + factor * (start[ids, 0] - start[ids, 0].min())
        vector = objective.vector
        xn = wp.array(start, dtype=vector, device=device)
        x = wp.array(moved, dtype=vector, device=device)
        vn = wp.zeros(model.particle_count, dtype=vector, device=device)
        forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        objective.evaluate(x, xn, vn, forces, model.gravity, dt=DT)
        per_tet, per_world = objective.tet_min_det_f.numpy(), objective.min_det_f.numpy()
        with test.subTest(dtype=dtype.__name__):
            np.testing.assert_allclose(per_tet, factors, rtol=1e-5)
            # The minimum of a world is taken from its own two tets and is exact.
            np.testing.assert_array_equal(per_world, per_tet.reshape(3, 2).min(axis=1))


def test_tet_groups_by_world(test, device):
    """Tets are named within their world: one tet per world is "tet", several are numbered from 0 in each world."""
    solver = tet_solver(device, offsets=(0.0, 0.1), gravity=(0.0, 0.0, 0.0))
    layout = solver._layout
    names = [name for name, _, _ in layout.groups]
    test.assertEqual(names, ["global", "tet_0_x", "tet_1_x"])
    test.assertEqual(layout.world_groups, tuple((0, *group) for group in layout.groups))

    def tets(ranges, segments, **others):
        """A layout of the given actor ranges; its tet rows are the rows of the tet particles."""
        return MonolithicLinearLayout(
            sum(count for kind, _, count in ranges if kind == "articulation"),
            sum(count for kind, _, count in ranges if kind == "tet") // 3,
            tet_scalar_offset=min(start for kind, start, _ in ranges if kind == "tet"),
            actor_ranges=tuple(ranges),
            world_segments=tuple(segments),
            **others,
        )

    # A tet without rows keeps its number, in the global groups and in its world's.
    empty = tets((("tet", 0, 6), ("tet", 6, 0), ("tet", 6, 9)), (0, 15))
    test.assertEqual([group[0] for group in empty.groups], ["global", "tet_0_x", "tet_2_x"])
    test.assertEqual(empty.world_groups, tuple((0, *group) for group in empty.groups))
    last = tets((("tet", 0, 6), ("tet", 6, 9), ("tet", 15, 0)), (0, 15))
    test.assertEqual([group[0] for group in last.groups], ["global", "tet_0_x", "tet_1_x"])
    test.assertEqual(last.world_groups, tuple((0, *group) for group in last.groups))
    # One world, other shapes: the first tet without rows; tets after a tree and a rigid body; a tet without
    # rows standing where the next actor starts.
    for ranges, others, expected in (
        ((("tet", 0, 0), ("tet", 0, 6), ("tet", 6, 9)), {}, ["global", "tet_1_x", "tet_2_x"]),
        (
            (("articulation", 0, 3), ("rigid", 3, 6), ("tet", 9, 6), ("tet", 15, 6)),
            {"rigid_ranges": ((0, 3),)},
            ["global", "articulation", "rigid_0_t", "rigid_0_r", "tet_0_x", "tet_1_x"],
        ),
        (
            (("tet", 0, 6), ("tet", 6, 0), ("cloth", 6, 9)),
            {"material_ranges": (("cloth", 0, 6, 9, 0),)},
            ["global", "tet_0_x", "cloth_0_x"],
        ),
        ((("tet", 0, 6), ("tet", 6, 0)), {}, ["global", "tet_0_x"]),
    ):
        layout = tets(ranges, (0, ranges[-1][1] + ranges[-1][2]), **others)
        with test.subTest(ranges=ranges):
            test.assertEqual([group[0] for group in layout.groups], expected)
            test.assertEqual(layout.world_groups, tuple((0, *group) for group in layout.groups))
    # Two worlds of two tets each: every world numbers its own tets.
    pairs = tets((("tet", 0, 6), ("tet", 6, 6), ("tet", 12, 6), ("tet", 18, 6)), (0, 12, 24))
    test.assertEqual(
        pairs.world_groups,
        (
            (0, "global", 0, 12),
            (0, "tet_0_x", 0, 6),
            (0, "tet_1_x", 6, 6),
            (1, "global", 12, 12),
            (1, "tet_0_x", 12, 6),
            (1, "tet_1_x", 18, 6),
        ),
    )
    # Two worlds of one tet each are two single-tet worlds, though the Model holds two tets.
    singles = tets((("tet", 0, 6), ("tet", 6, 6)), (0, 6, 12))
    test.assertEqual(
        singles.world_groups, ((0, "global", 0, 6), (0, "tet", 0, 6), (1, "global", 6, 6), (1, "tet", 6, 6))
    )
    test.assertEqual([group[0] for group in singles.groups], ["global", "tet_0_x", "tet_1_x"])
    # Several worlds with a tet without rows. Inside a world's rows, or at the end of the layout, its world is
    # known and it keeps its number there.
    inside = tets((("tet", 0, 6), ("tet", 6, 0), ("tet", 6, 6), ("tet", 12, 6), ("tet", 18, 6)), (0, 12, 24))
    test.assertEqual(
        [(world, name) for world, name, _, _ in inside.world_groups],
        [(0, "global"), (0, "tet_0_x"), (0, "tet_2_x"), (1, "global"), (1, "tet_0_x"), (1, "tet_1_x")],
    )
    trailing = tets((("tet", 0, 6), ("tet", 6, 6), ("tet", 12, 0)), (0, 6, 12))
    test.assertEqual(
        [(world, name) for world, name, _, _ in trailing.world_groups],
        [(0, "global"), (0, "tet"), (1, "global"), (1, "tet_0_x")],
    )
    # Where two worlds meet, the rows do not say which world it is in: each world alone would call its tets
    # "tet_0_x", and guessing would call them "tet" and "tet_1_x". The table is refused, naming the actor.
    meeting = tets((("tet", 0, 6), ("tet", 6, 0), ("tet", 6, 6), ("tet", 12, 0)), (0, 6, 12))
    with test.assertRaisesRegex(ValueError, "Actor 1 is a tet without rows at row 6, where two worlds meet"):
        _ = meeting.world_groups
    test.assertEqual([group[0] for group in meeting.groups], ["global", "tet_0_x", "tet_2_x"])


def test_tet_contact_producer_is_single_world(test, device):
    """The tet contact producer is not laid out by world, and a batch names it when it rejects it."""
    if device.is_cuda:
        test.skipTest("Host construction checks; covered on CPU")
    from newton.tests.test_monolithic_contact_tet import CONFIG, cubes, make_solver, tet_model  # noqa: PLC0415

    model, _ranges, _cables, _cloths = tet_model(device, cubes())
    run = make_solver(model, tet_contact=CONFIG)
    single = {producer.name: producer.single_world for producer in run._producers}
    test.assertEqual(single.get("tet_contact"), True, single)
    batch = world_fields.WorldPartition(2, device=device)
    with patch.object(run._states, "worlds", batch):
        with test.assertRaisesRegex(ValueError, "Producers that support one world only: .*tet_contact"):
            _MonolithicProblem(run)
    del run
    gc.collect()


class TestSolverTetWorlds(unittest.TestCase):
    pass


for function in (
    test_per_tet_det_f_in_the_evaluation_read,
    test_inversion_of_one_tet_in_the_control_record,
    test_several_tets_in_several_worlds,
    test_tet_groups_by_world,
    test_tet_contact_producer_is_single_world,
):
    add_function_test(TestSolverTetWorlds, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
