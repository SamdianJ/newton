# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Several tet bodies under the per-world evaluation: det F minima, residual groups and the contact producer."""

import gc
import unittest
from unittest.mock import patch

import numpy as np

from newton._src.solvers.monolithic import world_fields
from newton._src.solvers.monolithic.linear_types import MonolithicLinearLayout
from newton._src.solvers.monolithic.problem import _MonolithicProblem
from newton._src.solvers.monolithic.tet_precision import TetObjective
from newton.tests.test_monolithic_solver_step_control import _Reads
from newton.tests.test_monolithic_tet_multibody import DT, displacement, tet_actors, tet_builder, tet_solver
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


def test_several_tets_need_one_world(test, device):
    """The per-tet det F of several tets is kept for one world; several worlds are refused by name."""
    builder, _ = tet_builder(gravity=(0.0, 0.0, 0.0))
    model = builder.finalize(device=device)
    count = model.tet_count
    element_tet = np.repeat([0, 1], count // 2).astype(np.int32)
    options = {"material_model": "kim_stable_no_log", "mass_mode": "lumped", "element_tet": element_tet}
    objective = TetObjective(model, **options)
    test.assertEqual(objective.tet_min_det_f.shape, (2,))
    with test.assertRaisesRegex(ValueError, "Several tets require one world, got 2 worlds"):
        TetObjective(model, tet_world=element_tet, world_count=2, **options)
    # One tet per world is the multi-world form: no per-tet array is involved.
    worlds = TetObjective(
        model, tet_world=element_tet, world_count=2, material_model="kim_stable_no_log", mass_mode="lumped"
    )
    test.assertIsNone(worlds.tet_min_det_f)
    test.assertEqual(worlds.min_det_f.shape, (2,))


def test_tet_groups_by_world(test, device):
    """Tets are named within their world: one tet per world is "tet", several are numbered from 0 in each world."""
    solver = tet_solver(device, offsets=(0.0, 0.1), gravity=(0.0, 0.0, 0.0))
    layout = solver._layout
    names = [name for name, _, _ in layout.groups]
    test.assertEqual(names, ["global", "tet_0_x", "tet_1_x"])
    test.assertEqual(layout.world_groups, tuple((0, *group) for group in layout.groups))

    def tets(ranges, segments):
        rows = segments[-1]
        return MonolithicLinearLayout(
            0, rows // 3, tet_scalar_offset=0, actor_ranges=tuple(ranges), world_segments=tuple(segments)
        )

    # A tet without rows keeps its number, in the global groups and in its world's.
    empty = tets((("tet", 0, 6), ("tet", 6, 0), ("tet", 6, 9)), (0, 15))
    test.assertEqual([group[0] for group in empty.groups], ["global", "tet_0_x", "tet_2_x"])
    test.assertEqual(empty.world_groups, tuple((0, *group) for group in empty.groups))
    last = tets((("tet", 0, 6), ("tet", 6, 9), ("tet", 15, 0)), (0, 15))
    test.assertEqual([group[0] for group in last.groups], ["global", "tet_0_x", "tet_1_x"])
    test.assertEqual(last.world_groups, tuple((0, *group) for group in last.groups))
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
    test_several_tets_need_one_world,
    test_tet_groups_by_world,
    test_tet_contact_producer_is_single_world,
):
    add_function_test(TestSolverTetWorlds, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
