# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep an accepted trial's evaluation as the next iterate's, exactly as evaluating the state again."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import contact_pipeline
from newton._src.solvers.monolithic.cloth import ClothObjective
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton._src.solvers.monolithic.trial_reuse import _TrialReuse
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_contact_friction_reversal import pressed_sheets
from newton.tests.test_monolithic_contact_lazy_force import DT, layers
from newton.tests.test_monolithic_material_state import scene, snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices


def settled(device, precision, steps=8, *, body=False):
    """The falling sheets of ``layers`` in contact with each other and the ground, in several shape contact batches;
    ``body`` lands a free box on them."""
    with patch.object(contact_pipeline, "CONTACT_BATCH_CAPACITY", 5):
        solver, state = layers(device, precision, body=body, speed=2.0)
    for _ in range(steps):
        solver.step(state, state, solver.create_control(), dt=DT)
        assert solver.last_stats.converged, solver.last_stats.failure_reason
    return solver


def evaluation(solver):
    """Everything an evaluation of the accepted iterate leaves for the assembly, the assessment and the publication."""
    values = {
        "residual": solver._complete_r.numpy(),
        "magnitude": solver._complete_a.numpy(),
        "raw": solver._cloth_batch.raw.numpy(),
        "shell": solver._cloth_batch.objective.tangent.numpy(),
        "rigid": solver._rigid.tangent.numpy(),
        "iterate_steps": solver._cloth_contact.iterate_steps.numpy(),
        "previous_steps": solver._cloth_contact.previous_steps.numpy(),
        "summary": solver._cloth_contact.summary.numpy(),
        "slips": solver._contact._batch.slip_history.iterate.numpy(),
        "previous_slips": solver._contact._batch.slip_history.previous.numpy(),
    }
    for name, contact in (("shape", solver._contact), ("cloth", solver._cloth_contact)):
        records = contact.pool.records
        counts = {
            key: int(getattr(records, key).numpy()[0]) for key in ("count", "support_count", "triplet_count", "used")
        }
        values.update({f"{name}.{key}": value for key, value in counts.items()})
        for key, count in (
            ("identities", "count"),
            ("source_slots", "count"),
            ("r_rows", "support_count"),
            ("r_values", "support_count"),
            ("triplet_rows", "triplet_count"),
            ("triplet_values", "triplet_count"),
        ):
            values[f"{name}.{key}"] = getattr(records, key).numpy()[: counts[count]]
        values[f"{name}.accepted"] = records.accepted.numpy()
        values[f"{name}.energy"] = contact.pool.energy.result.numpy()
        values[f"{name}.force"] = contact.pool.force.result.numpy()
    return {key: np.array(value) for key, value in values.items()}


def accept_trial(solver, *, missed=lambda: None, change=lambda: None, refreshed=lambda: None, move=0.0):
    """Do what the Newton loop does with one accepted trial. ``missed`` changes the candidates of the trial, ``change``
    runs between the trial and its acceptance, ``refreshed`` after the refresh. Returns the iterate's evaluation and
    whether the trial's was kept."""
    problem = solver._problem
    problem.refresh()
    missed()
    problem.evaluate_accepted(DT)
    solver._delta.fill_(move)
    problem.candidate(1.0, DT)
    assert problem.evaluate_trial(DT) is not None, solver._variational["trials"][-1]
    change()
    problem.accept()
    problem.refresh()
    refreshed()
    with patch.object(problem, "evaluate", wraps=problem.evaluate) as evaluate:
        energy, _, absolute = problem.evaluate_accepted(DT)
    return (energy, absolute, problem.meets_physical_bound), not evaluate.called


def active_slots(contact):
    """The candidate slots that carry a contact of the last evaluation."""
    records = contact.pool.records
    return records.source_slots.numpy()[: int(records.count.numpy()[0])]


def drop_pair(contact, active):
    """Take one candidate pair, with (``active``) or without a contact in the last evaluation, out of the query."""
    pool = contact.pool
    count, pairs = int(pool.candidates.count.numpy()[0]), contact.pairs.numpy()
    nodes = contact.nodes.size
    identities = pairs[:count, 0].astype(np.int64) * nodes + pairs[:count, 1]
    carried = pool.records.identities.numpy()[: int(pool.records.count.numpy()[0])].astype(np.int64)
    slot = int(np.flatnonzero(np.isin(identities, carried) == active)[0])
    pairs[slot : count - 1] = pairs[slot + 1 : count]
    contact.pairs.assign(pairs)
    pool.candidates.count.fill_(count - 1)
    contact._candidate_count = count - 1


def drop_sample(contact, active):
    """``drop_pair`` for the shape contact's spatial query."""
    selection, records = contact._spatial, contact.pool.records
    modes = np.array(selection.mode_counts)
    ids, count = selection.identities.numpy(), int(modes.sum())
    carried = records.identities.numpy()[: int(records.count.numpy()[0])]
    slot = int(np.flatnonzero(np.isin(ids[:count], carried) == active)[0])
    ids[slot : count - 1] = ids[slot + 1 : count]
    selection.identities.assign(ids)
    selection.count.fill_(count - 1)
    modes[np.searchsorted(np.cumsum(modes), slot, side="right")] -= 1
    selection.mode_counts = tuple(int(n) for n in modes)


def check_equal(test, first, second, message=""):
    test.assertEqual(set(first), set(second))
    for name, value in first.items():
        np.testing.assert_array_equal(value, second[name], err_msg=f"{message} {name}")


def test_kept_trial_is_the_evaluation_of_its_state(test, device, precision):
    """After the refresh the kept trial equals an evaluation of the iterate bit for bit: residual, tangents, records
    with their candidate slots, friction history, forces and load summary."""
    for body in (False, True):
        with test.subTest(body=body):
            solver = settled(device, precision, body=body)
            test.assertGreater(len(solver._contact._spatial.mode_counts), 0)
            test.assertGreater(sum(solver._contact._spatial.mode_counts), 5)
            generations = [c.evaluation_generation for c in (solver._contact, solver._cloth_contact)]

            def poison(solver=solver):
                # The friction history of the iterate is rewritten for every refreshed candidate, idle ones too.
                solver._contact._batch.slip_history.iterate.fill_(7.0)
                solver._cloth_contact.iterate_steps.fill_(7.0)

            result, kept = accept_trial(solver, move=1e-7, refreshed=poison)
            test.assertTrue(kept)
            reused = evaluation(solver)
            test.assertGreater(reused["shape.count"], 0)
            test.assertGreater(reused["cloth.count"], 0)
            if body:
                test.assertTrue(np.isin(reused["shape.r_rows"], solver._rigid.rows_numpy).any())
            for contact, before in zip((solver._contact, solver._cloth_contact), generations, strict=True):
                # The iterate, the trial and the iterate that kept it.
                test.assertEqual(contact.evaluation_generation, before + 3)
            diagnostics = dict(solver._variational["contact_pool"])
            test.assertTrue((reused["slips"] != 7.0).any())
            poison()
            energy, _, absolute = solver._problem.evaluate(solver._accepted, DT, build_tangent=True)
            test.assertEqual(result, (energy, absolute, solver._problem.meets_physical_bound))
            check_equal(test, reused, evaluation(solver), precision)
            fresh = solver._variational["contact_pool"]
            for name in ("evaluation_generation", "admission_generation"):
                test.assertEqual(diagnostics.pop(name) + 1, fresh.pop(name))
            test.assertEqual(diagnostics, fresh)


def test_changed_contacts_are_evaluated(test, device):
    """A contact the refresh brings in or takes away sends the iterate to a full evaluation, which sees it; a change
    among the candidates that contribute nothing does not."""
    for precision in ("fp32", "fp64"):
        solver = settled(device, precision)
        shape, cloth = solver._contact, solver._cloth_contact
        solver._problem.refresh()
        solver._problem.evaluate(solver._accepted, DT, build_tangent=True)
        counts = [int(contact.pool.records.count.numpy()[0]) for contact in (shape, cloth)]
        for name, options, expected, change in (
            # The trial misses a contact of its state, and the refresh finds it.
            ("shape contact appears", {"missed": lambda: drop_sample(shape, True)}, False, (0, 0)),  # noqa: B023
            ("cloth contact appears", {"missed": lambda: drop_pair(cloth, True)}, False, (0, 0)),  # noqa: B023
            ("shape contact disappears", {"refreshed": lambda: drop_sample(shape, True)}, False, (1, 0)),  # noqa: B023
            ("cloth contact disappears", {"refreshed": lambda: drop_pair(cloth, True)}, False, (0, 1)),  # noqa: B023
            ("idle sample disappears", {"refreshed": lambda: drop_sample(shape, False)}, True, (0, 0)),  # noqa: B023
            ("idle candidate disappears", {"refreshed": lambda: drop_pair(cloth, False)}, True, (0, 0)),  # noqa: B023
        ):
            with test.subTest(precision=precision, name=name):
                result, kept = accept_trial(solver, **options)
                test.assertEqual(kept, expected)
                values = evaluation(solver)
                test.assertEqual((counts[0] - values["shape.count"], counts[1] - values["cloth.count"]), change)
                energy, _, absolute = solver._problem.evaluate(solver._accepted, DT, build_tangent=True)
                test.assertEqual(result[:2], (energy, absolute))
                check_equal(test, values, evaluation(solver), name)
        # The records of an evaluation that kept nothing name no slot of an earlier one.
        slots = active_slots(cloth)
        np.testing.assert_array_equal(np.flatnonzero(cloth.pool.records.accepted.numpy()), np.sort(slots))


def test_refused_evaluations(test, device):
    """An overflow of the refreshed query fails the step as before; an evaluation, a refresh or another state after
    the trial and a failed trial tangent lead to a full evaluation. A dropped spatial candidate still fails the
    step."""
    solver = settled(device, "fp32")
    problem, shape, cloth = solver._problem, solver._contact, solver._cloth_contact
    with test.assertRaisesRegex(_StepFailure, "Incomplete cloth contact evaluation"):
        accept_trial(solver, refreshed=lambda: cloth.pool.candidates.overflow.fill_(3))
    for name, options in (
        ("evaluation", {"change": lambda: problem.evaluate(solver._accepted, DT, build_tangent=True)}),
        ("refresh", {"refreshed": problem.refresh}),
        ("swapped state", {"change": problem.accept}),
        ("tangent", {"change": lambda: solver._cloth_batch.objective.tangent_flags.fill_(1)}),
        ("step", {"change": problem._reuse.clear}),
    ):
        with test.subTest(name=name):
            test.assertFalse(accept_trial(solver, **options)[1])
            test.assertTrue(accept_trial(solver)[1])
    with patch.object(shape, "_query_dropped", 1), test.assertRaisesRegex(_StepFailure, "Incomplete contact"):
        accept_trial(solver)


# A free box hits the sheets: its poses and tangent take part, the line search rejects trials, and once the refresh
# brings in a contact that the accepted trial missed.
landing = partial(layers, body=True, speed=3.0)
STEP_CASES = {
    "falling_fp32": [(layers, "fp32", 12, DT)],
    "falling_fp64": [(layers, "fp64", 12, DT)],
    # Moving five times as far in a step the box leaves the contact domain, and the step rolls back.
    "landing_fp32": [(landing, "fp32", 5, 2 * DT), (landing, "fp32", 1, 10 * DT)],
    "landing_fp64": [(landing, "fp64", 5, 2 * DT)],
    # Slips reverse between iterates here (the friction tangent of the kept trial compares with the right iterate).
    "reversing": [(pressed_sheets, "fp64", 6, 0.001)],
}


def check_steps(test, device, cases):
    """Whole steps with friction agree bit for bit with evaluating every iterate: states, histories, trials, assembled
    contact tangents and contact counts. Most accepted trials are kept."""
    for build, precision, steps, dt in cases:
        runs = []
        for reuse in (True, False):
            built = build(device, SolverMonolithic.Precision(precision))
            solver, state = built[:2]
            if not reuse:
                solver._problem._reuse = None
            assemble, records, kept = solver._cloth_contact.assemble, [], [0, 0]

            def record(assembly, pool=solver._cloth_contact.pool, assemble=assemble, records=records):
                count = int(pool.records.triplet_count.numpy()[0])
                records.append(pool.records.triplet_values.numpy()[:count].copy())
                assemble(assembly)

            with patch.object(solver._cloth_contact, "assemble", record):
                for _ in range(steps):
                    solver.step(state, state, solver.create_control(), dt=dt)
                    v = solver.last_stats.variational
                    test.assertEqual(solver.last_stats.rolled_back, dt == 10 * DT, solver.last_stats.failure_reason)
                    records.append(
                        [
                            solver.last_stats.status,
                            solver.last_stats.failure_reason,
                            solver.last_stats.nonlinear_iterations,
                            v["trials"],
                            v["contact_pool"],
                            v["cloth_contact_counts"],
                            v["shape_contact_counts"],
                        ]
                    )
                    records.append(snapshot(state))
                    counts = v.get("trial_reuse", {"accepted": 0, "reused": 0})
                    kept = [a + b for a, b in zip(kept, counts.values(), strict=True)]
            runs.append(records)
            if reuse:
                if solver.last_stats.rolled_back:
                    test.assertEqual(kept, [1, 0])
                    continue
                if build is landing:
                    trials = [trial for entry in records if isinstance(entry, list) for trial in entry[3]]
                    test.assertGreater(sum(not trial["accepted"] for trial in trials), 5)
                    test.assertGreater(kept[0], kept[1])
                test.assertGreater(kept[0], steps)
                test.assertGreater(kept[1], 0.8 * kept[0])
            else:
                test.assertEqual(kept, [0, 0])
        test.assertEqual(len(runs[0]), len(runs[1]))
        for first, second in zip(*runs, strict=True):
            if isinstance(first, dict):
                check_equal(test, first, second, precision)
            elif isinstance(first, np.ndarray):
                np.testing.assert_array_equal(first, second)
            else:
                test.assertEqual(first, second)


def test_deferred_shell_tangent_failure(test, device):
    """A tangent whose projection fails (its entries overflow) fails an evaluation of an iterate; a trial records it
    and still has the energy and residual of an evaluation without a tangent."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    objective = ClothObjective(points, [[0, 1, 2, -1, -1, -1]], [[2e38, 1e38, 1, 1]], dtype=wp.float32, device=device)
    x = wp.array(points, dtype=wp.vec3, device=device)
    objective.evaluate(x)
    test.assertEqual((objective.flags.numpy()[0], objective.tangent_flags.numpy()[0]), (2, 0))
    objective.evaluate(x, build_tangent=False)
    expected = [array.numpy().copy() for array in (objective.energy, objective.residual, objective.rounding)]
    for array in (objective.energy, objective.residual, objective.rounding):
        array.fill_(-1)
    objective.evaluate(x, defer_tangent=True)
    test.assertEqual((objective.flags.numpy()[0], objective.tangent_flags.numpy()[0]), (0, 1))
    for array, values in zip((objective.energy, objective.residual, objective.rounding), expected, strict=True):
        np.testing.assert_array_equal(array.numpy(), values)
    objective.evaluate(x, build_tangent=False)
    test.assertEqual(objective.tangent_flags.numpy()[0], 0)


class TestTrialReuse(unittest.TestCase):
    def test_only_cloth_scenes_without_other_couplings(self):
        """Cables, joints, tets and hard constraints keep evaluating every iterate, and scenes without cloth do."""
        _, solver = scene(cables=0)
        problem = solver._problem
        self.assertIsNotNone(problem._reuse)
        self.assertTrue(_TrialReuse.supports(problem))
        _, cables = scene(cables=1)
        self.assertIsNone(cables._problem._reuse)
        for name in ("_connections", "_mimic"):
            with patch.object(solver, name, object()):
                self.assertFalse(_TrialReuse.supports(problem), name)
        with patch.object(solver, "_cloths", []):
            self.assertFalse(_TrialReuse.supports(problem))
        with patch.object(solver._contact.pool, "lazy_force", False):
            self.assertFalse(_TrialReuse.supports(problem))
        for producer in ("ArticulationProducer", "TetProducer", "CableProducer", "_AngularFrictionProducer"):
            other = type(producer, (), {})()
            wrapped = SimpleNamespace(solver=solver, producers=(*problem.producers, other))
            self.assertFalse(_TrialReuse.supports(wrapped), producer)


for function in (
    test_changed_contacts_are_evaluated,
    test_refused_evaluations,
    test_deferred_shell_tangent_failure,
):
    add_function_test(TestTrialReuse, function.__name__, function, devices=get_test_devices())
for precision in ("fp32", "fp64"):
    add_function_test(
        TestTrialReuse,
        f"test_kept_trial_is_the_evaluation_of_its_state_{precision}",
        test_kept_trial_is_the_evaluation_of_its_state,
        devices=get_test_devices(),
        precision=precision,
    )
for name, cases in STEP_CASES.items():
    add_function_test(
        TestTrialReuse,
        f"test_steps_are_bitwise_those_without_reuse_{name}",
        check_steps,
        devices=get_test_devices(),
        cases=cases,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
