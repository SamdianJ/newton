# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the step control record, failures carried without exceptions and the merged readbacks."""

import traceback
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import iteration, step_control
from newton._src.solvers.monolithic.linear_types import MonolithicLinearStatus
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

EXHAUSTED = "No direction/trial passed unchanged physical gates"
ACCEPTANCE = iteration.acceptance


def _basic(device, precision="fp32", **options):
    """Three-joint arm pressing a soft block: every step takes Newton updates with line-search trials."""
    model = mws.build_model("basic", [0], device=device)
    run = mws.make_solver(model, "basic", precision=precision, use_cuda_graph=device.is_cuda, **options)
    control = run.create_control()
    mws.set_control(control, "basic", [0], 0)
    return run, control


class _Reads:
    """Count blocking host reads by the innermost solver function that made them."""

    def __enter__(self):
        self.sites = Counter()
        original = wp.array.numpy
        sites = self.sites

        def numpy(array, *args, **kwargs):
            for frame in reversed(traceback.extract_stack()[:-1]):
                if "/solvers/monolithic/" in frame.filename:
                    sites[(frame.filename.rsplit("/", 1)[1], frame.name)] += 1
                    break
            return original(array, *args, **kwargs)

        self._patch = patch.object(wp.array, "numpy", numpy)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()

    def count(self, *files):
        return sum(count for (file, _), count in self.sites.items() if file in files)


def _record(run):
    record = run._control.read()
    return {name: record[name][0] for name in record.dtype.names}


def _assert_record(test, run, *, published, phase):
    """The device record states what ``last_stats`` states."""
    stats, record = run.last_stats, _record(run)
    test.assertEqual(run._control.read().shape, (1,))
    test.assertIs(run._control.statuses[record["status"]], stats.status)
    test.assertEqual(step_control.PHASES[record["phase"]], phase)
    test.assertEqual(bool(record["published"]), published)
    test.assertEqual(bool(record["published"]), not stats.rolled_back)
    test.assertEqual(bool(record["converged"]), stats.converged)
    for name in step_control.COUNTERS:
        test.assertEqual(int(record[name]), getattr(stats, name), name)
    for name in step_control.SCALARS:
        np.testing.assert_array_equal(record[name], np.float64(getattr(stats, name)), err_msg=name)


def test_control_record(test, device):
    """Publish status, failure phase, publication and counters of converged, stopped and failed steps."""
    for precision in ("fp32", "fp64"):
        with test.subTest(precision=precision, case="converged"):
            run, control = _basic(device, precision)
            state = run.create_state(dt=mws.DT)
            run.step(state, state, control, dt=mws.DT)
            test.assertTrue(run.last_stats.converged, run.last_stats)
            test.assertGreater(run.last_stats.line_search_iterations, 0)
            test.assertGreater(run.last_stats.linear_iterations, 0)
            test.assertTrue(np.isfinite(run.last_stats.min_det_f))
            _assert_record(test, run, published=True, phase="none")
        # No trial is ever accepted: the ladder is exhausted.
        rejected = patch.dict(iteration.iterate.__globals__, acceptance=lambda *a, **k: (False, False, False, False))
        with test.subTest(precision=precision, case="stopped"), rejected:
            run, control = _basic(device, precision, publish_policy="current_iterate")
            state = run.create_state(dt=mws.DT)
            run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            test.assertIs(stats.status, run.Status.REGULARIZATION_EXHAUSTED)
            test.assertFalse(stats.converged or stats.rolled_back)
            test.assertEqual(stats.failure_reason, EXHAUSTED)
            test.assertEqual(stats.variational["stopped_candidate"]["original_failure"], EXHAUSTED)
            _assert_record(test, run, published=True, phase="iterate")
        with test.subTest(precision=precision, case="failed"), rejected:
            run, control = _basic(device, precision, publish_policy="strict")
            state = run.create_state(dt=mws.DT)
            run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            test.assertIs(stats.status, run.Status.REGULARIZATION_EXHAUSTED)
            test.assertTrue(stats.rolled_back)
            test.assertEqual(stats.failure_reason, EXHAUSTED)
            _assert_record(test, run, published=False, phase="iterate")
            # The next step starts clean.
            with patch.dict(iteration.iterate.__globals__, acceptance=ACCEPTANCE):
                run.step(state, state, control, dt=mws.DT)
            test.assertTrue(run.last_stats.converged, run.last_stats)
            _assert_record(test, run, published=True, phase="none")


def _poison(run, target, value, *, calls):
    """Overwrite ``target`` in the listed evaluations (0-based), before their summary reads it.

    The contact evaluation runs once per evaluation and outside every captured
    graph, so the injection also takes effect when graphs replay.
    """
    evaluate, seen = run._contact.evaluate, [0]

    def poisoned(*args, **kwargs):
        evaluate(*args, **kwargs)
        if seen[0] in calls:
            target.fill_(target.dtype(value))
        seen[0] += 1

    return patch.object(run._contact, "evaluate", poisoned)


def _flag_tangent(run):
    """Flag the tet tangent after the contact tangent is assembled (outside every captured graph)."""
    producer = run._problem.interactions[0]
    assemble = producer.assemble

    def flagged(solver, assembly, dt):
        assemble(solver, assembly, dt)
        run._tet_assembly.failure_flags.fill_(1)

    return patch.object(producer, "assemble", flagged)


def test_loop_failures_are_recorded(test, device):
    """The loop's own failures conclude the step through the control record, with their status and reason."""
    run, control = _basic(device)
    state = run.create_state(dt=mws.DT)
    run.step(state, state, control, dt=mws.DT)
    test.assertTrue(run.last_stats.converged, run.last_stats)
    before = {name: value.numpy().copy() for name, value in vars(state).items() if isinstance(value, wp.array)}
    cases = (
        # (label, patch, status, reason, phase)
        (
            "tet inversion at the accepted iterate",
            lambda: _poison(run, run._tet.flags, 1, calls={0}),
            run.Status.TET_INVERSION,
            "Invalid tet candidate: [1]",
            "evaluate",
        ),
        (
            "nonfinite energy at the accepted iterate",
            lambda: _poison(run, run._tet.parts, np.nan, calls={0}),
            run.Status.NONFINITE,
            "Nonfinite coupled E/r",
            "evaluate",
        ),
        (
            "tangent projection failure",
            lambda: _flag_tangent(run),
            run.Status.TET_PROJECTION_FAILURE,
            "Invalid tet tangent",
            "assemble",
        ),
    )
    for label, make, status, reason, phase in cases:
        with test.subTest(case=label), make():
            # No exception crosses the loop: iterate returns the status and leaves the failure pending.
            run._control.begin_step()
            with patch.object(run, "_can_publish", return_value=False):
                test.assertIs(run._iterate_articulation(mws.DT), status)
            test.assertTrue(run._control.failed)
            test.assertEqual((run._control.status, run._control.message, run._control.phase), (status, reason, phase))
        with test.subTest(case=label, through="step"), make():
            run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            test.assertIs(stats.status, status)
            test.assertEqual(stats.failure_reason, reason)
            test.assertTrue(stats.rolled_back)
            _assert_record(test, run, published=False, phase=phase)
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(state, name).numpy(), value, err_msg=name)


def test_failed_trial_is_rejected(test, device):
    """A trial whose evaluation fails is rejected and the line search goes on; an overflow concludes the step."""
    run, control = _basic(device)
    state = run.create_state(dt=mws.DT)
    run.step(state, state, control, dt=mws.DT)
    test.assertTrue(run.last_stats.converged, run.last_stats)
    # Call 0 evaluates the accepted iterate, call 1 the first trial.
    with _poison(run, run._tet.flags, 1, calls={1}):
        run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertTrue(stats.converged, stats)
    trials = stats.variational["trials"]
    test.assertEqual(trials[0], {"accepted": False, "domain_failure": "Invalid tet candidate: [1]"})
    test.assertTrue(any(trial.get("accepted") for trial in trials[1:]))
    _assert_record(test, run, published=True, phase="none")

    # A leaf that raises inside the trial evaluation (an owner here) is a rejected trial as well.
    evaluate, seen = run._problem.owners[-1].evaluate, [0]

    def raising(*args, **kwargs):
        seen[0] += 1
        if seen[0] == 2:
            raise _StepFailure(run.Status.NONFINITE, "owner failure fixture")
        return evaluate(*args, **kwargs)

    if not device.is_cuda:
        # Owners run inside captured graphs; a replay would not call the fixture.
        with patch.object(run._problem.owners[-1], "evaluate", raising):
            run.step(state, state, control, dt=mws.DT)
        stats = run.last_stats
        test.assertTrue(stats.converged, stats)
        test.assertEqual(stats.variational["trials"][0], {"accepted": False, "domain_failure": "owner failure fixture"})

    # An overflow of the trial's contact evaluation is not a rejection.
    contact, seen = run._contact.evaluate, [0]

    def overflowing(*args, **kwargs):
        contact(*args, **kwargs)
        seen[0] += 1
        if seen[0] == 2:
            raise _StepFailure(run.Status.CONTACT_OVERFLOW, "trial overflow fixture")

    with patch.object(run._contact, "evaluate", overflowing):
        run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertIs(stats.status, run.Status.CONTACT_OVERFLOW)
    test.assertEqual(stats.failure_reason, "trial overflow fixture")
    test.assertTrue(stats.rolled_back)
    test.assertFalse(any("domain_failure" in trial for trial in stats.variational["trials"]))
    _assert_record(test, run, published=False, phase="evaluate")


def test_entries_outside_the_loop_raise(test, device):
    """Diagnostic entries keep raising and leave no failure pending."""
    run, control = _basic(device)
    state = run.create_state(dt=mws.DT)
    run.step(state, state, control, dt=mws.DT)
    with _poison(run, run._tet.parts, np.nan, calls={0, 1}):
        with test.assertRaisesRegex(_StepFailure, "Nonfinite coupled E/r") as raised:
            run._evaluate(run._accepted, mws.DT, build_tangent=False, device_result=True)
        test.assertIs(raised.exception.status, run.Status.NONFINITE)
        test.assertFalse(run._control.failed)
        # The problem entry reports the same failure without raising.
        test.assertIsNone(run._problem.evaluate(run._accepted, mws.DT, build_tangent=False))
        test.assertEqual(run._control.take(), (run.Status.NONFINITE, "Nonfinite coupled E/r"))
    energy, _, _ = run._evaluate(run._accepted, mws.DT, build_tangent=False, device_result=True)
    test.assertTrue(np.isfinite(energy))
    status = MonolithicLinearStatus
    with test.assertRaisesRegex(_StepFailure, "NON_POSITIVE_PIVOT") as raised:
        run._require_linear(status.NON_POSITIVE_PIVOT)
    test.assertIs(raised.exception.status, run.Status.PRECONDITIONER_FACTORIZATION_FAILED)
    test.assertEqual(run._linear_failure(status.MAX_ITERATIONS), (run.Status.LINEAR_MAX_ITERATIONS, "MAX_ITERATIONS"))
    test.assertIsNone(run._linear_failure(status.SUCCESS))
    for contract in (status.STALE_GENERATION, status.INVALID_ARGUMENT):
        with test.assertRaisesRegex(ValueError, "Invalid linear workspace contract"):
            run._linear_failure(contract)
    test.assertFalse(run._control.failed)
    # The control itself.
    control_record = run._control
    with test.assertRaisesRegex(ValueError, "Unknown failure phase"):
        control_record.fail(run.Status.NONFINITE, "x", "elsewhere")
    test.assertIsNone(control_record.fail(run.Status.NONFINITE, "first", "evaluate"))
    control_record.fail(run.Status.TET_INVERSION, "second", "assemble")
    test.assertEqual((control_record.status, control_record.message), (run.Status.NONFINITE, "first"))
    with test.assertRaisesRegex(_StepFailure, "first"):
        control_record.raise_failure()
    test.assertFalse(control_record.failed)


def test_packets_match_separate_reads(test, device):
    """The evaluation and trial packets carry exactly the values the separate reads return."""
    for precision in ("fp32", "fp64"):
        with test.subTest(precision=precision):
            run, control = _basic(device, precision)
            state = run.create_state(dt=mws.DT)
            run.step(state, state, control, dt=mws.DT)
            problem, native = run._problem, run._numpy_dtype
            eps = native(np.finfo(native).eps)
            direction = np.random.default_rng(5).uniform(-1e-5, 1e-5, run._delta.size).astype(native)
            run._delta.assign(direction)
            energy, residual, absolute = problem.evaluate_accepted(mws.DT)
            sums = problem.energy_reduction.result.numpy()[0]
            for value, expected in ((energy, sums[0]), (absolute, sums[1])):
                test.assertIs(type(value), native)
                test.assertEqual(value.tobytes(), expected.tobytes())
            test.assertEqual(run._metrics["min_det_f"], float(run._tet.min_det_f.numpy().min()))
            problem.assess(residual, run._reference_device)
            run._take_trial(native(0.5), mws.DT)
            test.assertIsNotNone(problem.evaluate_trial(mws.DT))
            inside, merit, slope, weighted, moved, small = problem.trial_packet(residual, eps)
            # The separate reads of the same device state.
            test.assertEqual(inside, problem.domain(run._accepted, run._trial))
            expected_merit = problem.merit()
            effective = problem.difference(run._accepted, run._trial)
            expected_slope, expected_weighted, expected_moved = problem.trial_summary(residual, effective)
            for value, expected in ((merit, expected_merit), (slope, expected_slope), (weighted, expected_weighted)):
                test.assertIs(type(value), native)
                test.assertEqual(value.tobytes(), expected.tobytes())
            test.assertEqual(moved.dtype, expected_moved.dtype)
            test.assertEqual(moved.tobytes(), expected_moved.tobytes())
            test.assertEqual(small, problem.unrepresentable(effective, eps))
            test.assertTrue(inside)
            test.assertFalse(small)
            test.assertNotEqual(float(slope), 0.0)
            # A trial outside a chart and a step below the coordinate rounding are seen through the packet.
            turned = np.zeros(run._delta.size, dtype=native)
            turned[run._linear.q_rows.numpy()] = 4.0  # two radians at alpha 0.5: beyond the joint chart
            run._delta.assign(turned)
            run._take_trial(native(0.5), mws.DT)
            test.assertFalse(problem.trial_packet(residual, eps)[0])
            test.assertFalse(problem.domain(run._accepted, run._trial))
            run._delta.zero_()
            run._take_trial(native(0.5), mws.DT)
            problem.evaluate_trial(mws.DT)
            test.assertTrue(problem.trial_packet(residual, eps)[5])


def test_reads_per_evaluation_and_trial(test, device):
    """One read per evaluation and one per trial summary; the loop makes no other trial read."""
    run, control = _basic(device)
    state = run.create_state(dt=mws.DT)
    for _ in range(2):
        run.step(state, state, control, dt=mws.DT)
    native = run._numpy_dtype
    files = ("problem.py", "iteration_device.py", "cable_gauge.py", "tet_precision.py")
    with _Reads() as reads:
        run._problem.evaluate(run._accepted, mws.DT, build_tangent=False)
    test.assertEqual(reads.count(*files), 1, reads.sites)
    run._problem.assess(run._accepted_r, run._reference_device)
    run._take_trial(native(0.5), mws.DT)
    with _Reads() as reads:
        run._problem.evaluate_trial(mws.DT)
        run._problem.trial_packet(run._accepted_r, native(np.finfo(native).eps))
    test.assertEqual(reads.count(*files), 2, reads.sites)

    evaluations = [0]
    evaluate = run._problem.evaluate

    def counted(*args, **kwargs):
        evaluations[0] += 1
        return evaluate(*args, **kwargs)

    with _Reads() as reads, patch.object(run._problem, "evaluate", counted):
        run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertTrue(stats.converged, stats)
    test.assertGreater(stats.line_search_iterations, 0)
    sites = reads.sites
    test.assertEqual(sites[("problem.py", "evaluate")], evaluations[0])
    test.assertEqual(sites[("iteration_device.py", "trial_packet")], stats.line_search_iterations)
    for site in (
        ("problem.py", "merit"),
        ("iteration_device.py", "trial"),
        ("iteration_device.py", "representable"),
    ):
        test.assertEqual(sites[site], 0, site)
    # The domain is read alone only at the step start and before publication.
    test.assertEqual(sites[("problem.py", "domain")], 2)


class TestSolverStepControl(unittest.TestCase):
    pass


for function in (
    test_control_record,
    test_loop_failures_are_recorded,
    test_failed_trial_is_rejected,
    test_entries_outside_the_loop_raise,
    test_packets_match_separate_reads,
    test_reads_per_evaluation_and_trial,
):
    add_function_test(TestSolverStepControl, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
