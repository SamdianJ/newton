# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the step control record, failures carried without exceptions and the merged readbacks."""

import traceback
import unittest
from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import iteration, iteration_device, step_control
from newton._src.solvers.monolithic.linear_types import MonolithicLinearStatus
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

EXHAUSTED = "No direction/trial passed unchanged physical gates"
STAGNATION = "Unrepresentable step with unresolved physical residual"
PRECISIONS = ("fp32", "fp64")


def _basic(device, precision="fp32", *, converge=True, **options):
    """Three-joint arm pressing a soft block: every step takes Newton updates with line-search trials."""
    model = mws.build_model("basic", [0], device=device)
    run = mws.make_solver(model, "basic", precision=precision, use_cuda_graph=device.is_cuda, **options)
    control = run.create_control()
    mws.set_control(control, "basic", [0], 0)
    state = run.create_state(dt=mws.DT)
    run.step(state, state, control, dt=mws.DT)
    if converge and not run.last_stats.converged:
        raise AssertionError(f"The fixture's first step must converge: {run.last_stats}")
    return run, control, state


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


def _snapshot(state):
    return {name: value.numpy().copy() for name, value in vars(state).items() if isinstance(value, wp.array)}


def _assert_record(test, run, *, published, phase):
    """The device record states what ``last_stats`` states, and no failure stays pending after the step."""
    stats, record = run.last_stats, run._control.read()
    test.assertEqual(record.shape, (1,))
    test.assertFalse(run._control.failed)
    test.assertEqual(int(record["step_generation"][0]), stats.step_generation)
    test.assertIs(run._control.statuses[record["status"][0]], stats.status)
    test.assertEqual(step_control.PHASES[record["phase"][0]], phase)
    test.assertEqual(bool(record["published"][0]), published)
    test.assertEqual(published, not stats.rolled_back)
    test.assertEqual(bool(record["converged"][0]), stats.converged)
    for name in step_control.COUNTERS:
        test.assertEqual(int(record[name][0]), getattr(stats, name), name)
    for name in step_control.SCALARS:
        np.testing.assert_array_equal(record[name][0], np.float64(getattr(stats, name)), err_msg=name)


def _poison(run, target, value, *, calls=None, when=None):
    """Overwrite ``target`` in the listed evaluations (0-based) or while ``when()`` holds, before the summary reads it.

    The contact evaluation runs once per evaluation and outside every captured
    graph, so the injection also takes effect when graphs replay.
    """
    evaluate, seen = run._contact.evaluate, [0]

    def poisoned(*args, **kwargs):
        evaluate(*args, **kwargs)
        if (calls is not None and seen[0] in calls) or (when is not None and when()):
            target.fill_(target.dtype(value))
        seen[0] += 1

    return patch.object(run._contact, "evaluate", poisoned)


def _flag_tangent(run, *, when=lambda: True):
    """Flag the tet tangent after the contact tangent is assembled (outside every captured graph)."""
    producer = run._problem.interactions[0]
    assemble = producer.assemble

    def flagged(solver, assembly, dt):
        assemble(solver, assembly, dt)
        if when():
            run._tet_assembly.failure_flags.fill_(1)

    return patch.object(producer, "assemble", flagged)


def _raising_refresh(run, *, call):
    """Let the candidate refresh run, except for the given call (0-based), which raises."""
    refresh, seen = run._contact.refresh, [0]

    def refreshed(*args, **kwargs):
        seen[0] += 1
        if seen[0] - 1 == call:
            raise ValueError("later refresh fixture")
        return refresh(*args, **kwargs)

    return patch.object(run._contact, "refresh", refreshed)


def _returning(owner, name, change, *, when=lambda: True):
    """Wrap ``owner.name`` so that ``change(result)`` replaces its result whenever ``when()`` holds."""
    original = getattr(owner, name)

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        return change(result) if when() else result

    return patch.object(owner, name, wrapped)


def _in_final(run):
    """Return a patch that marks the final check before publication, and a predicate for it."""
    final, inside = run._validate_final, [False]

    def marked(dt, status):
        inside[0] = True
        try:
            return final(dt, status)
        finally:
            inside[0] = False

    return patch.object(run, "_validate_final", marked), lambda: inside[0]


def steer_trials(decide):
    """Steer the line search of every solver while the patch is active.

    ``decide(index, trial)`` sees the device's decision on the ``index``-th
    evaluated trial that stays in its chart and returns ``None`` to keep it or a
    bool to force it. The forced decision is written back to the device.
    """
    original, calls = iteration.decide_trial, [0]

    def decided(solver, residual, eps):
        trial = original(solver, residual, eps)
        if not trial.inside:
            return trial
        forced = decide(calls[0], trial)
        calls[0] += 1
        return trial if forced is None else solver._problem.force_trial(trial, forced)

    return patch.object(iteration, "decide_trial", decided)


def _reject_after(count):
    """Keep the device's decision on the first ``count`` trials and reject every later one."""
    return steer_trials(lambda index, trial: None if index < count else False)


def _unrepresentable():
    """Report every accepted step as unrepresentable: the next unconverged iterate stagnates."""
    original = iteration.decide_trial

    def decided(solver, residual, eps):
        trial = original(solver, residual, eps)
        return solver._problem.force_trial(trial, trial.accepted, unrepresentable=True)

    return patch.object(iteration, "decide_trial", decided)


def test_control_record(test, device):
    """Publish status, failure phase, publication and counters of converged, stopped and failed steps."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision, case="converged"):
            run, _, _ = _basic(device, precision)
            test.assertGreater(run.last_stats.line_search_iterations, 0)
            test.assertGreater(run.last_stats.linear_iterations, 0)
            test.assertTrue(np.isfinite(run.last_stats.min_det_f))
            test.assertTrue(np.isfinite(run.last_stats.accepted_alpha))
            _assert_record(test, run, published=True, phase="none")
        for policy, published in (("current_iterate", True), ("last_accepted", False), ("strict", False)):
            # No trial is ever accepted: the ladder is exhausted in the first iteration.
            with test.subTest(precision=precision, case="exhausted", policy=policy):
                run, control, state = _basic(device, precision, publish_policy=policy)
                with _reject_after(0):
                    run.step(state, state, control, dt=mws.DT)
                stats = run.last_stats
                test.assertIs(stats.status, run.Status.REGULARIZATION_EXHAUSTED)
                test.assertFalse(stats.converged)
                test.assertEqual(stats.failure_reason, EXHAUSTED)
                test.assertEqual(stats.regularization_retries, len(run._config.regularization_values) - 1)
                if published:
                    test.assertEqual(stats.variational["stopped_candidate"]["original_failure"], EXHAUSTED)
                _assert_record(test, run, published=published, phase="iterate")
                # The next step starts clean.
                run.step(state, state, control, dt=mws.DT)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                _assert_record(test, run, published=True, phase="none")
        # One accepted update, then nothing passes: a recorded stop that ``last_accepted`` publishes.
        with test.subTest(precision=precision, case="stopped after an accepted update"):
            run, control, state = _basic(device, precision, publish_policy="last_accepted")
            with _reject_after(1):
                run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            test.assertIs(stats.status, run.Status.REGULARIZATION_EXHAUSTED)
            test.assertEqual(stats.failure_reason, EXHAUSTED)
            test.assertEqual(stats.variational["accepted_count"], 1)
            _assert_record(test, run, published=True, phase="iterate")
        # A normal conclusion that the policy does not publish is no failure.
        with test.subTest(precision=precision, case="iteration limit, strict"):
            run, control, state = _basic(
                device, precision, converge=False, publish_policy="strict", newton_max_iterations=1
            )
            run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            test.assertIs(stats.status, run.Status.NONLINEAR_MAX_ITERATIONS)
            test.assertIsNone(stats.failure_reason)
            _assert_record(test, run, published=False, phase="none")


def _loop_failures(run):
    """Injections for every failure the loop detects: label -> (patch factories, (status, reason, phase))."""
    status = SimpleNamespace
    nonfinite, overflow = run.Status.NONFINITE, run.Status.CONTACT_OVERFLOW
    final, in_final = _in_final(run)
    nan_packet = lambda packet: (packet["merit_square"].fill(np.nan), packet)[1]  # noqa: E731
    return {
        "tet inversion at the first evaluation": (
            [lambda: _poison(run, run._tet.flags, 1, calls={0})],
            (run.Status.TET_INVERSION, "Invalid tet candidate: [1]", "evaluate"),
        ),
        # Calls 0 and 1 are the first accepted evaluation and its trial.
        "tet inversion at the second iterate": (
            [lambda: _poison(run, run._tet.flags, 1, calls={2})],
            (run.Status.TET_INVERSION, "Invalid tet candidate: [1]", "evaluate"),
        ),
        # Codes are compared with zero and looked up, not ordered: a negative and a bit-set code.
        "negative check code": (
            [lambda: _poison(run, run._tet.flags, -2, calls={0})],
            (nonfinite, "Invalid tet candidate: [-2]", "evaluate"),
        ),
        "bit-set check code": (
            [lambda: _poison(run, run._tet.flags, 6, calls={0})],
            (nonfinite, "Invalid tet candidate: [6]", "evaluate"),
        ),
        "nonfinite energy": (
            [lambda: _poison(run, run._tet.parts, np.nan, calls={0})],
            (nonfinite, "Nonfinite coupled E/r", "evaluate"),
        ),
        "candidate refresh": (
            [lambda: patch.object(run._contact, "refresh", side_effect=ValueError("refresh fixture"))],
            (nonfinite, "refresh fixture", "refresh"),
        ),
        "tangent projection": (
            [lambda: _flag_tangent(run)],
            (run.Status.TET_PROJECTION_FAILURE, "Invalid tet tangent", "assemble"),
        ),
        "assembly finalization status": (
            [
                lambda: _returning(
                    run._linear,
                    "finalize_assembly",
                    lambda result: status(status=MonolithicLinearStatus.GLOBAL_TRIPLET_OVERFLOW),
                )
            ],
            (overflow, "GLOBAL_TRIPLET_OVERFLOW", "assemble"),
        ),
        "scaling status": (
            [lambda: _returning(run._linear, "build_scaling", lambda result: MonolithicLinearStatus.INVALID_DIAGONAL)],
            (nonfinite, "INVALID_DIAGONAL", "assemble"),
        ),
        "assessment": (
            [lambda: _returning(iteration_device, "assessment", nan_packet)],
            (nonfinite, "Nonfinite convergence summary", "assess"),
        ),
        "assessment of the final check": (
            [lambda: final, lambda: _returning(iteration_device, "assessment", nan_packet, when=in_final)],
            (nonfinite, "Nonfinite convergence summary", "assess"),
        ),
        "evaluation of the final check": (
            [lambda: final, lambda: _poison(run, run._tet.parts, np.nan, when=in_final)],
            (nonfinite, "Nonfinite coupled E/r", "evaluate"),
        ),
        "assembly of the final check": (
            [lambda: final, lambda: _flag_tangent(run, when=in_final)],
            (run.Status.TET_PROJECTION_FAILURE, "Invalid tet tangent", "assemble"),
        ),
        # Calls 0 and 1 are the candidate refresh of the first and of the second iterate.
        "candidate refresh at the second iterate": (
            [lambda: _raising_refresh(run, call=1)],
            (nonfinite, "later refresh fixture", "refresh"),
        ),
        "energy of the final check": (
            [
                lambda: final,
                lambda: _returning(
                    run._problem,
                    "evaluate_accepted",
                    lambda result: (run._numpy_dtype(np.nan), *result[1:]),
                    when=in_final,
                ),
            ],
            (nonfinite, "Final coupled candidate contains nonfinite E/r/scale", "final"),
        ),
        "domain of the final check": (
            [lambda: final, lambda: _returning(run, "_domain", lambda result: False, when=in_final)],
            (nonfinite, "Final coupled candidate left the local domain", "final"),
        ),
        "convergence of the final check": (
            [
                lambda: final,
                lambda: _returning(
                    run._problem,
                    "assess",
                    lambda result: type(result)(False, result.merit, result.caps),
                    when=in_final,
                ),
            ],
            (run.Status.NONLINEAR_STAGNATION, "Final coupled candidate failed strict physical gates", "final"),
        ),
    }


def test_loop_failures_are_recorded(test, device):
    """Every failure the loop detects concludes the step with its status, reason and phase, and rolls back."""
    for precision in PRECISIONS:
        run, control, state = _basic(device, precision)
        nonfinite = run.Status.NONFINITE
        cases = _loop_failures(run)
        test.assertFalse(run._coordinate_rows)  # the scaling case patches the diagonal-only scaling
        for label, (patches, expected) in cases.items():
            with test.subTest(precision=precision, case=label), ExitStack() as stack:
                before = _snapshot(state)
                for make in patches:
                    stack.enter_context(make())
                run.step(state, state, control, dt=mws.DT)
                stats = run.last_stats
                test.assertEqual((stats.status, stats.failure_reason), expected[:2])
                test.assertTrue(stats.rolled_back)
                _assert_record(test, run, published=False, phase=expected[2])
                for name, value in before.items():
                    np.testing.assert_array_equal(getattr(state, name).numpy(), value, err_msg=name)
            # The scene recovers: the failure left nothing behind.
            run.step(state, state, control, dt=mws.DT)
            test.assertTrue(run.last_stats.converged, (label, run.last_stats))

        # No exception crosses the loop: the iteration returns the status and leaves the failure pending.
        with test.subTest(precision=precision, case="pending"), _poison(run, run._tet.parts, np.nan, calls={0}):
            run._control.begin_step()
            run._prepare_step(state, state, mws.DT)
            test.assertIs(iteration.iterate(run, mws.DT), nonfinite)
            pending = (run._control.status, run._control.message, run._control.phase)
            test.assertEqual(pending, (nonfinite, "Nonfinite coupled E/r", "evaluate"))
            run._control.end_step()
        run.step(state, state, control, dt=mws.DT)
        test.assertTrue(run.last_stats.converged, run.last_stats)


def test_stagnation_and_linear_failures(test, device):
    """Stagnation is recorded; a regularization that fails to factor or to solve is skipped, not fatal."""
    for precision in PRECISIONS:
        run, control, state = _basic(device, precision)
        levels = len(run._config.regularization_values)
        # Every accepted step is reported as unrepresentable: the next unconverged iterate stagnates.
        with test.subTest(precision=precision, case="stagnation"), _unrepresentable():
            run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            test.assertIs(stats.status, run.Status.NONLINEAR_STAGNATION)
            test.assertEqual(stats.failure_reason, STAGNATION)
            test.assertEqual(stats.nonlinear_iterations, 1)
            # The fixture's policy publishes the stopped iterate.
            test.assertEqual(stats.variational["stopped_candidate"]["original_failure"], STAGNATION)
            _assert_record(test, run, published=True, phase="iterate")
        strict = _basic(device, precision, publish_policy="strict")
        with test.subTest(precision=precision, case="stagnation, strict"):
            other, other_control, other_state = strict
            with _unrepresentable():
                other.step(other_state, other_state, other_control, dt=mws.DT)
            stats = other.last_stats
            test.assertEqual((stats.status, stats.failure_reason), (other.Status.NONLINEAR_STAGNATION, STAGNATION))
            _assert_record(test, other, published=False, phase="iterate")
        failing_factor = lambda result: MonolithicLinearStatus.NON_POSITIVE_PIVOT  # noqa: E731
        with test.subTest(precision=precision, case="regularization"):
            other, other_control, other_state = strict
            factor = patch.object(
                other._linear, "factor_actor_preconditioner", wraps=other._linear.factor_actor_preconditioner
            )
            with _returning(other._linear, "set_regularization", failing_factor), factor as factored:
                other.step(other_state, other_state, other_control, dt=mws.DT)
            stats = other.last_stats
            test.assertEqual((stats.status, stats.failure_reason), (other.Status.REGULARIZATION_EXHAUSTED, EXHAUSTED))
            test.assertEqual(stats.regularization_retries, levels - 1)
            # A level whose regularization cannot be set is not factored.
            factored.assert_not_called()
            _assert_record(test, other, published=False, phase="iterate")
        with test.subTest(precision=precision, case="factorization"):
            other, other_control, other_state = strict
            with _returning(other._linear, "factor_actor_preconditioner", failing_factor):
                other.step(other_state, other_state, other_control, dt=mws.DT)
            stats = other.last_stats
            test.assertEqual((stats.status, stats.failure_reason), (other.Status.REGULARIZATION_EXHAUSTED, EXHAUSTED))
            test.assertEqual(stats.regularization_retries, levels - 1)
            test.assertNotIn("linear_direction_attempts", stats.variational)
            test.assertEqual(stats.line_search_iterations, 0)
            _assert_record(test, other, published=False, phase="iterate")
        invalid = lambda result: SimpleNamespace(  # noqa: E731
            **{n: getattr(result, n) for n in ("iterations", "scheduled_slots", "status", "graph_rebuilt")},
            capture_seconds=result.capture_seconds,
            output_valid=False,
        )
        with test.subTest(precision=precision, case="invalid PCG output"):
            other, other_control, other_state = strict
            with _returning(other._linear, "solve_pcg", invalid):
                other.step(other_state, other_state, other_control, dt=mws.DT)
            stats = other.last_stats
            test.assertEqual((stats.status, stats.failure_reason), (other.Status.REGULARIZATION_EXHAUSTED, EXHAUSTED))
            attempts = stats.variational["linear_direction_attempts"]
            test.assertEqual(len(attempts), levels)
            test.assertEqual({a["failure_reason"] for a in attempts}, {other.Status.NONFINITE.value})
            test.assertEqual({a["status"] for a in attempts}, {"SUCCESS"})
            _assert_record(test, other, published=False, phase="iterate")
        failed_solve = lambda result: SimpleNamespace(  # noqa: E731
            **{n: getattr(result, n) for n in ("iterations", "scheduled_slots", "graph_rebuilt", "output_valid")},
            capture_seconds=result.capture_seconds,
            status=MonolithicLinearStatus.MAX_ITERATIONS,
        )
        with test.subTest(precision=precision, case="PCG status"):
            other, other_control, other_state = strict
            with _returning(other._linear, "solve_pcg", failed_solve):
                other.step(other_state, other_state, other_control, dt=mws.DT)
            attempts = other.last_stats.variational["linear_direction_attempts"]
            test.assertEqual({a["failure_reason"] for a in attempts}, {other.Status.LINEAR_MAX_ITERATIONS.value})
            _assert_record(test, other, published=False, phase="iterate")
        # A contract status is a programming error: it raises through the step and writes no record.
        stale = lambda result: MonolithicLinearStatus.STALE_GENERATION  # noqa: E731
        with test.subTest(precision=precision, case="contract status"):
            other, other_control, other_state = strict
            other.step(other_state, other_state, other_control, dt=mws.DT)
            record = other._control.read().tobytes()
            with _returning(other._linear, "factor_actor_preconditioner", stale):
                with test.assertRaisesRegex(ValueError, "Invalid linear workspace contract: STALE_GENERATION"):
                    other.step(other_state, other_state, other_control, dt=mws.DT)
            test.assertTrue(other.last_stats.rolled_back)
            test.assertIs(other.last_stats.status, other.Status.NONFINITE)
            test.assertFalse(other._control.failed)
            test.assertEqual(other._control.read().tobytes(), record)
            # The same from the assembly: its finalization and its scaling.
            invalid_argument = lambda result: MonolithicLinearStatus.INVALID_ARGUMENT  # noqa: E731
            stale_result = lambda result: SimpleNamespace(status=MonolithicLinearStatus.STALE_GENERATION)  # noqa: E731
            for name, change, text in (
                ("finalize_assembly", stale_result, "STALE_GENERATION"),
                ("build_scaling", invalid_argument, "INVALID_ARGUMENT"),
            ):
                with _returning(other._linear, name, change):
                    with test.assertRaisesRegex(ValueError, f"Invalid linear workspace contract: {text}"):
                        other.step(other_state, other_state, other_control, dt=mws.DT)
                test.assertTrue(other.last_stats.rolled_back)
                test.assertFalse(other._control.failed)
                test.assertEqual(other._control.read().tobytes(), record)
            other.step(other_state, other_state, other_control, dt=mws.DT)
            test.assertTrue(other.last_stats.converged, other.last_stats)


def test_exceptions_conclude_the_step(test, device):
    """Failures that still arrive as exceptions conclude the step as before and reach the record."""
    run, control, state = _basic(device)
    injected = _StepFailure(run.Status.NONFINITE, "publication fixture")
    with patch.object(run, "_finish_candidate", side_effect=injected):
        run.step(state, state, control, dt=mws.DT)
    test.assertEqual(
        (run.last_stats.status, run.last_stats.failure_reason), (run.Status.NONFINITE, "publication fixture")
    )
    _assert_record(test, run, published=False, phase="publish")

    original = iteration.iterate

    def stopped(current, dt):
        original(current, dt)
        raise _StepFailure(current.Status.NONLINEAR_MAX_ITERATIONS, "stop fixture")

    # The iteration converged, so the fixture's stop is the conclusion; the policy publishes it.
    with patch("newton._src.solvers.monolithic.solver_monolithic.iterate", stopped):
        run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertEqual((stats.status, stats.failure_reason), (run.Status.NONLINEAR_MAX_ITERATIONS, "stop fixture"))
    _assert_record(test, run, published=True, phase="exception")

    # A fixture that ignores the iteration's result cannot turn a recorded hard failure into a published stop.
    with patch("newton._src.solvers.monolithic.solver_monolithic.iterate", stopped):
        with _poison(run, run._tet.parts, np.nan, calls={0}):
            run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertEqual((stats.status, stats.failure_reason), (run.Status.NONFINITE, "Nonfinite coupled E/r"))
    _assert_record(test, run, published=False, phase="evaluate")

    # Nor can a wrapper of the whole iteration that raises after it: the recorded failure stands.
    iterate_articulation = run._iterate_articulation

    def raising_after(dt):
        iterate_articulation(dt)
        raise _StepFailure(run.Status.TET_INVERSION, "wrapper fixture")

    with patch.object(run, "_iterate_articulation", raising_after):
        with _poison(run, run._tet.parts, np.nan, calls={0}):
            run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertEqual((stats.status, stats.failure_reason), (run.Status.NONFINITE, "Nonfinite coupled E/r"))
    _assert_record(test, run, published=False, phase="evaluate")
    # With nothing recorded, the wrapper's failure concludes the step.
    with patch.object(run, "_iterate_articulation", raising_after):
        run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertEqual((stats.status, stats.failure_reason), (run.Status.TET_INVERSION, "wrapper fixture"))
    _assert_record(test, run, published=False, phase="exception")

    # A stop that the policy publishes, followed by a publication failure: the publication failure concludes.
    with _reject_after(0), patch.object(run, "_finish_candidate", side_effect=injected):
        run.step(state, state, control, dt=mws.DT)
    stats = run.last_stats
    test.assertEqual((stats.status, stats.failure_reason), (run.Status.NONFINITE, "publication fixture"))
    _assert_record(test, run, published=False, phase="publish")

    # Any other exception leaves the step: no record is written and nothing stays pending. The record
    # keeps the previous step's entry, which its generation shows.
    run.step(state, state, control, dt=mws.DT)
    record = run._control.read().tobytes()
    generation = run.last_stats.step_generation
    for raiser, error in (
        (patch.object(run, "_finish_candidate", side_effect=RuntimeError("generic fixture")), RuntimeError),
        (patch.object(run, "_finish_candidate", side_effect=KeyboardInterrupt("generic fixture")), KeyboardInterrupt),
    ):
        with raiser, test.assertRaisesRegex(error, "generic fixture"):
            run.step(state, state, control, dt=mws.DT)
        test.assertTrue(run.last_stats.rolled_back)
        test.assertFalse(run.last_stats.converged)
        if error is RuntimeError:
            reported = (run.last_stats.status, run.last_stats.failure_reason)
            test.assertEqual(reported, (run.Status.NONFINITE, "generic fixture"))
        test.assertFalse(run._control.failed)
        test.assertEqual(run._control.read().tobytes(), record)
        test.assertGreater(run.last_stats.step_generation, generation)
        test.assertEqual(int(run._control.read()["step_generation"][0]), generation)
    # A failure while the step concludes still clears the control.
    with patch.object(run, "_restore", side_effect=RuntimeError("restore fixture")):
        with _poison(run, run._tet.parts, np.nan, calls={0}), test.assertRaisesRegex(RuntimeError, "restore fixture"):
            run.step(state, state, control, dt=mws.DT)
    test.assertFalse(run._control.failed)
    run.step(state, state, control, dt=mws.DT)
    test.assertTrue(run.last_stats.converged, run.last_stats)
    _assert_record(test, run, published=True, phase="none")


def test_failed_trial_is_rejected(test, device):
    """A trial whose evaluation fails is rejected and the line search goes on; an overflow concludes the step."""
    run, control, state = _basic(device)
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


def test_entries_outside_the_loop(test, device):
    """Evaluation and assembly raise for callers outside a step, also right after a failed step."""
    run, control, state = _basic(device, publish_policy="strict")
    with _reject_after(0):
        run.step(state, state, control, dt=mws.DT)
    test.assertTrue(run.last_stats.rolled_back)
    test.assertEqual(run.last_stats.failure_reason, EXHAUSTED)
    # The failed step leaves nothing pending: these entries report their own result.
    run._take_trial(run._numpy_dtype(0.5), mws.DT)
    test.assertIsNotNone(run._trial_evaluation(mws.DT, device_result=True))
    with _poison(run, run._tet.parts, np.nan, calls={0, 1, 2, 3}):
        with test.assertRaisesRegex(_StepFailure, "Nonfinite coupled E/r") as raised:
            run._evaluate(run._accepted, mws.DT, build_tangent=False, device_result=True)
        test.assertIs(raised.exception.status, run.Status.NONFINITE)
        with test.assertRaisesRegex(_StepFailure, "Nonfinite coupled E/r"):
            run._problem.evaluate(run._accepted, mws.DT, build_tangent=False)
        test.assertFalse(run._control.failed)
        # A failed trial outside a step is rejected without leaving a failure behind.
        trials = len(run._variational["trials"])
        test.assertIsNone(run._trial_evaluation(mws.DT, device_result=True))
        test.assertEqual(
            run._variational["trials"][trials:], [{"accepted": False, "domain_failure": "Nonfinite coupled E/r"}]
        )
        test.assertFalse(run._control.failed)
        # The method the loop calls reports the same failure through the control record instead.
        test.assertIsNone(run._problem.evaluate_accepted(mws.DT))
        test.assertEqual(run._control.phase, "evaluate")
        test.assertEqual(run._control.take(), (run.Status.NONFINITE, "Nonfinite coupled E/r"))
    energy, residual, _ = run._evaluate(run._accepted, mws.DT, build_tangent=False, device_result=True)
    test.assertTrue(np.isfinite(energy))
    # The assessment raises as well; tools wrap it through ``iteration.measure``.
    nan_packet = lambda packet: (packet["merit_square"].fill(np.nan), packet)[1]  # noqa: E731
    with _returning(iteration_device, "assessment", nan_packet):
        with test.assertRaisesRegex(_StepFailure, "Nonfinite convergence summary") as raised:
            run._problem.assess(residual, run._reference_device)
        test.assertIs(raised.exception.status, run.Status.NONFINITE)
        with test.assertRaisesRegex(_StepFailure, "Nonfinite convergence summary"):
            iteration.measure(run, residual, run._reference_device, None)
        test.assertFalse(run._control.failed)
    # A contact overflow of an outside trial evaluation raises, also while a failure is pending.
    contact = run._contact.evaluate

    def overflowing(*args, **kwargs):
        contact(*args, **kwargs)
        raise _StepFailure(run.Status.CONTACT_OVERFLOW, "outside overflow fixture")

    for pending in (False, True):
        if pending:
            run._control.fail(run.Status.NONFINITE, "pending fixture", "assess")
        trials = len(run._variational["trials"])
        with patch.object(run._contact, "evaluate", overflowing):
            with test.assertRaisesRegex(_StepFailure, "outside overflow fixture") as raised:
                run._trial_evaluation(mws.DT, device_result=True)
        test.assertIs(raised.exception.status, run.Status.CONTACT_OVERFLOW)
        test.assertEqual(len(run._variational["trials"]), trials)
        test.assertEqual(run._control.failed, pending)
    test.assertEqual(run._control.take(), (run.Status.NONFINITE, "pending fixture"))
    # Assembly: raising for outside callers, recorded for the loop.
    with _flag_tangent(run):
        with test.assertRaisesRegex(_StepFailure, "Invalid tet tangent") as raised:
            run._assemble(0, device_result=True)
        test.assertIs(raised.exception.status, run.Status.TET_PROJECTION_FAILURE)
        test.assertFalse(run._control.failed)
        test.assertIsNone(run._problem.linearize(0))
        test.assertEqual(run._control.phase, "assemble")
        test.assertEqual(run._control.take(), (run.Status.TET_PROJECTION_FAILURE, "Invalid tet tangent"))
    test.assertIsNotNone(run._assemble(0, device_result=True)[1])
    # Linear statuses.
    status = MonolithicLinearStatus
    with test.assertRaisesRegex(_StepFailure, "NON_POSITIVE_PIVOT") as raised:
        run._require_linear(status.NON_POSITIVE_PIVOT)
    test.assertIs(raised.exception.status, run.Status.PRECONDITIONER_FACTORIZATION_FAILED)
    test.assertEqual(run._linear_failure(status.MAX_ITERATIONS), (run.Status.LINEAR_MAX_ITERATIONS, "MAX_ITERATIONS"))
    test.assertEqual(run._linear_failure(status.INVALID_DIAGONAL), (run.Status.NONFINITE, "INVALID_DIAGONAL"))
    test.assertIsNone(run._linear_failure(status.SUCCESS))
    run._require_linear(status.SUCCESS)
    for contract in (status.STALE_GENERATION, status.INVALID_ARGUMENT, status.PRECONDITIONER_NOT_FACTORED):
        for entry in (run._linear_failure, run._require_linear):
            with test.assertRaisesRegex(ValueError, f"Invalid linear workspace contract: {contract.name}"):
                entry(contract)
    test.assertFalse(run._control.failed)
    # The control itself.
    record = run._control
    with test.assertRaisesRegex(ValueError, "Unknown failure phase"):
        record.fail(run.Status.NONFINITE, "x", "elsewhere")
    test.assertIsNone(record.fail(run.Status.NONFINITE, "first", "evaluate"))
    record.fail(run.Status.TET_INVERSION, "second", "assemble")
    test.assertEqual((record.status, record.message, record.phase), (run.Status.NONFINITE, "first", "evaluate"))
    with test.assertRaisesRegex(_StepFailure, "first"):
        record.raise_failure()
    test.assertFalse(record.failed)
    record.fail(run.Status.NONFINITE, "third", "assess")
    record.end_step()
    test.assertEqual((record.failed, record.phase), (False, "none"))


def test_trial_decisions_conclude_cleanly(test, device):
    """A non-finite trial raises from the loop, and every way a step ends leaves all worlds accepting."""
    for precision in PRECISIONS:
        run, control, state = _basic(device, precision)
        mask, criterion = run._problem.accept_mask, run._criterion
        assess = criterion.assess

        def nonfinite(array, *args, assess=assess, run=run, criterion=criterion, **kwargs):
            result = assess(array, *args, **kwargs)
            # The trial's merit is assessed outside every captured graph, on the trial residual.
            if array is run._complete_r:
                criterion.square_sum.fill_(np.nan)
            return result

        with test.subTest(precision=precision, case="nonfinite trial"):
            before = _snapshot(state)
            with patch.object(criterion, "assess", nonfinite):
                with test.assertRaisesRegex(ValueError, "^Nonfinite variational trial$"):
                    run.step(state, state, control, dt=mws.DT)
            # The trial that raised left no record, and the step restored its input.
            test.assertEqual(run._variational["trials"], [])
            test.assertTrue(run.last_stats.rolled_back)
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(state, name).numpy(), value, err_msg=name)
            np.testing.assert_array_equal(mask.numpy(), 1)
        with test.subTest(precision=precision, case="invalid trial"):
            decide = iteration.decide_trial

            def invalid(solver, residual, eps, decide=decide):
                return decide(solver, residual, eps)._replace(status=iteration_device.TRIAL_INVALID)

            before = _snapshot(state)
            with patch.object(iteration, "decide_trial", invalid):
                with test.assertRaisesRegex(ValueError, "^Invalid variational acceptance parameters$"):
                    run.step(state, state, control, dt=mws.DT)
            test.assertEqual(run._variational["trials"], [])
            test.assertTrue(run.last_stats.rolled_back)
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(state, name).numpy(), value, err_msg=name)
            np.testing.assert_array_equal(mask.numpy(), 1)
        with test.subTest(precision=precision, case="every trial rejected"):
            with steer_trials(lambda index, trial: False):
                run.step(state, state, control, dt=mws.DT)
            test.assertEqual(run.last_stats.failure_reason, EXHAUSTED)
            test.assertTrue(run.last_stats.variational["trials"])
            np.testing.assert_array_equal(mask.numpy(), 1)
        with test.subTest(precision=precision, case="recorded failure after a rejection"):
            # The first trial is rejected; the contact evaluation of the second one overflows.
            contact, seen = run._contact.evaluate, [0]

            def overflowing(*args, contact=contact, seen=seen, run=run, **kwargs):
                contact(*args, **kwargs)
                seen[0] += 1
                if seen[0] == 3:
                    raise _StepFailure(run.Status.CONTACT_OVERFLOW, "second trial overflow fixture")

            with steer_trials(lambda index, trial: False), patch.object(run._contact, "evaluate", overflowing):
                run.step(state, state, control, dt=mws.DT)
            test.assertEqual(run.last_stats.failure_reason, "second trial overflow fixture")
            test.assertEqual([trial["accepted"] for trial in run.last_stats.variational["trials"]], [False])
            np.testing.assert_array_equal(mask.numpy(), 1)
        with test.subTest(precision=precision, case="exception after a rejection"):
            decide = iteration.decide_trial

            def raising(solver, residual, eps, decide=decide):
                solver._problem.force_trial(decide(solver, residual, eps), False)
                test.assertEqual(int(solver._problem.accept_mask.numpy()[0]), 0)
                raise _StepFailure(solver.Status.NONFINITE, "decision fixture")

            with patch.object(iteration, "decide_trial", raising):
                run.step(state, state, control, dt=mws.DT)
            test.assertEqual(run.last_stats.failure_reason, "decision fixture")
            np.testing.assert_array_equal(mask.numpy(), 1)
        with test.subTest(precision=precision, case="the next step"):
            run.step(state, state, control, dt=mws.DT)
            test.assertTrue(run.last_stats.converged, run.last_stats)
            test.assertTrue(any(trial["accepted"] for trial in run.last_stats.variational["trials"]))


def test_trial_decision_outside_a_step(test, device):
    """Outside a step the trial decision is written to the acceptance mask, and ``accept`` copies by it."""
    for precision in PRECISIONS:
        run, _control, _state = _basic(device, precision)
        problem, decisions = run._problem, run._decisions
        native = run._numpy_dtype
        eps = native(np.finfo(native).eps)

        def pairs(run=run):
            fields = run._states.copy_fields(run._trial, run._accepted)
            return [(name, source.numpy(), target.numpy()) for name, source, target, _ in fields]

        run._take_trial(native(0.5), mws.DT)
        test.assertIsNotNone(run._trial_evaluation(mws.DT, device_result=True))
        np.testing.assert_array_equal(problem.accept_mask.numpy(), 1)
        trial = problem.trial_packet(run._accepted_r, eps)
        with test.subTest(precision=precision):
            test.assertTrue(trial.inside)
            # The fixture's trial differs from the accepted iterate, so a copy is visible.
            test.assertTrue(any(not np.array_equal(source, target) for _, source, target in pairs()))
            np.testing.assert_array_equal(problem.accept_mask.numpy(), int(trial.accepted))
            # A rejection: nothing is copied, and the stagnation flag stays as it was. It is read only by
            # the assessment after an acceptance, which writes it first.
            decisions.small.fill_(1)
            rejected = problem.force_trial(trial, False)
            test.assertFalse(rejected.accepted)
            test.assertEqual((rejected.armijo, rejected.resnorm, rejected.improved), (False, False, False))
            np.testing.assert_array_equal(problem.accept_mask.numpy(), 0)
            np.testing.assert_array_equal(decisions.small.numpy(), 1)
            before = [target.copy() for _, _, target in pairs()]
            problem.accept()
            for (name, _, target), kept in zip(pairs(), before, strict=True):
                np.testing.assert_array_equal(target, kept, err_msg=name)
            # An acceptance: every field is copied, and the flag follows the trial.
            for flag in (True, False):
                accepted = problem.force_trial(trial, True, unrepresentable=flag)
                test.assertTrue(accepted.accepted)
                test.assertEqual(accepted.unrepresentable, flag)
                np.testing.assert_array_equal(problem.accept_mask.numpy(), 1)
                np.testing.assert_array_equal(decisions.small.numpy(), int(flag))
            problem.accept()
            for name, source, target in pairs():
                np.testing.assert_array_equal(target, source, err_msg=name)
            # A trial outside its chart cannot be forced.
            outside = trial._replace(status=iteration_device.TRIAL_OUTSIDE)
            test.assertFalse(outside.inside)
            problem.accept_mask.fill_(0)
            test.assertIs(problem.force_trial(outside, True), outside)
            np.testing.assert_array_equal(problem.accept_mask.numpy(), 0)
            # Limits of a direction qualified outside the loop are written as given, by group name.
            names = [name for name, _ in problem.blocks]
            given = {name: native(index + 2) * native(1e-3) for index, name in enumerate(reversed(names))}
            problem.force_limits(given)
            np.testing.assert_array_equal(
                decisions.limits.numpy(), np.array([given[name] for name in names], dtype=native)
            )
            for bad in (None, [1.0], {**given, "elsewhere": 2.0}, dict.fromkeys(names[:-1], 1.0)):
                with test.assertRaisesRegex(ValueError, "Direction limits must name the groups"):
                    problem.force_limits(bad)
            np.testing.assert_array_equal(
                decisions.limits.numpy(), np.array([given[name] for name in names], dtype=native)
            )


def test_packets_match_separate_reads(test, device):
    """The evaluation and trial packets carry exactly the values the separate reads return."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            run, _, _ = _basic(device, precision)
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
            trial = problem.trial_packet(residual, eps)
            # The separate reads of the same device state.
            test.assertEqual(trial.inside, problem.domain(run._accepted, run._trial))
            expected_merit = problem.merit()
            effective = problem.difference(run._accepted, run._trial)
            expected_slope, expected_weighted, expected_moved = problem.trial_summary(residual, effective)
            for value, expected in (
                (trial.merit, expected_merit),
                (trial.slope_dot, expected_slope),
                (trial.weighted, expected_weighted),
                (trial.slope, expected_slope / native(0.5)),
            ):
                test.assertIs(type(value), native)
                test.assertEqual(value.tobytes(), expected.tobytes())
            test.assertEqual(trial.moved.dtype, expected_moved.dtype)
            test.assertEqual(trial.moved.tobytes(), expected_moved.tobytes())
            test.assertEqual(trial.unrepresentable, problem.unrepresentable(effective, eps))
            test.assertTrue(trial.inside)
            test.assertFalse(trial.unrepresentable)
            test.assertNotEqual(float(trial.slope_dot), 0.0)
            # The decision reached the mask that the acceptance copies by.
            test.assertEqual(bool(problem.accept_mask.numpy()[0]), trial.accepted)
            # A trial outside a chart and a step below the coordinate rounding are seen through the packet.
            turned = np.zeros(run._delta.size, dtype=native)
            turned[run._linear.q_rows.numpy()] = 4.0  # two radians at alpha 0.5: beyond the joint chart
            run._delta.assign(turned)
            run._take_trial(native(0.5), mws.DT)
            outside = problem.trial_packet(residual, eps)
            test.assertFalse(outside.inside or outside.accepted)
            test.assertFalse(problem.accept_mask.numpy()[0])
            test.assertFalse(problem.domain(run._accepted, run._trial))
            # A trial outside its chart cannot be forced.
            test.assertIs(problem.force_trial(outside, True), outside)
            test.assertFalse(problem.accept_mask.numpy()[0])
            run._delta.zero_()
            run._take_trial(native(0.5), mws.DT)
            problem.evaluate_trial(mws.DT)
            still = problem.trial_packet(residual, eps)
            test.assertTrue(still.unrepresentable)
            # Forcing a decision writes it, and what an accepted step hands on, back to the device.
            forced = problem.force_trial(still, not still.accepted, unrepresentable=False)
            test.assertEqual(forced.accepted, not still.accepted)
            test.assertEqual(bool(problem.accept_mask.numpy()[0]), forced.accepted)
            test.assertEqual((forced.armijo, forced.resnorm, forced.improved), (forced.accepted,) * 3)
            test.assertIs(problem.force_trial(forced, forced.accepted), forced)
            problem.force_trial(forced, True, unrepresentable=True)
            test.assertEqual(int(run._decisions.small.numpy()[0]), 1)
            problem.force_trial(forced, True, unrepresentable=False)
            test.assertEqual(int(run._decisions.small.numpy()[0]), 0)


def test_reads_per_evaluation_and_trial(test, device):
    """One read per evaluation and one per trial summary; the loop makes no other trial read."""
    run, control, state = _basic(device)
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
    # The decisions are read with the packets that existed before: one per assessment (each follows an
    # assembly) and one per direction that reached its posterior check.
    test.assertEqual(sites[("iteration_device.py", "assessment")], stats.matrix_assembly_count)
    attempts = stats.variational["linear_direction_attempts"]
    test.assertEqual(sites[("iteration_device.py", "posterior")], sum(a["failure_reason"] is None for a in attempts))
    # The whole step of this scene: 110 reads on CPU before the packets were merged, 71 after the
    # publication and the step's generation joined the packets (the inertia check, the candidate's
    # contact forces and the preparation's two generation reads are no longer reads of their own). The count follows
    # the step's work and the device (the CPU sparse build reads its status once per build), so it is
    # pinned per device for the step this fixture takes; a new blocking read anywhere in the step fails here.
    work = (stats.nonlinear_iterations, stats.matrix_assembly_count, stats.line_search_iterations)
    test.assertEqual(work, (2, 4, 2))
    builds = sites[("bsr_reduction.py", "_build")]
    test.assertEqual(builds, 0 if device.is_cuda else stats.matrix_assembly_count)
    # Finishing an assembly reads twice: the counts that size its launches, then the result. The
    # builders do not wait for the triplet validation, whose outcome comes with the result.
    test.assertEqual(sites[("linear.py", "finalize_assembly")], 2 * stats.matrix_assembly_count)
    # The state and input checks run on the device. A step reads their outcome twice: once before it
    # starts (the incoming state and the inputs, in one packet) and once for the publication, which
    # holds the candidate's inertia, its contact forces and the published state's checks. The step's
    # generation comes with the first packet. No check reads a payload.
    test.assertEqual(sites[("state_checks.py", "read")], 2)
    test.assertEqual(sites[("articulation.py", "validate_inertia")], 0)
    test.assertEqual(sites[("solver_monolithic.py", "_prepare_step")], 0)
    test.assertEqual(sites[("solver_monolithic.py", "_finish_candidate")], 0)
    for site in sites:
        test.assertNotIn(site[0], ("rigid.py", "floating.py", "articulation_state.py", "coupled_state.py"), site)
    # The linear statuses: the scaling's is read after each assembly; the factorization's comes with the
    # result of the solve that follows it and is not read (two reads fewer in this step: 71 to 69).
    test.assertEqual(sites[("linear.py", "_read_status")], stats.matrix_assembly_count)
    test.assertEqual(sum(sites.values()), 65 + builds, sorted(sites.items()))


def _pivot_failures(run, calls):
    """Return a patch that leaves a failed pivot on the device after the given factorizations of a step.

    ``calls`` holds the numbers (from 1) of the factorizations to fail, or
    ``None`` for every one. The factorization runs as it does; then its status
    is set as its kernels set it for a block without a factor. Nothing on the
    host is told: the loop learns of it from the solve that follows.
    """
    linear = run._linear
    original, count = linear._factor_actor_device, [0]

    def failing(pivot_tolerance):
        original(pivot_tolerance)
        count[0] += 1
        if calls is None or count[0] in calls:
            linear._status.fill_(int(MonolithicLinearStatus.NON_POSITIVE_PIVOT))

    return patch.object(linear, "_factor_actor_device", failing)


def test_failed_factorization_is_reported_by_its_solve(test, device):
    """A factorization that fails on the device sends the loop to the next regularization.

    The loop does not read the factorization's status. The solve that
    follows enters no world, runs no iteration and reports the failed pivot;
    its attempt is listed with that status, and the next regularization is
    tried. A step whose every factorization fails exhausts the regularizations
    without a trial.
    """
    pivot = MonolithicLinearStatus.NON_POSITIVE_PIVOT.name
    for precision in PRECISIONS:
        plain, plain_control, plain_state = _basic(device, precision, publish_policy="strict")
        mws.set_control(plain_control, "basic", [0], 1)
        plain.step(plain_state, plain_state, plain_control, dt=mws.DT)
        expected = plain.last_stats
        run, control, state = _basic(device, precision, publish_policy="strict")
        levels = len(run._config.regularization_values)
        mws.set_control(control, "basic", [0], 1)
        # What the workspace has counted when each solve returns: (factorizations, failed ones, last status).
        linear, counted = run._linear, []
        solve = linear.solve_pcg

        def reporting(*args, solve=solve, linear=linear, counted=counted, **kwargs):
            result = solve(*args, **kwargs)
            counted.append((linear.factor_setup_count, linear.factor_failure_count, linear.factor_last_status))
            return result

        with (
            test.subTest(precision=precision, case="first factorization"),
            _pivot_failures(run, {1}),
            patch.object(linear, "solve_pcg", reporting),
        ):
            run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            attempts = stats.variational["linear_direction_attempts"]
            # The failed attempt is listed: no iteration, the pivot's status, and the step's first retry.
            test.assertEqual(
                (attempts[0]["iteration"], attempts[0]["retry"], attempts[0]["status"], attempts[0]["iterations"]),
                (0, 0, pivot, 0),
            )
            test.assertEqual(attempts[0]["failure_reason"], run.Status.PRECONDITIONER_FACTORIZATION_FAILED.value)
            test.assertEqual((attempts[1]["iteration"], attempts[1]["retry"], attempts[1]["status"]), (0, 1, "SUCCESS"))
            test.assertEqual(stats.regularization_retries, 1)
            # The step still converges, by the next regularization: another path than the unfailed step.
            test.assertTrue(stats.converged, stats)
            test.assertTrue(expected.converged and expected.regularization_retries == 0, expected)
            # The workspace counts the failure when the solve reports it, and the next factorization as good.
            test.assertEqual(counted[0], (1, 1, MonolithicLinearStatus.NON_POSITIVE_PIVOT))
            test.assertEqual(counted[1], (2, 1, MonolithicLinearStatus.SUCCESS))
            _assert_record(test, run, published=True, phase="none")
        with test.subTest(precision=precision, case="every factorization"), _pivot_failures(run, None):
            run.step(state, state, control, dt=mws.DT)
            stats = run.last_stats
            test.assertEqual((stats.status, stats.failure_reason), (run.Status.REGULARIZATION_EXHAUSTED, EXHAUSTED))
            test.assertEqual(stats.regularization_retries, levels - 1)
            test.assertEqual(stats.line_search_iterations, 0)
            attempts = stats.variational["linear_direction_attempts"]
            test.assertEqual(len(attempts), levels)
            test.assertEqual({a["status"] for a in attempts}, {pivot})
            test.assertEqual({a["iterations"] for a in attempts}, {0})
            test.assertEqual(stats.linear_iterations, 0)
            _assert_record(test, run, published=False, phase="iterate")
        # After the failures the solver steps as before.
        run.step(state, state, control, dt=mws.DT)
        test.assertTrue(run.last_stats.converged, run.last_stats)


def test_factorization_status_rides_in_the_solve(test, device):
    """The loop does not read the factorization's status: the solve reports it with its result packet.

    The scaling's status is read after each assembly, which has no solve of
    its own to report it; the factorization that holds a direction back is
    known to the host only from the solve that follows, and the worlds it
    failed stay out of that solve.
    """
    for precision in ("fp64", "fp32"):
        run, control, state = _basic(device, precision)
        linear = run._linear
        factory, scaling = linear._status, linear._scaling_status
        seen, factorizations = {"factor": 0, "scaling": 0}, []
        original, factor = wp.array.numpy, linear.factor_actor_preconditioner

        def numpy(array, *args, factory=factory, scaling=scaling, seen=seen, original=original, **kwargs):
            if array is factory:
                seen["factor"] += 1
            elif array is scaling:
                seen["scaling"] += 1
            return original(array, *args, **kwargs)

        def recorded(*args, factor=factor, factorizations=factorizations, **kwargs):
            factorizations.append(kwargs)
            return factor(*args, **kwargs)

        with patch.object(wp.array, "numpy", numpy), patch.object(linear, "factor_actor_preconditioner", recorded):
            mws.set_control(control, "basic", [0], 1)
            run.step(state, state, control, dt=mws.DT)
        with test.subTest(precision=precision):
            # The fixture: the step factorizes, once for each regularization it tries, and reads the
            # scaling's status after each assembly.
            test.assertGreater(len(factorizations), 0)
            test.assertGreater(seen["scaling"], 0)
            # The factorization's status array is read nowhere in the step: each solve brings it back.
            test.assertEqual(seen["factor"], 0)
            test.assertTrue(all(call.get("read", True) is False for call in factorizations))
            test.assertFalse(linear._status_pending)
            test.assertTrue(all(s == MonolithicLinearStatus.SUCCESS for s in linear.world_statuses))


def test_validation_reads_with_native_actors(test, device):
    """With floating roots and rigid bodies a step still reads its checks twice and the inertia once."""
    model = mws.build_model("floating", [0], device=device)
    run = mws.make_solver(model, "floating", precision="fp32", use_cuda_graph=device.is_cuda)
    control, state = run.create_control(), run.create_state(dt=mws.DT)
    test.assertTrue(run._floating.count and run._rigid.count)
    for step in range(3):
        mws.set_control(control, "floating", [0], step)
        with _Reads() as reads:
            run.step(state, state, control, dt=mws.DT)
        test.assertFalse(run.last_stats.rolled_back, run.last_stats)
        if not step:
            continue  # The first step of a state builds its caches.
        sites = reads.sites
        with test.subTest(step=step):
            test.assertEqual(sites[("state_checks.py", "read")], 2, sorted(sites.items()))
            # The publication's packet holds the candidate's inertia with the rest; nothing else reads.
            test.assertEqual(sites[("articulation.py", "validate_inertia")], 0)
            # The roots' validation, snapshot and saturation bits and the rigid bodies' validation and
            # torque flag are in those packets: 43 reads of these two files in a step before.
            for site in sites:
                test.assertNotIn(site[0], ("rigid.py", "floating.py"), site)
        # The published saturation is the one the drive left on the device.
        test.assertEqual(run.last_stats.variational["floating_root_saturation"], run._floating.saturation_report())


class TestSolverStepControl(unittest.TestCase):
    pass


for function in (
    test_control_record,
    test_loop_failures_are_recorded,
    test_stagnation_and_linear_failures,
    test_exceptions_conclude_the_step,
    test_failed_trial_is_rejected,
    test_entries_outside_the_loop,
    test_trial_decisions_conclude_cleanly,
    test_trial_decision_outside_a_step,
    test_packets_match_separate_reads,
    test_reads_per_evaluation_and_trial,
    test_failed_factorization_is_reported_by_its_solve,
    test_factorization_status_rides_in_the_solve,
    test_validation_reads_with_native_actors,
):
    add_function_test(TestSolverStepControl, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
