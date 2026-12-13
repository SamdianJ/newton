# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Host reads of the problem layer (P10b W2a): one per evaluation and one per trial after its evaluation, each a
packet whose values match the device arrays it gathers.

A read is a ``numpy()`` of an array on the solver's device or a ``wp.copy`` from a CUDA array into host memory,
issued from ``problem.py``, ``iteration.py``, ``iteration_device.py`` or ``state_checks.py`` (the innermost such frame
of the call; the evaluation packet is read through the solver's checks). A read moved into another helper module or
done through ``array.assign`` would not be counted: the bound covers the problem layer's own reads. A round of
assembly and assessment (part c), a candidate refresh and a whole evaluation (part b: the contact pool, the contact
diagnostics and the contact producers' status) are bounded by their own tests, counting every module."""

import traceback
import unittest
import warnings
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import contact_pipeline, iteration, segment_graph, solver_monolithic
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, snapshot
from newton.tests.test_monolithic_solver_final_validation import CACHED_SCENES, cable, coupled, rigid
from newton.tests.unittest_utils import add_function_test, get_test_devices

PROBLEM_LAYER = {"problem.py", "iteration.py", "iteration_device.py", "state_checks.py"}
SCENES = {"coupled": coupled, "rigid": rigid}
#: Scenes whose rounds of assembly and assessment are bounded; cable gauges commit during the round.
ROUND_SCENES = {**SCENES, "cable": cable}


class ReadCounter:
    """Problem-layer reads per evaluation call and per trial (from ``candidate`` to the next trial, evaluation of
    the accepted iterate, assembly, candidate refresh or the end of the Newton loop)."""

    def __init__(self, run):
        self.run, self.device = run, run.model.device
        self.scopes, self.trial, self.reading = [], None, False
        self.evaluations, self.trials = [], []

    def _problem_site(self):
        for frame in reversed(traceback.extract_stack()[:-2]):
            name = Path(frame.filename).name
            if "warp" in Path(frame.filename).parts or frame.filename == __file__:
                continue
            return name in PROBLEM_LAYER
        return False

    def _count(self):
        if not self._problem_site():
            return
        if self.scopes and self.scopes[-1] == "evaluate":
            self.evaluations[-1] += 1
        elif not self.scopes and self.trial is not None:
            self.trials[self.trial] += 1

    def patches(self):
        counter, numpy_original, copy_original = self, wp.array.numpy, wp.copy

        def numpy(array, *args, **kwargs):
            if array.device == counter.device and not counter.reading:
                counter._count()
            # A device array's numpy() copies to the host itself; that copy is the same read.
            reading, counter.reading = counter.reading, True
            try:
                return numpy_original(array, *args, **kwargs)
            finally:
                counter.reading = reading

        def copy(dest, src, *args, **kwargs):
            device = getattr(src, "device", None)
            if device is not None and device.is_cuda and not dest.device.is_cuda and not counter.reading:
                counter._count()
            return copy_original(dest, src, *args, **kwargs)

        problem = self.run._problem

        def scoped(name, label, *, opens_trial=False, closes_trial=False, counts_evaluation=False):
            original = getattr(problem, name)

            def wrapper(*args, **kwargs):
                if closes_trial:
                    counter.trial = None
                if opens_trial:
                    counter.trials.append(0)
                    counter.trial = len(counter.trials) - 1
                if counts_evaluation:
                    counter.evaluations.append(0)
                counter.scopes.append(label)
                try:
                    return original(*args, **kwargs)
                finally:
                    counter.scopes.pop()

            return patch.object(problem, name, wrapper)

        iterate = iteration.iterate

        def iterate_scoped(*args, **kwargs):
            try:
                return iterate(*args, **kwargs)
            finally:
                counter.trial = None

        solve = iteration.solve_direction

        def solve_scoped(*args, **kwargs):
            counter.scopes.append("linear")
            try:
                return solve(*args, **kwargs)
            finally:
                counter.scopes.pop()

        return [
            patch.object(wp.array, "numpy", numpy),
            patch.object(wp, "copy", copy),
            scoped("evaluate", "evaluate", counts_evaluation=True),
            scoped("candidate", "candidate", opens_trial=True),
            scoped("evaluate_accepted", "evaluate_accepted", closes_trial=True),
            scoped("linearize", "assembly", closes_trial=True),
            scoped("assess", "assess", closes_trial=True),
            scoped("refresh", "refresh", closes_trial=True),
            patch.object(solver_monolithic, "iterate", iterate_scoped),
            patch.object(iteration, "solve_direction", solve_scoped),
        ]


def count_reads(build, device, steps=None):
    run, state, control, dt, default_steps = build(device)
    counter = ReadCounter(run)
    with ExitStack() as stack:
        for p in counter.patches():
            stack.enter_context(p)
        for _ in range(steps or default_steps):
            run.step(state, state, control, dt=dt)
    return counter


def test_one_read_per_evaluation(test, device):
    """Check flags, the reduced energy and min det F come back in one packet."""
    for name, build in SCENES.items():
        with test.subTest(scene=name):
            counter = count_reads(build, device)
            test.assertTrue(counter.evaluations)
            test.assertLessEqual(max(counter.evaluations), 1, (name, counter.evaluations))


def test_one_read_per_trial(test, device):
    """Domain, merit, step statistics and representability of a trial come back in one packet."""
    for name, build in SCENES.items():
        with test.subTest(scene=name):
            counter = count_reads(build, device)
            test.assertTrue(counter.trials)
            test.assertLessEqual(max(counter.trials), 1, (name, counter.trials))


def test_evaluation_packet_matches_its_sources(test, device):
    """The evaluation packet carries each value of the arrays it gathers, in place and in the solver precision (a
    shifted packet fails here)."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            run, state, control, dt, _ = coupled(device, precision)
            problem = run._problem
            evaluate = problem.evaluate
            seen = []

            def checked(state_, dt_, *, evaluate=evaluate, problem=problem, run=run, seen=seen, **options):
                energy, residual, absolute = evaluate(state_, dt_, **options)
                reduced = problem.energy_reduction.result.numpy()[0]
                np.testing.assert_equal((energy, absolute), (reduced[0], reduced[1]))
                test.assertEqual(type(energy), type(reduced[0]))
                test.assertEqual(run._metrics["min_det_f"], float(problem._min_det_f().numpy().min()))
                seen.append(energy)
                return energy, residual, absolute

            with patch.object(problem, "evaluate", checked):
                run.step(state, state, control, dt=dt)
            test.assertTrue(seen)


def test_trial_packet_matches_its_sources(test, device):
    """The trial packet carries the domain flag, merit square sum, group statistics and representability count in
    place: each returned value equals its source array."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            run, state, control, dt, _ = coupled(device, precision)
            problem, native = run._problem, run._numpy_dtype
            trial_metrics = problem.trial_metrics
            seen = []

            def checked(residual, eps, trial_metrics=trial_metrics, problem=problem, run=run, native=native, seen=seen):
                metrics = trial_metrics(residual, eps)
                test.assertEqual(metrics is None, bool(problem.domain_flags.numpy()[0]))
                if metrics is not None:
                    merit, dot, noise, _moved, small = metrics
                    criterion = run._criterion
                    sums = run._group_reduction.result.numpy()
                    square = criterion.square_sum.numpy()[0]
                    test.assertEqual(merit, native(np.sqrt(square / native(max(1, criterion.tau.size)))))
                    np.testing.assert_equal((dot, noise), (sums[0, 0], sums[0, 1]))
                    test.assertEqual(type(dot), type(sums[0, 0]))
                    test.assertEqual(small, not bool(run._unrepresentable.numpy()[0]))
                seen.append(metrics)
                return metrics

            with patch.object(problem, "trial_metrics", checked):
                for _ in range(2):
                    run.step(state, state, control, dt=dt)
            test.assertTrue(any(m is not None for m in seen))


def test_trial_that_left_a_domain_returns_none(test, device):
    """A trial whose domain check fails returns None, so the line search moves on to the next alpha."""
    run, state, control, dt, _ = coupled(device)
    run.step(state, state, control, dt=dt)
    problem = run._problem
    producer = problem.producers[0]
    domain = producer.domain

    def failing(solver, accepted, candidate, flags):
        domain(solver, accepted, candidate, flags)
        flags.fill_(1)

    run._delta.zero_()
    problem.candidate(1.0, dt)
    eps = np.finfo(run._numpy_dtype).eps
    test.assertIsNotNone(problem.trial_metrics(run._accepted_r, eps))
    # Eagerly, so the patched domain check runs instead of a captured graph.
    with patch.object(producer, "domain", failing), patch.object(run._graphs, "enabled", False):
        test.assertIsNone(problem.trial_metrics(run._accepted_r, eps))


def test_failed_check_reports_its_own_status(test, device):
    """A check flag read from the packet raises that check's status, binding and message source."""
    run, state, control, dt, _ = coupled(device)
    problem = run._problem
    run.step(state, state, control, dt=dt)
    judge = problem._judge_evaluation
    for index, (_source, statuses, _message) in enumerate(problem.checks, 1):
        code = next(iter(statuses), 1)

        def flagged(state_, values, check_physical_bound, index=index, code=code):
            values = np.array(values, copy=True)
            values[index] = code
            return judge(state_, values, check_physical_bound)

        with test.subTest(check=index), patch.object(problem, "_judge_evaluation", flagged):
            with test.assertRaises(_StepFailure) as raised:
                problem.evaluate(run._accepted, dt, build_tangent=False)
            test.assertIs(raised.exception.check, problem._check_bindings[index - 1])
            test.assertEqual(raised.exception.code, code)
            test.assertEqual(raised.exception.status, statuses.get(code, run.Status.NONFINITE))
            test.assertFalse(raised.exception.concurrent)
            # The message still comes from the failed check's own source, read on this failure path only.
            source, _, message = problem.checks[index - 1]
            values = tuple(int(value) for value in source.numpy())
            expected = message(run, source) if callable(message) else f"{message}: {list(values)}"
            test.assertEqual(str(raised.exception), expected)


def reads_per_round(run, steps, state, control, dt):
    """Blocking reads in each round of assembly and assessment, from ``problem.linearize`` to the end of
    ``problem.assess`` (any module: assembly flags, counts, triplets, built values, scaling and the assessment), for
    the rounds that capture no new CUDA graph (a segment's first, uncaptured run reads what its replays do not), and
    the number of rounds, captured or not."""
    device, problem = run.model.device, run._problem
    rounds, active, reading, captured, total = [], [False], [False], [False], [0]
    numpy_original, copy_original = wp.array.numpy, wp.copy
    linearize, assess = problem.linearize, problem.assess
    run_segment = segment_graph._SegmentGraphCache.run

    def segment(cache, name, *args, **kwargs):
        before = cache.captures[name]
        try:
            return run_segment(cache, name, *args, **kwargs)
        finally:
            captured[0] |= cache.captures[name] != before

    def numpy(array, *args, **kwargs):
        if active[0] and array.device == device and not reading[0]:
            rounds[-1] += 1
        previous, reading[0] = reading[0], True
        try:
            return numpy_original(array, *args, **kwargs)
        finally:
            reading[0] = previous

    def copy(dest, src, *args, **kwargs):
        if active[0] and src.device.is_cuda and not dest.device.is_cuda and not reading[0]:
            rounds[-1] += 1
        return copy_original(dest, src, *args, **kwargs)

    def counted_linearize(*args, **kwargs):
        rounds.append(0)
        active[0], captured[0] = True, False
        return linearize(*args, **kwargs)

    def counted_assess(*args, **kwargs):
        try:
            return assess(*args, **kwargs)
        finally:
            active[0] = False
            total[0] += 1
            if captured[0]:
                rounds.pop()

    with (
        patch.object(wp.array, "numpy", numpy),
        patch.object(wp, "copy", copy),
        patch.object(segment_graph._SegmentGraphCache, "run", segment),
        patch.object(problem, "linearize", counted_linearize),
        patch.object(problem, "assess", counted_assess),
    ):
        for _ in range(steps):
            run.step(state, state, control, dt=dt)
    return rounds, total[0]


def reads_per_call(run, steps, state, control, dt, name):
    """Blocking reads (any module) in each outermost call of ``problem.<name>`` that captures no new CUDA graph, the
    spatial trial-cache misses in each of those calls, and the number of calls, captured or not."""
    device, problem = run.model.device, run._problem
    calls, misses, depth, reading, captured, total = [], [], [0], [False], [False], [0]
    numpy_original, copy_original = wp.array.numpy, wp.copy
    original = getattr(problem, name)
    run_segment = segment_graph._SegmentGraphCache.run
    matches = contact_pipeline._TrialContactBuffers.matches

    def counted_matches(cache, *args, **kwargs):
        before = calls[-1] if depth[0] else 0
        result = matches(cache, *args, **kwargs)
        # A miss that compared the inputs read once (a structural mismatch returns before any read).
        if depth[0] and not result and calls[-1] > before:
            misses[-1] += 1
        return result

    def segment(cache, key, *args, **kwargs):
        before = cache.captures[key]
        try:
            return run_segment(cache, key, *args, **kwargs)
        finally:
            captured[0] |= cache.captures[key] != before

    def numpy(array, *args, **kwargs):
        if depth[0] and array.device == device and not reading[0]:
            calls[-1] += 1
        previous, reading[0] = reading[0], True
        try:
            return numpy_original(array, *args, **kwargs)
        finally:
            reading[0] = previous

    def copy(dest, src, *args, **kwargs):
        if depth[0] and src.device.is_cuda and not dest.device.is_cuda and not reading[0]:
            calls[-1] += 1
        return copy_original(dest, src, *args, **kwargs)

    def scoped(*args, **kwargs):
        if not depth[0]:
            calls.append(0)
            misses.append(0)
            captured[0] = False
        depth[0] += 1
        try:
            return original(*args, **kwargs)
        finally:
            depth[0] -= 1
            if not depth[0]:
                total[0] += 1
                if captured[0]:
                    calls.pop()
                    misses.pop()

    with (
        patch.object(wp.array, "numpy", numpy),
        patch.object(wp, "copy", copy),
        patch.object(segment_graph._SegmentGraphCache, "run", segment),
        patch.object(contact_pipeline._TrialContactBuffers, "matches", counted_matches),
        patch.object(problem, name, scoped),
    ):
        for _ in range(steps):
            run.step(state, state, control, dt=dt)
    return calls, misses, total[0]


def bounded_reads(test, device, name, limits):
    for scene, limit in limits.items():
        for precision in ("fp64", "fp32"):
            with test.subTest(scene=scene, precision=precision):
                run, state, control, dt, steps = {**ROUND_SCENES, **CACHED_SCENES}[scene](device, precision)
                # Twice the scene's steps: on CUDA the first ones capture their graph variants.
                calls, misses, total = reads_per_call(run, 2 * steps, state, control, dt, name)
                test.assertGreaterEqual(2 * len(calls), total, f"{len(calls)} of {total} calls without a capture")
                # A trial-cache miss reads its comparison besides the reads of the evaluation it then makes.
                test.assertLessEqual(max(r - m for r, m in zip(calls, misses, strict=True)), limit, (calls, misses))


def test_one_read_per_candidate_refresh(test, device):
    """A spatial candidate refresh reads once: the query count (it chooses the sort span) with the selection flags,
    the mode counts (they choose the evaluation batches) and the dropped candidates. Cable contact reads its own
    candidate count, which bounds its work."""
    bounded_reads(test, device, "refresh", {"coupled": 1, "rigid": 1, "cable": 2})


def test_two_reads_per_evaluation(test, device):
    """An evaluation reads twice: the contact pool counts (they choose its finishing sorts), then the evaluation
    packet with the contact diagnostics, the status of every contact producer and the cable gauge summary. Where
    spatial contact keeps its trial's results (CUDA FP32 rigid-only scenes beyond 8192 contact samples; here a box
    built with small contact batches), the evaluation of the accepted trial first compares its inputs with that
    trial's (structural): equal inputs skip the contact evaluation and its pool counts (two reads), different ones
    read three times; the bound allows the comparison of each miss."""
    bounded_reads(test, device, "evaluate", {"coupled": 2, "rigid": 2, "cable": 2, "cached box": 2})


def test_contact_failures_keep_their_order(test, device):
    """An incomplete contact evaluation, invalid contact records of a later producer, a nonfinite residual and an
    incompatible cable spin fail the step with their own status and reason; with several, the first in the original
    order (the contact producers in their order, the evaluation's own checks, then the cable gauge) reports, also
    when a later producer raises on the host. The contact pool diagnostics are recorded as read directly."""

    def dropped(run):
        # Built with one contact factor: the spatial pool drops complete contacts.
        return []

    def angular(run):
        producer = next(p for p in run._problem.interactions if hasattr(p, "friction"))
        friction = producer.friction
        evaluate = friction.evaluate

        def invalid(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            friction.pool.status[2:3].fill_(1)
            return result

        return [patch.object(friction, "evaluate", invalid)]

    def angular_raises(run):
        producer = next(p for p in run._problem.interactions if hasattr(p, "friction"))
        return [patch.object(producer.friction, "evaluate", side_effect=ValueError("injected host error"))]

    def cable_records(run):
        contact = run._cable_contact
        evaluate = contact.evaluate

        def invalid(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            contact.pool.status[2:3].fill_(1)
            return result

        return [patch.object(contact, "evaluate", invalid)]

    def spin(run):
        graphs, gauges = run._graphs, run._gauges
        launch = graphs.run

        def incompatible(name, *args, **kwargs):
            result = launch(name, *args, **kwargs)
            if name == "cable_gauge_qualify":
                gauges.summary.fill_(1.0)
            return result

        return [patch.object(graphs, "run", incompatible)]

    def nonfinite(run):
        producer = run._problem.interactions[-1]
        evaluate = producer.evaluate

        def poisoned(solver, state, dt, residual, **kwargs):
            evaluate(solver, state, dt, residual, **kwargs)
            residual[:1].fill_(float("nan"))

        return [patch.object(producer, "evaluate", poisoned)]

    overflow = ("CONTACT_OVERFLOW", "Incomplete contact evaluation")
    angular_records = ("NONFINITE", "Invalid angular friction records")
    cable_invalid = ("NONFINITE", "Invalid cable contact records")
    residual = ("NONFINITE", "Nonfinite coupled E/r")
    incompatible = ("CABLE_SPIN_INCOMPATIBLE", "Cable common-angle mode has incompatible net torque")
    cases = (
        (rigid, "dropped", (dropped,), overflow),
        (rigid, "angular", (angular,), angular_records),
        (rigid, "nonfinite", (nonfinite,), residual),
        (rigid, "dropped before angular", (dropped, angular), overflow),
        (rigid, "dropped before a host error", (dropped, angular_raises), overflow),
        (rigid, "dropped before nonfinite", (dropped, nonfinite), overflow),
        (rigid, "angular before nonfinite", (angular, nonfinite), angular_records),
        (cable, "spin", (spin,), incompatible),
        (cable, "cable records before spin", (cable_records, spin), cable_invalid),
        (cable, "nonfinite before spin", (nonfinite, spin), residual),
    )
    for precision in ("fp64", "fp32"):
        for build, name, injections, (status, reason) in cases:
            with test.subTest(precision=precision, case=name):
                options = {"contact_factor_capacity": 1} if dropped in injections else {}
                run, state, control, dt, _ = build(device, precision, **options)
                before = snapshot(state)
                with ExitStack() as stack:
                    caught = stack.enter_context(warnings.catch_warnings(record=True))
                    warnings.simplefilter("always")
                    for injection in injections:
                        for p in injection(run):
                            stack.enter_context(p)
                    run.step(state, state, control, dt=dt)
                stats = run.last_stats
                test.assertTrue(stats.rolled_back, stats)
                test.assertEqual(stats.status, run.Status[status], stats)
                test.assertIn(reason, stats.failure_reason)
                assert_snapshot(test, state, before)
                if dropped in injections:
                    pool = run._variational["contact_pool"]
                    test.assertTrue(pool["tainted"], pool)
                    test.assertGreater(pool["dropped"], 0, pool)
                    test.assertTrue(
                        any(
                            issubclass(w.category, RuntimeWarning) and "Contact capacity exceeded" in str(w.message)
                            for w in caught
                        ),
                        [str(w.message) for w in caught],
                    )
    # A published step records the diagnostics of its last evaluation, as a direct read finds them.
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision, case="diagnostics"):
            run, state, control, dt, _ = rigid(device, precision)
            run.step(state, state, control, dt=dt)
            test.assertFalse(run.last_stats.rolled_back, run.last_stats)
            test.assertEqual(run._variational["contact_pool"], run._contact.evaluation_diagnostics())


def test_two_reads_per_assembly_and_assessment(test, device):
    """A round of assembly and assessment reads twice: the assembly flags, counts and triplet checks before the
    build (the counts choose it), then the built values, the scaling and the assessment together. On CPU the fixed
    internal reduction also reads its own status to choose the native sort (not a device synchronization)."""
    limit = 2 if device.is_cuda else 3
    for name, build in ROUND_SCENES.items():
        for precision in ("fp64", "fp32"):
            with test.subTest(scene=name, precision=precision):
                run, state, control, dt, steps = build(device, precision)
                rounds, total = reads_per_round(run, steps, state, control, dt)
                # Most rounds replay their graphs: the bound must not shrink to a few rounds.
                test.assertGreaterEqual(2 * len(rounds), total, f"{len(rounds)} of {total} rounds without a capture")
                test.assertLessEqual(max(rounds), limit, rounds)


def test_assembly_failures_keep_their_order(test, device):
    """An assembly flag, a buffer overflow, an invalid triplet (index or value), a failed BSR build, nonfinite built
    values and a failed scaling fail the step with their own status and reason, word for word as before their reads
    were batched; with several, the first in the original order (flag, buffer counts, triplets, build, built values,
    scaling) reports. A failed round leaves no valid scaling: the scaled operator refuses to run."""

    def assembly_flag(run):
        problem = run._problem
        flag = wp.ones(1, dtype=int, device=run.model.device)
        owner = SimpleNamespace(flag=flag)
        binding = (owner, "flag", {None: run.Status.NONFINITE}, "injected assembly flag")
        return [
            patch.object(problem, "_assembly_bindings", (*problem._assembly_bindings, binding)),
            patch.object(
                problem,
                "assembly_flags",
                wp.zeros(len(problem._assembly_bindings) + 1, dtype=int, device=run.model.device),
            ),
        ]

    def before_finalize(run, action):
        linear = run._linear
        finalize = linear.finalize_assembly

        def hooked(*args, **kwargs):
            action(linear)
            return finalize(*args, **kwargs)

        return [patch.object(linear, "finalize_assembly", hooked)]

    def triplet(run):
        # A fixed-slot kernel writes raw arrays; the first global triplet now names no row.
        return before_finalize(run, lambda linear: linear._global.rows[:1].fill_(-1))

    def triplet_value(run):
        return before_finalize(run, lambda linear: linear._global.values[:1].fill_(float("nan")))

    def overflow(run):
        return before_finalize(run, lambda linear: linear._global.count.fill_(linear._global.capacity + 1))

    def build_failure(run):
        return [
            patch.object(reduction, "build", side_effect=RuntimeError("injected build failure"))
            for reduction in run._linear._fixed_bsr or ()
        ]

    def built_values(run):
        linear = run._linear
        validate = linear._validate_assembled_values

        def nonfinite():
            linear._global.status.fill_(7)
            validate()

        return [patch.object(linear, "_validate_assembled_values", nonfinite)]

    def scaling(run):
        linear = run._linear
        patches = []
        for name in ("_build_scaling_device", "_build_mixed_scaling_device"):
            original = getattr(linear, name, None)
            if original is None:
                continue

            def failed(*args, original=original, **kwargs):
                result = original(*args, **kwargs)
                linear._status.fill_(10)
                return result

            patches.append(patch.object(linear, name, failed))
        return patches

    nonfinite = "NONFINITE"
    cases = (
        ("assembly flag", (assembly_flag,), nonfinite, "injected assembly flag"),
        ("overflow", (overflow,), "CONTACT_OVERFLOW", "GLOBAL_TRIPLET_OVERFLOW"),
        ("triplet", (triplet,), nonfinite, "TRIPLET_INDEX_OUT_OF_RANGE"),
        ("triplet value", (triplet_value,), nonfinite, "NONFINITE_CONTRIBUTION"),
        ("build failure", (build_failure,), nonfinite, "BSR_BUILD_FAILURE"),
        ("built values", (built_values,), nonfinite, "NONFINITE_CONTRIBUTION"),
        ("scaling", (scaling,), nonfinite, "INVALID_DIAGONAL"),
        ("flag before overflow", (assembly_flag, overflow), nonfinite, "injected assembly flag"),
        ("flag before triplet", (assembly_flag, triplet), nonfinite, "injected assembly flag"),
        ("overflow before triplet", (overflow, triplet), "CONTACT_OVERFLOW", "GLOBAL_TRIPLET_OVERFLOW"),
        # Checked before the build: built values would otherwise overwrite the triplet status.
        ("triplet before built values", (triplet, built_values), nonfinite, "TRIPLET_INDEX_OUT_OF_RANGE"),
        # Structural and triplet value failures stop before the build: a failing build is never called.
        ("triplet before build failure", (triplet, build_failure), nonfinite, "TRIPLET_INDEX_OUT_OF_RANGE"),
        ("triplet value before build failure", (triplet_value, build_failure), nonfinite, "NONFINITE_CONTRIBUTION"),
        ("overflow before build failure", (overflow, build_failure), "CONTACT_OVERFLOW", "GLOBAL_TRIPLET_OVERFLOW"),
        ("flag before built values", (assembly_flag, built_values), nonfinite, "injected assembly flag"),
        ("built values before scaling", (built_values, scaling), nonfinite, "NONFINITE_CONTRIBUTION"),
    )
    for precision in ("fp64", "fp32"):
        for name, injections, status, reason in cases:
            with test.subTest(precision=precision, case=name):
                run, state, control, dt, _ = coupled(device, precision)
                before = state.joint_q.numpy().copy()
                with ExitStack() as stack:
                    entered = {injection: [stack.enter_context(p) for p in injection(run)] for injection in injections}
                    run.step(state, state, control, dt=dt)
                stats = run.last_stats
                test.assertTrue(stats.rolled_back, stats)
                test.assertEqual(stats.status, run.Status[status], stats)
                test.assertEqual(stats.failure_reason, reason)
                np.testing.assert_array_equal(state.joint_q.numpy(), before)
                if build_failure in entered:
                    builds = entered[build_failure]
                    test.assertTrue(builds)
                    test.assertEqual(any(b.called for b in builds), reason == "BSR_BUILD_FAILURE")
                linear = run._linear
                test.assertFalse(linear._scaling_valid)
                x = wp.zeros(linear._operator_shape[0], dtype=linear.dtype, device=run.model.device)
                with test.assertRaisesRegex(ValueError, "valid scaling"):
                    linear.operator.matvec(x, x, wp.zeros_like(x), 1.0, 0.0)


class TestMonolithicSolverReadbacks(unittest.TestCase):
    pass


devices = get_test_devices()
for function in (
    test_one_read_per_evaluation,
    test_one_read_per_trial,
    test_evaluation_packet_matches_its_sources,
    test_trial_packet_matches_its_sources,
    test_trial_that_left_a_domain_returns_none,
    test_failed_check_reports_its_own_status,
    test_two_reads_per_assembly_and_assessment,
    test_assembly_failures_keep_their_order,
    test_one_read_per_candidate_refresh,
    test_two_reads_per_evaluation,
    test_contact_failures_keep_their_order,
):
    add_function_test(TestMonolithicSolverReadbacks, function.__name__, function, devices=devices)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
