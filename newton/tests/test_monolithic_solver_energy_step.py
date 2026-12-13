# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A Newton step stops at an energy step along its direction (P10b PR-10, a mitigation of P8S-H4).

An objective with a step along the Newton direction (a contact term switched on by a sign test) fails every trial
of a line search however short; a larger regularization only shortens the direction and meets the same step. Once
the step has accepted a trial, a line search that fails on such a step ends the step as the publication policy
publishes a stop (``current_iterate``, ``last_accepted``) instead of climbing the regularization ladder. Under
``strict`` a stop rolls the step back, so the ladder is still climbed, as it is before any trial was accepted and for
a line search that fails without a step. The criterion is the hard-step audit's ``energy_step``: the energy change of
the two smallest-alpha trials is above ten times its rounding allowance, of one sign and does not shrink with alpha.

The scenes inject the step: from a given Newton iteration on, every trial's energy rises by a fixed amount (or drops
by one the acceptance refuses, or rises by an amount proportional to alpha, a smooth objective the direction
overshoots) far above its rounding allowance, and its residual merit doubles, so neither Armijo nor ResNorm accepts
it."""

import unittest
from unittest.mock import patch

import numpy as np

from newton._src.solvers.monolithic import iteration
from newton.tests.test_monolithic_solver_final_validation import coupled
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import hard_step_audit

LADDER = 8


def stepped_run(device, precision, policy, *, start, smooth=False, down=False):
    """Step the coupled scene once with every trial from Newton iteration ``start`` on rejected by an energy step
    (``smooth``: an energy rise proportional to alpha; ``down``: an energy drop the acceptance refuses, as for a
    direction it does not count as descent); returns the solver, the failing iteration's trials and the accepted
    iterate's coordinates during them."""
    run, state, control, dt, _ = coupled(device, precision, publish_policy=policy)
    problem = run._problem
    candidate, evaluate_trial, acceptance = problem.candidate, problem.evaluate_trial, iteration.acceptance
    alpha, accepted = [1.0], {}

    def active():
        return run._metrics["nonlinear_iterations"] >= start

    def recorded(alpha_, dt_):
        alpha[0] = float(alpha_)
        return candidate(alpha_, dt_)

    def jumped(dt_):
        trial = evaluate_trial(dt_)
        if trial is None or not active():
            return trial
        energy, residual, absolute = trial
        native = energy.dtype.type
        rise = native(1.0 if smooth else 1.0e-2) * max(native(1), abs(absolute))
        if smooth:
            rise *= native(alpha[0])
        return energy - rise if down else energy + rise, residual, absolute

    def refused(current, trial, slope, alpha_, merit, trial_merit, **kwargs):
        if active():
            trial_merit = 2 * merit + 4 * kwargs["residual_noise"]
            if down:
                slope = abs(slope) + 2 * kwargs["slope_noise"]
            accepted.update(
                joint_q=run._accepted.joint_q.numpy().copy(), particle_q=run._accepted.particle_q.numpy().copy()
            )
        return acceptance(current, trial, slope, alpha_, merit, trial_merit, **kwargs)

    with (
        patch.object(problem, "candidate", recorded),
        patch.object(problem, "evaluate_trial", jumped),
        patch.object(iteration, "acceptance", refused),
    ):
        run.step(state, state, control, dt=dt)
    failing = [t for t in run._variational["trials"] if t.get("iteration") == run.last_stats.nonlinear_iterations]
    return run, failing, state, accepted


def test_energy_step_stops_the_step(test, device):
    """After an accepted trial, a line search that fails on an energy step ends the step without regularized
    retries; the policy publishes it as stopped."""
    for precision in ("fp64", "fp32"):
        for policy, down in (("current_iterate", False), ("last_accepted", False), ("current_iterate", True)):
            with test.subTest(precision=precision, policy=policy, down=down):
                run, failing, state, accepted = stepped_run(device, precision, policy, start=1, down=down)
                stats = run.last_stats
                test.assertGreaterEqual(stats.nonlinear_iterations, 1)
                test.assertEqual(stats.status, run.Status.REGULARIZATION_EXHAUSTED, stats.failure_reason)
                test.assertEqual(stats.variational["publication_status"], "STOPPED_ACCEPTED")
                test.assertEqual(stats.regularization_retries, 0, stats.failure_reason)
                test.assertEqual({t["retry"] for t in failing}, {0})
                test.assertEqual(len(failing), run.line_search_max_iterations)
                test.assertTrue(hard_step_audit.energy_step(failing))
                test.assertIn("energy step", stats.failure_reason)
                # The iterate accepted before the step is published.
                np.testing.assert_array_equal(state.joint_q.numpy(), accepted["joint_q"])
                np.testing.assert_array_equal(state.particle_q.numpy(), accepted["particle_q"])


def test_ladder_is_still_climbed(test, device):
    """The regularization ladder is still climbed under ``strict`` (a stop rolls back), before any trial was accepted
    in the step, and for a line search that fails without an energy step."""
    for precision in ("fp64", "fp32"):
        for name, policy, start, smooth in (
            ("strict", "strict", 1, False),
            ("first iteration", "current_iterate", 0, False),
            ("smooth", "current_iterate", 1, True),
        ):
            with test.subTest(precision=precision, case=name):
                run, failing, _, _ = stepped_run(device, precision, policy, start=start, smooth=smooth)
                stats = run.last_stats
                test.assertEqual(stats.status, run.Status.REGULARIZATION_EXHAUSTED, stats.failure_reason)
                test.assertEqual(stats.regularization_retries, LADDER - 1, stats.failure_reason)
                test.assertEqual({t["retry"] for t in failing}, set(range(LADDER)))
                first = sorted((t for t in failing if t["retry"] == 0), key=lambda t: t["alpha"])
                test.assertEqual(hard_step_audit.energy_step(first), not smooth)
                # The smooth failure is above its rounding allowance; only the shrinking with alpha rejects it.
                test.assertTrue(all(abs(t["energy_change"]) > 10 * t["energy_noise"] for t in first[:2]), first[:2])
                if policy == "strict":
                    test.assertTrue(stats.rolled_back)


def test_criterion_is_the_audit_criterion(test, device):
    """The solver's criterion is the hard-step audit's ``energy_step`` on the same trial records."""
    energy_step = getattr(iteration, "energy_step", None)
    test.assertIsNotNone(energy_step, "iteration.energy_step")
    rng = np.random.default_rng(7)
    verdicts = []
    for _ in range(400):
        noise = float(rng.choice([1e-12, 1e-6]))
        # A step (about constant), a smooth change (proportional to alpha), near the rounding threshold, mixed signs.
        kind = rng.choice(["step", "smooth", "threshold", "signs"])
        trials = []
        for search in range(int(rng.integers(0, 6))):
            alpha = 0.5**search
            size = {"step": 50 * (1 + 0.15 * rng.standard_normal()), "smooth": 400 * alpha}.get(kind, 50.0)
            if kind == "threshold":
                size = float(rng.choice([9.9, 10.0, 10.1]))
            sign = float(rng.choice([-1, 1])) if kind == "signs" else 1.0
            trials.append({"alpha": alpha, "energy_change": sign * size * noise, "energy_noise": noise})
        if rng.random() < 0.2:
            trials.append({"alpha": None, "energy_change": None, "energy_noise": None})
        rng.shuffle(trials)
        expected = hard_step_audit.energy_step(trials)
        test.assertEqual(energy_step(trials), expected, trials)
        verdicts.append(expected)
    test.assertGreater(sum(verdicts), 60)
    test.assertGreater(len(verdicts) - sum(verdicts), 60)


class TestMonolithicSolverEnergyStep(unittest.TestCase):
    pass


devices = get_test_devices()
for function in (test_energy_step_stops_the_step, test_ladder_is_still_climbed):
    add_function_test(TestMonolithicSolverEnergyStep, function.__name__, function, devices=devices)
add_function_test(
    TestMonolithicSolverEnergyStep,
    "test_criterion_is_the_audit_criterion",
    test_criterion_is_the_audit_criterion,
    devices=None,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
