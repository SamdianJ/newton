# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b hard-step audit: every cause of a failed retry and of a stopped step, from constructed step records."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.monolithic_reference import hard_step_audit as audit


def attempt(iteration, retry, *, status="SUCCESS", failure=None):
    return {"iteration": iteration, "retry": retry, "status": status, "failure_reason": failure}


def trial(iteration, retry, *, accepted=False, improved=True, alpha=1.0, change=None, noise=1e-8):
    return {
        "iteration": iteration,
        "retry": retry,
        "alpha": alpha,
        "accepted": accepted,
        "improved": improved,
        "energy_change": change,
        "energy_noise": noise,
    }


def line_search(iteration, retry, changes):
    return [trial(iteration, retry, alpha=0.5**k, change=c) for k, c in enumerate(changes)]


def step(attempts=(), trials=(), *, retries=0, seconds=1.0, publication="STOPPED_ACCEPTED", index=1):
    return {
        "step": index,
        "publication": publication,
        "status": "nonlinear_max_iterations",
        "seconds": seconds,
        "newton": 2,
        "retries": retries,
        "factor_failures": 0,
        "attempts": list(attempts),
        "trials": list(trials),
    }


class TestHardStepAudit(unittest.TestCase):
    def causes(self, record):
        return dict(audit.retry_causes(record))

    def main(self, record):
        return audit.classify({"records": [record]})["stopped"][0]["main"]

    def test_nonpositive_pcg_is_the_p9c_signature(self):
        record = step(
            [attempt(0, 0, status="NON_POSITIVE_CURVATURE", failure="linear_non_positive_curvature"), attempt(0, 1)],
            [trial(0, 1, accepted=True)],
            retries=1,
        )
        self.assertEqual(self.causes(record), {"pcg_nonpositive": 1})
        self.assertEqual(self.main(record), "pcg_nonpositive")

    def test_direction_posterior(self):
        record = step(
            [attempt(0, 0, failure="direction_posterior"), attempt(0, 1)], [trial(0, 1, accepted=True)], retries=1
        )
        self.assertEqual(self.causes(record), {"direction_posterior": 1})

    def test_exhausted_line_search(self):
        record = step([attempt(0, 0), attempt(0, 1)], [trial(0, 0), trial(0, 0), trial(0, 1, accepted=True)], retries=1)
        self.assertEqual(self.causes(record), {"line_search": 1})

    def test_line_search_against_an_energy_step(self):
        # The increase settles at 4.2e-6 J as alpha halves: a step in the objective, not an overshoot.
        trials = [*line_search(0, 0, [4.5e-6, 4.3e-6, 4.2e-6, 4.2e-6]), trial(0, 1, accepted=True)]
        record = step([attempt(0, 0), attempt(0, 1)], trials, retries=1)
        self.assertEqual(self.causes(record), {"line_search_jump": 1})
        self.assertEqual(self.main(record), "line_search_jump")

    def test_line_search_on_a_smooth_objective(self):
        trials = [*line_search(0, 0, [4e-6, 2e-6, 1e-6]), trial(0, 1, accepted=True)]
        self.assertEqual(self.causes(step([attempt(0, 0), attempt(0, 1)], trials, retries=1)), {"line_search": 1})

    def test_increase_within_rounding_is_not_a_step(self):
        trials = [*line_search(0, 0, [4e-8, 4e-8]), trial(0, 1, accepted=True)]
        self.assertEqual(self.causes(step([attempt(0, 0), attempt(0, 1)], trials, retries=1)), {"line_search": 1})

    def test_iterate_crossing_an_energy_step_back_and_forth(self):
        changes = [3.9e-6, -3.8e-6, 3.8e-6, -3.5e-6, 4.0e-6, -3.4e-6]
        trials = [trial(i, 0, accepted=True, change=c) for i, c in enumerate(changes)]
        record = step([attempt(i, 0) for i in range(6)], trials)
        self.assertEqual(self.main(record), "switch_cycle")
        trials = [trial(i, 0, accepted=True, change=c) for i, c in enumerate([4e-6, 3e-6, 2e-6, 1e-6, 5e-7, 2e-7])]
        self.assertNotEqual(self.main(step([attempt(i, 0) for i in range(6)], trials)), "switch_cycle")

    def test_retry_without_attempt_failed_to_factor(self):
        record = step([attempt(0, 1)], [trial(0, 1, accepted=True)], retries=1)
        self.assertEqual(self.causes(record), {"factor": 1})

    def test_other_linear_failure(self):
        record = step(
            [attempt(0, 0, status="MAX_ITERATIONS", failure="linear_max_iterations"), attempt(0, 1)],
            [trial(0, 1, accepted=True)],
            retries=1,
        )
        self.assertEqual(self.causes(record), {"linear_other": 1})

    def test_trailing_retries_are_unseen(self):
        # Retries 1 and 2 of iteration 0 left no record (both failed to factor); the step counted them.
        record = step([attempt(0, 0, failure="direction_posterior")], retries=2)
        self.assertEqual(self.causes(record), {"direction_posterior": 1, "unseen": 2})

    def test_more_recorded_than_counted_retries_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "1 recorded"):
            audit.retry_causes(step([attempt(0, 1)], retries=0))

    def test_stagnation_without_failed_retries(self):
        trials = [trial(i, 0, accepted=True, improved=i < 2) for i in range(5)]
        record = step([attempt(i, 0) for i in range(5)], trials)
        self.assertEqual(self.causes(record), {})
        self.assertEqual(self.main(record), "stagnation")

    def test_improving_stop_is_other(self):
        trials = [trial(i, 0, accepted=True) for i in range(5)]
        self.assertEqual(self.main(step([attempt(i, 0) for i in range(5)], trials)), "other")

    def test_main_cause_and_time_shares(self):
        stopped = step(
            [
                attempt(0, 0, status="NON_POSITIVE_CURVATURE", failure="linear_non_positive_curvature"),
                attempt(0, 1),
                attempt(0, 2),
                attempt(1, 0),
                attempt(1, 2),
            ],
            [trial(0, 1), trial(0, 2, accepted=True), trial(1, 0), trial(1, 2, accepted=True)],
            retries=4,
            seconds=4.0,
            index=2,
        )
        # Iteration 0: retry 0 PCG, retry 1 line search, retry 2 accepted; iteration 1: retry 0 line search,
        # retry 1 factor (no attempt), retry 2 accepted.
        self.assertEqual(self.causes(stopped), {"pcg_nonpositive": 1, "line_search": 2, "factor": 1})
        converged = step(publication="CONVERGED", seconds=4.0, index=1)
        summary = audit.classify({"records": [converged, stopped]})
        self.assertEqual(summary["stopped_steps"], 1)
        self.assertEqual(summary["stopped_share"], 0.5)
        causes = summary["causes"]
        self.assertEqual(causes["line_search"]["main_steps"], 1)
        self.assertEqual(causes["line_search"]["primary_seconds"], 4.0)
        self.assertEqual(causes["line_search"]["weighted_seconds"], 2.0)
        self.assertEqual(causes["pcg_nonpositive"]["weighted_seconds"], 1.0)
        self.assertEqual(causes["pcg_nonpositive"]["main_steps"], 0)
        self.assertEqual(causes["factor"]["weighted_share"], 0.125)

    def test_tie_goes_to_the_earlier_cause(self):
        record = step(
            [attempt(0, 0, failure="direction_posterior"), attempt(0, 1)], [trial(0, 1), trial(0, 2, accepted=True)]
        )
        record["retries"] = 2
        # direction_posterior 1, line_search 1, factor 1 (retry 2 without attempt).
        self.assertEqual(self.main(record), "direction_posterior")

    def test_quiet_timing_replaces_the_step_times(self):
        report = {"records": [step(index=1), step(index=2)]}
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for n, seconds in enumerate(([1.0, 3.0], [3.0, 5.0])):
                path = Path(tmp) / f"s{n}.json"
                path.write_text(json.dumps({"status": "OK", "measurement": {"step_seconds": seconds}}))
                paths.append(path)
            audit.apply_timing(report, paths)
            self.assertEqual([r["seconds"] for r in report["records"]], [2.0, 4.0])
            paths[0].write_text(json.dumps({"status": "OK", "measurement": {"step_seconds": [1.0]}}))
            with self.assertRaisesRegex(ValueError, "1 step times for 2"):
                audit.apply_timing(report, paths)


if __name__ == "__main__":
    unittest.main(verbosity=2)
