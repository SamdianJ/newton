# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b hard-step audit: every cause of a failed retry and of a stopped step, from constructed step records."""

import json
import subprocess
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.monolithic_reference import hard_step_audit as audit
from scripts.monolithic_reference import perf_acceptance, run_pr_e2e

IDENTITY = {"checkout": "/ck", "checkout_head": "a" * 40, "checkout_status": "", "tool_sha256": "t" * 64}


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
        "line_search_iterations": len(trials),
        "factor_failures": 0,
        "attempts": list(attempts),
        "trials": list(trials),
    }


def report(records, *, expected=None):
    return {
        "schema": audit.SCHEMA,
        "identity": dict(IDENTITY),
        "source_unchanged": True,
        "expected_steps": len(records) if expected is None else expected,
        "records": list(records),
    }


class TestHardStepAudit(unittest.TestCase):
    def causes(self, record):
        return dict(audit.retry_causes(record))

    def main(self, record):
        return audit.classify(report([record]))["stopped"][0]["main"]

    def test_nonpositive_pcg_is_the_p9c_signature(self):
        record = step(
            [attempt(0, 0, status="NON_POSITIVE_CURVATURE", failure="linear_non_positive_curvature"), attempt(0, 1)],
            [trial(0, 1, accepted=True)],
            retries=1,
        )
        self.assertEqual(self.causes(record), {"pcg_nonpositive": 1})
        self.assertEqual(self.main(record), "pcg_nonpositive")

    def test_projected_ladder_keeps_the_signed_causes(self):
        """A round whose signed ladder met non-positive curvature climbs a second ladder on the projected contact
        tangent with the same retry numbers; the signed failures stay counted."""
        nonpositive = {"status": "NON_POSITIVE_CURVATURE", "failure": "linear_non_positive_curvature"}
        projected = dict(attempt(0, 0), tangent="projected")
        record = step(
            [attempt(0, 0, **nonpositive), attempt(0, 1, **nonpositive), projected],
            [dict(trial(0, 0, accepted=True), tangent="projected")],
            retries=1,
        )
        self.assertEqual(self.causes(record), {"pcg_nonpositive": 2})

    def test_exhausted_last_iteration_is_seen(self):
        """S002-F4's shape: the last iteration's every retry ends on non-positive curvature, all recorded."""
        nonpositive = {"status": "NON_POSITIVE_CURVATURE", "failure": "linear_non_positive_curvature"}
        record = step([attempt(1, r, **nonpositive) for r in range(8)], retries=7)
        record.update(status="regularization_exhausted", newton=1)
        self.assertEqual(self.causes(record), {"pcg_nonpositive": 8})

    def test_step_record_keeps_the_tangent(self):
        """The records the audit collects say which tangent each attempt and trial used."""
        variational = {
            "trials": [dict(trial(0, 0, accepted=True), tangent="projected")],
            "linear_direction_attempts": [dict(attempt(0, 0), tangent="signed")],
        }
        stats = types.SimpleNamespace(
            status=types.SimpleNamespace(value="success"),
            variational=variational,
            nonlinear_iterations=1,
            regularization_retries=0,
            line_search_iterations=1,
            factor_failure_count=0,
        )
        record = audit.step_record(1, {"publication": "CONVERGED"}, stats, 1.0)
        self.assertEqual((record["trials"][0]["tangent"], record["attempts"][0]["tangent"]), ("projected", "signed"))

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

    def test_step_down_the_acceptance_refused_is_a_step(self):
        # A sample switched off: the energy drops by a constant amount, yet the best-record or ResNorm test refuses.
        trials = [*line_search(0, 0, [-3.5e-6, -3.4e-6, -3.39e-6, -3.39e-6]), trial(0, 1, accepted=True)]
        record = step([attempt(0, 0), attempt(0, 1)], trials, retries=1)
        self.assertEqual(self.causes(record), {"line_search_jump": 1})

    def test_changes_of_opposite_sign_are_not_a_step(self):
        trials = [*line_search(0, 0, [4e-6, -1e-6, 2e-6]), trial(0, 1, accepted=True)]
        record = step([attempt(0, 0), attempt(0, 1)], trials, retries=1)
        self.assertEqual(self.causes(record), {"line_search": 1})

    def test_smallest_alphas_decide_whatever_the_record_order(self):
        # Recorded out of order: the two smallest alphas (1/8, 1/4) shrink, so the objective is smooth there.
        trials = [
            trial(0, 0, alpha=0.125, change=1e-6),
            trial(0, 0, alpha=1.0, change=4e-6),
            trial(0, 0, alpha=0.25, change=2e-6),
            trial(0, 0, alpha=0.5, change=2e-6),
            trial(0, 1, accepted=True),
        ]
        self.assertEqual(self.causes(step([attempt(0, 0), attempt(0, 1)], trials, retries=1)), {"line_search": 1})

    def test_failed_trial_evaluations_are_counted_apart(self):
        # problem.evaluate_trial records a failed evaluation without iteration or retry.
        trials = [{"accepted": False, "domain_failure": "nonfinite"}, trial(0, 0, accepted=True)]
        record = step([attempt(0, 0)], trials)
        self.assertEqual(self.causes(record), {})
        self.assertEqual(audit.classify(report([record]))["evaluation_failures"], 1)

    def test_retry_whose_trials_all_left_the_domain(self):
        # Retry 0's eight trials were rejected by problem.domain, which records nothing; retry 1 was accepted.
        record = step([attempt(0, 0), attempt(0, 1)], [trial(0, 1, accepted=True)], retries=1)
        record["line_search_iterations"] = 9
        self.assertEqual(self.causes(record), {"domain": 1})
        self.assertEqual(audit.classify(report([record]))["domain_rejections"], 8)

    def test_rescues_split_by_earlier_acceptance(self):
        jump = line_search(1, 0, [4.2e-6, 4.2e-6])
        after = step(
            [attempt(0, 0), attempt(1, 0), attempt(1, 1)],
            [trial(0, 0, accepted=True), *jump, trial(1, 1, accepted=True)],
            retries=1,
            publication="CONVERGED",
            index=1,
        )
        before = step(
            [attempt(0, 0), attempt(0, 1)],
            [*line_search(0, 0, [4.2e-6, 4.2e-6]), trial(0, 1, accepted=True)],
            retries=1,
            index=2,
        )
        rescued = audit.classify(report([after, before]))["rescues"]
        self.assertEqual(
            rescued["after_acceptance"], [{"step": 1, "publication": "CONVERGED", "iteration": 1, "retry": 1}]
        )
        self.assertEqual(
            rescued["before_acceptance"], [{"step": 2, "publication": "STOPPED_ACCEPTED", "iteration": 0, "retry": 1}]
        )

    def test_iteration_that_never_reached_the_pcg(self):
        # Iteration 1 failed to factor at all eight levels: seven counted retries and retry 0, none recorded.
        record = step([attempt(0, 0)], [trial(0, 0, accepted=True)], retries=7)
        record.update(status="regularization_exhausted", newton=1)
        self.assertEqual(self.causes(record), {"unseen": 8})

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
        summary = audit.classify(report([converged, stopped]))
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
            [attempt(0, 0, failure="direction_posterior"), attempt(0, 1), attempt(0, 2)],
            [trial(0, 1), trial(0, 2, accepted=True)],
            retries=2,
        )
        # Retry 0 direction_posterior, retry 1 line search, retry 2 accepted: one each.
        self.assertEqual(self.causes(record), {"direction_posterior": 1, "line_search": 1})
        self.assertEqual(self.main(record), "direction_posterior")

    def test_converged_steps_count_their_failed_retries(self):
        converged = step(
            [attempt(0, 0), attempt(0, 1)],
            [*line_search(0, 0, [4.2e-6, 4.2e-6]), trial(0, 1, accepted=True)],
            retries=1,
            publication="CONVERGED",
        )
        summary = audit.classify(report([converged]))
        self.assertEqual(summary["stopped_steps"], 0)
        self.assertEqual(summary["retry_causes_by_publication"], {"CONVERGED": {"line_search_jump": 1}})

    def test_summary_carries_what_e4_binds(self):
        summary = audit.classify(report([step(publication="CONVERGED")]), "r" * 64)
        for group, field in perf_acceptance.E4_FIELDS:
            if group == "hard_steps":
                self.assertFalse(perf_acceptance._missing(summary.get(field)), field)
        self.assertEqual(summary["identity"]["checkout_status"], "")
        self.assertIs(summary["source_unchanged"], True)
        self.assertEqual(summary["tool_sha256"], IDENTITY["tool_sha256"])
        self.assertEqual(summary["record_sha256"], "r" * 64)

    def test_classify_refuses_bad_records(self):
        with self.assertRaisesRegex(ValueError, "schema"):
            audit.classify({**report([step()]), "schema": "p10b-hard-step-audit/1"})
        with self.assertRaisesRegex(ValueError, "1 of 270 window steps"):
            audit.classify(report([step(publication="HARD_FAILURE")], expected=270))
        with self.assertRaisesRegex(ValueError, "lacks"):
            audit.classify({k: v for k, v in report([step()]).items() if k != "source_unchanged"})
        with self.assertRaisesRegex(ValueError, "sources changed"):
            audit.classify({**report([step()]), "source_unchanged": False})

    def test_run_refuses_a_dirty_checkout_or_foreign_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "newton").mkdir()
            (root / "newton/x.py").write_text("")
            status = subprocess.check_output(["git", "status", "--porcelain", "--", "newton"], cwd=root, text=True)
            found = {**IDENTITY, "checkout": str(root), "checkout_status": status.strip(), "scene_modules": {}}
            with self.assertRaisesRegex(ValueError, "not clean"):
                audit.check_identity(found)
            found.update(checkout_status="", scene_modules={"quick_scenes": "/elsewhere/quick_scenes.py"})
            with self.assertRaisesRegex(ValueError, "outside"):
                audit.check_identity(found)
            found["scene_modules"] = {"quick_scenes": f"{root}/scripts/quick_scenes.py"}
            audit.check_identity(found)

    def test_quiet_timing_replaces_the_step_times(self):
        record = report([step(index=1), step(index=2)])
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for n, seconds in enumerate(([1.0, 3.0], [3.0, 5.0])):
                path = Path(tmp) / f"s{n}.json"
                path.write_text(json.dumps({"status": "OK", "measurement": {"step_seconds": seconds}}))
                paths.append(path)
            audit.apply_timing(record, paths)
            self.assertEqual([r["seconds"] for r in record["records"]], [2.0, 4.0])
            self.assertEqual(record["timing"]["samples"], {str(p): audit.sha256(p) for p in paths})
            paths[0].write_text(json.dumps({"status": "OK", "measurement": {"step_seconds": [1.0]}}))
            with self.assertRaisesRegex(ValueError, "1 step times for 2"):
                audit.apply_timing(record, paths)


class TestHardStepAuditPrCase(unittest.TestCase):
    """``run --pr-case`` runs a frozen pr short E2E case and records every step of its solver."""

    MANIFEST = types.MappingProxyType({"cases": ({"id": "demo", "precision": "fp64", "steps": 2},)})

    def run_case(self, solvers=1, status="PASS", steps=None):
        from newton.tests.test_monolithic_solver_final_validation import coupled  # noqa: PLC0415

        def fake(case, output, *, device):
            for _ in range(solvers):
                run, state, control, dt, _ = coupled(device)
                for _ in range(case["steps"] if steps is None else steps):
                    run.step(state, state, control, dt=dt)
            return {"status": status, "error": "broken" if status == "ERROR" else None}

        with (
            patch.object(run_pr_e2e, "load_manifest", return_value=self.MANIFEST),
            patch.object(run_pr_e2e, "run_case", fake),
        ):
            return audit.collect_pr_case("demo", device="cpu")

    def test_records_every_step_of_the_case_solver(self):
        report = self.run_case()
        self.assertEqual((report["case"], report["precision"], report["pr_case_status"]), ("pr/demo", "fp64", "PASS"))
        self.assertEqual(report["expected_steps"], 2)
        self.assertEqual([r["step"] for r in report["records"]], [1, 2])
        self.assertTrue(all(r["publication"] == "CONVERGED" for r in report["records"]), report["records"])
        self.assertTrue(all(r["trials"] for r in report["records"]))
        summary = audit.classify({**report, "schema": audit.SCHEMA, "identity": {}, "source_unchanged": True}, "0" * 64)
        self.assertEqual((summary["stopped_steps"], summary["pr_case_status"]), (0, "PASS"))

    def test_a_failed_case_is_classified_and_a_short_one_refused(self):
        report = {**self.run_case(status="FAIL"), "schema": audit.SCHEMA, "identity": {}, "source_unchanged": True}
        self.assertEqual(audit.classify(report)["pr_case_status"], "FAIL")
        report = {**self.run_case(steps=1), "schema": audit.SCHEMA, "identity": {}, "source_unchanged": True}
        with self.assertRaisesRegex(ValueError, "1 of 2 window steps"):
            audit.classify(report)

    def test_refuses_an_error_several_solvers_and_an_unknown_case(self):
        with self.assertRaisesRegex(RuntimeError, "broken"):
            self.run_case(status="ERROR")
        with self.assertRaisesRegex(ValueError, "stepped 2 solvers"):
            self.run_case(solvers=2)
        with patch.object(run_pr_e2e, "load_manifest", return_value=self.MANIFEST):
            with self.assertRaisesRegex(ValueError, "not in"):
                audit.collect_pr_case("other", device="cpu")

    def test_cli_takes_the_case_precision(self):
        with self.assertRaises(SystemExit):
            audit.main(["run", "--pr-case", "demo", "--precision", "fp32", "--output", "x.json"])
        with self.assertRaises(SystemExit):
            audit.main(["run", "--case", "sharpa-close", "--output", "x.json"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
