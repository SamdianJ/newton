# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage TT verdicts E2 (pr tier), E3 (bitwise quick windows) and E4 (daily) on constructed records."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.monolithic_reference import tt_acceptance as tt

HEAD = "1234abcd" + "0" * 32
REF = "765ac1e1" + "f" * 32
WORKTREE = "/w/Monolithic-tt"


def _case(steps=200, inputs=True):
    digest = {"expected": "a" * 64, "actual": "a" * 64}
    return {"steps": steps, "expected_steps": 200, "inputs": {"fixtures/x.json": digest} if inputs else {}}


def _pr_result():
    part = {"conclusion": "CLEAN", "complete": True, "compiled": 0}
    return {
        "schema": tt.PR_LOCAL_SCHEMA,
        "tier": "pr-local",
        "source": {"start": {"head": HEAD, "status": []}, "end": {"head": HEAD, "status": []}},
        "worktree": WORKTREE,
        "newton_file": WORKTREE + "/newton/__init__.py",
        "manifests": {"quick_cases": {"frozen": True}, "pr_e2e_cases": {"frozen": True}},
        "gpu": {"exclusive": True, "other_processes": []},
        "parts": {
            "cpu-unit": dict(part),
            "cuda-unit": dict(part),
            "quick": {
                **part,
                "precisions": ["fp64", "fp32"],
                "graph": "production",
                "cases": {"sharpa-close": _case()},
            },
            "pr-e2e": {**part, "precisions": ["fp32"], "graph": "production", "cases": {"tet-stack": _case()}},
        },
        "conclusion": "CLEAN",
        "wall_s": 1500.0,
    }


def _compare(a=REF, b=HEAD, verdict="IDENTICAL", passed=True):
    scenes = {f"{w}/cuda:0/{p}": {"verdict": verdict} for w in tt.QUICK_WINDOWS for p in ("fp64", "fp32")}
    scenes["actor-coupling/cpu/fp64"] = {"verdict": "IDENTICAL"}
    return {"a": {"checkout_head": a}, "b": {"checkout_head": b}, "passed": passed, "scenes": scenes}


def _negative():
    negative = _compare(REF, REF, passed=False)
    negative["scenes"]["quick-sharpa-close/cuda:0/fp32"] = {"verdict": "DIFFERENT", "first_step": 3}
    return negative


def _record(tier, verdict="KNOWN_ONLY", known=("stage::fp32::cable-cantilever",), sha=HEAD):
    items = [{"id": "stage::fp32::nightly", "kind": "scene", "outcome": "PASS", "classification": "PASS"}]
    items += [{"id": k, "kind": "gate", "outcome": "FAIL", "classification": "KNOWN_FAIL"} for k in known]
    return {
        "tier": tier,
        "state": "COMPLETE",
        "identity": {"tier": tier, "source_sha": sha},
        "verdict": verdict,
        "planned": ["stage::fp32::nightly"] if tier == "nightly" else [],
        "items": items,
        "options": {"precisions": ["fp32"]},
        "run_errors": [],
    }


def _reference():
    known = ("stage::fp32::cable-cantilever", "stage::fp64::helix-should-not-count")
    return _record("stage", known=known, sha=REF)


class TestE2(unittest.TestCase):
    def judge(self, result):
        fail, diagnostic = tt.judge_e2(result)
        return tt._conclusion(fail, diagnostic), fail + diagnostic

    def assertFails(self, result, text):
        conclusion, reasons = self.judge(result)
        self.assertEqual(conclusion, "FAIL", reasons)
        self.assertTrue(any(text in r for r in reasons), reasons)

    def test_clean_warm_run_passes(self):
        self.assertEqual(self.judge(_pr_result()), ("PASS", []))

    def test_dirty_tree_is_refused(self):
        result = _pr_result()
        result["source"]["end"]["status"] = [" M newton/_src/solvers/monolithic/cloth.py"]
        self.assertFails(result, "dirty")

    def test_source_change_during_run_is_refused(self):
        result = _pr_result()
        result["source"]["end"]["head"] = REF
        self.assertFails(result, "source changed")

    def test_newton_import_outside_worktree_is_refused(self):
        result = _pr_result()
        result["newton_file"] = "/w/Monolithic-refactor/newton/__init__.py"
        self.assertFails(result, "outside")

    def test_modified_case_manifest_is_refused(self):
        result = _pr_result()
        result["manifests"]["pr_e2e_cases"]["frozen"] = False
        self.assertFails(result, "pr_e2e_cases")

    def test_missing_part_is_fail(self):
        for part in tt.PR_PARTS:
            with self.subTest(part):
                result = _pr_result()
                del result["parts"][part]
                self.assertFails(result, f"part {part} missing")

    def test_unclean_or_incomplete_part_is_fail(self):
        result = _pr_result()
        result["parts"]["quick"]["conclusion"] = "KNOWN_ONLY"
        self.assertFails(result, "part quick: KNOWN_ONLY")
        result = _pr_result()
        result["parts"]["cpu-unit"]["complete"] = False
        self.assertFails(result, "incomplete")

    def test_missing_step_is_fail(self):
        result = _pr_result()
        result["parts"]["pr-e2e"]["cases"]["tet-stack"] = _case(steps=150)
        self.assertFails(result, "150 of 200 steps")
        result["parts"]["pr-e2e"]["cases"] = {}
        self.assertFails(result, "lists no case")

    def test_missing_method_sidecar_is_refused(self):
        result = _pr_result()
        result["parts"]["pr-e2e"]["cases"]["tet-stack"]["inputs"]["fixtures/x.json"]["actual"] = None
        self.assertFails(result, "missing or changed")

    def test_wrong_precision_is_refused(self):
        result = _pr_result()
        result["parts"]["quick"]["precisions"] = ["fp32"]
        self.assertFails(result, "precisions")

    def test_graph_mode_mismatch_is_refused(self):
        result = _pr_result()
        result["parts"]["pr-e2e"]["graph"] = "eager"
        self.assertFails(result, "graph mode")

    def test_over_budget_on_a_warm_exclusive_run_is_fail(self):
        result = _pr_result()
        result["wall_s"] = 1900.0
        self.assertFails(result, "over 1800")

    def test_outside_acceptance_configuration_is_diagnostic(self):
        """A run that compiled modules or shared the GPU gives no usable wall clock: DIAGNOSTIC, never PASS."""
        compiled = _pr_result()
        compiled["parts"]["pr-e2e"]["compiled"] = 4
        compiled["wall_s"] = 2400.0
        shared = _pr_result()
        shared["gpu"] = {"exclusive": False, "other_processes": ["99209 python"]}
        for result in (compiled, shared):
            self.assertEqual(self.judge(result)[0], "DIAGNOSTIC")

    def test_wrong_schema_is_fail(self):
        result = _pr_result()
        result["schema"] = "pr-local/0"
        self.assertFails(result, "not a pr-local/1 result")


class TestE3(unittest.TestCase):
    def judge(self, compare, negative="default", head=HEAD[:8]):
        fail, diagnostic = tt.judge_e3(compare, _negative() if negative == "default" else negative, head)
        return tt._conclusion(fail, diagnostic), fail

    def test_identical_windows_pass(self):
        self.assertEqual(self.judge(_compare()), ("PASS", []))

    def test_reference_sha_mismatch_is_refused(self):
        conclusion, fail = self.judge(_compare(a=HEAD))
        self.assertEqual(conclusion, "FAIL")
        self.assertTrue(any("reference side" in f for f in fail), fail)
        conclusion, fail = self.judge(_compare(b=REF))
        self.assertTrue(any("judged side" in f for f in fail), fail)

    def test_any_window_difference_or_gap_is_fail(self):
        different = _compare()
        different["scenes"]["quick-franka-grasp/cuda:0/fp64"] = {"verdict": "DIFFERENT", "first_step": 40}
        missing = _compare()
        del missing["scenes"]["quick-sharpa-lift/cuda:0/fp32"]
        for compare, text in ((different, "DIFFERENT"), (missing, "None")):
            conclusion, fail = self.judge(compare)
            self.assertEqual(conclusion, "FAIL")
            self.assertTrue(any(text in f for f in fail), fail)

    def test_cpu_diagnostic_difference_blocks(self):
        compare = _compare()
        compare["scenes"]["actor-coupling/cpu/fp64"] = {"verdict": "DIFFERENT"}
        conclusion, fail = self.judge(compare)
        self.assertEqual(conclusion, "FAIL")
        self.assertTrue(any("CPU diagnostic" in f for f in fail), fail)

    def test_negative_control_without_provenance_is_refused(self):
        for negative, text in (
            (None, "negative control missing"),
            (_compare(REF, REF), "found no difference"),
            ({**_negative(), "b": {"checkout_head": HEAD}}, "reference-to-perturbed"),
        ):
            conclusion, fail = self.judge(_compare(), negative=negative)
            self.assertEqual(conclusion, "FAIL")
            self.assertTrue(any(text in f for f in fail), fail)


class TestE4(unittest.TestCase):
    def judge(self, suite=None, nightly=None, approved=(), head=HEAD[:8]):
        fail, diagnostic, details = tt.judge_e4(
            suite or _record("suite", "CLEAN_WITH_RETRIES", known=()),
            nightly or _record("nightly"),
            _reference(),
            list(approved),
            head,
        )
        return tt._conclusion(fail, diagnostic), fail, details

    def test_known_only_with_reference_known_set_passes(self):
        conclusion, fail, details = self.judge()
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["known_fail"], ["stage::fp32::cable-cantilever"])

    def test_e4_source_sha_mismatch_is_refused(self):
        conclusion, fail, _ = self.judge(nightly=_record("nightly", sha=REF))
        self.assertEqual(conclusion, "FAIL")
        self.assertTrue(any("nightly source" in f for f in fail), fail)
        self.assertTrue(any("different commits" in f for f in fail), fail)

    def test_inconclusive_or_not_run_is_fail(self):
        conclusion, fail, _ = self.judge(nightly=_record("nightly", verdict="INCONCLUSIVE"))
        self.assertEqual(conclusion, "FAIL")
        nightly = _record("nightly")
        nightly["items"].append({"id": "stage::fp32::materials", "kind": "scene", "outcome": "NOT_RUN"})
        nightly["planned"].append("stage::fp32::materials")
        conclusion, fail, _ = self.judge(nightly=nightly)
        self.assertTrue(any("NOT_RUN" in f for f in fail), fail)
        nightly = _record("nightly")
        nightly["planned"].append("stage::fp32::materials")
        conclusion, fail, _ = self.judge(nightly=nightly)
        self.assertTrue(any("without a result" in f for f in fail), fail)

    def test_known_fail_set_must_equal_the_reference(self):
        new = _record("nightly", known=("stage::fp32::cable-cantilever", "stage::fp32::tet-e3"))
        conclusion, fail, _ = self.judge(nightly=new)
        self.assertEqual(conclusion, "FAIL")
        self.assertTrue(any("new ['stage::fp32::tet-e3']" in f for f in fail), fail)
        conclusion, fail, _ = self.judge(nightly=new, approved=["stage::fp32::tet-e3"])
        self.assertEqual(conclusion, "PASS", fail)
        conclusion, fail, _ = self.judge(nightly=_record("nightly", known=()))
        self.assertTrue(any("absent" in f for f in fail), fail)

    def test_daily_must_be_fp32_stage(self):
        nightly = _record("nightly")
        nightly["options"]["precisions"] = ["fp64", "fp32"]
        conclusion, fail, _ = self.judge(nightly=nightly)
        self.assertEqual(conclusion, "FAIL")
        self.assertTrue(any("expected ['fp32']" in f for f in fail), fail)

    def test_retries_need_a_user_disposition(self):
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        suite["items"].append(
            {"id": "test_spatial_workload_cuda_0", "outcome": "PASS", "classification": "PASS_AFTER_RETRY"}
        )
        conclusion, _, details = self.judge(suite=suite)
        self.assertEqual(conclusion, "PASS")
        self.assertEqual(details["needs_user_disposition"], ["test_spatial_workload_cuda_0"])


class TestVerdictFile(unittest.TestCase):
    def test_verdict_records_tool_identity(self):
        """The written verdict names this tool, its sha256 and the sha256 of every record read."""
        with tempfile.TemporaryDirectory() as folder:
            result_path = Path(folder) / "result.json"
            result_path.write_text(json.dumps(_pr_result()))
            out = Path(folder) / "verdict.json"
            self.assertEqual(tt.main(["e2", "--result", str(result_path), "--output", str(out)]), 0)
            verdict = json.loads(out.read_text())
        self.assertEqual(verdict["conclusion"], "PASS")
        self.assertEqual(verdict["tool_sha256"], tt.sha256(tt.TOOL))
        self.assertEqual(list(verdict["inputs"]), [str(result_path)])


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]])
