# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage TT verdicts E2 (pr tier), E3 (bitwise quick windows) and E4 (daily) on constructed records."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.monolithic_reference import tet_bitwise_trace
from scripts.monolithic_reference import tt_acceptance as tt

HEAD = "1234abcd" + "0" * 32
CI_SHA = "c1" * 20
QUICK = json.loads((tt.ROOT / tt.QUICK_MANIFEST).read_text())
PR_E2E = {
    "version": 1,
    "cases": [
        {"id": "tet-stack", "precision": "fp32", "steps": 300, "inputs": {"fixtures/tet_stack.json": "a" * 64}},
        {"id": "fist-self", "precision": "fp32", "steps": 200, "inputs": {"fixtures/fist.json": "b" * 64}},
    ],
}
WORKTREE = "/w/Monolithic-tt"
NEGATIVE_BYTES = b"feature-off record"


def _part_cases(expectations):
    return {
        key: {"steps": steps, "inputs": dict(inputs), "precision": key.split("/")[1]}
        for key, (steps, inputs) in expectations.items()
    }


def _pr_result():
    part = {"conclusion": "CLEAN", "complete": True, "compiled": 0}
    return {
        "schema": tt.PR_LOCAL_SCHEMA,
        "tier": "pr-local",
        "source": {"start": {"head": HEAD, "status": []}, "end": {"head": HEAD, "status": []}},
        "worktree": WORKTREE,
        "newton_file": WORKTREE + "/newton/__init__.py",
        "assets": {"verified": True, "manifest_sha256": "d" * 64},
        "cache": {"cpu": "/ws/dev/monolithic/test/cache/tt-cpu", "cuda": "/ws/dev/monolithic/test/cache/tt-cuda"},
        "gpu": {"exclusive": True, "other_processes": []},
        "parts": {
            "cpu-unit": dict(part),
            "cuda-unit": dict(part),
            "quick": {**part, "graph": "production", "cases": _part_cases(tt.quick_expectations(QUICK))},
            "pr-e2e": {**part, "graph": "production", "cases": _part_cases(tt.pr_e2e_expectations(PR_E2E))},
        },
        "conclusion": "CLEAN",
        "wall_s": 1500.0,
    }


def _controls():
    import hashlib  # noqa: PLC0415

    digest = hashlib.sha256(NEGATIVE_BYTES).hexdigest()
    return {
        "cases": {
            case["id"]: {"record": f"/r/{case['id']}.json", "sha256": digest, "commit": "e" * 40, "failed_gates": ["g"]}
            for case in PR_E2E["cases"]
        }
    }


def _report(head, *, short=None):
    """A trace report of every quick window at full length plus one CPU configuration, as the trace tool writes."""
    scenes = {}
    for key, steps in tt.window_steps(QUICK).items():
        n = steps if short is None else short
        scenes[key] = {
            "status": "TRACED",
            "records": [{"state": f"s{i}", "forces": f"f{i}", "stats": {"newton": i}, "error": None} for i in range(n)],
        }
    scenes["actor-coupling/cpu/fp64"] = {
        "status": "TRACED",
        "records": [{"state": f"c{i}", "stats": {"newton": i}, "error": None} for i in range(100)],
    }
    identity = {
        "tool_sha256": tet_bitwise_trace.tool_sha256(),
        "checkout_head": head,
        "checkout_newton_status": "",
        "assets": {"manifest_sha256": "m" * 64},
        "input_sha256": {tt.QUICK_MANIFEST: {"sha256": "q" * 64}},
        "scene_modules": {"quick_scenes": {"sha256": "y" * 64}},
    }
    return {"identity": identity, "identity_drift": {}, "scenes": scenes}


def _perturbed(key="quick-sharpa-close/cuda:0/fp32", step=3):
    report = _report(tt.REFERENCE_SHA)
    for record in report["scenes"][key]["records"][step - 1 :]:
        record["state"] += "x"
    report["perturb"] = {"key": key, "step": step, "field": "velocity", "applied": True, "error": None}
    return report


def _record(tier, verdict="KNOWN_ONLY", known=("stage::fp32::cable-cantilever",), sha=HEAD):
    first = "stage::fp32::nightly" if tier != "suite" else "cuda::test_x"
    items = [{"id": first, "kind": "scene", "outcome": "PASS", "classification": "PASS"}]
    items += [{"id": k, "kind": "gate", "outcome": "FAIL", "classification": "KNOWN_FAIL"} for k in known]
    return {
        "tier": tier,
        "state": "COMPLETE",
        "identity": {"tier": tier, "source_sha": sha, "ci_sha": CI_SHA},
        "verdict": verdict,
        "planned": [first],
        "items": items,
        "options": {"precisions": ["fp32"]},
        "run_errors": [],
    }


class TestE2(unittest.TestCase):
    def judge(self, result, *, controls="default", quick="default", pr="default", head=HEAD):
        fail, diagnostic = tt.judge_e2(
            result,
            head,
            QUICK if quick == "default" else quick,
            PR_E2E if pr == "default" else pr,
            _controls() if controls == "default" else controls,
            read=lambda path: NEGATIVE_BYTES,
        )
        return tt._conclusion(fail, diagnostic), fail + diagnostic

    def assertFails(self, result, text, **kwargs):
        conclusion, reasons = self.judge(result, **kwargs)
        self.assertEqual(conclusion, "FAIL", reasons)
        self.assertTrue(any(text in r for r in reasons), reasons)

    def test_clean_warm_run_passes(self):
        self.assertEqual(self.judge(_pr_result()), ("PASS", []))

    def test_e2_source_sha_mismatch_is_refused(self):
        self.assertFails(_pr_result(), "judged commit", head="f" * 40)
        self.assertFails(_pr_result(), "full 40-hex", head=HEAD[:8])

    def test_dirty_tree_is_refused(self):
        result = _pr_result()
        result["source"]["end"]["status"] = [" M newton/_src/solvers/monolithic/cloth.py"]
        self.assertFails(result, "dirty")

    def test_newton_import_outside_worktree_is_refused(self):
        result = _pr_result()
        result["newton_file"] = "/w/Monolithic-refactor/newton/__init__.py"
        self.assertFails(result, "outside")

    def test_asset_mount_unverified_is_refused(self):
        result = _pr_result()
        result["assets"]["verified"] = False
        self.assertFails(result, "retained assets not verified")

    def test_shared_cache_is_refused(self):
        result = _pr_result()
        result["cache"]["cuda"] = "/ws/dev/monolithic/test/cache/ci-local/cache/warp-stage"
        self.assertFails(result, "not a stage cache")

    def test_manifest_absent_at_the_judged_commit_is_fail(self):
        self.assertFails(_pr_result(), "pr_e2e_cases_v1.json absent", pr=None)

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

    def test_missing_case_is_fail(self):
        """Every case and precision of the manifests at the judged commit must be in the record."""
        result = _pr_result()
        del result["parts"]["quick"]["cases"]["franka-grasp/fp32"]
        self.assertFails(result, "quick cases missing: ['franka-grasp/fp32']")
        result = _pr_result()
        result["parts"]["pr-e2e"]["cases"]["extra/fp32"] = {"steps": 1, "inputs": {}}
        self.assertFails(result, "not in the manifest")

    def test_wrong_precision_is_refused(self):
        """A case run in another precision than the manifest's is a missing case plus an unknown one."""
        result = _pr_result()
        cases = result["parts"]["pr-e2e"]["cases"]
        cases["tet-stack/fp64"] = cases.pop("tet-stack/fp32")
        self.assertFails(result, "pr-e2e cases missing: ['tet-stack/fp32']")

    def test_missing_step_is_fail(self):
        """Steps are checked against the manifest, not against a value the record supplies."""
        result = _pr_result()
        case = result["parts"]["pr-e2e"]["cases"]["tet-stack/fp32"]
        case["steps"] = 150
        case["expected_steps"] = 150
        self.assertFails(result, "150 of 300 steps")

    def test_missing_method_sidecar_is_refused(self):
        result = _pr_result()
        result["parts"]["pr-e2e"]["cases"]["tet-stack/fp32"]["inputs"] = {}
        self.assertFails(result, "input fixtures/tet_stack.json missing")
        result = _pr_result()
        result["parts"]["quick"]["cases"]["sharpa-lift/fp64"]["inputs"] = {"snapshots/x.npz": "0" * 64}
        self.assertFails(result, "not at the manifest sha256")

    def test_case_without_method_sidecar_is_refused(self):
        bare = copy.deepcopy(PR_E2E)
        bare["cases"][0]["inputs"] = {}
        self.assertFails(_pr_result(), "lists no input", pr=bare)

    def test_negative_control_without_provenance_is_refused(self):
        controls = _controls()
        del controls["cases"]["fist-self"]
        self.assertFails(_pr_result(), "fist-self: no feature-off negative control", controls=controls)
        controls = _controls()
        controls["cases"]["tet-stack"]["sha256"] = "0" * 64
        self.assertFails(_pr_result(), "negative control record missing, changed", controls=controls)
        controls = _controls()
        controls["cases"]["tet-stack"]["failed_gates"] = []
        self.assertFails(_pr_result(), "without failed gates", controls=controls)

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
    def judge(self, judged=None, perturbed=None, reference=None, head=HEAD, manifest=QUICK):
        fail, _, details = tt.judge_e3(
            reference or _report(tt.REFERENCE_SHA),
            judged or _report(HEAD),
            perturbed or _perturbed(),
            head,
            manifest,
        )
        return fail, details

    def assertFails(self, text, **kwargs):
        fail, _ = self.judge(**kwargs)
        self.assertTrue(any(text in f for f in fail), fail)

    def test_identical_full_windows_pass(self):
        fail, details = self.judge()
        self.assertEqual(fail, [])
        self.assertEqual(details["cpu_configurations"], {"actor-coupling/cpu/fp64": "IDENTICAL"})
        self.assertEqual(len(details["quick_windows"]), 8)

    def test_missing_step_is_fail(self):
        """Both sides traced for fewer steps than the quick window: refused even though they are identical."""
        self.assertFails(
            "traced steps, the quick window has",
            judged=_report(HEAD, short=100),
            reference=_report(tt.REFERENCE_SHA, short=100),
        )

    def test_reference_sha_mismatch_is_refused(self):
        self.assertFails("reference trace is of", reference=_report(HEAD))
        self.assertFails("judged trace is of", judged=_report(tt.REFERENCE_SHA))

    def test_short_head_is_refused(self):
        self.assertFails("full 40-hex", head=HEAD[:1])

    def test_any_window_difference_or_gap_is_fail(self):
        judged = _report(HEAD)
        judged["scenes"]["quick-franka-grasp/cuda:0/fp64"]["records"][40]["state"] = "z"
        self.assertFails("quick-franka-grasp/cuda:0/fp64: DIFFERENT", judged=judged)
        judged = _report(HEAD)
        del judged["scenes"]["quick-sharpa-lift/cuda:0/fp32"]
        self.assertFails("quick-sharpa-lift/cuda:0/fp32: MISSING", judged=judged)

    def test_cpu_diagnostic_difference_blocks(self):
        judged = _report(HEAD)
        judged["scenes"]["actor-coupling/cpu/fp64"]["records"][5]["state"] = "z"
        self.assertFails("CPU diagnostic configuration actor-coupling/cpu/fp64: DIFFERENT", judged=judged)
        reference, judged = _report(tt.REFERENCE_SHA), _report(HEAD)
        for report in (reference, judged):
            del report["scenes"]["actor-coupling/cpu/fp64"]
        self.assertFails("no CPU diagnostic configuration", reference=reference, judged=judged)

    def test_allowed_module_diff_is_refused(self):
        """A scene-builder difference fails; there is no allowance in the stage verdict."""
        judged = _report(HEAD)
        judged["identity"]["scene_modules"]["quick_scenes"]["sha256"] = "w" * 64
        self.assertFails("scene-builder modules differ", judged=judged)

    def test_snapshot_hash_mismatch_is_refused(self):
        """A snapshot whose sha256 differs from the manifest raises in the trace (ERROR); an input that differs
        between the sides is refused as well."""
        judged = _report(HEAD)
        judged["scenes"]["quick-sharpa-close/cuda:0/fp64"] = {"status": "ERROR", "error": "snapshot sha256 mismatch"}
        self.assertFails("quick-sharpa-close/cuda:0/fp64: ERROR", judged=judged)
        judged = _report(HEAD)
        judged["identity"]["input_sha256"][tt.QUICK_MANIFEST]["sha256"] = "r" * 64
        self.assertFails("trace inputs differ", judged=judged)

    def test_trace_of_another_tool_or_dirty_tree_is_refused(self):
        judged = _report(HEAD)
        judged["identity"]["tool_sha256"] = "0" * 64
        self.assertFails("judged trace written by another trace tool", judged=judged)
        judged = _report(HEAD)
        judged["identity"]["checkout_newton_status"] = " M newton/x.py"
        self.assertFails("dirty newton/", judged=judged)
        judged = _report(HEAD)
        judged["identity_drift"] = {"checkout_head": ["a", "b"]}
        self.assertFails("identity drifted", judged=judged)

    def test_negative_control_without_provenance_is_refused(self):
        self.assertFails("perturbation not applied", perturbed=_report(tt.REFERENCE_SHA))
        cpu = _perturbed()
        cpu["perturb"]["key"] = "actor-coupling/cpu/fp64"
        self.assertFails("perturbation not applied on a quick window", perturbed=cpu)
        late = _perturbed(step=3)
        late["perturb"]["step"] = 2  # the recorded step does not match where the traces part
        self.assertFails("expected DIFFERENT first at step 2", perturbed=late)
        other = _perturbed()
        other["identity"]["checkout_head"] = HEAD
        self.assertFails("not a perturbed trace of the reference commit", perturbed=other)


class TestE4(unittest.TestCase):
    def judge(self, suite=None, nightly=None, approved=None, head=HEAD, ci_sha=CI_SHA, refs=()):
        reference_stage = _record("stage", known=("stage::fp32::cable-cantilever", "stage::fp64::helix"))
        fail, diagnostic, details = tt.judge_e4(
            suite or _record("suite", "CLEAN_WITH_RETRIES", known=()),
            nightly or _record("nightly"),
            _record("suite", "CLEAN_WITH_RETRIES", known=()),
            reference_stage,
            approved,
            head,
            ci_sha,
            refs,
        )
        return tt._conclusion(fail, diagnostic), fail, details

    def assertFails(self, text, **kwargs):
        conclusion, fail, _ = self.judge(**kwargs)
        self.assertEqual(conclusion, "FAIL")
        self.assertTrue(any(text in f for f in fail), fail)

    def test_known_only_with_reference_known_set_passes(self):
        conclusion, fail, details = self.judge()
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["known_fail"]["nightly"], ["stage::fp32::cable-cantilever"])

    def test_e4_source_sha_mismatch_is_refused(self):
        self.assertFails("nightly source", nightly=_record("nightly", sha="f" * 40))
        self.assertFails("full 40-hex", head=HEAD[:8])

    def test_ci_commit_is_bound(self):
        self.assertFails("CI commit", ci_sha="d2" * 20)
        self.assertFails("--ci-sha must be", ci_sha="c1")

    def test_e4_reference_without_provenance_is_refused(self):
        self.assertFails("is not run 47052560153", refs=["reference stage record x is not run 47052560153"])
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder) / "result.json"
            fake.write_text(json.dumps(_record("nightly")))
            problems = tt.reference_problems({"stage": fake})
        self.assertEqual(len(problems), 1)
        self.assertIn("47052560153", problems[0])

    def test_e4_missing_plan_is_fail(self):
        nightly = _record("nightly")
        nightly["planned"] = []
        self.assertFails("lists no planned item", nightly=nightly)
        nightly = _record("nightly")
        nightly["planned"].append("stage::fp32::materials")
        self.assertFails("planned item(s) without a result", nightly=nightly)

    def test_inconclusive_or_not_run_is_fail(self):
        self.assertFails("nightly verdict INCONCLUSIVE", nightly=_record("nightly", verdict="INCONCLUSIVE"))
        nightly = _record("nightly")
        nightly["items"][0]["outcome"] = "NOT_RUN"
        self.assertFails("without a result", nightly=nightly)

    def test_known_fail_set_must_equal_the_reference(self):
        new = _record("nightly", known=("stage::fp32::cable-cantilever", "stage::fp32::tet-e3"))
        self.assertFails("new ['stage::fp32::tet-e3']", nightly=new)
        approved = {"approved_by": "user", "date": "2026-12-05", "source": "TT/D2.md", "items": ["stage::fp32::tet-e3"]}
        conclusion, fail, _ = self.judge(nightly=new, approved=approved)
        self.assertEqual(conclusion, "PASS", fail)
        self.assertFails("absent", nightly=_record("nightly", known=()))
        self.assertFails("suite KNOWN_FAIL set differs", suite=_record("suite", known=("cuda::test_y",)))

    def test_approval_without_provenance_is_refused(self):
        new = _record("nightly", known=("stage::fp32::cable-cantilever", "stage::fp32::tet-e3"))
        self.assertFails("approved_by=user", nightly=new, approved={"items": ["stage::fp32::tet-e3"]})

    def test_daily_must_be_fp32_stage(self):
        nightly = _record("nightly")
        nightly["options"]["precisions"] = ["fp64", "fp32"]
        self.assertFails("expected ['fp32']", nightly=nightly)

    def test_retries_need_a_user_disposition(self):
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        suite["items"].append(
            {"id": "cuda::test_spatial_workload_cuda_0", "outcome": "PASS", "classification": "PASS_AFTER_RETRY"}
        )
        conclusion, _, details = self.judge(suite=suite)
        self.assertEqual(conclusion, "PASS")
        self.assertEqual(details["needs_user_disposition"], ["cuda::test_spatial_workload_cuda_0"])


class TestVerdictFile(unittest.TestCase):
    def test_verdict_records_tool_identity(self):
        """The written verdict names this tool, its sha256, the judged commit and the sha256 of every input."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = {}
            for name, report in (
                ("ref", _report(tt.REFERENCE_SHA)),
                ("judged", _report(HEAD)),
                ("perturbed", _perturbed()),
            ):
                paths[name] = folder / f"{name}.json"
                paths[name].write_text(json.dumps(report))
            out = folder / "verdict.json"
            argv = ["e3", "--reference-trace", str(paths["ref"]), "--judged-trace", str(paths["judged"])]
            argv += ["--perturbed-trace", str(paths["perturbed"]), "--head", HEAD, "--output", str(out)]
            tt.main(argv)
            verdict = json.loads(out.read_text())
        # HEAD is not a commit of this checkout, so the quick manifest is absent there: FAIL, with a message.
        self.assertEqual(verdict["conclusion"], "FAIL")
        self.assertTrue(any("absent at the judged commit" in f for f in verdict["fail"]), verdict["fail"])
        self.assertEqual(verdict["tool_sha256"], tt.sha256(tt.TOOL))
        self.assertEqual(verdict["head"], HEAD)
        self.assertEqual(len(verdict["inputs"]), 3)

    def test_malformed_record_is_fail_with_message(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            bad = folder / "bad.json"
            bad.write_text(json.dumps({"identity": {}}))
            out = folder / "verdict.json"
            argv = ["e3", "--reference-trace", str(bad), "--judged-trace", str(bad), "--perturbed-trace", str(bad)]
            self.assertEqual(tt.main([*argv, "--head", HEAD, "--output", str(out)]), 1)
            verdict = json.loads(out.read_text())
        self.assertEqual(verdict["conclusion"], "FAIL")
        self.assertIn("record field missing or malformed", verdict["fail"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]])
