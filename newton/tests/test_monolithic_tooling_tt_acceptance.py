# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stage TT verdicts E2 (pr tier), E3 (bitwise quick windows) and E4 (daily) on constructed records."""

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.monolithic_reference import tet_bitwise_trace
from scripts.monolithic_reference import tt_acceptance as tt

HEAD = "1234abcd" + "0" * 32
BASE = "765ac1e1" + "0" * 32
CI_SHA = "c1" * 20
QUICK = json.loads((tt.ROOT / tt.QUICK_MANIFEST).read_text())
PR_E2E = {
    "version": 1,
    "cases": [
        {
            "id": "tet-stack",
            "precision": "fp32",
            "steps": 300,
            "inputs": {"fixtures/tet_stack.json": "a" * 64},
            "gates": {"penetration": {"limit": 0.002, "op": "le"}, "stopped": {"limit": 5, "op": "le"}},
        },
        {
            "id": "fist-self",
            "precision": "fp32",
            "steps": 200,
            "inputs": {"fixtures/fist.json": "b" * 64},
            "gates": {"penetration": {"limit": 0.002, "op": "le"}},
        },
    ],
}
PR_E2E_SHA = "f0" * 32  # the sha256 of the pr-e2e manifest committed at the judged commit
WORKTREE = "/ws/worktrees/Monolithic-tt"
CACHE = "/ws/dev/monolithic/test/cache/tt-"
RUN_DIR = Path("/r")
ASSETS = "d" * 64
SELECTION = {
    "cpu-unit": {"tests": ["TestA.test_x", "TestA.test_y", "TestA.test_asset"], "expected_skips": ["TestA.test_asset"]},
    "cuda-affected": {"tests": ["TestB.test_z_cuda_0"]},
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _junit(ids, failing=(), skipped=("TestA.test_asset",)):
    def body(i):
        if i in failing:
            return '<failure message="x"/>'
        return '<skipped message="asset"/>' if i in skipped else ""

    cases = "".join(
        f'<testcase classname="{i.split(".")[0]}" name="{i.split(".")[1]}">{body(i)}</testcase>' for i in ids
    )
    return f"<testsuite>{cases}</testsuite>".encode()


def _control_record(spec, **changes):
    record = {
        "schema": tt.PR_CASE_SCHEMA,
        "case": spec["id"],
        "precision": spec["precision"],
        "steps": spec["steps"],
        "inputs": dict(spec["inputs"]),
        "feature_off": True,
        "source_head": "e" * 40,
        "worktree": WORKTREE,
        "newton_file": WORKTREE + "/newton/__init__.py",
        "checkout_status": [],
        "end": {"source_head": "e" * 40, "checkout_status": []},
        "device": "cuda:0",
        "graph": "production",
        "status": "FAIL",
        "manifest_sha256": PR_E2E_SHA,
        "gates": {
            "complete": {"value": spec["steps"], "limit": spec["steps"], "passed": True},
            **{name: {"value": 1.0, "limit": gate["limit"], "passed": False} for name, gate in spec["gates"].items()},
        },
    }
    return json.dumps({**record, **changes}).encode()


def _case(case_id):
    return next(c for c in PR_E2E["cases"] if c["id"] == case_id)


def _files():
    """Bytes the judge reads by path: the unit junit files and the negative control records."""
    files = {
        "/r/cpu.xml": _junit(SELECTION["cpu-unit"]["tests"]),
        "/r/cuda.xml": _junit(SELECTION["cuda-affected"]["tests"]),
    }
    for case in PR_E2E["cases"]:
        files[f"/c/{case['id']}-off.json"] = _control_record(case)
    for job in tt.QUICK_STAGE_JOBS:
        files[_status_path(job)] = _status_file(job)
    files["/r/remote-tree/manifest.json"] = _remote_manifest()
    return files


def _status_path(job):
    """Where ci.py quick writes the job's status file (the remote tree's sits in its task folder)."""
    if job.startswith("remote-tree/"):
        return "/r/remote-tree/turn-knob/summary.json"
    return f"/r/{job.replace('/', '_')}.json"


def _remote_manifest(worktree=WORKTREE, head=HEAD, **changes):
    record = {
        "git_head": head,
        "newton_import": worktree + "/newton/__init__.py",
        "precision": "fp64",
        "task": "turn-knob",
        "remote_tree": True,
    }
    return json.dumps({**record, **changes}).encode()


def _status_file(job, worktree=WORKTREE, **changes):
    """A PASS status file as the job's runner writes it (tet receipt or remote-tree summary)."""
    name, precision = job.rsplit("/", 1)
    if name.startswith("tet/"):
        record = {
            "status": "PASS",
            "kind": "cantilever",
            "cells": [20, 2, 2] if name.endswith("-2") else [40, 4, 4],
            "precision": precision,
            "environment": {"newton": worktree + "/newton/__init__.py"},
        }
    else:
        record = {"status": "PASS", "task": "turn-knob", "complete": True, "steps": 2000, "expected_steps": 2000}
    return json.dumps({**record, **changes}).encode()


def _passing(limit, op):
    """A gate record that passes ``op limit`` as the runners report it."""
    if op == "grasp":
        return {"value": 0.0, "limit": limit["ground_weight_fraction_max"] * 2.0, "weight": 2.0, "passed": True}
    value = {"eq": limit, "le": 0, "lt": 0, "gt": limit + 0.5, "ge": limit}[op]
    return {"value": value, "limit": limit, "passed": True}


def _part_cases(expectations):
    return {
        key: {
            "steps": steps,
            "inputs": dict(inputs),
            "gates": {name: _passing(limit, op) for name, (limit, op) in gates.items()},
        }
        for key, (steps, inputs, gates) in expectations.items()
    }


def _pr_result(files=None):
    files = files or _files()
    part = {"conclusion": "CLEAN", "complete": True, "compiled": 0}
    return {
        "schema": tt.PR_LOCAL_SCHEMA,
        "tier": "pr-local",
        "source": {"start": {"head": HEAD, "status": []}, "end": {"head": HEAD, "status": []}},
        "worktree": WORKTREE,
        "newton_file": WORKTREE + "/newton/__init__.py",
        "assets": {"verified": True, "manifest_sha256": ASSETS},
        "cache": {"cpu": CACHE + "cpu", "cuda": CACHE + "cuda"},
        "gpu": {"exclusive": True, "other_processes": []},
        "parts": {
            "cpu-unit": {
                **part,
                "device": "cpu",
                "junit": {"path": "/r/cpu.xml", "sha256": _digest(files["/r/cpu.xml"])},
            },
            "cuda-unit": {
                **part,
                "device": "cuda:0",
                "junit": {"path": "/r/cuda.xml", "sha256": _digest(files["/r/cuda.xml"])},
            },
            "quick": {
                **part,
                "device": "cuda:0",
                "graph": "production",
                "cases": _part_cases(tt.quick_expectations(QUICK)),
                "stage_jobs": {
                    job: {
                        "exit_code": 0,
                        "status_file": {"path": _status_path(job), "sha256": _digest(files[_status_path(job)])},
                    }
                    for job in tt.QUICK_STAGE_JOBS
                },
            },
            "pr-e2e": {
                **part,
                "device": "cuda:0",
                "graph": "production",
                "cases": _part_cases(tt.pr_e2e_expectations(PR_E2E)),
            },
        },
        "conclusion": "CLEAN",
        "wall_s": 1500.0,
    }


def _controls(files=None):
    files = files or _files()
    return {
        "cases": {
            f"{case['id']}/{case['precision']}": {
                "record": f"/c/{case['id']}-off.json",
                "sha256": _digest(files[f"/c/{case['id']}-off.json"]),
                "commit": "e" * 40,
                "failed_gates": ["penetration"],
            }
            for case in PR_E2E["cases"]
        }
    }


# E3 traces: each side's inputs and builder modules, with the bytes committed at every HEAD.
COMMITTED = {
    tt.QUICK_MANIFEST: b"quick manifest",
    "scripts/monolithic_reference/quick_scenes.py": b"quick scenes",
}


def _show(head, rel):
    return COMMITTED.get(rel)


def _report(head, *, short=None):
    """A trace report of every quick window at full length and the CPU configurations, as the trace tool writes."""
    scenes = {}
    for key, steps in tt.window_steps(QUICK).items():
        n = steps if short is None else short
        scenes[key] = {
            "status": "TRACED",
            "records": [{"state": f"s{i}", "forces": f"f{i}", "stats": {"newton": i}, "error": None} for i in range(n)],
        }
    for key in tt.CPU_CONFIGURATIONS:
        scenes[key] = {
            "status": "TRACED",
            "records": [{"state": f"c{i}", "stats": {"newton": i}, "error": None} for i in range(100)],
        }
    checkout = f"/c/{head[:8]}"
    identity = {
        "tool_sha256": tet_bitwise_trace.tool_sha256(),
        "tool": "/tool/scripts/monolithic_reference/tet_bitwise_trace.py",
        "tool_head": HEAD,
        "checkout": checkout,
        "checkout_head": head,
        "checkout_newton_status": "",
        "assets": {"manifest_sha256": "m" * 64},
        "input_sha256": {
            tt.QUICK_MANIFEST: {
                "path": f"{checkout}/{tt.QUICK_MANIFEST}",
                "sha256": _digest(COMMITTED[tt.QUICK_MANIFEST]),
            }
        },
        "scene_modules": {
            "quick_scenes": {
                "path": f"{checkout}/scripts/monolithic_reference/quick_scenes.py",
                "sha256": _digest(COMMITTED["scripts/monolithic_reference/quick_scenes.py"]),
            }
        },
    }
    return {"identity": identity, "identity_drift": {}, "scenes": scenes}


def _perturbed(key="quick-sharpa-close/cuda:0/fp32", step=3):
    report = _report(tt.REFERENCE_SHA)
    for record in report["scenes"][key]["records"][step - 1 :]:
        record["state"] += "x"
    report["perturb"] = {"key": key, "step": step, "field": "velocity", "applied": True, "error": None}
    return report


REFERENCE_SUITE_PLAN = ["cpu::TestA.test_x", "cuda::TestB.test_z_cuda_0", "cpu::TestA.test_asset"]
REFERENCE_STAGE_PLAN = ["stage::fp64::nightly", "stage::fp32::nightly", "stage::fp32::materials"]
STAGE_GATES = ["stage::fp32::nightly::franka-cube::penetration", "stage::fp64::nightly::franka-cube::penetration"]
TET_E3_COMMAND = [["run_tet_contact", "E3", "--recipe", "fixtures/e3.json", "--output", "{output}"]]
REGISTRY = {
    "features": [
        {
            "id": "tet-tet",
            "daily": {
                "job": "stage::fp32::tet-e3",
                "inputs": ["fixtures/e3.json"],
                "command": TET_E3_COMMAND,
                "assets": ["inputs/tet"],
            },
        }
    ]
}
REGISTRY_INPUTS = {"fixtures/e3.json": "9" * 64}
REGISTRY_ASSETS = {"inputs/tet": "a" * 64}
APPROVAL = {"approved_by": "user", "date": "2026-12-05", "source": "TT/D2.md"}


def _record(tier, verdict="KNOWN_ONLY", known=("stage::fp32::cable-cantilever",), sha=HEAD, planned=None, gates=None):
    """A CI record: one item per planned job or test (role gate), gate items, and KNOWN_FAIL items."""
    if planned is None:
        if tier == "suite":
            planned = REFERENCE_SUITE_PLAN
        else:
            planned = [p for p in REFERENCE_STAGE_PLAN if tier == "stage" or "fp32" in p]
            planned += ["stage::fp32::tet-e3"] if tier == "nightly" else []
    if gates is None:
        gates = [] if tier == "suite" else [g for g in STAGE_GATES if tier == "stage" or "fp32" in g]
    items = []
    for p in planned:
        item = {"id": p, "kind": "scene", "role": "gate", "outcome": "PASS", "classification": "PASS"}
        if p == "cpu::TestA.test_asset":
            item.update(outcome="SKIPPED", classification="SKIPPED")
        if p == "stage::fp32::tet-e3":
            item.update(inputs=dict(REGISTRY_INPUTS), command=TET_E3_COMMAND, assets=dict(REGISTRY_ASSETS))
        items.append(item)
    items += [{"id": g, "kind": "gate", "role": "gate", "outcome": "PASS", "classification": "PASS"} for g in gates]
    if tier != "suite":
        items.append({"id": "stage::fp32::nightly::sharpa::grasp", "role": "diagnostic", "outcome": "FAIL"})
    items += [
        {"id": k, "kind": "gate", "role": "gate", "outcome": "FAIL", "classification": "KNOWN_FAIL"} for k in known
    ]
    return {
        "tier": tier,
        "state": "COMPLETE",
        "identity": {"tier": tier, "source_sha": sha, "ci_sha": CI_SHA},
        "verdict": verdict,
        "planned": list(planned),
        "items": items,
        "options": {"precisions": ["fp32"], "skip": []},
        "run_errors": [],
    }


class TestE2(unittest.TestCase):
    def judge(self, result, *, files=None, controls="default", pr="default", head=HEAD, assets=ASSETS, base=BASE):
        files = files or _files()
        self.selected = []

        def read(path):
            if str(path) not in files:
                raise FileNotFoundError(path)
            return files[str(path)]

        def select(kind, *, base):
            self.selected.append((kind, base))
            return SELECTION[kind]

        fail, diagnostic = tt.judge_e2(
            result,
            head,
            QUICK,
            PR_E2E if pr == "default" else pr,
            _controls(files) if controls == "default" else controls,
            asset_manifest_sha=assets,
            pr_manifest_sha=PR_E2E_SHA,
            select=select,
            run_dir=RUN_DIR,
            base=base,
            read=read,
            ancestor=lambda commit: commit == "e" * 40,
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
        result["newton_file"] = "/ws/worktrees/Monolithic-refactor/newton/__init__.py"
        self.assertFails(result, "outside")

    def test_asset_mount_unverified_is_refused(self):
        for assets, verified, committed_sha in (
            (ASSETS, False, ASSETS),
            ("x", "yes", ASSETS),
            (ASSETS, True, "e" * 64),
            (ASSETS, True, None),
        ):
            with self.subTest(verified=verified, committed=committed_sha):
                result = _pr_result()
                result["assets"] = {"verified": verified, "manifest_sha256": assets}
                self.assertFails(result, "retained assets not verified", assets=committed_sha)

    def test_shared_cache_is_refused(self):
        for path in (
            "/ws/dev/monolithic/test/cache/ci-local/cache/warp-stage",
            "/ws/dev/monolithic/test/cache/p9f-cuda",
        ):
            with self.subTest(path):
                result = _pr_result()
                result["cache"]["cuda"] = path
                self.assertFails(result, "is not the stage cache")

    def test_manifest_absent_at_the_judged_commit_is_fail(self):
        self.assertFails(_pr_result(), "pr_e2e_cases_frozen_v1.json absent", pr=None)
        self.assertFails(_pr_result(), "pr_e2e_cases_frozen_v1.json lists no case", pr={"version": 1, "cases": []})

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
        result["parts"]["cpu-unit"]["complete"] = "yes"
        self.assertFails(result, "incomplete")

    def test_missing_build_count_is_fail(self):
        for value in (None, False, "0"):
            with self.subTest(value=value):
                result = _pr_result()
                result["parts"]["pr-e2e"]["compiled"] = value
                self.assertFails(result, "part pr-e2e lacks its build count")

    def test_selection_kind_and_base_are_the_judges(self):
        """The judge recomputes each unit selection with the part's fixed kind and its own base; a selection the
        record declares is ignored."""
        result = _pr_result()
        result["parts"]["cuda-unit"]["selection"] = {"kind": "cpu-unit", "base": HEAD}
        self.judge(result)
        self.assertEqual(self.selected, [("cpu-unit", None), ("cuda-affected", BASE)])
        self.assertFails(_pr_result(), "no merge base", base=None)

    def test_unit_part_not_matching_selection_is_fail(self):
        """The junit must hold exactly the selection recomputed at the judged commit, with no failure."""
        files = _files()
        files["/r/cpu.xml"] = _junit(["TestA.test_x", "TestA.test_asset"])
        self.assertFails(_pr_result(files), "missing ['TestA.test_y']", files=files)
        files = _files()
        files["/r/cpu.xml"] = _junit([*SELECTION["cpu-unit"]["tests"], "TestC.test_extra"])
        self.assertFails(_pr_result(files), "extra ['TestC.test_extra']", files=files)
        files = _files()
        files["/r/cuda.xml"] = _junit(SELECTION["cuda-affected"]["tests"], failing=SELECTION["cuda-affected"]["tests"])
        self.assertFails(_pr_result(files), "1 failure(s) or error(s)", files=files)
        result = _pr_result()
        result["parts"]["cpu-unit"]["junit"]["sha256"] = "0" * 64
        self.assertFails(result, "not at its recorded sha256")
        result = _pr_result()
        del result["parts"]["cuda-unit"]["junit"]
        self.assertFails(result, "junit missing")

    def test_junit_outside_the_run_directory_is_refused(self):
        files = _files()
        for path in ("/old/cpu.xml", "/r/../old/cpu.xml"):
            with self.subTest(path):
                files[path] = files["/r/cpu.xml"]
                result = _pr_result(files)
                result["parts"]["cpu-unit"]["junit"]["path"] = path
                self.assertFails(result, "not in the run directory", files=files)

    def test_duplicate_test_ids_are_refused(self):
        """newton's junit names the class only; a failing test followed by a passing one of the same id is refused."""
        files = _files()
        ids = SELECTION["cuda-affected"]["tests"]
        failing = _junit(ids, failing=ids).replace(b"</testsuite>", b"")
        files["/r/cuda.xml"] = failing + _junit(ids).replace(b"<testsuite>", b"")
        self.assertFails(_pr_result(files), "duplicated test ids in the junit", files=files)

    def test_all_skipped_unit_part_is_fail(self):
        """A skip the selection does not expect is not coverage."""
        files = _files()
        files["/r/cuda.xml"] = _junit(SELECTION["cuda-affected"]["tests"], skipped=SELECTION["cuda-affected"]["tests"])
        self.assertFails(_pr_result(files), "1 unexpected skip(s)", files=files)
        files = _files()
        files["/r/cpu.xml"] = _junit(SELECTION["cpu-unit"]["tests"], skipped=SELECTION["cpu-unit"]["tests"])
        self.assertFails(_pr_result(files), "2 unexpected skip(s)", files=files)

    def test_missing_case_is_fail(self):
        """Every case and precision of the manifests at the judged commit must be in the record."""
        result = _pr_result()
        del result["parts"]["quick"]["cases"]["franka-grasp/fp32"]
        self.assertFails(result, "quick cases missing: ['franka-grasp/fp32']")
        result = _pr_result()
        result["parts"]["pr-e2e"]["cases"]["extra/fp32"] = {"steps": 1, "inputs": {}}
        self.assertFails(result, "not in the manifest")

    def test_missing_gate_is_fail(self):
        """Every gate of a case must be reported and pass the manifest limit, recomputed by the judge."""
        result = _pr_result()
        del result["parts"]["quick"]["cases"]["sharpa-lift/fp64"]["gates"]["det_f"]
        self.assertFails(result, "gate det_f None")
        result = _pr_result()
        result["parts"]["pr-e2e"]["cases"]["tet-stack/fp32"]["gates"]["stopped"]["passed"] = False
        self.assertFails(result, "gate stopped")
        bare = copy.deepcopy(PR_E2E)
        del bare["cases"][0]["gates"]
        self.assertFails(_pr_result(), "lists no gate", pr=bare)

    def test_gate_limit_is_the_manifests(self):
        """A runner that applies another limit or comparison, or reports passed for a failing value, is refused."""
        gate = lambda result: result["parts"]["quick"]["cases"]["franka-grasp/fp64"]["gates"]  # noqa: E731
        result = _pr_result()
        gate(result)["penetration"] = {"value": 0.5, "limit": 1.0, "passed": True}
        self.assertFails(result, "gate penetration 0.5 against 1.0")
        result = _pr_result()
        gate(result)["penetration"]["value"] = 0.5
        self.assertFails(result, "gate penetration 0.5")
        result = _pr_result()
        gate(result)["det_f"]["value"] = gate(result)["det_f"]["limit"]  # det F must exceed the limit
        self.assertFails(result, "gate det_f")
        result = _pr_result()
        gate(result)["complete"]["value"] = 499
        self.assertFails(result, "gate complete 499")
        result = _pr_result()
        grasp = result["parts"]["quick"]["cases"]["franka-grasp/fp32"]["gates"]["grasp"]
        grasp["limit"] = grasp["limit"] * 10
        self.assertFails(result, "gate grasp")
        result = _pr_result()
        gate(result)["stopped_steps"]["value"] = float("nan")
        self.assertFails(result, "gate stopped_steps nan")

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
        del controls["cases"]["fist-self/fp32"]
        self.assertFails(_pr_result(), "fist-self/fp32: no feature-off negative control", controls=controls)
        controls = _controls()
        controls["cases"]["tet-stack/fp32"]["sha256"] = "0" * 64
        self.assertFails(_pr_result(), "not at its stated sha256", controls=controls)
        controls = _controls()
        controls["cases"]["tet-stack/fp32"]["failed_gates"] = ["made-up"]
        self.assertFails(_pr_result(), "are not feature gates of the case", controls=controls)
        controls = _controls()
        controls["cases"]["tet-stack/fp32"]["commit"] = "0" * 40
        self.assertFails(_pr_result(), "not an ancestor", controls=controls)
        tet = _case("tet-stack")
        for changes, text in (
            ({"case": "fist-self"}, "not a pr-e2e-case/1 result of tet-stack"),
            ({"feature_off": False}, "not run with the feature off"),
            ({"source_head": "9" * 40}, "not the stated commit"),
            ({"steps": 1}, "did not run the manifest case"),
            ({"inputs": {"fixtures/other.json": "c" * 64}}, "did not run the manifest case"),
            ({"checkout_status": [" M x.py"]}, "not from a clean checkout"),
            ({"newton_file": "/elsewhere/newton/__init__.py"}, "not from a clean checkout"),
            ({"gates": {"penetration": {"passed": True}}}, "does not fail"),
        ):
            with self.subTest(text):
                files = _files()
                files["/c/tet-stack-off.json"] = _control_record(tet, **changes)
                self.assertFails(_pr_result(files), text, files=files)
        files = _files()
        files["/c/tet-stack-off.json"] = b"lightwheel-host\n"  # any file at its own sha256 is not a control
        self.assertFails(_pr_result(files), "not JSON", files=files)

    def test_graph_mode_mismatch_is_refused(self):
        result = _pr_result()
        result["parts"]["pr-e2e"]["graph"] = "eager"
        self.assertFails(result, "graph mode")

    def test_over_budget_on_a_warm_exclusive_run_is_fail(self):
        result = _pr_result()
        result["wall_s"] = tt.E2_BUDGET_S + 100.0
        self.assertFails(result, f"over {tt.E2_BUDGET_S:.0f}")
        for wall in (True, float("nan"), -5.0, None):
            with self.subTest(wall=wall):
                result["wall_s"] = wall
                self.assertFails(result, "wall clock not recorded")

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

    def test_negative_control_must_show_the_feature_on_the_judged_setup(self):
        """A control counts only with a failed feature gate (not a hard failure or a Stopped step), run on the
        pr-e2e part's device and graph to a judged end, with an unchanged checkout and the judged manifest."""
        tet = _case("tet-stack")
        changes = {
            "on cpu": {"device": "cpu"},
            "with graph none": {"graph": "none"},
            "did not run to a judged end": {"status": "ERROR"},
            "checkout changed during the case": {"end": {"source_head": "e" * 40, "checkout_status": [" M x.py"]}},
            "another pr-e2e manifest content": {"manifest_sha256": "0" * 64},
        }
        for text, change in changes.items():
            with self.subTest(text):
                files = _files()
                files["/c/tet-stack-off.json"] = _control_record(tet, **change)
                self.assertFails(_pr_result(files), text, files=files)
        for gate in ("hard_failures", "stopped_steps"):  # a solver struggle alone is not feature evidence
            with self.subTest(gate):
                struggle = copy.deepcopy(PR_E2E)
                struggle["cases"][0]["gates"][gate] = {"limit": 0, "op": "le"}
                files = _files()
                files["/c/tet-stack-off.json"] = _control_record(struggle["cases"][0])
                controls = _controls(files)
                controls["cases"]["tet-stack/fp32"]["failed_gates"] = [gate]
                result = _pr_result(files)
                result["parts"]["pr-e2e"]["cases"] = _part_cases(tt.pr_e2e_expectations(struggle))
                conclusion, reasons = self.judge(result, files=files, controls=controls, pr=struggle)
                self.assertEqual(conclusion, "FAIL", reasons)
                self.assertEqual(len(reasons), 1, reasons)  # the control is the only failure
                self.assertIn("are not feature gates", reasons[0])

    def test_negative_control_gate_must_fail_the_manifest_limit(self):
        """A control's failed gate is recomputed: a missing value, a passing value or another limit is refused."""
        tet = _case("tet-stack")
        for gate, text in (
            ({"value": None, "limit": 0.002, "passed": False}, "does not fail"),
            ({"value": 0.0, "limit": 0.002, "passed": False}, "does not fail"),
            ({"value": 1.0, "limit": 5.0, "passed": False}, "does not fail"),
        ):
            with self.subTest(gate=gate):
                files = _files()
                record = json.loads(_control_record(tet))
                record["gates"]["penetration"] = gate
                files["/c/tet-stack-off.json"] = json.dumps(record).encode()
                self.assertFails(_pr_result(files), text, files=files)
        files = _files()
        record = json.loads(_control_record(tet))
        record["gates"]["complete"]["value"] = 12  # the feature-off run crashed early
        files["/c/tet-stack-off.json"] = json.dumps(record).encode()
        self.assertFails(_pr_result(files), "did not complete its steps", files=files)

    def test_quick_stage_jobs_are_required(self):
        """The tet cantilevers and the remote tree that ci.py quick runs stay in the pr tier (PRD 4)."""
        result = _pr_result()
        del result["parts"]["quick"]["stage_jobs"]["remote-tree/fp64"]
        self.assertFails(result, "missing ['remote-tree/fp64']")
        result = _pr_result()
        result["parts"]["quick"]["stage_jobs"]["tet/cantilever-4/fp32"]["exit_code"] = 1
        self.assertFails(result, "tet/cantilever-4/fp32: exit 1")
        files = _files()
        files[_status_path("tet/cantilever-2/fp64")] = b'{"status": "FAIL"}'
        result = _pr_result(files)
        self.assertFails(result, "tet/cantilever-2/fp64: exit 0, status file not PASS", files=files)

    def test_stage_job_status_file_belongs_to_its_job(self):
        """A status file of another precision, case or run, shared, outside the run directory, changed or unreadable
        is refused."""
        for job, changes, text in (
            ("tet/cantilever-4/fp32", {"precision": "fp64"}, "not this job's"),
            ("tet/cantilever-4/fp32", {"cells": [20, 2, 2]}, "not this job's"),
            ("tet/cantilever-2/fp64", {"environment": {"newton": "/elsewhere/newton/__init__.py"}}, "not this job's"),
            ("remote-tree/fp64", {"steps": 12}, "not this job's"),
        ):
            with self.subTest(job=job, changes=changes):
                files = _files()
                files[_status_path(job)] = _status_file(job, **changes)
                self.assertFails(_pr_result(files), text, files=files)
        for changes in (
            {"precision": "fp32"},
            {"git_head": "f" * 40},
            {"newton_import": WORKTREE + "/newton/../../elsewhere/newton/__init__.py"},
            {"remote_tree": False},
            {"task": "other"},
        ):
            with self.subTest(manifest=changes):
                files = _files()
                files["/r/remote-tree/manifest.json"] = _remote_manifest(**changes)
                self.assertFails(_pr_result(files), "remote-tree/fp64: the status file is not this job's", files=files)
        files = _files()
        del files["/r/remote-tree/manifest.json"]
        self.assertFails(_pr_result(files), "remote-tree/fp64: status file unusable", files=files)
        files = _files()
        files[_status_path("tet/cantilever-2/fp32")] = _status_file(
            "tet/cantilever-2/fp32", environment={"newton": WORKTREE + "/newton/../../elsewhere/newton/__init__.py"}
        )
        self.assertFails(_pr_result(files), "tet/cantilever-2/fp32: the status file is not this job's", files=files)
        result = _pr_result()
        jobs = result["parts"]["quick"]["stage_jobs"]
        jobs["tet/cantilever-4/fp64"]["status_file"] = dict(jobs["tet/cantilever-4/fp32"]["status_file"])
        self.assertFails(result, "share status files")
        files = _files()
        files["/old/x.json"] = files[_status_path("remote-tree/fp64")]
        result = _pr_result(files)
        result["parts"]["quick"]["stage_jobs"]["remote-tree/fp64"]["status_file"]["path"] = "/r/../old/x.json"
        self.assertFails(result, "not in the run directory", files=files)
        result = _pr_result()
        result["parts"]["quick"]["stage_jobs"]["remote-tree/fp64"]["status_file"]["sha256"] = "0" * 64
        self.assertFails(result, "status file not PASS at its sha256")
        files = _files()
        files[_status_path("remote-tree/fp64")] = b"not json"
        self.assertFails(_pr_result(files), "status file unusable", files=files)
        result = _pr_result()
        result["parts"]["quick"]["stage_jobs"]["tet/cantilever-8/fp64"] = {}
        self.assertFails(result, "extra ['tet/cantilever-8/fp64']")

    def test_complete_gate_cannot_be_redefined(self):
        loose = copy.deepcopy(PR_E2E)
        loose["cases"][0]["gates"]["complete"] = {"limit": 0, "op": "ge"}
        self.assertFails(_pr_result(), "redefines the complete gate", pr=loose)

    def test_controls_are_keyed_by_precision(self):
        """A case frozen in both precisions needs one control per precision."""
        both = copy.deepcopy(PR_E2E)
        fp64 = {**copy.deepcopy(both["cases"][1]), "precision": "fp64"}
        both["cases"].append(fp64)
        files = _files()
        files["/c/fist-self-fp64-off.json"] = _control_record(fp64)
        result = _pr_result(files)
        result["parts"]["pr-e2e"]["cases"] = _part_cases(tt.pr_e2e_expectations(both))
        controls = _controls(files)
        self.assertFails(
            result, "fist-self/fp64: no feature-off negative control", files=files, pr=both, controls=controls
        )
        controls["cases"]["fist-self/fp64"] = {
            **controls["cases"]["fist-self/fp32"],
            "record": "/c/fist-self-fp64-off.json",
            "sha256": _digest(files["/c/fist-self-fp64-off.json"]),
        }
        conclusion, reasons = self.judge(result, files=files, pr=both, controls=controls)
        self.assertEqual(conclusion, "PASS", reasons)

    def test_part_device_is_bound(self):
        result = _pr_result()
        result["parts"]["pr-e2e"]["device"] = "cpu"
        self.assertFails(result, "part pr-e2e ran on cpu")

    def test_manifest_duplicates_and_pr_e2e_completion(self):
        twice = copy.deepcopy(PR_E2E)
        twice["cases"].append(copy.deepcopy(twice["cases"][0]))
        self.assertFails(_pr_result(), "lists cases twice", pr=twice)
        result = _pr_result()
        del result["parts"]["pr-e2e"]["cases"]["tet-stack/fp32"]["gates"]["complete"]
        self.assertFails(result, "gate complete None")

    def test_duplicated_selection_is_refused(self):
        files = _files()
        result = _pr_result(files)
        SELECTION["cuda-affected"]["tests"].append("TestB.test_z_cuda_0")
        try:
            self.assertFails(result, "duplicated test ids in the selection", files=files)
        finally:
            SELECTION["cuda-affected"]["tests"].pop()

    def test_symlinked_file_is_not_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "cpu.xml"
            target.write_bytes(b"<testsuite/>")
            link = Path(temporary) / "link.xml"
            link.symlink_to(target)
            self.assertEqual(tt._read(target), b"<testsuite/>")
            with self.assertRaises(OSError):
                tt._read(link)


class TestE3(unittest.TestCase):
    def judge(self, judged=None, perturbed=None, reference=None, head=HEAD, manifest=QUICK, show=_show):
        fail, _, details = tt.judge_e3(
            reference or _report(tt.REFERENCE_SHA),
            judged or _report(HEAD),
            perturbed or _perturbed(),
            head,
            manifest,
            show=show,
        )
        return fail, details

    def assertFails(self, text, **kwargs):
        fail, _ = self.judge(**kwargs)
        self.assertTrue(any(text in f for f in fail), fail)

    def test_only_the_pinned_asset_manifest_difference_is_accepted(self):
        """TT stage pre-review: TT-5 added the GraspIt hand to the retained asset manifest (77 files under
        data/external/graspit_human_hand, none read by a quick window), so the manifests of 765ac1e1 and TT differ.
        E3 accepts exactly that pinned pair; the traced inputs must still be equal, and any other manifest fails."""
        ((reference_sha, judged_sha),) = tt.E3_ASSET_ALLOWANCES
        reference, judged, perturbed = _report(tt.REFERENCE_SHA), _report(HEAD), _perturbed()
        for report, sha in ((reference, reference_sha), (perturbed, reference_sha), (judged, judged_sha)):
            report["identity"]["assets"]["manifest_sha256"] = sha
        fail, details = self.judge(reference=reference, judged=judged, perturbed=perturbed)
        self.assertEqual(fail, [])
        self.assertEqual(details["allowed_asset_difference"], [reference_sha, judged_sha])
        for other in ("x" * 64, reference_sha[::-1]):
            with self.subTest(other=other):
                changed = _report(HEAD)
                changed["identity"]["assets"]["manifest_sha256"] = other
                self.assertFails(
                    "retained asset manifests differ", reference=reference, judged=changed, perturbed=perturbed
                )
        swapped = _report(tt.REFERENCE_SHA)
        swapped["identity"]["assets"]["manifest_sha256"] = judged_sha
        mirrored = _report(HEAD)
        mirrored["identity"]["assets"]["manifest_sha256"] = reference_sha
        self.assertFails("retained asset manifests differ", reference=swapped, judged=mirrored)
        fail, details = self.judge()
        self.assertEqual((fail, details["allowed_asset_difference"]), ([], None))

    def test_identical_full_windows_pass(self):
        fail, details = self.judge()
        self.assertEqual(fail, [])
        self.assertEqual(set(details["cpu_configurations"]), set(tt.CPU_CONFIGURATIONS))
        self.assertEqual(len(details["quick_windows"]), 8)
        self.assertEqual(details["trace_tool_sha256"], tet_bitwise_trace.tool_sha256())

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

    def test_ambiguous_quick_window_is_refused(self):
        """Two cases that could each be a scene's window in one precision leave one unchecked: refused."""
        manifest = copy.deepcopy(QUICK)
        close = next(c for c in manifest["cases"] if c["id"] == "sharpa-close")
        close["gates"]["fp32"] = copy.deepcopy(close["gates"]["fp64"])  # sharpa-close-fp32 also exists
        self.assertFails("several quick cases could be its window", manifest=manifest)

    def test_duplicated_quick_case_is_refused(self):
        manifest = copy.deepcopy(QUICK)
        short = {**copy.deepcopy(manifest["cases"][4]), "steps": 10}  # franka-grasp, both precisions
        manifest["cases"].insert(0, short)
        self.assertFails("lists cases twice", manifest=manifest)

    def test_any_window_difference_or_gap_is_fail(self):
        judged = _report(HEAD)
        judged["scenes"]["quick-franka-grasp/cuda:0/fp64"]["records"][40]["state"] = "z"
        self.assertFails("quick-franka-grasp/cuda:0/fp64: DIFFERENT", judged=judged)
        judged = _report(HEAD)
        del judged["scenes"]["quick-sharpa-lift/cuda:0/fp32"]
        self.assertFails("quick-sharpa-lift/cuda:0/fp32: MISSING", judged=judged)

    def test_other_traced_difference_blocks(self):
        reference, judged = _report(tt.REFERENCE_SHA), _report(HEAD)
        for report, state in ((reference, "a"), (judged, "b")):
            report["scenes"]["tet-cantilever-2/cuda:0/fp32"] = {
                "status": "TRACED",
                "records": [{"state": state, "stats": {}, "error": None}],
            }
        self.assertFails(
            "traced configuration tet-cantilever-2/cuda:0/fp32: DIFFERENT", reference=reference, judged=judged
        )

    def test_cpu_diagnostic_difference_blocks(self):
        judged = _report(HEAD)
        judged["scenes"]["actor-coupling/cpu/fp64"]["records"][5]["state"] = "z"
        self.assertFails("CPU diagnostic configuration actor-coupling/cpu/fp64: DIFFERENT", judged=judged)
        reference, judged = _report(tt.REFERENCE_SHA), _report(HEAD)
        for report in (reference, judged):
            del report["scenes"]["single-cube-r2/cpu/fp32"]
        self.assertFails(
            "CPU diagnostic configuration single-cube-r2/cpu/fp32: None", reference=reference, judged=judged
        )

    def test_unpinned_module_diff_is_refused(self):
        """A scene-builder difference that no allowance pins fails."""
        judged = _report(HEAD)
        judged["identity"]["scene_modules"]["quick_scenes"]["sha256"] = "w" * 64
        self.assertFails("scene-builder modules differ", judged=judged)

    def test_pinned_module_difference_needs_both_bytes(self):
        """A pinned difference passes only with the pinned bytes on both sides; any other module still fails."""
        rel = "scripts/monolithic_reference/quick_scenes.py"
        fixed = b"quick scenes, control without the window"

        def show(head, path):
            return fixed if path == rel and head == HEAD else _show(head, path)

        judged = _report(HEAD)
        judged["identity"]["scene_modules"]["quick_scenes"]["sha256"] = _digest(fixed)
        pinned = {"quick_scenes": (_digest(COMMITTED[rel]), _digest(fixed))}
        with patch.dict(tt.E3_MODULE_ALLOWANCES, pinned, clear=True):
            fail, details = self.judge(judged=judged, show=show)
            self.assertEqual(fail, [])
            self.assertEqual(details["allowed_module_differences"], {"quick_scenes": list(pinned["quick_scenes"])})
            other = copy.deepcopy(judged)
            other["identity"]["scene_modules"]["state_snapshots"] = {"path": f"/c/{HEAD[:8]}/s.py", "sha256": "s" * 64}
            self.assertTrue(
                any(
                    "scene-builder modules differ: ['state_snapshots']" in f
                    for f in self.judge(judged=other, show=show)[0]
                )
            )
        for pair in ((_digest(COMMITTED[rel]), "w" * 64), ("w" * 64, _digest(fixed))):
            with patch.dict(tt.E3_MODULE_ALLOWANCES, {"quick_scenes": pair}, clear=True):
                self.assertFails("scene-builder modules differ: ['quick_scenes']", judged=judged, show=show)
        fail, details = self.judge()
        self.assertEqual((fail, details["allowed_module_differences"]), ([], {}))

    def test_modified_case_manifest_is_refused(self):
        """Both sides read the same quick manifest, but not the one committed at their HEAD: refused."""

        def edited(head, rel):
            return b"edited manifest" if rel == tt.QUICK_MANIFEST else _show(head, rel)

        self.assertFails(f"not as committed at its HEAD: ['{tt.QUICK_MANIFEST}']", show=edited)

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
        self.assertFails("not applied on a quick window after step 1", perturbed=cpu)
        self.assertFails("after step 1", perturbed=_perturbed(step=1))
        late = _perturbed(step=3)
        late["perturb"]["step"] = 2  # the recorded step does not match where the traces part
        self.assertFails("expected DIFFERENT first at step 2", perturbed=late)
        other = _perturbed()
        other["identity"]["checkout_head"] = HEAD
        self.assertFails("not a perturbed trace of the reference commit", perturbed=other)
        inputs = _perturbed()
        inputs["identity"]["input_sha256"][tt.QUICK_MANIFEST]["sha256"] = "r" * 64
        self.assertFails("negative control traced other inputs", perturbed=inputs)


class TestE4(unittest.TestCase):
    def judge(
        self,
        suite=None,
        nightly=None,
        approved=None,
        head=HEAD,
        ci_sha=CI_SHA,
        refusals=(),
        registry="default",
        show_sha=REGISTRY_INPUTS.get,
        asset_sha=REGISTRY_ASSETS.get,
        expected_skips=frozenset(),
    ):
        reference_stage = _record("stage", known=("stage::fp32::cable-cantilever", "stage::fp64::helix"))
        reference_suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        fail, diagnostic, details = tt.judge_e4(
            suite or _record("suite", "CLEAN_WITH_RETRIES", known=()),
            nightly or _record("nightly"),
            reference_suite,
            reference_stage,
            approved,
            head,
            ci_sha,
            refusals,
            REGISTRY if registry == "default" else registry,
            show_sha,
            asset_sha,
            expected_skips=expected_skips,
        )
        return tt._conclusion(fail, diagnostic), fail, details

    def assertFails(self, text, **kwargs):
        conclusion, fail, _ = self.judge(**kwargs)
        self.assertEqual(conclusion, "FAIL")
        self.assertTrue(any(text in f for f in fail), fail)

    def test_e4_registered_unit_ids_ran_in_the_daily_suite(self):
        """TT stage pre-review: a registered unit guard that the suite never ran (a CUDA test the CUDA job's -k filter
        misses, P9f-NAME-01) went unnoticed. Each registered id must run in its device's suite job and pass; a skip
        counts only when the expected-skip list at the judged commit allows it."""
        unit = {"cpu": ["TestA.test_x"], "cuda": ["TestB.test_z_cuda_0"]}
        registry = {"features": [dict(REGISTRY["features"][0], unit=unit)]}
        conclusion, fail, _ = self.judge(registry=registry)
        self.assertEqual(conclusion, "PASS", fail)
        cases = {
            "TestA.test_missing (cpu) did not run in the daily suite": {"cpu": ["TestA.test_missing"], "cuda": []},
            "TestA.test_x (cuda) did not run in the daily suite": {"cpu": [], "cuda": ["TestA.test_x"]},
            "TestA.test_asset (cpu) was SKIPPED in the daily suite": {"cpu": ["TestA.test_asset"], "cuda": []},
        }
        for message, ids in cases.items():
            with self.subTest(message):
                self.assertFails(message, registry={"features": [dict(REGISTRY["features"][0], unit=ids)]})
        allowed = {"features": [dict(REGISTRY["features"][0], unit={"cpu": ["TestA.test_asset"]})]}
        conclusion, fail, _ = self.judge(registry=allowed, expected_skips=frozenset({("cpu", "TestA.test_asset")}))
        self.assertEqual(conclusion, "PASS", fail)
        # A skip allowed on one device does not excuse the other (TT pre-review round 2).
        self.assertFails(
            "TestA.test_asset (cpu) was SKIPPED",
            registry=allowed,
            expected_skips=frozenset({("cuda", "TestA.test_asset")}),
        )

    def test_known_only_with_reference_known_set_passes(self):
        conclusion, fail, details = self.judge()
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["known_fail"]["nightly"], ["stage::fp32::cable-cantilever"])
        self.assertEqual(details["ci_sha"], CI_SHA)
        self.assertEqual(details["registry_jobs"], ["stage::fp32::tet-e3"])

    def test_e4_source_sha_mismatch_is_refused(self):
        self.assertFails("nightly source", nightly=_record("nightly", sha="f" * 40))
        self.assertFails("full 40-hex", head=HEAD[:8])

    def test_ci_commit_is_bound(self):
        self.assertFails("CI commit", ci_sha="d2" * 20)
        self.assertFails("--ci-sha must be", ci_sha="c1")

    def test_e4_reference_without_provenance_is_refused(self):
        self.assertFails("is not run 47052560153", refusals=["reference stage record x is not run 47052560153"])
        with tempfile.TemporaryDirectory() as folder:
            fake = Path(folder) / "result.json"
            fake.write_text(json.dumps(_record("nightly")))
            problems = tt.reference_problems({"stage": fake})
        self.assertEqual(len(problems), 1)
        self.assertIn("47052560153", problems[0])

    def test_e4_missing_plan_is_fail(self):
        self.assertFails("lists no planned item", nightly=_record("nightly", planned=[]))
        nightly = _record("nightly")
        nightly["planned"].append("stage::fp32::cable-contact-e1")
        self.assertFails("planned item(s) without a result", nightly=nightly)

    def test_e4_pruned_plan_is_fail(self):
        """A plan without reference jobs or tests (a --skip, or a narrowed suite) is refused; the user's approval
        file can remove retired items and must list the added ones."""
        self.assertFails(
            "nightly plan lacks 1", nightly=_record("nightly", planned=["stage::fp32::nightly", "stage::fp32::tet-e3"])
        )
        self.assertFails(
            "suite plan lacks 1",
            suite=_record("suite", known=(), planned=["cpu::TestA.test_x", "cpu::TestA.test_asset"]),
        )
        skipped = _record("nightly")
        skipped["options"]["skip"] = ["stage::fp32::materials"]
        self.assertFails("run skipped", nightly=skipped)
        pruned = _record("suite", known=(), planned=["cpu::TestA.test_x", "cpu::TestA.test_asset"])
        removal = {**APPROVAL, "planned_removed": ["cuda::TestB.test_z_cuda_0"]}
        conclusion, fail, details = self.judge(suite=pruned, approved=removal)
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["approved_changes"]["planned_removed"], ["cuda::TestB.test_z_cuda_0"])
        addition = {**APPROVAL, "planned_added": ["stage::fp32::cable-contact-e1"]}
        self.assertFails("nightly plan lacks 1", approved=addition)

    def test_e4_missing_gate_item_or_demoted_role_is_fail(self):
        """Every reference gate item (FP32 stage, suite) must be present as a gate, no weaker than in the reference."""
        self.assertFails("gate item(s) missing, weaker or not passing", nightly=_record("nightly", gates=[]))
        demoted = _record("nightly")
        gate = next(i for i in demoted["items"] if i["id"] == STAGE_GATES[0])
        gate.update(role="diagnostic", outcome="FAIL", classification="FAIL")
        self.assertFails("role diagnostic", nightly=demoted)

    def test_e4_reference_pass_now_skipped_is_fail(self):
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        item = next(i for i in suite["items"] if i["id"] == "cpu::TestA.test_x")
        item.update(outcome="SKIPPED", classification="SKIPPED")
        self.assertFails("cpu::TestA.test_x: PASS -> SKIPPED", suite=suite)

    def test_registry_jobs_are_required_with_their_files(self):
        """Each daily job of the registry committed at the judged commit is planned, ran and read its files at their
        committed sha256."""
        self.assertFails("feature_guards.json absent", registry=None)
        nightly = _record("nightly", planned=["stage::fp32::nightly", "stage::fp32::materials"])
        self.assertFails("plan lacks 1 reference, registry", nightly=nightly)
        nightly = _record("nightly")
        next(i for i in nightly["items"] if i["id"] == "stage::fp32::tet-e3")["inputs"] = {"fixtures/e3.json": "0" * 64}
        self.assertFails("fixtures/e3.json not read at its sha256", nightly=nightly)
        bare = {"features": [{"id": "x", "daily": {"job": "stage::fp32::tet-e3", "inputs": []}}]}
        self.assertFails("lists no gate or method file", registry=bare)

    def test_registry_jobs_ran_their_registered_command_and_assets(self):
        """A registered job passes only with the registered command (no other flags, steps or precision) and each
        registered asset at its digest in the asset manifest committed at the judged commit."""
        cases = {
            "not the registered command": {"command": [[*TET_E3_COMMAND[0], "--max-steps", "100"]]},
            "used assets []": {"assets": {}},
            "no assets object": {"assets": None},
            "not used at its asset/monolithic/files.sha256 digest": {"assets": {"inputs/tet": "b" * 64}},
        }
        for message, change in cases.items():
            with self.subTest(message):
                nightly = _record("nightly")
                next(i for i in nightly["items"] if i["id"] == "stage::fp32::tet-e3").update(change)
                self.assertFails(message, nightly=nightly)
        self.assertFails("asset inputs/tet has no file in asset/monolithic/files.sha256", asset_sha={}.get)
        bare = {"features": [{"id": "x", "daily": {"job": "stage::fp32::tet-e3", "inputs": ["fixtures/e3.json"]}}]}
        self.assertFails("registry job stage::fp32::tet-e3 lists no command", registry=bare)

    def test_asset_digest_covers_a_file_or_a_directory(self):
        rows = (("1", "inputs/a/x.npy"), ("2", "inputs/a/y.npy"), ("3", "inputs/ab/z.npy"), ("4", "inputs/t.json"))
        manifest = "".join(f"{c * 64}  data/{p}\n" for c, p in rows)
        directory = f"{'1' * 64}  data/inputs/a/x.npy\n{'2' * 64}  data/inputs/a/y.npy\n"
        self.assertEqual(tt.asset_digest(manifest, "inputs/a"), hashlib.sha256(directory.encode()).hexdigest())
        single = f"{'4' * 64}  data/inputs/t.json\n"
        self.assertEqual(tt.asset_digest(manifest, "inputs/t.json"), hashlib.sha256(single.encode()).hexdigest())
        self.assertIsNone(tt.asset_digest(manifest, "inputs/missing"))
        grown = manifest + f"{'5' * 64}  data/inputs/a/w.npy\n"
        self.assertNotEqual(tt.asset_digest(manifest, "inputs/a"), tt.asset_digest(grown, "inputs/a"))

    def test_inconclusive_or_not_run_is_fail(self):
        self.assertFails("nightly verdict INCONCLUSIVE", nightly=_record("nightly", verdict="INCONCLUSIVE"))
        nightly = _record("nightly")
        nightly["items"][0]["outcome"] = "NOT_RUN"
        self.assertFails("without a result", nightly=nightly)

    def test_known_fail_set_must_equal_the_reference(self):
        new = _record("nightly", known=("stage::fp32::cable-cantilever", "stage::fp32::tet-e3-extra"))
        self.assertFails("new ['stage::fp32::tet-e3-extra']", nightly=new)
        approved = {**APPROVAL, "items": ["stage::fp32::tet-e3-extra"]}
        conclusion, fail, details = self.judge(nightly=new, approved=approved)
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["approved_changes"]["items"], ["stage::fp32::tet-e3-extra"])
        self.assertFails("absent", nightly=_record("nightly", known=()))
        self.assertFails("suite KNOWN_FAIL set differs", suite=_record("suite", known=("cuda::test_y",)))

    def test_an_approved_removal_of_a_fixed_known_failure(self):
        """known_removed takes a fixed failure out of the expected KNOWN_FAIL set: it must then pass, and only a
        reference KNOWN_FAIL can be removed."""
        fixed = _record("nightly", known=())
        fixed["items"].append(
            {
                "id": "stage::fp32::cable-cantilever",
                "kind": "gate",
                "role": "gate",
                "outcome": "PASS",
                "classification": "PASS",
            }
        )  # the fixed item now passes
        approved = {**APPROVAL, "known_removed": ["stage::fp32::cable-cantilever"]}
        conclusion, fail, details = self.judge(nightly=fixed, approved=approved)
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["approved_changes"]["known_removed"], ["stage::fp32::cable-cantilever"])
        self.assertFails("new ['stage::fp32::cable-cantilever']", approved=approved)  # removed but still failing
        unknown = {**APPROVAL, "known_removed": ["stage::fp32::tet-e3"]}
        self.assertFails("not reference KNOWN_FAIL", approved=unknown)

    def test_a_removed_known_failure_cannot_be_skipped_kept_or_re_added(self):
        """A known_removed item must pass as a gate (an allowed skip or a diagnostic role is not a pass); with
        planned_removed it must be gone from the record; an id cannot be both added and removed."""
        removed = ["stage::fp32::cable-cantilever"]
        for change in (
            {"role": "gate", "outcome": "SKIPPED", "classification": "SKIPPED"},
            {"role": "diagnostic", "outcome": "FAIL", "classification": None},
        ):
            with self.subTest(change["role"]):
                nightly = _record("nightly", known=())
                nightly["items"].append({"id": removed[0], "kind": "gate", **change})
                approved = {
                    **APPROVAL,
                    "known_removed": removed,
                    "skips_allowed": removed,
                    "diagnostic_allowed": removed,
                }
                self.assertFails("known_removed (fixed) must pass as a gate", nightly=nightly, approved=approved)
        self.assertFails(
            "must pass as a gate, got absent",
            nightly=_record("nightly", known=()),
            approved={**APPROVAL, "known_removed": removed},
        )
        retired = {**APPROVAL, "known_removed": removed, "planned_removed": removed}
        conclusion, fail, _ = self.judge(nightly=_record("nightly", known=()), approved=retired)
        self.assertEqual(conclusion, "PASS", fail)
        kept = _record("nightly", known=())
        kept["items"].append(
            {"id": removed[0], "kind": "gate", "role": "gate", "outcome": "PASS", "classification": "PASS"}
        )
        self.assertFails("known_removed and planned_removed but still in the record", nightly=kept, approved=retired)
        both = {**APPROVAL, "items": removed, "known_removed": removed}
        self.assertFails("both as added and as removed KNOWN_FAIL", approved=both)

    def test_the_committed_registry_passes_a_reference_shaped_nightly(self):
        """The committed registry, a nightly shaped like the reference (with its diagnostic FP32 Sharpa grasp item under
        stage::fp32::nightly) and every registered daily job passing on its committed inputs: E4 PASS. (TT-4 review:
        registering stage::fp32::nightly as a daily job made that diagnostic item fail E4.)"""
        committed = json.loads((tt.ROOT / tt.FEATURE_REGISTRY).read_text())
        jobs = {f["daily"]["job"]: f["daily"] for f in committed["features"] if f.get("daily")}
        shas = {p: f"{i:064x}" for i, p in enumerate(sorted({p for d in jobs.values() for p in d["inputs"]}))}
        digests = {a: f"{i:064x}" for i, a in enumerate(sorted({a for d in jobs.values() for a in d["assets"]}))}
        planned = list(dict.fromkeys([p for p in REFERENCE_STAGE_PLAN if "fp32" in p] + sorted(jobs)))
        nightly = _record("nightly", planned=planned)
        for item in nightly["items"]:
            if item["id"] in jobs:
                daily = jobs[item["id"]]
                item.update(
                    inputs={p: shas[p] for p in daily["inputs"]},
                    command=daily["command"],
                    assets={a: digests[a] for a in daily["assets"]},
                )
        self.assertTrue(
            any(i["role"] == "diagnostic" and i["id"].startswith("stage::fp32::nightly::") for i in nightly["items"])
        )
        exempt = sorted(f["id"] for f in committed["features"] if f.get("daily") is None)
        approved = {**APPROVAL, "daily_exempt": exempt}
        unit_ids = sorted(
            {
                f"{device}::test_monolithic_x.{test_id}"
                for f in committed["features"]
                for device, ids in (f.get("unit") or {}).items()
                for test_id in ids
            }
        )
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=(), planned=REFERENCE_SUITE_PLAN + unit_ids)
        conclusion, fail, details = self.judge(
            suite=suite,
            nightly=nightly,
            approved=approved,
            registry=committed,
            show_sha=shas.get,
            asset_sha=digests.get,
        )
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["registry_jobs"], sorted(jobs))

    def test_a_diagnostic_item_under_a_registered_daily_job_fails(self):
        """A registered daily job's sub-items are gates: a diagnostic one fails E4 even with diagnostic_allowed, so
        a TT-5 runner must not emit diagnostic sub-items under a registered job."""
        nightly = _record("nightly")
        sub = "stage::fp32::tet-e3::penetration"
        nightly["items"].append({"id": sub, "kind": "gate", "role": "diagnostic", "outcome": "FAIL"})
        self.assertFails(f"{sub}: diagnostic without the reference or an approval", nightly=nightly)
        self.assertFails(f"{sub}: diagnostic", nightly=nightly, approved={**APPROVAL, "diagnostic_allowed": [sub]})

    def test_approval_without_provenance_is_refused(self):
        new = _record("nightly", known=("stage::fp32::cable-cantilever", "stage::fp32::tet-e3-extra"))
        self.assertFails("approved_by=user", nightly=new, approved={"items": ["stage::fp32::tet-e3-extra"]})

    def test_approval_outside_the_frozen_location_is_refused(self):
        """Only a regular <workspace>/dev/monolithic/TT/e4_approvals_frozen_v<N>.json is read."""
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "ws"
            folder = workspace / "dev" / "monolithic" / "TT"
            folder.mkdir(parents=True)
            good = folder / "e4_approvals_frozen_v1.json"
            good.write_text(json.dumps(APPROVAL))
            self.assertEqual(tt.approval_problems(good, workspace), [])
            elsewhere = Path(temporary) / "x" / "dev" / "monolithic" / "TT"
            elsewhere.mkdir(parents=True)
            (elsewhere / good.name).write_text(json.dumps(APPROVAL))
            (folder / "e4_approvals.json").write_text(json.dumps(APPROVAL))
            (folder / "e4_approvals_frozen_v2.json").symlink_to(good)
            for path in (elsewhere / good.name, folder / "e4_approvals.json", folder / "e4_approvals_frozen_v2.json"):
                with self.subTest(path):
                    self.assertTrue(tt.approval_problems(path, workspace))

    def test_registry_and_added_jobs_must_pass_as_gates(self):
        """A required job (registry daily job or approved addition) skipped, demoted or failing is refused."""
        for update in (
            {"outcome": "SKIPPED", "classification": "SKIPPED"},
            {"role": "diagnostic", "outcome": "FAIL", "classification": "FAIL"},
            {"outcome": "FAIL", "classification": "FAIL"},
        ):
            with self.subTest(update):
                nightly = _record("nightly")
                next(i for i in nightly["items"] if i["id"] == "stage::fp32::tet-e3").update(update)
                self.assertFails("required job", nightly=nightly)
        nightly = _record("nightly")
        nightly["planned"].append("stage::fp32::cable-contact-e1")
        nightly["items"].append(
            {"id": "stage::fp32::cable-contact-e1", "role": "gate", "outcome": "SKIPPED", "classification": "SKIPPED"}
        )
        self.assertFails(
            "required job", nightly=nightly, approved={**APPROVAL, "planned_added": ["stage::fp32::cable-contact-e1"]}
        )

    def test_item_classification_is_checked_whatever_the_verdict(self):
        """A failing gate item under an overall CLEAN or KNOWN_ONLY verdict, or a gate item NOT_RUN, is refused."""
        suite = _record("suite", "CLEAN", known=())
        suite["planned"].append("cuda::TestN.test_new_cuda_0")
        suite["items"].append(
            {"id": "cuda::TestN.test_new_cuda_0", "role": "gate", "outcome": "FAIL", "classification": "FAIL"}
        )
        self.assertFails("classification FAIL", suite=suite)
        nightly = _record("nightly")
        gate = next(i for i in nightly["items"] if i["id"] == STAGE_GATES[0])
        gate.update(outcome="NOT_RUN")
        self.assertFails("outcome NOT_RUN", nightly=nightly)

    def test_new_skips_need_approval(self):
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        suite["planned"].append("cpu::TestN.test_new")
        suite["items"].append(
            {"id": "cpu::TestN.test_new", "role": "gate", "outcome": "SKIPPED", "classification": "SKIPPED"}
        )
        self.assertFails("new gate item(s) SKIPPED without approval", suite=suite)
        conclusion, fail, details = self.judge(
            suite=suite, approved={**APPROVAL, "skips_allowed": ["cpu::TestN.test_new"]}
        )
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["approved_changes"]["skips_allowed"], ["cpu::TestN.test_new"])

    def test_duplicate_items_are_refused(self):
        nightly = _record("nightly")
        failing = {"id": STAGE_GATES[0], "kind": "gate", "role": "gate", "outcome": "FAIL", "classification": "FAIL"}
        nightly["items"].insert(0, failing)
        self.assertFails("duplicated item ids", nightly=nightly)

    def test_empty_registry_is_fail(self):
        self.assertFails("lists no daily job", registry={"features": []})

    def test_daily_must_be_fp32_stage(self):
        nightly = _record("nightly")
        nightly["options"]["precisions"] = ["fp64", "fp32"]
        self.assertFails("expected ['fp32']", nightly=nightly)

    def test_items_need_a_role_and_diagnostic_needs_a_reason(self):
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        suite["planned"].append("cpu::TestN.test_new")
        suite["items"].append({"id": "cpu::TestN.test_new", "outcome": "FAIL", "classification": "FAIL"})
        self.assertFails("role None", suite=suite)
        suite["items"][-1]["role"] = "diagnostic"
        self.assertFails("diagnostic without the reference or an approval", suite=suite)
        conclusion, fail, _ = self.judge(
            suite=suite, approved={**APPROVAL, "diagnostic_allowed": ["cpu::TestN.test_new"]}
        )
        self.assertEqual(conclusion, "PASS", fail)
        nightly = _record("nightly")
        nightly["items"].append(
            {
                "id": "stage::fp32::tet-e3::penetration",
                "role": "diagnostic",
                "outcome": "FAIL",
                "classification": "FAIL",
            }
        )
        approval = {**APPROVAL, "diagnostic_allowed": ["stage::fp32::tet-e3::penetration"]}
        self.assertFails("diagnostic without the reference or an approval", nightly=nightly, approved=approval)

    def test_outcome_and_classification_agree(self):
        nightly = _record("nightly")
        next(i for i in nightly["items"] if i["id"] == STAGE_GATES[0]).update(outcome="FAIL")
        self.assertFails("outcome FAIL with classification PASS", nightly=nightly)

    def test_every_registry_feature_needs_a_daily_job(self):
        registry = {"features": [*REGISTRY["features"], {"id": "capsule", "daily": None}]}
        self.assertFails("registry feature capsule has no daily job", registry=registry)
        conclusion, fail, _ = self.judge(registry=registry, approved={**APPROVAL, "daily_exempt": ["capsule"]})
        self.assertEqual(conclusion, "PASS", fail)

    def test_real_ci_item_shapes_pass(self):
        """As ci_results writes them: a retried item has outcome and classification PASS_AFTER_RETRY; a KNOWN_FAIL may
        have outcome TIMEOUT; a diagnostic item copies its outcome."""
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        suite["planned"].append("cuda::TestR.test_retried_cuda_0")
        suite["items"].append(
            {
                "id": "cuda::TestR.test_retried_cuda_0",
                "role": "gate",
                "outcome": "PASS_AFTER_RETRY",
                "classification": "PASS_AFTER_RETRY",
            }
        )
        nightly = _record("nightly")
        next(i for i in nightly["items"] if i["id"] == "stage::fp32::cable-cantilever")["outcome"] = "TIMEOUT"
        conclusion, fail, details = self.judge(suite=suite, nightly=nightly)
        self.assertEqual(conclusion, "PASS", fail)
        self.assertEqual(details["needs_user_disposition"], ["cuda::TestR.test_retried_cuda_0"])
        suite["items"][-1]["outcome"] = "PASS"
        self.assertFails("outcome PASS with classification PASS_AFTER_RETRY", suite=suite)

    def test_registry_repeats_are_refused(self):
        repeated = {"features": [*REGISTRY["features"], {"id": "tet-tet2", "daily": REGISTRY["features"][0]["daily"]}]}
        self.assertFails("repeats features or daily jobs", registry=repeated)
        twice = {"features": [*REGISTRY["features"], REGISTRY["features"][0]]}
        self.assertFails("repeats features or daily jobs", registry=twice)

    def test_retries_are_listed_for_user_disposition(self):
        suite = _record("suite", "CLEAN_WITH_RETRIES", known=())
        suite["items"].append(
            {
                "id": "cuda::test_spatial_workload_cuda_0",
                "role": "gate",
                "outcome": "PASS_AFTER_RETRY",
                "classification": "PASS_AFTER_RETRY",
            }
        )
        conclusion, _, details = self.judge(suite=suite)
        self.assertEqual(conclusion, "PASS")
        self.assertEqual(details["needs_user_disposition"], ["cuda::test_spatial_workload_cuda_0"])


def _git(repo, *command):
    import subprocess  # noqa: PLC0415

    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *command],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


class TestCommandLine(unittest.TestCase):
    """main() against a temporary checkout: the refusals and wiring that only the command line performs."""

    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.workspace = Path(self._temporary.name) / "ws"
        self.repo = self.workspace / "worktrees" / "Monolithic-tt"
        self.repo.mkdir(parents=True)
        _git(self.repo, "init", "-q", "-b", "main")
        files = {
            tt.QUICK_MANIFEST: (tt.ROOT / tt.QUICK_MANIFEST).read_bytes(),
            tt.PR_E2E_MANIFEST: json.dumps(PR_E2E).encode(),
            tt.FEATURE_REGISTRY: json.dumps(REGISTRY).encode(),
            "fixtures/e3.json": b"e3 gates",
            tt.ASSET_MANIFEST: b"assets\n",
            tt.TOOL_PATH: tt.TOOL.read_bytes(),
        }
        for path, data in files.items():
            (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / path).write_bytes(data)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "fixture")
        _git(self.repo, "branch", tt.TRUNK_BRANCH)
        self.head = _git(self.repo, "rev-parse", "HEAD")
        self._root, tt.ROOT = tt.ROOT, self.repo

    def tearDown(self):
        tt.ROOT = self._root
        self._temporary.cleanup()

    def run_main(self, argv):
        out = Path(self._temporary.name) / "verdict.json"
        tt.main([*argv, "--head", self.head, "--output", str(out)])
        return json.loads(out.read_text())

    def write(self, name, payload):
        path = Path(self._temporary.name) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
        return path

    def test_e2_selection_refusals_and_base(self):
        """The judge computes the merge base itself and refuses a selection from a dirty or other checkout; the
        test_tiers module does not exist yet (TT-2), which is a refusal too."""
        run = Path(self._temporary.name) / "run"
        files = {}
        for name, data in _files().items():  # run-directory files keep their layout; control records beside it
            path = (
                (run / Path(name).relative_to("/r"))
                if name.startswith("/r/")
                else Path(self._temporary.name) / "c" / Path(name).name
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            files[name] = data
        payload = _pr_result(files)
        payload["source"] = {"start": {"head": self.head, "status": []}, "end": {"head": self.head, "status": []}}
        payload["worktree"], payload["newton_file"] = str(self.repo), str(self.repo / "newton" / "__init__.py")
        payload["assets"]["manifest_sha256"] = _digest(b"assets\n")
        cache = self.workspace / "dev" / "monolithic" / "test" / "cache"
        payload["cache"] = {"cpu": str(cache / "tt-cpu"), "cuda": str(cache / "tt-cuda")}
        for part in ("cpu-unit", "cuda-unit"):
            payload["parts"][part]["junit"]["path"] = str(run / Path(payload["parts"][part]["junit"]["path"]).name)
        for name, job in payload["parts"]["quick"]["stage_jobs"].items():
            path = run / Path(job["status_file"]["path"]).relative_to("/r")
            path.write_bytes(_status_file(name, worktree=str(self.repo)))
            job["status_file"] = {"path": str(path), "sha256": _digest(path.read_bytes())}
        (run / "remote-tree" / "manifest.json").write_bytes(_remote_manifest(worktree=str(self.repo), head=self.head))
        result = self.write("run/result.json", payload)
        controls_payload = _controls(files)
        for control in controls_payload["cases"].values():
            control["record"] = str(Path(self._temporary.name) / "c" / Path(control["record"]).name)
            control["commit"] = self.head
            record = json.loads((Path(control["record"])).read_text())
            record["source_head"] = self.head
            record["end"] = {"source_head": self.head, "checkout_status": []}
            # The control ran the pr-e2e manifest committed in this repository.
            record["manifest_sha256"] = _digest((self.repo / tt.PR_E2E_MANIFEST).read_bytes())
            Path(control["record"]).write_text(json.dumps(record))
            control["sha256"] = _digest(Path(control["record"]).read_bytes())
        controls = self.write("controls.json", controls_payload)
        verdict = self.run_main(["e2", "--result", str(result), "--negative-controls", str(controls)])
        self.assertEqual(verdict["base"], self.head)
        # Everything else binds; only the selection, whose module TT-2 adds, cannot be recomputed.
        self.assertEqual(len(verdict["fail"]), 2, verdict["fail"])
        self.assertTrue(all("selection cannot be recomputed" in f for f in verdict["fail"]), verdict["fail"])
        # Every file read is in the verdict with its sha256: junit, control records, status files, remote manifest.
        read = [*run.rglob("*.json"), *run.rglob("*.xml"), *(Path(self._temporary.name) / "c").glob("*")]
        self.assertGreaterEqual(len(read), 11)
        for path in read:
            self.assertEqual(verdict["inputs"].get(str(path)), _digest(path.read_bytes()), path)
        self.assertEqual(verdict["read_at_head"][tt.ASSET_MANIFEST], _digest(b"assets\n"))
        self.assertTrue(verdict["tool_committed_at_head"])
        (self.repo / "dirty.txt").write_text("x")
        verdict = self.run_main(["e2", "--result", str(result), "--negative-controls", str(controls)])
        self.assertTrue(any("the judging checkout is at" in f for f in verdict["fail"]), verdict["fail"])
        (self.repo / "dirty.txt").unlink()
        _git(self.repo, "branch", "-D", tt.TRUNK_BRANCH)
        verdict = self.run_main(["e2", "--result", str(result), "--negative-controls", str(controls)])
        self.assertTrue(any("no merge base" in f for f in verdict["fail"]), verdict["fail"])

    def test_e4_reads_the_registry_and_refuses_other_approval_paths(self):
        assets = f"{'7' * 64}  data/inputs/tet/bin.obj\n"
        (self.repo / tt.ASSET_MANIFEST).write_text(assets)
        _git(self.repo, "commit", "-q", "-am", "publish the tet asset")
        self.head = _git(self.repo, "rev-parse", "HEAD")
        nightly = _record("nightly", sha=self.head)
        next(i for i in nightly["items"] if i["id"] == "stage::fp32::tet-e3").update(
            inputs={"fixtures/e3.json": _digest(b"e3 gates")},
            assets={"inputs/tet": tt.asset_digest(assets, "inputs/tet")},
        )
        paths = {
            "suite": self.write("suite.json", _record("suite", "CLEAN_WITH_RETRIES", known=(), sha=self.head)),
            "nightly": self.write("nightly.json", nightly),
        }
        approval = self.write("elsewhere/e4_approvals_frozen_v1.json", APPROVAL)
        argv = ["e4", "--suite", str(paths["suite"]), "--nightly", str(paths["nightly"]), "--ci-sha", CI_SHA]
        argv += ["--reference-suite", str(paths["suite"]), "--reference-stage", str(paths["nightly"])]
        verdict = self.run_main([*argv, "--approved", str(approval)])
        self.assertTrue(any("is not run 47052287356" in f for f in verdict["fail"]), verdict["fail"])
        self.assertTrue(any("e4_approvals_frozen_v<N>.json" in f for f in verdict["fail"]), verdict["fail"])
        self.assertEqual(verdict["registry_jobs"], ["stage::fp32::tet-e3"])
        self.assertFalse(any("registry job" in f for f in verdict["fail"]), verdict["fail"])
        self.assertEqual(verdict["read_at_head"][tt.FEATURE_REGISTRY], _digest(json.dumps(REGISTRY).encode()))
        self.assertEqual(verdict["diagnostic"], [])
        (self.repo / tt.TOOL_PATH).write_text("# another judge\n")
        _git(self.repo, "commit", "-q", "-am", "other tool")
        self.head = _git(self.repo, "rev-parse", "HEAD")
        (self.repo / "dirty.txt").write_text("x")
        verdict = self.run_main([*argv, "--approved", str(approval)])
        self.assertTrue(
            any("is not the" in d and "committed" in d for d in verdict["diagnostic"]), verdict["diagnostic"]
        )
        self.assertTrue(any("judging checkout" in d for d in verdict["diagnostic"]), verdict["diagnostic"])


class TestNewtonImportContainment(unittest.TestCase):
    def test_symlinked_newton_tree_is_refused(self):
        """An import path lies in the worktree's own newton/ only when no link on this host redirects it: neither
        the worktree path, nor newton/, nor a directory or file below it on the way to the imported file."""
        with tempfile.TemporaryDirectory() as scratch:
            tmp = Path(scratch)
            other = tmp / "other"
            (other / "newton" / "_src").mkdir(parents=True)
            worktree = tmp / "worktree"
            (worktree / "newton" / "_src" / "solvers").mkdir(parents=True)
            (worktree / "newton" / "__init__.py").write_text("")
            imported = worktree / "newton" / "_src" / "solvers" / "x.py"
            imported.write_text("")
            self.assertTrue(tt._inside(str(worktree / "newton" / "__init__.py"), str(worktree)))
            self.assertTrue(tt._inside(str(imported), str(worktree)))
            self.assertFalse(tt._inside(str(other / "newton" / "__init__.py"), str(worktree)))
            self.assertFalse(
                tt._inside(str(worktree / "newton" / ".." / ".." / "other" / "newton" / "x.py"), str(worktree))
            )
            link = tmp / "link-to-worktree"
            link.symlink_to(worktree, target_is_directory=True)
            self.assertFalse(tt._inside(str(link / "newton" / "__init__.py"), str(link)), "worktree path is a link")
            linked_src = worktree / "newton" / "_src"
            moved = tmp / "real_src"
            linked_src.rename(moved)
            linked_src.symlink_to(moved, target_is_directory=True)
            self.assertFalse(tt._inside(str(imported), str(worktree)), "newton/_src is a link")
            self.assertTrue(tt._inside(str(worktree / "newton" / "__init__.py"), str(worktree)))
            linked_src.unlink()
            moved.rename(linked_src)
            package = worktree / "newton"
            package.rename(tmp / "real_newton")
            package.symlink_to(tmp / "real_newton", target_is_directory=True)
            self.assertFalse(tt._inside(str(package / "__init__.py"), str(worktree)), "newton/ is a link")


class TestJudgingDiagnostics(unittest.TestCase):
    def test_other_tool_or_dirty_checkout_lowers_a_pass(self):
        clean = {"head": HEAD, "status": []}
        self.assertEqual(tt.judging_diagnostics(True, clean, HEAD), [])
        for committed, judging in (
            (False, clean),
            (True, {"head": HEAD, "status": [" M x.py"]}),
            (True, {"head": None}),
        ):
            with self.subTest(committed=committed, judging=judging):
                reasons = tt.judging_diagnostics(committed, judging, HEAD)
                self.assertTrue(reasons)
                self.assertEqual(tt._conclusion([], reasons), "DIAGNOSTIC")


class TestVerdictFile(unittest.TestCase):
    def test_verdict_records_tool_identity(self):
        """The written verdict names this tool, its sha256, the judged commit and the sha256 of every input."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = {}
            for label, report in (
                ("ref", _report(tt.REFERENCE_SHA)),
                ("judged", _report(HEAD)),
                ("perturbed", _perturbed()),
            ):
                paths[label] = folder / f"{label}.json"
                paths[label].write_text(json.dumps(report))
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
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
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
