# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b stage E2E verdicts (timing E1/E2, bitwise E3, breakdown E4) on constructed records: one refusal per binding."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from scripts.monolithic_reference import perf_acceptance as pa

A_HEAD = "c6777eb5" + "0" * 32
B_HEAD = "ab12cd34" + "0" * 32
GPU = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
QUICK = b'{"cases": []}\n'
PR_CASES = b'{"version": 1, "cases": []}\n'
QUICK_PATH = f"{pa.FIXTURES}/quick_cases_v1.json"
PR_PATH = f"{pa.FIXTURES}/pr_e2e_cases_frozen_v1.json"
TOOLS = {
    "perf_paired": pa.sha256(pa.TOOL.with_name("perf_paired.py")),
    "perf_sample": pa.sha256(pa.TOOL.with_name("perf_sample.py")),
}
CONFIG = "quick-franka-grasp/cuda:0/fp32"
MODULE = "scripts/monolithic_reference/benchmark_robot_windows.py"
HARNESS = {MODULE: "1" * 64}
SCOPES = [["problem", "assess", "assess"]]
NSYS = {"cuda_graph_trace": "graph", "trace": "cuda", "steps": 200}
CPU_LIMITS = {"total_max_cores": 4.0, "process_max_cores": 0.3, "steady": ["ToDesk"]}
QUIET = {"seconds": 10.0, "total_cores": 2.1, "processes": [{"pid": 7, "name": "ToDesk", "cores": 0.6, "command": ""}]}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def draft():
    two = ["franka-grasp", "sharpa-close-fp32"]
    return {
        "schema": "p10b-perf-protocol/1",
        "status": "DRAFT",
        "baseline_sha": A_HEAD,
        "device": "cuda:0",
        "gpu_name": GPU,
        "items": {
            "franka-grasp": {"kind": "quick", "case": "franka-grasp", "precision": "fp32"},
            "sharpa-close-fp32": {"kind": "quick", "case": "sharpa-close-fp32", "precision": "fp32"},
            "franka-grasp-fp64": {"kind": "quick", "case": "franka-grasp", "precision": "fp64"},
            "pr-cable-pile": {"kind": "pr_e2e", "case": "cable-pile", "precision": "fp32"},
        },
        "suites": {
            "noise-e1": {"items": two, "pairs": ["AA", "AA"]},
            "noise-e2": {"items": ["franka-grasp-fp64", "pr-cable-pile"], "pairs": ["AA", "AA"]},
            "e1": {
                "items": two,
                "pairs": ["AA", "AB", "BA", "AB", "BA"],
                "final": "A",
                "targets": {"franka-grasp": 0.70, "sharpa-close-fp32": 0.65},
            },
            "e1-extension": {"items": two, "pairs": ["AB", "BA"]},
            "e2": {
                "items": ["franka-grasp-fp64", "pr-cable-pile"],
                "pairs": ["AA", "AB", "BA", "AB"],
                "limits": {"fp32": "1+delta", "fp64": 1.05},
            },
            "negative-timing": {"items": [*two, "franka-grasp-fp64", "pr-cable-pile"], "pairs": ["AB", "BA", "AB"]},
        },
        "negative_control": {
            "delay_ms": 7.5,
            "max_fraction": {
                "franka-grasp": 0.30,
                "sharpa-close-fp32": 0.35,
                "franka-grasp-fp64": 0.15,
                "pr-cable-pile": 0.15,
            },
        },
        "e3": {"configurations": {CONFIG: 2}},
        "delta": None,
        "day_noise_factor": 2.0,
        "discard_limit": 3,
        "cpu_contention": CPU_LIMITS,
        "pcg_mode": "production",
        "nsys": NSYS,
        "breakdown_scopes": SCOPES,
    }


def sample(spec, side, head, seconds, pid, cache, *, delay=0.0):
    checkout = f"/ck{side}"
    counts = {"stopped_steps": 0, "hard_failures": 0} if spec["kind"] == "pr_e2e" else {"CONVERGED": 10}
    return {
        "schema": "p10b-perf-sample/1",
        "side": side,
        "pid": pid,
        "status": "OK",
        "delay_ms": delay,
        "instrumented": False,
        "identity": {
            "newton_file": f"{checkout}/newton/__init__.py",
            "checkout": checkout,
            "checkout_head": head,
            "checkout_status": "",
            "tool_sha256": TOOLS["perf_sample"],
            "quick_manifest_sha256": digest(QUICK),
            "pr_manifest_sha256": digest(PR_CASES),
            "asset_root": "/data",
            "asset_manifest_sha256": "2" * 64,
            "frozen_inputs_sha256": "3" * 64,
            "warp": "1.17.0",
            "env": {"CUDA_LAUNCH_BLOCKING": None, "WARP_CACHE_PATH": cache},
            "environment": {"PYTHONPATH": checkout, "WARP_CACHE_PATH": cache, "CUDA_MODULE_LOADING": "LAZY"},
            "warp_config": {"mode": "release", "verify_cuda": False},
        },
        "source_before": {"newton/x.py": head},
        "source_after": {"newton/x.py": head},
        "closure": {"harness": dict(HARNESS), "untracked": [], "foreign": {}},
        "boundaries": [
            {"builds": 0, "other_compute_apps": [], "name": GPU, "driver_version": "580"},
            {"builds": 0, "other_compute_apps": [], "name": GPU, "driver_version": "580", "foreign_cpu": QUIET},
            {"builds": 0, "other_compute_apps": [], "name": GPU, "driver_version": "580"},
            {"builds": 0, "other_compute_apps": [], "name": GPU, "driver_version": "580", "foreign_cpu": QUIET},
        ],
        "measurement": {
            "expected_steps": 10,
            "warmup_steps": 10,
            "steps": 10,
            "seconds": seconds,
            "counts": counts,
            "captures": 0,
            "builds": {"warmup": 0, "measured": 0},
            "gates": {"warmup": "PASS", "measured": "PASS", "status": "PASS"},
            "source_unchanged": True,
            "precision": spec["precision"],
            "graph": True,
            "pcg_mode": "production",
            "device": "cuda:0",
        },
    }


def default_time(item, index, side):
    if side == "B":
        return 0.6
    return 1.0 + 0.005 * (index % 2)


def noise_time(item, index, side):
    return 1.0 + 0.01 * (index % 2)


class Records:
    """A temporary checkout root with the committed fixtures (draft, frozen protocol, pins), declarations and runs."""

    def __init__(self, test, protocol=None, pins=None):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / pa.FIXTURES).mkdir(parents=True)
        self.files = {QUICK_PATH: QUICK, PR_PATH: PR_CASES}
        for p in (
            patch.object(pa, "ROOT", self.root),
            patch.object(pa, "committed", self.files.get),
            patch.object(pa, "checkout_state", lambda: ("judge", "")),
            patch.object(pa, "is_ancestor", lambda a, b: True),
        ):
            p.start()
            test.addCleanup(p.stop)
        self.pid = 1000
        self.declarations = self.root / "declarations.json"
        self.declarations.write_text(json.dumps({"order": [], "prs": {}}))
        self.write_fixture(pa.PINS, {"pins": pins or {}})
        self.write_fixture(pa.DRAFT, protocol or draft())
        self.draft = self.root / pa.DRAFT
        self.noise_runs = [
            self.run("noise-e1", self.draft, time=noise_time),
            self.run("noise-e2", self.draft, time=noise_time),
        ]
        pa.freeze(self.noise_runs)
        self.commit(pa.FROZEN)
        self.frozen = self.root / pa.FROZEN

    def write_fixture(self, relative, data):
        (self.root / relative).write_text(json.dumps(data))
        self.commit(relative)

    def commit(self, relative):
        self.files[relative] = (self.root / relative).read_bytes()

    def run(self, suite, protocol_path=None, *, time=default_time, mutate=None, negative=None, heads=None):
        protocol_path = protocol_path or self.frozen
        data = json.loads(protocol_path.read_text())
        spec = data["suites"][suite]
        heads = heads or {"A": A_HEAD, "B": B_HEAD}
        folder = self.root / f"run-{suite}-{self.pid}"
        caches = {"A": "/cacheA", "B": "/cacheB"}
        report = {
            "schema": "p10b-perf-run/1",
            "suite": suite,
            "protocol": str(protocol_path),
            "protocol_sha256": pa.sha256(protocol_path),
            "checkouts": {side: {"path": f"/ck{side}", "head": heads[side]} for side in ("A", "B")},
            "caches": caches,
            "tools": dict(TOOLS),
            "negative_control": negative,
            "declarations_sha256": pa.sha256(self.declarations),
            "discard_limit": 3,
            "started": self.pid + 1.0,
            "items": {},
        }
        for item in spec["items"]:
            order = pa.sequence(spec)
            samples = []
            for index, (pair, side) in enumerate(order):
                self.pid += 1
                delay = negative["delay_ms"] if negative and side == "B" else 0.0
                spec_item = data["items"][item]
                record = sample(
                    spec_item, side, heads[side], time(item, index, side), self.pid, caches[side], delay=delay
                )
                if mutate is not None:
                    mutate(item, index, side, record)
                file = folder / "samples" / item / f"{index:02d}-{side}-0.json"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(record))
                samples.append(
                    {
                        "index": index,
                        "pair": pair,
                        "side": side,
                        "file": str(file.relative_to(folder)),
                        "discarded": False,
                        "before": [],
                        "after": [],
                        "sha256": pa.sha256(file),
                    }
                )
            report["items"][item] = {"order": order, "samples": samples, "discards": 0, "status": "COMPLETE"}
        report["ended"] = self.pid + 0.5
        (folder / "run.json").write_text(json.dumps(report))
        return folder

    def negative(self, **kwargs):
        return self.run(
            "negative-timing",
            time=lambda i, k, s: 1.075 if s == "B" else 1.0,
            negative={"delay_ms": 7.5},
            heads={"A": A_HEAD, "B": A_HEAD},
            **kwargs,
        )

    def edit_run(self, folder, change):
        path = Path(folder) / "run.json"
        report = json.loads(path.read_text())
        change(report)
        path.write_text(json.dumps(report))

    def quick(self, *, verdict="CLEAN", head=B_HEAD, precisions=("fp64", "fp32")):
        path = self.root / f"quick-{verdict}-{head[:4]}-{len(precisions)}.json"
        path.write_text(
            json.dumps(
                {
                    "tier": "quick-local",
                    "state": "COMPLETE",
                    "verdict": verdict,
                    "identity": {"source_sha": head},
                    "options": {"precisions": list(precisions), "skip": []},
                }
            )
        )
        return path


def messages(result):
    return [m for msgs in result["findings"].values() for m in msgs]


class TimingCase(unittest.TestCase):
    protocol = None
    pins = None

    def setUp(self):
        self.r = Records(self, self.protocol, self.pins)
        self.neg = self.r.negative()

    def e1(self, folder=None, **kwargs):
        folder = folder or self.r.run("e1", **kwargs)
        return pa.timing_verdict("e1", folder, self.neg, self.r.declarations, B_HEAD)

    def assert_verdict(self, result, verdict, text):
        self.assertEqual(result["verdict"], verdict, result["findings"])
        self.assertTrue(any(text in m for m in messages(result)), messages(result))


class TestPerfTiming(TimingCase):
    def test_clean_run_passes(self):
        result = self.e1()
        self.assertEqual(result["verdict"], "PASS", result["findings"])
        self.assertAlmostEqual(result["items"]["franka-grasp"]["mean_ratio"], 0.6, places=2)

    def test_missed_target_is_fail(self):
        self.assert_verdict(self.e1(time=lambda i, k, s: 0.9 if s == "B" else 1.0), "FAIL", "mean ratio")

    def test_verdict_records_tool_identity_and_inputs(self):
        folder = self.r.run("e1")
        result = self.e1(folder)
        self.assertEqual(result["judge"]["tool_sha256"], pa.sha256(pa.TOOL))
        self.assertEqual(result["inputs"]["run_sha256"], pa.sha256(folder / "run.json"))
        self.assertEqual(result["inputs"]["protocol_sha256"], pa.sha256(self.r.frozen))
        self.assertEqual(result["inputs"]["pins_sha256"], pa.sha256(self.r.root / pa.PINS))
        self.assertEqual(result["inputs"]["negative_control"]["verdict"], "DETECTED")

    def test_dirty_judge_tree_is_refused(self):
        with patch.object(pa, "checkout_state", lambda: ("judge", " M scripts/x.py")):
            self.assert_verdict(self.e1(), "REFUSED", "dirty tree")

    def test_refuses_baseline_other_than_the_pinned_sha(self):
        folder = self.r.run("e1", heads={"A": "f" * 40, "B": B_HEAD})
        self.assert_verdict(self.e1(folder), "REFUSED", "side A measured")

    def test_refuses_b_other_than_the_judged_head(self):
        folder = self.r.run("e1")
        result = pa.timing_verdict("e1", folder, self.neg, self.r.declarations, "e" * 40)
        self.assert_verdict(result, "REFUSED", "side B measured")

    def test_refuses_dirty_tree(self):
        def dirty(item, index, side, s):
            if index == 3:
                s["identity"]["checkout_status"] = " M newton/x.py"

        self.assert_verdict(self.e1(mutate=dirty), "REFUSED", "dirty checkout")

    def test_refuses_unknown_status(self):
        def unknown(item, index, side, s):
            s["identity"]["checkout_status"] = None

        self.assert_verdict(self.e1(mutate=unknown), "REFUSED", "unknown checkout status")

    def test_refuses_missing_identity_fields(self):
        def missing(item, index, side, s):
            del s["identity"]["checkout_head"]

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "identity fields missing")

    def test_refuses_source_change_during_sample(self):
        def changed(item, index, side, s):
            if index == 2:
                s["source_after"] = {"newton/x.py": "edited"}

        self.assert_verdict(self.e1(mutate=changed), "REFUSED", "source changed during the sample")

    def test_refuses_missing_source_hashes(self):
        def missing(item, index, side, s):
            del s["source_before"], s["source_after"]

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "source hashes missing")

    def test_refuses_source_change_between_samples(self):
        def changed(item, index, side, s):
            if side == "B" and index == 4:
                s["source_before"] = s["source_after"] = {"newton/x.py": "edited"}

        self.assert_verdict(self.e1(mutate=changed), "REFUSED", "source changed between samples")

    def test_refuses_mixed_sha_within_side(self):
        def mixed(item, index, side, s):
            if side == "B" and index == 4:
                s["identity"]["checkout_head"] = "f" * 40

        self.assert_verdict(self.e1(mutate=mixed), "REFUSED", "mixes checkout SHAs")

    def test_refuses_receipt_sha_not_matching_checkout(self):
        def other(item, index, side, s):
            if side == "A":
                s["identity"]["checkout_head"] = "e" * 40

        self.assert_verdict(self.e1(mutate=other), "REFUSED", "is not the run's checkout SHA")

    def test_refuses_newton_import_outside_checkout(self):
        def outside(item, index, side, s):
            if index == 1:
                s["identity"]["newton_file"] = "/elsewhere/newton/__init__.py"

        self.assert_verdict(self.e1(mutate=outside), "REFUSED", "newton imported from")

    def test_refuses_tool_hash_change_across_samples(self):
        def tool(item, index, side, s):
            if index == 5:
                s["identity"]["tool_sha256"] = "9" * 64

        self.assert_verdict(self.e1(mutate=tool), "REFUSED", "perf_sample hash differs")

    def test_refuses_scene_module_difference_between_sides(self):
        def module(item, index, side, s):
            if side == "B":
                s["closure"]["harness"] = {MODULE: "8" * 64}

        self.assert_verdict(self.e1(mutate=module), "REFUSED", "differs between baseline and judged checkout")

    def test_refuses_module_imported_by_one_role_only(self):
        def extra(item, index, side, s):
            if side == "B":
                s["closure"]["harness"] = {**HARNESS, "scripts/monolithic_reference/sitecustomize.py": "5" * 64}

        self.assert_verdict(self.e1(mutate=extra), "REFUSED", "imported by role B only")

    def test_tool_modules_of_one_role_are_bound_elsewhere(self):
        def tool(item, index, side, s):
            if side == "B":
                s["closure"]["harness"] = {**HARNESS, "scripts/monolithic_reference/perf_sample.py": "6" * 64}

        self.assertEqual(self.e1(mutate=tool)["verdict"], "PASS")

    def test_refuses_untracked_import(self):
        def untracked(item, index, side, s):
            s["closure"]["untracked"] = ["sitecustomize.py"]

        self.assert_verdict(self.e1(mutate=untracked), "REFUSED", "not tracked by git")

    def test_refuses_foreign_import(self):
        def foreign(item, index, side, s):
            if side == "A":
                s["closure"]["foreign"] = {"scripts.monolithic_reference.quick_scenes": "/stage/quick_scenes.py"}

        self.assert_verdict(self.e1(mutate=foreign), "REFUSED", "imported from another checkout")

    def test_non_production_pcg_is_diagnostic(self):
        def pcg(item, index, side, s):
            s["measurement"]["pcg_mode"] = "diagnostic"

        self.assert_verdict(self.e1(mutate=pcg), "DIAGNOSTIC", "PCG mode")

    def test_environment_change_between_samples_is_diagnostic(self):
        def environment(item, index, side, s):
            if index == 4:
                s["identity"]["environment"]["CUDA_MODULE_LOADING"] = "EAGER"

        self.assert_verdict(self.e1(mutate=environment), "DIAGNOSTIC", "timing-relevant environment")

    def test_side_variables_may_differ(self):
        self.assertEqual(self.e1()["verdict"], "PASS")

    def test_refuses_missing_closure(self):
        def missing(item, index, side, s):
            del s["closure"]

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "no import closure")

    def test_refuses_uncommitted_frozen_protocol(self):
        data = json.loads(self.r.frozen.read_text())
        data["suites"]["e1"]["targets"]["franka-grasp"] = 0.95
        self.r.frozen.write_text(json.dumps(data))
        self.assert_verdict(self.e1(), "REFUSED", "not byte-identical")

    def test_refuses_frozen_protocol_that_is_not_the_draft(self):
        data = json.loads(self.r.frozen.read_text())
        data["suites"]["e1"]["targets"]["franka-grasp"] = 0.95
        self.r.write_fixture(pa.FROZEN, data)
        self.assert_verdict(self.e1(), "REFUSED", "differs from the committed draft")

    def test_refuses_frozen_delta_not_from_its_runs(self):
        data = json.loads(self.r.frozen.read_text())
        data["delta"]["franka-grasp"] = 0.2
        self.r.write_fixture(pa.FROZEN, data)
        self.assert_verdict(self.e1(), "REFUSED", "frozen delta is not what")

    def test_refuses_changed_noise_run(self):
        self.r.edit_run(self.r.noise_runs[0], lambda r: r.update(note="edited"))
        self.assert_verdict(self.e1(), "REFUSED", "changed since the freeze")

    def test_refuses_draft_as_frozen_protocol(self):
        self.r.write_fixture(pa.FROZEN, json.loads(self.r.draft.read_text()))
        self.assert_verdict(self.e1(), "REFUSED", "not FROZEN")

    def test_refuses_quick_manifest_hash_mismatch(self):
        def manifest(item, index, side, s):
            s["identity"]["quick_manifest_sha256"] = "7" * 64

        self.assert_verdict(self.e1(mutate=manifest), "REFUSED", "quick_cases_v1.json differs")

    def test_refuses_missing_sidecar(self):
        def missing(item, index, side, s):
            s["identity"]["frozen_inputs_sha256"] = None

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "identity fields missing")

    def test_refuses_sidecar_hash_mismatch(self):
        def other(item, index, side, s):
            if side == "B":
                s["identity"]["frozen_inputs_sha256"] = "4" * 64

        self.assert_verdict(self.e1(mutate=other), "REFUSED", "frozen inputs differ")

    def test_asset_files_of_the_baseline_are_kept(self):
        """A checkout may add an asset to those of the baseline, but not change or drop one."""
        base = {"data/a.npz": "a" * 64, "data/b.npz": "b" * 64}

        def verdict(files, *, committed=None):
            text = {A_HEAD: base, B_HEAD: files}
            text = {k: "".join(f"{digest}  {path}\n" for path, digest in v.items()).encode() for k, v in text.items()}

            def manifest(item, index, side, s):
                content = text[s["identity"]["checkout_head"]]
                s["identity"]["asset_manifest_sha256"] = hashlib.sha256(content).hexdigest()

            folder = self.r.run("e1", mutate=manifest)
            with patch.object(pa, "asset_manifest", (committed or text).get):
                return self.e1(folder)

        result = verdict(base | {"data/new.npz": "c" * 64})
        self.assertEqual(result["verdict"], "PASS", result["findings"])
        for files in (base | {"data/a.npz": "c" * 64}, {"data/b.npz": "b" * 64}):
            self.assert_verdict(verdict(files), "REFUSED", "changes or drops files of the baseline: ['data/a.npz']")
        for other in ({A_HEAD: b"other"}, {"none": b""}):
            result = verdict(base | {"data/new.npz": "c" * 64}, committed=other)
            self.assert_verdict(result, "REFUSED", "is not the one committed there")

    def test_asset_root_mismatch_refused(self):
        def other(item, index, side, s):
            if side == "B":
                s["identity"]["asset_root"] = "/other-data"

        self.assert_verdict(self.e1(mutate=other), "REFUSED", "asset root")

    def test_refuses_sample_file_changed_after_the_run(self):
        folder = self.r.run("e1")
        file = next((folder / "samples" / "franka-grasp").glob("03-*.json"))
        data = json.loads(file.read_text())
        data["measurement"]["seconds"] = 0.5
        file.write_text(json.dumps(data))
        self.assert_verdict(self.e1(folder), "REFUSED", "does not match the sha256 in run.json")

    def test_instrumented_run_is_diagnostic(self):
        def instrumented(item, index, side, s):
            s["instrumented"] = True

        self.assert_verdict(self.e1(mutate=instrumented), "DIAGNOSTIC", "instrumented sample")

    def test_unrecorded_instrumentation_is_refused(self):
        def missing(item, index, side, s):
            del s["instrumented"]

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "instrumentation not recorded")

    def test_graph_off_is_diagnostic(self):
        def graph(item, index, side, s):
            s["measurement"]["graph"] = False

        self.assert_verdict(self.e1(mutate=graph), "DIAGNOSTIC", "CUDA graphs not in use")

    def test_fp64_sample_in_fp32_suite_is_diagnostic(self):
        def fp64(item, index, side, s):
            if index == 2:
                s["measurement"]["precision"] = "fp64"

        self.assert_verdict(self.e1(mutate=fp64), "DIAGNOSTIC", "precision fp64 is not fp32")

    def test_gpu_mismatch_between_sides_is_diagnostic(self):
        def gpu(item, index, side, s):
            if side == "B":
                for b in s["boundaries"]:
                    b["name"] = "NVIDIA H100"

        self.assert_verdict(self.e1(mutate=gpu), "DIAGNOSTIC", "GPU, driver or Warp")

    def test_driver_mismatch_is_diagnostic(self):
        def driver(item, index, side, s):
            if side == "B":
                for b in s["boundaries"]:
                    b["driver_version"] = "570"

        self.assert_verdict(self.e1(mutate=driver), "DIAGNOSTIC", "GPU, driver or Warp")

    def test_launch_blocking_flag_is_diagnostic(self):
        def blocking(item, index, side, s):
            s["identity"]["env"]["CUDA_LAUNCH_BLOCKING"] = "1"

        self.assert_verdict(self.e1(mutate=blocking), "DIAGNOSTIC", "CUDA_LAUNCH_BLOCKING")

    def test_foreign_warp_cache_is_diagnostic(self):
        def cache(item, index, side, s):
            s["identity"]["env"]["WARP_CACHE_PATH"] = "/tmp/other"

        self.assert_verdict(self.e1(mutate=cache), "DIAGNOSTIC", "WARP_CACHE_PATH")

    def test_compile_in_measured_phase_is_diagnostic(self):
        def compile_(item, index, side, s):
            if index == 3:
                s["measurement"]["builds"]["measured"] = 2

        self.assert_verdict(self.e1(mutate=compile_), "DIAGNOSTIC", "module builds inside the timed window")

    def test_missing_step_is_fail(self):
        def short(item, index, side, s):
            if index == 2:
                s["measurement"]["steps"] = 9

        self.assert_verdict(self.e1(mutate=short), "FAIL", "timed and")

    def test_missing_step_fields_are_fail(self):
        def missing(item, index, side, s):
            del s["measurement"]["steps"], s["measurement"]["expected_steps"], s["measurement"]["warmup_steps"]

        self.assert_verdict(self.e1(mutate=missing), "FAIL", "timed and")

    def test_nonfinite_seconds_are_fail(self):
        def nan(item, index, side, s):
            if index == 2:
                s["measurement"]["seconds"] = float("nan")

        self.assert_verdict(self.e1(mutate=nan), "FAIL", "timed seconds")

    def test_missing_pair_is_fail(self):
        folder = self.r.run("e1")
        self.r.edit_run(folder, lambda r: r["items"]["franka-grasp"]["samples"].pop(4))
        self.assert_verdict(self.e1(folder), "FAIL", "is missing")

    def test_order_differs_from_protocol_is_refused(self):
        folder = self.r.run("e1")
        self.r.edit_run(folder, lambda r: r["items"]["franka-grasp"]["order"].reverse())
        self.assert_verdict(self.e1(folder), "REFUSED", "sample order differs")

    def test_reused_process_is_refused(self):
        def same_pid(item, index, side, s):
            if index in (1, 2):
                s["pid"] = 42

        self.assert_verdict(self.e1(mutate=same_pid), "REFUSED", "share a process id")

    def test_recaptures_counted_not_dropped(self):
        def captures(item, index, side, s):
            if side == "B":
                s["measurement"]["captures"] = 9
                s["measurement"]["seconds"] = 0.68

        result = self.e1(mutate=captures)
        # The captures' time stays in the sample and their count is reported, not removed.
        self.assertAlmostEqual(result["items"]["franka-grasp"]["mean_ratio"], 0.68, places=2)
        self.assertEqual(result["items"]["franka-grasp"]["captures"]["B"], 9 * 4)

    def test_missing_capture_count_is_fail(self):
        def missing(item, index, side, s):
            del s["measurement"]["captures"]

        self.assert_verdict(self.e1(mutate=missing), "FAIL", "capture count not recorded")

    def test_sample_without_idle_check_is_refused(self):
        def no_idle(item, index, side, s):
            if index == 1:
                s["boundaries"] = s["boundaries"][:2]

        self.assert_verdict(self.e1(mutate=no_idle), "REFUSED", "GPU-idle records")

    def test_runner_idle_check_missing_is_refused(self):
        folder = self.r.run("e1")
        self.r.edit_run(folder, lambda r: r["items"]["franka-grasp"]["samples"][2].pop("before"))
        self.assert_verdict(self.e1(folder), "REFUSED", "the runner's idle check")

    def test_contended_sample_kept_is_refused(self):
        def busy(item, index, side, s):
            if index == 1:
                s["boundaries"][2]["other_compute_apps"] = ["123, python"]

        self.assert_verdict(self.e1(mutate=busy), "REFUSED", "another compute process")

    def test_cpu_contended_sample_kept_is_refused(self):
        def busy(item, index, side, s):
            if index == 1:
                job = {"pid": 9, "name": "python", "cores": 1.0, "command": "python -m job"}
                s["boundaries"][3]["foreign_cpu"] = {**QUIET, "processes": [*QUIET["processes"], job]}

        self.assert_verdict(self.e1(mutate=busy), "REFUSED", "timed window was contended")

    def test_cpu_total_over_the_limit_is_refused(self):
        def busy(item, index, side, s):
            if index == 1:
                s["boundaries"][3]["foreign_cpu"] = {**QUIET, "total_cores": 6.0}

        self.assert_verdict(self.e1(mutate=busy), "REFUSED", "6.0 cores")

    def test_cpu_record_missing_is_refused(self):
        def unrecorded(item, index, side, s):
            if index == 1:
                del s["boundaries"][3]["foreign_cpu"]

        self.assert_verdict(self.e1(mutate=unrecorded), "REFUSED", "not recorded")

    def test_discard_limit_is_diagnostic_not_fail(self):
        folder = self.r.run("e1")

        def stopped_at_limit(report):
            # What the runner writes: four discarded attempts at position 3, then it stops the item.
            entry = report["items"]["franka-grasp"]
            kept, rest = entry["samples"][:3], entry["samples"][3]
            entry["samples"] = kept + [dict(rest, discarded=True) for _ in range(4)]
            entry.update(discards=4, status="DIAGNOSTIC")

        self.r.edit_run(folder, stopped_at_limit)
        result = self.e1(folder)
        self.assert_verdict(result, "DIAGNOSTIC", "discard limit")

    def test_discard_count_must_match_records(self):
        folder = self.r.run("e1")
        self.r.edit_run(folder, lambda r: r["items"]["franka-grasp"].update(discards=2))
        self.assert_verdict(self.e1(folder), "REFUSED", "discards, the records")

    def test_day_noise_above_bound_is_diagnostic(self):
        result = self.e1(time=lambda i, k, s: 0.6 if s == "B" else (1.0 if k == 0 else 1.1))
        self.assert_verdict(result, "DIAGNOSTIC", "day A/A")

    def test_requires_timing_negative_control(self):
        folder = self.r.run("e1")
        result = pa.timing_verdict("e1", folder, None, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "no timing negative control")

    def test_undetected_negative_control_is_refused(self):
        weak = self.r.run(
            "negative-timing", time=lambda i, k, s: 1.0, negative={"delay_ms": 7.5}, heads={"A": A_HEAD, "B": A_HEAD}
        )
        result = pa.timing_verdict("e1", self.r.run("e1"), weak, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "not DETECTED")

    def test_negative_control_delay_must_be_the_protocols(self):
        neg = self.r.run(
            "negative-timing",
            time=lambda i, k, s: 1.075 if s == "B" else 1.0,
            negative={"delay_ms": 5.0},
            heads={"A": A_HEAD, "B": A_HEAD},
        )
        self.assertEqual(pa.negative(neg)["verdict"], "REFUSED")

    def test_negative_control_off_graph_is_not_detected(self):
        def graph(item, index, side, s):
            s["measurement"]["graph"] = False

        neg = self.r.negative(mutate=graph)
        self.assertEqual(pa.negative(neg)["verdict"], "DIAGNOSTIC")
        self.assert_verdict(
            pa.timing_verdict("e1", self.r.run("e1"), neg, self.r.declarations, B_HEAD), "REFUSED", "not DETECTED"
        )

    def test_negative_control_tool_hash_must_match(self):
        folder = self.r.run("e1")
        self.r.edit_run(self.neg, lambda r: r["tools"].update(perf_sample="5" * 64))
        self.assert_verdict(self.e1(folder), "REFUSED", "other runner or sample tools")

    def test_negative_control_run_never_passes(self):
        neg = self.r.run("e1", negative={"delay_ms": 7.5})
        result = pa.timing_verdict("e1", neg, self.neg, self.r.declarations, B_HEAD)
        self.assertNotEqual(result["verdict"], "PASS")

    def test_refuses_declarations_changed_after_run(self):
        folder = self.r.run("e1")
        self.r.declarations.write_text(json.dumps({"order": ["PR-10"], "prs": {"PR-10": {}}}))
        self.assert_verdict(self.e1(folder), "REFUSED", "declarations changed after the run")

    def test_requires_declarations(self):
        result = pa.timing_verdict("e1", self.r.run("e1"), self.neg, None, B_HEAD)
        self.assert_verdict(result, "REFUSED", "no numerics declarations")

    def test_stopped_increase_without_declaration_is_fail(self):
        def stops(item, index, side, s):
            if side == "B":
                s["measurement"]["counts"] = {"CONVERGED": 8, "STOPPED_ACCEPTED": 2}

        self.assert_verdict(self.e1(mutate=stops), "FAIL", "more STOPPED")

    def declare_stopped(self, items, *, numerics=True):
        self.r.declarations.write_text(
            json.dumps({"order": ["PR-10"], "prs": {"PR-10": {"changes_numerics": numerics, "stopped_changes": items}}})
        )

    def test_declared_stopped_change_is_scoped_to_its_items(self):
        def stops(item, index, side, s):
            if side == "B":
                s["measurement"]["counts"] = {"CONVERGED": 8, "STOPPED_ACCEPTED": 2}

        self.declare_stopped(["franka-grasp", "sharpa-close-fp32"])
        self.assertEqual(self.e1(self.r.run("e1", mutate=stops))["verdict"], "PASS")
        self.declare_stopped(["franka-grasp"])
        self.assert_verdict(self.e1(self.r.run("e1", mutate=stops)), "FAIL", "sharpa-close-fp32: B publishes more")

    def test_stopped_declaration_needs_a_numerics_change(self):
        self.declare_stopped(["franka-grasp"], numerics=False)
        self.assert_verdict(self.e1(self.r.run("e1")), "REFUSED", "without changing numerics")

    def test_incomplete_counts_are_fail(self):
        def counts(item, index, side, s):
            s["measurement"]["counts"] = {"CONVERGED": 7}

        self.assert_verdict(self.e1(mutate=counts), "FAIL", "publication counts missing")

    def test_missing_gate_is_fail(self):
        def gate(item, index, side, s):
            if index == 2:
                del s["measurement"]["gates"]["warmup"]

        self.assert_verdict(self.e1(mutate=gate), "FAIL", "frozen gates None")

    def test_gate_fail_on_either_side_is_fail(self):
        def gate(item, index, side, s):
            if side == "A" and index == 0:
                s["measurement"]["gates"]["measured"] = "FAIL"

        self.assert_verdict(self.e1(mutate=gate), "FAIL", "frozen gates FAIL")

    def test_unconfirmed_benchmark_source_is_refused(self):
        def source(item, index, side, s):
            del s["measurement"]["source_unchanged"]

        self.assert_verdict(self.e1(mutate=source), "REFUSED", "did not confirm its source unchanged")

    def test_diagnostic_never_pass(self):
        def blocking(item, index, side, s):
            s["identity"]["env"]["CUDA_LAUNCH_BLOCKING"] = "1"

        self.assertNotEqual(self.e1(mutate=blocking)["verdict"], "PASS")

    def near_target(self):
        def time(item, index, side):
            return 0.695 if side == "B" and item == "franka-grasp" else default_time(item, index, side)

        return self.r.run("e1", time=time)

    def test_near_target_without_extension_is_not_pass(self):
        self.assert_verdict(self.e1(self.near_target()), "DIAGNOSTIC", "requires its extension run")

    def test_extension_only_near_target(self):
        extension = self.r.run("e1-extension")
        result = pa.timing_verdict(
            "e1", self.r.run("e1"), self.neg, self.r.declarations, B_HEAD, extension_dir=extension
        )
        self.assert_verdict(result, "REFUSED", "extension used")

    def test_extension_of_one_item_near_target(self):
        main = self.near_target()
        extension = self.r.run("e1-extension", time=lambda i, k, s: 0.68 if s == "B" else 1.0)
        self.r.edit_run(extension, lambda r: r["items"].pop("sharpa-close-fp32"))
        result = pa.timing_verdict("e1", main, self.neg, self.r.declarations, B_HEAD, extension_dir=extension)
        self.assertEqual(result["verdict"], "PASS", result["findings"])
        self.assertEqual(len(result["items"]["franka-grasp"]["pair_ratios"]), 6)

    def test_late_extension_is_refused(self):
        main = self.near_target()
        extension = self.r.run("e1-extension", time=lambda i, k, s: 0.68 if s == "B" else 1.0)
        self.r.edit_run(extension, lambda r: r.update(started=r["started"] + 7 * 3600))
        result = pa.timing_verdict("e1", main, self.neg, self.r.declarations, B_HEAD, extension_dir=extension)
        self.assert_verdict(result, "REFUSED", "must start within")


class TestPerfTimingPins(TimingCase):
    pins: ClassVar[dict] = {MODULE: {"A": "1" * 64, "B": "7" * 64}}

    def pinned(self, b_digest):
        def module(item, index, side, s):
            if s["identity"]["checkout_head"] == B_HEAD:
                s["closure"]["harness"] = {MODULE: b_digest}

        return self.e1(mutate=module)

    def test_pinned_harness_module_matching_its_pin_passes(self):
        result = self.pinned("7" * 64)
        self.assertEqual(result["verdict"], "PASS", result["findings"])

    def test_pinned_harness_module_must_match_its_pin(self):
        self.assert_verdict(self.pinned("8" * 64), "REFUSED", "pinned 7")


class TestPerfTimingTargets(TimingCase):
    protocol = draft()
    del protocol["suites"]["e1"]["targets"]["sharpa-close-fp32"]

    def test_missing_target_is_fail(self):
        self.assert_verdict(self.e1(), "FAIL", "no target")


class TestPerfProtocolWithoutCpuLimits(unittest.TestCase):
    def test_noise_without_cpu_limits_cannot_freeze(self):
        protocol = draft()
        del protocol["cpu_contention"]
        with self.assertRaisesRegex(ValueError, "no cpu_contention limits"):
            Records(self, protocol)


class TestPerfTimingControl(TimingCase):
    protocol = draft()
    protocol["negative_control"]["delay_ms"] = 400.0

    def test_oversized_negative_control_is_refused(self):
        neg = self.r.run(
            "negative-timing",
            time=lambda i, k, s: 5.0 if s == "B" else 1.0,
            negative={"delay_ms": 400.0},
            heads={"A": A_HEAD, "B": A_HEAD},
        )
        result = pa.negative(neg)
        self.assertEqual(result["verdict"], "REFUSED")
        self.assertTrue(any("blind control" in m for m in messages(result)))


class TestPerfTimingE2(TimingCase):
    def e2(self, quick=None, negative=None, **kwargs):
        folder = self.r.run("e2", **kwargs)
        quick = quick if quick is not None else self.r.quick()
        return pa.timing_verdict("e2", folder, negative or self.neg, self.r.declarations, B_HEAD, quick_path=quick)

    def test_e2_limits(self):
        self.assertEqual(self.e2(time=lambda i, k, s: 1.005 if s == "B" else 1.0)["verdict"], "PASS")
        self.assertEqual(self.e2(time=lambda i, k, s: 1.04 if s == "B" else 1.0)["verdict"], "FAIL")
        result = self.e2(time=lambda i, k, s: 1.04 if s == "B" and i == "franka-grasp-fp64" else 1.0)
        self.assertEqual(result["verdict"], "PASS", result["findings"])

    def test_pr_cases_bind_only_the_items_that_read_them(self):
        """A stage may add a pr case between its baseline and the judged commit; the other items stay comparable."""

        def other_cases(of_pr_items):
            def mutate(item, index, side, s):
                if (item == "pr-cable-pile") == of_pr_items:
                    s["identity"]["pr_manifest_sha256"] = "7" * 64

            return mutate

        self.assertEqual(self.e2(mutate=other_cases(False))["verdict"], "PASS")
        self.assert_verdict(self.e2(mutate=other_cases(True)), "REFUSED", "pr_e2e_cases_frozen_v1.json differs")

    def test_e2_requires_quick(self):
        result = pa.timing_verdict("e2", self.r.run("e2"), self.neg, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "no quick v1 result")

    def test_e2_quick_must_be_clean_of_b_and_both_precisions(self):
        self.assertEqual(self.e2(quick=self.r.quick(verdict="FINDINGS"))["verdict"], "FAIL")
        self.assertEqual(self.e2(quick=self.r.quick(head=A_HEAD))["verdict"], "REFUSED")
        self.assert_verdict(self.e2(quick=self.r.quick(precisions=("fp32",))), "REFUSED", "both precisions")

    def test_e2_day_noise(self):
        result = self.e2(time=lambda i, k, s: 1.0 if s == "B" else (1.0 if k == 0 else 1.1))
        self.assert_verdict(result, "DIAGNOSTIC", "day A/A")

    def test_e2_needs_a_control_of_its_timing_paths(self):
        neg = self.r.negative()
        self.r.edit_run(neg, lambda r: r["items"].pop("pr-cable-pile"))
        data = json.loads((neg / "run.json").read_text())
        self.assertNotIn("pr-cable-pile", data["items"])
        result = self.e2(negative=neg)
        self.assertEqual(result["verdict"], "REFUSED")

    def test_pr_e2e_stopped_counts_are_read(self):
        def stops(item, index, side, s):
            if side == "B" and item == "pr-cable-pile":
                s["measurement"]["counts"]["stopped_steps"] = 3

        self.assert_verdict(self.e2(mutate=stops), "FAIL", "more STOPPED")

    def test_pr_e2e_missing_stopped_count_is_fail(self):
        def missing(item, index, side, s):
            if item == "pr-cable-pile":
                s["measurement"]["counts"] = None

        self.assert_verdict(self.e2(mutate=missing), "FAIL", "publication counts missing")


class TestPerfNoise(unittest.TestCase):
    def test_noise_takes_the_largest_pair_of_all_runs(self):
        r = Records(self)
        first = r.run("noise-e1", r.draft, time=lambda i, k, s: 1.0 + 0.03 * (k % 2))
        second = r.run("noise-e1", r.draft, time=lambda i, k, s: 1.0 + 0.01 * (k % 2))
        for order in ([first, second], [second, first]):
            result = pa.noise(order)
            self.assertEqual(result["verdict"], "PASS", result["findings"])
            self.assertAlmostEqual(result["items"]["franka-grasp"]["delta"], 0.03)

    def test_freeze(self):
        r = Records(self)
        frozen = json.loads(r.frozen.read_text())
        self.assertEqual(frozen["status"], "FROZEN")
        self.assertAlmostEqual(frozen["delta"]["franka-grasp-fp64"], 0.01)

    def test_freeze_needs_every_item(self):
        r = Records(self)
        with self.assertRaisesRegex(ValueError, "no A/A noise"):
            pa.freeze([r.noise_runs[0]])

    def test_freeze_refuses_runs_of_another_draft(self):
        r = Records(self)
        data = draft()
        data["day_noise_factor"] = 3.0
        r.write_fixture(pa.DRAFT, data)
        with self.assertRaises(ValueError):
            pa.freeze(r.noise_runs)

    def test_noise_refuses_another_baseline(self):
        r = Records(self)
        run = r.run("noise-e1", r.draft, heads={"A": "f" * 40, "B": B_HEAD})
        self.assertEqual(pa.noise([run])["verdict"], "REFUSED")

    def test_noise_refuses_a_run_of_another_suite(self):
        r = Records(self)
        self.assertEqual(pa.noise([r.run("e1")])["verdict"], "REFUSED")

    def test_noise_suite_and_freeze_of_a_protocol_without_e1(self):
        """Protocols v3 (S-008) and v4 (P13) name their one A/A suite "noise": its runs give delta and freeze without an e1 suite."""
        data = draft()
        items = data["suites"]["e2"]["items"]
        data["suites"] = {
            "noise": {"items": items, "pairs": ["AA", "AA"]},
            "e2": data["suites"]["e2"],
            "negative-timing": data["suites"]["negative-timing"],
        }
        r = Records(self)
        r.write_fixture(pa.DRAFT, data)
        run = r.run("noise", r.draft, time=noise_time)
        result = pa.noise([run])
        self.assertEqual(result["verdict"], "PASS", result["findings"])
        self.assertEqual(sorted(result["items"]), sorted(items))
        frozen = pa.freeze([run])
        self.assertEqual(sorted(frozen["delta"]), sorted(items))


PARENT, CHILD = A_HEAD, "c" * 40


def trace(states, assemblies, *, head=PARENT, tool="t" * 64, status="", publication="CONVERGED", error=None):
    records = [
        {
            "state": s,
            "forces": "f",
            "error": error,
            "stats": {"matrix_assembly_count": repr(a), "publication": publication},
        }
        for s, a in zip(states, assemblies, strict=True)
    ]
    return {
        "identity": {
            "checkout_newton_status": status,
            "tool_sha256": tool,
            "checkout_head": head,
            "input_sha256": {"x": {"sha256": "i"}},
            "scene_modules": {"quick_scenes": {"sha256": "q"}},
            "assets": {"manifest_sha256": "m"},
        },
        "scenes": {CONFIG: {"status": "TRACED", "records": records}},
    }


class TestPerfTrace(unittest.TestCase):
    def setUp(self):
        self.r = Records(self)
        rule = {"field": "matrix_assembly_count", "when": {"publication": "CONVERGED"}, "delta": -1}
        self.declarations = self.write(
            "declarations.json", {"order": ["PR-01"], "prs": {"PR-01": {"head": CHILD, "stats": [rule]}}}
        )
        self.parent = self.write("parent.json", trace(["s1", "s2"], [3, 4]))
        perturbed = trace(["s1", "sX"], [3, 4])
        perturbed["perturb"] = {"key": CONFIG, "step": 2, "field": "velocity", "applied": True}
        self.perturbed = self.write("perturbed.json", perturbed)

    def write(self, name, data):
        path = self.r.root / name
        path.write_text(json.dumps(data))
        return path

    def judge(self, child, *, perturbed="default", expect_parent=PARENT, expect_child=CHILD):
        perturbed = self.perturbed if perturbed == "default" else perturbed
        child_path = self.write("child.json", child)
        return pa.e3(self.parent, child_path, expect_parent, expect_child, "PR-01", self.declarations, perturbed)

    def test_declared_delta_is_identical(self):
        result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))
        self.assertEqual(result["verdict"], "IDENTICAL", result["findings"])

    def test_undeclared_stats_difference_is_different(self):
        child = trace(["s1", "s2"], [2, 3], head=CHILD)
        child["scenes"][CONFIG]["records"][1]["stats"]["linear_iterations"] = "7"
        self.assertEqual(self.judge(child)["verdict"], "DIFFERENT")

    def with_contacts(self, report, pairs, **pool):
        for record in report["scenes"][CONFIG]["records"]:
            record.update(pairs=pairs, pool=json.dumps({"admitted": 4, "evaluation_generation": 9, **pool}))
        return report

    def test_contact_pairs_and_pool_counts_are_compared(self):
        """Published contact pairs must match; only declared evaluation counters of the pool may change, downwards."""
        self.parent = self.write("parent.json", self.with_contacts(trace(["s1", "s2"], [3, 4]), "p"))
        perturbed = self.with_contacts(trace(["s1", "sX"], [3, 4]), "p")
        perturbed["perturb"] = {"key": CONFIG, "step": 2, "field": "velocity", "applied": True}
        self.perturbed = self.write("perturbed.json", perturbed)

        def child(pairs="p", **pool):
            return self.judge(self.with_contacts(trace(["s1", "s2"], [2, 3], head=CHILD), pairs, **pool))

        self.assertEqual(child()["verdict"], "IDENTICAL")
        self.assertEqual(child(pairs="q")["verdict"], "DIFFERENT")
        self.assertEqual(child(admitted=5)["verdict"], "DIFFERENT")
        result = child(evaluation_generation=6)
        self.assertEqual(result["verdict"], "DIFFERENT")
        self.assertIn("pool.evaluation_generation", json.dumps(result["findings"]))
        data = json.loads(self.declarations.read_text())
        data["prs"]["PR-01"]["pool"] = ["evaluation_generation"]
        self.declarations.write_text(json.dumps(data))
        result = child(evaluation_generation=6)
        self.assertEqual(result["verdict"], "IDENTICAL")
        self.assertEqual(result["configurations"][CONFIG]["pool"], {"evaluation_generation": [9, 6]})
        self.assertEqual(child(evaluation_generation=10)["verdict"], "DIFFERENT")
        self.assertEqual(child(evaluation_generation=6, admitted=5)["verdict"], "DIFFERENT")
        for name in ("admitted", "candidate_generation"):
            data["prs"]["PR-01"]["pool"] = [name]
            self.declarations.write_text(json.dumps(data))
            result = child(**{name: 5})
            self.assertEqual(result["verdict"], "REFUSED")
            self.assertIn("contact pool counts other than", json.dumps(result["findings"]))

    def test_declared_delta_must_hold_exactly(self):
        result = self.judge(trace(["s1", "s2"], [1, 3], head=CHILD))
        self.assertEqual(result["verdict"], "DIFFERENT")
        self.assertIn("declared", json.dumps(result["findings"]))

    def test_declared_delta_must_happen(self):
        self.assertEqual(self.judge(trace(["s1", "s2"], [3, 4], head=CHILD))["verdict"], "DIFFERENT")

    def test_rule_without_exact_delta_is_refused(self):
        data = json.loads(self.declarations.read_text())
        data["prs"]["PR-01"]["stats"] = [{"field": "matrix_assembly_count", "any": True}]
        self.declarations.write_text(json.dumps(data))
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))["verdict"], "REFUSED")

    def test_unnamed_commits_are_refused(self):
        """A parent or child commit that is not named refuses the verdict instead of crashing the ancestry check."""

        def is_ancestor(ancestor, descendant):
            # As git does: a commit must be named.
            if ancestor is None or descendant is None:
                raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
            return True

        child = trace(["s1", "s2"], [2, 3], head=CHILD)
        with patch.object(pa, "is_ancestor", is_ancestor):
            for parent, head in ((None, CHILD), (PARENT, None)):
                with self.subTest(parent=parent, child=head):
                    result = self.judge(child, expect_parent=parent, expect_child=head)
                    self.assertEqual(result["verdict"], "REFUSED")
                    self.assertIn("must be named", json.dumps(result["findings"]))

    def graph_rule(self, **declared):
        data = json.loads(self.declarations.read_text())
        data["prs"]["PR-01"]["stats"].append({"field": "graph_captures", "replays_not_more": True, **declared})
        self.declarations.write_text(json.dumps(data))

    def with_graphs(self, report, graphs):
        for record in report["scenes"][CONFIG]["records"]:
            record["stats"]["graph_captures"] = repr(graphs)
        return report

    def test_fewer_graph_replays_with_equal_captures_is_identical(self):
        self.graph_rule()
        self.parent = self.write("parent.json", self.with_graphs(trace(["s1", "s2"], [3, 4]), {"owners": (2, 9)}))
        perturbed = self.with_graphs(trace(["s1", "sX"], [3, 4]), {"owners": (2, 9)})
        perturbed["perturb"] = {"key": CONFIG, "step": 2, "field": "velocity", "applied": True}
        self.perturbed = self.write("perturbed.json", perturbed)
        child = self.with_graphs(trace(["s1", "s2"], [2, 3], head=CHILD), {"owners": (2, 7)})
        self.assertEqual(self.judge(child)["verdict"], "IDENTICAL")
        child = self.with_graphs(trace(["s1", "s2"], [2, 3], head=CHILD), {"owners": (3, 7)})
        self.assertEqual(self.judge(child)["verdict"], "DIFFERENT")
        child = self.with_graphs(trace(["s1", "s2"], [2, 3], head=CHILD), {"owners": (2, 10)})
        self.assertEqual(self.judge(child)["verdict"], "DIFFERENT")

    def test_declared_segment_restructuring(self):
        # Three trial segments merged into one: the old one gone, the new one present, fewer replays in total.
        self.graph_rule(removed=["trial"], added=["metrics"])
        before = {"owners": (2, 9), "trial": (1, 5)}
        self.parent = self.write("parent.json", self.with_graphs(trace(["s1", "s2"], [3, 4]), before))
        perturbed = self.with_graphs(trace(["s1", "sX"], [3, 4]), before)
        perturbed["perturb"] = {"key": CONFIG, "step": 2, "field": "velocity", "applied": True}
        self.perturbed = self.write("perturbed.json", perturbed)

        def child(graphs):
            return self.with_graphs(trace(["s1", "s2"], [2, 3], head=CHILD), graphs)

        self.assertEqual(self.judge(child({"owners": (2, 9), "metrics": (1, 4)}))["verdict"], "IDENTICAL")
        # A remaining segment that lost some of its uses (fewer bindings captured, fewer replays) is fine.
        self.assertEqual(self.judge(child({"owners": (1, 8), "metrics": (1, 4)}))["verdict"], "IDENTICAL")
        # The removed segment still in use, more replays or captures in total, a remaining segment capturing
        # more, or an undeclared new segment.
        for graphs in (
            {"owners": (2, 9), "trial": (1, 1), "metrics": (1, 3)},
            {"owners": (2, 9), "metrics": (1, 6)},
            {"owners": (2, 9), "metrics": (2, 4)},
            {"owners": (3, 8), "metrics": (0, 4)},
            {"owners": (2, 9), "other": (1, 1)},
        ):
            self.assertEqual(self.judge(child(graphs))["verdict"], "DIFFERENT", graphs)

    def test_declared_wrapped_segments(self):
        # Work the parent launched outside graphs now runs as new segments: they are not compared (the parent's
        # counts never included that work), every other segment stays as it was.
        self.graph_rule(wrapped=["scaling", "factor"])
        before = {"owners": (2, 9)}
        self.parent = self.write("parent.json", self.with_graphs(trace(["s1", "s2"], [3, 4]), before))
        perturbed = self.with_graphs(trace(["s1", "sX"], [3, 4]), before)
        perturbed["perturb"] = {"key": CONFIG, "step": 2, "field": "velocity", "applied": True}
        self.perturbed = self.write("perturbed.json", perturbed)

        def child(graphs):
            return self.with_graphs(trace(["s1", "s2"], [2, 3], head=CHILD), graphs)

        for graphs in ({"owners": (2, 9), "scaling": (1, 4), "factor": (2, 6)}, {"owners": (2, 9), "scaling": (1, 4)}):
            result = self.judge(child(graphs))
            self.assertEqual(result["verdict"], "IDENTICAL", graphs)
            # The wrapped segments' counts at the last step are reported, as information.
            reported = result["configurations"][CONFIG]["wrapped"]
            self.assertEqual(reported, {k: list(v) for k, v in graphs.items() if k != "owners"})
        # Another segment capturing or replaying more, an undeclared new segment, or a declared one the parent had.
        for graphs in (
            {"owners": (3, 9), "scaling": (1, 4)},
            {"owners": (2, 10), "scaling": (1, 4)},
            {"owners": (2, 9), "scaling": (1, 4), "other": (1, 1)},
        ):
            self.assertEqual(self.judge(child(graphs))["verdict"], "DIFFERENT", graphs)
        # A declared segment the parent already had.
        had = {"owners": (2, 9), "scaling": (1, 4)}
        self.parent = self.write("parent.json", self.with_graphs(trace(["s1", "s2"], [3, 4]), had))
        perturbed = self.with_graphs(trace(["s1", "sX"], [3, 4]), had)
        perturbed["perturb"] = {"key": CONFIG, "step": 2, "field": "velocity", "applied": True}
        self.perturbed = self.write("perturbed.json", perturbed)
        self.assertEqual(self.judge(child(had))["verdict"], "DIFFERENT")

    def test_declared_fewer_captures(self):
        # A variant of a segment is first needed later: fewer captures of the named segments only, never more.
        parent = self.with_graphs(trace(["s1", "s2"], [3, 4]), {"owners": (4, 7), "rows": (2, 7)})
        rule = {"field": "graph_captures", "replays_not_more": True, "fewer_captures": ["owners"], "wrapped": ["reuse"]}
        for graphs, verdict in (
            ({"owners": (3, 4), "rows": (2, 4), "reuse": (1, 3)}, "IDENTICAL"),
            ({"owners": (4, 7), "rows": (2, 7)}, "IDENTICAL"),
            ({"owners": (5, 4), "rows": (2, 4)}, "DIFFERENT"),
            ({"owners": (3, 8), "rows": (2, 4)}, "DIFFERENT"),
            ({"owners": (3, 4), "rows": (1, 4)}, "DIFFERENT"),
            ({"rows": (2, 4)}, "DIFFERENT"),
        ):
            child = self.with_graphs(trace(["s1", "s2"], [3, 4], head=CHILD), graphs)
            verdicts, _ = pa.compare_traces(parent, child, [rule], {CONFIG: 2})
            self.assertEqual(verdicts[CONFIG]["verdict"], verdict, graphs)
            # The last counts of both sides show how much of the segment is left.
            counts = [[4, 7], list(graphs["owners"]) if "owners" in graphs else None]
            self.assertEqual(verdicts[CONFIG]["fewer_captures"], {"owners": counts})
        eager = self.with_graphs(trace(["s1", "s2"], [3, 4]), {})  # On the CPU: no graphs.
        self.assertEqual(pa.compare_traces(eager, eager, [rule], {CONFIG: 2})[0][CONFIG]["verdict"], "IDENTICAL")
        unknown = {**rule, "fewer_captures": ["other"]}
        self.assertEqual(pa.compare_traces(parent, parent, [unknown], {CONFIG: 2})[0][CONFIG]["verdict"], "DIFFERENT")
        self.graph_rule(fewer_captures=["owners"], removed=["trial"], added=["metrics"])
        result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))
        self.assertEqual(result["verdict"], "REFUSED")
        self.assertIn("fewer captures in a restructuring", json.dumps(result["findings"]))

    def test_wrapped_with_removed_segments_is_refused(self):
        # A renamed segment declared removed and wrapped would escape the totals of a restructuring.
        self.graph_rule(removed=["owners"], wrapped=["owners_x"])
        result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))
        self.assertEqual(result["verdict"], "REFUSED")
        self.assertIn("both removed and wrapped", json.dumps(result["findings"]))

    def test_rule_limited_to_scenes(self):
        # A segment gone from the named scenes only: any other scene must keep its graphs exactly.
        scene = CONFIG.split("/", maxsplit=1)[0]
        parent = self.with_graphs(trace(["s1", "s2"], [3, 4]), {"owners": (2, 9), "history": (1, 5)})
        child = self.with_graphs(trace(["s1", "s2"], [3, 4], head=CHILD), {"owners": (2, 9)})
        for scenes, verdict in (([scene], "IDENTICAL"), ([scene, "other"], "IDENTICAL"), (["other"], "DIFFERENT")):
            rule = {"field": "graph_captures", "replays_not_more": True, "removed": ["history"], "scenes": scenes}
            verdicts, problems = pa.compare_traces(parent, child, [rule], {CONFIG: 2})
            self.assertEqual((verdicts[CONFIG]["verdict"], problems), (verdict, []))
        declared = self.declarations.read_text()
        for scenes in (scene, ["elsewhere"]):
            self.declarations.write_text(declared)
            self.graph_rule(scenes=scenes)
            result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))
            self.assertEqual(result["verdict"], "REFUSED")
            self.assertIn("does not trace", json.dumps(result["findings"]))

    def test_segment_names_must_be_a_list(self):
        self.graph_rule(removed="trial", added=["metrics"])
        result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))
        self.assertEqual(result["verdict"], "REFUSED")
        self.assertIn("not a list of names", json.dumps(result["findings"]))
        self.setUp()
        self.graph_rule(wrapped="scaling")
        result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))
        self.assertEqual(result["verdict"], "REFUSED")
        self.assertIn("not a list of names", json.dumps(result["findings"]))

    def test_state_digest_difference_never_allowed(self):
        self.assertEqual(self.judge(trace(["s1", "sY"], [2, 3], head=CHILD))["verdict"], "DIFFERENT")

    def test_trace_missing_step_is_fail(self):
        self.assertEqual(self.judge(trace(["s1"], [2], head=CHILD))["verdict"], "FAIL")

    def test_truncated_traces_on_both_sides_are_not_identical(self):
        self.parent = self.write("parent.json", trace(["s1"], [3]))
        result = self.judge(trace(["s1"], [2], head=CHILD))
        self.assertIn(result["verdict"], ("FAIL", "REFUSED"))
        self.assertTrue(any("the protocol needs 2" in m for m in messages(result)), messages(result))

    def test_missing_required_configuration_is_fail(self):
        child = trace(["s1", "s2"], [2, 3], head=CHILD)
        child["scenes"] = {"quick-sharpa-close/cuda:0/fp32": child["scenes"][CONFIG]}
        self.assertEqual(self.judge(child)["verdict"], "FAIL")

    def test_error_records_are_not_identical(self):
        self.parent = self.write("parent.json", trace(["s1", "s2"], [3, 4], error="RuntimeError"))
        result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD, error="RuntimeError"))
        self.assertIn(result["verdict"], ("FAIL", "REFUSED"))
        self.assertTrue(any("a traced step raised" in m for m in messages(result)), messages(result))

    def test_requires_perturbed_trace(self):
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], head=CHILD), perturbed=None)["verdict"], "REFUSED")

    def flipped(self, name, data):
        data["perturb"] = {"key": CONFIG, "step": 2, "field": "velocity", "applied": True}
        self.perturbed = self.write(name, data)
        return self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))["verdict"]

    def test_blind_perturbed_trace_is_refused(self):
        self.assertEqual(self.flipped("blind.json", trace(["s1", "s2"], [3, 4])), "REFUSED")

    def test_short_perturbed_trace_is_refused(self):
        self.assertEqual(self.flipped("short.json", trace(["s1"], [3])), "REFUSED")

    def test_unrelated_perturbed_trace_is_refused(self):
        with patch.object(pa, "is_ancestor", lambda a, b: a != "u" * 40):
            self.assertEqual(self.flipped("other.json", trace(["s1", "sX"], [3, 4], head="u" * 40)), "REFUSED")

    def test_perturbed_trace_of_an_ancestor_serves_while_the_flip_is_seen(self):
        self.assertEqual(self.flipped("ancestor.json", trace(["s1", "sX"], [3, 4], head="a" * 40)), "IDENTICAL")
        # After a numerics change between the ancestor and the parent, the flip is not seen where it was made.
        self.assertEqual(self.flipped("stale.json", trace(["sZ", "sX"], [3, 4], head="a" * 40)), "REFUSED")

    def test_dirty_perturbed_trace_is_refused(self):
        self.assertEqual(self.flipped("dirty.json", trace(["s1", "sX"], [3, 4], status=" M x")), "REFUSED")

    def test_flip_seen_at_another_step_is_refused(self):
        self.assertEqual(self.flipped("early.json", trace(["sX", "sX"], [3, 4])), "REFUSED")

    def test_unapplied_flip_is_refused(self):
        unapplied = json.loads(self.perturbed.read_text())
        unapplied["perturb"]["applied"] = False
        self.perturbed = self.write("unapplied.json", unapplied)
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))["verdict"], "REFUSED")

    def test_dirty_trace_is_refused(self):
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], head=CHILD, status=" M x"))["verdict"], "REFUSED")
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], head=CHILD, status=None))["verdict"], "REFUSED")

    def test_unrecorded_tool_is_refused(self):
        self.parent = self.write("parent.json", trace(["s1", "s2"], [3, 4], tool=None))
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], head=CHILD, tool=None))["verdict"], "REFUSED")

    def test_heads_must_be_the_named_commits(self):
        self.assertEqual(
            self.judge(trace(["s1", "s2"], [2, 3], head=CHILD), expect_child="d" * 40)["verdict"], "REFUSED"
        )
        self.assertEqual(
            self.judge(trace(["s1", "s2"], [2, 3], head=PARENT), expect_child=PARENT)["verdict"], "REFUSED"
        )
        with patch.object(pa, "is_ancestor", lambda a, b: False):
            self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))["verdict"], "REFUSED")

    def test_scene_modules_and_assets_must_match(self):
        child = trace(["s1", "s2"], [2, 3], head=CHILD)
        child["identity"]["scene_modules"] = {"quick_scenes": {"sha256": "other"}}
        self.assertEqual(self.judge(child)["verdict"], "REFUSED")
        child = trace(["s1", "s2"], [2, 3], head=CHILD)
        child["identity"]["assets"] = {"manifest_sha256": None}
        self.assertEqual(self.judge(child)["verdict"], "REFUSED")

    def chain_record(self):
        return self.write("e3.json", self.judge(trace(["s1", "s2"], [2, 3], head=CHILD)))

    def test_chain(self):
        record = self.chain_record()
        self.assertEqual(pa.e3_chain(self.declarations, [record], CHILD)["verdict"], "PASS")
        self.assertEqual(pa.e3_chain(self.declarations, [record], "z" * 40)["verdict"], "FAIL")

    def test_chain_rejudges_the_record(self):
        record = json.loads(self.chain_record().read_text())
        child = trace(["s1", "s2"], [3, 4], head=CHILD)  # not the declared -1: re-judged DIFFERENT
        path = self.write("child.json", child)
        record["child"]["sha256"] = pa.sha256(path)
        self.assertEqual(pa.e3_chain(self.declarations, [self.write("forged.json", record)], CHILD)["verdict"], "FAIL")

    def test_chain_refuses_changed_declaration(self):
        record = self.chain_record()
        data = json.loads(self.declarations.read_text())
        data["prs"]["PR-01"]["stats"][0]["delta"] = -2
        self.declarations.write_text(json.dumps(data))
        self.assertEqual(pa.e3_chain(self.declarations, [record], CHILD)["verdict"], "REFUSED")

    def test_chain_refuses_replaced_trace(self):
        record = self.chain_record()
        self.parent.write_text(json.dumps(trace(["s1", "s2"], [3, 4]) | {"note": "replaced"}))
        self.assertEqual(pa.e3_chain(self.declarations, [record], CHILD)["verdict"], "REFUSED")

    def requalify(self, tiers):
        later = "q" * 40
        declarations = json.loads(self.declarations.read_text())
        declarations["order"] = ["PR-01", "PR-10"]
        evidence = []
        for tier, payload in tiers.items():
            path = self.write(
                f"{tier}.json", payload | {"source": {"start": {"head": later}}, "identity": {"source_sha": later}}
            )
            evidence.append({"tier": tier, "path": str(path), "sha256": pa.sha256(path)})
        declarations["prs"]["PR-10"] = {"head": later, "changes_numerics": True, "requalification": evidence}
        self.declarations.write_text(json.dumps(declarations))
        return pa.e3_chain(self.declarations, [self.chain_record()], later)["verdict"]

    def test_chain_requires_requalification_by_pr_and_local_stage(self):
        self.assertEqual(self.requalify({}), "FAIL")
        self.assertEqual(self.requalify({"pr": {"conclusion": "CLEAN"}}), "FAIL")
        self.assertEqual(
            self.requalify({"pr": {"conclusion": "KNOWN_ONLY"}, "local-stage": {"verdict": "CLEAN"}}), "FAIL"
        )
        self.assertEqual(
            self.requalify({"pr": {"conclusion": "CLEAN"}, "local-stage": {"verdict": "KNOWN_ONLY"}}), "PASS"
        )

    def test_chain_needs_ancestry(self):
        record = self.chain_record()
        with patch.object(pa, "is_ancestor", lambda a, b: False):
            self.assertNotEqual(pa.e3_chain(self.declarations, [record], CHILD)["verdict"], "PASS")

    def test_chain_starts_at_the_stage_start(self):
        """The chain starts at the protocol's stage_start_sha when it names one, not at the timing baseline."""
        for start, verdict in ((PARENT, "PASS"), ("s" * 40, "FAIL")):
            with self.subTest(start=start):
                self.r = Records(self, protocol=draft() | {"stage_start_sha": start})
                record = self.chain_record()
                self.assertEqual(pa.e3_chain(self.declarations, [record], CHILD)["verdict"], verdict)

    def test_chain_without_the_frozen_protocol_is_refused(self):
        """A missing frozen protocol (no stage start, no configurations) refuses the chain instead of crashing."""
        record = self.chain_record()
        (self.r.root / pa.FROZEN).unlink()
        self.r.files.pop(pa.FROZEN, None)

        def is_ancestor(ancestor, descendant):
            # As git does: a commit must be named.
            if ancestor is None or descendant is None:
                raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
            return True

        with patch.object(pa, "is_ancestor", is_ancestor):
            self.assertEqual(pa.e3_chain(self.declarations, [record], CHILD)["verdict"], "REFUSED")

    def test_chain_with_no_pr_is_fail(self):
        self.declarations.write_text(json.dumps({"order": [], "prs": {}}))
        self.assertEqual(pa.e3_chain(self.declarations, [], A_HEAD)["verdict"], "FAIL")


class TestPerfBreakdownVerdict(TimingCase):
    def setUp(self):
        super().setUp()
        self.e1_run = self.r.run("e1")

    def case(self, side, total):
        identity = {"checkout_head": A_HEAD if side == "A" else B_HEAD, "checkout_status": ""}
        protocol_sha = pa.sha256(self.r.frozen)
        common = {"identity": identity, "source_unchanged": True}
        return {
            "breakdown": {
                **common,
                "uninstrumented_ms_per_step": total,
                "phases": {"step": {}},
                "reads_per_step": {"total": 90},
                "assemblies_per_step": 3.5,
                "newton_per_step": 1.5,
                "pcg_per_step": 25.0,
                "trials_per_step": 1.5,
                "tool_sha256": "b" * 64,
                "scopes_sha256": pa.digest_of(SCOPES),
                "protocol_sha256": protocol_sha,
                "missing_scopes": [],
                "gates": "PASS",
                "precision": "fp32",
            },
            "nsys": {
                **common,
                "gpu_busy_fraction": 0.5,
                "d2h_per_step": 92,
                "graph_launches_per_step": 60,
                "kernel_launches_per_step": 100,
                "tool_sha256": "d" * 64,
                "protocol_sha256": protocol_sha,
                "settings": NSYS,
            },
            "hard_steps": {**common, "causes": {"line_search": 0.6}, "tool_sha256": "e" * 64},
        }

    def side(self, name, data, cases=("franka-grasp", "sharpa-close-fp32")):
        self.calls = getattr(self, "calls", 0) + 1
        name = f"{name}{self.calls}"
        for case in cases:
            folder = self.r.root / name / case
            folder.mkdir(parents=True)
            for key, value in data.items():
                if value is not None:
                    written = copy.deepcopy(value)
                    if key == "hard_steps" and "case" not in written:
                        # The audit summary names the quick case and precision it classified.
                        item = draft()["items"][case]
                        written.update(case=item["case"], precision=item["precision"])
                    (folder / f"{key}.json").write_text(json.dumps(written))
        return self.r.root / name

    def judge(self, a, b, *, e1_run=None, expect_b=B_HEAD, cases=("franka-grasp", "sharpa-close-fp32")):
        return pa.e4(self.side("a", a, cases), self.side("b", b, cases), e1_run or self.e1_run, expect_b)

    def test_complete_sides_pass(self):
        result = self.judge(self.case("A", 100.25), self.case("B", 60.0))
        self.assertEqual(result["verdict"], "PASS", result["findings"])

    def test_missing_case_is_fail(self):
        result = self.judge(self.case("A", 100.25), self.case("B", 60.0), cases=("franka-grasp",))
        self.assertEqual(result["verdict"], "FAIL")

    def test_missing_or_empty_field_is_fail(self):
        broken = self.case("B", 60.0)
        del broken["nsys"]["d2h_per_step"]
        self.assertEqual(self.judge(self.case("A", 100.25), broken)["verdict"], "FAIL")

    def test_empty_hard_step_causes_are_fail(self):
        a, b = self.case("A", 100.25), self.case("B", 60.0)
        a["hard_steps"]["causes"] = b["hard_steps"]["causes"] = {}
        self.assertEqual(self.judge(a, b)["verdict"], "FAIL")

    def test_hard_steps_of_another_case_or_precision_are_refused(self):
        b = self.case("B", 60.0)
        b["hard_steps"].update(case="sharpa-close-fp32", precision="fp32")
        result = self.judge(self.case("A", 100.25), b)
        self.assertEqual(result["verdict"], "REFUSED")
        self.assertTrue(any("not of the item's franka-grasp" in m for m in messages(result)), messages(result))
        b = self.case("B", 60.0)
        b["hard_steps"].update(case="franka-grasp", precision="fp64")
        self.assertEqual(self.judge(self.case("A", 100.25), b, cases=("franka-grasp",))["verdict"], "REFUSED")

    def test_different_tools_are_refused(self):
        b = self.case("B", 60.0)
        b["hard_steps"]["tool_sha256"] = "f" * 64
        self.assertEqual(self.judge(self.case("A", 100.25), b)["verdict"], "REFUSED")

    def test_scopes_and_settings_must_be_the_protocols(self):
        a, b = self.case("A", 100.25), self.case("B", 60.0)
        a["breakdown"]["scopes_sha256"] = b["breakdown"]["scopes_sha256"] = "e" * 64
        self.assertEqual(self.judge(a, b)["verdict"], "REFUSED")
        a, b = self.case("A", 100.25), self.case("B", 60.0)
        a["nsys"]["settings"] = b["nsys"]["settings"] = dict(NSYS, cuda_graph_trace="node")
        self.assertEqual(self.judge(a, b)["verdict"], "REFUSED")

    def test_breakdown_must_be_of_the_e1_checkouts(self):
        b = self.case("B", 60.0)
        b["nsys"]["identity"] = {"checkout_head": A_HEAD, "checkout_status": ""}
        self.assertEqual(self.judge(self.case("A", 100.25), b)["verdict"], "REFUSED")

    def test_e1_run_must_be_e1_of_the_judged_head(self):
        self.assertEqual(
            self.judge(self.case("A", 100.25), self.case("B", 60.0), expect_b="d" * 40)["verdict"], "REFUSED"
        )
        other = self.r.run("e2")
        self.assertEqual(self.judge(self.case("A", 100.25), self.case("B", 60.0), e1_run=other)["verdict"], "REFUSED")

    def test_breakdown_total_must_agree_with_e1(self):
        self.assertEqual(self.judge(self.case("A", 100.25), self.case("B", 70.0))["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
