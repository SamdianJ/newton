# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b stage E2E verdicts (timing E1/E2, bitwise E3, breakdown E4) on constructed records: one refusal per binding."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.monolithic_reference import perf_acceptance as pa

A_HEAD = "c6777eb5" + "0" * 32
B_HEAD = "ab12cd34" + "0" * 32
GPU = "NVIDIA GeForce RTX 5070 Ti Laptop GPU"
QUICK = b'{"cases": []}\n'
PR_CASES = b'{"version": 1, "cases": []}\n'
QUICK_PATH = "scripts/monolithic_reference/fixtures/quick_cases_v1.json"
PR_PATH = "scripts/monolithic_reference/fixtures/pr_e2e_cases_frozen_v1.json"
TOOLS = {
    "perf_paired": pa.sha256(pa.TOOL.with_name("perf_paired.py")),
    "perf_sample": pa.sha256(pa.TOOL.with_name("perf_sample.py")),
}
CONFIG = "quick-franka-grasp/cuda:0/fp32"
HARNESS = {"scripts/monolithic_reference/benchmark_robot_windows.py": "1" * 64}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def protocol(*, frozen=True):
    two = ["franka-grasp", "sharpa-close-fp32"]
    return {
        "schema": "p10b-perf-protocol/1",
        "status": "FROZEN" if frozen else "DRAFT",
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
            "negative-timing": {"items": two, "pairs": ["AB", "BA", "AB"]},
        },
        "negative_control": {"delay_ms": 7.5, "max_fraction": {"franka-grasp": 0.30, "sharpa-close-fp32": 0.35}},
        "e3": {"configurations": [CONFIG], "steps": 2},
        "harness_pins": {},
        "delta": {"franka-grasp": 0.02, "sharpa-close-fp32": 0.02, "franka-grasp-fp64": 0.02, "pr-cable-pile": 0.02}
        if frozen
        else None,
        "day_noise_factor": 2.0,
        "discard_limit": 3,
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
        },
        "source_before": {"newton/x.py": head},
        "source_after": {"newton/x.py": head},
        "closure": {"harness": dict(HARNESS)},
        "boundaries": [{"builds": 0, "other_compute_apps": [], "name": GPU, "driver_version": "580"} for _ in range(4)],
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
            "device": "cuda:0",
        },
    }


def default_time(item, index, side):
    if side == "B":
        return 0.6
    return 1.0 + 0.005 * (index % 2)


class Records:
    """A temporary checkout root holding committed files, protocols, declarations and constructed runs."""

    def __init__(self, test):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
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

    def protocol(self, data, name="protocol.json", *, commit=True):
        path = self.root / name
        path.write_text(json.dumps(data))
        if commit:
            self.files[name] = path.read_bytes()
        return path

    def run(self, suite, protocol_path, *, time=default_time, mutate=None, negative=None, heads=None, name=None):
        data = json.loads(protocol_path.read_text())
        spec = data["suites"][suite]
        heads = heads or {"A": A_HEAD, "B": B_HEAD}
        folder = self.root / (name or f"run-{suite}-{self.pid}")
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

    def negative(self, protocol_path, **kwargs):
        return self.run(
            "negative-timing",
            protocol_path,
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

    def quick(self, *, verdict="CLEAN", head=B_HEAD):
        path = self.root / f"quick-{verdict}-{head[:4]}.json"
        path.write_text(json.dumps({"tier": "quick-local", "verdict": verdict, "identity": {"source_sha": head}}))
        return path


def messages(result):
    return [m for msgs in result["findings"].values() for m in msgs]


class TimingCase(unittest.TestCase):
    def setUp(self):
        self.r = Records(self)
        self.p = self.r.protocol(protocol())
        self.neg = self.r.negative(self.p)

    def e1(self, folder=None, **kwargs):
        folder = folder or self.r.run("e1", self.p, **kwargs)
        return pa.timing_verdict("e1", folder, self.p, self.neg, self.r.declarations, B_HEAD)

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
        folder = self.r.run("e1", self.p)
        result = self.e1(folder)
        self.assertEqual(result["judge"]["tool_sha256"], pa.sha256(pa.TOOL))
        self.assertEqual(result["inputs"]["run_sha256"], pa.sha256(folder / "run.json"))
        self.assertEqual(result["inputs"]["protocol_sha256"], pa.sha256(self.p))
        self.assertEqual(result["inputs"]["negative_control"]["verdict"], "DETECTED")

    def test_dirty_judge_tree_is_refused(self):
        with patch.object(pa, "checkout_state", lambda: ("judge", " M scripts/x.py")):
            self.assert_verdict(self.e1(), "REFUSED", "dirty tree")

    def test_refuses_baseline_other_than_the_pinned_sha(self):
        folder = self.r.run("e1", self.p, heads={"A": "f" * 40, "B": B_HEAD})
        self.assert_verdict(self.e1(folder), "REFUSED", "side A measured")

    def test_refuses_b_other_than_the_judged_head(self):
        folder = self.r.run("e1", self.p)
        result = pa.timing_verdict("e1", folder, self.p, self.neg, self.r.declarations, "e" * 40)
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
                s["closure"]["harness"] = {
                    **HARNESS,
                    "scripts/monolithic_reference/benchmark_robot_windows.py": "8" * 64,
                }

        self.assert_verdict(self.e1(mutate=module), "REFUSED", "differs between baseline and judged checkout")

    def pinned(self, b_digest):
        path = "scripts/monolithic_reference/benchmark_robot_windows.py"
        data = protocol()
        data["harness_pins"] = {path: {"A": "1" * 64, "B": "7" * 64}}
        p = self.r.protocol(data, name="pinned.json")

        def module(item, index, side, s):
            if side == "B":
                s["closure"]["harness"] = {path: b_digest}

        neg = self.r.negative(p)
        folder = self.r.run("e1", p, mutate=module)
        return pa.timing_verdict("e1", folder, p, neg, self.r.declarations, B_HEAD)

    def test_pinned_harness_module_must_match_its_pin(self):
        self.assert_verdict(self.pinned("8" * 64), "REFUSED", "pinned 7")

    def test_pinned_harness_module_matching_its_pin_passes(self):
        result = self.pinned("7" * 64)
        self.assertEqual(result["verdict"], "PASS", result["findings"])

    def test_refuses_missing_closure(self):
        def missing(item, index, side, s):
            del s["closure"]

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "no import closure")

    def test_refuses_protocol_copy_that_differs(self):
        copy_path = self.r.protocol(protocol(), name="copy.json", commit=False)
        folder = self.r.run("e1", copy_path)
        result = pa.timing_verdict("e1", folder, copy_path, self.neg, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "not byte-identical")

    def test_refuses_draft_protocol(self):
        draft = self.r.protocol(protocol(frozen=False), name="draft.json")
        folder = self.r.run("e1", draft)
        result = pa.timing_verdict("e1", folder, draft, self.neg, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "not a frozen protocol")

    def test_refuses_quick_manifest_hash_mismatch(self):
        def manifest(item, index, side, s):
            s["identity"]["quick_manifest_sha256"] = "7" * 64

        self.assert_verdict(self.e1(mutate=manifest), "REFUSED", "quick_cases_v1.json differs")

    def test_refuses_pr_case_file_mismatch(self):
        def manifest(item, index, side, s):
            s["identity"]["pr_manifest_sha256"] = "7" * 64

        self.assert_verdict(self.e1(mutate=manifest), "REFUSED", "pr_e2e_cases_frozen_v1.json differs")

    def test_refuses_missing_sidecar(self):
        def missing(item, index, side, s):
            s["identity"]["frozen_inputs_sha256"] = None

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "identity fields missing")

    def test_refuses_sidecar_hash_mismatch(self):
        def other(item, index, side, s):
            if side == "B":
                s["identity"]["frozen_inputs_sha256"] = "4" * 64

        self.assert_verdict(self.e1(mutate=other), "REFUSED", "frozen inputs differ")

    def test_asset_root_mismatch_refused(self):
        def other(item, index, side, s):
            if side == "B":
                s["identity"]["asset_root"] = "/other-data"

        self.assert_verdict(self.e1(mutate=other), "REFUSED", "asset root")

    def test_refuses_sample_file_changed_after_the_run(self):
        folder = self.r.run("e1", self.p)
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
        folder = self.r.run("e1", self.p)
        self.r.edit_run(folder, lambda r: r["items"]["franka-grasp"]["samples"].pop(4))
        self.assert_verdict(self.e1(folder), "FAIL", "is missing")

    def test_order_differs_from_protocol_is_refused(self):
        folder = self.r.run("e1", self.p)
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
        folder = self.r.run("e1", self.p)
        self.r.edit_run(folder, lambda r: r["items"]["franka-grasp"]["samples"][2].pop("before"))
        self.assert_verdict(self.e1(folder), "REFUSED", "the runner's idle check")

    def test_contended_sample_kept_is_refused(self):
        def busy(item, index, side, s):
            if index == 1:
                s["boundaries"][2]["other_compute_apps"] = ["123, python"]

        self.assert_verdict(self.e1(mutate=busy), "REFUSED", "another compute process")

    def test_discard_limit_is_diagnostic(self):
        folder = self.r.run("e1", self.p)

        def limit(report):
            entry = report["items"]["franka-grasp"]
            extra = [dict(entry["samples"][0], discarded=True) for _ in range(4)]
            entry["samples"] = extra + entry["samples"]
            entry.update(discards=4, status="DIAGNOSTIC")

        self.r.edit_run(folder, limit)
        self.assert_verdict(self.e1(folder), "DIAGNOSTIC", "discard limit")

    def test_discard_count_must_match_records(self):
        folder = self.r.run("e1", self.p)
        self.r.edit_run(folder, lambda r: r["items"]["franka-grasp"].update(discards=2))
        self.assert_verdict(self.e1(folder), "REFUSED", "discards, the records")

    def test_day_noise_above_bound_is_diagnostic(self):
        result = self.e1(time=lambda i, k, s: 0.6 if s == "B" else (1.0 if k == 0 else 1.1))
        self.assert_verdict(result, "DIAGNOSTIC", "day A/A")

    def test_requires_timing_negative_control(self):
        folder = self.r.run("e1", self.p)
        result = pa.timing_verdict("e1", folder, self.p, None, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "no timing negative control")

    def test_undetected_negative_control_is_refused(self):
        weak = self.r.run(
            "negative-timing",
            self.p,
            time=lambda i, k, s: 1.0,
            negative={"delay_ms": 7.5},
            heads={"A": A_HEAD, "B": A_HEAD},
        )
        folder = self.r.run("e1", self.p)
        result = pa.timing_verdict("e1", folder, self.p, weak, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "not DETECTED")

    def test_oversized_negative_control_is_refused(self):
        data = protocol()
        data["negative_control"]["delay_ms"] = 400.0
        p = self.r.protocol(data, name="big-delay.json")
        neg = self.r.run(
            "negative-timing",
            p,
            time=lambda i, k, s: 5.0 if s == "B" else 1.0,
            negative={"delay_ms": 400.0},
            heads={"A": A_HEAD, "B": A_HEAD},
        )
        result = pa.negative(neg, p)
        self.assertEqual(result["verdict"], "REFUSED")
        self.assertTrue(any("blind control" in m for m in messages(result)))

    def test_negative_control_delay_must_be_the_protocols(self):
        neg = self.r.run(
            "negative-timing",
            self.p,
            time=lambda i, k, s: 1.075 if s == "B" else 1.0,
            negative={"delay_ms": 5.0},
            heads={"A": A_HEAD, "B": A_HEAD},
        )
        self.assertEqual(pa.negative(neg, self.p)["verdict"], "REFUSED")

    def test_negative_control_tool_hash_must_match(self):
        folder = self.r.run("e1", self.p)
        self.r.edit_run(self.neg, lambda r: r["tools"].update(perf_sample="5" * 64))
        self.assert_verdict(self.e1(folder), "REFUSED", "other runner or sample tools")

    def test_negative_control_run_never_passes(self):
        neg = self.r.run("e1", self.p, negative={"delay_ms": 7.5})
        result = pa.timing_verdict("e1", neg, self.p, self.neg, self.r.declarations, B_HEAD)
        self.assertNotEqual(result["verdict"], "PASS")

    def test_refuses_declarations_changed_after_run(self):
        folder = self.r.run("e1", self.p)
        self.r.declarations.write_text(json.dumps({"order": ["PR-10"], "prs": {"PR-10": {"stopped_changes": True}}}))
        self.assert_verdict(self.e1(folder), "REFUSED", "declarations changed after the run")

    def test_requires_declarations(self):
        folder = self.r.run("e1", self.p)
        result = pa.timing_verdict("e1", folder, self.p, self.neg, None, B_HEAD)
        self.assert_verdict(result, "REFUSED", "no numerics declarations")

    def test_stopped_increase_without_declaration_is_fail(self):
        def stops(item, index, side, s):
            if side == "B":
                s["measurement"]["counts"] = {"CONVERGED": 8, "STOPPED_ACCEPTED": 2}

        self.assert_verdict(self.e1(mutate=stops), "FAIL", "more STOPPED")

    def test_declared_stopped_change_is_judged_by_gates(self):
        def stops(item, index, side, s):
            if side == "B":
                s["measurement"]["counts"] = {"CONVERGED": 8, "STOPPED_ACCEPTED": 2}

        self.r.declarations.write_text(json.dumps({"order": ["PR-10"], "prs": {"PR-10": {"stopped_changes": True}}}))
        folder = self.r.run("e1", self.p, mutate=stops)
        self.assertEqual(self.e1(folder)["verdict"], "PASS")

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

    def test_missing_target_is_fail(self):
        data = protocol()
        del data["suites"]["e1"]["targets"]["sharpa-close-fp32"]
        p = self.r.protocol(data, name="no-target.json")
        neg = self.r.negative(p)
        folder = self.r.run("e1", p)
        self.assert_verdict(pa.timing_verdict("e1", folder, p, neg, self.r.declarations, B_HEAD), "FAIL", "no target")

    def test_diagnostic_never_pass(self):
        def blocking(item, index, side, s):
            s["identity"]["env"]["CUDA_LAUNCH_BLOCKING"] = "1"

        self.assertNotEqual(self.e1(mutate=blocking)["verdict"], "PASS")

    def test_extension_only_near_target(self):
        main = self.r.run("e1", self.p)
        extension = self.r.run("e1-extension", self.p)
        result = pa.timing_verdict("e1", main, self.p, self.neg, self.r.declarations, B_HEAD, extension_dir=extension)
        self.assert_verdict(result, "REFUSED", "extension used")

    def test_extension_of_one_item_near_target(self):
        def time(item, index, side):
            return 0.695 if side == "B" and item == "franka-grasp" else default_time(item, index, side)

        main = self.r.run("e1", self.p, time=time)
        extension = self.r.run("e1-extension", self.p, time=lambda i, k, s: 0.68 if s == "B" else 1.0)
        self.r.edit_run(extension, lambda r: r["items"].pop("sharpa-close-fp32"))
        result = pa.timing_verdict("e1", main, self.p, self.neg, self.r.declarations, B_HEAD, extension_dir=extension)
        self.assertEqual(result["verdict"], "PASS", result["findings"])
        self.assertEqual(len(result["items"]["franka-grasp"]["pair_ratios"]), 6)


class TestPerfTimingE2(TimingCase):
    def e2(self, quick=None, **kwargs):
        folder = self.r.run("e2", self.p, **kwargs)
        quick = quick if quick is not None else self.r.quick()
        return pa.timing_verdict("e2", folder, self.p, self.neg, self.r.declarations, B_HEAD, quick_path=quick)

    def test_e2_limits(self):
        self.assertEqual(self.e2(time=lambda i, k, s: 1.01 if s == "B" else 1.0)["verdict"], "PASS")
        self.assertEqual(self.e2(time=lambda i, k, s: 1.04 if s == "B" else 1.0)["verdict"], "FAIL")
        result = self.e2(time=lambda i, k, s: 1.04 if s == "B" and i == "franka-grasp-fp64" else 1.0)
        self.assertEqual(result["verdict"], "PASS", result["findings"])

    def test_e2_requires_quick(self):
        folder = self.r.run("e2", self.p)
        result = pa.timing_verdict("e2", folder, self.p, self.neg, self.r.declarations, B_HEAD)
        self.assert_verdict(result, "REFUSED", "no quick v1 result")

    def test_e2_quick_must_be_clean_and_of_b(self):
        self.assertEqual(self.e2(quick=self.r.quick(verdict="FINDINGS"))["verdict"], "FAIL")
        self.assertEqual(self.e2(quick=self.r.quick(head=A_HEAD))["verdict"], "REFUSED")

    def test_e2_day_noise(self):
        result = self.e2(time=lambda i, k, s: 1.0 if s == "B" else (1.0 if k == 0 else 1.1))
        self.assert_verdict(result, "DIAGNOSTIC", "day A/A")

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
        draft = r.protocol(protocol(frozen=False), name="draft.json")
        first = r.run("noise-e1", draft, time=lambda i, k, s: 1.0 + 0.03 * (k % 2))
        second = r.run("noise-e1", draft, time=lambda i, k, s: 1.0 + 0.01 * (k % 2))
        for order in ([first, second], [second, first]):
            result = pa.noise(order)
            self.assertEqual(result["verdict"], "PASS", result["findings"])
            self.assertAlmostEqual(result["items"]["franka-grasp"]["delta"], 0.03)

    def test_freeze(self):
        r = Records(self)
        draft = r.protocol(protocol(frozen=False), name="draft.json")
        runs = [
            r.run("noise-e1", draft, time=lambda i, k, s: 1.0 + 0.01 * (k % 2)),
            r.run("noise-e2", draft, time=lambda i, k, s: 1.0 + 0.03 * (k % 2)),
        ]
        frozen = pa.freeze(draft, runs, r.root / "frozen.json")
        self.assertEqual(frozen["status"], "FROZEN")
        self.assertAlmostEqual(frozen["delta"]["franka-grasp-fp64"], 0.03)

    def test_freeze_needs_every_item(self):
        r = Records(self)
        draft = r.protocol(protocol(frozen=False), name="draft.json")
        with self.assertRaisesRegex(ValueError, "no A/A noise"):
            pa.freeze(draft, [r.run("noise-e1", draft)], r.root / "frozen.json")

    def test_freeze_refuses_runs_of_another_draft(self):
        r = Records(self)
        draft = r.protocol(protocol(frozen=False), name="draft.json")
        runs = [r.run("noise-e1", draft), r.run("noise-e2", draft)]
        other = protocol(frozen=False)
        other["day_noise_factor"] = 3.0
        other_path = r.protocol(other, name="other-draft.json")
        with self.assertRaises(ValueError):
            pa.freeze(other_path, runs, r.root / "frozen.json")

    def test_noise_refuses_another_baseline(self):
        r = Records(self)
        draft = r.protocol(protocol(frozen=False), name="draft.json")
        run = r.run("noise-e1", draft, heads={"A": "f" * 40, "B": B_HEAD})
        self.assertEqual(pa.noise([run])["verdict"], "REFUSED")


PARENT, CHILD = "p" * 40, "c" * 40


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
        self.p = self.r.protocol(protocol(frozen=False))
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
        return pa.e3(
            self.p, self.parent, child_path, expect_parent, expect_child, "PR-01", self.declarations, perturbed
        )

    def test_declared_delta_is_identical(self):
        result = self.judge(trace(["s1", "s2"], [2, 3], head=CHILD))
        self.assertEqual(result["verdict"], "IDENTICAL", result["findings"])

    def test_undeclared_stats_difference_is_different(self):
        child = trace(["s1", "s2"], [2, 3], head=CHILD)
        child["scenes"][CONFIG]["records"][1]["stats"]["linear_iterations"] = "7"
        self.assertEqual(self.judge(child)["verdict"], "DIFFERENT")

    def test_declared_delta_must_hold_exactly(self):
        result = self.judge(trace(["s1", "s2"], [1, 3], head=CHILD))
        self.assertEqual(result["verdict"], "DIFFERENT")
        self.assertIn("declared", json.dumps(result["findings"]))

    def test_declared_delta_must_happen(self):
        self.assertEqual(self.judge(trace(["s1", "s2"], [3, 4], head=CHILD))["verdict"], "DIFFERENT")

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
        self.assertEqual(self.flipped("other.json", trace(["s1", "sX"], [3, 4], head="u" * 40)), "REFUSED")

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

    def chain_protocol(self):
        data = protocol(frozen=False)
        data["baseline_sha"] = PARENT
        return self.r.protocol(data, name="chain.json")

    def chain_record(self):
        return self.write("e3.json", self.judge(trace(["s1", "s2"], [2, 3], head=CHILD)))

    def test_chain(self):
        record, p = self.chain_record(), self.chain_protocol()
        self.assertEqual(pa.e3_chain(p, self.declarations, [record], CHILD)["verdict"], "PASS")
        self.assertEqual(pa.e3_chain(p, self.declarations, [record], "z" * 40)["verdict"], "FAIL")
        # The default protocol's baseline is A_HEAD: a chain starting at another parent is broken.
        self.assertEqual(pa.e3_chain(self.p, self.declarations, [record], CHILD)["verdict"], "FAIL")

    def test_chain_refuses_changed_declaration(self):
        record, p = self.chain_record(), self.chain_protocol()
        data = json.loads(self.declarations.read_text())
        data["prs"]["PR-01"]["stats"][0]["delta"] = -2
        self.declarations.write_text(json.dumps(data))
        self.assertEqual(pa.e3_chain(p, self.declarations, [record], CHILD)["verdict"], "REFUSED")

    def test_chain_refuses_replaced_trace(self):
        record, p = self.chain_record(), self.chain_protocol()
        self.parent.write_text(json.dumps(trace(["s1", "s2"], [3, 4]) | {"note": "replaced"}))
        self.assertEqual(pa.e3_chain(p, self.declarations, [record], CHILD)["verdict"], "REFUSED")

    def test_chain_requires_requalification(self):
        record, p = self.chain_record(), self.chain_protocol()
        later = "q" * 40
        declarations = json.loads(self.declarations.read_text())
        declarations["order"].append("PR-10")
        declarations["prs"]["PR-10"] = {"head": later, "changes_numerics": True, "requalification": []}
        self.declarations.write_text(json.dumps(declarations))
        self.assertEqual(pa.e3_chain(p, self.declarations, [record], later)["verdict"], "FAIL")
        result_file = self.write("pr-result.json", {"conclusion": "FINDINGS", "source": {"start": {"head": later}}})
        declarations["prs"]["PR-10"]["requalification"] = [str(result_file)]
        self.declarations.write_text(json.dumps(declarations))
        self.assertEqual(pa.e3_chain(p, self.declarations, [record], later)["verdict"], "FAIL")
        result_file.write_text(json.dumps({"conclusion": "CLEAN", "source": {"start": {"head": later}}}))
        self.assertEqual(pa.e3_chain(p, self.declarations, [record], later)["verdict"], "PASS")

    def test_chain_with_no_pr_is_fail(self):
        self.declarations.write_text(json.dumps({"order": [], "prs": {}}))
        self.assertEqual(pa.e3_chain(self.p, self.declarations, [], A_HEAD)["verdict"], "FAIL")


class TestPerfBreakdownVerdict(TimingCase):
    def setUp(self):
        super().setUp()
        self.e1_run = self.r.run("e1", self.p)

    def case(self, side, total):
        identity = {"checkout_head": A_HEAD if side == "A" else B_HEAD, "checkout_status": ""}
        return {
            "breakdown": {
                "item": "franka-grasp",
                "uninstrumented_ms_per_step": total,
                "phases": {"step": {}},
                "reads_per_step": {"total": 90},
                "assemblies_per_step": 3.5,
                "newton_per_step": 1.5,
                "pcg_per_step": 25.0,
                "trials_per_step": 1.5,
                "tool_sha256": "b" * 64,
                "scopes_sha256": "c" * 64,
                "missing_scopes": [],
                "gates": "PASS",
                "precision": "fp32",
                "identity": identity,
            },
            "nsys": {
                "gpu_busy_fraction": 0.5,
                "d2h_per_step": 92,
                "graph_launches_per_step": 60,
                "kernel_launches_per_step": 100,
                "tool_sha256": "d" * 64,
                "identity": identity,
            },
            "hard_steps": {"causes": {}},
        }

    def side(self, name, data):
        for case in ("franka-grasp", "sharpa-close-fp32"):
            folder = self.r.root / name / case
            folder.mkdir(parents=True)
            for key, value in data.items():
                if value is not None:
                    (folder / f"{key}.json").write_text(json.dumps(copy.deepcopy(value)))
        return self.r.root / name

    def judge(self, a, b):
        return pa.e4(self.side("a", a), self.side("b", b), self.e1_run, self.p)

    def test_complete_sides_pass(self):
        result = self.judge(self.case("A", 100.25), self.case("B", 60.0))
        self.assertEqual(result["verdict"], "PASS", result["findings"])

    def test_missing_field_is_fail(self):
        broken = self.case("B", 60.0)
        del broken["nsys"]["d2h_per_step"]
        self.assertEqual(self.judge(self.case("A", 100.25), broken)["verdict"], "FAIL")

    def test_missing_hard_step_audit_is_fail(self):
        a, b = self.case("A", 100.25), self.case("B", 60.0)
        a["hard_steps"] = b["hard_steps"] = None
        self.assertEqual(self.judge(a, b)["verdict"], "FAIL")

    def test_different_tools_are_refused(self):
        b = self.case("B", 60.0)
        b["breakdown"]["scopes_sha256"] = "e" * 64
        self.assertEqual(self.judge(self.case("A", 100.25), b)["verdict"], "REFUSED")

    def test_breakdown_must_be_of_the_e1_checkouts(self):
        b = self.case("B", 60.0)
        b["nsys"]["identity"] = {"checkout_head": A_HEAD, "checkout_status": ""}
        self.assertEqual(self.judge(self.case("A", 100.25), b)["verdict"], "REFUSED")

    def test_breakdown_total_must_agree_with_e1(self):
        self.assertEqual(self.judge(self.case("A", 100.25), self.case("B", 70.0))["verdict"], "FAIL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
