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


def digest(data):
    return hashlib.sha256(data).hexdigest()


def protocol(*, frozen=True):
    two = ["franka-grasp", "sharpa-close-fp32"]
    return {
        "schema": "p10b-perf-protocol/1",
        "status": "FROZEN" if frozen else "DRAFT",
        "gpu_name": GPU,
        "items": {
            "franka-grasp": {"kind": "quick", "case": "franka-grasp", "precision": "fp32"},
            "sharpa-close-fp32": {"kind": "quick", "case": "sharpa-close-fp32", "precision": "fp32"},
            "franka-grasp-fp64": {"kind": "quick", "case": "franka-grasp", "precision": "fp64"},
        },
        "suites": {
            "noise-e1": {"items": two, "pairs": ["AA", "AA"]},
            "noise-e2": {"items": ["franka-grasp-fp64"], "pairs": ["AA", "AA"]},
            "e1": {
                "items": two,
                "pairs": ["AA", "AB", "BA", "AB", "BA"],
                "final": "A",
                "targets": {"franka-grasp": 0.70, "sharpa-close-fp32": 0.65},
            },
            "e1-extension": {"items": two, "pairs": ["AB", "BA"]},
            "e2": {
                "items": ["franka-grasp-fp64"],
                "pairs": ["AB", "BA", "AB"],
                "limits": {"fp32": "1+delta", "fp64": 1.05},
            },
            "negative-timing": {"items": two, "pairs": ["AB", "BA", "AB"]},
        },
        "delta": {"franka-grasp": 0.02, "sharpa-close-fp32": 0.02, "franka-grasp-fp64": 0.02} if frozen else None,
        "day_noise_factor": 2.0,
        "discard_limit": 3,
    }


def sample(spec, side, seconds, pid, *, delay=0.0):
    checkout = f"/ck{side}"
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
            "checkout_head": A_HEAD if side == "A" else B_HEAD,
            "checkout_status": "",
            "tool_sha256": TOOLS["perf_sample"],
            "scene_modules": {"benchmark_robot_windows": "1" * 64},
            "quick_manifest_sha256": digest(QUICK),
            "pr_manifest_sha256": digest(PR_CASES),
            "asset_root": "/data",
            "asset_manifest_sha256": "2" * 64,
            "frozen_inputs_sha256": "3" * 64,
            "env": {"CUDA_LAUNCH_BLOCKING": None},
        },
        "source_before": {"newton/x.py": side},
        "source_after": {"newton/x.py": side},
        "measurement": {
            "expected_steps": 10,
            "warmup_steps": 10,
            "steps": 10,
            "seconds": seconds,
            "counts": {"CONVERGED": 10},
            "captures": 0,
            "builds": {"warmup": 0, "measured": 0},
            "gates": {"warmup": "PASS", "measured": "PASS", "status": "PASS"},
            "source_unchanged": True,
            "precision": spec["precision"],
            "graph": True,
            "boundaries": [{"builds": 0, "other_compute_apps": [], "name": GPU} for _ in range(4)],
        },
    }


def default_time(item, index, side):
    if side == "B":
        return 0.6
    return 1.0 + 0.005 * (index % 2)


class Records:
    """A temporary checkout root holding committed files, protocols and constructed runs."""

    def __init__(self, test):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.files = {QUICK_PATH: QUICK, PR_PATH: PR_CASES}
        for p in (patch.object(pa, "ROOT", self.root), patch.object(pa, "committed", self.files.get)):
            p.start()
            test.addCleanup(p.stop)
        self.pid = 1000

    def protocol(self, data, name="protocol.json", *, commit=True):
        path = self.root / name
        path.write_text(json.dumps(data))
        if commit:
            self.files[name] = path.read_bytes()
        return path

    def run(self, suite, protocol_path, *, time=default_time, mutate=None, negative=None, name=None):
        data = json.loads(protocol_path.read_text())
        spec = data["suites"][suite]
        folder = self.root / (name or f"run-{suite}-{self.pid}")
        report = {
            "schema": "p10b-perf-run/1",
            "suite": suite,
            "protocol": str(protocol_path),
            "protocol_sha256": pa.sha256(protocol_path),
            "checkouts": {"A": {"path": "/ckA", "head": A_HEAD}, "B": {"path": "/ckB", "head": B_HEAD}},
            "tools": dict(TOOLS),
            "negative_control": negative,
            "items": {},
        }
        for item in spec["items"]:
            order = pa.sequence(spec)
            samples = []
            for index, (pair, side) in enumerate(order):
                self.pid += 1
                record = sample(
                    data["items"][item],
                    side,
                    time(item, index, side),
                    self.pid,
                    delay=negative["delay_ms"] if negative and side == "B" else 0.0,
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
                    }
                )
            report["items"][item] = {"order": order, "samples": samples, "discards": 0, "status": "COMPLETE"}
        (folder / "run.json").write_text(json.dumps(report))
        return folder

    def negative(self, protocol_path, **kwargs):
        return self.run(
            "negative-timing",
            protocol_path,
            time=lambda i, k, s: 1.5 if s == "B" else 1.0,
            negative={"delay_ms": 10.0},
            **kwargs,
        )


class TestPerfTiming(unittest.TestCase):
    def setUp(self):
        self.r = Records(self)
        self.p = self.r.protocol(protocol())
        self.neg = self.r.negative(self.p)

    def e1(self, **kwargs):
        folder = self.r.run("e1", self.p, **kwargs)
        return pa.timing_verdict("e1", folder, self.p, self.neg)

    def assert_verdict(self, result, verdict, text):
        self.assertEqual(result["verdict"], verdict, result["findings"])
        messages = [m for msgs in result["findings"].values() for m in msgs]
        self.assertTrue(any(text in m for m in messages), messages)

    def test_clean_run_passes(self):
        result = self.e1()
        self.assertEqual(result["verdict"], "PASS", result["findings"])
        self.assertAlmostEqual(result["items"]["franka-grasp"]["mean_ratio"], 0.6, places=2)

    def test_missed_target_is_fail(self):
        self.assert_verdict(self.e1(time=lambda i, k, s: 0.9 if s == "B" else 1.0), "FAIL", "mean ratio")

    def test_verdict_records_tool_identity(self):
        result = self.e1()
        self.assertEqual(result["tool_sha256"], pa.sha256(pa.TOOL))
        self.assertEqual(result["protocol_sha256"], pa.sha256(self.p))
        self.assertEqual(result["negative_control"]["verdict"], "DETECTED")

    def test_refuses_dirty_tree(self):
        def dirty(item, index, side, s):
            if index == 3:
                s["identity"]["checkout_status"] = " M newton/x.py"

        self.assert_verdict(self.e1(mutate=dirty), "REFUSED", "dirty checkout")

    def test_refuses_source_change_during_sample(self):
        def changed(item, index, side, s):
            if index == 2:
                s["source_after"] = {"newton/x.py": "edited"}

        self.assert_verdict(self.e1(mutate=changed), "REFUSED", "source changed during the sample")

    def test_refuses_source_change_between_samples(self):
        def changed(item, index, side, s):
            if side == "B" and index == 4:
                s["source_before"] = s["source_after"] = {"newton/x.py": "edited"}

        self.assert_verdict(self.e1(mutate=changed), "REFUSED", "source changed between samples")

    def test_refuses_mixed_sha_within_side(self):
        def mixed(item, index, side, s):
            if side == "B" and index == 4:
                s["identity"]["checkout_head"] = "f" * 40

        result = self.e1(mutate=mixed)
        self.assert_verdict(result, "REFUSED", "mixes checkout SHAs")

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
                s["identity"]["scene_modules"] = {"benchmark_robot_windows": "8" * 64}

        self.assert_verdict(self.e1(mutate=module), "REFUSED", "scene and timing modules differ")

    def test_refuses_protocol_copy_that_differs(self):
        copy_path = self.r.protocol(protocol(), name="copy.json", commit=False)
        folder = self.r.run("e1", copy_path)
        self.assert_verdict(pa.timing_verdict("e1", folder, copy_path, self.neg), "REFUSED", "not byte-identical")

    def test_refuses_draft_protocol(self):
        draft = self.r.protocol(protocol(frozen=False), name="draft.json")
        folder = self.r.run("e1", draft)
        self.assert_verdict(pa.timing_verdict("e1", folder, draft, self.neg), "REFUSED", "not a frozen protocol")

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

        self.assert_verdict(self.e1(mutate=missing), "REFUSED", "a sidecar is missing")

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

    def test_instrumented_run_is_diagnostic(self):
        def instrumented(item, index, side, s):
            s["instrumented"] = True

        self.assert_verdict(self.e1(mutate=instrumented), "DIAGNOSTIC", "instrumented sample")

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
                for b in s["measurement"]["boundaries"]:
                    b["name"] = "NVIDIA H100"

        self.assert_verdict(self.e1(mutate=gpu), "DIAGNOSTIC", "GPU")

    def test_launch_blocking_flag_is_diagnostic(self):
        def blocking(item, index, side, s):
            s["identity"]["env"]["CUDA_LAUNCH_BLOCKING"] = "1"

        self.assert_verdict(self.e1(mutate=blocking), "DIAGNOSTIC", "CUDA_LAUNCH_BLOCKING")

    def test_compile_in_measured_phase_is_diagnostic(self):
        def compile_(item, index, side, s):
            if index == 3:
                s["measurement"]["builds"]["measured"] = 2

        self.assert_verdict(self.e1(mutate=compile_), "DIAGNOSTIC", "module builds inside the timed window")

    def test_missing_step_is_fail(self):
        def short(item, index, side, s):
            if index == 2:
                s["measurement"]["steps"] = 9

        self.assert_verdict(self.e1(mutate=short), "FAIL", "timed steps")

    def test_missing_pair_is_fail(self):
        folder = self.r.run("e1", self.p)
        report = json.loads((folder / "run.json").read_text())
        report["items"]["franka-grasp"]["samples"].pop(4)
        (folder / "run.json").write_text(json.dumps(report))
        self.assert_verdict(pa.timing_verdict("e1", folder, self.p, self.neg), "FAIL", "is missing")

    def test_order_differs_from_protocol_is_refused(self):
        folder = self.r.run("e1", self.p)
        report = json.loads((folder / "run.json").read_text())
        report["items"]["franka-grasp"]["order"] = list(reversed(report["items"]["franka-grasp"]["order"]))
        (folder / "run.json").write_text(json.dumps(report))
        self.assert_verdict(pa.timing_verdict("e1", folder, self.p, self.neg), "REFUSED", "sample order differs")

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
        # The captures' time stays in the sample: 0.68 is judged, not a capture-free time.
        self.assertAlmostEqual(result["items"]["franka-grasp"]["mean_ratio"], 0.68, places=2)

    def test_sample_without_idle_check_is_refused(self):
        def no_idle(item, index, side, s):
            if index == 1:
                s["measurement"]["boundaries"] = s["measurement"]["boundaries"][:2]

        self.assert_verdict(self.e1(mutate=no_idle), "REFUSED", "GPU-idle records")

    def test_contended_sample_kept_is_refused(self):
        def busy(item, index, side, s):
            if index == 1:
                s["measurement"]["boundaries"][2]["other_compute_apps"] = ["123, python"]

        self.assert_verdict(self.e1(mutate=busy), "REFUSED", "another compute process")

    def test_discard_limit_is_diagnostic(self):
        folder = self.r.run("e1", self.p)
        report = json.loads((folder / "run.json").read_text())
        report["items"]["franka-grasp"].update(discards=4, status="DIAGNOSTIC")
        (folder / "run.json").write_text(json.dumps(report))
        self.assert_verdict(pa.timing_verdict("e1", folder, self.p, self.neg), "DIAGNOSTIC", "discard limit")

    def test_day_noise_above_bound_is_diagnostic(self):
        result = self.e1(time=lambda i, k, s: 0.6 if s == "B" else (1.0 if k == 0 else 1.1))
        self.assert_verdict(result, "DIAGNOSTIC", "day A/A")

    def test_requires_timing_negative_control(self):
        folder = self.r.run("e1", self.p)
        self.assert_verdict(pa.timing_verdict("e1", folder, self.p, None), "REFUSED", "no timing negative control")

    def test_undetected_negative_control_is_refused(self):
        weak = self.r.run("negative-timing", self.p, time=lambda i, k, s: 1.0, negative={"delay_ms": 1.0})
        folder = self.r.run("e1", self.p)
        self.assert_verdict(pa.timing_verdict("e1", folder, self.p, weak), "REFUSED", "not DETECTED")

    def test_negative_control_tool_hash_must_match(self):
        folder = self.r.run("e1", self.p)
        report = json.loads((self.neg / "run.json").read_text())
        report["tools"]["perf_sample"] = "5" * 64
        (self.neg / "run.json").write_text(json.dumps(report))
        self.assert_verdict(
            pa.timing_verdict("e1", folder, self.p, self.neg), "REFUSED", "other runner or sample tools"
        )

    def test_negative_control_run_never_passes(self):
        neg = self.r.run("e1", self.p, negative={"delay_ms": 10.0})
        result = pa.timing_verdict("e1", neg, self.p, self.neg)
        self.assertNotEqual(result["verdict"], "PASS")

    def test_stopped_increase_without_declaration_is_fail(self):
        def stops(item, index, side, s):
            if side == "B":
                s["measurement"]["counts"] = {"CONVERGED": 8, "STOPPED_ACCEPTED": 2}

        self.assert_verdict(self.e1(mutate=stops), "FAIL", "more STOPPED")

    def test_declared_stopped_change_is_judged_by_gates(self):
        def stops(item, index, side, s):
            if side == "B":
                s["measurement"]["counts"] = {"CONVERGED": 8, "STOPPED_ACCEPTED": 2}

        declarations = self.r.root / "declarations.json"
        declarations.write_text(json.dumps({"prs": {"PR-10": {"stopped_changes": True}}}))
        folder = self.r.run("e1", self.p, mutate=stops)
        result = pa.timing_verdict("e1", folder, self.p, self.neg, declarations)
        self.assertEqual(result["verdict"], "PASS", result["findings"])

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

    def test_missing_target_is_fail(self):
        data = protocol()
        del data["suites"]["e1"]["targets"]["sharpa-close-fp32"]
        p = self.r.protocol(data, name="no-target.json")
        neg = self.r.negative(p)
        folder = self.r.run("e1", p)
        self.assert_verdict(pa.timing_verdict("e1", folder, p, neg), "FAIL", "no target or limit")

    def test_diagnostic_never_pass(self):
        def blocking(item, index, side, s):
            s["identity"]["env"]["CUDA_LAUNCH_BLOCKING"] = "1"

        result = self.e1(mutate=blocking)
        self.assertNotEqual(result["verdict"], "PASS")

    def test_e2_fp64_limit(self):
        folder = self.r.run("e2", self.p, time=lambda i, k, s: 1.04 if s == "B" else 1.0)
        self.assertEqual(pa.timing_verdict("e2", folder, self.p, self.neg)["verdict"], "PASS")
        folder = self.r.run("e2", self.p, time=lambda i, k, s: 1.06 if s == "B" else 1.0)
        self.assertEqual(pa.timing_verdict("e2", folder, self.p, self.neg)["verdict"], "FAIL")

    def test_extension_only_near_target(self):
        far = self.r.run("e1-extension", self.p)
        folder = self.r.run("e1", self.p)
        result = pa.timing_verdict("e1", folder, self.p, self.neg, extension_dir=far)
        self.assert_verdict(result, "REFUSED", "extension used")


class TestPerfNoise(unittest.TestCase):
    def test_noise_and_freeze(self):
        r = Records(self)
        draft = r.protocol(protocol(frozen=False), name="draft.json")
        runs = [
            r.run("noise-e1", draft, time=lambda i, k, s: 1.0 + 0.01 * (k % 2)),
            r.run("noise-e2", draft, time=lambda i, k, s: 1.0 + 0.03 * (k % 2)),
        ]
        result = pa.noise(runs)
        self.assertEqual(result["verdict"], "PASS", result["findings"])
        self.assertAlmostEqual(result["items"]["franka-grasp"]["delta"], 0.01)
        frozen = pa.freeze(draft, runs, r.root / "frozen.json")
        self.assertEqual(frozen["status"], "FROZEN")
        self.assertAlmostEqual(frozen["delta"]["franka-grasp-fp64"], 0.03)

    def test_freeze_needs_every_item(self):
        r = Records(self)
        draft = r.protocol(protocol(frozen=False), name="draft.json")
        runs = [r.run("noise-e1", draft)]
        with self.assertRaisesRegex(ValueError, "no A/A noise"):
            pa.freeze(draft, runs, r.root / "frozen.json")


def trace(states, assemblies, *, tool="t" * 64, status="", publication="CONVERGED"):
    records = [
        {"state": s, "forces": "f", "stats": {"matrix_assembly_count": repr(a), "publication": publication}}
        for s, a in zip(states, assemblies, strict=True)
    ]
    return {
        "identity": {"checkout_newton_status": status, "tool_sha256": tool, "checkout_head": "h", "input_sha256": {}},
        "scenes": {"quick-franka-grasp/cuda:0/fp32": {"status": "TRACED", "records": records}},
    }


class TestPerfTrace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.declarations = self.write(
            "declarations.json",
            {
                "order": ["PR-01"],
                "prs": {
                    "PR-01": {
                        "stats": [{"field": "matrix_assembly_count", "when": {"publication": "CONVERGED"}, "delta": -1}]
                    }
                },
            },
        )
        self.parent = self.write("parent.json", trace(["s1", "s2"], [3, 4]))
        self.perturbed = self.write("perturbed.json", trace(["s1", "sX"], [3, 4]))

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def judge(self, child, **kwargs):
        args = {"perturbed_path": self.perturbed, **kwargs}
        return pa.e3(self.parent, self.write("child.json", child), "PR-01", self.declarations, args["perturbed_path"])

    def test_declared_delta_is_identical(self):
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3]))["verdict"], "IDENTICAL")

    def test_undeclared_stats_difference_is_different(self):
        child = trace(["s1", "s2"], [2, 3])
        child["scenes"]["quick-franka-grasp/cuda:0/fp32"]["records"][1]["stats"]["linear_iterations"] = "7"
        self.assertEqual(self.judge(child)["verdict"], "FAIL")

    def test_declared_delta_must_hold_exactly(self):
        result = self.judge(trace(["s1", "s2"], [1, 3]))
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIn("declared", json.dumps(result["findings"]))

    def test_state_digest_difference_never_allowed(self):
        result = self.judge(trace(["s1", "sY"], [2, 3]))
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIn("never allowed", json.dumps(result["findings"]))

    def test_trace_missing_step_is_fail(self):
        self.assertEqual(self.judge(trace(["s1"], [2]))["verdict"], "FAIL")

    def test_requires_perturbed_trace(self):
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3]), perturbed_path=None)["verdict"], "REFUSED")

    def test_blind_perturbed_trace_is_refused(self):
        self.perturbed = self.write("blind.json", trace(["s1", "s2"], [3, 4]))
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3]))["verdict"], "REFUSED")

    def test_dirty_trace_is_refused(self):
        self.assertEqual(self.judge(trace(["s1", "s2"], [2, 3], status=" M newton/x.py"))["verdict"], "REFUSED")

    def test_chain_and_changed_declaration(self):
        record = self.write("e3.json", self.judge(trace(["s1", "s2"], [2, 3])))
        self.assertEqual(pa.e3_chain(self.declarations, [record])["verdict"], "PASS")
        data = json.loads(self.declarations.read_text())
        data["prs"]["PR-01"]["stats"][0]["delta"] = -2
        self.declarations.write_text(json.dumps(data))
        self.assertEqual(pa.e3_chain(self.declarations, [record])["verdict"], "REFUSED")

    def test_chain_requires_requalification(self):
        data = json.loads(self.declarations.read_text())
        data["order"].append("PR-10")
        data["prs"]["PR-10"] = {"changes_numerics": True, "requalification": []}
        self.declarations.write_text(json.dumps(data))
        record = self.write("e3.json", self.judge(trace(["s1", "s2"], [2, 3])))
        self.assertEqual(pa.e3_chain(self.declarations, [record])["verdict"], "FAIL")


class TestPerfBreakdownVerdict(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.complete = {
            "breakdown": {
                "item": "franka-grasp",
                "uninstrumented_ms_per_step": 25.0,
                "phases": {"step": {}},
                "reads_per_step": {"total": 90},
                "assemblies_per_step": 3.5,
                "newton_per_step": 1.5,
                "pcg_per_step": 25.0,
                "trials_per_step": 1.5,
                "tool_sha256": "b" * 64,
                "scopes_sha256": "c" * 64,
                "missing_scopes": [],
            },
            "nsys": {
                "gpu_busy_fraction": 0.5,
                "d2h_per_step": 92,
                "graph_launches_per_step": 60,
                "kernel_launches_per_step": 100,
                "tool_sha256": "d" * 64,
            },
            "hard_steps": {"causes": {}},
        }

    def side(self, name, data):
        folder = self.root / name / "franka-grasp"
        folder.mkdir(parents=True)
        for key, value in data.items():
            if value is not None:
                (folder / f"{key}.json").write_text(json.dumps(value))
        return self.root / name

    def test_complete_sides_pass(self):
        a, b = self.side("a", self.complete), self.side("b", self.complete)
        self.assertEqual(pa.e4(a, b)["verdict"], "PASS")

    def test_missing_field_is_fail(self):
        broken = copy.deepcopy(self.complete)
        del broken["nsys"]["d2h_per_step"]
        a, b = self.side("a", self.complete), self.side("b", broken)
        self.assertEqual(pa.e4(a, b)["verdict"], "FAIL")

    def test_missing_hard_step_audit_is_fail(self):
        broken = dict(self.complete, hard_steps=None)
        a, b = self.side("a", broken), self.side("b", broken)
        self.assertEqual(pa.e4(a, b)["verdict"], "FAIL")

    def test_different_tools_are_refused(self):
        other = copy.deepcopy(self.complete)
        other["breakdown"]["scopes_sha256"] = "e" * 64
        a, b = self.side("a", self.complete), self.side("b", other)
        self.assertEqual(pa.e4(a, b)["verdict"], "REFUSED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
