# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b paired timing runner: order, fresh processes, contended-sample discards and the negative-control delay."""

import itertools
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.monolithic_reference import perf_paired

PROTOCOL = {
    "status": "DRAFT",
    "items": {"w": {"kind": "quick", "case": "w", "precision": "fp32"}},
    "suites": {"s": {"items": ["w"], "pairs": ["AA", "AB", "BA"], "final": "A"}},
    "discard_limit": 1,
    "cpu_contention": {"total_max_cores": 4.0, "process_max_cores": 0.3, "steady": ["ToDesk"]},
}
QUIET = {"seconds": 10.0, "total_cores": 2.0, "processes": [{"pid": 7, "name": "ToDesk", "cores": 0.6, "command": ""}]}
JOB = {"pid": 9, "name": "python", "cores": 1.0, "command": "python -m job"}


class TestPerfPaired(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.protocol = self.root / "protocol.json"
        self.protocol.write_text(json.dumps(PROTOCOL))
        self.checkouts = {}
        for side in ("A", "B"):
            folder = self.root / f"ck{side}" / "newton"
            folder.mkdir(parents=True)
            (folder / "__init__.py").write_text("")
            self.checkouts[side] = folder.parent
        self.caches = {side: self.root / f"cache{side}" for side in ("A", "B")}
        self.commands, self.pids = [], itertools.count(100)

    def launcher(self, contended_inside=(), raised_inside=(), cpu_inside=()):
        def launch(command, env, cwd, timeout):
            self.commands.append((command, env, cwd))
            output = Path(command[command.index("--output") + 1])
            apps = ["9, other"] if len(self.commands) in contended_inside else []
            window = {**QUIET, "processes": [*QUIET["processes"], JOB]} if len(self.commands) in cpu_inside else QUIET
            boundaries = [{"other_compute_apps": apps}, {"other_compute_apps": [], "foreign_cpu": QUIET}]
            boundaries += [{"other_compute_apps": []}, {"other_compute_apps": [], "foreign_cpu": window}]
            record = {"status": "OK", "pid": next(self.pids), "boundaries": boundaries}
            if len(self.commands) in raised_inside:
                record.update(status="ERROR", error="RuntimeError: Another process is using the GPU", boundaries=[])
            output.write_text(json.dumps(record))
            return 0

        return launch

    def run_suite(
        self,
        *,
        gpu=lambda: [],
        cpu=lambda: [],
        negative=None,
        contended_inside=(),
        raised_inside=(),
        cpu_inside=(),
        declarations=None,
        caches=None,
    ):
        self.slept = []
        return perf_paired.run(
            "s",
            self.protocol,
            self.checkouts,
            caches or self.caches,
            self.root / "out",
            negative=negative,
            declarations=declarations,
            launcher=self.launcher(contended_inside, raised_inside, cpu_inside),
            gpu=gpu,
            cpu=cpu,
            sleep=self.slept.append,
        )

    def test_order_env_and_fresh_processes(self):
        report = self.run_suite()
        sides = [c[0][c[0].index("--side") + 1] for c in self.commands]
        self.assertEqual(sides, ["A", "A", "A", "B", "B", "A", "A"])
        for command, env, cwd in self.commands:
            side = command[command.index("--side") + 1]
            self.assertEqual(env["PYTHONPATH"], str(self.checkouts[side].resolve()))
            self.assertEqual(env["WARP_CACHE_PATH"], str(self.caches[side]))
            self.assertNotIn(str(self.checkouts["A"]), str(cwd))
            self.assertNotIn("--delay-ms", command)
        pids = [s["pid"] for s in report["items"]["w"]["samples"]]
        self.assertEqual(len(pids), len(set(pids)))
        for record in report["items"]["w"]["samples"]:
            self.assertEqual((record["before"], record["after"]), ([], []))
            self.assertEqual(record["sha256"], perf_paired.sha256(self.root / "out" / record["file"]))
        self.assertEqual(report["items"]["w"]["status"], "COMPLETE")
        self.assertEqual(json.loads((self.root / "out/run.json").read_text())["suite"], "s")

    def test_contended_sample_is_discarded_and_counted(self):
        calls = itertools.count()
        # Busy only after the first sample ran: that sample is discarded and run again.
        report = self.run_suite(gpu=lambda: ["7, other"] if next(calls) == 1 else [])
        entry = report["items"]["w"]
        self.assertEqual(entry["discards"], 1)
        self.assertTrue(entry["samples"][0]["discarded"])
        self.assertEqual([s["index"] for s in entry["samples"] if not s["discarded"]], list(range(7)))
        self.assertEqual(entry["status"], "COMPLETE")

    def test_busy_gpu_is_waited_for_before_launch(self):
        calls = itertools.count()
        report = self.run_suite(gpu=lambda: ["7, other"] if next(calls) < 3 else [])
        entry = report["items"]["w"]
        self.assertEqual(entry["discards"], 0)
        self.assertEqual(self.slept, [perf_paired.BUSY_POLL] * 3)
        self.assertEqual(entry["samples"][0]["waited_s"], 3 * perf_paired.BUSY_POLL)
        self.assertEqual(len(self.commands), 7)

    def test_persistently_busy_gpu_launches_nothing(self):
        report = self.run_suite(gpu=lambda: ["7, other"])
        entry = report["items"]["w"]
        self.assertEqual(entry["status"], "DIAGNOSTIC")
        self.assertEqual(self.commands, [])
        self.assertTrue(all(s["status"] == "NOT_LAUNCHED" for s in entry["samples"]))

    def test_failing_idle_check_does_not_stop_the_runner(self):
        def broken():
            raise subprocess.CalledProcessError(9, "nvidia-smi")

        report = self.run_suite(gpu=broken)
        self.assertEqual(report["items"]["w"]["status"], "DIAGNOSTIC")
        self.assertIn("ended", report)

    def test_cache_paths_are_resolved_once(self):
        relative = {side: Path("rel-cache") / side for side in ("A", "B")}
        report = self.run_suite(caches=relative)
        for command, env, _ in self.commands:
            side = command[command.index("--side") + 1]
            self.assertEqual(env["WARP_CACHE_PATH"], report["caches"][side])
            self.assertTrue(Path(env["WARP_CACHE_PATH"]).is_absolute())

    def test_contention_inside_a_sample_is_discarded(self):
        report = self.run_suite(contended_inside=(3,))
        self.assertEqual(report["items"]["w"]["discards"], 1)
        self.assertTrue(report["items"]["w"]["samples"][2]["discarded"])

    def test_cpu_contention_in_the_timed_window_is_discarded(self):
        report = self.run_suite(cpu_inside=(4,))
        entry = report["items"]["w"]
        self.assertEqual(entry["discards"], 1)
        self.assertTrue(entry["samples"][3]["discarded"])
        self.assertIn("python", " ".join(entry["samples"][3]["reason"]["inside"]))
        self.assertEqual(entry["status"], "COMPLETE")

    def test_busy_cpu_is_waited_for_before_launch(self):
        calls = itertools.count()
        report = self.run_suite(cpu=lambda: ["cpu: 9 python used 1.0 cores"] if next(calls) < 2 else [])
        self.assertEqual(report["items"]["w"]["discards"], 0)
        self.assertEqual(self.slept, [perf_paired.BUSY_POLL] * 2)
        self.assertEqual(report["cpu_contention"], PROTOCOL["cpu_contention"])

    def test_protocol_without_cpu_limits_is_refused(self):
        self.protocol.write_text(json.dumps({k: v for k, v in PROTOCOL.items() if k != "cpu_contention"}))
        with self.assertRaisesRegex(ValueError, "cpu_contention"):
            self.run_suite()

    def test_raised_idle_check_inside_a_sample_is_discarded(self):
        report = self.run_suite(raised_inside=(2,))
        entry = report["items"]["w"]
        self.assertEqual(entry["discards"], 1)
        self.assertTrue(entry["samples"][1]["discarded"])
        self.assertEqual(entry["status"], "COMPLETE")

    def test_declarations_are_bound(self):
        declarations = self.root / "declarations.json"
        declarations.write_text("{}")
        report = self.run_suite(declarations=declarations)
        self.assertEqual(report["declarations_sha256"], perf_paired.sha256(declarations))

    def test_discard_limit_stops_the_item(self):
        calls = itertools.count()
        # Every sample is contended after it ran (the idle check after it is busy).
        report = self.run_suite(gpu=lambda: ["7, other"] if next(calls) % 2 else [])
        entry = report["items"]["w"]
        self.assertEqual(entry["status"], "DIAGNOSTIC")
        self.assertEqual(entry["discards"], 2)

    def test_negative_control_delays_the_b_side_only(self):
        report = self.run_suite(negative=perf_paired.parse_negative("delay=12.5"))
        self.assertEqual(report["negative_control"], {"delay_ms": 12.5})
        for command, _, _ in self.commands:
            side = command[command.index("--side") + 1]
            self.assertEqual("--delay-ms" in command, side == "B")

    def test_parse_negative_rejects_bad_values(self):
        for text in ("delay=0", "delay=-1", "sleep=5", "delay="):
            with self.assertRaises(ValueError):
                perf_paired.parse_negative(text)

    def test_unknown_item_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not in suite"):
            perf_paired.run(
                "s",
                self.protocol,
                self.checkouts,
                self.caches,
                self.root / "out",
                only=("x",),
                launcher=self.launcher(),
                gpu=lambda: [],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
