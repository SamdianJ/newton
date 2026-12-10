# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b timing sample: a contended GPU found by the benchmark's own idle check leaves its boundary record behind."""

import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.monolithic_reference import benchmark_robot_windows as bench
from scripts.monolithic_reference import perf_sample


class TestPerfSample(unittest.TestCase):
    def test_contended_boundary_is_recorded_before_the_idle_check_raises(self):
        states = iter([[], [], ["123, other"], []])

        def gpu_state():
            return {"other_compute_apps": next(states), "name": "GPU"}

        def check_gpu_idle(device):
            raise RuntimeError("Another process is using the GPU")

        def run(output, **kwargs):
            for _ in range(4):
                bench.check_gpu_idle("cuda:0")

        boundaries = []
        with (
            patch.object(perf_sample, "gpu_state", gpu_state),
            patch.object(bench, "check_gpu_idle", check_gpu_idle),
            patch.object(bench, "run", run),
            self.assertRaisesRegex(RuntimeError, "Another process"),
        ):
            perf_sample.run_quick({"case": "w", "precision": "fp32"}, Path("/nonexistent"), 0.0, boundaries)
        self.assertEqual(len(boundaries), 1)
        self.assertEqual(boundaries[0]["builds"], 0)

    def scans(self):
        ticks = perf_sample.CLOCK_TICKS
        start = {"time": 100.0, "busy": 0, "processes": {1: ("me", 0), 7: ("ToDesk", 0), 8: ("old", 50 * ticks)}}
        end = {
            "time": 110.0,
            "busy": 40 * ticks,
            # 10 s: this process used 10 cores-seconds, ToDesk 6, a new job 9; pid 8 now runs another program.
            "processes": {1: ("me", 10 * ticks), 7: ("ToDesk", 6 * ticks), 9: ("python", 9 * ticks), 8: ("new", 2)},
        }
        return start, end

    def test_foreign_cpu_leaves_out_this_process(self):
        window = perf_sample.foreign_cpu(*self.scans(), 1)
        self.assertEqual(window["seconds"], 10.0)
        self.assertEqual(window["total_cores"], 3.0)
        self.assertEqual([(p["name"], p["cores"]) for p in window["processes"]], [("python", 0.9), ("ToDesk", 0.6)])

    def test_foreign_cpu_needs_scans_in_time_order(self):
        start, end = self.scans()
        with self.assertRaisesRegex(ValueError, "time order"):
            perf_sample.foreign_cpu(end, start, 1)

    def test_cpu_offenders(self):
        window = perf_sample.foreign_cpu(*self.scans(), 1)
        limits = {"total_max_cores": 4.0, "process_max_cores": 0.3, "steady": ["ToDesk"]}
        found = perf_sample.cpu_offenders(window, limits)
        self.assertEqual(len(found), 1)
        self.assertIn("python used 0.9 cores", found[0])
        self.assertEqual(len(perf_sample.cpu_offenders(window, {**limits, "steady": []})), 2)
        self.assertIn("3.0 cores", perf_sample.cpu_offenders(window, {**limits, "total_max_cores": 2.5})[0])
        self.assertEqual(perf_sample.cpu_offenders(None, limits), ["foreign CPU use not recorded"])

    def test_phase_ends_carry_their_foreign_cpu_and_scans_are_compacted(self):
        start, end = self.scans()
        scans = iter([start, end, start, end])
        counter = perf_sample.BuildCounter()
        boundaries = []
        with (
            patch.object(perf_sample, "gpu_state", lambda: {"other_compute_apps": []}),
            patch.object(perf_sample, "cpu_ticks", lambda: next(scans)),
            patch.object(perf_sample.os, "getpid", lambda: 1),
        ):
            for _ in range(4):
                perf_sample.boundary(counter, boundaries)
        self.assertEqual(["foreign_cpu" in b for b in boundaries], [False, True, False, True])
        self.assertEqual(boundaries[3]["foreign_cpu"]["total_cores"], 3.0)
        perf_sample.compact(boundaries)
        self.assertEqual(boundaries[0]["cpu"], {"time": 100.0, "busy": 0})

    def test_cpu_ticks_reads_this_process(self):
        scan = perf_sample.cpu_ticks()
        self.assertIn(perf_sample.os.getpid(), scan["processes"])
        self.assertGreater(scan["busy"], 0)

    def test_closure_splits_the_solver_from_the_harness(self):
        import numpy  # noqa: F401, PLC0415  (a site-package: under the interpreter prefix, never in the closure)

        root = perf_sample.TOOL.parents[2]
        result = perf_sample.closure(root)
        self.assertIn("scripts/monolithic_reference/perf_sample.py", result["harness"])
        self.assertTrue(all(not k.startswith(perf_sample.SOLVER) for k in result["harness"]))
        self.assertTrue(set(result["harness"]) <= set(result["all"]))
        self.assertFalse([k for k in result["all"] if k.startswith(".venv")])
        self.assertEqual(result["untracked"], [])

    def test_closure_lists_untracked_and_foreign_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for name in ("tracked", "stray"):
                (root / f"{name}.py").write_text("VALUE = 1\n")
            subprocess.run(["git", "-C", str(root), "add", "tracked.py"], check=True)
            modules = {}
            for name in ("tracked", "stray"):
                module = types.ModuleType(f"p10b_{name}")
                module.__file__ = str(root / f"{name}.py")
                modules[module.__name__] = module
            foreign = types.ModuleType("scripts.p10b_foreign")
            foreign.__file__ = str(root / "tracked.py")
            with patch.dict(sys.modules, modules):
                result = perf_sample.closure(root)
            self.assertEqual(result["untracked"], ["stray.py"])
            self.assertIn("tracked.py", result["harness"])
            with patch.dict(sys.modules, {"scripts.p10b_foreign": foreign}):
                result = perf_sample.closure(perf_sample.TOOL.parents[2])
            self.assertIn("scripts.p10b_foreign", result["foreign"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
