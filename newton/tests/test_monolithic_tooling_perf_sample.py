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
