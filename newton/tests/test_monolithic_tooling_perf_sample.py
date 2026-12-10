# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b timing sample: a contended GPU found by the benchmark's own idle check leaves its boundary record behind."""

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
        root = perf_sample.TOOL.parents[2]
        result = perf_sample.closure(root)
        self.assertIn("scripts/monolithic_reference/perf_sample.py", result["harness"])
        self.assertTrue(all(not k.startswith(perf_sample.SOLVER) for k in result["harness"]))
        self.assertTrue(set(result["harness"]) <= set(result["all"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
