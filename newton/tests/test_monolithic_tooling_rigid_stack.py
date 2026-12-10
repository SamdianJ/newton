# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Guard the large rigid scene's independent geometry and failure classification."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.monolithic_reference.rigid_stack_scene import stack_scene
from scripts.monolithic_reference.run_rigid_stack import (
    CASE,
    box_penetration,
    expected_loads,
    hold_errors,
    step_errors,
)


class TestRigidStackMonitoring(unittest.TestCase):
    def test_monitor_failure_keeps_state(self):
        """Keep the native checkpoint when offline monitoring fails after a real step."""
        from scripts.monolithic_reference import run_rigid_stack  # noqa: PLC0415

        model = stack_scene("cpu")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(run_rigid_stack, "stack_scene", return_value=model),
            patch.object(run_rigid_stack, "measure", side_effect=ValueError("injected monitor failure")),
        ):
            output = Path(directory)
            with self.assertRaisesRegex(ValueError, "injected monitor failure"):
                run_rigid_stack.record_run(output, max_steps=1, device="cpu")
            self.assertTrue((output / "recording/final.npz").is_file())
            self.assertTrue((output / "steps.jsonl.gz").is_file())

    def test_predictor_fallback_diagnostics(self):
        """Record each step's restart from the step start and report the count and steps in the summary."""
        import gzip  # noqa: PLC0415
        import json  # noqa: PLC0415

        from newton._src.solvers.monolithic.solver_monolithic import SolverMonolithic  # noqa: PLC0415
        from scripts.monolithic_reference import run_rigid_stack  # noqa: PLC0415

        model = stack_scene("cpu")
        domain, forced = SolverMonolithic._domain, []

        def outside_at_step_two(solver, state):
            # The prediction of the second step leaves the local domain once.
            if solver._step_generation == 2 and not forced:
                forced.append(state)
                return False
            return domain(solver, state)

        class Audit:
            def __init__(self, *args):
                pass

            def evaluate(self):
                return {"status": "PASS_FULL_RESIDUAL"}

        motion = {"com": np.zeros((model.body_count, 3))}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(run_rigid_stack, "stack_scene", return_value=model),
            patch.object(run_rigid_stack, "expected_loads", return_value={}),
            patch.object(run_rigid_stack, "measure", return_value=({}, motion, {})),
            patch.object(run_rigid_stack, "step_errors", return_value=[]),
            patch.object(run_rigid_stack, "ContactSystemAudit", Audit),
            patch.object(SolverMonolithic, "_domain", outside_at_step_two),
        ):
            summary = run_rigid_stack.record_run(Path(directory), max_steps=3, device="cpu")
            with gzip.open(Path(directory) / "steps.jsonl.gz", "rt") as log:
                rows = [json.loads(line) for line in log]
        self.assertEqual(len(forced), 1)
        self.assertEqual([row["predictor_fallbacks"] for row in rows], [0, 1, 0])
        self.assertEqual((summary["predictor_fallbacks"], summary["predictor_fallback_steps"]), (1, [2]))

    def test_box_penetration(self):
        """Detect ground/box overlap and reject an AABB-only false collision."""
        rotations = np.repeat(np.eye(3)[None], 2, axis=0)
        ground, pair = box_penetration(np.array([[0, 0, 0.019], [0, 0, 0.058]]), rotations)
        self.assertAlmostEqual(ground, 0.001)
        self.assertAlmostEqual(pair, 0.001)
        angle = np.pi / 4
        rotations[1] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        ground, pair = box_penetration(np.array([[0, 0, 1], [0.045, 0.045, 1]]), rotations)
        self.assertEqual((ground, pair), (0, 0))

    def test_quality_failures(self):
        """Fail capacity, nonfinite, excessive penetration and publication errors independently."""
        import copy  # noqa: PLC0415
        import json  # noqa: PLC0415

        gates = json.loads(CASE.read_text())["gates"]
        row = {
            "finite": True,
            "force_generation_valid": True,
            "layer_order": True,
            "ground_penetration_m": 0,
            "pair_penetration_m": 0,
            "force_balance_relative": 0,
            "torque_balance_relative": 0,
            "pool": {"tainted": False, "dropped": 0},
            "query": {"tainted": False, "capacity_dropped": 0},
        }
        self.assertEqual(step_errors(row, gates), [])
        for field, value in (
            ("finite", False),
            ("force_generation_valid", False),
            ("layer_order", False),
            ("ground_penetration_m", 0.003),
            ("pair_penetration_m", np.nan),
            ("force_balance_relative", 1e-4),
            ("torque_balance_relative", 1e-4),
        ):
            with self.subTest(field=field):
                self.assertIn(field, step_errors({**row, field: value}, gates))
        for owner, count in (("pool", "dropped"), ("query", "capacity_dropped")):
            altered = copy.deepcopy(row)
            altered[owner][count] = 1
            self.assertIn("capacity_overflow", step_errors(altered, gates))
        hold = {"body_weight_error_relative": 0.0, "layer_load_error_relative": 0.0, "surface_speed_m_s": 0.0}
        self.assertEqual(hold_errors(hold, gates), [])
        for field, value, error in (
            ("layer_load_error_relative", np.nan, "static_support"),  # max(0.0, nan) is 0.0: was missed
            ("body_weight_error_relative", np.nan, "static_support"),
            ("layer_load_error_relative", np.inf, "static_support"),
            ("layer_load_error_relative", 1.0, "static_support"),
            ("surface_speed_m_s", np.nan, "settling_speed"),
            ("surface_speed_m_s", 1.0, "settling_speed"),
        ):
            with self.subTest(hold=field, value=value):
                self.assertEqual(hold_errors({**hold, field: value}, gates), [error])
        loads = expected_loads(16, 4)
        self.assertEqual(len(loads), 64)
        self.assertEqual(sum(value for (source, target), value in loads.items() if target == 64), 64 * 0.01 * 9.81)


if __name__ == "__main__":
    unittest.main()
