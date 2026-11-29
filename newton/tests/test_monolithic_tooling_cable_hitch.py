# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f E1 hitch fixture, recipe and record: geometry, metrics and the runner-to-judge contract (no rollout)."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.monolithic_reference import cable_hitch, cable_hitch_criteria, friction_criteria
from scripts.monolithic_reference.cable_hitch_fixture import DT, EDGE, END, RADIUS, LockingHitch

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "scripts/monolithic_reference/fixtures/friction_e1_hitch_v1.json"
METHOD = ROOT / "scripts/monolithic_reference/fixtures/friction_method_frozen_v1.json"


class TestFixture(unittest.TestCase):
    def test_straight_start_and_guides(self):
        fixture = LockingHitch()
        points = fixture.initial_points
        # A straight rod along y with uniform edges, fed into the guide from its start.
        self.assertTrue(np.all(points[:, [0, 2]] == 0))
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), EDGE, rtol=1e-12)
        target, _ = fixture.targets(0.0)
        np.testing.assert_allclose(target, points, atol=1e-12)
        self.assertEqual(target.shape, points.shape)
        # Every guide and both end grips are withdrawn before the load starts.
        _, late = fixture.targets(1.80)
        self.assertTrue(np.all(late == 0))
        self.assertEqual(len(fixture.turn_lengths), 4)
        self.assertTrue(np.all(np.diff(fixture.turn_lengths) > 0))

    def test_core_clearance_and_overlap(self):
        # A segment parallel to the mandrel axis at radius 15 mm clears the 12.5 mm core by 2.5 mm.
        q = np.array([[0.015, 0.0, -0.01], [0.015, 0.0, 0.01], [0.015, 0.0, 0.03]])
        self.assertAlmostEqual(cable_hitch_criteria.core_clearance(q), 0.0025, places=12)
        # Two straight strands 2r - 0.1 mm apart overlap by 0.1 mm; the index gap of four counts them.
        rod = np.column_stack((np.zeros(6), np.linspace(0, 0.025, 6), np.zeros(6)))
        other = rod[::-1] + np.array([2 * RADIUS - 1e-4, 0.0, 0.0])
        q = np.vstack((rod, other))[None].repeat(2, axis=0)
        rope_mm, _, bound = cable_hitch_criteria.clearances(q)
        self.assertAlmostEqual(rope_mm, 0.1, places=9)
        self.assertGreater(bound, 0.0)

    def test_still_rod_reports_no_passage_and_no_load(self):
        fixture = LockingHitch()
        n = round(END / DT)
        t = np.linspace(0.0, END, n + 1)
        q = np.repeat(fixture.initial_points[None], n + 1, axis=0)
        report = cable_hitch_criteria.evaluate_hitch(
            fixture, t, q, np.zeros_like(q), np.zeros((n + 1, 3)), np.zeros(n + 1)
        )
        self.assertEqual(report["passages"], [])
        self.assertFalse(report["full_load_12mN"])
        self.assertEqual(report["end_turns"], 0.0)
        with self.assertRaisesRegex(ValueError, "entire 0-5 s"):
            cable_hitch_criteria.evaluate_hitch(fixture, t[:-1], q[:-1], q[:-1], np.zeros((n, 3)), np.zeros(n))


class TestRecipe(unittest.TestCase):
    def test_recipe_matches_the_fixture_and_cases_differ_only_in_rope_friction(self):
        recipe = cable_hitch.load_recipe(RECIPE)
        self.assertEqual(set(recipe["cases"]), {"lock", "control"})
        lock, control = recipe["cases"]["lock"], recipe["cases"]["control"]
        self.assertEqual(set(lock), set(control))
        self.assertEqual([k for k in lock if lock[k] != control[k]], ["cable_friction_coefficient"])
        self.assertEqual(control["cable_friction_coefficient"], 0.0)
        method = cable_hitch.load_method(METHOD)
        self.assertEqual(method["newton_max_iterations"], 16)
        self.assertEqual(method["cable_contact"]["friction_velocity_scale"], 0.0005)
        self.assertEqual(method["drag_per_s"], 4.0)

    def test_a_recipe_that_disagrees_with_the_fixture_names_the_field(self):
        recipe = json.loads(RECIPE.read_text())
        for key in recipe["geometry"]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                changed = copy.deepcopy(recipe)
                changed["geometry"][key] *= 2
                path = Path(tmp) / "recipe.json"
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, f"geometry.{key}"):
                    cable_hitch.load_recipe(path)


class TestRunnerRecord(unittest.TestCase):
    def test_the_record_is_what_the_judge_reads(self):
        """The runner's manifest and arrays (rollout patched out) pass every record check but git status."""
        fixture = LockingHitch()
        n = round(END / DT)
        t = np.linspace(0.0, END, n + 1)
        q = np.repeat(fixture.initial_points[None], n + 1, axis=0).astype(np.float32)
        arrays = {
            "t": t,
            "positions": q,
            "grips": np.zeros(q.shape),
            "loads": np.zeros((n + 1, 3)),
            "contact_y": np.zeros(n + 1),
            "h": np.diff(t),
            "status": np.zeros(n, dtype=np.int64),
            "newton_iterations": np.ones(n, dtype=np.int64),
            "linear_iterations": np.ones(n, dtype=np.int64),
            "line_search_iterations": np.zeros(n, dtype=np.int64),
            "regularization_retries": np.zeros(n, dtype=np.int64),
            "predictor_fallbacks": np.zeros(n, dtype=np.int64),
        }
        summary = {
            "counts": {"CONVERGED": n, "STOPPED_ACCEPTED": 0},
            "stopped_steps": [],
            "rollbacks": [],
            "error": None,
            "reached_s": float(t[-1]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with (
                mock.patch.object(cable_hitch, "rollout", return_value=(arrays, summary)),
                mock.patch("builtins.print"),
            ):
                code = cable_hitch.main(
                    ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", "lock", "--output", str(output)]
                )
            self.assertEqual(code, 0)
            manifest, loaded = friction_criteria.load_run(output)
            self.assertEqual(manifest["status"], "COMPLETE")
            problems = friction_criteria.record_problems(manifest)
            self.assertTrue(all("uncommitted" in p for p in problems), problems)
            recipe = json.loads(RECIPE.read_text())
            method = json.loads(METHOD.read_text())["scenes"]["E1"]
            metrics = friction_criteria.evaluate(manifest, loaded, recipe, method)
            self.assertTrue(metrics["steps"]["window_complete"], metrics["steps"]["window_problem"])
            self.assertEqual(metrics["e1"]["passages"], [])

    def test_a_failed_rollout_is_recorded_with_its_reason(self):
        summary = {"counts": {"CONVERGED": 0, "STOPPED_ACCEPTED": 0}, "stopped_steps": [], "rollbacks": []}
        summary.update(
            error="rolled back at 1.2 s for domain_violation, which the method does not retry", reached_s=0.0
        )
        arrays = {"t": np.zeros(1), "h": np.zeros(0), "status": np.zeros(0, dtype=np.int64)}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with (
                mock.patch.object(cable_hitch, "rollout", return_value=(arrays, summary)),
                mock.patch("builtins.print"),
            ):
                code = cable_hitch.main(
                    ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", "control", "--output", str(output)]
                )
            manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(code, 1)
        self.assertEqual(manifest["status"], "FAILED")
        self.assertIn("domain_violation", manifest["error"])

    def test_unknown_case_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "Case 'tight'"):
            cable_hitch.main(
                ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", "tight", "--output", f"{tmp}/run"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
