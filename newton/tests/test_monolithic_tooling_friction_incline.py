# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f E2 runner: the scene's measurements, the rollout's bookkeeping and the runner-to-judge contract."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.monolithic_reference import friction_criteria, friction_incline
from scripts.monolithic_reference.friction_incline_scene import FrictionInclineScene

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "scripts/monolithic_reference/fixtures/friction_e2_incline_v2.json"
METHOD = ROOT / "scripts/monolithic_reference/fixtures/friction_method_frozen_v1.json"


def _inputs():
    return friction_incline.load_recipe(RECIPE), friction_incline.load_method(METHOD)


class TestScene(unittest.TestCase):
    """Clearance, tet keys and the per-pair coefficients of the real scene (CPU)."""

    def test_groups_start_on_their_surfaces(self):
        recipe, method = _inputs()
        scene = FrictionInclineScene(recipe, method, case="material", device="cpu", precision="fp64")
        names = [group["name"] for group in scene.groups]
        self.assertEqual(names[-2:], ["tet_slide", "tet_stick"])
        # Every group starts touching its surface (box corners, the plate under an R-R box, tet particles).
        np.testing.assert_allclose(scene.clearance_m(), 0.0, atol=2e-8)  # poses are stored in FP32
        np.testing.assert_array_equal(scene.downhill_m(), 0.0)
        carrier = scene.carrier_downhill_m()
        stacks = [i for i, group in enumerate(scene.groups) if group["kind"] == "R-R"]
        np.testing.assert_array_equal(carrier[stacks], 0.0)
        self.assertTrue(np.isnan(np.delete(carrier, stacks)).all())
        # Each tet group has its own body key, and every override pair reaches samples at its own coefficient.
        tets = [override["pair"][0] for override in scene.overrides if isinstance(override["pair"][0], tuple)]
        self.assertEqual(tets, [("tet", 0), ("tet", 1)])
        for row in friction_incline.pair_coefficients(scene):
            with self.subTest(pair=row["pair"]):
                self.assertGreater(row["samples"], 0)
                np.testing.assert_allclose(row["resolved"], row["mu"], rtol=1e-7)

    def test_drawing_names_every_box_and_the_incline(self):
        recipe, method = _inputs()
        scene = FrictionInclineScene(recipe, method, case="material", device="cpu", precision="fp64")
        drawing = friction_incline.drawing(scene)
        half = recipe["incline"]["half_extents_m"]
        np.testing.assert_allclose(drawing["incline"]["half_extents"], half, rtol=1e-6)
        # Two rigid groups (a box each), one R-R group (box and plate) and two trees (base and child): 8 boxes.
        self.assertEqual(len(drawing["boxes"]), 8)
        bodies, particles = scene.poses()
        self.assertTrue(all(0 <= box["body"] < len(bodies) for box in drawing["boxes"]))
        self.assertEqual(particles.shape, (scene.model.particle_count, 3))

    def test_clearance_sees_each_support(self):
        """A box sunk into its plate, a plate sunk into the incline and a tet particle sunk into the incline each read
        as that depth in its group's column."""
        recipe, method = _inputs()
        recipe = copy.deepcopy(recipe)
        recipe["cases"]["material"]["groups"] = ["stack_stick", "tet_slide"]
        scene = FrictionInclineScene(recipe, method, case="material", device="cpu", precision="fp64")
        (_kind, box, _h, plate, _ph), particles = scene.supports[0], scene.supports[1][1]
        depth = 2e-4
        for moved, column in ((box, 0), (plate, 0)):
            with self.subTest(body="box" if moved == box else "plate"):
                q = scene.state.body_q.numpy()
                start = q.copy()
                q[moved, :3] -= depth * scene.normal
                scene.state.body_q.assign(q)
                self.assertAlmostEqual(float(scene.clearance_m()[column]), -depth, delta=1e-7)  # body_q is FP32
                scene.state.body_q.assign(start)
        x = scene.state.particle_q.numpy()
        x[particles[0]] -= depth * scene.normal
        scene.state.particle_q.assign(x)
        self.assertAlmostEqual(float(scene.clearance_m()[1]), -depth, delta=1e-7)

    def test_clearance_sees_a_sunken_corner(self):
        """A box turned by a about the downhill axis dips one lower corner below the incline by h (sin a + cos a - 1)."""
        recipe, method = _inputs()
        recipe = copy.deepcopy(recipe)
        recipe["cases"]["material"]["groups"] = ["rigid_stick"]
        scene = FrictionInclineScene(recipe, method, case="material", device="cpu", precision="fp64")
        _kind, body, h = scene.supports[0]
        q = scene.state.body_q.numpy()
        angle = 0.01
        turn = np.array([*(np.sin(angle / 2) * scene.downhill), np.cos(angle / 2)])
        x0, y0, z0, w0 = q[body, 3:7]
        x1, y1, z1, w1 = turn
        q[body, 3:7] = [
            w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0,
            w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0,
            w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0,
            w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0,
        ]
        scene.state.body_q.assign(q)
        expected = -h[0] * (np.sin(angle) + np.cos(angle) - 1.0)
        self.assertAlmostEqual(float(scene.clearance_m()[0]), expected, delta=1e-7)  # body_q is FP32


class _FakeScene:
    """A scripted scene of two groups: each step is 'ok', 'stopped', 'rollback:<reason>', 'invalid' or 'nan'."""

    def __init__(self, script, dt):
        self.solver = self
        self.state, self.control, self.dt = None, None, dt
        self.model = SimpleNamespace(device="cpu")
        self.overrides, self.groups = [], [{"name": "a"}, {"name": "b"}]
        self.script, self.generation, self.x = list(script), 0, np.zeros(2)

    def downhill_m(self):
        return self.x.copy()

    def carrier_downhill_m(self):
        return np.array([np.nan, 0.0])

    def clearance_m(self):
        return np.array([1e-6, 2e-6])

    def poses(self):
        return np.zeros((3, 7)), np.zeros((0, 3))

    def step(self, state_in, state_out, control, dt):
        outcome = self.script.pop(0) if self.script else "ok"
        rolled = outcome.startswith("rollback:")
        if not rolled:
            self.generation += 1
            self.x = self.x + (np.nan if outcome == "nan" else 0.001)
        label = {"ok": "CONVERGED", "stopped": "STOPPED_ACCEPTED", "nan": "CONVERGED"}.get(outcome, "BOGUS")
        self.last_stats = SimpleNamespace(
            rolled_back=rolled,
            status=SimpleNamespace(value=outcome.split(":")[1] if rolled else "nonlinear_max_iterations"),
            step_generation=self.generation,
            converged=label == "CONVERGED",
            variational={"publication_status": label},
            nonlinear_iterations=3,
            linear_iterations=10,
            line_search_iterations=0,
            regularization_retries=0,
            predictor_fallbacks=0,
        )

    def get_contact_forces(self, state):
        return SimpleNamespace(force_valid=True, force_generation=self.generation)


class TestFrictionInclineRollout(unittest.TestCase):
    def run_script(self, script, max_time):
        recipe, method = _inputs()
        scene = _FakeScene(script, recipe["dt_s"])
        with (
            mock.patch.object(friction_incline, "FrictionInclineScene", return_value=scene),
            mock.patch.object(friction_incline, "pair_coefficients", return_value=[]),
            mock.patch.object(friction_incline, "drawing", return_value={}),
        ):
            return friction_incline.rollout(
                recipe, method, "global", device="cpu", precision="fp32", use_cuda_graph=False, max_time=max_time
            )

    def test_bookkeeping_and_group_columns(self):
        arrays, summary = self.run_script(["ok", "stopped"], max_time=0.006)
        self.assertIsNone(summary["error"])
        self.assertEqual(summary["counts"], {"CONVERGED": 2, "STOPPED_ACCEPTED": 1})
        self.assertEqual(summary["groups"], ["a", "b"])
        self.assertIn("global mode", summary["pair_coefficients_absent"])
        for name in ("downhill_m", "carrier_downhill_m", "clearance_m"):
            self.assertEqual(arrays[name].shape, (4, 2))
        self.assertEqual((arrays["body_q"].shape, arrays["particle_q"].shape), ((4, 3, 7), (4, 0, 3)))
        np.testing.assert_allclose(arrays["downhill_m"][:, 0], [0.0, 0.001, 0.002, 0.003])
        self.assertTrue(np.isnan(arrays["carrier_downhill_m"][:, 0]).all())

    def test_each_stop_path_is_a_recorded_reason(self):
        for script, word in (
            (["ok", "rollback:line_search_exhausted"], "retries no rollback"),
            (["ok", "invalid"], "invalid publication"),
            (["ok", "nan"], "nonfinite"),
        ):
            with self.subTest(word=word):
                arrays, summary = self.run_script(script, max_time=0.02)
                self.assertIn(word, summary["error"])
                self.assertEqual(len(arrays["t"]), 2)


class TestFrictionInclineRunnerRecord(unittest.TestCase):
    def test_the_record_is_what_the_judge_reads(self):
        """The runner's manifest and arrays (rollout patched out) pass every record check but git status, and the
        judge reads the analytic slide and creep back."""
        recipe, method = _inputs()
        case = "material"
        names = recipe["cases"][case]["groups"]
        by_name = {group["name"]: group for group in recipe["groups"]}
        n = round(recipe["end_s"] / recipe["dt_s"])
        t = np.linspace(0.0, recipe["end_s"], n + 1)
        theta, g = np.radians(recipe["incline"]["angle_deg"]), recipe["gravity_m_per_s2"]
        downhill = np.zeros((n + 1, len(names)))
        for column, name in enumerate(names):
            mu = by_name[name]["mu"]
            if by_name[name]["expect"] == "slide":
                downhill[:, column] = 0.5 * g * (np.sin(theta) - mu * np.cos(theta)) * t * t
        carrier = np.full((n + 1, len(names)), np.nan)
        carrier[:, [i for i, name in enumerate(names) if by_name[name]["kind"] == "R-R"]] = 0.0
        arrays = {
            "t": t,
            "downhill_m": downhill,
            "carrier_downhill_m": carrier,
            "clearance_m": np.full((n + 1, len(names)), -1e-6),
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
            "groups": names,
            "pair_coefficients": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            argv = ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", case, "--output", str(output)]
            scrubbed = {"WARP_CACHE_PATH": os.environ.get("WARP_CACHE_PATH", str(Path(tmp) / "cache"))}
            with (
                mock.patch.object(friction_incline, "rollout", return_value=(arrays, summary)),
                mock.patch("builtins.print"),
                mock.patch.dict(os.environ, scrubbed, clear=True),
            ):
                code = friction_incline.main([*argv, "--device", "cpu"])
            self.assertEqual(code, 0)
            manifest, loaded = friction_criteria.load_run(output)
        self.assertEqual(
            (manifest["tool"], manifest["scene"], manifest["status"]), ("friction_incline", "E2", "COMPLETE")
        )
        problems = friction_criteria.record_problems(manifest)
        self.assertTrue(all("uncommitted" in p for p in problems), problems)
        metrics = friction_criteria.evaluate(manifest, loaded, recipe, method)
        self.assertTrue(metrics["steps"]["window_complete"], metrics["steps"]["window_problem"])
        groups = metrics["e2"]["groups"]
        for name in names:
            with self.subTest(group=name):
                self.assertAlmostEqual(groups[name]["penetration_m"], 1e-6)
                if by_name[name]["expect"] == "slide":
                    self.assertLess(groups[name]["acceleration_relative_error"], 1e-9)
                else:
                    self.assertEqual(groups[name]["creep_m"], 0.0)

    def test_unknown_case_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "Case 'steep'"):
            friction_incline.main(
                ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", "steep", "--output", f"{tmp}/run"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
