# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f E3 runner: scene set-up, the rollout's bookkeeping and the runner-to-judge contract."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
from scripts.monolithic_reference import friction_criteria, friction_spin_roll

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "scripts/monolithic_reference/fixtures/friction_e3_spin_roll_v2.json"
RECIPE_V1 = ROOT / "scripts/monolithic_reference/fixtures/friction_e3_spin_roll_v1.json"  # no settle
METHOD = ROOT / "scripts/monolithic_reference/fixtures/friction_method_frozen_v1.json"


def _inputs(recipe=RECIPE):
    return friction_spin_roll.load_recipe(recipe), friction_spin_roll.load_method(METHOD)


class TestScene(unittest.TestCase):
    """Initial motion and the recorded quantities of the real scene (CPU, sphere cases).

    Placement is checked on recipe version 1, which starts the motion at zero clearance without a settle.
    """

    def scene(self, case, recipe=RECIPE_V1):
        recipe, method = _inputs(recipe)
        return friction_spin_roll.SpinRollScene(recipe, method, case, device="cpu", precision="fp64")

    def test_spin_starts_on_the_plane_turning_about_the_normal(self):
        scene = self.scene("spin_sphere")
        qd = scene.state.joint_qd.numpy()
        np.testing.assert_array_equal(qd, [0.0, 0.0, 0.0, 0.0, 0.0, 10.0])
        spin, downhill, clearance = scene.sample()
        self.assertEqual((spin, downhill), (10.0, 0.0))
        self.assertLess(abs(clearance), 1e-8)  # joint_q holds the pose in FP32 (ulp 7.5e-9 at 0.07 m)
        # Exact mass and inertia from the recipe (shape density zero adds nothing).
        self.assertAlmostEqual(float(scene.model.body_mass.numpy()[0]), 0.1, places=7)
        np.testing.assert_allclose(np.diag(scene.model.body_inertia.numpy()[0]), [1.6e-5] * 3, rtol=1e-6)

    def test_roll_starts_without_slip(self):
        scene = self.scene("roll")
        qd = scene.state.joint_qd.numpy()
        v, omega = qd[:3], qd[3:6]
        np.testing.assert_allclose(v, [0.5, 0.0, 0.0], atol=1e-15)
        # The contact point v + omega x (-R n) is at rest.
        np.testing.assert_allclose(v + np.cross(omega, [0.0, 0.0, -0.02]), 0.0, atol=1e-14)

    def test_incline_starts_at_rest_on_the_tilted_plane(self):
        scene = self.scene("incline_roll")
        theta = np.radians(scene.spec["incline_deg"])
        np.testing.assert_allclose(scene.normal, [np.sin(theta), 0.0, np.cos(theta)], atol=1e-15)
        np.testing.assert_allclose(scene.downhill @ scene.normal, 0.0, atol=1e-15)
        self.assertLess(scene.downhill[2], 0.0)
        np.testing.assert_array_equal(scene.state.joint_qd.numpy(), 0.0)
        spin, downhill, clearance = scene.sample()
        self.assertEqual((spin, downhill), (0.0, 0.0))
        self.assertLess(abs(clearance), 1e-8)

    def test_settle_runs_before_the_initial_motion(self):
        """Version 2 rests 0.05 s on the plane: the settled pose is the record's origin, then the recipe's spin."""
        scene = self.scene("spin_sphere", RECIPE)
        self.assertEqual(scene.solver.last_stats.step_generation, 25)
        np.testing.assert_array_equal(scene.start, scene.state.joint_q.numpy()[:3])
        spin, downhill, clearance = scene.sample()
        self.assertEqual((spin, downhill), (3.0, 0.0))
        self.assertTrue(-1e-4 < clearance < 0.0, clearance)
        settle = scene.settle
        np.testing.assert_array_equal(settle["settle_status"], np.zeros(25))
        self.assertTrue(np.all(settle["settle_newton_iterations"] >= 0))
        self.assertEqual(settle["settle_clearance_m"][-1], clearance)
        self.assertTrue(np.all(settle["settle_clearance_m"] > -1e-4), settle["settle_clearance_m"].min())

    def test_a_settle_step_that_does_not_converge_fails_the_scene(self):
        recipe, method = _inputs()
        labels = iter(["CONVERGED", "CONVERGED", "STOPPED_ACCEPTED"])
        with (
            mock.patch.object(friction_spin_roll, "publication", side_effect=lambda *a, **k: next(labels)),
            self.assertRaisesRegex(
                friction_spin_roll.SettleFailure, "'spin_sphere': settle step 2 is STOPPED_ACCEPTED"
            ) as failure,
        ):
            friction_spin_roll.SpinRollScene(recipe, method, "spin_sphere", device="cpu", precision="fp64")
        # The rows before the failed step are kept for the record.
        np.testing.assert_array_equal(failure.exception.records["settle_status"], [0, 0])
        self.assertEqual(len(failure.exception.records["settle_clearance_m"]), 2)

    def test_a_nonfinite_settle_state_fails_the_scene(self):
        recipe, method = _inputs()
        with (
            mock.patch.object(friction_spin_roll.SpinRollScene, "sample", return_value=(0.0, 0.0, float("nan"))),
            self.assertRaisesRegex(friction_spin_roll.SettleFailure, "settle step 0 left a nonfinite state"),
        ):
            friction_spin_roll.SpinRollScene(recipe, method, "spin_sphere", device="cpu", precision="fp64")

    def test_rollout_records_the_angular_pair(self):
        """A spinning sphere slides (|phi| = omega dt >> omega_s dt): its torque is -mu_t N kappa about the normal."""
        recipe, method = _inputs()
        arrays, summary = friction_spin_roll.rollout(
            recipe, method, "spin_sphere", device="cpu", precision="fp64", use_cuda_graph=False, max_time=0.006
        )
        self.assertIsNone(summary["error"])
        shapes, mu = summary["angular_pairs"]["shapes"], summary["angular_pairs"]["mu"]
        self.assertEqual(sorted(shapes[0]), [0, 1])  # the ground box and the sphere
        np.testing.assert_allclose(mu, [[2e-4, 0.0]], rtol=1e-6)  # Model coefficients are FP32
        load, coherence, torque = arrays["angular_load"], arrays["angular_coherence"], arrays["angular_torque"]
        self.assertEqual((load.shape, coherence.shape, torque.shape), ((3, 1), (3, 1), (3, 1, 2, 3)))
        np.testing.assert_allclose(load, 0.1 * 9.81, rtol=0.05)  # settled: the weight
        self.assertTrue(np.all(coherence > 0.999), coherence)
        sphere = shapes[0].index(1)
        np.testing.assert_allclose(torque[:, 0, sphere, 2], -mu[0][0] * load[:, 0] * coherence[:, 0], rtol=1e-6)
        np.testing.assert_allclose(torque[:, 0, 1 - sphere], -torque[:, 0, sphere], atol=1e-15)
        np.testing.assert_allclose(torque[:, 0, sphere, :2], 0.0, atol=1e-12)

    def test_disc_needs_cuda_and_an_unknown_body_is_named(self):
        recipe, method = _inputs()
        with self.assertRaisesRegex(ValueError, "'spin_disc'.*needs CUDA"):
            friction_spin_roll.SpinRollScene(recipe, method, "spin_disc", device="cpu")
        recipe = copy.deepcopy(recipe)
        recipe["bodies"]["sphere"]["shape"] = "cube"
        with self.assertRaisesRegex(ValueError, "'cube' is neither sphere nor convex_disc"):
            friction_spin_roll.SpinRollScene(recipe, method, "spin_sphere", device="cpu")

    def test_disc_clearance_is_its_lowest_vertex(self):
        """A disc tilted by alpha about x touches with its rim: centre height - R sin(alpha) - h cos(alpha)."""
        recipe, _ = _inputs()
        body = recipe["bodies"]["disc"]
        radius, half = body["radius_m"], body["half_height_m"]
        mesh = newton.Mesh.create_cylinder(radius, half, up_axis=newton.Axis.Z, segments=body["segments"])
        scene = object.__new__(friction_spin_roll.SpinRollScene)
        alpha, height = 0.3, 0.08
        q = np.array([0.0, 0.0, height, np.sin(alpha / 2), 0.0, 0.0, np.cos(alpha / 2)])
        qd = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
        scene.state = SimpleNamespace(joint_q=_Array(q), joint_qd=_Array(qd))
        scene.vertices = np.asarray(mesh.vertices, dtype=np.float64)
        scene.normal, scene.downhill = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        scene.body, scene.surface, scene.start = body, 0.05, np.zeros(3)
        spin, downhill, clearance = scene.sample()
        self.assertEqual((spin, downhill), (2.0, 0.0))
        expected = height - radius * np.sin(alpha) - half * np.cos(alpha) - 0.05
        self.assertAlmostEqual(clearance, expected, delta=1e-9)  # the mesh vertices are FP32


@unittest.skipUnless(wp.is_cuda_available(), "the disc's texture SDF needs CUDA")
class TestSceneCUDA(unittest.TestCase):
    def test_disc_starts_flat_on_the_plane(self):
        recipe, method = _inputs(RECIPE_V1)
        scene = friction_spin_roll.SpinRollScene(recipe, method, "spin_disc", device="cuda:0")
        spin, downhill, clearance = scene.sample()
        self.assertAlmostEqual(spin, 5.0, places=6)
        self.assertEqual(downhill, 0.0)
        self.assertLess(abs(clearance), 1e-6)


class _Array:
    def __init__(self, value):
        self.value = np.array(value)

    def numpy(self):
        return self.value


class _FakeScene:
    """A scripted scene: each step is 'ok', 'stopped', 'rollback:<reason>', 'invalid', 'nan' or 'raise'."""

    def __init__(self, script, dt):
        self.solver = self
        self.state, self.control, self.dt = None, None, dt
        self.model = SimpleNamespace(device="cpu")
        self.script, self.generation, self.steps, self.spin = list(script), 0, [], 3.0

    def sample(self):
        return self.spin, 0.0, 1e-6

    def pose(self):
        return np.array([0.0, 0.0, 0.07, 0.0, 0.0, 0.0, 1.0])

    def step(self, state_in, state_out, control, dt):
        self.steps.append(dt)
        outcome = self.script.pop(0) if self.script else "ok"
        if outcome == "raise":
            raise RuntimeError("solver exploded")
        rolled = outcome.startswith("rollback:")
        if not rolled:
            self.generation += 1
            self.spin = np.nan if outcome == "nan" else self.spin - 0.01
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


class TestFrictionSpinRollRollout(unittest.TestCase):
    """The rollout's bookkeeping and every stop path, on a scripted scene (no solver)."""

    def run_script(self, script, max_time, angular=None):
        recipe, method = _inputs()
        scene = _FakeScene(script, recipe["dt_s"])
        if angular is not None:
            scene._angular = angular
        with mock.patch.object(friction_spin_roll, "SpinRollScene", return_value=scene):
            arrays, summary = friction_spin_roll.rollout(
                recipe, method, "spin_sphere", device="cpu", precision="fp32", use_cuda_graph=False, max_time=max_time
            )
        return scene.steps, arrays, summary

    def test_bookkeeping_and_the_clamped_last_step(self):
        steps, arrays, summary = self.run_script(["ok", "stopped", "ok"], max_time=0.0105)
        np.testing.assert_allclose(steps, [0.002] * 5 + [0.0005])
        self.assertIsNone(summary["error"])
        self.assertAlmostEqual(summary["reached_s"], 0.0105, places=12)
        self.assertEqual(summary["counts"], {"CONVERGED": 5, "STOPPED_ACCEPTED": 1})
        self.assertEqual(summary["stopped_steps"], [{"index": 1, "t": 0.004, "reason": "nonlinear_max_iterations"}])
        np.testing.assert_array_equal(arrays["status"], [0, 1, 0, 0, 0, 0])
        np.testing.assert_allclose(arrays["spin_rate"], 3.0 - 0.01 * np.arange(7))
        self.assertEqual(len(arrays["t"]), len(arrays["h"]) + 1)
        for name in ("downhill_m", "clearance_m"):
            self.assertEqual(len(arrays[name]), len(arrays["t"]))

    def test_settle_arrays_join_the_record(self):
        recipe, method = _inputs()
        scene = _FakeScene([], recipe["dt_s"])
        scene.settle = {
            "settle_status": np.zeros(3, dtype=np.int64),
            "settle_newton_iterations": np.ones(3, dtype=np.int64),
            "settle_clearance_m": np.array([-1e-5, -3e-5, -2e-5]),
        }
        scene.settle_generation = scene.generation = 3
        with mock.patch.object(friction_spin_roll, "SpinRollScene", return_value=scene):
            arrays, summary = friction_spin_roll.rollout(
                recipe, method, "spin_sphere", device="cpu", precision="fp32", use_cuda_graph=False, max_time=0.004
            )
        self.assertIsNone(summary["error"])
        self.assertEqual(summary["settle_steps"], 3)
        np.testing.assert_array_equal(arrays["settle_clearance_m"], [-1e-5, -3e-5, -2e-5])
        self.assertEqual(len(arrays["h"]), 2)

    def test_angular_diagnostics_follow_the_pairs(self):
        _, arrays, summary = self.run_script([], max_time=0.004)
        self.assertIsNone(summary["angular_pairs"])
        self.assertIn("no angular friction term", summary["angular_pairs_absent"])
        self.assertFalse(any(name.startswith("angular") for name in arrays))
        torques = np.arange(12.0).reshape(1, 2, 6)
        angular = SimpleNamespace(
            pair_shapes=_Array([[0, 1]]),
            pair_mu=_Array([[2e-4, 4e-4]]),
            load=_Array([0.98]),
            coherence=_Array([1.0]),
            pool=SimpleNamespace(candidates=SimpleNamespace(pairs=_Array(torques))),
        )
        _, arrays, summary = self.run_script([], max_time=0.004, angular=angular)
        self.assertEqual(summary["angular_pairs"], {"shapes": [[0, 1]], "mu": [[2e-4, 4e-4]]})
        self.assertNotIn("angular_pairs_absent", summary)
        np.testing.assert_array_equal(arrays["angular_load"], [[0.98], [0.98]])
        np.testing.assert_array_equal(arrays["angular_coherence"], [[1.0], [1.0]])
        np.testing.assert_array_equal(arrays["angular_torque"], np.stack([torques[:, :, 3:]] * 2))

    def test_each_stop_path_is_a_recorded_reason(self):
        for script, word in (
            (["ok", "rollback:line_search_exhausted"], "retries no rollback"),
            (["ok", "invalid"], "invalid publication"),
            (["ok", "nan"], "nonfinite"),
            (["ok", "raise"], "RuntimeError after 0.002000 s: solver exploded"),
        ):
            with self.subTest(word=word):
                _, arrays, summary = self.run_script(script, max_time=0.02)
                self.assertIn(word, summary["error"])
                self.assertEqual(len(arrays["t"]), 2)
        _, _, summary = self.run_script(["rollback:line_search_exhausted"], max_time=0.02)
        self.assertEqual(summary["rollbacks"], [{"t": 0.0, "h": 0.002, "reason": "line_search_exhausted"}])


class TestFrictionSpinRollRunnerRecord(unittest.TestCase):
    def records(self, case, end=None, *, spin=True):
        """Analytic per-step records of ``case`` up to ``end`` (default the case's): a constant deceleration to
        rest, or a rest."""
        recipe, _ = _inputs()
        spec, body = recipe["cases"][case], recipe["bodies"][recipe["cases"][case]["body"]]
        end = spec["end_s"] if end is None else end
        n = round(end / recipe["dt_s"])
        t = np.linspace(0.0, end, n + 1)
        rate = 9.81 * body["mass_kg"] * spec["mu_torsional_m"] / body["spin_inertia_kg_m2"]
        arrays = {
            "t": t,
            "spin_rate": np.maximum(spec["omega0_rad_per_s"] - rate * t, 0.0) if spin else np.zeros(n + 1),
            "downhill_m": np.zeros(n + 1),
            "clearance_m": np.full(n + 1, -1e-6),
            "h": np.diff(t),
            "status": np.zeros(n, dtype=np.int64),
            "newton_iterations": np.ones(n, dtype=np.int64),
            "linear_iterations": np.ones(n, dtype=np.int64),
            "line_search_iterations": np.zeros(n, dtype=np.int64),
            "regularization_retries": np.zeros(n, dtype=np.int64),
            "predictor_fallbacks": np.zeros(n, dtype=np.int64),
        }
        settle = round(recipe.get("settle_s", 0.0) / recipe["dt_s"])
        arrays.update(
            settle_status=np.zeros(settle, dtype=np.int64),
            settle_newton_iterations=np.ones(settle, dtype=np.int64),
            settle_clearance_m=np.full(settle, -2e-6),
        )
        summary = {
            "counts": {"CONVERGED": n, "STOPPED_ACCEPTED": 0},
            "stopped_steps": [],
            "rollbacks": [],
            "error": None,
            "reached_s": float(t[-1]),
            "settle_steps": settle,
        }
        return arrays, summary

    def run_main(self, tmp, case, arrays, summary, *extra):
        output = Path(tmp) / "run"
        argv = ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", case, "--output", str(output)]
        # A writable cache: Warp may initialize inside main when this test runs alone.
        scrubbed = {"WARP_CACHE_PATH": os.environ.get("WARP_CACHE_PATH", str(Path(tmp) / "cache"))}
        with (
            mock.patch.object(friction_spin_roll, "rollout", return_value=(arrays, summary)),
            mock.patch("builtins.print"),
            mock.patch.dict(os.environ, scrubbed, clear=True),
        ):
            code = friction_spin_roll.main([*argv, "--device", "cpu", *extra])
        return code, output

    def test_the_record_is_what_the_judge_reads(self):
        """The runner's manifest and arrays (rollout patched out) pass every record check but git status."""
        arrays, summary = self.records("spin_sphere")
        with tempfile.TemporaryDirectory() as tmp:
            code, output = self.run_main(tmp, "spin_sphere", arrays, summary)
            self.assertEqual(code, 0)
            manifest, loaded = friction_criteria.load_run(output)
        self.assertEqual(
            (manifest["tool"], manifest["scene"], manifest["status"]), ("friction_spin_roll", "E3", "COMPLETE")
        )
        problems = friction_criteria.record_problems(manifest)
        self.assertTrue(all("uncommitted" in p for p in problems), problems)
        recipe = json.loads(RECIPE.read_text())
        method = json.loads(METHOD.read_text())["scenes"]["E3"]
        metrics = friction_criteria.evaluate(manifest, loaded, recipe, method)
        self.assertTrue(metrics["steps"]["window_complete"], metrics["steps"]["window_problem"])
        # The analytic record reads back as the analytic deceleration.
        self.assertLess(metrics["e3"]["deceleration_relative_error"], 1e-9)
        self.assertAlmostEqual(metrics["e3"]["penetration_m"], 2e-6)  # the settle's deepest clearance
        self.assertEqual(manifest["configuration"]["mounts"], [])

    def test_a_stop_before_the_end_is_partial(self):
        arrays, summary = self.records("spin_sphere_off", 0.1, spin=False)
        with tempfile.TemporaryDirectory() as tmp:
            code, output = self.run_main(tmp, "spin_sphere_off", arrays, summary, "--max-time", "0.1")
            manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual((code, manifest["status"], manifest["configuration"]["max_time_s"]), (2, "PARTIAL", 0.1))

    def test_a_failed_rollout_or_scene_is_recorded_with_its_reason(self):
        summary = {"counts": {"CONVERGED": 0, "STOPPED_ACCEPTED": 0}, "stopped_steps": [], "rollbacks": []}
        summary.update(error="rolled back at 0.002000 s for line_search_exhausted", reached_s=0.0)
        arrays = {"t": np.zeros(1), "h": np.zeros(0), "status": np.zeros(0, dtype=np.int64)}
        with tempfile.TemporaryDirectory() as tmp:
            code, output = self.run_main(tmp, "roll", arrays, summary)
            manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual((code, manifest["status"]), (1, "FAILED"))
        self.assertIn("line_search_exhausted", manifest["error"])
        # A scene that cannot be built (the disc on CPU) leaves a record with the reason and no arrays.
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            argv = ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", "spin_disc", "--output", str(output)]
            with mock.patch("builtins.print"):
                code = friction_spin_roll.main([*argv, "--device", "cpu"])
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertFalse((output / "steps.npz").exists())
        self.assertEqual((code, manifest["status"], manifest["records"]), (1, "FAILED", None))
        self.assertIn("needs CUDA", manifest["error"])
        # A failed settle keeps its rows in the record; with no published time the judge sees no window.
        rows = {"settle_status": np.zeros(2, dtype=np.int64), "settle_newton_iterations": np.ones(2, dtype=np.int64)}
        rows["settle_clearance_m"] = np.array([-1e-5, -2e-5])
        failure = friction_spin_roll.SettleFailure("E3 case 'roll': settle step 2 is STOPPED_ACCEPTED", rows)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            argv = ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", "roll", "--output", str(output)]
            with mock.patch.object(friction_spin_roll, "rollout", side_effect=failure), mock.patch("builtins.print"):
                code = friction_spin_roll.main([*argv, "--device", "cpu"])
            manifest, loaded = friction_criteria.load_run(output)
        self.assertEqual((code, manifest["status"], manifest["records"]), (1, "FAILED", "steps.npz"))
        self.assertIn("settle step 2", manifest["error"])
        np.testing.assert_array_equal(loaded["settle_clearance_m"], [-1e-5, -2e-5])
        recipe = json.loads(RECIPE.read_text())
        self.assertFalse(friction_criteria.step_metrics(manifest, loaded, recipe)["window_complete"])

    def test_unknown_case_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "Case 'wobble'"):
            friction_spin_roll.main(
                ["--recipe", str(RECIPE), "--method", str(METHOD), "--case", "wobble", "--output", f"{tmp}/run"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
