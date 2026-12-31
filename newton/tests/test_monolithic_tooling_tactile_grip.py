# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Two fingers of the tactile layer that grip a block (P14 E3): the schedule, the record and every gate of the judge."""

import contextlib
import copy
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.monolithic_reference import render_tactile_layer, run_pr_e2e
from scripts.monolithic_reference import tactile_grip_criteria as G
from scripts.monolithic_reference import tactile_grip_scenes as scenes
from scripts.monolithic_reference import tactile_layer_criteria as C
from scripts.monolithic_reference.tactile_finger_criteria import rotation

RECIPE = run_pr_e2e.FIXTURES / "tactile_layer_e3_frozen_v1.json"
GATES = run_pr_e2e.FIXTURES / "tactile_layer_e3_gates_frozen_v1.json"
STEPS = 26


def small_recipe():
    """The committed recipe with pads of eight vertices a side and 26 steps; the block slides after five steps of pulling."""
    recipe = json.loads(RECIPE.read_text())
    recipe["pad"].update(cell_m=0.0072, layers=1)
    recipe["schedule"] = {"close_m": 2.7e-4, "lift_m": 1e-3, "pull_speed_m_s": 0.03, "pull_ke_n_m": 8000.0} | {
        "close_steps": 6, "hold_steps": 2, "lift_steps": 6, "rest_steps": 2, "pull_steps": 10,
    }  # fmt: skip
    recipe["solver"].update(linear_max_iterations=60, friction_velocity_scale=0.003)
    # Every other step: in the one of the first touch FP32 stops at its rounding floor, which grows with the area of a
    # cell and is some mN on cells this coarse.
    recipe["frame_stride"] = 2
    return recipe


class TestMonolithicTactileGrip(unittest.TestCase):
    """One small CPU run with friction and one without, judged as recorded and after edits of the record."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.recipe, cls.gates = small_recipe(), json.loads(GATES.read_text())
        (cls.folder / "recipe.json").write_text(json.dumps(cls.recipe))
        (cls.folder / "gates.json").write_text(json.dumps(cls.gates))
        case = {"id": "grip", "precision": "fp32", "steps": STEPS, "scene": "E3", "variant": "block"}
        case.update(recipe=str(cls.folder / "recipe.json"), gates_file=str(cls.folder / "gates.json"))
        cls.values = {
            name: run_pr_e2e._tactile_layer(case, cls.folder / name, "cpu", off)
            for name, off in (("on", {}), ("off", {"without": ["friction"]}))
        }
        cls.spec = cls.recipe["variants"]["block"]

    def load(self, name="on"):
        return C.load_run(self.folder / name)

    def judged(self, run, **limits):
        results, _, missing = C.evaluate_run(run, self.gates | limits, None)
        self.assertEqual(missing, {})
        return {key for key, gate in results.items() if not gate["pass"]}

    def test_block_is_held_until_the_pull_beats_friction(self):
        published, values, details = self.values["on"]
        self.assertEqual((published, details["missing"]), (STEPS, {}))
        self.assertEqual((values["hard_failures"], values["stopped_steps"]), (0, 0))
        self.assertEqual(set(G.GATES) - {"stopped"}, set(values) & set(G.GATES))
        self.assertEqual(self.judged(self.load()), set())
        lift, pull = details["levels"][1:]
        self.assertAlmostEqual(lift["raised_m"], self.recipe["schedule"]["lift_m"], delta=1e-4)
        self.assertGreater(pull["slid_m"], 5e-4)
        # The held block slides as slowly as the friction law lets it.
        self.assertAlmostEqual(lift["creep_m"], lift["creep_of_the_law_m"], delta=0.5 * lift["creep_m"])
        # Without friction the block stays on the table.
        self.assertEqual(self.judged(self.load("off")), {"weight", "creep", "onset", "slip"})
        self.assertLess(self.values["off"][2]["levels"][1]["raised_m"], 1e-6)

    def test_each_gate_fails_alone(self):
        def edited(array, index, value):
            array[index] += value

        # Frame k is step 2 k; the contact records start with frame 1.
        for expected, edit in (
            ({"readout", "drive"}, lambda r: edited(r.frames["wrench"], (10, 0, 2), 0.02)),
            ({"readout"}, lambda r: edited(r.frames["contact_force"], (10, 0, 2), 1e-3)),
            ({"readout", "reaction", "weight"}, lambda r: edited(r.samples[9]["right_field_force"], 1, 0.02)),
            ({"readout", "reaction"}, lambda r: edited(r.samples[2]["right_field_force"], 1, 0.02)),  # on the table
            ({"weight"}, lambda r: edited(r.frames["block_wrench"], (2, 2), 0.02)),
            ({"weight"}, lambda r: edited(r.frames["pull"], 10, 0.02)),
            ({"weight"}, lambda r: edited(r.frames["body_qd_before"], (10, 5, 1), 1e-3)),
            ({"weight"}, lambda r: edited(r.frames["body_qd_before"], (10, 5, 4), 1.0)),
            ({"drive"}, lambda r: edited(r.frames["joint_q"], (10, 0), 1e-6)),
            ({"drive"}, lambda r: edited(r.frames["joint_q"], (10, 3), 1e-6)),
            ({"drive"}, lambda r: edited(r.frames["joint_q"], (10, 4), 1e-4)),
            ({"drive"}, lambda r: edited(r.frames["joint_qd_before"], (10, 1), 1e-3)),
            ({"penetration"}, lambda r: edited(r.samples[9]["left_gap"], 0, -3.1e-5)),
            ({"bond"}, lambda r: r.steps[20].update(bond_deviation_m=1e-6)),
            ({"stopped"}, lambda r: r.steps[3].update(publication_status="STOPPED_ACCEPTED")),
            ({"onset"}, lambda r: [row.update(pull_n=0.9 * row["pull_n"]) for row in r.steps]),
            ({"onset"}, lambda r: [row.update(block_v=[0.0, 0.0, 0.0]) for row in r.steps]),
        ):
            run = self.load()
            edit(run)
            with self.subTest(expected=expected):
                self.assertEqual(self.judged(run), expected)
        for index, state in ((3, 1), (7, 1), (-1, 2)):  # the ends of the hold, the rest and the pull
            run = self.load()
            sample = run.samples[index]["right_field_contact_state"]
            self.assertEqual(set(sample), {state})
            sample[:] = 3 - state
            with self.subTest(index=index):
                self.assertEqual(self.judged(run), {"state"})
        run = self.load()
        run.samples[9]["right_field_position"] += 1e-6
        self.assertEqual(self.judged(run), {"geometry"})
        self.assertEqual(self.judged(self.load(), min_det_f=0.999), {"min_det_f"})
        self.assertEqual(self.judged(self.load(), creep=1e-7), {"creep"})
        # Less friction, and friction that does not point along the slip, on both pads at the end.
        turned = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(0.2), np.sin(0.2)], [0.0, -np.sin(0.2), np.cos(0.2)]])
        for change in (0.98 * np.eye(3), turned):
            run = self.load()
            for name, tip in zip(scenes.SIDES, (2, 4), strict=True):
                sample, turn = run.samples[-1], rotation(run.frames["body_q"][-1][tip][3:])
                before = sample[f"{name}_field_shear_traction"].astype(float)
                after = before @ turn.T @ change @ turn
                sample[f"{name}_field_shear_traction"] = after
                sample[f"{name}_field_captured"] += sample[f"{name}_field_area"][:, None] * (after - before) @ turn.T
            self.assertEqual(self.judged(run), {"slip"})

    def test_creep_is_the_way_over_the_pressed_face(self):
        """Neither the shear of a pad nor a common motion counts, but a turn of the block between the pads does."""
        points = np.array([[0.0, y, z] for y in (-1e-3, 1e-3) for z in (-1e-3, 1e-3)] + [[0.0, 0.0, 9e-3]])
        force = np.outer([1.0, 1.0, 1.0, 1.0, 0.1], [1.0, 0.0, 0.0])
        for lifted, block, turn, spin, expected in (
            (5e-3, 5e-3, 0.0, 0.0, 0.0),
            (5e-3, 5e-3, 0.1, 0.0, 0.0),
            (5e-3, 4.8e-3, 0.0, 0.0, 2e-4),
            (5e-3, 5e-3, 0.1, 0.01, 0.01 * np.sqrt(2) * 1e-3),
            (5e-3, 4.8e-3, 0.0, -0.01, 2e-4 + 0.01 * np.sqrt(2) * 1e-3),
        ):
            half, more = (np.array([np.sin(a / 2), 0.0, 0.0, np.cos(a / 2)]) for a in (turn, turn + spin))
            poses = np.array([[[0, 0, 0, 0, 0, 0, 1.0]], [[0, 0, block, *more]]])
            moved = points @ rotation(half).T + [0.0, 0.0, lifted]
            frames = {"x": np.stack([points, moved]), "contact_force": np.stack([force, force])}
            pad = SimpleNamespace(bonded=np.zeros(5, bool), run=SimpleNamespace(frames=frames))
            run = SimpleNamespace(topology={"block": np.array([0])}, frames={"body_q": poses})
            with self.subTest(turn=turn, spin=spin, expected=expected):
                self.assertAlmostEqual(G.crept(run, [pad], 0, 1), expected, delta=1e-4 * expected + 1e-15)
        frames["contact_force"] = np.zeros_like(frames["contact_force"])
        self.assertIsNone(G.crept(run, [pad], 0, 1))

    def test_record_problems_are_named(self):
        self.assertEqual(C.record_problems(self.load()), [])
        self.assertEqual(C.record_problems(self.load("off")), [])

        def sample(run):
            del run.samples[4]

        for edit, text in (
            (lambda r: r.steps[20].update(pull_n=0.0), "is not that of the spring"),
            (lambda r: r.steps[20].update(load_n=0.0), "pulling stage at another place"),
            (lambda r: r.frames["pull"].__setitem__(10, 1.0), "another pulling force than its step row"),
            (lambda r: r.frames["wrench"].__setitem__((5, 0, 0), np.nan), "non-finite"),
            (sample, "contact records for"),
        ):
            run = self.load()
            edit(run)
            with self.subTest(text):
                self.assertRegex("; ".join(C.record_problems(run)), text)

    def test_scene_and_options_are_those_of_the_recipe(self):
        run = self.load()
        features = run.manifest["features"]
        self.assertEqual(C.scene_problems(run.topology, self.recipe, self.spec, features), [])
        self.assertEqual(C.option_problems(run.manifest["solver_options"], self.recipe, self.spec, features), [])

        def changed(path, value):
            recipe = copy.deepcopy(self.recipe)
            entry = recipe
            for key in path[:-1]:
                entry = entry[key]
            entry[path[-1]] = value
            return recipe, recipe["variants"]["block"]

        for path, value, text in (
            (("steps_per_second",), 120, "dt"),
            (("start_gap_m",), 3e-5, "pad meshes"),
            (("pad", "poisson"), 0.45, "pad material"),
            (("pad", "density_kg_m3"), 1100.0, "pad mass"),
            (("finger", "hinge_height_m"), 0.021, "fingers and block"),
            (("finger", "carriage_mass_kg"), 0.2, "masses"),
            (("block", "mass_kg"), 0.11, "inertias"),
            (("finger", "lift_ke_n_m"), 1e4, "drive ke"),
            (("finger", "slide_kd_n_s_m"), 10.0, "drive kd"),
            (("finger", "link_half_height_m"), 0.003, "shapes"),
            (("table_half_extents_m",), [0.05, 0.05, 0.02], "shapes"),
        ):
            with self.subTest(path=path):
                found = C.scene_problems(run.topology, *changed(path, value), features)
                self.assertIn(("SCENE_MISMATCH", f"{text} differs from the recipe"), found)
        found = C.scene_problems(run.topology, self.recipe, self.spec, features | {"attachment": False})
        self.assertEqual(found, [("SCENE_MISMATCH", "bonded vertices differs from the recipe")])
        for path, value, text in (
            (("solver", "friction_velocity_scale"), 0.001, "friction_velocity_scale"),
            (("variants", "block", "friction_coefficient"), 0.4, "friction_coefficient"),
            (("variants", "block", "contact_stiffness_pa_m"), 2e10, "contact_stiffness"),
        ):
            found = C.option_problems(run.manifest["solver_options"], *changed(path, value), features)
            self.assertEqual([label for label, _ in found], ["FEATURE_MISMATCH"], path)
            self.assertIn(text, found[0][1])
        found = C.option_problems(
            run.manifest["solver_options"], self.recipe, self.spec, features | {"friction": False}
        )
        self.assertEqual(len(found), 2)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
    def rendered(self, run, name, *options):
        """The index of the images of ``run`` and the words written over them."""
        words = []

        def blank(topology, frames, chosen, view):
            return (np.zeros((8, 8, 3), dtype=np.uint8) for _ in chosen)

        def text(figure, x, y, string, **options):
            words.append(string)

        arguments = render_tactile_layer.parse_arguments([str(run), "--output", str(self.folder / name), *options])
        # The picture of the scene needs a display driver.
        with (
            mock.patch.object(render_tactile_layer, "pictures", blank),
            mock.patch("matplotlib.figure.Figure.text", text),
            mock.patch.object(render_tactile_layer.shutil, "which", return_value=None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return render_tactile_layer.render(arguments), words

    def test_a_run_can_be_rendered(self):
        """Each chosen stored step gives one image, in step order."""
        run = self.folder / "on"
        _, _, topology, frames, fields = render_tactile_layer.load(run)
        self.assertEqual(list(fields), ["left", "right"])
        model = render_tactile_layer.scene_model(topology)
        self.assertEqual((model.body_count, model.shape_count), (frames["body_q"].shape[1], 4))
        for name, field in fields.items():
            self.assertEqual(render_tactile_layer.face_axes(name, field), (0, [1, 2]))
        steps = frames["step"][[1, -1]].tolist()
        index, words = self.rendered(run, "images", "--steps", *map(str, reversed(steps)), "--fps", "5")
        self.assertEqual([image["step"] for image in index["images"]], steps)
        self.assertEqual((index["gif"]["frames"], index["mp4"]), (2, None))
        self.assertTrue(all((self.folder / "images" / image["file"]).is_file() for image in index["images"]))
        self.assertEqual(sum("(converged)" in word for word in words), 2)
        with self.assertRaisesRegex(ValueError, "Step 0 has no contact"):
            self.rendered(run, "none", "--steps", "0")
        self.assertFalse((self.folder / "none").exists())

    def test_images_say_what_is_wrong_with_a_run(self):
        run = self.folder / "marked"
        shutil.copytree(self.folder / "off", run)
        summary = json.loads((run / "summary.json").read_text())
        step = int(np.load(run / "frames.npz")["step"][-1])
        summary.update(status="FAILED", stopped_steps=[{"step": step, "reason": "nonlinear_stagnation"}])
        (run / "summary.json").write_text(json.dumps(summary))
        index, words = self.rendered(run, "marked-images", "--steps", str(step))
        self.assertEqual((index["status"], index["stopped_steps"]), ("FAILED", [step]))
        self.assertFalse(index["images"][0]["converged"])
        self.assertIn(f"step {step} (STOPPED)", words[0])
        for part in (
            "run FAILED",
            "without friction",
            "recipe recipe.json",
            "on cpu",
            "no graph",
            f"1 of {STEPS} steps",
        ):
            self.assertIn(part, words[1])

    def test_arrows_are_spread_over_the_pad(self):
        at = np.stack(np.meshgrid(np.linspace(-7, 7, 25), np.linspace(-7, 7, 25), indexing="ij"), -1).reshape(-1, 2)
        shown = render_tactile_layer.spread(at)
        self.assertEqual(len(shown), 144)
        self.assertEqual(len(np.unique((at[shown] + 7) // (14.001 / 12), axis=0)), 144)
        # Few points are all shown, and so is a single one.
        np.testing.assert_array_equal(render_tactile_layer.spread(at[[0, 300, 624]]), [0, 1, 2])
        np.testing.assert_array_equal(render_tactile_layer.spread(at[:1]), [0])

    def test_curves_tell_friction_from_pressure(self):
        """On a tilted face the pressure has a part along the pad, which is not friction."""
        normal = np.array([[0.6, 0.0, -0.8], [0.6, 0.0, -0.8]])
        field = {"area": np.array([1e-6, 3e-6]), "normal_traction": -1e5 * normal, "shear_traction": np.zeros((2, 3))}
        slipping = field | {"shear_traction": np.array([[0.0, 2e4, 0.0]] * 2)}
        pressed, rubbed = render_tactile_layer.sum_forces([field, slipping])
        np.testing.assert_allclose(pressed, [0.4, 0.4])
        np.testing.assert_allclose(rubbed, [0.0, 0.08], atol=1e-15)
        # Of the recorded runs, only the one with friction has any.
        for name, some in (("on", True), ("off", False)):
            for field in render_tactile_layer.load(self.folder / name)[-1].values():
                pressed, rubbed = render_tactile_layer.sum_forces(field)
                self.assertGreater(pressed.max(), 0.1)
                self.assertEqual(rubbed.max() > 0.01 * pressed.max(), some)
        with self.assertRaisesRegex(ValueError, "The left pad touched nothing"):
            render_tactile_layer.face_axes("left", [{"normal": np.zeros((0, 3))}])

    def test_verdict_needs_the_control(self):
        bound = mock.patch.object(C, "binding_problems", return_value=[])
        accepted = mock.patch.object(C, "acceptance_problems", return_value=[])
        with bound, accepted:
            found = C.evaluate("E3", [self.load()], self.folder / "gates.json", None, [self.load("off")])
            alone = C.evaluate("E3", [self.load()], self.folder / "gates.json", None)
        self.assertEqual((found["verdict"], found["refusals"], found["missing_gates"]), ("PASS_DIAGNOSTIC", [], {}))
        self.assertIn("tactile_grip_criteria.py", found["evaluator"]["sha256"])
        self.assertIn("no negative control without friction on block", alone["diagnostic_reasons"])

    def test_committed_gates_fit_the_committed_recipe(self):
        recipe = json.loads(RECIPE.read_text())
        self.assertEqual((recipe["scene"], set(self.gates)), ("E3", G.GATE_FIELDS))
        for control in self.gates["controls"]["E3"]:
            self.assertTrue(recipe["variants"][control["variant"]]["features"][control["without"]])
            self.assertLessEqual({control["gate"], *control["also"]}, set(G.GATES))
        # Friction holds the block with a margin, and the pull ends well beyond it.
        schedule, mu = recipe["schedule"], recipe["variants"]["block"]["friction_coefficient"]
        limit = 2 * mu * G.grip_force(recipe)
        self.assertGreater(limit, 4 * recipe["block"]["mass_kg"] * 9.81)
        dt = 1 / recipe["steps_per_second"]
        self.assertGreater(
            schedule["pull_ke_n_m"] * scenes.stage(schedule, scenes.planned_steps(schedule), dt), 2 * limit
        )

    def test_schedule(self):
        schedule = {"close_m": 2e-4, "lift_m": 4e-3, "pull_speed_m_s": 0.24, "pull_ke_n_m": 100.0}
        schedule |= {"close_steps": 2, "hold_steps": 1, "lift_steps": 4, "rest_steps": 1, "pull_steps": 2}
        self.assertEqual(scenes.phase_ends(schedule), [2, 3, 7, 8, 10])
        closed, height = np.array([scenes.targets(schedule, s) for s in (1, 2, 3, 5, 7, 10)]).T
        np.testing.assert_allclose(closed, [1e-4, 2e-4, 2e-4, 2e-4, 2e-4, 2e-4])
        np.testing.assert_allclose(height, [0.0, 0.0, 0.0, 2e-3, 4e-3, 4e-3], atol=1e-18)
        self.assertEqual([scenes.pull_force(schedule, s, 1 / 240, 0.0) for s in (8, 9, 10)], [0.0, 0.1, 0.2])
        self.assertAlmostEqual(scenes.pull_force(schedule, 10, 1 / 240, 0.005), -0.3)  # the spring pushes as well
        self.assertEqual(scenes.frame_steps(schedule, 5, 10), [0, 2, 3, 5, 7, 8, 10])
        for side in scenes.SIDES.values():
            turn = scenes.pad_turn(side)
            np.testing.assert_allclose(turn @ turn.T, np.eye(3))
            self.assertEqual(np.linalg.det(turn), 1.0)
            np.testing.assert_array_equal(turn @ [0, 0, 1], [side, 0, 0])


if __name__ == "__main__":
    unittest.main()
