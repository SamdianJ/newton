# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The driven finger of the tactile layer (P14 E2F): its schedule, its record and every gate of its judge."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.monolithic_reference import run_pr_e2e
from scripts.monolithic_reference import tactile_finger_criteria as F
from scripts.monolithic_reference import tactile_finger_scenes as scenes
from scripts.monolithic_reference import tactile_layer_criteria as C
from scripts.monolithic_reference.tet_stress_scenes import tet_volumes

RECIPE = run_pr_e2e.FIXTURES / "tactile_layer_e2f_frozen_v1.json"
GATES = run_pr_e2e.FIXTURES / "tactile_layer_e2f_gates_frozen_v1.json"


def small_recipe():
    """The committed recipe on 27 vertices and 26 steps; the finger slips after two steps of either way."""
    recipe = json.loads(RECIPE.read_text())
    recipe["pad"].update(cell_m=0.0072, layers=1)
    recipe["schedule"] = {"load_n": 5.0, "speed_m_s": 0.03} | {
        "ramp_steps": 3, "hold_steps": 7, "forth_steps": 6, "back_steps": 10,
    }  # fmt: skip
    recipe["solver"].update(linear_max_iterations=60, friction_velocity_scale=0.003)
    recipe["frame_stride"] = 1
    return recipe


class TestMonolithicTactileFinger(unittest.TestCase):
    """One small CPU run with the bond and one without, judged as recorded and after edits of the record."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.recipe = small_recipe()
        cls.gates = json.loads(GATES.read_text())
        (cls.folder / "recipe.json").write_text(json.dumps(cls.recipe))
        (cls.folder / "gates.json").write_text(json.dumps(cls.gates))
        case = {"id": "finger", "precision": "fp32", "steps": 26, "scene": "E2F", "variant": "block"}
        case.update(recipe=str(cls.folder / "recipe.json"), gates_file=str(cls.folder / "gates.json"))
        cls.case, cls.values = case, {}
        for name, off in (("on", {}), ("off", {"without": ["attachment"]})):
            cls.values[name] = run_pr_e2e._tactile_layer(case, cls.folder / name, "cpu", off)
        cls.spec = cls.recipe["variants"]["block"]

    def load(self, name="on", **edits):
        """The run ``name`` with every named array of its frames changed by a function."""
        run = C.load_run(self.folder / name)
        for key, edit in edits.items():
            edit(run.frames[key])
        return run

    def judged(self, run, **limits):
        results, _, missing = C.evaluate_run(run, self.gates | limits, None)
        self.assertEqual(missing, {})
        return {key for key, gate in results.items() if not gate["pass"]}

    def test_finger_passes_and_its_control_only_lies_there(self):
        published, values, details = self.values["on"]
        self.assertEqual((published, details["missing"]), (26, {}))
        self.assertEqual((values["hard_failures"], values["stopped_steps"]), (0, 0))
        self.assertEqual(set(F.GATES) - {"stopped"}, set(values) & set(F.GATES))
        self.assertEqual(self.judged(self.load()), set())
        # Friction alone holds a loose pad: it leaves its place on the link, and the joints get no wrench.
        self.assertEqual(self.judged(self.load("off")) - {"slip"}, {"bond", "drive"})
        self.assertGreater(self.values["off"][1]["bond"], 100)
        with self.assertRaisesRegex(ValueError, "26"):
            run_pr_e2e._tactile_layer({**self.case, "steps": 25}, self.folder / "short", "cpu", {})

    def test_each_gate_fails_alone(self):
        def at(index, value):
            def edit(array):
                array[index] += value

            return edit

        bonded = scenes.pad_mesh(self.recipe["pad"]).bonded
        for expected, edits in (
            ({"readout", "drive"}, {"wrench": at((20, 2), 0.01)}),  # one frame per step
            ({"readout"}, {"contact_force": at((20, np.flatnonzero(~bonded)[0], 2), 1e-4)}),
            ({"readout", "elastic"}, {"contact_force": at((20, np.flatnonzero(bonded)[0], 2), 0.01)}),
            ({"reaction", "elastic"}, {"xd_before": at((20, slice(None), 0), 0.05)}),
            ({"elastic", "geometry"}, {"x": at((20, ~bonded, 2), 2e-7)}),
            ({"drive"}, {"joint_q": at((20, 2), 1e-4)}),
            ({"drive"}, {"joint_q": at((20, 0), 1e-6)}),
            ({"drive"}, {"joint_qd_before": at((20, 1), 1e-3)}),
            ({"bond", "readout", "geometry"}, {"body_q": at((20, 2, 0), 1e-6)}),
        ):
            with self.subTest(expected=expected, edited=list(edits)):
                self.assertEqual(self.judged(self.load(**edits)), expected)
        for expected, name, size in (
            ({"readout", "reaction"}, "field_force", 0.01),
            ({"readout", "reaction"}, "field_moment", 1e-4),
            ({"readout", "reaction", "elastic"}, "field_bond_force", 0.1),
            ({"readout", "reaction", "elastic"}, "field_bond_moment", 1e-4),
        ):
            run = self.load()
            run.samples[19][name][1] += size
            with self.subTest(field=name):
                self.assertEqual(self.judged(run), expected)
        run = self.load()
        run.samples[19]["field_normal_traction"][0] *= 1.01
        self.assertEqual(self.judged(run), {"readout"})
        # The forces do not show these.
        run = self.load()
        share = run.samples[19]["field_normal_traction"] * 0.1
        run.samples[19]["field_normal_traction"] -= share
        run.samples[19]["field_shear_traction"] += share
        self.assertEqual(self.judged(run), {"readout"})
        for name, edit in (
            ("position", lambda v: v + 1e-6),
            ("displacement", lambda v: v * 1.01),
            ("normal", lambda v: -v),
            ("corners", lambda v: v[:, [0, 2, 1]]),
            ("corners", lambda v: v[:, [1, 2, 0]]),
        ):
            run = self.load()
            run.samples[19][f"field_{name}"] = edit(run.samples[19][f"field_{name}"])
            with self.subTest(field=name):
                self.assertEqual(self.judged(run), {"geometry"})
        run = self.load()
        run.samples[19]["field_area"] *= 2.0
        for name in ("normal", "shear"):
            run.samples[19][f"field_{name}_traction"] *= 0.5
        self.assertEqual(self.judged(run), {"geometry"})
        for end, state in ((9, F.STICKS), (15, F.SLIDES), (25, F.SLIDES)):  # the hold and the two ways
            run = self.load()
            self.assertEqual(set(run.samples[end]["field_contact_state"]), {state})
            run.samples[end]["field_contact_state"][:] = F.STICKS + F.SLIDES - state
            with self.subTest(end=end):
                self.assertEqual(self.judged(run), {"state"})
        # Less friction, friction along the motion, and friction turned by 30 degrees without a change of size.
        turned = np.array([[np.cos(np.pi / 6), 0.5, 0.0], [-0.5, np.cos(np.pi / 6), 0.0], [0.0, 0.0, 1.0]])
        for end in (15, 25):  # contact records start with step 1
            for edit in (lambda f: f * [0.98, 0.98, 1.0], lambda f: f * [-1.0, 1.0, 1.0], lambda f: f @ turned):
                run = self.load()
                sample, turn = run.samples[end], F.rotation(run.frames["body_q"][end + 1][2][3:])
                before = sample["field_shear_traction"].astype(float)
                after = edit(before @ turn.T) @ turn
                sample["field_shear_traction"] = after
                with self.subTest(end=end):
                    self.assertEqual(self.judged(run), {"readout", "slip"})
                    sample["field_captured"] += sample["field_area"][:, None] * (after - before) @ turn.T
                    self.assertEqual(self.judged(run), {"slip"})
        self.assertEqual(self.judged(self.load(), min_det_f=0.99), {"min_det_f"})
        run = self.load()
        run.samples[20]["gap"][0] = -3.1e-5  # 1.03 % of the pad's thickness
        self.assertEqual(self.judged(run), {"penetration"})
        self.assertEqual(self.judged(self.load(), midplane=1e-4), {"midplane"})
        run = self.load()
        self.assertLess(run.steps[20]["bond_deviation_m"], 5e-8)
        run.steps[20]["bond_deviation_m"] = 1e-6  # the frames only hold the vertices after they were put back
        self.assertEqual(self.judged(run), {"bond"})
        run = self.load()
        run.steps[3]["publication_status"] = "STOPPED_ACCEPTED"
        self.assertEqual(self.judged(run), {"stopped"})

    def test_a_field_without_a_number_fails(self):
        """The binding refuses such a record; the gates do not pass it either."""
        for name in ("force", "moment", "bond_force", "bond_moment", "position", "displacement", "normal", "area"):
            run = self.load()
            run.samples[25][f"field_{name}"] = np.full_like(run.samples[25][f"field_{name}"], np.nan)
            with self.subTest(field=name), np.errstate(invalid="ignore"):
                self.assertTrue(self.judged(run) & {"readout", "geometry"})

    def test_surface_of_the_pad(self):
        built = scenes.pad_mesh(self.recipe["pad"])
        faces, x = F.surface_faces(built.tets), built.points
        outward = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
        size = 0.0144**2 * 2 + 4 * 0.0144 * self.recipe["pad"]["thickness_m"]
        self.assertAlmostEqual(np.linalg.norm(outward, axis=1).sum() / 2, size, places=12)
        self.assertTrue(((x[faces].mean(1) - x.mean(0)) * outward).sum(1).min() > 0)

    def test_rim_of_the_pad_is_told_apart(self):
        run = self.load()
        finger, k = F.Finger(run, C.Gel(run.topology, False), self.spec), len(run.samples)
        rest, sample = run.topology["rest_positions"], run.samples[-1]
        half = np.abs(rest[:, :2]).max(0)
        for axis in range(2):
            for column, sign in ((axis, 1), (axis + 2, -1)):
                np.testing.assert_array_equal(finger.walls[:, column], np.isclose(sign * rest[:, axis], half[axis]))
        field, corners = finger.field(k), sample["field_corners"]
        size = np.linalg.norm(field.normal, axis=1)
        found = finger.rim(k, field)
        self.assertEqual((found["side_points"], found["side_share"]), (0, 0.0))
        levels = C.evaluate_run(run, self.gates, None)[1]
        self.assertEqual({key: levels[-1][key] for key in found}, found)
        # One point on a wall, and one vertex that belongs to a wall.
        wall = np.flatnonzero(finger.walls[:, 0])[:3]
        finger.walls[:] = False
        self.assertEqual(finger.rim(k, field)["rim_share"], 0.0)
        finger.walls[wall, 0] = True
        sample["field_corners"] = np.where(corners == wall[0], corners.max(), corners)
        sample["field_corners"][3] = wall
        near = np.isin(sample["field_corners"], wall).any(1)
        found = finger.rim(k, field)
        self.assertEqual(found["side_points"], 1)
        self.assertAlmostEqual(found["side_share"], size[3] / size.sum(), places=12)
        self.assertAlmostEqual(found["rim_share"], size[near].sum() / size.sum(), places=12)
        points = (
            sample["field_position"] @ F.rotation(run.frames["body_q"][-1][2][3:]).T + run.frames["body_q"][-1][2][:3]
        )
        at = [
            int(np.argmin(np.linalg.norm(sample["point"] - points[j], axis=1))) for j in (3, np.flatnonzero(~near)[0])
        ]
        sample["gap"][at[0]] = -3e-4
        self.assertLess(finger.rim(k, field)["penetration_inside"], 0.05)
        sample["gap"][at[1]] = -3e-4
        self.assertAlmostEqual(finger.rim(k, field)["penetration_inside"], 3e-4 / finger.thickness, places=6)

    def test_a_phase_without_contact_fails(self):
        """A pad that touches nothing at the end of the hold fails; the report on its rim does not stop the judge."""
        run = self.load()
        sample, count = run.samples[9], len(run.samples[9]["gap"])
        triangles = len(sample["field_area"])
        for name, value in sample.items():
            if np.ndim(value) and len(value) == (triangles if name.startswith("field_") else count):
                sample[name] = value[:0]
        self.assertIn("state", self.judged(run))
        levels = C.evaluate_run(run, self.gates, None)[1]
        hold = next(level for level in levels if level.get("phase") == "hold")
        self.assertEqual((hold["rim_share"], hold["side_points"], hold["penetration_inside"]), (0.0, 0, 0.0))

    def test_sticking_is_the_way_the_face_does_not_follow(self):
        run, free = self.load(), np.array([True, True, True, False])
        run.frames = {"x": np.zeros((5, 4, 3)), "contact_force": np.zeros((5, 4, 3))}
        run.frames["contact_force"][:, :, 2] = [1.0, 0.6, 0.4, 5.0]  # the third is hardly pressed, the last not free
        run.frames["joint_q"] = np.outer(np.arange(5) * 1e-4, [1.0, 0.0, 0.0])
        for face, expected in (
            ([0.0, 0.1, 0.3, 1.3, 2.3], 2 / 1.7),  # sticks on two of four parts and is sheared by 1.7 of them
            ([0.0, 1.0, 2.0, 3.0, 4.0], 0.0),  # slides from the start
            ([0.0, 0.5, 1.0, 1.5, 2.0], 0.0),  # drags behind without ever sticking
            ([0.0, -1.0, 0.0, 1.0, 2.0], 0.0),  # slides back and forth again: in place only at the ends of the two
            ([0.0, -0.5, -1.0, -1.5, -2.0], 0.0),  # slides backwards
        ):
            run.frames["x"][:, :2, 0] = np.array(face)[:, None] * 1e-4
            run.frames["x"][:, 2:, 0] = 1.0
            with self.subTest(face=face):
                self.assertAlmostEqual(F.sticking(run, 0, 4, free), expected, places=9)
        self.assertEqual(self.judged(self.load(), stick=10.0), {"stick"})

    def test_friction_against_the_drag(self):
        """On a bar every sample is judged across its own normal, on a block along the drag."""
        angle, load = np.radians([-20.0, 5.0, 31.0]), np.array([2.0, 1.0, 1.5])[:, None]
        normal = np.stack([np.sin(angle), 0 * angle, np.cos(angle)], 1)
        ahead = np.stack([np.cos(angle), 0 * angle, -np.sin(angle)], 1)
        for turn in (0.0, 0.3):
            way = np.cos(turn) * ahead + [0.0, np.sin(turn), 0.0]
            for signs, expected in (((-1, -1, -1), 1.0), ((-1, -1, 1), 1.5 / 4.5), ((1, 1, 1), -1.0)):
                force = 0.5 * load * np.array(signs)[:, None] * way
                # The link above a loose pad does not count.
                field = SimpleNamespace(
                    normal=np.r_[load * normal, [[0.0, 0.0, -9.0]]],
                    friction=np.r_[force, [[5.0, 0.0, 0.0]]],
                    state=np.array([2, 1, 2, 2]),
                )
                for sign in (1.0, -1.0):
                    with self.subTest(turn=turn, signs=signs, sign=sign):
                        tangential, total, against, sliding = F.friction(field, sign)
                        self.assertAlmostEqual(sliding, 3.5 / 4.5, places=12)
                        self.assertAlmostEqual(tangential / total, 0.5, places=12)
                        self.assertAlmostEqual(against, sign * expected * np.cos(turn), places=9)

    def test_samples_lie_on_the_pressed_face(self):
        for name in ("on", "off"):
            run = self.load(name)
            sample, x = run.samples[-1], run.frames["x"][-1]
            self.assertGreater(len(sample["point"]), 0)
            np.testing.assert_allclose(sample["point"][:, 2], sample["gap"], atol=1e-8)
            np.testing.assert_array_less(np.abs(sample["point"][:, :2]).max(0), np.abs(x[:, :2]).max(0))
            # The same points in the surface field: in the frame of the link, or of the world for a loose pad, which the
            # link touches as well.
            self.assertEqual(sample["field_body"], 2 if name == "on" else -1)
            pose = run.frames["body_q"][-1][2] if name == "on" else np.array([0, 0, 0, 0, 0, 0, 1.0])
            points = pose[:3] + sample["field_position"] @ F.rotation(pose[3:]).T
            points = points[points[:, 2] < 1e-3]
            np.testing.assert_allclose(points, sample["point"], atol=1e-8)

    def test_elastic_balance_allows_what_the_bond_moved(self):
        """No move of the bonded vertices by up to the reported size changes their elastic wrench by more than the
        resolution, on the pads of E2 as on that of E2F, and it is no wider than it has to be."""
        rng, seen = np.random.default_rng(3), 0
        for scene in scenes.SCENES:
            recipe = json.loads((run_pr_e2e.FIXTURES / f"tactile_layer_{scene.lower()}_frozen_v1.json").read_text())
            for variant in ("block",) if scene == "E2F" else ("finger-block", "thumb-block"):
                pad = scenes.pad_of(recipe, recipe["variants"][variant])
                if not (scenes.ROOT / pad.get("mesh", ".")).exists():
                    continue
                with self.subTest(variant=variant):
                    seen += 1
                    self.check_resolution(recipe, variant, pad, rng)
        self.assertGreater(seen, 0)

    def check_resolution(self, recipe, variant, pad, rng):
        built = scenes.pad_mesh(pad)
        mu, lam = scenes.lame(float(pad["young_pa"]), float(pad["poisson"]))
        count, top = len(built.tets), scenes.hinge_height(recipe["finger"], built)
        pose = np.tile([0.0, 0.0, top, 0.0, 0.0, 0.0, 1.0], (1, 1))
        topology = {"rest_positions": built.points, "tet_indices": built.tets, "fixed": built.bonded}
        topology |= {"tet_mu": np.full(count, mu), "tet_lambda": np.full(count, lam), "body_q": pose}
        topology |= {"dt": np.array([1 / 240]), "tip": np.array([0])}
        run, x = self.load(), built.points * [1.0, 1.0, 0.97]
        run.manifest["recipe"], run.topology = recipe, topology
        run.frames = {"x": x[None], "body_q": pose[None]}
        finger = F.Finger(run, C.Gel(topology, True), recipe["variants"][variant])
        size = 1.0e-8
        force, moment = finger.resolution(0, size)
        arm = x[built.bonded] - pose[0, :3]

        def wrench(moved):
            pull = finger.gel.forces(moved)[built.bonded]
            return np.concatenate([pull.sum(0), np.cross(arm, pull).sum(0)])

        rest, worst = wrench(x), np.zeros(2)
        ways = [np.broadcast_to(way, arm.shape) for way in ([0, 0, 1], [1, 0, 1], [1, 1, 1], [1, -1, 1])]
        ways += [
            rng.choice([-1.0, 1.0], arm.shape),
            np.sign(np.cross([0, 1, 0], arm)),
            np.sign(np.cross([1, 0, 0], arm)),
        ]
        for way in ways:
            moved = x.copy()
            moved[built.bonded] += size * way
            change = wrench(moved) - rest
            worst = np.maximum(worst, [np.linalg.norm(change[:3]) / force, np.linalg.norm(change[3:]) / moment])
        self.assertLess(worst.max(), 1 + 1e-3)
        self.assertGreater(worst.min(), 0.4)
        # A gate of a fixed share would have to be this wide, or fail a sound run.
        load, wide = float(recipe["schedule"]["load_n"]), float(built.half.max())
        self.assertLess(max(force / load, moment / (load * wide)), 0.05)

    def test_unfinished_way_is_missing(self):
        run = self.load()
        run.frames = {key: value[:20] for key, value in run.frames.items()}
        _, _, missing = C.evaluate_run(run, self.gates, None)
        self.assertEqual(set(missing), {"back"})
        run = self.load()
        del run.steps[7]["bond_deviation_m"]
        results, _, missing = C.evaluate_run(run, self.gates, None)
        self.assertEqual((set(missing), results["bond"]["pass"]), ({"bond", "elastic"}, True))
        # The pr case drops both values: a gate without one fails.
        with mock.patch.object(C, "evaluate_run", return_value=(results, [], missing)):
            _, values, details = run_pr_e2e._tactile_layer(self.case, self.folder / "again", "cpu", {})
        self.assertEqual((set(F.GATES) - {"stopped", *values}, details["missing"]), ({"bond", "elastic"}, missing))

    def test_record_problems_are_named(self):
        self.assertEqual(C.record_problems(self.load()), [])

        def frames(run):
            run.frames = {key: np.delete(value, 5, axis=0) for key, value in run.frames.items()}
            del run.samples[4]

        def samples(run):
            del run.samples[4]

        def pulling(run):
            run.samples[4]["normal_force"][0] = -1.0

        def unbalanced(run):
            run.samples[4]["force"][0] += 0.1

        def load(run):
            run.steps[4]["load_n"] += 0.1

        def start(run):
            run.frames["joint_q"][0, 1] = 1e-6

        def shape(run):
            run.frames["x"][0, 0, 0] += 1e-6

        def nonfinite(run):
            run.frames["wrench"][5, 0] = np.nan

        def unread(run):
            run.samples[4]["field_moment"][1] = np.nan

        def precision(run):
            run.frames["x"] = run.frames["x"].astype(float)

        for edit, text in (
            (frames, "the stride gives"),
            (samples, "contact records for"),
            (pulling, "pulling normal force"),
            (unbalanced, "do not add up"),
            (load, "another load"),
            (start, "does not start at rest at its Model position"),
            (shape, "the pad does not start at rest"),
            (nonfinite, "a frame has a non-finite value"),
            (unread, "step 5 has a non-finite field_moment"),
            (precision, "float64 positions"),
        ):
            with self.subTest(edit=edit.__name__):
                run = self.load()
                edit(run)
                self.assertRegex("; ".join(C.record_problems(run)), text)

    def test_scene_and_options_are_those_of_the_recipe(self):
        run = self.load()
        features = run.manifest["features"]
        self.assertEqual(C.scene_problems(run.topology, self.recipe, self.spec, features), [])
        self.assertEqual(C.option_problems(run.manifest["solver_options"], self.recipe, self.spec, features), [])
        for path, value, text in (
            (("steps_per_second",), 120, "dt"),
            (("start_gap_m",), 3e-5, "start gap"),
            (("pad", "thickness_m"), 0.0031, "pad mesh"),
            (("pad", "young_pa"), 6e5, "pad material"),
            (("pad", "density_kg_m3"), 1100.0, "pad mass"),
            (("finger", "hinge_height_m"), 0.021, "finger"),
            (("finger", "link_mass_kg"), 0.06, "link masses"),
            (("finger", "link_inertia_kg_m2"), 2e-5, "link inertia"),
            (("finger", "slide_ke_n_m"), 1e4, "drive ke"),
            (("finger", "hinge_kd_n_m_s"), 0.1, "drive kd"),
            (("variants", "block", "object", "half_extents_m"), [0.02, 0.01, 0.006], "object"),
        ):
            with self.subTest(path=path):
                recipe = copy.deepcopy(self.recipe)
                entry = recipe
                for key in path[:-1]:
                    entry = entry[key]
                entry[path[-1]] = value
                found = C.scene_problems(run.topology, recipe, recipe["variants"]["block"], features)
                self.assertIn(("SCENE_MISMATCH", f"{text} differs from the recipe"), found)
        for name, other in (("on", False), ("off", True)):
            found = C.scene_problems(self.load(name).topology, self.recipe, self.spec, features | {"attachment": other})
            self.assertEqual(found, [("SCENE_MISMATCH", "bonded vertices differs from the recipe")])
        for path, value, text in (
            (("solver", "friction_velocity_scale"), 0.001, "friction_velocity_scale"),
            (("variants", "block", "friction_coefficient"), 0.4, "friction_coefficient"),
            (("variants", "block", "contact_stiffness_pa_m"), 2e10, "contact_stiffness"),
        ):
            recipe = copy.deepcopy(self.recipe)
            entry = recipe
            for key in path[:-1]:
                entry = entry[key]
            entry[path[-1]] = value
            found = C.option_problems(run.manifest["solver_options"], recipe, recipe["variants"]["block"], features)
            self.assertEqual([label for label, _ in found], ["FEATURE_MISMATCH"], path)
            self.assertIn(text, found[0][1])

    def evaluate(self, control, gates="gates.json"):
        """The whole judge on the uncommitted small recipe: what binds a run to a commit is tested with the presses."""
        bound = mock.patch.object(C, "binding_problems", return_value=[])
        accepted = mock.patch.object(C, "acceptance_problems", return_value=[])
        with bound, accepted:
            return C.evaluate("E2F", [self.load()], self.folder / gates, None, control)

    def test_verdict_needs_a_control_that_fails(self):
        found = self.evaluate([self.load("off")])
        self.assertEqual((found["verdict"], found["refusals"], found["missing_gates"]), ("PASS_DIAGNOSTIC", [], {}))
        self.assertIsNone(found["reference_file"])
        self.assertIn("tactile_finger_criteria.py", found["evaluator"]["sha256"])
        self.assertTrue(any("canonical" in reason for reason in found["diagnostic_reasons"]))
        found = self.evaluate([])
        self.assertIn("no negative control without attachment on block", found["diagnostic_reasons"])
        passing = self.load()
        passing.manifest["arguments"]["without"] = ["attachment"]
        self.assertEqual(self.evaluate([passing])["refusal"], "CONTROL_PASSES")
        (self.folder / "strict.json").write_text(json.dumps(self.gates | {"slip": 1e-9}))
        found = self.evaluate([self.load("off")], "strict.json")
        self.assertEqual(found["verdict"], "FAIL")
        self.assertFalse(found["gates"]["block/slip"]["pass"])

    def test_control_may_stop_once_it_has_failed(self):
        def stopping(run, *steps):
            run.manifest["arguments"]["without"] = ["attachment"]
            for step in steps:
                run.steps[step - 1]["publication_status"] = "STOPPED_ACCEPTED"
            run.summary["publication_counts"].update(CONVERGED=26 - len(steps), STOPPED_ACCEPTED=len(steps))
            run.summary["stopped_steps"] = [{"step": s, "reason": "nonlinear_max_iterations"} for s in steps]
            return run

        found = self.evaluate([stopping(self.load("off"), 20)], self.also("stopped", listed=False))
        self.assertEqual(found["refusal"], "BROKEN_CONTROL")
        self.assertIn("stopped fails as well", found["refusals"][0]["detail"])
        listed = self.also("stopped", "readout", "geometry")
        found = self.evaluate([stopping(self.load("off"), 20)], listed)
        self.assertEqual((found["verdict"], found["refusals"]), ("PASS_DIAGNOSTIC", []))
        self.assertFalse(found["controls"][0]["gates"]["stopped"]["pass"])
        self.assertEqual(found["controls"][0]["stopped"]["steps"], [20])
        self.assertGreater(found["controls"][0]["stopped"]["before"]["value"], 100)
        found = self.evaluate([stopping(self.load("off"), 20, 21)], listed)
        self.assertEqual(found["refusal"], "BROKEN_CONTROL")
        self.assertIn("2 of 26 steps stopped", found["refusals"][0]["detail"])
        with mock.patch.object(C, "MOST_STOPPED", 0.1):  # 2.6 steps
            self.assertIsNone(self.evaluate([stopping(self.load("off"), 20, 21)], listed)["refusal"])
            found = self.evaluate([stopping(self.load("off"), 20, 21, 22)], listed)
            self.assertIn("3 of 26 steps stopped", found["refusals"][0]["detail"])
        self.assertEqual(self.evaluate([stopping(self.load("off"), 1)], listed)["refusal"], "BROKEN_CONTROL")

        def moved(body_q):
            body_q[20, 2, 0] += 1e-6

        # The pad leaves the link in step 20: a stop in that step or before it may be the reason.
        for step, refusal in ((19, "BROKEN_CONTROL"), (20, "BROKEN_CONTROL"), (21, None)):
            with self.subTest(step=step):
                found = self.evaluate([stopping(self.load(body_q=moved), step)], listed)
                self.assertEqual(found["refusal"], refusal)
                if refusal:
                    self.assertIn(f"bond does not fail before step {step}", found["refusals"][0]["detail"])

    def also(self, *names, listed=True):
        """A gates file whose control may fail the gates ``names`` as well, or may not."""
        gates = copy.deepcopy(self.gates)
        control = gates["controls"]["E2F"][0]
        control["also"] = sorted(set(control["also"]) - set(names)) + (list(names) if listed else [])
        path = f"also-{listed}-{'-'.join(names)}.json"
        (self.folder / path).write_text(json.dumps(gates))
        return path

    def test_only_a_press_has_a_reference(self):
        with self.assertRaisesRegex(ValueError, "without a reference"):
            C.evaluate("E2F", [self.load()], self.folder / "gates.json", self.folder / "gates.json")
        with self.assertRaisesRegex(ValueError, "against a reference"):
            C.evaluate("E1", [self.load()], self.folder / "gates.json", None)
        # The holds of a press are judged as a whole, so its control may not stop.
        control = {"variant": "nu049", "without": "volume_average", "gate": "stopped", "also": ["stopped"]}
        (self.folder / "stop.json").write_text(json.dumps({"controls": {"E1": [control]}}))
        with self.assertRaisesRegex(ValueError, "control of the press E1 must not stop"):
            C.evaluate("E1", [self.load()], self.folder / "stop.json", self.folder / "gates.json")
        (self.folder / "press.json").write_text(json.dumps(self.gates | {"side_share": 0.1}))
        with self.assertRaisesRegex(ValueError, "side_share"):
            C.evaluate("E2F", [self.load()], self.folder / "press.json", None)

    def test_committed_gates_fit_the_committed_recipe(self):
        for scene in scenes.SCENES:
            recipe, gates = (
                json.loads((run_pr_e2e.FIXTURES / f"tactile_layer_{scene.lower()}{part}_frozen_v1.json").read_text())
                for part in ("", "_gates")
            )
            self.assertEqual(recipe["scene"], scene)
            self.assertEqual(set(gates), F.GATE_FIELDS)
            self.assertTrue(gates["controls"][scene])
            for control in gates["controls"][scene]:
                self.assertTrue(recipe["variants"][control["variant"]]["features"][control["without"]])
                self.assertLessEqual({control["gate"], *control["also"]}, set(F.GATES))

    def test_schedule_and_pad(self):
        schedule = {
            "load_n": 4.0,
            "speed_m_s": 0.24,
            "ramp_steps": 2,
            "hold_steps": 1,
            "forth_steps": 3,
            "back_steps": 5,
        }
        self.assertEqual(scenes.phase_ends(schedule), [2, 3, 6, 11])
        self.assertEqual([scenes.scheduled_load(schedule, s) for s in (1, 2, 3, 11)], [2.0, 4.0, 4.0, 4.0])
        slides = [scenes.scheduled_slide(schedule, s, 1 / 240) for s in range(12)]
        np.testing.assert_allclose(slides, np.array([0, 0, 0, 0, 1, 2, 3, 2, 1, 0, -1, -2]) * 1e-3, atol=1e-15)
        self.assertEqual(scenes.frame_steps(schedule, 4, 11), [0, 2, 3, 4, 6, 8, 11])
        self.assertEqual(scenes.frame_steps(schedule, 4, 5), [0, 2, 3, 4, 5])
        pad = self.recipe["pad"]
        built = scenes.pad_mesh(pad)
        points, tets, bonded = built.points, built.tets, built.bonded
        volumes = tet_volumes(points, tets)
        self.assertGreater(volumes.min(), 0)
        self.assertAlmostEqual(volumes.sum(), 0.0144**2 * pad["thickness_m"], places=15)
        np.testing.assert_array_equal(np.unique(points[bonded, 2]), [pad["thickness_m"]])
        self.assertEqual(points[:, 2].min(), 0.0)

    def test_refuses_a_pad_from_another_mesh(self):
        """One changed byte of the mesh and no pad is built: the run and the judge both make it with ``pad_mesh``."""
        recipe = json.loads((run_pr_e2e.FIXTURES / "tactile_layer_e2_frozen_v1.json").read_text())
        corners = np.arange(18, dtype="<f4").reshape(2, 3, 3)
        facets = b"".join(bytes(12) + triangle.tobytes() + bytes(2) for triangle in corners)
        data = bytearray(bytes(80) + len(corners).to_bytes(4, "little") + facets)
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(scenes, "ROOT", Path(folder)):
            path = Path(folder) / "tip.stl"
            path.write_bytes(data)
            np.testing.assert_array_equal(scenes.surface_mesh("tip.stl", digest), corners)
            data[-1] ^= 1
            path.write_bytes(data)
            for variant in recipe["variants"].values():
                pad = {**recipe["pad"], **variant.get("pad", {}), "mesh": "tip.stl", "mesh_sha256": digest}
                with self.assertRaisesRegex(ValueError, "tip.stl is not the mesh of the recipe"):
                    scenes.pad_mesh(pad)


if __name__ == "__main__":
    unittest.main()
