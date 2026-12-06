# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""run_pr_e2e runs the pr tier's feature short E2E cases: manifest checks, receipts, errors and negative controls."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.monolithic_reference import run_pr_e2e, tt_acceptance

RECIPE = "scripts/monolithic_reference/fixtures/cable_contact_e2_stack_v1.json"
CLEAN = {
    "source_head": "0" * 40,
    "worktree": str(run_pr_e2e.ROOT),
    "newton_file": str(run_pr_e2e.ROOT / "newton/__init__.py"),
    "checkout_status": [],
}


def manifest_case(**overrides):
    case = {
        "id": "stub-case",
        "precision": "fp32",
        "steps": 4,
        "family": "stub",
        "scene": "S",
        "recipe": RECIPE,
        "feature_off": {"contact": "off"},
        "inputs": {RECIPE: run_pr_e2e.sha256(run_pr_e2e.ROOT / RECIPE)},
        "gates": {"hard_failures": {"limit": 0, "op": "le"}, "penetration_m": {"limit": 0.002, "op": "le"}},
    }
    return {**case, **overrides}


class TestManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        families = mock.patch.dict(run_pr_e2e.FAMILIES, {"stub": None})
        families.start()
        self.addCleanup(families.stop)

    def write(self, *cases):
        path = Path(self.tmp.name) / "manifest.json"
        path.write_text(json.dumps({"version": 1, "cases": list(cases)}))
        return path

    def test_frozen_manifest_loads_and_pins_its_inputs(self):
        manifest = run_pr_e2e.load_manifest(run_pr_e2e.MANIFEST)
        self.assertEqual(len(manifest["cases"]), 9)
        for case in manifest["cases"]:
            for path, digest in case["inputs"].items():
                self.assertEqual(run_pr_e2e.sha256(run_pr_e2e.ROOT / path), digest, f"{case['id']}: {path}")
            self.assertTrue(case["feature_off"], case["id"])

    def test_malformed_cases_are_refused_by_name(self):
        good = manifest_case()
        bad = {
            r"misses \['gates'\]": manifest_case(gates={}),
            "listed twice": None,
            "unknown family": manifest_case(family="nope"),
            "positive integer": manifest_case(steps=-1),
            "complete gate": manifest_case(gates={"complete": {"limit": 4, "op": "eq"}}),
            "numeric 'limit'": manifest_case(gates={"x": {"limit": True, "op": "le"}}),
            "not listed in its inputs": manifest_case(method="scripts/monolithic_reference/fixtures/other.json"),
        }
        for message, case in bad.items():
            with self.subTest(message):
                cases = (good, good) if case is None else (case,)
                with self.assertRaisesRegex(ValueError, message):
                    run_pr_e2e.load_manifest(self.write(*cases))
        self.assertEqual(len(run_pr_e2e.load_manifest(self.write(good))["cases"]), 1)


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.calls = []
        self.result = (4, {"hard_failures": 0, "penetration_m": 0.001, "extra": 1.5}, {})
        families = mock.patch.dict(run_pr_e2e.FAMILIES, {"stub": self.stub})
        families.start()
        self.addCleanup(families.stop)
        ident = mock.patch.object(run_pr_e2e, "identity", return_value=dict(CLEAN))
        ident.start()
        self.addCleanup(ident.stop)

    def stub(self, case, run_dir, device, off):
        self.calls.append(off)
        if isinstance(self.result, Exception):
            raise self.result
        return copy.deepcopy(self.result)

    def run_manifest(self, *cases, feature_off=False, name="out"):
        path = Path(self.tmp.name) / f"{name}.json"
        path.write_text(json.dumps({"version": 1, "cases": list(cases)}))
        output = Path(self.tmp.name) / name
        return run_pr_e2e.run(path, output, device="cpu", feature_off=feature_off), path

    def receipt(self, summary, index=0):
        return json.loads(Path(summary["cases"][index]["receipt"]).read_text())

    def test_passing_case_writes_a_receipt_the_judge_accepts(self):
        summary, path = self.run_manifest(manifest_case())
        self.assertEqual(summary["status"], "PASS")
        receipt = self.receipt(summary)
        self.assertEqual(receipt["schema"], "pr-e2e-case/1")
        self.assertEqual((receipt["case"], receipt["precision"], receipt["steps"]), ("stub-case", "fp32", 4))
        self.assertFalse(receipt["feature_off"])
        self.assertEqual(receipt["gates"]["complete"], {"value": 4, "limit": 4, "op": "eq", "passed": True})
        self.assertEqual(receipt["values"], {"extra": 1.5})  # measured, but not a gate of the case
        expected = tt_acceptance.pr_e2e_expectations(json.loads(path.read_text()))["stub-case/fp32"]
        self.assertEqual(receipt["inputs"], expected[1])
        self.assertEqual(tt_acceptance.gate_problems("stub-case/fp32", receipt["gates"], expected[2]), [])
        self.assertEqual(self.calls, [{}])  # no feature switch in a normal run

    def test_failed_gate_short_run_and_missing_value_fail(self):
        for result, failed in (
            ((4, {"hard_failures": 0, "penetration_m": 0.003}, {}), ["penetration_m"]),
            ((3, {"hard_failures": 1, "penetration_m": 0.001}, {}), ["complete", "hard_failures"]),
            ((4, {"hard_failures": 0, "penetration_m": np.nan}, {}), ["penetration_m"]),
            ((4, {"hard_failures": 0}, {}), ["penetration_m"]),
            ((4, {"hard_failures": False, "penetration_m": 0.001}, {}), ["hard_failures"]),
        ):
            with self.subTest(failed=failed, values=result[1]):
                self.result = result
                summary, _ = self.run_manifest(manifest_case(), name=f"fail-{len(self.calls)}")
                self.assertEqual(summary["status"], "FAIL")
                gates = self.receipt(summary)["gates"]
                self.assertEqual(sorted(n for n, g in gates.items() if not g["passed"]), failed)

    def test_errors_are_recorded_and_never_skipped(self):
        self.result = RuntimeError("solver exploded")
        summary, _ = self.run_manifest(manifest_case(), manifest_case(id="second"), name="error")
        self.assertEqual([c["status"] for c in summary["cases"]], ["ERROR", "ERROR"])  # one error stops nothing
        self.assertEqual(summary["status"], "FAIL")
        self.assertIn("RuntimeError: solver exploded", self.receipt(summary)["error"])
        self.calls.clear()
        self.result = (4, {"hard_failures": 0, "penetration_m": 0.001}, {})
        stale = manifest_case(inputs={RECIPE: "0" * 64})
        summary, _ = self.run_manifest(stale, name="stale")
        self.assertEqual(summary["cases"][0]["status"], "ERROR")
        self.assertIn("inputs differ", summary["cases"][0]["error"])
        self.assertEqual(self.calls, [])  # nothing ran on a changed input

    def test_negative_controls_name_failed_gates_for_the_judge(self):
        self.result = (4, {"hard_failures": 0, "penetration_m": 0.02}, {})
        summary, path = self.run_manifest(manifest_case(), feature_off=True, name="off")
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(self.calls, [{"contact": "off"}])
        controls = json.loads((Path(self.tmp.name) / "off/negative-controls.json").read_text())["cases"]
        control = controls["stub-case/fp32"]
        self.assertEqual(control["failed_gates"], ["penetration_m"])
        self.assertEqual(control["commit"], CLEAN["source_head"])
        expected = tt_acceptance.pr_e2e_expectations(json.loads(path.read_text()))["stub-case/fp32"]
        problems = tt_acceptance.control_problems(
            control, "stub-case", "fp32", expected, lambda p: Path(p).read_bytes(), lambda commit: True
        )
        self.assertEqual(problems, [])
        self.assertTrue(self.receipt(summary)["feature_off"])

    def test_a_control_must_complete_and_fail_a_gate(self):
        for name, result in (
            ("passes", (4, {"hard_failures": 0, "penetration_m": 0.001}, {})),
            ("short", (2, {"hard_failures": 0, "penetration_m": 0.02}, {})),
            ("unmeasured", (4, {"hard_failures": 0}, {})),  # a missing value is no evidence of the missing feature
        ):
            with self.subTest(name):
                self.result = result
                summary, _ = self.run_manifest(manifest_case(), feature_off=True, name=f"control-{name}")
                self.assertEqual(summary["cases"][0]["status"], "FAIL")
        summary, _ = self.run_manifest(manifest_case(feature_off={}), feature_off=True, name="no-switch")
        self.assertEqual(summary["cases"][0]["status"], "ERROR")
        self.assertIn("no feature_off switch", summary["cases"][0]["error"])


class TestFeatureSwitches(unittest.TestCase):
    """The negative-control switches the pr-e2e cases add to their family scenes."""

    def test_stack_without_box_pairs_keeps_only_ground_pairs(self):
        from scripts.monolithic_reference.rigid_stack_scene import stack_scene  # noqa: PLC0415

        for box_pairs in (True, False):
            model = stack_scene("cpu", columns=((0.0, 0.0),), layers=3, box_pairs=box_pairs)
            plane = model.shape_count - 1
            pairs = {tuple(sorted(p)) for p in model.shape_contact_pairs.numpy().tolist()}
            box_box = {p for p in pairs if plane not in p}
            self.assertEqual(bool(box_box), box_pairs)
            self.assertEqual({p for p in pairs if plane in p}, {(b, plane) for b in range(3)})

    def test_stack_measure_counts_a_missing_pair_reaction_as_no_load(self):
        """With the box pairs filtered the solver reports no box-box reaction; the layer load error is then 1
        (no load), not a KeyError that stopped the negative control."""
        from scripts.monolithic_reference.rigid_stack_scene import DT, stack_scene, stack_solver  # noqa: PLC0415
        from scripts.monolithic_reference.run_rigid_stack import expected_loads, measure  # noqa: PLC0415

        model = stack_scene("cpu", columns=((0.0, 0.0),), layers=2, box_pairs=False)
        run = stack_solver(model, spatial=True, query_capacity=256)
        state = run.create_state(dt=DT)
        run.step(state, state, model.control(), dt=DT)
        row, _, loads = measure(run, state, expected_loads(1, 2), 2)
        self.assertNotIn((0, 1), loads)
        self.assertEqual(row["layer_load_error_relative"], 1.0)

    def test_admittance_off_never_moves_the_fingers(self):
        from scripts.monolithic_reference.run_admittance_gripper import AdmittanceGripper  # noqa: PLC0415

        with self.assertRaisesRegex(ValueError, "control must be"):
            AdmittanceGripper(device="cpu", control="none")
        moved = {}
        for control in ("admittance", "off"):
            gripper = AdmittanceGripper(device="cpu", precision="fp64", control=control)
            rows = [gripper.step() for _ in range(3)]
            moved[control] = max(abs(p) for p in rows[-1]["target_position_m"])
        self.assertGreater(moved["admittance"], 0.0)
        self.assertEqual(moved["off"], 0.0)

    def test_hand_root_drive_and_object_collision_switches(self):
        from newton import ShapeFlags  # noqa: PLC0415
        from scripts.monolithic_reference import floating_hand_scenes as fhs  # noqa: PLC0415

        if not fhs.ALLEGRO.is_dir():
            self.skipTest("Allegro asset not present")
        fixtures = run_pr_e2e.FIXTURES
        recipe = fhs.load_recipe(fixtures / "floating_hand_e1a_capsule_v1.json")
        scene = fhs.FloatingHandScene(
            recipe, device="cpu", precision="fp64", self_collision="off", root_drive="off", object_collision="off"
        )
        first = scene.layout["first_dof"]
        np.testing.assert_array_equal(scene.model.joint_target_ke.numpy()[first : first + 6], 0.0)
        np.testing.assert_array_equal(scene.model.joint_target_kd.numpy()[first : first + 6], 0.0)
        shapes = np.flatnonzero(scene.model.shape_body.numpy() == scene.object_body)
        self.assertTrue(len(shapes))
        self.assertFalse(np.any(scene.model.shape_flags.numpy()[shapes] & int(ShapeFlags.COLLIDE_SHAPES)))
        with self.assertRaisesRegex(ValueError, "needs the floating mount"):
            fhs.FloatingHandScene(recipe, device="cpu", mount="wrist", root_drive="off")
        fist = fhs.load_recipe(fixtures / "floating_hand_e3_fist_v1.json")
        with self.assertRaisesRegex(ValueError, "needs an object"):
            fhs.FloatingHandScene(fist, device="cpu", object_collision="off")


if __name__ == "__main__":
    unittest.main(verbosity=2)
