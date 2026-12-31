# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""run_pr_e2e runs the pr tier's feature short E2E cases: manifest checks, receipts, errors and negative controls."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from newton._src.solvers.monolithic.solver_monolithic import SolverMonolithic
from scripts.monolithic_reference import run_pr_e2e, run_tet_stress, tt_acceptance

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
        self.assertEqual(len(manifest["cases"]), 18)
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

    def run_manifest(self, *cases, feature_off=False, name="out", device="cpu"):
        path = Path(self.tmp.name) / f"{name}.json"
        path.write_text(json.dumps({"version": 1, "cases": list(cases)}))
        output = Path(self.tmp.name) / name
        return run_pr_e2e.run(path, output, device=device, feature_off=feature_off), path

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

    def test_receipt_names_device_graph_and_a_changed_checkout_is_an_error(self):
        summary, _ = self.run_manifest(manifest_case(), name="device")
        receipt = self.receipt(summary)
        self.assertEqual((receipt["device"], receipt["graph"]), ("cpu", "none"))
        self.assertEqual(receipt["manifest_sha256"], run_pr_e2e.sha256(Path(self.tmp.name) / "device.json"))
        self.assertEqual(receipt["end"], {"source_head": CLEAN["source_head"], "checkout_status": []})
        dirty = {**CLEAN, "checkout_status": [" M scripts/monolithic_reference/run_pr_e2e.py"]}
        with mock.patch.object(run_pr_e2e, "identity", side_effect=[dict(CLEAN), dirty, dict(CLEAN)]):
            summary, _ = self.run_manifest(manifest_case(), name="changed")
        self.assertEqual(summary["cases"][0]["status"], "ERROR")
        self.assertIn("checkout changed during the case", summary["cases"][0]["error"])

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
        # The stub family never touches the device; the receipt names the pr-e2e part's device and graph.
        summary, path = self.run_manifest(manifest_case(), feature_off=True, name="off", device="cuda:0")
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(self.calls, [{"contact": "off"}])
        controls = json.loads((Path(self.tmp.name) / "off/negative-controls.json").read_text())["cases"]
        control = controls["stub-case/fp32"]
        self.assertEqual(control["failed_gates"], ["penetration_m"])
        self.assertEqual(control["commit"], CLEAN["source_head"])
        expected = tt_acceptance.pr_e2e_expectations(json.loads(path.read_text()))["stub-case/fp32"]
        problems = tt_acceptance.control_problems(
            control,
            "stub-case",
            "fp32",
            expected,
            lambda p: Path(p).read_bytes(),
            lambda commit: True,
            run_pr_e2e.sha256(path),
        )
        self.assertEqual(problems, [])
        self.assertTrue(self.receipt(summary)["feature_off"])

    def test_a_control_must_complete_and_fail_a_gate(self):
        for name, result in (
            ("passes", (4, {"hard_failures": 0, "penetration_m": 0.001}, {})),
            ("short", (2, {"hard_failures": 0, "penetration_m": 0.02}, {})),
            ("unmeasured", (4, {"hard_failures": 0}, {})),  # a missing value is no evidence of the missing feature
            ("struggled", (4, {"hard_failures": 1, "penetration_m": 0.001}, {})),  # nor is a hard failure alone
        ):
            with self.subTest(name):
                self.result = result
                summary, _ = self.run_manifest(manifest_case(), feature_off=True, name=f"control-{name}")
                self.assertEqual(summary["cases"][0]["status"], "FAIL")
        summary, _ = self.run_manifest(manifest_case(feature_off={}), feature_off=True, name="no-switch")
        self.assertEqual(summary["cases"][0]["status"], "ERROR")
        self.assertIn("no feature_off switch", summary["cases"][0]["error"])


class TestAdapterValues(unittest.TestCase):
    """The gate values the family adapters compute from their runs' records."""

    def test_floating_values_map_the_criteria(self):
        counts = {"CONVERGED": 9, "STOPPED_ACCEPTED": 1, "HARD_FAILURE": 0}
        criteria = {
            "penetration_m": {"hand_object": {"max": 1e-3, "p99": 5e-4}, "self": "NOT_APPLICABLE"},
            "root_tracking": {"position_max_m": 2e-3, "angle_max_rad": 0.01},
            "grasp": {
                "window_complete": True,
                "max_ground_force_N": 0.1,
                "weight_N": 2.0,
                "lift_ratio_min": 0.9,
                "min_com_rise_m": 0.02,
                "object_min_edge_m": 0.04,
                "table_pairs": 1,
            },
            "root_rows_contact_force": {"max_abs": 0.0, "all_zero": True},
        }
        values = run_pr_e2e.floating_values(counts, criteria)
        self.assertEqual(
            values,
            {
                "hard_failures": 0,
                "stopped_steps": 1,
                "penetration_hand_object_m": 1e-3,
                "root_position_m": 2e-3,
                "root_angle_rad": 0.01,
                "grasp_ground_force_fraction": 0.05,
                "lift_ratio": 0.9,
                "com_rise_edge_fraction": 0.5,
                "grasp_table_pairs": 1,
                "root_rows_contact_force_max_n": 0.0,
            },
        )  # a category the criteria could not measure gives no value, so its gate fails
        criteria["grasp"]["window_complete"] = False
        self.assertNotIn("lift_ratio", run_pr_e2e.floating_values(counts, criteria))

    def test_sampled_frames_keep_every_stride_and_the_last(self):
        frames = {"step": np.arange(12), "x": np.arange(12) * 10}
        keep, sampled = run_pr_e2e.sampled_frames(frames, 5)
        self.assertEqual(keep, [0, 5, 10, 11])
        np.testing.assert_array_equal(sampled["x"], [0, 50, 100, 110])
        self.assertEqual(run_pr_e2e.sampled_frames({"step": np.arange(11)}, 5)[0], [0, 5, 10])

    def test_solver_det_f_must_cover_every_published_step(self):
        rows = [{"min_det_f": 0.9}, {"min_det_f": 0.7}, {"min_det_f": None}]
        self.assertIsNone(run_pr_e2e.solver_min_det_f(rows, 3))
        self.assertEqual(run_pr_e2e.solver_min_det_f(rows[:2], 2), 0.7)

    def test_window_max_takes_the_last_steps_of_a_complete_run(self):
        loads = [1.0, 0.5, 0.04, 0.02, 0.03]
        self.assertEqual(run_pr_e2e.window_max(loads, 5, 5, 3), 0.04)  # the large errors before the window drop out
        self.assertIsNone(run_pr_e2e.window_max(loads, 4, 5, 3))  # a run that stopped early has no value
        self.assertEqual(run_pr_e2e.window_max([0.0, 0.02, float("nan"), 0.03], 4, 4, 3), math.inf)

    def test_stack_measure_keeps_a_nan_load(self):
        from scripts.monolithic_reference import run_rigid_stack  # noqa: PLC0415

        self.assertTrue(math.isnan(run_rigid_stack._max_or_nan([0.02, float("nan"), 0.03])))
        self.assertEqual(run_rigid_stack._max_or_nan([0.02, 0.03]), 0.03)

    def test_admittance_errors_are_classified(self):
        """The gripper's own refusal is a hard failure of a short run; any other exception is an ERROR."""
        from scripts.monolithic_reference import run_admittance_gripper as gripper  # noqa: PLC0415

        def fake(error):
            class Gripper:
                def __init__(self, **kwargs):
                    self.steps = 0

                def step(self):
                    self.steps += 1
                    if self.steps == 3:
                        raise error
                    return {
                        "step": self.steps,
                        "publication": "CONVERGED",
                        "target_force_N": 0.1,
                        "force_N": [0.1, 0.1],
                        "joint_velocity_m_s": [0.0, 0.0],
                        "gap_m": [0.001, 0.001],
                    }

            return Gripper

        case = {"steps": 5, "precision": "fp32"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(gripper, "AdmittanceGripper", fake(RuntimeError("rollback"))),
        ):
            published, values, details = run_pr_e2e._admittance_gripper(case, Path(tmp) / "run", "cpu", {})
        self.assertEqual((published, values["hard_failures"]), (2, 1))
        self.assertIn("rollback", details["error"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(gripper, "AdmittanceGripper", fake(KeyError("bug"))),
            self.assertRaises(KeyError),
        ):
            run_pr_e2e._admittance_gripper(case, Path(tmp) / "run", "cpu", {})

    def test_layer_separation_of_stacked_and_crossed_layers(self):
        z = np.r_[np.full(4, 0.20), np.full(4, 0.208)]
        self.assertAlmostEqual(run_pr_e2e.layer_separation(z, 4), 0.008)
        self.assertLess(run_pr_e2e.layer_separation(z[::-1], 4), 0.0)  # the upper layer fell through

    def test_rigid_recipe_must_match_the_scene_constants(self):
        from scripts.monolithic_reference import run_rigid_stack  # noqa: PLC0415

        recipe = json.loads((run_pr_e2e.FIXTURES / "rigid_stack_large_v1.json").read_text())
        run_rigid_stack.check_recipe(recipe)
        with self.assertRaisesRegex(ValueError, "differs from supported"):
            run_rigid_stack.check_recipe({**recipe, "dt": 0.002})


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

    def test_tet_stress_case_follows_the_twist_and_its_control_does_not(self):
        """The tet-stress family on a few CPU steps of the short twist recipe: the twist is followed, the
        --target static control fails the tracking gate, a recipe of several meshes is refused."""
        recipe = "scripts/monolithic_reference/fixtures/tet_stress_e1_short_frozen_v1.json"
        gates = "scripts/monolithic_reference/fixtures/tet_stress_gates_frozen_v1.json"
        case = {"id": "tet-twist", "precision": "fp32", "steps": 7, "scene": "E1", "recipe": recipe}
        case["gates_file"] = gates
        values = {}
        with tempfile.TemporaryDirectory() as tmp:
            for name, off in (("on", {}), ("off", {"target": "static"})):
                with mock.patch("builtins.print"):
                    published, values[name], details = run_pr_e2e._tet_stress(case, Path(tmp) / name, "cpu", off)
                self.assertEqual(published, 7, details)
                # The receipt carries the seed record; these small twist increments never shorten the seed.
                self.assertEqual(details["seed"], {"policy": "feasible_velocity", "shortened_steps": []})
            with self.assertRaisesRegex(ValueError, "an E1 or E2 recipe of one mesh"):
                twist = "scripts/monolithic_reference/fixtures/tet_stress_e1_twist_frozen_v1.json"
                run_pr_e2e._tet_stress({**case, "recipe": twist}, Path(tmp) / "many", "cpu", {})
        self.assertEqual((values["on"]["hard_failures"], values["on"]["stopped_steps"]), (0, 0))
        self.assertLess(values["on"]["twist_tracking"], 1.0e-3)
        self.assertGreater(values["on"]["min_det_f"], 0.9)
        self.assertEqual(values["on"]["self_intersection"], 0)
        # The end face stays at rest while the schedule holds 0.05 rad.
        self.assertGreater(values["off"]["twist_tracking"], 0.04)

    def test_tet_stress_case_checks_its_seed_record(self):
        """The case checks the run's seed record (``tet_stress_criteria.seed_problems``): a record whose rows lost
        their seed masks is an error, not a pass that copies the summary's seed into the receipt."""
        from scripts.monolithic_reference import run_tet_stress  # noqa: PLC0415

        recipe = "scripts/monolithic_reference/fixtures/tet_stress_e1_short_frozen_v1.json"
        case = {"id": "tet-twist-seed", "precision": "fp32", "steps": 2, "scene": "E1", "recipe": recipe}
        case["gates_file"] = "scripts/monolithic_reference/fixtures/tet_stress_gates_frozen_v1.json"
        real = run_tet_stress.main

        def unmasked(argv):
            code = real(argv)
            steps = Path(argv[argv.index("--output") + 1]) / "steps.jsonl"
            rows = [json.loads(line) for line in steps.read_text().splitlines()]
            for row in rows:
                row.pop("seed_rejections", None)
            steps.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return code

        with tempfile.TemporaryDirectory() as tmp, mock.patch("builtins.print"):
            with mock.patch.object(run_tet_stress, "main", unmasked):
                with self.assertRaisesRegex(ValueError, "record is broken: .*no seed mask"):
                    run_pr_e2e._tet_stress(case, Path(tmp) / "unmasked", "cpu", {})
            published, _values, details = run_pr_e2e._tet_stress(case, Path(tmp) / "intact", "cpu", {})
        self.assertEqual(published, 2, details)

    def test_tet_stress_case_checks_its_record(self):
        """The case checks the integrity of the run's record (``tet_stress_criteria.record_problems``), as the judge
        does: a record that lost a published frame is an error, not a pass whose gates read the remaining frames."""
        from scripts.monolithic_reference import run_tet_stress  # noqa: PLC0415

        recipe = "scripts/monolithic_reference/fixtures/tet_stress_e1_short_frozen_v1.json"
        case = {"id": "tet-twist-record", "precision": "fp32", "steps": 3, "scene": "E1", "recipe": recipe}
        case["gates_file"] = "scripts/monolithic_reference/fixtures/tet_stress_gates_frozen_v1.json"
        real = run_tet_stress.main

        def frame_lost(argv):
            code = real(argv)
            output = Path(argv[argv.index("--output") + 1])
            chunk = output / json.loads((output / "summary.json").read_text())["chunks"][-1]
            with np.load(chunk) as data:
                kept = {key: data[key][:-1] for key in data.files}
            np.savez_compressed(chunk, **kept)
            return code

        with tempfile.TemporaryDirectory() as tmp, mock.patch("builtins.print"):
            with mock.patch.object(run_tet_stress, "main", frame_lost):
                with self.assertRaisesRegex(ValueError, "record is broken: .*frame steps"):
                    run_pr_e2e._tet_stress(case, Path(tmp) / "lost", "cpu", {})
            published, _values, details = run_pr_e2e._tet_stress(case, Path(tmp) / "intact", "cpu", {})
        self.assertEqual(published, 3, details)

    def test_tet_stress_case_runs_its_method_and_its_control_does_not(self):
        """A tet-stress case with a method file runs and binds the file's preconditioner and reports PCG iterations
        per Newton iteration; the preconditioner switch of its control runs block Jacobi without the file; a method
        file without a preconditioner object is refused."""
        recipe = "scripts/monolithic_reference/fixtures/tet_stress_e1_short_frozen_v1.json"
        method = "scripts/monolithic_reference/fixtures/tet_preconditioner_method_frozen_v1.json"
        case = {"id": "tet-twist-method", "precision": "fp32", "steps": 4, "scene": "E1", "recipe": recipe}
        case.update(gates_file="scripts/monolithic_reference/fixtures/tet_stress_gates_frozen_v1.json", method=method)
        option = json.loads((run_pr_e2e.ROOT / method).read_text())["preconditioner"]
        values, details, manifests = {}, {}, {}
        with tempfile.TemporaryDirectory() as tmp:
            for name, off in (("on", {}), ("off", {"preconditioner": "block_jacobi"})):
                with mock.patch("builtins.print"):
                    published, values[name], details[name] = run_pr_e2e._tet_stress(case, Path(tmp) / name, "cpu", off)
                self.assertEqual(published, 4, details[name])
                manifests[name] = json.loads((Path(tmp) / name / "manifest.json").read_text())
            bad = Path(tmp) / "bad-method.json"
            bad.write_text(json.dumps({"schema_version": 1, "status": "draft"}))
            with self.assertRaisesRegex(ValueError, "has no preconditioner object"):
                run_pr_e2e._tet_stress({**case, "method": str(bad)}, Path(tmp) / "bad", "cpu", {})
            # A method file the solver normalizes to another option (the default sweeps spelled out) ran something
            # else than the file says: the case is an error, not a pass.
            bare = Path(tmp) / "bare-method.json"
            bare.write_text(json.dumps({"schema_version": 1, "status": "draft", "preconditioner": {"method": "sgs"}}))
            with mock.patch("builtins.print"), self.assertRaisesRegex(ValueError, "is not the case's"):
                run_pr_e2e._tet_stress({**case, "method": str(bare), "steps": 1}, Path(tmp) / "bare", "cpu", {})
            # A solver that ignored the option ran block Jacobi under the method's name (P10d PR3 review 2).
            ignored = mock.patch.object(
                SolverMonolithic,
                "preconditioner_config",
                new_callable=mock.PropertyMock,
                return_value={"method": "block_jacobi"},
            )
            with mock.patch("builtins.print"), ignored, self.assertRaisesRegex(ValueError, "the solver reports"):
                run_pr_e2e._tet_stress({**case, "steps": 1}, Path(tmp) / "ignored", "cpu", {})

            # A scene that fails to build has no solver report: the case fails with the builder's error, not as a
            # mismatch (review 3).
            def broken(*args, **kwargs):
                raise RuntimeError("the builder broke")

            builders = dict.fromkeys(run_tet_stress.BUILDERS, broken)
            with mock.patch("builtins.print"), mock.patch.dict(run_tet_stress.BUILDERS, builders):
                published, _, failed = run_pr_e2e._tet_stress({**case, "steps": 1}, Path(tmp) / "broken", "cpu", {})
            self.assertEqual(published, 0)
            self.assertIn("the builder broke", failed["error"])
        self.assertEqual((manifests["on"]["preconditioner"], details["on"]["preconditioner"]), (option, option))
        self.assertEqual(manifests["on"]["method_path"], method)
        self.assertEqual(manifests["on"]["method"]["preconditioner"], option)
        self.assertEqual(details["off"]["preconditioner"], {"method": "block_jacobi"})
        self.assertIsNone(manifests["off"]["method"])
        for name in ("on", "off"):
            counters = details[name]["counters"]
            self.assertEqual(values[name]["pcg_iterations_total"], counters["linear_iterations"])
            self.assertEqual(
                values[name]["pcg_iterations_per_newton"],
                counters["linear_iterations"] / counters["nonlinear_iterations"],
            )
            self.assertEqual((values[name]["hard_failures"], values[name]["stopped_steps"]), (0, 0))
            # Every step converged, so the ratio over the CONVERGED steps is the run's.
            self.assertEqual(
                details[name]["pcg_iterations_per_newton_converged"], values[name]["pcg_iterations_per_newton"]
            )
        self.assertLess(values["on"]["pcg_iterations_per_newton"], values["off"]["pcg_iterations_per_newton"])

    def _tactile_case(self, folder, scene, variant):
        """A coarse six-step CPU press of the frozen recipe of ``scene`` with a made-up reference depth."""
        from scripts.monolithic_reference import tactile_reference as reference  # noqa: PLC0415

        fixtures = run_pr_e2e.FIXTURES
        recipe = json.loads((fixtures / f"tactile_layer_{scene.lower()}_frozen_v1.json").read_text())
        recipe.update(ramp_steps=4, hold_steps=2, frame_stride=2)
        recipe["gel"].update(layers=1, cell_m=0.0025, fine_half_width_m=0.0025, half_width_m=0.0075)
        recipe["solver"]["linear_max_iterations"] = 100  # on the CPU every slot up to the limit is launched
        recipe["variants"] = {variant: recipe["variants"][variant]}
        (load,) = recipe["variants"][variant]["loads_n"]
        row = {"input": reference.row_input(recipe, variant, load), "depth_m": 4.0e-4, "own_error": 0.0}
        for name, value in (("recipe", recipe), ("reference", {"schema": reference.SCHEMA, "rows": [row]})):
            (folder / f"{name}.json").write_text(json.dumps(value))
        case = {"id": "press", "precision": "fp64", "steps": 6, "scene": scene, "variant": variant}
        case.update(recipe=str(folder / "recipe.json"), reference=str(folder / "reference.json"))
        case["gates_file"] = str(fixtures / "tactile_layer_gates_frozen_v1.json")
        return case

    def _tactile_pair(self, folder, case, feature):
        """Run the case with and without its feature: ``{"on": ..., "off": ...}`` of travels [m] and solver options."""
        travels, options = {}, {}
        for name, off in (("on", {}), ("off", {"without": [feature]})):
            published, values, details = run_pr_e2e._tactile_layer(case, folder / name, "cpu", off)
            self.assertEqual((published, details["missing"]), (6, {}), details)
            travels[name] = details["levels"][0]["depth_m"]
            self.assertAlmostEqual(values["depth"], abs(travels[name] / 4.0e-4 - 1), places=12)
            self.assertEqual((values["hard_failures"], values["stopped_steps"]), (0, 0))
            rows = [json.loads(line) for line in (folder / name / "steps.jsonl").read_text().splitlines()]
            self.assertLessEqual(values["min_det_f"], min(row["min_det_f"] for row in rows))
            options[name] = json.loads((folder / name / "manifest.json").read_text())["solver_options"]
        return travels, options

    def test_tactile_case_measures_the_press_and_its_control_leaves_out_the_feature(self):
        """The tactile-layer family on a coarse CPU press: the gate values come from the judge's own evaluation, the
        control runs without the average, and other steps than the schedule or a broken record are errors."""
        from scripts.monolithic_reference import run_tactile_layer  # noqa: PLC0415

        real = run_tactile_layer.main

        def broken(argv):
            code = real(argv)
            path = Path(argv[argv.index("--output") + 1]) / "summary.json"
            summary = json.loads(path.read_text())
            summary["publication_counts"]["STOPPED_ACCEPTED"] += 1
            path.write_text(json.dumps(summary))
            return code

        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            tmp = Path(folder)
            case = self._tactile_case(tmp, "E1", "nu049")
            travels, options = self._tactile_pair(tmp, case, "volume_average")
            self.assertEqual([options[name]["tet_volume_average"] for name in ("on", "off")], [True, False])
            # The average relieves the locking: the ball sinks in deeper.
            self.assertGreater(travels["on"], 1.1 * travels["off"])
            with self.assertRaisesRegex(ValueError, "over 5 steps, the recipe has E1 over 6"):
                run_pr_e2e._tactile_layer({**case, "steps": 5}, tmp / "short", "cpu", {})
            # Against a depth of 0.1 mm the same control is too deep, which is no evidence of locking.
            path = Path(case["reference"])
            reference = json.loads(path.read_text())
            reference["rows"][0]["depth_m"] = 1.0e-4
            path.write_text(json.dumps(reference))
            with self.assertRaisesRegex(ValueError, "the control is not shallow"):
                run_pr_e2e._tactile_layer(case, tmp / "deep", "cpu", {"without": ["volume_average"]})
            reference["rows"][0]["own_error"] = 0.5
            path.write_text(json.dumps(reference))
            with self.assertRaisesRegex(ValueError, "INACCURATE_REFERENCE"):
                run_pr_e2e._tactile_layer(case, tmp / "inaccurate", "cpu", {})
            with (
                mock.patch.object(run_tactile_layer, "main", broken),
                self.assertRaisesRegex(ValueError, "BROKEN_RECORD"),
            ):
                run_pr_e2e._tactile_layer(case, tmp / "broken", "cpu", {})

    def test_tactile_stiffness_control_leaves_out_the_table(self):
        """The E1T case gives the gel its own stiffness; its control presses with the softer default and goes deeper."""
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            tmp = Path(folder)
            travels, options = self._tactile_pair(tmp, self._tactile_case(tmp, "E1T", "nu045-table"), "stiffness_table")
        self.assertEqual(options["on"]["contact_stiffness"], {"default": 1e8, "sides": {"('tet', 0)": 1e10}})
        self.assertEqual(options["off"]["contact_stiffness"], 1e8)
        self.assertGreater(travels["off"], 1.5 * travels["on"])

    def test_tactile_punch_control_loads_the_wall(self):
        """The E1b case on the rigid plane counts the facing area; its control lets the punch wall carry load."""
        fixtures = run_pr_e2e.FIXTURES
        recipe = json.loads((fixtures / "tactile_layer_e1b_frozen_v1.json").read_text())
        recipe.update(ramp_steps=4, hold_steps=8, frame_stride=4)
        recipe["solver"]["linear_max_iterations"] = 20  # one degree of freedom
        recipe["variants"]["plane"]["loads_n"] = [19.5]
        values = {}
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            tmp = Path(folder)
            (tmp / "recipe.json").write_text(json.dumps(recipe))
            case = {"id": "punch", "precision": "fp64", "steps": 12, "scene": "E1b", "variant": "plane"}
            case.update(
                recipe=str(tmp / "recipe.json"), gates_file=str(fixtures / "tactile_layer_gates_frozen_v1.json")
            )
            case["reference"] = str(fixtures / "tactile_layer_reference_frozen_v1.json")
            for name, off in (("on", {}), ("off", {"without": ["projected_area"]})):
                published, values[name], details = run_pr_e2e._tactile_layer(case, tmp / name, "cpu", off)
                self.assertEqual((published, details["missing"]), (12, {}), details)
                options = json.loads((tmp / name / "manifest.json").read_text())["solver_options"]
                self.assertEqual(options["alignment_policy"], "projected" if name == "on" else "guard")
        self.assertEqual(values["on"]["side_share"], 0.0)
        self.assertGreater(values["off"]["side_share"], 0.02)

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
        # The object's pairs are filtered while its shape stays a collision shape the criteria can measure.
        self.assertTrue(np.all(scene.model.shape_flags.numpy()[shapes] & int(ShapeFlags.COLLIDE_SHAPES)))
        pairs = scene.model.shape_contact_pairs.numpy()
        self.assertFalse(np.isin(pairs, shapes).any())
        with self.assertRaisesRegex(ValueError, "needs the floating mount"):
            fhs.FloatingHandScene(recipe, device="cpu", mount="wrist", root_drive="off")
        fist = fhs.load_recipe(fixtures / "floating_hand_e3_fist_v1.json")
        with self.assertRaisesRegex(ValueError, "needs an object"):
            fhs.FloatingHandScene(fist, device="cpu", object_collision="off")


if __name__ == "__main__":
    unittest.main(verbosity=2)
