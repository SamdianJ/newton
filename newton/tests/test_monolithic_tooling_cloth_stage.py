# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Judge of the P13 cloth stage runs: one refusal per binding, the physical gates and the negative controls."""

import argparse
import contextlib
import dataclasses
import hashlib
import io
import itertools
import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.monolithic_reference import (
    cloth_contact_run,
    cloth_perf_cases,
    feature_verdict,
    run_cloth_hang,
    run_cloth_stack,
)
from scripts.monolithic_reference import cloth_stage_criteria as criteria
from scripts.monolithic_reference import tet_bitwise_trace as trace
from scripts.monolithic_reference.cloth_contact_geometry import inspect_geometry
from scripts.monolithic_reference.cloth_crossings import follow
from scripts.monolithic_reference.cloth_oracle import shell_energy
from scripts.monolithic_reference.run_cloth_contact import _grid

HEAD = "ab12cd34" + "0" * 32
STEPS = 30
DT = 0.002
ZERO_COUNTS = {"shape_evaluations": 2, "shape_dropped": 0, "query_dropped": 0, "cloth_evaluations": 2}
ZERO_COUNTS.update(peak_requested=9, cloth_dropped=0, cloth_overflow=0)
GEOMETRY_LIMITS = {
    "inter_events_max": {"max": 0},
    "self_events_max": {"max": 0},
    "uncertain_frames": {"max": 0},
    "inter_crossed_max": {"max": 0},
    "self_crossed_max": {"max": 0},
    "settled_crossed": {"max": 0},
    "passages": {"max": 0},
}
STACK_LIMITS = {
    "hard_failures": {"max": 0},
    "stopped_steps": {"max": 1},
    "contact_drops": {"max": 0},
    **GEOMETRY_LIMITS,
    "settled_inter_events": {"max": 0},
    "settled_self_events": {"max": 0},
    "area_ratio_min": {"min": 0.9},
    "area_ratio_max": {"max": 1.1},
    "settled_kinetic_energy_J": {"max": 1e-6},
    "support_depth_m": {"max": 1e-4},
    "support_center_depth_m": {"max": 1e-4},
    "settled_support_depth_m": {"max": 1e-4},
    "momentum_imbalance": {"max": 0.01},
    "momentum_imbalance_median": {"max": 0.01},
    "support_error": {"max": 0.01},
    "support_lateral": {"max": 0.01},
}
HANG_LIMITS = {
    "hard_failures": {"max": 0},
    "stopped_steps": {"max": 0},
    **GEOMETRY_LIMITS,
    "area_ratio_min": {"min": 0.9},
    "area_ratio_max": {"max": 1.1},
    "held_drift_m": {"max": 1e-6},
    "corner_imbalance": {"max": 0.01},
    "corner_share": {"max": 0.01},
    "energy_increase": {"max": 1e-6},
}


def identity(newton_path=None, *inputs):
    return {
        "source_sha": HEAD,
        "tree": "7" * 40,
        "clean": True,
        "code_sha256": "8" * 64,
        "newton": "newton/__init__.py",
        "inputs": {p.name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs if p is not None},
    }


def seal(folder):
    """Rewrite the file inventory after a change, as a consistent record would carry it."""
    names = sorted(p.name for p in folder.iterdir() if p.is_file() and p.name != "files.sha256")
    (folder / "files.sha256").write_text("".join(f"{criteria.digest(folder / n)}  {n}\n" for n in names))


def edit(folder, name, change):
    """Apply ``change`` to a JSON or JSON-lines file of a record and seal the record."""
    path = folder / name
    if name.endswith(".jsonl"):
        rows = criteria.rows_of(path)
        rows = change(rows) or rows
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        data = json.loads(path.read_text())
        change(data)
        path.write_text(json.dumps(data))
    seal(folder)


def write_stack(folder, *, crossing=(), exchanged=(), lift=0.4, support=1.0, method="point-cloud", device="cuda:0"):
    """A resting two-layer sheet record as ``cloth_contact_run.execute`` writes it: the layers lie still 10 mm apart,
    ``lift`` above the origin (the support sphere ends at 0.3 m), and the contact force carries ``support`` of the
    weight. In the steps of ``crossing`` one vertex of the upper layer dips through the lower one; in those of
    ``exchanged`` the flat layers have changed places."""
    folder.mkdir(parents=True)
    fixtures = criteria.FIXTURES
    recipe = json.loads((fixtures / "cloth_stack_sphere_v1.json").read_text())
    config = json.loads((fixtures / criteria.POINT_CLOUD).read_text()) if method != "off" else None
    sheet, faces = _grid(3, 3, 0.4, 0.4)
    sheet = sheet + np.array([-0.2, 0, lift])
    reference = np.vstack([sheet, sheet + np.array([0, 0, 0.01])])
    triangles = np.vstack([faces, faces + len(sheet)])
    owners, thickness = np.repeat([0, 1], len(faces)), np.full(len(triangles), 5e-4)
    masses = criteria.vertex_masses(reference, triangles, recipe["material"]["surface_density_kg_m2"])
    x = np.repeat(reference[None], STEPS, axis=0)
    for step in crossing:
        x[step - 1, len(sheet)] -= [0, 0, 0.05]
    for step in exchanged:
        x[step - 1, len(sheet) :] -= [0, 0, 0.02]
    force = np.zeros_like(x)
    force[:, :, 2] = support * masses * 9.81
    np.savez(folder / "states-0000.npz", step=np.arange(1, STEPS + 1), x=x, v=np.zeros_like(x), particle_force=force)
    np.savez(folder / "mesh.npz", reference=reference, triangles=triangles, owners=owners, thicknesses=thickness)
    rows, quality = [], []
    for step in range(1, STEPS + 1):
        rows.append(
            {
                "request": step - 1,
                "requested_dt_s": DT,
                "publication_status": "CONVERGED",
                "stats_fresh": True,
                "generation": step,
                "force_generation": step,
                "status": "success",
                "contact_counts": ZERO_COUNTS if method != "off" else None,
                "area_ratio_min": 1.0,
                "area_ratio_max": 1.0,
                "kinetic_energy_J": 0.0,
            }
        )
        frame = {"step": step, "geometry_checked": step == 1 or step % criteria.STRIDE == 0 or step == STEPS}
        if frame["geometry_checked"]:
            frame.update(inspect_geometry(x[step - 1], triangles, owners, thickness, search_distance=0.003))
        quality.append(frame)
    for name, lines in (("steps.jsonl", rows), ("quality.jsonl", quality)):
        (folder / name).write_text("".join(json.dumps(cloth_contact_run._plain(line)) + "\n" for line in lines))
    inputs = [fixtures / "cloth_stack_sphere_v1.json", *([fixtures / criteria.POINT_CLOUD] if config else [])]
    manifest = {
        "identity": identity(None, *inputs),
        "identity_end": identity(None, *inputs),
        "source": str(criteria.ROOT),
        "source_sha": HEAD,
        "git_status": "",
        "source_files_changed_during_run": [],
        "environment": {
            "newton": str(criteria.ROOT / "newton/__init__.py"),
            "warp": "1.0",
            "gpu": "a GPU",
            "driver": "580.1",
        },
        "device": device,
        "dt_s": DT,
        "planned_steps": STEPS,
        "arguments": {
            "recipe": str(inputs[0]),
            "method": method,
            "method_config": str(inputs[1]) if config else None,
            "device": device,
            "precision": "fp32",
            "use_cuda_graph": True,
            "max_steps": None,
            "geometry_stride": criteria.STRIDE,
            "output": str(folder),
            "seed": 0,
        },
        "scene": {"recipe": recipe, "method_config": config, "gravity_m_s2": [0, 0, -9.81]},
    }
    summary = {
        "status": "COMPLETE",
        "error": None,
        "planned_steps": STEPS,
        "published_steps": STEPS,
        "attempted_requests": STEPS,
        "publication_counts": {"CONVERGED": STEPS, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": 0},
        "observer_errors": [],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "summary.json").write_text(json.dumps(summary))
    seal(folder)
    return folder


class TestClothStageCriteria(unittest.TestCase):
    """A synthetic resting stack record and its method-off control, judged as item E1."""

    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.base.cleanup)
        root = Path(cls.base.name)
        write_stack(root / "good")
        write_stack(root / "off", method="off", crossing=range(20, STEPS + 1))
        write_stack(root / "exchanged", exchanged=range(12, STEPS + 1))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ("good", "off", "exchanged"):
            shutil.copytree(Path(self.base.name) / name, self.root / name)
        self.run_dir, self.control = self.root / "good", self.root / "off"
        self.gates = {"schema": criteria.GATES_SCHEMA, "status": "FROZEN", "items": {"E1": {"limits": STACK_LIMITS}}}
        item = dataclasses.replace(criteria.ITEMS["E1"], steps=STEPS, seeds=1)
        gate_file = self.root / criteria.FROZEN
        gate_file.write_text("{}")
        for context in (
            patch.dict(criteria.ITEMS, {"E1": item}),
            patch.object(criteria, "run_identity", identity),
            patch.object(criteria, "load_gates", lambda: (self.gates, gate_file)),
        ):
            context.start()
            self.addCleanup(context.stop)

    def judge(self, control=True):
        return criteria.judge("E1", self.run_dir, self.control if control else None)

    def refused(self, text):
        record = self.judge()
        self.assertEqual(record["verdict"], "REFUSED", record["reasons"])
        self.assertIn(text, record["reasons"][0])

    def test_clean_run_with_its_control_passes(self):
        record = self.judge()
        self.assertEqual((record["verdict"], record["reasons"]), ("PASS", []))
        self.assertEqual(set(record["gates"]), set(criteria.HARD["stack"]))
        self.assertEqual(record["run"]["source_sha"], HEAD)
        control = record["control"]
        self.assertEqual((control["source_sha"], control["changes"]), (HEAD, {"method": "off"}))
        self.assertEqual(set(control["gates"]), {"inter_events_max", "inter_crossed_max", "settled_crossed"})

    def test_verdict_records_judge_digest(self):
        judge = self.judge()["judge"]
        self.assertEqual(judge["sha256"], criteria.digest(criteria.TOOL))
        self.assertTrue(judge["newton"].endswith("newton/__init__.py"))

    def test_dirty_tree_is_refused(self):
        with patch.object(criteria, "run_identity", lambda *a: {**identity(*a), "clean": False}):
            self.refused("the judge runs from a dirty tree")
        edit(self.run_dir, "manifest.json", lambda m: m.update(git_status=" M newton/x.py"))
        self.refused("dirty tree")

    def test_other_commit_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m["identity"].update(source_sha="f" * 40))
        self.refused("identity differs from the judge's checkout in ['source_sha']")

    def test_source_change_during_run_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m.update(source_files_changed_during_run=["newton/x.py"]))
        self.refused("source changed during the run")

    def test_missing_end_identity_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m.pop("identity_end"))
        self.refused("end identity is missing")

    def test_foreign_newton_import_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m["environment"].update(newton="/other/newton/__init__.py"))
        self.refused("imported from outside")

        def foreign(*args):
            raise RuntimeError("Newton imported outside the tested checkout")

        with patch.object(criteria, "run_identity", foreign):
            self.refused("outside the tested checkout")

    def test_modified_recipe_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m["scene"]["recipe"]["solver"].update(contact_stiffness=1.0))
        self.refused("recorded recipe")

    def test_method_mismatch_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m["scene"]["method_config"].update(radius=0.02))
        self.refused("contact method is not the committed one")

    def test_missing_method_sidecar_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m["arguments"].update(method_config=None))
        self.refused("the method and its configuration file disagree")

    def test_unrecorded_flag_is_refused(self):
        edit(self.run_dir, "manifest.json", lambda m: m["arguments"].pop("use_cuda_graph"))
        self.refused("['use_cuda_graph']")
        edit(self.run_dir, "manifest.json", lambda m: m["arguments"].update(use_cuda_graph=True, fast_mode=True))
        self.refused("['fast_mode']")

    def test_missing_step_is_refused(self):
        edit(self.run_dir, "steps.jsonl", lambda rows: rows[:9] + rows[10:])
        self.refused("step 10 is missing")

    def test_missing_frame_is_refused(self):
        with np.load(self.run_dir / "states-0000.npz") as data:
            kept = {name: np.delete(data[name], 9, axis=0) for name in data}
        np.savez(self.run_dir / "states-0000.npz", **kept)
        self.refused("states-0000.npz is missing or differs")
        seal(self.run_dir)
        self.refused("saved frames are not the published steps")

    def test_missing_geometry_frame_is_refused(self):
        edit(self.run_dir, "quality.jsonl", lambda rows: rows[24].update(geometry_checked=False))
        self.refused("geometry of step 25 was not inspected")

    def test_truncated_run_is_refused(self):
        edit(self.run_dir, "summary.json", lambda s: s.update(status="PARTIAL"))
        self.refused("truncated run")

    def test_hard_failure_fails(self):
        """A rolled-back last step is a failed gate, not an unreadable record."""

        def fail(rows):
            rows[-1].update(publication_status="HARD_FAILURE", stats_fresh=True, status="contact_overflow")

        edit(self.run_dir, "steps.jsonl", fail)
        with np.load(self.run_dir / "states-0000.npz") as data:
            kept = {name: data[name][:-1] for name in data}
        np.savez(self.run_dir / "states-0000.npz", **kept)
        edit(self.run_dir, "quality.jsonl", lambda rows: [*rows[:-2], {**rows[-1], "step": STEPS - 1}])
        counts = {"CONVERGED": STEPS - 1, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": 1}
        update = {"status": "HARD_FAILURE", "error": "overflow", "published_steps": STEPS - 1}
        edit(self.run_dir, "summary.json", lambda s: s.update(publication_counts=counts, **update))
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL", record["reasons"])
        self.assertIs(record["gates"]["hard_failures"]["pass"], False)

    def test_modified_gates_are_refused(self):
        with patch.object(criteria, "FIXTURES", self.root), patch.object(criteria, "ROOT", self.root):
            (self.root / criteria.FROZEN).write_text(json.dumps(self.gates))
            with (
                patch.object(criteria, "committed", lambda path: b"other"),
                self.assertRaisesRegex(criteria.Refused, "not the file committed at HEAD"),
            ):
                LOAD_GATES()
            with patch.object(criteria, "committed", lambda path: path.read_bytes()):
                self.assertEqual(LOAD_GATES()[0], self.gates)
                (self.root / criteria.FROZEN).write_text(json.dumps({**self.gates, "status": "DRAFT"}))
                with self.assertRaisesRegex(criteria.Refused, "status 'DRAFT'"):
                    LOAD_GATES()
                (self.root / criteria.FROZEN).unlink()
                with self.assertRaisesRegex(criteria.Refused, "no gate file"):
                    LOAD_GATES()

    def test_draft_gates_never_pass(self):
        self.gates["status"] = "DRAFT"
        record = self.judge()
        self.assertEqual((record["verdict"], record["reasons"]), ("DIAGNOSTIC", ["the limits are a draft"]))

    def test_nonacceptance_config_never_passes(self):
        changes = {
            "precision": "fp64",
            "use_cuda_graph": False,
            "geometry_stride": 5,
        }
        for name, value in changes.items():
            with self.subTest(name):
                shutil.rmtree(self.run_dir)
                shutil.copytree(Path(self.base.name) / "good", self.run_dir)
                edit(self.run_dir, "manifest.json", lambda m, n=name, v=value: m["arguments"].update({n: v}))
                if name == "geometry_stride":
                    self.refused("was not inspected as planned")
                    continue
                record = self.judge()
                self.assertEqual(record["verdict"], "DIAGNOSTIC")
                self.assertIn(name, record["reasons"][0])
        edit(self.run_dir, "manifest.json", lambda m: (m.update(device="cpu"), m["arguments"].update(device="cpu")))
        edit(self.run_dir, "manifest.json", lambda m: m["arguments"].update(geometry_stride=criteria.STRIDE))
        self.assertEqual(self.judge()["verdict"], "DIAGNOSTIC")

    def test_missing_hard_gate_is_fail(self):
        limits = {k: v for k, v in STACK_LIMITS.items() if k != "support_error"}
        self.gates["items"]["E1"] = {"limits": limits}
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL")
        self.assertIn("support_error", record["reasons"][0])

    def test_run_without_a_control_is_diagnostic(self):
        record = self.judge(control=False)
        self.assertEqual((record["verdict"], record["reasons"]), ("DIAGNOSTIC", ["no negative control was given"]))

    def test_control_that_passes_is_an_error(self):
        shutil.rmtree(self.control)
        write_stack(self.control, method="off")
        self.refused("do not see the change")

    def test_control_must_fail_every_gate_it_names(self):
        """Exchanged flat layers fail the passage gates and no intersection gate: not enough for a control."""
        shutil.rmtree(self.control)
        write_stack(self.control, method="off", exchanged=range(12, STEPS + 1))
        self.refused("does not fail ['inter_events_max']")

    def test_control_from_other_commit_is_refused(self):
        def other(manifest):
            manifest["identity"]["source_sha"] = manifest["identity_end"]["source_sha"] = "e" * 40

        edit(self.control, "manifest.json", other)
        self.refused("identity differs from the judge's checkout")

    def test_control_with_another_change_is_refused(self):
        edit(self.control, "manifest.json", lambda m: m["arguments"].update(precision="fp64"))
        self.refused("the control differs from the acceptance configuration")

    def test_layer_crossing_is_detected(self):
        shutil.rmtree(self.run_dir)
        write_stack(self.run_dir, crossing=(25,))
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL")
        self.assertGreater(record["values"]["inter_events_max"], 0)
        self.assertGreater(record["values"]["settled_inter_events"], 0)

    def test_exchanged_flat_layers_are_detected(self):
        """No inspected frame of two parallel sheets that changed places has an intersection."""
        self.run_dir = self.root / "exchanged"
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL")
        self.assertEqual(record["values"]["inter_events_max"], 0)
        self.assertEqual(record["values"]["inter_crossed_max"], 2 * 16)  # every vertex of both layers
        self.assertEqual(record["values"]["settled_crossed"], 2 * 16)
        failed = {name for name, gate in record["gates"].items() if not gate["pass"]}
        self.assertEqual(failed, {"inter_crossed_max", "settled_crossed", "passages"})

    def test_sheet_inside_the_support_is_detected(self):
        self.assertEqual(self.judge()["values"]["support_depth_m"], 0.0)
        shutil.rmtree(self.run_dir)
        write_stack(self.run_dir, lift=0.29)
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL")
        # The centers of the lower layer's middle triangles lie closest to the sphere's axis; its vertices are outside.
        self.assertGreater(record["values"]["support_center_depth_m"], 0.005)
        self.assertLess(record["values"]["support_center_depth_m"], 0.01)
        self.assertEqual(record["values"]["support_depth_m"], 0.0)

    def test_support_depth_tells_vertices_from_centers(self):
        """A vertex that hangs below the surface between the contact samples leaves the centers outside."""
        recipe = {"table": {"center_m": [0, 0, 0], "half_extents_m": [1, 1, 0.1]}}
        lying = np.array([[0, 0, 0.1], [0.3, 0, 0.1], [0, 0.3, 0.1]])
        poking = lying - [[0, 0, 0.003], [0, 0, -0.002], [0, 0, -0.002]]
        sunk = lying - [0, 0, 0.004]
        depth = criteria.support_depth(recipe, np.array([[0, 1, 2]]), [lying, poking, sunk])
        np.testing.assert_allclose(depth, [[0, 0], [0.003, 0], [0.004, 0.004]], atol=1e-15)

    def test_balance_gate_that_misses_a_wrong_weight_is_refused(self):
        """A limit above the 2 % error of the probe accepts wrong contact forces."""
        record = self.judge()
        self.assertEqual(
            {k: g["pass"] for k, g in record["probes"]["gates"].items()},
            dict.fromkeys(record["probes"]["gates"], False),
        )
        self.gates["items"]["E1"] = {"limits": {**STACK_LIMITS, "support_error": {"max": 0.03}}}
        self.refused("['support_error'] pass on a sheet that is wrong by 2%")

    def test_malformed_limit_is_refused(self):
        for name, limit in (
            ("area_ratio_min", {"max": 1.0}),
            ("support_error", {"min": 0}),
            ("support_error", {"max": "0.1"}),
            ("support_error", {"min": 0, "max": 1}),
            ("support_error", 0.1),
        ):
            with self.subTest(gate=name, limit=limit):
                self.gates["items"]["E1"] = {"limits": {**STACK_LIMITS, name: limit}}
                self.refused(f"the limit of {name}")

    def test_support_load_balances_weight(self):
        self.assertLess(self.judge()["values"]["support_error"], 1e-12)
        shutil.rmtree(self.run_dir)
        write_stack(self.run_dir, support=0.95)
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL")
        self.assertAlmostEqual(record["values"]["support_error"], 0.05)
        # Nothing accelerates the sheets, so the missing 5 % also breaks their momentum balance.
        self.assertAlmostEqual(record["values"]["momentum_imbalance"], 0.05)

    def test_dropped_contacts_fail(self):
        edit(
            self.run_dir, "steps.jsonl", lambda rows: rows[4].update(contact_counts={**ZERO_COUNTS, "cloth_dropped": 2})
        )
        record = self.judge()
        self.assertEqual((record["verdict"], record["values"]["contact_drops"]), ("FAIL", 2))
        edit(self.run_dir, "steps.jsonl", lambda rows: rows[4].update(contact_counts={}))
        record = self.judge()
        self.assertEqual((record["verdict"], record["values"]["contact_drops"]), ("FAIL", None))

    def test_feature_verdict_reads_the_stage_verdict(self):
        path = self.root / "verdict.json"
        expect = {"source_sha": HEAD, "precision": "fp32", "device": "cuda:0", "item": "E1"}
        for control, status in ((True, "PASS"), (False, "ERROR")):
            path.write_text(json.dumps(self.judge(control)))
            record = feature_verdict.verdict("cloth-stage", path, expect)
            self.assertEqual(record["status"], status, record["reason"])
        path.write_text(json.dumps(self.judge()))
        for item in ("E3-table", None):
            record = feature_verdict.verdict("cloth-stage", path, {**expect, "item": item})
            self.assertEqual(record["status"], "ERROR", item)
        self.gates["items"]["E1"] = {"limits": {**STACK_LIMITS, "support_error": {"max": -1.0}}}
        path.write_text(json.dumps(self.judge()))
        self.assertEqual(feature_verdict.verdict("cloth-stage", path, expect)["status"], "FAIL")
        path.write_text(json.dumps(self.judge()))
        self.assertEqual(
            feature_verdict.verdict("cloth-stage", path, {**expect, "source_sha": "0" * 40})["status"], "ERROR"
        )

    def test_frozen_gates_change_only_the_grouped_limits(self):
        old, new = (
            json.loads((criteria.FIXTURES / f"cloth_stage_gates_frozen_{version}.json").read_text())["items"]
            for version in ("v1", "v2")
        )
        self.assertEqual(set(old), set(new))
        for name, entry in new.items():
            grouped = set(entry.get("group", {}).get("reference", ()))
            changed = {gate for gate in old[name]["limits"] if entry["limits"][gate] != old[name]["limits"][gate]}
            self.assertEqual(changed, grouped, name)
            self.assertEqual(set(entry["limits"]), set(old[name]["limits"]))
            if grouped:
                self.assertEqual(entry["group"]["noise_m_s"], run_cloth_stack.SEED_NOISE)
                self.assertEqual(set(entry["group"]["environment"]), {"warp", "gpu", "driver"})


class TestClothSeedGroup(unittest.TestCase):
    """The runs of all seeds of a chaotic fall against the group of a reference commit."""

    SEEDS = 5

    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.base.cleanup)
        root = Path(cls.base.name)
        write_stack(root / "good")
        write_stack(root / "off", method="off", crossing=range(20, STEPS + 1))
        for seed in range(1, cls.SEEDS):
            shutil.copytree(root / "good", root / "group" / f"seed{seed}")
            cls.set_seed(root / "group" / f"seed{seed}", seed)

    @staticmethod
    def set_seed(folder, seed):
        edit(folder, "manifest.json", lambda m: m["arguments"].update(seed=seed))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        shutil.copytree(self.base.name, self.root, dirs_exist_ok=True)
        self.runs = [self.root / "good", *(self.root / "group" / f"seed{seed}" for seed in range(1, self.SEEDS))]
        reference = {"stopped_steps": [1, 2, 3, 4, 5], "area_ratio_min": [0.95, 0.96, 0.97, 0.98, 0.99]}
        group = {"noise_m_s": run_cloth_stack.SEED_NOISE, "level": 0.01, "reference": reference}
        group["environment"] = {"warp": "1.0", "gpu": "a GPU", "driver": "580.1"}
        self.entry = {"limits": {**STACK_LIMITS, "stopped_steps": {"max": 8}}, "group": group}
        gates = {"schema": criteria.GATES_SCHEMA, "status": "FROZEN", "items": {"E1": self.entry}}
        gate_file = self.root / criteria.FROZEN
        gate_file.write_text("{}")
        item = dataclasses.replace(criteria.ITEMS["E1"], steps=STEPS, seeds=self.SEEDS)
        for context in (
            patch.dict(criteria.ITEMS, {"E1": item}),
            patch.object(criteria, "run_identity", identity),
            patch.object(criteria, "load_gates", lambda: (gates, gate_file)),
        ):
            context.start()
            self.addCleanup(context.stop)

    @staticmethod
    def stop(folder, count):
        """Publish the last ``count`` steps as stopped."""

        def change(rows):
            for row in rows[len(rows) - count :]:
                row.update(publication_status="STOPPED_ACCEPTED", status="nonlinear_max_iterations")

        edit(folder, "steps.jsonl", change)
        counts = {"CONVERGED": STEPS - count, "STOPPED_ACCEPTED": count, "HARD_FAILURE": 0}
        edit(folder, "summary.json", lambda s: s.update(publication_counts=counts))

    def judge(self, group=True):
        return criteria.judge("E1", self.root / "good", self.root / "off", self.root / "group" if group else None)

    def refused(self, text):
        record = self.judge()
        self.assertEqual(record["verdict"], "REFUSED", record["reasons"])
        self.assertIn(text, record["reasons"][0])

    def test_group_like_the_reference_passes(self):
        for count, folder in enumerate(self.runs, 1):
            self.stop(folder, count)
        record = self.judge()
        self.assertEqual((record["verdict"], record["reasons"]), ("PASS", []))
        self.assertEqual(record["group"]["values"]["stopped_steps"]["runs"], [1, 2, 3, 4, 5])
        self.assertEqual(record["group"]["environment"], {"warp": "1.0", "gpu": "a GPU", "driver": "580.1"})
        self.assertGreater(record["gates"]["group_stopped_steps"]["value"], 0.5)
        self.assertEqual(record["gates"]["group_run_limits"], {"pass": True, "value": 0, "limit": {"max": 0}})
        # Every area of these runs keeps its rest value, above the whole reference: the good side of a lower limit.
        self.assertEqual(record["gates"]["group_area_ratio_min"]["value"], 1.0)

    def test_worse_group_fails(self):
        """Every run stops more often than any reference run, and none breaks the limit of a single run."""
        for folder in self.runs:
            self.stop(folder, 6)
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL")
        self.assertIn("['group_stopped_steps']", record["reasons"][0])
        self.assertAlmostEqual(record["gates"]["group_stopped_steps"]["value"], 1 / 252)

    def test_one_seed_that_breaks_a_limit_fails(self):
        shutil.rmtree(self.runs[3])
        write_stack(self.runs[3], crossing=[12])
        self.set_seed(self.runs[3], 3)
        record = self.judge()
        self.assertEqual(record["verdict"], "FAIL")
        self.assertIn("['group_run_limits']", record["reasons"][0])
        self.assertIn("inter_crossed_max", record["group"]["runs"][3]["failed"])
        self.assertEqual([bool(run["failed"]) for run in record["group"]["runs"]], [False] * 3 + [True, False])

    def test_group_that_was_not_run_is_diagnostic(self):
        record = self.judge(group=False)
        self.assertEqual((record["verdict"], record["reasons"]), ("DIAGNOSTIC", ["no seed group was given"]))

    def test_gate_file_and_item_agree_on_the_group(self):
        group = self.entry.pop("group")
        self.refused("has no reference group for E1")
        self.entry["group"] = group
        with patch.dict(criteria.ITEMS, {"E1": dataclasses.replace(criteria.ITEMS["E1"], seeds=1)}):
            self.refused("has a reference group for E1")
            del self.entry["group"]
            self.refused("judged on one run")

    def test_missing_or_repeated_seed_is_refused(self):
        shutil.rmtree(self.runs[4])
        self.refused("unreadable record")
        shutil.copytree(self.runs[3], self.runs[4])
        self.refused("seed4 differs from the acceptance configuration by")

    def test_seeded_run_is_not_the_judged_run(self):
        self.set_seed(self.root / "good", 1)
        record = self.judge()
        self.assertEqual(record["verdict"], "DIAGNOSTIC")
        self.assertIn("seed is 1, not 0", record["reasons"])

    def test_run_with_another_warp_or_gpu_is_refused(self):
        for key in ("warp", "gpu", "driver"):
            with self.subTest(key=key):

                def other(manifest, key=key):
                    manifest["environment"][key] = "another"

                self.setUp()
                edit(self.runs[2], "manifest.json", other)
                self.refused("seed2 ran with")
                self.setUp()
                edit(self.root / "off", "manifest.json", other)
                self.refused("the control ran with")
                self.setUp()
                for folder in (*self.runs, self.root / "off"):
                    edit(folder, "manifest.json", other)
                self.refused("the reference group ran with")
        for key in ("gpu", "driver"):
            with self.subTest(unknown=key):
                self.setUp()
                for folder in (*self.runs, self.root / "off"):
                    edit(folder, "manifest.json", lambda m, key=key: m["environment"].update({key: None}))
                self.refused("do not name their GPU and driver")

    def test_reference_with_other_noise_or_missing_values_is_refused(self):
        self.entry["group"]["noise_m_s"] = 2e-5
        self.refused("the reference group has noise of")
        self.entry["group"]["noise_m_s"] = run_cloth_stack.SEED_NOISE
        self.entry["group"]["reference"]["stopped_steps"] = [1, 2, 3, 4]
        self.refused("does not have 5 finite values")

    def test_rank_probability_is_exact(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            values, reference = rng.integers(0, 4, 4), rng.integers(0, 4, 5)  # many ties
            pooled = np.concatenate([values, reference])
            ranks = np.array([np.sum(pooled < v) + (np.sum(pooled == v) + 1) / 2 for v in pooled])
            sums = [ranks[list(chosen)].sum() for chosen in itertools.combinations(range(9), 4)]
            expected = np.mean(np.array(sums) >= ranks[:4].sum())
            self.assertAlmostEqual(criteria.worse_by_chance(values, reference), expected, places=12)
            self.assertAlmostEqual(criteria.worse_by_chance(-values, -reference, lower=True), expected, places=12)

    def test_seeded_scene_starts_with_its_noise(self):
        recipe = json.loads((criteria.FIXTURES / "cloth_stack_sphere_v1.json").read_text())
        recipe["cloth"].update(layers=1, cells_per_side=8, rotation_z_deg=[0])

        def velocity(seed):
            return run_cloth_stack.ClothStackScene(recipe, seed=seed).state.particle_qd.numpy()

        first = velocity(1)
        self.assertFalse(velocity(0).any())
        np.testing.assert_array_equal(first, velocity(1))
        self.assertTrue((first != velocity(2)).all())
        self.assertAlmostEqual(first.std() / run_cloth_stack.SEED_NOISE, 1, delta=0.2)
        with self.assertRaisesRegex(ValueError, "seed"):
            velocity(-1)


class TestClothCrossings(unittest.TestCase):
    """Passages of sheets through each other, followed between published frames."""

    @classmethod
    def setUpClass(cls):
        cls.sheet, cls.faces = _grid(4, 4, 0.4, 0.4)
        cls.count = len(cls.sheet)
        cls.triangles = np.vstack([cls.faces, cls.faces + cls.count])
        cls.owners = np.repeat([0, 1], len(cls.faces))

    def pair(self, height, shift=(0.0, 0.0)):
        return np.vstack([self.sheet, self.sheet + np.array([*shift, height])])

    def test_aligned_and_shifted_sheets_exchange_places(self):
        """Vertices that pass exactly at a vertex, on an edge or inside a triangle of the other sheet all count, also
        when a frame ends with the sheets in one plane; passing back clears them."""
        heights = (0.03, 0.01, 0.0, -0.01, -0.03, -0.01, 0.02)
        for shift, through in (((0.0, 0.0), 50), ((0.05, 0.0), 40), ((0.03, 0.017), 32)):
            with self.subTest(shift=shift):
                frames = [self.pair(h, shift) for h in heights]
                counts = follow(self.triangles, self.owners, frames[0], frames[1:])
                self.assertEqual(counts[:, 1].tolist(), [0] * 6)
                self.assertEqual((counts[0, 0], counts[-1, 0]), (0, 0))
                self.assertEqual(counts[2:5, 0].tolist(), [through] * 3)
                self.assertEqual(counts[:, 2].sum(), 2 * through)

    def test_motion_that_passes_nothing_counts_nothing(self):
        """Sheets that turn together, approach without contact, or pass beside each other."""
        generator = np.random.default_rng(5)
        rest = self.pair(0.02) + generator.normal(0, 1e-3, (2 * self.count, 3))
        frames = []
        for angle in np.linspace(0, 1.5, 12):
            turn = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
            frames.append(rest @ turn.T + [0, 0, 0.1 * angle])
        self.assertEqual(follow(self.triangles, self.owners, frames[0], frames[1:]).max(), 0)
        beside = [self.pair(h, (0.5, 0.0)) for h in (0.05, 0.0, -0.05)]
        self.assertEqual(follow(self.triangles, self.owners, beside[0], beside[1:]).max(), 0)

    def test_fold_through_itself_is_a_passage_of_its_own_layer(self):
        """The last column of a sheet is folded over and pushed through the first ones."""
        frames = []
        for height in (0.05, 0.02, -0.02):
            x = self.sheet.copy()
            row = np.isclose(x[:, 0], 0.4)
            x[row] = np.c_[np.full(row.sum(), 0.13), x[row, 1], np.full(row.sum(), height)]
            frames.append(x)
        counts = follow(self.faces, np.zeros(len(self.faces), int), frames[0], frames[1:])
        self.assertEqual(counts[0].tolist(), [0, 0, 0])
        self.assertEqual(counts[1, 0], 0)
        self.assertGreaterEqual(counts[1, 1], 5)

    def test_both_leaves_of_a_fold_in_one_step_show_as_passages(self):
        """A small patch passes a folded layer between two frames: no vertex ends beyond it, but each passed twice."""
        sheet, faces = _grid(8, 4, 0.8, 0.4)
        back = sheet[:, 0] > 0.41
        sheet[back] = np.c_[0.8 - sheet[back, 0], sheet[back, 1], np.full(back.sum(), 0.02)]
        patch = np.array([[0.13, 0.14, 0], [0.16, 0.14, 0], [0.14, 0.17, 0]])
        frames = [np.vstack([sheet, patch + np.array([0, 0, z])]) for z in (0.05, -0.03, 0.01)]
        triangles = np.vstack([faces, np.arange(3) + len(sheet)])
        owners = np.r_[np.zeros(len(faces), int), 1]
        self.assertEqual(follow(triangles, owners, frames[0], frames[1:]).tolist(), [[0, 0, 6], [3, 0, 3]])


LOAD_GATES = criteria.load_gates


class TestClothHangCriteria(unittest.TestCase):
    """Corner forces and energy of a short solver run, from the independent shell energy."""

    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.base.cleanup)
        recipe = json.loads((criteria.FIXTURES / cloth_perf_cases.HANG_RECIPE).read_text())
        # The CPU runs every scheduled PCG iteration; a 4 x 4 sheet needs far fewer than the recipe allows.
        recipe["solver"]["linear_max_iterations"] = 120
        recipe["duration_s"] = 12 * recipe["dt_s"]
        cls.item = dataclasses.replace(criteria.ITEMS["E2-40"], steps=12, arguments={"cells": 4, "held_corners": 2})
        cls.recipe = Path(cls.base.name) / "recipe.json"
        cls.recipe.write_text(json.dumps(recipe))
        cls.values = {}
        for held in (2, 1):
            folder = Path(cls.base.name) / f"held{held}"
            parser = argparse.ArgumentParser()
            cloth_contact_run.add_arguments(parser)
            args = parser.parse_args(["--recipe", str(cls.recipe), "--output", str(folder)])
            with (
                patch.object(cloth_contact_run, "run_identity", identity),
                patch.object(cloth_contact_run, "end_identity", identity),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = cloth_contact_run.execute(
                    lambda held=held: run_cloth_hang.ClothHangScene(recipe, cells=4, held_corners=held), args
                )
            assert code == 0
            manifest = json.loads((folder / "manifest.json").read_text())
            summary = json.loads((folder / "summary.json").read_text())
            rows, quality = (criteria.rows_of(folder / f"{n}.jsonl") for n in ("steps", "quality"))
            counts, published = criteria.check_rows(rows, quality, summary, 0.005, criteria.STRIDE)
            record = (folder, manifest, cls.item, rows, quality, counts, published)
            cls.values[held], probes = criteria.measure(*record)
            if held == 2:
                cls.probes, cls.record = probes, record

    def test_corner_reactions_balance_weight(self):
        gates = criteria.judge_values(self.values[2], self.item, {"limits": HANG_LIMITS})
        self.assertEqual({k: g["pass"] for k, g in gates.items()}, dict.fromkeys(criteria.HARD["hang"], True), gates)
        self.assertEqual(self.values[2]["held_drift_m"], 0.0)

    def test_wrong_corner_force_breaks_the_balance(self):
        """The same motion judged with a sheet of another stiffness than the one that was simulated."""
        self.assertGreater(self.probes["corner_imbalance"], HANG_LIMITS["corner_imbalance"]["max"])
        folder, manifest, *rest = self.record
        manifest = json.loads(json.dumps(manifest))
        manifest["scene"]["recipe"]["material"]["membrane_mu_N_m"] *= 1.1
        values, _ = criteria.measure(folder, manifest, *rest)
        self.assertGreater(values["corner_imbalance"], 3 * HANG_LIMITS["corner_imbalance"]["max"])

    def with_states(self, change):
        """The held run with ``change`` applied to its published positions and velocities."""
        load = criteria.load_states

        def changed(*args):
            states = {name: values.copy() for name, values in load(*args).items()}
            change(states)
            return states

        with patch.object(criteria, "load_states", changed):
            return criteria.measure(*self.record)[0]

    def test_energy_gained_in_one_step_is_detected(self):
        """A single faster step between two inspected frames, which later steps lose again."""

        def kick(states):
            states["v"][6] *= 1.05

        self.assertGreater(self.with_states(kick)["energy_increase"], 10 * HANG_LIMITS["energy_increase"]["max"])

    def test_collapsed_triangle_fails_without_a_value(self):
        def collapse(states):
            states["x"][8, 1] = states["x"][8, 0]

        values = self.with_states(collapse)
        self.assertIsNone(values["energy_increase"])
        gates = criteria.judge_values(values, self.item, {"limits": HANG_LIMITS})
        self.assertIsNone(gates["energy_increase"]["pass"])

    def test_shell_energy_of_a_sheet_matches_the_oracle(self):
        sheet, faces = _grid(3, 3, 0.3, 0.3)
        generator = np.random.default_rng(3)
        x = sheet + generator.normal(0, 0.01, sheet.shape)
        stencils, material = criteria.stencils_of(faces, len(sheet)), (350.0, 500.0, 2e-5, 1e-5)
        expected = sum(shell_energy(sheet[ids], x[ids], material, boundary=flags).sum() for ids, flags in stencils)
        np.testing.assert_allclose(criteria.shell_energies(sheet, stencils, material, [x]), [expected], rtol=1e-12)

    def test_released_corner_fails_its_gates(self):
        gates = criteria.judge_values(self.values[1], self.item, {"limits": HANG_LIMITS})
        for name in self.item.control[1]:
            self.assertIs(gates[name]["pass"], False, name)

    def test_grid_is_symmetric_and_invalid_input_is_refused(self):
        points, faces = run_cloth_hang.cross_grid(4, 0.3)
        self.assertEqual((points.shape, faces.shape), ((25, 3), (32, 3)))
        normals = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
        self.assertTrue(np.all(normals[:, 2] > 0))
        for cells, width in ((1, 0.3), (4.0, 0.3), (4, 0.0), (4, float("nan"))):
            with self.assertRaises(ValueError):
                run_cloth_hang.cross_grid(cells, width)
        recipe = json.loads(self.recipe.read_text())
        with self.assertRaisesRegex(ValueError, "one or two held corners"):
            run_cloth_hang.ClothHangScene(recipe, cells=4, held_corners=3)
        with self.assertRaisesRegex(ValueError, "integral planned step count"):
            run_cloth_hang.ClothHangScene({**recipe, "duration_s": 0.0123}, cells=4)


class TestClothTraceScenes(unittest.TestCase):
    """Activity rules of the cloth bitwise traces."""

    def trace(self, activity, *, rolled_back_at=None):
        """Trace a mock sphere stack whose step ``i`` reports ``activity[i]``."""
        steps = [dict(row) for row in activity]

        def factory(device, precision, graph):
            solver = types.SimpleNamespace(_step_generation=0, last_stats=None)

            def advance():
                solver._step_generation += 1
                back = solver._step_generation == rolled_back_at
                solver.last_stats = types.SimpleNamespace(rolled_back=back, variational={})

            return solver, types.SimpleNamespace(), advance, lambda stats: steps[solver._step_generation - 1]

        with (
            patch.dict(trace.SCENES, {"cloth-stack-sphere": (factory, "cloth")}),
            patch.object(trace, "step_record", lambda solver, state: {"state": "s"}),
            patch.object(trace, "state_array_names", lambda state: []),
        ):
            report = trace.trace(["cloth-stack-sphere"], len(steps), ["cuda:0"])
        return report["scenes"]["cloth-stack-sphere/cuda:0/fp32"]

    FULL = types.MappingProxyType(
        {"cloth_contacts": 5, "shape_contacts": 3, "stopped_steps": 1, "retries": 1, "rejected_trials": 1}
    )

    def test_trace_with_every_activity_is_traced(self):
        entry = self.trace([dict.fromkeys(self.FULL, 0), self.FULL])
        self.assertEqual(entry["status"], "TRACED", entry.get("error"))
        self.assertEqual(entry["activity"]["stopped_steps"], {"steps_active": 1, "steps": 2, "max": 1})

    def test_trace_without_one_activity_is_inactive(self):
        for name in self.FULL:
            with self.subTest(name):
                entry = self.trace([{**self.FULL, name: 0}] * 2)
                self.assertEqual(entry["status"], "INACTIVE")
                self.assertIn(f"{name} > 0 on 0 of 2 steps", entry["error"])

    def test_cloth_trace_ends_at_a_rollback(self):
        entry = self.trace([self.FULL] * 4, rolled_back_at=3)
        self.assertEqual((entry["stopped_at_rollback"], len(entry["records"])), (3, 3))
        # The activity of the rolled-back step does not count.
        self.assertEqual(entry["activity"]["stopped_steps"]["steps_active"], 2)

    def test_scene_tables_cover_every_case(self):
        self.assertEqual(sorted(trace.CLOTH_SCENES.values()), sorted(cloth_perf_cases.CASES))
        for name, case in trace.CLOTH_SCENES.items():
            self.assertIn(name, trace.OPT_IN_SCENES)
            for path, owner in trace.SCENE_INPUTS[name]:
                self.assertTrue((criteria.ROOT / path).is_file(), path)
                self.assertEqual(owner, "checkout")
            if not case.startswith("hang"):
                self.assertIn(("cloth_contacts", "any"), trace.REQUIRED_ACTIVITY[name])
        self.assertEqual(trace.default_steps("cloth-stack-sphere", "cuda:0"), 750)
        self.assertTrue(cloth_perf_cases.needs_cuda("stack-sphere-mesh"))
        self.assertFalse(cloth_perf_cases.needs_cuda("stack-sphere"))
        for call in (cloth_perf_cases.fixtures, cloth_perf_cases.needs_cuda):
            with self.assertRaisesRegex(ValueError, "Unknown cloth case 'x'"):
                call("x")

    def test_activity_of_a_sheet_without_contact(self):
        """A hanging sheet has no cloth contact to ask for its counts."""
        recipe = json.loads((criteria.FIXTURES / cloth_perf_cases.HANG_RECIPE).read_text())
        run = cloth_perf_cases.ClothRun(run_cloth_hang.ClothHangScene(recipe, cells=2), 1)
        run.step()
        activity = cloth_perf_cases.activity(run)
        self.assertEqual((activity["cloth_contacts"], activity["shape_contacts"]), (0, 0))
        self.assertEqual(activity["stopped_steps"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
