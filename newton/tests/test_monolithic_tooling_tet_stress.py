# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Offline judge and runner contract of the tet stress E2E (P10d plan section 5); NumPy only, CPU."""

import copy
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton
from scripts.monolithic_reference import feature_verdict, run_tet_stress, tet_benchmarks
from scripts.monolithic_reference import tet_stress_criteria as C
from scripts.monolithic_reference.tet_oracle import material
from scripts.monolithic_reference.tet_stress_scenes import twist_about_x

FIXTURES = "scripts/monolithic_reference/fixtures"
SIZE = (0.5, 0.05, 0.05)
CENTER = (0.025, 0.025)
E1_RECIPE = {
    "schema_version": 1,
    "status": "frozen",
    "scene": "E1",
    "size_m": list(SIZE),
    "cells": [[4, 1, 1], [8, 2, 2], [16, 4, 4]],
    "material": {"model": "smith_log_stabilized", "mu_pa": 1.0e6, "lambda_pa": 0.0, "density_kg_m3": 1000.0},
    "dt_s": 0.1,
    "frame_stride": 1,
    "phases": [
        {"name": "small", "steps": 2, "end_angle_rad": 0.05},
        {"name": "small-hold", "steps": 2, "end_angle_rad": 0.05},
        {"name": "ramp", "steps": 2, "end_angle_rad": 0.3},
        {"name": "hold", "steps": 2, "end_angle_rad": 0.3},
    ],
}
E2_RECIPE = {
    "schema_version": 1,
    "status": "frozen",
    "scene": "E2",
    "height_m": 0.1,
    "material": {"model": "smith_log_stabilized", "young_pa": 1.0e5, "poisson": 0.3, "density_kg_m3": 1000.0},
    "meshes": {"10k": {"path": "data/tet/armadillo/10k.npz", "sha256": None}},
    "frame_stride": 1,
    "phases": [
        {"name": "stretch", "steps": 2, "span_factor": 1.2},
        {"name": "hold", "steps": 2, "span_factor": 1.2},
        {"name": "return", "steps": 2, "span_factor": 1.0},
        {"name": "settle", "steps": 2, "span_factor": 1.0},
    ],
}
GATES = {
    "schema_version": 1,
    "status": "frozen",
    "hard_gates": {"E1": list(C.REQUIRED_GATES["E1"]), "E2": list(C.REQUIRED_GATES["E2"])},
    "hard_failure_max": 0,
    "min_det_f": {"min": 0.2},
    "self_intersection": {"max": 0},
    "twist_tracking": {"max_abs_rad": 1.0e-3},
    # Synthetic helix fields on 1-4 cell sections are far from the converged torque: loose limits here.
    "saint_venant": {
        "phase": "small-hold",
        "mid_span": [0.25, 0.75],
        "extrapolated_relative_error": 100.0,
        "minimum_observed_order": -100.0,
        "shear_modulus_controls": [],
    },
    "reaction_balance": {"phases": ["small-hold", "hold"], "relative_max": 100.0, "absolute_floor_n_m": 1.0e-3},
    "recovery": {"phase": "settle", "max_height_fraction": 0.01},
    "energy": {
        "phases": {"E1": ["small-hold", "hold"], "E2": ["hold", "settle"], "B": ["all"]},
        "frame_increment_abs_J": 1.0e-6,
        "frame_increment_rel": 1.0e-4,
    },
}
METHOD = {"schema_version": 1, "status": "draft", "preconditioner": {"method": "sgs", "sweeps": 1}}
CLEAN_JUDGE = {
    "file": "judge",
    "sha256": "0",
    "inputs_sha256": {},
    "source_sha": "0",
    "file_status": "",
    "newton": str(Path(newton.__file__).resolve()),
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _grid(cells, size):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_soft_grid(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=cells[0],
        dim_y=cells[1],
        dim_z=cells[2],
        cell_x=size[0] / cells[0],
        cell_y=size[1] / cells[1],
        cell_z=size[2] / cells[2],
        density=1000.0,
        k_mu=1.0e6,
        k_lambda=0.0,
        k_damp=0.0,
    )
    return np.asarray(builder.particle_q, dtype=float), np.asarray(builder.tet_indices, dtype=np.int64).reshape(-1, 4)


def _topology(rest, tets, fixed, *, mu, lam, gravity=(0.0, 0.0, 0.0)):
    dm = np.stack([rest[tets[:, k]] - rest[tets[:, 0]] for k in (1, 2, 3)], axis=-1)
    return {
        "rest_positions": rest,
        "start_positions": rest,
        "tet_indices": tets,
        "tet_mu": np.full(len(tets), mu),
        "tet_lambda": np.full(len(tets), lam),
        "tet_poses": np.linalg.inv(dm),
        "particle_mass": np.ones(len(rest)),
        "fixed": fixed,
        "density": np.array([1000.0]),
        "gravity": np.asarray(gravity, dtype=float),
        "dt": np.array([0.1]),
    }


class _Repo:
    """A throwaway git repository holding the committed recipes, gates, method and asset list of a run."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / FIXTURES).mkdir(parents=True)
        (self.root / "newton").mkdir()
        (self.root / "newton/__init__.py").write_text("")
        (self.root / "asset/monolithic").mkdir(parents=True)
        self.mesh = b"armadillo mesh bytes"
        self.provenance = b'{"source": "Stanford 3D Scanning Repository"}'
        listing = f"{_sha(self.mesh)}  data/tet/armadillo/10k.npz\n{_sha(self.provenance)}  data/tet/armadillo/provenance.json\n"
        (self.root / "asset/monolithic/files.sha256").write_text(listing)
        e2 = copy.deepcopy(E2_RECIPE)
        e2["meshes"]["10k"]["sha256"] = _sha(self.mesh)
        self.recipes = {"E1": E1_RECIPE, "E2": e2, "E1-draft": {**E1_RECIPE, "status": "draft"}}
        for name, recipe in self.recipes.items():
            self.write(f"{FIXTURES}/{name}.json", recipe)
        self.write(f"{FIXTURES}/gates.json", GATES)
        self.write(
            f"{FIXTURES}/gates-no-balance.json",
            {
                **GATES,
                "hard_gates": {
                    "E1": [g for g in GATES["hard_gates"]["E1"] if g != "reaction_balance"],
                    "E2": GATES["hard_gates"]["E2"],
                },
            },
        )
        self.write(f"{FIXTURES}/method.json", METHOD)
        for command in (
            ["init", "-q"],
            ["add", "-A"],
            ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
        ):
            subprocess.run(["git", *command], cwd=self.root, check=True, capture_output=True)
        self.sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()

    def write(self, relative, value):
        path = self.root / relative
        path.write_text(json.dumps(value, indent=1) + "\n")
        return path

    def gates(self, name="gates"):
        return self.root / FIXTURES / f"{name}.json"

    def manifest(self, scene, recipe_name, **arguments):
        recipe_path = f"{FIXTURES}/{recipe_name}.json"
        data = (self.root / recipe_path).read_bytes()
        args = dict.fromkeys(C.ARGUMENTS)
        args.update(
            scene=scene,
            recipe=str(self.root / recipe_path),
            precision="fp32",
            device="cuda:0",
            graph=True,
            pcg_mode="production",
            target="recipe",
            timing=False,
            output="out",
        )
        args.update(arguments)
        identity = {
            "source_sha": self.sha,
            "tree": "tree",
            "clean": True,
            "code_sha256": "code",
            "newton": "newton/__init__.py",
            "inputs": {},
        }
        return {
            "schema_version": 1,
            "status": "COMPLETE",
            "source": str(self.root),
            "source_sha": self.sha,
            "git_status": "",
            "untracked_files_sha256": {},
            "arguments": args,
            "recipe": json.loads(data),
            "recipe_path": recipe_path,
            "recipe_sha256": _sha(data),
            "case_spec": None,
            "method": None,
            "method_path": None,
            "method_sha256": None,
            "asset": None,
            "frame_stride": 1,
            "identity_start": identity,
            "identity_end": dict(identity),
            "source_files_changed_during_run": [],
            "environment": {"newton": str(self.root / "newton/__init__.py")},
            "device": args["device"],
            "solver_precision": args["precision"],
            "solver_material_model": "smith_log_stabilized",
            "solver_preconditioner": None,
        }


def write_run(directory, manifest, topology, frames, *, rows=None, summary=None):
    """Write a record in the runner's layout: frames is a list of (step, x, v) with the initial frame first."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    published = int(frames[-1][0])
    rows = (
        rows
        if rows is not None
        else [
            {
                "request": i,
                "step": i + 1,
                "publication_status": "CONVERGED",
                "graph_captures": 2,
                "graph_replays": 2 + 3 * (i + 1),
            }
            for i in range(published)
        ]
    )
    step0, x0, v0 = frames[0]
    np.savez_compressed(directory / "initial.npz", step=np.int64(step0), x=x0, v=v0)
    np.savez_compressed(
        directory / "frames-0000.npz",
        step=np.array([f[0] for f in frames[1:]], dtype=np.int64),
        x=np.stack([f[1] for f in frames[1:]]),
        v=np.stack([f[2] for f in frames[1:]]),
    )
    np.savez_compressed(directory / "topology.npz", **topology)
    base = {
        "status": "COMPLETE",
        "published_steps": published,
        "attempted_requests": len(rows),
        "publication_counts": {"CONVERGED": published, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": 0},
        "stopped_steps": [],
        "counters": {},
        "chunks": ["frames-0000.npz"],
    }
    base.update(summary or {})
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "summary.json").write_text(json.dumps(base))
    (directory / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return directory


def beam_frames(recipe, rest, *, angle_scale=1.0):
    """Helix frames of the twisting beam that follow the recipe angle at the tip."""
    steps = sum(int(p["steps"]) for p in recipe["phases"])
    frames = []
    for step in range(steps + 1):
        angle = angle_scale * C.scheduled_value(recipe, "end_angle_rad", step)
        x = twist_about_x(rest, angle * rest[:, 0] / SIZE[0], CENTER)
        frames.append((step, x, np.zeros_like(rest)))
    return frames


class _JudgeCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.repo = _Repo(Path(cls._tmp.name) / "repo")
        cls.beams = {}
        for cells in E1_RECIPE["cells"]:
            rest, tets = _grid(cells, SIZE)
            tol = 1e-6 * SIZE[0]
            fixed = (rest[:, 0] < tol) | (rest[:, 0] > SIZE[0] - tol)
            cls.beams[tuple(cells)] = (rest, tets, fixed)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(dir=self._tmp.name))
        patcher = mock.patch.object(C, "evaluator_identity", return_value=dict(CLEAN_JUDGE))
        patcher.start()
        self.addCleanup(patcher.stop)

    def e1_runs(self, *, recipe_name="E1", edit=None, frames_edit=None, **arguments):
        """The three E1 mesh runs; ``edit(manifest, topology, cells)`` and ``frames_edit`` alter them."""
        runs = []
        recipe = self.repo.recipes[recipe_name]
        batch = Path(tempfile.mkdtemp(dir=self.work))
        for cells, (rest, tets, fixed) in self.beams.items():
            manifest = self.repo.manifest("E1", recipe_name, cells=list(cells), **arguments)
            topology = _topology(rest, tets, fixed, mu=1.0e6, lam=0.0)
            frames = beam_frames(recipe, rest)
            if frames_edit is not None:
                frames = frames_edit(frames, cells)
            if edit is not None:
                edit(manifest, topology, cells)
            runs.append(write_run(batch / f"{cells[0]}", manifest, topology, frames))
        return [C.load_run(r) for r in runs]

    def judge(self, scene, runs, gates="gates", **kwargs):
        criteria, _series = C.evaluate(scene, runs, self.repo.gates(gates), **kwargs)
        return criteria


class TestTetStressBinding(_JudgeCase):
    def test_baseline_synthetic_run_passes(self):
        criteria = self.judge("E1", self.e1_runs())
        self.assertEqual(criteria["verdict"], "PASS", (criteria["refusals"], criteria["missing_gates"]))

    def test_dirty_tree_is_refused(self):
        def edit(manifest, _topology, _cells):
            manifest["git_status"] = " M newton/_src/solvers/monolithic/solver_monolithic.py"
            manifest["identity_start"]["clean"] = False

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "DIRTY_SOURCE"))

    def test_source_change_during_run_is_refused(self):
        def edit(manifest, _topology, _cells):
            manifest["identity_end"]["code_sha256"] = "changed"

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "SOURCE_CHANGED"))

    def test_missing_end_identity_is_refused(self):
        criteria = self.judge("E1", self.e1_runs(edit=lambda m, _t, _c: m.pop("identity_end")))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MISSING_END_IDENTITY"))

    def test_verdict_records_judge_digest(self):
        mock.patch.stopall()
        identity = C.evaluator_identity()
        self.assertEqual(identity["sha256"], hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest())
        self.assertIn("tet_contact_criteria.py", identity["inputs_sha256"])
        self.assertEqual(identity["newton"], str(Path(newton.__file__).resolve()))
        criteria = self.judge("E1", self.e1_runs())
        self.assertEqual(criteria["evaluator"]["sha256"], identity["sha256"])
        if identity["file_status"]:
            self.assertNotEqual(criteria["verdict"], "PASS")  # a modified judge never passes

    def test_foreign_newton_import_is_refused(self):
        def edit(manifest, _topology, _cells):
            manifest["environment"]["newton"] = "/elsewhere/newton/__init__.py"

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "FOREIGN_NEWTON"))

    def test_modified_recipe_copy_is_refused(self):
        def edit(manifest, _topology, _cells):
            manifest["recipe"]["material"]["mu_pa"] = 1.1e6

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual(criteria["verdict"], "REFUSED")
        self.assertIn("MODIFIED_RECIPE", [r["label"] for r in criteria["refusals"]])

    def test_modified_gates_copy_is_refused(self):
        runs = self.e1_runs()
        copy_path = self.work / "gates.json"
        copy_path.write_bytes(self.repo.gates().read_bytes())  # an exact copy outside the run's tree
        criteria, _ = C.evaluate("E1", runs, copy_path)
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MODIFIED_GATES"))
        edited = self.repo.write(f"{FIXTURES}/gates.json", {**GATES, "min_det_f": {"min": 0.0}})
        try:
            criteria, _ = C.evaluate("E1", runs, edited)  # the committed path, uncommitted bytes
            self.assertEqual(criteria["refusal"], "MODIFIED_GATES")
        finally:
            subprocess.run(["git", "checkout", "--", FIXTURES], cwd=self.repo.root, check=True)

    def test_draft_recipe_never_passes(self):
        criteria = self.judge("E1", self.e1_runs(recipe_name="E1-draft"))
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertIn("recipe status 'draft'", criteria["diagnostic_reasons"])

    def test_missing_method_sidecar_is_refused(self):
        criteria = self.judge("E1", self.e1_runs(preconditioner='{"method": "sgs", "sweeps": 1}'))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MISSING_METHOD"))

    def test_preconditioner_mismatch_with_method_is_refused(self):
        method_bytes = (self.repo.root / FIXTURES / "method.json").read_bytes()

        def edit(manifest, _topology, _cells):
            manifest.update(
                method=json.loads(method_bytes), method_path=f"{FIXTURES}/method.json", method_sha256=_sha(method_bytes)
            )

        matching = self.judge("E1", self.e1_runs(edit=edit, preconditioner='{"method": "sgs", "sweeps": 1}'))
        self.assertIsNone(matching["refusal"], matching["refusals"])
        criteria = self.judge("E1", self.e1_runs(edit=edit, preconditioner='{"method": "sgs", "sweeps": 2}'))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "PRECONDITIONER_MISMATCH"))

    def test_material_mismatch_is_refused(self):
        def edit(_manifest, topology, _cells):
            topology["tet_mu"] = topology["tet_mu"] * 1.1

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MATERIAL_MISMATCH"))

    def test_rest_shape_must_give_the_model_poses(self):
        def edit(_manifest, topology, _cells):
            topology["tet_poses"] = topology["tet_poses"] * 1.01

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual(criteria["refusal"], "MATERIAL_MISMATCH")

    def test_fp64_run_is_diagnostic(self):
        criteria = self.judge(
            "E1", self.e1_runs(precision="fp64", edit=lambda m, _t, _c: m.update(solver_precision="fp64"))
        )
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertTrue(any("precision fp64" in r for r in criteria["diagnostic_reasons"]))

    def test_eager_run_is_diagnostic(self):
        criteria = self.judge("E1", self.e1_runs(graph=False))
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertTrue(any("eager" in r for r in criteria["diagnostic_reasons"]))

    def test_graph_without_replays_is_diagnostic(self):
        runs = self.e1_runs()
        for run in runs:
            for row in run.steps:
                row["graph_replays"] = row["graph_captures"]
        criteria = self.judge("E1", runs)
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")

    def test_nonacceptance_config_never_passes(self):
        criteria = self.judge(
            "E1", self.e1_runs(device="cpu", graph=False, edit=lambda m, _t, _c: m.update(device="cpu"))
        )
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")

    def test_unrecorded_flag_is_refused(self):
        def edit(manifest, _topology, _cells):
            manifest["arguments"]["contact_scale"] = 2.0

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "UNRECORDED_FLAG"))
        dropped = self.judge("E1", self.e1_runs(edit=lambda m, _t, _c: m["arguments"].pop("timing")))
        self.assertEqual(dropped["refusal"], "UNRECORDED_FLAG")

    def test_configuration_must_match_the_solver(self):
        criteria = self.judge("E1", self.e1_runs(edit=lambda m, _t, _c: m.update(solver_precision="fp64")))
        self.assertEqual(criteria["refusal"], "CONFIGURATION_MISMATCH")

    def test_missing_step_is_refused(self):
        runs = self.e1_runs()
        del runs[0].steps[3]
        criteria = self.judge("E1", runs)
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "BROKEN_RECORD"))

    def test_missing_frame_is_refused(self):
        criteria = self.judge("E1", self.e1_runs(frames_edit=lambda frames, _cells: frames[:4] + frames[5:]))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "BROKEN_RECORD"))

    def test_truncated_run_is_refused(self):
        runs = self.e1_runs()
        directory = runs[2].directory
        summary = json.loads((directory / "summary.json").read_text())
        summary.update(status="PARTIAL", published_steps=6, attempted_requests=6)
        (directory / "summary.json").write_text(json.dumps(summary))
        rows = (directory / "steps.jsonl").read_text().splitlines()[:6]
        (directory / "steps.jsonl").write_text("".join(r + "\n" for r in rows))
        with np.load(directory / "frames-0000.npz") as data:
            parts = {k: data[k][:6] for k in data.files}
        np.savez_compressed(directory / "frames-0000.npz", **parts)
        runs[2] = C.load_run(directory)
        criteria = self.judge("E1", runs)
        self.assertEqual(criteria["verdict"], "REFUSED")
        self.assertIn("TRUNCATED_RUN", [r["label"] for r in criteria["refusals"]])

    def test_mixed_meshes_are_refused(self):
        runs = self.e1_runs()
        criteria = self.judge("E1", runs[:2])
        self.assertEqual(criteria["verdict"], "REFUSED")
        self.assertIn("MIXED_RUNS", [r["label"] for r in criteria["refusals"]])

    def test_hard_failure_is_fail(self):
        runs = self.e1_runs()
        directory = runs[0].directory
        summary = json.loads((directory / "summary.json").read_text())
        summary["publication_counts"]["HARD_FAILURE"] = 1
        (directory / "summary.json").write_text(json.dumps(summary))
        runs[0] = C.load_run(directory)
        criteria = self.judge("E1", runs)
        self.assertEqual(criteria["verdict"], "FAIL")
        self.assertFalse(criteria["gates"]["hard_failures"]["pass"])

    def test_missing_hard_gate_is_fail(self):
        criteria = self.judge("E1", self.e1_runs(), gates="gates-no-balance")
        self.assertEqual(criteria["verdict"], "FAIL")
        self.assertIn("reaction_balance", criteria["missing_gates"])

    def test_unknown_gates_field_is_an_error(self):
        path = self.work / "unknown.json"
        path.write_text(json.dumps({**GATES, "energy": {**GATES["energy"], "window": 3}}))
        with self.assertRaisesRegex(ValueError, "energy.window"):
            C.evaluate("E1", self.e1_runs(), path)


class TestTetStressControls(_JudgeCase):
    def _control(self, *, angle_scale=0.0, sha=None, reason=None):
        rest, tets, fixed = self.beams[(4, 1, 1)]
        manifest = self.repo.manifest("E1", "E1", cells=[4, 1, 1], target="static")
        if sha is not None:
            manifest["source_sha"] = manifest["identity_start"]["source_sha"] = sha
            manifest["identity_end"]["source_sha"] = sha
        frames = beam_frames(E1_RECIPE, rest, angle_scale=angle_scale)
        directory = write_run(
            self.work / f"control-{angle_scale}-{sha}",
            manifest,
            _topology(rest, tets, fixed, mu=1.0e6, lam=0.0),
            frames,
        )
        return {
            "run": str(directory),
            "gate": "twist_tracking",
            "proves": "the angle gate sees a static target",
            "reason": reason,
        }

    def test_failing_control_is_recorded(self):
        criteria = self.judge("E1", self.e1_runs(), controls=[self._control()])
        self.assertEqual(criteria["verdict"], "PASS", criteria["refusals"])
        self.assertFalse(criteria["controls"][0]["gate_result"]["pass"])
        self.assertEqual(criteria["controls"][0]["source_sha"], self.repo.sha)

    def test_control_that_passes_is_an_error(self):
        criteria = self.judge("E1", self.e1_runs(), controls=[self._control(angle_scale=1.0)])
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_PASSED"))

    def test_control_from_unrecorded_commit_is_refused(self):
        unknown = self._control(sha="0" * 40)
        criteria = self.judge("E1", self.e1_runs(), controls=[unknown])
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_UNRECORDED_COMMIT"))


class TestTetStressPhysics(_JudgeCase):
    def test_forces_match_tet_oracle(self):
        rng = np.random.default_rng(3)
        rest, tets = _grid((2, 2, 2), (0.1, 0.1, 0.1))
        x = rest + 0.01 * rng.standard_normal(rest.shape)
        for model in C.MATERIAL_MODELS:
            mech = C.Mechanics(_topology(rest, tets, None, mu=1.0e6, lam=3.0e5), model)
            gradient = np.zeros_like(rest)
            for ids in tets:
                dm = np.stack([rest[ids[k]] - rest[ids[0]] for k in (1, 2, 3)], axis=-1)
                ds = np.stack([x[ids[k]] - x[ids[0]] for k in (1, 2, 3)], axis=-1)
                inv = np.linalg.inv(dm)
                _e, stress, _h = material(ds @ inv, 1.0e6, 3.0e5, model == "smith_log_stabilized")
                columns = abs(np.linalg.det(dm)) / 6 * stress @ inv.T
                gradient[ids[1:]] += columns.T
                gradient[ids[0]] -= columns.sum(axis=1)
            np.testing.assert_allclose(mech.forces(x), -gradient, rtol=0, atol=1e-12 * np.abs(gradient).max())

    def test_torque_matches_saint_venant_on_analytic_twist(self):
        # Saint-Venant displacement of a square bar (rotation plus the exact warping series) at a small rate.
        size, rate, ratios = (0.1, 0.05, 0.05), 1.0e-3, []
        half = size[1] / 2
        for n in (8, 16):
            rest, tets = _grid((n, n, n), size)
            y, z, xs = rest[:, 1] - half, rest[:, 2] - half, rest[:, 0]
            series = sum(
                (-1) ** k
                / (2 * k + 1) ** 3
                * np.sin((2 * k + 1) * np.pi * y / (2 * half))
                * np.sinh((2 * k + 1) * np.pi * z / (2 * half))
                / np.cosh((2 * k + 1) * np.pi / 2)
                for k in range(40)
            )
            warp = y * z - 32 * half**2 / np.pi**3 * series
            x = rest + np.stack([rate * warp, -rate * xs * z, rate * xs * y], axis=1)
            mech = C.Mechanics(_topology(rest, tets, None, mu=1.0e6, lam=0.0), "smith_log_stabilized")
            force = mech.forces(x)
            tip = np.flatnonzero(xs > size[0] - 1e-9)
            root = np.flatnonzero(xs < 1e-9)
            torque = C.axis_torque(x, force, tip, (half, half))
            self.assertAlmostEqual(C.axis_torque(x, force, root, (half, half)) / torque, -1.0, places=5)
            ratios.append(torque / (1.0e6 * C.torsion_constant(size[1], size[2]) * rate))
        # The P1 interpolant of the exact field is stiffer and converges at second order (1.18, 1.05).
        self.assertGreater(ratios[1], 1.0)
        self.assertLess(ratios[1], 1.06)
        self.assertGreater((ratios[0] - 1) / (ratios[1] - 1), 3.5)
        self.assertAlmostEqual(C.torsion_constant(1.0, 1.0), 0.140577, places=6)

    def test_mid_span_twist_rate_fit(self):
        rest, _tets = _grid((40, 2, 2), SIZE)
        s = rest[:, 0] / SIZE[0]
        # Uniform rate 2 pi / L in the middle, stiffened ends (rate halved within L/8 of each end).
        profile = np.interp(s, [0, 0.125, 0.875, 1], [0, 0.0625, 0.9375, 1.0])
        x = twist_about_x(rest, 2 * np.pi * profile, CENTER)
        xs, theta = C.section_angles(rest, x, CENTER)
        self.assertAlmostEqual(theta[-1], 2 * np.pi, places=9)  # unwrapped past pi
        expected = 2 * np.pi * (0.9375 - 0.0625) / (0.75 * SIZE[0])
        self.assertAlmostEqual(C.twist_rate(xs, theta, SIZE[0], (0.25, 0.75)), expected, places=7)
        with self.assertRaisesRegex(ValueError, "Fewer than two"):
            C.twist_rate(xs, theta, SIZE[0], (0.5, 0.5))

    def test_reaction_balance_detects_unbalanced_end(self):
        gates = copy.deepcopy(GATES)
        gates["reaction_balance"]["relative_max"] = 0.05
        self.repo.write(f"{FIXTURES}/gates.json", gates)
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "tight"],
            cwd=self.repo.root,
            check=True,
            capture_output=True,
        )
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.repo.root, text=True).strip()
        try:

            def edit(manifest, _topology, _cells):
                for identity in (manifest, manifest["identity_start"], manifest["identity_end"]):
                    identity["source_sha"] = sha

            def kick(frames, cells):
                # Interior sections near the tip over-rotated: the interior is not in equilibrium.
                rest = self.beams[tuple(cells)][0]
                near = (rest[:, 0] > 0.6 * SIZE[0]) & (rest[:, 0] < SIZE[0] - 1e-6)
                out = []
                for step, x, v in frames:
                    kicked = twist_about_x(x, np.where(near, 0.2, 0.0), CENTER) if step >= 3 else x
                    out.append((step, kicked, v))
                return out

            balanced = self.judge("E1", self.e1_runs(edit=edit))
            self.assertEqual(balanced["verdict"], "PASS", balanced["refusals"])
            criteria = self.judge("E1", self.e1_runs(edit=edit, frames_edit=kick))
            self.assertFalse(criteria["gates"]["reaction_balance"]["pass"], criteria["gates"]["reaction_balance"])
            self.assertEqual(criteria["verdict"], "FAIL")
        finally:
            subprocess.run(["git", "reset", "-q", "--hard", self.repo.sha], cwd=self.repo.root, check=True)

    def test_self_intersection_detects_folded_surface(self):
        rest, tets = _grid((8, 2, 2), (0.4, 0.05, 0.05))
        triangles = C.boundary_triangles(tets, rest)
        self.assertEqual(len(C.self_intersections(triangles, rest)[0]), 0)
        folded = rest.copy()
        far = rest[:, 0] > 0.2
        # Fold the far half back through the near half: x -> 0.4 - x, shifted so the halves interpenetrate.
        folded[far, 0] = 0.4 - rest[far, 0] + 0.01
        folded[far, 2] = rest[far, 2] + 0.02
        self.assertGreater(len(C.self_intersections(triangles, folded)[0]), 0)

    def test_adjacent_triangles_are_not_intersections(self):
        # Two triangles sharing vertex 0 whose interiors cross: the strict test sees them, the judge never compares.
        x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -1], [0.2, 0.2, 1]], dtype=float)
        triangles = np.array([[0, 1, 2], [0, 3, 4]])
        self.assertTrue(C.strict_tri_tri(x[triangles[:1]], x[triangles[1:]])[0])
        self.assertEqual(len(C.self_intersections(triangles, x)[0]), 0)

    def test_candidate_pairs_cover_overlapping_boxes(self):
        rng = np.random.default_rng(5)
        lo = rng.uniform(0, 1, (300, 3))
        hi = lo + rng.uniform(0, 0.08, (300, 3))
        a, b = C.candidate_pairs(lo, hi)
        found = set(zip(a.tolist(), b.tolist(), strict=True))
        overlap = np.all((lo[:, None] <= hi[None]) & (lo[None] <= hi[:, None]), axis=2)
        expected = {(i, j) for i, j in zip(*np.nonzero(np.triu(overlap, 1)), strict=True)}
        self.assertTrue(expected <= found)

    def test_energy_increase_in_hold_fails(self):
        def heat(frames, _cells):
            return [(s, x, v + (0.01 * s if s >= 7 else 0.0)) for s, x, v in frames]

        criteria = self.judge("E1", self.e1_runs(frames_edit=heat))
        self.assertFalse(criteria["gates"]["energy"]["pass"])
        self.assertEqual(criteria["verdict"], "FAIL")

    def test_recovery_error_against_reference_run(self):
        rest, tets = _grid((3, 3, 3), (0.1, 0.1, 0.1))
        fixed = rest[:, 2] < 1e-9
        mu, lam = C.recipe_material(self.repo.recipes["E2"])[1:]
        topology = _topology(rest, tets, fixed, mu=mu, lam=lam, gravity=(0.0, 0.0, -9.81))
        asset = {
            "path": "data/tet/armadillo/10k.npz",
            "sha256": _sha(self.repo.mesh),
            "sha256_end": _sha(self.repo.mesh),
            "provenance": "data/tet/armadillo/provenance.json",
            "provenance_sha256": _sha(self.repo.provenance),
        }
        top = np.flatnonzero(rest[:, 2] > 0.1 - 1e-9)

        def run(name, scene, offset, asset=asset):
            manifest = self.repo.manifest(scene, "E2", mesh="10k")
            manifest["asset"] = dict(asset)
            frames = []
            for step in range(9):
                x = rest.copy()
                if step >= 7:
                    x[top, 0] += offset
                frames.append((step, x, np.zeros_like(rest)))
            return C.load_run(write_run(self.work / name, manifest, topology, frames))

        reference = run("ref", "E2-ref", 0.0)
        criteria = self.judge("E2", [run("e2", "E2", 0.002)], reference=reference)
        self.assertAlmostEqual(criteria["recovery"]["max_distance_m"], 0.002, places=12)
        self.assertAlmostEqual(criteria["gates"]["recovery"]["value"], 0.02, places=10)
        self.assertFalse(criteria["gates"]["recovery"]["pass"])
        recovered = self.judge("E2", [run("e2b", "E2", 0.0005)], reference=reference)
        self.assertTrue(recovered["gates"]["recovery"]["pass"])
        self.assertEqual(recovered["verdict"], "FAIL")  # the synthetic offset itself raises the elastic energy
        without = self.judge("E2", [run("e2c", "E2", 0.0)])
        self.assertEqual(without["refusal"], "MISSING_REFERENCE")
        mismatch = self.judge("E2", [run("e2d", "E2", 0.0, asset={**asset, "sha256": "0" * 64})], reference=reference)
        self.assertEqual((mismatch["verdict"], mismatch["refusal"]), ("REFUSED", "ASSET_MISMATCH"))

    def test_extrapolation_matches_cantilever_summary(self):
        gates = tet_benchmarks.RECIPES["cantilever"]["gates"]
        for values, reference in (([1.30, 1.10, 1.03], 1.0), ([0.50, 0.80, 0.93], 1.0), ([0.9, 0.95, 0.99], 1.0)):
            receipts = [
                {"status": "PASS", "cells": [0, n, 0], "metrics": {"deflection": d, "reference": reference}}
                for n, d in zip((2, 4, 8), values, strict=True)
            ]
            summary = tet_benchmarks.summarize_matrix("cantilever", receipts)
            ours = C.extrapolate(
                values, reference, gates["minimum_observed_order"], gates["extrapolated_relative_error"]
            )
            failures = sorted(
                name
                for name, passed in (
                    ("observed_order", ours["order_pass"]),
                    ("extrapolated_relative_error", ours["extrapolated_pass"]),
                )
                if not passed
            )
            self.assertEqual(summary["failures"], failures, values)

    def test_shear_modulus_controls_discriminate(self):
        values = [2.076, 1.298, 1.078]  # linear FE stiffness / GJ of the E1 cross-sections 2, 4, 8 (P10d PR0)
        self.assertTrue(C.extrapolate(values, 1.0, 1.0, 0.05)["extrapolated_pass"])
        for scale in (0.9, 1.1):
            self.assertFalse(C.extrapolate(values, scale, 1.0, 0.05)["extrapolated_pass"])


class TestTetStressRunnerContract(unittest.TestCase):
    def test_runner_arguments_match_judge(self):
        args = run_tet_stress.parse_arguments(["B", "--recipe", "r.json", "--precision", "fp64", "--output", "o"])
        self.assertEqual(set(vars(args)), C.ARGUMENTS)

    def test_runner_refuses_scenes_without_moving_boundary(self):
        args = run_tet_stress.parse_arguments(["E1", "--recipe", "r.json", "--precision", "fp64", "--output", "o"])
        with self.assertRaisesRegex(NotImplementedError, "moving boundary"):
            run_tet_stress.resolve_case({"scene": "E1"}, args)

    def test_frame_steps_keep_phase_ends(self):
        recipe = {"phases": [{"name": "a", "steps": 3}, {"name": "b", "steps": 4}]}
        self.assertEqual(C.frame_steps(recipe, 7, 2), [0, 2, 3, 4, 6, 7])
        self.assertEqual(
            C.scheduled_value({"phases": [{"name": "a", "steps": 4, "end_angle_rad": 1.0}]}, "end_angle_rad", 1), 0.25
        )

    def test_feature_verdict_reads_tet_stress_criteria(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "criteria.json"
            for verdict, status in (
                ("PASS", "PASS"),
                ("FAIL", "FAIL"),
                ("REFUSED", "ERROR"),
                ("PASS_DIAGNOSTIC", "ERROR"),
            ):
                path.write_text(
                    json.dumps(
                        {
                            "verdict": verdict,
                            "run_status": "COMPLETE",
                            "source_sha": "a",
                            "precision": "fp32",
                            "device": "cuda:0",
                            "gates": {"energy": {"pass": verdict == "PASS", "value": 0.1, "limit": 1.0}},
                        }
                    )
                )
                record = feature_verdict.verdict("tet-stress", path, {"source_sha": "a", "precision": "fp32"})
                self.assertEqual(record["status"], status, verdict)


if __name__ == "__main__":
    unittest.main(verbosity=2)
