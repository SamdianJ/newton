# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Offline judge and runner contract of the tet stress E2E (P10d plan section 5); NumPy only, CPU."""

import copy
import hashlib
import importlib.util
import itertools
import json
import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import preconditioner_api
from newton.solvers.experimental.monolithic import SolverMonolithic
from scripts.monolithic_reference import (
    feature_verdict,
    plot_tet_stress,
    render_tet_stress,
    run_tet_stress,
    tet_benchmarks,
)
from scripts.monolithic_reference import tet_stress_criteria as C
from scripts.monolithic_reference.tet_oracle import material
from scripts.monolithic_reference.tet_stress_scenes import TetStressScene, twist_about_x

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
    "dt_s": 0.01,
    "meshes": {"10k": {"path": "data/tet/armadillo/10k.npz", "sha256": None}},
    "frame_stride": 1,
    "phases": [
        {"name": "stretch", "steps": 2, "span_factor": 1.2},
        {"name": "hold", "steps": 2, "span_factor": 1.2},
        {"name": "return", "steps": 2, "span_factor": 1.0},
        {"name": "settle", "steps": 2, "span_factor": 1.0},
    ],
}
# The recovery control's variant: the same body, material and dt, hands kept stretched to the end.
E2_NORETURN_RECIPE = {
    **E2_RECIPE,
    "phases": [
        {"name": "stretch", "steps": 2, "span_factor": 1.2},
        {"name": "hold", "steps": 2, "span_factor": 1.2},
        {"name": "return", "steps": 2, "span_factor": 1.2},
        {"name": "settle", "steps": 2, "span_factor": 1.2},
    ],
}
B_RECIPE = {
    "schema_version": 1,
    "status": "draft",
    "scene": "B",
    "frame_stride": 1,
    "meshes": {"10k": {"path": "data/tet/armadillo/10k.npz", "sha256": None}},
    "cases": {"arm-10k@1.15": {"builder": "armadillo", "mesh": "10k", "span_factor": 1.15, "dt": 0.01, "steps": 2}},
}
GATES = {
    "schema_version": 1,
    "status": "frozen",
    "hard_gates": {"E1": list(C.REQUIRED_GATES["E1"]), "E2": list(C.REQUIRED_GATES["E2"])},
    "required_controls": {"E1": ["twist_tracking", "self_intersection"], "E2": ["hand_tracking", "recovery"]},
    "waivable_controls": {"E1": ["self_intersection"], "E2": []},
    "hard_failure_max": 0,
    "min_det_f": {"min": 0.2},
    "self_intersection": {"max": 0},
    "twist_tracking": {"max_abs_rad": 1.0e-3},
    "hand_tracking": {"max_height_fraction": 1.0e-3},
    # Synthetic helix fields (no warping) extrapolate to 1.186 G J (= I_p / J): a loose limit, wide controls.
    "saint_venant": {
        "phase": "small-hold",
        "mid_span": [0.25, 0.75],
        "extrapolated_relative_error": 0.5,
        "minimum_observed_order": 1.0,
        "shear_modulus_controls": [0.5, 3.0],
    },
    "reaction_balance": {"phases": ["small-hold", "hold"], "relative_max": 100.0, "absolute_floor_n_m": 1.0e-3},
    "recovery": {"phase": "settle", "max_height_fraction": 0.01},
    "energy": {
        "phases": {"E1": ["small-hold", "hold"], "E2": ["hold", "settle"], "B": ["all"]},
        "frame_increment_abs_J": 1.0e-6,
        "frame_increment_rel": 1.0e-4,
    },
}
RECIPE_FILES = {
    "E1": "tet_stress_e1_twist_frozen_v1",
    "E2": "tet_stress_e2_armadillo_frozen_v1",
    "E1-draft": "tet_stress_e1_twist_draft_v1",
    "E2-noreturn": "tet_stress_e2_noreturn_frozen_v1",
    "E2-stiff": "tet_stress_e2_stiff_frozen_v1",
    "E2-flat": "tet_stress_e2_flat_frozen_v1",
    "E2-coarse": "tet_stress_e2_coarse_frozen_v1",
    "E1-overtwist": "tet_stress_e1_overtwist_frozen_v1",
    "E1-overtwist-long": "tet_stress_e1_overtwistlong_frozen_v1",
    "B": "tet_stress_b_matrix_draft_v1",
    "B-badpin": "tet_stress_b_badpin_draft_v1",
}
GATES_FILES = {
    "gates": ("tet_stress_gates_frozen_v1", GATES),
    "no-balance": (
        "tet_stress_gates_frozen_v2",
        {
            **GATES,
            "hard_gates": {
                "E1": [g for g in GATES["hard_gates"]["E1"] if g != "reaction_balance"],
                "E2": GATES["hard_gates"]["E2"],
            },
        },
    ),
    "typo": (
        "tet_stress_gates_frozen_v3",
        {
            **GATES,
            "energy": {**GATES["energy"], "phases": {**GATES["energy"]["phases"], "E1": ["small-hold", "Hold"]}},
            "reaction_balance": {**GATES["reaction_balance"], "phases": ["Hold"]},
        },
    ),
    "loose": ("loose_gates", GATES),  # frozen content at a path that is not canonical
    "no-controls": (
        "tet_stress_gates_frozen_v4",
        {**GATES, "required_controls": {"E1": [], "E2": []}, "waivable_controls": {"E1": [], "E2": []}},
    ),
    "late-recovery": ("tet_stress_gates_frozen_v5", {**GATES, "recovery": {**GATES["recovery"], "phase": "Settle"}}),
}
METHOD = {"schema_version": 1, "status": "frozen", "preconditioner": {"method": "sgs", "sweeps": 1}}
# The committed method files of the fixture repository: canonical frozen, canonical draft, frozen at another path.
FROZEN_METHOD, DRAFT_METHOD = "tet_preconditioner_method_frozen_v1", "tet_preconditioner_method_draft_v1"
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


def _topology(rest, tets, fixed, *, mu, lam, gravity=(0.0, 0.0, 0.0), dt=0.1, density=1000.0, **masks):
    """A topology as the runner records it: Model masses are the consistent row sums, zero on fixed vertices."""
    fixed = np.zeros(len(rest), dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
    dm = np.stack([rest[tets[:, k]] - rest[tets[:, 0]] for k in (1, 2, 3)], axis=-1)
    volume = np.abs(np.linalg.det(dm)) / 6
    row = np.bincount(tets.ravel(), np.repeat(density * volume / 4, 4), minlength=len(rest))
    return {
        "rest_positions": rest,
        "start_positions": rest,
        "tet_indices": tets,
        "tet_mu": np.full(len(tets), mu),
        "tet_lambda": np.full(len(tets), lam),
        "tet_poses": np.linalg.inv(dm),
        "particle_mass": np.where(fixed, 0.0, row),
        "tet_mass_coefficients": density * volume / 20,
        "fixed": fixed,
        "density": np.array([density]),
        "gravity": np.asarray(gravity, dtype=float),
        "dt": np.array([dt]),
        **masks,
    }


def _dense_mass(mech):
    """The P1 consistent mass as a dense scalar matrix (one row per vertex)."""
    mass = np.zeros((mech.count, mech.count))
    for ids, coefficient in zip(mech.tets, mech.density * mech.volume / 20, strict=True):
        mass[np.ix_(ids, ids)] += coefficient * (np.ones((4, 4)) + np.eye(4))
    return mass


class _Repo:
    """A throwaway git repository holding the committed recipes, gates, method and asset list of a run."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / FIXTURES).mkdir(parents=True)
        (self.root / "newton").mkdir()
        (self.root / "newton/__init__.py").write_text("")
        (self.root / "asset/monolithic").mkdir(parents=True)
        self.mesh = b"armadillo mesh bytes"
        self.coarse = b"coarse armadillo mesh bytes"
        self.provenance = b'{"source": "Stanford 3D Scanning Repository"}'
        listing = (
            f"{_sha(self.mesh)}  data/tet/armadillo/10k.npz\n"
            f"{_sha(self.coarse)}  data/tet/armadillo/coarse.npz\n"
            f"{_sha(self.provenance)}  data/tet/armadillo/provenance.json\n"
        )
        (self.root / "asset/monolithic/files.sha256").write_text(listing)
        pinned = {"10k": {"path": "data/tet/armadillo/10k.npz", "sha256": _sha(self.mesh)}}
        self.recipes = {
            "E1": E1_RECIPE,
            "E2": {**E2_RECIPE, "meshes": pinned},
            "E1-draft": {**E1_RECIPE, "status": "draft"},
            "E2-noreturn": {**E2_NORETURN_RECIPE, "meshes": pinned},
            "E2-stiff": {
                **E2_NORETURN_RECIPE,
                "meshes": pinned,
                "material": {**E2_RECIPE["material"], "young_pa": 2.0e5},
            },
            # Variants that change the body: height (the recovery normalisation), mesh pin, beam length.
            "E2-flat": {**E2_NORETURN_RECIPE, "meshes": pinned, "height_m": 1.0e-4},
            # Another listed mesh under the same key: the asset binding holds, only the recipe comparison refuses it.
            "E2-coarse": {
                **E2_NORETURN_RECIPE,
                "meshes": {"10k": {"path": "data/tet/armadillo/coarse.npz", "sha256": _sha(self.coarse)}},
            },
            "E1-overtwist": {**E1_RECIPE, "phases": [{**phase, "end_angle_rad": 9.0} for phase in E1_RECIPE["phases"]]},
            "E1-overtwist-long": {
                **E1_RECIPE,
                "size_m": [1.0, SIZE[1], SIZE[2]],
                "phases": [{**phase, "end_angle_rad": 9.0} for phase in E1_RECIPE["phases"]],
            },
            "B": {**B_RECIPE, "meshes": pinned},
            "B-badpin": {**B_RECIPE, "meshes": {"10k": {**pinned["10k"], "sha256": "3" * 64}}},
        }
        for key, recipe in self.recipes.items():
            self.write(f"{FIXTURES}/{RECIPE_FILES[key]}.json", recipe)
        for name, gates in GATES_FILES.values():
            self.write(f"{FIXTURES}/{name}.json", gates)
        self.write(f"{FIXTURES}/{FROZEN_METHOD}.json", METHOD)
        self.write(f"{FIXTURES}/{DRAFT_METHOD}.json", {**METHOD, "status": "draft"})
        self.write(f"{FIXTURES}/method.json", METHOD)
        self.git("init", "-q")
        self.git("add", "-A")
        self.commit("fixtures")
        self.sha = self.head()

    def git(self, *command):
        return subprocess.run(["git", *command], cwd=self.root, check=True, capture_output=True, text=True).stdout

    def commit(self, message, *extra):
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", message, *extra)

    def head(self):
        return self.git("rev-parse", "HEAD").strip()

    def write(self, relative, value):
        path = self.root / relative
        path.write_text(json.dumps(value, indent=1) + "\n")
        return path

    def gates(self, key="gates"):
        return self.root / FIXTURES / f"{GATES_FILES[key][0]}.json"

    def manifest(self, scene, recipe_key, **arguments):
        recipe_path = f"{FIXTURES}/{RECIPE_FILES[recipe_key]}.json"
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
            "preconditioner": C.parse_preconditioner(args["preconditioner"]),
            "solver_preconditioner": None,
        }

    def asset(self, **changes):
        return {
            "path": "data/tet/armadillo/10k.npz",
            "sha256": _sha(self.mesh),
            "sha256_end": _sha(self.mesh),
            "provenance": "data/tet/armadillo/provenance.json",
            "provenance_sha256": _sha(self.provenance),
            **changes,
        }


def write_run(directory, manifest, topology, frames, *, rows=None, summary=None):
    """Write a record in the runner's layout: frames is a list of (step, x, v) with the initial frame first."""
    directory = Path(directory)
    directory.mkdir(parents=True)
    published = int(frames[-1][0])
    if rows is None:
        rows = [
            {
                "request": i,
                "step": i + 1,
                "publication_status": "CONVERGED",
                "graph_captures": 2,
                "graph_replays": 2 + 3 * (i + 1),
            }
            for i in range(published)
        ]
    step0, x0, v0 = frames[0]
    np.savez_compressed(directory / "initial.npz", step=np.int64(step0), x=x0, v=v0)
    np.savez_compressed(
        directory / "frames-0000.npz",
        step=np.array([f[0] for f in frames[1:]], dtype=np.int64),
        x=np.stack([f[1] for f in frames[1:]]),
        v=np.stack([f[2] for f in frames[1:]]),
    )
    np.savez_compressed(directory / "topology.npz", **topology)
    hard = sum(1 for r in rows if r.get("publication_status") == "HARD_FAILURE")
    base = {
        "status": "HARD_FAILURE" if hard else "COMPLETE",
        "published_steps": published,
        "attempted_requests": len(rows),
        "publication_counts": {"CONVERGED": published, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": hard},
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
        # The E2 stand-in body: a cube with fixed feet (bottom face) and two hands (top x edges).
        rest, tets = _grid((3, 3, 3), (0.1, 0.1, 0.1))
        tol = 1e-9
        top = rest[:, 2] > 0.1 - tol
        left, right = top & (rest[:, 0] < tol), top & (rest[:, 0] > 0.1 - tol)
        cls.body = (rest, tets, (rest[:, 2] < tol) | left | right, left, right, top & ~left & ~right)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(dir=self._tmp.name))
        # A clean judge of the synthetic runs' commit.
        patcher = mock.patch.object(C, "evaluator_identity", return_value={**CLEAN_JUDGE, "source_sha": self.repo.sha})
        self.identity = patcher.start()
        self.addCleanup(patcher.stop)

    def e1_runs(self, *, recipe_key="E1", edit=None, frames_edit=None, **arguments):
        """The three E1 mesh runs; ``edit(manifest, topology, cells)`` and ``frames_edit`` alter them."""
        runs = []
        recipe = self.repo.recipes[recipe_key]
        batch = Path(tempfile.mkdtemp(dir=self.work))
        for cells, (rest, tets, fixed) in self.beams.items():
            manifest = self.repo.manifest("E1", recipe_key, cells=list(cells), **arguments)
            topology = _topology(rest, tets, fixed, mu=1.0e6, lam=0.0)
            frames = beam_frames(recipe, rest)
            if frames_edit is not None:
                frames = frames_edit(frames, cells)
            if edit is not None:
                edit(manifest, topology, cells)
            runs.append(write_run(batch / f"{cells[0]}", manifest, topology, frames))
        return [C.load_run(r) for r in runs]

    def static_control(self, tested, *, follow=False, name="control", published=None, rows=None):
        """A copy of the tested coarse E1 run with ``--target static``: the tip stays at rest. ``published`` keeps
        only the first steps, ``rows`` replaces the step rows."""
        rest, tets, fixed = self.beams[(4, 1, 1)]
        manifest = copy.deepcopy(next(r for r in tested if r.manifest["arguments"]["cells"][0] == 4).manifest)
        manifest["arguments"]["target"] = "static"
        frames = beam_frames(E1_RECIPE, rest, angle_scale=1.0 if follow else 0.0)
        if published is not None:
            frames = frames[: published + 1]
        directory = Path(tempfile.mkdtemp(dir=self.work)) / name
        write_run(directory, manifest, _topology(rest, tets, fixed, mu=1.0e6, lam=0.0), frames, rows=rows)
        return {"run": str(directory), "gate": "twist_tracking", "proves": "the angle gate sees a static tip"}

    def e1_controls(self, runs):
        waiver = {"gate": "self_intersection", "waived": "synthetic fold covered by the unit test"}
        return [self.static_control(runs), waiver]

    def method_edit(self, name=FROZEN_METHOD, per_cells=None):
        """An ``e1_runs`` edit binding the committed method file ``name`` (or ``per_cells[cells[0]]``) to a run."""

        def edit(manifest, _topology, cells):
            chosen = (per_cells or {}).get(cells[0], name)
            method_bytes = (self.repo.root / FIXTURES / f"{chosen}.json").read_bytes()
            manifest.update(
                method=json.loads(method_bytes),
                method_path=f"{FIXTURES}/{chosen}.json",
                method_sha256=_sha(method_bytes),
                solver_preconditioner=manifest["arguments"]["preconditioner"],
            )

        return edit

    def judge(self, scene, runs, gates="gates", controls="default", **kwargs):
        if controls == "default":
            controls = self.e1_controls(runs) if scene == "E1" else None
        criteria, _series = C.evaluate(scene, runs, self.repo.gates(gates), controls=controls, **kwargs)
        return criteria

    def e2_run(self, name, *, scene="E2", offset=0.0, hands=True, asset=None, recipe_key="E2", **arguments):
        """An E2 stand-in run: hands follow the span schedule (or stay at rest), top vertices offset in x."""
        rest, tets, fixed, left, right, top = self.body
        recipe = self.repo.recipes[recipe_key]
        mu, lam = C.recipe_material(recipe)[1:]
        topology = _topology(
            rest, tets, fixed, mu=mu, lam=lam, gravity=(0.0, 0.0, -9.81), dt=0.01, left=left, right=right
        )
        half = 0.05
        manifest = self.repo.manifest(scene, recipe_key, mesh="10k", **arguments)
        manifest["asset"] = asset or self.repo.asset()
        frames = []
        for step in range(9):
            x = rest.copy()
            factor = C.scheduled_value(recipe, "span_factor", step, initial=1.0) if hands and scene == "E2" else 1.0
            x[left, 0] -= (factor - 1) * half
            x[right, 0] += (factor - 1) * half
            x[top, 0] += offset
            frames.append((step, x, np.zeros_like(rest)))
        return C.load_run(write_run(self.work / name, manifest, topology, frames))


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
class TestTetStressPlots(_JudgeCase):
    """plot_tet_stress draws the curves of a judged E1 or E2 record and refuses records it cannot draw."""

    def counted(self, runs, offset=0):
        """The runs with ``linear_iterations`` on every step row (the synthetic records have none), reloaded."""
        for run in runs:
            rows = [{**row, "linear_iterations": 10 + offset + row["step"]} for row in run.steps]
            (run.directory / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return [C.load_run(run.directory) for run in runs]

    def criteria_file(self, scene, runs, **kwargs):
        controls = self.e1_controls(runs) if scene == "E1" else None
        criteria, series = C.evaluate(scene, runs, self.repo.gates("gates"), controls=controls, **kwargs)
        path = Path(tempfile.mkdtemp(dir=self.work)) / f"criteria-{scene}.json"
        C.write_json(path, criteria)
        if series:
            np.savez_compressed(path.with_name(path.stem + "-series.npz"), **series)
        return path

    def plot(self, *argv):
        return plot_tet_stress.plot(plot_tet_stress.parse_arguments([str(a) for a in argv]))

    def test_e1_draws_torque_saint_venant_and_pcg(self):
        tested = self.criteria_file("E1", self.counted(self.e1_runs()))
        paired = self.criteria_file("E1", self.counted(self.e1_runs(), offset=20))
        output = self.work / "e1-plots"
        index = self.plot("E1", tested, "--output", output, "--pair", paired)
        self.assertEqual(
            [image["file"] for image in index["images"]], ["torque-angle.png", "saint-venant.png", "pcg.png"]
        )
        for image in index["images"]:
            data = (output / image["file"]).read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(_sha(data), image["sha256"])
        series = tested.with_name("criteria-E1-series.npz")
        self.assertEqual(set(index["inputs_sha256"]), {str(p.resolve()) for p in (tested, series, paired)})
        self.assertEqual(index["pair"], str(paired.resolve()))
        steps, pcg, stopped = plot_tet_stress.pcg_rows(C.load_run(json.loads(tested.read_text())["runs"][-1]))
        np.testing.assert_array_equal(pcg, 10 + steps)
        self.assertFalse(stopped.any())
        with self.assertRaises(FileExistsError):
            self.plot("E1", tested, "--output", output)

    def test_e2_draws_the_recovery_against_the_reference(self):
        reference = self.e2_run("ref", scene="E2-ref")
        runs = self.counted([self.e2_run("e2", offset=0.002)])
        path = self.criteria_file("E2", runs, reference=reference)
        index = self.plot("E2", path, "--output", self.work / "e2-plots")
        self.assertEqual([image["file"] for image in index["images"]], ["recovery.png", "pcg.png"])
        steps, fraction = plot_tet_stress.recovery_curve(runs[0], reference)
        np.testing.assert_array_equal(steps, reference.frames["step"])
        found = json.loads(path.read_text())["recovery"]
        self.assertEqual(fraction[list(steps).index(found["step"])], found["fraction"])
        self.assertIn(str(reference.directory.resolve()), index["records_sha256"])

    def test_a_changed_record_or_a_mismatched_pair_is_an_error(self):
        """A record changed after its criteria judged it, or a pair judged at another precision, is an error; the
        index lists the digests of every record drawn."""
        runs = self.counted(self.e1_runs())
        tested = self.criteria_file("E1", runs)
        steps = runs[-1].directory / "steps.jsonl"
        original = steps.read_text()
        steps.write_text(original.replace('"linear_iterations": ', '"linear_iterations": 1', 1))
        with self.assertRaisesRegex(ValueError, "is not the record"):
            self.plot("E1", tested, "--output", self.work / "changed")
        steps.write_text(original)
        other = json.loads(tested.read_text())
        other["precision"] = "fp64"
        pair = tested.with_name("criteria-other.json")
        pair.write_text(json.dumps(other))
        with self.assertRaisesRegex(ValueError, "--pair differs in precision"):
            self.plot("E1", tested, "--output", self.work / "precision", "--pair", pair)
        index = self.plot("E1", tested, "--output", self.work / "intact")
        self.assertEqual(
            index["records_sha256"], {str(r.directory.resolve()): C.record_digests(r.directory) for r in runs}
        )

    def test_records_it_cannot_draw_are_errors(self):
        runs = self.e1_runs()
        uncounted = self.criteria_file("E1", runs)
        with self.assertRaisesRegex(ValueError, "record no linear_iterations"):
            self.plot("E1", uncounted, "--output", self.work / "uncounted")
        counted = self.criteria_file("E1", self.counted(self.e1_runs()))
        with self.assertRaisesRegex(ValueError, "is not E2 tet-stress criteria"):
            self.plot("E2", counted, "--output", self.work / "scene")
        counted.with_name("criteria-E1-series.npz").unlink()
        with self.assertRaisesRegex(ValueError, "has no series file"):
            self.plot("E1", counted, "--output", self.work / "series")
        no_reference = self.criteria_file("E2", self.counted([self.e2_run("e2n")]))
        with self.assertRaisesRegex(ValueError, "no reference settle run"):
            self.plot("E2", no_reference, "--output", self.work / "reference")


class TestTetStressBinding(_JudgeCase):
    def test_baseline_synthetic_run_passes(self):
        criteria = self.judge("E1", self.e1_runs())
        self.assertEqual(criteria["verdict"], "PASS", (criteria["refusals"], criteria["missing_gates"]))
        self.assertTrue(criteria["gates"]["saint_venant_controls"]["pass"])
        np.testing.assert_allclose(criteria["gates"]["saint_venant_controls"]["effective_window"], [0.75, 1.5])

    def test_gates_report_the_worst_run(self):
        """A gate over the three meshes reports its worst run, not the first one."""
        criteria = self.judge("E1", self.e1_runs())
        self.assertEqual(criteria["verdict"], "PASS", criteria["refusals"])
        checked = 0
        for key, gate in criteria["gates"].items():
            values = {Path(r["run"]).name: r["gates"][key]["value"] for r in criteria["per_run"] if key in r["gates"]}
            if len(values) < 3:
                continue  # judged over all runs at once (Saint-Venant)
            worst = min(values.values()) if key == "min_det_f" else max(values.values())
            self.assertEqual(gate["value"], worst, (key, values))
            self.assertEqual(values[gate["run"]], worst, key)
            checked += 1
        self.assertEqual(checked, 6)
        # The synthetic reaction imbalance grows with the mesh, so the first run is not the worst one.
        self.assertEqual(criteria["gates"]["reaction_balance"]["run"], "16")

    def test_worst_run_prefers_failures_and_nan(self):
        """The worst run is a failure before any pass, a NaN before a number, else the smaller margin to the bound."""
        failed, passed, nan = C._gate(False, 0.5, 1.0), C._gate(True, 0.9, 1.0), C._gate(True, float("nan"), 1.0)
        self.assertTrue(C._worse(failed, passed))
        self.assertFalse(C._worse(passed, failed))
        self.assertTrue(C._worse(nan, passed))
        self.assertFalse(C._worse(passed, nan))
        low, high = (C._gate(True, value, 0.2, bound="min") for value in (0.3, 0.8))
        self.assertTrue(C._worse(low, high))
        self.assertFalse(C._worse(high, low))
        with self.assertRaises(ValueError):
            C._gate(True, 1.0, 1.0, bound="above")
        with self.assertRaises(ValueError):
            C._worse(C._gate(True, 1.0, 1.0, bound=None), passed)
        # Each gate records its bound, so the aggregate needs no list of lower-bounded gates.
        criteria = self.judge("E1", self.e1_runs())
        self.assertEqual(criteria["gates"]["min_det_f"]["bound"], "min")
        self.assertEqual(criteria["gates"]["saint_venant_order"]["bound"], "min")
        self.assertEqual(criteria["gates"]["reaction_balance"]["bound"], "max")

    def test_missing_required_control_never_passes(self):
        criteria = self.judge("E1", self.e1_runs(), controls=None)
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertIn("no negative control (or recorded waiver) for twist_tracking", criteria["diagnostic_reasons"])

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

    def test_judge_of_another_commit_never_passes(self):
        """The judge's own gate logic is bound to the runs it judges: a judge of another commit gives a diagnostic."""
        self.identity.return_value = {**CLEAN_JUDGE, "source_sha": "f" * 40}
        criteria = self.judge("E1", self.e1_runs())
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertIn(
            f"the judge's commit {'f' * 40} is not the runs' commit {self.repo.sha}", criteria["diagnostic_reasons"]
        )

    def test_modified_judge_never_passes(self):
        self.identity.return_value = {**CLEAN_JUDGE, "source_sha": self.repo.sha, "file_status": " M x.py"}
        criteria = self.judge("E1", self.e1_runs())
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertIn("the judge's files are modified", criteria["diagnostic_reasons"])

    def test_foreign_newton_import_is_refused(self):
        def edit(manifest, _topology, _cells):
            manifest["environment"]["newton"] = "/elsewhere/newton/__init__.py"

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "FOREIGN_NEWTON"))
        self.identity.return_value = {**CLEAN_JUDGE, "newton": "/elsewhere/newton/__init__.py"}
        judge = self.judge("E1", self.e1_runs())
        self.assertEqual((judge["verdict"], judge["refusal"]), ("REFUSED", "FOREIGN_NEWTON"))

    def test_modified_recipe_copy_is_refused(self):
        def edit(manifest, _topology, _cells):
            manifest["recipe"]["material"]["mu_pa"] = 1.1e6

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual(criteria["verdict"], "REFUSED")
        self.assertIn("MODIFIED_RECIPE", [r["label"] for r in criteria["refusals"]])

    def test_modified_gates_copy_is_refused(self):
        runs = self.e1_runs()
        copy_path = self.work / "tet_stress_gates_frozen_v1.json"
        copy_path.write_bytes(self.repo.gates().read_bytes())  # an exact copy outside the run's tree
        criteria, _ = C.evaluate("E1", runs, copy_path)
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MODIFIED_GATES"))
        edited = self.repo.write(f"{FIXTURES}/{GATES_FILES['gates'][0]}.json", {**GATES, "min_det_f": {"min": 0.0}})
        try:
            criteria, _ = C.evaluate("E1", runs, edited)  # the committed path, uncommitted bytes
            self.assertEqual(criteria["refusal"], "MODIFIED_GATES")
        finally:
            self.repo.git("checkout", "--", FIXTURES)

    def test_noncanonical_frozen_gates_never_pass(self):
        criteria = self.judge("E1", self.e1_runs(), gates="loose")
        self.assertIsNone(criteria["refusal"], criteria["refusals"])
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertTrue(any("not a canonical frozen gates file" in r for r in criteria["diagnostic_reasons"]))

    def test_draft_recipe_never_passes(self):
        criteria = self.judge("E1", self.e1_runs(recipe_key="E1-draft"))
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertIn("recipe status 'draft'", criteria["diagnostic_reasons"])
        self.assertTrue(any("not a canonical frozen recipe" in r for r in criteria["diagnostic_reasons"]))

    def test_missing_method_sidecar_is_refused(self):
        criteria = self.judge("E1", self.e1_runs(preconditioner='{"method": "sgs", "sweeps": 1}'))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MISSING_METHOD"))

    def test_preconditioner_mismatch_with_method_is_refused(self):
        method_bytes = (self.repo.root / FIXTURES / f"{FROZEN_METHOD}.json").read_bytes()

        def edit(manifest, _topology, _cells, reported=True):
            manifest.update(
                method=json.loads(method_bytes),
                method_path=f"{FIXTURES}/{FROZEN_METHOD}.json",
                method_sha256=_sha(method_bytes),
            )
            if reported:
                manifest["solver_preconditioner"] = manifest["arguments"]["preconditioner"]

        matching = self.judge("E1", self.e1_runs(edit=edit, preconditioner='{"method": "sgs", "sweeps": 1}'))
        self.assertEqual(matching["verdict"], "PASS", matching["refusals"])
        criteria = self.judge("E1", self.e1_runs(edit=edit, preconditioner='{"method": "sgs", "sweeps": 2}'))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "PRECONDITIONER_MISMATCH"))
        unreported = self.judge(
            "E1",
            self.e1_runs(
                edit=lambda m, t, c: edit(m, t, c, reported=False), preconditioner='{"method": "sgs", "sweeps": 1}'
            ),
        )
        self.assertEqual(unreported["refusal"], "PRECONDITIONER_MISMATCH")

        def normalized(manifest, topology, cells, recorded=None):
            edit(manifest, topology, cells)
            manifest["preconditioner"] = manifest["solver_preconditioner"] = recorded or {"method": "sgs", "sweeps": 1}

        # The run's preconditioner is the option the solver normalized: a bare name whose defaults the solver
        # spelled out matches the method file of the normalized option.
        bare = self.judge("E1", self.e1_runs(edit=normalized, preconditioner="sgs"))
        self.assertEqual(bare["verdict"], "PASS", bare["refusals"])
        # A recorded option that contradicts a requested parameter is refused.
        contradicting = self.judge("E1", self.e1_runs(edit=normalized, preconditioner='{"method": "sgs", "sweeps": 2}'))
        self.assertEqual(contradicting["refusal"], "PRECONDITIONER_MISMATCH")
        self.assertTrue(
            any("is not the requested" in r["detail"] for r in contradicting["refusals"]), contradicting["refusals"]
        )

    def test_draft_method_never_passes(self):
        sgs = '{"method": "sgs", "sweeps": 1}'
        criteria = self.judge("E1", self.e1_runs(edit=self.method_edit(DRAFT_METHOD), preconditioner=sgs))
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC", criteria["refusals"])
        self.assertEqual(
            criteria["diagnostic_reasons"],
            [
                "method status 'draft'",
                f"method path {FIXTURES}/{DRAFT_METHOD}.json is not a canonical frozen method file",
            ],
        )

    def test_noncanonical_method_never_passes(self):
        """A method file marked frozen at a path the frozen-file hook does not watch gives no PASS."""
        sgs = '{"method": "sgs", "sweeps": 1}'
        criteria = self.judge("E1", self.e1_runs(edit=self.method_edit("method"), preconditioner=sgs))
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC", criteria["refusals"])
        self.assertEqual(
            criteria["diagnostic_reasons"],
            [f"method path {FIXTURES}/method.json is not a canonical frozen method file"],
        )

    def test_runs_of_another_method_file_are_refused(self):
        """Runs judged together bind one method file, even when the files give the same preconditioner."""
        edit = self.method_edit(per_cells={4: DRAFT_METHOD})
        criteria = self.judge("E1", self.e1_runs(edit=edit, preconditioner='{"method": "sgs", "sweeps": 1}'))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MIXED_RUNS"))
        self.assertTrue(any("another method file" in r["detail"] for r in criteria["refusals"]), criteria["refusals"])

    def test_preconditioner_must_be_recorded(self):
        """A manifest without the recorded preconditioner never binds, nor does a run of a solver with the option
        (a tree with preconditioner_api.py) that records no report, even for the default method."""
        unrecorded = self.judge("E1", self.e1_runs(edit=lambda m, t, c: m.pop("preconditioner")))
        self.assertEqual(unrecorded["refusal"], "PRECONDITIONER_MISMATCH")
        self.assertTrue(any("records no preconditioner" in r["detail"] for r in unrecorded["refusals"]))
        committed = C.committed_bytes

        def with_option(source, sha, path):
            return b"" if path == C.PRECONDITIONER_API else committed(source, sha, path)

        def reported(manifest, _topology, _cells):
            manifest["solver_preconditioner"] = {"method": "block_jacobi"}

        with mock.patch.object(C, "committed_bytes", with_option):
            unreported = self.judge("E1", self.e1_runs())
            bound = self.judge("E1", self.e1_runs(edit=reported))
        self.assertEqual(unreported["refusal"], "PRECONDITIONER_MISMATCH")
        self.assertTrue(any("reports no preconditioner" in r["detail"] for r in unreported["refusals"]))
        self.assertEqual(bound["verdict"], "PASS", bound["refusals"])

    def test_material_mismatch_is_refused(self):
        def edit(_manifest, topology, _cells):
            topology["tet_mu"] = topology["tet_mu"] * 1.1

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "MATERIAL_MISMATCH"))

    def test_mass_mismatch_is_refused(self):
        for key, scale in (("particle_mass", 2.0), ("tet_mass_coefficients", 1.5)):
            with self.subTest(key=key):

                def edit(_manifest, topology, _cells, key=key, scale=scale):
                    topology[key] = topology[key] * scale

                criteria = self.judge("E1", self.e1_runs(edit=edit))
                self.assertEqual(criteria["refusal"], "MATERIAL_MISMATCH")

    def test_density_must_match_the_recipe(self):
        def edit(_manifest, topology, cells):
            rest, tets, fixed = self.beams[tuple(cells)]
            topology.update(_topology(rest, tets, fixed, mu=1.0e6, lam=0.0, density=2000.0))

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual(criteria["refusal"], "MATERIAL_MISMATCH")

    def test_rest_shape_must_give_the_model_poses(self):
        def edit(_manifest, topology, _cells):
            topology["tet_poses"] = topology["tet_poses"] * 1.01

        criteria = self.judge("E1", self.e1_runs(edit=edit))
        self.assertEqual(criteria["refusal"], "MATERIAL_MISMATCH")

    def test_fp64_run_is_diagnostic(self):
        runs = self.e1_runs(precision="fp64", edit=lambda m, _t, _c: m.update(solver_precision="fp64"))
        criteria = self.judge("E1", runs)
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
        self.assertTrue(any("no growing replays" in r for r in criteria["diagnostic_reasons"]))

    def test_nonacceptance_config_never_passes(self):
        runs = self.e1_runs(device="cpu", graph=False, edit=lambda m, _t, _c: m.update(device="cpu"))
        criteria = self.judge("E1", runs)
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
        self.assertTrue(any("device cpu" in r for r in criteria["diagnostic_reasons"]))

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

    def test_non_finite_frame_is_refused(self):
        def poison(frames, _cells):
            step, x, v = frames[5]
            x = x.copy()
            x[0, 0] = np.nan
            return [*frames[:5], (step, x, v), *frames[6:]]

        criteria = self.judge("E1", self.e1_runs(frames_edit=poison))
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "BROKEN_RECORD"))

    def test_e1_needs_every_frame(self):
        def strided(frames, _cells):
            return [f for f in frames if f[0] in C.frame_steps(E1_RECIPE, 8, 3)]

        criteria = self.judge("E1", self.e1_runs(frames_edit=strided, edit=lambda m, _t, _c: m.update(frame_stride=3)))
        self.assertEqual(criteria["refusal"], "BROKEN_RECORD")
        self.assertTrue(any("frame stride 3" in r["detail"] for r in criteria["refusals"]))

    def test_truncated_run_is_refused(self):
        runs = self.e1_runs()
        directory = runs[2].directory
        summary = json.loads((directory / "summary.json").read_text())
        summary.update(status="PARTIAL", published_steps=6, attempted_requests=6)
        summary["publication_counts"]["CONVERGED"] = 6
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
        rest, tets, fixed = self.beams[(4, 1, 1)]
        runs = self.e1_runs()
        frames = beam_frames(E1_RECIPE, rest)[:6]  # published steps 1..5, then a hard failure
        rows = [
            {
                "request": i,
                "step": i + 1,
                "publication_status": "CONVERGED",
                "graph_captures": 2,
                "graph_replays": 3 + i,
            }
            for i in range(5)
        ]
        rows.append({"request": 5, "step": 6, "publication_status": "HARD_FAILURE", "error": "x"})
        directory = Path(tempfile.mkdtemp(dir=self.work)) / "4"
        write_run(directory, runs[0].manifest, _topology(rest, tets, fixed, mu=1.0e6, lam=0.0), frames, rows=rows)
        criteria = self.judge("E1", [C.load_run(directory), *runs[1:]])
        self.assertIsNone(criteria["refusal"], criteria["refusals"])
        self.assertEqual(criteria["verdict"], "FAIL")
        self.assertFalse(criteria["gates"]["hard_failures"]["pass"])

    def test_hard_failure_rows_must_match_summary(self):
        runs = self.e1_runs()
        directory = runs[0].directory
        summary = json.loads((directory / "summary.json").read_text())
        summary["publication_counts"]["HARD_FAILURE"] = 1
        (directory / "summary.json").write_text(json.dumps(summary))
        criteria = self.judge("E1", [C.load_run(directory), *runs[1:]])
        self.assertEqual(criteria["refusal"], "BROKEN_RECORD")

    def test_missing_hard_gate_is_fail(self):
        criteria = self.judge("E1", self.e1_runs(), gates="no-balance")
        self.assertEqual(criteria["verdict"], "FAIL")
        self.assertIn("reaction_balance", criteria["missing_gates"])

    def test_phase_name_the_recipe_lacks_is_fail(self):
        criteria = self.judge("E1", self.e1_runs(), gates="typo")
        self.assertEqual(criteria["verdict"], "FAIL")
        self.assertIn("Hold", criteria["missing_gates"]["energy"])
        self.assertIn("Hold", criteria["missing_gates"]["reaction_balance"])

    def test_unknown_gates_field_is_an_error(self):
        path = self.work / "unknown.json"
        path.write_text(json.dumps({**GATES, "energy": {**GATES["energy"], "window": 3}}))
        with self.assertRaisesRegex(ValueError, "energy.window"):
            C.evaluate("E1", self.e1_runs(), path)


class TestTetStressControls(_JudgeCase):
    def test_failing_control_is_recorded(self):
        runs = self.e1_runs()
        criteria = self.judge("E1", runs, controls=self.e1_controls(runs))
        self.assertEqual(criteria["verdict"], "PASS", criteria["refusals"])
        self.assertFalse(criteria["controls"][0]["gate_result"]["pass"])
        self.assertEqual(criteria["controls"][0]["source_sha"], self.repo.sha)
        self.assertEqual(criteria["controls"][1]["waived"], "synthetic fold covered by the unit test")

    def test_command_line_controls_match_the_file(self):
        runs = self.e1_runs()
        control, waiver = self.e1_controls(runs)
        dirs = [str(run.directory) for run in runs]
        out = {}
        for name, extra in (
            ("cli", ["--control", control["gate"], control["run"], "--waive", waiver["gate"], waiver["waived"]]),
            ("file", ["--controls", str(self.work / "controls.json")]),
        ):
            (self.work / "controls.json").write_text(json.dumps({"controls": [control, waiver]}))
            path = self.work / f"{name}.json"
            with mock.patch("builtins.print"):
                C.main(["E1", *dirs, "--gates", str(self.repo.gates("gates")), *extra, "--output", str(path)])
            out[name] = json.loads(path.read_text())
        self.assertEqual(out["cli"]["verdict"], "PASS", out["cli"]["refusals"])
        strip = [{k: v for k, v in c.items() if k != "proves"} for c in out["cli"]["controls"]]
        self.assertEqual(strip, [{k: v for k, v in c.items() if k != "proves"} for c in out["file"]["controls"]])
        self.assertEqual(out["cli"]["command_line_controls"][1], waiver)
        self.assertEqual(
            C.command_line_controls([["recovery", "a", "b"]], None),
            [{"run": "a", "gate": "recovery", "proves": "--control recovery on the command line", "reference": "b"}],
        )
        with self.assertRaisesRegex(ValueError, "--control takes GATE RUN"):
            C.command_line_controls([["twist_tracking"]], None)

    def test_control_that_passes_is_an_error(self):
        runs = self.e1_runs()
        criteria = self.judge("E1", runs, controls=[self.static_control(runs, follow=True)])
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_PASSED"))

    def test_incomplete_control_is_refused(self):
        """A control proves that its gate can tell only as a complete run: one stopped after its first step, or one
        that failed hard there, fails the angle gate on the first step's schedule alone and is not bound."""
        runs = self.e1_runs()
        waiver = {"gate": "self_intersection", "waived": "x"}
        failed = [
            {"request": 0, "step": 1, "publication_status": "CONVERGED", "graph_captures": 2, "graph_replays": 5},
            {"request": 1, "step": 2, "publication_status": "HARD_FAILURE", "error": "x"},
        ]
        for name, options in (("stopped", {}), ("failed", {"rows": failed})):
            control = self.static_control(runs, name=name, published=1, **options)
            criteria = self.judge("E1", runs, controls=[control, waiver])
            self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_NOT_BOUND"), name)
            self.assertTrue(
                any("not a complete run" in r["detail"] for r in criteria["refusals"]), criteria["refusals"]
            )
            self.assertFalse(criteria["controls"][0]["gate_result"]["pass"], name)

    def test_control_from_unrecorded_commit_is_refused(self):
        runs = self.e1_runs()
        control = self.static_control(runs)
        manifest_path = Path(control["run"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for identity in (manifest, manifest["identity_start"], manifest["identity_end"]):
            identity["source_sha"] = "0" * 40
        manifest_path.write_text(json.dumps(manifest))
        criteria = self.judge("E1", runs, controls=[control])
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_UNRECORDED_COMMIT"))

    def test_control_from_another_commit_needs_a_reason(self):
        runs = self.e1_runs()
        control = self.static_control(runs)
        self.repo.commit("later", "--allow-empty")
        other = self.repo.head()
        try:
            manifest_path = Path(control["run"]) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            for identity in (manifest, manifest["identity_start"], manifest["identity_end"]):
                identity["source_sha"] = other
            manifest_path.write_text(json.dumps(manifest))
            waiver = {"gate": "self_intersection", "waived": "x"}
            criteria = self.judge("E1", runs, controls=[control, waiver])
            self.assertEqual(criteria["refusal"], "CONTROL_UNRECORDED_COMMIT")
            reasoned = self.judge(
                "E1", runs, controls=[{**control, "reason": "the control predates a doc fix"}, waiver]
            )
            self.assertEqual(reasoned["verdict"], "PASS", reasoned["refusals"])
        finally:
            self.repo.git("reset", "-q", "--hard", self.repo.sha)

    def test_waiver_of_a_mandatory_control_is_refused(self):
        runs = self.e1_runs()
        waivers = [{"gate": "twist_tracking", "waived": "x"}, {"gate": "self_intersection", "waived": "x"}]
        criteria = self.judge("E1", runs, controls=waivers)
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_NOT_BOUND"))

    def test_twist_control_must_rerun_a_tested_run_with_static_target(self):
        runs = self.e1_runs()
        waiver = {"gate": "self_intersection", "waived": "x"}
        edits = {
            "cells no tested run has": lambda m: m["arguments"].update(cells=[7, 1, 1]),
            "recipe target": lambda m: m["arguments"].update(target="recipe"),
            "another recipe": lambda m: m.update(
                {k: v for k, v in self.repo.manifest("E1", "E1-draft").items() if k.startswith("recipe")}
            ),
        }
        for name, edit in edits.items():
            with self.subTest(case=name):
                control = self.static_control(runs, name=name.replace(" ", "-"))
                manifest_path = Path(control["run"]) / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                edit(manifest)
                manifest_path.write_text(json.dumps(manifest))
                criteria = self.judge("E1", runs, controls=[control, waiver])
                self.assertEqual(criteria["verdict"], "REFUSED")
                self.assertIn("CONTROL_NOT_BOUND", [r["label"] for r in criteria["refusals"]])

    def test_over_twist_control_keeps_the_beam(self):
        """A self-intersection control runs an over-twist variant of the same beam; one of another length is refused.
        The stand-in frames do not fold, so the bound control is refused only because it passes."""
        runs = self.e1_runs()
        rest, tets, fixed = self.beams[(4, 1, 1)]
        for key, bound in (("E1-overtwist", True), ("E1-overtwist-long", False)):
            with self.subTest(recipe=key):
                manifest = self.repo.manifest("E1", key, cells=[4, 1, 1])
                directory = Path(tempfile.mkdtemp(dir=self.work)) / "overtwist"
                topology = _topology(rest, tets, fixed, mu=1.0e6, lam=0.0)
                write_run(directory, manifest, topology, beam_frames(E1_RECIPE, rest))
                control = {"run": str(directory), "gate": "self_intersection", "proves": "the fold is seen"}
                criteria = self.judge("E1", runs, controls=[self.static_control(runs), control])
                labels = [r["label"] for r in criteria["refusals"]]
                self.assertEqual("CONTROL_NOT_BOUND" not in labels, bound, criteria["refusals"])
                if bound:
                    self.assertEqual(labels, ["CONTROL_PASSED"])

    def test_waivable_controls_exclude_target_controls(self):
        for waivable in ({"E1": ["twist_tracking"]}, {"E2": ["self_intersection"]}):
            with self.subTest(waivable=waivable):
                with self.assertRaisesRegex(ValueError, "may be waived"):
                    C.check_gates({**GATES, "waivable_controls": waivable})
        C.check_gates(GATES)

    def test_empty_required_controls_never_pass(self):
        criteria = self.judge("E1", self.e1_runs(), gates="no-controls", controls=[])
        self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC", criteria["refusals"])
        self.assertIn("no required negative controls", " ".join(criteria["diagnostic_reasons"]))

    def test_control_of_another_configuration_is_refused(self):
        runs = self.e1_runs()
        control = self.static_control(runs)
        manifest_path = Path(control["run"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["arguments"]["graph"] = False
        manifest_path.write_text(json.dumps(manifest))
        criteria = self.judge("E1", runs, controls=[control])
        self.assertEqual(criteria["refusal"], "CONTROL_NOT_BOUND")

    def test_control_of_another_method_file_is_refused(self):
        """A control run of the tested preconditioner from another method file is not bound to the tested runs."""
        sgs = '{"method": "sgs", "sweeps": 1}'
        runs = self.e1_runs(edit=self.method_edit(), preconditioner=sgs)
        self.assertEqual(self.judge("E1", runs)["verdict"], "PASS")
        control = self.static_control(runs)
        manifest_path = Path(control["run"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.method_edit(DRAFT_METHOD)(manifest, None, manifest["arguments"]["cells"])
        manifest_path.write_text(json.dumps(manifest))
        criteria = self.judge("E1", runs, controls=[control, self.e1_controls(runs)[1]])
        self.assertEqual(criteria["refusal"], "CONTROL_NOT_BOUND")
        self.assertTrue(any("another method file" in r["detail"] for r in criteria["refusals"]), criteria["refusals"])


class TestTetStressE2(_JudgeCase):
    def controls(self, reference=None):
        """The E2 negative controls: the tested recipe with static targets, and the no-return variant recipe with
        its own reference run (``reference`` is the tested run's and is not used by the controls)."""
        static = self.e2_run("static", target="static", hands=False)
        stuck = self.e2_run("no-return", recipe_key="E2-noreturn")
        stuck_reference = self.e2_run("no-return-ref", scene="E2-ref", recipe_key="E2-noreturn")
        return [
            {"run": str(static.directory), "gate": "hand_tracking", "proves": "the hand gate sees static targets"},
            {
                "run": str(stuck.directory),
                "gate": "recovery",
                "reference": str(stuck_reference.directory),
                "proves": "the recovery gate sees hands that were not returned",
            },
        ]

    def test_e2_with_controls_passes(self):
        reference = self.e2_run("ref", scene="E2-ref")
        criteria = self.judge(
            "E2", [self.e2_run("e2", offset=0.0005)], reference=reference, controls=self.controls(reference)
        )
        self.assertEqual(criteria["verdict"], "PASS", (criteria["refusals"], criteria["missing_gates"]))
        self.assertAlmostEqual(criteria["recovery"]["max_distance_m"], 0.0005, places=12)

    def test_recovery_error_against_reference_run(self):
        reference = self.e2_run("ref", scene="E2-ref")
        criteria = self.judge("E2", [self.e2_run("e2", offset=0.002)], reference=reference)
        self.assertAlmostEqual(criteria["recovery"]["max_distance_m"], 0.002, places=12)
        self.assertAlmostEqual(criteria["gates"]["recovery"]["value"], 0.02, places=10)
        self.assertFalse(criteria["gates"]["recovery"]["pass"])
        self.assertEqual(criteria["verdict"], "FAIL")
        without = self.judge("E2", [self.e2_run("e2c")])
        self.assertEqual(without["refusal"], "MISSING_REFERENCE")

    def test_static_target_e2_never_passes(self):
        reference = self.e2_run("ref", scene="E2-ref")
        criteria = self.judge(
            "E2",
            [self.e2_run("e2", target="static", hands=False)],
            reference=reference,
            controls=self.controls(reference),
        )
        self.assertNotIn(criteria["verdict"], ("PASS", "PASS_DIAGNOSTIC"))
        self.assertFalse(criteria["gates"]["hand_tracking"]["pass"])
        self.assertTrue(any("negative-control target" in r for r in criteria["diagnostic_reasons"]))

    def test_reference_must_hold_hands_at_rest(self):
        moving = self.e2_run("ref", scene="E2-ref")
        left = self.body[3]
        x = moving.frames["x"].copy()
        x[3:, left, 0] -= 0.01
        frames = [(int(s), xi, vi) for s, xi, vi in zip(moving.frames["step"], x, moving.frames["v"], strict=True)]
        reference = C.load_run(write_run(self.work / "ref-moving", moving.manifest, moving.topology, frames))
        criteria = self.judge("E2", [self.e2_run("e2")], reference=reference)
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "REFERENCE_NOT_AT_REST"))

    def test_asset_hash_mismatch_is_refused(self):
        reference = self.e2_run("ref", scene="E2-ref")
        for name, change in (("sha256", "0" * 64), ("sha256_end", "1" * 64), ("provenance_sha256", "2" * 64)):
            with self.subTest(field=name):
                run = self.e2_run(f"e2-{name}", asset=self.repo.asset(**{name: change}))
                criteria = self.judge("E2", [run], reference=reference)
                self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "ASSET_MISMATCH"))

    def test_e2_judges_one_mesh(self):
        reference = self.e2_run("ref", scene="E2-ref")
        runs = [self.e2_run("e2-a"), self.e2_run("e2-b", offset=0.002)]
        criteria = self.judge("E2", runs, reference=reference, controls=self.controls())
        self.assertEqual(criteria["verdict"], "REFUSED")
        self.assertIn("MIXED_RUNS", [r["label"] for r in criteria["refusals"]])

    def test_recovery_control_needs_a_variant_recipe(self):
        """A no-return control on the tested recipe cannot be produced by the runner, and a variant of another
        material or dt tests another body: both are refused."""
        reference = self.e2_run("ref", scene="E2-ref")
        tested = self.e2_run("e2")
        static, stuck = self.controls()
        # The no-return frames under the tested recipe's record: what the runner cannot produce.
        held = C.load_run(stuck["run"])
        tested_record = self.e2_run("same")
        frames = [
            (int(s), x, v) for s, x, v in zip(held.frames["step"], held.frames["x"], held.frames["v"], strict=True)
        ]
        same_recipe = write_run(self.work / "same-held", tested_record.manifest, tested_record.topology, frames)
        stiff = self.e2_run("stiff", recipe_key="E2-stiff")
        stiff_reference = self.e2_run("stiff-ref", scene="E2-ref", recipe_key="E2-stiff")
        static_variant = self.e2_run("static-variant", recipe_key="E2-noreturn", target="static")
        flat = self.e2_run("flat", recipe_key="E2-flat")
        flat_reference = self.e2_run("flat-ref", scene="E2-ref", recipe_key="E2-flat")
        coarse_asset = self.repo.asset(
            path="data/tet/armadillo/coarse.npz", sha256=_sha(self.repo.coarse), sha256_end=_sha(self.repo.coarse)
        )
        coarse = self.e2_run("coarse", recipe_key="E2-coarse", asset=coarse_asset)
        coarse_reference = self.e2_run("coarse-ref", scene="E2-ref", recipe_key="E2-coarse", asset=coarse_asset)
        moving = self.e2_run("moving", hands=False, recipe_key="E2-noreturn", target="static")
        cases = {
            "tested recipe": [static, {**stuck, "run": str(same_recipe), "reference": str(reference.directory)}],
            "other material": [
                static,
                {**stuck, "run": str(stiff.directory), "reference": str(stiff_reference.directory)},
            ],
            "static target variant": [static, {**stuck, "run": str(static_variant.directory)}],
            "other height": [static, {**stuck, "run": str(flat.directory), "reference": str(flat_reference.directory)}],
            "other mesh pin": [
                static,
                {**stuck, "run": str(coarse.directory), "reference": str(coarse_reference.directory)},
            ],
            "hand control of a variant": [{**static, "run": str(moving.directory)}, stuck],
        }
        body_changes = {"other material": "material", "other height": "height_m", "other mesh pin": "meshes"}
        for name, controls in cases.items():
            with self.subTest(case=name):
                criteria = self.judge("E2", [tested], reference=reference, controls=controls)
                self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_NOT_BOUND"))
                if name in body_changes:
                    details = [r["detail"] for r in criteria["refusals"] if r["label"] == "CONTROL_NOT_BOUND"]
                    self.assertTrue(
                        any("outside" in d and f"'{body_changes[name]}'" in d for d in details), criteria["refusals"]
                    )
                    labels = {r["label"] for r in criteria["refusals"]}
                    self.assertNotIn("ASSET_MISMATCH", labels, criteria["refusals"])
        criteria = self.judge("E2", [tested], reference=reference, controls=[static, stuck])
        self.assertEqual(criteria["verdict"], "PASS", criteria["refusals"])

    def test_recovery_waiver_is_refused(self):
        reference = self.e2_run("ref", scene="E2-ref")
        static, _stuck = self.controls()
        criteria = self.judge(
            "E2", [self.e2_run("e2")], reference=reference, controls=[static, {"gate": "recovery", "waived": "x"}]
        )
        self.assertEqual((criteria["verdict"], criteria["refusal"]), ("REFUSED", "CONTROL_NOT_BOUND"))

    def test_recovery_control_error_is_not_evaluated(self):
        reference = self.e2_run("ref", scene="E2-ref")
        criteria = self.judge(
            "E2", [self.e2_run("e2")], gates="late-recovery", reference=reference, controls=self.controls()
        )
        self.assertEqual(criteria["verdict"], "REFUSED")
        self.assertIn("CONTROL_NOT_EVALUATED", [r["label"] for r in criteria["refusals"]])
        self.assertIn("recovery", criteria["missing_gates"])

    def test_b_armadillo_case_pins_by_the_recipe(self):
        """The mesh pin and the case spec come from the recipe; a case spec that differs from it is refused."""
        rest, tets, fixed, *_ = self.body
        cases = (
            ("B", {}, set()),
            ("B-badpin", {}, {"ASSET_MISMATCH"}),
            ("B", {"mesh_sha256": "3" * 64}, {"MODIFIED_RECIPE"}),
            ("B", {"span_factor": 1.3}, {"MODIFIED_RECIPE"}),
        )
        for recipe_key, changes, expected in cases:
            with self.subTest(recipe=recipe_key, changes=changes):
                recipe = self.repo.recipes[recipe_key]
                mesh = recipe["meshes"]["10k"]
                manifest = self.repo.manifest("B", recipe_key, case="arm-10k@1.15")
                spec = {**recipe["cases"]["arm-10k@1.15"], "mesh_path": mesh["path"], "mesh_sha256": mesh["sha256"]}
                manifest.update(asset=self.repo.asset(), case_spec={**spec, **changes})
                frames = [(s, rest, np.zeros_like(rest)) for s in range(3)]
                topology = _topology(rest, tets, fixed, mu=1.0, lam=1.0, dt=0.01)
                run = C.load_run(write_run(Path(tempfile.mkdtemp(dir=self.work)) / "b", manifest, topology, frames))
                criteria = self.judge("B", [run])
                labels = {r["label"] for r in criteria["refusals"]}
                self.assertEqual(labels & {"ASSET_MISMATCH", "MODIFIED_RECIPE"}, expected, criteria["refusals"])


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

    def test_inertial_torque_closes_the_balance(self):
        # A converged implicit Euler step of an accelerating twisted beam under gravity whose clamps move and carry
        # an arbitrary velocity: the free rows of the solver's residual vanish, M a - M g = f_int.
        rest, tets, fixed = self.beams[(8, 2, 2)]
        gravity = np.array([0.0, 0.0, -9.81])
        mech = C.Mechanics(_topology(rest, tets, fixed, mu=1.0e6, lam=0.0, gravity=gravity), "smith_log_stabilized")
        x = twist_about_x(rest, 0.2 * (rest[:, 0] / SIZE[0]) ** 2, CENTER)  # not an equilibrium
        x_previous = twist_about_x(rest, 0.19 * (rest[:, 0] / SIZE[0]) ** 2, CENTER)
        force = mech.forces(x)
        mass = _dense_mass(mech)
        free, clamp = np.flatnonzero(~fixed), np.flatnonzero(fixed)
        dt = 0.1
        v_previous = np.random.default_rng(7).standard_normal(rest.shape) * 0.01
        accel = (x - x_previous - dt * v_previous) / dt**2
        load = force + mech.row_mass()[:, None] * gravity - mass[:, clamp] @ accel[clamp]
        accel[free] = np.linalg.solve(mass[np.ix_(free, free)], load[free])
        v_previous[free] = (x[free] - x_previous[free] - dt**2 * accel[free]) / dt
        np.testing.assert_allclose(mech.mass_times(accel), mass @ accel, rtol=1e-12, atol=1e-15)
        tip = np.flatnonzero(rest[:, 0] > SIZE[0] - 1e-6)
        root = np.flatnonzero(rest[:, 0] < 1e-6)
        ends = C.axis_torque(x, force, tip, CENTER) + C.axis_torque(x, force, root, CENTER)
        inertial = C.inertial_torque(mech, x, x_previous, v_previous, dt, free, CENTER, gravity)
        self.assertGreater(abs(ends), 1e-3 * abs(C.axis_torque(x, force, tip, CENTER)))
        self.assertAlmostEqual(inertial / ends, 1.0, places=9)
        # About the beam axis gravity has no torque (each section's centroid stays on it); about the edge line
        # y = z = 0 the same identity holds only with the gravity term.
        edge = (0.0, 0.0)
        ends = C.axis_torque(x, force, tip, edge) + C.axis_torque(x, force, root, edge)
        self.assertAlmostEqual(
            C.inertial_torque(mech, x, x_previous, v_previous, dt, free, edge, gravity) / ends, 1.0, 9
        )
        self.assertGreater(abs(C.inertial_torque(mech, x, x_previous, v_previous, dt, free, edge) / ends - 1.0), 1e-2)

    def test_reaction_balance_closes_on_solver_steps(self):
        """Solver steps (CPU FP64) of a beam whose tip is twisted while the interior starts untwisted with a random
        velocity: the end torques are balanced by inertia, and the judge's residual form closes them to the Newton
        tolerance about the axis and, with its gravity term, about the edge line."""
        cells, size, dt = (6, 1, 1), (0.5, 0.05, 0.05), 2.0e-3
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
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
            k_mu=1.0e5,
            k_lambda=1.0e5,
            k_damp=0.0,
            add_surface_mesh_edges=False,
            particle_radius=0.001,
        )
        rest = np.asarray(builder.particle_q, dtype=float)
        root, tip = rest[:, 0] < 1e-9, rest[:, 0] > size[0] - 1e-9
        center = (0.5 * size[1], 0.5 * size[2])
        start = rest.copy()
        start[tip] = twist_about_x(rest[tip], np.full(int(tip.sum()), 0.3), center)
        velocity = np.random.default_rng(5).standard_normal(rest.shape) * 0.05
        velocity[root | tip] = 0.0
        for i, v in enumerate(velocity):
            builder.particle_qd[i] = wp.vec3(*v)
        scene = TetStressScene(
            builder, start, root | tip, density=1000.0, dt=dt, precision="fp64", device="cpu", use_cuda_graph=False
        )
        topology = run_tet_stress._topology(scene, {})
        mech = C.Mechanics(topology, "smith_log_stabilized")
        free = np.flatnonzero(~(root | tip))
        frames = [(scene.state.particle_q.numpy().astype(float), scene.state.particle_qd.numpy().astype(float))]
        for _ in range(3):
            self.assertEqual(scene.step().status, SolverMonolithic.Status.SUCCESS)
            frames.append((scene.state.particle_q.numpy().astype(float), scene.state.particle_qd.numpy().astype(float)))
        run = SimpleNamespace(topology=topology, frames={"x": np.stack([x for x, _v in frames])})
        for step in range(1, len(frames)):
            (x, _v), (x_previous, v_previous) = frames[step], frames[step - 1]
            ends = C.twist_frame(mech, run, step, size, (0.25, 0.75))
            tip_torque, total = ends["torque_tip"], ends["torque_tip"] + ends["torque_root"]
            inertial = C.inertial_torque(mech, x, x_previous, v_previous, dt, free, center, topology["gravity"])
            self.assertGreater(abs(inertial), 0.5 * abs(tip_torque))  # a dynamic step, not a quasi-static one
            self.assertLess(abs(total - inertial) / abs(tip_torque), 1.0e-4)
            edge = (0.0, 0.0)
            force = mech.forces(x)
            about_edge = C.axis_torque(x, force, np.flatnonzero(tip), edge) + C.axis_torque(
                x, force, np.flatnonzero(root), edge
            )
            with_gravity = C.inertial_torque(mech, x, x_previous, v_previous, dt, free, edge, topology["gravity"])
            self.assertLess(abs(about_edge - with_gravity) / abs(about_edge), 1.0e-4)
            without = C.inertial_torque(mech, x, x_previous, v_previous, dt, free, edge)
            self.assertGreater(abs(about_edge - without) / abs(about_edge), 1.0e-2)

    def test_reaction_balance_detects_unbalanced_end(self):
        gates = copy.deepcopy(GATES)
        gates["reaction_balance"]["relative_max"] = 0.05
        self.repo.write(f"{FIXTURES}/{GATES_FILES['gates'][0]}.json", gates)
        self.repo.commit("tight")
        sha = self.repo.head()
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

            def dynamic(frames, cells):
                # The kicked positions with the velocities that make every step a converged implicit Euler step:
                # M (x_n - x_n-1 - dt v_n-1) / dt^2 = f_int(x_n) on free rows, clamp rows unaccelerated.
                rest, tets, fixed = self.beams[tuple(cells)]
                mech = C.Mechanics(_topology(rest, tets, fixed, mu=1.0e6, lam=0.0), "smith_log_stabilized")
                mass = _dense_mass(mech)
                free, dt = np.flatnonzero(~fixed), 0.1
                kicked = kick(frames, cells)
                velocities = [(x - x_previous) / dt for (_s, x_previous, _v), (_t, x, _w) in itertools.pairwise(kicked)]
                velocities.append(velocities[-1])
                for n in range(1, len(kicked)):
                    x = kicked[n][1]
                    accel = np.linalg.solve(mass[np.ix_(free, free)], mech.forces(x)[free])
                    velocities[n - 1][free] -= dt * accel
                return [(step, x, v) for (step, x, _v), v in zip(kicked, velocities, strict=True)]

            balanced = self.judge("E1", self.e1_runs(edit=edit))
            self.assertIsNone(balanced["refusal"], balanced["refusals"])
            self.assertTrue(balanced["gates"]["reaction_balance"]["pass"], balanced["gates"]["reaction_balance"])
            criteria = self.judge("E1", self.e1_runs(edit=edit, frames_edit=kick))
            self.assertFalse(criteria["gates"]["reaction_balance"]["pass"], criteria["gates"]["reaction_balance"])
            self.assertEqual(criteria["verdict"], "FAIL")
            # The same unbalanced ends with the angular momentum they change: the inertial term closes the balance.
            moving = self.judge("E1", self.e1_runs(edit=edit, frames_edit=dynamic))
            self.assertTrue(moving["gates"]["reaction_balance"]["pass"], moving["gates"]["reaction_balance"])
            self.assertGreater(
                moving["per_run"][0]["diagnostics"]["reaction_balance"]["largest_inertial_torque_n_m"], 0
            )
        finally:
            self.repo.git("reset", "-q", "--hard", self.repo.sha)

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
        # A solution without warping (stiffness G I_p) fails the 5 % gate: I_p / J = 1.1856 for a square.
        self.assertAlmostEqual((1 / 6) / C.torsion_constant(1.0, 1.0), 1.1856, places=4)


class TestTetStressRunnerContract(unittest.TestCase):
    def test_runner_arguments_match_judge(self):
        args = run_tet_stress.parse_arguments(["B", "--recipe", "r.json", "--precision", "fp64", "--output", "o"])
        self.assertEqual(set(vars(args)), C.ARGUMENTS)

    def test_nonfinite_step_is_a_hard_failure(self):
        finite = {"x": np.zeros((2, 3)), "v": np.zeros((2, 3))}
        for label in ("CONVERGED", "STOPPED_ACCEPTED"):
            self.assertEqual(run_tet_stress.finite_publication(label, finite), (label, None))
            for key in ("x", "v"):
                frame = {**finite, key: np.array([[0.0, np.nan, 0.0], [0.0, 0.0, 0.0]])}
                demoted, error = run_tet_stress.finite_publication(label, frame)
                self.assertEqual(demoted, "HARD_FAILURE")
                self.assertIn(label, error)
        self.assertEqual(run_tet_stress.finite_publication("HARD_FAILURE", None), ("HARD_FAILURE", None))

    def test_frame_steps_keep_phase_ends(self):
        recipe = {"phases": [{"name": "a", "steps": 3}, {"name": "b", "steps": 4}]}
        self.assertEqual(C.frame_steps(recipe, 7, 2), [0, 2, 3, 4, 6, 7])
        schedule = {"phases": [{"name": "a", "steps": 4, "end_angle_rad": 1.0}]}
        self.assertEqual(C.scheduled_value(schedule, "end_angle_rad", 1), 0.25)

    def test_committed_fixtures_are_frozen(self):
        fixtures = Path(run_tet_stress.__file__).with_name("fixtures")
        gates_path = fixtures / "tet_stress_gates_frozen_v1.json"
        gates = json.loads(gates_path.read_text())
        C.check_gates(gates)
        self.assertEqual(gates["status"], "frozen")
        self.assertTrue(C.CANONICAL_GATES.fullmatch(f"scripts/monolithic_reference/fixtures/{gates_path.name}"))
        for scene in ("E1", "E2"):
            self.assertLessEqual(set(C.REQUIRED_GATES[scene]), set(gates["hard_gates"][scene]))
        recipes = {}
        for name in ("e1_twist", "e2_armadillo", "e1_overtwist", "e2_noreturn", "e1_short", "e1_short40"):
            path = fixtures / f"tet_stress_{name}_frozen_v1.json"
            recipes[name] = json.loads(path.read_text())
            with self.subTest(recipe=name):
                self.assertEqual(recipes[name]["status"], "frozen")
                self.assertTrue(C.CANONICAL_RECIPE.fullmatch(f"scripts/monolithic_reference/fixtures/{path.name}"))
                run_tet_stress.solver_settings(recipes[name])
                names = {phase for phase, *_ in C.phase_windows(recipes[name])}
                for listed in gates["energy"]["phases"][recipes[name]["scene"]]:
                    self.assertIn(listed, names)
                if recipes[name]["scene"] == "E1":
                    self.assertLessEqual(set(gates["reaction_balance"]["phases"]), names)
        self.assertFalse(list(fixtures.glob("tet_stress_e[12]_*_draft_v*.json")))
        # The method files the pr cases and daily jobs run: frozen, canonical, spelled as the solver normalizes
        # them (a file the solver reads differently is an ERROR only when the pr tier runs; P10d PR3 review 2).
        self.assertFalse(list(fixtures.glob("tet_preconditioner_method_draft_v*.json")))
        methods = sorted(fixtures.glob("tet_preconditioner_method_frozen_v*.json"))
        self.assertTrue(methods)
        for path in methods:
            with self.subTest(method=path.name):
                method = json.loads(path.read_text())
                self.assertEqual(method["status"], "frozen")
                self.assertTrue(C.CANONICAL_METHOD.fullmatch(f"scripts/monolithic_reference/fixtures/{path.name}"))
                option = method["preconditioner"]
                self.assertEqual(preconditioner_api.parse_preconditioner(option).as_dict(), option)
        for scene, waivable in gates["waivable_controls"].items():
            self.assertLessEqual(set(waivable), set(gates["required_controls"][scene]))
            self.assertFalse(set(waivable) & C.TARGET_CONTROLS)
        # The negative-control variants differ from their tested recipe only where a variant may.
        for variant, tested in (("e1_overtwist", "e1_twist"), ("e2_noreturn", "e2_armadillo")):
            with self.subTest(variant=variant):
                a, b = recipes[variant], recipes[tested]
                differing = {key for key in set(a) | set(b) if a.get(key) != b.get(key)}
                self.assertLessEqual(differing, C.VARIANT_FIELDS | {"description"})
                self.assertIn("phases", differing)
        # The pr short cases are the tested E1 recipe on one mesh with their own phases; both take one schedule.
        for short in ("e1_short", "e1_short40"):
            with self.subTest(short=short):
                a, b = recipes[short], recipes["e1_twist"]
                self.assertLessEqual(
                    {key for key in set(a) | set(b) if a.get(key) != b.get(key)}, {"cells", "phases", "description"}
                )
                self.assertIn(a["cells"][0], b["cells"])
                self.assertEqual(a["phases"], recipes["e1_short"]["phases"])

    def test_smoothstep_schedule(self):
        recipe = {
            "phases": [
                {"name": "ramp", "steps": 4, "x": 2.0, "profile": "smoothstep"},
                {"name": "hold", "steps": 2, "x": 2.0},
            ]
        }
        values = [C.scheduled_value(recipe, "x", step) for step in range(0, 7)]
        np.testing.assert_allclose(values, [0.0, 0.3125, 1.0, 1.6875, 2.0, 2.0, 2.0])
        # The steps of a smoothstep ramp start and end below the linear rate 0.5 and peak above it.
        steps = np.diff(values[:5])
        self.assertLess(steps[0], 0.5)
        self.assertLess(steps[-1], 0.5)
        self.assertAlmostEqual(max(steps), 0.6875)
        linear = {"phases": [{"name": "ramp", "steps": 4, "x": 2.0}]}
        self.assertEqual([C.scheduled_value(linear, "x", s) for s in range(5)], [0.0, 0.5, 1.0, 1.5, 2.0])
        with self.assertRaisesRegex(ValueError, "profile 'cubic'"):
            C.scheduled_value({"phases": [{"name": "ramp", "steps": 2, "x": 1.0, "profile": "cubic"}]}, "x", 1)

    def test_recipe_solver_block(self):
        settings = run_tet_stress.solver_settings(
            {"solver": {"newton_max_iterations": 30, "tet_initial_guess": "feasible_velocity"}}
        )
        self.assertEqual(settings["newton_max_iterations"], 30)
        self.assertEqual(settings["solver_options"], {"tet_initial_guess": "feasible_velocity"})
        self.assertNotIn("solver_options", run_tet_stress.solver_settings({}))
        with self.assertRaisesRegex(ValueError, r"unknown keys \['newton_iterations'\]"):
            run_tet_stress.solver_settings({"solver": {"newton_iterations": 30}})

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


SEED_MASKS = (0, 2, 1, 3, 15, 0)


def _block_jacobi_probe():
    """A tets-only method that applies block Jacobi under another name."""
    return replace(preconditioner_api.METHODS["block_jacobi"], tets_only=True, single_world=True)


class _StepMasks:
    """Stands in for the device seed mask: each read (one per solved step) returns the next step's mask."""

    def __init__(self, masks):
        self._masks = iter(masks)

    def numpy(self):
        return np.array([next(self._masks)])


class TestTetStressRunner(unittest.TestCase):
    """The runner drives E1 and E2 through the solver's tet control (CPU FP64, a few steps of small meshes)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.e1_recipe = root / "e1.json"
        cls.e1_recipe.write_text(json.dumps({**E1_RECIPE, "phases": E1_RECIPE["phases"][:3]}))
        cls.e1_feasible = root / "e1-feasible.json"
        cls.e1_feasible.write_text(
            json.dumps(
                {**E1_RECIPE, "phases": E1_RECIPE["phases"][:3], "solver": {"tet_initial_guess": "feasible_velocity"}}
            )
        )
        # A box standing z up in the armadillo frame (raw y up): the end columns of its upper half are the hands.
        builder = newton.ModelBuilder()
        builder.add_soft_grid(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=4,
            dim_y=4,
            dim_z=1,
            cell_x=0.025,
            cell_y=0.025,
            cell_z=0.025,
            density=1000.0,
            k_mu=1.0,
            k_lambda=1.0,
            k_damp=0.0,
            add_surface_mesh_edges=False,
        )
        mesh = root / "box.npz"
        np.savez(
            mesh, vertices=np.asarray(builder.particle_q, float), tets=np.asarray(builder.tet_indices).reshape(-1, 4)
        )
        e2 = copy.deepcopy(E2_RECIPE)
        e2["meshes"] = {"box": {"path": str(mesh), "sha256": hashlib.sha256(mesh.read_bytes()).hexdigest()}}
        e2["phases"] = E2_RECIPE["phases"][:3]
        cls.e2_recipe = root / "e2.json"
        cls.e2_recipe.write_text(json.dumps(e2))
        cls.runs = {}
        for name, argv in (
            ("e1", ["E1", "--recipe", str(cls.e1_recipe), "--cells", "4", "1", "1"]),
            ("e1-static", ["E1", "--recipe", str(cls.e1_recipe), "--cells", "4", "1", "1", "--target", "static"]),
            ("e2", ["E2", "--recipe", str(cls.e2_recipe), "--mesh", "box"]),
            ("e2-ref", ["E2-ref", "--recipe", str(cls.e2_recipe), "--mesh", "box"]),
            ("e1-feasible", ["E1", "--recipe", str(cls.e1_feasible), "--cells", "4", "1", "1"]),
            ("e1-shortened", ["E1", "--recipe", str(cls.e1_feasible), "--cells", "4", "1", "1"]),
            ("e1-probe", ["E1", "--recipe", str(cls.e1_recipe), "--cells", "4", "1", "1", "--preconditioner", "probe"]),
        ):
            output = root / name
            arguments = [*argv, "--precision", "fp64", "--device", "cpu", "--output", str(output)]
            with ExitStack() as stack:
                stack.enter_context(mock.patch("builtins.print"))
                if name == "e1-shortened":
                    # Per-step masks: bit 0 is set on steps 3 (half length), 4 (quarter) and 5 (every length).
                    masks = _StepMasks(SEED_MASKS)
                    stack.enter_context(mock.patch.object(run_tet_stress, "seed_rejections", return_value=masks))
                if name == "e1-probe":
                    # Block Jacobi under another method name: the option must reach the solver unchanged.
                    stack.enter_context(mock.patch.dict(preconditioner_api.METHODS, {"probe": _block_jacobi_probe()}))
                code = run_tet_stress.main(arguments)
            cls.runs[name] = (code, C.load_run(output))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_of(self, name):
        code, run = self.runs[name]
        self.assertEqual(code, 0, run.summary)
        self.assertEqual(run.summary["status"], "COMPLETE", run.summary)
        self.assertEqual(run.summary["published_steps"], 6)
        return run

    def test_runner_passes_the_preconditioner(self):
        """The requested preconditioner reaches the solver and its report; a refused one writes nothing."""
        default, probe = self.run_of("e1"), self.run_of("e1-probe")
        self.assertEqual(default.manifest["preconditioner"], {"method": "block_jacobi"})
        self.assertEqual(default.manifest["solver_preconditioner"], {"method": "block_jacobi"})
        self.assertEqual(probe.manifest["preconditioner"], {"method": "probe"})
        self.assertEqual(probe.manifest["solver_preconditioner"], {"method": "probe"})
        for key in ("x", "v"):
            np.testing.assert_array_equal(probe.frames[key], default.frames[key])
        # A non-default method without a committed method file never binds.
        gates_path = Path(FIXTURES, "tet_stress_gates_frozen_v1.json")
        gates = json.loads(gates_path.read_text())
        default_labels, probe_labels = (
            {label for label, _ in C.binding_problems(run, gates_path, gates)[0]} for run in (default, probe)
        )
        self.assertIn("MISSING_METHOD", probe_labels)
        self.assertNotIn("MISSING_METHOD", default_labels)
        self.assertNotIn("PRECONDITIONER_MISMATCH", probe_labels | default_labels)
        output = Path(self.tmp.name) / "refused"
        arguments = ["E1", "--recipe", str(self.e1_recipe), "--cells", "4", "1", "1", "--precision", "fp64"]
        with self.assertRaisesRegex(ValueError, r"Unknown preconditioner method 'no_such_method'"):
            run_tet_stress.main([*arguments, "--preconditioner", "no_such_method", "--output", str(output)])
        self.assertFalse(output.exists())

    def test_seed_record_follows_the_policy(self):
        """A feasible-velocity run records each step's rejected seed lengths and lists the shortened steps."""
        velocity, feasible, shortened = (self.run_of(n) for n in ("e1", "e1-feasible", "e1-shortened"))
        self.assertIsNone(velocity.summary["seed_shortened_steps"])
        self.assertTrue(all("seed_rejections" not in row for row in velocity.steps))
        self.assertEqual(feasible.manifest["solver_tet_initial_guess"], "feasible_velocity")
        self.assertEqual(feasible.summary["seed_shortened_steps"], [])
        self.assertEqual([row["seed_rejections"] for row in feasible.steps], [0] * 6)
        self.assertEqual(shortened.summary["seed_shortened_steps"], [3, 4, 5])
        self.assertEqual(
            [(row["step"], row["seed_rejections"]) for row in shortened.steps], list(enumerate(SEED_MASKS, 1))
        )
        gates = json.loads(Path(FIXTURES, "tet_stress_gates_frozen_v1.json").read_text())
        for run, expected in ((velocity, None), (feasible, []), (shortened, [3, 4, 5])):
            self.assertEqual(C.record_problems(run), [])
            diagnostics = C.evaluate_run(run, gates, "E1")[1]
            self.assertEqual(diagnostics["seed"]["shortened_steps"], expected)

    def test_seed_record_must_agree(self):
        """A summary, row mask or policy that disagrees with the rest of the seed record is a broken record."""
        cases = {
            "summary": lambda run: run.summary.update(seed_shortened_steps=[3, 4]),
            "row": lambda run: run.steps[1].update(seed_rejections=1),
            "range": lambda run: run.steps[1].update(seed_rejections=16),
            "unmasked": lambda run: run.steps[1].pop("seed_rejections"),
            "policy": lambda run: run.manifest.update(solver_tet_initial_guess="velocity"),
            "unlisted": lambda run: run.summary.update(seed_shortened_steps=None),
            "summary dropped": lambda run: run.summary.pop("seed_shortened_steps"),
        }
        for name, tamper in cases.items():
            with self.subTest(name):
                run = copy.deepcopy(self.run_of("e1-shortened"))
                tamper(run)
                self.assertNotEqual(C.seed_problems(run), [])
                self.assertNotEqual(C.record_problems(run), [])
        velocity = copy.deepcopy(self.run_of("e1"))
        velocity.steps[0]["seed_rejections"] = 0
        self.assertNotEqual(C.seed_problems(velocity), [])

    def test_a_run_failing_before_its_first_step_keeps_its_seed_record(self):
        """A feasible_velocity run that fails after its scene is built but before its first step (here the target
        schedule raises) records no shortened steps ([], not None): the seed record agrees with itself, so the
        judge and the pr case report the run's own failure, not a broken seed record."""
        argv = ["E1", "--recipe", str(self.e1_feasible), "--cells", "4", "1", "1", "--precision", "fp64"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch("builtins.print"):
            output = Path(tmp) / "failed"
            with mock.patch.object(run_tet_stress, "target_schedule", side_effect=RuntimeError("schedule refused")):
                code = run_tet_stress.main([*argv, "--device", "cpu", "--output", str(output)])
            run = C.load_run(output)
        self.assertEqual(code, 1)
        self.assertEqual((run.summary["status"], run.summary["attempted_requests"]), ("HARD_FAILURE", 0))
        self.assertIn("schedule refused", run.summary["error"])
        self.assertEqual(run.manifest["solver_tet_initial_guess"], "feasible_velocity")
        self.assertEqual(run.summary["seed_shortened_steps"], [])
        self.assertEqual(C.seed_problems(run), [])

    def test_seed_record_follows_the_record_version(self):
        """The runner writes manifest schema 2, whose records always carry the seed record: a schema 2 record that
        lost both the summary list and the row masks is broken. A schema 1 record, written before the runner
        reported seeds, has neither and is not."""
        for name in ("e1", "e1-feasible"):
            with self.subTest(run=name):
                run = self.run_of(name)
                self.assertEqual(run.manifest["schema_version"], 2)
                self.assertEqual(C.seed_problems(run), [])
                stripped = copy.deepcopy(run)
                stripped.summary.pop("seed_shortened_steps")
                for row in stripped.steps:
                    row.pop("seed_rejections", None)
                self.assertNotEqual(C.seed_problems(stripped), [])
                self.assertNotEqual(C.record_problems(stripped), [])
                stripped.manifest["schema_version"] = 1
                self.assertEqual(C.seed_problems(stripped), [])

    def test_beam_end_follows_the_schedule(self):
        run = self.run_of("e1")
        recipe = json.loads(self.e1_recipe.read_text())
        tip = np.asarray(run.topology["rest_positions"])[:, 0] > SIZE[0] - 1e-6
        root = np.asarray(run.topology["rest_positions"])[:, 0] < 1e-6
        start = run.frames["x"][0]
        for step, x in zip(run.frames["step"][1:], run.frames["x"][1:], strict=True):
            angle = C.scheduled_value(recipe, "end_angle_rad", int(step))
            expected = twist_about_x(start[tip], np.full(int(tip.sum()), angle), CENTER)
            np.testing.assert_array_equal(x[tip], expected)
            np.testing.assert_array_equal(x[root], start[root])
            row = run.steps[int(step) - 1]
            self.assertEqual(row["target"], {"end_angle_rad": angle})
        # The interior turns with the end: the mid-span section turned by a part of the end's angle.
        rest = np.asarray(run.topology["rest_positions"], dtype=float)
        middle = np.abs(rest[:, 0] - 0.5 * SIZE[0]) < 1e-6
        x = run.frames["x"][-1]
        turned = np.arctan2(x[middle, 2] - CENTER[1], x[middle, 1] - CENTER[0]) - np.arctan2(
            rest[middle, 2] - CENTER[1], rest[middle, 1] - CENTER[0]
        )
        angle = C.scheduled_value(recipe, "end_angle_rad", 6)
        self.assertTrue(np.all((turned > 0.2 * angle) & (turned < 0.8 * angle)), turned)

    def test_static_target_holds_the_beam(self):
        run = self.run_of("e1-static")
        fixed = np.asarray(run.topology["fixed"], bool)
        for x in run.frames["x"]:
            np.testing.assert_array_equal(x[fixed], run.frames["x"][0][fixed])
            # The free vertices stay at rest up to the Model's FP32 rounding of the rest shape.
            np.testing.assert_allclose(x, run.frames["x"][0], rtol=0, atol=1.0e-8)
        self.assertEqual({json.dumps(r["target"]) for r in run.steps}, {json.dumps({"end_angle_rad": 0.0})})
        self.assertEqual(run.manifest["arguments"]["target"], "static")

    def test_hands_follow_the_schedule(self):
        recipe = json.loads(self.e2_recipe.read_text())
        for name, held in (("e2", False), ("e2-ref", True)):
            with self.subTest(run=name):
                run = self.run_of(name)
                rest = np.asarray(run.topology["rest_positions"], dtype=float)
                left, right = (np.asarray(run.topology[k], bool) for k in ("left", "right"))
                feet = np.asarray(run.topology["feet"], bool)
                self.assertTrue(left.any() and right.any() and feet.any())
                half = 0.5 * (rest[:, 0].max() - rest[:, 0].min())
                start = run.frames["x"][0]
                for step, x in zip(run.frames["step"][1:], run.frames["x"][1:], strict=True):
                    factor = 1.0 if held else C.scheduled_value(recipe, "span_factor", int(step), initial=1.0)
                    expected = start.copy()
                    expected[left, 0] -= (factor - 1.0) * half
                    expected[right, 0] += (factor - 1.0) * half
                    hands = left | right
                    np.testing.assert_array_equal(x[hands | feet], expected[hands | feet])
                # The judge measures from the FP64 rest shape; the Model positions round it to FP32.
                self.assertLess(C.hand_tracking(run, recipe, constant=1.0 if held else None), 1.0e-7)

    def test_compressed_cube_holds_its_top_face(self):
        """A near-incompressible cube with a ``height_factor`` below 1 (plan D10) starts homogeneously compressed
        along z with its base and top faces fixed there; its rest shape is the cube. The B recipe runs it at 0.9
        for every Poisson ratio of the uncompressed cubes; a factor outside (0, 1] is an error."""
        recipe = json.loads(
            (Path(run_tet_stress.__file__).with_name("fixtures") / f"{RECIPE_FILES['B']}.json").read_text()
        )
        cubes = [c for c in recipe["cases"].values() if c["builder"] == "incompressible_cube"]
        pressed = [c for c in cubes if "height_factor" in c]
        self.assertEqual(
            sorted(c["poisson"] for c in pressed), sorted(c["poisson"] for c in cubes if "height_factor" not in c)
        )
        self.assertEqual({c["height_factor"] for c in pressed}, {0.9})
        build = run_tet_stress.BUILDERS["incompressible_cube"]
        options = {"device": "cpu", "precision": "fp64", "use_cuda_graph": False}
        spec = {"builder": "incompressible_cube", "cells": 3, "poisson": 0.45, "height_factor": 0.9}
        cube = build(spec, options)
        height = cube.rest[:, 2].max()
        base, top = cube.rest[:, 2] < 1e-9, cube.rest[:, 2] > height - 1e-9
        np.testing.assert_array_equal(cube.fixed, base | top)
        np.testing.assert_allclose(cube.start[:, 2], 0.9 * cube.rest[:, 2], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(cube.start[:, :2], cube.rest[:, :2])
        np.testing.assert_allclose(cube.model_positions(), cube.start, rtol=0, atol=1e-7)
        plain = build({**spec, "height_factor": 1.0}, options)
        np.testing.assert_array_equal(plain.fixed, base)
        np.testing.assert_array_equal(plain.start, plain.rest)
        for bad in (0.0, 1.2):
            with self.assertRaisesRegex(ValueError, "height_factor"):
                build({**spec, "height_factor": bad}, options)

    def test_targets_need_a_moving_scene(self):
        for argv, message in (
            (["B", "--recipe", "r.json", "--target", "static"], "E1 and E2 only"),
            (["E2-ref", "--recipe", "r.json", "--target", "static"], "E1 and E2 only"),
        ):
            args = run_tet_stress.parse_arguments([*argv, "--precision", "fp64", "--output", "o"])
            with self.assertRaisesRegex(ValueError, message):
                run_tet_stress.execute(args)

    def test_cases_follow_the_recipe(self):
        e1 = json.loads(self.e1_recipe.read_text())
        args = run_tet_stress.parse_arguments(
            ["E1", "--recipe", "r.json", "--cells", "4", "1", "1", "--precision", "fp64", "--output", "o"]
        )
        spec, planned = run_tet_stress.resolve_case(e1, args)
        self.assertEqual(planned, 6)
        self.assertEqual(
            (spec["builder"], spec["cells"], spec["mu_pa"], spec["lambda_pa"], spec["dt"]),
            ("twisting_beam", [4, 1, 1], 1.0e6, 0.0, 0.1),
        )
        for argv, recipe, message in (
            (["E1", "--cells", "5", "1", "1"], e1, "no beam cells"),
            (["E1", "--mesh", "box"], e1, "takes --cells"),
            (["E2", "--mesh", "box"], e1, "not E2"),
            (["E2", "--mesh", "other"], json.loads(self.e2_recipe.read_text()), "takes --mesh"),
            (["E1", "--cells", "4", "1", "1"], {**e1, "gravity_m_s2": [0.0, 0.0, -9.81]}, "no gravity"),
        ):
            with self.subTest(argv=argv):
                args = run_tet_stress.parse_arguments(
                    [*argv, "--recipe", "r.json", "--precision", "fp64", "--output", "o"]
                )
                with self.assertRaisesRegex(ValueError, message):
                    run_tet_stress.resolve_case(recipe, args)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
    def test_render_draws_the_recorded_frames(self):
        run = self.run_of("e1")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "render"
            index = render_tet_stress.render(
                render_tet_stress.parse_arguments([str(run.directory), "--output", str(output), "--every", "4"])
            )
            self.assertEqual([image["step"] for image in index["images"]], [0, 4, 6])
            for image in index["images"]:
                data = (output / image["file"]).read_bytes()
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(hashlib.sha256(data).hexdigest(), image["sha256"])
            self.assertEqual(index["record_digests"], C.record_digests(run.directory))
            self.assertLess(index["color_range"][0], index["color_range"][1])
            self.assertIsNone(index["gif"])
            animated = render_tet_stress.render(
                render_tet_stress.parse_arguments(
                    [str(run.directory), "--output", str(Path(tmp) / "gif"), "--every", "4", "--gif", "5"]
                )
            )
            data = (Path(tmp) / "gif" / "motion.gif").read_bytes()
            self.assertEqual(data[:6], b"GIF89a")
            self.assertEqual(animated["gif"], {"file": "motion.gif", "fps": 5.0, "frames": 3, "sha256": _sha(data)})
            with self.assertRaisesRegex(ValueError, "positive frame rate"):
                render_tet_stress.render(
                    render_tet_stress.parse_arguments([str(run.directory), "--output", str(output / "y"), "--gif", "0"])
                )
            with self.assertRaisesRegex(ValueError, "no recorded frame"):
                render_tet_stress.render(
                    render_tet_stress.parse_arguments(
                        [str(run.directory), "--output", str(output / "x"), "--steps", "9"]
                    )
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
