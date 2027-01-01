# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Judge the tactile layer scenes recorded by ``run_tactile_layer`` (P14 E1, E1T, E1b, E2F).

    python -m scripts.monolithic_reference.tactile_layer_criteria E1 <run dir> ... --gates <json> --reference <json> \\
        --control <run dir> ... --output <json>

The judge binds every run to its commit, recipe, gates and reference table, rebuilds the scene from the recipe, and
recomputes each gate from the stored frames, step rows and contact samples. The gates of the driven finger (E2F) are
in ``tactile_finger_criteria`` and need no reference table; those of a press are:

- ``depth``: the travel at the end of a hold against the finite element reference (gel) or load / (stiffness x flat
  area of the punch mesh) (plane);
- ``balance``: the contact force on the indenter, and the reaction of the bonded face recomputed from the positions
  (gel) or the sum of the contact samples (plane), against the load; ``settled``: the change of the travel since the
  previous frame of the hold;
- ``min_det_f`` over the stored frames (every ``frame_stride`` steps and at the end of every ramp and hold);
- ``side_share``: normal force on the vertical wall of the punch;
- ``stopped``: steps published without convergence;
- ``same_travel``: the travel against another variant of the same scene, where the gates pair two variants.

The verdict is REFUSED for a record that is not bound, FAIL for a failed or missing hard gate or a hard failure,
PASS_DIAGNOSTIC outside the acceptance configuration (FP32, CUDA production graphs, frozen files, all features, clean
judge of the same commit, every negative control) and PASS otherwise. A ``report_only`` variant is evaluated and
never judged. A control leaves out one feature of one variant. It must be a complete run that fails the gate the
feature serves, in the stated direction, and passes every other gate except those listed with it. Where ``stopped`` is
listed (scenes with pads on links only), the control must fail its gate before the first step that stops, because a step
without convergence explains nothing, and no more than one step, or ``MOST_STOPPED`` of them, may stop.
"""

import argparse
import importlib
import json
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import tactile_finger_criteria, tactile_grip_criteria
from .cloth_contact_run import _plain, write_json
from .run_tactile_layer import enabled_features, frame_steps
from .tactile_finger_scenes import SCENES as FINGER_SCENES
from .tactile_grip_scenes import SCENES as GRIP_SCENES
from .tactile_layer_scenes import feature_options, gel_slab, punch_mesh, scheduled_load, travel
from .tactile_reference import SCHEMA as REFERENCE_SCHEMA
from .tactile_reference import row_input
from .tet_contact_criteria import graph_replay_growth
from .tet_stress_criteria import (
    _gate,
    _git,
    _sha256,
    _sha256_bytes,
    _worse,
    committed_bytes,
    identity_problems,
    newton_from_source,
    repository_path,
)
from .tet_stress_scenes import lame, tet_volumes

SCHEMA = "tactile-layer-criteria/1"
PRESSES = ("E1", "E1T", "E1b")
JUDGES = dict.fromkeys(FINGER_SCENES, tactile_finger_criteria) | dict.fromkeys(GRIP_SCENES, tactile_grip_criteria)
"""Scenes with pads on driven links, which need no reference table, and the module that judges them."""
SCENES = (*PRESSES, *JUDGES)
ARGUMENTS = frozenset(("recipe", "variant", "without", "precision", "device", "graph", "max_steps", "output"))
GATES = {
    "gel": ("stopped", "min_det_f", "settled", "balance", "depth"),
    "plane": ("stopped", "settled", "balance", "depth", "side_share"),
}
GATE_FIELDS = frozenset(
    "schema status description max_stopped_steps min_det_f settled balance depth side_share active_side_share"
    " reference_own_error same_travel controls".split()
)
PUBLISHED = ("CONVERGED", "STOPPED_ACCEPTED")
MOST_STOPPED = 0.01
"""Share of the steps of a control that may be published without convergence where the gates allow any."""
DIRECTIONS = {"shallow": -1, "deep": 1}
CANONICAL = "scripts/monolithic_reference/fixtures/tactile_layer_{}_frozen_v\\d+\\.json"


# ---- record -----------------------------------------------------------------------------------


def load_run(directory):
    """Manifest, summary, step rows, topology, frames and contact samples of a run directory."""
    directory = Path(directory)

    def arrays(path):
        if not path.is_file():
            return None
        with np.load(path) as data:
            return {key: data[key] for key in data.files}

    steps = directory / "steps.jsonl"
    return SimpleNamespace(
        directory=directory,
        manifest=json.loads((directory / "manifest.json").read_text()),
        summary=json.loads((directory / "summary.json").read_text()),
        steps=[json.loads(line) for line in steps.read_text().splitlines()] if steps.is_file() else [],
        topology=arrays(directory / "topology.npz"),
        frames=arrays(directory / "frames.npz"),
        samples=[arrays(p) for p in sorted(directory.glob("contact-*.npz"), key=lambda p: int(p.stem.split("-")[1]))],
    )


def record_digests(directory):
    """sha256 of every file the verdict is computed from."""
    names = ["manifest.json", "summary.json", "steps.jsonl", "topology.npz", "frames.npz"]
    paths = [Path(directory) / name for name in names] + sorted(Path(directory).glob("contact-*.npz"))
    return {path.name: _sha256(path) for path in paths if path.is_file()}


def variant_of(run):
    recipe, name = run.manifest.get("recipe") or {}, (run.manifest.get("arguments") or {}).get("variant")
    return name, (recipe.get("variants") or {}).get(name)


def judge_of(recipe):
    """The module that judges a scene with driven links, None for a press."""
    return JUDGES.get(recipe.get("scene"))


def planned_steps(recipe, spec):
    if judge_of(recipe):
        return judge_of(recipe).planned_steps(recipe, spec)
    return len(spec["loads_n"]) * (int(recipe["ramp_steps"]) + int(recipe["hold_steps"]))


# ---- binding ----------------------------------------------------------------------------------


def binding_problems(run, gates_path):
    """Why the run is not bound to its source, recipe, gates, options and scene, as (label, detail) pairs."""
    manifest = run.manifest
    source, sha, arguments = manifest.get("source"), manifest.get("source_sha"), manifest.get("arguments") or {}
    problems = list(identity_problems(manifest))
    if not newton_from_source(manifest):
        problems.append(("FOREIGN_NEWTON", f"newton {manifest.get('environment', {}).get('newton')} not from {source}"))
    if set(arguments) != ARGUMENTS:
        problems.append(("UNRECORDED_FLAG", f"arguments {sorted(set(arguments) ^ ARGUMENTS)} unknown or not recorded"))
    path = manifest.get("recipe_path")
    committed = committed_bytes(source, sha, path) if source and sha and path else None
    if (
        committed is None
        or _sha256_bytes(committed) != manifest.get("recipe_sha256")
        or json.loads(committed) != manifest.get("recipe")
    ):
        return [*problems, ("MODIFIED_RECIPE", f"recipe {path} differs from the file at {sha}")]
    problems += _committed_file(source, sha, gates_path, "MODIFIED_GATES")
    recipe, (name, spec) = manifest["recipe"], variant_of(run)
    if spec is None:
        return [*problems, ("MODIFIED_RECIPE", f"the recipe has no variant {name!r}")]
    try:
        features = enabled_features(recipe, name, arguments.get("without") or [])
    except ValueError as error:
        return [*problems, ("FEATURE_MISMATCH", str(error))]
    if manifest.get("features") != features:
        problems.append(("FEATURE_MISMATCH", f"recorded {manifest.get('features')}, the arguments give {features}"))
    if (
        manifest.get("solver_precision") != arguments.get("precision")
        or str(manifest.get("device")) != str(arguments.get("device"))
        or run.summary.get("variant") != name
    ):
        problems.append(("CONFIGURATION_MISMATCH", "precision, device or variant differs from the arguments"))
    problems += option_problems(manifest.get("solver_options") or {}, recipe, spec, features)
    return problems + scene_problems(run.topology, recipe, spec, features)


def _committed_file(source, sha, path, label):
    relative = repository_path(source, path) if source else None
    committed = committed_bytes(source, sha, relative) if relative else None
    if committed is None or committed != Path(path).read_bytes():
        return [(label, f"{path} differs from the file at {sha}")]
    return []


def option_problems(reported, recipe, spec, features):
    """The options the solver reports are those the features ask for."""
    if judge_of(recipe):
        return judge_of(recipe).option_problems(reported, recipe, spec, features)
    wanted = feature_options(features, spec, stiffness=float(spec["contact_stiffness_pa_m"]))
    expected = {
        "alignment_policy": wanted.get("alignment_policy", "guard"),
        "contact_stiffness": _plain(wanted["contact_stiffness"]),
        "tet_volume_average": bool(wanted.get("tet_volume_average", False)),
        "normal_smoothing": float(recipe["solver"]["normal_smoothing_m"]),
        "material_model": "smith_log_stabilized",
        "friction_coefficient": 0.0,
        "newton_max_iterations": int(recipe["solver"]["newton_max_iterations"]),
        "linear_max_iterations": int(recipe["solver"]["linear_max_iterations"]),
    }
    found = dict(reported, tet_volume_average=bool(reported.get("tet_volume_average")))
    return [
        ("FEATURE_MISMATCH", f"the solver ran with {key} {found.get(key)!r}, the run asks for {value!r}")
        for key, value in expected.items()
        if found.get(key) != value
    ]


def scene_problems(topology, recipe, spec, features=None):
    """The recorded meshes, material and timing are those the recipe describes; the bond of a finger is a feature."""
    if judge_of(recipe):
        return judge_of(recipe).scene_problems(topology, recipe, spec, features or {})
    if topology is None:
        return [("SCENE_MISMATCH", "the record has no topology")]
    checks = {
        "dt": np.isclose(float(topology["dt"][0]), 1.0 / float(recipe["steps_per_second"]), rtol=1e-12),
        "start gap": float(topology["start_gap"][0]) == float(recipe["start_gap_m"]),
    }
    indenter = dict(recipe["indenter"], **spec.get("indenter", {}))
    if spec.get("target", "gel") == "gel":
        points, tets = gel_slab(recipe["gel"], int(spec.get("layers", recipe["gel"]["layers"])))
        mu, lam = lame(float(recipe["gel"]["young_pa"]), float(spec["poisson"]))
        try:
            # The Model stores the vertices in FP32.
            rounding = np.finfo(np.float32).eps * np.abs(points).max()
            checks["gel mesh"] = np.abs(topology["rest_positions"] - points).max() <= rounding
            checks["gel tets"] = np.array_equal(topology["tet_indices"].reshape(-1, 4), tets)
            checks["gel material"] = np.allclose(topology["tet_mu"], mu, rtol=1e-6) and np.allclose(
                topology["tet_lambda"], lam, rtol=1e-6
            )
            bonded = points[:, 2] < -float(recipe["gel"]["thickness_m"]) + 1e-9
            checks["bonded face"] = np.array_equal(topology["fixed"], bonded)
            lumps = np.repeat(float(recipe["gel"]["density_kg_m3"]) * tet_volumes(points, tets) / 4, 4)
            mass = np.where(bonded, 0.0, np.bincount(tets.ravel(), lumps))
            checks["gel mass"] = np.allclose(topology["particle_mass"], mass, rtol=1e-6, atol=0)
        except (KeyError, ValueError) as error:
            checks[f"gel ({error})"] = False
    if indenter["kind"] == "punch":
        points, faces = punch_mesh(float(indenter["radius_m"]), float(indenter["fillet_m"]))
        checks["punch mesh"] = np.array_equal(topology.get("indenter_faces"), faces) and np.allclose(
            topology.get("indenter_points"), points, atol=1e-12
        )
    return [("SCENE_MISMATCH", f"{name} differs from the recipe") for name, good in checks.items() if not good]


def record_problems(run):
    """Missing or contradictory steps, frames or samples."""
    summary, rows, (_, spec), recipe = run.summary, run.steps, variant_of(run), run.manifest.get("recipe") or {}
    if spec is None:
        return ["no variant to check the record against"]
    published = summary.get("published_steps")
    problems = []
    statuses = [r.get("publication_status") for r in rows]
    if set(statuses) - {*PUBLISHED, "HARD_FAILURE"}:
        return [f"unknown publication status in {sorted(set(map(str, statuses)))}"]
    good = [r.get("step") for r in rows if r["publication_status"] in PUBLISHED]
    if type(published) is not int or good != list(range(1, published + 1)):
        return [f"{len(good)} published step rows are not steps 1..{published}"]
    counts = {k: statuses.count(k) for k in (*PUBLISHED, "HARD_FAILURE")}
    if counts != summary.get("publication_counts") or len(rows) != summary.get("attempted_steps"):
        problems.append(f"the rows count {counts}, the summary {summary.get('publication_counts')}")
    listed = [item.get("step") for item in summary.get("stopped_steps") or []]
    if listed != stopped_steps(run):
        problems.append(f"the summary lists the stopped steps {listed}, the rows {stopped_steps(run)}")
    if counts["HARD_FAILURE"] != (summary.get("status") == "HARD_FAILURE") and rows:
        problems.append(f"{counts['HARD_FAILURE']} hard failure rows in a {summary.get('status')} run")
    if judge_of(recipe):
        return problems + judge_of(recipe).record_problems(run, spec)
    ramp, hold, loads = int(recipe["ramp_steps"]), int(recipe["hold_steps"]), spec["loads_n"]
    if any(type(r.get("step")) is not int or not 1 <= r["step"] <= planned_steps(recipe, spec) for r in rows):
        return [*problems, "a step row lies outside the load schedule"]
    if any(not np.isclose(r.get("load_n", np.nan), scheduled_load(loads, ramp, hold, r["step"])) for r in rows):
        problems.append("a step row carries another load than the schedule")
    if run.frames is None:
        return [*problems, "the record has no frames"]
    expected = frame_steps(ramp, hold, len(loads), int(recipe["frame_stride"]), published)
    if summary.get("status") != "HARD_FAILURE" and run.frames["step"].tolist() != expected:
        problems.append(f"{len(run.frames['step'])} frames, the stride gives {len(expected)}")
    if not all(np.isfinite(v).all() for v in run.frames.values()):
        problems.append("a frame has a non-finite value")
    if run.frames["joint_q"][0, 0] != 0:
        problems.append("the indenter does not start at its Model position")
    if np.any(run.frames["joint_qd"][0] != 0):
        problems.append("the indenter does not start at rest")
    if spec.get("target", "gel") == "plane":
        if len(run.samples) != published // (ramp + hold):
            problems.append(f"{len(run.samples)} contact records for {published // (ramp + hold)} finished holds")
        for k, sample in enumerate(run.samples):
            force, normal = sample["normal_force"], sample["normal"]
            if (
                not len(force)
                or len(force) != len(normal)
                or not (np.isfinite(force).all() and np.isfinite(normal).all())
            ):
                problems.append(f"contact record {k} is empty or not finite")
            elif force.min() < 0:
                problems.append(f"contact record {k} has a pulling normal force of {force.min():.3g} N")
    elif run.topology is not None:
        x, rest, fixed = run.frames["x"], run.topology["rest_positions"], np.asarray(run.topology["fixed"], bool)
        if not np.array_equal(x[0], rest):
            problems.append("the gel does not start at rest")
        if not all(np.array_equal(frame[fixed], rest[fixed]) for frame in x):
            problems.append("the bonded face moved")
        wanted = {"fp32": np.float32, "fp64": np.float64}.get((run.manifest.get("arguments") or {}).get("precision"))
        if x.dtype != wanted:
            problems.append(f"the frames hold {x.dtype} positions")
    return problems


def stopped_steps(run):
    """Steps published without convergence, from the step rows."""
    return [row["step"] for row in run.steps if row.get("publication_status") == "STOPPED_ACCEPTED"]


def acceptance_problems(run):
    """Why a bound run is outside the acceptance configuration."""
    arguments = run.manifest.get("arguments") or {}
    reasons = []
    if arguments.get("precision") != "fp32":
        reasons.append(f"precision {arguments.get('precision')}")
    if not str(arguments.get("device", "")).startswith("cuda"):
        reasons.append(f"device {arguments.get('device')}")
    if not arguments.get("graph"):
        reasons.append("eager (no CUDA graphs)")
    elif not graph_replay_growth(run.steps)[0]:
        reasons.append("the step rows show no growing replays of captured graphs")
    if arguments.get("max_steps") is not None:
        reasons.append("--max-steps window")
    if arguments.get("without"):
        reasons.append(f"features left out: {arguments['without']}")
    return reasons


# ---- mechanics --------------------------------------------------------------------------------


class Gel:
    """Elastic forces of the slab with the Smith energy, the bulk modulus acting on each tet or on nodal averages."""

    def __init__(self, topology, averaged):
        rest = np.asarray(topology["rest_positions"], float)
        self.tets, self.averaged = np.asarray(topology["tet_indices"]).reshape(-1, 4), averaged
        edges = np.swapaxes(rest[self.tets[:, 1:]] - rest[self.tets[:, :1]], 1, 2)
        self.volume, inverse = np.linalg.det(edges) / 6, np.linalg.inv(edges)
        self.gradient = np.concatenate([-inverse.sum(1, keepdims=True), inverse], 1)
        mu, lam = (np.asarray(topology[k], float) for k in ("tet_mu", "tet_lambda"))
        self.mu, self.mu_hat, self.bulk, self.count = mu, 4 * mu / 3, lam + 2 * mu / 3, len(rest)
        self.fixed = np.asarray(topology["fixed"], bool)

    def determinants(self, x):
        f = np.einsum("eai,eaj->eij", np.asarray(x, float)[self.tets], self.gradient)
        return f, np.linalg.det(f)

    def forces(self, x):
        """Internal force [N] on every vertex (the gradient of the energy)."""
        f, det = self.determinants(x)
        cofactor = np.stack([np.cross(f[:, :, i], f[:, :, j]) for i, j in ((1, 2), (2, 0), (0, 1))], 2)
        own = change = det - 1
        if self.averaged:
            quarter = np.repeat(self.volume / 4, 4)
            nodal = np.bincount(self.tets.ravel(), quarter * np.repeat(change, 4), self.count)
            nodal /= np.bincount(self.tets.ravel(), quarter, self.count)
            change = nodal[self.tets].mean(1)
        scale = self.mu_hat * (1 - 1 / ((f**2).sum((1, 2)) + 1))
        pressure = self.bulk * change + self.mu * (own / 6 - 1)
        stress = scale[:, None, None] * f + pressure[:, None, None] * cofactor
        force = np.zeros((self.count, 3))
        np.add.at(force, self.tets, self.volume[:, None, None] * np.einsum("eij,eaj->eai", stress, self.gradient))
        return force

    def base_reaction(self, x):
        """Vertical force [N] with which the bonded face carries the gel."""
        return float(self.forces(x)[self.fixed, 2].sum())


def flat_area(topology):
    """Area [m^2] of the lowest, horizontal faces of the punch mesh."""
    tri = np.asarray(topology["indenter_points"], float)[topology["indenter_faces"]]
    lowest = np.all(np.abs(tri[:, :, 2]) < 1e-12, axis=1)
    return float(
        np.linalg.norm(np.cross(tri[lowest, 1] - tri[lowest, 0], tri[lowest, 2] - tri[lowest, 0]), axis=1).sum() / 2
    )


def side_share(samples):
    """Part of the normal force carried by samples whose surface normal is horizontal."""
    force = np.asarray(samples["normal_force"], float)
    return float(force[np.abs(samples["normal"][:, 2]) < 0.5].sum() / force.sum())


# ---- evaluation -------------------------------------------------------------------------------


def reference_depth(reference, recipe, name, load):
    """The reference row of a gel load: its depth [m] and own error."""
    wanted = row_input(recipe, name, load)
    for row in reference["rows"]:
        if row["input"] == wanted:
            return float(row["depth_m"]), float(row["own_error"])
    raise KeyError(f"no reference for {name} at {load} N")


def reference_problems(run, gates, reference):
    """Gel loads of the run without a reference row of the same input, or with one that is not accurate enough."""
    recipe, (name, spec) = run.manifest.get("recipe") or {}, variant_of(run)
    problems = []
    if judge_of(recipe):
        return problems
    for load in spec["loads_n"] if spec is not None and spec.get("target", "gel") == "gel" else ():
        try:
            own = reference_depth(reference, recipe, name, load)[1]
        except KeyError as error:
            problems.append(("MISSING_REFERENCE", str(error.args[0])))
            continue
        if not abs(own) <= float(gates["reference_own_error"]):
            problems.append(("INACCURATE_REFERENCE", f"{name} at {load} N is only accurate to {own:+.2%}"))
    return problems


def evaluate_run(run, gates, reference):
    """Gate results, per-load diagnostics and gates that cannot be evaluated, of one bound run."""
    recipe, (name, spec) = run.manifest["recipe"], variant_of(run)
    if judge_of(recipe):
        gel = partial(Gel, averaged=run.manifest["features"].get("volume_average", False))
        return judge_of(recipe).evaluate_run(run, gates, spec, gel, len(stopped_steps(run)))
    target = spec.get("target", "gel")
    results, missing, levels = {}, {}, []

    def judge(key, value, limit, **options):
        gate = _gate(
            value >= limit if options.get("bound") == "min" else value <= limit, float(value), limit, **options
        )
        if key not in results or _worse(gate, results[key]):
            results[key] = gate

    judge("stopped", len(stopped_steps(run)), int(gates["max_stopped_steps"]))
    gel = Gel(run.topology, run.manifest["features"].get("volume_average", False)) if target == "gel" else None
    if gel is not None:
        lowest = min(float(gel.determinants(x)[1].min()) for x in run.frames["x"])
        judge("min_det_f", lowest, float(gates["min_det_f"]), bound="min")
    at, rows = {int(step): k for k, step in enumerate(run.frames["step"])}, {row["step"]: row for row in run.steps}
    period, gap = int(recipe["ramp_steps"]) + int(recipe["hold_steps"]), float(run.topology["start_gap"][0])
    depths = travel(run.frames["joint_q"][:, 0], gap)
    for level, load in enumerate(spec["loads_n"]):
        end = (level + 1) * period
        if end not in at:
            missing[f"load {load} N"] = "the hold was not finished"
            continue
        depth, before = depths[at[end]], depths[at[end] - 1]
        held = {"load_n": load, "depth_m": float(depth)}
        judge("settled", abs(depth - before) / abs(depth), float(gates["settled"]))
        held["contact_force_n"] = float(rows[end]["contact_force_n"])
        if gel is not None:
            held["base_reaction_n"] = gel.base_reaction(run.frames["x"][at[end]])
        else:
            held["sample_force_n"] = float(np.sum(run.samples[level]["normal_force"], dtype=float))
        carried = [held["contact_force_n"], held["base_reaction_n" if gel is not None else "sample_force_n"]]
        judge("balance", np.max(np.abs(np.array(carried) / load - 1)), float(gates["balance"]))
        if gel is not None:
            expected, held["reference_own_error"] = reference_depth(reference, recipe, name, load)
        else:
            expected = load / (float(spec["contact_stiffness_pa_m"]) * flat_area(run.topology))
            held["side_share"] = side_share(run.samples[level])
            judge("side_share", held["side_share"], float(gates["side_share"]))
        held.update(expected_m=float(expected), depth_error=float(depth / expected - 1))
        limit = (gates["depth"] or {}).get(name)
        if limit is None:
            missing["depth"] = f"the gates give no depth limit for {name}"
        else:
            judge("depth", abs(held["depth_error"]), float(limit))
        levels.append(held)
    for key in GATES[target]:
        if key not in results:
            missing.setdefault(key, "not evaluated")
    return results, levels, missing


def evaluator_identity():
    """Hashes of the judge and the modules it uses, its commit, tree status and newton import."""
    here = Path(__file__).resolve()
    names = ("run_tactile_layer", "tactile_layer_scenes", "tactile_reference", "tet_stress_criteria")
    names += ("tactile_finger_scenes", "tactile_finger_criteria", "tactile_grip_scenes", "tactile_grip_criteria")
    names += ("tet_contact_criteria", "tet_stress_scenes", "cloth_contact_run", "run_tet_contact")
    files = [here, *(here.with_name(f"{name}.py") for name in names)]
    status, head = _git(here.parents[2], "status", "--porcelain", "--", *map(str, files)), None
    head = _git(here.parents[2], "rev-parse", "HEAD")
    return {
        "file": str(here),
        "sha256": {path.name: _sha256(path) for path in files},
        "source_sha": None if head is None else head.strip(),
        "file_status": None if status is None else status.strip(),
        "newton": str(Path(importlib.import_module("newton").__file__).resolve()),
    }


def _bound(run, gates_path, gates, reference):
    """Problems that stop a run from being judged at all."""
    problems = binding_problems(run, gates_path) + reference_problems(run, gates, reference)
    problems += [("BROKEN_RECORD", text) for text in record_problems(run)]
    (_, spec), summary = variant_of(run), run.summary
    if spec is not None and summary.get("status") != "HARD_FAILURE":
        planned = planned_steps(run.manifest["recipe"], spec)
        if summary.get("published_steps") != planned:
            text = f"{run.directory} published {summary.get('published_steps')} of {planned} planned steps"
            problems.append(("TRUNCATED_RUN", text))
    return problems


def _same_setup(run, other):
    """What differs between two runs that must share source, recipe and configuration, or None."""
    for key in ("source_sha", "recipe_sha256", "recipe_path"):
        if run.manifest.get(key) != other.manifest.get(key):
            return key
    for key in ("precision", "device", "graph", "max_steps"):
        if run.manifest["arguments"].get(key) != other.manifest["arguments"].get(key):
            return key
    versions = [
        {key: value for key, value in (r.manifest.get("environment") or {}).items() if key != "newton"}
        for r in (run, other)
    ]
    return None if versions[0] == versions[1] else f"environment: {versions[0]} and {versions[1]}"


def until_stop(run):
    """The part of a run before its first step that was published without convergence."""
    first = min(stopped_steps(run))
    kept = int(np.searchsorted(run.frames["step"], first))
    before = {
        "steps": [row for row in run.steps if row["step"] < first],
        "frames": {key: value[:kept] for key, value in run.frames.items()},
        "samples": run.samples[: kept - 1],
    }
    return SimpleNamespace(**vars(run) | before)


def control_stops(run, wanted, gates, reference):
    """The steps of a control that stopped, and its gate over the part of the run before the first of them."""
    steps, early = stopped_steps(run), None
    if steps and judge_of(run.manifest["recipe"]):
        early = evaluate_run(until_stop(run), gates, reference)[0].get(wanted["gate"])
    return {"steps": steps, "before": early}


def control_faults(run, wanted, results, missing, record):
    """Why a control shows nothing: not finished, not evaluated, failing more than the gate it is meant to fail, failing
    that gate only once a step has stopped (``control_stops`` in ``record``), or stopping too often."""
    faults = [] if run.summary.get("status") == "COMPLETE" else [f"run status {run.summary.get('status')}"]
    faults += [f"{key}: {text}" for key, text in missing.items()]
    faults += [f"{key} is {gate['value']}" for key, gate in results.items() if not np.isfinite(gate["value"])]
    allowed = {wanted["gate"], *wanted.get("also", [])}
    faults += [f"{key} fails as well" for key, gate in results.items() if not gate["pass"] and key not in allowed]
    if not faults and not results["stopped"]["pass"]:
        stops, early = record["stopped"]["steps"], record["stopped"]["before"]
        if early is None or early["pass"]:
            faults.append(f"{wanted['gate']} does not fail before step {stops[0]}, which stopped")
        if len(stops) > max(1, MOST_STOPPED * len(run.steps)):
            faults.append(f"{len(stops)} of {len(run.steps)} steps stopped")
    return faults or ([] if wanted["gate"] in results else [f"no gate {wanted['gate']}"])


def check_pairs(recipe, gates):
    """Raise unless every judged variant with a stiffness table names the variant whose travel it must reproduce."""
    variants, rules = recipe.get("variants") or {}, gates.get("same_travel") or {}
    for name, spec in variants.items():
        if spec.get("report_only") or not (spec.get("features") or {}).get("stiffness_table"):
            continue
        if name not in rules:
            raise ValueError(f"The gates compare the travel of {name} with no other variant (same_travel)")
        if rules[name]["as"] not in variants or rules[name]["as"] == name:
            raise ValueError(f"same_travel compares {name} with {rules[name]['as']!r}, not another variant")


def paired_travel(per_run, gates):
    """Gates that compare the travel of one variant with another variant of the scene, and pairs that are missing."""
    results, missing, levels = {}, {}, {run["variant"]: run["levels"] for run in per_run}
    for name, rule in (gates.get("same_travel") or {}).items():
        if name not in levels:
            continue
        pairs = list(zip(levels[name], levels.get(rule["as"], []), strict=False))
        if not pairs or len(pairs) != len(levels[name]) or any(a["load_n"] != b["load_n"] for a, b in pairs):
            missing[f"{name}/same_travel"] = f"no {rule['as']} run at the same loads"
            continue
        value = float(np.max([abs(a["depth_m"] / b["depth_m"] - 1) for a, b in pairs]))
        results[f"{name}/same_travel"] = _gate(value <= float(rule["limit"]), value, float(rule["limit"]))
    return results, missing


def judge_controls(controls, runs, gates_path, gates, reference, scene):
    """Match every required control of the scene with a run; returns (records, refusals, reasons)."""
    records, refusals, reasons = [], [], []
    tested, unused = {variant_of(run)[0]: run for run in runs}, list(controls)
    for wanted in gates["controls"][scene]:
        name, feature, key = wanted["variant"], wanted["without"], wanted["gate"]
        found = [r for r in unused if variant_of(r)[0] == name and r.manifest["arguments"].get("without") == [feature]]
        if not found:
            reasons.append(f"no negative control without {feature} on {name}")
            continue
        run = found[0]
        unused.remove(run)
        problems = _bound(run, gates_path, gates, reference)
        difference = _same_setup(run, tested[name]) if name in tested else "the tested run, which is missing"
        if difference:
            problems.append(("CONTROL_MISMATCH", f"{run.directory} differs from the tested run in {difference}"))
        record = {"run": str(run.directory), **wanted, "record_sha256": record_digests(run.directory)}
        if not problems:
            results, levels, missing = evaluate_run(run, gates, reference)
            record.update(gates=results, levels=levels, missing=missing)
            record["stopped"] = control_stops(run, wanted, gates, reference)
            gate, broken = results.get(key), control_faults(run, wanted, results, missing, record)
            if broken:
                problems += [("BROKEN_CONTROL", f"{run.directory}: {text}") for text in broken]
            elif gate["pass"]:
                problems.append(("CONTROL_PASSES", f"{key} passes without {feature} ({gate['value']:.4g})"))
            elif key == "side_share" and gate["value"] < float(gates["active_side_share"]):
                problems.append(("INACTIVE_CONTROL", f"the wall carries only {gate['value']:.4g} of the force"))
            elif key == "side_share":
                # What the wall carries is missing under the flat face, which sinks in less by the same share.
                for level in levels:
                    if abs(level["depth_error"] + level["side_share"]) > float(gates["depth"][name]):
                        text = f"the wall carries {level['side_share']:.2%} and the depth is off by {level['depth_error']:+.2%}"
                        problems.append(("WRONG_CONTROL", f"at {level['load_n']} N {text}"))
            elif key == "depth":
                error = max((level["depth_error"] for level in levels), key=abs)
                if np.sign(error) != DIRECTIONS[wanted["direction"]]:
                    text = f"without {feature} the press is off by {error:+.2%}, not too {wanted['direction']}"
                    problems.append(("WRONG_CONTROL", text))
        if run.manifest["arguments"].get("graph") and not graph_replay_growth(run.steps)[0]:
            reasons.append(f"control {run.directory.name}: the step rows show no growing replays of captured graphs")
        refusals += problems
        records.append(record)
    for run in unused:
        refusals.append(("CONTROL_MISMATCH", f"{run.directory} is not a control the gates ask for"))
    return records, refusals, reasons


def evaluate(scene, runs, gates_path, reference_path, controls=()):
    """The criteria record of a scene; ``reference_path`` is None for a scene that is judged without a reference."""
    on_pad = scene in JUDGES
    if on_pad != (reference_path is None):
        raise ValueError(f"{scene} is judged {'without' if on_pad else 'against'} a reference table")
    gates = json.loads(Path(gates_path).read_text())
    reference = None if on_pad else json.loads(Path(reference_path).read_text())
    unknown = sorted(set(gates) - (JUDGES[scene].GATE_FIELDS if on_pad else GATE_FIELDS))
    if unknown:
        raise ValueError(f"Gates file has fields the judge does not understand: {unknown}")
    for wanted in (gates.get("controls") or {}).get(scene) or [None]:
        if wanted is None:
            raise ValueError(f"The gates ask for no negative control of {scene}")
        if wanted["gate"] == "depth" and wanted.get("direction") not in DIRECTIONS:
            raise ValueError(f"The depth control {wanted} needs a direction: {sorted(DIRECTIONS)}")
        if not on_pad and "stopped" in wanted.get("also", []):
            raise ValueError(f"A control of the press {scene} must not stop: its holds are judged as a whole")
    if not on_pad and reference.get("schema") != REFERENCE_SCHEMA:
        raise ValueError(f"{reference_path} is not a {REFERENCE_SCHEMA} table")
    first, evaluator = runs[0].manifest, evaluator_identity()
    recipe, refusals, reasons = first.get("recipe") or {}, [], []
    if not on_pad:
        check_pairs(recipe, gates)
    for run in runs:
        if (run.manifest.get("recipe") or {}).get("scene") != scene:
            refusals.append(("WRONG_SCENE", f"{run.directory} is not an {scene} run"))
        refusals += _bound(run, gates_path, gates, reference)
        difference = _same_setup(run, runs[0])
        if difference:
            refusals.append(("MIXED_RUNS", f"{run.directory} differs from {runs[0].directory} in {difference}"))
        reasons += [f"{run.directory.name}: {reason}" for reason in acceptance_problems(run)]
    if all(spec.get("report_only") for spec in (recipe.get("variants") or {}).values()):
        refusals.append(("NOTHING_JUDGED", "every variant of the recipe is report-only"))
    if first.get("source") and first.get("source_sha") and not on_pad:
        refusals += _committed_file(first["source"], first["source_sha"], reference_path, "MODIFIED_REFERENCE")
    if evaluator["newton"] != str(Path(__file__).resolve().parents[2] / "newton/__init__.py"):
        refusals.append(("FOREIGN_NEWTON", f"the judge imports newton from {evaluator['newton']}"))
    names = [variant_of(run)[0] for run in runs]
    if len(set(names)) != len(names):
        refusals.append(("MIXED_RUNS", f"a variant is given twice: {sorted(names)}"))
    if recipe.get("status") != "frozen" or gates.get("status") != "frozen":
        reasons.append(f"recipe status {recipe.get('status')!r}, gates status {gates.get('status')!r}")
    paths = {"recipe": (first.get("recipe_path"), scene.lower())}
    stem = f"{scene.lower()}_gates" if on_pad else "gates"
    paths["gates"] = (repository_path(first.get("source") or ".", gates_path), stem)
    if not on_pad:
        paths["reference"] = (repository_path(first.get("source") or ".", reference_path), "reference")
    for kind, (path, stem) in paths.items():
        if not re.fullmatch(CANONICAL.format(stem), str(path)):
            reasons.append(f"{kind} path {path} is not the canonical frozen file")
    if evaluator["file_status"] != "":
        reasons.append("the judge's files are modified")
    if evaluator["source_sha"] != first.get("source_sha"):
        reasons.append(f"the judge's commit {evaluator['source_sha']} is not the runs' commit")
    results, missing, per_run, records = {}, {}, [], []
    if not refusals:
        for run, name in zip(runs, names, strict=True):
            gate, levels, absent = evaluate_run(run, gates, reference)
            report_only = bool(variant_of(run)[1].get("report_only"))
            per_run.append(
                {"run": str(run.directory), "variant": name, "report_only": report_only}
                | {"gates": gate, "levels": levels, "missing": absent, "step_seconds": run.summary.get("step_seconds")}
            )
            if not report_only:
                results.update({f"{name}/{key}": value for key, value in gate.items()})
                missing.update({f"{name}/{key}": value for key, value in absent.items()})
            if run.summary["status"] != "COMPLETE":
                text = f"run status {run.summary['status']}: {run.summary['error']}"
                if report_only:
                    reasons.append(f"{name}: {text}")
                else:
                    missing[f"{name}/complete"] = text
        for name, spec in recipe["variants"].items():
            if name not in names:
                target = reasons.append if spec.get("report_only") else None
                if target:
                    target(f"the report-only variant {name} was not run")
                else:
                    missing[f"{name}/complete"] = "the variant was not run"
        paired, absent = paired_travel(per_run, gates)
        results.update(paired)
        missing.update(absent)
        records, problems, absent = judge_controls(controls, runs, gates_path, gates, reference, scene)
        refusals += problems
        reasons += absent
    if refusals:
        verdict = "REFUSED"
    elif missing or not all(gate["pass"] for gate in results.values()):
        verdict = "FAIL"
    else:
        verdict = "PASS_DIAGNOSTIC" if reasons else "PASS"
    statuses = {run.summary.get("status") for run in runs}
    return {
        "schema": SCHEMA,
        "scene": scene,
        "verdict": verdict,
        "refusal": refusals[0][0] if refusals else None,
        "refusals": [{"label": label, "detail": detail} for label, detail in refusals],
        "diagnostic_reasons": reasons,
        "gates": results,
        "missing_gates": missing,
        "per_run": per_run,
        "controls": records,
        "run_status": statuses.pop() if len(statuses) == 1 else "MIXED",
        "source_sha": first.get("source_sha"),
        "precision": (first.get("arguments") or {}).get("precision"),
        "device": first.get("device"),
        "gates_file": {"path": str(gates_path), "sha256": _sha256(gates_path)},
        "reference_file": None if on_pad else {"path": str(reference_path), "sha256": _sha256(reference_path)},
        "evaluator": evaluator,
        "record_sha256": {str(run.directory): record_digests(run.directory) for run in runs},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="reference table; required for a press, refused for a finger")
    parser.add_argument("--control", type=Path, nargs="+", default=[], help="runs with one feature left out")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    controls = [load_run(path) for path in args.control]
    criteria = evaluate(args.scene, [load_run(p) for p in args.runs], args.gates, args.reference, controls)
    write_json(args.output, criteria)
    print(json.dumps(_plain({key: criteria[key] for key in ("verdict", "refusals", "missing_gates")})))
    for run in criteria["per_run"]:
        for level in run["levels"]:
            print(run["variant"], json.dumps(level))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
