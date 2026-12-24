# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Judge the P13 cloth stage runs E1 to E3 on physical gates.

    python -m scripts.monolithic_reference.cloth_stage_criteria judge ITEM RUN_DIR [--control RUN_DIR] --output FILE
    python -m scripts.monolithic_reference.cloth_stage_criteria measure ITEM RUN_DIR [--output FILE]

``ITEM`` is one entry of ``ITEMS``: a runner, its recipe and method, and the acceptance configuration. The limits
come from ``fixtures/cloth_stage_gates_frozen_v1.json``, or from the draft while no frozen file exists; draft limits
never give PASS. ``measure`` prints the measured values without judging them, for choosing limits.

A verdict is REFUSED (the record cannot be judged: another commit, a dirty tree, changed inputs, missing steps or
frames), FAIL (a gate failed or a hard gate has no value), DIAGNOSTIC (another precision, device or option than the
acceptance configuration, draft limits, or no negative control) or PASS. ``--control`` names the item's negative
control: a run of the same commit that differs from the acceptance configuration only as ``ITEMS[item].control``
says. At least one of the gates named there must fail on it; a control that passes them makes the verdict REFUSED,
because the gates then do not see the effect they are meant to guard.

Measured values:

- ``hard_failures``, ``stopped_steps``: publications by label;
- ``contact_drops``: dropped or overflowed contacts over all steps (point-cloud runs);
- ``inter_events_max``, ``self_events_max``: largest number of intersecting triangle pairs between layers and
  within a layer in one inspected frame, and ``settled_*`` over the inspected frames of the settled window;
- ``area_ratio_min``, ``area_ratio_max``: triangle area over its rest area, every published step;
- ``settled_kinetic_energy_J``: mean over the settled window;
- ``momentum_imbalance``: largest \\|d(sum m v)/dt - contact force - weight\\| over the weight (free sheets);
- ``support_error``, ``support_lateral``: mean contact force over the settled window against the weight;
- ``held_drift_m``: largest displacement of the two corners of a hanging sheet;
- ``corner_imbalance``: largest \\|d(sum m v)/dt - corner forces - weight\\| over the weight. The corner forces come
  from an independent NumPy shell energy (``cloth_oracle``) at the published positions, so the sheet need not be at
  rest; ``corner_share``: largest difference between the two corners' vertical forces over the weight;
- ``energy_increase``: largest rise of kinetic, gravitational and shell energy between inspected frames, over the
  weight times the sheet width; implicit Euler with conservative forces must only lose energy.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

import newton

from .cloth_contact_run import contact_totals
from .cloth_oracle import shell_energy, shell_residual
from .feature_verdict import run_identity, valid_publication
from .material_recipes import shell_stencils

SCHEMA = "cloth-stage-verdict/1"
GATES_SCHEMA = "cloth-stage-gates/1"
TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
FIXTURES = TOOL.with_name("fixtures")
FROZEN = "cloth_stage_gates_frozen_v1.json"
DRAFT = "cloth_stage_gates_draft_v1.json"
STRIDE = 25
#: Steps at the end of a run over which its settled values are taken.
SETTLED_STEPS = 100
#: Steps between the frames of a hanging sheet whose corner forces, and whose energy, are recomputed.
CORNER_STRIDE, ENERGY_STRIDE = 5, 50
COMMON_ARGUMENTS = {
    "recipe",
    "method",
    "method_config",
    "device",
    "precision",
    "use_cuda_graph",
    "max_steps",
    "geometry_stride",
    "output",
}
#: The configuration every acceptance run has; a run that differs is DIAGNOSTIC.
ACCEPTANCE = {
    "device": "cuda:0",
    "precision": "fp32",
    "use_cuda_graph": True,
    "max_steps": None,
    "geometry_stride": STRIDE,
}


class Refused(ValueError):
    """The record cannot be judged."""


@dataclasses.dataclass(frozen=True)
class Item:
    """One stage run: recipe and method fixtures, step count, own arguments and its negative control."""

    kind: str
    recipe: str
    steps: int
    dt: float
    method: str | None = None
    arguments: dict = dataclasses.field(default_factory=dict)
    #: (argument changes, gates of which at least one must fail) of the negative control.
    control: tuple = ()


POINT_CLOUD = "cloth_stack_point_cloud_v1.json"
_LAYERS = ("inter_events_max", "settled_inter_events")
_OFF = {"method": "off", "method_config": None}
ITEMS = {
    "E1": Item("stack", "cloth_stack_sphere_v1.json", 750, 0.002, POINT_CLOUD, control=(_OFF, _LAYERS)),
    "E2-40": Item(
        "hang",
        "cloth_hang_v1.json",
        400,
        0.005,
        arguments={"cells": 40, "held_corners": 2},
        control=({"held_corners": 1}, ("held_drift_m", "corner_share")),
    ),
    "E2-64": Item(
        "hang",
        "cloth_hang_v1.json",
        400,
        0.005,
        arguments={"cells": 64, "held_corners": 2},
        control=({"held_corners": 1}, ("held_drift_m", "corner_share")),
    ),
    "E3-table": Item("stack", "cloth_stack_table_v1.json", 750, 0.002, POINT_CLOUD, control=(_OFF, _LAYERS)),
    "E3-sphere-mesh": Item(
        "stack", "cloth_stack_sphere_mesh_v1.json", 750, 0.002, POINT_CLOUD, control=(_OFF, _LAYERS)
    ),
    "E3-pair": Item(
        "driven",
        "cloth_contact_v1.json",
        1500,
        0.002,
        "../cloth_contact_point_cloud_v1.json",
        arguments={"kind": "pair"},
        control=(_OFF, ("inter_events_max",)),
    ),
    "E3-self-fold": Item(
        "driven",
        "cloth_contact_v1.json",
        1300,
        0.002,
        "cloth_contact_self_fold_point_cloud_v1.json",
        arguments={"kind": "self-fold"},
        control=(_OFF, ("self_events_max",)),
    ),
}
#: Hard gates by item kind; a gate without a value or a limit fails.
HARD = {
    "stack": (
        "hard_failures",
        "stopped_steps",
        "contact_drops",
        "inter_events_max",
        "self_events_max",
        "settled_inter_events",
        "settled_self_events",
        "area_ratio_min",
        "area_ratio_max",
        "settled_kinetic_energy_J",
        "momentum_imbalance",
        "support_error",
        "support_lateral",
    ),
    "hang": (
        "hard_failures",
        "stopped_steps",
        "self_events_max",
        "area_ratio_min",
        "area_ratio_max",
        "held_drift_m",
        "corner_imbalance",
        "corner_share",
        "energy_increase",
    ),
    "driven": (
        "hard_failures",
        "stopped_steps",
        "contact_drops",
        "inter_events_max",
        "self_events_max",
        "area_ratio_min",
        "area_ratio_max",
        "settled_kinetic_energy_J",
    ),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def committed(path):
    """The bytes of a checkout file at HEAD, or None when it is not committed."""
    relative = Path(path).resolve().relative_to(ROOT)
    done = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{relative}"], capture_output=True, check=False)
    return done.stdout if done.returncode == 0 else None


def rows_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def load_gates():
    """The frozen gates, else the draft; the file must be the one committed at HEAD. Returns (gates, path)."""
    path = FIXTURES / FROZEN
    if not path.is_file():
        path = FIXTURES / DRAFT
    if not path.is_file():
        raise Refused("no gate file")
    if committed(path) != path.read_bytes():
        raise Refused(f"{path.name} is not the file committed at HEAD")
    gates = json.loads(path.read_text())
    if gates.get("schema") != GATES_SCHEMA or (path.name == FROZEN) != (gates.get("status") == "FROZEN"):
        raise Refused(f"{path.name}: schema {gates.get('schema')!r} or status {gates.get('status')!r}")
    return gates, path


# ---------------------------------------------------------------- record


def check_identity(manifest, item):
    """The run is of this clean checkout, with the committed recipe and method."""
    method = item.method if manifest["arguments"].get("method") != "off" else None
    recipe = (FIXTURES / item.recipe).resolve()
    config = None if method is None else (FIXTURES / method).resolve()
    try:
        expected = run_identity(newton.__file__, recipe, config)
    except (RuntimeError, OSError) as error:
        raise Refused(str(error)) from error
    if not expected["clean"]:
        raise Refused("the judge runs from a dirty tree")
    if manifest.get("git_status") or manifest.get("identity", {}).get("clean") is not True:
        raise Refused("the run came from a dirty tree")
    if manifest.get("source_files_changed_during_run") != [] or "identity_end" not in manifest:
        raise Refused("source changed during the run, or its end identity is missing")
    for name in ("identity", "identity_end"):
        if manifest[name] != expected:
            changed = sorted(k for k in expected if manifest[name].get(k) != expected[k])
            raise Refused(f"{name} differs from the judge's checkout in {changed or 'extra fields'}")
    if Path(manifest["environment"]["newton"]) != Path(manifest["source"]) / expected["newton"]:
        raise Refused("newton was imported from outside the recorded checkout")
    scene = manifest.get("scene") or {}
    if scene.get("recipe") != json.loads(recipe.read_text()):
        raise Refused("the recorded recipe is not the committed one")
    wanted = None
    if config is not None:
        wanted = json.loads(config.read_text())
    if scene.get("method_config") != wanted:
        raise Refused("the recorded contact method is not the committed one")
    return expected


def configuration(manifest, item):
    """Arguments that differ from the acceptance configuration, as {name: (recorded, wanted)}."""
    arguments = manifest["arguments"]
    known = COMMON_ARGUMENTS | set(item.arguments)
    if set(arguments) != known:
        raise Refused(f"unrecorded or unknown run arguments {sorted(set(arguments) ^ known)}")
    wanted = {**ACCEPTANCE, **item.arguments, "method": "off" if item.method is None else "point-cloud"}
    found = {k: (arguments[k], v) for k, v in wanted.items() if arguments[k] != v}
    if (arguments["method"] == "off") != (arguments["method_config"] is None):
        raise Refused("the method and its configuration file disagree")
    if manifest.get("device") != arguments["device"]:
        raise Refused(f"the run used {manifest.get('device')}, not the requested {arguments['device']}")
    return found


def check_files(folder):
    """The file inventory matches the bytes on disk."""
    listed = {}
    for line in (folder / "files.sha256").read_text().splitlines():
        value, name = line.split("  ", 1)
        listed[name] = value
    chunks = sorted(p.name for p in folder.glob("states-*.npz"))
    for name in ("manifest.json", "summary.json", "steps.jsonl", "quality.jsonl", "mesh.npz", *chunks):
        if not (folder / name).is_file() or listed.get(name) != digest(folder / name):
            raise Refused(f"{name} is missing or differs from the run's inventory")
    if chunks != [f"states-{i:04d}.npz" for i in range(len(chunks))]:
        raise Refused("missing state chunks")


def load_states(folder, published):
    """Published positions, velocities and contact forces, in contiguous steps."""
    fields = {"step": [], "x": [], "v": [], "particle_force": []}
    for path in sorted(folder.glob("states-*.npz")):
        with np.load(path, allow_pickle=False) as chunk:
            for name, values in fields.items():
                values.append(chunk[name])
    states = {name: np.concatenate(values) if values else np.empty(0) for name, values in fields.items()}
    if not np.array_equal(states["step"], np.arange(1, published + 1)):
        raise Refused("the saved frames are not the published steps in order")
    if not all(np.isfinite(states[name]).all() for name in ("x", "v", "particle_force")):
        raise Refused("nonfinite saved states")
    return states


def check_rows(rows, quality, summary, dt, stride):
    """Every requested step has a fresh publication and every due frame was inspected."""
    counts = dict.fromkeys(("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE"), 0)
    for index, row in enumerate(rows):
        label = row.get("publication_status")
        if row.get("request") != index or row.get("requested_dt_s") != dt or label not in counts:
            raise Refused(f"step {index + 1} is missing, reordered or has another time step")
        counts[label] += 1
        if label == "HARD_FAILURE":
            continue
        if (
            row.get("stats_fresh") is not True
            or row.get("generation") != index + 1
            or row.get("force_generation") != index + 1
            or not valid_publication(row.get("status"), label == "CONVERGED")
        ):
            raise Refused(f"step {index + 1} has no valid publication")
    if counts != summary["publication_counts"] or summary["attempted_requests"] != len(rows):
        raise Refused("the publication counts differ from the recorded steps")
    published = counts["CONVERGED"] + counts["STOPPED_ACCEPTED"]
    if summary["published_steps"] != published or len(quality) != published or summary["observer_errors"]:
        raise Refused("published frames are missing from the geometry inspection")
    for step, frame in enumerate(quality, 1):
        due = step == 1 or step % stride == 0 or step == published
        if frame.get("step") != step or frame.get("geometry_checked") is not due:
            raise Refused(f"the geometry of step {step} was not inspected as planned")
    return counts, published


# ---------------------------------------------------------------- measurements


def vertex_masses(reference, triangles, density):
    """Lumped masses [kg] of a sheet from its rest geometry."""
    x = reference.astype(float)[triangles]
    area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
    masses = np.zeros(len(reference))
    np.add.at(masses, triangles.ravel(), np.repeat(area * density / 3, 3))
    return masses


def stencils_of(triangles, count):
    """(six vertex ids, missing-neighbor flags) of every triangle, in the shell oracle's order."""
    return shell_stencils(np.arange(count), triangles)


def corner_forces(reference, stencils, held, material, frames):
    """Force [N] that each held vertex passes to the sheet in each frame (frames, held, 3): dE/dx of the shell."""
    result = np.zeros((len(frames), len(held), 3))
    for ids, missing in stencils:
        # A missing neighbor's slot repeats a corner of the triangle and carries no force of its own.
        own = [i for i in range(6) if ids[i] in held and (i < 3 or not missing[i - 3])]
        if not own:
            continue
        for frame, x in enumerate(frames):
            residual = shell_residual(reference[ids], x[ids], material, boundary=missing)
            for i in own:
                result[frame, held.index(ids[i])] += residual[i]
    return result


def shell_energies(reference, stencils, material, frames):
    """Membrane and bending energy [J] of the sheet in each frame."""
    return np.array(
        [
            sum(shell_energy(reference[ids], x[ids], material, boundary=missing).sum() for ids, missing in stencils)
            for x in frames
        ]
    )


def _balance(result, forces, weight, up):
    """Mean force over the settled window against the weight: error along gravity and the lateral rest."""
    mean = forces.mean(axis=0)
    result["error"] = float(abs(mean @ up / weight - 1.0))
    result["lateral"] = float(np.linalg.norm(mean - (mean @ up) * up) / weight)
    return result


def measure(folder, manifest, item, rows, quality, counts, published):
    """The measured values of a published record; a value the record cannot give is None."""
    values = dict.fromkeys(HARD[item.kind])
    values.update(hard_failures=counts["HARD_FAILURE"], stopped_steps=counts["STOPPED_ACCEPTED"])
    if manifest["arguments"]["method"] == "point-cloud":
        totals = contact_totals(row.get("contact_counts") for row in rows)
        if totals.pop("steps") == len(rows):
            values["contact_drops"] = sum(totals.values())
    if not published:
        return values
    valid = rows[:published]
    checked = [frame for frame in quality if frame["geometry_checked"]]
    window = min(SETTLED_STEPS, published)
    settled = [frame for frame in checked if frame["step"] > published - window]
    values["uncertain_frames"] = sum(not frame["coverage_complete"] for frame in checked)
    for name, frames in (("{}_events_max", checked), ("settled_{}_events", settled)):
        values[name.format("inter")] = max(frame["inter_owner_events"] for frame in frames)
        values[name.format("self")] = max(frame["self_events"] for frame in frames)
    values["area_ratio_min"] = min(row["area_ratio_min"] for row in valid)
    values["area_ratio_max"] = max(row["area_ratio_max"] for row in valid)
    values["settled_kinetic_energy_J"] = float(np.mean([row["kinetic_energy_J"] for row in valid[-window:]]))
    if item.kind == "driven":
        return values
    states = load_states(folder, published)
    with np.load(folder / "mesh.npz", allow_pickle=False) as mesh:
        reference, triangles = mesh["reference"], mesh["triangles"]
    scene, dt = manifest["scene"], manifest["dt_s"]
    gravity = np.asarray(scene["gravity_m_s2"], dtype=float)
    magnitude = np.linalg.norm(gravity)
    up = -gravity / magnitude
    masses = vertex_masses(reference, triangles, scene["recipe"]["material"]["surface_density_kg_m2"])
    if item.kind == "stack":
        weight = masses.sum() * magnitude
        momentum = np.einsum("i,tij->tj", masses, states["v"].astype(float))
        momentum = np.vstack([np.zeros(3), momentum])  # every layer is released at rest
        contact = states["particle_force"].astype(float).sum(axis=1)
        imbalance = np.diff(momentum, axis=0) / dt - contact + weight * up
        values["momentum_imbalance"] = float(np.linalg.norm(imbalance, axis=1).max() / weight)
        support = _balance({}, contact[-window:], weight, up)
        values.update(support_error=support["error"], support_lateral=support["lateral"])
        return values
    # The two corners of the acceptance configuration, whether or not the run held both of them.
    cells, reference = scene["cells"], reference.astype(float)
    held = [cells, len(reference) - 1]
    x, v = states["x"].astype(float), states["v"].astype(float)
    masses[held] = 0.0
    weight = masses.sum() * magnitude
    material = scene["recipe"]["material"]
    coefficients = [
        material[k] for k in ("membrane_lambda_N_m", "membrane_mu_N_m", "bending_alpha_N_m", "bending_beta_N_m")
    ]
    values["held_drift_m"] = float(np.linalg.norm(x[:, held] - reference[held], axis=2).max())
    stencils = stencils_of(triangles, len(reference))
    momentum = np.vstack([np.zeros(3), np.einsum("i,tij->tj", masses, v)])  # released at rest
    frames = np.arange(0, published, CORNER_STRIDE)
    forces = corner_forces(reference, stencils, held, coefficients, x[frames])
    imbalance = (momentum[frames + 1] - momentum[frames]) / dt - forces.sum(axis=1) + weight * up
    values["corner_imbalance"] = float(np.linalg.norm(imbalance, axis=1).max() / weight)
    values["corner_share"] = float(np.abs((forces[:, 0] - forces[:, 1]) @ up).max() / weight)
    frames = np.unique(np.append(np.arange(0, published, ENERGY_STRIDE), published - 1))
    energy = shell_energies(reference, stencils, coefficients, x[frames])
    energy += 0.5 * np.einsum("i,tij,tij->t", masses, v[frames], v[frames])
    energy += magnitude * np.einsum("i,tij,j->t", masses, x[frames] - reference, up)
    scale = weight * scene["recipe"]["cloth"]["width_m"]
    # The released sheet starts with zero energy.
    values["energy_increase"] = float(np.diff(np.append(0.0, energy)).max() / scale)
    return values


def judge_values(values, item, gates):
    """{gate: {pass, value, limit}} of the item's hard gates and of every further gate the file lists for it."""
    limits = gates.get("limits") or {}
    result = {}
    for name in (*HARD[item.kind], *(n for n in limits if n not in HARD[item.kind])):
        value, limit = values.get(name), limits.get(name)
        ok = None
        if not isinstance(limit, dict) or not limit or set(limit) - {"min", "max"}:
            limit = None
        elif isinstance(value, (int, float)) and math.isfinite(value):
            ok = limit.get("min", -math.inf) <= value <= limit.get("max", math.inf)
        result[name] = {"pass": ok, "value": value, "limit": limit}
    return result


# ---------------------------------------------------------------- verdict


def read_run(folder, item):
    """Check a record and measure it; returns (manifest, identity, differences, summary, values)."""
    folder = Path(folder)
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        rows, quality = rows_of(folder / "steps.jsonl"), rows_of(folder / "quality.jsonl")
        identity = check_identity(manifest, item)
        different = configuration(manifest, item)
        check_files(folder)
        if manifest["dt_s"] != item.dt or manifest["planned_steps"] != item.steps:
            raise Refused(f"{manifest['planned_steps']} steps of {manifest['dt_s']} s are not the item's")
        if summary["planned_steps"] != item.steps:
            raise Refused("the summary plans another length")
        counts, published = check_rows(rows, quality, summary, item.dt, manifest["arguments"]["geometry_stride"])
        if not counts["HARD_FAILURE"] and not summary.get("error") and "max_steps" not in different:
            if summary["status"] != "COMPLETE" or published != item.steps:
                raise Refused(f"truncated run: {published} of {item.steps} steps")
        if counts["HARD_FAILURE"] == 0 and summary.get("error"):
            raise Refused(f"the run ended on a recording error: {summary['error']}")
        values = measure(folder, manifest, item, rows, quality, counts, published)
    except (OSError, KeyError, TypeError, IndexError, json.JSONDecodeError) as error:
        raise Refused(f"unreadable record {folder}: {type(error).__name__}: {error}") from error
    return manifest, identity, different, summary, values


def judge_control(folder, item, limits):
    """The negative control ran at this commit, differs only as planned, and fails a gate it must fail."""
    if not item.control:
        raise Refused("the item defines no negative control")
    changes, expected = item.control
    manifest, identity, different, _, values = read_run(folder, item)
    seen = {name: recorded for name, (recorded, _) in different.items()}
    # The method file goes with the method: configuration() checked that the two agree.
    wanted = {name: value for name, value in changes.items() if name != "method_config"}
    if seen != wanted:
        raise Refused(f"the control differs from the acceptance configuration by {seen}, not by {wanted}")
    gates = judge_values(values, item, limits)
    failed = [name for name in expected if gates.get(name, {}).get("pass") is False]
    if not failed:
        raise Refused(f"the negative control passes {list(expected)}: these gates do not see the change")
    return {
        "path": str(Path(folder).resolve()),
        "manifest_sha256": digest(Path(folder) / "manifest.json"),
        "source_sha": identity["source_sha"],
        "changes": wanted,
        "shows": f"without {sorted(wanted)} the run fails {failed}",
        "failed": failed,
        "gates": {name: gates[name] for name in expected},
        "steps": manifest["planned_steps"],
    }


def judge(name, folder, control=None):
    """The ``cloth-stage-verdict/1`` record of one run."""
    item = ITEMS[name]
    record = {
        "schema": SCHEMA,
        "item": name,
        "verdict": "REFUSED",
        "reasons": [],
        "judge": {"path": str(TOOL.relative_to(ROOT)), "sha256": digest(TOOL), "newton": str(newton.__file__)},
        "run": {"path": str(Path(folder).resolve())},
        "gates": {},
        "values": {},
        "control": None,
    }
    try:
        gates, path = load_gates()
        record["gate_file"] = {"path": path.name, "sha256": digest(path), "status": gates["status"]}
        limits = (gates.get("items") or {}).get(name)
        if limits is None:
            raise Refused(f"{path.name} has no limits for {name}")
        manifest, identity, different, summary, values = read_run(folder, item)
        record["run"].update(
            source_sha=identity["source_sha"],
            tree=identity["tree"],
            code_sha256=identity["code_sha256"],
            inputs=identity["inputs"],
            manifest_sha256=digest(Path(folder) / "manifest.json"),
            precision=manifest["arguments"]["precision"],
            device=manifest["device"],
            run_status=summary["status"],
        )
        record["values"] = values
        record["gates"] = judge_values(values, item, limits)
        if control is not None:
            record["control"] = judge_control(control, item, limits)
    except Refused as error:
        record["reasons"].append(str(error))
        return record
    bad = [gate for gate, entry in record["gates"].items() if entry["pass"] is not True]
    if bad:
        record["verdict"] = "FAIL"
        record["reasons"].append(f"gates failed or without a value or limit: {bad}")
        return record
    diagnostic = [f"{k} is {seen!r}, not {wanted!r}" for k, (seen, wanted) in different.items()]
    if gates["status"] != "FROZEN":
        diagnostic.append("the limits are a draft")
    if control is None:
        diagnostic.append("no negative control was given")
    record["verdict"] = "DIAGNOSTIC" if diagnostic else "PASS"
    record["reasons"] += diagnostic
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("judge", "measure"):
        p = sub.add_parser(command)
        p.add_argument("item", choices=sorted(ITEMS))
        p.add_argument("run", type=Path)
        p.add_argument("--output", type=Path, required=command == "judge")
        if command == "judge":
            p.add_argument("--control", type=Path, help="the item's negative control run")
    args = parser.parse_args(argv)
    if args.command == "measure":
        try:
            _, identity, different, _, values = read_run(args.run, ITEMS[args.item])
        except Refused as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            return 1
        record = {"item": args.item, "source_sha": identity["source_sha"], "different": different, "values": values}
    else:
        record = judge(args.item, args.run, args.control)
    text = json.dumps(record, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    if args.command == "measure":
        print(text)
        return 0
    print(f"CLOTH_STAGE {args.item} {record['verdict']}" + (f": {record['reasons']}" if record["reasons"] else ""))
    return 0 if record["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
