# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Judge the P13 cloth stage runs E1 to E3 on physical gates.

    python -m scripts.monolithic_reference.cloth_stage_criteria judge ITEM RUN_DIR [--control RUN_DIR]
        [--group DIR] --output FILE
    python -m scripts.monolithic_reference.cloth_stage_criteria measure ITEM RUN_DIR [--output FILE]

``ITEM`` is one entry of ``ITEMS``: a runner, its recipe and method, and the acceptance configuration. The limits
come from ``fixtures/cloth_stage_gates_frozen_v2.json``, or from the draft while no frozen file exists; draft limits
never give PASS. ``measure`` prints the measured values without judging them, for choosing limits.

A verdict is REFUSED (the record cannot be judged: another commit, a dirty tree, changed inputs, missing steps or
frames), FAIL (a gate failed or a hard gate has no value), DIAGNOSTIC (another precision, device or option than the
acceptance configuration, draft limits, no negative control or no seed group) or PASS. ``--control`` names the item's
negative control: a run of the same commit that differs from the acceptance configuration only as
``ITEMS[item].control`` says. Every gate named there must fail on it; a control that passes one makes the verdict REFUSED, because that gate
then does not see the effect it is meant to guard. The force balances have a second control that needs no run: the
same record is balanced against a sheet whose weight (``stack``) or stiffness (``hang``) is wrong by ``MISMATCH``, and
the gates of ``PROBED`` must fail on it.

The falls onto a sphere (E1, E3-sphere-mesh) are chaotic: rounding decides which steps stop and how deep one vertex
sinks, so one run says little about the solver. These items have ``seeds``, and their gate file has a ``group``: the
values that a reference commit gave with the seeds 0, 1, ... of ``run_cloth_stack``. The judged run is seed 0 and
``--group`` names a folder with the others, ``seed1``, ``seed2``, ... An exact one-sided rank-sum test per gate
(``group_<gate>``) asks whether the judged runs are worse than the reference; the item fails where the probability of
such ranks by chance is at most ``level``. That holds for each test: with n grouped gates a sound change fails one of
them with a probability of up to n times the level. ``group_run_limits`` counts the runs that break a limit of the item.

The test sees a shift of the whole group. A minority of seeds that becomes worse is only seen by the limits, which for
the grouped gates lie one range of the reference beyond its worst value. The runs of one seed resemble each other in
some values, but the test does not pair them: pairs would show a systematic difference far below the scatter, which
means nothing.

Measured values:

- ``hard_failures``, ``stopped_steps``: publications by label;
- ``contact_drops``: dropped or overflowed contacts over all steps (point-cloud runs);
- ``inter_events_max``, ``self_events_max``: largest number of intersecting triangle pairs between layers and
  within a layer in one inspected frame, and ``settled_*`` over the inspected frames of the settled window;
  ``uncertain_frames``: inspected frames with a pair the inspection could not decide;
- ``inter_crossed_max``, ``self_crossed_max``: largest number of vertices that have passed through another layer, or
  through a part of their own, and not returned the same way, in any published frame (``cloth_crossings``);
  ``settled_crossed`` the same over the settled window and ``passages`` every passage of the run in either direction.
  Two flat sheets that exchanged places intersect nowhere; only these see them;
- ``support_depth_m``: largest depth of a vertex of the mid-surface below the support's surface, and
  ``settled_support_depth_m`` over the settled window. The contact samples lie inside the triangles, so a vertex can
  sink several thicknesses (P9b-CONTACT-02); ``support_center_depth_m`` is the depth of the triangle centers, which
  the contact holds;
- ``area_ratio_min``, ``area_ratio_max``: triangle area over its rest area, every published step;
- ``settled_kinetic_energy_J``: mean over the settled window;
- ``momentum_imbalance``: largest \\|d(sum m v)/dt - contact force - weight\\| over the weight (free sheets), and
  ``momentum_imbalance_median``: the largest value belongs to a stopped or an impact step, the median shows a
  systematic error of the forces;
- ``support_error``, ``support_lateral``: mean contact force over the settled window against the weight;
- ``held_drift_m``: largest displacement of the two corners of a hanging sheet;
- ``corner_imbalance``: largest \\|d(sum m v)/dt - corner forces - weight\\| over the weight. The corner forces come
  from an independent NumPy shell energy (``cloth_oracle``) at the published positions, so the sheet need not be at
  rest; ``corner_share``: largest difference between the two corners' vertical forces over the weight;
- ``energy_increase``: largest rise of kinetic, gravitational and shell energy in one step, over the weight times the
  sheet width. Implicit Euler loses energy where the energy is convex; the membrane is not under compression, so this
  is a measured bound, not an identity.
"""

import argparse
import collections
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
from .cloth_crossings import follow
from .cloth_oracle import shell_residual
from .feature_verdict import run_identity, valid_publication
from .material_recipes import shell_stencils
from .run_cloth_stack import SEED_NOISE

SCHEMA = "cloth-stage-verdict/1"
GATES_SCHEMA = "cloth-stage-gates/2"
TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
FIXTURES = TOOL.with_name("fixtures")
FROZEN = "cloth_stage_gates_frozen_v2.json"
DRAFT = "cloth_stage_gates_draft_v2.json"
STRIDE = 25
#: Steps at the end of a run over which its settled values are taken.
SETTLED_STEPS = 100
#: Relative error of the sheet's weight or stiffness that the balance gates of ``PROBED`` must see.
MISMATCH = 0.02
PROBED = {"stack": ("momentum_imbalance_median", "support_error"), "hang": ("corner_imbalance",), "driven": ()}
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
    #: (argument changes, gates that must all fail) of the negative control.
    control: tuple = ()
    #: Number of runs with different seeds that a verdict needs; 1 where rounding does not decide the outcome.
    seeds: int = 1


POINT_CLOUD = "cloth_stack_point_cloud_v1.json"
_LAYERS = ("inter_events_max", "inter_crossed_max", "settled_crossed")
#: Without cloth contact the two aligned sheets lie on the table in one plane: they still intersect at the end, but
#: which vertices count as passed is then rounding.
_COINCIDENT = ("inter_events_max", "settled_inter_events", "inter_crossed_max")
_OFF = {"method": "off", "method_config": None}
ITEMS = {
    "E1": Item("stack", "cloth_stack_sphere_v1.json", 750, 0.002, POINT_CLOUD, {"seed": 0}, (_OFF, _LAYERS), 12),
    "E2-40": Item(
        "hang",
        "cloth_hang_v1.json",
        400,
        0.005,
        arguments={"cells": 40, "held_corners": 2},
        control=({"held_corners": 1}, ("corner_share",)),
    ),
    "E2-64": Item(
        "hang",
        "cloth_hang_v1.json",
        400,
        0.005,
        arguments={"cells": 64, "held_corners": 2},
        control=({"held_corners": 1}, ("corner_share",)),
    ),
    "E3-table": Item("stack", "cloth_stack_table_v1.json", 750, 0.002, POINT_CLOUD, {"seed": 0}, (_OFF, _COINCIDENT)),
    "E3-sphere-mesh": Item(
        "stack", "cloth_stack_sphere_mesh_v1.json", 750, 0.002, POINT_CLOUD, {"seed": 0}, (_OFF, _LAYERS), 12
    ),
    "E3-pair": Item(
        "driven",
        "cloth_contact_v1.json",
        1500,
        0.002,
        "../cloth_contact_point_cloud_v1.json",
        arguments={"kind": "pair"},
        control=(_OFF, ("inter_crossed_max",)),
    ),
    "E3-self-fold": Item(
        "driven",
        "cloth_contact_v1.json",
        1300,
        0.002,
        "cloth_contact_self_fold_point_cloud_v1.json",
        arguments={"kind": "self-fold"},
        control=(_OFF, ("self_events_max", "self_crossed_max")),
    ),
}
#: Gates of every kind that the sheets stay outside each other.
_GEOMETRY = (
    "inter_events_max",
    "self_events_max",
    "uncertain_frames",
    "inter_crossed_max",
    "self_crossed_max",
    "settled_crossed",
    "passages",
    "area_ratio_min",
    "area_ratio_max",
)
#: The gates with a lower limit; every other limit is an upper one.
LOWER = ("area_ratio_min",)
#: Hard gates by item kind; a gate without a value or a limit fails.
HARD = {
    "stack": (
        "hard_failures",
        "stopped_steps",
        "contact_drops",
        *_GEOMETRY,
        "settled_inter_events",
        "settled_self_events",
        "support_depth_m",
        "support_center_depth_m",
        "settled_support_depth_m",
        "settled_kinetic_energy_J",
        "momentum_imbalance",
        "momentum_imbalance_median",
        "support_error",
        "support_lateral",
    ),
    "hang": (
        "hard_failures",
        "stopped_steps",
        *_GEOMETRY,
        "held_drift_m",
        "corner_imbalance",
        "corner_share",
        "energy_increase",
    ),
    "driven": (
        "hard_failures",
        "stopped_steps",
        "contact_drops",
        *_GEOMETRY,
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
    """Membrane plus bending energy [J] of the sheet in each frame: ``cloth_oracle.shell_energy`` on all triangles at
    once."""
    ids = np.array([ids for ids, _ in stencils])
    missing = np.array([flags for _, flags in stencils])
    lam, mu, alpha, beta = material

    def points_of(x):
        points = x[ids]
        for i in range(3):
            across = points[:, (i + 1) % 3] + points[:, (i + 2) % 3] - points[:, i]
            points[:, 3 + i] = np.where(missing[:, i, None], across, points[:, 3 + i])
        return points

    def curvature_of(points):
        corners = points[:, [[0, 1, 2], [3, 2, 1], [4, 0, 2], [5, 1, 0]]]
        normals = np.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0])
        normals /= np.linalg.norm(normals, axis=2)[:, :, None]
        means = (normals[:, :1] + normals[:, 1:]) / 2
        means /= np.sum(means * means, axis=2)[:, :, None]
        first, third = points[:, 1] - points[:, 0], points[:, 0] - points[:, 2]
        result = np.empty((len(points), 2, 2))
        result[:, 0, 0] = 2 * np.einsum("ij,ij->i", means[:, 1] - means[:, 0], first)
        result[:, 0, 1] = result[:, 1, 0] = 2 * np.einsum("ij,ij->i", means[:, 0], third)
        result[:, 1, 1] = 2 * np.einsum("ij,ij->i", means[:, 0] - means[:, 2], third)
        return result

    rest = points_of(reference)
    edges = np.swapaxes(rest[:, 1:3] - rest[:, :1], 1, 2)
    inverse = np.linalg.inv(np.swapaxes(edges, 1, 2) @ edges)
    factor = np.linalg.cholesky(inverse)
    area = np.linalg.norm(np.cross(edges[:, :, 0], edges[:, :, 1]), axis=1) / 2
    natural = curvature_of(rest)
    energies = []
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for x in frames:
            points = points_of(x)
            edges = np.swapaxes(points[:, 1:3] - points[:, :1], 1, 2)
            gradient = edges @ factor
            metric = np.swapaxes(gradient, 1, 2) @ gradient
            stretch = np.linalg.norm(np.cross(edges[:, :, 0], edges[:, :, 1]), axis=1) / (2 * area)
            distortion = (metric[:, 0, 0] - metric[:, 1, 1]) ** 2 + 4 * metric[:, 0, 1] ** 2
            distortion /= np.trace(metric, axis1=1, axis2=2) + 2 * stretch
            bend = inverse @ (natural - curvature_of(points))
            density = mu * distortion + (lam + mu) * (stretch - 1) ** 2
            density += alpha * np.trace(bend, axis1=1, axis2=2) ** 2 + beta * np.einsum("ijk,ikj->i", bend, bend)
            energies.append(np.sum(area / 2 * density))
    return np.array(energies)


def support_depth(recipe, triangles, frames):
    """Depth [m] of the deepest vertex and of the deepest triangle center below the surface of the fixed sphere or box
    in each frame (frames, 2)."""
    depth = np.zeros((len(frames), 2))
    for frame, x in enumerate(frames):
        for column, points in enumerate((x, x[triangles].mean(axis=1))):
            if "sphere" in recipe:
                distance = np.linalg.norm(points - recipe["sphere"]["center_m"], axis=1)
                inside = recipe["sphere"]["radius_m"] - distance
            else:
                offset = np.abs(points - recipe["table"]["center_m"])
                inside = (np.asarray(recipe["table"]["half_extents_m"]) - offset).min(axis=1)
            depth[frame, column] = max(0.0, inside.max())
    return depth


def contact_balance(momentum, contact, weight, up, dt):
    """The balances of free sheets under contact: every step's momentum and the mean force of the settled window."""
    imbalance = np.linalg.norm(np.diff(momentum, axis=0) / dt - contact + weight * up, axis=1) / weight
    mean = contact[-min(SETTLED_STEPS, len(contact)) :].mean(axis=0)
    return {
        "momentum_imbalance": float(imbalance.max()),
        "momentum_imbalance_median": float(np.median(imbalance)),
        "support_error": float(abs(mean @ up / weight - 1.0)),
        "support_lateral": float(np.linalg.norm(mean - (mean @ up) * up) / weight),
    }


def corner_balance(momentum, forces, weight, up, dt):
    """The momentum balance of a hanging sheet's free vertices under the corner forces, and how the corners share."""
    imbalance = np.diff(momentum, axis=0) / dt - forces.sum(axis=1) + weight * up
    return {
        "corner_imbalance": float(np.linalg.norm(imbalance, axis=1).max() / weight),
        "corner_share": float(np.abs((forces[:, 0] - forces[:, 1]) @ up).max() / weight),
    }


def measure(folder, manifest, item, rows, quality, counts, published):
    """The measured values of a published record, and the values the gates of ``PROBED`` take on a sheet that is wrong
    by ``MISMATCH``; a value the record cannot give is None."""
    values, probes = dict.fromkeys(HARD[item.kind]), dict.fromkeys(PROBED[item.kind])
    values.update(hard_failures=counts["HARD_FAILURE"], stopped_steps=counts["STOPPED_ACCEPTED"])
    if manifest["arguments"]["method"] == "point-cloud":
        totals = contact_totals(row.get("contact_counts") for row in rows)
        if totals.pop("steps") == len(rows):
            values["contact_drops"] = sum(totals.values())
    if not published:
        return values, probes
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
    states = load_states(folder, published)
    x, v = states["x"].astype(float), states["v"].astype(float)
    with np.load(folder / "mesh.npz", allow_pickle=False) as mesh:
        reference, triangles, owners = mesh["reference"].astype(float), mesh["triangles"], mesh["owners"]
    # A driven sheet starts from its own shape, which the record keeps from the first published step on.
    crossed = follow(triangles, owners, x[0] if item.kind == "driven" else reference, x)
    values["inter_crossed_max"], values["self_crossed_max"] = (int(n) for n in crossed[:, :2].max(axis=0))
    values["settled_crossed"] = int(crossed[-window:, :2].sum(axis=1).max())
    values["passages"] = int(crossed[:, 2].sum())
    if item.kind == "driven":
        return values, probes
    scene, dt = manifest["scene"], manifest["dt_s"]
    gravity = np.asarray(scene["gravity_m_s2"], dtype=float)
    magnitude = np.linalg.norm(gravity)
    up = -gravity / magnitude
    material = scene["recipe"]["material"]
    masses = vertex_masses(reference, triangles, material["surface_density_kg_m2"])
    if item.kind == "stack":
        momentum = np.vstack([np.zeros(3), np.einsum("i,tij->tj", masses, v)])  # every layer is released at rest
        contact = states["particle_force"].astype(float).sum(axis=1)
        weight = masses.sum() * magnitude
        depth = support_depth(scene["recipe"], triangles, x)
        values["support_depth_m"], values["support_center_depth_m"] = (float(d) for d in depth.max(axis=0))
        values["settled_support_depth_m"] = float(depth[-window:, 0].max())
        values.update(contact_balance(momentum, contact, weight, up, dt))
        heavier = contact_balance((1 + MISMATCH) * momentum, contact, (1 + MISMATCH) * weight, up, dt)
        return values, {gate: heavier[gate] for gate in probes}
    # The two corners of the acceptance configuration, whether or not the run held both of them.
    cells = scene["cells"]
    held = [cells, len(reference) - 1]
    masses[held] = 0.0
    weight = masses.sum() * magnitude
    coefficients = [
        material[k] for k in ("membrane_lambda_N_m", "membrane_mu_N_m", "bending_alpha_N_m", "bending_beta_N_m")
    ]
    values["held_drift_m"] = float(np.linalg.norm(x[:, held] - reference[held], axis=2).max())
    stencils = stencils_of(triangles, len(reference))
    momentum = np.vstack([np.zeros(3), np.einsum("i,tij->tj", masses, v)])  # released at rest
    try:
        forces = corner_forces(reference, stencils, held, coefficients, x)
        values.update(corner_balance(momentum, forces, weight, up, dt))
        # The shell force is proportional to the stiffness.
        stiffer = corner_balance(momentum, (1 + MISMATCH) * forces, weight, up, dt)
        probes = {gate: stiffer[gate] for gate in probes}
        energy = shell_energies(reference, stencils, coefficients, x)
        energy += 0.5 * np.einsum("i,tij,tij->t", masses, v, v)
        energy += magnitude * np.einsum("i,tij,j->t", masses, x - reference, up)
        # The released sheet starts with zero energy.
        rise = np.diff(np.append(0.0, energy)).max() / (weight * scene["recipe"]["cloth"]["width_m"])
        values["energy_increase"] = float(rise)
    except (ValueError, FloatingPointError):
        pass  # a collapsed or fully folded triangle has no shell force; the gates without a value fail
    return values, probes


def judge_values(values, item, gates):
    """{gate: {pass, value, limit}} of the item's hard gates and of every further gate the file lists for it."""
    limits = gates.get("limits") or {}
    result = {}
    for name in (*HARD[item.kind], *(n for n in limits if n not in HARD[item.kind])):
        value, limit = values.get(name), limits.get(name)
        side = "min" if name in LOWER else "max"
        ok = None
        if limit is not None:
            bound = limit.get(side) if isinstance(limit, dict) and len(limit) == 1 else None
            if isinstance(bound, bool) or not isinstance(bound, (int, float)) or not math.isfinite(bound):
                raise Refused(f"the limit of {name} is {limit!r}, not one finite {side!r}")
            if isinstance(value, (int, float)) and math.isfinite(value):
                ok = value >= bound if side == "min" else value <= bound
        result[name] = {"pass": ok, "value": value, "limit": limit}
    return result


def judge_probes(probes, item, limits, gates):
    """Every balance gate that the run passes must fail on a sheet whose weight or stiffness is wrong by
    ``MISMATCH``."""
    judged = {name: entry for name, entry in judge_values(probes, item, limits).items() if name in probes}
    blind = [name for name, entry in judged.items() if entry["pass"] is not False and gates[name]["pass"] is True]
    if blind:
        raise Refused(f"{blind} pass on a sheet that is wrong by {MISMATCH:.0%}: these gates do not see the forces")
    return {"mismatch": MISMATCH, "gates": judged}


# ---------------------------------------------------------------- verdict


def read_run(folder, item):
    """Check a record and measure it; returns (manifest, identity, differences, summary, values, probes)."""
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
        values, probes = measure(folder, manifest, item, rows, quality, counts, published)
    except (OSError, KeyError, TypeError, IndexError, json.JSONDecodeError) as error:
        raise Refused(f"unreadable record {folder}: {type(error).__name__}: {error}") from error
    return manifest, identity, different, summary, values, probes


def check_same(manifest, judged, different, wanted, label):
    """A further run of the item differs from the acceptance configuration only by ``wanted``, and it ran with the
    same Python, NumPy, Warp, GPU and driver as the judged one."""
    seen = {name: recorded for name, (recorded, _) in different.items()}
    if seen != wanted:
        raise Refused(f"{label} differs from the acceptance configuration by {seen}, not by {wanted}")
    versions, own = (
        {name: value for name, value in m["environment"].items() if name != "newton"} for m in (judged, manifest)
    )
    if own != versions:
        raise Refused(f"{label} ran with {own}, the judged run with {versions}")


def judge_control(folder, item, limits, judged):
    """The negative control ran at this commit, differs only as planned, and fails every gate it must fail."""
    if not item.control:
        raise Refused("the item defines no negative control")
    changes, expected = item.control
    manifest, identity, different, _, values, _ = read_run(folder, item)
    # The method file goes with the method: configuration() checked that the two agree.
    wanted = {name: value for name, value in changes.items() if name != "method_config"}
    check_same(manifest, judged, different, wanted, "the control")
    gates = judge_values(values, item, limits)
    blind = [name for name in expected if gates.get(name, {}).get("pass") is not False]
    if blind:
        raise Refused(f"the negative control does not fail {blind}: these gates do not see the change")
    return {
        "path": str(Path(folder).resolve()),
        "manifest_sha256": digest(Path(folder) / "manifest.json"),
        "source_sha": identity["source_sha"],
        "changes": wanted,
        "shows": f"with {wanted} the run fails {list(expected)}",
        "gates": {name: gates[name] for name in expected},
        "steps": manifest["planned_steps"],
    }


def worse_by_chance(values, reference, lower=False):
    """Exact probability that ``values`` rank at least this far on the bad side of ``reference`` when both groups come
    from one distribution: the one-sided rank-sum test, with mean ranks among ties. Large values are bad, or small ones
    with ``lower``."""
    pooled = np.array([*values, *reference], dtype=float) * (-1 if lower else 1)
    # Twice the mean rank, an integer.
    ranks = [int(2 * np.sum(pooled < value) + np.sum(pooled == value) + 1) for value in pooled]
    # ways[k][s]: the number of choices of k ranks with the sum s.
    ways = [collections.Counter() for _ in range(len(values) + 1)]
    ways[0][0] = 1
    for rank in ranks:
        for size in range(len(values), 0, -1):
            for total, count in ways[size - 1].items():
                ways[size][total + rank] += count
    observed = sum(ranks[: len(values)])
    return sum(n for total, n in ways[-1].items() if total >= observed) / math.comb(len(ranks), len(values))


def judge_group(folder, item, limits, first):
    """The runs of all seeds against the item's limits and against the reference group of the gate file. ``first`` is
    the ``read_run`` of the judged run, which is seed 0."""
    group = limits["group"]
    level, reference = group["level"], group["reference"]
    environment = {name: first[0]["environment"].get(name) for name in ("warp", "gpu")}
    if group.get("environment") != environment:
        # Another Warp or GPU rounds otherwise; the reference commit has to be run on it before the two are compared.
        raise Refused(f"the reference group ran with {group.get('environment')}, the runs with {environment}")
    if group["noise_m_s"] != SEED_NOISE:
        raise Refused(f"the reference group has noise of {group['noise_m_s']} m/s, the runs of {SEED_NOISE} m/s")
    if not reference or any(len(v) != item.seeds or not np.isfinite(v).all() for v in reference.values()):
        raise Refused(f"the reference group does not have {item.seeds} finite values of every gate")
    runs, measured = [], []
    for seed in range(item.seeds):
        path = Path(folder) / f"seed{seed}"
        manifest, _, different, _, values, _ = read_run(path, item) if seed else first
        if seed:
            check_same(manifest, first[0], different, {"seed": seed}, path.name)
        failed = [name for name, entry in judge_values(values, item, limits).items() if entry["pass"] is not True]
        runs.append({"seed": seed, "failed": failed})
        if seed:
            runs[-1]["manifest_sha256"] = digest(path / "manifest.json")
        measured.append(values)
    broken = sum(bool(run["failed"]) for run in runs)
    gates = {"group_run_limits": {"pass": broken == 0, "value": broken, "limit": {"max": 0}}}
    shown = {}
    for name, before in reference.items():
        now = [values.get(name) for values in measured]
        chance = None if None in now else worse_by_chance(now, before, name in LOWER)
        gates[f"group_{name}"] = {
            "pass": None if chance is None else chance > level,
            "value": chance,
            "limit": {"above": level},
        }
        shown[name] = {"runs": now, "reference": before}
    # The driver of the reference is not known, so another one is shown and not refused.
    ran_with = {**environment, "driver": first[0]["environment"].get("driver")}
    compared = {"environment": ran_with, "reference_environment": group["environment"]}
    return {"path": str(Path(folder).resolve()), "runs": runs, "values": shown, **compared}, gates


def judge(name, folder, control=None, group=None):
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
        "probes": None,
        "control": None,
        "group": None,
    }
    try:
        gates, path = load_gates()
        record["gate_file"] = {"path": path.name, "sha256": digest(path), "status": gates["status"]}
        limits = (gates.get("items") or {}).get(name)
        if limits is None:
            raise Refused(f"{path.name} has no limits for {name}")
        if ("group" in limits) != (item.seeds > 1):
            raise Refused(f"{path.name} has {'a' if 'group' in limits else 'no'} reference group for {name}")
        run = read_run(folder, item)
        manifest, identity, different, summary, values, probes = run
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
        record["probes"] = judge_probes(probes, item, limits, record["gates"])
        if control is not None:
            record["control"] = judge_control(control, item, limits, manifest)
        if group is not None:
            if item.seeds == 1:
                raise Refused(f"{name} is judged on one run, not on a group of seeds")
            record["group"], gates_of_group = judge_group(group, item, limits, run)
            record["gates"].update(gates_of_group)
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
    if group is None and item.seeds > 1:
        diagnostic.append("no seed group was given")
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
            p.add_argument("--group", type=Path, help="folder with the runs seed1, seed2, ... of the commit")
    args = parser.parse_args(argv)
    if args.command == "measure":
        try:
            _, identity, different, _, values, probes = read_run(args.run, ITEMS[args.item])
        except Refused as error:
            print(f"REFUSED: {error}", file=sys.stderr)
            return 1
        record = {"item": args.item, "source_sha": identity["source_sha"], "different": different}
        record.update(values=values, probes=probes)
    else:
        record = judge(args.item, args.run, args.control, args.group)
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
