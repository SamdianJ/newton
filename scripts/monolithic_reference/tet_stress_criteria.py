# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Judge recorded P10d tet stress runs offline in FP64 NumPy (P10d plan section 5).

    python -m scripts.monolithic_reference.tet_stress_criteria E1|E2|B RUN [RUN ...] --gates <json>
        [--reference <E2-ref run>] [--controls <json>] [--control GATE RUN [REFERENCE]] [--waive GATE REASON]
        [--output <json>]

A RUN directory without ``manifest.json`` stands for its immediate subdirectories that have one. E1 takes
the three mesh runs of its recipe, E2 one run plus its reference settle run, B any number of benchmark runs
(measurement only). Everything physical is recomputed here from the recorded topology and published frames;
nothing is read from the solver's own residuals.

- Elastic forces and energy: P1 tets, the recipe material model (``smith_log_stabilized`` or
  ``kim_stable_no_log``, the formulas of ``tet_oracle.material``), FP64. The reaction on a fixed vertex
  is minus the internal elastic force on it; vertex inertia of the clamped vertices is neglected (they
  carry no lumped mass), so the reactions hold for quasi-static frames.
- E1 twist: section angles about the beam axis by 2D Procrustes fit of every rest cross-section, unwrapped
  from the root. The twist rate is the least-squares slope over the mid-span fraction of the gates file
  (R4: the clamped ends restrain warping). The torsional stiffness T_L / theta'_mid of the three meshes is
  compared with the Saint-Venant value G J (G = mu, J the exact rectangle series) by the cantilever rule of
  ``tet_benchmarks.summarize_matrix`` (observed order and Richardson extrapolation). A separate gate checks
  that shear moduli scaled by the gates file's control factors fail the same rule (the gate discriminates) and
  reports the effective acceptance window.
- Reaction balance: |T_0 + T_L - dL/dt| about the beam axis, over max(|T_L|, floor), in the listed phases;
  dL/dt is the torque of the free rows' inertia and gravity terms of the solver's implicit Euler residual,
  M (x_n - x_(n-1) - dt v_(n-1)) / dt^2 - M g with the P1 consistent mass over every vertex (clamped ones
  included), so it equals T_0 + T_L for a converged step whatever velocity the clamp vertices carry.
- Hand tracking (E2): hand vertices against their scheduled rigid shift along x; the reference run must hold
  them at rest.
- Self-intersection: boundary triangle pairs of the single body that share no vertex, FP64 signed-volume
  tests (``tet_contact_criteria.strict_tri_tri``, not exact predicates). Pairs sharing a vertex are never
  compared, so an intersection between adjacent triangles is not detected.
- Recovery (E2): largest vertex distance from the reference settle run at the end of the listed phase,
  over the recipe height.
- Energy: kinetic (P1 consistent mass) + elastic + gravity potential; in each listed phase every
  frame-to-frame increment and the net change stay within max(abs, rel * |E - gravity| at the phase start).
- det F: smallest over all tets and frames.

Binding (plan section 5): the runner's start and end ``feature_verdict.run_identity`` (clean tree, the same
source, code and inputs at both ends), the runner's newton import from the recorded source, the recipe,
gates and preconditioner method files equal byte for byte to the files at the run's commit (``git show``),
the asset hash listed in ``asset/monolithic/files.sha256`` at that commit, the Model materials equal to the
recipe, exactly the runner's arguments recorded, one step row per request and every frame of the stride.
The Model's consistent-mass coefficients and free-vertex masses must follow from the recorded density and rest
volumes, frames must be finite, E1/E2 need every published frame (stride 1), and the step rows' HARD_FAILURE
count must equal the summary's. A broken binding gives REFUSED with the first failed condition. A draft or
non-canonical recipe or gates file (PASS needs ``fixtures/tet_stress_*_frozen_v<N>.json``), a draft or non-canonical
method file of a non-default preconditioner (PASS needs ``fixtures/tet_preconditioner_method_frozen_v<N>.json``), a
missing required negative control, a negative-control target, or a run outside the acceptance configuration (FP32,
CUDA, production PCG, CUDA graphs replayed) gives at most PASS_DIAGNOSTIC. A phase name the recipe lacks,
or a hard gate of the scene that is not evaluated, is FAIL. E2 judges one mesh per call with its reference.
Negative controls (``--controls``) name a run, the gate it must fail and what it proves. A control is bound to
the tested run of the same cells (E1) or mesh (E2): the same scene and configuration; a twist or hand tracking
control reruns the tested recipe with ``--target static``; any other control (over-twist, hands not returned)
runs a variant recipe that differs from the tested one only in its phases, a recovery control with its own
reference run. The gates file may list a required control as waivable only if it is not a tracking control.
``{"gate", "waived"}`` records why a control could not be produced, only for the gates the gates file lists as
``waivable_controls``. A control that passes, one of another commit without a recorded reason, one not bound
this way, or a waiver the gates file does not allow, is REFUSED. ``--control`` and ``--waive`` (repeatable)
add the same entries from the command line, for a CI job that has no controls file.
"""

import argparse
import hashlib
import importlib
import itertools
import json
import math
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cloth_contact_run import write_json
from .tet_contact_criteria import TetEnergy, boundary_triangles, graph_replay_growth, strict_tri_tri

SCHEMA = "tet-stress-criteria/1"
FIXTURES = Path(__file__).with_name("fixtures")
JUDGED_SCENES = ("E1", "E2", "B")
RUN_SCENES = ("E1", "E2", "E2-ref", "B")
# Every argument ``run_tet_stress`` records; a run recording another one, or missing one, is refused.
ARGUMENTS = frozenset(
    {
        "scene",
        "recipe",
        "case",
        "cells",
        "mesh",
        "precision",
        "device",
        "graph",
        "pcg_mode",
        "preconditioner",
        "method",
        "max_steps",
        "target",
        "timing",
        "output",
    }
)
DEFAULT_PRECONDITIONER = {"method": "block_jacobi"}
PRECONDITIONER_API = "newton/_src/solvers/monolithic/preconditioner_api.py"
"""The solver's preconditioner option (P10d PR2): a run whose tree has it records the solver's report."""
MATERIAL_MODELS = ("smith_log_stabilized", "kim_stable_no_log")
# Hard gates the judge requires of every scene (the gates file must list at least these).
REQUIRED_GATES = {
    "E1": (
        "hard_failures",
        "min_det_f",
        "self_intersection",
        "twist_tracking",
        "saint_venant_order",
        "saint_venant_extrapolation",
        "saint_venant_controls",
        "reaction_balance",
        "energy",
    ),
    "E2": ("hard_failures", "min_det_f", "self_intersection", "hand_tracking", "recovery", "energy"),
}
# Only these committed paths can give PASS (the frozen-file hook watches ``*_frozen_v*``).
CANONICAL_RECIPE = re.compile(r"scripts/monolithic_reference/fixtures/tet_stress_(e1|e2)_[a-z0-9]+_frozen_v\d+\.json")
CANONICAL_GATES = re.compile(r"scripts/monolithic_reference/fixtures/tet_stress_gates_frozen_v\d+\.json")
CANONICAL_METHOD = re.compile(r"scripts/monolithic_reference/fixtures/tet_preconditioner_method_frozen_v\d+\.json")
# Fields of a gates file the judge understands; any other field is an error, not ignored.
GATE_FIELDS = {
    "schema_version": None,
    "status": None,
    "description": None,
    "hard_gates": None,
    "required_controls": None,
    "waivable_controls": None,
    "hard_failure_max": None,
    "min_det_f": {"min", "definition"},
    "self_intersection": {"max", "definition"},
    "twist_tracking": {"max_abs_rad", "definition"},
    "hand_tracking": {"max_height_fraction", "definition"},
    "saint_venant": {
        "phase",
        "mid_span",
        "extrapolated_relative_error",
        "minimum_observed_order",
        "shear_modulus_controls",
        "definition",
    },
    "reaction_balance": {"phases", "relative_max", "absolute_floor_n_m", "definition"},
    "recovery": {"phase", "max_height_fraction", "definition"},
    "energy": {"phases", "frame_increment_abs_J", "frame_increment_rel", "definition"},
    "diagnostics": None,
}
# Maximum candidate triangle pairs per frame before the self-intersection check gives up (NOT_AVAILABLE).
MAX_PAIRS = 50_000_000
CHUNK = 1 << 18


def not_available(reason):
    return {"status": "NOT_AVAILABLE", "reason": reason}


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256(path):
    return _sha256_bytes(Path(path).read_bytes())


# ---- mechanics (FP64) -----------------------------------------------------------------------


def first_piola(f, mu, lam, model):
    """First Piola stress [Pa] of deformation gradients ``f`` (n, 3, 3), the formulas of ``tet_oracle.material``."""
    a, b, c = f[..., 0], f[..., 1], f[..., 2]
    cof = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)), axis=-1)
    ic = np.einsum("nij,nij->n", f, f)
    d = np.linalg.det(f) - 1
    if model == "smith_log_stabilized":
        mh, lh = 4 * mu / 3, lam + 5 * mu / 6
        av, s = mh * (1 - 1 / (ic + 1)), lh * d - mu
    elif model == "kim_stable_no_log":
        av, s = mu + 0 * d, (lam + mu) * d - mu
    else:
        raise ValueError(f"Unknown material model {model!r}")
    return av[:, None, None] * f + s[:, None, None] * cof


class Mechanics(TetEnergy):
    """FP64 elastic energy, internal forces, det F and kinetic energy of one recorded topology."""

    def __init__(self, topology, material_model):
        super().__init__(topology, material_model, "consistent")
        self.count = len(topology["rest_positions"])

    def forces(self, x):
        """Internal elastic force [N] on every vertex: minus the gradient of the elastic energy."""
        stress = first_piola(self.deformation(x), self.mu, self.lam, self.model)
        columns = self.volume[:, None, None] * stress @ np.swapaxes(self.dm_inv, -1, -2)
        gradient = np.zeros((self.count, 3))
        for axis in range(3):
            for k in range(3):
                gradient[:, axis] += np.bincount(self.tets[:, k + 1], columns[:, axis, k], minlength=self.count)
            gradient[:, axis] -= np.bincount(self.tets[:, 0], columns[:, axis, :].sum(axis=1), minlength=self.count)
        return -gradient

    def mass_times(self, a):
        """Consistent mass times per-vertex vectors ``a`` (n, 3): rho V / 20 (a_k + sum of the tet's four)."""
        coefficient = self.density * self.volume / 20
        total = a[self.tets].sum(axis=1)
        out = np.zeros_like(a)
        for k in range(4):
            contribution = coefficient[:, None] * (a[self.tets[:, k]] + total)
            for axis in range(3):
                out[:, axis] += np.bincount(self.tets[:, k], contribution[:, axis], minlength=self.count)
        return out

    def row_mass(self):
        """Consistent-mass row sums [kg] (= lumped masses) of every vertex from the rest volumes and density."""
        return np.bincount(self.tets.ravel(), np.repeat(self.density * self.volume / 4, 4), minlength=self.count)


def torsion_constant(b, c):
    """Saint-Venant torsion constant [m^4] of a b x c rectangle, exact series (0.140577 a^4 for a square)."""
    b, c = max(b, c), min(b, c)
    n = np.arange(1, 4001, 2, dtype=float)
    return b * c**3 / 3 * (1 - 192 / np.pi**5 * c / b * np.sum(np.tanh(n * np.pi * b / (2 * c)) / n**5))


def section_angles(rest, x, center):
    """Rest x of every cross-section and its rotation [rad] about the beam axis, unwrapped from the root.

    Each section's angle is the 2D Procrustes rotation from its rest offsets about ``center`` (y, z) to its
    current offsets about its current centroid."""
    keys = np.round(np.asarray(rest)[:, 0] * 1e9).astype(np.int64)
    values, inverse = np.unique(keys, return_inverse=True)
    count = np.bincount(inverse)
    u0 = rest[:, 1:] - np.asarray(center)
    centroid = np.stack([np.bincount(inverse, x[:, k]) / count for k in (1, 2)], axis=1)
    u = x[:, 1:] - centroid[inverse]
    sine = np.bincount(inverse, u0[:, 0] * u[:, 1] - u0[:, 1] * u[:, 0])
    cosine = np.bincount(inverse, u0[:, 0] * u[:, 0] + u0[:, 1] * u[:, 1])
    return values * 1e-9, np.unwrap(np.arctan2(sine, cosine))


def twist_rate(xs, theta, length, span):
    """Least-squares slope [rad/m] of the section angles over the rest x in ``span`` (fractions of the length)."""
    keep = (xs >= span[0] * length - 1e-12) & (xs <= span[1] * length + 1e-12)
    if keep.sum() < 2:
        raise ValueError(f"Fewer than two cross-sections in the mid-span fraction {span}")
    return float(np.polyfit(xs[keep], theta[keep], 1)[0])


def axis_torque(x, force, ids, center):
    """Torque [N m] about the x-parallel axis through ``center`` of the reactions -force on vertices ``ids``."""
    r = x[ids, 1:] - np.asarray(center)
    reaction = -force[ids, 1:]
    return float(np.sum(r[:, 0] * reaction[:, 1] - r[:, 1] * reaction[:, 0]))


def extrapolate(values, reference, minimum_order, limit):
    """Mesh convergence of ``values`` (coarse to fine, halving cells) to ``reference``: the cantilever rule of
    ``tet_benchmarks.summarize_matrix`` (observed order from the errors, Richardson extrapolation from the
    three values)."""
    d = np.asarray(values, dtype=float)
    errors = abs(d - reference) / abs(reference)
    with np.errstate(divide="ignore", invalid="ignore"):
        orders = np.log2(errors[:-1] / errors[1:])
    steps = np.diff(d)
    p = float(np.log2(steps[0] / steps[1])) if len(d) == 3 and steps[0] * steps[1] > 0 else 0.0
    extrapolated = float(d[-1] + steps[-1] / (2**p - 1)) if p > 0 else math.inf
    relative = abs(extrapolated - reference) / abs(reference)
    order = float(np.min(orders)) if len(orders) else -math.inf
    return {
        "values": d.tolist(),
        "reference": float(reference),
        "errors": errors.tolist(),
        "observed_orders": orders.tolist(),
        "minimum_observed_order": order,
        "order_pass": bool(len(d) == 3 and order >= minimum_order),
        "convergence_rate": p,
        "extrapolated": extrapolated,
        "extrapolated_relative_error": relative,
        "extrapolated_pass": bool(relative <= limit),
    }


# ---- self-intersection ----------------------------------------------------------------------


def candidate_pairs(lo, hi):
    """Triangle pairs (a < b) whose boxes share a cell of a uniform grid as coarse as the largest box."""
    size = float(np.max(hi - lo)) if len(lo) else 0.0
    cell = max(size, 1e-12)
    base, top = np.floor(lo / cell).astype(np.int64), np.floor(hi / cell).astype(np.int64)
    cells, owners = [], []
    for offset in itertools.product((0, 1), repeat=3):
        key = base + np.asarray(offset)
        keep = np.all(key <= top, axis=1)
        cells.append(key[keep])
        owners.append(np.flatnonzero(keep))
    cells, owners = np.concatenate(cells), np.concatenate(owners)
    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
    cells, owners = cells[order], owners[order]
    new = np.r_[True, np.any(cells[1:] != cells[:-1], axis=1)]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(cells)]
    end_of = ends[np.cumsum(new) - 1]
    counts = end_of - np.arange(len(cells)) - 1
    total = int(counts.sum())
    if total > MAX_PAIRS:
        raise ValueError(f"{total} candidate triangle pairs exceed {MAX_PAIRS}")
    first = np.repeat(np.arange(len(cells)), counts)
    second = first + 1 + np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    a, b = owners[first], owners[second]
    a, b = np.minimum(a, b), np.maximum(a, b)
    unique = np.unique(a * (len(lo) + 1) + b)
    return unique // (len(lo) + 1), unique % (len(lo) + 1)


def self_intersections(triangles, x):
    """Strictly intersecting pairs (index arrays) of boundary triangles of one body that share no vertex."""
    points = x[triangles]
    lo, hi = points.min(axis=1), points.max(axis=1)
    a, b = candidate_pairs(lo, hi)
    keep = a != b
    keep &= np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
    a, b = a[keep], b[keep]
    shared = np.any(triangles[a][:, :, None] == triangles[b][:, None, :], axis=(1, 2))
    a, b = a[~shared], b[~shared]
    found = np.zeros(len(a), dtype=bool)
    for start in range(0, len(a), CHUNK):
        rows = slice(start, start + CHUNK)
        found[rows] = strict_tri_tri(points[a[rows]], points[b[rows]])
    return a[found], b[found]


# ---- recipe semantics -----------------------------------------------------------------------


def phase_windows(recipe):
    """(name, first step, last step, phase) of every recipe phase; steps count from 1."""
    windows, start = [], 0
    for phase in recipe.get("phases") or []:
        steps = int(phase["steps"])
        if steps < 1:
            raise ValueError(f"Phase {phase.get('name')!r} has {steps} steps")
        windows.append((phase["name"], start + 1, start + steps, phase))
        start += steps
    return windows


PROFILES = ("linear", "smoothstep")


def phase_fraction(phase, u):
    """Fraction of a phase's change reached at ``u`` in [0, 1] of the phase: ``linear`` (the default) or
    ``smoothstep`` 3u^2 - 2u^3, whose rate vanishes at both ends (no velocity jump of the targets)."""
    profile = phase.get("profile", "linear")
    if profile == "linear":
        return u
    if profile == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    raise ValueError(f"Phase {phase.get('name')!r} has profile {profile!r}; known: {list(PROFILES)}")


def scheduled_value(recipe, key, step, initial=0.0):
    """Recipe schedule of ``key``: each phase moves from the previous end to its own end along its profile."""
    value = initial
    for _name, first, last, phase in phase_windows(recipe):
        end = float(phase[key])
        if step <= last:
            if step < first:
                return value
            return value + (end - value) * phase_fraction(phase, (step - first + 1) / (last - first + 1))
        value = end
    return value


def frame_steps(recipe, published, stride):
    """Steps that have a recorded frame: 0, every multiple of the stride, every phase end and the last step."""
    ends = {last for _name, _first, last, _phase in phase_windows(recipe)}
    return [s for s in range(published + 1) if s == 0 or s % stride == 0 or s in ends or s == published]


def recipe_material(recipe):
    """(model, mu, lambda) [Pa] of a recipe material (mu/lambda or Young/Poisson)."""
    material = recipe["material"]
    if "mu_pa" in material:
        mu, lam = float(material["mu_pa"]), float(material["lambda_pa"])
    else:
        young, poisson = float(material["young_pa"]), float(material["poisson"])
        mu, lam = young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    return material["model"], mu, lam


# ---- run loading ----------------------------------------------------------------------------


def run_directories(paths):
    """Expand directories without ``manifest.json`` into their subdirectories that have one."""
    found = []
    for path in map(Path, paths):
        if (path / "manifest.json").is_file():
            found.append(path)
        else:
            found.extend(sorted(p for p in path.iterdir() if (p / "manifest.json").is_file()))
    return found


def load_run(directory):
    """Manifest, summary, topology, step rows and frames (the initial state first) of a run directory."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    steps_path = directory / "steps.jsonl"
    steps = [json.loads(line) for line in steps_path.read_text().splitlines()] if steps_path.is_file() else []
    topology = frames = None
    if (directory / "topology.npz").is_file():
        with np.load(directory / "topology.npz") as data:
            topology = {key: data[key] for key in data.files}
    if (directory / "initial.npz").is_file():
        with np.load(directory / "initial.npz") as data:
            parts = {key: [data[key][None]] for key in data.files}
        for name in summary.get("chunks", []):
            with np.load(directory / name) as data:
                if set(data.files) != set(parts):
                    raise ValueError(f"Chunk {name} fields differ from the initial frame")
                for key in data.files:
                    parts[key].append(data[key])
        frames = {key: np.concatenate(value) for key, value in parts.items()}
        frames["step"] = frames["step"].astype(np.int64)
        for key in ("x", "v"):
            frames[key] = frames[key].astype(float)
    return SimpleNamespace(
        directory=directory, manifest=manifest, summary=summary, topology=topology, frames=frames, steps=steps
    )


def record_digests(directory):
    """sha256 of the record files a verdict is computed from."""
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    names = ["manifest.json", "summary.json", "steps.jsonl", "topology.npz", "initial.npz", *summary.get("chunks", [])]
    return {name: _sha256(directory / name) for name in names if (directory / name).is_file()}


# ---- binding ------------------------------------------------------------------------------


def _git(source, *command, binary=False):
    try:
        return subprocess.check_output(["git", *command], cwd=source, stderr=subprocess.DEVNULL, text=not binary)
    except (OSError, subprocess.CalledProcessError):
        return None


def committed_bytes(source, sha, path):
    """Bytes of ``path`` (relative to the repository) at commit ``sha``, or None when it is not committed."""
    return _git(source, "show", f"{sha}:{path}", binary=True)


def repository_path(source, path):
    """``path`` relative to the repository ``source``, or None when it lies outside."""
    try:
        return str(Path(path).resolve().relative_to(Path(source).resolve()))
    except ValueError:
        return None


def listed_assets(source, sha):
    """{path: sha256} of ``asset/monolithic/files.sha256`` at commit ``sha`` (paths relative to asset/monolithic)."""
    data = committed_bytes(source, sha, "asset/monolithic/files.sha256")
    if data is None:
        return None
    listed = {}
    for line in data.decode().splitlines():
        digest, _, name = line.partition("  ")
        if name:
            listed[name] = digest
    return listed


def parse_preconditioner(value):
    """The preconditioner configuration of a run: None or "" is the default block Jacobi; a string is JSON or a
    bare method name."""
    if value in (None, ""):
        return dict(DEFAULT_PRECONDITIONER)
    parsed = (
        (json.loads(value) if value.strip()[:1] in ("{", '"') else value.strip()) if isinstance(value, str) else value
    )
    if isinstance(parsed, str):
        parsed = {"method": parsed}
    if not isinstance(parsed, dict) or "method" not in parsed:
        raise ValueError(f"Preconditioner {value!r} is not a method name or an object with a method")
    return parsed


def identity_problems(manifest):
    """Why the start and end identities of a run do not bind it, as (label, detail) pairs."""
    start, end = manifest.get("identity_start"), manifest.get("identity_end")
    if not isinstance(start, dict):
        return [("MISSING_START_IDENTITY", "the manifest records no identity_start")]
    if not isinstance(end, dict):
        return [("MISSING_END_IDENTITY", "the manifest records no identity_end (the run did not finish its record)")]
    problems = []
    if not (
        start.get("clean") is True and manifest.get("git_status") == "" and not manifest.get("untracked_files_sha256")
    ):
        problems.append(("DIRTY_SOURCE", f"tree status {manifest.get('git_status')!r} at the start"))
    if end.get("clean") is not True:
        problems.append(("DIRTY_SOURCE", f"tree not clean at the end: {end.get('error') or 'git status'}"))
    changed = [k for k in ("source_sha", "tree", "code_sha256", "inputs") if start.get(k) != end.get(k)]
    if changed or manifest.get("source_files_changed_during_run"):
        problems.append(
            ("SOURCE_CHANGED", f"{changed or manifest.get('source_files_changed_during_run')} changed during the run")
        )
    if start.get("source_sha") != manifest.get("source_sha"):
        problems.append(("SOURCE_CHANGED", "identity_start names another commit than the manifest"))
    return problems


def newton_from_source(manifest):
    """The runner's newton import (``environment.newton``) is the recorded source tree's newton/__init__.py."""
    imported = (manifest.get("environment") or {}).get("newton")
    source = manifest.get("source")
    if not imported or not source:
        return False
    return Path(imported).resolve() == (Path(source) / "newton/__init__.py").resolve()


def binding_problems(run, gates_path, gates):
    """Every binding problem of one run as (label, detail) pairs, in the order of plan section 5."""
    manifest = run.manifest
    source, sha = manifest.get("source"), manifest.get("source_sha")
    arguments = manifest.get("arguments") or {}
    problems = list(identity_problems(manifest))
    if not newton_from_source(manifest):
        problems.append(("FOREIGN_NEWTON", f"newton {manifest.get('environment', {}).get('newton')} not from {source}"))
    if set(arguments) != ARGUMENTS:
        extra, missing = sorted(set(arguments) - ARGUMENTS), sorted(ARGUMENTS - set(arguments))
        problems.append(("UNRECORDED_FLAG", f"arguments not understood {extra}, not recorded {missing}"))
    # Recipe: the recorded content and hash equal the file at the run's commit.
    recipe_path = manifest.get("recipe_path")
    recipe_bytes = committed_bytes(source, sha, recipe_path) if source and sha and recipe_path else None
    if (
        recipe_bytes is None
        or _sha256_bytes(recipe_bytes) != manifest.get("recipe_sha256")
        or json.loads(recipe_bytes) != manifest.get("recipe")
    ):
        problems.append(("MODIFIED_RECIPE", f"recipe {recipe_path} differs from the file at {sha}"))
    if arguments.get("scene") == "B":
        # The runner's case spec is the recipe case plus the pinned mesh path and hash.
        recipe_case = dict(((manifest.get("recipe") or {}).get("cases") or {}).get(arguments.get("case")) or {})
        if "mesh" in recipe_case:
            mesh = ((manifest.get("recipe") or {}).get("meshes") or {}).get(recipe_case["mesh"]) or {}
            recipe_case.update(mesh_path=mesh.get("path"), mesh_sha256=mesh.get("sha256"))
        if not recipe_case or manifest.get("case_spec") != recipe_case:
            problems.append(("MODIFIED_RECIPE", f"case spec of {arguments.get('case')} differs from the recipe case"))
    # Gates: the judge's gates file is a committed file of the run's tree, byte for byte.
    relative = repository_path(source, gates_path) if source else None
    gates_bytes = committed_bytes(source, sha, relative) if relative else None
    if gates_bytes is None or gates_bytes != Path(gates_path).read_bytes():
        problems.append(("MODIFIED_GATES", f"gates {gates_path} differ from the file at {sha}"))
    # Preconditioner and its method file. The run's preconditioner is the option the runner recorded (every runner
    # records it; since the solver option it is the normalized option, every parameter with its default). The
    # requested parameters, the method file and the solver report must agree with it.
    try:
        requested = parse_preconditioner(arguments.get("preconditioner"))
        recorded = manifest.get("preconditioner")
        if recorded is None:
            raise ValueError("the manifest records no preconditioner")
        preconditioner = parse_preconditioner(recorded)
    except ValueError as error:
        problems.append(("PRECONDITIONER_MISMATCH", str(error)))
        preconditioner = None
    if preconditioner is not None and any(preconditioner.get(k, object()) != v for k, v in requested.items()):
        problems.append(
            ("PRECONDITIONER_MISMATCH", f"recorded preconditioner {preconditioner} is not the requested {requested}")
        )
    method_path = manifest.get("method_path")
    if preconditioner is not None and preconditioner != DEFAULT_PRECONDITIONER:
        method = manifest.get("method")
        method_bytes = committed_bytes(source, sha, method_path) if method_path else None
        if method_bytes is None or method is None:
            problems.append(("MISSING_METHOD", f"preconditioner {preconditioner} without a committed method file"))
        elif _sha256_bytes(method_bytes) != manifest.get("method_sha256") or json.loads(method_bytes) != method:
            problems.append(("MODIFIED_METHOD", f"method {method_path} differs from the file at {sha}"))
        elif method.get("preconditioner") != preconditioner:
            problems.append(
                ("PRECONDITIONER_MISMATCH", f"run {preconditioner} differs from method {method.get('preconditioner')}")
            )
    if preconditioner is not None:
        reported = manifest.get("solver_preconditioner")
        # Only a solver without the option (a tree without preconditioner_api.py) reports none, and it ran the default.
        has_option = bool(source and sha) and committed_bytes(source, sha, PRECONDITIONER_API) is not None
        if reported is None and (has_option or preconditioner != DEFAULT_PRECONDITIONER):
            problems.append(("PRECONDITIONER_MISMATCH", f"the solver reports no preconditioner for {preconditioner}"))
        elif reported is not None and parse_preconditioner(reported) != preconditioner:
            problems.append(("PRECONDITIONER_MISMATCH", "the solver reports another preconditioner than requested"))
    # Asset: the hash listed at the run's commit, the recipe pin and the file read at both ends agree.
    asset = manifest.get("asset")
    recipe = manifest.get("recipe") or {}
    if arguments.get("scene") in ("E2", "E2-ref") or asset is not None:
        listed = listed_assets(source, sha) if source and sha else None
        if arguments.get("scene") == "B":
            case = (recipe.get("cases") or {}).get(arguments.get("case")) or {}
            pinned = ((recipe.get("meshes") or {}).get(case.get("mesh")) or {}).get("sha256")
        else:
            pinned = ((recipe.get("meshes") or {}).get(arguments.get("mesh")) or {}).get("sha256")
        if (
            not isinstance(asset, dict)
            or listed is None
            or listed.get(asset.get("path")) is None
            or len({listed.get(asset.get("path")), asset.get("sha256"), asset.get("sha256_end"), pinned}) != 1
            or asset.get("provenance_sha256") is None
            or listed.get(asset.get("provenance")) != asset.get("provenance_sha256")
        ):
            problems.append(("ASSET_MISMATCH", f"asset {asset} differs from files.sha256 at {sha} or the recipe"))
    # Material: recipe, solver material model and Model tet materials agree (B cases may vary per tet).
    if arguments.get("scene") in ("E1", "E2", "E2-ref") and run.topology is not None:
        try:
            model, mu, lam = recipe_material(recipe)
        except (KeyError, TypeError, ValueError) as error:
            problems.append(("MATERIAL_MISMATCH", f"recipe material unreadable: {error}"))
        else:
            topology = run.topology
            if (
                manifest.get("solver_material_model") != model
                or not np.allclose(topology["tet_mu"], mu, rtol=1e-6, atol=0)
                or not np.allclose(topology["tet_lambda"], lam, rtol=1e-6, atol=1e-6)
                or not np.isclose(float(topology["density"][0]), float(recipe["material"]["density_kg_m3"]))
                or not np.isclose(float(topology["dt"][0]), float(recipe["dt_s"]))
            ):
                problems.append(("MATERIAL_MISMATCH", f"Model materials differ from the recipe {model} {mu} {lam}"))
    if run.topology is not None:
        problems += mass_problems(run.topology)
        rest = np.asarray(run.topology["rest_positions"], dtype=float)
        tets = np.asarray(run.topology["tet_indices"], dtype=np.int64)
        dm = np.stack([rest[tets[:, k]] - rest[tets[:, 0]] for k in (1, 2, 3)], axis=-1)
        if not np.allclose(np.linalg.inv(dm), run.topology["tet_poses"], rtol=1e-4, atol=1e-6 * np.abs(dm).max()):
            problems.append(("MATERIAL_MISMATCH", "recorded rest positions do not give the Model tet poses"))
    if manifest.get("solver_precision") != arguments.get("precision") or str(manifest.get("device")) != str(
        arguments.get("device")
    ):
        problems.append(("CONFIGURATION_MISMATCH", "the solver precision or device differs from the arguments"))
    return problems, preconditioner


def mass_problems(topology):
    """The solver's consistent-mass coefficients are rho V / 20 of the recorded density and rest volumes, and the
    Model's free-vertex masses are their row sums."""
    if "tet_mass_coefficients" not in topology:
        return [("MATERIAL_MISMATCH", "the record has no tet_mass_coefficients (the solver's rho V / 20 per tet)")]
    try:
        mech = Mechanics(topology, "kim_stable_no_log")
    except (KeyError, ValueError, np.linalg.LinAlgError) as error:
        return [("MATERIAL_MISMATCH", f"rest data unreadable: {error}")]
    expected = mech.density * mech.volume / 20
    if not np.allclose(topology["tet_mass_coefficients"], expected, rtol=1e-5, atol=0):
        return [("MATERIAL_MISMATCH", f"the solver's mass coefficients differ from density {mech.density}")]
    free = ~np.asarray(topology["fixed"], dtype=bool)
    if not np.allclose(np.asarray(topology["particle_mass"], float)[free], mech.row_mass()[free], rtol=1e-5, atol=0):
        return [("MATERIAL_MISMATCH", "free-vertex particle masses are not the consistent-mass row sums")]
    return []


def record_problems(run):
    """Integrity of the record: one row per request, published rows 1..N, every frame of the stride."""
    summary, rows, manifest = run.summary, run.steps, run.manifest
    published, attempted = summary.get("published_steps"), summary.get("attempted_requests")
    if published is None or attempted is None:
        return ["summary records no published_steps or attempted_requests"]
    problems = []
    if len(rows) != attempted:
        problems.append(f"{len(rows)} step rows for {attempted} attempted requests")
    hard = sum(1 for r in rows if r.get("publication_status") == "HARD_FAILURE")
    if hard != (summary.get("publication_counts") or {}).get("HARD_FAILURE"):
        problems.append(f"{hard} HARD_FAILURE step rows, the summary counts {summary.get('publication_counts')}")
    steps = [r.get("step") for r in rows if r.get("publication_status") in ("CONVERGED", "STOPPED_ACCEPTED")]
    if steps != list(range(1, published + 1)):
        problems.append(f"published step rows {steps[:5]}... ({len(steps)}) are not steps 1..{published}")
    if run.topology is None or run.frames is None:
        problems.append("the record has no topology or no frames")
    else:
        recipe = manifest.get("recipe") or {}
        stride = int(manifest.get("frame_stride") or 1)
        if (manifest.get("arguments") or {}).get("scene") in ("E1", "E2", "E2-ref") and stride != 1:
            problems.append(f"frame stride {stride}: E1 and E2 gates need every published frame")
        expected = frame_steps(recipe, published, stride)
        if run.frames["step"].tolist() != expected:
            problems.append(f"recorded frame steps differ from the stride's {len(expected)} frames")
        if not (np.isfinite(run.frames["x"]).all() and np.isfinite(run.frames["v"]).all()):
            problems.append("a recorded frame has non-finite positions or velocities")
    return problems + seed_problems(run)


def seed_problems(run):
    """The seed record agrees with itself: the seed policy, each solved row's mask and the summary's shortened steps.

    A record made before the runner reported seeds (manifest schema 1) has neither the summary list nor row masks;
    a schema 2 record always has the summary list."""
    summary, rows = run.summary, run.steps
    policy = run.manifest.get("solver_tet_initial_guess")
    masked = [r for r in rows if "seed_rejections" in r]
    if "seed_shortened_steps" not in summary:
        if masked:
            return [f"{len(masked)} rows record seed masks, the summary lists no shortened steps"]
        version = run.manifest.get("schema_version")
        return [f"a schema {version} record has no seed record"] if version != 1 else []
    listed = summary["seed_shortened_steps"]
    if listed is None:
        if policy == "feasible_velocity":
            return ["a feasible_velocity run records no shortened steps"]
        return [f"seed policy {policy!r} records {len(masked)} seed masks"] if masked else []
    if not isinstance(listed, list):
        return [f"the summary's shortened seed steps are {type(listed).__name__}, not a list"]
    if policy != "feasible_velocity":
        return [f"seed policy {policy!r} lists shortened steps {listed[:5]}"]
    problems = []
    unmasked = [r.get("step") for r in rows if "nonlinear_iterations" in r and "seed_rejections" not in r]
    if unmasked:
        problems.append(f"solved steps {unmasked[:5]} have no seed mask")
    invalid = [
        r.get("step") for r in masked if type(r["seed_rejections"]) is not int or not 0 <= r["seed_rejections"] <= 15
    ]
    if invalid:
        problems.append(f"steps {invalid[:5]} record a seed mask outside 0..15")
        return problems
    shortened = [r.get("step") for r in masked if r["seed_rejections"] & 1]
    if listed != shortened:
        problems.append(f"the summary lists shortened steps {listed[:5]}, the row masks {shortened[:5]}")
    return problems


def planned_steps(run):
    """Steps the recipe plans for this run: the phases of E1 and E2, the case steps of B."""
    manifest = run.manifest
    if (manifest.get("arguments") or {}).get("scene") == "B":
        return int((manifest.get("case_spec") or {}).get("steps") or 0)
    return sum(last - first + 1 for _name, first, last, _phase in phase_windows(manifest.get("recipe") or {}))


def acceptance_problems(run, preconditioner):
    """Why a run is outside the acceptance configuration (FP32 CUDA production graphs replayed)."""
    arguments = run.manifest.get("arguments") or {}
    reasons = []
    if arguments.get("precision") != "fp32":
        reasons.append(f"precision {arguments.get('precision')}")
    if not str(arguments.get("device", "")).startswith("cuda"):
        reasons.append(f"device {arguments.get('device')}")
    if arguments.get("pcg_mode") != "production":
        reasons.append(f"pcg mode {arguments.get('pcg_mode')}")
    if not arguments.get("graph"):
        reasons.append("eager (no CUDA graphs)")
    elif not graph_replay_growth(run.steps)[0]:
        reasons.append("the step rows show no growing replays of captured graphs")
    if arguments.get("timing"):
        reasons.append("instrumented timing")
    if arguments.get("max_steps") is not None:
        reasons.append("--max-steps window")
    if arguments.get("target") != "recipe":
        reasons.append(f"negative-control target {arguments.get('target')!r}")
    return reasons


# ---- evaluation -----------------------------------------------------------------------------


def _gate(passed, value, limit, *, bound="max", **extra):
    """A gate result; ``bound`` says whether ``limit`` is the largest (``max``) or smallest (``min``) value passing,
    or is None for a gate without a scalar value."""
    if bound not in ("max", "min", None):
        raise ValueError(f"gate bound must be 'max', 'min' or None, got {bound!r}")
    return {"pass": bool(passed), "value": value, "limit": limit, "bound": bound, **extra}


def _worse(gate, previous):
    """Whether per-run ``gate`` is worse than ``previous``: a failure first, else the smaller margin to its bound.

    A NaN value counts as worse than any number."""
    if gate["pass"] != previous["pass"]:
        return not gate["pass"]
    if gate["bound"] is None:
        raise ValueError(f"gate {gate} has no bound to compare runs by")
    value, other = float(gate["value"]), float(previous["value"])
    if math.isnan(value) or math.isnan(other):
        return math.isnan(value) and not math.isnan(other)
    return value < other if gate["bound"] == "min" else value > other


def _phase_frames(run, recipe, names):
    """Indices of the frames inside each named phase, including the frame that starts it."""
    steps = run.frames["step"]
    selected = {}
    windows = phase_windows(recipe)
    unknown = sorted(set(names) - {"all"} - {name for name, *_ in windows})
    if unknown:
        raise ValueError(f"phases {unknown} are not phases of the recipe {[name for name, *_ in windows]}")
    for name, first, last, _phase in windows:
        if names == ["all"] or name in names:
            selected[name] = np.flatnonzero((steps >= first - 1) & (steps <= last))
    return selected


def energy_check(mech, run, recipe, gates_energy, phases):
    """Largest frame-to-frame rise and net change of E = kinetic + elastic + gravity in the listed phases."""
    gravity = np.asarray(run.topology["gravity"], dtype=float)
    mass = mech.row_mass()
    x, v = run.frames["x"], run.frames["v"]
    elastic = np.array([mech.elastic(xi) for xi in x])
    kinetic = np.array([mech.kinetic(vi) for vi in v])
    potential = -(x @ gravity) @ mass
    total = elastic + kinetic + potential
    worst = {"rise_over_allowance": -math.inf}
    report = {}
    for name, rows in _phase_frames(run, recipe, phases).items():
        if len(rows) < 2:
            report[name] = not_available("fewer than two frames in the phase")
            worst["rise_over_allowance"] = math.inf
            continue
        allowance = max(
            float(gates_energy["frame_increment_abs_J"]),
            float(gates_energy["frame_increment_rel"]) * abs(total[rows[0]] - potential[rows[0]]),
        )
        rise = float(np.max(np.diff(total[rows]), initial=0.0))
        net = float(total[rows[-1]] - total[rows[0]])
        ratio = max(rise, net) / allowance
        report[name] = {"max_rise_J": rise, "net_change_J": net, "allowance_J": allowance, "ratio": ratio}
        worst["rise_over_allowance"] = max(worst["rise_over_allowance"], ratio)
    series = {"energy_total": total, "energy_elastic": elastic, "energy_kinetic": kinetic}
    return report, worst["rise_over_allowance"], series


def self_intersection_check(run, every=1):
    """Most strictly intersecting triangle pairs in any recorded frame (FP64), with the frame and the count."""
    rest = np.asarray(run.topology["rest_positions"], dtype=float)
    triangles = boundary_triangles(run.topology["tet_indices"], rest)
    counts = []
    for xi in run.frames["x"][::every]:
        a, _b = self_intersections(triangles, xi)
        counts.append(len(a))
    counts = np.asarray(counts)
    worst = int(np.argmax(counts)) if len(counts) else 0
    return {
        "triangles": len(triangles),
        "max_pairs": int(counts.max(initial=0)),
        "frames_with_pairs": int(np.count_nonzero(counts)),
        "worst_step": int(run.frames["step"][::every][worst]) if len(counts) else None,
    }


def hand_tracking(run, recipe, constant=None):
    """Largest distance [m] of the hand vertices from their scheduled positions over the recorded frames.

    Each hand set moves rigidly along x by (span_factor - 1) x the rest half span (outward); ``constant``
    holds the span factor fixed (the E2-ref run keeps the hands at rest)."""
    topology = run.topology
    if "left" not in topology or "right" not in topology:
        raise ValueError("the record has no hand sets (topology left/right)")
    rest = np.asarray(topology["rest_positions"], dtype=float)
    left, right = np.asarray(topology["left"], bool), np.asarray(topology["right"], bool)
    if (
        not (left.any() and right.any())
        or (left & right).any()
        or not np.asarray(topology["fixed"], bool)[left | right].all()
    ):
        raise ValueError("the hand sets are empty, overlap or are not fixed vertices")
    half = 0.5 * (rest[:, 0].max() - rest[:, 0].min())
    worst = 0.0
    for step, x in zip(run.frames["step"], run.frames["x"], strict=True):
        factor = constant if constant is not None else scheduled_value(recipe, "span_factor", int(step), initial=1.0)
        expected = rest.copy()
        expected[left, 0] -= (factor - 1) * half
        expected[right, 0] += (factor - 1) * half
        hands = left | right
        worst = max(worst, float(np.linalg.norm(x[hands] - expected[hands], axis=1).max()))
    return worst


def twist_frame(mech, run, frame, size, span):
    """Section angles, tip angle, mid-span twist rate and both end torques of one frame of a beam run."""
    rest = np.asarray(run.topology["rest_positions"], dtype=float)
    center = (0.5 * size[1], 0.5 * size[2])
    x = run.frames["x"][frame]
    xs, theta = section_angles(rest, x, center)
    force = mech.forces(x)
    tol = 1e-6 * size[0]
    root = np.flatnonzero(rest[:, 0] < tol)
    tip = np.flatnonzero(rest[:, 0] > size[0] - tol)
    return {
        "tip_angle": float(theta[-1] - theta[0]),
        "twist_rate_mid": twist_rate(xs, theta, size[0], span),
        "twist_rate_mean": float((theta[-1] - theta[0]) / size[0]),
        "torque_tip": axis_torque(x, force, tip, center),
        "torque_root": axis_torque(x, force, root, center),
    }


def inertial_torque(mech, x, x_previous, v_previous, dt, free, center, gravity=(0.0, 0.0, 0.0)):
    """Torque [N m] about the beam axis of the free rows' inertia and gravity terms of an implicit Euler step.

    The solver's free-row residual is M (x - x_previous - dt v_previous) / dt^2 - M g - f_int with the P1
    consistent mass coupling every vertex of a tet, clamped ones included (``tet_assembly``). At a converged
    step the torque of f_int on the free vertices is therefore sum_free r x (M a - M g); rotation invariance
    of the elastic energy makes it -(T_0 + T_L), the torque of the clamp vertices' elastic forces."""
    accel = (np.asarray(x) - np.asarray(x_previous) - dt * np.asarray(v_previous)) / (dt * dt)
    rate = mech.mass_times(accel) - mech.row_mass()[:, None] * np.asarray(gravity, dtype=float)
    return axis_torque(x, -rate, free, center)


def beam_geometry_problems(run, size):
    """The recorded rest shape is the recipe beam [0, L] x [0, b] x [0, c] with both end faces fixed."""
    rest = np.asarray(run.topology["rest_positions"], dtype=float)
    fixed = np.asarray(run.topology["fixed"], dtype=bool)
    problems = []
    if not (np.allclose(rest.min(axis=0), 0.0, atol=1e-6) and np.allclose(rest.max(axis=0), size, rtol=1e-6)):
        problems.append(f"rest bounds {rest.min(axis=0)}..{rest.max(axis=0)} differ from the beam {size}")
    tol = 1e-6 * size[0]
    if not np.array_equal(fixed, (rest[:, 0] < tol) | (rest[:, 0] > size[0] - tol)):
        problems.append("the fixed vertices are not exactly the two end faces")
    return problems


def evaluate_run(run, gates, scene):
    """Per-run gates of an E1, E2 or B run: (gates, diagnostics, missing, series)."""
    manifest, summary = run.manifest, run.summary
    recipe = manifest.get("recipe") or {}
    result, diagnostics, missing, series = {}, {}, {}, {}
    counts = summary.get("publication_counts") or {}
    hard = counts.get("HARD_FAILURE")
    limit = gates.get("hard_failure_max")
    if hard is None or limit is None:
        missing["hard_failures"] = "no HARD_FAILURE count or no hard_failure_max"
    else:
        result["hard_failures"] = _gate(hard <= limit, hard, limit)
    diagnostics["publication_counts"] = counts
    diagnostics["stopped_steps"] = summary.get("stopped_steps")
    diagnostics["seed"] = {
        "policy": manifest.get("solver_tet_initial_guess"),
        # None for another policy; absent from records made before the runner reported it.
        "shortened_steps": summary.get("seed_shortened_steps", "not recorded"),
    }
    diagnostics["counters"] = summary.get("counters")
    if run.topology is None or run.frames is None:
        return result, diagnostics, {**missing, "record": "no topology or frames"}, series
    model = manifest.get("solver_material_model")
    if model not in MATERIAL_MODELS:
        return result, diagnostics, {**missing, "material": f"unknown solver material model {model!r}"}, series
    mech = Mechanics(run.topology, model)
    det = float(min(mech.det_f(xi).min() for xi in run.frames["x"]))
    if "min_det_f" in gates:
        result["min_det_f"] = _gate(
            det >= float(gates["min_det_f"]["min"]), det, gates["min_det_f"]["min"], bound="min"
        )
    else:
        missing["min_det_f"] = "the gates file has no min_det_f"
    if "self_intersection" in gates:
        try:
            found = self_intersection_check(run)
        except ValueError as error:
            missing["self_intersection"] = str(error)
        else:
            diagnostics["self_intersection"] = found
            limit = int(gates["self_intersection"]["max"])
            result["self_intersection"] = _gate(found["max_pairs"] <= limit, found["max_pairs"], limit)
    else:
        missing["self_intersection"] = "the gates file has no self_intersection"
    energy = gates.get("energy")
    phases = ((energy or {}).get("phases") or {}).get(scene)
    if energy is None or phases is None:
        missing["energy"] = f"the gates file lists no energy phases for {scene}"
    else:
        try:
            report, ratio, series = energy_check(mech, run, recipe if scene != "B" else _b_recipe(run), energy, phases)
        except (KeyError, ValueError) as error:
            missing["energy"] = f"{type(error).__name__}: {error}"
        else:
            diagnostics["energy"] = report
            result["energy"] = _gate(ratio <= 1.0, ratio, 1.0, unit="max rise or net change over allowance")
    if scene == "E2":
        spec = gates.get("hand_tracking")
        if spec is None:
            missing["hand_tracking"] = "the gates file has no hand_tracking"
        else:
            try:
                fraction = hand_tracking(run, recipe) / float(recipe["height_m"])
            except (KeyError, ValueError) as error:
                missing["hand_tracking"] = str(error)
            else:
                limit = float(spec["max_height_fraction"])
                result["hand_tracking"] = _gate(fraction <= limit, fraction, limit)
    beam = _beam_size(run, scene)
    if beam is not None and scene in ("E1", "B"):
        problems = beam_geometry_problems(run, beam)
        if problems:
            missing["twist"] = "; ".join(problems)
        else:
            _beam_checks(mech, run, recipe, gates, scene, beam, result, diagnostics, missing, series)
    return result, diagnostics, missing, series


def _b_recipe(run):
    """A B case runs as one static-target phase named ``hold``."""
    case = (run.manifest.get("case_spec") or {}).get("steps")
    return {"phases": [{"name": "hold", "steps": int(case or run.summary.get("published_steps") or 1)}]}


def _beam_size(run, scene):
    if scene == "E1":
        return tuple(float(v) for v in (run.manifest.get("recipe") or {}).get("size_m", ()))
    spec = run.manifest.get("case_spec") or {}
    if spec.get("builder") == "twisting_beam":
        return tuple(float(v) for v in spec.get("size_m", (0.5, 0.05, 0.05)))
    return None


def _beam_checks(mech, run, recipe, gates, scene, size, result, diagnostics, missing, series):
    """Twist tracking and reaction balance of a beam run (E1 gates; B diagnostics)."""
    steps = run.frames["step"]
    span = (gates.get("saint_venant") or {}).get("mid_span", (0.25, 0.75))
    frames = [twist_frame(mech, run, i, size, span) for i in range(len(steps))]
    series.update(
        {
            "tip_angle": np.array([f["tip_angle"] for f in frames]),
            "twist_rate_mid": np.array([f["twist_rate_mid"] for f in frames]),
            "torque_tip": np.array([f["torque_tip"] for f in frames]),
            "torque_root": np.array([f["torque_root"] for f in frames]),
        }
    )
    if scene == "B":
        angle = float((run.manifest.get("case_spec") or {}).get("angle_rad", 0.0))
        target = np.full(len(steps), angle)
    else:
        target = np.array([scheduled_value(recipe, "end_angle_rad", int(s)) for s in steps])
    error = float(np.max(np.abs(series["tip_angle"] - target)))
    tracking = gates.get("twist_tracking")
    if tracking is None:
        missing["twist_tracking"] = "the gates file has no twist_tracking"
    else:
        result["twist_tracking"] = _gate(error <= float(tracking["max_abs_rad"]), error, tracking["max_abs_rad"])
    balance = gates.get("reaction_balance")
    if balance is None:
        missing["reaction_balance"] = "the gates file has no reaction_balance"
        return
    names = balance["phases"] if scene == "E1" else ["all"]
    try:
        windows = _phase_frames(run, recipe if scene == "E1" else _b_recipe(run), names)
    except ValueError as error:
        missing["reaction_balance"] = str(error)
        return
    rows = sorted(set(itertools.chain.from_iterable(windows.values())))
    # A solved frame whose previous step is recorded (the initial frame is not a solved state).
    previous = {int(s): i for i, s in enumerate(steps)}
    rows = [r for r in rows if steps[r] > 0 and int(steps[r]) - 1 in previous]
    if not rows:
        missing["reaction_balance"] = f"no solved frames with a recorded previous step in the phases {names}"
        return
    dt = float(run.topology["dt"][0])
    free = np.flatnonzero(~np.asarray(run.topology["fixed"], dtype=bool))
    center = (0.5 * size[1], 0.5 * size[2])
    inertial = np.array(
        [
            inertial_torque(
                mech,
                run.frames["x"][r],
                run.frames["x"][previous[int(steps[r]) - 1]],
                run.frames["v"][previous[int(steps[r]) - 1]],
                dt,
                free,
                center,
                run.topology["gravity"],
            )
            for r in rows
        ]
    )
    tip, root = series["torque_tip"][rows], series["torque_root"][rows]
    ratio = np.abs(tip + root - inertial) / np.maximum(np.abs(tip), float(balance["absolute_floor_n_m"]))
    worst = int(np.argmax(ratio))
    diagnostics["reaction_balance"] = {
        "worst_step": int(steps[rows[worst]]),
        "torque_tip_n_m": float(tip[worst]),
        "torque_root_n_m": float(root[worst]),
        "inertial_torque_n_m": float(inertial[worst]),
        "largest_inertial_torque_n_m": float(np.abs(inertial).max()),
    }
    result["reaction_balance"] = _gate(
        ratio.max() <= float(balance["relative_max"]), float(ratio.max()), balance["relative_max"]
    )


def saint_venant(runs, mechs, gates):
    """Torsional stiffness T_L / theta'_mid of the three E1 meshes against G J, and the shear-modulus controls."""
    sv = gates["saint_venant"]
    recipe = runs[0].manifest["recipe"]
    size = tuple(float(v) for v in recipe["size_m"])
    _model, mu, _lam = recipe_material(recipe)
    windows = {name: last for name, _first, last, _phase in phase_windows(recipe)}
    step = windows[sv["phase"]]
    rows = []
    for run, mech in zip(runs, mechs, strict=True):
        index = np.flatnonzero(run.frames["step"] == step)
        if not len(index):
            raise ValueError(f"run {run.directory} has no frame at the end of phase {sv['phase']} (step {step})")
        frame = twist_frame(mech, run, int(index[0]), size, sv["mid_span"])
        rows.append(
            {
                "cells": run.manifest["arguments"]["cells"],
                "step": step,
                **frame,
                "stiffness_n_m2": frame["torque_tip"] / frame["twist_rate_mid"],
            }
        )
    j = torsion_constant(size[1], size[2])
    limit, order = float(sv["extrapolated_relative_error"]), float(sv["minimum_observed_order"])
    values = [r["stiffness_n_m2"] for r in rows]
    main = extrapolate(values, mu * j, order, limit)
    mean_rate = extrapolate([r["torque_tip"] / r["twist_rate_mean"] for r in rows], mu * j, order, limit)
    controls = {
        str(scale): extrapolate(values, scale * mu * j, order, limit)["extrapolated_pass"]
        for scale in sv.get("shear_modulus_controls") or []
    }
    return {
        "rows": rows,
        "torsion_constant_m4": j,
        "shear_modulus_pa": mu,
        "mid_span": main,
        "mean_rate_diagnostic": mean_rate,
        "shear_modulus_controls_pass": controls,
    }


def recovery(run, reference, gates):
    """Largest vertex distance [m] from the reference settle run at the end of the recovery phase."""
    spec = gates["recovery"]
    recipe = run.manifest["recipe"]
    windows = {name: last for name, _first, last, _phase in phase_windows(recipe)}
    step = windows[spec["phase"]]
    a = np.flatnonzero(run.frames["step"] == step)
    b = np.flatnonzero(reference.frames["step"] == step)
    if not len(a) or not len(b):
        raise ValueError(f"no frame at step {step} (end of {spec['phase']}) in the run or its reference")
    distance = np.linalg.norm(run.frames["x"][a[0]] - reference.frames["x"][b[0]], axis=1)
    height = float(recipe["height_m"])
    return {
        "step": step,
        "max_distance_m": float(distance.max()),
        "height_m": height,
        "fraction": float(distance.max() / height),
        "worst_vertex": int(np.argmax(distance)),
    }


def same_configuration(runs, keys=("precision", "device", "graph", "pcg_mode", "preconditioner", "recipe")):
    """The runs share source, recipe and method bytes and configuration (they differ only in cells or mesh)."""
    first = runs[0].manifest
    for run in runs[1:]:
        m = run.manifest
        if m.get("source_sha") != first.get("source_sha") or m.get("recipe_sha256") != first.get("recipe_sha256"):
            return f"{run.directory} has another source or recipe than {runs[0].directory}"
        if m.get("method_sha256") != first.get("method_sha256"):
            return f"{run.directory} has another method file than {runs[0].directory}"
        for key in keys:
            if m["arguments"].get(key) != first["arguments"].get(key):
                return f"{run.directory} differs in {key}"
    return None


def evaluator_identity():
    """Hashes of the judge and the modules it imports, its commit and tree status, and its newton import."""
    here = Path(__file__).resolve().parent
    files = [
        Path(__file__).resolve(),
        here / "tet_contact_criteria.py",
        here / "tet_contact_oracle.py",
        here / "cloth_contact_run.py",
    ]
    root = files[0].parents[2]
    status = _git(root, "status", "--porcelain", "--", *(str(p) for p in files))
    head = _git(root, "rev-parse", "HEAD")
    return {
        "file": str(files[0]),
        "sha256": _sha256(files[0]),
        "inputs_sha256": {path.name: _sha256(path) for path in files[1:]},
        "source_sha": None if head is None else head.strip(),
        "file_status": None if status is None else status.strip(),
        "newton": str(Path(importlib.import_module("newton").__file__).resolve()),
    }


def check_gates(gates):
    """Raise ValueError naming every gates-file field the judge does not understand."""
    unknown = [key for key in gates if key not in GATE_FIELDS]
    for key, fields in GATE_FIELDS.items():
        if fields is not None and isinstance(gates.get(key), dict):
            unknown += [f"{key}.{field}" for field in gates[key] if field not in fields]
    if unknown:
        raise ValueError(f"Gates file has fields the judge does not understand: {unknown}")
    # A waiver may replace only a required control that a variant recipe has to produce (plan section 2).
    required = gates.get("required_controls") or {}
    for scene, waivable in (gates.get("waivable_controls") or {}).items():
        allowed = set(required.get(scene) or []) - TARGET_CONTROLS
        if not set(waivable or []) <= allowed:
            raise ValueError(
                f"waivable_controls.{scene} lists {sorted(set(waivable) - allowed)}: only required controls other "
                f"than {sorted(TARGET_CONTROLS)} may be waived"
            )


def reference_problems(reference, run, gates_path, gates):
    """Why ``reference`` is not the E2-ref settle run of ``run``: scene, mesh, configuration, binding, record and
    hands held at rest."""
    problems = []
    if reference.manifest.get("arguments", {}).get("scene") != "E2-ref":
        problems.append(("WRONG_SCENE", f"{reference.directory} is not an E2-ref run"))
    if reference.manifest["arguments"].get("mesh") != run.manifest["arguments"].get("mesh"):
        problems.append(("MIXED_RUNS", f"{reference.directory} uses another mesh"))
    mismatch = same_configuration([run, reference])
    if mismatch:
        problems.append(("MIXED_RUNS", mismatch))
    problems += binding_problems(reference, gates_path, gates)[0]
    problems += [("BROKEN_RECORD", p) for p in record_problems(reference)]
    if reference.frames is not None and reference.topology is not None and "hand_tracking" in gates:
        try:
            fraction = hand_tracking(reference, reference.manifest["recipe"], constant=1.0) / float(
                reference.manifest["recipe"]["height_m"]
            )
        except (KeyError, ValueError) as error:
            problems.append(("REFERENCE_NOT_AT_REST", f"{reference.directory}: {error}"))
        else:
            if fraction > float(gates["hand_tracking"]["max_height_fraction"]):
                problems.append(("REFERENCE_NOT_AT_REST", f"{reference.directory} hands move ({fraction:.3g} H)"))
    return problems


# Controls of these gates rerun the tested recipe with ``--target static``; controls of any other gate run a variant
# recipe (over-twist, hands not returned) with their own reference run. A variant differs from the tested recipe only
# in these fields: body, mesh pins, material, dt, gravity, stride and solver settings stay the same.
TARGET_CONTROLS = frozenset({"twist_tracking", "hand_tracking"})
VARIANT_FIELDS = frozenset({"phases", "status", "description"})


def _control_binding(manifest, tested, gate):
    """Why a control run does not test ``gate`` of the tested run (an empty list when it does)."""
    arguments = manifest.get("arguments") or {}
    problems = []
    if gate in TARGET_CONTROLS:
        if arguments.get("target") != "static":
            problems.append(f"a {gate} control runs --target static, not {arguments.get('target')!r}")
        if manifest.get("recipe_sha256") != tested.manifest.get("recipe_sha256"):
            problems.append(f"a {gate} control reruns the tested recipe")
        return problems
    if arguments.get("target") != "recipe":
        problems.append(f"a {gate} control runs a variant recipe with --target recipe")
    if manifest.get("recipe_sha256") == tested.manifest.get("recipe_sha256"):
        problems.append(f"a {gate} control runs a variant recipe, not the tested one")
    variant, recipe = manifest.get("recipe") or {}, tested.manifest.get("recipe") or {}
    differing = sorted(
        key for key in (set(variant) | set(recipe)) - VARIANT_FIELDS if variant.get(key) != recipe.get(key)
    )
    if differing:
        problems.append(
            f"the {gate} control's recipe differs from the tested one outside {sorted(VARIANT_FIELDS)}: {differing}"
        )
    return problems


def judge_controls(controls, tested_runs, gates_path, gates, scene):
    """Judge each negative control against the tested run of the same cells (E1) or mesh (E2): the same scene and
    configuration, the same commit or a recorded reason, a bound record (and bound reference) of a complete run (every
    planned step published, no hard failure), the target or variant recipe its gate needs (``TARGET_CONTROLS``), its
    gate failing. An entry ``{"gate", "waived"}`` records why a
    control could not be produced instead; only the gates file's ``waivable_controls`` may be waived."""
    records, problems = [], []
    waivable = set((gates.get("waivable_controls") or {}).get(scene) or [])
    shape_key = "cells" if scene == "E1" else "mesh"
    for entry in controls:
        if "waived" in entry:
            if not entry.get("waived"):
                problems.append(("CONTROL_NOT_BOUND", f"control waiver for {entry.get('gate')} gives no reason"))
            elif entry.get("gate") not in waivable:
                problems.append(
                    ("CONTROL_NOT_BOUND", f"the gates file does not allow waiving the {entry.get('gate')} control")
                )
            records.append({"gate": entry.get("gate"), "waived": entry.get("waived")})
            continue
        run = load_run(entry["run"])
        manifest = run.manifest
        arguments = manifest.get("arguments") or {}
        matches = [
            t for t in tested_runs if (t.manifest.get("arguments") or {}).get(shape_key) == arguments.get(shape_key)
        ]
        sha = manifest.get("source_sha")
        known = bool(sha) and _git(manifest.get("source"), "cat-file", "-e", f"{sha}^{{commit}}") is not None
        record = {
            "run": str(Path(entry["run"]).resolve()),
            "source_sha": sha,
            "recipe_path": manifest.get("recipe_path"),
            "target": arguments.get("target"),
            shape_key: arguments.get(shape_key),
            "gate": entry["gate"],
            "proves": entry.get("proves"),
            "reason": entry.get("reason"),
        }
        if not matches:
            problems.append(
                (
                    "CONTROL_NOT_BOUND",
                    f"control {entry['run']} has {shape_key} {arguments.get(shape_key)}, no tested run does",
                )
            )
            records.append({**record, "gate_result": f"no tested run of the same {shape_key}"})
            continue
        tested = matches[0]
        if not known:
            problems.append(("CONTROL_UNRECORDED_COMMIT", f"control {entry['run']} records no known commit"))
        elif sha != tested.manifest.get("source_sha") and not entry.get("reason"):
            problems.append(("CONTROL_UNRECORDED_COMMIT", f"control {entry['run']} is of {sha} without a reason"))
        if arguments.get("scene") != scene:
            problems.append(("CONTROL_NOT_BOUND", f"control {entry['run']} is not a {scene} run"))
        for key in ("precision", "device", "graph", "pcg_mode", "preconditioner"):
            if arguments.get(key) != tested.manifest["arguments"].get(key):
                problems.append(("CONTROL_NOT_BOUND", f"control {entry['run']} differs from the tested run in {key}"))
        if manifest.get("method_sha256") != tested.manifest.get("method_sha256"):
            problems.append(
                ("CONTROL_NOT_BOUND", f"control {entry['run']} has another method file than the tested run")
            )
        problems += [
            ("CONTROL_NOT_BOUND", f"control {entry['run']}: {p}")
            for p in _control_binding(manifest, tested, entry["gate"])
        ]
        binding, _preconditioner = binding_problems(run, gates_path, gates)
        binding += [("BROKEN_RECORD", p) for p in record_problems(run)]
        # A failing gate shows that the gate can tell only on a whole run: a control that stopped early or failed
        # hard fails the tracking gates on its few published steps alone.
        planned, published = planned_steps(run), run.summary.get("published_steps")
        if run.summary.get("status") != "COMPLETE" or published != planned:
            problems.append(
                (
                    "CONTROL_NOT_BOUND",
                    f"control {entry['run']} is not a complete run: status {run.summary.get('status')}, "
                    f"{published} of {planned} planned steps published",
                )
            )
        reference = load_run(entry["reference"]) if entry.get("reference") else None
        if reference is not None:
            record["reference"] = str(Path(entry["reference"]).resolve())
            binding += reference_problems(reference, run, gates_path, gates)
        if binding:
            problems.append(("CONTROL_NOT_BOUND", f"control {entry['run']}: {binding[0][1]}"))
        result, _diagnostics, missing, _series = evaluate_run(run, gates, scene)
        if entry["gate"] == "recovery":
            if reference is None:
                missing["recovery"] = "a recovery control needs its reference run"
            else:
                try:
                    found = recovery(run, reference, gates)
                except (KeyError, ValueError) as error:
                    missing["recovery"] = str(error)
                else:
                    limit = float(gates["recovery"]["max_height_fraction"])
                    result["recovery"] = _gate(found["fraction"] <= limit, found["fraction"], limit)
        gate = result.get(entry["gate"])
        record["gate_result"] = gate if gate is not None else missing.get(entry["gate"], "not evaluated")
        if gate is None:
            problems.append(("CONTROL_NOT_EVALUATED", f"control {entry['run']}: gate {entry['gate']} not evaluated"))
        elif gate["pass"]:
            problems.append(("CONTROL_PASSED", f"control {entry['run']} passes {entry['gate']}; it must fail"))
        records.append(record)
    return records, problems


def evaluate(scene, runs, gates_path, *, reference=None, controls=None):
    """The criteria record of a judged scene (see the module docstring) and its per-frame series."""
    gates_path = Path(gates_path)
    gates = json.loads(gates_path.read_text())
    check_gates(gates)
    first = runs[0].manifest
    arguments = first.get("arguments") or {}
    criteria = {
        "schema": SCHEMA,
        "scene": scene,
        "runs": [str(run.directory.resolve()) for run in runs],
        "reference": None if reference is None else str(reference.directory.resolve()),
        "source_sha": first.get("source_sha"),
        "precision": arguments.get("precision"),
        "device": first.get("device"),
        "use_cuda_graph": bool(arguments.get("graph")),
        "preconditioner": None,
        "gates_file": str(gates_path),
        "gates_sha256": _sha256(gates_path),
        "gates_status": gates.get("status"),
        "evaluator": evaluator_identity(),
        "record_sha256": {str(run.directory): record_digests(run.directory) for run in runs},
    }
    refusals, diagnostic_reasons = [], []
    expected_scene = {"E1": ("E1",), "E2": ("E2",), "B": ("B",)}[scene]
    for run in runs:
        if run.manifest.get("arguments", {}).get("scene") not in expected_scene:
            refusals.append(("WRONG_SCENE", f"{run.directory} is not a {scene} run"))
        problems, preconditioner = binding_problems(run, gates_path, gates)
        refusals += problems
        refusals += [("BROKEN_RECORD", p) for p in record_problems(run)]
        planned, published = planned_steps(run), run.summary.get("published_steps")
        if run.summary.get("status") != "HARD_FAILURE" and published != planned:
            refusals.append(("TRUNCATED_RUN", f"{run.directory} published {published} of {planned} planned steps"))
        criteria["preconditioner"] = preconditioner
        diagnostic_reasons += [f"{run.directory.name}: {r}" for r in acceptance_problems(run, preconditioner)]
    mismatch = same_configuration(runs)
    if mismatch:
        refusals.append(("MIXED_RUNS", mismatch))
    if criteria["evaluator"]["newton"] != str(Path(__file__).resolve().parents[2] / "newton/__init__.py"):
        refusals.append(("FOREIGN_NEWTON", f"the judge imports newton from {criteria['evaluator']['newton']}"))
    recipe = first.get("recipe") or {}
    if recipe.get("status") != "frozen":
        diagnostic_reasons.append(f"recipe status {recipe.get('status')!r}")
    if gates.get("status") != "frozen":
        diagnostic_reasons.append(f"gates status {gates.get('status')!r}")
    if criteria["preconditioner"] not in (None, DEFAULT_PRECONDITIONER):
        method = first.get("method") or {}
        if method.get("status") != "frozen":
            diagnostic_reasons.append(f"method status {method.get('status')!r}")
        if not CANONICAL_METHOD.fullmatch(str(first.get("method_path"))):
            diagnostic_reasons.append(f"method path {first.get('method_path')} is not a canonical frozen method file")
    if criteria["evaluator"]["file_status"] != "":
        diagnostic_reasons.append("the judge's files are modified")
    # The gate logic belongs to the judge's commit: a judge of another commit than the runs' is not their judge.
    judged_by = criteria["evaluator"]["source_sha"]
    others = sorted({str(run.manifest.get("source_sha")) for run in runs} - {judged_by})
    if others:
        diagnostic_reasons.append(f"the judge's commit {judged_by} is not the runs' commit {', '.join(others)}")
    if scene in REQUIRED_GATES:
        if not CANONICAL_RECIPE.fullmatch(str(first.get("recipe_path"))):
            diagnostic_reasons.append(f"recipe path {first.get('recipe_path')} is not a canonical frozen recipe")
        relative = repository_path(first.get("source"), gates_path) if first.get("source") else None
        if not CANONICAL_GATES.fullmatch(str(relative)):
            diagnostic_reasons.append(f"gates path {relative} is not a canonical frozen gates file")
    if scene == "E1":
        cells = sorted((tuple(run.manifest["arguments"].get("cells") or ()) for run in runs), key=lambda c: c[0])
        if cells != sorted((tuple(c) for c in recipe.get("cells", [])), key=lambda c: c[0]):
            refusals.append(("MIXED_RUNS", f"E1 runs of cells {cells}, the recipe lists {recipe.get('cells')}"))
        runs = sorted(runs, key=lambda run: run.manifest["arguments"]["cells"][0])
    if scene == "E2":
        if len(runs) != 1:
            refusals.append(("MIXED_RUNS", f"E2 judges one mesh per call with its reference; got {len(runs)} runs"))
        if reference is None:
            refusals.append(("MISSING_REFERENCE", "E2 needs the reference settle run (--reference)"))
        else:
            refusals += reference_problems(reference, runs[0], gates_path, gates)
    gate_results, missing, per_run, series = {}, {}, [], {}
    mechs = []
    for run in runs:
        result, diagnostics, absent, run_series = evaluate_run(run, gates, scene)
        per_run.append({"run": str(run.directory), "gates": result, "diagnostics": diagnostics, "missing": absent})
        name = run.directory.name
        series.update({f"{name}/{key}": value for key, value in run_series.items()})
        for key, gate in result.items():
            # Report the worst run of each gate, so the value shows the smallest margin over all meshes.
            previous = gate_results.get(key)
            if previous is None or _worse(gate, previous):
                gate_results[key] = {**gate, "run": name}
        for key, reason in absent.items():
            missing.setdefault(key, f"{name}: {reason}")
        mechs.append(
            Mechanics(run.topology, run.manifest.get("solver_material_model"))
            if run.topology is not None and run.manifest.get("solver_material_model") in MATERIAL_MODELS
            else None
        )
    if scene == "E1":
        if "saint_venant" not in gates:
            missing["saint_venant_order"] = missing["saint_venant_extrapolation"] = "the gates file has no saint_venant"
        elif None in mechs or len(runs) != 3 or any(r.frames is None for r in runs):
            missing["saint_venant_order"] = missing["saint_venant_extrapolation"] = "three readable mesh runs needed"
        else:
            try:
                sv = saint_venant(runs, mechs, gates)
            except (KeyError, ValueError) as error:
                missing["saint_venant_order"] = missing["saint_venant_extrapolation"] = str(error)
            else:
                criteria["saint_venant"] = sv
                main = sv["mid_span"]
                gate_results["saint_venant_order"] = _gate(
                    main["order_pass"],
                    main["minimum_observed_order"],
                    gates["saint_venant"]["minimum_observed_order"],
                    bound="min",
                )
                gate_results["saint_venant_extrapolation"] = _gate(
                    main["extrapolated_pass"],
                    main["extrapolated_relative_error"],
                    gates["saint_venant"]["extrapolated_relative_error"],
                )
                scaled = sv["shear_modulus_controls_pass"]
                limit = float(gates["saint_venant"]["extrapolated_relative_error"])
                window = [1 - limit, 1 + limit]
                for scale in (float(k) for k in scaled):
                    # The scaled modulus must fail: X/(s R) outside [1 - limit, 1 + limit].
                    if scale > 1:
                        window[1] = min(window[1], scale * (1 - limit))
                    else:
                        window[0] = max(window[0], scale * (1 + limit))
                gate_results["saint_venant_controls"] = _gate(
                    bool(scaled) and not any(scaled.values()),
                    scaled,
                    "every scaled shear modulus fails the extrapolation gate",
                    bound=None,
                    effective_window=window,
                )
    if scene == "E2" and reference is not None and runs[0].frames is not None and reference.frames is not None:
        if "recovery" not in gates:
            missing["recovery"] = "the gates file has no recovery"
        else:
            try:
                found = recovery(runs[0], reference, gates)
            except (KeyError, ValueError) as error:
                missing["recovery"] = str(error)
            else:
                criteria["recovery"] = found
                limit = float(gates["recovery"]["max_height_fraction"])
                gate_results["recovery"] = _gate(found["fraction"] <= limit, found["fraction"], limit)
    statuses = {run.summary.get("status") for run in runs}
    criteria["run_status"] = statuses.pop() if len(statuses) == 1 else "MIXED"
    if criteria["run_status"] != "COMPLETE" and scene != "B":
        missing.setdefault("complete", f"run status {criteria['run_status']}")
    criteria["controls"] = []
    if controls:
        criteria["controls"], control_problems = judge_controls(controls, runs, gates_path, gates, scene)
        refusals += control_problems
    required = (gates.get("required_controls") or {}).get(scene)
    if scene in REQUIRED_GATES:
        if not required:
            diagnostic_reasons.append(f"the gates file lists no required negative controls for {scene}")
        covered = {c.get("gate") for c in criteria["controls"]}
        for gate in required or []:
            if gate not in covered:
                diagnostic_reasons.append(f"no negative control (or recorded waiver) for {gate}")
    if scene in REQUIRED_GATES:
        listed = set((gates.get("hard_gates") or {}).get(scene) or [])
        for name in REQUIRED_GATES[scene]:
            if name not in listed:
                missing.setdefault(name, f"the gates file does not list {name} as a hard gate of {scene}")
        for name in sorted(listed | set(REQUIRED_GATES[scene])):
            if name not in gate_results:
                missing.setdefault(name, "not evaluated")
    criteria.update(
        gates=gate_results,
        missing_gates=missing,
        per_run=per_run,
        refusal=refusals[0][0] if refusals else None,
        refusals=[{"label": label, "detail": detail} for label, detail in refusals],
        diagnostic_reasons=diagnostic_reasons,
    )
    if refusals:
        verdict = "REFUSED"
    elif scene == "B":
        verdict = "MEASUREMENT"
    elif missing or not all(g["pass"] for g in gate_results.values()):
        verdict = "FAIL"
    else:
        verdict = "PASS_DIAGNOSTIC" if diagnostic_reasons else "PASS"
    criteria["verdict"] = verdict
    return criteria, series


def command_line_controls(controls, waivers):
    """Control entries of ``--control GATE RUN [REFERENCE]`` and ``--waive GATE REASON``; a malformed option raises
    naming it."""
    entries = []
    for item in controls or []:
        if len(item) not in (2, 3):
            raise ValueError(f"--control takes GATE RUN [REFERENCE], got {item}")
        entry = {"run": item[1], "gate": item[0], "proves": f"--control {item[0]} on the command line"}
        if len(item) == 3:
            entry["reference"] = item[2]
        entries.append(entry)
    return entries + [{"gate": gate, "waived": reason} for gate, reason in waivers or []]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=JUDGED_SCENES)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="E2: the reference settle run (scene E2-ref)")
    parser.add_argument("--controls", type=Path, help='JSON {"controls": [{"run", "gate", "proves", "reason"}]}')
    parser.add_argument(
        "--control", nargs="+", action="append", metavar="ARG", help="negative control GATE RUN [REFERENCE]"
    )
    parser.add_argument("--waive", nargs=2, action="append", metavar=("GATE", "REASON"), help="waived control")
    parser.add_argument("--output", type=Path, help="criteria path; defaults to criteria-<scene>.json beside the runs")
    args = parser.parse_args(argv)
    runs = [load_run(path) for path in run_directories(args.runs)]
    if not runs:
        raise SystemExit(f"No run directory with a manifest.json under {args.runs}")
    reference = load_run(args.reference) if args.reference is not None else None
    controls = None
    if args.controls is not None:
        controls = json.loads(args.controls.read_text())["controls"]
    extra = command_line_controls(args.control, args.waive)
    if extra:
        controls = (controls or []) + extra
    criteria, series = evaluate(args.scene, runs, args.gates, reference=reference, controls=controls)
    if args.controls is not None:
        criteria["controls_file"] = {"path": str(args.controls), "sha256": _sha256(args.controls)}
    if extra:
        criteria["command_line_controls"] = extra
    output = args.output or runs[0].directory.parent / f"criteria-{args.scene}.json"
    write_json(output, criteria)
    if series:
        np.savez_compressed(output.with_name(output.stem + "-series.npz"), **series)
    print(json.dumps({key: criteria[key] for key in ("verdict", "refusal", "run_status", "precision", "device")}))
    print(json.dumps({"gates": criteria["gates"], "missing_gates": criteria["missing_gates"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
