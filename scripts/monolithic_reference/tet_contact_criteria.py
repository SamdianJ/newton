# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Judge a recorded P9e multi-tet run offline in FP64 NumPy: intersection, intrusion, force, energy, det F.

    python -m scripts.monolithic_reference.tet_contact_criteria <run dir> [--gates <json>] [--output <json>]

Independent of the solver: boundary triangles, samples, distances, signs, energies and
forces are recomputed here from the recorded topology and published frames.

- Strict intersection: every pair of boundary triangles of different tet bodies whose
  bounding boxes overlap, exact orientation tests (an edge strictly crosses the other
  triangle's interior). Touching and coplanar contact are not strict intersections.
- Envelope intrusion: signed distance d of each P1Q3 sample to the closed boundary of
  every other body (nearest point on the triangles, sign by generalized winding number);
  intrusion ``max(0, eps - d)``.
- Force balance (E1): vertical tet-contact force on the bottom body over the hold phase,
  from the published split field when present, else total contact force by momentum
  balance minus the published shape-contact force (valid only while the published
  contact force excludes tet-tet forces, i.e. tet contact off or not yet published).
- Energy: kinetic + gravity + elastic (recipe material model) + tet-shape penalty +
  tet-tet penalty, frame-to-frame increments in the gates file's undriven phases.

A quantity that the record cannot support is reported as NOT_AVAILABLE with its reason;
nothing is filled in. Gate values come from a gates file; a run judged against a draft
file is never PASS.
"""

import argparse
import hashlib
import itertools
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .cloth_contact_run import write_json

FIXTURES = Path(__file__).with_name("fixtures")
FROZEN_GATES = FIXTURES / "tet_contact_gates_frozen_v1.json"
FROZEN_METHOD = FIXTURES / "tet_contact_method_frozen_v1.json"
# P1Q3 quadrature of a boundary triangle: barycentric (2/3, 1/6, 1/6) and its two rotations.
P1Q3 = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
# Outward faces of a positively oriented tet (a, b, c, d), as in monolithic_soft_ball._validate_volume.
TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
CHUNK = 1 << 18


def not_available(reason):
    return {"status": "NOT_AVAILABLE", "reason": reason}


# ---- geometry (FP64, vectorized) ------------------------------------------------------------


def orient(a, b, c, d):
    """Signed volume x 6 of (a, b, c, d): positive when d lies on the side of (b - a) x (c - a)."""
    return np.einsum("...i,...i->...", b - a, np.cross(c - a, d - a))


def _edge_crosses(p, q, a, b, c):
    """Edge pq strictly crosses the interior of triangle abc (rows)."""
    sp, sq = orient(a, b, c, p), orient(a, b, c, q)
    crossing = sp * sq < 0
    s1, s2, s3 = orient(p, q, a, b), orient(p, q, b, c), orient(p, q, c, a)
    inside = ((s1 > 0) & (s2 > 0) & (s3 > 0)) | ((s1 < 0) & (s2 < 0) & (s3 < 0))
    return crossing & inside


def strict_tri_tri(t1, t2):
    """Whether paired triangles (m, 3, 3) intersect strictly: some edge of one crosses the other's interior."""
    t1, t2 = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
    hit = np.zeros(t1.shape[:-2], dtype=bool)
    for s, t in ((t1, t2), (t2, t1)):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            hit |= _edge_crosses(s[..., i, :], s[..., j, :], t[..., 0, :], t[..., 1, :], t[..., 2, :])
    return hit


def closest_point_triangle(p, a, b, c):
    """Closest point and barycentrics of points p on triangles abc (broadcast rows), Ericson's regions."""
    p, a, b, c = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (p, a, b, c)))
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    dot = lambda u, v: np.einsum("...i,...i->...", u, v)  # noqa: E731
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2

    def safe(n, d):
        return n / np.where(d != 0, d, 1.0)

    denom = va + vb + vc
    v, w = safe(vb, denom), safe(vc, denom)
    bary = np.stack([1 - v - w, v, w], axis=-1)
    # Later assignments win, so apply Ericson's tests in reverse order (A first in his text).
    t = safe(d4 - d3, (d4 - d3) + (d5 - d6))
    region = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    bary = np.where(region[..., None], np.stack([0 * t, 1 - t, t], axis=-1), bary)
    t = safe(d2, d2 - d6)
    region = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    bary = np.where(region[..., None], np.stack([1 - t, 0 * t, t], axis=-1), bary)
    region = (d6 >= 0) & (d5 <= d6)
    bary = np.where(region[..., None], np.array([0.0, 0.0, 1.0]), bary)
    t = safe(d1, d1 - d3)
    region = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    bary = np.where(region[..., None], np.stack([1 - t, t, 0 * t], axis=-1), bary)
    region = (d3 >= 0) & (d4 <= d3)
    bary = np.where(region[..., None], np.array([0.0, 1.0, 0.0]), bary)
    region = (d1 <= 0) & (d2 <= 0)
    bary = np.where(region[..., None], np.array([1.0, 0.0, 0.0]), bary)
    point = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    return point, bary


def winding_number(points, tri_points):
    """Generalized winding number of each point w.r.t. a closed outward triangle surface (1 inside, 0 outside)."""
    points = np.asarray(points, dtype=float)
    result = np.zeros(len(points))
    step = max(1, CHUNK // max(1, len(tri_points)))
    for start in range(0, len(points), step):
        p = points[start : start + step, None, None, :]
        r = tri_points[None, :, :, :] - p
        lengths = np.linalg.norm(r, axis=-1)
        a, b, c = r[..., 0, :], r[..., 1, :], r[..., 2, :]
        la, lb, lc = lengths[..., 0], lengths[..., 1], lengths[..., 2]
        numerator = np.einsum("...i,...i->...", a, np.cross(b, c))
        denominator = (
            la * lb * lc
            + np.einsum("...i,...i->...", a, b) * lc
            + np.einsum("...i,...i->...", a, c) * lb
            + np.einsum("...i,...i->...", b, c) * la
        )
        result[start : start + step] = np.sum(2 * np.arctan2(numerator, denominator), axis=1) / (4 * np.pi)
    return result


def boundary_triangles(tets, rest):
    """Outward boundary triangles of a tet set; tets are reoriented to positive rest volume first."""
    tets = np.asarray(tets, dtype=np.int64).copy()
    volume = orient(rest[tets[:, 0]], rest[tets[:, 1]], rest[tets[:, 2]], rest[tets[:, 3]])
    if np.any(volume == 0):
        raise ValueError("Degenerate rest tet")
    flip = volume < 0
    tets[flip, 0], tets[flip, 1] = tets[flip, 1], tets[flip, 0].copy()
    faces = tets[:, TET_FACES].reshape(-1, 3)
    key = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2:
        raise ValueError("Non-manifold tet face")
    return faces[counts[inverse.ravel()] == 1]


class Body:
    """One tet body: particle and tet ranges, outward boundary triangles, P1Q3 samples and rest weights."""

    def __init__(self, index, particle_range, tet_range, tets, rest):
        self.index = index
        self.particles = slice(int(particle_range[0]), int(particle_range[1]))
        self.tets = tets[int(tet_range[0]) : int(tet_range[1])]
        if self.tets.size and (self.tets.min() < particle_range[0] or self.tets.max() >= particle_range[1]):
            raise ValueError(f"Tets of body {index} reference particles outside its range")
        self.triangles = boundary_triangles(self.tets, rest)
        r = rest[self.triangles]
        self.rest_area = np.linalg.norm(np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0]), axis=1) / 2
        # Sample s belongs to triangle s // 3 with barycentric P1Q3[s % 3]; weight rest_area / 3.
        self.sample_triangle = np.repeat(np.arange(len(self.triangles)), 3)
        self.sample_bary = np.tile(P1Q3, (len(self.triangles), 1))
        self.sample_weight = np.repeat(self.rest_area / 3, 3)

    def tri_points(self, x):
        return x[self.triangles]

    def samples(self, x):
        tri = x[self.triangles][self.sample_triangle]
        return np.einsum("si,sij->sj", self.sample_bary, tri)


def make_bodies(topology):
    rest = np.asarray(topology["rest_positions"], dtype=float)
    tets = np.asarray(topology["tet_indices"], dtype=np.int64)
    return [
        Body(i, pr, tr, tets, rest)
        for i, (pr, tr) in enumerate(zip(topology["particle_ranges"], topology["tet_ranges"], strict=True))
    ]


def _aabb(points):
    points = points.reshape(-1, 3)
    return points.min(axis=0), points.max(axis=0)


def _overlap(lo_a, hi_a, lo_b, hi_b, pad=0.0):
    return np.all((lo_a - pad <= hi_b) & (lo_b - pad <= hi_a), axis=-1)


def strict_intersections(body_a, body_b, x):
    """Strictly intersecting triangle pairs (index arrays into each body's triangles)."""
    ta, tb = body_a.tri_points(x), body_b.tri_points(x)
    lo_a, hi_a = ta.min(axis=1), ta.max(axis=1)
    lo_b, hi_b = tb.min(axis=1), tb.max(axis=1)
    box_a, box_b = _aabb(ta), _aabb(tb)
    ia = np.flatnonzero(_overlap(lo_a, hi_a, *box_b))
    ib = np.flatnonzero(_overlap(lo_b, hi_b, *box_a))
    if not len(ia) or not len(ib):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    found_a, found_b = [], []
    step = max(1, CHUNK // len(ib))
    for start in range(0, len(ia), step):
        rows = ia[start : start + step]
        mask = _overlap(lo_a[rows, None], hi_a[rows, None], lo_b[None, ib], hi_b[None, ib])
        r, c = np.nonzero(mask)
        if len(r):
            hit = strict_tri_tri(ta[rows[r]], tb[ib[c]])
            found_a.append(rows[r[hit]])
            found_b.append(ib[c[hit]])
    if not found_a:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(found_a), np.concatenate(found_b)


def surface_signed_distance(points, tri_points, reach):
    """Signed distance of points to a closed outward triangle surface (negative inside, by winding number).

    Distances are exact against the triangles whose boxes, inflated by ``reach``, overlap the points' box.
    Returns (d, nearest triangle, barycentrics, inside, deep); a point whose nearest candidate lies beyond
    ``reach`` keeps that distance, then only an upper bound of the true one (flagged deep when inside).
    """
    points = np.asarray(points, dtype=float)
    lo, hi = tri_points.min(axis=1), tri_points.max(axis=1)
    candidates = np.flatnonzero(_overlap(lo, hi, *_aabb(points), pad=reach))
    if not len(candidates):
        candidates = np.arange(len(tri_points))
    best = np.full(len(points), np.inf)
    best_tri = np.zeros(len(points), dtype=np.int64)
    best_bary = np.zeros((len(points), 3))
    step = max(1, CHUNK // len(candidates))
    tri = tri_points[candidates]
    for start in range(0, len(points), step):
        p = points[start : start + step, None, :]
        closest, bary = closest_point_triangle(p, tri[None, :, 0], tri[None, :, 1], tri[None, :, 2])
        distance = np.linalg.norm(p - closest, axis=-1)
        # argmin takes the first minimum: the smaller triangle index on ties (candidates are sorted).
        k = np.argmin(distance, axis=1)
        rows = np.arange(len(k))
        best[start : start + step] = distance[rows, k]
        best_tri[start : start + step] = candidates[k]
        best_bary[start : start + step] = bary[rows, k]
    inside = winding_number(points, tri_points) > 0.5
    deep = inside & (best > reach)
    return np.where(inside, -best, best), best_tri, best_bary, inside, deep


def sample_distances(body_a, body_b, x, reach):
    """Signed distances of body_a's samples within ``reach`` of body_b's box to body_b's closed surface.

    Returns (sample ids, signed d [m], nearest triangle, barycentrics, inside flags, deep flags).
    """
    samples = body_a.samples(x)
    tb = body_b.tri_points(x)
    near = np.flatnonzero(_overlap(samples, samples, *_aabb(tb), pad=reach))
    if not len(near):
        return near, np.empty(0), near, np.empty((0, 3)), np.empty(0, dtype=bool), np.empty(0, dtype=bool)
    return (near, *surface_signed_distance(samples[near], tb, reach))


def penalty(gap, stiffness, smoothing):
    """C-IE normal penalty energy density [J/m^2]: k p^2 / 2 with the C2-smoothed overlap p of -gap."""
    u = -np.asarray(gap, dtype=float)
    if smoothing <= 0:
        p = np.maximum(u, 0.0)
    else:
        p = np.where(u >= smoothing, u, 0.0)
        middle = (u > -smoothing) & (u < smoothing)
        t = (u + smoothing) / (2 * smoothing)
        p = np.where(middle, smoothing * t**3 * (2 - t), p)
    return stiffness * p * p / 2


def box_signed_distance(points, center, rotation, half):
    """Exact signed distance of points to an oriented box (negative inside)."""
    local = (points - center) @ rotation
    q = np.abs(local) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    return outside + np.minimum(np.max(q, axis=-1), 0.0)


def quat_to_matrix(q):
    """Rotation matrix of a Warp (x, y, z, w) quaternion."""
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


# ---- energy and force ---------------------------------------------------------------------


def elastic_energy_density(f, mu, lam, model):
    """Energy density [J/m^3] of deformation gradients f (n, 3, 3) for the solver's two material models."""
    ic = np.einsum("nij,nij->n", f, f)
    d = np.linalg.det(f) - 1
    if model == "smith_log_stabilized":
        mh, lh = 4 * mu / 3, lam + 5 * mu / 6
        return mh / 2 * (ic - 3 - np.log((ic + 1) / 4)) + lh / 2 * d * d - mu * d
    if model == "kim_stable_no_log":
        return mu / 2 * (ic - 3) - mu * d + (lam + mu) / 2 * d * d
    raise ValueError(f"Unknown material model {model!r}")


class TetEnergy:
    """FP64 rest data of every tet: inverse rest shape, rest volume and Lame parameters."""

    def __init__(self, topology, material_model, mass_mode):
        rest = np.asarray(topology["rest_positions"], dtype=float)
        self.tets = np.asarray(topology["tet_indices"], dtype=np.int64)
        dm = np.stack([rest[self.tets[:, k]] - rest[self.tets[:, 0]] for k in (1, 2, 3)], axis=-1)
        self.volume = np.abs(np.linalg.det(dm)) / 6
        self.dm_inv = np.linalg.inv(dm)
        self.mu, self.lam = np.asarray(topology["tet_mu"], float), np.asarray(topology["tet_lambda"], float)
        self.model, self.mass_mode = material_model, mass_mode
        self.density = float(topology["density"][0])
        self.mass = np.asarray(topology["particle_mass"], dtype=float)

    def deformation(self, x):
        ds = np.stack([x[self.tets[:, k]] - x[self.tets[:, 0]] for k in (1, 2, 3)], axis=-1)
        return ds @ self.dm_inv

    def elastic(self, x):
        return float(np.sum(self.volume * elastic_energy_density(self.deformation(x), self.mu, self.lam, self.model)))

    def det_f(self, x):
        return np.linalg.det(self.deformation(x))

    def kinetic(self, v):
        if self.mass_mode == "consistent":
            # 1/2 v^T M v with the P1 consistent mass rho V / 20 (1 + delta_ab) of every tet.
            vt = v[self.tets]
            total = np.einsum("ni,ni->n", vt.sum(axis=1), vt.sum(axis=1)) + np.einsum("nki,nki->n", vt, vt)
            return float(np.sum(self.density * self.volume / 40 * total))
        return float(0.5 * np.sum(self.mass * np.einsum("ni,ni->n", v, v)))


def momentum_contact_force(mass, v_prev, v_next, dt, gravity):
    """Total external contact force [N] on a body from its momentum change under implicit Euler.

    Internal elastic forces cancel within the body; consistent-mass rows sum to the lumped masses,
    so sum_i m_i (v_i(n) - v_i(n-1)) / dt = m g + F_contact at the end of the step.
    """
    return (mass[:, None] * (v_next - v_prev)).sum(axis=0) / dt - mass.sum() * np.asarray(gravity)


def max_rise_per_frame(values):
    """Largest frame-to-frame increase of a series (0 when it never increases)."""
    values = np.asarray(values, dtype=float)
    return float(np.max(np.diff(values), initial=0.0))


# ---- run loading --------------------------------------------------------------------------


def load_run(directory):
    """Return manifest, summary, topology, steps and the frame sequence (initial state first)."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("status") == "NOT_APPLICABLE":
        return SimpleNamespace(manifest=manifest, summary=summary, topology=None, frames=None, steps=[])
    with np.load(directory / "topology.npz") as data:
        topology = {key: data[key] for key in data.files}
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
    for key in ("x", "v", "contact_particle_force", "tet_contact_particle_force", "body_q"):
        if key in frames:
            frames[key] = frames[key].astype(float)
    if frames["step"][0] != 0 or np.any(np.diff(frames["step"]) != 1):
        raise ValueError("Recorded frames are not a contiguous step sequence from the initial state")
    steps_path = directory / "steps.jsonl"
    steps = [json.loads(line) for line in steps_path.read_text().splitlines()] if steps_path.is_file() else []
    return SimpleNamespace(manifest=manifest, summary=summary, topology=topology, frames=frames, steps=steps)


def judge_files():
    here = Path(__file__).resolve().parent
    return [Path(__file__).resolve(), here / "cloth_contact_run.py"]


def evaluator_identity():
    """Commit, tree status and file hashes of the judge, so a changed definition shows."""
    files = judge_files()
    root = files[0].parents[2]

    def git(*command):
        try:
            return subprocess.check_output(["git", *command], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "file": str(files[0]),
        "sha256": hashlib.sha256(files[0].read_bytes()).hexdigest(),
        "inputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files[1:]},
        "source_sha": git("rev-parse", "HEAD"),
        "file_status": git("status", "--porcelain", "--", *(str(path) for path in files)),
    }


# ---- evaluation ---------------------------------------------------------------------------


def _phase_steps(recipe):
    """Map phase name -> (first published step, last published step), steps 1-based."""
    result, end = {}, 0
    for phase in recipe["phases"]:
        result[phase["name"]] = (end + 1, end + phase["steps"])
        end += phase["steps"]
    return result


def contact_parameters(manifest, gates):
    """eps [m] and candidate padding [m] for the judge, with their source."""
    method = manifest.get("method")
    if method is not None:
        config = method["tet_contact"]
        eps = float(config["thickness"])
        padding = float(config.get("candidate_padding", eps))
        source = "method file recorded in the manifest"
        if gates.get("eps_m") is not None and not np.isclose(eps, gates["eps_m"]):
            source += f"; differs from the gates eps_m {gates['eps_m']}"
        return eps, padding, source
    eps = float(gates["eps_m"])
    return eps, eps, "gates eps_m (no method file recorded); padding = eps"


def shape_penalty(samples, weights, frame_body_q, topology, recipe):
    """Tet-shape penalty energy [J] of samples against the ground plane, static walls and plates (no orientation weight)."""
    solver = recipe["solver"]
    k, smoothing = float(solver["contact_stiffness"]), float(solver["normal_smoothing"])
    offset = float(topology["particle_radius"][0]) + float(topology["shape_margin"][0])
    energy, deepest = 0.0, -np.inf
    distances = []
    height = float(topology["ground_height"][0])
    if np.isfinite(height):
        distances.append(samples[:, 2] - height)
    for center, half in zip(topology["wall_centers"], topology["wall_half_extents"], strict=True):
        distances.append(box_signed_distance(samples, center, np.eye(3), half))
    if "plate_bodies" in topology:
        for body in topology["plate_bodies"]:
            pose = frame_body_q[int(body)]
            distances.append(
                box_signed_distance(samples, pose[:3], quat_to_matrix(pose[3:7]), topology["plate_half_extents"])
            )
    for d in distances:
        gap = d - offset
        energy += float(np.sum(weights * penalty(gap, k, smoothing)))
        deepest = max(deepest, float(-gap.min()))
    return energy, deepest


def evaluate(run, gates):
    """Compute every criterion of ``gates`` on a loaded run; returns (criteria, per-frame series)."""
    manifest, summary = run.manifest, run.summary
    recipe = manifest["recipe"]
    scene = manifest["arguments"]["scene"]
    method_on = manifest["arguments"].get("tet_contact") == "method"
    base = {
        "scene": scene,
        "run_status": summary["status"],
        "source_sha": manifest["source_sha"],
        "precision": manifest["arguments"]["precision"],
        "device": manifest["arguments"]["device"],
        "use_cuda_graph": manifest["arguments"].get("graph"),
        "tet_contact": manifest["arguments"].get("tet_contact"),
        "gates_status": gates.get("status"),
        "evaluator": evaluator_identity(),
        "recipe_sha256": manifest.get("recipe_sha256"),
        "recipe_status": recipe.get("status"),
        "source_clean": manifest.get("git_status") == ""
        and not manifest.get("untracked_files_sha256")
        and manifest.get("source_files_changed_during_run") == [],
    }
    if run.frames is None:
        base.update(
            verdict="NOT_APPLICABLE",
            reason=summary.get("not_applicable_reason") or summary.get("error"),
            gates={},
            diagnostics={},
        )
        return base, {}
    topo, frames = run.topology, run.frames
    bodies = make_bodies(topo)
    eps, padding, eps_source = contact_parameters(manifest, gates)
    reach = eps + padding
    energy_model = TetEnergy(topo, recipe["solver"]["material_model"], recipe["solver"]["mass_mode"])
    dt, gravity = float(topo["dt"][0]), np.asarray(topo["gravity"], dtype=float)
    count = len(frames["step"])
    pairs = list(itertools.combinations(range(len(bodies)), 2))
    intersections = np.zeros(count, dtype=np.int64)
    intersection_first = []
    intrusion_peak = np.zeros(count)
    inside_samples = np.zeros(count, dtype=np.int64)
    deep_samples = np.zeros(count, dtype=np.int64)
    min_signed = np.full(count, np.inf)
    approach = np.zeros(count)
    kinetic, potential, elastic = np.zeros(count), np.zeros(count), np.zeros(count)
    shape_energy, tet_energy = np.zeros(count), np.zeros(count)
    shape_depth = np.full(count, -np.inf)
    min_det_f = np.zeros(count)
    body_min_det_f = np.zeros((count, len(bodies)))
    tet_body = np.zeros(len(energy_model.tets), dtype=np.int64)
    for body in bodies:
        tet_body[int(topo["tet_ranges"][body.index][0]) : int(topo["tet_ranges"][body.index][1])] = body.index
    method_config = (manifest.get("method") or {}).get("tet_contact") or {}
    tet_k = float(method_config.get("normal_stiffness", 0.0)) if method_on else 0.0
    tet_smoothing = float(method_config.get("normal_smoothing", 0.0))
    weights_all = np.concatenate([b.sample_weight for b in bodies])
    for k in range(count):
        x, v = frames["x"][k], frames["v"][k]
        det = energy_model.det_f(x)
        min_det_f[k] = det.min()
        for body in bodies:
            body_min_det_f[k, body.index] = det[tet_body == body.index].min()
        kinetic[k] = energy_model.kinetic(v)
        potential[k] = -float(np.sum(energy_model.mass * (x @ gravity)))
        elastic[k] = energy_model.elastic(x)
        samples = np.concatenate([b.samples(x) for b in bodies])
        shape_energy[k], shape_depth[k] = shape_penalty(
            samples, weights_all, frames["body_q"][k] if "body_q" in frames else None, topo, recipe
        )
        for i, j in pairs:
            a, b = bodies[i], bodies[j]
            ia, ib = strict_intersections(a, b, x)
            intersections[k] += len(ia)
            if len(ia) and len(intersection_first) < 20:
                intersection_first.append(
                    {"step": int(frames["step"][k]), "bodies": [i, j], "triangles": [int(ia[0]), int(ib[0])]}
                )
            for src, dst in ((a, b), (b, a)):
                ids, d, tri, bary, inside, deep = sample_distances(src, dst, x, reach)
                if not len(ids):
                    continue
                intrusion_peak[k] = max(intrusion_peak[k], float(np.max(np.maximum(0.0, eps - d))))
                inside_samples[k] += int(inside.sum())
                deep_samples[k] += int(deep.sum())
                min_signed[k] = min(min_signed[k], float(d.min()))
                if tet_k > 0:
                    tet_energy[k] += float(
                        np.sum(0.5 * src.sample_weight[ids] * penalty(d - eps, tet_k, tet_smoothing))
                    )
                keep = np.abs(d) <= reach
                if k > 0:
                    # Relative displacement of each near sample and its closest point since the previous frame.
                    xp = frames["x"][k - 1]
                    s_now = src.samples(x)[ids[keep]]
                    s_prev = src.samples(xp)[ids[keep]]
                    c_now = np.einsum("si,sij->sj", bary[keep], dst.tri_points(x)[tri[keep]])
                    c_prev = np.einsum("si,sij->sj", bary[keep], dst.tri_points(xp)[tri[keep]])
                    if keep.any():
                        rel = (s_now - s_prev) - (c_now - c_prev)
                        approach[k] = max(approach[k], float(np.linalg.norm(rel, axis=1).max()))
    total = kinetic + potential + elastic + shape_energy + tet_energy

    # ---- gates and gate-shaped results -------------------------------------------------
    counts = summary["publication_counts"]
    complete = summary["status"] == "COMPLETE"
    results, available = {}, {}
    multi = len(bodies) > 1
    results["hard_failures"] = {
        "value": counts["HARD_FAILURE"],
        "limit": gates["hard_failure_max"],
        "pass": counts["HARD_FAILURE"] <= gates["hard_failure_max"],
    }
    if multi and scene in gates["strict_intersection"]["scenes"]:
        value = int(intersections.max())
        results["strict_intersection_max_pairs_per_frame"] = {
            "value": value,
            "limit": gates["strict_intersection"]["max"],
            "pass": value <= gates["strict_intersection"]["max"],
            "frames_with_intersection": int(np.count_nonzero(intersections)),
        }
    if multi and scene in gates["envelope_intrusion"]["scenes"]:
        limit = gates["envelope_intrusion"]["peak_max_eps_fraction"] * eps
        results["envelope_intrusion_peak_m"] = {
            "value": float(intrusion_peak.max()),
            "limit": limit,
            "pass": bool(intrusion_peak.max() <= limit),
            "lower_bound": bool(deep_samples.any()),
        }
    results["min_det_f"] = {
        "value": float(min_det_f.min()),
        "limit": gates["min_det_f"]["min"],
        "pass": bool(min_det_f.min() >= gates["min_det_f"]["min"]),
    }
    phases = _phase_steps(recipe)
    steps = frames["step"]
    # Force balance (E1).
    if scene in gates["force_balance"]["scenes"]:
        roles = recipe.get("roles")
        first, last = phases[roles["hold_phase"]]
        window = np.flatnonzero((steps >= first) & (steps <= last))
        if not len(window) or steps[window[-1]] != last:
            available["force_balance"] = not_available(
                f"hold phase {roles['hold_phase']} (steps {first}-{last}) not fully recorded"
            )
        else:
            split = "tet_contact_particle_force" in frames
            if method_on and not split:
                available["force_balance"] = not_available(
                    "tet contact enabled but the record has no tet_contact_particle_force field; the published "
                    "contact_particle_force may then include tet-tet forces, so it cannot be split (before P9e PR3b)"
                )
            else:
                mass = energy_model.mass
                bottom = bodies[roles["bottom"]].particles
                supported = np.concatenate(
                    [np.arange(bodies[i].particles.start, bodies[i].particles.stop) for i in roles["supported"]]
                )
                weight = float(mass[supported].sum() * np.linalg.norm(gravity))
                ratios, reactions = [], []
                for n in window:
                    if split:
                        f_bottom = frames["tet_contact_particle_force"][n][bottom].sum(axis=0)
                        f_upper = frames["tet_contact_particle_force"][n][supported].sum(axis=0)
                    else:
                        f_bottom = momentum_contact_force(
                            mass[bottom], frames["v"][n - 1][bottom], frames["v"][n][bottom], dt, gravity
                        ) - frames["contact_particle_force"][n][bottom].sum(axis=0)
                        f_upper = momentum_contact_force(
                            mass[supported], frames["v"][n - 1][supported], frames["v"][n][supported], dt, gravity
                        ) - frames["contact_particle_force"][n][supported].sum(axis=0)
                    ratios.append(-f_bottom[2] / weight)
                    reactions.append(f_upper[2] / weight)
                ratios = np.asarray(ratios)
                mean = float(ratios.mean())
                delta = gates["force_balance"]["delta"]
                results["force_balance_ratio"] = {
                    "value": mean,
                    "limit": [1 - delta, 1 + delta],
                    "pass": bool(1 - delta <= mean <= 1 + delta),
                    "source": "tet_contact_particle_force"
                    if split
                    else "momentum balance minus published shape-contact force",
                    "max_frame_deviation": float(np.max(np.abs(ratios - 1))),
                    "supported_reaction_ratio_mean": float(np.mean(reactions)),
                    "weight_N": weight,
                    "frames": len(window),
                }
    else:
        available["force_balance"] = {"status": "NOT_APPLICABLE", "reason": f"no force-balance gate for {scene}"}
    # Energy in undriven phases.
    energy_phases = gates["energy"]["phases"].get(scene, [])
    energy_report = {}
    for name in energy_phases:
        first, last = phases[name]
        window = np.flatnonzero((steps >= first - 1) & (steps <= last))
        if steps[-1] < last or len(window) < 2:
            energy_report[name] = not_available(f"phase {name} (steps {first}-{last}) not fully recorded")
            continue
        series = total[window]
        increments = np.diff(series)
        tolerance = max(
            gates["energy"]["frame_increment_abs_J"], gates["energy"]["frame_increment_rel"] * abs(series[0])
        )
        energy_report[name] = {
            "max_frame_increment_J": float(increments.max()),
            "tolerance_J": tolerance,
            "pass": bool(increments.max() <= tolerance),
            "net_change_J": float(series[-1] - series[0]),
        }
    if energy_phases:
        measured = [r for r in energy_report.values() if "pass" in r]
        if len(measured) == len(energy_report):
            results["energy_nonincrease"] = {
                "value": max(r["max_frame_increment_J"] for r in measured),
                "pass": all(r["pass"] for r in measured),
                "phases": energy_report,
            }
        else:
            available["energy_nonincrease"] = {"status": "NOT_AVAILABLE", "phases": energy_report}
    if scene in gates["dcd"]["scenes"]:
        limit = recipe.get("dcd_max_relative_approach_m")
        results["dcd_relative_approach_m"] = {
            "value": float(approach.max()),
            "limit": limit,
            "pass": bool(approach.max() <= limit),
        }

    # ---- verdict -----------------------------------------------------------------------
    gated = scene in ("E1", "E2", "E3")
    passed = all(r["pass"] for r in results.values())
    missing = [name for name, entry in available.items() if entry.get("status") == "NOT_AVAILABLE"]
    if not complete:
        verdict = "PARTIAL" if summary["status"] == "PARTIAL" else "FAIL"
    elif not passed:
        verdict = "FAIL"
    elif missing:
        verdict = "INCOMPLETE_CRITERIA"
    elif gates.get("status") != "frozen":
        verdict = "PASS_ON_DRAFT_GATES"
    elif recipe.get("status") != "frozen":
        verdict = "NOT_FROZEN_RECIPE"
    elif gated and not method_on:
        verdict = "METHOD_OFF"
    elif not base["source_clean"]:
        verdict = "DIRTY_SOURCE"
    else:
        verdict = "PASS"
    stopped = summary.get("stopped_steps", [])
    rows = [r for r in run.steps if "nonlinear_iterations" in r]
    published_rows = [r for r in rows if r.get("publication_status") != "HARD_FAILURE"]
    times = np.asarray([r["step_seconds"] for r in published_rows]) if published_rows else np.zeros(0)
    initial_centroids = [frames["x"][0][b.particles].mean(axis=0) for b in bodies]
    slip = [
        float(np.max(np.linalg.norm(frames["x"][:, b.particles].mean(axis=1)[:, :2] - c[:2], axis=1)))
        for b, c in zip(bodies, initial_centroids, strict=True)
    ]
    diagnostics = {
        "eps_m": eps,
        "padding_m": padding,
        "eps_source": eps_source,
        "publication_counts": counts,
        "stopped_count": counts["STOPPED_ACCEPTED"],
        "stopped_fraction": counts["STOPPED_ACCEPTED"] / max(1, sum(counts.values())),
        "stopped_steps": stopped[:200],
        "intrusion_p99_m": float(np.percentile(intrusion_peak, 99)) if multi else None,
        "intrusion_peak_step": int(steps[int(np.argmax(intrusion_peak))]) if multi else None,
        "intrusion_deep_samples_max": int(deep_samples.max()),
        "intrusion_scope": "samples within eps + padding of the other body's bounding box; deep samples (inside, "
        "nearest triangle beyond eps + padding) make the peak a lower bound",
        "min_signed_distance_m": float(min_signed.min()) if np.isfinite(min_signed).any() else None,
        "inside_samples_max": int(inside_samples.max()),
        "inside_samples_frames": int(np.count_nonzero(inside_samples)),
        "strict_intersection_pairs_max": int(intersections.max()),
        "strict_intersection_frames": int(np.count_nonzero(intersections)),
        "strict_intersection_first": intersection_first,
        "min_det_f_per_body": body_min_det_f.min(axis=0).tolist(),
        "relative_approach_max_m": float(approach.max()),
        "relative_approach_step": int(steps[int(np.argmax(approach))]),
        "shape_penetration_max_m": float(shape_depth.max()) if np.isfinite(shape_depth).any() else None,
        "lateral_slip_max_m": slip,
        "pcg_iterations_total": int(sum(r["linear_iterations"] for r in rows)),
        "pcg_iterations_per_step_max": int(max((r["linear_iterations"] for r in rows), default=0)),
        "newton_iterations_total": int(sum(r["nonlinear_iterations"] for r in rows)),
        "non_positive_curvature_count": int(sum(r.get("non_positive_curvature", 0) for r in rows)),
        "regularization_retries_total": int(sum(r["regularization_retries"] for r in rows)),
        "contact_keys_max": max((r.get("contact_keys") or 0 for r in rows), default=None),
        "triplet_count_max": max((r["triplet_count"] for r in rows), default=None),
        "graph_captures_final": rows[-1]["graph_captures"] if rows else None,
        "step_seconds_median": float(np.median(times)) if len(times) else None,
        "step_seconds_max": float(times.max()) if len(times) else None,
        "tet_contact_counts": not_available(
            "the solver publishes no tet-contact candidate/active counts before P9e PR3b"
        )
        if not any("tet_contact" in r for r in rows)
        else "see steps.jsonl",
        "energy_scope": "kinetic ("
        + recipe["solver"]["mass_mode"]
        + " mass) + gravity + elastic ("
        + recipe["solver"]["material_model"]
        + ", FP64) + tet-shape penalty (P1Q3 samples, no orientation weight, contact_stiffness and normal_smoothing "
        "of the recipe)"
        + (
            " + tet-tet penalty (PRD decision 4: 0.5 weight per direction, g = d - eps)"
            if tet_k > 0
            else "; tet-tet penalty is zero (tet contact off)"
        )
        + ("; driven plates are external and excluded" if "plate_bodies" in topo else ""),
        "energy_initial_J": float(total[0]),
        "energy_final_J": float(total[-1]),
        "frames": count,
    }
    diagnostics.update(available)
    if not multi:
        diagnostics["single_body"] = "one tet body: intersection, intrusion and DCD criteria do not apply"
    base.update(verdict=verdict, gates=results, diagnostics=diagnostics)
    series = {
        "step": steps,
        "strict_intersections": intersections,
        "intrusion_peak": intrusion_peak,
        "inside_samples": inside_samples,
        "relative_approach": approach,
        "min_det_f": min_det_f,
        "kinetic": kinetic,
        "potential": potential,
        "elastic": elastic,
        "shape_penalty": shape_energy,
        "tet_penalty": tet_energy,
        "total_energy": total,
    }
    return base, series


def bind_verdict(criteria, gates_path):
    """Record the gates file and demote a PASS judged by non-canonical gates or by a modified judge."""
    gates_path = Path(gates_path)
    criteria["gates_file"] = str(gates_path)
    criteria["gates_sha256"] = hashlib.sha256(gates_path.read_bytes()).hexdigest()
    criteria["gates_canonical"] = gates_path.resolve() == FROZEN_GATES.resolve()
    if criteria["verdict"] == "PASS":
        if not criteria["gates_canonical"]:
            criteria["verdict"] = "NON_CANONICAL_GATES"
        elif criteria["evaluator"].get("file_status") != "":
            criteria["verdict"] = "DIRTY_JUDGE"
    return criteria


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gates", type=Path, default=FROZEN_GATES)
    parser.add_argument("--output", type=Path, help="criteria.json path; defaults inside the run directory")
    args = parser.parse_args(argv)
    if not args.gates.is_file():
        raise SystemExit(f"Gates file {args.gates} does not exist; pass --gates explicitly")
    gates = json.loads(args.gates.read_text())
    criteria, series = evaluate(load_run(args.run), gates)
    bind_verdict(criteria, args.gates)
    output = args.output or args.run / "criteria.json"
    write_json(output, criteria)
    if series:
        np.savez_compressed(output.with_name(output.stem + "-series.npz"), **series)
    print(json.dumps({"verdict": criteria["verdict"], "gates": criteria["gates"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
