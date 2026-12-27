# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Judge a recorded P9e multi-tet run offline in FP64 NumPy: intersection, intrusion, force, energy, det F.

    python -m scripts.monolithic_reference.tet_contact_criteria <run dir> [--gates <json>] [--output <json>]

Independent of the solver: boundary triangles, samples, distances, signs, energies and
forces are recomputed here from the recorded topology and published frames.

- Strict intersection: every pair of boundary triangles of different tet bodies whose
  bounding boxes overlap, FP64 signed-volume orientation tests (an edge strictly crosses
  the other triangle's interior). These are not exact predicates: configurations within
  rounding of degenerate (touching, coplanar) may be classified either way. Touching and
  coplanar contact are not strict intersections.
- Envelope intrusion: exact signed distance d of each sample (P1Q3 points and boundary
  vertices, reported apart) to the closed boundary of every other body (nearest point on
  the triangles, sign by generalized winding number); intrusion ``max(0, eps - d)``.
- Tet-tet penalty energy: the solver's law on the solver's samples, recomputed here: P1Q3
  and boundary-vertex samples with the alpha weight rule, the soft-minimum distance of
  ``tet_contact_oracle.soft_min_batch`` signed by winding number, the C-IE penalty of
  d - eps. Its constants (alpha, direction weight, kappa, window, terms, taper, thickness,
  stiffness, smoothing) come from the solver's resolved tet contact configuration recorded
  in the manifest (``tet_contact_config``), checked against the constants of
  ``tet_contact.py`` at the run's commit and against the method file; a missing or
  differing record makes the energy NOT_AVAILABLE and the verdict TET_IDENTITY_MISMATCH.
- Force balance (E1): vertical tet-contact force on the bottom body over the hold phase,
  from the published split field when present, else total contact force by momentum
  balance minus the published shape-contact force (valid only while the published
  contact force excludes tet-tet forces, i.e. tet contact off or not yet published).
- Energy: kinetic + gravity + elastic (recipe material model) + tet-shape penalty +
  tet-tet penalty (+ driven plates' kinetic and PD spring energy in E2), frame-to-frame
  increments in the gates file's undriven phases.

A quantity that the record cannot support is reported as NOT_AVAILABLE with its reason;
nothing is filled in, and a gate of the scene left NOT_AVAILABLE fails the run. Gate values
come from a gates file whose fields the judge must all understand (an unknown field is an
error). Step rows that do not match the summary (one per attempted request, published steps
1..N, one frame each) make the verdict BROKEN_RECORD. PASS also needs frozen gates, the
canonical frozen recipe of the scene (content and hash), tet contact enabled in E1-E3, the
canonical frozen method file (content and hash), the method thickness equal to the gates'
eps_m, the tet-tet law bound (``tet_contact_identity``), a clean source tree and the
runner's newton import from that tree (``qualification``); otherwise the verdict names the
first missing condition. ``bind_verdict`` demotes a PASS judged by gates other than the
pinned frozen bytes at the frozen path, or by a judge whose files (this module and the
modules it imports) are modified. ``--negative-control-of <acceptance run>`` judges a
tet-contact-off run as that run's negative control (``negative_control``). The verdict is reported with precision, device and graph mode;
only FP32 CUDA production-graph runs whose step rows show graph replays growing are acceptance runs (PRD
section 5): every other configuration
that meets all conditions gets PASS_DIAGNOSTIC, never PASS.
"""

import argparse
import ast
import hashlib
import importlib
import itertools
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import tet_contact_oracle
from .cloth_contact_run import write_json

FIXTURES = Path(__file__).with_name("fixtures")
FROZEN_GATES = FIXTURES / "tet_contact_gates_frozen_v2.json"
FROZEN_METHOD = FIXTURES / "tet_contact_method_frozen_v1.json"
# The frozen gates' bytes (v2, user approval 2026-12-03: the energy allowance without the gravity origin, plus the
# phase's net change; v1 of 2026-11-23 stays for history): a canonical verdict needs this content at the frozen path.
FROZEN_GATES_SHA256 = "e862128748d5f1edb4e7b62b9ceb8dbd010c5ffe40913af01fad378a3bc780cd"
# The frozen method's bytes (user approval 2026-11-30, K12: k = 9.6e7): a canonical method needs this content.
FROZEN_METHOD_SHA256 = "6db855506788b563637d3160db2c6af0180c13552a22b7be953477746d10b7b7"
# Fields of a gates file the judge understands; any other field is an error, not ignored.
GATE_FIELDS = {
    "schema_version": None,
    "status": None,
    "description": None,
    "eps_m": None,
    "hard_failure_max": None,
    "strict_intersection": {"scenes", "max", "definition"},
    "envelope_intrusion": {"scenes", "peak_max_eps_fraction", "definition"},
    "min_det_f": {"min", "definition"},
    "force_balance": {"scenes", "delta", "definition"},
    "energy": {
        "phases",
        "frame_increment_abs_J",
        "frame_increment_rel",
        "relative_basis",
        "net_increase",
        "definition",
    },
    "dcd": {"scenes", "definition"},
    "diagnostics": None,
}
# Frozen recipes (user approval 2026-11-21; E3 v2 2026-11-30) and their pinned sha256: a PASS needs both the pinned
# bytes on disk and the same content recorded in the run manifest. E3 v1 (5 mm drops) stays for the tet-contact-off
# bitwise trace; its top layer landed on the rebounding bottom layer beyond the DCD limit.
_E1 = ("tet_contact_e1_stack_frozen_v1.json", "a740d889abade1fee7750c3c97f225f4d2e72abce0944406e96c1393973ca292")
_E2 = ("tet_contact_e2_balls_frozen_v1.json", "b9b2040b7dbe464c8847a396395670a71026aacf66b30824d6910b3c2bba275a")
_E3 = ("tet_contact_e3_bin_frozen_v2.json", "800ba265d1ffa5f6590992840c3ef98f4f4f689125bca86c157f1dcf9fc66ec1")
_SINGLE = ("tet_contact_single_frozen_v1.json", "bb519f3b21b1ed2cc38995be27593cab94141087849eb4a07aacbe5ab51ba80e")
CANONICAL_RECIPES = {"E1": _E1, "E2": _E2, "E3": _E3, "single-cube": _SINGLE, "single-ball": _SINGLE}
GATED_SCENES = ("E1", "E2", "E3")
# P1Q3 quadrature of a boundary triangle: barycentric (2/3, 1/6, 1/6) and its two rotations.
P1Q3 = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
# Outward faces of a positively oriented tet (a, b, c, d), as in monolithic_soft_ball._validate_volume.
TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
CHUNK = 1 << 18
# Recorded tet contact configuration key -> (solver module, constant) at the run's commit.
_TET = "newton/_src/solvers/monolithic/tet_contact.py"
_TET_GEOMETRY = "newton/_src/solvers/monolithic/tet_contact_geometry.py"
TET_CONSTANTS = {
    "vertex_fraction": (_TET, "VERTEX_FRACTION"),
    "direction_weight": (_TET_GEOMETRY, "DIRECTION_WEIGHT"),
    "distance_smoothing": (_TET, "DISTANCE_SMOOTHING"),
    "distance_window": (_TET, "DISTANCE_WINDOW"),
    "distance_terms": (_TET, "DISTANCE_TERMS"),
    "distance_taper": (_TET, "DISTANCE_TAPER"),
    "support_width": (_TET, "SUPPORT_WIDTH"),
}
# Method file keys the solver takes as given (its resolved value must equal the file's when the file states it).
TET_METHOD_KEYS = ("normal_stiffness", "thickness", "candidate_padding", "normal_smoothing")


def not_available(reason):
    return {"status": "NOT_AVAILABLE", "reason": reason}


# ---- geometry (FP64, vectorized) ------------------------------------------------------------


def orient(a, b, c, d):
    """Signed volume x 6 of (a, b, c, d): positive when d lies on the side of (b - a) x (c - a)."""
    return np.einsum("...i,...i->...", b - a, np.cross(c - a, d - a))


def _edge_crosses(p, q, a, b, c):
    """Edge pq strictly crosses the interior of triangle abc (rows), by FP64 signed volumes (not exact predicates)."""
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
        # Boundary vertices (the solver's vertex samples) and the third of the rest area of their triangles.
        self.vertices = np.unique(self.triangles)
        self.vertex_area = np.zeros(len(self.vertices))
        np.add.at(
            self.vertex_area, np.searchsorted(self.vertices, self.triangles).ravel(), np.repeat(self.rest_area / 3, 3)
        )

    def tri_points(self, x):
        return x[self.triangles]

    def samples(self, x):
        tri = x[self.triangles][self.sample_triangle]
        return np.einsum("si,sij->sj", self.sample_bary, tri)

    def dcd_samples(self, x):
        """The solver's sample points of both kinds (P1Q3 points, then boundary vertices) for the DCD approach."""
        return np.vstack([self.samples(x), x[self.vertices]])

    def tet_samples(self, x, fraction):
        """The solver's tet-tet samples and weights under the alpha rule: {"p1q3": (points, weights), "vertex":
        (points, weights)}, weights (1 - alpha) A_t / 3 per P1Q3 point and alpha sum_{t at v} A_t / 3 per vertex
        (before the direction weight)."""
        return {
            "p1q3": (self.samples(x), (1.0 - fraction) * self.sample_weight),
            "vertex": (x[self.vertices], fraction * self.vertex_area),
        }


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

    Distances are computed against the triangles whose boxes, inflated by ``reach``, overlap the points'
    box; every other triangle is farther than ``reach`` from every point. Returns (d, nearest triangle,
    barycentrics, inside, deep). A point whose nearest candidate lies beyond ``reach`` keeps that candidate
    distance, which is then an UPPER bound of its true distance; for an inside (deep) point the resulting
    depth and intrusion are upper bounds as well.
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


def sample_distances(body_a, body_b, x, reach, points=None):
    """Signed distances of body_a's samples (``points``, default its P1Q3 points) within ``reach`` of body_b's box
    to body_b's closed surface.

    Returns (sample ids, signed d [m], nearest triangle, barycentrics, inside flags, deep flags).
    """
    samples = body_a.samples(x) if points is None else points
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
    for key in ("x", "v", "contact_particle_force", "tet_contact_particle_force", "body_q", "body_qd"):
        if key in frames:
            frames[key] = frames[key].astype(float)
    if frames["step"][0] != 0 or np.any(np.diff(frames["step"]) != 1):
        raise ValueError("Recorded frames are not a contiguous step sequence from the initial state")
    steps_path = directory / "steps.jsonl"
    steps = [json.loads(line) for line in steps_path.read_text().splitlines()] if steps_path.is_file() else []
    return SimpleNamespace(manifest=manifest, summary=summary, topology=topology, frames=frames, steps=steps)


def judge_files():
    here = Path(__file__).resolve().parent
    # This file and every module it imports: a changed definition anywhere shows in the judge's identity.
    return [
        Path(__file__).resolve(),
        here / "cloth_contact_run.py",
        here / "tet_contact_oracle.py",
        here / "tet_contact_scenes.py",
    ]


_OPERATORS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def _constant_values(source):
    """Module-level numeric constants of a Python source: plain number literals and +, -, *, / of numbers and
    constants defined earlier (the forms tet_contact.py uses)."""
    values = {}

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        raise ValueError("not a numeric constant expression")

    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = value(node.value)
            except (ValueError, KeyError, ZeroDivisionError):
                pass
    return values


def committed_tet_constants(manifest):
    """The tet contact module constants (``TET_CONSTANTS``) at the run's commit, read with ``git show`` in the
    recorded source tree; (constants, None) or (None, reason)."""
    source, sha = manifest.get("source"), manifest.get("source_sha")
    if not source or not sha:
        return None, "the manifest records no source tree or commit"
    values = {}
    # A retired source worktree is gone; the commit still lives in the object store shared with the judge's tree.
    repository = source if Path(source).is_dir() else str(Path(__file__).resolve().parents[2])
    for path in sorted({path for path, _ in TET_CONSTANTS.values()}):
        try:
            text = subprocess.check_output(
                ["git", "show", f"{sha}:{path}"], cwd=repository, text=True, stderr=subprocess.PIPE
            )
        except (OSError, subprocess.CalledProcessError) as failure:
            detail = getattr(failure, "stderr", None) or str(failure)
            return None, f"cannot read {path} at {sha} in {repository}: {detail.strip()}"
        values[path] = _constant_values(text)
    missing = [f"{path}:{name}" for path, name in TET_CONSTANTS.values() if name not in values[path]]
    if missing:
        return None, f"no numeric constant {missing} at {sha}"
    return {key: values[path][name] for key, (path, name) in TET_CONSTANTS.items()}, None


def tet_contact_identity(manifest):
    """Bind the tet-tet law the judge recomputes: (config, None) with the solver's resolved configuration recorded
    in the manifest, or (None, reason) when tet contact is on and that record is missing, lacks a constant, differs
    from the constants at the run's commit or from the method file. Tet contact off: (None, None)."""
    if manifest["arguments"].get("tet_contact") != "method":
        return None, None
    config = manifest.get("tet_contact_config")
    if not isinstance(config, dict):
        return None, "tet contact on, but the manifest records no resolved solver configuration (tet_contact_config)"
    keys = (*TET_CONSTANTS, *TET_METHOD_KEYS)
    absent = [key for key in keys if not isinstance(config.get(key), (int, float)) or isinstance(config.get(key), bool)]
    if absent:
        return None, f"the recorded tet_contact_config lacks numeric {absent}"
    committed, reason = committed_tet_constants(manifest)
    if committed is None:
        return None, reason
    differing = {key: (config[key], committed[key]) for key in TET_CONSTANTS if config[key] != committed[key]}
    if differing:
        return None, f"recorded tet_contact_config differs from the constants at the run's commit: {differing}"
    method = (manifest.get("method") or {}).get("tet_contact") or {}
    differing = {
        key: (config[key], method[key])
        for key in TET_METHOD_KEYS
        if key in method and float(method[key]) != config[key]
    }
    if differing:
        return None, f"recorded tet_contact_config differs from the method file: {differing}"
    if "normal_smoothing" not in method:
        # The solver then takes the recipe's solver normal_smoothing (the runner passes it to SolverMonolithic).
        smoothing = ((manifest.get("recipe") or {}).get("solver") or {}).get("normal_smoothing")
        if smoothing is None or float(smoothing) != config["normal_smoothing"]:
            return None, (
                f"recorded tet_contact normal_smoothing {config['normal_smoothing']} is not the recipe's solver "
                f"normal_smoothing {smoothing} (the method omits it)"
            )
    return config, None


def tet_tet_penalty(src, dst, x, reach, config):
    """The solver's tet-tet penalty energy [J] of src's samples against dst at positions x: per sample
    direction_weight * weight * penalty(s D - eps), D the soft minimum (``soft_min_batch``) over dst's boundary
    triangles near the samples, s the winding-number sign. Only samples that can be loaded (unsigned d_min below
    eps + smoothing + kappa log terms, or inside) enter; others carry no energy."""
    eps, k, smoothing = config["thickness"], config["normal_stiffness"], config["normal_smoothing"]
    kappa, window = config["distance_smoothing"], config["distance_window"]
    terms, taper = int(config["distance_terms"]), config["distance_taper"]
    reach_loaded = eps + smoothing + kappa * np.log(terms)
    # A loaded outside sample (|d| < reach_loaded) has every triangle of its soft-min window within reach_loaded +
    # window kappa, so boxes inflated by this pad hold them all, also when the method's smoothing exceeds the padding.
    pad = max(reach, reach_loaded + window * kappa)
    tb = dst.tri_points(x)
    lo, hi = tb.min(axis=1), tb.max(axis=1)
    energy = 0.0
    for points, weights in src.tet_samples(x, config["vertex_fraction"]).values():
        near = np.flatnonzero(_overlap(points, points, *_aabb(tb), pad=pad))
        if not len(near):
            continue
        d, _, _, inside, _ = surface_signed_distance(points[near], tb, pad)
        loaded = near[inside | (np.abs(d) < reach_loaded)]
        if not len(loaded):
            continue
        candidates = np.flatnonzero(_overlap(lo, hi, *_aabb(points[loaded]), pad=pad))
        if not len(candidates):
            # No triangle near any loaded sample: only samples deep inside are left, and every triangle becomes a
            # candidate (as in surface_signed_distance), so the result is defined. An inside sample deeper than pad -
            # window kappa can also have an incomplete window when shallow samples bring candidates. Neither is the
            # solver's value (the solver uses its frozen candidates and puts no force on a sample that has none), but
            # every inside sample has intrusion eps + depth > 0.5 eps, so its frame already fails the intrusion gate
            # and the energy of inside samples never decides a PASS.
            candidates = np.arange(len(tb))
        result = tet_contact_oracle.soft_min_batch(
            points[loaded], tb[candidates], kappa=kappa, window=window, terms=terms, taper=taper
        )
        sign = np.where(winding_number(points[loaded], tb) > 0.5, -1.0, 1.0)
        energy += float(
            np.sum(config["direction_weight"] * weights[loaded] * penalty(sign * result["D"] - eps, k, smoothing))
        )
    return energy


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
        # The newton package the judge itself imports (through tet_contact_scenes and cloth_contact_run).
        "newton": str(Path(importlib.import_module("newton").__file__).resolve()),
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


def pd_potential(error, ke, effort):
    """Stored energy [J] of a joint PD spring whose force is clamped to +-effort (Huber in ke * error).

    The solver's joint term (articulation.py ``_joint_variation``) applies clamp(u, -effort, effort) with
    u = ke e + kd (v - v_target) and the per-step incremental energy u^2 / (2a) below the clamp and
    effort (|u| - effort / 2) / a above it, a = ke + kd / h. Its passive stored part is the same form with
    kd = 0: ke e^2 / 2 for ke |e| < effort, else effort (|e| - effort / (2 ke)). With a stationary target the
    power balance d/dt[phi(e)] - F e' = e' (clamp(ke e) - clamp(ke e + kd e')) <= 0, because clamp is
    monotone and kd >= 0, so balls + plates + phi cannot gain energy.
    """
    e = np.abs(np.asarray(error, dtype=float))
    return np.where(ke * e < effort, 0.5 * ke * e * e, effort * (e - effort / (2 * ke)))


def plate_energy(recipe, frames, dt, plate_bodies):
    """Kinetic energy [J] and clamped PD spring energy [J] of the E2 plates per frame.

    ``plate_bodies`` are the plates' Model body indices (topology ``plate_bodies``), in the recipe's plate
    order. The prismatic joint keeps the angular velocity zero, so the kinetic energy is m |body_qd|^2 / 2
    over all six components. See ``pd_potential`` for the spring term.
    """
    from .tet_contact_scenes import plate_inward  # noqa: PLC0415

    spec = recipe["plates"]
    axis = np.asarray(spec["axis"], dtype=float)
    centers = np.asarray(spec["centers_m"], dtype=float)
    mass, ke, effort = float(spec["mass_kg"]), float(spec["pd"]["ke"]), float(spec["pd"]["effort_limit"])
    signs = np.where(centers @ axis > 0, -1.0, 1.0)
    plate_bodies = [int(b) for b in plate_bodies]
    if len(plate_bodies) != len(centers):
        raise ValueError("Recorded plate bodies do not match the recipe plates")
    kinetic, spring = np.zeros(len(frames["step"])), np.zeros(len(frames["step"]))
    for k, step in enumerate(frames["step"]):
        u, _ = plate_inward(recipe, float(step) * dt)
        for body, center, sign in zip(plate_bodies, centers, signs, strict=True):
            q = float((frames["body_q"][k][body][:3] - center) @ axis)
            kinetic[k] += 0.5 * mass * float(np.sum(np.asarray(frames["body_qd"][k][body], dtype=float) ** 2))
            spring[k] += float(pd_potential(q - sign * u, ke, effort))
    return kinetic, spring


def relative_approach(src, dst, x_prev, x_now, reach, previous_ids, near_now=None):
    """Largest normal approach [m] of src samples (both kinds, ``Body.dcd_samples``) toward dst between two
    frames, and the near samples now.

    Samples within ``reach`` of dst's surface in either frame are compared; the approach is the decrease
    of their signed distance (positive = moving toward or into dst), so a sample that tunnels from just
    outside to deep inside within one step is caught. Both distances are exact: a sample within ``reach``
    in one frame is within ``reach`` plus the largest motion of the src samples and dst vertices between
    the frames in the other, so candidate boxes inflated by that pad hold its nearest triangle. (Inflated
    by ``reach`` alone, a sample beyond reach in one frame kept an upper-bound distance there.)
    """
    if near_now is None:
        ids_now, d_now, *_ = sample_distances(src, dst, x_now, reach, points=src.dcd_samples(x_now))
        near_now = ids_now[np.abs(d_now) <= reach]
    union = np.union1d(near_now, previous_ids).astype(np.int64)
    if not len(union):
        return 0.0, near_now
    before, after = src.dcd_samples(x_prev)[union], src.dcd_samples(x_now)[union]
    tri_before, tri_after = dst.tri_points(x_prev), dst.tri_points(x_now)
    motion = float(np.max(np.linalg.norm(after - before, axis=1))) + float(
        np.max(np.linalg.norm(tri_after - tri_before, axis=2))
    )
    a, *_ = surface_signed_distance(before, tri_before, reach + motion)
    b, *_ = surface_signed_distance(after, tri_after, reach + motion)
    return float(max(0.0, np.max(a - b))), near_now


def captured_graph_replays(row):
    """Cumulative replays of already captured graphs in one step row: ``graph_replays - graph_captures``.

    ``graph_replays`` in a row is the solver's cumulative launch count, which includes the launch right after each
    capture (segment_graph.py); ``graph_captures`` is the cumulative capture count."""
    return int(row.get("graph_replays") or 0) - int(row.get("graph_captures") or 0)


def graph_replay_growth(rows):
    """Measured CUDA graph replay evidence of the step rows: (grows, first, last, decreasing rows, broken rows).

    The evidence is the cumulative count of replays of already captured graphs (``captured_graph_replays``): it
    grows when it is larger at the last row than at the first and never decreases (a cumulative counter that drops
    means a broken or mixed record). A row with fewer launches than captures is a broken record as well (every capture is
    launched once), and so is any record that contains one. A strict increase on every step is not required:
    whether every step enters a captured segment (e.g. a step accepted at the predictor without a linear solve) has
    not been measured on CUDA yet (P9e PR0 ran on CPU only).
    """
    counts = [captured_graph_replays(r) for r in rows]
    if not counts:
        return False, 0, 0, 0, 0
    decreasing = sum(1 for a, b in itertools.pairwise(counts) if b < a)
    broken = sum(1 for c in counts if c < 0)
    return counts[-1] > counts[0] and decreasing == 0 and broken == 0, counts[0], counts[-1], decreasing, broken


def _default_preconditioner(value):
    """Whether a run's ``--preconditioner`` request (None when the runner had none) is the default block Jacobi."""
    if value in (None, ""):
        return True
    parsed = json.loads(value) if str(value).strip()[:1] in ("{", '"') else str(value).strip()
    return (parsed if isinstance(parsed, dict) else {"method": parsed}) == {"method": "block_jacobi"}


def acceptance_configuration(arguments, rows=None):
    """Whether a run used the PRD acceptance configuration: FP32, CUDA, the default block Jacobi preconditioner and
    production graphs actually replayed.

    The ``--graph`` request alone is not evidence: the step rows (steps.jsonl) must show the cumulative count of
    replays of captured graphs (launches minus captures) growing over the run (``graph_replay_growth``).
    Without rows only the requested configuration is checked.
    """
    requested = (
        arguments.get("precision") == "fp32"
        and str(arguments.get("device", "")).startswith("cuda")
        and bool(arguments.get("graph"))
        and _default_preconditioner(arguments.get("preconditioner"))
    )
    if rows is None:
        return requested
    return requested and graph_replay_growth(rows)[0]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def passing_verdict(arguments, rows):
    """PASS for the PRD acceptance configuration (FP32 CUDA production graph with measured replays in the step
    rows); PASS_DIAGNOSTIC otherwise."""
    return "PASS" if acceptance_configuration(arguments, rows) else "PASS_DIAGNOSTIC"


def check_gates(gates):
    """Raise ValueError naming every gates-file field the judge does not understand (a gate it would ignore)."""
    unknown = [key for key in gates if key not in GATE_FIELDS]
    for key, fields in GATE_FIELDS.items():
        if fields is not None and isinstance(gates.get(key), dict):
            unknown += [f"{key}.{field}" for field in gates[key] if field not in fields]
    if unknown:
        raise ValueError(f"Gates file has fields the judge does not understand: {unknown}")
    energy = gates.get("energy") or {}
    for field, allowed in (("relative_basis", ("without_gravity",)), ("net_increase", ("frame_tolerance",))):
        if field in energy and energy[field] not in allowed:
            raise ValueError(f"Gates file energy.{field} is {energy[field]!r}; the judge understands {list(allowed)}")


def step_record_problems(run):
    """Integrity of the record: one step row per attempted request, the published rows' steps exactly
    1 .. published_steps in order (a deleted, duplicated or reordered row is named), one frame per published step,
    and for a gated scene (E1-E3) a topology with the recipe's number of bodies."""
    summary, rows = run.summary, run.steps
    problems = []
    published = summary.get("published_steps")
    if published is None:
        return ["summary records no published_steps"]
    attempted = summary.get("attempted_requests")
    if attempted is None:
        problems.append("summary records no attempted_requests")
    elif len(rows) != attempted:
        problems.append(f"{len(rows)} step rows for {attempted} attempted requests")
    scene = (run.manifest.get("arguments") or {}).get("scene")
    if scene in GATED_SCENES and run.topology is not None:
        expected = len((run.manifest.get("recipe") or {}).get("bodies") or [])
        decoded = len(run.topology["particle_ranges"])
        if decoded != expected:
            problems.append(f"the topology decodes to {decoded} bodies for the recipe's {expected}")
    steps = [r.get("step") for r in rows if r.get("publication_status") in ("CONVERGED", "STOPPED_ACCEPTED")]
    if steps != list(range(1, published + 1)):
        problems.append(f"published step rows {steps[:5]}... ({len(steps)}) are not steps 1..{published}")
    if run.frames is not None and len(run.frames["step"]) != published + 1:
        problems.append(f"{len(run.frames['step']) - 1} recorded frames for {published} published steps")
    return problems


def newton_from_source(manifest):
    """The runner's newton import (``environment.newton``) is the recorded source tree's newton/__init__.py."""
    imported = (manifest.get("environment") or {}).get("newton")
    source = manifest.get("source")
    if not imported or not source:
        return False
    return Path(imported).resolve() == (Path(source) / "newton/__init__.py").resolve()


def configuration_bound(manifest):
    """What ran, not only what was asked: the solver's precision and the model's device recorded by the runner equal
    the arguments."""
    arguments = manifest.get("arguments") or {}
    return bool(
        manifest.get("solver_precision") == arguments.get("precision")
        and str(manifest.get("device")) == str(arguments.get("device"))
    )


def negative_control(criteria, manifest, acceptance_dir):
    """Judge a tet-contact-off run as the negative control of an acceptance run: same source commit, recipe bytes and
    configuration (scene, precision, device, graph), both runs' recorded solver precision and device equal their
    arguments, both trees clean and unchanged during the run, both runs
    importing newton from their source tree, this run with tet contact off and judged by a clean judge on the
    canonical gates (``bind_verdict`` first) with an intact record; confirmed when its bodies strictly intersect
    (what the acceptance run's contact prevents). Returns the record to store."""
    acceptance_dir = Path(acceptance_dir)
    accepted = json.loads((acceptance_dir / "manifest.json").read_text())

    def clean(m):
        return (
            m.get("git_status") == ""
            and not m.get("untracked_files_sha256")
            and m.get("source_files_changed_during_run") == []
        )

    configuration = ("scene", "precision", "device", "graph")
    conditions = {
        "tet_contact_off": manifest["arguments"].get("tet_contact") == "off",
        "acceptance_tet_contact_on": accepted["arguments"].get("tet_contact") == "method",
        "same_source_sha": manifest.get("source_sha") == accepted.get("source_sha"),
        "same_recipe_sha256": manifest.get("recipe_sha256") == accepted.get("recipe_sha256"),
        "same_scene": manifest["arguments"].get("scene") == accepted["arguments"].get("scene"),
        "same_configuration": all(
            manifest["arguments"].get(key) == accepted["arguments"].get(key) for key in configuration
        ),
        "configuration_bound": configuration_bound(manifest) and configuration_bound(accepted),
        "clean_trees": clean(manifest) and clean(accepted),
        "newton_from_source": newton_from_source(manifest) and newton_from_source(accepted),
        "clean_judge": (criteria.get("evaluator") or {}).get("file_status") == "",
        "canonical_gates": criteria.get("gates_canonical") is True,
        "intact_record": criteria.get("record_problems") == [],
        "strict_intersections": int(criteria.get("diagnostics", {}).get("strict_intersection_pairs_max") or 0) > 0,
    }
    confirmed = all(conditions.values())
    return {
        "verdict": "NEGATIVE_CONTROL_CONFIRMED" if confirmed else "NEGATIVE_CONTROL_NOT_CONFIRMED",
        "acceptance_run": str(acceptance_dir.resolve()),
        "acceptance_source_sha": accepted.get("source_sha"),
        "conditions": conditions,
        "proves": "without tet contact the bodies of this recipe strictly intersect at this commit, so the "
        "acceptance run's zero-intersection result is due to the contact",
    }


def qualification(scene, gates, manifest, *, frozen_method=None, fixtures=None):
    """Identity conditions a PASS needs, in P9c ladder order; returns (first failed label or None, details)."""
    frozen_method = FROZEN_METHOD if frozen_method is None else Path(frozen_method)
    fixtures = FIXTURES if fixtures is None else Path(fixtures)
    arguments = manifest["arguments"]
    method_on = arguments.get("tet_contact") == "method"
    recipe = manifest.get("recipe") or {}
    name, pinned = CANONICAL_RECIPES[scene]
    recipe_file = fixtures / name
    recipe_canonical = (
        recipe_file.is_file()
        and _sha256(recipe_file) == pinned
        and manifest.get("recipe_sha256") == pinned
        and recipe == json.loads(recipe_file.read_text())
    )
    method = manifest.get("method")
    method_canonical = (
        method_on
        and frozen_method.is_file()
        and _sha256(frozen_method) == FROZEN_METHOD_SHA256
        and manifest.get("method_sha256") == FROZEN_METHOD_SHA256
        and method == json.loads(frozen_method.read_text())
    )
    eps_consistent = method is None or float(method["tet_contact"]["thickness"]) == float(gates["eps_m"])
    source_clean = (
        manifest.get("git_status") == ""
        and not manifest.get("untracked_files_sha256")
        and manifest.get("source_files_changed_during_run") == []
    )
    _config, identity_reason = tet_contact_identity(manifest)
    details = {
        "gates_frozen": gates.get("status") == "frozen",
        "recipe_frozen": recipe.get("status") == "frozen",
        "recipe_canonical": bool(recipe_canonical),
        "recipe_canonical_file": str(recipe_file),
        "recipe_pinned_sha256": pinned,
        "method_on_or_ungated": method_on or scene not in GATED_SCENES,
        "method_canonical_or_off": bool(method_canonical) or not method_on,
        "method_canonical_file": str(frozen_method),
        "eps_consistent": bool(eps_consistent),
        "tet_identity_bound": identity_reason is None,
        "source_clean": bool(source_clean),
        "newton_from_source": newton_from_source(manifest),
        "configuration_bound": configuration_bound(manifest),
    }
    if identity_reason is not None:
        details["tet_identity_reason"] = identity_reason
    ladder = (
        ("gates_frozen", "PASS_ON_DRAFT_GATES"),
        ("recipe_frozen", "NOT_FROZEN_RECIPE"),
        ("recipe_canonical", "NON_CANONICAL_RECIPE"),
        ("method_on_or_ungated", "METHOD_OFF"),
        ("method_canonical_or_off", "NOT_FROZEN_METHOD"),
        ("eps_consistent", "EPS_MISMATCH"),
        ("tet_identity_bound", "TET_IDENTITY_MISMATCH"),
        ("source_clean", "DIRTY_SOURCE"),
        ("newton_from_source", "FOREIGN_NEWTON"),
        ("configuration_bound", "CONFIGURATION_MISMATCH"),
    )
    failed = next((label for key, label in ladder if not details[key]), None)
    return failed, details


def evaluate(run, gates):
    """Compute every criterion of ``gates`` on a loaded run; returns (criteria, per-frame series)."""
    check_gates(gates)
    manifest, summary = run.manifest, run.summary
    recipe = manifest["recipe"]
    scene = manifest["arguments"]["scene"]
    method_on = manifest["arguments"].get("tet_contact") == "method"
    rows = [r for r in run.steps if "nonlinear_iterations" in r]
    accepted_configuration = acceptance_configuration(manifest["arguments"], rows)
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
        "runner_newton": (manifest.get("environment") or {}).get("newton"),
        "recipe_sha256": manifest.get("recipe_sha256"),
        "recipe_status": recipe.get("status"),
        "method_sha256": manifest.get("method_sha256"),
        "acceptance_configuration": accepted_configuration,
        # Replays of captured graphs (launches minus captures), not raw launches.
        "graph_replays_measured": max((captured_graph_replays(r) for r in rows), default=0),
        "graph_replay_growth": dict(
            zip(("grows", "first", "last", "decreasing_rows", "broken_rows"), graph_replay_growth(rows), strict=True)
        ),
        "verdict_scope": "acceptance (FP32 CUDA production graph, replays measured)"
        if accepted_configuration
        else "diagnostic: not the PRD acceptance configuration (FP32 CUDA production graph with measured replays)",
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
    intrusion_kind = {"p1q3": np.zeros(count), "vertex": np.zeros(count)}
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
    # The tet-tet law: the solver's resolved configuration, bound to the run's commit and the method file.
    tet_config, tet_identity_reason = tet_contact_identity(manifest)
    tet_law_bound = tet_identity_reason is None
    previous_near = {}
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
            near_now = {}
            for src, dst in ((a, b), (b, a)):
                ids, d, _, _, _, _ = sample_distances(src, dst, x, reach, points=src.dcd_samples(x))
                near_now[(src.index, dst.index)] = ids[np.abs(d) <= reach]
                # Intrusion on the solver's two sample kinds (exact distance), reported apart.
                tb = dst.tri_points(x)
                for kind, (points, _weights) in src.tet_samples(x, 0.0).items():
                    near = np.flatnonzero(_overlap(points, points, *_aabb(tb), pad=reach))
                    if not len(near):
                        continue
                    d, _, _, inside, deep = surface_signed_distance(points[near], tb, reach)
                    peak = float(np.max(np.maximum(0.0, eps - d)))
                    intrusion_kind[kind][k] = max(intrusion_kind[kind][k], peak)
                    intrusion_peak[k] = max(intrusion_peak[k], peak)
                    inside_samples[k] += int(inside.sum())
                    deep_samples[k] += int(deep.sum())
                    min_signed[k] = min(min_signed[k], float(d.min()))
                if tet_config is not None:
                    tet_energy[k] += tet_tet_penalty(src, dst, x, reach, tet_config)
            for src, dst in ((a, b), (b, a)):
                key = (src.index, dst.index)
                if k > 0:
                    previous = previous_near.get(key, np.empty(0, dtype=np.int64))
                    value, _ = relative_approach(
                        src, dst, frames["x"][k - 1], x, reach, previous, near_now=near_now[key]
                    )
                    approach[k] = max(approach[k], value)
                previous_near[key] = near_now[key]
    plates = recipe.get("kind") == "plates"
    plate_kinetic, plate_spring = (
        plate_energy(recipe, frames, dt, topo["plate_bodies"]) if plates else (np.zeros(count), np.zeros(count))
    )
    total = kinetic + potential + elastic + shape_energy + tet_energy + plate_kinetic + plate_spring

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
            # Deep samples (inside, nearest candidate beyond eps + padding) have upper-bound depths.
            "upper_bound": bool(deep_samples.any()),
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
                ratios, reactions, momentum = [], [], []
                for n in window:
                    if split:
                        f_bottom = frames["tet_contact_particle_force"][n][bottom].sum(axis=0)
                        f_upper = frames["tet_contact_particle_force"][n][supported].sum(axis=0)
                        # Independent of the published split: the supported bodies' momentum balance minus the
                        # published shape-contact part (contact_particle_force includes the tet-tet force).
                        shape = (
                            frames["contact_particle_force"][n][supported]
                            - frames["tet_contact_particle_force"][n][supported]
                        ).sum(axis=0)
                        momentum.append(
                            (
                                momentum_contact_force(
                                    mass[supported],
                                    frames["v"][n - 1][supported],
                                    frames["v"][n][supported],
                                    dt,
                                    gravity,
                                )
                                - shape
                            )[2]
                            / weight
                        )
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
                    # Diagnostic, not gated: the momentum balance of the supported bodies (frame velocities) against
                    # the published split field; how close they must agree has no measured basis yet (E1 is the
                    # known failure P9e-STACK-01).
                    "momentum_reaction_ratio_mean": float(np.mean(momentum)) if momentum else None,
                    "momentum_minus_split_ratio": float(np.mean(momentum) - np.mean(reactions)) if momentum else None,
                    "weight_N": weight,
                    "frames": len(window),
                }
    else:
        available["force_balance"] = {"status": "NOT_APPLICABLE", "reason": f"no force-balance gate for {scene}"}
    # Energy in undriven phases.
    energy_phases = gates["energy"]["phases"].get(scene, [])
    energy_report = {}
    if not tet_law_bound:
        available["energy_nonincrease"] = not_available(
            f"tet-tet penalty law not bound: {tet_identity_reason}; the judge does not assume the law"
        )
        energy_phases = []
    for name in energy_phases:
        first, last = phases[name]
        window = np.flatnonzero((steps >= first - 1) & (steps <= last))
        if steps[-1] < last or len(window) < 2:
            energy_report[name] = not_available(f"phase {name} (steps {first}-{last}) not fully recorded")
            continue
        series = total[window]
        increments = np.diff(series)
        # Gates v1: the relative term scales |E| at the phase start, gravity potential included (its zero is the
        # world origin). Gates v2 ("relative_basis": "without_gravity"): E minus the gravity potential, so the
        # allowance does not depend on where the scene sits; v2 also gates the phase's net change ("net_increase").
        basis = abs(series[0])
        if gates["energy"].get("relative_basis") == "without_gravity":
            basis = abs(float(total[window[0]] - potential[window[0]]))
        tolerance = max(gates["energy"]["frame_increment_abs_J"], gates["energy"]["frame_increment_rel"] * basis)
        net_change = float(series[-1] - series[0])
        passed = bool(increments.max() <= tolerance)
        if gates["energy"].get("net_increase") == "frame_tolerance":
            passed = passed and net_change <= tolerance
        energy_report[name] = {
            "max_frame_increment_J": float(increments.max()),
            "tolerance_J": tolerance,
            "relative_basis_J": basis,
            "pass": passed,
            "net_change_J": net_change,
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
    passed = all(r["pass"] for r in results.values())
    # A gate the scene has but the record cannot support is a failed gate, not a pass (plan section 5).
    missing = [name for name, entry in available.items() if entry.get("status") == "NOT_AVAILABLE"]
    failed_condition, conditions = qualification(scene, gates, manifest)
    base["qualification"] = conditions
    base["source_clean"] = conditions["source_clean"]
    base["missing_gates"] = {name: available[name].get("reason") for name in missing}
    record_problems = step_record_problems(run)
    base["record_problems"] = record_problems
    if record_problems:
        verdict = "BROKEN_RECORD"
    elif not complete:
        verdict = "PARTIAL" if summary["status"] == "PARTIAL" else "FAIL"
    elif not passed or missing:
        verdict = "FAIL"
    else:
        verdict = failed_condition or passing_verdict(manifest["arguments"], rows)
    stopped = summary.get("stopped_steps", [])
    published_rows = [r for r in rows if r.get("publication_status") != "HARD_FAILURE"]
    times = np.asarray([r["step_seconds"] for r in published_rows]) if published_rows else np.zeros(0)
    # Lateral slip: centroid displacement perpendicular to gravity, or to the plate axis without gravity (E2).
    if np.linalg.norm(gravity) > 0:
        normal, slip_definition = gravity / np.linalg.norm(gravity), "perpendicular to gravity"
    elif plates:
        normal, slip_definition = np.asarray(recipe["plates"]["axis"], dtype=float), "perpendicular to the plate axis"
    else:
        normal, slip_definition = None, "full centroid displacement (no gravity, no plates)"
    slip = []
    for b in bodies:
        shift = frames["x"][:, b.particles].mean(axis=1) - frames["x"][0][b.particles].mean(axis=0)
        if normal is not None:
            shift = shift - np.outer(shift @ normal, normal)
        slip.append(float(np.max(np.linalg.norm(shift, axis=1))))
    diagnostics = {
        "eps_m": eps,
        "padding_m": padding,
        "eps_source": eps_source,
        "publication_counts": counts,
        "stopped_count": counts["STOPPED_ACCEPTED"],
        "stopped_fraction": counts["STOPPED_ACCEPTED"] / max(1, sum(counts.values())),
        "stopped_steps": stopped[:200],
        "intrusion_p99_m": float(np.percentile(intrusion_peak, 99)) if multi else None,
        "intrusion_peak_by_kind_m": {kind: float(v.max()) for kind, v in intrusion_kind.items()} if multi else None,
        "intrusion_peak_step": int(steps[int(np.argmax(intrusion_peak))]) if multi else None,
        "intrusion_deep_samples_max": int(deep_samples.max()),
        "intrusion_scope": "P1Q3 and boundary-vertex samples within eps + padding of the other body's bounding box, "
        "exact nearest distance; deep samples (inside, nearest candidate triangle beyond eps + padding) carry "
        "upper-bound depths, so the peak is then an upper bound",
        "min_signed_distance_m": float(min_signed.min()) if np.isfinite(min_signed).any() else None,
        "inside_samples_max": int(inside_samples.max()),
        "inside_samples_frames": int(np.count_nonzero(inside_samples)),
        "strict_intersection_pairs_max": int(intersections.max()),
        "strict_intersection_frames": int(np.count_nonzero(intersections)),
        "strict_intersection_first": intersection_first,
        "min_det_f_per_body": body_min_det_f.min(axis=0).tolist(),
        "relative_approach_max_m": float(approach.max()),
        "relative_approach_definition": "largest decrease of a sample's signed distance to another body between "
        "consecutive frames, over the P1Q3 and vertex samples within eps + padding of it in either frame (normal "
        "approach; exact distances in both frames)",
        "relative_approach_step": int(steps[int(np.argmax(approach))]),
        "shape_penetration_max_m": float(shape_depth.max()) if np.isfinite(shape_depth).any() else None,
        "lateral_slip_max_m": slip,
        "lateral_slip_definition": slip_definition,
        "pcg_iterations_total": int(sum(r["linear_iterations"] for r in rows)),
        "pcg_iterations_per_step_max": int(max((r["linear_iterations"] for r in rows), default=0)),
        "newton_iterations_total": int(sum(r["nonlinear_iterations"] for r in rows)),
        "non_positive_curvature_count": int(sum(r.get("non_positive_curvature", 0) for r in rows)),
        "near_zero_curvature_count": int(sum(r.get("near_zero_curvature", 0) for r in rows)),
        "regularization_retries_total": int(sum(r["regularization_retries"] for r in rows)),
        # S-003 restarts from the step start (relative tolerances of those steps refer to r(x_n)).
        "predictor_fallbacks": int(sum(r.get("predictor_fallbacks") or 0 for r in rows)),
        "predictor_fallback_steps": [r.get("step") for r in rows if r.get("predictor_fallbacks")][:200],
        "contact_keys_max": max((r.get("contact_keys") or 0 for r in rows), default=None),
        "triplet_count_max": max((r["triplet_count"] for r in rows), default=None),
        "graph_captures_final": rows[-1]["graph_captures"] if rows else None,
        "step_seconds_median": float(np.median(times)) if len(times) else None,
        "step_seconds_max": float(times.max()) if len(times) else None,
        "tet_contact_counts": not_available("the step rows carry no published tet contact summary (tet_contact)")
        if not any("tet_contact" in r for r in rows)
        else {
            "candidates_max": max(r["tet_contact"]["candidates"] for r in rows if "tet_contact" in r),
            "active_max": max(r["tet_contact"]["active"] for r in rows if "tet_contact" in r),
            "compressive_load_n_max": max(r["tet_contact"]["compressive_load_n"] for r in rows if "tet_contact" in r),
            "solver_max_intrusion_m": max(r["tet_contact"]["max_intrusion_m"] for r in rows if "tet_contact" in r),
            "inside_samples_max": max(r["tet_contact"]["inside_samples"] for r in rows if "tet_contact" in r),
            "scope": "the solver's published summary per step (soft-minimum distance); the judge's own intrusion "
            "uses the exact distance",
        },
        "energy_scope": "kinetic ("
        + recipe["solver"]["mass_mode"]
        + " mass) + gravity + elastic ("
        + recipe["solver"]["material_model"]
        + ", FP64) + tet-shape penalty (P1Q3 samples, no orientation weight, contact_stiffness and normal_smoothing "
        "of the recipe)"
        + (
            " + tet-tet penalty (the solver's law: alpha-rule P1Q3 and vertex samples, soft-minimum distance with "
            f"kappa {tet_config['distance_smoothing']} m, window {tet_config['distance_window']}, terms "
            f"{tet_config['distance_terms']}, taper {tet_config['distance_taper']}; smoothing "
            f"{tet_config['normal_smoothing']} m; from the recorded tet_contact_config, bound to the run's commit)"
            if tet_config is not None
            else f"; tet-tet penalty NOT_AVAILABLE ({tet_identity_reason})"
            if not tet_law_bound
            else "; tet-tet penalty is zero (tet contact off)"
        )
        + (
            " + plate kinetic energy + plate PD spring energy to the recipe target (passive with a stationary target)"
            if plates
            else ""
        ),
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
        "intrusion_peak_p1q3": intrusion_kind["p1q3"],
        "intrusion_peak_vertex": intrusion_kind["vertex"],
        "inside_samples": inside_samples,
        "relative_approach": approach,
        "min_det_f": min_det_f,
        "kinetic": kinetic,
        "potential": potential,
        "elastic": elastic,
        "shape_penalty": shape_energy,
        "tet_penalty": tet_energy,
        "plate_kinetic": plate_kinetic,
        "plate_spring": plate_spring,
        "total_energy": total,
    }
    return base, series


# Verdicts that name a defect of the record or of the judging; nothing replaces them.
DEMOTIONS = ("BROKEN_RECORD", "NON_CANONICAL_GATES", "DIRTY_JUDGE")


def record_digests(directory):
    """sha256 of the record files a verdict is computed from (manifest, summary, step rows, topology, frames), so a
    criteria file next to a rewritten record is detected."""
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    names = ["manifest.json", "summary.json", "steps.jsonl", "topology.npz", "initial.npz", *summary.get("chunks", [])]
    return {name: _sha256(directory / name) for name in names if (directory / name).is_file()}


def bind_verdict(criteria, gates_path):
    """Record the gates file and demote a PASS (or PASS_DIAGNOSTIC) judged by non-canonical gates or a modified judge."""
    gates_path = Path(gates_path)
    criteria["gates_file"] = str(gates_path)
    criteria["gates_sha256"] = hashlib.sha256(gates_path.read_bytes()).hexdigest()
    criteria["gates_canonical"] = (
        gates_path.resolve() == FROZEN_GATES.resolve() and criteria["gates_sha256"] == FROZEN_GATES_SHA256
    )
    if criteria["verdict"] in ("PASS", "PASS_DIAGNOSTIC"):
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
    parser.add_argument(
        "--negative-control-of",
        type=Path,
        help="judge this tet-contact-off run as the negative control of the given acceptance run directory",
    )
    args = parser.parse_args(argv)
    if not args.gates.is_file():
        raise SystemExit(f"Gates file {args.gates} does not exist; pass --gates explicitly")
    gates = json.loads(args.gates.read_text())
    run = load_run(args.run)
    criteria, series = evaluate(run, gates)
    bind_verdict(criteria, args.gates)
    criteria["record_sha256"] = record_digests(args.run)
    if args.negative_control_of is not None:
        criteria["negative_control"] = negative_control(criteria, run.manifest, args.negative_control_of)
        # A demotion stays: the control's own verdict never replaces it.
        if criteria["verdict"] not in DEMOTIONS:
            criteria["verdict"] = criteria["negative_control"]["verdict"]
    output = args.output or args.run / "criteria.json"
    write_json(output, criteria)
    if series:
        np.savez_compressed(output.with_name(output.stem + "-series.npz"), **series)
    summary = {key: criteria.get(key) for key in ("verdict", "verdict_scope", "precision", "device", "use_cuda_graph")}
    print(json.dumps({**summary, "gates": criteria["gates"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
