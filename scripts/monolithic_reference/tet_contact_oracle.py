# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent FP64 NumPy reference for tet-tet contact geometry (P9e PR2, PRD decision 4, plan K9).

Samples of one tet body are tested against the closed boundary of another body. A sample
is a P1Q3 quadrature point of a boundary triangle (barycentric 2/3, 1/6, 1/6 and its
rotations) with weight ``0.5 * rest_area / 3``: both directions are sampled and each
carries half. For a sample x and a target body the contact uses

    c  = nearest point of x on the target's (candidate) boundary triangles,
    d  = s * |x - c|          (s = +1 outside, -1 inside the target),
    g  = d - eps,             E = w * phi(g),  phi = k P^2 / 2 (C-IE penalty, C2 smoothing),

with face stiffness k [Pa/m]. Only the sign s depends on the sign method:

- ``pseudo_normal`` (a): sign of (x - c) . n at the nearest feature, n the face normal,
  the edge pseudo-normal (sum of the two unit face normals) or the angle-weighted vertex
  pseudo-normal (Baerentzen-Aanaes 2005). ``tolerance`` > 0 decides the nearest feature
  with a tie tolerance relative to the mean edge length, as Warp's
  ``mesh_query_point_sign_normal`` does.
- ``inside_element`` (b): inside when x lies in a tet of the target body.
- ``winding_number`` (c): generalized winding number of the target's closed boundary
  (Jacobson 2013), inside when w > 0.5. Only the sign comes from w; |x - c| stays the
  magnitude.
- ``hybrid``: (a), with (c) deciding when (a) says inside or on the surface, or when
  |(x - c) . n_hat| < tau |x - c| (an ambiguous feature decision).

The magnitude is ``|x - c|`` in every method (``s * |x - c|``); writing the edge and
vertex regions as ``n_pseudo . (x - c)`` instead makes d jump at region boundaries
(``formula_pitfall`` reproduces that for the probes).

The nearest point is computed by a different algorithm than the solver's region tests:
the projection on the triangle's plane when it falls inside the triangle, otherwise the
nearest of the three clamped edges. Ties between triangles take the smaller triangle
index. The gradient is exact: dd/dx = n, dd/dy_j = -gamma_j n with gamma the barycentrics
of c and n the unit outward direction s (x - c) / |x - c| (the unit pseudo-normal when
x lies on the surface); the 18 support components are (beta_i n, -gamma_j n). The tangent
is the non-negative Gauss-Newton term w phi'' J J^T.

Initial intersections: strict triangle-triangle intersection between different bodies
(FP64 edge-plane crossing points, not exact predicates) or a sample inside another body by
the winding number (w > 0.5). A sample exactly on the plane of its nearest feature
((x - c) . n == 0) is touching, d = +|x - c|; samples with 0 <= d < eps are pre-compressed.

Independent of the solver in algorithm: the nearest point (plane projection, else clamped
edges), the solid angle (Girard's spherical excess), the strict triangle test (crossing point
and barycentrics). The pseudo-normal, the inside-element test, the penalty and the 18-component
response follow the same definitions as the solver, implemented separately in NumPy.

This module never imports the solver; the tests compare the Warp functions with it.
"""

import numpy as np

#: P1Q3 quadrature: barycentric (2/3, 1/6, 1/6) and its rotations.
P1Q3 = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
#: Outward faces of a positively oriented tet (a, b, c, d).
TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])
#: Region codes: face, the three edges (v0v1, v1v2, v2v0), the three vertices.
FACE, EDGE01, EDGE12, EDGE20, VERTEX0, VERTEX1, VERTEX2 = range(7)
METHODS = ("pseudo_normal", "inside_element", "winding_number", "hybrid")


def _dot(u, v):
    return np.einsum("...i,...i->...", u, v)


def orient(a, b, c, d):
    """Six times the signed volume of (a, b, c, d)."""
    return _dot(b - a, np.cross(c - a, d - a))


class Body:
    """One tet body: outward boundary triangles, edge and vertex adjacency, tets and P1Q3 samples (FP64)."""

    def __init__(self, rest, tets):
        rest = np.asarray(rest, dtype=float)
        tets = np.asarray(tets, dtype=np.int64).copy()
        volume = orient(*(rest[tets[:, i]] for i in range(4)))
        if np.any(volume == 0):
            raise ValueError("degenerate rest tet")
        flip = volume < 0
        tets[flip, 0], tets[flip, 1] = tets[flip, 1], tets[flip, 0].copy()
        self.tets = tets
        faces = tets[:, TET_FACES].reshape(-1, 3)
        key = np.sort(faces, axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        boundary = faces[counts[inverse.ravel()] == 1]
        # Deterministic order: by sorted vertex triple.
        self.triangles = boundary[np.lexsort(np.sort(boundary, axis=1).T[::-1])]
        edge_faces = {}
        for t, tri in enumerate(self.triangles):
            for i in range(3):
                edge_faces.setdefault(tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3])))), []).append(t)
        if any(len(f) != 2 for f in edge_faces.values()):
            raise ValueError("boundary is not a closed manifold")
        self.edge_faces = edge_faces
        ring = {}
        for t, tri in enumerate(self.triangles):
            for i in range(3):
                ring.setdefault(int(tri[i]), []).append((t, i))
        self.ring = ring
        r = rest[self.triangles]
        self.rest_area = np.linalg.norm(np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0]), axis=1) / 2
        self.sample_triangle = np.repeat(np.arange(len(self.triangles)), 3)
        self.sample_bary = np.tile(P1Q3, (len(self.triangles), 1))
        self.sample_weight = np.repeat(0.5 * self.rest_area / 3, 3)
        self.edges = np.array(sorted(edge_faces), dtype=np.int64)
        self.vertices = np.array(sorted(ring), dtype=np.int64)

    def samples(self, x):
        """Sample points in the anchor form x0 + b1 (x1 - x0) + b2 (x2 - x0), so a flat face keeps its plane."""
        tri = np.asarray(x, dtype=float)[self.triangles][self.sample_triangle]
        b = self.sample_bary
        return tri[:, 0] + b[:, 1:2] * (tri[:, 1] - tri[:, 0]) + b[:, 2:3] * (tri[:, 2] - tri[:, 0])

    def mean_edge_length(self, x):
        e = np.asarray(x, dtype=float)[self.edges]
        return float(np.linalg.norm(e[:, 1] - e[:, 0], axis=1).mean())


def segment_closest(p, a, b):
    """Nearest point of p on segment ab and its parameter t in [0, 1]."""
    e = b - a
    length2 = _dot(e, e)
    t = np.clip(_dot(p - a, e) / np.where(length2 > 0, length2, 1.0), 0.0, 1.0)
    t = np.where(length2 > 0, t, 0.0)
    return a + t[..., None] * e, t


def closest_point(p, a, b, c):
    """Nearest point of p on triangle abc: (point, barycentrics, region). Plane projection, else nearest edge."""
    p, a, b, c = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (p, a, b, c)))
    n = np.cross(b - a, c - a)
    n2 = _dot(n, n)
    safe = np.where(n2 > 0, n2, 1.0)
    q = p - (_dot(p - a, n) / safe)[..., None] * n
    l0 = _dot(np.cross(b - q, c - q), n) / safe
    l1 = _dot(np.cross(c - q, a - q), n) / safe
    l2 = 1.0 - l0 - l1
    inside = (n2 > 0) & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
    best_point = q
    best_bary = np.stack([l0, l1, l2], axis=-1)
    region = np.full(p.shape[:-1], FACE)
    best = np.where(inside, _dot(p - q, p - q), np.inf)
    corners = (a, b, c)
    for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        point, t = segment_closest(p, corners[i], corners[j])
        dist = _dot(p - point, p - point)
        take = ~inside & (dist < best)
        bary = np.zeros((*p.shape[:-1], 3))
        bary[..., i] = 1 - t
        bary[..., j] = t
        code = np.where(t <= 0, VERTEX0 + i, np.where(t >= 1, VERTEX0 + j, EDGE01 + k))
        best_point = np.where(take[..., None], point, best_point)
        best_bary = np.where(take[..., None], bary, best_bary)
        region = np.where(take, code, region)
        best = np.where(take, dist, best)
    return best_point, best_bary, region


def nearest(points, x, body, candidates=None):
    """Nearest boundary triangle of ``body`` (all, or the sorted ``candidates``) for each point (FP64 brute force).

    Returns (distance, triangle, closest point, barycentrics, region); ties take the smaller triangle index.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    x = np.asarray(x, dtype=float)
    tris = np.arange(len(body.triangles)) if candidates is None else np.sort(np.asarray(candidates))
    t = x[body.triangles[tris]]
    out_d = np.empty(len(points))
    out_t = np.empty(len(points), dtype=np.int64)
    out_c = np.empty((len(points), 3))
    out_b = np.empty((len(points), 3))
    out_r = np.empty(len(points), dtype=np.int64)
    step = max(1, (1 << 18) // max(1, len(tris)))
    for start in range(0, len(points), step):
        p = points[start : start + step, None, :]
        c, bary, region = closest_point(p, t[None, :, 0], t[None, :, 1], t[None, :, 2])
        dist = np.linalg.norm(p - c, axis=-1)
        k = np.argmin(dist, axis=1)  # first minimum: the smallest triangle index on ties
        rows = np.arange(len(k))
        out_d[start : start + step] = dist[rows, k]
        out_t[start : start + step] = tris[k]
        out_c[start : start + step] = c[rows, k]
        out_b[start : start + step] = bary[rows, k]
        out_r[start : start + step] = region[rows, k]
    return out_d, out_t, out_c, out_b, out_r


def face_normal(x, tri):
    a, b, c = (np.asarray(x, dtype=float)[tri[..., i]] for i in range(3))
    n = np.cross(b - a, c - a)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def pseudo_normal(x, body, triangle, region):
    """Unit angle-weighted pseudo-normal of the feature (face, edge or vertex) of ``triangle`` named by ``region``."""
    x = np.asarray(x, dtype=float)
    tri = body.triangles[triangle]
    if region == FACE:
        return face_normal(x, tri)
    if region in (EDGE01, EDGE12, EDGE20):
        i = region - EDGE01
        faces = body.edge_faces[tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))]
        n = face_normal(x, body.triangles[faces[0]]) + face_normal(x, body.triangles[faces[1]])
        return n / np.linalg.norm(n)
    vertex = int(tri[region - VERTEX0])
    n = np.zeros(3)
    for t, corner in body.ring[vertex]:
        v = body.triangles[t]
        e1 = x[v[(corner + 1) % 3]] - x[v[corner]]
        e2 = x[v[(corner + 2) % 3]] - x[v[corner]]
        cosine = _dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))
        n += np.arccos(np.clip(cosine, -1.0, 1.0)) * face_normal(x, v)
    return n / np.linalg.norm(n)


def _spherical_angle(u, v, w):
    """Angle at unit vertex u of the spherical triangle (u, v, w): between the planes (u, v) and (u, w)."""
    nv, nw = np.cross(u, v), np.cross(u, w)
    return np.arctan2(np.linalg.norm(np.cross(nv, nw), axis=-1), _dot(nv, nw))


def winding_number(points, x, body):
    """Generalized winding number of each point w.r.t. the body's closed boundary (1 inside, 0 outside).

    Each triangle's solid angle is the spherical excess A + B + C - pi of its projection on the unit sphere
    (Girard's theorem), signed by the orientation a . (b x c); a different formula from the solver's
    Van Oosterom-Strackee arctangent.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    tri = np.asarray(x, dtype=float)[body.triangles]
    result = np.zeros(len(points))
    step = max(1, (1 << 17) // len(tri))
    for start in range(0, len(points), step):
        r = tri[None] - points[start : start + step, None, None, :]
        unit = r / np.linalg.norm(r, axis=-1, keepdims=True)
        a, b, c = unit[..., 0, :], unit[..., 1, :], unit[..., 2, :]
        excess = _spherical_angle(a, b, c) + _spherical_angle(b, c, a) + _spherical_angle(c, a, b) - np.pi
        solid = np.sign(_dot(r[..., 0, :], np.cross(r[..., 1, :], r[..., 2, :]))) * excess
        result[start : start + step] = solid.sum(axis=1) / (4 * np.pi)
    return result


def inside_element(points, x, body):
    """Whether each point lies in (or on) a tet of the body: all four barycentric volumes have the tet's sign."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    v = np.asarray(x, dtype=float)[body.tets]
    total = orient(v[:, 0], v[:, 1], v[:, 2], v[:, 3])
    inside = np.zeros(len(points), dtype=bool)
    step = max(1, (1 << 18) // len(v))
    for start in range(0, len(points), step):
        p = points[start : start + step, None, :]
        parts = [
            orient(p, v[None, :, 1], v[None, :, 2], v[None, :, 3]),
            orient(v[None, :, 0], p, v[None, :, 2], v[None, :, 3]),
            orient(v[None, :, 0], v[None, :, 1], p, v[None, :, 3]),
            orient(v[None, :, 0], v[None, :, 1], v[None, :, 2], p),
        ]
        same = np.ones(parts[0].shape, dtype=bool)
        for part in parts:
            same &= part * np.sign(total)[None] >= 0
        inside[start : start + step] = same.any(axis=1)
    return inside


def _tolerant_feature(point, x, body, triangle, bary, region, tolerance):
    """Warp-style feature decision: a barycentric within ``tolerance`` x mean edge / edge length of an edge or
    vertex moves the closest point onto that feature."""
    if tolerance <= 0:
        return region
    tri = np.asarray(x, dtype=float)[body.triangles[triangle]]
    scale = tolerance * body.mean_edge_length(x)
    lengths = [np.linalg.norm(tri[(i + 1) % 3] - tri[i]) for i in range(3)]
    # Distance of the closest point to each edge, in metres, from barycentrics times the opposite heights.
    area2 = np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
    near_edge = [bary[(i + 2) % 3] * area2 / lengths[i] <= scale for i in range(3)]
    near_vertex = [np.linalg.norm(point - tri[i]) <= scale for i in range(3)]
    for i in range(3):
        if near_vertex[i]:
            return VERTEX0 + i
    for i in range(3):
        if near_edge[i]:
            return EDGE01 + i
    return region


def signed_distance(points, x, body, method="winding_number", *, candidates=None, tolerance=0.0, tau=0.1):
    """Signed distance of each point to ``body``'s closed surface, by ``method``.

    Returns a dict: d = s |x - c|, triangle, closest, gamma (barycentrics of c), region, n (unit
    outward gradient direction dd/dx), sign, ambiguous (hybrid only: GWN decided).
    """
    if method not in METHODS:
        raise ValueError(f"unknown sign method {method!r}")
    points = np.atleast_2d(np.asarray(points, dtype=float))
    distance, triangle, closest, gamma, region = nearest(points, x, body, candidates)
    count = len(points)
    sign = np.ones(count)
    ambiguous = np.zeros(count, dtype=bool)
    n_pseudo = np.empty((count, 3))
    for i in range(count):
        feature = _tolerant_feature(closest[i], x, body, triangle[i], gamma[i], region[i], tolerance)
        n_pseudo[i] = pseudo_normal(x, body, triangle[i], feature)
    along = _dot(points - closest, n_pseudo)
    if method == "pseudo_normal":
        sign = np.where(along >= 0, 1.0, -1.0)
    elif method == "inside_element":
        sign = np.where(inside_element(points, x, body), -1.0, 1.0)
    elif method == "winding_number":
        sign = np.where(winding_number(points, x, body) > 0.5, -1.0, 1.0)
    else:
        ambiguous = (along <= 0) | (np.abs(along) < tau * distance)
        sign = np.where(along >= 0, 1.0, -1.0)
        if ambiguous.any():
            w = winding_number(points[ambiguous], x, body)
            sign[ambiguous] = np.where(w > 0.5, -1.0, 1.0)
    e = np.where((distance > 0)[:, None], (points - closest) / np.where(distance > 0, distance, 1.0)[:, None], n_pseudo)
    n = np.where((distance > 0)[:, None], sign[:, None] * e, n_pseudo)
    return {
        "d": sign * distance,
        "triangle": triangle,
        "closest": closest,
        "gamma": gamma,
        "region": region,
        "n": n,
        "sign": sign,
        "ambiguous": ambiguous,
        "n_pseudo": n_pseudo,
    }


def formula_pitfall(points, x, body):
    """d written as n_pseudo . (x - c) in every region (the jumping formula, for the probes only)."""
    result = signed_distance(points, x, body, "pseudo_normal")
    return _dot(np.atleast_2d(points) - result["closest"], result["n_pseudo"])


def penalty(gap, stiffness, smoothing):
    """phi = k P^2 / 2 of the C2-smoothed overlap P(u), u = -gap: (phi, load = -dphi/dgap, curvature = phi'')."""
    u = -np.asarray(gap, dtype=float)
    p, dp, ddp = np.zeros_like(u), np.zeros_like(u), np.zeros_like(u)
    deep = u >= smoothing
    p[deep], dp[deep] = u[deep], 1.0
    if smoothing > 0:
        band = (u > -smoothing) & ~deep
        t = (u[band] + smoothing) / (2.0 * smoothing)
        p[band] = smoothing * t**3 * (2.0 - t)
        dp[band] = t * t * (3.0 - 2.0 * t)
        ddp[band] = 3.0 * t * (1.0 - t) / smoothing
    return stiffness * p * p / 2, stiffness * p * dp, stiffness * (dp * dp + p * ddp)


def pair_response(beta, gamma, n, d, weight, eps, stiffness, smoothing):
    """Energy, gradient (6, 3) on the sample triangle's then the target triangle's vertices, GN coefficient, J."""
    phi, load, curvature = penalty(np.atleast_1d(d - eps), stiffness, smoothing)
    coefficients = np.concatenate([np.asarray(beta, dtype=float), -np.asarray(gamma, dtype=float)])
    jacobian = coefficients[:, None] * np.asarray(n, dtype=float)[None, :]
    return weight * phi[0], -weight * load[0] * jacobian, weight * curvature[0], jacobian


def _crosses(p, q, a, b, c):
    """Segment pq strictly crosses the interior of triangle abc: its end points lie strictly on both sides of
    the plane and the crossing point has strictly positive barycentrics (a different construction from the
    solver's orientation tests)."""
    n = np.cross(b - a, c - a)
    sp, sq = _dot(p - a, n), _dot(q - a, n)
    straddle = sp * sq < 0
    t = sp / np.where(straddle, sp - sq, 1.0)
    point = p + t[..., None] * (q - p)
    nn = _dot(n, n)
    safe = np.where(nn > 0, nn, 1.0)
    l0 = _dot(np.cross(b - point, c - point), n) / safe
    l1 = _dot(np.cross(c - point, a - point), n) / safe
    l2 = _dot(np.cross(a - point, b - point), n) / safe
    return straddle & (nn > 0) & (l0 > 0) & (l1 > 0) & (l2 > 0)


def strict_tri_tri(t1, t2):
    """Paired triangles (m, 3, 3) intersect strictly: an edge of one strictly crosses the other's interior."""
    t1, t2 = np.asarray(t1, dtype=float), np.asarray(t2, dtype=float)
    hit = np.zeros(t1.shape[:-2], dtype=bool)
    for s, t in ((t1, t2), (t2, t1)):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            hit |= _crosses(s[..., i, :], s[..., j, :], t[..., 0, :], t[..., 1, :], t[..., 2, :])
    return hit


def strict_pairs(x, body_a, body_b):
    """All strictly intersecting (triangle of a, triangle of b) pairs (brute force with box pruning)."""
    x = np.asarray(x, dtype=float)
    ta, tb = x[body_a.triangles], x[body_b.triangles]
    lo_a, hi_a, lo_b, hi_b = ta.min(1), ta.max(1), tb.min(1), tb.max(1)
    i, j = np.nonzero(np.all((lo_a[:, None] <= hi_b[None]) & (lo_b[None] <= hi_a[:, None]), axis=-1))
    hit = strict_tri_tri(ta[i], tb[j]) if len(i) else np.zeros(0, dtype=bool)
    return i[hit], j[hit]


def initial_intersections(x, bodies, eps):
    """(intersections, pre_compressed) over every ordered pair of bodies, sign by winding number.

    intersections: list of dicts {kind: "triangles" | "sample", ...}; pre_compressed: list of (source body,
    sample, target body, d) with 0 <= d < eps.
    """
    x = np.asarray(x, dtype=float)
    intersections, pre = [], []
    for a, body_a in enumerate(bodies):
        for b, body_b in enumerate(bodies):
            if a == b:
                continue
            if a < b:
                for i, j in zip(*strict_pairs(x, body_a, body_b), strict=True):
                    intersections.append({"kind": "triangles", "tets": (a, b), "triangles": (int(i), int(j))})
            points = body_a.samples(x)
            result = signed_distance(points, x, body_b, "pseudo_normal")
            distance = np.abs(result["d"])
            along = _dot(points - result["closest"], result["n_pseudo"])
            inside = (winding_number(points, x, body_b) > 0.5) & (along != 0)
            d = np.where(inside, -distance, distance)
            for s in np.flatnonzero(inside):
                intersections.append({"kind": "sample", "tets": (a, b), "sample": int(s), "depth": float(-d[s])})
            for s in np.flatnonzero(~inside & (d < eps)):
                pre.append((a, int(s), b, float(d[s])))
    return intersections, pre
