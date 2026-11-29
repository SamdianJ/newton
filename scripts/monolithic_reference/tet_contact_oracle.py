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

The nearest point uses Ericson's region tests, a different algorithm from the solver's.
Ties between triangles take the smaller triangle index. The gradient is exact: dd/dx = n,
dd/dy_j = -gamma_j n with gamma the barycentrics of c and n the unit outward direction
s (x - c) / |x - c| (the unit pseudo-normal when x lies on the surface); the 18 support
components are (beta_i n, -gamma_j n). The tangent is the non-negative Gauss-Newton term
w phi'' J J^T.

Soft minimum (P9e PR3s): ``soft_min`` and ``soft_min_response`` give the solver's contact distance
D = d_min - tau(d_min) kappa log sum_t exp(-(d_t - d_min) / kappa) over the candidate triangles
within a window of the nearest, its Jacobian sum_t c_t dd_t/dx, the energy and the positive
semidefinite curvature (tau load / kappa) Cov_p(dd_t/dx) the solver keeps outside the target; the
constants are arguments (the oracle does not import the solver).

Initial intersections: strict triangle-triangle intersection between different bodies
(FP64 edge-plane crossing points, not exact predicates) or a sample inside another body by
the winding number (w > 0.5). A sample exactly on the plane of its nearest feature
((x - c) . n == 0) is touching, d = +|x - c|; samples with 0 <= d < eps are pre-compressed.

Independent of the solver in algorithm: the nearest point (Ericson's Voronoi-region tests in
FP64; the solver projects on the plane and clamps edges), the solid angle (Girard's spherical
excess; a query point on a surface vertex raises), the strict triangle test (crossing point and
barycentrics). The pseudo-normal, the inside-element test, the penalty and the 18-component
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


def face_barycentrics(ab, ac, va, vb, vc, face):
    """Barycentrics (v, w) = (vb, vc) / (va + vb + vc) of Ericson's face branch, refusing what it cannot answer.

    va + vb + vc is |ab x ac|^2 in exact arithmetic, but its computed value carries the rounding of the dot products
    it is built from, which grows with the query's distance: a far query can lift a nearly collinear triangle's total
    above any relative threshold. Degeneracy is therefore decided from |ab x ac|^2 itself, which does not depend on
    the query (relative to |ab|^2 |ac|^2: sin^2 of the corner angle at or below 1e-12 raises). Rows of ``face`` whose
    barycentrics lie outside [0, 1] by more than 1e-6 raise as well; other rows are not checked.
    """
    total = va + vb + vc
    safe = np.where(total != 0, total, 1.0)
    v, w = np.where(total != 0, vb / safe, 0.0), np.where(total != 0, vc / safe, 0.0)
    normal = np.cross(ab, ac)
    degenerate = face & ~(_dot(normal, normal) > 1e-12 * _dot(ab, ab) * _dot(ac, ac))
    if degenerate.any():
        raise ValueError("closest_point reached the face branch of a degenerate or nearly collinear triangle")
    tolerance = 1e-6
    outside = face & ((v < -tolerance) | (w < -tolerance) | (v + w > 1 + tolerance))
    if outside.any():
        raise ValueError("closest_point face barycentrics lie outside [0, 1] beyond rounding")
    return v, w


def closest_point(p, a, b, c):
    """Nearest point of p on triangle abc: (point, barycentrics, region), by Ericson's Voronoi-region tests
    (Real-Time Collision Detection, 5.1.5) in FP64. The solver uses a different construction (plane projection
    with triple-product barycentrics, else the nearest clamped edge). Non-finite input, or a degenerate or nearly
    collinear triangle reached in the face branch, raises instead of returning NaN or a wrong point."""
    p, a, b, c = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (p, a, b, c)))
    if not all(np.isfinite(v).all() for v in (p, a, b, c)):
        raise ValueError("closest_point needs finite points and triangle vertices")

    def ratio(n, d):
        return np.where(d != 0, n / np.where(d != 0, d, 1.0), 0.0)

    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = _dot(ab, ap), _dot(ac, ap), _dot(ab, bp), _dot(ac, bp), _dot(ab, cp), _dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    shape = p.shape[:-1]
    point, bary = np.zeros(p.shape), np.zeros(p.shape)
    region = np.full(shape, FACE)
    done = np.zeros(shape, dtype=bool)
    zeros, ones = np.zeros(shape), np.ones(shape)

    def take(mask, q, weights, code):
        mask = mask & ~done
        point[mask], bary[mask], region[mask] = q[mask], weights[mask], code
        done[mask] = True

    take((d1 <= 0) & (d2 <= 0), a, np.stack([ones, zeros, zeros], -1), VERTEX0)
    take((d3 >= 0) & (d4 <= d3), b, np.stack([zeros, ones, zeros], -1), VERTEX1)
    v = ratio(d1, d1 - d3)
    take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[..., None] * ab, np.stack([1 - v, v, zeros], -1), EDGE01)
    take((d6 >= 0) & (d5 <= d6), c, np.stack([zeros, zeros, ones], -1), VERTEX2)
    w = ratio(d2, d2 - d6)
    take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[..., None] * ac, np.stack([1 - w, zeros, w], -1), EDGE20)
    w = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    take(
        (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + w[..., None] * (c - b), np.stack([zeros, 1 - w, w], -1), EDGE12
    )
    v, w = face_barycentrics(ab, ac, va, vb, vc, ~done)
    take(np.ones(shape, dtype=bool), a + v[..., None] * ab + w[..., None] * ac, np.stack([1 - v - w, v, w], -1), FACE)
    return point, bary, region


def closest_distance_exact(p, a, b, c):
    """Distance from each point p to triangle abc (rows), computed from the exact squared distance in rational
    arithmetic (fractions.Fraction) on the given floating-point values: Ericson's region tests without rounding.
    Slow (pure Python); for test references on small point sets. A triangle with two coincident vertices (a
    zero-length edge, whose edge parameter would divide 0 by 0) raises, naming the row and its vertices."""
    from fractions import Fraction  # noqa: PLC0415

    p, a, b, c = np.broadcast_arrays(*(np.atleast_2d(np.asarray(v, dtype=float)) for v in (p, a, b, c)))
    if not all(np.isfinite(v).all() for v in (p, a, b, c)):
        raise ValueError("closest_distance_exact needs finite points and triangle vertices")
    coincident = np.all(a == b, axis=-1) | np.all(b == c, axis=-1) | np.all(c == a, axis=-1)
    if coincident.any():
        row = int(np.flatnonzero(coincident)[0])
        raise ValueError(
            f"closest_distance_exact: triangle {row} has coincident vertices "
            f"a={a[row].tolist()}, b={b[row].tolist()}, c={c[row].tolist()}"
        )

    def sub(x, y):
        return [x[i] - y[i] for i in range(3)]

    def dot(x, y):
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]

    def one(p, a, b, c):
        p, a, b, c = ([Fraction(float(t)) for t in v] for v in (p, a, b, c))
        ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)

        def at(q):
            e = sub(p, q)
            return dot(e, e)

        d1, d2 = dot(ab, ap), dot(ac, ap)
        if d1 <= 0 and d2 <= 0:
            return at(a)
        bp = sub(p, b)
        d3, d4 = dot(ab, bp), dot(ac, bp)
        if d3 >= 0 and d4 <= d3:
            return at(b)
        vc = d1 * d4 - d3 * d2
        if vc <= 0 and d1 >= 0 and d3 <= 0:
            v = d1 / (d1 - d3)
            return at([a[i] + v * ab[i] for i in range(3)])
        cp = sub(p, c)
        d5, d6 = dot(ab, cp), dot(ac, cp)
        if d6 >= 0 and d5 <= d6:
            return at(c)
        vb = d5 * d2 - d1 * d6
        if vb <= 0 and d2 >= 0 and d6 <= 0:
            w = d2 / (d2 - d6)
            return at([a[i] + w * ac[i] for i in range(3)])
        va = d3 * d6 - d5 * d4
        if va <= 0 and d4 - d3 >= 0 and d5 - d6 >= 0:
            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return at([b[i] + w * (c[i] - b[i]) for i in range(3)])
        total = va + vb + vc
        if total == 0:
            raise ValueError("closest_distance_exact: a zero-area triangle reached the face branch")
        v, w = vb / total, vc / total
        return at([a[i] + v * ab[i] + w * ac[i] for i in range(3)])

    return np.sqrt(np.array([float(one(p[i], a[i], b[i], c[i])) for i in range(len(p))]))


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
    if not (np.isfinite(points).all() and np.isfinite(tri).all()):
        raise ValueError("winding_number needs finite query points and surface vertices")
    result = np.zeros(len(points))
    step = max(1, (1 << 17) // len(tri))
    for start in range(0, len(points), step):
        r = tri[None] - points[start : start + step, None, None, :]
        length = np.linalg.norm(r, axis=-1, keepdims=True)
        on_vertex = np.flatnonzero((length == 0).any(axis=(1, 2, 3)))
        if len(on_vertex):
            raise ValueError(
                f"query point {start + int(on_vertex[0])} coincides with a surface vertex; the winding number is "
                "undefined there"
            )
        unit = r / length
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


def soft_min(point, x, triangles, *, kappa, window, terms, taper):
    """Soft-minimum distance (P9e PR3s) from ``point`` to the candidate ``triangles`` (rows of particle indices
    into ``x``, given in triangle order), FP64:

        D = d_min - tau(d_min) kappa L,   L = log sum_t exp(-(d_t - d_min) / kappa),

    over the rows with d_t - d_min < window kappa (at most ``terms``: the nearest, then the others smallest by
    (d_t, row); rows with an exactly zero normal are skipped), tau the quintic smootherstep r^3 (10 - 15 r + 6 r^2) of r = d_min / (taper
    kappa), 1 for r >= 1. dD/dx = sum_t c_t dd_t/dx with c_t = tau p_t + [t nearest] (1 - tau - tau' kappa L), p the
    softmax weights. Returns a dict: d_min, D, nearest (row), rows (the window, in row order), count (window size
    before truncation), distance, closest, gamma, region, e (unit (x - c_t) / d_t; the face normal at d_t = 0),
    p, c, tau, slope (dtau/dd_min), L.
    """
    p = np.asarray(point, dtype=float)
    x = np.asarray(x, dtype=float)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0
    if not valid.any():
        raise ValueError("soft_min needs a candidate triangle with a nonzero normal")
    rows = np.flatnonzero(valid)
    closest, gamma, region = closest_point(np.broadcast_to(p, (len(rows), 3)), a[rows], b[rows], c[rows])
    distance = np.linalg.norm(p - closest, axis=1)
    d_min = distance.min()
    first = int(np.flatnonzero(distance == d_min)[0])
    nearest = int(rows[first])
    inside = np.flatnonzero(distance - d_min < window * kappa)
    others = sorted((k for k in inside if k != first), key=lambda k: (distance[k], rows[k]))
    keep = np.sort([first, *others[: terms - 1]])
    x_t = np.exp(-(distance[keep] - d_min) / kappa)
    total = x_t.sum()
    weights = x_t / total
    logarithm = np.log(total)
    r = d_min / (taper * kappa)
    tau, slope = 1.0, 0.0
    if r < 1.0:
        tau = r**3 * (10.0 - 15.0 * r + 6.0 * r * r)
        slope = 30.0 * r * r * (1.0 - r) ** 2 / (taper * kappa)
    coefficients = tau * weights
    coefficients[rows[keep] == nearest] += 1.0 - tau - slope * kappa * logarithm
    normal = face_normal(x, tri[rows[keep]])
    with np.errstate(invalid="ignore", divide="ignore"):
        e = (p - closest[keep]) / distance[keep, None]
    e = np.where((distance[keep] > 0)[:, None], e, normal)
    return {
        "d_min": d_min,
        "D": d_min - tau * kappa * logarithm,
        "nearest": nearest,
        "rows": rows[keep],
        "count": len(inside),
        "distance": distance[keep],
        "closest": closest[keep],
        "gamma": gamma[keep],
        "region": region[keep],
        "e": e,
        "p": weights,
        "c": coefficients,
        "tau": tau,
        "slope": slope,
        "L": logarithm,
    }


def soft_min_batch(points, tri_points, *, kappa, window, terms, taper, chunk=1 << 20):
    """``soft_min``'s distance for many points against one triangle list, vectorized, FP64: for each point the
    soft minimum over the rows of ``tri_points`` (T, 3, 3) with a nonzero normal, with the same window,
    truncation (the nearest, the smallest row on ties, then the others by (d_t, row), at most ``terms``) and
    taper. The window sum runs in (d_t, row) order rather than row order, a rounding-level difference. Returns a
    dict of arrays over the points: d_min, D, nearest (row), count (window size before truncation), tau, L."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    tri = np.asarray(tri_points, dtype=float).reshape(-1, 3, 3)
    valid = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) > 0
    if not valid.any():
        raise ValueError("soft_min_batch needs a candidate triangle with a nonzero normal")
    rows = np.flatnonzero(valid)
    a, b, c = tri[rows, 0], tri[rows, 1], tri[rows, 2]
    count = len(points)
    out = {
        "d_min": np.empty(count),
        "D": np.empty(count),
        "nearest": np.empty(count, dtype=np.int64),
        "count": np.empty(count, dtype=np.int64),
        "tau": np.empty(count),
        "L": np.empty(count),
    }
    step = max(1, chunk // len(rows))
    for start in range(0, count, step):
        p = points[start : start + step, None, :]
        closest, _gamma, _region = closest_point(p, a[None], b[None], c[None])
        distance = np.linalg.norm(p - closest, axis=-1)
        # A stable sort by distance keeps row order on ties: (d_t, row) order, the nearest first.
        order = np.argsort(distance, axis=1, kind="stable")
        ranked = np.take_along_axis(distance, order, axis=1)
        d_min = ranked[:, 0]
        inside = ranked - d_min[:, None] < window * kappa
        kept = inside & (np.arange(ranked.shape[1])[None, :] < terms)
        x_t = np.where(kept, np.exp(-(ranked - d_min[:, None]) / kappa), 0.0)
        logarithm = np.log(x_t.sum(axis=1))
        r = d_min / (taper * kappa)
        tau = np.where(r < 1.0, r**3 * (10.0 - 15.0 * r + 6.0 * r * r), 1.0)
        block = slice(start, start + len(p))
        out["d_min"][block] = d_min
        out["D"][block] = d_min - tau * kappa * logarithm
        out["nearest"][block] = rows[order[:, 0]]
        out["count"][block] = inside.sum(axis=1)
        out["tau"][block] = tau
        out["L"][block] = logarithm
    return out


def soft_min_response(
    particles, beta, x, triangles, sign, weight, eps, stiffness, smoothing, *, kappa, window, terms, taper, dynamic=None
):
    """Response of one contact on the soft-minimum distance: the sample point sum_j beta_j x[particles_j] (one
    particle with beta (1,) for a vertex sample), signed distance d = sign D (``soft_min``), E = w phi(d - eps).

    Returns a dict: ``soft_min``'s fields, d, energy, load (w k P P', the force is load J), coefficient (w phi''),
    support (particles: the ``own`` sample particles, then the target particles in order of first appearance in
    the window),
    jacobian (len(support), 3) of d, gradient (dE/dx = -load J), term_jacobians (m, len(support), 3) of the d_t
    (unsigned), and curvature (3 n, 3 n): the positive semidefinite part of w phi' sign Hess(D) kept by the solver,
    (tau load / kappa) Cov_p(dd_t/dx) for sign > 0, zero for sign < 0 (each d_t's own Hessian is dropped).

    The solver keeps the two largest directions of that curvature (plan K17). ``dynamic`` (particles; default all)
    selects the coordinates it acts on; over them the covariance is decomposed (``numpy.linalg.eigh``) and
    curvature_top2 (3 n, 3 n) holds the scaled two largest directions (zero elsewhere), dropped_fraction the share
    of the trace in the other directions, dropped_eigenvalue the largest of them and dropped_stiffness that
    eigenvalue times tau load / kappa over the Gauss-Newton stiffness coefficient |J|^2 (dynamic coordinates).
    """
    x = np.asarray(x, dtype=float)
    particles = [int(v) for v in np.atleast_1d(particles)]
    beta = np.atleast_1d(np.asarray(beta, dtype=float))
    point = np.einsum("j,jk->k", beta, x[particles])
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    result = soft_min(point, x, tri, kappa=kappa, window=window, terms=terms, taper=taper)
    support = list(particles)
    for row in result["rows"]:
        for v in tri[row]:
            if int(v) not in support:
                support.append(int(v))
    index = {v: k for k, v in enumerate(support)}
    m = len(result["rows"])
    term_jacobians = np.zeros((m, len(support), 3))
    for k, row in enumerate(result["rows"]):
        e = result["e"][k]
        for j, v in enumerate(particles):
            term_jacobians[k, index[v]] += beta[j] * e
        for j, v in enumerate(tri[row]):
            term_jacobians[k, index[int(v)]] -= result["gamma"][k, j] * e
    jacobian = sign * np.einsum("t,tvk->vk", result["c"], term_jacobians)
    d = sign * result["D"]
    phi, load, curvature = penalty(np.atleast_1d(d - eps), stiffness, smoothing)
    load = weight * load[0]
    flat = term_jacobians.reshape(m, -1)
    mean = result["p"] @ flat
    centred = flat - mean
    covariance = np.einsum("t,ti,tj->ij", result["p"], centred, centred)
    scale = result["tau"] * load / kappa if sign > 0 else 0.0
    moving = set(support) if dynamic is None else {int(v) for v in dynamic}
    dofs = np.array([3 * k + a for k, v in enumerate(support) if v in moving for a in range(3)], dtype=np.int64)
    values, vectors = np.linalg.eigh(covariance[np.ix_(dofs, dofs)])
    values = np.clip(values, 0.0, None)
    top = np.argsort(values)[::-1]
    truncated = np.zeros_like(covariance)
    block = sum(values[k] * np.outer(vectors[:, k], vectors[:, k]) for k in top[:2])
    truncated[np.ix_(dofs, dofs)] = scale * block
    trace = values.sum()
    dropped = values[top[2:]].sum() if len(top) > 2 else 0.0
    largest = values[top[2]] if len(top) > 2 else 0.0
    gauss = weight * curvature[0] * float(np.sum(jacobian.ravel()[dofs] ** 2))
    return {
        **result,
        "d": d,
        "own": len(particles),
        "energy": weight * phi[0],
        "load": load,
        "coefficient": weight * curvature[0],
        "support": support,
        "jacobian": jacobian,
        "gradient": -load * jacobian,
        "term_jacobians": term_jacobians,
        "curvature": scale * covariance,
        "curvature_top2": truncated,
        "dropped_fraction": dropped / trace if trace > 0 else 0.0,
        "dropped_eigenvalue": largest,
        "dropped_stiffness": scale * largest / gauss if gauss > 0 else 0.0,
    }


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
