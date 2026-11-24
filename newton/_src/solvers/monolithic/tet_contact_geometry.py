# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sample-to-surface geometry for contact between different tet bodies (P9e, PRD decision 4, method A).

Samples are the P1Q3 quadrature points of each boundary triangle (barycentric 2/3, 1/6, 1/6
and its rotations) with weight ``0.5 * rest_area / 3``: both directions of every body pair
are sampled and each carries half. A sample x and another tet body give one contact:

    c  = nearest point of x on the body's frozen candidate triangles (ties: smaller triangle),
    d  = s |x - c|,  s = +1 outside and -1 inside the body (the sign method),
    g  = d - eps,    E = w phi(g)  with the C-IE penalty phi = k P^2 / 2 (``contact._penalty64``),

where eps is the contact thickness [m] and k the face stiffness [Pa/m]. The magnitude is
always ``|x - c|``: writing edge and vertex regions as ``n_pseudo . (x - c)`` makes d jump at
region boundaries. Only the sign s depends on the method (plan K9, decided by the user after
the PR2 comparison; ``surface_sign`` keeps the methods apart so the chosen one can be wired):

- ``pseudo_normal``: sign of (x - c) . n at the nearest feature, n the face normal, the edge
  pseudo-normal (sum of the two unit face normals) or the angle-weighted vertex pseudo-normal
  (Baerentzen and Aanaes 2005);
- ``inside_element``: inside when x lies in a tet of the body (all elements of the body);
- ``winding_number``: generalized winding number of the body's closed boundary (Jacobson et al.
  2013, all its triangles, brute force), inside when w > 0.5;
- ``hybrid``: the pseudo-normal, with the winding number deciding when the pseudo-normal says
  inside or on the surface, or when |(x - c) . n_hat| < tau |x - c|.

The gradient is exact: dd/dx = n and dd/dy_j = -gamma_j n, with gamma the barycentrics of c on
its triangle (envelope theorem; also in the edge and vertex regions) and n = s e the outward unit
direction, e = (x - c) / |x - c| (the face normal oriented to x in the face region; the unit
pseudo-normal when x lies on the surface). The 18 support components are
``(beta_0 n, beta_1 n, beta_2 n, -gamma_0 n, -gamma_1 n, -gamma_2 n)`` on the sample triangle's
and the nearest triangle's vertices; the energy gradient is ``-load J``, the force ``load J`` and
the tangent the non-negative Gauss-Newton term ``coefficient J J^T`` (PRD decision 5; no tangential
term, decision 2). ``d < 0`` counts the sample as inside the other body (a diagnostic).

Positions enter as anchor-relative values: the anchor is the sample triangle's first vertex and
every position is ``(x0_i - x0_anchor) + (u_i - u_anchor)`` (start-of-step relative position plus
the exact step increment), so FP32 keeps sub-micrometre gaps.

Host tables (``build_tables``, FP64 and int) give each tet's outward boundary triangles, edges with
their two triangles, surface vertices with their triangle rings (angle weights are evaluated on the
current geometry), the elements of each tet and the sample table. ``initial_intersections`` is the
host FP64 check of PRD decision 3 and plan K5.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from .contact import _penalty64

#: P1Q3 quadrature of a triangle: barycentric (2/3, 1/6, 1/6) and its rotations.
P1Q3 = np.array(
    [[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]]
)
#: Each direction of a body pair carries half of the sample weight.
DIRECTION_WEIGHT = 0.5
#: Force components of one contact: three sample-triangle vertices and three target-triangle vertices.
SUPPORT_COMPONENTS = 18
#: Outward faces of a positively oriented tet (a, b, c, d).
TET_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])

#: Nearest-feature regions of a triangle: the face, the edges v0v1, v1v2, v2v0, the vertices v0, v1, v2.
REGION_DEGENERATE = wp.constant(-1)
REGION_FACE = wp.constant(0)
REGION_EDGE01 = wp.constant(1)
REGION_EDGE12 = wp.constant(2)
REGION_EDGE20 = wp.constant(3)
REGION_VERTEX0 = wp.constant(4)
REGION_VERTEX1 = wp.constant(5)
REGION_VERTEX2 = wp.constant(6)
#: Status of a distance or response evaluation.
STATUS_VALID = wp.constant(0)
STATUS_NONFINITE = wp.constant(1)
STATUS_NO_CANDIDATE = wp.constant(2)
#: Sign methods compared for plan K9.
SIGN_PSEUDO_NORMAL = wp.constant(0)
SIGN_INSIDE_ELEMENT = wp.constant(1)
SIGN_WINDING_NUMBER = wp.constant(2)
SIGN_HYBRID = wp.constant(3)
SIGN_METHODS = {
    "pseudo_normal": int(SIGN_PSEUDO_NORMAL),
    "inside_element": int(SIGN_INSIDE_ELEMENT),
    "winding_number": int(SIGN_WINDING_NUMBER),
    "hybrid": int(SIGN_HYBRID),
}


# ---- host tables ----------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class SurfaceTables:
    """Host tables of the tet bodies' closed boundaries and samples (int32 indices, FP64 values).

    Triangles are grouped by tet ``k`` (``tet_triangle_start``) and, within a tet, ordered by their sorted
    particle triple; sample ``s`` is quadrature point ``s % 3`` of triangle ``s // 3``.
    """

    tet_count: int
    triangles: np.ndarray
    """(T, 3) particle ids, outward winding."""
    triangle_tet: np.ndarray
    triangle_face: np.ndarray
    """(T,) Model triangle index of each boundary triangle, -1 when built without ``tri_indices``."""
    tet_triangle_start: np.ndarray
    triangle_edges: np.ndarray
    """(T, 3) edge id of the local edges v0v1, v1v2, v2v0."""
    edge_vertices: np.ndarray
    edge_triangles: np.ndarray
    """(E, 2) the two triangles of each edge."""
    corner_vertex: np.ndarray
    """(T, 3) surface vertex id of each corner."""
    vertex_particle: np.ndarray
    ring_start: np.ndarray
    """(V + 1,) offsets of each surface vertex's (triangle, corner) ring."""
    ring_triangle: np.ndarray
    ring_corner: np.ndarray
    tet_element_start: np.ndarray
    elements: np.ndarray
    """(M, 4) particle ids of the elements, grouped by tet, positively oriented at rest."""
    element_index: np.ndarray
    rest_area: np.ndarray
    sample_triangle: np.ndarray
    sample_bary: np.ndarray
    sample_weight: np.ndarray
    sample_tet: np.ndarray


def _orient(a, b, c, d):
    return np.einsum("...i,...i->...", b - a, np.cross(c - a, d - a))


def build_tables(rest_positions, tet_indices, element_tet, tri_indices=None, face_tet=None) -> SurfaceTables:
    """Boundary, adjacency and sample tables of the tet bodies (host, FP64).

    ``element_tet`` gives the body ``k`` (0 .. n - 1, each present) of every element. Each body's boundary
    must be a closed 2-manifold. With ``tri_indices`` every boundary triangle is matched to its Model
    triangle (restricted to the faces with ``face_tet == k`` when ``face_tet`` is given); a boundary
    triangle without a Model triangle raises.
    """
    rest = np.asarray(rest_positions, dtype=np.float64)
    tets = np.asarray(tet_indices, dtype=np.int64).reshape(-1, 4)
    owner = np.asarray(element_tet, dtype=np.int64)
    if owner.shape != (len(tets),):
        raise ValueError(f"element_tet needs one tet number per element, got {owner.shape} for {len(tets)}")
    count = int(owner.max()) + 1 if len(owner) else 0
    if count < 1 or owner.min() < 0 or set(owner.tolist()) != set(range(count)):
        raise ValueError("element_tet must number the tets 0 .. n - 1, each with at least one element")
    lookup = None
    if tri_indices is not None:
        faces = np.asarray(tri_indices, dtype=np.int64).reshape(-1, 3)
        owners = np.full(len(faces), -1) if face_tet is None else np.asarray(face_tet, dtype=np.int64)
        lookup = {}
        for index, face in enumerate(faces):
            lookup.setdefault((int(owners[index]) if face_tet is not None else -1, *sorted(face.tolist())), index)
    triangles, triangle_tet, triangle_face, starts = [], [], [], [0]
    edge_vertices, edge_triangles, triangle_edges = [], [], []
    vertex_particle, rings = [], []
    corner_vertex = []
    elements, element_index, element_starts = [], [], [0]
    for k in range(count):
        rows = np.flatnonzero(owner == k)
        oriented = tets[rows].copy()
        volume = _orient(*(rest[oriented[:, i]] for i in range(4)))
        if np.any(~(np.abs(volume) > 0)):
            raise ValueError(f"tet {k} element {int(rows[np.argmin(np.abs(volume))])} has zero rest volume")
        flip = volume < 0
        oriented[flip, 0], oriented[flip, 1] = oriented[flip, 1], oriented[flip, 0].copy()
        elements.append(oriented)
        element_index.append(rows)
        element_starts.append(element_starts[-1] + len(rows))
        faces = oriented[:, TET_FACES].reshape(-1, 3)
        key = np.sort(faces, axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        if counts.max() > 2:
            raise ValueError(f"tet {k} has a face shared by more than two elements")
        boundary = faces[counts[inverse.ravel()] == 1]
        boundary = boundary[np.lexsort(np.sort(boundary, axis=1).T[::-1])]
        base = len(triangles)
        edges = {}
        for local, tri in enumerate(boundary):
            t = base + local
            triangles.append(tri)
            triangle_tet.append(k)
            if lookup is None:
                triangle_face.append(-1)
            else:
                index = lookup.get((k if face_tet is not None else -1, *sorted(tri.tolist())))
                if index is None:
                    raise ValueError(
                        f"tri_indices has no triangle for boundary triangle {sorted(tri.tolist())} of tet {k}"
                    )
                triangle_face.append(index)
            ids = []
            for i in range(3):
                pair = tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
                if pair not in edges:
                    edges[pair] = len(edge_vertices)
                    edge_vertices.append(pair)
                    edge_triangles.append([])
                edge_triangles[edges[pair]].append(t)
                ids.append(edges[pair])
            triangle_edges.append(ids)
        for pair, edge in edges.items():
            if len(edge_triangles[edge]) != 2:
                raise ValueError(
                    f"tet {k} boundary is not closed: edge {pair} has {len(edge_triangles[edge])} triangles"
                )
        particles = np.unique(boundary)
        first = len(vertex_particle)
        slot = {int(p): first + i for i, p in enumerate(particles)}
        vertex_particle.extend(int(p) for p in particles)
        ring = [[] for _ in particles]
        for local, tri in enumerate(boundary):
            corner_vertex.append([slot[int(v)] for v in tri])
            for corner, v in enumerate(tri):
                ring[slot[int(v)] - first].append((base + local, corner))
        rings.extend(ring)
        starts.append(len(triangles))
    triangles = np.asarray(triangles, dtype=np.int32)
    ring_start = np.r_[0, np.cumsum([len(r) for r in rings])].astype(np.int32)
    ring_flat = np.asarray([entry for r in rings for entry in r], dtype=np.int32)
    points = rest[triangles]
    area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) / 2
    if np.any(~(area > 0)):
        raise ValueError(f"boundary triangle {int(np.argmin(area))} has zero rest area")
    triangle_tet = np.asarray(triangle_tet, dtype=np.int32)
    return SurfaceTables(
        tet_count=count,
        triangles=triangles,
        triangle_tet=triangle_tet,
        triangle_face=np.asarray(triangle_face, dtype=np.int32),
        tet_triangle_start=np.asarray(starts, dtype=np.int32),
        triangle_edges=np.asarray(triangle_edges, dtype=np.int32),
        edge_vertices=np.asarray(edge_vertices, dtype=np.int32),
        edge_triangles=np.asarray(edge_triangles, dtype=np.int32),
        corner_vertex=np.asarray(corner_vertex, dtype=np.int32),
        vertex_particle=np.asarray(vertex_particle, dtype=np.int32),
        ring_start=ring_start,
        ring_triangle=ring_flat[:, 0].copy(),
        ring_corner=ring_flat[:, 1].copy(),
        tet_element_start=np.asarray(element_starts, dtype=np.int32),
        elements=np.concatenate(elements).astype(np.int32),
        element_index=np.concatenate(element_index).astype(np.int32),
        rest_area=area,
        sample_triangle=np.repeat(np.arange(len(triangles), dtype=np.int32), 3),
        sample_bary=np.tile(P1Q3, (len(triangles), 1)),
        sample_weight=np.repeat(DIRECTION_WEIGHT * area / 3.0, 3),
        sample_tet=np.repeat(triangle_tet, 3),
    )


def tables_from_model(model, actors) -> SurfaceTables:
    """``build_tables`` from a Model's rest positions and the tet actors' element and face tables."""
    if not model.tet_count:
        raise ValueError("Tet contact geometry needs tets in the Model")
    return build_tables(
        model.particle_q.numpy(),
        model.tet_indices.numpy(),
        actors.element_tet,
        tri_indices=model.tri_indices.numpy(),
        face_tet=actors.face_tet,
    )


@wp.struct
class Surface:
    """Device copy of the integer tables of ``SurfaceTables``."""

    triangles: wp.array[wp.vec3i]
    tet_triangle_start: wp.array[int]
    triangle_edges: wp.array[wp.vec3i]
    edge_triangles: wp.array[wp.vec2i]
    corner_vertex: wp.array[wp.vec3i]
    ring_start: wp.array[int]
    ring_triangle: wp.array[int]
    ring_corner: wp.array[int]
    tet_element_start: wp.array[int]
    elements: wp.array[wp.vec4i]


def device_surface(tables: SurfaceTables, device) -> Surface:
    surface = Surface()
    surface.triangles = wp.array(tables.triangles, dtype=wp.vec3i, device=device)
    surface.tet_triangle_start = wp.array(tables.tet_triangle_start, dtype=int, device=device)
    surface.triangle_edges = wp.array(tables.triangle_edges, dtype=wp.vec3i, device=device)
    surface.edge_triangles = wp.array(tables.edge_triangles, dtype=wp.vec2i, device=device)
    surface.corner_vertex = wp.array(tables.corner_vertex, dtype=wp.vec3i, device=device)
    surface.ring_start = wp.array(tables.ring_start, dtype=int, device=device)
    surface.ring_triangle = wp.array(tables.ring_triangle, dtype=int, device=device)
    surface.ring_corner = wp.array(tables.ring_corner, dtype=int, device=device)
    surface.tet_element_start = wp.array(tables.tet_element_start, dtype=int, device=device)
    surface.elements = wp.array(tables.elements, dtype=wp.vec4i, device=device)
    return surface


# ---- device geometry (precision generic) ----------------------------------------------------------------------


@wp.func
def anchor_relative(x0: wp.array[Any], u: wp.array[Any], i: int, anchor: int):
    """Position of particle i relative to ``anchor``: start-of-step offset plus the exact step increment."""
    return (x0[i] - x0[anchor]) + (u[i] - u[anchor])


@wp.func
def sample_position(x0: wp.array[Any], u: wp.array[Any], vertices: wp.vec3i, beta: Any):
    """Sample point relative to its triangle's first vertex (the anchor of all its contacts)."""
    anchor = vertices[0]
    return beta[1] * anchor_relative(x0, u, vertices[1], anchor) + beta[2] * anchor_relative(x0, u, vertices[2], anchor)


@wp.func
def _ratio(numerator: Any, denominator: Any):
    if denominator > type(denominator)(0.0):
        return numerator / denominator
    return type(denominator)(0.0)


@wp.func
def triangle_closest_point(p: Any, a: Any, b: Any, c: Any):
    """Nearest point of p on triangle abc, its barycentrics and region (Ericson's region tests).

    Returns ``REGION_DEGENERATE`` (and the vertex a) for a triangle of zero area reached in the face region.
    """
    zero = type(p[0])(0.0)
    one = type(p[0])(1.0)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= zero and d2 <= zero:
        return a, type(p)(one, zero, zero), REGION_VERTEX0
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= zero and d4 <= d3:
        return b, type(p)(zero, one, zero), REGION_VERTEX1
    vc = d1 * d4 - d3 * d2
    if vc <= zero and d1 >= zero and d3 <= zero:
        v = _ratio(d1, d1 - d3)
        return a + v * ab, type(p)(one - v, v, zero), REGION_EDGE01
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= zero and d5 <= d6:
        return c, type(p)(zero, zero, one), REGION_VERTEX2
    vb = d5 * d2 - d1 * d6
    if vb <= zero and d2 >= zero and d6 <= zero:
        w = _ratio(d2, d2 - d6)
        return a + w * ac, type(p)(one - w, zero, w), REGION_EDGE20
    va = d3 * d6 - d5 * d4
    if va <= zero and d4 - d3 >= zero and d5 - d6 >= zero:
        w = _ratio(d4 - d3, (d4 - d3) + (d5 - d6))
        return b + w * (c - b), type(p)(zero, one - w, w), REGION_EDGE12
    total = va + vb + vc
    if not (total > zero):
        return a, type(p)(one, zero, zero), REGION_DEGENERATE
    v = vb / total
    w = vc / total
    return a + v * ab + w * ac, type(p)(one - v - w, v, w), REGION_FACE


@wp.func
def nearest_triangle(
    p: Any,
    x0: wp.array[Any],
    u: wp.array[Any],
    anchor: int,
    surface: Surface,
    candidates: wp.array[int],
    start: int,
    end: int,
):
    """Nearest of the candidate triangles ``candidates[start:end]`` to p (anchor-relative).

    Returns (triangle or -1, squared distance, nearest point, its barycentrics, region). Equal squared distances
    take the smaller triangle index, so the result does not depend on the candidate order. Triangles of zero
    area are skipped (their edges belong to neighbouring triangles).
    """
    best = int(-1)
    best_d2 = type(p[0])(0.0)
    best_point = type(p)(type(p[0])(0.0))
    best_bary = type(p)(type(p[0])(0.0))
    best_region = int(REGION_DEGENERATE)
    for j in range(start, end):
        t = candidates[j]
        tri = surface.triangles[t]
        q, bary, region = triangle_closest_point(
            p,
            anchor_relative(x0, u, tri[0], anchor),
            anchor_relative(x0, u, tri[1], anchor),
            anchor_relative(x0, u, tri[2], anchor),
        )
        if region != REGION_DEGENERATE:
            e = p - q
            d2 = wp.dot(e, e)
            if best < 0 or d2 < best_d2 or (d2 == best_d2 and t < best):
                best = t
                best_d2 = d2
                best_point = q
                best_bary = bary
                best_region = region
    return best, best_d2, best_point, best_bary, best_region


@wp.func
def _unit_normal(a: Any, b: Any, c: Any):
    n = wp.cross(b - a, c - a)
    length = wp.length(n)
    if length > type(length)(0.0):
        return n / length
    return n * type(length)(0.0)


@wp.func
def _normalized(n: Any):
    length = wp.length(n)
    if length > type(length)(0.0):
        return n / length
    return n * type(length)(0.0)


@wp.func
def _triangle_normal(x0: wp.array[Any], u: wp.array[Any], anchor: int, surface: Surface, t: int):
    tri = surface.triangles[t]
    return _unit_normal(
        anchor_relative(x0, u, tri[0], anchor),
        anchor_relative(x0, u, tri[1], anchor),
        anchor_relative(x0, u, tri[2], anchor),
    )


@wp.func
def feature_normal(triangle: int, region: int, x0: wp.array[Any], u: wp.array[Any], anchor: int, surface: Surface):
    """Unit angle-weighted pseudo-normal of the feature of ``triangle`` named by ``region`` (current geometry)."""
    if region == REGION_FACE or region == REGION_DEGENERATE:
        return _triangle_normal(x0, u, anchor, surface, triangle)
    if region <= REGION_EDGE20:
        faces = surface.edge_triangles[surface.triangle_edges[triangle][region - REGION_EDGE01]]
        return _normalized(
            _triangle_normal(x0, u, anchor, surface, faces[0]) + _triangle_normal(x0, u, anchor, surface, faces[1])
        )
    vertex = surface.corner_vertex[triangle][region - REGION_VERTEX0]
    n = _triangle_normal(x0, u, anchor, surface, triangle) * type(x0[0][0])(0.0)
    for j in range(surface.ring_start[vertex], surface.ring_start[vertex + 1]):
        t = surface.ring_triangle[j]
        k = surface.ring_corner[j]
        tri = surface.triangles[t]
        corner = anchor_relative(x0, u, tri[k], anchor)
        e1 = anchor_relative(x0, u, tri[(k + 1) % 3], anchor) - corner
        e2 = anchor_relative(x0, u, tri[(k + 2) % 3], anchor) - corner
        lengths = wp.length(e1) * wp.length(e2)
        if lengths > type(lengths)(0.0):
            cosine = wp.clamp(wp.dot(e1, e2) / lengths, type(lengths)(-1.0), type(lengths)(1.0))
            n += wp.acos(cosine) * _unit_normal(corner, corner + e1, corner + e2)
    return _normalized(n)


@wp.func
def winding_number(p: Any, x0: wp.array[Any], u: wp.array[Any], anchor: int, surface: Surface, tet: int):
    """Generalized winding number of the closed boundary of ``tet`` at p (brute force over its triangles)."""
    total = type(p[0])(0.0)
    for t in range(surface.tet_triangle_start[tet], surface.tet_triangle_start[tet + 1]):
        tri = surface.triangles[t]
        a = anchor_relative(x0, u, tri[0], anchor) - p
        b = anchor_relative(x0, u, tri[1], anchor) - p
        c = anchor_relative(x0, u, tri[2], anchor) - p
        la = wp.length(a)
        lb = wp.length(b)
        lc = wp.length(c)
        numerator = wp.dot(a, wp.cross(b, c))
        denominator = la * lb * lc + wp.dot(a, b) * lc + wp.dot(a, c) * lb + wp.dot(b, c) * la
        total += wp.atan2(numerator, denominator)
    return total / (type(p[0])(2.0) * type(p[0])(wp.pi))


@wp.func
def _orientation(a: Any, b: Any, c: Any, d: Any):
    return wp.dot(b - a, wp.cross(c - a, d - a))


@wp.func
def inside_element(p: Any, x0: wp.array[Any], u: wp.array[Any], anchor: int, surface: Surface, tet: int):
    """1 when p lies in (or on) an element of ``tet``: its four barycentric volumes have the element's sign."""
    found = int(0)
    zero = type(p[0])(0.0)
    for m in range(surface.tet_element_start[tet], surface.tet_element_start[tet + 1]):
        e = surface.elements[m]
        a = anchor_relative(x0, u, e[0], anchor)
        b = anchor_relative(x0, u, e[1], anchor)
        c = anchor_relative(x0, u, e[2], anchor)
        d = anchor_relative(x0, u, e[3], anchor)
        volume = _orientation(a, b, c, d)
        if volume != zero:
            s = wp.sign(volume)
            if (
                s * _orientation(p, b, c, d) >= zero
                and s * _orientation(a, p, c, d) >= zero
                and s * _orientation(a, b, p, d) >= zero
                and s * _orientation(a, b, c, p) >= zero
            ):
                found = int(1)
    return found


@wp.func
def surface_sign(
    method: int,
    tau: Any,
    p: Any,
    point: Any,
    distance: Any,
    triangle: int,
    region: int,
    x0: wp.array[Any],
    u: wp.array[Any],
    anchor: int,
    surface: Surface,
    tet: int,
):
    """Sign s (+1 outside, -1 inside ``tet``) of a sample at ``distance`` from its nearest ``point``.

    Returns (s, unit pseudo-normal of the nearest feature, 1 when the hybrid's winding number decided).
    """
    one = type(tau)(1.0)
    n_hat = feature_normal(triangle, region, x0, u, anchor, surface)
    along = wp.dot(p - point, n_hat)
    s = wp.where(along >= type(tau)(0.0), one, -one)
    decided = int(0)
    if method == SIGN_INSIDE_ELEMENT:
        s = wp.where(inside_element(p, x0, u, anchor, surface, tet) != 0, -one, one)
    elif method == SIGN_WINDING_NUMBER:
        s = wp.where(winding_number(p, x0, u, anchor, surface, tet) > type(tau)(0.5), -one, one)
    elif method == SIGN_HYBRID:
        if along <= type(tau)(0.0) or wp.abs(along) < tau * distance:
            decided = int(1)
            s = wp.where(winding_number(p, x0, u, anchor, surface, tet) > type(tau)(0.5), -one, one)
    return s, n_hat, decided


@wp.func
def tet_signed_distance(
    method: int,
    tau: Any,
    p: Any,
    x0: wp.array[Any],
    u: wp.array[Any],
    anchor: int,
    surface: Surface,
    tet: int,
    candidates: wp.array[int],
    start: int,
    end: int,
):
    """Signed distance of the anchor-relative sample p to ``tet`` over the frozen candidates [start, end).

    Returns (status, d, nearest triangle, gamma, region, n, decided): d = s |p - c|, gamma the barycentrics of
    the nearest point c, n the outward unit gradient dd/dp, ``decided`` 1 when the hybrid used the winding
    number. Status 2 when no candidate remains, 1 when a value is not finite.
    """
    zero = type(tau)(0.0)
    triangle, d2, point, gamma, region = nearest_triangle(p, x0, u, anchor, surface, candidates, start, end)
    if triangle < 0:
        return STATUS_NO_CANDIDATE, zero, int(-1), type(p)(zero), int(REGION_DEGENERATE), type(p)(zero), int(0)
    distance = wp.sqrt(d2)
    s, n_hat, decided = surface_sign(method, tau, p, point, distance, triangle, region, x0, u, anchor, surface, tet)
    n = n_hat
    if distance > zero:
        e = (p - point) / distance
        if region == REGION_FACE:
            # In the face region x - c is along the face normal; orient the normal instead of normalizing.
            e = wp.where(wp.dot(p - point, n_hat) >= zero, n_hat, -n_hat)
        n = s * e
    d = s * distance
    status = int(STATUS_VALID)
    if not (wp.isfinite(d) and wp.isfinite(n) and wp.isfinite(gamma)):
        status = int(STATUS_NONFINITE)
    return status, d, triangle, gamma, region, n, decided


@wp.func
def tet_pair_response(d: Any, weight: Any, eps: Any, stiffness: Any, smoothing: Any):
    """Energy w phi(d - eps), load w k P P' (>= 0, the force is load J) and the Gauss-Newton coefficient
    w phi'' (>= 0) of one contact. Status 1 when a value is not finite."""
    phi, load, curvature = _penalty64(d - eps, stiffness, smoothing)
    energy = weight * phi
    force = weight * load
    coefficient = weight * curvature
    status = int(STATUS_VALID)
    if not (wp.isfinite(energy) and wp.isfinite(force) and wp.isfinite(coefficient)):
        status = int(STATUS_NONFINITE)
    return status, energy, force, coefficient


@wp.func
def support_component(beta: Any, gamma: Any, n: Any, k: int):
    """Component k (0..17) of J = (beta_0 n, beta_1 n, beta_2 n, -gamma_0 n, -gamma_1 n, -gamma_2 n)."""
    vertex = k // 3
    axis = k - 3 * vertex
    if vertex < 3:
        return beta[vertex] * n[axis]
    return -gamma[vertex - 3] * n[axis]


# ---- host FP64 initial intersection check (PRD decision 3, plan K5) -------------------------------------------


class TetIntersectionError(ValueError):
    """Bodies intersect at the initial state; ``intersections`` lists every item found."""

    def __init__(self, intersections, limit=10):
        self.intersections = intersections
        lines = [_describe(item) for item in intersections[:limit]]
        more = len(intersections) - limit
        if more > 0:
            lines.append(f"... and {more} more")
        super().__init__(
            f"Tet bodies intersect initially ({len(intersections)} item(s)); tet contact requires "
            "intersection-free assets:\n  " + "\n  ".join(lines)
        )


def _describe(item):
    a, b = item["tets"]
    if item["kind"] == "triangles":
        ta, tb = item["triangles"]
        fa, fb = item["faces"]
        return (
            f"tet {a} triangle {ta} (Model face {fa}) strictly intersects tet {b} triangle {tb} (Model face {fb}), "
            f"depth {item['depth']:.6g} m"
        )
    return (
        f"tet {a} sample {item['sample']} (triangle {item['triangle']}, Model face {item['face']}) is inside tet {b} "
        f"at depth {item['depth']:.6g} m (nearest triangle {item['target_triangle']})"
    )


def _closest_points(p, a, b, c):
    """Vectorized FP64 version of ``triangle_closest_point`` (same region tests and order)."""
    p, a, b, c = np.broadcast_arrays(*(np.asarray(v, dtype=np.float64) for v in (p, a, b, c)))

    def dot(x, y):
        return np.einsum("...i,...i->...", x, y)

    def ratio(n, d):
        return np.where(d > 0, n / np.where(d > 0, d, 1.0), 0.0)

    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    shape = p.shape[:-1]
    point = np.zeros(p.shape)
    bary = np.zeros(p.shape)
    region = np.full(shape, int(REGION_DEGENERATE))
    done = np.zeros(shape, dtype=bool)

    def take(mask, q, weights, code):
        mask = mask & ~done
        point[mask] = q[mask]
        bary[mask] = weights[mask]
        region[mask] = code
        done[mask] = True

    zeros = np.zeros(shape)
    ones = np.ones(shape)
    take((d1 <= 0) & (d2 <= 0), a, np.stack([ones, zeros, zeros], -1), int(REGION_VERTEX0))
    take((d3 >= 0) & (d4 <= d3), b, np.stack([zeros, ones, zeros], -1), int(REGION_VERTEX1))
    v = ratio(d1, d1 - d3)
    take((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + v[..., None] * ab, np.stack([1 - v, v, zeros], -1), int(REGION_EDGE01))
    take((d6 >= 0) & (d5 <= d6), c, np.stack([zeros, zeros, ones], -1), int(REGION_VERTEX2))
    w = ratio(d2, d2 - d6)
    take((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + w[..., None] * ac, np.stack([1 - w, zeros, w], -1), int(REGION_EDGE20))
    w = ratio(d4 - d3, (d4 - d3) + (d5 - d6))
    take(
        (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
        b + w[..., None] * (c - b),
        np.stack([zeros, 1 - w, w], -1),
        int(REGION_EDGE12),
    )
    total = va + vb + vc
    v, w = ratio(vb, total), ratio(vc, total)
    take(total > 0, a + v[..., None] * ab + w[..., None] * ac, np.stack([1 - v - w, v, w], -1), int(REGION_FACE))
    point[~done] = a[~done]
    return point, bary, region


def _host_samples(x, tables, rows):
    """Sample points in the anchor form x0 + b1 (x1 - x0) + b2 (x2 - x0) (a flat face keeps its plane exactly)."""
    tri = x[tables.triangles[tables.sample_triangle[rows]]]
    b = tables.sample_bary[rows]
    return tri[:, 0] + b[:, 1:2] * (tri[:, 1] - tri[:, 0]) + b[:, 2:3] * (tri[:, 2] - tri[:, 0])


def _host_nearest(points, x, tables, tet, chunk=1 << 18):
    first, last = (int(v) for v in tables.tet_triangle_start[tet : tet + 2])
    tri = x[tables.triangles[first:last]]
    count = len(points)
    distance = np.empty(count)
    triangle = np.empty(count, dtype=np.int64)
    point = np.empty((count, 3))
    region = np.empty(count, dtype=np.int64)
    step = max(1, chunk // max(1, len(tri)))
    for s in range(0, count, step):
        p = points[s : s + step, None, :]
        q, _bary, r = _closest_points(p, tri[None, :, 0], tri[None, :, 1], tri[None, :, 2])
        d2 = np.einsum("...i,...i->...", p - q, p - q)
        d2 = np.where(r == int(REGION_DEGENERATE), np.inf, d2)
        k = np.argmin(d2, axis=1)
        rows = np.arange(len(k))
        distance[s : s + step] = np.sqrt(d2[rows, k])
        triangle[s : s + step] = first + k
        point[s : s + step] = q[rows, k]
        region[s : s + step] = r[rows, k]
    return distance, triangle, point, region


def _host_unit(v):
    length = np.linalg.norm(v)
    return v / length if length > 0 else np.zeros(3)


def _host_feature_normal(x, tables, triangle, region):
    tri = tables.triangles[triangle]

    def face(t):
        a, b, c = x[tables.triangles[t]]
        return _host_unit(np.cross(b - a, c - a))

    if region in (int(REGION_FACE), int(REGION_DEGENERATE)):
        return face(triangle)
    if region <= int(REGION_EDGE20):
        t0, t1 = tables.edge_triangles[tables.triangle_edges[triangle][region - int(REGION_EDGE01)]]
        return _host_unit(face(t0) + face(t1))
    vertex = tables.corner_vertex[triangle][region - int(REGION_VERTEX0)]
    n = np.zeros(3)
    for j in range(tables.ring_start[vertex], tables.ring_start[vertex + 1]):
        t, k = tables.ring_triangle[j], tables.ring_corner[j]
        v = tables.triangles[t]
        e1, e2 = x[v[(k + 1) % 3]] - x[v[k]], x[v[(k + 2) % 3]] - x[v[k]]
        lengths = np.linalg.norm(e1) * np.linalg.norm(e2)
        if lengths > 0:
            n += np.arccos(np.clip(np.dot(e1, e2) / lengths, -1.0, 1.0)) * face(t)
    del tri
    return _host_unit(n)


def _host_winding(points, x, tables, tet, chunk=1 << 18):
    first, last = (int(v) for v in tables.tet_triangle_start[tet : tet + 2])
    tri = x[tables.triangles[first:last]]
    result = np.zeros(len(points))
    step = max(1, chunk // max(1, len(tri)))
    for s in range(0, len(points), step):
        r = tri[None] - points[s : s + step, None, None, :]
        a, b, c = r[..., 0, :], r[..., 1, :], r[..., 2, :]
        la, lb, lc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
        numerator = np.einsum("...i,...i->...", a, np.cross(b, c))
        denominator = (
            la * lb * lc
            + np.einsum("...i,...i->...", a, b) * lc
            + np.einsum("...i,...i->...", a, c) * lb
            + np.einsum("...i,...i->...", b, c) * la
        )
        result[s : s + step] = np.arctan2(numerator, denominator).sum(axis=1) / (2.0 * np.pi)
    return result


def _host_signed(points, x, tables, tet):
    """(d, nearest triangle) of points to ``tet`` over all its triangles, FP64. Inside needs both the pseudo-normal
    ((x - c) . n < 0) and the winding number (w > 0.5); a point exactly on a face plane is touching (d = +|x - c|)."""
    distance, triangle, point, region = _host_nearest(points, x, tables, tet)
    along = np.array(
        [
            np.dot(points[i] - point[i], _host_feature_normal(x, tables, triangle[i], region[i]))
            for i in range(len(points))
        ]
    ).reshape(len(points))
    inside = along < 0
    if inside.any():
        inside[inside] = _host_winding(points[inside], x, tables, tet) > 0.5
    return np.where(inside, -distance, distance), triangle


def _strict_cross(p, q, a, b, c):
    sp, sq = _orient(a, b, c, p), _orient(a, b, c, q)
    s1, s2, s3 = _orient(p, q, a, b), _orient(p, q, b, c), _orient(p, q, c, a)
    inside = ((s1 > 0) & (s2 > 0) & (s3 > 0)) | ((s1 < 0) & (s2 < 0) & (s3 < 0))
    return (sp * sq < 0) & inside


def strict_triangle_intersections(t1, t2):
    """Paired triangles (m, 3, 3) intersect strictly: an edge of one crosses the other's interior (FP64 orientation
    tests; touching and coplanar contact are not strict intersections)."""
    t1, t2 = np.asarray(t1, dtype=np.float64), np.asarray(t2, dtype=np.float64)
    hit = np.zeros(t1.shape[:-2], dtype=bool)
    for s, t in ((t1, t2), (t2, t1)):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            hit |= _strict_cross(s[..., i, :], s[..., j, :], t[..., 0, :], t[..., 1, :], t[..., 2, :])
    return hit


def _tet_range(tables, k):
    return range(int(tables.tet_triangle_start[k]), int(tables.tet_triangle_start[k + 1]))


def find_initial_intersections(positions, tables: SurfaceTables, eps):
    """Host FP64 check of every pair of different tets (PRD decision 3, plan K5).

    Returns (intersections, pre_compressed). ``intersections`` lists dicts: ``kind`` "triangles" (a strictly
    intersecting boundary triangle pair, depth = the deepest vertex of either triangle inside the other tet, 0
    when only edges cross) or "sample" (a sample inside another tet, depth = -d). ``pre_compressed`` lists
    (source tet, sample, target tet, d) with 0 <= d < eps, i.e. -eps <= g < 0.
    """
    x = np.asarray(positions, dtype=np.float64)
    if not (np.isfinite(eps) and eps >= 0):
        raise ValueError(f"eps must be finite and non-negative, got {eps}")
    used = np.unique(tables.triangles)
    if used.max(initial=-1) >= len(x) or not np.isfinite(x[used]).all():
        raise ValueError("positions must cover every tet boundary particle with finite values")
    boxes = []
    for k in range(tables.tet_count):
        tri = x[tables.triangles[_tet_range(tables, k)]]
        boxes.append((tri.reshape(-1, 3).min(axis=0), tri.reshape(-1, 3).max(axis=0)))
    intersections, pre = [], []
    for a in range(tables.tet_count):
        rows = np.flatnonzero(tables.sample_tet == a)
        samples = _host_samples(x, tables, rows)
        for b in range(tables.tet_count):
            if a == b:
                continue
            lo, hi = boxes[b]
            if a < b and np.all(boxes[a][0] <= hi) and np.all(lo <= boxes[a][1]):
                intersections.extend(_triangle_items(x, tables, a, b))
            near = np.flatnonzero(np.all((samples >= lo - eps) & (samples <= hi + eps), axis=1))
            if not len(near):
                continue
            d, triangle = _host_signed(samples[near], x, tables, b)
            for i in np.flatnonzero(d < 0):
                s = int(rows[near[i]])
                t = int(tables.sample_triangle[s])
                intersections.append(
                    {
                        "kind": "sample",
                        "tets": (a, b),
                        "sample": s,
                        "triangle": t,
                        "face": int(tables.triangle_face[t]),
                        "target_triangle": int(triangle[i]),
                        "depth": float(-d[i]),
                    }
                )
            for i in np.flatnonzero((d >= 0) & (d < eps)):
                pre.append((a, int(rows[near[i]]), b, float(d[i])))
    return intersections, pre


def _triangle_items(x, tables, a, b):
    ta, tb = list(_tet_range(tables, a)), list(_tet_range(tables, b))
    pa, pb = x[tables.triangles[ta]], x[tables.triangles[tb]]
    lo_a, hi_a, lo_b, hi_b = pa.min(1), pa.max(1), pb.min(1), pb.max(1)
    items = []
    for i in range(len(ta)):
        overlap = np.flatnonzero(np.all((lo_a[i] <= hi_b) & (lo_b <= hi_a[i]), axis=1))
        if not len(overlap):
            continue
        hit = overlap[strict_triangle_intersections(np.repeat(pa[i : i + 1], len(overlap), 0), pb[overlap])]
        for j in hit:
            depth = 0.0
            for source, target, vertices in ((a, b, pa[i]), (b, a, pb[j])):
                d, _ = _host_signed(vertices, x, tables, target)
                depth = max(depth, float(np.max(-d, initial=0.0)))
                del source
            items.append(
                {
                    "kind": "triangles",
                    "tets": (a, b),
                    "triangles": (ta[i], tb[j]),
                    "faces": (int(tables.triangle_face[ta[i]]), int(tables.triangle_face[tb[j]])),
                    "depth": depth,
                }
            )
    return items


def initial_intersections(positions, tables: SurfaceTables, eps):
    """Pre-compressed pairs (source tet, sample, target tet, d), 0 <= d < eps; raises ``TetIntersectionError``
    naming tets, triangles and depths when different tets intersect strictly or a sample lies inside another
    tet (``find_initial_intersections``)."""
    intersections, pre = find_initial_intersections(positions, tables, eps)
    if intersections:
        raise TetIntersectionError(intersections)
    return pre
