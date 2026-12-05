# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frictionless contact between different tet bodies inside the monolithic transaction (P9e).

Samples of every tet body are tested against the closed boundary of every other tet body
(``tet_contact_geometry``; PRD decision 4 as revised by the user on 2026-11-25):

- triangle samples: the P1Q3 points (barycentric 2/3, 1/6, 1/6 and rotations) of each
  boundary triangle t, sample ``s = 3 t + q``, each with weight ``0.5 (1 - alpha) A_t / 3``;
- vertex samples: each boundary vertex v, sample ``s = 3 T + v``, with weight
  ``0.5 alpha sum_{t at v} A_t / 3``.

Weight rule (``VERTEX_FRACTION`` = alpha = 1/7). Each triangle hands the fraction alpha of its rest
area to its corners, a third to each, and keeps 1 - alpha for its three P1Q3 points; 0.5 is the
weight of each direction of a body pair. Per triangle this is a six-point rule (three P1Q3 points,
three corners) whose weights sum to the area and integrate linear functions exactly for every alpha,
so the samples of a body sum to half its area and no area is counted twice: wherever all six points
of every triangle of a region see the same gap g, the region's samples carry k (eps - g) / 2 per unit
area in each direction. Only at the rim of a contact patch does a loaded vertex sample also carry the
shares alpha A_s / 3 of rim triangles s off the patch (the side faces of a pressed plate), so one
direction of face contact on a patch of area A carries k (eps - g) (A + alpha R) / 2, R the sum of
those shares (about 2 h / L of the patch area for a square patch of side L meshed at h, the side
triangles' height). alpha = 1/7 gives every
sample the same weight on a mesh whose vertices all have six triangles (F = 2 V: 3.5 samples per
triangle, 2 A / 7 each); vertex samples are ordinary quadrature points there, not a stronger guard.

Candidates. At every Newton refresh a hash grid of boundary-triangle centroids, built from the current
and the step-start positions, finds the (sample, triangle) pairs of different tets where the sample
lies in the triangle's box grown by ``thickness + normal_smoothing + candidate_padding`` at either
position set; pairs of two fully fixed tets are skipped (plan K4). Each sample's pairs are sorted by
triangle and grouped by target tet into one contact per (sample, target tet), identity
``sample * tet_count + target``, with its frozen triangle list; slots follow the sample order, so
neither the slots nor the lists depend on atomic order. The grid width is the largest triangle box
extent plus the growth, recomputed on the device at each refresh. The candidate count is read once per
refresh and frozen with the set for the trials of that iterate.

Response. ``tet_signed_distance`` over the frozen triangles gives the nearest distance d_min = |x - c|
and the sign s from the generalized winding number of the whole target tet (plan K9 (c)). The contact
distance is the soft minimum over the frozen triangles (PRD decision 4 as revised on 2026-11-26, plan
K16-K19):

    D = d_min - tau(d_min) kappa log sum_t exp(-(d_t - d_min) / kappa),   d = s D,

over the triangles with d_t - d_min < ``DISTANCE_WINDOW`` kappa (kappa = ``DISTANCE_SMOOTHING``), at most
``DISTANCE_TERMS`` of them (the nearest, then the smallest by (d_t, triangle); a larger window is truncated
and counted), summed in triangle order. tau is the quintic smootherstep of d_min / (``DISTANCE_TAPER`` kappa), 1 beyond
it, so D -> d_min as d_min -> 0 and s D stays C2 where s flips. Exact ties are not merged: 0 <= d_min - D
<= kappa log m for m terms. With one term D = d_min and the response is the nearest-triangle response bit
for bit; so it is at d_min = 0. The soft minimum removes the gradient jump of the nearest-triangle
distance on the medial axis of a concave crease, where Newton otherwise alternates between the two
triangles. g = d - eps enters the C-IE penalty with no tangential term (PRD decision 2). The Jacobian is
J = s sum_t c_t J_t, c_t = tau p_t + [t nearest] (1 - tau - tau' kappa L), p the softmax weights, L the
logarithm; columns of one particle are merged, so a contact acts on the sample's particles (three, or one
for a vertex sample) and at most ``TARGET_VERTICES`` target particles (``SUPPORT_WIDTH`` 30 components; a
loaded contact with more fails the evaluation as CONTACT_OVERFLOW). The tangent (PRD decision 5) is the
non-negative Gauss-Newton term w phi'' J J^T (factor 0) plus, outside the target (s > 0), the positive
semidefinite curvature of the soft minimum, (tau load / kappa) Cov_p(J_t) (plan K17): exact with factors
1 and 2 for m <= 3, its two largest directions for m > 3 (a lost direction is counted); each d_t's own
Hessian is dropped. Every frozen contact writes one record of an own ``_ContactPool`` (``max_support``
and ``force_terms`` 30), reduced in identity order. Positions are anchor-relative (the sample triangle's
first vertex or the sample particle): step-start offset plus exact step increment.

Flags (any one fails the evaluation as ``NONFINITE``): 1 a nonfinite position or response, 3 a
coordinate beyond 2^29 grid cells, 4 an internal query mismatch. No contact configuration of a finite
state within that range sets a flag: a sample deep inside another tet keeps its winding-number sign
and is pushed out while its candidates last, a sample without candidates carries no force, and a
contact whose frozen triangles all have an exactly zero normal is inert.

Support limit. ``TARGET_VERTICES`` is a full ring of ``DISTANCE_TERMS`` triangles around one vertex, so a loaded contact
near a target boundary vertex with more than ``TARGET_VERTICES - 1`` triangles fails as CONTACT_OVERFLOW;
construction lists such vertices (``dense_vertices``, warned by the solver). A boundary triangle narrower than about
2 sqrt(2 (thickness + normal_smoothing) ``DISTANCE_WINDOW`` kappa) (a short edge, or a vertex that close to its
opposite edge; loads reach d = thickness + normal_smoothing) lets one window span two vertex rings and overflow the
same way; such triangles are not listed.

Diagnostics (P9e PR3b, plan K3). Each evaluation writes a summary [frozen candidates, loaded contacts,
compressive load [N], largest envelope intrusion ``thickness - d`` [m] over the contacts (d the signed
soft-minimum distance), samples inside other tets]: the loads are summed in candidate-identity order and the
intrusion is an atomic maximum, so neither depends on slot order; a failed evaluation leaves it at zero. The
last value is counted at publication only (``count_inside``): every sample against every other tet by the
winding number of its whole boundary, including samples without candidates.
"""

import json
from functools import cache
from typing import Any

import numpy as np
import warp as wp

from .cloth_contact_point_cloud import _bucket, _cell
from .contact_pipeline import _copy_pool_triplets, _reserve_pool_triplets
from .contact_pool import _ContactPool, _ContactRows, _pool_types
from .segment_graph import _SegmentGraphCache
from .tet_contact_geometry import (
    DIRECTION_WEIGHT,
    P1Q3,
    REGION_DEGENERATE,
    REGION_FACE,
    SIGN_WINDING_NUMBER,
    STATUS_NO_CANDIDATE,
    STATUS_VALID,
    Surface,
    TetIntersectionError,
    anchor_relative,
    device_surface,
    feature_normal,
    find_initial_intersections,
    sample_position,
    tables_from_model,
    tet_pair_response,
    tet_signed_distance,
    triangle_closest_point,
    winding_number,
)

# No adjoints: tet contact is not differentiated, and the response kernel's adjoint would double the module.
wp.set_module_options({"enable_backward": False})

#: Fraction alpha of each boundary triangle's rest area carried by its corners' vertex samples.
VERTEX_FRACTION = 1.0 / 7.0
#: (sample, triangle) pair slots per candidate (sample, target tet) slot.
TRIANGLES_PER_CANDIDATE = 16
#: Smoothing length kappa [m] of the soft-minimum distance (plan K16).
DISTANCE_SMOOTHING = 1.0e-6
#: Triangles with d_t - d_min < DISTANCE_WINDOW kappa enter the soft minimum (plan K18).
DISTANCE_WINDOW = 40.0
#: At most this many triangles (a vertex's full ring) enter: the nearest, then the others by (d_t, triangle) (K18).
DISTANCE_TERMS = 6
#: The soft-minimum offset tapers to zero over 0 <= d_min <= DISTANCE_TAPER kappa (continuity where s flips). Inside
#: the band the nearest triangle's own gradient keeps the weight 1 - tau - tau' kappa L, so its jump on a concave crease
#: returns at that fraction, while D'' = -tau'' kappa L (growing as 1 / band^2) can make the normal energy non-convex
#: for deep samples with near-tied triangles. 30 kappa balances the two (P9e PR3s): |tau' kappa L| <= 0.11, the normal
#: curvature w k (D'^2 + g D'') about -4.6 w k at eps = 500 kappa for six tied triangles (L constant); 100 kappa
#: stopped E2's pole vertex samples at d_min 55-73 um, 10 kappa stopped E2 steps 554-557.
DISTANCE_TAPER = 30.0
#: Distinct target vertices of one contact: a full ring of ``DISTANCE_TERMS`` triangles (plan K20).
TARGET_VERTICES = 7
#: Support components of one contact: a triangle sample's three vertices and the target vertices (plan K20); a
#: vertex sample uses at most 3 (1 + ``TARGET_VERTICES``) of them.
SUPPORT_WIDTH = 3 * (3 + TARGET_VERTICES)
#: A curvature direction beyond the two kept ones is counted as dropped when its eigenvalues exceed this fraction of
#: the covariance trace (and the trace exceeds 1e-12); a reporting threshold only, the numerics do not depend on it.
CURVATURE_DROP_FRACTION = 1.0e-6
_ALLOWED = {
    "normal_stiffness",
    "thickness",
    "candidate_capacity",
    "support_capacity",
    "candidate_padding",
    "normal_smoothing",
}
_FLAG_NONFINITE = 1
_FLAG_COORDINATE = 3
_FLAG_QUERY = 4
# Window statistics (cumulative over evaluations, loaded contacts): largest window size, truncated windows, windows
# whose curvature lost a direction, contacts beyond the support width.
_STAT_TERMS = 0
_STAT_TRUNCATED = 1
_STAT_CURVATURE_DROPPED = 2
_STAT_SUPPORT = 3
# Fixed-size local storage of the soft-minimum window.
_TERMS = wp.constant(DISTANCE_TERMS)
_TARGETS = wp.constant(TARGET_VERTICES)
_term_ids = wp.types.vector(length=DISTANCE_TERMS, dtype=int)
_target_ids = wp.types.vector(length=TARGET_VERTICES, dtype=int)
_terms32 = wp.types.vector(length=DISTANCE_TERMS, dtype=wp.float32)
_terms64 = wp.types.vector(length=DISTANCE_TERMS, dtype=wp.float64)
_vectors32 = wp.types.matrix(shape=(DISTANCE_TERMS, 3), dtype=wp.float32)
_vectors64 = wp.types.matrix(shape=(DISTANCE_TERMS, 3), dtype=wp.float64)
_square32 = wp.types.matrix(shape=(DISTANCE_TERMS, DISTANCE_TERMS), dtype=wp.float32)
_square64 = wp.types.matrix(shape=(DISTANCE_TERMS, DISTANCE_TERMS), dtype=wp.float64)


@wp.func
def _terms(x: wp.float32):
    return _terms32()


@wp.func
def _terms(x: wp.float64):
    return _terms64()


@wp.func
def _vectors(x: wp.float32):
    return _vectors32()


@wp.func
def _vectors(x: wp.float64):
    return _vectors64()


@wp.func
def _square(x: wp.float32):
    return _square32()


@wp.func
def _square(x: wp.float64):
    return _square64()


@cache
def _table_type(dtype):
    vector = wp.vec3d if dtype == wp.float64 else wp.vec3

    @wp.struct
    class Tables:
        # Triangle t: tet, and the weight of each of its three P1Q3 samples (sample 3 t + q).
        triangle_tet: wp.array[int]
        triangle_weight: wp.array[dtype]
        # Surface vertex v: particle, tet and the weight of its sample (sample 3 T + v).
        vertex_particle: wp.array[int]
        vertex_tet: wp.array[int]
        vertex_weight: wp.array[dtype]
        # P1Q3 barycentrics of quadrature point q, in native precision.
        bary: wp.array[vector]
        # 1 when every particle of tet k is fixed.
        tet_fixed: wp.array[int]

    return Tables


@wp.func
def _sample_tet(tables: Any, triangles: wp.array[wp.vec3i], s: int):
    count = 3 * triangles.shape[0]
    if s < count:
        return tables.triangle_tet[s // 3]
    return tables.vertex_tet[s - count]


@wp.func
def _position(x: wp.array[Any], start: wp.array[Any], from_start: bool, particle: int):
    return wp.where(from_start, start[particle], x[particle])


@wp.func
def _sample_point(
    tables: Any, triangles: wp.array[wp.vec3i], x: wp.array[Any], start: wp.array[Any], from_start: bool, s: int
):
    """Absolute sample position (anchor form x0 + b1 (x1 - x0) + b2 (x2 - x0) for a triangle sample)."""
    count = 3 * triangles.shape[0]
    if s < count:
        tri = triangles[s // 3]
        beta = tables.bary[s % 3]
        a = _position(x, start, from_start, tri[0])
        b = _position(x, start, from_start, tri[1])
        c = _position(x, start, from_start, tri[2])
        return a + beta[1] * (b - a) + beta[2] * (c - a)
    return _position(x, start, from_start, tables.vertex_particle[s - count])


@wp.func
def _centroid(triangles: wp.array[wp.vec3i], x: wp.array[Any], start: wp.array[Any], from_start: bool, t: int):
    tri = triangles[t]
    third = type(x[0][0])(1.0) / type(x[0][0])(3.0)
    a = _position(x, start, from_start, tri[0])
    b = _position(x, start, from_start, tri[1])
    c = _position(x, start, from_start, tri[2])
    return (a + b + c) * third


@wp.func
def _near(
    triangles: wp.array[wp.vec3i],
    x: wp.array[Any],
    start: wp.array[Any],
    from_start: bool,
    t: int,
    p: Any,
    growth: Any,
):
    """p lies in the box of triangle t (current or step-start positions) grown by ``growth`` on every side."""
    tri = triangles[t]
    a = _position(x, start, from_start, tri[0])
    b = _position(x, start, from_start, tri[1])
    c = _position(x, start, from_start, tri[2])
    inside = True
    for axis in range(3):
        lo = wp.min(wp.min(a[axis], b[axis]), c[axis]) - growth
        hi = wp.max(wp.max(a[axis], b[axis]), c[axis]) + growth
        if p[axis] < lo or p[axis] > hi:
            inside = False
    return inside


@wp.func
def _allowed(tables: Any, source: int, t: int):
    target = tables.triangle_tet[t]
    if target == source:
        return False
    return not (tables.tet_fixed[source] != 0 and tables.tet_fixed[target] != 0)


@wp.kernel
def _extent(triangles: wp.array[wp.vec3i], x: wp.array[Any], extent: wp.array[Any]):
    tri = triangles[wp.tid()]
    a, b, c = x[tri[0]], x[tri[1]], x[tri[2]]
    if wp.isfinite(a) and wp.isfinite(b) and wp.isfinite(c):
        size = type(extent[0])(0.0)
        for axis in range(3):
            size = wp.max(size, wp.max(wp.max(a[axis], b[axis]), c[axis]) - wp.min(wp.min(a[axis], b[axis]), c[axis]))
        wp.atomic_max(extent, 0, size)


@wp.kernel
def _finish_width(extent: wp.array[Any], growth: Any, width: wp.array[Any]):
    # Every triangle whose grown box holds a sample has its centroid within one cell of the sample.
    width[0] = extent[0] + growth


@wp.kernel
def _check_coordinates(particles: wp.array[int], x: wp.array[Any], width: wp.array[Any], flags: wp.array[int]):
    point = x[particles[wp.tid()]]
    w = width[0]
    for axis in range(3):
        if not wp.isfinite(point[axis]):
            wp.atomic_max(flags, 0, _FLAG_NONFINITE)
        elif wp.abs(point[axis] / w) >= type(w)(536870912.0):
            wp.atomic_max(flags, 0, _FLAG_COORDINATE)


@wp.kernel
def _build_grid(
    triangles: wp.array[wp.vec3i],
    x: wp.array[Any],
    width: wp.array[Any],
    grid: int,
    heads: wp.array2d[int],
    links: wp.array2d[int],
    flags: wp.array[int],
):
    if flags[0] != 0:
        return
    t = wp.tid()
    bucket = _bucket(_cell(_centroid(triangles, x, x, False, t), width[0]), heads.shape[1] - 1)
    links[grid, t] = wp.atomic_exch(heads, grid, bucket, t)


@wp.func
def _visit_count(
    tables: Any,
    triangles: wp.array[wp.vec3i],
    x: wp.array[Any],
    start: wp.array[Any],
    heads: wp.array2d[int],
    links: wp.array2d[int],
    width: Any,
    growth: Any,
    s: int,
    pairs: wp.array[int],
    base: int,
    limit: int,
):
    """Enumerate the sample's candidate triangles once each: the current grid emits pairs near at the current
    positions, the step-start grid those near only at the step-start positions. With ``base >= 0`` the triangles
    are written to ``pairs[base:]`` (at most ``limit``). Returns the count."""
    source = _sample_tet(tables, triangles, s)
    current_point = _sample_point(tables, triangles, x, start, False, s)
    found = int(0)
    for grid in range(2):
        from_start = grid == 1
        point = _sample_point(tables, triangles, x, start, from_start, s)
        cell = _cell(point, width)
        # One dynamic loop over the 27 neighbour cells, as in the cable query.
        for neighbor_index in range(27):
            neighbor = cell + wp.vec3i(neighbor_index // 9 - 1, (neighbor_index // 3) % 3 - 1, neighbor_index % 3 - 1)
            t = heads[grid, _bucket(neighbor, heads.shape[1] - 1)] + 0
            while t >= 0:
                if _cell(_centroid(triangles, x, start, from_start, t), width) == neighbor:
                    if _allowed(tables, source, t):
                        now = _near(triangles, x, start, False, t, current_point, growth)
                        take = now
                        if from_start:
                            take = False
                            if not now:
                                take = _near(triangles, x, start, True, t, point, growth)
                        if take:
                            if base >= 0:
                                if found < limit:
                                    pairs[base + found] = t
                            found += 1
                t = links[grid, t] + 0
    return found


@wp.kernel
def _count_pairs(
    tables: Any,
    triangles: wp.array[wp.vec3i],
    x: wp.array[Any],
    start: wp.array[Any],
    heads: wp.array2d[int],
    links: wp.array2d[int],
    width: wp.array[Any],
    growth: Any,
    pairs: wp.array[int],
    counts: wp.array[int],
    flags: wp.array[int],
):
    s = wp.tid()
    if s == 0:
        counts[0] = 0
    counts[s + 1] = 0
    if flags[0] != 0:
        return
    counts[s + 1] = _visit_count(tables, triangles, x, start, heads, links, width[0], growth, s, pairs, -1, 0)


@wp.kernel
def _fill_pairs(
    tables: Any,
    triangles: wp.array[wp.vec3i],
    x: wp.array[Any],
    start: wp.array[Any],
    heads: wp.array2d[int],
    links: wp.array2d[int],
    width: wp.array[Any],
    growth: Any,
    offsets: wp.array[int],
    pairs: wp.array[int],
    groups: wp.array[int],
    flags: wp.array[int],
):
    s = wp.tid()
    if s == 0:
        groups[0] = 0
    groups[s + 1] = 0
    if flags[0] != 0:
        return
    begin, end = offsets[s], offsets[s + 1]
    if end > pairs.shape[0]:
        # Pair overflow: this sample's contacts are dropped and reported by the query total.
        return
    n = _visit_count(tables, triangles, x, start, heads, links, width[0], growth, s, pairs, begin, end - begin)
    if n != end - begin:
        wp.atomic_max(flags, 0, _FLAG_QUERY)
        return
    # Sort by triangle: the list no longer depends on the grid's atomic order, and a tet's triangles (contiguous
    # indices) form one run.
    for i in range(begin + 1, end):
        key = pairs[i] + 0
        j = i - 1
        while j >= begin and pairs[j] > key:
            pairs[j + 1] = pairs[j]
            j -= 1
        pairs[j + 1] = key
    distinct = int(0)
    previous = int(-1)
    for i in range(begin, end):
        target = tables.triangle_tet[pairs[i]]
        if target != previous:
            distinct += 1
            previous = target
    groups[s + 1] = distinct


@wp.kernel
def _emit_contacts(
    tables: Any,
    offsets: wp.array[int],
    groups: wp.array[int],
    pairs: wp.array[int],
    contacts: wp.array[wp.vec4i],
    flags: wp.array[int],
):
    s = wp.tid()
    if flags[0] != 0:
        return
    begin, end = offsets[s], offsets[s + 1]
    if end > pairs.shape[0]:
        return
    slot = groups[s] + 0
    first = begin + 0
    for i in range(begin + 1, end + 1):
        boundary = True
        if i < end:
            boundary = tables.triangle_tet[pairs[i]] != tables.triangle_tet[pairs[i - 1]]
        if boundary:
            if slot < contacts.shape[0]:
                contacts[slot] = wp.vec4i(s, tables.triangle_tet[pairs[first]], first, i)
            slot += 1
            first = i


@wp.kernel
def _finish_query(
    offsets: wp.array[int],
    groups: wp.array[int],
    pair_capacity: int,
    capacity: int,
    count: wp.array[int],
    overflow: wp.array[int],
    excess: wp.array[int],
):
    samples = offsets.shape[0] - 1
    pairs_total = wp.int64(offsets[samples])
    contacts_total = wp.int64(groups[samples])
    count[0] = int(wp.min(contacts_total, wp.int64(capacity)))
    # Contacts beyond the slots, then pairs beyond the pair buffer (samples whose pairs overflow emit no contact, so
    # the first is a lower bound when the second is not zero).
    slots = wp.max(contacts_total - wp.int64(capacity), wp.int64(0))
    pairs = wp.max(pairs_total - wp.int64(pair_capacity), wp.int64(0))
    excess[0] = int(wp.min(slots, wp.int64(2147483647)))
    excess[1] = int(wp.min(pairs, wp.int64(2147483647)))
    overflow[0] = int(wp.min(slots + pairs, wp.int64(2147483647)))


@wp.func
def _offset_size(start: wp.array[Any], steps: wp.array[Any], particle: int, anchor: int):
    return wp.length(start[particle] - start[anchor]) + wp.length(steps[particle] - steps[anchor])


@wp.func
def _write_vertex(
    candidates: Any,
    i: int,
    slot: int,
    support: int,
    particle: int,
    row: int,
    factor: Any,
    n: Any,
    load: Any,
):
    """Write vertex ``slot`` of contact i: force load * factor * n on ``particle``; residual (the energy gradient)
    -load * factor * n, Gauss-Newton factor factor * n on its row when the particle is dynamic."""
    for axis in range(3):
        j = factor * n[axis]
        candidates.force_rows[i, 3 * slot + axis] = 3 * particle + axis
        candidates.forces[i, 3 * slot + axis] = load * j
    if row < 0:
        return support
    zero = type(load)(0.0)
    for axis in range(3):
        j = factor * n[axis]
        candidates.columns[i, support + axis] = row + axis
        candidates.residual[i, support + axis] = -load * j
        candidates.magnitude[i, support + axis] = wp.abs(load * j)
        candidates.factors[i, 0, support + axis] = j
        candidates.factors[i, 1, support + axis] = zero
        candidates.factors[i, 2, support + axis] = zero
    return support + 3


@wp.func
def _write_column(
    candidates: Any,
    i: int,
    slot: int,
    support: int,
    particle: int,
    row: int,
    j: Any,
    first: Any,
    second: Any,
    load: Any,
):
    """Write particle ``slot`` of contact i from its Jacobian column j: force load j on ``particle``; residual
    -load j, Gauss-Newton factor j and the curvature factors ``first`` and ``second`` on its row when the particle
    is dynamic."""
    for axis in range(3):
        candidates.force_rows[i, 3 * slot + axis] = 3 * particle + axis
        candidates.forces[i, 3 * slot + axis] = load * j[axis]
    if row < 0:
        return support
    for axis in range(3):
        candidates.columns[i, support + axis] = row + axis
        candidates.residual[i, support + axis] = -load * j[axis]
        candidates.magnitude[i, support + axis] = wp.abs(load * j[axis])
        candidates.factors[i, 0, support + axis] = j[axis]
        candidates.factors[i, 1, support + axis] = first[axis]
        candidates.factors[i, 2, support + axis] = second[axis]
    return support + 3


@wp.func
def _term_point(p: Any, start: wp.array[Any], steps: wp.array[Any], anchor: int, surface: Any, t: int):
    tri = surface.triangles[t]
    a = anchor_relative(start, steps, tri[0], anchor)
    b = anchor_relative(start, steps, tri[1], anchor)
    c = anchor_relative(start, steps, tri[2], anchor)
    return triangle_closest_point(p, a, b, c)


@wp.func
def _window(
    p: Any,
    start: wp.array[Any],
    steps: wp.array[Any],
    anchor: int,
    surface: Any,
    pairs: wp.array[int],
    begin: int,
    end: int,
    nearest: int,
    distance: Any,
    reach: Any,
):
    """Frozen triangles with d_t - d_min < reach: their count and at most ``DISTANCE_TERMS`` of them, the nearest
    triangle (d_t = d_min) and the others smallest by (d_t, triangle), whatever the order of the list. The nearest is
    placed first, so it is kept even when the square root makes a triangle with a larger squared distance (and a
    smaller index) compare equal to it."""
    count = int(1)
    kept = int(1)
    ids = _term_ids()
    lengths = _terms(distance)
    ids[0] = nearest
    lengths[0] = distance
    for j in range(begin, end):
        t = pairs[j]
        if t != nearest:
            q, _bary, region = _term_point(p, start, steps, anchor, surface, t)
            if region != REGION_DEGENERATE:
                length = wp.length(p - q)
                if length - distance < reach:
                    count += 1
                    if kept < _TERMS:
                        ids[kept] = t
                        lengths[kept] = length
                        kept += 1
                    else:
                        worst = int(1)
                        for k in range(2, kept):
                            if lengths[k] > lengths[worst] or (lengths[k] == lengths[worst] and ids[k] > ids[worst]):
                                worst = k
                        if length < lengths[worst] or (length == lengths[worst] and t < ids[worst]):
                            ids[worst] = t
                            lengths[worst] = length
    # Canonical summation order: by triangle.
    for sweep in range(kept - 1):
        for k in range(kept - 1 - sweep):
            if ids[k] > ids[k + 1]:
                swap_id = ids[k]
                ids[k] = ids[k + 1]
                ids[k + 1] = swap_id
                swap_length = lengths[k]
                lengths[k] = lengths[k + 1]
                lengths[k + 1] = swap_length
    return count, kept, ids, lengths


@wp.func
def _jacobi(k: Any, m: int):
    """Eigenvalues (the diagonal of the result) and eigenvectors (columns of the second result) of the leading
    m x m block of the symmetric matrix k, by cyclic Jacobi rotations (2 m sweeps)."""
    zero = k[0, 0] * type(k[0, 0])(0.0)
    one = type(zero)(1.0)
    y = k * zero
    for a in range(_TERMS):
        y[a, a] = one
    for _sweep in range(2 * m):
        for p in range(m - 1):
            for q in range(p + 1, m):
                apq = k[p, q]
                if apq != zero:
                    theta = (k[q, q] - k[p, p]) / (type(zero)(2.0) * apq)
                    t = type(zero)(0.5) / theta
                    if wp.abs(theta) < type(zero)(1.0e8):
                        t = one / (wp.abs(theta) + wp.sqrt(theta * theta + one))
                        if theta < zero:
                            t = -t
                    c = one / wp.sqrt(t * t + one)
                    s = t * c
                    for r in range(m):
                        kp = k[r, p]
                        kq = k[r, q]
                        k[r, p] = c * kp - s * kq
                        k[r, q] = s * kp + c * kq
                    for r in range(m):
                        kp = k[p, r]
                        kq = k[q, r]
                        k[p, r] = c * kp - s * kq
                        k[q, r] = s * kp + c * kq
                    for r in range(m):
                        yp = y[r, p]
                        yq = y[r, q]
                        y[r, p] = c * yp - s * yq
                        y[r, q] = s * yp + c * yq
    return k, y


@wp.func
def _column_sum(weights: Any, directions: Any, m: int):
    """sum_t weights[t] directions[t] over the m window terms, in their (canonical) order."""
    total = type(directions[0])(directions[0, 0] * type(directions[0, 0])(0.0))
    for k in range(m):
        total += weights[k] * directions[k]
    return total


@wp.func
def _target_column(surface: Any, ids: Any, gammas: Any, weights: Any, directions: Any, m: int, particle: int):
    """-sum_t weights[t] gamma_t(particle) directions[t] over the window terms that contain ``particle``."""
    total = type(directions[0])(directions[0, 0] * type(directions[0, 0])(0.0))
    for k in range(m):
        tri = surface.triangles[ids[k]]
        for v in range(3):
            if tri[v] == particle:
                total -= (weights[k] * gammas[k, v]) * directions[k]
    return total


@wp.func
def _gamma_of(surface: Any, ids: Any, gammas: Any, k: int, particle: int):
    """Barycentric of ``particle`` in window term k's nearest point (0 when the triangle does not contain it)."""
    tri = surface.triangles[ids[k]]
    value = gammas[k, 0] * type(gammas[k, 0])(0.0)
    for v in range(3):
        if tri[v] == particle:
            value = gammas[k, v]
    return value


@wp.func
def _respond_softmin(
    tables: Any,
    surface: Any,
    start: wp.array[Any],
    steps: wp.array[Any],
    rows: wp.array[int],
    candidates: Any,
    i: int,
    triangle_sample: bool,
    beta: Any,
    vertices: wp.vec3i,
    anchor: int,
    weight: Any,
    p: Any,
    d: Any,
    nearest: int,
    count: int,
    m: int,
    ids: Any,
    lengths: Any,
    eps: Any,
    stiffness: Any,
    smoothing: Any,
    kappa: Any,
    taper: Any,
    flags: wp.array[int],
    stats: wp.array[int],
    dropped: wp.array[Any],
    excess: wp.array[int],
    loads: wp.array[Any],
    summary_counts: wp.array[int],
    intrusion: wp.array[Any],
):
    """Response of a contact whose window holds m >= 2 triangles and d_min > 0 (module docstring, Response)."""
    zero = eps * type(eps)(0.0)
    one = type(eps)(1.0)
    distance = wp.abs(d)
    sign = wp.where(d > zero, one, -one)
    # Softmax weights in canonical order; L = log sum_t exp(-(d_t - d_min) / kappa) in [0, log m].
    weights = _terms(eps)
    total = type(eps)(0.0)
    for k in range(m):
        weights[k] = wp.exp(-(lengths[k] - distance) / kappa)
        total += weights[k]
    logarithm = wp.log(total)
    for k in range(m):
        weights[k] = weights[k] / total
    # Taper tau(d_min): quintic smootherstep from 0 at d_min = 0 to 1 at d_min = taper (C2 at both ends).
    tau = one
    slope = type(eps)(0.0)
    r = distance / taper
    if r < one:
        tau = r * r * r * (type(eps)(10.0) - type(eps)(15.0) * r + type(eps)(6.0) * r * r)
        slope = type(eps)(30.0) * r * r * (one - r) * (one - r) / taper
    softmin = distance - tau * kappa * logarithm
    response, energy, load, coefficient = tet_pair_response(sign * softmin, weight, eps, stiffness, smoothing)
    if response != STATUS_VALID:
        wp.atomic_max(flags, 0, _FLAG_NONFINITE)
        return
    _summarize(loads, summary_counts, intrusion, i, load, eps - sign * softmin)
    if not (load > zero or coefficient > zero):
        # Outside the penalty band: an inert contact (no record).
        return
    wp.atomic_max(stats, _STAT_TERMS, count)
    if count > m:
        wp.atomic_add(stats, _STAT_TRUNCATED, 1)
    # Directions and nearest-point barycentrics of the window terms; J = s sum_t c_t J_t with
    # c_t = tau p_t + [t = nearest] (1 - tau - tau' kappa L).
    directions = _vectors(eps)
    gammas = _vectors(eps)
    c = _terms(eps)
    for k in range(m):
        t = ids[k]
        q, bary, region = _term_point(p, start, steps, anchor, surface, t)
        e = (p - q) / lengths[k]
        if region == REGION_FACE:
            # As tet_signed_distance: in the face region orient the face normal instead of normalizing.
            normal = feature_normal(t, REGION_FACE, start, steps, anchor, surface)
            e = wp.where(wp.dot(p - q, normal) >= zero, normal, -normal)
        directions[k] = e
        gammas[k] = bary
        c[k] = tau * weights[k]
        if t == nearest:
            c[k] = c[k] + (one - tau - slope * kappa * logarithm)
    if not (wp.isfinite(directions) and wp.isfinite(gammas) and wp.isfinite(c)):
        wp.atomic_max(flags, 0, _FLAG_NONFINITE)
        return
    # Distinct target particles, in order of first appearance.
    targets = _target_ids()
    target_count = int(0)
    over = bool(False)
    for k in range(m):
        tri = surface.triangles[ids[k]]
        for v in range(3):
            seen = bool(False)
            for z in range(target_count):
                if targets[z] == tri[v]:
                    seen = True
            if not seen:
                if target_count < _TARGETS:
                    targets[target_count] = tri[v]
                    target_count += 1
                else:
                    over = True
    if over:
        # Beyond the support width: no record; the evaluation reports CONTACT_OVERFLOW.
        wp.atomic_add(excess, 2, 1)
        wp.atomic_add(stats, _STAT_SUPPORT, 1)
        return
    # Curvature (plan K17), outside only: (tau load / kappa) Cov_p(J_t) = sum_k w_k f_k f_k^T with f_k = sum_t g_kt J_t.
    first = _terms(eps)
    second = _terms(eps)
    first_weight = type(eps)(0.0)
    second_weight = type(eps)(0.0)
    # Largest eigenvalue of the curvature directions not kept (m > 3).
    lost = type(eps)(0.0)
    scale = tau * load / kappa
    if sign > zero and scale > zero:
        if m == 2:
            first[0] = one
            first[1] = -one
            first_weight = scale * weights[0] * weights[1]
        else:
            # K_ab = sqrt(p_a p_b) w_a . w_b over the dynamic columns, w_t = J_t - Jbar formed column by column (not
            # as a centred Gram matrix, which cancels in FP32): sample columns beta_j (e_t - ebar), target columns
            # M(v) - gamma_t(v) e_t with M(v) = sum_t' p_t' gamma_t'(v) e_t'.
            own = type(eps)(0.0)
            if triangle_sample:
                for j in range(3):
                    if rows[vertices[j]] >= 0:
                        own += beta[j] * beta[j]
            elif rows[anchor] >= 0:
                own = one
            mean = _column_sum(weights, directions, m)
            roots = _terms(eps)
            for a in range(m):
                roots[a] = wp.sqrt(weights[a])
            covariance = _square(eps)
            for a in range(m):
                for b in range(a, m):
                    value = own * wp.dot(directions[a] - mean, directions[b] - mean)
                    for z in range(target_count):
                        particle = targets[z]
                        if rows[particle] >= 0:
                            shared = -_target_column(surface, ids, gammas, weights, directions, m, particle)
                            column_a = shared - _gamma_of(surface, ids, gammas, a, particle) * directions[a]
                            column_b = shared - _gamma_of(surface, ids, gammas, b, particle) * directions[b]
                            value += wp.dot(column_a, column_b)
                    covariance[a, b] = roots[a] * roots[b] * value
                    covariance[b, a] = covariance[a, b]
            values, vectors = _jacobi(covariance, m)
            best = int(0)
            for a in range(1, m):
                if values[a, a] > values[best, best]:
                    best = a
            runner = int(-1)
            for a in range(m):
                if a != best:
                    if runner < 0 or values[a, a] > values[runner, runner]:
                        runner = a
            trace = type(eps)(0.0)
            for a in range(m):
                trace += wp.max(values[a, a], zero)
            kept_trace = wp.max(values[best, best], zero) + wp.max(values[runner, runner], zero)
            for a in range(m):
                if a != best and a != runner:
                    lost = wp.max(lost, values[a, a])
            if m > 3 and trace > type(eps)(1.0e-12):
                fraction = (trace - kept_trace) / trace
                wp.atomic_max(dropped, 0, fraction)
                if fraction > type(eps)(CURVATURE_DROP_FRACTION):
                    wp.atomic_add(stats, _STAT_CURVATURE_DROPPED, 1)
            first_mean = type(eps)(0.0)
            second_mean = type(eps)(0.0)
            for a in range(m):
                first_mean += roots[a] * vectors[a, best]
                second_mean += roots[a] * vectors[a, runner]
            for a in range(m):
                first[a] = roots[a] * vectors[a, best] - first_mean * weights[a]
                second[a] = roots[a] * vectors[a, runner] - second_mean * weights[a]
            if values[best, best] > zero:
                first_weight = scale
            if values[runner, runner] > zero:
                second_weight = scale
    # Columns: the sample's vertices (beta_j s sum_t c_t e_t), then the target particles (-s sum_t c_t gamma_t e_t).
    direction = sign * _column_sum(c, directions, m)
    first_direction = _column_sum(first, directions, m)
    second_direction = _column_sum(second, directions, m)
    support = int(0)
    rounding = type(eps)(0.0)
    slot = int(0)
    # |J|^2 over the dynamic columns: the Gauss-Newton stiffness along J is coefficient |J|^2.
    norm = type(eps)(0.0)
    if triangle_sample:
        for j in range(3):
            column = beta[j] * direction
            support = _write_column(
                candidates,
                i,
                slot,
                support,
                vertices[j],
                rows[vertices[j]],
                column,
                beta[j] * first_direction,
                beta[j] * second_direction,
                load,
            )
            if rows[vertices[j]] >= 0:
                norm += wp.dot(column, column)
            rounding = wp.max(rounding, _offset_size(start, steps, vertices[j], anchor))
            slot += 1
    else:
        support = _write_column(
            candidates, i, slot, support, anchor, rows[anchor], direction, first_direction, second_direction, load
        )
        if rows[anchor] >= 0:
            norm += wp.dot(direction, direction)
        slot += 1
    for z in range(target_count):
        particle = targets[z]
        column = sign * _target_column(surface, ids, gammas, c, directions, m, particle)
        support = _write_column(
            candidates,
            i,
            slot,
            support,
            particle,
            rows[particle],
            column,
            _target_column(surface, ids, gammas, first, directions, m, particle),
            _target_column(surface, ids, gammas, second, directions, m, particle),
            load,
        )
        if rows[particle] >= 0:
            norm += wp.dot(column, column)
        rounding = wp.max(rounding, _offset_size(start, steps, particle, anchor))
        slot += 1
    if m > 3 and lost > zero and coefficient * norm > zero:
        # The largest curvature stiffness not kept, relative to the Gauss-Newton stiffness along J.
        wp.atomic_max(dropped, 1, scale * lost / (coefficient * norm))
    candidates.support_counts[i] = support
    candidates.force_counts[i] = 3 * slot
    candidates.energy[i, 0] = energy
    candidates.energy_magnitude[i, 0] = wp.abs(energy)
    candidates.weights[i, 0] = coefficient
    candidates.weights[i, 1] = first_weight
    candidates.weights[i, 2] = second_weight
    candidates.rounding[i] = rounding + eps


@wp.kernel
def _respond(
    tables: Any,
    surface: Any,
    start: wp.array[Any],
    steps: wp.array[Any],
    rows: wp.array[int],
    contacts: wp.array[wp.vec4i],
    pairs: wp.array[int],
    tet_count: int,
    eps: Any,
    stiffness: Any,
    smoothing: Any,
    kappa: Any,
    window: Any,
    taper: Any,
    candidates: Any,
    flags: wp.array[int],
    terms: wp.array[int],
    stats: wp.array[int],
    dropped: wp.array[Any],
    excess: wp.array[int],
    loads: wp.array[Any],
    summary_counts: wp.array[int],
    intrusion: wp.array[Any],
):
    i = wp.tid()
    if i >= candidates.count[0] or flags[0] != 0:
        return
    contact = contacts[i]
    s, target, begin, end = contact[0], contact[1], contact[2], contact[3]
    zero = eps * type(eps)(0.0)
    triangle_samples = 3 * surface.triangles.shape[0]
    candidates.identities[i] = wp.uint64(s) * wp.uint64(tet_count) + wp.uint64(target)
    candidates.support_counts[i] = 0
    candidates.force_counts[i] = 0
    candidates.energy[i, 0] = zero
    candidates.energy[i, 1] = zero
    candidates.energy_magnitude[i, 0] = zero
    candidates.energy_magnitude[i, 1] = zero
    candidates.weights[i, 0] = zero
    candidates.weights[i, 1] = zero
    candidates.weights[i, 2] = zero
    candidates.rounding[i] = zero
    terms[i] = 0
    loads[i] = zero
    vertices = wp.vec3i(0, 0, 0)
    anchor = int(0)
    weight = type(eps)(0.0)
    p = type(start[0])(type(eps)(0.0))
    if s < triangle_samples:
        vertices = surface.triangles[s // 3]
        anchor = vertices[0]
        weight = tables.triangle_weight[s // 3]
        p = sample_position(start, steps, vertices, tables.bary[s % 3])
    else:
        anchor = tables.vertex_particle[s - triangle_samples]
        weight = tables.vertex_weight[s - triangle_samples]
    status, d, triangle, gamma, _region, n, _decided = tet_signed_distance(
        SIGN_WINDING_NUMBER, zero, p, start, steps, anchor, surface, target, pairs, begin, end
    )
    if status == STATUS_NO_CANDIDATE:
        # Every frozen triangle has an exactly zero normal: no contact (their edges belong to other triangles).
        return
    if status != STATUS_VALID:
        wp.atomic_max(flags, 0, _FLAG_NONFINITE)
        return
    distance = wp.abs(d)
    count, kept, ids, lengths = _window(
        p, start, steps, anchor, surface, pairs, begin, end, triangle, distance, window * kappa
    )
    terms[i] = count
    if kept > 1 and distance > zero:
        _respond_softmin(
            tables,
            surface,
            start,
            steps,
            rows,
            candidates,
            i,
            s < triangle_samples,
            tables.bary[s % 3],
            vertices,
            anchor,
            weight,
            p,
            d,
            triangle,
            count,
            kept,
            ids,
            lengths,
            eps,
            stiffness,
            smoothing,
            kappa,
            taper,
            flags,
            stats,
            dropped,
            excess,
            loads,
            summary_counts,
            intrusion,
        )
        return
    # One window term (or d_min = 0, where the taper gives D = d_min and J = J_min): the nearest-triangle response.
    response, energy, load, coefficient = tet_pair_response(d, weight, eps, stiffness, smoothing)
    if response != STATUS_VALID:
        wp.atomic_max(flags, 0, _FLAG_NONFINITE)
        return
    _summarize(loads, summary_counts, intrusion, i, load, eps - d)
    nearest = surface.triangles[triangle]
    support = int(0)
    rounding = type(eps)(0.0)
    slot = int(0)
    if s < triangle_samples:
        beta = tables.bary[s % 3]
        for j in range(3):
            support = _write_vertex(candidates, i, slot, support, vertices[j], rows[vertices[j]], beta[j], n, load)
            rounding = wp.max(rounding, _offset_size(start, steps, vertices[j], anchor))
            slot += 1
    else:
        one = type(eps)(1.0)
        support = _write_vertex(candidates, i, slot, support, anchor, rows[anchor], one, n, load)
        slot += 1
    for j in range(3):
        support = _write_vertex(candidates, i, slot, support, nearest[j], rows[nearest[j]], -gamma[j], n, load)
        rounding = wp.max(rounding, _offset_size(start, steps, nearest[j], anchor))
        slot += 1
    candidates.support_counts[i] = support
    candidates.force_counts[i] = 3 * slot
    candidates.energy[i, 0] = energy
    candidates.energy_magnitude[i, 0] = wp.abs(energy)
    candidates.weights[i, 0] = coefficient
    # The gap reads anchor-relative offsets of at most this size, and the thickness.
    candidates.rounding[i] = rounding + eps
    if load > zero or coefficient > zero:
        wp.atomic_max(stats, _STAT_TERMS, count)


@wp.func
def _summarize(
    loads: wp.array[Any], summary_counts: wp.array[int], intrusion: wp.array[Any], i: int, load: Any, overlap: Any
):
    """Diagnostics of one evaluated contact: its normal load [N] by slot (summed later in identity order), the
    loaded count, and the largest envelope intrusion eps - d [m] (atomic max, independent of slot order)."""
    zero = load * type(load)(0.0)
    loads[i] = load
    if load > zero:
        wp.atomic_add(summary_counts, 0, 1)
    wp.atomic_max(intrusion, 0, wp.max(overlap, zero))


@wp.kernel
def _summary_count(flags: wp.array[int], count: wp.array[int], load_count: wp.array[int]):
    # A failed evaluation leaves stale slots; reduce none of them.
    load_count[0] = wp.where(flags[0] == 0, count[0], 0)


@wp.kernel
def _finish_summary(
    flags: wp.array[int],
    count: wp.array[int],
    summary_counts: wp.array[int],
    loads: wp.array[Any],
    intrusion: wp.array[Any],
    summary: wp.array[Any],
):
    # [frozen candidates, loaded contacts, compressive load [N], largest envelope intrusion [m], samples inside
    # other tets]; the last is written at publication. A failed evaluation is never published: all zero.
    valid = flags[0] == 0
    zero = summary.dtype(0.0)
    summary[0] = wp.where(valid, summary.dtype(count[0]), zero)
    summary[1] = wp.where(valid, summary.dtype(summary_counts[0]), zero)
    summary[2] = wp.where(valid, loads[0], zero)
    summary[3] = wp.where(valid, intrusion[0], zero)
    summary[4] = zero


@wp.kernel
def _count_inside(
    tables: Any,
    surface: Surface,
    x: wp.array[Any],
    zero_steps: wp.array[Any],
    tet_count: int,
    inside: wp.array[int],
):
    """Count the samples (P1Q3 points and boundary vertices) inside any other tet by the winding number of its
    whole boundary (P9e PR2 decision: all samples, not only those with candidates)."""
    s = wp.tid()
    triangle_samples = 3 * surface.triangles.shape[0]
    own = int(0)
    anchor = int(0)
    p = type(x[0])(type(x[0][0])(0.0))
    if s < triangle_samples:
        vertices = surface.triangles[s // 3]
        own = tables.triangle_tet[s // 3]
        anchor = vertices[0]
        p = sample_position(x, zero_steps, vertices, tables.bary[s % 3])
    else:
        own = tables.vertex_tet[s - triangle_samples]
        anchor = tables.vertex_particle[s - triangle_samples]
    for k in range(tet_count):
        if k != own:
            w = winding_number(p, x, zero_steps, anchor, surface, k)
            if w > type(w)(0.5):
                wp.atomic_add(inside, 0, 1)
                return


@wp.kernel
def _finish_inside(inside: wp.array[int], summary: wp.array[Any]):
    summary[4] = summary.dtype(inside[0])


@wp.kernel
def _begin_response(excess: wp.array[int]):
    excess[2] = 0


@wp.kernel
def _finish_response(excess: wp.array[int], overflow: wp.array[int]):
    # Contacts beyond the slots, pairs beyond the pair buffer (both from the refresh) and contacts beyond the
    # support width (this evaluation).
    total = wp.int64(excess[0]) + wp.int64(excess[1]) + wp.int64(excess[2])
    overflow[0] = int(wp.min(total, wp.int64(2147483647)))


def _declare_overloads():
    """Instantiate every generic kernel of this module for FP32 and FP64 at import. A kernel overload first created
    at launch changes the module and rebuilds it with all earlier overloads, so a cold cache would otherwise build
    the module once per new overload; declared up front, one build covers both precisions."""
    for dtype, vector in ((wp.float32, wp.vec3), (wp.float64, wp.vec3d)):
        tables = _table_type(dtype)
        candidates = _pool_types(dtype)[0]
        positions = wp.array[vector]
        scalars = wp.array[dtype]
        wp.overload(_extent, {"x": positions, "extent": scalars})
        wp.overload(_finish_width, {"extent": scalars, "growth": dtype, "width": scalars})
        wp.overload(_check_coordinates, {"x": positions, "width": scalars})
        wp.overload(_build_grid, {"x": positions, "width": scalars})
        common = {"tables": tables, "x": positions, "start": positions, "width": scalars, "growth": dtype}
        wp.overload(_count_pairs, common)
        wp.overload(_fill_pairs, common)
        wp.overload(_emit_contacts, {"tables": tables})
        wp.overload(
            _respond,
            {
                "tables": tables,
                "surface": Surface,
                "start": positions,
                "steps": positions,
                "eps": dtype,
                "stiffness": dtype,
                "smoothing": dtype,
                "kappa": dtype,
                "window": dtype,
                "taper": dtype,
                "candidates": candidates,
                "dropped": scalars,
                "loads": scalars,
                "intrusion": scalars,
            },
        )
        wp.overload(_finish_summary, {"loads": scalars, "intrusion": scalars, "summary": scalars})
        wp.overload(_count_inside, {"tables": tables, "x": positions, "zero_steps": positions})
        wp.overload(_finish_inside, {"summary": scalars})


_declare_overloads()


def _number(value, name, numpy_dtype, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"Tet contact {name} must be a number, got {value!r}")
    native = numpy_dtype(value)
    if not np.isfinite(native) or native < 0 or (native == 0 and not allow_zero):
        bound = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"Tet contact {name} must be finite and {bound} in native precision, got {value!r}")
    return float(value)


def _integer(value, name, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"Tet contact {name} must be an integer in [0, {maximum}], got {value!r}")
    return value


def sample_weights(tables, fraction=VERTEX_FRACTION):
    """Host weights (triangle sample weight per triangle, vertex sample weight per surface vertex) of the rule in
    the module docstring, FP64: ``0.5 (1 - fraction) A_t / 3`` and ``0.5 fraction sum_{t at v} A_t / 3``."""
    area = np.asarray(tables.rest_area, dtype=np.float64)
    triangle = DIRECTION_WEIGHT * (1.0 - fraction) * area / 3.0
    lumped = np.zeros(len(tables.vertex_particle))
    np.add.at(lumped, tables.corner_vertex.ravel(), np.repeat(area / 3.0, 3))
    return triangle, DIRECTION_WEIGHT * fraction * lumped


class _TetContact:
    """Bounded sample-triangle contacts between different tet bodies, evaluated inside the monolithic transaction."""

    #: Frictionless (v1): the contact energy is a potential.
    mu = 0.0

    def __init__(self, solver, config, *, smoothing, use_cuda_graph):
        if not isinstance(config, dict):
            raise ValueError("Tet contact configuration must be a dict")
        unknown = sorted(set(config) - _ALLOWED)
        if unknown:
            raise ValueError(f"Unknown tet contact fields: {unknown}")
        self.model, self.dtype = solver._contact.model, solver._dtype
        self.device = self.model.device
        self.vector = wp.vec3d if self.dtype == wp.float64 else wp.vec3
        numpy_dtype = np.float64 if self.dtype == wp.float64 else np.float32
        actors = solver._actors
        self.tet_count = sum(actor.kind == "tet" for actor in actors.actors)
        if self.tet_count < 2:
            raise ValueError(f"Tet contact requires at least two tet bodies; the Model has {self.tet_count}")
        for name in ("normal_stiffness", "thickness"):
            if name not in config:
                raise ValueError(f"Tet contact requires {name}")
        self.stiffness = _number(config["normal_stiffness"], "normal_stiffness", numpy_dtype)
        self.thickness = _number(config["thickness"], "thickness", numpy_dtype)
        self.padding = _number(
            config.get("candidate_padding", self.thickness), "candidate_padding", numpy_dtype, allow_zero=True
        )
        self.smoothing = _number(
            config.get("normal_smoothing", float(smoothing)), "normal_smoothing", numpy_dtype, allow_zero=True
        )

        tables = tables_from_model(self.model, actors)
        if tables.tet_count != self.tet_count:
            raise ValueError(f"Tet contact tables found {tables.tet_count} tets for {self.tet_count} tet actors")
        self.host_tables = tables
        self.triangle_count = len(tables.triangles)
        self.vertex_count = len(tables.vertex_particle)
        self.sample_count = 3 * self.triangle_count + self.vertex_count
        capacity = _integer(
            config.get("candidate_capacity", min(1 << 20, max(64, 2 * self.sample_count))),
            "candidate_capacity",
            2**30 - 1,
        )
        support_capacity = _integer(
            config.get("support_capacity", SUPPORT_WIDTH * capacity), "support_capacity", 2**31 - 1
        )
        self.pair_capacity = TRIANGLES_PER_CANDIDATE * capacity
        if self.pair_capacity >= 2**31:
            raise ValueError("Tet contact candidate_capacity leaves the triangle pair buffer beyond int32")
        triangle_weight, vertex_weight = sample_weights(tables)
        rows = np.asarray(actors.maps["particle_to_global"], dtype=np.int64)
        fixed = np.array(
            [
                np.all(rows[tables.elements[tables.tet_element_start[k] : tables.tet_element_start[k + 1]].ravel()] < 0)
                for k in range(self.tet_count)
            ],
            dtype=np.int32,
        )
        vertex_tet = tables.triangle_tet[tables.ring_triangle[tables.ring_start[:-1]]]
        # Boundary vertices with more boundary triangles than a window holds: a loaded contact near one keeps
        # DISTANCE_TERMS of its triangles, which touch more than TARGET_VERTICES target particles (CONTACT_OVERFLOW).
        triangles_at = np.diff(tables.ring_start)
        self.dense_vertices = tuple(
            (int(vertex_tet[v]), int(tables.vertex_particle[v]), int(triangles_at[v]))
            for v in np.flatnonzero(triangles_at > TARGET_VERTICES - 1)
        )
        self.growth = self.thickness + self.smoothing + self.padding

        def array(data, dtype):
            return wp.array(np.asarray(data), dtype=dtype, device=self.device)

        device_tables = _table_type(self.dtype)()
        device_tables.triangle_tet = array(tables.triangle_tet, int)
        device_tables.triangle_weight = array(triangle_weight.astype(numpy_dtype), self.dtype)
        device_tables.vertex_particle = array(tables.vertex_particle, int)
        device_tables.vertex_tet = array(vertex_tet, int)
        device_tables.vertex_weight = array(vertex_weight.astype(numpy_dtype), self.dtype)
        device_tables.bary = array(P1Q3.astype(numpy_dtype), self.vector)
        device_tables.tet_fixed = array(fixed, int)
        self.tables = device_tables
        self.surface = device_surface(tables, self.device)
        self.weights = {"triangle": triangle_weight, "vertex": vertex_weight}
        self.tet_fixed = fixed.astype(bool)
        self.rows = array(rows.astype(np.int32), int)
        self.start = wp.zeros(self.model.particle_count, dtype=self.vector, device=self.device)
        buckets = 1 << max(1, (2 * self.triangle_count - 1).bit_length())
        self.heads = wp.zeros((2, buckets), dtype=int, device=self.device)
        self.links = wp.zeros((2, self.triangle_count), dtype=int, device=self.device)
        self.extent = wp.zeros(1, dtype=self.dtype, device=self.device)
        self.width = wp.zeros(1, dtype=self.dtype, device=self.device)
        self.pair_counts = wp.zeros(self.sample_count + 1, dtype=int, device=self.device)
        self.pair_offsets = wp.zeros(self.sample_count + 1, dtype=int, device=self.device)
        self.group_counts = wp.zeros(self.sample_count + 1, dtype=int, device=self.device)
        self.group_offsets = wp.zeros(self.sample_count + 1, dtype=int, device=self.device)
        self.pairs = wp.zeros(max(1, self.pair_capacity), dtype=int, device=self.device)
        self.contacts = wp.zeros(max(1, capacity), dtype=wp.vec4i, device=self.device)
        # Excess of the last refresh (contacts beyond the slots, pairs beyond the pair buffer) and of the last
        # evaluation (contacts beyond the support width); read on failure only.
        self.excess = wp.zeros(3, dtype=int, device=self.device)
        # Soft-minimum window size of each frozen contact at the last evaluation, and the cumulative window
        # statistics of loaded contacts (``window_statistics``); read on request only.
        self.window_terms = wp.zeros(max(1, capacity), dtype=int, device=self.device)
        self.window_stats = wp.zeros(4, dtype=int, device=self.device)
        self.window_dropped = wp.zeros(2, dtype=self.dtype, device=self.device)
        # Diagnostics summary (P9e PR3b, plan K3): per-slot normal loads summed in candidate-identity order, the
        # loaded count and the largest envelope intrusion of the last evaluation, and the samples inside other
        # tets (counted at publication only: the winding number of every sample against every other tet).
        self._summary_counts = wp.zeros(1, dtype=int, device=self.device)
        self._intrusion = wp.zeros(1, dtype=self.dtype, device=self.device)
        # Sized as the pool's candidate identities (zero for a zero capacity).
        self._loads = wp.zeros(capacity, dtype=self.dtype, device=self.device)
        self._load_rows = wp.zeros(capacity, dtype=int, device=self.device)
        self._load_locals = wp.zeros(capacity, dtype=int, device=self.device)
        self._load_count = wp.zeros(1, dtype=int, device=self.device)
        self._inside = wp.zeros(1, dtype=int, device=self.device)
        self._zero_steps = wp.zeros(self.model.particle_count, dtype=self.vector, device=self.device)
        self.summary = wp.zeros(5, dtype=self.dtype, device=self.device)
        self.pool = _ContactPool(
            solver._layout.scalar_dof_count,
            3 * self.model.particle_count,
            capacity,
            support_capacity,
            SUPPORT_WIDTH,
            max(1, self.sample_count * self.tet_count),
            self.dtype,
            self.device,
            use_cuda_graph=use_cuda_graph,
            force_terms=SUPPORT_WIDTH,
        )
        self._load_sums = _ContactRows(
            1, capacity, max(1, self.sample_count * self.tet_count), 1, self.dtype, self.device
        )
        self._load_sums._validate_inputs(
            self._load_rows, self.pool.candidates.identities, self._load_locals, self._loads, self._load_count
        )
        self.summary_flags = self._load_sums.flags
        self.flags = wp.zeros(1, dtype=int, device=self.device)
        self.query_flags = wp.zeros(1, dtype=int, device=self.device)
        self._append_base = wp.zeros(1, dtype=int, device=self.device)
        self.graphs = _SegmentGraphCache(self.device, enabled=use_cuda_graph and self.device.is_cuda)
        self.evaluation_generation = 0
        self.assembled_generation = -1
        self.candidate_generation = 0
        self._candidate_count = None
        self._last_assembly = None
        self.report = ()
        for rows_owner in (self.pool._identity, self.pool.energy, self.pool.residual, self.pool.force):
            for buffer in rows_owner.buffers():
                buffer.zero_()

        self.config = {
            "normal_stiffness": self.stiffness,
            "thickness": self.thickness,
            "candidate_padding": self.padding,
            "normal_smoothing": self.smoothing,
            "candidate_capacity": capacity,
            "support_capacity": support_capacity,
            "pair_capacity": self.pair_capacity,
            "samples": "P1Q3 triangle points and boundary vertices",
            "vertex_fraction": VERTEX_FRACTION,
            "direction_weight": DIRECTION_WEIGHT,
            "sign": "winding_number",
            "distance": "soft minimum over the frozen candidate triangles",
            "distance_smoothing": DISTANCE_SMOOTHING,
            "distance_window": DISTANCE_WINDOW,
            "distance_terms": DISTANCE_TERMS,
            "distance_taper": DISTANCE_TAPER,
            "curvature": "soft-minimum covariance outside the target, two largest directions",
            "support_width": SUPPORT_WIDTH,
            "query": "triangle box grown by thickness + normal_smoothing + candidate_padding",
            "pairs": "different tets; pairs of two fully fixed tets skipped",
            "coverage": "newton-frozen-start-and-current-DCD",
            "friction": "none",
            "initial_check": "zero tolerance",
        }
        self.identity = np.frombuffer(json.dumps(self.config, sort_keys=True).encode(), dtype=np.uint8)
        self.check(self.model.particle_q)

    # ---- initial intersections (PRD decision 3, plan K5) --------------------------------------------------------

    def check(self, positions):
        """Raise ``TetIntersectionError`` when different tets intersect at ``positions`` (host FP64, zero
        tolerance); otherwise record and return the pre-compressed samples (0 <= d < thickness)."""
        x = positions.numpy() if isinstance(positions, wp.array) else np.asarray(positions)
        intersections, pre = find_initial_intersections(
            np.asarray(x, dtype=np.float64), self.host_tables, self.thickness, vertex_samples=True
        )
        if intersections:
            raise TetIntersectionError(intersections)
        self.report = tuple({"source_tet": a, "sample": s, "target_tet": b, "distance_m": d} for a, s, b, d in pre)
        return self.report

    # ---- lifecycle ----------------------------------------------------------------------------------------------

    @property
    def energy(self):
        return self.pool.energy.result[:2]

    @property
    def absolute_energy(self):
        return self.pool.energy.result[2:]

    def _table_buffers(self):
        t, s = self.tables, self.surface
        return (
            t.triangle_tet,
            t.triangle_weight,
            t.vertex_particle,
            t.vertex_tet,
            t.vertex_weight,
            t.bary,
            t.tet_fixed,
            s.triangles,
            s.tet_triangle_start,
            s.triangle_edges,
            s.edge_triangles,
            s.corner_vertex,
            s.ring_start,
            s.ring_triangle,
            s.ring_corner,
            s.tet_element_start,
            s.elements,
        )

    def begin_step(self, state):
        wp.copy(self.start, state.particle_q)
        self.refresh(state.particle_q)

    def refresh(self, x):
        metadata = (
            *self._table_buffers(),
            self.start,
            self.heads,
            self.links,
            self.extent,
            self.width,
            self.pair_counts,
            self.pair_offsets,
            self.group_counts,
            self.group_offsets,
            self.pairs,
            self.contacts,
            self.query_flags,
            self.pool.candidates.count,
            self.pool.candidates.overflow,
            self.excess,
        )
        self.graphs.run("tet_contact_query", (), (x, *metadata), lambda: self._refresh(x), warmup=False)
        # Freeze a conservative work bound with the candidate set, once per Newton refresh.
        count = int(self.pool.candidates.count.numpy()[0])
        self._candidate_count = max(0, min(self.pool.candidate_capacity, count))
        self.candidate_generation += 1
        self.assembled_generation = -1

    def _refresh(self, x):
        self.query_flags.zero_()
        self.extent.zero_()
        triangles = self.surface.triangles
        for source in (x, self.start):
            wp.launch(_extent, self.triangle_count, [triangles, source, self.extent], device=self.device)
        wp.launch(_finish_width, 1, [self.extent, self.dtype(self.growth), self.width], device=self.device)
        for source in (x, self.start):
            wp.launch(
                _check_coordinates,
                self.vertex_count,
                [self.tables.vertex_particle, source, self.width, self.query_flags],
                device=self.device,
            )
        self.heads.fill_(-1)
        for grid, source in enumerate((x, self.start)):
            wp.launch(
                _build_grid,
                self.triangle_count,
                [triangles, source, self.width, grid, self.heads, self.links, self.query_flags],
                device=self.device,
            )
        common = [self.tables, triangles, x, self.start, self.heads, self.links, self.width, self.dtype(self.growth)]
        wp.launch(
            _count_pairs,
            self.sample_count,
            [*common, self.pairs, self.pair_counts, self.query_flags],
            device=self.device,
        )
        wp.utils.array_scan(self.pair_counts, self.pair_offsets, inclusive=True)
        wp.launch(
            _fill_pairs,
            self.sample_count,
            [*common, self.pair_offsets, self.pairs, self.group_counts, self.query_flags],
            device=self.device,
        )
        wp.utils.array_scan(self.group_counts, self.group_offsets, inclusive=True)
        wp.launch(
            _emit_contacts,
            self.sample_count,
            [self.tables, self.pair_offsets, self.group_offsets, self.pairs, self.contacts, self.query_flags],
            device=self.device,
        )
        c = self.pool.candidates
        wp.launch(
            _finish_query,
            1,
            [
                self.pair_offsets,
                self.group_offsets,
                self.pair_capacity,
                self.pool.candidate_capacity,
                c.count,
                c.overflow,
                self.excess,
            ],
            device=self.device,
        )

    def overflow_message(self, dropped):
        """Name the full buffers of an incomplete evaluation (one read, failure path only)."""
        slots, pairs, support = (int(v) for v in self.excess.numpy())
        parts = []
        if slots:
            # Samples whose pairs overflow the pair buffer emit no contact: then the slot excess is a lower bound.
            bound = "at least " if pairs else ""
            parts.append(f"{bound}{slots} contact(s) beyond candidate_capacity {self.pool.candidate_capacity}")
        if pairs:
            parts.append(
                f"{pairs} sample-triangle pair(s) beyond the pair buffer {self.pair_capacity} "
                f"({TRIANGLES_PER_CANDIDATE} x candidate_capacity)"
            )
        if support:
            parts.append(
                f"{support} loaded contact(s) beyond the support width {SUPPORT_WIDTH}: more than {TARGET_VERTICES} "
                f"distinct target vertices in the soft-minimum window"
            )
        if dropped:
            parts.append(f"{dropped} contact(s) dropped beyond support_capacity {self.pool.capacity}")
        return "Incomplete tet contact evaluation: " + "; ".join(parts)

    def window_statistics(self):
        """Cumulative soft-minimum window statistics of loaded contacts over every evaluation since construction
        (line-search trials included; one read): the largest window (triangles within ``DISTANCE_WINDOW`` kappa,
        before truncation), windows truncated to ``DISTANCE_TERMS``, windows whose curvature dropped directions
        beyond the two kept (more than ``CURVATURE_DROP_FRACTION`` of the covariance trace), and contacts beyond the
        support width. For windows of more than three terms also the largest dropped share of the covariance trace
        and the largest dropped stiffness relative to the Gauss-Newton term: (tau load / kappa) lambda_3 /
        (w phi'' |J|^2), lambda_3 the largest eigenvalue of the covariance not kept and |J| over the dynamic
        columns."""
        terms, truncated, dropped, support = (int(v) for v in self.window_stats.numpy())
        fraction, stiffness = (float(v) for v in self.window_dropped.numpy())
        return {
            "max_terms": terms,
            "truncated": truncated,
            "curvature_dropped": dropped,
            "curvature_dropped_fraction": fraction,
            "curvature_dropped_stiffness": stiffness,
            "support": support,
        }

    def evaluate(self, steps, dt):
        """Write every frozen candidate's local response into the pool; ``dt`` is unused (no friction)."""
        buffers = (
            *self._table_buffers(),
            self.start,
            steps,
            self.rows,
            self.contacts,
            self.pairs,
            self.flags,
            self.query_flags,
            self.excess,
            self.window_terms,
            self.window_stats,
            self.window_dropped,
            self._summary_counts,
            self._intrusion,
            self._loads,
            self._load_count,
            self.summary,
            *self._load_sums.buffers(),
            *self.pool.buffers(),
        )
        count, capacity = self._candidate_count, self.pool.candidate_capacity
        span = capacity if count is None else min(capacity, 1 << (max(1, count) - 1).bit_length()) if count else 0
        self.graphs.run("tet_contact_response", (span,), buffers, lambda: self._evaluate(steps, span), warmup=False)
        self.pool.evaluate(candidate_count=self._candidate_count)
        self.evaluation_generation += 1
        self.assembled_generation = -1

    def _evaluate(self, steps, span):
        wp.copy(self.flags, self.query_flags)
        wp.launch(_begin_response, 1, [self.excess], device=self.device)
        self._summary_counts.zero_()
        self._intrusion.zero_()
        if span:
            wp.launch(
                _respond,
                span,
                [
                    self.tables,
                    self.surface,
                    self.start,
                    steps,
                    self.rows,
                    self.contacts,
                    self.pairs,
                    self.tet_count,
                    self.dtype(self.thickness),
                    self.dtype(self.stiffness),
                    self.dtype(self.smoothing),
                    self.dtype(DISTANCE_SMOOTHING),
                    self.dtype(DISTANCE_WINDOW),
                    self.dtype(DISTANCE_TAPER * DISTANCE_SMOOTHING),
                    self.pool.candidates,
                    self.flags,
                    self.window_terms,
                    self.window_stats,
                    self.window_dropped,
                    self.excess,
                    self._loads,
                    self._summary_counts,
                    self._intrusion,
                ],
                device=self.device,
            )
        wp.launch(_finish_response, 1, [self.excess, self.pool.candidates.overflow], device=self.device)
        wp.launch(_summary_count, 1, [self.flags, self.pool.candidates.count, self._load_count], device=self.device)
        self._load_sums._reduce(
            self._load_rows, self.pool.candidates.identities, self._load_locals, self._loads, self._load_count, span
        )
        wp.launch(
            _finish_summary,
            1,
            [
                self.flags,
                self.pool.candidates.count,
                self._summary_counts,
                self._load_sums.result,
                self._intrusion,
                self.summary,
            ],
            device=self.device,
        )

    def count_inside(self, positions):
        """Write the number of samples inside any other tet at ``positions`` into ``summary[4]`` (publication)."""
        self._inside.zero_()
        wp.launch(
            _count_inside,
            self.sample_count,
            [self.tables, self.surface, positions, self._zero_steps, self.tet_count, self._inside],
            device=self.device,
        )
        wp.launch(_finish_inside, 1, [self._inside, self.summary], device=self.device)

    def assemble(self, assembly):
        if self._last_assembly == assembly.generation:
            raise ValueError("Tet contact COO may be appended only once per assembly")
        wp.launch(
            _reserve_pool_triplets,
            1,
            [self.pool.records, self.flags, assembly.global_scalar_triplets, self._append_base],
            device=self.device,
        )
        if self.pool.triplet_capacity:
            workers = min(self.pool.triplet_capacity, 65536)
            wp.launch(
                _copy_pool_triplets,
                workers,
                [self.pool.records, assembly.global_scalar_triplets, self._append_base, workers],
                device=self.device,
            )
        self.assembled_generation = self.evaluation_generation
        self._last_assembly = assembly.generation
