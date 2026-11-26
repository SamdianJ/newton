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

Response. ``tet_signed_distance`` over the frozen triangles gives d = s |x - c|, the sign s from the
generalized winding number of the whole target tet (plan K9 (c)); g = d - eps enters the C-IE penalty
with a non-negative Gauss-Newton tangent and no tangential term (PRD decisions 2, 5). A triangle
sample acts on its three vertices and the nearest target triangle's (18 components), a vertex sample
on its particle and the target triangle's (12). Every frozen contact writes one record of an own
``_ContactPool`` (``max_support`` and ``force_terms`` 18), reduced in identity order. Positions are
anchor-relative (the sample triangle's first vertex or the sample particle): step-start offset plus
exact step increment.

Flags (any one fails the evaluation as ``NONFINITE``): 1 a nonfinite position or response, 3 a
coordinate beyond 2^29 grid cells, 4 an internal query mismatch. No contact configuration of a finite
state within that range sets a flag: a sample deep inside another tet keeps its winding-number sign
and is pushed out while its candidates last, a sample without candidates carries no force, and a
contact whose frozen triangles all have an exactly zero normal is inert.
"""

import json
from functools import cache
from typing import Any

import numpy as np
import warp as wp

from .cloth_contact_point_cloud import _bucket, _cell
from .contact_pipeline import _copy_pool_triplets, _reserve_pool_triplets
from .contact_pool import _ContactPool
from .segment_graph import _SegmentGraphCache
from .tet_contact_geometry import (
    DIRECTION_WEIGHT,
    P1Q3,
    SIGN_WINDING_NUMBER,
    STATUS_NO_CANDIDATE,
    STATUS_VALID,
    SUPPORT_COMPONENTS,
    TetIntersectionError,
    device_surface,
    find_initial_intersections,
    sample_position,
    tables_from_model,
    tet_pair_response,
    tet_signed_distance,
)

#: Fraction alpha of each boundary triangle's rest area carried by its corners' vertex samples.
VERTEX_FRACTION = 1.0 / 7.0
#: (sample, triangle) pair slots per candidate (sample, target tet) slot.
TRIANGLES_PER_CANDIDATE = 16
#: Support components of a vertex sample: its particle and the target triangle's three vertices.
VERTEX_SUPPORT_COMPONENTS = 12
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
    candidates: Any,
    flags: wp.array[int],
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
    response, energy, load, coefficient = tet_pair_response(d, weight, eps, stiffness, smoothing)
    if response != STATUS_VALID:
        wp.atomic_max(flags, 0, _FLAG_NONFINITE)
        return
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
            config.get("support_capacity", SUPPORT_COMPONENTS * capacity), "support_capacity", 2**31 - 1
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
        # Excess of the last refresh: contacts beyond the slots, pairs beyond the pair buffer (read on failure only).
        self.excess = wp.zeros(2, dtype=int, device=self.device)
        self.pool = _ContactPool(
            solver._layout.scalar_dof_count,
            3 * self.model.particle_count,
            capacity,
            support_capacity,
            SUPPORT_COMPONENTS,
            max(1, self.sample_count * self.tet_count),
            self.dtype,
            self.device,
            use_cuda_graph=use_cuda_graph,
            force_terms=SUPPORT_COMPONENTS,
        )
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
            "distance": "nearest frozen candidate triangle",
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
        slots, pairs = (int(v) for v in self.excess.numpy())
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
        if dropped:
            parts.append(f"{dropped} contact(s) dropped beyond support_capacity {self.pool.capacity}")
        return "Incomplete tet contact evaluation: " + "; ".join(parts)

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
                    self.pool.candidates,
                    self.flags,
                ],
                device=self.device,
            )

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
