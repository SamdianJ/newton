# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tet vertices bonded to articulation links.

A bonded vertex has no unknowns of its own: its position follows its link, ``x_a = c_b + R_b r_a``, with ``c_b``
the link's center of mass and ``r_a`` the offset at the Model's joint coordinates. Its elastic, inertial, gravity
and applied forces are the energy gradient ``g_a``; they reach the joint rows as one wrench per tet,

    F = sum g_a,  M = sum s_a x g_a,  s_a = R_b r_a,  r_i += jt_i . F + jw_i . M,

with ``jt_i`` and ``jw_i`` the link's translational and angular Jacobian columns. The tangent couples the joint rows
to the free vertices next to the bond (``J^T P^T K``), to each other (``J^T P^T K P J``, ``P_a = [I, -[s_a]x]``), and
holds the second-order term ``sum g_a . d2x_a/dq2``, the only part that can be indefinite.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from .actors import articulation_support, rotation_groups
from .articulation import _packed_column
from .convergence import abs3
from .numeric_parameters import scalar_value
from .reductions import SegmentedReduction

wp.set_module_options({"enable_backward": False})

WRENCH_METRICS = 21
"""Per bonded vertex: g, s x g, |g|, |s| x |g| (products added in magnitude) and the row-major g s^T."""

STIFFNESS_METRICS = 21
"""Per element: the symmetric 6x6 link stiffness as its force-force (6), force-moment (9) and moment-moment (6)
entries."""

PLACEMENT_ULPS = 32
"""Rounding allowance of a bonded vertex's initial position and velocity, in FP32 ulps of their terms."""


@dataclass(frozen=True)
class BondedVertices:
    """Bonded particles grouped by tet, ascending within each; a tet has at most one link."""

    particles: np.ndarray
    tets: np.ndarray
    """Tet number of each group."""
    bodies: np.ndarray
    """Model body of each group's link."""
    starts: np.ndarray
    """First bonded particle of each group, and their total count."""

    @property
    def groups(self):
        """Group of each bonded particle."""
        return np.repeat(np.arange(len(self.tets)), np.diff(self.starts))


def _index(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _named(labels, index):
    label = labels[index] if index < len(labels) else None
    return f"{index} ({label!r})" if label else str(index)


def parse_attachments(model, attachments):
    """Return the Model body of every bonded particle, ``{particle: body}``, empty without attachments.

    ``attachments`` is a list of ``{"body": index, "particles": indices}``."""
    if attachments is None:
        return {}
    if not isinstance(attachments, (list, tuple)):
        raise ValueError('tet_attachment must be a list of {"body": index, "particles": indices}')
    inv_mass = model.particle_inv_mass.numpy() if model.particle_count else np.empty(0)
    members = set(np.unique(model.tet_indices.numpy()).tolist()) if model.tet_count else set()
    bonded = {}
    for number, entry in enumerate(attachments):
        if not isinstance(entry, dict) or entry.keys() != {"body", "particles"}:
            raise ValueError(f'tet_attachment entry {number} must be {{"body": index, "particles": indices}}')
        body = entry["body"]
        if not _index(body) or not 0 <= body < model.body_count:
            raise ValueError(
                f"tet_attachment entry {number}: body must be an articulation link index in [0, {model.body_count}), "
                f"got {body!r}; hold vertices at a fixed place with zero particle mass instead"
            )
        particles = np.asarray(entry["particles"])
        if particles.ndim != 1 or not particles.size or particles.dtype.kind not in "iu":
            raise ValueError(f"tet_attachment entry {number}: particles must be a nonempty list of particle indices")
        name = _named(model.body_label, int(body))
        for particle in map(int, particles):
            if not 0 <= particle < model.particle_count:
                raise ValueError(f"tet_attachment entry {number}: particle {particle} is out of range")
            if particle in bonded:
                other = _named(model.body_label, bonded[particle])
                raise ValueError(f"tet_attachment names particle {particle} twice: for body {other} and body {name}")
            if particle not in members:
                raise ValueError(f"tet_attachment entry {number}: particle {particle} is not a tetrahedron vertex")
            if inv_mass[particle] == 0:
                raise ValueError(
                    f"tet_attachment entry {number}: particle {particle} is a fixed vertex (inv_mass 0); a bonded "
                    "vertex keeps its mass"
                )
            bonded[particle] = int(body)
    return bonded


def resolve_attachments(model, actors, bonded):
    """Group the bonded particles by tet; each tet must be bonded to one articulation link and keep free vertices."""
    links = {body for actor in actors.actors if actor.kind == "articulation" for body in actor.body_indices}
    for particle, body in bonded.items():
        if body not in links:
            raise ValueError(
                f"tet_attachment supports articulation links only: particle {particle} names body "
                f"{_named(model.body_label, body)}, a free rigid body"
            )
    particles, tets, bodies, starts = [], [], [], [0]
    for actor in actors.actors:
        if actor.kind != "tet":
            continue
        own = [p for p in actor.particle_indices if p in bonded]
        if not own:
            continue
        owners = sorted({bonded[p] for p in own})
        if len(owners) > 1:
            raise ValueError(
                f"tet_attachment bonds tet {actor.source_index} to several bodies "
                f"({', '.join(_named(model.body_label, b) for b in owners)}); one tet can be bonded to one link"
            )
        if not actor.dynamic_particle_indices:
            raise ValueError(
                f"tet_attachment bonds every movable vertex of tet {actor.source_index}; it would have no unknowns "
                "left (add its mass to the link instead)"
            )
        particles += own
        tets.append(actor.source_index)
        bodies.append(owners[0])
        starts.append(len(particles))
    return BondedVertices(*(np.asarray(values, dtype=np.int32) for values in (particles, tets, bodies, starts)))


@wp.func
def _vec(values: wp.array2d[Any], row: int, first: int):
    """Three consecutive metrics of one reduced row."""
    return wp.vector(values[row, first], values[row, first + 1], values[row, first + 2])


@wp.func
def _cross_absolute(a: Any, b: Any):
    """The cross product of two nonnegative vectors with its products added in magnitude."""
    return type(a)(a[1] * b[2] + a[2] * b[1], a[2] * b[0] + a[0] * b[2], a[0] * b[1] + a[1] * b[0])


@wp.kernel
def _place(
    particles: wp.array[int],
    bodies: wp.array[int],
    offsets: wp.array[Any],
    rn: wp.array[Any],
    com_steps: wp.array[Any],
    rotation_steps: wp.array[Any],
    xn: wp.array[Any],
    dt: wp.array[Any],
    position: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Move the bonded vertices by their link's step from the step start, a sum of increment-size terms."""
    a = wp.tid()
    p, b = particles[a], bodies[a]
    step = com_steps[b] + rotation_steps[b] * (rn[b] * offsets[a])
    displacement[p] = step
    position[p] = xn[p] + step
    velocity[p] = step / dt[0]


@wp.kernel
def _follow(
    particles: wp.array[int],
    bodies: wp.array[int],
    xn: wp.array[Any],
    vn: wp.array[Any],
    tn: wp.array[Any],
    step_t: wp.array[Any],
    step_r: wp.array[Any],
    com_steps: wp.array[Any],
    rotation_steps: wp.array[Any],
    relative: int,
    dt: wp.array[Any],
    base: wp.array[Any],
    position: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Predict a bonded tet's free vertices: the link's predicted rigid step, plus with ``relative`` their
    step-start motion relative to the link."""
    i = wp.tid()
    p, b = particles[i], bodies[i]
    s = xn[p] - tn[b]
    step = com_steps[b] + rotation_steps[b] * s
    base[p] = step
    if relative != 0:
        # step_t and step_r are the link's own dt v_n: the bracket is zero for a tet moving rigidly with it.
        step = step + (dt[0] * vn[p] - (step_t[b] + step_r[b] * s))
    displacement[p] = step
    position[p] = xn[p] + step
    velocity[p] = step / dt[0]


@wp.kernel
def _seed_base(displacement: wp.array[Any], mapping: wp.array[int], base: wp.array[Any]):
    """The part of the predicted step that is never shortened: all of it for vertices without unknowns."""
    p = wp.tid()
    base[p] = type(displacement[0])(0.0)
    if mapping[p] < 0:
        base[p] = displacement[p]


@wp.func
def _seed(displacement: wp.array[Any], base: wp.array[Any], p: int, scale: Any):
    return base[p] + scale * (displacement[p] - base[p])


@wp.kernel
def _reject_seeds(
    xn: wp.array[Any],
    displacement: wp.array[Any],
    base: wp.array[Any],
    indices: wp.array2d[int],
    poses: wp.array[wp.mat33],
    guard: Any,
    rejected: wp.array[int],
):
    """``tet_precision._reject_tet_seeds`` for steps shortened toward ``base`` instead of toward rest."""
    e = wp.tid()
    a, b, c, d = indices[e, 0], indices[e, 1], indices[e, 2], indices[e, 3]
    rest = wp.matrix(poses[e], shape=(3, 3), dtype=type(guard))
    start = wp.matrix_from_cols(xn[b] - xn[a], xn[c] - xn[a], xn[d] - xn[a]) * rest
    mask = int(0)
    for level in range(4):
        scale = type(guard)(1.0) / type(guard)(1 << level)
        da = _seed(displacement, base, a, scale)
        delta = (
            wp.matrix_from_cols(
                _seed(displacement, base, b, scale) - da,
                _seed(displacement, base, c, scale) - da,
                _seed(displacement, base, d, scale) - da,
            )
            * rest
        )
        det = wp.determinant(start + delta)
        if not wp.isfinite(det) or det < guard:
            mask = mask | (1 << level)
    if mask:
        wp.atomic_or(rejected, 0, mask)


@wp.kernel
def _limit_seeds(
    xn: wp.array[Any],
    base: wp.array[Any],
    mapping: wp.array[int],
    dt: wp.array[Any],
    rejected: wp.array[int],
    position: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Shorten every free vertex's step toward ``base`` by the first accepted factor, or to ``base`` itself."""
    p = wp.tid()
    mask = rejected[0]
    if (mask & 1) == 0 or mapping[p] < 0:
        return
    scale = type(dt[0])(0.0)
    for level in range(1, 4):
        if (mask & (1 << level)) == 0:
            scale = type(dt[0])(1.0) / type(dt[0])(1 << level)
            break
    step = _seed(displacement, base, p, scale)
    displacement[p] = step
    position[p] = xn[p] + step
    velocity[p] = step / dt[0]


@wp.kernel
def _settle(
    particles: wp.array[int],
    bodies: wp.array[int],
    offsets: wp.array[Any],
    com: wp.array[Any],
    rotations: wp.array[Any],
    position: wp.array[Any],
    deviation: wp.array[Any],
):
    """Put the bonded vertices on their final link poses, recording how far the step's increments ended from them."""
    a = wp.tid()
    p, b = particles[a], bodies[a]
    x = com[b] + rotations[b] * offsets[a]
    error = abs3(x - position[p])
    wp.atomic_max(deviation, 0, wp.max(error[0], wp.max(error[1], error[2])))
    position[p] = x


@wp.kernel
def _wrench_terms(
    bodies: wp.array[int],
    offsets: wp.array[Any],
    rotations: wp.array[Any],
    gradient: wp.array[Any],
    absolute: wp.array[Any],
    levers: wp.array[Any],
    terms: wp.array2d[Any],
):
    a = wp.tid()
    s = rotations[bodies[a]] * offsets[a]
    g, size = gradient[a], absolute[a]
    levers[a] = s
    moment, moment_size = wp.cross(s, g), _cross_absolute(abs3(s), size)
    for i in range(3):
        terms[i, a] = g[i]
        terms[3 + i, a] = moment[i]
        terms[6 + i, a] = size[i]
        terms[9 + i, a] = moment_size[i]
        for j in range(3):
            terms[12 + 3 * i + j, a] = g[i] * s[j]


@wp.kernel
def _add_joint_rows(
    rows: wp.array[int],
    offsets: wp.array[int],
    groups: wp.array[int],
    entries: wp.array[int],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    wrenches: wp.array2d[Any],
    magnitude: bool,
    out: wp.array[Any],
):
    """Add J^T of every bonded tet's wrench, or of its magnitudes, to the joint rows in a fixed order."""
    r = wp.tid()
    value = out[rows[r]]
    for n in range(offsets[r], offsets[r + 1]):
        t, w, g = _packed_column(jt, entries[n]), _packed_column(jw, entries[n]), groups[n]
        if magnitude:
            value += wp.dot(abs3(t), _vec(wrenches, g, 6)) + wp.dot(abs3(w), _vec(wrenches, g, 9))
        else:
            value += wp.dot(t, _vec(wrenches, g, 0)) + wp.dot(w, _vec(wrenches, g, 3))
    out[rows[r]] = value


@wp.func
def _node_block(
    nodal: wp.array3d[Any], tet: int, a: int, b: int, coefficients: wp.array[float], consistent: bool, inv_dt_sq: Any
):
    """One 3x3 block of an element's projected stiffness and consistent mass, as the tet rows assemble it: the lower
    blocks are the transposes of the upper ones."""
    block = wp.matrix(shape=(3, 3), dtype=nodal.dtype)
    for row in range(3):
        for col in range(3):
            if b >= a:
                block[row, col] = nodal[tet, 3 * a + row, 3 * b + col]
            else:
                block[row, col] = nodal[tet, 3 * b + col, 3 * a + row]
    if consistent:
        weight = type(inv_dt_sq)(coefficients[tet]) * inv_dt_sq
        if a == b:
            weight *= type(inv_dt_sq)(2.0)
        block += weight * wp.identity(n=3, dtype=type(inv_dt_sq))
    return block


@wp.func
def _store_stiffness(ff: Any, fm: Any, mm: Any, terms: wp.array2d[Any], n: int):
    half = type(ff[0, 0])(0.5)
    slot = int(0)
    for i in range(3):
        for j in range(i, 3):
            terms[slot, n] = half * (ff[i, j] + ff[j, i])
            terms[15 + slot, n] = half * (mm[i, j] + mm[j, i])
            slot += 1
        for j in range(3):
            terms[6 + 3 * i + j, n] = fm[i, j]


@wp.kernel
def _element_stiffness(
    elements: wp.array[int],
    indices: wp.array2d[int],
    slots: wp.array[int],
    levers: wp.array[Any],
    nodal: wp.array3d[Any],
    valid: wp.array[int],
    coefficients: wp.array[float],
    consistent: bool,
    inv_dt_sq_arg: Any,
    terms: wp.array2d[Any],
):
    """The stiffness one element gives its link while the free vertices stay: sum of P_a^T K_ab P_b."""
    n = wp.tid()
    tet = elements[n]
    inv_dt_sq = scalar_value(inv_dt_sq_arg)
    ff = wp.matrix(shape=(3, 3), dtype=nodal.dtype)
    fm = wp.matrix(shape=(3, 3), dtype=nodal.dtype)
    mm = wp.matrix(shape=(3, 3), dtype=nodal.dtype)
    if valid[tet] != 0:
        for a in range(4):
            i = slots[indices[tet, a]]
            if i < 0:
                continue
            for b in range(4):
                j = slots[indices[tet, b]]
                if j < 0:
                    continue
                block = _node_block(nodal, tet, a, b, coefficients, consistent, inv_dt_sq)
                right = -(block * wp.skew(levers[j]))
                ff += block
                fm += right
                mm += wp.skew(levers[i]) * right
    _store_stiffness(ff, fm, mm, terms, n)


@wp.kernel
def _mass_stiffness(
    particles: wp.array[int],
    levers: wp.array[Any],
    mass: wp.array[float],
    inv_dt_sq_arg: Any,
    first: int,
    terms: wp.array2d[Any],
):
    """The lumped mass of the bonded vertices as link stiffness."""
    a = wp.tid()
    weight = type(terms[0, 0])(mass[particles[a]]) * scalar_value(inv_dt_sq_arg)
    cross = wp.skew(levers[a])
    ff = weight * wp.identity(n=3, dtype=type(weight))
    fm = -weight * cross
    _store_stiffness(ff, fm, cross * fm, terms, first + a)


@wp.kernel
def _coupling_blocks(
    offsets: wp.array[int],
    contributions: wp.array[wp.vec3i],
    indices: wp.array2d[int],
    slots: wp.array[int],
    levers: wp.array[Any],
    nodal: wp.array3d[Any],
    valid: wp.array[int],
    coefficients: wp.array[float],
    consistent: bool,
    inv_dt_sq_arg: Any,
    force: wp.array[Any],
    moment: wp.array[Any],
):
    """Force and moment on a link per displacement of one free neighbor: sum of P_a^T K_aj over their elements."""
    c = wp.tid()
    inv_dt_sq = scalar_value(inv_dt_sq_arg)
    f = wp.matrix(shape=(3, 3), dtype=nodal.dtype)
    m = wp.matrix(shape=(3, 3), dtype=nodal.dtype)
    for n in range(offsets[c], offsets[c + 1]):
        tet, a, b = contributions[n][0], contributions[n][1], contributions[n][2]
        if valid[tet] == 0:
            continue
        block = _node_block(nodal, tet, a, b, coefficients, consistent, inv_dt_sq)
        f += block
        m += wp.skew(levers[slots[indices[tet, a]]]) * block
    force[c] = f
    moment[c] = m


@wp.kernel
def _scatter_coupling(
    columns: wp.array[int],
    entries: wp.array[int],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    force: wp.array[Any],
    moment: wp.array[Any],
    first: int,
    values: wp.array[Any],
):
    n, axis = wp.tid()
    c = columns[n]
    f, m = force[c], moment[c]
    t, w = _packed_column(jt, entries[n]), _packed_column(jw, entries[n])
    value = type(f[0, 0])(0.0)
    for i in range(3):
        value += t[i] * f[i, axis] + w[i] * m[i, axis]
    values[first + 6 * n + axis] = value
    values[first + 6 * n + 3 + axis] = value


@wp.func
def _symmetric(values: wp.array2d[Any], row: int, first: int):
    a, b, c = values[row, first], values[row, first + 1], values[row, first + 2]
    d, e, f = values[row, first + 3], values[row, first + 4], values[row, first + 5]
    return wp.matrix_from_rows(wp.vector(a, b, c), wp.vector(b, d, e), wp.vector(c, e, f))


@wp.func
def _matrix(values: wp.array2d[Any], row: int, first: int):
    return wp.matrix_from_rows(_vec(values, row, first), _vec(values, row, first + 3), _vec(values, row, first + 6))


@wp.kernel
def _scatter_joint_stiffness(
    pairs: wp.array[wp.vec4i],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    stiffness: wp.array2d[Any],
    first: int,
    values: wp.array[Any],
):
    n = wp.tid()
    g, i, j = pairs[n][0], pairs[n][1], pairs[n][2]
    ti, wi = _packed_column(jt, i), _packed_column(jw, i)
    tj, wj = _packed_column(jt, j), _packed_column(jw, j)
    coupling = _matrix(stiffness, g, 6)
    force = _symmetric(stiffness, g, 0) * tj + coupling * wj
    moment = wp.transpose(coupling) * tj + _symmetric(stiffness, g, 15) * wj
    values[first + n] = wp.dot(ti, force) + wp.dot(wi, moment)


@wp.func
def _transport(ti: Any, wi: Any, tj: Any, wj: Any, force: Any, spread: Any):
    """``sum g_a . (w_i x (t_j + w_j x s_a))`` for joint row i before j on the root path."""
    trace = wp.trace(spread)
    return wp.dot(wi, wp.cross(tj, force)) + wp.dot(wi, wp.transpose(spread) * wj) - trace * wp.dot(wi, wj)


@wp.kernel
def _scatter_curvature(
    pairs: wp.array[wp.vec4i],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    wrenches: wp.array2d[Any],
    keep: wp.array[int],
    first: int,
    curvature: wp.array[Any],
    values: wp.array[Any],
):
    """Second-order term of the bonded forces, dropped as a whole for projected search tangents."""
    n = wp.tid()
    g, i, j = pairs[n][0], pairs[n][1], pairs[n][2]
    value = curvature.dtype(0.0)
    if keep[0] != 0:
        ti, wi = _packed_column(jt, i), _packed_column(jw, i)
        tj, wj = _packed_column(jt, j), _packed_column(jw, j)
        force, spread = _vec(wrenches, g, 0), _matrix(wrenches, g, 12)
        value = _transport(ti, wi, tj, wj, force, spread)
        if pairs[n][3] != 0:
            # The axes of one BALL or FREE rotation turn together, in no order.
            value = curvature.dtype(0.5) * (value + _transport(tj, wj, ti, wi, force, spread))
    curvature[n] = value
    values[first + n] = value


@wp.kernel
def _volume_wrenches(
    offsets: wp.array[int],
    contributions: wp.array[wp.vec2i],
    root: wp.array[Any],
    levers: wp.array[Any],
    gradients: wp.array[Any],
    force: wp.array[Any],
    moment: wp.array[Any],
):
    """``sqrt(k V_n) d dbar_n / d(link motion)`` of each averaging vertex with bonded neighbors."""
    m = wp.tid()
    f = force.dtype()
    t = force.dtype()
    for n in range(offsets[m], offsets[m + 1]):
        g = gradients[contributions[n][0]]
        f += g
        t += wp.cross(levers[contributions[n][1]], g)
    force[m] = root[m] * f
    moment[m] = root[m] * t


@wp.kernel
def _volume_stiffness(force: wp.array[Any], moment: wp.array[Any], first: int, terms: wp.array2d[Any]):
    m = wp.tid()
    f, t = force[m], moment[m]
    _store_stiffness(wp.outer(f, f), wp.outer(f, t), wp.outer(t, t), terms, first + m)


@wp.kernel
def _volume_factors(
    offsets: wp.array[int],
    nodes: wp.array[int],
    entries: wp.array[int],
    ratios: wp.array[Any],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    force: wp.array[Any],
    moment: wp.array[Any],
    values: wp.array[Any],
):
    k = wp.tid()
    f, t = force[nodes[k]], moment[nodes[k]]
    value = values.dtype(0.0)
    for n in range(offsets[k], offsets[k + 1]):
        entry = entries[n]
        value += ratios[n] * (wp.dot(f, _packed_column(jt, entry)) + wp.dot(t, _packed_column(jw, entry)))
    values[k] = value


@wp.kernel
def _joint_row_terms(
    averages: wp.array[int],
    values: wp.array[Any],
    products: wp.array[Any],
    absolute: bool,
    active: wp.array[int],
    terms: wp.array2d[Any],
):
    if active[0] == 0:
        return
    k = wp.tid()
    value = values[k]
    if absolute:
        value = wp.abs(value)
    terms[0, k] = value * products[averages[k]]


@wp.kernel
def _add_joint_parts(
    offsets: wp.array[int],
    nodes: wp.array[int],
    rows: wp.array[int],
    values: wp.array[Any],
    absolute: bool,
    x: wp.array[Any],
    scale: wp.array[Any],
    active: wp.array[int],
    products: wp.array[Any],
):
    if active[0] == 0:
        return
    m = wp.tid()
    total = values.dtype(0.0)
    for k in range(offsets[m], offsets[m + 1]):
        value = values[k] * scale[rows[k]] * x[rows[k]]
        if absolute:
            value = wp.abs(value)
        total += value
    node = nodes[m]
    products[node] = products[node] + total


@wp.kernel
def _add_joint_products(
    rows: wp.array[int],
    sums: wp.array2d[Any],
    scale: wp.array[Any],
    active: wp.array[int],
    out: wp.array[Any],
    error: wp.array[int],
    code: int,
):
    if active[0] == 0:
        return
    r = wp.tid()
    row = rows[r]
    result = out[row] + scale[row] * sums[r, 0]
    out[row] = result
    if not wp.isfinite(result):
        wp.atomic_max(error, 0, code)


class BondedVolume:
    """Joint columns of the tangent of averaged volumes (``tet_volume``).

    An averaging vertex with bonded neighbors changes its volume with their link's motion, so its gradient has one
    entry per joint row on the link's path. The entries are formed at the assembly, mimic followers folded into their
    leaders, and the products read nothing else: a rejected trial moves the Jacobians but not these. The joint-joint
    part joins the link stiffness of :class:`TetAttachment`, where scaling and preconditioners see it."""

    def __init__(self, operator, bonds, slots, columns, mimic):
        """``slots`` is the bonded slot of each particle (-1 without one), ``columns`` the (row, packed entry) pairs
        of each bonded tet's link."""
        volume, dtype, device = operator.volume, operator.dtype, operator.device
        native = np.float64 if dtype == wp.float64 else np.float32
        vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        self.operator, self.device = operator, device
        corners = slots[volume.physics.indices.numpy()]
        users = {}
        for tet, a in zip(*np.nonzero(corners >= 0), strict=True):
            for node in sorted(set(volume.nodes_host[tet].tolist())):
                users.setdefault(node, []).append((4 * tet + a, corners[tet, a]))
        averages = sorted(users)
        self.groups = bonds.groups[[users[n][0][1] for n in averages]]
        size = operator.size
        master = np.arange(size) if mimic is None else mimic.master.numpy()
        ratio = np.ones(size) if mimic is None else mimic.ratio.numpy()
        folded = []
        for own in columns:
            rows = {}
            for row, entry in own:
                rows.setdefault(int(master[row]), []).append((entry, ratio[row]))
            folded.append(sorted(rows.items()))
        entries = [(m, row, parts) for m, g in enumerate(self.groups) for row, parts in folded[g]]
        entry_rows = np.asarray([row for _, row, _ in entries], dtype=np.int32)

        def array(values, kind=int):
            return wp.array(values, dtype=kind, device=device)

        def offsets(counts):
            return array(np.r_[0, np.cumsum(counts, dtype=np.int64)])

        self.nodes = array(averages)
        self.contribution_offsets = offsets([len(users[n]) for n in averages])
        self.contributions = array(np.asarray([c for n in averages for c in users[n]], dtype=np.int32), wp.vec2i)
        self.root = array(np.sqrt(volume.modulus_host / volume.volumes_host)[averages].astype(native), dtype)
        self.force = wp.zeros(len(averages), dtype=vector, device=device)
        self.moment = wp.zeros_like(self.force)
        self.entry_nodes_host = np.asarray([m for m, _, _ in entries], dtype=np.int32)
        self.entry_rows_host = entry_rows
        self.entry_nodes = array(self.entry_nodes_host)
        self.entry_averages = array(np.asarray(averages, dtype=np.int32)[self.entry_nodes_host])
        self.entry_rows = array(entry_rows)
        self.node_offsets = offsets(np.bincount(self.entry_nodes_host, minlength=len(averages)))
        self.part_offsets = offsets([len(parts) for _, _, parts in entries])
        self.parts = array([entry for _, _, parts in entries for entry, _ in parts])
        self.ratios = array(np.asarray([r for _, _, parts in entries for _, r in parts], dtype=native), dtype)
        self.values = wp.zeros(len(entries), dtype=dtype, device=device)
        self.terms = wp.zeros((1, len(entries)), dtype=dtype, device=device)
        self.rows_host = np.unique(entry_rows)
        self.rows = array(self.rows_host)
        self.sums = SegmentedReduction(
            len(entries), [np.flatnonzero(entry_rows == r) for r in self.rows_host], 1, dtype=dtype, device=device
        )

    def prepare(self, k, levers, first, stiffness_terms):
        """Form the joint entries at the assembly's state and write their link stiffness from slot ``first`` on."""
        count, device = self.nodes.size, self.device
        wp.launch(
            _volume_wrenches,
            count,
            [
                self.contribution_offsets,
                self.contributions,
                self.root,
                levers,
                self.operator.gradients,
                self.force,
                self.moment,
            ],
            device=device,
        )
        wp.launch(_volume_stiffness, count, [self.force, self.moment, first, stiffness_terms], device=device)
        wp.launch(
            _volume_factors,
            self.values.size,
            [
                self.part_offsets,
                self.entry_nodes,
                self.parts,
                self.ratios,
                k.jt,
                k.jw,
                self.force,
                self.moment,
                self.values,
            ],
            device=device,
        )

    def buffers(self):
        """Every array the products read or write."""
        return (
            self.nodes,
            self.entry_averages,
            self.entry_rows,
            self.node_offsets,
            self.values,
            self.terms,
            self.rows,
            *self.sums.buffers(),
        )

    def add(self, x, scale, out, absolute, active, products, error, code):
        """Add the joint rows' products with the free vertices, whose sums ``products`` holds, and then the joint
        columns to ``products`` for the free rows."""
        wp.launch(
            _joint_row_terms,
            self.values.size,
            [self.entry_averages, self.values, products, absolute, active, self.terms],
            device=self.device,
        )
        self.sums.reduce(self.terms)
        wp.launch(
            _add_joint_products,
            self.rows.size,
            [self.rows, self.sums.result, scale, active, out, error, code],
            device=self.device,
        )
        wp.launch(
            _add_joint_parts,
            self.nodes.size,
            [
                self.node_offsets,
                self.nodes,
                self.entry_rows,
                self.values,
                absolute,
                x,
                scale,
                active,
                products,
            ],
            device=self.device,
        )


@wp.kernel
def _contact_wrench_terms(particles: wp.array[int], levers: wp.array[Any], force: wp.array[Any], out: wp.array2d[Any]):
    a = wp.tid()
    f = force[particles[a]]
    m = wp.cross(levers[a], f)
    for i in range(3):
        out[i, a] = f[i]
        out[i + 3, a] = m[i]


@wp.kernel
def _publish_wrench(wrenches: wp.array2d[Any], contact: wp.array2d[Any], out: wp.array[Any]):
    g = wp.tid()
    value = type(out[0])(wrenches.dtype(0.0))
    for i in range(6):
        value[i] = contact[g, i] - wrenches[g, i]
    out[g] = value


class TetAttachment:
    """Bonded vertices of one solver: positions, joint residual, tangent and link wrenches.

    Every device array is an attribute of this object or of its two reductions, which join the tet producer's owners
    so that the problem's graphs bind them."""

    second_order = True
    """Whether tangents hold the bonded forces' second-order term (off only for comparisons)."""

    def __init__(
        self,
        model,
        bonds,
        actors,
        articulations,
        kinematics,
        *,
        mapping,
        first_row,
        mass_mode,
        dtype,
        volume_operator=None,
        mimic=None,
    ):
        """``kinematics`` is an FP64 tree at the Model's joint coordinates, read once for the offsets. ``mapping`` is
        the free vertex of each particle (-1 without one) and ``first_row`` the first tet row. A ``volume_operator``
        (``tet_volume``) gets the joint columns of its averages, ``mimic`` followers folded."""
        self.model, self.bonds, self.dtype = model, bonds, dtype
        self.device = device = model.device
        vector, matrix = (wp.vec3d, wp.mat33d) if dtype == wp.float64 else (wp.vec3, wp.mat33)
        self.numpy_dtype = np.float64 if dtype == wp.float64 else np.float32
        support = articulation_support(model, articulations)
        packed = np.asarray([support[int(b)][0] for b in bonds.bodies], dtype=np.int32)
        columns = [support[int(b)][1] for b in bonds.bodies]
        groups, count = bonds.groups, len(bonds.particles)
        # Offsets of every vertex of the bonded tets, free ones too: they place whole tets with their links.
        members = {actor.source_index: actor.particle_indices for actor in actors.actors if actor.kind == "tet"}
        members = [np.asarray(members[int(t)], dtype=np.int64) for t in bonds.tets]
        self.member_ids = np.concatenate(members)
        self.member_groups = np.repeat(np.arange(len(members)), [len(ids) for ids in members])
        self.packed_bodies = packed
        rest = model.particle_q.numpy().astype(np.float64)
        com, rotation = kinematics.com.numpy(), kinematics.rotations.numpy()
        body = packed[self.member_groups]
        self.member_offsets = np.einsum("nji,nj->ni", rotation[body], rest[self.member_ids] - com[body])
        place = {int(p): i for i, p in enumerate(self.member_ids)}
        self.offsets_host = self.member_offsets[[place[int(p)] for p in bonds.particles]]
        self.identity = np.column_stack((bonds.bodies[groups], bonds.particles, self.offsets_host))

        def array(values, kind=int):
            return wp.array(values, dtype=kind, device=device)

        self.particles = array(bonds.particles)
        self.bodies = array(packed[groups])
        self.offsets = array(self.offsets_host, vector)
        self.levers = wp.zeros(count, dtype=vector, device=device)
        free = mapping[self.member_ids] >= 0
        self.followers = array(self.member_ids[free].astype(np.int32))
        self.follower_bodies = array(body[free])
        self.base = wp.zeros(model.particle_count, dtype=vector, device=device)
        self.deviation = wp.zeros(1, dtype=dtype, device=device)
        # Joint rows, each with its bonded tets in a fixed order.
        users = {}
        for g, own in enumerate(columns):
            for row, entry in own:
                users.setdefault(row, []).append((g, entry))
        self.rows_host = np.asarray(sorted(users), dtype=np.int32)
        flat = [item for row in self.rows_host.tolist() for item in users[row]]
        self.rows = array(self.rows_host)
        self.row_offsets = array(np.r_[0, np.cumsum([len(users[r]) for r in self.rows_host.tolist()], dtype=np.int64)])
        self.row_groups = array([g for g, _ in flat])
        self.row_entries = array([entry for _, entry in flat])
        self.wrench_terms = wp.zeros((WRENCH_METRICS, count), dtype=dtype, device=device)
        self.wrenches = SegmentedReduction(
            count,
            [np.arange(a, b) for a, b in zip(bonds.starts[:-1], bonds.starts[1:], strict=True)],
            WRENCH_METRICS,
            dtype=dtype,
            device=device,
        )
        self.contact_terms = wp.zeros((6, count), dtype=dtype, device=device)
        self.contact_wrenches = SegmentedReduction(
            count,
            [np.arange(a, b) for a, b in zip(bonds.starts[:-1], bonds.starts[1:], strict=True)],
            6,
            dtype=dtype,
            device=device,
        )
        # Elements next to the bond and their free neighbors.
        indices = model.tet_indices.numpy()
        slots = np.full(model.particle_count, -1, dtype=np.int32)
        slots[bonds.particles] = np.arange(count)
        self.slots = array(slots)
        bonded = slots[indices] >= 0
        elements = np.flatnonzero(bonded.any(axis=1))
        element_groups = groups[slots[indices[elements]].max(axis=1)]
        self.elements = array(elements.astype(np.int32))
        self.lumped = mass_mode == "lumped"
        extra = groups if self.lumped else np.empty(0, dtype=np.int64)
        self.volume = None
        if volume_operator is not None:
            self.volume = BondedVolume(volume_operator, bonds, slots, columns, mimic)
            volume_operator.bind(self.volume)
        self.volume_terms = len(elements) + len(extra)
        terms = np.r_[element_groups, extra, [] if self.volume is None else self.volume.groups].astype(np.int64)
        self.stiffness_terms = wp.zeros((STIFFNESS_METRICS, len(terms)), dtype=dtype, device=device)
        self.stiffness = SegmentedReduction(
            len(terms),
            [np.flatnonzero(terms == g) for g in range(len(bonds.tets))],
            STIFFNESS_METRICS,
            dtype=dtype,
            device=device,
        )
        couplings = {}
        for tet, g in zip(elements.tolist(), element_groups.tolist(), strict=True):
            for b, neighbor in enumerate(indices[tet].tolist()):
                if mapping[neighbor] >= 0:
                    own = couplings.setdefault((g, int(mapping[neighbor])), [])
                    own += [(tet, a, b) for a in range(4) if bonded[tet, a]]
        keys = sorted(couplings)
        self.coupling_offsets = array(np.r_[0, np.cumsum([len(couplings[k]) for k in keys], dtype=np.int64)])
        self.contributions = array(
            np.asarray([c for k in keys for c in couplings[k]], dtype=np.int32).reshape(-1, 3), wp.vec3i
        )
        self.coupling_force = wp.zeros(len(keys), dtype=matrix, device=device)
        self.coupling_moment = wp.zeros(len(keys), dtype=matrix, device=device)
        # Triplets: joint-vertex and vertex-joint, joint-joint stiffness, joint-joint second-order term.
        cross = [(c, row, entry, first_row + 3 * j) for c, (g, j) in enumerate(keys) for row, entry in columns[g]]
        self.cross_columns = array([item[0] for item in cross])
        self.cross_entries = array([item[2] for item in cross])
        order = rotation_groups(model)
        turn = {}
        for actor in articulations:
            for i, dof in enumerate(actor.dof_indices):
                turn[actor.dof_start + i] = int(order[dof])
        pairs, joint_rows, joint_columns = [], [], []
        for g, own in enumerate(columns):
            for i, (row, entry) in enumerate(own):
                for j, (column, other) in enumerate(own):
                    first, second = (entry, other) if i <= j else (other, entry)
                    pairs.append((g, first, second, int(i != j and turn[row] == turn[column])))
                    joint_rows.append(row)
                    joint_columns.append(column)
        self.pairs = array(np.asarray(pairs, dtype=np.int32).reshape(-1, 4), wp.vec4i)
        self.curvature = wp.zeros(len(pairs), dtype=dtype, device=device)
        self.keep_curvature = wp.ones(1, dtype=int, device=device)
        rows = np.asarray([item[1] for item in cross], dtype=np.int64)[:, None] + np.zeros(3, dtype=np.int64)
        cols = np.asarray([item[3] for item in cross], dtype=np.int64)[:, None] + np.arange(3)
        self.triplet_rows = np.r_[np.hstack((rows, cols)).ravel(), joint_rows, joint_rows].astype(np.int32)
        self.triplet_columns = np.r_[np.hstack((cols, rows)).ravel(), joint_columns, joint_columns].astype(np.int32)
        self.triplet_offset = 0
        """First global triplet slot of this pattern, set by the solver."""

    # Positions -----------------------------------------------------------------------------------------------------

    def place(self, solver, state):
        """Put the bonded vertices where the state's joint increments take their links."""
        k, obj = solver._kinematics, solver._objective
        roots = solver._root_steps(state) if k.floating_count else None
        k.evaluate_step(k.gather_q(state), solver._joint_step(state), obj.rn, obj.axes_n, roots)
        wp.launch(
            _place,
            self.particles.size,
            [
                self.particles,
                self.bodies,
                self.offsets,
                obj.rn,
                k.com_steps,
                k.rotation_steps,
                solver._original.particle_q,
                solver._problem.dt,
                state.particle_q,
                state.particle_qd,
                solver._displacement(state),
            ],
            device=self.device,
        )

    def predict(self, solver, state, *, relative, rejected=None):
        """Place the bonded vertices of the step's first iterate and let the rest of their tets follow the link.

        ``relative`` keeps the free vertices' step-start velocity relative to the link. With ``rejected`` the step is
        shortened toward the rigid one until no element inverts."""
        k, obj, device = solver._kinematics, solver._objective, self.device
        displacement, tet = solver._displacement(state), solver._tet
        self.place(solver, state)
        wp.launch(_seed_base, self.base.size, [displacement, tet.mapping, self.base], device=device)
        wp.launch(
            _follow,
            self.followers.size,
            [
                self.followers,
                self.follower_bodies,
                solver._original.particle_q,
                solver._original.particle_qd,
                obj.tn,
                obj.step_t,
                obj.step_r,
                k.com_steps,
                k.rotation_steps,
                int(relative),
                solver._problem.dt,
                self.base,
                state.particle_q,
                state.particle_qd,
                displacement,
            ],
            device=device,
        )
        if rejected is None:
            return
        rejected.zero_()
        wp.launch(
            _reject_seeds,
            self.model.tet_count,
            [
                solver._original.particle_q,
                displacement,
                self.base,
                self.model.tet_indices,
                self.model.tet_poses,
                self.dtype(solver._guard),
                rejected,
            ],
            device=device,
        )
        wp.launch(
            _limit_seeds,
            self.base.size,
            [
                solver._original.particle_q,
                self.base,
                tet.mapping,
                solver._problem.dt,
                rejected,
                state.particle_q,
                state.particle_qd,
                displacement,
            ],
            device=device,
        )

    def publish(self, solver, state):
        """Rewrite the bonded positions from the published link poses, so that no error adds up over steps."""
        k = solver._kinematics
        self.deviation.zero_()
        wp.launch(
            _settle,
            self.particles.size,
            [self.particles, self.bodies, self.offsets, k.com, k.rotations, state.particle_q, self.deviation],
            device=self.device,
        )

    # Residual ------------------------------------------------------------------------------------------------------

    def evaluate(self, solver, residual):
        """Add the bonded vertices' forces to the joint rows; the tet and the articulation are evaluated already."""
        k, tet = solver._kinematics, solver._tet
        wp.launch(
            _wrench_terms,
            self.particles.size,
            [
                self.bodies,
                self.offsets,
                k.rotations,
                tet.bonded_residual,
                tet.bonded_absolute,
                self.levers,
                self.wrench_terms,
            ],
            device=self.device,
        )
        self.wrenches.reduce(self.wrench_terms)
        self._add_rows(k, False, residual)

    def magnitude(self, solver, out):
        """Add the summed magnitudes behind :meth:`evaluate`."""
        self._add_rows(solver._kinematics, True, out)

    def _add_rows(self, k, magnitude, out):
        wp.launch(
            _add_joint_rows,
            self.rows.size,
            [
                self.rows,
                self.row_offsets,
                self.row_groups,
                self.row_entries,
                k.jt,
                k.jw,
                self.wrenches.result,
                magnitude,
                out,
            ],
            device=self.device,
        )

    # Tangent -------------------------------------------------------------------------------------------------------

    def set_projection(self, project):
        """Drop the second-order term from the next assembly when it projects (host side, outside graphs)."""
        self.keep_curvature.fill_(int(self.second_order and not project))

    def has_curvature(self):
        """Whether the last assembly held a nonzero second-order term, so that dropping it changes the tangent."""
        return bool(np.any(self.curvature.numpy()))

    def assemble(self, solver, values):
        """Write this pattern's triplets from the last evaluation and the element blocks just assembled."""
        k, device, workspace, physics = solver._kinematics, self.device, solver._tet_assembly, solver._tet.physics
        inverse, consistent = solver._problem.inv_dt_sq, not self.lumped
        nodal = workspace.smith_nodal.view(self.dtype).reshape((self.model.tet_count, 12, 12))
        element = [self.slots, self.levers, nodal, workspace.smith_valid, physics.coefficients, consistent, inverse]
        wp.launch(
            _element_stiffness,
            self.elements.size,
            [self.elements, physics.indices, *element, self.stiffness_terms],
            device=device,
        )
        if self.lumped:
            wp.launch(
                _mass_stiffness,
                self.particles.size,
                [self.particles, self.levers, physics.mass, inverse, self.elements.size, self.stiffness_terms],
                device=device,
            )
        if self.volume is not None:
            self.volume.prepare(k, self.levers, self.volume_terms, self.stiffness_terms)
        self.stiffness.reduce(self.stiffness_terms)
        wp.launch(
            _coupling_blocks,
            self.coupling_force.size,
            [
                self.coupling_offsets,
                self.contributions,
                physics.indices,
                *element,
                self.coupling_force,
                self.coupling_moment,
            ],
            device=device,
        )
        offset = self.triplet_offset
        wp.launch(
            _scatter_coupling,
            (self.cross_columns.size, 3),
            [
                self.cross_columns,
                self.cross_entries,
                k.jt,
                k.jw,
                self.coupling_force,
                self.coupling_moment,
                offset,
                values,
            ],
            device=device,
        )
        offset += 6 * self.cross_columns.size
        wp.launch(
            _scatter_joint_stiffness,
            self.pairs.size,
            [self.pairs, k.jt, k.jw, self.stiffness.result, offset, values],
            device=device,
        )
        offset += self.pairs.size
        wp.launch(
            _scatter_curvature,
            self.pairs.size,
            [self.pairs, k.jt, k.jw, self.wrenches.result, self.keep_curvature, offset, self.curvature, values],
            device=device,
        )

    def publish_wrench(self, contact_force, out):
        """Write the wrench each bonded tet applies to its link: the last evaluation and the ``contact_force`` on
        the bonded vertices."""
        inputs = [self.particles, self.levers, contact_force, self.contact_terms]
        wp.launch(_contact_wrench_terms, self.particles.size, inputs, device=self.device)
        self.contact_wrenches.reduce(self.contact_terms)
        inputs = [self.wrenches.result, self.contact_wrenches.result, out]
        wp.launch(_publish_wrench, out.size, inputs, device=self.device)

    # Initial states (host) -----------------------------------------------------------------------------------------

    def _motion(self, motion, groups, offsets):
        """World positions, velocities and levers of link-fixed offsets under the packed link ``motion``."""
        com, rotation, v, omega, sym = (values[self.packed_bodies[groups]] for values in motion)
        lever = np.einsum("nij,nj->ni", rotation, offsets)
        return com + lever, v + np.cross(omega, lever) + np.einsum("nij,nj->ni", sym, lever), lever

    def placed(self, motion):
        """Particle ids, positions and velocities of the bonded tets moved rigidly with their links."""
        position, velocity, _ = self._motion(motion, self.member_groups, self.member_offsets)
        return self.member_ids, position, velocity

    def settle_initial(self, motion, speeds, position, velocity, dt):
        """Check the bonded vertices of an initial state against their links and write their exact motion.

        ``position`` and ``velocity`` are changed in place at the bonded particles only. A velocity may differ by the
        link's change of velocity within one step: a step publishes the chord velocity of its own increments."""
        ids, groups = self.bonds.particles, self.bonds.groups
        x, v, lever = self._motion(motion, groups, self.offsets_host)
        eps = PLACEMENT_ULPS * float(np.finfo(np.float32).eps)
        speed, spin = (values[self.packed_bodies[groups]] for values in speeds)
        reach = np.linalg.norm(lever, axis=1)
        rate = speed + spin * reach
        for name, unit, actual, expected, limit in (
            ("position", "m", position, x, eps * (np.linalg.norm(x, axis=1) + 2 * reach)),
            ("velocity", "m/s", velocity, v, dt * spin * rate + eps * rate),
        ):
            error = np.linalg.norm(actual[ids] - expected, axis=1)
            bad = np.flatnonzero(~(error <= limit))
            if bad.size:
                worst = bad[np.argmax(np.where(np.isfinite(error[bad]), error[bad], np.inf))]
                link = _named(self.model.body_label, int(self.bonds.bodies[groups[worst]]))
                raise ValueError(
                    f"tet_attachment: particle {int(ids[worst])} has {name} {error[worst]:.6g} {unit} away from its "
                    f"place on body {link} (limit {limit[worst]:.3g} {unit}; {bad.size} of {len(ids)} bonded "
                    "vertices are off); a bonded tet must start with its link, see place_attached_tets(state, dt=dt)"
                )
        position[ids], velocity[ids] = x, v


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, matrix, spatial in (
        (wp.float32, wp.vec3f, wp.mat33f, wp.spatial_vectorf),
        (wp.float64, wp.vec3d, wp.mat33d, wp.spatial_vectord),
    ):
        scalars, vectors, matrices = wp.array[dtype], wp.array[vector], wp.array[matrix]
        scalars2d, vectors2d, scalars3d = wp.array2d[dtype], wp.array2d[vector], wp.array3d[dtype]
        jacobians = {"jt": vectors2d, "jw": vectors2d}
        step = {"dt": scalars, "position": vectors, "velocity": vectors, "displacement": vectors}
        motion = {"com_steps": vectors, "rotation_steps": matrices}
        wp.overload(_place, {"offsets": vectors, "rn": matrices, "xn": vectors} | motion | step)
        wp.overload(
            _follow,
            {"xn": vectors, "vn": vectors, "tn": vectors, "step_t": vectors, "step_r": matrices, "base": vectors}
            | motion
            | step,
        )
        wrench = {"force": vectors, "moment": vectors}
        wp.overload(_volume_wrenches, {"root": scalars, "levers": vectors, "gradients": vectors} | wrench)
        wp.overload(_volume_stiffness, wrench | {"terms": scalars2d})
        wp.overload(_volume_factors, {"ratios": scalars, "values": scalars} | jacobians | wrench)
        wp.overload(_joint_row_terms, {"values": scalars, "products": scalars, "terms": scalars2d})
        wp.overload(_add_joint_parts, dict.fromkeys(("values", "x", "scale", "products"), scalars))
        wp.overload(_add_joint_products, {"sums": scalars2d, "scale": scalars, "out": scalars})
        wp.overload(_seed_base, {"displacement": vectors, "base": vectors})
        wp.overload(_reject_seeds, {"xn": vectors, "displacement": vectors, "base": vectors, "guard": dtype})
        wp.overload(_limit_seeds, {"xn": vectors, "base": vectors} | step)
        wp.overload(
            _settle,
            {"offsets": vectors, "com": vectors, "rotations": matrices, "position": vectors, "deviation": scalars},
        )
        wp.overload(
            _wrench_terms,
            {"offsets": vectors, "rotations": matrices, "gradient": vectors, "absolute": vectors}
            | {"levers": vectors, "terms": scalars2d},
        )
        wp.overload(_add_joint_rows, {"wrenches": scalars2d, "out": scalars} | jacobians)
        # The tangent's step parameter is a one-element device array, see ``scalar_value``.
        element = {"levers": vectors, "nodal": scalars3d, "inv_dt_sq_arg": scalars}
        wp.overload(_element_stiffness, element | {"terms": scalars2d})
        wp.overload(_mass_stiffness, {"levers": vectors, "inv_dt_sq_arg": scalars, "terms": scalars2d})
        wp.overload(_coupling_blocks, element | {"force": matrices, "moment": matrices})
        wp.overload(_scatter_coupling, {"force": matrices, "moment": matrices, "values": scalars} | jacobians)
        wp.overload(_scatter_joint_stiffness, {"stiffness": scalars2d, "values": scalars} | jacobians)
        wp.overload(_scatter_curvature, {"wrenches": scalars2d, "curvature": scalars, "values": scalars} | jacobians)
        wp.overload(_contact_wrench_terms, {"levers": vectors, "force": vectors, "out": scalars2d})
        wp.overload(_publish_wrench, {"wrenches": scalars2d, "contact": scalars2d, "out": wp.array[spatial]})


_declare_overloads()
