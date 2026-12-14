# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Build and solve grouped sharp-box orientation constraints in native precision."""

from typing import Any

import warp as wp

from ...geometry import GeoType
from .contact import ContactStatus, _geometry_type
from .contact_batch import _batch_types
from .contact_pool import _pool_types
from .rigid_pose import _advance_rotation, _rotation_step

wp.set_module_options({"enable_backward": False})


@wp.struct
class Pair:
    source: int
    target: int
    normal: int
    face: int
    key: int
    i: int
    j: int


@wp.func
def _axis(v: Any):
    code = int(0)
    for i in range(3):
        if v[i] != type(v[0])(0):
            if code != 0 or wp.abs(v[i]) != type(v[0])(1):
                return 0
            code = i + 1
            if v[i] < type(v[0])(0):
                code = -code
    return code


@wp.func
def _matches(pair: Pair, source: int, target: int, normal: int, face: int):
    return pair.source == source and pair.target == target and pair.normal == normal and pair.face == face


@wp.kernel
def detect(
    flags: wp.array[int],
    samples: Any,
    geo: Any,
    candidates: Any,
    types: wp.array[int],
    bodies: wp.array[int],
    support: Any,
    pairs: wp.array[Pair],
    found: wp.array[int],
    active: int,
):
    # Only failed chunks enter the scan. Spatial chunks and their rows are in stable key order.
    if flags[0] != ContactStatus.INVALID_GEOMETRY or flags[2] != 1 << ContactStatus.INVALID_GEOMETRY:
        return
    # The law can stop other GPU threads once a violation is reported. Check
    # the reported identity, but collect every conflict in the queried geometry.
    if flags[1] < 0 or flags[1] >= candidates.count[0]:
        found[1] = 1
        return
    if found[2] == 0:
        # Zero is the unreported sentinel. The first hit can be an existing group.
        found[2] = 1 + int(candidates.identities[flags[1]])
    reported = bool(False)
    for k in range(candidates.count[0]):
        gradient = geo.gradient[k]
        if geo.distance[k] >= samples.gaps[k]:
            continue
        if wp.length(gradient) == type(gradient[0])(0) or geo.uncertified[k] != 0:
            found[1] = 1
            return
        if wp.dot(geo.soft_normal[k], gradient) <= type(gradient[0])(0):
            continue
        if k == flags[1]:
            reported = True
        src = samples.sources[k]
        tgt = samples.targets[k]
        if src < 0 or tgt < 0 or types[src] != GeoType.BOX or types[tgt] != GeoType.BOX:
            found[1] = 1
            return
        a = bodies[src]
        b = bodies[tgt]
        normal = _axis(samples.normals[k])
        face = _axis(gradient)
        if (
            a < 0
            or b < 0
            or a == b
            or support.kinds[a] != 1
            or support.kinds[b] != 1
            or normal == 0
            or face == 0
            or samples.area[k] <= samples.area.dtype(0)
            or wp.length(wp.cross(geo.soft_normal[k], gradient)) == type(gradient[0])(0)
        ):
            found[1] = 1
            return
        n = active + found[0]
        duplicate = bool(False)
        for j in range(n):
            if _matches(pairs[j], src, tgt, normal, face):
                duplicate = True
                break
        if not duplicate:
            if n == pairs.shape[0]:
                found[1] = 1
                return
            pair = Pair()
            pair.source = src
            pair.target = tgt
            pair.normal = normal
            pair.face = face
            pair.key = int(candidates.identities[k])
            pair.i = support.indices[a]
            pair.j = support.indices[b]
            pairs[n] = pair
            found[0] = found[0] + 1
    if not reported:
        found[1] = 1


@wp.kernel
def apply(
    samples: Any,
    geo: Any,
    candidates: Any,
    pairs: wp.array[Pair],
    weights: wp.array[Any],
    n: int,
    member: wp.array[int],
    keys: wp.array[int],
    tags: wp.array[int],
    status: wp.array[int],
):
    k = wp.tid()
    if k >= candidates.count[0]:
        return
    key = int(candidates.identities[k])
    member[key] = -1
    if geo.distance[k] >= samples.gaps[k] or geo.uncertified[k] != 0:
        return
    normal = _axis(samples.normals[k])
    face = _axis(geo.gradient[k])
    for g in range(n):
        if _matches(pairs[g], samples.sources[k], samples.targets[k], normal, face):
            # _load_contact_chunk restores the nominal area on every evaluation.
            index = g + 0
            if keys.shape[0] > 0:
                # A point mode must match the same sample and directed face on every re-query.
                # IDs are sorted and unique across the contact chunks.
                index = wp.lower_bound(keys, key)
                if index == keys.shape[0]:
                    wp.atomic_or(status, 1, 1)
                    return
                if keys[index] != key or tags[index] != g:
                    wp.atomic_or(status, 1, 1)
                    return
                wp.atomic_add(status, 0, 1)
            samples.area[k] = samples.area[k] * weights[index]
            member[key] = g
            return


@wp.kernel
def gather(
    pairs: wp.array[Pair],
    geo: Any,
    out: Any,
    weights: wp.array[Any],
    member: wp.array[int],
    members: wp.array[int],
    axes: wp.array[Any],
    dots: wp.array[Any],
    columns: wp.array2d[Any],
    flags: wp.array[int],
    group_columns: bool,
):
    # Each group owns a disjoint column. Sum the distinct arms, not just the forces.
    g = wp.tid()
    for k in range(out.count[0]):
        if member[int(out.identities[k])] != g:
            continue
        pair = pairs[g]
        pair.key = int(out.identities[k])
        pairs[g] = pair
        members[g] = members[g] + 1
        normal = geo.soft_normal[k]
        gradient = geo.gradient[k]
        dots[g] = wp.dot(normal, gradient)
        axes[g] = geo.rotation[k] * wp.cross(normal, gradient)
        if group_columns and flags[0] == 0:
            for j in range(out.support_counts[k]):
                columns[g, out.columns[k, j]] = columns[g, out.columns[k, j]] + (out.residual[k, j] / weights[g])


@wp.func
def _angular(rows: wp.array2d[int], body: int, d: wp.array[Any]):
    return wp.vector(d[rows[body, 3]], d[rows[body, 4]], d[rows[body, 5]])


@wp.func
def _product(pair: Pair, rows: wp.array2d[int], axis: Any, d: wp.array[Any]):
    return wp.dot(axis, _angular(rows, pair.i, d) - _angular(rows, pair.j, d))


@wp.func
def _alignment(pair: Pair, qi: Any, qj: Any, transforms: wp.array[Any]):
    q = qi * wp.transform_get_rotation(transforms[pair.source])
    frame = wp.quat_to_matrix(qj * wp.transform_get_rotation(transforms[pair.target]))
    normal = wp.vector(type(q[0])(0.0), length=3)
    gradient = wp.vector(type(q[0])(0.0), length=3)
    normal[wp.abs(pair.normal) - 1] = type(q[0])(1 if pair.normal > 0 else -1)
    gradient[wp.abs(pair.face) - 1] = type(q[0])(1 if pair.face > 0 else -1)
    if wp.abs(q[3]) == type(q[0])(1):
        normal = normal + _rotation_step(q) * normal
    else:
        normal = wp.quat_rotate(q, normal)
    local = wp.transpose(frame) * normal / wp.length(normal)
    return wp.dot(local, gradient), frame * wp.cross(local, gradient)


@wp.func_native("""
#ifdef __CUDA_ARCH__
    return nextafterf(x, toward);
#else
    return __builtin_nextafterf(x, toward);
#endif
""")
def _adjacent(x: wp.float32, toward: wp.float32) -> wp.float32: ...


@wp.func_native("""
#ifdef __CUDA_ARCH__
    return nextafter(x, toward);
#else
    return __builtin_nextafter(x, toward);
#endif
""")
def _adjacent(x: wp.float64, toward: wp.float64) -> wp.float64: ...


# Verification checks the center and both neighbors of six stored vector components.
PROBES = wp.constant(1 + 2 * 6)
# On each body sweep component changes in {-1, 0, 1} at successive binary scales.
CHANGES = wp.constant(3**3 - 1)
VARIANTS = wp.constant(1 + 4 * 2 * CHANGES)


@wp.kernel
def neighbors(
    pairs: wp.array[Pair],
    samples: Any,
    bodies: wp.array[int],
    local: wp.array[Any],
    transforms: wp.array[Any],
    scales: wp.array[Any],
    com: wp.array[Any],
    rotations: wp.array[Any],
    origins: wp.array[Any],
    offsets: wp.array[Any],
    frames: wp.array[Any],
    sizes: wp.array[Any],
    orientations: wp.array[Any],
    points: wp.array[Any],
    normals: wp.array[Any],
    width: int,
    rows: wp.array2d[int],
    start: wp.array[Any],
    steps: wp.array[Any],
    d: wp.array[Any],
    proposals: wp.array[Any],
    choices: wp.array2d[Any],
):
    k = wp.tid()
    pair = pairs[k / width]
    probe = k % width - 1
    points[k] = samples.points[pair.key]
    normals[k] = samples.normals[pair.key]
    for part in range(2):
        idx = 2 * k + part
        shape = pair.source if part == 0 else pair.target
        body = pair.i if part == 0 else pair.j
        q = rotations[body]
        if width == VARIANTS:
            # Offset the rotation step by 1, 2, 4 or 8 ulps. Store the
            # actual direction, so the posterior and the candidate use the same move.
            dr = _angular(rows, body, d)
            step, q = _advance_rotation(steps[body], start[body], dr)
            if probe >= 0 and probe % 2 == part:
                code = (probe / 2) % CHANGES + 1
                # The vector part of the incremental quaternion uses the half angle.
                radius = d.dtype(2 << (probe / (2 * CHANGES)))
                for j in range(3):
                    if code % 3 != 0:
                        to = d.dtype(6 - 4 * (code % 3))
                        dr[j] += radius * (_adjacent(step[j], to) - step[j])
                    code = code / 3
                _new, q = _advance_rotation(steps[body], start[body], dr)
            proposals[idx] = dr
        elif width != PROBES:
            # One proposal for the supporting body and one for each distinct target.
            row = choices.shape[0] - 1
            if part == 1:
                row = k / width
                for j in range(row):
                    if pairs[j].j == body:
                        row = j
                        break
            _tmp, q = _advance_rotation(steps[body], start[body], choices[row, (k % width) / PROBES])
        if width != VARIANTS and k % PROBES > 0 and ((k % PROBES) - 1) / 6 == part:
            probe = k % PROBES - 1
            axis = (probe / 2) % 3
            q[axis] = _adjacent(q[axis], type(q[0])(2 - 4 * (probe % 2)))
        orientations[idx] = q
        origins[idx] = com[body]
        offsets[idx] = local[bodies[shape]]
        frames[idx] = transforms[shape]
        sizes[idx] = scales[shape]


@wp.kernel
def closest(
    pairs: wp.array[Pair],
    n: int,
    trial: wp.array[Any],
    geo: Any,
    proposals: wp.array[Any],
    rows: wp.array2d[int],
    d: wp.array[Any],
):
    # Choose both rotations together for every face pair involving the same bodies.
    # This only proposes a trial. The full contact law and actual linear posterior qualify it.
    for g in range(n):
        pair = pairs[g]
        if trial[g] == d.dtype(1):
            continue
        first = bool(True)
        for i in range(g):
            if pairs[i].i == pair.i and pairs[i].j == pair.j and trial[i] < d.dtype(1):
                first = False
        if not first:
            continue
        best = d.dtype(2)
        slot = int(-1)
        for t in range(VARIANTS):
            error = d.dtype(0)
            for i in range(g, n):
                other = pairs[i]
                if other.i == pair.i and other.j == pair.j and trial[i] < d.dtype(1):
                    local = geo.soft_normal[i * VARIANTS + t]
                    value = local[wp.abs(other.face) - 1] * d.dtype(1 if other.face > 0 else -1)
                    if value > d.dtype(0):
                        error = d.dtype(2)
                        break
                    error = wp.max(error, -value)
            if error < best:
                best = error
                slot = t
        if slot >= 0:
            for j in range(3):
                a = 2 * (g * VARIANTS + slot)
                d[rows[pair.i, j + 3]] = proposals[a][j]
                d[rows[pair.j, j + 3]] = proposals[a + 1][j]


@wp.kernel
def bracket(
    pairs: wp.array[Pair],
    gaps: wp.array[Any],
    dots: wp.array[Any],
    geo: Any,
    flags: wp.array[int],
    witness: wp.array[Any],
):
    # A fused dot can jump across zero. Require a strictly positive neighbor on
    # the same loaded face and a bit-identical center from the real query.
    g = wp.tid()
    witness[g] = dots.dtype(-1)
    if flags[0] != 0 or dots[g] > dots.dtype(0):
        return
    pair = pairs[g]
    for j in range(PROBES):
        k = PROBES * g + j
        gradient = geo.gradient[k]
        same = geo.distance[k] < gaps[pair.key] and _axis(gradient) == pair.face and geo.uncertified[k] == 0
        value = wp.dot(geo.soft_normal[k], gradient)
        if j == 0:
            if not same or value != dots[g]:
                return
            witness[g] = dots.dtype(0)
            if value == dots.dtype(0):
                return
        if same and value > dots.dtype(0):
            witness[g] = value
            return


@wp.kernel
def assess(
    residual: wp.array[Any],
    physical: wp.array[Any],
    scale: wp.array[Any],
    members: wp.array[int],
    dots: wp.array[Any],
    weights: wp.array[Any],
    n: int,
    packet: wp.array[Any],
    witness: wp.array[Any],
):
    peak = residual.dtype(0)
    bound = physical[0] * scale[0]
    for k in range(residual.shape[0]):
        peak = wp.max(peak, wp.abs(residual[k]) / physical[k])
        bound = wp.min(bound, physical[k] * scale[k])
    ready = int(0)
    legal = int(1)
    for g in range(n):
        if members[g] != 0:
            ready = 1
        if not (weights[g] > weights.dtype(0) and weights[g] <= weights.dtype(1)) or dots[g] > dots.dtype(0):
            legal = 0
        if weights[g] < weights.dtype(1) and (
            members[g] == 0 or witness[g] < dots.dtype(0) or (dots[g] != dots.dtype(0) and witness[g] == dots.dtype(0))
        ):
            legal = 0
    packet[0] = peak
    packet[1] = bound
    packet[2] = packet.dtype(ready)
    packet[3] = packet.dtype(legal)


@wp.kernel
def norms(columns: wp.array2d[Any], scale: wp.array[Any], norms: wp.array[Any]):
    g = wp.tid()
    value = scale.dtype(0)
    for k in range(scale.shape[0]):
        v = scale[k] * columns[g, k]
        value += v * v
    norms[g] = wp.sqrt(value)


@wp.kernel
def set_rhs(rhs: wp.array[Any], col: wp.array[Any], scale: wp.array[Any]):
    i = wp.tid()
    rhs[i] = -col[i] * scale[i]


@wp.func
def _eliminate(mat: wp.array2d[Any], target: wp.array[Any], n: int, threshold: Any):
    for k in range(n):
        p = k + 0
        for i in range(k + 1, n):
            if wp.abs(mat[i, k]) > wp.abs(mat[p, k]):
                p = i
        if not wp.isfinite(mat[p, k]) or wp.abs(mat[p, k]) <= threshold:
            return False
        if p != k:
            for j in range(k, n + 1):
                value = mat[p, j]
                mat[p, j] = mat[k, j]
                mat[k, j] = value
        for i in range(k + 1, n):
            factor = mat[i, k] / mat[k, k]
            for j in range(k + 1, n + 1):
                mat[i, j] = mat[i, j] - (factor * mat[k, j])
    for k in range(n):
        i = n - k - 1
        value = mat[i, n]
        for j in range(i + 1, n):
            value -= mat[i, j] * target[j]
        target[i] = value / mat[i, i]
        if not wp.isfinite(target[i]):
            return False
    return True


@wp.kernel
def reduce_system(
    rows: wp.array2d[int],
    pairs: wp.array[Pair],
    axes: wp.array[Any],
    dots: wp.array[Any],
    members: wp.array[int],
    weights: wp.array[Any],
    base: wp.array[Any],
    response: wp.array2d[Any],
    mat: wp.array2d[Any],
    target: wp.array[Any],
    n: int,
    eps: Any,
    failure: wp.array[int],
    logits: bool,
):
    # H d = -r, H Y = -C. Only the small angular system (A Y) dw = -s - A d is dense.
    constrain = logits
    largest = mat.dtype(0)
    for i in range(n):
        if members[i] == 0:
            # The face is no longer loaded. Its area has no effect on this linearization.
            for j in range(n):
                mat[i, j] = mat.dtype(int(i == j))
            mat[i, n] = mat.dtype(1) - weights[i]
            continue
        for j in range(n):
            entry = _product(pairs[i], rows, axes[i], response[j])
            mat[i, j] = entry
            largest = wp.max(largest, wp.abs(entry))
        mat[i, n] = -dots[i] - _product(pairs[i], rows, axes[i], base)
        if mat[i, n] < mat.dtype(0) or weights[i] < weights.dtype(1):
            constrain = True
    if not constrain:
        for i in range(n):
            target[i] = weights.dtype(1)
        failure[0] = 0
        return
    if not _eliminate(mat, target, n, eps * mat.dtype(n) * largest):
        failure[0] = 1
        return
    for i in range(n):
        proposed = weights[i] + target[i]
        target[i] = proposed if logits else wp.min(weights.dtype(1), proposed)
    failure[0] = 0


@wp.kernel
def equation(
    residual: wp.array[Any],
    columns: wp.array2d[Any],
    weights: wp.array[Any],
    trial: wp.array[Any],
    n: int,
    alpha: Any,
    d: wp.array[Any],
    out: wp.array[Any],
    rhs: wp.array[Any],
    scale: wp.array[Any],
):
    k = wp.tid()
    value = residual[k]
    for i in range(n):
        value += ((trial[i] - weights[i]) / alpha) * columns[i, k]
    out[k] = value
    rhs[k] = -value * scale[k]
    d[k] = d[k] / alpha


@wp.func
def _orientation(
    pair: Pair,
    rows: wp.array2d[int],
    d: wp.array[Any],
    start: wp.array[Any],
    steps: wp.array[Any],
    transforms: wp.array[Any],
):
    # Use the same left increment, shape frames and small rotation formula as the actual query.
    dr = _angular(rows, pair.i, d)
    _a, qi = _advance_rotation(steps[pair.i], start[pair.i], dr)
    _b, qj = _advance_rotation(steps[pair.j], start[pair.j], _angular(rows, pair.j, d))
    return _alignment(pair, qi, qj, transforms)


@wp.kernel
def retract(
    rows: wp.array2d[int],
    start: wp.array[Any],
    steps: wp.array[Any],
    transforms: wp.array[Any],
    pairs: wp.array[Pair],
    weights: wp.array[Any],
    target: wp.array[Any],
    trial: wp.array[Any],
    direction: wp.array[Any],
    d: wp.array[Any],
    response: wp.array2d[Any],
    mat: wp.array2d[Any],
    correction: wp.array[Any],
    n: int,
    alpha: Any,
    seed: bool,
    members: wp.array[int],
    failure: wp.array[int],
    axes: wp.array[Any],
    best: wp.array[Any],
    logits: bool,
):
    # The nonlinear correction follows the solved responses first, preserving H dx + C dw.
    # Only the last angular rounding corrections can leave that subspace. The actual query,
    # force balance and the combined direction posterior still have to pass.
    failure[0] = 1
    for k in range(d.shape[0]):
        d[k] = direction[k] * alpha
    for i in range(n):
        trial[i] = weights[i] + alpha * (target[i] - weights[i])
        if seed:
            s, _axis_i = _orientation(pairs[i], rows, d, start, steps, transforms)
            if s > d.dtype(0):
                trial[i] = d.dtype(0.5)
        if logits:
            if not wp.isfinite(trial[i]):
                return
            continue
        if not wp.isfinite(trial[i]) or trial[i] > d.dtype(1):
            return
        if not seed and (members[i] == 0 or trial[i] <= d.dtype(0)):
            # A nonpositive area cannot be used. Test the full-load branch against the real SDF.
            trial[i] = d.dtype(1)
    best_error = d.dtype(2)
    for it in range(32):
        coupled = not seed and it < 8
        if coupled:
            for k in range(d.shape[0]):
                value0 = alpha * direction[k]
                for j in range(n):
                    value0 += response[j, k] * (trial[j] - weights[j])
                d[k] = value0
        error = d.dtype(0)
        feasible = bool(True)
        for i in range(n):
            if not logits and trial[i] == d.dtype(1):
                for j in range(n):
                    mat[i, j] = d.dtype(int(i == j))
                mat[i, n] = d.dtype(0)
                continue
            value, v = _orientation(pairs[i], rows, d, start, steps, transforms)
            error = wp.max(error, wp.abs(value))
            if value > d.dtype(0):
                feasible = False
            if coupled:
                for j in range(n):
                    mat[i, j] = _product(pairs[i], rows, v, response[j])
            axes[i] = v
            mat[i, n] = -value
        if error == d.dtype(0):
            failure[0] = 0
            return
        if coupled:
            if not _eliminate(mat, correction, n, d.dtype(0)):
                return
            inside = bool(True)
            for j in range(n):
                w = trial[j] + correction[j]
                if w == trial[j] and correction[j] != d.dtype(0):
                    w = _adjacent(w, w + d.dtype(1) if correction[j] > d.dtype(0) else w - d.dtype(1))
                correction[j] = w
                if not logits and (w <= d.dtype(0) or w > d.dtype(1)):
                    inside = False
            if it == 7 and feasible:
                failure[0] = 0
                return
            if inside and it < 7:
                for j in range(n):
                    trial[j] = correction[j]
            continue
        if feasible and error < best_error:
            best_error = error
            for k in range(d.shape[0]):
                best[k] = d[k]
        for i in range(n):
            if not logits and trial[i] == d.dtype(1):
                continue
            pair = pairs[i]
            v = axes[i]
            length2 = wp.dot(v, v)
            if length2 == d.dtype(0):
                return
            change = -mat[i, n] / length2
            if it < 16:
                change *= d.dtype(0.5)
            elif it >= 16 and it < 24:
                # Individual angular columns have different representable steps.
                # Move one at a time when a shared correction rounds away.
                axis = ((it - 16) / 2) % 3
                if wp.abs(v[axis]) < d.dtype(0.25):
                    for j in range(3):
                        if wp.abs(v[j]) > wp.abs(v[axis]):
                            axis = j
                if it % 2 == 0:
                    a = rows[pair.i, 3 + axis]
                    d[a] = d[a] + mat[i, n] / v[axis]
                else:
                    b = rows[pair.j, 3 + axis]
                    d[b] = d[b] - mat[i, n] / v[axis]
                continue
            elif it >= 24:
                # If the symmetric projection rounds outwards, cross to the feasible side.
                change = wp.max(change, d.dtype(0)) * d.dtype(2)
            for j in range(3):
                a = rows[pair.i, j + 3]
                b = rows[pair.j, j + 3]
                if it < 16 or it % 2 == 0:
                    d[a] = d[a] - change * v[j]
                if it < 16 or it % 2 == 1:
                    d[b] = d[b] + change * v[j]
    if best_error < d.dtype(2):
        for k in range(d.shape[0]):
            d[k] = best[k]
    failure[0] = 0


def _declare_overloads():
    # Do not invalidate a recorded contact graph on the first conflict or precision change.
    for dtype, vector, quat, transform in (
        (wp.float32, wp.vec3f, wp.quatf, wp.transformf),
        (wp.float64, wp.vec3d, wp.quatd, wp.transformd),
    ):
        a, v, m = wp.array[dtype], wp.array[vector], wp.array2d[dtype]
        samples, support = _batch_types(dtype)
        candidates, _ = _pool_types(dtype)
        geo = _geometry_type(dtype)
        wp.overload(detect, {"samples": samples, "geo": geo, "candidates": candidates, "support": support})
        wp.overload(apply, {"samples": samples, "geo": geo, "weights": a, "candidates": candidates})
        wp.overload(gather, {"geo": geo, "out": candidates, "weights": a, "axes": v, "dots": a, "columns": m})
        wp.overload(
            neighbors,
            {
                "samples": samples,
                "local": v,
                "transforms": wp.array[transform],
                "scales": v,
                "com": v,
                "rotations": wp.array[quat],
                "origins": v,
                "offsets": v,
                "frames": wp.array[transform],
                "sizes": v,
                "orientations": wp.array[quat],
                "points": v,
                "normals": v,
                "start": wp.array[quat],
                "steps": wp.array[quat],
                "d": a,
                "proposals": v,
                "choices": wp.array2d[vector],
            },
        )
        wp.overload(closest, {"trial": a, "geo": geo, "proposals": v, "d": a})
        wp.overload(bracket, {"gaps": a, "dots": a, "geo": geo, "witness": a})
        wp.overload(
            assess, {"residual": a, "physical": a, "scale": a, "dots": a, "weights": a, "packet": a, "witness": a}
        )
        wp.overload(norms, {"columns": m, "scale": a, "norms": a})
        wp.overload(set_rhs, {"rhs": a, "col": a, "scale": a})
        wp.overload(
            reduce_system,
            {"axes": v, "dots": a, "weights": a, "base": a, "response": m, "mat": m, "target": a, "eps": dtype},
        )
        wp.overload(
            equation,
            {
                "residual": a,
                "columns": m,
                "weights": a,
                "trial": a,
                "alpha": dtype,
                "d": a,
                "out": a,
                "rhs": a,
                "scale": a,
            },
        )
        wp.overload(
            retract,
            {
                "start": wp.array[quat],
                "steps": wp.array[quat],
                "transforms": wp.array[transform],
                "weights": a,
                "target": a,
                "trial": a,
                "direction": a,
                "d": a,
                "response": m,
                "mat": m,
                "correction": a,
                "alpha": dtype,
                "axes": v,
                "best": a,
            },
        )


_declare_overloads()
