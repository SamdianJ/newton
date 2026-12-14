# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded point areas for several boxes loading the same free support.

At the projected predictor, map the point loads to relative angular responses.
Keep one coordinate per independent orientation row. The resulting point
fractions vary with their moment arms. They are valid only while every loaded
point still belongs to its original face. Re-query the SDF on every trial.
"""

from typing import Any

import numpy as np
import warp as wp

from .box_activation_kernels import PROBES, Pair, _adjacent, _alignment, _angular, _eliminate
from .contact_pool import _pool_types
from .rigid_pose import _advance_rotation

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _count(
    pairs: wp.array[Pair],
    counts: wp.array[int],
    weights: wp.array[Any],
    n: int,
    size: wp.array[int],
):
    size[0] = 0
    total = int(0)
    shared = bool(False)
    for j in range(n):
        if counts[j] == 0 or weights[j] != weights.dtype(0.5) or pairs[j].i != pairs[0].i:
            return
        total += counts[j]
        if pairs[j].j != pairs[0].j:
            shared = True
    # Only split a repeated row when distinct targets turn the same source.
    if shared and total > n:
        size[0] = total


@wp.func
def _response(body: int, k: int, c: Any, rows: wp.array2d[int], rotations: wp.array[Any], second: wp.array[Any]):
    # Rotational part of M^-1 C for this point. All arms are about the native body COM.
    torque = wp.vector(c.r_values.dtype(0), length=3)
    for t in range(c.support_offsets[k], c.support_offsets[k + 1]):
        for j in range(3):
            if c.r_rows[t] == rows[body, j + 3]:
                torque[j] = c.r_values[t]
    R = wp.quat_to_matrix(rotations[body])
    inertia = wp.trace(second[body]) * wp.identity(n=3, dtype=type(torque[0])) - second[body]
    return R * (wp.inverse(inertia) * (wp.transpose(R) * torque))


@wp.kernel
def _basis(
    pairs: wp.array[Pair],
    member: wp.array[int],
    members: wp.array[int],
    axes: wp.array[Any],
    initial: wp.array[Any],
    c: Any,
    rows: wp.array2d[int],
    rotations: wp.array[Any],
    second: wp.array[Any],
    keys: wp.array[int],
    tags: wp.array[int],
    values: wp.array[Any],
    mode: wp.array2d[Any],
    means: wp.array2d[Any],
    work: wp.array2d[Any],
    result: wp.array[Any],
    eps: Any,
    status: wp.array[int],
):
    # X = (A M^-1 C)^T. L takes the mean within each loaded face. The columns
    # of P = X (L X)^-1 preserve face means in log-odds space (L P = I), while
    # allowing point loads with distinct moment arms to change differently.
    status[0] = 1
    n = initial.shape[0]
    m = keys.shape[0]
    i = int(0)
    for k in range(c.count[0]):
        g = member[int(c.identities[k])]
        if g < 0:
            continue
        if i >= m:
            return
        keys[i] = int(c.identities[k])
        tags[i] = g
        values[i] = initial[g]
        a = _response(pairs[g].i, k, c, rows, rotations, second)
        b = _response(pairs[g].j, k, c, rows, rotations, second)
        for j in range(n):
            v = a
            if pairs[g].j == pairs[j].j:
                v = a - b
            x = wp.dot(axes[j], v) / initial[g]
            mode[i, j] = x
            means[j, g] = means[j, g] + x / initial.dtype(members[g])
        i += 1
    if i != m:
        return
    largest = initial.dtype(0)
    for j in range(n):
        for t in range(n):
            largest = wp.max(largest, wp.abs(means[j, t]))
    for k in range(m):
        for j in range(n):
            for t in range(n):
                work[j, t] = means[j, t]
            work[j, n] = mode[k, j]
        if not _eliminate(work, result, n, eps * initial.dtype(n) * largest):
            return
        for j in range(n):
            mode[k, j] = result[j]
    status[0] = 0


@wp.kernel
def _fractions(
    mode: wp.array2d[Any],
    tags: wp.array[int],
    weights: wp.array[Any],
    trial: wp.array[Any],
    values: wp.array[Any],
    minimum: wp.array[Any],
    failure: wp.array[int],
):
    if failure[0] != 0:
        return
    # Use one fourth of the mean log-odds as the coordinate on each face.
    # At the half-area seed the derivative is one. Keep the linearized
    # central step within the unit interval before trying the physical loads.
    failure[0] = 1
    for j in range(mode.shape[1]):
        if wp.abs(trial[j] - weights[j]) >= trial.dtype(0.5):
            return
        minimum[j] = trial.dtype(1)
    for i in range(mode.shape[0]):
        value = trial.dtype(0)
        for j in range(mode.shape[1]):
            value += mode[i, j] * trial[j]
        if not wp.isfinite(value):
            return
        f = wp.exp(-trial.dtype(4) * wp.abs(value))
        w = (trial.dtype(1) if value >= trial.dtype(0) else f) / (trial.dtype(1) + f)
        if not (w > trial.dtype(0) and w <= trial.dtype(1)):
            return
        values[i] = w
        # Any strictly partial point requires an angular certificate for its entire face.
        minimum[tags[i]] = wp.min(minimum[tags[i]], w)
    failure[0] = 0


@wp.kernel
def _columns(
    c: Any,
    keys: wp.array[int],
    values: wp.array[Any],
    mode: wp.array2d[Any],
    columns: wp.array2d[Any],
    status: wp.array[int],
):
    # The derivative of the point fraction with respect to a group coordinate.
    # Its factor of w_i cancels the one already in the residual.
    j = wp.tid()
    for i in range(keys.shape[0]):
        gain = values.dtype(4) * (values.dtype(1) - values[i]) * mode[i, j]
        k = wp.lower_bound(c.identities, 0, c.count[0], wp.uint64(keys[i]))
        if k == c.count[0]:
            if j == 0:
                status[1] = 1
            return
        if c.identities[k] != wp.uint64(keys[i]):
            if j == 0:
                status[1] = 1
            return
        for t in range(c.support_offsets[k], c.support_offsets[k + 1]):
            col = c.r_rows[t]
            columns[j, col] = columns[j, col] + c.r_values[t] * gain


# Sample up to eight half-angle ulps on the support, then project the
# targets and search the smaller 3 by 9 neighborhood around each projection.
BASE_WIDTH = wp.constant(17)
TIP_WIDTH = wp.constant(3)
SWEEP = wp.constant(BASE_WIDTH * BASE_WIDTH)
TIPS = wp.constant(TIP_WIDTH * 9)


@wp.func
def _shift(a: Any, step: Any, dominant: int, index: int, width: int):
    # Explore stored increments in the plane normal to the dominant component.
    for j in range(2):
        value = index % width if j == 0 else index / width
        offset = (1 - 2 * (value % 2)) * ((value + 1) / 2)
        col = (dominant + 1 + j) % 3
        a[col] += type(a[0])(2 * offset) * (_adjacent(step[col], type(a[0])(2)) - step[col])
    return a


@wp.func
def _score(p: Pair, qi: Any, qj: Any, frames: wp.array[Any], val: Any):
    if val == type(val)(0):
        return type(val)(0)
    for u in range(PROBES - 1):
        a = qi
        b = qj
        j = (u / 2) % 3
        to = type(val)(2 - 4 * (u % 2))
        if u < 6:
            a[j] = _adjacent(a[j], to)
        else:
            b[j] = _adjacent(b[j], to)
        s, _ax = _alignment(p, a, b, frames)
        if s > type(val)(0):
            return -val
    # Prefer a bracket in the device precision. Only the exact SDF re-query can certify it.
    return type(val)(1) - val


@wp.kernel
def _select(
    pairs: wp.array[Pair],
    n: int,
    start: wp.array[Any],
    steps: wp.array[Any],
    frames: wp.array[Any],
    rows: wp.array2d[int],
    d: wp.array[Any],
    scores: wp.array2d[Any],
    proposals: wp.array2d[Any],
):
    row, source = wp.tid()
    other = pairs[row].j
    for i in range(row):
        if pairs[i].j == other:
            scores[row, source] = scores.dtype(0)
            return
    # All targets in this star must agree on the orientation of the support.
    p = pairs[0]
    common = p.i
    a = _angular(rows, common, d)
    step, center = _advance_rotation(steps[common], start[common], a)
    frame = wp.quat_to_matrix(center * wp.transform_get_rotation(frames[p.source]))
    axis = int(0)
    for z in range(1, 3):
        if wp.abs(frame[z, wp.abs(p.normal) - 1]) > wp.abs(frame[axis, wp.abs(p.normal) - 1]):
            axis = z
    a = _shift(a, step, axis, source, BASE_WIDTH)
    if row == 0:
        proposals[n, source] = a
    _tmp, qi = _advance_rotation(steps[common], start[common], a)
    # Project the target to the new alignment before rounding the transverse components.
    b = _angular(rows, other, d)
    _inc, qt = _advance_rotation(steps[other], start[other], b)
    for i in range(row, n):
        if pairs[i].j == other:
            val, v = _alignment(pairs[i], qi, qt, frames)
            b += val * v
    tip, _target = _advance_rotation(steps[other], start[other], b)
    proposals[row, source] = b
    best = scores.dtype(2)
    for z in range(7):
        # The orientation about the normal is free. If the transverse
        # steps cannot bracket all rows, try adjacent twists in world precision.
        twist = b
        if z > 0:
            radius = type(b[0])(2 << ((z - 1) / 2))
            twist[axis] += radius * (_adjacent(qt[axis], type(b[0])(4 * (z % 2) - 2)) - qt[axis])
        for t in range(TIPS):
            dr = _shift(twist, tip, axis, t, TIP_WIDTH)
            _next, qj = _advance_rotation(steps[other], start[other], dr)
            err = scores.dtype(0)
            for i in range(row, n):
                if pairs[i].j == other:
                    val, _axis = _alignment(pairs[i], qi, qj, frames)
                    if val > scores.dtype(0) or -val >= best:
                        err = scores.dtype(2)
                        break
                    err = wp.max(err, _score(pairs[i], qi, qj, frames, val))
            if err < best:
                proposals[row, source] = dr
                best = err
                if best == scores.dtype(0):
                    break
        if best < scores.dtype(1):
            best += scores.dtype(z) / scores.dtype(16)
            break
    scores[row, source] = best


@wp.kernel
def _vote(pairs: wp.array[Pair], normals: wp.array[Any], scores: wp.array2d[Any]):
    j, s = wp.tid()
    k = (j * SWEEP + s) * PROBES
    a = wp.abs(pairs[j].face) - 1
    sign = scores.dtype(1 if pairs[j].face > 0 else -1)
    v = normals[k][a] * sign
    if v > scores.dtype(0):
        scores[j, s] = scores.dtype(2)
        return
    # Brackets rank first, with smaller twists preferred. An unbracketed
    # feasible trial can improve the residual but cannot certify a partial root.
    rank = wp.min(scores[j, s], scores.dtype(0.5))
    for u in range(1, PROBES):
        if v == scores.dtype(0) or normals[k + u][a] * sign > scores.dtype(0):
            scores[j, s] = rank - v
            return
    scores[j, s] = scores.dtype(1.5) - v


@wp.kernel
def _assign_best(
    pairs: wp.array[Pair],
    n: int,
    rows: wp.array2d[int],
    proposals: wp.array2d[Any],
    scores: wp.array2d[Any],
    d: wp.array[Any],
):
    best = scores.dtype(2)
    slot = int(-1)
    for s in range(SWEEP):
        e = scores.dtype(0)
        for j in range(n):
            e = wp.max(e, scores[j, s])
        if e < best:
            best = e
            slot = s
    if slot < 0:
        return
    for k in range(3):
        d[rows[pairs[0].i, k + 3]] = proposals[n, slot][k]
    for j in range(n):
        first = bool(True)
        for i in range(j):
            if pairs[i].j == pairs[j].j:
                first = False
        if first:
            for k in range(3):
                d[rows[pairs[j].j, k + 3]] = proposals[j, slot][k]


class AreaModes:
    """Use the predictor basis until the end of this substep."""

    @classmethod
    def create(cls, solver, g):
        n = g.count
        batch = solver._contact._batch
        if n < 2:
            return None
        wp.launch(_count, 1, [g.pairs, g.members, g.weights, n, g.failure], device=g.device)
        m = int(g.failure.numpy()[0])
        if not m:
            return None
        modes = cls(solver, g, batch, m, n)
        return modes if not modes.status.numpy()[0] else None

    def __init__(self, solver, g, batch, m, n):
        self.n = n
        self.device = d = g.device
        self.records = batch.pool.records
        self.keys = wp.empty(m, dtype=int, device=d)
        self.tags = wp.empty_like(self.keys)
        self.status = wp.zeros(2, dtype=int, device=d)
        self.values = wp.empty(m, dtype=g.dtype, device=d)
        self.minimum = wp.clone(g.weights[:n])
        self.mode = wp.empty((m, n), dtype=g.dtype, device=d)
        self.scores = wp.empty((n, SWEEP), dtype=g.dtype, device=d)
        self.proposals = wp.empty((n + 1, SWEEP), dtype=g.probes.proposals.dtype, device=d)
        means = wp.zeros((n, n), dtype=g.dtype, device=d)
        wp.launch(
            _basis,
            1,
            [
                g.pairs,
                g.member,
                g.members,
                g.axes,
                self.minimum,
                self.records,
                solver._rigid.rows,
                solver._accepted._monolithic_coupled.rigid_rotation,
                solver._rigid.second,
                self.keys,
                self.tags,
                self.values,
                self.mode,
                means,
                g.matrix,
                g.correction,
                g.dtype(np.finfo(solver._numpy_dtype).eps),
                self.status,
            ],
            device=d,
        )

    def buffers(self):
        return self.keys, self.tags, self.status, self.values, self.minimum

    def changed(self):
        count, mismatch = self.status.numpy()
        return bool(mismatch or count != self.keys.shape[0])

    def freeze(self, columns):
        columns.zero_()
        wp.launch(
            _columns,
            self.n,
            [self.records, self.keys, self.values, self.mode, columns, self.status],
            device=self.device,
        )

    def propose(self, g, solver):
        wp.launch(
            _fractions,
            1,
            [self.mode, self.tags, g.weights, g.trial, self.values, self.minimum, g.failure],
            device=self.device,
        )
        if g.failure.numpy()[0]:
            return False
        # Each source orientation is tested jointly against all targets so that
        # a later pair cannot overwrite a previously selected source rotation.
        rows = solver._rigid.rows
        frames = solver._contact.transforms
        wp.launch(
            _select,
            (self.n, SWEEP),
            [
                g.pairs,
                self.n,
                solver._rigid.quat_n,
                solver._rigid_steps(solver._accepted)[1],
                frames,
                rows,
                solver._delta,
                self.scores,
                self.proposals,
            ],
            device=self.device,
        )

        return True

    def assign(self, solver, g, normals):
        wp.launch(
            _vote,
            (self.n, SWEEP),
            [g.pairs, normals, self.scores],
            device=self.device,
        )
        rows = solver._rigid.rows
        wp.launch(
            _assign_best,
            1,
            [g.pairs, self.n, rows, self.proposals, self.scores, solver._delta],
            device=self.device,
        )

    def report(self, groups):
        tags = self.tags.numpy()
        keys = self.keys.numpy()
        values = self.values.numpy()
        for i, g in enumerate(groups):
            g["mean_logit"] = 4 * g["weight"]
            g["weight"] = float(np.mean(values[tags == i]))
            g["sample_weights"] = tuple((int(keys[j]), float(values[j])) for j in np.flatnonzero(tags == i))


def _declare_overloads():
    for dtype, v, q, tr, mat in [
        (wp.float32, wp.vec3f, wp.quatf, wp.transformf, wp.mat33f),
        (wp.float64, wp.vec3d, wp.quatd, wp.transformd, wp.mat33d),
    ]:
        a, m = wp.array[dtype], wp.array2d[dtype]
        _, r = _pool_types(dtype)
        wp.overload(_count, {"weights": a})
        wp.overload(
            _basis,
            {
                "c": r,
                "rotations": wp.array[q],
                "second": wp.array[mat],
                "axes": wp.array[v],
                "initial": a,
                "values": a,
                "mode": m,
                "means": m,
                "work": m,
                "result": a,
                "eps": dtype,
            },
        )
        wp.overload(_fractions, {"mode": m, "weights": a, "trial": a, "values": a, "minimum": a})
        wp.overload(_columns, {"c": r, "values": a, "mode": m, "columns": m})
        wp.overload(
            _select,
            {
                "start": wp.array[q],
                "steps": wp.array[q],
                "frames": wp.array[tr],
                "d": a,
                "scores": m,
                "proposals": wp.array2d[v],
            },
        )
        wp.overload(_vote, {"normals": wp.array[v], "scores": m})
        wp.overload(_assign_best, {"proposals": wp.array2d[v], "scores": m, "d": a})


_declare_overloads()
