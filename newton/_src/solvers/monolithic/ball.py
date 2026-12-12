# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Parent-anchor-frame SO(3) retractions shared by BALL and internal FREE joints."""

from typing import Any

import warp as wp

from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.func
def exp_rotation(v: Any):
    angle = wp.length(v)
    scale = type(angle)(0.5)
    if angle > type(angle)(0.0):
        scale = wp.sin(angle * type(angle)(0.5)) / angle
    return wp.quaternion(v[0] * scale, v[1] * scale, v[2] * scale, wp.cos(angle * type(angle)(0.5)))


@wp.func
def log_rotation(q: Any):
    """Short rotation vector of a unit quaternion, in its left tangent frame."""
    v = wp.vector(q[0], q[1], q[2])
    w = q[3]
    if w < type(w)(0.0):
        v = -v
        w = -w
    length = wp.length(v)
    factor = type(w)(2.0)
    if length > type(w)(0.0):
        factor = type(w)(2.0) * wp.atan2(length, w) / length
    return factor * v


@wp.func
def packed_rotation(q: wp.array[Any], start: int, w: int):
    return wp.quaternion(q[start], q[start + 1], q[start + 2], q[w])


@wp.func
def triplet(values: wp.array[Any], start: int):
    return wp.vector(values[start], values[start + 1], values[start + 2])


@wp.kernel
def advance(
    indices: wp.array2d[int],
    qn: wp.array[Any],
    vn: wp.array[Any],
    accepted_step: wp.array[Any],
    rows: wp.array[int],
    direction: wp.array[Any],
    alpha_arg: Any,
    dt_arg: Any,
    predict: bool,
    q: wp.array[Any],
    qd: wp.array[Any],
    step: wp.array[Any],
):
    # Each row stores the local tangent and w slots, then public q and qd offsets.
    i = wp.tid()
    s, w, qs, vs = indices[i, 0], indices[i, 1], indices[i, 2], indices[i, 3]
    dt = scalar_value(dt_arg)
    phi = dt * triplet(vn, s)
    increment = exp_rotation(phi)
    if not predict:
        delta = scalar_value(alpha_arg) * wp.vector(direction[rows[s]], direction[rows[s + 1]], direction[rows[s + 2]])
        increment = wp.normalize(exp_rotation(delta) * exp_rotation(triplet(accepted_step, s)))
        phi = log_rotation(increment)
    rotation = wp.normalize(increment * packed_rotation(qn, s, w))
    for a in range(3):
        step[s + a] = phi[a]
        qd[vs + a] = phi[a] / dt
        q[qs + a] = rotation[a]
    q[qs + 3] = rotation[3]


@wp.kernel
def coordinate_difference(indices: wp.array2d[int], q: wp.array[Any], qn: wp.array[Any], step: wp.array[Any]):
    i = wp.tid()
    s, w = indices[i, 0], indices[i, 1]
    v = log_rotation(packed_rotation(q, s, w) * wp.quat_inverse(packed_rotation(qn, s, w)))
    for a in range(3):
        step[s + a] = v[a]


@wp.kernel
def trial_difference(
    indices: wp.array2d[int], rows: wp.array[int], a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]
):
    s = indices[wp.tid(), 0]
    v = log_rotation(exp_rotation(triplet(b, s)) * wp.quat_inverse(exp_rotation(triplet(a, s))))
    for j in range(3):
        out[rows[s + j]] = v[j]


@wp.kernel
def check_unit(indices: wp.array2d[int], q: wp.array[Any], status: wp.array[int], slot: int):
    qs = indices[wp.tid(), 2]
    n = wp.length(packed_rotation(q, qs, qs + 3))
    if not wp.isfinite(n) or wp.abs(n - q.dtype(1.0)) > q.dtype(1.0e-5):
        wp.atomic_max(status, slot, 1)


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        # Step parameters (``*_arg``) are one-element device arrays.
        wp.overload(
            advance,
            {
                "qn": scalars,
                "vn": scalars,
                "accepted_step": scalars,
                "direction": scalars,
                "alpha_arg": scalars,
                "dt_arg": scalars,
                "q": scalars,
                "qd": scalars,
                "step": scalars,
            },
        )
        wp.overload(coordinate_difference, {"q": scalars, "qn": scalars, "step": scalars})
        wp.overload(trial_difference, {"a": scalars, "b": scalars, "out": scalars})
        wp.overload(check_unit, {"q": scalars})


_declare_overloads()
