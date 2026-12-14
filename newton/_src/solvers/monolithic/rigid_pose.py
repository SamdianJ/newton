# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native COM-and-quaternion pose increments shared by FREE rigid actors and floating roots.

A pose is advanced from its step start by an exact COM increment and a left rotation increment
q_step with R = R(q_step) R_n; prediction, line-search trials, derived increments, rate recovery,
increment differences and coordinate magnitudes all act on that pair.
"""

from typing import Any

import warp as wp

from .articulation import _rotation_step
from .articulation_state import _store_rates
from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _predict_pose(
    predicted_com: wp.array[Any],
    predicted_step: wp.array[Any],
    quat_n: wp.array[Any],
    omega: wp.array[Any],
    h_arg: Any,
    com: wp.array[Any],
    rotation: wp.array[Any],
    step: wp.array[Any],
    rotation_step: wp.array[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    dr = h * omega[i]
    angle = wp.length(dr)
    increment = type(quat_n[0])(type(h)(0.0), type(h)(0.0), type(h)(0.0), type(h)(1.0))
    # Keep the previous initial guess if extrapolation leaves the rigid domain.
    if angle > type(h)(0.0) and angle < type(h)(1.5707963267948966):
        increment = wp.quat_from_axis_angle(dr / angle, angle)
    com[i] = predicted_com[i]
    step[i] = predicted_step[i]
    rotation_step[i] = increment
    rotation[i] = wp.normalize(increment * quat_n[i])


@wp.func
def _advance_rotation(rotation_step: Any, quat_n: Any, dr: Any):
    angle = wp.length(dr)
    increment = type(quat_n)(0.0, 0.0, 0.0, 1.0)
    if angle != type(angle)(0):
        increment = wp.quat_from_axis_angle(dr / angle, angle)
    step = wp.normalize(increment * rotation_step)
    # An identity increment must preserve the published bits, including at a guard boundary.
    if (
        step[0] == type(angle)(0)
        and step[1] == type(angle)(0)
        and step[2] == type(angle)(0)
        and step[3] == type(angle)(1)
    ):
        return step, quat_n
    return step, wp.normalize(step * quat_n)


@wp.kernel
def _trial(
    step: wp.array[Any],
    rotation_step: wp.array[Any],
    rows: wp.array2d[int],
    direction: wp.array[Any],
    alpha_arg: Any,
    tn: wp.array[Any],
    quat_n: wp.array[Any],
    out_step: wp.array[Any],
    out_rotation_step: wp.array[Any],
    out_com: wp.array[Any],
    out_rotation: wp.array[Any],
):
    alpha = scalar_value(alpha_arg)
    i = wp.tid()
    dc = type(tn[0])(
        type(alpha)(direction[rows[i, 0]]), type(alpha)(direction[rows[i, 1]]), type(alpha)(direction[rows[i, 2]])
    )
    dr = alpha * type(tn[0])(
        type(alpha)(direction[rows[i, 3]]), type(alpha)(direction[rows[i, 4]]), type(alpha)(direction[rows[i, 5]])
    )
    out_step[i] = step[i] + alpha * dc
    out_com[i] = tn[i] + out_step[i]
    q_step, q = _advance_rotation(rotation_step[i], quat_n[i], dr)
    out_rotation_step[i] = q_step
    out_rotation[i] = q


@wp.kernel
def _derive_steps(
    com: wp.array[Any],
    rotation: wp.array[Any],
    tn: wp.array[Any],
    quat_n: wp.array[Any],
    step: wp.array[Any],
    rotation_step: wp.array[Any],
):
    i = wp.tid()
    step[i] = com[i] - tn[i]
    q = rotation[i] * wp.quat_inverse(quat_n[i])
    if q[3] < type(q[3])(0.0):
        q = -q
    rotation_step[i] = q


@wp.kernel
def _recover(
    step: wp.array[Any],
    rotation_step: wp.array[Any],
    h_arg: Any,
    v: wp.array[Any],
    omega: wp.array[Any],
    sym: wp.array2d[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    _store_rates(step[i], _rotation_step(rotation_step[i]), h, i, v, omega, sym)


@wp.kernel
def _pose_difference(
    ta: wp.array[Any],
    qa: wp.array[Any],
    tb: wp.array[Any],
    qb: wp.array[Any],
    rows: wp.array2d[int],
    out: wp.array[Any],
):
    i = wp.tid()
    # Left relative quaternion logarithm, using the short representative.
    relative = qb[i] * wp.quat_inverse(qa[i])
    vector = wp.vector(relative[0], relative[1], relative[2])
    scalar = relative[3]
    if scalar < out.dtype(0):
        vector = -vector
    length = wp.length(vector)
    factor = out.dtype(2)
    if length > out.dtype(0):
        factor = out.dtype(2) * wp.atan2(length, wp.abs(scalar)) / length
    for axis in range(3):
        out[rows[i, axis]] = tb[i][axis] - ta[i][axis]
        out[rows[i, axis + 3]] = factor * vector[axis]


@wp.kernel
def _pose_coordinates(com: wp.array[Any], rotation: wp.array[Any], rows: wp.array2d[int], output: wp.array[Any]):
    i, j = wp.tid()
    # A rotation step q q_n^-1 near identity turns by about twice its vector part.
    value = type(output[0])(2.0) * type(output[0])(wp.abs(rotation[i][j % 3]))
    if j < 3:
        value = type(output[0])(wp.abs(com[i][j]))
    output[rows[i, j]] = value


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, quat in ((wp.float32, wp.vec3f, wp.quatf), (wp.float64, wp.vec3d, wp.quatd)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        quats = wp.array[quat]
        scalars2d = wp.array2d[dtype]
        wp.overload(
            _predict_pose,
            {
                "predicted_com": vectors,
                "predicted_step": vectors,
                "quat_n": quats,
                "omega": vectors,
                "h_arg": scalars,
                "com": vectors,
                "rotation": quats,
                "step": vectors,
                "rotation_step": quats,
            },
        )
        wp.overload(
            _derive_steps,
            {
                "com": vectors,
                "rotation": quats,
                "tn": vectors,
                "quat_n": quats,
                "step": vectors,
                "rotation_step": quats,
            },
        )
        wp.overload(
            _recover,
            {
                "step": vectors,
                "rotation_step": quats,
                "h_arg": scalars,
                "v": vectors,
                "omega": vectors,
                "sym": scalars2d,
            },
        )
        wp.overload(_pose_difference, {"ta": vectors, "qa": quats, "tb": vectors, "qb": quats, "out": scalars})
        wp.overload(_pose_coordinates, {"com": vectors, "rotation": quats, "output": scalars})
        trial = {
            "step": vectors,
            "rotation_step": quats,
            "direction": scalars,
            "alpha_arg": scalars,
            "tn": vectors,
            "quat_n": quats,
            "out_step": vectors,
            "out_rotation_step": quats,
            "out_com": vectors,
            "out_rotation": quats,
        }
        wp.overload(_trial, trial)
        if dtype == wp.float64:  # an FP32 direction with a host-scalar step size on FP64 poses
            wp.overload(_trial, trial | {"direction": wp.array[wp.float32], "alpha_arg": dtype})


_declare_overloads()
