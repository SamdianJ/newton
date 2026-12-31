# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device assembly and publication primitives for the private joint/particle path."""

from typing import Any

import warp as wp

from ...sim import JointType
from .articulation import _packed_column
from .long_rows import long_row_magnitude, long_row_sum
from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def freeze_step_forces(
    body_f: wp.array[wp.spatial_vector],
    gravity: wp.array[wp.vec3],
    mass: wp.array[Any],
    worlds: wp.array[int],
    bodies: wp.array[int],
    dofs: wp.array[int],
    types: wp.array[int],
    dof_joint: wp.array[int],
    joint_f: wp.array[float],
    target_q: wp.array[float],
    target_qd: wp.array[float],
    force: wp.array[Any],
    torque: wp.array[Any],
    joint_force: wp.array[Any],
    status: wp.array[int],
):
    i = wp.tid()
    if i < joint_f.shape[0]:
        if not wp.isfinite(joint_f[i]):
            wp.atomic_max(status, 0, 1)
    if i < target_q.shape[0]:
        if not wp.isfinite(target_q[i]):
            wp.atomic_max(status, 1, 1)
    if i < target_qd.shape[0]:
        if not wp.isfinite(target_qd[i]):
            wp.atomic_max(status, 2, 1)
    if i < dofs.shape[0]:
        joint_force[i] = type(joint_force[0])(joint_f[dofs[i]])
        if types[dof_joint[i]] == JointType.BALL and joint_f[dofs[i]] != 0.0:
            wp.atomic_max(status, 4, 1)
    if i < gravity.shape[0]:
        if not wp.isfinite(gravity[i]):
            wp.atomic_max(status, 3, 1)
    if i < bodies.shape[0]:
        body = bodies[i]
        f = body_f[body]
        if f[3] != 0.0 or f[4] != 0.0 or f[5] != 0.0:
            wp.atomic_max(status, 4, 1)
        torque[i] = type(force[0])(type(mass[0])(f[3]), type(mass[0])(f[4]), type(mass[0])(f[5]))
        if not wp.isfinite(f):
            wp.atomic_max(status, 3, 1)
        g = gravity[worlds[body]]
        external = type(force[0])(type(mass[0])(f[0]), type(mass[0])(f[1]), type(mass[0])(f[2]))
        acceleration = type(force[0])(type(mass[0])(g[0]), type(mass[0])(g[1]), type(mass[0])(g[2]))
        force[i] = external + mass[i] * acceleration


@wp.func
def _place_on_target(
    i: int,
    xn: wp.array[Any],
    target: wp.array[Any],
    dt: Any,
    out: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Put a fixed tet vertex exactly on its target, with the implicit Euler velocity (target - x_n) / dt."""
    step = target[i] - xn[i]
    displacement[i] = step
    out[i] = target[i]
    velocity[i] = step / dt


@wp.kernel
def place_prescribed(
    xn: wp.array[Any],
    target: wp.array[Any],
    prescribed: wp.array[int],
    dt_arg: Any,
    out: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Put the fixed tet vertices on their targets and leave every other particle unchanged."""
    i = wp.tid()
    if prescribed[i] != 0:
        _place_on_target(i, xn, target, scalar_value(dt_arg), out, velocity, displacement)


@wp.kernel
def particle_trial(
    accepted: wp.array[Any],
    xn: wp.array[Any],
    mapping: wp.array[int],
    direction: wp.array[Any],
    x_start: int,
    alpha_arg: Any,
    dt_arg: Any,
    target: wp.array[Any],
    prescribed: wp.array[int],
    out: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Advance the step displacement of dynamic tet particles; positions are formed once from it.

    Fixed tet vertices (``prescribed``) sit on their targets in every trial."""
    alpha = scalar_value(alpha_arg)
    dt = scalar_value(dt_arg)
    i = wp.tid()
    j = mapping[i]
    out[i] = xn[i]
    velocity[i] = type(xn[0])(0.0)
    displacement[i] = type(xn[0])(0.0)
    if prescribed[i] != 0:
        _place_on_target(i, xn, target, dt, out, velocity, displacement)
    elif j >= 0:
        delta = type(xn[0])(
            type(dt)(direction[x_start + 3 * j]),
            type(dt)(direction[x_start + 3 * j + 1]),
            type(dt)(direction[x_start + 3 * j + 2]),
        )
        step = accepted[i] + alpha * delta
        displacement[i] = step
        out[i] = xn[i] + step
        velocity[i] = step / dt


@wp.kernel
def step_displacement(x: wp.array[Any], xn: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = x[i] - xn[i]


@wp.kernel
def particle_predict(
    xn: wp.array[Any],
    vn: wp.array[Any],
    mapping: wp.array[int],
    dt_arg: Any,
    target: wp.array[Any],
    prescribed: wp.array[int],
    out: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Predict the step displacement dt v_n of dynamic tet particles; fixed tet vertices go to their targets."""
    dt = scalar_value(dt_arg)
    i = wp.tid()
    out[i] = xn[i]
    velocity[i] = type(xn[0])(0.0)
    displacement[i] = type(xn[0])(0.0)
    if prescribed[i] != 0:
        _place_on_target(i, xn, target, dt, out, velocity, displacement)
    elif mapping[i] >= 0:
        step = dt * vn[i]
        displacement[i] = step
        out[i] = xn[i] + step
        velocity[i] = step / dt


@wp.kernel
def dynamic_diagonal(
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    rotations: wp.array[Any],
    mass: wp.array[Any],
    second: wp.array[Any],
    armature: wp.array[Any],
    ids: wp.array[int],
    particle_mass: wp.array[float],
    dt: Any,
    q_local: wp.array[int],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    dof_body_starts: wp.array[int],
    dof_body_ends: wp.array[int],
    x_start: int,
    out: wp.array[Any],
):
    i = wp.tid()
    value = type(dt)(0.0)
    local = q_local[i]
    if local >= 0:
        value = armature[local]
        for body in range(dof_body_starts[local], dof_body_ends[local]):
            inertia = wp.trace(second[body]) * wp.identity(n=3, dtype=type(dt)) - second[body]
            world = rotations[body] * inertia * wp.transpose(rotations[body])
            entry = jac_offsets[body] + local - body_dof_starts[body]
            t, w = _packed_column(jt, entry), _packed_column(jw, entry)
            value += mass[body] * wp.dot(t, t) + wp.dot(w, world * w)
    elif i >= x_start and i < x_start + 3 * ids.shape[0]:
        value = type(dt)(particle_mass[ids[(i - x_start) / 3]])
    else:
        return
    out[i] = value / (dt * dt)


@wp.kernel
def sparse_posterior(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    direction: wp.array[Any],
    residual: wp.array[Any],
    scale: wp.array[Any],
    regularization: wp.array[Any],
    original: wp.array[Any],
    regularization_term: wp.array[Any],
    error: wp.array[Any],
    magnitude: wp.array[Any],
    material: wp.array[Any],
    material_magnitude: wp.array[Any],
    long_row: wp.array[int],
):
    row = wp.tid()
    if long_row.shape[0] > 0 and long_row[row] != 0:
        return  # Completed by long_row_posterior.
    # ``material`` carries the element tangents applied outside the assembly.
    value = residual[row] + material[row]
    for j in range(offsets[row], offsets[row + 1]):
        value += values[j] * direction[columns[j]]
    absolute = material_magnitude[row]
    for j in range(offsets[row], offsets[row + 1]):
        absolute += wp.abs(values[j] * direction[columns[j]])
    original[row] = scale[row] * value
    term = residual.dtype(0.0)
    if regularization[0] != term:
        term = regularization[0] * (direction[row] / scale[row])
    regularization_term[row] = term
    error[row] = original[row] + term
    # |A| |y| of the scaled operator, whose rounding bounds the attainable error.
    magnitude[row] = scale[row] * absolute + wp.abs(term)


@wp.kernel
def long_row_posterior(
    rows: wp.array[int],
    row_chunks: wp.array[int],
    partials: wp.array2d[Any],
    direction: wp.array[Any],
    residual: wp.array[Any],
    scale: wp.array[Any],
    regularization: wp.array[Any],
    original: wp.array[Any],
    regularization_term: wp.array[Any],
    error: wp.array[Any],
    magnitude: wp.array[Any],
    material: wp.array[Any],
    material_magnitude: wp.array[Any],
):
    """``sparse_posterior`` of the rows added in chunks."""
    r = wp.tid()
    row = rows[r]
    value = (long_row_sum(partials, row_chunks[r], row_chunks[r + 1]) + material[row]) + residual[row]
    absolute = material_magnitude[row] + long_row_magnitude(partials, row_chunks[r], row_chunks[r + 1])
    original[row] = scale[row] * value
    term = regularization[0] * (direction[row] / scale[row])
    regularization_term[row] = term
    error[row] = original[row] + term
    magnitude[row] = scale[row] * absolute + wp.abs(term)


@wp.kernel
def _scatter(
    matrix: wp.array[Any],
    actor: wp.array[Any],
    values: wp.array[Any],
    rows: wp.array[int],
    columns: wp.array[int],
    diagonal: wp.array[Any],
):
    entry = wp.tid()
    actor[entry] = matrix[entry]
    values[entry] = matrix[entry]
    if rows[entry] == columns[entry]:
        diagonal[rows[entry]] = matrix[entry]


@wp.kernel
def apply_internal_free_wrenches(
    joints: wp.array[int],
    starts: wp.array[int],
    children: wp.array[int],
    joint_force: wp.array[Any],
    force: wp.array[Any],
    torque: wp.array[Any],
    status: wp.array[int],
):
    # The public control is a world wrench at this child COM. The link Jacobian
    # projects it onto all ancestors. Clear its raw rows to count the load once.
    j = joints[wp.tid()]
    s, b = starts[j], children[j]
    f = wp.vector(joint_force[s], joint_force[s + 1], joint_force[s + 2])
    t = wp.vector(joint_force[s + 3], joint_force[s + 4], joint_force[s + 5])
    force[b] = force[b] + f
    torque[b] = torque[b] + t
    if t[0] != 0 or t[1] != 0 or t[2] != 0:
        wp.atomic_max(status, 4, 1)
    for i in range(6):
        joint_force[s + i] = joint_force.dtype(0.0)


@wp.kernel
def _coordinate_trial(
    accepted_step: wp.array[Any],
    direction: wp.array[Any],
    rows: wp.array[int],
    alpha_arg: Any,
    qn: wp.array[Any],
    h_arg: Any,
    coords: wp.array[int],
    dofs: wp.array[int],
    out: wp.array[Any],
    vout: wp.array[Any],
    step: wp.array[Any],
):
    alpha = scalar_value(alpha_arg)
    h = scalar_value(h_arg)
    i = wp.tid()
    # Floating-root rows have no scalar coordinate: their pose advances natively, the step stays zero.
    if coords[i] < 0:
        return
    # Advance the exact step; coordinates and rates are formed from it once.
    step[i] = accepted_step[i] + alpha * type(h)(direction[rows[i]])
    out[coords[i]] = qn[i] + step[i]
    vout[dofs[i]] = step[i] / h


@wp.kernel
def _drive_predictor(
    q: wp.array[Any],
    v: wp.array[Any],
    dt_arg: Any,
    coords: wp.array[int],
    dofs: wp.array[int],
    out: wp.array[Any],
    vout: wp.array[Any],
    step: wp.array[Any],
    params: wp.array2d[Any],
    qt: wp.array[Any],
    vt: wp.array[Any],
    damping: wp.array[Any],
    armature: wp.array[Any],
    joint_force: wp.array[Any],
    force: wp.array[Any],
    mass: wp.array[Any],
    second: wp.array[Any],
    rotations: wp.array[Any],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    offsets: wp.array[int],
    starts: wp.array[int],
    lo: wp.array[int],
    hi: wp.array[int],
    contact_force: wp.array[Any],
    force_valid: wp.array[int],
    balance_contact: int,
):
    """Seed the driven scalar coordinates with a diagonal backward-Euler motor solve."""
    i = wp.tid()
    if coords[i] < 0:
        return
    h = scalar_value(dt_arg)
    kp, kd, effort = params[i, 0], params[i, 1], params[i, 2]
    slope = kp + kd / h
    if slope <= type(h)(0.0) or effort <= type(h)(0.0):
        return
    inertia, load = armature[i] + type(h)(0.0), joint_force[i] + type(h)(0.0)
    for body in range(lo[i], hi[i]):
        entry = offsets[body] + i - starts[body]
        t, w = _packed_column(jt, entry), _packed_column(jw, entry)
        omega = wp.transpose(rotations[body]) * w
        moment = wp.trace(second[body]) * omega - second[body] * omega
        inertia += mass[body] * wp.dot(t, t) + wp.dot(omega, moment)
        load += wp.dot(t, force[body])
    diagonal = inertia / (h * h) + damping[i] / h
    rhs = inertia * v[i] / h + load
    drive = kp * (qt[i] - q[i]) + kd * vt[i]
    if diagonal > type(h)(0.0):
        delta = (rhs + drive) / (diagonal + slope)
        motor = drive - slope * delta
        if wp.abs(motor) > effort:
            delta = (rhs + wp.clamp(motor, -effort, effort)) / diagonal
        if balance_contact != 0 and force_valid[0] == 1:
            # A reaction on the previous contact manifold may oppose the new
            # free prediction. Limit its correction to arresting that motion.
            reaction = contact_force[dofs[i]]
            if wp.isfinite(reaction) and reaction * delta < type(h)(0.0):
                tangent = diagonal + slope
                if wp.abs(motor) > effort:
                    tangent = diagonal
                correction = wp.clamp(reaction / tangent, -wp.abs(delta), wp.abs(delta))
                delta += correction
        if wp.isfinite(delta):
            step[i] = delta
            out[coords[i]] = q[i] + delta
            vout[dofs[i]] = delta / h


@wp.kernel
def _coordinate_predictor(
    q: wp.array[Any],
    v: wp.array[Any],
    h_arg: Any,
    coords: wp.array[int],
    dofs: wp.array[int],
    out: wp.array[Any],
    vout: wp.array[Any],
    step: wp.array[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    if coords[i] < 0:
        return
    step[i] = h * v[i]
    out[coords[i]] = q[i] + step[i]
    vout[dofs[i]] = step[i] / h


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, matrix in ((wp.float32, wp.vec3f, wp.mat33f), (wp.float64, wp.vec3d, wp.mat33d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        matrices = wp.array[matrix]
        vectors2d = wp.array2d[vector]
        wp.overload(freeze_step_forces, {"mass": scalars, "force": vectors, "torque": vectors, "joint_force": scalars})
        wp.overload(apply_internal_free_wrenches, {"joint_force": scalars, "force": vectors, "torque": vectors})
        wp.overload(
            particle_trial,
            {
                "accepted": vectors,
                "xn": vectors,
                "direction": scalars,
                "alpha_arg": scalars,
                "dt_arg": scalars,
                "target": vectors,
                "out": vectors,
                "velocity": vectors,
                "displacement": vectors,
            },
        )
        wp.overload(
            particle_predict,
            {
                "xn": vectors,
                "vn": vectors,
                "dt_arg": scalars,
                "target": vectors,
                "out": vectors,
                "velocity": vectors,
                "displacement": vectors,
            },
        )
        wp.overload(
            place_prescribed,
            {
                "xn": vectors,
                "target": vectors,
                "dt_arg": scalars,
                "out": vectors,
                "velocity": vectors,
                "displacement": vectors,
            },
        )
        wp.overload(
            dynamic_diagonal,
            {
                "jt": vectors2d,
                "jw": vectors2d,
                "rotations": matrices,
                "mass": scalars,
                "second": matrices,
                "armature": scalars,
                "dt": dtype,
                "out": scalars,
            },
        )
        posterior = dict.fromkeys(
            (
                "direction",
                "residual",
                "scale",
                "regularization",
                "original",
                "regularization_term",
                "error",
                "magnitude",
                "material",
                "material_magnitude",
            ),
            scalars,
        )
        wp.overload(sparse_posterior, {"values": scalars, **posterior})
        wp.overload(long_row_posterior, {"partials": wp.array2d[dtype], **posterior})
        wp.overload(_scatter, {"matrix": scalars, "actor": scalars, "values": scalars, "diagonal": scalars})
        wp.overload(
            _coordinate_predictor,
            {"q": scalars, "v": scalars, "h_arg": scalars, "out": scalars, "vout": scalars, "step": scalars},
        )
        for values in (scalars, vectors):
            wp.overload(step_displacement, {"x": values, "xn": values, "out": values})
        trial = {
            "accepted_step": scalars,
            "direction": scalars,
            "alpha_arg": scalars,
            "qn": scalars,
            "h_arg": scalars,
            "out": scalars,
            "vout": scalars,
            "step": scalars,
        }
        wp.overload(_coordinate_trial, trial)
        wp.overload(
            _drive_predictor,
            {
                "q": scalars,
                "v": scalars,
                "dt_arg": scalars,
                "out": scalars,
                "vout": scalars,
                "step": scalars,
                "params": wp.array2d[dtype],
                "qt": scalars,
                "vt": scalars,
                "damping": scalars,
                "armature": scalars,
                "joint_force": scalars,
                "force": vectors,
                "mass": scalars,
                "second": matrices,
                "rotations": matrices,
                "jt": vectors2d,
                "jw": vectors2d,
                "contact_force": scalars,
            },
        )
        if dtype == wp.float64:  # an FP32 direction with host scalars on FP64 coordinates
            wp.overload(
                _coordinate_trial, trial | {"direction": wp.array[wp.float32], "alpha_arg": dtype, "h_arg": dtype}
            )


_declare_overloads()
