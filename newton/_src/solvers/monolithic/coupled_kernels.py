# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device assembly and publication primitives for the private joint/particle path."""

from typing import Any

import warp as wp

from .articulation import _packed_column
from .numeric_parameters import scalar_value
from .tet_rows import particle_row, row_scalar


@wp.kernel
def restart_joints(
    qn: wp.array[Any],
    world: wp.array[int],
    selected: wp.array[int],
    joint_q: wp.array[Any],
    joint_qd: wp.array[Any],
    step: wp.array[Any],
):
    """Put the tree coordinates of the selected worlds back to the step start, at rest."""
    i = wp.tid()
    if selected[world[i]] != 0:
        joint_q[i] = qn[i]
        joint_qd[i] = joint_qd.dtype(0.0)
        step[i] = step.dtype(0.0)


@wp.kernel(module="unique", module_options={"fuse_fp": False})
def freeze_step_forces(
    body_f: wp.array[wp.spatial_vector],
    gravity: wp.array[wp.vec3],
    mass: wp.array[Any],
    worlds: wp.array[int],
    bodies: wp.array[int],
    dofs: wp.array[int],
    joint_f: wp.array[float],
    target_q: wp.array[float],
    target_qd: wp.array[float],
    force: wp.array[Any],
    joint_force: wp.array[Any],
    dof_world: wp.array[int],
    target_world: wp.array[int],
    body_world: wp.array[int],
    status: wp.array2d[int],
):
    """Freeze the step's joint and body forces; flag an invalid input in the world of its element.

    Status columns: nonfinite ``joint_f``, ``joint_target_q``, ``joint_target_qd``; nonfinite
    gravity or body force, or a body torque. ``gravity`` holds one element per world.
    """
    i = wp.tid()
    if i < joint_f.shape[0]:
        if not wp.isfinite(joint_f[i]):
            wp.atomic_max(status, dof_world[i], 0, 1)
    if i < target_q.shape[0]:
        if not wp.isfinite(target_q[i]):
            wp.atomic_max(status, target_world[i], 1, 1)
    if i < target_qd.shape[0]:
        if not wp.isfinite(target_qd[i]):
            wp.atomic_max(status, dof_world[i], 2, 1)
    if i < dofs.shape[0]:
        joint_force[i] = type(joint_force[0])(joint_f[dofs[i]])
    if i < gravity.shape[0]:
        if not wp.isfinite(gravity[i]):
            wp.atomic_max(status, wp.min(i, status.shape[0] - 1), 3, 1)
    if i < bodies.shape[0]:
        body = bodies[i]
        f = body_f[body]
        if not wp.isfinite(f) or f[3] != 0.0 or f[4] != 0.0 or f[5] != 0.0:
            wp.atomic_max(status, body_world[body], 3, 1)
        g = gravity[worlds[body]]
        external = type(force[0])(type(mass[0])(f[0]), type(mass[0])(f[1]), type(mass[0])(f[2]))
        acceleration = type(force[0])(type(mass[0])(g[0]), type(mass[0])(g[1]), type(mass[0])(g[2]))
        force[i] = external + mass[i] * acceleration


@wp.kernel
def particle_trial(
    accepted: wp.array[Any],
    xn: wp.array[Any],
    mapping: wp.array[int],
    direction: wp.array[Any],
    x_start: int,
    x_step: wp.vec2i,
    alpha_arg: Any,
    dt_arg: Any,
    out: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Advance the step displacement of dynamic tet particles; positions are formed once from it."""
    alpha = scalar_value(alpha_arg)
    dt = scalar_value(dt_arg)
    i = wp.tid()
    j = mapping[i]
    out[i] = xn[i]
    velocity[i] = type(xn[0])(0.0)
    displacement[i] = type(xn[0])(0.0)
    if j >= 0:
        row = particle_row(x_start, j, x_step)
        delta = type(xn[0])(
            type(dt)(direction[row]),
            type(dt)(direction[row + 1]),
            type(dt)(direction[row + 2]),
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
    out: wp.array[Any],
    velocity: wp.array[Any],
    displacement: wp.array[Any],
):
    """Predict the step displacement dt v_n of dynamic tet particles."""
    dt = scalar_value(dt_arg)
    i = wp.tid()
    out[i] = xn[i]
    velocity[i] = type(xn[0])(0.0)
    displacement[i] = type(xn[0])(0.0)
    if mapping[i] >= 0:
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
    x_step: wp.vec2i,
    out: wp.array[Any],
):
    i = wp.tid()
    value = type(dt)(0.0)
    local = q_local[i]
    scalar = row_scalar(x_start, i, x_step, 3 * ids.shape[0])
    if local >= 0:
        value = armature[local]
        for body in range(dof_body_starts[local], dof_body_ends[local]):
            inertia = wp.trace(second[body]) * wp.identity(n=3, dtype=type(dt)) - second[body]
            world = rotations[body] * inertia * wp.transpose(rotations[body])
            entry = jac_offsets[body] + local - body_dof_starts[body]
            t, w = _packed_column(jt, entry), _packed_column(jw, entry)
            value += mass[body] * wp.dot(t, t) + wp.dot(w, world * w)
    elif scalar >= 0:
        value = type(dt)(particle_mass[ids[scalar / 3]])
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
):
    row = wp.tid()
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
