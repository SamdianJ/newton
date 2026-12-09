# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Assemble each cloth's shell terms in the shared scalar material solve."""

from typing import Any

import numpy as np
import warp as wp

from .cable_system import _gather
from .cloth import ClothObjective
from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _residual(
    step: wp.array[Any],
    vn: wp.array[Any],
    forces: wp.array[wp.vec3],
    gravity: wp.array[wp.vec3],
    world: int,
    mass: wp.array[Any],
    fixed: wp.array[int],
    offsets: wp.array[int],
    entries: wp.array[int],
    local: wp.array2d[Any],
    rounding: wp.array2d[Any],
    rows: wp.array[int],
    dt_arg: Any,
    raw: wp.array[Any],
    absolute: wp.array[Any],
    output: wp.array[Any],
    energy: wp.array[Any],
):
    dt = scalar_value(dt_arg)
    row = wp.tid()
    vertex, axis = row // 3, row % 3
    value = type(dt)(0.0)
    magnitude = type(dt)(0.0)
    for i in range(offsets[row], offsets[row + 1]):
        entry = entries[i]
        value += local[entry // 18, entry % 18]
        magnitude += rounding[entry // 18, entry % 18]
    force = type(dt)(forces[vertex][axis]) + mass[vertex] * type(dt)(gravity[world][axis])
    displacement = step[vertex][axis]
    difference = displacement - dt * vn[vertex][axis]
    value -= force
    magnitude += wp.abs(force)
    e = -force * displacement
    if fixed[vertex] == 0:
        value += mass[vertex] * difference / (dt * dt)
        magnitude += wp.abs(mass[vertex] * difference / (dt * dt))
        e += type(dt)(0.5) * mass[vertex] * difference * difference / (dt * dt)
    raw[row] = value
    absolute[row] = magnitude
    energy[row] = e
    if rows[row] >= 0:
        output[rows[row]] = value


@wp.kernel
def _tangent(
    entries: wp.array[int],
    mass: wp.array[Any],
    matrix: wp.array3d[Any],
    dt_arg: Any,
    offset: int,
    output: wp.array[Any],
):
    dt = scalar_value(dt_arg)
    i = wp.tid()
    entry = entries[i]
    value = output.dtype(0.0)
    if entry < 0:
        value = mass[-entry - 1] / (dt * dt)
    else:
        value = matrix[entry // 324, (entry % 324) // 18, entry % 18]
    output[offset + i] = value


@wp.kernel
def _candidate(
    ids: wp.array[int],
    rows: wp.array[int],
    accepted: wp.array[Any],
    original: wp.array[Any],
    velocity: wp.array[Any],
    delta: wp.array[Any],
    alpha_arg: Any,
    dt_arg: Any,
    predict: bool,
    fallback: bool,
    path_status: wp.array[int],
    trial: wp.array[Any],
    trial_velocity: wp.array[Any],
    trial_step: wp.array[Any],
):
    """Advance the exact step displacement; positions and velocity are formed once from it."""
    alpha = scalar_value(alpha_arg)
    dt = scalar_value(dt_arg)
    i = wp.tid()
    if fallback and path_status[0] == 0:
        return
    p = ids[i]
    step = type(original[0])()
    if rows[3 * i] >= 0:
        step = accepted[p]
        if predict:
            step = dt * velocity[p]
        elif alpha != type(dt)(0.0):
            for axis in range(3):
                step[axis] += alpha * type(dt)(delta[rows[3 * i + axis]])
    trial_step[p] = step
    trial[p] = original[p] + step
    trial_velocity[p] = step / dt


@wp.kernel
def _path(
    triangles: wp.array2d[int],
    ids: wp.array[int],
    original: wp.array[Any],
    accepted: wp.array[Any],
    trial: wp.array[Any],
    areas: wp.array2d[Any],
    status: wp.array[int],
):
    face = wp.tid()
    a, b, c = ids[triangles[face, 0]], ids[triangles[face, 1]], ids[triangles[face, 2]]
    e = (original[b] - original[a]) + (accepted[b] - accepted[a])
    f = (original[c] - original[a]) + (accepted[c] - accepted[a])
    de = (trial[b] - trial[a]) - (accepted[b] - accepted[a])
    df = (trial[c] - trial[a]) - (accepted[c] - accepted[a])
    normal = wp.cross(e, f)
    length = wp.length(normal)
    n = normal / length
    linear = wp.dot(n, wp.cross(de, f) + wp.cross(e, df))
    quadratic = wp.dot(n, wp.cross(de, df))
    minimum = wp.min(length, length + linear + quadratic)
    if quadratic > type(length)(0.0):
        t = wp.clamp(-linear / (type(length)(2.0) * quadratic), type(length)(0.0), type(length)(1.0))
        minimum = wp.min(minimum, length + t * (linear + t * quadratic))
    # A positive projection bounds the area away from zero for the entire
    # segment. Conservatively shorten trials leaving this local normal chart.
    if not wp.isfinite(minimum) or minimum <= type(length)(1e-8) * areas[face, 0]:
        wp.atomic_max(status, 0, 1)


class ClothBlock:
    """Own a cloth's immutable maps and local buffers without an inner solve."""

    def __init__(self, obj, actor, *, dtype, device):
        self.reference, self.actor = obj, actor
        self.dtype, self.device = dtype, wp.get_device(device)
        vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        ids = obj["particle_ids"]
        lookup = {p: i for i, p in enumerate(ids)}
        stencils = np.array([[lookup[p] if p >= 0 else -1 for p in face] for face in obj["stencils"]], dtype=np.int32)
        material = np.c_[obj["membrane"][:, ::-1], np.tile(obj["bending"], (len(stencils), 1))]
        self.objective = ClothObjective(obj["positions"], stencils, material, dtype=dtype, device=device)
        rows = np.full(3 * len(ids), -1, dtype=np.int32)
        for i, p in enumerate(actor.dynamic_particle_indices):
            local = lookup[p]
            rows[3 * local : 3 * local + 3] = actor.dof_start + 3 * i + np.arange(3)
        self.rows_host = rows
        self.rows = wp.array(rows, dtype=int, device=device)
        self.ids = wp.array(ids, dtype=int, device=device)
        self.mass = wp.array(obj["mass"], dtype=dtype, device=device)
        self.fixed = wp.array(obj["fixed"], dtype=int, device=device)
        self.step = wp.zeros(len(ids), dtype=vector, device=device)
        self.original_x = wp.zeros_like(self.step)
        self.original_v = wp.zeros_like(self.step)
        self.forces = wp.zeros(len(ids), dtype=wp.vec3, device=device)
        self.raw = wp.zeros(len(rows), dtype=dtype, device=device)
        self.absolute = wp.zeros(len(rows), dtype=dtype, device=device)
        self.external_energy = wp.zeros_like(self.raw)
        contributions = [[] for _ in rows]
        rr, cc, values = [], [], []
        for row, global_row in enumerate(rows):
            if global_row >= 0:
                rr.append(global_row)
                cc.append(global_row)
                values.append(-(row // 3) - 1)
        for face, stencil in enumerate(stencils):
            local_rows = np.array([3 * p + axis if p >= 0 else -1 for p in stencil for axis in range(3)])
            for a, row in enumerate(local_rows):
                if row >= 0:
                    contributions[row].append(18 * face + a)
                    for b, column in enumerate(local_rows):
                        if column >= 0 and rows[row] >= 0 and rows[column] >= 0:
                            rr.append(rows[row])
                            cc.append(rows[column])
                            values.append(face * 324 + a * 18 + b)
        self.offsets = wp.array(np.r_[0, np.cumsum([len(v) for v in contributions])], dtype=int, device=device)
        self.entries = wp.array([v for group in contributions for v in group], dtype=int, device=device)
        self.triplet_rows, self.triplet_columns = np.asarray(rr, dtype=np.int32), np.asarray(cc, dtype=np.int32)
        self.tangent_entries = wp.array(values, dtype=int, device=device)
        self.triplet_offset = 0
        self.path_status = wp.zeros(1, dtype=int, device=device)

    def begin_step(self, original, forces):
        """Freeze inertia and external loads for all trials in the step."""
        for source, target in (
            (original.particle_q, self.original_x),
            (original.particle_qd, self.original_v),
            (forces, self.forces),
        ):
            wp.launch(_gather, self.ids.size, [source, self.ids, target], device=self.device)

    def evaluate(self, step, gravity, dt, complete, *, build_tangent, dt_buffer=None):
        """Combine exact internal forces, external work and positional inertia.

        ``step`` is the state's particle displacement from the step start.
        """
        wp.launch(_gather, self.ids.size, [step, self.ids, self.step], device=self.device)
        self.objective.evaluate(self.original_x, build_tangent=build_tangent, step=self.step)
        wp.launch(
            _residual,
            self.raw.size,
            [
                self.step,
                self.original_v,
                self.forces,
                gravity,
                int(self.reference["world"]),
                self.mass,
                self.fixed,
                self.offsets,
                self.entries,
                self.objective.residual,
                self.objective.rounding,
                self.rows,
                self.dtype(dt) if dt_buffer is None else dt_buffer,
                self.raw,
                self.absolute,
                complete,
                self.external_energy,
            ],
            device=self.device,
        )

    def assemble(self, assembly, dt, *, dt_buffer=None):
        """Retain every free-coordinate shell block and inertia entry."""
        wp.launch(
            _tangent,
            self.tangent_entries.size,
            [
                self.tangent_entries,
                self.mass,
                self.objective.tangent,
                self.dtype(dt) if dt_buffer is None else dt_buffer,
                self.triplet_offset,
                assembly.global_scalar_triplets.values,
            ],
            device=self.device,
        )

    def candidate(
        self,
        accepted_step,
        original,
        trial,
        trial_step,
        delta,
        alpha,
        dt,
        *,
        predict=False,
        fallback=False,
        dt_buffer=None,
        alpha_buffer=None,
    ):
        """Update free positions in the common trial and retain prescribed vertices.

        The trial step displacement is advanced exactly from the accepted one,
        and the trial positions and velocities are formed from it.
        """
        wp.launch(
            _candidate,
            self.ids.size,
            [
                self.ids,
                self.rows,
                accepted_step,
                original.particle_q,
                original.particle_qd,
                delta,
                self.dtype(alpha) if alpha_buffer is None else alpha_buffer,
                self.dtype(dt) if dt_buffer is None else dt_buffer,
                predict,
                fallback,
                self.path_status,
                trial.particle_q,
                trial.particle_qd,
                trial_step,
            ],
            device=self.device,
        )

    def check_path(self, original, accepted_step, trial_step, flags):
        """Reject triangle collapse along the entire actual trial segment."""
        wp.launch(
            _path,
            self.objective.stencils.shape[0],
            [
                self.objective.stencils,
                self.ids,
                original.particle_q,
                accepted_step,
                trial_step,
                self.objective.areas,
                flags,
            ],
            device=self.device,
        )


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        scalars2d = wp.array2d[dtype]
        scalars3d = wp.array3d[dtype]
        # Step parameters (``*_arg``) are host scalars or one-element device arrays, see ``scalar_value``.
        for dt in (dtype, scalars):
            wp.overload(
                _residual,
                {
                    "step": vectors,
                    "vn": vectors,
                    "mass": scalars,
                    "local": scalars2d,
                    "rounding": scalars2d,
                    "dt_arg": dt,
                    "raw": scalars,
                    "absolute": scalars,
                    "output": scalars,
                    "energy": scalars,
                },
            )
        wp.overload(_tangent, {"mass": scalars, "matrix": scalars3d, "dt_arg": scalars, "output": scalars})
        wp.overload(_path, {"original": vectors, "accepted": vectors, "trial": vectors, "areas": scalars2d})
        candidate = {
            "accepted": vectors,
            "original": vectors,
            "velocity": vectors,
            "delta": scalars,
            "trial": vectors,
            "trial_velocity": vectors,
            "trial_step": vectors,
        }
        for alpha, dt in ((dtype, scalars), (scalars, scalars), (dtype, dtype)):
            wp.overload(_candidate, candidate | {"alpha_arg": alpha, "dt_arg": dt})


_declare_overloads()
