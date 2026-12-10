# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Gather/scatter a cable's physical terms into the shared scalar solve."""

from typing import Any

import numpy as np
import warp as wp

from .cable import CableObjective
from .material_inputs import _straightens
from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _gather(source: wp.array[Any], ids: wp.array[int], target: wp.array[Any]):
    i = wp.tid()
    target[i] = source[ids[i]]


@wp.kernel
def _residual(
    step: wp.array[Any],
    vn: wp.array[Any],
    theta_step: wp.array[Any],
    torque: wp.array[Any],
    forces: wp.array[wp.vec3],
    gravity: wp.array[wp.vec3],
    world: int,
    mass: wp.array[Any],
    fixed: wp.array[int],
    stretch: wp.array2d[Any],
    stretch_rounding: wp.array2d[Any],
    bend: wp.array2d[Any],
    bend_rounding: wp.array2d[Any],
    rows: wp.array[int],
    dt_arg: Any,
    raw: wp.array[Any],
    absolute: wp.array[Any],
    complete: wp.array[Any],
    external_energy: wp.array[Any],
):
    dt = scalar_value(dt_arg)
    row = wp.tid()
    nv = step.shape[0]
    value = type(dt)(0.0)
    magnitude = type(dt)(0.0)
    energy = type(dt)(0.0)
    if row < 3 * nv:
        vertex, axis = row // 3, row % 3
        for edge in range(wp.max(0, vertex - 1), wp.min(nv - 1, vertex + 1)):
            value += stretch[edge, 3 * (vertex - edge) + axis]
            magnitude += stretch_rounding[edge, 3 * (vertex - edge) + axis]
        for stencil in range(wp.max(0, vertex - 2), wp.min(nv - 2, vertex + 1)):
            value += bend[stencil, 3 * (vertex - stencil) + axis]
            magnitude += bend_rounding[stencil, 3 * (vertex - stencil) + axis]
        applied = type(dt)(forces[vertex][axis]) + mass[vertex] * type(dt)(gravity[world][axis])
        displacement = step[vertex][axis]
        prediction_error = displacement - dt * vn[vertex][axis]
        value -= applied
        magnitude += wp.abs(applied)
        energy -= applied * displacement
        if fixed[vertex] == 0:
            value += mass[vertex] * prediction_error / (dt * dt)
            magnitude += wp.abs(mass[vertex] * prediction_error / (dt * dt))
            energy += type(dt)(0.5) * mass[vertex] * prediction_error * prediction_error / (dt * dt)
    else:
        edge = row - 3 * nv
        for stencil in range(wp.max(0, edge - 1), wp.min(nv - 2, edge + 1)):
            value += bend[stencil, 9 + edge - stencil]
            magnitude += bend_rounding[stencil, 9 + edge - stencil]
        value -= torque[edge]
        magnitude += wp.abs(torque[edge])
        energy = -torque[edge] * theta_step[edge]
    raw[row] = value
    absolute[row] = magnitude
    external_energy[row] = energy
    if rows[row] >= 0:
        complete[rows[row]] = value


@wp.kernel
def _scatter_mass(vertex: wp.array[int], mass: wp.array[Any], dt_arg: Any, offset: int, output: wp.array[Any]):
    dt = scalar_value(dt_arg)
    i = wp.tid()
    output[offset + i] = mass[vertex[i]] / (dt * dt)


@wp.kernel
def _candidate(
    ids: wp.array[int],
    rows: wp.array[int],
    fixed: wp.array[int],
    theta_fixed: wp.array[int],
    theta_offset: int,
    target_x: wp.array[Any],
    target_theta: wp.array[Any],
    accepted_step: wp.array[Any],
    original_x: wp.array[Any],
    original_v: wp.array[Any],
    accepted_theta_step: wp.array[Any],
    original_theta: wp.array[Any],
    delta: wp.array[Any],
    alpha_arg: Any,
    dt_arg: Any,
    predict: bool,
    trial_x: wp.array[Any],
    trial_v: wp.array[Any],
    trial_step: wp.array[Any],
    trial_theta: wp.array[Any],
    trial_theta_step: wp.array[Any],
):
    """Advance the exact position and angle increments; trial values are formed once from them."""
    alpha = scalar_value(alpha_arg)
    dt = scalar_value(dt_arg)
    i = wp.tid()
    nv = ids.shape[0]
    if i < nv:
        p = ids[i]
        x = target_x[p]
        step = x - original_x[p]
        if fixed[i] == 0:
            step = accepted_step[p]
            if predict:
                step = dt * original_v[p]
            else:
                for axis in range(3):
                    step[axis] += alpha * type(dt)(delta[rows[3 * i + axis]])
            x = original_x[p] + step
        trial_x[p] = x
        trial_step[p] = step
        trial_v[p] = step / dt
    if i < nv - 1:
        j = theta_offset + i
        theta = target_theta[j]
        increment = theta - original_theta[j]
        if theta_fixed[i] == 0:
            increment = accepted_theta_step[j]
            if not predict and rows[3 * nv + i] >= 0:
                increment += alpha * type(dt)(delta[rows[3 * nv + i]])
            theta = original_theta[j] + increment
        trial_theta[j] = theta
        trial_theta_step[j] = increment


@wp.kernel
def _publish_frame(
    director: wp.array[Any],
    tangent: wp.array[Any],
    phi: wp.array[Any],
    theta_offset: int,
    phi_offset: int,
    history_director: wp.array[Any],
    history_phi: wp.array[Any],
):
    i = wp.tid()
    # Parallel transport keeps a director unit and normal to its edge only to
    # rounding; the published frame anchors the next step, so project it onto the
    # normal plane of the step's exact edge rather than let the error accumulate.
    d, t = director[i], tangent[i]
    history_director[theta_offset + i] = wp.normalize(d - wp.dot(d, t) * t)
    if i < phi.shape[0]:
        history_phi[phi_offset + i] = phi[i]


@wp.kernel
def _path_domain(
    ids: wp.array[int],
    original: wp.array[Any],
    accepted: wp.array[Any],
    trial: wp.array[Any],
    lengths0: wp.array[Any],
    status: wp.array[int],
):
    i = wp.tid()
    a, b = ids[i], ids[i + 1]
    edge = (original[b] - original[a]) + (accepted[b] - accepted[a])
    change = (trial[b] - trial[a]) - (accepted[b] - accepted[a])
    norm_sq = wp.dot(change, change)
    alpha = type(lengths0[0])(0.0)
    if norm_sq > type(alpha)(0.0):
        alpha = wp.clamp(-wp.dot(edge, change) / norm_sq, type(alpha)(0.0), type(alpha)(1.0))
    minimum = wp.length(edge + alpha * change)
    if not wp.isfinite(minimum) or minimum <= type(alpha)(1e-8) * lengths0[i]:
        wp.atomic_max(status, 0, 1)


class CableBlock:
    """Own immutable topology, local device terms and exact global scalar maps."""

    def __init__(self, obj, actor, *, dtype, device, phi_offset):
        self.reference, self.actor = obj, actor
        self.dtype, self.device = dtype, wp.get_device(device)
        self.vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        self.theta_offset = int(obj["theta_offset"])
        self.phi_offset = phi_offset
        self.objective = CableObjective(
            obj["positions"],
            obj["rest_theta"],
            obj["rest_director"],
            (obj["EA"], obj["bending"], obj["GJ"]),
            dtype=dtype,
            device=device,
            straighten=_straightens(obj["bending"], obj["fixed_theta"]),
        )
        nv = len(obj["particle_ids"])
        rows = np.full(3 * nv + nv - 1, -1, dtype=np.int32)
        local = {p: i for i, p in enumerate(actor.particle_indices)}
        for i, p in enumerate(actor.dynamic_particle_indices):
            rows[3 * local[p] : 3 * local[p] + 3] = actor.dof_start + 3 * i + np.arange(3)
        theta_start = actor.dof_start + 3 * len(actor.dynamic_particle_indices)
        for i, edge in enumerate(actor.free_theta_indices):
            rows[3 * nv + edge - self.theta_offset] = theta_start + i
        self.rows_host = rows
        order = []
        for i in range(nv):
            order.extend(rows[3 * i : 3 * i + 3][rows[3 * i : 3 * i + 3] >= 0])
            if i < nv - 1 and rows[3 * nv + i] >= 0:
                order.append(rows[3 * nv + i])
        self.order = np.asarray(order, dtype=np.int32)
        self.rows = wp.array(rows, dtype=int, device=device)
        self.ids = wp.array(obj["particle_ids"], dtype=int, device=device)
        self.fixed = wp.array(obj["fixed"], dtype=int, device=device)
        self.theta_fixed = wp.array(obj["fixed_theta"], dtype=int, device=device)
        self.mass = wp.array(obj["mass"], dtype=dtype, device=device)
        self.step = wp.zeros(nv, dtype=self.vector, device=device)
        self.original_x = wp.zeros_like(self.step)
        self.original_v = wp.zeros_like(self.step)
        self.forces = wp.zeros(nv, dtype=wp.vec3, device=device)
        self.raw = wp.zeros(len(rows), dtype=dtype, device=device)
        self.absolute = wp.zeros(len(rows), dtype=dtype, device=device)
        self.external_energy = wp.zeros_like(self.raw)
        # Only the lumped mass enters the global triplets; the stretch and
        # bend-twist tangents are applied element by element (cable_operator).
        global_rows, vertices = [], []
        for i in range(nv):
            for axis in range(3):
                if rows[3 * i + axis] >= 0:
                    global_rows.append(rows[3 * i + axis])
                    vertices.append(i)
        global_columns = global_rows
        self.triplet_rows, self.triplet_columns = (
            np.asarray(global_rows, dtype=np.int32),
            np.asarray(global_columns, dtype=np.int32),
        )
        self.mass_vertices = wp.array(np.asarray(vertices, dtype=np.int32), dtype=int, device=device)
        self.triplet_offset = 0

    def begin_step(self, original, forces):
        """Snapshot position/velocity and applied forces once for the step."""
        for source, output in (
            (original.particle_q, self.original_x),
            (original.particle_qd, self.original_v),
            (forces, self.forces),
        ):
            wp.launch(_gather, self.ids.size, [source, self.ids, output], device=self.device)

    def evaluate(
        self, state, step, theta_step, original, torque, gravity, dt, complete, *, build_tangent=True, dt_buffer=None
    ):
        """Evaluate the same frozen frame chart for every current and trial state.

        ``step`` and ``theta_step`` are the state's exact particle and angle
        increments from the step start ``original``. Only an evaluation with
        ``build_tangent`` replaces the element tangents the linear operator reads.
        """
        objective = self.objective
        ne, ni = objective.lengths.size, objective.phi.size
        history, anchor = state._monolithic_coupled, original._monolithic_coupled
        angles = slice(self.theta_offset, self.theta_offset + ne)
        theta_step = theta_step[angles]
        wp.launch(_gather, self.ids.size, [step, self.ids, self.step], device=self.device)
        objective.evaluate_step(
            self.step,
            anchor.cable_theta[angles],
            theta_step,
            self.original_x,
            anchor.cable_ref_director[angles],
            anchor.cable_ref_twist[self.phi_offset : self.phi_offset + ni] if ni else objective.phi,
            tangent=build_tangent,
        )
        wp.launch(
            _residual,
            self.raw.size,
            [
                self.step,
                self.original_v,
                theta_step,
                torque[self.theta_offset : self.theta_offset + ne],
                self.forces,
                gravity,
                int(self.reference["world"]),
                self.mass,
                self.fixed,
                objective.stretch_r,
                objective.stretch_rounding,
                objective.bend_twist_r,
                objective.bend_twist_rounding,
                self.rows,
                self.dtype(dt) if dt_buffer is None else dt_buffer,
                self.raw,
                self.absolute,
                complete,
                self.external_energy,
            ],
            device=self.device,
        )
        if state is not original:
            wp.launch(
                _publish_frame,
                ne,
                [
                    objective.director,
                    objective.tangent,
                    objective.phi,
                    self.theta_offset,
                    self.phi_offset,
                    history.cable_ref_director,
                    history.cable_ref_twist,
                ],
                device=self.device,
            )

    def assemble(self, assembly, dt, *, dt_buffer=None):
        """Write every free vertex's lumped mass into reserved global triplets."""
        wp.launch(
            _scatter_mass,
            self.mass_vertices.size,
            [
                self.mass_vertices,
                self.mass,
                self.dtype(dt) if dt_buffer is None else dt_buffer,
                self.triplet_offset,
                assembly.global_scalar_triplets.values,
            ],
            device=self.device,
        )

    def candidate(
        self,
        accepted_steps,
        original,
        trial,
        trial_steps,
        delta,
        target_x,
        target_theta,
        alpha,
        dt,
        *,
        predict=False,
        dt_buffer=None,
        alpha_buffer=None,
    ):
        """Apply xyz/theta in the same trial, including prescribed boundary values.

        ``accepted_steps`` and ``trial_steps`` are the ``(particle, theta)``
        increments from ``original``; the trial values are formed from them.
        """
        (accepted_step, accepted_theta_step), (trial_step, trial_theta_step) = accepted_steps, trial_steps
        wp.launch(
            _candidate,
            self.ids.size,
            [
                self.ids,
                self.rows,
                self.fixed,
                self.theta_fixed,
                self.theta_offset,
                target_x,
                target_theta,
                accepted_step,
                original.particle_q,
                original.particle_qd,
                accepted_theta_step,
                original._monolithic_coupled.cable_theta,
                delta,
                self.dtype(alpha) if alpha_buffer is None else alpha_buffer,
                self.dtype(dt) if dt_buffer is None else dt_buffer,
                predict,
                trial.particle_q,
                trial.particle_qd,
                trial_step,
                trial._monolithic_coupled.cable_theta,
                trial_theta_step,
            ],
            device=self.device,
        )

    def check_path(self, original, accepted_step, trial_step, flags):
        """Reject an edge collapse anywhere along the actual line-search segment."""
        wp.launch(
            _path_domain,
            self.ids.size - 1,
            [self.ids, original.particle_q, accepted_step, trial_step, self.objective.lengths0, flags],
            device=self.device,
        )


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        scalars2d = wp.array2d[dtype]
        wp.overload(_gather, {"source": vectors, "target": vectors})
        wp.overload(
            _residual,
            {
                "step": vectors,
                "vn": vectors,
                "theta_step": scalars,
                "torque": scalars,
                "mass": scalars,
                "stretch": scalars2d,
                "stretch_rounding": scalars2d,
                "bend": scalars2d,
                "bend_rounding": scalars2d,
                "dt_arg": scalars,
                "raw": scalars,
                "absolute": scalars,
                "complete": scalars,
                "external_energy": scalars,
            },
        )
        wp.overload(_scatter_mass, {"mass": scalars, "dt_arg": scalars, "output": scalars})
        # Step parameters (``*_arg``) are host scalars or one-element device arrays, see ``scalar_value``.
        for alpha in (dtype, scalars):
            wp.overload(
                _candidate,
                {
                    "target_x": vectors,
                    "target_theta": scalars,
                    "accepted_step": vectors,
                    "original_x": vectors,
                    "original_v": vectors,
                    "accepted_theta_step": scalars,
                    "original_theta": scalars,
                    "delta": scalars,
                    "alpha_arg": alpha,
                    "dt_arg": scalars,
                    "trial_x": vectors,
                    "trial_v": vectors,
                    "trial_step": vectors,
                    "trial_theta": scalars,
                    "trial_theta_step": scalars,
                },
            )
        wp.overload(
            _publish_frame,
            {
                "director": vectors,
                "tangent": vectors,
                "phi": scalars,
                "history_director": vectors,
                "history_phi": scalars,
            },
        )
        wp.overload(_path_domain, {"original": vectors, "accepted": vectors, "trial": vectors, "lengths0": scalars})


_declare_overloads()
