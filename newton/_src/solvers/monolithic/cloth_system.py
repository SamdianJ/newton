# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Assemble the shell terms of all cloths in the shared scalar material solve."""

from typing import Any

import numpy as np
import warp as wp

from .cable_system import _gather
from .cloth import ClothObjective
from .coupled_kernels import _place_on_target
from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _residual(
    step: wp.array[Any],
    vn: wp.array[Any],
    forces: wp.array[wp.vec3],
    gravity: wp.array[wp.vec3],
    worlds: wp.array[int],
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
    force = type(dt)(forces[vertex][axis]) + mass[vertex] * type(dt)(gravity[worlds[vertex]][axis])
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
def _tangent_blocks(
    offsets: wp.array[int],
    entries: wp.array[int],
    vertices: wp.array[int],
    mass: wp.array[Any],
    matrix: wp.array3d[Any],
    dt_arg: Any,
    slots: wp.array[int],
    widths: wp.array[int],
    output: wp.array[Any],
):
    """Sum one vertex pair's 3x3 block over its faces, in face order, and add the inertia of a diagonal block."""
    dt = scalar_value(dt_arg)
    block = wp.tid()
    zero = output.dtype(0.0)
    value = wp.matrix_from_rows(wp.vector(zero, zero, zero), wp.vector(zero, zero, zero), wp.vector(zero, zero, zero))
    for k in range(offsets[block], offsets[block + 1]):
        entry = entries[k]
        face, a, b = entry // 36, 3 * ((entry % 36) // 6), 3 * (entry % 6)
        for i in range(3):
            for j in range(3):
                value[i, j] += matrix[face, a + i, b + j]
    vertex = vertices[block]
    if vertex >= 0:
        inertia = mass[vertex] / (dt * dt)
        for i in range(3):
            value[i, i] += inertia
    first, width = slots[block], widths[block]
    for i in range(3):
        for j in range(3):
            output[first + i * width + j] = value[i, j]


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
    owners: wp.array[int],
    path_status: wp.array[int],
    target: wp.array[Any],
    trial: wp.array[Any],
    trial_velocity: wp.array[Any],
    trial_step: wp.array[Any],
):
    """Advance the exact step displacement; positions and velocity are formed once from it. Fixed vertices sit on
    their targets in the prediction and in every trial."""
    alpha = scalar_value(alpha_arg)
    dt = scalar_value(dt_arg)
    i = wp.tid()
    if fallback and path_status[owners[i]] == 0:
        return
    p = ids[i]
    if rows[3 * i] < 0:
        _place_on_target(p, original, target, dt, trial, trial_velocity, trial_step)
        return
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
    owners: wp.array[int],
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
        # One entry per sheet, or one for all.
        wp.atomic_max(status, wp.min(owners[face], status.shape[0] - 1), 1)


def _part(owner, name, span):
    """A sheet's part of a batch array; the view is kept until the array is replaced."""
    array = getattr(owner.source, name)
    cached = owner.views.get(name)
    if cached is None or cached[0] is not array:
        cached = owner.views[name] = (array, array[span])
    return cached[1]


class _ClothFaces:
    """One sheet's part of the batch's ``ClothObjective``; ``stencils`` index the batch's vertices."""

    def __init__(self, source, faces, index):
        self.source, self.faces, self.views = source, faces, {}
        self.status = slice(index, index + 1)

    stencils = property(lambda self: _part(self, "stencils", self.faces))
    areas = property(lambda self: _part(self, "areas", self.faces))
    materials = property(lambda self: _part(self, "materials", self.faces))
    energy = property(lambda self: _part(self, "energy", self.faces))
    dissipation = property(lambda self: _part(self, "dissipation", self.faces))
    residual = property(lambda self: _part(self, "residual", self.faces))
    rounding = property(lambda self: _part(self, "rounding", self.faces))
    tangent = property(lambda self: _part(self, "tangent", self.faces))
    flags = property(lambda self: _part(self, "flags", self.status))


class ClothBlock:
    """One sheet: its input record and its part of the batch that evaluates all sheets together."""

    def __init__(self, batch, index, reference, actor, rows, vertices, faces):
        self.source = self.batch = batch
        self.index, self.reference, self.actor = index, reference, actor
        self.rows_host, self.views = rows, {}
        self.vertices, self.coordinates = vertices, slice(3 * vertices.start, 3 * vertices.stop)
        self.objective = _ClothFaces(batch.objective, faces, index)

    ids = property(lambda self: _part(self, "ids", self.vertices))
    rows = property(lambda self: _part(self, "rows", self.coordinates))
    raw = property(lambda self: _part(self, "raw", self.coordinates))
    absolute = property(lambda self: _part(self, "absolute", self.coordinates))
    external_energy = property(lambda self: _part(self, "external_energy", self.coordinates))


def _coordinates(stencils, first=0):
    """The 18 coordinates of each stencil, counted from vertex ``first``; -1 where a vertex is missing."""
    vertices = np.repeat(stencils, 3, axis=1).astype(np.int64)
    return np.where(vertices >= 0, 3 * (vertices - first) + np.tile(np.arange(3), stencils.shape[1]), -1)


class ClothBatch:
    """Own the immutable maps and local buffers of all sheets, without an inner solve.

    The sheets lie one after the other in every array, so each kind of term takes one launch whatever the number of
    sheets. A sheet keeps its own prediction status and geometry flag.
    """

    def __init__(self, objects, actors, *, dtype, device):
        self.dtype, self.device = dtype, wp.get_device(device)
        vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        vertex_starts = np.cumsum([0, *(len(obj["particle_ids"]) for obj in objects)])
        face_starts = np.cumsum([0, *(len(obj["stencils"]) for obj in objects)])
        stencils, materials, row_maps = [], [], []
        triplets = []
        for obj, actor, vertex_start, face_start in zip(objects, actors, vertex_starts, face_starts, strict=False):
            lookup = {p: int(vertex_start) + i for i, p in enumerate(obj["particle_ids"])}
            faces = np.array([[lookup[p] if p >= 0 else -1 for p in face] for face in obj["stencils"]], dtype=np.int32)
            stencils.append(faces)
            materials.append(np.c_[obj["membrane"][:, ::-1], np.tile(obj["bending"], (len(faces), 1))])
            rows = np.full(3 * len(lookup), -1, dtype=np.int32)
            for i, p in enumerate(actor.dynamic_particle_indices):
                local = lookup[p] - int(vertex_start)
                rows[3 * local : 3 * local + 3] = actor.dof_start + 3 * i + np.arange(3)
            row_maps.append(rows)
            # The diagonal of the inertia, then the 18 x 18 entries of each face between free coordinates.
            free = np.flatnonzero(rows >= 0)
            triplets.append((rows[free], rows[free], -(int(vertex_start) + free // 3) - 1))
            local = _coordinates(faces, int(vertex_start))
            dofs = np.where(local >= 0, rows[local], -1)
            face, a, b = np.nonzero((dofs[:, :, None] >= 0) & (dofs[:, None, :] >= 0))
            triplets.append((dofs[face, a], dofs[face, b], (int(face_start) + face) * 324 + a * 18 + b))
        counts = np.diff(vertex_starts)
        rows = np.concatenate(row_maps)
        # The places in the residuals of the faces that add to each coordinate, in the order of the faces.
        coordinates = _coordinates(np.concatenate(stencils)).ravel()
        places = np.flatnonzero(coordinates >= 0)
        entries = places[np.argsort(coordinates[places], kind="stable")]
        shares = np.bincount(coordinates[places], minlength=rows.size)
        warp = added = None
        if any("warp" in obj for obj in objects):
            sizes = [len(obj["stencils"]) for obj in objects]
            warp = np.concatenate([obj.get("warp", np.zeros((n, 3))) for obj, n in zip(objects, sizes, strict=True)])
            added = np.concatenate(
                [
                    np.tile(obj.get("added_stiffness", np.zeros(5)), (n, 1))
                    for obj, n in zip(objects, sizes, strict=True)
                ]
            )
        damping = None
        if any("damping" in obj for obj in objects):
            damping = np.concatenate(
                [np.tile(obj.get("damping", np.zeros(4)), (len(obj["stencils"]), 1)) for obj in objects]
            )
        self.objective = ClothObjective(
            np.concatenate([obj["positions"] for obj in objects]),
            np.concatenate(stencils),
            np.concatenate(materials),
            dtype=dtype,
            device=device,
            owners=np.repeat(np.arange(len(objects)), np.diff(face_starts)),
            warp=warp,
            added=added,
            damping=damping,
        )
        self._time_step = None
        self.rows = wp.array(rows, dtype=int, device=device)
        self.ids = wp.array(np.concatenate([obj["particle_ids"] for obj in objects]), dtype=int, device=device)
        self.mass = wp.array(np.concatenate([obj["mass"] for obj in objects]), dtype=dtype, device=device)
        self.fixed = wp.array(np.concatenate([obj["fixed"] for obj in objects]), dtype=int, device=device)
        self.worlds = wp.array(np.repeat([int(obj["world"]) for obj in objects], counts), dtype=int, device=device)
        self.owners = wp.array(np.repeat(np.arange(len(objects)), counts), dtype=int, device=device)
        self.step = wp.zeros(self.ids.size, dtype=vector, device=device)
        self.original_x = wp.zeros_like(self.step)
        self.original_v = wp.zeros_like(self.step)
        self.forces = wp.zeros(self.ids.size, dtype=wp.vec3, device=device)
        self.raw = wp.zeros(rows.size, dtype=dtype, device=device)
        self.absolute = wp.zeros(rows.size, dtype=dtype, device=device)
        self.external_energy = wp.zeros_like(self.raw)
        self.offsets = wp.array(np.r_[0, np.cumsum(shares)], dtype=int, device=device)
        self.entries = wp.array(entries, dtype=int, device=device)
        self.triplet_rows, self.triplet_columns, values = (
            np.concatenate(part).astype(np.int32) for part in zip(*triplets, strict=True)
        )
        self.tangent_entries = wp.array(values, dtype=int, device=device)
        self.triplet_offset = 0
        self._blocks = None
        self.path_status = wp.zeros(len(objects), dtype=int, device=device)
        self._parts = [
            (
                obj,
                actor,
                row_maps[i],
                slice(*map(int, vertex_starts[i : i + 2])),
                slice(*map(int, face_starts[i : i + 2])),
            )
            for i, (obj, actor) in enumerate(zip(objects, actors, strict=True))
        ]

    def tangent_blocks(self):
        """The free vertex pairs coupled by a face or by inertia: ``(rows, columns, offsets, entries, vertices)``.

        ``rows`` and ``columns`` are the first scalar row and column of each pair's 3x3 block. Its contributions
        ``entries[offsets[b]:offsets[b + 1]]`` hold ``36 * face + 6 * i + j`` for the places ``i`` and ``j`` in the
        face's stencil, in face order. ``vertices`` is the vertex of a diagonal block, which has inertia, else -1.
        """
        first = self.rows.numpy()[::3].astype(np.int64)
        free = np.flatnonzero(first >= 0)
        dofs = np.r_[first, -1]  # A missing stencil vertex is -1 and reads the last entry.
        stencils = dofs[self.objective.stencils.numpy()]
        rows, columns = np.repeat(stencils, 6, axis=1).reshape(-1), np.tile(stencils, (1, 6)).reshape(-1)
        entries = np.flatnonzero((rows >= 0) & (columns >= 0))
        size = int(first.max(initial=-1)) + 3
        keys = rows[entries] * size + columns[entries]
        pairs, groups = np.unique(np.r_[first[free] * (size + 1), keys], return_inverse=True)
        groups = groups[len(free) :]
        vertices = np.full(len(pairs), -1, dtype=np.int32)
        vertices[np.searchsorted(pairs, first[free] * (size + 1))] = free
        offsets = np.r_[0, np.cumsum(np.bincount(groups, minlength=len(pairs)))]
        return pairs // size, pairs % size, offsets, entries[np.argsort(groups, kind="stable")], vertices

    def bind_matrix(self, pattern, matrix):
        """Assemble into the constant slots of ``matrix`` (``_MergedScalarBsrReduction``) instead of triplets;
        ``pattern`` is the ``tangent_blocks`` it was built from."""
        arrays = (*pattern[2:], matrix.block_slots, matrix.block_widths)
        self._blocks = tuple(
            a if isinstance(a, wp.array) else wp.array(a, dtype=int, device=self.device) for a in arrays
        )
        self._block_values = matrix.fixed_values

    def blocks(self):
        """One ``ClothBlock`` per sheet; the caller keeps them, since each refers to the batch."""
        return [ClothBlock(self, index, *part) for index, part in enumerate(self._parts)]

    def begin_step(self, original, forces):
        """Freeze inertia and external loads for all trials in the step."""
        for source, target in (
            (original.particle_q, self.original_x),
            (original.particle_qd, self.original_v),
            (forces, self.forces),
        ):
            wp.launch(_gather, self.ids.size, [source, self.ids, target], device=self.device)

    def evaluate(self, step, gravity, dt, complete, *, build_tangent, defer_tangent=False, dt_buffer=None):
        """Combine exact internal forces, external work and positional inertia.

        ``step`` is the state's particle displacement from the step start; ``defer_tangent`` is ``ClothObjective``'s.
        """
        wp.launch(_gather, self.ids.size, [step, self.ids, self.step], device=self.device)
        self._time_step = dt_buffer
        if dt_buffer is None and self.objective.damping is not None:
            self._time_step = wp.array([dt], dtype=self.dtype, device=self.device)
        self.objective.evaluate(
            self.original_x,
            build_tangent=build_tangent,
            defer_tangent=defer_tangent,
            step=self.step,
            dt=self._time_step,
        )
        wp.launch(
            _residual,
            self.raw.size,
            [
                self.step,
                self.original_v,
                self.forces,
                gravity,
                self.worlds,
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

    def _of_step(self, positions, velocities, dt, *, elastic):
        """The dissipation potentials and the residuals per face, elastic terms included or not, of the step of ``dt``
        that ended with these particle positions and velocities. The arrays of the solve stay as they are."""
        source = self.objective
        end, velocity = (wp.zeros_like(self.step) for _ in range(2))
        for particles, vertices in ((positions, end), (velocities, velocity)):
            wp.launch(_gather, self.ids.size, [particles, self.ids, vertices], device=self.device)
        step = velocity.numpy().astype(float) * dt
        start = end.numpy().astype(float) - step
        start, step = (wp.array(a, dtype=self.step.dtype, device=self.device) for a in (start, step))
        residual, rounding = wp.zeros_like(source.residual), wp.zeros_like(source.rounding)
        flags, values = wp.zeros_like(source.flags), None
        geometry = [start, step, source.stencils, source.transforms]
        if elastic:
            outputs = [wp.zeros_like(source.energy), residual, rounding, source.tangent, flags, flags]
            wp.launch(
                source.kernel,
                source.stencils.shape[0],
                [
                    *geometry,
                    source.curvature0,
                    source.areas,
                    source.materials,
                    source.added,
                    source.owners,
                    False,
                    False,
                    False,
                    *outputs,
                ],
                device=self.device,
            )
        if source.damping is not None:
            values = wp.zeros_like(source.dissipation)
            wp.launch(
                source.damping_kernel,
                source.stencils.shape[0],
                [
                    *geometry,
                    source.areas,
                    source.materials,
                    source.added,
                    source.damping,
                    wp.array([dt], dtype=self.dtype, device=self.device),
                    source.owners,
                    False,
                    False,
                    values,
                    residual,
                    rounding,
                    source.tangent,
                    flags,
                    flags,
                ],
                device=self.device,
            )
        broken = np.flatnonzero(flags.numpy())
        if len(broken):
            raise ValueError(f"cloth_inputs[{broken[0]}] has a degenerate triangle in this step")
        return values, residual

    def dissipated_work(self, positions, velocities, dt):
        """The work [J] that damping and drag took out in the step of ``dt`` that ended with these particle positions
        and velocities, per sheet: membrane, bending and drag."""
        work = np.zeros((len(self._parts), 3))
        if self.objective.damping is not None:
            values, _ = self._of_step(positions, velocities, dt, elastic=False)
            # The potentials are quadratic and, for the drag, cubic in the rates.
            np.add.at(work, self.objective.owners.numpy(), values.numpy().astype(float) * (2.0, 2.0, 3.0))
        return work

    def held_forces(self, positions, velocities, dt, gravity, contact):
        """The particles that are fixed and the forces [N] that hold them against the sheet, its weight and the forces
        ``contact`` on all particles, in the step of ``dt`` that ended with these positions and velocities."""
        _, residual = self._of_step(positions, velocities, dt, elastic=True)
        ids, held = self.ids.numpy(), self.fixed.numpy() != 0
        stencils = self.objective.stencils.numpy()
        inside, present = np.zeros((len(ids), 3)), stencils >= 0
        np.add.at(inside, stencils[present], residual.numpy().astype(float).reshape(-1, 6, 3)[present])
        weight = self.mass.numpy().astype(float)[:, None] * np.asarray(gravity, dtype=float)[self.worlds.numpy()]
        return ids[held], (inside - weight - np.asarray(contact, dtype=float)[ids])[held]

    def rebuild_tangent(self, exact):
        """Form the element tangents of the last evaluated configuration again, in the given form."""
        self.objective.evaluate(self.original_x, exact_tangent=exact, step=self.step, dt=self._time_step)

    def assemble(self, assembly, dt, *, dt_buffer=None):
        """Retain every free-coordinate shell block and inertia entry."""
        dt = self.dtype(dt) if dt_buffer is None else dt_buffer
        if self._blocks is not None:
            offsets, entries, vertices, slots, widths = self._blocks
            wp.launch(
                _tangent_blocks,
                vertices.size,
                [
                    offsets,
                    entries,
                    vertices,
                    self.mass,
                    self.objective.tangent,
                    dt,
                    slots,
                    widths,
                    self._block_values,
                ],
                device=self.device,
            )
            return
        wp.launch(
            _tangent,
            self.tangent_entries.size,
            [
                self.tangent_entries,
                self.mass,
                self.objective.tangent,
                dt,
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
        target,
        alpha,
        dt,
        *,
        predict=False,
        fallback=False,
        dt_buffer=None,
        alpha_buffer=None,
    ):
        """Update free positions in the common trial and put the fixed vertices on their ``target``, one position per
        particle.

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
                self.owners,
                self.path_status,
                target,
                trial.particle_q,
                trial.particle_qd,
                trial_step,
            ],
            device=self.device,
        )

    def check_path(self, original, accepted_step, trial_step, flags):
        """Reject triangle collapse along the entire actual trial segment; ``flags`` has one entry per sheet or one
        for all of them."""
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
                self.objective.owners,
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
        for kernel in (_tangent, _tangent_blocks):
            wp.overload(kernel, {"mass": scalars, "matrix": scalars3d, "dt_arg": scalars, "output": scalars})
        wp.overload(_path, {"original": vectors, "accepted": vectors, "trial": vectors, "areas": scalars2d})
        candidate = {
            "accepted": vectors,
            "original": vectors,
            "velocity": vectors,
            "delta": scalars,
            "target": vectors,
            "trial": vectors,
            "trial_velocity": vectors,
            "trial_step": vectors,
        }
        for alpha, dt in ((dtype, scalars), (scalars, scalars), (dtype, dtype)):
            wp.overload(_candidate, candidate | {"alpha_arg": alpha, "dt_arg": dt})


_declare_overloads()
