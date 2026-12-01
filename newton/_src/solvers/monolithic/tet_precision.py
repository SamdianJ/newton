# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native FP64/FP32 tet E/r from the formula source shared with the tangent assembly."""

import math
import warnings
from typing import Any

import numpy as np
import warp as wp

from .convergence import abs3
from .numeric_parameters import scalar_value
from .reductions import SegmentedReduction
from .residual import _accumulate_rows, _row_gather_map
from .tet_common import TetPhysicsWorkspace, _tet_worlds, _validate_candidate_particles, validate_tet_scope
from .tet_material import (
    _cofactor_offset,
    _energy_stress_from,
    _stress_operands,
    _volume_change,
    _volumetric_modulus,
)


@wp.kernel
def _difference(x: wp.array[Any], xn: wp.array[Any], displacement: wp.array[Any]):
    i = wp.tid()
    displacement[i] = x[i] - xn[i]


@wp.kernel
def _particles(
    dx: wp.array[Any],
    vn: wp.array[Any],
    forces: wp.array[wp.vec3],
    gravity: wp.array[wp.vec3],
    worlds: wp.array[int],
    ids: wp.array[int],
    mass: wp.array[float],
    row_mass: wp.array[float],
    consistent: bool,
    dt_arg: Any,
    residual: wp.array[Any],
    absolute: wp.array[Any],
    parts: wp.array2d[Any],
    particle_world: wp.array[int],
    flags: wp.array[int],
):
    dt = scalar_value(dt_arg)
    i = wp.tid()
    p = ids[i]
    world = worlds[p]
    if world < 0:
        world = gravity.shape[0] - 1
    displacement = dx[p]
    delta = displacement - dt * vn[p]
    applied = type(dt)(row_mass[p]) * type(dx[0])(gravity[world]) + type(dx[0])(forces[p])
    r = -applied
    magnitude = abs3(applied)
    inertia = type(dt)(0.0)
    if not consistent:
        r += type(dt)(mass[p]) * delta / (dt * dt)
        magnitude += abs3(type(dt)(mass[p]) * delta / (dt * dt))
        inertia = type(dt)(0.5) * type(dt)(mass[p]) * wp.dot(delta, delta) / (dt * dt)
    external = -wp.dot(applied, displacement)
    residual[i] = r
    absolute[i] = magnitude
    if not wp.isfinite(inertia) or not wp.isfinite(external) or not wp.isfinite(wp.length(r)):
        wp.atomic_max(flags, particle_world[i], 2)
    parts[0, i] = inertia
    parts[1, i] = external


@wp.kernel
def _world_min_det(tet_min_det: wp.array[Any], world_of_tet: wp.array[int], min_det: wp.array[Any]):
    k = wp.tid()
    wp.atomic_min(min_det, world_of_tet[k], tet_min_det[k])


@wp.kernel
def _elements(
    xn: wp.array[Any],
    dx: wp.array[Any],
    vn: wp.array[Any],
    indices: wp.array2d[int],
    poses: wp.array[wp.mat33],
    materials: wp.array2d[float],
    mapping: wp.array[int],
    coefficients: wp.array[float],
    material: int,
    consistent: bool,
    dt_arg: Any,
    guard: Any,
    terms: wp.array[Any],
    absolute_terms: wp.array[Any],
    parts: wp.array2d[Any],
    tet_world: wp.array[int],
    min_det: wp.array[Any],
    flags: wp.array[int],
):
    dt = scalar_value(dt_arg)
    e = wp.tid()
    pose = wp.matrix(poses[e], shape=(3, 3), dtype=type(dt))
    # Displacement gradient h = F - I from the step-start edges plus the step
    # displacement: within a step it carries neither the rounding of absolute
    # candidate positions nor a cancellation against the identity.
    n0, n1, n2, n3 = indices[e, 0], indices[e, 1], indices[e, 2], indices[e, 3]
    start = wp.matrix_from_cols(xn[n1] - xn[n0], xn[n2] - xn[n0], xn[n3] - xn[n0]) * pose
    step = wp.matrix_from_cols(dx[n1] - dx[n0], dx[n2] - dx[n0], dx[n3] - dx[n0]) * pose
    h = (start - wp.identity(n=3, dtype=type(dt))) + step
    f = start + step
    det = wp.determinant(f)
    if not wp.isfinite(det):
        wp.atomic_max(flags, tet_world[e], 2)
        return
    # One minimum per world; a minimum does not depend on the order of its updates.
    wp.atomic_min(min_det, tet_world[e], det)
    if det < guard:
        wp.atomic_max(flags, tet_world[e], 1)
        return
    volume = type(dt)(1.0) / (type(dt)(6.0) * wp.determinant(pose))
    mu, lam = type(dt)(materials[e, 0]), type(dt)(materials[e, 1])
    # det F - 1 from its step-start value plus the step's exact change: a nearly
    # incompressible element's volumetric stress then rounds with the step, not
    # with the strain, and its bound stays below small loads.
    d, d_size = _volume_change(start - wp.identity(n=3, dtype=type(dt)), step)
    energy, stress = _energy_stress_from(h, d, volume, mu, lam, material)
    c1 = _cofactor_offset(h)
    cofactor = wp.identity(n=3, dtype=type(dt)) + c1
    # The step's rounding of d, plus the rounding of the stress terms, which
    # follow h (rotation included) rather than the possibly cancelled stress.
    operands = _stress_operands(h, c1, d, mu, lam, material)
    stress_bound = wp.matrix(shape=(3, 3), dtype=type(dt))
    scale = volume * _volumetric_modulus(mu, lam, material) * d_size
    for i in range(3):
        for j in range(3):
            stress_bound[i, j] = scale * wp.abs(cofactor[i, j]) + volume * operands[i, j]
    if not wp.isfinite(energy) or not wp.isfinite(wp.ddot(stress, stress)):
        wp.atomic_max(flags, tet_world[e], 2)
        return
    inertia = type(dt)(0.0)
    for a in range(4):
        ia = indices[e, a]
        gradient = type(dx[0])(0.0)
        if a == 0:
            gradient = -type(dx[0])(
                pose[0, 0] + pose[1, 0] + pose[2, 0],
                pose[0, 1] + pose[1, 1] + pose[2, 1],
                pose[0, 2] + pose[1, 2] + pose[2, 2],
            )
        else:
            gradient = type(dx[0])(pose[a - 1, 0], pose[a - 1, 1], pose[a - 1, 2])
        r = stress * gradient
        magnitude = abs3(r) + stress_bound * abs3(gradient)
        da = dx[ia] - dt * vn[ia]
        if consistent:
            for b in range(4):
                ib = indices[e, b]
                db = dx[ib] - dt * vn[ib]
                weight = type(dt)(coefficients[e])
                if a == b:
                    weight *= type(dt)(2.0)
                r += weight * db / (dt * dt)
                magnitude += abs3(weight * db / (dt * dt))
                inertia += weight * wp.dot(da, db) / (type(dt)(2.0) * dt * dt)
        if mapping[ia] >= 0:
            terms[4 * e + a] = r
            absolute_terms[4 * e + a] = magnitude
    if not wp.isfinite(inertia):
        wp.atomic_max(flags, tet_world[e], 2)
    parts[0, e] = inertia
    parts[1, e] = energy


@wp.kernel
def _combine_parts(particle: wp.array2d[Any], element: wp.array2d[Any], parts: wp.array[Any]):
    # Sums are indexed [world, metric]; the three parts of world w are stored at 3 w.
    w = wp.tid()
    parts[3 * w] = particle[w, 0] + element[w, 0]
    parts[3 * w + 1] = element[w, 1]
    parts[3 * w + 2] = particle[w, 1]


@wp.kernel
def _finite(residual: wp.array[Any], particle_world: wp.array[int], flags: wp.array[int]):
    i = wp.tid()
    if not wp.isfinite(wp.length(residual[i])):
        wp.atomic_max(flags, particle_world[i], 2)


def _particle_worlds(indices, tet_world, ids, particle_count, world_count):
    """Return the world of every dynamic particle: the world of the tets that contain it."""
    if world_count == 1:
        return np.zeros(len(ids), dtype=np.int32)
    world = np.full(particle_count, -1, dtype=np.int32)
    for node in range(4):
        world[indices[:, node]] = tet_world
    for node in range(4):
        mixed = np.flatnonzero(world[indices[:, node]] != tet_world)
        if mixed.size:
            tet = int(mixed[0])
            particle = int(indices[tet, node])
            first, second = sorted((int(tet_world[tet]), int(world[particle])))
            raise ValueError(f"Particle {particle} belongs to tets of worlds {first} and {second}")
    result = world[np.asarray(ids)]
    if np.any(result < 0):
        raise ValueError(f"Dynamic particle {int(ids[np.flatnonzero(result < 0)[0]])} belongs to no tet of a world")
    return result


class TetObjective:
    """Own native E/r scratch; input coordinates and step history remain read-only."""

    RUN_WARNING_RATIO = 4
    """Contiguous element runs per tet above which construction warns (several tets only)."""

    def __init__(
        self,
        model,
        *,
        material_model,
        mass_mode,
        density=None,
        dtype=wp.float64,
        actor=None,
        allow_cloth=False,
        tet_world=None,
        world_count=1,
        element_tet=None,
    ):
        """``element_tet`` (tet number of each element) enables the per-tet min det F of several tets.

        With one tet it is None: ``tet_min_det_f`` stays None, the element kernel runs once over all elements and
        writes ``min_det_f``, as before. With several tets the element kernel runs once per contiguous run of
        elements of one tet (one launch per run, so an element order that alternates between tets costs one launch
        per element) and writes ``tet_min_det_f`` per tet; ``min_det_f`` of a world is then the minimum of
        ``tet_min_det_f`` over its tets, taken on the device. More than ``RUN_WARNING_RATIO`` runs per tet raises
        a RuntimeWarning. With several worlds the tets are numbered world by world and every tet lies in one
        world; ``tet_min_det_f`` then holds one minimum per (world, tet)."""
        if dtype not in (wp.float64, wp.float32):
            raise ValueError("Tet E/r requires float64 or float32")
        self.dtype = dtype
        self.vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        ids = (
            np.flatnonzero(model.particle_inv_mass.numpy() > 0)
            if actor is None
            else np.asarray(actor.dynamic_particle_indices)
        ).astype(np.int32)
        mapping = np.full(model.particle_count, -1, dtype=np.int32)
        mapping[ids] = np.arange(len(ids))
        validate_tet_scope(
            model,
            dynamic_particle_ids=ids,
            particle_to_dynamic=mapping,
            allow_cloth=allow_cloth,
            world_count=world_count,
        )
        if 4 * model.tet_count >= 2**31:
            raise ValueError("Tet residual contribution capacity exceeds int32")
        self.model = model
        self.physics = TetPhysicsWorkspace(
            model,
            material_model=material_model,
            mass_mode=mass_mode,
            density=density,
            particle_ids=None if actor is None else actor.particle_indices,
        )
        self.ids = wp.array(ids, dtype=int, device=model.device)
        self.mapping = wp.array(mapping, dtype=int, device=model.device)
        self._residual_offsets, self._residual_slots = _row_gather_map(
            mapping[self.physics.indices.numpy().ravel()], len(ids), model.device
        )
        self._residual_terms = wp.zeros(4 * model.tet_count, dtype=self.vector, device=model.device)
        self._absolute_terms = wp.zeros(4 * model.tet_count, dtype=self.vector, device=model.device)
        self.residual = wp.zeros(len(ids), dtype=self.vector, device=model.device)
        self.absolute = wp.zeros(len(ids), dtype=self.vector, device=model.device)
        # World of every element (all in world 0 by default); validated before anything is sized by the count.
        self.tet_world = _tet_worlds(tet_world, model.tet_count, world_count, model.device)
        self.world_count = int(world_count)
        labels = model.particle_world.numpy()[self.physics.indices.numpy()[:, 0]]
        differ = np.flatnonzero(labels != self.tet_world.numpy())
        if len(np.unique(labels)) > 1 and differ.size:
            element = int(differ[0])
            raise ValueError(
                f"tet_world differs from Model.particle_world: element {element} is in world "
                f"{int(self.tet_world.numpy()[element])} of tet_world and world {int(labels[element])} of the Model"
            )
        # Inertial, elastic and external energy of each world, three entries per world.
        self.parts = wp.zeros(3 * self.world_count, dtype=self.dtype, device=model.device)
        # Per-particle (inertia, external) and per-element (inertia, elastic)
        # energies reduce in a fixed order rather than by atomic accumulation.
        self._particle_parts = wp.zeros((2, len(ids)), dtype=self.dtype, device=model.device)
        self._element_parts = wp.zeros((2, model.tet_count), dtype=self.dtype, device=model.device)
        # Each world's sums follow a tree fixed by its own particles and elements: chunks in their
        # order, then the chunk sums in order. The arrays are direct attributes so that they join graph keys.
        particle_world = _particle_worlds(
            self.physics.indices.numpy(), self.tet_world.numpy(), ids, model.particle_count, self.world_count
        )
        for prefix, size, worlds in (
            ("_particle", len(ids), particle_world),
            ("_element", model.tet_count, self.tet_world.numpy()),
        ):
            reduction = SegmentedReduction(
                size,
                [np.flatnonzero(worlds == world) for world in range(self.world_count)],
                2,
                dtype=self.dtype,
                device=model.device,
            )
            setattr(self, prefix + "_reduction", reduction)
            for name, array in zip(
                ("rows", "starts", "ends", "offsets", "partials", "sums"), reduction.buffers(), strict=True
            ):
                setattr(self, f"{prefix}_{name}", array)
        # Smallest det F of each world.
        self.min_det_f = wp.zeros(self.world_count, dtype=self.dtype, device=model.device)
        # One failure flag per world, and the world of every dynamic particle for the kernels that flag by particle.
        self.flags = wp.zeros(self.world_count, dtype=int, device=model.device)
        self._particle_world = wp.array(particle_world, dtype=int, device=model.device)
        self._difference = wp.zeros(model.particle_count, dtype=self.vector, device=model.device)
        self.tet_min_det_f, self._element_runs = None, ()
        if element_tet is not None:
            element_tet = np.asarray(element_tet, dtype=np.int32)
            if element_tet.shape != (model.tet_count,) or element_tet.min(initial=0) < 0:
                raise ValueError("element_tet requires one nonnegative tet number per element")
            self.tet_min_det_f = wp.zeros(int(element_tet.max()) + 1, dtype=self.dtype, device=model.device)
            # World of each tet k: the tet's smallest det F enters the minimum of that world. A tet lies in one
            # world, so its slot is the minimum of one (world, tet).
            element_world = self.tet_world.numpy()
            world_of_tet = np.zeros(self.tet_min_det_f.size, dtype=np.int32)
            world_of_tet[element_tet] = element_world
            split = np.flatnonzero(world_of_tet[element_tet] != element_world)
            if split.size:
                k = int(element_tet[split[0]])
                worlds = sorted({int(w) for w in element_world[element_tet == k]})
                raise ValueError(f"Tet {k} has elements in worlds {worlds}; a tet lies in one world")
            self._world_of_tet = wp.array(world_of_tet, dtype=int, device=model.device)
            # A run writes its minimum to its tet's one slot, whatever the world: slot 0 of the view it is given.
            run_slot = self.tet_world if self.world_count == 1 else wp.zeros_like(self.tet_world)
            # Several tets: ``_elements`` runs once per contiguous element run of one tet, on views of the
            # element arrays, with that tet's min det F slot as its ``min_det``. The guard flag and the per-tet
            # minimum then come from the same det F in the same kernel; ``_elements`` itself is unchanged.
            physics, runs, start = self.physics, [], 0
            for end in range(1, model.tet_count + 1):
                if end == model.tet_count or element_tet[end] != element_tet[start]:
                    k = int(element_tet[start])
                    runs.append(
                        (
                            end - start,
                            physics.indices[start:end],
                            physics.poses[start:end],
                            physics.materials[start:end],
                            physics.coefficients[start:end],
                            self._residual_terms[4 * start : 4 * end],
                            self._absolute_terms[4 * start : 4 * end],
                            self._element_parts[:, start:end],
                            run_slot[start:end],
                            self.tet_min_det_f[k : k + 1],
                            # A run indexes its outputs by slot 0 with several worlds: the failure flag it is
                            # given is that of the tet's world. One world keeps the whole array.
                            self.flags
                            if self.world_count == 1
                            else self.flags[int(world_of_tet[k]) : int(world_of_tet[k]) + 1],
                        )
                    )
                    start = end
            self._element_runs = tuple(runs)
            if len(runs) > self.RUN_WARNING_RATIO * len(set(element_tet.tolist())):
                warnings.warn(
                    f"The tet elements form {len(runs)} contiguous runs for {len(set(element_tet.tolist()))} tets "
                    f"(more than {self.RUN_WARNING_RATIO} per tet); the element kernel launches once per run. "
                    "Add each tet body's elements contiguously to the Model to avoid the extra launches.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def evaluate(self, x, xn, vn, forces, gravity, *, dt, min_det_f_guard=0.2, displacement=None, dt_buffer=None):
        """Evaluate directly in the selected dtype, without promoting a rounded residual.

        Inertia and element edges use the step displacement ``x - xn``. A caller
        that tracks it exactly passes ``displacement``; otherwise it is formed
        from the rounded candidate positions ``x``.
        """
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(min_det_f_guard) or min_det_f_guard <= 0:
            raise ValueError("dt and detF guard must be finite and positive")
        native = np.float64 if self.dtype == wp.float64 else np.float32
        with np.errstate(over="ignore", under="ignore"):
            dt, min_det_f_guard = native(dt), native(min_det_f_guard)
        if not np.isfinite([dt, min_det_f_guard]).all() or dt <= 0 or min_det_f_guard <= 0:
            raise ValueError("dt and detF guard must be representable and positive in the selected dtype")
        derived = displacement is None
        for value, dtype, shape in (
            (x, self.vector, (self.model.particle_count,)),
            (xn, self.vector, (self.model.particle_count,)),
            (self._difference if derived else displacement, self.vector, (self.model.particle_count,)),
            (vn, self.vector, (self.model.particle_count,)),
            (forces, wp.vec3, (self.model.particle_count,)),
            (gravity, wp.vec3, self.model.gravity.shape),
        ):
            if not isinstance(value, wp.array) or (value.dtype, value.shape, value.device) != (
                dtype,
                shape,
                self.model.device,
            ):
                raise ValueError("Incompatible native tet inputs")
        if (self.min_det_f.shape, self.tet_world.shape) != ((self.world_count,), (self.model.tet_count,)):
            raise ValueError(
                f"Tet det F storage has shapes {self.min_det_f.shape} and {self.tet_world.shape}, "
                f"expected ({self.world_count},) and ({self.model.tet_count},)"
            )
        if derived:
            displacement = self._difference
            wp.launch(_difference, x.size, [x, xn, displacement], device=self.model.device)
        physics = self.physics
        self.flags.zero_()
        self._element_parts.zero_()
        self._residual_terms.zero_()
        self._absolute_terms.zero_()
        self.min_det_f.fill_(float("inf"))
        wp.launch(
            _validate_candidate_particles,
            (self.model.tet_count, 4),
            [x, xn, vn, forces, physics.indices, self.mapping, self.tet_world, self.flags],
            device=self.model.device,
        )
        wp.launch(
            _particles,
            self.ids.size,
            [
                displacement,
                vn,
                forces,
                gravity,
                physics.worlds,
                self.ids,
                physics.mass,
                physics.row_mass,
                physics.mass_mode == "consistent",
                self.dtype(dt) if dt_buffer is None else dt_buffer,
                self.residual,
                self.absolute,
                self._particle_parts,
                self._particle_world,
                self.flags,
            ],
            device=self.model.device,
        )
        if not self._element_runs:
            wp.launch(
                _elements,
                self.model.tet_count,
                [
                    xn,
                    displacement,
                    vn,
                    physics.indices,
                    physics.poses,
                    physics.materials,
                    self.mapping,
                    physics.coefficients,
                    int(physics.material_model == "smith_log_stabilized"),
                    physics.mass_mode == "consistent",
                    self.dtype(dt) if dt_buffer is None else dt_buffer,
                    self.dtype(min_det_f_guard),
                    self._residual_terms,
                    self._absolute_terms,
                    self._element_parts,
                    self.tet_world,
                    self.min_det_f,
                    self.flags,
                ],
                device=self.model.device,
            )
        else:
            self.tet_min_det_f.fill_(float("inf"))
            for (
                count,
                indices,
                poses,
                materials,
                coefficients,
                terms,
                absolute,
                parts,
                worlds,
                slot,
                flags,
            ) in self._element_runs:
                wp.launch(
                    _elements,
                    count,
                    [
                        xn,
                        displacement,
                        vn,
                        indices,
                        poses,
                        materials,
                        self.mapping,
                        coefficients,
                        int(physics.material_model == "smith_log_stabilized"),
                        physics.mass_mode == "consistent",
                        self.dtype(dt) if dt_buffer is None else dt_buffer,
                        self.dtype(min_det_f_guard),
                        terms,
                        absolute,
                        parts,
                        worlds,
                        slot,
                        flags,
                    ],
                    device=self.model.device,
                )
            # A world's smallest det F is the smallest of its tets (an exact minimum).
            wp.launch(
                _world_min_det,
                self.tet_min_det_f.size,
                [self.tet_min_det_f, self._world_of_tet, self.min_det_f],
                device=self.model.device,
            )
        wp.launch(
            _accumulate_rows,
            self.residual.size,
            [self._residual_offsets, self._residual_slots, self._residual_terms, self.residual],
            device=self.model.device,
        )
        wp.launch(
            _accumulate_rows,
            self.absolute.size,
            [self._residual_offsets, self._residual_slots, self._absolute_terms, self.absolute],
            device=self.model.device,
        )
        self._particle_reduction.reduce(self._particle_parts)
        self._element_reduction.reduce(self._element_parts)
        wp.launch(
            _combine_parts,
            self.world_count,
            [self._particle_sums, self._element_sums, self.parts],
            device=self.model.device,
        )
        wp.launch(
            _finite, self.residual.size, [self.residual, self._particle_world, self.flags], device=self.model.device
        )
