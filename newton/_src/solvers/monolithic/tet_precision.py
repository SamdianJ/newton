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
from .residual import _accumulate_rows, _row_gather_map
from .tet_common import TetPhysicsWorkspace, _validate_candidate_particles, validate_tet_scope
from .tet_material import (
    _cofactor_offset,
    _energy_stress_from,
    _stress_operands,
    _volume_change,
    _volumetric_modulus,
)
from .tet_volume import VolumeAverage

wp.set_module_options({"enable_backward": False})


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
        wp.atomic_max(flags, 0, 2)
    parts[0, i] = inertia
    parts[1, i] = external


@wp.func
def _seed_step(displacement: wp.array[Any], prescribed: wp.array[int], i: int, scale: Any):
    """Displacement of vertex ``i`` in a seed shortened by ``scale``: fixed tet vertices keep their full step."""
    if prescribed[i] != 0:
        return displacement[i]
    return scale * displacement[i]


@wp.kernel
def _reject_tet_seeds(
    xn: wp.array[Any],
    displacement: wp.array[Any],
    indices: wp.array2d[int],
    poses: wp.array[wp.mat33],
    guard: Any,
    prescribed: wp.array[int],
    rejected: wp.array[int],
):
    """Reject a shared inertial seed if any element violates the objective's determinant guard.

    A shortened seed scales the free vertices' displacement only; fixed tet vertices stay on their targets."""
    e = wp.tid()
    a, b, c, d = indices[e, 0], indices[e, 1], indices[e, 2], indices[e, 3]
    rest = wp.matrix(poses[e], shape=(3, 3), dtype=type(guard))
    start = wp.matrix_from_cols(xn[b] - xn[a], xn[c] - xn[a], xn[d] - xn[a]) * rest
    mask = int(0)
    for level in range(4):
        scale = type(guard)(1.0) / type(guard)(1 << level)
        da = _seed_step(displacement, prescribed, a, scale)
        delta = (
            wp.matrix_from_cols(
                _seed_step(displacement, prescribed, b, scale) - da,
                _seed_step(displacement, prescribed, c, scale) - da,
                _seed_step(displacement, prescribed, d, scale) - da,
            )
            * rest
        )
        det = wp.determinant(start + delta)
        if not wp.isfinite(det) or det < guard:
            mask = mask | (1 << level)
    if mask:
        wp.atomic_or(rejected, 0, mask)


@wp.kernel
def _limit_tet_seed(
    xn: wp.array[Any],
    displacement: wp.array[Any],
    position: wp.array[Any],
    velocity: wp.array[Any],
    prescribed: wp.array[int],
    rejected: wp.array[int],
):
    i = wp.tid()
    mask = rejected[0]
    if mask == 0 or (mask & 1) == 0 or prescribed[i] != 0:
        return
    scale = type(xn[0][0])(0.0)
    for level in range(1, 4):
        if (mask & (1 << level)) == 0:
            scale = type(xn[0][0])(1.0) / type(xn[0][0])(1 << level)
            break
    if scale == type(scale)(0.0):
        displacement[i] = type(xn[0])(0.0)
        position[i] = xn[i]
        velocity[i] = type(xn[0])(0.0)
    else:
        displacement[i] = scale * displacement[i]
        position[i] = xn[i] + displacement[i]
        velocity[i] = scale * velocity[i]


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
        wp.atomic_max(flags, 0, 2)
        return
    wp.atomic_min(min_det, 0, det)
    if det < guard:
        wp.atomic_max(flags, 0, 1)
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
    operands = _stress_operands(h, d, mu, lam, material)
    stress_bound = wp.matrix(shape=(3, 3), dtype=type(dt))
    scale = volume * _volumetric_modulus(mu, lam, material) * d_size
    for i in range(3):
        for j in range(3):
            stress_bound[i, j] = scale * wp.abs(cofactor[i, j]) + volume * operands[i, j]
    if not wp.isfinite(energy) or not wp.isfinite(wp.ddot(stress, stress)):
        wp.atomic_max(flags, 0, 2)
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
        wp.atomic_max(flags, 0, 2)
    parts[0, e] = inertia
    parts[1, e] = energy


@wp.kernel
def _combine_parts(particle: wp.array2d[Any], element: wp.array2d[Any], parts: wp.array[Any]):
    parts[0] = particle[0, 0] + element[0, 0]
    parts[1] = element[1, 0]
    parts[2] = particle[1, 0]


@wp.kernel
def _finite(residual: wp.array[Any], flags: wp.array[int]):
    if not wp.isfinite(wp.length(residual[wp.tid()])):
        wp.atomic_max(flags, 0, 2)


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
        element_tet=None,
        volume_average=False,
        bonded=None,
    ):
        """``volume_average`` lets the bulk modulus act on volume changes averaged per vertex (``tet_volume``).

        ``bonded`` particles follow an articulation link (``tet_attachment``): they have no row here, and
        ``bonded_residual``, ``bonded_absolute`` and ``bonded_energy`` (inertia, then external) hold their terms.

        ``element_tet`` (tet number of each element) enables the per-tet min det F of several tets.

        With one tet it is None: ``tet_min_det_f`` stays None, the element kernel runs once over all elements and
        writes ``min_det_f``, as before. With several tets the element kernel runs once per contiguous run of
        elements of one tet (one launch per run, so an element order that alternates between tets costs one launch
        per element), writes ``tet_min_det_f`` per tet and leaves ``min_det_f`` unset (+inf); the global minimum is
        the minimum of ``tet_min_det_f``. More than ``RUN_WARNING_RATIO`` runs per tet raises a RuntimeWarning."""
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
            model, dynamic_particle_ids=ids, particle_to_dynamic=mapping, allow_cloth=allow_cloth, bonded=bonded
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
        self.collect = self.mapping
        """Nonnegative for every vertex whose forces are used: free vertices, then bonded ones."""
        self.bonded_ids = None
        if bonded is not None:
            count = len(bonded)
            collect = mapping.copy()
            collect[bonded] = len(ids) + np.arange(count)
            self.collect = wp.array(collect, dtype=int, device=model.device)
            self.bonded_ids = wp.array(bonded, dtype=int, device=model.device)
            corners = collect[self.physics.indices.numpy().ravel()] - len(ids)
            self._bonded_offsets, self._bonded_slots = _row_gather_map(np.maximum(corners, -1), count, model.device)
            self.bonded_residual = wp.zeros(count, dtype=self.vector, device=model.device)
            self.bonded_absolute = wp.zeros(count, dtype=self.vector, device=model.device)
            self.bonded_energy = wp.zeros(2 * count, dtype=self.dtype, device=model.device)
        self.volume = VolumeAverage(self.physics, self.collect, dtype=dtype) if volume_average else None
        # With averages the element kernels keep only the rest of the energy.
        self._materials = self.physics.materials if self.volume is None else self.volume.materials
        self.parts = wp.zeros(3, dtype=self.dtype, device=model.device)
        # Per-particle (inertia, external) and per-element (inertia, elastic)
        # energies reduce in a fixed order rather than by atomic accumulation.
        self._particle_parts = wp.zeros((2, len(ids)), dtype=self.dtype, device=model.device)
        self._element_parts = wp.zeros((2, model.tet_count), dtype=self.dtype, device=model.device)
        self._particle_sums = wp.zeros((2, 1), dtype=self.dtype, device=model.device)
        self._element_sums = wp.zeros((2, 1), dtype=self.dtype, device=model.device)
        self.min_det_f = wp.zeros(1, dtype=self.dtype, device=model.device)
        self.flags = wp.zeros(1, dtype=int, device=model.device)
        self._difference = wp.zeros(model.particle_count, dtype=self.vector, device=model.device)
        self.tet_min_det_f, self._element_runs = None, ()
        if element_tet is not None:
            element_tet = np.asarray(element_tet, dtype=np.int32)
            if element_tet.shape != (model.tet_count,) or element_tet.min(initial=0) < 0:
                raise ValueError("element_tet requires one nonnegative tet number per element")
            self.tet_min_det_f = wp.zeros(int(element_tet.max()) + 1, dtype=self.dtype, device=model.device)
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
                            self._materials[start:end],
                            physics.coefficients[start:end],
                            self._residual_terms[4 * start : 4 * end],
                            self._absolute_terms[4 * start : 4 * end],
                            self._element_parts[:, start:end],
                            self.tet_min_det_f[k : k + 1],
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

    def evaluate(
        self,
        x,
        xn,
        vn,
        forces,
        gravity,
        *,
        dt,
        min_det_f_guard=0.2,
        displacement=None,
        dt_buffer=None,
        fixed_target=None,
    ):
        """Evaluate directly in the selected dtype, without promoting a rounded residual.

        Inertia and element edges use the step displacement ``x - xn``. A caller
        that tracks it exactly passes ``displacement``; otherwise it is formed
        from the rounded candidate positions ``x``. Fixed nodes must hold their
        step-start position at rest; with ``fixed_target`` (one position per
        particle) they must instead sit on their target, with any step-start
        velocity, and their motion enters the inertia and the element edges.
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
            *(() if fixed_target is None else ((fixed_target, self.vector, (self.model.particle_count,)),)),
        ):
            if not isinstance(value, wp.array) or (value.dtype, value.shape, value.device) != (
                dtype,
                shape,
                self.model.device,
            ):
                raise ValueError("Incompatible native tet inputs")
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
            [
                x,
                xn,
                vn,
                forces,
                physics.indices,
                self.collect,
                xn if fixed_target is None else fixed_target,
                int(fixed_target is not None),
                self.flags,
            ],
            device=self.model.device,
        )
        particles = [(self.ids, self.residual, self.absolute, self._particle_parts)]
        if self.bonded_ids is not None:
            parts = self.bonded_energy.reshape((2, -1))
            particles.append((self.bonded_ids, self.bonded_residual, self.bonded_absolute, parts))
        for ids, residual, absolute, parts in particles:
            wp.launch(
                _particles,
                ids.size,
                [
                    displacement,
                    vn,
                    forces,
                    gravity,
                    physics.worlds,
                    ids,
                    physics.mass,
                    physics.row_mass,
                    physics.mass_mode == "consistent",
                    self.dtype(dt) if dt_buffer is None else dt_buffer,
                    residual,
                    absolute,
                    parts,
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
                    self._materials,
                    self.collect,
                    physics.coefficients,
                    int(physics.material_model == "smith_log_stabilized"),
                    physics.mass_mode == "consistent",
                    self.dtype(dt) if dt_buffer is None else dt_buffer,
                    self.dtype(min_det_f_guard),
                    self._residual_terms,
                    self._absolute_terms,
                    self._element_parts,
                    self.min_det_f,
                    self.flags,
                ],
                device=self.model.device,
            )
        else:
            self.tet_min_det_f.fill_(float("inf"))
            for count, indices, poses, materials, coefficients, terms, absolute, parts, slot in self._element_runs:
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
                        self.collect,
                        coefficients,
                        int(physics.material_model == "smith_log_stabilized"),
                        physics.mass_mode == "consistent",
                        self.dtype(dt) if dt_buffer is None else dt_buffer,
                        self.dtype(min_det_f_guard),
                        terms,
                        absolute,
                        parts,
                        slot,
                        self.flags,
                    ],
                    device=self.model.device,
                )
        if self.volume is not None:
            self.volume.add_terms(
                xn, displacement, self._residual_terms, self._absolute_terms, self._element_parts, self.flags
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
        if self.bonded_ids is not None:
            for terms, out in (
                (self._residual_terms, self.bonded_residual),
                (self._absolute_terms, self.bonded_absolute),
            ):
                wp.launch(
                    _accumulate_rows,
                    out.size,
                    [self._bonded_offsets, self._bonded_slots, terms, out],
                    device=self.model.device,
                )
            wp.launch(_finite, self.bonded_residual.size, [self.bonded_residual, self.flags], device=self.model.device)
        wp.utils.array_sum(self._particle_parts, out=self._particle_sums, axis=1)
        wp.utils.array_sum(self._element_parts, out=self._element_sums, axis=1)
        wp.launch(_combine_parts, 1, [self._particle_sums, self._element_sums, self.parts], device=self.model.device)
        wp.launch(_finite, self.residual.size, [self.residual, self.flags], device=self.model.device)


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        scalars2d = wp.array2d[dtype]
        wp.overload(_difference, {"x": vectors, "xn": vectors, "displacement": vectors})
        # Step parameters (``*_arg``) are host scalars or one-element device arrays, see ``scalar_value``.
        for dt in (dtype, scalars):
            wp.overload(
                _particles,
                {
                    "dx": vectors,
                    "vn": vectors,
                    "dt_arg": dt,
                    "residual": vectors,
                    "absolute": vectors,
                    "parts": scalars2d,
                },
            )
        for dt in (dtype, scalars):
            wp.overload(
                _elements,
                {
                    "xn": vectors,
                    "dx": vectors,
                    "vn": vectors,
                    "dt_arg": dt,
                    "guard": dtype,
                    "terms": vectors,
                    "absolute_terms": vectors,
                    "parts": scalars2d,
                    "min_det": scalars,
                },
            )
        wp.overload(_combine_parts, {"particle": scalars2d, "element": scalars2d, "parts": scalars})
        wp.overload(_finite, {"residual": vectors})
        wp.overload(_reject_tet_seeds, {"xn": vectors, "displacement": vectors, "guard": dtype})
        wp.overload(_limit_tet_seed, {"xn": vectors, "displacement": vectors, "position": vectors, "velocity": vectors})


_declare_overloads()
