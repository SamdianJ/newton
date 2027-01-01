# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Private full-pair contact components; no step or publication policy.

The C-IE law uses current and frozen start geometry, not historical spring/Huber
xi state. Contact factors are shared through linear; geometry and smooth SDF
queries do not depend on the historical contact module.
"""

import enum
import math
from functools import cache
from typing import Any

import numpy as np
import warp as wp

from ...geometry import GeoType, ShapeFlags
from ...geometry.sdf_texture import TextureSDFData
from .actors import rotation_groups
from .contact_roundoff import (
    friction_magnitude,
    frozen_weight_magnitude,
    normal_magnitude,
    projected_weight_magnitude,
)
from .contact_sampling import ContactSamples, _canonical_shapes, _checked_contact_capacity
from .contact_smoothing import ALIGNMENT_POLICIES, WEIGHTED_POLICIES, orientation_weight, projected_weight
from .linear_types import MonolithicLinearLayout
from .numeric_parameters import sample_value, scalar_value
from .smooth_sdf import _sdf_type

wp.set_module_options({"enable_backward": False})

#: ``alignment_policy="guard"`` (and ``"projected"``) rejects a penetrating sample of a closed surface as a
#: crossing when the unit dot product of its own surface normal and the target's distance gradient exceeds
#: this value, that is when the nearest target surface faces within 57 degrees of the sample's own direction.
#: Samples at or below it, such as one beside a target edge or on the wall next to an indenting edge, keep the
#: contact law unchanged. The value lies between two products that common geometry gives exactly. It is above
#: 0.5 (faces at 60 degrees, as between a capsule's facets and a box face), where rounding would decide. It is
#: below 1/sqrt(3) = 0.577, the product of each face at a box corner with a surface the corner points at: a
#: corner pushed past the mid-plane of a thin target is still a crossing.
GUARD_ALIGNMENT = 0.55


@wp.func
def _crossing(soft_normal: Any, gradient: Any):
    """Whether a penetrating sample's nearest target surface faces the sample's own way (see ``GUARD_ALIGNMENT``)."""
    return wp.dot(soft_normal, gradient) > type(gradient[0])(GUARD_ALIGNMENT) * wp.length(gradient)


# Codes of the policies in the kernels: their positions in ``ALIGNMENT_POLICIES`` (see also ``material_alignment``).
_FROZEN, _PROJECTED = (ALIGNMENT_POLICIES.index(name) for name in WEIGHTED_POLICIES)


@wp.func
def _guarded(alignment: int):
    """Whether the policy rejects a crossing (``_crossing``)."""
    return alignment == 0 or alignment == _PROJECTED


class ContactStatus(enum.IntEnum):
    SUCCESS = 0
    NONFINITE = 1
    INVALID_GEOMETRY = 2
    CAPACITY = 3
    INVALID_ASSEMBLY = 4
    UNCERTIFIED_BOUNDARY = 5


@cache
def _geometry_type(dtype):
    vector = wp.vec3d if dtype == wp.float64 else wp.vec3
    matrix = wp.mat33d if dtype == wp.float64 else wp.mat33

    @wp.struct
    class Geometry:
        y: wp.array[vector]
        # Target-local slip y - y_n formed from the step increments.
        slip: wp.array[vector]
        # Length by which rounding the local point y can move the gap.
        rounding: wp.array[dtype]
        gradient: wp.array[vector]
        # Derivative of the gradient with respect to the local point [1/m].
        hessian: wp.array[matrix]
        orientation: wp.array[dtype]
        orientation_magnitude: wp.array[dtype]
        orientation_condition: wp.array[dtype]
        field_magnitude: wp.array[dtype]
        gradient_magnitude: wp.array[vector]
        normal_magnitude: wp.array[vector]
        slip_magnitude: wp.array[vector]
        distance: wp.array[dtype]
        rotation: wp.array[matrix]
        jacobian_q: wp.array2d[vector]
        soft_normal: wp.array[vector]
        uncertified: wp.array[int]

    return Geometry


_Geometry = _geometry_type(wp.float64)


@cache
def _response_type(dtype):
    vector = wp.vec3d if dtype == wp.float64 else wp.vec3

    @wp.struct
    class Response:
        orientation: wp.array[dtype]
        residual_magnitude: wp.array[vector]
        max_condition: wp.array[dtype]

    return Response


@cache
def _slip_history_type(dtype):
    vector = wp.vec3d if dtype == wp.float64 else wp.vec3

    @wp.struct
    class SlipHistory:
        # Per sample: the slip of the previous Newton iterate, of the current one and of the last trial; ``mode``
        # holds 1 while a line-search trial is evaluated, 0 for an iterate (``_slip_reversed``). An empty ``mode``
        # turns the history off.
        mode: wp.array[int]
        previous: wp.array[vector]
        iterate: wp.array[vector]
        trial: wp.array[vector]

    return SlipHistory


def _slip_history(dtype, count, device):
    """Zeroed slip history of ``count`` samples (``count = 0``: off)."""
    vector = wp.vec3d if dtype == wp.float64 else wp.vec3
    result = _slip_history_type(dtype)()
    result.mode = wp.zeros(1 if count else 0, dtype=int, device=device)
    result.previous, result.iterate, result.trial = (wp.zeros(count, dtype=vector, device=device) for _ in range(3))
    return result


def _response(dtype, count, device):
    result = _response_type(dtype)()
    result.orientation = wp.zeros(count, dtype=dtype, device=device)
    result.residual_magnitude = wp.zeros(count, dtype=wp.vec3d if dtype == wp.float64 else wp.vec3, device=device)
    result.max_condition = wp.zeros(1, dtype=dtype, device=device)
    return result


@wp.func
def _failure(flags: wp.array[int], key: int, status: int):
    """Report a failed sample: the largest code, the smallest key and, as bit ``status``, every code reported."""
    wp.atomic_max(flags, 0, status)
    wp.atomic_min(flags, 1, key)
    wp.atomic_or(flags, 2, 1 << status)


@wp.func
def _penalty64(gap: Any, stiffness: Any, smoothing: Any):
    u = -gap
    if smoothing == type(gap)(0.0) and u <= type(gap)(0.0):
        return type(gap)(0.0), type(gap)(0.0), type(gap)(0.0)
    p, dp, ddp = type(gap)(0.0), type(gap)(0.0), type(gap)(0.0)
    if u >= smoothing:
        p, dp = u, type(gap)(1.0)
    elif u > -smoothing:
        t = (u + smoothing) / (type(gap)(2.0) * smoothing)
        p = smoothing * t * t * t * (type(gap)(2.0) - t)
        dp = t * t * (type(gap)(3.0) - type(gap)(2.0) * t)
        ddp = type(gap)(3.0) * t * (type(gap)(1.0) - t) / smoothing
    return stiffness * p * p / type(gap)(2.0), stiffness * p * dp, stiffness * (dp * dp + p * ddp)


@wp.kernel
def _reset_flags(flags: wp.array[int]):
    flags[0] = 0
    flags[1] = 2147483647
    flags[2] = 0


@wp.kernel
def _freeze_orientation(geometry: Any, width: Any, eps: Any, count: wp.array[int], alignment: int):
    i = wp.tid()
    if i >= count[0]:
        return
    gradient = geometry.gradient[i]
    length = wp.length(gradient)
    # Undefined remote normals may become relevant later in the step. Keep a
    # sentinel, so a loaded sample then fails instead of silently disappearing.
    coefficient = type(width)(-1.0)
    if length > type(width)(0.0) and wp.isfinite(length):
        a = wp.dot(geometry.soft_normal[i], gradient / length)
        coefficient = wp.where(a <= type(width)(0.0), type(width)(1.0), type(width)(0.0))
        if width > type(width)(0.0):
            coefficient, _derivative = orientation_weight(a, width)
        if alignment >= _PROJECTED:
            coefficient = projected_weight(a)
    geometry.orientation[i] = coefficient
    if coefficient >= type(width)(0.0):
        magnitude, condition = frozen_weight_magnitude(
            gradient, geometry.soft_normal[i], width, geometry.gradient_magnitude[i], geometry.normal_magnitude[i], eps
        )
        if alignment >= _PROJECTED:
            magnitude, condition = projected_weight_magnitude(
                gradient, geometry.soft_normal[i], geometry.gradient_magnitude[i], geometry.normal_magnitude[i], eps
            )
        geometry.orientation_magnitude[i] = magnitude
        geometry.orientation_condition[i] = condition
    else:
        geometry.orientation_magnitude[i] = type(width)(0.0)
        geometry.orientation_condition[i] = type(width)(wp.inf)


@wp.kernel
def _validate_start(
    geometry: Any,
    shapes: wp.array[int],
    margins: wp.array[Any],
    radius: Any,
    smoothing: Any,
    alignment_mask: int,
    flags: wp.array[int],
    bounded: bool,
    batch_count: wp.array[int],
):
    key = wp.tid()
    if bounded and key >= batch_count[0]:
        return
    gap = geometry.distance[key] - radius - margins[shapes[key % shapes.shape[0]]]
    g = geometry.gradient[key]
    if gap < smoothing:
        if geometry.uncertified[key] != 0:
            _failure(flags, key, 5)
        if wp.length(g) == type(radius)(0.0) or (
            _guarded(alignment_mask) and gap < type(radius)(0.0) and _crossing(geometry.soft_normal[key], g)
        ):
            _failure(flags, key, 2)


@wp.func
def _slip_reversed(history: Any, identity: int, u: Any, n: Any, rho: Any):
    """Record this evaluation's slip of a sample and whether it reversed against the comparison iterate.

    The exact friction Hessian has no curvature along a sliding slip, so a Newton step from a sliding iterate whose
    answer sticks crosses the stick zone, and the next crosses back (P9f-FRIC-01). As for cable and angular friction,
    a sample whose slip reversed takes the upper bound psi'(rho) / rho along the slip too; psi'(rho) / rho does not
    increase, so that quadratic bounds the friction energy from above. An accepted trial's evaluation becomes the
    next iterate's (``evaluate_newton``), so a trial compares with the current iterate and records into ``trial``,
    an iterate with the previous one and records into ``iterate``; accepting a trial shifts both
    (``_ContactBatch.accept_iterate``). Energy, residual and forces do not depend on it."""
    trial = history.mode[0] != 0
    before = history.previous[identity]
    if trial:
        before = history.iterate[identity]
        history.trial[identity] = u
    else:
        history.iterate[identity] = u
    across = before - wp.dot(n, before) * n
    v = u - wp.dot(n, u) * n
    return rho > type(rho)(0.0) and wp.dot(across, v) < type(rho)(0.0)


@wp.kernel
def _law(
    current: Any,
    start: Any,
    shapes: wp.array[int],
    margins: wp.array[Any],
    area: wp.array[Any],
    radius: Any,
    stiffness: wp.array[Any],
    smoothing: Any,
    mu_arg: Any,
    falloff_arg: Any,
    alignment_mask: int,
    flags: wp.array[int],
    energy: wp.array2d[Any],
    terms: wp.array[Any],
    normal: wp.array[Any],
    tangent: wp.array[Any],
    weights: wp.array2d[Any],
    local_r: wp.array[Any],
    omitted: wp.array2d[Any],
    mask_seen: wp.array[int],
    direct: int,
    key_offset: int,
    gap_offsets: wp.array[Any],
    support_offsets: wp.array[int],
    support_local: wp.array[int],
    jacobians: wp.array[Any],
    batch_count: wp.array[int],
    response: Any,
    energy_magnitude: wp.array2d[Any],
    gap_and_force: wp.array2d[Any],
    eps: Any,
    identities: wp.array[wp.uint64],
    slip_history: Any,
):
    falloff = scalar_value(falloff_arg)
    key = wp.tid()
    if direct >= 2 and key >= batch_count[0]:
        return
    # A scalar or one coefficient per (batch) sample (P9f PR2).
    mu = sample_value(mu_arg, key)
    if flags[0] != 0:
        return
    face = key / (3 * shapes.shape[0])
    slot = (key / shapes.shape[0]) % 3
    shape = shapes[key % shapes.shape[0]]
    k = stiffness[key] * area[face] / type(radius)(3.0)
    gap = current.distance[key] - radius - margins[shape]
    # The same sample's gap at the step start, formed like the current one.
    start_gap = start.distance[key] - radius - margins[shape]
    if direct != 0:
        k = stiffness[key] * area[key]
        gap = current.distance[key] - gap_offsets[key]
        start_gap = start.distance[key] - gap_offsets[key]
        if direct == 2:
            # Bounded legacy geometry keeps the original multiply/divide and
            # two subtractions; changing these would also change the law.
            k /= type(radius)(3.0)
            gap = current.distance[key] - radius - margins[shape]
            start_gap = start.distance[key] - radius - margins[shape]
    output_key = key + key_offset
    gap_and_force[output_key, 0] = gap
    gap_and_force[output_key, 1] = type(gap)(0.0)
    g = current.gradient[key]
    response.orientation[output_key] = type(radius)(1.0)
    response.residual_magnitude[output_key] = type(g)(0.0)
    u = current.slip[key]
    en, load_normal, curvature = _penalty64(gap, k, smoothing)
    direction = g
    # C-IE: the friction load is the sample's normal load at the step start, a constant of the step. It
    # is read from the stored step-start field, as angular friction reads it, not carried back from the
    # iterate along the current gradient: where the gradient turns within the slip (beside a box edge, on
    # a round target) that is another gap.
    _unused, load, _unused_curvature = _penalty64(start_gap, k, smoothing)
    if mu == type(radius)(0.0):
        load = type(radius)(0.0)
    if load_normal > type(radius)(0.0) or load > type(radius)(0.0):
        if current.uncertified[key] != 0 or (
            start.uncertified[key] != 0 and (load > type(radius)(0.0) or alignment_mask >= _FROZEN)
        ):
            _failure(flags, output_key, 5)
            return
        if wp.length(g) == type(radius)(0.0) or (
            load > type(radius)(0.0) and wp.length(direction) == type(radius)(0.0)
        ):
            _failure(flags, output_key, 2)
            return
        if _guarded(alignment_mask) and gap < type(radius)(0.0) and _crossing(current.soft_normal[key], g):
            _failure(flags, output_key, 2)
            return
    n = type(current.y[0])(0.0)
    if wp.length(direction) > type(radius)(0.0):
        n = wp.normalize(direction)
    v = u - wp.dot(n, u) * n
    rho = wp.length(v)
    psi, factor, radial = type(radius)(0.0), type(radius)(0.0), type(radius)(0.0)
    if load > type(radius)(0.0):
        if rho < falloff:
            psi = rho * rho / falloff - rho * rho * rho / (type(radius)(3.0) * falloff * falloff)
            factor = type(radius)(2.0) / falloff - rho / (falloff * falloff)
            # Evaluate the nonnegative radial curvature without cancellation.
            radial = type(radius)(2.0) * mu * load * (falloff - rho) / (falloff * falloff)
        else:
            psi = rho - falloff / type(radius)(3.0)
            factor = type(radius)(1.0) / rho
    beta = mu * load * factor
    if slip_history.mode.shape[0] > 0:
        # A slip that reversed against the comparison iterate crossed the stick zone in the last step: along it the
        # tangent takes the upper-bound curvature psi'(rho) / rho, as across (``_slip_reversed``).
        if _slip_reversed(slip_history, int(identities[key]), u, n, rho) and load > type(radius)(0.0):
            radial = beta
    r = -load_normal * g + beta * v
    dissipative = mu * load * psi
    normal_weight = type(radius)(1.0)
    if (
        not wp.isfinite(en)
        or not wp.isfinite(dissipative)
        or not wp.isfinite(wp.length(r))
        or not wp.isfinite(beta)
        or not wp.isfinite(radial)
        or not wp.isfinite(curvature)
    ):
        _failure(flags, output_key, 1)
        return
    if alignment_mask >= _FROZEN:
        weight = start.orientation[key]
        if weight < type(radius)(0.0):
            if load_normal > type(radius)(0.0) or load > type(radius)(0.0):
                _failure(flags, output_key, 2)
                return
            weight = type(radius)(0.0)
        response.orientation[output_key] = weight
        normal_weight = weight
        # The orientation coefficient belongs to the physical step start.
        # Its derivative with respect to every Newton/trial coordinate is zero.
        friction_weight = weight * wp.length(g)
        r = -weight * load_normal * g + friction_weight * beta * v
        omitted[output_key, 0] = (type(radius)(1.0) - weight) * en
        omitted[output_key, 1] = (type(radius)(1.0) - weight) * dissipative
        omitted[output_key, 2] = (type(radius)(1.0) - weight) * load_normal
        omitted[output_key, 3] = (type(radius)(1.0) - weight) * load
        en *= weight
        curvature *= weight
        dissipative *= friction_weight
        beta *= friction_weight
        radial *= friction_weight
        if load_normal > type(radius)(0.0) or load > type(radius)(0.0):
            wp.atomic_or(mask_seen, output_key, wp.where(weight > type(radius)(0.0), 1, 2))
        gap_magnitude = current.field_magnitude[key] + wp.abs(current.distance[key]) + wp.abs(gap)
        has_load = load_normal > type(radius)(0.0) or load > type(radius)(0.0)
        resolved_geometry = wp.isfinite(gap_magnitude) and wp.length(g) > type(radius)(0.0)
        if weight > type(radius)(0.0) and (has_load or resolved_geometry):
            # The stored step-start coefficient defines this Newton equation.
            # Its generation error and temporal lag are separate diagnostics.
            # Evaluate the finite support-neighborhood error even when the
            # native load rounded to zero. Remote uncertified fields stay out
            # until the existing loaded-domain checks make them relevant.
            ae, ar = normal_magnitude(
                gap, g, k, smoothing, weight, gap_magnitude, current.gradient_magnitude[key], type(radius)(0.0), eps
            )
            # The stored step-start field value defines the friction load of this step like the stored
            # weight: only forming the gap from it and the penalty itself round here.
            ad, arf = friction_magnitude(
                start_gap,
                g,
                u,
                k,
                smoothing,
                mu,
                falloff,
                weight,
                wp.abs(start.distance[key]) + wp.abs(start_gap),
                current.gradient_magnitude[key],
                current.slip_magnitude[key],
                type(radius)(0.0),
                eps,
            )
            response.residual_magnitude[output_key] = ar + arf
            energy_magnitude[output_key, 0] = ae
            energy_magnitude[output_key, 1] = ad
            if has_load or ae > type(radius)(0.0) or ad > type(radius)(0.0) or wp.length(ar + arf) > type(radius)(0.0):
                condition = eps * wp.length(current.gradient_magnitude[key]) / wp.length(g)
                if smoothing > type(radius)(0.0):
                    condition = wp.max(condition, eps * gap_magnitude / smoothing)
                wp.atomic_max(response.max_condition, 0, condition)
        if (
            not wp.isfinite(en)
            or not wp.isfinite(dissipative)
            or not wp.isfinite(wp.length(r))
            or not wp.isfinite(beta)
            or not wp.isfinite(radial)
        ):
            _failure(flags, output_key, 1)
            return
    elif alignment_mask != 0:
        # Select the entire contact term with the law's explicit/implicit collider normal, decided once per step at
        # the physical step start: judged at the iterate, a sample crossing a target's medial plane within the step
        # switched its whole term off or on between trials, an energy step along the Newton direction (P8S-H4).
        # A step start outside the certified field (or without a gradient) cannot decide for the whole step: such a
        # sample keeps the decision at the iterate.
        masked = wp.dot(start.soft_normal[key], start.gradient[key]) > type(radius)(0.0)
        if start.uncertified[key] != 0 or wp.length(start.gradient[key]) == type(radius)(0.0):
            masked = wp.dot(current.soft_normal[key], direction) > type(radius)(0.0)
        if load_normal > type(radius)(0.0) or load > type(radius)(0.0):
            bit = int(1)
            if masked:
                bit = 2
            wp.atomic_or(mask_seen, output_key, bit)
        if masked:
            response.orientation[output_key] = type(radius)(0.0)
            omitted[output_key, 0] = en
            omitted[output_key, 1] = dissipative
            omitted[output_key, 2] = load_normal
            omitted[output_key, 3] = load
            normal[output_key] = type(current.y[0])(0.0)
            tangent[output_key] = type(current.y[0])(0.0)
            return
    energy[output_key, 0] = en
    energy[output_key, 1] = dissipative
    normal[output_key] = n
    t = type(current.y[0])(0.0)
    # Reproject before normalization: near zero slip, cancellation can leave
    # a roundoff vector almost parallel to n instead of a tangent direction.
    transverse = wp.cross(n, v)
    transverse_length = wp.length(transverse)
    if transverse_length > type(radius)(0.0):
        t = wp.cross(transverse / transverse_length, n)
    # The normal force follows the gradient as the point moves over a curved
    # target: d(-load_normal g) = -load_normal H dy. Its tangential part joins
    # the friction block, which is then diagonal in its own principal frame
    # and may be negative on a convex target. The part of H along the normal
    # (zero for a distance field) and the friction derivatives through the
    # turning normal stay out of the tangent.
    geometric = normal_weight * load_normal
    if geometric > type(radius)(0.0):
        gap_and_force[output_key, 1] = geometric * wp.length(g)
    if geometric > type(radius)(0.0) and current.hessian.shape[0] > 0 and wp.length(n) > type(radius)(0.0):
        basis = t
        if wp.length(basis) == type(radius)(0.0):
            axis = type(n)(type(radius)(1.0), type(radius)(0.0), type(radius)(0.0))
            if wp.abs(n[1]) < wp.abs(n[0]) and wp.abs(n[1]) <= wp.abs(n[2]):
                axis = type(n)(type(radius)(0.0), type(radius)(1.0), type(radius)(0.0))
            elif wp.abs(n[2]) < wp.abs(n[0]):
                axis = type(n)(type(radius)(0.0), type(radius)(0.0), type(radius)(1.0))
            basis = wp.normalize(wp.cross(n, axis))
        across = wp.cross(n, basis)
        hb = current.hessian[key] * basis
        ha = current.hessian[key] * across
        a = radial - geometric * wp.dot(basis, hb)
        b = -geometric * type(radius)(0.5) * (wp.dot(basis, ha) + wp.dot(across, hb))
        c = beta - geometric * wp.dot(across, ha)
        if a != radial or b != type(radius)(0.0) or c != beta:
            half = type(radius)(0.5) * (a - c)
            # Normalize by the larger entry first: for a barely loaded contact
            # the squares of these entries underflow.
            size = wp.max(wp.abs(half), wp.abs(b))
            root = type(radius)(0.0)
            cosine = type(radius)(1.0)
            sine = type(radius)(0.0)
            if size > type(radius)(0.0):
                half_unit = half / size
                b_unit = b / size
                unit = wp.sqrt(half_unit * half_unit + b_unit * b_unit)
                root = size * unit
                if b_unit != type(radius)(0.0):
                    # Eigenvector of the larger eigenvalue, from the better conditioned row.
                    cosine = half_unit + unit
                    sine = b_unit
                    if half_unit < type(radius)(0.0):
                        cosine = b_unit
                        sine = unit - half_unit
                    length = wp.sqrt(cosine * cosine + sine * sine)
                    cosine /= length
                    sine /= length
                elif half_unit < type(radius)(0.0):
                    cosine = type(radius)(0.0)
                    sine = type(radius)(1.0)
            t = cosine * basis + sine * across
            radial = type(radius)(0.5) * (a + c) + root
            beta = type(radius)(0.5) * (a + c) - root
            if not wp.isfinite(radial) or not wp.isfinite(beta) or not wp.isfinite(wp.length(t)):
                _failure(flags, output_key, 1)
                return
    tangent[output_key] = t
    local_r[output_key] = r
    weights[output_key, 0] = curvature
    weights[output_key, 1] = beta
    weights[output_key, 2] = radial
    if direct >= 2:
        # Bounded producers project actual endpoint support after local law.
        return
    first = support_offsets[3 * output_key]
    world_r = current.rotation[key] * r
    for index in range(first, support_offsets[3 * output_key + 1]):
        value = type(radius)(0.0)
        if direct != 0:
            value = wp.dot(jacobians[index], r)
        elif support_local[index] >= 0:
            value = wp.dot(current.jacobian_q[key, support_local[index]], r)
        else:
            coordinate = -support_local[index] - 1
            weight = type(radius)(1.0) / type(radius)(6.0)
            if coordinate / 3 == slot:
                weight = type(radius)(2.0) / type(radius)(3.0)
            value = weight * world_r[coordinate % 3]
        # Three factor supports share one residual contribution per sample/DoF.
        terms[first / 3 + (index - first)] = value


class ContactObjective:
    """Validate complete contact inputs, optionally retaining only bounded-generator metadata.

    The default owns the original full evaluation storage. The private
    metadata-only construction skips expanded support and geometry tables;
    native evaluation then belongs to the bounded contact batch.
    """

    def __init__(
        self,
        model,
        particle_to_dynamic,
        *,
        q_dof_count,
        normal_stiffness,
        friction_coefficient,
        friction_velocity_scale,
        smoothing_width,
        particle_radius,
        smooth_sdf=None,
        alignment_policy="guard",
        box_smoothing=0.0,
        alignment_smoothing=0.0,
        dtype=wp.float64,
        layout=None,
        articulation_actor=None,
        base_triplet_count=0,
        actors=None,
        _materials=None,
        _self_pairs=frozenset(),
        _self_box_spacing=None,
        box_sample_spacing=None,
        _friction=None,
        _stiffness=None,
        _bonded_faces=None,
    ):
        self.bonded_faces = bonded = _bonded_faces
        self._materials = _materials
        if dtype not in (wp.float64, wp.float32):
            raise ValueError("Contact requires float64 or float32")
        self.dtype = dtype
        self.numpy_dtype = np.float64 if dtype == wp.float64 else np.float32
        self.vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        self.matrix = wp.mat33d if dtype == wp.float64 else wp.mat33
        self.transform = wp.transformd if dtype == wp.float64 else wp.transform
        if alignment_policy not in ALIGNMENT_POLICIES:
            raise ValueError("Unknown contact alignment policy")
        self.alignment_policy = alignment_policy
        self._alignment_policy = alignment_policy
        self.box_smoothing = box_smoothing
        self.alignment_smoothing = alignment_smoothing
        for value in (box_smoothing, alignment_smoothing):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value)
                or value < 0
                or value > np.finfo(self.numpy_dtype).max
                or (value > 0 and self.numpy_dtype(value) == 0)
            ):
                raise ValueError("Invalid contact smoothing parameter")
        if alignment_smoothing >= 1:
            raise ValueError("Alignment smoothing must be below one")
        if (box_smoothing > 0 or alignment_smoothing > 0) and alignment_policy != "frozen":
            raise ValueError("Contact smoothing requires frozen orientation")
        parameters = (normal_stiffness, friction_coefficient, friction_velocity_scale, smoothing_width, particle_radius)
        native_parameters = np.asarray(parameters, dtype=self.numpy_dtype)
        if not np.isfinite(native_parameters).all() or any(
            original != 0 and converted == 0 for original, converted in zip(parameters, native_parameters, strict=True)
        ):
            raise ValueError("Unrepresentable contact parameters")
        if (
            not all(math.isfinite(v) for v in parameters)
            or normal_stiffness <= 0
            or friction_coefficient < 0
            or smoothing_width < 0
            or particle_radius < 0
            or (friction_coefficient > 0 and friction_velocity_scale <= 0)
        ):
            raise ValueError("Invalid variational contact parameters")
        if type(q_dof_count) is not int or q_dof_count < 0:
            raise ValueError("Invalid joint layout")
        mapping = np.asarray(particle_to_dynamic)
        if (
            mapping.shape != (model.particle_count,)
            or not np.issubdtype(mapping.dtype, np.integer)
            or np.any(mapping < -1)
        ):
            raise ValueError("Invalid particle map")
        dynamic = mapping[mapping >= 0]
        if not np.array_equal(np.sort(dynamic), np.arange(len(dynamic))):
            raise ValueError("Particle map must be compact and bijective")
        free = model.particle_inv_mass.numpy() > 0
        if bonded is not None:
            free[bonded.particles] = False
        if not np.array_equal(mapping >= 0, free):
            raise ValueError("Particle map must preserve fixed nodes")
        names = (
            "particle_inv_mass",
            "shape_flags",
            "shape_type",
            "shape_scale",
            "shape_body",
            "shape_transform",
            "shape_margin",
            "_shape_sdf_index",
            "tri_indices",
            "particle_q",
        )
        self.values = {
            name: getattr(model, name).numpy().copy()
            if getattr(model, name) is not None
            else np.empty((0, 3), dtype=np.int32)
            for name in names
        }
        v = self.values
        self.actor_samples = (
            None
            if actors is None
            else ContactSamples(
                model,
                actors,
                radius=particle_radius,
                base_triplet_count=base_triplet_count,
                _expand_support=False,
                _materials=_materials,
                _self_pairs=_self_pairs,
                _self_box_spacing=_self_box_spacing,
                box_sample_spacing=box_sample_spacing,
                _bonded_faces=bonded,
            )
        )
        shapes = np.flatnonzero(v["shape_flags"] & int(ShapeFlags.COLLIDE_PARTICLES)).astype(np.int32)
        if self.actor_samples is not None:
            shapes = shapes[~np.isin(shapes, self.actor_samples.rigid_shapes)]
            shapes = np.asarray(_canonical_shapes(actors, shapes), dtype=np.int32)
        # These shapes are particle targets only for tet surface triangles; without them (or with
        # materials, which use actor sampling) the set is never queried, so its types do not matter.
        particle_targets = _materials is None and len(v["tri_indices"]) > 0
        if (
            particle_targets
            and not np.isin(
                v["shape_type"][shapes], [int(GeoType.PLANE), int(GeoType.SPHERE), int(GeoType.BOX), int(GeoType.MESH)]
            ).all()
        ):
            raise ValueError("Unsupported contact shape")
        if _materials is not None:
            shapes = np.empty(0, dtype=np.int32)
        table = model._texture_sdf_data
        descriptors = table.numpy() if table is not None else None
        # Validate only shapes tet triangles actually query; elsewhere the set is never evaluated.
        for i in shapes if particle_targets else ():
            geo, scale = v["shape_type"][i], v["shape_scale"][i]
            if not np.isfinite(scale).all() or not np.isfinite(v["shape_margin"][i]) or v["shape_margin"][i] < 0:
                raise ValueError("Invalid shape scale or margin")
            if geo == GeoType.PLANE and np.any(scale[:2] != 0):
                raise ValueError("Only infinite planes are supported")
            if (geo == GeoType.SPHERE and scale[0] <= 0) or (geo == GeoType.BOX and np.any(scale <= 0)):
                raise ValueError("Analytic shape size must be positive")
            if geo == GeoType.MESH:  # CONVEX_MESH is not a particle target (rejected by the whitelist)
                index = int(v["_shape_sdf_index"][i])
                if model.device.is_cpu or descriptors is None or index < 0 or index >= len(descriptors):
                    raise ValueError("Mesh contact requires an existing CUDA texture SDF")
                if not descriptors["scale_baked"][index] and (scale[0] <= 0 or not np.all(scale == scale[0])):
                    raise ValueError("Unbaked mesh scale must be positive and uniform")
        transforms = v["shape_transform"].astype(self.numpy_dtype)
        norms = np.linalg.norm(transforms[:, 3:], axis=1)
        if not np.isfinite(transforms).all() or np.any(abs(norms - 1) > 1e-5):
            raise ValueError("Invalid static shape transform")
        transforms[:, 3:] /= norms[:, None]
        triangles = v["tri_indices"]
        if (
            triangles.ndim != 2
            or triangles.shape[1] != 3
            or np.any(triangles < 0)
            or np.any(triangles >= model.particle_count)
        ):
            raise ValueError("Invalid surface topology")
        points = v["particle_q"].astype(self.numpy_dtype)[triangles]
        areas = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) / 2
        if not np.isfinite(areas).all() or np.any(areas <= 0):
            raise ValueError("Surface faces must have a positive finite area in Model.particle_q")
        if np.any(v["shape_body"][shapes] < -1) or np.any(v["shape_body"][shapes] >= model.body_count):
            raise ValueError("Invalid shape body")
        # Samples of the full product that exist; None keeps them all.
        self.legacy_keep = keep = None if bonded is None else bonded.keep(shapes)
        count = len(triangles) * 3 * len(shapes) if keep is None else int(np.count_nonzero(keep))
        if 3 * count >= 2**31:
            raise ValueError("Contact query capacity exceeds int32")
        self.layout = layout or MonolithicLinearLayout(q_dof_count, len(dynamic))
        if self.layout.q_dof_count != q_dof_count or (
            _materials is None and self.layout.dynamic_particle_count != len(dynamic)
        ):
            raise ValueError("Contact layout does not match endpoint DoFs")
        ancestors, legacy_groups = {}, {}
        if articulation_actor is not None:
            parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
            starts = model.joint_qd_start.numpy()
            incoming = {int(children[j]): j for j in articulation_actor.joint_indices}
            local_dofs = {index: i for i, index in enumerate(articulation_actor.dof_indices)}
            for body in articulation_actor.body_indices:
                selected, cursor = [], body
                while cursor >= 0:
                    joint = incoming[cursor]
                    selected.extend(local_dofs[i] for i in range(int(starts[joint]), int(starts[joint + 1])))
                    cursor = int(parents[joint])
                ancestors[body] = sorted(selected)
            groups = rotation_groups(model)
            legacy_groups = {i: local_dofs[int(groups[index])] for index, i in local_dofs.items()}
        elif q_dof_count:
            # Without an articulation actor the columns are the Model's joint DoFs.
            groups = rotation_groups(model)
            if len(groups) == q_dof_count:
                legacy_groups = {i: int(group) for i, group in enumerate(groups)}
            elif np.any(groups != np.arange(len(groups))):
                raise ValueError("Contact DoFs without an articulation actor must be the Model's joint DoFs")
        self._legacy_ancestors = {body: tuple(selected) for body, selected in ancestors.items()}
        # The local DoF that leads each local DoF's simultaneous rotation (rotation_groups).
        self._legacy_groups = legacy_groups
        if type(base_triplet_count) is not int or not 0 <= base_triplet_count < 2**31:
            raise ValueError("Invalid base triplet capacity")
        support_count, triplet_count = 0, 0
        for number, face in enumerate(triangles):
            soft_count = 3 * int(np.count_nonzero(mapping[face] >= 0))
            link = -1 if bonded is None else int(bonded.links[number])
            for shape in shapes:
                if bonded is not None and not bonded.allows(number, shape):
                    continue
                body = int(v["shape_body"][shape])
                q_count = (
                    len(ancestors[body])
                    if articulation_actor is not None and body >= 0
                    else (q_dof_count if body >= 0 else 0)
                )
                k = q_count + soft_count + (len(ancestors[link]) if link >= 0 else 0)
                # Three quadrature samples, each with three stable factors and, on a dynamic target, the turning-frame
                # block.
                support_count += 9 * k
                triplet_count += (12 if q_count else 9) * k * k
                if support_count >= 2**31 or base_triplet_count + triplet_count >= 2**31:
                    raise ValueError("Contact support/triplet capacity exceeds int32")
        self.legacy_count = count
        samples = self.actor_samples
        if _materials is not None:
            for name in ("weights", "offsets", "cable_coordinates"):
                original = getattr(samples, name)
                converted = original.astype(self.numpy_dtype)
                if (
                    not np.isfinite(converted).all()
                    or np.any((original != 0) & (converted == 0))
                    or (name == "weights" and np.any(converted <= 0))
                ):
                    raise ValueError("Unrepresentable material contact sampling")
        if samples is not None:
            _checked_contact_capacity(
                count + samples.count,
                support_count + samples.support_size,
                triplet_count + samples.triplet_capacity,
                base_triplet_count,
            )
            count += samples.count
            triplet_count += samples.triplet_capacity
        self.triplet_capacity = triplet_count
        self.model, self.contact_model = model, "C-IE"
        # Solver actor tables own articulation bodies; a standalone owner uses every body.
        self.body_count = (
            len(articulation_actor.body_indices)
            if articulation_actor is not None
            else model.body_count
            if actors is None and _materials is None
            else 0
        )
        arms = () if actors is None else tuple(a for a in actors.actors if a.kind == "articulation")
        self.jacobian_shape = (
            (self.body_count, q_dof_count)
            if len(arms) <= 1
            else (sum(len(a.body_indices) * a.dof_count for a in arms), 1)
        )
        self.parameters, self.nq, self.count = parameters, q_dof_count, count
        # Friction coefficient of every sample (P9f PR2): one per legacy sample (its tet body's pair with the
        # target, in the legacy table's order) and one per actor sample. Without a resolver every sample uses the
        # global coefficient.
        legacy = self.legacy_count > 0
        if _friction is None:
            self.legacy_mu = np.full(self.legacy_count, friction_coefficient, dtype=np.float64)
            self.sample_mu = np.full(0 if samples is None else samples.count, friction_coefficient, dtype=np.float64)
        else:
            self.legacy_mu = (
                _friction.legacy_mu(np.arange(len(triangles)), shapes, keep)
                if legacy
                else np.empty(0, dtype=np.float64)
            )
            self.sample_mu = (
                np.empty(0)
                if samples is None or not samples.count
                else _friction.sample_mu(
                    samples.source_shapes, samples.targets, samples.faces, getattr(samples, "cable_edges", None)
                )
            )
        resolved = np.concatenate((self.legacy_mu, self.sample_mu))
        native_mu = resolved.astype(self.numpy_dtype)
        if np.any((resolved != 0) & (native_mu == 0)) or not np.isfinite(native_mu).all():
            raise ValueError(f"Unrepresentable contact friction coefficient in {self.numpy_dtype.__name__}")
        self.friction_active = (
            bool(resolved.size and resolved.max() > 0) if _friction is not None else friction_coefficient > 0
        )
        if self.friction_active and not friction_velocity_scale > 0:
            raise ValueError(
                f"Contact friction coefficients up to {resolved.max()!r} (contact_friction) need friction_velocity_scale "
                f"> 0, got {friction_velocity_scale!r}"
            )
        # Stiffness of every sample, on the same route: the pair's own value, else the default.
        if _stiffness is None:
            self.legacy_stiffness = np.full(self.legacy_count, normal_stiffness, dtype=np.float64)
            self.sample_stiffness = np.full(len(self.sample_mu), normal_stiffness, dtype=np.float64)
        else:
            self.legacy_stiffness = (
                _stiffness.legacy(np.arange(len(triangles)), shapes, keep) if legacy else np.empty(0, dtype=np.float64)
            )
            self.sample_stiffness = (
                np.empty(0)
                if samples is None or not samples.count
                else _stiffness.samples(
                    samples.source_shapes, samples.targets, samples.faces, getattr(samples, "cable_edges", None)
                )
            )
        with np.errstate(over="ignore"):
            native_stiffness = np.concatenate((self.legacy_stiffness, self.sample_stiffness)).astype(self.numpy_dtype)
        if np.any(native_stiffness == 0) or not np.isfinite(native_stiffness).all():
            raise ValueError(f"Unrepresentable contact stiffness in {self.numpy_dtype.__name__}")
        self._descriptors = descriptors.copy() if descriptors is not None else None
        # C-IE lags only the friction load at the frozen start. Without contact
        # samples, or with zero friction on guarded normals and no material face
        # selection, the remaining normal penalty is a true potential.
        self.conservative_energy = count == 0 or (
            not self.friction_active
            and alignment_policy != "mask"
            and (_materials is None or samples.material_start == samples.count or alignment_policy in WEIGHTED_POLICIES)
        )
        self.table = table if table is not None else wp.empty(0, dtype=TextureSDFData, device=model.device)
        self.smooth_sdf = smooth_sdf
        if smooth_sdf is not None:
            if (
                smooth_sdf.dtype != dtype
                or table is None
                or smooth_sdf.table.size != table.size
                or smooth_sdf.table.device != model.device
            ):
                raise ValueError("Smooth SDF must match the complete original table and device")
            smooth_sdf.validate_identity()
        self.smooth_table = (
            smooth_sdf.table
            if smooth_sdf is not None
            else wp.empty(0, dtype=_sdf_type(self.dtype), device=model.device)
        )
        self.shapes = wp.array(shapes, dtype=int, device=model.device)
        self.mapping = wp.array(mapping.astype(np.int32), device=model.device)
        self.triangles = wp.array(triangles, dtype=int, device=model.device)
        self.types = wp.clone(model.shape_type)
        self.bodies = wp.clone(model.shape_body)
        body_local = np.arange(model.body_count, dtype=np.int32)
        if articulation_actor is not None:
            body_local.fill(-1)
            body_local[list(articulation_actor.body_indices)] = np.arange(len(articulation_actor.body_indices))
        self.body_local = wp.array(body_local, dtype=int, device=model.device)
        target_bodies = v["shape_body"].copy()
        dynamic_shapes = target_bodies >= 0
        target_bodies[dynamic_shapes] = body_local[target_bodies[dynamic_shapes]]
        self.target_bodies = wp.array(target_bodies, dtype=int, device=model.device)
        self.sdf_indices = wp.clone(model._shape_sdf_index)
        self.transforms = wp.array(transforms, dtype=self.transform, device=model.device)
        self.scales = wp.array(v["shape_scale"].astype(self.numpy_dtype), dtype=self.vector, device=model.device)
        self.margins = wp.array(v["shape_margin"].astype(self.numpy_dtype), dtype=self.dtype, device=model.device)
        self.area = wp.array(areas, dtype=self.dtype, device=model.device)
        self._started, self._evaluated = False, False
        if samples is not None and samples.count:
            from .contact_actor import _validate_actor_targets  # noqa: PLC0415

            _validate_actor_targets(self, samples)
        # Only queried shapes are targets: particle-flagged shapes without tet triangles are never evaluated.
        queried = shapes if particle_targets else np.empty(0, dtype=np.int32)
        targets = queried if samples is None else np.union1d(queried, np.asarray(samples.targets_used, dtype=np.int32))
        if alignment_policy in WEIGHTED_POLICIES:
            for target in targets[np.isin(v["shape_type"][targets], [int(GeoType.MESH), int(GeoType.CONVEX_MESH)])]:
                index = int(v["_shape_sdf_index"][target])
                if smooth_sdf is None or smooth_sdf.fields[index].representation != "c2-bspline":
                    raise ValueError(
                        f'alignment_policy="{alignment_policy}" with mesh shape {target} requires a bound C2 SDF'
                        " (smooth_sdf=build_smooth_sdf(model))"
                    )
        box_targets = targets[v["shape_type"][targets] == GeoType.BOX]
        if box_smoothing and len(box_targets) and box_smoothing * math.log(6) >= np.min(v["shape_scale"][box_targets]):
            raise ValueError("BOX smoothing must retain an interior")

    @property
    def quaternion_norm_tolerance(self):
        """Unit-quaternion guard selected by native arithmetic precision."""
        return 1e-6 if self.dtype == wp.float32 else 1e-10


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        scalars2d = wp.array2d[dtype]
        geometry = _geometry_type(dtype)
        response = _response_type(dtype)
        wp.overload(_freeze_orientation, {"geometry": geometry, "width": dtype, "eps": dtype})
        wp.overload(_validate_start, {"geometry": geometry, "margins": scalars, "radius": dtype, "smoothing": dtype})
        # Step parameters (``*_arg``) are host scalars or one-element device arrays, see ``scalar_value``.
        for falloff in (dtype, scalars):
            wp.overload(
                _law,
                {
                    "current": geometry,
                    "start": geometry,
                    "margins": scalars,
                    "area": scalars,
                    "radius": dtype,
                    "stiffness": scalars,  # per-sample stiffness
                    "smoothing": dtype,
                    "mu_arg": scalars,  # per-sample friction coefficients (P9f)
                    "falloff_arg": falloff,
                    "energy": scalars2d,
                    "terms": scalars,
                    "normal": vectors,
                    "tangent": vectors,
                    "weights": scalars2d,
                    "local_r": vectors,
                    "omitted": scalars2d,
                    "gap_offsets": scalars,
                    "jacobians": vectors,
                    "response": response,
                    "energy_magnitude": scalars2d,
                    "gap_and_force": scalars2d,
                    "eps": dtype,
                    "identities": wp.array[wp.uint64],
                    "slip_history": _slip_history_type(dtype),
                },
            )


_declare_overloads()
