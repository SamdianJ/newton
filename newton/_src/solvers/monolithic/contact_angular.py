# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pair kinematics of torsional and rolling friction between rigid bodies and links.

A friction pair is a shape pair of the coupled contact whose two sides are rigid bodies, links or static
shapes (kinds ``rigid-static``, ``R-R``, ``A-static``, ``A-A``, ``A-R`` and ``A-self``) and whose combined
torsional or rolling coefficient is positive. Particles have no rotation, so tet, cloth and cable pairs take no
part. For each pair (a, b), in the canonical shape order of the contact samples:

- the relative rotation of the step is ``phi = Log(Q)`` with ``Q = (I + E_b)^T (I + E_a)``, where ``E`` is
  each body's world left rotation step (``R = (I + E) R_n``, zero for a static side); ``Q - I`` is formed from
  the steps without passing through ``I``, so small rotations do not cancel;
- its derivative with respect to a support column j is ``sigma_j J_l^-1(phi) (I + E_b)^T omega_j``, with
  ``sigma_j`` +1 on a's columns and -1 on b's and ``omega_j`` the world angular column of that end;
- the step-start load is ``N = sum_s c_s lambda_s`` over the pair's samples in both directions, with
  ``lambda_s`` the C-IE normal load at the step-start geometry and ``c_s`` the weight the friction of that
  sample carries (1 under ``"guard"``, 0 for a masked sample under ``"mask"``, ``w |g|`` under ``"frozen"`` and
  ``"projected"``, 0 for an uncertified sample); the pair normal is the load-weighted mean of the world sample normals,
  oriented from b to a, and the coherence ``kappa = |sum c lambda sigma n| / N`` lies in [0, 1].

Separate contact patches of one pair merge into one load and one normal. Loads on opposite sides of a shape
cancel in the normal sum; the angular term is to carry ``N kappa = |sum c lambda sigma n|`` (P9f plan U21), so a
nearly cancelling pair contributes little about its rounding-defined axis, and an exactly cancelling one (zero
normal, counted in ``cancelled``) contributes nothing.

The friction law on these pairs (energy, residual, Gauss-Newton tangent with the previous-iterate rule, body
torques) is ``_angular_response``; ``_AngularFrictionProducer`` (``producers.py``) puts it in the solver step.
"""

import json
import math
from typing import Any

import numpy as np
import warp as wp

from .articulation import _packed_column
from .contact import _failure, _geometry_type, _penalty64, _reset_flags
from .contact_actor import _absolute_matrix, _body_pose
from .contact_batch import _batch_types
from .contact_pipeline import _copy_pool_triplets, _reserve_pool_triplets
from .contact_pool import _ContactPool, _pool_types
from .contact_roundoff import _abs_vector, angular_friction_magnitude
from .contact_sampling import _canonical_shapes
from .contact_smoothing import ALIGNMENT_POLICIES
from .floating import _left_jacobian_inverse
from .reductions import SegmentedReduction
from .rigid_pose import _rotation_step
from .segment_graph import _SegmentGraphCache
from .state_checks import scalar_view

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

#: Pair kinds whose two sides rotate as rigid bodies (or are static).
ANGULAR_KINDS = ("rigid-static", "R-R", "A-static", "A-A", "A-R", "A-self")


@wp.func
def _rotation_of(
    body: int,
    kinds: wp.array[int],
    indices: wp.array[int],
    link_rotation_steps: wp.array[Any],
    rigid_rotation_steps: wp.array[Any],
    zero: Any,
):
    """World left rotation step ``E`` of a body (``R = (I + E) R_n``); zero for a static side."""
    result = zero + zero
    if body >= 0:
        local = indices[body]
        if kinds[body] == 1:
            result = _rotation_step(rigid_rotation_steps[local])
        else:
            result = link_rotation_steps[local]
    return result


@wp.func
def relative_rotation(ea: Any, eb: Any):
    """Rotation vector ``Log((I + E_b)^T (I + E_a))`` from the two world left rotation steps.

    ``Q - I = E_a + E_b^T + E_b^T E_a`` keeps the steps' own precision. Smooth for relative angles below pi
    (each end turns less than pi/2 in the step domain); at an exact half turn it returns zero. A nonfinite step
    gives a nonfinite result. Steps far outside the domain (FP32 entries above about 1e19, against at most 2 for a
    rotation step) may overflow ``|s|`` to inf and return zero.
    """
    m = ea + wp.transpose(eb) + wp.transpose(eb) * ea
    s = type(ea[0])(
        type(ea[0, 0])(0.5) * (m[2, 1] - m[1, 2]),
        type(ea[0, 0])(0.5) * (m[0, 2] - m[2, 0]),
        type(ea[0, 0])(0.5) * (m[1, 0] - m[0, 1]),
    )
    cosine = type(ea[0, 0])(1.0) + type(ea[0, 0])(0.5) * (m[0, 0] + m[1, 1] + m[2, 2])
    sine = wp.length(s)
    result = type(s)(0.0)
    if sine > type(sine)(0.0):
        result = s * (wp.atan2(sine, cosine) / sine)
    elif not wp.isfinite(sine) or not wp.isfinite(cosine):
        # Propagate a nonfinite step instead of returning a zero rotation; callers flag it.
        result = s * cosine
    return result


@wp.func
def _angular_column(
    body: int,
    local: int,
    kinds: wp.array[int],
    indices: wp.array[int],
    jw: wp.array2d[Any],
    zero: Any,
):
    """World angular velocity column of one support entry: a link's ``jw`` column, a rigid body's rotation row."""
    result = type(zero)(0.0)
    if kinds[body] == 0:
        result = _packed_column(jw, local)
    elif local >= 3:
        result[local - 3] = type(zero[0])(1.0)
    return result


@wp.kernel
def _angular_samples(
    start: Any,
    samples: Any,
    support: Any,
    bodies: wp.array[int],
    transforms: wp.array[Any],
    poses: wp.array[Any],
    rigid_com: wp.array[Any],
    rigid_rotation: wp.array[Any],
    keys: wp.array[int],
    signs: wp.array[Any],
    smoothing: Any,
    alignment: int,
    terms: wp.array2d[Any],
):
    """Each pair sample's weighted step-start load and load-weighted world normal."""
    i = wp.tid()
    key = keys[i]
    zero = type(smoothing)(0.0)
    for metric in range(4):
        terms[metric, i] = zero
    g = start.gradient[key]
    length = wp.length(g)
    gap = start.distance[key] - samples.gaps[key]
    if start.uncertified[key] != 0 or not wp.isfinite(gap) or not wp.isfinite(length) or length == zero:
        return
    _energy, load, _curvature = _penalty64(gap, samples.stiffness[key] * samples.area[key], smoothing)
    weight = type(smoothing)(1.0)
    if alignment == 1:
        # The mask selects the entire contact term with the step-start collider normal.
        if wp.dot(start.soft_normal[key], g) > zero:
            weight = zero
    elif alignment >= 2:
        # A weight of the step start (``WEIGHTED_POLICIES``) weighs friction by w |g|; a negative w is the
        # undefined-normal sentinel.
        weight = wp.max(start.orientation[key], zero) * length
    value = weight * load
    if value <= zero:
        return
    target = samples.targets[key]
    body = _body_pose(bodies[target], support.kinds, support.indices, support.com, poses, rigid_com, rigid_rotation)
    rotation = wp.quat_to_matrix(wp.transform_get_rotation(body * transforms[target]))
    normal = signs[i] * (rotation * (g / length))
    terms[0, i] = value
    for axis in range(3):
        terms[axis + 1, i] = value * normal[axis]


@wp.kernel
def _angular_pairs(
    sums: wp.array2d[Any],
    contact_flags: wp.array[int],
    load: wp.array[Any],
    normal: wp.array[Any],
    coherence: wp.array[Any],
    cancelled: wp.array[int],
    contact_start_failed: wp.array[int],
    flags: wp.array[int],
):
    """Pair load, unit normal (zero when the loads cancel) and coherence from the ordered sums.

    A failed contact step start leaves stale geometry in some samples: every pair is then zero, and the inherited
    failure is recorded in ``contact_start_failed``, not in ``flags``. The shape contact's own check reports it, so
    the step's failure stays that check's alone (the contact-geometry restart rule needs it unshared).
    """
    p = wp.tid()
    total = sums[p, 0]
    vector = type(normal[0])(sums[p, 1], sums[p, 2], sums[p, 3])
    size = wp.length(vector)
    zero = type(total)(0.0)
    load[p] = zero
    normal[p] = type(vector)(0.0)
    coherence[p] = zero
    if contact_flags[0] != 0:
        contact_start_failed[0] = 1
        return
    if not wp.isfinite(total) or not wp.isfinite(size):
        _failure(flags, p, 1)
        return
    load[p] = total
    if total > zero and size > zero:
        normal[p] = vector / size
        coherence[p] = wp.min(size / total, type(total)(1.0))
    elif total > zero:
        wp.atomic_add(cancelled, 0, 1)


@wp.func
def _relative_rotation_magnitude(ea: Any, eb: Any, phi: Any):
    """Operation magnitude of ``relative_rotation`` (units of phi, no machine epsilon).

    The rotation steps are inputs here, as the step and Jacobian inputs of the shape contact are; their own
    kinematic rounding is not bounded. Two bodies turning together give a small phi with a magnitude of the order
    of their common turn: that cancellation is real.
    """
    absolute_a, absolute_b = _absolute_matrix(ea), wp.transpose(_absolute_matrix(eb))
    m = ea + wp.transpose(eb) + wp.transpose(eb) * ea
    am = (
        absolute_a
        + absolute_b
        + type(ea[0, 0])(4.0) * (absolute_b * absolute_a)
        + type(ea[0, 0])(2.0) * (_absolute_matrix(m))
    )
    half = type(ea[0, 0])(0.5)
    s = type(phi)(half * (m[2, 1] - m[1, 2]), half * (m[0, 2] - m[2, 0]), half * (m[1, 0] - m[0, 1]))
    absolute_s = type(phi)(wp.abs(s[0]), wp.abs(s[1]), wp.abs(s[2]))
    a_s = half * type(phi)(am[2, 1] + am[1, 2], am[0, 2] + am[2, 0], am[1, 0] + am[0, 1]) + absolute_s
    cosine = type(ea[0, 0])(1.0) + half * (m[0, 0] + m[1, 1] + m[2, 2])
    a_c = half * (am[0, 0] + am[1, 1] + am[2, 2]) + type(ea[0, 0])(2.0) * wp.abs(cosine)
    sine = wp.length(s)
    result = a_s
    if sine > type(sine)(0.0):
        a_sine = wp.dot(absolute_s, a_s) / sine + type(sine)(2.0) * sine
        theta = wp.atan2(sine, cosine)
        a_theta = wp.abs(cosine) * a_sine + sine * a_c + type(sine)(4.0) * theta
        ratio = theta / sine
        result = (
            ratio * a_s
            + absolute_s * (a_theta / sine + ratio * a_sine / sine)
            + type(sine)(2.0) * type(phi)(wp.abs(phi[0]), wp.abs(phi[1]), wp.abs(phi[2]))
        )
    return result


@wp.kernel
def _angular_kinematics(
    pair_bodies: wp.array2d[int],
    support_offsets: wp.array[int],
    support_end: wp.array[int],
    support_local: wp.array[int],
    kinds: wp.array[int],
    indices: wp.array[int],
    jw: wp.array2d[Any],
    link_rotation_steps: wp.array[Any],
    rigid_rotation_steps: wp.array[Any],
    rotation: wp.array[Any],
    rotation_magnitude: wp.array[Any],
    lift: wp.array[Any],
    jacobian: wp.array[Any],
    jacobian_magnitude: wp.array[Any],
    flags: wp.array[int],
):
    """Relative rotation ``phi`` of every pair, ``lift = J_l^-1(phi) (I + E_b)^T``, the derivative of phi along
    each support column and their operation magnitudes."""
    p = wp.tid()
    zero = type(rotation[0])(0.0)
    zero_matrix = wp.outer(zero, zero)
    ea = _rotation_of(pair_bodies[p, 0], kinds, indices, link_rotation_steps, rigid_rotation_steps, zero_matrix)
    eb = _rotation_of(pair_bodies[p, 1], kinds, indices, link_rotation_steps, rigid_rotation_steps, zero_matrix)
    phi = relative_rotation(ea, eb)
    rotation[p] = zero
    rotation_magnitude[p] = zero
    lift[p] = zero_matrix
    for c in range(support_offsets[p], support_offsets[p + 1]):
        jacobian[c] = zero
        jacobian_magnitude[c] = zero
    if not wp.isfinite(wp.length(phi)):
        _failure(flags, p, 1)
        return
    step_b = wp.transpose(wp.identity(n=3, dtype=type(phi[0])) + eb)
    inverse = _left_jacobian_inverse(phi)
    lifted = inverse * step_b
    a_phi = _relative_rotation_magnitude(ea, eb, phi)
    # J_l^-1 = I - [phi]/2 + c [phi]^2 with c <= 1/pi^2 below a half turn: its derivative is at most 1/2 + |phi|/4.
    a_inverse = type(phi[0])(0.5) + type(phi[0])(0.25) * wp.length(phi)
    absolute_inverse, absolute_step = _absolute_matrix(inverse), _absolute_matrix(step_b)
    for c in range(support_offsets[p], support_offsets[p + 1]):
        end = support_end[c]
        omega = _angular_column(pair_bodies[p, end], support_local[c], kinds, indices, jw, zero)
        value = lifted * omega
        if end == 1:
            value = -value
        if not wp.isfinite(wp.length(value)):
            _failure(flags, p, 1)
            for k in range(support_offsets[p], support_offsets[p + 1]):
                jacobian[k] = zero
                jacobian_magnitude[k] = zero
            return
        stepped = absolute_step * _abs_vector(omega)
        jacobian[c] = value
        jacobian_magnitude[c] = (
            type(phi[0])(8.0) * (absolute_inverse * stepped) + a_inverse * wp.length(a_phi) * stepped
        )
    rotation[p] = phi
    rotation_magnitude[p] = a_phi
    lift[p] = lifted


@wp.func
def _mollifier(x: Any, falloff: Any):
    """psi'(x) / x, psi(x) and psi''(x) of the C-IE mollifier for x >= 0 (psi'(x) / x = 2 / falloff at 0)."""
    if x < falloff:
        r = x / falloff
        return (
            (type(x)(2.0) - r) / falloff,
            x * r * (type(x)(1.0) - r / type(x)(3.0)),
            (type(x)(2.0) / falloff) * (type(x)(1.0) - r),
        )
    return type(x)(1.0) / x, x - falloff / type(x)(3.0), type(x)(0.0)


@wp.kernel
def _angular_response(
    pair_bodies: wp.array2d[int],
    pair_mu: wp.array2d[Any],
    load: wp.array[Any],
    normal: wp.array[Any],
    coherence: wp.array[Any],
    rotation: wp.array[Any],
    rotation_magnitude: wp.array[Any],
    lift: wp.array[Any],
    jacobian: wp.array[Any],
    jacobian_magnitude: wp.array[Any],
    previous: wp.array[Any],
    support_offsets: wp.array[int],
    support_columns: wp.array[int],
    falloff_arg: wp.array[Any],
    eps: Any,
    candidates: Any,
    kinematics_flags: wp.array[int],
    flags: wp.array[int],
):
    """Write each pair's torsional and rolling friction energy, residual, three nonnegative tangent factors and
    body torques into its pool candidate (identity p). An unloaded pair writes zeros and is not admitted."""
    p = wp.tid()
    zero = eps * type(eps)(0.0)
    begin, end = support_offsets[p], support_offsets[p + 1]
    candidates.identities[p] = wp.uint64(p)
    candidates.support_counts[p] = end - begin
    candidates.force_counts[p] = 0
    candidates.rounding[p] = zero
    for c in range(2):
        candidates.energy[p, c] = zero
        candidates.energy_magnitude[p, c] = zero
        for axis in range(6):
            candidates.pairs[p, c, axis] = zero
    for c in range(3):
        candidates.weights[p, c] = zero
    for j in range(end - begin):
        candidates.columns[p, j] = support_columns[begin + j]
        candidates.residual[p, j] = zero
        candidates.magnitude[p, j] = zero
        for c in range(3):
            candidates.factors[p, c, j] = zero
    for j in range(candidates.force_rows.shape[1]):
        candidates.force_rows[p, j] = 0
        candidates.forces[p, j] = zero
    if kinematics_flags[0] != 0:
        return
    # The pair carries N kappa = |sum c lambda sigma n| (plan U21): zero for cancelling and unloaded pairs.
    amplitude = load[p] * coherence[p]
    n = normal[p]
    if not (amplitude > zero) or wp.length(n) == zero:
        return
    falloff = falloff_arg[0]
    mu_t, mu_r = pair_mu[p, 0], pair_mu[p, 1]
    phi = rotation[p]
    twist = wp.dot(n, phi)
    h_t, psi_t, d_t = _mollifier(wp.abs(twist), falloff)
    v = phi - twist * n
    rho = wp.length(v)
    h_r, psi_r, d_r = _mollifier(rho, falloff)
    torsion, rolling = mu_t * amplitude, mu_r * amplitude
    g = (torsion * h_t * twist) * n + (rolling * h_r) * v
    energy = torsion * psi_t + rolling * psi_r
    # Gauss-Newton weights; a component whose sign reversed against the previous Newton iterate takes the
    # curvature of the quadratic upper bound instead (plan U17, as cable friction).
    before = previous[p]
    twist_before = wp.dot(n, before)
    w0 = torsion * d_t
    if twist * twist_before < zero:
        w0 = torsion * h_t
    w2 = rolling * h_r
    w1 = rolling * d_r
    if rho > zero and wp.dot(v, before - twist_before * n) < zero:
        w1 = w2
    t = type(n)(0.0)
    if rho > zero:
        t = v / rho
    else:
        reference = type(n)(type(zero)(1.0), zero, zero)
        if wp.abs(n[1]) < wp.abs(n[0]) and wp.abs(n[1]) <= wp.abs(n[2]):
            reference = type(n)(zero, type(zero)(1.0), zero)
        elif wp.abs(n[2]) < wp.abs(n[0]):
            reference = type(n)(zero, zero, type(zero)(1.0))
        t = wp.normalize(wp.cross(n, reference))
    across = wp.cross(n, t)
    a_e, a_g = angular_friction_magnitude(phi, rotation_magnitude[p], n, mu_t, mu_r, amplitude, falloff, eps)
    absolute_g = _abs_vector(g)
    # A fresh typed zero for each accumulator: Warp binds a tuple assignment of one value to a single variable, and
    # the loop's in-place updates would then share it (and ``zero``).
    largest = type(eps)(0.0)
    first = type(eps)(0.0)
    for j in range(end - begin):
        column = jacobian[begin + j]
        absolute_column = _abs_vector(column)
        candidates.residual[p, j] = wp.dot(column, g)
        candidates.magnitude[p, j] = (
            wp.dot(absolute_column, a_g)
            + wp.dot(absolute_g, jacobian_magnitude[begin + j])
            + type(zero)(8.0) * wp.dot(absolute_column, absolute_g)
        )
        f0, f1, f2 = wp.dot(n, column), wp.dot(t, column), wp.dot(across, column)
        candidates.factors[p, 0, j] = f0
        candidates.factors[p, 1, j] = f1
        candidates.factors[p, 2, j] = f2
        first = wp.max(first, wp.abs(f0))
        largest = wp.max(largest, wp.max(wp.abs(f0), wp.max(wp.abs(f1), wp.abs(f2))))
    candidates.weights[p, 0] = w0
    candidates.weights[p, 1] = w1
    candidates.weights[p, 2] = w2
    candidates.energy[p, 1] = energy
    candidates.energy_magnitude[p, 1] = a_e
    # The pool divides the rounding by the largest first-factor value; the coordinate size whose rounding moves
    # phi by its magnitude is that magnitude over the largest factor value. A pair without a torsion factor
    # (every column perpendicular to n) has no rounding length.
    if largest > zero:
        candidates.rounding[p] = wp.length(rotation_magnitude[p]) * first / largest
    # Torque on a: -(I + E_b) J_l^-T g (minus the gradient with respect to a's world rotation); b takes the opposite.
    torque = -(wp.transpose(lift[p]) * g)
    f = int(0)
    for side in range(2):
        body = pair_bodies[p, side]
        value = torque
        if side == 1:
            value = -torque
        for axis in range(3):
            candidates.pairs[p, side, axis + 3] = value[axis]
        if body >= 0:
            for axis in range(3):
                candidates.force_rows[p, f] = 6 * body + 3 + axis
                candidates.forces[p, f] = value[axis]
                f += 1
    candidates.force_counts[p] = f
    # The weights are nonnegative by construction; a negative or nonfinite one is reported, not assembled.
    if (
        not wp.isfinite(energy)
        or not wp.isfinite(wp.length(g))
        or not wp.isfinite(w0 + w1 + w2)
        or not (w0 >= zero)
        or not (w1 >= zero)
        or not (w2 >= zero)
    ):
        _failure(flags, p, 1)


@wp.kernel
def _add_joint_force(rows: wp.array[int], residual: wp.array[Any], result: wp.array[Any]):
    """Add the generalized force -r of the pair torques to the joint force rows."""
    i = wp.tid()
    if rows[i] >= 0:
        result[i] = result[i] - type(result[0])(residual[rows[i]])


@wp.kernel
def _add_body_torques(forces: wp.array[Any], result: wp.array[Any]):
    i = wp.tid()
    result[i] = result[i] + type(result[0])(forces[i])


def angular_velocity_scale(value, numpy_dtype):
    """Validate the angular friction velocity scale [rad/s]: finite, positive and representable."""
    finite = False
    if not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.integer, np.floating)):
        try:
            finite = math.isfinite(float(value))
        except OverflowError:
            finite = False
    if not finite or value <= 0:
        raise ValueError(f"angular_friction_velocity_scale must be finite and positive [rad/s], got {value!r}")
    with np.errstate(over="ignore", under="ignore"):
        native = numpy_dtype(value)
    if not np.isfinite(native) or native <= 0:
        raise ValueError(
            f"angular_friction_velocity_scale {value!r} rad/s is not representable in {np.dtype(numpy_dtype).name}"
        )
    return native


def angular_falloff(scale, dt, numpy_dtype):
    """Falloff angle ``omega_s dt`` [rad] in native arithmetic; positive and finite or an error."""
    with np.errstate(over="ignore", under="ignore"):
        value = numpy_dtype(scale) * numpy_dtype(dt)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"angular_friction_velocity_scale {scale!r} rad/s times dt {dt!r} s gives the falloff angle "
            f"{float(value)!r} in {np.dtype(numpy_dtype).name}; it must be finite and positive"
        )
    return value


class _AngularFriction:
    """Friction pair table, step-start pair loads, pair rotation kinematics and the angular friction law.

    Built from a contact objective with actor samples and the solver's resolved friction coefficients. All
    arrays are allocated once here and are direct attributes. The step-start load and normal are written by
    :meth:`begin_step` from the contact batch's step-start geometry, after the contact's own ``begin_step``,
    and do not change within the step. :meth:`evaluate` writes every pair's energy, residual, tangent and torques
    into its own pool (one candidate per pair, identity = pair index); ``velocity_scale`` [rad/s] sets the falloff
    angle ``velocity_scale * dt`` of the regularization.
    """

    def __init__(self, contact, friction, *, velocity_scale=0.1, use_cuda_graph=False):
        samples = contact.actor_samples
        self.contact, self.device = contact, contact.model.device
        self.dtype, self.numpy_dtype, self.vector = contact.dtype, contact.numpy_dtype, contact.vector
        batch = contact._batch
        model = contact.model
        bodies = contact.bodies.numpy()
        labels = list(model.shape_label)

        def name(shape):
            return repr(labels[shape]) if shape < len(labels) and labels[shape] else f"shape {shape}"

        support_offsets = batch.support.offsets.numpy()
        support_columns = batch.support.columns.numpy()
        support_local = batch.support.local.numpy()

        def body_support(body):
            if body < 0:
                return []
            begin, end = int(support_offsets[body]), int(support_offsets[body + 1])
            return list(zip(support_columns[begin:end].tolist(), support_local[begin:end].tolist(), strict=True))

        ranges = {}
        if samples is not None and samples.count:
            rank = {s: i for i, s in enumerate(_canonical_shapes(samples.actors, range(model.shape_count)))}
            sources, targets = samples.source_shapes, samples.targets
            for i in range(samples.material_start):
                source, target = int(sources[i]), int(targets[i])
                if source < 0:
                    continue
                key = tuple(sorted((source, target)))
                first, _end, count = ranges.get(key, (i, i, 0))
                ranges[key] = (first, i + 1, count + 1)
        pairs, mus, sample_ranges, columns = [], [], [], []
        with np.errstate(over="ignore", under="ignore"):
            for key, (first, end, count) in ranges.items():
                if samples.pair_kinds.get(key) not in ANGULAR_KINDS:
                    continue
                a, b = sorted(key, key=rank.get)
                if bodies[a] == bodies[b]:
                    # Two shapes of one body never rotate relative to each other.
                    continue
                _mu, torsional, rolling = friction.pair(("shape", a), ("shape", b), reachable=False)
                if torsional == 0 and rolling == 0:
                    continue
                if count != end - first:
                    # A pair's samples must be one run of the actor samples; a gap would split its ordered sums.
                    raise ValueError(
                        f"Contact samples of the shape pair ({name(a)}, {name(b)}) are not contiguous; angular "
                        "friction needs each pair's samples in one run"
                    )
                native = np.asarray((torsional, rolling), dtype=self.numpy_dtype)
                if not np.isfinite(native).all() or np.any((native == 0) & (np.asarray((torsional, rolling)) != 0)):
                    raise ValueError(
                        f"Torsional and rolling friction coefficients ({torsional!r}, {rolling!r}) m of the shape "
                        f"pair ({name(a)}, {name(b)}) are not representable in {np.dtype(self.numpy_dtype).name}"
                    )
                ends = [body_support(int(bodies[s])) for s in (a, b)]
                # Like the contact projection, two bodies of one tree drop the columns on their common root path:
                # those DoFs move both ends together and leave the relative rotation unchanged.
                shared = 0
                if bodies[a] >= 0 and bodies[b] >= 0:
                    while shared < min(len(ends[0]), len(ends[1])) and ends[0][shared][0] == ends[1][shared][0]:
                        shared += 1
                pairs.append((a, b))
                mus.append(native)
                sample_ranges.append((first, end))
                columns.append([(row, side, local) for side in (0, 1) for row, local in ends[side][shared:]])
        self.count = len(pairs)
        self.pairs = tuple(pairs)
        self.kinds = tuple(samples.pair_kinds[tuple(sorted(p))] for p in pairs)
        legacy = contact.legacy_count
        keys, signs, groups, sample_offsets = [], [], [], [0]
        for (_a, b), (first, end) in zip(pairs, sample_ranges, strict=True):
            begin = len(keys)
            for i in range(first, end):
                keys.append(legacy + i)
                signs.append(1.0 if int(samples.targets[i]) == b else -1.0)
            groups.append(np.arange(begin, len(keys), dtype=np.int32))
            sample_offsets.append(len(keys))
        offsets = np.cumsum([0, *(len(c) for c in columns)]).astype(np.int32)
        flat = [entry for c in columns for entry in c]
        device, dtype = self.device, self.dtype

        def array(values, scalar, shape=None):
            values = np.asarray(values)
            if shape is not None:
                values = values.reshape(shape)
            return wp.array(values, dtype=scalar, device=device)

        self.pair_shapes = array(pairs, int, (self.count, 2))
        self.pair_bodies = array([[int(bodies[s]) for s in p] for p in pairs], int, (self.count, 2))
        self.pair_mu = array(mus, dtype, (self.count, 2))
        self.sample_offsets = array(sample_offsets, int)
        self.sample_keys = array(keys, int)
        self.sample_signs = array(np.asarray(signs, dtype=self.numpy_dtype), dtype)
        self.support_offsets = array(offsets, int)
        self.support_columns = array([c[0] for c in flat], int)
        self.support_end = array([c[1] for c in flat], int)
        self.support_local = array([c[2] for c in flat], int)
        self.load = wp.zeros(self.count, dtype=dtype, device=device)
        self.normal = wp.zeros(self.count, dtype=self.vector, device=device)
        self.coherence = wp.zeros(self.count, dtype=dtype, device=device)
        self.rotation = wp.zeros(self.count, dtype=self.vector, device=device)
        self.jacobian = wp.zeros(len(flat), dtype=self.vector, device=device)
        # Step-start failures (begin_step) and kinematics failures (each kinematics call) are reported apart, as
        # [largest code, smallest pair, code bits]: code 1 is a nonfinite pair value. A failed contact step start
        # (every pair zero) is the shape contact's failure; it is recorded in contact_start_failed only.
        self.start_flags = wp.zeros(3, dtype=int, device=device)
        self.contact_start_failed = wp.zeros(1, dtype=int, device=device)
        self.flags = wp.zeros(3, dtype=int, device=device)
        # The response launch reads the kinematics result from this copy while its own threads add to ``flags``.
        self._kinematics_flags = wp.zeros(3, dtype=int, device=device)
        self.cancelled = wp.zeros(1, dtype=int, device=device)
        self._terms = wp.zeros((4, len(keys)), dtype=dtype, device=device)
        self._sums = SegmentedReduction(len(keys), groups, 4, dtype=dtype, device=device)
        self._alignment = ALIGNMENT_POLICIES.index(contact._alignment_policy)
        self.velocity_scale = angular_velocity_scale(velocity_scale, self.numpy_dtype)
        # Law inputs and outputs: magnitudes and lift of the kinematics, the iterate history of the tangent rule
        # (the current and the previous Newton iterate's phi) and the falloff angle.
        self.rotation_magnitude = wp.zeros(self.count, dtype=self.vector, device=device)
        self.lift = wp.zeros(self.count, dtype=contact.matrix, device=device)
        self.jacobian_magnitude = wp.zeros(len(flat), dtype=self.vector, device=device)
        self.iterate_rotation = wp.zeros(self.count, dtype=self.vector, device=device)
        self.previous_rotation = wp.zeros(self.count, dtype=self.vector, device=device)
        self._falloff = wp.zeros(1, dtype=dtype, device=device)
        self._falloff_value = None
        self._append_base = wp.zeros(1, dtype=int, device=device)
        width = max((len(c) for c in columns), default=0)
        self.pool = None
        if self.count:
            self.pool = _ContactPool(
                contact.layout.scalar_dof_count,
                6 * model.body_count,
                self.count,
                self.count * width,
                max(1, width),
                self.count,
                dtype,
                device,
                use_cuda_graph=use_cuda_graph,
                force_terms=6,
                # The rounding length moves the relative rotation angle, which every factor reads.
                rounding_factors=3,
            )
            self.pool.candidates.count.fill_(self.count)
            for rows in (self.pool._identity, self.pool.energy, self.pool.residual, self.pool.force):
                for buffer in rows.buffers():
                    buffer.zero_()
        self.triplet_capacity = 0 if self.pool is None else self.pool.triplet_capacity
        self.graphs = _SegmentGraphCache(device, enabled=use_cuda_graph and device.is_cuda)
        self.evaluation_generation = 0
        self.assembled_generation = -1
        self._last_assembly = None
        self.config = {
            "rule": "pair-lumped/step-start-load-times-coherence/log-relative/gn-previous-iterate/v1",
            "normal": "load-weighted-signed-mean",
            "angular_friction_velocity_scale": float(self.velocity_scale),
            "pairs": [[int(a), int(b)] for a, b in pairs],
            "pair_mu": np.asarray(mus, dtype=np.float64).reshape(-1, 2).tolist(),
        }
        self.identity = np.frombuffer(json.dumps(self.config, sort_keys=True).encode(), dtype=np.uint8)

    def buffers(self):
        """Every owned device array, for graph bindings."""
        return (
            *(value for value in vars(self).values() if isinstance(value, wp.array)),
            *self._sums.buffers(),
            *(() if self.pool is None else self.pool.buffers()),
        )

    @property
    def energy(self):
        return self.pool.energy.result[:2]

    @property
    def absolute_energy(self):
        return self.pool.energy.result[2:]

    def begin_step(self):
        """Write each pair's step-start load, normal and coherence from the contact batch's step start, and start
        the iterate history over.

        Runs after the contact's own ``begin_step``; reads its frozen geometry and step-start poses only. A
        failed contact step start zeroes every pair and sets ``contact_start_failed`` (the shape contact reports the
        failure); exactly cancelling pairs are counted in ``cancelled``.
        """
        batch = self.contact._batch
        if not batch._started:
            raise ValueError("Angular friction needs the contact step start")
        self.reset_step_history()
        self.graphs.run("angular_start", (), (*self.buffers(), *batch.buffers()), self._begin_step, warmup=False)

    def _begin_step(self):
        batch, contact = self.contact._batch, self.contact
        wp.launch(_reset_flags, 1, [self.start_flags], device=self.device)
        self.cancelled.zero_()
        self.contact_start_failed.zero_()
        if not self.count:
            return
        wp.launch(
            _angular_samples,
            self.sample_keys.size,
            [
                batch.start,
                batch.all_samples,
                batch.support,
                contact.bodies,
                contact.transforms,
                batch._start_poses,
                batch._start_rigid_com,
                batch._start_rigid_rotation,
                self.sample_keys,
                self.sample_signs,
                self.dtype(contact.parameters[3]),
                self._alignment,
                self._terms,
            ],
            device=self.device,
        )
        sums = self._sums.reduce(self._terms)
        wp.launch(
            _angular_pairs,
            self.count,
            [
                sums,
                batch.start_flags,
                self.load,
                self.normal,
                self.coherence,
                self.cancelled,
                self.contact_start_failed,
                self.start_flags,
            ],
            device=self.device,
        )

    def reset_step_history(self):
        """Start the iterate history over (step start, and the restart from the step start)."""
        self.iterate_rotation.zero_()
        self.previous_rotation.zero_()

    def accept_iterate(self):
        """A candidate became the next iterate: the current iterate's phi becomes the previous one."""
        wp.copy(self.previous_rotation, self.iterate_rotation)

    def kinematics(self, jw, link_rotation_steps, rigid_rotation_steps):
        """Write each pair's relative rotation ``phi``, its derivative along each support column and their
        magnitudes.

        ``jw`` is the articulation angular Jacobian, ``link_rotation_steps`` the links' world left rotation steps
        ``E`` and ``rigid_rotation_steps`` the rigid bodies' rotation step quaternions, as the contact receives
        them.
        """
        wp.launch(_reset_flags, 1, [self.flags], device=self.device)
        if not self.count:
            return
        self._kinematics(jw, link_rotation_steps, rigid_rotation_steps)

    def _kinematics(self, jw, link_rotation_steps, rigid_rotation_steps):
        batch = self.contact._batch
        wp.launch(
            _angular_kinematics,
            self.count,
            [
                self.pair_bodies,
                self.support_offsets,
                self.support_end,
                self.support_local,
                batch.support.kinds,
                batch.support.indices,
                jw,
                link_rotation_steps,
                rigid_rotation_steps,
                self.rotation,
                self.rotation_magnitude,
                self.lift,
                self.jacobian,
                self.jacobian_magnitude,
                self.flags,
            ],
            device=self.device,
        )

    def evaluate(self, jw, link_rotation_steps, rigid_rotation_steps, dt, *, build_tangent=True):
        """Evaluate every pair's friction at the given rotation steps into the pool.

        ``build_tangent`` marks an evaluation of the current Newton iterate (the default) rather than of a
        line-search trial; it records that iterate's phi. The tangent compares each pair's phi with the previous
        iterate's, which only :meth:`accept_iterate` advances, so trials leave the history alone.
        """
        if not self.count:
            return
        falloff = angular_falloff(self.velocity_scale, dt, self.numpy_dtype)
        if falloff != self._falloff_value:
            self._falloff.fill_(self.dtype(falloff))
            self._falloff_value = falloff
        batch = self.contact._batch
        buffers = (
            *self.buffers(),
            batch.support.kinds,
            batch.support.indices,
            jw,
            link_rotation_steps,
            rigid_rotation_steps,
        )
        self.graphs.run(
            "angular_response",
            (),
            buffers,
            lambda: self._evaluate(jw, link_rotation_steps, rigid_rotation_steps),
            warmup=False,
        )
        self.pool.evaluate()
        if build_tangent:
            wp.copy(self.iterate_rotation, self.rotation)
        self.evaluation_generation += 1
        self.assembled_generation = -1

    def _evaluate(self, jw, link_rotation_steps, rigid_rotation_steps):
        wp.launch(_reset_flags, 1, [self.flags], device=self.device)
        self._kinematics(jw, link_rotation_steps, rigid_rotation_steps)
        wp.copy(self._kinematics_flags, self.flags)
        wp.launch(
            _angular_response,
            self.count,
            [
                self.pair_bodies,
                self.pair_mu,
                self.load,
                self.normal,
                self.coherence,
                self.rotation,
                self.rotation_magnitude,
                self.lift,
                self.jacobian,
                self.jacobian_magnitude,
                self.previous_rotation,
                self.support_offsets,
                self.support_columns,
                self._falloff,
                self.dtype(np.finfo(self.numpy_dtype).eps),
                self.pool.candidates,
                self._kinematics_flags,
                self.flags,
            ],
            device=self.device,
        )

    def assemble(self, assembly):
        """Append the pool's tangent triplets once per assembly."""
        if self._last_assembly == assembly.generation:
            raise ValueError("Angular friction COO may be appended only once per assembly")
        if self.pool is not None:
            wp.launch(
                _reserve_pool_triplets,
                1,
                [self.pool.records, self.flags, assembly.global_scalar_triplets, self._append_base],
                device=self.device,
            )
            if self.pool.triplet_capacity:
                workers = min(self.pool.triplet_capacity, 65536)
                wp.launch(
                    _copy_pool_triplets,
                    workers,
                    [self.pool.records, assembly.global_scalar_triplets, self._append_base, workers],
                    device=self.device,
                )
        self.assembled_generation = self.evaluation_generation
        self._last_assembly = assembly.generation

    def publish(self, history, joint_rows):
        """Add the final evaluation's pair torques to the published contact body and joint forces.

        The shape contact writes these fields first (producer order); angular friction adds to them.
        """
        if self.pool is None:
            return
        if self.assembled_generation != self.evaluation_generation:
            raise ValueError("Angular friction torques require the final assembled evaluation")
        body_force = scalar_view(history.contact_body_force)
        if body_force.size:
            wp.launch(_add_body_torques, body_force.size, [self.pool.force.result, body_force], device=self.device)
        if joint_rows.size:
            wp.launch(
                _add_joint_force,
                joint_rows.size,
                [joint_rows, self.pool.residual.result, history.contact_joint_force],
                device=self.device,
            )


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    precisions = (
        (wp.float32, wp.vec3f, wp.mat33f, wp.quatf, wp.transformf),
        (wp.float64, wp.vec3d, wp.mat33d, wp.quatd, wp.transformd),
    )
    for dtype, vector, matrix, quat, transform in precisions:
        scalars, vectors, matrices = wp.array[dtype], wp.array[vector], wp.array[matrix]
        samples, support = _batch_types(dtype)
        wp.overload(
            _angular_samples,
            {
                "start": _geometry_type(dtype),
                "samples": samples,
                "support": support,
                "transforms": wp.array[transform],
                "poses": wp.array[transform],
                "rigid_com": vectors,
                "rigid_rotation": wp.array[quat],
                "signs": scalars,
                "smoothing": dtype,
                "terms": wp.array2d[dtype],
            },
        )
        wp.overload(
            _angular_pairs, {"sums": wp.array2d[dtype], "load": scalars, "normal": vectors, "coherence": scalars}
        )
        wp.overload(
            _angular_kinematics,
            {
                "jw": wp.array2d[vector],
                "link_rotation_steps": matrices,
                "rigid_rotation_steps": wp.array[quat],
                "rotation": vectors,
                "rotation_magnitude": vectors,
                "lift": matrices,
                "jacobian": vectors,
                "jacobian_magnitude": vectors,
            },
        )
        wp.overload(
            _angular_response,
            {
                "pair_mu": wp.array2d[dtype],
                "load": scalars,
                "normal": vectors,
                "coherence": scalars,
                "rotation": vectors,
                "rotation_magnitude": vectors,
                "lift": matrices,
                "jacobian": vectors,
                "jacobian_magnitude": vectors,
                "previous": vectors,
                "falloff_arg": scalars,
                "eps": dtype,
                "candidates": _pool_types(dtype)[0],
            },
        )
        wp.overload(_add_joint_force, {"residual": scalars, "result": scalars})
        wp.overload(_add_body_torques, {"forces": scalars, "result": scalars})


_declare_overloads()
