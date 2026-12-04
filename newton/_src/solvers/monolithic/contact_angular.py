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
  sample carries (1 under ``"guard"``, 0 for a masked sample under ``"mask"``, ``w |g|`` under ``"frozen"``,
  0 for an uncertified sample); the pair normal is the load-weighted mean of the world sample normals,
  oriented from b to a, and the coherence ``kappa = |sum c lambda sigma n| / N`` lies in [0, 1].

Separate contact patches of one pair merge into one load and one normal. Loads on opposite sides of a shape
cancel in the normal sum; the angular term is to carry ``N kappa = |sum c lambda sigma n|`` (P9f plan U21), so a
nearly cancelling pair contributes little about its rounding-defined axis, and an exactly cancelling one (zero
normal, counted in ``cancelled``) contributes nothing.

This module builds the table and the kinematics only; the friction law and its producer come later (P9f PR3b).
"""

import math
from typing import Any

import numpy as np
import warp as wp

from .articulation import _packed_column
from .contact import _failure, _penalty64, _reset_flags
from .contact_actor import _body_pose
from .contact_sampling import _canonical_shapes
from .floating import _left_jacobian_inverse
from .reductions import SegmentedReduction
from .rigid_pose import _rotation_step

wp.set_module_options({"fuse_fp": False})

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
    stiffness: Any,
    smoothing: Any,
    alignment: int,
    terms: wp.array2d[Any],
):
    """Each pair sample's weighted step-start load and load-weighted world normal."""
    i = wp.tid()
    key = keys[i]
    zero = type(stiffness)(0.0)
    for metric in range(4):
        terms[metric, i] = zero
    g = start.gradient[key]
    length = wp.length(g)
    gap = start.distance[key] - samples.gaps[key]
    if start.uncertified[key] != 0 or not wp.isfinite(gap) or not wp.isfinite(length) or length == zero:
        return
    _energy, load, _curvature = _penalty64(gap, stiffness * samples.area[key], smoothing)
    weight = type(stiffness)(1.0)
    if alignment == 1:
        # The mask selects the entire contact term with the step-start collider normal.
        if wp.dot(start.soft_normal[key], g) > zero:
            weight = zero
    elif alignment == 2:
        # Frozen orientation weighs friction by w |g|; a negative w is the undefined-normal sentinel.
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
    flags: wp.array[int],
):
    """Pair load, unit normal (zero when the loads cancel) and coherence from the ordered sums.

    A failed contact step start leaves stale geometry in some samples: every pair is then zero and flagged.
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
        _failure(flags, p, 2)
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
    jacobian: wp.array[Any],
    flags: wp.array[int],
):
    """Relative rotation ``phi`` of every pair and its derivative along each support column."""
    p = wp.tid()
    zero = type(rotation[0])(0.0)
    zero_matrix = wp.outer(zero, zero)
    ea = _rotation_of(pair_bodies[p, 0], kinds, indices, link_rotation_steps, rigid_rotation_steps, zero_matrix)
    eb = _rotation_of(pair_bodies[p, 1], kinds, indices, link_rotation_steps, rigid_rotation_steps, zero_matrix)
    phi = relative_rotation(ea, eb)
    rotation[p] = zero
    for c in range(support_offsets[p], support_offsets[p + 1]):
        jacobian[c] = zero
    if not wp.isfinite(wp.length(phi)):
        _failure(flags, p, 1)
        return
    lift = _left_jacobian_inverse(phi) * wp.transpose(wp.identity(n=3, dtype=type(phi[0])) + eb)
    for c in range(support_offsets[p], support_offsets[p + 1]):
        end = support_end[c]
        omega = _angular_column(pair_bodies[p, end], support_local[c], kinds, indices, jw, zero)
        value = lift * omega
        if end == 1:
            value = -value
        if not wp.isfinite(wp.length(value)):
            _failure(flags, p, 1)
            for k in range(support_offsets[p], support_offsets[p + 1]):
                jacobian[k] = zero
            return
        jacobian[c] = value
    rotation[p] = phi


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
    """Friction pair table, step-start pair loads and pair rotation kinematics.

    Built from a contact objective with actor samples and the solver's resolved friction coefficients. All
    arrays are allocated once here and are direct attributes. The step-start load and normal are written by
    :meth:`begin_step` from the contact batch's step-start geometry, after the contact's own ``begin_step``,
    and do not change within the step.
    """

    def __init__(self, contact, friction):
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
        # [largest code, smallest pair, code bits]: code 1 is a nonfinite pair value, code 2 in start_flags a failed
        # contact step start (every pair zero).
        self.start_flags = wp.zeros(3, dtype=int, device=device)
        self.flags = wp.zeros(3, dtype=int, device=device)
        self.cancelled = wp.zeros(1, dtype=int, device=device)
        self._terms = wp.zeros((4, len(keys)), dtype=dtype, device=device)
        self._sums = SegmentedReduction(len(keys), groups, 4, dtype=dtype, device=device)
        self._alignment = {"guard": 0, "mask": 1, "frozen": 2}[contact._alignment_policy]

    def buffers(self):
        """Every owned device array, for graph bindings."""
        return (
            *(value for value in vars(self).values() if isinstance(value, wp.array)),
            *self._sums.buffers(),
        )

    def begin_step(self):
        """Write each pair's step-start load, normal and coherence from the contact batch's step start.

        Runs after the contact's own ``begin_step``; reads its frozen geometry and step-start poses only. A
        failed contact step start zeroes every pair and sets ``start_flags``; exactly cancelling pairs are counted
        in ``cancelled``.
        """
        batch, contact = self.contact._batch, self.contact
        if not batch._started:
            raise ValueError("Angular friction needs the contact step start")
        wp.launch(_reset_flags, 1, [self.start_flags], device=self.device)
        self.cancelled.zero_()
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
                self.dtype(contact.parameters[0]),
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
            [sums, batch.start_flags, self.load, self.normal, self.coherence, self.cancelled, self.start_flags],
            device=self.device,
        )

    def kinematics(self, jw, link_rotation_steps, rigid_rotation_steps):
        """Write each pair's relative rotation ``phi`` and its derivative along each support column.

        ``jw`` is the articulation angular Jacobian, ``link_rotation_steps`` the links' world left rotation steps
        ``E`` and ``rigid_rotation_steps`` the rigid bodies' rotation step quaternions, as the contact receives
        them.
        """
        batch = self.contact._batch
        wp.launch(_reset_flags, 1, [self.flags], device=self.device)
        if not self.count:
            return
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
                self.jacobian,
                self.flags,
            ],
            device=self.device,
        )
