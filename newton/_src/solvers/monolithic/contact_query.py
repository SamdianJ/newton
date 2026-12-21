# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed-capacity BVH contact candidates; geometry and law envelope construction remain separate."""

import warnings
from typing import Any

import numpy as np
import warp as wp
from warp.utils import array_scan

from .contact_pool import _CONTACT_WORKERS, _merge_contact_keys

wp.set_module_options({"enable_backward": False})


@wp.func_native("""
    float value = static_cast<float>(x);
    if (wp::float64(value) > x) {
        wp::uint32 bits;
        memcpy(&bits, &value, sizeof(bits));
        if (value == 0.0f) bits = 0x80000001U;
        else if (value > 0.0f) --bits;
        else ++bits;
        memcpy(&value, &bits, sizeof(value));
    }
    return value;
""")
def _lower_float(x: wp.float64) -> float: ...


@wp.kernel(enable_backward=False)
def _copy_bounds(
    lower: wp.array[Any],
    upper: wp.array[Any],
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
    status: wp.array[int],
):
    i = wp.tid()
    lo, hi = wp.vec3(), wp.vec3()
    valid = True
    for axis in range(3):
        a, b = wp.float64(lower[i][axis]), wp.float64(upper[i][axis])
        lo[axis] = _lower_float(a)
        hi[axis] = -_lower_float(-b)
        valid = valid and wp.isfinite(a) and wp.isfinite(b) and a <= b
    if not valid or not wp.isfinite(lo) or not wp.isfinite(hi):
        wp.atomic_or(status, 0, 1)
        lo, hi = wp.vec3(), wp.vec3()
    out_lower[i] = lo
    out_upper[i] = hi


@wp.func
def _allowed(source: int, target: int, offsets: wp.array[int], sources: wp.array[int]):
    lo, hi = offsets[target] + 0, offsets[target + 1] + 0
    end = hi
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if sources[mid] < source:
            lo = mid + 1
        else:
            hi = mid
    return lo < end and sources[lo] == source


@wp.func
def _emit_candidates(
    face: int,
    target: int,
    targets: int,
    samples_per_patch: int,
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    count: wp.array[int],
    dropped: wp.array[wp.int64],
):
    # One add reserves the whole patch; the slots past the capacity are dropped and the count is clamped after the
    # query (``_clamp_count``). A full query adds nothing more, so the count stays far from int32 overflow.
    reserved = int(0)
    if wp.atomic_add(count, 0, 0) < keys.shape[0]:
        slot = wp.atomic_add(count, 0, samples_per_patch)
        reserved = wp.max(0, wp.min(samples_per_patch, keys.shape[0] - slot))
    for sample in range(reserved):
        # Stable geometric ordinal, independent of the reservation order.
        keys[slot + sample] = (wp.uint64(face) * wp.uint64(targets) + wp.uint64(target)) * wp.uint64(
            samples_per_patch
        ) + wp.uint64(sample)
        indices[slot + sample] = slot + sample
    if reserved < samples_per_patch:
        wp.atomic_add(dropped, 0, wp.int64(samples_per_patch - reserved))


@wp.kernel(enable_backward=False)
def _clamp_count(count: wp.array[int], capacity: int):
    count[0] = wp.min(count[0], capacity)


@wp.kernel(enable_backward=False)
def _finite_bounds(
    targets: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    finite_lower: wp.array[wp.vec3],
    finite_upper: wp.array[wp.vec3],
):
    i = wp.tid()
    finite_lower[i] = lower[targets[i]]
    finite_upper[i] = upper[targets[i]]


@wp.kernel(enable_backward=False)
def _query_faces(
    bvh: wp.uint64,
    face_sources: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    finite_targets: wp.array[int],
    targets: int,
    samples_per_patch: int,
    offsets: wp.array[int],
    sources: wp.array[int],
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    count: wp.array[int],
    dropped: wp.array[wp.int64],
    status: wp.array[int],
):
    face = wp.tid()
    if status[0] != 0:
        return
    query = wp.bvh_query_aabb(bvh, lower[face], upper[face])
    item = int(0)
    while wp.bvh_query_next(query, item):
        target = finite_targets[item]
        if _allowed(face_sources[face], target, offsets, sources):
            _emit_candidates(face, target, targets, samples_per_patch, keys, indices, count, dropped)


@wp.func
def _below(lower: wp.vec3, upper: wp.vec3, normal: wp.vec3d, limit: wp.float64, tolerance: wp.float64):
    """Whether a face box reaches the half-space {x: n.x <= limit}: its lowest corner x along n, in FP64, lies at
    most ``limit`` above the origin. The allowance 4 eps sum |n_i x_i| covers the rounding of the sum (an FMA
    included) and ``tolerance`` sum_i max(|lower_i|, |upper_i|) a plane frame that is not exactly the unit
    normal's, wherever the sample lies in the box, so a box that reaches the half-space is never dropped; a limit
    of +inf keeps every box."""
    lowest = wp.float64(0.0)
    scale = wp.float64(0.0)
    extent = wp.float64(0.0)
    for axis in range(3):
        x = wp.float64(lower[axis])
        if normal[axis] < wp.float64(0.0):
            x = wp.float64(upper[axis])
        term = normal[axis] * x
        lowest += term
        scale += wp.abs(term)
        extent += wp.max(wp.abs(wp.float64(lower[axis])), wp.abs(wp.float64(upper[axis])))
    return lowest <= limit + wp.float64(4.0 * 2.220446049250313e-16) * scale + tolerance * extent


@wp.kernel(enable_backward=False)
def _query_planes(
    face_sources: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    planes: wp.array[int],
    normals: wp.array[wp.vec3d],
    limits: wp.array[wp.float64],
    tolerance: wp.float64,
    targets: int,
    samples_per_patch: int,
    offsets: wp.array[int],
    sources: wp.array[int],
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    count: wp.array[int],
    dropped: wp.array[wp.int64],
    status: wp.array[int],
):
    face, plane = wp.tid()
    target = planes[plane]
    # Keep allowed plane patches that reach the plane's half-space, parallel across faces.
    if (
        status[0] == 0
        and _allowed(face_sources[face], target, offsets, sources)
        and _below(lower[face], upper[face], normals[plane], limits[plane], tolerance)
    ):
        _emit_candidates(face, target, targets, samples_per_patch, keys, indices, count, dropped)


@wp.func
def _store_candidates(
    face: int, target: int, targets: int, samples_per_patch: int, slot: int, keys: wp.array[wp.uint64]
):
    for sample in range(samples_per_patch):
        keys[slot + sample] = (wp.uint64(face) * wp.uint64(targets) + wp.uint64(target)) * wp.uint64(
            samples_per_patch
        ) + wp.uint64(sample)
    return slot + samples_per_patch


@wp.kernel(enable_backward=False)
def _query_faces_reserved(
    bvh: wp.uint64,
    face_sources: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    finite_targets: wp.array[int],
    planes: wp.array[int],
    normals: wp.array[wp.vec3d],
    limits: wp.array[wp.float64],
    tolerance: wp.float64,
    targets: int,
    samples_per_patch: int,
    offsets: wp.array[int],
    sources: wp.array[int],
    starts: wp.array[int],
    keys: wp.array[wp.uint64],
    prefix: wp.array[int],
    status: wp.array[int],
):
    face = wp.tid()
    if status[0] != 0:
        return
    slot = starts[face] + 0
    if bvh != wp.uint64(0):
        query = wp.bvh_query_aabb(bvh, lower[face], upper[face])
        item = int(0)
        while wp.bvh_query_next(query, item):
            target = finite_targets[item]
            if _allowed(face_sources[face], target, offsets, sources):
                slot = _store_candidates(face, target, targets, samples_per_patch, slot, keys)
    for plane in range(planes.shape[0]):
        target = planes[plane]
        if _allowed(face_sources[face], target, offsets, sources) and _below(
            lower[face], upper[face], normals[plane], limits[plane], tolerance
        ):
            slot = _store_candidates(face, target, targets, samples_per_patch, slot, keys)
    prefix[face + 1] = slot - starts[face]


@wp.kernel(enable_backward=False)
def _compact_candidates(
    starts: wp.array[int],
    staged: wp.array[wp.uint64],
    prefix: wp.array[int],
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    count: wp.array[int],
    status: wp.array[int],
):
    face = wp.tid()
    if status[0] != 0:
        return
    if face == starts.shape[0] - 1:
        count[0] = prefix[face]
    else:
        for sample in range(prefix[face + 1] - prefix[face]):
            slot = prefix[face] + sample
            keys[slot] = staged[starts[face] + sample]
            indices[slot] = slot


class _ContactQuery:
    """Query supplied patch/target envelopes without asserting their physical coverage.

    Faces are unique (source key, face) pairs in canonical order. A source key is a
    permission key only: the source shape, -1 for tet, or shape_count + shape for a
    box's same-tree face grid; bounds passed to update follow ``faces`` and ``targets``. Directed permissions
    come from the sampling owner, including particle flags and shape pair filters.
    A plane target has no box. ``plane_halfspaces`` = (unit normals n, limits), one
    per entry of ``planes`` in the given order, bounds each plane to the half-space
    {x: n.x <= limit}: a face box that reaches it is a candidate, as a finite target
    is when the boxes overlap. ``plane_tolerance`` widens every half-space by that
    fraction of the face box's coordinates (a plane frame within that relative
    distance of the unit normal's). Without half-spaces, or with a limit of +inf, a
    plane is unbounded and every allowed face is a candidate.
    Each patch retains all three P1Q3 slots. Candidate capacity drops individual
    whole identities; downstream contact resource admission is still required.

    Call check before consuming a generation outside capture, or propagate status
    in its owning device pipeline. No query is triggered by an out-of-range trial:
    a frozen list can omit contacts. This component supplies no automatic repair.
    """

    def __init__(
        self,
        faces,
        targets,
        allowed,
        *,
        planes=(),
        plane_halfspaces=None,
        plane_tolerance=0.0,
        capacity,
        device,
        initial_bounds=None,
        _samples_per_patch=3,
    ):
        def integers(values, columns):
            a = np.asarray(values)
            if a.size == 0:
                return np.empty((0, columns), dtype=np.int32) if columns > 1 else np.empty(0, dtype=np.int32)
            if a.ndim != (2 if columns > 1 else 1):
                raise ValueError("Invalid contact query metadata")
            shape = (len(a), columns) if columns > 1 else (len(a),)
            if a.shape != shape or a.dtype.kind not in "iu" or np.any(a > np.iinfo(np.int32).max) or np.any(a < -1):
                raise ValueError("Invalid contact query metadata")
            return a.astype(np.int32)

        if type(_samples_per_patch) is not int or _samples_per_patch not in (1, 3):
            raise ValueError("Contact patches require one surface sample or three P1Q3 slots")
        self.samples_per_patch = _samples_per_patch
        self.faces = integers(faces, 2)
        self.targets = np.unique(integers(targets, 1))
        self.allowed = np.unique(integers(allowed, 2), axis=0)
        given_planes = integers(planes, 1)
        self.planes = tuple(np.unique(given_planes))
        normals, limits = self._halfspaces(given_planes, plane_halfspaces)
        if isinstance(plane_tolerance, bool) or not np.isfinite(plane_tolerance) or not plane_tolerance >= 0:
            raise ValueError(f"Contact query plane tolerance must be finite and nonnegative, got {plane_tolerance!r}")
        self.plane_tolerance = wp.float64(plane_tolerance)
        if (
            np.any(self.faces[:, 1] < 0)
            or np.any(self.targets < 0)
            or len(np.unique(self.faces, axis=0)) != len(self.faces)
            or not set(self.planes).issubset(self.targets)
            or not set(self.allowed[:, 0]).issubset(self.faces[:, 0])
            or not set(self.allowed[:, 1]).issubset(self.targets)
        ):
            raise ValueError("Invalid contact query identities or permissions")
        self.faces = self.faces[np.lexsort((self.faces[:, 1], self.faces[:, 0]))]
        if (
            not isinstance(capacity, int)
            or isinstance(capacity, bool)
            or not 0 <= capacity <= np.iinfo(np.int32).max
            or len(self.faces) * len(self.targets) * self.samples_per_patch > np.iinfo(np.int64).max
        ):
            raise ValueError("Invalid contact query capacity")
        self.device = wp.get_device(device)
        self.capacity = capacity
        offsets, sources = [0], []
        for target in self.targets:
            sources.extend(self.allowed[self.allowed[:, 1] == target, 0])
            offsets.append(len(sources))
        self.face_sources = wp.array(self.faces[:, 0], dtype=int, device=self.device)
        self.offsets = wp.array(offsets, dtype=int, device=self.device)
        self.sources = wp.array(sources, dtype=int, device=self.device)
        self.plane_targets = wp.array(
            [i for i, t in enumerate(self.targets) if t in self.planes], dtype=int, device=self.device
        )
        self.finite_targets = wp.array(
            [i for i, t in enumerate(self.targets) if t not in self.planes], dtype=int, device=self.device
        )
        # One half-space per plane target, in plane_targets order (both follow the sorted plane identities).
        self.plane_normals = wp.array(normals, dtype=wp.vec3d, device=self.device)
        self.plane_limits = wp.array(limits, dtype=wp.float64, device=self.device)
        # Static permissions bound every patch's output, including planes. Only
        # complete capacity can change reservation order without changing clipping.
        source_ids, target_counts = np.unique(self.allowed[:, 0], return_counts=True)
        permissions = dict(zip(source_ids, target_counts, strict=True))
        sizes = np.asarray(
            [int(permissions.get(source, 0)) * self.samples_per_patch for source in self.faces[:, 0]], dtype=np.int64
        )
        starts = np.concatenate(([0], np.cumsum(sizes)))
        self._full_capacity = int(starts[-1]) <= capacity
        # Below the complete capacity a patch reserves with one atomic add after seeing the count below the capacity,
        # so the count can pass the capacity by one patch per concurrent thread (a face, or a face and plane) before
        # it is clamped: keep that within int32.
        headroom = self.samples_per_patch * len(self.faces) * max(1, len(self.planes))
        if not self._full_capacity and capacity + headroom > np.iinfo(np.int32).max:
            raise ValueError(
                f"Contact query capacity {capacity} leaves less than {headroom} int32 slots for concurrent "
                "reservations; use a smaller capacity or one that holds every allowed candidate"
            )
        self.face_lo = wp.zeros(len(self.faces), dtype=wp.vec3, device=self.device)
        self.face_hi = wp.zeros_like(self.face_lo)
        self.target_lo = wp.zeros(len(self.targets), dtype=wp.vec3, device=self.device)
        self.target_hi = wp.zeros_like(self.target_lo)
        self.finite_lo = wp.zeros(len(self.finite_targets), dtype=wp.vec3, device=self.device)
        self.finite_hi = wp.zeros_like(self.finite_lo)
        self._keys = wp.empty(capacity, dtype=wp.uint64, device=self.device)
        self._scratch_keys = wp.empty_like(self._keys)
        self._indices = wp.empty(capacity, dtype=int, device=self.device)
        self._scratch_indices = wp.empty_like(self._indices)
        self.count = wp.zeros(1, dtype=int, device=self.device)
        self.dropped = wp.zeros(1, dtype=wp.int64, device=self.device)
        self.status = wp.zeros(1, dtype=int, device=self.device)
        self._candidate_starts = wp.array(starts if self._full_capacity else [], dtype=int, device=self.device)
        self._candidate_keys = wp.empty(
            int(starts[-1]) if self._full_capacity else 0, dtype=wp.uint64, device=self.device
        )
        self._candidate_prefix = wp.zeros(len(starts) if self._full_capacity else 0, dtype=int, device=self.device)
        if initial_bounds is not None:
            for lo, hi, out_lo, out_hi in (
                (*initial_bounds[:2], self.face_lo, self.face_hi),
                (*initial_bounds[2:], self.target_lo, self.target_hi),
            ):
                if len(lo) != len(out_lo) or len(hi) != len(out_hi):
                    raise ValueError("Invalid initial contact query bounds")
                wp.launch(_copy_bounds, len(lo), [lo, hi, out_lo, out_hi, self.status], device=self.device)
            if self.status.numpy()[0]:
                raise ValueError("Invalid initial contact query bounds")
        # Query faces in parallel against a fixed finite-target BVH. Plane
        # patches use their separate path; original global target ordinals stay stable.
        self.bvh = None
        if len(self.faces) and len(self.finite_targets):
            self._update_finite_bounds()
            self.bvh = wp.Bvh(self.finite_lo, self.finite_hi)
        self._bvh = self.bvh
        self._owned = {name: value for name, value in vars(self).items() if isinstance(value, wp.array)}
        self._result_keys = self._scratch_keys if (max(1, capacity) - 1).bit_length() % 2 else self._keys
        for a in (self.faces, self.targets, self.allowed):
            a.setflags(write=False)

    def _halfspaces(self, given, halfspaces):
        """Unit normals and limits of the planes in sorted plane order; unbounded planes without half-spaces. An
        unbounded limit is stored as the largest finite float64, which keeps every finite face box and keeps the
        device storage finite (workload replays refuse nonfinite live-ins)."""
        count = len(self.planes)
        unbounded = np.finfo(np.float64).max
        if halfspaces is None:
            return np.zeros((count, 3)), np.full(count, unbounded)
        if not count:
            raise ValueError("Contact query plane half-spaces need plane targets")
        if len(given) != count:
            raise ValueError("Contact query plane half-spaces need distinct plane targets")
        normals, limits = (np.asarray(a, dtype=np.float64) for a in halfspaces)
        if normals.shape != (count, 3):
            raise ValueError(
                f"Contact query plane half-space normals must have shape ({count}, 3), got {normals.shape}"
            )
        if limits.shape != (count,):
            raise ValueError(f"Contact query plane half-space limits must have shape ({count},), got {limits.shape}")
        if not np.all(np.isfinite(normals)):
            raise ValueError(f"Contact query plane half-space normals must be finite, got {normals.tolist()}")
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(np.abs(lengths - 1.0) > 1e-12):
            raise ValueError(f"Contact query plane half-space normals must be unit vectors, lengths {lengths.tolist()}")
        if np.any(np.isnan(limits) | (limits == -np.inf)):
            raise ValueError(f"Contact query plane half-space limit must be a number or +inf, got {limits.tolist()}")
        order = [given.tolist().index(plane) for plane in self.planes]
        return normals[order], np.minimum(limits[order], unbounded)

    def buffers(self):
        return tuple(self._owned.values())

    @property
    def keys(self):
        return self._result_keys

    def validate_storage(self):
        """Check owner bindings even when a captured graph bypasses update."""
        if self.bvh is not self._bvh or any(getattr(self, name) is not a for name, a in self._owned.items()):
            raise ValueError("Contact query storage changed")

    def _update_finite_bounds(self):
        wp.launch(
            _finite_bounds,
            len(self.finite_targets),
            [self.finite_targets, self.target_lo, self.target_hi, self.finite_lo, self.finite_hi],
            device=self.device,
        )

    def _prepare_bounds(self, face_lo, face_hi, target_lo, target_hi):
        """Validate and round envelopes outward before either query route."""
        self.validate_storage()
        for a, size in (
            (face_lo, len(self.faces)),
            (face_hi, len(self.faces)),
            (target_lo, len(self.targets)),
            (target_hi, len(self.targets)),
        ):
            if (
                not isinstance(a, wp.array)
                or a.dtype not in (wp.vec3, wp.vec3d)
                or a.shape != (size,)
                or a.device != self.device
                or not a.is_contiguous
            ):
                raise ValueError("Invalid contact query bounds")
            if a.size and any(
                b.size and a.ptr < b.ptr + b.capacity and b.ptr < a.ptr + a.capacity for b in self.buffers()
            ):
                raise ValueError("Contact query bounds alias owned storage")
        self.count.zero_()
        self.dropped.zero_()
        self.status.zero_()
        wp.launch(
            _copy_bounds,
            len(self.faces),
            [face_lo, face_hi, self.face_lo, self.face_hi, self.status],
            device=self.device,
        )
        wp.launch(
            _copy_bounds,
            len(self.targets),
            [target_lo, target_hi, self.target_lo, self.target_hi, self.status],
            device=self.device,
        )

    def update(self, face_lo, face_hi, target_lo, target_hi, *, sort=True):
        """Refit and enumerate on device, optionally sorting the fixed result storage."""
        self._prepare_bounds(face_lo, face_hi, target_lo, target_hi)
        output_keys = self._keys if sort else self._result_keys
        if self.bvh is not None:
            self._update_finite_bounds()
            self.bvh.refit()
        if self._full_capacity:
            self._candidate_prefix.zero_()
            wp.launch(
                _query_faces_reserved,
                len(self.faces),
                [
                    wp.uint64(self.bvh.id if self.bvh is not None else 0),
                    self.face_sources,
                    self.face_lo,
                    self.face_hi,
                    self.finite_targets,
                    self.plane_targets,
                    self.plane_normals,
                    self.plane_limits,
                    self.plane_tolerance,
                    len(self.targets),
                    self.samples_per_patch,
                    self.offsets,
                    self.sources,
                    self._candidate_starts,
                    self._candidate_keys,
                    self._candidate_prefix,
                    self.status,
                ],
                device=self.device,
            )
            array_scan(self._candidate_prefix, self._candidate_prefix)
            wp.launch(
                _compact_candidates,
                self._candidate_starts.size,
                [
                    self._candidate_starts,
                    self._candidate_keys,
                    self._candidate_prefix,
                    output_keys,
                    self._indices,
                    self.count,
                    self.status,
                ],
                device=self.device,
            )
        elif self.bvh is not None:
            wp.launch(
                _query_faces,
                len(self.faces),
                [
                    self.bvh.id,
                    self.face_sources,
                    self.face_lo,
                    self.face_hi,
                    self.finite_targets,
                    len(self.targets),
                    self.samples_per_patch,
                    self.offsets,
                    self.sources,
                    output_keys,
                    self._indices,
                    self.count,
                    self.dropped,
                    self.status,
                ],
                device=self.device,
            )
        if not self._full_capacity and len(self.planes) and len(self.faces):
            wp.launch(
                _query_planes,
                (len(self.faces), len(self.planes)),
                [
                    self.face_sources,
                    self.face_lo,
                    self.face_hi,
                    self.plane_targets,
                    self.plane_normals,
                    self.plane_limits,
                    self.plane_tolerance,
                    len(self.targets),
                    self.samples_per_patch,
                    self.offsets,
                    self.sources,
                    output_keys,
                    self._indices,
                    self.count,
                    self.dropped,
                    self.status,
                ],
                device=self.device,
            )
        if not self._full_capacity:
            wp.launch(_clamp_count, 1, [self.count, self.capacity], device=self.device)
        if not sort:
            return
        keys, scratch = self._keys, self._scratch_keys
        indices, scratch_indices = self._indices, self._scratch_indices
        run = 1
        workers = min(self.capacity, _CONTACT_WORKERS)
        while run < self.capacity:
            wp.launch(
                _merge_contact_keys,
                workers,
                [keys, indices, scratch, scratch_indices, self.count, run, workers],
                device=self.device,
            )
            keys, scratch = scratch, keys
            indices, scratch_indices = scratch_indices, indices
            run *= 2

    def check(self, *, warn=True):
        """Report hard errors separately from the permitted capacity warning."""
        if self.status.numpy()[0] != 0:
            raise ValueError("Invalid contact query bounds")
        dropped = int(self.dropped.numpy()[0])
        if dropped and warn:
            warnings.warn(f"Contact query capacity dropped {dropped} candidates", RuntimeWarning, stacklevel=2)


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for vector in (wp.vec3f, wp.vec3d):
        vectors = wp.array[vector]
        wp.overload(_copy_bounds, {"lower": vectors, "upper": vectors})


_declare_overloads()
