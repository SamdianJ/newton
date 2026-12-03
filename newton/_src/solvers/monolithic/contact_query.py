# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed-capacity BVH contact candidates; geometry and law envelope construction remain separate."""

import warnings
from typing import Any

import numpy as np
import warp as wp
from warp.utils import array_scan

from .contact_pool import _CONTACT_WORKERS, _merge_contact_keys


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


@wp.func
def _flag_world(status: wp.array[int], element_world: wp.array[int], element: int):
    """Mark invalid bounds in the world of an element.

    One world keeps no table and one entry. With several worlds an element of
    no world (a target every world may meet, such as the ground) marks them all.
    """
    if element_world.shape[0] == 0:
        wp.atomic_or(status, 0, 1)
    else:
        world = element_world[element]
        if world < 0:
            for w in range(status.shape[0]):
                wp.atomic_or(status, w, 1)
        else:
            wp.atomic_or(status, world, 1)


@wp.kernel(enable_backward=False)
def _copy_bounds(
    lower: wp.array[Any],
    upper: wp.array[Any],
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
    status: wp.array[int],
    element_world: wp.array[int],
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
        _flag_world(status, element_world, i)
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
    world: int,
    share: int,
):
    # Each world reserves within its own share of the storage and counts for itself: what one world finds
    # takes no slot of another.
    slot = wp.atomic_add(count, world, 0)
    reserved = int(0)
    while slot < share:
        reserved = wp.min(samples_per_patch, share - slot)
        previous = wp.atomic_cas(count, world, slot, slot + reserved)
        if previous == slot:
            break
        slot = previous
        reserved = 0
    slot += world * share
    for sample in range(reserved):
        # Stable geometric ordinal, independent of the reservation order.
        keys[slot + sample] = (wp.uint64(face) * wp.uint64(targets) + wp.uint64(target)) * wp.uint64(
            samples_per_patch
        ) + wp.uint64(sample)
        indices[slot + sample] = slot + sample
    if reserved < samples_per_patch:
        wp.atomic_add(dropped, world, wp.int64(samples_per_patch - reserved))


@wp.func
def _face_world(face_world: wp.array[int], face: int) -> int:
    """World of a face; one world keeps no table."""
    if face_world.shape[0] == 0:
        return 0
    return face_world[face]


@wp.kernel(enable_backward=False)
def _close_world_candidates(
    counts: wp.array[int],
    dropped: wp.array[wp.int64],
    kept: wp.array[int],
    prefix: wp.array[int],
    count: wp.array[int],
    total_dropped: wp.array[wp.int64],
):
    """Place the worlds' candidates one after another; a world over its share contributes none."""
    total = int(0)
    lost = wp.int64(0)
    for world in range(counts.shape[0]):
        n = counts[world]
        if dropped[world] != wp.int64(0):
            # What the world did store is dropped with the rest.
            dropped[world] += wp.int64(n)
            n = 0
        kept[world] = n
        prefix[world] = total
        total += n
        lost += dropped[world]
    count[0] = total
    total_dropped[0] = lost


@wp.kernel(enable_backward=False)
def _compact_world_candidates(
    staged: wp.array[wp.uint64],
    kept: wp.array[int],
    prefix: wp.array[int],
    share: int,
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
):
    i = wp.tid()
    world = i / share
    local = i - world * share
    if local < kept[world]:
        slot = prefix[world] + local
        keys[slot] = staged[i]
        indices[slot] = slot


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
    face_world: wp.array[int],
    share: int,
):
    face = wp.tid()
    world = _face_world(face_world, face)
    if status[world] != 0:
        return
    query = wp.bvh_query_aabb(bvh, lower[face], upper[face])
    item = int(0)
    while wp.bvh_query_next(query, item):
        target = finite_targets[item]
        if _allowed(face_sources[face], target, offsets, sources):
            _emit_candidates(face, target, targets, samples_per_patch, keys, indices, count, dropped, world, share)


@wp.kernel(enable_backward=False)
def _query_planes(
    face_sources: wp.array[int],
    planes: wp.array[int],
    targets: int,
    samples_per_patch: int,
    offsets: wp.array[int],
    sources: wp.array[int],
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    count: wp.array[int],
    dropped: wp.array[wp.int64],
    status: wp.array[int],
    face_world: wp.array[int],
    share: int,
):
    face, plane = wp.tid()
    target = planes[plane]
    # Keep allowed plane patches, parallel across faces instead of one long loop.
    world = _face_world(face_world, face)
    if status[world] == 0 and _allowed(face_sources[face], target, offsets, sources):
        _emit_candidates(face, target, targets, samples_per_patch, keys, indices, count, dropped, world, share)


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
    targets: int,
    samples_per_patch: int,
    offsets: wp.array[int],
    sources: wp.array[int],
    starts: wp.array[int],
    keys: wp.array[wp.uint64],
    prefix: wp.array[int],
    status: wp.array[int],
    face_world: wp.array[int],
):
    face = wp.tid()
    if status[_face_world(face_world, face)] != 0:
        # The faces of a world whose bounds are invalid stage nothing: their count stays zero.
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
        if _allowed(face_sources[face], target, offsets, sources):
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
):
    face = wp.tid()
    # A world whose bounds are invalid staged nothing; the prefix holds the candidates of the others.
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
    permission key only: the source shape, -1 for tet (2 * shape_count + world for the tets of several worlds), or shape_count + shape for a
    box's same-tree face grid; bounds passed to update follow ``faces`` and ``targets``. Directed permissions
    come from the sampling owner, including particle flags and shape pair filters.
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
        capacity,
        device,
        initial_bounds=None,
        _samples_per_patch=3,
        world_count=1,
        face_world=None,
        target_world=None,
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
        self.planes = tuple(np.unique(integers(planes, 1)))
        if (
            np.any(self.faces[:, 1] < 0)
            or np.any(self.targets < 0)
            or len(np.unique(self.faces, axis=0)) != len(self.faces)
            or not set(self.planes).issubset(self.targets)
            or not set(self.allowed[:, 0]).issubset(self.faces[:, 0])
            or not set(self.allowed[:, 1]).issubset(self.targets)
        ):
            raise ValueError("Invalid contact query identities or permissions")
        order = np.lexsort((self.faces[:, 1], self.faces[:, 0]))
        self.faces = self.faces[order]
        # Several worlds: ``capacity`` holds every world's equal share, and each face belongs to a world.
        if isinstance(world_count, bool) or not isinstance(world_count, (int, np.integer)) or world_count < 1:
            raise ValueError(f"Invalid contact query world count: {world_count!r}")
        self.world_count = int(world_count)
        if self.world_count == 1:
            if face_world is not None:
                raise ValueError("A contact query of one world takes no face worlds")
            if target_world is not None:
                raise ValueError("A contact query of one world takes no target worlds")
            worlds = np.zeros(len(self.faces), dtype=np.int32)
            target_worlds = np.zeros(0, dtype=np.int32)
        else:
            worlds = np.asarray(() if face_world is None else face_world, dtype=np.int32)
            if worlds.shape != (len(self.faces),) or np.any(worlds < 0) or np.any(worlds >= self.world_count):
                raise ValueError(
                    f"A contact query of {self.world_count} worlds needs the world of each of {len(self.faces)} faces"
                )
            worlds = worlds[order]
            if isinstance(capacity, int) and not isinstance(capacity, bool) and capacity % self.world_count:
                raise ValueError(f"{self.world_count} worlds cannot share a query capacity of {capacity} equally")
            # World of every target, in the order given; -1 for a target of no world, which every world may meet.
            target_worlds = np.asarray(() if target_world is None else target_world, dtype=np.int32)
            given = np.asarray(targets).reshape(-1)
            if (
                target_worlds.shape != given.shape
                or np.any(target_worlds < -1)
                or np.any(target_worlds >= self.world_count)
            ):
                raise ValueError(
                    f"A contact query of {self.world_count} worlds needs the world of each of {given.size} targets "
                    "(-1 for a target of no world)"
                )
            # ``self.targets`` is sorted and unique; the worlds follow it.
            by_target = dict(zip(given.tolist(), target_worlds.tolist(), strict=True))
            if len(by_target) != len(self.targets):
                raise ValueError("A contact query of several worlds takes each target once")
            target_worlds = np.array([by_target[int(target)] for target in self.targets], dtype=np.int32)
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
        #: Invalid bounds, one entry per world: nonzero when a face of the world, a target of the world or
        #: a target of no world has bounds that are not finite, ordered or representable in single precision.
        self.status = wp.zeros(self.world_count, dtype=int, device=self.device)
        # Candidates found and dropped by each world while the shares limit them. One world: the totals
        # themselves. Several worlds whose every potential candidate has its reserved place: left at zero, as
        # nothing can drop there and the total is counted at once.
        self.share = capacity // self.world_count
        several = self.world_count > 1
        self.world_counts = wp.zeros(self.world_count, dtype=int, device=self.device) if several else self.count
        self.world_dropped = wp.zeros(self.world_count, dtype=wp.int64, device=self.device) if several else self.dropped
        self._face_world = wp.array(worlds if several else [], dtype=int, device=self.device)
        self._target_world = wp.array(target_worlds if several else [], dtype=int, device=self.device)
        # Static permissions bound every patch's output, including planes. Only
        # complete capacity can change reservation order without changing clipping.
        source_ids, target_counts = np.unique(self.allowed[:, 0], return_counts=True)
        permissions = dict(zip(source_ids, target_counts, strict=True))
        sizes = np.asarray(
            [int(permissions.get(source, 0)) * self.samples_per_patch for source in self.faces[:, 0]], dtype=np.int64
        )
        starts = np.concatenate(([0], np.cumsum(sizes)))
        # Every potential candidate of every world fits the world's share: positions are reserved, nothing drops.
        potential = np.bincount(worlds, weights=sizes, minlength=self.world_count) if len(sizes) else np.zeros(1)
        self._full_capacity = bool(np.all(potential <= self.share))
        limited = self._by_world = several and not self._full_capacity
        # Each world stages within its share; the worlds' candidates are then placed one after another.
        self._world_keys = wp.empty(capacity if limited else 0, dtype=wp.uint64, device=self.device)
        self._world_kept = wp.zeros(self.world_count if limited else 0, dtype=int, device=self.device)
        self._world_prefix = wp.zeros(self.world_count if limited else 0, dtype=int, device=self.device)
        self._candidate_starts = wp.array(starts if self._full_capacity else [], dtype=int, device=self.device)
        self._candidate_keys = wp.empty(
            int(starts[-1]) if self._full_capacity else 0, dtype=wp.uint64, device=self.device
        )
        self._candidate_prefix = wp.zeros(len(starts) if self._full_capacity else 0, dtype=int, device=self.device)
        if initial_bounds is not None:
            for lo, hi, out_lo, out_hi, element_world in (
                (*initial_bounds[:2], self.face_lo, self.face_hi, self._face_world),
                (*initial_bounds[2:], self.target_lo, self.target_hi, self._target_world),
            ):
                if len(lo) != len(out_lo) or len(hi) != len(out_hi):
                    raise ValueError("Invalid initial contact query bounds")
                wp.launch(
                    _copy_bounds, len(lo), [lo, hi, out_lo, out_hi, self.status, element_world], device=self.device
                )
            if self.status.numpy().any():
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
        if self.world_count > 1:
            self.world_counts.zero_()
            self.world_dropped.zero_()
        wp.launch(
            _copy_bounds,
            len(self.faces),
            [face_lo, face_hi, self.face_lo, self.face_hi, self.status, self._face_world],
            device=self.device,
        )
        wp.launch(
            _copy_bounds,
            len(self.targets),
            [target_lo, target_hi, self.target_lo, self.target_hi, self.status, self._target_world],
            device=self.device,
        )

    def update(self, face_lo, face_hi, target_lo, target_hi, *, sort=True):
        """Refit and enumerate on device, optionally sorting the fixed result storage."""
        self._prepare_bounds(face_lo, face_hi, target_lo, target_hi)
        output_keys = self._keys if sort else self._result_keys
        # Several worlds with shares that do not hold every potential candidate stage by world first.
        staged_keys = self._world_keys if self._by_world else output_keys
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
                    len(self.targets),
                    self.samples_per_patch,
                    self.offsets,
                    self.sources,
                    self._candidate_starts,
                    self._candidate_keys,
                    self._candidate_prefix,
                    self.status,
                    self._face_world,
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
                    staged_keys,
                    self._indices,
                    self.world_counts,
                    self.world_dropped,
                    self.status,
                    self._face_world,
                    self.share,
                ],
                device=self.device,
            )
        if not self._full_capacity and len(self.planes) and len(self.faces):
            wp.launch(
                _query_planes,
                (len(self.faces), len(self.planes)),
                [
                    self.face_sources,
                    self.plane_targets,
                    len(self.targets),
                    self.samples_per_patch,
                    self.offsets,
                    self.sources,
                    staged_keys,
                    self._indices,
                    self.world_counts,
                    self.world_dropped,
                    self.status,
                    self._face_world,
                    self.share,
                ],
                device=self.device,
            )
        if self._by_world:
            # Also for shares of zero: the totals are what the worlds found and dropped.
            wp.launch(
                _close_world_candidates,
                1,
                [
                    self.world_counts,
                    self.world_dropped,
                    self._world_kept,
                    self._world_prefix,
                    self.count,
                    self.dropped,
                ],
                device=self.device,
            )
            if self.capacity:
                wp.launch(
                    _compact_world_candidates,
                    self.capacity,
                    [self._world_keys, self._world_kept, self._world_prefix, self.share, output_keys, self._indices],
                    device=self.device,
                )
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
        if self.status.numpy().any():
            raise ValueError("Invalid contact query bounds")
        dropped = int(self.dropped.numpy()[0])
        if dropped and warn:
            warnings.warn(f"Contact query capacity dropped {dropped} candidates", RuntimeWarning, stacklevel=2)
