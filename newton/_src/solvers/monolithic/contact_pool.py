# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed storage and native row trees for contact contributions."""

from functools import cache
from itertools import pairwise
from typing import Any

import numpy as np
import warp as wp
from warp.utils import array_scan, radix_sort_pairs

from .segment_graph import _SegmentGraphCache

_CONTACT_WORKERS = 262144


@wp.func
def _world_of(table: wp.array[int], index: int) -> int:
    """World of a row or of an identity; one world keeps no table."""
    if table.shape[0] == 0:
        return 0
    return table[index]


@wp.func
def _flag_worlds(flags: wp.array[int], bits: int):
    """Flag every world: an error of the storage or of the keys belongs to no one world."""
    for world in range(flags.shape[0]):
        wp.atomic_or(flags, world, bits)


@wp.func
def _all_worlds_failed(flags: wp.array[int]) -> bool:
    for world in range(flags.shape[0]):
        if flags[world] == 0:
            return False
    return True


@wp.kernel
def _reset_rows(count: wp.array[int], capacity: int, flags: wp.array[int]):
    flags[wp.tid()] = wp.where(count[0] < 0 or count[0] > capacity, 1, 0)


@wp.kernel
def _contact_keys(
    rows: wp.array[int],
    identities: wp.array[wp.uint64],
    local_ids: wp.array[int],
    values: wp.array[Any],
    count: wp.array[int],
    row_count: int,
    identity_count: wp.uint64,
    local_count: int,
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    row_world: wp.array[int],
    flags: wp.array[int],
):
    i = wp.tid()
    key = wp.uint64(0) - wp.uint64(1)
    if i < count[0]:
        valid = (
            rows[i] >= 0
            and rows[i] < row_count
            and identities[i] < identity_count
            and local_ids[i] >= 0
            and local_ids[i] < local_count
        )
        if not valid:
            _flag_worlds(flags, 2)
        if not wp.isfinite(values[i]):
            # A value on a valid row fails the world of that row.
            if valid:
                wp.atomic_or(flags, _world_of(row_world, rows[i]), 4)
            else:
                _flag_worlds(flags, 4)
        if valid:
            key = (wp.uint64(rows[i]) * identity_count + identities[i]) * wp.uint64(local_count)
            key += wp.uint64(local_ids[i])
    keys[i] = key
    indices[i] = i


@wp.kernel
def _merge_contact_keys(
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    out_keys: wp.array[wp.uint64],
    out_indices: wp.array[int],
    count: wp.array[int],
    run: int,
    workers: int,
):
    i = wp.tid()
    n = count[0]
    if n < 0 or n > keys.shape[0] or i >= n:
        return
    while i < n:
        # int64 avoids 2*run overflowing at the last int32-capacity merge.
        base = int((wp.int64(i) // (wp.int64(2) * wp.int64(run))) * (wp.int64(2) * wp.int64(run)))
        middle = int(wp.min(wp.int64(base) + wp.int64(run), wp.int64(n)))
        end = int(wp.min(wp.int64(base) + wp.int64(2) * wp.int64(run), wp.int64(n)))
        left = i < middle
        lo = middle
        hi = end
        own_begin = base
        if not left:
            lo = base
            hi = middle
            own_begin = middle
        first = lo
        key = keys[i]
        while lo < hi:
            mid = lo + (hi - lo) // 2
            advance = keys[mid] < key
            if not left:
                # Keep the left run first for equal stable keys.
                advance = keys[mid] <= key
            if advance:
                lo = mid + 1
            else:
                hi = mid
        destination = base + (i - own_begin) + (lo - first)
        out_keys[destination] = key
        out_indices[destination] = indices[i]
        # Avoid wrapping after the last int32-capacity entry.
        i += wp.min(workers, n - i)


@wp.kernel
def _contact_offsets(keys: wp.array[wp.uint64], capacity: int, stride: wp.uint64, offsets: wp.array[int]):
    row = wp.tid()
    key = wp.uint64(row) * stride
    lo = int(0)
    hi = capacity
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    offsets[row] = lo


@wp.kernel
def _contact_work(
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    values: wp.array[Any],
    work: wp.array[Any],
    flags: wp.array[int],
):
    i = wp.tid()
    value = work.dtype(0)
    if keys[i] != wp.uint64(0) - wp.uint64(1):
        value = values[indices[i]]
        if i > 0:
            if keys[i] == keys[i - 1]:
                # A duplicated local contribution has no valid stable order.
                _flag_worlds(flags, 8)
    work[i] = value


@wp.kernel
def _contact_tree(
    keys: wp.array[wp.uint64],
    stride: wp.uint64,
    offsets: wp.array[int],
    work: wp.array[Any],
    distance: int,
    row_world: wp.array[int],
    flags: wp.array[int],
):
    i = wp.tid()
    if keys[i] != wp.uint64(0) - wp.uint64(1):
        row = int(keys[i] // stride)
        relative = i - offsets[row]
        if relative % distance == 0 and (relative // distance) % 2 == 0:
            # The right operand is never written at the same tree level.
            if distance < offsets[row + 1] - offsets[row]:
                right = work.dtype(0)
                if distance < offsets[row + 1] - i:
                    right = work[i + distance]
                value = work[i] + right
                work[i] = value
                if not wp.isfinite(value):
                    wp.atomic_or(flags, _world_of(row_world, row), 4)


@wp.kernel
def _contact_result(offsets: wp.array[int], work: wp.array[Any], result: wp.array[Any]):
    row = wp.tid()
    value = result.dtype(0)
    if offsets[row] < offsets[row + 1]:
        value = work[offsets[row]]
    result[row] = value


@wp.kernel
def _clear_failed_rows(offsets: wp.array[int], result: wp.array[Any], row_world: wp.array[int], flags: wp.array[int]):
    row = wp.tid()
    # A failed world publishes zero rows. The offsets are zeroed only when no world is left to use them.
    if _all_worlds_failed(flags):
        offsets[row] = 0
    if row < result.shape[0]:
        if flags[_world_of(row_world, row)] != 0:
            result[row] = result.dtype(0)


class _ContactRows:
    """Own bounded contact-only rows; leave contact admission and physics to the caller.

    Identities are checked Model ordinals, never allocation slots. Packing reserves
    UINT64_MAX for inactive entries. A local id distinguishes repeated row entries
    from the same contact; exact duplicate keys are hard errors. Flags are device
    data: 1=count, 2=key, 4=nonfinite input/sum, 8=duplicate key. Inputs must be
    contiguous and disjoint from owned scratch. Errors publish zero
    rows and offsets, without disguising invalid data as a capacity overflow.

    With ``row_world`` (the world of every row) there is one flag word per
    world. A nonfinite value or sum on a row fails the world of that row and
    zeroes that world's rows only; count, key and duplicate errors fail every
    world. A row's sum is taken over its own entries alone, so the other
    worlds' rows are what they are without the failed one.
    """

    BLOCK_SIZE = 256

    def __init__(
        self,
        row_count,
        capacity,
        identity_count,
        local_count,
        dtype,
        device,
        *,
        use_cuda_graph=False,
        row_world=None,
        world_count=1,
    ):
        for name, value, minimum, upper in (
            ("row_count", row_count, 0, 2**31 - 2),
            ("capacity", capacity, 0, 2**30 - 1),
            ("identity_count", identity_count, 1, 2**64 - 1),
            ("local_count", local_count, 1, 2**31 - 1),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or not minimum <= value <= upper
            ):
                raise ValueError(f"Invalid contact row {name}")
        stride = int(identity_count) * int(local_count)
        if stride > 2**64 - 1 or int(row_count) * stride > 2**64 - 1:
            raise ValueError("Contact row key exceeds uint64 sentinel capacity")
        if dtype not in (wp.float32, wp.float64):
            raise ValueError("Contact rows require native scalar precision")
        native_bytes = 4 if dtype == wp.float32 else 8
        byte_count = int(capacity) * (24 + native_bytes) + (int(row_count) + 1) * 4 + int(row_count) * native_bytes + 4
        if byte_count > 2**63 - 1:
            raise ValueError("Contact row byte capacity exceeds int64")
        self.world_count, row_world = _row_worlds(row_world, world_count, row_count)
        self.row_count = int(row_count)
        self.capacity = int(capacity)
        self.identity_count = int(identity_count)
        self.local_count = int(local_count)
        self.stride = wp.uint64(stride)
        self.dtype = dtype
        self.device = wp.get_device(device)
        self.row_world = _world_table(row_world, self.device)
        # Warp radix sort uses the second half as explicit key/value scratch.
        self.keys = wp.empty(2 * capacity, dtype=wp.uint64, device=self.device)
        self.indices = wp.empty(2 * capacity, dtype=int, device=self.device)
        self.work = wp.empty(capacity, dtype=dtype, device=self.device)
        self.offsets = wp.empty(row_count + 1, dtype=int, device=self.device)
        self.result = wp.empty(row_count, dtype=dtype, device=self.device)
        self.flags = wp.empty(self.world_count, dtype=int, device=self.device)
        self.graphs = _SegmentGraphCache(self.device, enabled=use_cuda_graph and self.device.is_cuda)

    def buffers(self):
        return (
            self.keys,
            self.indices,
            self.work,
            self.offsets,
            self.result,
            self.flags,
        )

    @property
    def storage_bytes(self):
        """Report current arrays, excluding inputs and graph-retained previous bindings."""
        return sum(a.capacity for a in self.buffers())

    def _validate_inputs(self, rows, identities, local_ids, values, count):
        self._validate_storage()
        for array, dtype, size in (
            (rows, wp.int32, self.capacity),
            (identities, wp.uint64, self.capacity),
            (local_ids, wp.int32, self.capacity),
            (values, self.dtype, self.capacity),
            (count, wp.int32, 1),
        ):
            if array.shape != (size,) or array.dtype != dtype or array.device != self.device or not array.is_contiguous:
                raise ValueError("Invalid contact row input storage")
            if array.size:
                end = array.ptr + size * wp.types.type_size_in_bytes(dtype)
                for owned in self.buffers():
                    if owned.size and array.ptr < owned.ptr + owned.capacity and owned.ptr < end:
                        raise ValueError("Contact row inputs alias owned scratch")

    def reduce(self, rows, identities, local_ids, values, count):
        self._validate_inputs(rows, identities, local_ids, values, count)
        inputs = (rows, identities, local_ids, values, count)
        self.graphs.run(
            "contact_rows",
            (
                self.row_count,
                self.capacity,
                self.identity_count,
                self.local_count,
                self.dtype,
                self.BLOCK_SIZE,
                self.world_count,
            ),
            (*inputs, *self.buffers()),
            lambda: self._reduce(*inputs),
        )

    def _validate_storage(self):
        types = (wp.uint64, wp.int32, self.dtype, wp.int32, self.dtype, wp.int32)
        sizes = (
            2 * self.capacity,
            2 * self.capacity,
            self.capacity,
            self.row_count + 1,
            self.row_count,
            self.world_count,
        )
        for array, dtype, size in zip(self.buffers(), types, sizes, strict=True):
            if array.shape != (size,) or array.dtype != dtype or array.device != self.device or not array.is_contiguous:
                raise ValueError("Invalid contact row scratch storage")

    def _reduce(self, rows, identities, local_ids, values, count, span=None):
        span = self.capacity if span is None else span
        wp.launch(_reset_rows, self.world_count, [count, min(self.capacity, span), self.flags], device=self.device)
        keys, indices = self.keys, self.indices
        if span:
            wp.launch(
                _contact_keys,
                span,
                [
                    rows,
                    identities,
                    local_ids,
                    values,
                    count,
                    self.row_count,
                    wp.uint64(self.identity_count),
                    self.local_count,
                    keys,
                    indices,
                    self.row_world,
                    self.flags,
                ],
                device=self.device,
            )
            # Inactive entries sort last within the chosen work span.
            end_bit = max(1, (self.row_count * self.identity_count * self.local_count).bit_length())
            radix_sort_pairs(keys, indices, span, end_bit=end_bit)
        wp.launch(_contact_offsets, self.row_count + 1, [keys, span, self.stride, self.offsets], device=self.device)
        self._reduce_values(values, span, self.result)
        return keys, indices

    def _reduce_values(self, values, span, result):
        """Reuse an already validated ordering for another contribution on the same rows."""
        keys, indices = self.keys, self.indices
        if span:
            wp.launch(_contact_work, span, [keys, indices, values, self.work, self.flags], device=self.device)
            # First reduce fixed 256-entry blocks relative to each row start,
            # then combine their roots using the same specified binary tree.
            distance = 1
            while distance < min(span, self.BLOCK_SIZE):
                wp.launch(
                    _contact_tree,
                    span,
                    [keys, self.stride, self.offsets, self.work, distance, self.row_world, self.flags],
                    device=self.device,
                )
                distance *= 2
            while distance < span:
                wp.launch(
                    _contact_tree,
                    span,
                    [keys, self.stride, self.offsets, self.work, distance, self.row_world, self.flags],
                    device=self.device,
                )
                distance *= 2
        if self.row_count:
            wp.launch(_contact_result, self.row_count, [self.offsets, self.work, result], device=self.device)
        wp.launch(
            _clear_failed_rows,
            self.row_count + 1,
            [self.offsets, result, self.row_world, self.flags],
            device=self.device,
        )


def _row_worlds(row_world, world_count, row_count, name="row_world", what="rows"):
    """Check the world of every row and return the world count with the table, ``None`` for one world.

    ``name`` and ``what`` say which table and which elements a message is about.
    Nothing is allocated here: callers check every resource first.
    """
    if isinstance(world_count, (bool, np.bool_)) or not isinstance(world_count, (int, np.integer)) or world_count < 1:
        raise ValueError(f"Invalid contact world count: {world_count!r}")
    if row_world is None:
        if world_count != 1:
            raise ValueError(f"Contact {what} of {world_count} worlds need the world of every one ({name})")
        return 1, None
    worlds = np.asarray(row_world, dtype=np.int32)
    if worlds.shape != (row_count,) or np.any(worlds < 0) or np.any(worlds >= world_count):
        raise ValueError(f"{name} must name a world in 0..{world_count - 1} for each of {row_count} {what}")
    return int(world_count), worlds


def _world_table(worlds, device):
    """Device table of ``_row_worlds``; empty for one world, whose rows need no lookup."""
    if worlds is None:
        return wp.empty(0, dtype=int, device=device)
    return wp.array(worlds, dtype=int, device=device)


@cache
def _pool_types(dtype):
    @wp.struct
    class Candidates:
        count: wp.array[int]
        overflow: wp.array[int]
        identities: wp.array[wp.uint64]
        support_counts: wp.array[int]
        columns: wp.array2d[int]
        residual: wp.array2d[dtype]
        magnitude: wp.array2d[dtype]
        weights: wp.array2d[dtype]
        factors: wp.array3d[dtype]
        energy: wp.array2d[dtype]
        energy_magnitude: wp.array2d[dtype]
        rounding: wp.array[dtype]
        force_counts: wp.array[int]
        force_rows: wp.array2d[int]
        forces: wp.array2d[dtype]
        pairs: wp.array3d[dtype]

    @wp.struct
    class Records:
        flags: wp.array[int]
        count: wp.array[int]
        used: wp.array[int]
        requested: wp.array[int]
        dropped: wp.array[int]
        accepted: wp.array[int]
        identities: wp.array[wp.uint64]
        source_slots: wp.array[int]
        support_count: wp.array[int]
        support_offsets: wp.array[int]
        r_rows: wp.array[int]
        r_ids: wp.array[wp.uint64]
        r_local: wp.array[int]
        r_values: wp.array[dtype]
        a_values: wp.array[dtype]
        energy_count: wp.array[int]
        e_rows: wp.array[int]
        e_ids: wp.array[wp.uint64]
        e_local: wp.array[int]
        e_values: wp.array[dtype]
        force_count: wp.array[int]
        f_rows: wp.array[int]
        f_ids: wp.array[wp.uint64]
        f_local: wp.array[int]
        f_values: wp.array[dtype]
        factor_count: wp.array[int]
        factor_offsets: wp.array[int]
        factor_columns: wp.array[int]
        factor_local: wp.array[int]
        factor_values: wp.array[dtype]
        factor_weights: wp.array[dtype]
        factor_kind: wp.array[int]
        factor_contact: wp.array[int]
        rounding: wp.array[dtype]
        triplet_count: wp.array[int]
        triplet_offsets: wp.array[int]
        triplet_rows: wp.array[int]
        triplet_columns: wp.array[int]
        triplet_values: wp.array[dtype]
        pairs: wp.array3d[dtype]
        admitted: wp.array[int]
        voided: wp.array[int]
        identity_world: wp.array[int]
        row_world: wp.array[int]
        force_row_world: wp.array[int]

    return Candidates, Records


@wp.func
def _candidate_world(candidates: Any, records: Any, i: int) -> int:
    """World of candidate ``i``, from its identity; an identity outside the table is flagged by the ledger."""
    table = records.identity_world
    if table.shape[0] == 0:
        return 0
    identity = candidates.identities[i]
    if identity >= wp.uint64(table.shape[0]):
        return 0
    return table[int(identity)]


@wp.kernel
def _pack_status(candidates: Any, records: Any, status: wp.array[int]):
    # Candidate overflow, dropped contacts and record flags of each world, read back once per evaluation.
    world = wp.tid()
    status[3 * world] = candidates.overflow[0]
    status[3 * world + 1] = records.dropped[world]
    status[3 * world + 2] = records.flags[world]


@wp.kernel
def _begin_pool(candidates: Any, records: Any, identity_flags: wp.array[int]):
    world = wp.tid()
    records.flags[world] = identity_flags[0]
    if candidates.overflow[0] < 0 or candidates.overflow[0] > 2147483647 - wp.max(candidates.count[0], 0):
        wp.atomic_or(records.flags, world, 1)


@wp.kernel
def _validate_contacts(candidates: Any, records: Any, row_count: int, force_row_count: int, active: wp.array[int]):
    i = wp.tid()
    active[i] = 0
    if i >= candidates.count[0]:
        return
    world = _candidate_world(candidates, records, i)
    k, f = candidates.support_counts[i], candidates.force_counts[i]
    if k < 0 or k > candidates.columns.shape[1] or f < 0 or f > candidates.force_rows.shape[1]:
        wp.atomic_or(records.flags, world, 2)
        return
    nonzero = False
    for j in range(2):
        energy_value = candidates.energy[i, j] + candidates.energy.dtype(0)
        if not wp.isfinite(energy_value):
            wp.atomic_or(records.flags, world, 4)
        magnitude = candidates.energy_magnitude[i, j]
        if not wp.isfinite(magnitude) or magnitude < type(magnitude)(0):
            wp.atomic_or(records.flags, world, 4)
        nonzero = nonzero or energy_value != type(energy_value)(0) or magnitude > type(magnitude)(0)
        for axis in range(6):
            force = candidates.pairs[i, j, axis]
            if not wp.isfinite(force):
                wp.atomic_or(records.flags, world, 4)
            nonzero = nonzero or force != type(force)(0)
    for j in range(k):
        residual_row = candidates.columns[i, j] + 0
        residual_value = candidates.residual[i, j] + candidates.residual.dtype(0)
        if residual_row < 0 or residual_row >= row_count:
            wp.atomic_or(records.flags, world, 2)
        elif _world_of(records.row_world, residual_row) != world:
            # A contact reaches the rows of its own world only.
            _flag_worlds(records.flags, 2)
        if not wp.isfinite(residual_value):
            wp.atomic_or(records.flags, world, 4)
        magnitude = candidates.magnitude[i, j]
        if not wp.isfinite(magnitude) or magnitude < type(magnitude)(0):
            wp.atomic_or(records.flags, world, 4)
        nonzero = nonzero or residual_value != type(residual_value)(0) or magnitude > type(magnitude)(0)
    zero = candidates.weights.dtype(0)
    for component in range(3):
        weight = candidates.weights[i, component]
        # Only the normal curvature is a square; a curved target makes the
        # tangential weights signed.
        if not wp.isfinite(weight) or (component == 0 and weight < zero):
            wp.atomic_or(records.flags, world, 4)
        maximum = candidates.weights.dtype(0)
        for j in range(k):
            factor_value = candidates.factors[i, component, j] + zero
            if not wp.isfinite(factor_value):
                wp.atomic_or(records.flags, world, 4)
            maximum = wp.max(maximum, wp.abs(factor_value))
        # Monotonic absolute products bound every (weight*gi)*gj without
        # quadratic validation. Keep the original left-associated arithmetic.
        bound = (weight * maximum) * maximum
        if not wp.isfinite(bound):
            wp.atomic_or(records.flags, world, 4)
        nonzero = nonzero or (weight != zero and maximum != zero)
    for j in range(f):
        force_row = candidates.force_rows[i, j] + 0
        force_value = candidates.forces[i, j] + candidates.forces.dtype(0)
        if force_row < 0 or force_row >= force_row_count:
            wp.atomic_or(records.flags, world, 2)
        elif _world_of(records.force_row_world, force_row) != world:
            _flag_worlds(records.flags, 2)
        if not wp.isfinite(force_value):
            wp.atomic_or(records.flags, world, 4)
        nonzero = nonzero or force_value != type(force_value)(0)
    if nonzero:
        active[i] = 1


@wp.kernel
def _request_contacts(candidates: Any, records: Any, indices: wp.array[int], active: wp.array[int]):
    """Add the units u = max(1, k) of every live contact to the request of its world."""
    index = wp.tid()
    if index >= candidates.count[0]:
        return
    i = indices[index]
    world = _candidate_world(candidates, records, i)
    if records.flags[world] != 0 or active[i] == 0:
        return
    wp.atomic_add(records.requested, world, wp.max(1, candidates.support_counts[i]))


@wp.kernel
def _reserve_contacts(
    candidates: Any,
    records: Any,
    indices: wp.array[int],
    active: wp.array[int],
    capacity: int,
    selected: wp.array[int],
    demands: wp.array[wp.vec4i],
):
    index = wp.tid()
    selected[index] = 0
    demands[index] = wp.vec4i(0)
    if index >= candidates.count[0]:
        return
    i = indices[index]
    world = _candidate_world(candidates, records, i)
    if records.flags[world] != 0 or active[i] == 0:
        return
    if records.requested[world] > capacity:
        # The world is over its share: no resource counter or partial row is published for this contact.
        wp.atomic_add(records.dropped, world, 1)
        return
    selected[index] = 1
    wp.atomic_add(records.admitted, world, 1)
    k = candidates.support_counts[i]
    components = int(0)
    for axis in range(3):
        if candidates.weights[i, axis] != candidates.weights.dtype(0):
            components += 1
    # Keep zero products within weighted factors, omitting zero-weight factors.
    demands[index] = wp.vec4i(1, k, components * k * k, candidates.force_counts[i])


@wp.kernel
def _scan_seed(demands: wp.array[wp.vec4i], prefix: wp.array[wp.vec4i], records: Any, append: bool):
    i = wp.tid()
    value = wp.vec4i(0)
    # Inclusive scan of [base, demands...] yields offsets and a final total.
    if i == 0:
        if append:
            value = wp.vec4i(
                records.count[0], records.support_count[0], records.triplet_count[0], records.force_count[0]
            )
    else:
        value = demands[i - 1]
    prefix[i] = value


@wp.kernel
def _scan_counts(prefix: wp.array[wp.vec4i], records: Any):
    total = prefix[prefix.shape[0] - 1]
    records.count[0] = total[0]
    records.support_count[0] = total[1]
    records.triplet_count[0] = total[2]
    records.force_count[0] = total[3]
    records.energy_count[0] = 4 * total[0]
    records.factor_count[0] = 3 * total[0]
    records.support_offsets[total[0]] = total[1]
    records.triplet_offsets[total[0]] = total[2]
    records.factor_offsets[3 * total[0]] = 3 * total[1]


@wp.kernel
def _write_contacts(
    candidates: Any, records: Any, indices: wp.array[int], selected: wp.array[int], prefix: wp.array[wp.vec4i]
):
    index = wp.tid()
    if selected[index] == 0:
        return
    i = indices[index]
    offset = prefix[index]
    contact, r_begin, f_begin = offset[0], offset[1], offset[3]
    identity = candidates.identities[i]
    k = candidates.support_counts[i]
    world = _candidate_world(candidates, records, i)
    records.identities[contact] = identity
    records.source_slots[contact] = i
    records.support_offsets[contact] = r_begin
    records.triplet_offsets[contact] = offset[2]
    # The coordinate size whose rounding moves the gap by the rounding of its
    # local point: that length over the largest gap derivative of a support.
    largest = candidates.rounding.dtype(0)
    for j in range(k):
        largest = wp.max(largest, wp.abs(candidates.factors[i, 0, j]))
    records.rounding[contact] = candidates.rounding.dtype(0)
    if largest > candidates.rounding.dtype(0):
        records.rounding[contact] = candidates.rounding[i] / largest
    for component in range(3):
        factor = 3 * contact + component
        begin = 3 * r_begin + component * k
        records.factor_offsets[factor] = begin
        records.factor_weights[factor] = candidates.weights[i, component]
        records.factor_kind[factor] = wp.where(component == 0, 1, 2)
        records.factor_contact[factor] = contact
        for j in range(k):
            records.factor_columns[begin + j] = candidates.columns[i, j]
            records.factor_local[begin + j] = j
            records.factor_values[begin + j] = candidates.factors[i, component, j]
    for j in range(k):
        slot = r_begin + j
        records.r_rows[slot] = candidates.columns[i, j]
        records.r_ids[slot] = identity
        records.r_local[slot] = j
        records.r_values[slot] = candidates.residual[i, j]
        records.a_values[slot] = wp.max(wp.abs(candidates.residual[i, j]), candidates.magnitude[i, j])
    for j in range(4):
        slot = 4 * contact + j
        if j < 2:
            records.e_values[slot] = candidates.energy[i, j]
        else:
            records.e_values[slot] = wp.max(wp.abs(candidates.energy[i, j % 2]), candidates.energy_magnitude[i, j % 2])
        # Two energy rows of every world, then two absolute rows of every world.
        records.e_rows[slot] = 2 * world + j
        if j >= 2:
            records.e_rows[slot] = 2 * records.flags.shape[0] + 2 * world + j - 2
        records.e_ids[slot] = identity
        records.e_local[slot] = 0
    for j in range(candidates.force_counts[i]):
        slot = f_begin + j
        records.f_rows[slot] = candidates.force_rows[i, j]
        records.f_ids[slot] = identity
        records.f_local[slot] = j
        records.f_values[slot] = candidates.forces[i, j]
    for end in range(2):
        for axis in range(6):
            records.pairs[contact, end, axis] = candidates.pairs[i, end, axis]


@wp.kernel
def _write_contact_triplets(records: Any, workers: int):
    i = wp.tid()
    while i < records.triplet_count[0]:
        lo = int(0)
        hi = records.count[0]
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if records.triplet_offsets[mid + 1] <= i:
                lo = mid + 1
            else:
                hi = mid
        k = records.support_offsets[lo + 1] - records.support_offsets[lo]
        local = i - records.triplet_offsets[lo]
        remaining = local // (k * k)
        component = int(0)
        for axis in range(3):
            if records.factor_weights[3 * lo + axis] != records.factor_weights.dtype(0):
                if remaining == 0:
                    component = axis
                remaining -= 1
        begin = records.factor_offsets[3 * lo + component]
        row = begin + (local % (k * k)) // k
        column = begin + local % k
        records.triplet_rows[i] = records.factor_columns[row]
        records.triplet_columns[i] = records.factor_columns[column]
        records.triplet_values[i] = (
            records.factor_weights[3 * lo + component] * records.factor_values[row]
        ) * records.factor_values[column]
        if workers >= records.triplet_count[0] - i:
            break
        i += workers


@wp.kernel
def _pool_row_flags(records: Any, energy: wp.array[int], residual: wp.array[int], force: wp.array[int], capacity: int):
    """Conclude each world: its flags, its counters, and whether what it holds is void.

    The conclusion does not depend on how the world's contacts were split
    into batches, which follows the other worlds' candidates:

    1. A world with an invalid contact or sample is flagged. It reports no
       request, use, drop or admission, as when the invalid contact comes
       before all others.
    2. Otherwise a world that asked for more than its share is over it, not
       flagged. Whatever earlier batches admitted is dropped with the rest,
       and row sums over that part are not its failure: it holds nothing and
       has dropped every live contact, as when staged in one batch.
    3. Otherwise every live contact was admitted, and a row sum that is not
       finite flags the world.
    """
    world = wp.tid()
    if records.voided[world] != 0:
        # Concluded already: a captured graph executes the end of an evaluation more than once, and the
        # flags a row sum set must not be taken for an invalid contact the second time.
        return
    if records.flags[world] != 0:
        records.voided[world] = 1
        records.requested[world] = 0
        records.dropped[world] = 0
        records.admitted[world] = 0
    elif records.requested[world] > capacity:
        records.voided[world] = 1
        records.dropped[world] += records.admitted[world]
        records.admitted[world] = 0
    else:
        records.flags[world] = energy[world] | residual[world] | force[world]
        if records.flags[world] != 0:
            records.voided[world] = 1
            records.admitted[world] = 0
        else:
            records.used[world] = records.requested[world]


@wp.kernel
def _clear_void_triplets(records: Any, workers: int):
    # A void world contributes no tangent: its entries stay in place with value zero.
    i = wp.tid()
    while i < records.triplet_count[0]:
        if records.voided[_world_of(records.row_world, records.triplet_rows[i])] != 0:
            records.triplet_values[i] = records.triplet_values.dtype(0)
        if workers >= records.triplet_count[0] - i:
            break
        i += workers


@wp.kernel
def _publish_contacts(candidates: Any, records: Any, indices: wp.array[int], selected: wp.array[int]):
    i = wp.tid()
    if selected[i] != 0:
        if records.voided[_candidate_world(candidates, records, indices[i])] == 0:
            records.accepted[indices[i]] = 1


@wp.kernel
def _clear_failed_pool(values: wp.array[Any], flags: wp.array[int], workers: int):
    # The records are dense over the worlds: they are cleared when every world is void (failed, or over its
    # share). A void world among others has its rows and tangent values zeroed and its contacts unpublished.
    if _all_worlds_failed(flags):
        i = wp.tid()
        while i < values.shape[0]:
            values[i] = values.dtype(0)
            if workers >= values.shape[0] - i:
                break
            i += workers


@wp.kernel
def _clear_failed_world_rows(result: wp.array[Any], row_world: wp.array[int], flags: wp.array[int]):
    # Rows of a void world: failed in a contact or a reduction, or over its share.
    row = wp.tid()
    if flags[_world_of(row_world, row)] != 0:
        result[row] = result.dtype(0)


@wp.kernel
def _begin_contact_batch(candidates: Any, records: Any, count: wp.array[int], base: wp.array[int], capacity: int):
    n = candidates.count[0]
    base[0] = -1
    if n < 0 or n > candidates.identities.shape[0] or count[0] > capacity - n:
        _flag_worlds(records.flags, 1)
    elif candidates.overflow[0] < 0 or candidates.overflow[0] > 2147483647 - n:
        _flag_worlds(records.flags, 1)
    else:
        base[0] = count[0]
        count[0] += n


@wp.kernel
def _contact_batch_identities(
    candidates: Any,
    records: Any,
    identities: wp.array[wp.uint64],
    base: wp.array[int],
    identity_count: wp.uint64,
    indices: wp.array[int],
):
    i = wp.tid()
    indices[i] = i
    if base[0] >= 0 and i < candidates.count[0]:
        identity = candidates.identities[i]
        identities[base[0] + i] = identity
        if identity >= identity_count:
            _flag_worlds(records.flags, 2)


@wp.kernel
def _contact_batch_sources(records: Any, selected: wp.array[int], prefix: wp.array[wp.vec4i], base: wp.array[int]):
    i = wp.tid()
    if selected[i] != 0:
        records.source_slots[prefix[i][0]] = base[0] + i


@wp.kernel
def _contact_stream_flags(records: Any, flags: wp.array[int]):
    world = wp.tid()
    records.flags[world] = records.flags[world] | flags[0]


@wp.kernel
def _publish_contact_stream(records: Any):
    i = wp.tid()
    if i < records.count[0]:
        world = int(0)
        if records.identity_world.shape[0] != 0:
            world = records.identity_world[int(records.identities[i])]
        if records.voided[world] == 0:
            records.accepted[records.source_slots[i]] = 1


@wp.kernel
def _clear_published_contacts(records: Any, workers: int):
    i = wp.tid()
    while i < records.count[0]:
        records.accepted[records.source_slots[i]] = 0
        i += workers


@wp.kernel
def _contact_finish_counts(records: Any, count: wp.array[int], packet: wp.array[int]):
    packet[0] = count[0]
    packet[1] = records.energy_count[0]
    packet[2] = records.support_count[0]
    packet[3] = records.force_count[0]
    packet[4] = records.count[0]
    packet[5] = records.triplet_count[0]


class _ContactPool:
    """Stage and commit complete local contact records within one bounded budget.

    All live inputs are validated before reservation, even at zero capacity.
    Admission reserves u=max(1,k); a fixed integer scan derives addresses.
    A world's contacts are admitted while its summed request fits its share, by integer sums and without
    per-contact compare-and-swap, so admission does not depend on thread order. Publish accepted only after every local E/r/B/force
    write and native row reduction. No physical state/history is changed here.
    Staging overflow is supplied by the producer separately from written count.
    With batch_capacity set, reuse only batch x support candidate storage and
    call begin/append/finish. Batches share one budget and concatenate exclusive
    scans. The O(M) identity ledger checks even dropped/inert inputs at finish;
    row keys use identities, never these storage slots. Outputs are unpublished
    until all batches finish. Determinism is required only without overflow.
    Three FP32 factors and all their COO records retain the existing arithmetic;
    fixed BSR topology/duplicate reduction remain with linear assembly.
    ``force_terms`` is the width of each contact's particle/body force rows.

    Several worlds (``world_count`` with ``row_world``, ``force_row_world`` and
    ``identity_world``): ``capacity`` and the factor and triplet limits are the
    share of one world, and ``candidate_capacity`` holds every world's equal
    share. A world's contacts are admitted when all of them fit its share; a
    world that asks for more admits nothing from then on, and at the end of
    the evaluation drops what earlier batches admitted for it as well: it
    holds nothing, as it does alone. Flags, requests, use, drops and the four
    energy rows are kept per world. A world that failed or went over its share
    is void: its rows and tangent values are zero and none of its contacts is
    published; the others are as they are without it. The dense records keep
    the entries of a void world, with ``accepted`` zero for its contacts.
    """

    FORCE_TERMS = 15  # Default width: three tet vertices plus one body; joint force comes from r.

    def __init__(
        self,
        row_count,
        force_row_count,
        candidate_capacity,
        capacity,
        max_support,
        identity_count,
        dtype,
        device,
        *,
        contact_factor_capacity=None,
        contact_triplet_capacity=None,
        use_cuda_graph=False,
        batch_capacity=None,
        force_terms=FORCE_TERMS,
        world_count=1,
        row_world=None,
        force_row_world=None,
        identity_world=None,
    ):
        for name, value, minimum, maximum in (
            ("row_count", row_count, 0, 2**31 - 2),
            ("force_row_count", force_row_count, 0, 2**31 - 2),
            ("candidate_capacity", candidate_capacity, 0, 2**30 - 1),
            ("capacity", capacity, 0, 2**31 - 1),
            ("max_support", max_support, 1, 2**31 - 1),
            ("identity_count", identity_count, 1, 2**64 - 1),
            ("force_terms", force_terms, 1, 2**31 - 1),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or not minimum <= value <= maximum
            ):
                raise ValueError(f"Invalid contact pool {name}")
        if dtype not in (wp.float32, wp.float64):
            raise ValueError("Contact pool requires native scalar precision")
        m, c, k = int(candidate_capacity), int(capacity), int(max_support)
        worlds, row_world = _row_worlds(row_world, world_count, row_count)
        _, force_row_world = _row_worlds(force_row_world, world_count, force_row_count, "force_row_world", "force rows")
        if worlds > 1 and identity_count >= 2**31:
            raise ValueError("Contact identities of several worlds exceed int32")
        if worlds > 1 and m == 0 and identity_world is not None and len(identity_world) == 0:
            # No contact sample at all: the one identity kept for the keys belongs to no contact.
            identity_world = np.zeros(int(identity_count), dtype=np.int32)
        _, identity_world = _row_worlds(
            identity_world, world_count, int(identity_count), "identity_world", "identities"
        )
        if m % worlds:
            raise ValueError(f"{worlds} worlds cannot share {m} contact candidates equally")
        # Candidates of one world; the budgets below are one world's share.
        mw = m // worlds
        b = m if batch_capacity is None else batch_capacity
        if (
            isinstance(b, (bool, np.bool_))
            or not isinstance(b, (int, np.integer))
            or not (0 if m == 0 else 1) <= b <= m
        ):
            raise ValueError("Invalid contact batch capacity")
        b = int(b)
        if m * k >= 2**31:
            raise ValueError("Contact requested budget exceeds int32")
        requested_capacity = c
        for name, limit in (("factor", contact_factor_capacity), ("triplet", contact_triplet_capacity)):
            if limit is None:
                continue
            if (
                isinstance(limit, (bool, np.bool_))
                or not isinstance(limit, (int, np.integer))
                or not 0 <= limit < 2**31
            ):
                raise ValueError(f"Invalid contact {name} capacity")
            if name == "factor" and 3 * min(mw, c) > limit:
                c = min(c, int(limit) // 3)
            if name == "triplet" and 3 * k * min(mw * k, c) > limit:
                c = min(c, int(limit) // (3 * k))
        n, r, f = worlds * min(mw, c), worlds * min(mw * k, c), int(force_terms)
        t = 3 * k * r
        p = b + 1  # Include the existing base and the final total.
        if 3 * k * k >= 2**31:
            raise ValueError("Contact triplet demand exceeds int32")
        for rows, local in ((1, 1), (4 * worlds, 1), (row_count, k), (force_row_count, f)):
            stride = int(identity_count) * local
            if stride > 2**64 - 1 or int(rows) * stride > 2**64 - 1:
                raise ValueError("Contact pool key exceeds uint64 sentinel capacity")
        candidate_spec = {
            "count": ((1,), wp.int32),
            "overflow": ((1,), wp.int32),
            "identities": ((b,), wp.uint64),
            "support_counts": ((b,), wp.int32),
            "columns": ((b, k), wp.int32),
            "residual": ((b, k), dtype),
            "magnitude": ((b, k), dtype),
            "weights": ((b, 3), dtype),
            "factors": ((b, 3, k), dtype),
            "energy": ((b, 2), dtype),
            "energy_magnitude": ((b, 2), dtype),
            "rounding": ((b,), dtype),
            "force_counts": ((b,), wp.int32),
            "force_rows": ((b, f), wp.int32),
            "forces": ((b, f), dtype),
            "pairs": ((b, 2, 6), dtype),
        }
        record_spec = dict.fromkeys(
            (
                "flags",
                "count",
                "used",
                "requested",
                "dropped",
                "support_count",
                "energy_count",
                "force_count",
                "factor_count",
                "triplet_count",
            ),
            ((1,), wp.int32),
        )
        # One per world; the counts of the dense records stay totals.
        for name in ("flags", "used", "requested", "dropped"):
            record_spec[name] = ((worlds,), wp.int32)
        record_spec.update(
            {
                "accepted": ((m,), wp.int32),
                "identities": ((n,), wp.uint64),
                "source_slots": ((n,), wp.int32),
                "support_offsets": ((n + 1,), wp.int32),
                "factor_offsets": ((3 * n + 1,), wp.int32),
                "factor_columns": ((3 * r,), wp.int32),
                "factor_local": ((3 * r,), wp.int32),
                "factor_values": ((3 * r,), dtype),
                "factor_weights": ((3 * n,), dtype),
                "factor_kind": ((3 * n,), wp.int32),
                "factor_contact": ((3 * n,), wp.int32),
                "rounding": ((n,), dtype),
                "a_values": ((r,), dtype),
                "triplet_offsets": ((n + 1,), wp.int32),
                "triplet_rows": ((t,), wp.int32),
                "triplet_columns": ((t,), wp.int32),
                "triplet_values": ((t,), dtype),
                "pairs": ((n, 2, 6), dtype),
            }
        )
        for prefix, size in (("r", r), ("e", 4 * n), ("f", f * n)):
            for name, scalar in (("rows", wp.int32), ("ids", wp.uint64), ("local", wp.int32), ("values", dtype)):
                record_spec[f"{prefix}_{name}"] = ((size,), scalar)
        native_bytes = wp.types.type_size_in_bytes(dtype)
        # One schema defines validation, arithmetic checks, allocation and ledger.
        sizes = [int(np.prod(shape, dtype=object)) for shape, _ in (*candidate_spec.values(), *record_spec.values())]
        if any(size >= 2**31 for size in sizes) or max(m, 4 * n, r, f * n) >= 2**30:
            raise ValueError("Contact pool array capacity exceeds int32")
        byte_count = sum(
            size * wp.types.type_size_in_bytes(scalar)
            for size, (_, scalar) in zip(sizes, (*candidate_spec.values(), *record_spec.values()), strict=True)
        )
        byte_count += 24 * b + 16 * p + (4 + native_bytes) * m
        byte_count += row_count * native_bytes
        byte_count += 12 * worlds  # packed status
        if batch_capacity is not None:
            byte_count += 8 * m + 4 * b + 32
        for rows, size, flags in (
            (1, m, 1),
            (4 * worlds, 4 * n, worlds),
            (row_count, r, worlds),
            (force_row_count, f * n, worlds),
        ):
            byte_count += size * (24 + native_bytes) + 4 * (int(rows) + 1) + int(rows) * native_bytes + 4 * flags
        byte_count += 8 * worlds  # admitted contacts and the void mark of each world
        if worlds > 1:
            # World of every energy, residual and force row and of every identity.
            byte_count += 4 * (4 * worlds + int(row_count) + int(force_row_count) + int(identity_count))
        if byte_count >= 2**63:
            raise ValueError("Contact pool byte capacity exceeds int64")
        self.row_count, self.force_row_count = int(row_count), int(force_row_count)
        self.capacity, self.requested_capacity = c, requested_capacity
        self.world_count = worlds
        self.candidate_capacity, self.max_support, self.batch_capacity = m, k, b
        self.force_terms = f
        self.contact_capacity, self.support_capacity, self.triplet_capacity = n, r, t
        self.identity_count, self.dtype, self.device = int(identity_count), dtype, wp.get_device(device)
        self._specs = (candidate_spec, record_spec)
        self.candidates, self.records = (kind() for kind in _pool_types(dtype))
        for struct, spec in zip((self.candidates, self.records), self._specs, strict=True):
            for name, (shape, scalar) in spec.items():
                setattr(struct, name, wp.zeros(shape, dtype=scalar, device=self.device))
        # Per world; not part of the record schema that sizes and names the dense payload.
        self.records.admitted = wp.zeros(worlds, dtype=wp.int32, device=self.device)
        self.records.voided = wp.zeros(worlds, dtype=wp.int32, device=self.device)
        self.records.identity_world = _world_table(identity_world, self.device)
        self._active, self._selected = (wp.zeros(b, dtype=int, device=self.device) for _ in range(2))
        self._demands = wp.zeros(b, dtype=wp.vec4i, device=self.device)
        self._prefix = wp.zeros(p, dtype=wp.vec4i, device=self.device)
        self._zero_rows = wp.zeros(m, dtype=int, device=self.device)
        self._zero_values = wp.zeros(m, dtype=dtype, device=self.device)
        self._scratch_spec = ((b, wp.int32), (b, wp.int32), (b, wp.vec4i), (p, wp.vec4i), (m, wp.int32), (m, dtype))
        self._identity = _ContactRows(1, m, identity_count, 1, dtype, self.device)
        self.energy = _ContactRows(
            4 * worlds,
            4 * n,
            identity_count,
            1,
            dtype,
            self.device,
            world_count=worlds,
            row_world=None if worlds == 1 else np.tile(np.repeat(np.arange(worlds), 2), 2),
        )
        self.residual = _ContactRows(
            row_count, r, identity_count, k, dtype, self.device, world_count=worlds, row_world=row_world
        )
        self.magnitude = wp.zeros(row_count, dtype=dtype, device=self.device)
        # Candidate overflow, dropped contacts and record flags of the last evaluation, as written
        # after a failed evaluation clears its outputs; callers read this one array. A batched
        # evaluation reports the overflow staged with its last batch: producers that stage
        # overflow per batch must carry earlier batches' overflow into it.
        # Three entries per world.
        self.status = wp.zeros(3 * worlds, dtype=wp.int32, device=self.device)
        self.force = _ContactRows(
            force_row_count, f * n, identity_count, f, dtype, self.device, world_count=worlds, row_world=force_row_world
        )
        # The reductions hold the tables of their rows; the records name the same arrays.
        self.records.row_world = self.residual.row_world
        self.records.force_row_world = self.force.row_world
        self.graphs = _SegmentGraphCache(self.device, enabled=use_cuda_graph and self.device.is_cuda)
        self.payload_bytes = byte_count
        self._finish_counts = wp.zeros(6, dtype=int, device=self.device) if batch_capacity is not None else None
        self._stream = None
        self._stream_started = False
        self._storage_bindings = None
        if batch_capacity is not None:
            self._stream = (
                wp.zeros(m, dtype=wp.uint64, device=self.device),
                wp.zeros(1, dtype=int, device=self.device),
                wp.zeros(1, dtype=int, device=self.device),
                wp.zeros(b, dtype=int, device=self.device),
            )

    def buffers(self):
        buffers = [
            getattr(struct, name)
            for struct, spec in zip((self.candidates, self.records), self._specs, strict=True)
            for name in spec
        ]
        buffers.extend((self._active, self._selected, self._demands, self._prefix, self._zero_rows, self._zero_values))
        buffers.extend((self.magnitude, self.status, self.records.admitted, self.records.voided))
        buffers.extend((self.energy.row_world, self.residual.row_world, self.force.row_world))
        buffers.append(self.records.identity_world)
        for owner in (self._identity, self.energy, self.residual, self.force):
            buffers.extend(owner.buffers())
        if self._stream is not None:
            buffers.extend((*self._stream, self._finish_counts))
        return tuple(buffers)

    def _validate_storage(self):
        if (
            self.magnitude.shape != (self.row_count,)
            or self.magnitude.dtype != self.dtype
            or self.magnitude.device != self.device
            or not self.magnitude.is_contiguous
        ):
            raise ValueError("Invalid contact magnitude storage")
        if (
            self.status.shape != (3 * self.world_count,)
            or self.status.dtype != wp.int32
            or self.status.device != self.device
            or not self.status.is_contiguous
        ):
            raise ValueError("Invalid contact status storage")
        for struct, spec in zip((self.candidates, self.records), self._specs, strict=True):
            for name, (shape, dtype) in spec.items():
                array = getattr(struct, name)
                if (
                    array.shape != shape
                    or array.dtype != dtype
                    or array.device != self.device
                    or not array.is_contiguous
                ):
                    raise ValueError(f"Invalid contact pool storage: {name}")
        scratch = (self._active, self._selected, self._demands, self._prefix, self._zero_rows, self._zero_values)
        for array, (size, dtype) in zip(scratch, self._scratch_spec, strict=True):
            if array.shape != (size,) or array.dtype != dtype or array.device != self.device or not array.is_contiguous:
                raise ValueError("Invalid contact pool scratch storage")
        for owner in (self._identity, self.energy, self.residual, self.force):
            owner._validate_storage()
        if self._stream is not None:
            for array, (size, dtype) in zip(
                (*self._stream, self._finish_counts),
                (
                    (self.candidate_capacity, wp.uint64),
                    (1, wp.int32),
                    (1, wp.int32),
                    (self.batch_capacity, wp.int32),
                    (6, wp.int32),
                ),
                strict=True,
            ):
                if (
                    array.shape != (size,)
                    or array.dtype != dtype
                    or array.device != self.device
                    or not array.is_contiguous
                ):
                    raise ValueError("Invalid contact stream storage")
        buffers = self.buffers()
        bindings = tuple((a.ptr, a.size, a.dtype) for a in buffers if a.size)
        if bindings != self._storage_bindings:
            intervals = sorted((ptr, ptr + size * wp.types.type_size_in_bytes(dtype)) for ptr, size, dtype in bindings)
            if any(right[0] < left[1] for left, right in pairwise(intervals)):
                raise ValueError("Contact pool arrays alias")
            self._storage_bindings = bindings
        return buffers

    def evaluate(self, *, candidate_count=None):
        if self._stream is not None:
            raise ValueError("Batched contact pools require begin/append/finish")
        if candidate_count is not None and (
            type(candidate_count) is not int or not 0 <= candidate_count <= self.candidate_capacity
        ):
            raise ValueError("Invalid contact candidate bound")
        spans = None
        if candidate_count is not None:
            contacts = min(self.contact_capacity, candidate_count)
            support = min(self.support_capacity, candidate_count * self.max_support)
            bounds = (
                (candidate_count, self.candidate_capacity),
                (4 * contacts, self.energy.capacity),
                (support, self.residual.capacity),
                (self.force_terms * contacts, self.force.capacity),
                (contacts, self.contact_capacity),
                (3 * self.max_support * support, self.triplet_capacity),
            )
            spans = tuple(
                min(capacity, 1 << (max(1, count) - 1).bit_length()) if count else 0 for count, capacity in bounds
            )
        buffers = self._validate_storage()
        self.graphs.run(
            "contact_pool",
            (
                self.row_count,
                self.force_row_count,
                self.candidate_capacity,
                self.capacity,
                self.max_support,
                self.identity_count,
                self.dtype,
                self.energy.BLOCK_SIZE,
                spans,
                self.world_count,
            ),
            buffers,
            lambda: self._evaluate(spans),
        )

    def _evaluate(self, spans=None):
        a, out = self.candidates, self.records
        # Live payload prefixes are overwritten before use. Consumers use the
        # published counts; failed evaluations still clear every output below.
        for name in (
            "flags",
            "count",
            "used",
            "requested",
            "dropped",
            "accepted",
            "admitted",
            "voided",
            "support_count",
            "energy_count",
            "force_count",
            "factor_count",
            "triplet_count",
        ):
            getattr(out, name).zero_()
        _, indices = self._identity._reduce(
            self._zero_rows,
            a.identities,
            self._zero_rows,
            self._zero_values,
            a.count,
            span=None if spans is None else spans[0],
        )
        wp.launch(_begin_pool, self.world_count, [a, out, self._identity.flags], device=self.device)
        m = self.candidate_capacity
        if m:
            wp.launch(
                _validate_contacts, m, [a, out, self.row_count, self.force_row_count, self._active], device=self.device
            )
        self._admit(m, indices)
        wp.launch(_scan_seed, self._prefix.size, [self._demands, self._prefix, out, False], device=self.device)
        array_scan(self._prefix, self._prefix)
        wp.launch(_scan_counts, 1, [self._prefix, out], device=self.device)
        if m:
            wp.launch(_write_contacts, m, [a, out, indices, self._selected, self._prefix], device=self.device)
        self._finish_records(indices, spans)

    def _admit(self, count, indices):
        """Admit the staged contacts world by world: integer sums of the requests, then each world against its share.

        A world whose summed request fits its share admits every live contact; one that asks for more admits
        nothing further. What each world used is concluded once, at the end of the evaluation.
        """
        a, out = self.candidates, self.records
        if count:
            wp.launch(_request_contacts, count, [a, out, indices, self._active], device=self.device)
        if count:
            wp.launch(
                _reserve_contacts,
                count,
                [a, out, indices, self._active, self.capacity, self._selected, self._demands],
                device=self.device,
            )

    def _finish_records(self, indices=None, spans=None):
        out = self.records
        if self.triplet_capacity:
            workers = min(self.triplet_capacity if spans is None else spans[5], _CONTACT_WORKERS)
            wp.launch(_write_contact_triplets, workers, [out, workers], device=self.device)
        for index, (owner, prefix, count) in enumerate(
            (
                (self.energy, "e", out.energy_count),
                (self.residual, "r", out.support_count),
                (self.force, "f", out.force_count),
            )
        ):
            owner._reduce(
                *(getattr(out, f"{prefix}_{name}") for name in ("rows", "ids", "local", "values")),
                count,
                span=None if spans is None else spans[index + 1],
            )
        self.residual._reduce_values(
            out.a_values, self.residual.capacity if spans is None else spans[2], self.magnitude
        )
        wp.launch(
            _pool_row_flags,
            self.world_count,
            [out, self.energy.flags, self.residual.flags, self.force.flags, self.capacity],
            device=self.device,
        )
        if self.triplet_capacity:
            workers = min(self.triplet_capacity if spans is None else spans[5], _CONTACT_WORKERS)
            wp.launch(_clear_void_triplets, workers, [out, workers], device=self.device)
        if indices is None:
            if self.contact_capacity:
                wp.launch(
                    _publish_contact_stream,
                    self.contact_capacity if spans is None else spans[4],
                    [out],
                    device=self.device,
                )
        elif self.candidate_capacity:
            wp.launch(
                _publish_contacts,
                self.candidate_capacity,
                [self.candidates, out, indices, self._selected],
                device=self.device,
            )
        # A row-sum overflow is a hard error for the complete evaluation, not a
        # capacity warning or a partially usable force/B record.
        # The counters of each world were concluded above; the rest is cleared when every world is void.
        kept = ("flags", "requested", "used", "dropped")
        outputs = [getattr(out, name) for name in self._specs[1] if name not in kept]
        for owner, results in (
            (self.energy, (self.energy.result,)),
            (self.residual, (self.residual.result, self.magnitude)),
            (self.force, (self.force.result,)),
        ):
            # Reduced rows are zeroed for each failed world; the dense records and the offsets below when no
            # world is left to read them.
            for result in results:
                if result.size:
                    wp.launch(
                        _clear_failed_world_rows, result.size, [result, owner.row_world, out.voided], device=self.device
                    )
            outputs.append(owner.offsets)
        for values in outputs:
            if values.size:
                workers = min(values.size, self.energy.BLOCK_SIZE)
                wp.launch(_clear_failed_pool, workers, [values.flatten(), out.voided, workers], device=self.device)
        wp.launch(_pack_status, self.world_count, [self.candidates, out, self.status], device=self.device)

    def begin(self):
        """Reset one evaluation; retain only bounded batch x support staging."""
        if self._stream is None:
            raise ValueError("Contact pool has no bounded batch storage")
        buffers = self._validate_storage()
        self.graphs.run("contact_stream_begin", (), buffers, self._begin_stream, warmup=False)
        self._stream_started = True

    def _begin_stream(self):
        # Clear only previously published mask entries. Payload prefixes are
        # overwritten by append; their unused tails are never consumed.
        if self.contact_capacity:
            workers = min(self.contact_capacity, self.energy.BLOCK_SIZE)
            wp.launch(_clear_published_contacts, workers, [self.records, workers], device=self.device)
        for name in self._specs[1]:
            if name in (
                "flags",
                "count",
                "used",
                "requested",
                "dropped",
                "support_count",
                "energy_count",
                "force_count",
                "factor_count",
                "triplet_count",
            ):
                getattr(self.records, name).zero_()
        for name in ("support_offsets", "factor_offsets", "triplet_offsets"):
            getattr(self.records, name)[:1].zero_()
        self.records.admitted.zero_()
        self.records.voided.zero_()
        for array in self._stream[1:3]:
            array.zero_()

    def append(self):
        """Validate a whole batch and append once against each world's share."""
        if not self._stream_started:
            raise ValueError("Begin a contact evaluation before appending")
        buffers = self._validate_storage()
        self.graphs.run(
            "contact_stream_append",
            (
                self.row_count,
                self.force_row_count,
                self.candidate_capacity,
                self.capacity,
                self.max_support,
                self.identity_count,
                self.dtype,
                self.world_count,
            ),
            buffers,
            self._append_stream,
            warmup=False,
        )

    def _append_stream(self):
        identities, count, base, indices = self._stream
        a, out = self.candidates, self.records
        wp.launch(_begin_contact_batch, 1, [a, out, count, base, self.candidate_capacity], device=self.device)
        b = self.batch_capacity
        if b:
            wp.launch(
                _contact_batch_identities,
                b,
                [a, out, identities, base, wp.uint64(self.identity_count), indices],
                device=self.device,
            )
            wp.launch(
                _validate_contacts, b, [a, out, self.row_count, self.force_row_count, self._active], device=self.device
            )
        self._admit(b, indices)
        wp.launch(_scan_seed, self._prefix.size, [self._demands, self._prefix, out, True], device=self.device)
        array_scan(self._prefix, self._prefix)
        wp.launch(_scan_counts, 1, [self._prefix, out], device=self.device)
        if b:
            wp.launch(_write_contacts, b, [a, out, indices, self._selected, self._prefix], device=self.device)
            wp.launch(_contact_batch_sources, b, [out, self._selected, self._prefix, base], device=self.device)

    def finish(self):
        """Check identities across all batches, then derive and publish one evaluation."""
        if not self._stream_started:
            raise ValueError("Begin a contact evaluation before finishing")
        buffers = self._validate_storage()
        wp.launch(_contact_finish_counts, 1, [self.records, self._stream[1], self._finish_counts], device=self.device)
        counts = self._finish_counts.numpy()
        capacities = (
            self.candidate_capacity,
            self.energy.capacity,
            self.residual.capacity,
            self.force.capacity,
            self.contact_capacity,
            self.triplet_capacity,
        )
        spans = tuple(
            min(capacity, 1 << (max(1, min(capacity, int(count))) - 1).bit_length())
            for count, capacity in zip(counts, capacities, strict=True)
        )
        self.graphs.run(
            "contact_stream_finish",
            (
                self.candidate_capacity,
                self.capacity,
                self.max_support,
                self.identity_count,
                self.dtype,
                spans,
                self.world_count,
            ),
            buffers,
            lambda: self._finish_stream(spans),
        )
        self._stream_started = False

    def _finish_stream(self, spans):
        identities, count, _, _ = self._stream
        self._identity._reduce(self._zero_rows, identities, self._zero_rows, self._zero_values, count, span=spans[0])
        wp.launch(_contact_stream_flags, self.world_count, [self.records, self._identity.flags], device=self.device)
        self._finish_records(spans=spans)
