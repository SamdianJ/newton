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

wp.set_module_options({"enable_backward": False})

_CONTACT_WORKERS = 262144
# Record flag of contact identities out of order (a failed sort), reported apart from invalid identities (2).
ORDER_FLAG = wp.constant(32)


@wp.kernel
def _reset_rows(count: wp.array[int], capacity: int, flags: wp.array[int]):
    flags[0] = wp.where(count[0] < 0 or count[0] > capacity, 1, 0)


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
            wp.atomic_or(flags, 0, 2)
        if not wp.isfinite(values[i]):
            wp.atomic_or(flags, 0, 4)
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
                wp.atomic_or(flags, 0, 8)
    work[i] = value


@wp.kernel
def _contact_tree(
    keys: wp.array[wp.uint64],
    stride: wp.uint64,
    offsets: wp.array[int],
    work: wp.array[Any],
    distance: int,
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
                    wp.atomic_or(flags, 0, 4)


@wp.kernel
def _contact_result(offsets: wp.array[int], work: wp.array[Any], result: wp.array[Any]):
    row = wp.tid()
    value = result.dtype(0)
    if offsets[row] < offsets[row + 1]:
        value = work[offsets[row]]
    result[row] = value


@wp.kernel
def _clear_failed_rows(offsets: wp.array[int], result: wp.array[Any], flags: wp.array[int]):
    row = wp.tid()
    if flags[0] != 0:
        offsets[row] = 0
        if row < result.shape[0]:
            result[row] = result.dtype(0)


class _ContactRows:
    """Own bounded contact-only rows; leave contact admission and physics to the caller.

    Identities are checked Model ordinals, never allocation slots. Packing reserves
    UINT64_MAX for inactive entries. A local id distinguishes repeated row entries
    from the same contact; exact duplicate keys are hard errors. Flags are device
    data: 1=count, 2=key, 4=nonfinite input/sum, 8=duplicate key. Inputs must be
    contiguous and disjoint from owned scratch. Errors publish zero
    rows and offsets, without disguising invalid data as a capacity overflow.
    """

    BLOCK_SIZE = 256

    def __init__(self, row_count, capacity, identity_count, local_count, dtype, device, *, use_cuda_graph=False):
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
        self.row_count = int(row_count)
        self.capacity = int(capacity)
        self.identity_count = int(identity_count)
        self.local_count = int(local_count)
        self.stride = wp.uint64(stride)
        self.dtype = dtype
        self.device = wp.get_device(device)
        # Warp radix sort uses the second half as explicit key/value scratch.
        self.keys = wp.empty(2 * capacity, dtype=wp.uint64, device=self.device)
        self.indices = wp.empty(2 * capacity, dtype=int, device=self.device)
        self.work = wp.empty(capacity, dtype=dtype, device=self.device)
        self.offsets = wp.empty(row_count + 1, dtype=int, device=self.device)
        self.result = wp.empty(row_count, dtype=dtype, device=self.device)
        self.flags = wp.empty(1, dtype=int, device=self.device)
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
            (self.row_count, self.capacity, self.identity_count, self.local_count, self.dtype, self.BLOCK_SIZE),
            (*inputs, *self.buffers()),
            lambda: self._reduce(*inputs),
        )

    def _validate_storage(self):
        types = (wp.uint64, wp.int32, self.dtype, wp.int32, self.dtype, wp.int32)
        sizes = (2 * self.capacity, 2 * self.capacity, self.capacity, self.row_count + 1, self.row_count, 1)
        for array, dtype, size in zip(self.buffers(), types, sizes, strict=True):
            if array.shape != (size,) or array.dtype != dtype or array.device != self.device or not array.is_contiguous:
                raise ValueError("Invalid contact row scratch storage")

    def _reduce(self, rows, identities, local_ids, values, count, span=None):
        span = self.capacity if span is None else span
        wp.launch(_reset_rows, 1, [count, min(self.capacity, span), self.flags], device=self.device)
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
                    [keys, self.stride, self.offsets, self.work, distance, self.flags],
                    device=self.device,
                )
                distance *= 2
            while distance < span:
                wp.launch(
                    _contact_tree,
                    span,
                    [keys, self.stride, self.offsets, self.work, distance, self.flags],
                    device=self.device,
                )
                distance *= 2
        if self.row_count:
            wp.launch(_contact_result, self.row_count, [self.offsets, self.work, result], device=self.device)
        wp.launch(_clear_failed_rows, self.row_count + 1, [self.offsets, result, self.flags], device=self.device)


@cache
def _pool_types(dtype):
    vector = wp.vec3d if dtype == wp.float64 else wp.vec3f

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
        gap_and_force: wp.array2d[dtype]
        pairs: wp.array3d[dtype]
        point_columns: wp.array2d[vector]
        angular_columns: wp.array2d[vector]
        source_angular_columns: wp.array2d[vector]
        frame_orders: wp.array2d[int]
        frame_force: wp.array[vector]
        curvature_columns: wp.array2d[vector]
        curvature: wp.array[vector]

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
        g_values: wp.array[dtype]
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
        gap_and_force: wp.array2d[dtype]
        pairs: wp.array3d[dtype]
        point_columns: wp.array[vector]
        angular_columns: wp.array[vector]
        source_angular_columns: wp.array[vector]
        frame_orders: wp.array[int]
        frame_force: wp.array[vector]
        curvature_columns: wp.array[vector]
        curvature: wp.array[vector]

    return Candidates, Records


@wp.kernel
def _pack_status(candidates: Any, records: Any, status: wp.array[int]):
    # Candidate overflow, dropped contacts and record flags, read back once per evaluation.
    status[0] = candidates.overflow[0]
    status[1] = records.dropped[0]
    status[2] = records.flags[0]


@wp.kernel
def _begin_pool(candidates: Any, records: Any, identity_flags: wp.array[int]):
    records.flags[0] = identity_flags[0]
    if candidates.overflow[0] < 0 or candidates.overflow[0] > 2147483647 - wp.max(candidates.count[0], 0):
        wp.atomic_or(records.flags, 0, 1)


@wp.func
def _contact_state(candidates: Any, i: int, row_count: int, force_row_count: int):
    """Bit 1 when a staged candidate contributes anything, with the record flags of what is invalid in it: 2 an index
    outside its range, 4 a nonfinite value or a weight or magnitude of the wrong sign."""
    k, f = candidates.support_counts[i], candidates.force_counts[i]
    if k < 0 or k > candidates.columns.shape[1] or f < 0 or f > candidates.force_rows.shape[1]:
        return 2
    invalid = int(0)
    nonzero = False
    for j in range(2):
        energy_value = candidates.energy[i, j] + candidates.energy.dtype(0)
        if not wp.isfinite(energy_value):
            invalid = invalid | 4
        magnitude = candidates.energy_magnitude[i, j]
        if not wp.isfinite(magnitude) or magnitude < type(magnitude)(0):
            invalid = invalid | 4
        nonzero = nonzero or energy_value != type(energy_value)(0) or magnitude > type(magnitude)(0)
        for axis in range(6):
            force = candidates.pairs[i, j, axis]
            if not wp.isfinite(force):
                invalid = invalid | 4
            nonzero = nonzero or force != type(force)(0)
    for j in range(k):
        residual_row = candidates.columns[i, j] + 0
        residual_value = candidates.residual[i, j] + candidates.residual.dtype(0)
        if residual_row < 0 or residual_row >= row_count:
            invalid = invalid | 2
        if not wp.isfinite(residual_value):
            invalid = invalid | 4
        magnitude = candidates.magnitude[i, j]
        if not wp.isfinite(magnitude) or magnitude < type(magnitude)(0):
            invalid = invalid | 4
        nonzero = nonzero or residual_value != type(residual_value)(0) or magnitude > type(magnitude)(0)
    zero = candidates.weights.dtype(0)
    for component in range(3):
        weight = candidates.weights[i, component]
        # Only the normal curvature is a square; a curved target makes the
        # tangential weights signed.
        if not wp.isfinite(weight) or (component == 0 and weight < zero):
            invalid = invalid | 4
        maximum = candidates.weights.dtype(0)
        for j in range(k):
            factor_value = candidates.factors[i, component, j] + zero
            if not wp.isfinite(factor_value):
                invalid = invalid | 4
            maximum = wp.max(maximum, wp.abs(factor_value))
        # Monotonic absolute products bound every (weight*gi)*gj without
        # quadratic validation. Keep the original left-associated arithmetic.
        bound = (weight * maximum) * maximum
        if not wp.isfinite(bound):
            invalid = invalid | 4
        nonzero = nonzero or (weight != zero and maximum != zero)
    for j in range(f):
        force_row = candidates.force_rows[i, j] + 0
        force_value = candidates.forces[i, j] + candidates.forces.dtype(0)
        if force_row < 0 or force_row >= force_row_count:
            invalid = invalid | 2
        if not wp.isfinite(force_value):
            invalid = invalid | 4
        nonzero = nonzero or force_value != type(force_value)(0)
    if nonzero:
        invalid = invalid | 1
    return invalid


@wp.kernel
def _validate_contacts(candidates: Any, records: Any, row_count: int, force_row_count: int, active: wp.array[int]):
    i = wp.tid()
    active[i] = 0
    if i >= candidates.count[0]:
        return
    state = _contact_state(candidates, i, row_count, force_row_count)
    active[i] = state & 1
    if (state & 6) != 0:
        wp.atomic_or(records.flags, 0, state & 6)


@wp.kernel
def _reserve_contacts(
    candidates: Any,
    records: Any,
    indices: wp.array[int],
    active: wp.array[int],
    capacity: int,
    complete: bool,
    selected: wp.array[int],
    demands: wp.array[wp.vec4i],
):
    index = wp.tid()
    selected[index] = 0
    demands[index] = wp.vec4i(0)
    if records.flags[0] != 0 or index >= candidates.count[0]:
        return
    i = indices[index]
    if active[i] == 0:
        return
    k = candidates.support_counts[i]
    units = wp.max(1, k)
    if complete:
        selected[index] = 1
        # The scan already totals support units. Only zero-DoF contacts
        # need the extra unit retained by the admission budget.
        if k == 0:
            wp.atomic_add(records.requested, 0, 1)
    else:
        wp.atomic_add(records.requested, 0, units)
        # One add reserves the units; a reservation past the capacity is returned. Without overflow every contact
        # is admitted; with overflow the step fails and which contacts were admitted does not matter. ``used`` may
        # pass the capacity while reservations are in flight, but never ``requested``, which already sums every
        # contact's units in int32.
        if wp.atomic_add(records.used, 0, int(units)) <= capacity - units:
            selected[index] = 1
        else:
            wp.atomic_add(records.used, 0, int(-units))
        if selected[index] == 0:
            # No resource counter or partial row is published on failure.
            wp.atomic_add(records.dropped, 0, 1)
            return
    components = int(0)
    for axis in range(3):
        if candidates.weights[i, axis] != candidates.weights.dtype(0):
            components += 1
    if _turns_with_target(candidates, i, k) or _curves(candidates, i):
        components += 1
    # Keep zero products within weighted factors, omitting zero-weight factors.
    demands[index] = wp.vec4i(1, k, components * k * k, candidates.force_counts[i])


@wp.func
def _turns_with_target(candidates: Any, i: int, k: int):
    """Whether a candidate's force is formed in a target frame that its supports turn (it adds the frame block)."""
    if candidates.frame_force.shape[0] == 0:
        return False
    force = candidates.frame_force[i]
    if force[0] == force.dtype(0) and force[1] == force.dtype(0) and force[2] == force.dtype(0):
        return False
    turns = int(0)
    for j in range(k):
        column = candidates.angular_columns[i, j]
        if column[0] != column.dtype(0) or column[1] != column.dtype(0) or column[2] != column.dtype(0):
            turns = 1
    return turns != 0


@wp.func
def _curves(candidates: Any, i: int):
    """Whether a candidate carries the second-order block of its pair distance (a pair-curvature pool)."""
    if candidates.curvature.shape[0] == 0:
        return False
    value = candidates.curvature[i]
    return value[0] != value.dtype(0) or value[1] != value.dtype(0) or value[2] != value.dtype(0)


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
def _scan_counts(prefix: wp.array[wp.vec4i], records: Any, complete: bool):
    total = prefix[prefix.shape[0] - 1]
    if complete:
        records.used[0] = total[1] + records.requested[0]
        records.requested[0] = records.used[0]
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
    candidates: Any,
    records: Any,
    indices: wp.array[int],
    selected: wp.array[int],
    prefix: wp.array[wp.vec4i],
    rounding_factors: int,
):
    index = wp.tid()
    if selected[index] == 0:
        return
    i = indices[index]
    offset = prefix[index]
    contact, r_begin, f_begin = offset[0], offset[1], offset[3]
    identity = candidates.identities[i]
    k = candidates.support_counts[i]
    if records.gap_and_force.shape[0] > 0:
        records.gap_and_force[contact, 0] = candidates.gap_and_force[i, 0]
        records.gap_and_force[contact, 1] = candidates.gap_and_force[i, 1]
    records.identities[contact] = identity
    records.source_slots[contact] = i
    if records.frame_force.shape[0] > 0:
        records.frame_force[contact] = candidates.frame_force[i]
    if records.curvature.shape[0] > 0:
        records.curvature[contact] = candidates.curvature[i]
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
    # The gap (and the first ``rounding_factors`` factors) read that length beyond the coordinates of the rows:
    # each of their entries |w f_r f_c| adds its rounding at that length to row r. Factors past
    # ``rounding_factors`` add nothing to this term, nor do the frame and curvature blocks; a cable vertex pair,
    # whose term sits in the second factor with a zero first weight, adds none. Where those terms dominate, a row's
    # FP32 floor can lie below its rounding: a step can stop or fail (iteration limit, stagnation, exhausted
    # regularization), but is not accepted early.
    length = records.rounding[contact]
    for j in range(k):
        slot = r_begin + j
        records.r_rows[slot] = candidates.columns[i, j]
        records.r_ids[slot] = identity
        records.r_local[slot] = j
        records.r_values[slot] = candidates.residual[i, j]
        records.a_values[slot] = wp.max(wp.abs(candidates.residual[i, j]), candidates.magnitude[i, j])
        if records.frame_force.shape[0] > 0:
            records.point_columns[slot] = candidates.point_columns[i, j]
            records.angular_columns[slot] = candidates.angular_columns[i, j]
            records.source_angular_columns[slot] = candidates.source_angular_columns[i, j]
            records.frame_orders[slot] = candidates.frame_orders[i, j]
        if records.curvature.shape[0] > 0:
            records.curvature_columns[slot] = candidates.curvature_columns[i, j]
        reached = candidates.rounding.dtype(0)
        for component in range(rounding_factors):
            reach = candidates.rounding.dtype(0)
            for q in range(k):
                reach += wp.abs(candidates.factors[i, component, q])
            reached += wp.abs(candidates.weights[i, component] * candidates.factors[i, component, j]) * reach
        records.g_values[slot] = reached * length
    for j in range(4):
        slot = 4 * contact + j
        if j < 2:
            records.e_values[slot] = candidates.energy[i, j]
        else:
            records.e_values[slot] = wp.max(wp.abs(candidates.energy[i, j % 2]), candidates.energy_magnitude[i, j % 2])
        records.e_rows[slot] = j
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


@wp.func
def _frame_entry(records: Any, contact: int, a: int, b: int):
    """The rigid-frame Hessian entry of a contact force formed in a turning target frame, F = R r.

    With u the signed world point column of a support (source +, target -), w the world angular column of a target
    support and v that of a source support (each zero elsewhere), supports on different ends give
    F . (u_a x w_b) + F . (u_b x w_a). On one end, with a before b on the end's root path (a smaller order), the
    later rotation turns the frame under the earlier point column and the earlier rotation turns the later source
    point column: F . (u_a x w_b) + F . (v_a x u_b). The rotation DoFs of one exponential share an order
    (rotation_groups) and take the mean of both. Friction through the turning normal is not included."""
    force = records.frame_force[contact]
    u_a, u_b = records.point_columns[a], records.point_columns[b]
    w_a, w_b = records.angular_columns[a], records.angular_columns[b]
    before = wp.dot(force, wp.cross(u_a, w_b))
    after = wp.dot(force, wp.cross(u_b, w_a))
    order_a, order_b = records.frame_orders[a], records.frame_orders[b]
    if (order_a & 1) != (order_b & 1):
        return before + after
    v_a, v_b = records.source_angular_columns[a], records.source_angular_columns[b]
    before += wp.dot(force, wp.cross(v_a, u_b))
    after += wp.dot(force, wp.cross(v_b, u_a))
    if order_a < order_b:
        return before
    if order_b < order_a:
        return after
    return u_a.dtype(0.5) * (before + after)


@wp.func
def _curvature_entry(records: Any, contact: int, a: int, b: int):
    """The second-order block of a pair distance: A p_a p_b + B q_a q_b + C (q_a s_b + s_a q_b), with the scalars
    (p, q, s) of each support and the coefficients (A, B, C) of the contact (``cable_contact``)."""
    coefficients = records.curvature[contact]
    u, v = records.curvature_columns[a], records.curvature_columns[b]
    return coefficients[0] * u[0] * v[0] + coefficients[1] * u[1] * v[1] + coefficients[2] * (u[1] * v[2] + u[2] * v[1])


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
        component = int(-1)
        for axis in range(3):
            if records.factor_weights[3 * lo + axis] != records.factor_weights.dtype(0):
                if remaining == 0:
                    component = axis
                remaining -= 1
        if component >= 0:
            begin = records.factor_offsets[3 * lo + component]
            row = begin + (local % (k * k)) // k
            column = begin + local % k
            records.triplet_rows[i] = records.factor_columns[row]
            records.triplet_columns[i] = records.factor_columns[column]
            records.triplet_values[i] = (
                records.factor_weights[3 * lo + component] * records.factor_values[row]
            ) * records.factor_values[column]
        else:
            # The block past the weighted factors: the force turning with its target frame (_frame_entry), or the
            # second-order block of a pair distance (_curvature_entry).
            begin = records.factor_offsets[3 * lo]
            a = (local % (k * k)) // k
            b = local % k
            records.triplet_rows[i] = records.factor_columns[begin + a]
            records.triplet_columns[i] = records.factor_columns[begin + b]
            first = records.support_offsets[lo]
            if records.frame_force.shape[0] > 0:
                records.triplet_values[i] = _frame_entry(records, lo, first + a, first + b)
            else:
                records.triplet_values[i] = _curvature_entry(records, lo, first + a, first + b)
        if workers >= records.triplet_count[0] - i:
            break
        i += workers


@wp.kernel
def _pool_row_flags(records: Any, energy: wp.array[int], residual: wp.array[int], force: wp.array[int]):
    records.flags[0] = records.flags[0] | energy[0] | residual[0] | force[0]


@wp.kernel
def _publish_contacts(records: Any, indices: wp.array[int], selected: wp.array[int]):
    i = wp.tid()
    if records.flags[0] == 0 and selected[i] != 0:
        records.accepted[indices[i]] = 1


@wp.kernel
def _clear_failed_pool(values: wp.array[Any], flags: wp.array[int], workers: int):
    if flags[0] != 0:
        i = wp.tid()
        while i < values.shape[0]:
            values[i] = values.dtype(0)
            if workers >= values.shape[0] - i:
                break
            i += workers


@wp.kernel
def _begin_contact_batch(candidates: Any, records: Any, count: wp.array[int], base: wp.array[int], capacity: int):
    n = candidates.count[0]
    base[0] = -1
    if n < 0 or n > candidates.identities.shape[0] or count[0] > capacity - n:
        wp.atomic_or(records.flags, 0, 1)
    elif candidates.overflow[0] < 0 or candidates.overflow[0] > 2147483647 - n:
        wp.atomic_or(records.flags, 0, 1)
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
            wp.atomic_or(records.flags, 0, 2)


@wp.kernel
def _contact_batch_sources(records: Any, selected: wp.array[int], prefix: wp.array[wp.vec4i], base: wp.array[int]):
    i = wp.tid()
    if selected[i] != 0:
        records.source_slots[prefix[i][0]] = base[0] + i


@wp.kernel
def _check_ordered_stream_ids(
    identities: wp.array[wp.uint64], count: wp.array[int], identity_count: wp.uint64, flags: wp.array[int]
):
    i = wp.tid()
    n = count[0]
    if n < 0 or n > identities.shape[0]:
        if i == 0:
            wp.atomic_or(flags, 0, 1)
        return
    if i < n:
        key = identities[i]
        if key >= identity_count:
            wp.atomic_or(flags, 0, 2)
        if i > 0:
            previous = identities[i - 1]
            if key == previous:
                wp.atomic_or(flags, 0, 8)
            elif key < previous:
                wp.atomic_or(flags, 0, ORDER_FLAG)


@wp.kernel
def _contact_stream_flags(records: Any, flags: wp.array[int]):
    records.flags[0] = records.flags[0] | flags[0]


@wp.kernel
def _publish_contact_stream(records: Any):
    i = wp.tid()
    if records.flags[0] == 0 and i < records.count[0]:
        records.accepted[records.source_slots[i]] = 1


@wp.kernel
def _clear_published_contacts(records: Any, workers: int):
    i = wp.tid()
    while i < records.count[0]:
        records.accepted[records.source_slots[i]] = 0
        i += workers


@wp.kernel
def _match_batch(candidates: Any, records: Any, match: wp.array[int]):
    """Place a staged batch after the earlier ones: ``match`` holds the mismatches, the matched contacts, this batch's
    first slot and the slots staged so far."""
    n = candidates.count[0]
    match[2] = match[3]
    if n < 0 or n > candidates.identities.shape[0] or match[3] > records.accepted.shape[0] - n:
        match[0] = 1
    else:
        match[3] += n
    if candidates.overflow[0] != 0:
        match[0] = 1


@wp.kernel
def _match_contacts(
    candidates: Any,
    records: Any,
    row_count: int,
    force_row_count: int,
    match: wp.array[int],
    slots: wp.array[int],
):
    """Find each contributing candidate among the records by identity. The records of one evaluation lie in identity
    order; ``slots`` takes each record's candidate slot plus one. Unlike a full evaluation this does not look at the
    identities of candidates that contribute nothing: the query that staged them gives each pair one valid identity."""
    i = wp.tid()
    if i >= candidates.count[0] or match[0] != 0:
        return
    state = _contact_state(candidates, i, row_count, force_row_count)
    if state == 0:
        return
    identity = candidates.identities[i]
    lo, hi = int(0), records.count[0] + 0
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if records.identities[mid] < identity:
            lo = mid + 1
        else:
            hi = mid
    if state != 1 or lo >= records.count[0] or records.identities[lo] != identity:
        wp.atomic_max(match, 0, 1)
    elif wp.atomic_cas(slots, lo, 0, match[2] + i + 1) != 0:
        wp.atomic_max(match, 0, 1)
    else:
        wp.atomic_add(match, 1, 1)


@wp.kernel
def _finish_match(records: Any, match: wp.array[int]):
    if match[1] != records.count[0] or records.flags[0] != 0:
        match[0] = 1


@wp.kernel
def _publish_match(records: Any, match: wp.array[int], slots: wp.array[int], withdraw: bool):
    """Move the published slots to the matched candidates, once every record has one."""
    i = wp.tid()
    if match[0] == 0 and i < records.count[0]:
        if withdraw:
            records.accepted[records.source_slots[i]] = 0
        else:
            records.source_slots[i] = slots[i] - 1
            records.accepted[slots[i] - 1] = 1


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
    Full-capacity nonstreaming pools admit without per-contact CAS. Publish accepted only after every local E/r/B/force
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
        record_gap_and_force=False,
        rounding_factors=1,
        frame_rotation=False,
        pair_curvature=False,
    ):
        for name, value, minimum, maximum in (
            ("row_count", row_count, 0, 2**31 - 2),
            ("force_row_count", force_row_count, 0, 2**31 - 2),
            ("candidate_capacity", candidate_capacity, 0, 2**30 - 1),
            ("capacity", capacity, 0, 2**31 - 1),
            ("max_support", max_support, 1, 2**31 - 1),
            ("identity_count", identity_count, 1, 2**64 - 1),
            ("force_terms", force_terms, 1, 2**31 - 1),
            ("rounding_factors", rounding_factors, 1, 3),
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
        if type(frame_rotation) is not bool or type(pair_curvature) is not bool:
            raise ValueError("Contact pool frame_rotation and pair_curvature must be boolean")
        if frame_rotation and pair_curvature:
            raise ValueError("A contact pool records either turning frames or pair curvature")
        # Three factor outer products per contact, and the turning-frame or pair-curvature block when the pool
        # records it.
        extra = frame_rotation or pair_curvature
        blocks = 4 if extra else 3
        vector = wp.vec3d if dtype == wp.float64 else wp.vec3f
        for name, limit in (("factor", contact_factor_capacity), ("triplet", contact_triplet_capacity)):
            if limit is None:
                continue
            if (
                isinstance(limit, (bool, np.bool_))
                or not isinstance(limit, (int, np.integer))
                or not 0 <= limit < 2**31
            ):
                raise ValueError(f"Invalid contact {name} capacity")
            if name == "factor" and 3 * min(m, c) > limit:
                c = min(c, int(limit) // 3)
            if name == "triplet" and blocks * k * min(m * k, c) > limit:
                c = min(c, int(limit) // (blocks * k))
        n, r, f = min(m, c), min(m * k, c), int(force_terms)
        t = blocks * k * r
        p = b + 1  # Include the existing base and the final total.
        if blocks * k * k >= 2**31:
            raise ValueError("Contact triplet demand exceeds int32")
        for rows, local in ((1, 1), (4, 1), (row_count, k), (force_row_count, f)):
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
            "gap_and_force": ((b if record_gap_and_force else 0, 2), dtype),
            "pairs": ((b, 2, 6), dtype),
            "point_columns": ((b if frame_rotation else 0, k if frame_rotation else 0), vector),
            "angular_columns": ((b if frame_rotation else 0, k if frame_rotation else 0), vector),
            "source_angular_columns": ((b if frame_rotation else 0, k if frame_rotation else 0), vector),
            "frame_orders": ((b if frame_rotation else 0, k if frame_rotation else 0), wp.int32),
            "frame_force": ((b if frame_rotation else 0,), vector),
            "curvature_columns": ((b if pair_curvature else 0, k if pair_curvature else 0), vector),
            "curvature": ((b if pair_curvature else 0,), vector),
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
                "g_values": ((r,), dtype),
                "triplet_offsets": ((n + 1,), wp.int32),
                "triplet_rows": ((t,), wp.int32),
                "triplet_columns": ((t,), wp.int32),
                "triplet_values": ((t,), dtype),
                "gap_and_force": ((n if record_gap_and_force else 0, 2), dtype),
                "pairs": ((n, 2, 6), dtype),
                "point_columns": ((r if frame_rotation else 0,), vector),
                "angular_columns": ((r if frame_rotation else 0,), vector),
                "source_angular_columns": ((r if frame_rotation else 0,), vector),
                "frame_orders": ((r if frame_rotation else 0,), wp.int32),
                "frame_force": ((n if frame_rotation else 0,), vector),
                "curvature_columns": ((r if pair_curvature else 0,), vector),
                "curvature": ((n if pair_curvature else 0,), vector),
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
        byte_count += 2 * row_count * native_bytes  # magnitude and rounding magnitude
        byte_count += 12  # packed status
        if batch_capacity is not None:
            byte_count += 8 * m + 4 * b + 32
        for rows, size in ((1, m), (4, 4 * n), (row_count, r), (force_row_count, f * n)):
            byte_count += size * (24 + native_bytes) + 4 * (int(rows) + 1) + int(rows) * native_bytes + 4
        if byte_count >= 2**63:
            raise ValueError("Contact pool byte capacity exceeds int64")
        self.row_count, self.force_row_count = int(row_count), int(force_row_count)
        self.capacity, self.requested_capacity = c, requested_capacity
        self.candidate_capacity, self.max_support, self.batch_capacity = m, k, b
        self.force_terms = f
        self.contact_capacity, self.support_capacity, self.triplet_capacity = n, r, t
        self.identity_count, self.dtype, self.device = int(identity_count), dtype, wp.get_device(device)
        self._specs = (candidate_spec, record_spec)
        self.candidates, self.records = (kind() for kind in _pool_types(dtype))
        for struct, spec in zip((self.candidates, self.records), self._specs, strict=True):
            for name, (shape, scalar) in spec.items():
                setattr(struct, name, wp.zeros(shape, dtype=scalar, device=self.device))
        self._active, self._selected = (wp.zeros(b, dtype=int, device=self.device) for _ in range(2))
        self._demands = wp.zeros(b, dtype=wp.vec4i, device=self.device)
        self._prefix = wp.zeros(p, dtype=wp.vec4i, device=self.device)
        self._zero_rows = wp.zeros(m, dtype=int, device=self.device)
        self._zero_values = wp.zeros(m, dtype=dtype, device=self.device)
        self._scratch_spec = ((b, wp.int32), (b, wp.int32), (b, wp.vec4i), (p, wp.vec4i), (m, wp.int32), (m, dtype))
        self._identity = _ContactRows(1, m, identity_count, 1, dtype, self.device)
        self.energy = _ContactRows(4, 4 * n, identity_count, 1, dtype, self.device)
        self.residual = _ContactRows(row_count, r, identity_count, k, dtype, self.device)
        self.magnitude = wp.zeros(row_count, dtype=dtype, device=self.device)
        # Per row, the rounding of the records' own entries at their contacts' rounding lengths (``g_values``).
        self.rounding_magnitude = wp.zeros(row_count, dtype=dtype, device=self.device)
        self.rounding_factors = rounding_factors
        self.frame_rotation = frame_rotation
        self.pair_curvature = pair_curvature
        # Candidate overflow, dropped contacts and record flags of the last evaluation, as written
        # after a failed evaluation clears its outputs; callers read this one array. A batched
        # evaluation reports the overflow staged with its last batch: producers that stage
        # overflow per batch must carry earlier batches' overflow into it.
        self.status = wp.zeros(3, dtype=wp.int32, device=self.device)
        self._force = _ContactRows(force_row_count, f * n, identity_count, f, dtype, self.device)
        # Only the publication of a step needs the force sums of most scenes: with ``lazy_force`` an evaluation leaves
        # them to the first read of ``force``. Their overflow is then not among the evaluation's record flags; the
        # reader judges ``force.flags``.
        self.lazy_force = False
        # Storage of ``match``, allocated by ``enable_matching``.
        self._match = self._match_slots = None
        self._evaluations = self._force_evaluation = 0
        self._force_span = None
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

    @property
    def force(self):
        """The particle and body force rows of the last evaluation."""
        if self._force_evaluation != self._evaluations:
            if self._stream_started:
                raise ValueError("Contact forces require a finished evaluation")
            out, span = self.records, self._force_span
            rows = [getattr(out, f"f_{name}") for name in ("rows", "ids", "local", "values")]
            self.graphs.run(
                "contact_pool_force",
                (span,),
                (*rows, out.force_count, *self._force.buffers()),
                lambda: self._force._reduce(*rows, out.force_count, span=span),
                warmup=False,
            )
            self._force_evaluation = self._evaluations
        return self._force

    def _evaluated(self, spans):
        """Count an evaluation, whose force sums are still to come with ``lazy_force``."""
        self._evaluations += 1
        self._force_span = None if spans is None else spans[3]
        if not self.lazy_force:
            self._force_evaluation = self._evaluations

    def buffers(self):
        buffers = [
            getattr(struct, name)
            for struct, spec in zip((self.candidates, self.records), self._specs, strict=True)
            for name in spec
        ]
        buffers.extend((self._active, self._selected, self._demands, self._prefix, self._zero_rows, self._zero_values))
        buffers.extend((self.magnitude, self.rounding_magnitude, self.status))
        for owner in (self._identity, self.energy, self.residual, self._force):
            buffers.extend(owner.buffers())
        if self._stream is not None:
            buffers.extend((*self._stream, self._finish_counts))
        return tuple(buffers)

    def _validate_storage(self):
        for values in (self.magnitude, self.rounding_magnitude):
            if (
                values.shape != (self.row_count,)
                or values.dtype != self.dtype
                or values.device != self.device
                or not values.is_contiguous
            ):
                raise ValueError("Invalid contact magnitude storage")
        if (
            self.status.shape != (3,)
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
        for owner in (self._identity, self.energy, self.residual, self._force):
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
                (self.force_terms * contacts, self._force.capacity),
                (contacts, self.contact_capacity),
                (
                    (4 if self.frame_rotation or self.pair_curvature else 3) * self.max_support * support,
                    self.triplet_capacity,
                ),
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
                self.lazy_force,
            ),
            buffers,
            lambda: self._evaluate(spans),
        )
        self._evaluated(spans)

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
        wp.launch(_begin_pool, 1, [a, out, self._identity.flags], device=self.device)
        m = self.candidate_capacity
        complete = self.capacity >= m * self.max_support
        if m:
            wp.launch(
                _validate_contacts, m, [a, out, self.row_count, self.force_row_count, self._active], device=self.device
            )
            wp.launch(
                _reserve_contacts,
                m,
                [a, out, indices, self._active, self.capacity, complete, self._selected, self._demands],
                device=self.device,
            )
        wp.launch(_scan_seed, self._prefix.size, [self._demands, self._prefix, out, False], device=self.device)
        array_scan(self._prefix, self._prefix)
        wp.launch(_scan_counts, 1, [self._prefix, out, complete], device=self.device)
        if m:
            wp.launch(
                _write_contacts,
                m,
                [a, out, indices, self._selected, self._prefix, self.rounding_factors],
                device=self.device,
            )
        self._finish_records(indices, spans)

    def _finish_records(self, indices=None, spans=None):
        out = self.records
        if self.triplet_capacity:
            workers = min(self.triplet_capacity if spans is None else spans[5], _CONTACT_WORKERS)
            wp.launch(_write_contact_triplets, workers, [out, workers], device=self.device)
        owners = [(self.energy, "e", out.energy_count), (self.residual, "r", out.support_count)]
        if not self.lazy_force:
            owners.append((self._force, "f", out.force_count))
        for index, (owner, prefix, count) in enumerate(owners):
            owner._reduce(
                *(getattr(out, f"{prefix}_{name}") for name in ("rows", "ids", "local", "values")),
                count,
                span=None if spans is None else spans[index + 1],
            )
        self.residual._reduce_values(
            out.a_values, self.residual.capacity if spans is None else spans[2], self.magnitude
        )
        self.residual._reduce_values(
            out.g_values, self.residual.capacity if spans is None else spans[2], self.rounding_magnitude
        )
        # Force sums left for later have no flags yet.
        force = self.residual if self.lazy_force else self._force
        wp.launch(_pool_row_flags, 1, [out, self.energy.flags, self.residual.flags, force.flags], device=self.device)
        if indices is None:
            if self.contact_capacity:
                wp.launch(
                    _publish_contact_stream,
                    self.contact_capacity if spans is None else spans[4],
                    [out],
                    device=self.device,
                )
        elif self.candidate_capacity:
            wp.launch(_publish_contacts, self.candidate_capacity, [out, indices, self._selected], device=self.device)
        # A row-sum overflow is a hard error for the complete evaluation, not a
        # capacity warning or a partially usable force/B record.
        outputs = [getattr(out, name) for name in self._specs[1] if name not in ("flags", "requested")]
        for owner, _, _ in owners:
            outputs.extend((owner.result, owner.offsets))
        outputs.extend((self.magnitude, self.rounding_magnitude))
        for values in outputs:
            if values.size:
                workers = min(values.size, self.energy.BLOCK_SIZE)
                wp.launch(_clear_failed_pool, workers, [values.flatten(), out.flags, workers], device=self.device)
        wp.launch(_pack_status, 1, [self.candidates, out, self.status], device=self.device)

    def enable_matching(self):
        """Allocate the storage of ``match``."""
        self._match = wp.zeros(4, dtype=int, device=self.device)
        self._match_slots = wp.zeros(self.contact_capacity, dtype=int, device=self.device)

    def match(self, candidate_count):
        """Whether the staged candidates contribute exactly the contacts of the last evaluation, by identity.

        ``match_buffers()[0][0]`` is then 0 and the records name the staged candidates as their sources. The caller
        knows that the candidates were staged at the state of that evaluation, so a contact found in both has the same
        values. Nonzero (another set, a flag, an overflow) leaves the records to the next evaluation."""
        span = min(self.candidate_capacity, 1 << (max(1, candidate_count) - 1).bit_length()) if candidate_count else 0

        def execute():
            self._begin_match()
            self._match_batch(span)
            self._finish_match()

        self.graphs.run("contact_pool_match", (span,), (*self._validate_storage(), *self.match_buffers()), execute)

    def match_buffers(self):
        return self._match, self._match_slots

    def _begin_match(self):
        self._match.zero_()
        self._match_slots.zero_()

    def _match_batch(self, workers):
        a, out, match = self.candidates, self.records, self._match
        wp.launch(_match_batch, 1, [a, out, match], device=self.device)
        wp.launch(
            _match_contacts,
            workers,
            [a, out, self.row_count, self.force_row_count, match, self._match_slots],
            device=self.device,
        )

    def _finish_match(self):
        out, match = self.records, self._match
        wp.launch(_finish_match, 1, [out, match], device=self.device)
        for withdraw in (True, False):
            wp.launch(
                _publish_match,
                self.contact_capacity,
                [out, match, self._match_slots, withdraw],
                device=self.device,
            )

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
        for array in self._stream[1:3]:
            array.zero_()

    def append(self):
        """Validate a whole batch and append once against the shared CAS budget."""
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
            wp.launch(
                _reserve_contacts,
                b,
                [a, out, indices, self._active, self.capacity, False, self._selected, self._demands],
                device=self.device,
            )
        wp.launch(_scan_seed, self._prefix.size, [self._demands, self._prefix, out, True], device=self.device)
        array_scan(self._prefix, self._prefix)
        wp.launch(_scan_counts, 1, [self._prefix, out, False], device=self.device)
        if b:
            wp.launch(
                _write_contacts,
                b,
                [a, out, indices, self._selected, self._prefix, self.rounding_factors],
                device=self.device,
            )
            wp.launch(_contact_batch_sources, b, [out, self._selected, self._prefix, base], device=self.device)

    def finish(self, *, _ordered_identities=False):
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
            self._force.capacity,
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
                _ordered_identities,
                self.lazy_force,
            ),
            buffers,
            lambda: self._finish_stream(spans, _ordered_identities),
        )
        self._stream_started = False
        self._evaluated(spans)

    def _finish_stream(self, spans, ordered_identities):
        identities, count, _, _ = self._stream
        if ordered_identities:
            # Native chunks cover disjoint consecutive ranges of the dense or
            # sorted spatial identities. Check adjacent entries across chunk boundaries.
            wp.launch(
                _check_ordered_stream_ids,
                max(1, spans[0]),
                [identities, count, wp.uint64(self.identity_count), self.records.flags],
                device=self.device,
            )
        else:
            self._identity._reduce(
                self._zero_rows, identities, self._zero_rows, self._zero_values, count, span=spans[0]
            )
            wp.launch(_contact_stream_flags, 1, [self.records, self._identity.flags], device=self.device)
        self._finish_records(spans=spans)


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        candidates, records = _pool_types(dtype)
        wp.overload(_contact_keys, {"values": scalars})
        wp.overload(_contact_work, {"values": scalars, "work": scalars})
        wp.overload(_contact_tree, {"work": scalars})
        wp.overload(_contact_result, {"work": scalars, "result": scalars})
        wp.overload(_clear_failed_rows, {"result": scalars})
        wp.overload(_pack_status, {"candidates": candidates, "records": records})
        wp.overload(_begin_pool, {"candidates": candidates, "records": records})
        wp.overload(_validate_contacts, {"candidates": candidates, "records": records})
        wp.overload(_reserve_contacts, {"candidates": candidates, "records": records})
        wp.overload(_scan_seed, {"records": records})
        wp.overload(_scan_counts, {"records": records})
        wp.overload(_write_contacts, {"candidates": candidates, "records": records})
        wp.overload(_write_contact_triplets, {"records": records})
        wp.overload(_pool_row_flags, {"records": records})
        wp.overload(_publish_contacts, {"records": records})
        wp.overload(_begin_contact_batch, {"candidates": candidates, "records": records})
        wp.overload(_contact_batch_identities, {"candidates": candidates, "records": records})
        wp.overload(_contact_batch_sources, {"records": records})
        wp.overload(_contact_stream_flags, {"records": records})
        wp.overload(_publish_contact_stream, {"records": records})
        wp.overload(_clear_published_contacts, {"records": records})
        wp.overload(_match_batch, {"candidates": candidates, "records": records})
        wp.overload(_match_contacts, {"candidates": candidates, "records": records})
        wp.overload(_finish_match, {"records": records})
        wp.overload(_publish_match, {"records": records})
        wp.overload(_contact_finish_counts, {"records": records})
        # A failed evaluation clears every published array: counts, identities, values and frame vectors.
        vector = wp.vec3d if dtype == wp.float64 else wp.vec3f
        for values in (wp.array[wp.int32], wp.array[wp.uint64], scalars, wp.array[vector]):
            wp.overload(_clear_failed_pool, {"values": values})


_declare_overloads()
