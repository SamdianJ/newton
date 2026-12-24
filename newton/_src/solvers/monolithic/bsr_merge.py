# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Merge a constant block pattern, summed in place by its owner, with the remaining scalar triplets.

A cloth's vertex pairs never change, so its tangent needs neither triplets nor a sort: the owner writes one value per
slot of a constant pattern. Only the other triplets (joints, rigid bodies, contact) are sorted by position.
"""

from typing import Any

import numpy as np
import warp as wp
from warp import sparse
from warp.utils import radix_sort_pairs

from .bsr_reduction import (
    _fixed_bsr_begin,
    _fixed_bsr_pair,
    _fixed_bsr_publish_status,
    _fixed_bsr_scan_down,
    _fixed_bsr_scan_root,
    _fixed_bsr_scan_up,
    _fixed_bsr_work,
    _lower_bound,
)
from .contact_pool import _CONTACT_WORKERS
from .linear_types import MonolithicLinearStatus
from .segment_graph import _SegmentGraphCache

wp.set_module_options({"enable_backward": False})


@wp.func
def _first_column(columns: wp.array[int], column: int, first: int, last: int):
    """The first index in ``[first, last)`` whose column is not below ``column``, else ``last``."""
    lo, hi = first, last
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if columns[mid] < column:
            lo = mid + 1
        else:
            hi = mid
    return lo


@wp.func
def _first_key(keys: wp.array[wp.uint64], key: wp.uint64, first: int, last: int):
    """The first index in ``[first, last)`` whose key is not below ``key``, else ``last``."""
    lo, hi = first, last
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    return lo


@wp.kernel
def _merge_keys(
    rows: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    count: wp.array[int],
    size: int,
    keys: wp.array[wp.uint64],
    indices: wp.array[int],
    live: wp.array[int],
    workers: int,
    status: wp.array[int],
):
    """Position keys in input order; entries past the count get the padding key, which sorts last."""
    i = wp.tid()
    n = count[0]
    span = rows.shape[0]
    if n < 0 or n > span:
        n = 0
    while i < span:
        key = wp.uint64(0) - wp.uint64(1)
        if i < n:
            if rows[i] < 0 or rows[i] >= size or columns[i] < 0 or columns[i] >= size:
                wp.atomic_max(status, 0, int(MonolithicLinearStatus.TRIPLET_INDEX_OUT_OF_RANGE))
            else:
                key = wp.uint64(rows[i]) * wp.uint64(size) + wp.uint64(columns[i])
            if not wp.isfinite(values[i]):
                wp.atomic_max(status, 0, int(MonolithicLinearStatus.NONFINITE_CONTRIBUTION))
        keys[i] = key
        indices[i] = i
        live[i] = 0
        i += workers


@wp.kernel
def _merge_seed(
    keys: wp.array[wp.uint64],
    starts: wp.array[int],
    live: wp.array[int],
    count: wp.array[int],
    status: wp.array[int],
    scan_size: wp.array[int],
    size: int,
    fixed_offsets: wp.array[int],
    fixed_columns: wp.array[int],
    places: wp.array[int],
    prefix: wp.array[int],
    workers: int,
):
    """Mark the positions outside the constant pattern; ``places`` is the slot that follows each, -1 for the rest."""
    i = wp.tid()
    # After a failure the keys may be stale.
    n = wp.where(status[0] == 0, count[0], 0)
    while i < scan_size[0]:
        value = int(0)
        if i < n:
            places[i] = -1
            if starts[i] == i and live[i] != 0:
                row = int(keys[i] / wp.uint64(size))
                column = int(keys[i] % wp.uint64(size))
                last = fixed_offsets[row + 1]
                slot = _first_column(fixed_columns, column, fixed_offsets[row], last)
                inside = False
                if slot < last:
                    inside = fixed_columns[slot] == column
                if not inside:
                    places[i] = slot
                    value = 1
        prefix[i] = value
        i += workers


@wp.kernel
def _merge_offsets(
    keys: wp.array[wp.uint64],
    prefix: wp.array[int],
    count: wp.array[int],
    status: wp.array[int],
    size: int,
    fixed_offsets: wp.array[int],
    firsts: wp.array[int],
    offsets: wp.array[int],
):
    row = wp.tid()
    firsts[row] = 0
    offsets[row] = 0
    if status[0] != 0:
        return
    first = _lower_bound(keys, wp.uint64(row) * wp.uint64(size), count[0])
    firsts[row] = first
    offsets[row] = fixed_offsets[row] + prefix[first]


@wp.kernel
def _merge_slots(
    keys: wp.array[wp.uint64],
    work: wp.array[Any],
    prefix: wp.array[int],
    firsts: wp.array[int],
    status: wp.array[int],
    size: int,
    fixed_rows: wp.array[int],
    fixed_columns: wp.array[int],
    fixed_values: wp.array[Any],
    columns: wp.array[int],
    values: wp.array[Any],
):
    """Publish each slot after the outside positions that precede it, with the triplets of its own position."""
    if status[0] != 0:
        return
    slot = wp.tid()
    row, column = fixed_rows[slot], fixed_columns[slot]
    key = wp.uint64(row) * wp.uint64(size) + wp.uint64(column)
    last = firsts[row + 1]
    first = _first_key(keys, key, firsts[row], last)
    value = fixed_values[slot]
    if first < last:
        if keys[first] == key:
            value = value + work[first]
    entry = slot + prefix[first]
    columns[entry] = column
    values[entry] = value


@wp.kernel
def _merge_outside(
    keys: wp.array[wp.uint64],
    work: wp.array[Any],
    prefix: wp.array[int],
    places: wp.array[int],
    count: wp.array[int],
    status: wp.array[int],
    size: int,
    columns: wp.array[int],
    values: wp.array[Any],
    workers: int,
):
    if status[0] != 0:
        return
    i = wp.tid()
    while i < count[0]:
        if places[i] >= 0:
            entry = places[i] + prefix[i]
            columns[entry] = int(keys[i] % wp.uint64(size))
            values[entry] = work[i]
        i += workers


class _MergedScalarBsrReduction:
    """Build the scalar matrix from a constant pattern of 3x3 blocks and a counted list of other triplets.

    ``block_rows`` and ``block_columns`` hold the first scalar row and column of every block, each pair once. The
    pattern keeps a slot for every coordinate, also where its value is zero. The owner of the blocks writes
    ``fixed_values`` before each build (``begin_assembly`` clears them): value ``(i, j)`` of block ``b`` goes to
    ``block_slots[b] + i * block_widths[b] + j``.

    The other triplets are sorted by position once. Values at one position are added in input order by the pairwise
    tree of ``_FixedScalarBsrReduction``, so equal inputs in equal order give equal bits; their producers must write
    them in a reproducible order (the contact pools sort by contact identity). A sum inside the pattern is added to
    its slot, the others become entries of their own. Zero-only positions outside the pattern are dropped.

    A failed build publishes its status and an empty matrix. Entries past the last offset are not cleared.
    """

    MAX_WORKERS = _CONTACT_WORKERS

    def __init__(self, size, capacity, block_rows, block_columns, device, *, use_cuda_graph, dtype=wp.float32):
        size, capacity = int(size), int(capacity)
        block_rows, block_columns = (np.asarray(a, dtype=np.int64).reshape(-1) for a in (block_rows, block_columns))
        if not 0 <= size <= 2**31 - 2 or not 0 <= capacity < 2**30:
            raise ValueError("Invalid merged scalar BSR size or capacity")
        if (
            block_rows.shape != block_columns.shape
            or not block_rows.size
            or min(block_rows.min(), block_columns.min()) < 0
            or max(block_rows.max(), block_columns.max()) + 3 > size
        ):
            raise ValueError("The constant pattern needs in-range 3x3 blocks")
        slots = 9 * block_rows.size
        output_capacity = min(slots + capacity, size * size)
        if output_capacity >= 2**31:
            raise ValueError("Merged scalar BSR capacity exceeds int32")
        axis = np.arange(3)
        rows = (block_rows[:, None, None] + axis[:, None] + np.zeros(3, dtype=np.int64)).reshape(-1)
        columns = (block_columns[:, None, None] + np.zeros((3, 1), dtype=np.int64) + axis).reshape(-1)
        keys = rows * size + columns
        order = np.argsort(keys, kind="stable")
        if np.any(np.diff(keys[order]) == 0):
            raise ValueError("Blocks of the constant pattern overlap")
        place = np.empty_like(order)
        place[order] = np.arange(slots)
        place = place.reshape(-1, 3, 3)
        widths = place[:, 1, 0] - place[:, 0, 0]
        if np.any(place != place[:, :1, :1] + axis[:, None] * widths[:, None, None] + axis):
            raise ValueError("The rows of a block need one slot spacing")
        offsets = np.r_[0, np.cumsum(np.bincount(rows, minlength=size))]
        self.size, self.capacity, self.slot_count, self.output_capacity = size, capacity, slots, output_capacity
        self.dtype, self.device = dtype, wp.get_device(device)
        for name, data in (
            ("fixed_offsets", offsets),
            ("fixed_rows", rows[order]),
            ("fixed_columns", columns[order]),
            ("block_slots", place[:, 0, 0]),
            ("block_widths", widths),
        ):
            setattr(self, name, wp.array(data.astype(np.int32), dtype=int, device=self.device))
        self.fixed_values = wp.zeros(slots, dtype=dtype, device=self.device)
        self.keys = wp.zeros(2 * capacity, dtype=wp.uint64, device=self.device)
        self.indices = wp.zeros(2 * capacity, dtype=int, device=self.device)
        for name in ("starts", "live", "places"):
            setattr(self, name, wp.zeros(capacity, dtype=int, device=self.device))
        self.work = wp.zeros(capacity, dtype=dtype, device=self.device)
        self.firsts = wp.zeros(size + 1, dtype=int, device=self.device)
        self.prefix = wp.zeros(1 << capacity.bit_length(), dtype=int, device=self.device)
        self.scan_size = wp.zeros(1, dtype=int, device=self.device)
        self.status = wp.zeros(1, dtype=int, device=self.device)
        self.matrix = sparse.bsr_zeros(size, size, dtype, device=self.device, nnz_capacity=output_capacity)
        # Construction also establishes Warp's fixed pinned nnz readback/event.
        self.matrix.notify_nnz_changed(nnz=output_capacity, nnz_capacity=output_capacity)
        self.graphs = _SegmentGraphCache(self.device, enabled=use_cuda_graph and self.device.is_cuda)
        self._bound = None

    def buffers(self):
        """Every owned array a captured build is bound to."""
        return (
            self.fixed_offsets,
            self.fixed_rows,
            self.fixed_columns,
            self.fixed_values,
            self.keys,
            self.indices,
            self.starts,
            self.live,
            self.places,
            self.work,
            self.firsts,
            self.prefix,
            self.scan_size,
            self.status,
            self.matrix.offsets,
            self.matrix.columns,
            self.matrix.values,
        )

    def build(self, triplets, *, layout_identity="", active_count=None):
        """Reduce the first ``triplets.count`` entries and merge them with ``fixed_values``."""
        if active_count is not None and (type(active_count) is not int or not 0 <= active_count <= self.capacity):
            raise ValueError("Invalid scalar BSR active count")
        # Power-of-two spans reuse graphs across small count changes.
        span = (
            self.capacity if active_count is None else min(self.capacity, 1 << (max(1, active_count) - 1).bit_length())
        )
        inputs = (triplets.rows, triplets.columns, triplets.values, triplets.count, triplets.status)
        bound = tuple(array.ptr for array in inputs)
        if bound != self._bound:
            shapes = (*((self.capacity, dtype) for dtype in (wp.int32, wp.int32, self.dtype)), *((1, wp.int32),) * 2)
            for array, (length, dtype) in zip(inputs, shapes, strict=True):
                if (
                    array.shape != (length,)
                    or array.dtype != dtype
                    or array.device != self.device
                    or not array.is_contiguous
                ):
                    raise ValueError("Invalid merged scalar BSR triplets")
            self._bound = bound
        # The upper bound is fixed even if a caller read the last exact nnz.
        self.matrix.nnz = self.output_capacity
        self.graphs.run(
            "merged_scalar_bsr",
            (self.size, self.capacity, span, layout_identity),
            (*self.buffers(), *inputs),
            lambda: self._build(triplets, span),
        )

    def _launch(self, kernel, dim, inputs):
        wp.launch(kernel, dim, inputs, device=self.device)

    def _build(self, triplets, n):
        matrix, count, status = self.matrix, triplets.count, self.status
        self._launch(_fixed_bsr_begin, 1, [count, triplets.status, status, self.scan_size, n])
        if n:
            self._reduce(triplets, n)
        size = min(self.prefix.size, 1 << n.bit_length())
        workers = min(size, self.MAX_WORKERS)
        self._launch(
            _merge_seed,
            workers,
            [
                self.keys,
                self.starts,
                self.live,
                count,
                status,
                self.scan_size,
                self.size,
                self.fixed_offsets,
                self.fixed_columns,
                self.places,
                self.prefix,
                workers,
            ],
        )
        self._scan(size)
        self._launch(
            _merge_offsets,
            self.size + 1,
            [self.keys, self.prefix, count, status, self.size, self.fixed_offsets, self.firsts, matrix.offsets],
        )
        self._launch(
            _merge_slots,
            self.slot_count,
            [
                self.keys,
                self.work,
                self.prefix,
                self.firsts,
                status,
                self.size,
                self.fixed_rows,
                self.fixed_columns,
                self.fixed_values,
                matrix.columns,
                matrix.values,
            ],
        )
        if n:
            workers = min(n, self.MAX_WORKERS)
            self._launch(
                _merge_outside,
                workers,
                [
                    self.keys,
                    self.work,
                    self.prefix,
                    self.places,
                    count,
                    status,
                    self.size,
                    matrix.columns,
                    matrix.values,
                    workers,
                ],
            )
        self._launch(_fixed_bsr_publish_status, 1, [status, triplets.status])
        matrix.notify_nnz_changed(nnz=self.output_capacity, nnz_capacity=self.output_capacity)

    def _reduce(self, triplets, n):
        """Sort the triplets by position and leave each position's sum at its first entry."""
        count, workers = triplets.count, min(n, self.MAX_WORKERS)
        self._launch(
            _merge_keys,
            workers,
            [
                triplets.rows[:n],
                triplets.columns,
                triplets.values,
                count,
                self.size,
                self.keys,
                self.indices,
                self.live,
                workers,
                self.status,
            ],
        )
        # The sort is stable: entries of one position keep their input order.
        radix_sort_pairs(self.keys, self.indices, n, end_bit=max(1, (self.size * self.size).bit_length()))
        self._launch(
            _fixed_bsr_work,
            workers,
            [self.keys, self.indices, triplets.values, self.starts, self.work, self.live, count, workers],
        )
        stride = 1
        while stride < n:
            self._launch(
                _fixed_bsr_pair, workers, [self.keys, self.starts, self.work, count, stride, workers, self.status]
            )
            stride *= 2

    def _scan(self, size):
        """Exclusive prefix sum of the first ``scan_size`` entries, at most ``size``."""
        distance = 1
        while distance < size:
            workers = min(size // (2 * distance), self.MAX_WORKERS)
            self._launch(_fixed_bsr_scan_up, workers, [self.prefix, self.scan_size, 0, distance, workers])
            distance *= 2
        self._launch(_fixed_bsr_scan_root, 1, [self.prefix, self.scan_size, 0])
        distance //= 2
        while distance:
            workers = min(size // (2 * distance), self.MAX_WORKERS)
            self._launch(_fixed_bsr_scan_down, workers, [self.prefix, self.scan_size, 0, distance, workers])
            distance //= 2


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        wp.overload(_merge_keys, {"values": scalars})
        wp.overload(_merge_slots, {"work": scalars, "fixed_values": scalars, "values": scalars})
        wp.overload(_merge_outside, {"work": scalars, "values": scalars})


_declare_overloads()
