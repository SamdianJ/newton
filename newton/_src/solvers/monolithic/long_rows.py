# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Products of matrix rows that hold thousands of entries.

A link that carries a tet couples its joint rows to every vertex next to the bond, and a rigid body couples to every
vertex pressed against it. One thread would add such a row entry by entry. That sets the time of the whole product,
and in FP32 the rounding of its largest partial sum enters once per entry, always the same way where the entries are
equal: the sum drifts further than the linear solve's stopping rule allows for. Here a row is added in chunks, and
every sum carries what its rounding lost.
"""

from typing import Any

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})

LONG_ROW_CHUNK = 128


@wp.func
def _lost(total: Any, term: Any, updated: Any):
    """What rounding ``updated = total + term`` left out (Knuth's two-sum)."""
    added = updated - total
    return (total - (updated - added)) + (term - added)


@wp.kernel
def _add_chunks(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    scale: wp.array[Any],
    x: wp.array[Any],
    rows: wp.array[int],
    row_chunks: wp.array[int],
    chunk_rows: wp.array[int],
    active: wp.array[int],
    partials: wp.array2d[Any],
):
    """Per chunk the sum of ``values (scale x)``, its rounding loss and the sum of magnitudes."""
    if active[0] == 0:
        return
    k = wp.tid()
    r = chunk_rows[k]
    end = offsets[rows[r] + 1]
    start = wp.min(offsets[rows[r]] + (k - row_chunks[r]) * LONG_ROW_CHUNK, end)
    if k + 1 < row_chunks[r + 1]:  # The last chunk takes whatever is left.
        end = wp.min(start + LONG_ROW_CHUNK, end)
    total = partials.dtype(0.0)
    lost = partials.dtype(0.0)
    absolute = partials.dtype(0.0)
    for n in range(start, end):
        j = columns[n]
        term = values[n] * (scale[j] * x[j])
        updated = total + term
        lost += _lost(total, term, updated)
        total = updated
        absolute += wp.abs(term)
    partials[k, 0] = total
    partials[k, 1] = lost
    partials[k, 2] = absolute


@wp.func
def long_row_sum(partials: wp.array2d[Any], first: int, end: int):
    """A row's sum over its chunks ``first`` to ``end``."""
    total = partials.dtype(0.0)
    lost = partials.dtype(0.0)
    for k in range(first, end):
        term = partials[k, 0]
        updated = total + term
        lost += _lost(total, term, updated) + partials[k, 1]
        total = updated
    return total + lost


@wp.func
def long_row_magnitude(partials: wp.array2d[Any], first: int, end: int):
    total = partials.dtype(0.0)
    for k in range(first, end):
        total += partials[k, 2]
    return total


class LongRows:
    """Chunks of chosen rows of a square matrix whose sparsity may change within its storage.

    A row has no more entries than its world has rows, and that count fixes its chunks for every pattern."""

    def __init__(self, rows, layout, *, dtype, device):
        rows = np.asarray(rows if len(rows) else np.empty(0, dtype=int))
        size = layout.scalar_dof_count
        if (
            rows.ndim != 1
            or (rows.size and rows.dtype.kind not in "iu")
            or len(np.unique(rows)) != rows.size
            or np.any((rows < 0) | (rows >= size))
        ):
            raise ValueError("long_rows must be distinct rows of the matrix")
        rows = rows.astype(np.int32)
        segments = np.asarray(layout.world_segments)
        counts = -(-np.diff(segments)[np.searchsorted(segments, rows, side="right") - 1] // LONG_ROW_CHUNK)
        flags = np.zeros(size if rows.size else 0, dtype=np.int32)
        flags[rows] = 1
        self.count = rows.size
        # ``flags`` marks the rows for the kernels that add the others; it is empty when there are none.
        self.flags, self.rows, self.row_chunks, self.chunk_rows = (
            wp.array(host.astype(np.int32), dtype=int, device=device)
            for host in (flags, rows, np.r_[0, np.cumsum(counts)], np.repeat(np.arange(rows.size), counts))
        )
        self.partials = wp.zeros((self.chunk_rows.size, 3), dtype=dtype, device=device)
        self._ones = wp.ones(flags.size, dtype=dtype, device=device)
        self._always = wp.ones(1, dtype=int, device=device)

    def buffers(self):
        return self.flags, self.rows, self.row_chunks, self.chunk_rows, self.partials, self._ones, self._always

    def signature(self):
        return tuple((a.ptr, a.shape, a.strides, a.dtype, a.device) for a in self.buffers())

    def add(self, offsets, columns, values, x, *, scale=None, active=None):
        """Add the chunks of ``values (scale x)``, unless ``active`` holds zero; ``long_row_sum`` completes a row."""
        scale = self._ones if scale is None else scale
        active = self._always if active is None else active
        arguments = [offsets, columns, values, scale, x, self.rows, self.row_chunks, self.chunk_rows, active]
        wp.launch(_add_chunks, self.chunk_rows.size, [*arguments, self.partials], device=self.partials.device)


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        names = dict.fromkeys(("values", "scale", "x"), wp.array[dtype])
        wp.overload(_add_chunks, {**names, "partials": wp.array2d[dtype]})


_declare_overloads()
