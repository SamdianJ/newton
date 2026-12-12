# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""cuDSS initial guesses for explicit CUDA FP32 operators. PCG owns convergence."""

import numpy as np
import warp as wp

from .cudss import CudssError, SparseCholesky, load_cudss
from .reductions import SegmentedReduction

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=False)
def _pack_upper(
    rows: wp.array[int],
    columns: wp.array[int],
    forward: wp.array[int],
    backward: wp.array[int],
    values: wp.array[wp.float32],
    scale: wp.array[wp.float32],
    shift: wp.float32,
    packed: wp.array[wp.float32],
):
    k = wp.tid()
    row, col = rows[k], columns[k]
    a = wp.float32(0.0)
    b = wp.float32(0.0)
    if forward[k] >= 0:
        a = values[forward[k]] * scale[col] * scale[row]
    if backward[k] >= 0:
        b = values[backward[k]] * scale[row] * scale[col]
    if row == col:
        packed[k] = a + shift
    else:
        packed[k] = (a + b) * wp.float32(0.5)


@wp.kernel(enable_backward=False)
def _residual_terms(
    columns: wp.array[int],
    offsets: wp.array[int],
    values: wp.array[wp.float32],
    scale: wp.array[wp.float32],
    x: wp.array[wp.float32],
    rhs: wp.array[wp.float32],
    shift: wp.float32,
    terms: wp.array2d[wp.float32],
):
    row = wp.tid()
    product = wp.float32(0.0)
    for k in range(offsets[row], offsets[row + 1]):
        col = columns[k]
        product += values[k] * scale[col] * x[col]
    residual = scale[row] * product + shift * x[row] - rhs[row]
    if not wp.isfinite(x[row]):
        residual = wp.float32(wp.nan)
    terms[0, row] = residual * residual
    terms[1, row] = rhs[row] * rhs[row]


@wp.kernel(enable_backward=False)
def _check_finite(values: wp.array[wp.float32], invalid: wp.array[int]):
    if not wp.isfinite(values[wp.tid()]):
        wp.atomic_or(invalid, 0, 1)


def _indices(keys, query):
    index = np.searchsorted(keys, query)
    found = (index < keys.size) & (keys[np.minimum(index, keys.size - 1)] == query)
    return np.where(found, index, -1).astype(np.int32)


class SparseSeed:
    def __init__(self):
        self.library = load_cudss()
        self.factor = None
        self.binding = None
        self.shift = None
        self.pattern = None

    def _bind(self, plan, binding, offsets, columns):
        rows = np.repeat(np.arange(plan.n, dtype=np.int64), np.diff(offsets))
        keys = rows * plan.n + columns
        if not keys.size or not np.all(keys[1:] > keys[:-1]):
            return False
        upper = np.unique(
            np.concatenate(
                (
                    np.minimum(rows, columns) * plan.n + np.maximum(rows, columns),
                    np.arange(plan.n, dtype=np.int64) * (plan.n + 1),
                )
            )
        )
        if self.binding == binding:
            union = np.union1d(self.upper, upper)
            # Bound retained fill if a sequence of contacts changes the entire pattern.
            if union.size <= 2 * upper.size:
                upper = union
        row, col = upper // plan.n, upper % plan.n

        def device_int(values):
            return wp.array(values.astype(np.int32, copy=False), dtype=int, device=plan.device)

        self.forward = device_int(_indices(keys, upper))
        self.backward = device_int(_indices(keys, col * plan.n + row))
        if self.binding != binding or not np.array_equal(upper, self.upper):
            if self.factor is not None:
                self.factor.close()
            self.binding = self.factor = self.shift = None
            self.upper = upper
            self.rows, self.columns = device_int(row), device_int(col)
            self.packed = wp.empty(upper.size, dtype=wp.float32, device=plan.device)
            self.solution = wp.empty_like(plan.y)
            self.invalid = wp.zeros(1, dtype=int, device=plan.device)
            self.norm_terms = wp.empty((2, plan.n), dtype=wp.float32, device=plan.device)
            self.norm_reduction = SegmentedReduction(
                plan.n, [np.arange(plan.n)], 2, dtype=wp.float32, device=plan.device
            )
            ptr = device_int(np.r_[0, np.cumsum(np.bincount(row, minlength=plan.n))])
            self.factor = SparseCholesky(self.library, ptr, self.columns, self.packed, plan.rhs, self.solution)
            self.binding = binding
            self.analyzed = False
        self.pattern = offsets, columns
        return True

    def _prepare(self, p, shift):
        binding = (p.device, wp.get_stream(p.device).cuda_stream, p.rhs.ptr, p.n)
        offsets = p.offsets.numpy()
        columns = p.columns[: int(offsets[-1])].numpy()
        if self.binding != binding or not (
            np.array_equal(self.pattern[0], offsets) and np.array_equal(self.pattern[1], columns)
        ):
            if not self._bind(p, binding, offsets, columns):
                return False
        if self.shift == shift:
            self.factor.execute(SparseCholesky.SOLVE)
            if self.factor.valid():
                wp.launch(
                    _residual_terms,
                    p.n,
                    [p.columns, p.offsets, p.values, p.scale, self.solution, p.rhs, shift, self.norm_terms],
                    device=p.device,
                )
                rr, bb = self.norm_reduction.reduce(self.norm_terms).numpy()[0]
                if np.isfinite(rr) and np.isfinite(bb) and bb > 0 and rr <= 1.0e-4 * bb:
                    return True
            else:
                self.shift = None
        wp.launch(
            _pack_upper,
            self.packed.size,
            [self.rows, self.columns, self.forward, self.backward, p.values, p.scale, shift, self.packed],
            device=p.device,
        )
        if not self.analyzed:
            self.factor.execute(SparseCholesky.ANALYZE)
            self.analyzed = True
        self.factor.execute(SparseCholesky.FACTOR if self.shift is None else SparseCholesky.REFACTOR)
        if not self.factor.valid():
            self.shift = None
            return False
        self.shift = shift
        self.factor.execute(SparseCholesky.SOLVE)
        if not self.factor.valid():
            self.shift = None
            return False
        self.invalid.zero_()
        wp.launch(_check_finite, p.n, [self.solution, self.invalid], device=p.device)
        return not self.invalid.numpy()[0]

    def prepare(self, plan, regularization):
        if self.library is None:
            return False
        with wp.ScopedDevice(plan.device):
            try:
                usable = self._prepare(plan, np.float32(regularization))
            except CudssError:
                if self.factor is not None:
                    self.factor.close()
                self.binding = self.factor = self.shift = None
                return False
            if usable:
                wp.copy(plan.y, self.solution)
                plan.zero_guess.fill_(0)
            return usable
