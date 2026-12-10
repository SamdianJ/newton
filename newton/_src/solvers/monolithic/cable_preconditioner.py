# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-cable band Cholesky by block cyclic reduction; the global operator stays coupled.

Each cable's preconditioner block is a band of width 10 in vertex/edge order. Split into 10-row
blocks it is block tridiagonal. Level l eliminates every block k = 2^l, 3 * 2^l, ... of every cable
at once: ``L_o = chol(D_o)``, ``W_L = B_o^T L_o^{-T}`` and ``W_R = B_r L_o^{-T}`` for the coupling
``B_r`` of its right neighbour. Each remaining block then subtracts ``W W^T`` of its left eliminated
neighbour, then of its right one, and takes the coupling ``-W_R W_L^T`` to the block 2^(l+1) to its
left. Block 0 of each cable is factored last. This is the Cholesky factor of the matrix with its
blocks reordered by level, so the preconditioner is the same matrix in exact arithmetic as a serial
band Cholesky, with a different rounding order and O(log n) parallel depth per cable.

A cable whose first attempt (shift 0) fails a pivot is factored again with shifts 1..5 side by side
in a second round of the same level kernels; the first shift that factors is kept. The second round
always launches and returns at once for every other cable, so no host read decides it.
"""

from typing import Any

import numpy as np
import warp as wp

from .cable_operator import _band
from .cable_operator import _band_type as _record_type
from .material_batch import _DeviceRecords

# Rolled block loops and no adjoints: unrolled 10x10x10 block loops made NVRTC take minutes.
wp.set_module_options({"enable_backward": False})

#: Rows per block; the band half-width, so only neighbouring blocks couple.
BLOCK = wp.constant(10)
APPLY_THREADS = wp.constant(128)
FACTOR_THREADS = wp.constant(256)

# Per-cable factor codes (integer ``atomic_max``): only a pivot failure is retried with the next shift.
_PIVOT = wp.constant(1)
_NONFINITE = wp.constant(2)
_INVALID = wp.constant(3)
_SKIPPED = wp.constant(4)  # a retry slot of a cable whose first attempt did not fail a pivot


@wp.kernel
def _assemble_rows(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    scale: wp.array[Any],
    rows: wp.array[int],
    inverse: wp.array[int],
    spans: wp.array2d[int],
    row_actor: wp.array[int],
    band: wp.array[Any],
    template_slots: wp.array[int],
    masked: int,
    assembled: wp.array2d[Any],
    invalid: wp.array[int],
    status: wp.array[int],
):
    # One band row per thread: the element part, then the assembled matrix entries of this
    # row in CSR slot order.
    i = wp.tid()
    actor = row_actor[i]
    start = spans[actor, 0]
    row = rows[i]
    for distance in range(11):
        assembled[i, distance] = band[11 * i + distance]
    for slot in range(offsets[row], offsets[row + 1]):
        column = columns[slot]
        j = inverse[column]
        if j >= start and j <= i:
            if masked != 0:
                # Cable contact: keep only template slots, i.e. whole principal blocks of
                # each contact side; far couplings within one cable are left out. The
                # template covers the cable elements (through ``band``), shape contact on
                # an edge ({x_a, x_{a+1}, theta_e}) and each side of a cable contact; an
                # in-band entry of any other producer would be dropped silently.
                if i - j <= 10:
                    if template_slots[11 * i + i - j] != 0:
                        assembled[i, i - j] = assembled[i, i - j] + values[slot] * scale[row] * scale[column]
            elif i - j <= 10:
                assembled[i, i - j] = assembled[i, i - j] + values[slot] * scale[row] * scale[column]
            elif values[slot] != values.dtype(0.0):
                # Every row is checked, so a failed pivot elsewhere cannot hide an invalid entry.
                invalid[actor] = 1
                wp.atomic_max(status, 0, 1)
                return


# ---- block operations ---------------------------------------------------------------------------------
# Loop bounds come from the array shape at run time, which keeps the factor-side loops rolled.


@wp.func
def _block_cholesky(m: wp.array3d[Any], g: int, tolerance: Any) -> int:
    n = m.shape[1]
    for i in range(n):
        for j in range(i + 1):
            value = m[g, i, j]
            for k in range(j):
                value -= m[g, i, k] * m[g, j, k]
            if not wp.isfinite(value):
                return _NONFINITE
            if i == j:
                if value <= tolerance:
                    return _PIVOT
                m[g, i, i] = wp.sqrt(value)
            else:
                m[g, i, j] = value / m[g, j, j]
    return 0


@wp.func
def _solve_coupling_row(
    lower: wp.array3d[Any], g: int, coupling: wp.array3d[Any], gc: int, transposed: int, w: wp.array3d[Any], row: int
):
    for col in range(w.shape[1]):
        value = coupling[gc, row, col]
        if transposed != 0:
            value = coupling[gc, col, row]
        for k in range(col):
            value -= lower[g, col, k] * w[g, row, k]
        w[g, row, col] = value / lower[g, col, col]


@wp.func
def _block_solve_rows(
    lower: wp.array3d[Any], g: int, coupling: wp.array3d[Any], gc: int, transposed: int, w: wp.array3d[Any]
):
    # w[g] = C L_g^{-T}, with C = coupling[gc] or its transpose.
    for row in range(w.shape[1]):
        _solve_coupling_row(lower, g, coupling, gc, transposed, w, row)


@wp.func
def _subtract_gram_entry(d: wp.array3d[Any], g: int, w: wp.array3d[Any], gw: int, p: int, q: int):
    value = d[g, p, q]
    for k in range(d.shape[1]):
        value -= w[gw, p, k] * w[gw, q, k]
    d[g, p, q] = value


@wp.func
def _block_subtract_gram(d: wp.array3d[Any], g: int, w: wp.array3d[Any], gw: int):
    for p in range(d.shape[1]):
        for q in range(p + 1):
            _subtract_gram_entry(d, g, w, gw, p, q)


@wp.func
def _coupling_entry(
    coupling: wp.array3d[Any], g: int, right: wp.array3d[Any], left: wp.array3d[Any], go: int, p: int, q: int
):
    value = coupling.dtype(0.0)
    for k in range(coupling.shape[1]):
        value += right[go, p, k] * left[go, q, k]
    coupling[g, p, q] = -value


@wp.func
def _block_couple(coupling: wp.array3d[Any], g: int, right: wp.array3d[Any], left: wp.array3d[Any], go: int):
    # coupling[g] = -W_R[go] W_L[go]^T: block g couples to the left neighbour of go.
    for p in range(coupling.shape[1]):
        for q in range(coupling.shape[1]):
            _coupling_entry(coupling, g, right, left, go, p, q)


@wp.func
def _load_block(
    g: int,
    k: int,
    start: int,
    end: int,
    gauge_row: int,
    rows: wp.array[int],
    assembled: wp.array2d[Any],
    shift: Any,
    regularization: Any,
    d: wp.array3d[Any],
    coupling: wp.array3d[Any],
):
    # Block k of a cable: the diagonal block (shifted, regularized and gauge-lifted as the serial
    # factor did) and the coupling to block k - 1. Rows past the cable end are identity rows.
    n = d.shape[1]
    for p in range(n):
        for q in range(n):
            d[g, p, q] = d.dtype(0.0)
            coupling[g, p, q] = coupling.dtype(0.0)
        i = start + n * k + p
        if i < end:
            for q in range(p):
                d[g, p, q] = assembled[i, p - q]
            value = assembled[i, 0]
            value = value + regularization + shift * wp.abs(value)
            # Lift only a verified instantaneous null direction in the PRECONDITIONER, which
            # also holds that row at zero (``_gather``/``_scatter``). The physical matrix and
            # residual are unchanged; the delivered theta increment is projected to zero mean
            # by the common-angle constraint.
            if rows[i] == gauge_row:
                value = value + d.dtype(1.0)
            d[g, p, p] = value
            if k > 0:
                for q in range(p, n):
                    coupling[g, p, q] = assembled[i, n + p - q]
        else:
            d[g, p, p] = d.dtype(1.0)


@wp.func
def _eliminate_odd(
    o: int,
    right: int,
    d: wp.array3d[Any],
    coupling: wp.array3d[Any],
    left_w: wp.array3d[Any],
    right_w: wp.array3d[Any],
    tolerance: Any,
) -> int:
    code = _block_cholesky(d, o, tolerance)
    if code == 0:
        _block_solve_rows(d, o, coupling, o, 1, left_w)
        if right >= 0:
            _block_solve_rows(d, o, coupling, right, 0, right_w)
    return code


@wp.func
def _eliminate_even(
    e: int,
    left_odd: int,
    right_odd: int,
    d: wp.array3d[Any],
    coupling: wp.array3d[Any],
    left_w: wp.array3d[Any],
    right_w: wp.array3d[Any],
):
    if left_odd >= 0:
        _block_subtract_gram(d, e, right_w, left_odd)
    if right_odd >= 0:
        _block_subtract_gram(d, e, left_w, right_odd)
    if left_odd >= 0:
        _block_couple(coupling, e, right_w, left_w, left_odd)


# ---- factor kernels -----------------------------------------------------------------------------------
# Each kernel runs over (job, attempt). Attempt a of a launch factors block g in storage slot
# a * blocks + g with ``shifts[first + a]``: the first round is attempt 0 alone, the second round
# shifts 1..5 together, entered only by cables whose attempt 0 failed a pivot. ``code[a, actor]``
# is the cable's code as of the previous level (read by odd, root and load kernels); odd and root
# kernels raise ``pending[a, actor]``, which the even kernels read and the even job of the cable's
# block 0 copies into ``code``. No kernel reads a flag that its own launch writes.


@wp.kernel
def _begin_attempts(
    invalid: wp.array[int], first_pending: wp.array2d[int], retry: int, code: wp.array2d[int], pending: wp.array2d[int]
):
    a, actor = wp.tid()
    value = int(0)
    if retry == 0:
        if invalid[actor] != 0:
            value = _INVALID
    elif first_pending[0, actor] != _PIVOT:
        value = _SKIPPED
    code[a, actor] = value
    pending[a, actor] = value


@wp.kernel
def _load_blocks(
    blocks: wp.array2d[int],
    spans: wp.array2d[int],
    rows: wp.array[int],
    gauge_rows: wp.array[int],
    assembled: wp.array2d[Any],
    shifts: wp.array[Any],
    first: int,
    regularization: Any,
    code: wp.array2d[int],
    d: wp.array3d[Any],
    coupling: wp.array3d[Any],
):
    g, a = wp.tid()
    actor = blocks[g, 0]
    if code[a, actor] != 0:
        return
    _load_block(
        a * blocks.shape[0] + g,
        blocks[g, 1],
        spans[actor, 0],
        spans[actor, 1],
        gauge_rows[actor],
        rows,
        assembled,
        shifts[first + a],
        regularization,
        d,
        coupling,
    )


@wp.kernel
def _factor_odd(
    jobs: wp.array2d[int],
    blocks: int,
    d: wp.array3d[Any],
    coupling: wp.array3d[Any],
    left_w: wp.array3d[Any],
    right_w: wp.array3d[Any],
    tolerance: Any,
    code: wp.array2d[int],
    pending: wp.array2d[int],
):
    t, a = wp.tid()
    actor = jobs[t, 0]
    if code[a, actor] != 0:
        return
    offset = a * blocks
    right = int(-1)
    if jobs[t, 3] >= 0:
        right = jobs[t, 3] + offset
    result = _eliminate_odd(jobs[t, 1] + offset, right, d, coupling, left_w, right_w, tolerance)
    if result != 0:
        wp.atomic_max(pending, a, actor, result)


@wp.kernel
def _factor_even(
    jobs: wp.array2d[int],
    block_spans: wp.array2d[int],
    blocks: int,
    d: wp.array3d[Any],
    coupling: wp.array3d[Any],
    left_w: wp.array3d[Any],
    right_w: wp.array3d[Any],
    code: wp.array2d[int],
    pending: wp.array2d[int],
):
    t, a = wp.tid()
    actor, e = jobs[t, 0], jobs[t, 1]
    if e == block_spans[actor, 0]:
        code[a, actor] = pending[a, actor]
    if pending[a, actor] != 0:
        return
    offset = a * blocks
    left_odd = int(-1)
    right_odd = int(-1)
    if jobs[t, 2] >= 0:
        left_odd = jobs[t, 2] + offset
    if jobs[t, 3] >= 0:
        right_odd = jobs[t, 3] + offset
    _eliminate_even(e + offset, left_odd, right_odd, d, coupling, left_w, right_w)


@wp.kernel
def _factor_root(
    roots: wp.array2d[int],
    blocks: int,
    d: wp.array3d[Any],
    tolerance: Any,
    code: wp.array2d[int],
    pending: wp.array2d[int],
):
    t, a = wp.tid()
    actor = roots[t, 0]
    if code[a, actor] != 0:
        return
    result = _block_cholesky(d, a * blocks + roots[t, 1], tolerance)
    if result != 0:
        wp.atomic_max(pending, a, actor, result)


@wp.kernel
def _select_shift(
    first_pending: wp.array2d[int],
    retry_pending: wp.array2d[int],
    shifts: wp.array[Any],
    used: wp.array[Any],
    chosen: wp.array[int],
    step_max: wp.array[Any],
    status: wp.array[int],
):
    # The serial ladder's outcome: the first shift that factors, a non-finite value stops the
    # ladder, and 12 after every shift failed a pivot. FP32 sums of stiff stretch entries can leave
    # the band indefinite in a general orientation; only the PRECONDITIONER is then shifted by a
    # growing multiple of its own diagonal, and the operator PCG applies keeps the requested
    # regularization.
    actor = wp.tid()
    chosen[actor] = 0
    result = first_pending[0, actor]
    if result == 0:
        used[actor] = shifts[0]
        wp.atomic_max(step_max, 0, shifts[0])
        return
    if result == _NONFINITE:
        wp.atomic_max(status, 0, 16)
        return
    if result != _PIVOT:
        return
    for a in range(retry_pending.shape[0]):
        result = retry_pending[a, actor]
        if result == 0:
            used[actor] = shifts[a + 1]
            chosen[actor] = a + 1
            wp.atomic_max(step_max, 0, shifts[a + 1])
            return
        if result == _NONFINITE:
            wp.atomic_max(status, 0, 16)
            return
    wp.atomic_max(status, 0, 12)


@wp.kernel
def _adopt_retry(
    blocks: wp.array2d[int],
    chosen: wp.array[int],
    retry_d: wp.array3d[Any],
    retry_left: wp.array3d[Any],
    retry_right: wp.array3d[Any],
    d: wp.array3d[Any],
    left_w: wp.array3d[Any],
    right_w: wp.array3d[Any],
):
    # Copy the factor of a cable's successful retry over its failed first attempt.
    g = wp.tid()
    a = chosen[blocks[g, 0]]
    if a == 0:
        return
    source = (a - 1) * blocks.shape[0] + g
    for p in range(BLOCK):
        for q in range(BLOCK):
            d[g, p, q] = retry_d[source, p, q]
            left_w[g, p, q] = retry_left[source, p, q]
            right_w[g, p, q] = retry_right[source, p, q]


# ---- apply kernels ------------------------------------------------------------------------------------


@wp.func
def _forward(lower: wp.array3d[Any], g: int, r: wp.array2d[Any]):
    for c in range(BLOCK):
        value = r[g, c]
        for k in range(c):
            value -= lower[g, c, k] * r[g, k]
        r[g, c] = value / lower[g, c, c]


@wp.func
def _backward(lower: wp.array3d[Any], g: int, r: wp.array2d[Any]):
    for reverse in range(BLOCK):
        c = BLOCK - 1 - reverse
        value = r[g, c]
        for k in range(c + 1, BLOCK):
            value -= lower[g, k, c] * r[g, k]
        r[g, c] = value / lower[g, c, c]


@wp.func
def _subtract_row(r: wp.array2d[Any], g: int, w: wp.array3d[Any], neighbor: int, row: int):
    value = r[g, row]
    for k in range(BLOCK):
        value -= w[neighbor, row, k] * r[neighbor, k]
    r[g, row] = value


@wp.func
def _subtract_product(r: wp.array2d[Any], g: int, w: wp.array3d[Any], go: int):
    for row in range(BLOCK):
        _subtract_row(r, g, w, go, row)


@wp.func
def _subtract_transposed_row(r: wp.array2d[Any], g: int, w: wp.array3d[Any], neighbor: int, row: int):
    value = r[g, row]
    for k in range(BLOCK):
        value -= w[g, k, row] * r[neighbor, k]
    r[g, row] = value


@wp.func
def _subtract_transposed(r: wp.array2d[Any], g: int, w: wp.array3d[Any], gx: int):
    for row in range(BLOCK):
        _subtract_transposed_row(r, g, w, gx, row)


@wp.kernel
def _gather(
    slot_rows: wp.array[int],
    rows: wp.array[int],
    row_actor: wp.array[int],
    gauge_rows: wp.array[int],
    rhs: wp.array[Any],
    r: wp.array2d[Any],
    active: wp.array[int],
):
    s = wp.tid()
    if active[0] == 0:
        return
    i = slot_rows[s]
    value = r.dtype(0.0)
    # A pinned common-angle row is held at zero: P M^-1 P keeps every PCG direction in the
    # pinned subspace, where the operator is definite, so no null-mode component accumulates.
    if i >= 0 and rows[i] != gauge_rows[row_actor[i]]:
        value = rhs[rows[i]]
    r[s // BLOCK, s % BLOCK] = value


@wp.kernel
def _forward_odd(jobs: wp.array2d[int], lower: wp.array3d[Any], r: wp.array2d[Any], active: wp.array[int]):
    t = wp.tid()
    if active[0] == 0:
        return
    _forward(lower, jobs[t, 1], r)


@wp.kernel
def _forward_even(
    jobs: wp.array2d[int], left_w: wp.array3d[Any], right_w: wp.array3d[Any], r: wp.array2d[Any], active: wp.array[int]
):
    t = wp.tid()
    if active[0] == 0:
        return
    e, left_odd, right_odd = jobs[t, 1], jobs[t, 2], jobs[t, 3]
    if left_odd >= 0:
        _subtract_product(r, e, right_w, left_odd)
    if right_odd >= 0:
        _subtract_product(r, e, left_w, right_odd)


@wp.kernel
def _solve_root(roots: wp.array2d[int], lower: wp.array3d[Any], r: wp.array2d[Any], active: wp.array[int]):
    t = wp.tid()
    if active[0] == 0:
        return
    g = roots[t, 1]
    _forward(lower, g, r)
    _backward(lower, g, r)


@wp.kernel
def _backward_odd(
    jobs: wp.array2d[int],
    lower: wp.array3d[Any],
    left_w: wp.array3d[Any],
    right_w: wp.array3d[Any],
    r: wp.array2d[Any],
    active: wp.array[int],
):
    t = wp.tid()
    if active[0] == 0:
        return
    o, left, right = jobs[t, 1], jobs[t, 2], jobs[t, 3]
    _subtract_transposed(r, o, left_w, left)
    if right >= 0:
        _subtract_transposed(r, o, right_w, right)
    _backward(lower, o, r)


@wp.kernel
def _scatter(
    row_slots: wp.array[int],
    rows: wp.array[int],
    row_actor: wp.array[int],
    gauge_rows: wp.array[int],
    r: wp.array2d[Any],
    result: wp.array[Any],
    active: wp.array[int],
):
    i = wp.tid()
    if active[0] == 0:
        return
    s = row_slots[i]
    value = r[s // BLOCK, s % BLOCK]
    if rows[i] == gauge_rows[row_actor[i]]:
        value = result.dtype(0.0)
    result[rows[i]] = value


@wp.func_native("""
#ifdef __CUDA_ARCH__
    __syncthreads();
#endif
""")
def _block_barrier(): ...


@wp.func_native("""
#ifdef __CUDA_ARCH__
    // Make the lower triangle written by lane zero visible before solving its coupling rows.
    __syncwarp();
    return __shfl_sync(0xffffffffu, code, 0);
#else
    return code;
#endif
""")
def _broadcast_pivot(code: int) -> int: ...


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _factor_short_cables(
    spans: wp.array2d[int],
    block_spans: wp.array2d[int],
    rows: wp.array[int],
    gauge_rows: wp.array[int],
    assembled: wp.array2d[float],
    shifts: wp.array[float],
    first: int,
    regularization: float,
    tolerance: float,
    invalid: wp.array[int],
    first_pending: wp.array2d[int],
    code: wp.array2d[int],
    pending: wp.array2d[int],
    factor: wp.array3d[float],
    coupling: wp.array3d[float],
    left: wp.array3d[float],
    right: wp.array3d[float],
):
    # One CUDA block owns an entire cable for one shift. Cables and retry slots have disjoint storage.
    tid = wp.tid()
    lane = tid % FACTOR_THREADS
    cable = (tid // FACTOR_THREADS) % spans.shape[0]
    attempt = (tid // FACTOR_THREADS) // spans.shape[0]
    initial = int(0)
    if first == 0:
        if invalid[cable] != 0:
            initial = _INVALID
    elif first_pending[0, cable] != _PIVOT:
        initial = _SKIPPED
    if lane == 0:
        code[attempt, cable] = initial
        pending[attempt, cable] = initial
    if initial != 0:
        return

    base = attempt * (factor.shape[0] // code.shape[0]) + block_spans[cable, 0]
    count = block_spans[cable, 1]
    if lane < count:
        _load_block(
            base + lane,
            lane,
            spans[cable, 0],
            spans[cable, 1],
            gauge_rows[cable],
            rows,
            assembled,
            shifts[first + attempt],
            regularization,
            factor,
            coupling,
        )
    _block_barrier()

    stride = int(1)
    while stride < count:
        # A warp handles each odd block. Factor its pivots in their original order,
        # then solve the independent rows of the two coupling matrices.
        for block in range((lane // 32) * 2 * stride + stride, count, (FACTOR_THREADS // 32) * 2 * stride):
            g = base + block
            pivot = int(0)
            if lane % 32 == 0:
                pivot = _block_cholesky(factor, g, tolerance)
            pivot = _broadcast_pivot(pivot)
            if pivot != 0:
                if lane % 32 == 0:
                    wp.atomic_max(pending, attempt, cable, pivot)
            elif lane % 32 < BLOCK:
                _solve_coupling_row(factor, g, coupling, g, 1, left, lane % 32)
            elif lane % 32 < 2 * BLOCK and block + stride < count:
                _solve_coupling_row(factor, g, coupling, g + stride, 0, right, lane % 32 - BLOCK)
        _block_barrier()
        if pending[attempt, cable] != 0:
            if lane == 0:
                code[attempt, cable] = pending[attempt, cable]
            return

        # Independent Schur complement entries retain the left-then-right subtraction order.
        even_blocks = (count + 2 * stride - 1) // (2 * stride)
        for entry in range(lane, even_blocks * BLOCK * BLOCK, FACTOR_THREADS):
            block = (entry // (BLOCK * BLOCK)) * 2 * stride
            p, q = (entry // BLOCK) % BLOCK, entry % BLOCK
            g = base + block
            if q <= p:
                if block >= stride:
                    _subtract_gram_entry(factor, g, right, g - stride, p, q)
                if block + stride < count:
                    _subtract_gram_entry(factor, g, left, g + stride, p, q)
            if block >= stride:
                _coupling_entry(coupling, g, right, left, g - stride, p, q)
        _block_barrier()
        stride *= 2

    if lane == 0 and count > 0:
        pivot = _block_cholesky(factor, base, tolerance)
        if pivot != 0:
            wp.atomic_max(pending, attempt, cable, pivot)


@wp.kernel(enable_backward=False)
def _apply_short_cables(
    spans: wp.array2d[int],
    slot_rows: wp.array[int],
    rows: wp.array[int],
    row_actor: wp.array[int],
    gauge_rows: wp.array[int],
    rhs: wp.array[float],
    lower: wp.array3d[float],
    left: wp.array3d[float],
    right: wp.array3d[float],
    work: wp.array2d[float],
    result: wp.array[float],
    active: wp.array[int],
):
    # Launch one complete CUDA block per cable so every lane reaches each barrier.
    tid = wp.tid()
    cable, lane = tid // APPLY_THREADS, tid % APPLY_THREADS
    if active[0] == 0:
        return
    first, count = spans[cable, 0], spans[cable, 1]
    for j in range(lane, count * BLOCK, APPLY_THREADS):
        slot = first * BLOCK + j
        i = slot_rows[slot]
        value = float(0.0)
        # The pinned common-angle row is held at zero, as in _gather and _scatter.
        if i >= 0 and rows[i] != gauge_rows[row_actor[i]]:
            value = rhs[rows[i]]
        work[slot // BLOCK, slot % BLOCK] = value
    _block_barrier()

    stride = int(1)
    while stride < count:
        if lane < count and lane % (2 * stride) == stride:
            _forward(lower, first + lane, work)
        _block_barrier()
        for j in range(lane, count * BLOCK, APPLY_THREADS):
            block, row = j // BLOCK, j % BLOCK
            g = first + block
            if block % (2 * stride) == 0:
                if block >= stride:
                    _subtract_row(work, g, right, g - stride, row)
                if block + stride < count:
                    _subtract_row(work, g, left, g + stride, row)
        _block_barrier()
        stride *= 2

    if lane == 0 and count:
        _forward(lower, first, work)
        _backward(lower, first, work)
    _block_barrier()
    while stride > 1:
        stride //= 2
        for j in range(lane, count * BLOCK, APPLY_THREADS):
            block, row = j // BLOCK, j % BLOCK
            g = first + block
            if block % (2 * stride) == stride:
                _subtract_transposed_row(work, g, left, g - stride, row)
                if block + stride < count:
                    _subtract_transposed_row(work, g, right, g + stride, row)
        _block_barrier()
        if lane < count and lane % (2 * stride) == stride:
            _backward(lower, first + lane, work)
        _block_barrier()

    for j in range(lane, count * BLOCK, APPLY_THREADS):
        slot = first * BLOCK + j
        i = slot_rows[slot]
        if i >= 0:
            value = work[slot // BLOCK, slot % BLOCK]
            if rows[i] == gauge_rows[row_actor[i]]:
                value = float(0.0)
            result[rows[i]] = value


def _reduction_tables(spans):
    """Blocks, level jobs ``(cable, block, left, right)`` and row/slot maps of the band spans."""
    blocks, block_spans, roots, odd, even = [], [], [], [], []
    base = 0
    for actor, (start, end) in enumerate(spans):
        count = (end - start + BLOCK - 1) // BLOCK
        block_spans.append((base, count))
        blocks += [(actor, k) for k in range(count)]
        if count:
            roots.append((actor, base))
        stride, level = 1, 0
        while stride < count:
            if len(odd) == level:
                odd.append([])
                even.append([])
            for k in range(stride, count, 2 * stride):
                right = base + k + stride if k + stride < count else -1
                odd[level].append((actor, base + k, base + k - stride, right))
            for k in range(0, count, 2 * stride):
                left = base + k - stride if k > 0 else -1
                right = base + k + stride if k + stride < count else -1
                even[level].append((actor, base + k, left, right))
            stride *= 2
            level += 1
        base += count
    slot_rows = np.full(BLOCK * base, -1, dtype=np.int32)
    row_slots = np.zeros(spans[-1][1] if len(spans) else 0, dtype=np.int32)
    for actor, (start, end) in enumerate(spans):
        first = BLOCK * block_spans[actor][0]
        slot_rows[first : first + end - start] = np.arange(start, end)
        row_slots[start:end] = first + np.arange(end - start)
    return {
        "blocks": blocks,
        "block_spans": block_spans,
        "roots": roots,
        "odd": odd,
        "even": even,
        "slot_rows": slot_rows,
        "row_slots": row_slots,
        "count": base,
    }


class CablePreconditioner:
    """Own fixed band storage and an authenticated per-actor scalar permutation."""

    #: Preconditioner-only diagonal shifts, tried in order until the band factors.
    SHIFTS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)

    def __init__(self, layout, order, *, device, dtype=wp.float32, operator=None, contact_template=False):
        expected, spans = [], []
        count = 0
        for kind, _, start, xyz, theta in layout.material_ranges:
            if kind != "cable":
                continue
            spans.append((count, count + xyz + theta))
            expected.extend(range(start, start + xyz + theta))
            count += xyz + theta
        order = np.asarray(order)
        if order.shape != (count,) or order.dtype.kind not in "iu":
            raise ValueError("Cable preconditioning requires an integer scalar permutation")
        for start, end in spans:
            if sorted(order[start:end]) != sorted(expected[start:end]):
                raise ValueError("Cable preconditioner permutation must preserve each actor")
        inverse = np.full(layout.scalar_dof_count, -1, dtype=np.int32)
        inverse[order] = np.arange(count)
        self.device = wp.get_device(device)
        self._single_block_cables = (
            self.device.is_cuda
            and dtype == wp.float32
            and count > 0
            and all(end - start <= 32 * BLOCK for start, end in spans)
        )
        self.rows = wp.array(order, dtype=int, device=device)
        self.inverse = wp.array(inverse, dtype=int, device=device)
        self.spans = wp.array(np.asarray(spans, dtype=np.int32).reshape(-1, 2), dtype=int, device=device)
        self.gauge_rows = wp.full(len(spans), -1, dtype=int, device=device)
        self.dtype = dtype
        # Each band row's element part plus its assembled matrix entries (``band`` keeps the element part).
        self.assembled = wp.zeros((count, 11), dtype=dtype, device=device)
        self.row_actor = wp.array(
            np.concatenate([np.full(end - start, actor, dtype=np.int32) for actor, (start, end) in enumerate(spans)])
            if spans
            else np.empty(0, dtype=np.int32),
            dtype=int,
            device=device,
        )
        self.invalid = wp.zeros(max(len(spans), 1), dtype=int, device=device)
        self.active = wp.ones(1, dtype=int, device=device)
        self.shifts = wp.array(self.SHIFTS, dtype=dtype, device=device)
        self.used_shift = wp.zeros(len(spans), dtype=dtype, device=device)
        self.band = wp.zeros(11 * count, dtype=dtype, device=device)
        self._build_reduction(spans, device, dtype)
        self._operator = operator
        self._band_table = None if operator is None else self._build_band_table(operator, inverse, count, device)
        if contact_template and operator is None:
            raise ValueError("A cable contact preconditioner template requires the cable element operator")
        self.masked = int(bool(contact_template))
        self.template = (
            self._build_template(operator, inverse, count, device)
            if contact_template
            else wp.zeros(1, dtype=int, device=device)
        )
        self._records = (
            None
            if operator is None
            else _DeviceRecords(
                _record_type(dtype), self._views(), [table[0].size for table in self._band_table], device=self.device
            )
        )

    def _build_reduction(self, spans, device, dtype):
        """Allocate the block storage and the per-level job tables of the cyclic reduction."""
        tables = _reduction_tables(spans)

        def table(values, width):
            return wp.array(np.asarray(values, dtype=np.int32).reshape(-1, width), dtype=int, device=device)

        blocks = max(tables["count"], 1)
        self.blocks = table(tables["blocks"], 2)
        self.block_spans = table(tables["block_spans"], 2)
        self.roots = table(tables["roots"], 2)
        self.odd_jobs = [table(level, 4) for level in tables["odd"]]
        self.even_jobs = [table(level, 4) for level in tables["even"]]
        self.slot_rows = wp.array(tables["slot_rows"], dtype=int, device=device)
        self.row_slots = wp.array(tables["row_slots"], dtype=int, device=device)
        # Diagonal blocks (factored in place), couplings, the two eliminated-block multipliers and
        # the apply's right-hand side in block order.
        self.block_factor = wp.zeros((blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        self.block_coupling = wp.zeros((blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        self.block_left = wp.zeros((blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        self.block_right = wp.zeros((blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        self.block_rhs = wp.zeros((blocks, BLOCK), dtype=dtype, device=device)
        # The second round: shifts 1..5 side by side, entered only by cables whose first attempt
        # failed a pivot; the selected retry is copied over the first attempt's blocks.
        retries = len(self.SHIFTS) - 1
        self.retry_factor = wp.zeros((retries * blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        self.retry_coupling = wp.zeros((retries * blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        self.retry_left = wp.zeros((retries * blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        self.retry_right = wp.zeros((retries * blocks, BLOCK, BLOCK), dtype=dtype, device=device)
        cables = max(len(spans), 1)
        self.first_code = wp.zeros((1, cables), dtype=int, device=device)
        self.first_pending = wp.zeros((1, cables), dtype=int, device=device)
        self.retry_code = wp.zeros((retries, cables), dtype=int, device=device)
        self.retry_pending = wp.zeros((retries, cables), dtype=int, device=device)
        self.chosen = wp.zeros(cables, dtype=int, device=device)
        # Largest shift any factor chose since the solver last cleared it (once per step).
        self.step_shift_max = wp.zeros(1, dtype=dtype, device=device)

    def _views(self):
        return [
            (*table, cable.objective.stretch_b, cable.objective.bend_twist_b)
            for cable, table in zip(self._operator.cables, self._band_table, strict=True)
        ]

    @staticmethod
    def _build_band_table(operator, inverse, count, device):
        """Map each cable's lower band slots to its element entries, in element order."""
        tables = []
        for cable in operator.cables:
            per_slot = {}
            for kind, element, a, b, row_a, row_b in cable.entries():
                i, j = int(inverse[row_a]), int(inverse[row_b])
                if i < 0 or j < 0:
                    raise ValueError("Cable element rows lie outside the cable preconditioner")
                if j > i:
                    continue
                if i - j > 10:
                    raise ValueError("Cable element coupling exceeds the preconditioner band")
                per_slot.setdefault(11 * i + i - j, []).append((kind, element, a, b, row_a, row_b))
            slots = sorted(per_slot)
            offsets = np.zeros(len(slots) + 1, dtype=np.int32)
            offsets[1:] = np.cumsum([len(per_slot[slot]) for slot in slots])
            flat = [entry for slot in slots for entry in per_slot[slot]]
            columns = [np.asarray(c, dtype=np.int32) for c in zip(*flat, strict=True)] if flat else [[]] * 6
            arrays = [np.asarray(slots, dtype=np.int32), offsets, *columns]
            tables.append([wp.array(np.asarray(a, dtype=np.int32), dtype=int, device=device) for a in arrays])
        return tables

    @staticmethod
    def _build_template(operator, inverse, count, device):
        """Band slots a contact-enabled factor reads: the diagonal, element slots and each edge's x/theta stencil."""
        template = np.zeros(11 * count, dtype=np.int32)
        template[11 * np.arange(count)] = 1
        for cable in operator.cables:
            for rows in (cable.edge_rows_host, cable.bend_rows_host):
                for element_rows in rows:
                    slots = inverse[element_rows[element_rows >= 0]]
                    for i in slots:
                        for j in slots:
                            if j <= i and i - j <= 10:
                                template[11 * i + i - j] = 1
        return wp.array(template, dtype=int, device=device)

    def buffers(self):
        """Return every owned array for generation and graph binding."""
        arrays = (
            self.rows,
            self.inverse,
            self.spans,
            self.gauge_rows,
            self.active,
            self.shifts,
            self.used_shift,
            self.band,
            self.template,
            self.assembled,
            self.row_actor,
            self.invalid,
            self.blocks,
            self.block_spans,
            self.roots,
            *self.odd_jobs,
            *self.even_jobs,
            self.slot_rows,
            self.row_slots,
            self.block_factor,
            self.block_coupling,
            self.block_left,
            self.block_right,
            self.block_rhs,
            self.retry_factor,
            self.retry_coupling,
            self.retry_left,
            self.retry_right,
            self.first_code,
            self.first_pending,
            self.retry_code,
            self.retry_pending,
            self.chosen,
            self.step_shift_max,
        )
        if self._records is not None:
            self._records.bind(self._views())
            arrays += self._records.buffers()
        return arrays

    def signature(self):
        """Bind cached plans to owned topology and numerical storage."""
        return tuple((a.ptr, a.shape, a.strides, a.dtype, a.device) for a in self.buffers())

    def factor(self, workspace, tolerance):
        """Factor each cable principal block.

        Without cable contact every nonzero entry of the block must lie in the band. With cable contact
        only template slots are read, so each contact keeps the principal blocks of its two sides.
        """
        matrix = workspace.k_global_scalar_bsr
        self.band.zero_()
        if self._records is not None:
            records = self._records.bind(self._views())
            wp.launch(
                _band,
                self._records.jobs.size,
                [records, self._records.jobs, workspace.scale, self.band],
                device=self.device,
            )
        self.invalid.zero_()
        if self.rows.size:
            wp.launch(
                _assemble_rows,
                self.rows.size,
                [
                    matrix.offsets,
                    matrix.columns,
                    matrix.values,
                    workspace.scale,
                    self.rows,
                    self.inverse,
                    self.spans,
                    self.row_actor,
                    self.band,
                    self.template,
                    self.masked,
                    self.assembled,
                    self.invalid,
                    workspace._status,
                ],
                device=self.device,
            )
        self._factor_blocks(self.dtype(workspace._lambda), self.dtype(tolerance), workspace._status)

    def _factor_blocks(self, regularization, tolerance, status):
        """Shift 0 by levels for every cable, then shifts 1..5 together for cables whose pivot failed."""
        device, cables = self.device, self.spans.shape[0]
        self._attempts(
            regularization,
            tolerance,
            0,
            self.block_factor,
            self.block_coupling,
            self.block_left,
            self.block_right,
            self.first_code,
            self.first_pending,
        )
        self._attempts(
            regularization,
            tolerance,
            1,
            self.retry_factor,
            self.retry_coupling,
            self.retry_left,
            self.retry_right,
            self.retry_code,
            self.retry_pending,
        )
        wp.launch(
            _select_shift,
            cables,
            [
                self.first_pending,
                self.retry_pending,
                self.shifts,
                self.used_shift,
                self.chosen,
                self.step_shift_max,
                status,
            ],
            device=device,
        )
        wp.launch(
            _adopt_retry,
            self.blocks.shape[0],
            [
                self.blocks,
                self.chosen,
                self.retry_factor,
                self.retry_left,
                self.retry_right,
                self.block_factor,
                self.block_left,
                self.block_right,
            ],
            device=device,
        )

    def _attempts(self, regularization, tolerance, first, factor, coupling, left, right, code, pending):
        """One round of attempts (shift ``first`` onward, one storage slot per attempt) through the levels."""
        if self._single_block_cables:
            wp.launch(
                _factor_short_cables,
                code.shape[0] * self.block_spans.shape[0] * FACTOR_THREADS,
                [
                    self.spans,
                    self.block_spans,
                    self.rows,
                    self.gauge_rows,
                    self.assembled,
                    self.shifts,
                    first,
                    regularization,
                    tolerance,
                    self.invalid,
                    self.first_pending,
                    code,
                    pending,
                    factor,
                    coupling,
                    left,
                    right,
                ],
                device=self.device,
                block_dim=FACTOR_THREADS,
            )
            return
        device, attempts, blocks = self.device, code.shape[0], self.blocks.shape[0]
        wp.launch(
            _begin_attempts,
            (attempts, self.spans.shape[0]),
            [self.invalid, self.first_pending, first, code, pending],
            device=device,
        )
        wp.launch(
            _load_blocks,
            (blocks, attempts),
            [
                self.blocks,
                self.spans,
                self.rows,
                self.gauge_rows,
                self.assembled,
                self.shifts,
                first,
                regularization,
                code,
                factor,
                coupling,
            ],
            device=device,
        )
        for odd, even in zip(self.odd_jobs, self.even_jobs, strict=True):
            wp.launch(
                _factor_odd,
                (odd.shape[0], attempts),
                [odd, blocks, factor, coupling, left, right, tolerance, code, pending],
                device=device,
            )
            wp.launch(
                _factor_even,
                (even.shape[0], attempts),
                [even, self.block_spans, blocks, factor, coupling, left, right, code, pending],
                device=device,
            )
        wp.launch(
            _factor_root,
            (self.roots.shape[0], attempts),
            [self.roots, blocks, factor, tolerance, code, pending],
            device=device,
        )

    def apply(self, rhs, result, *, active=None):
        """Apply the cable factors to disjoint rows of an existing preconditioned vector."""
        active = self.active if active is None else active
        if self._single_block_cables:
            wp.launch(
                _apply_short_cables,
                self.block_spans.shape[0] * APPLY_THREADS,
                [
                    self.block_spans,
                    self.slot_rows,
                    self.rows,
                    self.row_actor,
                    self.gauge_rows,
                    rhs,
                    self.block_factor,
                    self.block_left,
                    self.block_right,
                    self.block_rhs,
                    result,
                    active,
                ],
                block_dim=APPLY_THREADS,
                device=self.device,
            )
            return
        self._apply_levels(rhs, result, active)

    def _apply_levels(self, rhs, result, active):
        device = self.device
        r = self.block_rhs
        wp.launch(
            _gather,
            self.slot_rows.shape[0],
            [self.slot_rows, self.rows, self.row_actor, self.gauge_rows, rhs, r, active],
            device=device,
        )
        for odd, even in zip(self.odd_jobs, self.even_jobs, strict=True):
            wp.launch(_forward_odd, odd.shape[0], [odd, self.block_factor, r, active], device=device)
            wp.launch(_forward_even, even.shape[0], [even, self.block_left, self.block_right, r, active], device=device)
        wp.launch(_solve_root, self.roots.shape[0], [self.roots, self.block_factor, r, active], device=device)
        for odd in reversed(self.odd_jobs):
            wp.launch(
                _backward_odd,
                odd.shape[0],
                [odd, self.block_factor, self.block_left, self.block_right, r, active],
                device=device,
            )
        wp.launch(
            _scatter,
            self.row_slots.shape[0],
            [self.row_slots, self.rows, self.row_actor, self.gauge_rows, r, result, active],
            device=device,
        )

    def dense_factors(self):
        """Per cable, a dense ``L`` in band order with ``L Lᵀ`` equal to the factored matrix (host; tests).

        ``L`` holds the factored diagonal blocks and the multipliers of each eliminated block; it is
        lower triangular only in the level order, not in band order.
        """
        lower = self.block_factor.numpy()
        left, right = self.block_left.numpy(), self.block_right.numpy()
        jobs = [job.numpy() for job in self.odd_jobs]
        factors = []
        for (start, end), (base, count) in zip(self.spans.numpy(), self.block_spans.numpy(), strict=True):
            size = BLOCK * count
            dense = np.zeros((size, size))
            for k in range(count):
                dense[BLOCK * k : BLOCK * k + BLOCK, BLOCK * k : BLOCK * k + BLOCK] = np.tril(lower[base + k])
            for level in jobs:
                for _, o, eliminated_left, eliminated_right in level[
                    (level[:, 1] >= base) & (level[:, 1] < base + count)
                ]:
                    columns = slice(BLOCK * (o - base), BLOCK * (o - base + 1))
                    a = eliminated_left - base
                    dense[BLOCK * a : BLOCK * a + BLOCK, columns] = left[o]
                    if eliminated_right >= 0:
                        b = eliminated_right - base
                        dense[BLOCK * b : BLOCK * b + BLOCK, columns] = right[o]
            factors.append(dense[: end - start])
        return factors


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        scalars2d = wp.array2d[dtype]
        scalars3d = wp.array3d[dtype]
        wp.overload(_assemble_rows, {"values": scalars, "scale": scalars, "band": scalars, "assembled": scalars2d})
        wp.overload(
            _load_blocks,
            {"assembled": scalars2d, "shifts": scalars, "regularization": dtype, "d": scalars3d, "coupling": scalars3d},
        )
        wp.overload(
            _factor_odd,
            {"d": scalars3d, "coupling": scalars3d, "left_w": scalars3d, "right_w": scalars3d, "tolerance": dtype},
        )
        wp.overload(_factor_even, {"d": scalars3d, "coupling": scalars3d, "left_w": scalars3d, "right_w": scalars3d})
        wp.overload(_factor_root, {"d": scalars3d, "tolerance": dtype})
        wp.overload(_select_shift, {"shifts": scalars, "used": scalars, "step_max": scalars})
        wp.overload(
            _adopt_retry,
            {
                "retry_d": scalars3d,
                "retry_left": scalars3d,
                "retry_right": scalars3d,
                "d": scalars3d,
                "left_w": scalars3d,
                "right_w": scalars3d,
            },
        )
        wp.overload(_gather, {"rhs": scalars, "r": scalars2d})
        wp.overload(_forward_odd, {"lower": scalars3d, "r": scalars2d})
        wp.overload(_forward_even, {"left_w": scalars3d, "right_w": scalars3d, "r": scalars2d})
        wp.overload(_solve_root, {"lower": scalars3d, "r": scalars2d})
        wp.overload(_backward_odd, {"lower": scalars3d, "left_w": scalars3d, "right_w": scalars3d, "r": scalars2d})
        wp.overload(_scatter, {"r": scalars2d, "result": scalars})


_declare_overloads()
