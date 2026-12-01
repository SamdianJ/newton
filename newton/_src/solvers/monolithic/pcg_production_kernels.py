# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device-masked PCG kernels; storage and host dispatch live in pcg_production."""

import functools
from typing import Any

import warp as wp

from .pcg_common import block_drift, max_block_drift, residual_converged
from .tet_rows import particle_row

wp.set_module_options({"enable_backward": False})

_RUNNING = wp.constant(-1)


# A world the solve was not asked for: terminal from the start, without an output.
_IDLE = wp.constant(-2)


_SUCCESS = wp.constant(0)


_NON_POSITIVE_CURVATURE = wp.constant(13)


_BAD_PRECONDITIONED_RESIDUAL = wp.constant(15)


_NONFINITE = wp.constant(16)


_MAX_ITERATIONS = wp.constant(17)


@wp.struct
class _Parameters:
    tolerance: float
    absolute_tolerance: wp.array[float]  # One per world.
    floors: wp.array[float]
    aliases: wp.array[int]  # Per world: its whole, articulation and tet groups.
    group_start: wp.array[int]  # First group of every world; one more entry closes the last world.
    replacement_threshold: wp.float64
    residual_norm_limits: wp.array[float]
    rounding: float


@wp.struct
class _DeviceResult:
    status: int
    enabled: int
    entered: int  # Whether the world took part in the solve: it was asked for and had not failed before it.
    scaling_status: int  # The statuses the world's scaling and factorization ended with, as the solve found
    factor_status: int  # them: the result packet reports them without a read of their own.
    pending_check: int  # Zero, or the deferred breakdown reason.
    restart: int
    recovering: int
    slots: int
    cursor: int
    conditional: int
    scheduled: int  # Whether this world's own loop condition held at the last conditional batch.
    effective_iterations: int
    true_residual_checks: int
    residual_replacements: int
    last_true_slot: int
    convergence_slot: int
    failure_slot: int
    residual_current: int
    output_valid: int
    ratios: wp.vec3
    drifts: wp.vec3


@wp.func
def _failed(s: _DeviceResult, code: int, slot: int):
    # Only controller kernels write state. Parallel kernels write their world's error.
    s.status = code
    s.enabled = 0
    s.pending_check = 0
    s.restart = 0
    s.failure_slot = slot
    s.output_valid = 0
    return s


@wp.func
def _phase_enabled(s: _DeviceResult, checkpoint: bool):
    if checkpoint:
        return s.status == _RUNNING
    return s.status == _RUNNING and s.enabled != 0


# Every world solves its own system: one state, one error word, one set of
# scalars and products per world. Row kernels act on a row by the state of the
# row's world; controller kernels run once per world. A world that has stopped
# is neither read nor written by the worlds still running.


@wp.kernel
def _initialize_state(state: wp.array[_DeviceResult], error: wp.array[int], scalars: wp.array[Any], slots: int):
    w = wp.tid()
    s = _DeviceResult()
    s.status = _RUNNING
    s.enabled = 1
    s.entered = 1
    s.slots = slots
    s.scheduled = 1
    s.last_true_slot = -1
    s.convergence_slot = -1
    s.failure_slot = -1
    s.ratios = wp.vec3(wp.nan)
    s.drifts = wp.vec3(wp.nan)
    state[w] = s
    error[w] = 0
    zero = scalars.dtype(0.0)
    scalars[3 * w] = zero  # gamma = r.T z
    scalars[3 * w + 1] = zero  # alpha
    scalars[3 * w + 2] = zero  # beta


@wp.kernel
def _enter_worlds(
    state: wp.array[_DeviceResult],
    participation: wp.array[int],
    scaling: wp.array[int],
    factor: wp.array[int],
):
    """Leave out the worlds the solve is not for and those that failed before it.

    A world whose scaling or factorization failed ends with that status, the
    scaling's first; a world that does not take part ends idle. Neither runs a
    slot nor writes an output, and the worlds that solve do not read them.
    """
    w = wp.tid()
    code = int(0)
    if participation[w] == 0:
        code = _IDLE
    elif scaling[w] != 0:
        code = scaling[w]
    elif factor[w] != 0:
        code = factor[w]
    s = state[w]
    s.scaling_status = scaling[w]
    s.factor_status = factor[w]
    if code != 0:
        s.status = code
        s.enabled = 0
        s.entered = 0
        s.slots = 0
        s.scheduled = 0
    state[w] = s


@wp.kernel
def _initialize_vectors(
    y: wp.array[Any],
    r: wp.array[Any],
    zero_guess: wp.array[int],
    state: wp.array[_DeviceResult],
    row_world: wp.array[int],
):
    i = wp.tid()
    w = row_world[i]
    # A world that does not take part keeps its rows of the solution; the others start from zero
    # unless their own last solution is kept.
    if state[w].entered != 0 and zero_guess[w] != 0:
        y[i] = y.dtype(0.0)
    r[i] = r.dtype(0.0)


@wp.kernel
def _begin_slot(state: wp.array[_DeviceResult], error: wp.array[int], slot: int):
    w = wp.tid()
    s = state[w]
    if slot < 0:
        # A conditional batch advances the cursor of the worlds whose own loop condition held when
        # the batch was entered, as that world's loop alone would; the others keep theirs.
        if s.scheduled != 0:
            s.cursor += 1
        slot = s.cursor
        state[w] = s
    if s.status != _RUNNING:
        return
    s.restart = 0
    s.recovering = 0
    if error[w] != 0:
        s = _failed(s, error[w], slot)
    state[w] = s


@wp.kernel
def _loop_condition(state: wp.array[_DeviceResult], condition: wp.array[int], limit: int):
    """Run the next conditional batch while any world is running below the slot limit."""
    more = int(0)
    for w in range(state.shape[0]):
        s = state[w]
        s.conditional = 1
        s.scheduled = int(s.status == _RUNNING and s.cursor < limit)
        if s.scheduled != 0:
            more = 1
        state[w] = s
    condition[0] = more


@wp.kernel
def _masked_scaled_csr_mv(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    scale: wp.array[Any],
    regularization: wp.array[Any],
    x: wp.array[Any],
    out: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
    checkpoint: bool,
):
    # Scalar BSR(1x1) has the same row storage as CSR. Do not read matrix
    # entries at all when disabled; merely masking y updates would waste SpMV.
    i = wp.tid()
    w = row_world[i]
    if not _phase_enabled(state[w], checkpoint):
        return
    total = out.dtype(0.0)
    for k in range(offsets[i], offsets[i + 1]):
        j = columns[k]
        total += values[k] * (scale[j] * x[j])
    value = scale[i] * total + regularization[0] * x[i]
    out[i] = value
    if not wp.isfinite(value):
        wp.atomic_max(error, w, _NONFINITE)


@wp.kernel
def _masked_q_solve(
    lower: wp.array[Any],
    blocks: wp.array[wp.vec3i],
    r: wp.array[Any],
    temporary: wp.array[Any],
    z: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
):
    block = blocks[wp.tid()]
    q_start, n, offset = block[0], block[1], block[2]
    w = row_world[q_start]
    if state[w].enabled == 0:
        return
    for i in range(n):
        value = r[q_start + i]
        for j in range(i):
            value -= lower[offset + i * n + j] * temporary[q_start + j]
        temporary[q_start + i] = value / lower[offset + i * n + i]
    for k in range(n):
        i = n - 1 - k
        value = temporary[q_start + i]
        for j in range(i + 1, n):
            value -= lower[offset + j * n + i] * z[q_start + j]
        value = value / lower[offset + i * n + i]
        z[q_start + i] = value
        if not wp.isfinite(value):
            wp.atomic_max(error, w, _NONFINITE)


@wp.kernel
def _masked_rigid_solve(
    factor: wp.array3d[Any],
    rows: wp.array2d[int],
    r: wp.array[Any],
    z: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
):
    body = wp.tid()
    w = row_world[rows[body, 0]]
    if state[w].enabled == 0:
        return
    for i in range(6):
        value = r[rows[body, i]]
        for j in range(i):
            value -= factor[body, i, j] * z[rows[body, j]]
        z[rows[body, i]] = value / factor[body, i, i]
    for k in range(6):
        i = 5 - k
        value = z[rows[body, i]]
        for j in range(i + 1, 6):
            value -= factor[body, j, i] * z[rows[body, j]]
        z[rows[body, i]] = value / factor[body, i, i]
        if not wp.isfinite(z[rows[body, i]]):
            wp.atomic_max(error, w, 16)


@wp.kernel
def _masked_x_solve(
    lower_blocks: wp.array[Any],
    x_start: int,
    x_step: wp.vec2i,
    r: wp.array[Any],
    z: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
):
    particle = wp.tid()
    base = particle_row(x_start, particle, x_step)
    w = row_world[base]
    if state[w].enabled == 0:
        return
    lower = lower_blocks[particle]
    v = wp.vector(r[base], r[base + 1], r[base + 2])
    for i in range(3):
        value = r[base + i]
        for j in range(i):
            value -= lower[i, j] * v[j]
        v[i] = value / lower[i, i]
    for k in range(3):
        i = 2 - k
        value = v[i]
        for j in range(i + 1, 3):
            value -= lower[j, i] * v[j]
        v[i] = value / lower[i, i]
    for i in range(3):
        z[base + i] = v[i]
        if not wp.isfinite(v[i]):
            wp.atomic_max(error, w, _NONFINITE)


# Fixed-order reductions: each chunk is summed sequentially by one thread, then
# chunks are combined in index order, so results do not depend on scheduling.
REDUCTION_CHUNK = 256


@wp.kernel
def _chunk_products(
    a: wp.array[Any],
    b: wp.array[Any],
    chunk_start: wp.array[int],
    chunk_end: wp.array[int],
    partials: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
):
    c = wp.tid()
    w = row_world[chunk_start[c]]
    if state[w].enabled == 0:
        return
    total = partials.dtype(0.0)
    for i in range(chunk_start[c], chunk_end[c]):
        av, bv = a[i], b[i]
        if not wp.isfinite(av) or not wp.isfinite(bv):
            wp.atomic_max(error, w, _NONFINITE)
            return
        total += av * bv
    partials[c] = total


@wp.kernel
def _sum_products(
    partials: wp.array[Any],
    segment_chunks: wp.array[int],
    products: wp.array[Any],
    state: wp.array[_DeviceResult],
):
    """Sum one world's chunks in index order."""
    w = wp.tid()
    if state[w].enabled == 0:
        return
    segment = products.dtype(0.0)
    for c in range(segment_chunks[w], segment_chunks[w + 1]):
        segment += partials[c]
    products[w] = segment


@functools.cache
def _make_products_kernel(tile_size, dtype):
    """Build the kernel that takes each world's dot product in one tile.

    ``tile_size`` must be at least the row count of a world: a world loads a
    single tile, so rows beyond it would be left out of its product. Elements
    of the tile past the end of the row read as zero.
    """

    @wp.kernel(module="unique", enable_backward=False)
    def products_kernel(
        a: wp.array2d[dtype],
        b: wp.array2d[dtype],
        products: wp.array[dtype],
        state: wp.array[_DeviceResult],
    ):
        world, lane = wp.tid()
        if state[world].enabled == 0:
            return
        # Each world loads its own row of the (worlds, rows) views, so the tile ends where the
        # world ends: no row of another world enters the product, finite or not.
        av = wp.tile_load(a[world], shape=tile_size)
        bv = wp.tile_load(b[world], shape=tile_size)
        total = dtype(0.0)
        total += wp.tile_sum(wp.tile_map(wp.mul, av, bv))[0]
        # One CTA per world overwrites that world's result: no clear launch or atomic add.
        # Nonfinite inputs propagate to the existing alpha/gamma guards.
        if lane == 0:
            products[world] = total

    return products_kernel


@wp.kernel
def _alpha_guard(
    products: wp.array[Any],
    scalars: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    params: _Parameters,
    slot: int,
):
    w = wp.tid()
    s = state[w]
    if slot < 0:
        slot = s.cursor
    if s.enabled == 0:
        return
    curvature = products[w]
    if error[w] != 0:
        s = _failed(s, error[w], slot)
    elif not wp.isfinite(curvature):
        s = _failed(s, _NONFINITE, slot)
    elif curvature < products.dtype(0.0):
        s = _failed(s, _NON_POSITIVE_CURVATURE, slot)
    elif curvature == products.dtype(0.0):
        s = _failed(s, _NON_POSITIVE_CURVATURE, slot)
    else:
        alpha = scalars[3 * w] / curvature  # gamma has already been validated.
        if not wp.isfinite(alpha):
            s = _failed(s, _NONFINITE, slot)
        else:
            scalars[3 * w + 1] = alpha
    state[w] = s


@wp.kernel
def _masked_update(
    y: wp.array[Any],
    r: wp.array[Any],
    p: wp.array[Any],
    ap: wp.array[Any],
    scalars: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
):
    i = wp.tid()
    w = row_world[i]
    if state[w].enabled == 0:
        return  # Do not use alpha=0 masking: 0*NaN is still NaN.
    alpha = scalars[3 * w + 1]
    yi = y[i] + alpha * p[i]
    ri = r[i] - alpha * ap[i]
    if not wp.isfinite(yi) or not wp.isfinite(ri):
        wp.atomic_max(error, w, _NONFINITE)
        return
    y[i] = yi
    r[i] = ri


@wp.kernel
def _finish_update(state: wp.array[_DeviceResult], error: wp.array[int], slot: int):
    w = wp.tid()
    s = state[w]
    if slot < 0:
        slot = s.cursor
    if s.enabled == 0:
        return
    # A parallel update may be partially written on error; this y is invalid
    # and will never be published to delta. No transactional promise for y.
    s.residual_current = 0
    if error[w] != 0:
        s = _failed(s, error[w], slot)
    else:
        s.effective_iterations += 1
    state[w] = s


@wp.kernel
def _gamma_and_beta_guard(
    products: wp.array[Any],
    scalars: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    params: _Parameters,
    slot: int,
):
    w = wp.tid()
    s = state[w]
    if slot < 0:
        slot = s.cursor
    if s.enabled == 0:
        return
    value = products[w]
    if error[w] != 0:
        s = _failed(s, error[w], slot)
    elif not wp.isfinite(value):
        s = _failed(s, _NONFINITE, slot)
    elif value < products.dtype(0.0):
        s = _failed(s, _BAD_PRECONDITIONED_RESIDUAL, slot)
    elif value == products.dtype(0.0):
        if s.recovering != 0:
            # Fresh nonconverged true residual, freshly preconditioned. A zero
            # dot here is not evidence of convergence (e.g. FP32 underflow).
            s = _failed(s, _BAD_PRECONDITIONED_RESIDUAL, slot)
        else:
            s.enabled = 0
            s.pending_check = _BAD_PRECONDITIONED_RESIDUAL
    else:
        beta = scalars.dtype(0.0)
        if s.restart == 0:
            beta = value / scalars[3 * w]  # Old gamma is positive and finite by invariant.
        if not wp.isfinite(beta):
            s = _failed(s, _NONFINITE, slot)
        else:
            scalars[3 * w] = value
            scalars[3 * w + 2] = beta
    state[w] = s


@wp.kernel
def _masked_direction(
    z: wp.array[Any],
    p: wp.array[Any],
    scalars: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
):
    i = wp.tid()
    w = row_world[i]
    s = state[w]
    if s.enabled == 0:
        return
    value = z[i]
    if s.restart == 0:
        value += scalars[3 * w + 2] * p[i]
    p[i] = value
    if not wp.isfinite(value):
        wp.atomic_max(error, w, _NONFINITE)


@wp.kernel
def _finish_direction(state: wp.array[_DeviceResult], error: wp.array[int], slot: int):
    w = wp.tid()
    s = state[w]
    if slot < 0:
        slot = s.cursor
    if s.enabled != 0 and error[w] != 0:
        state[w] = _failed(s, error[w], slot)


@wp.kernel
def _masked_scaled_abs_mv(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    scale: wp.array[Any],
    regularization: wp.array[Any],
    x: wp.array[Any],
    out: wp.array[Any],
    state: wp.array[_DeviceResult],
    row_world: wp.array[int],
):
    # |A| |y| at a checkpoint, whose rounding bounds the attainable residual. A
    # separate pass keeps the residual product's arithmetic unchanged.
    i = wp.tid()
    w = row_world[i]
    if not _phase_enabled(state[w], True):
        return
    total = out.dtype(0.0)
    for k in range(offsets[i], offsets[i + 1]):
        j = columns[k]
        total += wp.abs(values[k] * (scale[j] * x[j]))
    out[i] = scale[i] * total + wp.abs(regularization[0] * x[i])


@wp.kernel
def _clear_norm_work(
    maxima: wp.array[Any],
    sums: wp.array[Any],
    state: wp.array[_DeviceResult],
    group_world: wp.array[int],
    initial: bool,
):
    i = wp.tid()
    # Layout: true, gap, rhs and |A| |y| per group. RHS norms are cached.
    group_count = maxima.shape[0] / 4
    w = group_world[i % group_count]
    if state[w].status != _RUNNING:
        return
    if i < 2 * group_count or i >= 3 * group_count or initial:
        maxima[i] = maxima.dtype(0.0)
        sums[i] = sums.dtype(0.0)


@wp.kernel
def _residual_and_maxima(
    rhs: wp.array[Any],
    ay: wp.array[Any],
    magnitude: wp.array[Any],
    recursive: wp.array[Any],
    true_r: wp.array[Any],
    gap: wp.array[Any],
    maxima: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    groups: wp.array[int],
    row_world: wp.array[int],
    group_start: wp.array[int],
    initial: bool,
):
    i = wp.tid()
    w = row_world[i]
    if state[w].status != _RUNNING:
        return  # A pending checkpoint must still run even though enabled=0.
    block = groups[i]
    whole = group_start[w]  # The group of all rows of this world.
    group_count = maxima.shape[0] / 4
    value = rhs[i] - ay[i]
    difference = rhs.dtype(0.0)
    if not initial:
        difference = recursive[i] - value
    if not wp.isfinite(value) or not wp.isfinite(difference) or not wp.isfinite(rhs[i]):
        wp.atomic_max(error, w, _NONFINITE)
        return
    true_r[i] = value
    gap[i] = difference
    wp.atomic_max(maxima, whole, wp.abs(value))
    wp.atomic_max(maxima, block, wp.abs(value))
    wp.atomic_max(maxima, group_count + whole, wp.abs(difference))
    wp.atomic_max(maxima, group_count + block, wp.abs(difference))
    if initial:
        wp.atomic_max(maxima, 2 * group_count + whole, wp.abs(rhs[i]))
        wp.atomic_max(maxima, 2 * group_count + block, wp.abs(rhs[i]))
    wp.atomic_max(maxima, 3 * group_count + whole, magnitude[i])
    wp.atomic_max(maxima, 3 * group_count + block, magnitude[i])


@wp.kernel
def _chunk_norm_sums(
    rhs: wp.array[Any],
    true_r: wp.array[Any],
    gap: wp.array[Any],
    magnitude: wp.array[Any],
    maxima: wp.array[Any],
    chunk_group: wp.array[int],
    chunk_start: wp.array[int],
    chunk_end: wp.array[int],
    partials: wp.array2d[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
    group_start: wp.array[int],
    initial: bool,
):
    """Sum maxima-scaled squares of one group chunk, for its world's whole group and its own group."""
    c = wp.tid()
    w = row_world[chunk_start[c]]
    if state[w].status != _RUNNING or error[w] != 0:
        return
    group_count = maxima.shape[0] / 4
    zero = maxima.dtype(0.0)
    for k in range(2):
        part = group_start[w]
        if k == 1:
            part = chunk_group[c]
        # Fresh values: Warp loops would mutate an aliased zero in place.
        t, d, r, a = maxima.dtype(0.0), maxima.dtype(0.0), maxima.dtype(0.0), maxima.dtype(0.0)
        for i in range(chunk_start[c], chunk_end[c]):
            if maxima[part] > zero:
                v = true_r[i] / maxima[part]
                t += v * v
            if maxima[group_count + part] > zero:
                v = gap[i] / maxima[group_count + part]
                d += v * v
            if initial and maxima[2 * group_count + part] > zero:
                v = rhs[i] / maxima[2 * group_count + part]
                r += v * v
            if maxima[3 * group_count + part] > zero:
                v = magnitude[i] / maxima[3 * group_count + part]
                a += v * v
        partials[c, 4 * k] = t
        partials[c, 4 * k + 1] = d
        partials[c, 4 * k + 2] = r
        partials[c, 4 * k + 3] = a


@wp.kernel
def _group_norm_sums(
    partials: wp.array2d[Any],
    group_chunks: wp.array2d[int],
    sums: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    group_world: wp.array[int],
    group_start: wp.array[int],
    initial: bool,
):
    """Combine chunk sums in index order; a world's whole group spans every chunk of that world."""
    g = wp.tid()
    w = group_world[g]
    if state[w].status != _RUNNING or error[w] != 0:
        return
    group_count = sums.shape[0] / 4
    # group_chunks[g] is the chunk range of group g; a whole group reads the first four columns.
    column = int(4)
    if g == group_start[w]:
        column = int(0)
    t, d, r, a = sums.dtype(0.0), sums.dtype(0.0), sums.dtype(0.0), sums.dtype(0.0)
    for c in range(group_chunks[g, 0], group_chunks[g, 1]):
        t += partials[c, column]
        d += partials[c, column + 1]
        r += partials[c, column + 2]
        a += partials[c, column + 3]
    sums[g] = t
    sums[group_count + g] = d
    if initial:
        sums[2 * group_count + g] = r
    sums[3 * group_count + g] = a


@wp.kernel
def _finish_norms(
    maxima: wp.array[Any],
    sums: wp.array[Any],
    norms: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    group_world: wp.array[int],
    initial: bool,
):
    i = wp.tid()
    group_count = norms.shape[0] / 4
    w = group_world[i % group_count]
    if state[w].status != _RUNNING or error[w] != 0:
        return
    if i < 2 * group_count or i >= 3 * group_count or initial:
        value = maxima[i] * wp.sqrt(sums[i])
        norms[i] = value
        if not wp.isfinite(value):
            wp.atomic_max(error, w, _NONFINITE)


@wp.kernel
def _checkpoint_decision(
    norms: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    params: _Parameters,
    slot: int,
    initial: bool,
    final: bool,
):
    w = wp.tid()
    s = state[w]
    if slot < 0:
        slot = s.cursor
        final = slot == s.slots
    if s.status != _RUNNING:
        return
    s.true_residual_checks += 1
    if error[w] != 0:
        state[w] = _failed(s, error[w], slot)
        return
    ratios = wp.vec3(0.0)
    drifts = wp.vec3(0.0)
    valid = bool(True)
    group_count = params.floors.shape[0]
    first, last = params.group_start[w], params.group_start[w + 1]
    max_drift64 = max_block_drift(norms, group_count, params.floors, first, last)
    for k in range(first, last):
        if not wp.isfinite(norms[k] / wp.max(norms[2 * group_count + k], norms.dtype(params.floors[k]))):
            valid = False
    for k in range(3):
        group = params.aliases[3 * w + k]
        if group >= 0:
            ratios[k] = float(norms[group] / wp.max(norms[2 * group_count + group], norms.dtype(params.floors[group])))
            drift64 = block_drift(norms[group_count + group], norms[group], params.floors[group])
            drifts[k] = float(wp.min(drift64, wp.float64(3.4028234663852886e38)))
    if not valid or not wp.isfinite(max_drift64):
        state[w] = _failed(s, _NONFINITE, slot)
        return
    s.ratios = ratios
    s.drifts = drifts
    s.last_true_slot = slot
    s.residual_current = 1
    if residual_converged(
        norms,
        2 * group_count,
        params.floors,
        params.tolerance,
        params.absolute_tolerance[w],
        params.residual_norm_limits,
        3 * group_count,
        params.rounding,
        first,
        last,
    ):
        s.status = _SUCCESS
        s.enabled = 0
        s.pending_check = 0
        s.restart = 0
        s.convergence_slot = slot
    elif final:
        s.status = _MAX_ITERATIONS
        s.enabled = 0
        s.pending_check = 0
        s.restart = 0
    elif initial:
        s.enabled = 1
        s.restart = 1  # Initialization is not counted as residual replacement.
    else:
        recovering = s.pending_check != 0
        if recovering or max_drift64 >= params.replacement_threshold:
            s.enabled = 1
            s.pending_check = 0
            s.restart = 1
            s.recovering = int(recovering)
            s.residual_replacements += 1
    state[w] = s


@wp.kernel
def _replace_recursive(
    true_r: wp.array[Any],
    r: wp.array[Any],
    state: wp.array[_DeviceResult],
    row_world: wp.array[int],
):
    i = wp.tid()
    w = row_world[i]
    s = state[w]
    if s.enabled == 0 or s.restart == 0:
        return
    r[i] = true_r[i]


@wp.kernel
def _recover_candidate(
    scale: wp.array[Any],
    y: wp.array[Any],
    candidate: wp.array[Any],
    state: wp.array[_DeviceResult],
    error: wp.array[int],
    row_world: wp.array[int],
):
    i = wp.tid()
    w = row_world[i]
    if state[w].status != _SUCCESS:
        return
    value = scale[i] * y[i]
    candidate[i] = value
    if not wp.isfinite(value):
        wp.atomic_max(error, w, _NONFINITE)


@wp.kernel
def _finalize_result(state: wp.array[_DeviceResult], error: wp.array[int]):
    w = wp.tid()
    s = state[w]
    if s.status == _SUCCESS:
        if error[w] != 0:
            s = _failed(s, error[w], s.slots)
        else:
            s.output_valid = 1
    elif s.status == _RUNNING:
        # Defensive fallback. The scheduled final checkpoint should decide it.
        s.status = _MAX_ITERATIONS
        s.enabled = 0
    if s.conditional != 0:
        s.slots = s.cursor
    state[w] = s


@wp.kernel
def _publish_delta(
    candidate: wp.array[Any], delta: wp.array[Any], state: wp.array[_DeviceResult], row_world: wp.array[int]
):
    i = wp.tid()
    w = row_world[i]
    if state[w].output_valid == 0:
        return
    delta[i] = candidate[i]


@wp.kernel
def _active_mask(state: wp.array[_DeviceResult], active: wp.array[int]):
    w = wp.tid()
    active[w] = state[w].enabled


@wp.kernel
def _phase_mask(state: wp.array[_DeviceResult], checkpoint: bool, active: wp.array[int]):
    w = wp.tid()
    active[w] = int(_phase_enabled(state[w], checkpoint))
