# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable band preconditioner: block cyclic reduction against a dense oracle, shift ladder, status codes."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic.cable_preconditioner import CablePreconditioner, _assemble_rows
from newton._src.solvers.monolithic.linear import MonolithicLinearWorkspace
from newton._src.solvers.monolithic.linear_types import (
    MonolithicLinearCapacities,
    MonolithicLinearGeneration,
    MonolithicLinearLayout,
    MonolithicLinearStatus,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

LENGTHS = (37, 1, 24, 0, 51, 10, 20)
OUTSIDE = 6  # rows of a cloth actor that belong to no cable


def _layout(lengths):
    actors, materials, cursor = [], [], 0
    for source, n in enumerate(lengths):
        xyz = 3 * (n // 3)
        actors.append(("cable", cursor, n))
        materials.append(("cable", source, cursor, xyz, n - xyz))
        cursor += n
    actors.append(("cloth", cursor, OUTSIDE))
    materials.append(("cloth", 0, cursor, OUTSIDE, 0))
    return MonolithicLinearLayout(0, 0, actor_ranges=tuple(actors), material_ranges=tuple(materials))


def _synthetic(rng, lengths, *, far=(), element_only=(), shifted=None):
    """Strictly diagonally dominant cable bands in band order, split between ``band`` and a CSR.

    Each cable's global rows are its actor block; its band order is a random permutation of them.
    Dropping any symmetric pair of off-diagonal entries keeps such a matrix positive definite, so a
    contact template cannot make it indefinite. ``far`` cables get couplings 12 band rows apart,
    ``element_only`` cables keep all of their entries in ``band``, and the ``shifted`` cable's last
    pivot is pushed below zero so that shift 0 fails and a larger shift recovers it.
    """
    count = sum(lengths)
    size = count + OUTSIDE
    scale = rng.uniform(0.5, 1.5, size=size)
    spans = np.cumsum([0, *lengths])
    spans = np.column_stack([spans[:-1], spans[1:]]).astype(np.int32)
    order = np.concatenate([start + rng.permutation(end - start) for start, end in spans] or [[]]).astype(np.int32)
    inverse = np.full(size, -1, dtype=np.int32)
    inverse[order] = np.arange(count)
    matrices, band, triplets = [], np.zeros((count, 11)), {}
    template = (rng.random((count, 11)) < 0.7).astype(np.int32)
    template[:, 0] = 1
    for actor, (start, end) in enumerate(spans):
        n = end - start
        matrix = np.zeros((n, n))
        for d in range(1, 11):
            values = 0.3 * rng.normal(size=max(n - d, 0))
            matrix[np.arange(d, n), np.arange(n - d)] = values
            matrix[np.arange(n - d), np.arange(d, n)] = values
        matrix[np.diag_indices(n)] = np.abs(matrix).sum(axis=1) + rng.uniform(0.5, 1.5, size=n)
        if actor == shifted:
            k = n - 1
            pivot = np.linalg.cholesky(matrix[: k + 1, : k + 1])[k, k] ** 2
            matrix[k, k] -= pivot + 5e-4 * (matrix[k, k] - pivot)
        matrices.append(matrix)
        for i in range(n):
            for d in range(min(11, i + 1)):
                j = i - d
                element = matrix[i, j] if actor in element_only else (0.5 * matrix[i, j] if rng.random() < 0.5 else 0.0)
                band[start + i, d] = element
                rest = (matrix[i, j] - element) / (scale[order[start + i]] * scale[order[start + j]])
                if rest:
                    for part in (0.25 * rest, 0.75 * rest):
                        triplets.setdefault((order[start + i], order[start + j]), []).append(part)
                    if d:
                        triplets.setdefault((order[start + j], order[start + i]), []).append(rest)
            if actor in far and i >= 12:
                triplets.setdefault((order[start + i], order[start + i - 12]), []).append(0.3)
        if n:
            triplets.setdefault((order[start], count), []).append(0.7)  # a row outside every cable
    rows_, columns, values = [], [], []
    for (r, c), parts in sorted(triplets.items()):
        for v in parts:
            rows_.append(r)
            columns.append(c)
            values.append(v)
    offsets = np.zeros(size + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(np.bincount(np.asarray(rows_, dtype=np.int64), minlength=size))
    gauge = np.full(len(lengths), -1, dtype=np.int32)
    gauge[0] = order[spans[0, 0] + 1]
    return {
        "lengths": lengths,
        "order": order,
        "inverse": inverse,
        "spans": spans,
        "scale": scale,
        "band": band,
        "template": template,
        "offsets": offsets,
        "columns": np.asarray(columns, dtype=np.int32),
        "values": np.asarray(values),
        "gauge": gauge,
    }


def _assembled(data, masked):
    """Float64 oracle of each cable's assembled band matrix (lower part as the factor reads it)."""
    result = []
    order, inverse, scale = data["order"], data["inverse"], data["scale"]
    offsets, columns, values = data["offsets"], data["columns"], data["values"]
    for start, end in data["spans"]:
        n = end - start
        lower = np.zeros((n, n))
        for i in range(n):
            for d in range(min(11, i + 1)):
                lower[i, i - d] = data["band"][start + i, d]
            row = order[start + i]
            for slot in range(offsets[row], offsets[row + 1]):
                j = inverse[columns[slot]]
                if start <= j <= start + i and start + i - j <= 10:
                    if not masked or data["template"][start + i, start + i - j]:
                        lower[i, j - start] += values[slot] * scale[row] * scale[columns[slot]]
        result.append(lower + np.tril(lower, -1).T)
    return result


class _Run:
    """A preconditioner fed directly with synthetic assembled rows (no solver, no element operator)."""

    def __init__(self, device, dtype, data):
        self.device, self.dtype, self.data = device, dtype, data
        self.pre = CablePreconditioner(_layout(data["lengths"]), data["order"], device=device, dtype=dtype)
        self.status = wp.zeros(1, dtype=int, device=device)
        self.pre.gauge_rows.assign(data["gauge"])

    def factor(self, *, masked=False, regularization=0.0):
        pre, data, device, dtype = self.pre, self.data, self.device, self.dtype
        self.status.zero_()
        pre.band.assign(data["band"].ravel())
        pre.invalid.zero_()
        if pre.rows.size:
            wp.launch(
                _assemble_rows,
                pre.rows.size,
                [
                    wp.array(data["offsets"], dtype=int, device=device),
                    wp.array(data["columns"], dtype=int, device=device),
                    wp.array(data["values"], dtype=dtype, device=device),
                    wp.array(data["scale"], dtype=dtype, device=device),
                    pre.rows,
                    pre.inverse,
                    pre.spans,
                    pre.row_actor,
                    pre.band,
                    wp.array(data["template"].ravel(), dtype=int, device=device),
                    int(masked),
                    pre.assembled,
                    pre.invalid,
                    self.status,
                ],
                device=device,
            )
        pre._factor_blocks(dtype(regularization), dtype(0.0), self.status)
        return int(self.status.numpy()[0])

    def snapshot(self):
        pre = self.pre
        return [
            a.numpy().copy()
            for a in (pre.block_factor, pre.block_coupling, pre.block_left, pre.block_right, pre.used_shift)
        ]


def _first_shift(matrix, regularization, dtype):
    """The first preconditioner shift under which the float64 band factors, rounded to ``dtype``.

    No gauge lift is modelled: use it only for cables without a gauge row (cable 0 carries it here).
    """
    for shift in CablePreconditioner.SHIFTS:
        try:
            np.linalg.cholesky(matrix + np.diag(regularization + shift * np.abs(np.diag(matrix))))
        except np.linalg.LinAlgError:
            continue
        return float(np.float32(shift) if dtype == wp.float32 else shift)
    return None


def _gamma(levels, dtype):
    # Componentwise backward-error constant of a Cholesky whose longest accumulated sum has
    # m = 10 (2 levels + 1) + 1 products (Higham, ASNA 2nd ed., Theorem 10.3: |dA| <= gamma |L||L^T|).
    u = np.finfo(np.float32 if dtype == wp.float32 else np.float64).eps / 2
    m = 10 * (2 * levels + 1) + 1
    return m * u / (1 - m * u)


def test_factor_reproduces_the_shifted_band(test, device):
    """L L^T of every cable equals its assembled, regularized, shifted and gauge-lifted band."""
    for dtype in (wp.float32, wp.float64):
        for masked in (False, True):
            for seed in (1, 2):
                # Masked runs also carry far couplings, which the template must drop.
                far = (0, 4) if masked else ()
                data = _synthetic(np.random.default_rng(seed), LENGTHS, far=far, element_only=(2,), shifted=2)
                run = _Run(device, dtype, data)
                status = run.factor(masked=masked, regularization=2e-5)
                used = run.pre.used_shift.numpy().astype(np.float64)
                gamma = 2 * _gamma(len(run.pre.odd_jobs), dtype)
                with test.subTest(dtype=dtype.__name__, masked=masked, seed=seed):
                    test.assertEqual(status, 0)
                    # The ladder keeps the first shift that factors (1e-3 here), not any later one.
                    test.assertEqual(used[2], _first_shift(_assembled(data, masked)[2], 2e-5, dtype))
                    test.assertGreater(used[2], 0.0)
                    test.assertEqual(used[0], 0.0)
                    for actor, (matrix, lower) in enumerate(
                        zip(_assembled(data, masked), run.pre.dense_factors(), strict=True)
                    ):
                        expected = matrix.copy()
                        expected[np.diag_indices_from(expected)] += 2e-5 + used[actor] * np.abs(np.diag(matrix))
                        if actor == 0:
                            expected[1, 1] += 1.0  # gauge row: band position 1 of cable 0
                        product = lower @ lower.T
                        bound = gamma * (np.abs(lower) @ np.abs(lower).T) + np.finfo(np.float64).tiny
                        # Every entry, including those outside the band, where the expected value is zero.
                        np.testing.assert_array_less(np.abs(product - expected), bound, err_msg=f"cable {actor}")


def test_apply_solves_with_the_factor(test, device):
    """Apply returns P M^-1 P r with M = L L^T: a pinned gauge row is held at zero, every other cable row is solved.

    It leaves other rows untouched and honours ``active``. Cable 0 carries the gauge row (band position 1): its
    entry is exactly zero whatever r holds there, and the free rows solve M y = P r for some y_pin (the pinned row
    of y is discarded). Without a pin (``gauge_rows`` = -1, same factor) the whole cable solves M x = r.
    """
    for dtype in (wp.float32, wp.float64):
        data = _synthetic(np.random.default_rng(3), LENGTHS)
        run = _Run(device, dtype, data)
        test.assertEqual(run.factor(regularization=0.1), 0)
        size = len(data["inverse"])
        rhs_host = np.random.default_rng(4).normal(size=size)
        rhs = wp.array(rhs_host, dtype=dtype, device=device)
        gamma = 4 * _gamma(len(run.pre.odd_jobs), dtype)
        pinned = data["gauge"].copy()
        for pins in (pinned, np.full_like(pinned, -1)):
            run.pre.gauge_rows.assign(pins)
            result = wp.full(size, 7.0, dtype=dtype, device=device)
            run.pre.apply(rhs, result)
            x = result.numpy().astype(np.float64)
            for actor, ((start, end), lower) in enumerate(zip(data["spans"], run.pre.dense_factors(), strict=True)):
                rows = data["order"][start:end]
                y, r = x[rows].copy(), rhs_host[rows].copy()
                if pins[actor] >= 0:
                    p = int(np.flatnonzero(rows == pins[actor])[0])
                    test.assertEqual(x[pins[actor]], 0.0)
                    matrix = lower @ lower.T
                    # The discarded pinned entry of y: the pinned row of M y = P r with r_pin = 0.
                    y[p] = -(matrix[p] @ y - matrix[p, p] * y[p]) / matrix[p, p]
                    r[p] = 0.0
                residual = lower @ (lower.T @ y) - r
                bound = gamma * (np.abs(lower) @ (np.abs(lower).T @ np.abs(y)) + np.abs(r))
                np.testing.assert_array_less(np.abs(residual), bound + np.finfo(np.float64).tiny)
        run.pre.gauge_rows.assign(pinned)
        result = wp.full(size, 7.0, dtype=dtype, device=device)
        run.pre.apply(rhs, result)
        x = result.numpy().astype(np.float64)
        outside = np.setdiff1d(np.arange(size), data["order"])
        np.testing.assert_array_equal(x[outside], 7.0)
        again = wp.full(size, 7.0, dtype=dtype, device=device)
        run.pre.apply(rhs, again)
        np.testing.assert_array_equal(again.numpy(), result.numpy())
        inactive = wp.full(size, 3.0, dtype=dtype, device=device)
        run.pre.apply(rhs, inactive, active=wp.zeros(1, dtype=int, device=device))
        np.testing.assert_array_equal(inactive.numpy(), 3.0)
        if device.is_cuda:
            replay = wp.full(size, 7.0, dtype=dtype, device=device)
            with wp.ScopedCapture(device) as capture:
                run.pre.apply(rhs, replay)
            replay.fill_(7.0)
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(replay.numpy(), result.numpy())


def test_short_cable_cuda_apply(test, device):
    """Only short FP32 cables use a single launch, with the same per-row operation order."""
    for lengths, expected_single in (((320, 0, 17), True), ((321, 10), False)):
        data = _synthetic(np.random.default_rng(5), lengths)
        case = _Run(device, wp.float32, data)
        test.assertEqual(case.factor(regularization=0.1), 0)
        rhs = wp.array(np.random.default_rng(9).normal(size=len(data["inverse"])), dtype=wp.float32, device=device)
        result = wp.full(rhs.size, 7.0, dtype=wp.float32, device=device)
        with patch.object(wp, "launch", wraps=wp.launch) as launch:
            case.pre.apply(rhs, result)
        test.assertEqual(launch.call_count == 1, expected_single)
        actual = result.numpy().view(np.uint32).copy()
        workspace = case.pre.block_rhs.numpy().view(np.uint32).copy()
        result.fill_(7.0)
        case.pre.block_rhs.fill_(-5.0)
        case.pre._apply_levels(rhs, result, case.pre.active)
        np.testing.assert_array_equal(actual, result.numpy().view(np.uint32))
        np.testing.assert_array_equal(workspace, case.pre.block_rhs.numpy().view(np.uint32))


def test_short_cable_cuda_factor(test, device):
    """Compare every active and skipped shift slot to the level-by-level factorization."""
    for lengths, short in (((320, 0, 17, 1), True), ((321, 10), False)):
        data = _synthetic(np.random.default_rng(11), lengths, shifted=0)
        actual = _Run(device, wp.float32, data)
        reference = _Run(device, wp.float32, data)
        reference.pre._single_block_cables = False
        test.assertEqual(actual.factor(), reference.factor())
        test.assertGreater(actual.pre.used_shift.numpy()[0], 0.0)
        with patch.object(wp, "launch", wraps=wp.launch) as launches:
            actual.pre._factor_blocks(wp.float32(0.0), wp.float32(0.0), actual.status)
        # Each round is one kernel, then shift selection and adoption run once.
        test.assertEqual(launches.call_count == 4, short)
        reference.pre._factor_blocks(wp.float32(0.0), wp.float32(0.0), reference.status)
        for field in (
            "first_code",
            "first_pending",
            "retry_code",
            "retry_pending",
            "block_factor",
            "block_coupling",
            "block_left",
            "block_right",
            "retry_factor",
            "retry_coupling",
            "retry_left",
            "retry_right",
            "used_shift",
            "chosen",
            "step_shift_max",
        ):
            with test.subTest(lengths=lengths, field=field):
                test.assertEqual(
                    getattr(actual.pre, field).numpy().tobytes(), getattr(reference.pre, field).numpy().tobytes()
                )
        test.assertEqual(actual.status.numpy().tobytes(), reference.status.numpy().tobytes())


def test_retried_cable_matches_a_first_attempt_at_its_shift(test, device):
    """A cable factored in the retry round equals, bit for bit, a first-round factor at the shift it chose."""
    for dtype in (wp.float32, wp.float64):
        for masked in (False, True):
            data = _synthetic(np.random.default_rng(5), LENGTHS, element_only=(4,), shifted=4)
            retried = _Run(device, dtype, data)
            test.assertEqual(retried.factor(masked=masked), 0)
            shift = float(retried.pre.used_shift.numpy()[4])
            first = _Run(device, dtype, data)
            first.pre.shifts.fill_(shift)
            test.assertEqual(first.factor(masked=masked), 0)
            base, count = first.pre.block_spans.numpy()[4]
            with test.subTest(dtype=dtype.__name__, masked=masked):
                test.assertGreater(shift, 0.0)
                test.assertEqual(shift, _first_shift(_assembled(data, masked)[4], 0.0, dtype))
                test.assertEqual(float(first.pre.used_shift.numpy()[4]), shift)
                # The factor and both multipliers (the coupling scratch keeps the failed attempt).
                for index in (0, 2, 3):
                    a, b = retried.snapshot()[index], first.snapshot()[index]
                    np.testing.assert_array_equal(a[base : base + count], b[base : base + count])
                # Cables that factored at shift 0 are untouched by the retry round.
                again = _Run(device, dtype, _synthetic(np.random.default_rng(5), LENGTHS, element_only=(4,)))
                again.factor(masked=masked)
                keep = np.ones(len(retried.pre.blocks.numpy()), dtype=bool)
                keep[base : base + count] = False
                for a, b in zip(retried.snapshot()[:1], again.snapshot()[:1], strict=True):
                    np.testing.assert_array_equal(a[keep], b[keep])


def test_refactoring_forgets_the_previous_retry(test, device):
    """A second factor on the same storage equals a fresh factor, whether or not either one retried."""
    shifted = _synthetic(np.random.default_rng(5), LENGTHS, element_only=(4,), shifted=4)
    plain = _synthetic(np.random.default_rng(5), LENGTHS, element_only=(4,))
    for dtype in (wp.float32, wp.float64):
        for before, after in ((shifted, plain), (plain, shifted)):
            reused = _Run(device, dtype, before)
            test.assertEqual(reused.factor(), 0)
            reused.data = after
            test.assertEqual(reused.factor(), 0)
            fresh = _Run(device, dtype, after)
            test.assertEqual(fresh.factor(), 0)
            with test.subTest(dtype=dtype.__name__, retried_first=before is shifted):
                np.testing.assert_array_equal(reused.pre.chosen.numpy(), fresh.pre.chosen.numpy())
                for index in (0, 2, 3, 4):  # factor, both multipliers and used_shift
                    np.testing.assert_array_equal(reused.snapshot()[index], fresh.snapshot()[index])


def test_step_shift_max_tracks_the_largest_shift(test, device):
    """The step maximum is the largest chosen shift (a retry here), stays zero for an SPD band and survives a replay."""
    for dtype in (wp.float32, wp.float64):
        data = _synthetic(np.random.default_rng(5), LENGTHS, element_only=(4,), shifted=4)
        run = _Run(device, dtype, data)
        run.pre.step_shift_max.zero_()
        test.assertEqual(run.factor(), 0)
        expected = _first_shift(_assembled(data, False)[4], 0.0, dtype)
        with test.subTest(dtype=dtype.__name__):
            test.assertGreater(int(run.pre.chosen.numpy()[4]), 0)  # chosen in the retry round
            test.assertEqual(float(run.pre.used_shift.numpy().max()), expected)
            test.assertEqual(float(run.pre.step_shift_max.numpy()[0]), expected)
            if device.is_cuda:
                with wp.ScopedCapture(device) as capture:
                    run.pre._factor_blocks(dtype(0.0), dtype(0.0), run.status)
                # The replay itself must raise a cleared maximum again.
                run.pre.step_shift_max.zero_()
                wp.capture_launch(capture.graph)
                test.assertEqual(float(run.pre.step_shift_max.numpy()[0]), expected)
            plain = _Run(device, dtype, _synthetic(np.random.default_rng(5), LENGTHS, element_only=(4,)))
            plain.pre.step_shift_max.zero_()
            test.assertEqual(plain.factor(), 0)
            test.assertEqual(float(plain.pre.step_shift_max.numpy()[0]), 0.0)


def test_status_codes_of_different_cables_merge(test, device):
    """Out-of-band 1, failed pivot 12 and non-finite 16 merge as 16 > 12 > 1, deterministically per cable."""
    # Cable 4 (51 rows) has blocks 0..5: level 0 eliminates blocks 1, 3, 5, the root is block 0.
    pivot, nan = -1e6, np.nan
    cases = (
        # (cables with out-of-band entries, {(cable, band row): diagonal value}, status)
        ((0,), {(2, 0): pivot, (4, 5): nan}, 16),
        ((0,), {(2, 0): pivot}, 12),
        ((0,), {}, 1),
        ((), {(2, 0): pivot}, 12),
        ((), {(4, 5): nan}, 16),
        # Both in one cable: its assembly rejects it before the non-finite entry is factored.
        ((4,), {(4, 5): nan}, 1),
        # A pivot that fails under every shift and a non-finite entry in one level (blocks 1 and 3):
        # the level reports both, the larger code wins and the cable is not retried.
        ((), {(4, 10): pivot, (4, 30): nan}, 16),
        # The pivot fails at level 0 (block 1) on every shift, so the root's non-finite entry is
        # never factored (2826c5a0, factoring in row order, met the root's rows first and gave 16).
        ((), {(4, 10): pivot, (4, 5): nan}, 12),
    )
    for dtype in (wp.float32, wp.float64):
        # A pivot that a shift recovers and a non-finite root entry: shift 0 fails the pivot, the
        # retries at 1e-6..1e-4 fail it too, the one at 1e-3 passes it and meets the root: 16.
        data = _synthetic(np.random.default_rng(5), LENGTHS, element_only=(4,), shifted=4)
        data["band"][data["spans"][4, 0] + 5, 0] = np.nan
        for repeat in range(2):
            run = _Run(device, dtype, data)
            run.pre.used_shift.fill_(-1.0)
            with test.subTest(dtype=dtype.__name__, case="retry meets a non-finite entry", repeat=repeat):
                test.assertEqual(run.factor(), 16)
                test.assertEqual(int(run.pre.first_pending.numpy()[0, 4]), 1)
                np.testing.assert_array_equal(run.pre.retry_pending.numpy()[:4, 4], [1, 1, 1, 2])
                # The cable did not factor: no shift is recorded and no retry slot is adopted.
                test.assertEqual(float(run.pre.used_shift.numpy()[4]), -1.0)
                test.assertEqual(int(run.pre.chosen.numpy()[4]), 0)
        for far, diagonal, expected in cases:
            data = _synthetic(np.random.default_rng(6), LENGTHS, far=far)
            for (actor, row), value in diagonal.items():
                data["band"][data["spans"][actor, 0] + row, 0] = value
            for repeat in range(2):
                run = _Run(device, dtype, data)
                run.pre.used_shift.fill_(-1.0)
                status = run.factor()
                used = run.pre.used_shift.numpy()
                with test.subTest(dtype=dtype.__name__, far=far, diagonal=diagonal, repeat=repeat):
                    test.assertEqual(status, expected)
                    failed = set(far) | {actor for actor, _ in diagonal}
                    for actor in range(len(LENGTHS)):
                        # A cable records a shift only when it factored.
                        test.assertEqual(float(used[actor]) == -1.0, actor in failed, actor)


def test_launches_follow_the_levels(test, device):
    """Factor and apply launch by level, with sizes set by the blocks per level, for any number of cables.

    The factor runs shift 0 by levels, then shifts 1..5 side by side in one more round of the same
    level kernels (each launch over jobs x 5 attempts), then selects each cable's shift and adopts its
    retry; a retry never runs a cable's levels serially in one thread.
    """
    sequences = {}
    for lengths in ((41,), (41, 41, 7)):
        data = _synthetic(np.random.default_rng(7), lengths)
        run = _Run(device, wp.float64, data)
        test.assertEqual(run.factor(), 0)
        size = len(data["inverse"])
        rhs, result = (wp.zeros(size, dtype=wp.float64, device=device) for _ in range(2))
        launches = []
        original = wp.launch

        def launch(kernel, dim, *args, launches=launches, original=original, **kwargs):
            launches.append(tuple(dim) if isinstance(dim, (tuple, list)) else int(dim))
            return original(kernel, dim, *args, **kwargs)

        with patch.object(wp, "launch", launch):
            run.pre._factor_blocks(wp.float64(0.0), wp.float64(0.0), run.status)
            factor = list(launches)
            launches.clear()
            run.pre.apply(rhs, result)
        sequences[lengths] = factor, launches
    # 41 rows are 5 blocks: level 0 eliminates blocks 1, 3 (keeps 0, 2, 4), level 1 block 2
    # (keeps 0, 4), level 2 block 4; then the root.
    levels = [2, 3, 1, 2, 1, 1]
    factor = [(1, 1), (5, 1), *((n, 1) for n in levels), (1, 1)]
    factor += [(5, 1), (5, 5), *((n, 5) for n in levels), (1, 5), 1, 5]
    test.assertEqual(sequences[(41,)], (factor, [50, 2, 3, 1, 2, 1, 1, 1, 1, 1, 2, 41]))
    levels = [4, 6, 2, 4, 2, 2]
    factor = [(1, 3), (11, 1), *((n, 1) for n in levels), (3, 1)]
    factor += [(5, 3), (11, 5), *((n, 5) for n in levels), (3, 5), 3, 11]
    test.assertEqual(sequences[(41, 41, 7)], (factor, [110, 4, 6, 2, 4, 2, 2, 3, 2, 2, 4, 89]))


def _factor_status(device, matrix, order, layout):
    """Assemble ``matrix`` into a bare linear workspace and return the cable factor status."""
    rows, columns = np.nonzero(matrix)
    workspace = MonolithicLinearWorkspace(
        layout,
        MonolithicLinearCapacities(len(rows), 0, 0, 100, 102),
        wp.array([], dtype=int, device=device),
        device=device,
        cable_row_order=order,
    )
    workspace._set_fixed_triplet_pattern(
        global_rows=rows,
        global_columns=columns,
        internal_rows=np.array([], dtype=int),
        internal_columns=np.array([], dtype=int),
    )
    generation = MonolithicLinearGeneration(1, 0, 1, 1)
    assembly = workspace.begin_assembly(generation)
    assembly.global_scalar_triplets.values.assign(matrix[rows, columns].astype(np.float32))
    assert workspace.finalize_assembly(generation=generation).status == MonolithicLinearStatus.SUCCESS
    size = matrix.shape[0]
    scaling = workspace.build_scaling(wp.ones(size, dtype=float, device=device), epsilon_d=1e-12, generation=generation)
    assert scaling == MonolithicLinearStatus.SUCCESS
    return workspace.factor_actor_preconditioner(generation=generation, pivot_tolerance=0.0)


def test_out_of_band_entry_is_reported_behind_a_failed_pivot(test, device):
    """An out-of-band entry is an invalid argument even when an earlier row fails every shift.

    The serial factor stopped reading a cable at the first row whose pivot failed under every
    shift, so an out-of-band entry further down was reported as a non-positive pivot instead.
    """
    layout = MonolithicLinearLayout(0, 0, actor_ranges=(("cable", 0, 24),), material_ranges=(("cable", 0, 0, 18, 6),))
    order = np.array([[3 * i, 3 * i + 1, 3 * i + 2, 18 + i] for i in range(6)]).ravel()
    matrix = np.eye(24) * 2
    # Scaled, rows 0 and 1 form [[1, 2], [2, 1]]: the second pivot is -3 under every shift.
    matrix[order[1], order[0]] = matrix[order[0], order[1]] = 4.0
    # Permuted positions 0 and 20 of the same cable lie 20 > 10 apart.
    matrix[order[20], order[0]] = matrix[order[0], order[20]] = 0.05
    test.assertEqual(_factor_status(device, matrix, order, layout), MonolithicLinearStatus.INVALID_ARGUMENT)
    # Without the out-of-band entry the same cable is a non-positive pivot.
    matrix[order[20], order[0]] = matrix[order[0], order[20]] = 0.0
    test.assertEqual(_factor_status(device, matrix, order, layout), MonolithicLinearStatus.NON_POSITIVE_PIVOT)


class TestCablePreconditioner(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestCablePreconditioner,
    "test_short_cable_cuda_apply",
    test_short_cable_cuda_apply,
    devices=[d for d in devices if d.is_cuda],
)
add_function_test(
    TestCablePreconditioner,
    "test_short_cable_cuda_factor",
    test_short_cable_cuda_factor,
    devices=[d for d in devices if d.is_cuda],
)
for _test in (
    test_apply_solves_with_the_factor,
    test_factor_reproduces_the_shifted_band,
    test_launches_follow_the_levels,
    test_out_of_band_entry_is_reported_behind_a_failed_pivot,
    test_refactoring_forgets_the_previous_retry,
    test_retried_cable_matches_a_first_attempt_at_its_shift,
    test_status_codes_of_different_cables_merge,
    test_step_shift_max_tracks_the_largest_shift,
):
    add_function_test(TestCablePreconditioner, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main()
