# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare nonlinear device reductions with independent host arithmetic."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import convergence
from newton._src.solvers.monolithic import iteration_device as kernels
from newton._src.solvers.monolithic.pcg_common import LINEAR_ROUNDING_CAP, linear_rounding
from newton._src.solvers.monolithic.producers import _articulation_domain
from newton._src.solvers.monolithic.reductions import SegmentedReduction
from newton.tests.test_monolithic_material_state import scene as material_scene
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_reductions(test, device):
    """Check block norms, RHS, slope and actual displacement in both precisions."""
    rng = np.random.default_rng(104)
    for dtype, native in ((wp.float32, np.float32), (wp.float64, np.float64)):
        n = 1025
        r, reference, trial, effective = [rng.normal(size=n).astype(native) for _ in range(4)]
        scale = np.geomspace(0.01, 100, n).astype(native)
        direction = rng.normal(size=n).astype(native)
        arrays = [wp.array(v, dtype=dtype, device=device) for v in (r, reference, trial, effective)]
        ds, dd = [wp.array(v, dtype=dtype, device=device) for v in (scale, direction)]
        terms = wp.empty((5, n), dtype=dtype, device=device)
        rhs = wp.empty(n, dtype=dtype, device=device)
        tau = np.geomspace(1e-4, 1e2, n).astype(native)
        dtau = wp.array(tau, dtype=dtype, device=device)
        tolerance = 64 * np.finfo(native).eps
        for groups in (
            [np.arange(n), np.arange(3), np.arange(3, n)],
            [np.arange(n), np.arange(0, n, 2), np.arange(1, n, 2), np.empty(0, dtype=int)],
            [np.arange(n), np.arange(n), np.empty(0, dtype=int)],
        ):
            plan = SegmentedReduction(n, groups, 5, dtype=dtype, device=device)
            wp.launch(kernels.assessment_rows, n, [arrays[0], arrays[1], dtau, ds, terms, rhs], device=device)
            plan.reduce(terms, minimum=4)
            expected = [
                [
                    np.sum((scale[p] * r[p]) ** 2),
                    np.sum(r[p] ** 2),
                    np.sum((r[p] / tau[p]) ** 2),
                    np.sum((reference[p] / tau[p]) ** 2),
                    np.min(scale[p] * tau[p], initial=np.inf),
                ]
                for p in groups
            ]
            np.testing.assert_allclose(plan.result.numpy(), expected, rtol=tolerance, atol=0)
            np.testing.assert_array_equal(rhs.numpy(), -scale * r)
            wp.launch(kernels.trial_rows, n, [arrays[0], ds, dd, arrays[3], terms], device=device)
            plan.reduce(terms)
            moved = effective / scale
            expected = [
                [
                    r[p] @ effective[p],
                    np.sum(abs(r[p] * direction[p])),
                    np.sum(moved[p] ** 2),
                    np.sum(effective[p] ** 2),
                    0,
                ]
                for p in groups
            ]
            actual = plan.result.numpy()
            np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
            plan.reduce(terms)
            np.testing.assert_array_equal(plan.result.numpy(), actual)
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:
                    plan.reduce(terms)
                terms.fill_(native(2))
                wp.capture_launch(capture.graph)
                np.testing.assert_array_equal(plan.result.numpy(), [[2 * len(p)] * 5 for p in groups])
        arrays[0].fill_(native(float("nan")))
        wp.launch(kernels.assessment_rows, n, [arrays[0], arrays[1], dtau, ds, terms, rhs], device=device)
        plan.reduce(terms, minimum=4)
        test.assertTrue(np.isnan(plan.result.numpy()[0, 0]))
        dtau.fill_(native(float("nan")))
        wp.launch(kernels.assessment_rows, n, [arrays[0], arrays[1], dtau, ds, terms, rhs], device=device)
        plan.reduce(terms, minimum=4)
        test.assertTrue(np.isnan(plan.result.numpy()[0, 4]))
        test.assertEqual(plan.result.numpy()[-1, 4], np.inf)


def test_segment_storage(test, device):
    """Keep row and partial storage linear while allowing many tiny or empty groups."""
    n = 1025
    groups = [np.arange(n), *(np.array([i]) for i in range(n)), np.empty(0, dtype=int)]
    plan = SegmentedReduction(n, groups, 3, dtype=wp.float64, device=device)
    test.assertEqual(plan.rows.size, 2 * n)
    test.assertLessEqual(plan.partials.size, 3 * (2 * n // plan.CHUNK_SIZE + len(groups)))
    terms = wp.ones((3, n), dtype=wp.float64, device=device)
    result = plan.reduce(terms, minimum=2).numpy()
    np.testing.assert_array_equal(result[0], [n, n, 1])
    np.testing.assert_array_equal(result[1:-1], np.ones((n, 3)))
    np.testing.assert_array_equal(result[-1], [0, 0, np.inf])
    empty = SegmentedReduction(0, [np.empty(0, dtype=int)], 3, dtype=wp.float64, device=device)
    np.testing.assert_array_equal(
        empty.reduce(wp.zeros((3, 0), dtype=wp.float64, device=device), minimum=2).numpy(), [[0, 0, np.inf]]
    )
    for group in ([n], [-1], [0.5], [[0]]):
        with test.assertRaises(ValueError):
            SegmentedReduction(n, [group], 3, dtype=wp.float64, device=device)


class TestReductions(unittest.TestCase):
    pass


def test_layout_group_norms(test, device):
    """Measure every mixed actor group without assuming a q/x row partition."""
    for precision, dtype, native in (("fp32", wp.float32, np.float32), ("fp64", wp.float64, np.float64)):
        _, solver = material_scene(
            mechanical=True,
            rigid=True,
            tet=True,
            precision=precision,
            device=device,
            pcg_mode="production",
            use_cuda_graph=device.is_cuda,
        )
        layout = solver._layout
        values = np.arange(1, layout.scalar_dof_count + 1, dtype=native)
        vector = wp.array(values, dtype=dtype, device=device)
        expected = [np.linalg.norm(values[start : start + count]) for _, start, count in layout.groups]
        solver._rhs.assign(2 * values)
        solver._post_magnitude.assign(3 * values)
        solver._post_original.fill_(float("nan"))
        solver._post_regularization.fill_(float("nan"))
        solver._post_lambda.zero_()
        internal = wp.full(4 * len(expected), 7, dtype=dtype, device=device)
        with patch.object(solver._linear, "_masked_pcg_plan", SimpleNamespace(norms=internal), create=True):
            actual = kernels.posterior(solver, vector).copy()
            solver._linear._masked_pcg_plan.norms = wp.full(4 * len(expected), 11, dtype=dtype, device=device)
            np.testing.assert_array_equal(kernels.posterior(solver, vector)[:, 5], 11)
            if device.is_cuda:
                test.assertEqual(solver._graphs.summary()["segments"]["nonlinear_posterior_norms"]["captures"], 2)
        test.assertEqual(len(actual), len(expected))
        expected = np.array([[v, 2 * v, 3 * v, v, 0, 7] for v in expected])
        np.testing.assert_allclose(actual[:, :6], expected, rtol=32 * np.finfo(native).eps)
        # The device's check of the direction follows the norms: with no limit set, each group is held
        # to its rounding floor, which these residuals exceed.
        floor = np.minimum(native(linear_rounding(dtype)) * actual[:, 2], native(LINEAR_ROUNDING_CAP) * actual[:, 1])
        np.testing.assert_array_equal(actual[:, 7], floor)
        np.testing.assert_array_equal(actual[:, 6], floor)
        np.testing.assert_array_equal(actual[:, 8], kernels.DIRECTION_INACCURATE)
        test.assertTrue((actual[:, 0] > floor).all())


add_function_test(TestReductions, "test_layout_group_norms", test_layout_group_norms, devices=get_test_devices())


add_function_test(TestReductions, "test_reductions", test_reductions, devices=get_test_devices())
add_function_test(TestReductions, "test_segment_storage", test_segment_storage, devices=get_test_devices())


def test_domain_boundary(test, device):
    """Preserve inclusive joint and rotation rejection boundaries on device."""
    for dtype, native, matrix in ((wp.float32, np.float32, wp.mat33), (wp.float64, np.float64, wp.mat33d)):
        q = wp.zeros(2, dtype=dtype, device=device)
        qn = wp.zeros_like(q)
        ids = wp.array([0, 1], dtype=int, device=device)
        types = wp.array([1, 0], dtype=int, device=device)
        rn = wp.array(np.array([np.eye(3), np.eye(3)], dtype=native), dtype=matrix, device=device)
        rotations = wp.clone(rn)
        flag = wp.zeros(1, dtype=int, device=device)
        world = wp.zeros(2, dtype=int, device=device)
        # The two coordinates and links in separate worlds: a violation flags its own world only.
        split, flags = wp.array([0, 1], dtype=int, device=device), wp.zeros(2, dtype=int, device=device)
        for case in range(7):
            values = np.zeros(2, dtype=native)
            mats = np.array([np.eye(3), np.eye(3)], dtype=native)
            if case == 1:
                values[0] = native(np.pi / 2)
            if case == 2:
                values[1] = 100
            if case == 3:
                mats[0, 0, 0] = -1
            if case == 4:
                mats[0, 1, 1] = np.nan
            if case >= 5:
                # Link 1 leaves the rotation chart; case 6 adds the joint violation of coordinate 0.
                mats[1, 0, 0] = -1
            if case == 6:
                values[0] = native(np.pi / 2)
            q.assign(values)
            rotations.assign(mats)
            flag.zero_()
            wp.launch(
                _articulation_domain,
                2,
                [q, qn, ids, types, rotations, rn, 1, dtype(np.pi / 2), world, world, flag],
                device=device,
            )
            test.assertEqual(bool(flag.numpy()[0]), case in (1, 3, 4, 5, 6))
            flags.zero_()
            wp.launch(
                _articulation_domain,
                2,
                [q, qn, ids, types, rotations, rn, 1, dtype(np.pi / 2), split, split, flags],
                device=device,
            )
            # Coordinate 0 and link 0 belong to world 0, link 1 to world 1.
            test.assertEqual(flags.numpy().tolist(), [int(case in (1, 3, 4, 6)), int(case in (5, 6))])


def tree_sum(values, *, reverse=False):
    """Sum in the fixed order of the solver's reductions: chunks in sequence, then the chunk sums in sequence.

    ``reverse`` adds the chunk sums from the last to the first, an order the solver must not use.
    """
    native = values.dtype.type
    sums = []
    for start in range(0, len(values), SegmentedReduction.CHUNK_SIZE):
        part = native(0)
        for value in values[start : start + SegmentedReduction.CHUNK_SIZE]:
            part = native(part + value)
        sums.append(part)
    total = native(0)
    for part in reversed(sums) if reverse else sums:
        total = native(total + part)
    return total


def block_sum(values, positions):
    """Sum with chunks aligned to the batch instead of the world: an order the solver must not use.

    ``positions`` are the indices of the values in the whole batch; values in the
    same block of the batch are added first, then the block sums in sequence.
    """
    native = values.dtype.type
    total, part, block = native(0), native(0), None
    for value, position in zip(values, positions, strict=True):
        if block is not None and position // SegmentedReduction.CHUNK_SIZE != block:
            total, part = native(total + part), native(0)
        block = position // SegmentedReduction.CHUNK_SIZE
        part = native(part + value)
    return native(total + part)


def _criterion(rng, groups, native):
    """Rows with the given convergence groups and random data whose ratios are of similar size.

    Rounding magnitudes are small, so each group's tolerance is uniform in both precisions and
    the order of the additions shows in the last bits of the merit square sum.
    """
    groups = np.asarray(groups, dtype=np.int32)
    n = groups.size
    names = tuple(f"g{i}" for i in range(int(groups.max()) + 1))
    rows = convergence.RowGroups(names, np.zeros(n, dtype=np.int32), groups)
    policy = convergence.ConvergencePolicy(
        absolute=(1e-9, 1e-10), relative=(1e-6, 1e-5), noise=(32.0, 16.0), relative_fp32=(1e-4, 1e-3)
    )
    data = [
        (rng.standard_normal(n) * 10.0 ** rng.uniform(-3, -2, n)).astype(native),
        (10.0 ** rng.uniform(-3, -2, n)).astype(native),
        (rng.uniform(0.5, 2.0, n) * rng.choice([-1.0, 1.0], n) * 1e-6).astype(native),
    ]
    return rows, policy, data


def _assessed(rows, policy, data, dtype, device, **options):
    criterion = convergence.Criterion(rows, policy, dtype=dtype, device=device, **options)
    reference, magnitude, residual = (wp.array(values, dtype=dtype, device=device) for values in data)
    criterion.freeze_reference(reference)
    criterion.update(magnitude)
    criterion.assess(residual)
    return criterion


def test_merit_sum_order(test, device):
    """The merit square sum follows the fixed tree of its world's rows, whatever the device."""
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        # Row counts with a partial last chunk. One data set may give a plain left-to-right sum the
        # same bits by chance, so several are reduced and the data must tell the two apart at least once.
        separated = False
        for seed, count in ((41, 700), (42, 5003), (43, 5003), (44, 20011)):
            rows, policy, data = _criterion(np.random.default_rng(seed), np.zeros(count), native)
            criterion = _assessed(rows, policy, data, dtype, device)
            squares, total = criterion.squares.numpy(), criterion.square_sum.numpy()
            plain = native(0)
            for value in squares:
                plain = native(plain + value)
            separated |= plain.tobytes() != tree_sum(squares).tobytes()
            with test.subTest(dtype=native.__name__, seed=seed, rows=count):
                test.assertEqual(squares.dtype, native)
                # Similar sizes: the largest square is within two decades of the smallest.
                test.assertLess(squares.max() / squares.min(), 100)
                test.assertEqual(total.shape, (1,))
                test.assertEqual(total[0].tobytes(), tree_sum(squares).tobytes())
                if device.is_cuda:
                    # The same rows on the CPU give the same terms and the same sum, bit for bit.
                    host = _assessed(rows, policy, data, dtype, "cpu")
                    test.assertEqual(host.squares.numpy().tobytes(), squares.tobytes())
                    test.assertEqual(host.square_sum.numpy().tobytes(), total.tobytes())
        with test.subTest(dtype=native.__name__):
            test.assertTrue(separated)


def test_merit_sum_worlds(test, device):
    """Two worlds reduced together give each world the sum it has alone, also with interleaved rows."""
    sizes = (1300, 2517)
    count = sum(sizes)
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        for layout in ("contiguous", "interleaved"):
            # Two orders the solver must not use: chunks aligned to the batch, and the chunk sums reversed.
            # One data set may give the same bits by chance, so several are reduced and each wrong order
            # must differ from the world's own tree on at least one of them.
            separated = {"batch-aligned chunks": False, "reversed chunk sums": False}
            for seed in (47, 48, 49, 50):
                rng = np.random.default_rng(seed)
                world = np.repeat(np.arange(2), sizes).astype(np.int32)
                if layout == "interleaved":
                    world = rng.permutation(world)
                # One convergence group per world, so a world's tolerances do not depend on the other.
                rows, policy, data = _criterion(rng, world, native)
                batch = _assessed(rows, policy, data, dtype, device, row_world=world, world_count=2)
                sums, squares = batch.square_sum.numpy(), batch.squares.numpy()
                # The world that does not start at row 0.
                second = np.flatnonzero(world == 1)
                expected = tree_sum(squares[second]).tobytes()
                separated["batch-aligned chunks"] |= expected != block_sum(squares[second], second).tobytes()
                separated["reversed chunk sums"] |= expected != tree_sum(squares[second], reverse=True).tobytes()
                with test.subTest(dtype=native.__name__, layout=layout, seed=seed):
                    test.assertEqual(sums.shape, (2,))
                    for index in range(2):
                        mine = np.flatnonzero(world == index)
                        alone = convergence.RowGroups(("g",), rows.units[mine], np.zeros(mine.size, dtype=np.int32))
                        solo = _assessed(alone, policy, [values[mine] for values in data], dtype, device)
                        np.testing.assert_array_equal(solo.squares.numpy(), squares[mine])
                        test.assertEqual(sums[index].tobytes(), solo.square_sum.numpy()[0].tobytes())
                        test.assertEqual(sums[index].tobytes(), tree_sum(squares[mine]).tobytes())
                    test.assertNotEqual(sums[0], sums[1])
            with test.subTest(dtype=native.__name__, layout=layout):
                test.assertEqual(separated, dict.fromkeys(separated, True))
    rows, policy, data = _criterion(np.random.default_rng(3), np.zeros(count), np.float64)
    for options, message in (
        ({"world_count": 2}, "Missing the world of the rows of 2 worlds"),
        (
            {"row_world": np.zeros(5, dtype=np.int32)},
            rf"row_world must name a world in 0\.\.0 for each of {count} rows",
        ),
        ({"row_world": np.full(count, 1, dtype=np.int32)}, r"row_world must name a world in 0\.\.0"),
        ({"world_count": 0}, "at least one world"),
        ({"world_count": -1}, "at least one world"),
    ):
        with test.assertRaisesRegex(ValueError, message):
            convergence.Criterion(rows, policy, dtype=wp.float64, device=device, **options)


def test_domain_worlds(test, device):
    """Flag the world of the violating coordinate or link, with different world maps for the two."""
    count = 4
    # Neither map is the identity and they differ, so writing ``flags[i]`` or swapping the maps is visible.
    dof_world, link_world = [2, 0, 1, 0], [1, 1, 0, 2]
    for dtype, native, matrix in ((wp.float32, np.float32, wp.mat33), (wp.float64, np.float64, wp.mat33d)):
        qn = wp.zeros(count, dtype=dtype, device=device)
        ids = wp.array(np.arange(count), dtype=int, device=device)
        types = wp.ones(count, dtype=int, device=device)  # every coordinate is revolute
        rn = wp.array(np.array([np.eye(3)] * count, dtype=native), dtype=matrix, device=device)
        worlds = [wp.array(values, dtype=int, device=device) for values in (dof_world, link_world)]
        for kind, index in [("joint", i) for i in range(count)] + [("link", i) for i in range(count)]:
            values = np.zeros(count, dtype=native)
            mats = np.array([np.eye(3)] * count, dtype=native)
            if kind == "joint":
                values[index] = native(np.pi / 2)
            else:
                mats[index, 0, 0] = -1
            flags = wp.zeros(count, dtype=int, device=device)
            wp.launch(
                _articulation_domain,
                count,
                [
                    wp.array(values, dtype=dtype, device=device),
                    qn,
                    ids,
                    types,
                    wp.array(mats, dtype=matrix, device=device),
                    rn,
                    1,
                    dtype(np.pi / 2),
                    *worlds,
                    flags,
                ],
                device=device,
            )
            expected = np.zeros(count, dtype=np.int32)
            expected[(dof_world if kind == "joint" else link_world)[index]] = 1
            np.testing.assert_array_equal(flags.numpy(), expected, err_msg=f"{kind} {index}")


add_function_test(TestReductions, "test_domain_boundary", test_domain_boundary, devices=get_test_devices())
add_function_test(TestReductions, "test_domain_worlds", test_domain_worlds, devices=get_test_devices())
add_function_test(TestReductions, "test_merit_sum_order", test_merit_sum_order, devices=get_test_devices())
add_function_test(TestReductions, "test_merit_sum_worlds", test_merit_sum_worlds, devices=get_test_devices())

if __name__ == "__main__":
    unittest.main()
