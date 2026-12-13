# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""``state_checks.Checks``: values come back exactly in their own dtypes, one read per batch, judged in the order
added; the first failing judgement reports, also when an error is raised later inside the batch."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic.state_checks import Checks
from newton.tests.unittest_utils import add_function_test, get_test_devices


class Reads:
    """Blocking reads of device arrays: ``numpy()`` of a device array, or a copy from a CUDA array into host memory."""

    def __init__(self, device):
        self.device, self.count, self.reading = device, 0, False

    def __enter__(self):
        numpy_original, copy_original, reads = wp.array.numpy, wp.copy, self

        def numpy(array, *args, **kwargs):
            if array.device == reads.device and not reads.reading:
                reads.count += 1
            reading, reads.reading = reads.reading, True
            try:
                return numpy_original(array, *args, **kwargs)
            finally:
                reads.reading = reading

        def copy(dest, src, *args, **kwargs):
            if src.device.is_cuda and not dest.device.is_cuda and not reads.reading:
                reads.count += 1
            return copy_original(dest, src, *args, **kwargs)

        self._patches = [patch.object(wp.array, "numpy", numpy), patch.object(wp, "copy", copy)]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()


VALUES = {
    wp.int32: np.array([0, 1, -1, 2**31 - 1, -(2**31), 7], dtype=np.int32),
    wp.int64: np.array([0, -1, 2**53 + 1, -(2**53) - 3, 2**63 - 1, -(2**63), 2**32, -(2**32) + 1], dtype=np.int64),
    wp.float32: np.array([0.0, -0.0, 1e-45, -3.4028235e38, np.inf, -np.inf, np.nan, 0.1], dtype=np.float32),
    wp.float64: np.array([0.0, -0.0, 5e-324, 1.7976931348623157e308, np.inf, -np.inf, np.nan, 0.1], dtype=np.float64),
}


def test_values_come_back_exactly(test, device):
    """Every int32, int64 (beyond 2**53 included), FP32 and FP64 value, NaN, infinities and signed zeros, bit for
    bit and in its own dtype, from one read."""
    checks, got = Checks(device), {}
    arrays = {dtype: wp.array(values, dtype=dtype, device=device) for dtype, values in VALUES.items()}
    with Reads(device) as reads, checks.batch():
        for dtype, array in arrays.items():
            checks.add(array, lambda values, dtype=dtype: got.__setitem__(dtype, values))
    test.assertEqual(reads.count, 1)
    for dtype, expected in VALUES.items():
        test.assertEqual(got[dtype].dtype, expected.dtype)
        np.testing.assert_array_equal(got[dtype].view(f"u{expected.itemsize}"), expected.view(f"u{expected.itemsize}"))


def test_growth_keeps_earlier_values(test, device):
    """Values packed before the packet grows inside a batch survive the growth, and later reuse of the arrays."""
    checks, got = Checks(device), []
    small = wp.array([3, 4, 5], dtype=wp.int32, device=device)
    large = wp.array(np.arange(1000, dtype=np.float64), dtype=wp.float64, device=device)
    with checks.batch():
        checks.add(small, got.append)
        small.fill_(-1)
        checks.add(large, got.append)
        checks.add(small, got.append)
    np.testing.assert_array_equal(got[0], [3, 4, 5])
    np.testing.assert_array_equal(got[1], np.arange(1000))
    np.testing.assert_array_equal(got[2], [-1, -1, -1])


def test_repeated_packs_replay_their_launch(test, device):
    """The second time the same array is added at the same place of the same packet its launch is recorded, and after
    that replayed (no ``wp.launch`` and its argument packing); the values packed are the array's current ones. Another
    array, place or packet (after growth) is launched plainly the first time."""
    checks, got, launches = Checks(device), [], [0]
    a = wp.array([1, 2, 3], dtype=wp.int32, device=device)
    b = wp.array([1.5, 2.5], dtype=wp.float64, device=device)
    launch = wp.launch

    def counted(*args, **kwargs):
        launches[0] += 1
        return launch(*args, **kwargs)

    counts = []
    with patch.object(wp, "launch", counted):
        for value in range(3):
            a.fill_(value)
            before = launches[0]
            with checks.batch():
                checks.add(a, got.append)
                checks.add(b, got.append)
            counts.append(launches[0] - before)
        # The packet grows: its new storage records the launches anew.
        large = wp.array(np.arange(100, dtype=np.int64), dtype=wp.int64, device=device)
        before = launches[0]
        with checks.batch():
            checks.add(large, got.append)
            checks.add(a, got.append)
            checks.add(b, got.append)
        counts.append(launches[0] - before)
        before = launches[0]
        with checks.batch():
            checks.add(b, got.append)
        counts.append(launches[0] - before)
    test.assertEqual(counts, [2, 2, 0, 3, 1])
    for value in range(3):
        np.testing.assert_array_equal(got[2 * value], [value] * 3)
        np.testing.assert_array_equal(got[2 * value + 1], [1.5, 2.5])
    np.testing.assert_array_equal(got[6], np.arange(100))
    np.testing.assert_array_equal(got[7], [2, 2, 2])
    np.testing.assert_array_equal(got[9], [1.5, 2.5])


def test_recorded_packs_stay_bounded(test, device):
    """A recorded launch keeps its array alive until evicted (least recently used first), so the recordings are
    bounded; an array added once (a fresh one every step) is never recorded and nothing keeps it."""
    checks = Checks(device)
    checks.LAUNCHES = 2
    arrays = [wp.array([value], dtype=wp.int32, device=device) for value in range(4)]
    got = []
    for array in arrays:
        for _ in range(3):
            checks.add(array, got.append)
    test.assertEqual(len(checks._launches), 2)
    test.assertEqual([int(v[0]) for v in got], [value for value in range(4) for _ in range(3)])
    fresh = Checks(device)
    for value in range(20):
        array = wp.array(np.arange(value + 1, dtype=np.float64), dtype=wp.float64, device=device)
        fresh.add(array, got.append)
        np.testing.assert_array_equal(got[-1], np.arange(value + 1))
    test.assertEqual(len(fresh._launches), 0)
    # Fresh arrays of one size often land on a just freed address: that counts as the same key, and its recording
    # keeps the array alive, but the recordings stay bounded and every packed value is the current array's.
    same = Checks(device)
    same.LAUNCHES = 4
    for value in range(50):
        array = wp.array(np.full(8, value, dtype=np.float32), dtype=wp.float32, device=device)
        same.add(array, got.append)
        np.testing.assert_array_equal(got[-1], np.full(8, value))
        del array
    test.assertLessEqual(len(same._launches), 4)


def test_first_failing_judgement_reports(test, device):
    """Judges run in the order added; the first that raises stops the rest, and nothing stays pending."""
    checks, calls = Checks(device), []
    flags = wp.array([0, 1, 1], dtype=wp.int32, device=device)

    def judge(name, index):
        def check(values):
            calls.append(name)
            if values[index]:
                raise ValueError(name)

        return check

    with test.assertRaisesRegex(ValueError, "^second$"), checks.batch():
        for name, index in (("first", 0), ("second", 1), ("third", 2)):
            checks.add(flags, judge(name, index))
    test.assertEqual(calls, ["first", "second"])
    with Reads(device) as reads:
        checks.run()
    test.assertEqual(reads.count, 0)
    test.assertEqual(calls, ["first", "second"])


def test_an_error_inside_a_batch_reports_after_earlier_checks(test, device):
    """A host error raised inside nested batches first runs the checks added before it: the earlier failing check
    reports; with every earlier check passing, the host error reports."""
    checks = Checks(device)
    for flag, message in ((1, "device check"), (0, "host check")):
        status = wp.array([flag], dtype=wp.int32, device=device)

        def judge(values):
            if values[0]:
                raise ValueError("device check")

        with test.assertRaisesRegex(ValueError, f"^{message}$"), checks.batch():
            checks.add(status, judge)
            with checks.batch():
                checks.add((), lambda: None)
                raise ValueError("host check")
        with Reads(device) as reads:
            checks.run()
        test.assertEqual(reads.count, 0)


def test_outside_a_batch_each_check_is_judged_at_once(test, device):
    """Without a batch every add reads and judges at once; a host judge with no values needs no read."""
    checks, calls = Checks(device), []
    status = wp.array([0], dtype=wp.int32, device=device)
    with Reads(device) as reads:
        checks.add(status, lambda values: calls.append(int(values[0])))
        test.assertEqual((reads.count, calls), (1, [0]))
        checks.add((), lambda: calls.append("host"))
        test.assertEqual((reads.count, calls), (1, [0, "host"]))


def test_a_judge_may_check_again(test, device):
    """A judge that adds and runs another check does not disturb the values of the judges after it."""
    checks, got = Checks(device), []
    first = wp.array([1.5], dtype=wp.float64, device=device)
    second = wp.array([2.5], dtype=wp.float64, device=device)
    other = wp.array([-9.0, -8.0], dtype=wp.float64, device=device)
    with checks.batch():
        checks.add(first, lambda values: (got.append(values[0]), checks.add(other, lambda v: got.append(v[0]))))
        checks.add(second, lambda values: got.append(values[0]))
    test.assertEqual(got, [1.5, -9.0, 2.5])


def test_unsupported_arrays_are_refused(test, device):
    checks = Checks(device)
    for array in (
        wp.zeros(2, dtype=wp.vec3, device=device),
        wp.zeros((2, 2), dtype=wp.float32, device=device),
        wp.zeros(2, dtype=wp.uint8, device=device),
    ):
        with test.assertRaisesRegex(TypeError, "Checks pack one-dimensional"):
            checks.add(array, lambda values: None)


class TestMonolithicStateChecks(unittest.TestCase):
    pass


devices = get_test_devices()
for function in (
    test_values_come_back_exactly,
    test_repeated_packs_replay_their_launch,
    test_recorded_packs_stay_bounded,
    test_growth_keeps_earlier_values,
    test_first_failing_judgement_reports,
    test_an_error_inside_a_batch_reports_after_earlier_checks,
    test_outside_a_batch_each_check_is_judged_at_once,
    test_a_judge_may_check_again,
    test_unsupported_arrays_are_refused,
):
    add_function_test(TestMonolithicStateChecks, function.__name__, function, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
