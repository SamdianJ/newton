# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

from newton._src.solvers.monolithic.config import MonolithicConfig
from newton._src.solvers.monolithic.pcg_sparse_seed import SparseSeed
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_current_matrix(test, device):
    seed = SparseSeed()
    if seed.library is None:
        test.skipTest("Optional CUDA 12 cuDSS 0.6 library unavailable")

    def array(values, dtype):
        return wp.array(values, dtype=dtype, device=device)

    rhs = np.array([1, 2, -1], np.float32)
    p = SimpleNamespace(
        n=3,
        device=wp.get_device(device),
        offsets=array([0, 2, 5, 7], int),
        columns=array([0, 1, 0, 1, 2, 1, 2], int),
        values=array([4, -1, -1, 4, -1, -1, 4], wp.float32),
        scale=array([1, 1, 1], wp.float32),
        rhs=array(rhs, wp.float32),
        y=array([0, 0, 0], wp.float32),
        zero_guess=array([1], int),
    )
    for diagonal, shift in ((4, 0.0), (4, 0.0), (8, 0.0), (6, 0.25)):
        p.values.assign(np.array([diagonal, -1, -1, diagonal, -1, -1, diagonal], np.float32))
        test.assertTrue(seed.prepare(p, shift))
        a = np.eye(3) * (diagonal + shift) - np.eye(3, k=1) - np.eye(3, k=-1)
        np.testing.assert_allclose(a @ p.y.numpy(), rhs, rtol=2.0e-5, atol=2.0e-6)
        test.assertEqual(int(p.zero_guess.numpy()[0]), 0)
    # Changing the column pattern must also update the factor-to-operator mapping.
    p.offsets = array([0, 1, 2, 3], int)
    p.columns = array([0, 1, 2], int)
    p.values = array([3, 4, 5], wp.float32)
    test.assertTrue(seed.prepare(p, 0.0))
    np.testing.assert_allclose(p.y.numpy(), rhs / [3, 4, 5], rtol=2.0e-5)
    p.values.assign(np.array([-3, -4, -5], np.float32))
    p.zero_guess.fill_(1)
    test.assertFalse(seed.prepare(p, 0.0))
    test.assertEqual(int(p.zero_guess.numpy()[0]), 1)
    p.values.assign(np.array([3, 4, 5], np.float32))
    test.assertTrue(seed.prepare(p, 0.0))
    np.testing.assert_allclose(p.y.numpy(), rhs / [3, 4, 5], rtol=2.0e-5)


class TestMonolithicSparseSeed(unittest.TestCase):
    def test_option(self):
        self.assertEqual(
            MonolithicConfig(friction_velocity_scale=0.01, pcg_initial_guess="sparse_cholesky").pcg_initial_guess,
            "sparse_cholesky",
        )


for _device in get_test_devices():
    if _device.is_cuda:
        add_function_test(TestMonolithicSparseSeed, "test_current_matrix", test_current_matrix, devices=[_device])
