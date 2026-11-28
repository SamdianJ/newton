# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest
from importlib.util import find_spec

import numpy as np

from newton._src.solvers.monolithic.config import MonolithicConfig
from newton._src.solvers.monolithic.pcg_banded_seed import BandedSeed


class TestMonolithicBandedSeed(unittest.TestCase):
    @unittest.skipUnless(find_spec("scipy"), "SciPy is required for the optional banded seed")
    def test_refines_the_current_operator(self):
        import scipy.sparse as sp

        seed = BandedSeed()
        matrix = sp.diags(
            [-np.ones(8, np.float32), np.full(9, 2.01, np.float32), -np.ones(8, np.float32)],
            [-1, 0, 1],
            format="csr",
        )
        rhs = np.linspace(-0.8, 1.3, 9, dtype=np.float32)
        for shift in (0.0, 0.001, 1.5):
            current = matrix + np.float32(shift) * sp.eye(9, dtype=np.float32, format="csr")
            trial = seed.solve(current, rhs)
            self.assertEqual(trial.dtype, np.float32)
            np.testing.assert_allclose(current @ trial, rhs, rtol=2e-5, atol=2e-6)
        self.assertIsNone(seed.solve(-matrix, rhs))
        self.assertIsNone(seed.solve(matrix, np.zeros_like(rhs)))

    def test_option_defaults_and_validation(self):
        args = {"friction_velocity_scale": 0.01}
        self.assertEqual(MonolithicConfig(**args).pcg_initial_guess, "zero")
        cfg = MonolithicConfig(**args, pcg_initial_guess="refined_banded")
        self.assertEqual(cfg.pcg_initial_guess, "refined_banded")
        with self.assertRaises(ValueError):
            MonolithicConfig(**args, pcg_initial_guess="invalid")


if __name__ == "__main__":
    unittest.main()
