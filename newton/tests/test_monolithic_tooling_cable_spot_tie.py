# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The seven-wire spot tie demonstration (P9f D7): its fixture's start, guides and proof pulls (no rollout)."""

import unittest

import numpy as np

from scripts.monolithic_reference.cable_spot_tie_criteria import evaluate_spot_tie
from scripts.monolithic_reference.cable_spot_tie_fixture import (
    EDGE,
    PROOF_FORCES_MN,
    PROOF_PERIOD,
    PROOF_START,
    SpotTie,
    grip_tensions,
)


class TestSpotTieFixture(unittest.TestCase):
    def test_the_lace_starts_on_its_guides(self):
        fixture = SpotTie()
        points = fixture.initial_points
        np.testing.assert_allclose(np.linalg.norm(np.diff(points, axis=0), axis=1), EDGE, rtol=1e-6)
        target, strength = fixture.targets(0.0)
        np.testing.assert_allclose(target, points, atol=1e-12)
        self.assertTrue(np.all(strength >= 0))
        # Every guide and both end grips are withdrawn once the knot is dressed.
        _, late = fixture.targets(2.0)
        np.testing.assert_array_equal(late, 0.0)

    def test_three_proof_pulls_then_rest(self):
        """Mid-hold the standing end carries 12, 16 and 8 mN (the third pull was added in the fork after its
        first results); the free tail carries nothing and both rest between pulls."""
        self.assertEqual(PROOF_FORCES_MN, (12, 16, 8))
        for i, force in enumerate(PROOF_FORCES_MN):
            grips = grip_tensions(PROOF_START + i * PROOF_PERIOD + 2.0)
            self.assertAlmostEqual(grips[0, 1], 0.001 * force, places=12)
            np.testing.assert_array_equal(grips[1], 0.0)
            rest = grip_tensions(PROOF_START + i * PROOF_PERIOD + 4.9)
            self.assertLess(abs(rest[0, 1]), 1e-9)

    def test_an_incomplete_rollout_is_refused(self):
        t = np.array([0.0, 0.003])
        with self.assertRaisesRegex(ValueError, "complete straight-start spot tie"):
            evaluate_spot_tie(t, np.zeros((2, 1, 3)), np.zeros(2), np.zeros((2, 2, 3)), np.zeros(2), np.zeros(2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
