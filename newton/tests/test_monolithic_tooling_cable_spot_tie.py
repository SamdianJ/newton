# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The seven-wire spot tie demonstration (P9f D7): its fixture's start, guides and proof pulls (no rollout)."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.monolithic_reference import cable_spot_tie
from scripts.monolithic_reference.cable_spot_tie_criteria import evaluate_spot_tie
from scripts.monolithic_reference.cable_spot_tie_fixture import (
    EDGE,
    PROOF_FORCES_MN,
    PROOF_PERIOD,
    PROOF_START,
    WIRE_COUNT,
    WIRE_NODES,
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


class TestSpotTieLauncher(unittest.TestCase):
    def test_the_record_names_its_source_and_keeps_frames(self):
        """The launcher writes the run's identity, the report and position frames, and renders them (rollout
        patched out)."""
        points = SpotTie().initial_points
        q = np.zeros((WIRE_COUNT * WIRE_NODES + len(points), 3))
        q[WIRE_COUNT * WIRE_NODES :] = points

        def rollout(*, device, frames, frame_dt):
            frames += [(0.0, q), (frame_dt, q + 0.001)]
            return {"formation": {"valid": True}, "publications": {"CONVERGED": 2}}

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            scrubbed = {"WARP_CACHE_PATH": os.environ.get("WARP_CACHE_PATH", str(Path(tmp) / "cache"))}
            with (
                mock.patch.object(cable_spot_tie, "run_spot_tie", side_effect=rollout),
                mock.patch("builtins.print"),
                mock.patch.dict(os.environ, scrubbed, clear=True),
            ):
                code = cable_spot_tie.main(["--device", "cpu", "--render", "--output", str(output)])
            self.assertEqual(code, 0)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual((manifest["scene"], manifest["gate"], manifest["status"]), ("D7", None, "COMPLETE"))
            self.assertEqual(len(manifest["source_sha"]), 40)
            self.assertEqual(manifest["source_files_changed_during_run"], [])
            self.assertEqual(manifest["identity_intact"], not manifest["git_status"])
            self.assertIsNone(manifest["traceback"])
            self.assertTrue(json.loads((output / "report.json").read_text())["formation"]["valid"])
            with np.load(output / "frames.npz") as data:
                np.testing.assert_allclose(data["t"], [0.0, 0.04])
                self.assertEqual(data["positions"].shape, (2, *q.shape))
            self.assertGreater((output / "media" / "spot-tie.gif").stat().st_size, 0)

    def test_a_failed_rollout_is_recorded_with_its_reason_and_frames(self):
        q = np.zeros((WIRE_COUNT * WIRE_NODES + len(SpotTie().initial_points), 3))

        def rollout(*, device, frames, frame_dt):
            frames.append((0.0, q))
            raise RuntimeError("rolled back at 3.1 s")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with (
                mock.patch.object(cable_spot_tie, "run_spot_tie", side_effect=rollout),
                mock.patch("builtins.print"),
            ):
                code = cable_spot_tie.main(["--device", "cpu", "--output", str(output)])
            manifest = json.loads((output / "manifest.json").read_text())
            with np.load(output / "frames.npz") as data:
                np.testing.assert_array_equal(data["t"], [0.0])
                self.assertEqual(data["positions"].shape, (1, *q.shape))
            self.assertFalse((output / "report.json").exists())
        self.assertEqual((code, manifest["status"]), (1, "FAILED"))
        self.assertIn("rolled back at 3.1 s", manifest["error"])
        self.assertIn("RuntimeError: rolled back at 3.1 s", manifest["traceback"])

    def test_a_bad_frame_interval_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for value in ("0", "-0.04", "nan", "inf"):
                with self.subTest(value=value), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                    cable_spot_tie.main(["--device", "cpu", "--frame-dt", value, "--output", str(Path(tmp) / value)])
                self.assertFalse((Path(tmp) / value).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
