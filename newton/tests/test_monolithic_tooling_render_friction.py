# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f friction renderer on small synthetic records (no physics): every scene writes its media."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.monolithic_reference import render_friction
from scripts.monolithic_reference.cable_hitch_fixture import LockingHitch

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = "scripts/monolithic_reference/fixtures"


def _run(directory, scene, case, recipe, arrays, **manifest):
    directory.mkdir()
    np.savez_compressed(directory / "steps.npz", **arrays)
    manifest = {
        "scene": scene,
        "case": case,
        "source_root": str(ROOT),
        "recipe": f"{FIXTURES}/{recipe}",
        "recipe_sha256": hashlib.sha256((ROOT / FIXTURES / recipe).read_bytes()).hexdigest(),
        "method": f"{FIXTURES}/friction_method_frozen_v1.json",
        "method_sha256": hashlib.sha256((ROOT / FIXTURES / "friction_method_frozen_v1.json").read_bytes()).hexdigest(),
        "records": "steps.npz",
        **manifest,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


class TestRenderFriction(unittest.TestCase):
    def test_frames_sample_simulated_time(self):
        t = np.arange(0, 101) * 0.002
        self.assertEqual(render_friction.picks(t, fps=25), list(range(0, 101, 20)))
        self.assertEqual(render_friction.picks(t[:30], fps=25)[-1], 29)
        quarter = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
        np.testing.assert_allclose(render_friction.rotation(quarter) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)

    def check(self, directory, names):
        self.assertEqual(sorted(render_friction.render(directory, fps=10)), sorted(names))
        for name in names:
            self.assertGreater((directory / "media" / name).stat().st_size, 0, name)

    def test_every_scene_writes_its_media(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            points = LockingHitch().initial_points
            t = np.array([0.0, 0.003, 0.006])
            e1 = _run(
                tmp / "e1", "E1", "lock", "friction_e1_hitch_v1.json", {"t": t, "positions": np.stack([points] * 3)}
            )
            self.check(e1, ["hitch.gif", "hitch.png"])

            recipe = json.loads((ROOT / FIXTURES / "friction_e2_incline_v2.json").read_text())
            groups = recipe["cases"]["material"]["groups"]
            t = np.linspace(0.0, 1.2, 25)  # long enough for the analytic curves to start at the fit window
            pose = np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0])
            arrays = {
                "t": t,
                "downhill_m": np.outer(t * t, np.ones(len(groups))),
                "carrier_downhill_m": np.full((len(t), len(groups)), np.nan),
                "clearance_m": np.zeros((len(t), len(groups))),
                "body_q": np.tile(pose, (len(t), 1, 1)),
                "particle_q": np.zeros((len(t), 4, 3)),
            }
            identity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            drawing = {
                "boxes": [{"body": 0, "half_extents": [0.02, 0.02, 0.02], "transform": identity}],
                "incline": {"half_extents": recipe["incline"]["half_extents_m"], "transform": identity},
            }
            e2 = _run(tmp / "e2", "E2", "material", "friction_e2_incline_v2.json", arrays, drawing=drawing)
            self.check(e2, ["incline.gif", "downhill.png"])

            for case in ("spin_sphere", "roll", "incline_hold"):
                with self.subTest(case=case):
                    t = np.linspace(0.0, 0.2, 11)
                    arrays = {
                        "t": t,
                        "spin_rate": np.linspace(3.0, 0.5, 11),
                        "downhill_m": 0.05 * t,
                        "clearance_m": np.zeros(11),
                        "body_q": np.tile(pose, (11, 1)),
                    }
                    e3 = _run(tmp / f"e3-{case}", "E3", case, "friction_e3_spin_roll_v2.json", arrays)
                    self.check(e3, ["motion.gif", "rate.png"])

    def test_another_recipe_or_method_copy_is_refused(self):
        cases = (
            ({"recipe_sha256": "0" * 64}, "the recipe .* differs from the copy the run hashed"),
            ({"method_sha256": "0" * 64}, "the method .* differs from the copy the run hashed"),
            ({"recipe_sha256": None}, "the manifest has no recipe_sha256"),
            ({"method_sha256": None}, "the manifest has no method_sha256"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for index, (change, message) in enumerate(cases):
                with self.subTest(message=message):
                    directory = _run(
                        Path(tmp) / f"e1-{index}", "E1", "lock", "friction_e1_hitch_v1.json", {"t": np.zeros(1)}
                    )
                    manifest = json.loads((directory / "manifest.json").read_text())
                    manifest.update(change)
                    missing = [k for k, v in change.items() if v is None]
                    (directory / "manifest.json").write_text(
                        json.dumps({k: v for k, v in manifest.items() if k not in missing})
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        render_friction.render(directory)

    def test_an_unknown_scene_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = _run(Path(tmp) / "e9", "E9", "x", "friction_e1_hitch_v1.json", {"t": np.zeros(1)})
            with self.assertRaisesRegex(ValueError, "scene 'E9' is not E1, E2 or E3"):
                render_friction.render(directory)


if __name__ == "__main__":
    unittest.main(verbosity=2)
