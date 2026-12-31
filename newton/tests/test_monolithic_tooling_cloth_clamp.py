# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""run_cloth_clamp: a pulled strip and a lifted sheet give their clamps the forces of the references, still clamps do
not, and the momentum check sees a force that is missing."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.monolithic_reference import feature_verdict, render_cloth_clamp, run_cloth_clamp


def short_recipe():
    """The frozen recipe on few cells and larger steps; the coarse strip is too stiff by a few percent."""
    recipe = json.loads(run_cloth_clamp.RECIPE.read_text())
    stretch, lift = recipe["parts"]["stretch"], recipe["parts"]["lift"]
    stretch["sheet"]["cells"], lift["sheet"]["cells"] = 10, 4
    stretch.update(dt_s=0.05, move_steps=4, hold_steps=6)
    lift.update(dt_s=0.03, rest_steps=2, move_steps=20, hold_steps=26, hang_steps=25)
    recipe["gates"]["pull_error"]["limit"] = 0.05
    recipe["solver"]["linear_max_iterations"] = 150  # Without a graph the linear solve runs all of them.
    return recipe


class TestClothClamp(unittest.TestCase):
    def judge(self, *arguments):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            recipe, output = Path(folder) / "recipe.json", Path(folder) / "run"
            recipe.write_text(json.dumps(short_recipe()))
            code = run_cloth_clamp.main(["--recipe", str(recipe), "--output", str(output), *arguments])
            criteria = json.loads((output / "criteria.json").read_text())
            record = feature_verdict.verdict(
                "cloth-clamp", output / "criteria.json", {"precision": criteria["precision"], "device": "cpu"}
            )
            return code, criteria, render_cloth_clamp.load(output)[0], record

    def test_short_run_holds_its_gates(self):
        """The gates hold; on the CPU with another recipe this is not the acceptance run and no PASS."""
        code, criteria, parts, record = self.judge()
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "DIAGNOSTIC", "ERROR"), criteria)
        self.assertEqual({k: len(part["x"]) for k, part in parts.items()}, {"stretch": 11, "lift": 49})
        for part in parts.values():
            # The clamp goes farthest in the direction of its move, all the way.
            move = np.array(part["recipe"]["move_m"])
            along = (part["x"][-1] - part["x"][0]) @ move / np.linalg.norm(move)
            self.assertAlmostEqual(along.max(), np.linalg.norm(move), places=6)
        contact = parts["lift"]["contact_N"][:, 2]
        self.assertGreater(contact[0], 0)
        self.assertEqual(contact[-1], 0)

    def test_still_clamps_fail(self):
        code, criteria, _, record = self.judge("--clamps", "still")
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "FAIL", "FAIL"))
        failed = {name for name, gate in criteria["gates"].items() if not gate["pass"]}
        self.assertEqual(failed, {"pull_error", "start_difference", "hang_error"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
