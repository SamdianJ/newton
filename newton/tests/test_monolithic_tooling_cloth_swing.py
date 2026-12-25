# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""run_cloth_swing: a released strip and a thrown sheet return the coefficients they were given, an undamped run does
not, and the identification separates the material from the time step."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.monolithic_reference import feature_verdict, run_cloth_swing


def short_recipe():
    """The frozen recipe on few cells, which bend 6 % too slowly, and about one period of each part."""
    recipe = json.loads(run_cloth_swing.RECIPE.read_text())
    recipe["sheet"]["cells_across"] = 2
    recipe["parts"]["stretch"]["steps"] = 20
    recipe["parts"]["bend"].update(dt_s=0.02, steps=18)
    recipe["parts"]["throw"]["steps"] = 3
    recipe["gates"]["frequency_error"]["limit"] = 0.1
    recipe["solver"]["linear_max_iterations"] = 200  # Without a graph the linear solve runs all of them.
    return recipe


class TestClothSwing(unittest.TestCase):
    def judge(self, *arguments):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            recipe, output = Path(folder) / "recipe.json", Path(folder) / "run"
            recipe.write_text(json.dumps(short_recipe()))
            code = run_cloth_swing.main(["--recipe", str(recipe), "--output", str(output), *arguments])
            criteria = json.loads((output / "criteria.json").read_text())
            record = feature_verdict.verdict(
                "cloth-swing", output / "criteria.json", {"precision": criteria["precision"], "device": "cpu"}
            )
            return code, criteria, json.loads((output / "rows.json").read_text()), record

    def test_short_run_finds_the_coefficients(self):
        """The gates hold; on the CPU with another recipe this is not the acceptance run and no PASS."""
        code, criteria, rows, record = self.judge()
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "DIAGNOSTIC", "ERROR"), criteria)
        self.assertEqual(criteria["publication_counts"]["CONVERGED"], 41)
        self.assertEqual(
            {k: len(rows[k]) for k in ("stretch", "bend", "throw")}, {"stretch": 21, "bend": 19, "throw": 4}
        )
        self.assertLess(criteria["gates"]["drag_error"]["value"], 1e-4)

    def test_undamped_run_fails(self):
        code, criteria, _, record = self.judge("--damping", "off")
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "FAIL", "FAIL"))
        self.assertGreater(criteria["gates"]["relaxation_time_error"]["value"], 0.9)
        self.assertGreater(criteria["gates"]["drag_error"]["value"], 0.9)
        self.assertLess(criteria["gates"]["frequency_error"]["value"], 0.1)

    def test_identify_recovers_the_recurrence(self):
        """Frequency and time come back whatever the time step, and a pure time step reads as no damping."""
        for dt, w, tau in ((1e-3, 100.0, 1e-3), (1e-2, 14.0, 0.0), (5e-3, 60.0, 4e-3)):
            with self.subTest(dt=dt, w=w, tau=tau):
                x, c = [1.0, 0.99], tau * w * w * dt
                for _ in range(60):
                    x.append(((2 + c) * x[-1] - x[-2]) / (1 + c + (w * dt) ** 2))
                found = run_cloth_swing.identify(x, dt)
                np.testing.assert_allclose(found, (w, tau), rtol=1e-8, atol=1e-10)

    def test_free_beam_mode(self):
        """The shape is free of moment and shear at the ends, and moves neither the mass center nor the axis."""
        x = np.linspace(0, 1, 20001)
        mode = run_cloth_swing.free_beam_mode(x, 1.0)
        bent = np.gradient(np.gradient(mode, x), x)
        np.testing.assert_allclose([mode[0], mode[-1]], 1, atol=1e-9)
        self.assertLess(np.abs(bent[[2, -3]]).max(), 1e-3 * np.abs(bent).max())
        self.assertLess(abs(np.trapezoid(mode, x)), 1e-7)
        self.assertLess(abs(np.trapezoid(mode * (x - 0.5), x)), 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
