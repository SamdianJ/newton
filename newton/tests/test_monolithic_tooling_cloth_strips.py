# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""run_cloth_strips: exact strips meet the gates, an isotropic sheet and a failed step do not, and only the acceptance
run of a clean checkout passes; feature_verdict reads the result."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.monolithic_reference import feature_verdict, run_cloth_strips
from scripts.monolithic_reference.cloth_oracle import orthotropic_pull

RECIPE = Path(run_cloth_strips.__file__).parent / "fixtures/cloth_strips_v1.json"


class TestClothStrips(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        recipe = json.loads(RECIPE.read_text())
        # The peak tensions at once on wide strips of few cells: finite strains at the cost of a component test.
        recipe.update(levels=1, steps_per_level=3, strip={"length_m": 0.2, "width_m": 0.1, "cells_across": 2})
        recipe["dt_s"] = 0.05
        self.recipe = self.folder / "recipe.json"
        self.recipe.write_text(json.dumps(recipe))

    def judge(self, name, *arguments):
        output = self.folder / name
        with contextlib.redirect_stdout(io.StringIO()):
            code = run_cloth_strips.main(["--recipe", str(self.recipe), "--output", str(output), *arguments])
        criteria = json.loads((output / "criteria.json").read_text())
        record = feature_verdict.verdict(
            "cloth-strips", output / "criteria.json", {"precision": criteria["precision"], "device": "cpu"}
        )
        return code, criteria, json.loads((output / "rows.json").read_text()), record

    def test_woven_strips_meet_the_gates(self):
        """On the CPU with another recipe this is not the acceptance run: the gates hold, the verdict is no PASS."""
        code, criteria, rows, record = self.judge("woven")
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "DIAGNOSTIC", "ERROR"), criteria)
        self.assertTrue(all(gate["pass"] for gate in criteria["gates"].values()), criteria["gates"])
        self.assertTrue(any("not the recipe" in d for d in criteria["deviations"]), criteria["deviations"])
        self.assertEqual(len(rows), 3)
        self.assertGreater(min(np.linalg.norm(row["exact_strain"]) for row in rows), 0.04)
        self.assertLess(criteria["gates"]["strain_error"]["value"], 1e-3)

    def test_an_isotropic_sheet_fails(self):
        code, criteria, _, record = self.judge("isotropic", "--material", "isotropic")
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "FAIL", "FAIL"))
        self.assertGreater(criteria["gates"]["strain_error"]["value"], 0.1)
        self.assertTrue(criteria["gates"]["hard_failures"]["pass"])

    def test_a_failed_step_ends_the_run(self):
        def fail(scene):
            scene.counts["HARD_FAILURE"] += 1
            raise RuntimeError("step 0: refused")

        with mock.patch.object(run_cloth_strips.ClothStripsScene, "step", fail):
            code, criteria, rows, record = self.judge("failed")
        self.assertEqual((code, criteria["verdict"], criteria["run_status"]), (1, "FAIL", "HARD_FAILURE"))
        self.assertEqual((criteria["error"], rows, record["status"]), ("step 0: refused", [], "FAIL"))
        self.assertEqual(criteria["identity_end"], criteria["identity"])
        self.assertFalse(criteria["gates"]["strain_error"]["pass"])

    def test_only_the_acceptance_run_passes(self):
        """Any other recipe, configuration or source leaves a run that meets its gates without a PASS."""
        content, clean = RECIPE.read_bytes(), {"clean": True, "source_sha": "a"}
        measured = {"strain_error": 1e-4, "hard_failures": 0, "stopped_steps": 0}
        good = {
            "measured": measured,
            "gates": json.loads(content)["gates"],
            "complete": True,
            "configuration": dict(run_cloth_strips.ACCEPTANCE),
            "recipe": content,
            "identity": clean,
            "identity_end": clean,
        }

        def verdict(**changes):
            run = {**good, **changes}
            return run_cloth_strips.judge(run.pop("measured"), run.pop("gates"), **run)

        self.assertEqual(verdict()[::2], ("PASS", []))
        dirty = clean | {"clean": False}
        for changes, expected, reason in (
            ({"recipe": content + b" "}, "DIAGNOSTIC", "not the recipe"),
            ({"identity": dirty, "identity_end": dirty}, "DIAGNOSTIC", "uncommitted"),
            ({"identity_end": {"clean": True, "source_sha": "b"}}, "SOURCE_CHANGED", None),
            ({"complete": False}, "FAIL", None),
            *(
                ({"configuration": good["configuration"] | {k: v}}, "DIAGNOSTIC", k)
                for k, v in (("material", "isotropic"), ("device", "cpu"), ("precision", "fp64"), ("use_cuda_graph", 0))
            ),
            *(
                ({"measured": measured | {k: v}}, "FAIL", None)
                for k, v in (("strain_error", np.nan), ("stopped_steps", 1))
            ),
            *(({"gates": {k: g for k, g in good["gates"].items() if k != name}}, "FAIL", None) for name in measured),
        ):
            with self.subTest(changes=changes):
                found, _, deviations = verdict(**changes)
                self.assertEqual(found, expected)
                self.assertTrue(reason is None or any(reason in d for d in deviations), deviations)

    def test_exact_pull_balances_the_membrane(self):
        """The oracle's homogeneous strip: the energy of its deformation plus the load's potential is stationary."""
        stiffness, tension = json.loads(RECIPE.read_text())["material"]["membrane_N_m"], 12.0

        def potential(shape, angle):
            a, b, s = shape
            deformation = np.array([[a, s], [0.0, b]])  # Columns: the images of the pull and of the direction across.
            directions = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
            c = deformation @ directions
            e = (c.T @ c - np.eye(2)) / 2
            c11, c22, c12, c66 = stiffness
            mu = min(c66, (min(c11, c22) - c12) / 2)
            j = np.linalg.det(deformation)
            energy = mu * (np.trace(c.T @ c) - 2 * j) / 2 + (c12 + mu) * (j - 1) ** 2 / 2
            energy += (c11 - c12 - 2 * mu) * e[0, 0] ** 2 / 2 + (c22 - c12 - 2 * mu) * e[1, 1] ** 2 / 2
            return energy + (c66 - mu) * (2 * e[0, 1]) ** 2 / 2 - tension * a

        for degrees in (0, 30, 45, 90):
            with self.subTest(degrees=degrees):
                angle = np.radians(degrees)
                shape = np.array(orthotropic_pull(stiffness, angle, tension))
                for step in np.eye(3) * 1e-5:
                    slope = (potential(shape + step, angle) - potential(shape - step, angle)) / 2e-5
                    self.assertLess(abs(slope), 1e-6 * tension)


if __name__ == "__main__":
    unittest.main(verbosity=2)
