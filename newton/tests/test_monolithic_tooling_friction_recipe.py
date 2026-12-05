# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f E4 friction recipe of the Franka grasp example: recipe validation, its binding to the committed recipe and
the material-mode factory."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import newton
from newton.examples.softbody.monolithic_franka import (
    checkout_identity,
    friction_recipe_identity,
    load_friction_recipe,
    material_friction,
)

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "scripts/monolithic_reference/fixtures/friction_e4_franka_v1.json"


def _model():
    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.05, label="ground")
    body = builder.add_body()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, label="box")
    return builder.finalize(device="cpu")


class TestFrictionRecipe(unittest.TestCase):
    def test_the_e4_recipe_states_every_coefficient(self):
        recipe, _ = load_friction_recipe(RECIPE)
        self.assertEqual(recipe["scene"], "E4")
        self.assertEqual(set(recipe["shape_material"]), {"mu", "mu_torsional", "mu_rolling"})
        self.assertEqual(recipe["contact_friction"]["source"], "model")

    def test_only_the_committed_frozen_recipe_in_a_clean_checkout_is_an_e4_run(self):
        recipe, digest = load_friction_recipe(RECIPE)
        self.assertEqual(digest, hashlib.sha256(RECIPE.read_bytes()).hexdigest())
        clean = {"head": "0" * 40, "git_status": "", "e4_recipe_sha256": digest}
        identity = friction_recipe_identity(RECIPE, recipe, digest, clean)
        self.assertEqual(
            {k: identity[k] for k in ("path", "sha256", "status", "e4_acceptance", "not_e4_acceptance")},
            {"path": str(RECIPE), "sha256": digest, "status": "FROZEN", "e4_acceptance": True, "not_e4_acceptance": []},
        )
        with tempfile.TemporaryDirectory() as tmp:
            # A copy that keeps status FROZEN but changes a coefficient is not the committed recipe.
            copy = Path(tmp) / "copy.json"
            copy.write_text(json.dumps({**recipe, "shape_material": {**recipe["shape_material"], "mu": 0.8}}))
            changed, changed_digest = load_friction_recipe(copy)
            identity = friction_recipe_identity(copy, changed, changed_digest, clean)
            self.assertFalse(identity["e4_acceptance"])
            self.assertIn("the recipe bytes differ from", identity["not_e4_acceptance"][0])
            for checkout, status, message in (
                ({**clean, "git_status": " M newton/x.py\n"}, "FROZEN", "the checkout has uncommitted changes"),
                (clean, "PROPOSED", "the recipe status is 'PROPOSED', not FROZEN"),
                ({"error": "git show failed"}, "FROZEN", "git show failed"),
            ):
                with self.subTest(message=message):
                    identity = friction_recipe_identity(RECIPE, {**recipe, "status": status}, digest, checkout)
                    self.assertEqual((identity["e4_acceptance"], identity["not_e4_acceptance"]), (False, [message]))
            # Outside a git checkout the identity names the failed git command instead of raising.
            self.assertRegex(checkout_identity(tmp)["error"], r"^git rev-parse HEAD failed in ")

    def test_a_bad_recipe_names_its_field(self):
        good = json.loads(RECIPE.read_text())
        cases = (
            ({"contact_friction": {"source": "global"}}, "contact_friction must be a dict with source 'model'"),
            ({"shape_material": {"mu": 0.5, "mu_torsional": 0.0}}, "shape_material must state exactly"),
            ({"shape_material": {"mu": 0.5, "mu_torsional": -1.0, "mu_rolling": 0.0}}, "mu_torsional must be"),
            ({"shape_material": {"mu": float("nan"), "mu_torsional": 0.0, "mu_rolling": 0.0}}, "mu must be"),
            ({"shape_material": {"mu": True, "mu_torsional": 0.0, "mu_rolling": 0.0}}, "mu must be"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for change, message in cases:
                with self.subTest(message=message):
                    path = Path(tmp) / "recipe.json"
                    path.write_text(json.dumps({**good, **change}))
                    with self.assertRaisesRegex(ValueError, message):
                        load_friction_recipe(path)

    def test_the_factory_sets_the_model_and_the_option(self):
        recipe, _ = load_friction_recipe(RECIPE)
        calls = []

        def factory(model, **options):
            calls.append(options)
            return "solver"

        factory.measure = "recorder"
        build = material_friction(factory, recipe)
        model = _model()
        self.assertEqual(build(model, friction_coefficient=0.5), "solver")
        self.assertEqual(calls, [{"friction_coefficient": 0.5, "contact_friction": recipe["contact_friction"]}])
        for name, field in (("mu", "shape_material_mu"), ("mu_torsional", "shape_material_mu_torsional")):
            np.testing.assert_array_equal(getattr(model, field).numpy(), np.float32(recipe["shape_material"][name]))
        np.testing.assert_array_equal(
            model.shape_material_mu_rolling.numpy(), np.float32(recipe["shape_material"]["mu_rolling"])
        )
        self.assertEqual(build.wrapped.measure, "recorder")
        with self.assertRaisesRegex(ValueError, "must not set it too"):
            build(_model(), contact_friction={"source": "global"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
