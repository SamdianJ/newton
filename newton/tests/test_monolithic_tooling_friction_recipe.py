# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f E4 run of the Franka grasp example: recipe validation, the material-mode factory, the run's binding to the
committed recipe and the E4 diagnostic report."""

import hashlib
import importlib
import inspect
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import newton
from newton.examples.softbody import monolithic_franka
from newton.examples.softbody.monolithic_franka import (
    E4_RECIPE,
    checkout_identity,
    end_friction_identity,
    friction_recipe_identity,
    load_friction_recipe,
    material_friction,
    material_mode,
)
from scripts.monolithic_reference import friction_e4

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / E4_RECIPE


def _model():
    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.05, label="ground")
    body = builder.add_body()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, label="box")
    return builder.finalize(device="cpu")


def _git(repo, *args):
    # A fixed identity and no hooks or signing, whatever the user's git configuration.
    options = ("-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false")
    subprocess.run(
        ["git", "-C", str(repo), *options, "-c", "core.hooksPath=/dev/null", *args], check=True, capture_output=True
    )


def _checkout(tmp):
    """A git checkout holding the committed E4 recipe and one source file under each hashed folder."""
    repo = Path(tmp) / "repo"
    for name, text in (
        (E4_RECIPE, RECIPE.read_text()),
        ("newton/x.py", "x = 1\n"),
        ("scripts/monolithic_reference/y.py", ""),
    ):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text)
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fixture")
    return repo


def _robot_summary(**changes):
    """A summary that passes the Franka gates of physical_gates_v2.json."""
    grasp = {
        "window_first_step": 3001,
        "window_last_step": 3500,
        "window_steps": 500,
        "min_com_rise_m": 0.02,
        "max_ground_force_N": 0.0,
        "weight_N": 0.64,
        "object_min_edge_m": 0.04,
        "held": True,
    }
    return {
        "complete": True,
        "counts": {"CONVERGED": 5240, "STOPPED_ACCEPTED": 10, "HARD_FAILURE": 0},
        "maximum_penetration_m": 0.0005,
        "minimum_det_f": 0.9,
        "grasp": grasp,
        **changes,
    }


class TestFrictionRecipe(unittest.TestCase):
    def test_the_e4_recipe_states_every_coefficient(self):
        recipe, _ = load_friction_recipe(RECIPE)
        self.assertEqual(recipe["scene"], "E4")
        self.assertEqual(set(recipe["shape_material"]), {"mu", "mu_torsional", "mu_rolling"})
        self.assertEqual(recipe["contact_friction"]["source"], "model")

    def test_only_the_committed_frozen_recipe_in_a_clean_checkout_is_bound(self):
        recipe, digest = load_friction_recipe(RECIPE)
        self.assertEqual(digest, hashlib.sha256(RECIPE.read_bytes()).hexdigest())
        clean = {"head": "0" * 40, "git_status": "", "e4_recipe_sha256": digest}
        identity = friction_recipe_identity(RECIPE, recipe, digest, clean)
        self.assertEqual(
            {k: identity[k] for k in ("path", "sha256", "status", "recipe_bound", "not_bound")},
            {"path": str(RECIPE), "sha256": digest, "status": "FROZEN", "recipe_bound": True, "not_bound": []},
        )
        with tempfile.TemporaryDirectory() as tmp:
            # A copy that keeps status FROZEN but changes a coefficient is not the committed recipe.
            copy = Path(tmp) / "copy.json"
            copy.write_text(json.dumps({**recipe, "shape_material": {**recipe["shape_material"], "mu": 0.8}}))
            changed, changed_digest = load_friction_recipe(copy)
            identity = friction_recipe_identity(copy, changed, changed_digest, clean)
            self.assertFalse(identity["recipe_bound"])
            self.assertIn("the recipe bytes differ from", identity["not_bound"][0])
        for checkout, status, message in (
            ({**clean, "git_status": " M newton/x.py\n"}, "FROZEN", "the checkout has uncommitted changes"),
            ({**clean, "git_status": "?? notes.txt\n"}, "FROZEN", "the checkout has uncommitted changes"),
            (clean, "PROPOSED", "the recipe status is 'PROPOSED', not FROZEN"),
            ({"error": "git show failed"}, "FROZEN", "git show failed"),
        ):
            with self.subTest(message=message, status=checkout.get("git_status")):
                identity = friction_recipe_identity(RECIPE, {**recipe, "status": status}, digest, checkout)
                self.assertEqual((identity["recipe_bound"], identity["not_bound"]), (False, [message]))

    def test_the_checkout_is_read_with_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _checkout(tmp)
            identity = checkout_identity(repo, modules=())
            head = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            ).stdout
            self.assertEqual(
                identity,
                {
                    "toplevel": str(repo.resolve()),
                    "head": head.strip(),
                    "git_status": "",
                    "e4_recipe_sha256": hashlib.sha256(RECIPE.read_bytes()).hexdigest(),
                },
            )
            (repo / "notes.txt").write_text("untracked\n")
            self.assertEqual(checkout_identity(repo, modules=())["git_status"], "?? notes.txt\n")
            self.assertRegex(checkout_identity(repo / "newton", modules=())["error"], "is not the top level of its git")
            self.assertRegex(
                checkout_identity(repo, modules=("json",))["error"], r"^json is imported from .*, outside "
            )
            # Outside a git checkout the identity names the failed git command instead of raising.
            self.assertRegex(checkout_identity(tmp)["error"], r"^git rev-parse --show-toplevel failed in ")
            _git(repo, "rm", "-q", E4_RECIPE)
            _git(repo, "commit", "-q", "-m", "no recipe")
            identity = checkout_identity(repo, modules=())
            self.assertEqual(len(identity["head"]), 40)
            self.assertRegex(identity["error"], f"^git show HEAD:{E4_RECIPE} failed in ")

    def test_the_imports_must_come_from_the_checkout(self):
        # The example's own checkout and default modules: newton is a regular package, scripts.monolithic_reference a
        # namespace package (no __init__.py, so its spec has no origin).
        identity = checkout_identity(ROOT)
        self.assertIn("head", identity)  # git ran, so the import check was reached
        self.assertNotIn("is imported from", identity.get("error", ""))
        defaults = inspect.signature(checkout_identity).parameters["modules"].default
        self.assertEqual(defaults, ("newton", "scripts.monolithic_reference"))
        self.assertEqual(monolithic_franka.module_problems(ROOT, defaults), [])
        self.assertEqual(
            monolithic_franka.module_problems(ROOT, ("no_such_module_p9f",)), ["no_such_module_p9f cannot be imported"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            inside, other = Path(tmp) / "inside", Path(tmp) / "other"
            for root in (inside, other):
                (root / "nspkg_p9f_probe").mkdir(parents=True)
            # A namespace package spans every directory of it on sys.path: the same one twice is still inside, and a
            # second checkout's directory is named wherever it stands on the path.
            for path, expected in (
                ([inside, inside], []),
                ([inside, other], [other]),
                ([other, inside], [other]),
            ):
                with self.subTest(path=[p.name for p in path]):
                    with mock.patch("sys.path", [*map(str, path), *sys.path]):
                        importlib.invalidate_caches()
                        problems = monolithic_franka.module_problems(inside, ("nspkg_p9f_probe",))
                    named = [str(p / "nspkg_p9f_probe") for p in expected]
                    self.assertEqual(
                        problems, [f"nspkg_p9f_probe is imported from {named}, outside {inside}"] if named else []
                    )
            self.assertRegex(monolithic_franka.module_problems(other, ("newton",))[0], r"^newton is imported from \[")

    def test_a_run_binds_its_recipe_from_start_to_end(self):
        def factory(model, **options):
            return "solver"

        with tempfile.TemporaryDirectory() as tmp:
            repo = _checkout(tmp)
            # The temporary checkout holds no newton: only the import check is replaced, after checking that the run
            # asks it about the example's default modules.
            asked = []

            def imports(checkout, modules):
                asked.append(modules)
                return []

            own = mock.patch.object(monolithic_franka, "module_problems", imports)
            with own, mock.patch("sys.stderr", new_callable=io.StringIO) as stderr:
                recipe, build, identity, hashes = material_mode(repo / E4_RECIPE, factory, repo=repo)
                self.assertEqual(stderr.getvalue(), "")
                self.assertTrue(identity["recipe_bound"])
                self.assertEqual(sorted(hashes), ["newton/x.py", "scripts/monolithic_reference/y.py"])
                self.assertIs(build.wrapped, factory)
                self.assertEqual(recipe, json.loads(RECIPE.read_text()))
                self.assertTrue(end_friction_identity(identity, hashes, repo=repo)["recipe_bound"])
                # A source file edited during the run ends the binding.
                (repo / "newton/x.py").write_text("x = 2\n")
                end = end_friction_identity(identity, hashes, repo=repo)
                self.assertFalse(end["recipe_bound"])
                self.assertEqual(end["source_files_changed_during_run"], ["newton/x.py"])
                self.assertEqual(
                    end["not_bound"],
                    ["the checkout changed during the run", "1 source files changed during the run"],
                )
                # A changed copy warns and is recorded as not bound.
                copy = Path(tmp) / "copy.json"
                copy.write_text(json.dumps({**recipe, "shape_material": {**recipe["shape_material"], "mu": 0.8}}))
                _, _, identity, _ = material_mode(copy, factory, repo=repo)
            self.assertFalse(identity["recipe_bound"])
            self.assertIn(
                f"this run with friction recipe {copy} is not bound to the frozen E4 recipe", stderr.getvalue()
            )
            self.assertIn("the recipe bytes differ from", stderr.getvalue())
            self.assertEqual(set(asked), {("newton", "scripts.monolithic_reference")})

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


class TestFrictionE4Report(unittest.TestCase):
    """P9f has no E4 acceptance judge: the report is DIAGNOSTIC with the gate result and the recipe binding."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.recipe, self.digest = load_friction_recipe(RECIPE)
        self.data = RECIPE.read_bytes()

    def run_dir(self, name, summary, record=True):
        directory = Path(self.tmp.name) / name
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(summary))
        if record:
            (directory / "friction-recipe.json").write_text(json.dumps({"recipe": self.recipe}))
        return directory

    def bound(self, **changes):
        """The friction identity of a run bound to the committed recipe, with ``changes`` applied."""
        checkout = {"toplevel": "/x", "head": "a" * 40, "git_status": "", "e4_recipe_sha256": self.digest}
        identity = friction_recipe_identity(RECIPE, self.recipe, self.digest, checkout)
        return {**identity, "checkout_end": checkout, "source_files_changed_during_run": [], **changes}

    def report(self, directory, data=None):
        return friction_e4.report_e4(directory, committed=lambda head: self.data if data is None else data)

    def test_a_bound_run_within_the_gates_is_still_no_pass(self):
        report = self.report(self.run_dir("bound", _robot_summary(friction_recipe=self.bound())))
        self.assertEqual(
            (
                report["verdict"],
                report["gates_diagnostic"]["within_gates"],
                report["recipe_bound"],
                report["not_bound"],
            ),
            ("DIAGNOSTIC", True, True, []),
        )
        self.assertNotIn("PASS", json.dumps(report))
        self.assertTrue(report["acceptance"].startswith("NOT_RUN"))
        self.assertEqual(report["head"], "a" * 40)
        failing = _robot_summary(friction_recipe=self.bound(), maximum_penetration_m=0.01)
        report = self.report(self.run_dir("deep", failing))
        self.assertEqual(
            (report["gates_diagnostic"]["within_gates"], report["gates_diagnostic"]["failures"]),
            (False, ["penetration"]),
        )
        counts = "counts (CONVERGED, STOPPED_ACCEPTED, HARD_FAILURE)"
        drop = object()  # removes the key
        for name, change, problems in (
            ("short", {"maximum_penetration_m": drop}, ["maximum_penetration_m"]),
            ("null depth", {"maximum_penetration_m": None}, ["maximum_penetration_m"]),
            ("uncounted", {"counts": drop}, [counts]),
            ("null counts", {"counts": None}, [counts]),
            ("miscounted", {"counts": {"CONVERGED": 1}}, [counts]),
            ("open", {"complete": None}, ["complete"]),
            ("no window", {"grasp": {}}, ["grasp.window_steps"]),
            ("held window", {"grasp": {"window_steps": 500}}, [f"grasp.{f}" for f in friction_e4.GRASP_FIELDS]),
        ):
            with self.subTest(case=name):
                merged = {**_robot_summary(friction_recipe=self.bound()), **change}
                summary = {k: v for k, v in merged.items() if v is not drop}
                report = self.report(self.run_dir(name.replace(" ", "-"), summary))
                self.assertEqual(
                    report["gates_diagnostic"],
                    {
                        "within_gates": False,
                        "failures": [f"missing or invalid {p}" for p in problems],
                        "steps": None,
                        "grasp_held": None,
                        "grasp_required": True,
                    },
                )
        # A run stopped before the grasp window is a grasp not held, not a malformed summary.
        stopped = {**_robot_summary(friction_recipe=self.bound()), "complete": False}
        stopped["grasp"] = {**stopped["grasp"], "window_first_step": None, "window_last_step": None, "window_steps": 0}
        stopped["grasp"].update(min_com_rise_m=None, max_ground_force_N=None, held=False)
        diagnostic = self.report(self.run_dir("stopped", stopped))["gates_diagnostic"]
        self.assertEqual((diagnostic["failures"], diagnostic["grasp_held"]), (["complete", "grasp"], False))

    def test_a_gates_file_without_the_franka_gates_is_an_error(self):
        gates = json.loads(friction_e4.GATES_PATH.read_text())
        del gates["robot"]["franka-cube"]
        path = Path(self.tmp.name) / "gates.json"
        path.write_text(json.dumps(gates))
        directory = self.run_dir("gates", _robot_summary(friction_recipe=self.bound()))
        with self.assertRaisesRegex(ValueError, f"{path} has no robot gates for franka-cube"):
            friction_e4.report_e4(directory, gates_path=path, committed=lambda head: self.data)

    def test_an_unbound_run_says_why(self):
        other = json.dumps({**self.recipe, "shape_material": {**self.recipe["shape_material"], "mu": 0.8}}).encode()
        dirty = {**self.bound()["checkout"], "git_status": " M newton/x.py\n"}
        cases = (
            ("production", {}, True, None, "the summary has no friction_recipe: not a material-mode run"),
            ("copy", {"recipe_bound": False, "not_bound": ["copy"]}, True, None, "copy"),
            ("forged", {}, True, other, f"the recipe the run parsed is not {E4_RECIPE} at {'a' * 40}"),
            ("moved", {"checkout_end": {"head": "b" * 40}}, True, None, "the checkout changed during the run"),
            ("open", {"checkout_end": None}, True, None, "the run recorded no checkout at its end"),
            ("dirty", {"checkout": dirty, "checkout_end": dirty}, True, None, "the checkout has uncommitted changes"),
            ("edited", {"source_files_changed_during_run": ["newton/x.py"]}, True, None, "source files changed"),
            ("unrecorded", {}, False, None, f"friction-recipe.json does not hold {E4_RECIPE}"),
        )
        for name, changes, record, data, message in cases:
            with self.subTest(case=name):
                identity = None if name == "production" else self.bound(**changes)
                summary = _robot_summary() if identity is None else _robot_summary(friction_recipe=identity)
                report = self.report(self.run_dir(name, summary, record=record), data=data)
                self.assertEqual((report["verdict"], report["recipe_bound"]), ("DIAGNOSTIC", False))
                self.assertTrue(report["gates_diagnostic"]["within_gates"])
                self.assertTrue(any(message in p for p in report["not_bound"]), report["not_bound"])

    def test_the_committed_recipe_is_read_from_git(self):
        self.assertEqual(json.loads(friction_e4.committed_recipe("HEAD"))["scene"], "E4")
        with self.assertRaisesRegex(ValueError, f"git show {'0' * 40}:{E4_RECIPE} failed"):
            friction_e4.committed_recipe("0" * 40)
        directory = self.run_dir("missing", _robot_summary(friction_recipe=self.bound()))

        def missing(head):
            raise ValueError(f"git show {head}:{E4_RECIPE} failed in /x: bad object")

        report = friction_e4.report_e4(directory, committed=missing)
        self.assertFalse(report["recipe_bound"])
        self.assertIn(f"git show {'a' * 40}:{E4_RECIPE} failed in /x: bad object", report["not_bound"])

    def test_the_command_writes_the_report(self):
        directory = self.run_dir("command", _robot_summary())
        (directory / "command.json").write_text(json.dumps({"argv": ["example", "--precision", "fp32"]}))
        with mock.patch("builtins.print"):
            self.assertEqual(friction_e4.main([str(directory)]), 0)
        report = json.loads((directory / "e4-report.json").read_text())
        self.assertEqual((report["verdict"], report["command"]), ("DIAGNOSTIC", ["example", "--precision", "fp32"]))
        (directory / "summary.json").unlink()
        with self.assertRaisesRegex(ValueError, "has no summary.json: the run did not close"):
            friction_e4.main([str(directory)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
