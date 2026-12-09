# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f friction verdict refuses unbound records, never passes a non-acceptance run, and judges rates."""

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.monolithic_reference import friction_criteria as fc
from scripts.monolithic_reference import friction_report

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "scripts/monolithic_reference/fixtures"
HEAD = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
METHOD2 = {"friction_velocity_scale": 0.001, "publish_policy": "last_accepted"}
METHOD3 = {"friction_velocity_scale": 0.001, "angular_friction_velocity_scale": 0.1, "publish_policy": "last_accepted"}


def _gates():
    return json.loads((FIXTURES / fc.GATES).read_text())


def _recipe(scene):
    return json.loads((FIXTURES / fc.RECIPES[scene]).read_text())


def _frozen(gates):
    """The proposed gates with every PENDING limit replaced and status FROZEN (a test double)."""
    frozen = copy.deepcopy(gates)
    frozen["status"] = "FROZEN"
    for scene in frozen["scenes"].values():
        for case in scene["cases"].values():
            for check in case.get("checks", []) + case.get("negative_control", {}).get("checks", []):
                if check.get("limit") == "PENDING":
                    check["limit"] = 0.5 if check["metric"] == "steps.stopped_fraction" else 10
    return frozen


def _times(end, dt):
    return np.linspace(0.0, end, round(end / dt) + 1)


def _plate_creep_speed(group, theta, g, v_s):
    """The R-R plate's regularized creep speed: its weight plus the box's tangential load on it."""
    plate, box = group["plate"], group["mass_kg"]
    on_plate = box * g * (np.sin(theta) if group["expect"] == "stick" else group["mu"] * np.cos(theta))
    ratio = (plate["mass_kg"] * g * np.sin(theta) + on_plate) / (
        plate["mu"] * (plate["mass_kg"] + box) * g * np.cos(theta)
    )
    return v_s * (1 - np.sqrt(1 - ratio))


def _e2_arrays(case, scale=1.0, creep=1.0, carrier=1.0):
    """Analytic E2 trajectories of one case's groups: exact when every factor is 1."""
    recipe = _recipe("E2")
    t = _times(recipe["end_s"], recipe["dt_s"])
    theta = np.radians(recipe["incline"]["angle_deg"])
    g, v_s = recipe["gravity_m_per_s2"], METHOD2["friction_velocity_scale"]
    by_name = {group["name"]: group for group in recipe["groups"]}
    columns, plates = [], []
    for name in recipe["cases"][case]["groups"]:
        group = by_name[name]
        mu = group["mu"]
        if group["expect"] == "slide":
            columns.append(0.5 * scale * g * (np.sin(theta) - mu * np.cos(theta)) * t * t)
        else:
            columns.append(creep * v_s * (1 - np.sqrt(1 - np.tan(theta) / mu)) * t)
        if group["kind"] == "R-R":
            plates.append(carrier * _plate_creep_speed(group, theta, g, v_s) * t)
        else:
            plates.append(np.full_like(t, np.nan))
    downhill = np.stack(columns, axis=1)
    return {
        "t": t,
        "downhill_m": downhill,
        "carrier_downhill_m": np.stack(plates, axis=1),
        "clearance_m": np.full_like(downhill, -5e-5),
    }


class _Run:
    """A synthetic run directory: a manifest whose recipe and method copies live under ``root``."""

    def __init__(self, root, scene="E1", case="lock", arrays=None, **changes):
        self.root = Path(root)
        recipe, method = fc.FIXTURE_DIR + fc.RECIPES.get(scene, fc.RECIPES["E1"]), fc.FIXTURE_DIR + fc.METHOD
        for name in (recipe, method):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes((ROOT / name).read_bytes())
        (self.root / "newton").mkdir(exist_ok=True)
        self.manifest = {
            "scene": scene,
            "case": case,
            "command": ["python", "-m", "scripts.monolithic_reference.cable_hitch", "--case", case],
            "status": "COMPLETE",
            "error": None,
            "source_root": str(self.root),
            "source_sha": HEAD,
            "source_sha_end": HEAD,
            "git_status": "",
            "git_status_end": "",
            "source_files_changed_during_run": [],
            "environment": {
                "newton": str(self.root / "newton/__init__.py"),
                "warp_path": str(self.root / ".venv/lib/warp/__init__.py"),
                "warp": "1.17.0",
            },
            "environment_variables": {"WARP_CACHE_PATH": "/cache"},
            "recipe": recipe,
            "recipe_sha256": fc._sha256(self.root / recipe),
            "method": method,
            "method_sha256": fc._sha256(self.root / method),
            "configuration": {
                "precision": "fp32",
                "device": "cuda:0",
                "use_cuda_graph": True,
                "pcg_mode": "production",
                "publish_policy": "last_accepted",
                "max_time_s": None,
                "mounts": [],
            },
            "counts": {"CONVERGED": 0, "STOPPED_ACCEPTED": 0},
            "rollbacks": [],
            **changes,
        }
        self.arrays = arrays or {}

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.arrays:
            np.savez(directory / "steps.npz", **self.arrays)
            self.manifest["records"] = "steps.npz"
        (directory / "manifest.json").write_text(json.dumps(self.manifest))
        return directory


def _steps(t, *, stopped=(), scene_arrays=None):
    n = len(t) - 1
    status = np.zeros(n, dtype=np.int8)
    status[list(stopped)] = 1
    arrays = {"t": t, "h": np.diff(t), "status": status}
    arrays.update(newton_iterations=np.ones(n), linear_iterations=np.ones(n), predictor_fallbacks=np.zeros(n))
    arrays.update(scene_arrays or {})
    counts = {"CONVERGED": int(np.sum(status == 0)), "STOPPED_ACCEPTED": int(np.sum(status == 1))}
    return arrays, counts


def _settle(recipe, clearance=-1e-6, status=0):
    """The settle arrays of an E3 record: one row per recipe settle step."""
    n = round(recipe.get("settle_s", 0.0) / recipe["dt_s"])
    return {
        "settle_status": np.full(n, status, dtype=np.int64),
        "settle_newton_iterations": np.ones(n, dtype=np.int64),
        "settle_clearance_m": np.full(n, clearance),
    }


def _committed(manifest, gates_bytes, *, recipe_status="FROZEN", method_status="FROZEN", gates_status="FROZEN"):
    """A committed_fixture double: the run's own copies are the committed files, with the given statuses."""
    table = {
        fc.RECIPES[manifest["scene"]]: (manifest["recipe_sha256"], {"status": recipe_status}),
        fc.METHOD: (manifest["method_sha256"], {"status": method_status}),
        fc.GATES: (fc.hashlib.sha256(gates_bytes).hexdigest(), {"status": gates_status}),
    }
    return lambda name, commit: table[name]


class TestRecordBindings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = _Run(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_good_record_is_trusted(self):
        self.assertEqual(fc.record_problems(self.run.manifest), [])

    def test_each_untrustworthy_record_is_refused(self):
        m = self.run.manifest
        cases = (
            ({**m, "status": "RUNNING"}, "did not finish"),
            ({k: v for k, v in m.items() if k != "source_sha_end"}, "did not finish"),
            ({**m, "source_sha": None, "source_sha_end": None}, "not a 40-character commit id"),
            ({**m, "source_sha": "abc", "source_sha_end": "abc"}, "not a 40-character commit id"),
            ({k: v for k, v in m.items() if k != "git_status"}, "no git status"),
            ({**m, "git_status": " M newton/x.py", "git_status_end": " M newton/x.py"}, "uncommitted"),
            ({**m, "source_sha_end": "f" * 40}, "changed during the run"),
            ({**m, "git_status_end": " M x.py"}, "changed during the run"),
            ({**m, "source_files_changed_during_run": ["newton/_src/solvers/monolithic/contact.py"]}, "contact.py"),
            ({k: v for k, v in m.items() if k != "source_files_changed_during_run"}, "whether source files"),
            ({**m, "environment": {"newton": "/elsewhere/newton/__init__.py"}}, "imported from"),
            ({**m, "environment": {"newton": f"{m['source_root']}/.venv/newton/__init__.py"}}, "imported from"),
            ({**m, "recipe_sha256": "0" * 64}, "differs from the copy"),
            ({**m, "method": "scripts/monolithic_reference/fixtures/missing.json"}, "missing"),
        )
        for manifest, word in cases:
            with self.subTest(word=word, keys=sorted(set(m) ^ set(manifest))):
                problems = fc.record_problems(manifest)
                self.assertTrue(any(word in p for p in problems), problems)

    def test_a_modified_recipe_byte_is_refused(self):
        path = Path(self.run.root) / self.run.manifest["recipe"]
        data = bytearray(path.read_bytes())
        data[-2] ^= 1
        path.write_bytes(bytes(data))
        (problem,) = fc.record_problems(self.run.manifest)
        self.assertIn("differs from the copy the run hashed", problem)


class TestCommitBindings(unittest.TestCase):
    """Commit bindings use a patched committed_fixture: the frozen files do not exist until users freeze them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = _Run(self.tmp.name)
        self.gates = _frozen(_gates())
        self.gates_bytes = json.dumps(self.gates).encode()
        self.evaluator = {"head": HEAD, "git_status": ""}
        self.method = json.loads((FIXTURES / fc.METHOD).read_text())["scenes"]["E1"]

    def tearDown(self):
        self.tmp.cleanup()

    def bindings(self, manifest=None, *, gates_sha256=None, evaluator=None):
        with mock.patch.object(fc, "committed_fixture", _committed(self.run.manifest, self.gates_bytes)):
            return fc.binding_problems(
                manifest or self.run.manifest,
                gates_sha256=gates_sha256 or fc.hashlib.sha256(self.gates_bytes).hexdigest(),
                evaluator=evaluator or self.evaluator,
            )

    def acceptance(self, manifest=None, *, evaluator=None, on_branch=True, **status):
        with (
            mock.patch.object(fc, "committed_fixture", _committed(self.run.manifest, self.gates_bytes, **status)),
            mock.patch.object(fc, "_contains_accepted", lambda commit, accepted: on_branch),
        ):
            return fc.acceptance_problems(
                manifest or self.run.manifest, self.gates, evaluator=evaluator or self.evaluator, method=self.method
            )

    def test_an_acceptance_run_contains_the_accepted_commit(self):
        """After the P9f merge a run on any branch that contains the accepted commit can be an acceptance run; a run
        from before it cannot (stage TT sync, user 2026-12-08)."""
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            git = (
                "git",
                "-C",
                folder,
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.invalid",
                "-c",
                "commit.gpgsign=false",
            )
            subprocess.run([*git, "init", "-q"], check=True)
            heads = []
            for name in ("before", "accepted", "merged"):
                subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", name], check=True)
                heads.append(
                    subprocess.run(
                        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
                    ).stdout.strip()
                )
            before, accepted, merged = heads
            self.assertTrue(fc._contains_accepted(merged, accepted, root=repo))
            self.assertTrue(fc._contains_accepted(accepted, accepted, root=repo))
            self.assertFalse(fc._contains_accepted(before, accepted, root=repo))
            self.assertFalse(fc._contains_accepted("0" * 40, accepted, root=repo))
        gates = json.loads((Path(fc.__file__).with_name("fixtures") / fc.GATES).read_text())
        self.assertEqual(gates.get("acceptance_commit"), "d4bd66188144687072d733864f1568cf0abb4b82")
        self.assertNotIn("acceptance_branch", gates)

    def test_acceptance_run_has_no_problem(self):
        self.assertEqual(self.bindings(), [])
        self.assertEqual(self.acceptance(), [])

    def test_each_unbound_input_is_refused(self):
        m = self.run.manifest
        cases = (
            ({"manifest": {**m, "recipe_sha256": "1" * 64}}, "not friction_e1_hitch_v1.json as committed"),
            ({"manifest": {**m, "method_sha256": "1" * 64}}, "not friction_method_frozen_v1.json as committed"),
            ({"gates_sha256": "0" * 64}, f"not {fc.GATES} as committed"),
            ({"manifest": {**m, "recipe": "scripts/monolithic_reference/fixtures/other.json"}}, "the recipe is"),
            ({"evaluator": {"head": HEAD, "git_status": " M x.py"}}, "evaluator checkout has uncommitted"),
        )
        for keywords, word in cases:
            with self.subTest(word=word):
                problems = self.bindings(**keywords)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(word, problems[0])

    def test_an_unreadable_commit_is_refused(self):
        problems = fc.binding_problems(
            {**self.run.manifest, "source_sha": "0" * 40},
            gates_sha256="0" * 64,
            evaluator={"head": "0" * 40, "git_status": ""},
        )
        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(all("cannot read" in p for p in problems), problems)

    def test_each_non_acceptance_setting_is_diagnostic(self):
        m = self.run.manifest
        config = m["configuration"]
        cases = (
            ({"recipe_status": "PROPOSED"}, "friction_e1_hitch_v1.json at"),
            ({"method_status": "PROPOSED"}, "friction_method_frozen_v1.json at"),
            ({"gates_status": "PROPOSED"}, f"{fc.GATES} at"),
            ({"evaluator": {"head": "f" * 40, "git_status": ""}}, "evaluator checkout is at"),
            ({"on_branch": False}, "does not contain the accepted commit"),
            ({"manifest": {**m, "configuration": {**config, "precision": "fp64"}}}, "precision"),
            ({"manifest": {**m, "configuration": {**config, "device": "cpu"}}}, "device"),
            ({"manifest": {**m, "configuration": {**config, "use_cuda_graph": False}}}, "use_cuda_graph"),
            ({"manifest": {**m, "configuration": {**config, "max_time_s": 1.0}}}, "max_time_s"),
            ({"manifest": {**m, "configuration": {**config, "mounts": ["wrist"]}}}, "mounts"),
            ({"manifest": {**m, "configuration": {**config, "publish_policy": "strict"}}}, "publish_policy"),
            ({"manifest": {**m, "configuration": {**config, "verbose": True}}}, "not acceptance settings"),
            ({"manifest": {**m, "environment_variables": {"WARP_MODE": "debug"}}}, "['WARP_MODE']"),
            ({"manifest": {**m, "environment_variables": {"NEWTON_RUN_X": "1"}}}, "['NEWTON_RUN_X']"),
            ({"manifest": {k: v for k, v in m.items() if k != "environment_variables"}}, "no environment variables"),
            ({"manifest": {**m, "environment": {**m["environment"], "warp_path": "/other/warp/__init__.py"}}}, "Warp"),
        )
        for keywords, word in cases:
            with self.subTest(word=word):
                problems = self.acceptance(**keywords)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(word, problems[0])

    def test_toolkit_location_variables_are_allowed(self):
        variables = {"WARP_CACHE_PATH": "/c", "CUDA_HOME": "/usr/local/cuda", "CUDA_VERSION": "12.9"}
        self.assertEqual(self.acceptance({**self.run.manifest, "environment_variables": variables}), [])

    def test_control_provenance(self):
        recipe = _recipe("E1")
        m = self.run.manifest
        control = {**m, "case": "control"}
        allowed = ["cable_friction_coefficient"]
        self.assertEqual(fc.control_problems(m, control, recipe, allowed), [])
        for change, word in (
            ({"source_sha": "b" * 40}, "source_sha"),
            ({"recipe_sha256": "2" * 64}, "recipe_sha256"),
            ({"method_sha256": "2" * 64}, "method_sha256"),
            ({"configuration": {**m["configuration"], "precision": "fp64"}}, "configuration"),
            ({"git_status": " M x.py"}, "uncommitted"),
            ({"case": "lock"}, "not another case"),
            ({"environment_variables": {"WARP_CACHE_PATH": "/cache", "WARP_MODE": "debug"}}, "environment_variables"),
            ({"environment": {**m["environment"], "warp": "1.16.0"}}, "environment"),
        ):
            with self.subTest(word=word):
                problems = fc.control_problems(m, {**control, **change}, recipe, allowed)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(word, problems[0])
        widened = copy.deepcopy(recipe)
        widened["cases"]["control"]["drag_per_s"] = 0.0
        (problem,) = fc.control_problems(m, control, widened, allowed)
        self.assertIn("drag_per_s", problem)


class TestWindow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.recipe = _recipe("E1")
        t = _times(5.0, 0.0025)
        scene = {name: np.zeros((len(t), 2)) for name in ("positions", "grips", "loads", "contact_y")}
        self.arrays, counts = _steps(t, stopped=(3,), scene_arrays=scene)
        self.manifest = _Run(self.tmp.name, counts=counts, planned_end_s=5.0).manifest

    def tearDown(self):
        self.tmp.cleanup()

    def test_complete_window(self):
        steps = fc.step_metrics(self.manifest, self.arrays, self.recipe)
        self.assertTrue(steps["window_complete"], steps["window_problem"])
        self.assertAlmostEqual(steps["stopped_fraction"], 1 / len(self.arrays["h"]))

    def test_each_broken_window_is_incomplete(self):
        a, m = self.arrays, self.manifest
        dropped = {**a, **{k: np.delete(a[k], 10, axis=0) for k in ("t", "h", "status")}}
        truncated = {k: v[:-5] for k, v in a.items()}
        bad_status = {**a, "status": np.where(np.arange(len(a["status"])) == 7, 2, a["status"])}
        rollback = {"h": 0.003, "reason": "line_search_exhausted"}
        cases = (
            (dropped, m, "add up"),
            (truncated, m, "not at the planned"),
            ({**a, "h": a["h"] * 2.0}, m, "add up"),
            ({**a, "positions": a["positions"][::2]}, m, "no positions sample"),
            ({k: v for k, v in a.items() if k != "contact_y"}, m, "no contact_y sample"),
            ({k: v for k, v in a.items() if k not in ("h", "status")}, m, "no published steps"),
            (bad_status, m, "neither CONVERGED"),
            (a, {**m, "counts": {"CONVERGED": 1, "STOPPED_ACCEPTED": 0}}, "counts disagree"),
            (a, {**m, "rollbacks": [{"t": 1.0, "h": 0.003}]}, "rollback record"),
            (a, {**m, "rollbacks": [{**rollback, "t": 1.0001}]}, "rollback record"),
            (a, {**m, "rollbacks": [{**rollback, "t": None}]}, "rollback record"),
            (a, {**m, "planned_end_s": 4.0}, "not the recipe's 5.0 s"),
        )
        for arrays, manifest, word in cases:
            with self.subTest(word=word):
                steps = fc.step_metrics(manifest, arrays, self.recipe)
                self.assertFalse(steps["window_complete"])
                self.assertIn(word, steps["window_problem"])
        on_time = {**m, "rollbacks": [{**rollback, "t": float(a["t"][400])}]}
        self.assertTrue(fc.step_metrics(on_time, a, self.recipe)["window_complete"])

    def test_failed_harness_is_incomplete_with_its_reason(self):
        manifest = {**self.manifest, "status": "FAILED", "error": "rolled back at 1.2 s for domain_violation"}
        steps = fc.step_metrics(manifest, self.arrays, self.recipe)
        self.assertFalse(steps["window_complete"])
        verdict = fc.gate_verdict({"steps": steps}, _frozen(_gates()), "E1", "control")
        names = {c["name"]: c["result"] for c in verdict["checks"]}
        self.assertEqual(names["steps.window_complete"], "FAIL")
        self.assertEqual(names["steps.error"], "FAIL")
        self.assertEqual(names["e1.passages"], "FAIL")
        self.assertEqual(verdict["verdict"], "FAIL")


def _e1_metrics(**e1):
    base = {
        "passages": [3, 2, 1],
        "end_separation_gain_mm": 12.0,
        "simultaneous_end_tension_mN": 4.0,
        "rope_overlap_mm": 0.1,
        "core_overlap_mm": 0.1,
        "centerline_bound_mm": 0.2,
        "max_released_fixture_force_N": 0.0,
        "full_load_12mN": True,
        "full_load_duration_s": 3.04,
        "min_released_turns": 0.99,
        "max_wrap_change_turns": 0.01,
        "end_turns": 0.99,
        "end_excursion_last_half_s_mm": 0.04,
        "opposing_reaction_last_half_s_mN": 12.0,
    }
    steps = {"window_complete": True, "error": None, "stopped_fraction": 0.0, "rollbacks": 0}
    return {"steps": steps, "e1": {**base, **e1}}


def _e1_control():
    return _e1_metrics(end_turns=0.04, end_excursion_last_half_s_mm=160.0)


class TestVerdict(unittest.TestCase):
    def test_pass_fail_pending_and_diagnostic(self):
        frozen = _frozen(_gates())
        verdict = fc.gate_verdict(_e1_metrics(), frozen, "E1", "lock", control=_e1_control())
        self.assertEqual(verdict["verdict"], "PASS", [c for c in verdict["checks"] if c["result"] != "PASS"])
        self.assertIn("cable-to-cable friction", verdict["negative_control"]["proves"])
        verdict = fc.gate_verdict(_e1_metrics(min_released_turns=0.79), frozen, "E1", "lock", control=_e1_control())
        self.assertEqual(verdict["verdict"], "FAIL")
        # A stopped fraction above the frozen limit (0.80) fails.
        stopped = _e1_metrics()
        stopped["steps"]["stopped_fraction"] = 0.81
        self.assertEqual(fc.gate_verdict(stopped, frozen, "E1", "lock", control=_e1_control())["verdict"], "FAIL")
        # A missing hard gate value fails, never passes.
        missing = _e1_metrics()
        del missing["e1"]["rope_overlap_mm"]
        self.assertEqual(fc.gate_verdict(missing, frozen, "E1", "lock", control=_e1_control())["verdict"], "FAIL")
        # PENDING limits are NOT_RUN in proposed gates.
        proposed = copy.deepcopy(_gates())
        proposed["status"] = "PROPOSED"
        next(c for c in proposed["scenes"]["E1"]["cases"]["lock"]["checks"] if c["metric"] == "steps.rollbacks")[
            "limit"
        ] = "PENDING"
        verdict = fc.gate_verdict(_e1_metrics(), proposed, "E1", "lock", control=_e1_control())
        self.assertEqual(verdict["gate_outcome"], "NOT_RUN")
        # Any configuration issue makes the verdict DIAGNOSTIC; the gate outcome is kept.
        for metrics, outcome in ((_e1_metrics(), "PASS"), (_e1_metrics(passages=[3, 2]), "FAIL")):
            verdict = fc.gate_verdict(
                metrics, frozen, "E1", "lock", control=_e1_control(), configuration_issues=["precision"]
            )
            self.assertEqual((verdict["verdict"], verdict["gate_outcome"]), ("DIAGNOSTIC", outcome))

    def test_negative_control(self):
        frozen = _frozen(_gates())
        results = lambda v: {c["name"]: c["result"] for c in v["checks"]}  # noqa: E731
        verdict = fc.gate_verdict(_e1_metrics(), frozen, "E1", "lock")
        self.assertEqual(results(verdict)["negative_control"], "FAIL")
        self.assertFalse(verdict["negative_control"]["judged"])
        # A control that keeps its wrap does not show that friction holds the hitch.
        verdict = fc.gate_verdict(_e1_metrics(), frozen, "E1", "lock", control=_e1_metrics())
        self.assertEqual(results(verdict)["control.e1.end_turns"], "FAIL")
        # A control that never formed the hitch fails formation; an incomplete control fails its window.
        unformed = _e1_control()
        unformed["e1"]["passages"] = []
        self.assertEqual(
            results(fc.gate_verdict(_e1_metrics(), frozen, "E1", "lock", control=unformed))["control.e1.passages"],
            "FAIL",
        )
        incomplete = _e1_control()
        incomplete["steps"]["window_complete"] = False
        verdict = fc.gate_verdict(_e1_metrics(), frozen, "E1", "lock", control=incomplete)
        self.assertEqual(results(verdict)["control.steps.window_complete"], "FAIL")

    def test_gates_the_verdict_cannot_judge_are_errors(self):
        gates = _frozen(_gates())
        lock = lambda g: g["scenes"]["E1"]["cases"]["lock"]  # noqa: E731
        reaction = lambda g: next(c for c in lock(g)["checks"] if c["op"] == "within")  # noqa: E731
        for change, word in (
            (lambda g: g.update(extra=1), "top-level keys"),
            (lambda g: g["scenes"]["E1"].update(checks=[]), "Gates E1 have keys"),
            (lambda g: lock(g).update(extra=1), "keys the verdict"),
            (lambda g: lock(g)["negative_control"].pop("proves"), "negative_control needs"),
            (lambda g: lock(g)["checks"][0].update(op="~"), "cannot judge"),
            (lambda g: lock(g)["checks"][0].update(units="mm"), "cannot judge"),
            (lambda g: lock(g)["checks"][0].update(scale_of="e1.end_turns"), "either a limit or scale_of"),
            (lambda g: reaction(g).update(limit=[10.8]), "'within' needs"),
            (lambda g: reaction(g).update(limit=[10.8, "PENDING"]), "PENDING"),
            (lambda g: lock(g)["checks"][0].update(limit="PENDING"), "PENDING"),
            (lambda g: g.update(status="DRAFT"), "neither FROZEN"),
        ):
            with self.subTest(word=word):
                broken = copy.deepcopy(gates)
                change(broken)
                with self.assertRaisesRegex(ValueError, word):
                    fc.validate_gates(broken)


class TestRates(unittest.TestCase):
    """E2 and E3 measurements on analytic trajectories: exact ones pass, a 10% error fails."""

    def setUp(self):
        self.e2, self.e3 = _recipe("E2"), _recipe("E3")

    def checks(self, scene, case, prefix):
        gates = _frozen(_gates())["scenes"][scene]["cases"][case]["checks"]
        return [c for c in gates if c["metric"].startswith(prefix)]

    def test_e2_groups(self):
        for case in ("material", "material_stack_slide"):
            gates = self.checks("E2", case, "e2.")
            exact = {"e2": fc.evaluate_e2(_e2_arrays(case), self.e2, METHOD2, case)}
            with self.subTest(case=case):
                self.assertTrue(all(r["result"] == "PASS" for r in fc.judge(gates, exact)), fc.judge(gates, exact))
            wrong = (
                (_e2_arrays(case, scale=1.1), "acceleration"),
                (_e2_arrays(case, creep=3.0), ".creep_m"),
                (_e2_arrays(case, carrier=3.0), "carrier_creep"),
            )
            for arrays, word in wrong:
                results = fc.judge(gates, {"e2": fc.evaluate_e2(arrays, self.e2, METHOD2, case)})
                failed = [r["name"] for r in results if r["result"] == "FAIL"]
                expected = any(word in c["metric"] for c in gates)
                with self.subTest(case=case, word=word):
                    self.assertEqual(bool(failed), expected, failed)
                    self.assertTrue(all(word in n for n in failed), failed)

    def test_plate_creep_matches_hand_computed_values(self):
        """Hand values: stick ratio tan(20 deg)/0.9; slide ratio (0.5 sin + 0.05*0.33 cos)/(0.9*0.55 cos)."""
        groups = fc.evaluate_e2(_e2_arrays("material"), self.e2, METHOD2, "material")["groups"]
        self.assertAlmostEqual(groups["stack_stick"]["carrier_creep_analytic_m"], 2.282561e-4, delta=1e-9)
        case = "material_stack_slide"
        groups = fc.evaluate_e2(_e2_arrays(case), self.e2, METHOD2, case)["groups"]
        self.assertAlmostEqual(groups["stack_slide"]["carrier_creep_analytic_m"], 2.260362e-4, delta=1e-9)

    def test_a_plate_that_cannot_hold_is_a_recipe_error(self):
        recipe = copy.deepcopy(self.e2)
        next(g for g in recipe["groups"] if g["name"] == "stack_stick")["plate"]["mu"] = 0.3
        with self.assertRaisesRegex(ValueError, "plate cannot hold"):
            fc.evaluate_e2(_e2_arrays("material"), recipe, METHOD2, "material")

    def test_e2_rejects_a_group_whose_expectation_contradicts_its_mu(self):
        recipe = copy.deepcopy(self.e2)
        recipe["groups"][0]["mu"] = 0.1
        with self.assertRaisesRegex(ValueError, "rigid_stick"):
            fc.evaluate_e2(_e2_arrays("material"), recipe, METHOD2, "material")

    def spin(self, case, scale=1.0):
        spec = self.e3["cases"][case]
        body = self.e3["bodies"][spec["body"]]
        g, omega_s = self.e3["gravity_m_per_s2"], METHOD3["angular_friction_velocity_scale"]
        lever = body.get("face_lever_factor", 0) * spec["mu"] * body["radius_m"]
        alpha = scale * body["mass_kg"] * g * (spec["mu_torsional_m"] + lever) / body["spin_inertia_kg_m2"]
        t = _times(spec["end_s"], self.e3["dt_s"])
        omega = np.maximum(spec["omega0_rad_per_s"] - alpha * t, 0.5 * omega_s)
        return {"t": t, "spin_rate": omega, "clearance_m": np.zeros_like(t)}

    def roll(self, case, scale=1.0):
        spec, body = self.e3["cases"][case], self.e3["bodies"]["sphere"]
        m, r, g = body["mass_kg"], body["radius_m"], self.e3["gravity_m_per_s2"]
        theta = np.radians(spec["incline_deg"])
        t = _times(spec["end_s"], self.e3["dt_s"])
        drive, resist = m * g * np.sin(theta) * r * r, spec["mu_rolling_m"] * m * g * np.cos(theta) * r
        if case == "incline_hold":
            omega_s = METHOD3["angular_friction_velocity_scale"]
            x = scale * omega_s * (1 - np.sqrt(1 - drive / resist)) * r * t
        else:
            a = (drive - resist) if case == "incline_roll" else -resist
            x = spec["speed0_m_per_s"] * t + 0.5 * scale * a / (body["roll_inertia_kg_m2"] + m * r * r) * t * t
        return {"t": t, "downhill_m": x, "clearance_m": np.zeros_like(t)}

    def test_e3_cases(self):
        for case in ("spin_sphere", "spin_disc", "spin_disc_face", "roll", "incline_roll", "incline_hold"):
            build = self.spin if case.startswith("spin") else self.roll
            off = 3.0 if case == "incline_hold" else 0.9 if case.startswith("spin") else 1.1
            checks = self.checks("E3", case, "e3.")
            exact = fc.judge(checks, {"e3": fc.evaluate_e3(build(case), self.e3, METHOD3, case)})
            wrong = fc.judge(checks, {"e3": fc.evaluate_e3(build(case, off), self.e3, METHOD3, case)})
            with self.subTest(case=case):
                self.assertTrue(all(r["result"] == "PASS" for r in exact), exact)
                self.assertIn("FAIL", {r["result"] for r in wrong}, wrong)
        # Without omega_s (decision U5 open) the torsion rates cannot be judged: FAIL, not PASS.
        pending = {"e3": fc.evaluate_e3(self.spin("spin_sphere"), self.e3, {}, "spin_sphere")}
        self.assertIn("FAIL", {r["result"] for r in fc.judge(self.checks("E3", "spin_sphere", "e3."), pending)})

    def test_nonfinite_clearance_fails_the_penetration_gate(self):
        """A nonfinite clearance sample (in the record or the E3 settle) leaves the penetration unmeasured: its gate
        FAILs rather than reading the sample as no penetration."""
        checks = [c for c in self.checks("E3", "spin_sphere", "e3.") if c["metric"] == "e3.penetration_m"]
        arrays = self.spin("spin_sphere")
        recorded = {**arrays, "clearance_m": np.where(np.arange(len(arrays["t"])) == 3, np.nan, arrays["clearance_m"])}
        settled = {**arrays, **_settle(self.e3)}
        settled["settle_clearance_m"][4] = np.nan
        for name, values in (("record", recorded), ("settle", settled)):
            with self.subTest(source=name):
                measured = {"e3": fc.evaluate_e3(values, self.e3, METHOD3, "spin_sphere")}
                self.assertIsNone(measured["e3"]["penetration_m"])
                self.assertEqual(fc.judge(checks, measured)[0]["result"], "FAIL")
        e2 = _e2_arrays("material")
        e2["clearance_m"] = e2["clearance_m"].copy()
        e2["clearance_m"][5, 0] = np.nan
        group = fc.evaluate_e2(e2, self.e2, METHOD2, "material")["groups"]
        first = next(iter(group))
        self.assertIsNone(group[first]["penetration_m"])

    def test_e3_settle_is_judged(self):
        """The recipe's settle precedes the record: its clearance counts toward the penetration, and a record whose
        settle steps are missing or did not converge is not a complete window."""
        arrays = self.spin("spin_sphere")
        self.assertEqual(fc.evaluate_e3(arrays, self.e3, METHOD3, "spin_sphere")["penetration_m"], 0.0)
        deep = {**arrays, **_settle(self.e3, clearance=-2e-4)}
        self.assertAlmostEqual(fc.evaluate_e3(deep, self.e3, METHOD3, "spin_sphere")["penetration_m"], 2e-4)
        checks = [c for c in self.checks("E3", "spin_sphere", "e3.") if c["metric"] == "e3.penetration_m"]
        measured = {"e3": fc.evaluate_e3(deep, self.e3, METHOD3, "spin_sphere")}
        self.assertEqual(fc.judge(checks, measured)[0]["result"], "FAIL")
        end = self.e3["cases"]["spin_sphere"]["end_s"]
        for settle, problem in (
            (_settle(self.e3), None),
            ({}, "0 settle steps, not the recipe's 25"),
            (_settle(self.e3, status=1), "a settle step did not converge"),
        ):
            with self.subTest(problem=problem):
                steps, counts = _steps(arrays["t"], scene_arrays={**arrays, **settle})
                manifest = {"scene": "E3", "case": "spin_sphere", "status": "COMPLETE", "planned_end_s": end}
                manifest.update(counts=counts, rollbacks=[], settle_steps=len(settle.get("settle_status", ())))
                metrics = fc.step_metrics(manifest, steps, self.e3)
                self.assertEqual(metrics["window_complete"], problem is None, metrics["window_problem"])
                if problem:
                    self.assertIn(problem, metrics["window_problem"])

    def test_negative_controls(self):
        frozen = _frozen(_gates())["scenes"]["E3"]["cases"]
        for case, arrays, parent in (
            ("spin_sphere_off", self.spin("spin_sphere_off"), "spin_sphere"),
            ("roll_off", self.roll("roll_off"), "roll"),
        ):
            checks = frozen[parent]["negative_control"]["checks"]
            measured = {"e3": fc.evaluate_e3(arrays, self.e3, METHOD3, case)}
            with self.subTest(case=case):
                self.assertEqual(fc.judge(checks, measured)[0]["result"], "PASS")
        # A control that decelerates as much as the run does not show that the term is what stops it.
        decelerating = {"e3": fc.evaluate_e3(self.spin("spin_sphere"), self.e3, METHOD3, "spin_sphere_off")}
        checks = frozen["spin_sphere"]["negative_control"]["checks"]
        self.assertEqual(fc.judge(checks, decelerating)[0]["result"], "FAIL")

    def test_every_gate_metric_is_measured(self):
        """Each gate path resolves in the evaluator output of its case, so no check reads a missing key."""
        steps = {"steps": {"window_complete": True, "error": None, "stopped_fraction": 0.0, "rollbacks": 0}}
        for scene, spec in _gates()["scenes"].items():
            for case, case_spec in spec["cases"].items():
                if scene == "E1":
                    metrics, control = _e1_metrics(), _e1_control()
                elif scene == "E2":
                    metrics = {**steps, "e2": fc.evaluate_e2(_e2_arrays(case), self.e2, METHOD2, case)}
                    control = None
                else:
                    build = self.spin if case.startswith("spin") else self.roll
                    metrics = {**steps, "e3": fc.evaluate_e3(build(case), self.e3, METHOD3, case)}
                    other = case_spec.get("negative_control", {}).get("case")
                    control = other and {**steps, "e3": fc.evaluate_e3(build(other), self.e3, METHOD3, other)}
                for check in case_spec.get("checks", []):
                    for path in filter(None, (check["metric"], check.get("scale_of"))):
                        with self.subTest(scene=scene, case=case, path=path):
                            self.assertIsNotNone(fc._lookup(metrics, path))
                for check in case_spec.get("negative_control", {}).get("checks", []):
                    with self.subTest(scene=scene, case=case, control=check["metric"]):
                        self.assertIsNotNone(fc._lookup(control, check["metric"]))


class TestInclineScene(unittest.TestCase):
    """The E2 scene reports what the analytic rates describe (CPU construction only, no stepping)."""

    def test_stack_group_is_measured_relative_to_its_plate(self):
        import warp as wp  # noqa: PLC0415

        from scripts.monolithic_reference.friction_incline_scene import FrictionInclineScene  # noqa: PLC0415

        method = json.loads((FIXTURES / fc.METHOD).read_text())["scenes"]["E2"]
        scene = FrictionInclineScene(_recipe("E2"), method, case="global", device="cpu", precision="fp64")
        column = scene.recipe["cases"]["global"]["groups"].index("stack_stick")
        kind, (box, plate) = scene.tracked[column]
        self.assertEqual(kind, "relative")
        self.assertTrue(np.isnan(scene.carrier_downhill_m()[0]))
        # body_q is float32: positions near 0.3 m round to about 3e-8 m.
        for body, box_m, plate_m in ((plate, -1e-3, 1e-3), (box, 0.0, 1e-3)):
            q = scene.state.body_q.numpy()
            q[body, :3] += 1e-3 * scene.downhill
            scene.state.body_q.assign(wp.array(q, dtype=scene.state.body_q.dtype, device="cpu"))
            with self.subTest(body=body):
                self.assertAlmostEqual(scene.downhill_m()[column], box_m, delta=1e-7)
                self.assertAlmostEqual(scene.carrier_downhill_m()[column], plate_m, delta=1e-7)

    def test_material_mode_sets_every_group_pair(self):
        """Material mode: each group's contact pairs carry the recipe coefficients (P9f PR2), angular friction off."""
        from scripts.monolithic_reference.friction_incline_scene import FrictionInclineScene  # noqa: PLC0415

        method = json.loads((FIXTURES / fc.METHOD).read_text())["scenes"]["E2"]
        recipe = _recipe("E2")
        for case in ("material", "material_stack_slide"):
            scene = FrictionInclineScene(recipe, method, case=case, device="cpu", precision="fp64")
            batch = scene.solver._contact._batch
            sources, targets = batch.all_samples.sources.numpy(), batch.all_samples.targets.numpy()
            mu = batch.all_samples.mu.numpy()
            groups = {g["name"]: g for g in recipe["groups"]}
            expected = set()
            for name in recipe["cases"][case]["groups"]:
                group = groups[name]
                expected.add(group["mu"])
                if "plate" in group:
                    expected.add(group["plate"]["mu"])
            with self.subTest(case=case):
                np.testing.assert_array_equal(scene.model.shape_material_mu_torsional.numpy(), 0.0)
                np.testing.assert_array_equal(scene.model.shape_material_mu_rolling.numpy(), 0.0)
                # Samples on the incline (shape 0) or on a plate carry a recipe coefficient; the rest are frictionless.
                loaded = mu[mu > 0]
                self.assertEqual(set(np.round(loaded, 12).tolist()), expected)
                if case == "material":
                    # The two tet blocks are tet bodies 0 and 1, each with its own coefficient on the incline.
                    faces = batch.all_samples.faces.numpy()
                    tet = (sources == -1) & (targets == 0)
                    body = np.asarray(scene.solver._actors.face_tet)[faces[tet]]
                    np.testing.assert_array_equal(mu[tet][body == 0], groups["tet_slide"]["mu"])
                    np.testing.assert_array_equal(mu[tet][body == 1], groups["tet_stick"]["mu"])
                    self.assertEqual(set(body.tolist()), {0, 1})


class TestTraceReplay(unittest.TestCase):
    """The X2 floating-hand replay counts attempts, so rollbacks neither hang it nor cut the last step."""

    def replay(self, rollbacks):
        from scripts.monolithic_reference import feature_off_trace  # noqa: PLC0415

        class Scene:
            def __init__(self, *args, **kwargs):
                self.steps, self.solver, self.state, self.left = 0, "solver", "state", rollbacks

            def step(self):
                if self.left:
                    self.left -= 1
                else:
                    self.steps += 1

        with (
            mock.patch("scripts.monolithic_reference.floating_hand_scenes.FloatingHandScene", Scene),
            mock.patch("scripts.monolithic_reference.floating_hand_scenes.load_recipe", lambda path: {}),
        ):
            return feature_off_trace._floating_self("cuda:0", "fp32", True)

    def test_replay_bound(self):
        start = json.loads((FIXTURES / "floating_hand_fixed_fist_self_v1.json").read_text())["window_steps"][0]
        self.assertEqual(self.replay(0)[:2], ("solver", "state"))
        # Reaching the start on the last allowed attempt (start rollbacks, then start steps) still succeeds.
        self.assertEqual(self.replay(start)[:2], ("solver", "state"))
        with self.assertRaisesRegex(RuntimeError, "reached step"):
            self.replay(start + 1)


class TestCommandLine(unittest.TestCase):
    """End to end on run directories: REFUSED, FAIL, PASS and DIAGNOSTIC, and the README generator."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, run_dir, *extra, manifest, frozen=False):
        gates_path = FIXTURES / fc.GATES
        if frozen:
            gates_path = self.dir / "gates.json"
            gates_path.write_text(json.dumps(_frozen(_gates())))
        status = "FROZEN" if frozen else "PROPOSED"
        committed = _committed(
            manifest, gates_path.read_bytes(), recipe_status=status, method_status=status, gates_status=status
        )
        with (
            mock.patch("sys.stdout"),
            mock.patch.object(fc, "committed_fixture", committed),
            mock.patch.object(fc, "_contains_accepted", lambda commit, accepted: True),
            mock.patch.object(fc, "evaluator_identity", lambda: {"head": HEAD, "git_status": ""}),
        ):
            code = fc.main([str(run_dir), "--gates", str(gates_path), *extra])
        return code, json.loads((run_dir / "verdict.json").read_text())

    def e2_run(self, name, case="material", **factors):
        arrays = _e2_arrays(case, **factors)
        steps, counts = _steps(arrays["t"], scene_arrays=arrays)
        run = _Run(self.dir / "src", scene="E2", case=case, arrays=steps, counts=counts, planned_end_s=1.2)
        return run, run.write(self.dir / name)

    def test_pass_fail_and_diagnostic_on_run_directories(self):
        run, run_dir = self.e2_run("exact")
        code, verdict = self.run_main(run_dir, manifest=run.manifest, frozen=True)
        failing = [c for c in verdict["checks"] if c["result"] != "PASS"]
        self.assertEqual((code, verdict["verdict"]), (0, "PASS"), failing)
        self.assertEqual(verdict["run"]["newton"], run.manifest["environment"]["newton"])
        self.assertEqual(verdict["run"]["source_root"], run.manifest["source_root"])
        self.assertEqual(verdict["run"]["manifest_sha256"], fc._sha256(run_dir / "manifest.json"))
        self.assertEqual(verdict["evaluator"]["criteria_sha256"], fc._sha256(fc.__file__))
        run, run_dir = self.e2_run("fast", scale=1.1)
        code, verdict = self.run_main(run_dir, manifest=run.manifest, frozen=True)
        self.assertEqual((code, verdict["verdict"]), (1, "FAIL"))
        run, run_dir = self.e2_run("proposed")
        code, verdict = self.run_main(run_dir, manifest=run.manifest)
        self.assertEqual((code, verdict["verdict"], verdict["gate_outcome"]), (1, "DIAGNOSTIC", "PASS"))
        self.assertTrue(any("PROPOSED" in p for p in verdict["configuration_issues"]), verdict)
        readme = friction_report.report([self.dir / "exact", self.dir / "fast", self.dir / "proposed"])
        self.assertIn("**Verdict: PASS**", readme)
        self.assertIn("**Verdict: FAIL**", readme)
        self.assertIn("**Verdict: DIAGNOSTIC** (gates: PASS)", readme)
        self.assertIn("| `e2.groups.rigid_slide.acceleration_relative_error` |", readme)
        self.assertIn("CONVERGED 600, STOPPED_ACCEPTED 0", readme)

    def test_refused(self):
        run, _ = self.e2_run("base")
        dirty = _Run(self.dir / "src", scene="E2", case="material", git_status=" M x.py", git_status_end=" M x.py")
        unfinished = _Run(self.dir / "src", scene="E2", case="material", status="RUNNING")
        del unfinished.manifest["source_sha_end"]
        unknown = _Run(self.dir / "src", scene="E9", case="material")
        uncovered = _Run(self.dir / "src", scene="E2", case="global")
        for name, other, word in (
            ("dirty", dirty, "uncommitted"),
            ("unfinished", unfinished, "did not finish"),
            ("unknown", unknown, "scene 'E9'"),
            ("uncovered", uncovered, "no case E2/global"),
        ):
            with self.subTest(word=word):
                code, verdict = self.run_main(other.write(self.dir / name), manifest=run.manifest)
                self.assertEqual((code, verdict["verdict"]), (3, "REFUSED"))
                self.assertTrue(any(word in r for r in verdict["reasons"]), verdict["reasons"])
        # A control for a case without a negative control is refused, not ignored.
        _, run_dir = self.e2_run("again")
        code, verdict = self.run_main(run_dir, "--control", str(self.dir / "base"), manifest=run.manifest)
        self.assertEqual(verdict["verdict"], "REFUSED")
        self.assertIn("no negative control", verdict["reasons"][0])

    def test_control_identity_and_environment(self):
        """A bound control's identity is in the verdict; a control from another environment is refused."""
        e3 = _recipe("E3")
        arrays = {}
        for case in ("spin_sphere", "spin_sphere_off"):
            t = _times(e3["cases"][case]["end_s"], e3["dt_s"])
            spin = np.full_like(t, e3["cases"][case]["omega0_rad_per_s"])
            arrays[case] = _steps(t, scene_arrays={"spin_rate": spin, "clearance_m": np.zeros_like(t), **_settle(e3)})
        main = _Run(self.dir / "src", scene="E3", case="spin_sphere", arrays=arrays["spin_sphere"][0])
        settle = len(_settle(e3)["settle_status"])
        main.manifest.update(
            counts=arrays["spin_sphere"][1], planned_end_s=e3["cases"]["spin_sphere"]["end_s"], settle_steps=settle
        )
        control = _Run(self.dir / "src", scene="E3", case="spin_sphere_off", arrays=arrays["spin_sphere_off"][0])
        control.manifest.update(
            counts=arrays["spin_sphere_off"][1],
            planned_end_s=e3["cases"]["spin_sphere_off"]["end_s"],
            settle_steps=settle,
        )
        control_dir = control.write(self.dir / "control")
        run_dir = main.write(self.dir / "run")
        code, verdict = self.run_main(run_dir, "--control", str(control_dir), manifest=main.manifest, frozen=True)
        self.assertIn(verdict["verdict"], ("PASS", "FAIL"))
        self.assertEqual(verdict["control_run"]["manifest_sha256"], fc._sha256(control_dir / "manifest.json"))
        self.assertEqual(verdict["control_run"]["newton"], control.manifest["environment"]["newton"])
        self.assertEqual(verdict["control_run"]["case"], "spin_sphere_off")
        control.manifest["environment_variables"] = {"WARP_CACHE_PATH": "/cache", "WARP_MODE": "debug"}
        other_dir = control.write(self.dir / "control-debug")
        code, verdict = self.run_main(run_dir, "--control", str(other_dir), manifest=main.manifest, frozen=True)
        self.assertEqual((code, verdict["verdict"]), (3, "REFUSED"))
        self.assertTrue(any("environment_variables differs" in r for r in verdict["reasons"]), verdict["reasons"])

    def test_inconsistent_recipe_is_refused(self):
        run, _ = self.e2_run("base")
        recipe_path = Path(run.manifest["source_root"]) / run.manifest["recipe"]
        recipe = json.loads(recipe_path.read_text())
        next(g for g in recipe["groups"] if g["name"] == "stack_stick")["plate"]["mu"] = 0.2
        recipe_path.write_text(json.dumps(recipe))
        run.manifest["recipe_sha256"] = fc._sha256(recipe_path)
        code, verdict = self.run_main(run.write(self.dir / "inconsistent"), manifest=run.manifest)
        self.assertEqual((code, verdict["verdict"]), (3, "REFUSED"))
        self.assertIn("plate cannot hold", verdict["reasons"][0])

    def test_report_lists_measurements_and_media(self):
        run, run_dir = self.e2_run("measured")
        _, verdict = self.run_main(run_dir, manifest=run.manifest)
        self.assertEqual(verdict["criteria_json_sha256"], fc._sha256(run_dir / "criteria.json"))
        text = friction_report.report([run_dir])
        self.assertIn("### Measurements", text)
        self.assertIn("| rigid_stick | stick |", text)
        self.assertIn("No media in this run directory", text)
        (run_dir / "media").mkdir()
        (run_dir / "media" / "incline.mp4").write_bytes(b"")
        self.assertIn("- [incline.mp4](media/incline.mp4)", friction_report.report([run_dir]))
        # A criteria.json the verdict did not judge is not shown.
        (run_dir / "criteria.json").write_text(json.dumps({"steps": {}, "e2": {"groups": {}}}))
        text = friction_report.report([run_dir])
        self.assertIn("`criteria.json` is not shown: it is not the judged one", text)
        self.assertNotIn("| rigid_stick | stick |", text)
        (run_dir / "criteria.json").unlink()
        self.assertIn("No `criteria.json`.", friction_report.report([run_dir]))
        (run_dir / "criteria.json").write_text("{}")
        verdict.pop("criteria_json_sha256")
        (run_dir / "verdict.json").write_text(json.dumps(verdict))
        self.assertIn("`criteria.json` is not shown: an older judge did not bind it", friction_report.report([run_dir]))
        manifest = {
            "scene": "E3",
            "settle_steps": 25,
            "angular_pairs": {"shapes": [[1, 0]], "mu": [[0.0002, 0.0]]},
        }
        lines = friction_report._analysis(manifest, {"e3": {"kind": "spin", "deceleration_relative_error": 0.001}})
        self.assertIn("| settle steps | 25 |", lines)
        self.assertIn("| deceleration_relative_error | 0.001 |", lines)
        self.assertTrue(any("[[1, 0]]" in line for line in lines))

    def test_report_marks_stale_refused_and_unjudged_runs(self):
        run, run_dir = self.e2_run("judged")
        self.run_main(run_dir, manifest=run.manifest)
        self.assertNotIn("stale verdict", friction_report.report([run_dir]))
        manifest = json.loads((run_dir / "manifest.json").read_text())
        manifest["total_seconds"] = 1.0
        (run_dir / "manifest.json").write_text(json.dumps(manifest))
        self.assertIn("stale verdict", friction_report.report([run_dir]))
        dirty = _Run(self.dir / "src", scene="E2", case="material", git_status=" M x.py", git_status_end=" M x.py")
        dirty_dir = dirty.write(self.dir / "dirty")
        self.run_main(dirty_dir, manifest=run.manifest)
        self.assertIn("**Verdict: REFUSED**", friction_report.report([dirty_dir]))
        _, fresh = self.e2_run("unjudged")
        self.assertIn("no `verdict.json`", friction_report.report([fresh]))

    def test_only_recipe_errors_are_reported_as_recipe_errors(self):
        run, run_dir = self.e2_run("crash")
        self.run_main(run_dir, manifest=run.manifest)
        self.assertTrue((run_dir / "verdict.json").is_file())
        with mock.patch.object(fc, "evaluate", side_effect=ValueError("array of sample 0")):
            with self.assertRaisesRegex(ValueError, "array of sample 0"):
                self.run_main(run_dir, manifest=run.manifest)
        # The crashed re-judge leaves no earlier verdict or criteria in place; they are kept aside.
        self.assertFalse((run_dir / "verdict.json").exists())
        self.assertFalse((run_dir / "criteria.json").exists())
        self.assertTrue((run_dir / "verdict.previous.json").is_file())

    def test_every_earlier_judgement_is_kept(self):
        """Re-judging twice keeps both earlier generations: the original verdict is never overwritten."""
        run, run_dir = self.e2_run("rejudged")
        verdicts = []
        for _ in range(3):
            self.run_main(run_dir, manifest=run.manifest)
            verdicts.append((run_dir / "verdict.json").read_bytes())
            # Mark each generation so a later move cannot pass for an earlier one.
            marked = {**json.loads(verdicts[-1]), "generation": len(verdicts)}
            verdicts[-1] = json.dumps(marked).encode()
            (run_dir / "verdict.json").write_bytes(verdicts[-1])
        self.assertEqual((run_dir / "verdict.previous.json").read_bytes(), verdicts[0])
        self.assertEqual((run_dir / "verdict.previous.2.json").read_bytes(), verdicts[1])
        self.assertEqual((run_dir / "verdict.json").read_bytes(), verdicts[2])
        self.assertTrue((run_dir / "criteria.previous.2.json").is_file())

    def test_kept_generations_pair_verdict_and_criteria(self):
        """A refusal (verdict only) between two judgements: each kept verdict sits beside its own criteria."""
        run, run_dir = self.e2_run("paired")
        manifest_path = run_dir / "manifest.json"
        clean = manifest_path.read_text()
        dirty = json.dumps({**json.loads(clean), "git_status": " M x.py"})
        written = []
        for text in (clean, dirty, clean, clean):
            manifest_path.write_text(text)
            self.run_main(run_dir, manifest=run.manifest)
            criteria = run_dir / "criteria.json"
            written.append(
                ((run_dir / "verdict.json").read_bytes(), criteria.read_bytes() if criteria.exists() else None)
            )
        self.assertEqual(json.loads(written[1][0])["verdict"], "REFUSED")
        self.assertIsNone(written[1][1])
        for generation, (verdict, criteria) in enumerate(written[:3], start=1):
            suffix = ".previous.json" if generation == 1 else f".previous.{generation}.json"
            with self.subTest(generation=generation):
                self.assertEqual((run_dir / f"verdict{suffix}").read_bytes(), verdict)
                kept = run_dir / f"criteria{suffix}"
                self.assertEqual(kept.read_bytes() if kept.exists() else None, criteria)
        # A deleted earlier generation does not let a newer judgement number below an older one.
        (run_dir / "verdict.previous.json").unlink()
        (run_dir / "criteria.previous.json").unlink()
        self.run_main(run_dir, manifest=run.manifest)
        self.assertEqual((run_dir / "verdict.previous.4.json").read_bytes(), written[3][0])
        self.assertEqual((run_dir / "criteria.previous.4.json").read_bytes(), written[3][1])
        self.assertFalse((run_dir / "verdict.previous.json").exists())

    def test_unrecognized_kept_judgement_is_named(self):
        run, run_dir = self.e2_run("odd")
        self.run_main(run_dir, manifest=run.manifest)
        (run_dir / "verdict.previous.old.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "verdict.previous.old.json"):
            self.run_main(run_dir, manifest=run.manifest)

    def test_report_labels_a_verdict_without_a_manifest_hash(self):
        run, run_dir = self.e2_run("old")
        self.run_main(run_dir, manifest=run.manifest)
        verdict = json.loads((run_dir / "verdict.json").read_text())
        del verdict["run"]["manifest_sha256"]
        (run_dir / "verdict.json").write_text(json.dumps(verdict))
        readme = friction_report.report([run_dir])
        self.assertIn("does not bind a manifest hash", readme)
        self.assertIn("**Verdict: DIAGNOSTIC**", readme)
        self.assertNotIn("stale verdict", readme)

    def test_a_control_from_another_commit_is_refused(self):
        lock = _Run(self.dir / "src", case="lock", planned_end_s=5.0)
        other = {"source_sha": "b" * 40, "source_sha_end": "b" * 40}
        control = _Run(self.dir / "src", case="control", planned_end_s=5.0, **other)
        control_dir = control.write(self.dir / "control")
        lock_dir = lock.write(self.dir / "lock")
        code, verdict = self.run_main(lock_dir, "--control", str(control_dir), manifest=lock.manifest)
        self.assertEqual((code, verdict["verdict"]), (3, "REFUSED"))
        self.assertTrue(any("control: the control run's source_sha differs" in r for r in verdict["reasons"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
