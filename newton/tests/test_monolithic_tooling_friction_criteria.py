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

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "scripts/monolithic_reference/fixtures"
HEAD = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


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


class _Run:
    """A synthetic run directory: a manifest whose recipe and method copies live under ``root``."""

    def __init__(self, root, scene="E1", case="lock", arrays=None, **changes):
        self.root = Path(root)
        recipe, method = fc.FIXTURE_DIR + fc.RECIPES[scene], fc.FIXTURE_DIR + fc.METHOD
        for name in (recipe, method):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes((ROOT / name).read_bytes())
        (self.root / "newton").mkdir(exist_ok=True)
        self.manifest = {
            "scene": scene,
            "case": case,
            "status": "COMPLETE",
            "error": None,
            "source_root": str(self.root),
            "source_sha": HEAD,
            "source_sha_end": HEAD,
            "git_status": "",
            "git_status_end": "",
            "source_files_changed_during_run": [],
            "environment": {"newton": str(self.root / "newton/__init__.py")},
            "recipe": recipe,
            "recipe_sha256": fc._sha256(self.root / recipe),
            "method": method,
            "method_sha256": fc._sha256(self.root / method),
            "configuration": {
                "precision": "fp32",
                "device": "cuda:0",
                "use_cuda_graph": True,
                "pcg_mode": "production",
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


def _steps(end, dt, *, stopped=(), scene_arrays=()):
    n = round(end / dt)
    t = np.linspace(0.0, end, n + 1)
    status = np.zeros(n, dtype=np.int8)
    status[list(stopped)] = 1
    arrays = {"t": t, "h": np.diff(t), "status": status}
    arrays.update(newton_iterations=np.ones(n), linear_iterations=np.ones(n), predictor_fallbacks=np.zeros(n))
    for name in scene_arrays:
        arrays[name] = np.zeros((n + 1, 2))
    counts = {"CONVERGED": int(np.sum(status == 0)), "STOPPED_ACCEPTED": int(np.sum(status == 1))}
    return arrays, counts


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
            mock.patch.object(fc, "_on_branch", lambda commit, branch: on_branch),
        ):
            return fc.acceptance_problems(
                manifest or self.run.manifest, self.gates, evaluator=evaluator or self.evaluator
            )

    def test_acceptance_run_has_no_problem(self):
        self.assertEqual(self.bindings(), [])
        self.assertEqual(self.acceptance(), [])

    def test_each_unbound_input_is_refused(self):
        m = self.run.manifest
        cases = (
            ({"manifest": {**m, "recipe_sha256": "1" * 64}}, "not friction_e1_hitch_v1.json as committed"),
            ({"manifest": {**m, "method_sha256": "1" * 64}}, "not friction_method_frozen_v1.json as committed"),
            ({"gates_sha256": "0" * 64}, "not friction_gates_frozen_v1.json as committed"),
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
            ({"gates_status": "PROPOSED"}, "friction_gates_frozen_v1.json at"),
            ({"evaluator": {"head": "f" * 40, "git_status": ""}}, "evaluator checkout is at"),
            ({"on_branch": False}, "acceptance branch"),
            ({"manifest": {**m, "configuration": {**config, "precision": "fp64"}}}, "precision"),
            ({"manifest": {**m, "configuration": {**config, "device": "cpu"}}}, "device"),
            ({"manifest": {**m, "configuration": {**config, "use_cuda_graph": False}}}, "use_cuda_graph"),
            ({"manifest": {**m, "configuration": {**config, "max_time_s": 1.0}}}, "max_time_s"),
            ({"manifest": {**m, "configuration": {**config, "mounts": ["wrist"]}}}, "mounts"),
        )
        for keywords, word in cases:
            with self.subTest(word=word):
                problems = self.acceptance(**keywords)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(word, problems[0])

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
        scene = ("positions", "grips", "loads", "contact_y")
        self.arrays, counts = _steps(5.0, 0.0025, stopped=(3,), scene_arrays=scene)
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
        strided = {**a, "positions": a["positions"][::2]}
        bad_status = {**a, "status": np.where(np.arange(len(a["status"])) == 7, 2, a["status"])}
        cases = (
            (dropped, m, "add up"),
            (truncated, m, "not at the planned"),
            ({**a, "h": a["h"] * 2.0}, m, "add up"),
            (strided, m, "no positions sample"),
            ({k: v for k, v in a.items() if k != "contact_y"}, m, "no contact_y sample"),
            (bad_status, m, "neither CONVERGED"),
            (a, {**m, "counts": {"CONVERGED": 1, "STOPPED_ACCEPTED": 0}}, "counts disagree"),
            (a, {**m, "rollbacks": [{"t": 1.0, "h": 0.003}]}, "rollback record"),
            (a, {**m, "rollbacks": [{"t": 1.0001, "h": 0.003, "reason": "line_search_exhausted"}]}, "rollback record"),
            (a, {**m, "planned_end_s": 4.0}, "not the recipe's 5.0 s"),
        )
        for arrays, manifest, word in cases:
            with self.subTest(word=word):
                steps = fc.step_metrics(manifest, arrays, self.recipe)
                self.assertFalse(steps["window_complete"])
                self.assertIn(word, steps["window_problem"])
        on_time = {**m, "rollbacks": [{"t": float(a["t"][400]), "h": 0.0025, "reason": "line_search_exhausted"}]}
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
        verdict = fc.gate_verdict(_e1_metrics(min_released_turns=0.79), frozen, "E1", "lock", control=_e1_control())
        self.assertEqual(verdict["verdict"], "FAIL")
        # A missing hard gate value fails, never passes.
        missing = _e1_metrics()
        del missing["e1"]["rope_overlap_mm"]
        self.assertEqual(fc.gate_verdict(missing, frozen, "E1", "lock", control=_e1_control())["verdict"], "FAIL")
        # PENDING limits are NOT_RUN in the proposed gates.
        verdict = fc.gate_verdict(_e1_metrics(), _gates(), "E1", "lock", control=_e1_control())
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
        self.assertEqual(results(fc.gate_verdict(_e1_metrics(), frozen, "E1", "lock"))["negative_control"], "FAIL")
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
            (lambda g: lock(g)["negative_control"].pop("allowed_recipe_differences"), "negative_control needs"),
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
        self.method2 = {"friction_velocity_scale": 0.001}
        self.method3 = {"friction_velocity_scale": 0.001, "angular_friction_velocity_scale": 0.1}

    def checks(self, scene, case, prefix):
        return [
            c for c in _frozen(_gates())["scenes"][scene]["cases"][case]["checks"] if c["metric"].startswith(prefix)
        ]

    def e2_arrays(self, case, scale=1.0, creep=1.0):
        t = np.arange(0.0, self.e2["end_s"] + 1e-12, self.e2["dt_s"])
        theta = np.radians(self.e2["incline"]["angle_deg"])
        g, v_s = self.e2["gravity_m_per_s2"], self.method2["friction_velocity_scale"]
        by_name = {group["name"]: group for group in self.e2["groups"]}
        columns = []
        for name in self.e2["cases"][case]["groups"]:
            mu = by_name[name]["mu"]
            if by_name[name]["expect"] == "slide":
                columns.append(0.5 * scale * g * (np.sin(theta) - mu * np.cos(theta)) * t * t)
            else:
                columns.append(creep * v_s * (1 - np.sqrt(1 - np.tan(theta) / mu)) * t)
        downhill = np.stack(columns, axis=1)
        return {"t": t, "downhill_m": downhill, "clearance_m": np.full_like(downhill, -1e-4)}

    def test_e2_groups(self):
        for case in ("material", "material_tet_stick"):
            gates = self.checks("E2", case, "e2.")
            exact = {"e2": fc.evaluate_e2(self.e2_arrays(case), self.e2, self.method2, case)}
            with self.subTest(case=case):
                self.assertTrue(all(r["result"] == "PASS" for r in fc.judge(gates, exact)), fc.judge(gates, exact))
            for arrays, word in (
                (self.e2_arrays(case, scale=1.1), "acceleration"),
                (self.e2_arrays(case, creep=3.0), "creep"),
            ):
                results = fc.judge(gates, {"e2": fc.evaluate_e2(arrays, self.e2, self.method2, case)})
                failed = [r["name"] for r in results if r["result"] == "FAIL"]
                expected = any(word in c["metric"] for c in gates)
                with self.subTest(case=case, word=word):
                    self.assertEqual(bool(failed), expected, failed)
                    self.assertTrue(all(word in n for n in failed), failed)

    def test_e2_rejects_a_group_whose_expectation_contradicts_its_mu(self):
        recipe = copy.deepcopy(self.e2)
        recipe["groups"][0]["mu"] = 0.1
        with self.assertRaisesRegex(ValueError, "rigid_stick"):
            fc.evaluate_e2(self.e2_arrays("material"), recipe, self.method2, "material")

    def spin(self, case, scale=1.0):
        spec = self.e3["cases"][case]
        body = self.e3["bodies"][spec["body"]]
        g, omega_s = self.e3["gravity_m_per_s2"], self.method3["angular_friction_velocity_scale"]
        lever = body.get("face_lever_factor", 0) * spec["mu"] * body["radius_m"]
        alpha = scale * body["mass_kg"] * g * (spec["mu_torsional_m"] + lever) / body["spin_inertia_kg_m2"]
        t = np.arange(0.0, spec["end_s"] + 1e-12, self.e3["dt_s"])
        omega = np.maximum(spec["omega0_rad_per_s"] - alpha * t, 0.5 * omega_s)
        return {"t": t, "spin_rate": omega, "clearance_m": np.zeros_like(t)}

    def roll(self, case, scale=1.0):
        spec, body = self.e3["cases"][case], self.e3["bodies"]["sphere"]
        m, r, g = body["mass_kg"], body["radius_m"], self.e3["gravity_m_per_s2"]
        theta = np.radians(spec["incline_deg"])
        t = np.arange(0.0, spec["end_s"] + 1e-12, self.e3["dt_s"])
        drive, resist = m * g * np.sin(theta) * r * r, spec["mu_rolling_m"] * m * g * np.cos(theta) * r
        if case == "incline_hold":
            omega_s = self.method3["angular_friction_velocity_scale"]
            x = scale * omega_s * (1 - np.sqrt(1 - drive / resist)) * r * t
        else:
            a = (drive - resist) if case == "incline_roll" else -resist
            x = spec["speed0_m_per_s"] * t + 0.5 * scale * a / (body["roll_inertia_kg_m2"] + m * r * r) * t * t
        return {"t": t, "downhill_m": x, "clearance_m": np.zeros_like(t)}

    def test_e3_cases(self):
        for case in ("spin_sphere", "spin_disc", "spin_disc_face", "roll", "incline_roll", "incline_hold"):
            build = self.spin if case.startswith("spin") else self.roll
            checks = self.checks("E3", case, "e3.")
            exact = fc.judge(checks, {"e3": fc.evaluate_e3(build(case), self.e3, self.method3, case)})
            wrong = fc.judge(
                checks,
                {
                    "e3": fc.evaluate_e3(
                        build(case, 0.8 if case == "incline_hold" else 0.9 if case.startswith("spin") else 1.1),
                        self.e3,
                        self.method3,
                        case,
                    )
                },
            )
            with self.subTest(case=case):
                self.assertTrue(all(r["result"] == "PASS" for r in exact), exact)
                if case != "incline_hold":
                    self.assertIn("FAIL", {r["result"] for r in wrong}, wrong)
        # A hold creep three times the regularized rate fails.
        creeping = fc.evaluate_e3(self.roll("incline_hold", 3.0), self.e3, self.method3, "incline_hold")
        self.assertIn(
            "FAIL", {r["result"] for r in fc.judge(self.checks("E3", "incline_hold", "e3."), {"e3": creeping})}
        )
        # Without omega_s (decision U5 open) the torsion rates cannot be judged: FAIL, not PASS.
        pending = {"e3": fc.evaluate_e3(self.spin("spin_sphere"), self.e3, {}, "spin_sphere")}
        self.assertIn("FAIL", {r["result"] for r in fc.judge(self.checks("E3", "spin_sphere", "e3."), pending)})

    def test_negative_controls(self):
        frozen = _frozen(_gates())["scenes"]["E3"]["cases"]
        spin_off = self.spin("spin_sphere_off")
        roll_off = self.roll("roll_off")
        for case, arrays, parent in (("spin_sphere_off", spin_off, "spin_sphere"), ("roll_off", roll_off, "roll")):
            checks = frozen[parent]["negative_control"]["checks"]
            measured = {"e3": fc.evaluate_e3(arrays, self.e3, self.method3, case)}
            with self.subTest(case=case):
                self.assertEqual(fc.judge(checks, measured)[0]["result"], "PASS")
        # A control that decelerates as much as the run does not show that the term is what stops it.
        decelerating = {"e3": fc.evaluate_e3(self.spin("spin_sphere"), self.e3, self.method3, "spin_sphere_off")}
        self.assertEqual(
            fc.judge(frozen["spin_sphere"]["negative_control"]["checks"], decelerating)[0]["result"], "FAIL"
        )

    def test_every_gate_metric_is_measured(self):
        """Each gate path resolves in the evaluator output of its case, so no check reads a missing key."""
        steps = {"steps": {"window_complete": True, "error": None, "stopped_fraction": 0.0, "rollbacks": 0}}
        for scene, spec in _gates()["scenes"].items():
            for case, case_spec in spec["cases"].items():
                if scene == "E1":
                    metrics, control = _e1_metrics(), _e1_control()
                elif scene == "E2":
                    metrics = {**steps, "e2": fc.evaluate_e2(self.e2_arrays(case), self.e2, self.method2, case)}
                    control = None
                else:
                    build = self.spin if case.startswith("spin") else self.roll
                    metrics = {**steps, "e3": fc.evaluate_e3(build(case), self.e3, self.method3, case)}
                    other = case_spec.get("negative_control", {}).get("case")
                    control = other and {**steps, "e3": fc.evaluate_e3(build(other), self.e3, self.method3, other)}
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
        for body, sign in ((plate, -1.0), (box, 1.0)):
            q = scene.state.body_q.numpy()
            q[body, :3] += 1e-3 * scene.downhill
            scene.state.body_q.assign(wp.array(q, dtype=scene.state.body_q.dtype, device="cpu"))
            with self.subTest(body=body):
                # body_q is float32: positions near 0.3 m round to about 3e-8 m.
                self.assertAlmostEqual(scene.downhill_m()[column], -1e-3 if sign < 0 else 0.0, delta=1e-7)
        with self.assertRaisesRegex(NotImplementedError, "PR2"):
            FrictionInclineScene(_recipe("E2"), method, case="material", device="cpu")


class TestCommandLine(unittest.TestCase):
    """End to end on synthetic records: REFUSED for an unbound run, DIAGNOSTIC (never PASS) for proposed files."""

    def run_main(self, run_dir, *extra, manifest=None):
        gates_bytes = (FIXTURES / fc.GATES).read_bytes()
        committed = _committed(manifest, gates_bytes, recipe_status="PROPOSED", method_status="PROPOSED")
        with (
            mock.patch("sys.stdout"),
            mock.patch.object(fc, "committed_fixture", committed),
            mock.patch.object(fc, "_on_branch", lambda commit, branch: True),
            mock.patch.object(fc, "evaluator_identity", lambda: {"head": HEAD, "git_status": ""}),
        ):
            code = fc.main([str(run_dir), "--gates", str(FIXTURES / fc.GATES), *extra])
        return code, json.loads((run_dir / "verdict.json").read_text())

    def test_refused_and_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            arrays, counts = _steps(1.2, 0.002)
            groups = len(_recipe("E2")["cases"]["material"]["groups"])
            downhill = np.zeros((len(arrays["t"]), groups))
            arrays.update(downhill_m=downhill, clearance_m=downhill)
            src = Path(tmp) / "src"
            run = _Run(src, scene="E2", case="material", arrays=arrays, counts=counts, planned_end_s=1.2)
            dirty = _Run(src, scene="E2", case="material", arrays=arrays, counts=counts, planned_end_s=1.2)
            dirty.manifest.update(git_status=" M x.py", git_status_end=" M x.py")
            code, verdict = self.run_main(dirty.write(Path(tmp) / "dirty"), manifest=dirty.manifest)
            self.assertEqual((code, verdict["verdict"]), (3, "REFUSED"))
            unfinished = _Run(src, scene="E2", case="material", status="RUNNING")
            del unfinished.manifest["source_sha_end"]
            code, verdict = self.run_main(unfinished.write(Path(tmp) / "unfinished"), manifest=unfinished.manifest)
            self.assertEqual(verdict["verdict"], "REFUSED")
            self.assertIn("did not finish", verdict["reasons"][0])
            code, verdict = self.run_main(run.write(Path(tmp) / "run"), manifest=run.manifest)
            self.assertEqual(verdict["verdict"], "DIAGNOSTIC")
            self.assertNotEqual(code, 0)
            self.assertTrue(any("PROPOSED" in p for p in verdict["configuration_issues"]), verdict)
            self.assertEqual(verdict["evaluator"]["criteria_sha256"], fc._sha256(fc.__file__))

    def test_a_control_from_another_commit_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            lock = _Run(src, case="lock", planned_end_s=5.0)
            control = _Run(src, case="control", planned_end_s=5.0, source_sha="b" * 40, source_sha_end="b" * 40)
            control_dir = control.write(Path(tmp) / "control")
            code, verdict = self.run_main(
                lock.write(Path(tmp) / "lock"), "--control", str(control_dir), manifest=lock.manifest
            )
            self.assertEqual((code, verdict["verdict"]), (3, "REFUSED"))
            self.assertTrue(any("control: the control run's source_sha differs" in r for r in verdict["reasons"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
