# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The P9f friction verdict refuses untrustworthy records, never passes a non-acceptance run, and judges rates."""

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


def _steps(end, dt, *, stopped=()):
    n = round(end / dt)
    t = np.linspace(0.0, end, n + 1)
    status = np.zeros(n, dtype=np.int8)
    status[list(stopped)] = 1
    arrays = {"t": t, "h": np.diff(t), "status": status}
    arrays.update(newton_iterations=np.ones(n), linear_iterations=np.ones(n), predictor_fallbacks=np.zeros(n))
    counts = {"CONVERGED": int(np.sum(status == 0)), "STOPPED_ACCEPTED": int(np.sum(status == 1))}
    return arrays, counts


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
            ({k: v for k, v in m.items() if k != "git_status"}, "no git status"),
            ({**m, "git_status": " M newton/x.py", "git_status_end": " M newton/x.py"}, "uncommitted"),
            ({**m, "source_sha_end": "f" * 40}, "changed during the run"),
            ({**m, "git_status_end": " M x.py"}, "changed during the run"),
            ({**m, "source_files_changed_during_run": ["newton/_src/solvers/monolithic/contact.py"]}, "contact.py"),
            ({k: v for k, v in m.items() if k != "source_files_changed_during_run"}, "whether source files"),
            ({**m, "environment": {"newton": "/elsewhere/newton/__init__.py"}}, "imported from"),
            ({**m, "recipe_sha256": "0" * 64}, "differs from the copy"),
            ({**m, "method": "scripts/monolithic_reference/fixtures/missing.json"}, "missing"),
        )
        for manifest, word in cases:
            with self.subTest(word=word):
                problems = fc.record_problems(manifest)
                self.assertTrue(any(word in p for p in problems), problems)

    def test_a_modified_recipe_byte_is_refused(self):
        path = Path(self.run.root) / self.run.manifest["recipe"]
        data = bytearray(path.read_bytes())
        data[-2] ^= 1
        path.write_bytes(bytes(data))
        (problem,) = fc.record_problems(self.run.manifest)
        self.assertIn("differs from the copy the run hashed", problem)


class TestAcceptanceBindings(unittest.TestCase):
    """Commit bindings use a patched committed_fixture: the frozen files do not exist until users freeze them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = _Run(self.tmp.name)
        self.gates = _frozen(_gates())
        self.gates_bytes = json.dumps(self.gates).encode()
        self.evaluator = {"head": HEAD, "git_status": ""}

    def tearDown(self):
        self.tmp.cleanup()

    def committed(self, *, recipe_status="FROZEN", method_status="FROZEN", gates_status="FROZEN"):
        m = self.run.manifest
        table = {
            fc.RECIPES["E1"]: (m["recipe_sha256"], {"status": recipe_status}),
            fc.METHOD: (m["method_sha256"], {"status": method_status}),
            fc.GATES: (fc.hashlib.sha256(self.gates_bytes).hexdigest(), {"status": gates_status}),
        }
        return lambda name, commit: table[name]

    def problems(self, manifest=None, *, gates=None, evaluator=None, on_branch=True, **status):
        with (
            mock.patch.object(fc, "committed_fixture", self.committed(**status)),
            mock.patch.object(fc, "_on_branch", lambda commit, branch: on_branch),
        ):
            return fc.acceptance_problems(
                manifest or self.run.manifest,
                gates or self.gates,
                gates_sha256=fc.hashlib.sha256(self.gates_bytes).hexdigest(),
                evaluator=evaluator or self.evaluator,
            )

    def test_acceptance_run_has_no_problem(self):
        self.assertEqual(self.problems(), [])

    def test_each_non_acceptance_setting_is_named(self):
        m = self.run.manifest
        config = m["configuration"]
        cases = (
            ({"recipe_status": "PROPOSED"}, {}, "status 'PROPOSED'"),
            ({"method_status": "PROPOSED"}, {}, "friction_method_frozen_v1.json at"),
            ({"gates_status": "PROPOSED"}, {}, "friction_gates_frozen_v1.json at"),
            ({}, {"manifest": {**m, "recipe_sha256": "1" * 64}}, "not friction_e1_hitch_v1.json as committed"),
            ({}, {"manifest": {**m, "recipe": "scripts/monolithic_reference/fixtures/other.json"}}, "the recipe is"),
            ({}, {"evaluator": {"head": "f" * 40, "git_status": ""}}, "evaluator checkout is at"),
            ({}, {"evaluator": {"head": HEAD, "git_status": " M x.py"}}, "evaluator checkout has uncommitted"),
            ({}, {"on_branch": False}, "acceptance branch"),
            ({}, {"manifest": {**m, "configuration": {**config, "precision": "fp64"}}}, "precision"),
            ({}, {"manifest": {**m, "configuration": {**config, "device": "cpu"}}}, "device"),
            ({}, {"manifest": {**m, "configuration": {**config, "use_cuda_graph": False}}}, "use_cuda_graph"),
            ({}, {"manifest": {**m, "configuration": {**config, "max_time_s": 1.0}}}, "max_time_s"),
            ({}, {"manifest": {**m, "configuration": {**config, "mounts": ["wrist"]}}}, "mounts"),
        )
        for status, keywords, word in cases:
            with self.subTest(word=word):
                problems = self.problems(**keywords, **status)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(word, problems[0])

    def test_gates_other_than_the_committed_file_are_named(self):
        with (
            mock.patch.object(fc, "committed_fixture", self.committed()),
            mock.patch.object(fc, "_on_branch", lambda commit, branch: True),
        ):
            (problem,) = fc.acceptance_problems(
                self.run.manifest, self.gates, gates_sha256="0" * 64, evaluator=self.evaluator
            )
        self.assertIn("not friction_gates_frozen_v1.json as committed", problem)

    def test_an_unreadable_commit_is_named(self):
        problems = fc.acceptance_problems(
            {**self.run.manifest, "source_sha": "0" * 40},
            self.gates,
            gates_sha256="0" * 64,
            evaluator={"head": "0" * 40, "git_status": ""},
        )
        self.assertTrue(any("cannot read" in p for p in problems), problems)

    def test_control_provenance(self):
        recipe = json.loads((FIXTURES / fc.RECIPES["E1"]).read_text())
        m = self.run.manifest
        control = {**m, "case": "control"}
        allowed = ["cable_friction_coefficient"]
        self.assertEqual(fc.control_problems(m, control, recipe, allowed), [])
        for change, word in (
            ({"source_sha": "b" * 40}, "source_sha"),
            ({"recipe_sha256": "2" * 64}, "recipe_sha256"),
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
        self.recipe = json.loads((FIXTURES / fc.RECIPES["E1"]).read_text())
        self.arrays, counts = _steps(5.0, 0.0025, stopped=(3,))
        self.manifest = _Run(self.tmp.name, counts=counts, planned_end_s=5.0).manifest

    def tearDown(self):
        self.tmp.cleanup()

    def test_complete_window(self):
        steps = fc.step_metrics(self.manifest, self.arrays, self.recipe)
        self.assertTrue(steps["window_complete"], steps["window_problem"])
        self.assertAlmostEqual(steps["stopped_fraction"], 1 / len(self.arrays["h"]))

    def test_each_broken_window_is_incomplete(self):
        a = self.arrays
        dropped = {**a, "t": np.delete(a["t"], 10), "h": np.delete(a["h"], 10), "status": np.delete(a["status"], 10)}
        truncated = {k: v[:-5] for k, v in a.items()}
        wide = {**a, "h": a["h"] * 2.0}
        cases = (
            (dropped, self.manifest, "add up"),
            (truncated, self.manifest, "not at the planned"),
            (wide, self.manifest, "add up"),
            (a, {**self.manifest, "counts": {"CONVERGED": 1, "STOPPED_ACCEPTED": 0}}, "counts disagree"),
            (a, {**self.manifest, "rollbacks": [{"t": 1.0, "h": 0.003}]}, "rollback record"),
        )
        for arrays, manifest, word in cases:
            with self.subTest(word=word):
                steps = fc.step_metrics(manifest, arrays, self.recipe)
                self.assertFalse(steps["window_complete"])
                self.assertIn(word, steps["window_problem"])

    def test_failed_harness_is_incomplete_with_its_reason(self):
        manifest = {**self.manifest, "status": "FAILED", "error": "rolled back at 1.2 s for domain_violation"}
        steps = fc.step_metrics(manifest, self.arrays, self.recipe)
        self.assertFalse(steps["window_complete"])
        gates = _frozen(_gates())
        verdict = fc.gate_verdict({"steps": steps}, gates, "E1", "control")
        names = {c["name"]: c["result"] for c in verdict["checks"]}
        self.assertEqual(names["steps.window_complete"], "FAIL")
        self.assertEqual(names["steps.error"], "FAIL")
        self.assertEqual(names["e1.passages"], "FAIL")
        self.assertEqual(verdict["verdict"], "FAIL")


class TestVerdict(unittest.TestCase):
    def metrics(self, **e1):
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

    def control(self):
        return self.metrics(end_turns=0.04, end_excursion_last_half_s_mm=160.0)

    def test_pass_fail_pending_and_diagnostic(self):
        frozen = _frozen(_gates())
        verdict = fc.gate_verdict(self.metrics(), frozen, "E1", "lock", control=self.control())
        self.assertEqual(verdict["verdict"], "PASS", [c for c in verdict["checks"] if c["result"] != "PASS"])
        verdict = fc.gate_verdict(self.metrics(min_released_turns=0.79), frozen, "E1", "lock", control=self.control())
        self.assertEqual(verdict["verdict"], "FAIL")
        # A missing hard gate value fails, never passes.
        missing = self.metrics()
        del missing["e1"]["rope_overlap_mm"]
        self.assertEqual(fc.gate_verdict(missing, frozen, "E1", "lock", control=self.control())["verdict"], "FAIL")
        # PENDING limits are NOT_RUN in the proposed gates.
        proposed = _gates()
        verdict = fc.gate_verdict(self.metrics(), proposed, "E1", "lock", control=self.control())
        self.assertEqual(verdict["gate_outcome"], "NOT_RUN")
        # Any configuration issue makes the verdict DIAGNOSTIC; the gate outcome is kept.
        verdict = fc.gate_verdict(
            self.metrics(), frozen, "E1", "lock", control=self.control(), configuration_issues=["precision"]
        )
        self.assertEqual((verdict["verdict"], verdict["gate_outcome"]), ("DIAGNOSTIC", "PASS"))
        verdict = fc.gate_verdict(
            self.metrics(passages=[3, 2]), frozen, "E1", "lock", control=self.control(), configuration_issues=["x"]
        )
        self.assertEqual((verdict["verdict"], verdict["gate_outcome"]), ("DIAGNOSTIC", "FAIL"))

    def test_negative_control(self):
        frozen = _frozen(_gates())
        results = lambda v: {c["name"]: c["result"] for c in v["checks"]}  # noqa: E731
        verdict = fc.gate_verdict(self.metrics(), frozen, "E1", "lock")
        self.assertEqual(results(verdict)["negative_control"], "FAIL")
        verdict = fc.gate_verdict(self.metrics(), frozen, "E1", "lock", control=self.control(), control_issues=["sha"])
        self.assertEqual(results(verdict)["negative_control.provenance"], "FAIL")
        # A control that keeps its wrap does not show that friction holds the hitch.
        verdict = fc.gate_verdict(self.metrics(), frozen, "E1", "lock", control=self.metrics())
        self.assertEqual(results(verdict)["control.e1.end_turns"], "FAIL")
        # A control that never formed the hitch fails formation.
        verdict = fc.gate_verdict(
            self.metrics(),
            frozen,
            "E1",
            "lock",
            control={**self.control(), "e1": {**self.control()["e1"], "passages": []}},
        )
        self.assertEqual(results(verdict)["control.e1.passages"], "FAIL")

    def test_gates_the_verdict_cannot_judge_are_errors(self):
        gates = _frozen(_gates())
        for change, word in (
            (lambda g: g["scenes"]["E1"]["cases"]["lock"].update(extra=1), "keys the verdict"),
            (lambda g: g["scenes"]["E1"]["cases"]["lock"]["checks"][0].update(op="~"), "cannot judge"),
            (lambda g: g["scenes"]["E1"]["cases"]["lock"]["checks"][0].update(units="mm"), "cannot judge"),
            (lambda g: g["scenes"]["E1"]["cases"]["lock"]["checks"][0].update(limit="PENDING"), "PENDING"),
            (lambda g: g.update(status="DRAFT"), "neither FROZEN"),
        ):
            with self.subTest(word=word):
                broken = copy.deepcopy(gates)
                change(broken)
                with self.assertRaisesRegex(ValueError, word):
                    fc.validate_gates(broken)

    def test_proposed_gates_name_only_measured_metrics(self):
        """Every gate metric is one the evaluators produce, so no check can silently read a missing key."""
        produced = {
            "e1": set(self.metrics()["e1"]),
            "steps": {"stopped_fraction", "rollbacks", "window_complete", "error"},
        }
        gates = _gates()
        fc.validate_gates(gates)
        recipe2 = json.loads((FIXTURES / fc.RECIPES["E2"]).read_text())
        names = {g["name"] for g in recipe2["groups"]}
        for scene in gates["scenes"].values():
            for case in scene["cases"].values():
                for check in case.get("checks", []) + case.get("negative_control", {}).get("checks", []):
                    for path in (check["metric"], check.get("scale_of")):
                        if path is None:
                            continue
                        head, *rest = path.split(".")
                        if head in produced:
                            self.assertIn(rest[0], produced[head], path)
                        elif head == "e2":
                            self.assertEqual(rest[0], "groups", path)
                            self.assertIn(rest[1], names, path)
                        else:
                            self.assertEqual(head, "e3", path)


class TestRates(unittest.TestCase):
    """E2 and E3 measurements on analytic trajectories: exact ones pass, a 10% error fails."""

    def setUp(self):
        self.e2 = json.loads((FIXTURES / fc.RECIPES["E2"]).read_text())
        self.e3 = json.loads((FIXTURES / fc.RECIPES["E3"]).read_text())
        self.method2 = {"friction_velocity_scale": 0.001}
        self.method3 = {"friction_velocity_scale": 0.001, "angular_friction_velocity_scale": 0.1}

    def e2_arrays(self, scale=1.0, creep=1.0):
        t = np.arange(0.0, self.e2["end_s"] + 1e-12, self.e2["dt_s"])
        theta = np.radians(self.e2["incline"]["angle_deg"])
        g, v_s = self.e2["gravity_m_per_s2"], self.method2["friction_velocity_scale"]
        columns = []
        for group in self.e2["groups"]:
            mu = group["mu"]
            if group["expect"] == "slide":
                columns.append(0.5 * scale * g * (np.sin(theta) - mu * np.cos(theta)) * t * t)
            else:
                columns.append(creep * v_s * (1 - np.sqrt(1 - np.tan(theta) / mu)) * t)
        downhill = np.stack(columns, axis=1)
        return {"t": t, "downhill_m": downhill, "clearance_m": np.full_like(downhill, -1e-4)}

    def test_e2_groups(self):
        gates = [
            c for c in _frozen(_gates())["scenes"]["E2"]["cases"]["material"]["checks"] if c["metric"].startswith("e2.")
        ]
        exact = {"e2": fc.evaluate_e2(self.e2_arrays(), self.e2, self.method2)}
        self.assertTrue(all(r["result"] == "PASS" for r in fc.judge(gates, exact)), fc.judge(gates, exact))
        for arrays, word in ((self.e2_arrays(scale=1.1), "acceleration"), (self.e2_arrays(creep=3.0), "creep")):
            with self.subTest(word=word):
                results = fc.judge(gates, {"e2": fc.evaluate_e2(arrays, self.e2, self.method2)})
                failed = [r["name"] for r in results if r["result"] == "FAIL"]
                self.assertTrue(failed and all(word in n for n in failed), failed)

    def test_e2_rejects_a_group_whose_expectation_contradicts_its_mu(self):
        recipe = copy.deepcopy(self.e2)
        recipe["groups"][0]["mu"] = 0.1
        with self.assertRaisesRegex(ValueError, "rigid_stick"):
            fc.evaluate_e2(self.e2_arrays(), recipe, self.method2)

    def spin(self, case, scale=1.0):
        spec, body = self.e3["cases"][case], self.e3["bodies"][self.e3["cases"][case]["body"]]
        g, omega_s = self.e3["gravity_m_per_s2"], self.method3["angular_friction_velocity_scale"]
        torque = (
            body["mass_kg"]
            * g
            * (spec["mu_torsional_m"] + body.get("face_lever_factor", 0) * spec["mu"] * body["radius_m"])
        )
        alpha = scale * torque / body["spin_inertia_kg_m2"]
        t = np.arange(0.0, spec["end_s"] + 1e-12, self.e3["dt_s"])
        omega = np.maximum(spec["omega0_rad_per_s"] - alpha * t, 0.5 * omega_s)
        return {"t": t, "spin_rate": omega, "clearance_m": np.zeros_like(t)}

    def test_e3_spin(self):
        frozen = _frozen(_gates())["scenes"]["E3"]["cases"]
        for case in ("spin_sphere", "spin_disc", "spin_disc_face"):
            with self.subTest(case=case):
                checks = [c for c in frozen[case]["checks"] if c["metric"].startswith("e3.")]
                exact = {"e3": fc.evaluate_e3(self.spin(case), self.e3, self.method3, case)}
                self.assertTrue(all(r["result"] == "PASS" for r in fc.judge(checks, exact)), fc.judge(checks, exact))
                slow = {"e3": fc.evaluate_e3(self.spin(case, 0.9), self.e3, self.method3, case)}
                self.assertIn("FAIL", {r["result"] for r in fc.judge(checks, slow)})
        # Without omega_s (decision U5 open) the torsion rates cannot be judged: FAIL, not PASS.
        pending = {"e3": fc.evaluate_e3(self.spin("spin_sphere"), self.e3, {}, "spin_sphere")}
        checks = [c for c in frozen["spin_sphere"]["checks"] if c["metric"].startswith("e3.")]
        self.assertIn("FAIL", {r["result"] for r in fc.judge(checks, pending)})

    def test_e3_roll_and_incline(self):
        frozen = _frozen(_gates())["scenes"]["E3"]["cases"]
        body = self.e3["bodies"]["sphere"]
        m, r, g = body["mass_kg"], body["radius_m"], self.e3["gravity_m_per_s2"]
        rolling = body["roll_inertia_kg_m2"] + m * r * r
        for case in ("roll", "incline_roll", "incline_hold"):
            spec = self.e3["cases"][case]
            theta = np.radians(spec["incline_deg"])
            normal = m * g * np.cos(theta)
            t = np.arange(0.0, spec["end_s"] + 1e-12, self.e3["dt_s"])
            drive, resist = m * g * np.sin(theta) * r * r, spec["mu_rolling_m"] * normal * r
            if case == "incline_hold":
                omega_s = self.method3["angular_friction_velocity_scale"]
                x = omega_s * (1 - np.sqrt(1 - drive / resist)) * r * t
            else:
                a = (drive - resist) / rolling if case == "incline_roll" else -resist / rolling
                x = spec["speed0_m_per_s"] * t + 0.5 * a * t * t
            arrays = {"t": t, "downhill_m": x, "clearance_m": np.zeros_like(t)}
            checks = [c for c in frozen[case]["checks"] if c["metric"].startswith("e3.")]
            with self.subTest(case=case):
                result = fc.judge(checks, {"e3": fc.evaluate_e3(arrays, self.e3, self.method3, case)})
                self.assertTrue(all(item["result"] == "PASS" for item in result), result)
        off = {"t": t, "downhill_m": 0.5 * t, "clearance_m": np.zeros_like(t)}
        checks = frozen["roll"]["negative_control"]["checks"]
        self.assertEqual(
            fc.judge(checks, {"e3": fc.evaluate_e3(off, self.e3, self.method3, "roll_off")})[0]["result"], "PASS"
        )


class TestCommandLine(unittest.TestCase):
    """End to end on synthetic records: REFUSED for a dirty run, DIAGNOSTIC (never PASS) for proposed files."""

    def run_main(self, run_dir, *extra):
        with mock.patch("sys.stdout"):
            code = fc.main([str(run_dir), "--gates", str(FIXTURES / fc.GATES), *extra])
        return code, json.loads((run_dir / "verdict.json").read_text())

    def test_refused_and_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            arrays, counts = _steps(1.2, 0.002)
            recipe = json.loads((FIXTURES / fc.RECIPES["E2"]).read_text())
            downhill = np.zeros((len(arrays["t"]), len(recipe["groups"])))
            arrays.update(downhill_m=downhill, clearance_m=downhill)
            run = _Run(Path(tmp) / "src", scene="E2", case="material", arrays=arrays, counts=counts, planned_end_s=1.2)
            dirty = _Run(Path(tmp) / "src", scene="E2", case="material", arrays=arrays, counts=counts)
            dirty.manifest.update(git_status=" M x.py", git_status_end=" M x.py")
            code, verdict = self.run_main(dirty.write(Path(tmp) / "dirty"))
            self.assertEqual((code, verdict["verdict"]), (3, "REFUSED"))
            code, verdict = self.run_main(run.write(Path(tmp) / "run"))
            self.assertEqual(verdict["verdict"], "DIAGNOSTIC")
            self.assertNotEqual(code, 0)
            self.assertTrue(any("PROPOSED" in p or "cannot read" in p for p in verdict["configuration_issues"]))
            self.assertEqual(verdict["evaluator"]["criteria_sha256"], fc._sha256(fc.__file__))


if __name__ == "__main__":
    unittest.main(verbosity=2)
