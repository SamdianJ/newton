# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Quick regression manifest, gates and runner error isolation."""

import copy
import gc
import json
import tempfile
import unittest
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest import mock

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import preconditioner_api
from scripts.monolithic_reference import run_quick_regression
from scripts.monolithic_reference.quick_gates import evaluate
from scripts.monolithic_reference.quick_manifest import load_manifest
from scripts.monolithic_reference.retained_assets import INPUTS

GATES = {"hard_failures_max": 0, "stopped_max": 5, "penetration_max_m": 0.002, "det_f_min": 0.2}
CASE = {
    "id": "sharpa-close",
    "scene": "sharpa",
    "snapshot": {"path": "snapshots/a.npz", "sha256": "a" * 64, "step": 3240},
    "steps": 270,
    "gates": {"fp64": dict(GATES)},
}


def _write(folder, payload):
    path = Path(folder) / "quick_cases_v1.json"
    path.write_text(json.dumps(payload))
    return path


class TestQuickManifest(unittest.TestCase):
    def test_valid_manifest(self):
        """Return cases in file order with the manifest identity."""
        with tempfile.TemporaryDirectory() as folder:
            manifest = load_manifest(_write(folder, {"version": 1, "cases": [CASE]}))
        self.assertEqual(manifest["version"], 1)
        self.assertEqual([case["id"] for case in manifest["cases"]], ["sharpa-close"])
        self.assertEqual(len(manifest["sha256"]), 64)

    def test_rejections(self):
        """Reject unknown scenes and gates, bad identities, missing limits and duplicate ids."""
        grasp = {"last_steps": 300, "ground_weight_fraction_max": 0.05}
        bad = {
            "scene": {**CASE, "scene": "helix"},
            "sha256": {**CASE, "snapshot": {**CASE["snapshot"], "sha256": "xyz"}},
            "unknown gate": {**CASE, "gates": {"fp64": {**GATES, "speed_max": 1}}},
            "missing gate": {**CASE, "gates": {"fp64": {k: v for k, v in GATES.items() if k != "det_f_min"}}},
            "precision": {**CASE, "gates": {"fp16": dict(GATES)}},
            "steps": {**CASE, "steps": 0},
            "grasp window": {**CASE, "gates": {"fp64": {**GATES, "grasp": grasp}}},
        }
        for message, case in bad.items():
            with self.subTest(message), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(ValueError):
                    load_manifest(_write(folder, {"version": 1, "cases": [case]}))
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, "duplicate"):
            load_manifest(_write(folder, {"version": 1, "cases": [CASE, copy.deepcopy(CASE)]}))


def _rows(n, *, stopped=(), hard=(), penetration=0.001, ground=0.0):
    rows = []
    for step in range(n):
        label = "HARD_FAILURE" if step in hard else "STOPPED_ACCEPTED" if step in stopped else "CONVERGED"
        rows.append(
            {
                "step": step,
                "publication": label,
                "penetration": None if label == "HARD_FAILURE" else penetration,
                "min_det_f": 0.6,
                "ground_force_z": ground,
            }
        )
    return rows


class TestQuickGates(unittest.TestCase):
    def test_pass_and_values(self):
        """Report each gate's value and limit; a complete clean window passes."""
        result = evaluate(_rows(10, stopped=(3,)), {**GATES, "stopped_max": 1}, weight=1.0, expected_steps=10)
        self.assertTrue(all(gate["passed"] for gate in result.values()), result)
        self.assertEqual(result["stopped_steps"]["value"], 1)
        self.assertEqual(result["penetration"]["value"], 0.001)

    def test_grasp_reports_the_weight_its_limit_scales(self):
        """The grasp gate carries the held object's weight, so a judge recomputes the limit (fraction x weight)."""
        from scripts.monolithic_reference import tt_acceptance  # noqa: PLC0415

        grasp = {"last_steps": 5, "ground_weight_fraction_max": 0.05}
        result = evaluate(_rows(10), {**GATES, "grasp": grasp}, weight=2.5, expected_steps=10)
        self.assertEqual((result["grasp"]["weight"], result["grasp"]["limit"]), (2.5, 0.05 * 2.5))
        self.assertEqual(tt_acceptance.gate_problems("case", result, {"grasp": (grasp, "grasp")}), [])

    def test_failures(self):
        """Fail the stopped, hard-failure, penetration, completeness and grasp gates independently."""
        grasp = {**GATES, "grasp": {"last_steps": 5, "ground_weight_fraction_max": 0.05}}
        cases = {
            "stopped_steps": (_rows(10, stopped=(1, 2)), {**GATES, "stopped_max": 1}),
            "hard_failures": (_rows(10, hard=(4,)), GATES),
            "penetration": (_rows(10, penetration=0.003), GATES),
            "complete": (_rows(8), GATES),
            "grasp": (_rows(10, ground=0.5), grasp),
        }
        for gate, (rows, gates) in cases.items():
            with self.subTest(gate):
                result = evaluate(rows, gates, weight=1.0, expected_steps=10)
                self.assertFalse(result[gate]["passed"], result)
                others = [name for name, value in result.items() if name != gate and not value["passed"]]
                self.assertEqual(others, [], result)


class _FakeWindow:
    """Publish converged steps after a given number of Stopped steps."""

    stopped = 0

    def __init__(self, precision, device):
        self.weight, self.scene_checks, self.import_report = 1.0, ["particle_mass"], {}
        self.solver = SimpleNamespace(preconditioner_config={"method": "block_jacobi"})

    def start(self, values, model_values, step):
        self.steps = step

    def advance(self):
        self.steps += 1
        label = "STOPPED_ACCEPTED" if self.steps <= self.stopped else "CONVERGED"
        return {"step": self.steps, "publication": label, "penetration": 0.001, "min_det_f": 0.6, "ground_force_z": 0.0}


class _RestartingWindow(_FakeWindow):
    """Report a restart from the step start on steps 2 and 5."""

    def advance(self):
        row = super().advance()
        row["predictor_fallbacks"] = int(self.steps in (2, 5))
        return row


class _OptionWindow(_FakeWindow):
    """Record the solver options a diagnostic run hands to its windows; its solver reports the preconditioner."""

    received: ClassVar[list] = []

    def __init__(self, precision, device, **options):
        super().__init__(precision, device)
        _OptionWindow.received.append(options)
        option = options.get("solver_options", {}).get("preconditioner", {"method": "block_jacobi"})
        self.solver = SimpleNamespace(preconditioner_config=self.reported(option))

    @staticmethod
    def reported(option):
        return option


class _IgnoringWindow(_OptionWindow):
    """A window that drops the solver options: its solver keeps block Jacobi."""

    @staticmethod
    def reported(option):
        return {"method": "block_jacobi"}


class _SolverlessWindow(_FakeWindow):
    """A window that exposes no solver, so no preconditioner report."""

    def __init__(self, precision, device):
        super().__init__(precision, device)
        del self.solver


class _BrokenWindow(_FakeWindow):
    def advance(self):
        raise RuntimeError("solver crashed")


class TestQuickRunner(unittest.TestCase):
    def test_summary_and_error_isolation(self):
        """Missing snapshots and crashes are errors of their own case; other cases still run and pass."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "assets/snapshots").mkdir(parents=True)
            good = folder / "assets/snapshots/good.npz"
            np.savez(good, particle_q=np.zeros(1), **{"model.particle_mass": np.ones(1)})
            snapshot = {"path": "snapshots/good.npz", "sha256": run_quick_regression.sha256(good), "step": 0}
            cases = [
                {**CASE, "id": "good", "snapshot": snapshot, "steps": 3},
                {**CASE, "id": "missing", "snapshot": {**snapshot, "path": "snapshots/none.npz"}, "steps": 3},
                {**CASE, "id": "crash", "scene": "franka", "snapshot": snapshot, "steps": 3},
            ]
            summary = run_quick_regression.run(
                _write(folder, {"version": 1, "cases": cases}),
                folder / "out",
                precisions=("fp64", "fp32"),
                device="cpu",
                asset_root=folder / "assets",
                windows={"sharpa": _FakeWindow, "franka": _BrokenWindow},
            )
            receipt = json.loads((folder / "out/good/fp64/receipt.json").read_text())
        statuses = {(case["id"], case["precision"]): case["status"] for case in summary["cases"]}
        self.assertEqual(statuses[("good", "fp64")], "PASS")
        self.assertEqual(statuses[("good", "fp32")], "NOT_APPLICABLE")
        self.assertEqual(statuses[("missing", "fp64")], "ERROR")
        self.assertEqual(statuses[("crash", "fp64")], "ERROR")
        self.assertEqual(summary["status"], "FAIL")
        self.assertEqual(len(receipt["rows"]), 3)
        self.assertEqual(receipt["gates"]["stopped_steps"]["value"], 0)
        # Windows whose rows carry no restart field count none; a broken case has no count.
        self.assertEqual((receipt["predictor_fallbacks"], receipt["predictor_fallback_steps"]), (0, []))
        entries = {(case["id"], case["precision"]): case for case in summary["cases"]}
        self.assertEqual(entries[("good", "fp64")]["predictor_fallbacks"], 0)
        self.assertIsNone(entries[("crash", "fp64")]["predictor_fallbacks"])

    def test_predictor_fallback_diagnostics(self):
        """Count each window's restarts from the step start and their steps; they are not a gate."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "assets/snapshots").mkdir(parents=True)
            good = folder / "assets/snapshots/good.npz"
            np.savez(good, particle_q=np.zeros(1), **{"model.particle_mass": np.ones(1)})
            snapshot = {"path": "snapshots/good.npz", "sha256": run_quick_regression.sha256(good), "step": 0}
            case = {**CASE, "id": "restarting", "snapshot": snapshot, "steps": 6}
            summary = run_quick_regression.run(
                _write(folder, {"version": 1, "cases": [case]}),
                folder / "out",
                precisions=("fp64",),
                device="cpu",
                asset_root=folder / "assets",
                windows={"sharpa": _RestartingWindow},
            )
            receipt = json.loads((folder / "out/restarting/fp64/receipt.json").read_text())
        entry = summary["cases"][0]
        self.assertEqual(entry["status"], "PASS")
        self.assertEqual((entry["predictor_fallbacks"], entry["predictor_fallback_steps"]), (2, [2, 5]))
        self.assertEqual((receipt["predictor_fallbacks"], receipt["predictor_fallback_steps"]), (2, [2, 5]))
        self.assertEqual([row["predictor_fallbacks"] for row in receipt["rows"]], [0, 1, 0, 0, 1, 0])

    def test_preconditioner_runs_are_diagnostic(self):
        """The default leaves the windows as built; another method reaches them and makes the summary diagnostic."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "assets/snapshots").mkdir(parents=True)
            good = folder / "assets/snapshots/good.npz"
            np.savez(good, particle_q=np.zeros(1), **{"model.particle_mass": np.ones(1)})
            snapshot = {"path": "snapshots/good.npz", "sha256": run_quick_regression.sha256(good), "step": 0}
            manifest = _write(
                folder, {"version": 1, "cases": [{**CASE, "id": "good", "snapshot": snapshot, "steps": 3}]}
            )

            def run(name, preconditioner, window=_OptionWindow):
                _OptionWindow.received = []
                summary = run_quick_regression.run(
                    manifest,
                    folder / name,
                    precisions=("fp64",),
                    device="cpu",
                    asset_root=folder / "assets",
                    windows={"sharpa": window},
                    preconditioner=preconditioner,
                )
                receipt = json.loads(Path(summary["cases"][0]["receipt"]).read_text())
                return summary, _OptionWindow.received, receipt

            default = {"method": "block_jacobi"}
            for value in (None, "block_jacobi", '{"method": "block_jacobi"}'):
                summary, received, receipt = run(f"default-{len(str(value))}", value)
                self.assertEqual((summary["status"], summary["preconditioner"]), ("PASS", default))
                self.assertNotIn("diagnostic", summary)
                self.assertEqual(received, [{}])
                self.assertEqual((receipt["preconditioner"], receipt["solver_preconditioner"]), (default, default))
            # The default run also needs the window's report.
            summary, _received, receipt = run("solverless", None, window=_SolverlessWindow)
            self.assertEqual((summary["status"], receipt["status"]), ("FAIL", "ERROR"))
            self.assertIn("reports preconditioner None", receipt["error"])
            probe = replace(preconditioner_api.METHODS["block_jacobi"], tets_only=True, single_world=True)
            with mock.patch.dict(preconditioner_api.METHODS, {"probe": probe}):
                summary, received, receipt = run("probe", "probe")
                self.assertEqual((summary["status"], summary["gate_status"]), ("DIAGNOSTIC", "PASS"))
                self.assertTrue(summary["diagnostic"])
                self.assertEqual(received, [{"solver_options": {"preconditioner": {"method": "probe"}}}])
                self.assertEqual(receipt["solver_preconditioner"], {"method": "probe"})
                # A window whose solver ignores the option is an error of its case, never a diagnostic pass.
                summary, _received, receipt = run("ignored", "probe", window=_IgnoringWindow)
                self.assertEqual((summary["status"], summary["gate_status"]), ("DIAGNOSTIC", "FAIL"))
                self.assertEqual(receipt["status"], "ERROR")
                self.assertIn(
                    "reports preconditioner {'method': 'block_jacobi'}, not {'method': 'probe'}", receipt["error"]
                )
            with self.assertRaisesRegex(ValueError, r"Unknown preconditioner method 'no_such_method'"):
                run("refused", "no_such_method")
            self.assertFalse((folder / "refused").exists())

    def test_only_a_pass_exits_zero(self):
        """The exit status is 0 for PASS only: a diagnostic run exits 1 whatever its gates gave."""
        for status, gate_status, code in (("PASS", None, 0), ("FAIL", None, 1), ("DIAGNOSTIC", "PASS", 1)):
            with self.subTest(status=status):
                summary = {"status": status, "cases": [], **({"gate_status": gate_status} if gate_status else {})}
                with (
                    mock.patch.object(run_quick_regression, "run", return_value=summary),
                    mock.patch("sys.argv", ["run_quick_regression", "--output", "unused"]),
                    mock.patch("builtins.print"),
                ):
                    self.assertEqual(run_quick_regression.main(), code)

    def test_gate_failure(self):
        """A window over its Stopped limit fails with the measured value in the summary."""
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "assets/snapshots").mkdir(parents=True)
            good = folder / "assets/snapshots/good.npz"
            np.savez(good, particle_q=np.zeros(1), **{"model.particle_mass": np.ones(1)})
            snapshot = {"path": "snapshots/good.npz", "sha256": run_quick_regression.sha256(good), "step": 0}
            window = type("Stopping", (_FakeWindow,), {"stopped": 8})
            case = {**CASE, "id": "slow", "snapshot": snapshot, "steps": 10}
            summary = run_quick_regression.run(
                _write(folder, {"version": 1, "cases": [case]}),
                folder / "out",
                precisions=("fp64",),
                device="cpu",
                asset_root=folder / "assets",
                windows={"sharpa": window},
            )
        self.assertEqual(summary["cases"][0]["status"], "FAIL")
        self.assertEqual(summary["cases"][0]["gates"]["stopped_steps"]["value"], 8)


@unittest.skipUnless(
    wp.is_cuda_available() and (INPUTS / "sharpa/recorded-control.json").is_file(), "requires CUDA and Sharpa inputs"
)
class TestQuickScenesCUDA(unittest.TestCase):
    def test_sharpa_window_two_steps(self):
        """Import the initial Sharpa state into its own window and publish two observed steps."""
        from newton.examples.softbody.monolithic_recording import state_arrays  # noqa: PLC0415
        from scripts.monolithic_reference.quick_scenes import SharpaWindow  # noqa: PLC0415

        window = SharpaWindow("fp32", "cuda:0")
        model = {"particle_mass": window.solver.model.particle_mass.numpy()}
        window.start(state_arrays(window.state), model, 0)
        rows = [window.advance() for _ in range(2)]
        self.assertEqual([row["step"] for row in rows], [1, 2])
        self.assertIn(rows[-1]["publication"], ("CONVERGED", "STOPPED_ACCEPTED"))
        self.assertGreaterEqual(rows[-1]["penetration"], 0.0)
        self.assertIn(rows[-1]["predictor_fallbacks"], (0, 1))
        self.assertGreater(window.weight, 0.0)

    def test_dropped_window_frees_its_solver(self):
        """A window is not in a reference cycle: dropped, its solver is freed without the cyclic collector."""
        from newton.examples.softbody.monolithic_recording import state_arrays  # noqa: PLC0415
        from scripts.monolithic_reference.quick_scenes import FrankaWindow, SharpaWindow  # noqa: PLC0415

        for name, window_type, inputs in (
            ("sharpa", SharpaWindow, INPUTS / "sharpa/recorded-control.json"),
            ("franka", FrankaWindow, INPUTS / "franka/sdf-cache"),
        ):
            with self.subTest(name):
                if not inputs.exists():
                    self.skipTest(f"requires {inputs}")
                window = window_type("fp32", "cuda:0")
                window.start(
                    state_arrays(window.state), {"particle_mass": window.solver.model.particle_mass.numpy()}, 0
                )
                window.advance()
                solver = weakref.ref(window.solver)
                # Frames a first-use import keeps until a collection must not hold the window; nothing is dropped yet.
                gc.collect()
                gc.disable()
                try:
                    del window
                    self.assertIsNone(solver(), f"the dropped {name} window still holds its solver")
                finally:
                    gc.enable()


if __name__ == "__main__":
    unittest.main(verbosity=2)
