# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify auditable restart of real cable benchmark runs."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp


def imported_reference_modules(name):
    """Return the repository paths of every reference module a fresh import of ``name`` loads."""
    root = Path(__file__).resolve().parents[2]
    code = (
        "import importlib, json, sys; importlib.import_module(sys.argv[1]); "
        "print(json.dumps([m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)]))"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, name],
        cwd=root,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    package = root / "scripts/monolithic_reference"
    paths = (Path(p).resolve() for p in json.loads(result.stdout.splitlines()[-1]))
    return {str(p.relative_to(root)) for p in paths if p.parent == package and p.name != "__init__.py"}


class TestMonolithicCableBenchmark(unittest.TestCase):
    def test_helix_recipe_tolerances_reach_the_solver(self):
        """The FP64 helix runs with its recipe's residual tolerances, whether the precision is named by string or
        enum; FP32 and the cantilever keep the solver's defaults."""
        from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415
        from scripts.monolithic_reference.cable_benchmarks import RECIPES, CableBenchmark  # noqa: PLC0415

        tolerances = RECIPES["localized_helix"]["fp64_residual_tolerances"]
        cases = [
            ("localized_helix", "fp64", True),
            ("localized_helix", SolverMonolithic.Precision.FP64, True),
            ("localized_helix", "fp32", False),
            ("cantilever", "fp64", False),
        ]
        with wp.ScopedDevice("cpu"):
            for kind, precision, expected in cases:
                with self.subTest(kind=kind, precision=precision):
                    case = CableBenchmark(kind, segments=8, precision=precision, device="cpu")
                    # Absolute force and torque targets, then the FP64 relative tolerances.
                    policy = case.solver._coupled_config["convergence_policy"]
                    if expected:
                        np.testing.assert_array_equal(
                            policy[:4], [tolerances["force"], tolerances["torque"], *[tolerances["relative"]] * 2]
                        )
                    else:
                        self.assertNotIn("residual_tolerances", case.solver_options)

    def test_loading_transition(self):
        """S004-HELIX-01: rotate, shorten and hold one step each with the helix recipe's single-step increments. Each
        step's raw position and angle residuals stay within the frozen gates: with the default FP64 relative term the
        shortening step's predictor imbalance (5.8e-3 N) let every position row stop at 5.8e-9 N and the block L2
        reach 1.97 and 5.47 times the gate."""
        from scripts.monolithic_reference.cable_benchmarks import CableBenchmark  # noqa: PLC0415
        from scripts.monolithic_reference.numerical_gates import blocks, gate_floor  # noqa: PLC0415

        with wp.ScopedDevice("cpu"):
            case = CableBenchmark("localized_helix", segments=360, precision="fp64", device="cpu")
            r = case.recipe
            case.recipe = dict(
                r,
                rotation_steps=1,
                rotation_turns=r["rotation_turns"] / r["rotation_steps"],
                shortening_steps=1,
                shortening=r["shortening"] / r["shortening_steps"],
            )
            for step in (1, 2, 3):
                case.step()
                solver = case.solver
                residual = np.abs(np.asarray(solver.last_stats.variational["residual"], dtype=float))
                floor = gate_floor(solver)
                for part, group in (("position", "x"), ("theta", "theta")):
                    rows = dict(blocks(solver))[f"cable_0_{group}"]
                    gate = max(r["gates"][f"raw_{part}_residual"], np.linalg.norm(floor[rows]))
                    self.assertLessEqual(np.linalg.norm(residual[rows]), gate, f"step {step} {part}")

    def test_preserve_before_first_excess(self):
        """Keep the actual pre-step checkpoint when only the middle residual exceeds its gate."""
        from scripts.monolithic_reference import run_cable_benchmark as runner  # noqa: PLC0415

        step = runner.CableBenchmark.step

        def inject(case):
            step(case)
            if case.steps == 2:
                case.balance_history[-1]["position"] = 2e-9
                case.maximum_residual.update(position=2e-9, position_excess=2.0)

        with tempfile.TemporaryDirectory() as folder:
            args = [
                "benchmark",
                "localized_helix",
                "--segments",
                "32",
                "--output",
                str(Path(folder) / "case"),
                "--progress-every",
                "1",
            ]
            with patch("sys.argv", [*args, "--max-steps", "2"]), patch.object(runner.CableBenchmark, "step", inject):
                runner.main()
            with patch("sys.argv", [*args, "--max-steps", "3", "--resume"]):
                runner.main()
            root = Path(folder) / "case"
            receipt = json.loads((root / "receipt.json").read_text())
            self.assertEqual(receipt["balance_peaks"]["position"]["first_excess"], 2)
            self.assertEqual(receipt["first_excess"]["step"], 2)
            runner.checkpoint_state(root / "before-first-excess.npz", 1, 32)

    def test_progress_resume_and_identity_rejection(self):
        """Shortened ``test_progress_resume_and_identity_rejection_long``: progress every 2 steps, resumed to 3.

        Keeps every assertion of the long test: a fresh-process run saves progress at step 2, a fresh-process
        resume to step 3 matches a 3-step continuous run bitwise, the PARTIAL receipt records the resumed step
        and precision and covers every reference module the benchmark imports, and changed EA or precision, a
        failed receipt and a corrupted checkpoint are rejected without touching the receipt. The four rejections
        run in this process through ``main()`` with the module inventory of the recorded receipt, so their identity
        differs only in the argument under test (the corrupted checkpoint is reached only when the rest of the
        identity matches). Only the long version uses the default progress cadence (100 steps) and rejects in
        fresh processes. 2/3/3 steps: with 10/11/11 the fresh processes (4-5 s each) and steps took 31.5 s on CPU,
        over the unit budget (user decision 2026-12-06).
        """
        from scripts.monolithic_reference import run_cable_benchmark  # noqa: PLC0415

        source = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = ("cantilever", "--segments", "32", "--progress-every", "2")

            def run(name, *options):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "scripts.monolithic_reference.run_cable_benchmark",
                        *arguments,
                        "--output",
                        str(root / name),
                        *options,
                    ],
                    cwd=source,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])

            run("resumed", "--max-steps", "2")
            self.assertEqual(json.loads((root / "resumed/progress.json").read_text())["step"], 2)
            # A killed worker leaves the starting receipt and a complete progress checkpoint.
            receipt = root / "resumed/receipt.json"
            interrupted = json.loads(receipt.read_text())
            interrupted["status"] = "INCOMPLETE"
            interrupted.pop("identity_end", None)
            receipt.write_text(json.dumps(interrupted))
            run("resumed", "--resume", "--max-steps", "3")
            run("continuous", "--max-steps", "3")
            receipt = root / "resumed/receipt.json"
            original = receipt.read_bytes()
            record = json.loads(original)
            self.assertEqual(record["status"], "PARTIAL")
            self.assertEqual(record["metrics"]["steps"], 3)
            self.assertEqual(record["resumed_from_step"], 2)
            self.assertEqual(record["precision"], "fp64")
            # The receipt identity covers every reference module the benchmark imports.
            self.assertLessEqual(
                imported_reference_modules("scripts.monolithic_reference.cable_benchmarks"), record["sha256"].keys()
            )
            with np.load(root / "resumed/final.npz") as resumed, np.load(root / "continuous/final.npz") as continuous:
                for key in resumed.files:
                    np.testing.assert_array_equal(resumed[key], continuous[key])
            # This process has loaded other reference modules; hash the recorded runner's inventory instead.
            modules = [
                source / name
                for name in record["sha256"]
                if name.startswith("scripts/monolithic_reference/") and name.endswith(".py")
            ]

            def reject(*options):
                argv = ["run_cable_benchmark", *arguments, "--output", str(root / "resumed"), "--resume", *options]
                with (
                    patch("sys.argv", argv),
                    patch.object(run_cable_benchmark, "loaded_reference_modules", return_value=modules),
                    self.assertRaises(ValueError) as caught,
                ):
                    run_cable_benchmark.main()
                return str(caught.exception)

            for options in (("--ea-multiplier", "10"), ("--precision", "fp32")):
                self.assertIn("identical source, recipe and execution arguments", reject(*options))
            self.assertEqual(receipt.read_bytes(), original)
            record["status"] = "FAIL"
            receipt.write_text(json.dumps(record))
            self.assertIn("failed experiment cannot be resumed", reject())
            receipt.write_bytes(original)
            metadata = root / "resumed/progress.json"
            raw = metadata.read_bytes()
            metadata.write_text(json.dumps(json.loads(raw) | {"step": 1}))
            self.assertIn("Progress was modified", reject())
            metadata.write_bytes(raw)
            checkpoint = root / "resumed/progress.npz"
            checkpoint.write_bytes(checkpoint.read_bytes() + b"corrupted")
            self.assertIn("checkpoint and metadata do not match", reject())
            self.assertEqual(receipt.read_bytes(), original)

    def test_progress_resume_and_identity_rejection_long(self):
        """Resume actual steps exactly and reject mismatched, corrupt or failed evidence."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def run(name, *options, success=True):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "scripts.monolithic_reference.run_cable_benchmark",
                        "cantilever",
                        "--segments",
                        "32",
                        "--output",
                        str(root / name),
                        *options,
                    ],
                    cwd=Path(__file__).resolve().parents[2],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode == 0, success, result.stderr[-2000:])
                return result.stderr

            run("resumed", "--max-steps", "100")
            run("resumed", "--resume", "--max-steps", "101")
            run("continuous", "--max-steps", "101")
            receipt = root / "resumed/receipt.json"
            original = receipt.read_bytes()
            record = json.loads(original)
            self.assertEqual(record["status"], "PARTIAL")
            self.assertEqual(record["metrics"]["steps"], 101)
            self.assertEqual(record["resumed_from_step"], 100)
            self.assertEqual(record["precision"], "fp64")
            # The receipt identity covers every reference module the benchmark imports.
            self.assertLessEqual(
                imported_reference_modules("scripts.monolithic_reference.cable_benchmarks"), record["sha256"].keys()
            )
            with np.load(root / "resumed/final.npz") as resumed, np.load(root / "continuous/final.npz") as continuous:
                for key in resumed.files:
                    np.testing.assert_array_equal(resumed[key], continuous[key])
            for options in (("--ea-multiplier", "10"), ("--precision", "fp32")):
                error = run("resumed", "--resume", *options, success=False)
                self.assertIn("identical source, recipe and execution arguments", error)
            self.assertEqual(receipt.read_bytes(), original)
            record["status"] = "FAIL"
            receipt.write_text(json.dumps(record))
            error = run("resumed", "--resume", success=False)
            self.assertIn("failed experiment cannot be resumed", error)
            receipt.write_bytes(original)
            checkpoint = root / "resumed/progress.npz"
            checkpoint.write_bytes(checkpoint.read_bytes() + b"corrupted")
            error = run("resumed", "--resume", success=False)
            self.assertIn("checkpoint and metadata do not match", error)
            self.assertEqual(receipt.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
