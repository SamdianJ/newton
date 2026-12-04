# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Validate recording comparison, complete state data and runtime provenance."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from newton.examples.softbody.monolithic_recording import serial
from newton.solvers.experimental.monolithic import SolverMonolithic
from scripts.monolithic_reference import check_recording as recording
from scripts.monolithic_reference import run_cloth_benchmark, run_material_acceptance


class TestFailureStats(unittest.TestCase):
    def test_full_vector_export(self):
        """Retain every failed candidate value when the text repr truncates a large array."""
        values = np.linspace(-0.123456789, 0.987654321, 2048)
        values[17] = np.nan
        values.setflags(write=False)
        stats = SolverMonolithic.Stats(
            SolverMonolithic.Status.NONFINITE,
            rolled_back=True,
            step_generation=7,
            variational={"residual": values, "cloth_reactions": (values,), "cable_reactions": ()},
        )

        def fail():
            raise RuntimeError("injected failed step")

        run = SimpleNamespace(
            last_stats=stats, precision=SolverMonolithic.Precision.FP64, save_checkpoint=lambda *args: None
        )
        case = SimpleNamespace(
            solver=run,
            state=SimpleNamespace(particle_q=SimpleNamespace(numpy=lambda: np.zeros((0, 3)))),
            step=fail,
            steps=0,
            total_steps=1,
            common={"steps": 1, "checkpoint_step": 1},
            recipe={"checkpoint_step": 1},
            records=[],
            rest=[],
            peak_positions=[],
            triangles=[],
            positions=[],
            angles=[],
            coordinates=[],
            restart=None,
            natural_identity="fixture",
            resume_position_error=None,
            resume_theta_error=None,
            metrics=lambda: {},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = root / "recipe.json"
            recipe.write_text("{}")
            args = SimpleNamespace(
                output=root,
                recipe=recipe,
                device="cpu",
                pcg_mode="production",
                use_cuda_graph=False,
                precision="fp64",
                max_steps=1,
            )
            source = {"source_hashes": {"fixture": "unit"}}
            with (
                patch.object(run_material_acceptance, "MaterialAcceptance", return_value=case),
                patch.object(run_material_acceptance, "provenance", return_value=source),
            ):
                receipt = run_material_acceptance.run_case("material", args, source)
            self.assertEqual(receipt["status"], "FAIL")
            command = ["run_cloth_benchmark", "patch", "--output", str(root / "cloth")]
            with patch("sys.argv", command), patch.object(run_cloth_benchmark, "ClothBenchmark", return_value=case):
                with self.assertRaisesRegex(RuntimeError, "injected failed step"):
                    run_cloth_benchmark.main()
            for name in ("cloth", "material"):
                with self.subTest(runner=name):
                    self.assertTrue((root / name / "failure-stats.txt").is_file())
                    self.assertEqual(json.loads((root / name / "failure-stats.json").read_text()), serial(stats))


class TestContactFields(unittest.TestCase):
    def test_forces_match_publication_in_both_precisions(self):
        """Split committed contact forces by target in FP64 and FP32 without the FP64 audit."""
        from newton.examples.softbody.monolithic_recording import contact_fields, measure  # noqa: PLC0415
        from newton.tests.test_monolithic_solver_coupled import scene, solver  # noqa: PLC0415

        model = scene("cpu")
        for precision in ("fp64", "fp32"):
            with self.subTest(precision=precision):
                run = solver(model, precision=precision)
                state = run.create_state(dt=0.001)
                for _ in range(3):
                    run.step(state, state, model.control(), dt=0.001)
                fields = contact_fields(run, state)
                published = state._monolithic_coupled.contact_particle_force.numpy().astype(float).sum(axis=0)
                total = fields["ground_force"] + fields["robot_force"]
                self.assertGreater(np.linalg.norm(published), 0)
                tolerance = 1e-10 if precision == "fp64" else 1e-5
                np.testing.assert_allclose(total, published, rtol=tolerance, atol=tolerance * np.linalg.norm(published))
                self.assertTrue(np.isfinite(fields["penetration"]) and fields["penetration"] >= 0)
                mask = measure(run, state)["mask"]
                self.assertEqual(mask["max_all_penetration"], fields["penetration"])
                self.assertLessEqual(mask["max_masked_penetration"], mask["max_all_penetration"])
                self.assertEqual(mask["masked_active_count"], len(mask["masked_active_keys"]))

    def test_several_tets_are_rejected(self):
        """contact_fields serves single-tet scenes; two tet actors are rejected (P9e K15)."""
        from newton.examples.softbody.monolithic_recording import contact_fields  # noqa: PLC0415
        from newton.tests.test_monolithic_tet_multibody import tet_solver  # noqa: PLC0415

        run = tet_solver("cpu")
        state = run.create_state(dt=0.001)
        with self.assertRaisesRegex(ValueError, "Contact fields support at most one tet actor; the scene has 2"):
            contact_fields(run, state)


class TestGraspMetrics(unittest.TestCase):
    def test_frozen_definition(self):
        """Hold the object off the ground and above a quarter edge for every window step."""
        from newton.examples.softbody.monolithic_recording import GRASP_WINDOW_STEPS, grasp_metrics  # noqa: PLC0415

        def window(rise=0.02, ground=0.0, first=101, count=GRASP_WINDOW_STEPS):
            return [(first + i, rise, ground) for i in range(count)]

        def held(rows):
            return grasp_metrics(rows, initial_com_z=0.0, weight=1.0, edge=0.04)["held"]

        metrics = grasp_metrics(window(), initial_com_z=0.0, weight=1.0, edge=0.04)
        self.assertEqual((metrics["window_first_step"], metrics["window_last_step"]), (101, 600))
        self.assertEqual(metrics["window_steps"], GRASP_WINDOW_STEPS)
        self.assertAlmostEqual(metrics["min_com_rise_m"], 0.02)
        self.assertTrue(metrics["held"])
        # Both limits are inclusive.
        self.assertTrue(held(window(rise=0.01, ground=0.05)))
        self.assertFalse(held(window(rise=0.0099)))
        self.assertFalse(held(window(ground=-0.051)))
        self.assertFalse(held(window(rise=0.009, count=1) + window(first=102, count=GRASP_WINDOW_STEPS - 1)))
        # An incomplete or interrupted window is not a grasp.
        self.assertFalse(held(window(count=GRASP_WINDOW_STEPS - 1)))
        self.assertFalse(held(window(count=1) + window(first=103, count=GRASP_WINDOW_STEPS - 1)))
        empty = grasp_metrics([], initial_com_z=0.0, weight=1.0, edge=0.04)
        self.assertEqual((empty["window_steps"], empty["min_com_rise_m"], empty["held"]), (0, None, False))


class TestRecordingValidation(unittest.TestCase):
    def test_comparison_envelope(self):
        """Bound floating differences without relaxing metadata or layout equality."""
        reference = {
            "frame_steps": np.array([0, 1]),
            "frame_publication": np.array(["INITIAL", "CONVERGED"], dtype="U32"),
            "particle_q": np.array([[0.0], [1.0]]),
        }

        def compare(actual, limits=None):
            with patch.object(recording, "frames", side_effect=[[reference], [actual]]):
                return recording.compare(Path("reference"), Path("actual"), limits)["status"]

        self.assertEqual(compare(reference), "PASS_EXACT")
        changed = dict(reference, particle_q=np.array([[0.0], [1.125]]))
        self.assertEqual(compare(changed), "NOT_READY_TOLERANCE")
        self.assertEqual(compare(changed, {"particle_q": 0.25}), "PASS_FROZEN_ENVELOPE")
        self.assertEqual(compare(changed, {"particle_q": 0.0625}), "NOT_READY_TOLERANCE")
        changed = dict(reference, frame_publication=np.array(["INITIAL", "STOPPED_ACCEPTED"], dtype="U32"))
        self.assertEqual(compare(changed, {"frame_publication": 100}), "NOT_READY_TOLERANCE")
        changed = dict(reference, frame_steps=np.array([0, 2]))
        self.assertEqual(compare(changed, {"frame_steps": 100}), "NOT_READY_TOLERANCE")
        changed = dict(reference, particle_q=reference["particle_q"].astype(np.float32))
        with self.assertRaisesRegex(ValueError, "layouts differ"):
            compare(changed)

    def test_recording_integrity_gates(self):
        """Reject tampered chunks, missing history and wrong force generations."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = {
                name: np.zeros((2, 1))
                for name in ("joint_q", "joint_qd", "particle_q", "particle_qd", "history.link_vsym")
            }
            values.update(
                {"history.force_generation": np.array([[0], [1]]), "history.force_valid": np.array([[0], [1]])}
            )
            np.savez(root / "initial.npz", **{name: a[0] for name, a in values.items()})
            np.savez(root / "final.npz", **{name: a[-1] for name, a in values.items()})
            values.update(
                frame_steps=np.array([0, 1]),
                frame_times=np.array([0, 0.001]),
                frame_publication=np.array(["INITIAL", "CONVERGED"]),
            )
            path = root / "frames.npz"

            def write(arrays):
                np.savez(path, **arrays)
                (root / "trajectory-index.json").write_text(
                    json.dumps(
                        {
                            "chunks": [{"path": path.name, "count": 2, "sha256": recording.sha(path)}],
                            "includes_initial": True,
                            "total_frames": 2,
                        }
                    )
                )

            write(values)
            with gzip.open(root / "steps.jsonl.gz", "wt") as stream:
                stream.write(
                    json.dumps(
                        {
                            "step": 1,
                            "time": 0.001,
                            "publication": "CONVERGED",
                            "force_valid": 1,
                            "force_generation": 1,
                            "stats": {"rolled_back": False, "min_det_f": 1},
                        }
                    )
                    + "\n"
                )
            (root / "summary.json").write_text(json.dumps({"complete": True, "published_steps": 1}))
            self.assertEqual(recording.check(root, 1)["status"], "PASS")
            with path.open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                recording.check(root, 1)
            write({key: value for key, value in values.items() if key != "history.link_vsym"})
            with self.assertRaisesRegex(ValueError, "state schema"):
                recording.check(root, 1)
            invalid = dict(values)
            invalid["history.force_generation"] = np.array([[0], [2]])
            write(invalid)
            with self.assertRaisesRegex(ValueError, "generation mismatch"):
                recording.check(root, 1)


if __name__ == "__main__":
    unittest.main()
