# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the contact and cable acceptance evidence."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.monolithic_reference import feature_verdict, verify_contact_run
from scripts.monolithic_reference.cable_benchmarks import CableBenchmark
from scripts.monolithic_reference.cloth_contact_run import contact_totals
from scripts.monolithic_reference.run_cable_benchmark import balance_peaks
from scripts.monolithic_reference.run_rigid_contact import judge, setup
from scripts.monolithic_reference.verify_contact_run import check_cloth_rows, check_identity, check_rigid_setup


class TestContactVerdict(unittest.TestCase):
    def test_verify_every_replay(self):
        """Keep failed and missing replays separate and check the remaining controls."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for case in verify_contact_run.CLOTH:
                (root / f"cloth-{case}").mkdir()
            with patch.object(verify_contact_run, "check_cloth") as check:
                self.assertEqual(verify_contact_run.main(["E2", folder]), 0)
                self.assertEqual(check.call_count, 5)
            with patch.object(verify_contact_run, "check_cloth") as check:
                check.side_effect = [
                    AttributeError("null record"),
                    OverflowError("invalid coordinate"),
                    None,
                    None,
                    None,
                ]
                self.assertEqual(verify_contact_run.main(["E2", folder]), 1)
                self.assertEqual(check.call_count, 5)
            (root / "cloth-pair").rmdir()
            with patch.object(verify_contact_run, "check_cloth") as check:
                self.assertEqual(verify_contact_run.main(["E2", folder]), 2)
                check.side_effect = [ValueError("dropped trial"), None, None, None]
                self.assertEqual(verify_contact_run.main(["E2", folder]), 1)
                self.assertEqual(check.call_count, 8)
            for case in verify_contact_run.RIGID:
                for precision in ("fp32", "fp64"):
                    (root / f"{case}-{precision}").mkdir()
            with patch.object(verify_contact_run, "check_rigid") as check:
                self.assertEqual(verify_contact_run.main(["E3", folder]), 2)
                for case in verify_contact_run.RIGID:
                    (root / f"{case}-cuda-fp32").mkdir()
                self.assertEqual(verify_contact_run.main(["E3", folder]), 0)
                self.assertEqual(check.call_count, 15)
                check.assert_any_call(root / "rigid-pile-cuda-fp32", "rigid-pile", "fp32", "cuda:0")

    def test_missing_balance_gate(self):
        """Reject missing hard gates even when approximation checks are disabled."""
        case = SimpleNamespace(
            recipe={"gates": {"raw_position_residual": 1e-9, "raw_theta_residual": 1e-11}},
            metrics=lambda: {"complete": True, "raw_theta_residual": 0.0, "raw_theta_residual_excess": 0.0},
        )
        with self.assertRaisesRegex(AssertionError, "raw_position_residual"):
            CableBenchmark.check_final(case, accuracy=False)

    def test_cloth_rejects_dropped_trial_even_after_publication(self):
        """Reject losses from any contact channel even when the run finishes."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            data = {
                "status": "COMPLETE",
                "published_steps": 750,
                "planned_steps": 750,
                "publication_counts": {"CONVERGED": 615, "STOPPED_ACCEPTED": 135, "HARD_FAILURE": 0},
            }
            audit = {"steps": 750, "shape_dropped": 0, "query_dropped": 0, "cloth_dropped": 0, "cloth_overflow": 0}
            for change in (
                {"shape_dropped": 1},
                {"query_dropped": 1},
                {"cloth_dropped": 1},
                {"cloth_overflow": 1},
                {"steps": 749},
                {"cloth_dropped": None},
                {"shape_dropped": -1},
                {},
            ):
                with self.subTest(change=change):
                    data["contact_audit"] = audit | change
                    path.write_text(json.dumps(data))
                    result = feature_verdict.verdict("cloth-observation", path)
                    self.assertEqual(result["status"], "FAIL" if change else "PASS")

    def test_point_cloud_requires_audit_and_consistent_publications(self):
        """Require contact evidence and reconcile all counted publications."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            path.with_name("manifest.json").write_text(json.dumps({"arguments": {"method": "point-cloud"}}))
            data = {
                "status": "COMPLETE",
                "published_steps": 2,
                "planned_steps": 2,
                "attempted_requests": 2,
                "publication_counts": {"CONVERGED": 1, "STOPPED_ACCEPTED": 1, "HARD_FAILURE": 0},
            }
            audit = {"steps": 2, "shape_dropped": 0, "query_dropped": 0, "cloth_dropped": 0, "cloth_overflow": 0}
            for change in (
                {},
                {"contact_audit": audit, "attempted_requests": 3},
                {
                    "contact_audit": audit,
                    "publication_counts": {"CONVERGED": 2, "STOPPED_ACCEPTED": 1, "HARD_FAILURE": 0},
                },
            ):
                with self.subTest(change=change):
                    path.write_text(json.dumps(data | change))
                    self.assertEqual(feature_verdict.verdict("cloth-observation", path)["status"], "FAIL")

            data.pop("attempted_requests")
            for change in ({}, {"method": "point-cloud"}):
                path.write_text(json.dumps(data | change))
                self.assertEqual(feature_verdict.verdict("cloth-observation", path)["status"], "FAIL")
            path.write_text(json.dumps(data | {"method": "off"}))
            self.assertEqual(feature_verdict.verdict("cloth-observation", path)["status"], "ERROR")

    def test_intermediate_balance_peak_and_floor(self):
        """Find intermediate excesses and distinguish the two block floors."""
        gates = {"raw_position_residual": 1e-9, "raw_theta_residual": 1e-11}
        rows = [
            {"step": i, "position": 1e-10, "position_floor": 0.0, "theta": 2e-11, "theta_floor": 4e-11}
            for i in range(1, 5)
        ]
        rows[1]["position"] = 2e-9
        rows[2]["position"] = 5e-9
        result = balance_peaks(rows, gates, 4)
        self.assertEqual(result["position"], {"first_excess": 2, "step": 3, "ratio": 5.0})
        self.assertIsNone(result["theta"]["first_excess"])
        self.assertEqual(result["theta"]["ratio"], 0.5)
        for invalid in (rows[:-1], [rows[0]] * 4, [*rows[:3], dict(rows[3], theta_floor=float("nan"))]):
            with self.assertRaises(ValueError):
                balance_peaks(invalid, gates, 4)

    def test_observation_requires_every_pool(self):
        """Retain known losses without counting unobserved requests."""
        counts = {
            "shape_evaluations": 6,
            "cloth_evaluations": 7,
            "shape_dropped": 0,
            "query_dropped": 0,
            "cloth_dropped": 0,
            "cloth_overflow": 0,
        }
        self.assertEqual(contact_totals([counts, dict(counts, shape_dropped=2)])["shape_dropped"], 2)
        # A failed shape evaluation short-circuits the point-cloud producer.
        interrupted = dict(counts, shape_dropped=22, cloth_evaluations=None, cloth_dropped=None, cloth_overflow=None)
        total = contact_totals([counts, interrupted])
        self.assertEqual(total["steps"], 1)
        self.assertEqual(total["shape_dropped"], 22)
        for missing in counts:
            incomplete = counts.copy()
            del incomplete[missing]
            self.assertEqual(contact_totals([counts, incomplete])["steps"], 1)

    def test_stationary_rollback_and_physical_guards(self):
        """Detect frozen states, invalid publication labels and unphysical motion."""
        good = {
            "energy": 1.0,
            "penetration": 0.0,
            "impact": True,
            "rollback": False,
            "converged": True,
            "advanced": True,
            "status": "success",
            "step_motion": 0.002,
        }
        rows = [{**good, "step": i} for i in range(1, 69)]
        self.assertFalse(judge(rows, 1.0))
        for change in (
            {"energy": 1.01},
            {"impact": "False"},
            {"energy": float("nan")},
            {"penetration": 0.003},
            {"step_motion": 0.09},
            {"step_motion": 0.0},
            {"status": "regularization_exhausted"},
            {"status": "nonfinite", "converged": False},
            {"status": "contact_overflow", "converged": False},
            {"status": "other", "converged": False},
            {"rollback": True},
            {"advanced": False},
            {"step": 23},
        ):
            with self.subTest(change=change):
                bad = rows.copy()
                bad[55] = rows[55] | change
                self.assertTrue(judge(bad, 1.0))
        self.assertTrue(judge(rows[:-1], 1.0))
        self.assertTrue(judge([r | {"impact": False} for r in rows], 1.0))

    def test_binds_both_source_snapshots(self):
        """Reject changed sources, inputs, imports or a dirty checkout."""
        source = {
            "clean": True,
            "tree": "tree",
            "source_sha": "sha",
            "code_sha256": "tools",
            "inputs": {"recipe": "sha", "method": "config"},
            "newton": "newton/__init__.py",
        }
        proof = {"identity": source, "identity_end": source}
        check_identity(proof, source)
        for key in source:
            for side in proof:
                with self.subTest(key=key, side=side), self.assertRaises(ValueError):
                    check_identity(proof | {side: source | {key: None}}, source)
        dirty = source | {"clean": False}
        with self.assertRaises(ValueError):
            check_identity({"identity": dirty, "identity_end": dirty}, dirty)
        with self.assertRaises(RuntimeError):
            feature_verdict.run_identity("/other/newton/__init__.py")

    def test_cloth_replays_requests_and_geometry(self):
        """Check every publication, request and geometry sample against the summary."""
        audit = {
            "shape_evaluations": 4,
            "cloth_evaluations": 4,
            "shape_dropped": 0,
            "query_dropped": 0,
            "cloth_dropped": 0,
            "cloth_overflow": 0,
        }
        config = {"method": "point-cloud", "candidate_capacity": 32768}
        rows = [
            {
                "method_diagnostics": {
                    "method": "point-cloud",
                    "enabled": True,
                    "force_valid": True,
                    "generation": i + 1,
                    "configuration": {"candidate_capacity": 32768},
                },
                "request": i,
                "generation": i + 1,
                "force_generation": i + 1,
                "requested_dt_s": 0.002,
                "stats_fresh": True,
                "publication_status": "CONVERGED",
                "status": "success",
                "contact_counts": audit,
            }
            for i in range(26)
        ]
        rows[2].update(publication_status="STOPPED_ACCEPTED", status="regularization_exhausted")
        quality = [{"step": i, "geometry_checked": i in (1, 25, 26)} for i in range(1, 27)]
        summary = {
            "planned_steps": 26,
            "publication_counts": {"CONVERGED": 25, "STOPPED_ACCEPTED": 1, "HARD_FAILURE": 0},
            "contact_audit": contact_totals([audit] * 26),
            "stopped_steps": [{"step": 3}],
            "observer_errors": [],
        }
        check_cloth_rows(rows, quality, summary, config)
        for change in (
            {"method": "off"},
            {"force_valid": False},
            {"enabled": False},
            {"generation": 0},
            {"configuration": {"candidate_capacity": 8192}},
        ):
            bad = rows.copy()
            bad[2] = rows[2] | {"method_diagnostics": rows[2]["method_diagnostics"] | change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_cloth_rows(bad, quality, summary, config)
        for change in (
            {"request": 1},
            {"stats_fresh": False},
            {"force_generation": 0},
            {"status": "success"},
            {"status": "nonfinite"},
            {"status": "contact_overflow"},
            {"requested_dt_s": 0.01},
            {"contact_counts": audit | {"shape_dropped": 1}},
            {"contact_counts": {}},
        ):
            bad = rows.copy()
            bad[2] = rows[2] | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_cloth_rows(bad, quality, summary, config)
        for bad in (quality[1:], quality[:-1], [*quality[:-2], {"step": 25, "geometry_checked": False}, quality[-1]]):
            with self.assertRaises(ValueError):
                check_cloth_rows(rows, bad, summary, config)

    def test_centered_cannot_stand_in_for_impact(self):
        """Bind case, precision, graph and positions independently of the summary."""
        config = setup("centered", "cpu", "fp32")
        pos = np.asarray([obj["pos"] for obj in config["objects"]], dtype=np.float32).tolist()
        first = {
            "setup": config,
            "initial_energy": 1.0,
            "initial_position": pos,
            "position": pos,
            "z": [v[2] for v in pos],
            "step_motion": 0.0,
        }
        check_rigid_setup([first], 1.0, "centered", "fp32", "cpu")
        for case, prec, dev in (
            ("box-pair", "fp32", "cpu"),
            ("rigid-pile", "fp32", "cpu"),
            ("centered", "fp64", "cpu"),
            ("centered", "fp32", "cuda:0"),
        ):
            with self.subTest(case=case, precision=prec, device=dev), self.assertRaises(ValueError):
                check_rigid_setup([first], 1.0, case, prec, dev)
        for change in ({"initial_position": pos[:1]}, {"step_motion": 1.0}, {"z": [1.0, 2.0]}):
            with self.assertRaises(ValueError):
                check_rigid_setup([first | change], 1.0, "centered", "fp32", "cpu")

    def test_missing_recipe_preserves_invalid_end_snapshot(self):
        """Report an unreadable input without masking a solver failure."""
        with tempfile.TemporaryDirectory() as folder:
            record = feature_verdict.end_identity(
                feature_verdict.ROOT / "newton/__init__.py", Path(folder) / "gone.json"
            )
            self.assertFalse(record["clean"])
            self.assertIn("gone.json", record["error"])

    def test_cloth_missing_or_swapped_chunks(self):
        """Reject a missing mesh, a reordered frame or a changed chunk despite a complete summary."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("summary.json", "manifest.json", "steps.jsonl", "quality.jsonl", "initial-geometry.json"):
                (root / name).write_text("{}")
            x = np.zeros((1, 3, 3), dtype=np.float32)
            np.savez(root / "mesh.npz", reference=x[0])
            for i in range(2):
                np.savez(root / f"states-{i:04d}.npz", step=[i + 1], x=x, v=x)

            def seal():
                (root / "files.sha256").write_text(
                    "".join(
                        f"{verify_contact_run.digest(p)}  {p.name}\n"
                        for p in root.iterdir()
                        if p.name != "files.sha256"
                    )
                )

            seal()
            verify_contact_run.check_cloth_files(root, 2)
            for name in ("initial-geometry.json", "mesh.npz", "states-0000.npz"):
                path = root / name
                data = path.read_bytes()
                path.unlink()
                with self.assertRaises((OSError, ValueError)):
                    verify_contact_run.check_cloth_files(root, 2)
                path.write_bytes(data)
            (root / "states-0000.npz").write_bytes((root / "states-0001.npz").read_bytes())
            seal()
            with self.assertRaises(ValueError):
                verify_contact_run.check_cloth_files(root, 2)

    def test_checkpoint_content_and_step(self):
        """Require the saved generation and a finite restored cable state."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.npz"
            data = {
                "particle_q": np.zeros((5, 3)),
                "history.cable_theta": np.zeros(4),
                "history.cable_ref_twist": np.zeros(3),
                "history.force_generation": np.array([2]),
            }
            np.savez(path, **data)
            verify_contact_run.checkpoint_state(path, 2, 4)
            with self.assertRaises(ValueError):
                verify_contact_run.checkpoint_state(path, 3, 4)
            data["history.cable_theta"][0] = np.nan
            np.savez(path, **data)
            with self.assertRaises(ValueError):
                verify_contact_run.checkpoint_state(path, 2, 4)
            path.write_bytes(b"not a checkpoint")
            with self.assertRaises(ValueError):
                verify_contact_run.checkpoint_state(path, 2, 4)
