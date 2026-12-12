# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the contact and cable acceptance evidence."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.monolithic_reference import feature_verdict
from scripts.monolithic_reference.cable_benchmarks import CableBenchmark
from scripts.monolithic_reference.cloth_contact_run import contact_totals
from scripts.monolithic_reference.run_cable_benchmark import balance_peaks
from scripts.monolithic_reference.run_rigid_contact import judge
from scripts.monolithic_reference.verify_contact_run import check_cloth_rows, check_identity


class TestContactVerdict(unittest.TestCase):
    def test_missing_balance_gate(self):
        case = SimpleNamespace(
            recipe={"gates": {"raw_position_residual": 1e-9, "raw_theta_residual": 1e-11}},
            metrics=lambda: {"complete": True, "raw_theta_residual": 0.0, "raw_theta_residual_excess": 0.0},
        )
        with self.assertRaisesRegex(AssertionError, "raw_position_residual"):
            CableBenchmark.check_final(case, accuracy=False)

    def test_cloth_rejects_dropped_trial_even_after_publication(self):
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

    def test_intermediate_balance_peak_and_floor(self):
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
            {"energy": float("nan")},
            {"penetration": 0.003},
            {"step_motion": 0.09},
            {"step_motion": 0.0},
            {"status": "regularization_exhausted"},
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
        audit = {
            "shape_evaluations": 4,
            "cloth_evaluations": 4,
            "shape_dropped": 0,
            "query_dropped": 0,
            "cloth_dropped": 0,
            "cloth_overflow": 0,
        }
        rows = [
            {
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
        check_cloth_rows(rows, quality, summary)
        for change in (
            {"request": 1},
            {"stats_fresh": False},
            {"force_generation": 0},
            {"status": "success"},
            {"requested_dt_s": 0.01},
            {"contact_counts": audit | {"shape_dropped": 1}},
            {"contact_counts": {}},
        ):
            bad = rows.copy()
            bad[2] = rows[2] | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_cloth_rows(bad, quality, summary)
        for bad in (quality[1:], quality[:-1], [*quality[:-2], {"step": 25, "geometry_checked": False}, quality[-1]]):
            with self.assertRaises(ValueError):
                check_cloth_rows(rows, bad, summary)
