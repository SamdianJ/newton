# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for the contact and cable acceptance evidence."""

import contextlib
import io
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
from scripts.monolithic_reference.run_rigid_contact import (
    DT,
    PRESET,
    STEPS,
    SURFACE_MOTION_LIMIT,
    bounding_radii,
    depths,
    initial_rotations,
    judge,
    penetration_peaks,
    rotations,
    setup,
    surface_motion,
    thinnest,
)
from scripts.monolithic_reference.verify_contact_run import check_cloth_rows, check_identity, check_rigid_setup


class TestContactVerdict(unittest.TestCase):
    def test_cloth_inputs_follow_the_registered_jobs(self):
        """Each E2 cloth case is judged against the recipe and point-cloud configuration its registered
        cloth-point-cloud job runs (self-fold has its own configuration, unlike pair)."""
        root = Path(verify_contact_run.__file__).resolve().parents[2]
        registry = json.loads((root / "scripts/monolithic_reference/fixtures/feature_guards.json").read_text())
        feature = next(f for f in registry["features"] if f["id"] == "cloth-point-cloud")
        commands = [feature["daily"]["command"][0]] + [e["command"][0] for e in feature.get("extra", [])]
        registered = {}
        for command in commands:
            recipe = command[command.index("--recipe") + 1]
            config = command[command.index("--method-config") + 1]
            case = command[1] if command[0] == "run_cloth_contact" else Path(recipe).stem[len("cloth_stack_") : -3]
            registered[case] = (recipe, config)
        self.assertEqual(set(registered), set(verify_contact_run.CLOTH))
        for case, (recipe, config) in registered.items():
            with self.subTest(case=case):
                expected = tuple(str(path.relative_to(root)) for path in verify_contact_run.cloth_inputs(case))
                self.assertEqual(expected, (recipe, config))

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
            detail = {"failures": [], "converged": 68, "stopped": [], "rollbacks": [], "penetration_peaks": {}}
            with patch.object(verify_contact_run, "check_rigid", return_value=detail) as check:
                self.assertEqual(verify_contact_run.main(["E3", folder]), 2)
                for case in verify_contact_run.RIGID:
                    (root / f"{case}-cuda-fp32").mkdir()
                self.assertEqual(verify_contact_run.main(["E3", folder]), 0)
                self.assertEqual(check.call_count, 15)
                check.assert_any_call(root / "rigid-pile-cuda-fp32", "rigid-pile", "fp32", "cuda:0")

    def test_verdict_record_binds_identity(self):
        """Write the group verdict with the checkout's identity, each run's result and its stopped steps."""
        detail = {
            "failures": [],
            "converged": 67,
            "stopped": [57],
            "rollbacks": [],
            "penetration_peaks": {"box1-box2": {"depth": 0.0019, "step": 57}},
        }
        failed = detail | {"failures": ["penetration:ball1-ground"]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for case in verify_contact_run.RIGID:
                for name in ("fp32", "fp64", "cuda-fp32"):
                    (root / f"{case}-{name}").mkdir()
            (root / "rigid-pile-fp32" / "summary.json").write_text("{}")
            out = root / "verdict.json"
            with patch.object(verify_contact_run, "check_rigid", side_effect=[failed] + [detail] * 8):
                self.assertEqual(verify_contact_run.main(["E3", folder, "--output", str(out)]), 1)
            record = json.loads(out.read_text())
            # A changed run directory gives a different record.
            (root / "rigid-pile-fp32" / "summary.json").write_text("{ }")
            with patch.object(verify_contact_run, "check_rigid", side_effect=[failed] + [detail] * 8):
                verify_contact_run.main(["E3", folder, "--output", str(out)])
            changed = json.loads(out.read_text())
            # Invalid invocations exit with their own status, not with that of a missing run.
            for argv in (["E3", folder, "--device", "cpu"], ["box-pair", folder]):
                with self.subTest(argv=argv), self.assertRaises(SystemExit) as raised:
                    with contextlib.redirect_stderr(io.StringIO()):
                        verify_contact_run.main(argv)
                self.assertEqual(raised.exception.code, verify_contact_run.USAGE_ERROR)
        self.assertEqual(record["runs"][0]["files"], {"summary.json": verify_contact_run.digest_bytes(b"{}")})
        self.assertNotEqual(changed["runs"][0]["files"], record["runs"][0]["files"])
        self.assertEqual(record["runs"][1]["files"], {})
        self.assertEqual(
            record["identity"], feature_verdict.run_identity(feature_verdict.ROOT / "newton/__init__.py", PRESET)
        )
        self.assertEqual(record["counts"], {"PASS": 8, "FAIL": 1, "NOT_RUN": 0})
        self.assertEqual(record["exit"], 1)
        self.assertEqual(len(record["runs"]), 9)
        self.assertEqual(record["runs"][0]["result"], "FAIL")
        self.assertEqual(record["runs"][0]["reason"], "penetration:ball1-ground")
        self.assertTrue(all(run["stopped"] == [57] for run in record["runs"]))

    def test_check_rigid_judges_recorded_runs(self):
        """Judge a recorded run from its steps, and refuse a summary that disagrees with them."""
        identity = {
            "source_sha": "sha",
            "tree": "tree",
            "clean": True,
            "code_sha256": "code",
            "newton": "newton/__init__.py",
            "inputs": {},
        }
        config = setup("box-pair", "cpu", "fp32")
        objects = config["objects"]
        radii = bounding_radii(objects)
        p0 = np.asarray([o["pos"] for o in objects], dtype=np.float32).astype(float)
        q0 = np.asarray(initial_rotations(objects), dtype=np.float32).astype(float)

        def run(folder, *, sink=0.001, rows_edit=None, summary_edit=None):
            """box2 falls onto box1 and comes to rest ``sink`` deep; box1 drifts so that every step advances."""
            folder.mkdir()
            rows, previous = [], p0
            for k in range(1, STEPS + 1):
                pos = p0.copy()
                pos[0, 0] += 1e-6 * k
                pos[1, 2] = max(0.2 - 0.002 * k, 0.11 + 0.04 - sink)
                overlap, pairs = depths(pos, rotations(q0), objects)
                rows.append(
                    {
                        "step": k,
                        "energy": 1.0 - 0.001 * k,
                        "penetration": max(pairs.values()),
                        "penetration_pairs": pairs,
                        "impact": bool(overlap >= 0),
                        "position": pos.tolist(),
                        "rotation": q0.tolist(),
                        "z": pos[:, 2].tolist(),
                        "step_motion": float(np.linalg.norm(pos - previous, axis=1).max()),
                        "surface_motion": surface_motion(previous, q0, pos, q0, radii),
                        "advanced": True,
                        "converged": True,
                        "rollback": False,
                        "status": "success",
                        "state_hash": f"{k:064x}",
                    }
                )
                previous = pos
            rows[0] |= {
                "setup": config,
                "initial_energy": 1.0,
                "initial_position": p0.tolist(),
                "initial_rotation": q0.tolist(),
            }
            if rows_edit is not None:
                rows_edit(rows)
            path = folder / "steps.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            failures = judge(rows, 1.0)
            summary = {
                "case": "box-pair",
                "steps": STEPS,
                "precision": "fp32",
                "device": "cpu",
                "use_cuda_graph": False,
                "dt": DT,
                "initial_energy": 1.0,
                "source_sha": identity["source_sha"],
                "identity": identity,
                "identity_end": identity,
                "steps_sha256": verify_contact_run.digest(path),
                "converged": STEPS,
                "rollbacks": [],
                "stopped": [],
                "failures": failures,
                "penetration_peaks": penetration_peaks(rows),
                "status": "FAIL" if failures else "COMPLETE",
            }
            if summary_edit is not None:
                summary |= summary_edit
            (folder / "summary.json").write_text(json.dumps(summary))
            return verify_contact_run.check_run("box-pair", folder, "fp32", "cpu")

        def repeat(rows):
            rows[40]["state_hash"] = rows[39]["state_hash"]

        def tamper(rows):
            rows[40]["penetration_pairs"]["box1-box2"] -= 1e-6
            rows[40]["penetration"] = max(rows[40]["penetration_pairs"].values())

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(verify_contact_run, "run_identity", return_value=identity),
        ):
            root = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                code, record = run(root / "clean")
                self.assertEqual((code, record["result"]), (0, "PASS"), record.get("reason"))
                self.assertEqual(record["penetration_peaks"]["box1-box2"]["step"], 26)
                self.assertAlmostEqual(record["penetration_peaks"]["box1-box2"]["depth"], 0.001, places=6)
                self.assertEqual(sorted(record["files"]), ["steps.jsonl", "summary.json"])
                code, record = run(root / "deep", sink=0.003)
                self.assertEqual((code, record["reason"]), (1, "penetration:box1-box2"))
                code, record = run(root / "repeat", rows_edit=repeat)
                self.assertEqual((code, record["reason"]), (1, "repeated state"))
                disagree = "Summary disagrees with the recorded steps"
                for name, kwargs, reason in (
                    ("hidden", {"sink": 0.003, "summary_edit": {"failures": [], "status": "COMPLETE"}}, disagree),
                    ("status", {"summary_edit": {"status": "FAIL"}}, disagree),
                    ("mislabeled", {"sink": 0.003, "summary_edit": {"failures": ["energy increase"]}}, disagree),
                    ("peaks", {"summary_edit": {"penetration_peaks": {}}}, disagree),
                    ("stopped", {"summary_edit": {"stopped": [5]}}, disagree),
                    ("converged", {"summary_edit": {"converged": STEPS - 1}}, disagree),
                    ("tampered", {"rows_edit": tamper}, "Recorded contact depths differ from the recorded poses"),
                ):
                    with self.subTest(name=name):
                        code, record = run(root / name, **kwargs)
                        self.assertEqual((code, record["result"]), (1, "FAIL"))
                        self.assertTrue(record["reason"].startswith(reason), record["reason"])

    def test_independent_depths_of_known_overlaps(self):
        """Separating axes and analytic distances give known depths, pair by pair."""
        objects = setup("rigid-pile", "cpu", "fp64")["objects"]
        root2 = np.sqrt(0.5)

        def turn(axis, degrees):
            c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
            i, j = [k for k in range(3) if k != axis]
            r = np.eye(3)
            r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
            return r

        # Apart: box1 and the ball resting on the ground, box2 and the upright capsule clear of everything.
        p = np.array([[0.0, 0.0, 0.05], [0.3, 0.0, 0.3], [0.6, 0.0, 0.04], [0.9, 0.0, 0.1]])
        r = np.stack([np.eye(3)] * 4)
        overlap, pairs = depths(p, r, objects)
        self.assertLess(overlap, 0)
        self.assertEqual(set(pairs.values()), {0.0})
        self.assertEqual(len(pairs), 10)

        def case(changes, expected):
            q, s = p.copy(), r.copy()
            for body, (position, rotation) in changes.items():
                q[body] = position
                if rotation is not None:
                    s[body] = rotation
            _, found = depths(q, s, objects)
            for name, depth in found.items():
                low, high = expected.get(name, (0.0, 0.0))
                with self.subTest(changes=list(changes), pair=name):
                    self.assertGreaterEqual(depth, low - 1e-12)
                    self.assertLessEqual(depth, high + 1e-12)

        # Face on face, also with box2 turned 20 degrees about z: the 1 mm vertical overlap.
        for yaw in (0.0, 20.0):
            case({1: ([0.0, 0.0, 0.139], turn(2, yaw))}, {"box1-box2": (0.001, 0.001)})
        # An edge of box2 1 mm into box1's top face: lifting it 1 mm is the shortest separation.
        case({1: ([0.0, 0.0, 0.1 + 0.04 / root2 - 0.001], turn(0, 45.0))}, {"box1-box2": (0.001, 0.001)})
        # box1 on an edge, 1.5 mm into the ground.
        case({0: ([0.0, 0.0, 0.05 / root2 - 0.0015], turn(0, 45.0))}, {"box1-ground": (0.0015, 0.0015)})
        # The ball 1 mm into a side face of box2 turned 30 degrees about z: distances in the box's own frame.
        yawed = turn(2, 30.0)
        ball = np.array([0.3, 0.0, 0.3]) + yawed @ [0.04 + 0.04 - 0.001, 0.0, 0.0]
        case({1: ([0.3, 0.0, 0.3], yawed), 2: (ball, None)}, {"ball1-box2": (0.001, 0.001)})
        # A general orientation, so that a transposed rotation or a row taken for a column changes the result.
        general = turn(2, 25.0) @ turn(1, 35.0) @ turn(0, 10.0)
        # Face on face with box1 turned that way, clear of the ground: still the 1 mm overlap.
        center = np.array([0.0, 0.0, 0.3])
        on_top = center + general @ [0.0, 0.0, 0.05 + 0.04 - 0.001]
        case({0: (center, general), 1: (on_top, general @ turn(2, 20.0))}, {"box1-box2": (0.001, 0.001)})
        # The lowest corner of box2 turned that way 1 mm into box1's top face, inside the face: lifting box2
        # by 1 mm is the shortest separation, and only +z of the separating axes is that face's normal.
        corners2 = np.array(np.meshgrid(*[[-0.04, 0.04]] * 3)).reshape(3, -1).T @ general.T
        lowest = corners2[np.argmin(corners2[:, 2])]
        case({1: ([0.01, 0.01, 0.1 - 0.001] - lowest, general)}, {"box1-box2": (0.001, 0.001)})
        # box1 turned that way 1.5 mm into the ground, against its lowest corner found by enumeration.
        corners = np.array(np.meshgrid(*[[-0.05, 0.05]] * 3)).reshape(3, -1).T @ general.T
        low = [0.0, 0.0, -corners[:, 2].min() - 0.0015]
        case({0: (low, general)}, {"box1-ground": (0.0015, 0.0015)})
        # The ball 1 mm into the side of the capsule turned that way, at the middle of its axis.
        capsule = np.array([0.9, 0.0, 0.3])
        case(
            {3: (capsule, general), 2: (capsule + general @ [0.064, 0.0, 0.0], None)},
            {"ball1-capsule1": (0.001, 0.0011)},
        )
        # A non-finite pose is an error, not a depth of zero.
        broken = p.copy()
        broken[1, 2] = np.nan
        with self.assertRaises(ValueError):
            depths(broken, r, objects)
        # The ball's center inside box2: the depth saturates at the radius.
        case({2: ([0.3, 0.0, 0.3], None)}, {"ball1-box2": (0.04, 0.04)})
        # The capsule's end 2 mm into the ground; the bound adds half the axis sampling pitch (0.1 mm).
        case({3: ([0.9, 0.0, 0.083], None)}, {"capsule1-ground": (0.002, 0.0021)})
        # The ball against the capsule's side, 1 mm deep.
        case({2: ([0.9 + 0.064, 0.0, 0.1], None)}, {"ball1-capsule1": (0.001, 0.0011)})

    def test_surface_motion_counts_rotation(self):
        """Bound the motion of the farthest surface point, not only the center's."""
        objects = setup("box-pair", "cpu", "fp64")["objects"]
        radii = np.array([np.linalg.norm(o["half_extents"]) for o in objects])
        p = np.zeros((2, 3))
        q = np.array([[0.0, 0.0, 0.0, 1.0]] * 2)
        angle = 0.01
        turned = q.copy()
        turned[1] = (0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2))
        self.assertAlmostEqual(surface_motion(p, q, p, turned, radii), angle * radii[1], places=12)
        moved = p + np.array([[0.003, 0.004, 0.0], [0.0, 0.0, 0.0]])
        self.assertAlmostEqual(surface_motion(p, q, moved, q, radii), 0.005, places=12)
        self.assertAlmostEqual(surface_motion(p, q, p, -q, radii), 0.0, places=12)
        self.assertLessEqual(SURFACE_MOTION_LIMIT, thinnest(json.loads(PRESET.read_text())["objects"]))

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
            "surface_motion": 0.003,
            "penetration_pairs": {"box1-box2": 0.0, "box1-ground": 0.0},
        }
        rows = [{**good, "step": i} for i in range(1, 69)]
        self.assertFalse(judge(rows, 1.0))
        for change in (
            {"energy": 1.01},
            {"impact": "False"},
            {"energy": float("nan")},
            {"penetration": 0.003},
            {"penetration": 0.003, "penetration_pairs": {"box1-box2": 0.003, "box1-ground": 0.0}},
            {"penetration_pairs": {}},
            {"penetration_pairs": {"box1-box2": -0.001}},
            {"step_motion": 0.09},
            {"step_motion": 0.0},
            {"surface_motion": 0.03},
            {"surface_motion": 0.001},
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
        # Each contact pair is judged on its own: a ball on the ground does not hide or fail the boxes.
        pile = rows.copy()
        pairs = {"box1-box2": 0.0019, "box1-ground": 0.0, "ball1-ground": 0.0038}
        pile[27] = rows[27] | {"penetration": 0.0038, "penetration_pairs": pairs}
        self.assertEqual(judge(pile, 1.0), ["penetration:ball1-ground"])
        pile[56] = rows[56] | {
            "penetration": 0.0021,
            "penetration_pairs": pairs | {"box1-box2": 0.0021, "ball1-ground": 0.0},
        }
        self.assertEqual(judge(pile, 1.0), ["penetration:ball1-ground", "penetration:box1-box2"])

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
        quat = np.asarray(initial_rotations(config["objects"]), dtype=float).tolist()
        overlap, pairs = depths(np.asarray(pos, dtype=float), rotations(quat), config["objects"])
        first = {
            "setup": config,
            "initial_energy": 1.0,
            "initial_position": pos,
            "initial_rotation": quat,
            "position": pos,
            "rotation": quat,
            "z": [v[2] for v in pos],
            "step_motion": 0.0,
            "surface_motion": 0.0,
            "penetration_pairs": pairs,
            "impact": bool(overlap >= 0),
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
        for change in (
            {"initial_position": pos[:1]},
            {"initial_rotation": quat[:1]},
            {"initial_rotation": [quat[1], quat[0]]},
            # Swapped orientations recorded consistently through the first step: only the preset catches them.
            {
                "initial_rotation": [quat[1], quat[0]],
                "rotation": [quat[1], quat[0]],
                "penetration_pairs": depths(
                    np.asarray(pos, dtype=float), rotations([quat[1], quat[0]]), config["objects"]
                )[1],
            },
            {"rotation": quat[:1]},
            {"rotation": [[0.0, 0.0, 0.0, 0.0]] * 2},
            {"rotation": [[0.0, 0.0, 0.0, 1.001], quat[1]]},
            {"step_motion": 1.0},
            {"surface_motion": 1e-9},
            {"z": [1.0, 2.0]},
            {"penetration_pairs": pairs | {"box1-box2": 1e-9}},
            {"penetration_pairs": {}},
            {"impact": not first["impact"]},
        ):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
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
