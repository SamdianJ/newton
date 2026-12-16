# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the rigid drop scenes of the E2E E4: their meshes, the independent depth measure, the judge and
the verification of a recorded run."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.monolithic_reference import rigid_scenes, run_rigid_scene, verify_contact_run


def _turn(axis, degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    i, j = [k for k in range(3) if k != axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def _quat(r):
    """xyzw quaternion of a rotation matrix (w > 0 branch, enough for the turns used here)."""
    w = 0.5 * np.sqrt(1.0 + np.trace(r))
    return np.array([(r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w), w])


def _align(a, b):
    """A rotation taking unit vector a to unit vector b (Rodrigues), with an extra turn about b."""
    a, b = np.asarray(a, dtype=float) / np.linalg.norm(a), np.asarray(b, dtype=float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    r = np.eye(3) + k + k @ k / (1 + c)
    w = b
    kb = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return (np.eye(3) + np.sin(0.4) * kb + (1 - np.cos(0.4)) * kb @ kb) @ r


def _volume(vertices, triangles):
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles)
    return float(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() / 6.0)


class TestRigidScenes(unittest.TestCase):
    def setUp(self):
        self.fixture = rigid_scenes.load()

    def test_meshes_and_centroids(self):
        """Closed outward meshes of the right volume, refinement keeps the surface, the bracket's parts."""
        v, t = rigid_scenes.prism_mesh(5, 0.06, 0.04)
        area = 2.5 * 0.06**2 * np.sin(2 * np.pi / 5)
        self.assertAlmostEqual(_volume(v, t), area * 0.08, places=12)
        v, t = rigid_scenes.box_mesh([0.12, 0.08, 0.05])
        self.assertAlmostEqual(_volume(v, t), 0.24 * 0.16 * 0.1, places=12)
        fine, tris = rigid_scenes.subdivide(v, t, 0.01)
        self.assertLessEqual(np.linalg.norm(fine[tris[:, [1, 2, 0]]] - fine[tris], axis=2).max(), 0.01)
        self.assertAlmostEqual(_volume(fine, tris), 0.24 * 0.16 * 0.1, places=12)
        bracket = {"kind": "mesh", "mesh": "lbracket"}
        v, t = rigid_scenes.shape_mesh(bracket, self.fixture["meshes"])
        self.assertAlmostEqual(_volume(v, t), 0.16 * 0.1 * 0.04 + 0.04 * 0.1 * 0.08, places=12)
        np.testing.assert_allclose(
            rigid_scenes.centroid(bracket, self.fixture["meshes"]), [0.06, 0.0, 0.04], atol=1e-12
        )
        np.testing.assert_array_equal(rigid_scenes.centroid({"kind": "ball", "radius": 0.1}, {}), np.zeros(3))
        body = rigid_scenes.Body({"id": "bracket", "static": False, "shape": bracket}, self.fixture["meshes"])
        self.assertTrue((body.depth(v) >= -1e-12).all())
        self.assertEqual(body.half_thickness, 0.02)

    def test_depths_of_known_overlaps(self):
        """Ground, ramp and round contacts at known depths, in general orientations."""
        box = rigid_scenes.Geometry(rigid_scenes.setup("box-drop", "guard", "fp64", "cpu"))
        quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(box.depths([[0.0, 0.0, 0.047]], [quat])["box-ground"], 0.003, places=12)
        general = _turn(2, 25.0) @ _turn(1, 35.0) @ _turn(0, 10.0)
        corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * 3)).reshape(3, -1).T * [0.12, 0.08, 0.05] @ general.T
        origin = [0.0, 0.0, -corners[:, 2].min() - 0.002]
        self.assertAlmostEqual(box.depths([origin], [_quat(general)])["box-ground"], 0.002, places=12)
        self.assertEqual(box.depths([[0.0, 0.0, 0.3]], [quat])["box-ground"], 0.0)

        pile = rigid_scenes.Geometry(rigid_scenes.setup("mixed-drop", "guard", "fp64", "cpu"))
        spec = self.fixture["scenes"]["mixed-drop"]["bodies"]
        lying = spec[0]["quat"]
        poses = [[0.0, 0.0, 0.04 - 0.002], [1.0, 0.0, 0.5], [-1.0, 0.0, 0.5]]
        found = pile.depths(poses, [lying, quat, quat])
        self.assertGreaterEqual(found["capsule-ground"], 0.002 - 1e-5)
        self.assertLessEqual(found["capsule-ground"], 0.002 + 1e-12)
        self.assertEqual({k for k, v in found.items() if v > 0}, {"capsule-ground"})

        # A prism corner 1 mm into faces of the bracket and of the capsule, both turned generally, so that
        # the depth must come from the prism's samples in the target's own frame.
        tip = np.array([0.06, 0.0, -0.04])
        bracket_turn = _turn(2, 25.0) @ _turn(1, 35.0) @ _turn(0, 10.0)
        bracket_origin = np.array([-1.0, 0.0, 0.5])
        inward = -bracket_turn @ [0.0, 0.0, 1.0]
        face = bracket_origin + bracket_turn @ [0.15, 0.0, 0.04]
        prism_turn = _align(tip, inward)
        prism_origin = face + 0.001 * inward - prism_turn @ tip
        far = [3.0, 0.0, 0.5]
        found = pile.depths([far, prism_origin, bracket_origin], [lying, _quat(prism_turn), _quat(bracket_turn)])
        self.assertAlmostEqual(found["prism-bracket"], 0.001, places=12)
        self.assertEqual({k for k, v in found.items() if v > 0}, {"prism-bracket"})
        capsule_turn = _turn(0, 30.0) @ _turn(2, 50.0)
        capsule_origin = np.array([0.0, 0.0, 0.5])
        axis = capsule_turn @ [0.0, 0.0, 1.0]
        side = np.cross(axis, [0.0, 0.0, 1.0])
        side /= np.linalg.norm(side)
        surface = capsule_origin + 0.07 * axis + 0.04 * side
        prism_turn = _align(tip, -side)
        prism_origin = surface - 0.001 * side - prism_turn @ tip
        found = pile.depths([capsule_origin, prism_origin, far], [_quat(capsule_turn), _quat(prism_turn), quat])
        self.assertAlmostEqual(found["capsule-prism"], 0.001, places=12)

        ramp = rigid_scenes.Geometry(rigid_scenes.setup("ball-ramp", "guard", "fp64", "cpu"))
        bodies = self.fixture["scenes"]["ball-ramp"]["bodies"]
        r = rigid_scenes.rotation(bodies[0]["quat"])
        top = np.asarray(bodies[0]["pos"]) + r @ [0.1, 0.05, bodies[0]["shape"]["half_extents"][2]]
        ball = top + r @ [0.0, 0.0, 0.06 - 0.002]
        found = ramp.depths([bodies[0]["pos"], ball], [bodies[0]["quat"], quat])
        self.assertGreaterEqual(found["ramp-ball"], 0.002 - 1e-5)
        self.assertLessEqual(found["ramp-ball"], 0.002 + 1e-12)
        self.assertEqual(ramp.limits(), {"ramp-ball": 0.05, "ball-ground": 0.06})
        broken = ball.copy()
        broken[2] = np.nan
        with self.assertRaises(ValueError):
            ramp.depths([bodies[0]["pos"], broken], [bodies[0]["quat"], quat])

    def test_origins_from_centers_of_mass(self):
        """Recover body origins from centers of mass with each body's own centroid; static bodies from the scene."""
        config = rigid_scenes.setup("mixed-drop", "guard", "fp64", "cpu")
        turn = _turn(2, 25.0) @ _turn(1, 35.0) @ _turn(0, 10.0)
        q = _quat(turn)
        origin = np.array([0.3, -0.2, 0.4])
        com = origin + turn @ [0.06, 0.0, 0.04]
        positions = [[0.0, 0.0, 0.1], [0.1, 0.0, 0.2], com.tolist()]
        found, quats = run_rigid_scene.origins(config, self.fixture, positions, [q, q, q])
        np.testing.assert_allclose(found[2], origin, atol=1e-12)
        np.testing.assert_allclose(found[0], positions[0], atol=0)
        ramp = rigid_scenes.setup("ball-ramp", "guard", "fp64", "cpu")
        found, quats = run_rigid_scene.origins(ramp, self.fixture, [[0.0, 0.0, 1.0]], [q])
        np.testing.assert_array_equal(found[0], ramp["spec"]["bodies"][0]["pos"])
        np.testing.assert_array_equal(quats[0], ramp["spec"]["bodies"][0]["quat"])

    def test_judge(self):
        """Fail rollbacks, invalid publications, energy gains, crossings, possible unseen passages and missing
        steps."""
        limits = {"box-ground": 0.05}
        passage = {"box-pair": (0, 1, 0.1)}
        good = {"rollback": False, "converged": True, "status": "success", "energy": 1.0, "motion": [0.01, 0.02]}
        rows = [good | {"step": k, "depths": {"box-ground": 0.001}} for k in range(1, 6)]
        self.assertEqual(run_rigid_scene.judge(rows, 1.0, limits, 5, passage), [])
        for change, failure in (
            ({"rollback": True, "converged": False, "status": "regularization_exhausted"}, "rollback"),
            ({"status": "nonfinite", "converged": False}, "inconsistent publication"),
            ({"converged": False, "status": "regularization_exhausted"}, None),
            ({"energy": 1.0 + 1e-9}, "energy increase"),
            ({"depths": {"box-ground": 0.05}}, "crossing:box-ground"),
            ({"depths": {"box-ground": float("nan")}}, "invalid measurement"),
            ({"depths": {}}, "invalid measurement"),
            ({"motion": [0.06, 0.04]}, "passage:box-pair"),
            ({"motion": [float("nan"), 0.0]}, "invalid measurement"),
            ({"motion": None}, "invalid measurement"),
        ):
            with self.subTest(change=change):
                bad = rows.copy()
                bad[2] = rows[2] | change
                self.assertEqual(run_rigid_scene.judge(bad, 1.0, limits, 5, passage), [failure] if failure else [])
        self.assertEqual(run_rigid_scene.judge(rows[:-1], 1.0, limits, 5, passage), ["incomplete"])

    def test_surface_motions(self):
        """Bound each body's surface motion by its translation plus rotation times its radius; static bodies stay."""
        config = rigid_scenes.setup("mixed-drop", "guard", "fp64", "cpu")
        geometry = rigid_scenes.Geometry(config)
        bracket = geometry.bodies[2]
        corners = np.array(rigid_scenes.shape_mesh(config["spec"]["bodies"][2]["shape"], self.fixture["meshes"])[0])
        self.assertAlmostEqual(bracket.radius, np.linalg.norm(corners - [0.06, 0.0, 0.04], axis=1).max(), places=12)
        q = [[0.0, 0.0, 0.0, 1.0]] * 3
        p = [[0.0, 0.0, 0.1], [0.1, 0.0, 0.2], [0.3, 0.0, 0.2]]
        turned = [q[0], q[1], [0.0, 0.0, np.sin(0.005), np.cos(0.005)]]
        moved = [p[0], [0.103, 0.004, 0.2], p[2]]
        np.testing.assert_allclose(geometry.motions((p, q), (p, turned)), [0.0, 0.0, 0.01 * bracket.radius], atol=1e-12)
        np.testing.assert_allclose(geometry.motions((p, q), (moved, q)), [0.0, 0.005, 0.0], atol=1e-12)
        ramp = rigid_scenes.Geometry(rigid_scenes.setup("ball-ramp", "guard", "fp64", "cpu"))
        self.assertEqual(ramp.motions(([[0, 0, 0]], [q[0]]), ([[0, 0, 0.01]], [q[0]])), [0.0, 0.01])
        self.assertEqual(ramp.passage_limits(), {"ramp-ball": (0, 1, 2 * (0.05 + 0.06))})

    def test_rolling_acceleration(self):
        """Recover a constant acceleration along the ramp from the ball's positions."""
        config = rigid_scenes.setup("ball-ramp", "guard", "fp64", "cpu")
        down = rigid_scenes.rotation(config["spec"]["bodies"][0]["quat"]) @ [1.0, 0.0, 0.0]
        dt = config["spec"]["dt"]
        rows = [{"step": k, "position": [(0.5 * 1.5 * (k * dt) ** 2 * down).tolist()]} for k in range(1, 241)]
        roll = run_rigid_scene.rolling(config, rows)
        self.assertAlmostEqual(roll["accel"], 1.5, places=9)
        self.assertAlmostEqual(roll["expected"], 5 / 7 * 9.81 * np.sin(np.deg2rad(15)), places=6)
        self.assertIsNone(run_rigid_scene.rolling(rigid_scenes.setup("box-drop", "guard", "fp64", "cpu"), rows))

    def test_check_scene_of_a_recorded_run(self):
        """Pass a consistent run; refuse a summary that disagrees with its steps and a tampered depth."""
        identity = {
            "source_sha": "sha",
            "tree": "tree",
            "clean": True,
            "code_sha256": "code",
            "newton": "newton/__init__.py",
            "inputs": {},
        }
        case = "box-drop-refine10-guard"
        config = rigid_scenes.setup("box-drop", "guard", "fp32", "cuda:0", 0.01)
        geometry = rigid_scenes.Geometry(config)
        limits = geometry.limits()
        steps = run_rigid_scene.steps_of(config)
        body = config["spec"]["bodies"][0]
        quat = np.asarray(body["quat"])
        lowest = (rigid_scenes.Body(body, {}).samples @ rigid_scenes.rotation(quat).T)[:, 2].min()

        def run(folder, *, rest, rows_edit=None, summary_edit=None):
            folder.mkdir()
            rows, previous = [], ([[0.0, 0.0, 0.35]], [quat.tolist()])
            for k in range(1, steps + 1):
                z = max(0.35 - 0.003 * k, -lowest - rest)
                position = [[0.0, 0.0, z]]
                rows.append(
                    {
                        "step": k,
                        "status": "success",
                        "converged": True,
                        "rollback": False,
                        "reason": None,
                        "position": position,
                        "rotation": [quat.tolist()],
                        "velocity": [[0.0, 0.0, 0.0]],
                        "energy": 1.0 - 0.001 * k,
                        "depths": geometry.depths(*run_rigid_scene.origins(config, self.fixture, position, [quat])),
                        "motion": geometry.motions(previous, (position, [quat.tolist()])),
                    }
                )
                previous = (position, [quat.tolist()])
            rows[0] |= {
                "setup": config,
                "initial_energy": 1.0,
                "initial_position": [[0.0, 0.0, 0.35]],
                "initial_rotation": [quat.tolist()],
            }
            if rows_edit is not None:
                rows_edit(rows)
            path = folder / "steps.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            failures = run_rigid_scene.judge(rows, 1.0, limits, steps, geometry.passage_limits())
            summary = {
                "scene": "box-drop",
                "policy": "guard",
                "precision": "fp32",
                "device": "cuda:0",
                "refine": 0.01,
                "use_cuda_graph": True,
                "steps": steps,
                "initial_energy": 1.0,
                "identity": identity,
                "identity_end": identity,
                "steps_sha256": verify_contact_run.digest(path),
                "converged": steps,
                "stopped": [],
                "rollbacks": [],
                "failures": failures,
                "limits": limits,
                "passage_limits": {},
                "penetration_peaks": run_rigid_scene.peaks(rows),
                "status": "FAIL" if failures else "COMPLETE",
            }
            if summary_edit is not None:
                summary |= summary_edit
            (folder / "summary.json").write_text(json.dumps(summary))
            return verify_contact_run.check_run(case, folder, "fp32", "cuda:0")

        def shift(rows):
            rows[50]["motion"][0] += 1e-6

        def tamper(rows):
            rows[100]["depths"]["box-ground"] -= 1e-6

        disagree = "Summary disagrees with the recorded steps"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(verify_contact_run, "run_identity", return_value=identity),
        ):
            root = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                code, record = run(root / "clean", rest=0.001)
                self.assertEqual((code, record["result"]), (0, "PASS"), record.get("reason"))
                self.assertAlmostEqual(record["penetration_peaks"]["box-ground"]["depth"], 0.001, places=9)
                code, record = run(root / "deep", rest=0.06)
                self.assertEqual((code, record["reason"]), (1, "crossing:box-ground"))
                for name, kwargs, reason in (
                    ("hidden", {"rest": 0.06, "summary_edit": {"failures": [], "status": "COMPLETE"}}, disagree),
                    ("limits", {"rest": 0.001, "summary_edit": {"limits": {"box-ground": 0.1}}}, disagree),
                    ("peaks", {"rest": 0.001, "summary_edit": {"penetration_peaks": {}}}, disagree),
                    ("stopped", {"rest": 0.001, "summary_edit": {"stopped": [[5, "x"]]}}, disagree),
                    ("tampered", {"rest": 0.001, "rows_edit": tamper}, "Recorded contact depths differ"),
                    ("motion", {"rest": 0.001, "rows_edit": shift}, "Recorded surface motions differ"),
                ):
                    with self.subTest(name=name):
                        code, record = run(root / name, **kwargs)
                        self.assertEqual((code, record["result"]), (1, "FAIL"))
                        self.assertTrue(record["reason"].startswith(reason), record["reason"])

    def test_cases(self):
        """Every E4 case names a scene of the fixture; the runs last the scenes' durations."""
        for case, (scene, policy, refine) in run_rigid_scene.CASES.items():
            with self.subTest(case=case):
                config = rigid_scenes.setup(scene, policy, "fp32", "cuda:0", refine)
                self.assertEqual(run_rigid_scene.steps_of(config), {"mixed-drop": 300}.get(scene, 240))


if __name__ == "__main__":
    unittest.main(verbosity=2)
