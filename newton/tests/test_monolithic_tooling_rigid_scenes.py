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
        rows = [
            good | {"step": k, "depths": {"box-ground": 0.001}, "separation": {"box-pair": 0.0}} for k in range(1, 6)
        ]
        rows[0] = rows[0] | {"initial_separation": {"box-pair": 0.0}}
        self.assertEqual(run_rigid_scene.judge(rows, 1.0, limits, 5, passage), [])
        # A fast pair that stays far apart cannot have passed through each other.
        far = [r | {"separation": {"box-pair": 0.5}} for r in rows]
        far[0] = far[0] | {"initial_separation": {"box-pair": 0.5}}
        far[2] = far[2] | {"motion": [0.06, 0.04]}
        self.assertEqual(run_rigid_scene.judge(far, 1.0, limits, 5, passage), [])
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
            ({"separation": None}, "invalid measurement"),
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
        self.assertEqual(ramp.passage_limits(), {"ramp-ball": (0, 1, 2 * 0.06 - 2 * rigid_scenes.PITCH)})

    def test_passage_through_a_plate_is_caught(self):
        """A prism 15 mm into the top of the bracket's 40 mm foot, then 15 mm into its underside a step later,
        has passed through it: neither frame is a crossing, the motion between them is a passage."""
        config = rigid_scenes.setup("mixed-drop", "guard", "fp64", "cpu")
        geometry = rigid_scenes.Geometry(config)
        limits, passage = geometry.limits(), geometry.passage_limits()
        lying = self.fixture["scenes"]["mixed-drop"]["bodies"][0]["quat"]
        quats = [lying, [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        bracket = [0.06, 0.0, 0.54]  # center of mass of the bracket with its origin at (0, 0, 0.5)
        frames = [
            [[3.0, 0.0, 0.5], [0.1, 0.0, 0.54 + 0.04 - 0.015], bracket],
            [[3.0, 0.0, 0.5], [0.1, 0.0, 0.5 - 0.04 + 0.015], bracket],
        ]
        rows, previous = [], (frames[0], quats)
        for step, frame in enumerate(frames, start=1):
            origins = run_rigid_scene.origins(config, self.fixture, frame, quats)
            depths = geometry.depths(*origins)
            self.assertAlmostEqual(depths["prism-bracket"], 0.015, places=9)
            motion = geometry.motions(previous, (frame, quats)) if step > 1 else [0.0, 0.0, 0.0]
            rows.append(
                {
                    "step": step,
                    "rollback": False,
                    "converged": True,
                    "status": "success",
                    "energy": 0.0,
                    "depths": depths,
                    "motion": motion,
                    "separation": geometry.separations(*origins),
                }
            )
            previous = (frame, quats)
        rows[0]["initial_separation"] = rows[0]["separation"]
        self.assertAlmostEqual(rows[1]["motion"][1], 0.09, places=12)
        self.assertEqual(run_rigid_scene.judge(rows, 1.0, limits, 2, passage), ["passage:prism-bracket"])

    def test_rates_of_a_spinning_body(self):
        """A turn by angle theta about a world axis n in one step of h records omega = sin(theta) n / h, the
        solver's recovery. Omega in the body frame, a reversed sign, swapped poses or theta n / h are refused,
        and each precision has its own tolerance."""

        def turned(axis, angle, q):
            # Hamilton product (xyzw) of the world-frame turn with q.
            x1, y1, z1 = np.sin(0.5 * angle) * np.asarray(axis) / np.linalg.norm(axis)
            w1 = np.cos(0.5 * angle)
            x2, y2, z2, w2 = q
            return [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ]

        h, angle = 1.0 / 120.0, 0.15
        start = [[0.0, 0.0, 0.2], [0.1, -0.05, 0.3]]
        velocity = [[0.3, 0.0, -1.0], [0.0, 0.2, 0.0]]
        position = (np.asarray(start) + h * np.asarray(velocity)).tolist()
        q0 = [[0.0, 0.0, 0.0, 1.0], [0.6 * np.sin(0.4), 0.0, 0.8 * np.sin(0.4), np.cos(0.4)]]
        axes = [np.array([0.0, 0.0, 1.0]), np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])]
        q1 = [turned(n, angle, q) for n, q in zip(axes, q0, strict=True)]
        omega = [(np.sin(angle) / h * n).tolist() for n in axes]
        row = {"position": position, "velocity": velocity, "omega": omega}
        check, tolerance = verify_contact_run.check_scene_rates, verify_contact_run.RATE_TOLERANCE
        check((start, q0), row, q1, h, tolerance["fp64"])
        body = [(rigid_scenes.rotation(q).T @ w).tolist() for q, w in zip(q1, omega, strict=True)]
        for name, previous, edit in (
            ("body frame", (start, q0), {"omega": body}),
            ("reversed", (start, q0), {"omega": (-np.asarray(omega)).tolist()}),
            ("angle", (start, q0), {"omega": [(angle / h * n).tolist() for n in axes]}),
            ("swapped", (start, q1), {}),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Recorded angular velocities differ"):
                check(previous, row | edit, q0 if name == "swapped" else q1, h, tolerance["fp64"])
        # A deviation of 2e-7 rad is FP32 rounding, not FP64 rounding.
        off = row | {"omega": [omega[0], (np.asarray(omega[1]) + np.array([2e-7 / h, 0.0, 0.0])).tolist()]}
        check((start, q0), off, q1, h, tolerance["fp32"])
        with self.assertRaisesRegex(ValueError, "Recorded angular velocities differ"):
            check((start, q0), off, q1, h, tolerance["fp64"])

    def test_inertia_matches_newton(self):
        """The scenes' own inertias equal Newton's for every shape kind they use, at their densities."""
        import warp as wp  # noqa: PLC0415

        import newton  # noqa: PLC0415

        meshes = self.fixture["meshes"]
        shapes = [
            ({"kind": "box", "half_extents": [0.12, 0.08, 0.05]}, 600.0),
            ({"kind": "ball", "radius": 0.06}, 800.0),
            ({"kind": "capsule", "radius": 0.04, "half_height": 0.1}, 900.0),
            ({"kind": "prism", "sides": 5, "radius": 0.06, "half_height": 0.04}, 700.0),
            ({"kind": "mesh", "mesh": "lbracket"}, 500.0),
        ]
        for shape, density in shapes:
            with self.subTest(kind=shape["kind"]), wp.ScopedDevice("cpu"):
                builder = newton.ModelBuilder()
                body = builder.add_body()
                cfg = builder.ShapeConfig(density=density)
                if shape["kind"] == "box":
                    builder.add_shape_box(body, hx=0.12, hy=0.08, hz=0.05, cfg=cfg)
                elif shape["kind"] == "ball":
                    builder.add_shape_sphere(body, radius=0.06, cfg=cfg)
                elif shape["kind"] == "capsule":
                    builder.add_shape_capsule(body, radius=0.04, half_height=0.1, cfg=cfg)
                else:
                    vertices, triangles = rigid_scenes.shape_mesh(shape, meshes)
                    mesh = newton.Mesh(np.asarray(vertices, dtype=np.float32), np.asarray(triangles).reshape(-1))
                    builder.add_shape_mesh(body, mesh=mesh, cfg=cfg)
                expected = np.asarray(builder.body_inertia[body], dtype=float).reshape(3, 3)
                found = rigid_scenes.inertia(shape, meshes, density)
                np.testing.assert_allclose(found, expected, rtol=0.0, atol=1e-5 * np.abs(expected).max())
                self.assertAlmostEqual(
                    builder.body_mass[body] / (density * rigid_scenes.volume(shape, meshes)), 1.0, places=5
                )

    def test_runner_records_energy_and_state(self):
        """Two CPU steps of ball-ramp: the initial energy is m g z0, the recorded state binds to the scene, and
        a partial run exits with 2."""
        fixture = self.fixture
        ball = fixture["scenes"]["ball-ramp"]["bodies"][1]
        mass = 800.0 * 4.0 / 3.0 * np.pi * 0.06**3
        for precision, dtype in (("fp64", "float64"), ("fp32", "float32")):
            with self.subTest(precision=precision):
                self._runner_records(fixture, ball, mass, precision, dtype)

    def _runner_records(self, fixture, ball, mass, precision, dtype):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            argv = ["--scene", "ball-ramp", "--policy", "guard", "--precision", precision, "--device", "cpu"]
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_rigid_scene.main([*argv, "--steps", "2", "--output", str(out)])
            summary = json.loads((out / "summary.json").read_text())
            rows = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
            row = rows[0]
        self.assertEqual((code, summary["status"]), (2, "PARTIAL"))
        self.assertEqual((summary["state_dtype"], summary["state_device"], summary["graph_replays"]), (dtype, "cpu", 0))
        self.assertAlmostEqual(summary["initial_energy"] / (mass * 9.81 * ball["pos"][2]), 1.0, places=6)
        self.assertAlmostEqual(row["mass"][0] / mass, 1.0, places=6)
        config = rigid_scenes.setup("ball-ramp", "guard", precision, "cpu")
        verify_contact_run.check_scene_start(row, config, fixture)
        # Replay the recorded steps, then refuse each recorded measure moved away from its state.
        geometry = rigid_scenes.Geometry(config)
        verify_contact_run.check_scene_rows(rows, config, fixture, geometry)
        for key, name, reason in (
            ("separation", "ramp-ball", "Recorded separations differ"),
            ("depths", "ball-ground", "Recorded contact depths differ"),
            ("motion", 1, "Recorded surface motions differ"),
        ):
            with self.subTest(key=key):
                bad = json.loads(json.dumps(rows))
                bad[1][key][name] += 1e-6
                with self.assertRaisesRegex(ValueError, reason):
                    verify_contact_run.check_scene_rows(bad, config, fixture, geometry)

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
        """Pass a consistent run; refuse a summary that disagrees with its steps, a tampered depth or motion,
        and a run configuration that differs from the case."""
        self._check_scene(
            {"hidden", "limits", "peaks", "stopped", "tampered", "motion", "precision", "graph", "graph flag"},
            clean=True,
        )

    def test_check_scene_binds_the_recorded_state(self):
        """Refuse a recorded state that differs from the scene: the initial pose, velocities, masses, inertias and
        energies, the per-row rates and energies, and the number of bodies."""
        self._check_scene(
            {"pose", "velocity", "mass", "initial energy", "energy", "velocity row", "omega row", "inertia", "bodies"},
            clean=False,
        )

    def _check_scene(self, names, clean):
        """Write synthetic runs of the refined box-drop and check each named refusal (and, with ``clean``, a
        consistent run and a deep one)."""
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

        a, b, c = 0.24, 0.16, 0.10
        mass = [600.0 * a * b * c]
        inertia = [np.diag([b * b + c * c, a * a + c * c, a * a + b * b]) * mass[0] / 12.0]
        gravity = [0.0, 0.0, -9.81]
        start = {
            "initial_position": [[0.0, 0.0, 0.35]],
            "initial_rotation": [quat.tolist()],
            "initial_velocity": [[0.3, 0.0, 0.0]],
            "initial_omega": [[1.0, -2.0, 0.5]],
        }
        initial = run_rigid_scene.energy_of(mass, inertia, gravity, *start.values())

        def run(folder, *, rest, rows_edit=None, summary_edit=None):
            folder.mkdir()
            rows, previous = [], ([[0.0, 0.0, 0.35]], [quat.tolist()])
            dt = config["spec"]["dt"]
            for k in range(1, steps + 1):
                z = max(0.35 - 0.003 * k, -lowest - rest)
                position = [[0.0, 0.0, z]]
                velocity = [[0.0, 0.0, (z - previous[0][0][2]) / dt]]
                rows.append(
                    {
                        "step": k,
                        "status": "success",
                        "converged": True,
                        "rollback": False,
                        "reason": None,
                        "position": position,
                        "rotation": [quat.tolist()],
                        "velocity": velocity,
                        "omega": [[0.0, 0.0, 0.0]],
                        "energy": run_rigid_scene.energy_of(
                            mass, inertia, gravity, position, [quat], velocity, [[0.0] * 3]
                        ),
                        "depths": geometry.depths(*run_rigid_scene.origins(config, self.fixture, position, [quat])),
                        "motion": geometry.motions(previous, (position, [quat.tolist()])),
                        "separation": {},
                    }
                )
                previous = (position, [quat.tolist()])
            rows[0] |= json.loads(
                json.dumps({"setup": config, "initial_energy": initial, "mass": mass, "gravity": gravity})
            )
            rows[0] |= json.loads(json.dumps(start | {"inertia": [inertia[0].tolist()], "initial_separation": {}}))
            if rows_edit is not None:
                rows_edit(rows)
            path = folder / "steps.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            failures = run_rigid_scene.judge(rows, rows[0]["initial_energy"], limits, steps, geometry.passage_limits())
            summary = {
                "scene": "box-drop",
                "policy": "guard",
                "precision": "fp32",
                "device": "cuda:0",
                "refine": 0.01,
                "use_cuda_graph": True,
                "graph_replays": 1,
                "state_dtype": "float32",
                "state_device": "cuda:0",
                "steps": steps,
                "initial_energy": rows[0]["initial_energy"],
                "energy_rise_max": run_rigid_scene.rise(rows, rows[0]["initial_energy"]),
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

        def edit(path, value):
            def change(rows):
                *keys, last = path
                target = rows
                for key in keys:
                    target = target[key]
                target[last] = value(target[last])

            return change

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
            seen = set()
            with contextlib.redirect_stdout(io.StringIO()):
                if clean:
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
                    (
                        "pose",
                        {"rest": 0.001, "rows_edit": edit((0, "initial_position", 0, 2), lambda z: z + 1e-3)},
                        "Initial scene pose differs",
                    ),
                    (
                        "velocity",
                        {"rest": 0.001, "rows_edit": edit((0, "initial_velocity", 0, 0), lambda v: 0.0)},
                        "Initial scene velocities differ",
                    ),
                    (
                        "mass",
                        {"rest": 0.001, "rows_edit": edit((0, "mass", 0), lambda m: m * 1.01)},
                        "Recorded masses differ",
                    ),
                    (
                        "initial energy",
                        {"rest": 0.001, "rows_edit": edit((0, "initial_energy"), lambda e: e + 1e-3)},
                        "Recorded initial energy differs",
                    ),
                    (
                        "energy",
                        {"rest": 0.001, "rows_edit": edit((100, "energy"), lambda e: e - 1e-3)},
                        "Recorded energy differs",
                    ),
                    (
                        "velocity row",
                        {"rest": 0.001, "rows_edit": edit((100, "velocity", 0, 2), lambda v: v + 0.01)},
                        "Recorded velocities differ",
                    ),
                    (
                        "omega row",
                        {"rest": 0.001, "rows_edit": edit((100, "omega", 0, 0), lambda w: w + 0.01)},
                        "Recorded angular velocities differ",
                    ),
                    (
                        "inertia",
                        {"rest": 0.001, "rows_edit": edit((0, "inertia", 0, 0, 0), lambda i: i * 1.1)},
                        "Recorded inertias differ",
                    ),
                    (
                        "bodies",
                        {"rest": 0.001, "rows_edit": edit((100, "position"), lambda p: [*p, [0.0, 0.0, 0.0]])},
                        "Missing or extra bodies",
                    ),
                    (
                        "precision",
                        {"rest": 0.001, "summary_edit": {"state_dtype": "float64"}},
                        "Incorrect scene run configuration, state precision",
                    ),
                    (
                        "graph",
                        {"rest": 0.001, "summary_edit": {"graph_replays": 0}},
                        "Incorrect scene run configuration, state precision",
                    ),
                    (
                        "graph flag",
                        {"rest": 0.001, "summary_edit": {"graph_replays": True}},
                        "Incorrect scene run configuration, state precision",
                    ),
                ):
                    if name not in names:
                        continue
                    seen.add(name)
                    with self.subTest(name=name):
                        code, record = run(root / name, **kwargs)
                        self.assertEqual((code, record["result"]), (1, "FAIL"))
                        self.assertTrue(record["reason"].startswith(reason), record["reason"])
            self.assertEqual(seen, names)

    def test_cases(self):
        """Every E4 case names a scene of the fixture; the runs last the scenes' durations."""
        for case, (scene, policy, refine) in run_rigid_scene.CASES.items():
            with self.subTest(case=case):
                config = rigid_scenes.setup(scene, policy, "fp32", "cuda:0", refine)
                self.assertEqual(run_rigid_scene.steps_of(config), {"mixed-drop": 300}.get(scene, 240))


if __name__ == "__main__":
    unittest.main(verbosity=2)
