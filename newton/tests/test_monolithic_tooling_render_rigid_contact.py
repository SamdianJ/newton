# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The rigid contact and cable balance renderers on small synthetic records (no physics)."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.monolithic_reference import render_cable_balance, render_rigid_contact, rigid_scenes


def _signed_volume(vertices, triangles):
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _write(directory, rows, summary):
    directory.mkdir()
    (directory / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / "summary.json").write_text(json.dumps(summary))
    return directory


def e3_record(directory):
    """Three published steps of two boxes, a ball and a capsule falling."""
    objects = [
        {"id": "box1", "shape": "box", "half_extents": [0.05, 0.05, 0.05]},
        {"id": "box2", "shape": "box", "half_extents": [0.04, 0.04, 0.04]},
        {"id": "ball1", "shape": "sphere", "radius": 0.03},
        {"id": "cap1", "shape": "capsule", "radius": 0.02, "half_height": 0.05},
    ]
    start = np.array([[0.0, 0.0, 0.06], [0.0, 0.0, 0.2], [0.15, 0.0, 0.1], [-0.15, 0.0, 0.1]])
    quat = np.tile([0.0, 0.0, 0.0, 1.0], (4, 1))
    pairs = ["box1-box2", "box1-ground", "ball1-ground"]
    rows = []
    for step in range(1, 4):
        row = {
            "step": step,
            "position": (start - [0.0, 0.0, 0.01 * step]).tolist(),
            "rotation": quat.tolist(),
            "energy": 1.0 - 0.1 * step,
            "penetration_pairs": dict.fromkeys(pairs, 0.0001 * step),
            "converged": step != 2,
            "rollback": False,
        }
        if step == 1:
            row.update(
                setup={"case": "box-pair", "objects": objects, "dt": 0.002, "precision": "fp32"},
                initial_energy=1.0,
                initial_position=start.tolist(),
                initial_rotation=quat.tolist(),
            )
        rows.append(row)
    return _write(directory, rows, {"status": "FAIL"})


def e4_record(directory, fixture_hash=None):
    """Three published steps of the mixed-drop scene sinking 1 mm per step from its initial poses."""
    fixture = rigid_scenes.load()
    config = rigid_scenes.setup("mixed-drop", "mask", "fp32", "cpu", 0.0, fixture)
    dynamic = [b for b in config["spec"]["bodies"] if not b["static"]]
    quat = np.array([b["quat"] for b in dynamic], dtype=float)
    com = np.array(
        [
            np.asarray(b["pos"]) + rigid_scenes.rotation(q) @ rigid_scenes.centroid(b["shape"], fixture["meshes"])
            for b, q in zip(dynamic, quat, strict=True)
        ]
    )
    geometry = rigid_scenes.Geometry(config, fixture)
    pairs = [name for name, *_ in geometry.pairs]
    rows = []
    for step in range(1, 4):
        row = {
            "step": step,
            "position": (com - [0.0, 0.0, 1e-3 * step]).tolist(),
            "rotation": quat.tolist(),
            "energy": 5.0 - 0.01 * step,
            "depths": dict.fromkeys(pairs, 0.0),
            "converged": step != 3,
            "rollback": step == 3,
        }
        if step == 1:
            row.update(setup=config, initial_energy=5.0, initial_position=com.tolist(), initial_rotation=quat.tolist())
        rows.append(row)
    recorded = fixture_hash or hashlib.sha256(rigid_scenes.FIXTURE.read_bytes()).hexdigest()
    summary = {
        "status": "COMPLETE",
        "limits": geometry.limits(),
        "identity": {"inputs": {rigid_scenes.FIXTURE.name: recorded}},
    }
    return _write(directory, rows, summary)


class TestRenderRigidContact(unittest.TestCase):
    def test_round_meshes_are_closed_and_outward(self):
        vertices, triangles = render_rigid_contact.capsule_mesh(0.04, 0.1)
        self.assertAlmostEqual(vertices[:, 2].max(), 0.14)
        self.assertAlmostEqual(vertices[:, 2].min(), -0.14)
        exact = np.pi * 0.04**2 * 0.2 + 4.0 / 3.0 * np.pi * 0.04**3
        self.assertGreater(_signed_volume(vertices, triangles), 0.9 * exact)
        self.assertLess(_signed_volume(vertices, triangles), exact)
        vertices, triangles = render_rigid_contact.ball_mesh(0.05)
        self.assertGreater(_signed_volume(vertices, triangles), 0.9 * 4.0 / 3.0 * np.pi * 0.05**3)

    def test_e4_poses_are_body_origins(self):
        """The drawn E4 bodies stand at the scene's poses at the initial state, though the record holds centres
        of mass (the bracket's differs from its origin)."""
        with tempfile.TemporaryDirectory() as tmp:
            run = render_rigid_contact.load(e4_record(Path(tmp) / "e4"))
        spec = rigid_scenes.setup("mixed-drop", "mask", "fp32", "cpu")["spec"]
        for (name, _mesh, origin, quat), body in zip(run["bodies"], spec["bodies"], strict=True):
            self.assertEqual(name, body["id"])
            np.testing.assert_allclose(origin[0], body["pos"], atol=1e-12)
            np.testing.assert_allclose(quat[0], body["quat"], atol=1e-12)
            np.testing.assert_allclose(origin[3] - origin[0], [0.0, 0.0, -3e-3], atol=1e-12)
        self.assertEqual(run["kind"], "E4")
        np.testing.assert_allclose(run["t"], [0.0, 1 / 120, 2 / 120, 3 / 120])

    def test_every_record_writes_its_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            for directory in (e3_record(Path(tmp) / "e3"), e4_record(Path(tmp) / "e4")):
                names = render_rigid_contact.render(directory, fps=1000)
                self.assertEqual(names, ["motion.gif", "motion.png", "series.png"])
                for name in names:
                    self.assertGreater((directory / "media" / name).stat().st_size, 0, name)
            run = render_rigid_contact.load(Path(tmp) / "e3")
            self.assertEqual(set(run["limits"].values()), {0.002})
            np.testing.assert_allclose(run["depths"]["box1-ground"], [1e-4, 2e-4, 3e-4])

    def test_refuses_another_fixture_or_broken_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "differs from"):
                render_rigid_contact.load(e4_record(Path(tmp) / "e4", fixture_hash="0" * 64))
            directory = e3_record(Path(tmp) / "e3")
            rows = (directory / "steps.jsonl").read_text().splitlines()
            (directory / "steps.jsonl").write_text("\n".join([rows[0], rows[2]]) + "\n")
            with self.assertRaisesRegex(ValueError, "steps 1, 2"):
                render_rigid_contact.load(directory)


def helix_record(directory, recipe_hash=None, balance_hash=None):
    directory.mkdir()
    rows = [
        {
            "step": k,
            "iterations": 3,
            "position": 2e-10 * k,
            "position_floor": 1e-12,
            "theta": 1e-13,
            "theta_floor": 5e-11,
        }
        for k in range(1, 5)
    ]
    balance = directory / "balance.json"
    balance.write_text(json.dumps(rows) + "\n")
    recipes = render_cable_balance.RECIPES
    receipt = {
        "status": "MESH_SAMPLE",
        "arguments": {"kind": "localized_helix", "segments": 360, "precision": "fp64"},
        "balance_sha256": balance_hash or hashlib.sha256(balance.read_bytes()).hexdigest(),
        "identity": {"inputs": {recipes.name: recipe_hash or hashlib.sha256(recipes.read_bytes()).hexdigest()}},
        "balance_peaks": {"position": {"first_excess": None, "step": 4, "ratio": 0.8}},
    }
    (directory / "receipt.json").write_text(json.dumps(receipt))
    return directory


class TestRenderCableBalance(unittest.TestCase):
    def test_excess_matches_the_runner_judgement(self):
        """The plotted ratio is the block value over max(gate, floor), the ratio ``balance_peaks`` judges."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = helix_record(Path(tmp) / "helix")
            _receipt, rows, recipe = render_cable_balance.load(directory)
            ratios = render_cable_balance.excess(rows, recipe["gates"])
            gate = recipe["gates"]["raw_position_residual"]
            np.testing.assert_allclose(ratios["position"], [2e-10 * k / max(gate, 1e-12) for k in range(1, 5)])
            np.testing.assert_allclose(ratios["theta"], 1e-13 / max(recipe["gates"]["raw_theta_residual"], 5e-11))
            self.assertEqual(render_cable_balance.render(directory), ["balance.png"])
            self.assertGreater((directory / "media" / "balance.png").stat().st_size, 0)

    def test_refuses_mismatched_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "balance_sha256"):
                render_cable_balance.load(helix_record(Path(tmp) / "a", balance_hash="0" * 64))
            with self.assertRaisesRegex(ValueError, "differs from"):
                render_cable_balance.load(helix_record(Path(tmp) / "b", recipe_hash="0" * 64))


if __name__ == "__main__":
    unittest.main()
