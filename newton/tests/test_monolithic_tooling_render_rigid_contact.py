# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The rigid contact, cable balance, cloth and step-time renderers on small synthetic records (no physics)."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

from scripts.monolithic_reference import (
    render_cable_balance,
    render_cloth_clamp,
    render_cloth_hang,
    render_cloth_sphere,
    render_perf_steps,
    render_rigid_contact,
    rigid_scenes,
    run_cable_benchmark,
    run_cloth_clamp,
)
from scripts.monolithic_reference.run_cloth_hang import cross_grid


def _signed_volume(vertices, triangles):
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _write(directory, rows, summary):
    """Write a record whose summary names the hash of its steps, as both runners do."""
    directory.mkdir(exist_ok=True)
    (directory / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary["steps_sha256"] = hashlib.sha256((directory / "steps.jsonl").read_bytes()).hexdigest()
    (directory / "summary.json").write_text(json.dumps(summary))
    return directory


def _rewrite(directory, edit):
    """Edit a record's rows and keep its steps hash."""
    rows = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines()]
    return _write(directory, edit(rows), json.loads((directory / "summary.json").read_text()))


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
    """The mixed-drop scene sinking 1 mm per published step from its initial poses; step 3 is rolled back, so it
    keeps the state of step 2. The centres of mass come from Warp's quaternion rotation, not the renderer's."""
    fixture = rigid_scenes.load()
    config = rigid_scenes.setup("mixed-drop", "mask", "fp32", "cpu", 0.0, fixture)
    dynamic = [b for b in config["spec"]["bodies"] if not b["static"]]
    quat = np.array([b["quat"] for b in dynamic], dtype=float)
    com = np.array(
        [
            np.asarray(b["pos"])
            + np.asarray(
                wp.quat_rotate(wp.quat(*q), wp.vec3(*rigid_scenes.centroid(b["shape"], fixture["meshes"]))),
                dtype=float,
            )
            for b, q in zip(dynamic, quat, strict=True)
        ]
    )
    geometry = rigid_scenes.Geometry(config, fixture)
    pairs = [name for name, *_ in geometry.pairs]
    rows = []
    for step in range(1, 4):
        row = {
            "step": step,
            "position": (com - [0.0, 0.0, 1e-3 * min(step, 2)]).tolist(),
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
            np.testing.assert_allclose(origin[0], body["pos"], atol=1e-7)
            np.testing.assert_allclose(quat[0], body["quat"], atol=1e-12)
            np.testing.assert_allclose(origin[3] - origin[0], [0.0, 0.0, -2e-3], atol=1e-7)
        self.assertEqual(run["kind"], "E4")
        np.testing.assert_allclose(run["t"], [0.0, 1 / 120, 2 / 120, 2 / 120])

    def test_a_rolled_back_step_does_not_advance_time(self):
        """A rolled-back step keeps the state, so its frame and the frames after it show the published time."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = e3_record(Path(tmp) / "e3")

            def roll_back_step_2(rows):
                rows[1].update(position=rows[0]["position"], rollback=True)
                return rows

            run = render_rigid_contact.load(_rewrite(directory, roll_back_step_2))
            np.testing.assert_allclose(run["t"], [0.0, 0.002, 0.002, 0.004])
            self.assertEqual(render_rigid_contact.marked_steps(run["rows"]), ([], [2]))
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots()
            span = render_rigid_contact.frame_span(run)
            render_rigid_contact.draw_frame(ax, run, 2, span)
            self.assertIn("step 2, ROLLED BACK, t = 0.002 s", ax.get_title())
            render_rigid_contact.draw_frame(ax, run, 3, span)
            self.assertIn("step 3, converged, t = 0.004 s", ax.get_title())
            plt.close(fig)

    def test_every_record_writes_its_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            for directory in (e3_record(Path(tmp) / "e3"), e4_record(Path(tmp) / "e4")):
                names = render_rigid_contact.render(directory, fps=1000)
                self.assertEqual(names, ["motion.gif", "motion.png", "series.png"])
                for name in names:
                    self.assertGreater((directory / "media" / name).stat().st_size, 0, name)
            run = render_rigid_contact.load(Path(tmp) / "e3")
            self.assertEqual(set(run["limits"].values()), {0.002})
            self.assertEqual(run["limit_source"], "run_rigid_contact.PENETRATION_LIMIT of this tree")
            np.testing.assert_allclose(run["depths"]["box1-ground"], [1e-4, 2e-4, 3e-4])
            self.assertEqual(
                [render_rigid_contact.publication(r) for r in run["rows"]], ["converged", "STOPPED", "converged"]
            )
            self.assertEqual(render_rigid_contact.marked_steps(run["rows"]), ([2], []))
            run = render_rigid_contact.load(Path(tmp) / "e4")
            self.assertEqual(run["limit_source"], "the summary's limits")
            self.assertEqual(render_rigid_contact.publication(run["rows"][2]), "ROLLED BACK")
            self.assertEqual(render_rigid_contact.marked_steps(run["rows"]), ([], [3]))

    def test_refuses_another_fixture_or_broken_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "differs from"):
                render_rigid_contact.load(e4_record(Path(tmp) / "e4", fixture_hash="0" * 64))
            directory = e3_record(Path(tmp) / "e3")
            steps = directory / "steps.jsonl"
            steps.write_bytes(steps.read_bytes().replace(b'"energy": 0.9', b'"energy": 0.8'))
            with self.assertRaisesRegex(ValueError, "steps_sha256"):
                render_rigid_contact.load(directory)
            with self.assertRaisesRegex(ValueError, "steps 1, 2"):
                render_rigid_contact.load(_rewrite(directory, lambda rows: [rows[0], rows[2]]))

            def add_a_pair(rows):
                rows[1]["penetration_pairs"]["box2-ground"] = 0.0
                return rows

            with self.assertRaisesRegex(ValueError, "step 2 measures the pairs"):
                render_rigid_contact.load(_rewrite(e3_record(Path(tmp) / "pairs"), add_a_pair))


def helix_record(directory, recipe_hash=None, balance_hash=None, peaks=None, segments=360):
    """Four steps of a helix balance; the receipt's peaks are the runner's judgement of them unless given."""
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
    gates = json.loads(recipes.read_text())["localized_helix"]["gates"]
    receipt = {
        "status": "MESH_SAMPLE",
        "arguments": {"kind": "localized_helix", "segments": segments, "precision": "fp32"},
        "precision": "fp64",
        "balance_sha256": balance_hash or hashlib.sha256(balance.read_bytes()).hexdigest(),
        "identity": {"inputs": {recipes.name: recipe_hash or hashlib.sha256(recipes.read_bytes()).hexdigest()}},
        "balance_peaks": peaks or run_cable_benchmark.balance_peaks(rows, gates, len(rows)),
    }
    (directory / "receipt.json").write_text(json.dumps(receipt))
    return directory


class TestRenderCableBalance(unittest.TestCase):
    def test_excess_matches_the_runner_judgement(self):
        """The plotted ratio peaks where and as high as ``balance_peaks`` judges, in both blocks."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = helix_record(Path(tmp) / "helix")
            _receipt, rows, recipe = render_cable_balance.load(directory)
            ratios = render_cable_balance.excess(rows, recipe["gates"])
            peaks = run_cable_benchmark.balance_peaks(rows, recipe["gates"], len(rows))
            for name in ("position", "theta"):
                self.assertEqual(peaks[name]["ratio"], ratios[name].max(), name)
                self.assertEqual(peaks[name]["step"], int(np.argmax(ratios[name])) + 1, name)
            self.assertEqual(render_cable_balance.render(directory), ["balance.png"])
            self.assertGreater((directory / "media" / "balance.png").stat().st_size, 0)

    def test_title_names_the_run_as_it_ran(self):
        """Without ``--segments`` the run used the recipe's finest mesh; the precision is the solver's; a record
        shorter than the recipe says how many steps it holds."""
        with tempfile.TemporaryDirectory() as tmp:
            receipt, rows, recipe = render_cable_balance.load(helix_record(Path(tmp) / "helix", segments=None))
            title = render_cable_balance.title(receipt, rows, recipe)
            self.assertIn(f"{recipe['segments'][-1]} segments fp64", title)
            self.assertIn("4 of 3000 steps", title)

    def test_refuses_mismatched_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "balance_sha256"):
                render_cable_balance.load(helix_record(Path(tmp) / "a", balance_hash="0" * 64))
            with self.assertRaisesRegex(ValueError, "differs from"):
                render_cable_balance.load(helix_record(Path(tmp) / "b", recipe_hash="0" * 64))
            other = {"position": {"first_excess": None, "step": 3, "ratio": 0.6}}
            with self.assertRaisesRegex(ValueError, "balance_peaks"):
                render_cable_balance.render(helix_record(Path(tmp) / "c", peaks=other))
            self.assertFalse((Path(tmp) / "c" / "media").exists())
            directory = helix_record(Path(tmp) / "d")
            receipt = json.loads((directory / "receipt.json").read_text())
            del receipt["balance_peaks"]["theta"]
            (directory / "receipt.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "balance_peaks"):
                render_cable_balance.render(directory)


CENTER, RADIUS = np.array([0.03, -0.02, 0.15]), 0.1


def cloth_record(
    directory, dt=0.002, stopped=(2,), drop=0.01, status="COMPLETE", planned=3, sphere=True, thickness=5e-4, cells=1
):
    """Two square layers above a sphere (not the frozen recipe's), three published steps, each sinking ``drop``;
    step 2 stopped."""
    directory.mkdir()
    lift = np.array([0.0, 0.0, 1.0])
    square = np.array([[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.1, 0.1, 0.0], [-0.1, 0.1, 0.0]]) + CENTER * [1, 1, 0]
    reference = np.vstack([square + 0.29 * lift, square + 0.31 * lift])
    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
    np.savez_compressed(
        directory / "mesh.npz",
        triangles=triangles,
        owners=np.array([0, 0, 1, 1]),
        thicknesses=np.array([5e-4, 5e-4, 5e-4, thickness]),
        reference=reference.astype(np.float32),
    )
    steps = np.arange(1, 4)
    x = np.stack([reference - drop * k * lift for k in steps]).astype(np.float32)
    np.savez_compressed(directory / "states-0000.npz", step=steps[:2], x=x[:2])
    np.savez_compressed(directory / "states-0001.npz", step=steps[2:], x=x[2:])
    recipe = {"cloth": {"layers": 2, "cells_per_side": cells}, "material": {"thickness_m": 5e-4}}
    if sphere:
        recipe["sphere"] = {"center_m": CENTER.tolist(), "radius_m": RADIUS}
    if sphere == "mesh":
        recipe["sphere"]["mesh"] = {"num_latitudes": 32, "num_longitudes": 64}
    manifest = {
        "arguments": {"precision": "fp32", "device": "cuda:0", "method": "point-cloud"},
        "dt_s": dt,
        "scene": {"sphere": "fixed analytic collision sphere; no additional ground plane", "recipe": recipe},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    summary = {
        "status": status,
        "published_steps": 3,
        "planned_steps": planned,
        "stopped_steps": [{"step": k, "reason": "nonlinear_max_iterations"} for k in stopped],
    }
    (directory / "summary.json").write_text(json.dumps(summary))
    return _list_files(directory)


def _list_files(directory):
    names = sorted(path.name for path in directory.iterdir() if path.name != "files.sha256")
    (directory / "files.sha256").write_text(
        "".join(f"{hashlib.sha256((directory / n).read_bytes()).hexdigest()}  {n}\n" for n in names)
    )
    return directory


class TestRenderClothSphere(unittest.TestCase):
    def test_clearance_is_the_lowest_vertex_gap_to_the_contact_surface(self):
        """The record's own sphere (centre and radius off the frozen recipe) and half thickness set the gap; the
        lowest layer's corners sink 0.01 m per step."""
        with tempfile.TemporaryDirectory() as tmp:
            run = render_cloth_sphere.load(cloth_record(Path(tmp) / "run"))
        center_to_corner = np.sqrt(0.1**2 + 0.1**2 + (0.29 - CENTER[2] - 0.01 * np.arange(4)) ** 2)
        np.testing.assert_allclose(render_cloth_sphere.clearance(run), center_to_corner - RADIUS - 2.5e-4, atol=1e-6)
        self.assertEqual(run["stopped"], [2])
        self.assertEqual(run["x"].shape, (4, 8, 3))
        np.testing.assert_allclose(run["x"][3] - run["x"][0], np.tile([0.0, 0.0, -0.03], (8, 1)), atol=1e-6)

    def test_frame_titles_name_the_publication_and_the_run_status(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as tmp:
            run = render_cloth_sphere.load(cloth_record(Path(tmp) / "run", status="HARD_FAILURE", planned=750))
        fig, ax = plt.subplots()
        span = render_cloth_sphere.frame_span([run])
        render_cloth_sphere.draw_frame(ax, run, 2, span)
        self.assertIn("point-cloud fp32 cuda:0, HARD_FAILURE 3 of 750 steps", ax.get_title())
        self.assertIn("step 2, STOPPED, t = 0.004 s", ax.get_title())
        render_cloth_sphere.draw_frame(ax, run, 3, span)
        self.assertIn("step 3, converged", ax.get_title())
        plt.close(fig)

    def test_view_axes_are_orthonormal_and_face_the_viewer(self):
        right, up, toward = render_cloth_sphere.view_axes()
        np.testing.assert_allclose(
            np.stack([right, up, toward]) @ np.stack([right, up, toward]).T, np.eye(3), atol=1e-12
        )
        self.assertGreater(up[2], 0.0)
        np.testing.assert_allclose(np.cross(right, up), toward, atol=1e-12)

    def test_the_upper_layer_hides_the_lower_one(self):
        """Two parallel layers 1 mm apart overlap on screen; the upper one is nearer the viewer and must show,
        though its triangles are shifted so that their centroids lie farther from the viewer than the lower
        layer's (a centroid painter's sort draws the lower layer over it)."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb

        right, up, toward = render_cloth_sphere.view_axes()
        away = -np.array([toward[0], toward[1], 0.0]) / np.hypot(toward[0], toward[1])
        square = np.array([[-0.02, -0.02, 0.0], [0.02, -0.02, 0.0], [0.02, 0.02, 0.0], [-0.02, 0.02, 0.0]])
        lower = square + np.array([0.0, 0.0, 0.30])
        upper = square + np.array([0.0, 0.0, 0.301]) + 0.03 * away
        run = {
            "x": np.vstack([lower, upper])[None],
            "triangles": np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]),
            "owners": np.array([0, 0, 1, 1]),
            "center": np.array([0.0, 0.0, -1.0]),
            "radius": 0.01,
            "stopped": [],
            "dt": 0.002,
            "support": "fixed analytic collision sphere",
            "method": "point-cloud",
            "precision": "fp32",
            "device": "cpu",
            "status": "COMPLETE",
            "published": 0,
            "planned": 0,
        }
        triangles = np.array([[0, 1, 2], [0, 2, 3]])
        self.assertLess((upper[triangles].mean(axis=1) @ toward).max(), (lower[triangles].mean(axis=1) @ toward).min())
        overlap = 0.5 * (lower.mean(axis=0) + upper.mean(axis=0))
        sx, sy = overlap @ right, overlap @ up
        span = (sx - 0.05, sx + 0.05, sy - 0.05, sy + 0.05)
        fig, ax = plt.subplots(figsize=(4, 4))
        try:
            render_cloth_sphere.draw_frame(ax, run, 0, span)
            fig.canvas.draw()
            pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0

            def pixel(x, y):
                col, row = ax.transData.transform((x, y))
                return pixels[pixels.shape[0] - int(row), int(col)]

            # the overlap, a point only the upper square covers (it lies up the screen) and its mirror image
            # about the overlap, which only the lower square covers
            shift = (upper.mean(axis=0) - lower.mean(axis=0)) @ up
            colors = [pixel(sx, sy), pixel(sx, sy + 0.7 * shift), pixel(sx, sy - 0.7 * shift)]
        finally:
            plt.close(fig)
        self.assertGreater(shift, 0.005)
        orange, blue = np.asarray(to_rgb("tab:orange")), np.asarray(to_rgb("tab:blue"))

        def nearer_orange(color):
            hue = color / max(color.max(), 1e-9)
            return np.linalg.norm(hue - orange / orange.max()) < np.linalg.norm(hue - blue / blue.max())

        self.assertTrue(nearer_orange(colors[0]), f"overlap pixel {colors[0]}")
        self.assertTrue(nearer_orange(colors[1]), f"upper-only pixel {colors[1]}")
        self.assertFalse(nearer_orange(colors[2]), f"lower-only pixel {colors[2]}")

    def test_a_pair_writes_its_media(self):
        """The analytic and the mesh sphere differ only in the sphere's mesh entry, so they compare."""
        with tempfile.TemporaryDirectory() as tmp:
            runs = [cloth_record(Path(tmp) / "a"), cloth_record(Path(tmp) / "b", stopped=(), sphere="mesh")]
            names = render_cloth_sphere.render(runs, Path(tmp) / "media", fps=1000)
            self.assertEqual(names, ["motion.gif", "motion.png", "clearance.png"])
            for name in names:
                self.assertGreater((Path(tmp) / "media" / name).stat().st_size, 0, name)

    def test_refuses_altered_or_mismatched_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = cloth_record(Path(tmp) / "altered")
            summary = directory / "summary.json"
            summary.write_text(summary.read_text().replace('"published_steps": 3', '"published_steps": 4'))
            with self.assertRaisesRegex(ValueError, "summary.json: hash differs"):
                render_cloth_sphere.load(directory)
            directory = cloth_record(Path(tmp) / "states")
            with np.load(directory / "states-0001.npz") as chunk:
                np.savez_compressed(directory / "states-0001.npz", step=chunk["step"], x=chunk["x"] + 1e-3)
            with self.assertRaisesRegex(ValueError, "states-0001.npz: hash differs"):
                render_cloth_sphere.load(directory)
            directory = cloth_record(Path(tmp) / "order")
            with np.load(directory / "states-0001.npz") as chunk:
                np.savez_compressed(directory / "states-0001.npz", step=chunk["step"] + 1, x=chunk["x"])
            with self.assertRaisesRegex(ValueError, "published steps 1 to 3 in order"):
                render_cloth_sphere.load(_list_files(directory))
            with self.assertRaisesRegex(ValueError, "not a cloth-on-sphere record"):
                render_cloth_sphere.load(cloth_record(Path(tmp) / "table", sphere=False))
            with self.assertRaisesRegex(ValueError, "thickness varies"):
                render_cloth_sphere.load(cloth_record(Path(tmp) / "thickness", thickness=1e-3))
            first = cloth_record(Path(tmp) / "a")
            for name, other in (
                ("other-dt", {"dt": 0.001}),
                ("other-cloth", {"cells": 2}),
            ):
                with self.assertRaisesRegex(ValueError, "share dt"):
                    render_cloth_sphere.render([first, cloth_record(Path(tmp) / name, **other)], Path(tmp) / "media")
            with self.assertRaisesRegex(ValueError, "must be square"):
                render_cloth_sphere.raster([], (0.0, 0.2, 0.0, 0.1))


def hang_record(directory, cells=4, sag=0.004, **changes):
    """A sheet held at two corners whose other vertices are lower by ``sag`` times the published step (three)."""
    directory.mkdir()
    reference, triangles = cross_grid(cells, 0.3)
    held = np.isin(np.arange(len(reference)), [cells, len(reference) - 1])
    x = reference - np.where(held, 0.0, sag * np.arange(1, 4)[:, None])[:, :, None] * [0.0, 0.0, 1.0]
    np.savez_compressed(directory / "mesh.npz", triangles=triangles, reference=reference.astype(np.float32))
    np.savez_compressed(directory / "states-0000.npz", step=np.arange(1, 4), x=x.astype(np.float32))
    recipe = json.loads((Path(render_cloth_hang.__file__).with_name("fixtures") / "cloth_hang_v1.json").read_text())
    arguments = {"cells": cells, "held_corners": 2, "precision": "fp32", "device": "cuda:0", **changes}
    scene = {"recipe": recipe, "gravity_m_s2": [0.0, 0.0, -9.81]}
    (directory / "manifest.json").write_text(json.dumps({"arguments": arguments, "dt_s": 0.005, "scene": scene}))
    summary = {"status": "COMPLETE", "published_steps": 3, "stopped_steps": [{"step": 2}]}
    (directory / "summary.json").write_text(json.dumps(summary))
    return _list_files(directory)


class TestRenderClothHang(unittest.TestCase):
    def test_corners_share_the_load_of_a_sheet_below_them(self):
        """A sheet below its corners pulls them down, both the same and the more the lower it is."""
        with tempfile.TemporaryDirectory() as tmp:
            run = render_cloth_hang.load(hang_record(Path(tmp) / "run"))
        self.assertEqual(run["title"], "4 x 4 cells, fp32 cuda:0, COMPLETE, 1 of 3 steps stopped")
        np.testing.assert_allclose(run["times"], [0.0, 0.005, 0.01, 0.015])
        forces, half = render_cloth_hang.corner_loads(run)
        self.assertEqual(forces.shape, (3, 2))
        np.testing.assert_allclose(forces[:, 0], forces[:, 1], rtol=1e-3)
        self.assertTrue(np.all(np.diff(np.append(0.0, forces[:, 0])) > 0), forces)
        # Each corner's own share of the mass is a third of its one or two triangles, which the clamps carry.
        corners = 0.15 * 0.075**2 / 2 / 3 * 2
        self.assertTrue(0.15 * 0.09 - 2 * corners <= 2 * half / 9.81 < 0.15 * 0.09 - corners / 2, half)

    def test_a_pair_writes_its_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = [hang_record(Path(tmp) / "a"), hang_record(Path(tmp) / "b", cells=6)]
            names = render_cloth_hang.render(runs, Path(tmp) / "media", fps=1000)
            self.assertEqual(names, ["motion.gif", "motion.png", "corners.png"])
            for name in names:
                self.assertGreater((Path(tmp) / "media" / name).stat().st_size, 0, name)

    def test_refuses_other_or_altered_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "not a record of a sheet held at two corners"):
                render_cloth_hang.load(hang_record(Path(tmp) / "one", held_corners=1))
            directory = hang_record(Path(tmp) / "altered")
            (directory / "summary.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "summary.json: hash differs"):
                render_cloth_hang.load(directory)
            first, other = hang_record(Path(tmp) / "a"), hang_record(Path(tmp) / "b")
            manifest = json.loads((other / "manifest.json").read_text())
            manifest["scene"]["recipe"]["duration_s"] = 1.0
            (other / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "share the recipe"):
                render_cloth_hang.render([first, _list_files(other)], Path(tmp) / "media")


def clamp_record(directory, steps=6, **changes):
    """A record of ``run_cloth_clamp`` whose clamp lifts one edge of a sheet of two triangles from the table."""
    directory.mkdir(parents=True)
    recipe = json.loads(run_cloth_clamp.RECIPE.read_text())
    size = recipe["parts"]["lift"]["sheet"]["width_m"]
    start = size * np.array([[0, -0.5, 0], [1, -0.5, 0], [1, 0.5, 0], [0, 0.5, 0]])
    lifted = np.linspace(0, size, steps + 1)[:, None, None] * np.array([[0, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 1]])
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    np.savez(directory / "states.npz", **{f"{name}_triangles": triangles for name in ("stretch", "lift")},
             stretch_x=np.repeat(start[None], steps + 1, axis=0), lift_x=start + lifted)  # fmt: skip
    row = {"moved_clamp_N": [0.1, 0, 0], "clamps_N": [0, 0, 0.03], "contact_N": [0, 0, 0.03]}
    records = {name: [row] * steps for name in ("stretch", "lift")}
    (directory / "rows.json").write_text(json.dumps({"recipe": recipe, **records, "values": {"exact_pull_N": 0.1}}))
    criteria = {"schema": "cloth-clamp/1", "run_status": "COMPLETE", "precision": "fp32", "device": "cuda:0"}
    criteria |= {"clamps": "moving", "verdict": "PASS", **changes}
    (directory / "criteria.json").write_text(json.dumps(criteria))
    return directory


class TestRenderClothClamp(unittest.TestCase):
    def test_a_run_writes_its_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = clamp_record(Path(tmp) / "run")
            parts, _values, title = render_cloth_clamp.load(run)
            self.assertEqual(title, "fp32 cuda:0, clamps moving, PASS")
            np.testing.assert_allclose(parts["lift"]["times"], parts["lift"]["recipe"]["dt_s"] * np.arange(7))
            names = render_cloth_clamp.render(run, fps=1000)
            self.assertEqual(names, ["lift.gif", "lift.png", "forces.png"])
            for name in names:
                self.assertGreater((run / "media" / name).stat().st_size, 0, name)

    def test_refuses_other_or_broken_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, changes in (("other", {"schema": "cloth-strips/1"}), ("failed", {"run_status": "HARD_FAILURE"})):
                with self.assertRaisesRegex(ValueError, "not a complete run of run_cloth_clamp"):
                    render_cloth_clamp.load(clamp_record(Path(tmp) / name, **changes))
            run = clamp_record(Path(tmp) / "short")
            rows = json.loads((run / "rows.json").read_text())
            rows["lift"].pop()
            (run / "rows.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "different steps of lift"):
                render_cloth_clamp.load(run)


class TestRenderPerfSteps(unittest.TestCase):
    def record(self, directory, lengths=(4, 4, 4)):
        """Two samples of side A and one of side B, whose steps take twice, four times and once a pattern."""
        samples = directory / "run" / "samples" / "scene"
        samples.mkdir(parents=True)
        for i, (side, scale, length) in enumerate(zip("AAB", (2, 4, 1), lengths, strict=True)):
            times = [1e-3 * scale * (k + 1) for k in range(length)]
            sample = {"item": "scene", "side": side, "measurement": {"step_seconds": times}}
            (samples / f"{i:02}-{side}-0.json").write_text(json.dumps(sample))
        checkouts = {"A": {"head": "a" * 40}, "B": {"head": "b" * 40}}
        (directory / "run" / "run.json").write_text(json.dumps({"checkouts": checkouts}))
        (directory / "verdict.json").write_text(json.dumps({"items": {"scene": {"mean_ratio": 0.5}}}))
        return directory / "run", directory / "verdict.json"

    def test_steps_of_both_sides(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, verdict = self.record(Path(tmp))
            times = render_perf_steps.step_times(run, "scene")
            np.testing.assert_allclose(times["A"], 1e-3 * np.outer([2, 4], [1, 2, 3, 4]))
            np.testing.assert_allclose(times["B"], [[1e-3, 2e-3, 3e-3, 4e-3]])
            render_perf_steps.render(run, verdict, Path(tmp) / "media" / "steps.png")
            self.assertGreater((Path(tmp) / "media" / "steps.png").stat().st_size, 0)
            with self.assertRaisesRegex(ValueError, "no item other"):
                render_perf_steps.render(run, verdict, Path(tmp) / "other.png", ["other"])

    def test_samples_that_do_not_compare_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, _ = self.record(Path(tmp), lengths=(4, 4, 3))
            with self.assertRaisesRegex(ValueError, "same number of steps"):
                render_perf_steps.step_times(run, "scene")


if __name__ == "__main__":
    unittest.main()
