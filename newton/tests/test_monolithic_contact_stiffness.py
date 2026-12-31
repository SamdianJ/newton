# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact stiffness of single sides and pairs (the table form of ``contact_stiffness``)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact_stiffness import ContactStiffness
from newton.tests.test_monolithic_contact_material_mu import (
    H,
    _box,
    _steps,
    material_scene,
    rigid_scene,
    solver_for,
    tet_scene,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

G = 9.81


def _pads(device):
    """A free box and two tet blocks of one base area side by side on the ground."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
    builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=H, label="ground")
    _box(builder, (0.0, 0.3, 2 * H), builder.ShapeConfig(), "box", mass=2.0)
    for x in (-0.3, 0.3):
        builder.add_soft_grid(
            pos=wp.vec3(x - H, -H, H), rot=wp.quat_identity(), vel=wp.vec3(0.0),
            dim_x=2, dim_y=2, dim_z=1, cell_x=H, cell_y=H, cell_z=H,
            density=1000.0, k_mu=1e7, k_lambda=1e7, k_damp=0.0, add_surface_mesh_edges=False, particle_radius=0.0,
        )  # fmt: skip
    return builder.finalize(device=device)


def test_each_side_sinks_by_its_own_stiffness(test, device):
    """A box and two tet blocks at rest sink by weight / (stiffness x base area), each with its own stiffness."""
    model = _pads(device)
    area = (2 * H) ** 2
    table = {"default": 1e8, "sides": {("tet", 1): 4e8}, "overrides": [{"pair": ("box", "ground"), "stiffness": 2e8}]}
    precision = "fp32" if device.is_cuda else "fp64"
    run = solver_for(model, str(device), contact_stiffness=table, precision=precision, use_cuda_graph=device.is_cuda,
                     newton_max_iterations=30, linear_max_iterations=1000, normal_smoothing=1e-7)  # fmt: skip
    state = _steps(run, count=5, dt=0.02)
    rest, sunk = model.particle_q.numpy().astype(float), state.particle_q.numpy().astype(float)
    mass, faces = model.particle_mass.numpy().astype(float), model.tri_indices.numpy()
    faces = faces[np.isclose(rest[faces, 2], H).all(axis=1)]
    sinks = {"box": (2 * H - float(state.body_q.numpy()[0, 2]), float(model.body_mass.numpy()[0]), 2e8)}
    for k, stiffness in enumerate((1e8, 4e8)):
        # The base triangles have one area, so the mean over their corners is the load per stiffness and area.
        own = faces[(rest[faces[:, 0], 0] > 0) == bool(k)]
        sinks[f"tet {k}"] = ((rest - sunk)[own, 2].mean(), mass[(rest[:, 0] > 0) == bool(k)].sum(), stiffness)
    for name, (sink, mass, stiffness) in sinks.items():
        with test.subTest(name):
            expected = mass * G / (stiffness * area)
            test.assertAlmostEqual(sink / expected, 1.0, delta=0.01 if device.is_cuda else 2e-3)


def test_table_of_one_value_is_the_number(test, device):
    """A table that gives every contact one stiffness is that number bit for bit, angular friction included."""
    model, _shapes = rigid_scene(str(device))
    precision = "fp32" if device.is_cuda else "fp64"
    options = {"contact_friction": {"source": "model"}, "precision": precision, "use_cuda_graph": device.is_cuda}
    tables = {
        "number": 3e7,
        "default": {"default": 3e7},
        "sides": {"default": 1e5, "sides": {"ground": 3e7, "box_low": 3e7, "tree_a_child": 3e7}},
        "other": 2e7,
    }
    states = {}
    for name, stiffness in tables.items():
        run = solver_for(model, str(device), contact_stiffness=stiffness, **options)
        test.assertIsNotNone(run._angular)
        states[name] = _steps(run, count=2)
        states[name, "load"] = run._angular.load.numpy()
    test.assertGreater(states["number", "load"].max(), 0.0)
    for name in ("default", "sides"):
        with test.subTest(name):
            for field, value in vars(states["number"]).items():
                if isinstance(value, wp.array):
                    np.testing.assert_array_equal(getattr(states[name], field).numpy(), value.numpy(), err_msg=field)
            np.testing.assert_array_equal(states[name, "load"], states["number", "load"])
    test.assertFalse(np.array_equal(states["other"].body_q.numpy(), states["number"].body_q.numpy()))
    test.assertFalse(np.array_equal(states["other", "load"], states["number", "load"]))


class TestContactStiffness(unittest.TestCase):
    def resolved(self, model, stiffness, **options):
        run = solver_for(model, contact_stiffness=stiffness, **options)
        samples = run._contact._batch.all_samples
        return run, samples.sources.numpy(), samples.targets.numpy(), samples.stiffness.numpy()

    def test_pair_before_side_before_default(self):
        model, shapes = rigid_scene()
        low, high, ground = (shapes[k] for k in ("box_low", "box_high", "ground"))
        table = {
            "default": 1e6,
            "sides": {"box_low": 2e6, "box_high": 5e6},
            "overrides": [{"pair": (high, "box_low"), "stiffness": 3e6}],
        }
        _run, sources, targets, values = self.resolved(model, table)
        found = {
            frozenset(p): set(values[(sources == p[0]) & (targets == p[1])]) for p in zip(sources, targets, strict=True)
        }
        self.assertEqual(found.pop(frozenset((low, high))), {3e6})
        self.assertEqual(found.pop(frozenset((low, ground))), {2e6})
        for pair, stiffness in found.items():
            self.assertEqual(stiffness, {5e6 if high in pair else 2e6 if low in pair else 1e6}, pair)

    def test_tet_bodies(self):
        """A tet body's own entry goes before the ``"tet"`` entry, on the legacy and on the actor samples."""
        for rigid in (False, True):
            with self.subTest(rigid=rigid):
                model, shapes = tet_scene(rigid=rigid, bodies=2)
                table = {
                    "default": 1e6,
                    "sides": {"tet": 2e6, ("tet", 1): 4e6},
                    "overrides": [{"pair": ("tet", "side"), "stiffness": 3e6}],
                }
                run, sources, targets, values = self.resolved(model, table)
                faces = run._contact._batch.all_samples.faces.numpy()
                tets = sources == -1
                body = run._friction._tet_body(faces[tets], np.flatnonzero(tets))
                expected = np.where(targets[tets] == shapes["side"], 3e6, np.where(body == 1, 4e6, 2e6))
                np.testing.assert_array_equal(values[tets], expected)
                self.assertTrue(np.all(values[~tets] == 1e6))
                self.assertEqual(set(body), {0, 1})

    def test_a_tet_body_before_every_tet_in_overrides(self):
        """Also in ``overrides`` a tet body's own entry goes before that of ``"tet"``, whichever comes first."""
        model, shapes = tet_scene(rigid=True, bodies=2)
        entries = [
            {"pair": ("tet", "side"), "stiffness": 3e6},
            {"pair": (("tet", 1), "side"), "stiffness": 5e6},
        ]
        for overrides in (entries, entries[::-1]):
            run, sources, targets, values = self.resolved(model, {"default": 1e6, "overrides": overrides})
            faces = run._contact._batch.all_samples.faces.numpy()
            chosen = (sources == -1) & (targets == shapes["side"])
            body = run._friction._tet_body(faces[chosen], np.flatnonzero(chosen))
            self.assertEqual(set(body), {0, 1})
            np.testing.assert_array_equal(values[chosen], np.where(body == 1, 5e6, 3e6))

    def test_an_overridden_entry_is_in_use(self):
        """Entries that a more specific one overrides everywhere are no wrong keys: their sides do have samples."""
        model, _shapes = tet_scene(rigid=False, bodies=1)
        targets = ("low", "side")
        table = {
            "default": 1e6,
            "sides": {("tet", 0): 2e6, "tet": 7e6, "side": 4e6},
            "overrides": [
                *({"pair": (("tet", 0), t), "stiffness": 3e6} for t in targets),
                {"pair": ("tet", "side"), "stiffness": 9e6},
            ],
        }
        self.assertEqual(set(self.resolved(model, table)[-1]), {3e6})

    def test_cloth_and_cable_sides(self):
        model, _ground, cloth, cable = material_scene()
        table = {"default": 1e6, "sides": {("cloth", 0): 2e6, ("cable", 0): 3e6}}
        _run, sources, _targets, values = self.resolved(
            model, table, cloth_inputs=cloth, cable_inputs=cable, contact_factor_capacity=4096
        )
        for source, stiffness in ((-1, 1e6), (-2, 2e6), (-3, 3e6)):
            self.assertEqual(set(values[sources == source]), {stiffness}, source)

    def test_sides_that_differ_need_an_override(self):
        model, _shapes = rigid_scene()
        sides = {"box_low": 2e6, "box_high": 3e6}
        with self.assertRaisesRegex(ValueError, r"sides\['box_\w+'\] and .*sides\['box_\w+'\] differ"):
            solver_for(model, contact_stiffness={"default": 1e6, "sides": sides})
        solver_for(model, contact_stiffness={"default": 1e6, "sides": dict.fromkeys(sides, 2e6)})
        # Sides that cannot touch may differ: two links of one tree without self-collision.
        solver_for(model, contact_stiffness={"default": 1e6, "sides": {"tree_a_base": 2e6, "tree_a_child": 3e6}})

    def test_invalid_tables_name_the_entry(self):
        model, _shapes = rigid_scene()
        pair = ("box_low", "ground")
        for table, message in (
            ({"sides": {}}, "needs a 'default'"),
            ({"default": 0.0}, "default must be a finite positive number"),
            ({"default": True}, "default must be a finite positive number"),
            ({"default": 1e6, "side": {}}, "unknown keys"),
            ({"default": 1e6, "sides": [("box_low", 1e6)]}, "sides must be a dict"),
            ({"default": 1e6, "sides": {"nothing": 1e6}}, "no shape"),
            ({"default": 1e6, "sides": {"tet": 1e6}}, "no tet"),
            ({"default": 1e6, "sides": {"box_low": float("nan")}}, r"sides\['box_low'\] must be a finite positive"),
            ({"default": 1e6, "sides": {"box_low": 1e6, 1: 1e6}}, "repeats"),
            ({"default": 1e6, "overrides": {}}, "overrides must be a list"),
            ({"default": 1e6, "overrides": [{"pair": pair}]}, r"overrides\[0\] must be"),
            ({"default": 1e6, "overrides": [{"pair": pair, "stiffness": -1.0}]}, r"overrides\[0\] must be a finite"),
            ({"default": 1e6, "overrides": [{"pair": ("ground",), "stiffness": 1e6}]}, "two keys"),
            ({"default": 1e6, "overrides": [{"pair": ("ground", "ground"), "stiffness": 1e6}]}, "with itself"),
            ({"default": 1e6, "overrides": [{"pair": p, "stiffness": 1e6} for p in (pair, pair[::-1])]}, "repeats"),
            ({"default": 1e6, "overrides": [{"pair": ("box_low", "tree_a_base"), "stiffness": 1e6}]}, None),
            ({"default": 1e6, "sides": {"box_high": 2e6}, "overrides": [
                {"pair": ("ground", "tree_a_child"), "stiffness": 1e6}]}, None),
        ):  # fmt: skip
            with self.subTest(table=table):
                if message is None:
                    solver_for(model, contact_stiffness=table)
                else:
                    with self.assertRaisesRegex(ValueError, message):
                        solver_for(model, contact_stiffness=table)
        for value in (0.0, -1.0, float("inf"), "1e6", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "contact_stiffness must be a finite"):
                solver_for(model, contact_stiffness=value)

    def test_unused_entries_are_rejected(self):
        """An entry no contact sample takes is an error: ground against ground's own filtered pair, a tet override
        without a tet touching that shape."""
        model, _shapes = rigid_scene()
        scene = solver_for(model)._friction
        resolver = ContactStiffness(scene, {"default": 1e6, "sides": {"box_high": 2e6, "box_low": 2e6}})
        resolver.pair(scene.key("box_low", ""), scene.key("ground", ""))
        with self.assertRaisesRegex(ValueError, r"sides\['box_high'\] matches no contact sample"):
            resolver.check_used()
        pair = ("tree_a_base", "tree_a_child")  # one tree without self-collision
        with self.assertRaisesRegex(ValueError, r"overrides\[0\] matches no contact sample"):
            solver_for(model, contact_stiffness={"default": 1e6, "overrides": [{"pair": pair, "stiffness": 1e6}]})

    def test_fp32_refuses_an_unrepresentable_stiffness(self):
        model, _shapes = rigid_scene()
        table = {"default": 1e6, "sides": {"box_low": 1e39}}
        solver_for(model, contact_stiffness=table)
        with self.assertRaisesRegex(ValueError, "Unrepresentable contact stiffness"):
            solver_for(model, contact_stiffness=table, precision="fp32")

    def test_the_table_binds_states_and_checkpoints(self):
        model, _shapes = rigid_scene()

        def make(value):
            return solver_for(model, contact_stiffness={"default": 1e7, "sides": {"box_low": value}})

        self.assertNotIn("contact_stiffness", solver_for(model)._coupled_config)
        run = make(2e7)
        state = _steps(run, count=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            run.save_checkpoint(state, path)
            for other in (make(3e7), solver_for(model, contact_stiffness=1e7)):
                with self.assertRaises(ValueError):
                    other.load_checkpoint(other.create_state(dt=0.002), path)
            same = make(2e7)
            same.load_checkpoint(same.create_state(dt=0.002), path)


for _device in get_test_devices():
    for _test in (test_each_side_sinks_by_its_own_stiffness, test_table_of_one_value_is_the_number):
        add_function_test(TestContactStiffness, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
