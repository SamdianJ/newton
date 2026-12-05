# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-shape and per-pair friction coefficients of the coupled contact (``contact_friction``, P9f PR2)."""

import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import contact_pipeline
from newton.solvers.experimental.monolithic import SolverMonolithic

H = 0.05  # [m] box half extent
COMBINE = {
    "max": max,
    "min": min,
    "mean": lambda a, b: 0.5 * (a + b),
    "geometric": lambda a, b: float(np.sqrt(a * b)),
}


def _box(builder, position, cfg, label, mass=1.0):
    body = builder.add_link(
        xform=wp.transform(wp.vec3(*position), wp.quat_identity()),
        mass=mass,
        inertia=wp.diag(wp.vec3(mass * 2 * H * H / 3)),
        label=label,
    )
    shape = builder.add_shape_box(body, hx=H, hy=H, hz=H, cfg=cfg, label=label)
    builder.add_articulation([builder.add_joint_free(body)])
    return shape


def _tree(builder, position, cfg, label):
    base = builder.add_link(
        xform=wp.transform(wp.vec3(*position), wp.quat_identity()),
        mass=1.0,
        inertia=wp.diag(wp.vec3(2 * H * H / 3)),
        label=f"{label}_base",
    )
    base_shape = builder.add_shape_box(base, hx=H, hy=H, hz=H, cfg=cfg, label=f"{label}_base")
    child = builder.add_link(
        xform=wp.transform(wp.vec3(position[0], position[1], position[2] + 2 * H), wp.quat_identity()),
        mass=0.2,
        inertia=wp.diag(wp.vec3(0.2 * 2 * H * H / 3)),
        label=f"{label}_child",
    )
    child_shape = builder.add_shape_box(child, hx=H, hy=H, hz=H, cfg=cfg, label=f"{label}_child")
    joints = [
        builder.add_joint_free(base),
        builder.add_joint_fixed(base, child, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2 * H), wp.quat_identity())),
    ]
    builder.add_articulation(joints)
    return base_shape, child_shape


def rigid_scene(device="cpu", *, mu=(0.1, 0.7, 0.3, 0.6, 0.2), ke=None):
    """Ground; two stacked free boxes (rigid-static, R-R); two floating trees (A-static, A-R, A-A).

    ``mu`` is the Model friction coefficient of ground, low box, high box, first tree and second tree. Gravity
    leans 20 degrees along +x, so every resting body is held by friction (an incline without tilted geometry).
    """
    angle = np.radians(20.0)
    builder = newton.ModelBuilder(gravity=(9.81 * np.sin(angle), 0.0, -9.81 * np.cos(angle)))

    def cfg(value):
        return builder.ShapeConfig(mu=value, **({} if ke is None else {"ke": ke}))

    shapes = {"ground": builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=H, cfg=cfg(mu[0]), label="ground")}
    shapes["box_low"] = _box(builder, (0.0, 0.0, 2 * H), cfg(mu[1]), "box_low")
    shapes["box_high"] = _box(builder, (0.0, 0.0, 4 * H), cfg(mu[2]), "box_high")
    shapes["tree_a_base"], shapes["tree_a_child"] = _tree(builder, (0.4, 0.0, 2 * H), cfg(mu[3]), "tree_a")
    shapes["tree_b_base"], shapes["tree_b_child"] = _tree(builder, (0.4, 0.4, 2 * H), cfg(mu[4]), "tree_b")
    return builder.finalize(device=device), shapes


def material_scene(device="cpu", *, ground_mu=0.4, cloth_mu=0.25, cable_mu=None):
    """Ground; one cloth sheet, one cable and a tet block (cloth-shape, cable-shape and tet-shape samples)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    ground = builder.add_shape_box(-1, hx=2.0, hy=2.0, hz=H, cfg=builder.ShapeConfig(mu=ground_mu), label="ground")
    first, face = builder.particle_count, builder.tri_count
    # Unit legs: the lumped node mass of a unit-density sheet is area / 3 = 1/6.
    for position, mass in zip(((0, 0, 0.1), (1, 0, 0.1), (0, 1, 0.1)), (0, 1 / 6, 1 / 6), strict=True):
        builder.add_particle(wp.vec3(position), wp.vec3(0.0), mass)
    builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0, tri_drag=0, tri_lift=0)
    cloth = SolverMonolithic.ClothInput(
        triangle_ids=(face,), bending=(1, 2), thickness=0.01, surface_density=1, friction_coefficient=cloth_mu
    )
    # Unit edges of unit linear density: node masses 0.5, 1, 0.5 (the first node is fixed).
    ids = tuple(builder.add_particle((0.5 + v, -0.5, 0.1), (0, 0, 0), m) for v, m in enumerate((0, 1, 0.5)))
    cable = SolverMonolithic.CableInput(
        particle_ids=ids,
        EA=10,
        bending=((2, 0.2), (0.2, 1)),
        GJ=1,
        radius=0.01,
        linear_density=1,
        rest_theta=(7.0, 7.2),
        rest_director=((0, 1, 0), (0, 1, 0)),
        fixed_theta=(False, True),
        friction_coefficient=cable_mu,
    )
    builder.add_soft_grid(
        pos=wp.vec3(-0.5, 0.0, H + 0.01),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=1,
        dim_y=1,
        dim_z=1,
        cell_x=0.05,
        cell_y=0.05,
        cell_z=0.05,
        density=1000.0,
        k_mu=1e4,
        k_lambda=1e4,
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=0.0,
    )
    return builder.finalize(device=device), ground, (cloth,), (cable,)


def boxes_on_ground(device="cpu", count=3):
    """Ground and ``count`` free boxes side by side under the 20-degree leaning gravity of ``rigid_scene``."""
    angle = np.radians(20.0)
    builder = newton.ModelBuilder(gravity=(9.81 * np.sin(angle), 0.0, -9.81 * np.cos(angle)))
    shapes = {"ground": builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=H, label="ground")}
    for i in range(count):
        shapes[f"box_{i}"] = _box(builder, (0.0, 0.2 * (i - (count - 1) / 2), 2 * H), builder.ShapeConfig(), f"box_{i}")
    return builder.finalize(device=device), shapes, angle


def tet_scene(device="cpu", *, rigid=False, bodies=1, builder=None):
    """A tet block between two static boxes of different coefficients (legacy samples), or on a free box (R-T).

    ``bodies`` places that many disjoint tet blocks side by side along x; ``builder`` may already hold shapes.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0)) if builder is None else builder
    shapes = {
        "low": builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=H, cfg=builder.ShapeConfig(mu=0.2), label="low"),
        "side": builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
            hx=0.1,
            hy=0.1,
            hz=H,
            cfg=builder.ShapeConfig(mu=0.7),
            label="side",
        ),
    }
    if rigid:
        shapes["free"] = _box(builder, (0.5, 0.0, 2 * H), builder.ShapeConfig(mu=0.45), "free")
    for body in range(bodies):
        builder.add_soft_grid(
            pos=wp.vec3(-0.05 - 0.2 * body, -0.05, H + 0.01),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=1,
            dim_y=1,
            dim_z=1,
            cell_x=0.05,
            cell_y=0.05,
            cell_z=0.05,
            density=1000.0,
            k_mu=1e4,
            k_lambda=1e4,
            k_damp=0.0,
            add_surface_mesh_edges=False,
            particle_radius=0.0,
        )
    return builder.finalize(device=device), shapes


def solver_for(model, device="cpu", **options):
    options.setdefault("friction_velocity_scale", 0.01)
    options.setdefault("mass_mode", "lumped")
    if device != "cpu" and options.get("use_cuda_graph"):
        options.setdefault("pcg_mode", SolverMonolithic.PCGMode.PRODUCTION)
    return SolverMonolithic(model, **options)


def sample_pairs(solver):
    """Per contact sample: (source, target, resolved mu) from the contact objective's legacy and actor tables."""
    contact = solver._contact
    batch = contact._batch
    sources, targets = batch.all_samples.sources.numpy(), batch.all_samples.targets.numpy()
    return sources, targets, batch.all_samples.mu.numpy().astype(np.float64)


class TestContactFrictionResolution(unittest.TestCase):
    """Every C-IE sample takes its pair's override, or the combination rule over its two sides."""

    def test_combination_rules_and_override_by_pair_kind(self):
        model, shapes = rigid_scene()
        mu = model.shape_material_mu.numpy().astype(np.float64)
        kinds = {}
        for rule, combine in COMBINE.items():
            with self.subTest(combine=rule):
                run = solver_for(
                    model,
                    contact_friction={
                        "source": "model",
                        "combine": rule,
                        "overrides": [{"pair": ("box_high", "box_low"), "mu": 0.05}],
                    },
                )
                kinds = run._contact.actor_samples.pair_kinds
                sources, targets, resolved = sample_pairs(run)
                self.assertGreater(len(resolved), 0)
                override = {shapes["box_low"], shapes["box_high"]}
                for s, t, value in zip(sources, targets, resolved, strict=True):
                    expected = 0.05 if {int(s), int(t)} == override else combine(mu[s], mu[t])
                    self.assertAlmostEqual(value, expected, delta=1e-15, msg=(int(s), int(t), rule))
        seen = {kinds[tuple(sorted((int(s), int(t))))] for s, t in zip(sources, targets, strict=True)}
        self.assertLessEqual({"rigid-static", "R-R", "A-static", "A-R", "A-A"}, seen)

    def test_global_source_uses_the_global_coefficient_and_overrides(self):
        model, shapes = rigid_scene()
        run = solver_for(
            model,
            friction_coefficient=0.45,
            contact_friction={"overrides": [{"pair": (shapes["tree_a_base"], "ground"), "mu": 0.9}]},
        )
        sources, targets, resolved = sample_pairs(run)
        pair = {shapes["tree_a_base"], shapes["ground"]}
        expected = np.where([{int(s), int(t)} == pair for s, t in zip(sources, targets, strict=True)], 0.9, 0.45)
        np.testing.assert_array_equal(resolved, expected)

    def test_deformable_inputs_use_their_own_coefficient(self):
        model, ground, cloth, cable = material_scene(cable_mu=None)
        g = float(np.float32(0.4))  # the Model stores the ground's coefficient in float32
        cases = (
            ("max", {}, {-2: g, -3: 0.5, -1: 0.5}),
            ("min", {"tet": {"mu": 0.15}}, {-2: 0.25, -3: g, -1: 0.15}),
            (
                "max",
                {
                    "overrides": [
                        {"pair": (("cloth", 0), "ground"), "mu": 0.11},
                        {"pair": (("cable", 0), ground), "mu": 0.13},
                        {"pair": ("tet", "ground"), "mu": 0.12},
                    ]
                },
                {-2: 0.11, -3: 0.13, -1: 0.12},
            ),
        )
        for rule, extra, expected in cases:
            with self.subTest(combine=rule, extra=sorted(extra)):
                run = solver_for(
                    model,
                    cloth_inputs=cloth,
                    cable_inputs=cable,
                    friction_coefficient=0.5,
                    contact_friction={"source": "model", "combine": rule, **extra},
                )
                sources, _targets, resolved = sample_pairs(run)
                for code, value in expected.items():
                    selected = resolved[sources == code]
                    self.assertGreater(len(selected), 0, code)
                    np.testing.assert_allclose(selected, value, rtol=0, atol=1e-15, err_msg=str(code))

    def test_cloth_point_cloud_table(self):
        """Two cloth inputs (0.2 and the global 0.6): the (input, input) table by rule, and an override."""
        from newton._src.solvers.monolithic.contact_friction import ContactFriction  # noqa: PLC0415

        model, _shapes = rigid_scene()

        class Inputs:
            cloth = (
                {"friction_coefficient": np.float64(0.2), "triangle_ids": [0], "world": -1},
                {"triangle_ids": [1], "world": -1},
            )
            cable = ()

        for rule, override, expected in (
            ("max", None, [0.2, 0.6, 0.6, 0.6]),
            ("min", None, [0.2, 0.2, 0.2, 0.6]),
            ("max", 0.35, [0.2, 0.35, 0.35, 0.6]),
        ):
            option = {"combine": rule}
            if override is not None:
                option["overrides"] = [{"pair": (("cloth", 1), ("cloth", 0)), "mu": override}]
            friction = ContactFriction(model, option, materials=Inputs, global_mu=0.6)
            with self.subTest(combine=rule, override=override):
                np.testing.assert_array_equal(friction.cloth_table(), expected)

    def test_default_mode_adds_nothing(self):
        model, _shapes = rigid_scene()
        run = solver_for(model, friction_coefficient=0.45)
        self.assertNotIn("contact_friction", run._coupled_config)
        self.assertFalse(run._friction.enabled)
        _sources, _targets, resolved = sample_pairs(run)
        np.testing.assert_array_equal(resolved, 0.45)

    def test_invalid_options_name_the_input(self):
        model, shapes = rigid_scene()
        cases = (
            ({"source": "shape"}, "source must be"),
            ({"combine": "harmonic"}, "combine must be"),
            ({"mu": 0.5}, "unknown keys"),
            ({"tet": {"mu": 0.3}}, "no tet"),
            ({"overrides": [{"pair": ("box_low", "ground"), "mu": -0.1}]}, r"overrides\[0\] mu"),
            ({"overrides": [{"pair": ("box_low", "ground"), "mu": float("nan")}]}, r"overrides\[0\] mu"),
            ({"overrides": [{"pair": ("box_low", "ground"), "mu_rolling": 0.1}]}, r"overrides\[0\] must be"),
            ({"overrides": [{"pair": ("nowhere", "ground"), "mu": 0.1}]}, "'nowhere' matches no shape"),
            ({"overrides": [{"pair": (99, "ground"), "mu": 0.1}]}, "shape index 99"),
            ({"overrides": [{"pair": (("cloth", 0), "ground"), "mu": 0.1}]}, r"cloth input 0 is outside \[0, 0\)"),
            ({"overrides": [{"pair": ("ground", "ground"), "mu": 0.1}]}, "paired with itself"),
            ({"overrides": [{"pair": (True, "ground"), "mu": 0.1}]}, "not a shape index"),
            (
                {
                    "overrides": [
                        {"pair": ("box_low", "ground"), "mu": 0.1},
                        {"pair": ("ground", "box_low"), "mu": 0.2},
                    ]
                },
                r"overrides\[1\].*repeats overrides\[0\]",
            ),
            # A tree's links have no samples between them without self_collision.
            ({"overrides": [{"pair": ("tree_a_child", "tree_a_base"), "mu": 0.1}]}, "matches no contact sample"),
        )
        for option, message in cases:
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, message):
                solver_for(model, contact_friction=option)
        self.assertIn("tree_a_child", model.shape_label[shapes["tree_a_child"]])

    def test_input_pairs_and_coefficients_are_validated(self):
        model, ground, cloth, cable = material_scene()
        for option, message in (
            ({"overrides": [{"pair": (("cable", 0), ("cable", 0)), "mu": 0.1}]}, "paired with itself"),
            ({"overrides": [{"pair": (("cable", 1), ground), "mu": 0.1}]}, r"cable input 1 is outside"),
        ):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, message):
                solver_for(model, cloth_inputs=cloth, cable_inputs=cable, contact_friction=option)
        with self.assertRaisesRegex(ValueError, "friction_coefficient must be a finite nonnegative"):
            solver_for(
                model,
                cloth_inputs=(
                    SolverMonolithic.ClothInput(
                        triangle_ids=cloth[0].triangle_ids,
                        bending=(1, 2),
                        thickness=0.01,
                        surface_density=1,
                        friction_coefficient=-1.0,
                    ),
                ),
            )

    def test_friction_needs_a_velocity_scale(self):
        model, _shapes = rigid_scene()
        with self.assertRaisesRegex(ValueError, "need friction_velocity_scale > 0"):
            solver_for(
                model, friction_coefficient=0.0, friction_velocity_scale=0.0, contact_friction={"source": "model"}
            )
        solver_for(model, friction_coefficient=0.0, friction_velocity_scale=0.0)  # frictionless stays valid


class TestContactFrictionCoverage(unittest.TestCase):
    """Sample categories and side lookups the rigid and material scenes do not reach."""

    def test_self_collision_pairs(self):
        """Samples between two shapes of one tree (A-self) take the pair's override."""
        from newton.tests.test_monolithic_contact_self_collision import make_solver, two_branch_tree  # noqa: PLC0415

        model = two_branch_tree("cpu")
        kinds = make_solver(model)._contact.actor_samples.pair_kinds
        own = next(pair for pair, kind in kinds.items() if kind == "A-self")
        # make_solver keeps the global coefficient at zero: only the overridden pair has friction.
        run = make_solver(model, contact_friction={"overrides": [{"pair": tuple(int(s) for s in own), "mu": 0.05}]})
        sources, targets, mu = sample_pairs(run)
        selected = np.array([{int(s), int(t)} == set(own) for s, t in zip(sources, targets, strict=True)])
        self.assertGreater(int(selected.sum()), 0)
        np.testing.assert_array_equal(mu[selected], 0.05)
        np.testing.assert_array_equal(mu[~selected], 0.0)

    def test_legacy_tet_samples_take_their_target(self):
        """Legacy tet samples tile the target shapes; each takes its own target's coefficient."""
        model, shapes = tet_scene()
        run = solver_for(model, contact_friction={"source": "model", "tet": {"mu": 0.1}})
        self.assertGreater(run._contact.legacy_count, 0)
        sources, targets, mu = sample_pairs(run)
        legacy = slice(0, run._contact.legacy_count)
        self.assertTrue(np.all(sources[legacy] == -1))
        expected = {shapes["low"]: float(np.float32(0.2)), shapes["side"]: float(np.float32(0.7))}
        np.testing.assert_array_equal(mu[legacy], [expected[int(t)] for t in targets[legacy]])
        self.assertEqual(set(targets[legacy].tolist()), set(expected))

    def test_every_tet_body_shares_the_tet_coefficient(self):
        """All tet bodies form the one "tet" side: its coefficient and overrides reach every body's samples."""
        single = solver_for(tet_scene()[0])._contact.legacy_count
        model, shapes = tet_scene(bodies=2)
        option = {"source": "model", "combine": "min", "tet": {"mu": 0.1}}
        run = solver_for(model, contact_friction={**option, "overrides": [{"pair": ("tet", "side"), "mu": 0.33}]})
        self.assertEqual(sum(actor.kind == "tet" for actor in run._actors.actors), 2)
        # Both blocks contribute their boundary triangles to the legacy table.
        self.assertEqual(run._contact.legacy_count, 2 * single)
        sources, targets, mu = sample_pairs(run)
        legacy = slice(0, run._contact.legacy_count)
        self.assertTrue(np.all(sources[legacy] == -1))
        expected = {shapes["low"]: 0.1, shapes["side"]: 0.33}
        np.testing.assert_array_equal(mu[legacy], [expected[int(t)] for t in targets[legacy]])

    def test_each_tet_body_has_its_own_key(self):
        """("tet", i) is tet body i (numbered by its smallest particle id): its override reaches only that body's
        samples, legacy and actor ones, and wins over a "tet" override of the same shape; other pairs keep the
        "tet" override or the combination rule."""
        model, shapes = tet_scene(rigid=True, bodies=2)
        option = {"source": "model", "combine": "min", "tet": {"mu": 0.1}}
        overrides = [
            {"pair": (("tet", 0), "side"), "mu": 0.33},
            {"pair": (("tet", 1), "low"), "mu": 0.05},
            {"pair": ("tet", "low"), "mu": 0.2},
            {"pair": (("tet", 1), "free"), "mu": 0.07},
        ]
        run = solver_for(model, contact_friction={**option, "overrides": overrides})
        sources, targets, mu = sample_pairs(run)
        faces = run._contact._batch.all_samples.faces.numpy()
        body = np.asarray(run._actors.face_tet)[faces]
        tet = sources == -1
        legacy = np.arange(len(sources)) < run._contact.legacy_count
        self.assertTrue(np.all(sources[legacy] == -1))
        free = float(np.float32(0.45))
        expected = {
            (0, shapes["low"]): 0.2,
            (0, shapes["side"]): 0.33,
            (0, shapes["free"]): min(0.1, free),
            (1, shapes["low"]): 0.05,
            (1, shapes["side"]): min(0.1, float(np.float32(0.7))),
            (1, shapes["free"]): 0.07,
        }
        seen = set()
        for i in np.flatnonzero(tet):
            key = (int(body[i]), int(targets[i]))
            seen.add((key, bool(legacy[i])))
            self.assertEqual(mu[i], expected[key], (i, key))
        # Both bodies reach the static boxes through legacy samples and the free box through actor samples.
        for k in (0, 1):
            self.assertIn(((k, shapes["low"]), True), seen)
            self.assertIn(((k, shapes["side"]), True), seen)
            self.assertIn(((k, shapes["free"]), False), seen)

    def test_unused_tet_overrides_are_rejected(self):
        """A "tet" override that per-body overrides shadow for every body, and a ("tet", i) override no sample of body
        i reaches, match no contact sample: the solver rejects them with their index."""
        model, _ = tet_scene(bodies=2)
        shadowed = [
            {"pair": ("tet", "low"), "mu": 0.2},
            {"pair": (("tet", 0), "low"), "mu": 0.3},
            {"pair": (("tet", 1), "low"), "mu": 0.4},
        ]
        with self.assertRaisesRegex(ValueError, r"overrides\[0\] .* matches no contact sample"):
            solver_for(model, contact_friction={"overrides": shadowed})
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()),
            hx=0.1,
            hy=0.1,
            hz=0.1,
            cfg=builder.ShapeConfig(has_particle_collision=False),
            label="aloof",
        )
        model, _ = tet_scene(bodies=2, builder=builder)
        with self.assertRaisesRegex(ValueError, r"overrides\[0\] .* matches no contact sample"):
            solver_for(model, contact_friction={"overrides": [{"pair": (("tet", 1), "aloof"), "mu": 0.2}]})

    def test_fixed_triangles_without_tets_take_the_tet_side(self):
        """Model triangles of fixed particles without a tet body still form legacy samples; with no tet body they take
        the one "tet" side, as before per-body keys, and the tet keys are refused."""

        def model():
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=H, cfg=builder.ShapeConfig(mu=0.2), label="ground")
            ids = [
                builder.add_particle(wp.vec3(x, y, 0.06), wp.vec3(0.0), mass=0.0)
                for x, y in ((0, 0), (0.1, 0), (0, 0.1))
            ]
            builder.add_triangle(*ids)
            body = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.5, 0.2), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, label="box")
            return builder.finalize(device="cpu")

        self.assertEqual(model().tet_count, 0)
        # The "tet" side takes the global coefficient 0.35; under max only that side gives 0.35 (ground 0.2, box 1.0).
        run = solver_for(model(), friction_coefficient=0.35, contact_friction={"source": "model", "combine": "max"})
        legacy = slice(0, run._contact.legacy_count)
        self.assertGreater(run._contact.legacy_count, 0)
        np.testing.assert_array_equal(sample_pairs(run)[2][legacy], 0.35)
        for pair, message in (
            (("tet", "ground"), r"overrides\[0\]: 'tet' given but the scene has no tet"),
            ((("tet", 0), "ground"), r"overrides\[0\]: tet body 0 given but the scene has no tet"),
        ):
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, message):
                solver_for(model(), contact_friction={"overrides": [{"pair": pair, "mu": 0.3}]})

    def test_tet_body_keys_are_checked(self):
        model, _ = tet_scene(bodies=2)
        for pair, message in (
            ((("tet", 2), "low"), r"tet body 2 is outside \[0, 2\)"),
            ((("tet", -1), "low"), r"tet body -1 is outside \[0, 2\)"),
            ((("tet", True), "low"), r"tet body True is outside \[0, 2\)"),
            ((("tet", 0), ("tet", 1)), r"between tet bodies \(tet_contact\) is frictionless"),
            ((("tet", 0), "tet"), r"between tet bodies \(tet_contact\) is frictionless"),
        ):
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, message):
                solver_for(model, contact_friction={"overrides": [{"pair": pair, "mu": 0.2}]})
        with self.assertRaisesRegex(ValueError, r"tet body 1 is outside \[0, 1\)"):
            solver_for(tet_scene()[0], contact_friction={"overrides": [{"pair": (("tet", 1), "low"), "mu": 0.2}]})
        with self.assertRaisesRegex(ValueError, r"tet body 0 given but the scene has no tet"):
            solver_for(rigid_scene()[0], contact_friction={"overrides": [{"pair": (("tet", 0), "ground"), "mu": 0.2}]})

    def test_tet_contact_stays_frictionless(self):
        """The table resolves tet-shape samples only; tet contact is frictionless and keeps the energy variational.

        With tet contact on, the energy acceptance is variational exactly when no tet-shape sample has friction.
        """
        model, _ = tet_scene(bodies=2)
        tet_contact = {"normal_stiffness": 1e6, "thickness": 1e-3}
        # Only the table's tet entry gives friction: the global coefficient and so every shape side are zero.
        run = solver_for(
            model, tet_contact=tet_contact, friction_coefficient=0.0, contact_friction={"tet": {"mu": 0.4}}
        )
        self.assertIn("tet_contact", run._coupled_config)
        self.assertIn("contact_friction", run._coupled_config)
        sources, _, mu = sample_pairs(run)
        self.assertGreater(int((sources == -1).sum()), 0)
        np.testing.assert_array_equal(mu, 0.4)
        self.assertFalse(run._conservative_energy())
        for name, options in (
            ("table at zero", {"friction_coefficient": 0.0, "contact_friction": {"tet": {"mu": 0.0}}}),
            ("global zero", {"friction_coefficient": 0.0}),
        ):
            with self.subTest(name):
                run = solver_for(model, tet_contact=tet_contact, **options)
                np.testing.assert_array_equal(sample_pairs(run)[2], 0.0)
                self.assertTrue(run._conservative_energy())
        with self.assertRaisesRegex(ValueError, r"between tet bodies \(tet_contact\) is frictionless"):
            solver_for(model, contact_friction={"overrides": [{"pair": ("tet", "tet"), "mu": 0.2}]})

    def test_tet_against_a_rigid_actor(self):
        model, shapes = tet_scene(rigid=True)
        run = solver_for(model, contact_friction={"source": "model", "combine": "min", "tet": {"mu": 0.6}})
        sources, targets, mu = sample_pairs(run)
        selected = (sources == -1) & (targets == shapes["free"])
        self.assertGreater(int(selected.sum()), 0)
        self.assertEqual(run._contact.actor_samples.pair_kinds[-1, shapes["free"]], "R-T")
        np.testing.assert_array_equal(mu[selected], float(np.float32(0.45)))

    def test_two_cables_take_their_own_coefficient(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_shape_box(-1, hx=4.0, hy=4.0, hz=H, cfg=builder.ShapeConfig(mu=0.0), label="ground")
        cables = []
        for index, mu in enumerate((0.1, 0.3)):
            ids = tuple(builder.add_particle((v, index, 0.1), (0, 0, 0), m) for v, m in enumerate((0, 1, 0.5)))
            cables.append(
                SolverMonolithic.CableInput(
                    particle_ids=ids,
                    EA=10,
                    bending=((2, 0.2), (0.2, 1)),
                    GJ=1,
                    radius=0.01,
                    linear_density=1,
                    rest_theta=(7.0, 7.2),
                    rest_director=((0, 1, 0), (0, 1, 0)),
                    fixed_theta=(False, True),
                    friction_coefficient=mu,
                )
            )
        run = solver_for(builder.finalize(device="cpu"), cable_inputs=cables, contact_friction={"source": "model"})
        sources, _targets, mu = sample_pairs(run)
        edges = run._contact.actor_samples.cable_edges
        faces = run._contact._batch.all_samples.faces.numpy()
        selected = np.flatnonzero(sources == -3)
        self.assertGreater(len(selected), 0)
        for n in selected:
            owner = 0 if int(edges[faces[n]][0]) in cables[0].particle_ids else 1
            self.assertEqual(mu[n], (0.1, 0.3)[owner])

    def test_two_cloth_inputs_against_a_shape(self):
        """Cloth-shape samples take their own input's coefficient; input 0 owns the later triangle."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_shape_box(-1, hx=4.0, hy=4.0, hz=H, cfg=builder.ShapeConfig(mu=0.0), label="ground")
        faces = []
        for sheet in range(2):
            first, face = builder.particle_count, builder.tri_count
            for position, mass in zip(((0, 0, 0.1), (1, 0, 0.1), (0, 1, 0.1)), (0, 1 / 6, 1 / 6), strict=True):
                builder.add_particle(wp.vec3(position) + wp.vec3(0, 2 * sheet, 0), wp.vec3(0.0), mass)
            builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0, tri_drag=0, tri_lift=0)
            faces.append(face)
        shells = [
            SolverMonolithic.ClothInput(
                triangle_ids=(faces[1 - i],), bending=(1, 2), thickness=0.01, surface_density=1, friction_coefficient=mu
            )
            for i, mu in enumerate((0.1, 0.3))
        ]
        run = solver_for(builder.finalize(device="cpu"), cloth_inputs=shells, contact_friction={"source": "model"})
        sources, _targets, mu = sample_pairs(run)
        triangles = run._contact._batch.all_samples.faces.numpy()
        cloth = np.flatnonzero(sources == -2)
        self.assertEqual(set(triangles[cloth].tolist()), set(faces))
        for n in cloth:
            self.assertEqual(mu[n], 0.1 if triangles[n] == faces[1] else 0.3)

    def test_fp32_rejects_an_unrepresentable_cloth_coefficient(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        shells = []
        for z in (0.0, 0.005):
            first, face = builder.particle_count, builder.tri_count
            for x, y in ((0, 0), (0.03, 0), (0, 0.03)):
                builder.add_particle(wp.vec3(x, y, z), wp.vec3(0), 0.00015)
            builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0)
            shells.append(
                SolverMonolithic.ClothInput(
                    triangle_ids=(face,), bending=(0.01, 0.01), thickness=0.01, surface_density=1
                )
            )
        with self.assertRaisesRegex(ValueError, "Unrepresentable cloth contact friction coefficient in float32"):
            solver_for(
                builder.finalize(device="cpu"),
                precision=SolverMonolithic.Precision.FP32,
                cloth_inputs=shells,
                cloth_contact={"radius": 0.02, "normal_stiffness": 1e3, "candidate_capacity": 64},
                contact_friction={"overrides": [{"pair": (("cloth", 0), ("cloth", 1)), "mu": 1e39}]},
            )

    def test_fp32_rejects_unrepresentable_coefficients(self):
        model, _shapes = rigid_scene()
        with self.assertRaisesRegex(ValueError, "Unrepresentable contact friction coefficient in float32"):
            solver_for(
                model,
                precision=SolverMonolithic.Precision.FP32,
                contact_friction={"overrides": [{"pair": ("box_low", "ground"), "mu": 1e39}]},
            )

    @staticmethod
    def _two_shells(mu=None):
        """Two parallel cloth triangles 5 mm apart and no shapes; ``mu`` is each input's own coefficient."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        shells = []
        for z in (0.0, 0.005):
            first, face = builder.particle_count, builder.tri_count
            for x, y in ((0, 0), (0.03, 0), (0, 0.03)):
                builder.add_particle(wp.vec3(x, y, z), wp.vec3(0), 0.00015)
            builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0)
            shells.append(
                SolverMonolithic.ClothInput(
                    triangle_ids=(face,),
                    bending=(0.01, 0.01),
                    thickness=0.01,
                    surface_density=1,
                    friction_coefficient=mu,
                )
            )
        config = {"radius": 0.02, "normal_stiffness": 1e3, "candidate_capacity": 64}
        return builder.finalize(device="cpu"), shells, config

    def test_cloth_friction_from_the_table_decides_energy_acceptance(self):
        """Point-cloud friction from the inputs' own coefficients, not the global one, makes the acceptance heuristic."""
        for name, own, global_mu, conservative in (
            ("inputs only", 0.3, 0.0, False),
            ("global only", 0.0, 0.3, True),
        ):
            with self.subTest(name):
                model, shells, config = self._two_shells(own)
                run = solver_for(model, cloth_inputs=shells, cloth_contact=config, friction_coefficient=global_mu)
                self.assertEqual(run._cloth_contact.friction_active, not conservative)
                self.assertEqual(run._conservative_energy(), conservative)

    def test_unreachable_cloth_override_is_rejected(self):
        model, shells, config = self._two_shells()
        option = {"overrides": [{"pair": (("cloth", 0), ("cloth", 1)), "mu": 0.2}]}
        solver_for(model, cloth_inputs=shells, cloth_contact=config, contact_friction=option)
        with self.assertRaisesRegex(ValueError, "matches no contact sample or point-cloud pair"):
            solver_for(model, cloth_inputs=shells, cloth_contact={**config, "inter": False}, contact_friction=option)


class TestContactFrictionResolverChecks(unittest.TestCase):
    """Direct resolver checks: bad sample tables and the point-cloud reachability rule."""

    @staticmethod
    def resolver(option=None, *, cloth=(), cable=()):
        from newton._src.solvers.monolithic.contact_friction import ContactFriction  # noqa: PLC0415

        model, _shapes = rigid_scene()

        class Inputs:
            pass

        Inputs.cloth, Inputs.cable = tuple(cloth), tuple(cable)
        # One tet body owning Model triangles 0-3; triangle 4 belongs to no tet body.
        resolver = ContactFriction(
            model, option, materials=Inputs, global_mu=0.5, face_tet=(0, 0, 0, 0, -1), tet_count=1
        )
        return resolver, model.shape_count

    def test_bad_sample_tables_name_the_sample(self):
        friction, shapes = self.resolver(
            cloth=({"triangle_ids": [3], "world": -1},), cable=({"particle_ids": [7, 8], "world": -1},)
        )
        edges = np.array([[7, 8, 0]])
        cases = (
            (([shapes], [0], [0]), "source"),
            (([0], [shapes], [0]), "target"),
            (([-4], [0], [0]), "source"),
            (([-2], [0], [-1]), "negative face"),
            # A valid face beside a negative one, and a negative cable edge: indexing would wrap to another input.
            (([-2, -2], [0, 0], [3, -1]), "negative face"),
            (([-3], [0], [-1]), "negative face"),
            (([-2], [0], [5]), "belongs to no cloth input"),
            (([-3], [0], [0]), "cable edge table"),
            (([-3], [0], [2]), "outside the 1 edges"),
            (([-1], [0], [4]), "triangle 4 belongs to no tet body"),
            (([-1, -1], [0, 0], [1, 7]), "sample 1: triangle 7 belongs to no tet body"),
        )
        for (sources, targets, faces), message in cases:
            with self.subTest(sources=sources, faces=faces), self.assertRaisesRegex(ValueError, message):
                friction.sample_mu(sources, targets, faces, None if message == "cable edge table" else edges)
        np.testing.assert_array_equal(friction.sample_mu([-2, -3, 0, -1], [0, 0, 1, 0], [3, 0, 0, 2], edges), 0.5)

    def test_cloth_override_needs_inter_contact_and_shared_worlds(self):
        for worlds, inter, reachable in (
            ((0, 1), True, False),
            ((0, 0), True, True),
            ((-1, 3), True, True),
            ((0, 0), False, False),
        ):
            friction, _shapes = self.resolver(
                {"overrides": [{"pair": (("cloth", 0), ("cloth", 1)), "mu": 0.2}]},
                cloth=({"triangle_ids": [0], "world": worlds[0]}, {"triangle_ids": [1], "world": worlds[1]}),
            )
            table = friction.cloth_table(inter=inter)
            with self.subTest(worlds=worlds, inter=inter):
                np.testing.assert_array_equal(table, [0.5, 0.2, 0.2, 0.5])
                if reachable:
                    friction.check_overrides()
                else:
                    with self.assertRaisesRegex(ValueError, "matches no contact sample or point-cloud pair"):
                        friction.check_overrides()


class TestContactFrictionIdentity(unittest.TestCase):
    def test_the_table_binds_states_and_checkpoints(self):
        model, _shapes = rigid_scene()

        def make(mu):
            return solver_for(model, contact_friction={"overrides": [{"pair": ("box_high", "box_low"), "mu": mu}]})

        run = make(0.3)
        state = run.create_state(dt=0.002)
        run.step(state, state, run.create_control(), dt=0.002)
        make(0.3)._states.validate(state)
        for other in (make(0.31), solver_for(model)):
            with self.subTest(other="override 0.31" if other._friction.enabled else "default"):
                with self.assertRaises(ValueError):
                    other._states.validate(state)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            run.save_checkpoint(state, path)
            target = make(0.31)
            with self.assertRaises(ValueError):
                target.load_checkpoint(target.create_state(dt=0.002), path)
            same = make(0.3)
            same.load_checkpoint(same.create_state(dt=0.002), path)


def _steps(run, *, count=3, dt=0.002):
    state = run.create_state(dt=dt)
    control = run.create_control()
    for _ in range(count):
        run.step(state, state, control, dt=dt)
        if not run.last_stats.converged:
            raise AssertionError(f"{run.last_stats.status.value}: {run.last_stats.failure_reason}")
    return state


class TestContactFrictionNumerics(unittest.TestCase):
    """A table equal to the global coefficient is the global mode bit for bit; a different pair coefficient moves
    that pair's friction and its rounding allowance exactly as a global coefficient of that value would."""

    def equivalence(self, device, precision, graph):
        model, _shapes = rigid_scene(device, mu=(0.5,) * 5)
        # Material mode also reads the Model's torsional and rolling coefficients (P9f PR3b; the ModelBuilder
        # defaults are positive); the global mode has none, so the comparison sets them to zero.
        model.shape_material_mu_torsional.zero_()
        model.shape_material_mu_rolling.zero_()
        common = {"precision": precision, "use_cuda_graph": graph}
        states = []
        for option in (None, {"source": "model"}):
            run = solver_for(model, device, friction_coefficient=0.5, contact_friction=option, **common)
            states.append(_steps(run))
        for name, value in vars(states[0]).items():
            if isinstance(value, wp.array):
                np.testing.assert_array_equal(getattr(states[1], name).numpy(), value.numpy(), err_msg=name)

    def test_uniform_table_matches_global_mode(self):
        self.equivalence("cpu", SolverMonolithic.Precision.FP64, False)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_uniform_table_matches_global_mode_cuda(self):
        self.equivalence("cuda:0", SolverMonolithic.Precision.FP32, True)

    def test_pair_coefficient_sets_friction_and_rounding(self):
        model, _shapes = rigid_scene()
        everywhere = {"overrides": [{"pair": (a, b), "mu": 0.8} for a, b in self._touching()]}
        runs = {
            "override": solver_for(model, friction_coefficient=0.5, contact_friction=everywhere),
            "global_0.8": solver_for(model, friction_coefficient=0.8),
            "global_0.5": solver_for(model, friction_coefficient=0.5),
        }
        results = {}
        for name, run in runs.items():
            state = _steps(run, count=1)
            results[name] = (state.body_q.numpy().copy(), run._complete_a.numpy().copy())
        for index, label in ((0, "positions"), (1, "rounding magnitudes")):
            with self.subTest(quantity=label):
                np.testing.assert_array_equal(results["override"][index], results["global_0.8"][index])
                self.assertFalse(np.array_equal(results["override"][index], results["global_0.5"][index]))

    def test_each_pair_moves_with_its_own_coefficient(self):
        """Three boxes on one ground with 0.2, 0.6 and 0.3: two slide at g(sin t - mu cos t), one is held.

        The batch is cut into many small chunks, so every coefficient reaches the law through the sparse chunk copy.
        """
        self.per_pair_motion("cpu", SolverMonolithic.Precision.FP64, False)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_each_pair_moves_with_its_own_coefficient_cuda(self):
        self.per_pair_motion("cuda:0", SolverMonolithic.Precision.FP32, True)

    def per_pair_motion(self, device, precision, graph):
        model, shapes, angle = boxes_on_ground(device)
        mus = (0.2, 0.6, 0.3)
        option = {"overrides": [{"pair": (f"box_{i}", "ground"), "mu": mu} for i, mu in enumerate(mus)]}
        vs, dt, steps = 0.001, 0.002, 100
        with patch.object(contact_pipeline, "CONTACT_BATCH_CAPACITY", 16):
            run = solver_for(
                model,
                device,
                friction_coefficient=0.5,
                friction_velocity_scale=vs,
                contact_friction=option,
                precision=precision,
                use_cuda_graph=graph,
            )
        self.assertLess(run._contact._batch.batch_capacity, run._contact.count)
        state, control = run.create_state(dt=dt), run.create_control()
        bodies = [int(model.shape_body.numpy()[shapes[f"box_{i}"]]) for i in range(3)]
        x = []
        for _ in range(steps):
            run.step(state, state, control, dt=dt)
            self.assertFalse(run.last_stats.rolled_back, run.last_stats.failure_reason)
            x.append(state.body_q.numpy().astype(np.float64)[bodies, 0])
        x, t = np.asarray(x), dt * np.arange(1, steps + 1)
        half = slice(steps // 2, steps)
        for i, mu in enumerate(mus):
            with self.subTest(mu=mu):
                if mu < np.tan(angle):
                    accel = 2 * np.polyfit(t[half], x[half, i], 2)[0]
                    expected = 9.81 * (np.sin(angle) - mu * np.cos(angle))
                    self.assertAlmostEqual(accel, expected, delta=0.01 * expected)
                else:
                    # Held: the box rocks while it settles (about 0.3 mm/s either way), far from the sliding boxes.
                    self.assertLess(np.abs(x[:, i] - x[0, i]).max(), 5e-4)

    def test_cloth_pairs_take_their_table_entry(self):
        """Two cloth inputs at 0.2 and 0.6 step bit for bit like a global 0.6 (max) or a global 0.2 (min)."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        triangles = []
        for z in (0.0, 0.005):
            first, face = builder.particle_count, builder.tri_count
            for x, y in ((0, 0), (0.03, 0), (0, 0.03)):
                builder.add_particle(wp.vec3(x, y, z), wp.vec3(0.05 if z else 0.0, 0.0, 0.0), 0 if z == 0 else 0.00015)
            builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0)
            triangles.append(face)
        model = builder.finalize(device="cpu")
        config = {"radius": 0.02, "normal_stiffness": 1e3, "candidate_capacity": 64, "self": False}

        def run_with(mus, global_mu, combine=None):
            shells = [
                SolverMonolithic.ClothInput(
                    triangle_ids=(face,),
                    bending=(0.01, 0.01),
                    thickness=0.01,
                    surface_density=1,
                    friction_coefficient=mu,
                )
                for face, mu in zip(triangles, mus, strict=True)
            ]
            run = solver_for(
                model,
                cloth_inputs=shells,
                cloth_contact=config,
                friction_coefficient=global_mu,
                friction_velocity_scale=0.1,
                newton_max_iterations=40,
                **({} if combine is None else {"contact_friction": {"combine": combine}}),
            )
            state = run.create_state(dt=0.001)
            for _ in range(3):
                run.step(state, state, run.create_control(), dt=0.001)
                self.assertFalse(run.last_stats.rolled_back, run.last_stats.failure_reason)
            return state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()

        for combine, value in (("max", 0.6), ("min", 0.2)):
            with self.subTest(combine=combine):
                table = run_with((0.2, 0.6), 0.5, combine)
                reference = run_with((None, None), value)
                for a, b in zip(table, reference, strict=True):
                    np.testing.assert_array_equal(a, b)

    @staticmethod
    def _touching():
        shapes = ("ground", "box_low", "box_high", "tree_a_base", "tree_a_child", "tree_b_base", "tree_b_child")
        sampled = []
        model, ids = rigid_scene()
        run = solver_for(model)
        kinds = run._contact.actor_samples.pair_kinds
        for i, a in enumerate(shapes):
            for b in shapes[i + 1 :]:
                if tuple(sorted((ids[a], ids[b]))) in kinds:
                    sampled.append((a, b))
        return sampled


class TestUnreadMaterialWarning(unittest.TestCase):
    def test_warns_once_and_only_when_reading_the_model(self):
        model, _shapes = rigid_scene(ke=5e3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            solver_for(model)
            self.assertEqual([w for w in caught if "ignored by SolverMonolithic" in str(w.message)], [])
            solver_for(model, contact_friction={"source": "model"})
            solver_for(model, contact_friction={"source": "model"})
        messages = [str(w.message) for w in caught if "ignored by SolverMonolithic" in str(w.message)]
        self.assertEqual(len(messages), 1, messages)
        self.assertIn("shape_material_ke (7 shapes)", messages[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
