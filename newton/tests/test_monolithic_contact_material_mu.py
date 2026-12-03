# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-shape and per-pair friction coefficients of the coupled contact (``contact_friction``, P9f PR2)."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import warp as wp

import newton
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
            cloth = ({"friction_coefficient": np.float64(0.2), "triangle_ids": [0]}, {"triangle_ids": [1]})
            cable = ()

        for rule, override, expected in (
            ("max", None, [0.2, 0.6, 0.6, 0.6]),
            ("min", None, [0.2, 0.2, 0.2, 0.6]),
            ("max", 0.35, [0.2, 0.35, 0.35, 0.6]),
        ):
            option = {"combine": rule}
            if override is not None:
                option["overrides"] = [{"pair": (("cloth", 1), ("cloth", 0)), "mu": override}]
            friction = ContactFriction(model, option, materials=Inputs, global_mu=0.6, has_tet=False)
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
