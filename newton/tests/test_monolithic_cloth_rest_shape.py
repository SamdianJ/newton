# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A cloth rest shape apart from its start, and the forces of its clamps, against closed solutions and balances."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.material_usd import export_materials_usd
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.cloth_oracle import orthotropic_pull

DENSITY = 0.2


def grid(columns, rows, cell):
    """Points of a flat grid and its triangles with parallel diagonals."""
    x, y = np.meshgrid(cell * np.arange(columns + 1), cell * np.arange(rows + 1))
    n = columns + 1
    corner = np.array([j * n + i for j in range(rows) for i in range(columns)])
    faces = np.stack([corner, corner + 1, corner + n + 1, corner, corner + n + 1, corner + n], axis=1)
    return np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], faces.reshape(-1, 3)


def cloth(rest, faces, start, fixed, *, gravity=0.0, device=None, sphere=None, **values):
    """A solver for a sheet with the shape ``rest`` that starts at ``start``, and its Model."""
    builder = newton.ModelBuilder(gravity=(0, 0, -gravity))
    corners = rest[faces]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    mass = np.bincount(faces.ravel(), np.repeat(area * DENSITY / 3, 3))
    for point, value, held in zip(start, mass, fixed, strict=True):
        builder.add_particle(wp.vec3(*map(float, point)), wp.vec3(), 0.0 if held else float(value))
    for face in faces:
        builder.add_triangle(*map(int, face), tri_ke=0, tri_ka=0, tri_kd=0, tri_drag=0, tri_lift=0)
    if sphere is not None:
        builder.add_shape_sphere(-1, xform=wp.transform(wp.vec3(*sphere[:3]), wp.quat_identity()), radius=sphere[3])
    values = {
        "triangle_ids": tuple(range(len(faces))),
        "membrane_stiffness": (200.0, 100.0, 0.0, 30.0),
        "warp": (1.0, 0.0, 0.0),
        "bending": (1e-5, 2e-5),
        "thickness": 1e-3,
        "surface_density": DENSITY,
    } | values
    model = builder.finalize(device=device)
    return model, values


def solver_of(model, values, **options):
    return SolverMonolithic(
        model,
        cloth_inputs=[SolverMonolithic.ClothInput(**values)],
        precision="fp32" if model.device.is_cuda else "fp64",
        use_cuda_graph=model.device.is_cuda,
        pcg_mode="production",
        friction_velocity_scale=0.1,
        **options,
    )


def _is_array(value):
    return isinstance(value, wp.array)


def run(solver, steps, dt):
    state, control = solver.create_state(dt=dt), solver.create_control()
    for _ in range(steps):
        solver.step(state, state, control, dt=dt)
        if not solver.last_stats.converged:
            raise AssertionError(solver.last_stats.failure_reason)
    return state


def test_stretched_start(test, device):
    """A strip that starts 4 % longer than its rest shape pulls on both clamps as the exact uniform state does. The
    rest shape lies elsewhere and turned, its warp with it, and the vertices are numbered at random."""
    rest, faces = grid(4, 2, 0.02)
    order = np.random.default_rng(3).permutation(len(rest))
    rest, faces = rest[order], np.argsort(order)[faces]
    fixed = np.isin(rest[:, 0].round(6), (0, 0.08))
    turn = np.array(wp.quat_to_matrix(wp.quat_rpy(0.4, -0.7, 1.1)), dtype=float).reshape(3, 3)
    model, values = cloth(rest, faces, rest * [1.04, 1, 1], fixed, device=device)
    solver = solver_of(model, {**values, "rest_positions": rest @ turn.T + [0.3, 0.1, -0.2], "warp": turn[:, 0]})
    forces = solver.get_cloth_clamp_forces(run(solver, 2, 0.01))
    # The tension [N/m] at which the oracle stretches the strip by 4 %.
    low, high = 0.0, 40.0
    for _ in range(40):
        middle = (low + high) / 2
        stretch = orthotropic_pull(values["membrane_stiffness"], 0.0, middle)[0]
        low, high = (middle, high) if stretch < 1.04 else (low, middle)
    pull = low * 0.04
    test.assertGreater(pull, 0.3)
    right = rest[:, 0] > 0.07
    np.testing.assert_allclose(forces[right].sum(axis=0), [pull, 0, 0], atol=1e-3 * pull)
    np.testing.assert_allclose(forces[fixed & ~right].sum(axis=0), [-pull, 0, 0], atol=1e-3 * pull)
    np.testing.assert_array_equal(forces[~fixed], 0)
    test.assertEqual(forces.shape, (model.particle_count, 3))


def test_moved_start_is_at_rest(test, device):
    """Only the shape counts: a sheet that starts turned and shifted from its curved rest shape stays, and one whose
    rest is flat opens."""
    flat, faces = grid(4, 2, 0.02)
    turn = np.array(wp.quat_to_matrix(wp.quat_rpy(0.4, -0.7, 1.1)), dtype=float).reshape(3, 3)
    bend = np.arange(5) * 0.4 - 0.2  # The angle of each column's edge; all edges keep their length.
    curve = np.r_[[[0.0, 0.0]], np.cumsum(0.02 * np.c_[np.cos(bend), np.sin(bend)], axis=0)][:5]
    column = np.round(flat[:, 0] / 0.02).astype(int)
    arc = np.c_[curve[column, 0], flat[:, 1], curve[column, 1]]
    start, fixed = arc @ turn.T + [0.1, -0.2, 0.3], np.arange(len(flat)) == 0
    moves, clamps = [], []
    for rest in (arc, flat):
        model, values = cloth(rest, faces, start, fixed, device=device)
        solver = solver_of(model, {**values, "rest_positions": rest, "warp": rest[1] - rest[0]})
        state = run(solver, 3, 0.01)
        moves.append(np.abs(state.particle_q.numpy() - start).max())
        clamps.append(np.abs(solver.get_cloth_clamp_forces(state)).max())
    test.assertLess(clamps[0], 0.05 * clamps[1])
    test.assertLess(moves[0], 1e-6)
    test.assertGreater(moves[1], 1e-3)


def drag_force(state, faces, areas, drag, dt):
    """The sum [N] of the air drag on the triangles in the step of ``dt`` that ended with ``state``."""
    x, v = state.particle_q.numpy().astype(float), state.particle_qd.numpy().astype(float)
    corners, velocity = (x - v * dt)[faces], v[faces].mean(axis=1)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    across = np.sum(velocity * normal, axis=1)[:, None] * normal
    parts = (across, velocity - across)
    return -sum(k * areas @ (np.linalg.norm(part, axis=1)[:, None] * part) for k, part in zip(drag, parts, strict=True))


def test_clamps_balance_the_sheet(test, device):
    """Clamp, weight, air and a sphere that also touches fixed vertices add up to the change of momentum."""
    rest, faces = grid(4, 2, 0.02)
    fixed, drag, dt = rest[:, 0] < 1e-6, (5.0, 0.5), 0.004
    for sphere in (None, (0.01, 0.02, -0.05, 0.0499)):
        model, values = cloth(rest, faces, rest, fixed, gravity=9.81, device=device, sphere=sphere)
        solver = solver_of(model, {**values, "bending_damping": 0.02, "membrane_damping": 1e-3, "air_drag": drag})
        state = run(solver, 5, dt)
        old = state.particle_qd.numpy().astype(float)
        solver.step(state, state, solver.create_control(), dt=dt)
        test.assertTrue(solver.last_stats.converged)
        areas = np.full(len(faces), 0.02**2 / 2)
        weight = 9.81 * DENSITY * areas.sum()
        contact = solver.get_contact_forces(state).particle_force.astype(float)
        air = drag_force(state, faces, areas, drag, dt)
        clamp = solver.get_cloth_clamp_forces(state)
        momentum = model.particle_mass.numpy() @ (state.particle_qd.numpy() - old) / dt
        total = clamp.sum(axis=0) + contact.sum(axis=0) + air - [0, 0, weight]
        np.testing.assert_allclose(total, momentum, atol=2e-3 * weight)
        if sphere is None:
            test.assertGreater(np.linalg.norm(air), 0.02 * weight)
        else:
            test.assertGreater(contact[fixed][:, 2].sum(), 0.02 * weight)


def test_checkpoint_carries_each_material_input(test, device):
    """A sheet with a rest shape of its own, with other stiffnesses or with damping goes on from a checkpoint bit for
    bit, and a sheet without that input refuses the checkpoint."""
    rest, faces = grid(4, 2, 0.02)
    for name, stretch, given in (
        ("rest shape", 1.02, {"rest_positions": rest}),
        (
            "stiffnesses",
            1.0,
            {
                "membrane_stiffness": (150.0, 80.0, 20.0, 30.0),
                "warp": (1.0, 0.5, 0.0),
                "bending": (4e-5, 2e-5, 5e-6, 1e-5),
            },
        ),
        ("damping", 1.0, {"membrane_damping": 5e-3, "bending_damping": 0.02, "air_drag": (1.0, 0.1)}),
    ):
        with test.subTest(name), tempfile.TemporaryDirectory() as directory:
            start = rest * [stretch, 1 / stretch, 1]
            model, values = cloth(rest, faces, start, rest[:, 0] < 1e-6, gravity=9.81, device=device)
            solver, other = (solver_of(model, {**values, **given}) for _ in range(2))
            state, control = run(solver, 3, 5e-3), solver.create_control()
            path = Path(directory) / "sheet.npz"
            solver.save_checkpoint(state, path)
            restored = other.create_state(dt=5e-3)
            other.load_checkpoint(restored, path)
            for _ in range(3):
                for one, at in ((solver, state), (other, restored)):
                    one.step(at, at, control, dt=5e-3)
                    test.assertTrue(one.last_stats.converged, one.last_stats.failure_reason)
                for field in ("particle_q", "particle_qd"):
                    left, right = (getattr(at, field).numpy().tobytes() for at in (state, restored))
                    test.assertEqual(left, right)
            without = solver_of(model, values)
            with test.assertRaisesRegex(ValueError, "Incompatible articulation state configuration"):
                without.load_checkpoint(without.create_state(dt=5e-3), path)


class TestClothRestShape(unittest.TestCase):
    """The solver runs."""

    def test_same_shape_changes_nothing(self):
        """The Model positions given as the rest shape are the default, bit for bit."""
        rest, faces = grid(4, 2, 0.02)
        found = []
        for given in ({}, {"rest_positions": rest.astype(np.float32)}):
            model, values = cloth(
                rest, faces, rest, rest[:, 0] < 1e-6, gravity=9.81, device="cpu", sphere=(0, 0, -1, 0.9)
            )
            solver = solver_of(model, values | given)
            found.append(run(solver, 3, 0.004).particle_q.numpy())
        np.testing.assert_array_equal(*found)

    def test_contact_weights_follow_the_rest_shape(self):
        rest, faces = grid(4, 2, 0.02)
        model, values = cloth(rest, faces, rest * [1.5, 1, 1], rest[:, 0] < 1e-6, device="cpu", sphere=(0, 0, -1, 0.9))
        solver = solver_of(model, {**values, "rest_positions": rest})
        np.testing.assert_allclose(solver._contact.actor_samples.weights, 0.02**2 / 6, rtol=1e-12)

    def test_self_contact_exclusion_follows_the_rest_shape(self):
        """Neighbors are told from other parts of the sheet in the rest shape, not in a start that is folded."""
        rest, faces = grid(4, 2, 0.02)
        model, values = cloth(rest, faces, rest * [0.8, 1, 1], rest[:, 0] < 1e-6, device="cpu")
        contact = {"radius": 0.005, "normal_stiffness": 1e3, "candidate_capacity": 512}
        solver = solver_of(model, {**values, "rest_positions": rest}, cloth_contact=contact)
        np.testing.assert_array_equal(solver._cloth_contact.reference.numpy(), rest)

    def test_reading_the_forces_changes_no_solution(self):
        """The arrays of the solve stay as they are, and so does the path of the sheet."""
        rest, faces = grid(4, 2, 0.02)
        model, values = cloth(rest, faces, rest * [1.02, 1, 1], rest[:, 0] < 1e-6, gravity=9.81, device="cpu")
        values |= {"rest_positions": rest, "bending_damping": 0.02, "membrane_damping": 1e-3, "air_drag": (5.0, 0.5)}
        ends = []
        for reads in (False, True):
            solver = solver_of(model, values)
            state, control = solver.create_state(dt=0.004), solver.create_control()
            for _ in range(4):
                solver.step(state, state, control, dt=0.004)
                if reads:
                    kept = [(a, a.numpy().copy()) for a in vars(solver._cloth_batch.objective).values() if _is_array(a)]
                    self.assertGreater(len(kept), 5)
                    solver.get_cloth_clamp_forces(state)
                    solver.get_cloth_dissipation(state)
                    for array, before in kept:
                        np.testing.assert_array_equal(array.numpy(), before)
            ends.append(state.particle_q.numpy())
        np.testing.assert_array_equal(*ends)

    def test_errors_name_the_start(self):
        rest, faces = grid(4, 2, 0.02)
        folded = np.where(rest[:, :1] > 0.05, rest * [-1, 1, 1] + [0.08, 0, 0], rest)
        held = rest[:, 0] < 1e-6
        model, values = cloth(rest, faces, folded, held, device="cpu")
        with self.assertRaisesRegex(ValueError, "Cloth state has an edge folded flat"):
            solver_of(model, {**values, "rest_positions": rest}).create_state(dt=0.01)

    def test_a_degenerate_triangle_has_no_forces(self):
        """The elements leave out a triangle without area; the forces do not go on without it."""
        rest, faces = grid(4, 2, 0.02)
        solver = solver_of(*cloth(rest, faces, rest, rest[:, 0] < 1e-6, device="cpu"))
        state, nothing = solver.create_state(dt=0.01), np.zeros((len(rest), 3))
        state.particle_q.assign(rest * [0, 1, 1])
        with self.assertRaisesRegex(ValueError, r"cloth_inputs\[0\] has a degenerate triangle"):
            solver._cloth_batch.held_forces(state.particle_q, state.particle_qd, 0.01, nothing[:1], nothing)

    def test_inputs(self):
        rest, faces = grid(4, 2, 0.02)
        model, values = cloth(rest, faces, rest * [1.04, 1, 1], rest[:, 0] < 1e-6, device="cpu")
        name = r"cloth_inputs\[0\] rest_positions requires one "
        for wrong, message in (
            (rest[:-1], name + "finite 3D position for each of the 15 vertices"),
            (rest[:, :2], name + "finite 3D position for each of the 15 vertices"),
            (rest * [np.nan, 1, 1], name + "finite 3D position for each of the 15 vertices"),
            ("flat", name + "3D position per vertex"),
            (rest * [0, 1, 1], "nondegenerate reference triangles"),
            (None, "mass must match material reference"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                solver_of(model, {**values, "rest_positions": wrong})
        solver = solver_of(model, {**values, "rest_positions": rest})
        with self.assertRaisesRegex(ValueError, "no clamp forces"):
            solver.get_cloth_clamp_forces(solver.create_state(dt=0.01))

    def test_usd_names_the_rest_shape(self):
        rest, faces = grid(2, 1, 0.02)
        model, values = cloth(rest, faces, rest * [1.04, 1, 1], rest[:, 0] < 1e-6, device="cpu")
        model.tri_materials.assign(np.tile([50.0, 20.0, 0, 0, 0], (len(faces), 1)).astype(np.float32))
        plain = {k: v for k, v in values.items() if k not in ("membrane_stiffness", "warp")}
        given = SolverMonolithic.ClothInput(**plain, rest_positions=rest)
        with self.assertRaisesRegex(ValueError, "rest shape apart from its start"):
            export_materials_usd("unused.usda", model, cloth_inputs=[given])


for _device in get_test_devices():
    for _test in (
        test_stretched_start,
        test_moved_start_is_at_rest,
        test_clamps_balance_the_sheet,
        test_checkpoint_carries_each_material_input,
    ):
        add_function_test(TestClothRestShape, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
