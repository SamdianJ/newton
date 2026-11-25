# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check native tet precision specialization against the independent discrete oracle."""

import unittest
from itertools import product

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.tet_precision import TetObjective
from newton.tests.test_monolithic_solver_reductions import block_sum, tree_sum
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tet_fixtures import build_model
from scripts.monolithic_reference.tet_oracle import TetOracle


def test_native_objective(test, device):
    """Evaluate both dtypes, materials, mass modes and fixed-node layouts in one process."""
    for dtype, smith, consistent, fixed in product(
        (wp.float64, wp.float32), (False, True), (False, True), (False, True)
    ):
        with test.subTest(dtype=dtype, smith=smith, consistent=consistent, fixed=fixed):
            model = build_model(device, fixed=fixed, gravity=(1, -2, -9.81))
            obj = TetObjective(
                model,
                material_model="smith_log_stabilized" if smith else "kim_stable_no_log",
                mass_mode="consistent" if consistent else "lumped",
                density=wp.full(model.tet_count, 1000.0, device=device) if consistent else None,
                dtype=dtype,
            )
            vector = wp.vec3d if dtype == wp.float64 else wp.vec3
            initial = model.particle_q.numpy().astype(np.float64)
            positions = initial @ np.array([[1.12, 0.07, 0], [0.01, 0.91, 0.03], [0, 0, 1.06]]).T
            fixed_ids = model.particle_inv_mass.numpy() == 0
            positions[fixed_ids] = initial[fixed_ids]
            x, xn = (wp.array(a, dtype=vector, device=device) for a in (positions, initial))
            vn = wp.zeros_like(xn)
            forces = wp.full(model.particle_count, wp.vec3(0.002), dtype=wp.vec3, device=device)
            obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.001)
            test.assertEqual(obj.residual.dtype, vector)
            test.assertEqual(obj.parts.dtype, dtype)
            test.assertEqual(obj.min_det_f.dtype, dtype)
            test.assertEqual(int(obj.flags.numpy()[0]), 0)
            # Audit the quantized inputs and actual native dt, not unquantized originals.
            native_dt = np.float64(0.001) if dtype == wp.float64 else np.float32(0.001)
            parts, residual, _ = TetOracle(model, obj.physics).evaluate(
                x.numpy().astype(np.float64),
                xn.numpy().astype(np.float64),
                vn.numpy().astype(np.float64),
                model.gravity.numpy()[-1].astype(np.float64),
                forces.numpy(),
                float(native_dt),
            )
            tolerance = 1e-10 if dtype == wp.float64 else 2e-5
            np.testing.assert_allclose(
                obj.parts.numpy(), [parts[0], parts[1], sum(parts[2:])], atol=tolerance, rtol=tolerance
            )
            np.testing.assert_allclose(obj.residual.numpy().ravel(), residual, atol=tolerance, rtol=tolerance)
            obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.001, min_det_f_guard=2.0)
            test.assertEqual(int(obj.flags.numpy()[0]), 1)
            corrupt = x.numpy()
            corrupt[np.flatnonzero(~fixed_ids)[0], 0] = np.nan
            x.assign(corrupt)
            obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.001)
            test.assertEqual(int(obj.flags.numpy()[0]), 2)


def test_near_rest_displacement(test, device):
    """Resolve a near-rest FP32 step from its stored displacement, not from rounded positions."""
    model = build_model(device)
    initial = model.particle_q.numpy().astype(np.float32)
    free = model.particle_inv_mass.numpy() > 0
    # At a 1e-5 strain, FP32 positions resolve the step only to ~0.3% and an
    # energy formed from F loses the O(strain^2) elastic part entirely.
    step = (1e-5 * initial @ np.array([[1.0, 0.4, 0], [0.2, -0.7, 0.3], [0, 0.1, 0.5]]).T).astype(np.float32)
    step[~free] = 0.0
    for smith in (False, True):
        with test.subTest(smith=smith):
            obj = TetObjective(
                model,
                material_model="smith_log_stabilized" if smith else "kim_stable_no_log",
                mass_mode="lumped",
                dtype=wp.float32,
            )
            xn = wp.array(initial, dtype=wp.vec3, device=device)
            x = wp.array(initial + step, dtype=wp.vec3, device=device)
            displacement = wp.array(step, dtype=wp.vec3, device=device)
            vn, forces = wp.zeros_like(xn), wp.zeros_like(xn)
            obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.01, displacement=displacement)
            test.assertEqual(int(obj.flags.numpy()[0]), 0)
            exact = initial.astype(np.float64) + step.astype(np.float64)
            parts, residual, _ = TetOracle(model, obj.physics).evaluate(
                exact,
                initial.astype(np.float64),
                np.zeros_like(exact),
                np.zeros(3),
                np.zeros_like(exact),
                float(np.float32(0.01)),
            )
            # Inertia comes from the stored step and is exact to rounding. The elastic
            # part keeps an absolute strain floor of order eps32 (the FP32 product
            # Dx_n pose - I), about 5e-8 here, i.e. 0.5% of this strain.
            energy = obj.parts.numpy()
            np.testing.assert_allclose(energy[0], parts[0], rtol=1e-6)
            np.testing.assert_allclose(energy[1], parts[1], rtol=2e-2)
            test.assertEqual(energy[2], sum(parts[2:]))
            scale = np.abs(residual).max()
            np.testing.assert_allclose(obj.residual.numpy().ravel(), residual, rtol=0, atol=1e-2 * scale)


def test_rotated_rest_coverage(test, device):
    """Cover the FP32 stress rounding of an element turned without strain.

    The stress is formed from ``h = F - I``; for a pure rotation its terms are of
    the size of the rotation and cancel to zero, so the rounding follows the
    terms, not the near-zero net force.
    """
    model = build_model(device)
    rest = model.particle_q.numpy().astype(np.float64)
    axis = np.ones(3) / np.sqrt(3.0)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rotation = np.eye(3) + k + k @ k  # 90 degrees about (1, 1, 1)
    xn64 = rest @ rotation.T
    xn32 = xn64.astype(np.float32)
    free = model.particle_inv_mass.numpy() > 0
    rng = np.random.default_rng(0)
    base = 1e-4 * rng.standard_normal(rest.shape)
    steps = [(base + 1e-7 * rng.standard_normal(rest.shape)).astype(np.float32) for _ in range(16)]
    for step in steps:
        step[~free] = 0.0
    eps = float(np.finfo(np.float32).eps)
    for smith in (False, True):
        with test.subTest(smith=smith):
            objectives = {
                dtype: TetObjective(
                    model,
                    material_model="smith_log_stabilized" if smith else "kim_stable_no_log",
                    mass_mode="lumped",
                    dtype=dtype,
                )
                for dtype in (wp.float32, wp.float64)
            }
            errors, magnitudes = [], []
            for step in steps:
                results = {}
                for dtype, vector, native in ((wp.float32, wp.vec3, np.float32), (wp.float64, wp.vec3d, np.float64)):
                    obj = objectives[dtype]
                    xn = wp.array(xn32.astype(native), dtype=vector, device=device)
                    x = wp.array((xn32 + step).astype(native), dtype=vector, device=device)
                    displacement = wp.array(step.astype(native), dtype=vector, device=device)
                    vn = wp.zeros_like(xn)
                    forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
                    obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.01, displacement=displacement)
                    test.assertEqual(int(obj.flags.numpy()[0]), 0)
                    results[dtype] = (obj.residual.numpy().astype(np.float64), obj.absolute.numpy().astype(np.float64))
                errors.append(results[wp.float32][0] - results[wp.float64][0])
                magnitudes.append(results[wp.float32][1])
            jitter = np.ptp(np.array(errors), axis=0)
            allowance = 32.0 * eps * np.max(np.array(magnitudes), axis=0)
            test.assertLessEqual(float(np.max(jitter / allowance)), 1.0)


def grids(device, offsets, *, cells=(6, 5, 5), fixed=True):
    """Disconnected soft grids at the given x offsets [m]; by default 6 x 5 x 5 cells (750 tets, 252 particles) each."""
    builder = newton.ModelBuilder(gravity=(0.3, -0.2, -9.81))
    for offset in offsets:
        builder.add_soft_grid(
            pos=wp.vec3(offset, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0),
            dim_x=cells[0],
            dim_y=cells[1],
            dim_z=cells[2],
            cell_x=0.05,
            cell_y=0.04,
            cell_z=0.04,
            density=1000,
            k_mu=10000 / 2.6,
            k_lambda=10000 * 0.3 / (1.3 * 0.4),
            k_damp=0,
            fix_left=fixed,
            add_surface_mesh_edges=False,
            particle_radius=0.001,
        )
    if not fixed:
        # The grid helper assigns each node a whole cell mass; consistent mass needs the tet row sums.
        mass = np.zeros(len(builder.particle_q))
        for ids, pose in zip(builder.tet_indices, builder.tet_poses, strict=True):
            volume = 1 / (6 * np.linalg.det(np.asarray(pose, dtype=float).reshape(3, 3)))
            np.add.at(mass, list(ids), 1000 * volume / 4)
        builder.particle_mass = mass.tolist()
        builder.particle_inv_mass = (1 / mass).tolist()
    return builder.finalize(device=device)


def _evaluated(model, dtype, vector, native, *, mass_mode="lumped", phase=0.0, **options):
    """Evaluate a deformed, moving state and return the objective; ``phase`` selects the deformation."""
    density = wp.full(model.tet_count, 1000.0, device=model.device) if mass_mode == "consistent" else None
    obj = TetObjective(
        model, material_model="kim_stable_no_log", mass_mode=mass_mode, density=density, dtype=dtype, **options
    )
    initial = model.particle_q.numpy().astype(np.float64)
    free = model.particle_inv_mass.numpy() > 0
    step = 1e-3 * np.sin(37.0 * initial + np.array([0.3, 1.1, 2.3]) + phase)
    step[~free] = 0.0
    xn = wp.array(initial.astype(native), dtype=vector, device=model.device)
    x = wp.array((initial + step).astype(native), dtype=vector, device=model.device)
    velocity = 0.05 * np.cos(11.0 * initial)
    velocity[~free] = 0.0
    vn = wp.array(velocity.astype(native), dtype=vector, device=model.device)
    forces = wp.full(model.particle_count, wp.vec3(0.002, -0.001, 0.003), dtype=wp.vec3, device=model.device)
    obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.001)
    if int(obj.flags.numpy()[0]):
        raise AssertionError("The fixture state must be a valid tet candidate")
    return obj


def _tree_parts(particle, element):
    """The three energy parts from per-particle and per-element terms, summed in the fixed tree."""
    inertia = particle.dtype.type(tree_sum(particle[0]) + tree_sum(element[0]))
    return np.array([inertia, tree_sum(element[1]), tree_sum(particle[1])], dtype=particle.dtype)


PRECISIONS = ((wp.float64, wp.vec3d, np.float64), (wp.float32, wp.vec3, np.float32))


PHASES = (0.0, 0.7, 1.9)


def _bodies(device, offsets, mass_mode):
    """Consistent mass needs the builder's masses on every particle, so those bodies have no fixed face."""
    return grids(device, offsets, fixed=mass_mode == "lumped")


def test_energy_sum_order(test, device):
    """The energy parts follow the fixed tree of the world's particles and elements, not the device's order."""
    for (dtype, vector, native), mass_mode in product(PRECISIONS, ("lumped", "consistent")):
        model = _bodies(device, [0.0], mass_mode)
        # One deformation may give a plain left-to-right sum the same bits by chance.
        separated = False
        for phase in PHASES:
            with test.subTest(dtype=native.__name__, mass_mode=mass_mode, phase=phase):
                obj = _evaluated(model, dtype, vector, native, mass_mode=mass_mode, phase=phase)
                particle, element = obj._particle_parts.numpy(), obj._element_parts.numpy()
                test.assertGreater(particle.shape[1], 128)
                test.assertGreater(element.shape[1], 128)
                # Consistent mass puts the inertia on the elements, lumped mass on the particles.
                test.assertEqual(bool(element[0].any()), mass_mode == "consistent")
                parts = obj.parts.numpy()
                test.assertEqual(parts.shape, (3,))
                test.assertEqual(parts.tobytes(), _tree_parts(particle, element).tobytes())
                plain = native(0)
                for value in element[1]:
                    plain = native(plain + value)
                separated |= plain.tobytes() != tree_sum(element[1]).tobytes()
        with test.subTest(dtype=native.__name__, mass_mode=mass_mode):
            test.assertTrue(separated)


def test_energy_sum_worlds(test, device):
    """Two tet bodies evaluated as two worlds give each world the energy parts it has alone."""
    offsets = (0.0, 0.7)
    for (dtype, vector, native), mass_mode in product(PRECISIONS, ("lumped", "consistent")):
        both = _bodies(device, offsets, mass_mode)
        tets, particles = both.tet_count // 2, both.particle_count // 2
        worlds = np.repeat(np.arange(2), tets).astype(np.int32)
        # Two orders the solver must not use: chunks aligned to the batch, and the chunk sums reversed.
        # Each must differ from the second world's own tree on at least one sum of one deformation (its
        # elements start at 750 and its particles at 216 or 252, none a multiple of the chunk).
        separated = {"batch-aligned chunks": False, "reversed chunk sums": False}
        for phase in PHASES:
            with test.subTest(dtype=native.__name__, mass_mode=mass_mode, phase=phase):
                options = {"mass_mode": mass_mode, "phase": phase}
                batch = _evaluated(both, dtype, vector, native, tet_world=worlds, world_count=2, **options)
                parts = batch.parts.numpy()
                test.assertEqual(parts.shape, (6,))
                ids = batch.ids.numpy()
                element = batch._element_parts.numpy()
                for world, offset in enumerate(offsets):
                    solo = _evaluated(_bodies(device, [offset], mass_mode), dtype, vector, native, **options)
                    mine = ids // particles == world
                    # The per-particle and per-element terms of a world do not depend on the other world.
                    np.testing.assert_array_equal(batch._particle_parts.numpy()[:, mine], solo._particle_parts.numpy())
                    np.testing.assert_array_equal(element[:, worlds == world], solo._element_parts.numpy())
                    test.assertEqual(parts[3 * world : 3 * world + 3].tobytes(), solo.parts.numpy().tobytes())
                    # With consistent mass every world's element inertia is nonzero and enters its own inertia part.
                    test.assertEqual(bool(element[0, worlds == world].any()), mass_mode == "consistent")
                test.assertFalse(np.array_equal(parts[:3], parts[3:]))
                # Every nonzero sum of the second world counts: a single sum of a few chunks can give a
                # wrong order the same bits by chance.
                particle = batch._particle_parts.numpy()
                tets_2, particles_2 = np.flatnonzero(worlds == 1), np.flatnonzero(ids // particles == 1)
                for terms, positions in ((element, tets_2), (particle, particles_2)):
                    for values in terms[:, positions]:
                        if not values.any():
                            continue
                        expected = tree_sum(values).tobytes()
                        separated["batch-aligned chunks"] |= expected != block_sum(values, positions).tobytes()
                        separated["reversed chunk sums"] |= expected != tree_sum(values, reverse=True).tobytes()
        with test.subTest(dtype=native.__name__, mass_mode=mass_mode):
            test.assertEqual(separated, dict.fromkeys(separated, True))
    both = grids(device, offsets)
    worlds = np.repeat(np.arange(2), both.tet_count // 2).astype(np.int32)
    # A particle shared by tets of two worlds has no world.
    shared = worlds.copy()
    shared[0] = 1
    with test.assertRaisesRegex(ValueError, "belongs to tets of worlds 0 and 1"):
        TetObjective(both, material_model="kim_stable_no_log", mass_mode="lumped", tet_world=shared, world_count=2)


def test_input_rejection(test, device):
    """Reject mixed coordinates and unrepresentable native timesteps before changing scratch."""
    model = build_model(device)
    obj = TetObjective(model, material_model="kim_stable_no_log", mass_mode="lumped", dtype=wp.float32)
    x = wp.array(model.particle_q.numpy(), dtype=wp.vec3, device=device)
    vn = wp.zeros_like(x)
    forces = wp.zeros_like(x)
    obj.parts.fill_(17.0)
    for dt in (1e-50, 1e40):
        with test.assertRaises(ValueError):
            obj.evaluate(x, x, vn, forces, model.gravity, dt=dt)
        np.testing.assert_array_equal(obj.parts.numpy(), [17.0] * 3)
    with test.assertRaises(ValueError):
        obj.evaluate(wp.array(x.numpy(), dtype=wp.vec3d, device=device), x, vn, forces, model.gravity, dt=0.001)
    np.testing.assert_array_equal(obj.parts.numpy(), [17.0] * 3)
    with test.assertRaises(ValueError):
        TetObjective(model, material_model="kim_stable_no_log", mass_mode="lumped", dtype=wp.float16)


def test_graph_replay(test, device):
    """Capture each native specialization and replay after changing candidate values."""
    model = build_model(device)
    for dtype, vector in ((wp.float64, wp.vec3d), (wp.float32, wp.vec3)):
        obj = TetObjective(model, material_model="smith_log_stabilized", mass_mode="lumped", dtype=dtype)
        xn = wp.array(model.particle_q.numpy(), dtype=vector, device=device)
        x, vn = wp.clone(xn), wp.zeros_like(xn)
        forces = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.001)
        with wp.ScopedCapture(device=device) as capture:
            obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.001)
        x.assign(x.numpy() * 1.01)
        wp.capture_launch(capture.graph)
        captured_parts, captured_residual = obj.parts.numpy(), obj.residual.numpy()
        test.assertEqual(int(obj.flags.numpy()[0]), 0)
        obj.evaluate(x, xn, vn, forces, model.gravity, dt=0.001)
        np.testing.assert_array_equal(obj.parts.numpy(), captured_parts)
        np.testing.assert_array_equal(obj.residual.numpy(), captured_residual)


class TestTetPrecision(unittest.TestCase):
    pass


for _device in get_test_devices():
    add_function_test(TestTetPrecision, "test_native_objective", test_native_objective, devices=[_device])
    add_function_test(TestTetPrecision, "test_near_rest_displacement", test_near_rest_displacement, devices=[_device])
    add_function_test(TestTetPrecision, "test_rotated_rest_coverage", test_rotated_rest_coverage, devices=[_device])
    add_function_test(TestTetPrecision, "test_input_rejection", test_input_rejection, devices=[_device])
    add_function_test(TestTetPrecision, "test_energy_sum_order", test_energy_sum_order, devices=[_device])
    add_function_test(TestTetPrecision, "test_energy_sum_worlds", test_energy_sum_worlds, devices=[_device])
    if _device.is_cuda:
        add_function_test(TestTetPrecision, "test_graph_replay", test_graph_replay, devices=[_device])


if __name__ == "__main__":
    unittest.main()
