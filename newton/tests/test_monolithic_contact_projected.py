# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact force by projected area (``alignment_policy="projected"``).

Every sample's share of the source surface is weighted by ``max(0, -a)``, ``a`` the unit dot product of its normal
and the target's distance gradient at the step start. On a flat target the normal force is then the stiffness times
the overlap volume, whatever the shape of the source; ``"guard"`` also counts the walls, and all of an inclined face.
"""

import unittest
from typing import Any

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact import _freeze_orientation, _geometry_type, _law, _response, _slip_history
from newton._src.solvers.monolithic.contact_roundoff import projected_weight_magnitude
from newton._src.solvers.monolithic.contact_smoothing import ALIGNMENT_POLICIES, projected_weight
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf
from newton.tests.test_monolithic_contact_actor_pairs import native_batch, perturb, physical, query
from newton.tests.test_monolithic_contact_guard_crossing import law_flags, start_flags
from newton.tests.test_monolithic_solver_actor_contacts import contact_scene, contact_solver, contact_state
from newton.tests.unittest_utils import add_function_test, get_test_devices

GUARD, PROJECTED = ALIGNMENT_POLICIES.index("guard"), ALIGNMENT_POLICIES.index("projected")
PRECISIONS = {"fp32": (wp.float32, wp.vec3f, np.float32), "fp64": (wp.float64, wp.vec3d, np.float64)}
G = 9.81


def sample_law(
    device,
    precision,
    alignments,
    policy,
    *,
    current=None,
    friction=0.4,
    length=1.0,
    start_distance=-1e-3,
    uncertified=0,
):
    """The law of hand-built samples 1 mm deep with a slip, unit area and stiffness: energies, forces and weights.

    Their step-start normals have the unit dot products ``alignments`` with a target gradient of ``length`` along z;
    ``current`` are those of the iterate. A sample may start the step at another distance, or uncertified. Also
    returns the step-start geometry and the flag code."""
    dtype, vector, native = PRECISIONS[precision]
    n, eps = len(alignments), dtype(np.finfo(native).eps)

    def geometry(values):
        a = np.asarray(values, dtype=np.float64)
        result = _geometry_type(dtype)()
        for name, value in (
            ("y", [0.0, 0.0, -1e-3]),
            ("slip", [3e-6, -2e-6, 0.0]),
            ("gradient", [0.0, 0.0, length]),
            ("gradient_magnitude", [0.0, 0.0, 3.0]),
            ("normal_magnitude", [2.0, 0.0, 2.0]),
            ("slip_magnitude", [0.0, 0.0, 0.0]),
        ):
            setattr(result, name, wp.array(np.tile(value, (n, 1)), dtype=vector, device=device))
        normals = np.stack([np.sqrt(1 - a * a), np.zeros(n), a], axis=1)
        result.soft_normal = wp.array(normals, dtype=vector, device=device)
        result.distance = wp.full(n, -1e-3, dtype=dtype, device=device)
        result.uncertified = wp.zeros(n, dtype=int, device=device)
        for name in ("orientation", "orientation_magnitude", "orientation_condition", "field_magnitude"):
            setattr(result, name, wp.zeros(n, dtype=dtype, device=device))
        return result

    start = geometry(alignments)
    count = wp.array([n], dtype=int, device=device)
    if policy != GUARD:
        wp.launch(_freeze_orientation, n, [start, dtype(0.0), eps, count, policy], device=device)
    iterate = geometry(alignments if current is None else current)
    start.distance.fill_(start_distance)
    start.uncertified.fill_(uncertified)
    flags, ints = wp.zeros(3, dtype=int, device=device), wp.zeros(n, dtype=int, device=device)
    ones, zeros = wp.ones(n, dtype=dtype, device=device), wp.zeros(n, dtype=dtype, device=device)
    pairs, forces = (lambda: wp.zeros((n, 2), dtype=dtype, device=device)), wp.zeros(n, dtype=vector, device=device)
    energy, response = pairs(), _response(dtype, n, device)
    declared = set(_law.overloads)
    wp.launch(
        _law,
        n,
        [
            iterate, start, ints, zeros, ones, dtype(0.0), ones, dtype(0.0),
            wp.full(n, friction, dtype=dtype, device=device), dtype(1e-5), policy, flags, energy,
            wp.empty(0, dtype=dtype, device=device), wp.zeros_like(forces), wp.zeros_like(forces),
            wp.zeros((n, 3), dtype=dtype, device=device), forces, wp.zeros((n, 4), dtype=dtype, device=device),
            wp.zeros(n, dtype=int, device=device), 3, 0, zeros, ints, ints, wp.empty(0, dtype=vector, device=device),
            count, response, pairs(), pairs(), eps, wp.empty(0, dtype=wp.uint64, device=device),
            _slip_history(dtype, 0, device),
        ],
        device=device,
    )  # fmt: skip
    if set(_law.overloads) != declared:
        raise AssertionError("_law launched with undeclared types")
    return energy.numpy(), forces.numpy(), response.orientation.numpy(), start, int(flags.numpy()[0])


def test_weight_scales_the_whole_term(test, device):
    """Normal and friction force and energy of a sample are those of the guarded law times ``max(0, -a)``."""
    alignments = np.array([-1.0, -0.8, -0.3, -1e-3, 0.0, 1e-3, 0.4])
    for precision, (_dtype, _vector, native) in PRECISIONS.items():
        with test.subTest(precision=precision):
            tolerance = 8 * np.finfo(native).eps
            full = sample_law(device, precision, alignments, GUARD)
            energy, force, weight, _start, code = sample_law(device, precision, alignments, PROJECTED)
            test.assertEqual((full[-1], code), (0, 0))
            expected = np.maximum(0.0, -alignments)
            np.testing.assert_allclose(weight, expected, rtol=0, atol=tolerance)
            for actual, reference in ((energy, full[0]), (force, full[1])):
                test.assertGreater(np.abs(reference).min(axis=0).max(), 0)
                scale = np.abs(reference).max(axis=0)
                np.testing.assert_allclose(
                    actual / scale, expected[:, None] * reference / scale, rtol=0, atol=tolerance
                )
            # A sample that faces the target squarely keeps every bit of the guarded law, and a wall carries nothing.
            for actual, reference in ((energy, full[0]), (force, full[1])):
                np.testing.assert_array_equal(actual[0], reference[0])
                np.testing.assert_array_equal(actual[alignments >= 0], 0.0)
            # A field that is not a distance has a gradient of another length; the weight takes its direction only.
            full = sample_law(device, precision, alignments, GUARD, friction=0.0, length=0.5)
            _energy, force, weight, *_ = sample_law(device, precision, alignments, PROJECTED, friction=0.0, length=0.5)
            np.testing.assert_allclose(weight, expected, rtol=0, atol=tolerance)
            np.testing.assert_allclose(
                force, expected[:, None] * full[1], rtol=0, atol=tolerance * np.abs(full[1]).max()
            )


def test_weight_belongs_to_the_step_start(test, device):
    """A normal that turns within the step changes neither force nor energy."""
    alignments = np.array([-1.0, -0.6, 0.0, 0.3])
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            fixed = sample_law(device, precision, alignments, PROJECTED)
            turned = sample_law(device, precision, alignments, PROJECTED, current=[-0.2, 0.5, -1.0, -0.4])
            for actual, reference in zip(turned[:3], fixed[:3], strict=True):
                np.testing.assert_array_equal(actual, reference)


def test_the_step_start_must_have_a_field(test, device):
    """A sample that was apart and uncertified at the step start has no weight: loaded, it fails the step."""
    for precision in PRECISIONS:
        for policy, code in ((GUARD, 0), (PROJECTED, 5)):
            with test.subTest(precision=precision, policy=ALIGNMENT_POLICIES[policy]):
                for uncertified in (0, 1):
                    result = sample_law(
                        device, precision, [-1.0, -0.5], policy, start_distance=1e-3, uncertified=uncertified
                    )
                    test.assertEqual(result[-1], code * uncertified)


def test_the_step_start_records_the_rounding(test, device):
    """The step start stores the rounding of this weight, bounded through a = 0, and not that of a mask."""
    alignments = np.array([-1.0, -0.6, 0.0, 0.3])
    for precision, (dtype, _vector, native) in PRECISIONS.items():
        with test.subTest(precision=precision):
            start = sample_law(device, precision, alignments, PROJECTED)[3]
            values = wp.empty((len(alignments), 3), dtype=dtype, device=device)
            fields = (start.gradient, start.soft_normal, start.gradient_magnitude, start.normal_magnitude)
            wp.launch(_weights, len(alignments), [*fields, dtype(np.finfo(native).eps), values], device=device)
            expected = values.numpy()
            np.testing.assert_array_equal(start.orientation.numpy(), expected[:, 0])
            np.testing.assert_array_equal(start.orientation_magnitude.numpy(), expected[:, 1])
            np.testing.assert_array_equal(start.orientation_condition.numpy(), expected[:, 2])
            test.assertGreater(float(expected[2, 1]), 1.0)
            test.assertLess(float(expected[:, 1].max()), 100.0)
            test.assertEqual(float(expected[3, 1]), 0.0)


def test_crossings_are_rejected(test, device):
    """A penetrating sample whose target faces its own way is invalid geometry, as under "guard" and unlike "frozen"."""
    for precision in PRECISIONS:
        for alignment, crossing in ((0.8, True), (0.56, True), (0.54, False), (-0.5, False)):
            with test.subTest(precision=precision, alignment=alignment):
                for flags in (start_flags, law_flags):
                    for policy in ALIGNMENT_POLICIES:
                        code = flags(device, precision, 1.0, alignment, policy=ALIGNMENT_POLICIES.index(policy))[0]
                        rejects = crossing and policy in ("guard", "projected")
                        test.assertEqual(code, 2 if rejects else 0, policy)


@wp.kernel
def _weights(
    gradients: wp.array[Any],
    normals: wp.array[Any],
    gradient_magnitudes: wp.array[Any],
    normal_magnitudes: wp.array[Any],
    eps: Any,
    values: wp.array2d[Any],
):
    i = wp.tid()
    values[i, 0] = projected_weight(wp.dot(normals[i], gradients[i] / wp.length(gradients[i])))
    magnitude, condition = projected_weight_magnitude(
        gradients[i], normals[i], gradient_magnitudes[i], normal_magnitudes[i], eps
    )
    values[i, 1] = magnitude
    values[i, 2] = condition


def test_rounding_covers_the_weight(test, device):
    """The magnitude of the weight covers its evaluation and the stated input errors, through a = 0 too."""
    rng = np.random.default_rng(5)
    count = 4000
    exact_g = rng.normal(size=(count, 3)) * np.exp(rng.uniform(-0.5, 0.5, size=(count, 1)))
    exact_n = rng.normal(size=(count, 3))
    # A third of the samples stand within a few roundings of a wall, a third face the target almost squarely.
    unit = exact_g / np.linalg.norm(exact_g, axis=1, keepdims=True)
    wall, flat = slice(0, count // 3), slice(count // 3, 2 * count // 3)
    exact_n[wall] -= np.sum(exact_n[wall] * unit[wall], axis=1, keepdims=True) * unit[wall]
    exact_n[flat] = -unit[flat] + 1e-4 * exact_n[flat]
    exact_n /= np.linalg.norm(exact_n, axis=1, keepdims=True)
    for precision, (dtype, vector, native) in PRECISIONS.items():
        with test.subTest(precision=precision):
            eps = np.finfo(native).eps
            g, n = exact_g.astype(native), exact_n.astype(native)
            shifts = [rng.uniform(-1, 1, size=(count, 3)) for _ in range(2)]
            magnitudes = [np.abs(v).astype(native) * native(4) for v in (g, n)]
            values = wp.empty((count, 3), dtype=dtype, device=device)
            inputs = [wp.array(v, dtype=vector, device=device) for v in (g, n, *magnitudes)]
            wp.launch(_weights, count, [*inputs, dtype(eps), values], device=device)
            weight, magnitude, condition = values.numpy().astype(np.longdouble).T
            wide = [
                v.astype(np.longdouble) + eps * np.longdouble(s) * m.astype(np.longdouble)
                for v, s, m in zip((g, n), shifts, magnitudes, strict=True)
            ]
            a = np.sum(wide[0] * wide[1], axis=1) / np.sqrt(np.sum(wide[0] ** 2, axis=1))
            error = np.abs(weight - np.maximum(0, -a))
            test.assertTrue(np.isfinite(magnitude).all() and np.isfinite(condition).all())
            # Second-order terms of a relative input error of a few roundings.
            test.assertLessEqual(float(np.max(error - eps * magnitude * (1 + 64 * eps))), 0.0)
            # Not a loose bound: the errors reach a good part of it, and it stays a few tens of roundings.
            test.assertGreater(float(np.max(error[magnitude > 0] / (eps * magnitude[magnitude > 0]))), 0.1)
            test.assertLess(float(magnitude.max()), 64.0)


def test_virtual_work(test, device):
    """With the weights of the step start the residual is the gradient of the energy, for turned faces too."""
    for kind in ("A-R", "R-R", "R-T", "R-static"):
        with test.subTest(kind=kind):
            run = contact_solver(contact_scene(device, kind), friction_coefficient=0.0, alignment_policy="projected")
            test.assertTrue(run._contact.conservative_energy)
            state = contact_state(run, kind)
            batch, values = native_batch(run), physical(state)
            turn = np.zeros(run._layout.scalar_dof_count)
            rigid = run._rigid.actors[0]
            turn[rigid.dof_start + 3 : rigid.dof_start + 6] = 1.0, 0.7, 1.0
            perturb(run, state, values, turn, 0.05)
            values = physical(state)
            query(batch, run, state, start=True)
            query(batch, run, state)
            test.assertEqual(int(batch.flags.numpy()[0]), 0)
            residual = batch.pool.residual.result.numpy().copy()
            test.assertGreater(np.linalg.norm(residual), 1e-5)
            count = int(batch.pool.records.count.numpy()[0])
            np.testing.assert_allclose(batch.pool.records.pairs.numpy()[:count].sum(axis=1), 0, atol=1e-10)
            weights = batch.start.orientation.numpy()
            test.assertTrue(((weights > 0.01) & (weights < 0.999)).any(), "no face is inclined")
            for axis, direction in enumerate(np.eye(len(residual))):
                energies = []
                for sign in (-1, 1):
                    perturb(run, state, values, direction, sign * 1e-8)
                    query(batch, run, state)
                    test.assertEqual(int(batch.flags.numpy()[0]), 0)
                    energies.append(batch.pool.energy.result.numpy()[0])
                derivative = (energies[1] - energies[0]) / 2e-8
                np.testing.assert_allclose(residual[axis], derivative, rtol=2e-5, atol=2e-6)


HALF, STIFFNESS, LOAD = 0.01, 1e7, 8.0


def _depth(angle):
    """Depth [m] at which stiffness times overlap volume carries the load, on a face (0) or an edge (45 degrees)."""
    return LOAD / (STIFFNESS * (2 * HALF) ** 2) if angle == 0 else np.sqrt(LOAD / (STIFFNESS * 2 * HALF))


def _press(device, policy, *, angle=0.0, precision="fp64", graph=False):
    """Depth [m] at rest of a 20 mm cube on a vertical slide, turned by ``angle`` about y, pressed into a plane."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
    builder.add_shape_plane(body=-1, width=0.0, length=0.0)
    turn = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.deg2rad(angle)))
    lowest = HALF * (abs(np.cos(np.deg2rad(angle))) + abs(np.sin(np.deg2rad(angle))))
    body = builder.add_link(mass=LOAD / G, inertia=wp.diag(wp.vec3(1e-4)))
    joint = builder.add_joint_prismatic(
        -1, body, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, float(lowest)), wp.quat_identity()),
        limit_ke=0.0, limit_kd=0.0,
    )  # fmt: skip
    builder.add_articulation([joint])
    builder.joint_q[0] = -0.8 * _depth(angle)  # in contact: a free fall of one step would sink the upper faces
    cfg = builder.ShapeConfig(density=0.0)
    builder.add_shape_box(body, xform=wp.transform(wp.vec3(0.0), turn), hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    run = SolverMonolithic(
        builder.finalize(device=device), precision=precision, contact_stiffness=STIFFNESS, friction_coefficient=0.0,
        friction_velocity_scale=0.01,
        alignment_policy=policy, box_sample_spacing=1e-3, linear_max_iterations=20, newton_max_iterations=30, pcg_mode="production",
        use_cuda_graph=graph,
    )  # fmt: skip
    state, control = run.create_state(dt=0.05), run.create_control()
    for _ in range(12):
        run.step(state, state, control, dt=0.05)
        assert run.last_stats.converged, run.last_stats.failure_reason
    return -float(state.joint_q.numpy()[0])


def test_force_is_the_overlap_volume(test, device):
    """A cube on its face and on its edge sinks until stiffness times overlap volume carries the load; "guard" stays
    shallower by the walls and, on the edge, by the slope of the faces."""
    # The four walls of a flat cube add depth / HALF of the force of its base: d (1 + d / HALF) is the projected one.
    guard_flat = HALF * (np.sqrt(1 + 4 * _depth(0.0) / HALF) - 1) / 2
    for angle, guarded in ((0.0, guard_flat), (45.0, None)):
        with test.subTest(angle=angle):
            projected, guard = (_press(device, policy, angle=angle) for policy in ("projected", "guard"))
            # On its face the cube is exact; the depth of the inclined faces is integrated by the samples.
            test.assertAlmostEqual(projected / _depth(angle), 1.0, delta=1e-6 if angle == 0 else 1e-3)
            test.assertLess(guard, 0.87 * projected)
            if guarded is not None:
                test.assertAlmostEqual(guard / guarded, 1.0, delta=1e-3)


def test_tet_walls_carry_nothing(test, device):
    """The surface of a tet block follows the same rule: its base alone carries it."""
    h, sinks = 0.01, {}
    for policy in ("projected", "guard"):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
        builder.add_shape_plane(body=-1, width=0.0, length=0.0)
        builder.add_soft_grid(
            pos=wp.vec3(0.0), rot=wp.quat_identity(), vel=wp.vec3(0.0), dim_x=2, dim_y=2, dim_z=4,
            cell_x=h, cell_y=h, cell_z=h / 4, density=1000.0, k_mu=1e8, k_lambda=1e8, k_damp=0.0,
            add_surface_mesh_edges=False, particle_radius=0.0,
        )  # fmt: skip
        model = builder.finalize(device=device)
        mass, faces = model.particle_mass.numpy().astype(float).sum(), model.tri_indices.numpy()
        rest = model.particle_q.numpy().astype(float)
        expected = 2e-3
        run = SolverMonolithic(
            model, precision="fp64", contact_stiffness=mass * G / ((2 * h) ** 2 * expected), friction_coefficient=0.0,
            friction_velocity_scale=0.01,
            alignment_policy=policy, mass_mode="lumped", newton_max_iterations=30, linear_max_iterations=200, pcg_mode="production",
        )  # fmt: skip
        state, control = run.create_state(dt=0.05), run.create_control()
        for _ in range(8):
            run.step(state, state, control, dt=0.05)
            test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
        base = faces[(rest[faces, 2] == 0).all(axis=1)]
        sinks[policy] = -state.particle_q.numpy().astype(float)[base, 2].mean() / expected
    test.assertAlmostEqual(sinks["projected"], 1.0, delta=2e-3)
    test.assertLess(sinks["guard"], 0.9)


def test_graph_matches_eager(test, device):
    for angle in (0.0, 45.0):
        with test.subTest(angle=angle):
            depths = [
                _press(device, "projected", angle=angle, precision="fp32", graph=graph) for graph in (False, True)
            ]
            test.assertEqual(*depths)
            test.assertAlmostEqual(depths[1] / _press(device, "projected", angle=angle), 1.0, delta=1e-4)


def gel_on_static_mesh(device):
    """A soft cube on a mesh box that belongs to the world."""
    builder = newton.ModelBuilder()
    box = newton.Mesh.create_box(0.05, 0.05, 0.05, compute_inertia=False)
    box.build_sdf(
        device=device, max_resolution=32, margin=0.06, narrow_band_range=(-0.06, 0.06), texture_format="float32"
    )
    builder.add_shape_mesh(-1, mesh=box, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0))
    builder.add_soft_grid(
        pos=wp.vec3(-0.02, -0.02, 0.05), rot=wp.quat_identity(), vel=wp.vec3(0.0), dim_x=1, dim_y=1, dim_z=1,
        cell_x=0.04, cell_y=0.04, cell_z=0.04, density=1000.0, k_mu=1e5, k_lambda=1e5, k_damp=0.0,
        add_surface_mesh_edges=False, particle_radius=0.0,
    )  # fmt: skip
    return builder.finalize(device=device)


def test_mesh_target(test, device):
    """A mesh target needs its C2 field; the weights of the step start are then those of that field."""
    with test.assertRaisesRegex(ValueError, 'alignment_policy="projected" with mesh shape 0 requires a bound C2 SDF'):
        SolverMonolithic(
            gel_on_static_mesh(device), contact_stiffness=1e6, friction_velocity_scale=0.01,
            alignment_policy="projected", mass_mode="lumped",
        )  # fmt: skip
    # Meshes on moving bodies need it with every policy.
    model = contact_scene(device, "A-R", mesh=True)
    with test.assertRaisesRegex(ValueError, "Actor mesh target requires bound C2 SDF"):
        contact_solver(model, alignment_policy="projected")
    run = contact_solver(model, alignment_policy="projected", smooth_sdf=build_smooth_sdf(model))
    state = contact_state(run, "A-R")
    batch = native_batch(run)
    query(batch, run, state, start=True)
    query(batch, run, state)
    test.assertEqual(int(batch.flags.numpy()[0]), 0)
    test.assertGreater(np.linalg.norm(batch.pool.residual.result.numpy()), 1e-5)
    gradient, normal = batch.start.gradient.numpy(), batch.start.soft_normal.numpy()
    length = np.linalg.norm(gradient, axis=1)
    valid = (length > 0) & (batch.start.uncertified.numpy() == 0)
    alignment = np.sum(normal[valid] * gradient[valid], axis=1) / length[valid]
    np.testing.assert_allclose(batch.start.orientation.numpy()[valid], np.clip(-alignment, 0, 1), atol=1e-12)


class TestContactProjected(unittest.TestCase):
    """Construction needs no device kernels."""

    def test_options(self):
        """The policy refuses smoothing widths, enters the identity, and an unknown name is an error."""
        model = contact_scene("cpu", "A-R")
        run = contact_solver(model, alignment_policy="projected")
        self.assertEqual(run._options.alignment_policy, "projected")
        with self.assertRaises(ValueError):
            run._states.validate(contact_solver(model).create_state(dt=0.001))
        for options in ({"alignment_smoothing": 0.1}, {"box_smoothing": 25e-6}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "requires frozen orientation"):
                contact_solver(model, alignment_policy="projected", **options)
        with self.assertRaisesRegex(ValueError, "Unknown contact alignment policy"):
            contact_solver(model, alignment_policy="projection")


for _device in get_test_devices():
    for _test in (
        test_weight_scales_the_whole_term,
        test_weight_belongs_to_the_step_start,
        test_the_step_start_must_have_a_field,
        test_the_step_start_records_the_rounding,
        test_crossings_are_rejected,
        test_rounding_covers_the_weight,
        test_virtual_work,
        test_force_is_the_overlap_volume,
        test_tet_walls_carry_nothing,
    ):
        add_function_test(TestContactProjected, _test.__name__, _test, devices=[_device])
    if _device.is_cuda:
        for _test in (test_graph_matches_eager, test_mesh_target):
            add_function_test(TestContactProjected, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
