# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare the exact shell tangent with differences of an independent residual, and the two tangent forms."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import inspection
from newton._src.solvers.monolithic.cloth import ClothObjective
from newton._src.solvers.monolithic.config import MonolithicConfig
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cloth_material import flat_stencil, folded_stencil
from newton.tests.test_monolithic_material_state import snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.cloth_oracle import shell_residual

#: Terms of the tangent by the material that has them: both, the membrane alone, the bending alone.
MATERIALS = {
    "both": (-15.0, 40.0, 0.02, 0.07),
    "membrane": (30.0, 40.0, 0.0, 1e-12),
    "bending": (0.0, 1e-12, 0.02, 0.07),
}


def shapes():
    """Deformed stencils: a stretched fold, a deep fold, a wrinkle under compression and a bent sheared one."""
    rest = folded_stencil(0.4)
    x = folded_stencil(0.7) * [1.3, 0.9, 1.0]
    x[:, 0] += 0.2 * x[:, 1]
    yield "stretched", rest, x
    yield "deep fold", rest, folded_stencil(2.4) * [1.0, 1.1, 1.0]
    wrinkle = flat_stencil() * [0.7, 0.8, 1.0]
    wrinkle[:, 2] = 0.15 * np.sin(np.arange(6) * 2.3)
    yield "wrinkle", flat_stencil(), wrinkle
    rotation = np.linalg.qr(np.array([[1.0, 2, 3], [-2, 1, 1], [1, -1, 2]]))[0]
    yield "turned", rest, (x + 0.05 * np.sin(np.arange(18).reshape(6, 3) * [1.3, 2.1, 2.9])) @ rotation.T


def differences(rest, x, material, boundary, h=1e-6):
    """The derivative of the oracle's residual, whose missing nodes have no coordinates of their own."""
    result = np.empty((18, 18))
    for column in range(18):
        sides = []
        for sign in (h, -h):
            trial = x.copy()
            trial.flat[column] += sign
            sides.append(shell_residual(rest, trial, material, boundary=boundary).ravel())
        result[:, column] = (sides[0] - sides[1]) / (2 * h)
    return result


def tangents(device, dtype, rest, x, material, boundary=(False, False, False)):
    """Energy, residual and tangent of the projected and of the exact form."""
    stencil = np.arange(6)[None, :]
    stencil[0, 3:][list(boundary)] = -1
    objective = ClothObjective(rest, stencil, [material], dtype=dtype, device=device)
    results = []
    for exact in (False, True):
        objective.exact_tangent = exact
        results.append([array[0].copy() for array in objective.evaluate_host(x)])
    return results


def test_exact_tangent_is_the_derivative_of_the_residual(test, device):
    boundaries = ((False,) * 3, (True, False, False), (False, True, True), (True,) * 3)
    for (name, material), (shape, rest, x), boundary in itertools.product(MATERIALS.items(), shapes(), boundaries):
        expected = differences(rest, x, material, boundary)
        # A triangle without neighbors has no bending: its entries are then compared with the bending stiffness.
        size = max(np.linalg.norm(expected), material[3])
        for dtype, limit in ((wp.float64, 2e-8), (wp.float32, 2e-5)):
            with test.subTest(dtype=dtype.__name__, terms=name, shape=shape, boundary=boundary):
                projected, exact = tangents(device, dtype, rest, x, material, boundary)
                test.assertLess(np.linalg.norm(exact[2] - expected), limit * size)
                np.testing.assert_array_equal(exact[2], exact[2].T)
                # The form of the tangent changes neither the energy nor the residual.
                np.testing.assert_array_equal(exact[0], projected[0])
                np.testing.assert_array_equal(exact[1], projected[1])


def test_projection_removes_negative_curvature(test, device):
    """A wrinkle under compression has directions of negative curvature that the projected form does not have; at rest
    both forms agree."""
    for dtype, eps in ((wp.float64, 1e-13), (wp.float32, 1e-6)):
        with test.subTest(dtype=dtype.__name__):
            rest, x = next((rest, x) for name, rest, x in shapes() if name == "wrinkle")
            projected, exact = (row[2].astype(float) for row in tangents(device, dtype, rest, x, MATERIALS["both"]))
            size = np.linalg.norm(exact, ord=2)
            test.assertLess(np.linalg.eigvalsh(exact).min(), -0.01 * size)
            test.assertGreater(np.linalg.eigvalsh(projected).min(), -eps * size)
            projected, exact = (row[2] for row in tangents(device, dtype, rest, rest, MATERIALS["both"]))
            np.testing.assert_allclose(exact, projected, rtol=0, atol=eps * np.abs(projected).max())


def strip(device, precision, *, dt=0.005, form="exact", ground=False, damping=None, **options):
    """A stiff thin strip held along one edge and squeezed by 5% along its length: flat, it must buckle. ``ground``
    lays it on the ground; ``damping`` holds the damping inputs of the sheet."""
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    if ground:
        builder.add_ground_plane()
    columns, size, density = 5, 0.05, 0.2
    points = [(size * i, size * j, 4e-4 if ground else 0.0) for j in range(3) for i in range(columns)]
    corners = [j * columns + i for j in range(2) for i in range(columns - 1)]
    faces = [face for a in corners for face in ((a, a + 1, a + columns + 1), (a, a + columns + 1, a + columns))]
    mass = np.zeros(len(points))
    for face in faces:
        mass[list(face)] += density * size**2 / 6
    mass[::columns] = 0
    for point, m in zip(points, mass, strict=True):
        builder.add_particle(wp.vec3(*point), wp.vec3(), float(m))
    for face in faces:
        builder.add_triangle(*face, tri_ke=2000, tri_ka=2000, tri_kd=0, tri_drag=0, tri_lift=0)
    solver = SolverMonolithic(
        builder.finalize(device=device),
        cloth_inputs=[
            SolverMonolithic.ClothInput(
                triangle_ids=tuple(range(len(faces))),
                bending=(1e-4, 1e-4),
                thickness=1e-3,
                surface_density=density,
                **(damping or {}),
            )
        ],
        friction_velocity_scale=0.1,
        precision=precision,
        cloth_search_tangent=form,
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
        **{"newton_max_iterations": 40, **options},
    )
    state = solver.create_state(dt=dt)
    x = state.particle_q.numpy()
    x[:, 0] *= 0.95
    x[:, 2] += 1e-4 * np.sin(np.arange(len(x)) * 2.1) * (x[:, 0] > 0)
    state.particle_q.assign(x)
    solver._states.bind(state, dt=dt)
    return solver, state, dt


def test_search_falls_back_to_the_projected_shells(test, device):
    """The exact tangent of the squeezed strip is indefinite: the round that meets it searches with the projected
    form, and the others with the exact one."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            solver, state, dt = strip(device, precision)
            searches = []
            for _ in range(3):
                solver.step(state, state, solver.create_control(), dt=dt)
                stats = solver.last_stats
                test.assertTrue(stats.converged)
                searches.append((len(stats.variational.get("projected_search", ())), stats.nonlinear_iterations))
            test.assertGreater(searches[0][0], 0)
            test.assertTrue(all(projected < rounds for projected, rounds in searches), searches)
            schema = inspection.capture(solver, state)["schema"]
            test.assertEqual(schema["cloth_search_tangent"], "exact")
            test.assertEqual(schema["scalars"]["projected_searches"], searches[-1][0])
            test.assertFalse(schema["scalars"]["projected_search_failed"])


def test_shells_climb_every_regularization(test, device):
    """A round that meets negative curvature goes back to the projected shells after all regularizations."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            solver, state, dt = strip(device, precision, dt=0.05)
            solver.step(state, state, solver.create_control(), dt=dt)
            record = solver.last_stats.variational
            climbed = [("signed", value) for value in solver._config.regularization_values] + [("projected", 0.0)]
            test.assertIn(
                climbed,
                [
                    [
                        (attempt["tangent"], attempt["regularization"])
                        for attempt in record["linear_direction_attempts"]
                        if attempt["iteration"] == index
                    ]
                    for index in record["projected_search"]
                ],
            )


def test_shell_form_follows_the_assembly(test, device):
    """A projected search forms the shells again; the next assembly of the same iterate returns to the exact form."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            solver, state, dt = strip(device, precision)
            shells = solver._cloth_batch.objective
            solver.step(state, state, solver.create_control(), dt=dt)
            problem = solver._problem
            exact = [array.numpy().copy() for array in (shells.tangent, shells.residual, shells.energy)]
            problem._form_shells(True)
            projected = [array.numpy().copy() for array in (shells.tangent, shells.residual, shells.energy)]
            test.assertGreater(np.abs(projected[0] - exact[0]).max(), 0)
            test.assertGreater(np.linalg.eigvalsh(projected[0].astype(float)).min(), -1e-6 * np.abs(projected[0]).max())
            problem._form_shells(False)
            again = [array.numpy() for array in (shells.tangent, shells.residual, shells.energy)]
            for a, b, c in zip(exact, projected, again, strict=True):
                np.testing.assert_array_equal(a, c)
                if a is not exact[0]:
                    np.testing.assert_array_equal(a, b)


def test_every_assembly_has_the_shells_of_its_iterate(test, device, precision):
    """In contact, with kept trials, each assembly reads the shell tangent of the accepted iterate in the form it asks
    for: up to convergence, and at a published stop, a rollback and the steps after them. The stops follow a
    projected round. Damping stays part of both forms and of the reused trials."""
    damping = {"membrane_damping": 5e-5, "bending_damping": 5e-5, "air_drag": (1.0, 0.1)}
    for steps, limit, policy, outcome, inputs in (
        (1, 40, "strict", (True, False), None),
        (1, 40, "strict", (True, False), damping),
        (3, 5, "current_iterate", (False, False), damping),
        (2, 5, "strict", (False, True), damping),
    ):
        with test.subTest(limit=limit, policy=policy, damped=inputs is not None):
            fresh = strip(device, precision, damping=inputs)[0]._cloth_batch.objective
            solver, state, dt = strip(
                device, precision, ground=True, damping=inputs, newton_max_iterations=limit, publish_policy=policy
            )
            time_step = wp.array([dt], dtype=fresh.dtype, device=device)
            assemble, forms, results = solver._assemble, [], []

            def checked(
                *args, solver=solver, assemble=assemble, forms=forms, fresh=fresh, time_step=time_step, **kwargs
            ):
                batch, projected = solver._cloth_batch, kwargs["project_contact"]
                step = solver._displacement(solver._accepted)
                fresh.evaluate(batch.original_x, exact_tangent=not projected, step=step, dt=time_step)
                np.testing.assert_array_equal(batch.objective.tangent.numpy(), fresh.tangent.numpy())
                forms.append(projected)
                return assemble(*args, **kwargs)

            with patch.object(solver, "_assemble", checked):
                for index in range(steps):
                    solver.step(state, state, solver.create_control(), dt=dt)
                    stats = solver.last_stats
                    results.append((stats.converged, stats.rolled_back))
                    test.assertGreater(stats.variational["trial_reuse"]["reused"], 0)
                    test.assertGreater(int(solver._contact.pool.records.count.numpy()[0]), 0)
                    if index == 0:
                        rounds = stats.variational["projected_search"]
                        test.assertEqual(limit - 1 in rounds, limit == 5, rounds)
            test.assertEqual(results[0], outcome)
            test.assertEqual(set(forms), {False, True})


def test_failed_projection_rolls_back(test, device):
    """A projected form that cannot be built fails the step before the matrix is used."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            solver, state, dt = strip(device, precision)
            batch, before = solver._cloth_batch, snapshot(state)
            rebuild = batch.rebuild_tangent

            def fail(exact, batch=batch, rebuild=rebuild):
                rebuild(exact)
                batch.objective.flags.fill_(1)

            with patch.object(batch, "rebuild_tangent", fail):
                solver.step(state, state, solver.create_control(), dt=dt)
            stats = solver.last_stats
            test.assertTrue(stats.rolled_back)
            test.assertEqual(stats.status, solver.Status.NONFINITE)
            test.assertIn("projected_search_failed", stats.variational)
            for name, value in snapshot(state).items():
                np.testing.assert_array_equal(value, before[name], err_msg=name)


class TestClothTangent(unittest.TestCase):
    def test_option(self):
        """The default form leaves the checkpoint identity as it was before the option."""
        default = MonolithicConfig(friction_velocity_scale=0.1)
        exact = MonolithicConfig(friction_velocity_scale=0.1, cloth_search_tangent="exact")
        self.assertEqual(default.cloth_search_tangent, "projected")
        self.assertEqual(set(exact.identity_fields()) - set(default.identity_fields()), {"cloth_search_tangent"})
        with self.assertRaisesRegex(ValueError, "Unknown cloth search tangent"):
            MonolithicConfig(friction_velocity_scale=0.1, cloth_search_tangent="signed")
        with self.assertRaisesRegex(ValueError, 'requires contact_search_tangent="signed"'):
            MonolithicConfig(
                friction_velocity_scale=0.1,
                cloth_search_tangent="exact",
                contact_search_tangent="positive_semidefinite",
            )
        self.assertFalse(strip("cpu", "fp64", form="projected")[0]._cloth_batch.objective.exact_tangent)


for device in get_test_devices():
    for function in (
        test_exact_tangent_is_the_derivative_of_the_residual,
        test_projection_removes_negative_curvature,
        test_search_falls_back_to_the_projected_shells,
        test_shells_climb_every_regularization,
        test_shell_form_follows_the_assembly,
        test_failed_projection_rolls_back,
    ):
        add_function_test(TestClothTangent, function.__name__, function, devices=[device])
    for precision in ("fp64", "fp32"):
        add_function_test(
            TestClothTangent,
            f"test_every_assembly_has_the_shells_of_its_iterate_{precision}",
            test_every_assembly_has_the_shells_of_its_iterate,
            devices=[device],
            precision=precision,
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
