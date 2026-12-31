# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare production shell elements with independent continuum derivatives."""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.cloth import ClothObjective
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cloth_material import flat_stencil, folded_stencil
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.cloth_oracle import (
    shell_bending_tangent,
    shell_energy,
    shell_membrane_tangent,
    shell_residual,
)


class TestClothObjective(unittest.TestCase):
    def test_complete_element_derivatives(self):
        """Match native energy/residual and full projected tangents across boundaries and strains."""
        devices = ["cpu"] + ([wp.get_cuda_device()] if wp.is_cuda_available() else [])
        for device in devices:
            for dtype in (wp.float64, wp.float32):
                for boundary in itertools.product((False, True), repeat=3):
                    for stretch in (0.6, 1.0, 1.3):
                        with self.subTest(device=str(device), dtype=dtype, boundary=boundary, stretch=stretch):
                            rest = folded_stencil(0.4)
                            x = folded_stencil(0.7) * [stretch, 0.9, 1.0]
                            x[:, 0] += 0.2 * x[:, 1]
                            material = (-15.0, 40.0, 0.02, 0.07)
                            stencil = np.arange(6)[None, :]
                            stencil[0, 3:][list(boundary)] = -1
                            obj = ClothObjective(rest, stencil, [material], dtype=dtype, device=device)
                            energy, residual, tangent = obj.evaluate_host(x)
                            expected = shell_bending_tangent(rest, x, material, boundary=boundary)
                            expected[:9, :9] += shell_membrane_tangent(rest, x, material)
                            tol = 3e-5 if dtype == wp.float32 else 2e-10
                            np.testing.assert_allclose(
                                energy[0], shell_energy(rest, x, material, boundary=boundary), rtol=tol, atol=tol
                            )
                            np.testing.assert_allclose(
                                residual[0].reshape(6, 3),
                                shell_residual(rest, x, material, boundary=boundary),
                                rtol=tol,
                                atol=tol,
                            )
                            self.assertLess(np.linalg.norm(tangent[0] - expected) / np.linalg.norm(expected), 2e-5)
                            self.assertGreaterEqual(
                                np.linalg.eigvalsh(tangent[0].astype(float)).min(),
                                -2e-6 * max(1, np.linalg.norm(expected, ord=2)),
                            )
                            np.testing.assert_allclose(tangent[0], tangent[0].T, atol=1e-6)
                            for a, b in itertools.product(range(6), repeat=2):
                                block = np.s_[3 * a : 3 * a + 3, 3 * b : 3 * b + 3]
                                error = np.linalg.norm(tangent[0][block] - expected[block])
                                self.assertLessEqual(error, 2e-5 * max(np.linalg.norm(expected[block]), 1e-8))

    def test_rigid_motion_and_translation_nullspace(self):
        """Preserve natural folds under rotations and retain all rigid translations in B."""
        rotation = np.array([[0.36, -0.48, 0.8], [0.8, 0.6, 0], [-0.48, 0.64, 0.6]])
        rest = folded_stencil(0.4)
        obj = ClothObjective(rest, np.arange(6)[None, :], [(30, 40, 0.02, 0.07)], device="cpu")
        e, r, tangent = obj.evaluate_host(rest @ rotation.T + [2, 3, 4])
        np.testing.assert_allclose(e, 0, atol=1e-25)
        np.testing.assert_allclose(r, 0, atol=1e-11)
        for axis in np.eye(3):
            direction = np.tile(axis, 6)
            self.assertLess(
                np.linalg.norm(tangent[0] @ direction),
                2e-6 * np.linalg.norm(tangent[0], ord=2) * np.linalg.norm(direction),
            )
        self.assertGreater(np.linalg.norm(tangent[0, :3, 3:6]), 1)
        self.assertGreater(np.linalg.norm(tangent[0, 9:12, 12:15]), 1e-4)

    def test_rest_and_geometry(self):
        """Keep natural folds stress free and reject collapsed or opposing stencil normals."""
        for angle in (0.0, 0.5, np.pi / 2):
            rest = folded_stencil(angle)
            obj = ClothObjective(rest, np.arange(6)[None, :], [(30, 40, 0.02, 0.07)], device="cpu")
            e, r, _ = obj.evaluate_host(rest)
            np.testing.assert_allclose(e, 0, atol=1e-25)
            np.testing.assert_allclose(r, 0, atol=1e-11)
        obj = ClothObjective(flat_stencil(), np.arange(6)[None, :], [(30, 40, 0.02, 0.07)], device="cpu")
        for x in (flat_stencil() * [0, 1, 1], folded_stencil(np.pi), flat_stencil() * np.nan):
            with self.assertRaises(ValueError):
                obj.evaluate_host(x)

    def test_far_step_in_float32(self):
        """Resolve a small FP32 step of a stencil far from the origin from its exact displacement."""
        material = (-15.0, 40.0, 0.02, 0.07)
        rest = folded_stencil(0.4)
        # At 1 km, FP32 positions round at 6e-5 m, comparable to this step.
        offset = np.array([1000.0, -700.0, 400.0])
        start = (rest + offset).astype(np.float32).astype(float)
        step = (1e-4 * np.sin(np.arange(18).reshape(6, 3) * [1.3, 2.1, 2.9])).astype(np.float32).astype(float)
        exact = start + step
        boundary = (False, False, False)
        obj = ClothObjective(rest, np.arange(6)[None, :], [material], dtype=wp.float32, device="cpu")
        energy, residual, _ = obj.evaluate_host(start, step)
        expected = np.sum(shell_energy(rest, exact, material, boundary=boundary))
        np.testing.assert_allclose(energy[0].sum(), expected, rtol=2e-3)
        expected = shell_residual(rest, exact, material, boundary=boundary)
        np.testing.assert_allclose(residual[0].reshape(6, 3), expected, atol=2e-3 * np.abs(expected).max())

    def test_near_rest_noise_in_float32(self):
        """Keep FP32 membrane forces near rest free of unit-size cancellation noise."""
        material = (30.0, 40.0, 0.02, 0.07)
        rest = folded_stencil(0.4)
        start = rest.astype(np.float32).astype(float)
        step = (1e-6 * np.sin(np.arange(18).reshape(6, 3) * [1.3, 2.1, 2.9])).astype(np.float32).astype(float)
        boundary = (False, False, False)
        obj = ClothObjective(rest, np.arange(6)[None, :], [material], dtype=wp.float32, device="cpu")
        base = obj.evaluate_host(start, step)[1][0].copy()
        expected = shell_residual(rest, start + step, material, boundary=boundary).ravel()
        rng = np.random.default_rng(1)
        noise = 0.0
        for _ in range(20):
            jittered = (step + 1e-9 * rng.standard_normal(step.shape)).astype(np.float32).astype(float)
            change = obj.evaluate_host(start, jittered)[1][0] - base
            exact = shell_residual(rest, start + jittered, material, boundary=boundary).ravel() - expected
            noise = max(noise, np.abs(change - exact).max())
        # Forces formed as differences of unit-size terms vary by ~mu eps32 here.
        self.assertLess(noise, 0.05 * material[1] * np.finfo(np.float32).eps)

    def test_rounding_bound_covers_float32_error(self):
        """Bound the FP32 residual response to steps near rest by the noise floor of its rounding magnitude.

        A step-independent rounding bias is a fixed offset that Newton steps remove;
        what the convergence floor must cover is the error in the response.
        """
        from newton._src.solvers.monolithic.convergence import ConvergencePolicy  # noqa: PLC0415

        multiplier = ConvergencePolicy().noise[1]
        eps = np.finfo(np.float32).eps
        rng = np.random.default_rng(2)
        boundary = (False, False, False)
        for angle, material in ((0.4, (30.0, 40.0, 0.02, 0.07)), (np.pi / 2, (30.0, 40.0, 3.0, 5.0))):
            rest = folded_stencil(angle)
            start = rest.astype(np.float32).astype(float)
            obj = ClothObjective(rest, np.arange(6)[None, :], [material], dtype=wp.float32, device="cpu")
            base = obj.evaluate_host(start, np.zeros((6, 3)))[1][0].copy()
            exact_base = shell_residual(rest, start, material, boundary=boundary).ravel()
            for scale in (1e-7, 1e-5):
                with self.subTest(angle=angle, material=material, scale=scale):
                    step = (scale * rng.standard_normal((6, 3))).astype(np.float32).astype(float)
                    residual = obj.evaluate_host(start, step)[1][0]
                    rounding = obj.rounding.numpy()[0]
                    exact = shell_residual(rest, start + step, material, boundary=boundary).ravel()
                    error = np.abs((residual - base) - (exact - exact_base))
                    bound = multiplier * eps * (np.abs(residual) + rounding)
                    self.assertTrue(np.all(error <= bound), error / bound)


def test_steady_pull_keeps_the_free_direction_quiet(test, device):
    """A sheet stretched along x and free across carries almost no force along y. Under tiny steps the FP32 error of
    those forces follows the steps and not the strain, also when the element's axes lie at an angle to the pull. Each
    row's rounding bound covers its error and is no larger than a few times the forces the step can change."""
    material, eps = (30.0, 40.0, 1e-9, 2e-9), np.finfo(np.float32).eps
    rng = np.random.default_rng(5)
    for angle in (0.0, 0.6):
        c, s = np.cos(angle), np.sin(angle)
        rest = flat_stencil() @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        start = (rest * [1.05, 0.985, 1.0]).astype(np.float32).astype(float)
        shell = ClothObjective(rest, np.arange(6)[None, :], [material], dtype=wp.float32, device=device)

        def error(step, rest=rest, start=start, shell=shell):
            residual = shell.evaluate_host(start, step)[1][0].astype(float)
            rounding = shell.rounding.numpy()[0].astype(float)
            exact = shell_residual(rest, start + step, material).ravel()
            return [a.reshape(6, 3)[:3] for a in (residual - exact, rounding, rounding - np.abs(residual))]

        offset = error(np.zeros((6, 3)))[0]
        for scale in (1e-7, 1e-6, 1e-5, 1e-3):
            with test.subTest(angle=angle, scale=scale):
                for _ in range(20):
                    step = (scale * rng.standard_normal((6, 3))).astype(np.float32).astype(float)
                    change, bound, beyond_force = error(step)
                    noise = np.abs(change - offset) / eps
                    if scale < 1e-3:
                        # In units of eps times one newton: the pull carries about two, and 0.4 to 3.4 were measured
                        # when the stress came from the summed strain.
                        test.assertLess(noise[:, 1].max(), 0.3)
                    # The convergence criterion allows 32 times the bound. In the plane at most 2.1 was measured; across
                    # it, where only the start stress acting on the step remains, 13.4, and 98 without that term.
                    test.assertLess((noise / bound)[:, :2].max(), 8.0)
                    test.assertLess((noise / bound)[:, 2].max(), 24.0)
                    test.assertLess(beyond_force.max(), 20.0 * material[1] * np.abs(step[:3]).max())


def test_compressed_face_bounds_its_rounding(test, device):
    """The rounding bound of a face that starts the step compressed covers its FP32 error, and stays below the forces
    a step can change by a factor that grows with the compression and not with the start stress."""
    material, eps = (30.0, 40.0, 1e-9, 2e-9), np.finfo(np.float32).eps
    # Area ratios from 0.9 to 0.15, all above the ratio at which the changes count from the rest shape. The largest
    # bound beyond the force was 14, 17, 30, 95 and 95 times the shear stiffness times the step.
    for squeeze, reach in (
        ((0.95, 0.95), 30),
        ((0.9, 1.0), 35),
        ((0.71, 0.71), 60),
        ((0.5, 1.0), 190),
        ((0.39, 0.39), 190),
    ):
        for angle in (0.0, 0.6):
            c, s = np.cos(angle), np.sin(angle)
            rest = flat_stencil() @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            start = (rest * [*squeeze, 1.0]).astype(np.float32).astype(float)
            shell = ClothObjective(rest, np.arange(6)[None, :], [material], dtype=wp.float32, device=device)

            def error(step, rest=rest, start=start, shell=shell):
                residual = shell.evaluate_host(start, step)[1][0].astype(float)
                rounding = shell.rounding.numpy()[0].astype(float)
                exact = shell_residual(rest, start + step, material).ravel()
                return [a.reshape(6, 3)[:3] for a in (residual - exact, rounding, rounding - np.abs(residual))]

            offset, rng = error(np.zeros((6, 3)))[0], np.random.default_rng(7)
            for scale in (1e-6, 1e-4, 1e-3):
                with test.subTest(squeeze=squeeze, angle=angle, scale=scale):
                    for _ in range(10):
                        step = (scale * rng.standard_normal((6, 3))).astype(np.float32).astype(float)
                        change, bound, beyond_force = error(step)
                        # At most 3.4 was measured; the convergence criterion allows 32 times the bound.
                        test.assertLess((np.abs(change - offset) / eps / bound).max(), 8.0)
                        test.assertLess(beyond_force.max(), reach * material[1] * np.abs(step[:3]).max())


def test_step_from_a_crushed_face(test, device):
    """A step that opens a face crushed almost to a line leaves the forces of the open face. Just above the area ratio
    at which the changes count from the rest shape, the start stress still rounds into them."""
    rest, material, opened = flat_stencil(), (30.0, 40.0, 0.02, 0.07), flat_stencil() * [0.9, 1.02, 1.0]
    shell = ClothObjective(rest, np.arange(6)[None, :], [material], dtype=wp.float32, device=device)
    # Measured above the ratio: 1.3e-5, 7.8e-6, 3.0e-6 and 1.3e-6.
    limits = {3e-5: 2e-6, 1e-4: 2e-6, 1e-2: 2e-6, 0.09: 2e-6, 0.1005: 2e-5, 0.15: 1.2e-5, 0.3: 5e-6, 0.5: 2e-6}
    for squash, limit in limits.items():
        for turn in (0.0, 0.6):
            with test.subTest(squash=squash, turn=turn):
                c, s = np.cos(turn), np.sin(turn)
                start = (rest * [squash, 1.0, 1.0] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])).astype(np.float32)
                step = (opened - start).astype(np.float32).astype(float)
                residual = shell.evaluate_host(start.astype(float), step)[1][0]
                exact = shell_residual(rest, start + step, material).ravel()
                test.assertLess(np.linalg.norm(residual - exact), limit * np.linalg.norm(exact))


def test_steady_pull_converges_in_float32(test, device):
    """Two strips under constant end loads, their elements along and across the pull, converge at rest in every step."""
    length, width, tension = 0.1, 0.05, 45.0
    for turned in (False, True):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        points = [(length * i / 4, width * j / 2) for j in range(3) for i in range(5)]
        faces = [
            f for j in range(2) for i in range(4) for a in [5 * j + i] for f in ((a, a + 1, a + 6), (a, a + 6, a + 5))
        ]
        faces = [(b, c, a) for a, b, c in faces] if turned else faces
        mass = np.bincount(np.ravel(faces), minlength=15) * 0.15 * length * width / len(faces) / 3
        mass[7] = 0  # the middle is held
        for (x, y), m in zip(points, mass, strict=True):
            builder.add_particle(wp.vec3(x, y, 0.0), wp.vec3(), float(m))
        for face in faces:
            builder.add_triangle(*face, tri_ke=420, tri_ka=60, tri_kd=0, tri_drag=0, tri_lift=0)
        solver = SolverMonolithic(
            builder.finalize(device=device),
            cloth_inputs=[
                SolverMonolithic.ClothInput(
                    triangle_ids=tuple(range(len(faces))), bending=(1e-6, 4e-6), thickness=5e-4, surface_density=0.15
                )
            ],
            friction_velocity_scale=0.001,
            precision="fp32",
            newton_max_iterations=20,
            linear_max_iterations=2000,
            pcg_mode="production",
            use_cuda_graph=wp.get_device(device).is_cuda,
        )
        ends = [((x == length) - (x == 0)) * (0.5 if y in (0, width) else 1.0) * width / 2 for x, y in points]
        state, rounds = solver.create_state(dt=0.05), []
        for _ in range(5):
            state.particle_f.assign(np.outer(np.array(ends) * tension, (1, 0, 0)).astype(np.float32))
            solver.step(state, state, solver.create_control(), dt=0.05)
            test.assertTrue(solver.last_stats.converged, (turned, rounds, solver.last_stats.failure_reason))
            rounds.append(solver.last_stats.nonlinear_iterations)
        test.assertLessEqual(max(rounds[3:]), 3, rounds)


for device in get_test_devices():
    for function in (
        test_steady_pull_keeps_the_free_direction_quiet,
        test_compressed_face_bounds_its_rounding,
        test_step_from_a_crushed_face,
        test_steady_pull_converges_in_float32,
    ):
        add_function_test(TestClothObjective, function.__name__, function, devices=[device])

if __name__ == "__main__":
    unittest.main()
