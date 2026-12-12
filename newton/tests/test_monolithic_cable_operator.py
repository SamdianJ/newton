# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the element-wise cable operator against its dense assembly in both precisions."""

import unittest

import numpy as np
import warp as wp

from newton.tests.test_monolithic_material_state import scene
from scripts.monolithic_reference.cable_benchmarks import CableBenchmark


def loaded_case(precision, *, segments, angle, steps, device, use_cuda_graph=False):
    """Return a rotated cantilever after ``steps`` loaded steps, with its operator and free rows."""
    case = CableBenchmark(
        "cantilever",
        segments=segments,
        angle=angle,
        precision=precision,
        device=device,
        use_cuda_graph=use_cuda_graph,
        pcg_mode="production" if use_cuda_graph else "diagnostic",
    )
    force = np.zeros((segments + 1, 3), dtype=np.float32)
    force[-1] = 3e-6 * case.rotation[:, case.axis]
    for _ in range(steps):
        case.state.particle_f.assign(force)
        case.solver.step(case.state, case.state, case.control, dt=case.dt)
    operator = case.solver._linear._material_operator
    return case, operator, np.asarray(operator.rows, dtype=int)


class TestMonolithicCableOperator(unittest.TestCase):
    device = "cpu"

    def test_relative_product_equals_dense_elements(self):
        """Apply S B S x from element-relative displacements exactly as the dense element sum, in FP64."""
        _case, operator, rows = loaded_case("fp64", segments=12, angle=30.0, steps=3, device=self.device)
        rng = np.random.default_rng(5)
        n = operator.size
        x, scale = rng.standard_normal(n), rng.uniform(0.5, 2.0, n)
        dense = operator.dense()
        expected = scale * (dense @ (scale * x))
        out = wp.zeros(n, dtype=wp.float64, device=self.device)
        magnitude = wp.zeros_like(out)
        operator.add_product(
            wp.array(x, dtype=wp.float64, device=self.device),
            wp.array(scale, dtype=wp.float64, device=self.device),
            out,
            magnitude=magnitude,
        )
        np.testing.assert_allclose(out.numpy(), expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max())
        self.assertTrue(np.all(magnitude.numpy()[rows] >= np.abs(out.numpy()[rows]) * (1 - 1e-12)))
        outside = np.setdiff1d(np.arange(n), rows)
        self.assertTrue(np.all(out.numpy()[outside] == 0))
        # Each element tangent annihilates a rigid translation of its own vertices,
        # which is what lets it act on displacements relative to its first vertex.
        cable = operator.cables[0]
        shift = np.array([0.3, -0.2, 0.7])
        for matrix, width in ((cable.objective.stretch_b.numpy(), 6), (cable.objective.bend_twist_b.numpy(), 11)):
            translation = np.zeros(width)
            translation[: 3 * (width // 3)] = np.tile(shift, width // 3)
            np.testing.assert_allclose(matrix @ translation, 0, atol=1e-12 * np.abs(matrix).max())

    def test_trial_evaluation_keeps_operator(self):
        """Keep the accepted iterate's element tangents through a trial evaluation.

        A regularization retry after a rejected line search solves again with
        the same operator; a trial must not replace its tangents.
        """
        case, operator, rows = loaded_case("fp64", segments=12, angle=30.0, steps=2, device=self.device)
        solver = case.solver
        solver._evaluate(solver._accepted, case.dt)
        accepted = operator.dense()
        direction = np.zeros(solver._delta.shape[0])
        direction[rows] = 1e-4 * np.random.default_rng(3).standard_normal(rows.size)
        solver._delta.assign(direction.astype(solver._delta.numpy().dtype))
        solver._take_trial(1.0, case.dt)
        self.assertIsNotNone(solver._trial_evaluation(case.dt))
        np.testing.assert_array_equal(operator.dense(), accepted)

    def test_owner_tangent_rebinding(self):
        """Use newly evaluated owner tangents after replacing both cable matrix buffers."""
        for precision in ("fp32", "fp64"):
            _, run = scene(
                cloth=False,
                cables=1,
                precision=precision,
                device=self.device,
                pcg_mode="production",
                use_cuda_graph=wp.get_device(self.device).is_cuda,
            )
            state = run.create_state(dt=0.001)
            run.step(state, state, run.create_control(), dt=0.001)
            self.assertTrue(run.last_stats.converged, run.last_stats)
            operator = run._linear._material_operator
            owner = run._cables[0].objective
            old = owner.stretch_b, owner.bend_twist_b
            saved = [array.numpy().copy() for array in old]
            owner.stretch_b, owner.bend_twist_b = (wp.zeros_like(array) for array in old)
            run._delta.assign(np.linspace(-0.0002, 0.0003, operator.size))
            run._take_trial(0.25, 0.001)
            run._evaluate(run._trial, 0.001, build_tangent=True)
            run._assemble(0, device_result=True)
            dense = np.zeros((operator.size, operator.size))
            matrices = owner.stretch_b.numpy(), owner.bend_twist_b.numpy()
            for kind, element, a, b, row_a, row_b in operator.cables[0].entries():
                dense[row_a, row_b] += matrices[kind][element, a, b]
            direction = wp.array(np.linspace(-0.2, 0.3, operator.size), dtype=run._dtype, device=self.device)
            actual = wp.zeros_like(direction)
            operator.add_product(direction, operator.ones, actual)
            expected = dense @ direction.numpy()
            tolerance = 64 * np.finfo(run._numpy_dtype).eps
            np.testing.assert_allclose(actual.numpy(), expected, rtol=tolerance, atol=tolerance)
            for array, values in zip(old, saved, strict=True):
                np.testing.assert_array_equal(array.numpy(), values)

    def test_float32_soft_mode_is_resolved(self):
        """Keep the FP32 product on a rotated rod's soft bending mode accurate where the assembly is not."""
        case, operator, rows = loaded_case("fp32", segments=128, angle=45.0, steps=1, device=self.device)
        dense = operator.dense()
        mass = case.solver._cables[0].mass.numpy().astype(float) / case.dt**2
        mapping = case.solver._actors.maps["particle_to_global"]
        for particle in range(case.segments + 1):
            if mapping[particle] >= 0:
                dense[mapping[particle] + np.arange(3), mapping[particle] + np.arange(3)] += mass[particle]
        free = rows
        load = np.zeros(operator.size)
        load[mapping[case.segments] : mapping[case.segments] + 3] = 3e-6 * case.rotation[:, case.axis]
        u = np.zeros(operator.size)
        u[free] = np.linalg.solve(dense[np.ix_(free, free)], load[free])
        out = wp.zeros(operator.size, dtype=wp.float32, device=self.device)
        operator.add_product(wp.array(u, dtype=wp.float32, device=self.device), operator.ones, out)
        element = out.numpy().astype(float)
        for particle in range(case.segments + 1):
            if mapping[particle] >= 0:
                index = mapping[particle] + np.arange(3)
                element[index] += np.float32(mass[particle]) * u[index].astype(np.float32).astype(float)
        # Judge the operator, not the rounding of its FP32 input: compare with the
        # exact product of the represented vector.
        represented = u.astype(np.float32).astype(float)
        exact = dense @ represented
        curvature = float(represented @ exact)
        assembled = (dense.astype(np.float32) @ u.astype(np.float32)).astype(float)
        element_error = np.abs(element - exact)[free].max()
        assembled_error = np.abs(assembled - exact)[free].max()
        self.assertLess(element_error, 0.1 * 3e-6)
        self.assertLess(element_error, 0.1 * assembled_error)
        self.assertLess(abs(float(represented @ element) / curvature - 1), 0.05)


@unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
class TestMonolithicCableOperatorCUDA(TestMonolithicCableOperator):
    device = "cuda:0"

    def test_final_evaluation_leaves_prepublication_bound_inactive(self):
        """Only a Newton iterate can defer its assembly to the following publication check."""
        case, _, _ = loaded_case("fp32", segments=8, angle=30.0, steps=1, device=self.device, use_cuda_graph=True)
        problem = case.solver._problem
        case.solver._criterion.physical.fill_(1e6)
        problem.evaluate_accepted(case.dt)
        self.assertFalse(problem.meets_physical_bound)
        problem.evaluate_accepted(case.dt, check_physical_bound=True)
        self.assertTrue(problem.meets_physical_bound)

    def test_element_rounding_is_a_lower_bound_before_assembly(self):
        """Exercise a residual between the force-only and cable-element rounding allowances."""
        case, operator, _ = loaded_case(
            "fp32", segments=8, angle=30.0, steps=2, device=self.device, use_cuda_graph=True
        )
        solver, dt = case.solver, case.dt
        problem, criterion = solver._problem, solver._criterion
        _, residual, _ = problem.evaluate_accepted(dt)
        problem.coordinates()
        magnitude = wp.clone(solver._complete_a)
        operator.add_abs_coordinates(solver._coordinates, magnitude)
        weak, strong = solver._complete_a.numpy(), magnitude.numpy()
        r = np.abs(residual.numpy())
        candidates = np.flatnonzero((strong > 2 * weak) & (r > 0))
        self.assertGreater(candidates.size, 0)
        i = candidates[0]
        physical = np.full(r.size, 1e6, dtype=np.float32)
        physical[i] = 0
        criterion.physical.assign(physical)
        noise = np.zeros(r.size, dtype=np.float32)
        noise[i] = r[i] / (0.5 * weak[i] + 0.5 * strong[i])
        criterion.noise.assign(noise)
        self.assertGreater(r[i], noise[i] * weak[i])
        problem.evaluate_accepted(dt, check_physical_bound=True)
        self.assertTrue(problem.meets_physical_bound)
        noise[i] = 0
        criterion.noise.assign(noise)
        problem.evaluate_accepted(dt, check_physical_bound=True)
        self.assertFalse(problem.meets_physical_bound)


if __name__ == "__main__":
    unittest.main()
