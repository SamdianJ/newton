# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check device qualification and projection of cable common-angle modes."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.cable_gauge import _factor_modes
from newton.tests.test_monolithic_material_state import scene
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_gauge_device(test, device):
    """Keep raw torques, Jacobians, contact factors and directions on device."""
    for precision in ("fp32", "fp64"):
        _, run = scene(
            cloth=False,
            cables=2,
            fixed_theta=(False, False),
            precision=precision,
            device=device,
            pcg_mode="production",
            use_cuda_graph=device.is_cuda,
        )
        state = run.create_state(dt=0.001)
        run.step(state, state, run.create_control(), dt=0.001)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        direction = np.linspace(-0.5, 0.7, run._delta.size, dtype=run._numpy_dtype)
        expected = direction.copy()
        for cable in run._cables:
            rows = cable.rows_host[3 * cable.ids.size :]
            test.assertTrue(np.all(rows >= 0))
            expected[rows] -= expected[rows].mean(dtype=np.float64)
        run._delta.assign(direction)
        records = run._contact.pool.records
        arrays = [
            run._delta,
            records.factor_count,
            records.factor_offsets,
            records.factor_columns,
            records.factor_values,
            records.factor_weights,
        ]
        arrays.extend(a for cable in run._cables for a in (cable.raw, cable.objective.jacobian))
        pointers = {a.ptr for a in arrays if a.size}
        numpy = wp.array.numpy

        def read(array, *args, pointers=pointers, numpy=numpy, **kwargs):
            if array.size and array.ptr in pointers:
                raise AssertionError("Cable gauge read a physical payload")
            return numpy(array, *args, **kwargs)

        with patch.object(wp.array, "numpy", read):
            run._settle_cable_gauges()
            # A subsequent trial may remove a null mode; the accepted operator
            # must keep its own pins until another linearization commits them.
            run._gauges.pins.fill_(-1)
            run._project_gauges()
        np.testing.assert_allclose(run._delta.numpy(), expected, rtol=0, atol=4 * np.finfo(run._numpy_dtype).eps)


def test_factor_modes(test, device):
    """Handle unsorted group rows and first, middle, trailing or entirely empty factors."""
    for dtype, native in ((wp.float32, np.float32), (wp.float64, np.float64)):
        row_actor = np.array([-1, 0, 1, 0, 2, -1, 2, 0], dtype=np.int32)
        columns = np.array([1, 2, 3, 7, 4, 6, 5], dtype=np.int32)
        values = np.array([1, 3, -1, 0, 2, -2, 8], dtype=native)
        offsets = np.array([0, 0, 4, 4, 4, 7, 7], dtype=np.int32)
        weights = np.ones(6, dtype=native)
        count = wp.array([6], dtype=int, device=device)
        arrays = [
            wp.array(a, dtype=d, device=device)
            for a, d in ((offsets, int), (columns, int), (values, dtype), (weights, dtype), (row_actor, int))
        ]
        blocked = wp.zeros(3, dtype=int, device=device)
        for kind in ("interleaved", "empty", "zero_count", "positive", "zero_weight", "negative_weight"):
            host_offsets = np.zeros_like(offsets) if kind == "empty" else offsets
            host_values = values.copy()
            host_weights = weights.copy()
            if kind in ("positive", "zero_weight", "negative_weight"):
                host_values[5] += native(0.5)
            if kind == "zero_weight":
                host_weights[4] = 0
            if kind == "negative_weight":
                # A curved contact target gives a negative tangential weight; it still couples its rows.
                host_weights[4] = -1
            active = 0 if kind == "zero_count" else 6
            count.fill_(active)
            arrays[0].assign(host_offsets)
            arrays[2].assign(host_values)
            arrays[3].assign(host_weights)
            expected = np.zeros(3, dtype=np.int32)
            for factor in range(active):
                if host_weights[factor] != 0:
                    part = slice(host_offsets[factor], host_offsets[factor + 1])
                    for actor in range(3):
                        if host_values[part][row_actor[columns[part]] == actor].sum() != 0:
                            expected[actor] = 1
            blocked.zero_()
            wp.launch(_factor_modes, 6, [count, *arrays, blocked], device=device)
            np.testing.assert_array_equal(blocked.numpy(), expected)


def _cable_reference(points, fixed_theta=None, *, ground=False):
    """The material reference of one cable through ``points`` (stored as FP32 by the model), theta free by default."""
    from newton._src.solvers.monolithic.material_inputs import _MaterialInputs  # noqa: PLC0415
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    for point in points:
        builder.add_particle(tuple(float(v) for v in point), (0, 0, 0), mass=0.0)  # prescribed: no mass check
    if ground:
        builder.add_ground_plane()
    model = builder.finalize(device="cpu")
    stored = model.particle_q.numpy().astype(np.float64)
    tangent = np.diff(stored, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    helper = np.where(np.abs(tangent[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    director = np.cross(tangent, helper)
    director /= np.linalg.norm(director, axis=1)[:, None]
    cable = SolverMonolithic.CableInput(
        particle_ids=np.arange(len(points)),
        EA=10,
        bending=np.eye(2),
        GJ=1,
        radius=0.01,
        linear_density=1,
        rest_theta=np.zeros(len(points) - 1),
        rest_director=director,
        fixed_theta=np.zeros(len(points) - 1, dtype=bool) if fixed_theta is None else fixed_theta,
    )
    return _MaterialInputs(model, cable_inputs=[cable]).cable[0]


def _objective_strain(reference, dtype):
    from newton._src.solvers.monolithic.cable import CableObjective  # noqa: PLC0415
    from newton._src.solvers.monolithic.material_inputs import _straightens  # noqa: PLC0415

    stiffness = (reference["EA"], reference["bending"], reference["GJ"])
    objective = CableObjective(
        reference["positions"],
        reference["rest_theta"],
        reference["rest_director"],
        stiffness,
        dtype=dtype,
        device="cpu",
        straighten=_straightens(reference["bending"], reference["fixed_theta"]),
    )
    return objective.rest_strain.numpy()


class TestCableGauge(unittest.TestCase):
    def test_straight_generic_cable_keeps_spin_gauge(self):
        """A straight cable in a generic direction stays a free-spin gauge after its coordinates are stored in FP32.

        Rounding the stored coordinates turns each vertex by ~1e-7 rad; the cable is still straight, so its rest
        curvature is zero and its common spin is a null mode in both precisions (P11 PR-04 R4).
        """
        direction = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
        for origin in ([0.3, -0.7, 1.1], [7.0, 3.0, -5.0]):
            with self.subTest(origin=origin):
                points = np.asarray(origin) + np.linspace(0.0, 1.0, 21)[:, None] * direction
                reference = _cable_reference(points)
                self.assertTrue(bool(reference["gauge"]))
                np.testing.assert_array_equal(reference["rest_curvature"], 0.0)
                for dtype in (wp.float32, wp.float64):
                    np.testing.assert_array_equal(_objective_strain(reference, dtype)[:, :2], 0.0)

    def test_ground_scene_straightens_without_permanent_gauge(self):
        """A particle-colliding shape leaves the spin to the per-iteration gauge, but the straight cable is still
        straightened, so its spin is an exact null mode that the pin can hold (P11 PR-04 review)."""
        direction = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
        points = np.asarray([0.3, -0.7, 1.1]) + np.linspace(0.0, 1.0, 21)[:, None] * direction
        reference = _cable_reference(points, ground=True)
        self.assertFalse(bool(reference["gauge"]))
        np.testing.assert_array_equal(reference["rest_curvature"], 0.0)

    def test_objective_rest_shape_matches_reference(self):
        """The objective and the material reference derive the same rest curvature, bit for bit."""
        direction = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
        straight = np.asarray([0.3, -0.7, 1.1]) + np.linspace(0.0, 1.0, 21)[:, None] * direction
        clamped = np.zeros(20, dtype=bool)
        clamped[0] = True
        angles = np.linspace(0.0, 0.5, 11)
        arc = np.c_[1.0 + 0.3 * np.cos(angles), 0.3 * np.sin(angles), np.zeros_like(angles)]
        cases = {
            "gauge": _cable_reference(straight),
            "ground": _cable_reference(straight, ground=True),
            "clamped": _cable_reference(straight, clamped),
            "arc": _cable_reference(arc),
        }
        for name, reference in cases.items():
            with self.subTest(case=name):
                strain = _objective_strain(reference, wp.float64)[:, :2]
                self.assertEqual(strain.tobytes(), np.ascontiguousarray(reference["rest_curvature"]).tobytes())

    def test_far_mild_arc_keeps_rest_curvature(self):
        """Far from the origin the rounding bound grows with |x| / L; an arc above it keeps its curvature.

        Each vertex of this arc (100 m out, 5 mm edges, radius 0.326 m) turns by 3.19 times the per-vertex FP32
        rounding bound eps32 * M * (1/L_prev + 1/L_next): above the admitted twice that, below the earlier
        2 * sqrt(3) times, which straightened it.
        """
        radius, edge = 0.326, 0.005
        angles = np.arange(6) * edge / radius
        arc = np.c_[100.0 + radius * np.cos(angles), radius * np.sin(angles), np.zeros_like(angles)]
        reference = _cable_reference(arc)
        self.assertFalse(bool(reference["gauge"]))
        curvature = np.linalg.norm(reference["rest_curvature"], axis=1)
        np.testing.assert_allclose(curvature, edge / radius, rtol=0.5)

    def test_float32_generated_straight_cable_is_straightened(self):
        """Inputs built in float32 arithmetic far from the origin carry more than one rounding; still straight."""
        direction = np.array([1.0, 2.0, 3.0], dtype=np.float32) / np.float32(np.sqrt(14.0))
        origin = np.array([30.0, -40.0, 25.0], dtype=np.float32)
        points = origin + np.linspace(0.0, 1.0, 21, dtype=np.float32)[:, None] * direction
        reference = _cable_reference(points.astype(np.float64))
        self.assertTrue(bool(reference["gauge"]))
        np.testing.assert_array_equal(reference["rest_curvature"], 0.0)

    def test_clamped_straight_cable_keeps_stored_curvature(self):
        """A cable without a free-spin gauge keeps the curvature of its stored coordinates.

        With one theta fixed the common spin is not a null mode, so nothing is gained by straightening; the rest
        shape stays the stored shape and the cable starts without a rounding-level prestress.
        """
        direction = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
        points = np.asarray([0.3, -0.7, 1.1]) + np.linspace(0.0, 1.0, 21)[:, None] * direction
        fixed = np.zeros(20, dtype=bool)
        fixed[0] = True
        reference = _cable_reference(points, fixed)
        self.assertFalse(bool(reference["gauge"]))
        self.assertGreater(np.count_nonzero(reference["rest_curvature"]), 0)
        for dtype in (wp.float32, wp.float64):
            self.assertGreater(np.count_nonzero(_objective_strain(reference, dtype)[:, :2]), 0)

    def test_curved_cable_keeps_rest_curvature(self):
        """Only rounding-level turning is removed: an arc keeps its curvature, even with one short edge far out."""
        angles = np.linspace(0.0, 0.5, 11)
        arc = np.c_[1.0 + 0.3 * np.cos(angles), 0.3 * np.sin(angles), np.zeros_like(angles)]
        # One 50 um edge inside the arc: its own rounding bound must not reach the other vertices.
        short = arc[5] + 5e-5 * (arc[6] - arc[5]) / np.linalg.norm(arc[6] - arc[5])
        arc = np.insert(arc, 6, short, axis=0)
        reference = _cable_reference(arc)
        self.assertFalse(bool(reference["gauge"]))
        curvature = np.linalg.norm(reference["rest_curvature"], axis=1)
        # Nothing is zeroed: the arc vertices turn by ~0.05 rad, the vertex splitting a chord by ~2e-4.
        self.assertEqual(np.count_nonzero(curvature), len(curvature))
        np.testing.assert_allclose(np.delete(curvature, 5), 0.05, rtol=1e-2)

    def test_exactly_straight_cable_keeps_signed_zeros(self):
        """A cable whose rest curvature is already zero keeps its bytes (structure identities hash them)."""
        from newton._src.solvers.monolithic.material_inputs import _cable_geometry  # noqa: PLC0415

        points = np.c_[np.linspace(0.0, 1.0, 9), np.zeros(9), np.zeros(9)]
        reference = _cable_reference(points)
        director = reference["rest_director"]
        tangent = np.diff(reference["positions"], axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        cross = np.cross(tangent[:-1], tangent[1:])
        raw = 2 * cross / (1 + np.sum(tangent[:-1] * tangent[1:], axis=1)[:, None])
        geometry = _cable_geometry(reference["positions"], director, straighten=True)
        self.assertEqual(geometry[2].tobytes(), raw.tobytes())


def _off_contact_cable_run(precision, steps, device, *, generic=False, pcg_mode="diagnostic"):
    """A free-theta isotropic cable above a ground plane, never touching it, pinned at both ends under tilted gravity.

    The ground makes the common spin a per-iteration gauge (not permanent); with zero rest curvature (exact when
    axis-aligned, straightened when ``generic``) and isotropic bending the spin is an exact null mode of the tangent.
    Returns (converged, rolled back, max |theta|).
    """
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    n = 21
    builder = newton.ModelBuilder(gravity=(0.0, -3.0, -9.81))
    direction = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0) if generic else np.array([1.0, 0.0, 0.0])
    points = np.asarray([0.3, -0.7, 1.1]) + np.linspace(0.0, 1.0, n)[:, None] * direction
    stored = points.astype(np.float32).astype(np.float64)
    lengths = np.linalg.norm(np.diff(stored, axis=0), axis=1)
    density = 0.05
    mass = np.zeros(n)
    mass[:-1] += lengths * density / 2
    mass[1:] += lengths * density / 2
    for i, point in enumerate(points):
        builder.add_particle(tuple(point), (0, 0, 0), mass=0.0 if i in (0, n - 1) else float(mass[i]))
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    tangent = np.diff(stored, axis=0) / lengths[:, None]
    director = np.cross(tangent, [0.0, 0.0, 1.0] if not generic else [1.0, 0.0, 0.0])
    director /= np.linalg.norm(director, axis=1)[:, None]
    cable = SolverMonolithic.CableInput(
        particle_ids=np.arange(n),
        EA=100.0,
        bending=np.eye(2) * 1e-3,
        GJ=1e-3,
        radius=0.002,
        linear_density=density,
        rest_theta=np.zeros(n - 1),
        rest_director=director,
        fixed_theta=np.zeros(n - 1, dtype=bool),
    )
    solver = SolverMonolithic(
        model,
        cable_inputs=[cable],
        friction_velocity_scale=0.1,
        mass_mode="lumped",
        precision=getattr(SolverMonolithic.Precision, precision.upper()),
        pcg_mode=pcg_mode,
        use_cuda_graph=pcg_mode == "production" and wp.get_device(device).is_cuda,
    )
    assert not bool(solver._materials.cable[0]["gauge"])  # the per-iteration gauge, not the permanent one
    state, control = solver.create_state(dt=1e-3), solver.create_control()
    converged = rolled_back = 0
    for _ in range(steps):
        solver.step(state, state, control, dt=1e-3)
        converged += bool(solver.last_stats.converged)
        rolled_back += bool(solver.last_stats.rolled_back)
    assert float(state.particle_q.numpy()[:, 2].min()) > 0.5  # never in contact with the ground
    return converged, rolled_back, float(np.abs(state._monolithic_coupled.cable_theta.numpy()).max())


def test_pinned_spin_stays_bounded(test, device):
    """The per-iteration pin keeps an exact null spin out of every PCG direction.

    Lifting the pinned row only in the preconditioner let FP64 PCG grow the common spin along the singular
    operator (theta reached ~1e20 while every step reported convergence) and FP32 roll back. With the pinned
    row held at zero the theta stay at rounding level and every step converges in both precisions.
    """
    for pcg_mode in ("diagnostic", "production"):
        for generic in (False, True):
            for precision in ("fp64", "fp32"):
                with test.subTest(pcg_mode=pcg_mode, generic=generic, precision=precision):
                    converged, rolled_back, theta = _off_contact_cable_run(
                        precision, 30, device, generic=generic, pcg_mode=pcg_mode
                    )
                    test.assertEqual((converged, rolled_back), (30, 0))
                    test.assertLess(theta, 1e-6)


class TestCableGaugeOffContact(unittest.TestCase):
    pass


add_function_test(
    TestCableGaugeOffContact,
    "test_pinned_spin_stays_bounded",
    test_pinned_spin_stays_bounded,
    devices=get_test_devices(),
)
add_function_test(TestCableGauge, "test_gauge_device", test_gauge_device, devices=get_test_devices())
add_function_test(TestCableGauge, "test_factor_modes", test_factor_modes, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
