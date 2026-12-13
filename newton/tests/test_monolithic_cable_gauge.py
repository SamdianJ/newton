# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check device qualification and projection of cable common-angle modes."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.cable_gauge import _factor_modes
from newton.solvers.experimental.monolithic import SolverMonolithic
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


FREE_SPIN_NODES = 9
FREE_SPIN_SPACING = 0.1


def _free_spin_cable(device, precision, *, torque=None):
    """A straight-rest, isotropic, all-free-theta cable whose step-start state is twisted and whose prediction is
    bent, so the step starts with internal bend-twist torques far above the 1e-13 N m torque target."""
    nodes, spacing = FREE_SPIN_NODES, FREE_SPIN_SPACING
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    masses = np.full(nodes, 0.1 * spacing)
    masses[[0, -1]] *= 0.5
    ids = tuple(builder.add_particle((spacing * i, 0.0, 0.0), (0, 0, 0), mass=float(m)) for i, m in enumerate(masses))
    model = builder.finalize(device=device)
    rod = SolverMonolithic.CableInput(
        particle_ids=ids,
        EA=100.0,
        bending=np.eye(2) * 0.05,
        GJ=0.05,
        radius=0.005,
        linear_density=0.1,
        rest_theta=np.zeros(nodes - 1),
        rest_director=np.tile((0.0, 1.0, 0.0), (nodes - 1, 1)),
        fixed_theta=np.zeros(nodes - 1, dtype=bool),
    )
    solver = SolverMonolithic(
        model,
        cable_inputs=[rod],
        precision=precision,
        newton_max_iterations=30,
        publish_policy="strict",
        friction_velocity_scale=0.1,
        mass_mode="lumped",
    )
    dt = 0.01
    state = solver.create_state(dt=dt)
    history = state._monolithic_coupled
    rng = np.random.default_rng(7)
    theta = history.cable_theta.numpy().astype(np.float64)
    # Differential twist on every free angle; edge 0 keeps the permanent gauge value.
    theta[1:] += rng.uniform(-0.6, 0.6, nodes - 2)
    history.cable_theta.assign(theta.astype(history.cable_theta.numpy().dtype))
    s = np.linspace(0.0, 1.0, nodes)
    velocity = np.column_stack((np.zeros(nodes), 0.8 * np.sin(np.pi * s), 0.3 * np.sin(2 * np.pi * s)))
    state.particle_qd.assign(velocity.astype(np.float32))
    solver.reset_state(state, dt=dt)
    control = solver.create_control()
    if torque is not None:
        values = np.zeros(nodes - 1)
        values[nodes // 2] = torque
        control._monolithic_cable.torque.assign(values)
    return solver, state, control


def _gauge_rejection(stats):
    return stats.rolled_back and "incompatible net torque" in str(stats.failure_reason)


def test_fp32_compatible_spin_is_not_rejected(test, device):
    """Publish a free common spin without axial load although its internal bend-twist torques are large.

    The internal torques cancel on the common spin in exact arithmetic; their FP32 sum does not. FP64 on the same
    scene is the control that the configuration is compatible and solvable."""
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.name):
            solver, state, control = _free_spin_cable(device, precision)
            theta = state._monolithic_coupled.cable_theta.numpy().astype(np.float64)
            twist_torque = 0.05 * np.abs(np.diff(theta)).max() / FREE_SPIN_SPACING
            test.assertGreater(twist_torque, 1e-3)
            solver.step(state, state, control, dt=0.01)
            stats = solver.last_stats
            raw = solver._cables[0].raw.numpy()[3 * FREE_SPIN_NODES :].astype(np.float64)
            test.assertFalse(
                _gauge_rejection(stats),
                f"{precision.name}: compatible common spin rejected: {stats.status.value}: {stats.failure_reason}; "
                f"sum raw theta {raw.sum():.3e} N m, sum |raw| {np.abs(raw).sum():.3e} N m",
            )
            test.assertFalse(stats.rolled_back, f"{precision.name}: {stats.status.value}: {stats.failure_reason}")
            if precision == SolverMonolithic.Precision.FP64:
                test.assertTrue(stats.converged, f"{stats.status.value}: {stats.failure_reason}")
            # The permanent gauge angle stays on its rest value.
            test.assertEqual(float(state._monolithic_coupled.cable_theta.numpy()[0]), 0.0)


def test_fp32_applied_axial_torque_is_still_rejected(test, device):
    """Roll back a net applied axial torque on a free common spin in FP32: it has no static solution."""
    solver, state, control = _free_spin_cable(device, SolverMonolithic.Precision.FP32, torque=1e-3)
    solver.step(state, state, control, dt=0.01)
    test.assertTrue(_gauge_rejection(solver.last_stats), solver.last_stats)
    # An evaluation rejection, not a linear-solver failure.
    test.assertEqual(solver.last_stats.status, SolverMonolithic.Status.CABLE_SPIN_INCOMPATIBLE)


def _clamped_cable(device, precision, direction, *, far_shape=False, pcg_mode="diagnostic"):
    """A straight-rest isotropic cable along ``direction`` with vertex 0 clamped and every angle free.

    The Model stores positions in float32, so a straight cable along a general direction keeps a rest curvature
    at rounding level. ``far_shape`` adds a static particle-colliding sphere out of reach, which rules out the
    permanent gauge without ever touching the cable."""
    d = np.asarray(direction, dtype=float)
    d /= np.linalg.norm(d)
    normal = np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0))
    normal /= np.linalg.norm(normal)
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    if far_shape:
        builder.add_shape_sphere(-1, xform=wp.transform((0.0, 0.0, -10.0), wp.quat_identity()), radius=0.1)
    nodes, spacing = 9, 0.05
    ids = tuple(
        builder.add_particle(
            tuple(spacing * i * d), (0, 0, 0), mass=0.0 if i == 0 else 0.1 * spacing * (0.5 if i == nodes - 1 else 1.0)
        )
        for i in range(nodes)
    )
    model = builder.finalize(device=device)
    rod = SolverMonolithic.CableInput(
        particle_ids=ids,
        EA=100.0,
        bending=np.eye(2) * 0.01,
        GJ=0.01,
        radius=0.005,
        linear_density=0.1,
        rest_theta=np.zeros(nodes - 1),
        rest_director=np.tile(normal, (nodes - 1, 1)),
        fixed_theta=np.zeros(nodes - 1, dtype=bool),
    )
    solver = SolverMonolithic(
        model,
        cable_inputs=[rod],
        precision=precision,
        pcg_mode=pcg_mode,
        use_cuda_graph=pcg_mode == "production" and wp.get_device(device).is_cuda,
        newton_max_iterations=30,
        publish_policy="strict",
        friction_velocity_scale=0.1,
        mass_mode="lumped",
    )
    force = np.zeros((nodes, 3))
    force[-1] = 0.02 * normal + 0.01 * np.cross(d, normal)
    return solver, force


def _removed_net_bound(solver):
    """Largest common-spin net the gauge may remove from cable 0: the rounding of its free-angle rows plus the
    bending stress acting on its rest curvature (zero for an exactly straight rest shape)."""
    cable, reference = solver._cables[0], solver._materials.cable[0]
    rounding = 64 * np.finfo(solver._numpy_dtype).eps * cable.absolute.numpy()[3 * cable.ids.size :].astype(float).sum()
    objective = cable.objective
    energy = np.maximum(objective.bend_twist_energy.numpy().astype(float)[:, 0], 0)
    stress = np.sqrt(2 * float(np.asarray(reference["bending"])[0, 0]) * energy / objective.dual.numpy().astype(float))
    rest = np.linalg.norm(np.asarray(reference["rest_curvature"], dtype=float), axis=1)
    return rounding + 2 * float(np.sum(stress * rest))


def test_generic_direction_straight_cable(test, device):
    """Bend a straight cable laid along a general direction as well as one laid along an axis.

    Its float32 rest positions leave a rest curvature of about 2e-7 that must count as straight: otherwise the
    common spin gets neither the permanent gauge nor a temporary pin and only the stiffness of that rounding,
    which costs regularized retries and stops the step. A net axial torque must still be rejected."""
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.name):
            solver, force = _clamped_cable(device, precision, (1.0, 2.0, 3.0))
            state, control = solver.create_state(dt=0.01), solver.create_control()
            for step in range(8):
                state.particle_f.assign(force)
                solver.step(state, state, control, dt=0.01)
                stats = solver.last_stats
                test.assertTrue(stats.converged, f"step {step}: {stats.status.value}: {stats.failure_reason}")
                test.assertEqual(stats.regularization_retries, 0, f"step {step}")
            solver, _ = _clamped_cable(device, precision, (1.0, 2.0, 3.0))
            state, control = solver.create_state(dt=0.01), solver.create_control()
            control._monolithic_cable.torque.assign(np.r_[np.zeros(4), 1e-3, np.zeros(3)])
            solver.step(state, state, control, dt=0.01)
            test.assertTrue(solver.last_stats.rolled_back)
            test.assertEqual(solver.last_stats.status, SolverMonolithic.Status.CABLE_SPIN_INCOMPATIBLE)


def test_bent_straight_cable_pins_common_spin(test, device, pcg_mode="diagnostic"):
    """Pin the free common spin of a bent cable whose rest shape is straight but which has no permanent gauge.

    Isotropic bending about a straight rest shape does not constrain a common rotation of the material angles,
    however the cable is bent, so the gauge pins one angle. The step must then solve without regularized retries,
    along an axis and along a general direction (whose rounding-level rest curvature counts as straight), and a
    net axial torque on the spin is rejected."""
    for direction in ((1.0, 0.0, 0.0), (1.0, 2.0, 3.0)):
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            with test.subTest(direction=direction, precision=precision.name):
                solver, force = _clamped_cable(device, precision, direction, far_shape=True, pcg_mode=pcg_mode)
                test.assertFalse(bool(solver._materials.cable[0]["gauge"]))
                state, control = solver.create_state(dt=0.01), solver.create_control()
                gauges = solver._gauges
                for step in range(8):
                    state.particle_f.assign(force)
                    solver.step(state, state, control, dt=0.01)
                    stats = solver.last_stats
                    test.assertTrue(stats.converged, f"step {step}: {stats.status.value}: {stats.failure_reason}")
                    test.assertEqual(stats.regularization_retries, 0, f"step {step}")
                    test.assertEqual(int(gauges.pins.numpy()[0]), int(gauges.first_rows.numpy()[0]), f"step {step}")
                    # The removed net is rounding, plus the bending of a rounding-level rest curvature: no load hides.
                    net = stats.variational["cable_pinned_net_torque"]["cable_0"]
                    test.assertLessEqual(abs(net), _removed_net_bound(solver), f"step {step}")
                control._monolithic_cable.torque.assign(np.r_[np.zeros(4), 1e-3, np.zeros(3)])
                state.particle_f.assign(force)
                solver.step(state, state, control, dt=0.01)
                test.assertTrue(solver.last_stats.rolled_back)
                test.assertEqual(solver.last_stats.status, SolverMonolithic.Status.CABLE_SPIN_INCOMPATIBLE)


def test_bent_straight_cable_pins_common_spin_production(test, device):
    """The pinned common spin in production PCG, with CUDA graphs on CUDA.

    On CUDA in FP32 a cable of at most 32 blocks applies its factor in one launch (``_apply_short_cables``); it must
    solve the pinned row as the level kernels do, so the preconditioner agrees with the lifted PCG operator."""
    test_bent_straight_cable_pins_common_spin(test, device, pcg_mode="production")


def test_bound_judges_the_residual_without_the_pinned_mean(test, device, pcg_mode="diagnostic"):
    """An FP32 evaluation judges each row's physical bound on the residual the criterion assesses: the one without
    the pinned common spin's mean. Judged with the mean, a row inside its bound only before the removal ended the
    Newton loop, and the final assessment of the same residual without the mean then failed the step instead of
    iterating further (P10b PR-08c)."""
    solver, force = _clamped_cable(
        device, SolverMonolithic.Precision.FP32, (1.0, 2.0, 3.0), far_shape=True, pcg_mode=pcg_mode
    )
    state, control, dt = solver.create_state(dt=0.01), solver.create_control(), 0.01
    state.particle_f.assign(force)
    solver.step(state, state, control, dt=dt)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    problem, criterion, gauges = solver._problem, solver._criterion, solver._gauges
    with patch.object(gauges, "_remove_mean"):
        problem.evaluate_accepted(dt, check_physical_bound=True)
    with_mean = np.abs(solver._complete_r.numpy())
    problem.evaluate_accepted(dt, check_physical_bound=True)
    test.assertGreaterEqual(int(gauges.pins.numpy()[0]), 0, "the common spin is pinned")
    without_mean = np.abs(solver._complete_r.numpy())
    test.assertTrue((without_mean > with_mean).any(), "the removal enlarges some row")
    noise = criterion.noise.numpy()
    criterion.noise.zero_()
    try:
        for physical, inside in ((with_mean, False), (np.maximum(with_mean, without_mean), True)):
            with test.subTest(inside=inside):
                criterion.physical.assign(physical)
                problem.evaluate_accepted(dt, check_physical_bound=True)
                test.assertIs(problem.meets_physical_bound, inside)
    finally:
        criterion.noise.assign(noise)
    # With the rounding allowance alone, the bound is the host's judgement of the residual without the mean against
    # noise * m, where m includes the cable operator's |B| |u| when those terms join the bound.
    if pcg_mode == "production" and wp.get_device(device).is_cuda:
        test.assertTrue(problem._bound_work, "the CUDA graph cable scene adds its operator terms to the bound")
    criterion.physical.zero_()
    problem.evaluate_accepted(dt, check_physical_bound=True)
    magnitude = (problem._bound_work[1] if problem._bound_work else solver._complete_a).numpy()
    allowance = noise * magnitude
    test.assertTrue(np.isfinite(allowance).all())
    expected = bool((np.abs(solver._complete_r.numpy()) <= allowance).all())
    test.assertIs(problem.meets_physical_bound, expected)


def test_bound_judges_the_residual_without_the_pinned_mean_production(test, device):
    """The same in production PCG, with CUDA graphs on CUDA (where the cable operator's terms join the bound)."""
    test_bound_judges_the_residual_without_the_pinned_mean(test, device, pcg_mode="production")


class TestCableGauge(unittest.TestCase):
    pass


add_function_test(TestCableGauge, "test_gauge_device", test_gauge_device, devices=get_test_devices())
add_function_test(TestCableGauge, "test_factor_modes", test_factor_modes, devices=get_test_devices())
add_function_test(
    TestCableGauge,
    "test_fp32_compatible_spin_is_not_rejected",
    test_fp32_compatible_spin_is_not_rejected,
    devices=get_test_devices(),
)
add_function_test(
    TestCableGauge,
    "test_fp32_applied_axial_torque_is_still_rejected",
    test_fp32_applied_axial_torque_is_still_rejected,
    devices=get_test_devices(),
)
add_function_test(
    TestCableGauge,
    "test_generic_direction_straight_cable",
    test_generic_direction_straight_cable,
    devices=get_test_devices(),
)
add_function_test(
    TestCableGauge,
    "test_bent_straight_cable_pins_common_spin",
    test_bent_straight_cable_pins_common_spin,
    devices=get_test_devices(),
)
add_function_test(
    TestCableGauge,
    "test_bent_straight_cable_pins_common_spin_production",
    test_bent_straight_cable_pins_common_spin_production,
    devices=get_test_devices(),
)


for function in (
    test_bound_judges_the_residual_without_the_pinned_mean,
    test_bound_judges_the_residual_without_the_pinned_mean_production,
):
    add_function_test(TestCableGauge, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
