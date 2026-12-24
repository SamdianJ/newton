# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Exercise the fixed masked policy using real kernels and small dense systems."""

import ast
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import pcg_production as impl
from newton._src.solvers.monolithic.linear_types import (
    MonolithicLinearLayout,
    MonolithicLinearStatus,
    MonolithicPcgWarmStart,
)
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests import test_monolithic_linear_assembly as fixtures
from newton.tests.monolithic_pcg_oracle import decide_restart, solve_fixed
from newton.tests.monolithic_test_utils import build_contact_free_coupled_fixture, build_tiny_cpu_fixture
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import benchmark_pcg as benchmark


def make_plan(device, matrix, rhs, *, nq=1, config=None, scale=None, lower_q=None, lower_x=None, empty=False):
    matrix = np.asarray(matrix, dtype=np.float32)
    n = len(matrix)
    nx = (n - nq) // 3
    return impl.MaskedPcgPlan(
        offsets=wp.array(
            np.zeros(n + 1, dtype=np.int32) if empty else np.arange(n + 1, dtype=np.int32) * n, device=device
        ),
        columns=wp.array(np.tile(np.arange(n, dtype=np.int32), n), device=device),
        values=wp.array(matrix.reshape(-1), device=device),
        scale=wp.array(
            np.ones(n, dtype=np.float32) if scale is None else np.asarray(scale, dtype=np.float32), device=device
        ),
        q_cholesky=wp.array(
            np.eye(nq, dtype=np.float32) if lower_q is None else np.asarray(lower_q, dtype=np.float32), device=device
        ),
        x_cholesky=wp.array(
            np.tile(np.eye(3, dtype=np.float32), (nx, 1, 1))
            if lower_x is None
            else np.asarray(lower_x, dtype=np.float32),
            dtype=wp.mat33,
            device=device,
        ),
        rhs_hat=wp.array(np.asarray(rhs, dtype=np.float32), device=device),
        y=wp.zeros(n, dtype=float, device=device),
        config=config or impl.MaskedPcgConfig(maximum_iterations=11, true_residual_interval=5),
    )


def solve(plan, *, warm=False, regularization=0.0, graph=False):
    plan.set_solve_parameters(regularization=regularization, zero_initial_guess=not warm)
    if graph:
        if plan.graph is None:
            plan.capture()
        plan.replay()
    else:
        plan.enqueue_solve()
    return plan.collect_result()


def test_small_systems(test, device):
    """Solve coupled, q-only and x-only systems against a dense oracle."""
    for nq, nx in ((2, 0), (0, 1), (2, 2)):
        n = nq + 3 * nx
        rng = np.random.default_rng(42)
        v = rng.normal(size=(n, n)).astype(np.float32)
        a = v.T @ v + np.eye(n, dtype=np.float32) * 5
        rhs = np.linspace(-1, 2, n, dtype=np.float32)
        cfg = impl.MaskedPcgConfig(maximum_iterations=50, true_residual_interval=5)
        plan = make_plan(device, a, rhs, nq=nq, config=cfg)
        result = solve(plan)
        test.assertEqual(result.status, impl.ProductionStatus.SUCCESS)
        test.assertTrue(result.output_valid)
        test.assertLessEqual(max(result.ratios), cfg.linear_tolerance)
        np.testing.assert_allclose(plan.y.numpy(), np.linalg.solve(a.astype(float), rhs), rtol=3e-4, atol=2e-5)


def test_exact_wait_and_slots(test, device):
    """Freeze exact solutions until the fixed check and reset all replay counters."""
    for k, m in ((1, 10), (3, 10), (11, 5), (10, 5)):
        cfg = impl.MaskedPcgConfig(maximum_iterations=k, true_residual_interval=m)
        plan = make_plan(device, np.eye(4), [1, 2, 3, 4], config=cfg)
        result = solve(plan)
        test.assertEqual(result.status, impl.ProductionStatus.SUCCESS)
        test.assertEqual(result.iterations, 1)
        test.assertEqual(result.convergence_slot, min(k, m))
        test.assertEqual(result.true_residual_checks, 2)
        test.assertEqual(result.iteration_slots, k)
        test.assertEqual(result.residual_replacements, 0)
        before = plan.y.numpy().copy()
        result = solve(plan, warm=True)
        test.assertEqual(result.iterations, 0)
        test.assertEqual(result.convergence_slot, 0)
        test.assertEqual(result.true_residual_checks, 1)
        np.testing.assert_array_equal(plan.y.numpy(), before)


def test_curvature_and_reset(test, device):
    """Latch nonpositive curvature without extra checks and recover next solve."""
    for value in (0, -1):
        plan = make_plan(device, np.eye(4) * value, [1, 0, 0, 0])
        plan.delta.fill_(17)
        result = solve(plan)
        test.assertEqual(result.status, impl.ProductionStatus.NON_POSITIVE_CURVATURE)
        test.assertEqual(result.failure_slot, 1)
        test.assertEqual(result.true_residual_checks, 1)
        test.assertEqual(result.iterations, 0)
        test.assertFalse(result.output_valid)
        np.testing.assert_array_equal(plan.delta.numpy(), np.full(4, 17))
        plan.values.assign(np.eye(4, dtype=np.float32).reshape(-1))
        result = solve(plan)
        test.assertEqual(result.status, impl.ProductionStatus.SUCCESS)
        test.assertEqual(result.failure_slot, -1)


def test_large_finite_dot(test, device):
    """Avoid rejecting a finite required dot because an unused square overflows."""
    plan = make_plan(device, np.eye(4), [1e20, 0, 0, 0], lower_q=[[1e10]], lower_x=[np.eye(3) * 1e10])
    result = solve(plan, regularization=1e20)
    test.assertEqual(result.status, impl.ProductionStatus.SUCCESS)
    np.testing.assert_allclose(plan.y.numpy(), [1, 0, 0, 0], rtol=1e-5)


def test_nonfinite_max_and_recovery_output(test, device):
    """Preserve failure freshness and withhold nonfinite recovered directions."""
    for value in (np.nan, np.inf):
        plan = make_plan(device, np.eye(4), [value, 0, 0, 0])
        result = solve(plan)
        test.assertEqual(result.status, impl.ProductionStatus.NONFINITE_ITERATION)
        test.assertEqual(result.last_true_slot, -1)
        test.assertTrue(all(np.isnan(result.ratios)))
        test.assertFalse(result.output_valid)
    plan = make_plan(
        device,
        np.diag([1, 2, 3, 4]),
        [1, 2, 3, 4],
        config=impl.MaskedPcgConfig(maximum_iterations=1, true_residual_interval=10),
    )
    result = solve(plan)
    test.assertEqual(result.status, impl.ProductionStatus.MAX_ITERATIONS)
    test.assertEqual((result.iterations, result.last_true_slot, result.true_residual_checks), (1, 1, 2))
    test.assertTrue(result.residual_matches_y)
    plan = make_plan(device, np.zeros((4, 4)), [0, 0, 0, 0], scale=[1e30] * 4, empty=True)
    plan.y.fill_(1e20)
    plan.delta.fill_(27)
    result = solve(plan, warm=True)
    test.assertEqual(result.status, impl.ProductionStatus.NONFINITE_ITERATION)
    test.assertEqual(result.convergence_slot, 0)
    test.assertFalse(result.output_valid)
    np.testing.assert_array_equal(plan.delta.numpy(), [27] * 4)


def test_gap_recovery_and_block_gate(test, device):
    """Share per-block threshold boundaries and recover waiting states independently."""

    plan = make_plan(device, np.eye(4), [1, 0, 0, 0])
    decision = wp.zeros(1, dtype=int, device=device)
    for gap, expected in ((0.124, False), (0.125, True), (0.126, True)):
        wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 11], device=device)
        plan.norms.assign(np.asarray([100, 1, 100, 0.01, gap, 0.01, 100, 1, 100, 0, 0, 0], dtype=np.float32))
        plan.params.replacement_threshold = 0.125
        wp.launch(
            impl._checkpoint_decision,
            1,
            [plan.norms, plan.state, plan.error, plan.params, 5, False, False],
            device=device,
        )
        wp.launch(
            decide_restart,
            1,
            [plan.norms[3:6], plan.norms[:3], plan.params.floors, wp.float64(0.125), plan.error, decision],
            device=device,
        )
        test.assertEqual(bool(plan.state.numpy()[0]["restart"]), expected)
        test.assertEqual(bool(decision.numpy()[0]), expected)
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 11], device=device)
    plan.products.zero_()
    wp.launch(
        impl._gamma_and_beta_guard,
        1,
        [plan.products, plan.scalars, plan.state, plan.error, plan.params, 1],
        device=device,
    )
    plan.norms.assign(np.asarray([1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.float32))
    wp.launch(
        impl._checkpoint_decision, 1, [plan.norms, plan.state, plan.error, plan.params, 5, False, False], device=device
    )
    item = plan.state.numpy()[0]
    test.assertEqual(
        (item["enabled"], item["restart"], item["recovering"], item["residual_replacements"]), (1, 1, 1, 1)
    )
    # A fresh recovery that still underflows cannot be mistaken for acceptance.
    wp.launch(
        impl._gamma_and_beta_guard,
        1,
        [plan.products, plan.scalars, plan.state, plan.error, plan.params, 5],
        device=device,
    )
    test.assertEqual(plan.state.numpy()[0]["status"], 15)
    # Global passes but a small unresolved q block vetoes success.
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 11], device=device)
    plan.norms.assign(np.asarray([1e-5, 1e-5, 0, 0, 0, 0, 1e5, 1e-5, 1e5, 0, 0, 0], dtype=np.float32))
    wp.launch(
        impl._checkpoint_decision, 1, [plan.norms, plan.state, plan.error, plan.params, 11, False, True], device=device
    )
    test.assertEqual(plan.state.numpy()[0]["status"], 17)


def test_all_heavy_kernels_masked(test, device):
    """Leave terminal vectors, counters and buffers unchanged despite invalid inputs."""
    for matrix in (np.eye(4), -np.eye(4)):
        plan = make_plan(device, matrix, [1, 2, 3, 4])
        solve(plan)
        names = ("y", "r", "p", "z", "ap", "true_r", "gap", "products", "state", "error", "maxima", "sums", "norms")
        before = {name: getattr(plan, name).numpy().copy() for name in names}
        plan.values.fill_(np.nan)
        plan.q_cholesky.fill_(np.nan)
        plan.x_cholesky.fill_(wp.mat33(np.nan))
        plan._emit_matvec(plan.p, checkpoint=False)
        plan._emit_checkpoint(10)
        plan._emit_direction(10)
        wp.launch(
            impl._masked_update,
            4,
            [plan.y, plan.r, plan.p, plan.ap, plan.scalars, plan.state, plan.error],
            device=device,
        )
        for name in names:
            np.testing.assert_equal(getattr(plan, name).numpy(), before[name], err_msg=name)


def test_binding_and_adapter(test, device):
    """Validate bindings, factor generations, warm starts and exclusive dispatch."""

    workspace, generation = fixtures._ready_system(device, heterogeneous=True, pcg_mode="production")
    rhs = wp.array(np.linspace(-1, 2, 11, dtype=np.float32), device=device)
    y = wp.zeros(11, dtype=float, device=device)
    delta = wp.zeros_like(y)
    kwargs = {
        "generation": generation,
        "warm_start": MonolithicPcgWarmStart.ZERO,
        "config": fixtures._pcg_config(),
        "delta": delta,
    }
    result = workspace.solve_pcg(rhs, y, **kwargs)
    test.assertEqual(result.status, MonolithicLinearStatus.SUCCESS)
    test.assertTrue(result.output_valid)
    np.testing.assert_allclose(delta.numpy(), workspace.scale.numpy() * y.numpy(), rtol=1e-6)
    test.assertFalse(hasattr(workspace, "_diagnostic_vector"))
    old_plan = workspace._masked_pcg_plan
    with patch.object(impl, "vars", side_effect=AssertionError("hot reflection"), create=True):
        result = workspace.solve_pcg(rhs, y, **{**kwargs, "warm_start": MonolithicPcgWarmStart.SAME_GENERATION})
    with patch.object(old_plan, "rhs", None), test.assertRaisesRegex(ValueError, "bound storage"):
        old_plan._validate_storage()
    test.assertEqual(result.iterations, 0)
    test.assertIs(workspace._masked_pcg_plan, old_plan)
    workspace.set_regularization(0.5, generation=generation)
    result = workspace.solve_pcg(rhs, y, **kwargs)
    test.assertEqual(result.status, MonolithicLinearStatus.PRECONDITIONER_NOT_FACTORED)
    workspace.factor_actor_preconditioner(generation=generation, pivot_tolerance=0)
    result = workspace.solve_pcg(rhs, y, **kwargs)
    test.assertEqual(result.status, MonolithicLinearStatus.SUCCESS)
    result = workspace.solve_pcg(rhs, rhs, **kwargs)
    test.assertEqual(result.status, MonolithicLinearStatus.INVALID_ARGUMENT)
    result = workspace.solve_pcg(rhs, y, **{**kwargs, "generation": replace(generation, assembly_sequence=99)})
    test.assertEqual(result.status, MonolithicLinearStatus.STALE_GENERATION)
    plan = make_plan(device, np.eye(4), [1, 2, 3, 4])
    plan.columns.assign(np.zeros(16, dtype=np.int32))
    with test.assertRaisesRegex(ValueError, "layout"):
        plan.set_solve_parameters(regularization=0)
    plan = make_plan(device, np.eye(4), [1, 2, 3, 4])
    plan.r = wp.zeros_like(plan.r)
    with test.assertRaisesRegex(ValueError, "storage"):
        plan.set_solve_parameters(regularization=0)


def test_operator_and_factor_parity(test, device):
    """Apply the masked operator and factors to the same assembled BSR as diagnostic."""

    workspace, _generation = fixtures._ready_system(device, heterogeneous=True)
    vector = wp.array(np.linspace(-1, 2, 11, dtype=np.float32), device=device)
    y = wp.zeros_like(vector)
    plan = impl.MaskedPcgPlan.from_workspace(workspace, vector, y, config=impl.MaskedPcgConfig())
    plan.set_solve_parameters(regularization=workspace._lambda)
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 200], device=device)
    plan._emit_matvec(vector, checkpoint=False)
    expected = wp.zeros_like(vector)
    workspace.operator.matvec(vector, expected, expected, 1.0, 0.0)
    np.testing.assert_allclose(plan.ap.numpy(), expected.numpy(), rtol=2e-6, atol=2e-6)
    wp.copy(plan.r, vector)
    plan._emit_direction(0)
    workspace.preconditioner.matvec(vector, expected, expected, 1.0, 0.0)
    np.testing.assert_allclose(plan.z.numpy(), expected.numpy(), rtol=2e-6, atol=2e-6)


def test_same_policy_oracle(test, device):
    """Compare state, checks, restarts and work against an independent host policy."""

    matrices = (np.eye(4), np.array([[4, 1, 0, 0], [1, 4, 1, 0], [0, 1, 4, 1], [0, 0, 1, 4]]), -np.eye(4))
    for matrix in matrices:
        for k, interval, threshold in ((11, 5, 0.1), (1, 10, 0.1), (20, 2, 0.0)):
            cfg = impl.MaskedPcgConfig(
                maximum_iterations=k, true_residual_interval=interval, residual_replacement_threshold=threshold
            )
            plan = make_plan(device, matrix, [1, 2, 3, 4], config=cfg)
            result = solve(plan)
            expected = solve_fixed(matrix, [1, 2, 3, 4], np.eye(4, dtype=np.float32), 1, cfg)
            test.assertEqual(result.status.name, expected["status"])
            test.assertEqual(
                (
                    result.iterations,
                    result.true_residual_checks,
                    result.residual_replacements,
                    result.last_true_slot,
                    result.convergence_slot,
                ),
                (
                    expected["iterations"],
                    expected["checks"],
                    expected["replacements"],
                    expected["last"],
                    expected["convergence_slot"],
                ),
            )
            np.testing.assert_allclose(plan.y.numpy(), expected["y"], rtol=1e-4, atol=1e-6)


def test_solver_production_transactions(test, device):
    """Use production PCG without host fallback and preserve complete rollback."""
    for graph in (False, True) if device.is_cuda else (False,):
        fixture, solver = build_contact_free_coupled_fixture(
            device,
            gravity=(0, 0, -9.81),
            pcg_mode="production",
            use_cuda_graph=graph,
        )
        calls = []
        solve = solver._linear.solve_pcg

        def observed(*args, solve=solve, calls=calls, **kwargs):
            result = solve(*args, **kwargs)
            calls.append(result)
            return result

        with patch.object(solver._linear, "solve_pcg", side_effect=observed):
            solver.step(fixture.state, fixture.state_next, fixture.control, dt=0.001)
        test.assertTrue(solver.last_stats.converged)
        test.assertTrue(calls)
        test.assertGreater(solver.last_stats.linear_iterations, 0)
        test.assertGreaterEqual(solver.last_stats.linear_scheduled_slots, solver.last_stats.linear_iterations)
        for result in calls:
            test.assertTrue(result.output_valid)
            test.assertEqual(result.pcg_policy, impl.PCG_POLICY)
        state = fixture.state_next
        history = state._monolithic_coupled
        original = {name: value.numpy().copy() for name, value in vars(state).items() if isinstance(value, wp.array)}
        saved = {name: value.numpy().copy() for name, value in vars(history).items() if isinstance(value, wp.array)}
        test.assertEqual(int(history.force_generation.numpy()[0]), 1)
        with patch.object(solver._linear, "solve_pcg", side_effect=ValueError("injected solve failure")):
            with test.assertRaisesRegex(ValueError, "injected"):
                solver.step(state, state, fixture.control, dt=0.001)
        test.assertTrue(solver.last_stats.rolled_back)
        for name, value in original.items():
            np.testing.assert_array_equal(getattr(state, name).numpy(), value)
        for name, value in saved.items():
            np.testing.assert_array_equal(getattr(history, name).numpy(), value)


def test_scalar_failures_and_first_slot(test, device):
    """Latch finite/positivity failures before dependent writes and retain their slot."""
    plan = make_plan(device, np.eye(4), [1, 0, 0, 0])
    for value, expected in ((-1, 15), (np.nan, 16), (np.inf, 16)):
        wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 11], device=device)
        plan.products.fill_(value)
        wp.launch(
            impl._gamma_and_beta_guard,
            1,
            [plan.products, plan.scalars, plan.state, plan.error, plan.params, 3],
            device=device,
        )
        test.assertEqual(plan.state.numpy()[0]["status"], expected)
        wp.launch(impl._begin_slot, 1, [plan.state, plan.error, 9], device=device)
        test.assertEqual(plan.state.numpy()[0]["failure_slot"], 3)
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 11], device=device)
    plan.products.fill_(1e-30)
    plan.scalars.assign(np.asarray([1e30, 0, 0], dtype=np.float32))
    wp.launch(
        impl._alpha_guard, 1, [plan.products, plan.scalars, plan.state, plan.error, plan.params, 2], device=device
    )
    test.assertEqual(plan.state.numpy()[0]["status"], 16)
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 11], device=device)
    plan.products.fill_(1e30)
    plan.scalars.assign(np.asarray([1e-30, 0, 0], dtype=np.float32))
    wp.launch(
        impl._gamma_and_beta_guard,
        1,
        [plan.products, plan.scalars, plan.state, plan.error, plan.params, 4],
        device=device,
    )
    test.assertEqual(plan.state.numpy()[0]["status"], 16)
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 11], device=device)
    plan.products.fill_(1e-20)
    plan.scalars.assign(np.asarray([1e-20, 0, 0], dtype=np.float32))
    wp.launch(
        impl._alpha_guard, 1, [plan.products, plan.scalars, plan.state, plan.error, plan.params, 2], device=device
    )
    test.assertEqual(plan.state.numpy()[0]["enabled"], 1)
    test.assertEqual(plan.scalars.numpy()[1], 1)


def test_binding_rejections(test, device):
    """Reject malformed configuration, capacity, aliased vectors and invalid graph options."""

    for name, values in (
        ("maximum_iterations", (0, -1, True, 1.5)),
        ("true_residual_interval", (0, -1, True)),
        ("residual_replacement_threshold", (-1, np.nan, np.inf)),
    ):
        for value in values:
            with test.assertRaises(ValueError):
                impl.MaskedPcgConfig(**{name: value})
            if name == "residual_replacement_threshold":
                with test.assertRaises(ValueError):
                    fixtures._pcg_config(**{name: value})
    plan = make_plan(device, np.eye(4), [1, 2, 3, 4])
    args = {
        name: getattr(plan, name)
        for name in ("offsets", "columns", "values", "scale", "q_cholesky", "x_cholesky", "y", "delta")
    }
    args["rhs_hat"] = plan.rhs
    for changes in (
        {"rhs_hat": plan.y},
        {"delta": plan.rhs},
        {"y": plan.values[:4]},
        {"offsets": wp.array([0, 4, 8, 12, 100], dtype=int, device=device)},
        {"columns": wp.full(16, 4, dtype=int, device=device)},
        {"scale": wp.ones(4, dtype=wp.float64, device=device)},
    ):
        with test.assertRaises(ValueError):
            impl.MaskedPcgPlan(**{**args, **changes})

    plan.config = replace(plan.config, maximum_iterations=3)
    with test.assertRaises(ValueError):
        plan.set_solve_parameters(regularization=0)

    model = build_tiny_cpu_fixture(device=device).model
    for value in (0, 1, None, "true", np.bool_(True)):
        with test.assertRaises(ValueError):
            SolverMonolithic(
                model,
                friction_velocity_scale=0.01,
                mass_mode="lumped",
                use_cuda_graph=value,
            )
    with test.assertRaises(ValueError):
        SolverMonolithic(
            model,
            friction_velocity_scale=0.01,
            mass_mode="lumped",
            use_cuda_graph=True,
        )


def test_one_numerical_path(test, device):
    """Solve identically in both observation levels; diagnostics only add checkpoint norms."""
    for case in benchmark.synthetic_cases():
        with test.subTest(case=case.name):
            results = {}
            for mode in ("diagnostic", "production"):
                runner = benchmark.Runner(case, mode, device, benchmark.pcg_config(400))
                results[mode] = (runner.solve(), runner.delta.numpy().copy())
            (observed, delta), (plain, expected) = results["diagnostic"], results["production"]
            test.assertEqual((observed.status, observed.iterations), (plain.status, plain.iterations))
            np.testing.assert_array_equal(delta, expected)
            test.assertEqual(len(observed.checkpoint_history), observed.true_residual_checks)
            test.assertTrue(all(np.isfinite(norms).all() for _, norms in observed.checkpoint_history))
            test.assertEqual(plain.checkpoint_history, ())


def test_no_stagnation_exit(test, device):
    """Keep iterating through a slow plateau until convergence or the iteration budget."""
    case = next(c for c in benchmark.synthetic_cases() if c.name == "ill_conditioned")
    runner = benchmark.Runner(case, "diagnostic", device, benchmark.pcg_config(400))
    result = runner.solve()
    test.assertEqual(result.status, MonolithicLinearStatus.MAX_ITERATIONS)
    test.assertEqual(result.iterations, 400)
    test.assertNotIn("STAGNATION", MonolithicLinearStatus.__members__)


def test_fixed_order_reductions(test, device):
    """Repeat a multi-chunk solve bitwise and match a float64 reference without float atomics."""
    n = 3 * 1200 + 2
    rng = np.random.default_rng(31)
    diagonal = rng.uniform(1.0, 4.0, n)
    off = rng.uniform(-0.2, 0.2, n - 1)
    matrix = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    rhs = rng.normal(size=n).astype(np.float32)
    config = impl.MaskedPcgConfig(maximum_iterations=60, true_residual_interval=5, linear_tolerance=1e-6)
    solutions = []
    for _ in range(2):
        plan = make_plan(device, matrix, rhs, nq=2, config=config)
        result = solve(plan, graph=device.is_cuda)
        test.assertEqual(result.status, impl.ProductionStatus.SUCCESS)
        solutions.append(plan.y.numpy().copy())
    np.testing.assert_array_equal(solutions[0], solutions[1])
    np.testing.assert_allclose(solutions[0], np.linalg.solve(matrix, rhs), rtol=1e-4, atol=1e-5)


def _rigid_worlds(device, worlds, count):
    """Plan an identity system of identical worlds, each with `count` six-dimensional rigid actors."""
    n = 6 * count * worlds
    starts = range(0, n, 6)
    layout = MonolithicLinearLayout(
        0,
        0,
        actor_ranges=tuple(("rigid", start, 6) for start in starts),
        rigid_ranges=tuple(enumerate(starts)),
        world_segments=tuple(range(0, n + 1, 6 * count)),
    )
    starts = np.asarray(starts, dtype=np.int32)
    return _identity_plan(
        device,
        layout,
        rigid_cholesky=wp.array(np.tile(np.eye(6, dtype=np.float32), (len(starts), 1, 1)), device=device),
        rigid_rows=wp.array(np.add.outer(starts, np.arange(6, dtype=np.int32)), device=device),
    )


def _cloths(device, counts):
    """Plan an identity system of cloths with `counts` rows, each one convergence group."""
    starts = np.cumsum([0, *counts])[:-1].tolist()
    return _identity_plan(
        device,
        MonolithicLinearLayout(
            0,
            0,
            actor_ranges=tuple(("cloth", start, count) for start, count in zip(starts, counts, strict=True)),
            material_ranges=tuple(
                ("cloth", i, start, count, 0) for i, (start, count) in enumerate(zip(starts, counts, strict=True))
            ),
        ),
        config=impl.MaskedPcgConfig(group_residual_floors=(1e-12,) * (1 + len(counts))),
    )


def _identity_plan(device, layout, **options):
    n = layout.scalar_dof_count
    return impl.MaskedPcgPlan(
        offsets=wp.array(np.arange(n + 1, dtype=np.int32), device=device),
        columns=wp.array(np.arange(n, dtype=np.int32), device=device),
        values=wp.ones(n, dtype=float, device=device),
        scale=wp.ones(n, dtype=float, device=device),
        q_cholesky=wp.zeros((0, 0), dtype=float, device=device),
        x_cholesky=wp.zeros(0, dtype=wp.mat33, device=device),
        rhs_hat=wp.ones(n, dtype=float, device=device),
        y=wp.zeros(n, dtype=float, device=device),
        layout=layout,
        **options,
    )


def test_large_ordered_products(test, device):
    """Match each serial partial, including the last partial when a nonfinite input prevents publication."""
    plan = _rigid_worlds(device, 1, 343)
    rng = np.random.default_rng(37)
    left, right = rng.normal(size=(2, plan.n)).astype(np.float32)
    a, b = wp.array(left, device=device), wp.array(right, device=device)
    expected = wp.empty_like(plan.product_partials)
    expected_error = wp.zeros_like(plan.error)
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 200], device=device)
    for valid in (True, False):
        if not valid:
            left[-1] = np.inf
            a.assign(left)
        expected.fill_(17)
        plan.product_partials.fill_(17)
        wp.launch(
            impl._chunk_products,
            expected.size,
            [a, b, plan.product_start, plan.product_end, expected, plan.state, expected_error],
            device=device,
        )
        plan._emit_products(a, b)
        test.assertEqual(expected.numpy().tobytes(), plan.product_partials.numpy().tobytes())
        test.assertEqual(int(plan.error.numpy()[0]), int(expected_error.numpy()[0]))
        test.assertEqual(bool(plan.error.numpy()[0]), not valid)


def test_large_ordered_norms(test, device):
    """Match the serial sums of every chunk and quantity at a checkpoint, over entries of very different size."""
    rng = np.random.default_rng(41)
    # Full chunks and a short last one in each group; bodies have two groups of three rows and keep the serial sums.
    for plan, longest in (
        (_cloths(device, [2052, 702]), impl.REDUCTION_CHUNK),
        (_cloths(device, [2049]), impl.REDUCTION_CHUNK),
        (_rigid_worlds(device, 1, 343), 3),
    ):
        sizes = plan.chunk_end.numpy() - plan.chunk_start.numpy()
        test.assertEqual((sizes.max(), sizes.sum()), (longest, plan.n))
        rhs, y, recursive = (rng.choice([-1, 1], (3, plan.n)) * 10 ** rng.uniform(-8, 8, (3, plan.n))).astype(
            np.float32
        )
        plan.rhs.assign(rhs)
        plan.y.assign(y)
        plan.r.assign(recursive)
        for initial in (True, False):
            wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 200], device=device)
            plan.norm_partials.fill_(17)
            with patch.object(plan, "_launch", wraps=plan._launch) as launch:
                plan._emit_checkpoint(0, initial=initial)
            serial = any(call.args[0] is impl._chunk_norm_sums for call in launch.call_args_list)
            test.assertEqual(serial, longest == 3 or not plan.device.is_cuda)
            test.assertEqual(int(plan.error.numpy()[0]), 0)
            wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 200], device=device)
            expected = wp.full_like(plan.norm_partials, 17)
            wp.launch(
                impl._chunk_norm_sums,
                expected.shape[0],
                [
                    plan.rhs,
                    plan.true_r,
                    plan.gap,
                    plan.magnitude,
                    plan.maxima,
                    plan.chunk_group,
                    plan.chunk_start,
                    plan.chunk_end,
                    expected,
                    plan.state,
                    plan.error,
                    initial,
                ],
                device=device,
            )
            expected = expected.numpy()
            test.assertTrue(np.all(expected[:, [0, 3, 4, 7]] > 0))
            test.assertEqual(bool(expected[:, [2, 6]].any()), initial)
            test.assertEqual(plan.norm_partials.numpy().tobytes(), expected.tobytes())


def test_world_segment_products(test, device):
    """Reduce each world's products over its own chunk tree, whatever the other worlds hold."""
    count = 50  # 300 rows per world, so each world spans two chunks.
    a, b = np.random.default_rng(5).normal(size=(2, 2 * 6 * count)).astype(np.float32)
    plans = [_rigid_worlds(device, 2, count), _rigid_worlds(device, 1, count)]
    test.assertEqual((plans[0].layout.world_count, plans[1].layout.world_count), (2, 1))
    test.assertIsNone(plans[0]._products_kernel)
    # A single-world plan may fuse its dot in one tile; compare the chunk trees.
    plans[1]._products_kernel = None
    for plan in plans:
        wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 200], device=device)
    plans[0]._emit_products(wp.array(a, device=device), wp.array(b, device=device))
    worlds = plans[0].segment_products.numpy()
    for w, part in enumerate((slice(0, 6 * count), slice(6 * count, None))):
        plans[1]._emit_products(wp.array(a[part], device=device), wp.array(b[part], device=device))
        test.assertEqual(plans[1].products.numpy()[0].tobytes(), worlds[w].tobytes())
    test.assertEqual(plans[0].products.numpy()[0], np.float32(np.float32(0) + worlds[0] + worlds[1]))
    test.assertEqual(int(plans[0].error.numpy()[0]), 0)


def test_world_segment_layout(test, device):
    """Default to one world and place every world boundary on an actor boundary."""
    layout = MonolithicLinearLayout(2, 3)
    test.assertEqual((layout.world_segments, layout.world_count), ((0, 11), 1))
    test.assertEqual(MonolithicLinearLayout(2, 3, world_segments=[0, 2, 11]).world_segments, (0, 2, 11))
    for segments in ((0, 5, 11), (0, 11, 11), (1, 11), (0, 10), (0,)):
        with test.assertRaises(ValueError):
            MonolithicLinearLayout(2, 3, world_segments=segments)


class TestMonolithicPcgProduction(unittest.TestCase):
    def test_no_float_atomic_accumulation(self):
        """Reduce PCG products and residual norms in a fixed order on every device."""
        tree = ast.parse(Path(impl.__file__).with_name("pcg_production_kernels.py").read_text())
        calls = [
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "atomic_add"
        ]
        self.assertEqual(calls, [])


for fn in (
    test_small_systems,
    test_exact_wait_and_slots,
    test_curvature_and_reset,
    test_large_finite_dot,
    test_nonfinite_max_and_recovery_output,
    test_gap_recovery_and_block_gate,
    test_all_heavy_kernels_masked,
    test_binding_and_adapter,
    test_operator_and_factor_parity,
    test_same_policy_oracle,
    test_solver_production_transactions,
    test_scalar_failures_and_first_slot,
    test_binding_rejections,
    test_one_numerical_path,
    test_no_stagnation_exit,
    test_fixed_order_reductions,
    test_large_ordered_products,
    test_large_ordered_norms,
    test_world_segment_products,
    test_world_segment_layout,
):
    add_function_test(TestMonolithicPcgProduction, fn.__name__, fn, devices=get_test_devices())
