# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that nonlinear convergence is judged per row in physical units."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import convergence
from newton._src.solvers.monolithic.convergence import ConvergencePolicy, Criterion, Unit
from newton._src.solvers.monolithic.linear_types import MonolithicLinearLayout
from newton._src.solvers.monolithic.problem import _outside_physical_bound
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests import test_monolithic_solver_final_validation as final_validation
from newton.tests.test_monolithic_contact_material_mu import solver_for, tet_scene
from newton.tests.test_monolithic_contact_point_cloud import _scene as point_cloud_scene
from newton.tests.test_monolithic_joint_floating_base import make_solver
from newton.tests.test_monolithic_joint_mimic import _solver_and_control, _spinning_gripper
from newton.tests.test_monolithic_joint_weld import articulated_weld
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tet_benchmarks import TetBenchmark


def mixed_layout():
    """Articulation (3 DoF), one rigid, a 2-particle tet and a 2-vertex cable with one free angle."""
    return MonolithicLinearLayout(
        3,
        2,
        0,
        9,
        "mixed",
        (("articulation", 0, 3), ("rigid", 3, 6), ("tet", 9, 6), ("cable", 15, 7)),
        ((4, 3),),
        (("cable", 0, 15, 6, 1),),
    )


def final_residual(solver):
    """Return the published step's physical residual [N, N m] as a NumPy array."""
    residual = solver.last_stats.variational["residual"]
    return residual.numpy() if hasattr(residual, "numpy") else np.asarray(residual, dtype=float)


def test_local_load_is_not_diluted(test, device):
    """Resolve a small tip load on a 2x2-section beam instead of accepting the inertial prediction."""
    case = TetBenchmark(
        "cantilever",
        cells=(20, 2, 2),
        device=device,
        pcg_mode="production",
        use_cuda_graph=device.is_cuda,
    )
    # A dynamic step keeps the operator well conditioned, isolating the
    # convergence criterion from the slender beam's quasi-static PCG cost.
    case.dt = 1e-3
    case.solver.reset_state(case.state, dt=case.dt)
    case.step()
    load = float(np.abs(case.state.particle_f.numpy()).max())
    residual = float(np.abs(final_residual(case.solver)).max())
    # The tip load is a few 1e-5 N per node; an unresolved step leaves a residual of that size.
    test.assertLess(residual, 1e-3 * load)
    test.assertGreater(case.solver.last_stats.nonlinear_iterations, 0)
    test.assertLess(case.history[-1][2], 0.0)


def test_criterion_matches_oracle(test, device):
    """Compute identical row tolerances and group assessments on device and in NumPy."""
    rows = convergence.row_groups(mixed_layout(), [Unit.TORQUE, Unit.FORCE, Unit.TORQUE])
    policy = ConvergencePolicy(
        absolute=(1e-9, 1e-10), relative=(1e-6, 1e-5), noise=(32.0, 16.0), relative_fp32=(1e-4, 1e-3)
    )
    rng = np.random.default_rng(7)
    n = rows.units.size
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        with test.subTest(dtype=native.__name__):
            reference = (rng.standard_normal(n) * 10.0 ** rng.uniform(-12, 2, n)).astype(native)
            magnitude = (10.0 ** rng.uniform(-3, 7, n)).astype(native)
            residual = (rng.standard_normal(n) * 10.0 ** rng.uniform(-14, -2, n)).astype(native)
            tau, physical = convergence.tolerances(reference, magnitude, rows, policy, native)
            worst, limited = convergence.assess(residual, tau, physical, rows)
            criterion = Criterion(rows, policy, dtype=dtype, device=device)
            criterion.freeze_reference(wp.array(reference, dtype=dtype, device=device))
            criterion.update(wp.array(magnitude, dtype=dtype, device=device))
            criterion.assess(wp.array(residual, dtype=dtype, device=device))
            np.testing.assert_array_equal(criterion.tau.numpy(), tau)
            np.testing.assert_array_equal(criterion.physical.numpy(), physical)
            np.testing.assert_array_equal(criterion.worst.numpy(), worst)
            np.testing.assert_array_equal(criterion.limited.numpy(), limited)
            expected = convergence.merit(residual, tau)
            actual = np.sqrt(criterion.square_sum.numpy()[0] / n)
            np.testing.assert_allclose(actual, expected, rtol=8 * np.finfo(native).eps * n)


def test_nonfinite_tolerance_never_converges(test, device):
    """Refuse convergence on a row whose rounding magnitude is not finite, in both precisions.

    An infinite magnitude would make |r| / tau zero and a NaN one would drop out of
    the maximum, so the row could pass whatever its residual. The oracle and the
    kernel both give such a row an infinite tau and an infinite ratio.
    """
    rows = convergence.RowGroups(("x",), np.zeros(3, np.int32), np.zeros(3, np.int32))
    policy = ConvergencePolicy()
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        for bad in (np.inf, np.nan):
            with test.subTest(dtype=native.__name__, magnitude=bad):
                reference = np.ones(3, dtype=native)
                magnitude = np.array([0.0, bad, 0.0], dtype=native)
                residual = np.array([0.0, 1.0e3, 0.0], dtype=native)
                tau, physical = convergence.tolerances(reference, magnitude, rows, policy, native)
                worst, _ = convergence.assess(residual, tau, physical, rows)
                test.assertTrue(np.isposinf(tau[1]))
                test.assertTrue(np.isinf(worst[0]))
                criterion = Criterion(rows, policy, dtype=dtype, device=device)
                criterion.freeze_reference(wp.array(reference, dtype=dtype, device=device))
                criterion.update(wp.array(magnitude, dtype=dtype, device=device))
                criterion.assess(wp.array(residual, dtype=dtype, device=device))
                test.assertTrue(np.isposinf(criterion.tau.numpy()[1]))
                test.assertTrue(np.isinf(criterion.worst.numpy()[0]))


def test_nonfinite_allowance_is_outside_the_physical_bound(test, device):
    """An FP32 iterate's row is outside its physical bound when its rounding allowance noise * |a| is not finite,
    whatever its residual: the criterion gives such a row an infinite tolerance and never converges it, so the bound
    may not pass it either (a NaN allowance would drop out of a maximum with the physical tolerance)."""
    for dtype in (wp.float32, wp.float64):
        for magnitude, residual, outside in (
            (1.0, 0.5, False),
            (1.0, 2.0, True),
            (np.nan, 0.5, True),
            (np.inf, 0.5, True),
            (np.nan, 2.0, True),
        ):
            with test.subTest(dtype=dtype.__name__, magnitude=magnitude, residual=residual):
                values = [wp.array([value], dtype=dtype, device=device) for value in (residual, magnitude, 1.0, 1e-3)]
                flags = wp.zeros(3, dtype=int, device=device)
                wp.launch(_outside_physical_bound, 1, [*values, flags, 2], device=device)
                test.assertEqual(flags.numpy().tolist(), [0, 0, int(outside)])


def _mimic_scene(device, precision):
    """A leader-driven symmetric gripper on a spinning arm (mimic leader rows)."""
    solver, control = _solver_and_control(_spinning_gripper(device), SolverMonolithic.Precision(precision))
    return solver, solver.create_state(dt=1e-3), control, 1e-3, 3


def _weld_scene(device, precision):
    """A driven hinge chain welded to a free body (hard constraint rows)."""
    model = articulated_weld(device)[0]
    solver = make_solver(model, precision)
    control = model.control()
    drive = np.zeros(model.joint_dof_count, dtype=np.float32)
    drive[:2] = [0.8, -0.5]
    control.joint_f.assign(drive)
    return solver, solver.create_state(dt=1e-3), control, 1e-3, 3


def _point_cloud_scene(device, precision):
    """Two cloth sheets inside their contact radius (cloth point-cloud contact)."""
    graph = wp.get_device(device).is_cuda
    _, solver = point_cloud_scene(precision=SolverMonolithic.Precision(precision), device=device, graph=graph)
    return solver, solver.create_state(dt=1e-3), solver.create_control(), 1e-3, 3


def _tet_contact_scene(device, precision):
    """Two tet blocks with tet contact on a static box."""
    model, _ = tet_scene(device, bodies=2)
    graph = wp.get_device(device).is_cuda
    solver = solver_for(
        model,
        device,
        tet_contact={"normal_stiffness": 1e6, "thickness": 1e-3},
        precision=SolverMonolithic.Precision(precision),
        use_cuda_graph=graph,
    )
    return solver, solver.create_state(dt=1e-3), solver.create_control(), 1e-3, 3


#: FP32 scenes whose evaluations judge the physical bound: articulation, rigid shape contact with angular friction,
#: cable contact (on CUDA the cable operator's terms join the bound), tet shape contact, cloth, cloth point-cloud
#: contact, tet contact, mimic leaders and a hard weld.
BOUND_SCENES = {
    "coupled": final_validation.coupled,
    "rigid": final_validation.rigid,
    "cable": final_validation.cable,
    "tet impact": final_validation.restart,
    "cloth": final_validation.cloth,
    "point cloud": _point_cloud_scene,
    "tet contact": _tet_contact_scene,
    "mimic": _mimic_scene,
    "weld": _weld_scene,
}


def _bound_within_tolerance(test, name, build, device):
    """Step one scene and compare each bound judged in its evaluations with the tolerances and the residual then
    assessed; returns whether the cable operator's terms joined a bound."""
    run, state, control, dt, steps = build(device, "fp32")[:5]
    problem, criterion = run._problem, run._criterion
    evaluate, accepted, assess = problem.evaluate, problem.evaluate_accepted, problem.assess
    update, freeze = criterion.update, criterion.freeze_reference
    pending, compared, operator = {}, [0], [False]

    def compare(work):
        operator[0] |= bool(work)
        magnitude = (work[1] if work else run._complete_a).numpy().copy()
        physical, residual = criterion.physical.numpy().copy(), run._complete_r.numpy().copy()
        # The bound's verdict is the host's judgement of the residual the evaluation returns.
        allowance = criterion.noise.numpy() * magnitude
        inside = bool((np.isfinite(allowance) & (np.abs(residual) <= np.maximum(physical, allowance))).all())
        test.assertIs(problem.meets_physical_bound, inside, name)
        pending.update(count=run._evaluation_count, magnitude=magnitude, physical=physical, residual=residual)

    def judged_evaluate(state_, dt_, *, build_tangent, iterate=None, check_physical_bound=False):
        result = evaluate(
            state_, dt_, build_tangent=build_tangent, iterate=iterate, check_physical_bound=check_physical_bound
        )
        pending.clear()
        work = problem._bound_work
        iterate = build_tangent if iterate is None else iterate
        if problem._physical_bound and iterate and (check_physical_bound or not work):
            compare(work)
        return result

    def judged_accepted(dt_, **options):
        result = accepted(dt_, **options)
        if problem._physical_bound and pending.get("count") != run._evaluation_count and not problem._bound_work:
            # The evaluation of an accepted trial was kept (cloth scenes): its bound is judged now.
            pending.clear()
            compare(())
        return result

    def assessed(residual, reference):
        if pending.get("count") == run._evaluation_count:
            # The criterion assesses the residual the bound judged.
            np.testing.assert_array_equal(residual.numpy(), pending["residual"], err_msg=name)
        return assess(residual, reference)

    def frozen(reference):
        pending["frozen"] = True
        return freeze(reference)

    def judged_update(magnitude):
        update(magnitude)
        if pending.get("count") != run._evaluation_count:
            return
        tau, physical = criterion.tau.numpy(), criterion.physical.numpy()
        allowance = criterion.noise.numpy() * pending["magnitude"]
        test.assertTrue(np.isfinite(tau).all(), name)
        test.assertTrue(np.isfinite(allowance).all(), name)
        larger = np.flatnonzero(pending["magnitude"] > magnitude.numpy())
        test.assertEqual(larger.size, 0, (name, "bound magnitude above the assembled one", larger[:8]))
        if not pending.get("frozen"):
            # A later round of the step: the bound used this step's physical tolerances.
            np.testing.assert_array_equal(pending["physical"], physical, err_msg=name)
        bound = np.maximum(physical, allowance)
        rows = np.flatnonzero(bound > tau)
        test.assertEqual(rows.size, 0, (name, rows[:8], bound[rows[:8]], tau[rows[:8]]))
        compared[0] += 1

    with (
        patch.object(problem, "evaluate", judged_evaluate),
        patch.object(problem, "evaluate_accepted", judged_accepted),
        patch.object(problem, "assess", assessed),
        patch.object(criterion, "update", judged_update),
        patch.object(criterion, "freeze_reference", frozen),
    ):
        for _ in range(steps):
            run.step(state, state, control, dt=dt)
            test.assertTrue(run.last_stats.converged, (name, run.last_stats.failure_reason))
    # At least one comparison per step (on CUDA the cable scene judges its operator bound only in the loop).
    test.assertGreaterEqual(compared[0], steps, name)
    return operator[0]


def test_physical_bound_is_within_the_row_tolerance(test, device):
    """The physical bound of an FP32 evaluation is never looser than the tolerance the criterion then gives the
    same iterate (architecture invariant 22, for the tolerances): the magnitude m the bound used (the summed absolute
    contributions, plus the cable operator's |B| |u| where those terms join it) is at most the assembled rounding
    magnitude a, row by row, so max(physical, noise * m) <= tau; both are finite, and the physical tolerance does not
    change within a step. The bound's verdict is the host's judgement of the residual the evaluation returns (for a
    pinned cable, without its common-spin mean, P10b PR-08c), and that residual is the one the criterion assesses."""
    for name, build in BOUND_SCENES.items():
        with test.subTest(scene=name):
            operator = _bound_within_tolerance(test, name, build, device)
            if name == "cable" and wp.get_device(device).is_cuda:
                test.assertTrue(operator, "the CUDA cable scene adds its operator terms to the bound")


def test_nonfinite_magnitude_fails_the_step(test, device):
    """End a step whose rounding magnitude overflows with a NONFINITE status, not an exception."""
    from scripts.monolithic_reference.run_precision_checks import _moving_tet  # noqa: PLC0415

    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            model, solver = _moving_tet(0.0, 9.81, precision, device)
            criterion = solver._criterion
            original = criterion.round

            def overflowing(*args, criterion=criterion, original=original, **kwargs):
                original(*args, **kwargs)
                magnitude = criterion.magnitude.numpy()
                magnitude[0] = np.inf
                criterion.magnitude.assign(magnitude)
                criterion.update(criterion.magnitude)

            criterion.round = overflowing
            state, control = solver.create_state(dt=1e-3, source=model.state()), model.control()
            solver.step(state, state, control, dt=1e-3)
            test.assertEqual(solver.last_stats.status, solver.Status.NONFINITE)
            test.assertTrue(solver.last_stats.rolled_back)


def test_moving_body_resolves_its_load(test, device):
    """Resolve a small load on a uniformly moving body instead of stopping at the predictor.

    The step-start residual carries the inertia M v / h that the predictor
    cancels; as a reference for the relative tolerance it would loosen the
    whole block with the speed, so a fast body converged without moving.
    """
    from scripts.monolithic_reference.run_precision_checks import _moving_tet  # noqa: PLC0415

    dt = 1e-3
    for precision in ("fp64", "fp32"):
        for g, vx in ((0.05, 1.0), (0.05, 100.0), (9.81, 100.0)):
            with test.subTest(precision=precision, g=g, vx=vx):
                model, solver = _moving_tet(vx, g, precision, device)
                state = solver.create_state(dt=dt)
                solver.step(state, state, model.control(), dt=dt)
                test.assertTrue(solver.last_stats.converged, solver.last_stats.status)
                test.assertGreaterEqual(solver.last_stats.nonlinear_iterations, 1)
                vz = state.particle_qd.numpy()[:, 2].astype(float).mean()
                test.assertLess(abs(vz / (-g * dt) - 1), 1e-2)


def test_scene_residual_tolerances(test, device):
    """Bind solver-specific physical tolerances to device rows and checkpoint identity."""
    from scripts.monolithic_reference.run_precision_checks import _moving_tet  # noqa: PLC0415

    for precision in ("fp32", "fp64"):
        model, baseline = _moving_tet(0.0, 0.05, precision, device)
        options = {
            "friction_velocity_scale": 0.01,
            "tet_rest_density": wp.full(model.tet_count, 1000, dtype=float, device=device),
            "joint_terms": SolverMonolithic.JointTerms(limits=True, limit_width=(0.01,)),
            "precision": precision,
        }
        tolerances = SolverMonolithic.ResidualTolerances(relative=0.005, force=0.001, torque=1e-5)
        solver = SolverMonolithic(model, residual_tolerances=tolerances, **options)
        criterion = solver._criterion
        targets = np.asarray((0.001, 1e-5), dtype=criterion.native)
        np.testing.assert_array_equal(criterion.absolute.numpy(), targets[criterion.rows.units])
        np.testing.assert_array_equal(criterion.relative.numpy(), criterion.native(0.005))
        np.testing.assert_array_equal(criterion.noise.numpy(), baseline._criterion.noise.numpy())
        test.assertEqual(baseline._config.convergence, ConvergencePolicy())
        state = solver.create_state(dt=0.001)
        solver.step(state, state, solver.create_control(), dt=0.001)
        test.assertTrue(solver.last_stats.converged)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.npz"
            solver.save_checkpoint(state, path)
            solver.load_checkpoint(solver.create_state(dt=0.001), path)
            with test.assertRaises(ValueError):
                baseline.load_checkpoint(baseline.create_state(dt=0.001), path)


class TestMonolithicConvergence(unittest.TestCase):
    def test_default_policy(self):
        """Keep the approved per-unit targets, relative tolerances and rounding multipliers."""
        policy = ConvergencePolicy()
        self.assertEqual(policy.absolute, (1e-11, 1e-13))
        self.assertEqual(policy.relative, (1e-6, 1e-6))
        self.assertEqual(policy.relative_fp32, (1e-4, 1e-4))
        self.assertEqual(policy.noise, (32.0, 32.0))
        self.assertEqual(policy.relative_for(np.float64), policy.relative)
        self.assertEqual(policy.relative_for(np.float32), policy.relative_fp32)

    def test_row_groups_split_units(self):
        """Separate revolute and prismatic rows, rigid translation/rotation and cable position/angle."""
        rows = convergence.row_groups(mixed_layout(), [Unit.TORQUE, Unit.FORCE, Unit.TORQUE])
        self.assertEqual(
            rows.names, ("q_force", "q_torque", "rigid_4_t", "rigid_4_r", "x", "cable_0_x", "cable_0_theta")
        )
        np.testing.assert_array_equal(rows.groups, [1, 0, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6])
        np.testing.assert_array_equal(rows.units, [1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
        with self.assertRaisesRegex(ValueError, "Joint units"):
            convergence.row_groups(mixed_layout(), [Unit.FORCE])

    def test_tolerance_terms(self):
        """Take the largest of the absolute, relative and rounding terms per row."""
        rows = convergence.RowGroups(("a", "b"), np.array([0, 0, 1], np.int32), np.array([0, 0, 1], np.int32))
        policy = ConvergencePolicy(absolute=(1e-9, 1e-10), relative=(1e-6, 1e-6), noise=(1.0, 1.0))
        eps = np.finfo(np.float64).eps
        tau, physical = convergence.tolerances([1e-2, -3e-2, 0.0], [0.0, 1e9 / eps, 0.0], rows, policy, np.float64)
        np.testing.assert_allclose(tau, [3e-8, 1e9, 1e-10], rtol=1e-15)
        np.testing.assert_allclose(physical, [3e-8, 3e-8, 1e-10], rtol=1e-15)
        worst, limited = convergence.assess(np.array([3e-8, 2e-3, 0.0]), tau, physical, rows)
        np.testing.assert_allclose(worst, [1.0, 0.0], atol=1e-15)
        np.testing.assert_array_equal(limited, [1, 0])
        # FP32 takes its own relative tolerance.
        policy = ConvergencePolicy(
            absolute=(1e-9, 1e-10), relative=(1e-6, 1e-6), noise=(1.0, 1.0), relative_fp32=(1e-4, 1e-4)
        )
        _, physical = convergence.tolerances([1e-2, -3e-2, 0.0], [0.0, 0.0, 0.0], rows, policy, np.float32)
        np.testing.assert_allclose(physical, [3e-6, 3e-6, 1e-10], rtol=1e-6)

    def test_scene_tolerance_validation(self):
        for invalid in (0.0, -1.0, float("nan"), float("inf"), True):
            for key in ("relative", "force", "torque"):
                values = {"relative": 0.001, "force": 0.0001, "torque": 1e-6}
                values[key] = invalid
                with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                    SolverMonolithic.ResidualTolerances(**values)

    def test_policy_validation(self):
        """Reject missing, nonpositive or nonfinite policy values."""
        for values in ((1e-9,), (0.0, 1.0), (1.0, float("nan"))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ConvergencePolicy(absolute=values)


add_function_test(
    TestMonolithicConvergence,
    "test_scene_residual_tolerances",
    test_scene_residual_tolerances,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicConvergence,
    "test_criterion_matches_oracle",
    test_criterion_matches_oracle,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicConvergence,
    "test_nonfinite_tolerance_never_converges",
    test_nonfinite_tolerance_never_converges,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicConvergence,
    "test_nonfinite_allowance_is_outside_the_physical_bound",
    test_nonfinite_allowance_is_outside_the_physical_bound,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicConvergence,
    "test_physical_bound_is_within_the_row_tolerance",
    test_physical_bound_is_within_the_row_tolerance,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicConvergence,
    "test_nonfinite_magnitude_fails_the_step",
    test_nonfinite_magnitude_fails_the_step,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicConvergence,
    "test_moving_body_resolves_its_load",
    test_moving_body_resolves_its_load,
    devices=get_test_devices(),
)
add_function_test(
    TestMonolithicConvergence,
    "test_local_load_is_not_diluted",
    test_local_load_is_not_diluted,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
