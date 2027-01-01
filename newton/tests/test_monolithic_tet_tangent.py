# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exact search tangent of Smith tets (``tet_search_tangent``): against an independent oracle and differences of the
residual, its effect on the Newton rounds of a squeezed beam, the return to projected elements, and the option."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import inspection, producers
from newton._src.solvers.monolithic.config import MonolithicConfig
from newton.tests.test_monolithic_tet_multibody import make_solver, tet_builder
from newton.tests.test_monolithic_tet_volume_average import beam, block, evaluate, objective, reference, tangent
from newton.tests.unittest_utils import add_function_test, get_test_devices

SQUEEZE = (1.02, 1.01, 0.8)
"""Stretches of a block pressed along z; the sides can hardly give way at a Poisson ratio of 0.49."""


def squeezed(device, *, average, dtype, **shape):
    model, points, _, held = block(device, fixed=True, **shape)
    initial = model.particle_q.numpy().astype(np.float64)
    positions = (points @ np.diag(SQUEEZE)).astype(np.float32).astype(np.float64)
    positions[held] = initial[held]
    return objective(model, dtype, average=average), positions, initial, held


def test_matches_the_oracle(test, device):
    """Both forms equal those of the oracle, in both precisions, with and without averaged volumes; they differ."""
    for average in (False, True):
        for dtype, rtol in ((wp.float64, 3e-9), (wp.float32, 1e-4)):
            with test.subTest(average=average, dtype=dtype):
                obj, positions, initial, _ = squeezed(device, average=average, dtype=dtype, split=True)
                found, residuals, blocks = {}, {}, {}
                for project in (True, False):
                    matrix, operator, residuals[project], work = tangent(obj, positions, initial, project=project)
                    test.assertEqual(int(work.failure_flags.numpy()[0]), 0)
                    found[project] = matrix + (0.0 if operator is None else operator.dense())
                    expected = reference(obj, positions, initial, project=project)[2]
                    size = np.abs(expected).max()
                    np.testing.assert_allclose(found[project], expected, rtol=0, atol=rtol * size)
                    blocks[project] = work.smith_nodal
                # The sums over the elements of a vertex may be taken in another order on CUDA.
                few = 8 * np.finfo(residuals[True].dtype).eps * np.abs(residuals[True]).max()
                np.testing.assert_allclose(residuals[True], residuals[False], rtol=0, atol=few)
                test.assertGreater(np.abs(found[True] - found[False]).max(), 0.01 * size)
                # Only the exact form asks for the element blocks, which are then the ones in the tangent.
                exact = blocks[False].numpy().astype(np.float64)
                least = np.linalg.eigvalsh(exact)
                test.assertLess((least[:, 0] / least[:, -1]).min(), -0.01)


def test_is_the_derivative_of_the_residual(test, device):
    """Differences of the residual along random directions; the projected form misses them by far."""
    h = 1e-9
    for average in (False, True):
        with test.subTest(average=average):
            obj, positions, initial, held = squeezed(device, average=average, dtype=wp.float64, split=True)
            direction = np.where(held[:, None], 0.0, np.random.default_rng(1).standard_normal(positions.shape))
            change = [evaluate(obj, positions + s * h * direction, initial)[1] for s in (1, -1)]
            derivative = ((change[0] - change[1]) / (2 * h)).ravel()
            size = np.abs(derivative).max()
            for project, least, most in ((False, 0.0, 1e-5), (True, 1e-3, np.inf)):
                matrix, operator, _, _ = tangent(obj, positions, initial, project=project)
                product = (matrix + (0.0 if operator is None else operator.dense())) @ direction[~held].ravel()
                error = np.abs(product - derivative).max() / size
                test.assertGreaterEqual(error, least)
                test.assertLess(error, most)


def press(scene, squeeze):
    """Push the x = L face of the beam towards the other by ``squeeze`` of the length, and a little sideways."""
    targets = scene.model_positions()
    targets[scene.tip, 0] -= squeeze * scene.size[0]
    targets[scene.tip, 2] += 0.3 * squeeze * scene.size[0]
    scene.set_targets(targets)
    return scene.step()


def test_squeezed_beam_takes_fewer_rounds(test, device, precision, average):
    """Less than half the Newton rounds of the projected form, and the same solution. The projected form creeps up to
    the residual tolerance, which leaves the two solutions further apart in FP32."""
    squeeze = {"fp64": 0.05, "fp32": 0.1}[precision] + 0.05 * average
    limit = {"fp64": 1e-4, "fp32": 1e-2}[precision]
    rounds, ends = {}, {}
    for form in ("projected", "exact"):
        scene = beam(device, precision, average=average, rounds=200, cells=(3, 2, 2), tet_search_tangent=form)
        stats = press(scene, squeeze)
        test.assertEqual(stats.status, scene.solver.Status.SUCCESS, stats.failure_reason)
        rounds[form], ends[form] = stats.nonlinear_iterations, scene.positions()
    test.assertLess(rounds["exact"], 0.5 * rounds["projected"], rounds)
    moved = np.abs(ends["exact"] - scene.model_positions()).max()
    test.assertLess(np.abs(ends["exact"] - ends["projected"]).max(), limit * moved)


def test_buckling_falls_back(test, device):
    """Pushed along its axis, a straight beam must bow out. A round that meets the negative curvature tries one
    regularization and then projected elements, not larger and larger regularizations, and the step converges. Captured
    rounds give the bits of eager ones, also where the two forms take turns."""
    for precision in ("fp64", "fp32"):
        for average in (False, True):
            with test.subTest(precision=precision, average=average):
                ends = []
                for graph in (False, True) if wp.get_device(device).is_cuda else (False,):
                    scene = beam(
                        device,
                        precision,
                        graph=graph,
                        average=average,
                        cells=(8, 1, 1),
                        dt=10.0,
                        rounds=100,
                        tet_search_tangent="exact",
                    )
                    stats = press(scene, 0.05)
                    test.assertEqual(stats.status, scene.solver.Status.SUCCESS, stats.failure_reason)
                    projected, attempts = (
                        stats.variational[k] for k in ("projected_search", "linear_direction_attempts")
                    )
                    test.assertTrue(0 < len(projected) < stats.nonlinear_iterations)
                    for index in range(stats.nonlinear_iterations):
                        tried = [
                            (attempt["tangent"], attempt["regularization"])
                            for attempt in attempts
                            if attempt["iteration"] == index
                        ]
                        whole = [("signed", 0.0), ("signed", 0.01), ("projected", 0.0)]
                        test.assertEqual(tried, whole[: len(tried)])
                        test.assertEqual(len(tried) == 3, index in projected)
                    used = {trial["tangent"] for trial in stats.variational["trials"] if trial["accepted"]}
                    test.assertEqual(used, {"projected", "signed"})
                    ends.append((projected, stats.nonlinear_iterations, scene.positions().tolist()))
                test.assertTrue(all(end == ends[0] for end in ends))


def test_rejected_direction_climbs_on(test, device):
    """A round that found a direction keeps its regularizations: when no trial along it passes, the next larger one
    follows, not the projected elements."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            scene = beam(
                device, precision, average=False, cells=(8, 1, 1), dt=10.0, rounds=100, tet_search_tangent="exact"
            )
            solver, refused = scene.solver, set()
            evaluate_trial = solver._problem.evaluate_trial

            def refuse(dt, *, solver=solver, refused=refused, evaluate_trial=evaluate_trial):
                if solver._metrics["lambda_value"] == 0.01 and not solver._problem.search_projects_contact:
                    refused.add(solver._metrics["nonlinear_iterations"])
                    return None
                return evaluate_trial(dt)

            with patch.object(solver._problem, "evaluate_trial", refuse):
                stats = press(scene, 0.05)
            test.assertEqual(stats.status, solver.Status.SUCCESS, stats.failure_reason)
            test.assertTrue(refused)
            for index in refused:
                tried = [
                    (attempt["tangent"], attempt["regularization"])
                    for attempt in stats.variational["linear_direction_attempts"]
                    if attempt["iteration"] == index
                ]
                test.assertEqual(tried[:3], [("signed", 0.0), ("signed", 0.01), ("signed", 0.1)])
                test.assertNotIn(index, stats.variational["projected_search"])


def test_only_rounds_use_exact_elements(test, device):
    """Every round assembles exact elements, also the one that finds the step converged or the limit of rounds reached.
    An iterate that no round has assessed is assembled once more for its check, with projected elements: one published
    at the limit, and one that FP32 takes as converged from its residual bounds alone."""
    for precision, rounds, converged, checked in (("fp64", 50, True, 0), ("fp64", 2, False, 1), ("fp32", 50, True, 1)):
        with test.subTest(precision=precision, rounds=rounds):
            scene = beam(device, precision, rounds=rounds, tet_search_tangent="exact")
            seen, assemble = [], producers.assemble_tet_residual_tangent

            def record(*args, seen=seen, assemble=assemble, **kwargs):
                seen.append(kwargs["project"])
                return assemble(*args, **kwargs)

            with patch.object(producers, "assemble_tet_residual_tangent", record):
                stats = press(scene, 0.05)
            test.assertEqual((stats.converged, stats.rolled_back), (converged, False))
            searched = []
            for index in range(stats.nonlinear_iterations + (1 if converged else 2) - checked):
                searched += [False, True] if index in stats.variational.get("projected_search", ()) else [False]
            test.assertEqual(seen, searched + [True] * checked)
            test.assertTrue(scene.solver._problem.projects_tets)


class TestMonolithicTetTangent(unittest.TestCase):
    def test_option(self):
        """The default form leaves the checkpoint identity as it was before the option."""
        options = {"friction_velocity_scale": 0.1, "material_model": "smith_log_stabilized"}
        default, exact = (MonolithicConfig(**options, **more) for more in ({}, {"tet_search_tangent": "exact"}))
        self.assertEqual(default.tet_search_tangent, "projected")
        self.assertEqual(set(exact.identity_fields()) - set(default.identity_fields()), {"tet_search_tangent"})
        for change, message in (
            ({"tet_search_tangent": "signed"}, "Unknown tet search tangent"),
            ({"contact_search_tangent": "positive_semidefinite"}, 'requires contact_search_tangent="signed"'),
            ({"material_model": "kim_stable_no_log"}, 'requires material_model="smith_log_stabilized"'),
        ):
            with self.assertRaisesRegex(ValueError, message):
                MonolithicConfig(**{**options, "tet_search_tangent": "exact", **change})

    def test_solver_and_capture(self):
        """A capture names the form; a scene without a tet refuses the option and captures None."""
        scene = beam("cpu", "fp64", tet_search_tangent="exact")
        self.assertEqual(inspection.capture(scene.solver, scene.state)["schema"]["tet_search_tangent"], "exact")
        scene = beam("cpu", "fp64")
        self.assertEqual(inspection.capture(scene.solver, scene.state)["schema"]["tet_search_tangent"], "projected")
        builder, cables = tet_builder((), cable=True)
        model = builder.finalize(device="cpu")
        with self.assertRaisesRegex(ValueError, "tet_search_tangent requires a tet"):
            make_solver(model, cable_inputs=cables, tet_search_tangent="exact")
        solver = make_solver(model, cable_inputs=cables)
        state = solver.create_state(dt=0.01)
        self.assertIsNone(inspection.capture(solver, state)["schema"]["tet_search_tangent"])


for device in get_test_devices():
    functions = [
        test_matches_the_oracle,
        test_is_the_derivative_of_the_residual,
        test_buckling_falls_back,
        test_rejected_direction_climbs_on,
        test_only_rounds_use_exact_elements,
    ]
    for function in functions:
        add_function_test(TestMonolithicTetTangent, function.__name__, function, devices=[device])
    for precision in ("fp64", "fp32"):
        for average in (False, True):
            add_function_test(
                TestMonolithicTetTangent,
                f"test_squeezed_beam_takes_fewer_rounds_{precision}_{'averaged' if average else 'element'}",
                test_squeezed_beam_takes_fewer_rounds,
                devices=[device],
                precision=precision,
                average=average,
            )

if __name__ == "__main__":
    unittest.main(verbosity=2)
