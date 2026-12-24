# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Moving boundaries of tet bodies: fixed vertices (inv_mass 0) follow ``control._monolithic_tet.target_position``.

The scene is the twisting beam of the tet stress cases at 4 x 1 x 1 cells: both end faces fixed, the
x = L face turned about the beam axis by ``TURN`` [rad] per step. The prediction and every trial put a
fixed vertex on its target with the velocity (target - x_n) / dt of implicit Euler. Without a tet
control, or with targets at the Model positions, the fixed vertices stay where the Model puts them.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import inspection
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tet_stress_scenes import twist_about_x, twisting_beam

CELLS = (4, 1, 1)
TURN = 0.05
"""Turn of the x = L face per step [rad]."""
DT = 0.1
PRECISIONS = ("fp64", "fp32")


def scene(device, precision, *, graph=False, angle=0.0, solver_options=None):
    return twisting_beam(
        CELLS,
        angle=angle,
        dt=DT,
        precision=precision,
        device=device,
        use_cuda_graph=graph,
        newton_max_iterations=50,
        linear_max_iterations=1000,
        solver_options=solver_options,
    )


def native(beam):
    return np.float64 if beam.solver.precision.value == "fp64" else np.float32


def targets(beam, step):
    """Target of every particle after ``step`` steps: the x = L face turned by step * TURN, the rest at Model."""
    model_x = beam.model.particle_q.numpy().astype(np.float64)
    turned = twist_about_x(model_x, np.full(len(model_x), step * TURN), (0.5 * beam.size[1], 0.5 * beam.size[2]))
    out = model_x.copy()
    out[beam.tip] = turned[beam.tip]
    return out.astype(native(beam))


def drive(beam, step):
    beam.control._monolithic_tet.target_position.assign(targets(beam, step))
    return beam.step()


def snapshot(beam):
    return beam.state.particle_q.numpy().copy(), beam.state.particle_qd.numpy().copy()


def assert_on_targets(test, beam, step, previous):
    """Fixed vertices sit exactly on the step's targets, with velocity (target - x_n) / dt in native precision."""
    x, v = snapshot(beam)
    goal, dt = targets(beam, step), native(beam)(DT)
    fixed = beam.fixed
    np.testing.assert_array_equal(x[fixed], goal[fixed])
    np.testing.assert_array_equal(v[fixed], (goal[fixed] - previous[fixed]) / dt)


def test_fixed_vertices_follow_targets(test, device):
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            beam = scene(device, precision)
            previous = beam.model.particle_q.numpy().astype(native(beam))
            for step in (1, 2, 3):
                stats = drive(beam, step)
                test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
                assert_on_targets(test, beam, step, previous)
                previous = snapshot(beam)[0]
            # The interior follows the turned end: the mid-span vertices turned by a part of the end's angle.
            x = previous.astype(np.float64)
            rest = beam.model.particle_q.numpy().astype(np.float64)
            middle = (~beam.fixed) & (np.abs(rest[:, 0] - 0.5 * beam.size[0]) < 1e-6)
            center = np.array([0.5 * beam.size[1], 0.5 * beam.size[2]])
            turned = np.arctan2(x[middle, 2] - center[1], x[middle, 1] - center[0]) - np.arctan2(
                rest[middle, 2] - center[1], rest[middle, 1] - center[0]
            )
            turned = (turned + np.pi) % (2 * np.pi) - np.pi
            test.assertTrue(np.all(turned > 0.2 * 3 * TURN) and np.all(turned < 3 * TURN), turned)
            # A step without a tet control returns the fixed vertices to their Model positions.
            del beam.control._monolithic_tet
            stats = beam.step()
            test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
            x, v = snapshot(beam)
            model_x = beam.model.particle_q.numpy().astype(native(beam))
            np.testing.assert_array_equal(x[beam.fixed], model_x[beam.fixed])
            np.testing.assert_array_equal(
                v[beam.fixed], (model_x[beam.fixed] - previous[beam.fixed]) / native(beam)(DT)
            )


def test_invalid_targets_are_refused(test, device):
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            beam = scene(device, precision)
            free = int(np.flatnonzero(~beam.fixed)[0])
            tip = int(np.flatnonzero(beam.tip)[0])
            before = snapshot(beam)
            cases = []
            moved = targets(beam, 1)
            moved[free] += native(beam)(1e-3)
            cases.append((moved, rf"particle {free}\b.*not a fixed tet vertex"))
            nonfinite = targets(beam, 1)
            nonfinite[tip, 1] = np.nan
            cases.append((nonfinite, rf"Nonfinite tet control target_position at particle {tip}\b"))
            for values, message in cases:
                beam.control._monolithic_tet.target_position.assign(values)
                with test.assertRaisesRegex(ValueError, message):
                    beam.step()
                after = snapshot(beam)
                np.testing.assert_array_equal(after[0], before[0])
                np.testing.assert_array_equal(after[1], before[1])
            other = wp.zeros(
                beam.model.particle_count, dtype=wp.vec3f if precision == "fp64" else wp.vec3d, device=device
            )
            beam.control._monolithic_tet.target_position = other
            with test.assertRaisesRegex(ValueError, "Invalid tet control: target_position"):
                beam.step()
            # The refusals leave the solver usable: a valid target steps normally.
            beam.control._monolithic_tet.target_position = wp.array(
                targets(beam, 1), dtype=beam.solver._states.vector, device=device
            )
            stats = beam.step()
            test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
            assert_on_targets(test, beam, 1, before[0])


def test_model_targets_match_no_control(test, device):
    """Targets at the Model positions and no tet control step bit for bit alike (the feature off)."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            with_targets, without = scene(device, precision, angle=0.3), scene(device, precision, angle=0.3)
            with_targets.control._monolithic_tet.target_position.assign(
                with_targets.model.particle_q.numpy().astype(native(with_targets))
            )
            del without.control._monolithic_tet
            for _ in range(3):
                a, b = with_targets.step(), without.step()
                test.assertEqual(a.status, with_targets.solver.Status.SUCCESS, a.failure_reason)
                test.assertEqual(
                    (a.nonlinear_iterations, a.linear_iterations), (b.nonlinear_iterations, b.linear_iterations)
                )
                for left, right in zip(snapshot(with_targets), snapshot(without), strict=True):
                    test.assertEqual(left.tobytes(), right.tobytes())
            x = snapshot(without)[0]
            model_x = without.model.particle_q.numpy().astype(native(without))
            np.testing.assert_array_equal(x[without.fixed], model_x[without.fixed])
            # The twisted interior relaxes, so the comparison covers motion of the free vertices.
            test.assertGreater(np.abs(x[~without.fixed] - model_x[~without.fixed]).max(), 1e-6)


def test_restart_keeps_targets(test, device):
    """A step restarted from its start (S-003) still puts the fixed vertices on their targets."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            beam = scene(device, precision)
            previous = beam.model.particle_q.numpy().astype(native(beam))
            run, calls = beam.solver, []
            original = run._domain

            def first_outside(candidate, original=original, calls=calls):
                calls.append(candidate)
                return False if len(calls) == 1 else original(candidate)

            with patch.object(run, "_domain", side_effect=first_outside):
                stats = drive(beam, 1)
            test.assertEqual(stats.predictor_fallbacks, 1)
            test.assertEqual(stats.status, run.Status.SUCCESS, stats.failure_reason)
            assert_on_targets(test, beam, 1, previous)


def test_initial_guesses_follow_targets(test, device):
    """Every tet initial guess starts the step with the fixed vertices on their targets."""
    for guess in ("velocity", "feasible_velocity", "previous_position"):
        with test.subTest(guess=guess):
            beam = scene(device, "fp64", solver_options={"tet_initial_guess": guess})
            previous = beam.model.particle_q.numpy()
            for step in (1, 2):
                stats = drive(beam, step)
                test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
                test.assertEqual(stats.predictor_fallbacks, 0)
                assert_on_targets(test, beam, step, previous)
                previous = snapshot(beam)[0]


def test_checkpoint_round_trip(test, device):
    """A checkpoint taken after the boundary moved resumes bit for bit."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision), tempfile.TemporaryDirectory() as directory:
            first = scene(device, precision)
            for step in (1, 2):
                drive(first, step)
            path = Path(directory) / "moved.npz"
            first.solver.save_checkpoint(first.state, path)
            reference = []
            for step in (3, 4):
                drive(first, step)
                reference.append(snapshot(first))
            second = scene(device, precision)
            second.solver.load_checkpoint(second.state, path)
            for step, expected in zip((3, 4), reference, strict=True):
                stats = drive(second, step)
                test.assertEqual(stats.status, second.solver.Status.SUCCESS, stats.failure_reason)
                for left, right in zip(snapshot(second), expected, strict=True):
                    test.assertEqual(left.tobytes(), right.tobytes())


def test_graph_matches_eager(test, device):
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            graph, eager = scene(device, precision, graph=True), scene(device, precision, graph=False)
            for step in (1, 2, 3):
                a, b = drive(graph, step), drive(eager, step)
                test.assertEqual(a.status, graph.solver.Status.SUCCESS, a.failure_reason)
                test.assertEqual(b.status, eager.solver.Status.SUCCESS, b.failure_reason)
                for left, right in zip(snapshot(graph), snapshot(eager), strict=True):
                    test.assertEqual(left.tobytes(), right.tobytes())


def test_capture_exports_targets(test, device):
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            beam = scene(device, precision)
            drive(beam, 2)
            result = inspection.capture(beam.solver, beam.state, fields=("tet_fixed_particles", "tet_target_position"))
            ids = np.flatnonzero(beam.fixed)
            np.testing.assert_array_equal(result["arrays"]["tet_fixed_particles"], ids)
            np.testing.assert_array_equal(result["arrays"]["tet_target_position"], targets(beam, 2)[ids])
            test.assertEqual(result["schema"]["fields"]["tet_target_position"]["unit"], "m")


class TestTetMovingBoundary(unittest.TestCase):
    pass


devices = get_test_devices()
cuda_devices = [d for d in devices if wp.get_device(d).is_cuda]
for _test in (
    test_fixed_vertices_follow_targets,
    test_invalid_targets_are_refused,
    test_model_targets_match_no_control,
    test_restart_keeps_targets,
    test_initial_guesses_follow_targets,
    test_checkpoint_round_trip,
    test_capture_exports_targets,
):
    add_function_test(TestTetMovingBoundary, _test.__name__, _test, devices=devices)
add_function_test(
    TestTetMovingBoundary, test_graph_matches_eager.__name__, test_graph_matches_eager, devices=cuda_devices
)


if __name__ == "__main__":
    unittest.main()
