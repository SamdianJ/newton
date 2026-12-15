# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A step that rolls back again from the input of the previous rollback says so.

A rollback returns the step's input. Stepping again with the same state, control and time step repeats
the failure, on the CPU bit for bit, and each of those steps used to report exactly what the first one
did. ``Stats.variational["repeated_rollback"]`` and the failure reason now name the repeat; the status and
the original reason stay.

The scene: two FREE boxes, the upper one (40 mm half extent) starting sunk through the top face of the
lower one (50 mm half extent) until its own top face is 5 mm above it. Top-face samples of the lower box
inside the upper box's footprint are nearest the upper box's top face, whose normal is their own, so the
``guard`` policy rejects the step start and every step rolls back without a trial. The same boxes 10 mm
apart publish.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices

DT = 2e-3
PRECISIONS = ("fp64", "fp32")


def boxes(device, precision, gap, **options):
    """Lower box resting on the ground, the upper box's bottom face ``gap`` [m] above the lower box's
    top face; a negative ``gap`` leaves the upper box's top face ``-gap`` above it instead."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))

    def cfg(density):
        return builder.ShapeConfig(density=density, margin=0.0, has_particle_collision=False)

    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=cfg(0.0))
    upper = 0.1 + gap + 0.04 if gap >= 0 else 0.1 - gap - 0.04
    for half, z in ((0.05, 0.05), (0.04, upper)):
        pose = wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())
        body = builder.add_link(xform=pose)
        builder.add_articulation([builder.add_joint_free(body, parent_xform=pose)])
        builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg(1000.0))
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        precision=precision,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        friction_velocity_scale=0.01,
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
        **options,
    )
    return solver, solver.create_state(dt=DT), solver.create_control()


def step(solver, state, control, dt=DT, out=None):
    solver.step(state, state if out is None else out, control, dt=dt)
    return solver.last_stats


def assert_first(test, stats):
    """A rollback that repeats nothing."""
    test.assertTrue(stats.rolled_back, stats.failure_reason)
    test.assertNotIn("repeated_rollback", stats.variational)
    test.assertNotIn("from the same state", stats.failure_reason or "")


def assert_repeat(test, stats, count, first):
    """The ``count``-th rollback after the one of step ``first`` from the same input."""
    test.assertTrue(stats.rolled_back, stats.failure_reason)
    test.assertEqual(stats.variational.get("repeated_rollback"), {"count": count, "first_generation": first})
    note = f"rollback {count + 1} from the same state, control and time step since step {first}"
    test.assertTrue((stats.failure_reason or "").endswith(note), stats.failure_reason)


def test_repeated_rollback_is_reported(test, device):
    """The second and later rollbacks from one input carry the count and the first rollback's step."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, control = boxes(device, precision, -0.005)
            first = step(solver, state, control)
            assert_first(test, first)
            # The scene's premise: the step start is rejected too, so the step ends without a trial.
            test.assertEqual(first.status, SolverMonolithic.Status.NONFINITE)
            test.assertIn("Invalid contact geometry", first.failure_reason)
            test.assertEqual(first.line_search_iterations, 0)
            for count in (1, 2, 3):
                stats = step(solver, state, control)
                assert_repeat(test, stats, count, first.step_generation)
                test.assertEqual(stats.status, first.status)
                # The original reason leads, unchanged.
                test.assertTrue(stats.failure_reason.startswith(first.failure_reason + "; "), stats.failure_reason)
                test.assertEqual(stats.line_search_iterations, 0)


def test_repeat_follows_the_input_not_the_object(test, device):
    """An equal state in another object repeats; a separate output state does not hide the repeat."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, control = boxes(device, precision, -0.005)
            first = step(solver, state, control)
            assert_first(test, first)
            twin, twin_control = solver.create_state(dt=DT), solver.create_control()
            assert_repeat(test, step(solver, twin, twin_control), 1, first.step_generation)
            out = solver.create_state(dt=DT)
            assert_repeat(test, step(solver, state, control, out=out), 2, first.step_generation)
            assert_repeat(test, step(solver, state, control), 3, first.step_generation)

            # The first rollback of a run may itself write to a separate output state.
            solver, state, control = boxes(device, precision, -0.005)
            first = step(solver, state, control, out=solver.create_state(dt=DT))
            assert_first(test, first)
            assert_repeat(test, step(solver, state, control), 1, first.step_generation)


def test_changed_input_is_not_a_repeat(test, device):
    """A different time step, control, state or gravity starts over, also when that step rolls back."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, control = boxes(device, precision, -0.005)
            first = step(solver, state, control)
            assert_repeat(test, step(solver, state, control), 1, first.step_generation)

            def change(dt, _solver=solver, _state=state, _control=control):
                changed = step(_solver, _state, _control, dt=dt)
                assert_first(test, changed)
                assert_repeat(test, step(_solver, _state, _control, dt=dt), 1, changed.step_generation)

            change(DT / 2)
            force = control.joint_f.numpy().copy()
            force[0] = 1.0e-3
            control.joint_f.assign(force)
            change(DT / 2)
            wrench = state.body_f.numpy().copy()
            wrench[1, 0] = 1.0e-3
            state.body_f.assign(wrench)
            change(DT / 2)
            gravity = solver.model.gravity.numpy().copy()
            gravity[0, 2] = -9.0
            solver.model.gravity.assign(gravity)
            change(DT / 2)
            change(DT)


def test_published_steps_do_not_report(test, device):
    """Published steps never carry the entry and keep no input copy, a publication between two rollbacks
    starts over, and an input rejected before the iteration is not a rollback."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            apart, state, control = boxes(device, precision, 0.01)
            for _ in range(3):
                stats = step(apart, state, control)
                test.assertFalse(stats.rolled_back, stats.failure_reason)
                test.assertNotIn("repeated_rollback", stats.variational)
                test.assertIsNone(getattr(apart, "_rolled_back_input", "no such attribute"))

            solver, sunk, control = boxes(device, precision, -0.005)
            # The same solver's state with the upper box lifted to 10 mm above the lower one.
            source = solver.model.state()
            q = source.joint_q.numpy().copy()
            q[9] = 0.085
            source.joint_q.assign(q)
            newton.eval_fk(solver.model, source.joint_q, source.joint_qd, source)
            separate, out = solver.create_state(dt=DT, source=source), solver.create_state(dt=DT)
            first = step(solver, sunk, control)
            assert_repeat(test, step(solver, sunk, control), 1, first.step_generation)
            published = step(solver, separate, control, out=out)
            test.assertFalse(published.rolled_back, published.failure_reason)
            test.assertNotIn("repeated_rollback", published.variational)
            test.assertIsNone(getattr(solver, "_rolled_back_input", "no such attribute"))
            again = step(solver, sunk, control)
            assert_first(test, again)
            assert_repeat(test, step(solver, sunk, control), 1, again.step_generation)

            wrench = sunk.body_f.numpy().copy()
            wrench[1, 2] = np.nan
            sunk.body_f.assign(wrench)
            for _ in range(2):
                with test.assertRaises(ValueError):
                    solver.step(sunk, sunk, control, dt=DT)
            # A rejected input keeps the previous step's Stats and is never counted.
            assert_repeat(test, solver.last_stats, 1, again.step_generation)
            wrench[1, 2] = 0.0
            sunk.body_f.assign(wrench)
            assert_repeat(test, step(solver, sunk, control), 2, again.step_generation)


def test_repeat_without_a_reason(test, device):
    """A rollback that carries no reason (one Newton iteration under ``strict``) repeats with the note alone."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver, state, control = boxes(device, precision, 0.01, newton_max_iterations=1)
            first = step(solver, state, control)
            test.assertEqual(first.status, SolverMonolithic.Status.NONLINEAR_MAX_ITERATIONS)
            test.assertIsNone(first.failure_reason)
            assert_first(test, first)
            stats = step(solver, state, control)
            assert_repeat(test, stats, 1, first.step_generation)
            test.assertTrue(stats.failure_reason.startswith("rollback 2 from"), stats.failure_reason)


def test_stopped_publication_and_late_failures(test, device):
    """A stopped publication starts over like a converged one; a rollback after the output was assigned
    is reported when it repeats; an exception that is not a step failure forgets the input, whether it
    leaves the iteration or the step's preparation before it."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            options = {"publish_policy": "current_iterate", "newton_max_iterations": 1}
            solver, sunk, control = boxes(device, precision, -0.005, **options)
            source = solver.model.state()
            q = source.joint_q.numpy().copy()
            q[9] = 0.085
            source.joint_q.assign(q)
            newton.eval_fk(solver.model, source.joint_q, source.joint_qd, source)
            separate, out = solver.create_state(dt=DT, source=source), solver.create_state(dt=DT)
            first = step(solver, sunk, control)
            assert_repeat(test, step(solver, sunk, control), 1, first.step_generation)
            stopped = step(solver, separate, control, out=out)
            test.assertFalse(stopped.rolled_back, stopped.failure_reason)
            test.assertFalse(stopped.converged)
            test.assertEqual(stopped.variational["publication_status"], "STOPPED_ACCEPTED")
            test.assertNotIn("repeated_rollback", stopped.variational)
            again = step(solver, sunk, control)
            assert_first(test, again)

            # A failure after the output was assigned: the input is restored, and it repeats.
            apart, state, control = boxes(device, precision, 0.01)
            test.assertFalse(step(apart, state, control).rolled_back)

            def late(run=apart):
                raise _StepFailure(run.Status.NONFINITE, "failure after output assignment")

            with patch.object(apart, "_publish_diagnostics", side_effect=late):
                first = step(apart, state, control)
                assert_first(test, first)
                test.assertEqual(first.failure_reason, "failure after output assignment")
                assert_repeat(test, step(apart, state, control), 1, first.step_generation)

                # Not a step failure: the exception leaves, and the next rollback repeats nothing.
                with patch.object(apart, "_validate_final", side_effect=RuntimeError("not a step failure")):
                    with test.assertRaisesRegex(RuntimeError, "not a step failure"):
                        apart.step(state, state, control, dt=DT)
                test.assertIsNone(getattr(apart, "_rolled_back_input", "no such attribute"))
                again = step(apart, state, control)
                assert_first(test, again)
                assert_repeat(test, step(apart, state, control), 1, again.step_generation)

                # The same when the step never reaches its iteration: nothing was restored or reported
                # for that call, so the copy must not outlive it.
                with patch.object(apart, "_prepare_step", side_effect=RuntimeError("no preparation")):
                    with test.assertRaisesRegex(RuntimeError, "no preparation"):
                        apart.step(state, state, control, dt=DT)
                test.assertIsNone(getattr(apart, "_rolled_back_input", "no such attribute"))
                assert_first(test, step(apart, state, control))


def test_compared_input(test, device):
    """What counts as the same input: every state and control array bit for bit, the time step, the
    floating-root limits and gravity; an attribute that cannot be read never compares equal."""
    from newton._src.solvers.monolithic.step_input import RolledBackInput  # noqa: PLC0415

    def inputs():
        def array(values, dtype=wp.float32):
            return wp.array(np.asarray(values), dtype=dtype, device=device)

        history = newton.Model.AttributeNamespace("history")
        history.v, history.label = array([2.0]), "a"
        state = SimpleNamespace(q=array([0.0, 1.0]), unused=None, history=history)
        control = SimpleNamespace(f=array([3.0]), activations=None, names={"a": (1, 2)})
        return [state, control, 0.5, {3: (1.0, 2.0)}, array([[0.0, 0.0, -9.81]], dtype=wp.vec3)]

    reference = inputs()
    saved = RolledBackInput(*reference, 7)
    test.assertEqual((saved.generation, saved.count), (7, 0))
    test.assertTrue(saved.matches(*reference))
    test.assertTrue(saved.matches(*inputs()))

    def differs(edit):
        changed = inputs()
        edit(changed)
        test.assertFalse(saved.matches(*changed))

    def replace(index, value):
        return lambda changed: changed.__setitem__(index, value)

    differs(lambda c: c[0].q.assign(np.array([0.0, np.nextafter(np.float32(1.0), np.float32(2.0))])))
    differs(lambda c: c[0].q.assign(np.array([-0.0, 1.0])))
    differs(lambda c: c[0].history.v.assign(np.array([2.5])))
    differs(lambda c: setattr(c[0].history, "label", "b"))
    differs(lambda c: setattr(c[0], "q", wp.zeros(3, dtype=wp.float32, device=device)))
    differs(lambda c: setattr(c[0], "q", wp.array(np.array([0.0, 1.0]), dtype=wp.float64, device=device)))
    differs(lambda c: setattr(c[0], "unused", wp.zeros(1, dtype=wp.float32, device=device)))
    differs(lambda c: setattr(c[0], "extra", 1))
    differs(lambda c: delattr(c[0], "unused"))
    differs(lambda c: c[1].f.assign(np.array([3.5])))
    differs(lambda c: setattr(c[1], "activations", wp.zeros(1, dtype=wp.float32, device=device)))
    differs(lambda c: setattr(c[1], "names", {"a": (1, 3)}))
    differs(replace(2, 0.25))
    differs(replace(3, None))
    differs(replace(3, {3: (1.0, 2.5)}))
    differs(replace(3, {4: (1.0, 2.0)}))
    differs(lambda c: c[4].assign(np.array([[0.0, 0.0, -9.8]])))
    # NaN with the same bits is the same input.
    nan = inputs()
    nan[0].q.assign(np.array([np.nan, 1.0]))
    test.assertTrue(RolledBackInput(*nan, 1).matches(*nan))
    # An attribute this comparison cannot read is never the same, not even as itself.
    opaque = inputs()
    opaque[1].handle = object()
    test.assertFalse(RolledBackInput(*opaque, 1).matches(*opaque))
    limits = inputs()
    limits[3] = [(3, (1.0, 2.0))]
    test.assertFalse(RolledBackInput(*limits, 1).matches(*limits))
    # Neither is a container holding an array, nor an object that is not an attribute namespace;
    # taking the copy and comparing must not raise on them.
    for attribute in ([np.zeros(2)], {"a": np.zeros(2)}, SimpleNamespace(v=1)):
        held = inputs()
        held[0].attached = attribute
        test.assertFalse(RolledBackInput(*held, 1).matches(*held))


class TestMonolithicSolverRollbackRepeat(unittest.TestCase):
    pass


for _test in (
    test_repeated_rollback_is_reported,
    test_repeat_follows_the_input_not_the_object,
    test_changed_input_is_not_a_repeat,
    test_published_steps_do_not_report,
    test_repeat_without_a_reason,
    test_stopped_publication_and_late_failures,
    test_compared_input,
):
    add_function_test(TestMonolithicSolverRollbackRepeat, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
