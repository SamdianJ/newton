# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shape and cloth friction where a sliding predictor's answer sticks (P9f-FRIC-01).

The regularized Coulomb friction Hessian has no curvature along a sliding slip. When the friction load can stop
the motion within the step, Newton from the sliding predictor crosses the stick zone, and the next step crosses
back, flipping the slip each iterate. As for cable and angular friction, a contact whose slip reversed against the
comparison iterate takes the upper-bound curvature psi'(rho) / rho along the slip; the history advances only when a
trial is accepted.
"""

import unittest
import unittest.mock

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_contact_negative_curvature import EDGE_SPEED, cube_past_box_edge
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_soft_cube_friction_onset_converges(test, device):
    """A soft cube sliding at 2 cm/s onto a static box with the Franka cube's contact settings and mu = 0.5 sticks
    within the step. Its first step converges within the production limit of 10 iterations in both precisions
    and under the mask, frozen and guard alignment policies (each law path; before, all stopped at the limit: 17
    in FP64 and 20 in FP32 with the limit lifted, slips flipping by 50 falloffs between iterates). The friction
    force on the cube opposes its motion."""
    cases = (("mask", "fp64"), ("mask", "fp32"), ("frozen", "fp64"), ("frozen", "fp32"), ("guard", "fp64"))
    for alignment, precision in cases:
        with test.subTest(alignment=alignment, precision=precision):
            run, state, dt, _edge, _rows = cube_past_box_edge(
                device, precision, -50e-6, friction=0.5, alignment=alignment
            )
            start = state.particle_q.numpy().astype(np.float64)
            run.step(state, state, run.create_control(), dt=dt)
            stats = run.last_stats
            test.assertEqual(stats.status, SolverMonolithic.Status.SUCCESS, stats.status.value)
            test.assertLessEqual(stats.nonlinear_iterations, 10)
            moved = state.particle_q.numpy().astype(np.float64)[:, 1] - start[:, 1]
            # The cube slows (it moves less than the predictor's -v dt) under a friction force along +y.
            test.assertGreater(moved.mean(), -EDGE_SPEED * dt)
            force = run.get_contact_forces(state).particle_force.astype(np.float64)
            test.assertGreater(force[:, 1].sum(), 0.0)


def _evaluate_contact(run, state, dt, steps):
    """Evaluate the shape contact at the step-start poses plus ``steps`` (the state's kinematics)."""
    k, history = run._kinematics, state._monolithic_coupled
    run._contact.evaluate(
        state.particle_q,
        k.poses,
        k.com,
        k.jt,
        k.jw,
        dt=dt,
        rigid_com=history.rigid_com,
        rigid_rotation=history.rigid_rotation,
        steps=steps,
    )


def _shifted_steps(run, state, shift):
    """The state's contact steps with every particle step moved by ``shift`` [m] (a distinct trial point)."""
    steps = list(run._contact_steps(state))
    particles = steps[0].numpy().copy()
    particles += np.asarray(shift, dtype=particles.dtype)
    steps[0] = wp.array(particles, dtype=steps[0].dtype, device=steps[0].device)
    return tuple(steps)


def test_rejected_trial_keeps_the_slip_history(test, device):
    """The shape contact's slip history: an iterate evaluation records into ``iterate`` and leaves ``previous``, a
    trial's records into ``trial`` and leaves both, so a rejected trial changes nothing the next tangent reads.
    Accepting shifts ``iterate`` into ``previous`` and ``trial`` into ``iterate``; the publication and the step start
    clear all three, so an evaluation after the step takes the tangent of its state alone."""
    run, state, dt, _edge, _rows = cube_past_box_edge(device, "fp64", -50e-6, friction=0.5)
    run.step(state, state, run.create_control(), dt=dt)
    contact = run._contact
    history = contact._batch.slip_history
    slots = ("previous", "iterate", "trial")
    test.assertGreater(history.previous.shape[0], 0)
    for name in slots:
        test.assertEqual(np.abs(getattr(history, name).numpy()).max(), 0.0)
    falloff = 0.01 * dt
    contact.evaluating_trial(False)
    _evaluate_contact(run, state, dt, _shifted_steps(run, state, (0.0, -50 * falloff, 0.0)))
    first = {name: getattr(history, name).numpy().copy() for name in slots}
    test.assertGreater(np.abs(first["iterate"]).max(), 0.0)
    contact.evaluating_trial(False)
    _evaluate_contact(run, state, dt, _shifted_steps(run, state, (0.0, 50 * falloff, 0.0)))
    iterate = {name: getattr(history, name).numpy().copy() for name in slots}
    np.testing.assert_array_equal(iterate["previous"], first["previous"])
    np.testing.assert_array_equal(iterate["trial"], first["trial"])
    test.assertGreater(np.abs(iterate["iterate"] - first["iterate"]).max(), 10 * falloff)
    contact.evaluating_trial(True)
    _evaluate_contact(run, state, dt, _shifted_steps(run, state, (0.0, -20 * falloff, 0.0)))
    trial = {name: getattr(history, name).numpy().copy() for name in slots}
    np.testing.assert_array_equal(trial["previous"], iterate["previous"])
    np.testing.assert_array_equal(trial["iterate"], iterate["iterate"])
    test.assertGreater(np.abs(trial["trial"] - iterate["iterate"]).max(), 10 * falloff)
    contact.accept_iterate()
    np.testing.assert_array_equal(history.previous.numpy(), iterate["iterate"])
    np.testing.assert_array_equal(history.iterate.numpy(), trial["trial"])
    contact.reset_step_history()
    for name in slots:
        test.assertEqual(np.abs(getattr(history, name).numpy()).max(), 0.0)


def test_reversed_slip_changes_only_the_tangent(test, device):
    """At one state, evaluated with no reversed slip and with every slip reversed against its comparison iterate:
    energies, residual, forces and their magnitudes are bit for bit the same; along the slip of a reversed loaded
    sample on the flat top face the curvature equals the one across it (the upper bound psi'(rho) / rho), which it
    does not where nothing reversed. The cube rests 5 mm inside the box's edge, where the top face is flat (no
    distance curvature mixes into the friction block)."""
    run, state, dt, _edge, _rows = cube_past_box_edge(device, "fp64", -5e-3, friction=0.5)
    run.step(state, state, run.create_control(), dt=dt)
    contact = run._contact
    history = contact._batch.slip_history
    pool = contact.pool
    steps = _shifted_steps(run, state, (0.0, -30 * 0.01 * dt, 0.0))

    def evaluate(previous):
        history.previous.assign(previous)
        contact.evaluating_trial(False)
        _evaluate_contact(run, state, dt, steps)
        records = pool.records
        count = int(records.count.numpy()[0])
        outputs = [owner.result.numpy().copy() for owner in (pool.energy, pool.residual, pool.force)]
        outputs += [pool.magnitude.numpy().copy(), pool.rounding_magnitude.numpy().copy()]
        return outputs, records.factor_weights.numpy()[: 3 * count].reshape(-1, 3).copy()

    zero = np.zeros_like(history.previous.numpy())
    plain, plain_weights = evaluate(zero)
    reversed_outputs, reversed_weights = evaluate(-history.iterate.numpy())
    for a, b in zip(plain, reversed_outputs, strict=True):
        np.testing.assert_array_equal(a, b)
    loaded = reversed_weights[:, 0] > 0
    test.assertGreater(np.count_nonzero(loaded), 10)
    np.testing.assert_array_equal(reversed_weights[loaded, 1], reversed_weights[loaded, 2])
    test.assertGreater(np.count_nonzero(plain_weights[loaded, 1] != plain_weights[loaded, 2]), 0)


def test_final_validation_reproduces_the_loop_tangent(test, device):
    """The soft cube's first accepted Newton step crosses the stick zone, so that iterate's reversed samples take the
    upper bound along their slip. Rejecting every later trial ends the step, published under ``last_accepted``; the
    final validation re-evaluates the same iterate and must assemble the same weights, because only accepting a
    trial moves the slip history."""
    from unittest.mock import patch  # noqa: PLC0415

    from newton._src.solvers.monolithic import iteration  # noqa: PLC0415

    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            run, state, dt, _edge, _rows = cube_past_box_edge(
                device, precision, -5e-3, friction=0.5, publish="last_accepted"
            )
            contact, problem = run._contact, run._problem
            snapshots, accepts = [], []
            evaluate_accepted, accept_iterate, acceptance = (
                problem.evaluate_accepted,
                contact.accept_iterate,
                iteration.acceptance,
            )

            def recorded(step, evaluate_accepted=evaluate_accepted, snapshots=snapshots, contact=contact, **kwargs):
                result = evaluate_accepted(step, **kwargs)
                records = contact.pool.records
                count = int(records.count.numpy()[0])
                snapshots.append(records.factor_weights.numpy()[: 3 * count].reshape(-1, 3).astype(np.float64).copy())
                return result

            def counted(accept_iterate=accept_iterate, accepts=accepts):
                accepts.append(1)
                accept_iterate()

            def first_only(*args, acceptance=acceptance, accepts=accepts, **kwargs):
                passes, *rest = acceptance(*args, **kwargs)
                return (passes and not accepts, *rest)

            with (
                patch.object(problem, "evaluate_accepted", side_effect=recorded),
                patch.object(contact, "accept_iterate", side_effect=counted),
                patch.object(iteration, "acceptance", side_effect=first_only),
            ):
                run.step(state, state, run.create_control(), dt=dt)
            stats = run.last_stats
            test.assertFalse(stats.rolled_back, f"{stats.status}: {stats.failure_reason}")
            test.assertEqual(len(accepts), 1)
            # The prediction, the accepted iterate, then the final validation of that iterate.
            test.assertEqual(len(snapshots), 3)
            _predicted, loop, final = snapshots
            loaded = loop[:, 0] > 0
            # Reversed samples on the flat face: the curvature along the slip equals the one across it.
            test.assertGreater(np.count_nonzero(loaded & (loop[:, 1] == loop[:, 2])), 10)
            np.testing.assert_array_equal(final, loop)


def sliding_box(device, speed=0.05, dt=1.0 / 240.0):
    """A finely sampled 10 cm rigid box on a free joint (more samples than one contact batch), settled on a static
    ground box, then sliding at ``speed`` along x, mu = 0.5: friction stops it within a few steps, its slip flipping
    across the stick zone. CUDA FP32 with graphs and no particles, so an accepted trial's evaluation is reused as the
    next iterate's."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_shape_box(-1, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), hx=1.0, hy=1.0, hz=0.05)
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.05 - 1e-4), wp.quat_identity()), mass=1.0)
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model,
        precision="fp32",
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        use_cuda_graph=True,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        friction_velocity_scale=0.01,
        box_sample_spacing=0.002,
        newton_max_iterations=30,
    )
    state = run.create_state(dt=dt)
    for _ in range(5):
        run.step(state, state, run.create_control(), dt=dt)
    velocity = state.joint_qd.numpy()
    velocity[:] = 0.0
    velocity[0] = speed
    state.joint_qd.assign(velocity)
    run.reset_state(state, dt=dt)
    return run, state, dt


def check_reused_trial_tangent(test, device):
    """Where an accepted trial's evaluation is reused as the next iterate's (``evaluate_newton``), its friction tangent
    compared with the iterate it was taken from, the one a fresh evaluation of the new iterate compares with: a step
    with the reuse and one forced to evaluate every iterate afresh take the same iterates, bit for bit."""
    results = []
    for fresh in (False, True):
        run, state, dt = sliding_box(device)
        contact = run._contact
        test.assertIsNotNone(contact._trial_buffers)
        evaluate_newton, evaluate_contact = contact.evaluate_newton, contact.evaluate
        calls, reused = [0], []

        def evaluate(*args, evaluate_contact=evaluate_contact, calls=calls, **kwargs):
            calls[0] += 1
            return evaluate_contact(*args, **kwargs)

        def newton_evaluation(
            token,
            trial,
            *args,
            evaluate_newton=evaluate_newton,
            contact=contact,
            calls=calls,
            reused=reused,
            fresh=fresh,
            **kwargs,
        ):
            if fresh and not trial:
                contact._trial_buffers.key = None
            before = calls[0]
            result = evaluate_newton(token, trial, *args, **kwargs)
            if not trial:
                records = contact.pool.records
                weights = records.factor_weights.numpy()[: 3 * int(records.count.numpy()[0])].reshape(-1, 3)
                loaded = weights[:, 0] > 0
                # Loaded records whose curvature along the slip equals the one across it (reversed, flat ground).
                reversed_records = int(
                    np.count_nonzero(loaded & (weights[:, 1] == weights[:, 2]) & (weights[:, 1] > 0))
                )
                reused.append((calls[0] == before, reversed_records))
            return result

        rows = []
        with (
            unittest.mock.patch.object(contact, "evaluate", side_effect=evaluate),
            unittest.mock.patch.object(contact, "evaluate_newton", side_effect=newton_evaluation),
        ):
            for _ in range(3):
                run.step(state, state, run.create_control(), dt=dt)
                stats = run.last_stats
                rows.append((stats.status.value, stats.nonlinear_iterations))
        results.append((rows, state.body_q.numpy().copy(), state.body_qd.numpy().copy(), reused))
    (rows, q, qd, reused), (fresh_rows, fresh_q, fresh_qd, fresh_reused) = results
    test.assertTrue(all(status == "success" for status, _ in rows), rows)
    test.assertTrue(any(hit for hit, _ in reused), reused)
    test.assertFalse(any(hit for hit, _ in fresh_reused), fresh_reused)
    # A reused evaluation carried reversed slips (the path the reuse must get right).
    test.assertTrue(any(hit and count > 0 for hit, count in reused), reused)
    test.assertEqual(rows, fresh_rows)
    np.testing.assert_array_equal(q, fresh_q)
    np.testing.assert_array_equal(qd, fresh_qd)
    # The box slid and slowed (0.05 m/s at the start).
    test.assertGreater(float(q[0, 0]), 1e-4)
    test.assertLess(abs(float(qd[0, 0])), 0.02)


@unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
class TestMonolithicContactFrictionReversalCUDA(unittest.TestCase):
    def test_reused_trial_tangent(self):
        check_reused_trial_tangent(self, "cuda:0")


def pressed_sheets(device, precision, *, mu=0.5, stiffness=1e10, press=10.0, speed=0.5):
    """Two one-triangle sheets, the lower fixed, the upper pressed by ``press`` newtons onto it and settled, then
    sliding at ``speed`` along x: the friction load can stop it within one step (point-cloud cloth contact)."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    shells = []
    for sheet, z in enumerate((0.0, 0.03 - 2e-4)):
        first, face = builder.particle_count, builder.tri_count
        for x, y in ((0, 0), (0.03, 0), (0, 0.03)):
            builder.add_particle(wp.vec3(x, y, z), wp.vec3(0), 0 if sheet == 0 else 0.00015)
        builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0)
        shells.append(
            SolverMonolithic.ClothInput(
                triangle_ids=(face,), bending=(0.01, 0.01), thickness=0.01, surface_density=1, friction_coefficient=mu
            )
        )
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        cloth_inputs=shells,
        cloth_contact={"radius": 0.02, "normal_stiffness": stiffness, "candidate_capacity": 64},
        friction_velocity_scale=0.1,
        friction_coefficient=mu,
        precision=precision,
        newton_max_iterations=40,
    )
    state = solver.create_state(dt=0.001)
    force = np.zeros((6, 3))
    force[3:6, 2] = -press / 3
    control = solver.create_control()
    for _ in range(10):
        state.particle_f.assign(force)
        solver.step(state, state, control, dt=0.001)
        state.particle_qd.zero_()
        solver.reset_state(state, dt=0.001)
    velocity = state.particle_qd.numpy()
    velocity[3:6, 0] = speed
    state.particle_qd.assign(velocity)
    solver.reset_state(state, dt=0.001)
    state.particle_f.assign(force)
    return solver, state, control


def test_pressed_sheets_stick_in_few_iterations(test, device):
    """Two pressed cloth sheets (point-cloud contact), the upper sliding at 0.5 m/s with mu = 0.5: the friction load
    stops it within the first step, which converges in at most 8 iterations in both precisions (18 in FP64 and 10
    in FP32 before). The friction force on the upper sheet opposes its motion, and it nearly stops."""
    for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
        with test.subTest(precision=precision.value):
            solver, state, control = pressed_sheets(device, precision)
            solver.step(state, state, control, dt=0.001)
            stats = solver.last_stats
            test.assertEqual(stats.status, SolverMonolithic.Status.SUCCESS, stats.status.value)
            test.assertLessEqual(stats.nonlinear_iterations, 8)
            force = solver.get_contact_forces(state).particle_force.astype(np.float64)
            test.assertLess(force[3:6, 0].sum(), 0.0)
            test.assertLess(np.abs(state.particle_qd.numpy()[3:6, 0]).max(), 0.05)


def test_cloth_rejected_trial_keeps_the_history(test, device):
    """The point-cloud cloth contact records the iterate's steps only for an iterate evaluation; a trial leaves both
    histories, accepting shifts the iterate's steps into the previous ones, and the publication and the step start
    clear them."""
    solver, state, control = pressed_sheets(device, SolverMonolithic.Precision.FP64)
    solver.step(state, state, control, dt=0.001)
    contact = solver._cloth_contact
    test.assertEqual(np.abs(contact.iterate_steps.numpy()).max(), 0.0)
    test.assertEqual(np.abs(contact.previous_steps.numpy()).max(), 0.0)
    displacement = solver._displacement(state)
    contact.evaluate(displacement, 0.001, build_tangent=True)
    iterate, previous = contact.iterate_steps.numpy().copy(), contact.previous_steps.numpy().copy()
    test.assertGreater(np.abs(iterate).max(), 0.0)
    steps = wp.array(iterate * 3.0, dtype=contact.iterate_steps.dtype, device=contact.device)
    contact.evaluate(steps, 0.001, build_tangent=False)
    np.testing.assert_array_equal(contact.iterate_steps.numpy(), iterate)
    np.testing.assert_array_equal(contact.previous_steps.numpy(), previous)
    contact.accept_iterate()
    np.testing.assert_array_equal(contact.previous_steps.numpy(), iterate)
    contact.reset_step_history()
    test.assertEqual(np.abs(contact.iterate_steps.numpy()).max(), 0.0)
    test.assertEqual(np.abs(contact.previous_steps.numpy()).max(), 0.0)


class TestMonolithicContactFrictionReversal(unittest.TestCase):
    pass


for _test in (
    test_soft_cube_friction_onset_converges,
    test_rejected_trial_keeps_the_slip_history,
    test_reversed_slip_changes_only_the_tangent,
    test_final_validation_reproduces_the_loop_tangent,
    test_pressed_sheets_stick_in_few_iterations,
    test_cloth_rejected_trial_keeps_the_history,
):
    add_function_test(TestMonolithicContactFrictionReversal, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
