# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Restart of a step from its start x_n when the inertial predictor x_n + h v_n cannot be evaluated.

Every step's first Newton iterate is the inertial prediction. Two failures there restart the step,
once, from its zero step (free coordinates at x_n with zero increments, prescribed cable coordinates on
their targets): the prediction leaving the local domain of a joint, rotation or cable path
(``"domain"``), and the shape-contact geometry guard (codes 2 and 5) rejecting the prediction's first
evaluation (``"contact_geometry"``). Every other failure keeps its status.

The impact scene: a soft 40 mm cube (6x6x6 cells, E = 10 kPa, nu = 0.3) reaches a static plate at
1.28 m/s with dt = 1 ms. The plate is a 200 mm square box, 1.2 mm thick, whose top face is the plane
z = 0; the cube starts 0.8 mm above it. The first step's prediction puts the cube's bottom face 0.48 mm
below the top face, short of the plate's mid-plane at 0.6 mm; the step converges with the bottom face
within 0.05 mm of the top face and its published state passes the step-start alignment check. In the
next step the prediction pushes the bottom face 0.71 to 0.85 mm below the top face, past the mid-plane.
There the plate's nearest face is its back face, which faces the way the cube's bottom face does (unit
dot product of the sample normal and the plate's distance gradient: 0.9999 to 1), so the ``guard``
policy rejects all 216 bottom-face samples as a crossing. A Newton solve started from the step start
converges with the bottom face 0.15 to 0.25 mm below the top face, and the step after it needs no
restart.

The crossing is clear: the guard rejected it when any positive dot product counted, and it rejects it
now that the unit dot product must exceed ``GUARD_ALIGNMENT`` = 0.55 (S-006). The prediction also holds
samples on the lowest side-face triangles, just below the top face, whose outward normals point slightly
up (unit dot product below 0.03, P9e-GND-01); the scene does not rely on them.
"""

import itertools
import unittest
import warnings
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact import ContactStatus, _failure
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.examples.softbody.monolithic_soft_cube import generate_cube
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import cable_contact_solver, cloth_and_cable_solver, strands
from newton.tests.test_monolithic_material_state import scene as material_scene
from newton.tests.test_monolithic_rigid_dynamics import rigid_scene, rigid_solver
from newton.tests.test_monolithic_solver_coupled import scene, snapshot, solver
from newton.tests.unittest_utils import add_function_test, get_test_devices

DT = 1e-3
EDGE = 0.04
RADIUS = 2e-4
DENSITY = 1000.0  # monolithic_soft_ball.DENSITY, the cube's consistent-mass rest density [kg/m^3]
# The cube's rigid, uniform state one step before first contact: the impact speed of the P9e B1-E1 probe,
# from a height whose first prediction stops short of the plate's mid-plane.
BOTTOM_Z = 8.0e-4
SPEED = 1.2753
# The plate: a static box whose top face is the plane z = 0. Its half thickness lies above the depth of the
# bottom-face samples in the first step's prediction (0.48 mm) and in the published states (0.28 mm at most
# in the three steps the tests take, 0.58 mm at most over the whole impact) and below their depth in the
# second step's prediction (0.71 to 0.85 mm). That prediction stays inside the band (half thickness,
# thickness + RADIUS) where the back face is nearest and the gap negative.
PLATE_HALF_THICKNESS = 6.0e-4
PLATE_HALF_WIDTH = 0.1
#: The guard's threshold on the unit dot product, stated here independently of the solver.
GUARD_ALIGNMENT = 0.55
PRECISIONS = ("fp64", "fp32")
CABLE_DT = 0.01


@wp.kernel
def _report_sample(flags: wp.array[int], key: int, status: int):
    """Report one more contact sample of the current evaluation through the production failure path."""
    _failure(flags, key, status)


def add_plate(builder):
    """Add the static plate under the impact cube; its top face is the plane z = 0."""
    return builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(0.0, 0.0, -PLATE_HALF_THICKNESS), wp.quat_identity()),
        hx=PLATE_HALF_WIDTH,
        hy=PLATE_HALF_WIDTH,
        hz=PLATE_HALF_THICKNESS,
        cfg=builder.ShapeConfig(density=0.0, margin=0.0),
    )


def plate_distance(point):
    """Return the plate's signed distance [m] and unit distance gradient at a point over or under its interior.

    Away from the rim the nearest face is the top face above the mid-plane z = -h and the back face below
    it: d = |z + h| - h with gradient (0, 0, sign(z + h)), h the half thickness. A point closer to the rim
    than h, where a side face could be nearest, is refused.
    """
    point = np.asarray(point, dtype=np.float64)
    if np.abs(point[:2]).max() > PLATE_HALF_WIDTH - PLATE_HALF_THICKNESS:
        raise AssertionError(f"Expected a point over the plate's interior, got {point}")
    offset = point[2] + PLATE_HALF_THICKNESS
    return abs(offset) - PLATE_HALF_THICKNESS, np.asarray([0.0, 0.0, 1.0 if offset >= 0.0 else -1.0])


def impact_solver(device, precision, *, graph=False, **options):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    add_plate(builder)
    # cube_r2: 6x6x6 cells, 6 tets per cell, centered at the origin (density and Lame constants on the mesh).
    builder.add_soft_mesh(
        pos=wp.vec3(0.0, 0.0, BOTTOM_Z + 0.5 * EDGE),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, 0.0, -SPEED),
        mesh=generate_cube(2),
        particle_radius=RADIUS,
        add_surface_mesh_edges=False,
    )
    model = builder.finalize(device=device)
    settings = {
        "contact_stiffness": 1e7,
        "friction_coefficient": 0.5,
        "friction_velocity_scale": 0.01,
        "normal_smoothing": 1e-4,
        "material_model": "smith_log_stabilized",
        "mass_mode": "consistent",
        "min_det_f_guard": 0.2,
        "newton_max_iterations": 20,
        "line_search_max_iterations": 8,
        "linear_max_iterations": 300,
        "publish_policy": "current_iterate",
    }
    settings.update(options)
    run = SolverMonolithic(
        model,
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        use_cuda_graph=graph,
        tet_rest_density=wp.full(model.tet_count, DENSITY, dtype=float, device=model.device),
        **settings,
    )
    return model, run


def stacked_impact_solver(device, precision, *, graph=False):
    """The impact cube with a second cube_r2 0.3 mm above it (inside the 0.5 mm tet contact thickness, so the
    tet-tet contact carries load from the start), both falling at the impact speed, with tet contact on (P9e)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    add_plate(builder)
    for z in (BOTTOM_Z + 0.5 * EDGE, BOTTOM_Z + 1.5 * EDGE + 3.0e-4):
        builder.add_soft_mesh(
            pos=wp.vec3(0.0, 0.0, z),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, -SPEED),
            mesh=generate_cube(2),
            particle_radius=RADIUS,
            add_surface_mesh_edges=False,
        )
    model = builder.finalize(device=device)
    with warnings.catch_warnings():
        # The pre-compressed tet contact samples warn at construction and create_state.
        warnings.simplefilter("ignore", RuntimeWarning)
        run = SolverMonolithic(
            model,
            precision=SolverMonolithic.Precision(precision),
            pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
            use_cuda_graph=graph,
            tet_rest_density=wp.full(model.tet_count, DENSITY, dtype=float, device=model.device),
            contact_stiffness=1e7,
            friction_coefficient=0.5,
            friction_velocity_scale=0.01,
            normal_smoothing=1e-4,
            material_model="smith_log_stabilized",
            mass_mode="consistent",
            min_det_f_guard=0.2,
            newton_max_iterations=20,
            line_search_max_iterations=8,
            linear_max_iterations=300,
            publish_policy="current_iterate",
            tet_contact={"normal_stiffness": 6.0e6, "thickness": 5.0e-4},
        )
        state = run.create_state(dt=DT)
    return model, run, state


def impact_configurations(device):
    """FP64 and FP32 on every device, and both again with CUDA graphs on CUDA."""
    return [(precision, graph) for graph in ((False, True) if device.is_cuda else (False,)) for precision in PRECISIONS]


def back_facing_samples(model, x):
    """Return the (face, slot) surface quadrature samples (2/3, 1/6, 1/6) that cross the plate: penetrating
    samples whose unit outward normal and the plate's unit distance gradient have a dot product above
    ``GUARD_ALIGNMENT``.

    This is the ``guard`` alignment predicate for the plate with zero margin: gap < 0 and
    soft_normal . grad(d) > GUARD_ALIGNMENT |grad(d)|, with d and grad(d) from ``plate_distance``. A sample of
    the cube's bottom face meets it once it has passed the plate's mid-plane. Normals are oriented outward
    from the body centroid.
    """
    tri = model.tri_indices.numpy()
    if len(tri) != 432:
        raise AssertionError(f"Expected the 432 cube_r2 surface triangles, got {len(tri)}")
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(axis=0)
    samples = set()
    for face, ids in enumerate(tri):
        v = x[ids]
        n = np.cross(v[1] - v[0], v[2] - v[0])
        if np.dot(n, v.mean(axis=0) - center) < 0.0:
            n = -n
        n /= np.linalg.norm(n)
        for slot in range(3):
            w = np.full(3, 1.0 / 6.0)
            w[slot] = 2.0 / 3.0
            distance, gradient = plate_distance(w @ v)
            if distance - RADIUS < 0.0 and np.dot(n, gradient) > GUARD_ALIGNMENT:
                samples.add((face, slot))
    return samples


def back_facing_penetrations(model, x):
    return len(back_facing_samples(model, x))


def first_contact_step(test, model, run):
    """Take the first contact step and check that the next prediction holds samples that cross the plate."""
    state, control = run.create_state(dt=DT), run.create_control()
    run.step(state, state, control, dt=DT)
    stats = run.last_stats
    test.assertEqual(stats.status, SolverMonolithic.Status.SUCCESS, stats.failure_reason)
    x = state.particle_q.numpy().astype(np.float64)
    v = state.particle_qd.numpy().astype(np.float64)
    test.assertLess(x[:, 2].min(), 0.0, "the first step must already be in contact")
    test.assertEqual(back_facing_penetrations(model, x), 0, "step-start state must pass the alignment check")
    # Precondition: the inertial prediction of the next step holds penetrating samples past the mid-plane.
    test.assertGreater(back_facing_penetrations(model, x + DT * v), 0, "the case no longer reaches the guard")
    return state, control, stats


def assert_zero_step_rates(test, x, v, xn, h, precision, message):
    """Published rates of a restarted step are its step displacement over h, v = (x - x_n) / h."""
    x, v, xn = (np.asarray(a, dtype=np.float64) for a in (x, v, xn))
    eps = np.finfo(np.float64 if precision == "fp64" else np.float32).eps
    # x and x_n are rounded positions; their difference carries a few ulps of |x|.
    tolerance = 4 * eps * max(1.0, float(np.abs(x).max()))
    np.testing.assert_allclose(v * h, x - xn, rtol=0, atol=tolerance, err_msg=message)


def test_impact_predictor_restarts_from_step_start(test, device):
    """A contact-geometry failure at the predictor restarts once from x_n and publishes a guard-clean state."""
    for precision, graph in impact_configurations(device):
        with test.subTest(precision=precision, graph=graph):
            model, run = impact_solver(device, precision, graph=graph)
            state, control, first = first_contact_step(test, model, run)
            xn = state.particle_q.numpy().copy()
            run.step(state, state, control, dt=DT)
            stats = run.last_stats
            test.assertFalse(stats.rolled_back, f"{stats.status}: {stats.failure_reason}")
            test.assertEqual(stats.status, SolverMonolithic.Status.SUCCESS, stats.failure_reason)
            x = state.particle_q.numpy().astype(np.float64)
            test.assertEqual(back_facing_penetrations(model, x), 0, "published state violates the alignment check")
            test.assertEqual(first.predictor_fallbacks, 0)
            test.assertEqual(stats.predictor_fallbacks, 1)
            record = stats.variational["predictor_fallback"]
            test.assertEqual(record["trigger"], "contact_geometry")
            test.assertTrue(record["reason"].startswith("Invalid contact geometry: [2, "), record["reason"])
            test.assertNotIn("-1", record["reason"])
            test.assertGreater(stats.nonlinear_iterations, 0)
            test.assertGreater(sum(bool(t.get("accepted")) for t in stats.variational["trials"]), 0)
            assert_zero_step_rates(
                test, state.particle_q.numpy(), state.particle_qd.numpy(), xn, DT, precision, "particle rates"
            )
            # The next step starts from the published state; its prediction no longer needs the restart.
            run.step(state, state, control, dt=DT)
            test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
            if graph:
                segments = run._graphs.summary()["segments"].values()
                test.assertGreater(sum(segment["replays"] for segment in segments), 0)


def test_contact_geometry_and_domain_restarts_publish_the_same_step(test, device):
    """The geometry restart leaves nothing of the failed predictor evaluation: it publishes, bit for bit, the step
    of a restart forced at the predictor's domain check, before any contact evaluation."""
    for precision, graph in impact_configurations(device):
        with test.subTest(precision=precision, graph=graph):
            published = {}
            for trigger in ("contact_geometry", "domain"):
                model, run = impact_solver(device, precision, graph=graph)
                state, control, _ = first_contact_step(test, model, run)
                if trigger == "domain":
                    original, calls = run._domain, []

                    def first_outside(candidate, original=original, calls=calls):
                        calls.append(candidate)
                        return False if len(calls) == 1 else original(candidate)

                    with patch.object(run, "_domain", side_effect=first_outside):
                        run.step(state, state, control, dt=DT)
                else:
                    run.step(state, state, control, dt=DT)
                stats = run.last_stats
                test.assertFalse(stats.rolled_back, f"{trigger}: {stats.status}: {stats.failure_reason}")
                test.assertEqual(stats.predictor_fallbacks, 1)
                test.assertEqual(stats.variational["predictor_fallback"]["trigger"], trigger)
                published[trigger] = (snapshot(state), stats.nonlinear_iterations, stats.line_search_iterations)
            geometry, domain = published["contact_geometry"], published["domain"]
            test.assertEqual(geometry[1:], domain[1:])
            test.assertEqual(geometry[0].keys(), domain[0].keys())
            for name, value in domain[0].items():
                np.testing.assert_array_equal(geometry[0][name], value, err_msg=name)


def _velocity(run, state, scale):
    """Give the tet and the joints a velocity, so the prediction differs from the step start."""
    qd = state.joint_qd.numpy()
    qd[:] = [0.3 * scale, -0.02 * scale]
    v = state.particle_qd.numpy()
    v[:] = np.asarray([0.01, -0.02, -0.05]) * scale
    state.joint_qd.assign(qd)
    state.particle_qd.assign(v)
    run.reset_state(state, dt=DT)


def test_domain_restart_resets_every_owner(test, device):
    """A predictor outside the local domain restarts every owner, not only the joints (ARCH-02)."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            model = scene(device)
            run = solver(model, precision=precision)
            test.assertEqual(run._rigid.count + run._floating.count, 0)
            state, control = run.create_state(dt=DT), model.control()
            _velocity(run, state, 1.0)
            vn = state.particle_qd.numpy().astype(np.float64)
            test.assertGreater(np.abs(DT * vn[run._tet.ids.numpy()]).max(), 0, "the prediction must move the tet")
            xn, qn = state.particle_q.numpy().copy(), state.joint_q.numpy().copy()
            original, calls, starts = run._domain, [], []

            def first_outside(candidate, original=original, calls=calls):
                calls.append(candidate)
                return False if len(calls) == 1 else original(candidate)

            # The final candidate's domain is checked on the device and judged with the publication's checks.
            check_domain, final_checks = run._problem.check_domain, []

            def counted_check(*args, check_domain=check_domain, final_checks=final_checks, **kwargs):
                final_checks.append(args)
                return check_domain(*args, **kwargs)

            iterate = run._iterate_articulation

            def record_start(dt, run=run, iterate=iterate, starts=starts):
                accepted = run._accepted
                starts.append(
                    {
                        "x": accepted.particle_q.numpy().copy(),
                        "v": accepted.particle_qd.numpy().copy(),
                        "q": accepted.joint_q.numpy().copy(),
                        "qd": accepted.joint_qd.numpy().copy(),
                        "steps": [a.numpy().copy() for a in run._steps[id(accepted)]],
                    }
                )
                return iterate(dt)

            with (
                patch.object(run, "_domain", side_effect=first_outside),
                patch.object(run._problem, "check_domain", side_effect=counted_check),
                patch.object(run, "_iterate_articulation", side_effect=record_start),
            ):
                run.step(state, state, control, dt=DT)
            start = starts[0]
            np.testing.assert_array_equal(start["steps"][0], 0, err_msg="particle displacement x - x_n")
            np.testing.assert_array_equal(start["x"], xn)
            np.testing.assert_array_equal(start["q"], qn)
            for index, increment in enumerate(start["steps"]):
                if index in (4, 6):
                    np.testing.assert_array_equal(increment.reshape(-1, 4), np.tile([0, 0, 0, 1], (len(increment), 1)))
                else:
                    np.testing.assert_array_equal(increment, 0, err_msg=f"increment {index}")
            np.testing.assert_array_equal(start["v"], 0)
            np.testing.assert_array_equal(start["qd"], 0)
            stats = run.last_stats
            test.assertTrue(stats.converged, stats.failure_reason)
            # Only the step start went through _domain; the restarted step still checked its final candidate.
            test.assertEqual(len(calls), 1)
            test.assertGreater(len(final_checks), 0)
            test.assertEqual(stats.predictor_fallbacks, 1)
            test.assertEqual(stats.variational["predictor_fallback"]["trigger"], "domain")
            assert_zero_step_rates(
                test, state.particle_q.numpy(), state.particle_qd.numpy(), xn, DT, precision, "particle rates"
            )
            assert_zero_step_rates(
                test, state.joint_q.numpy(), state.joint_qd.numpy(), qn, DT, precision, "joint rates"
            )


def _trunk_rigid_restart(run):
    """The rigid/floating-root branch of the trunk step: whole step start and every increment, rates kept."""
    original = run._domain
    calls = []

    def restart(candidate):
        calls.append(candidate)
        result = original(candidate)
        if len(calls) == 1:
            run._accepted.assign(run._original)
            for target, source in zip(run._steps[id(run._accepted)], run._steps[id(run._original)], strict=True):
                wp.copy(target, source)
            return True
        return result

    return restart


def test_rigid_domain_restart_keeps_its_step(test, device):
    """With rigid actors the domain restart publishes the step of the existing whole-step-start restart and
    counts it."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            published = {}
            for name in ("restart", "reference"):
                model = rigid_scene(device)
                run = rigid_solver(model, precision=precision)
                test.assertGreater(run._rigid.count, 0)
                state, control = run.create_state(dt=DT), model.control()
                run.step(state, state, control, dt=DT)
                test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
                if name == "restart":
                    original, calls = run._domain, []

                    def first_outside(candidate, original=original, calls=calls):
                        calls.append(candidate)
                        return False if len(calls) == 1 else original(candidate)

                    side_effect = first_outside
                else:
                    side_effect = _trunk_rigid_restart(run)
                with patch.object(run, "_domain", side_effect=side_effect):
                    run.step(state, state, control, dt=DT)
                stats = run.last_stats
                test.assertTrue(stats.converged, stats.failure_reason)
                test.assertGreater(sum(bool(t.get("accepted")) for t in stats.variational["trials"]), 0)
                published[name] = (snapshot(state), stats)
            for key, value in published["reference"][0].items():
                np.testing.assert_array_equal(published["restart"][0][key], value, err_msg=key)
            test.assertEqual(published["restart"][1].predictor_fallbacks, 1)
            test.assertEqual(published["restart"][1].variational["predictor_fallback"]["trigger"], "domain")
            test.assertEqual(published["reference"][1].predictor_fallbacks, 0)
            test.assertNotIn("predictor_fallback", published["reference"][1].variational)


def test_failed_restart_is_not_retried(test, device):
    """A restart whose step-start evaluation fails again rolls back with the second reason, after one restart."""
    for precision, graph in impact_configurations(device):
        with test.subTest(precision=precision, graph=graph):
            model, run = impact_solver(device, precision, graph=graph)
            state, control, _ = first_contact_step(test, model, run)
            before = snapshot(state)
            batch = run._contact._batch
            evaluate, calls = batch.evaluate, []

            def invalid_at_step_start(*args, evaluate=evaluate, calls=calls, batch=batch, **kwargs):
                evaluate(*args, **kwargs)
                if calls:
                    # The restarted evaluation at x_n reports the geometry guard as well.
                    wp.launch(
                        _report_sample, 1, [batch.flags, 7, int(ContactStatus.INVALID_GEOMETRY)], device=batch.device
                    )
                calls.append(batch.flags.numpy().tolist())

            with patch.object(batch, "evaluate", side_effect=invalid_at_step_start):
                run.step(state, state, control, dt=DT)
            stats = run.last_stats
            test.assertTrue(stats.rolled_back)
            test.assertEqual(stats.status, SolverMonolithic.Status.NONFINITE)
            test.assertEqual(len(calls), 2, "evaluate the predictor and the step start once each")
            test.assertEqual(calls[1][:2], [int(ContactStatus.INVALID_GEOMETRY), 7])
            test.assertEqual(stats.failure_reason, f"Invalid contact geometry: {calls[1]}")
            test.assertEqual(stats.predictor_fallbacks, 1)
            record = stats.variational["predictor_fallback"]
            test.assertEqual(record["trigger"], "contact_geometry")
            test.assertEqual(record["reason"], f"Invalid contact geometry: {calls[0]}")
            test.assertEqual(calls[0][0], int(ContactStatus.INVALID_GEOMETRY))
            for name, value in before.items():
                np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)
    for precision in PRECISIONS:
        with test.subTest(case="domain-then-geometry", precision=precision):
            # A domain restart has used the step's restart; a geometry failure at its restart point ends the
            # step with that failure (not with a second restart).
            model, run = impact_solver(device, precision)
            state, control, _ = first_contact_step(test, model, run)
            before = snapshot(state)
            batch = run._contact._batch
            evaluate, calls = batch.evaluate, []

            def invalid_at_restart(*args, evaluate=evaluate, calls=calls, batch=batch, **kwargs):
                evaluate(*args, **kwargs)
                wp.launch(_report_sample, 1, [batch.flags, 7, int(ContactStatus.INVALID_GEOMETRY)], device=batch.device)
                calls.append(batch.flags.numpy().tolist())

            original, domain_calls = run._domain, []

            def first_outside(candidate, original=original, domain_calls=domain_calls):
                domain_calls.append(candidate)
                return False if len(domain_calls) == 1 else original(candidate)

            with (
                patch.object(batch, "evaluate", side_effect=invalid_at_restart),
                patch.object(run, "_domain", side_effect=first_outside),
            ):
                run.step(state, state, control, dt=DT)
            stats = run.last_stats
            test.assertTrue(stats.rolled_back)
            test.assertEqual(stats.status, SolverMonolithic.Status.NONFINITE)
            test.assertEqual(len(calls), 1)
            test.assertEqual(stats.failure_reason, f"Invalid contact geometry: {calls[0]}")
            test.assertEqual(stats.predictor_fallbacks, 1)
            test.assertEqual(stats.variational["predictor_fallback"]["trigger"], "domain")
            for name, value in before.items():
                np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)


def test_restart_without_accepted_trial_rolls_back(test, device):
    """A restarted step that stops without accepting a trial is not published, under any publication policy.

    Publishing its unmoved restart point would discard the step-start momentum without the force that removes
    it (user decision 2026-11-25): the step rolls back with its own stop status. Where the policy would have
    published the stop (``current_iterate``), the reason also names the restart and its first failure, both
    for a stop raised by the iteration and for one returned at the iteration budget. Under ``strict`` and
    ``last_accepted`` the step fails with that stop's own status and reason, which do not mention the restart
    (a stop returned at the iteration budget has no reason, as on the trunk). A restart point that already
    satisfies every row is a converged step and is published (user decision 2026-11-26).
    """

    def reject_every_trial(run):
        return patch.object(run._problem, "evaluate_trial", return_value=None)

    def first_outside(run):
        original, calls = run._domain, []

        def domain(candidate):
            calls.append(candidate)
            return False if len(calls) == 1 else original(candidate)

        return patch.object(run, "_domain", side_effect=domain)

    def assert_refused(stats, before, state, trigger, status):
        test.assertTrue(stats.rolled_back, f"published: {stats.status}: {stats.failure_reason}")
        test.assertEqual(stats.status, status, stats.failure_reason)
        test.assertEqual(stats.predictor_fallbacks, 1)
        record = stats.variational["predictor_fallback"]
        test.assertEqual(record["trigger"], trigger)
        # The reason names the restart, its first failure and the stop.
        for part in (trigger, record["reason"], "No direction/trial passed unchanged physical gates"):
            test.assertIn(part, stats.failure_reason)
        test.assertEqual(sum(bool(t.get("accepted")) for t in stats.variational["trials"]), 0)
        for name, value in before.items():
            np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)

    for precision, graph in impact_configurations(device):
        with test.subTest(scene="impact", precision=precision, graph=graph):
            # current_iterate would publish a stop without an accepted trial if the step had not restarted.
            model, run = impact_solver(device, precision, graph=graph)
            state, control, _ = first_contact_step(test, model, run)
            before = snapshot(state)
            with reject_every_trial(run):
                run.step(state, state, control, dt=DT)
            assert_refused(
                run.last_stats, before, state, "contact_geometry", SolverMonolithic.Status.REGULARIZATION_EXHAUSTED
            )
    for precision in PRECISIONS:
        with test.subTest(scene="impact-budget", precision=precision):
            # The iteration budget ends at the restart point: NONLINEAR_MAX_ITERATIONS is returned, not raised.
            model, run = impact_solver(device, precision)
            state, control, _ = first_contact_step(test, model, run)
            before = snapshot(state)
            with patch.object(run, "newton_max_iterations", 0):
                run.step(state, state, control, dt=DT)
            stats = run.last_stats
            test.assertTrue(stats.rolled_back, f"published: {stats.status}: {stats.failure_reason}")
            test.assertEqual(stats.status, SolverMonolithic.Status.NONLINEAR_MAX_ITERATIONS)
            test.assertEqual(stats.nonlinear_iterations, 0)
            test.assertEqual(stats.predictor_fallbacks, 1)
            record = stats.variational["predictor_fallback"]
            test.assertEqual(record["trigger"], "contact_geometry")
            test.assertIsNotNone(stats.failure_reason)
            for part in ("contact_geometry", record["reason"], "stopped with"):
                test.assertIn(part, stats.failure_reason)
            for name, value in before.items():
                np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)
        for policy in ("strict", "last_accepted"):
            for stop in ("budget", "rejected-trials"):
                with test.subTest(scene="impact", policy=policy, stop=stop, precision=precision):
                    # These policies would not publish the stop anyway: it fails with its own status and
                    # reason, which do not mention the restart.
                    model, run = impact_solver(device, precision, publish_policy=policy)
                    state, control, _ = first_contact_step(test, model, run)
                    before = snapshot(state)
                    with ExitStack() as stack:
                        if stop == "budget":
                            stack.enter_context(patch.object(run, "newton_max_iterations", 0))
                        else:
                            stack.enter_context(reject_every_trial(run))
                        run.step(state, state, control, dt=DT)
                    stats = run.last_stats
                    test.assertTrue(stats.rolled_back, f"published: {stats.status}: {stats.failure_reason}")
                    expected = (
                        SolverMonolithic.Status.NONLINEAR_MAX_ITERATIONS
                        if stop == "budget"
                        else SolverMonolithic.Status.REGULARIZATION_EXHAUSTED
                    )
                    test.assertEqual(stats.status, expected, stats.failure_reason)
                    test.assertEqual(stats.predictor_fallbacks, 1)
                    test.assertEqual(stats.variational["predictor_fallback"]["trigger"], "contact_geometry")
                    test.assertNotIn("Restarted step", stats.failure_reason or "")
                    if stop == "budget":
                        test.assertIsNone(stats.failure_reason)
                    else:
                        test.assertEqual(stats.failure_reason, "No direction/trial passed unchanged physical gates")
                    for name, value in before.items():
                        np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)
        with test.subTest(scene="rigid", precision=precision):
            model = rigid_scene(device)
            run = rigid_solver(model, precision=precision, publish_policy="current_iterate")
            state, control = run.create_state(dt=DT), model.control()
            run.step(state, state, control, dt=DT)
            test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
            test.assertGreater(np.abs(state.joint_qd.numpy()).max(), 0)
            before = snapshot(state)
            with reject_every_trial(run), first_outside(run):
                run.step(state, state, control, dt=DT)
            assert_refused(run.last_stats, before, state, "domain", SolverMonolithic.Status.REGULARIZATION_EXHAUSTED)
        with test.subTest(scene="cable-at-rest", precision=precision):
            # At rest the restart point already satisfies every row: a converged step without a trial, published.
            _, run = material_scene(
                cloth=False, cables=1, device=device, precision=SolverMonolithic.Precision(precision)
            )
            state, control = run.create_state(dt=CABLE_DT), run.create_control()
            xn = state.particle_q.numpy().copy()
            theta_n = state._monolithic_coupled.cable_theta.numpy().copy()
            with first_outside(run):
                run.step(state, state, control, dt=CABLE_DT)
            stats = run.last_stats
            test.assertFalse(stats.rolled_back, f"{stats.status}: {stats.failure_reason}")
            test.assertEqual(stats.status, SolverMonolithic.Status.SUCCESS)
            test.assertTrue(stats.converged)
            test.assertEqual(stats.predictor_fallbacks, 1)
            test.assertEqual(stats.variational["predictor_fallback"]["trigger"], "domain")
            test.assertEqual(stats.nonlinear_iterations, 0)
            test.assertEqual(sum(bool(t.get("accepted")) for t in stats.variational["trials"]), 0)
            # Every row lies within its tolerance at the published restart point: x = x_n, v = 0.
            test.assertLessEqual(stats.convergence_ratio, 1.0)
            np.testing.assert_array_equal(state.particle_q.numpy(), xn)
            np.testing.assert_array_equal(state._monolithic_coupled.cable_theta.numpy(), theta_n)
            assert_zero_step_rates(
                test, state.particle_q.numpy(), state.particle_qd.numpy(), xn, CABLE_DT, precision, "rates"
            )


def test_restart_refuses_concurrent_failures(test, device):
    """The geometry restart does not absorb a nonfinite value reported by the same predictor evaluation.

    The contact code is the largest sample code, so a rejected sample geometry (2) hides a nonfinite sample
    (1) of the same evaluation; and the check loop reports the contact check before the residual and energy
    finiteness checks. Either way the step must fail as it did before the restart existed, without a restart.
    Cases: a nonfinite sample in the chunk that holds the rejected samples, before the chunk merge (the
    kernel path into the reported codes); a nonfinite sample reported to the merged flags; a nonfinite
    residual row; and an energy reduction that overflows although every term is finite.
    """
    for precision, graph in impact_configurations(device):
        cases = ("nonfinite_sample", "nonfinite_residual")
        if not graph:
            # These two patch work inside the contact and summary segments; graph replay would repeat them.
            cases += ("nonfinite_sample_in_chunk", "overflowing_energy")
        for case in cases:
            with test.subTest(precision=precision, graph=graph, case=case):
                model, run = impact_solver(device, precision, graph=graph)
                state, control, _ = first_contact_step(test, model, run)
                before = snapshot(state)
                batch = run._contact._batch
                evaluate, stage, calls, injected = batch.evaluate, batch._stage, [], []
                reduction = run._problem.energy_reduction
                reduce = reduction.reduce

                def predictor_with_nonfinite(
                    *args, evaluate=evaluate, calls=calls, batch=batch, run=run, case=case, **kwargs
                ):
                    evaluate(*args, **kwargs)
                    calls.append(batch.flags.numpy().tolist())
                    if len(calls) > 1:
                        return
                    if case == "nonfinite_sample":
                        # One more sample of this evaluation reports a nonfinite value.
                        wp.launch(
                            _report_sample, 1, [batch.flags, 0, int(ContactStatus.NONFINITE)], device=batch.device
                        )
                    elif case == "nonfinite_residual":
                        residual = run._complete_r.numpy()
                        residual[0] = np.nan
                        run._complete_r.assign(residual)

                def chunk_with_nonfinite(*args, stage=stage, batch=batch, injected=injected, **kwargs):
                    stage(*args, **kwargs)
                    # The chunk that holds the rejected samples also holds a nonfinite one; the merge follows.
                    chunk = batch._flags.numpy()
                    if not kwargs["begin"] and not injected and chunk[0] == int(ContactStatus.INVALID_GEOMETRY):
                        injected.append(chunk.tolist())
                        wp.launch(
                            _report_sample, 1, [batch._flags, 0, int(ContactStatus.NONFINITE)], device=batch.device
                        )

                def overflowing_reduction(*args, reduce=reduce, reduction=reduction, injected=injected, **kwargs):
                    reduce(*args, **kwargs)
                    if not injected:
                        # Every energy term is finite; their sum overflows.
                        result = reduction.result.numpy()
                        injected.append(result.tolist())
                        result[0] = np.inf
                        reduction.result.assign(result)

                with ExitStack() as stack:
                    stack.enter_context(patch.object(batch, "evaluate", side_effect=predictor_with_nonfinite))
                    if case == "nonfinite_sample_in_chunk":
                        stack.enter_context(patch.object(batch, "_stage", side_effect=chunk_with_nonfinite))
                    if case == "overflowing_energy":
                        stack.enter_context(patch.object(reduction, "reduce", side_effect=overflowing_reduction))
                    run.step(state, state, control, dt=DT)
                stats = run.last_stats
                if case in ("nonfinite_sample_in_chunk", "overflowing_energy"):
                    test.assertEqual(len(injected), 1)
                test.assertEqual(calls[0][0], int(ContactStatus.INVALID_GEOMETRY))
                test.assertTrue(stats.rolled_back, f"restarted: {stats.status}: {stats.failure_reason}")
                test.assertEqual(stats.predictor_fallbacks, 0)
                test.assertNotIn("predictor_fallback", stats.variational)
                test.assertEqual(len(calls), 1, "the step evaluated a restart point")
                test.assertEqual(stats.status, SolverMonolithic.Status.NONFINITE)
                if case == "nonfinite_sample_in_chunk":
                    # The merged flags report the hidden nonfinite code next to the geometry code.
                    test.assertEqual(
                        calls[0][2] & (1 << int(ContactStatus.NONFINITE)), 1 << int(ContactStatus.NONFINITE)
                    )
                for name, value in before.items():
                    np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)


def test_restart_paths_agree_with_joints_and_cable_contact(test, device):
    """The geometry and the domain restart publish the same step, bit for bit, with joints and with cables.

    T2's identity in two more owner sets: an articulation with a tet against a plane on its body, and two
    pressed cables on a ground plane (shape contact and cable contact). The geometry restart runs the real
    contact evaluation of the prediction and then reports one rejected sample through the production failure
    path, so everything that evaluation wrote must not change the restarted step.
    """
    for precision in PRECISIONS:
        for name in ("joints", "cable"):
            with test.subTest(precision=precision, scene=name):
                published = {}
                for trigger in ("contact_geometry", "domain"):
                    if name == "joints":
                        model = scene(device)
                        run = solver(model, precision=precision)
                        state, control, dt = run.create_state(dt=DT), model.control(), DT
                        _velocity(run, state, 1.0)
                    else:
                        points, chains = strands()
                        run, state = cable_contact_solver(
                            points,
                            chains,
                            ground=-0.0019,
                            gravity=(0.0, 0.0, -9.81),
                            device=device,
                            precision=SolverMonolithic.Precision(precision),
                        )
                        control, dt = run.create_control(), 1e-3
                        run.step(state, state, control, dt=dt)
                        test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
                    batch = run._contact._batch
                    evaluate, calls = batch.evaluate, []

                    def rejected_prediction(*args, evaluate=evaluate, calls=calls, batch=batch, **kwargs):
                        evaluate(*args, **kwargs)
                        calls.append(1)
                        if len(calls) == 1:
                            wp.launch(
                                _report_sample,
                                1,
                                [batch.flags, 0, int(ContactStatus.INVALID_GEOMETRY)],
                                device=batch.device,
                            )

                    original, domain_calls = run._domain, []

                    def first_outside(candidate, original=original, domain_calls=domain_calls):
                        domain_calls.append(candidate)
                        return False if len(domain_calls) == 1 else original(candidate)

                    with ExitStack() as stack:
                        if trigger == "contact_geometry":
                            stack.enter_context(patch.object(batch, "evaluate", side_effect=rejected_prediction))
                        else:
                            stack.enter_context(patch.object(run, "_domain", side_effect=first_outside))
                        run.step(state, state, control, dt=dt)
                    stats = run.last_stats
                    test.assertTrue(stats.converged, f"{trigger}: {stats.status}: {stats.failure_reason}")
                    test.assertEqual(stats.predictor_fallbacks, 1)
                    test.assertEqual(stats.variational["predictor_fallback"]["trigger"], trigger)
                    test.assertGreater(sum(bool(t.get("accepted")) for t in stats.variational["trials"]), 0)
                    # Shape contact is active in the restarted step.
                    test.assertGreater(stats.variational["contact_pool"]["admitted"], 0)
                    published[trigger] = (snapshot(state), stats.nonlinear_iterations, stats.line_search_iterations)
                geometry, domain = published["contact_geometry"], published["domain"]
                test.assertEqual(geometry[1:], domain[1:])
                test.assertEqual(geometry[0].keys(), domain[0].keys())
                for key, value in domain[0].items():
                    np.testing.assert_array_equal(geometry[0][key], value, err_msg=key)


def test_restart_paths_agree_with_cable_friction(test, device):
    """With lagged cable friction on, the geometry and the domain restart publish the same step, bit for bit.

    The friction patches (load, normal, material coordinate) are frozen from the step start and rebuilt at
    every candidate refresh from it, so the restart point's refresh reproduces them exactly. The geometry path
    evaluates the prediction (an iterate, recorded for the friction tangent's reversal test) before it rejects
    it, the domain path does not; the restart starts that history over, so both publish the same step (P9f
    PR1). The upper cable starts creeping (slip below the falloff v_s dt) or sliding at five times v_s; the
    second step restarts. In the prescribed case the lower cable is fixed and its target moves 2 f along +x
    while the upper one again slides at five times v_s: the prediction's slip (-3 f) points against the
    restart point's (+2 f), so a history kept from the prediction would majorize the restart point.
    """
    cases = (("creep", 0.005), ("slide", 0.05), ("prescribed", 0.05))
    for precision, (case, speed) in itertools.product(PRECISIONS, cases):
        with test.subTest(precision=precision, case=case):
            published = {}
            for trigger in ("contact_geometry", "domain"):
                points, chains = strands()
                lower, upper = list(chains[0]), list(chains[1])
                run, state = cable_contact_solver(
                    points,
                    chains,
                    config={"self": False, "inter": True, "friction_coefficient": 0.35},
                    fixed=lower if case == "prescribed" else (),
                    ground=-0.0019,
                    gravity=(0.0, 0.0, -9.81),
                    device=device,
                    precision=SolverMonolithic.Precision(precision),
                )
                control, dt = run.create_control(), 1e-3
                velocity = state.particle_qd.numpy()
                velocity[upper, 0] = speed
                state.particle_qd.assign(velocity)
                run.reset_state(state, dt=dt)
                run.step(state, state, control, dt=dt)
                test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
                test.assertGreater(float(np.abs(run._cable_contact.lag_load.numpy()).max()), 0.0)
                if case == "prescribed":
                    velocity = state.particle_qd.numpy()
                    velocity[upper, 0] = speed
                    state.particle_qd.assign(velocity)
                    run.reset_state(state, dt=dt)
                    cable = control._monolithic_cable
                    target = cable.target_position.numpy().copy()
                    target[lower, 0] += 2e-5  # 2 f with f = v_s dt = 1e-5 m
                    cable.target_position.assign(target)
                batch = run._contact._batch
                evaluate, calls = batch.evaluate, []

                def rejected_prediction(*args, evaluate=evaluate, calls=calls, batch=batch, **kwargs):
                    evaluate(*args, **kwargs)
                    calls.append(1)
                    if len(calls) == 1:
                        wp.launch(
                            _report_sample,
                            1,
                            [batch.flags, 0, int(ContactStatus.INVALID_GEOMETRY)],
                            device=batch.device,
                        )

                original, domain_calls = run._domain, []

                def first_outside(candidate, original=original, domain_calls=domain_calls):
                    domain_calls.append(candidate)
                    return False if len(domain_calls) == 1 else original(candidate)

                with ExitStack() as stack:
                    if trigger == "contact_geometry":
                        stack.enter_context(patch.object(batch, "evaluate", side_effect=rejected_prediction))
                    else:
                        stack.enter_context(patch.object(run, "_domain", side_effect=first_outside))
                    run.step(state, state, control, dt=dt)
                stats = run.last_stats
                test.assertTrue(stats.converged, f"{trigger}: {stats.status}: {stats.failure_reason}")
                test.assertEqual(stats.predictor_fallbacks, 1)
                test.assertEqual(stats.variational["predictor_fallback"]["trigger"], trigger)
                test.assertGreater(float(np.abs(run._cable_contact.lag_load.numpy()).max()), 0.0)
                published[trigger] = (snapshot(state), stats.nonlinear_iterations, stats.line_search_iterations)
            geometry, domain = published["contact_geometry"], published["domain"]
            test.assertEqual(geometry[1:], domain[1:])
            test.assertEqual(geometry[0].keys(), domain[0].keys())
            for key, value in domain[0].items():
                np.testing.assert_array_equal(geometry[0][key], value, err_msg=key)


def test_restart_keeps_prescribed_cable_targets(test, device):
    """A restarted step keeps prescribed cable vertices and angles on their control targets.

    Every candidate, the prediction included, places a fixed cable vertex on its target. The restart point is
    the zero step from the step start: free coordinates sit at x_n with zero rates and prescribed ones on their
    targets. A prescribed collapsed edge is therefore still rejected (the step rolls back) and a moved target is
    published, for the domain and the contact-geometry trigger alike.
    """
    cases = (("collapsed", "domain"), ("moved", "domain"), ("moved", "contact_geometry"))
    for precision in PRECISIONS:
        for case, trigger in cases:
            with test.subTest(precision=precision, case=case, trigger=trigger):
                _, run = material_scene(
                    cloth=False,
                    cables=1,
                    fixed_particles=(1,),
                    device=device,
                    precision=SolverMonolithic.Precision(precision),
                )
                state, control = run.create_state(dt=CABLE_DT), run.create_control()
                cable = control._monolithic_cable
                target = cable.target_position.numpy().copy()
                # Particles 0 and 1 are fixed, particle 2 is free; edge angle 0 is free and angle 1 fixed.
                target[1] = target[0] if case == "collapsed" else target[1] + np.asarray([0.0, 0.02, 0.0])
                cable.target_position.assign(target)
                target = cable.target_position.numpy()
                theta_target = cable.target_theta.numpy()
                xn = state.particle_q.numpy().copy()
                theta_n = state._monolithic_coupled.cable_theta.numpy().copy()
                before = snapshot(state)
                problem, starts, calls = run._problem, [], []
                evaluate = problem.evaluate_accepted

                def first_evaluation(
                    dt,
                    run=run,
                    problem=problem,
                    evaluate=evaluate,
                    starts=starts,
                    calls=calls,
                    trigger=trigger,
                    **kwargs,
                ):
                    calls.append(dt)
                    if trigger == "contact_geometry" and len(calls) == 1:
                        # The shape-contact check reports a rejected sample geometry and nothing else.
                        raise _StepFailure(
                            SolverMonolithic.Status.NONFINITE,
                            "Invalid contact geometry: [2, 0, 4]",
                            check=problem._contact_geometry,
                            code=int(ContactStatus.INVALID_GEOMETRY),
                            values=(2, 0, 4),
                        )
                    if not starts:
                        accepted = run._accepted
                        starts.append(
                            {
                                "x": accepted.particle_q.numpy().copy(),
                                "v": accepted.particle_qd.numpy().copy(),
                                "theta": accepted._monolithic_coupled.cable_theta.numpy().copy(),
                                "dx": run._displacement(accepted).numpy().copy(),
                                "dtheta": run._theta_step(accepted).numpy().copy(),
                            }
                        )
                    return evaluate(dt, **kwargs)

                with ExitStack() as stack:
                    stack.enter_context(patch.object(problem, "evaluate_accepted", side_effect=first_evaluation))
                    if case == "moved" and trigger == "domain":
                        original, domain_calls = run._domain, []

                        def first_outside(candidate, original=original, domain_calls=domain_calls):
                            domain_calls.append(candidate)
                            return False if len(domain_calls) == 1 else original(candidate)

                        stack.enter_context(patch.object(run, "_domain", side_effect=first_outside))
                    run.step(state, state, control, dt=CABLE_DT)
                start, stats = starts[0], run.last_stats
                np.testing.assert_array_equal(
                    start["x"][1], target[1], err_msg="prescribed vertex left at its step start"
                )
                np.testing.assert_array_equal(start["x"][0], target[0])
                np.testing.assert_array_equal(start["x"][2], xn[2], err_msg="free vertex moved from x_n")
                np.testing.assert_array_equal(start["dx"][2], 0)
                np.testing.assert_array_equal(start["theta"][1], theta_target[1])
                np.testing.assert_array_equal(start["theta"][0], theta_n[0])
                np.testing.assert_array_equal(start["dtheta"][0], 0)
                assert_zero_step_rates(test, start["x"], start["v"], xn, CABLE_DT, precision, "restart rates")
                test.assertEqual(stats.predictor_fallbacks, 1)
                test.assertEqual(stats.variational["predictor_fallback"]["trigger"], trigger)
                if case == "collapsed":
                    # The restart point holds the prescribed collapsed edge, whose evaluation rejects the step.
                    test.assertTrue(stats.rolled_back, f"{stats.status}: {stats.failure_reason}")
                    test.assertEqual(stats.status, SolverMonolithic.Status.NONFINITE)
                    test.assertTrue(stats.failure_reason.startswith("Invalid cable"), stats.failure_reason)
                    for name, value in before.items():
                        np.testing.assert_array_equal(snapshot(state)[name], value, err_msg=name)
                else:
                    test.assertTrue(stats.converged, f"{stats.status}: {stats.failure_reason}")
                    x = state.particle_q.numpy()
                    np.testing.assert_array_equal(x[1], target[1], err_msg="published prescribed vertex")
                    np.testing.assert_array_equal(state._monolithic_coupled.cable_theta.numpy()[1], theta_target[1])
                    assert_zero_step_rates(test, x, state.particle_qd.numpy(), xn, CABLE_DT, precision, "rates")


def test_restart_with_tet_contact(test, device):
    """P9e: with two tet bodies and tet-tet contact, a shape-contact geometry restart at the second step's prediction
    refreshes the tet contact at x_n, publishes the final assembled evaluation of the restarted iterate and its
    diagnostics, and the tet contact itself never triggers it."""
    for precision, graph in impact_configurations(device):
        with test.subTest(precision=precision, graph=graph):
            _model, run, state = stacked_impact_solver(device, precision, graph=graph)
            control = run.create_control()
            run.step(state, state, control, dt=DT)
            test.assertEqual(run.last_stats.status, SolverMonolithic.Status.SUCCESS, run.last_stats.failure_reason)
            test.assertEqual(run.last_stats.predictor_fallbacks, 0)
            xn = state.particle_q.numpy().copy()
            run.step(state, state, control, dt=DT)
            stats, contact = run.last_stats, run._tet_contact
            test.assertEqual(stats.status, SolverMonolithic.Status.SUCCESS, stats.failure_reason)
            test.assertEqual(stats.predictor_fallbacks, 1)
            test.assertEqual(stats.variational["predictor_fallback"]["trigger"], "contact_geometry")
            test.assertTrue(stats.variational["predictor_fallback"]["reason"].startswith("Invalid contact geometry"))
            # The tet contact's step start is x_n and its last evaluation is the published, assembled one.
            np.testing.assert_array_equal(contact.start.numpy(), xn)
            test.assertEqual(contact.assembled_generation, contact.evaluation_generation)
            published = run.get_tet_contact_diagnostics(state)
            test.assertGreater(published["active"], 0)
            test.assertEqual(published["inside_samples"], 0)
            # The published summary is the restarted iterate's: re-evaluated at the published state, the loaded
            # contacts and their summed load agree (the candidate set is refreshed from the published state here).
            loads = (published["active"], published["compressive_load_n"])
            contact.begin_step(state)
            contact.evaluate(wp.zeros_like(state.particle_q), DT)
            summary = contact.summary.numpy().astype(np.float64)
            test.assertEqual(int(summary[1]), loads[0])
            tolerance = 1e-12 if precision == "fp64" else 1e-5
            test.assertAlmostEqual(summary[2], loads[1], delta=tolerance * loads[1])


def test_restart_trigger_table(test, device):
    """Only the shape-contact geometry guard, with code 2 or 5, restarts a failed predictor evaluation."""
    _, impact = impact_solver(device, "fp64")
    cloth_cable, _ = cloth_and_cable_solver(device=device)
    points, chains = strands()
    grounded, _ = cable_contact_solver(points, chains, ground=-0.01, device=device)
    # P9e: several tets (the tet check's message is a callable) and the tet-tet contact checks.
    _, stacked, _ = stacked_impact_solver(device, "fp64")
    restart = {int(ContactStatus.INVALID_GEOMETRY), int(ContactStatus.UNCERTIFIED_BOUNDARY)}
    seen = set()
    for run in (impact, cloth_cable, grounded, stacked):
        problem = run._problem
        for producer in problem.producers:
            for index, binding in enumerate(producer.checks):
                seen.add((producer.name, index))
                for code in range(1, 6):
                    status = binding[2].get(code, SolverMonolithic.Status.NONFINITE)
                    values = (code, 0, 1 << code)
                    message = "Invalid contact geometry" if callable(binding[3]) else binding[3]
                    error = _StepFailure(status, f"{message}: {list(values)}", check=binding, code=code, values=values)
                    expected = producer.name == "contact" and index == 0 and code in restart
                    test.assertEqual(
                        problem.contact_geometry_failure(error), expected, f"{producer.name} check {index} code {code}"
                    )
        for error in (
            _StepFailure(SolverMonolithic.Status.NONFINITE, "Nonfinite coupled E/r"),
            _StepFailure(SolverMonolithic.Status.CONTACT_OVERFLOW, "Incomplete contact evaluation"),
            # A message alone does not identify the source.
            _StepFailure(SolverMonolithic.Status.NONFINITE, "Invalid contact geometry: [2, 0, 4]"),
        ):
            test.assertFalse(problem.contact_geometry_failure(error), str(error))
        # The shape-contact code is the largest code reported; the restart needs every reported code to be 2 or 5.
        contact = problem._contact_geometry
        for code, values, concurrent, expected in (
            (2, (2, 0, 4), False, True),
            (5, (5, 0, 32), False, True),
            (5, (5, 0, 36), False, True),  # codes 2 and 5
            (2, (2, 0, 6), False, False),  # a nonfinite sample hidden behind code 2
            (5, (5, 0, 34), False, False),  # a nonfinite sample hidden behind code 5
            (5, (5, 0, 40), False, False),  # code 3 (capacity) hidden behind code 5
            (5, (5, 0, 48), False, False),  # code 4 (assembly) hidden behind code 5
            (2, (2, -1, 68), False, False),  # a pool failure no sample reports
            (2, (2, -1, 4 | 64 | 128), False, False),  # identities out of order (a pool failure of its own)
            (2, (2, 0, 4), True, False),  # a nonfinite residual or another failed check in the same evaluation
            (2, None, False, False),  # no reported codes
            (2, (2, 0), False, False),
        ):
            error = _StepFailure(
                SolverMonolithic.Status.NONFINITE,
                f"Invalid contact geometry: {values}",
                check=contact,
                code=code,
                values=values,
                concurrent=concurrent,
            )
            test.assertEqual(problem.contact_geometry_failure(error), expected, f"{values}, concurrent={concurrent}")
    # The table covers tet inversion, the cable contact frame, cloth and cable contact and the material producers.
    required = {
        ("contact", 0),
        ("contact", 1),
        ("tet", 0),
        ("cloth_contact", 0),
        ("cloth_contact", 1),
        ("cable_contact", 0),
        ("cable_contact", 1),
        ("tet_contact", 0),
        ("tet_contact", 1),
    }
    test.assertLessEqual(required, seen)
    multi_tet = next(p for p in stacked._problem.producers if p.name == "tet").checks[0]
    test.assertTrue(callable(multi_tet[3]), "several tets report through a callable message")
    test.assertTrue(any(name.startswith("cloth_") and name != "cloth_contact" for name, _ in seen), seen)
    test.assertTrue(any(name.startswith("cable_") and name != "cable_contact" for name, _ in seen), seen)
    tet = next(p for p in impact._problem.producers if p.name == "tet").checks[0]
    test.assertEqual(tet[2][1], SolverMonolithic.Status.TET_INVERSION)


class TestMonolithicSolverPredictorFallback(unittest.TestCase):
    pass


for _test in (
    test_impact_predictor_restarts_from_step_start,
    test_contact_geometry_and_domain_restarts_publish_the_same_step,
    test_domain_restart_resets_every_owner,
    test_rigid_domain_restart_keeps_its_step,
    test_failed_restart_is_not_retried,
    test_restart_without_accepted_trial_rolls_back,
    test_restart_refuses_concurrent_failures,
    test_restart_paths_agree_with_joints_and_cable_contact,
    test_restart_paths_agree_with_cable_friction,
    test_restart_keeps_prescribed_cable_targets,
    test_restart_with_tet_contact,
    test_restart_trigger_table,
):
    add_function_test(TestMonolithicSolverPredictorFallback, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
