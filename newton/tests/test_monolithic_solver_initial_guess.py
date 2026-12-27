# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton initial guesses and the contact search tangent: options that change how a step is solved, not what it solves.

``joint_initial_guess`` seeds driven scalar joints with a diagonal backward-Euler motor solve
(``"implicit_drive"``), optionally corrected by the previous step's contact reaction
(``"contact_balanced_drive"``); ``tet_initial_guess`` limits an inverting inertial seed
(``"feasible_velocity"``) or starts from the step start (``"previous_position"``);
``contact_search_tangent="positive_semidefinite"`` drops negative contact curvature from Newton search
directions only. Each test checks the seed or search matrix itself against an independent formula, and that
the converged published states do not depend on the option.
"""

import contextlib
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.config import MonolithicConfig
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_joint_mimic import _spinning_gripper
from newton.tests.unittest_utils import add_function_test, get_test_devices

H = 1e-3
PRECISIONS = ("fp64", "fp32")
JOINT_GUESSES = ("velocity", "implicit_drive", "contact_balanced_drive")
TET_GUESSES = ("velocity", "feasible_velocity", "previous_position")


@contextlib.contextmanager
def _first_iterates(run, record):
    """Call ``record()`` at every step's first Newton iterate (after all producers seeded the accepted state).

    Each ``run.step`` must reach exactly one first iterate, so the records stay aligned with the steps (a restart
    inside a step would otherwise shift them).
    """
    iterate, step = run._iterate_articulation, run.step
    calls = [0]

    def start(dt):
        calls[0] += 1
        record()
        return iterate(dt)

    def one_step(*args, **kwargs):
        calls[0] = 0
        result = step(*args, **kwargs)
        if calls[0] != 1:
            raise AssertionError(f"a step reached {calls[0]} first iterates, expected 1")
        return result

    with patch.object(run, "_iterate_articulation", side_effect=start), patch.object(run, "step", side_effect=one_step):
        yield


def _assert_converged(test, run, message=""):
    stats = run.last_stats
    test.assertTrue(stats.converged, (message, stats.status, stats.failure_reason))
    test.assertEqual(stats.status, run.Status.SUCCESS, message)


# Joint initial guess -------------------------------------------------------------------------------------------


def _slider(device, *, mass=0.5, ke=400.0, kd=4.0, effort=1e6, contact=False):
    """A world prismatic joint along z at 0.05 m with a POSITION_VELOCITY drive (effort limit ``effort`` [N]).

    With ``contact`` a massless 10 mm sphere on the link starts touching a ground plane, under gravity.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81) if contact else (0.0, 0.0, 0.0))
    body = builder.add_link(mass=mass, inertia=wp.diag(wp.vec3(1e-5)))
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis="z",
        parent_xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()),
        limit_ke=0.0,
        limit_kd=0.0,
    )
    builder.add_articulation([joint])
    builder.joint_target_mode[0] = int(newton.JointTargetMode.POSITION_VELOCITY)
    builder.joint_target_ke[0], builder.joint_target_kd[0], builder.joint_effort_limit[0] = ke, kd, effort
    if contact:
        builder.add_shape_sphere(body, radius=0.01, cfg=builder.ShapeConfig(density=0.0))
        builder.joint_q[0] = -0.04
        builder.add_ground_plane()
    return builder.finalize(device=device)


def _joint_solver(model, precision, guess, **options):
    return SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        precision=precision,
        joint_initial_guess=guess,
        joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
        **options,
    )


def test_options_validated_and_in_identity(test, device):
    """Unknown values fail at construction; a non-default value enters the checkpoint configuration (and the
    solver's configuration digest), the default adds no field so existing checkpoints keep their identity."""
    model = _slider(device)
    for name, message in (
        ("joint_initial_guess", "Invalid articulation Newton initial guess"),
        ("tet_initial_guess", "Invalid tetrahedral Newton initial guess"),
        ("contact_search_tangent", "Unknown contact search tangent"),
    ):
        with test.subTest(option=name), test.assertRaisesRegex(ValueError, message):
            SolverMonolithic(model, friction_velocity_scale=0.01, **{name: "Velocity"})
    default = MonolithicConfig(friction_velocity_scale=0.01).identity_fields()
    for name, values in (
        ("joint_initial_guess", JOINT_GUESSES),
        ("tet_initial_guess", TET_GUESSES),
        ("contact_search_tangent", ("signed", "positive_semidefinite")),
    ):
        test.assertNotIn(name, default)
        fields = [MonolithicConfig(friction_velocity_scale=0.01, **{name: value}).identity_fields() for value in values]
        test.assertEqual(fields[0].keys(), default.keys(), name)
        texts = [bytes(f[name]).decode() for f in fields[1:]]
        test.assertEqual(texts, list(values[1:]), name)
    digests = {guess: _joint_solver(model, "fp64", guess)._kinematics.digest for guess in JOINT_GUESSES}
    test.assertEqual(len(set(digests.values())), 3)


def test_implicit_drive_seed_is_the_backward_euler_step(test, device):
    """For one driven prismatic joint without contact the step is linear, and the drive seed is its exact
    backward-Euler solution kp (q_t - q) / (m / h^2 + kp + kd / h): the first iterate already converges
    (0 Newton iterations), while the velocity seed (q_n at rest) needs a Newton step. All publish the same state.

    No contact: the balanced seed equals the drive seed (no valid previous reaction on the first step and none
    later)."""
    mass, ke, kd, target = 0.5, 400.0, 4.0, 0.01
    model = _slider(device, mass=mass, ke=ke, kd=kd)
    exact = ke * float(np.float32(target)) / (mass / H**2 + ke + kd / H)
    # The seed is rounded to the coordinate: measured 0 (FP64) and 1.5 FP32 rounding units of the 7.9 um step.
    for precision, atol in (("fp64", 1e-18), ("fp32", 4 * float(np.spacing(np.float32(exact))))):
        published = {}
        for guess in JOINT_GUESSES:
            with test.subTest(precision=precision, guess=guess):
                run = _joint_solver(model, precision, guess)
                state, control = run.create_state(dt=H), model.control()
                control.joint_target_q.assign(np.array([target], dtype=np.float32))
                seeds = []
                with _first_iterates(run, lambda run=run, seeds=seeds: seeds.append(run._accepted.joint_q.numpy()[0])):
                    run.step(state, state, control, dt=H)
                _assert_converged(test, run)
                if guess == "velocity":
                    test.assertEqual(float(seeds[0]), 0.0)
                    test.assertGreaterEqual(run.last_stats.nonlinear_iterations, 1)
                else:
                    test.assertAlmostEqual(float(seeds[0]), exact, delta=atol)
                    test.assertEqual(run.last_stats.nonlinear_iterations, 0)
                published[guess] = float(state.joint_q.numpy()[0])
                # The published step is the same backward-Euler step whatever the seed (relative 1e-7 in FP32).
                test.assertAlmostEqual(
                    published[guess], exact, delta=1e-6 * exact if precision == "fp32" else 1e-9 * exact
                )


def test_drive_seed_precedes_mimic_expansion(test, device):
    """A leader-driven symmetric gripper on a hinge arm (mimic ratio 1): with a drive seed the follower's first
    iterate equals the leader's drive seed, so the prediction runs before the mimic expansion; the leader's seed
    at the first step is kp (q_t - q) / (m / h^2 + kp + kd / h) for its finger mass. Over 15 steps every option
    converges to the same published trajectory.

    Trajectory differences measured on CPU against the velocity seed: 1.9e-12 (FP64) and 1.8e-8 (FP32, four
    rounding units of the 0.04 m finger opening) after 30 steps of a probe (this test runs 15); the tolerances are
    1e-10 and 2e-7.
    """
    model = _spinning_gripper(device)
    finger = float(model.body_mass.numpy()[1])
    ke, kd = (float(v) for v in (model.joint_target_ke.numpy()[1], model.joint_target_kd.numpy()[1]))
    for precision, atol in (("fp64", 1e-10), ("fp32", 2e-7)):
        trajectories = {}
        for guess in JOINT_GUESSES:
            with test.subTest(precision=precision, guess=guess):
                run = _joint_solver(model, precision, guess)
                control = model.control()
                control.joint_target_q.assign(np.array([0.0, 0.02, 0.02], dtype=np.float32))
                control.joint_f.assign(np.array([0.03, 0.0, 0.0], dtype=np.float32))
                state = run.create_state(dt=H)
                seeds, path = [], []

                def record(run=run, state=state, seeds=seeds):
                    seeds.append(
                        (run._accepted.joint_q.numpy().astype(np.float64), state.joint_q.numpy().astype(np.float64))
                    )

                with _first_iterates(run, record):
                    for _ in range(15):
                        run.step(state, state, control, dt=H)
                        _assert_converged(test, run)
                        path.append(state.joint_q.numpy().astype(np.float64))
                trajectories[guess] = np.array(path)
                for seed, _start in seeds:
                    test.assertEqual(seed[2], seed[1])
                seed, start = seeds[0]
                qt = float(control.joint_target_q.numpy()[1])
                drive = ke * (qt - start[1]) / (finger / H**2 + ke + kd / H)
                expected = 0.0 if guess == "velocity" else drive
                test.assertAlmostEqual(seed[1] - start[1], expected, delta=1e-12 if precision == "fp64" else 1e-8)
        for guess in JOINT_GUESSES[1:]:
            np.testing.assert_allclose(trajectories[guess], trajectories["velocity"], atol=atol, err_msg=guess)


def _expected_drive_seed(s, *, mass, gravity, ke, kd, effort, qt, balance):
    """The seed increment of ``_drive_predictor`` for one prismatic joint along z (no armature, damping or joint force):
    the backward-Euler motor solve, its effort clamp, and with ``balance`` the contact correction. Returns
    (increment, branch) with branch "none" (no correction), "same_sign" (a valid reaction that does not oppose the
    motion), "corrected" or "clamped"."""
    inertia_diagonal = mass / H**2
    slope = ke + kd / H
    rhs = mass * s["v"] / H + gravity * mass
    drive = ke * (qt - s["q"])
    delta = (rhs + drive) / (inertia_diagonal + slope)
    motor = drive - slope * delta
    saturated = abs(motor) > effort
    if saturated:
        delta = (rhs + np.clip(motor, -effort, effort)) / inertia_diagonal
    if not balance or s["valid"] != 1:
        return delta, "none"
    if not s["reaction"] * delta < 0:
        return delta, "same_sign" if s["reaction"] != 0 else "none"
    correction = s["reaction"] / (inertia_diagonal if saturated else inertia_diagonal + slope)
    clamped = abs(correction) >= abs(delta)
    return delta + np.clip(correction, -abs(delta), abs(delta)), "clamped" if clamped else "corrected"


def test_contact_balanced_seed_arrests_motion_into_contact(test, device):
    """A light slider (50 g) driven 40 mm below a ground plane presses its sphere into the ground, then is driven
    50 mm above it and lifts off.

    At every step the seeds match the predictor's formula (``_expected_drive_seed``): the backward-Euler motor
    solve, clamped at the effort limit, plus, for ``contact_balanced_drive``, clamp(R / tangent, -|delta|, |delta|)
    when the previous step's valid contact reaction R on the joint opposes delta, with the tangent losing the drive
    slope when the motor saturates. Every branch is reached: a correction inside the clamp, a clamped one (the
    seed stays at q_n), and a valid reaction that does not oppose the lift-off (no correction), with an unsaturated
    and a saturated (0.3 N) motor. Where the correction applies the balanced seed is no farther from the published
    state than the drive seed. Both options publish the same trajectory.
    """
    for effort in (1e6, 0.3):
        model = _slider(device, mass=0.05, ke=100.0, kd=5.0, effort=effort, contact=True)
        # The Model's FP32 inputs, as the kernel reads them.
        mass, gravity = float(model.body_mass.numpy()[0]), float(model.gravity.numpy().ravel()[2])
        ke, kd = float(model.joint_target_ke.numpy()[0]), float(model.joint_target_kd.numpy()[0])
        limit = float(model.joint_effort_limit.numpy()[0])
        for precision in PRECISIONS:
            trajectories = {}
            for guess in JOINT_GUESSES[1:]:
                with test.subTest(effort=effort, precision=precision, guess=guess):
                    run = _joint_solver(model, precision, guess, contact_stiffness=1e8)
                    state, control = run.create_state(dt=H), model.control()
                    steps, targets = [], []

                    def record(run=run, state=state, steps=steps):
                        history = state._monolithic_coupled
                        steps.append(
                            {
                                "seed": float(run._accepted.joint_q.numpy()[0]),
                                "q": float(state.joint_q.numpy()[0]),
                                "v": float(state.joint_qd.numpy()[0]),
                                "reaction": float(history.contact_joint_force.numpy()[0]),
                                "valid": int(history.force_valid.numpy()[0]),
                            }
                        )

                    with _first_iterates(run, record):
                        for i in range(16):
                            control.joint_target_q.assign(np.array([-0.08 if i < 11 else 0.0], dtype=np.float32))
                            targets.append(float(control.joint_target_q.numpy()[0]))
                            run.step(state, state, control, dt=H)
                            _assert_converged(test, run, f"step {i}")
                            steps[-1]["published"] = float(state.joint_q.numpy()[0])
                    trajectories[guess] = np.array([s["published"] for s in steps])
                    branches = []
                    for i, (s, qt) in enumerate(zip(steps, targets, strict=True)):
                        expected, branch = _expected_drive_seed(
                            s,
                            mass=mass,
                            gravity=gravity,
                            ke=ke,
                            kd=kd,
                            effort=limit,
                            qt=qt,
                            balance=guess == "contact_balanced_drive",
                        )
                        branches.append(branch)
                        if branch in ("corrected", "clamped"):
                            free, _ = _expected_drive_seed(
                                s, mass=mass, gravity=gravity, ke=ke, kd=kd, effort=limit, qt=qt, balance=False
                            )
                            test.assertLessEqual(
                                abs(s["seed"] - s["published"]), abs(s["q"] + free - s["published"]), f"step {i}"
                            )
                        # Measured worst errors: 3e-18 m (FP64) and 0.5 FP32 rounding units of q (FP32).
                        tolerance = 1e-15 if precision == "fp64" else 2 * abs(float(np.spacing(np.float32(s["q"]))))
                        test.assertAlmostEqual(s["seed"] - s["q"], expected, delta=tolerance, msg=f"step {i} {branch}")
                    if guess == "contact_balanced_drive":
                        for branch in ("corrected", "clamped", "same_sign"):
                            test.assertIn(branch, branches)
            # Measured: 3.5e-10 m (FP64), 1.1e-8 m (FP32, three rounding units of the 40 mm coordinate).
            tolerance = 2e-9 if precision == "fp64" else 2e-7
            np.testing.assert_allclose(
                trajectories["contact_balanced_drive"], trajectories["implicit_drive"], rtol=0, atol=tolerance
            )


# Tet initial guess ---------------------------------------------------------------------------------------------


def _tet_solver(model, precision, guess, **options):
    return SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        precision=precision,
        tet_initial_guess=guess,
        tet_rest_density=wp.full(model.tet_count, 1000, dtype=float, device=model.device),
        **options,
    )


def _det_f(model, x):
    """det F of every tet at positions x (host FP64)."""
    x = np.asarray(x, dtype=np.float64)
    values = []
    for ids, pose in zip(model.tet_indices.numpy(), model.tet_poses.numpy(), strict=True):
        a, b, c, d = x[ids]
        values.append(np.linalg.det(np.column_stack((b - a, c - a, d - a)) @ pose.astype(np.float64)))
    return np.array(values)


def _tet_seeds(run, state):
    """Record (x_seed, x_n, displacement, v_seed, rejected mask) at the first iterate of each step."""
    producer = next(p for p in run._producers if p.name == "tet")
    seeds = []

    def record():
        accepted = run._accepted
        mask = None if producer.rejected_seeds is None else int(producer.rejected_seeds.numpy()[0])
        seeds.append(
            (
                accepted.particle_q.numpy().astype(np.float64),
                state.particle_q.numpy().astype(np.float64),
                run._displacement(accepted).numpy().astype(np.float64),
                accepted.particle_qd.numpy().astype(np.float64),
                mask,
            )
        )

    return seeds, _first_iterates(run, record)


def test_tet_initial_guesses_publish_the_same_steps(test, device):
    """A soft cantilever (15 tets, one end fixed) sagging under gravity for 10 steps: no velocity seed inverts a
    tet, so ``feasible_velocity`` rejects nothing and is bit-identical to ``velocity``; ``previous_position``
    starts every step at x_n with zero displacement and velocity, and converges to the same states.

    Measured on CPU: |x_previous - x_velocity| 1.4e-10 m (FP64), 5.2e-10 m (FP32) over a 0.7 mm sag; the
    tolerances are 1e-8 m and 1e-6 m (FP32 coordinates up to 1.2 m round at 1.2e-7 m).
    """
    from scripts.monolithic_reference.tet_fixtures import build_model  # noqa: PLC0415

    model = build_model(device, cantilever=True, gravity=(0.0, 0.0, -9.81))
    for precision, atol in (("fp64", 1e-8), ("fp32", 1e-6)):
        paths = {}
        for guess in TET_GUESSES:
            with test.subTest(precision=precision, guess=guess):
                run = _tet_solver(model, precision, guess)
                state, control = run.create_state(dt=H), run.create_control()
                seeds, recording = _tet_seeds(run, state)
                path = []
                with recording:
                    for _ in range(10):
                        run.step(state, state, control, dt=H)
                        _assert_converged(test, run)
                        path.append(state.particle_q.numpy().astype(np.float64))
                paths[guess] = np.array(path)
                for x, xn, dx, v, mask in seeds:
                    test.assertEqual(mask, 0 if guess == "feasible_velocity" else None)
                    if guess == "previous_position":
                        np.testing.assert_array_equal(x, xn)
                        np.testing.assert_array_equal(dx, 0.0)
                        np.testing.assert_array_equal(v, 0.0)
        test.assertGreater(np.abs(paths["velocity"][-1] - paths["velocity"][0]).max(), 1e-4)
        np.testing.assert_array_equal(paths["feasible_velocity"], paths["velocity"])
        np.testing.assert_allclose(paths["previous_position"], paths["velocity"], rtol=0, atol=atol)


def _stiff_tet(device, young=1e5, poisson=0.3):
    """One tet (rest det F = 1) with node 0 fixed and Lame parameters of E [Pa], nu."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    mu, lam = young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    builder.add_soft_mesh(
        pos=(0.0, 0.0, 0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=(0.0, 0.0, 0.0),
        vertices=[(0, 0, 0), (0.04, 0, 0), (0, 0.03, 0), (0, 0, 0.02)],
        indices=[0, 1, 2, 3],
        density=1000,
        k_mu=mu,
        k_lambda=lam,
        k_damp=0,
        tri_ke=0,
        tri_ka=0,
        tri_kd=0,
        tri_drag=0,
        tri_lift=0,
        edge_ke=0,
        edge_kd=0,
        particle_radius=0.001,
    )
    builder.particle_mass[0] = 0.0
    return builder.finalize(device=device)


def test_feasible_velocity_limits_an_inverting_seed(test, device):
    """The 20 mm apex of one tet (E = 100 kPa) moves at -20 m/s toward its base: the velocity seed h v reaches det F
    = 0, below the guard 0.2. ``velocity`` fails the step as TET_INVERSION; ``feasible_velocity`` halves the
    seed's displacement and velocity (det F 0.5, rejected mask 1: only the full seed failed) and the step
    converges, as from ``previous_position``, to the same state with det F above the guard. At -40 m/s the
    full and half seeds fail (mask 3) and the seed is a quarter. The seed scale is the largest of 1, 1/2, 1/4,
    1/8 whose det F stays above the guard (zero if none does), checked on the host.

    Measured on CPU: 11 Newton iterations (FP64), 7 (FP32) in the first step, so the iteration budget is 30;
    |x_feasible - x_previous| 1.3e-8 m (FP64), 9.2e-7 m (FP32); the tolerances are 1e-6 m and 1e-5 m.
    """
    model = _stiff_tet(device)
    guard = 0.2
    xn = model.particle_q.numpy().astype(np.float64)
    for precision, atol in (("fp64", 1e-6), ("fp32", 1e-5)):
        published = {}
        for speed, guess in (
            (20.0, "velocity"),
            (20.0, "feasible_velocity"),
            (20.0, "previous_position"),
            (40.0, "feasible_velocity"),
        ):
            with test.subTest(precision=precision, speed=speed, guess=guess):
                run = _tet_solver(model, precision, guess, newton_max_iterations=30, min_det_f_guard=guard)
                state, control = run.create_state(dt=H), run.create_control()
                velocity = np.zeros((4, 3), dtype=np.float32)
                velocity[3, 2] = -speed
                state.particle_qd.assign(velocity)
                run.reset_state(state, dt=H)
                seeds, recording = _tet_seeds(run, state)
                with recording:
                    run.step(state, state, control, dt=H)
                x, start, dx, v, mask = seeds[0]
                np.testing.assert_array_equal(start, xn.astype(start.dtype))
                full = H * velocity.astype(np.float64)
                scales = [1.0, 0.5, 0.25, 0.125]
                feasible = [s for s in scales if _det_f(model, xn + s * full)[0] >= guard]
                tolerance = 1e-15 if precision == "fp64" else 1e-7
                if guess == "velocity":
                    test.assertLess(_det_f(model, x)[0], guard)
                    test.assertEqual(run.last_stats.status, run.Status.TET_INVERSION)
                    test.assertFalse(run.last_stats.converged)
                    np.testing.assert_array_equal(state.particle_q.numpy(), xn.astype(np.float32))
                    continue
                if guess == "previous_position":
                    np.testing.assert_array_equal(x, start)
                    np.testing.assert_array_equal(dx, 0.0)
                    np.testing.assert_array_equal(v, 0.0)
                else:
                    scale = feasible[0] if feasible else 0.0
                    expected_mask = sum(1 << level for level, s in enumerate(scales) if s not in feasible)
                    test.assertEqual(mask, expected_mask)
                    test.assertEqual(scale, 0.5 if speed == 20.0 else 0.25)
                    np.testing.assert_allclose(dx, scale * full, rtol=0, atol=tolerance)
                    np.testing.assert_allclose(v, scale * velocity, rtol=0, atol=tolerance * 1e3)
                    np.testing.assert_allclose(x, start + scale * full, rtol=0, atol=tolerance)
                    test.assertGreaterEqual(_det_f(model, x)[0], guard)
                if speed == 20.0:
                    _assert_converged(test, run)
                    final = state.particle_q.numpy().astype(np.float64)
                    test.assertGreater(_det_f(model, final)[0], guard)
                    test.assertLess(_det_f(model, final)[0], 1.0)
                    published[guess] = final
        np.testing.assert_allclose(published["feasible_velocity"], published["previous_position"], rtol=0, atol=atol)


def test_feasible_velocity_mask_restarts_each_step(test, device):
    """The rejected-seed mask belongs to one step: the apex of the stiff tet starts four steps from rest at
    -40, -5, -20 and -5 m/s, so the masks read after the steps are 3, 0, 1 and 0 (the mask is zeroed when a
    step begins; an atomic OR carried over would read 3, 3, 3, 3). With CUDA production graphs the masks are
    the same and every published state is bit-identical to the eager production run. The predict segment,
    which zeroes the mask, is captured once for each of the two accepted-state buffers (steps 1 and 2) and
    replayed in steps 3 and 4; step 4 replays it after a step whose mask is 1, so a mask zeroed only when the
    segment is captured reads 1 there.
    """
    model = _stiff_tet(device)
    xn = model.particle_q.numpy()
    speeds, expected = (40.0, 5.0, 20.0, 5.0), [3, 0, 1, 0]
    modes = (False, True) if device.is_cuda else (False,)
    for precision in PRECISIONS:
        runs = {}
        for graph in modes:
            with test.subTest(precision=precision, graph=graph):
                run = _tet_solver(
                    model,
                    precision,
                    "feasible_velocity",
                    newton_max_iterations=30,
                    min_det_f_guard=0.2,
                    pcg_mode="production",
                    use_cuda_graph=graph,
                )
                producer = next(p for p in run._producers if p.name == "tet")
                state, control = run.create_state(dt=H), run.create_control()
                masks, published = [], []
                for speed in speeds:
                    velocity = np.zeros((4, 3), dtype=np.float32)
                    velocity[3, 2] = -speed
                    state.particle_q.assign(xn)
                    state.particle_qd.assign(velocity)
                    run.reset_state(state, dt=H)
                    run.step(state, state, control, dt=H)
                    masks.append(int(producer.rejected_seeds.numpy()[0]))
                    published.append(state.particle_q.numpy().copy())
                test.assertEqual(masks, expected)
                if graph:
                    predict = run._graphs.summary()["segments"]["problem_predict"]
                    # A capture also counts as one launch: two captures, two replays.
                    test.assertEqual((predict["captures"], predict["replays"]), (2, 4))
                runs[graph] = np.array(published)
        if len(runs) == 2:
            np.testing.assert_array_equal(runs[True], runs[False])


# Contact search tangent ----------------------------------------------------------------------------------------


def _box_on_sphere(device, *, radius=0.2, half=0.02):
    """A 40 mm FREE box on top of a static 200 mm sphere under gravity, started 0.55 mm below first touch at the
    sphere's apex so that its bottom-face samples carry load from the first step."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_shape_sphere(-1, radius=radius)
    body = builder.add_body(xform=wp.transform((0.0, 0.0, radius + half - 5.5e-4), wp.quat_identity()), label="box")
    builder.add_shape_box(body, hx=half, hy=half, hz=half)
    return builder.finalize(device=device)


def _negative_contact_curvature(run, size):
    """Oracle from the contact records: sum of -w a a^T over the factors with weight w < 0 (a: factor column)."""
    records = run._contact.pool.records
    count = int(records.count.numpy()[0])
    weights = records.factor_weights.numpy().astype(np.float64)
    offsets, supports = records.factor_offsets.numpy(), records.support_offsets.numpy()
    columns, values = records.factor_columns.numpy(), records.factor_values.numpy().astype(np.float64)
    result, negative = np.zeros((size, size)), 0
    for contact in range(count):
        width = int(supports[contact + 1] - supports[contact])
        for axis in range(3):
            factor = 3 * contact + axis
            if weights[factor] < 0:
                negative += 1
                column = np.zeros(size)
                begin = int(offsets[factor])
                np.add.at(column, columns[begin : begin + width], values[begin : begin + width])
                result -= weights[factor] * np.outer(column, column)
    return result, negative


def test_positive_semidefinite_search_tangent(test, device):
    """A frictionless box on a convex sphere: the sphere's curvature makes the tangential contact factors negative
    (-load / radius, about -1.1 N/m per sample here). With ``positive_semidefinite`` only the Newton search assemblies drop them: the projected
    matrix exceeds the signed one by exactly sum(-w a a^T) over the negative factors (positive semidefinite and
    nonzero), the final check of every step assembles the signed tangent, every step converges, and the published
    poses and contact forces match the ``signed`` run. The two options have different configuration digests.

    Measured on CPU after 10 steps: poses agree to 8e-21 m (FP64) and 1.6e-11 m (FP32), contact forces (0.88 N)
    to 5.8e-10 N and 0; the tolerances are 1e-12 m / 1e-8 m and 1e-7 N / 1e-4 N. The matrix difference matches
    the oracle to 1e-11 (FP64) and 2.4e-3 (FP32) against entries up to 7.6e4 and a removed curvature of 4.4; the
    tolerances are 64 eps |K| (1.1e-9) and 32 eps |K| (0.29).
    """
    model = _box_on_sphere(device)
    for precision in PRECISIONS:
        results, digests = {}, {}
        for mode in ("signed", "positive_semidefinite"):
            with test.subTest(precision=precision, mode=mode):
                run = SolverMonolithic(
                    model,
                    friction_velocity_scale=0.01,
                    friction_coefficient=0.0,
                    precision=precision,
                    contact_search_tangent=mode,
                )
                state, control = run.create_state(dt=H), run.create_control()
                assemble, flags = run._assemble, []

                def record(*args, assemble=assemble, flags=flags, **kwargs):
                    flags[-1].append(kwargs.get("project_contact", False))
                    return assemble(*args, **kwargs)

                with patch.object(run, "_assemble", side_effect=record):
                    for _ in range(10):
                        flags.append([])
                        run.step(state, state, control, dt=H)
                        _assert_converged(test, run)
                for step in flags:
                    # Search assemblies, then the final signed check of the published candidate.
                    test.assertGreaterEqual(len(step), 2)
                    test.assertEqual(step[:-1], [mode == "positive_semidefinite"] * (len(step) - 1))
                    test.assertFalse(step[-1])
                results[mode] = (
                    state.body_q.numpy().astype(np.float64),
                    run.get_contact_forces(state).body_wrench.astype(np.float64),
                )
                digests[mode] = run._kinematics.digest
                run._evaluate(run._accepted, H, build_tangent=True, device_result=True)
                matrices = {}
                for project in (False, True):
                    run._assemble(0, device_result=True, project_contact=project)
                    matrices[project] = run._linear.densify_for_test(generation=run._generation).raw_matrix.copy()
                removed, negative = _negative_contact_curvature(run, matrices[False].shape[0])
                test.assertGreater(negative, 0)
                test.assertGreater(np.linalg.eigvalsh(removed)[-1], 1.0)
                units = 64 * np.finfo(np.float64).eps if precision == "fp64" else 32 * np.finfo(np.float32).eps
                tolerance = units * np.abs(matrices[False]).max()
                np.testing.assert_allclose(matrices[True] - matrices[False], removed, rtol=0, atol=tolerance)
        test.assertNotEqual(digests["signed"], digests["positive_semidefinite"])
        pose = 1e-12 if precision == "fp64" else 1e-8
        np.testing.assert_allclose(results["positive_semidefinite"][0], results["signed"][0], rtol=0, atol=pose)
        force = 1e-7 if precision == "fp64" else 1e-4
        np.testing.assert_allclose(results["positive_semidefinite"][1], results["signed"][1], rtol=0, atol=force)
        test.assertGreater(np.abs(results["signed"][1]).max(), 0.5)


class TestSolverInitialGuess(unittest.TestCase):
    pass


for _test in (
    test_options_validated_and_in_identity,
    test_implicit_drive_seed_is_the_backward_euler_step,
    test_drive_seed_precedes_mimic_expansion,
    test_contact_balanced_seed_arrests_motion_into_contact,
    test_tet_initial_guesses_publish_the_same_steps,
    test_feasible_velocity_limits_an_inverting_seed,
    test_feasible_velocity_mask_restarts_each_step,
    test_positive_semidefinite_search_tangent,
):
    add_function_test(TestSolverInitialGuess, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
