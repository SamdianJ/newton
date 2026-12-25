# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Material damping and air drag of shells against an independent potential, exact recurrences and terminal speeds."""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.cloth import ClothObjective
from newton._src.solvers.monolithic.material_inputs import _MaterialInputs, orthotropic_bending, orthotropic_membrane
from newton._src.solvers.monolithic.material_usd import export_materials_usd
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cloth_material import folded_stencil
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.cloth_oracle import damping_potential, damping_residual

WOVEN, BENDING = (900.0, 400.0, 60.0, 15.0), (0.09, 0.03, -0.012, 0.01)
FILM = (900.0, 400.0, 60.0, 250.0)  # stiffer in shear than its isotropic part can be, so shear has an added stiffness
TIMES, DRAG = (0.03, 0.05), (1.3, 0.2)


def isotropic(lam, mu, alpha, beta):
    return (lam + 2 * mu, lam + 2 * mu, lam, mu), (alpha + beta, alpha + beta, alpha, beta / 2)


def element(device, dtype, rest, damping, *, warp=(1.0, 0.5, 0.0), boundary=(False,) * 3, membrane=WOVEN):
    """One woven face with its damping, split as the input validation splits it."""
    (mu, lam), added = orthotropic_membrane(membrane, "membrane")
    (alpha, beta), bent = orthotropic_bending(BENDING, "bending")
    stencil = np.arange(6)[None, :]
    stencil[0, 3:][list(boundary)] = -1
    normal = np.cross(rest[1] - rest[0], rest[2] - rest[0])
    direction = np.asarray(warp, float) - (warp @ normal) / (normal @ normal) * normal
    return ClothObjective(
        rest,
        stencil,
        [(lam, mu, alpha, beta)],
        dtype=dtype,
        device=device,
        warp=[direction / np.linalg.norm(direction)],
        added=[np.r_[added, bent]],
        damping=None if damping is None else [damping],
    )


def moves():
    """Start and end of a step: a folding stretch, and a compression whose viscous stress is negative."""
    start = folded_stencil(0.6) * [1.05, 0.95, 1.0]
    folding = folded_stencil(0.9) * [1.2, 0.9, 1.0]
    folding[:, 0] += 0.2 * folding[:, 1]
    squeezed = start * [0.8, 0.85, 1.0]
    squeezed[:, 2] += 0.05 * np.sin(np.arange(6) * 2.3)
    return start, (folding, squeezed)


def test_element_matches_the_potential(test, device):
    """The potentials, their gradient and the exact tangent against the oracle; the projected tangent is positive
    semidefinite and symmetric to the last bit."""
    rest, (start, ends), dt = folded_stencil(0.4), moves(), 0.01
    warp = np.array([1.0, 2.0, 0.7])
    for end, (membrane, boundary) in itertools.product(ends, ((WOVEN, (False,) * 3), (FILM, (True, False, True)))):
        args = (rest, start, end, membrane, BENDING, warp, TIMES, DRAG, dt)
        potential = damping_potential(*args, boundary=boundary)
        gradient = damping_residual(*args, boundary=boundary).sum(axis=0).ravel()
        sheet = {"warp": warp, "boundary": boundary, "membrane": membrane}
        expected = np.empty((18, 18))
        for column in range(18):
            sides = []
            for sign in (1e-6, -1e-6):
                trial = end.copy()
                trial.flat[column] += sign
                sides.append(damping_residual(rest, start, trial, *args[3:], boundary=boundary).sum(axis=0).ravel())
            expected[:, column] = (sides[0] - sides[1]) / 2e-6
        for dtype, limit in ((wp.float64, 2e-8), (wp.float32, 2e-5)):
            with test.subTest(dtype=dtype.__name__, boundary=boundary, compressed=end is ends[1]):
                damped = element(device, dtype, rest, (*TIMES, *DRAG), **sheet)
                plain = element(device, dtype, rest, None, **sheet)
                results = {}
                for exact in (False, True):
                    damped.exact_tangent = plain.exact_tangent = exact
                    base = [a[0].astype(float) for a in plain.evaluate_host(start, end - start)]
                    full = [a[0].astype(float) for a in damped.evaluate_host(start, end - start, dt)]
                    np.testing.assert_array_equal(full[0], base[0])  # the elastic energies do not change
                    results[exact] = full[2] - base[2]
                    force, size = full[1] - base[1], np.linalg.norm(full[1]) + np.linalg.norm(base[1])
                    test.assertLess(np.linalg.norm(force - gradient), limit * size)
                    np.testing.assert_array_equal(damped.tangent.numpy()[0], damped.tangent.numpy()[0].T)
                np.testing.assert_allclose(damped.dissipation.numpy()[0], potential, rtol=limit)
                size = np.abs(damped.tangent.numpy()).max()
                np.testing.assert_allclose(results[True], expected, rtol=0, atol=20 * limit * size)
                test.assertGreater(np.linalg.eigvalsh(results[False]).min(), -20 * limit * size)
                if end is ends[1]:  # The projected form lacks the negative part of a compressing viscous stress.
                    test.assertGreater(np.abs(results[True] - results[False]).max(), 1e-3 * np.abs(expected).max())


def test_rest_tangent_is_the_scaled_stiffness(test, device):
    """At rest each damping matrix is its time over the time step times that response's stiffness."""
    rest, dt = folded_stencil(0.4), 0.004
    for times in ((0.03, 0.0), (0.0, 0.05), (0.03, 0.05)):
        with test.subTest(times=times):
            shell = element(device, wp.float64, rest, (*times, 0.0, 0.0))
            damped = shell.evaluate_host(rest, np.zeros((6, 3)), dt)[2][0].copy()
            membrane = element(device, wp.float64, rest, None)
            total = membrane.evaluate_host(rest)[2][0].copy()
            membrane.materials.assign(membrane.materials.numpy() * [1, 1, 0, 0])
            membrane.added.assign(membrane.added.numpy() * [1, 1, 1, 0, 0])
            stretch = membrane.evaluate_host(rest)[2][0].copy()
            expected = times[0] / dt * stretch + times[1] / dt * (total - stretch)
            np.testing.assert_allclose(damped - total, expected, rtol=0, atol=1e-10 * np.abs(damped).max())


def test_rigid_steps_are_not_damped(test, device):
    """A strained and bent face that only turns and moves feels no damping; drag always takes energy out."""
    rest, start, dt = folded_stencil(0.4), folded_stencil(0.9) * [1.2, 0.9, 1.0], 0.01
    c, s = np.cos(0.7), np.sin(0.7)
    turned = start @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    step = turned + np.array([0.3, -0.2, 0.1]) - start
    for damping, silent in (((*TIMES, 0.0, 0.0), True), ((0.0, 0.0, *DRAG), False)):
        shell = element(device, wp.float64, rest, damping)
        elastic = element(device, wp.float64, rest, None).evaluate_host(start, step)[1][0].copy()
        force = shell.evaluate_host(start, step, dt)[1][0] - elastic
        potentials = shell.dissipation.numpy()[0]
        if silent:
            # The same times on a step of this size that strains the face give forces of about the elastic ones.
            test.assertLess(np.abs(force).max(), 1e-11 * np.abs(elastic).max())
            test.assertLess(np.abs(potentials).max(), 1e-20)
        else:
            np.testing.assert_allclose(force @ step.ravel(), 3 * potentials[2], rtol=1e-12)
            test.assertGreater(potentials[2], 0.0)


def test_rounding_covers_the_damping_in_float32(test, device):
    """The FP32 error of the damped response changes between iterates of a step by no more than a few eps of the
    rounding bound, vertex by vertex: near the step start, at the end of a large step, and after a turn, whose large
    strain terms cancel. An error that is the same at every iterate does not keep a step from converging."""
    rest, (start, ends), dt = folded_stencil(0.4), moves(), 0.002
    rng, eps = np.random.default_rng(3), np.finfo(np.float32).eps
    start = start.astype(np.float32).astype(float)
    pair = [element(device, dtype, rest, (*TIMES, *DRAG)) for dtype in (wp.float32, wp.float64)]
    c, s, middle = np.cos(0.5), np.sin(0.5), start[:3].mean(axis=0)
    turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    turned = (start - middle) @ turn + middle - start
    for name, center in (("still", np.zeros((6, 3))), ("large", 0.1 * (ends[0] - start)), ("turned", turned)):
        errors = []
        for scale in (0.0, *[1e-6] * 8, *[1e-4] * 8):
            step = (center + scale * rng.standard_normal((6, 3))).astype(np.float32).astype(float)
            values = [shell.evaluate_host(start, step, dt)[1][0].astype(float) for shell in pair]
            bound = np.abs(values[0]) + pair[0].rounding.numpy()[0]
            errors.append(((values[0] - values[1]).reshape(6, 3), bound.astype(float).reshape(6, 3).max(axis=1)))
        with test.subTest(step=name):
            ratios = [np.abs(e - errors[0][0]).max(axis=1) / (eps * bound) for e, bound in errors[1:]]
            # Measured 1.04; 8 without the membrane part of the bound and 14 without the bending part.
            test.assertLess(np.max(ratios), 4.0)


def swinging(device, precision, *, dt, times=(0.0, 0.0), axis=1, amplitude=1e-6, **options):
    """One triangle with two held corners; its apex is a linear oscillator along each axis of the plane."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, 0.08, 0.0]])
    density, area = 0.2, 0.004
    mass = density * area / 3
    for i, point in enumerate(points):
        builder.add_particle(wp.vec3(*point), wp.vec3(), mass if i == 2 else 0.0)
    builder.add_triangle(0, 1, 2, tri_ke=40.0, tri_ka=30.0, tri_kd=0, tri_drag=0, tri_lift=0)
    item = SolverMonolithic.ClothInput(
        triangle_ids=(0,),
        bending=(1e-5, 2e-5),
        thickness=1e-3,
        surface_density=density,
        membrane_damping=times[0],
        bending_damping=times[1],
    )
    model = builder.finalize(device=device)
    solver = SolverMonolithic(model, cloth_inputs=(item,), precision=precision, friction_velocity_scale=1e-3, **options)
    source = model.state()
    velocity = np.zeros((3, 3), np.float32)
    stiffness = area / 0.08**2 * (40.0 if axis == 0 else 2 * 40.0 + 30.0)
    frequency = np.sqrt(stiffness / mass)
    velocity[2, axis] = amplitude * frequency
    source.particle_qd.assign(velocity)
    return (
        solver,
        solver.create_state(dt=dt, source=source),
        solver.create_control(),
        mass,
        stiffness,
        velocity[2, axis],
    )


def test_oscillator_follows_the_damped_recurrence(test, device):
    """The apex obeys the implicit Euler recurrence of ``m x'' + tau k x' + k x = 0`` step by step, and its decay
    approaches the damping ratio ``tau w / 2`` as the time step shrinks."""
    time, ratios = 4e-4, []
    for axis, dt in ((0, 2e-4), (1, 2e-4), (1, 1e-4), (1, 5e-5)):
        with test.subTest(axis=axis, dt=dt):
            solver, state, control, mass, k, v = swinging(device, "fp64", dt=dt, times=(time, 0.0), axis=axis)
            start = state.particle_q.numpy()[2, axis]
            x, lost, taken = 0.0, 0.0, 0.0
            for _ in range(round(0.01 / dt)):
                solver.step(state, state, control, dt=dt)
                test.assertTrue(solver.last_stats.converged)
                after = (mass / dt**2 * (x + dt * v) + time * k / dt * x) / (mass / dt**2 + time * k / dt + k)
                v, lost, x = (after - x) / dt, lost + time * k / dt * (after - x) ** 2, after
                taken += solver.get_cloth_dissipation(state)[0]["membrane"]
                test.assertAlmostEqual(state.particle_q.numpy()[2, axis] - start, x, delta=2e-10)
            test.assertAlmostEqual(taken, lost, delta=2e-3 * lost)
            if axis == 1:
                w = np.sqrt(k / mass)
                zeta = time * w / 2
                phase = w * np.sqrt(1 - zeta**2)
                exact = 1e-6 * w / phase * np.exp(-zeta * w * 0.01) * np.sin(phase * 0.01)
                ratios.append(abs(x - exact))
    # First order in the time step.
    test.assertGreater(ratios[0] / ratios[1], 1.6)
    test.assertGreater(ratios[1] / ratios[2], 1.7)


def test_time_step_may_change(test, device):
    """The damping and the reported energy follow the time step of each step, also in captured graphs. A state that
    no step has published reports nothing, although it moves."""
    time = 4e-4
    solver, state, control, mass, k, v = swinging(
        device, "fp64", dt=1e-4, times=(time, 0.0), pcg_mode="production", use_cuda_graph=wp.get_device(device).is_cuda
    )
    with test.assertRaisesRegex(ValueError, "No step has published this state"):
        solver.get_cloth_dissipation(state)
    start, x = state.particle_q.numpy()[2, 1], 0.0
    for dt in (1e-4, 4e-4, 1e-4, 2e-4, 2e-4, 4e-4):
        solver.step(state, state, control, dt=dt)
        test.assertTrue(solver.last_stats.converged)
        after = (mass / dt**2 * (x + dt * v) + time * k / dt * x) / (mass / dt**2 + time * k / dt + k)
        lost, v, x = time * k / dt * (after - x) ** 2, (after - x) / dt, after
        test.assertAlmostEqual(state.particle_q.numpy()[2, 1] - start, x, delta=2e-10)
        test.assertAlmostEqual(solver.get_cloth_dissipation(state)[0]["membrane"], lost, delta=2e-3 * lost)


def test_falling_sheet_reaches_its_terminal_speed(test, device):
    """A flat sheet dropped face down, and edge down, reaches sqrt(density g / k); both sheets share one solver."""
    density, dt, gravity, drag = 0.12, 5e-3, 9.81, (1.2, 0.4)
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            builder, inputs = newton.ModelBuilder(gravity=(0, 0, -gravity)), []
            for sheet, up in enumerate(((0, 1, 0), (0, 0, 1))):
                first, triangle = builder.particle_count, builder.tri_count
                for y, x in itertools.product((0.0, 0.1), (0.0, 0.1)):
                    point = np.array([x + 0.5 * sheet, 0, 0]) + y * np.array(up, dtype=float)
                    mass = density * 0.01 / 6 * (2 if x == y else 1)
                    builder.add_particle(wp.vec3(*point), wp.vec3(), mass)
                for face in ((0, 1, 3), (0, 3, 2)):
                    builder.add_triangle(
                        *(first + i for i in face), tri_ke=40.0, tri_ka=30.0, tri_kd=0, tri_drag=0, tri_lift=0
                    )
                inputs.append(
                    SolverMonolithic.ClothInput(
                        triangle_ids=(triangle, triangle + 1),
                        bending=(1e-5, 2e-5),
                        thickness=1e-3,
                        surface_density=density,
                        air_drag=drag,
                    )
                )
            model = builder.finalize(device=device)
            solver = SolverMonolithic(
                model, cloth_inputs=tuple(inputs), precision=precision, friction_velocity_scale=1e-3
            )
            state, control = solver.create_state(dt=dt), solver.create_control()
            speeds = np.zeros(2)
            for _ in range(200):
                solver.step(state, state, control, dt=dt)
                test.assertTrue(solver.last_stats.converged)
                # One implicit step of m v' = m g - k A v^2, solved exactly.
                a = np.array(drag) * dt / density
                speeds = (np.sqrt(1 + 4 * a * (speeds + dt * gravity)) - 1) / (2 * a)
            measured = -state.particle_qd.numpy()[:, 2].reshape(2, 4)
            limit = 1e-6 if precision == "fp64" else 1e-4
            np.testing.assert_allclose(measured, np.repeat(speeds[:, None], 4, axis=1), rtol=limit)
            np.testing.assert_allclose(speeds, np.sqrt(density * gravity / np.array(drag)), rtol=1e-3)
            power = [d["drag"] / dt for d in solver.get_cloth_dissipation(state)]
            np.testing.assert_allclose(power, density * 0.01 * gravity * speeds, rtol=1e-3)


def folded_sheet(device, **values):
    """A flat sheet of 2x2 cells held at two vertices of one edge."""
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    for y, x in itertools.product((0.0, 0.1, 0.2), repeat=2):
        builder.add_particle(wp.vec3(x, y, 0.0), wp.vec3(), 0.0)
    faces = [f for a in (0, 1, 3, 4) for f in ((a, a + 1, a + 4), (a, a + 4, a + 3))]
    for face in faces:
        builder.add_triangle(*face, tri_ke=50.0, tri_ka=20.0, tri_kd=0, tri_drag=0, tri_lift=0)
    mass = np.bincount(np.ravel(faces), minlength=9) * 0.2 * 0.005 / 3
    mass[:2] = 0
    builder.particle_mass[:] = mass.tolist()
    values = {
        "triangle_ids": tuple(range(8)),
        "bending": (1e-4, 2e-4),
        "thickness": 1e-3,
        "surface_density": 0.2,
    } | values
    return builder.finalize(device=device), SolverMonolithic.ClothInput(**values)


def test_zero_coefficients_change_nothing(test, device):
    """Zero times and drag keep the input's identity and every bit of the motion; any other value changes both."""
    results = []
    zeros = {"membrane_damping": 0, "bending_damping": 0.0, "air_drag": (0, 0.0)}
    for values in ({}, zeros, {"membrane_damping": 1e-3}, {"bending_damping": 1e-2}, {"air_drag": (0.5, 0.0)}):
        model, item = folded_sheet(device, **values)
        solver = SolverMonolithic(model, cloth_inputs=(item,), precision="fp32", friction_velocity_scale=1e-3)
        state, control = solver.create_state(dt=5e-3), solver.create_control()
        for _ in range(8):
            solver.step(state, state, control, dt=5e-3)
            test.assertTrue(solver.last_stats.converged)
        work = solver.get_cloth_dissipation(state)[0]
        test.assertEqual(solver._cloth_batch.objective.damping is None, not any(np.any(v) for v in values.values()))
        results.append((solver._materials.identity, state.particle_q.numpy().tobytes(), work))
    test.assertEqual(results[1], results[0])
    test.assertEqual(set(results[0][2].values()), {0.0})
    for (identity, motion, work), name in zip(results[2:], ("membrane", "bending", "drag"), strict=True):
        test.assertNotEqual(identity, results[0][0])
        test.assertNotEqual(motion, results[0][1])
        test.assertGreater(work.pop(name), 0.0)
        test.assertEqual(set(work.values()), {0.0})


def test_undamped_sheet_beside_a_damped_one(test, device):
    """Each sheet of a solver keeps its own coefficients: a woven damped sheet loses the same work alone as beside an
    isotropic undamped one. A tangent formed again for the same iterate is the one that the evaluation formed."""
    dt, density, works = 5e-3, 0.2, []
    plain = {"bending": (1e-4, 2e-4)}
    woven = {
        "membrane_stiffness": FILM,
        "bending": BENDING,
        "warp": (1.0, 0.0, 0.0),
        "membrane_damping": 2e-3,
        "bending_damping": 0.02,
        "air_drag": (1.0, 0.1),
    }
    for sheets in ((plain, woven), (woven,)):
        builder, inputs = newton.ModelBuilder(gravity=(0, 0, -9.81)), []
        for sheet, values in enumerate(sheets):
            for x, y, share in ((0.0, 0.0, 0), (0.1, 0.0, 1), (0.1, 0.1, 2), (0.0, 0.1, 0)):
                builder.add_particle(wp.vec3(x + sheet, y, 0.0), wp.vec3(), share * density * 0.005 / 3)
            ke, ka = (50.0, 20.0) if values is plain else (0.0, 0.0)
            for face in ((0, 1, 2), (0, 2, 3)):
                builder.add_triangle(
                    *(4 * sheet + i for i in face), tri_ke=ke, tri_ka=ka, tri_kd=0, tri_drag=0, tri_lift=0
                )
            ids = (2 * sheet, 2 * sheet + 1)
            inputs.append(
                SolverMonolithic.ClothInput(triangle_ids=ids, thickness=1e-3, surface_density=density, **values)
            )
        solver = SolverMonolithic(
            builder.finalize(device=device), cloth_inputs=inputs, precision="fp64", friction_velocity_scale=1e-3
        )
        state, control = solver.create_state(dt=dt), solver.create_control()
        for _ in range(4):
            solver.step(state, state, control, dt=dt)
            test.assertTrue(solver.last_stats.converged)
        works.append(solver.get_cloth_dissipation(state))
        batch = solver._cloth_batch
        formed = batch.objective.tangent.numpy().copy()
        batch.rebuild_tangent(batch.objective.exact_tangent)
        np.testing.assert_array_equal(batch.objective.tangent.numpy(), formed)
    (undamped, damped), (alone,) = works
    test.assertEqual(set(undamped.values()), {0.0})
    test.assertGreater(min(alone.values()), 0.0)
    for name, value in alone.items():
        test.assertAlmostEqual(damped[name], value, delta=1e-3 * value, msg=name)


def test_energy_balance_with_both_tangents(test, device):
    """Over the first 0.08 s of a fall from two held vertices the mechanical energy lost exceeds the reported energy by
    the numerical damping alone, which halves with the time step; both tangent forms give the same motion."""
    gaps = []
    for dt, tangent in ((4e-3, "projected"), (4e-3, "exact"), (2e-3, "projected")):
        model, item = folded_sheet(device, membrane_damping=2e-3, bending_damping=0.02, air_drag=(1.0, 0.1))
        solver = SolverMonolithic(
            model, cloth_inputs=(item,), precision="fp64", friction_velocity_scale=1e-3, cloth_search_tangent=tangent
        )
        state, control, objective = solver.create_state(dt=dt), solver.create_control(), solver._cloths[0].objective
        mass = model.particle_mass.numpy().astype(float)

        def energy(state=state, mass=mass, objective=objective):
            q, v = state.particle_q.numpy().astype(float), state.particle_qd.numpy().astype(float)
            return mass @ (9.81 * q[:, 2] + 0.5 * np.sum(v * v, axis=1)) + objective.energy.numpy().sum()

        work = 0.0
        for _ in range(round(0.08 / dt)):
            solver.step(state, state, control, dt=dt)
            test.assertTrue(solver.last_stats.converged)
            work += sum(solver.get_cloth_dissipation(state)[0].values())
        gaps.append((-energy() - work, state.particle_q.numpy().copy(), work))
    np.testing.assert_allclose(gaps[1][1], gaps[0][1], rtol=0, atol=1e-8)
    test.assertGreater(gaps[2][0], 0.0)
    test.assertGreater(gaps[0][0] / gaps[2][0], 1.7)
    test.assertLess(gaps[0][0] / gaps[2][0], 2.3)
    test.assertGreater(gaps[2][2], gaps[2][0])


class TestClothDamping(unittest.TestCase):
    def test_bad_inputs_are_named(self):
        for values in (
            {"membrane_damping": -1e-3},
            {"membrane_damping": np.nan},
            {"membrane_damping": (1e-3, 1e-3)},
            {"bending_damping": np.inf},
            {"bending_damping": None},
            {"air_drag": 1.0},
            {"air_drag": (1.0, -0.1)},
            {"air_drag": (1.0, 0.1, 0.0)},
        ):
            with self.subTest(values=values):
                model, item = folded_sheet("cpu", **values)
                with self.assertRaisesRegex(ValueError, rf"cloth_inputs\[0\] {next(iter(values))} requires"):
                    _MaterialInputs(model, [item])
        model, item = folded_sheet("cpu", air_drag=(1.0, 0.1))
        with self.assertRaisesRegex(ValueError, "no attributes for cloth damping"):
            export_materials_usd("unused.usda", model, cloth_inputs=[item])


for device in get_test_devices():
    for function in (
        test_element_matches_the_potential,
        test_rest_tangent_is_the_scaled_stiffness,
        test_rigid_steps_are_not_damped,
        test_rounding_covers_the_damping_in_float32,
        test_oscillator_follows_the_damped_recurrence,
        test_time_step_may_change,
        test_falling_sheet_reaches_its_terminal_speed,
        test_zero_coefficients_change_nothing,
        test_undamped_sheet_beside_a_damped_one,
        test_energy_balance_with_both_tangents,
    ):
        add_function_test(TestClothDamping, function.__name__, function, devices=[device])

if __name__ == "__main__":
    unittest.main(verbosity=2)
