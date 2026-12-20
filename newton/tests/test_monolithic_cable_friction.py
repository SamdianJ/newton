# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable friction through the production contact pool, with an independent planar oracle."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import iteration
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import L, R, cable_contact_solver, hairpin, strands


def sliding_fixture(mu, device="cpu", gap=0.0, **options):
    # The lower strand overhangs both ends. Each upper quadrature sample has one planar contact patch.
    x = L * np.arange(8)
    y = L * np.arange(-5, 13)
    upper = np.column_stack([x, 0 * x, 0 * x + 2 * R - 0.0004 + gap])
    lower = np.column_stack([y, 0 * y, 0 * y])
    ids = range(len(x))
    fixed = range(len(x), len(x) + len(y))
    solver, state = cable_contact_solver(
        np.vstack([upper, lower]),
        [ids, fixed],
        fixed=fixed,
        config={
            "self": False,
            "inter": True,
            "friction_coefficient": mu,
            "friction_velocity_scale": 0.01,
        },
        device=device,
        **options,
    )
    return solver, state, ids


class TestMonolithicCableFriction(unittest.TestCase):
    def test_lagged_planar_sliding(self):
        self.lagged_planar_sliding("cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_lagged_planar_sliding_cuda(self):
        self.lagged_planar_sliding("cuda:0")

    def lagged_planar_sliding(self, device):
        solver, state, ids = sliding_fixture(
            0.35, device, use_cuda_graph=device.startswith("cuda"), pcg_mode=SolverMonolithic.PCGMode.PRODUCTION
        )
        contact = solver._cable_contact
        contact.begin_step(state)
        dx = np.zeros_like(state.particle_q.numpy())
        steps = wp.zeros_like(state.particle_q)
        contact.evaluate(steps, 0.001)
        load = contact.summary.numpy()[2]
        self.assertGreater(load, 0.01)
        for dt, slip in [(0.001, 0.0), (0.001, 1e-6), (0.002, -1e-6), (0.001, 0.0001)]:
            dx[:] = [0.0003, 0.0007, -0.0002]  # A common translation produces no slip.
            dx[ids, 0] += slip
            steps.assign(dx)
            contact.evaluate(steps, dt)
            force = contact.pool.force.result.numpy().reshape(-1, 3)
            ratio = min(abs(slip) / (dt * 0.01), 1.0)
            expected = -np.sign(slip) * 0.35 * load * ratio * (2 - ratio)
            # Normal contact sums to zero along this overhanging planar track.
            self.assertAlmostEqual(force[ids, 0].sum(), expected, delta=1e-8)
            np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-11)
            r = abs(slip)
            e = dt * 0.01
            psi = r * r / e - r**3 / (3 * e**2) if r < e else r - e / 3
            self.assertAlmostEqual(contact.energy.numpy()[1], 0.35 * load * psi, delta=1e-12)

    def test_unloaded_pair_has_no_shear(self):
        solver, state, ids = sliding_fixture(0.7, gap=0.003)
        contact = solver._cable_contact
        contact.begin_step(state)
        dx = np.zeros_like(state.particle_q.numpy())
        dx[ids, 0] = 0.0001
        steps = wp.zeros_like(state.particle_q)
        steps.assign(dx)
        contact.evaluate(steps, 0.001)
        self.assertEqual(contact.energy.numpy()[1], 0.0)
        np.testing.assert_array_equal(contact.pool.force.result.numpy(), 0.0)

    def test_self_contact_and_tangent(self):
        points, chains = hairpin()
        solver, state = cable_contact_solver(
            points, chains, config={"self": True, "inter": False, "friction_coefficient": 0.35}
        )
        contact = solver._cable_contact
        contact.begin_step(state)
        steps = wp.zeros_like(state.particle_q)
        dx = np.zeros_like(state.particle_q.numpy())
        # Slide the back leg within the smooth near-stick region.
        dx[len(points) // 2 + 1 :, 0] = 2e-6
        steps.assign(dx)
        contact.evaluate(steps, 0.001)
        self.assertGreater(contact.energy.numpy()[1], 0.0)
        candidates = contact.pool.candidates
        count = int(candidates.count.numpy()[0])
        k = candidates.support_counts.numpy()[:count]
        factors = candidates.factors.numpy()[:count, 1:]
        weights = candidates.weights.numpy()[:count, 1:]
        columns = candidates.columns.numpy()[:count]
        self.assertTrue((weights >= 0).all())
        direction = np.random.default_rng(28).normal(size=dx.shape)
        dofs = contact.rows.numpy()
        rowdir = np.zeros(solver._layout.scalar_dof_count)
        for d, row in zip(direction, dofs, strict=True):
            if row >= 0:
                rowdir[row : row + 3] = d
        curvature = sum(
            np.dot(w, (f[:, :n] @ rowdir[col[:n]]) ** 2)
            for n, f, w, col in zip(k, factors, weights, columns, strict=True)
        )

        def energy(h):
            steps.assign(dx + h * direction)
            contact.evaluate(steps, 0.001)
            return float(contact.energy.numpy()[1])

        h = 1e-9
        fd = (energy(h) - 2 * energy(0) + energy(-h)) / h**2
        self.assertGreater(curvature, 0.0)
        self.assertAlmostEqual(curvature, fd, delta=1e-4 * curvature)

    def published_slide(self, precision, *, device="cpu", dt=0.001, speed=0.1, mu=0.35, v_s=0.01):
        """One step of the upper strand sliding at ``speed`` along the fixed one, against its analytic solution.

        A uniform slide along the straight fixed strand involves only friction in x (internal forces vanish,
        the lagged normals are along z), so implicit Euler with the regularized law gives the end velocity:
        m (v - v0) = -dt mu N x (2 - x), x = v / v_s < 1, with N the summed lagged patch load.
        """
        solver, state, ids = sliding_fixture(mu, device=device, precision=precision)
        v = np.zeros_like(state.particle_q.numpy())
        v[ids, 0] = speed
        state.particle_qd.assign(v)
        solver.reset_state(state, dt=dt)
        contact = solver._cable_contact
        contact.begin_step(state)
        load = float(np.linalg.norm(contact.lag_load.numpy().astype(np.float64), axis=1).sum())
        mass = float(solver.model.particle_mass.numpy().astype(np.float64)[list(ids)].sum())
        c = dt * mu * load / mass
        x = ((2 * c + v_s) - np.sqrt((2 * c + v_s) ** 2 - 4 * c * speed)) / (2 * c)
        self.assertLess(x, 1.0, "the analytic end state must be regularized stick")
        solver.step(state, state, solver.create_control(), dt=dt)
        stats = solver.last_stats
        self.assertFalse(stats.rolled_back, f"{stats.status.value}: {stats.failure_reason}")
        diag = solver.get_cable_contact_diagnostics(state)
        self.assertTrue(diag["force_valid"])
        force = float(diag["particle_force_N"][ids, 0].astype(np.float64).sum())
        velocity = float(state.particle_qd.numpy()[ids, 0].astype(np.float64).mean())
        return force, velocity, -mu * load * x * (2 - x), x * v_s

    def test_published_sliding_force_and_zero_identity(self):
        force, velocity, expected_force, expected_velocity = self.published_slide(SolverMonolithic.Precision.FP64)
        self.assertLess(force, -0.01)
        self.assertLess(velocity, 0.09)
        self.assertAlmostEqual(force, expected_force, delta=0.01 * abs(expected_force))
        self.assertAlmostEqual(velocity, expected_velocity, delta=0.01 * expected_velocity)
        points, chains = hairpin()
        old, _ = cable_contact_solver(points, chains, config={"self": True})
        zero, _ = cable_contact_solver(points, chains, config={"self": True, "friction_coefficient": 0.0})
        np.testing.assert_array_equal(old._cable_contact.identity, zero._cable_contact.identity)

    def test_published_sliding_force_fp32_completes(self):
        """The FP32 slide publishes a valid state without a rollback; its accuracy is checked below."""
        self.published_slide(SolverMonolithic.Precision.FP32)

    def published_sliding_force_fp32(self, device):
        """P9f-TAU-01: the FP32 contact rows' rounding multiplied the contact's rounding length by the whole row, so
        a state far from the solution was accepted (+0.130 N against the analytic -0.073 N at f62ab265a)."""
        force, velocity, expected_force, expected_velocity = self.published_slide(
            SolverMonolithic.Precision.FP32, device=device
        )
        self.assertAlmostEqual(force, expected_force, delta=0.1 * abs(expected_force))
        self.assertAlmostEqual(velocity, expected_velocity, delta=0.1 * expected_velocity)

    def test_published_sliding_force_fp32(self):
        self.published_sliding_force_fp32("cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_published_sliding_force_fp32_cuda(self):
        self.published_sliding_force_fp32("cuda:0")


def _rowdir(solver, contact, direction):
    rowdir = np.zeros(solver._layout.scalar_dof_count)
    for d, row in zip(direction, contact.rows.numpy(), strict=True):
        if row >= 0:
            rowdir[row : row + 3] = d
    return rowdir


def _curvature(contact, rowdir):
    """Direction curvature of the assembled contact tangent: sum over candidates of w * (f . d)^2."""
    c = contact.pool.candidates
    count = int(c.count.numpy()[0])
    k, f, w, col = (a.numpy()[:count] for a in (c.support_counts, c.factors, c.weights, c.columns))
    return float(sum(np.dot(wi, (fi[:, :n] @ rowdir[ci[:n]]) ** 2) for n, fi, wi, ci in zip(k, f, w, col, strict=True)))


def _per_sample(contact):
    """Per sample: net normal force on its edge (candidate slots 0 and 1) and the summed lagged loads."""
    c = contact.pool.candidates
    count = int(c.count.numpy()[0])
    pairs = contact.pairs.numpy()[:count]
    # The first twelve force entries are the four particles (sample edge a, b; target segment c, d).
    forces = c.forces.numpy()[:count].reshape(count, -1)[:, :12].reshape(count, 4, 3)
    lag = np.linalg.norm(contact.lag_load.numpy()[:count], axis=1)
    net, total, patches = {}, {}, {}
    for (sample, _target, _kind, _), force, load in zip(pairs, forces, lag, strict=True):
        net[sample] = net.get(sample, 0.0) + force[0] + force[1]
        total[sample] = total.get(sample, 0.0) + load
        patches[sample] = patches.get(sample, 0) + int(load > 0)
    return net, total, patches


class TestMonolithicCableFrictionGaps(unittest.TestCase):
    """P9f PR1: the review gaps of the ported friction (finite differences, near-zero slip, patches, refresh)."""

    def test_residual_is_the_energy_gradient(self):
        """FP64 central differences of normal plus friction energy match the residual in random directions."""
        rng = np.random.default_rng(7)
        for name, (solver, state, ids) in (
            ("planar", sliding_fixture(0.35)),
            ("hairpin", (*cable_contact_solver(*hairpin(), config={"self": True, "friction_coefficient": 0.35}), None)),
        ):
            contact = solver._cable_contact
            contact.begin_step(state)
            steps = wp.zeros_like(state.particle_q)
            free = contact.rows.numpy()[:, None] >= 0  # fixed particles have no residual rows and do not move
            base = rng.normal(scale=2e-6, size=state.particle_q.numpy().shape) * free
            if ids is not None:
                base[list(ids), 0] += 1e-5  # slip near the falloff v_s * dt = 1e-5 m
            for trial in range(3):
                direction = rng.normal(size=base.shape) * free
                rowdir = _rowdir(solver, contact, direction)

                def energy(h, direction=direction, steps=steps, base=base, contact=contact):
                    steps.assign(base + h * direction)
                    contact.evaluate(steps, 0.001)
                    values = contact.energy.numpy()
                    return float(values[0] + values[1])

                steps.assign(base)
                contact.evaluate(steps, 0.001)
                slope = float(contact.pool.residual.result.numpy() @ rowdir)
                h = 1e-9
                fd = (energy(h) - energy(-h)) / (2 * h)
                with self.subTest(case=name, trial=trial):
                    self.assertGreater(abs(slope), 0.0)
                    self.assertAlmostEqual(slope, fd, delta=1e-6 * abs(slope) + 1e-12)

    def test_fp32_near_zero_slip_is_finite_and_continuous(self):
        solver, state, ids = sliding_fixture(0.35, precision=SolverMonolithic.Precision.FP32)
        contact = solver._cable_contact
        contact.begin_step(state)
        steps = wp.zeros_like(state.particle_q)
        direction = np.random.default_rng(3).normal(size=state.particle_q.numpy().shape)
        rowdir = _rowdir(solver, contact, direction)
        curvature, residual = {}, {}
        for slip in (0.0, 1e-12, 1e-10, 1e-8):
            dx = np.zeros_like(state.particle_q.numpy())
            dx[list(ids), 0] = slip
            steps.assign(dx)
            contact.evaluate(steps, 0.001)
            values = contact.energy.numpy()
            r = contact.pool.residual.result.numpy()
            self.assertTrue(np.isfinite(values).all() and np.isfinite(r).all(), slip)
            residual[slip] = r
            curvature[slip] = _curvature(contact, rowdir)
        # The tangent is isotropic in the tangent plane at zero slip, so the fallback axis does not jump.
        self.assertAlmostEqual(curvature[1e-12], curvature[0.0], delta=1e-4 * curvature[0.0])
        self.assertAlmostEqual(curvature[1e-10], curvature[0.0], delta=1e-4 * curvature[0.0])
        # The friction residual vanishes linearly with the slip: no jump at zero.
        friction = {s: np.linalg.norm(residual[s] - residual[0.0]) for s in (1e-10, 1e-8)}
        self.assertLess(friction[1e-10], 1e-3 * friction[1e-8] + 1e-12)

    def test_patch_load_counts_a_straight_polyline_once(self):
        """A sample over a straight multi-segment target: its patch load is the A' net normal force exactly."""
        # The second cable lies along the first, shifted by a third of an edge: the first cable's samples lie
        # under segment interiors, shared vertices and the target's end.
        points, chains = strands(overlap=0.0004, shift=L / 3)
        solver, state = cable_contact_solver(
            points, chains, config={"self": False, "inter": True, "friction_coefficient": 0.35}
        )
        contact = solver._cable_contact
        contact.begin_step(state)
        contact.evaluate(wp.zeros_like(state.particle_q), 0.001)
        net, total, patches = _per_sample(contact)
        loaded = [s for s in net if total[s] > 0]
        self.assertGreater(len(loaded), 2)
        for sample in loaded:
            with self.subTest(sample=int(sample)):
                self.assertEqual(patches[sample], 1)
                self.assertAlmostEqual(np.linalg.norm(net[sample]), total[sample], delta=1e-9 * total[sample])

    def test_patch_load_on_a_bent_target(self):
        """On a gently bent target the single patch carries the A' load to within the bend's cosine."""
        count = 12
        angle = np.radians(3.0) * (np.arange(count) - 5.5)
        lower = np.column_stack([0.07 * np.sin(angle), np.zeros(count), 0.07 * (1 - np.cos(angle))])
        upper = np.column_stack([np.zeros(count), (np.arange(count) - 5.5) * L, np.full(count, 2 * R - 0.0004)])
        points = np.vstack([lower, upper])
        solver, state = cable_contact_solver(
            points, [range(count), range(count, 2 * count)], config={"self": False, "friction_coefficient": 0.35}
        )
        contact = solver._cable_contact
        contact.begin_step(state)
        contact.evaluate(wp.zeros_like(state.particle_q), 0.001)
        net, total, patches = _per_sample(contact)
        loaded = [s for s in net if total[s] > 0]
        self.assertGreater(len(loaded), 0)
        for sample in loaded:
            with self.subTest(sample=int(sample)):
                self.assertEqual(patches[sample], 1)
                self.assertAlmostEqual(np.linalg.norm(net[sample]), total[sample], delta=0.01 * total[sample])

    def test_disconnected_strands_of_one_cable_are_separate_patches(self):
        """A cable pressed between both legs of one hairpin gets one patch per leg, with opposite normals."""
        points, _ = hairpin(overlap=-2 * R + 0.0004)  # legs 4R - 0.4 mm apart
        legs = points[:, 0].max()
        x = np.arange(0.2 * legs, 0.8 * legs, L)
        middle = np.column_stack([x, np.zeros(len(x)), np.full(len(x), 2 * R - 0.0002)])
        # Inter-cable pairs are one-sided: samples of the first cable query the second, so the hairpin goes second.
        solver, state = cable_contact_solver(
            np.vstack([middle, points]),
            [range(len(x)), range(len(x), len(x) + len(points))],
            config={"self": False, "inter": True, "friction_coefficient": 0.35},
        )
        contact = solver._cable_contact
        contact.begin_step(state)
        contact.evaluate(wp.zeros_like(state.particle_q), 0.001)
        c = int(contact.pool.candidates.count.numpy()[0])
        pairs, loads = contact.pairs.numpy()[:c], contact.lag_load.numpy()[:c]
        by_sample = {}
        for (sample, _target, _kind, _), load in zip(pairs, loads, strict=True):
            if np.linalg.norm(load) > 0:
                by_sample.setdefault(sample, []).append(load)
        two = [loads for loads in by_sample.values() if len(loads) == 2]
        self.assertGreater(len(two), 0, by_sample)
        for a, b in two:
            self.assertLess(np.dot(a, b), 0.0)

    def test_lagged_patches_survive_a_mid_step_refresh(self):
        """A refresh at a moved iterate keeps every common pair's lagged load and coordinate bit for bit."""
        solver, state, ids = sliding_fixture(0.35)
        contact = solver._cable_contact
        contact.begin_step(state)

        def lagged():
            c = int(contact.pool.candidates.count.numpy()[0])
            keys = [tuple(p[:3]) for p in contact.pairs.numpy()[:c]]
            frozen = (contact.lag_load, contact.lag_bary)
            return dict(zip(keys, zip(*(a.numpy()[:c].tolist() for a in frozen), strict=True), strict=True))

        before = lagged()
        moved = state.particle_q.numpy().copy()
        moved[list(ids), 0] += 0.002
        moved[list(ids), 2] += 0.0001
        contact.refresh(wp.array(moved, dtype=state.particle_q.dtype, device=state.particle_q.device))
        after = lagged()
        common = set(before) & set(after)
        self.assertGreater(len(common), 0)
        # Every loaded patch stays a candidate, so the friction remains one potential across refreshes.
        loaded = {key for key, (load, _) in before.items() if any(load)}
        self.assertGreater(len(loaded), 0)
        self.assertLessEqual(loaded, set(after))
        for key in common:
            self.assertEqual(before[key], after[key], key)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph capture needs CUDA")
    def test_step_size_change_reuses_the_graph_cuda(self):
        """Three step sizes reuse one captured response graph and match eager evaluation bit for bit.

        Each step size evaluates an iterate, a trial and a reversed iterate, so the exact and the majorized
        tangent weights are compared as well.
        """
        graph, state, ids = sliding_fixture(
            0.35, "cuda:0", use_cuda_graph=True, pcg_mode=SolverMonolithic.PCGMode.PRODUCTION
        )
        eager, eager_state, _ = sliding_fixture(0.35, "cuda:0", pcg_mode=SolverMonolithic.PCGMode.PRODUCTION)
        for solver, s in ((graph, state), (eager, eager_state)):
            solver._cable_contact.begin_step(s)
        results = {}
        for name, solver, s in (("graph", graph, state), ("eager", eager, eager_state)):
            contact = solver._cable_contact
            steps = wp.zeros_like(s.particle_q)  # one buffer: the graph is keyed on its address
            results[name] = []
            for dt in (0.001, 0.0005, 0.002):
                for slip, build_tangent in ((3e-5, True), (0.0, False), (-3e-5, True)):
                    if build_tangent:
                        contact.accept_iterate()
                    dx = np.zeros_like(s.particle_q.numpy())
                    dx[list(ids), 0] = slip
                    steps.assign(dx)
                    contact.evaluate(steps, dt, build_tangent)
                    c = contact.pool.candidates
                    count = int(c.count.numpy()[0])
                    # Candidate slots fill in device order: compare the weights by pair, not by slot.
                    keys = contact.pairs.numpy()[:count, :3]
                    order = np.lexsort(keys.T[::-1])
                    results[name].append(
                        (
                            contact.energy.numpy().copy(),
                            contact.pool.residual.result.numpy().copy(),
                            keys[order],
                            c.weights.numpy()[:count][order],
                        )
                    )
        self.assertEqual(graph._cable_contact.graphs.captures["cable_contact_response"], 1)
        majorized = results["eager"][2][3][:, 1:]
        self.assertTrue(np.any(majorized[:, 0] > 0) and np.allclose(majorized[:, 0], majorized[:, 1], rtol=1e-12))
        for g, e in zip(results["graph"], results["eager"], strict=True):
            for a, b in zip(g, e, strict=True):
                np.testing.assert_array_equal(a, b)

    def test_friction_energy_counts_as_conservative(self):
        """Within a step the lagged friction is a potential: the energy acceptance is variational."""
        solver, state, ids = sliding_fixture(0.35)
        self.assertTrue(solver._conservative_energy())
        velocity = np.zeros_like(state.particle_q.numpy())
        velocity[list(ids), 0] = 0.02
        state.particle_qd.assign(velocity)
        solver.reset_state(state, dt=0.001)
        solver.step(state, state, solver.create_control(), dt=0.001)
        stats = solver.last_stats
        self.assertEqual(stats.variational["energy_acceptance"], "variational")
        trials = stats.variational["trials"]
        self.assertGreater(len(trials), 0)
        self.assertTrue(all(t["slope"] is not None and t["Armijo"] is not None for t in trials), trials[0])

    def test_invalid_step_size_is_rejected(self):
        solver, state, _ = sliding_fixture(0.35)
        contact = solver._cable_contact
        contact.begin_step(state)
        steps = wp.zeros_like(state.particle_q)
        for dt in (0.0, -0.001, float("nan")):
            with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "dt = "):
                contact.evaluate(steps, dt)

    def test_tangent_majorizes_only_where_the_slip_reversed(self):
        """Exact tangent unless a patch's slip points against its slip at the previous Newton iterate.

        An evaluation with a tangent is the current iterate; only an accepted trial moves it to the previous
        one, so trials, rejected or not, change nothing and re-evaluating an iterate (the final validation)
        reproduces its tangent. Beyond the falloff f = v_s dt the exact Hessian has no curvature along the slip;
        a reversed patch uses the across weight along the slip too, in stick and slide alike. The history is per
        particle, so a refresh that rebuilds the candidates keeps it; a new step starts it over.
        """
        f, dt = 1e-5, 0.001
        solver, state, ids = sliding_fixture(0.35)
        contact = solver._cable_contact
        steps = wp.zeros_like(state.particle_q)

        def evaluate(slip, *, build_tangent=True):
            dx = np.zeros_like(state.particle_q.numpy())
            dx[list(ids), 0] = slip
            steps.assign(dx)
            contact.evaluate(steps, dt, build_tangent)
            count = int(contact.pool.candidates.count.numpy()[0])
            loaded = np.linalg.norm(contact.lag_load.numpy()[:count], axis=1) > 0
            self.assertGreater(int(loaded.sum()), 0)
            return contact.pool.candidates.weights.numpy()[:count, 1:][loaded]

        def rejected_trials():
            evaluate(7 * f, build_tangent=False)
            evaluate(-3 * f, build_tangent=False)

        def iterate(slip):
            rejected_trials()  # the line search that reached this iterate
            contact.accept_iterate()
            return evaluate(slip)

        def assert_exact(weights, r):
            # Exact Hessian: along 2 cap (1 - r) / f in stick, 0 in slide; across cap (2 - r) / f or cap / rho.
            along = 2 * (1 - r) / (2 - r) if r < 1 else 0.0
            np.testing.assert_allclose(weights[:, 0], along * weights[:, 1], rtol=1e-12, atol=0.0)

        def assert_majorized(weights):
            self.assertTrue((weights[:, 1] > 0).all())
            np.testing.assert_allclose(weights[:, 0], weights[:, 1], rtol=1e-12)

        contact.begin_step(state)
        with self.subTest(case="first iterate"):
            assert_exact(evaluate(4 * f), 4.0)
        with self.subTest(case="reversed in slide"):
            assert_majorized(iterate(-4 * f))
        with self.subTest(case="same iterate again"):
            assert_majorized(evaluate(-4 * f))
        with self.subTest(case="same iterate after rejected trials"):
            rejected_trials()
            assert_majorized(evaluate(-4 * f))
        with self.subTest(case="kept direction into stick"):
            assert_exact(iterate(-0.5 * f), 0.5)
        with self.subTest(case="reversed in stick"):
            assert_majorized(iterate(0.5 * f))  # the across weight cap (2 - r) / f along the slip as well
        with self.subTest(case="across a refresh"):
            count = int(contact.pool.candidates.count.numpy()[0])
            order = contact.pairs.numpy()[:count, :3].tolist()
            moved = state.particle_q.numpy().copy()
            moved[list(ids), 0] += 0.003
            contact.refresh(wp.array(moved, dtype=state.particle_q.dtype, device=state.particle_q.device))
            count = int(contact.pool.candidates.count.numpy()[0])
            self.assertNotEqual(contact.pairs.numpy()[:count, :3].tolist(), order)
            assert_majorized(iterate(-0.5 * f))
        with self.subTest(case="next step"):
            # The history holds +0.5 f (previous) and -0.5 f (iterate); a new step forgets both.
            contact.begin_step(state)
            assert_exact(evaluate(-4 * f), 4.0)

    def test_reversal_is_measured_on_the_tangential_relative_slip(self):
        """The previous slip is sample minus target at the patch, with its normal part removed."""
        f, dt = 1e-5, 0.001
        points, chains = strands()
        lower, upper = list(chains[0]), list(chains[1])
        solver, state = cable_contact_solver(
            points, chains, config={"self": False, "inter": True, "friction_coefficient": 0.35}
        )
        contact = solver._cable_contact
        steps = wp.zeros_like(state.particle_q)

        def iterate(sample_dx, target_dx):
            contact.accept_iterate()
            dx = np.zeros_like(state.particle_q.numpy())
            dx[lower], dx[upper] = sample_dx, target_dx  # inter-cable samples belong to the first (lower) cable
            steps.assign(dx)
            contact.evaluate(steps, dt)
            count = int(contact.pool.candidates.count.numpy()[0])
            loaded = np.linalg.norm(contact.lag_load.numpy()[:count], axis=1) > 0
            self.assertGreater(int(loaded.sum()), 2)
            return contact.pool.candidates.weights.numpy()[:count, 1:][loaded]

        def exact_slide(weights):  # tangential slips beyond f: no curvature along the slip
            np.testing.assert_array_equal(weights[:, 0], 0.0)
            self.assertTrue((weights[:, 1] > 0).all())

        contact.begin_step(state)
        exact_slide(iterate([2 * f, 0, 0], [0, 0, 0]))
        with self.subTest(case="target overtakes the sample"):
            weights = iterate([2 * f, 0, 0], [6 * f, 0, 0])
            np.testing.assert_allclose(weights[:, 0], weights[:, 1], rtol=1e-12)
        contact.begin_step(state)
        exact_slide(iterate([2 * f, 0, -50 * f], [0, 0, 0]))
        with self.subTest(case="only the normal part reverses"):
            exact_slide(iterate([3 * f, 0, 50 * f], [0, 0, 0]))

    def test_majorized_tangent_bounds_the_friction_energy(self):
        """At a reversed patch the assembled friction quadratic bounds the friction energy from above."""
        solver, state, ids = sliding_fixture(0.35)
        contact = solver._cable_contact
        contact.begin_step(state)
        steps = wp.zeros_like(state.particle_q)
        base = np.zeros_like(state.particle_q.numpy())
        for slip in (4e-5, -4e-5):  # f = v_s dt = 1e-5 m; the second iterate reverses every patch
            contact.accept_iterate()
            base[list(ids), 0] = slip
            steps.assign(base)
            contact.evaluate(steps, 0.001)
        c = contact.pool.candidates
        count = int(c.count.numpy()[0])
        # Copies: on the CPU numpy() is a view, and the energy probes below rewrite the weights.
        k, f, w, col = (a.numpy()[:count].copy() for a in (c.support_counts, c.factors, c.weights, c.columns))
        loaded = np.linalg.norm(contact.lag_load.numpy()[:count], axis=1) > 0
        np.testing.assert_allclose(w[loaded, 1], w[loaded, 2], rtol=1e-12)
        free = contact.rows.numpy()[:, None] >= 0
        rng = np.random.default_rng(11)

        def friction(dx):
            steps.assign(base + dx)
            contact.evaluate(steps, 0.001, build_tangent=False)
            return float(contact.energy.numpy()[1])

        e0 = friction(np.zeros_like(base))
        for trial in range(5):
            d = rng.normal(scale=3e-5, size=base.shape) * free
            rowdir = _rowdir(solver, contact, d)
            quadratic = sum(
                np.dot(wi[1:], (fi[1:, :n] @ rowdir[ci[:n]]) ** 2) for n, fi, wi, ci in zip(k, f, w, col, strict=True)
            )
            h = 1e-9
            slope = (friction(h * d) - friction(-h * d)) / (2 * h)
            with self.subTest(trial=trial):
                self.assertLessEqual(friction(d), e0 + slope + 0.5 * quadratic + 1e-15)


def pulled_strand(precision, pull_ratio, *, device="cpu", steps=60, dt=1e-3, mu=0.35, v_s=0.01):
    """An upper cable resting on a fixed lower one under gravity, pulled along x by ``pull_ratio * mu * N``.

    Returns the upper cable's mean x speed over the second half of the run, the friction limit speed scale and
    the analytic acceleration (F - mu N) / m when sliding.
    """
    # Start just touching: a 0.4 mm overlap pushes with ~40 N/m against a ~0.15 N/m weight and throws the cable off.
    points, chains = strands(count=12, overlap=0.0)
    lower, upper = list(chains[0]), list(chains[1])
    solver, state = cable_contact_solver(
        points,
        chains,
        fixed=lower,
        gravity=(0.0, 0.0, -9.81),
        config={"self": False, "inter": True, "friction_coefficient": mu, "friction_velocity_scale": v_s},
        device=device,
        precision=precision,
    )
    mass = solver.model.particle_mass.numpy().astype(np.float64)
    weight = float(mass[upper].sum()) * 9.81
    force = np.zeros_like(state.particle_q.numpy())
    force[upper, 0] = pull_ratio * mu * weight * mass[upper] / mass[upper].sum()
    control = solver.create_control()
    # Settle quasi-statically onto the lower cable (velocity zeroed after each step), then pull from rest.
    for _ in range(40):
        solver.step(state, state, control, dt=dt)
        if solver.last_stats.rolled_back:
            return None, f"settle: {solver.last_stats.status.value}: {solver.last_stats.failure_reason}"
        state.particle_qd.zero_()
        solver.reset_state(state, dt=dt)
    x = []
    for _ in range(steps):
        state.particle_f.assign(force)
        solver.step(state, state, control, dt=dt)
        stats = solver.last_stats
        if stats.rolled_back:
            return None, f"{stats.status.value}: {stats.failure_reason}"
        x.append(state.particle_q.numpy()[upper, 0].astype(np.float64).mean())
    x = np.asarray(x)
    t = dt * np.arange(1, steps + 1)
    half = slice(steps // 2, steps)
    return {
        "speed": float(np.polyfit(t[half], x[half], 1)[0]),
        "x": x,
        "t": t,
        "weight": weight,
        "mass": float(mass[upper].sum()),
    }, None


class TestMonolithicCableFrictionPull(unittest.TestCase):
    """Small integration: a pulled cable creeps below the friction limit and slides above it."""

    def creep(self, device):
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            with self.subTest(precision=precision.value):
                result, error = pulled_strand(precision, 0.5, device=device)
                self.assertIsNone(error, error)
                bound = 0.01 * (1 - np.sqrt(1 - 0.5))  # steady regularized creep speed at half the limit
                self.assertGreater(result["speed"], 0.0)
                self.assertLess(result["speed"], 1.2 * bound)

    def slides(self, precision, device):
        result, error = pulled_strand(precision, 1.5, steps=80, device=device)
        self.assertIsNone(error, error)
        accel = 0.5 * 0.35 * result["weight"] / result["mass"]  # (F - mu N) / m with F = 1.5 mu N
        half = slice(40, 80)
        fitted = 2 * np.polyfit(result["t"][half], result["x"][half], 2)[0]
        self.assertAlmostEqual(fitted, accel, delta=0.1 * accel)

    def completes(self, precision, device):
        _, error = pulled_strand(precision, 1.5, steps=80, device=device)
        self.assertIsNone(error, error)

    def test_creep_below_the_limit(self):
        self.creep("cpu")

    def test_slide_above_the_limit_fp64(self):
        self.slides(SolverMonolithic.Precision.FP64, "cpu")

    def test_slide_above_the_limit_fp32_completes(self):
        """The FP32 slide runs without a rollback; its accuracy is checked below."""
        self.completes(SolverMonolithic.Precision.FP32, "cpu")

    def test_slide_above_the_limit_fp32(self):
        """P9f-TAU-01: the FP32 row tolerance of contact rows was inflated by the contact-raised coordinates, so
        these small pulls were accepted at iteration 0 and the cable did not move."""
        self.slides(SolverMonolithic.Precision.FP32, "cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_creep_below_the_limit_cuda(self):
        self.creep("cuda:0")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_slide_above_the_limit_fp64_cuda(self):
        self.slides(SolverMonolithic.Precision.FP64, "cuda:0")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_slide_above_the_limit_fp32_completes_cuda(self):
        self.completes(SolverMonolithic.Precision.FP32, "cuda:0")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_slide_above_the_limit_fp32_cuda(self):
        self.slides(SolverMonolithic.Precision.FP32, "cuda:0")


def pressed_pull(
    precision, pull_ratio, *, device="cpu", steps=3, settle=20, speed=0.0, dt=1e-3, mu=0.35, v_s=0.01, press=3.5
):
    """An upper cable pressed onto a fixed lower one by ``press`` newtons, settled, given the x velocity ``speed``,
    then pulled along x by ``pull_ratio * mu * press``; returns the solver statistics of each pulled step.

    The friction stiffness mu press dt / (v_s m) is about a hundred times the inertia, so just above the limit
    every patch starts a step sliding and ends it barely sliding, close to the edge of the stick zone.
    """
    points, chains = strands(count=12, overlap=0.0)
    lower, upper = list(chains[0]), list(chains[1])
    solver, state = cable_contact_solver(
        points,
        chains,
        fixed=lower,
        config={"self": False, "inter": True, "friction_coefficient": mu, "friction_velocity_scale": v_s},
        device=device,
        precision=precision,
        newton_max_iterations=10,  # the solver default; the helper otherwise raises it to 20
    )
    mass = solver.model.particle_mass.numpy().astype(np.float64)[upper]
    force = np.zeros_like(state.particle_q.numpy())
    force[upper, 2] = -press * mass / mass.sum()
    control = solver.create_control()
    for _ in range(settle):  # quasi-static: velocity zeroed after each step
        state.particle_f.assign(force)
        solver.step(state, state, control, dt=dt)
        state.particle_qd.zero_()
        solver.reset_state(state, dt=dt)
    if speed:
        velocity = state.particle_qd.numpy()
        velocity[upper, 0] = speed
        state.particle_qd.assign(velocity)
        solver.reset_state(state, dt=dt)
    force[upper, 0] = pull_ratio * mu * press * mass / mass.sum()
    stats = []
    for _ in range(steps):
        state.particle_f.assign(force)
        solver.step(state, state, control, dt=dt)
        stats.append(solver.last_stats)
        if stats[-1].rolled_back:
            break
    return stats


class TestMonolithicCableFrictionNearLimit(unittest.TestCase):
    """Just above the friction limit, each step converges within the default Newton budget.

    Majorizing every patch that started the step sliding needed 40 or more iterations at 1.05 and 1.2 mu N in
    FP64 (linear rate near the stick zone); the exact tangent takes 6 to 9, as does the current rule, which
    leaves these patches exact because their slip keeps its direction.
    """

    def converges(self, device):
        for ratio in (1.05, 1.2):
            for step, stats in enumerate(pressed_pull(SolverMonolithic.Precision.FP64, ratio, device=device)):
                with self.subTest(device=device, ratio=ratio, step=step):
                    self.assertTrue(
                        stats.converged, f"{stats.status.value} after {stats.nonlinear_iterations} iterations"
                    )

    def completes(self, device):
        for ratio in (1.05, 1.2):
            for step, stats in enumerate(pressed_pull(SolverMonolithic.Precision.FP32, ratio, device=device)):
                with self.subTest(device=device, ratio=ratio, step=step):
                    self.assertFalse(stats.rolled_back, f"{stats.status.value}: {stats.failure_reason}")

    def test_pull_just_above_the_limit_converges(self):
        self.converges("cpu")

    def test_pull_just_above_the_limit_fp32_completes(self):
        self.completes("cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_pull_just_above_the_limit_converges_cuda(self):
        self.converges("cuda:0")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_pull_just_above_the_limit_fp32_completes_cuda(self):
        self.completes("cuda:0")


class TestMonolithicCableFrictionReversal(unittest.TestCase):
    """A strand sliding at five times v_s, pulled back hard enough to slide the other way within the step.

    The answer is a reversed slide, so every patch's slip reverses between the predictor and the first Newton
    iterate. Majorizing those patches for the rest of the step (a latch) needed 40 or more iterations in FP64
    at 1.1 and 1.2 mu N: the majorizer converges only linearly towards a sliding answer. Majorizing only where
    the slip reversed since the previous iterate takes 8.
    """

    def converges(self, device):
        for ratio in (-1.1, -1.2):
            stats = pressed_pull(SolverMonolithic.Precision.FP64, ratio, speed=0.05, device=device)
            for step, s in enumerate(stats):
                with self.subTest(device=device, ratio=ratio, step=step):
                    self.assertTrue(s.converged, f"{s.status.value} after {s.nonlinear_iterations} iterations")

    def completes(self, device):
        for ratio in (-1.1, -1.2):
            stats = pressed_pull(SolverMonolithic.Precision.FP32, ratio, speed=0.05, device=device)
            for step, s in enumerate(stats):
                with self.subTest(device=device, ratio=ratio, step=step):
                    self.assertFalse(s.rolled_back, f"{s.status.value}: {s.failure_reason}")

    def test_reversed_slide_converges(self):
        self.converges("cpu")

    def test_reversed_slide_fp32_completes(self):
        self.completes("cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_reversed_slide_converges_cuda(self):
        self.converges("cuda:0")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_reversed_slide_fp32_completes_cuda(self):
        self.completes("cuda:0")


SPEED = 0.05  # [m/s], initial sliding speed of the upper strand in the sliding-onset scene


def sliding_onset_step(precision, device, *, graph=False):
    """Two pressed strands on a ground plane; the upper one starts sliding at five times the friction falloff."""
    points, chains = strands()
    solver, state = cable_contact_solver(
        points,
        chains,
        config={"self": False, "inter": True, "friction_coefficient": 0.35},
        ground=-0.0019,
        gravity=(0.0, 0.0, -9.81),
        precision=precision,
        device=device,
        newton_max_iterations=10,  # the solver default; the helper otherwise raises it to 20
        use_cuda_graph=graph,
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION if graph else SolverMonolithic.PCGMode.DIAGNOSTIC,
    )
    upper, lower = list(chains[1]), list(chains[0])
    velocity = state.particle_qd.numpy()
    velocity[upper, 0] = SPEED
    state.particle_qd.assign(velocity)
    solver.reset_state(state, dt=1e-3)
    solver.step(state, state, solver.create_control(), dt=1e-3)
    qd = state.particle_qd.numpy().astype(np.float64)
    return solver.last_stats, float(qd[upper, 0].mean() - qd[lower, 0].mean())


class TestMonolithicCableFrictionSlidingOnset(unittest.TestCase):
    """P9f-FRIC-01: a sliding strand is captured within the default Newton budget.

    The friction impulse mu N dt (~1.1e-3 N s) exceeds the relative momentum (~6e-5 N s) about twentyfold,
    so the end-of-step state is regularized stick (relative slip speed below v_s). The predictor starts in
    the sliding regime; a tangent with zero curvature along the slip there made Newton overshoot the stick
    zone (width v_s dt = 1e-5 m) by ~100x and alternate sign (FP64: 16 iterations, FP32: rolled back).
    """

    def captured(self, device, graph=False):
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            with self.subTest(device=device, graph=graph, precision=precision.value):
                stats, relative = sliding_onset_step(precision, device, graph=graph)
                self.assertFalse(stats.rolled_back, f"{stats.status.value}: {stats.failure_reason}")
                self.assertTrue(
                    stats.converged,
                    f"{stats.status.value} after {stats.nonlinear_iterations} iterations "
                    f"({stats.line_search_iterations} trials, {stats.regularization_retries} retries)",
                )
                # The friction impulse stops the relative slip within the step.
                self.assertLess(abs(relative), 0.01, f"relative slip speed {relative:.4g} m/s")

    def test_sliding_strand_is_captured_within_the_iteration_budget(self):
        self.captured("cpu")

    def final_validation(self, precision):
        """One onset step whose trials after the first accepted one are all rejected; weights per accepted evaluation."""
        points, chains = strands()
        solver, state = cable_contact_solver(
            points,
            chains,
            config={"self": False, "inter": True, "friction_coefficient": 0.35},
            ground=-0.0019,
            gravity=(0.0, 0.0, -9.81),
            precision=precision,
            publish_policy="last_accepted",
        )
        velocity = state.particle_qd.numpy()
        velocity[list(chains[1]), 0] = SPEED
        state.particle_qd.assign(velocity)
        solver.reset_state(state, dt=1e-3)
        contact, problem = solver._cable_contact, solver._problem
        snapshots, accepts = [], []
        evaluate_accepted, accept_iterate, acceptance = (
            problem.evaluate_accepted,
            contact.accept_iterate,
            iteration.acceptance,
        )

        def weights():
            count = int(contact.pool.candidates.count.numpy()[0])
            keys = contact.pairs.numpy()[:count, :3]
            order = np.lexsort(keys.T[::-1])
            loaded = np.linalg.norm(contact.lag_load.numpy()[:count], axis=1)[order] > 0
            return contact.pool.candidates.weights.numpy()[:count, 1:][order][loaded]

        def recorded(dt, **kwargs):
            result = evaluate_accepted(dt, **kwargs)
            snapshots.append(weights())
            return result

        def counted():
            accepts.append(1)
            accept_iterate()

        def first_only(*args, **kwargs):
            passes, *rest = acceptance(*args, **kwargs)
            return (passes and not accepts, *rest)

        with (
            patch.object(problem, "evaluate_accepted", side_effect=recorded),
            patch.object(contact, "accept_iterate", side_effect=counted),
            patch.object(iteration, "acceptance", side_effect=first_only),
        ):
            solver.step(state, state, solver.create_control(), dt=1e-3)
        return solver.last_stats, accepts, snapshots

    def test_final_validation_reproduces_the_loop_tangent(self):
        """After every later trial is rejected, the published stop re-validates its iterate with the loop's tangent.

        The first accepted Newton step crosses the stick zone, so that iterate majorizes its reversed patches.
        Rejecting every trial after it ends the step in REGULARIZATION_EXHAUSTED, published under
        ``last_accepted``; the final validation re-evaluates the same iterate and must assemble the same weights.
        Accepting the trial is what moves the friction's iterate history (Problem.accept reaches cable contact).
        """
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            with self.subTest(precision=precision.value):
                stats, accepts, snapshots = self.final_validation(precision)
                self.assertEqual(stats.status, SolverMonolithic.Status.REGULARIZATION_EXHAUSTED, stats.failure_reason)
                self.assertFalse(stats.rolled_back)
                self.assertEqual(len(accepts), 1)
                # The predictor, the accepted iterate, then the final validation of that iterate.
                self.assertEqual(len(snapshots), 3)
                loop, final = snapshots[1], snapshots[2]
                self.assertTrue(np.any((loop[:, 0] > 0) & np.isclose(loop[:, 0], loop[:, 1], rtol=1e-12)))
                np.testing.assert_array_equal(final, loop)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_sliding_strand_is_captured_within_the_iteration_budget_cuda(self):
        self.captured("cuda:0")
        self.captured("cuda:0", graph=True)
