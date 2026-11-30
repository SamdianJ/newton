# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable friction through the production contact pool, with an independent planar oracle."""

import unittest

import numpy as np
import warp as wp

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
        for device in ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]:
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

    def test_published_sliding_force_and_zero_identity(self):
        for precision in [SolverMonolithic.Precision.FP32, SolverMonolithic.Precision.FP64]:
            solver, state, ids = sliding_fixture(0.35, precision=precision)
            dt = 0.001
            v = np.zeros_like(state.particle_q.numpy())
            v[ids, 0] = 0.1
            state.particle_qd.assign(v)
            solver.reset_state(state, dt=dt)
            solver.step(state, state, solver.create_control(), dt=dt)
            self.assertFalse(solver.last_stats.rolled_back, solver.last_stats.status)
            diag = solver.get_cable_contact_diagnostics(state)
            self.assertTrue(diag["force_valid"])
            self.assertLess(diag["particle_force_N"][ids, 0].sum(), -0.01)
            self.assertLess(state.particle_qd.numpy()[ids, 0].mean(), 0.09)
        points, chains = hairpin()
        old, _ = cable_contact_solver(points, chains, config={"self": True})
        zero, _ = cable_contact_solver(points, chains, config={"self": True, "friction_coefficient": 0.0})
        np.testing.assert_array_equal(old._cable_contact.identity, zero._cable_contact.identity)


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
            return dict(
                zip(
                    keys,
                    zip(contact.lag_load.numpy()[:c].tolist(), contact.lag_bary.numpy()[:c].tolist(), strict=True),
                    strict=True,
                )
            )

        before = lagged()
        moved = state.particle_q.numpy().copy()
        moved[list(ids), 0] += 0.002
        moved[list(ids), 2] += 0.0001
        contact.refresh(wp.array(moved, dtype=state.particle_q.dtype, device=state.particle_q.device))
        after = lagged()
        common = set(before) & set(after)
        self.assertGreater(len(common), 0)
        for key in common:
            self.assertEqual(before[key], after[key], key)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph capture needs CUDA")
    def test_step_size_change_reuses_the_graph(self):
        """Three step sizes reuse one captured response graph and match eager evaluation bit for bit."""
        graph, state, ids = sliding_fixture(
            0.35, "cuda:0", use_cuda_graph=True, pcg_mode=SolverMonolithic.PCGMode.PRODUCTION
        )
        eager, eager_state, _ = sliding_fixture(0.35, "cuda:0", pcg_mode=SolverMonolithic.PCGMode.PRODUCTION)
        dx = np.zeros_like(state.particle_q.numpy())
        dx[list(ids), 0] = 3e-6
        for solver, s in ((graph, state), (eager, eager_state)):
            solver._cable_contact.begin_step(s)
        results = {}
        for name, solver, s in (("graph", graph, state), ("eager", eager, eager_state)):
            contact = solver._cable_contact
            steps = wp.array(dx, dtype=s.particle_q.dtype, device=s.particle_q.device)
            results[name] = []
            for dt in (0.001, 0.0005, 0.002):
                contact.evaluate(steps, dt)
                results[name].append((contact.energy.numpy().copy(), contact.pool.residual.result.numpy().copy()))
        self.assertEqual(graph._cable_contact.graphs.captures["cable_contact_response"], 1)
        for (ge, gr), (ee, er) in zip(results["graph"], results["eager"], strict=True):
            np.testing.assert_array_equal(ge, ee)
            np.testing.assert_array_equal(gr, er)

    def test_friction_energy_counts_as_conservative(self):
        """Within a step the lagged friction is a potential: the energy acceptance is variational."""
        solver, _, _ = sliding_fixture(0.35)
        self.assertTrue(solver._conservative_energy())
