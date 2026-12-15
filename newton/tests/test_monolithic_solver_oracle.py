# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check coupled derivatives, graph replay and atomic geometry failure."""

import unittest
from unittest.mock import patch

import numpy as np

from newton._src.solvers.monolithic.contact import GUARD_ALIGNMENT
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import coupled_oracle
from scripts.monolithic_reference.contact_oracle import geometry
from scripts.monolithic_reference.contact_routes import pooled_audit_route
from scripts.monolithic_reference.coupled_fixtures import make_solver, make_tiny, set_control
from scripts.monolithic_reference.coupled_oracle import CoupledOracle
from scripts.monolithic_reference.verify_coupled import state_arrays


def test_reference_jacobian(test, device):
    """Compare independent full Dr to actual q/x differences and production E/r."""
    for case in ("normal_loading", "tangent_reversal", "curved_release"):
        model = make_tiny(case, device)
        # Arbitrary oracle perturbations are outside a Newton-frozen candidate list.
        with pooled_audit_route():
            run = make_solver(model, case)
        state = run.create_state(dt=0.001)
        run.step(state, state, model.control(), dt=0.001)
        test.assertTrue(run.last_stats.converged)
        oracle = CoupledOracle(
            model,
            run._tet.physics,
            run._objective.params.numpy(),
            mu=0.0 if case == "normal_loading" else 0.5,
            width=0.0,
            goal_scale=0.1,
        )
        oracle.freeze(0.001, np.zeros(model.joint_dof_count))
        z = np.r_[oracle.q, oracle.x[oracle.tet.free].ravel()]
        z[0] = 0.0105 if case == "curved_release" else 0.0042
        if len(oracle.q) > 1:
            z[1] = 0.002 if case == "curved_release" else 2e-6
        z[oracle.nq :] += np.tile([1e-6, -2e-6, 0.0], len(oracle.tet.free))
        e, r, h, _, _ = oracle.evaluate(z)
        candidate = run._states.copy(state)
        candidate.joint_q.assign(z[: oracle.nq])
        x = oracle.x.copy()
        x[oracle.tet.free] = z[oracle.nq :].reshape(-1, 3)
        candidate.particle_q.assign(x)
        pe, pr, _ = run._evaluate(candidate, 0.001)
        np.testing.assert_allclose(pr, r, atol=2e-10, rtol=3e-11)
        test.assertAlmostEqual(pe, e, delta=2e-11)
        p = np.random.default_rng(916).normal(size=len(z))
        p /= np.linalg.norm(p)
        for delta in (1e-8, 3e-9):
            plus = oracle.evaluate(z + delta * p)
            minus = oracle.evaluate(z - delta * p)
            np.testing.assert_allclose((plus[1] - minus[1]) / (2 * delta), h @ p, atol=2e-5, rtol=3e-6)
        with patch.object(run, "_evaluate", side_effect=AssertionError("production called by reference")):
            oracle.step(0.001, np.full(oracle.nq, 0.001))


def alignments(oracle, q, x):
    """Unit dot products of the penetrating samples' normals and the collider's gradient, from the
    reference's own frames."""
    found = []
    for y, _j, _hy, soft, _area, shape in oracle.frame(q, x):
        phi, g, _ = geometry(y, oracle.kinds[shape], oracle.scales[shape])
        if phi - oracle.offset[shape] < 0:
            found.append(float(soft @ g) / np.linalg.norm(g))
    return np.asarray(found)


def test_reference_accepts_lateral_samples(test, device):
    """Tet surface samples in lateral contact are inside the guard for the solver and for the reference, and
    there the two agree like anywhere else.

    The tiny tet pressed 10.5 mm onto its plane collider: beside the three samples of the bottom face, six
    samples of the side faces lie under the plane, their outward normals tilted up by 22 and 27 degrees
    (unit dot products with the plane's gradient 0.376 and 0.447). The guard rejects a penetrating sample
    above 0.55. The solver also takes the frame as a step start. Further in, the curved case has samples
    that face the sphere's gradient at 0.73 and both refuse.
    """
    # The reference states the threshold itself; the frames below are far from it and would not show a drift.
    test.assertEqual(coupled_oracle.GUARD_ALIGNMENT, GUARD_ALIGNMENT)
    for case in ("normal_loading", "tangent_reversal"):
        with test.subTest(case=case):
            model = make_tiny(case, device)
            with pooled_audit_route():
                run = make_solver(model, case)
            state = run.create_state(dt=0.001)
            run.step(state, state, model.control(), dt=0.001)
            test.assertTrue(run.last_stats.converged)
            oracle = CoupledOracle(
                model,
                run._tet.physics,
                run._objective.params.numpy(),
                mu=0.0 if case == "normal_loading" else 0.5,
                width=0.0,
                goal_scale=0.1,
            )
            oracle.freeze(0.001, np.zeros(model.joint_dof_count))
            z = np.r_[oracle.q, oracle.x[oracle.tet.free].ravel()]
            z[0] = 0.0105
            if len(oracle.q) > 1:
                z[1] = 2e-6
            z[oracle.nq :] += np.tile([1e-6, -2e-6, 0.0], len(oracle.tet.free))
            x = oracle.x.copy()
            x[oracle.tet.free] = z[oracle.nq :].reshape(-1, 3)
            # The premise: penetrating samples and their alignment.
            alignment = alignments(oracle, z[: oracle.nq], x)
            lateral = alignment[alignment > 0]
            test.assertEqual((len(alignment), len(lateral)), (9, 6))
            test.assertGreater(float(lateral.min()), 0.37)
            test.assertLess(float(lateral.max()), 0.45)
            e, r, h, _, _ = oracle.evaluate(z)
            candidate = run._states.copy(state)
            candidate.joint_q.assign(z[: oracle.nq])
            candidate.particle_q.assign(x)
            pe, pr, _ = run._evaluate(candidate, 0.001)
            np.testing.assert_allclose(pr, r, atol=2e-10, rtol=3e-11)
            test.assertAlmostEqual(pe, e, delta=2e-11)
            p = np.random.default_rng(916).normal(size=len(z))
            p /= np.linalg.norm(p)
            for delta in (1e-8, 3e-9):
                plus = oracle.evaluate(z + delta * p)
                minus = oracle.evaluate(z - delta * p)
                np.testing.assert_allclose((plus[1] - minus[1]) / (2 * delta), h @ p, atol=2e-5, rtol=3e-6)
            # The same samples at a step start: the step is not refused there either.
            run.reset_state(candidate, dt=0.001)
            run.step(candidate, candidate, model.control(), dt=0.001)
            test.assertFalse(run.last_stats.rolled_back, run.last_stats.failure_reason)

    model = make_tiny("curved_release", device)
    with pooled_audit_route():
        run = make_solver(model, "curved_release")
    state = run.create_state(dt=0.001)
    run.step(state, state, model.control(), dt=0.001)
    oracle = CoupledOracle(model, run._tet.physics, run._objective.params.numpy(), mu=0.5, width=0.0, goal_scale=0.1)
    oracle.freeze(0.001, np.zeros(model.joint_dof_count))
    z = np.r_[oracle.q, oracle.x[oracle.tet.free].ravel()]
    z[0] = 0.015
    test.assertGreater(float(alignments(oracle, z[: oracle.nq], oracle.x).max()), 0.7)
    with test.assertRaisesRegex(ValueError, "alignment"):
        oracle.evaluate(z)
    candidate = run._states.copy(state)
    candidate.joint_q.assign(z[: oracle.nq])
    with test.assertRaisesRegex(_StepFailure, "Invalid contact geometry"):
        run._evaluate(candidate, 0.001)


def test_graph_after_early_convergence(test, device):
    """Replay a new step after an initial converged candidate with no trial capture."""
    results = []
    for graph in (False, True):
        model = make_tiny("normal_loading", device)
        run = make_solver(model, "normal_loading", mode="production", graph=graph)
        state = run.create_state(dt=0.001)
        control = model.control()
        for step in range(3):
            set_control(control, "normal_loading", (step + 1) * 0.001, state.joint_q.numpy(), state.joint_qd.numpy())
            run.step(state, state, control, dt=0.001)
            test.assertTrue(run.last_stats.converged, run.last_stats)
        results.append(np.r_[state.joint_q.numpy(), state.particle_q.numpy().ravel()])
        if graph:
            test.assertTrue(run._contact._evaluated)
            test.assertGreater(run._graphs.summary()["segments"]["problem_owners"]["replays"], 3)
    np.testing.assert_allclose(results[0], results[1], atol=1e-14, rtol=0)


def test_invalid_geometry_rollback(test, device):
    """Reject a sphere entering the bottom backface and preserve all state/history."""
    model = make_tiny("curved_release", device)
    run = make_solver(model, "curved_release")
    state = run.create_state(dt=0.001)
    state.joint_q.assign([0.03, 0.0])
    run.reset_state(state, dt=0.001)
    before = state_arrays(state)
    run.step(state, state, model.control(), dt=0.001)
    test.assertFalse(run.last_stats.converged)
    test.assertTrue(run.last_stats.rolled_back)
    test.assertIn("contact geometry", run.last_stats.failure_reason)
    for name, value in state_arrays(state).items():
        np.testing.assert_array_equal(value, before[name], err_msg=name)


class TestSolverOracle(unittest.TestCase):
    pass


for function in (test_reference_jacobian, test_reference_accepts_lateral_samples, test_invalid_geometry_rollback):
    add_function_test(TestSolverOracle, function.__name__, function, devices=get_test_devices())
add_function_test(
    TestSolverOracle,
    "test_graph_after_early_convergence",
    test_graph_after_early_convergence,
    devices=[device for device in get_test_devices() if device.is_cuda],
)

if __name__ == "__main__":
    unittest.main()
