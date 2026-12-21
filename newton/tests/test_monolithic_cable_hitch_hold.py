# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A quasi-static hold step of the locked P9f E1 hitch converges within the frozen Newton limit.

The asset is the E1 ``lock`` trajectory (FP32, CUDA graph, frozen recipe and method) published at
t = 4.199985 s. The next step (dt 3 ms, node 0 loaded with 12 mN, mass-proportional drag, guides
released) is replayed in FP32 and, from the same values, in FP64. Both still stop at
``nonlinear_max_iterations`` and are expected failures: FP64 converges at a linear rate and needs
17 iterations (P9c-TAN-01), FP32 cycles on the cable position rows (P9c-HOLD-01). The mandrel is a
mesh SDF texture, so the test runs on CUDA only.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import cable_contact
from newton.solvers.experimental.monolithic import SolverMonolithic
from scripts.monolithic_reference import cable_hitch
from scripts.monolithic_reference.cable_hitch_fixture import DT, LockingHitch, smooth

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path(__file__).parent / "assets/monolithic_cable_hitch_hold_4.199985.npz"
RECIPE = ROOT / "scripts/monolithic_reference/fixtures/friction_e1_hitch_v1.json"
METHOD = ROOT / "scripts/monolithic_reference/fixtures/friction_method_frozen_v1.json"
T0 = 4.199985
# The cable contact tangent rule when the asset was recorded (before P10c PR-09); the digest binds it.
RECORDED_TANGENT = (
    "Gauss-Newton per segment, non-negative; a segment clamped to a counted vertex drops its term "
    "(outgoing only if incoming does not clamp); vertex pairs carry no tangent"
)


def make_solver(precision, *, tangent=None):
    recipe = cable_hitch.load_recipe(RECIPE)
    method = cable_hitch.load_method(METHOD)
    rules = {} if tangent is None else {"tangent": tangent}
    with patch.dict(cable_contact.RULES, rules):
        solver, state, mass = cable_hitch.make_solver(
            LockingHitch().initial_points, "cuda:0", recipe, method, "lock", precision=precision, use_cuda_graph=True
        )
    return recipe, method, solver, state, mass


def recorded_configuration():
    """Whether the asset's configuration digest is this configuration's with only the recorded tangent rule: then
    its state means the same here (the tangent rule changes the Newton path, not the state), and a recipe, method or
    default that changed since the recording still rejects it."""
    solver = make_solver("fp32", tangent=RECORDED_TANGENT)[2]
    recorded = np.load(CHECKPOINT)["history.config_digest"]
    return np.array_equal(np.frombuffer(bytes(solver._kinematics.digest), dtype=np.uint8), recorded)


def hold_step(precision, scratch):
    """Load the checkpoint in ``precision``, apply the E1 hold load and drag, and take one step."""
    recipe, method, solver, state, mass = make_solver(precision)
    # The recorded state values under this configuration's identity (``recorded_configuration``); in FP64 every
    # field the FP64 checkpoint stores in float64 is converted.
    template_path = Path(scratch) / f"template-{precision}.npz"
    solver.save_checkpoint(state, template_path)
    template, data = dict(np.load(template_path)), dict(np.load(CHECKPOINT))
    for key, value in data.items():
        if template[key].dtype == np.float64:
            data[key] = value.astype(np.float64)
    for key in ("history.config_digest", "history.precision"):
        data[key] = template[key]
    path = Path(scratch) / f"{precision}.npz"
    np.savez(path, **data)
    solver.load_checkpoint(state, path)
    velocity = state.particle_qd.numpy().astype(np.float64)
    load = recipe["load"]
    force = -mass[:, None] * method["drag_per_s"] * velocity
    force[load["node"]] += np.asarray(load["force_N"]) * smooth((T0 + DT - load["start_s"]) / load["ramp_s"])
    state.particle_f.assign(force)
    solver.step(state, state, solver.create_control(), dt=DT)
    return solver.last_stats


@unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
class TestCableHitchHoldCUDA(unittest.TestCase):
    """The locked hitch's hold step converges within the frozen Newton limit (16).

    The step runs once per precision outside the expected failures: a missing asset, a rejected checkpoint or
    a step that rolls back fails the class instead of passing as an expected failure."""

    @classmethod
    def setUpClass(cls):
        if not CHECKPOINT.is_file():
            raise AssertionError(f"missing test asset {CHECKPOINT}")
        if not recorded_configuration():
            raise AssertionError("the hitch asset was recorded under another configuration than the tangent rule")
        cls.stats = {}
        with tempfile.TemporaryDirectory() as scratch:
            for precision in ("fp32", "fp64"):
                cls.stats[precision] = hold_step(precision, scratch)

    def test_hold_step_publishes_cuda(self):
        """Publish the hold step in both precisions: converged, or stopped at the iteration limit."""
        for precision, stats in self.stats.items():
            with self.subTest(precision=precision):
                self.assertFalse(stats.rolled_back, f"{stats.status.value}: {stats.failure_reason}")
                self.assertIn(
                    stats.status,
                    (SolverMonolithic.Status.SUCCESS, SolverMonolithic.Status.NONLINEAR_MAX_ITERATIONS),
                )

    def check(self, precision):
        stats = self.stats[precision]
        groups = (stats.variational or {}).get("convergence_groups", {})
        self.assertTrue(
            stats.converged,
            f"{precision}: {stats.status.value} after {stats.nonlinear_iterations} iterations, "
            f"worst |r|/tau {stats.convergence_ratio:.4g}, groups {groups}",
        )

    @unittest.expectedFailure  # P9c-HOLD-01: FP32 cycles on the cable position rows.
    def test_hold_step_converges_fp32_cuda(self):
        self.check("fp32")

    @unittest.expectedFailure  # P9c-TAN-01: the locked hold still converges linearly in FP64.
    def test_hold_step_converges_fp64_cuda(self):
        self.check("fp64")


if __name__ == "__main__":
    unittest.main(verbosity=2)
