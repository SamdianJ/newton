# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``preconditioner`` option of SolverMonolithic and the particle block preconditioner protocol.

The option names the method that preconditions the dynamic-particle rows; ``"block_jacobi"``, the
default, keeps the per-particle 3x3 Cholesky solve. These tests check the option's validation and
messages, that the default and its spelled-out forms solve bit for bit alike in both PCG modes, that the
masked production PCG and the operator form call the same preconditioner object with the kernels the
solver used before, that the option stays out of the checkpoint identity, the scene checks of the
method registry, the step statistics (factor attempts and preconditioner applications), and the
contract of ``monolithic_preconditioner_contract`` on block Jacobi in both precisions.

Methods other than block Jacobi enter the registry through ``mock.patch.dict(METHODS, ...)`` with a
probe that applies block Jacobi under another name, so no test depends on a later method.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import pcg_production as production
from newton._src.solvers.monolithic import preconditioner_api as api
from newton._src.solvers.monolithic.config import MonolithicConfig
from newton._src.solvers.monolithic.linear_types import MonolithicLinearStatus, MonolithicPcgWarmStart
from newton._src.solvers.monolithic.pcg_production_kernels import _masked_x_solve
from newton._src.solvers.monolithic.preconditioner import _apply_x_preconditioner
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests import monolithic_preconditioner_contract as contract
from newton.tests import test_monolithic_linear_assembly as fixtures
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tet_stress_scenes import twisting_beam

PRECISIONS = ("fp64", "fp32")
SYMMETRY = {"fp64": 1e-12, "fp32": 1e-5}
"""Asymmetry of M^-1 allowed by rounding, relative to its largest entry."""


@wp.kernel
def _count_enabled(state: wp.array[production._DeviceResult], count: wp.array[int]):
    if state[0].enabled != 0:
        count[0] += 1


class _CountingBlockJacobi(api.ParticleBlockJacobi):
    """Block Jacobi that also counts on the device the masked applications that ran (the solve enabled)."""

    method = "counting"

    def __init__(self, factors, x_start):
        super().__init__(factors, x_start)
        self.count = wp.zeros(1, dtype=int, device=factors.device)

    def apply(self, r, z, *, state=None, error=None):
        super().apply(r, z, state=state, error=error)
        if state is not None:
            wp.launch(_count_enabled, 1, [state, self.count], device=r.device)


def _probe(*, keys=(), validate=dict, build=None, tets_only=True, single_world=True):
    """A method that applies block Jacobi under another name, with the given registry flags."""
    return api.PreconditionerMethod(
        keys=keys,
        validate=validate,
        build=build or api.METHODS["block_jacobi"].build,
        tets_only=tets_only,
        single_world=single_world,
    )


def _sweeps(given):
    return {"sweeps": int(given.get("sweeps", 1)), "omega": float(given.get("omega", 1.0))}


def _beam(device, precision, *, preconditioner=None):
    """The 4 x 1 x 1 twisting beam held at 0.5 rad, eager, with ``preconditioner`` when given."""
    return twisting_beam(
        (4, 1, 1),
        angle=0.5,
        dt=0.1,
        precision=precision,
        device=device,
        use_cuda_graph=False,
        newton_max_iterations=50,
        linear_max_iterations=1000,
        solver_options=None if preconditioner is None else {"preconditioner": preconditioner},
    )


def _config(**options):
    return MonolithicConfig(friction_velocity_scale=0.01, **options)


def _hinge(device):
    """A model without tetrahedra: one link on a world revolute joint."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    link = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(1e-3)))
    builder.add_articulation([builder.add_joint_revolute(-1, link, axis="y", limit_ke=0.0, limit_kd=0.0)])
    return builder.finalize(device=device)


def _snapshot(beam):
    return beam.state.particle_q.numpy().tobytes(), beam.state.particle_qd.numpy().tobytes()


def _residual(workspace, seed=0):
    """A reproducible right-hand side over every scalar row, in the workspace precision."""
    return np.random.default_rng(seed).normal(size=workspace.layout.scalar_dof_count).astype(workspace._native)


class TestPreconditionerInterface(unittest.TestCase):
    def test_option_forms(self):
        """A method name, a mapping and a parsed option give one option; parameters are normalized and sorted."""
        expected = api.PreconditionerOption("block_jacobi", ())
        for value in ("block_jacobi", {"method": "block_jacobi"}, api.PreconditionerOption()):
            option = api.parse_preconditioner(value)
            self.assertEqual(option, expected)
            self.assertEqual(option.as_dict(), {"method": "block_jacobi"})
        self.assertEqual(_config().preconditioner, expected)
        with mock.patch.dict(api.METHODS, {"probe": _probe(keys=("omega", "sweeps"), validate=_sweeps)}):
            option = api.parse_preconditioner({"sweeps": "2", "method": "probe"})
            self.assertEqual(option.parameters, (("omega", 1.0), ("sweeps", 2)))
            self.assertEqual(option.as_dict(), {"method": "probe", "omega": 1.0, "sweeps": 2})
            self.assertEqual(api.parse_preconditioner(option), option)

    def test_invalid_options_are_refused(self):
        """Each malformed option names the bad input."""
        cases = (
            (3, r"must be a method name or a mapping with a 'method' key, not int"),
            ({"method": "block_jacobi", 1: 2}, r"preconditioner keys must be strings"),
            ({"sweeps": 1}, r"needs a method name under 'method', got None"),
            ({"method": 7}, r"needs a method name under 'method', got 7"),
            ("sgs", r"Unknown preconditioner method 'sgs'; known methods: block_jacobi"),
            (
                {"method": "block_jacobi", "sweeps": 1},
                r"Unknown block_jacobi preconditioner keys \['sweeps'\]; allowed keys: none",
            ),
        )
        for value, message in cases:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, message):
                    api.parse_preconditioner(value)
                with self.assertRaisesRegex(ValueError, message):
                    _config(preconditioner=value)
        with mock.patch.dict(api.METHODS, {"probe": _probe(keys=("omega", "sweeps"), validate=_sweeps)}):
            with self.assertRaisesRegex(
                ValueError, r"Unknown probe preconditioner keys \['order'\]; allowed keys: omega, sweeps"
            ):
                api.parse_preconditioner({"method": "probe", "order": 2})

    def test_option_is_not_checkpoint_identity(self):
        """The preconditioner is an execution mode: the checkpoint identity is the same for every method."""
        with mock.patch.dict(api.METHODS, {"probe": _probe()}):
            default, probe = _config().identity_fields(), _config(preconditioner="probe").identity_fields()
        self.assertEqual(default.keys(), probe.keys())
        for key, value in default.items():
            np.testing.assert_array_equal(value, probe[key], err_msg=key)
        self.assertFalse(any("precondition" in key for key in default))

    def test_scene_checks(self):
        """A tets-only method refuses a model without tetrahedra, a single-world method several worlds."""
        block_jacobi = api.parse_preconditioner("block_jacobi")
        api.check_scene(block_jacobi, tet_count=0, world_count=1)
        api.check_scene(block_jacobi, tet_count=8, world_count=3)
        with mock.patch.dict(api.METHODS, {"probe": _probe()}):
            probe = api.parse_preconditioner("probe")
            api.check_scene(probe, tet_count=8, world_count=1)
            with self.assertRaisesRegex(ValueError, r"The probe preconditioner acts on tetrahedra; the model has none"):
                api.check_scene(probe, tet_count=0, world_count=1)
            with self.assertRaisesRegex(ValueError, r"The probe preconditioner supports one world; .* has 2 worlds"):
                api.check_scene(probe, tet_count=8, world_count=2)


def test_solver_reports_the_option(test, device):
    """The solver keeps the parsed option, reports it as a copy and in Stats, and refuses a bad option or scene."""
    for value in (None, "block_jacobi", {"method": "block_jacobi"}):
        with test.subTest(value=value):
            beam = _beam(device, "fp32", preconditioner=value)
            config = beam.solver.preconditioner_config
            test.assertEqual(config, {"method": "block_jacobi"})
            config["method"] = "changed"
            test.assertEqual(beam.solver.preconditioner_config, {"method": "block_jacobi"})
            stats = beam.step()
            test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
            test.assertEqual(stats.preconditioner_kind, "block_jacobi")
    hinge = _hinge(device)
    SolverMonolithic(hinge, friction_velocity_scale=0.01)  # Block Jacobi needs no tetrahedra.
    with test.assertRaisesRegex(ValueError, r"Unknown preconditioner method 'sgs'"):
        SolverMonolithic(hinge, friction_velocity_scale=0.01, preconditioner="sgs")
    with mock.patch.dict(api.METHODS, {"probe": _probe()}):
        with test.assertRaisesRegex(ValueError, r"The probe preconditioner acts on tetrahedra; the model has none"):
            SolverMonolithic(hinge, friction_velocity_scale=0.01, preconditioner="probe")


def test_option_forms_solve_alike(test, device):
    """Without the option and with either spelling of block Jacobi, both PCG modes solve bit for bit alike."""
    rhs_np = np.linspace(-1, 2, 11).astype(np.float32)
    config = fixtures._pcg_config(linear_tolerance=1e-5, true_residual_interval=3, residual_replacement_threshold=0.0)
    results = {}
    for mode in ("diagnostic", "production"):
        for value in (None, "block_jacobi", {"method": "block_jacobi"}):
            options = {} if value is None else {"preconditioner": value}
            workspace, generation = fixtures._ready_system(device, heterogeneous=True, pcg_mode=mode, **options)
            rhs, y = wp.array(rhs_np, device=device), wp.zeros(11, dtype=float, device=device)
            delta = wp.zeros_like(y)
            result = workspace.solve_pcg(
                rhs, y, generation=generation, warm_start=MonolithicPcgWarmStart.ZERO, config=config, delta=delta
            )
            test.assertEqual(result.status, MonolithicLinearStatus.SUCCESS, (mode, value, result))
            results[mode, str(value)] = (y.numpy().tobytes(), delta.numpy().tobytes(), result.iterations)
    reference = results["production", "None"]
    for key, value in results.items():
        test.assertEqual(value, reference, key)


def test_default_paths_launch_block_jacobi(test, device):
    """The operator form and the masked production PCG call the workspace's one particle preconditioner, which
    launches the solver's former block Jacobi kernels with the same arguments."""
    workspace, _generation = fixtures._ready_system(device, heterogeneous=True)
    particle = workspace._particle_preconditioner
    test.assertIsInstance(particle, api.ParticleBlockJacobi)
    test.assertIs(particle.factors, workspace._x_cholesky)
    rows = contract.particle_rows(workspace)
    vector = wp.array(np.linspace(-1, 2, 11, dtype=np.float32), device=device)
    expected = wp.zeros_like(vector)
    nx = workspace.layout.dynamic_particle_count
    plan = production.MaskedPcgPlan.from_workspace(
        workspace, vector, wp.zeros_like(vector), config=production.MaskedPcgConfig()
    )
    test.assertIs(plan._particle_preconditioner, particle)
    with mock.patch.object(particle, "apply", wraps=particle.apply) as calls:
        # Operator form, as the diagnostic oracle and the tests apply it.
        out = wp.zeros_like(vector)
        workspace.preconditioner.matvec(vector, out, out, 1.0, 0.0)
        wp.launch(
            _apply_x_preconditioner,
            nx,
            [workspace._x_cholesky, workspace.layout.x_scalar_offset, vector, expected],
            device=device,
        )
        test.assertEqual(out.numpy()[rows].tobytes(), expected.numpy()[rows].tobytes())
        # Masked production direction, against the masked kernel on an enabled state of its own.
        expected.zero_()
        state, error = contract.device_state(device, enabled=True)
        wp.launch(
            _masked_x_solve,
            nx,
            [workspace._x_cholesky, workspace.layout.x_scalar_offset, vector, expected, state, error],
            device=device,
        )
        plan.set_solve_parameters(regularization=workspace._lambda)
        wp.launch(production._initialize_state, 1, [plan.state, plan.error, plan.scalars, 200], device=device)
        wp.copy(plan.r, vector)
        plan._emit_direction(0)
        test.assertEqual(plan.z.numpy()[rows].tobytes(), expected.numpy()[rows].tobytes())
    test.assertEqual(calls.call_count, 2)
    test.assertIsNone(calls.call_args_list[0].kwargs.get("state"))
    test.assertIs(calls.call_args_list[1].kwargs["state"], plan.state)


def test_applications_count_what_ran(test, device):
    """A solve reports the preconditioner applications that ran while it was enabled, also in a graph replay."""
    counting = []

    def build(option, workspace):
        counting.append(_CountingBlockJacobi(workspace._x_cholesky, workspace.layout.x_scalar_offset))
        return counting[-1]

    graph = wp.get_device(device).is_cuda
    with mock.patch.dict(api.METHODS, {"counting": _probe(build=build, tets_only=False, single_world=False)}):
        workspace, generation = fixtures._ready_system(
            device, heterogeneous=True, pcg_mode="production", use_cuda_graph=graph, preconditioner="counting"
        )
    probe = counting[-1]
    test.assertIs(workspace._particle_preconditioner, probe)
    rhs_np = np.linspace(-1, 2, 11).astype(np.float32)
    rhs, y = wp.array(rhs_np, device=device), wp.zeros(11, dtype=float, device=device)
    cases = (
        ("converged", fixtures._pcg_config(linear_tolerance=1e-5, true_residual_interval=3), rhs_np, "ZERO"),
        (
            "replaced",
            fixtures._pcg_config(true_residual_interval=2, residual_replacement_threshold=0.0),
            rhs_np,
            "ZERO",
        ),
        ("maximum", fixtures._pcg_config(maximum_iterations=3), rhs_np, "ZERO"),
        ("warm", fixtures._pcg_config(linear_tolerance=1e-5, true_residual_interval=3), rhs_np, "SAME_GENERATION"),
        ("zero", fixtures._pcg_config(), np.zeros(11, dtype=np.float32), "ZERO"),
    )
    seen = {}
    for name, config, values, warm in cases:
        rhs.assign(values)
        probe.count.zero_()
        result = workspace.solve_pcg(
            rhs, y, generation=generation, warm_start=MonolithicPcgWarmStart[warm], config=config
        )
        ran = int(probe.count.numpy()[0])
        seen[name] = (result.status.name, result.iterations, result.preconditioner_applications)
        test.assertEqual(result.preconditioner_applications, ran, (name, result))
    test.assertEqual(seen["converged"][0], "SUCCESS")
    test.assertGreater(seen["converged"][2], 0)
    test.assertEqual(seen["maximum"][:2], ("MAX_ITERATIONS", 3))
    test.assertEqual(seen["zero"][1:], (0, 0))


def test_applications_are_not_iterations(test, device):
    """The count is work, not progress: an exact solve applies once more before its fixed check, and a solve
    that fails on nonpositive curvature has applied once without an iteration."""
    for matrix, status, iterations, applications in (
        (np.eye(4), "SUCCESS", 1, 2),
        (-np.eye(4), "NON_POSITIVE_CURVATURE", 0, 1),
    ):
        with test.subTest(status=status):
            values = wp.array(np.asarray(matrix, dtype=np.float32).reshape(-1), device=device)
            x_cholesky = wp.array(np.eye(3, dtype=np.float32)[None], dtype=wp.mat33, device=device)
            probe = _CountingBlockJacobi(x_cholesky, 1)
            plan = production.MaskedPcgPlan(
                offsets=wp.array(np.arange(5, dtype=np.int32) * 4, device=device),
                columns=wp.array(np.tile(np.arange(4, dtype=np.int32), 4), device=device),
                values=values,
                scale=wp.array(np.ones(4, dtype=np.float32), device=device),
                q_cholesky=wp.array(np.eye(1, dtype=np.float32), device=device),
                x_cholesky=x_cholesky,
                rhs_hat=wp.array(np.arange(1, 5, dtype=np.float32), device=device),
                y=wp.zeros(4, dtype=float, device=device),
                config=production.MaskedPcgConfig(maximum_iterations=11, true_residual_interval=5),
                particle_preconditioner=probe,
            )
            plan.set_solve_parameters(regularization=0.0, zero_initial_guess=True)
            plan.enqueue_solve()
            result = plan.collect_result()
            test.assertEqual(
                (result.status.name, result.iterations, result.preconditioner_applications),
                (status, iterations, applications),
            )
            test.assertEqual(int(probe.count.numpy()[0]), applications)


def test_stats_count_factors_and_applications(test, device):
    """A step's Stats count its factor attempts and preconditioner applications (both stayed 0 before)."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            beam = _beam(device, precision)
            for _ in range(2):
                stats = beam.step()
                test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
                attempts = stats.variational["linear_direction_attempts"]
                test.assertGreater(len(attempts), 0)
                test.assertEqual(stats.factor_setup_count, len(attempts) + stats.factor_failure_count)
                test.assertEqual(stats.factor_failure_count, 0)
                test.assertEqual(
                    stats.preconditioner_applications, sum(a["preconditioner_applications"] for a in attempts)
                )
                test.assertGreaterEqual(stats.preconditioner_applications, stats.linear_iterations)
                test.assertGreater(stats.linear_iterations, 0)


def test_checkpoint_restores_into_another_method(test, device):
    """A checkpoint saved with block Jacobi restores into a solver with another method name and resumes bit for bit."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision), tempfile.TemporaryDirectory() as directory:
            first = _beam(device, precision)
            first.step()
            path = Path(directory) / "beam.npz"
            first.solver.save_checkpoint(first.state, path)
            reference = [(first.step().status, _snapshot(first)) for _ in range(2)]
            with mock.patch.dict(api.METHODS, {"probe": _probe()}):
                second = _beam(device, precision, preconditioner="probe")
                second.solver.load_checkpoint(second.state, path)
                for status, expected in reference:
                    stats = second.step()
                    test.assertEqual(stats.preconditioner_kind, "probe")
                    test.assertEqual(stats.status, status)
                    test.assertEqual(_snapshot(second), expected)


def test_block_jacobi_meets_the_contract(test, device):
    """Block Jacobi on the beam passes the particle preconditioner contract in both precisions."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            beam = _beam(device, precision)
            beam.step()
            workspace = contract.current_workspace(beam.solver)
            r = _residual(workspace)
            contract.assert_symmetric_positive_definite(test, workspace, rtol=SYMMETRY[precision])
            contract.assert_particle_rows_only(test, workspace, r)
            contract.assert_respects_mask(test, workspace, r)
            contract.assert_repeatable(test, workspace, r)
            contract.assert_graph_matches_eager(test, workspace, r)


devices = get_test_devices()
for _test in (
    test_solver_reports_the_option,
    test_option_forms_solve_alike,
    test_default_paths_launch_block_jacobi,
    test_applications_count_what_ran,
    test_applications_are_not_iterations,
    test_stats_count_factors_and_applications,
    test_checkpoint_restores_into_another_method,
    test_block_jacobi_meets_the_contract,
):
    add_function_test(TestPreconditionerInterface, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
