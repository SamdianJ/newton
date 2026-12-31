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

import gc
import tempfile
import unittest
import weakref
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import pcg_production as production
from newton._src.solvers.monolithic import preconditioner_api as api
from newton._src.solvers.monolithic.config import MonolithicConfig
from newton._src.solvers.monolithic.linear import MonolithicLinearWorkspace
from newton._src.solvers.monolithic.linear_types import (
    MonolithicLinearCapacities,
    MonolithicLinearLayout,
    MonolithicLinearStatus,
    MonolithicPcgWarmStart,
)
from newton._src.solvers.monolithic.pcg_production_kernels import _masked_x_solve
from newton._src.solvers.monolithic.preconditioner import _apply_x_preconditioner
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests import monolithic_preconditioner_contract as contract
from newton.tests import test_monolithic_linear_assembly as fixtures
from newton.tests.test_monolithic_joint_floating_base import make_solver
from newton.tests.test_monolithic_joint_loop import pair_model
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tet_stress_scenes import twisting_beam

PRECISIONS = ("fp64", "fp32")
SYMMETRY = {"fp64": 1e-12, "fp32": 1e-5}
"""Asymmetry of M^-1 (and departure from linearity) allowed by rounding, relative to its largest entry."""
PRECISION_AGREEMENT = 1e-4
"""FP32 application against FP64 on the same system, relative to its largest entry."""
UNKNOWN = "no_such_method"
"""A method name no stage will register."""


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


# Negative controls: block Jacobi with one contract property broken, to show each contract check can fail.
_READS_ANOTHER_ROW, _KEEPS_INITIAL_Z, _NONLINEAR, _SCALED, _WEIGHTED = 0, 1, 2, 3, 4


@wp.kernel
def _perturb(
    kind: int,
    r: wp.array[Any],
    z: wp.array[Any],
    before: wp.array[Any],
    x_start: int,
    factor: float,
    weight: wp.array[Any],
    state: wp.array[production._DeviceResult],
    masked: int,
):
    row = x_start + wp.tid()  # One thread per particle row.
    if masked != 0 and state[0].enabled == 0:
        return
    if kind == _READS_ANOTHER_ROW:
        z[row] = z[row] + z.dtype(0.25) * r[0]
    elif kind == _KEEPS_INITIAL_Z:
        z[row] = z[row] + z.dtype(0.5) * before[row]
    elif kind == _NONLINEAR:
        z[row] = z[row] + z.dtype(0.01) * r[row] * r[row]
    elif kind == _SCALED:
        z[row] = z[row] * z.dtype(factor)
    else:
        z[row] = z[row] * weight[0]


@wp.kernel
def _copy_particle_rows(
    source: wp.array[Any], z: wp.array[Any], x_start: int, state: wp.array[production._DeviceResult], test_status: int
):
    row = x_start + wp.tid()  # One thread per particle row.
    if test_status != 0:
        if state[0].status != -1:  # Running, whether or not the solve is still enabled.
            return
    elif state[0].enabled == 0:
        return
    z[row] = source[row]  # No non-finite check.


@wp.kernel
def _set_weight(weight: wp.array[Any], value: float):
    weight[0] = weight.dtype(value)


_PIVOT = wp.constant(int(MonolithicLinearStatus.NON_POSITIVE_PIVOT.value))
_NONFINITE = wp.constant(int(MonolithicLinearStatus.NONFINITE_ITERATION.value))


@wp.kernel
def _escalate_unfactored(factors: wp.array[Any], status: wp.array[int]):
    lower = factors[wp.tid()]  # One thread per particle.
    if lower[0, 0] == type(lower[0, 0])(0.0):
        wp.atomic_max(status, 0, _NONFINITE)


@wp.kernel
def _recode(error: wp.array[int]):
    if error[0] != 0:
        error[0] = _PIVOT


class _Owning(api.ParticleBlockJacobi):
    """Block Jacobi on its own copy of the particle factors, made in ``factor``: a method that owns storage."""

    method = "owning"

    def __init__(self, workspace):
        super().__init__(wp.zeros_like(workspace._x_cholesky), workspace.layout.x_scalar_offset)
        self.source = workspace._x_cholesky

    def factor(self, workspace, tolerance):
        wp.copy(self.factors, self.source)

    def buffers(self):
        return (self.factors,)

    def signature(self):
        return (self.factors.ptr, self.factors.size)


class _Violation(_Owning):
    """``_Owning`` with one broken property:

    - ``ignores_mask``: applies unmasked, so it writes z and never raises the error flag while disabled;
    - ``reads_status``: copies its result while the solve is running, also after it was disabled;
    - ``hides_nonfinite``: honours the mask but never raises the error flag;
    - ``reads_another_row``: adds a non-particle entry of r to every particle row;
    - ``keeps_initial_z``: adds half of the previous z;
    - ``nonlinear``: adds a quadratic term;
    - ``bakes_regularization``: scales by 1/(1 + lambda) passed as a host scalar to the application kernel;
    - ``bakes_factor``: its factor writes a weight from a host counter of its factorizations;
    - ``stale_factor_graph``: its factor copies the particle factors through the host, which a capture skips, so
      a replayed factor graph keeps the factors of the last eager factorization;
    - ``wrong_code``: raises the error flag to ``NON_POSITIVE_PIVOT`` instead of ``NONFINITE_ITERATION``;
    - ``hides_factor_failure``: its factor clears the status after the actor factors, hiding a failed pivot;
    - ``escalates_unfactored``: its factor raises the status to ``NONFINITE_ITERATION`` where a particle factor is
      still zero, so a pivot that never factored reports another code than one with an older factor;
    - ``fp32_drift``: scales its FP32 application by 1.01 (FP64 unchanged).
    """

    def __init__(self, workspace, kind):
        super().__init__(workspace)
        self.workspace, self.kind, self.calls = workspace, kind, 0
        rows, device = workspace.layout.scalar_dof_count, workspace.device
        self.temporary = wp.zeros(rows, dtype=workspace.dtype, device=device)
        self.before = wp.zeros_like(self.temporary)
        self.weight = wp.ones(1, dtype=workspace.dtype, device=device)
        self.unmasked = wp.zeros(1, dtype=production._DeviceResult, device=device)

    def factor(self, workspace, tolerance):
        if self.kind == "stale_factor_graph":
            if not workspace.device.is_capturing:
                self.factors.assign(self.source.numpy())
            return
        super().factor(workspace, tolerance)
        if self.kind == "hides_factor_failure":
            workspace._status.zero_()
        if self.kind == "escalates_unfactored":
            wp.launch(
                _escalate_unfactored, self.factors.size, [self.factors, workspace._status], device=workspace.device
            )
        if self.kind == "bakes_factor":
            self.calls += 1
            wp.launch(_set_weight, 1, [self.weight, 1.0 / (1.0 + 0.25 * self.calls)], device=workspace.device)

    def buffers(self):
        return (*super().buffers(), self.weight)

    def apply(self, r, z, *, state=None, error=None):
        rows, device = 3 * self.factors.size, r.device
        if self.kind == "ignores_mask" or (self.kind in ("reads_status", "hides_nonfinite") and state is None):
            super().apply(r, z)
            return
        if self.kind in ("reads_status", "hides_nonfinite"):
            if self.kind == "reads_status":
                super().apply(r, self.temporary, state=state, error=error)
            else:
                super().apply(r, self.temporary)
            wp.launch(
                _copy_particle_rows,
                rows,
                [self.temporary, z, self.x_start, state, int(self.kind == "reads_status")],
                device=device,
            )
            return
        if self.kind in ("stale_factor_graph", "hides_factor_failure", "escalates_unfactored", "wrong_code"):
            super().apply(r, z, state=state, error=error)
            if self.kind == "wrong_code" and state is not None:
                wp.launch(_recode, 1, [error], device=device)
            return
        wp.copy(self.before, z)
        super().apply(r, z, state=state, error=error)
        kind = {
            "reads_another_row": _READS_ANOTHER_ROW,
            "keeps_initial_z": _KEEPS_INITIAL_Z,
            "nonlinear": _NONLINEAR,
            "bakes_regularization": _SCALED,
            "fp32_drift": _SCALED,
            "bakes_factor": _WEIGHTED,
        }[self.kind]
        factor = 1.0 / (1.0 + self.workspace._lambda)  # A captured graph keeps the value of its capture.
        if self.kind == "fp32_drift":
            factor = 1.01 if self.workspace.dtype == wp.float32 else 1.0
        masked = state is not None
        wp.launch(
            _perturb,
            rows,
            [
                kind,
                r,
                z,
                self.before,
                self.x_start,
                factor,
                self.weight,
                state if masked else self.unmasked,
                int(masked),
            ],
            device=device,
        )


VIOLATIONS = {
    "owning": set(),
    "ignores_mask": {"mask", "nonfinite"},
    "reads_status": {"mask"},
    "hides_nonfinite": {"nonfinite"},
    "reads_another_row": {"spd"},
    "keeps_initial_z": {"initial_z"},
    "nonlinear": {"linear"},
    "bakes_regularization": {"graph"},
    "bakes_factor": {"factor_repeatable", "graph"},
    "stale_factor_graph": {"graph"},
    "wrong_code": {"nonfinite"},
    "hides_factor_failure": {"factor_failure"},
    "escalates_unfactored": {"factor_failure"},
}
"""The contract checks each control fails; ``owning`` breaks nothing (its factor checks compare owned storage)."""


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
            (UNKNOWN, rf"Unknown preconditioner method '{UNKNOWN}'; known methods: block_jacobi"),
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
        """A tets-only method refuses a linear system without dynamic particles, a single-world method several
        worlds."""
        block_jacobi = api.parse_preconditioner("block_jacobi")
        api.check_scene(block_jacobi, dynamic_particle_count=0, world_count=1)
        api.check_scene(block_jacobi, dynamic_particle_count=8, world_count=3)
        with mock.patch.dict(api.METHODS, {"probe": _probe()}):
            probe = api.parse_preconditioner("probe")
            api.check_scene(probe, dynamic_particle_count=8, world_count=1)
            with self.assertRaisesRegex(
                ValueError, r"The probe preconditioner acts on dynamic tet particles; the linear system has none"
            ):
                api.check_scene(probe, dynamic_particle_count=0, world_count=1)
            with self.assertRaisesRegex(ValueError, r"The probe preconditioner supports one world; .* has 2 worlds"):
                api.check_scene(probe, dynamic_particle_count=8, world_count=2)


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
    with test.assertRaisesRegex(ValueError, rf"Unknown preconditioner method '{UNKNOWN}'"):
        SolverMonolithic(hinge, friction_velocity_scale=0.01, preconditioner=UNKNOWN)
    with mock.patch.dict(api.METHODS, {"probe": _probe()}):
        with test.assertRaisesRegex(ValueError, r"The probe preconditioner acts on dynamic tet particles; .* none"):
            SolverMonolithic(hinge, friction_velocity_scale=0.01, preconditioner="probe")
        # The workspace checks its own layout, so a workspace built without a solver is checked too.
        with test.assertRaisesRegex(ValueError, r"The probe preconditioner acts on dynamic tet particles; .* none"):
            MonolithicLinearWorkspace(
                MonolithicLinearLayout(2, 0),
                MonolithicLinearCapacities(16, 0, 0, 10, 12),
                wp.zeros(0, dtype=int, device=device),
                device=device,
                preconditioner="probe",
            )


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


def _meets_the_contract(test, workspace, precision, *, mixed):
    r = _residual(workspace)
    contract.assert_symmetric_positive_definite(test, workspace, rtol=SYMMETRY[precision])
    if mixed:
        contract.assert_particle_rows_only(test, workspace, r)
    contract.assert_independent_of_initial_z(test, workspace, r)
    contract.assert_linear(test, workspace, r, rtol=SYMMETRY[precision])
    contract.assert_respects_mask(test, workspace, r)
    contract.assert_flags_nonfinite(test, workspace, r)
    contract.assert_repeatable(test, workspace, r)
    contract.assert_factor_repeatable(test, workspace, r)
    contract.assert_reports_factor_failure(test, workspace)
    contract.assert_graph_matches_eager(test, workspace, r)


def test_block_jacobi_meets_the_contract(test, device):
    """Block Jacobi passes the particle preconditioner contract on the mixed articulation and particle system
    (FP32) and on the beam (particle rows only) in both precisions."""
    workspace, _generation = fixtures._ready_system(device, heterogeneous=True)
    _meets_the_contract(test, workspace, "fp32", mixed=True)
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            beam = _beam(device, precision)
            beam.step()
            _meets_the_contract(test, contract.current_workspace(beam.solver), precision, mixed=False)


def test_contract_detects_violations(test, device):
    """Every contract check runs on every control: a control fails exactly the checks of the property it breaks
    (``VIOLATIONS``; the CUDA graph check on CUDA only), and a method that owns storage passes all of them."""
    checks = {
        "spd": lambda t, w, r: contract.assert_symmetric_positive_definite(t, w, rtol=SYMMETRY["fp32"]),
        "particle_rows": contract.assert_particle_rows_only,
        "initial_z": contract.assert_independent_of_initial_z,
        "linear": lambda t, w, r: contract.assert_linear(t, w, r, rtol=SYMMETRY["fp32"]),
        "mask": contract.assert_respects_mask,
        "nonfinite": contract.assert_flags_nonfinite,
        "repeatable": contract.assert_repeatable,
        "factor_repeatable": contract.assert_factor_repeatable,
        "factor_failure": lambda t, w, r: contract.assert_reports_factor_failure(t, w),
    }
    if wp.get_device(device).is_cuda:
        checks["graph"] = contract.assert_graph_matches_eager
    for kind, expected in VIOLATIONS.items():
        with test.subTest(kind=kind):

            def build(option, workspace, kind=kind):
                return _Owning(workspace) if kind == "owning" else _Violation(workspace, kind)

            with mock.patch.dict(api.METHODS, {"control": _probe(build=build, tets_only=False, single_world=False)}):
                workspace, _generation = fixtures._ready_system(device, heterogeneous=True, preconditioner="control")
            r, failed = _residual(workspace), set()
            for name, check in checks.items():
                try:
                    check(test, workspace, r)
                except AssertionError:
                    failed.add(name)
            test.assertEqual(failed, expected & set(checks))


class _Littering(_Owning):
    """``_Owning`` that drops a cycle with pinned memory inside every capture and allocates enough containers to
    start a collection, as a dropped solver and ordinary Python code do."""

    def __init__(self, workspace):
        super().__init__(workspace)
        # Allocated here: a capture must not see the allocation either.
        self.staging = [wp.zeros(4, dtype=int, device="cpu", pinned=True) for _ in range(2)]
        self.cycles = []

    def _litter(self, device):
        if not device.is_capturing:
            return

        class Holder:
            pass

        holder = Holder()
        holder.cycle, holder.staging = holder, self.staging.pop()
        self.cycles.append(weakref.ref(holder))
        del holder
        count = 20 * gc.get_threshold()[0]
        if len([[] for _ in range(count)]) != count or self.cycles[-1]() is None:
            raise AssertionError("a collection freed pinned memory during the capture")

    def factor(self, workspace, tolerance):
        self._litter(workspace.device)
        super().factor(workspace, tolerance)

    def apply(self, r, z, *, state=None, error=None):
        self._litter(r.device)
        super().apply(r, z, state=state, error=error)


def test_graph_check_defers_garbage_collection(test, device):
    """No cycle that holds pinned memory is collected during the two captures of the graph check: the freed memory
    would invalidate the capture (CUDA error 901), whatever the method under test."""

    def build(option, workspace):
        return _Littering(workspace)

    with mock.patch.dict(api.METHODS, {"control": _probe(build=build, tets_only=False, single_world=False)}):
        workspace, _generation = fixtures._ready_system(device, heterogeneous=True, preconditioner="control")
    gc.collect()
    test.assertTrue(gc.isenabled())
    contract.assert_graph_matches_eager(test, workspace, _residual(workspace))
    test.assertTrue(gc.isenabled())
    test.assertEqual(len(workspace._particle_preconditioner.cycles), 2)


def test_precision_check_detects_a_drift(test, device):
    """The FP32-against-FP64 check passes block Jacobi on the beam (the FP64 system copied into the FP32 workspace)
    and fails a method whose FP32 application is 1 % off."""
    r = np.random.default_rng(2).normal(size=_beam(device, "fp64").solver._linear.layout.scalar_dof_count)

    def workspaces(preconditioner=None):
        pair = []
        for precision in ("fp32", "fp64"):
            beam = _beam(device, precision, preconditioner=preconditioner)
            beam.step()
            pair.append(contract.current_workspace(beam.solver))
        return pair

    contract.assert_precisions_agree(test, *workspaces(), r, rtol=PRECISION_AGREEMENT)

    def build(option, workspace):
        return _Violation(workspace, "fp32_drift")

    with mock.patch.dict(api.METHODS, {"control": _probe(build=build)}):
        single, double = workspaces("control")
    with test.assertRaises(AssertionError):
        contract.assert_precisions_agree(test, single, double, r, rtol=PRECISION_AGREEMENT)


def test_solver_prepares_the_preconditioner(test, device):
    """The solver prepares the particle preconditioner once, after the fixed BSR storage and before the first
    assembly, with the tet topology; factorizations follow."""
    calls = []

    class Recording(api.ParticleBlockJacobi):
        def prepare(self, workspace, topology):
            calls.append(("prepare", workspace._fixed_bsr is not None, workspace._generation is None, topology))

        def factor(self, workspace, tolerance):
            calls.append(("factor",))

    def build(option, workspace):
        return Recording(workspace._x_cholesky, workspace.layout.x_scalar_offset)

    with mock.patch.dict(api.METHODS, {"recording": _probe(build=build)}):
        beam = _beam(device, "fp32", preconditioner="recording")
    test.assertEqual(len(calls), 1)
    name, fixed, unassembled, topology = calls[0]
    test.assertEqual((name, fixed, unassembled), ("prepare", True, True))
    np.testing.assert_array_equal(topology.tet_indices, beam.model.tet_indices.numpy().reshape(-1, 4))
    np.testing.assert_array_equal(topology.particle_to_dynamic, beam.solver._particle_mapping.numpy())
    test.assertEqual(int((topology.particle_to_dynamic >= 0).sum()), beam.solver._layout.dynamic_particle_count)
    stats = beam.step()
    test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
    test.assertEqual(sum(1 for c in calls if c[0] == "factor"), stats.factor_setup_count)
    with test.assertRaisesRegex(ValueError, "prepared once"):
        beam.solver._linear.prepare_particle_preconditioner(topology)


@wp.kernel
def _flag_status(status: wp.array[int], code: int):
    wp.atomic_max(status, 0, code)


def test_factor_failure_climbs_the_ladder(test, device):
    """A method whose factor flags a non-positive pivot fails that attempt: the step climbs the regularization
    ladder and solves on the next value, and its Stats count the failed attempt."""

    class FailingOnce(api.ParticleBlockJacobi):
        calls = 0

        def factor(self, workspace, tolerance):
            FailingOnce.calls += 1
            if FailingOnce.calls == 1:  # Host test logic: the beam runs eager.
                code = int(MonolithicLinearStatus.NON_POSITIVE_PIVOT.value)
                wp.launch(_flag_status, 1, [workspace._status, code], device=workspace.device)

    def build(option, workspace):
        return FailingOnce(workspace._x_cholesky, workspace.layout.x_scalar_offset)

    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            FailingOnce.calls = 0
            with mock.patch.dict(api.METHODS, {"failing": _probe(build=build)}):
                beam = _beam(device, precision, preconditioner="failing")
            stats = beam.step()
            test.assertEqual(stats.status, beam.solver.Status.SUCCESS, stats.failure_reason)
            attempts = stats.variational["linear_direction_attempts"]
            test.assertEqual(stats.factor_failure_count, 1)
            test.assertEqual(stats.factor_setup_count, len(attempts) + 1)
            test.assertEqual(FailingOnce.calls, stats.factor_setup_count)
            test.assertGreaterEqual(stats.regularization_retries, 1)


def test_stats_count_constraint_solves(test, device):
    """The extra PCG solves of constraint rows count in the step's applications, not in its direction attempts."""
    model, _anchors, _axis, _travel = pair_model(device, newton.JointType.REVOLUTE)
    solver = make_solver(model)
    state = solver.create_state(dt=0.001)
    state.body_f.assign(np.array([[1.2, -0.83, 0.61, 0.27, 0.47, -0.31], [-0.19, 0.62, 0.33, -0.12, 0.23, 0.17]]))
    solver.step(state, state, model.control(), dt=0.001)
    stats = solver.last_stats
    test.assertTrue(stats.converged, (stats.status, stats.failure_reason))
    attempts = sum(a["preconditioner_applications"] for a in stats.variational["linear_direction_attempts"])
    test.assertGreater(attempts, 0)
    test.assertGreater(stats.preconditioner_applications, attempts)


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
    test_contract_detects_violations,
    test_precision_check_detects_a_drift,
    test_solver_prepares_the_preconditioner,
    test_factor_failure_climbs_the_ladder,
    test_stats_count_constraint_solves,
):
    add_function_test(TestPreconditionerInterface, _test.__name__, _test, devices=devices)
add_function_test(
    TestPreconditionerInterface,
    test_graph_check_defers_garbage_collection.__name__,
    test_graph_check_defers_garbage_collection,
    devices=[device for device in devices if device.is_cuda],
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
