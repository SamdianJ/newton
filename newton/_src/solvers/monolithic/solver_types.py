# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solver definitions shared by the coupled solver without importing a solver implementation."""

from __future__ import annotations

import enum
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from .convergence import ConvergencePolicy


@dataclass(frozen=True, slots=True, kw_only=True)
class ClothInput:
    """Experimental monolithic shell input; arrays are copied during construction.

    Triangle IDs select Model triangles. Bending is (alpha, beta) in N m;
    thickness is in m and surface density in kg/m^2. Native membrane
    coefficients come from Model.tri_materials.

    An orthotropic sheet gives four stiffnesses per response instead, in the
    warp (1) and weft (2) directions of the rest shape: ``membrane_stiffness`` is
    (C11, C22, C12, C66) in N/m, with the small-strain energy
    (C11 e1^2 + C22 e2^2 + 2 C12 e1 e2 + C66 g^2) / 2 per rest area for the
    extensions e1, e2 and the shear angle g; it replaces the coefficients in
    Model.tri_materials, which must then be zero. ``bending`` of length four is
    (B11, B22, B12, B66) in N m, likewise for the curvatures and twice the
    twist. Either response can stay isotropic: lambda + 2 mu, lambda and mu
    are C11, C12 and C66; alpha + beta, alpha and beta / 2 are B11, B12 and
    B66. ``warp`` is the warp direction at rest, in the coordinates of
    the rest shape: one vector, or one per triangle in the order of
    ``triangle_ids``. It is projected onto each triangle, needs no unit
    length, and only the axis matters, not the sign. A strip cut along the
    warp has the small-strain modulus C11 - C12^2 / C22 in N/m. Large strains
    add stiffness along both directions and in shear to the isotropic energy,
    which needs C66 > 0 and -min(C66, (min(C11, C22) - C12) / 2) < C12 <
    min(C11, C22), stricter than a positive definite matrix. Bending depends
    on the mesh: only a grid with parallel diagonals twists by B66 (see the
    guide on monolithic cloth).

    ``membrane_damping`` and ``bending_damping`` are relaxation times [s]: the
    sheet resists the rate of its strain and curvature with that time times its
    small-strain stiffness, so a mode of angular frequency w has the damping
    ratio w / 2 times it if the sheet's own stiffness drives the mode, less by
    the share of gravity and tension otherwise, and no rigid motion is damped.
    ``air_drag`` is
    (normal, tangential) [kg/m^3]: still air pushes a rest area A that moves at
    the speed v along its normal back with A k v^2, and likewise along its plane;
    k is half the air density times the drag coefficient of both sides together.
    Implicit time steps damp motion on their own, about w dt / 2; see
    ``SolverMonolithic.get_cloth_dissipation`` for the part of these inputs.

    ``rest_positions`` is the stress-free shape [m], one position per vertex of
    the sheet in the order of their Model indices; ``None`` takes
    Model.particle_q. With it Model.particle_q is only where the sheet starts
    and where its fixed vertices are held, so a sheet can start stretched
    between clamps, folded or draped. Area, mass, contact weights, curvature
    and ``warp`` belong to the rest shape. Its place in space does not matter.

    Shells share the global solve
    with other supported actors. Shape contact and optional experimental
    weighted point-cloud inter/self contact use the same solve.
    ``friction_coefficient`` is this shell's side of its contact pairs
    (``None``: the solver's ``friction_coefficient``); see ``contact_friction``.
    """

    triangle_ids: tuple[int, ...]
    bending: tuple[float, ...]
    thickness: float
    surface_density: float
    friction_coefficient: float | None = None
    membrane_stiffness: tuple[float, float, float, float] | None = None
    warp: tuple[float, float, float] | tuple[tuple[float, float, float], ...] | None = None
    membrane_damping: float = 0.0
    bending_damping: float = 0.0
    air_drag: tuple[float, float] = (0.0, 0.0)
    rest_positions: tuple[tuple[float, float, float], ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CableInput:
    """Experimental finite-EA open DER chain with quasi-static material angles.

    EA is in N; bending is an SPD 2x2 material tensor and GJ is in N m^2.
    Radius is a circular contact envelope in m, density is in kg/m, and
    rest_theta is unwrapped radians. Each rest_director is a unit vector
    perpendicular to its edge. Cables share the global nonlinear solve with
    shape contact and, optionally, experimental cable self and inter-cable
    contact (``cable_contact``); cable-cloth and cable-tet contacts, closed
    loops and branching are not available. ``friction_coefficient`` is this
    cable's side of its shape contact pairs (``None``: the solver's
    ``friction_coefficient``); cable-cable friction uses ``cable_contact``.
    """

    particle_ids: tuple[int, ...]
    EA: float
    bending: tuple[tuple[float, float], tuple[float, float]]
    GJ: float
    radius: float
    linear_density: float
    rest_theta: tuple[float, ...]
    rest_director: tuple[tuple[float, float, float], ...]
    fixed_theta: tuple[bool, ...]
    friction_coefficient: float | None = None


class Status(enum.Enum):
    NOT_RUN = "not_run"
    SUCCESS = "success"
    CONTACT_OVERFLOW = "contact_overflow"
    NONFINITE = "nonfinite"
    TET_INVERSION = "tet_inversion"
    TET_PROJECTION_FAILURE = "tet_projection_failure"
    # A free cable common angle carries a net applied or shape-contact torque: no static solution, found while
    # evaluating the residual, before that iterate's linear solve (a line-search trial records it as a domain failure).
    CABLE_SPIN_INCOMPATIBLE = "cable_spin_incompatible"
    LINEAR_NON_POSITIVE_CURVATURE = "linear_non_positive_curvature"
    LINEAR_PRECONDITIONER_NOT_SPD = "linear_preconditioner_not_spd"
    PRECONDITIONER_FACTORIZATION_FAILED = "preconditioner_factorization_failed"
    LINEAR_MAX_ITERATIONS = "linear_max_iterations"
    LINE_SEARCH_EXHAUSTED = "line_search_exhausted"
    REGULARIZATION_EXHAUSTED = "regularization_exhausted"
    NONLINEAR_STAGNATION = "nonlinear_stagnation"
    NONLINEAR_MAX_ITERATIONS = "nonlinear_max_iterations"


class MaterialModel(str, enum.Enum):
    """Experimental solver-wide P1 material selection."""

    KIM_STABLE_NO_LOG = "kim_stable_no_log"
    SMITH_LOG_STABILIZED = "smith_log_stabilized"


class MassMode(str, enum.Enum):
    """Experimental solver-wide P1 mass discretization."""

    LUMPED = "lumped"
    CONSISTENT = "consistent"


class Precision(enum.Enum):
    """Construction-time precision of every solver array."""

    FP64 = "fp64"
    FP32 = "fp32"


class PCGMode(str, enum.Enum):
    """Experimental PCG observation level, fixed at construction.

    Both modes run the same masked PCG. ``DIAGNOSTIC`` additionally records
    every checkpoint's true-residual group norms; ``PRODUCTION`` permits CUDA
    graph capture.
    """

    DIAGNOSTIC = "diagnostic"
    PRODUCTION = "production"


@dataclass(frozen=True, slots=True)
class JointTerms:
    """Opt in to scalar joint physics; omitted terms retain V0.1 rejection.

    Gains, bounds, friction magnitudes and effort/velocity limits come from
    Model and are copied at solver construction. Rebuild after changing
    them. Position/velocity targets come from Control each step. Target
    trajectory generation and speed limiting remain the caller's job.
    """

    implicit_pd: bool = False
    """Use the scalar target mode and saturate the total drive effort."""
    limits: bool = False
    """Enable lower/upper penalty and outward-only limit damping."""
    friction: bool = False
    """Enable regularized Coulomb joint friction."""
    limit_width: tuple[float, ...] | None = None
    """Positive activation widths per DOF [rad or m]; required for limits."""
    friction_velocity_scale: tuple[float, ...] | None = None
    """Positive smoothing speeds per DOF [rad/s or m/s]; required for friction."""


@dataclass(frozen=True, slots=True)
class Stats:
    """Immutable diagnostics; unmeasured numerical fields contain NaN.

    Linear residual ratios are measured by actual-operator post-checks;
    they remain NaN if the step does not invoke a linear solve.

    Internal ``variational`` residual and material reaction vectors are independent,
    read-only NumPy snapshots in solver precision. Exporters convert them to lists
    on demand. Residual is the last reported iterate of ``step_generation`` (absent
    before the first report); reactions are captured during candidate publication
    (absent if publication was not reached). On rollback either can describe a
    discarded candidate, not the returned state. Published and stopped steps
    report the final candidate. Input rejection before iteration keeps prior Stats.

    ``variational["repeated_rollback"]`` is present only on a step that rolled back from the input of
    the previous rolled-back step (state, control, time step, floating-root drive limits and gravity,
    bit for bit): ``count`` such repeats so far and ``first_generation``, the first rollback's step.
    """

    status: Status
    material_model: str | None = None
    mass_mode: str | None = None
    tet_config_identity: str | None = None
    failure_reason: str | None = None
    converged: bool = False
    variational: Mapping | None = None
    """Internal diagnostics; ``convergence_groups`` maps each row group to its largest ``|r|/tau`` and its count of rows that passed only within their rounding allowance."""
    rolled_back: bool = False
    step_generation: int = 0
    accepted_generation: int = 0
    nonlinear_iterations: int = 0
    line_search_iterations: int = 0
    linear_iterations: int = 0
    linear_scheduled_slots: int = 0
    """Sum of scheduled production slots; conditional graphs stop after terminal batches."""
    pcg_policy: str | None = None
    """Most recent linear solve's numerical scheduling and restart policy."""
    linear_converged_at_slot: int = -1
    """Most recent production solve's acceptance slot, or -1."""
    linear_last_checked_slot: int = -1
    """Most recent production solve's last valid true-residual checkpoint."""
    linear_failure_slot: int = -1
    """Most recent production solve's first numerical failure slot, or -1."""
    linear_output_valid: bool = False
    """Whether the most recent production solve published a finite direction."""
    regularization_retries: int = 0
    predictor_fallbacks: int = 0
    """Restarts of the step from its start x_n (0 or 1): the inertial prediction left the local domain or
    failed the shape-contact geometry checks. ``variational["predictor_fallback"]`` holds the trigger
    (``"domain"`` or ``"contact_geometry"``) and the first failure."""
    matrix_assembly_count: int = 0
    matrix_nnz: int = 0
    triplet_count: int = 0
    triplet_capacity: int = 0
    owner_generation: int = -1
    preconditioner_kind: str = "none"
    """Method of the particle block preconditioner (the ``preconditioner`` option), e.g. ``"block_jacobi"``."""
    factor_setup_count: int = 0
    """Total actual factor attempts across all current assemblies in this step."""
    factor_failure_count: int = 0
    """Total failed factor attempts across all current assemblies in this step."""
    preconditioner_applications: int = 0
    """Preconditioner applications that ran in this step's linear solves."""
    q_block_count: int = 0
    """Number of articulation Cholesky blocks in the selected preconditioner."""
    particle_block_count: int = 0
    """Number of dynamic-particle 3x3 blocks in the selected preconditioner."""
    warm_start: str | None = None
    """Most recent solve's initial-guess mode; None when no solve started."""
    linear_scale_generation: int = -1
    """Assembly sequence of the most recent solve, which can precede the current scale."""
    rho: float = math.nan
    """Normalized global scaled residual [dimensionless]; NaN when unmeasured."""
    rho_q: float = math.nan
    """Normalized joint scaled residual [dimensionless]; NaN when unmeasured."""
    rho_x: float = math.nan
    """Normalized particle scaled residual [dimensionless]; NaN when unmeasured."""
    merit_initial: float = math.nan
    """``merit_final`` at the first evaluation of the step [dimensionless]."""
    merit_q_initial: float = math.nan
    """Joint ``merit_q_final`` at the first evaluation of the step [dimensionless]."""
    merit_x_initial: float = math.nan
    """Particle ``merit_x_final`` at the first evaluation of the step [dimensionless]."""
    merit_final: float = math.nan
    """RMS of ``r_i / tau_i`` over all rows at the last evaluation [dimensionless]; on rollback this can describe a discarded state."""
    merit_q_final: float = math.nan
    """RMS of ``r_i / tau_i`` over joint rows at the last evaluation [dimensionless]."""
    merit_x_final: float = math.nan
    """RMS of ``r_i / tau_i`` over particle rows at the last evaluation [dimensionless]."""
    merit_reference: float = math.nan
    """RMS of ``r0_i / tau_i`` over all rows, for the step-start residual ``r0`` [dimensionless]."""
    merit_q_reference: float = math.nan
    """RMS of ``r0_i / tau_i`` over joint rows [dimensionless]."""
    merit_x_reference: float = math.nan
    """RMS of ``r0_i / tau_i`` over particle rows [dimensionless]."""
    convergence_ratio: float = math.nan
    """Largest ``|r_i| / tau_i`` over all rows at the last evaluation; the step converges when it is <= 1."""
    convergence_ratio_q: float = math.nan
    """Largest ``|r_i| / tau_i`` over joint rows."""
    convergence_ratio_x: float = math.nan
    """Largest ``|r_i| / tau_i`` over particle rows."""
    scale_generation: int = -1
    """Assembly sequence of the reported merits and ratios."""
    raw_residual_q_norm: float = math.nan
    """Unscaled joint L2 norm [mixed N, N*m]; diagnostic only."""
    raw_residual_x_norm: float = math.nan
    """Unscaled particle L2 norm [N]; diagnostic only."""
    scaled_step: float = math.nan
    """RMS of the last accepted alpha*y in its solve scale; NaN before acceptance."""
    scaled_step_q: float = math.nan
    """Joint RMS of the last accepted alpha*y in its solve scale."""
    scaled_step_x: float = math.nan
    """Particle RMS of the last accepted alpha*y in its solve scale."""
    residual_floor_global: float = math.nan
    """Actual global scaled linear residual denominator floor."""
    residual_floor_q: float = math.nan
    """Actual joint scaled linear residual denominator floor."""
    residual_floor_x: float = math.nan
    """Actual particle scaled linear residual denominator floor."""
    accepted_alpha: float = math.nan
    lambda_value: float = math.nan
    true_residual_recomputations: int = 0
    residual_replacements: int = 0
    active_sample_count: int = 0
    soft_contact_pair_count: int = 0
    published_contact_generation: int = -1
    max_penetration: float = math.nan
    """Maximum contact penetration in the returned state [m]."""
    min_det_f: float = math.nan
    """Minimum evaluated tet deformation determinant [dimensionless]."""
    contact_force_imbalance: float = math.nan
    contact_moment_imbalance: float = math.nan
    generalized_projection_error: float = math.nan
    contact_sign_error: float = math.nan
    contact_history: Mapping[str, float | int] | None = None
    """Final per-step contact/history audit; None in the q-only diagnostic."""
    joint_force_generation: int = -1
    """Step generation of returned-state joint diagnostics; -1 when absent."""
    joint_pd_force: tuple[float, ...] | None = None
    """Actual saturated PD forces [N*m or N] per joint DOF."""
    joint_limit_force: tuple[float, ...] | None = None
    """Physical lower/upper limit forces in the returned state."""
    joint_friction_force: tuple[float, ...] | None = None
    """Physical joint friction forces in the returned state."""
    joint_pd_saturated: tuple[bool, ...] | None = None
    """Whether each returned-state PD output is at its effort bound."""
    joint_limit_damping_power: tuple[float, ...] | None = None
    """Limit damping mechanical power [W]; nonpositive."""
    joint_friction_power: tuple[float, ...] | None = None
    """Regularized joint friction mechanical power [W]; nonpositive."""
    timings: Mapping[str, float | None] = field(default_factory=lambda: MappingProxyType({}))
    """Measured durations [ms], or None for unmeasured entries."""

    def __post_init__(self):
        object.__setattr__(self, "timings", MappingProxyType(dict(self.timings)))


@dataclass(frozen=True, slots=True)
class _SolverMonolithicInternalConfig:
    """Portable CPU/CUDA settings from the versioned P0 component and trajectory calibration.

    The historical component, float32 reduction, coordinate-ULP and trajectory
    calibration driver is preserved in the P4 legacy archive.
    """

    epsilon_d: float = 1.0e-6
    residual_floor_global: float = 1.7210128930635914e-4
    residual_floor_q: float = 2.1090331703277343e-5
    residual_floor_x: float = 1.7099733184977595e-4
    convergence: ConvergencePolicy = field(default_factory=ConvergencePolicy)
    """Per-row physical convergence tolerances."""
    det_f_guard: float = 0.2
    regularization_values: tuple[float, ...] = (0.0,)


class _StepFailure(RuntimeError):
    """A failed step with its status and reason.

    A failure raised by an evaluation check also names its source: ``check`` is
    the producer's check binding ``(owner, field, statuses, message)`` whose flag
    was set, ``code`` that flag's nonzero code, ``values`` the check's flag
    values and ``concurrent`` whether the same evaluation also failed its
    finiteness check or another check. They are None (``concurrent`` False)
    otherwise.
    """

    def __init__(
        self,
        status: Status,
        reason: str,
        *,
        check: tuple | None = None,
        code: int | None = None,
        values: tuple[int, ...] | None = None,
        concurrent: bool = False,
    ):
        self.status = status
        self.check = check
        self.code = code
        self.values = values
        self.concurrent = concurrent
        super().__init__(reason)
