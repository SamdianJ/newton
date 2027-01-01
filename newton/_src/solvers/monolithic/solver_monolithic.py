# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Complete monolithic q+x solver with transactional state and force publication."""

import math
import os
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import warp as wp

from ...sim import Model
from ..solver import SolverBase
from . import constraints, convergence, iteration_device, state_checks
from . import coupled_kernels as kernels
from .actors import ActorTable, articulation_view, tet_view
from .articulation import ArticulationObjective, _TreeKinematics
from .cable_contact import _CableContact
from .cable_gauge import CableGauges
from .cable_operator import CableOperator
from .cable_system import CableBlock
from .cloth_contact_point_cloud import _PointCloudContact
from .cloth_system import ClothBatch
from .config import GLOBALIZATION, MonolithicConfig
from .contact_angular import _AngularFriction, angular_velocity_scale
from .contact_forces import MonolithicContactForces
from .contact_friction import ContactFriction
from .contact_pipeline import _PooledContactObjective, _SpatialContactObjective
from .contact_pipeline import _SpatialContactObjective as ContactObjective
from .contact_stiffness import ContactStiffness, default_stiffness
from .coupled_state import CoupledState
from .floating import FloatingRoots
from .iteration import iterate, measure
from .joint_parameters import JointParameters
from .linear import MonolithicLinearWorkspace
from .linear_types import (
    MonolithicLinearCapacities,
    MonolithicLinearGeneration,
    MonolithicLinearLayout,
    MonolithicLinearStatus,
)
from .material_inputs import _MaterialInputs
from .mimic import ScalarMimic, scalar_relations
from .model_values import ClothModelValues
from .preconditioner_api import ParticleTopology
from .problem import _MonolithicProblem
from .producers import build_producers
from .rigid import RigidObjective
from .scalar_constraints import HardScalarRows, ScalarCoordinates, partition
from .segment_graph import _SegmentGraphCache
from .self_collision import SelfCollision
from .solver_types import (
    CableInput,
    ClothInput,
    JointTerms,
    MassMode,
    MaterialModel,
    PCGMode,
    Precision,
    Stats,
    Status,
    _SolverMonolithicInternalConfig,
    _StepFailure,
)
from .step_input import RolledBackInput
from .surface_field import SurfaceReader, require_published
from .tet_assembly import (
    build_tet_triplet_pattern,
    create_tet_assembly_workspace,
)
from .tet_attachment import TetAttachment, parse_attachments, resolve_attachments
from .tet_attachment_contact import BondedFaces
from .tet_contact import TARGET_VERTICES as TET_TARGET_VERTICES
from .tet_contact import _TetContact
from .tet_precision import TetObjective
from .tet_volume import OperatorSum, VolumeOperator
from .vertex_targets import FixedVertexTargets


def _diagnostic_snapshot(array):
    """Own a read-only host copy, including when CPU numpy() aliases solver storage."""
    value = array.numpy().copy()
    value.setflags(write=False)
    return value


class _AbsentTet:
    """Stand in for a scene without a tet: no rows or energy, and an undeformed det F."""

    def __init__(self, model, dtype):
        device = model.device
        self.ids = wp.zeros(0, dtype=int, device=device)
        self.mapping = wp.full(model.particle_count, -1, dtype=int, device=device)
        self.residual = wp.zeros(0, dtype=wp.vec3d if dtype == wp.float64 else wp.vec3, device=device)
        self.absolute = wp.zeros_like(self.residual)
        self.parts = wp.zeros(0, dtype=dtype, device=device)
        self.min_det_f = wp.ones(1, dtype=dtype, device=device)
        self.flags = wp.zeros(1, dtype=int, device=device)
        self.physics = SimpleNamespace(dynamic_mass_diagonal=wp.zeros(0, dtype=float, device=device))

    def evaluate(self, *args, **kwargs):
        """Contribute nothing; there are no tet coordinates."""


class SolverMonolithic(SolverBase):
    """Keep strict defaults; opt in to masked contact and stopped publication.

    Model topology, physics, geometry (including SDF storage), and solver
    policies must remain unchanged for this solver's lifetime. Rebuild after
    changes; runtime mutation of these inputs is unsupported and not checked.
    Control targets/forces, state external forces, gravity and dt are step inputs.
    Edit coordinates through reset_state or load_checkpoint to keep history valid.

    The optional experimental ``residual_tolerances`` accepts a
    ``SolverMonolithic.ResidualTolerances`` with one dimensionless relative
    target and absolute force [N] and torque [N m] targets for each row.
    The chosen values enter the checkpoint identity. Omit the option to use
    the precision-specific production targets.

    Set ``pcg_initial_guess="refined_banded"`` to seed small explicitly
    assembled CUDA FP32 cloth operators with a SciPy banded Cholesky solve
    and FP32 residual refinement. Unsupported operators, unavailable SciPy
    or failed factorizations use the zero initial guess. All candidates pass
    through the normal PCG true-residual checks and direction qualification.

    With pcg_initial_guess="sparse_cholesky", CUDA FP32 assembled systems can
    use an optional cuDSS 0.6 Cholesky seed. A retained factor must satisfy a
    residual test against the current unsymmetrized matrix. Without the library
    or on an unsuccessful factorization, PCG starts from zero.

    Spatial contact candidates refresh at Newton boundaries and remain frozen
    through trials, with zero additional law margin. Unbounded trials can miss
    contacts. The convergence reference is the residual at the step's first
    iterate, evaluated with the same spatial candidates.
    ``contact_candidate_capacity`` defaults to the model's static sample upper bound, and
    factor capacity defaults to three times that bound. Capacity is fixed for
    the solver lifetime; overflow reports dropped contacts and rolls back the step.

    Contact uses the C-IE law and trials use ArmijoOrResNorm acceptance. C-IE
    energy is not a potential, so Armijo acceptance is heuristic, not a
    variational guarantee.

    Experimental ``cloth_contact`` enables weighted cloth inter/self contact.
    Its dictionary configures ``inter``/``self``, ``radius`` [m],
    ``normal_stiffness`` [N/m^3], bounded ``candidate_capacity`` and
    ``support_capacity``, and optional ``candidate_padding`` [m]. Self contact
    excludes material-reference distances
    strictly below ``self_exclusion_ratio * radius + (hA+hB)/2 + normal_smoothing``.
    The dimensionless ratio defaults to 1.5 and must exceed 1 when self contact
    is enabled. Reference-near nonlocal sheets remain excluded after deformation.
    This rule also applies to nodes incident to the sampled triangle.
    These are runtime-only experimental settings, not USD attributes. The default
    cloth contact is disabled. Radius adds to both half-thicknesses; finite sampling and
    discrete detection do not guarantee material-layer spacing or no crossing.
    This configuration is fixed for the solver lifetime and checkpoint identity.

    Experimental ``cable_contact`` enables cable self and inter-cable
    contact on centerline positions; the contact radius of each cable is its
    ``CableInput.radius``. Its dictionary configures ``self``/``inter`` (bool,
    default True, not both False), ``normal_stiffness`` (line stiffness [N/m^2],
    default 1e5, not qualified for fast crossings; see the cable guide),
    ``index_exclusion`` (int >= 3, default 3),
    ``arc_exclusion_factor`` (default pi/2: a cable ignores itself within that
    multiple of twice its radius in rest arc length), ``samples_per_edge`` (2 or
    3, default 3), bounded ``candidate_capacity`` and ``support_capacity``, and
    ``candidate_padding`` [m] (default the largest cable radius). Every rest edge
    must be at most four times the smallest radius of the cables it can touch.
    The penalty smoothing width is the shared ``normal_smoothing``. Detection is
    discrete at each Newton refresh; fast crossings are not prevented, and a
    segment stretched beyond 1.5 times its rest length fails the step as invalid
    geometry. Zero padding and zero capacities are accepted (zero capacity
    reports any contact as overflow). This configuration is fixed for the solver
    lifetime and checkpoint identity. ``get_cable_contact_diagnostics`` returns
    publication-bound counts, loads and overlaps; enabled checkpoints use schema
    9 (10 together with ``cloth_contact``).

    Cable contact accepts an optional ``friction_coefficient`` (default zero) and
    ``friction_velocity_scale`` (default 0.01 m/s). Each quadrature sample uses
    one lagged Coulomb contact per connected loaded target arc. Its closest
    material points, tangent plane and net compressive load are frozen at the
    step start. The law reaches sliding friction at the velocity scale. Below
    it, smooth friction allows creep; it carries no cross-step stick history.
    Its Newton tangent is exact, except at a patch whose slip points against
    its slip at the previous Newton iterate: there the curvature along the
    slip is that of the friction energy's quadratic upper bound. Rolling and
    twist friction are outside this centerline model.

    Experimental ``tet_contact`` enables frictionless contact between different
    tet bodies (two or more; same-body self-contact is not modeled). Its
    dictionary requires ``normal_stiffness`` (face stiffness [Pa/m]) and
    ``thickness`` (contact thickness eps [m]), and accepts
    ``candidate_padding`` [m] (default ``thickness``), ``normal_smoothing`` [m]
    (penalty smoothing width, default the solver's ``normal_smoothing``) and
    bounded ``candidate_capacity`` (sample/target-tet contacts, default
    min(2^20, max(64, 2 x samples)); at most samples x (tets - 1) can occur)
    and ``support_capacity`` (default 30 x candidate_capacity). The
    sample-triangle pair buffer of the candidate query is fixed at 16 x
    ``candidate_capacity`` (not a key): raise ``candidate_capacity`` to
    enlarge it, as a capacity at the structural maximum of contacts can still
    overflow it when samples see many triangles. Samples are
    the P1Q3 points of every boundary triangle and every boundary vertex; the
    sign of the sample distance comes from the target's generalized winding
    number. The distance is a soft minimum over the candidate triangles,
    d_min - kappa log sum_t exp(-(d_t - d_min) / kappa) with kappa = 1e-6 m
    (a fixed constant), over the triangles within 40 kappa of the nearest
    and at most 6 of them, tapered to d_min as d_min goes to 0: it is never
    larger than the nearest distance and at most kappa log 6 (about 1.8 um)
    smaller, and it equals it when one triangle is that near. It keeps the
    gradient continuous where the nearest triangle changes (a sample above
    a concave crease), except within 30 um of the target surface, where the
    offset tapers off: there part of that jump remains, and with near-tied
    triangles the normal energy is not convex (more so for a larger
    thickness, the curvature scaling with thickness / 30 um^2). A loaded
    contact touching more than 7 target vertices fails the step as
    ``CONTACT_OVERFLOW``. Detection is discrete at each
    Newton refresh: fast crossings are not prevented and deep penetration can be
    pushed out on the wrong side. Bodies must start without intersection: the
    check at construction, ``create_state`` and ``reset_state`` (host FP64, zero
    tolerance) raises ``TetIntersectionError``, so bodies must start with a
    gap; pre-compressed samples are listed in ``tet_contact_report``. The
    configuration is fixed for the solver lifetime and checkpoint identity.
    With tet contact the state publishes ``tet_contact_particle_force`` (also
    added to the contact particle force) and a five-value summary read by
    ``get_tet_contact_diagnostics``; the checkpoint schema version is the
    one without tet contact plus 200.

    ``tet_volume_average`` lets the bulk modulus of Smith tets act once per vertex, on the volume-weighted mean of
    the volume changes around it, which keeps nearly incompressible bodies from locking. It is off by default and
    part of the checkpoint identity. A body whose bulk modulus ``lambda + 2 mu / 3`` is negative is refused.

    Experimental ``tet_attachment`` bonds tet vertices to articulation links. It is a list of ``{"body": index,
    "particles": indices}``; the vertices keep their mass and follow the link rigidly from their place at the Model's
    joint coordinates, and the tet's forces on them act on the joints. One tet can be bonded to one link; a link can
    carry several. The mass and inertia of the link in the Model must not include the tet. Bonded tets need
    ``material_model="smith_log_stabilized"`` and exclude ``tet_contact``, ``cloth_inputs`` and ``cable_inputs``.
    Shapes touch their surface as for other tets, and the contact forces on bonded vertices act on the joints. Two
    kinds of samples are left out: those against the shapes of the tet's own link and of links welded to it, and
    those of faces with three bonded vertices; the solver warns about such faces that no shape of the link covers.
    A state whose joint coordinates or rates differ from the Model's needs ``place_attached_tets`` first.
    ``get_attachment_wrenches`` returns the published wrench on each link, and
    ``Stats.variational["tet_attachment_deviation"]`` the largest distance [m] between where the step moved a bonded
    vertex and where the published joint coordinates put it (rounding only).

    ``box_sample_spacing`` [m] optionally refines box source faces for contact outside
    same-tree pairs. By default these faces use 12 triangles with three samples each.

    ``contact_stiffness`` [Pa/m] is one number for every shape contact, or a table
    ``{"default": k, "sides": {key: k}, "overrides": [{"pair": (a, b),
    "stiffness": k}]}`` whose keys are those of ``contact_friction``. A pair takes
    its override, else the value of the side that has one, else the default; two
    sides with different values and contact samples between them need an override,
    and an entry whose side or pair has no contact sample is an error. The table
    is resolved once at construction and is part of the checkpoint identity.
    ``cloth_contact``, ``cable_contact`` and ``tet_contact`` keep their own
    stiffness.

    Experimental ``contact_friction`` sets friction coefficients per shape and
    per contact pair for shape contact and cloth point-cloud contact; without it
    every pair uses ``friction_coefficient``. ``source`` is ``"global"``
    (default; every shape uses ``friction_coefficient``) or ``"model"`` (each
    shape uses ``Model.shape_material_mu``; the solver then warns about other
    Model contact material fields it ignores). Cloth and cable inputs use
    their own ``friction_coefficient`` (default the solver's); every tet body
    shares the option's ``tet`` entry ``{"mu": value}``, which covers tet-shape
    contact only (``tet_contact`` is frictionless). Two sides combine by
    ``combine``: ``"max"`` (default), ``"min"``, ``"mean"`` or ``"geometric"``.
    ``overrides`` is a list of ``{"pair": (a, b), "mu": value}`` entries that
    replace the combination for one unordered pair; a side is a shape index, a
    unique ``shape_label`` (full or last segment), ``("cloth", i)``,
    ``("cable", i)`` or ``"tet"`` (every tet body). Optional ``mu_torsional``
    and ``mu_rolling`` entries [m] set that pair's torsional and rolling
    friction (below). Coefficients are resolved once per contact
    sample and must be finite and nonnegative; an override that matches no
    contact sample or point-cloud pair (two cloth inputs touch only with
    ``inter`` on and in compatible worlds), a repeated pair and cable-cable
    pairs (``cable_contact`` owns them) are errors. The coefficients are read
    once at construction and are part of the checkpoint identity. The Model
    warning follows Python's default filter: once per message text and calling
    line in a process.

    Torsional and rolling friction act between rigid bodies, links and static
    shapes (not in tet, cloth or cable contact) on every shape pair whose
    combined ``mu_torsional`` or ``mu_rolling`` [m] is positive: with
    ``"source": "model"`` from ``Model.shape_material_mu_torsional`` and
    ``shape_material_mu_rolling`` (the ``ModelBuilder`` defaults are
    positive), otherwise only through overrides. Each pair has one term: its
    contact samples in both directions add into one step-start load N and one
    normal n from b to a (the load-weighted mean of the sample normals;
    separate patches merge), frozen for the step, and the term carries N times
    the coherence ``|sum of the loads times their normals| / N``, so loads
    cancelling on opposite sides contribute little. With phi the relative
    rotation of the step, its energy is ``mu_t N psi(|n . phi|) + mu_r N
    psi(|phi - (n . phi) n|)`` with the C-IE regularization psi and the falloff
    angle ``angular_friction_velocity_scale`` [rad/s, default 0.1] times dt:
    the torque reaches mu N once the relative rotation per step exceeds that
    angle, and a torque below mu N creeps at ``omega_s (1 - sqrt(1 - tau /
    (mu N)))``. Mixing torsion and rolling, the torque exceeds mu N by at most
    the factor ``1 + theta^2 / 24`` for a relative rotation theta per step. The
    term adds to the distributed tangential friction of a contact patch. It is
    a potential within the step (the energy acceptance stays variational), its
    torques are published in ``contact_body_force`` and ``contact_joint_force``
    (not in ``actor_contact_pairs``), and its pair table, coefficients and
    velocity scale are part of the checkpoint identity.

    With ``contact_search_tangent="positive_semidefinite"``, Newton directions discard
    negative local contact curvature. Physical forces, trial evaluations and the
    final signed tangent check use the scene's contact law. With the default
    ``"signed"``, a Newton round whose signed tangent has a non-positive diagonal
    entry (finite negative curvature: a load near a curved or smoothed edge, or a
    small one just outside an unsmoothed box edge, can outweigh the inertia), or is indefinite so that no regularization of
    the ladder yields a direction (cloth landing on a convex target), takes its
    direction from the projected tangent;
    ``Stats.variational["projected_search"]`` lists those rounds (and
    ``"projected_search_failed"`` the round whose projected assembly failed too). A
    missing, nonfinite or non-positive inertia entry of a rigid, joint or tet row
    still fails the step; cloth and cable rows use a fixed coordinate scaling that
    does not inspect the assembled diagonal. A contact sign error is caught by the
    final signed validation only if it persists to the published iterate. That
    validation also rolls back legal negative contact curvature that persists to
    the published iterate: it rejects a non-positive assembled diagonal of a
    rigid, joint or tet row (inertia, elasticity, friction and contact together).
    A contact with load L on a target of curvature kappa adds up to -L * kappa to
    a diagonal entry; just outside an unsmoothed box edge (the default
    ``box_smoothing``) kappa is the inverse distance to the edge, so a small load
    suffices there. A signed tangent that is indefinite with a positive diagonal
    is not rejected.

    ``cloth_search_tangent`` is the shells' part of the Newton matrix. The default
    ``"projected"`` keeps the positive part of the membrane stiffness and leaves out
    bending stress times the second derivative of the curvature, so it is positive
    semidefinite. ``"exact"`` is the derivative of the shell forces: compressed sheets
    that buckle can converge in far fewer rounds. Where it is indefinite, the round
    takes its direction from the projected tangents, shells and contact together, as
    above; it therefore requires ``contact_search_tangent="signed"``. Shell forces and
    energies do not depend on it.

    ``tet_search_tangent`` is the same choice for Smith tets. The default ``"projected"``
    keeps the positive part of every element's Hessian. Strongly squeezed elements lose
    much of theirs, more so with ``tet_volume_average``, and Newton then converges
    slowly. ``"exact"`` is the derivative of the element forces. A round that meets
    negative curvature tries one regularization and then the projected tangents, without
    climbing the larger regularizations first. A published iterate that has to be
    assembled once more for its check, such as one at the limit of Newton iterations,
    uses the projected form.

    Experimental ``alignment_policy="frozen"`` retains each sample's physical
    step-start orientation weight through Newton and candidate refreshes.
    ``alignment_smoothing`` is its dimensionless C2 transition width (zero is
    binary); ``box_smoothing`` is the six-plane LogSumExp length in meters.
    Positive smoothing widths require this policy. These constructor options
    are runtime solver settings, not USD attributes. They change model and
    checkpoint identity; geometry bias and step-lag error need separate task
    qualification and are not solver convergence allowances.

    ``alignment_policy="projected"`` counts of each sample only the area that
    faces the target: its force and energy carry the weight ``max(0, -a)``, with
    ``a`` the unit dot product of the sample's surface normal and the target's
    distance gradient at the physical step start. The wall of a punch pressed
    into a flat target then carries nothing, and the normal force of a closed
    surface of one stiffness is that stiffness times the overlap volume, where
    ``normal_smoothing`` is small against the depth. Rigid, link and tet surfaces
    reject crossings as under ``"guard"``; cloth and cables, whose far side
    belongs there, do not. Mesh targets need ``smooth_sdf``; ``box_smoothing``
    and ``alignment_smoothing`` are refused.

    A step converges when every residual row satisfies its own physical
    tolerance [N or N m]: the largest of an absolute target, a relative
    tolerance on its block's residual at the step's first iterate (the
    inertial prediction) and a multiple of the
    precision's rounding magnitude for that row. Rows are not pooled into a
    norm, so small local loads are resolved regardless of model size.

    Experimental ``self_collision`` (default ``None``) enables contact between bodies of one
    articulation tree: the Model's same-tree ``shape_contact_pairs`` with COLLIDE_SHAPES on both
    shapes, minus ``{"exclude": [[body_label_a, body_label_b], ...]}`` (a label matches a body's full
    label or its last path segment and must be unique). Box sources of these pairs are sampled on a
    face grid of ``"box_sample_spacing"`` [m] (default 4e-3). Columns shared by both ends' common
    ancestors are dropped, so the self-contact force on those joint rows is zero; on the other joint
    rows ``contact_joint_force`` includes self-contact. Rest overlap (gap below -1e-6 m, FP64 on the
    host) fails at construction, ``create_state`` and ``reset_state``; smaller gaps below
    ``normal_smoothing`` are reported in ``self_collision_report``. The resolved pairs enter the
    checkpoint identity. Self pairs add their samples to the static contact set; set
    ``contact_factor_capacity`` so the contact pool stays bounded.

    An internal FREE joint uses relative COM translation and left rotation in the moving parent
    anchor frame. Its six control forces apply a world-space wrench at the child COM.

    A FREE root with descendant links makes a floating tree (six root rows: world COM and left
    rotation increments). With ``JointTerms(implicit_pd=True)`` and POSITION_VELOCITY root DoFs
    whose gains and effort limits are equal within the linear and the angular triple, the root
    follows a 6D pose target in the coordinate layout through a PD law truncated at the effort
    limit; ``control.joint_f`` on the root is a world COM wrench. ``Stats.variational`` reports
    ``floating_root_saturation`` (per root, whether the force and torque limits clip the drive)
    and, with self-collision, ``self_collision`` (pairs and pairs carrying force).

    Stopped publication retains all physical/state gates except the residual goal.
    ``last_accepted`` requires an accepted Newton update; ``current_iterate``
    also permits the initialized predictor when no update was accepted. Neither
    policy publishes rejected trials. Force validity is not equilibrium.
    """

    Precision = Precision
    supports_collision_pipeline = False
    Status = Status
    Stats = Stats
    ResidualTolerances = convergence.ResidualTolerances
    JointTerms = JointTerms
    PCGMode = PCGMode
    MaterialModel = MaterialModel
    MassMode = MassMode
    ClothInput = ClothInput
    CableInput = CableInput

    def __init__(
        self,
        model,
        *,
        friction_velocity_scale,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        normal_smoothing=1e-4,
        material_model="smith_log_stabilized",
        mass_mode="consistent",
        tet_rest_density=None,
        min_det_f_guard=0.2,
        tet_initial_guess="velocity",
        tet_volume_average=False,
        joint_initial_guess="velocity",
        contact_search_tangent="signed",
        cloth_search_tangent="projected",
        tet_search_tangent="projected",
        floating_drive_joints=(),
        contact_factor_capacity=None,
        contact_candidate_capacity=None,
        publish_policy="strict",
        smooth_sdf=None,
        alignment_policy="guard",
        box_smoothing=0.0,
        box_sample_spacing=None,
        alignment_smoothing=0.0,
        joint_terms=None,
        newton_max_iterations=10,
        line_search_max_iterations=8,
        linear_max_iterations=200,
        linear_tolerance=1e-4,
        residual_tolerances: convergence.ResidualTolerances | None = None,
        pcg_mode=PCGMode.DIAGNOSTIC,
        pcg_initial_guess="zero",
        use_cuda_graph=False,
        precision=Precision.FP64,
        preconditioner="block_jacobi",
        cloth_inputs=(),
        cloth_contact=None,
        cable_inputs=(),
        cable_contact=None,
        self_collision=None,
        tet_contact=None,
        tet_attachment=None,
        contact_friction=None,
        angular_friction_velocity_scale=0.1,
    ):
        # Reject invalid options before building actors or allocating storage.
        options = MonolithicConfig(
            friction_velocity_scale=friction_velocity_scale,
            contact_stiffness=contact_stiffness,
            friction_coefficient=friction_coefficient,
            normal_smoothing=normal_smoothing,
            material_model=material_model,
            mass_mode=mass_mode,
            min_det_f_guard=min_det_f_guard,
            tet_initial_guess=tet_initial_guess,
            tet_volume_average=tet_volume_average,
            joint_initial_guess=joint_initial_guess,
            contact_search_tangent=contact_search_tangent,
            cloth_search_tangent=cloth_search_tangent,
            tet_search_tangent=tet_search_tangent,
            contact_factor_capacity=contact_factor_capacity,
            contact_candidate_capacity=contact_candidate_capacity,
            publish_policy=publish_policy,
            alignment_policy=alignment_policy,
            box_smoothing=box_smoothing,
            alignment_smoothing=alignment_smoothing,
            newton_max_iterations=newton_max_iterations,
            line_search_max_iterations=line_search_max_iterations,
            linear_max_iterations=linear_max_iterations,
            linear_tolerance=linear_tolerance,
            pcg_mode=pcg_mode,
            pcg_initial_guess=pcg_initial_guess,
            use_cuda_graph=use_cuda_graph,
            precision=precision,
            preconditioner=preconditioner,
        )
        policy = convergence.ConvergencePolicy()
        if residual_tolerances is not None:
            if not isinstance(residual_tolerances, convergence.ResidualTolerances):
                raise ValueError("residual_tolerances must be SolverMonolithic.ResidualTolerances")
            relative = (residual_tolerances.relative,) * 2
            policy = replace(
                policy,
                absolute=(residual_tolerances.force, residual_tolerances.torque),
                relative=relative if options.precision == Precision.FP64 else policy.relative,
                relative_fp32=relative if options.precision == Precision.FP32 else policy.relative_fp32,
            )
        self._options = options
        if use_cuda_graph and not model.device.is_cuda:
            raise ValueError("use_cuda_graph requires CUDA production PCG and a bool")
        cloth_inputs, cable_inputs = tuple(cloth_inputs), tuple(cable_inputs)
        self._materials = _MaterialInputs(model, cloth_inputs, cable_inputs) if cloth_inputs or cable_inputs else None
        point_rows = constraints.connections(model)
        relations = scalar_relations(model)
        bonded = parse_attachments(model, tet_attachment)
        if bonded:
            for name, used in (
                ("tet_contact", tet_contact is not None),
                ("cloth_inputs", bool(cloth_inputs)),
                ("cable_inputs", bool(cable_inputs)),
                ("material_model='kim_stable_no_log'", options.material_model != MaterialModel.SMITH_LOG_STABILIZED),
            ):
                if used:
                    raise ValueError(f"tet_attachment does not support {name}")
        self._actors = ActorTable.from_model(
            model, materials=self._materials, floating_drive_joints=floating_drive_joints, bonded=tuple(bonded)
        )
        bonds = resolve_attachments(model, self._actors, bonded) if bonded else None
        layout = MonolithicLinearLayout.from_actors(self._actors)
        self._layout = layout
        self._articulation_actors = tuple(actor for actor in self._actors.actors if actor.kind == "articulation")
        self._articulation_actor = articulation_view(self._articulation_actors)
        # Every tet actor (one per connected tet body, contiguous rows in k order) shares one tet objective.
        tet_actors = tuple(actor for actor in self._actors.actors if actor.kind == "tet")
        tet_actor = tet_view(tet_actors) if tet_actors else None
        self._precision = options.precision
        self._dtype = wp.float64 if self._precision == self.Precision.FP64 else wp.float32
        self._numpy_dtype = np.float64 if self._precision == self.Precision.FP64 else np.float32
        exact, hard = partition(model, self._actors, relations) if relations else ([], [])
        affine = [(r.follower, r.leader, *r.coefficients[:2], r.source) for r in (relations[i] for i in exact)]
        self._mimic = (
            ScalarMimic(model, self._actors, self._articulation_actor, affine, self._dtype) if affine else None
        )
        self._scalar_feedback = ScalarCoordinates(model, relations, self._numpy_dtype) if relations else None
        self._scalar_order = np.argsort(exact + hard)
        hard_scalars = HardScalarRows(model, [relations[i] for i in hard], self) if hard else None
        self._rigid = RigidObjective(model, self._actors, dtype=self._dtype)
        if smooth_sdf is not None:
            smooth_sdf = smooth_sdf.for_precision(self._dtype)
        self._coupled_publish_policy = publish_policy
        self._stopped_failure = None
        self._converged_energy = self._converged_token = None
        self._converged_assessed = False
        self._evaluation_count = 0
        material_model, mass_mode = options.material_model.value, options.mass_mode.value
        self._pcg_mode = options.pcg_mode
        if tet_actor is None and tet_rest_density is not None:
            raise ValueError("tet_rest_density requires a tet with consistent mass")
        if tet_actor is None and tet_volume_average:
            raise ValueError("tet_volume_average requires a tet")
        if tet_actor is None and tet_search_tangent != "projected":
            raise ValueError("tet_search_tangent requires a tet")
        tet_radius = 0.0
        if tet_actor is not None:
            radii = model.particle_radius.numpy()[list(tet_actor.particle_indices)]
            if not np.isfinite(radii).all() or np.any(radii < 0):
                raise ValueError("Coupled particles require one finite nonnegative radius")
            if not np.all(radii == radii[0]):
                if len(tet_actors) == 1:
                    raise ValueError("Coupled particles require one finite nonnegative radius")
                firsts = [float(model.particle_radius.numpy()[actor.particle_indices[0]]) for actor in tet_actors]
                for actor in tet_actors:
                    values = np.unique(model.particle_radius.numpy()[list(actor.particle_indices)])
                    if len(values) > 1:
                        raise ValueError(
                            f"Tet particles require one radius: tet {actor.source_index} has radii {values.tolist()}"
                        )
                other = next(k for k, value in enumerate(firsts) if value != firsts[0])
                raise ValueError(
                    f"All tet particles require one radius: tet 0 has {firsts[0]:.9g} m and tet {other} has "
                    f"{firsts[other]:.9g} m"
                )
            tet_radius = float(radii[0])
        if joint_terms is None:
            joint_terms = self.JointTerms()
        if not isinstance(joint_terms, self.JointTerms):
            raise ValueError("joint_terms must be SolverMonolithic.JointTerms")
        # An empty kinematics view owns no Model bodies/joints and adds no actor.
        view = self._articulation_actor
        options = {name: getattr(joint_terms, name) for name in joint_terms.__dataclass_fields__}
        self._joint_terms = JointParameters(model, actor=view, **options)
        for name in ("joint_target_ke", "joint_target_kd", "joint_limit_ke", "joint_limit_kd", "joint_friction"):
            values = getattr(model, name).numpy()[list(view.dof_indices)]
            if name in ("joint_limit_ke", "joint_limit_kd"):
                # Passive quaternion joints can carry inert default gains on their unbounded axes.
                values = values[~self._joint_terms.passive_rows]
            if name not in self._joint_terms.allowed_properties and np.any(values != 0):
                raise ValueError(f"Disabled joint term has nonzero parameters: {name}")
        parameters = self._joint_terms.params.numpy()
        device = model.device

        # Physical term owners, in producer order.
        self._has_tet = tet_actor is not None
        self._tet = (
            TetObjective(
                model,
                material_model=material_model,
                mass_mode=mass_mode,
                density=tet_rest_density,
                dtype=self._dtype,
                actor=tet_actor,
                allow_cloth=bool(self._materials is not None and self._materials.cloth),
                element_tet=self._actors.element_tet if len(tet_actors) > 1 else None,
                volume_average=tet_volume_average,
                bonded=None if bonds is None else bonds.particles,
            )
            if self._has_tet
            else _AbsentTet(model, self._dtype)
        )
        self._particle_mapping = self._tet.mapping
        self._dynamic_ids_host = self._tet.ids.numpy().copy()
        cloth_actors = [actor for actor in self._actors.actors if actor.kind == "cloth"]
        self._cloth_batch = None
        if cloth_actors:
            inputs = [self._materials.cloth[actor.source_index] for actor in cloth_actors]
            self._cloth_batch = ClothBatch(inputs, cloth_actors, dtype=self._dtype, device=device)
            self._cloth_batch.objective.exact_tangent = self._options.cloth_search_tangent == "exact"
        # Fixed tet and cloth vertices (inv_mass 0) follow per-step targets of ``control._monolithic_tet`` and
        # ``control._monolithic_cloth``.
        prescribed = np.zeros(model.particle_count, dtype=bool)
        if self._has_tet:
            members = np.unique(self._tet.physics.indices.numpy())
            prescribed[members[self._tet.collect.numpy()[members] < 0]] = True
            if self._materials is not None:
                for obj in (*self._materials.cloth, *self._materials.cable):
                    prescribed[obj["particle_ids"]] = False
        self._tet_prescribed_host = prescribed
        self._cloth_prescribed_host = np.zeros(model.particle_count, dtype=bool)
        if self._materials is not None:
            for obj in self._materials.cloth:
                self._cloth_prescribed_host[obj["particle_ids"]] = obj["fixed"]
        # Each cloth's part of the batch.
        self._cloths = [] if self._cloth_batch is None else self._cloth_batch.blocks()
        self._cables = []
        for actor in self._actors.actors:
            if actor.kind == "cable":
                obj = self._materials.cable[actor.source_index]
                phi_offset = sum(len(c["ref_twist"]) for c in self._materials.cable[: actor.source_index])
                self._cables.append(
                    CableBlock(
                        obj,
                        actor,
                        dtype=self._dtype,
                        device=device,
                        phi_offset=phi_offset,
                        straight=self._materials.cable_straight[actor.source_index],
                    )
                )

        # Fixed triplet pattern: articulation, tet, rigid, cloth and cable owners.
        global_rows = [
            np.array(
                [i for _, start, n in layout.articulation_ranges for i in range(start, start + n) for _ in range(n)],
                dtype=np.int32,
            )
        ]
        global_columns = [
            np.array(
                [j for _, start, n in layout.articulation_ranges for _ in range(n) for j in range(start, start + n)],
                dtype=np.int32,
            )
        ]
        internal_rows = internal_columns = np.empty(0, dtype=np.int32)
        volume_operator = None
        if self._has_tet:
            pattern = build_tet_triplet_pattern(
                model.tet_indices.numpy(), self._tet.mapping.numpy(), x_dof_start=layout.x_scalar_offset
            )
            global_rows.append(pattern.global_rows)
            global_columns.append(pattern.global_columns)
            internal_rows, internal_columns = pattern.ax_rows, pattern.ax_columns
            if self._tet.volume is not None:
                volume_operator = VolumeOperator(
                    self._tet.volume,
                    first_row=layout.x_scalar_offset,
                    size=layout.scalar_dof_count,
                    mapping=self._tet.mapping.numpy(),
                )
            self._tet_assembly = create_tet_assembly_workspace(
                pattern,
                tet_count=model.tet_count,
                device=device,
                physics=self._tet.physics,
                dtype=self._dtype,
                volume_operator=volume_operator,
                keep_blocks=bonds is not None or self._options.tet_search_tangent == "exact",
            )
        self._rigid_triplet_offset = sum(len(rows) for rows in global_rows)
        global_rows.append(np.repeat(self._rigid.rows_numpy, 6, axis=1).ravel())
        global_columns.append(np.tile(self._rigid.rows_numpy, (1, 6)).ravel())
        offset = sum(len(rows) for rows in global_rows)
        # Cloth writes its constant blocks in place. With a mimic it keeps triplets: the restriction to the leader
        # rows and the sums of |B| work on them.
        cloth_blocks = None
        if self._cloth_batch is not None and self._mimic is None:
            cloth_blocks = self._cloth_batch.tangent_blocks()
            cloth_blocks = cloth_blocks if len(cloth_blocks[0]) else None
        in_triplets = [] if self._cloth_batch is None or cloth_blocks is not None else [self._cloth_batch]
        for block in (*in_triplets, *self._cables):
            block.triplet_offset = offset
            offset += len(block.triplet_rows)
            global_rows.append(block.triplet_rows)
            global_columns.append(block.triplet_columns)
        self._attachment = bonded_faces = None
        if bonds is not None:
            # The offsets come from an FP64 pose of the Model's joint coordinates in every precision.
            rest = _TreeKinematics(model, actors=self._articulation_actors, dtype=wp.float64, mimic=self._mimic)
            self._attachment = TetAttachment(
                model,
                bonds,
                self._actors,
                self._articulation_actors,
                rest,
                mapping=self._tet.mapping.numpy(),
                first_row=layout.x_scalar_offset,
                mass_mode=mass_mode,
                dtype=self._dtype,
                volume_operator=volume_operator,
                mimic=self._mimic,
            )
            self._attachment.triplet_offset = sum(map(len, global_rows))
            global_rows.append(self._attachment.triplet_rows)
            global_columns.append(self._attachment.triplet_columns)
            bonded_faces = BondedFaces(
                model, self._actors, self._articulation_actors, self._attachment, rest, radius=tet_radius
            )
        if self._mimic is not None:
            self._mimic.padding = sum(map(len, global_rows))
            global_rows.append(self._mimic.rows_host)
            global_columns.append(self._mimic.rows_host)
        global_rows = np.concatenate(global_rows).astype(np.int32)
        global_columns = np.concatenate(global_columns).astype(np.int32)

        self._self_collision = SelfCollision(model, self._actors, self_collision, normal_smoothing=normal_smoothing)
        # Spatial contact over every Model-selected pair; it owns no rows.
        mapping = np.full(model.particle_count, -1, dtype=np.int32)
        dynamic = model.particle_inv_mass.numpy() > 0
        dynamic[list(bonded)] = False
        mapping[dynamic] = np.arange(np.count_nonzero(dynamic))
        # Per-shape and per-pair friction coefficients (P9f PR2); a disabled resolver changes nothing.
        self._friction = ContactFriction(
            model,
            contact_friction,
            materials=self._materials,
            global_mu=friction_coefficient,
            face_tet=self._actors.face_tet if tet_actors else None,
            tet_count=len(tet_actors),
        )
        friction = self._friction if self._friction.enabled else None
        # A stiffness table names its sides like the friction option; one number needs no resolver.
        stiffness = ContactStiffness(self._friction, contact_stiffness) if isinstance(contact_stiffness, dict) else None
        self._contact = ContactObjective(
            model,
            mapping,
            q_dof_count=layout.q_dof_count,
            layout=layout,
            articulation_actor=self._articulation_actor,
            actors=self._actors,
            base_triplet_count=len(global_rows),
            normal_stiffness=default_stiffness(contact_stiffness),
            friction_coefficient=friction_coefficient,
            friction_velocity_scale=friction_velocity_scale,
            smoothing_width=normal_smoothing,
            particle_radius=tet_radius,
            smooth_sdf=smooth_sdf,
            alignment_policy=alignment_policy,
            box_smoothing=box_smoothing,
            alignment_smoothing=alignment_smoothing,
            dtype=self._dtype,
            _materials=self._materials,
            box_sample_spacing=box_sample_spacing,
            _self_pairs=self._self_collision.pairs,
            _self_box_spacing=self._self_collision.box_spacing,
            _friction=friction,
            _stiffness=stiffness,
            _bonded_faces=bonded_faces,
            **({} if contact_candidate_capacity is None else {"candidate_capacity": contact_candidate_capacity}),
        )
        if not isinstance(self._contact, _PooledContactObjective):
            raise ValueError("Monolithic contact requires the pooled contact objective")
        capacity = 3 * self._contact.count if contact_factor_capacity is None else contact_factor_capacity
        if self._self_collision.enabled and contact_factor_capacity is None:
            warnings.warn(
                f"self_collision adds {self._contact.count} static contact samples and contact_factor_capacity is "
                "unset, so the contact pool and the linear workspace hold every sample; set contact_factor_capacity "
                "to bound them (overflow rolls the step back)",
                RuntimeWarning,
                stacklevel=2,
            )
        # A contact-free scene keeps an empty pool so every scene evaluates contact alike.
        self._contact_pool = True
        self._contact_spatial = isinstance(self._contact, _SpatialContactObjective)
        self._contact.initialize_pool(capacity, use_cuda_graph=use_cuda_graph)
        self._cloth_contact = (
            None
            if cloth_contact is None
            else _PointCloudContact(
                self,
                cloth_contact,
                mu=friction_coefficient,
                smoothing=normal_smoothing,
                velocity_scale=friction_velocity_scale,
                use_cuda_graph=use_cuda_graph,
                mu_table=None
                if friction is None
                else friction.cloth_table(
                    inter=not isinstance(cloth_contact, dict) or cloth_contact.get("inter", True)
                ),
            )
        )
        # The gauge of a cable reads the contact forces at every evaluation; every other scene sums them once a step.
        for contact in (self._contact, self._cloth_contact):
            if contact is not None:
                contact.pool.lazy_force = not self._cables
        if friction is not None:
            friction.check_overrides()
        if stiffness is not None:
            stiffness.check_used()
        # Torsional and rolling friction of rigid and link pairs: built only when a pair has an angular coefficient,
        # so scenes without one keep their structure and arithmetic.
        angular_velocity_scale(angular_friction_velocity_scale, self._numpy_dtype)
        self._angular = None
        if self._friction.angular and self._contact.actor_samples is not None:
            angular = _AngularFriction(
                self._contact,
                self._friction,
                velocity_scale=angular_friction_velocity_scale,
                use_cuda_graph=use_cuda_graph,
            )
            self._angular = angular if angular.count else None
        self._cable_contact = (
            None
            if cable_contact is None
            else _CableContact(self, cable_contact, smoothing=normal_smoothing, use_cuda_graph=use_cuda_graph)
        )
        # Raises TetIntersectionError when the Model's positions intersect (plan K5).
        self._tet_contact = (
            None
            if tet_contact is None
            else _TetContact(self, tet_contact, smoothing=normal_smoothing, use_cuda_graph=use_cuda_graph)
        )
        if self._tet_contact is not None and self._tet_contact.report:
            warnings.warn(
                f"tet_contact: {len(self._tet_contact.report)} sample(s) start pre-compressed "
                "(0 <= distance < thickness); see tet_contact_report",
                RuntimeWarning,
                stacklevel=2,
            )
        if self._tet_contact is not None and self._tet_contact.dense_vertices:
            dense = self._tet_contact.dense_vertices
            shown = ", ".join(f"tet {t} particle {p} ({n} triangles)" for t, p, n in dense[:5])
            warnings.warn(
                f"tet_contact: {len(dense)} boundary vertex(es) have more than {TET_TARGET_VERTICES - 1} triangles "
                f"({shown}{', ...' if len(dense) > 5 else ''}); a loaded contact near such a vertex touches more than "
                f"{TET_TARGET_VERTICES} target vertices and fails the step as CONTACT_OVERFLOW",
                RuntimeWarning,
                stacklevel=2,
            )
        self._guard = min_det_f_guard

        # Checkpoint identity.
        physics_sources = dict(self._tet.physics.sources) if self._has_tet else {}
        for name in (
            "particle_radius",
            "particle_flags",
            "tet_activations",
            "tri_materials",
            "edge_bending_properties",
        ):
            if getattr(model, name) is not None:
                physics_sources[name] = getattr(model, name)
        self._physics_values = {name: value.numpy().copy() for name, value in physics_sources.items()}
        self._sdf_fields = self._freeze_sdf(model)
        # Options plus the values resolved from the Model and contact resources.
        self._coupled_config = {
            **self._options.identity_fields(),
            "convergence_policy": np.array(
                [*policy.absolute, *policy.relative, *policy.noise, *policy.relative_fp32], dtype=np.float64
            ),
            "contact_parameters": np.asarray(self._contact.parameters, dtype=float),
            "guard_capacity": np.array([min_det_f_guard, capacity]),
            "contact_dataflow": self._contact.dataflow_identity,
            "contact_resources": self._contact.resource_identity,
        }
        if self._has_tet:
            self._coupled_config["physics_digest"] = np.frombuffer(
                bytes.fromhex(self._tet.physics.identity), dtype=np.uint8
            )
        if self._contact_spatial:
            self._coupled_config["contact_spatial"] = self._contact.spatial_identity
        if self._rigid.count:
            self._coupled_config.update(
                rigid_contact_pairs=self._rigid.values["shape_contact_pairs"],
                rigid_policy=np.array([1e-7, 1e-6, 2.5e-8, 1e-5, 1e-10, 9.100770221088748e-10, 1]),
            )
        if self._dtype == wp.float32:
            self._coupled_config["quaternion_norm_tolerance"] = np.array([self._contact.quaternion_norm_tolerance])
        if smooth_sdf is not None:
            self._coupled_config["smooth_sdf_digest"] = np.frombuffer(bytes.fromhex(smooth_sdf.digest), dtype=np.uint8)
        if self._materials is not None:
            self._coupled_config["material_digest"] = np.frombuffer(
                bytes.fromhex(self._materials.identity), dtype=np.uint8
            )
        if self._cloth_contact is not None:
            self._coupled_config["cloth_contact"] = self._cloth_contact.identity
        if self._cable_contact is not None:
            self._coupled_config["cable_contact"] = self._cable_contact.identity
        if self._tet_contact is not None:
            self._coupled_config["tet_contact"] = self._tet_contact.identity
        if self._self_collision.enabled:
            self._coupled_config["self_collision"] = self._self_collision.identity
        if self._attachment is not None:
            self._coupled_config["tet_attachment"] = self._attachment.identity
        if self._mimic is not None:
            self._coupled_config["mimic"] = self._mimic.identity
        if hard_scalars is not None:
            self._coupled_config["scalar_constraints"] = hard_scalars.identity
        if point_rows:
            self._coupled_config["connections"] = np.array(
                [(*r.bodies, r.joint, *r.anchors[0], *r.anchors[1]) for r in point_rows]
            )
        if any(r.axis is not None for r in point_rows):
            self._coupled_config["loop_axes"] = np.array(
                [(i, int(r.motion), *r.axis) for i, r in enumerate(point_rows) if r.axis is not None]
            )
        for i, row in enumerate(point_rows):
            if row.d6 is not None:
                self._coupled_config[f"loop_d6_linear_{i}"] = row.d6.linear
                self._coupled_config[f"loop_d6_angular_{i}"] = row.d6.angular
        if any(r.bounds is not None for r in point_rows):
            self._coupled_config["distance_bounds"] = np.array(
                [(i, *r.bounds) for i, r in enumerate(point_rows) if r.bounds is not None]
            )
        if any(r.frames is not None for r in point_rows):
            self._coupled_config["weld_frames"] = np.array(
                [
                    (i, *r.frames[0], *r.frames[1], r.torque_scale)
                    for i, r in enumerate(point_rows)
                    if r.frames is not None
                ]
            )
        if self._angular is not None:
            self._coupled_config["contact_angular"] = self._angular.identity
        if friction is not None:
            self._coupled_config["contact_friction"] = friction.identity(
                np.concatenate((self._contact.legacy_mu, self._contact.sample_mu)),
                None if self._cloth_contact is None else self._cloth_contact.mu_values.numpy(),
            )
        if stiffness is not None:
            self._coupled_config["contact_stiffness"] = stiffness.identity(
                np.concatenate((self._contact.legacy_stiffness, self._contact.sample_stiffness))
            )
        self._kinematics = self._make_kinematics(
            model,
            extra_config={
                "joint_terms": parameters,
                "joint_switches": np.array(
                    [joint_terms.implicit_pd, joint_terms.limits, joint_terms.friction], dtype=np.uint8
                ),
            },
        )
        SolverBase.__init__(self, model)
        self._connections = (
            constraints.PointConnections(point_rows, self, hard_scalars) if point_rows or hard_scalars else None
        )
        self._floating = FloatingRoots(self._kinematics, model, implicit_pd=self._joint_terms.implicit_pd)
        self._self_collision.bind(self._articulation_actors, mimic=self._mimic)
        self._self_collision.check()
        self._states = self._make_states()
        self._objective = ArticulationObjective(self._kinematics, parameters)
        self._joint_parameters_host = parameters.astype(self._numpy_dtype)
        self._has_link_torque = False
        self._input_status = wp.zeros(5, dtype=int, device=device)
        # The step's own checks: one read for its inputs, two for its publication and one for its diagnostics.
        self._checks = state_checks.Checks(device)
        self._config = replace(
            _SolverMonolithicInternalConfig(),
            regularization_values=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0),
            convergence=policy,
        )
        self._globalization = GLOBALIZATION
        self.newton_max_iterations, self.line_search_max_iterations = newton_max_iterations, line_search_max_iterations
        self.linear_max_iterations = linear_max_iterations
        self.linear_tolerance = linear_tolerance
        self._use_cuda_graph = use_cuda_graph
        self._graphs = _SegmentGraphCache(device, enabled=use_cuda_graph)
        self._states._graphs = self._graphs
        self._force_status = wp.zeros(3, dtype=int, device=device)
        # Scratch states are allocated on first use, with the caller's legal initial dt.
        self._original = self._accepted = self._trial = None
        self._surface_readers = {}
        self._step_generation = self._assembly_sequence = 0
        self._last_stats = self.Stats(self.Status.NOT_RUN)
        # The input of the last step when it rolled back, else None (see ``step``).
        self._rolled_back_input = None

        merged = [] if self._mimic is None else [self._mimic.groups.numpy()]
        merged += [] if self._attachment is None else [self._attachment.rows_host]
        self._absolute_rows = wp.array(np.unique(np.concatenate(merged)), dtype=int, device=device) if merged else None
        # Element tangents applied outside the assembled matrix.
        operators = [] if volume_operator is None else [volume_operator]
        if self._cables:
            operators.append(CableOperator(self._cables, layout.scalar_dof_count, dtype=self._dtype, device=device))
        # The joint rows of a link that carries tets couple to every vertex next to the bond, and the rows of a body the
        # tets press on to every vertex in contact. Without bonds these rows keep their sums in stored order.
        long_rows = ()
        if self._attachment is not None:
            bodies = [row for _, start in layout.rigid_ranges for row in range(start, start + 6)]
            long_rows = np.concatenate([layout.articulation_indices(), np.asarray(bodies, dtype=np.int32)])
        self._linear = MonolithicLinearWorkspace(
            layout,
            MonolithicLinearCapacities(
                len(global_rows)
                + self._contact.triplet_capacity
                + (0 if self._cloth_contact is None else self._cloth_contact.pool.triplet_capacity)
                + (0 if self._cable_contact is None else self._cable_contact.pool.triplet_capacity)
                + (0 if self._tet_contact is None else self._tet_contact.pool.triplet_capacity)
                + (0 if self._angular is None else self._angular.triplet_capacity),
                len(internal_rows),
                0,
                self.linear_max_iterations,
                self.linear_max_iterations + 2,
            ),
            self._particle_mapping,
            device=device,
            pcg_mode=self.pcg_mode.value,
            use_cuda_graph=self._use_cuda_graph,
            cable_row_order=np.concatenate([c.order for c in self._cables])
            if self._cables
            else np.empty(0, dtype=np.int32),
            material_operator=OperatorSum(operators) if len(operators) > 1 else next(iter(operators), None),
            # Preconditioner (c): with cable contact the band factor keeps only template slots.
            cable_contact=self._cable_contact is not None,
            dtype=self._dtype,
            # Mimic leader rows and the joint rows of bonded tets take their rounding |B| |u| from per-triplet
            # absolute values: merged entries can cancel (P11).
            absolute_tangent=self._absolute_rows is not None,
            preconditioner=self._options.preconditioner,
            long_rows=long_rows,
        )
        self._linear._set_fixed_triplet_pattern(
            global_rows=global_rows,
            global_columns=global_columns,
            internal_rows=internal_rows,
            internal_columns=internal_columns,
        )
        self._linear._enable_fixed_bsr_storage(None if cloth_blocks is None else cloth_blocks[:2])
        if cloth_blocks is not None:
            self._cloth_batch.bind_matrix(cloth_blocks, self._linear._fixed_bsr[0])
        self._linear.prepare_particle_preconditioner(
            ParticleTopology(
                tet_indices=model.tet_indices.numpy().reshape(-1, 4).astype(np.int32)
                if model.tet_count
                else np.empty((0, 4), dtype=np.int32),
                particle_to_dynamic=self._particle_mapping.numpy().astype(np.int32),
            )
        )
        if self._graphs.enabled:
            # Assembly initialization, scaling, preconditioner factorization and FP32 value checks run as segments.
            self._linear._segment_graphs = self._graphs
        n = layout.scalar_dof_count
        native = (
            "_rhs",
            "_y",
            "_delta",
            "_diagonal",
            "_complete_r",
            "_complete_a",
            "_coordinates",
            "_post_r",
            "_post_error",
            "_post_magnitude",
            "_post_original",
            "_post_regularization",
            "_post_material",
            "_post_material_magnitude",
        )
        for name in native:
            setattr(self, name, wp.zeros(n, dtype=self._dtype, device=device))
        self._post_lambda = wp.zeros(1, dtype=self._dtype, device=device)
        # The native objective owns the tet residual; assembly writes its copy to scratch.
        self._tet_assembly_residual = wp.zeros(layout.dynamic_particle_count, dtype=self._states.vector, device=device)
        self._frozen_force = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        self._frozen_gravity = wp.zeros_like(model.gravity)
        theta_count = 0 if self._materials is None else self._materials.theta_count
        # Step targets [m] of prescribed particles: fixed cable, tet and cloth vertices, from their controls;
        # every other entry keeps its Model position.
        self._particle_target_x = wp.array(model.particle_q.numpy(), dtype=self._states.vector, device=device)
        self._particle_model_x = wp.clone(self._particle_target_x)
        # The targets of the last published step (inspection): a refused step leaves them unchanged.
        self._published_target_x = wp.clone(self._particle_target_x)
        self._tet_targets, self._cloth_targets = (
            FixedVertexTargets(kind, host, self._particle_model_x, self._particle_target_x)
            for kind, host in (("tet", self._tet_prescribed_host), ("cloth", self._cloth_prescribed_host))
        )
        self._tet_prescribed = self._tet_targets.prescribed
        self._cable_target_theta = wp.zeros(theta_count, dtype=self._dtype, device=device)
        # Exact step increments of the internal states, keyed by state: particle
        # x - x_n, cable theta - theta_n, joint q - q_n, and rigid COM c - c_n and
        # rotation q q_n^-1. Other states derive them into shared scratch.
        self._steps = {}
        self._external_steps = (
            wp.zeros(model.particle_count, dtype=self._states.vector, device=device),
            wp.zeros(theta_count, dtype=self._dtype, device=device),
            self._objective.step,
            *self._rigid.external_steps,
            *self._floating.external_steps,
        )
        self._cable_torque = wp.zeros_like(self._cable_target_theta)
        fixed_theta = np.zeros(theta_count, dtype=np.int32)
        if self._materials is not None:
            for obj in self._materials.cable:
                offset = int(obj["theta_offset"])
                fixed_theta[offset : offset + len(obj["rest_theta"])] = obj["fixed_theta"]
        self._cable_fixed_theta = wp.array(fixed_theta, dtype=int, device=device)
        cable = np.zeros(model.particle_count, dtype=np.int32)
        if self._materials is not None:
            for obj in self._materials.cable:
                cable[obj["particle_ids"]] = 1
        self._cable_particles = wp.array(cable, dtype=int, device=device)
        self._material_control_status = wp.zeros(5, dtype=int, device=device)
        self._cloth_model = ClothModelValues(model, self._materials.cloth) if self._cloths else None
        self._out_backup = None
        self._dt = None
        self._floating.bind_rows(self._linear.q_rows.numpy())
        self._producers = build_producers(self)
        coordinate = [p for p in self._producers if p.scale_policy == "coordinate"]
        scale, mask = np.ones(n, dtype=self._numpy_dtype), np.zeros(n, dtype=np.int32)
        for producer in coordinate:
            mask[producer.rows] = 1
            producer.scale(self, None, scale)
        self._coordinate_rows = bool(mask.any())
        self._coordinate_scale = wp.array(scale, dtype=self._dtype, device=device)
        self._coordinate_mask = wp.array(mask, dtype=wp.int32, device=device)
        k = self._kinematics
        units = np.where(k.angular_rows, convergence.Unit.TORQUE, convergence.Unit.FORCE)
        self._criterion = convergence.Criterion(
            convergence.row_groups(layout, units), self._config.convergence, dtype=self._dtype, device=device
        )
        iteration_device.initialize(self)
        self._gauges = CableGauges(self)
        self._problem = _MonolithicProblem(self)

    def create_control(self):
        """Create experimental cable position [m], angle [rad] and torque [N m] controls, and tet and cloth targets [m].

        Position/angle targets apply only to their fixed vertices/edges; torque
        is supported only on physically free edges. The ordinary Model joint controls are retained.

        With fixed tet vertices (``inv_mass`` 0), ``control._monolithic_tet.target_position`` holds one
        position per particle, initially the Model positions. Each step puts every fixed tet vertex on
        its entry, in the prediction and in every trial, with the velocity (target - x_n) / dt; every other
        entry must keep its Model position. A step without this namespace holds the fixed tet vertices at
        their Model positions and is refused while any of them is elsewhere. Fixed cloth vertices follow
        ``control._monolithic_cloth.target_position`` in the same way.
        """
        control = self.model.control()
        if not self.model.joint_count:
            # Model.control() omits joint arrays for joint-free scenes; step expects empty ones.
            for name in ("joint_f", "joint_target_q", "joint_target_qd"):
                setattr(control, name, wp.zeros(0, dtype=float, device=self.model.device))
        if self._materials is not None:
            namespace = Model.AttributeNamespace("_monolithic_cable")
            theta = [obj["rest_theta"] for obj in self._materials.cable]
            namespace.target_theta = wp.array(
                np.concatenate(theta) if theta else [], dtype=self._dtype, device=self.model.device
            )
            namespace.torque = wp.zeros(self._materials.theta_count, dtype=self._dtype, device=self.model.device)
            namespace.target_position = wp.array(
                self.model.particle_q.numpy(), dtype=self._states.vector, device=self.model.device
            )
            control._monolithic_cable = namespace
        self._tet_targets.add_to(control)
        self._cloth_targets.add_to(control)
        return control

    def _snapshot_material_control(self, control):
        namespace = getattr(control, "_monolithic_cable", None)
        targets = {
            "target_theta": self._cable_target_theta,
            "torque": self._cable_torque,
            "target_position": self._particle_target_x,
        }
        sources = {}
        for name, target in targets.items():
            source = getattr(namespace, name, None)
            if not isinstance(source, wp.array) or (source.shape, source.dtype, source.device) != (
                target.shape,
                target.dtype,
                target.device,
            ):
                raise ValueError(f"Invalid cable control: {name}")
            sources[name] = source
        self._material_control_status.zero_()
        wp.launch(
            state_checks.material_control,
            max(self._cable_torque.size, self._particle_target_x.size),
            [
                sources["target_theta"],
                sources["torque"],
                sources["target_position"],
                self._cable_fixed_theta,
                self._particle_model_x,
                self._cable_particles,
                self._material_control_status,
            ],
            device=self.model.device,
        )
        flags = self._material_control_status.numpy()
        for slot, name in enumerate(sources):
            if flags[slot]:
                raise ValueError(f"Nonfinite cable control: {name}")
        if flags[3]:
            raise ValueError("External cable torques require physically free theta")
        if flags[4]:
            particle = self.model.particle_count - int(flags[4])
            hint = next(
                (
                    f"; a fixed {t.kind} vertex follows control.{t.namespace}.target_position"
                    for t in (self._tet_targets, self._cloth_targets)
                    if t.host[particle]
                ),
                "",
            )
            raise ValueError(
                f"Cable control target_position moves particle {particle}, which is not a cable vertex, off its Model "
                f"position{hint}"
            )
        for name, target in targets.items():
            wp.copy(target, sources[name])
        return targets

    def _freeze_sdf(self, model):
        """Bind actual texels and indirection, excluding process-specific GPU handles."""
        fields = {}
        table = model._texture_sdf_data
        if table is None or not table.size:
            return fields
        values = table.numpy()
        for name in values.dtype.names:
            if name not in ("coarse_texture", "subgrid_texture", "subgrid_start_slots"):
                fields["sdf." + name] = values[name].copy()
        for name in ("_texture_sdf_coarse_textures", "_texture_sdf_subgrid_textures"):
            textures = getattr(model, name)
            if len(textures) != table.size:
                raise ValueError("Mesh SDF requires owned texture assets")
            for i, texture in enumerate(textures):
                shape = (texture.depth, texture.height, texture.width)
                if texture.num_channels != 1:
                    shape += (texture.num_channels,)
                pixels = np.empty(shape, dtype=np.float32)
                texture.copy_to(pixels)
                fields[f"{name}.{i}"] = pixels
        for i, slots in enumerate(model._texture_sdf_subgrid_start_slots):
            fields[f"sdf.slots.{i}"] = slots.numpy().copy()
        return fields

    def _make_kinematics(self, model, *, extra_config):
        fields = dict(extra_config)
        fields.update(self._physics_values)
        fields.update(self._contact.values)
        if self._contact.actor_samples is not None:
            fields.update(self._contact.actor_samples.fields)
        fields.update(self._coupled_config)
        fields.update(self._sdf_fields)
        return _TreeKinematics(
            model, actors=self._articulation_actors, extra_config=fields, dtype=self._dtype, mimic=self._mimic
        )

    def _make_states(self):
        return CoupledState(
            self._kinematics,
            self._actors,
            self._rigid,
            self._materials,
            cloth_contact=self._cloth_contact is not None,
            cable_contact=self._cable_contact is not None,
            tet_contact=self._tet_contact is not None,
            floating=self._floating,
            mimic=self._mimic,
            connections=self._connections,
            prescribed=self._tet_prescribed_host | self._cloth_prescribed_host,
            attachment=self._attachment,
        )

    def get_cloth_contact_diagnostics(self, state):
        """Return experimental cloth contact counts and compressive loads [N]."""
        self._states.validate(state)
        if self._cloth_contact is None:
            return {"method": "off", "enabled": False}
        history = state._monolithic_coupled
        values = history.cloth_contact_summary.numpy()
        return {
            "method": "point-cloud",
            "enabled": True,
            "force_valid": bool(history.force_valid.numpy()[0]),
            "generation": int(history.force_generation.numpy()[0]),
            "inter": {"candidates": int(values[0]), "active": int(values[1]), "compressive_load_N": float(values[2])},
            "self": {"candidates": int(values[3]), "active": int(values[4]), "compressive_load_N": float(values[5])},
            "particle_force_N": history.cloth_contact_particle_force.numpy().copy(),
            "configuration": dict(self._cloth_contact.config),
            "protection": {"strategy": "DCD", "continuous_path_checked": False},
        }

    def get_cloth_dissipation(self, state):
        """Return the energy that material damping and air drag took from each cloth in the last step [J].

        .. experimental::

            This method may change without notice.

        The membrane and bending parts are the viscous stress times the change
        of the strain and of the curvature. A sheet also loses energy to the
        implicit time step: what the mechanical energy balance of the step
        misses beyond these numbers is numerical and vanishes with the step.

        A step that was rolled back leaves the output state as it was, so this
        returns the work of an earlier step again: add up only steps whose
        ``last_stats.rolled_back`` is false.

        Args:
            state: The state the step published; one that no step has
                published is refused.

        Returns:
            One dictionary per cloth input with the keys ``membrane``,
            ``bending`` and ``drag``, all nonnegative.
        """
        self._states.validate(state)
        if self._cloth_batch is None:
            return ()
        history = state._monolithic_coupled
        if not history.force_valid.numpy()[0]:
            raise ValueError("No step has published this state, so it has no cloth dissipation")
        work = self._cloth_batch.dissipated_work(state.particle_q, state.particle_qd, float(history.last_dt.numpy()[0]))
        return tuple(dict(zip(("membrane", "bending", "drag"), map(float, row), strict=True)) for row in work)

    def get_cloth_clamp_forces(self, state):
        """Return the forces that hold the fixed cloth vertices in the last step [N].

        .. experimental::

            This method may change without notice.

        The clamp balances the elastic and viscous forces of the sheet, its
        air drag, the weight of the vertex and the contact forces on it. The
        forces that the state's ``particle_f`` applies to fixed vertices are
        not included, nor is what accelerates a fixed vertex that follows its
        target: the solver gives it no inertia. Together with the weight and
        the contact forces, the clamp forces of a sheet at rest add up to
        zero. Single precision resolves a force only down to the membrane
        stiffness times the rounding of the positions, at worst about 3e-5 N
        for 1 kN/m within 0.5 m of the origin.

        The weight is that in ``Model.gravity`` now: read the forces before
        gravity changes. A step that was rolled back leaves the output state
        as it was, so this returns the forces of an earlier step again; see
        ``last_stats.rolled_back``.

        Args:
            state: The state the step published; one that no step has
                published is refused.

        Returns:
            An array of shape (particle_count, 3), zero for all particles that
            are not fixed vertices of a cloth input.
        """
        history = self._states.validate(state)
        forces = np.zeros((self.model.particle_count, 3))
        if self._cloth_batch is None:
            return forces
        if not history.force_valid.numpy()[0]:
            raise ValueError("No step has published this state, so it has no clamp forces")
        ids, held = self._cloth_batch.held_forces(
            state.particle_q,
            state.particle_qd,
            float(history.last_dt.numpy()[0]),
            self.model.gravity.numpy(),
            history.contact_particle_force.numpy(),
        )
        forces[ids] = held
        return forces

    def get_cable_contact_diagnostics(self, state):
        """Return experimental cable contact counts, compressive loads [N] and deepest overlaps [m].

        ``candidates`` and ``active`` count sample-segment pairs (``active``: positive normal load; both
        segments clamped at a convex vertex count). The compressive load sums the normal loads of all
        pairs with sign, a sample-vertex pair subtracting its double count. ``max_overlap_m`` is the
        largest overlap at a sample point, a lower bound of the segment-segment penetration at crossings.
        """
        self._states.validate(state)
        if self._cable_contact is None:
            return {"method": "off", "enabled": False}
        history = state._monolithic_coupled
        values = history.cable_contact_summary.numpy()

        def channel(offset):
            return {
                "candidates": int(values[offset]),
                "active": int(values[offset + 1]),
                "compressive_load_N": float(values[offset + 2]),
                "max_overlap_m": float(values[offset + 3]),
            }

        return {
            "method": "cable-contact",
            "enabled": True,
            "force_valid": bool(history.force_valid.numpy()[0]),
            "generation": int(history.force_generation.numpy()[0]),
            "inter": channel(0),
            "self": channel(4),
            "particle_force_N": history.cable_contact_particle_force.numpy().copy(),
            "configuration": dict(self._cable_contact.config),
            "protection": {"strategy": "DCD", "continuous_path_checked": False},
        }

    def get_tet_contact_diagnostics(self, state):
        """Return the published tet-tet contact counts, compressive load [N], deepest intrusion [m] and particle
        forces [N].

        ``candidates`` counts the frozen sample-tet contacts of the last evaluation, ``active`` those with a
        positive normal load; ``compressive_load_n`` sums the normal loads in candidate-identity order;
        ``max_intrusion_m`` is the largest ``thickness - d`` over the contacts (d the signed soft-minimum
        distance), at least zero; ``inside_samples`` counts the samples (P1Q3 points and boundary vertices) inside
        any other tet by the winding number of its whole boundary, at the published positions.
        """
        self._states.validate(state)
        if self._tet_contact is None:
            return {"method": "off", "enabled": False}
        history = state._monolithic_coupled
        values = history.tet_contact_summary.numpy()
        return {
            "method": "tet-contact",
            "enabled": True,
            "force_valid": bool(history.force_valid.numpy()[0]),
            "generation": int(history.force_generation.numpy()[0]),
            "candidates": int(values[0]),
            "active": int(values[1]),
            "compressive_load_n": float(values[2]),
            "max_intrusion_m": float(values[3]),
            "inside_samples": int(values[4]),
            "particle_force_N": history.tet_contact_particle_force.numpy().copy(),
            "configuration": dict(self._tet_contact.config),
            "protection": {"strategy": "DCD", "continuous_path_checked": False},
        }

    def create_state(self, *, dt, source=None):
        """Initialize full integration history with positive dt, optionally from ordinary model state."""
        state = self._states.create(dt=dt, source=source)
        self._self_collision.check(state)
        if self._tet_contact is not None:
            self._tet_contact.check(state.particle_q)
        return state

    @property
    def tet_contact_report(self):
        """Tet contact samples pre-compressed (0 <= distance < thickness) at the last intersection check."""
        return () if self._tet_contact is None else tuple(dict(row) for row in self._tet_contact.report)

    @property
    def self_collision_report(self):
        """Self-collision pairs pre-compressed (0 <= gap < normal_smoothing) at the last overlap check."""
        return tuple(dict(row) for row in self._self_collision.report)

    def reset_state(self, state, *, dt):
        """Reinitialize history at current coordinates and clear published contact forces."""
        backup = self._states._copy_unchecked(state)
        try:
            self._states.reset(state, dt=dt)
            self._self_collision.check(state)
            if self._tet_contact is not None:
                self._tet_contact.check(state.particle_q)
        except Exception:
            state.assign(backup)
            raise

    def place_attached_tets(self, state, *, dt):
        """Move every tet of ``tet_attachment`` rigidly onto its link, in place, with the link's velocity.

        Use it when the joint coordinates or rates differ from the Model's, before ``create_state(source=state)`` or
        ``reset_state``; ``state`` may be an ordinary ``model.state()``. The tets take their Model shape: any
        deformation is lost. ``dt`` must be the time step the state is then created or reset with, because the
        velocities continue a rotation over one step."""
        if self._attachment is None:
            raise ValueError("place_attached_tets requires tet_attachment")
        self._states.place_attachment(state, dt)

    def get_attachment_wrenches(self, state):
        """Return the published world force [N] and moment [N m] of each bonded tet on its link, about the link's
        center of mass, with the tet numbers and Model bodies.

        The wrench holds the tet's elastic, inertial, gravity, contact and applied forces on the bonded vertices."""
        history = self._states.validate(state)
        bonds = None if self._attachment is None else self._attachment.bonds
        wrench = np.empty((0, 6), dtype=self._numpy_dtype) if bonds is None else history.attachment_wrench.numpy()
        return {
            "tet": () if bonds is None else tuple(bonds.tets.tolist()),
            "body": () if bonds is None else tuple(bonds.bodies.tolist()),
            "force": wrench[:, :3].copy(),
            "moment": wrench[:, 3:].copy(),
            "generation": int(history.force_generation.numpy()[0]),
            "valid": bool(history.force_valid.numpy()[0]),
        }

    def read_surface_field(self, state, tet=None, *, out=None):
        """Read the shape contact on the surface of a tet body from the state the last step published.

        Returns a :class:`MonolithicSurfaceField`: position, normal, area, displacement, normal and shear traction and
        stick or slip at three points of every surface triangle, and the resultants, in the frame of the link the body
        is bonded to (the world without a bond). Contact with cloth, cables and other tets is not included.

        Args:
            state: The state the last :meth:`step` wrote, unchanged since; anything else raises ``ValueError``.
            tet: Number of the tet body; may be left out when the Model has one.
            out: A field returned earlier for the same body, to be overwritten instead of allocating a new one.

        The arrays stay on the device; the check of ``state`` reads one number back. Nothing is allocated before the
        first call, and reading does not change later steps.
        """
        device = wp.get_device(self.model.device)
        if device.is_cuda and device.is_capturing:
            raise RuntimeError("read_surface_field cannot run during CUDA graph capture; it synchronizes with the host")
        numbers = sorted(actor.source_index for actor in self._actors.actors if actor.kind == "tet")
        if tet is None and len(numbers) == 1:
            tet = numbers[0]
        if isinstance(tet, (bool, np.bool_)) or not isinstance(tet, (int, np.integer)) or tet not in numbers:
            raise ValueError(f"tet must be one of the tet bodies {numbers}, not {tet!r}")
        require_published(self, state)
        reader = self._surface_readers.get(int(tet))
        if reader is None:
            reader = self._surface_readers[int(tet)] = SurfaceReader(self, int(tet))
        if out is None:
            out = reader.allocate()
        elif out.triangles is not reader.triangles:
            raise ValueError(f"out is not a field of tet {tet} of this solver")
        return reader.read(state, out)

    def save_checkpoint(self, state, path):
        """Atomically save complete NPZ state, appending .npz as in NumPy's path API."""
        path = Path(path)
        if not str(path).endswith(".npz"):
            path = Path(str(path) + ".npz")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".npz", delete=False) as f:
                temporary = Path(f.name)
            self._states.save_checkpoint(state, temporary)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def load_checkpoint(self, state, path):
        """Validate a checkpoint in scratch before replacing the target state."""
        backup = self._states.copy(state)
        try:
            self._states.load_checkpoint(state, path)
            if self._mimic is not None:
                self._mimic.check_state(state)
            if self._connections is not None and self._connections.scalar is not None:
                self._connections.scalar.check_state(state, max(2e-7, self._connections.tolerance))
        except Exception:
            state.assign(backup)
            raise

    def get_constraint_forces(self, state):
        """Return world force [N] and pure couple [N m] on the second anchor of each accepted connection."""
        history = self._states.validate(state)
        return {
            "sources": () if self._connections is None else tuple(c.source for c in self._connections.rows),
            "force": np.empty((0, 3), dtype=self._numpy_dtype)
            if self._connections is None
            else _diagnostic_snapshot(history.connection_force),
            "torque": _diagnostic_snapshot(history.connection_torque)
            if hasattr(history, "connection_torque")
            else np.zeros(
                (len(self._connections.rows) if self._connections is not None else 0, 3), dtype=self._numpy_dtype
            ),
            "generation": int(history.force_generation.numpy()[0]),
            "valid": bool(history.force_valid.numpy()[0]),
        }

    def get_distance_limits(self, state):
        """Return anchor distance [m], separation rate [m/s] and signed tension [N] for each DISTANCE joint."""
        history = self._states.validate(state)
        if self._connections is not None and self._connections.distance is not None:
            sources, bounds, normal, length, speed, tension = self._connections.distance.measurements(self.model, state)
        else:
            sources, bounds = (), np.empty((0, 2))
            normal = np.empty((0, 3), dtype=self._numpy_dtype)
            length, speed, tension = np.empty((3, 0), dtype=self._numpy_dtype)
        result = {"bounds": bounds, "normal": normal, "length": length, "radial_speed": speed, "tension": tension}
        for array in result.values():
            array.setflags(write=False)
        return {
            **result,
            "sources": sources,
            "generation": int(history.force_generation.numpy()[0]),
            "valid": bool(history.force_valid.numpy()[0]),
        }

    def get_mimic_forces(self, state):
        """Return the published generalized reaction on each active follower [N or N·m].

        The reaction is the transmission's generalized force acting on the follower; it balances the
        follower's other loads (inertia, drives, limits, contact and applied forces).

        Entries follow raw equality order, then unprojected Newton mimic order.
        ``leader_force`` is the reaction on the independent joint, or zero for a fixed-value row.
        Position and velocity errors are the follower values minus their prescribed values.
        The source descriptions distinguish rows with identical labels.
        Generation and validity follow contact force publication.
        """
        history = self._states.validate(state)
        if self._scalar_feedback is None:
            data = {
                key: np.empty(0, dtype=self._numpy_dtype)
                for key in ("force", "leader_force", "position_error", "velocity_error")
            }
            data["sources"] = ()
        else:
            pieces = [
                getattr(history, name).numpy() for name in ("mimic_force", "scalar_force") if hasattr(history, name)
            ]
            data = self._scalar_feedback.diagnostics(state, np.concatenate(pieces)[self._scalar_order])
        for value in data.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        return {
            **data,
            "generation": int(history.force_generation.numpy()[0]),
            "valid": bool(history.force_valid.numpy()[0]),
        }

    def get_contact_forces(self, state):
        """Return an independent, read-only snapshot of this state's final contact forces."""
        history = self._states.validate(state)
        torque = getattr(history, "contact_cable_torque", None)
        return MonolithicContactForces(
            history.contact_particle_force.numpy(),
            history.contact_body_force.numpy(),
            history.contact_joint_force.numpy(),
            bool(history.force_valid.numpy()[0]),
            int(history.force_generation.numpy()[0]),
            cable_torque=None if torque is None else torque.numpy(),
        )

    @property
    def contacts(self):
        """Return None; monolithic contact geometry is evaluated internally."""
        return None

    @contacts.setter
    def contacts(self, value):
        if value is not None:
            raise ValueError("SolverMonolithic does not accept external Contacts")

    def update_contacts(self, contacts, state=None):
        """Reject external contact updates; contact is evaluated internally."""
        raise ValueError("SolverMonolithic does not accept external Contacts")

    def set_collision_frequency(self, *, collision_frequency=None, collision_frequency_type=None):
        """Reject collision scheduling; no configuration is needed for internal contact."""
        if collision_frequency is not None or collision_frequency_type is not None:
            raise ValueError("SolverMonolithic does not support collision scheduling")

    def reset(self, state, world_mask=None, flags=None):
        """Require explicit dt when resetting the complete integration history."""
        raise NotImplementedError("Use reset_state(state, dt=...) for SolverMonolithic")

    def notify_model_changed(self, flags):
        """Require reconstruction after changes to the bound model."""
        raise NotImplementedError("Rebuild SolverMonolithic after model changes")

    @property
    def precision(self):
        """Return the immutable nonlinear precision; rebuild to change it."""
        return self._precision

    def _validate_components(self):
        """Guard solver-owned storage without rereading immutable Model inputs."""
        if self._layout != self._linear.layout or self._layout.identity != self._actors.identity:
            raise ValueError("Actor layout changed; rebuild solver")
        for name, source in self._rigid._maps.items():
            if getattr(self._rigid, name) is not source:
                raise ValueError(f"Rigid mapping changed: {name}")

    def step(self, state_in, state_out, control, contacts=None, dt=0.0, *, root_drive_limits=None):
        if self._materials is not None:
            self._snapshot_material_control(control)
        self._validate_components()
        self._stopped_failure = None
        self._converged_energy = self._converged_token = None
        self._converged_assessed = False
        if contacts is not None or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Articulation step requires no contacts and finite positive dt")
        dt = self._kinematics.timestep(dt)
        checks = self._checks
        # The input checks are judged in their original order after one read.
        with checks.batch():
            self._states.validate(state_in, checks=checks)
            if state_out is not state_in:
                self._states.validate(state_out, checks=checks)
            if self._cloth_model is not None:
                self._cloth_model.check(self.model, checks)
            for targets in (self._tet_targets, self._cloth_targets):
                targets.snapshot(control, state_in, checks)
            for name in ("joint_f", "joint_target_q", "joint_target_qd"):
                array = getattr(control, name, None)
                if not isinstance(array, wp.array) or (array.shape, array.dtype, array.device) != (
                    (
                        self.model.joint_target_q.size
                        if name == "joint_target_q" and self.model.joint_count
                        else self.model.joint_dof_count,
                    ),
                    wp.float32,
                    self.model.device,
                ):
                    raise ValueError(f"Invalid articulation control: {name}")
            k, obj = self._kinematics, self._objective
            self._input_status.zero_()
            wp.launch(
                kernels.freeze_step_forces,
                max(self.model.joint_dof_count, control.joint_target_q.size, k.bodies, self.model.gravity.size),
                [
                    state_in.body_f,
                    self.model.gravity,
                    k.mass,
                    self.model.body_world,
                    k.body_map,
                    k.dof_map,
                    k.types,
                    k.dof_joint,
                    control.joint_f,
                    control.joint_target_q,
                    control.joint_target_qd,
                    obj.force,
                    obj.torque,
                    obj.joint_force,
                    self._input_status,
                ],
                device=self.model.device,
            )
            if k.internal_free.size:
                wp.launch(
                    kernels.apply_internal_free_wrenches,
                    k.internal_free.size,
                    [k.internal_free, k.starts, k.children, obj.joint_force, obj.force, obj.torque, self._input_status],
                    device=k.device,
                )
            if self._connections is not None:
                # Hard constraints check their control on the host (a read in scenes with passive distance or loop
                # DOFs); an error there reports after the checks above.
                self._connections.check_control(control)

            def controls(status):
                for index, name in enumerate(("joint_f", "joint_target_q", "joint_target_qd")):
                    if status[index]:
                        raise ValueError(f"Invalid articulation control: {name}")

            def forces(status):
                if status[3]:
                    raise ValueError("Articulation requires finite spatial wrenches and gravity")
                self._has_link_torque = bool(status[4])

            def generations(state_in_generation, state_out_generation):
                self._step_generation = max(
                    self._step_generation, int(state_in_generation[0]), int(state_out_generation[0])
                )

            checks.add(self._input_status, controls)
            self._joint_terms.snapshot_targets(control, checks)
            self._floating.set_step_limits(root_drive_limits)
            self._floating.snapshot(control, obj, checks)
            checks.add(self._input_status, forces)
            checks.add(
                (state_in._monolithic_coupled.force_generation, state_out._monolithic_coupled.force_generation),
                generations,
            )
        # A rollback returns its input, so the same state, control and time step roll back again. Only the
        # step after a rollback compares its input with that one (host reads of every input array).
        # The copy is put back only when this step turns out to repeat that rollback.
        previous, self._rolled_back_input = self._rolled_back_input, None
        repeats = previous is not None and previous.matches(
            state_in, control, dt, root_drive_limits, self.model.gravity
        )
        self._rigid.prepare(state_in, control, dt)
        if self._original is None:
            self._original = self._states.copy(state_in)
            self._accepted = self._states.copy(state_in)
            self._trial = self._states.copy(state_in)
            # The mapping follows the state objects when accepted/trial swap.
            self._steps = {
                id(state): tuple(wp.zeros_like(a) for a in self._external_steps)
                for state in (self._original, self._accepted, self._trial)
            }
        for state in (self._original, self._accepted, self._trial):
            state.assign(state_in)
            for increment in self._steps[id(state)]:
                increment.zero_()
            self._steps[id(state)][4].fill_(wp.quat_identity(self._dtype))
            self._steps[id(state)][6].fill_(wp.quat_identity(self._dtype))
        self._prepare_step(state_in, state_out, dt)
        if self._connections is not None:
            self._connections.begin(self._accepted, self._trial, state_in, dt)
        self._step_generation += 1
        self._metrics = {
            "matrix_assembly_count": 0,
            "regularization_retries": 0,
            "predictor_fallbacks": 0,
            "linear_iterations": 0,
            "linear_scheduled_slots": 0,
            "line_search_iterations": 0,
            "factor_setup_count": 0,
            "factor_failure_count": 0,
            "preconditioner_applications": 0,
        }
        self._variational = {
            "globalization": self._globalization,
            "trials": [],
            "linear_postchecks": [],
            "configuration": self._kinematics.digest.hex(),
        }
        cable_preconditioner = self._linear._cable_preconditioner
        if cable_preconditioner is not None:
            cable_preconditioner.step_shift_max.zero_()
        k = self._kinematics
        k.evaluate_state(self._accepted)
        if not self._domain(self._accepted):
            self._restart_from_step_start("domain", "Inertial prediction left the local domain")
        failure = None
        status = self.Status.NONFINITE
        published = False
        try:
            status = self._iterate_articulation(dt)
            if self._can_publish(status):
                with checks.batch():
                    self._validate_final(dt, status)
                    # A PD-stabilized B cannot certify the candidate's physical inertia.
                    k.validate_inertia(checks, error=lambda message: _StepFailure(self.Status.NONFINITE, message))
                # The publication's checks and diagnostics: one read; a failure restores state_out.
                with checks.batch():
                    self._finish_candidate(self._accepted, dt)
                    self._states.bind(self._accepted, dt=dt)
                    self._states.validate(self._accepted, checks=checks)
                    state_out.assign(self._accepted)
                    self._joint_force_metrics(state_out)
                    self._publish_diagnostics()
                published = True
                if self._tet_targets.any or self._cloth_targets.any:
                    wp.copy(self._published_target_x, self._particle_target_x)
        except _StepFailure as error:
            status, failure = error.status, str(error)
        except Exception as error:
            status, failure = self.Status.NONFINITE, str(error)
            raise
        finally:
            if not published:
                self._restore(state_out, in_place=state_out is state_in)
                for key in ("actor_contact_pairs", "floating_root_saturation", "self_collision"):
                    self._variational.pop(key, None)
                # Also a step that ran out of iterations, which has no reason of its own.
                failure = (
                    "; ".join(filter(None, (failure, self._cloth_targets.moves(self._original.particle_q)))) or None
                )
            read = self._step_diagnostics(cable_preconditioner)
            if "residual" in read:
                # An owned read-only copy.
                read["residual"].setflags(write=False)
                self._variational["residual"] = read["residual"]
            if cable_preconditioner is not None:
                # Largest preconditioner-only shift of any cable factor in this step.
                self._variational["cable_used_shift_max"] = float(read["shift"][0])
            if self._cables:
                # Net common-spin residual [N m] the gauge removed from each pinned cable at the last evaluation
                # (NaN when not pinned), so a removed load stays visible. The removal comes before the evaluation's
                # checks are judged: a failed step reports its last evaluation's net.
                self._variational["cable_pinned_net_torque"] = {
                    f"cable_{cable.actor.source_index}": float(value)
                    for cable, value in zip(self._cables, read["removed"], strict=True)
                }
            self._variational["graphs"] = self._graphs.summary()
            if self._contact_pool:
                self._variational["contact_graphs"] = {
                    "batch": self._contact._batch.graphs.summary(),
                    "pool": self._contact.pool.graphs.summary(),
                    "bsr": self._linear._fixed_bsr[0].graphs.summary(),
                    "internal": self._linear._fixed_bsr[1].graphs.summary(),
                }
            if self._tet_contact is not None:
                self._variational["tet_contact_graphs"] = {
                    "query_response": self._tet_contact.graphs.summary(),
                    "pool": self._tet_contact.pool.graphs.summary(),
                }
            if self._contact_spatial:
                self._variational["contact_spatial"] = self._contact.spatial_diagnostics(read["candidates"])
            self._last_stats = self.Stats(
                status=status,
                failure_reason=failure,
                converged=status == self.Status.SUCCESS and published,
                rolled_back=not published,
                step_generation=self._step_generation,
                preconditioner_kind=self._options.preconditioner.method,
                q_block_count=k.tree_count,
                variational=MappingProxyType(self._variational.copy()),
                **self._metrics,
            )
        stats = self._last_stats
        stopped = not stats.converged and not stats.rolled_back
        detail = dict(stats.variational)
        detail.update(
            publication_status="STOPPED_ACCEPTED" if stopped else "CONVERGED" if stats.converged else "HARD_FAILURE",
            publish_policy=self._coupled_publish_policy,
            alignment_policy=self._contact.alignment_policy,
            energy_acceptance="variational" if self._conservative_energy() else "heuristic",
            accepted_count=sum(bool(t.get("accepted")) for t in detail["trials"]),
        )
        detail["zero_accepted_publication"] = stopped and detail["accepted_count"] == 0
        if stopped:
            detail["stopped_candidate"] = {
                "original_status": stats.status.value,
                "original_failure": self._stopped_failure,
                "accepted_count": detail["accepted_count"],
                "final_ratios": {
                    name: self._metrics["convergence_ratio" + suffix]
                    for name, suffix in (("global", ""), ("q", "_q"), ("x", "_x"))
                    if "convergence_ratio" + suffix in self._metrics
                },
            }
            detail["stopped_candidate"]["final_ratios"].update(
                {
                    name: values["convergence_ratio_" + name]
                    for category in ("material_blocks", "articulation_blocks", "tet_blocks")
                    for name, values in detail.get(category, {}).items()
                }
            )
        failure = (self._stopped_failure or stats.status.value) if stopped else stats.failure_reason
        if stats.rolled_back and repeats:
            self._rolled_back_input = previous
            previous.count += 1
            detail["repeated_rollback"] = {"count": previous.count, "first_generation": previous.generation}
            note = (
                f"rollback {previous.count + 1} from the same state, control and time step "
                f"since step {previous.generation}"
            )
            failure = note if failure is None else f"{failure}; {note}"
        elif stats.rolled_back:
            self._rolled_back_input = RolledBackInput(
                state_in, control, dt, root_drive_limits, self.model.gravity, self._step_generation
            )
        self._last_stats = replace(stats, variational=MappingProxyType(detail), failure_reason=failure)
        return state_out

    def _restart_from_step_start(self, trigger, reason):
        """Start the step's Newton iteration from the step start x_n instead of the inertial prediction.

        ``trigger`` is ``"domain"`` (the prediction left the local domain) or ``"contact_geometry"`` (the
        shape-contact geometry check rejected its first evaluation). The restart point is each owner's own
        zero step from the step start: a candidate along a zero direction with alpha 0, accepted. Free
        coordinates return to x_n with zero increments (identity rotation increments) and zero rates;
        prescribed coordinates (fixed cable vertices and angles) stay on their control targets, as in every
        trial and in the prediction, with the rates of that motion. Cable friction's iterate history starts
        over, as at the step start. A restarted step that stops without an accepted trial is not published
        (``_can_publish``). At most once per step; the restart is counted and
        its trigger and first failure are recorded.
        """
        if self._metrics["predictor_fallbacks"]:
            raise RuntimeError(f"Step {self._step_generation} already restarted from its start; {trigger}: {reason}")
        for state in (self._accepted, self._trial):
            state.assign(self._original)
            for target, source in zip(self._steps[id(state)], self._steps[id(self._original)], strict=True):
                wp.copy(target, source)
        self._delta.zero_()
        self._contact.reset_step_history()
        if self._cloth_contact is not None:
            self._cloth_contact.reset_step_history()
        if self._cable_contact is not None:
            self._cable_contact.reset_step_history()
        if self._angular is not None:
            self._angular.reset_step_history()
        self._problem.candidate(self._numpy_dtype(0), self._dt)
        self._problem.accept()
        self._metrics["predictor_fallbacks"] = 1
        self._variational["predictor_fallback"] = {"trigger": trigger, "reason": reason}

    def _restart_unmoved(self):
        """Whether the step restarted from its start and has accepted no trial since."""
        return bool(self._metrics["predictor_fallbacks"]) and not any(
            t.get("accepted") for t in self._variational["trials"]
        )

    def _policy_publishes(self, status):
        """Whether the publication policy alone publishes a step that ended with ``status``."""
        return status == self.Status.SUCCESS or (
            self._coupled_publish_policy in ("last_accepted", "current_iterate")
            and status
            in (
                self.Status.NONLINEAR_MAX_ITERATIONS,
                self.Status.NONLINEAR_STAGNATION,
                self.Status.REGULARIZATION_EXHAUSTED,
            )
            and (
                self._coupled_publish_policy == "current_iterate"
                or any(t.get("accepted") for t in self._variational["trials"])
            )
        )

    def _can_publish(self, status):
        # A restarted step that stops without moving from its restart point would publish x_n with the
        # step-start momentum discarded and no force to account for it. A restart point that satisfies every
        # row is a converged step and publishes.
        if status != self.Status.SUCCESS and self._restart_unmoved():
            return False
        return self._policy_publishes(status)

    def _unmoved_restart_failure(self, status, failure):
        """The failure of a restarted step that stopped without an accepted trial: its own stop status,
        and a reason naming the restart, its first failure and the stop."""
        record = self._variational["predictor_fallback"]
        return _StepFailure(
            status, f"Restarted step ({record['trigger']}: {record['reason']}) accepted no trial; {failure}"
        )

    def _iterate_articulation(self, dt):
        try:
            status = iterate(self, dt)
        except _StepFailure as error:
            if self._can_publish(error.status):
                self._stopped_failure = str(error)
                return error.status
            if self._restart_unmoved() and self._policy_publishes(error.status):
                # Only the restart withholds this stop's publication.
                raise self._unmoved_restart_failure(error.status, str(error)) from error
            raise
        if not self._can_publish(status) and self._policy_publishes(status):
            # A stop returned at the iteration budget without an accepted trial since the restart.
            raise self._unmoved_restart_failure(status, f"stopped with {status.value}")
        return status

    def _prepare_step(self, state_in, state_out, dt):
        self._dt = dt
        # The force generations were judged with the step's input checks; an in-place step restores from the
        # step start and needs no output backup.
        if state_out is not state_in:
            if self._out_backup is None:
                self._out_backup = self._states.copy(state_out)
            else:
                self._out_backup.assign(state_out)
        wp.copy(self._frozen_force, state_in.particle_f)
        wp.copy(self._frozen_gravity, self.model.gravity)
        self._problem.predict(state_in)

    def _evaluate(self, state, dt, *, build_tangent=True, device_result=False):
        energy, residual, absolute = self._problem.evaluate(state, dt, build_tangent=build_tangent)
        return energy, residual if device_result else residual.numpy().copy(), absolute

    def _settle_cable_gauges(self, checks=None):
        self._gauges.qualify(self, checks)

    def _initial_reference(self, dt, *, device_result=False):
        if self._contact_spatial:
            self._contact._reference_mode = True
        try:
            residual = self._evaluate(self._original, dt, build_tangent=False, device_result=device_result)[1]
            self._criterion.freeze_reference(self._complete_r)
        finally:
            if self._contact_spatial:
                self._contact._reference_mode = self._contact._evaluated = False
        if device_result:
            wp.copy(self._reference_device, residual)
            return self._reference_device
        return residual

    def _refresh_candidates(self):
        """Refresh before the current E/r/B/baseline, including the budget's final check."""
        state, k = self._accepted, self._kinematics
        try:
            self._contact.refresh(
                k.gather_q(state),
                state.particle_q,
                rigid_com=state._monolithic_coupled.rigid_com,
                **({"roots": k.state_roots(state)} if k.floating_count else {}),
            )
            if self._cloth_contact is not None:
                self._cloth_contact.refresh(state.particle_q)
            if self._cable_contact is not None:
                self._cable_contact.refresh(state.particle_q)
            if self._tet_contact is not None:
                self._tet_contact.refresh(state.particle_q)
        except ValueError as error:
            raise _StepFailure(self.Status.NONFINITE, str(error)) from error

    def _conservative_energy(self):
        return (
            self._contact.conservative_energy
            and not self._has_link_torque
            and not self._rigid.has_torque
            and not self._floating.has_torque
            and (self._cloth_contact is None or not self._cloth_contact.friction_active)
            # Cable friction freezes its load, normal and material points at the step start, so within a
            # step it is a potential of the positions and keeps the energy variational; so does torsional and
            # rolling friction (step-start pair load and normal, a function of the relative rotation).
            # v1 tet contact is frictionless; keep the condition for when friction is added.
            and (self._tet_contact is None or self._tet_contact.mu == 0.0)
        )

    def _trial_evaluation(self, dt, *, device_result=False):
        result = self._problem.evaluate_trial(dt)
        if result is None or device_result:
            return result
        energy, residual, absolute = result
        return energy, residual.numpy().copy(), absolute

    def _displacement(self, state):
        """Return the native step displacement ``x - x_n`` of a state's particles.

        Internal states carry it exactly. Any other state, such as a diagnostic
        copy, derives it once from its rounded positions.
        """
        steps = self._steps.get(id(state))
        if steps is not None:
            return steps[0]
        displacement = self._external_steps[0]
        wp.launch(
            kernels.step_displacement,
            displacement.size,
            [state.particle_q, self._original.particle_q, displacement],
            device=self.model.device,
        )
        return displacement

    def _theta_step(self, state):
        """Return the native cable angle increment ``theta - theta_n`` of a state."""
        steps = self._steps.get(id(state))
        if steps is not None:
            return steps[1]
        increment = self._external_steps[1]
        if increment.size:
            wp.launch(
                kernels.step_displacement,
                increment.size,
                [
                    state._monolithic_coupled.cable_theta,
                    self._original._monolithic_coupled.cable_theta,
                    increment,
                ],
                device=self.model.device,
            )
        return increment

    def _joint_step(self, state):
        """Return the native local joint increment ``q - q_n`` of a state."""
        steps = self._steps.get(id(state))
        if steps is not None:
            return steps[2]
        k, obj = self._kinematics, self._objective
        if k.count:
            q = k.gather_q(state)
            k.coordinate_difference(q, obj.qn, obj.step)
        return obj.step

    def _rigid_steps(self, state):
        """Return the native rigid COM and rotation increments of a state."""
        steps = self._steps.get(id(state))
        if steps is not None:
            return steps[3:5]
        return self._rigid.derive_steps(state)

    def _root_steps(self, state):
        """Return the native floating-root COM and rotation increments of a state."""
        steps = self._steps.get(id(state))
        if steps is not None:
            return steps[5:7]
        return self._floating.derive_steps(state)

    def _contact_steps(self, state):
        """Return the particle, link and rigid increments contact forms its slip from.

        Link increments are those of the articulation's last evaluation, which
        precedes contact evaluation.
        """
        k = self._kinematics
        return (self._displacement(state), k.translation_steps, k.rotation_steps, *self._rigid_steps(state))

    def _take_trial(self, alpha, dt):
        self._problem.candidate(alpha, dt)

    def _effective_displacement(self, *, device_result=False):
        displacement = self._problem.difference(self._accepted, self._trial)
        return displacement if device_result else displacement.numpy().copy()

    def _assemble(self, iteration, *, device_result=False, project_contact=False):
        k, linear, obj = self._kinematics, self._linear, self._objective
        self._assembly_sequence += 1
        self._generation = MonolithicLinearGeneration(
            self._step_generation,
            iteration,
            self._contact.evaluation_generation,
            self._assembly_sequence,
            history_epoch=self._step_generation,
            project_contact=project_contact,
        )
        checks = self._checks
        if self._attachment is not None:
            self._attachment.set_projection(project_contact)
        # The assembly flags, counts and triplets are read once before the build (the counts choose it); the built
        # values and the scaling are judged with the next read (the assessment, in the Newton loop).
        with checks.batch():
            assembly = linear.begin_assembly(self._generation)
            self._problem.assemble(assembly, self._dt, checks)
            if self._mimic is not None:
                self._mimic.restrict_matrix(assembly.global_scalar_triplets)
            built = linear.finalize_assembly(generation=self._generation, checks=checks, judge=self._require_built)
            self._require_linear(built.status)
            wp.launch(
                kernels.dynamic_diagonal,
                self._diagonal.size,
                [
                    k.jt,
                    k.jw,
                    k.rotations,
                    k.mass,
                    k.second,
                    obj.armature,
                    self._tet.ids,
                    self._tet.physics.dynamic_mass_diagonal,
                    self._dtype(self._dt),
                    linear.q_local,
                    k.jac_offsets,
                    k.body_dof_starts,
                    k.dof_body_starts,
                    k.dof_body_ends,
                    self._layout.x_scalar_offset,
                    self._diagonal,
                ],
                device=self.model.device,
            )
            if self._mimic is not None:
                self._mimic.scale_diagonal(self._diagonal)
            epsilon_d = self._config.epsilon_d
            if self._coordinate_rows:
                status = linear.build_mixed_scaling(
                    self._diagonal,
                    self._coordinate_scale,
                    self._coordinate_mask,
                    epsilon_d=epsilon_d,
                    generation=self._generation,
                    checks=checks,
                    judge=self._require_linear,
                )
            else:
                status = linear.build_scaling(
                    self._diagonal,
                    epsilon_d=epsilon_d,
                    generation=self._generation,
                    checks=checks,
                    judge=self._require_linear,
                )
            self._require_linear(status)
            self._gauges.commit(linear._cable_preconditioner)
            checks.add((), self._count_assembly)
        return None, linear.scale if device_result else linear.scale.numpy().astype(self._numpy_dtype)

    def _require_built(self, result):
        self._require_linear(result.status)

    def _count_assembly(self):
        # Counted once its checks have passed, as before they were read here. A failed assembly is not counted,
        # except a signed search assembly that the Newton loop follows with a projected one (``iteration.py``).
        self._metrics["matrix_assembly_count"] += 1

    def _physical_linear_error(self, matrix, direction, residual, scale, *, device_result=False):
        if isinstance(residual, wp.array):
            wp.copy(self._post_r, residual)
        else:
            self._post_r.assign(residual)
        b = self._linear.k_global_scalar_bsr
        self._post_lambda.fill_(self._linear._lambda)
        buffers = [
            b.offsets,
            b.columns,
            b.values,
            self._delta,
            self._post_r,
            self._linear.scale,
            self._post_lambda,
            self._post_original,
            self._post_regularization,
            self._post_error,
            self._post_magnitude,
            self._post_material,
            self._post_material_magnitude,
        ]
        operator, long_rows = self._linear._material_operator, self._linear.long_rows

        def posterior():
            # Cable element tangents act on the physical direction outside the assembly.
            self._post_material.zero_()
            self._post_material_magnitude.zero_()
            if operator is not None:
                operator.add_product(
                    self._delta, operator.ones, self._post_material, magnitude=self._post_material_magnitude
                )
            inputs = [*buffers, long_rows.flags]
            wp.launch(kernels.sparse_posterior, self._post_error.size, inputs, device=self.model.device)
            if long_rows.count:
                long_rows.add(b.offsets, b.columns, b.values, self._delta)
                inputs = [long_rows.rows, long_rows.row_chunks, long_rows.partials, *buffers[3:]]
                wp.launch(kernels.long_row_posterior, long_rows.count, inputs, device=self.model.device)

        self._graphs.run(
            "coupled_posterior",
            (
                self._layout.identity,
                self.precision.value,
            ),
            [*buffers, *long_rows.buffers(), *(() if operator is None else operator.buffers())],
            posterior,
        )
        return self._post_error if device_result else self._post_error.numpy().copy()

    def _project_gauges(self):
        self._gauges.project(self)

    def _iterate_token(self):
        """Identify the iterate and the last evaluation and assembly: the accepted state object and whether it was
        the last one evaluated, the solver's evaluations, the step's assemblies and trials, and the contact
        evaluation and candidate generations."""
        return (
            id(self._accepted),
            getattr(self, "_current_state", None) is self._accepted,
            self._evaluation_count,
            self._metrics["matrix_assembly_count"],
            len(self._variational["trials"]),
            getattr(self._contact, "evaluation_generation", None),
            getattr(self._contact, "candidate_generation", None),
        )

    def _validate_final(self, dt, status):
        """Check the candidate before publication.

        A converged step was evaluated at this iterate by the Newton loop's last round, with the same contact
        candidates and nothing changed since; repeating that evaluation gives the same numbers, so the loop's energy
        and residual are reused. Where that round also assembled and assessed the iterate, its verdict is reused;
        where it returned on the iterate's physical bounds before assembling (FP32), the iterate is assembled and
        assessed here. The loop's evaluation is reused only while ``_iterate_token`` still matches the one taken
        with it: any later evaluation, assembly, trial, shape-contact candidate refresh or accepted-state swap
        re-evaluates. A candidate refresh of the cable, cloth or tet contact alone, without an evaluation, and a
        direct write into the accepted state's arrays are not seen. Any other publishable stop re-evaluates its
        iterate here.
        """
        energy, self._converged_energy = self._converged_energy, None
        token, self._converged_token = self._converged_token, None
        assessed, self._converged_assessed = self._converged_assessed, False
        evaluated = status == self.Status.SUCCESS and energy is not None and token == self._iterate_token()
        if evaluated and assessed:
            converged = True
        else:
            if evaluated:
                # The loop's evaluation of this iterate copied its residual here.
                residual = self._accepted_r
            else:
                energy, residual, _ = self._problem.evaluate_accepted(dt)
            with self._checks.batch():
                scale = self._problem.linearize(self._metrics["nonlinear_iterations"])
                assessment = measure(self, residual, self._reference_residual, scale)
            self._problem.record_residual(energy, residual)
            converged = assessment.converged
        # Objective/scaling boundaries already check every residual/scale entry on device.
        if not np.isfinite(energy):
            raise _StepFailure(self.Status.NONFINITE, "Final coupled candidate contains nonfinite E/r/scale")

        def domain(flags):
            if flags[0]:
                raise _StepFailure(self.Status.NONFINITE, "Final coupled candidate left the local domain")

        # Judged with the step's checks: the gate failure below first runs the pending domain judgement.
        with self._checks.batch():
            self._checks.add(self._problem.check_domain(self._accepted, self._accepted), domain)
            if self._connections is not None and self._connections.feasibility(self._accepted) > 1:
                raise _StepFailure(
                    self.Status.NONLINEAR_STAGNATION, "Final coupled candidate failed hard constraint geometry"
                )
            if not self._can_publish(status) or (status == self.Status.SUCCESS and not converged):
                raise _StepFailure(
                    self.Status.NONLINEAR_STAGNATION, "Final coupled candidate failed strict physical gates"
                )

    def _step_diagnostics(self, cable_preconditioner):
        """Device values for the diagnostics of every step, published or not, from one read: the last residual, the
        largest cable preconditioner shift, the pinned cables' removed net torque and the spatial candidate count."""
        checks, read = self._checks, {}
        with checks.batch():
            if isinstance(self._variational.get("residual"), wp.array):
                checks.add(self._variational["residual"], lambda values: read.__setitem__("residual", values))
            if cable_preconditioner is not None:
                checks.add(cable_preconditioner.step_shift_max, lambda values: read.__setitem__("shift", values))
            if self._cables:
                checks.add(self._gauges.removed_net, lambda values: read.__setitem__("removed", values))
            if self._contact_spatial:
                checks.add(self._contact.spatial_count, lambda values: read.__setitem__("candidates", values))
        return read

    def _finish_candidate(self, state, dt):
        history = getattr(state, self._states.namespace)
        arrays = [history.contact_joint_force, history.contact_particle_force, history.contact_body_force]
        torque = getattr(history, "contact_cable_torque", None)
        if torque is not None:
            arrays.append(torque)
        for array in arrays:
            array.zero_()
        self._problem.publish(state)
        if self._cloths and self._contact.pool.lazy_force:
            # The publication added the contact forces to the material rows the evaluation had checked.
            arrays.append(self._cloth_batch.raw)
        if self._connections is not None:
            self._connections.publish(self, state)
            arrays.append(history.connection_force)
            if self._connections.scalar is not None:
                arrays.append(history.scalar_force)
            if self._connections.has_weld:
                arrays.append(history.connection_torque)
        if self._mimic is not None:
            self._mimic.publish(history.mimic_force)
            arrays.append(history.mimic_force)
        if self._attachment is not None:
            self._attachment.publish_wrench(history.contact_particle_force, history.attachment_wrench)
            arrays.append(history.attachment_wrench)

            def deviation(value):
                self._variational["tet_attachment_deviation"] = float(value[0])

            self._checks.add(self._attachment.deviation, deviation)
        if self._cloths or self._cables:
            # One read of the batch's rows; each sheet gets its read-only part.
            rows = _diagnostic_snapshot(self._cloth_batch.raw) if self._cloths else ()
            self._variational["cloth_reactions"] = tuple(rows[cloth.coordinates] for cloth in self._cloths)
            self._variational["cable_reactions"] = tuple(_diagnostic_snapshot(c.raw) for c in self._cables)
        generation = self._step_generation

        def force_generation():
            # Judged after the contact pairs (added by the publication above) and before the self-collision counts.
            pairs = self._variational.get("actor_contact_pairs", ())
            if hasattr(pairs, "set_force_generation"):
                pairs.set_force_generation(generation)
            else:
                for pair in pairs:
                    pair["force_generation"] = generation

        self._checks.add((), force_generation)
        self._force_status.zero_()
        for index, array in enumerate(arrays):
            values = state_checks.scalar_view(array)
            if values.size:
                wp.launch(
                    state_checks.finite,
                    values.size,
                    [values, self._force_status, min(index, 2)],
                    device=self.model.device,
                )

        def finish(status):
            if status.any():
                raise _StepFailure(self.Status.NONFINITE, "Final contact force is nonfinite")
            self._variational["contact_model"] = self._contact.contact_model
            self._variational["contact_force_generation"] = self._step_generation
            self._variational["contact_keys"] = self._contact.count

        # Judged with the step's checks; the force history below is written on the device before the judgement
        # and belongs to the private accepted state.
        self._checks.add(self._force_status, finish)
        history.force_generation.fill_(self._step_generation)
        history.force_valid.fill_(1)

    def _restore(self, state, *, in_place=False):
        # The original state already snapshots every input field for in-place steps.
        state.assign(self._original if in_place else self._out_backup)

    def _domain(self, state):
        return self._problem.domain(self._accepted, state)

    def _publish_diagnostics(self):
        """Step diagnostics of the published state, from the final evaluation, recorded when the step's checks are
        judged (no read of their own).

        ``floating_root_saturation``: per floating root, whether the drive's force and torque limits
        clip it (only with floating roots). ``self_collision``: the resolved self pairs and
        the A-self pairs carrying force, from ``actor_contact_pairs``.
        """
        if self._floating.count:

            def saturation(bits):
                self._variational["floating_root_saturation"] = self._floating.saturation_report(bits)

            self._checks.add(self._floating.saturation, saturation)
        if self._self_collision.enabled:

            def self_collision():
                pairs = self._variational.get("actor_contact_pairs") or ()
                if hasattr(pairs, "loaded"):
                    active = pairs.loaded("A-self")
                else:
                    active = sum(
                        1 for p in pairs if p.get("kind") == "A-self" and any(any(v) for v in p.get("world_wrench", ()))
                    )
                self._variational["self_collision"] = {
                    "pairs": len(self._self_collision.pairs),
                    "active_pairs": active,
                }

            self._checks.add((), self_collision)

    def _joint_force_metrics(self, state):
        """Bind scalar force diagnostics to the successfully published state: added to the step's metrics when the
        step's checks are judged."""
        p = self._joint_parameters_host

        def metrics(q, v, qt, vt):
            # Coordinates of BALL and internal FREE joints are longer than their DOFs; the scalar terms use DOFs.
            q = q[: self._kinematics.count]
            raw = p[:, 0] * (q - qt) + p[:, 1] * (v - vt)
            pd = -np.clip(raw, -p[:, 2], p[:, 2])
            limit, power = np.zeros_like(q), np.zeros_like(q)
            for sign, bound in ((1.0, p[:, 4]), (-1.0, p[:, 3])):
                d = sign * (q - bound)
                z = np.clip(d / p[:, 7], 0.0, 1.0)
                activation = z * z * (3.0 - 2.0 * z)
                damper = p[:, 6] * activation * np.maximum(sign * v, 0.0)
                limit -= sign * (p[:, 5] * np.maximum(d, 0.0) + damper)
                power -= damper * sign * v
            friction = -p[:, 8] * v / np.hypot(v, p[:, 9])
            self._metrics.update(
                {
                    "joint_force_generation": self._step_generation,
                    "joint_pd_force": tuple(pd.tolist()),
                    "joint_limit_force": tuple(limit.tolist()),
                    "joint_friction_force": tuple(friction.tolist()),
                    "joint_pd_saturated": tuple(((p[:, 0] + p[:, 1] > 0) & (abs(raw) >= p[:, 2])).tolist()),
                    "joint_limit_damping_power": tuple(power.tolist()),
                    "joint_friction_power": tuple((friction * v).tolist()),
                }
            )

        k = self._kinematics
        self._checks.add((k.gather_q(state), k.gather_qd(state), self._objective.qt, self._objective.vt), metrics)

    @property
    def last_stats(self):
        return self._last_stats

    def _require_linear(self, status: MonolithicLinearStatus) -> None:
        if status == MonolithicLinearStatus.SUCCESS:
            return
        mapped = {
            "NON_POSITIVE_PIVOT": self.Status.PRECONDITIONER_FACTORIZATION_FAILED,
            "NON_POSITIVE_CURVATURE": self.Status.LINEAR_NON_POSITIVE_CURVATURE,
            "NEAR_ZERO_CURVATURE": self.Status.LINEAR_NON_POSITIVE_CURVATURE,
            "NON_POSITIVE_PRECONDITIONED_RESIDUAL": self.Status.LINEAR_PRECONDITIONER_NOT_SPD,
            "MAX_ITERATIONS": self.Status.LINEAR_MAX_ITERATIONS,
            "GLOBAL_TRIPLET_OVERFLOW": self.Status.CONTACT_OVERFLOW,
            "CONTACT_FACTOR_OVERFLOW": self.Status.CONTACT_OVERFLOW,
        }
        if status.name in ("STALE_GENERATION", "INVALID_ARGUMENT", "PRECONDITIONER_NOT_FACTORED"):
            raise ValueError(f"Invalid linear workspace contract: {status.name}")
        raise _StepFailure(mapped.get(status.name, self.Status.NONFINITE), status.name)

    @property
    def use_cuda_graph(self) -> bool:
        """Return the immutable experimental PCG and stable-segment capture option."""
        return self._use_cuda_graph

    @property
    def pcg_mode(self) -> PCGMode:
        """Return the immutable experimental PCG observation policy."""
        return self._pcg_mode

    @property
    def preconditioner_config(self) -> dict:
        """The particle block preconditioner, as ``{"method": ..., **parameters}`` (a copy)."""
        return self._options.preconditioner.as_dict()
