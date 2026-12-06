# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Complete monolithic q+x solver with transactional state and force publication."""

import math
import os
import tempfile
import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import warp as wp

from ...sim import JointType, Model, StateFlags
from ..solver import SolverBase
from . import convergence, iteration_device, state_checks, world_admission
from . import coupled_kernels as kernels
from .actors import ActorTable, articulation_view
from .articulation import ArticulationObjective, _TreeKinematics
from .cable_contact import _CableContact
from .cable_gauge import CableGauges
from .cable_operator import CableOperator
from .cable_system import CableBlock
from .cloth_contact_point_cloud import _PointCloudContact
from .cloth_system import ClothBlock
from .config import GLOBALIZATION, MonolithicConfig
from .contact_forces import MonolithicContactForces
from .contact_pipeline import _PooledContactObjective, _SpatialContactObjective
from .contact_pipeline import _SpatialContactObjective as ContactObjective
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
from .pcg_common import row_worlds
from .problem import STEP_CLASSES, _MonolithicProblem
from .producers import build_producers
from .rigid import RigidObjective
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
from .step_control import COUNTERS, _StepControl
from .tet_assembly import (
    build_tet_triplet_pattern,
    create_tet_assembly_workspace,
)
from .tet_common import tet_particle_radius
from .tet_contact import TARGET_VERTICES as TET_TARGET_VERTICES
from .tet_contact import _TetContact
from .tet_precision import TetObjective


def _diagnostic_snapshot(array):
    """Own a read-only host copy, including when CPU numpy() aliases solver storage."""
    value = array.numpy().copy()
    value.setflags(write=False)
    return value


class _AbsentTet:
    """Stand in for a scene without a tet: no rows or energy, and an undeformed det F."""

    def __init__(self, model, dtype, world_count=1):
        device = model.device
        self.ids = wp.zeros(0, dtype=int, device=device)
        self.mapping = wp.full(model.particle_count, -1, dtype=int, device=device)
        self.residual = wp.zeros(0, dtype=wp.vec3d if dtype == wp.float64 else wp.vec3, device=device)
        self.absolute = wp.zeros_like(self.residual)
        self.parts = wp.zeros(0, dtype=dtype, device=device)
        # One entry per world.
        self.min_det_f = wp.ones(world_count, dtype=dtype, device=device)
        self.flags = wp.zeros(world_count, dtype=int, device=device)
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

    Experimental ``cable_contact`` enables frictionless cable self and inter-cable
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

    Experimental ``alignment_policy="frozen"`` retains each sample's physical
    step-start orientation weight through Newton and candidate refreshes.
    ``alignment_smoothing`` is its dimensionless C2 transition width (zero is
    binary); ``box_smoothing`` is the six-plane LogSumExp length in meters.
    Positive smoothing widths require this policy. These constructor options
    are runtime solver settings, not USD attributes. They change model and
    checkpoint identity; geometry bias and step-lag error need separate task
    qualification and are not solver convergence allowances.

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
        contact_factor_capacity=None,
        contact_candidate_capacity=None,
        publish_policy="strict",
        smooth_sdf=None,
        alignment_policy="guard",
        box_smoothing=0.0,
        alignment_smoothing=0.0,
        joint_terms=None,
        newton_max_iterations=10,
        line_search_max_iterations=8,
        linear_max_iterations=200,
        linear_tolerance=1e-4,
        pcg_mode=PCGMode.DIAGNOSTIC,
        use_cuda_graph=False,
        precision=Precision.FP64,
        cloth_inputs=(),
        cloth_contact=None,
        cable_inputs=(),
        cable_contact=None,
        self_collision=None,
        tet_contact=None,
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
            use_cuda_graph=use_cuda_graph,
            precision=precision,
        )
        self._options = options
        if use_cuda_graph and not model.device.is_cuda:
            raise ValueError("use_cuda_graph requires CUDA production PCG and a bool")
        cloth_inputs, cable_inputs = tuple(cloth_inputs), tuple(cable_inputs)
        # Several worlds: what they do not support is named first, all of it at once.
        world_admission.refuse_unsupported(
            model,
            **{
                "cloth actors (cloth_inputs)": bool(cloth_inputs),
                "cable actors (cable_inputs)": bool(cable_inputs),
                "cloth_contact": cloth_contact is not None,
                "cable_contact": cable_contact is not None,
                "self_collision": self_collision is not None,
                "tet_contact": tet_contact is not None,
            },
        )
        self._materials = _MaterialInputs(model, cloth_inputs, cable_inputs) if cloth_inputs or cable_inputs else None
        self._actors = ActorTable.from_model(model, materials=self._materials)
        layout = MonolithicLinearLayout.from_actors(self._actors)
        self._layout = layout
        # Where each world holds its tet rows (tet_rows.py); one block for one world.
        self._x_step = wp.vec2i(*layout.tet_row_step())
        self._articulation_actors = tuple(actor for actor in self._actors.actors if actor.kind == "articulation")
        self._articulation_actor = articulation_view(self._articulation_actors)
        # Every tet actor (one per connected tet body, contiguous rows in k order) shares one tet objective.
        tet_actor = self._actors.tet_actor()
        self._precision = options.precision
        self._dtype = wp.float64 if self._precision == self.Precision.FP64 else wp.float32
        self._numpy_dtype = np.float64 if self._precision == self.Precision.FP64 else np.float32
        self._rigid = RigidObjective(model, self._actors, dtype=self._dtype)
        if smooth_sdf is not None:
            smooth_sdf = smooth_sdf.for_precision(self._dtype)
        self._coupled_publish_policy = publish_policy
        self._stopped_failure = None
        material_model, mass_mode = options.material_model.value, options.mass_mode.value
        self._pcg_mode = options.pcg_mode
        if tet_actor is None and tet_rest_density is not None:
            raise ValueError("tet_rest_density requires a tet with consistent mass")
        tet_radius = tet_particle_radius(model, self._actors)
        if joint_terms is None:
            joint_terms = self.JointTerms()
        if not isinstance(joint_terms, self.JointTerms):
            raise ValueError("joint_terms must be SolverMonolithic.JointTerms")
        # An empty kinematics view owns no Model bodies/joints and adds no actor.
        view = self._articulation_actor
        options = {name: getattr(joint_terms, name) for name in joint_terms.__dataclass_fields__}
        self._joint_terms = JointParameters(model, actor=view, **options)
        for name in ("joint_target_ke", "joint_target_kd", "joint_limit_ke", "joint_limit_kd", "joint_friction"):
            if name not in self._joint_terms.allowed_properties and np.any(
                getattr(model, name).numpy()[list(view.dof_indices)] != 0
            ):
                raise ValueError(f"Disabled joint term has nonzero parameters: {name}")
        parameters = self._joint_terms.params.numpy()
        device = model.device

        # Physical term owners, in producer order.
        self._has_tet = tet_actor is not None
        worlds = self._actors.world_count
        tet_world = None
        if self._has_tet and worlds > 1:
            # Every tet element lies in one world (the tet objective checks it against all four nodes).
            first = model.tet_indices.numpy().reshape(-1, 4)[:, 0]
            tet_world = model.particle_world.numpy()[first].astype(np.int32)
        self._tet = (
            TetObjective(
                model,
                material_model=material_model,
                mass_mode=mass_mode,
                density=tet_rest_density,
                dtype=self._dtype,
                actor=tet_actor,
                allow_cloth=bool(self._materials is not None and self._materials.cloth),
                tet_world=tet_world,
                world_count=worlds,
                element_tet=self._actors.element_tet if self._actors.tet_count > 1 else None,
            )
            if self._has_tet
            else _AbsentTet(model, self._dtype, worlds)
        )
        self._particle_mapping = self._tet.mapping
        self._dynamic_ids_host = self._tet.ids.numpy().copy()
        self._cloths, self._cables = [], []
        for actor in self._actors.actors:
            if actor.kind == "cloth":
                obj = self._materials.cloth[actor.source_index]
                self._cloths.append(ClothBlock(obj, actor, dtype=self._dtype, device=device))
            elif actor.kind == "cable":
                obj = self._materials.cable[actor.source_index]
                phi_offset = sum(len(c["ref_twist"]) for c in self._materials.cable[: actor.source_index])
                self._cables.append(CableBlock(obj, actor, dtype=self._dtype, device=device, phi_offset=phi_offset))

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
        if self._has_tet:
            pattern = build_tet_triplet_pattern(
                model.tet_indices.numpy(),
                self._tet.mapping.numpy(),
                x_dof_start=layout.x_scalar_offset,
                particle_rows=layout.particle_rows(),
            )
            global_rows.append(pattern.global_rows)
            global_columns.append(pattern.global_columns)
            internal_rows, internal_columns = pattern.ax_rows, pattern.ax_columns
            self._tet_assembly = create_tet_assembly_workspace(
                pattern,
                tet_count=model.tet_count,
                device=device,
                physics=self._tet.physics,
                dtype=self._dtype,
                tet_world=tet_world,
                world_count=worlds,
            )
        self._rigid_triplet_offset = sum(len(rows) for rows in global_rows)
        global_rows.append(np.repeat(self._rigid.rows_numpy, 6, axis=1).ravel())
        global_columns.append(np.tile(self._rigid.rows_numpy, (1, 6)).ravel())
        offset = sum(len(rows) for rows in global_rows)
        for block in self._cloths + self._cables:
            block.triplet_offset = offset
            offset += len(block.triplet_rows)
            global_rows.append(block.triplet_rows)
            global_columns.append(block.triplet_columns)
        global_rows = np.concatenate(global_rows).astype(np.int32)
        global_columns = np.concatenate(global_columns).astype(np.int32)

        self._self_collision = SelfCollision(model, self._actors, self_collision, normal_smoothing=normal_smoothing)
        # Spatial contact over every Model-selected pair; it owns no rows.
        mapping = np.full(model.particle_count, -1, dtype=np.int32)
        dynamic = model.particle_inv_mass.numpy() > 0
        mapping[dynamic] = np.arange(np.count_nonzero(dynamic))
        self._contact = ContactObjective(
            model,
            mapping,
            q_dof_count=layout.q_dof_count,
            layout=layout,
            articulation_actor=self._articulation_actor,
            actors=self._actors,
            base_triplet_count=len(global_rows),
            normal_stiffness=contact_stiffness,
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
            _self_pairs=self._self_collision.pairs,
            _self_box_spacing=self._self_collision.box_spacing,
            # The capacities given are those of one world: the objective and its pool give every world that share.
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
            )
        )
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
        policy = convergence.ConvergencePolicy()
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
        self._floating = FloatingRoots(self._kinematics, model, implicit_pd=self._joint_terms.implicit_pd)
        self._self_collision.bind(self._articulation_actors)
        self._self_collision.check()
        self._states = self._make_states()
        self._states.worlds.declare(
            "row", layout.scalar_dof_count, row_worlds(layout) if layout.world_count > 1 else None
        )
        self._objective = ArticulationObjective(self._kinematics, parameters)
        self._joint_parameters_host = parameters.astype(self._numpy_dtype)
        worlds = self._states.worlds
        self._joint_terms.bind_worlds(worlds)
        # Per world: nonfinite joint_f, joint_target_q, joint_target_qd; invalid forces.
        self._input_status = wp.zeros((worlds.count, 4), dtype=int, device=device)
        # The world of every joint target: targets follow the coordinates, or the DOFs in the legacy layout.
        targets = model.joint_target_q.size if model.joint_count else model.joint_dof_count
        if targets not in (model.joint_coord_count, model.joint_dof_count):
            raise ValueError(
                f"Joint targets ({targets}) follow neither the joint coordinates ({model.joint_coord_count}) "
                f"nor the joint DOFs ({model.joint_dof_count})"
            )
        self._target_world = worlds.world("joint_coord" if targets == model.joint_coord_count else "joint_dof")
        self._input_packet = state_checks.FlagPacket(device)
        self._publication_packet = state_checks.FlagPacket(device)
        # The largest force generation of the step's states (int32 for the input packet) and whether it
        # exceeded that: staged with the step's input read.
        self._generation_flags = wp.zeros(2, dtype=int, device=device)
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
        self._step_generation = self._assembly_sequence = 0
        self._last_stats = self.Stats(self.Status.NOT_RUN)

        self._linear = MonolithicLinearWorkspace(
            layout,
            MonolithicLinearCapacities(
                len(global_rows)
                + self._contact.triplet_capacity
                + (0 if self._cloth_contact is None else self._cloth_contact.pool.triplet_capacity)
                + (0 if self._cable_contact is None else self._cable_contact.pool.triplet_capacity)
                + (0 if self._tet_contact is None else self._tet_contact.pool.triplet_capacity),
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
            material_operator=CableOperator(self._cables, layout.scalar_dof_count, dtype=self._dtype, device=device)
            if self._cables
            else None,
            # Preconditioner (c): with cable contact the band factor keeps only template slots.
            cable_contact=self._cable_contact is not None,
            dtype=self._dtype,
        )
        self._linear._set_fixed_triplet_pattern(
            global_rows=global_rows,
            global_columns=global_columns,
            internal_rows=internal_rows,
            internal_columns=internal_columns,
        )
        self._linear._enable_fixed_bsr_storage()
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
        # Never written: the source of a zero direction for the rows of worlds that restart a step.
        self._zero_rows = wp.zeros(n, dtype=self._dtype, device=device)
        self._post_lambda = wp.zeros(1, dtype=self._dtype, device=device)
        # The native objective owns the tet residual; assembly writes its copy to scratch.
        self._tet_assembly_residual = wp.zeros(layout.dynamic_particle_count, dtype=self._states.vector, device=device)
        self._frozen_force = wp.zeros(model.particle_count, dtype=wp.vec3, device=device)
        self._frozen_gravity = wp.zeros_like(model.gravity)
        theta_count = 0 if self._materials is None else self._materials.theta_count
        self._cable_target_x = wp.array(model.particle_q.numpy(), dtype=self._states.vector, device=device)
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
        self._material_control_status = wp.zeros(4, dtype=int, device=device)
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
        dof_types = k.types.numpy()[k.dof_joint.numpy()]
        # Floating-root rows 3-5 are rotations, like revolute rows.
        root_rotation = (dof_types == int(JointType.FREE)) & (
            np.arange(k.count) - k.starts.numpy()[k.dof_joint.numpy()] >= 3
        )
        units = np.where(
            (dof_types == int(JointType.REVOLUTE)) | root_rotation, convergence.Unit.TORQUE, convergence.Unit.FORCE
        )
        self._criterion = convergence.Criterion(
            convergence.row_groups(layout, units),
            self._config.convergence,
            dtype=self._dtype,
            device=device,
            row_world=self._states.worlds.world("row").numpy(),
            world_count=self._states.worlds.count,
        )
        iteration_device.initialize(self)
        self._gauges = CableGauges(self)
        self._control = _StepControl(self._states.worlds.count, tuple(self.Status), device=device)
        # Per world: a contact force of the candidate is not finite (joint, particle, body), and whether the
        # world is selected by a publication or a rollback.
        self._force_worlds = wp.zeros((self._states.worlds.count, 3), dtype=int, device=device)
        self._publish_mask = wp.zeros(self._states.worlds.count, dtype=int, device=device)
        self._publish_plan = self._parked = self._home_world = None
        self._restart_plans = {}
        self._problem = _MonolithicProblem(self)

    def create_control(self):
        """Create experimental cable position [m], angle [rad] and torque [N m] controls.

        Position/angle targets apply only to their fixed vertices/edges; torque
        is supported only on physically free edges. The ordinary Model joint controls are retained.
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
        return control

    def _snapshot_material_control(self, control):
        namespace = getattr(control, "_monolithic_cable", None)
        targets = {
            "target_theta": self._cable_target_theta,
            "torque": self._cable_torque,
            "target_position": self._cable_target_x,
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
            max(self._cable_torque.size, self._cable_target_x.size),
            [
                sources["target_theta"],
                sources["torque"],
                sources["target_position"],
                self._cable_fixed_theta,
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
        return _TreeKinematics(model, actors=self._articulation_actors, extra_config=fields, dtype=self._dtype)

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
        except Exception:
            state.assign(backup)
            raise

    def get_contact_forces(self, state):
        """Return an independent, read-only snapshot of this state's final contact forces."""
        history = self._states.validate(state)
        torque = getattr(history, "contact_cable_torque", None)
        return MonolithicContactForces(
            history.contact_particle_force.numpy(),
            history.contact_body_force.numpy(),
            history.contact_joint_force.numpy(),
            # One entry per world: the forces are valid when every world's are, as of the oldest publication.
            bool(history.force_valid.numpy().all()),
            int(history.force_generation.numpy().min()),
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

    def reset(self, state, world_mask=None, flags=None, *, dt=None):
        """Reinitialize the integration history of the selected worlds at their current coordinates.

        Write the coordinates and rates of the worlds to reset into ``state``
        first. Each selected world is then reset as :meth:`reset_state` resets
        a state: its discrete velocities and native poses are rebuilt from its
        coordinates, its bound snapshots taken, and its published contact
        forces, their validity and generation cleared. No byte of any other
        world is written.

        Args:
            state: State of this solver, modified in place.
            world_mask: Boolean mask of shape ``(world_count + 1,)`` selecting
                the worlds to reset, or ``None`` for every world. The final
                entry selects the entities of no world (world ``-1``). Beside
                worlds the solver keeps no history for them and ignores it;
                a Model whose bodies and particles are all in no world is the
                solver's one world, which that entry then selects.
            flags: ``None`` or :attr:`newton.StateFlags.ALL`. The history
                cannot be reset in part.
            dt: Time step [s] of the rebuilt history. Defaults to the step the
                state records for the selected worlds, which must agree.

        Raises:
            ValueError: If ``flags`` selects a part of the state, the selected
                worlds record different steps and ``dt`` is not given, or a
                selected world's coordinates or rates cannot start a history;
                the message names every such world and ``state`` is unchanged.
        """
        mask = self._normalize_reset_world_mask(world_mask)
        if flags is not None and int(flags) != int(StateFlags.ALL):
            raise ValueError("SolverMonolithic resets a world's whole history: flags must be None or StateFlags.ALL")
        count = self._states.worlds.count
        if mask is None:
            selected = [True] * count
        elif count > 1:
            selected = [bool(value) for value in mask.numpy()[:count]]
        else:
            # One world: the world its bodies and particles are in, which may be no world (-1, the final entry).
            # The actor table admits one world only when they all share it.
            if self._home_world is None:
                worlds = np.r_[self.model.body_world.numpy(), self.model.particle_world.numpy()]
                self._home_world = int(worlds[0]) if worlds.size else -1
            selected = [bool(mask.numpy()[self._home_world])]
        if not any(selected):
            return
        if dt is None:
            history = getattr(state, self._states.namespace, None)
            recorded = getattr(history, "last_dt", None)
            if not isinstance(recorded, wp.array) or recorded.shape != (count,):
                raise ValueError("reset needs a state of this solver to take its recorded step from; pass dt")
            steps = recorded.numpy()
            chosen = [world for world in range(count) if selected[world]]
            unusable = [world for world in chosen if not np.isfinite(steps[world]) or steps[world] <= 0]
            if unusable:
                values = [float(steps[world]) for world in unusable]
                raise ValueError(f"The state records no step for the selected worlds {unusable} ({values}); pass dt")
            if len({float(steps[world]) for world in chosen}) != 1:
                values = sorted({float(steps[world]) for world in chosen})
                raise ValueError(f"The selected worlds record different steps {values}; pass dt")
            dt = float(steps[chosen[0]])
        if count == 1:
            self.reset_state(state, dt=dt)
            return
        refused = self._states.reset_worlds(state, selected, dt=dt)
        if refused:
            listed = "; ".join(f"world {world}: {message}" for world, message in sorted(refused.items()))
            raise ValueError(f"Cannot reset {len(refused)} of the selected worlds, no world was reset. {listed}")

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

    @staticmethod
    def _failed_inputs(status):
        """Per input check, whether it failed in any world of the status read back."""
        return status.any(axis=0)

    def _report_inputs(self, input_status, root_flags, targets, world=None):
        """Raise the first failed input check, in the order the checks were made.

        The flags are those read back, of every world or, with ``world``, the
        rows of that world alone. ``targets`` reports the joint terms' targets
        at its place among the checks.
        """
        input_failed = self._failed_inputs(input_status)
        for index, name in enumerate(("joint_f", "joint_target_q", "joint_target_qd")):
            if input_failed[index]:
                raise ValueError(f"Invalid articulation control: {name}")
        targets()
        if self._floating.count:
            self._floating.report_controls(root_flags, world)
        if input_failed[3]:
            raise ValueError("Articulation requires finite forces and zero spatial torque")

    def _park(self, refused):
        """Replace the refused worlds of the solver's own states by the Model's initial state.

        A world refused at the start of the step takes no part in it and
        nothing of it is published, but the kernels that run over every world
        still read it: the candidate query, for one, bounds all worlds
        together and would fail them all on a position that is not finite.
        Parked at the Model's initial state, which is finite and valid, the
        world's coordinates concern no other world. Its frozen forces, taken
        before the park, may still be what was refused; they stay in its rows.
        """
        self._publish_mask.assign(np.array(refused, dtype=np.int32))
        for state in (self._original, self._accepted, self._trial):
            fields = self._states.copy_fields(self._parked, state)
            plan = self._park_plans.get(id(state))
            if plan is None or not plan.matches(fields):
                plan = self._park_plans[id(state)] = self._states.worlds.plan(fields)
            plan.run(self._publish_mask)

    def step(self, state_in, state_out, control, contacts=None, dt=0.0):
        if self._materials is not None:
            self._snapshot_material_control(control)
        self._validate_components()
        self._stopped_failure = None
        self._control.begin_step()
        if contacts is not None or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Articulation step requires no contacts and finite positive dt")
        dt = self._kinematics.timestep(dt)
        # One read brings the outcome of every check made before the step starts: the incoming
        # state, a distinct output state and the inputs. Every check is launched first; failures
        # are then raised in the order the checks were made one after another.
        packet = self._input_packet
        packet.begin()
        report_in = self._states.stage(state_in, packet)
        report_out = deferred = invalid = inputs = generation = None
        if state_out is not state_in:
            try:
                report_out = self._states.stage(state_out, packet)
            except ValueError as error:
                # The structure of the output state; the values of the incoming state come first.
                deferred = error
        if deferred is None:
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
                    invalid = name
                    break
        k, obj, terms = self._kinematics, self._objective, self._joint_terms
        if deferred is None and invalid is None:
            worlds = self._states.worlds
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
                    control.joint_f,
                    control.joint_target_q,
                    control.joint_target_qd,
                    obj.force,
                    obj.joint_force,
                    worlds.world("joint_dof"),
                    self._target_world,
                    worlds.world("body"),
                    self._input_status,
                ],
                device=self.model.device,
            )
            # The controls of the joint terms, the floating roots and the rigid bodies are checked
            # (and the latter two frozen) with the articulation's.
            terms_checked = terms.check_targets(control)
            self._floating.check_controls(control, obj)
            self._rigid.freeze_forces(state_in, control)
            inputs = packet.stage(
                [self._input_status, terms.status, self._floating.control_flags, self._rigid._torque_flag]
            )
            # The step's generation continues from the largest one either state carries; it comes with
            # the step's input read instead of two reads of its own.
            self._generation_flags.zero_()
            wp.launch(
                state_checks.generation_ceiling,
                1,
                [
                    state_in._monolithic_coupled.force_generation,
                    state_out._monolithic_coupled.force_generation,
                    self._generation_flags,
                ],
                device=self.model.device,
            )
            generation = packet.stage([self._generation_flags])
        values = packet.read()
        several = self._states.worlds.count > 1
        # With several worlds: the first failed check of each world's state and inputs. Such a world
        # ends the step with that failure and is rolled back; the others go on. One world raises.
        refused = None
        if several:
            refused = report_in(values, by_world=True)
        else:
            report_in(values)
        if deferred is not None:
            raise deferred
        if report_out is not None:
            if several:
                for world, message in enumerate(report_out(values, by_world=True)):
                    refused[world] = refused[world] or message
            else:
                report_out(values)
        if invalid is not None:
            raise ValueError(f"Invalid articulation control: {invalid}")
        input_status, term_status, root_flags, rigid_torque = values[inputs]

        def take_targets():
            if terms_checked:
                terms.gather_targets(control)
            else:
                # Without joint controls this returns; with an invalid array it raises for the array.
                terms.snapshot_targets(control)

        def report_targets(status=term_status):
            if terms_checked:
                terms.report_targets(status)
            take_targets()

        if several:
            for world in range(len(refused)):
                try:
                    self._report_inputs(
                        input_status[world : world + 1],
                        root_flags[world : world + 1],
                        partial(terms.report_targets, term_status[world : world + 1])
                        if terms_checked
                        else (lambda: None),
                        world,
                    )
                except ValueError as error:
                    refused[world] = refused[world] or str(error)
            take_targets()
            # One value for the batch: it enters diagnostics only.
            self._floating.has_torque = bool(root_flags[:, 1].any()) if self._floating.count else False
        else:
            self._report_inputs(input_status, root_flags, report_targets)
        if not several:
            self._rigid.prepare(state_in, control, dt, torque=rigid_torque)
        if self._original is None:
            # The incoming state was checked above; with several worlds a world of it may have been refused.
            copy = self._states._copy_unchecked if several else self._states.copy
            if several:
                # Where a refused world is parked (see ``_park``): made once, before the solver's own states,
                # so that a failure here leaves the solver as it was.
                try:
                    parked = self._states.create(dt=dt)
                except ValueError as error:
                    raise ValueError(
                        f"A solver of several worlds parks refused worlds at the Model's initial state, which "
                        f"is not a valid solver state at dt = {dt}: {error}"
                    ) from error
                self._parked, self._park_plans = parked, {}
            self._original = copy(state_in)
            self._accepted = copy(state_in)
            self._trial = copy(state_in)
            # Acceptance copies the trial into the accepted state, so each state keeps its increments.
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
        source = state_in
        if several:
            # The step starts from the solver's own copy, in which a refused world is parked.
            if any(message is not None for message in refused):
                self._park([message is not None for message in refused])
            source = self._original
            self._rigid.prepare(source, control, dt, torque=rigid_torque)
        self._prepare_step(source, state_out, dt, generation=None if generation is None else values[generation][0])
        self._step_generation += 1
        self._metrics = {
            "matrix_assembly_count": 0,
            "regularization_retries": 0,
            "predictor_fallbacks": 0,
            "linear_iterations": 0,
            "linear_scheduled_slots": 0,
            "line_search_iterations": 0,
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
        if several:
            for world, message in enumerate(refused):
                if message is not None:
                    self._control.conclude(world, self.Status.NONFINITE, message, "input")
            outside = [not inside for inside in self._problem.domain_worlds(self._accepted, self._accepted)]
        else:
            outside = [not self._domain(self._accepted)]
        if any(outside):
            # Each world whose inertial prediction leaves a local chart starts from its step start.
            self._restart_from_step_start("domain", "Inertial prediction left the local domain", outside)
        failure = None
        status = self.Status.NONFINITE
        published = False
        # Not named ``control``: that is the step's control input.
        record = self._control
        publishing = concluded = False
        # With several worlds: what became of each, ``(status, message, phase, published)``.
        outcome = None
        try:
            status = self._iterate_articulation(dt)
            if record.world_count > 1 and not record.failed:
                # Every world is published or rolled back by its own conclusion.
                publishing = True
                outcome = self._publish_worlds(state_out, dt)
                status, failure = self._batch_summary(outcome)
                published = all(world[3] for world in outcome)
                # The step's counters are the sums over the worlds; its scalars stay those of the batch.
                tally = record.tally
                for name in COUNTERS:
                    if name in self._metrics or tally[name].any():
                        self._metrics[name] = int(tally[name].sum())
                if not np.isnan(tally["min_det_f"]).all():
                    self._metrics["min_det_f"] = float(np.nanmin(tally["min_det_f"]))
            elif not record.failed and self._can_publish(status) and self._validate_final(dt, status):
                publishing = True
                # The candidate's inertia, the contact forces it publishes and the checks of the state
                # it publishes are read once, in the order one world reports them.
                packet = self._publication_packet
                packet.begin()
                inertia = None
                if k.count:
                    k.check_inertia()
                    inertia = packet.stage([k.inertia_flags])
                forces = self._finish_candidate(self._accepted, dt, packet=packet)
                self._states.bind(self._accepted, dt=dt)
                # The roots' saturation bits of the final evaluation come with the validation's read.
                saturation = []
                extra = [(self._floating.saturation, saturation.append)] if self._floating.count else ()
                report = self._states.stage(self._accepted, packet)
                group = packet.stage([array for array, _ in extra])
                values = packet.read()
                if inertia is not None:
                    try:
                        k.report_inertia(values[inertia][0])
                    except ValueError as error:
                        raise _StepFailure(self.Status.NONFINITE, str(error)) from error
                if values[forces][0].any():
                    raise _StepFailure(self.Status.NONFINITE, "Final contact force is nonfinite")
                self._candidate_diagnostics()
                report(values)
                for (_, handler), value in zip(extra, values[group], strict=True):
                    handler(value)
                state_out.assign(self._accepted)
                self._metrics.update(self._joint_force_metrics(state_out))
                self._publish_diagnostics(saturation[0] if saturation else None)
                if saturation:
                    record.tally["root_saturation"][:] = self._floating.world_saturation(saturation[0])
                published = True
            if record.failed:
                # A failure the loop recorded concludes the step as the same failure raised did.
                status, failure = record.status, record.message
            concluded = True
        except _StepFailure as error:
            # Publication and injected failures still arrive as exceptions; a failure the loop
            # recorded before stands.
            record.fail(error.status, str(error), "publish" if publishing else "exception")
            status, failure = record.status, record.message
            concluded = True
        except Exception as error:
            status, failure = self.Status.NONFINITE, str(error)
            raise
        finally:
            try:
                if not published:
                    if outcome is None:
                        self._restore(state_out)
                    for key in ("actor_contact_pairs", "floating_root_saturation", "self_collision"):
                        self._variational.pop(key, None)
                if isinstance(self._variational.get("residual"), wp.array):
                    self._variational["residual"] = _diagnostic_snapshot(self._variational["residual"])
                if cable_preconditioner is not None:
                    # Largest preconditioner-only shift of any cable factor in this step (one read per step).
                    self._variational["cable_used_shift_max"] = float(cable_preconditioner.step_shift_max.numpy()[0])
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
                    self._variational["contact_spatial"] = self._contact.spatial_diagnostics()
                self._last_stats = self.Stats(
                    status=status,
                    failure_reason=failure,
                    converged=status == self.Status.SUCCESS and published,
                    rolled_back=not published,
                    step_generation=self._step_generation,
                    preconditioner_kind="actor_block",
                    q_block_count=k.tree_count,
                    variational=MappingProxyType(self._variational.copy()),
                    **self._metrics,
                )
                # The record is written only for a step that concluded: while an exception propagates
                # (any kind, an interrupt included) it keeps the previous step's entry and generation.
                if concluded:
                    if outcome is None and record.world_count > 1:
                        # The batch failed as a whole: no world is published. A world that had failed on
                        # its own before keeps that failure; every other takes the batch's.
                        phase = record.phase if record.failed else "exception"
                        outcome = [
                            (*world, False)
                            if world is not None and world[1] is not None
                            else (status, failure, phase, False)
                            for world in record.worlds
                        ]
                    record.publish(
                        self._last_stats,
                        published,
                        None if outcome is None else [(world[0], world[2], world[3]) for world in outcome],
                    )
            finally:
                # Nothing stays pending between steps, so entries called outside a step see only
                # their own failure.
                record.end_step()
        stats = self._last_stats
        stopped = not stats.converged and not stats.rolled_back
        detail = dict(stats.variational)
        if outcome is not None:
            # The summary above names the batch; each world's own conclusion and whether it was published.
            detail["worlds"] = tuple(
                {"status": world[0].value, "failure": world[1], "phase": world[2], "published": world[3]}
                for world in outcome
            )
            statuses = [world[0].value for world in outcome]
            detail["world_status_counts"] = {name: statuses.count(name) for name in sorted(set(statuses))}
            if any(restart is not None for restart in self._control.restarts):
                # What ``predictor_fallback`` holds for one world, for each world that restarted (else None).
                detail["predictor_fallback_worlds"] = tuple(
                    None if restart is None else {"trigger": restart[0], "reason": restart[1]}
                    for restart in self._control.restarts
                )
        detail.update(
            publication_status="STOPPED_ACCEPTED" if stopped else "CONVERGED" if stats.converged else "HARD_FAILURE",
            publish_policy=self._coupled_publish_policy,
            alignment_policy=self._contact.alignment_policy,
            energy_acceptance="variational" if self._conservative_energy() else "heuristic",
            # Trial records are kept for one world; several worlds count their accepted trials in the control.
            accepted_count=(
                sum(bool(t.get("accepted")) for t in detail["trials"])
                if outcome is None
                else sum(self._control.accepted)
            ),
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
        self._last_stats = replace(
            stats,
            variational=MappingProxyType(detail),
            failure_reason=(self._stopped_failure or stats.status.value) if stopped else stats.failure_reason,
        )
        return state_out

    def _restart_from_step_start(self, trigger, reason, worlds=None):
        """Start the step's Newton iteration from the step start x_n instead of the inertial prediction.

        ``trigger`` is ``"domain"`` (the prediction left the local domain) or ``"contact_geometry"`` (the
        shape-contact geometry check rejected its first evaluation). The restart point is each owner's own
        zero step from the step start: a candidate along a zero direction with alpha 0, accepted. Free
        coordinates return to x_n with zero increments (identity rotation increments) and zero rates;
        prescribed coordinates (fixed cable vertices and angles) stay on their control targets, as in every
        trial and in the prediction, with the rates of that motion. A restarted step that stops without an
        accepted trial is not published (``_can_publish``). At most once per step; the restart is counted and
        its trigger and first failure are recorded.

        With several worlds, ``worlds`` flags the worlds that restart and ``reason`` may give one reason
        per world. Only their elements, step increments and direction rows are written; every other world
        keeps its accepted iterate. A world that has its conclusion already (refused at the step start)
        is put back with the others but its restart is not counted.
        """
        control = self._control
        count = control.world_count
        selected = [True] * count if worlds is None else [bool(flag) for flag in worlds]
        reasons = [reason] * count if isinstance(reason, str) else list(reason)
        if len(selected) != count or len(reasons) != count:
            raise ValueError(f"A restart names {count} worlds")
        for world in range(count):
            if selected[world] and control.restarts[world] is not None:
                raise RuntimeError(
                    f"Step {self._step_generation} already restarted from its start; {trigger}: {reasons[world]}"
                )
        mask = np.array(selected, dtype=np.int32)
        self._publish_mask.assign(mask)
        for state in (self._accepted, self._trial):
            fields = self._states.copy_fields(self._original, state)
            fields.extend(
                (f"step.{index}", source, target, element_class)
                for index, (source, target, element_class) in enumerate(
                    zip(self._steps[id(self._original)], self._steps[id(state)], STEP_CLASSES, strict=True)
                )
            )
            if state is self._accepted:
                fields.append(("direction", self._zero_rows, self._delta, "row"))
            plan = self._restart_plans.get(id(state))
            if plan is None or not plan.matches(fields):
                plan = self._restart_plans[id(state)] = self._states.worlds.plan(fields)
            plan.run(self._publish_mask)
        # The zero step of every world is formed (the trial is scratch); the restarting worlds accept it.
        problem = self._problem
        problem.candidate(self._numpy_dtype(0), self._dt)
        problem.accept_mask.assign(mask)
        problem.accept()
        problem.accept_mask.fill_(1)
        running = control.running
        for world in range(count):
            if selected[world] and running[world]:
                control.restart(world, trigger, reasons[world])
        # The step counts the worlds that restarted, whatever becomes of the batch afterwards.
        self._metrics["predictor_fallbacks"] = int(control.tally["predictor_fallbacks"].sum())
        if count == 1:
            self._variational["predictor_fallback"] = {"trigger": trigger, "reason": reasons[0]}

    def _restart_unmoved(self, world=0):
        """Whether the step of a world restarted from its start and has accepted no trial since."""
        return self._control.unmoved(world)

    def _policy_publishes(self, status, accepted=None):
        """Whether the publication policy alone publishes a step that ended with ``status``.

        ``accepted`` is the number of trials a world of several accepted; one world counts its trial records.
        """
        if accepted is None:
            accepted = sum(bool(t.get("accepted")) for t in self._variational["trials"])
        return status == self.Status.SUCCESS or (
            self._coupled_publish_policy in ("last_accepted", "current_iterate")
            and status
            in (
                self.Status.NONLINEAR_MAX_ITERATIONS,
                self.Status.NONLINEAR_STAGNATION,
                self.Status.REGULARIZATION_EXHAUSTED,
            )
            and (self._coupled_publish_policy == "current_iterate" or accepted > 0)
        )

    def _can_publish(self, status):
        # A restarted step that stops without moving from its restart point would publish x_n with the
        # step-start momentum discarded and no force to account for it. A restart point that satisfies every
        # row is a converged step and publishes.
        if status != self.Status.SUCCESS and self._restart_unmoved():
            return False
        return self._policy_publishes(status)

    def _can_publish_world(self, status, accepted, unmoved=False):
        """Whether a world that concluded with ``status`` after ``accepted`` accepted trials may be published.

        ``unmoved`` says that the world restarted from its step start and accepted no trial since: as the
        step of one world, it is then published only if it converged at its restart point.
        """
        if status != self.Status.SUCCESS and unmoved:
            return False
        return self._policy_publishes(status, accepted)

    def _unmoved_restart_failure(self, status, failure, world=0):
        """The failure of a restarted step that stopped without an accepted trial: its own stop status,
        and a reason naming the restart, its first failure and the stop."""
        trigger, reason = self._control.restarts[world]
        return _StepFailure(status, f"Restarted step ({trigger}: {reason}) accepted no trial; {failure}")

    def _batch_status(self, statuses):
        """The status that names a batch: of the first world that failed, else that stopped, else SUCCESS."""
        stopped = (
            self.Status.NONLINEAR_MAX_ITERATIONS,
            self.Status.NONLINEAR_STAGNATION,
            self.Status.REGULARIZATION_EXHAUSTED,
        )
        failed = next((status for status in statuses if status != self.Status.SUCCESS and status not in stopped), None)
        if failed is not None:
            return failed
        return next((status for status in statuses if status != self.Status.SUCCESS), self.Status.SUCCESS)

    def _batch_summary(self, outcome):
        """The status and failure reason that name a batch of worlds: those of its most severe world.

        A failed world comes before one that stopped without converging, and
        that before a converged one; among equals the first world.
        """
        status = self._batch_status([world[0] for world in outcome])
        first = next(world for world in outcome if world[0] == status)
        return status, first[1]

    def _publish_worlds(self, state_out, dt):
        """Publish every world that may be published and roll the others back; return what became of each.

        A world is a candidate when the publish policy admits its conclusion.
        The candidates are checked as the single candidate of one world is:
        re-evaluated and assessed, their inertia and contact forces checked,
        bound and validated. A candidate that fails a check is rolled back
        with that failure; the others are not affected. Published worlds are
        copied to ``state_out``; the others keep what ``state_out`` held
        before the step.

        Returns one ``(status, message, phase, published)`` per world.
        """
        control, problem, k = self._control, self._problem, self._kinematics
        count = control.world_count
        final = list(control.worlds)
        candidates = [
            self._can_publish_world(final[world][0], control.accepted[world], control.unmoved(world))
            for world in range(count)
        ]
        for world in range(count):
            status, message, phase = final[world]
            if (
                not candidates[world]
                and control.unmoved(world)
                and self._policy_publishes(status, control.accepted[world])
            ):
                # Only the restart withholds this stop's publication: the world's failure names it, as the
                # failure of one world does (a stop without a message is one returned at the iteration budget).
                failure = message if message is not None else f"stopped with {status.value}"
                final[world] = (
                    status,
                    str(self._unmoved_restart_failure(status, failure, world)),
                    phase if message is not None else "iterate",
                )

        def reject(world, status, message, phase):
            if candidates[world]:
                candidates[world] = False
                final[world] = (status, message, phase)

        def reject_failures(failures, phase):
            for world, failure in enumerate(failures):
                if failure is not None:
                    reject(world, failure[0], failure[1], phase)

        nonfinite = self.Status.NONFINITE
        if any(candidates):
            energies, residual, failures = problem.evaluate_accepted_worlds(dt, candidates)
            control.note("inverted_tet", candidates, problem.inverted_tet)
            problem.note_contacts(candidates)
            reject_failures(failures, "evaluate")
            control.note("min_det_f", candidates, problem.min_det_f)
        if any(candidates):
            scale, failures = problem.linearize_worlds(self._metrics["nonlinear_iterations"])
            reject_failures(failures, "assemble")
            control.count("matrix_assembly_count", candidates)
        if any(candidates):
            assessment = measure(self, residual, self._reference_residual, scale)
            problem.record_residual(energies[0], residual)
            inside = problem.domain_worlds(self._accepted, self._accepted)
            for world in range(count):
                if candidates[world] and assessment.conclusions[world] != iteration_device.NONFINITE:
                    control.tally["convergence_ratio"][world] = problem.world_ratios[world]
                if assessment.conclusions[world] == iteration_device.NONFINITE:
                    # As the assessment of one world raises before the gates below.
                    reject(world, nonfinite, "Nonfinite convergence summary", "assess")
                elif not np.isfinite(energies[world]):
                    reject(world, nonfinite, "Final coupled candidate contains nonfinite E/r/scale", "final")
                elif not inside[world]:
                    reject(world, nonfinite, "Final coupled candidate left the local domain", "final")
                elif (
                    final[world][0] == self.Status.SUCCESS
                    and assessment.conclusions[world] != iteration_device.CONVERGED
                ):
                    reject(
                        world,
                        self.Status.NONLINEAR_STAGNATION,
                        "Final coupled candidate failed strict physical gates",
                        "final",
                    )
        packet = self._publication_packet
        packet.begin()
        inertia = forces = report = group = failures = extra = saturation = None
        if any(candidates):
            if k.count:
                # A PD-stabilized B cannot certify the candidate's physical inertia.
                k.check_inertia()
                inertia = packet.stage([k.inertia_flags])
            failures = [None] * count
            forces = self._finish_candidate(self._accepted, dt, failures=failures, packet=packet)
            self._states.bind(self._accepted, dt=dt)
            # The roots' saturation bits of the final evaluation come with the validation's read.
            saturation = []
            extra = [(self._floating.saturation, saturation.append)] if self._floating.count else ()
            report = self._states.stage(self._accepted, packet)
            group = packet.stage([array for array, _ in extra])
        values = packet.read()
        # The checks report in the order one world makes them: the candidate's inertia, the contact forces
        # it published, then the state itself.
        if inertia is not None:
            for world, flag in enumerate(values[inertia][0]):
                if flag:
                    reject(
                        world, nonfinite, "Articulation inertia must be positive definite on every free DOF", "publish"
                    )
        if forces is not None:
            for world, flags in enumerate(values[forces][0]):
                if flags.any():
                    failures[world] = (self.Status.NONFINITE, "Final contact force is nonfinite")
            reject_failures(failures, "publish")
            self._candidate_diagnostics()
        if report is not None:
            for world, message in enumerate(report(values, by_world=True)):
                if message is not None:
                    reject(world, nonfinite, message, "publish")
            for (_, handler), value in zip(extra, values[group], strict=True):
                handler(value)
            if saturation:
                control.note("root_saturation", candidates, self._floating.world_saturation(saturation[0]))
        # Published worlds take the candidate. Nothing of the other worlds is written: they keep what the
        # output state held before the step, which is their rollback.
        if any(candidates):
            fields = self._states.copy_fields(self._accepted, state_out)
            if self._publish_plan is None or not self._publish_plan.matches(fields):
                self._publish_plan = self._states.worlds.plan(fields)
            self._publish_mask.assign(np.array(candidates, dtype=np.int32))
            self._publish_plan.run(self._publish_mask)
        return [(*final[world], candidates[world]) for world in range(count)]

    def _iterate_articulation(self, dt):
        """Run the Newton loop and return its status.

        A failure stays pending in the control record unless the publish policy
        turns it into a stopped conclusion.
        """
        control = self._control
        try:
            status = iterate(self, dt)
        except _StepFailure as error:
            # A leaf that is not laid out by world, or an injected failure; a failure the loop
            # recorded before it stands.
            control.fail(error.status, str(error), "exception")
        if control.failed:
            status = control.status
            # With several worlds the failure is that of every world that had no conclusion yet.
            for world, conclusion in enumerate(control.worlds if control.world_count > 1 else ()):
                if conclusion is None:
                    control.conclude(world, control.status, control.message, control.phase)
            # One world: with the rule of a restarted step. Several publish world by world (``_publish_worlds``).
            if self._can_publish(status) if control.world_count == 1 else self._policy_publishes(status):
                self._stopped_failure = control.stop()
            elif control.world_count == 1 and self._restart_unmoved() and self._policy_publishes(status):
                # Only the restart withholds this stop's publication: the failure names it.
                phase = control.phase
                status, message = control.take()
                control.fail(status, str(self._unmoved_restart_failure(status, message)), phase)
        elif control.world_count == 1 and not self._can_publish(status) and self._policy_publishes(status):
            # A stop returned at the iteration budget without an accepted trial since the restart.
            control.fail(status, str(self._unmoved_restart_failure(status, f"stopped with {status.value}")), "iterate")
        return status

    def _prepare_step(self, state_in, state_out, dt, *, generation=None):
        self._dt = dt
        # One generation per world; the step's counter passes them all. The step's input read brings
        # the largest one either state carries, staged as int32; a state edited beyond that range is
        # refused rather than continued from a wrapped value.
        if generation is None:
            generation = max(
                int(state_in._monolithic_coupled.force_generation.numpy().max()),
                int(state_out._monolithic_coupled.force_generation.numpy().max()),
            )
        elif generation[1]:
            raise ValueError("Force generation exceeds the range staged with the step's checks (int32)")
        else:
            generation = int(generation[0])
        self._step_generation = max(self._step_generation, generation)
        if self._out_backup is None:
            # With several worlds the output state may hold a world that was refused; nothing of such a
            # world is written, so its backup is never used.
            several = self._states.worlds.count > 1
            self._out_backup = (self._states._copy_unchecked if several else self._states.copy)(state_out)
        else:
            self._out_backup.assign(state_out)
        wp.copy(self._frozen_force, state_in.particle_f)
        wp.copy(self._frozen_gravity, self.model.gravity)
        self._problem.predict(state_in)

    def _evaluate(self, state, dt, *, build_tangent=True, device_result=False):
        energy, residual, absolute = self._problem.evaluate(state, dt, build_tangent=build_tangent)
        return energy, residual if device_result else residual.numpy().copy(), absolute

    def _settle_cable_gauges(self):
        self._gauges.qualify(self)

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
            and not self._rigid.has_torque
            and not self._floating.has_torque
            and (self._cloth_contact is None or self._cloth_contact.mu == 0.0)
            # v1 cable and tet contact are frictionless; keep the conditions for when friction is added.
            and (self._cable_contact is None or self._cable_contact.mu == 0.0)
            and (self._tet_contact is None or self._tet_contact.mu == 0.0)
        )

    def _trial_evaluation(self, dt, *, device_result=False):
        """Evaluate the trial outside the Newton loop; a contact overflow raises."""
        result = self._problem.trial_evaluation(dt)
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
            wp.launch(
                kernels.step_displacement, k.count, [k.gather_q(state), obj.qn, obj.step], device=self.model.device
            )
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

    def _assemble(self, iteration, *, device_result=False, failures=None):
        """Assemble the tangent of the current evaluation and scale it; return ``(None, scale)``.

        A failed assembly or scaling raises. With ``failures``, a list with one
        entry per world, each world's failure is stored there as ``(status,
        message)`` instead, and the scale is ``None`` when no world is left.
        """
        k, linear, obj = self._kinematics, self._linear, self._objective
        self._assembly_sequence += 1
        self._generation = MonolithicLinearGeneration(
            self._step_generation,
            iteration,
            self._contact.evaluation_generation,
            self._assembly_sequence,
            history_epoch=self._step_generation,
        )
        assembly = linear.begin_assembly(self._generation)
        self._problem.assemble(assembly, self._dt, failures=failures)
        status = linear.finalize_assembly(generation=self._generation).status
        if failures is None:
            self._require_linear(status)
        elif not self._linear_worlds(failures, linear.assembly_statuses):
            return None, None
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
                self._x_step,
                self._diagonal,
            ],
            device=self.model.device,
        )
        epsilon_d = self._config.epsilon_d
        if self._coordinate_rows:
            status = linear.build_mixed_scaling(
                self._diagonal,
                self._coordinate_scale,
                self._coordinate_mask,
                epsilon_d=epsilon_d,
                generation=self._generation,
            )
        else:
            status = linear.build_scaling(self._diagonal, epsilon_d=epsilon_d, generation=self._generation)
        if failures is None:
            self._require_linear(status)
        elif not self._linear_worlds(failures, linear.world_statuses):
            return None, None
        self._gauges.commit(linear._cable_preconditioner)
        self._metrics["matrix_assembly_count"] += 1
        return None, linear.scale if device_result else linear.scale.numpy().astype(self._numpy_dtype)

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
        operator = self._linear._material_operator

        def posterior():
            # Cable element tangents act on the physical direction outside the assembly.
            self._post_material.zero_()
            self._post_material_magnitude.zero_()
            if operator is not None:
                operator.add_product(
                    self._delta, operator.ones, self._post_material, magnitude=self._post_material_magnitude
                )
            wp.launch(kernels.sparse_posterior, self._post_error.size, buffers, device=self.model.device)

        self._graphs.run(
            "coupled_posterior",
            (
                self._layout.identity,
                self.precision.value,
            ),
            buffers + ([] if operator is None else list(operator.buffers())),
            posterior,
        )
        return self._post_error if device_result else self._post_error.numpy().copy()

    def _project_gauges(self):
        self._gauges.project(self)

    def _validate_final(self, dt, status):
        """Re-evaluate the candidate before publication; ``False`` when it must not be published."""
        control = self._control
        evaluated = self._problem.evaluate_accepted(dt)
        if evaluated is None:
            return False
        energy, residual, _ = evaluated
        scale = self._problem.linearize(self._metrics["nonlinear_iterations"])
        if scale is None:
            return False
        try:
            assessment = measure(self, residual, self._reference_residual, scale)
        except _StepFailure as error:
            control.fail(error.status, str(error), "assess")
            return False
        self._problem.record_residual(energy, residual)
        # Objective/scaling boundaries already check every residual/scale entry on device.
        failure = None
        if not np.isfinite(energy):
            failure = (self.Status.NONFINITE, "Final coupled candidate contains nonfinite E/r/scale")
        elif not self._domain(self._accepted):
            failure = (self.Status.NONFINITE, "Final coupled candidate left the local domain")
        elif not self._can_publish(status) or (status == self.Status.SUCCESS and not assessment.converged):
            failure = (self.Status.NONLINEAR_STAGNATION, "Final coupled candidate failed strict physical gates")
        if failure is not None:
            control.fail(*failure, "final")
            return False
        return True

    def _finish_candidate(self, state, dt, *, failures=None, packet=None):
        """Publish the contact forces of the candidate into its history and check that they are finite.

        A force that is not finite raises. With ``failures``, a list with one
        entry per world, the world of such a force gets ``(status, message)``
        there instead. With ``packet`` the flags are staged in it and returned
        as their group: the caller reads them with the state validation that
        follows. The history's force bookkeeping is written either way, before
        a caller stages that validation.
        """
        history = getattr(state, self._states.namespace)
        arrays = [history.contact_joint_force, history.contact_particle_force, history.contact_body_force]
        torque = getattr(history, "contact_cable_torque", None)
        if torque is not None:
            arrays.append(torque)
        for array in arrays:
            array.zero_()
        self._problem.publish(state)
        if self._cloths or self._cables:
            self._variational["cloth_reactions"] = tuple(_diagnostic_snapshot(c.raw) for c in self._cloths)
            self._variational["cable_reactions"] = tuple(_diagnostic_snapshot(c.raw) for c in self._cables)
        for pair in self._variational.get("actor_contact_pairs", ()):
            pair["force_generation"] = self._step_generation
        flags = None
        if failures is not None:
            # By world: the forces follow the Model's DOFs, particles and bodies.
            worlds = self._states.worlds
            self._force_worlds.zero_()
            for index, (array, element_class) in enumerate(
                zip(arrays, ("joint_dof", "particle", "body"), strict=False)
            ):
                values = state_checks.scalar_view(array)
                if values.size:
                    wp.launch(
                        state_checks.finite_in_world,
                        values.size,
                        [values, values.size // array.shape[0], worlds.world(element_class), self._force_worlds, index],
                        device=self.model.device,
                    )
            if packet is not None:
                flags = packet.stage([self._force_worlds])
            else:
                for world, world_flags in enumerate(self._force_worlds.numpy()):
                    if world_flags.any():
                        failures[world] = (self.Status.NONFINITE, "Final contact force is nonfinite")
        else:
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
            if packet is not None:
                flags = packet.stage([self._force_status])
            elif self._force_status.numpy().any():
                raise _StepFailure(self.Status.NONFINITE, "Final contact force is nonfinite")
        # The published forces are current; a validation staged after this reads that.
        history.force_generation.fill_(self._step_generation)
        history.force_valid.fill_(1)
        return flags

    def _candidate_diagnostics(self):
        """Record the published candidate's contact diagnostics; after the publication's checks."""
        self._variational["contact_model"] = self._contact.contact_model
        self._variational["contact_force_generation"] = self._step_generation
        self._variational["contact_keys"] = self._contact.count

    def _restore(self, state):
        state.assign(self._out_backup)

    def _domain(self, state):
        return self._problem.domain(self._accepted, state)

    def _publish_diagnostics(self, saturation=None):
        """Step diagnostics of the published state, from the final evaluation (no per-iteration reads).

        ``floating_root_saturation``: per floating root, whether the drive's force and torque limits
        clip it, from ``saturation`` (the bits read back with the published state's validation; read
        here when not given). ``self_collision``: the resolved self pairs and the A-self pairs
        carrying force, from ``actor_contact_pairs`` (no device read).
        """
        if self._floating.count:
            self._variational["floating_root_saturation"] = self._floating.saturation_report(saturation)
        if self._self_collision.enabled:
            pairs = self._variational.get("actor_contact_pairs") or ()
            active = sum(
                1 for p in pairs if p.get("kind") == "A-self" and any(any(v) for v in p.get("world_wrench", ()))
            )
            self._variational["self_collision"] = {"pairs": len(self._self_collision.pairs), "active_pairs": active}

    def _joint_force_metrics(self, state):
        """Bind scalar force diagnostics to the successfully published state."""
        p = self._joint_parameters_host
        q, v = self._kinematics.gather_q(state).numpy(), self._kinematics.gather_qd(state).numpy()
        raw = p[:, 0] * (q - self._objective.qt.numpy()) + p[:, 1] * (v - self._objective.vt.numpy())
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
        return {
            "joint_force_generation": self._step_generation,
            "joint_pd_force": tuple(pd.tolist()),
            "joint_limit_force": tuple(limit.tolist()),
            "joint_friction_force": tuple(friction.tolist()),
            "joint_pd_saturated": tuple(((p[:, 0] + p[:, 1] > 0) & (abs(raw) >= p[:, 2])).tolist()),
            "joint_limit_damping_power": tuple(power.tolist()),
            "joint_friction_power": tuple((friction * v).tolist()),
        }

    @property
    def last_stats(self):
        return self._last_stats

    @property
    def world_results(self):
        """The record of the last concluded step, one entry per world, on the solver's device.

        Each entry holds the world's status (an index into :attr:`Status`),
        whether it was published and converged, where a failure arose, and its
        own counters of the step. It is written once when a step concludes;
        a step that raises leaves the previous one. Treat it as read-only.
        """
        return self._control.record

    def read_world_results(self):
        """Return :attr:`world_results` as a NumPy structured array (one blocking read)."""
        return self._control.read()

    def _linear_worlds(self, failures, statuses) -> bool:
        """Store the failed linear status of each world that has no failure yet; return whether a world is left."""
        for world, status in enumerate(statuses):
            if failures[world] is None:
                failures[world] = self._linear_failure(status)
        return not all(failures)

    def _require_linear(self, status: MonolithicLinearStatus) -> None:
        """Raise a failed linear status for callers outside the Newton loop."""
        failure = self._linear_failure(status)
        if failure is not None:
            raise _StepFailure(*failure)

    def _linear_failure(self, status: MonolithicLinearStatus):
        """Map a linear status to ``(Status, reason)``, or ``None`` on success; contract errors raise."""
        if status == MonolithicLinearStatus.SUCCESS:
            return None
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
        return mapped.get(status.name, self.Status.NONFINITE), status.name

    @property
    def use_cuda_graph(self) -> bool:
        """Return the immutable experimental PCG and stable-segment capture option."""
        return self._use_cuda_graph

    @property
    def pcg_mode(self) -> PCGMode:
        """Return the immutable experimental PCG observation policy."""
        return self._pcg_mode
