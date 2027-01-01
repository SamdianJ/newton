# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bound device computation for the composed monolithic nonlinear problem."""

import weakref
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import numpy as np
import warp as wp

from . import iteration_device, state_checks
from .contact import ContactStatus
from .convergence import Unit
from .linear_types import MonolithicPcgConfig
from .producers import ContactProducer, validate_row_partition
from .reductions import SegmentedReduction
from .solver_types import _StepFailure
from .trial_reuse import _TrialReuse

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _energy_terms(
    values: wp.array[Any], absolute: wp.array[Any], supplied_absolute: bool, offset: int, terms: wp.array2d[Any]
):
    i = wp.tid()
    terms[0, offset + i] = values[i]
    magnitude = wp.abs(values[i])
    if supplied_absolute:
        magnitude = absolute[i]
    terms[1, offset + i] = magnitude


@wp.kernel
def _copy_flag(source: wp.array[int], index: int, flags: wp.array[int]):
    flags[index] = source[0]


@wp.kernel
def _outside_physical_bound(
    residual: wp.array[Any],
    magnitude: wp.array[Any],
    physical: wp.array[Any],
    noise: wp.array[Any],
    flags: wp.array[int],
    slot: int,
):
    i = wp.tid()
    # Assembly only adds nonnegative |K_ij| |x_j| terms to this rounding allowance. An allowance that is not finite
    # (NaN included, which wp.max would drop) is outside: the criterion's tolerance is then infinite and never passes.
    allowance = noise[i] * magnitude[i]
    bound = wp.max(physical[i], allowance)
    if not wp.isfinite(allowance) or not wp.isfinite(bound) or wp.abs(residual[i]) > bound:
        wp.atomic_max(flags, slot, 1)


@wp.kernel
def _pack_evaluation(
    flags: wp.array[int], energy: wp.array2d[Any], minimum: wp.array[Any], packet: wp.array[wp.float64]
):
    """The host packet of one evaluation: check flags, reduced energy and absolute energy, min det F (FP64 holds
    every int flag and FP32 value exactly)."""
    i = wp.tid()
    n = flags.shape[0]
    if i < n:
        packet[i] = wp.float64(flags[i])
    elif i < n + 2:
        packet[i] = wp.float64(energy[0, i - n])
    else:
        packet[i] = wp.float64(minimum[i - n - 2])


@wp.kernel
def _pack_trial(
    domain: wp.array[int],
    moved: wp.array[int],
    square_sum: wp.array[Any],
    rows: wp.array2d[Any],
    packet: wp.array[wp.float64],
):
    """The host packet of one trial after its evaluation: domain flag, count of rows that moved by more than their
    rounding, merit square sum, per-group step sums."""
    i = wp.tid()
    if i == 0:
        packet[i] = wp.float64(domain[0])
    elif i == 1:
        packet[i] = wp.float64(moved[0])
    elif i == 2:
        packet[i] = wp.float64(square_sum[0])
    else:
        j = i - 3
        packet[i] = wp.float64(rows[j / rows.shape[1], j % rows.shape[1]])


@dataclass(frozen=True)
class Assessment:
    """Physical row convergence, normalized merit and sufficient linear accuracy."""

    converged: bool
    merit: float
    caps: dict


class _MonolithicProblem:
    """Bind owners, interactions and their required outputs once per solver.

    Producers submit the same kernels on CPU, CUDA and graph replay. Only
    overwrite-only owner work is captured here; interactions retain their
    once-per-evaluation reservation and generation lifecycle.

    The solver owns its problem; the problem refers back to it weakly, so a
    dropped solver frees its device arrays at once rather than at the next
    cyclic garbage collection.
    """

    # Solver arrays checked for finiteness with every evaluation, ahead of the producers' values.
    _SOLVER_FINITE = ("_complete_r", "_complete_a")

    def __init__(self, solver):
        self._solver = weakref.ref(solver)
        self.actors, self.layout = solver._actors, solver._layout
        self.producers = tuple(solver._producers)
        validate_row_partition(self.producers, self.layout.scalar_dof_count)
        names = [producer.name for producer in self.producers]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate nonlinear contribution")
        energy_bindings = set()
        for producer in self.producers:
            for owner, name, _ in producer.energies:
                binding = (id(owner), name)
                if binding in energy_bindings:
                    raise ValueError(f"Duplicate energy contribution: {producer.name}/{name}")
                energy_bindings.add(binding)
            if not producer.energies or tuple(binding[1] for binding in producer.energies) != producer.energy_fields:
                raise ValueError(f"Missing energy contribution: {producer.name}")
            for name in (
                "begin_step",
                "candidate",
                "accept",
                "difference",
                "evaluate",
                "magnitude",
                "coordinates",
                "graph_buffers",
                "assemble",
                "domain",
                "publish",
            ):
                if not callable(getattr(producer, name, None)):
                    raise ValueError(f"Missing nonlinear phase {name}: {producer.name}")
        self._energy_bindings = tuple(binding for producer in self.producers for binding in producer.energies)
        self._check_bindings = tuple(binding for producer in self.producers for binding in producer.checks)
        # The shape-contact geometry check: the one whose failure at the inertial prediction restarts the step.
        self._contact_geometry = next((p.checks[0] for p in self.producers if isinstance(p, ContactProducer)), None)
        self._assembly_bindings = tuple(binding for producer in self.producers for binding in producer.assembly_checks)
        self._finite_bindings = tuple(binding for producer in self.producers for binding in producer.finite_values)
        self._evaluation_copies = {}
        self._bind_evaluation()
        self._energy_shapes = tuple(energy.shape for energy, _ in self.energies)
        # The producers whose phases run; the others only name rows and bindings that one of these covers.
        self._active = tuple(p for p in self.producers if p.launches)
        self.owners = tuple(p for p in self._active if not p.interaction)
        self.interactions = tuple(p for p in self._active if p.interaction)
        count = sum(energy.size for energy, _ in self.energies)
        self.energy_terms = wp.zeros((2, count), dtype=solver._dtype, device=solver.model.device)
        self.energy_reduction = SegmentedReduction(
            count, [np.arange(count)], 2, dtype=solver._dtype, device=solver.model.device
        )
        self._physical_bound = solver._dtype == wp.float32
        self.meets_physical_bound = False
        #: Whether the current evaluation is of a line-search trial that builds its tangents (``_TrialReuse``).
        self.evaluating_trial = False
        # The form of the shells' current element tangents.
        self._projected_shells = False
        #: Whether the next assembly keeps only the positive part of every tet element (``tet_search_tangent``).
        self.projects_tets = True
        self.flags = wp.zeros(1 + len(self.checks) + int(self._physical_bound), dtype=int, device=solver.model.device)
        # Cable-only FP32 CUDA graph scenes add the assembled operator terms to the physical bound, only in the
        # evaluations that ask for the check (these work arrays select that mode).
        self._bound_work = ()
        if (
            solver.model.device.is_cuda
            and solver._graphs.enabled
            and solver._dtype == wp.float32
            and solver._materials is not None
            and solver._materials.cable
            and not solver._materials.cloth
            and not solver._has_tet
            and solver._linear._material_operator is not None
        ):
            self._bound_work = (wp.empty_like(solver._complete_a), wp.empty_like(solver._complete_a))
        self.domain_flags = wp.zeros(1, dtype=int, device=solver.model.device)
        # The physical bound judged after the cable gauges (see ``evaluate``).
        self._gauged_bound = wp.zeros(1, dtype=int, device=solver.model.device)
        # One host read per evaluation and one per trial: the values travel in FP64 packets, through pinned host
        # buffers on CUDA.
        self._evaluation_packet = wp.zeros(
            self.flags.size + 2 + self._min_det_f().size, dtype=wp.float64, device=solver.model.device
        )
        self._trial_packet = wp.zeros(
            3 + solver._group_reduction.result.size, dtype=wp.float64, device=solver.model.device
        )
        # The evaluation packet is read through the solver's checks (``evaluate``).
        pinned = solver.model.device.is_cuda
        self._trial_host = wp.zeros_like(self._trial_packet, device="cpu", pinned=True) if pinned else None
        self.assembly_flags = wp.zeros(len(self._assembly_bindings), dtype=int, device=solver.model.device)
        self._predictors = tuple(sorted(self._active, key=lambda producer: producer.begin_rank))
        self.dt = wp.zeros(1, dtype=solver._dtype, device=solver.model.device)
        self.alpha = wp.zeros_like(self.dt)
        self.inv_dt_sq = wp.zeros_like(self.dt)
        self._dt_value = None
        self._dt_binding = None
        self._owner_bindings = []
        for producer in self.owners:
            for owner in producer.owners:
                names = (field.name for field in fields(owner)) if is_dataclass(owner) else vars(owner)
                for name in names:
                    value = getattr(owner, name)
                    if isinstance(value, wp.array):
                        self._owner_bindings.append((owner, name, self._storage_layout(value)))
        self._state_fields = None
        self._bind_groups()
        self._reuse = _TrialReuse(self) if _TrialReuse.supports(self) else None

    @property
    def solver(self):
        solver = self._solver()
        if solver is None:
            raise RuntimeError("The SolverMonolithic that owns this nonlinear problem no longer exists")
        return solver

    @staticmethod
    def _storage_layout(array):
        return array.shape, array.dtype, array.device

    def _set_timestep(self, dt):
        # The tet inverse uses the supplied host value before native rounding.
        dt = float(dt)
        binding = (self.dt, self.inv_dt_sq)
        for array in (*binding, self.alpha):
            if (
                not isinstance(array, wp.array)
                or array.shape != (1,)
                or array.dtype != self.solver._dtype
                or array.device != self.solver.model.device
                or not array.is_contiguous
            ):
                raise ValueError("Invalid numerical parameter buffer binding")
        if dt == self._dt_value and binding == self._dt_binding:
            return
        native = self.solver._numpy_dtype
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            value = native(dt)
            inverse = native(1.0 / np.float64(dt) ** 2)
            validated_inverse = native((1.0 / np.float64(dt)) ** 2)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("dt must be finite, positive and representable in the solver precision")
        self.dt.fill_(self.solver._dtype(value))
        self.inv_dt_sq.fill_(self.solver._dtype(inverse))
        self._dt_value, self._dt_binding = dt, binding
        self._inverse_valid = bool(np.isfinite(validated_inverse) and validated_inverse > 0)

    def predict(self, state_in):
        solver = self.solver
        self._set_timestep(solver._dt)
        if self._reuse is not None:
            self._reuse.clear()
        for producer in self.interactions:
            producer.begin_step(self.solver, state_in)

        def execute():
            for producer in self._predictors:
                if not producer.interaction:
                    producer.begin_step(solver, state_in)

        solver._graphs.run(
            "problem_predict",
            (),
            [*self._buffers(state_in, solver._accepted), solver._delta],
            execute,
        )

    def publish(self, state):
        solver = self.solver
        self._set_timestep(solver._dt)

        def execute():
            for producer in self.owners:
                producer.publish(solver, state)

        solver._graphs.run("problem_publish", (), self._buffers(state), execute)
        for producer in self.interactions:
            producer.publish(solver, state)

    def assemble(self, assembly, dt, checks=None):
        """Assemble every owner and interaction; the assembly flags are judged with ``checks``
        (``state_checks.Checks``) or after one read."""
        solver = self.solver
        self._set_timestep(dt)
        if solver._has_tet and not self._inverse_valid:
            raise ValueError("dt must be finite, positive and representable in the tet precision")

        def execute():
            for producer in self.owners:
                producer.assemble(solver, assembly, dt)

        buffers = [
            *self._buffers(solver._current_state),
            solver._diagonal,
            solver._tet_assembly_residual,
            solver._linear.q_pair_rows,
            solver._linear.q_pair_columns,
            assembly.aq_actor_dense,
            assembly.global_scalar_triplets.values,
            assembly.ax_internal_triplets.values,
        ]
        solver._graphs.run("problem_assemble", () if self.projects_tets else ("exact tets",), buffers, execute)
        for producer in self.interactions:
            producer.assemble(solver, assembly, dt)
        for index, (owner, field, _, _) in enumerate(self._assembly_bindings):
            wp.launch(_copy_flag, 1, [getattr(owner, field), index, self.assembly_flags], device=solver.model.device)

        def judge(flags):
            for index, (_, _, statuses, message) in enumerate(self._assembly_bindings):
                if flags[index]:
                    raise _StepFailure(
                        statuses.get(int(flags[index]), statuses.get(None, solver.Status.NONFINITE)), message
                    )

        (solver._checks if checks is None else checks).add(self.assembly_flags, judge)

    def _bind_groups(self):
        """Derive reporting and linear policy independently of physical row groups."""
        solver, rows = self.solver, self.solver._criterion.rows
        aliases = {"articulation": "q", "tet": "x"}
        self.blocks = tuple(
            (aliases.get(kind, kind), slice(start, start + count)) for kind, start, count in self.layout.groups
        )
        self.aggregate_name = self.blocks[0][0]
        owner_rows = np.empty(self.layout.scalar_dof_count, dtype=np.int32)
        for index, actor in enumerate(self.actors.actors):
            owner_rows[actor.dof_start : actor.dof_start + actor.dof_count] = index
        self._categories, self._physical_groups = {}, []
        physical_steps, floors, sizes = [], [], []
        for (kind, start, count), (name, part) in zip(self.layout.groups, self.blocks, strict=True):
            sizes.append(count)
            self._physical_groups.append(np.unique(rows.groups[part]))
            actor = None if kind == "global" or not count else self.actors.actors[owner_rows[start]]
            physical_steps.append(actor is not None and actor.kind == "rigid")
            if kind in ("global", "articulation", "tet"):
                self._categories[name] = None
            else:
                self._categories[name] = {
                    "articulation": "articulation_blocks",
                    "rigid": "rigid_blocks",
                    "cloth": "material_blocks",
                    "cable": "material_blocks",
                    "tet": "tet_blocks",
                }[actor.kind]
            if actor is None:
                floor = solver._config.residual_floor_global
            elif actor.kind == "cable":
                floor = 1e-12
            elif actor.kind == "articulation" or np.any(rows.units[part] == Unit.TORQUE):
                floor = solver._config.residual_floor_q
            else:
                floor = solver._config.residual_floor_x
            floors.append(floor)
        self._step_physical = np.asarray(physical_steps, dtype=bool)
        self._group_sizes = np.asarray(sizes, dtype=solver._numpy_dtype)
        self._linear_floors = tuple(floors)
        self._true_residual_interval = 1 if self.layout.rigid_ranges else 10

    def record(self, name, key, value):
        category = self._categories[name]
        if category is None:
            self.solver._metrics[key] = value
        else:
            self.solver._variational.setdefault(category, {}).setdefault(name, {})[key] = value

    def read(self, name, key):
        category = self._categories[name]
        if category is None:
            return self.solver._metrics[key]
        return self.solver._variational[category][name][key]

    def record_initial_merit(self):
        for name, _ in self.blocks:
            key = "merit" + ("" if name == self.aggregate_name else "_" + name)
            self.record(name, key + "_initial", self.read(name, key + "_final"))

    def record_step(self, moved):
        for index, (name, _) in enumerate(self.blocks):
            self.record(name, "scaled_step" + ("" if name == self.aggregate_name else "_" + name), float(moved[index]))

    def pcg_config(self, limits):
        solver = self.solver
        return MonolithicPcgConfig(
            maximum_iterations=solver.linear_max_iterations,
            true_residual_interval=self._true_residual_interval,
            linear_tolerance=solver.linear_tolerance,
            linear_absolute_tolerance=float(max(limits.values())),
            group_norm_limits=tuple(limits[name] for name, _ in self.blocks),
            group_residual_floors=self._linear_floors,
            residual_floor_global=solver._config.residual_floor_global,
            residual_floor_q=solver._config.residual_floor_q,
            residual_floor_x=solver._config.residual_floor_x,
        )

    def evaluate_accepted(self, dt, *, check_physical_bound=False):
        solver = self.solver
        kept = None if self._reuse is None else self._reuse.take(self, dt)
        if kept is not None:
            energy, absolute, self.meets_physical_bound = kept
            wp.copy(solver._accepted_r, solver._complete_r)
            return energy, solver._accepted_r, absolute
        energy, residual, absolute = self.evaluate(
            solver._accepted, dt, build_tangent=True, check_physical_bound=check_physical_bound
        )
        wp.copy(solver._accepted_r, residual)
        return energy, solver._accepted_r, absolute

    def freeze_reference(self, residual):
        solver = self.solver
        solver._criterion.freeze_reference(residual)
        wp.copy(solver._reference_device, residual)
        return solver._reference_device

    def record_residual(self, energy, residual):
        solver = self.solver
        wp.copy(solver._stats_residual, residual)
        solver._variational.update(objective_total=energy, residual=solver._stats_residual)

    @property
    def search_projects_contact(self):
        """Whether Newton search assemblies project the contact tangent (``contact_search_tangent``); the
        publication then checks the signed tangent in its own assembly."""
        return self.solver._options.contact_search_tangent == "positive_semidefinite"

    def projection_changes_tangent(self):
        """Whether projecting the contact tangent (removing negative local contact curvature) changes this
        evaluation's search tangent: the shape contact pool records signed curvature weights and turning-frame
        blocks, the cable contact pool the second-order blocks of its pair distances. Projecting also drops the
        second-order term of bonded tet vertices. Exact shell and tet tangents are projected with it and are not
        inspected: where they have no negative part the projection leaves them as they were, and a projected round
        repeats the failed one."""
        contact = getattr(self.solver, "_contact", None)
        cable = getattr(self.solver, "_cable_contact", None)
        attachment = getattr(self.solver, "_attachment", None)
        return (
            self._exact_shells
            or self._exact_tets
            or (contact is not None and contact.has_negative_curvature())
            or (cable is not None and cable.has_negative_curvature())
            or (attachment is not None and attachment.has_curvature())
        )

    @property
    def _exact_shells(self):
        batch = getattr(self.solver, "_cloth_batch", None)
        return batch is not None and batch.objective.exact_tangent

    @property
    def _exact_tets(self):
        return self.solver._has_tet and self.solver._options.tet_search_tangent == "exact"

    @property
    def projects_early(self):
        """Whether a round that meets negative curvature tries one regularization and then searches with the projected
        tangent, instead of climbing all of them first. Projected tets leave the matrix positive definite for one more
        assembly; the ladder costs a failed solve at every step and may end far towards the gradient."""
        return self._exact_tets

    def _form_shells(self, project):
        """Give the shells' element tangents the form this assembly needs. Evaluations build the exact form, so only
        a projected search, and an assembly after one without a new evaluation, form them again."""
        if not self._exact_shells or project == self._projected_shells:
            return
        solver, batch = self.solver, self.solver._cloth_batch
        solver._graphs.run(
            "problem_shells",
            (project,),
            self._buffers(solver._current_state),
            lambda: batch.rebuild_tangent(not project),
        )
        self._projected_shells = project

        def judge(flags):
            if flags.any():
                raise _StepFailure(solver.Status.NONFINITE, "Invalid cloth geometry or projection")

        solver._checks.add(batch.objective.flags, judge)

    def linearize(self, iteration, *, search=False, project_contact=False):
        """Assemble and scale the Newton matrix at the accepted iterate. A search assembly projects the contact
        tangent when ``contact_search_tangent`` asks for it or ``project_contact`` is set. Only a search assembly
        takes the exact tet tangent: the assembly that checks an iterate no round has assessed has no second form to
        try if it meets a non-positive diagonal."""
        project = search and (self.search_projects_contact or project_contact)
        self._form_shells(project)
        self.projects_tets = not (search and self._exact_tets and not project)
        try:
            return self.solver._assemble(iteration, device_result=True, project_contact=project)[1]
        finally:
            self.projects_tets = True

    def _interaction_buffers(self):
        """Storage the interaction producers' ``magnitude`` and ``coordinates`` read inside problem graphs."""
        return [buffer for producer in self._active for buffer in producer.graph_buffers(self.solver)]

    def coordinates(self):
        solver = self.solver

        def execute():
            for producer in self._active:
                producer.coordinates(solver, solver._accepted, solver._coordinates)

        solver._graphs.run(
            "problem_coordinates",
            (),
            [*self._buffers(solver._accepted), solver._coordinates, *self._interaction_buffers()],
            execute,
        )

    def assess(self, residual, reference):
        solver, criterion = self.solver, self.solver._criterion
        native = solver._numpy_dtype
        self.coordinates()
        rows = solver._absolute_rows
        criterion.round(
            solver._linear.k_global_scalar_bsr,
            solver._coordinates,
            solver._complete_a,
            solver._linear._material_operator,
            rows=rows,
            absolute=None if rows is None else solver._linear.k_global_scalar_absolute,
        )
        # The assessment is read with the step's pending checks (the assembly's value checks before it).
        packet = iteration_device.assessment(solver, residual, reference, solver._checks)
        linear = packet[: len(self.blocks)]
        worst = packet["worst"][: len(criterion.rows.names)].astype(native, copy=False)
        limited = packet["limited"][: len(criterion.rows.names)]
        merit_square = native(packet["merit_square"][0])
        if not np.all(np.isfinite(worst)) or not np.isfinite(merit_square):
            raise _StepFailure(solver.Status.NONFINITE, "Nonfinite convergence summary")
        solver._rhs_norms_host = np.sqrt(linear["rhs_square"].astype(native, copy=False))
        raw_norms = np.sqrt(linear["raw_square"].astype(native, copy=False))
        caps = {}
        ratios = [native(worst[groups].max(initial=0)) for groups in self._physical_groups]
        for index, (name, _) in enumerate(self.blocks):
            squares = native(linear["residual_square"][index])
            reference_squares = native(linear["reference_square"][index])
            size = max(native(1), self._group_sizes[index])
            caps[name] = native(0.5) * native(linear["minimum"][index])
            suffix = "" if name == "global" else "_" + name
            self.record(name, "convergence_ratio" + suffix, float(ratios[index]))
            self.record(name, "merit" + suffix + "_final", float(np.sqrt(squares / size)))
            self.record(name, "merit" + suffix + "_reference", float(np.sqrt(reference_squares / size)))
            if name != "global":
                self.record(name, "raw_residual_" + name + "_norm", float(raw_norms[index]))
        solver._variational["convergence_groups"] = {
            group: {"ratio": float(value), "rounding_limited": int(count)}
            for group, value, count in zip(criterion.rows.names, worst, limited, strict=True)
        }
        merit = self._merit_from_square_sum(merit_square)
        feasible = self._feasibility(solver._accepted)
        return Assessment(bool(ratios[0] <= 1 and feasible <= 1.0), max(merit, feasible), caps)

    def _merit_from_square_sum(self, square_sum):
        native = self.solver._numpy_dtype
        return native(np.sqrt(square_sum / native(max(1, self.solver._criterion.tau.size))))

    def _feasibility(self, state):
        """Hard-constraint feasibility ratio of ``state`` (0 without constraints); at most 1 is feasible."""
        connections = self.solver._connections
        return connections.feasibility(state) if connections is not None else 0.0

    def side_conditions(self):
        """Whether the accepted iterate meets the conditions of ``assess`` that per-row bounds do not see."""
        return self._feasibility(self.solver._accepted) <= 1.0

    def posterior_norms(self, error):
        return iteration_device.posterior(self.solver, error)

    def _step_summary(self, values):
        # Global statistics retain scaled motion; rigid groups report physical
        # COM/rotation increments, as in the existing publication contract.
        squares = np.where(self._step_physical, values[:, 3], values[:, 2])
        moved = np.sqrt(squares / np.maximum(self._group_sizes, 1))
        return values[0, 0], values[0, 1], moved

    def _min_det_f(self):
        """The tet evaluation's min det F: one value, or one per tet when there are several."""
        tet = self.solver._tet
        per_tet = getattr(tet, "tet_min_det_f", None)
        return tet.min_det_f if per_tet is None else per_tet

    @staticmethod
    def _read(packet, host):
        """One blocking read of a device packet; on CUDA through its pinned host buffer, whose values the caller
        uses before the next read of the same packet."""
        if host is None:
            return packet.numpy()
        wp.copy(host, packet)
        wp.synchronize_stream(wp.get_stream(packet.device))
        return host.numpy()

    def trial_metrics(self, residual, eps):
        """After a trial evaluation: whether the trial stayed in every local domain, its merit (with the
        hard-constraint feasibility ratio), the slope, noise scale and per-group motion of the step, and whether no
        row moved by more than its rounding (``eps`` times the coordinate magnitude), computed together and read in
        one packet. None when the trial left a domain (its other values were computed and are not used)."""
        solver = self.solver
        criterion, reduction, native = solver._criterion, solver._group_reduction, solver._numpy_dtype
        accepted, trial, effective = solver._accepted, solver._trial, solver._effective_device
        packet = self._trial_packet
        moved_rows = [effective, solver._coordinates, solver._dtype(eps), solver._unrepresentable]

        def execute():
            self.domain_flags.zero_()
            for producer in self._active:
                producer.domain(solver, accepted, trial, self.domain_flags)
            criterion.assess(solver._complete_r)
            self._write_difference(accepted, trial)
            iteration_device.reduce_trial(solver, residual, effective)
            solver._unrepresentable.zero_()
            wp.launch(iteration_device.unrepresentable_rows, effective.size, moved_rows, device=solver.model.device)
            wp.launch(
                _pack_trial,
                packet.size,
                [self.domain_flags, solver._unrepresentable, criterion.square_sum, reduction.result, packet],
                device=solver.model.device,
            )

        buffers = [
            *self._buffers(accepted, trial),
            self.domain_flags,
            solver._complete_r,
            *criterion.buffers(),
            residual,
            solver._linear.scale,
            solver._delta,
            effective,
            solver._row_terms,
            *reduction.buffers(),
            solver._coordinates,
            solver._unrepresentable,
            packet,
        ]
        solver._graphs.run("nonlinear_trial_metrics", (float(eps),), buffers, execute)
        values = self._read(packet, self._trial_host)
        if values[0]:
            return None
        small = not bool(values[1])
        merit = max(self._merit_from_square_sum(native(values[2])), self._feasibility(trial))
        sums = values[3:].reshape(reduction.result.shape).astype(native)
        return merit, *self._step_summary(sums), small

    def candidate(self, alpha, dt):
        solver = self.solver
        self._set_timestep(dt)
        self.alpha.fill_(solver._dtype(alpha))

        def execute():
            for producer in self._active:
                producer.candidate(solver, solver._accepted, solver._trial, solver._delta, alpha, dt)
            if solver._attachment is not None:
                solver._attachment.place(solver, solver._trial)

        buffers = [
            *self._buffers(solver._accepted, solver._trial),
            solver._delta,
            solver._particle_target_x,
            solver._cable_target_theta,
        ]
        solver._graphs.run("problem_candidate", (), buffers, execute)
        if solver._connections is not None:
            solver._connections.trial(solver._accepted, solver._trial, alpha)

    def evaluate_trial(self, dt):
        solver, reuse = self.solver, self._reuse
        try:
            if reuse is None:
                return self.evaluate(solver._trial, dt, build_tangent=False)
            reuse.clear()
            energy, residual, absolute = self.evaluate(solver._trial, dt, build_tangent=True, iterate=False)
            reuse.keep(self, dt, energy, absolute)
            return energy, residual, absolute
        except _StepFailure as error:
            if error.status == solver.Status.CONTACT_OVERFLOW:
                raise
            solver._variational["trials"].append({"accepted": False, "domain_failure": str(error)})
            return None

    def contact_geometry_failure(self, error):
        """Return whether a failed evaluation is only the shape-contact check rejecting sample geometry.

        The check must report invalid or uncertified sample geometry (codes 2 and 5) and nothing else: no
        other code among its reported codes (a nonfinite sample, a pool failure without a sample), no other
        failed check and a finite evaluation, including its reduced energy, whose finite terms can still
        overflow in their sum. Failures without a check source never qualify. Call it right after the
        failed evaluation: only then does the reduction hold that evaluation's result. It reads the
        reduction back only when every other condition holds; failed trials never call it.
        """
        geometry = (1 << ContactStatus.INVALID_GEOMETRY) | (1 << ContactStatus.UNCERTIFIED_BOUNDARY)
        values = error.values
        return bool(
            self._contact_geometry is not None
            and error.check is self._contact_geometry
            and error.code in (ContactStatus.INVALID_GEOMETRY, ContactStatus.UNCERTIFIED_BOUNDARY)
            and not error.concurrent
            and values is not None
            and len(values) > 2
            and values[2] != 0
            and values[2] & ~geometry == 0
            and np.all(np.isfinite(self.energy_reduction.result.numpy()[0]))
        )

    def accept(self):
        solver = self.solver
        solver._accepted, solver._trial = solver._trial, solver._accepted
        for producer in self._active:
            producer.accept(solver)

    def refresh(self):
        if self.solver._contact_spatial:
            self.solver._refresh_candidates()

    def conservative_energy(self):
        return self.solver._conservative_energy()

    def _bind_evaluation(self):
        """Resolve registered storage; numerical generations may reuse or replace it."""
        solver = self.solver
        copies = {}

        def scalar_binding(owner, name):
            array = getattr(owner, name)
            if array.is_contiguous or (array.ndim == 1 and array.dtype == solver._dtype):
                return state_checks.scalar_view(array)
            key = (id(owner), name)
            previous = self._evaluation_copies.get(key)
            target = previous[1] if previous is not None and previous[0] is array else wp.empty_like(array)
            copies[key] = (array, target)
            return state_checks.scalar_view(target)

        self.energies = []
        for owner, name, absolute_name in self._energy_bindings:
            energy = scalar_binding(owner, name)
            absolute = None if absolute_name is None else scalar_binding(owner, absolute_name)
            if energy.dtype != solver._dtype or energy.device != solver.model.device:
                raise ValueError(f"Invalid energy binding: {name}")
            if absolute is not None and (
                absolute.shape != energy.shape or absolute.dtype != energy.dtype or absolute.device != energy.device
            ):
                raise ValueError(f"Invalid absolute energy binding: {name}")
            self.energies.append((energy, absolute))
        shapes = tuple(energy.shape for energy, _ in self.energies)
        if shapes != getattr(self, "_energy_shapes", shapes):
            raise ValueError("Energy replacement changed the contribution layout")
        self.checks = [
            (getattr(owner, name), statuses, message) for owner, name, statuses, message in self._check_bindings
        ]
        self.finite_values = [
            *(scalar_binding(solver, name) for name in self._SOLVER_FINITE),
            *(scalar_binding(owner, name) for owner, name in self._finite_bindings),
        ]
        self._evaluation_copies = copies

    def difference(self, accepted, trial):
        """Write actual tangent displacement through each owner's state geometry."""
        solver = self.solver

        solver._graphs.run(
            "problem_difference",
            (),
            [*self._buffers(accepted, trial), solver._effective_device],
            lambda: self._write_difference(accepted, trial),
        )
        return solver._effective_device

    def _write_difference(self, accepted, trial):
        solver = self.solver
        for producer in self.owners:
            producer.difference(solver, accepted, trial, solver._effective_device)

    def domain(self, accepted, candidate):
        """Check all local charts and trial paths with one status read."""
        return not bool(self.check_domain(accepted, candidate).numpy()[0])

    def check_domain(self, accepted, candidate):
        """The local chart and trial path checks on the device: flags, nonzero when the candidate left a domain."""
        solver = self.solver

        def execute():
            self.domain_flags.zero_()
            for producer in self._active:
                producer.domain(solver, accepted, candidate, self.domain_flags)

        solver._graphs.run(
            "problem_domain",
            (),
            [*self._buffers(accepted, candidate), self.domain_flags],
            execute,
        )
        return self.domain_flags

    def _buffers(self, *states):
        """Bind shared owner and step-start storage once per graph segment."""
        solver = self.solver
        buffers = [
            self.dt,
            self.alpha,
            self.inv_dt_sq,
            solver._complete_r,
            solver._complete_a,
            solver._linear.q_rows,
            solver._frozen_force,
            solver._frozen_gravity,
            solver._cable_torque,
            solver._particle_target_x,
            solver._tet_prescribed,
            solver._cable_target_theta,
        ]
        for state in states:
            buffers.extend(
                (
                    solver._displacement(state),
                    solver._theta_step(state),
                    solver._joint_step(state),
                    *solver._rigid_steps(state),
                    *solver._root_steps(state),
                )
            )
        if self._state_fields is None:
            self._state_fields = tuple(
                name for name, value in vars(solver._accepted).items() if isinstance(value, wp.array)
            )
        for source in (*states, solver._original):
            buffers.extend(getattr(source, name) for name in self._state_fields)
            history = getattr(source, solver._states.namespace)
            buffers.extend(getattr(history, name) for name in solver._states.schema)
        for owner, name, layout in self._owner_bindings:
            value = getattr(owner, name)
            if (
                not isinstance(value, wp.array)
                or value.shape != layout[0]
                or value.dtype != layout[1]
                or value.device != layout[2]
            ):
                raise ValueError(f"Invalid graph buffer binding: {type(owner).__name__}.{name}")
            buffers.append(value)
        return buffers

    def _judge_rows(self, flags, slot):
        """Raise ``flags[slot]`` when a row of the residual lies outside its physical bound."""
        solver, criterion = self.solver, self.solver._criterion
        wp.launch(
            _outside_physical_bound,
            solver._complete_r.size,
            [solver._complete_r, solver._complete_a, criterion.physical, criterion.noise, flags, slot],
            device=solver.model.device,
        )

    def evaluate(self, state, dt, *, build_tangent, iterate=None, check_physical_bound=False):
        """Evaluate the energy, residual and, with ``build_tangent``, tangents of ``state``. ``iterate`` tells a
        Newton iterate from a line-search trial (by default, whether tangents are built): only an iterate enters the
        friction history and is judged on its physical bound."""
        solver = self.solver
        iterate = build_tangent if iterate is None else iterate
        self.evaluating_trial = build_tangent and not iterate
        # Holds only for the evaluation that set it; a failed evaluation leaves it False.
        self.meets_physical_bound = False
        # Every evaluation changes the solver's last-evaluation identity (``_iterate_token``).
        solver._evaluation_count += 1
        self._set_timestep(dt)
        self._bind_evaluation()
        buffers = self._buffers(state)

        def owners():
            solver._complete_r.zero_()
            for producer in self.owners:
                producer.evaluate(solver, state, dt, solver._complete_r, build_tangent=build_tangent)

        reference = solver._contact_spatial and solver._contact._reference_mode
        parameters = (self.layout.identity, solver.precision.value, build_tangent, iterate, reference)
        solver._graphs.run("problem_owners", (*parameters, self._exact_shells), buffers, owners)
        if build_tangent:
            self._projected_shells = not self._exact_shells
        # One read after the contact pool counts: each contact producer's status, the evaluation packet, the cable
        # gauge summary and (FP32 with cables) the physical bound judged after the gauges, judged in that order (as
        # when each was read and judged in turn).
        checks = solver._checks
        with checks.batch():
            for producer in self.interactions:
                # Contact always forms its tangent; the flag tells it an iterate from a trial.
                producer.evaluate(solver, state, dt, solver._complete_r, build_tangent=iterate)

            if solver._connections is not None:
                solver._connections.prepare_residual(state)
            check_physical_bound = self._physical_bound and iterate and (check_physical_bound or not self._bound_work)
            operator = solver._linear._material_operator if check_physical_bound and self._bound_work else None
            # The cable gauges remove a pinned common spin's mean from the residual after the summary: the bound then
            # judges the residual the criterion assesses, after the gauges.
            gauged = check_physical_bound and bool(solver._gauges.cables)

            def judge_bound(flags, slot):
                criterion = solver._criterion
                magnitude = solver._complete_a
                if operator is not None:
                    # The full check also adds the nonnegative assembled CSR terms.
                    coordinates, magnitude = self._bound_work
                    for producer in self._active:
                        producer.coordinates(solver, state, coordinates)
                    wp.copy(magnitude, solver._complete_a)
                    operator.add_abs_coordinates(coordinates, magnitude)
                wp.launch(
                    _outside_physical_bound,
                    solver._complete_r.size,
                    [solver._complete_r, magnitude, criterion.physical, criterion.noise, flags, slot],
                    device=solver.model.device,
                )

            def summarize():
                solver._complete_a.zero_()
                for producer in self._active:
                    producer.magnitude(solver, solver._complete_a)
                if solver._connections is not None:
                    solver._connections.add_residual(solver._complete_r, solver._complete_a)
                if solver._mimic is not None:
                    solver._mimic.reduce(solver._complete_r, solver._complete_a)
                # Refresh packed views only after producers have written this evaluation.
                for source, target in self._evaluation_copies.values():
                    wp.copy(target, source)
                offset = 0
                for energy, absolute in self.energies:
                    wp.launch(
                        _energy_terms,
                        energy.size,
                        [
                            energy,
                            energy if absolute is None else absolute,
                            absolute is not None,
                            offset,
                            self.energy_terms,
                        ],
                        device=solver.model.device,
                    )
                    offset += energy.size
                self.energy_reduction.reduce(self.energy_terms)
                self.flags.zero_()
                for values in (*self.finite_values, self.energy_terms.flatten()):
                    wp.launch(state_checks.finite, values.size, [values, self.flags, 0], device=solver.model.device)
                for index, (flags, _, _) in enumerate(self.checks, 1):
                    wp.launch(_copy_flag, 1, [flags, index, self.flags], device=solver.model.device)

                if check_physical_bound and not gauged:
                    judge_bound(self.flags, len(self.checks) + 1)

                wp.launch(
                    _pack_evaluation,
                    packet.size,
                    [self.flags, self.energy_reduction.result, minimum, packet],
                    device=solver.model.device,
                )

            minimum, packet = self._min_det_f(), self._evaluation_packet
            if packet.size != self.flags.size + 2 + minimum.size:
                raise RuntimeError(
                    f"min det F storage changed size to {minimum.size} after the evaluation packet was built"
                )
            result_buffers = [self.flags, self.energy_terms, *self.energy_reduction.buffers(), *self.finite_values]
            result_buffers += [minimum, packet]
            if solver._connections is not None:
                result_buffers.extend((solver._connections.full_force, solver._connections.full_magnitude))
            bound_buffers = [solver._criterion.physical, solver._criterion.noise]
            if operator is not None:
                bound_buffers.extend((*self._bound_work, *operator.buffers()))
            if check_physical_bound and not gauged:
                result_buffers.extend(bound_buffers)
            result_buffers.extend(array for pair in self._evaluation_copies.values() for array in pair)
            result_buffers.extend(values for pair in self.energies for values in pair if values is not None)
            result_buffers.extend(flags for flags, _, _ in self.checks)
            solver._graphs.run(
                "problem_summary",
                (*parameters, check_physical_bound and not gauged),
                [*buffers, *result_buffers, *self._interaction_buffers()],
                summarize,
            )
            judged, inside_after_gauges = [], []
            checks.add(
                packet,
                lambda values: judged.append(
                    self._judge_evaluation(state, values, check_physical_bound and not gauged)
                ),
            )
            # The cable gauge summary is judged after the evaluation's own checks.
            solver._settle_cable_gauges(checks)
            if gauged:

                def gauged_bound():
                    self._gauged_bound.zero_()
                    judge_bound(self._gauged_bound, 0)

                solver._graphs.run(
                    "problem_gauged_bound",
                    (*parameters, operator is not None),
                    [
                        *buffers,
                        solver._complete_r,
                        solver._complete_a,
                        self._gauged_bound,
                        *bound_buffers,
                        *self._interaction_buffers(),
                    ],
                    gauged_bound,
                )
                checks.add(self._gauged_bound, lambda values: inside_after_gauges.append(not values[0]))
            checks.run()
        energy, absolute, inside = judged[0]
        if gauged:
            inside = inside_after_gauges[0]
        # Only once every check of the evaluation passed.
        self.meets_physical_bound = inside
        return energy, solver._complete_r, absolute

    def _judge_evaluation(self, state, values, check_physical_bound):
        """Judge the evaluation packet ``values``: the first failed check, the reduced energy and min det F. Returns
        the reduced and absolute energies and whether every row was inside its physical bound (when judged)."""
        solver = self.solver
        count, native = self.flags.size, solver._numpy_dtype
        flags = values[:count].astype(np.int64)
        for index, (source, statuses, message) in enumerate(self.checks, 1):
            if flags[index]:
                code = int(flags[index])
                details = tuple(int(value) for value in source.numpy())
                raise _StepFailure(
                    statuses.get(code, solver.Status.NONFINITE),
                    # A callable message reads its own failure detail (only on this failure path).
                    message(solver, source) if callable(message) else f"{message}: {list(details)}",
                    check=self._check_bindings[index - 1],
                    code=code,
                    values=details,
                    # The first failed check is raised; the finiteness flag and later checks may hide behind it.
                    # The trailing physical-bound slot is not a check: a failed evaluation is outside its bound.
                    concurrent=bool(flags[0]) or int(np.count_nonzero(flags[1 : 1 + len(self.checks)])) > 1,
                )
        inside = bool(check_physical_bound and not flags[-1])
        energy, absolute = native(values[count]), native(values[count + 1])
        if flags[0] or not np.isfinite(energy) or not np.isfinite(absolute):
            raise _StepFailure(solver.Status.NONFINITE, "Nonfinite coupled E/r")
        minima = values[count + 2 :].astype(native)
        if getattr(solver._tet, "tet_min_det_f", None) is None:
            solver._metrics["min_det_f"] = float(minima[0])
        else:
            # Several tets: the min det F of each tet k (diagnostic); the global value is their exact minimum (the
            # tet evaluation does not write min_det_f then).
            solver._metrics["min_det_f"] = float(minima.min())
            solver._variational["per_tet_min_det_f"] = tuple(float(value) for value in minima)
        solver._current_state = state
        return energy, absolute, inside


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        scalars2d = wp.array2d[dtype]
        wp.overload(_energy_terms, {"values": scalars, "absolute": scalars, "terms": scalars2d})
        wp.overload(_pack_evaluation, {"energy": scalars2d, "minimum": scalars})
        wp.overload(_pack_trial, {"square_sum": scalars, "rows": scalars2d})
        wp.overload(
            _outside_physical_bound,
            {"residual": scalars, "magnitude": scalars, "physical": scalars, "noise": scalars},
        )


_declare_overloads()
