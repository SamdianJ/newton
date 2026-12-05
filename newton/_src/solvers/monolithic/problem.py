# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bound device computation for the composed monolithic nonlinear problem."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, NamedTuple

import numpy as np
import warp as wp

from . import iteration_device, state_checks
from .contact import ContactStatus
from .contact_spatial import INVALID_ENVELOPE
from .convergence import Unit
from .linear_types import MonolithicPcgConfig
from .producers import ContactProducer, validate_row_partition
from .reductions import SegmentedReduction
from .solver_types import _StepFailure

# Element classes of the step increments: particle displacement, cable angle, joint, rigid COM and
# rotation, floating-root COM and rotation.
STEP_CLASSES = ("particle", "cable_theta", "tree_dof", "rigid", "rigid", "floating_root", "floating_root")

wp.set_module_options({"fuse_fp": False})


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
def _copy_flag(source: wp.array[int], index: int, flags: wp.array2d[int]):
    # Element w of a producer's flag array is the flag of world w.
    world = wp.tid()
    flags[world, index] = source[world]


@wp.kernel
def _pack_evaluation(
    sums: wp.array2d[Any],
    minimum: wp.array[Any],
    flags: wp.array2d[int],
    tet_minimum: wp.array[Any],
    packet: wp.array2d[wp.float64],
):
    # Per world: energy, absolute energy, smallest det F, then the finite flag and one flag per check. With
    # several tets in a world, the smallest det F of each of its tets follows; ``tet_minimum`` holds them
    # world by world.
    world, column = wp.tid()
    if column < 2:
        packet[world, column] = wp.float64(sums[world, column])
    elif column == 2:
        packet[world, column] = wp.float64(minimum[world])
    elif column < 3 + flags.shape[1]:
        packet[world, column] = wp.float64(flags[world, column - 3])
    else:
        tets = tet_minimum.shape[0] // packet.shape[0]
        packet[world, column] = wp.float64(tet_minimum[world * tets + column - 3 - flags.shape[1]])


@wp.kernel
def _finite(values: wp.array[Any], world: wp.array[int], flags: wp.array2d[int]):
    # ``values`` holds whole repeats of the elements ``world`` describes.
    i = wp.tid()
    if not wp.isfinite(values[i]):
        wp.atomic_max(flags, world[i % world.shape[0]], 0, 1)


@dataclass(frozen=True)
class Assessment:
    """Physical row convergence, normalized merit and sufficient linear accuracy.

    ``converged``, ``merit``, ``limits`` and ``conclusion`` are the device's
    decision read back; ``caps`` are half of each group's smallest row tolerance,
    formed on the host for reporting.
    """

    converged: bool
    merit: float
    caps: dict
    limits: dict | None = None
    """Residual limit of each group's next linear solve."""
    conclusion: int | None = None
    """One of the conclusions in ``iteration_device``; omitted, it follows ``converged``."""
    conclusions: tuple = ()
    """The conclusion of every world; ``converged``, ``merit`` and ``conclusion`` are those of world 0."""

    merits: tuple = ()
    """The merit of every world."""

    def __post_init__(self):
        expected = iteration_device.CONVERGED if self.converged else iteration_device.NEED_DIRECTION
        if self.conclusion is None:
            object.__setattr__(self, "conclusion", expected)
        elif bool(self.converged) != (self.conclusion == iteration_device.CONVERGED):
            # The loop reads the conclusion and the final check reads ``converged``; they must not disagree.
            raise ValueError(f"Assessment has converged={self.converged} with conclusion {self.conclusion}")
        if not self.conclusions:
            object.__setattr__(self, "conclusions", (self.conclusion,))
            object.__setattr__(self, "merits", (self.merit,))


class Trial(NamedTuple):
    """The device's decision on one evaluated line-search trial and the summaries it was taken from."""

    status: int
    """One of the trial decisions in ``iteration_device``."""
    merit: Any
    slope: Any
    """Directional derivative estimate, the slope product over the step length."""
    energy_noise: Any
    residual_noise: Any
    slope_noise: Any
    armijo: bool
    resnorm: bool
    improved: bool
    moved: np.ndarray
    """Per-group step norms."""
    unrepresentable: bool
    """Whether no row moved by more than its coordinate rounding."""
    slope_dot: Any
    weighted: Any

    @property
    def inside(self):
        """Whether the trial stays in every local chart."""
        return self.status != iteration_device.TRIAL_OUTSIDE

    @property
    def accepted(self):
        return self.status == iteration_device.TRIAL_ACCEPTED


class _MonolithicProblem:
    """Bind owners, interactions and their required outputs once per solver.

    Producers submit the same kernels on CPU, CUDA and graph replay. Only
    overwrite-only owner work is captured here; interactions retain their
    once-per-evaluation reservation and generation lifecycle.
    """

    def __init__(self, solver):
        self.solver = solver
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
        # Urgent checks are reported before every other check, whichever producer they belong to.
        urgent = tuple(binding for producer in self.producers for binding in producer.urgent_checks)
        self._check_bindings = (*urgent, *(binding for producer in self.producers for binding in producer.checks))
        # The shape-contact geometry check: the one whose failure at the inertial prediction restarts the step
        # (of the world it failed in).
        self._contact_geometry = next((p.checks[0] for p in self.producers if isinstance(p, ContactProducer)), None)
        self._assembly_bindings = tuple(binding for producer in self.producers for binding in producer.assembly_checks)
        self._check_single = (
            *(p.single_world for p in self.producers for _ in p.urgent_checks),
            *(p.single_world for p in self.producers for _ in p.checks),
        )
        self._assembly_single = tuple(p.single_world for p in self.producers for _ in p.assembly_checks)
        self._finite_bindings = (
            (solver, "_complete_r"),
            (solver, "_complete_a"),
            *(binding for producer in self.producers for binding in producer.finite_values),
        )
        self._evaluation_copies = {}
        # Flags, alpha and energy sums are per world: element (or row) w belongs to world w.
        self.worlds = worlds = solver._states.worlds
        if worlds.count != 1:
            single = [producer.name for producer in self.producers if producer.single_world]
            if single:
                raise ValueError(f"Producers that support one world only: {', '.join(single)}")
        self._bind_evaluation()
        self._energy_shapes = tuple(energy.shape for energy, _ in self.energies)
        self.owners = tuple(p for p in self.producers if not p.interaction)
        self.interactions = tuple(p for p in self.producers if p.interaction)
        count = sum(energy.size for energy, _ in self.energies)
        self.energy_terms = wp.zeros((2, count), dtype=solver._dtype, device=solver.model.device)
        for index, (increment, element_class) in enumerate(zip(solver._external_steps, STEP_CLASSES, strict=True)):
            if increment.shape[0] != worlds.sizes[element_class]:
                raise ValueError(
                    f"Step increment {index} has {increment.shape[0]} elements, "
                    f"its class {element_class} has {worlds.sizes[element_class]}"
                )
        self._group_energies(count, solver._dtype, solver.model.device)
        self.flags = wp.zeros((worlds.count, 1 + len(self.checks)), dtype=int, device=solver.model.device)
        # One read per evaluation: energies, det F minimum and flags, transported losslessly as float64. Several
        # tets add the min det F of each tet (TetObjective keeps them for one world only).
        per_tet = getattr(solver._tet, "tet_min_det_f", None)
        self._tet_minimum = wp.zeros(0, dtype=solver._dtype, device=solver.model.device) if per_tet is None else per_tet
        if self._tet_minimum.size % worlds.count:
            raise ValueError(
                f"The tet objective keeps {self._tet_minimum.size} per-tet minima, not a multiple of "
                f"the {worlds.count} worlds"
            )
        self.evaluation_packet = wp.zeros(
            (worlds.count, 3 + self.flags.shape[1] + self._tet_minimum.size // worlds.count),
            dtype=wp.float64,
            device=solver.model.device,
        )
        self.domain_flags = wp.zeros(worlds.count, dtype=int, device=solver.model.device)
        self.assembly_flags = wp.zeros(
            (worlds.count, len(self._assembly_bindings)), dtype=int, device=solver.model.device
        )
        # Values a producer has not laid out by world belong to world 0 of a single world.
        self._single_world = wp.zeros(1, dtype=int, device=solver.model.device)
        self._predictors = tuple(sorted(self.producers, key=lambda producer: producer.begin_rank))
        self.dt = wp.zeros(1, dtype=solver._dtype, device=solver.model.device)
        self.alpha = wp.zeros(worlds.count, dtype=solver._dtype, device=solver.model.device)
        # Worlds whose trial the next ``accept`` takes; the host loop accepts for all of them.
        self.accept_mask = wp.ones(worlds.count, dtype=int, device=solver.model.device)
        self._accept = None
        #: The device's decision on the last trial, world by world (see :meth:`trial_packet`).
        self.trials = []
        self._participation = (1,) * worlds.count
        self.min_det_f = np.full(worlds.count, np.nan)
        # The check that reports an inverted tet, as its column among the flags of the evaluation packet.
        self._tet_check = next(
            (
                index
                for index, (owner, name, _, _) in enumerate(self._check_bindings, 1)
                if owner is solver._tet and name == "flags"
            ),
            None,
        )
        #: Per world, the tet with the smallest det F when the last evaluation found the world's tet
        #: inverted, else -1; and the largest |r| / tau of the world at the last assessment.
        self.inverted_tet = np.full(worlds.count, -1, dtype=np.int64)
        self.world_ratios = np.full(worlds.count, np.nan)
        # The failure of the last accepted evaluation of one world, and of each world of the last evaluation
        # reported by world, with their sources (``_check_failure``); ``None`` without a failure.
        self.accepted_failure = None
        self.evaluation_failures = [None] * worlds.count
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

    @staticmethod
    def _storage_layout(array):
        return array.shape, array.dtype, array.device

    def _group_energies(self, count, dtype, device):
        """Assign each of the ``count`` scalar energy terms to its world and build one reduction group per world."""
        energy_world = self._energy_worlds()
        if energy_world.size != count:
            raise ValueError(f"Energy terms without a world: {count} terms, {energy_world.size} worlds")
        self.energy_world = wp.array(energy_world, dtype=int, device=device)
        self.energy_reduction = SegmentedReduction(
            count,
            [np.flatnonzero(energy_world == world) for world in range(self.worlds.count)],
            2,
            dtype=dtype,
            device=device,
        )

    def _energy_worlds(self):
        """Return the world of every scalar energy term, in the order of ``self.energies``.

        A producer names the element class of an energy array in ``energy_classes``;
        the first axis of the array then follows that class, and each element may
        hold several scalar terms. Arrays without a class are not laid out by world
        and are admitted in a single world only.
        """
        worlds, result = self.worlds, []
        bindings = [(producer, name) for producer in self.producers for _, name, _ in producer.energies]
        for (producer, name), (energy, _) in zip(bindings, self.energies, strict=True):
            element_class = producer.energy_classes.get(name)
            if element_class is None:
                if worlds.count != 1:
                    raise ValueError(f"Energy {producer.name}/{name} is not laid out by world; it supports one world")
                result.append(np.zeros(energy.size, dtype=np.int32))
                continue
            world = worlds.world(element_class).numpy()
            # ``energy`` is the scalar view: ``terms`` scalars for each element of the class.
            terms = energy.size // world.size if world.size else 0
            if terms * world.size != energy.size:
                raise ValueError(
                    f"Energy {producer.name}/{name} has {energy.size} scalar terms, "
                    f"not a multiple of the {world.size} elements of class {element_class}"
                )
            result.append(np.repeat(world, terms).astype(np.int32))
        return np.concatenate(result) if result else np.zeros(0, dtype=np.int32)

    def _set_timestep(self, dt):
        # The tet inverse uses the supplied host value before native rounding.
        dt = float(dt)
        binding = (self.dt, self.inv_dt_sq)
        for array, length in ((self.dt, 1), (self.inv_dt_sq, 1), (self.alpha, self.worlds.count)):
            if (
                not isinstance(array, wp.array)
                or array.shape != (length,)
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
        for producer in self.interactions:
            producer.begin_step(self.solver, state_in)

        def execute():
            for producer in self._predictors:
                if not producer.interaction:
                    producer.begin_step(solver, state_in)

        solver._graphs.run(
            "problem_predict",
            (),
            [*self._buffers(state_in), *self._buffers(solver._accepted), solver._delta],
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

    def assemble(self, assembly, dt, *, failures=None):
        """Let every producer add its tangent to the assembly.

        A producer's failed assembly check raises. With ``failures``, a list
        with one entry per world, the failure of a world whose entry is still
        ``None`` is stored there as ``(status, message)`` instead.
        """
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
        solver._graphs.run("problem_assemble", (), buffers, execute)
        for producer in self.interactions:
            producer.assemble(solver, assembly, dt)
        for index, ((owner, field, _, _), single) in enumerate(
            zip(self._assembly_bindings, self._assembly_single, strict=True)
        ):
            wp.launch(
                _copy_flag,
                self.worlds.count,
                [self._world_flags(getattr(owner, field), field, single), index, self.assembly_flags],
                device=solver.model.device,
            )
        by_world = self.assembly_flags.numpy()
        if failures is not None:
            for world, codes in enumerate(by_world):
                for index, (_, _, statuses, message) in enumerate(self._assembly_bindings):
                    if codes[index] and failures[world] is None:
                        failures[world] = (
                            statuses.get(int(codes[index]), statuses.get(None, solver.Status.NONFINITE)),
                            message,
                        )
            return
        flags = self._flagged(by_world)
        for index, (_, _, statuses, message) in enumerate(self._assembly_bindings):
            if flags[index]:
                raise _StepFailure(
                    statuses.get(int(flags[index]), statuses.get(None, solver.Status.NONFINITE)), message
                )

    def _fail(self, status, message, phase):
        """Record a failure of the step in the solver's control record and return ``None``."""
        return self.solver._control.fail(status, message, phase)

    def _world_flags(self, flags, name, single):
        """Check a producer's flag array: one entry per world, or entry 0 of a single-world producer."""
        count = self.worlds.count
        if not isinstance(flags, wp.array) or flags.ndim != 1 or flags.dtype != wp.int32:
            raise ValueError(f"Producer flags {name} must be a one-dimensional int array")
        if single:
            if count != 1 or flags.shape[0] < 1:
                raise ValueError(f"Producer flags {name} are not laid out by world; they support one world")
        elif flags.shape[0] != count:
            raise ValueError(f"Producer flags {name} have {flags.shape[0]} entries, expected one per world ({count})")
        return flags

    @staticmethod
    def _flagged(flags):
        """Return, per check, the code of the first flagged world, or 0.

        Any flagged world fails the step until worlds conclude separately. Codes
        are compared with zero, not ordered: they may be bit sets or negative.
        """
        codes = np.zeros(flags.shape[1], dtype=flags.dtype)
        for index in range(flags.shape[1]):
            raised = flags[:, index][flags[:, index] != 0]
            if raised.size:
                codes[index] = raised[0]
        return codes

    def _bind_groups(self):
        """Derive reporting and linear policy independently of physical row groups."""
        solver, rows = self.solver, self.solver._criterion.rows
        aliases = {"articulation": "q", "tet": "x"}
        # The row groups of every world, world after world. One world names them as the layout does; several
        # worlds repeat those names, so each is prefixed with its world.
        groups = self.layout.world_groups
        self._several = self.worlds.count > 1
        self.blocks = tuple(
            ((f"{world}/" if self._several else "") + aliases.get(kind, kind), slice(start, start + count))
            for world, kind, start, count in groups
        )
        self.aggregate_name = self.blocks[0][0]
        owner_rows = np.empty(self.layout.scalar_dof_count, dtype=np.int32)
        for index, actor in enumerate(self.actors.actors):
            owner_rows[actor.dof_start : actor.dof_start + actor.dof_count] = index
        self._categories, self._physical_groups = {}, []
        physical_steps, floors, sizes = [], [], []
        for (_, kind, start, count), (name, part) in zip(groups, self.blocks, strict=True):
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
        """Keep a group's value in the step's statistics; these describe one world and are not kept for several."""
        if self._several:
            return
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
        if self._several:
            return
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

    def accepted_evaluation(self, dt):
        """Evaluate the accepted iterate with tangents; a failure raises."""
        solver = self.solver
        energy, residual, absolute = self.evaluate(solver._accepted, dt, build_tangent=True)
        wp.copy(solver._accepted_r, residual)
        return energy, solver._accepted_r, absolute

    def evaluate_accepted(self, dt):
        """Evaluate the accepted iterate for the loop; ``None`` when the evaluation failed.

        The failure is recorded in the control record and kept with its source in
        ``accepted_failure``, which a step's first evaluation reads to decide a restart.
        """
        self.accepted_failure = None
        try:
            return self.accepted_evaluation(dt)
        except _StepFailure as error:
            self.accepted_failure = error
            return self._fail(error.status, str(error), "evaluate")

    def evaluate_accepted_worlds(self, dt, relevant=None, *, first=False):
        """Evaluate the accepted iterate with tangents and report world by world.

        Returns ``(energies, residual, failures)``; ``failures`` holds ``None``
        or ``(status, message)`` for each world. One world goes through
        :meth:`evaluate_accepted`, the entry tools observe and tests wrap;
        several worlds read the same packet world by world.

        ``first`` marks the step's first evaluation, whose failure may restart
        a world from the step start: each world's failure is then kept with
        its source in ``evaluation_failures``, and the failure of one world is
        taken back from the control record, where :meth:`evaluate_accepted`
        put it; the caller records it again or restarts.
        """
        solver = self.solver
        if not self._several and first:
            evaluated = self.evaluate_accepted(dt)
            if evaluated is None:
                self.evaluation_failures = [self.accepted_failure]
                return None, None, [solver._control.take()]
            self.evaluation_failures = [None]
            return (evaluated[0],), evaluated[1], [None]
        if not self._several:
            evaluated = self.evaluate_accepted(dt)
            if evaluated is None:
                control = solver._control
                return None, None, [(control.status, control.message)]
            return (evaluated[0],), evaluated[1], [None]
        energies, residual, _, failures = self.evaluate_worlds(
            solver._accepted, dt, build_tangent=True, relevant=relevant
        )
        if not all(failures):
            wp.copy(solver._accepted_r, residual)
        return energies, solver._accepted_r, failures

    def linearize_worlds(self, iteration):
        """Assemble and scale the tangent; return the scale and each world's failure (``None`` without one)."""
        solver = self.solver
        if not self._several:
            scale = self.linearize(iteration)
            control = solver._control
            return scale, [None if scale is not None else (control.status, control.message)]
        failures = [None] * self.worlds.count
        scale = solver._assemble(iteration, device_result=True, failures=failures)[1]
        return scale, failures

    def evaluate_trial_worlds(self, dt, relevant=None):
        """Evaluate the trial without tangents and report world by world.

        Returns the energies and, for each world, ``None`` or ``(status,
        message, concludes)``: a failure that concludes ends its world's step
        (a contact overflow), any other only rejects the world's trial at this
        step length. One world goes through :meth:`evaluate_trial`.
        """
        solver = self.solver
        if not self._several:
            trial = self.evaluate_trial(dt)
            control = solver._control
            if control.failed:
                return None, [(control.status, control.message, True)]
            if trial is None:
                # Rejected and recorded by ``trial_evaluation``.
                return None, [(solver.Status.NONFINITE, "Trial evaluation failed", False)]
            return (trial[0],), [None]
        energies, _, _, failures = self.evaluate_worlds(solver._trial, dt, build_tangent=False, relevant=relevant)
        overflow = solver.Status.CONTACT_OVERFLOW
        return energies, [None if failure is None else (*failure, failure[0] == overflow) for failure in failures]

    def searching_limits(self, limits, searching):
        """Return the host copy of the group limits with those of worlds that do not search replaced.

        The copy only names the limits in the records and must be
        representable; a world that failed may hold limits that are not
        finite. Its groups take the largest limit of the searching worlds. The
        device keeps every world's own limits, and the solve leaves such a
        world out.
        """
        if not self._several:
            return limits
        mine = {name: value for name, value in limits.items() if searching[int(name.split("/", 1)[0])]}
        largest = max(mine.values())
        return {name: mine.get(name, largest) for name in limits}

    def freeze_reference(self, residual):
        solver = self.solver
        solver._criterion.freeze_reference(residual)
        wp.copy(solver._reference_device, residual)
        return solver._reference_device

    def record_residual(self, energy, residual):
        solver = self.solver
        wp.copy(solver._stats_residual, residual)
        if self._several:
            # The residual holds every world's rows; one objective value would be that of one world.
            solver._variational.update(residual=solver._stats_residual)
        else:
            solver._variational.update(objective_total=energy, residual=solver._stats_residual)

    def linearize(self, iteration):
        """Assemble and scale the tangent; ``None`` when the assembly failed."""
        try:
            return self.solver._assemble(iteration, device_result=True)[1]
        except _StepFailure as error:
            return self._fail(error.status, str(error), "assemble")

    def _interaction_buffers(self):
        """Storage the interaction producers' ``magnitude`` and ``coordinates`` read inside problem graphs."""
        return [buffer for producer in self.producers for buffer in producer.graph_buffers(self.solver)]

    def coordinates(self):
        solver = self.solver

        def execute():
            for producer in self.producers:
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
        criterion.round(
            solver._linear.k_global_scalar_bsr,
            solver._coordinates,
            solver._complete_a,
            solver._linear._material_operator,
        )
        packet = iteration_device.assessment(solver, residual, reference)
        linear = packet[: len(self.blocks)]
        worst = packet["worst"][: len(criterion.rows.names)].astype(native, copy=False)
        limited = packet["limited"][: len(criterion.rows.names)]
        merit_square = native(packet["merit_square"][0])
        if not self._several and (not np.all(np.isfinite(worst)) or not np.isfinite(merit_square)):
            # With several worlds each world's conclusion says so, and a world that is not assessed any
            # more may hold anything.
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
        if self._several:
            # Each world's largest ratio, as the one world's ``convergence_ratio``.
            groups = criterion.rows.worlds
            self.world_ratios = np.array(
                [float(native(worst[groups == world].max(initial=0))) for world in range(self.worlds.count)]
            )
        if not self._several:
            # Group names repeat in every world: one dictionary would keep the last world's.
            solver._variational["convergence_groups"] = {
                group: {"ratio": float(value), "rounding_limited": int(count)}
                for group, value, count in zip(criterion.rows.names, worst, limited, strict=True)
            }
        # The conclusion, the merit and the limits of the next linear solve are the device's; the values
        # above are reported, not fed back.
        count = self.worlds.count
        conclusions = tuple(int(value) for value in packet["conclusion"][:count])
        merits = tuple(native(value) for value in packet["merit"][:count])
        limits = {name: native(packet["limit"][index]) for index, (name, _) in enumerate(self.blocks)}
        return Assessment(
            conclusions[0] == iteration_device.CONVERGED, merits[0], caps, limits, conclusions[0], conclusions, merits
        )

    def merit(self):
        solver, criterion = self.solver, self.solver._criterion
        criterion.assess(solver._complete_r)
        native = solver._numpy_dtype
        return native(np.sqrt(criterion.square_sum.numpy()[0] / native(max(1, criterion.tau.size))))

    def posterior_norms(self, error):
        return iteration_device.posterior(self.solver, error)

    def trial_summary(self, residual, effective):
        values = iteration_device.trial(self.solver, residual, effective)
        # Global statistics retain scaled motion; rigid groups report physical
        # COM/rotation increments, as in the existing publication contract.
        squares = np.where(self._step_physical, values[:, 3], values[:, 2])
        moved = np.sqrt(squares / np.maximum(self._group_sizes, 1))
        return values[0, 0], values[0, 1], moved

    def unrepresentable(self, effective, eps):
        return iteration_device.representable(self.solver, effective, eps)

    def trial_packet(self, residual, eps):
        """Decide the evaluated trial on the device and read the decision with one read.

        ``residual`` is the accepted residual; the trial residual and energy are
        the last evaluation's. The decision is also written to ``accept_mask``,
        so that :meth:`accept` copies the worlds that accepted, and an accepted
        world's stagnation flag is set from its step. That holds outside a step
        too: after a rejected decision :meth:`accept` copies nothing until the
        decision is forced or the next step resets the mask.
        """
        solver, criterion = self.solver, self.solver._criterion
        native = solver._numpy_dtype
        self._launch_domain(solver._accepted, solver._trial)
        criterion.assess(solver._complete_r)
        effective = self.difference(solver._accepted, solver._trial)
        packet = iteration_device.trial_packet(
            solver, residual, effective, eps, self.domain_flags, self.alpha, self.accept_mask
        )
        groups = len(self.blocks)
        values = packet[:groups, :5].astype(native)
        # Global statistics retain scaled motion; rigid groups report physical
        # COM/rotation increments, as in the existing publication contract.
        squares = np.where(self._step_physical, values[:, 3], values[:, 2])
        moved = np.sqrt(squares / np.maximum(self._group_sizes, 1))
        aggregate = self.solver._decisions.aggregate_host
        self.trials = []
        for world in range(self.worlds.count):
            row = dict(zip(iteration_device.TRIAL_COLUMNS, packet[groups + world], strict=True))
            self.trials.append(
                Trial(
                    status=int(row["status"]),
                    merit=native(row["merit"]),
                    slope=native(row["slope"]),
                    energy_noise=native(row["energy_noise"]),
                    residual_noise=native(row["residual_noise"]),
                    slope_noise=native(row["slope_noise"]),
                    armijo=bool(row["armijo"]),
                    resnorm=bool(row["resnorm"]),
                    improved=bool(row["improved"]),
                    moved=moved,
                    unrepresentable=not bool(row["unrepresentable"]),
                    slope_dot=values[aggregate[world], 0],
                    weighted=values[aggregate[world], 1],
                )
            )
        # The decision of world 0; ``trials`` keeps every world's. A world that is not deciding has a row
        # the device did not write.
        return self.trials[0]

    def force_limits(self, limits):
        """Replace the limits the next posterior check holds each group's direction to.

        For tests and tools that qualify a direction against their own limits.
        Only the posterior limits are replaced, not those the linear solve stops
        at, and they stay until the next assessment writes the device's limits
        again: inside a step that is after the remaining regularization retries
        of the same iterate, whose posterior checks would use them too.
        """
        solver = self.solver
        names = [name for name, _ in self.blocks]
        if not isinstance(limits, Mapping) or set(limits) != set(names):
            raise ValueError(f"Direction limits must name the groups {names}, got {limits!r}")
        solver._decisions.limits.assign(np.array([limits[name] for name in names], dtype=solver._numpy_dtype))

    def force_trial(self, trial, accepted, *, unrepresentable=None):
        """Replace the device's decision on the last trial, for tests and tools that steer the line search.

        A trial outside its chart stays rejected. ``unrepresentable`` also
        replaces whether no row moved by more than its rounding, which an
        accepted trial hands to the next assessment; a forced rejection leaves
        that flag as it was. Within the Newton loop the next assessment follows
        an acceptance, which writes the flag first. The final check of a step
        that stopped without an acceptance assesses once more and may then read
        a flag an earlier decision left; the flag only separates stagnation from
        the other unconverged conclusions, and that check uses convergence alone.
        Returns the trial as decided.
        """
        if not trial.inside:
            return trial
        accepted = bool(accepted)
        if unrepresentable is not None:
            trial = trial._replace(unrepresentable=bool(unrepresentable))
        self.accept_mask.fill_(int(accepted))
        if accepted:
            self.solver._decisions.small.fill_(int(trial.unrepresentable))
        if accepted == trial.accepted:
            return trial
        status = iteration_device.TRIAL_ACCEPTED if accepted else iteration_device.TRIAL_REJECTED
        return trial._replace(status=status, armijo=accepted, resnorm=accepted, improved=accepted)

    def candidate(self, alpha, dt):
        solver = self.solver
        self._set_timestep(dt)
        self.alpha.fill_(solver._dtype(alpha))

        def execute():
            for producer in self.producers:
                producer.candidate(solver, solver._accepted, solver._trial, solver._delta, alpha, dt)

        buffers = [
            *self._buffers(solver._accepted),
            *self._buffers(solver._trial),
            solver._delta,
            solver._cable_target_x,
            solver._cable_target_theta,
        ]
        solver._graphs.run("problem_candidate", (), buffers, execute)

    def trial_evaluation(self, dt):
        """Evaluate the trial without tangents; ``None`` when it failed and is rejected.

        A contact overflow is not a rejection: it raises.
        """
        solver = self.solver
        try:
            return self.evaluate(solver._trial, dt, build_tangent=False)
        except _StepFailure as error:
            if error.status == solver.Status.CONTACT_OVERFLOW:
                raise
            solver._variational["trials"].append({"accepted": False, "domain_failure": str(error)})
            return None

    def evaluate_trial(self, dt):
        """Evaluate the trial for the loop: a contact overflow is recorded in the control record."""
        try:
            return self.trial_evaluation(dt)
        except _StepFailure as error:
            return self._fail(error.status, str(error), "evaluate")

    def contact_geometry_failure(self, error, world=0):
        """Return whether a failed evaluation is only the shape-contact check rejecting sample geometry.

        The check must report invalid or uncertified sample geometry (codes 2 and 5) and nothing else: no
        other code among its reported codes (a nonfinite sample, a pool failure without a sample), no other
        failed check and a finite evaluation, including its reduced energy, whose finite terms can still
        overflow in their sum. Failures without a check source never qualify. Call it right after the
        failed evaluation: only then does the reduction hold that evaluation's result. It reads the
        reduction back only when every other condition holds; failed trials never call it. With several
        worlds ``error`` is the failure of ``world`` and everything is that world's own.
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
            and np.all(np.isfinite(self.energy_reduction.result.numpy()[world]))
        )

    def accept(self):
        """Copy the trial of every accepting world into the accepted iterate.

        The copy covers every state array and the step increments, so the
        accepted and trial objects keep their identity and their graph bindings.
        """
        solver = self.solver
        fields = solver._states.copy_fields(solver._trial, solver._accepted)
        fields.extend(
            (f"step.{index}", source, target, element_class)
            for index, (source, target, element_class) in enumerate(
                zip(solver._steps[id(solver._trial)], solver._steps[id(solver._accepted)], STEP_CLASSES, strict=True)
            )
        )
        if self._accept is None or not self._accept.matches(fields):
            self._accept = solver._states.worlds.plan(fields)
        accept = self._accept
        solver._graphs.run(
            "problem_accept", (), [*accept.buffers, self.accept_mask], lambda: accept.run(self.accept_mask)
        )

    def set_participation(self, worlds):
        """Let the next linear solves act on the given worlds only; ``None`` restores every world.

        The mask is written when it differs from what the device holds.
        """
        count = self.worlds.count
        values = (1,) * count if worlds is None else tuple(int(bool(value)) for value in worlds)
        if len(values) != count:
            raise ValueError(f"The participation has {len(values)} entries, expected one per world ({count})")
        if values != self._participation:
            self.solver._linear.participation.assign(np.array(values, dtype=np.int32))
            self._participation = values

    def refresh(self):
        """Refresh contact candidates; ``False`` when the refresh failed."""
        return self.refresh_worlds() is not None

    def refresh_worlds(self):
        """Refresh contact candidates and report world by world.

        Returns ``None`` when the refresh failed as a whole (the failure is
        recorded for the step, as :meth:`refresh` leaves it): for one world,
        or when no world of several is left with valid envelopes. Otherwise
        each world's failure, ``None`` or ``(status, message)``: a world
        whose contact envelopes or identities are invalid has no candidates,
        and its failure concludes it alone.
        """
        solver, count = self.solver, self.worlds.count
        if not solver._contact_spatial:
            return [None] * count
        try:
            solver._refresh_candidates()
        except _StepFailure as error:
            self._fail(error.status, str(error), "refresh")
            return None
        invalid = solver._contact.invalid_worlds if self._several else (False,) * count
        return [(solver.Status.NONFINITE, INVALID_ENVELOPE) if flag else None for flag in invalid]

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
            (self._world_flags(getattr(owner, name), name, single), statuses, message)
            for (owner, name, statuses, message), single in zip(self._check_bindings, self._check_single, strict=True)
        ]
        self.finite_values = [scalar_binding(owner, name) for owner, name in self._finite_bindings]
        self._evaluation_copies = copies

    def difference(self, accepted, trial):
        """Write actual tangent displacement through each owner's state geometry."""
        solver = self.solver

        def execute():
            for producer in self.owners:
                producer.difference(solver, accepted, trial, solver._effective_device)

        solver._graphs.run(
            "problem_difference",
            (),
            [*self._buffers(accepted), *self._buffers(trial), solver._effective_device],
            execute,
        )
        return solver._effective_device

    def domain(self, accepted, candidate):
        """Check all local charts and trial paths with one status read."""
        self._launch_domain(accepted, candidate)
        return not bool(self.domain_flags.numpy().any())

    def domain_worlds(self, accepted, candidate):
        """Check all local charts and trial paths; return whether each world stays inside (one status read)."""
        self._launch_domain(accepted, candidate)
        return [not bool(flag) for flag in self.domain_flags.numpy()]

    def _launch_domain(self, accepted, candidate):
        """Write the domain flag of every world without reading it."""
        solver = self.solver

        def execute():
            self.domain_flags.zero_()
            for producer in self.producers:
                producer.domain(solver, accepted, candidate, self.domain_flags)

        # The world arrays the domain kernels read join the key.
        solver._graphs.run(
            "problem_domain",
            (),
            [*self._buffers(accepted), *self._buffers(candidate), self.domain_flags, *self.worlds.buffers()],
            execute,
        )

    def _buffers(self, state):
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
            solver._cable_target_x,
            solver._cable_target_theta,
            solver._displacement(state),
            solver._theta_step(state),
            solver._joint_step(state),
            *solver._rigid_steps(state),
            *solver._root_steps(state),
        ]
        if self._state_fields is None:
            self._state_fields = tuple(
                name for name, value in vars(solver._accepted).items() if isinstance(value, wp.array)
            )
        for source in (state, solver._original):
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

    def _evaluate(self, state, dt, build_tangent):
        """Run the evaluation on the device and return its packet, one row per world, unread."""
        solver = self.solver
        self._set_timestep(dt)
        self._bind_evaluation()
        buffers = self._buffers(state)

        def owners():
            solver._complete_r.zero_()
            for producer in self.owners:
                producer.evaluate(solver, state, dt, solver._complete_r, build_tangent=build_tangent)

        reference = solver._contact_spatial and solver._contact._reference_mode
        parameters = (self.layout.identity, solver.precision.value, build_tangent, reference)
        solver._graphs.run("problem_owners", parameters, buffers, owners)
        for producer in self.interactions:
            producer.evaluate(solver, state, dt, solver._complete_r, build_tangent=build_tangent)

        # Rows carry their world; other registered values belong to the single world.
        row_world = self.worlds.world("row")
        finite_worlds = [row_world, row_world, *([self._single_world] * (len(self.finite_values) - 2))]
        energy_terms, energy_world = self.energy_terms.flatten(), self.energy_world

        def summarize():
            solver._complete_a.zero_()
            for producer in self.producers:
                producer.magnitude(solver, solver._complete_a)
            # Refresh packed views only after producers have written this evaluation.
            for source, target in self._evaluation_copies.values():
                wp.copy(target, source)
            offset = 0
            for energy, absolute in self.energies:
                wp.launch(
                    _energy_terms,
                    energy.size,
                    [energy, energy if absolute is None else absolute, absolute is not None, offset, self.energy_terms],
                    device=solver.model.device,
                )
                offset += energy.size
            self.energy_reduction.reduce(self.energy_terms)
            self.flags.zero_()
            for values, world in (*zip(self.finite_values, finite_worlds, strict=True), (energy_terms, energy_world)):
                wp.launch(_finite, values.size, [values, world, self.flags], device=solver.model.device)
            for index, (flags, _, _) in enumerate(self.checks, 1):
                wp.launch(_copy_flag, self.worlds.count, [flags, index, self.flags], device=solver.model.device)
            wp.launch(
                _pack_evaluation,
                self.evaluation_packet.shape,
                [self.energy_reduction.result, minimum, self.flags, self._tet_minimum, self.evaluation_packet],
                device=solver.model.device,
            )

        minimum = solver._tet.min_det_f
        result_buffers = [self.flags, self.energy_terms, *self.energy_reduction.buffers(), *self.finite_values]
        result_buffers.extend((minimum, self._tet_minimum, self.evaluation_packet))
        result_buffers.extend((row_world, self._single_world, energy_world))
        result_buffers.extend(array for pair in self._evaluation_copies.values() for array in pair)
        result_buffers.extend(values for pair in self.energies for values in pair if values is not None)
        result_buffers.extend(flags for flags, _, _ in self.checks)
        solver._graphs.run(
            "problem_summary", parameters, [*buffers, *result_buffers, *self._interaction_buffers()], summarize
        )
        return self.evaluation_packet

    def _inverted_tets(self, packet):
        """Per world: the tet with the smallest det F if the evaluation flagged an inverted tet, else -1."""
        result = np.full(self.worlds.count, -1, dtype=np.int64)
        if self._tet_check is not None:
            tets = packet[:, 3 + self.flags.shape[1] :]
            for world in range(self.worlds.count):
                if int(packet[world, 3 + self._tet_check]) == 1:
                    result[world] = int(np.argmin(tets[world])) if tets.shape[1] else 0
        return result

    def note_contacts(self, worlds):
        """Keep the contact counts of the last evaluation in the step's tally, for the worlds flagged."""
        counts = getattr(self.solver._contact, "world_counts", None)
        if counts is None:
            return
        control = self.solver._control
        for column, name in enumerate(("contact_used", "contact_requested", "contact_dropped", "contact_candidates")):
            control.note(name, worlds, counts[:, column])

    def _check_failure(self, flags, world=None, detail=True):
        """Return the failure of the first failed check among ``flags`` (one code per check), or ``None``.

        The failure names its source as ``_StepFailure`` describes: the check's
        binding, its code, the check's flag values and whether the finiteness
        flag or another check failed in the same evaluation. With ``world``,
        the flags are those of that world of several and the message describes
        it alone, as the message of the world by itself does. Without
        ``detail`` the message is left empty, the values are not given and
        nothing is read.
        """
        solver = self.solver
        for index, (source, statuses, message) in enumerate(self.checks, 1):
            if flags[index]:
                code = int(flags[index])
                source_of = {
                    "check": self._check_bindings[index - 1],
                    "code": code,
                    # The first failed check is reported; the finiteness flag and later checks may hide behind it.
                    "concurrent": bool(flags[0]) or int(np.count_nonzero(flags[1:])) > 1,
                }
                status = statuses.get(code, solver.Status.NONFINITE)
                if not detail:
                    return _StepFailure(status, "", **source_of)
                # A check may give its own flag values (the contact geometry check: code, sample, codes
                # reported), from the code the packet brought; its message is then formed from them.
                provider = getattr(message, "values", None)
                if provider is not None:
                    values = provider(source, world, code)
                    return _StepFailure(status, message(source, world, values), values=values, **source_of)
                if world is not None:
                    # The world's own code; a callable message reads its detail.
                    text = message(source, world) if callable(message) else f"{message}: {[code]}"
                    return _StepFailure(status, text, values=(code,), **source_of)
                values = tuple(int(value) for value in source.numpy())
                # A callable message reads its own failure detail (only on this failure path).
                text = message(source) if callable(message) else f"{message}: {list(values)}"
                return _StepFailure(status, text, values=values, **source_of)
        return None

    def evaluate(self, state, dt, *, build_tangent):
        """Evaluate E, r and, with ``build_tangent``, the tangent data of ``state``.

        Raises:
            _StepFailure: A check failed or a value is not finite, in any world.
        """
        solver = self.solver
        # The only read of an evaluation; a failure message reads the flagged check's own array as well.
        packet = self._evaluate(state, dt, build_tangent).numpy()
        self.inverted_tet = self._inverted_tets(packet)
        native = solver._numpy_dtype
        flags = self._flagged(packet[:, 3 : 3 + self.flags.shape[1]].astype(np.int32))
        failure = self._check_failure(flags)
        if failure is not None:
            raise failure
        energy, absolute = native(packet[0, 0]), native(packet[0, 1])
        if flags[0] or not np.isfinite(energy) or not np.isfinite(absolute):
            raise _StepFailure(solver.Status.NONFINITE, "Nonfinite coupled E/r")
        self._finish_evaluation(state, packet)
        return energy, solver._complete_r, absolute

    def evaluate_worlds(self, state, dt, *, build_tangent, relevant=None):
        """Evaluate as :meth:`evaluate` does and report world by world instead of raising.

        Returns ``(energies, residual, absolutes, failures)``: each world's
        energy and absolute energy, the residual of all rows, and ``None`` or
        ``(status, message)`` for each world. ``relevant`` names the worlds
        whose failure the caller acts on; the message of any other world is
        left empty, so that a world that has its conclusion costs no read.
        """
        solver = self.solver
        # The only read of an evaluation, as in :meth:`evaluate`.
        packet = self._evaluate(state, dt, build_tangent).numpy()
        # The smallest det F of every world in this evaluation, failed worlds included.
        self.min_det_f = packet[:, 2].copy()
        self.inverted_tet = self._inverted_tets(packet)
        native = solver._numpy_dtype
        energies, absolutes = packet[:, 0].astype(native), packet[:, 1].astype(native)
        failures = []
        # Each world's failure with its source (``_check_failure``), for the restart of the step's first evaluation.
        self.evaluation_failures = sources = []
        for world in range(self.worlds.count):
            flags = packet[world, 3 : 3 + self.flags.shape[1]].astype(np.int32)
            failure = self._check_failure(flags, world, detail=relevant is None or bool(relevant[world]))
            if failure is None and (flags[0] or not np.isfinite(energies[world]) or not np.isfinite(absolutes[world])):
                failure = _StepFailure(solver.Status.NONFINITE, "Nonfinite coupled E/r")
            sources.append(failure)
            failures.append(None if failure is None else (failure.status, str(failure)))
        if not all(failures):
            self._finish_evaluation(state, packet)
        return energies, solver._complete_r, absolutes, failures

    def _finish_evaluation(self, state, packet):
        """Keep what a successful evaluation leaves for the step's records and the next phases."""
        solver = self.solver
        native = solver._numpy_dtype
        solver._metrics["min_det_f"] = float(packet[:, 2].min())
        if self._tet_minimum.size and not self._several:
            # Several tets: the min det F of each tet k (diagnostic) came with the packet. With several
            # worlds it is not kept: one tuple would be that of one world.
            tets = native(packet[0, 3 + self.flags.shape[1] :])
            solver._variational["per_tet_min_det_f"] = tuple(float(value) for value in tets)
        solver._current_state = state
        solver._settle_cable_gauges()
