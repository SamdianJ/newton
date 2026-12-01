# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared layouts, capacities, configuration and results for linear solves."""

import enum
import functools
import itertools
from dataclasses import dataclass

import numpy as np


class MonolithicLinearStatus(enum.IntEnum):
    SUCCESS = 0
    INVALID_ARGUMENT = 1
    STALE_GENERATION = 2
    TRIPLET_INDEX_OUT_OF_RANGE = 3
    GLOBAL_TRIPLET_OVERFLOW = 4
    INTERNAL_TRIPLET_OVERFLOW = 5
    CONTACT_FACTOR_OVERFLOW = 6
    NONFINITE_CONTRIBUTION = 7
    INVALID_CONTACT_WEIGHT = 8
    BSR_BUILD_FAILURE = 9
    INVALID_DIAGONAL = 10
    PRECONDITIONER_NOT_FACTORED = 11
    NON_POSITIVE_PIVOT = 12
    NON_POSITIVE_CURVATURE = 13
    NEAR_ZERO_CURVATURE = 14
    NON_POSITIVE_PRECONDITIONED_RESIDUAL = 15
    NONFINITE_ITERATION = 16
    MAX_ITERATIONS = 17


class MonolithicPcgWarmStart(enum.IntEnum):
    ZERO = 0
    SAME_GENERATION = 1


class MonolithicContactFactorKind(enum.IntEnum):
    """Private scalar factor tags for normal and tangential contributions."""

    NONE = 0
    NORMAL = 1
    TANGENT = 2


@dataclass(frozen=True, slots=True)
class MonolithicPcgConfig:
    maximum_iterations: int
    true_residual_interval: int
    linear_tolerance: float
    residual_floor_global: float
    residual_floor_q: float
    residual_floor_x: float
    residual_replacement_threshold: float = 0.1
    """Relative gap threshold for replacing recursive residual with true residual.
    Replace when max(eta_global, eta_q, eta_x) >= threshold, where each eta is
    ||gap||_block / max(||r_true||_block, floor_block). Checking per-block drift
    prevents articulation drift from being masked by larger deformable residuals.
    Default 0.1 (replace when any block drifts >= 10%). Set to 0.0 for always-replace."""
    linear_absolute_tolerance: float = 1.0e-6
    """Absolute scaled residual norm tolerance for every block.
    The nonlinear solver sets it to the largest group limit, so each group stops at its own limit."""
    residual_norm_limits: tuple[float, float, float] | None = None
    """Optional outer-solve caps on global/q/x scaled L2 residuals, applied after rtol/atol.
    None leaves standalone PCG acceptance unchanged. These are per-solve numeric data."""
    group_norm_limits: tuple[float, ...] | None = None
    """Private outer-solve caps ordered by the complete actor convergence groups."""
    group_residual_floors: tuple[float, ...] | None = None
    """Explicit floors in each group's units, required with material layouts."""

    def __post_init__(self):
        for values in (self.group_norm_limits, self.group_residual_floors):
            if values is None:
                continue
            if not isinstance(values, tuple) or not values:
                raise ValueError("Group residual limits/floors must be a nonempty tuple")
            for limit in values:
                if (
                    isinstance(limit, (bool, np.bool_))
                    or not isinstance(limit, (int, float, np.integer, np.floating))
                    or not np.isfinite(limit)
                    or not float(np.finfo(np.float32).smallest_subnormal) <= limit <= float(np.finfo(np.float32).max)
                ):
                    raise ValueError("Group residual limits/floors must be positive and finite in float32")
        if self.residual_norm_limits is not None:
            if not isinstance(self.residual_norm_limits, tuple) or len(self.residual_norm_limits) != 3:
                raise ValueError("residual_norm_limits must be a global/q/x tuple")
            for limit in self.residual_norm_limits:
                if (
                    isinstance(limit, (bool, np.bool_))
                    or not isinstance(limit, (int, float, np.integer, np.floating))
                    or not np.isfinite(limit)
                    or not float(np.finfo(np.float32).smallest_subnormal) <= limit <= float(np.finfo(np.float32).max)
                ):
                    raise ValueError("residual_norm_limits must be positive and finite in float32")
        value = self.linear_absolute_tolerance
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value < 0
            or value > float(np.finfo(np.float32).max)
            or (0 < value < np.finfo(np.float32).smallest_subnormal)
        ):
            raise ValueError("linear_absolute_tolerance must be nonnegative and representable in float32")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in (self.maximum_iterations, self.true_residual_interval)
        ):
            raise ValueError("PCG iteration counts must be positive integers")
        positive = (self.linear_tolerance, self.residual_floor_global, self.residual_floor_q, self.residual_floor_x)
        if any(
            not np.isfinite(value)
            or value < np.finfo(np.float32).smallest_subnormal
            or value > np.finfo(np.float32).max
            for value in positive
        ) or not (
            np.isfinite(self.residual_replacement_threshold)
            and 0 <= self.residual_replacement_threshold <= np.finfo(np.float32).max
        ):
            raise ValueError("PCG tolerances must be finite with positive residual floors")


@functools.lru_cache(maxsize=16)
def _world_groups(layout):
    """Group table of a layout, kept: every user of a batch's layout asks for it and it grows with the worlds."""
    return layout._build_world_groups()


@dataclass(frozen=True, slots=True)
class MonolithicLinearLayout:
    q_dof_count: int
    dynamic_particle_count: int
    q_scalar_offset: int = 0
    tet_scalar_offset: int | None = None
    identity: str = ""
    actor_ranges: tuple[tuple[str, int, int], ...] = ()
    rigid_ranges: tuple[tuple[int, int], ...] = ()
    material_ranges: tuple[tuple[str, int, int, int, int], ...] = ()
    # World segment boundaries: world w owns scalar rows [world_segments[w], world_segments[w + 1]).
    world_segments: tuple[int, ...] = ()
    articulation_ranges: tuple[tuple[int, int, int], ...] = ()
    # Per world, the source identity of its first articulation and the base of its rigid identities: an actor's
    # group is named by its identity less its world's base, as in a layout of that world alone. Empty: no bases.
    world_bases: tuple[tuple[int, int], ...] = ()
    # World of each actor range, from a table of several worlds; empty: an actor's world is that of its rows.
    actor_worlds: tuple[int, ...] = ()

    def __post_init__(self):
        # The layout is compared, hashed and kept as a key: its ranges are tuples whatever they were given as.
        for name in ("actor_ranges", "rigid_ranges", "material_ranges", "articulation_ranges", "world_bases"):
            object.__setattr__(self, name, tuple(tuple(item) for item in getattr(self, name)))
        object.__setattr__(self, "actor_worlds", tuple(int(world) for world in self.actor_worlds))
        for value in (self.q_dof_count, self.dynamic_particle_count, self.q_scalar_offset, self.x_scalar_offset):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or not 0 <= value < 2**31
            ):
                raise ValueError("Layout counts and offsets must be nonnegative int32 integers")
        if self.scalar_dof_count >= 2**31:
            raise ValueError("Actor layout capacity exceeds int32")
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value < 2**31
            for pair in self.rigid_ranges
            for value in pair
        ) or len({source for source, _ in self.rigid_ranges}) != len(self.rigid_ranges):
            raise ValueError("Rigid ranges require unique nonnegative int32 source identities")
        if not self.actor_ranges:
            object.__setattr__(
                self,
                "actor_ranges",
                (
                    ("articulation", self.q_scalar_offset, self.q_dof_count),
                    ("tet", self.x_scalar_offset, 3 * self.dynamic_particle_count),
                ),
            )
        if not self.articulation_ranges:
            object.__setattr__(
                self,
                "articulation_ranges",
                tuple(
                    (i, start, count)
                    for i, (kind, start, count) in enumerate(self.actor_ranges)
                    if kind == "articulation" and count
                ),
            )
        if (
            any(
                isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 0 <= v < 2**31
                for block in self.articulation_ranges
                for v in block
            )
            or sum(count for _, _, count in self.articulation_ranges) != self.q_dof_count
            or len({source for source, _, _ in self.articulation_ranges}) != len(self.articulation_ranges)
            or sorted((start, count) for _, start, count in self.articulation_ranges)
            != sorted((start, count) for kind, start, count in self.actor_ranges if kind == "articulation" and count)
        ):
            raise ValueError("Articulation ranges require unique identities and exact actor blocks")
        cursor = 0
        for _, start, count in sorted(self.actor_ranges, key=lambda item: item[1]):
            if count < 0 or start != cursor:
                raise ValueError("Actor ranges must partition the scalar layout")
            cursor += count
        if cursor != self.scalar_dof_count:
            raise ValueError("Actor ranges must partition the scalar layout")
        if not self.world_segments:
            object.__setattr__(self, "world_segments", (0, self.scalar_dof_count))
        object.__setattr__(self, "world_segments", tuple(int(value) for value in self.world_segments))
        boundaries = {0, *(start + count for _, start, count in self.actor_ranges)}
        segments = self.world_segments
        if (
            len(segments) < 2
            or segments[0] != 0
            or segments[-1] != self.scalar_dof_count
            or (
                any(end <= start for start, end in itertools.pairwise(segments))
                if self.scalar_dof_count
                else segments != (0, 0)
            )
            or not set(segments) <= boundaries
        ):
            raise ValueError("World segments must partition the scalar layout at actor boundaries")
        if self.world_bases and (
            len(self.world_bases) != len(self.world_segments) - 1
            or any(len(bases) != 2 or min(bases) < 0 for bases in self.world_bases)
        ):
            raise ValueError("World bases require a nonnegative articulation and rigid base for every world")
        if self.actor_worlds:
            worlds = len(self.world_segments) - 1
            if len(self.actor_worlds) != len(self.actor_ranges) or any(
                not 0 <= world < worlds
                or not self.world_segments[world] <= start <= start + count <= self.world_segments[world + 1]
                for world, (_, start, count) in zip(self.actor_worlds, self.actor_ranges, strict=False)
            ):
                raise ValueError("Actor worlds require the world of every actor range, whose rows lie in that world")
        if sorted((start, count) for kind, start, count in self.actor_ranges if kind == "rigid") != sorted(
            (start, 6) for _, start in self.rigid_ranges
        ):
            raise ValueError("Rigid ranges must match six-dimensional actor blocks")
        identities = set()
        for kind, source, start, xyz, theta in self.material_ranges:
            if (
                kind not in ("cloth", "cable")
                or (kind, source) in identities
                or any(
                    isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not 0 <= v < 2**31
                    for v in (source, start, xyz, theta)
                )
                or xyz % 3
                or (kind == "cloth" and theta)
            ):
                raise ValueError("Material ranges require unique owners and exact xyz/theta counts")
            identities.add((kind, source))
        if sorted(
            (kind, start, count) for kind, start, count in self.actor_ranges if kind in ("cloth", "cable")
        ) != sorted((kind, start, xyz + theta) for kind, _, start, xyz, theta in self.material_ranges):
            raise ValueError("Material ranges must match actor blocks")

    @classmethod
    def from_actors(cls, table):
        """Derive the supported linear view without imposing an actor order.

        A table of several worlds gives the ranges of every world in turn: world w owns the rows
        ``[w * n, (w + 1) * n)`` and holds there the layout of the template world.
        """
        arms = [actor for actor in table.actors if actor.kind == "articulation"]
        tets = list(table.tets)
        worlds = table.world_count
        per_world = len(tets) // worlds
        # The tet actors of a world share one row range: contiguous, in ascending tet number k.
        for world in range(worlds):
            group = tets[world * per_world : (world + 1) * per_world]
            for k, tet in enumerate(group):
                if tet.source_index != world * per_world + k or (
                    k and tet.dof_start != group[k - 1].dof_start + group[k - 1].dof_count
                ):
                    raise ValueError("Tet actors must be contiguous rows in ascending tet order")
        if len(tets) != worlds * per_world:
            raise ValueError("Tet actors must be contiguous rows in ascending tet order")
        arm = next(iter(arms), None)
        tet_start, tet_rows = table.tet_rows
        return cls(
            sum(a.dof_count for a in arms),
            tet_rows // 3,
            0 if arm is None else arm.dof_start,
            tet_start,
            table.identity,
            tuple((actor.kind, actor.dof_start, actor.dof_count) for actor in table.actors),
            tuple((actor.source_index, actor.dof_start) for actor in table.actors if actor.kind == "rigid"),
            tuple(
                (a.kind, a.source_index, a.dof_start, 3 * len(a.dynamic_particle_indices), len(a.free_theta_indices))
                for a in table.actors
                if a.kind in ("cloth", "cable")
            ),
            world_segments=() if worlds == 1 else tuple(range(0, table.scalar_dof_count + 1, table.world_rows)),
            articulation_ranges=tuple((a.source_index, a.dof_start, a.dof_count) for a in arms),
            world_bases=table.world_bases,
            actor_worlds=table.actor_world,
        )

    @property
    def q_matrix_shape(self):
        """Dense single-tree view, or packed independent blocks for multiple trees."""
        return (
            (self.q_dof_count, self.q_dof_count)
            if len(self.articulation_ranges) <= 1
            else (sum(count * count for _, _, count in self.articulation_ranges), 1)
        )

    @property
    def q_blocks(self):
        """Global row start, DoF count and packed matrix offset for each tree."""
        offset, blocks = 0, []
        for _, start, count in self.articulation_ranges:
            blocks.append((start, count, offset))
            offset += count * count
        return tuple(blocks)

    def articulation_indices(self):
        """Return all mechanical rows in the packed tree order."""
        return np.array(
            [row for _, start, count in self.articulation_ranges for row in range(start, start + count)], dtype=np.int32
        )

    @property
    def x_scalar_offset(self) -> int:
        return self.q_dof_count if self.tet_scalar_offset is None else self.tet_scalar_offset

    def tet_row_step(self):
        """Return ``(P, gap)``: dynamic particle ``p`` holds the rows from ``x_scalar_offset + 3 * p + (p // P) * gap``.

        One block of tet rows gives ``(max(particles, 1), 0)``. In a layout of
        several worlds with tets, every world holds the tet rows of its ``P``
        particles at the same place among its rows, and ``gap`` is the number
        of rows from the end of one world's tet rows to the start of the next
        world's.

        Raises:
            ValueError: The tet rows of the worlds are not equal blocks at equal distances.
        """
        count = self.dynamic_particle_count
        blocks = []
        for start, rows in sorted((start, rows) for kind, start, rows in self.actor_ranges if kind == "tet" and rows):
            if blocks and blocks[-1][0] + blocks[-1][1] == start:
                blocks[-1][1] += rows
            else:
                blocks.append([start, rows])
        if len(blocks) <= 1:
            return (max(count, 1), 0)
        first, rows = blocks[0]
        stride = blocks[1][0] - first
        if (
            first != self.x_scalar_offset
            or rows % 3
            or rows * len(blocks) != 3 * count
            or any(block != [first + k * stride, rows] for k, block in enumerate(blocks))
        ):
            raise ValueError(
                "Tet rows in separate blocks must be equal blocks at equal distances, the first at the tet "
                f"offset {self.x_scalar_offset}; found (start, rows) {[tuple(block) for block in blocks]} for "
                f"{count} dynamic particles"
            )
        return (rows // 3, stride - rows)

    def particle_rows(self):
        """Return the first scalar row of every dynamic particle, in particle order."""
        size, gap = self.tet_row_step()
        particles = np.arange(self.dynamic_particle_count)
        return (self.x_scalar_offset + 3 * particles + (particles // size) * gap).astype(np.int32)

    @property
    def world_count(self) -> int:
        return len(self.world_segments) - 1

    def _actor_groups(self, actors, trees, bases=(0, 0)):
        """Name the residual groups of ``actors``; ``trees`` is the number of articulations among them.

        ``bases`` are the articulation and rigid identity bases of the actors' world: names carry the identity
        an actor has in a layout of its world alone.
        """
        groups = []
        rigid_ids = {start: source - bases[1] for source, start in self.rigid_ranges}
        material_ids = {(kind, start): (source, xyz, theta) for kind, source, start, xyz, theta in self.material_ranges}
        arm_ids = {start: source - bases[0] for source, start, _ in self.articulation_ranges}
        # One tet keeps the group "tet"; several are named by tet number k (their order among ``actors``).
        multiple_tets = sum(kind == "tet" for kind, _, _ in actors) > 1
        tet_number = 0
        for kind, start, count in actors:
            if kind == "rigid":
                groups.extend(
                    ((f"rigid_{rigid_ids[start]}_t", start, 3), (f"rigid_{rigid_ids[start]}_r", start + 3, 3))
                )
            elif kind in ("cloth", "cable") and count:
                source, xyz, theta = material_ids[kind, start]
                if xyz:
                    groups.append((f"{kind}_{source}_x", start, xyz))
                if theta:
                    groups.append((f"{kind}_{source}_theta", start + xyz, theta))
            elif kind == "articulation" and count and trees > 1:
                groups.append((f"articulation_{arm_ids[start]}", start, count))
            elif kind == "tet" and multiple_tets:
                if count:
                    groups.append((f"tet_{tet_number}_x", start, count))
                tet_number += 1
            elif count:
                groups.append((kind, start, count))
        return groups

    @property
    def groups(self) -> tuple[tuple[str, int, int], ...]:
        """Return the global group followed by each nonempty actor range."""
        trees = len({start for _, start, _ in self.articulation_ranges})
        return (("global", 0, self.scalar_dof_count), *self._actor_groups(self.actor_ranges, trees))

    @property
    def world_groups(self) -> tuple[tuple[int, str, int, int], ...]:
        """Return the residual groups world by world, as ``(world, name, start, count)``.

        Each world contributes the group of all its rows, named ``"global"``,
        followed by its actor groups, named as in a layout of that world alone:
        a world with one articulation calls it ``"articulation"``, and its tets
        are numbered from 0. A group has the same position within its world in
        a batch and alone. For one world this is :attr:`groups` with world 0.

        A tet without rows still counts in the numbering of its world, as in
        :attr:`groups`. A layout made from an actor table of several worlds
        knows the world of every actor. Otherwise a tet without rows has
        nothing to place it: inside a world's rows it belongs to that world,
        and at the end of the layout to the last one; where two worlds meet,
        its world cannot be told and the table is refused.
        """
        return _world_groups(self)

    def _build_world_groups(self):
        table, end = [], self.scalar_dof_count
        inner = set(self.world_segments[1:-1])
        for index, (kind, start, count) in enumerate(self.actor_ranges):
            if kind == "tet" and not count and start in inner and not self.actor_worlds:
                raise ValueError(
                    f"Actor {index} is a tet without rows at row {start}, where two worlds meet: "
                    "its world cannot be told from its rows"
                )
        for world, (first, last) in enumerate(itertools.pairwise(self.world_segments)):
            if self.actor_worlds:
                actors = [
                    actor
                    for actor, owner in zip(self.actor_ranges, self.actor_worlds, strict=True)
                    if owner == world and (actor[2] or actor[0] == "tet")
                ]
            else:
                actors = [
                    (kind, start, count)
                    for kind, start, count in self.actor_ranges
                    if (first <= start < last or (not count and start == last == end)) and (count or kind == "tet")
                ]
            trees = len({start for _, start, _ in self.articulation_ranges if first <= start < last})
            bases = self.world_bases[world] if self.world_bases else (0, 0)
            table.append((world, "global", first, last - first))
            table.extend((world, *group) for group in self._actor_groups(actors, trees, bases))
        return tuple(table)

    def indices(self, kind, source_index=None):
        """Return local-to-global scalar rows for one supported actor type."""
        if kind in ("cloth", "cable"):
            matches = [
                (start, xyz + theta)
                for k, source, start, xyz, theta in self.material_ranges
                if k == kind and (source_index is None or source == source_index)
            ]
            if len(matches) != 1:
                raise ValueError("Material indices require one unambiguous actor")
            start, count = matches[0]
        elif kind == "articulation":
            matches = [
                (start, count)
                for source, start, count in self.articulation_ranges
                if source_index is None or source == source_index
            ]
            if not matches and not self.q_dof_count and source_index is None:
                return np.empty(0, dtype=np.int32)
            if len(matches) != 1:
                raise ValueError("Articulation indices require one unambiguous actor")
            start, count = matches[0]
        elif kind == "tet":
            # The three rows of every dynamic particle, from the one table that places them: one block, or every
            # world's block in turn.
            return (self.particle_rows()[:, None] + np.arange(3, dtype=np.int32)).reshape(-1)
        else:
            raise ValueError(f"Unsupported actor kind: {kind}")
        return np.arange(start, start + count, dtype=np.int32)

    @property
    def scalar_dof_count(self) -> int:
        return (
            self.q_dof_count
            + 3 * self.dynamic_particle_count
            + 6 * len(self.rigid_ranges)
            + sum(xyz + theta for _, _, _, xyz, theta in self.material_ranges)
        )


@dataclass(frozen=True, slots=True)
class MonolithicLinearCapacities:
    global_scalar_triplet_count: int
    internal_mat33_triplet_count: int
    contact_factor_count: int
    pcg_max_iterations: int
    pcg_true_residual_check_count: int

    def __post_init__(self):
        for value in (
            self.global_scalar_triplet_count,
            self.internal_mat33_triplet_count,
            self.contact_factor_count,
            self.pcg_max_iterations,
            self.pcg_true_residual_check_count,
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or not 0 <= value < 2**31
            ):
                raise ValueError("Capacities must be nonnegative int32 integers")

    @classmethod
    def for_p1(cls, layout, *, tet_count, static_pair_count, friction, pcg_max_iterations):
        """Bound P1 storage arithmetically before allocating contact physics.

        Each pair has three history slots and each slot has one normal factor
        plus two tangential factors when friction is enabled. Python integer
        arithmetic avoids overflow before the final int32 capacity check.
        """
        counts = (layout.q_dof_count, layout.dynamic_particle_count, tet_count, static_pair_count, pcg_max_iterations)
        if type(friction) is not bool or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 0 for v in counts
        ):
            raise ValueError("P1 capacity counts must be nonnegative integers and friction must be bool")
        q, n, t, pairs, iterations = map(int, counts)
        factors = 3 * pairs * (3 if friction else 1)
        internal = n + 16 * t
        return cls(q * q + 9 * internal + factors * (q + 9) ** 2, internal, factors, iterations, iterations + 2)


@dataclass(frozen=True, slots=True)
class MonolithicLinearGeneration:
    step_index: int
    nonlinear_iteration: int
    contact_generation: int
    assembly_sequence: int
    config_generation: int = 0
    history_epoch: int = 0


@dataclass(frozen=True, slots=True)
class MonolithicLinearSolveResult:
    status: MonolithicLinearStatus
    generation: MonolithicLinearGeneration
    iterations: int
    true_residual_checks: int
    residual_replacements: int
    rho: float
    rho_q: float
    rho_x: float
    warm_start: MonolithicPcgWarmStart | None = None
    checkpoint_history: tuple[tuple[int, tuple[float, ...]], ...] = ()
    """Diagnostic observation only: (slot, true-residual norm per convergence group) at each checkpoint."""

    pcg_policy: str = "dynamic_smart_restart_v2"
    scheduled_slots: int = 0
    converged_at_slot: int = -1
    last_checked_slot: int = -1
    failure_slot: int = -1
    residual_current: bool = False
    output_valid: bool = False
    checkpoint_ratios: tuple[float, float, float] = (float("nan"),) * 3
    prepare_seconds: float = 0.0
    capture_seconds: float = 0.0
    graph_rebuilt: bool = False
    world_results: tuple = ()
    """The PCG result of every world of a layout of several worlds; empty for one world.

    The other fields then summarize the worlds the solve was asked for: the
    status is that of the first that did not succeed, counts and slots are the
    largest over them, and the output is valid only if every one's is.
    """

    entered: bool = True
    """Whether any world took part in the solve; a world whose scaling or factorization had failed
    does not, and its status is that failure."""


@dataclass(frozen=True, slots=True)
class MonolithicLinearBuildResult:
    status: MonolithicLinearStatus
    generation: MonolithicLinearGeneration
    global_triplet_count: int
    internal_triplet_count: int
    contact_factor_count: int
    global_nnz: int
    internal_nnz: int


@dataclass(frozen=True, slots=True)
class MonolithicDenseLinearOracle:
    raw_matrix: np.ndarray
    dynamic_diagonal: np.ndarray | None = None
    scale: np.ndarray | None = None
    regularized_matrix: np.ndarray | None = None
    scaled_matrix: np.ndarray | None = None
