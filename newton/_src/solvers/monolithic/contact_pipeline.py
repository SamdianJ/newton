# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pooled contact adapter and the production spatial objective built on it.

The complete-candidate pooled objective is an offline audit oracle; the solver
always constructs the spatial objective.
"""

import warnings
from typing import Any

import numpy as np
import warp as wp

from . import state_checks
from .contact import ContactObjective
from .contact_batch import _ContactBatch
from .contact_pool import _CONTACT_WORKERS, _all_worlds_failed
from .contact_spatial import _ContactSpatial
from .segment_graph import _SegmentGraphCache

# Contact samples per batch on every device; CUDA geometry needs more than one row-reduction block.
CONTACT_BATCH_CAPACITY = 8192


@wp.func
def _set_worlds(status: wp.array[int], code: int):
    for world in range(status.shape[0]):
        status[world] = code


@wp.kernel
def _reserve_pool_triplets(records: Any, flags: wp.array[int], triplets: Any, base: wp.array[int]):
    base[0] = -1
    if triplets.active_token[0] != triplets.token:
        _set_worlds(triplets.status, 2)
        return
    # A refusal is that of every world: the pool appends the entries of all of them at once.
    code = int(0)
    if records.triplet_count[0] < 0 or records.triplet_count[0] > records.triplet_values.shape[0]:
        code = 1
    elif triplets.count[0] < 0 or triplets.count[0] > triplets.capacity - records.triplet_count[0]:
        code = 4
    if code != 0:
        _set_worlds(triplets.status, code)
    # A world whose contact failed has no tangent: its assembly fails as it does alone, whether or not the
    # append is refused for the entry count or for room (a stale token, above, is every world's). Whatever
    # the pool holds on its rows is zero.
    for world in range(triplets.status.shape[0]):
        if records.flags[world] != 0 or flags[world] != 0:
            triplets.status[world] = 7
    # Worlds whose assembly failed, here or elsewhere, do not keep the others' contact entries out; after
    # a refusal no world is left.
    if not _all_worlds_failed(triplets.status):
        base[0] = triplets.count[0]
        triplets.count[0] += records.triplet_count[0]


@wp.kernel
def _copy_pool_triplets(records: Any, triplets: Any, base: wp.array[int], workers: int):
    i = wp.tid()
    if base[0] < 0:
        return
    while i < records.triplet_count[0]:
        triplets.rows[base[0] + i] = records.triplet_rows[i]
        triplets.columns[base[0] + i] = records.triplet_columns[i]
        # The values of a void world are zero in the pool's records already.
        triplets.values[base[0] + i] = records.triplet_values[i]
        if workers >= records.triplet_count[0] - i:
            break
        i += workers


@wp.kernel
def _pool_counts(records: Any, candidates: wp.array[int], packet: wp.array[int]):
    # Seven totals, then four counts of every world: used, requested and dropped in the pool's own units
    # (what a world requests is compared with its share of the capacity; what it drops are contacts), and
    # the candidates selected for the world (-1 without a selection).
    packet[0] = records.count[0]
    used, requested, dropped = int(0), int(0), int(0)
    for world in range(records.flags.shape[0]):
        used += records.used[world]
        requested += records.requested[world]
        dropped += records.dropped[world]
        packet[7 + 4 * world] = records.used[world]
        packet[8 + 4 * world] = records.requested[world]
        packet[9 + 4 * world] = records.dropped[world]
        packet[10 + 4 * world] = -1
        if world < candidates.shape[0]:
            packet[10 + 4 * world] = candidates[world]
    packet[1] = used
    packet[2] = requested
    packet[3] = dropped
    packet[4] = records.support_count[0]
    packet[5] = records.factor_count[0]
    packet[6] = records.triplet_count[0]


@wp.kernel
def _world_candidates(
    identities: wp.array[wp.uint64], count: wp.array[int], identity_world: wp.array[int], counts: wp.array[int]
):
    """Count the selected candidates of every world (integer sums, whatever the order of the threads)."""
    i = wp.tid()
    if i < count[0]:
        wp.atomic_add(counts, identity_world[int(identities[i])], 1)


@wp.kernel
def _world_overflow(records: Any, query_dropped: wp.array[wp.int64], flags: wp.array[int]):
    """Flag the worlds whose evaluation is incomplete: contacts dropped by the pool or candidates by the query."""
    world = wp.tid()
    code = int(0)
    if records.dropped[world] != 0:
        code = 1
    if query_dropped.shape[0] != 0 and query_dropped[world] != wp.int64(0):
        code = 1
    flags[world] = code


@wp.kernel
def _publish_pool_joint_force(rows: wp.array[int], residual: wp.array[Any], result: wp.array[Any]):
    i = wp.tid()
    result[i] = type(result[0])(0)
    if rows[i] >= 0:
        result[i] = -residual[rows[i]]


class _PooledContactObjective(ContactObjective):
    """Connect bounded native generation to the actual coupled solver, without spatial clipping.

    Construction uses only validated compact metadata. The solver initializes
    a full-support resource bound before allocating its linear workspace.
    Appending COO is deliberately outside overwrite-only graph capture.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._evaluated = False
        self.evaluation_generation = 0
        self.candidate_generation = 0
        self._assembled_generation = -1
        self._last_assembly = None
        self._tainted = False
        self._warned = False
        #: With several worlds, one flag per world: its last evaluation dropped contacts or candidates.
        self.overflow = None

    def initialize_pool(self, factor_capacity, *, use_cuda_graph):
        actors = self.actor_samples.actors
        # Chunked reductions follow the batch size, so every device uses the
        # same one; the resource identity, and checkpoints, are then portable.
        self._batch = _ContactBatch(
            self,
            batch_capacity=min(self.count, CONTACT_BATCH_CAPACITY),
            capacity=None,
            contact_factor_capacity=factor_capacity,
            use_cuda_graph=use_cuda_graph,
        )
        self.pool = self._batch.pool
        self.triplet_capacity = self.pool.triplet_capacity
        self._append_base = wp.zeros(1, dtype=int, device=self.model.device)
        self._packet = wp.zeros(7 + 4 * self.pool.world_count, dtype=int, device=self.model.device)
        self._no_candidates = wp.zeros(0, dtype=int, device=self.model.device)
        self._identity_world_host = None
        self._world_candidates = wp.zeros(self.pool.world_count, dtype=int, device=self.model.device)
        #: Of the last evaluation whose diagnostics were taken, per world: contacts used, requested and
        #: dropped, and the candidates of the query (-1 without a count by world). ``None`` before that.
        self.world_counts = None
        self._model_rows = wp.array(actors.maps["joint_dof_to_global"], dtype=int, device=self.model.device)
        self.dataflow_identity = np.frombuffer(b"complete-pool/fixed-tree/v1", dtype=np.uint8)
        self.resource_identity = np.asarray(
            [self.pool.capacity, self.pool.max_support, self._batch.batch_capacity, factor_capacity],
            dtype=np.int64,
        )
        # Snapshots must not serialize uninitialized reduction scratch as
        # nonfinite live-in data. Evaluations overwrite only the active range.
        for owner in (self.pool._identity, self.pool.energy, self.pool.residual, self.pool.force):
            for array in owner.buffers():
                array.zero_()

    @property
    def flags(self):
        return self._batch.flags

    @property
    def start_flags(self):
        return self._batch.start_flags

    @property
    def residual(self):
        return self.pool.residual.result

    @property
    def energy(self):
        return self._energy_rows(0)

    @property
    def absolute_energy(self):
        return self._energy_rows(2)

    def _energy_rows(self, first):
        """Two rows of every world, world by world: the energy rows, or the absolute rows that follow them."""
        size = 2 * self.pool.world_count
        return self.pool.energy.result[first * self.pool.world_count : first * self.pool.world_count + size]

    def buffers(self):
        return (*self._batch.buffers(), self._append_base, self._packet, self._model_rows)

    def begin_step(self, *state, **options):
        self._evaluated = False
        self._assembled_generation = -1
        self._tainted = self._warned = False
        self.candidate_generation += 1
        self._batch.begin_step(*state, **options)

    def evaluate(self, *state, **options):
        self._evaluated = False
        self._assembled_generation = -1
        self.world_counts = None
        self._batch.evaluate(*state, **options)
        if self.pool.world_count > 1:
            # Per world, whether this evaluation is incomplete: a world over its share fails alone.
            if self.overflow is None:
                self.overflow = wp.zeros(self.pool.world_count, dtype=int, device=self.model.device)
                self._no_query = wp.zeros(0, dtype=wp.int64, device=self.model.device)
            spatial = getattr(self, "_spatial", None)
            dropped = self._no_query if spatial is None else spatial.query.world_dropped
            wp.launch(
                _world_overflow,
                self.pool.world_count,
                [self.pool.records, dropped, self.overflow],
                device=self.model.device,
            )
        self.evaluation_generation += 1
        self._evaluated = True

    def evaluation_diagnostics(self):
        # Candidates of every world: counted at the last refresh for several worlds, the selection's count
        # for one; none without a spatial selection.
        spatial = getattr(self, "_spatial", None)
        candidates = self._no_candidates
        if spatial is not None:
            candidates = spatial.count if self.pool.world_count == 1 else self._world_candidates
        wp.launch(_pool_counts, 1, [self.pool.records, candidates, self._packet], device=self.model.device)
        counts = self._packet.numpy()
        self.world_counts = counts[7:].reshape(self.pool.world_count, 4).copy()
        self._tainted |= bool(counts[3])
        if counts[3] and not self._warned:
            warnings.warn(
                f"Contact capacity exceeded: discarded {int(counts[3])} complete contacts", RuntimeWarning, stacklevel=2
            )
            self._warned = True
        return dict(
            zip(
                ("admitted", "used", "requested", "dropped", "support_count", "factor_count", "triplet_count"),
                map(int, counts[:7]),
                strict=True,
            ),
            candidate_generation=self.candidate_generation,
            evaluation_generation=self.evaluation_generation,
            admission_generation=self.evaluation_generation,
            tainted=self._tainted,
        )

    def assemble_tangent(self, assembly):
        if not self._evaluated or assembly.generation.contact_generation != self.evaluation_generation:
            raise ValueError("Contact assembly requires the current evaluation generation")
        if self._last_assembly == assembly.generation:
            raise ValueError("Contact COO may be appended only once per assembly")
        triplets = assembly.global_scalar_triplets
        if triplets.row_count != self.layout.scalar_dof_count or triplets.values.device != self.model.device:
            raise ValueError("Contact assembly requires the matching linear layout")
        if triplets.values.dtype != self.pool.records.triplet_values.dtype:
            raise ValueError("Contact assembly requires a linear workspace in the contact precision")
        if triplets.status.shape[0] != self.flags.shape[0]:
            # The reservation reads the contact flags by the worlds of the assembly status.
            raise ValueError(
                f"Contact assembly requires one assembly status per world: the triplets keep "
                f"{triplets.status.shape[0]}, contact has {self.flags.shape[0]} worlds"
            )
        # Exactly one reservation and append per assembly invocation. Capture
        # warmup/replay may only derive from the complete immutable pool.
        wp.launch(
            _reserve_pool_triplets,
            1,
            [self.pool.records, self.flags, triplets, self._append_base],
            device=self.model.device,
        )
        if self.triplet_capacity:
            workers = min(self.triplet_capacity, _CONTACT_WORKERS)
            wp.launch(
                _copy_pool_triplets,
                workers,
                [self.pool.records, triplets, self._append_base, workers],
                device=self.model.device,
            )
        self._assembled_generation = self.evaluation_generation
        self._last_assembly = assembly.generation

    def publish(self, state, *, diagnostics=True):
        """Write the contact forces of the assembled evaluation into the state's history.

        Returns the contact-pair diagnostics of the published contacts, or
        ``None`` without ``diagnostics`` (they are read on the host, record by
        record; a solver of several worlds leaves them to :meth:`pair_diagnostics`
        on request).
        """
        if not self._evaluated or self._assembled_generation != self.evaluation_generation:
            raise ValueError("Contact forces require the finally assembled evaluation")
        history = state._monolithic_coupled
        n = 3 * self.model.particle_count
        wp.copy(state_checks.scalar_view(history.contact_particle_force), self.pool.force.result[:n])
        if self.model.body_count:
            wp.copy(
                state_checks.scalar_view(history.contact_body_force),
                self.pool.force.result[n : n + 6 * self.model.body_count],
            )
        if self._materials is not None and self._materials.theta_count:
            wp.copy(history.contact_cable_torque, self.pool.force.result[n + 6 * self.model.body_count :])
        if self._model_rows.size:
            wp.launch(
                _publish_pool_joint_force,
                self._model_rows.size,
                [self._model_rows, self.residual, history.contact_joint_force],
                device=self.model.device,
            )
        return self.pair_diagnostics() if diagnostics else None

    def published_records(self, world=None):
        """Return the sample identities and the pair wrenches of the published contacts, in record order.

        With one world these are all the records: an evaluation that failed
        keeps none. With several worlds the records of a world that failed or
        exceeded its share stay in the dense arrays beside those of the other
        worlds; only the accepted ones are returned, and those of ``world``
        alone when it is given.
        """
        records = self.pool.records
        count = int(records.count.numpy()[0])
        if not count:
            return np.empty(0, dtype=np.int64), np.empty((0, 2, 6), dtype=self.numpy_dtype)
        identities, values = records.identities[:count].numpy(), records.pairs[:count].numpy()
        if self.pool.world_count > 1:
            keep = records.accepted.numpy()[records.source_slots[:count].numpy()] != 0
            if world is not None:
                keep &= self._identity_worlds()[identities.astype(np.int64)] == world
            identities, values = identities[keep], values[keep]
        return identities, values

    def _identity_worlds(self):
        """Host copy of the world of every sample identity (several worlds)."""
        if self._identity_world_host is None:
            self._identity_world_host = self._batch._identity_world.numpy().copy()
        return self._identity_world_host

    def pair_diagnostics(self, world=None):
        """Sum the wrenches of the published contacts of every shape pair.

        With several worlds ``world`` names the world to report: its pairs and
        its published contacts. A world that failed or exceeded its share has
        no published contact.
        """
        if not self.actor_samples.pair_kinds:
            return []
        several = self.pool.world_count > 1
        if several and (world is None or not 0 <= int(world) < self.pool.world_count):
            raise ValueError(
                f"Contact pairs are reported for one world: name a world in 0..{self.pool.world_count - 1}"
            )
        identities, values = self.published_records(world)
        samples = self._batch.all_samples
        sources, targets = samples.sources.numpy(), samples.targets.numpy()
        # Several tets: a tet-shape pair (-1, target) splits by the tet k of the sample's face (face_tet); the
        # samples keep source -1. One tet keeps the trunk records without a "tet" key.
        actors = self.actor_samples.actors
        tet_count = actors.tet_count
        face_tet = np.asarray(actors.face_tet, dtype=np.int64) if tet_count > 1 else None
        faces = samples.faces.numpy() if face_tet is not None else None
        grouped = {}
        for pair in self.actor_samples.pair_kinds:
            # A pair belongs to the worlds of its shapes; a shape of no world is shared by all.
            owners = {actors.shape_world(shape) for shape in pair if shape >= 0} - {-1}
            if several and owners and owners != {int(world)}:
                continue
            if face_tet is not None and pair[0] == -1:
                # The tets that can touch the target are those of its world (of the world reported, for a
                # target of no world).
                home = actors.shape_world(pair[1])
                home = (int(world) if several else 0) if home < 0 else home
                grouped.update({(*pair, k): [] for k in actors.world_tets(home)})
            else:
                grouped[pair] = []
        for i in np.argsort(identities, kind="stable"):
            key = int(identities[i])
            if key < self.legacy_count:
                continue
            source, target = int(sources[key]), int(targets[key])
            label = (source, target) if source < 0 else tuple(sorted((source, target)))
            if face_tet is not None and source == -1:
                label = (*label, int(face_tet[int(faces[key])]))
            grouped.setdefault(label, []).append(values[i, ::-1] if source >= 0 and source != label[0] else values[i])
        result = []
        for label, entries in grouped.items():
            source, target = label[:2]
            tree = np.zeros((1 << max(0, len(entries) - 1).bit_length(), 2, 6), dtype=self.numpy_dtype)
            if entries:
                tree[: len(entries)] = entries
            step = 1
            while step < len(tree):
                tree[:: 2 * step] += tree[step :: 2 * step]
                step *= 2
            record = {
                "source": source,
                "target": target,
                "kind": self.actor_samples.pair_kinds[source, target],
                "world_wrench": tree[0].tolist(),
                "bounds": {},
            }
            if len(label) == 3:
                record["tet"] = label[2]
            result.append(record)
        return result


class _SpatialContactObjective(_PooledContactObjective):
    """Refresh at Newton boundaries and freeze candidates through trials and final checks."""

    def __init__(self, *args, candidate_capacity=None, **kwargs):
        if candidate_capacity is not None and (
            type(candidate_capacity) is not int or not 0 <= candidate_capacity < 2**31
        ):
            raise ValueError("Invalid spatial candidate capacity")
        self.candidate_capacity = candidate_capacity
        self._spatial = None
        self._selection_ready = self._reference_mode = False
        super().__init__(*args, **kwargs)
        if self.candidate_capacity is None:
            self.candidate_capacity = self.count
        else:
            # The capacity given is the share of one world; the storage holds every world's.
            self.candidate_capacity *= self.world_count
        if not 0 <= self.candidate_capacity < 2**31:
            raise ValueError("Invalid spatial candidate capacity")

    def initialize_pool(self, factor_capacity, *, use_cuda_graph):
        super().initialize_pool(factor_capacity, use_cuda_graph=use_cuda_graph)
        self._batch.initialize_reference()
        # The pool scratch is cleared by the base; clear the reference rows too.
        for array in self._batch.reference_rows.buffers():
            array.zero_()
        self.query_graphs = _SegmentGraphCache(self.model.device, enabled=use_cuda_graph and self.model.device.is_cuda)
        self.dataflow_identity = np.frombuffer(b"spatial-pool/newton-frozen/v1", dtype=np.uint8)
        self.resource_identity = np.append(self.resource_identity, self.candidate_capacity)
        # The former experimental law margin is fixed at zero; keep its identity slot.
        self.spatial_identity = np.zeros(1, dtype=np.float64)

    @property
    def residual(self):
        return self._batch.reference_residual if self._reference_mode else super().residual

    @property
    def energy(self):
        return self._batch.reference_energy if self._reference_mode else super().energy

    @property
    def absolute_energy(self):
        return self._batch.reference_energy if self._reference_mode else super().absolute_energy

    def buffers(self):
        return super().buffers() + (() if self._spatial is None else self._spatial.buffers())

    def begin_step(self, *state, kinematics, q0, roots0=None, **options):
        self._selection_ready = False
        self._refreshes = self._query_dropped = 0
        self._query_warned = False
        if self._spatial is None:
            self._spatial = _ContactSpatial(
                self._batch,
                kinematics,
                q0,
                state[0],
                state[1],
                rigid_com=options.get("rigid_com"),
                capacity=self.candidate_capacity,
                roots0=roots0,
            )
        else:
            if kinematics is not self._spatial.kinematics:
                raise ValueError("Spatial contact kinematics changed")
            self._spatial.begin_step(q0, state[0], state[1], rigid_com=options.get("rigid_com"), roots=roots0)
        self._evaluated = False
        self._assembled_generation = -1
        self._tainted = self._warned = False
        self._batch.begin_step(*state, **options)

    def refresh(self, q, x, *, rigid_com, roots=None):
        selection = self._spatial
        if selection is None:
            raise ValueError("Freeze a physical step before querying candidates")
        selection.validate_storage()
        self.query_graphs.run(
            "contact_candidates",
            (),
            (q, x, rigid_com, *(roots or ()), *selection.buffers()),
            lambda: selection._query(q, x, rigid_com=rigid_com, roots=roots),
            # BVH refit/query must not have an in-flight warmup at capture.
            warmup=False,
        )
        count = int(selection.query.count.numpy()[0])
        if not 0 <= count <= selection.capacity:
            raise ValueError("Invalid spatial candidate count")
        span = min(selection.capacity, 1 << (max(1, count) - 1).bit_length())
        self.query_graphs.run("contact_candidate_order", (span,), selection.buffers(), lambda: selection._order(span))
        if self.pool.world_count > 1:
            # Per world, for the step's record: once per refresh, not per evaluation.
            self._world_candidates.zero_()
            wp.launch(
                _world_candidates,
                selection.capacity,
                [selection.identities, selection.count, self._batch._identity_world, self._world_candidates],
                device=self.model.device,
            )
        # Several worlds: a world whose envelopes are invalid is left to the caller (``invalid_worlds``);
        # the refresh raises when no world is valid, as it does for one world.
        dropped = selection.check(warn=False, by_world=self.pool.world_count > 1)
        self._query_dropped += dropped
        if dropped and not self._query_warned:
            warnings.warn(
                f"Spatial capacity exceeded: discarded {dropped} complete candidates", RuntimeWarning, stacklevel=2
            )
            self._query_warned = True
        self.candidate_generation += 1
        self._refreshes += 1
        self._selection_ready = True
        self._evaluated = False
        self._assembled_generation = -1

    @property
    def invalid_worlds(self):
        """Whether each world's contact envelopes or identities were invalid at the last refresh."""
        if self._spatial is None:
            return (False,) * self.pool.world_count
        return self._spatial.world_invalid

    def evaluate(self, *state, **options):
        if self._reference_mode:
            self._batch.evaluate_reference(*state, **options)
            return
        if not self._selection_ready:
            raise ValueError("Refresh Newton candidates before spatial evaluation")
        # Out-of-envelope trials can miss contacts. Do not requery, reject or
        # repair them here; a later Newton refresh cannot guarantee recovery.
        super().evaluate(*state, selection=self._spatial, **options)

    def spatial_diagnostics(self):
        return {
            "candidate_generation": self.candidate_generation,
            "refreshes": self._refreshes,
            "candidates": int(self._spatial.count.numpy()[0]),
            "capacity_dropped": self._query_dropped,
            "tainted": bool(self._query_dropped),
            "scope": "clipped-system",
            "graphs": self.query_graphs.summary(),
            "reference_graphs": self._batch.reference_rows.graphs.summary(),
        }

    def evaluation_diagnostics(self):
        result = super().evaluation_diagnostics()
        result["tainted"] |= bool(self._query_dropped)
        return result
