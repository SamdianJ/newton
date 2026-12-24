# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pooled contact adapter and the production spatial objective built on it.

The complete-candidate pooled objective is an offline audit oracle; the solver
always constructs the spatial objective.
"""

import collections.abc
import warnings
from typing import Any

import numpy as np
import warp as wp
from warp.utils import radix_sort_pairs

from . import state_checks
from .bsr import ASSEMBLY_STRUCTS
from .contact import ContactObjective
from .contact_batch import _ContactBatch
from .contact_pool import _CONTACT_WORKERS, _pool_types
from .contact_spatial import _ContactSpatial
from .segment_graph import _SegmentGraphCache

wp.set_module_options({"enable_backward": False})

# Contact samples per batch on every device; CUDA geometry needs more than one row-reduction block.
CONTACT_BATCH_CAPACITY = 8192


@wp.kernel
def _reserve_pool_triplets(records: Any, flags: wp.array[int], triplets: Any, base: wp.array[int]):
    base[0] = -1
    if triplets.active_token[0] != triplets.token:
        triplets.status[0] = 2
    elif records.flags[0] != 0 or flags[0] != 0:
        triplets.status[0] = 7
    elif records.triplet_count[0] < 0 or records.triplet_count[0] > records.triplet_values.shape[0]:
        triplets.status[0] = 1
    elif triplets.count[0] < 0 or triplets.count[0] > triplets.capacity - records.triplet_count[0]:
        triplets.status[0] = 4
    elif triplets.status[0] == 0:
        base[0] = triplets.count[0]
        triplets.count[0] += records.triplet_count[0]


@wp.kernel
def _copy_pool_triplets(records: Any, triplets: Any, base: wp.array[int], workers: int):
    i = wp.tid()
    if base[0] < 0 or triplets.status[0] != 0:
        return
    while i < records.triplet_count[0]:
        triplets.rows[base[0] + i] = records.triplet_rows[i]
        triplets.columns[base[0] + i] = records.triplet_columns[i]
        triplets.values[base[0] + i] = records.triplet_values[i]
        if workers >= records.triplet_count[0] - i:
            break
        i += workers


@wp.kernel
def _remove_negative_factors(
    records: Any, values: wp.array[Any], status: wp.array[int], base: wp.array[int], groups: int
):
    thread = wp.tid()
    lane = thread % 32
    contact = thread // 32
    if base[0] < 0 or status[0] != 0:
        return
    while contact < records.count[0]:
        width = records.support_offsets[contact + 1] - records.support_offsets[contact]
        count = width * width
        first = base[0] + records.triplet_offsets[contact]
        for axis in range(3):
            weight = records.factor_weights[3 * contact + axis]
            if weight < records.factor_weights.dtype(0):
                for j in range(lane, count, 32):
                    values[first + j] = values.dtype(0)
            if weight != records.factor_weights.dtype(0):
                first += count
        # The turning-frame or pair-curvature block after the weighted factors is indefinite: the projection drops
        # it too.
        if first < base[0] + records.triplet_offsets[contact + 1]:
            for j in range(lane, count, 32):
                values[first + j] = values.dtype(0)
        contact += groups


@wp.kernel
def _negative_factor(records: Any, flag: wp.array[int]):
    # Set flag[0] when any factor weight of the recorded contacts is negative, or a contact carries the
    # (indefinite) turning-frame or pair-curvature block past its weighted factors.
    i = wp.tid()
    if i < 3 * records.count[0] and records.factor_weights[i] < records.factor_weights.dtype(0):
        flag[0] = 1
    if i < records.count[0]:
        width = records.support_offsets[i + 1] - records.support_offsets[i]
        blocks = int(0)
        for axis in range(3):
            if records.factor_weights[3 * i + axis] != records.factor_weights.dtype(0):
                blocks += 1
        if records.triplet_offsets[i + 1] - records.triplet_offsets[i] > blocks * width * width:
            flag[0] = 1


@wp.kernel
def _pool_counts(records: Any, packet: wp.array[int]):
    packet[0] = records.count[0]
    packet[1] = records.used[0]
    packet[2] = records.requested[0]
    packet[3] = records.dropped[0]
    packet[4] = records.support_count[0]
    packet[5] = records.factor_count[0]
    packet[6] = records.triplet_count[0]


@wp.kernel
def _publish_pool_joint_force(rows: wp.array[int], residual: wp.array[Any], result: wp.array[Any]):
    i = wp.tid()
    result[i] = type(result[0])(0)
    if rows[i] >= 0:
        result[i] = -residual[rows[i]]


#: Pending partial sums of one pair wrench component's tree, one per level: FP32 values are exact in FP64.
_PairTreeStack = wp.types.vector(length=32, dtype=wp.float64)
#: Wrench components of a pair: two rows of six.
_PAIR_COMPONENTS = 12
#: Leaves of one aligned subtree that one thread sums; the subtrees' sums are then combined in the same tree.
_PAIR_BLOCK = 32


@wp.kernel(enable_backward=False)
def _pair_keys(
    identities: wp.array[wp.uint64],
    count: wp.array[int],
    legacy: wp.uint64,
    labels: wp.array[int],
    sentinel: int,
    keys: wp.array[int],
    order: wp.array[int],
    status: wp.array[int],
):
    """Sort key of each pool record: the pair label ordinal of its actor sample, or ``sentinel`` (sorted last) for
    a slot past the count, a legacy sample or a sample of no named pair."""
    i = wp.tid()
    key = sentinel
    if i < count[0] and identities[i] >= legacy:
        offset = identities[i] - legacy
        if offset >= wp.uint64(labels.shape[0]):
            wp.atomic_or(status, 0, 1)
            wp.atomic_max(status, 1, int(wp.min(offset, wp.uint64(2147483647))))
        else:
            label = labels[int(offset)]
            if label >= 0:
                key = label
    keys[i] = key
    order[i] = i


@wp.func
def _lower_bound(keys: wp.array[int], size: int, value: int):
    lo, hi = int(0), size
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if keys[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@wp.func
def _tree_leaves(size: int):
    """Leaves of a segment's tree: the smallest power of two not below its size (one for an empty segment)."""
    leaves = int(1)
    while leaves < size:
        leaves *= 2
    return leaves


@wp.kernel(enable_backward=False)
def _pair_bounds(keys: wp.array[int], size: int, starts: wp.array[int], ends: wp.array[int], offsets: wp.array[int]):
    """Each label's record range in the sorted keys, and its first block slot: 2 start // B + label leaves room
    for its leaves / B blocks (fewer than 2 size / B + 1) before the next label's."""
    label = wp.tid()
    start = _lower_bound(keys, size, label)
    starts[label] = start
    ends[label] = _lower_bound(keys, size, label + 1)
    offsets[label] = (2 * start) // _PAIR_BLOCK + label


@wp.kernel(enable_backward=False)
def _pair_blocks(
    pairs: wp.array3d[Any],
    order: wp.array[int],
    identities: wp.array[wp.uint64],
    legacy: wp.uint64,
    flips: wp.array[int],
    starts: wp.array[int],
    ends: wp.array[int],
    offsets: wp.array[int],
    blocks: wp.array[Any],
):
    """One wrench component of one aligned subtree of a pair's tree: its leaves are the pair's records in identity
    order (the stable sort keeps it), each flipped to the pair's canonical endpoint order, then +0.0 up to the tree's
    power of two. A binary counter walks the leaves; a finished subtree is added to its pending left sibling."""
    tid = wp.tid()
    slot = tid // 12
    component = tid - 12 * slot
    row = component // 6
    col = component - 6 * row
    label = _lower_bound(offsets, offsets.shape[0], slot + 1) - 1
    if label < 0:
        return
    start = starts[label]
    size = ends[label] - start
    leaves = _tree_leaves(size)
    width = wp.min(leaves, _PAIR_BLOCK)
    block = slot - offsets[label]
    if block >= leaves // width:
        return
    stack = _PairTreeStack()
    depth = int(0)
    for offset in range(width):
        leaf = block * width + offset
        value = type(blocks[0])(0.0)
        if leaf < size:
            record = order[start + leaf]
            source = row
            if flips[int(identities[record] - legacy)] != 0:
                source = 1 - row
            value = pairs[record, source, col]
        bits = offset
        level = int(0)
        while (bits & 1) == 1:
            value = type(blocks[0])(stack[level]) + value
            bits = bits >> 1
            level += 1
        stack[level] = wp.float64(value)
        depth = level
    blocks[tid] = type(blocks[0])(stack[depth])


@wp.kernel(enable_backward=False)
def _pair_tree(
    starts: wp.array[int],
    ends: wp.array[int],
    offsets: wp.array[int],
    blocks: wp.array[Any],
    table: wp.array[Any],
):
    """One wrench component of one pair: its subtrees' sums combined in the upper levels of the same fixed tree."""
    tid = wp.tid()
    label = tid // 12
    component = tid - 12 * label
    leaves = _tree_leaves(ends[label] - starts[label])
    count = leaves // wp.min(leaves, _PAIR_BLOCK)
    stack = _PairTreeStack()
    depth = int(0)
    for block in range(count):
        value = blocks[(offsets[label] + block) * 12 + component]
        bits = block
        level = int(0)
        while (bits & 1) == 1:
            value = type(table[0])(stack[level]) + value
            bits = bits >> 1
            level += 1
        stack[level] = wp.float64(value)
        depth = level
    table[tid] = type(table[0])(stack[depth])


class _PairList(collections.abc.Sequence):
    """Published shape-pair dictionaries of one evaluation, built from the read wrench table on first access (a
    JSON encoder refuses this sequence instead of writing it empty). ``set_force_generation`` adds the step's
    generation to each dictionary; ``loaded(kind)`` counts the pairs of a kind that carry force from the table."""

    def __init__(self, records, wrenches):
        self._records, self._wrenches, self._items, self._generation = records, wrenches, None, None

    def _build(self):
        if self._items is None:
            items = []
            for (source, target, kind, tet), wrench in zip(self._records, self._wrenches.tolist(), strict=True):
                record = {"source": source, "target": target, "kind": kind, "world_wrench": wrench, "bounds": {}}
                if tet is not None:
                    record["tet"] = tet
                if self._generation is not None:
                    record["force_generation"] = self._generation
                items.append(record)
            self._items = items
        return self._items

    def set_force_generation(self, generation):
        self._generation = generation
        for record in self._items or ():
            record["force_generation"] = generation

    def loaded(self, kind):
        """Pairs of ``kind`` with a nonzero wrench component."""
        kinds = np.array([record[2] == kind for record in self._records], dtype=bool)
        nonzero = np.any(self._wrenches.reshape(len(self._records), -1) != 0, axis=1)
        return int(np.count_nonzero(kinds & nonzero))

    def __getitem__(self, index):
        return self._build()[index]

    def __len__(self):
        return len(self._records)

    def __eq__(self, other):
        if isinstance(other, collections.abc.Sequence) and not isinstance(other, str):
            return list(self) == list(other)
        return NotImplemented

    __hash__ = None

    def __repr__(self):
        return f"_PairList({self._build()!r})"


def _pair_wrench_tables(samples, width):
    """Sample flips, sample keys, sorted record labels and records of the published shape-pair wrenches.

    Numeric shape pairs use the same canonical endpoint order as the published dictionary. With several
    tets, a tet-shape pair (-1, target) splits by the tet k of the sample's face (``face_tet``): key = pair
    key * tet count + k, one record per tet in k order. One tet keeps the records without a "tet" key.
    """
    sources, targets = samples.source_shapes, samples.targets
    pairs = np.minimum(sources, targets).astype(np.int64) * width + np.maximum(sources, targets)
    actors = samples.actors
    tet_count = sum(actor.kind == "tet" for actor in actors.actors)
    split = tet_count if tet_count > 1 else 1
    tets = np.zeros(len(pairs), dtype=np.int64)
    if split > 1:
        face_tet = np.asarray(actors.face_tet, dtype=np.int64)
        tet_samples = np.flatnonzero(sources == -1)
        faces = samples.faces[tet_samples].astype(np.int64)
        owned = (faces >= 0) & (faces < len(face_tet))
        tets[tet_samples[owned]] = face_tet[faces[owned]]
        orphans = tet_samples[~owned | (tets[tet_samples] < 0)]
        if orphans.size:
            raise ValueError(
                f"Tet-shape contact sample {int(orphans[0])} lies on face "
                f"{int(samples.faces[orphans[0]])}, which belongs to no tet"
            )
    labels, records = [], []
    for (a, b), kind in samples.pair_kinds.items():
        for k in range(split if a == -1 else 1):
            labels.append((int(a) * width + int(b)) * split + k)
            records.append((a, b, kind, k if split > 1 and a == -1 else None))
    return sources > targets, pairs * split + tets, np.asarray(labels, dtype=np.int64), records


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
            owned=True,
        )
        samples = self.actor_samples
        self.pool = self._batch.pool
        if samples.pair_kinds:
            self._wrench_flip, self._wrench_keys, self._wrench_labels, self._wrench_records = _pair_wrench_tables(
                samples, self.model.shape_count
            )
            self._pair_tables()
        self.triplet_capacity = self.pool.triplet_capacity
        self._append_base = wp.zeros(1, dtype=int, device=self.model.device)
        self._negative_flag = wp.zeros(1, dtype=int, device=self.model.device)
        self._packet = wp.zeros(7, dtype=int, device=self.model.device)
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

    def _pair_tables(self):
        """Device tables of the published pairs: each actor sample's pair label ordinal (-1 outside the named pairs)
        and flip, and the sort, bound and (pairs, 2, 6) result storage of ``_pair_table_launch``."""
        device, labels = self.model.device, self._wrench_labels
        order = np.argsort(labels, kind="stable")
        place = np.minimum(np.searchsorted(labels[order], self._wrench_keys), len(labels) - 1)
        ordinals = np.where(labels[order][place] == self._wrench_keys, order[place], -1)
        capacity = self.pool.records.identities.shape[0]
        self._pair_labels = wp.array(ordinals.astype(np.int32), dtype=int, device=device)
        self._pair_flips = wp.array(self._wrench_flip.astype(np.int32), dtype=int, device=device)
        self._pair_keys = wp.empty(2 * max(1, capacity), dtype=int, device=device)
        self._pair_order = wp.empty_like(self._pair_keys)
        self._pair_starts = wp.empty(len(labels), dtype=int, device=device)
        self._pair_ends = wp.empty_like(self._pair_starts)
        self._pair_offsets = wp.empty_like(self._pair_starts)
        self._pair_slots = (2 * capacity) // _PAIR_BLOCK + len(labels) + 1
        self._pair_blocks = wp.zeros(_PAIR_COMPONENTS * self._pair_slots, dtype=self.dtype, device=device)
        self._pair_table = wp.zeros(_PAIR_COMPONENTS * len(labels), dtype=self.dtype, device=device)
        # [any record outside the actor samples, the largest such sample offset (clamped to int32)].
        self._pair_status = wp.zeros(2, dtype=int, device=device)

    def _pair_table_launch(self):
        """Reduce the pool records into the (pairs, 2, 6) wrench table on the device, without a read."""
        records, device = self.pool.records, self.model.device
        capacity, pairs = records.identities.shape[0], len(self._wrench_labels)
        legacy = wp.uint64(self.legacy_count)
        self._pair_status.zero_()
        wp.launch(
            _pair_keys,
            capacity,
            [records.identities, records.count, legacy, self._pair_labels, pairs, self._pair_keys, self._pair_order],
            outputs=[self._pair_status],
            device=device,
        )
        if capacity:
            radix_sort_pairs(self._pair_keys, self._pair_order, capacity, end_bit=pairs.bit_length())
        bounds = (self._pair_starts, self._pair_ends, self._pair_offsets)
        wp.launch(_pair_bounds, pairs, [self._pair_keys, capacity, *bounds], device=device)
        wp.launch(
            _pair_blocks,
            _PAIR_COMPONENTS * self._pair_slots,
            [records.pairs, self._pair_order, records.identities, legacy, self._pair_flips, *bounds, self._pair_blocks],
            device=device,
        )
        wp.launch(_pair_tree, _PAIR_COMPONENTS * pairs, [*bounds, self._pair_blocks, self._pair_table], device=device)

    def _pair_records(self, table, status):
        """The published pair dictionaries from the read wrench table, in the named pairs' order (built when read)."""
        if status[0]:
            raise ValueError(
                f"Contact pair records name actor sample {int(status[1])} (identity {self.legacy_count + int(status[1])}),"
                f" outside the {len(self._wrench_keys)} actor samples"
            )
        return _PairList(self._wrench_records, np.asarray(table, dtype=self.numpy_dtype).reshape(-1, 2, 6))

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
        return self.pool.energy.result[:2]

    @property
    def absolute_energy(self):
        return self.pool.energy.result[2:]

    def buffers(self):
        return (*self._batch.buffers(), self._append_base, self._packet, self._model_rows)

    def reset_step_history(self):
        """Start the friction slip history over (``_ContactBatch.reset_step_history``)."""
        self._batch.reset_step_history()

    def evaluating_trial(self, trial):
        """Mark the next evaluations as of a line-search trial or of a Newton iterate (``_slip_reversed``)."""
        self._batch.evaluating_trial(trial)

    def accept_iterate(self):
        """A trial became the next iterate (``_ContactBatch.accept_iterate``)."""
        self._batch.accept_iterate()

    def begin_step(self, *state, **options):
        self._evaluated = False
        self._assembled_generation = -1
        self._tainted = self._warned = False
        self.candidate_generation += 1
        self._batch.begin_step(*state, **options)

    def evaluate(self, *state, **options):
        self._evaluated = False
        self._assembled_generation = -1
        self._batch.evaluate(*state, **options)
        self.evaluation_generation += 1
        self._evaluated = True

    def reuse(self):
        """Count the last evaluation again, as that of the same state with the refreshed candidates (``match``
        succeeded), and return its diagnostics."""
        self.evaluation_generation += 1
        self._evaluated = True
        return self._diagnostics(self._counts)

    def evaluation_diagnostics(self, checks=None, judge=None):
        """The pool counts of the last evaluation and whether an evaluation of the step was incomplete: returned at
        once, or with ``checks`` (``state_checks.Checks``) handed to ``judge`` when they are judged."""
        wp.launch(_pool_counts, 1, [self.pool.records, self._packet], device=self.model.device)
        if checks is None:
            return self._diagnostics(self._packet.numpy())
        checks.add(self._packet, lambda counts: judge(self._diagnostics(counts)))
        return None

    def _diagnostics(self, counts):
        self._counts = tuple(map(int, counts))
        self._tainted |= bool(counts[3])
        if counts[3] and not self._warned:
            warnings.warn(
                f"Contact capacity exceeded: discarded {int(counts[3])} complete contacts", RuntimeWarning, stacklevel=2
            )
            self._warned = True
        return dict(
            zip(
                ("admitted", "used", "requested", "dropped", "support_count", "factor_count", "triplet_count"),
                map(int, counts),
                strict=True,
            ),
            candidate_generation=self.candidate_generation,
            evaluation_generation=self.evaluation_generation,
            admission_generation=self.evaluation_generation,
            tainted=self._tainted,
        )

    def has_negative_curvature(self):
        """Whether the evaluated contact records carry a negative factor weight or an (indefinite) turning-frame
        block, i.e. whether a projected contact tangent differs from the signed one. One device read; the Newton
        loop asks only after a failed ladder."""
        records = self.pool.records
        self._negative_flag.zero_()
        wp.launch(
            _negative_factor,
            records.factor_weights.shape[0],
            [records, self._negative_flag],
            device=self.model.device,
        )
        return bool(self._negative_flag.numpy()[0])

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
            if assembly.generation.project_contact:
                # Each signed factor occupies a contiguous COO outer product. Keep
                # the original records available for forces and final validation.
                groups = min(self.pool.records.identities.size, 256)
                wp.launch(
                    _remove_negative_factors,
                    groups * 32,
                    [self.pool.records, triplets.values, triplets.status, self._append_base, groups],
                    device=self.model.device,
                )
        self._assembled_generation = self.evaluation_generation
        self._last_assembly = assembly.generation

    def publish(self, state, checks=None, judge=None):
        """Publish the final evaluation's forces into ``state`` and its shape-pair wrenches: returned at once, or
        with ``checks`` (``state_checks.Checks``) handed to ``judge`` when they are judged (``publish_pairs``)."""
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
        if checks is None:
            return self.pair_diagnostics()
        self.publish_pairs(checks, judge)
        return None

    def publish_pairs(self, checks, judge):
        """Reduce the shape-pair wrenches on the device and read them with ``checks``: ``judge`` receives the pair
        dictionaries when the checks are judged, in the order the checks were added."""
        if not self.actor_samples.pair_kinds:
            checks.add((), lambda: judge([]))
            return
        self._pair_table_launch()
        checks.add(
            (self._pair_table, self._pair_status), lambda table, status: judge(self._pair_records(table, status))
        )

    def pair_diagnostics(self):
        """The shape-pair wrenches of the pool records, read at once: per named pair, its actor samples' records in
        identity order, flipped to the pair's canonical endpoint order and summed in a fixed binary tree padded with
        +0.0 to a power of two (``_pair_tree``)."""
        if not self.actor_samples.pair_kinds:
            return []
        self._pair_table_launch()
        return list(self._pair_records(self._pair_table.numpy(), self._pair_status.numpy()))


class _TrialContactBuffers:
    """Confirm that native geometry and sorted candidate IDs match a completed trial exactly."""

    def __init__(self, device):
        self.device = device
        self.changed = wp.zeros(1, dtype=int, device=device)
        self.saved = ()
        self.key = None

    @staticmethod
    def _views(inputs, ids):
        arrays = []
        for array in inputs:
            if array.size:
                scalars = state_checks.scalar_view(array)
                bits = wp.uint32 if scalars.dtype == wp.float32 else wp.uint64
                arrays.append(scalars.view(bits))
        arrays.append(ids)
        return arrays

    def save(self, inputs, ids):
        values = self._views(inputs, ids)
        if len(values) != len(self.saved) or any(
            (a.shape, a.dtype) != (b.shape, b.dtype) for a, b in zip(values, self.saved, strict=False)
        ):
            self.saved = tuple(wp.empty_like(a) for a in values)
        for target, source in zip(self.saved, values, strict=True):
            wp.copy(target, source)

    def matches(self, inputs, ids):
        values = self._views(inputs, ids)
        if len(values) != len(self.saved) or any(
            (a.shape, a.dtype) != (b.shape, b.dtype) for a, b in zip(values, self.saved, strict=False)
        ):
            return False
        self.changed.zero_()
        for current, prior in zip(values, self.saved, strict=True):
            wp.launch(state_checks.equal, current.size, [current, prior, self.changed, 0], device=self.device)
        return not bool(self.changed.numpy()[0])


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
        if not 0 <= self.candidate_capacity < 2**31:
            raise ValueError("Invalid spatial candidate capacity")

    def initialize_pool(self, factor_capacity, *, use_cuda_graph):
        super().initialize_pool(factor_capacity, use_cuda_graph=use_cuda_graph)
        self._batch.initialize_reference()
        self._trial_buffers = None
        # Many batches of fixed rigid-shape samples make a fresh query expensive.
        # Material-surface geometry has additional dynamic inputs.
        if (
            self.model.device.is_cuda
            and self.dtype == wp.float32
            and self.model.particle_count == 0
            and self._batch.material_surface is None
            and self.count > self._batch.batch_capacity
        ):
            self._trial_buffers = _TrialContactBuffers(self.model.device)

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
        if self._trial_buffers is not None:
            self._trial_buffers.key = None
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
            selection.mode_bounds(),
            (q, x, rigid_com, *(roots or ()), *selection.buffers()),
            lambda: selection._query(q, x, rigid_com=rigid_com, roots=roots),
            # BVH refit/query must not have an in-flight warmup at capture.
            warmup=False,
        )
        # One read: the query count chooses the sort span, the mode counts the evaluation batches.
        values = selection.read()
        count = values[5]
        if not 0 <= count <= selection.capacity:
            raise ValueError("Invalid spatial candidate count")
        span = min(selection.capacity, 1 << (max(1, count) - 1).bit_length())
        self.query_graphs.run("contact_candidate_order", (span,), selection.buffers(), lambda: selection._order(span))
        dropped = selection.check(warn=False, values=values)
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

    def evaluate_newton(self, token, trial, *state, dt, rigid_com, rigid_rotation, steps):
        """Consume a trial once, after accepting its state and refreshing the spatial query."""
        cache = self._trial_buffers
        selection = self._spatial
        counts = selection.mode_counts
        options = {"dt": dt, "rigid_com": rigid_com, "rigid_rotation": rigid_rotation, "steps": steps}
        if not self._selection_ready or self._reference_mode or not counts or not sum(counts) or self._query_dropped:
            return self.evaluate(*state, **options)

        inputs = self._batch._state(*state, rigid_com, rigid_rotation, steps)
        ids = selection.identities[: sum(counts)]
        # Rebinding model, pool, or spatial storage retires the recorded result.
        bindings = tuple((a.ptr, a.shape, a.strides, a.dtype) for a in self.buffers() if a is not None)
        key = (id(token), dt, counts, bindings)
        if not trial and cache.key == (key, self.evaluation_generation, self.candidate_generation - 1):
            cache.key = None
            selection.validate_storage()
            self.pool._validate_storage()
            if cache.matches(inputs, ids):
                self.evaluation_generation += 1
                self._assembled_generation = -1
                self._evaluated = True
                return

        self.evaluate(*state, **options)
        if trial and not self._tainted:
            cache.save(inputs, ids)
            cache.key = (key, self.evaluation_generation, self.candidate_generation)

    def evaluate(self, *state, **options):
        if self._trial_buffers is not None:
            self._trial_buffers.key = None
        if self._reference_mode:
            self._batch.evaluate_reference(*state, **options)
            return
        if not self._selection_ready:
            raise ValueError("Refresh Newton candidates before spatial evaluation")
        # Out-of-envelope trials can miss contacts. Do not requery, reject or
        # repair them here; a later Newton refresh cannot guarantee recovery.
        super().evaluate(*state, selection=self._spatial, **options)

    def match(self, *state, **options):
        """Respond to the refreshed candidates at the state of the last evaluation and compare their contacts with
        its records on the device (``_ContactPool.match``). ``reuse`` reports candidates the query dropped."""
        self._batch.evaluate(*state, selection=self._spatial, match=True, **options)

    @property
    def spatial_count(self):
        """Device array holding the current spatial candidate count."""
        return self._spatial.count

    def spatial_diagnostics(self, count=None):
        """Spatial candidate diagnostics; ``count`` is ``spatial_count`` read back by the caller, else read here."""
        return {
            "candidate_generation": self.candidate_generation,
            "refreshes": self._refreshes,
            "candidates": int(self._spatial.count.numpy()[0] if count is None else count[0]),
            "capacity_dropped": self._query_dropped,
            "tainted": bool(self._query_dropped),
            "scope": "clipped-system",
            "graphs": self.query_graphs.summary(),
            "reference_graphs": self._batch.reference_rows.graphs.summary(),
        }

    def _diagnostics(self, counts):
        result = super()._diagnostics(counts)
        result["tainted"] |= bool(self._query_dropped)
        return result


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        records = _pool_types(dtype)[1]
        assembly = ASSEMBLY_STRUCTS[dtype]
        wp.overload(_reserve_pool_triplets, {"records": records, "triplets": assembly.scalar})
        wp.overload(_copy_pool_triplets, {"records": records, "triplets": assembly.scalar})
        wp.overload(_pool_counts, {"records": records})
        wp.overload(_pair_blocks, {"pairs": wp.array3d[dtype], "blocks": scalars})
        wp.overload(_pair_tree, {"blocks": scalars, "table": scalars})
        wp.overload(_publish_pool_joint_force, {"residual": scalars, "result": scalars})
        wp.overload(_remove_negative_factors, {"records": records, "values": scalars})
        wp.overload(_negative_factor, {"records": records})


_declare_overloads()
