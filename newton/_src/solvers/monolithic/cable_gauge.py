# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device qualification and projection of cable common-angle null modes."""

from functools import cache
from typing import Any

import numpy as np
import warp as wp

from .convergence import Unit
from .material_batch import _DeviceRecords
from .reductions import SegmentedReduction
from .solver_types import _StepFailure

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@cache
def _record_type(dtype):
    @wp.struct
    class Cable:
        raw: wp.array[dtype]
        fixed: wp.array[int]
        rows: wp.array[int]
        jacobian: wp.array3d[dtype]
        start: int
        theta_offset: int
        offset: int

    return Cable


@wp.kernel
def _gauge_terms(
    cables: wp.array[Any],
    jobs: wp.array[wp.vec2i],
    torque: wp.array[Any],
    contact: wp.array[Any],
    terms: wp.array2d[wp.float64],
    blocked: wp.array[int],
):
    job = jobs[wp.tid()]
    actor, index = job[0], job[1]
    cable = cables[actor]
    if index < cable.fixed.shape[0]:
        value = cable.raw[cable.start + index]
        # Internal material torques do zero work on a qualified common spin.
        # Summing their assembled FP32 residuals can leave a spurious net load.
        load = -wp.float64(torque[cable.theta_offset + index])
        row = cable.rows[cable.start + index]
        if row >= 0:
            load += wp.float64(contact[row])
        terms[0, cable.offset + index] = load
        square = wp.float64(value) * wp.float64(value)
        if cable.fixed[index] != 0:
            square = terms.dtype(0)
        terms[1, cable.offset + index] = square
    width = cable.jacobian.shape[1]
    if index < cable.jacobian.shape[0] * width:
        i, j = index // width, index % width
        if cable.jacobian[i, j, 9] != -cable.jacobian[i, j, 10]:
            wp.atomic_max(blocked, actor, 1)


@wp.kernel
def _factor_modes(
    count: wp.array[int],
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    weights: wp.array[Any],
    row_actor: wp.array[int],
    blocked: wp.array[int],
):
    factor = wp.tid()
    # A curved target gives signed tangential weights; any weighted factor couples its rows.
    if factor >= count[0] or weights[factor] == weights.dtype(0) or not wp.isfinite(weights[factor]):
        return
    begin, end = offsets[factor], offsets[factor + 1]
    # A current material contact reads one edge angle. Group by row ownership
    # explicitly so empty factors and arbitrary support ordering remain valid.
    for j in range(begin, end):
        actor = row_actor[columns[j]]
        if actor < 0:
            continue
        first = bool(True)
        for k in range(begin, j):
            if row_actor[columns[k]] == actor:
                first = False
        if first:
            total = values.dtype(0)
            for k in range(j, end):
                if row_actor[columns[k]] == actor:
                    total += values[k]
            if total != values.dtype(0):
                wp.atomic_max(blocked, actor, 1)


@wp.kernel
def _qualify(
    eligible: wp.array[int],
    permanent: wp.array[int],
    first_rows: wp.array[int],
    blocked: wp.array[int],
    sums: wp.array2d[wp.float64],
    reference: bool,
    tolerance: Any,
    pins: wp.array[int],
    summary: wp.array2d[Any],
):
    i = wp.tid()
    pins[i] = -1
    summary[i, 0] = summary.dtype(wp.sqrt(sums[i, 1]))
    summary[i, 1] = summary.dtype(0)
    if eligible[i] != 0 and not reference:
        null = blocked[i] == 0
        if permanent[i] != 0 or null:
            if wp.abs(sums[i, 0]) > wp.float64(tolerance):
                summary[i, 1] = summary.dtype(1)
        if null and permanent[i] == 0:
            pins[i] = first_rows[i]


@wp.kernel
def _direction_terms(delta: wp.array[Any], terms: wp.array2d[wp.float64]):
    i = wp.tid()
    terms[0, i] = wp.float64(delta[i])


@wp.kernel
def _project(
    rows: wp.array[int],
    counts: wp.array[int],
    pins: wp.array[int],
    sums: wp.array2d[wp.float64],
    delta: wp.array[Any],
):
    i = wp.tid()
    actor = rows[i]
    if actor >= 0:
        if pins[actor] >= 0:
            mean = sums[actor, 0] / wp.float64(counts[actor])
            delta[i] = delta.dtype(wp.float64(delta[i]) - mean)


@wp.kernel
def _removed_net(pins: wp.array[int], sums: wp.array2d[wp.float64], removed: wp.array[wp.float64]):
    i = wp.tid()
    removed[i] = wp.where(pins[i] >= 0, sums[i, 0], wp.float64(wp.nan))


class CableGauges:
    """Keep trial qualification separate from the accepted operator's pins."""

    def __init__(self, solver):
        self.cables = tuple(solver._cables)
        if not self.cables:
            return
        self.device, self.dtype = solver.model.device, solver._dtype
        n, count = solver._layout.scalar_dof_count, len(self.cables)
        groups, theta_rows, eligible, permanent, first_rows = [], [], [], [], []
        row_actor = np.full(n, -1, dtype=np.int32)
        offset = 0
        self.offsets = []
        for index, cable in enumerate(self.cables):
            self.offsets.append(offset)
            size = cable.theta_fixed.size
            groups.append(np.arange(offset, offset + size))
            offset += size
            rows = cable.rows_host[3 * cable.ids.size :]
            free = rows[rows >= 0]
            theta_rows.append(free)
            row_actor[free] = index
            eligible.append(not cable.reference["fixed_theta"].any())
            permanent.append(cable.reference["gauge"])
            first_rows.append(int(free[0]) if free.size else -1)
        self.row_actor = wp.array(row_actor, dtype=int, device=self.device)
        self.eligible, self.permanent, self.first_rows, self.counts = (
            wp.array(np.asarray(values, dtype=np.int32), dtype=int, device=self.device)
            for values in (eligible, permanent, first_rows, [len(rows) for rows in theta_rows])
        )
        self.blocked = wp.zeros(count, dtype=int, device=self.device)
        self.pins = wp.full(count, -1, dtype=int, device=self.device)
        self.accepted_pins = wp.full(count, -1, dtype=int, device=self.device)
        self.terms = wp.zeros((2, offset), dtype=wp.float64, device=self.device)
        self.raw_reduction = SegmentedReduction(offset, groups, 2, dtype=wp.float64, device=self.device)
        self.summary = wp.zeros((count, 2), dtype=self.dtype, device=self.device)
        # Preserve the existing float64 mean, including for an FP32 direction.
        self.direction_terms = wp.zeros((1, n), dtype=wp.float64, device=self.device)
        self.direction_reduction = SegmentedReduction(n, theta_rows, 1, dtype=wp.float64, device=self.device)
        self.residual_terms = wp.zeros((1, n), dtype=wp.float64, device=self.device)
        self.residual_reduction = SegmentedReduction(n, theta_rows, 1, dtype=wp.float64, device=self.device)
        # Net common-spin residual [N m] removed from each pinned cable at the last evaluation, also one that its
        # checks then reject (the removal comes before any judgement); NaN when not pinned. Not reset per step.
        self.removed_net = wp.full(count, wp.nan, dtype=wp.float64, device=self.device)
        counts = [max(c.theta_fixed.size, np.prod(c.objective.jacobian.shape[:2])) for c in self.cables]
        self._records = _DeviceRecords(_record_type(self.dtype), self._views(), counts, device=self.device)

    def _views(self):
        return [
            (c.raw, c.theta_fixed, c.rows, c.objective.jacobian, 3 * c.ids.size, c.theta_offset, offset)
            for c, offset in zip(self.cables, self.offsets, strict=True)
        ]

    def qualify(self, solver, checks=None):
        """Qualify each cable's common spin for the evaluation just made and remove a pinned spin's net residual.
        With ``checks`` (``state_checks.Checks``) the summary is judged when they are, otherwise at once."""
        if not self.cables:
            solver._cable_raw_theta_norms = {}
            return
        records = solver._contact.pool.records
        reference = solver._contact_spatial and solver._contact._reference_mode
        factors = [
            records.factor_count,
            records.factor_offsets,
            records.factor_columns,
            records.factor_values,
            records.factor_weights,
            self.row_actor,
            self.blocked,
        ]
        bound = [self.eligible, self.permanent, self.first_rows, self.blocked, self.raw_reduction.result]
        loads = [solver._cable_torque, solver._contact.residual]
        buffers = [*factors, *bound, *loads, self.terms, self.pins, self.summary, *self.raw_reduction.buffers()]
        records_view = self._records.bind(self._views())
        buffers.extend(self._records.buffers())

        def execute():
            self.blocked.zero_()
            wp.launch(
                _gauge_terms,
                self._records.jobs.size,
                [records_view, self._records.jobs, *loads, self.terms, self.blocked],
                device=self.device,
            )
            self.raw_reduction.reduce(self.terms)
            wp.launch(_factor_modes, records.factor_weights.size, factors, device=self.device)
            wp.launch(
                _qualify,
                len(self.cables),
                [
                    *bound,
                    reference,
                    self.dtype(solver._config.convergence.absolute[Unit.TORQUE]),
                    self.pins,
                    self.summary,
                ],
                device=self.device,
            )

        solver._graphs.run("cable_gauge_qualify", (reference,), buffers, execute)
        # A pinned common spin is an exact null mode of the operator. Its net residual is the rounding of internal
        # torques that cancel on it (or the bending of a straight rest shape's rounding-level curvature) plus the
        # applied and contact load checked against the torque target in the summary. Removing it keeps the Newton
        # system consistent, and every row then measures the remaining equilibrium. Like the permanent gauge it
        # leaves that net to a reaction, but spread evenly over the free angles (the multiplier of a fixed angle sum)
        # rather than at one edge; the two differ only by the size of that net. It is removed on the device before
        # the summary is judged, so the evaluation's physical bound judges the residual the criterion assesses; an
        # evaluation the summary rejects fails whatever its residual.
        self._remove_mean(
            solver,
            solver._complete_r,
            self.pins,
            self.residual_terms,
            self.residual_reduction,
            "cable_gauge_residual",
            removed=self.removed_net,
        )
        if checks is None:
            self._settle(solver, self.summary.numpy())
        else:
            checks.add(self.summary.flatten(), lambda values: self._settle(solver, values.reshape(self.summary.shape)))

    def _settle(self, solver, summary):
        solver._cable_raw_theta_norms = {
            f"cable_{cable.actor.source_index}_theta": float(summary[index, 0])
            for index, cable in enumerate(self.cables)
        }
        if np.any(summary[:, 1]):
            # An evaluation rejection: the free common spin carries a net load and has no static solution.
            raise _StepFailure(
                solver.Status.CABLE_SPIN_INCOMPATIBLE, "Cable common-angle mode has incompatible net torque"
            )

    def commit(self, preconditioner):
        """Freeze pins for the operator that PCG is about to solve."""
        if not self.cables:
            return
        wp.copy(self.accepted_pins, self.pins)
        if preconditioner is not None:
            preconditioner.set_gauge_rows(self.pins)

    def project(self, solver):
        if not self.cables:
            return
        self._remove_mean(
            solver,
            solver._delta,
            self.accepted_pins,
            self.direction_terms,
            self.direction_reduction,
            "cable_gauge_project",
        )

    def _remove_mean(self, solver, values, pins, terms, reduction, segment, *, removed=None):
        """Subtract, in FP64, each pinned cable's mean over its free-angle rows of ``values``; ``removed``
        receives each pinned cable's removed sum (NaN when not pinned)."""
        buffers = [self.row_actor, self.counts, pins, reduction.result, values]
        recorded = [] if removed is None else [removed]

        def execute():
            wp.launch(_direction_terms, values.size, [values, terms], device=self.device)
            reduction.reduce(terms)
            if removed is not None:
                wp.launch(_removed_net, pins.size, [pins, reduction.result, removed], device=self.device)
            wp.launch(_project, values.size, buffers, device=self.device)

        # Removing the mean changes values; a warmup would apply it an extra time.
        solver._graphs.run(segment, (), [*buffers, *recorded, terms, *reduction.buffers()], execute, warmup=False)


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        scalars2d = wp.array2d[dtype]
        cable = _record_type(dtype)
        # The gauge sums its loads and raw torques in FP64 whatever the solver precision.
        wp.overload(_gauge_terms, {"cables": wp.array[cable], "torque": scalars, "contact": scalars})
        wp.overload(_factor_modes, {"values": scalars, "weights": scalars})
        wp.overload(_qualify, {"tolerance": dtype, "summary": scalars2d})
        wp.overload(_direction_terms, {"delta": scalars})
        wp.overload(_project, {"delta": scalars})


_declare_overloads()
