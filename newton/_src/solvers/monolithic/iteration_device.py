# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native-precision device reductions for the synchronous outer Newton loop."""

from typing import Any

import numpy as np
import warp as wp

from .pcg_common import LINEAR_ROUNDING_CAP, linear_rounding, world_group_data
from .reductions import SegmentedReduction

wp.set_module_options({"fuse_fp": False})

#: Conclusion of an assessment, per world.
NEED_DIRECTION, CONVERGED, STAGNATED, BUDGET_EXHAUSTED, NONFINITE = range(5)
#: Outcome of a direction's posterior check, per world.
DIRECTION_ACCEPTED, DIRECTION_NONFINITE, DIRECTION_INACCURATE = range(3)
#: Decision on a line-search trial, per world.
TRIAL_REJECTED, TRIAL_ACCEPTED, TRIAL_OUTSIDE, TRIAL_NONFINITE, TRIAL_INVALID = range(5)
#: Columns of a world's row in the trial packet.
TRIAL_COLUMNS = (
    "outside",
    "status",
    "armijo",
    "resnorm",
    "improved",
    "slope",
    "energy_noise",
    "residual_noise",
    "slope_noise",
    "merit",
    "unrepresentable",
)


@wp.kernel
def assessment_rows(
    r: wp.array[Any],
    reference: wp.array[Any],
    tau: wp.array[Any],
    scale: wp.array[Any],
    terms: wp.array2d[Any],
    rhs: wp.array[Any],
):
    i = wp.tid()
    scaled = scale[i] * r[i]
    a, b = r[i] / tau[i], reference[i] / tau[i]
    rhs[i] = -scaled
    terms[0, i] = scaled * scaled
    terms[1, i] = r[i] * r[i]
    terms[2, i] = a * a
    terms[3, i] = b * b
    terms[4, i] = scale[i] * tau[i]


@wp.struct
class _AssessmentPacket:
    # Transport both native precisions losslessly; counts remain integers.
    rhs_square: wp.float64
    raw_square: wp.float64
    residual_square: wp.float64
    reference_square: wp.float64
    minimum: wp.float64
    worst: wp.float64
    limited: int
    merit_square: wp.float64
    # The device's decision: each group's linear residual limit, each world's merit and conclusion.
    limit: wp.float64
    merit: wp.float64
    conclusion: int


@wp.kernel
def _decide_assessment(
    evaluation: wp.array2d[wp.float64],
    sums: wp.array2d[Any],
    worst: wp.array[Any],
    square_sum: wp.array[Any],
    criterion_world: wp.array[int],
    group_world: wp.array[int],
    aggregate: wp.array[int],
    rows: wp.array[int],
    iteration: wp.array[int],
    newton_max: wp.array[int],
    tolerance: wp.array[Any],
    small: wp.array[int],
    energy: wp.array[Any],
    absolute: wp.array[Any],
    merit: wp.array[Any],
    best_energy: wp.array[Any],
    best_merit: wp.array[Any],
    limits: wp.array[Any],
    pcg_limits: wp.array[wp.float32],
    pcg_absolute: wp.array[wp.float32],
    running: wp.array[int],
    conclusion: wp.array[int],
):
    """Conclude one world's iterate and set the limits of its next linear solve.

    ``evaluation`` is the packet of the accepted evaluation that precedes the
    assessment. Comparisons are written out so that they select as the host
    reference does (Python ``min`` and ``max`` keep their first argument on a tie).
    A world that is not ``running`` has its conclusion: nothing of it is written.
    """
    w = wp.tid()
    if running[w] == 0:
        return
    bad = int(0)
    if not wp.isfinite(square_sum[w]):
        bad = 1
    ratio = sums.dtype(0.0)
    for g in range(worst.shape[0]):
        if criterion_world[g] == w:
            if not wp.isfinite(worst[g]):
                bad = 1
            if worst[g] > ratio:
                ratio = worst[g]
    value = wp.sqrt(square_sum[w] / sums.dtype(wp.max(1, rows[w])))
    e = sums.dtype(evaluation[w, 0])
    energy[w] = e
    absolute[w] = sums.dtype(evaluation[w, 1])
    merit[w] = value
    if e < best_energy[w]:
        best_energy[w] = e
    if value < best_merit[w]:
        best_merit[w] = value
    # Inexact Newton with one forcing term per world: each direction reduces the world's whole scaled
    # residual by the linear tolerance, or already lies within half of every row tolerance.
    forcing = tolerance[0] * wp.sqrt(sums[aggregate[w], 0])
    largest = sums.dtype(0.0)
    first = int(1)
    for g in range(group_world.shape[0]):
        if group_world[g] == w:
            limit = sums.dtype(0.5) * sums[g, 4]
            if forcing > limit:
                limit = forcing
            limits[g] = limit
            pcg_limits[g] = wp.float32(limit)
            if first == 1 or limit > largest:
                largest = limit
                first = 0
    pcg_absolute[w] = wp.float32(largest)
    code = int(0)  # NEED_DIRECTION
    if bad == 1:
        code = 4  # NONFINITE
    elif ratio <= sums.dtype(1.0):
        code = 1  # CONVERGED
    elif small[w] != 0:
        code = 2  # STAGNATED
    elif iteration[0] >= newton_max[0]:
        code = 3  # BUDGET_EXHAUSTED
    conclusion[w] = code


@wp.kernel
def _pack_assessment(
    sums: wp.array2d[Any],
    worst: wp.array[Any],
    limited: wp.array[int],
    square_sum: wp.array[Any],
    limits: wp.array[Any],
    merit: wp.array[Any],
    conclusion: wp.array[int],
    packet: wp.array[_AssessmentPacket],
):
    i = wp.tid()
    value = _AssessmentPacket()
    if i < sums.shape[0]:
        value.rhs_square = wp.float64(sums[i, 0])
        value.raw_square = wp.float64(sums[i, 1])
        value.residual_square = wp.float64(sums[i, 2])
        value.reference_square = wp.float64(sums[i, 3])
        value.minimum = wp.float64(sums[i, 4])
    if i < worst.shape[0]:
        value.worst = wp.float64(worst[i])
        value.limited = limited[i]
    if i == 0:
        value.merit_square = wp.float64(square_sum[0])
    if i < limits.shape[0]:
        value.limit = wp.float64(limits[i])
    if i < conclusion.shape[0]:
        value.merit = wp.float64(merit[i])
        value.conclusion = conclusion[i]
    packet[i] = value


@wp.kernel
def unrepresentable_rows(
    effective: wp.array[Any], coordinates: wp.array[Any], eps: Any, world: wp.array[int], count: wp.array[int]
):
    # Count, per world, the rows that moved by more than their coordinate rounding.
    i = wp.tid()
    if wp.abs(effective[i]) > eps * coordinates[i]:
        wp.atomic_add(count, world[i], 1)


@wp.kernel
def _posterior_chunks(
    error: wp.array[Any],
    rhs: wp.array[Any],
    magnitude: wp.array[Any],
    original: wp.array[Any],
    regularization: wp.array[Any],
    coefficient: wp.array[Any],
    rows: wp.array[int],
    starts: wp.array[int],
    ends: wp.array[int],
    partials: wp.array2d[Any],
):
    chunk = wp.tid()
    e, b, m, o, t = error.dtype(0), error.dtype(0), error.dtype(0), error.dtype(0), error.dtype(0)
    for j in range(starts[chunk], ends[chunk]):
        row = rows[j]
        e += error[row] * error[row]
        b += rhs[row] * rhs[row]
        m += magnitude[row] * magnitude[row]
        if coefficient[0] != coefficient.dtype(0):
            o += original[row] * original[row]
            t += regularization[row] * regularization[row]
    if coefficient[0] == coefficient.dtype(0):
        o = e
    partials[chunk, 0] = e
    partials[chunk, 1] = b
    partials[chunk, 2] = m
    partials[chunk, 3] = o
    partials[chunk, 4] = t


@wp.kernel
def _posterior_groups(
    partials: wp.array2d[Any], offsets: wp.array[int], internal: wp.array[Any], packet: wp.array2d[Any]
):
    group, metric = wp.tid()
    # Five squared norms followed by the already computed PCG internal norm.
    if metric == 5:
        packet[group, metric] = internal[group]
    else:
        value = partials.dtype(0)
        for j in range(offsets[group], offsets[group + 1]):
            value += partials[j, metric]
        packet[group, metric] = value


@wp.kernel
def _decide_posterior(
    packet: wp.array2d[Any],
    limits: wp.array[Any],
    group_world: wp.array[int],
    rounding: Any,
    cap: Any,
    direction: wp.array[int],
):
    """Qualify one world's direction by its true residual, group by group.

    Columns 0 to 5 of ``packet`` hold each group's squared norms and the PCG
    internal norm. The limit and rounding floor each group was held to go to
    columns 6 and 7, the world's outcome to column 8.
    """
    w = wp.tid()
    code = int(0)  # DIRECTION_ACCEPTED
    for g in range(group_world.shape[0]):
        if group_world[g] == w:
            error = wp.sqrt(packet[g, 0])
            # The stored direction resolves its residual only to the rounding of |A| |y|, capped
            # relative to the right-hand side.
            floor = rounding * wp.sqrt(packet[g, 2])
            capped = cap * wp.sqrt(packet[g, 1])
            if capped < floor:
                floor = capped
            limit = limits[g]
            if floor > limit:
                limit = floor
            packet[g, 6] = limit
            packet[g, 7] = floor
            if not wp.isfinite(error):
                code = 1  # DIRECTION_NONFINITE
            elif code == 0 and not (error <= limit):
                code = 2  # DIRECTION_INACCURATE
    direction[w] = code
    for g in range(group_world.shape[0]):
        if group_world[g] == w:
            packet[g, 8] = packet.dtype(code)


@wp.kernel
def trial_rows(
    r: wp.array[Any],
    scale: wp.array[Any],
    direction: wp.array[Any],
    effective: wp.array[Any],
    terms: wp.array2d[Any],
):
    i = wp.tid()
    step = effective[i] / scale[i]
    terms[0, i] = r[i] * effective[i]
    terms[1, i] = wp.abs(r[i] * direction[i])
    terms[2, i] = step * step
    terms[3, i] = effective[i] * effective[i]
    terms[4, i] = terms.dtype(0)


@wp.kernel
def _pack_trial(sums: wp.array2d[Any], packet: wp.array2d[wp.float64]):
    # One row per row group; the rows after them hold each world's decision.
    group, metric = wp.tid()
    packet[group, metric] = wp.float64(sums[group, metric])


@wp.kernel
def _decide_trial(
    evaluation: wp.array2d[wp.float64],
    sums: wp.array2d[Any],
    square_sum: wp.array[Any],
    aggregate: wp.array[int],
    rows: wp.array[int],
    alpha: wp.array[Any],
    domain: wp.array[int],
    unrepresentable: wp.array[int],
    energy: wp.array[Any],
    absolute: wp.array[Any],
    merit: wp.array[Any],
    best_energy: wp.array[Any],
    best_merit: wp.array[Any],
    eps: Any,
    tiny: Any,
    armijo_fraction: Any,
    small: wp.array[int],
    deciding: wp.array[int],
    accept: wp.array[int],
    packet: wp.array2d[wp.float64],
):
    """Decide one world's evaluated trial: Armijo or residual-norm acceptance with rounding allowances.

    The arithmetic follows ``iteration.acceptance`` and its caller term by
    term in the solver precision. ``evaluation`` is the packet of the trial's
    evaluation; ``energy``, ``absolute`` and ``merit`` describe the accepted
    iterate. The world's row of ``packet`` receives the decision (see
    ``TRIAL_COLUMNS``); ``accept`` and, on acceptance, ``small`` are updated.
    A world that is not ``deciding`` has no trial to judge: it accepts
    nothing, and its row and its ``small`` are left as they were.
    """
    w = wp.tid()
    if deciding[w] == 0:
        accept[w] = 0
        return
    row = sums.shape[0] + w
    te = sums.dtype(evaluation[w, 0])
    ta = sums.dtype(evaluation[w, 1])
    trial_merit = wp.sqrt(square_sum[w] / sums.dtype(wp.max(1, rows[w])))
    weighted = sums[aggregate[w], 1]
    step = alpha[w]
    slope = sums[aggregate[w], 0] / step
    e = energy[w]
    m = merit[w]
    # Rounding allowances for energy, merit and slope.
    allowance = sums.dtype(128.0) * eps
    scale = tiny
    if absolute[w] > scale:
        scale = absolute[w]
    if ta > scale:
        scale = ta
    en = allowance * scale
    scale = tiny
    if m > scale:
        scale = m
    if trial_merit > scale:
        scale = trial_merit
    rn = allowance * scale
    scale = tiny
    if weighted > scale:
        scale = weighted
    sn = allowance * scale
    status = int(0)  # TRIAL_REJECTED
    a = int(0)
    r = int(0)
    improved = int(0)
    if domain[w] != 0:
        status = 2  # TRIAL_OUTSIDE
    elif not (
        wp.isfinite(e) and wp.isfinite(te) and wp.isfinite(slope) and wp.isfinite(m) and wp.isfinite(trial_merit)
    ):
        status = 3  # TRIAL_NONFINITE
    elif not (
        step > sums.dtype(0.0)
        and step <= sums.dtype(1.0)
        and wp.isfinite(en)
        and en >= sums.dtype(0.0)
        and wp.isfinite(rn)
        and rn >= sums.dtype(0.0)
        and wp.isfinite(sn)
        and sn >= sums.dtype(0.0)
    ):
        status = 4  # TRIAL_INVALID
    else:
        if slope < -sn and te <= e + armijo_fraction * step * slope + en:
            a = 1
        if trial_merit <= m + rn:
            r = 1
        # Either metric may rise, but alternating rises must not undo both records.
        if a == 1 and not (te <= best_energy[w] + en):
            a = 0
        if r == 1 and not (trial_merit <= best_merit[w] + rn):
            r = 0
        if a == 1 or r == 1:
            status = 1  # TRIAL_ACCEPTED
            if (a == 1 and te < e - en) or (r == 1 and trial_merit < m - rn):
                improved = 1
    if status == 1:
        accept[w] = 1
        # No coordinate changed by more than its rounding: further iterations cannot move.
        if unrepresentable[w] == 0:
            small[w] = 1
        else:
            small[w] = 0
    else:
        accept[w] = 0
    packet[row, 0] = wp.float64(domain[w])
    packet[row, 1] = wp.float64(status)
    packet[row, 2] = wp.float64(a)
    packet[row, 3] = wp.float64(r)
    packet[row, 4] = wp.float64(improved)
    packet[row, 5] = wp.float64(slope)
    packet[row, 6] = wp.float64(en)
    packet[row, 7] = wp.float64(rn)
    packet[row, 8] = wp.float64(sn)
    packet[row, 9] = wp.float64(trial_merit)
    packet[row, 10] = wp.float64(unrepresentable[w])


class _Decisions:
    """Per-world state of the nonlinear decisions, kept on the device.

    The assessment writes each world's conclusion, its energy and merit, the
    running best of both and the limits of its next linear solve; the posterior
    check writes whether its direction qualifies; the trial decision writes the
    acceptance. The host loop reads these through its packets and does not feed
    its own arithmetic back.

    Args:
        world_count: Number of worlds.
        group_count: Number of layout row groups.
        criterion_count: Number of convergence groups.
        row_count: Number of scalar rows.
        dtype: Solver scalar type.
        device: Device of the arrays.
        group_world: World of every layout group; omitted for one world.
        criterion_world: World of every convergence group; omitted for one world.
        aggregate: Index of each world's group over all its rows; omitted for one world.
        rows: Row count of each world; omitted for one world.
    """

    def __init__(
        self,
        world_count,
        group_count,
        criterion_count,
        row_count,
        *,
        dtype,
        device,
        group_world=None,
        criterion_world=None,
        aggregate=None,
        rows=None,
    ):
        if int(world_count) < 1:
            raise ValueError(f"Decisions need at least one world, got {world_count}")
        self.world_count = count = int(world_count)
        maps = {
            "group_world": (group_world, group_count, np.zeros(group_count, dtype=np.int32)),
            "criterion_world": (criterion_world, criterion_count, np.zeros(criterion_count, dtype=np.int32)),
            "aggregate": (aggregate, count, np.zeros(count, dtype=np.int32)),
            "rows": (rows, count, np.full(count, row_count, dtype=np.int32)),
        }
        for name, (given, size, single) in maps.items():
            if given is None and count != 1:
                raise ValueError(f"Decisions of {count} worlds need {name}")
            values = np.asarray(single if given is None else given, dtype=np.int32)
            if values.shape != (size,):
                raise ValueError(f"{name} has shape {values.shape}, expected ({size},)")
            setattr(self, name, wp.array(values, dtype=int, device=device))
            if name == "aggregate":
                #: Host copy of ``aggregate``: the index of each world's group over all its rows.
                self.aggregate_host = values.copy()
        for name in ("energy", "absolute", "merit", "best_energy", "best_merit"):
            setattr(self, name, wp.zeros(count, dtype=dtype, device=device))
        for name in ("small", "conclusion", "direction"):
            setattr(self, name, wp.zeros(count, dtype=int, device=device))
        # Which worlds the next assessment concludes and which worlds' trial the next decision judges. The
        # host loop owns both and writes them when they change; outside a step they hold every world.
        self.running = wp.ones(count, dtype=int, device=device)
        self.deciding = wp.ones(count, dtype=int, device=device)
        self._masks = {"running": (1,) * count, "deciding": (1,) * count}
        self.iteration = wp.zeros(1, dtype=int, device=device)
        self.newton_max = wp.zeros(1, dtype=int, device=device)
        self.tolerance = wp.zeros(1, dtype=dtype, device=device)
        self.limits = wp.zeros(group_count, dtype=dtype, device=device)
        # The PCG plan keeps its limits in single precision, as the host upload did.
        self.pcg_limits = wp.zeros(group_count, dtype=wp.float32, device=device)
        self.pcg_absolute = wp.zeros(count, dtype=wp.float32, device=device)
        self._bound = None

    def set_mask(self, name, worlds):
        """Write the mask ``running`` or ``deciding`` when it differs from what the device holds."""
        values = tuple(int(bool(value)) for value in worlds)
        if len(values) != self.world_count:
            raise ValueError(f"The mask {name} has {len(values)} entries, expected one per world ({self.world_count})")
        if values != self._masks[name]:
            getattr(self, name).assign(np.array(values, dtype=np.int32))
            self._masks[name] = values

    def every_world(self):
        """Let the assessment and the trial decision act on every world again, as outside a step."""
        for name in self._masks:
            self.set_mask(name, (1,) * self.world_count)

    def begin_step(self, newton_max, tolerance):
        """Reset the running bests and the stagnation flags, and bind the step's iteration budget."""
        self.every_world()
        self.best_energy.fill_(float("inf"))
        self.best_merit.fill_(float("inf"))
        self.small.zero_()
        # The budget and the linear tolerance rarely change between steps; write them only when they do.
        bound = (int(newton_max), float(tolerance))
        if bound != self._bound:
            self.newton_max.fill_(bound[0])
            self.tolerance.fill_(tolerance)
            self._bound = bound

    def assessment_buffers(self):
        return (
            self.criterion_world,
            self.group_world,
            self.aggregate,
            self.rows,
            self.iteration,
            self.newton_max,
            self.tolerance,
            self.small,
            self.energy,
            self.absolute,
            self.merit,
            self.best_energy,
            self.best_merit,
            self.limits,
            self.pcg_limits,
            self.pcg_absolute,
            self.running,
            self.conclusion,
        )


def initialize(solver):
    """Allocate overwrite-only scratch once, without changing physical owners."""
    self = solver
    n, device, dtype = self._complete_r.size, self.model.device, self._dtype
    for name in ("_accepted_r", "_reference_device", "_effective_device", "_stats_residual"):
        setattr(self, name, wp.zeros(n, dtype=dtype, device=device))
    self._row_terms = wp.zeros((5, n), dtype=dtype, device=device)
    # The row groups of every world, world after world; for one world these are the layout's groups.
    groups = self._layout.world_groups
    self._group_reduction = SegmentedReduction(
        n,
        [np.arange(start, start + count) for _, _, start, count in groups],
        5,
        dtype=dtype,
        device=device,
    )
    group_count, worlds = len(groups), self._states.worlds.count
    rows = self._criterion.rows
    criterion_count = len(rows.names)
    group_world, group_start = world_group_data(self._layout)
    self._decisions = _Decisions(
        worlds,
        group_count,
        criterion_count,
        n,
        dtype=dtype,
        device=device,
        group_world=group_world,
        criterion_world=np.zeros(criterion_count, dtype=np.int32) if rows.worlds is None else rows.worlds,
        # A world's group over all its rows is its first.
        aggregate=group_start[:-1],
        rows=np.diff(self._layout.world_segments),
    )
    # Six norms per group, then the limit, the rounding floor and the outcome of the posterior check.
    self._posterior_packet = wp.zeros((group_count, 9), dtype=dtype, device=device)
    self._assessment_packet = wp.zeros(
        max(1, group_count, criterion_count, worlds), dtype=_AssessmentPacket, device=device
    )
    self._unrepresentable = wp.zeros(worlds, dtype=int, device=device)
    # One row per group (five sums) and one per world (its decision). Float64 transports both
    # native precisions losslessly, as the assessment packet does.
    self._trial_packet = wp.zeros((group_count + worlds, len(TRIAL_COLUMNS)), dtype=wp.float64, device=device)


def posterior(solver, error):
    """Read external and PCG-internal norms together in fixed column order."""
    self = solver
    reduction = self._group_reduction
    internal = self._linear._masked_pcg_plan.norms
    inputs = [
        error,
        self._rhs,
        self._post_magnitude,
        self._post_original,
        self._post_regularization,
        self._post_lambda,
        reduction.rows,
        reduction.starts,
        reduction.ends,
        reduction.partials,
    ]

    decisions = self._decisions
    decide = [
        self._posterior_packet,
        decisions.limits,
        decisions.group_world,
        self._dtype(linear_rounding(self._dtype)),
        self._dtype(LINEAR_ROUNDING_CAP),
        decisions.direction,
    ]

    def execute():
        wp.launch(_posterior_chunks, reduction.starts.size, inputs, device=self.model.device)
        wp.launch(
            _posterior_groups,
            (self._posterior_packet.shape[0], 6),
            [reduction.partials, reduction.offsets, internal, self._posterior_packet],
            device=self.model.device,
        )
        wp.launch(_decide_posterior, decisions.world_count, decide, device=self.model.device)

    self._graphs.run(
        "nonlinear_posterior_norms",
        (),
        [*inputs, reduction.offsets, internal, self._posterior_packet, decide[1], decide[2], decide[5]],
        execute,
    )
    values = self._posterior_packet.numpy()
    values[:, :5] = np.sqrt(values[:, :5])
    return values


def trial(solver, residual, effective):
    """Read slope, noise scale and actual per-group step norms together."""
    self = solver
    reduction = self._group_reduction
    buffers = [residual, self._linear.scale, self._delta, effective, self._row_terms]

    def execute():
        wp.launch(trial_rows, residual.size, buffers, device=self.model.device)
        reduction.reduce(self._row_terms)

    self._graphs.run("nonlinear_trial", (), [*buffers, *reduction.buffers()], execute)
    return reduction.result.numpy()


def trial_packet(solver, residual, effective, eps, domain_flags, alpha, accept):
    """Decide the evaluated trial on the device and read the decision with its summaries.

    The caller has launched the domain checks into ``domain_flags`` and the
    criterion on the trial residual, and the trial's evaluation is the last
    one. ``accept`` receives each world's acceptance.
    """
    self = solver
    reduction, decisions = self._group_reduction, self._decisions
    buffers = [residual, self._linear.scale, self._delta, effective, self._row_terms]

    def execute():
        wp.launch(trial_rows, residual.size, buffers, device=self.model.device)
        reduction.reduce(self._row_terms)

    self._graphs.run("nonlinear_trial", (), [*buffers, *reduction.buffers()], execute)
    self._unrepresentable.zero_()
    wp.launch(
        unrepresentable_rows,
        effective.size,
        [effective, self._coordinates, self._dtype(eps), self._states.worlds.world("row"), self._unrepresentable],
        device=self.model.device,
    )
    wp.launch(_pack_trial, reduction.result.shape, [reduction.result, self._trial_packet], device=self.model.device)
    wp.launch(
        _decide_trial,
        decisions.world_count,
        [
            self._problem.evaluation_packet,
            reduction.result,
            self._criterion.square_sum,
            decisions.aggregate,
            decisions.rows,
            alpha,
            domain_flags,
            self._unrepresentable,
            decisions.energy,
            decisions.absolute,
            decisions.merit,
            decisions.best_energy,
            decisions.best_merit,
            self._dtype(eps),
            self._dtype(1e-30),
            self._dtype(1.0e-4),
            decisions.small,
            decisions.deciding,
            accept,
            self._trial_packet,
        ],
        device=self.model.device,
    )
    return self._trial_packet.numpy()


def assessment(solver, residual, reference):
    """Build the RHS, conclude the iterate on the device and collect its summaries at one boundary."""
    self = solver
    reduction, criterion, decisions = self._group_reduction, self._criterion, self._decisions
    inputs = [residual, reference, criterion.tau, self._linear.scale, self._row_terms, self._rhs]
    evaluation = self._problem.evaluation_packet

    def execute():
        wp.launch(assessment_rows, residual.size, inputs, device=self.model.device)
        reduction.reduce(self._row_terms, minimum=4)
        criterion.assess(residual)
        wp.launch(
            _decide_assessment,
            decisions.world_count,
            [evaluation, reduction.result, criterion.worst, criterion.square_sum, *decisions.assessment_buffers()],
            device=self.model.device,
        )
        wp.launch(
            _pack_assessment,
            self._assessment_packet.size,
            [
                reduction.result,
                criterion.worst,
                criterion.limited,
                criterion.square_sum,
                decisions.limits,
                decisions.merit,
                decisions.conclusion,
                self._assessment_packet,
            ],
            device=self.model.device,
        )

    self._graphs.run(
        "nonlinear_assessment",
        (),
        [
            *inputs,
            *reduction.buffers(),
            *criterion.buffers(),
            evaluation,
            *decisions.assessment_buffers(),
            self._assessment_packet,
        ],
        execute,
    )
    return self._assessment_packet.numpy()


def representable(solver, effective, eps):
    """Return whether no accepted row moved by more than its coordinate rounding."""
    self = solver
    self._unrepresentable.zero_()
    wp.launch(
        unrepresentable_rows,
        effective.size,
        [effective, self._coordinates, self._dtype(eps), self._states.worlds.world("row"), self._unrepresentable],
        device=self.model.device,
    )
    return not bool(self._unrepresentable.numpy().any())
