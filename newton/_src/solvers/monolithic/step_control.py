# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-world record of one step: its conclusion, where a failure arose and the loop counters."""

import numpy as np
import warp as wp

from .solver_types import _StepFailure

#: Where a failure that concluded the step arose: candidate refresh, an evaluation, the assembly and its
#: linear statuses, the convergence assessment, the iteration's own conclusions (stagnation, exhausted
#: ladder), the check before publication, publication, an exception from anywhere else in the loop, or
#: the checks of the incoming state and the inputs (one world of several; one world alone raises).
#: A step that ends without a failure, published or not, has phase ``none``.
PHASES = ("none", "refresh", "evaluate", "assemble", "assess", "iterate", "final", "publish", "exception", "input")

#: Counters and scalars copied from the step's Stats into the record.
COUNTERS = (
    "nonlinear_iterations",
    "matrix_assembly_count",
    "regularization_retries",
    "predictor_fallbacks",
    "line_search_iterations",
    "linear_iterations",
    "linear_scheduled_slots",
)
SCALARS = ("accepted_alpha", "lambda_value", "min_det_f", "convergence_ratio")

#: Fields of the record that no Stats field carries; they are written from the step's tally for any number
#: of worlds. ``inverted_tet``: the tet (numbered within its world) with the smallest det F when the world
#: failed with an inverted tet, else -1. The contact counts are those of the world's last accepted
#: evaluation, or of the trial that overflowed: the candidates selected for the world (-1 without a
#: selection), and what the world used, requested and dropped in its contact pool, in the pool's units
#: (the request is what its share of the capacity must hold). ``root_saturation``: two bits for each
#: floating root of the world in its order, force limited (bit 0) and torque limited (bit 1), of the
#: published step.
WORLD_FIELDS = (
    "inverted_tet",
    "contact_candidates",
    "contact_used",
    "contact_requested",
    "contact_dropped",
    "root_saturation",
)


@wp.struct
class _ControlRecord:
    step_generation: wp.int64  # the step the entry describes; a step that raised leaves the previous one
    status: int  # index into the solver's Status values
    phase: int  # index into PHASES; 0 unless a failure concluded the step
    published: int
    converged: int
    nonlinear_iterations: int
    matrix_assembly_count: int
    regularization_retries: int
    predictor_fallbacks: int  # restarts of the world's step from its start (0 or 1)
    line_search_iterations: int
    linear_iterations: int
    linear_scheduled_slots: int
    accepted_alpha: wp.float64
    lambda_value: wp.float64
    min_det_f: wp.float64
    convergence_ratio: wp.float64  # largest |r| / tau over the world's rows at its last assessment
    inverted_tet: int
    contact_candidates: int
    contact_used: int
    contact_requested: int
    contact_dropped: int
    root_saturation: int


class _StepControl:
    """Carry a step's failure through the Newton loop without exceptions and publish its record.

    The methods the loop calls record a failure here and return; the loop
    tests ``failed`` and concludes. Evaluation and assembly themselves, which
    tools observe and call outside a step, still raise; the loop-facing
    methods catch that at once. The scalar decisions are taken on the host, so
    the device record is written once, when the step ends, and is left
    unchanged by a step that raises. With one world the single entry
    describes the step; the record has one entry per world.

    Args:
        world_count: Number of worlds.
        statuses: The solver's status values; a record stores their index.
        device: Device of the record.
    """

    def __init__(self, world_count, statuses, *, device):
        self.statuses = tuple(statuses)
        self._codes = {status: index for index, status in enumerate(self.statuses)}
        self.host = np.zeros(world_count, dtype=_ControlRecord.numpy_dtype())
        self.record = wp.zeros(world_count, dtype=_ControlRecord, device=device)
        self.world_count = int(world_count)
        self.status = self.message = None
        self.phase = self._concluded_phase = "none"
        #: The conclusion of every world's Newton loop in this step: ``None`` while it runs, then
        #: ``(status, message, phase)``; the message is ``None`` and the phase ``"none"`` without a failure.
        self.worlds = [None] * self.world_count
        #: Trials each world accepted in this step.
        self.accepted = [0] * self.world_count
        #: The restart of each world from the step start in this step: ``None`` or ``(trigger, reason)``.
        self.restarts = [None] * self.world_count
        #: Each world's own counters and scalars of this step, by the names of the record's fields.
        self.tally = self._empty_tally()

    @property
    def failed(self):
        """Whether a failure is pending."""
        return self.status is not None

    def _empty_tally(self):
        tally = np.zeros(
            self.world_count,
            dtype=[
                *((name, np.int64) for name in (*COUNTERS, *WORLD_FIELDS)),
                *((name, np.float64) for name in SCALARS),
            ],
        )
        for name in SCALARS:
            tally[name] = np.nan
        tally["inverted_tet"] = -1
        return tally

    def count(self, name, worlds, amounts=1):
        """Add to the counter ``name`` of the worlds whose flag is set; ``amounts`` is one value or one per world."""
        for world, selected in enumerate(worlds):
            if selected:
                self.tally[name][world] += amounts if np.isscalar(amounts) else amounts[world]

    def note(self, name, worlds, values):
        """Set the counter or scalar ``name`` of the worlds whose flag is set; one value or one per world."""
        for world, selected in enumerate(worlds):
            if selected:
                self.tally[name][world] = values if np.isscalar(values) else values[world]

    def begin_step(self):
        self.status = self.message = None
        self.phase = self._concluded_phase = "none"
        self.worlds = [None] * self.world_count
        self.accepted = [0] * self.world_count
        self.restarts = [None] * self.world_count
        self.tally = self._empty_tally()

    def restart(self, world, trigger, reason):
        """Keep that a world restarted from the step start, with what triggered it; a world restarts once."""
        if self.restarts[world] is not None:
            raise RuntimeError(f"World {world} already restarted from the step start; {trigger}: {reason}")
        self.restarts[world] = (trigger, reason)
        self.tally["predictor_fallbacks"][world] = 1

    def unmoved(self, world):
        """Whether a world restarted from the step start and has accepted no trial since."""
        return self.restarts[world] is not None and self.accepted[world] == 0

    def conclude(self, world, status, message=None, phase="none"):
        """Keep the conclusion of one world's Newton loop; a world concludes once.

        A conclusion with a message is a failure. With one world it is also
        the step's pending failure, as :meth:`fail` records it.
        """
        if self.worlds[world] is not None:
            return
        if phase not in PHASES:
            raise ValueError(f"Unknown failure phase {phase!r}")
        self.worlds[world] = (status, message, phase)
        if message is not None and self.world_count == 1:
            self.fail(status, message, phase)

    @property
    def running(self):
        """Whether each world's Newton loop has not concluded."""
        return [conclusion is None for conclusion in self.worlds]

    def end_step(self):
        """Drop a pending failure once the step has concluded; the published record keeps it."""
        self.status = self.message = None
        self.phase = "none"

    def fail(self, status, message, phase):
        """Record a failure and return ``None``; a pending failure is kept."""
        if phase not in PHASES:
            raise ValueError(f"Unknown failure phase {phase!r}")
        if self.status is None:
            self.status, self.message, self.phase = status, message, phase
        return None

    def take(self):
        """Return and clear the pending failure: the caller handles it without concluding the step."""
        failure = (self.status, self.message)
        self.status = self.message = None
        self.phase = "none"
        return failure

    def stop(self):
        """Turn the pending failure into the step's stopped conclusion and return its message."""
        self._concluded_phase = self.phase
        return self.take()[1]

    def raise_failure(self):
        """Raise the pending failure for callers outside the loop that expect an exception."""
        status, message = self.take()
        raise _StepFailure(status, message)

    def publish(self, stats, published, worlds=None):
        """Write the step's conclusion and counters for every world to the device record.

        ``worlds`` gives each world's ``(status, phase, published)`` when the
        worlds concluded separately; the counters and scalars are then each
        world's own, from :attr:`tally`.
        """
        host = self.host
        host["step_generation"] = stats.step_generation
        if worlds is None:
            host["status"] = self._codes[stats.status]
            host["phase"] = PHASES.index(self.phase if self.failed else self._concluded_phase)
            host["published"] = int(published)
            host["converged"] = int(stats.converged)
        else:
            for world, (status, phase, out) in enumerate(worlds):
                host["status"][world] = self._codes[status]
                host["phase"][world] = PHASES.index(phase)
                host["published"][world] = int(out)
                host["converged"][world] = int(out and status.name == "SUCCESS")
        for name in (*COUNTERS, *SCALARS):
            host[name] = getattr(stats, name) if worlds is None else self.tally[name]
        for name in WORLD_FIELDS:
            host[name] = self.tally[name]
        self.record.assign(host)

    def read(self):
        """Return the device record as a host array (one blocking read)."""
        return self.record.numpy()
