# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-world record of one step: its conclusion, where a failure arose and the loop counters."""

import numpy as np
import warp as wp

from .solver_types import _StepFailure

#: Where a failure that concluded the step arose: candidate refresh, an evaluation, the assembly and its
#: linear statuses, the convergence assessment, the iteration's own conclusions (stagnation, exhausted
#: ladder), the check before publication, publication, or an exception from anywhere else in the loop.
#: A step that ends without a failure, published or not, has phase ``none``.
PHASES = ("none", "refresh", "evaluate", "assemble", "assess", "iterate", "final", "publish", "exception")

#: Counters and scalars copied from the step's Stats into the record.
COUNTERS = (
    "nonlinear_iterations",
    "matrix_assembly_count",
    "regularization_retries",
    "line_search_iterations",
    "linear_iterations",
    "linear_scheduled_slots",
)
SCALARS = ("accepted_alpha", "lambda_value", "min_det_f")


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
    line_search_iterations: int
    linear_iterations: int
    linear_scheduled_slots: int
    accepted_alpha: wp.float64
    lambda_value: wp.float64
    min_det_f: wp.float64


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
        self.status = self.message = None
        self.phase = self._concluded_phase = "none"

    @property
    def failed(self):
        """Whether a failure is pending."""
        return self.status is not None

    def begin_step(self):
        self.status = self.message = None
        self.phase = self._concluded_phase = "none"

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

    def publish(self, stats, published):
        """Write the step's conclusion and counters for every world to the device record."""
        host = self.host
        host["step_generation"] = stats.step_generation
        host["status"] = self._codes[stats.status]
        host["phase"] = PHASES.index(self.phase if self.failed else self._concluded_phase)
        host["published"] = int(published)
        host["converged"] = int(stats.converged)
        for name in (*COUNTERS, *SCALARS):
            host[name] = getattr(stats, name)
        self.record.assign(host)

    def read(self):
        """Return the device record as a host array (one blocking read)."""
        return self.record.numpy()
