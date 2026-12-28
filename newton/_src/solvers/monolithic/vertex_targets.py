# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-step targets of the fixed vertices of tets and cloths, read from the control of a step."""

import numpy as np
import warp as wp

from ...sim import Model
from . import state_checks


class FixedVertexTargets:
    """The fixed vertices of one kind (``"tet"`` or ``"cloth"``) and their targets in
    ``control._monolithic_<kind>.target_position``.

    ``target`` is the solver's array of step targets, one position [m] per particle; this writes only the entries of
    its own vertices. ``host`` marks these vertices on the host, ``prescribed`` on the device.
    """

    def __init__(self, kind, host, model_x, target):
        self.kind, self.host, self.model_x, self.target = kind, host, model_x, target
        self.any = bool(host.any())
        count, device = len(host), target.device
        self.prescribed = wp.array(host.astype(np.int32), dtype=int, device=device)
        self._status = wp.zeros(3, dtype=int, device=device)
        self._start = wp.array([count, count, 0], dtype=int, device=device)
        self._moved = False

    @property
    def namespace(self):
        return f"_monolithic_{self.kind}"

    def add_to(self, control):
        """Give ``control`` the targets of these vertices, at first the Model positions; nothing without vertices."""
        if self.any:
            namespace = Model.AttributeNamespace(self.namespace)
            namespace.target_position = wp.clone(self.model_x)
            setattr(control, self.namespace, namespace)

    def snapshot(self, control, state_in, checks):
        """Set the targets for this step, judged with the step's input checks (no read of its own).

        Without the namespace the targets are the Model positions; the step is refused while a vertex is elsewhere
        (it would be pulled back in one step).
        """
        namespace = getattr(control, self.namespace, None)
        if namespace is None:
            if self.any:
                self._hold(state_in, checks)
            return
        source, expected, count = getattr(namespace, "target_position", None), self.target, len(self.host)
        if not isinstance(source, wp.array) or (source.shape, source.dtype, source.device) != (
            expected.shape,
            expected.dtype,
            expected.device,
        ):
            raise ValueError(
                f"Invalid {self.kind} control: target_position must be a wp.array of {count} "
                f"{expected.dtype.__name__} on {expected.device}"
            )
        wp.copy(self._status, self._start)
        self._launch(state_checks.vertex_targets, [source, self.model_x, self.prescribed, self._status])
        self._apply(source, 1)
        self._moved = True

        def judge(status):
            if status[0] < count:
                raise ValueError(f"Nonfinite {self.kind} control target_position at particle {int(status[0])}")
            if status[1] < count:
                raise ValueError(
                    f"{self.kind.capitalize()} control target_position moves particle {int(status[1])} "
                    f"({int(status[2])} particle(s) in total) off its Model position, which is not a fixed {self.kind} "
                    f"vertex; only fixed {self.kind} vertices (inv_mass 0) follow targets"
                )

        checks.add(self._status, judge)

    def _hold(self, state_in, checks):
        wp.copy(self._status, self._start)
        self._launch(state_checks.fixed_off_model, [state_in.particle_q, self.model_x, self.prescribed, self._status])

        def judge(status):
            if status[1] < len(self.host):
                raise ValueError(
                    f"Fixed {self.kind} vertex {int(status[1])} ({int(status[2])} in total) is off its Model position "
                    f"and the step has no {self.kind} control; pass control.{self.namespace} (create_control()) to "
                    "keep or move the boundary"
                )

        checks.add(self._status, judge)
        if self._moved:
            self._apply(self.model_x, 0)
            self._moved = False

    def _apply(self, source, use_source):
        self._launch(
            state_checks.apply_vertex_targets,
            [source, self.model_x, self.prescribed, use_source, self._status, self.target],
        )

    def _launch(self, kernel, inputs):
        wp.launch(kernel, len(self.host), inputs, device=self.target.device)

    def moves(self, start):
        """For the report of a failed step: how far the targets are from the positions ``start``, or None when they are
        there. A host read."""
        ids = np.flatnonzero(self.host)
        if not ids.size:
            return None
        moves = np.linalg.norm(self.target.numpy()[ids].astype(float) - start.numpy()[ids], axis=1)
        if not moves.any():
            return None
        return (
            f"fixed {self.kind} vertices moved in this step, vertex {int(ids[moves.argmax()])} by {moves.max():.3g} m: "
            "try targets that move less per step"
        )
