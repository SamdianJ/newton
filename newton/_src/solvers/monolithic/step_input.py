# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Host copy of a rolled-back step's input, to tell when a later step rolls back from the same input.

A rollback returns the step's input, so stepping again with the same state, control and time step
repeats the failure. The solver keeps one copy, taken when a step rolls back, and compares the next
step's input with it. A step that does not follow a rollback takes no copy and reads nothing.
"""

import copy

import numpy as np
import warp as wp

from ...sim import Model

_SCALARS = (type(None), bool, int, float, str)


class _Unknown:
    """An attribute this comparison cannot read: inputs holding one never compare equal."""


def _plain(value):
    """Whether ``value`` is a scalar or a container of such values, which ``==`` compares safely."""
    if isinstance(value, _SCALARS):
        return True
    if isinstance(value, (tuple, list, frozenset)):
        return all(_plain(item) for item in value)
    if isinstance(value, dict):
        return all(_plain(key) and _plain(item) for key, item in value.items())
    return False


def _entries(owner, prefix=""):
    """Every attribute of a State or Control by name, descending into its attribute namespaces as
    ``State.assign`` does."""
    for name, value in sorted(vars(owner).items()):
        if isinstance(value, wp.array) or _plain(value):
            yield prefix + name, value
        elif not prefix and isinstance(value, Model.AttributeNamespace):
            yield from _entries(value, name + ".")
        else:
            yield prefix + name, _Unknown


def _limits(root_drive_limits):
    if root_drive_limits is None:
        return ()
    if not isinstance(root_drive_limits, dict):
        return _Unknown
    return tuple(sorted((joint, np.asarray(caps, dtype=float).tobytes()) for joint, caps in root_drive_limits.items()))


def _same(value, saved):
    if isinstance(value, wp.array):
        current = value.numpy()
        # Bitwise, so equal NaN payloads compare equal and signed zeros differ.
        return (
            isinstance(saved, np.ndarray)
            and current.shape == saved.shape
            and current.dtype == saved.dtype
            and current.tobytes() == saved.tobytes()
        )
    return value is not _Unknown and not isinstance(saved, np.ndarray) and type(value) is type(saved) and value == saved


class RolledBackInput:
    """The input a step rolled back from: every array of the state and of the control (their top-level
    arrays and those of their namespaces), the time step [s], the floating-root drive limits and the
    Model's gravity [m/s^2], which the step reads anew each time.

    ``generation`` is that step's generation and ``count`` the number of later steps that rolled back
    from the same input. The rest of the Model, the solver's options, the output state and the solver's
    own history are not part of the comparison.
    """

    def __init__(self, state, control, dt, root_drive_limits, gravity, generation):
        self.generation, self.count = generation, 0
        self._dt, self._limits = float(dt), _limits(root_drive_limits)
        self._gravity = gravity.numpy().copy()
        # On the CPU ``numpy()`` is a view of the live array.
        self._saved = {
            owner: {
                name: value.numpy().copy() if isinstance(value, wp.array) else copy.deepcopy(value)
                for name, value in _entries(source)
            }
            for owner, source in (("state", state), ("control", control))
        }

    def matches(self, state, control, dt, root_drive_limits, gravity):
        """Whether these inputs are bit for bit the saved ones. Reads every array on the host."""
        if float(dt) != self._dt or self._limits is _Unknown or _limits(root_drive_limits) != self._limits:
            return False
        if not _same(gravity, self._gravity):
            return False
        for owner, source in (("state", state), ("control", control)):
            saved = self._saved[owner]
            names = set()
            for name, value in _entries(source):
                names.add(name)
                if name not in saved or not _same(value, saved[name]):
                    return False
            if names != set(saved):
                return False
        return True
