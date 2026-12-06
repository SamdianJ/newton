# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Element classes of solver state arrays and copies restricted to selected worlds.

Every array of a solver state has an element class, and the class gives the
world of each of its elements. Acceptance, publication, rollback and reset
then copy the elements of selected worlds with one kernel, without listing
fields. A copy is exact: it moves bytes and performs no arithmetic.
"""

from typing import Any

import numpy as np
import warp as wp

from .state_checks import scalar_view

#: Element classes without stored worlds. ``world`` arrays hold one element per world. ``batch`` arrays
#: describe the whole batch (schema and layout identity, summaries of single-world material contact).
BUILTIN = ("world", "batch")

#: Element classes of the standard Newton state arrays.
STANDARD = {
    "particle_q": "particle",
    "particle_qd": "particle",
    "particle_f": "particle",
    "body_q": "body",
    "body_qd": "body",
    "body_f": "body",
    "joint_q": "joint_coord",
    "joint_qd": "joint_dof",
}


@wp.kernel
def _copy_selected(
    source: wp.array[Any], width: int, world: wp.array[int], selected: wp.array[int], target: wp.array[Any]
):
    i = wp.tid()
    if selected[world[i // width]] != 0:
        target[i] = source[i]


@wp.kernel
def _copy_any(source: wp.array[Any], selected: wp.array[int], target: wp.array[Any]):
    i = wp.tid()
    chosen = int(0)
    for w in range(selected.shape[0]):
        if selected[w] != 0:
            chosen = 1
    if chosen != 0:
        target[i] = source[i]


class WorldPartition:
    """World of every element, by element class.

    A class is declared once with its element count: particles, bodies, joint
    coordinates and DOFs, the solver's tree joints, tree DOFs and links, rigid
    actors, floating roots, cable angles and twists, tets and scalar rows.

    Args:
        count: Number of worlds.
        device: Device of the world index arrays.
    """

    def __init__(self, count, *, device):
        if int(count) < 1:
            raise ValueError(f"A world partition needs at least one world, got {count}")
        self.count, self.device = int(count), device
        self.sizes = {"world": self.count}
        self._world = {"world": wp.array(np.arange(self.count, dtype=np.int32), dtype=int, device=device)}

    def declare(self, element_class, size, worlds=None):
        """Declare an element class and the world of each of its elements.

        ``worlds`` may be omitted for one world, where every element is in world 0.
        """
        if element_class in self._world or element_class in BUILTIN:
            raise ValueError(f"Element class {element_class!r} is already declared")
        size = int(size)
        if worlds is None:
            if self.count != 1 and size:
                raise ValueError(f"Missing the world of the {element_class} elements of {self.count} worlds")
            values = np.zeros(size, dtype=np.int32)
        else:
            values = np.asarray(worlds, dtype=np.int32)
            if values.shape != (size,):
                raise ValueError(f"World of the {element_class} elements has shape {values.shape}, expected ({size},)")
            if np.any(values < 0) or np.any(values >= self.count):
                raise ValueError(f"World of a {element_class} element lies outside 0..{self.count - 1}")
        self.sizes[element_class] = size
        self._world[element_class] = wp.array(values, dtype=int, device=self.device)

    def world(self, element_class):
        """Return the world index of every element of a class."""
        if element_class not in self._world:
            raise ValueError(f"No per-element world for element class {element_class!r}")
        return self._world[element_class]

    def buffers(self):
        """Return every world index array, for the key of a graph whose kernels read them."""
        return tuple(self._world.values())

    def plan(self, fields):
        """Bind ``(name, source, target, element_class)`` fields into a reusable copy."""
        return _SelectedCopy(self, fields)


def world_failures(report, flags, count):
    """Return each world's failure of a check, ``None`` or the message ``report`` raises for its row of ``flags``."""
    failures = []
    for world in range(count):
        try:
            report(flags[world : world + 1])
        except ValueError as error:
            failures.append(str(error))
        else:
            failures.append(None)
    return failures


def keep_first(failures, more):
    """Add the failures ``more`` (one entry per world) to ``failures``; a world keeps its first failure."""
    for world, message in enumerate(more):
        if failures[world] is None:
            failures[world] = message


class _SelectedCopy:
    """Copy the elements of selected worlds from source arrays to target arrays of the same layout."""

    def __init__(self, partition, fields):
        self.partition = partition
        self._launches, self.buffers, self._bound = [], [], []
        for name, source, target, element_class in fields:
            if element_class != "batch" and element_class not in partition.sizes:
                raise ValueError(f"State array {name} has no declared element class (got {element_class!r})")
            for array in (source, target):
                if not isinstance(array, wp.array) or not array.is_contiguous:
                    raise ValueError(f"State array {name} is not a contiguous device array")
            if (source.shape, source.dtype, source.device) != (target.shape, target.dtype, target.device):
                raise ValueError(f"State array {name} differs in layout between the source and the target of a copy")
            self._bound.append((name, source, target))
            self.buffers.extend((source, target))
            if not source.size:
                continue
            values, out = scalar_view(source), scalar_view(target)
            if element_class == "batch":
                self._launches.append((_copy_any, values.size, [values, None, out]))
                continue
            world = partition.world(element_class)
            if source.shape[0] != world.size:
                raise ValueError(
                    f"State array {name} has {source.shape[0]} elements, class {element_class} has {world.size}"
                )
            # The world arrays are read inside the copy, so they belong to the key of a graph that runs it.
            self.buffers.append(world)
            self._launches.append(
                (_copy_selected, values.size, [values, values.size // source.shape[0], world, None, out])
            )

    def matches(self, fields):
        """Whether the plan is bound to exactly these arrays."""
        fields = tuple(fields)
        return len(fields) == len(self._bound) and all(
            source is mine and target is theirs
            for (_, source, target, _), (_, mine, theirs) in zip(fields, self._bound, strict=True)
        )

    def run(self, selected):
        """Copy the elements whose world has a nonzero entry in ``selected``."""
        partition = self.partition
        if (
            not isinstance(selected, wp.array)
            or selected.shape != (partition.count,)
            or selected.dtype != wp.int32
            or selected.device != partition.world("world").device
        ):
            raise ValueError(f"A world selection is an int array of length {partition.count} on the solver device")
        for kernel, size, inputs in self._launches:
            wp.launch(kernel, size, [selected if value is None else value for value in inputs], device=partition.device)
