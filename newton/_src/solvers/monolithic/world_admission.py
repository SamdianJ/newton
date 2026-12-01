# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Admission of Models that hold several worlds: every world is a replica of world 0.

A Model of several worlds is admitted when its worlds have the same structure:
equal counts of every element class, and equal type and topology arrays once
the indices they hold are taken relative to the world's first element. Values
(masses, inertias, materials, joint parameters, shape transforms and scales,
initial coordinates) may differ between worlds, with one limit that the
contact sample table checks when it is built: every world must have as many
contact samples of each shape as world 0. A capsule's side is sampled in
bands whose number follows the ratio of half height to radius, so the
capsules of all worlds must have the same number of bands.
Shapes that belong to no world are static geometry shared by every world.
"""

import numpy as np

#: Element classes whose elements are listed world by world, and the Model array of their world starts.
WORLD_START = {
    "particle": "particle_world_start",
    "body": "body_world_start",
    "shape": "shape_world_start",
    "joint": "joint_world_start",
    "joint_coord": "joint_coord_world_start",
    "joint_dof": "joint_dof_world_start",
    "articulation": "articulation_world_start",
}

#: The Model array that labels each element of a class with its world. It must agree with the world starts:
#: the actor table and the contact samples read the labels, the ranges come from the starts.
WORLD_LABEL = {
    "particle": "particle_world",
    "body": "body_world",
    "shape": "shape_world",
    "joint": "joint_world",
    "articulation": "articulation_world",
}

#: Structure arrays, in the order a difference within one world is reported: (Model array, class of its
#: elements, class its values name or None).
STRUCTURE = (
    ("joint_type", "joint", None),
    ("joint_enabled", "joint", None),
    ("joint_dof_dim", "joint", None),
    ("joint_parent", "joint", "body"),
    ("joint_child", "joint", "body"),
    ("joint_q_start", "joint", "joint_coord"),
    ("joint_qd_start", "joint", "joint_dof"),
    ("articulation_start", "articulation", "joint"),
    ("body_flags", "body", None),
    ("shape_type", "shape", None),
    ("shape_flags", "shape", None),
    ("shape_collision_group", "shape", None),
    ("shape_source_ptr", "shape", None),
    ("_shape_sdf_index", "shape", None),
    ("shape_body", "shape", "body"),
    ("particle_flags", "particle", None),
)

#: Structure arrays of offsets: a value may equal the end of the world's range (an element of no extent).
OFFSETS = frozenset(("joint_q_start", "joint_qd_start", "articulation_start"))


class WorldRanges:
    """Element ranges of every world of a Model whose worlds are replicas.

    Args:
        model: Model whose bodies and particles span several worlds.

    Raises:
        ValueError: The worlds are not replicas of world 0. The message names
            the first world that differs and, of the fields that differ in
            that world, the first in the order they are compared: element
            counts, the structure arrays, fixed particles, tets, triangles,
            shape contact pairs.
    """

    def __init__(self, model):
        self.count = count = int(model.world_count)
        self.ranges = {}
        #: The first world found to differ, and in what. Worlds from it on are not compared again.
        self._bound, self._difference = count, None
        for name, attribute in WORLD_START.items():
            starts = getattr(model, attribute).numpy().astype(np.int64)
            if starts.shape != (count + 2,):
                raise ValueError(f"Model.{attribute} has {len(starts)} entries, expected {count + 2}")
            outside = int(starts[0] + starts[-1] - starts[-2])
            if name != "shape" and outside:
                raise ValueError(
                    f"With several worlds every {name} must belong to a world: {outside} belong to none "
                    "(world -1 holds static shapes only)"
                )
            self.ranges[name] = np.stack([starts[:-2], starts[1:-1]], axis=1)
            self._labels(model, name, starts)
        for name, ranges in self.ranges.items():
            sizes = ranges[:, 1] - ranges[:, 0]
            different = np.flatnonzero(sizes[: self._bound] != sizes[0])
            if different.size:
                world = int(different[0])
                self._differs(world, f"the number of {name} elements: {int(sizes[world])} and {int(sizes[0])}")
        shapes = getattr(model, WORLD_START["shape"]).numpy().astype(np.int64)
        #: Shapes of no world, in Model order: static geometry every world reads.
        self.static_shapes = np.r_[np.arange(shapes[0]), np.arange(shapes[-2], shapes[-1])]
        if not (self.size("body") or self.size("particle")):
            raise ValueError("With several worlds every world must hold a body or a particle")
        bodies = model.shape_body.numpy()
        attached = self.static_shapes[bodies[self.static_shapes] >= 0] if len(self.static_shapes) else []
        if len(attached):
            raise ValueError(
                f"Shape {int(attached[0])} belongs to no world but is attached to body "
                f"{int(bodies[attached[0]])}; shapes of no world must be static"
            )
        self._structure(model)
        self._fixed_particles(model)
        for name in ("tet_indices", "tri_indices"):
            self.ranges[name.split("_")[0]] = self._elements(model, name)
        self._contact_pairs(model)
        if self._difference is not None:
            raise ValueError(f"World {self._bound} differs from world 0 in {self._difference}")

    def size(self, element_class):
        """Number of elements of ``element_class`` in one world."""
        first, last = self.ranges[element_class][0]
        return int(last - first)

    def base(self, element_class, world):
        """Index of the first element of ``element_class`` in ``world``."""
        return int(self.ranges[element_class][world, 0])

    def world_of(self, element_class, indices):
        """World of each element index (every index must lie in a world)."""
        ranges = self.ranges[element_class]
        indices = np.asarray(indices, dtype=np.int64)
        worlds = np.searchsorted(ranges[:, 1], indices, side="right")
        if indices.size and (indices.min() < ranges[0, 0] or indices.max() >= ranges[-1, 1]):
            raise ValueError(f"A {element_class} index lies outside every world")
        return worlds

    def _differs(self, world, field):
        """Record that ``world`` is the first to differ from world 0, in ``field``; later worlds are skipped."""
        if world < self._bound:
            self._bound, self._difference = world, field

    def _labels(self, model, name, starts):
        """The per-element world labels say what the world starts say."""
        attribute = WORLD_LABEL.get(name)
        array = None if attribute is None else getattr(model, attribute, None)
        if array is None:
            return
        labels = array.numpy()
        expected = np.full(int(starts[-1]), -1, dtype=np.int64)
        for world in range(self.count):
            expected[starts[world] : starts[world + 1]] = world
        if labels.shape != expected.shape:
            raise ValueError(f"Model.{attribute} has {len(labels)} entries, expected {len(expected)}")
        wrong = np.flatnonzero(labels != expected)
        if wrong.size:
            element = int(wrong[0])
            raise ValueError(
                f"Model.{attribute} disagrees with Model.{WORLD_START[name]}: {name} {element} is labelled world "
                f"{int(labels[element])} and stands in the range of world {int(expected[element])}"
            )

    def _structure(self, model):
        for name, element_class, target in STRUCTURE:
            array = getattr(model, name, None)
            if array is None:
                if self.size(element_class):
                    raise ValueError(f"Model.{name} is missing; the worlds cannot be compared without it")
                continue
            data = array.numpy().astype(np.int64)
            reference = None
            for world, (first, last) in enumerate(self.ranges[element_class][: self._bound]):
                part = data[first:last]
                if target is not None:
                    # Values name elements of ``target`` in the same world; -1 names none. Taken relative to
                    # the world's first element they are equal in replicas.
                    low, high = self.ranges[target][world]
                    named = part[part >= 0]
                    outside = named[(named < low) | (named > high if name in OFFSETS else named >= high)]
                    if outside.size:
                        raise ValueError(
                            f"Model.{name} of world {world} names {target} {int(outside[0])}, which is not in "
                            f"world {world}"
                        )
                    part = np.where(part >= 0, part - low, part)
                if reference is None:
                    reference = part
                elif not np.array_equal(part, reference):
                    self._differs(world, f"Model.{name}")

    def _fixed_particles(self, model):
        if not self.size("particle"):
            return
        dynamic = model.particle_inv_mass.numpy() > 0
        first, last = self.ranges["particle"][0]
        for world, (start, end) in enumerate(self.ranges["particle"][: self._bound]):
            if not np.array_equal(dynamic[start:end], dynamic[first:last]):
                self._differs(world, "which particles are fixed (Model.particle_inv_mass)")

    def _elements(self, model, name):
        """Ranges of tets or triangles, which are listed world by world and name particles of their world."""
        array = getattr(model, name, None)
        indices = np.empty((0, 1), dtype=np.int64) if array is None else array.numpy().astype(np.int64)
        if not len(indices):
            return np.zeros((self.count, 2), dtype=np.int64)
        worlds = self.world_of("particle", indices.ravel()).reshape(indices.shape)
        split = np.flatnonzero((worlds != worlds[:, :1]).any(axis=1))
        if split.size:
            row = int(split[0])
            raise ValueError(
                f"Model.{name} element {row} joins particles of worlds {sorted({int(w) for w in worlds[row]})}"
            )
        owner = worlds[:, 0]
        unordered = np.flatnonzero(np.diff(owner) < 0)
        if unordered.size:
            row = int(unordered[0]) + 1
            raise ValueError(
                f"Model.{name} is not listed world by world: element {row} of world {int(owner[row])} follows "
                f"an element of world {int(owner[row - 1])}"
            )
        ends = np.searchsorted(owner, np.arange(self.count), side="right")
        ranges = np.stack([np.r_[0, ends[:-1]], ends], axis=1).astype(np.int64)
        sizes = ranges[:, 1] - ranges[:, 0]
        different = np.flatnonzero(sizes[: self._bound] != sizes[0])
        if different.size:
            world = int(different[0])
            self._differs(world, f"the number of Model.{name} elements: {int(sizes[world])} and {int(sizes[0])}")
        reference = None
        for world, (first, last) in enumerate(ranges[: self._bound]):
            part = indices[first:last] - self.base("particle", world)
            if reference is None:
                reference = part
            elif not np.array_equal(part, reference):
                self._differs(world, f"Model.{name}")
        return ranges

    def _contact_pairs(self, model):
        """Shape contact pairs stay within a world (or reach static shapes) and are the same in every world."""
        array = getattr(model, "shape_contact_pairs", None)
        if array is None or not len(array):
            return
        pairs = array.numpy().astype(np.int64)
        ranges = self.ranges["shape"]
        static = {int(shape): position for position, shape in enumerate(self.static_shapes)}
        inside = (pairs >= ranges[0, 0]) & (pairs < ranges[-1, 1])
        worlds = np.where(inside, np.searchsorted(ranges[:, 1], pairs, side="right"), -1)
        sets = [set() for _ in range(self.count)]
        for (a, b), (wa, wb) in zip(pairs.tolist(), worlds.tolist(), strict=True):
            if wa >= 0 and wb >= 0 and wa != wb:
                raise ValueError(f"Shape contact pair ({a}, {b}) joins worlds {wa} and {wb}")
            world = max(wa, wb)
            if world < 0:
                continue  # Two static shapes: no world's contact.
            # A world's own shapes count from 0; static shapes are named by their position, below zero.
            key = tuple(sorted(s - int(ranges[world, 0]) if w >= 0 else -1 - static[s] for s, w in ((a, wa), (b, wb))))
            sets[world].add(key)
        for world in range(1, self._bound):
            if sets[world] != sets[0]:
                self._differs(world, "Model.shape_contact_pairs")


def element_worlds(model, element_class):
    """World of every element of a class of an admitted Model of several worlds.

    The class is one of those listed world by world (``WORLD_START``); every
    element lies in a world, which the admission has checked for all classes
    but shapes.
    """
    starts = getattr(model, WORLD_START[element_class]).numpy().astype(np.int64)
    # World w holds the elements from starts[w] up to starts[w + 1]; the last entry is the total.
    indices = np.arange(int(starts[-1]), dtype=np.int64)
    return np.searchsorted(starts[1:-1], indices, side="right").astype(np.int32)


def several_worlds(model):
    """Whether the bodies and particles of ``model`` lie in more than one world.

    Entities of no world (label -1) do not make a second world: a Model whose
    entities are all in one world, or in one world and in none, is judged by
    the rules of one world.
    """
    worlds = np.r_[model.body_world.numpy(), model.particle_world.numpy()]
    return len(np.unique(worlds[worlds >= 0])) > 1


def refuse_unsupported(model, **given):
    """Refuse what a Model of several worlds does not support yet, naming every such actor type and option.

    Args:
        model: Model to check; one world passes whatever is given.
        **given: Whether each actor type or solver option is present, by name.

    Raises:
        ValueError: The Model spans several worlds and something given is unsupported there.
    """
    refused = [name for name, present in given.items() if present]
    if refused and several_worlds(model):
        raise ValueError(
            f"A Model of several worlds does not support {', '.join(refused)}; several worlds admit "
            "articulations, free rigid bodies and tets with shape contact. Use one world, or leave these out"
        )


def admit(model):
    """Return the world ranges of a Model of several worlds, or ``None`` when one world holds every actor.

    One world holds every actor when all bodies and particles carry the same
    world index, which may be -1 (a Model built without world contexts).
    """
    return WorldRanges(model) if several_worlds(model) else None
