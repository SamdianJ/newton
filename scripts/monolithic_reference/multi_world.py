# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""World layout of homogeneous multi-world Models and states, world extraction and bitwise comparison.

Every array that grows with the world count has an element class. The class
gives the slice a world occupies; index-valued arrays are rebased to that
world's first element so that a world extracted from a batch compares
bitwise with the same world built alone.

Classes with a world array in the Model (particle, body, shape, joint,
coordinate, DOF, articulation) use ``Model.*_world_start``. Solver-private
classes (tree links and joints, single rigid bodies, floating roots, one
record per world) have no world array: worlds are replicas, so each occupies
an equal, contiguous share in world order.

Comparison is on raw bytes: -0.0 differs from 0.0 and equal NaN payloads compare equal.
"""

import numpy as np
import warp as wp

WORLD_START = {
    "particle": "particle_world_start",
    "body": "body_world_start",
    "shape": "shape_world_start",
    "joint": "joint_world_start",
    "joint_coord": "joint_coord_world_start",
    "joint_dof": "joint_dof_world_start",
    "articulation": "articulation_world_start",
}
# Model arrays indexed per DOF and per coordinate; every other ``joint_*`` array is per joint.
JOINT_DOF = frozenset(
    "joint_act joint_armature joint_axis joint_damping joint_effort_limit joint_f joint_friction joint_limit_kd "
    "joint_limit_ke joint_limit_lower joint_limit_upper joint_qd joint_target_kd joint_target_ke joint_target_mode "
    "joint_target_qd joint_velocity_limit".split()
)
JOINT_COORD = frozenset(("joint_q", "joint_target_q"))
# Index-valued Model arrays: name -> class of the element each value names (-1 stays -1).
MODEL_REFERENCES = {
    "joint_parent": "body",
    "joint_child": "body",
    "joint_ancestor": "joint",
    "joint_articulation": "articulation",
    "shape_body": "body",
    "tet_indices": "particle",
    "tri_indices": "particle",
    "shape_contact_pairs": "shape",
    "joint_q_start": "joint_coord",
    "joint_qd_start": "joint_dof",
    "articulation_start": "joint",
    "articulation_end": "joint",
}
# One trailing sentinel shared by all worlds.
MODEL_OFFSETS = frozenset(("joint_q_start", "joint_qd_start", "articulation_start"))
# Model arrays that are not per-world data: world bookkeeping, acceleration structures, shared tables
# and host pointers. ``shape_source_ptr`` equals across the worlds of one batch but not across Models.
MODEL_IGNORED_PREFIXES = (
    "_fk_",
    "bvh_",
    "_convex_support_",
    "mesh_edge_",
    "muscle_",
    "constraint_mimic_",
    "heightfield_",
)
MODEL_IGNORED = frozenset(
    "shape_source_ptr _texture_sdf_data gaussians_data body_world particle_world shape_world joint_world "
    "articulation_world "
    # Rendering attributes and the particle graph coloring of other solvers; the coloring depends on the whole Model.
    "particle_colors shape_color shape_opacity tri_color tri_opacity".split()
)

# State arrays: public coordinates first, then the solver's private history by name.
STATE_CLASSES = {
    "particle_q": "particle",
    "particle_qd": "particle",
    "particle_f": "particle",
    "body_q": "body",
    "body_qd": "body",
    "body_f": "body",
    "joint_q": "joint_coord",
    "joint_qd": "joint_dof",
    "bound_x": "particle",
    "bound_v": "particle",
    "contact_particle_force": "particle",
    "contact_body_force": "body",
    "contact_joint_force": "joint_dof",
    "bound_q": "joint_coord",
    "bound_qd": "joint_dof",
    "joint_v": "tree_joint",
    "joint_omega": "tree_joint",
    "joint_vsym": "tree_joint",
    "link_v_com": "link",
    "link_omega": "link",
    "link_vsym": "link",
    "rigid_com": "rigid",
    "rigid_rotation": "rigid",
    "rigid_v_com": "rigid",
    "rigid_omega": "rigid",
    "rigid_vsym": "rigid",
    "rigid_bound_com": "rigid",
    "rigid_bound_rotation": "rigid",
    "floating_com": "floating_root",
    "floating_rotation": "floating_root",
    "floating_bound_com": "floating_root",
    "floating_bound_rotation": "floating_root",
    "force_generation": "world",
    "force_valid": "world",
    "last_dt": "world",
    "valid": "world",
    # Identity of the whole batch: equal for every world, compared whole.
    "actor_layout": "identity",
    "config_digest": "identity",
    "layout_digest": "identity",
    "layout_version": "identity",
    "precision": "identity",
    "schema_version": "identity",
}
# Material and additional-contact history: single-world only until those actors are admitted in batches.
# In a single world they are compared whole (class "whole"), like any other numeric array.
STATE_SINGLE_WORLD = frozenset(
    "cloth_contact_particle_force cloth_contact_summary cable_contact_particle_force cable_contact_summary "
    "contact_cable_torque cable_theta cable_ref_director cable_ref_twist cable_bound_theta cable_bound_ref_director "
    "cable_bound_ref_twist".split()
)
PRIVATE = "_monolithic_coupled"


def model_class(name):
    """Return the element class of a Model array, or ``None`` for arrays that hold no per-world data."""
    if name in MODEL_IGNORED or name.endswith("_world_start") or name.startswith(MODEL_IGNORED_PREFIXES):
        return None
    if name in JOINT_DOF:
        return "joint_dof"
    if name in JOINT_COORD:
        return "joint_coord"
    if name == "shape_contact_pairs":
        return "shape_pair"
    if name == "gravity":
        return "world_and_global"
    for prefix in ("particle", "body", "shape", "_shape", "joint", "articulation", "tet", "tri"):
        if name.startswith(prefix + "_"):
            return prefix.lstrip("_")
    raise KeyError(f"Model array {name!r} has no element class; add it to the multi-world layout tables")


class WorldLayout:
    """Per-world element ranges of one Model."""

    def __init__(self, model):
        starts = {name: getattr(model, attribute).numpy().astype(np.int64) for name, attribute in WORLD_START.items()}
        # Element count of every class with Model ranges, entities of no world included.
        self.totals = {name: int(value[-1]) for name, value in starts.items()}
        dynamic = np.r_[model.body_world.numpy(), model.particle_world.numpy()]
        if model.world_count == 1 and (dynamic.size == 0 or np.all(dynamic == -1)):
            # Scenes built without world contexts: one world holding every entity.
            self.world_count = 1
            self.global_form = True
            self.ranges = {name: np.array([[0, value[-1]]]) for name, value in starts.items()}
            self.static_shapes = np.zeros(0, dtype=np.int64)
        else:
            self.world_count = int(model.world_count)
            self.global_form = False
            for name, value in starts.items():
                if name != "shape" and (value[0] != 0 or value[-1] != value[-2]):
                    raise ValueError(f"Multi-world layout requires every {name} to belong to a world")
            self.ranges = {name: np.stack([value[:-2], value[1:-1]], axis=1) for name, value in starts.items()}
            shapes = starts["shape"]
            self.static_shapes = np.r_[np.arange(shapes[0]), np.arange(shapes[-2], shapes[-1])]
        for name, ranges in self.ranges.items():
            sizes = ranges[:, 1] - ranges[:, 0]
            if np.any(sizes != sizes[0]):
                raise ValueError(f"Worlds are not homogeneous: {name} counts per world are {sizes.tolist()}")
        particles = self.ranges["particle"]
        for name, indices in (("tet", model.tet_indices), ("tri", model.tri_indices)):
            self.ranges[name] = self._owned(name, indices.numpy() if indices is not None else None, particles)
        pairs = model.shape_contact_pairs
        self.ranges["shape_pair"] = self._owned("shape_pair", pairs.numpy() if pairs is not None else None, None)

    def _owned(self, name, indices, particles):
        """Ranges of elements listed world by world, found from the world of each element's first index."""
        count = 0 if indices is None else len(indices)
        self.totals[name] = count
        if count % self.world_count:
            raise ValueError(f"Worlds are not homogeneous: {count} {name} elements in {self.world_count} worlds")
        size = count // self.world_count
        ranges = np.array([[w * size, (w + 1) * size] for w in range(self.world_count)], dtype=np.int64)
        if count and particles is not None:
            first = np.asarray(indices).reshape(count, -1)[:, 0]
            for world, (start, end) in enumerate(ranges):
                if np.any(first[start:end] < particles[world, 0]) or np.any(first[start:end] >= particles[world, 1]):
                    raise ValueError(f"{name} elements are not grouped by world")
        return ranges

    def slice(self, element_class, world, length):
        """Return the slice of ``world`` in an array of ``length`` elements of ``element_class``."""
        if not 0 <= world < self.world_count:
            raise ValueError(f"World {world} is outside the batch of {self.world_count}")
        if element_class in self.ranges:
            if length != self.totals[element_class]:
                raise ValueError(
                    f"An array of {length} elements is not of class {element_class!r}, "
                    f"which has {self.totals[element_class]}"
                )
            start, end = self.ranges[element_class][world]
            return slice(int(start), int(end))
        if element_class in ("tree_joint", "link", "rigid", "floating_root", "world"):
            if length % self.world_count:
                raise ValueError(f"{length} {element_class} elements do not divide into {self.world_count} worlds")
            size = length // self.world_count
            return slice(world * size, (world + 1) * size)
        raise KeyError(f"Unknown element class {element_class!r}")

    def base(self, element_class, world):
        return int(self.ranges[element_class][world, 0])


def _numpy(value):
    return value.numpy() if isinstance(value, wp.array) else np.asarray(value)


def extract_model_world(model, world, layout=None):
    """Return the Model arrays of one world, index-valued arrays rebased to the world's first elements.

    Shapes owned by no world (static geometry) are appended to the world's
    shapes in Model order, so the result matches a Model that holds this
    world alone followed by the same static geometry.
    """
    layout = WorldLayout(model) if layout is None else layout
    out = {}
    for name in sorted(vars(model)):
        value = getattr(model, name)
        if not isinstance(value, wp.array):
            continue
        element_class = model_class(name)
        if element_class is None:
            continue
        data = value.numpy()
        if element_class == "world_and_global":
            # One entry per world, then the entry of entities in no world. A Model built without world
            # contexts holds only the latter, which then applies to its single world.
            expected = 1 if layout.global_form else layout.world_count + 1
            if len(data) != expected:
                raise ValueError(f"Model array {name!r} has {len(data)} entries, expected {expected}")
            out[name] = np.stack([data[-1] if layout.global_form else data[world], data[-1]]).copy()
            continue
        part = layout.slice(element_class, world, len(data) - (name in MODEL_OFFSETS))
        if name in MODEL_OFFSETS:
            part = slice(part.start, part.stop + 1)
        # A copy: on the CPU ``numpy()`` is a view of the live Model, whose arrays may be assigned later.
        piece = data[part].copy()
        if element_class == "shape" and len(layout.static_shapes):
            piece = np.concatenate([piece, data[layout.static_shapes]])
        if name in MODEL_REFERENCES:
            target = MODEL_REFERENCES[name]
            piece = piece.copy()
            if name == "shape_contact_pairs":
                piece = _rebase_shapes(piece, layout, world)
            elif name == "shape_body":
                count = part.stop - part.start
                piece[:count] = np.where(piece[:count] >= 0, piece[:count] - layout.base("body", world), piece[:count])
            else:
                piece = np.where(piece >= 0, piece - layout.base(target, world), piece)
        out[name] = piece
    return out


def _rebase_shapes(pairs, layout, world):
    """Map Model shape indices of one world's pairs to [world shapes, then static shapes]."""
    start, end = layout.ranges["shape"][world]
    static = {int(shape): int(end - start) + k for k, shape in enumerate(layout.static_shapes)}
    out = np.empty_like(pairs)
    flat, target = pairs.reshape(-1), out.reshape(-1)
    for i, shape in enumerate(flat):
        if start <= shape < end:
            target[i] = shape - start
        elif int(shape) in static:
            target[i] = static[int(shape)]
        else:
            raise ValueError(f"Contact pair of world {world} names shape {int(shape)} of another world")
    return out


def state_arrays(state):
    """Return every Warp array of a state by name: public arrays, then the solver's private history."""
    out = {name: value for name, value in vars(state).items() if isinstance(value, wp.array)}
    private = getattr(state, PRIVATE, None)
    if private is not None:
        for name, value in vars(private).items():
            if isinstance(value, wp.array):
                if name in out:
                    raise ValueError(f"State array name {name!r} is both public and private")
                out[name] = value
    return out


def state_class(name, world_count):
    """Return the element class of a state array; unknown names and single-world-only arrays in a batch raise."""
    if name in STATE_CLASSES:
        return STATE_CLASSES[name]
    if name in STATE_SINGLE_WORLD:
        if world_count != 1:
            raise ValueError(f"State array {name!r} belongs to an actor that multi-world batches do not hold")
        return "whole"
    raise KeyError(f"State array {name!r} has no element class; add it to the multi-world layout tables")


def extract_state_world(arrays, layout, world):
    """Slice one world out of named state arrays (Warp or NumPy).

    Returns copies: ``array.numpy()`` on the CPU is a view of the live state,
    and a slice kept across a step must not follow the state.
    """
    out = {}
    for name, value in arrays.items():
        data = _numpy(value)
        element_class = state_class(name, layout.world_count)
        if element_class in ("identity", "whole"):
            out[name] = data.copy()
        else:
            out[name] = data[layout.slice(element_class, world, len(data))].copy()
    return out


def checkpoint_arrays(path):
    """Read a solver checkpoint as named state arrays, the ``history.`` prefix of private arrays removed."""
    out = {}
    with np.load(path, allow_pickle=False) as checkpoint:
        for name in checkpoint.files:
            short = name.removeprefix("history.")
            if short in out:
                raise ValueError(f"Checkpoint array name {short!r} is both public and private")
            out[short] = checkpoint[name]
    return out


def first_difference(a, b):
    """Compare two named-array dictionaries on raw bytes.

    Returns ``None`` when identical, otherwise the first differing array in
    name order with the reason, and for a value difference the first
    differing element index and both values.
    """
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            return {"field": name, "reason": "missing", "present": "a" if name in a else "b"}
        x, y = np.ascontiguousarray(_numpy(a[name])), np.ascontiguousarray(_numpy(b[name]))
        if x.dtype != y.dtype or x.shape != y.shape:
            return {
                "field": name,
                "reason": "layout",
                "a": [str(x.dtype), list(x.shape)],
                "b": [str(y.dtype), list(y.shape)],
            }
        if x.tobytes() == y.tobytes():
            continue
        size = x.dtype.itemsize
        raw_x = np.frombuffer(x.tobytes(), dtype=np.uint8).reshape(-1, size)
        raw_y = np.frombuffer(y.tobytes(), dtype=np.uint8).reshape(-1, size)
        differing = np.flatnonzero(np.any(raw_x != raw_y, axis=1))
        index = np.unravel_index(int(differing[0]), x.shape) if x.shape else ()
        bits = int(np.unpackbits(raw_x[differing[0]] ^ raw_y[differing[0]]).sum())
        return {
            "field": name,
            "reason": "value",
            "index": [int(i) for i in index],
            "a": repr(x[index]),
            "b": repr(y[index]),
            "differing_elements": len(differing),
            "differing_bits_first": bits,
        }
    return None


def compare_world(batch_state, batch_model, world, solo_state, *, layout=None):
    """Compare world ``world`` of a batch state with a single-world state; ``None`` when bitwise identical."""
    layout = WorldLayout(batch_model) if layout is None else layout
    part = extract_state_world(state_arrays(batch_state), layout, world)
    solo = {name: value.numpy().copy() for name, value in state_arrays(solo_state).items()}
    return first_difference(part, solo)
