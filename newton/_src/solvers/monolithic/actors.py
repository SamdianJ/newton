# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Immutable Model ownership and scalar layouts; no actor dynamics or scene API."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType

import numpy as np
import warp as wp

from ...sim import BodyFlags, JointType, Model


class TetBoundaryError(ValueError):
    """Report an invalid tet boundary with a specific subreason."""

    def __init__(self, subreason: str):
        self.subreason = subreason
        super().__init__(f"INVALID_BOUNDARY: {subreason}")


def _tet_components(tets):
    """Group tet rows into connected components by shared particles (union-find).

    Components are ordered by their smallest particle id; each holds its tet rows in Model order.
    """
    parent = {}

    def find(node):
        root = node
        while parent.setdefault(root, root) != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    for tet in tets:
        root = find(int(tet[0]))
        for particle in tet[1:]:
            other = find(int(particle))
            if other != root:
                parent[max(root, other)] = min(root, other)
                root = min(root, other)
    rows = defaultdict(list)
    for row, tet in enumerate(tets):
        rows[find(int(tet[0]))].append(row)
    return [np.asarray(rows[root], dtype=np.int64) for root in sorted(rows)]


def _component_boundary(tets):
    """Validate one connected component's tet faces and boundary manifold; return its sorted boundary faces."""
    incidence = Counter()
    for tet in tets:
        for opposite in range(4):
            incidence[tuple(sorted(np.delete(tet, opposite)))] += 1
    if any(count > 2 for count in incidence.values()):
        raise TetBoundaryError("nonmanifold_tet_face")
    boundary = sorted(face for face, count in incidence.items() if count == 1)
    edges = Counter()
    vertex_links = defaultdict(list)
    for a, b, c in boundary:
        edges.update(((a, b), (a, c), (b, c)))
        vertex_links[a].append({b, c})
        vertex_links[b].append({a, c})
        vertex_links[c].append({a, b})
    if not boundary or any(count != 2 for count in edges.values()):
        raise TetBoundaryError("nonmanifold_boundary_edge")
    # Each boundary vertex must have one connected ring, including at pinched vertices.
    for edges_at_vertex in vertex_links.values():
        incident = list(edges_at_vertex)
        ring = incident.pop()
        while incident:
            pending = []
            for edge in incident:
                if ring.intersection(edge):
                    ring.update(edge)
                else:
                    pending.append(edge)
            if len(pending) == len(incident):
                raise TetBoundaryError("nonmanifold_boundary_vertex")
            incident = pending
    return boundary


def _validate_tet_components(
    model: Model, *, excluded_triangle_ids=()
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Validate every connected tet component; return (Model face indices, particle ids, tet rows) per component.

    Components are ordered by their smallest particle id. Each component's boundary is validated on its own,
    and the union of the component boundaries must equal ``tri_indices`` without ``excluded_triangle_ids``.
    With more than one component, a subreason names the component (``tet k``).
    """
    tets = model.tet_indices.numpy()
    positions = model.particle_q.numpy().astype(np.float64)
    if len(tets) == 0 or tets.shape[1:] != (4,) or np.any(tets < 0) or np.any(tets >= len(positions)):
        raise TetBoundaryError("invalid_tets")
    if any(len(set(tet)) != 4 for tet in tets) or len({tuple(sorted(tet)) for tet in tets}) != len(tets):
        raise TetBoundaryError("duplicate_or_degenerate_tet")
    referenced = np.unique(tets).astype(np.int32)
    if not np.isfinite(positions[referenced]).all():
        raise TetBoundaryError("nonfinite_reference_positions")
    components = _tet_components(tets)
    multiple = len(components) > 1

    def named(subreason, component):
        return TetBoundaryError(f"{subreason} (tet {component})" if multiple else subreason)

    boundaries = []
    for component, rows in enumerate(components):
        try:
            boundaries.append(_component_boundary(tets[rows]))
        except TetBoundaryError as error:
            raise named(error.subreason, component) from None
    triangles = model.tri_indices.numpy()
    triangle_ids = np.delete(np.arange(len(triangles)), excluded_triangle_ids)
    triangles = triangles[triangle_ids]
    owner = {face: component for component, faces in enumerate(boundaries) for face in faces}
    if triangles.shape != (len(owner), 3):
        if not multiple:
            raise TetBoundaryError("missing_or_extra_faces")
        present = Counter(tuple(sorted(face)) for face in triangles)
        missing = sorted({owner[face] for face in owner if face not in present})
        if missing:
            raise named("missing_or_extra_faces: boundary faces missing", missing[0])
        component_of = {int(p): k for k, rows in enumerate(components) for p in np.unique(tets[rows])}
        extra = sorted(
            {component_of.get(face[0], -1) for face, count in present.items() if face not in owner or count > 1}
        )
        if extra and extra[-1] >= 0:
            raise named("missing_or_extra_faces: extra triangles", next(k for k in extra if k >= 0))
        raise TetBoundaryError("missing_or_extra_faces: extra triangles on no tet")
    face_to_index = {}
    for index, face in enumerate(triangles):
        key = tuple(sorted(face))
        if len(set(face)) != 3 or key in face_to_index:
            raise TetBoundaryError("duplicate_or_repeated_vertices")
        face_to_index[key] = int(triangle_ids[index])
    if set(face_to_index) != set(owner):
        if not multiple:
            raise TetBoundaryError("boundary_set_mismatch")
        missing = sorted({owner[face] for face in owner if face not in face_to_index})
        raise named("boundary_set_mismatch", missing[0])
    result = []
    for component, (rows, boundary) in enumerate(zip(components, boundaries, strict=True)):
        for face in boundary:
            a, b, c = positions[list(face)]
            if np.linalg.norm(np.cross(b - a, c - a)) == 0.0:
                raise named("zero_area", component)
        result.append(
            (
                np.asarray([face_to_index[face] for face in boundary], dtype=np.int32),
                np.unique(tets[rows]).astype(np.int32),
                rows,
            )
        )
    return result


def _validate_and_collect_boundary_faces(model: Model, *, excluded_triangle_ids=()) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic model face indices and all referenced particle ids of every tet component."""
    components = _validate_tet_components(model, excluded_triangle_ids=excluded_triangle_ids)
    if len(components) == 1:
        return components[0][:2]
    return (
        np.concatenate([faces for faces, _, _ in components]),
        np.unique(np.concatenate([particles for _, particles, _ in components])),
    )


def tet_view(actors):
    """Concatenate tet actors (contiguous, ascending ``k``) into one view for the shared tet objective.

    A single tet actor is returned unchanged, so its mapping is the actor's own.
    """
    actors = tuple(actors)
    if len(actors) == 1:
        return actors[0]
    return Actor(
        "tet",
        -1,
        particle_indices=tuple(index for actor in actors for index in actor.particle_indices),
        dynamic_particle_indices=tuple(index for actor in actors for index in actor.dynamic_particle_indices),
        dof_start=actors[0].dof_start,
        dof_count=sum(actor.dof_count for actor in actors),
        state_count=sum(actor.state_count for actor in actors),
    )


def _checked_dof_count(counts):
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0 for n in counts):
        raise ValueError("Actor DoF counts must be nonnegative integers")
    total = sum(map(int, counts))
    if total >= 2**31:
        raise ValueError("Actor layout capacity exceeds int32")
    return total


def _joint_name(model, joint):
    labels = getattr(model, "joint_label", None)
    label = labels[joint] if labels is not None and joint < len(labels) else None
    return f"{label!r} (index {joint})" if label else f"index {joint}"


def _tree_joint_mask(model):
    starts, ends = model.articulation_start.numpy(), model.articulation_end.numpy()
    if (
        starts.shape != (model.articulation_count + 1,)
        or ends.shape != (model.articulation_count,)
        or starts[-1] != model.joint_count
        or np.any(starts < 0)
        or np.any(ends <= starts[:-1])
        or np.any(ends > starts[1:])
    ):
        raise ValueError("Invalid articulation joint ranges")
    owned = np.zeros(model.joint_count, dtype=bool)
    for start, end in zip(starts[:-1], ends, strict=True):
        owned[start:end] = True
    return owned


def _joint_motion_types(types, dimensions):
    """Select the mechanical coordinates for reduced D6 joints and hard radial constraints."""
    d6 = types == JointType.D6
    radial = types == JointType.DISTANCE
    if not (d6.any() or radial.any()):
        return types
    motion = types.copy()
    motion[radial] = JointType.FREE
    motion[d6 & (dimensions == (0, 0)).all(axis=1)] = JointType.FIXED
    motion[d6 & (dimensions == (1, 0)).all(axis=1)] = JointType.PRISMATIC
    motion[d6 & (dimensions == (0, 1)).all(axis=1)] = JointType.REVOLUTE
    return motion


def _joint_layout(model):
    """Validate the authored Model layout and return the motion types used by the solver."""
    types = model.joint_type.numpy()
    if types.shape != (model.joint_count,):
        raise ValueError("Invalid joint_type")
    supported = [JointType.FIXED, JointType.REVOLUTE, JointType.PRISMATIC, JointType.BALL, JointType.FREE, JointType.D6]
    owned = _tree_joint_mask(model)
    active_extra = np.flatnonzero(
        ~owned
        & model.joint_enabled.numpy()
        & ~np.isin(
            types,
            [
                JointType.BALL,
                JointType.FIXED,
                JointType.REVOLUTE,
                JointType.PRISMATIC,
                JointType.D6,
                JointType.DISTANCE,
            ],
        )
    )
    if active_extra.size:
        j = active_extra[0]
        parent, child = model.joint_parent.numpy()[j], model.joint_child.numpy()[j]
        raise ValueError(
            f"Unsupported Newton loop {JointType(int(types[j])).name} {_joint_name(model, j)}, endpoints ({parent}, {child})"
        )
    actual_dimensions = model.joint_dof_dim.numpy()
    if model.joint_count and actual_dimensions.shape != (model.joint_count, 2):
        raise ValueError("Invalid joint_dof_dim")
    types = _joint_motion_types(types, actual_dimensions)
    d6 = types == JointType.D6
    counts = actual_dimensions.reshape(-1, 2)
    invalid = d6 & ((counts < 0).any(axis=1) | (counts > 3).any(axis=1))
    if np.any(owned & invalid):
        joint = int(np.flatnonzero(owned & invalid)[0])
        linear, angular = counts[joint]
        raise ValueError(
            f"Joint {_joint_name(model, joint)} is D6 with {linear} linear and {angular} angular axes; "
            "expected up to three of each"
        )
    unsupported = np.flatnonzero(owned & ~np.isin(types, supported))
    if unsupported.size:
        joint = int(unsupported[0])
        raise ValueError(
            f"Joint {_joint_name(model, joint)} is {JointType(int(types[joint])).name}; Monolithic supports only "
            "FIXED, REVOLUTE, PRISMATIC, BALL, D6 and FREE joints"
        )
    free, moving = types == JointType.FREE, types != JointType.FIXED
    widths = np.where(free, 7, moving.astype(int))
    speeds = np.where(free, 6, moving.astype(int))
    ball = types == JointType.BALL
    widths[ball], speeds[ball] = 4, 3
    widths[d6] = speeds[d6] = counts[d6].sum(axis=1)
    # A disabled extra edge retains the public Model slots allocated by its type.
    for j in np.flatnonzero(~owned):
        speeds[j], widths[j] = JointType(int(types[j])).dof_count(int(sum(actual_dimensions[j])))
    prefixes = []
    for name, sizes, count in (
        ("joint_q_start", widths, model.joint_coord_count),
        ("joint_qd_start", speeds, model.joint_dof_count),
    ):
        expected = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
        _checked_dof_count(sizes)
        array = getattr(model, name)
        if array.dtype != wp.int32 or expected[-1] != count or not np.array_equal(array.numpy(), expected):
            raise ValueError(f"Invalid joint coordinate prefix layout: {name}")
        prefixes.append(expected)
    dimensions = np.stack(
        (np.where(free, 3, types == JointType.PRISMATIC), np.where(free | ball, 3, types == JointType.REVOLUTE)), axis=1
    )
    dimensions[d6] = counts[d6]
    if not np.array_equal(actual_dimensions[owned], dimensions[owned]) and not (
        model.joint_count == 0 and actual_dimensions.size == 0
    ):
        raise ValueError("Invalid joint_dof_dim")
    targets = model.joint_target_q_start
    if targets is None or targets.shape != (model.joint_count + 1,) or targets.dtype != wp.int32:
        raise ValueError("Invalid joint_target_q_start")
    target_count = model.joint_target_q.size
    expected = prefixes[0] if target_count == model.joint_coord_count else prefixes[1]
    if targets.dtype != wp.int32 or target_count != expected[-1] or not np.array_equal(targets.numpy(), expected):
        raise ValueError("Invalid scalar joint target layout")
    return types, prefixes[0], prefixes[1], targets.numpy()


@dataclass(frozen=True, slots=True)
class Actor:
    kind: str
    source_index: int
    body_indices: tuple[int, ...] = ()
    joint_indices: tuple[int, ...] = ()
    coord_indices: tuple[int, ...] = ()
    dof_indices: tuple[int, ...] = ()
    target_indices: tuple[int, ...] = ()
    particle_indices: tuple[int, ...] = ()
    dynamic_particle_indices: tuple[int, ...] = ()
    shape_indices: tuple[int, ...] = ()
    dof_start: int = 0
    dof_count: int = 0
    state_count: int = 0
    theta_indices: tuple[int, ...] = ()
    free_theta_indices: tuple[int, ...] = ()


def articulation_view(actors):
    """Gather mechanical Model indices without adding an owner or a fictitious root."""
    fields = {
        name: tuple(index for actor in actors for index in getattr(actor, name))
        for name in ("body_indices", "joint_indices", "coord_indices", "dof_indices", "target_indices", "shape_indices")
    }
    return Actor(
        "articulation",
        -1,
        **fields,
        dof_count=sum(a.dof_count for a in actors),
        state_count=sum(a.state_count for a in actors),
    )


def rotation_groups(model):
    """The first DoF of each Model DoF's simultaneous rotation.

    A BALL joint and the rotation of a FREE joint (and of a DISTANCE joint, which moves as one) step by one
    exponential of their three DoFs; every other DoF moves after the DoFs before it on its root path (a D6 joint
    composes its axes in order).
    """
    types = _joint_motion_types(model.joint_type.numpy(), model.joint_dof_dim.numpy())
    starts = model.joint_qd_start.numpy()
    groups = np.arange(model.joint_dof_count, dtype=np.int32)
    for joint, kind in enumerate(types):
        start, end = int(starts[joint]), int(starts[joint + 1])
        if kind == JointType.BALL:
            groups[start:end] = start
        elif kind == JointType.FREE:
            groups[start + 3 : end] = start + 3
    return groups


def articulation_support(model, actors):
    """Map each tree body to its packed body index and (global row, Jacobian entry) support."""
    parent, child, starts = (getattr(model, n).numpy() for n in ("joint_parent", "joint_child", "joint_qd_start"))
    support, body_start, jac_start = {}, 0, 0
    for actor in actors:
        incoming = {int(child[j]): j for j in actor.joint_indices}
        dofs = {d: i for i, d in enumerate(actor.dof_indices)}
        for local, body in enumerate(actor.body_indices):
            selected, cursor = [], body
            while cursor >= 0:
                joint = incoming[cursor]
                selected.extend(dofs[d] for d in range(int(starts[joint]), int(starts[joint + 1])))
                cursor = int(parent[joint])
            support[body] = (
                body_start + local,
                tuple((actor.dof_start + j, jac_start + local * actor.dof_count + j) for j in sorted(selected)),
            )
        body_start += len(actor.body_indices)
        jac_start += len(actor.body_indices) * actor.dof_count
    return support


@dataclass(frozen=True, slots=True)
class ActorTable:
    actors: tuple[Actor, ...]
    maps: Mapping[str, tuple[int, ...]]
    device_maps: Mapping[str, wp.array[wp.int32]]
    scalar_dof_count: int
    identity: str
    static_shape_indices: tuple[int, ...]
    face_tet: tuple[int, ...] = ()
    """Tet number ``k`` (the tet actor's ``source_index``) of each Model triangle; -1 for a triangle on no tet
    boundary (a cloth face). Not part of :meth:`layout_payload` or ``identity``."""
    element_tet: tuple[int, ...] = ()
    """Tet number ``k`` of each Model tetrahedron. Not part of :meth:`layout_payload` or ``identity``."""

    @classmethod
    def from_model(cls, model, *, actor_order=None, materials=None, floating_drive_joints=(), bonded=()):
        """Classify mechanical trees and independently owned rigid/material actors.

        ``bonded`` tet particles follow a link (``tet_attachment``) and get no DoFs."""
        types, qs, vs, ts = _joint_layout(model)
        starts, ends = model.articulation_start.numpy(), model.articulation_end.numpy()
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        driven_roots = set()
        for joint in floating_drive_joints:
            if type(joint) is not int or joint < 0 or joint >= len(types) or joint in driven_roots:
                raise ValueError("Expected unique floating-drive joint indices")
            if types[joint] != JointType.FREE or parents[joint] != -1:
                raise ValueError("A floating drive requires a world-root FREE joint")
            driven_roots.add(joint)
        flags, worlds = model.body_flags.numpy(), model.body_world.numpy()
        shape_bodies = model.shape_body.numpy()
        if np.any(shape_bodies < -1) or np.any(shape_bodies >= model.body_count):
            raise ValueError("Invalid shape body owner")
        masses, inertias = model.body_mass.numpy(), model.body_inertia.numpy().astype(float)
        if (
            not model.joint_enabled.numpy()[_tree_joint_mask(model)].all()
            or not np.isin(flags, [BodyFlags.DYNAMIC, BodyFlags.KINEMATIC]).all()
        ):
            raise ValueError("Actors require enabled joints and supported body flags")
        material_mode = materials is not None and bool(materials.cloth or materials.cable)
        actor_worlds = np.r_[worlds, model.particle_world.numpy()]
        if (
            len(actor_worlds) == 0
            or len(np.unique(actor_worlds)) != 1
            or actor_worlds[0] < -1
            or actor_worlds[0] >= model.world_count
        ):
            raise ValueError("Actors must share one valid world")
        if not np.all(model.joint_world.numpy() == actor_worlds[0]):
            raise ValueError("Joint and body actors must share one world")
        actors, owned = [], set()
        for source, (start, end) in enumerate(zip(starts[:-1], ends, strict=True)):
            joints = tuple(range(int(start), int(end)))
            bodies, seen, roots, movable = [], set(), 0, set()
            for j in joints:
                parent, child = int(parents[j]), int(children[j])
                if child < 0 or child >= model.body_count or child in owned or (parent != -1 and parent not in seen):
                    raise ValueError("Actors require unique bodies in a parent-before-child world-anchored tree")
                roots += int(parent == -1)
                seen.add(child)
                owned.add(child)
                bodies.append(child)
                if types[j] == JointType.FREE and flags[child] == BodyFlags.KINEMATIC:
                    raise ValueError(f"FREE joint {_joint_name(model, j)} moves a kinematic body; unsupported")
                if types[j] != JointType.FIXED or parent in movable:
                    movable.add(child)
                if flags[child] == BodyFlags.KINEMATIC and child in movable:
                    raise ValueError("Kinematic bodies with movable ancestors are unsupported")
            if roots != 1:
                raise ValueError("Each actor requires one world root")
            free = types[list(joints)] == JointType.FREE
            # A FREE single body is a rigid actor; a FREE root with descendants is a floating-base tree.
            kind = "rigid" if free[0] and len(joints) == 1 else "articulation"
            if kind == "rigid":
                mass = float(masses[bodies[0]])
                inertia = inertias[bodies[0]]
                second = np.trace(inertia) / 2 * np.eye(3) - inertia
                if (
                    not np.isfinite(mass)
                    or mass <= 0
                    or not np.isfinite(inertia).all()
                    or not np.allclose(inertia, inertia.T, rtol=1e-6, atol=0)
                    or np.linalg.eigvalsh(inertia).min() <= 0
                    or np.linalg.eigvalsh(second).min() < 0
                ):
                    raise ValueError("FREE actors require positive physical mass and inertia")
            if joints[0] in driven_roots:
                kind = "articulation"
            coords = tuple(range(int(qs[start]), int(qs[end])))
            dofs = tuple(range(int(vs[start]), int(vs[end])))
            targets = tuple(range(int(ts[start]), int(ts[end])))
            if not dofs:
                raise ValueError("Monolithic requires a nonempty mechanical tree")
            actors.append(
                Actor(
                    kind,
                    int(start) if kind == "rigid" else source,
                    tuple(sorted(bodies)),
                    joints,
                    coords,
                    dofs,
                    targets,
                    shape_indices=tuple(map(int, np.flatnonzero(np.isin(shape_bodies, bodies)))),
                    dof_count=len(dofs),
                    state_count=len(coords),
                )
            )
        if len(owned) != model.body_count:
            raise ValueError("Monolithic requires uniquely owned bodies")
        inv_mass = model.particle_inv_mass.numpy()
        dynamic = np.flatnonzero(inv_mass > 0)
        actors.sort(key=lambda a: (a.kind != "articulation", a.source_index))
        if not model.tet_count and not material_mode and dynamic.size:
            raise ValueError("Dynamic particles require a tet, cloth or cable owner")
        face_tet, element_tet = [], [-1] * model.tet_count
        if model.tet_count:
            face_tet = [-1] * len(model.tri_indices.numpy())
            # Validate only the native tet boundaries; cloth faces are independently owned.
            selected = (
                np.concatenate([obj["triangle_ids"] for obj in materials.cloth])
                if material_mode and materials.cloth
                else []
            )
            components = _validate_tet_components(model, excluded_triangle_ids=selected)
            particles = np.unique(np.concatenate([ids for _, ids, _ in components]))
            if not material_mode and np.any(~np.isin(dynamic, particles)):
                raise ValueError("Dynamic particles outside every tet require a cloth or cable owner")
            if not np.all(model.particle_world.numpy()[particles] == actor_worlds[0]):
                raise ValueError("Tet particles must belong to the actor world")
            # One tet actor per connected component, k ascending from 0, appended contiguously.
            for k, (faces, ids, rows) in enumerate(components):
                for face in faces:
                    face_tet[face] = k
                for row in rows:
                    element_tet[row] = k
                tet_dynamic = dynamic[np.isin(dynamic, ids) & ~np.isin(dynamic, bonded)]
                actors.append(
                    Actor(
                        "tet",
                        k,
                        particle_indices=tuple(map(int, ids)),
                        dynamic_particle_indices=tuple(map(int, tet_dynamic)),
                        dof_count=3 * len(tet_dynamic),
                        state_count=3 * len(ids),
                    )
                )
        if material_mode:
            if not model.tet_count:
                faces = [int(i) for obj in materials.cloth for i in obj["triangle_ids"]]
                if sorted(faces) != list(range(model.tri_count)):
                    raise ValueError("Every triangle requires a cloth or tet owner")
            for kind, objects in (("cloth", materials.cloth), ("cable", materials.cable)):
                for source, obj in enumerate(objects):
                    ids = tuple(map(int, obj["particle_ids"]))
                    free = tuple(i for i, fixed in zip(ids, obj["fixed"], strict=True) if not fixed)
                    theta, free_theta = (), ()
                    if kind == "cable":
                        offset = int(obj["theta_offset"])
                        theta = tuple(range(offset, offset + len(obj["rest_theta"])))
                        free_theta = tuple(offset + int(i) for i in obj["free_theta"])
                    actors.append(
                        Actor(
                            kind,
                            source,
                            particle_indices=ids,
                            dynamic_particle_indices=free,
                            dof_count=3 * len(free) + len(free_theta),
                            state_count=3 * len(ids) + len(theta),
                            theta_indices=theta,
                            free_theta_indices=free_theta,
                        )
                    )
            owned_particles = {i for a in actors for i in a.particle_indices}
            if owned_particles != set(range(model.particle_count)):
                raise ValueError("Every material-scene particle must have exactly one actor owner")
        if actor_order is not None:
            if any(type(i) is not int for i in actor_order) or sorted(actor_order) != list(range(len(actors))):
                raise ValueError("actor_order must be a complete permutation")
            actors = [actors[i] for i in actor_order]
            positions = [i for i, actor in enumerate(actors) if actor.kind == "tet"]
            for k, position in enumerate(positions):
                # The shared tet objective concatenates the tet actors in k order over contiguous rows.
                if position != positions[0] + k or actors[position].source_index != k:
                    raise ValueError(
                        f"actor_order must keep the tet actors contiguous in ascending tet order; position {position} "
                        f"holds tet {actors[position].source_index}, expected tet {k} at position {positions[0] + k}"
                    )
        total = _checked_dof_count(tuple(a.dof_count for a in actors))
        if not total:
            raise ValueError("Monolithic requires at least one dynamic degree of freedom")
        offset = 0
        for i, actor in enumerate(actors):
            actors[i] = replace(actor, dof_start=offset)
            offset += actor.dof_count
        maps = {}
        for stem, count in (
            ("body", model.body_count),
            ("joint", model.joint_count),
            ("coord", model.joint_coord_count),
            ("dof", model.joint_dof_count),
            ("target", model.joint_target_q.size),
            ("particle", model.particle_count),
            ("shape", model.shape_count),
        ):
            owners, local = [-1] * count, [-1] * count
            for actor_id, actor in enumerate(actors):
                for i, index in enumerate(getattr(actor, stem + "_indices")):
                    if owners[index] != -1:
                        raise ValueError(f"Duplicate {stem} owner")
                    owners[index], local[index] = actor_id, i
            maps[stem + "_owner"], maps[stem + "_local"] = tuple(owners), tuple(local)
        dofs, particles = [-1] * model.joint_dof_count, [-1] * model.particle_count
        for actor in actors:
            for i, index in enumerate(actor.dof_indices):
                dofs[index] = actor.dof_start + i
            for i, index in enumerate(actor.dynamic_particle_indices):
                particles[index] = actor.dof_start + 3 * i
        maps.update(joint_dof_to_global=tuple(dofs), particle_to_global=tuple(particles))
        if material_mode:
            owners, local, rows = ([-1] * materials.theta_count for _ in range(3))
            for actor_id, actor in enumerate(actors):
                for i, index in enumerate(actor.theta_indices):
                    owners[index], local[index] = actor_id, i
                for i, index in enumerate(actor.free_theta_indices):
                    rows[index] = actor.dof_start + 3 * len(actor.dynamic_particle_indices) + i
            maps.update(theta_owner=tuple(owners), theta_local=tuple(local), theta_to_global=tuple(rows))
        identity = hashlib.sha256(cls._payload(actors, maps)).hexdigest()
        device_maps = {name: wp.array(value, dtype=wp.int32, device=model.device) for name, value in maps.items()}
        return cls(
            tuple(actors),
            MappingProxyType(maps),
            MappingProxyType(device_maps),
            total,
            identity,
            tuple(map(int, np.flatnonzero(shape_bodies == -1))),
            face_tet=tuple(face_tet),
            element_tet=tuple(element_tet),
        )

    def layout_payload(self):
        """Return the complete versioned host description used by the layout digest."""
        return self._payload(self.actors, dict(self.maps))

    @staticmethod
    def _payload(actors, maps):
        descriptions = [asdict(a) for a in actors]
        material_mode = "theta_to_global" in maps
        if not material_mode:
            for actor in descriptions:
                del actor["theta_indices"], actor["free_theta_indices"]
        return json.dumps(
            {"version": 2 if material_mode else 1, "actors": descriptions, "maps": maps}, sort_keys=True
        ).encode()
