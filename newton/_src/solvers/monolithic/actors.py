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
from . import world_admission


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


def _joint_layout(model):
    """Validate Model prefixes before distinguishing scalar joints from FREE coordinates."""
    types = model.joint_type.numpy()
    if types.shape != (model.joint_count,):
        raise ValueError("Invalid joint_type")
    supported = [JointType.FIXED, JointType.REVOLUTE, JointType.PRISMATIC, JointType.FREE]
    unsupported = np.flatnonzero(~np.isin(types, supported))
    if unsupported.size:
        joint = int(unsupported[0])
        raise ValueError(
            f"Joint {_joint_name(model, joint)} is {JointType(int(types[joint])).name}; Monolithic supports only "
            "FIXED, REVOLUTE and PRISMATIC joints, and FREE as a single rigid body or the world root of a tree"
        )
    free, moving = types == JointType.FREE, types != JointType.FIXED
    widths = np.where(free, 7, moving.astype(int))
    speeds = np.where(free, 6, moving.astype(int))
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
        (np.where(free, 3, types == JointType.PRISMATIC), np.where(free, 3, types == JointType.REVOLUTE)), axis=1
    )
    actual_dimensions = model.joint_dof_dim.numpy()
    if not np.array_equal(actual_dimensions, dimensions) and not (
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
    world_count: int = 1
    """Number of worlds. Rows are world first: every world holds the actors of the template (world 0), in the
    template's order, over an equal number of rows."""
    actor_world: tuple[int, ...] = ()
    """World of each actor; empty when one world holds every actor."""
    world_bases: tuple[tuple[int, int], ...] = ()
    """Per world, the Model index of its first articulation and of its first joint; empty for one world. An
    actor's ``source_index`` less its world's base is the identity it has in a table of that world alone."""

    @classmethod
    def from_model(cls, model, *, actor_order=None, materials=None):
        """Classify mechanical trees and independently owned rigid/material actors."""
        # Several worlds must be replicas of world 0, which is checked before anything else so that a world that
        # differs is reported as such. One world holding every actor (which may be world -1) is the form of
        # every Model before worlds were admitted.
        ranges = world_admission.admit(model)
        types, qs, vs, ts = _joint_layout(model)
        starts, ends = model.articulation_start.numpy(), model.articulation_end.numpy()
        if (
            starts.shape != (model.articulation_count + 1,)
            or ends.shape != (model.articulation_count,)
            or starts[0] != 0
            or starts[-1] != model.joint_count
            or not np.array_equal(ends, starts[1:])
            or np.any(np.diff(starts) <= 0)
        ):
            raise ValueError("Every joint must have exactly one articulation owner")
        parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
        flags, worlds = model.body_flags.numpy(), model.body_world.numpy()
        shape_bodies = model.shape_body.numpy()
        if np.any(shape_bodies < -1) or np.any(shape_bodies >= model.body_count):
            raise ValueError("Invalid shape body owner")
        masses, inertias = model.body_mass.numpy(), model.body_inertia.numpy().astype(float)
        if not model.joint_enabled.numpy().all() or not np.isin(flags, [BodyFlags.DYNAMIC, BodyFlags.KINEMATIC]).all():
            raise ValueError("Actors require enabled joints and supported body flags")
        material_mode = materials is not None and bool(materials.cloth or materials.cable)
        actor_worlds = np.r_[worlds, model.particle_world.numpy()]
        if ranges is None:
            if (
                len(actor_worlds) == 0
                or len(np.unique(actor_worlds)) != 1
                or actor_worlds[0] < -1
                or actor_worlds[0] >= model.world_count
            ):
                raise ValueError("Actors must share one valid world")
            if not np.all(model.joint_world.numpy() == actor_worlds[0]):
                raise ValueError("Joint and body actors must share one world")
        elif material_mode:
            raise ValueError("Several worlds admit articulations, rigid bodies and tets; not cloth or cable")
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
            if free[1:].any():
                joint = joints[1 + int(np.flatnonzero(free[1:])[0])]
                raise ValueError(
                    f"FREE joint {_joint_name(model, joint)} is not the world root of its tree; only a tree's "
                    "first joint, with world parent, may be FREE (one floating base per tree)"
                )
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
            # With several worlds each tet belongs to one world, which the split by world checks.
            if ranges is None and not np.all(model.particle_world.numpy()[particles] == actor_worlds[0]):
                raise ValueError("Tet particles must belong to the actor world")
            # One tet actor per connected component, k ascending from 0, appended contiguously.
            for k, (faces, ids, rows) in enumerate(components):
                for face in faces:
                    face_tet[face] = k
                for row in rows:
                    element_tet[row] = k
                tet_dynamic = dynamic[np.isin(dynamic, ids)]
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
        # Rows are world first: world w holds the template's actors in the template's order. With one world the
        # template is the whole table.
        world_count = 1 if ranges is None else ranges.count
        by_world = [actors] if ranges is None else cls._by_world(actors, ranges, worlds, model.particle_world.numpy())
        if actor_order is not None:
            # A permutation of the template's actors, applied in every world.
            if any(type(i) is not int for i in actor_order) or sorted(actor_order) != list(range(len(by_world[0]))):
                raise ValueError(
                    "actor_order must be a complete permutation"
                    + ("" if ranges is None else f" of the {len(by_world[0])} actors of one world")
                )
            by_world = [[group[i] for i in actor_order] for group in by_world]
            for world, group in enumerate(by_world):
                first = world * sum(actor.kind == "tet" for actor in group)
                positions = [i for i, actor in enumerate(group) if actor.kind == "tet"]
                for k, position in enumerate(positions):
                    # The shared tet objective concatenates the tet actors in k order over contiguous rows.
                    if position != positions[0] + k or group[position].source_index != first + k:
                        raise ValueError(
                            "actor_order must keep the tet actors contiguous in ascending tet order; position "
                            f"{position} holds tet {group[position].source_index - first}, expected tet {k} at "
                            f"position {positions[0] + k}"
                        )
        actors = [actor for group in by_world for actor in group]
        actor_world = tuple(world for world, group in enumerate(by_world) for _ in group) if ranges is not None else ()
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
        identity = hashlib.sha256(cls._payload(actors, maps, actor_world)).hexdigest()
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
            world_count=world_count,
            actor_world=actor_world,
            world_bases=()
            if ranges is None
            else tuple((ranges.base("articulation", w), ranges.base("joint", w)) for w in range(world_count)),
        )

    @staticmethod
    def _by_world(actors, ranges, body_world, particle_world):
        """Split the actors of a Model of several worlds by world and require each world to match world 0.

        Within a world the actors keep the order of the single-world table:
        articulations, rigid bodies, then tets by tet number.
        """
        groups = [[] for _ in range(ranges.count)]
        for actor in actors:
            if actor.kind == "tet":
                owned = {int(w) for w in particle_world[list(actor.particle_indices)]}
                name = f"Tet {actor.source_index}"
            else:
                owned = {int(w) for w in body_world[list(actor.body_indices)]}
                name = f"The {actor.kind} of joints {actor.joint_indices[0]}..{actor.joint_indices[-1]}"
            if len(owned) != 1:
                raise ValueError(f"{name} joins worlds {sorted(owned)}; an actor belongs to one world")
            groups[owned.pop()].append(actor)

        def shape(actor):
            return (
                ("kind", actor.kind),
                *(
                    (stem, len(getattr(actor, stem + "_indices")))
                    for stem in ("body", "joint", "coord", "dof", "target")
                ),
                *((stem, len(getattr(actor, stem + "_indices"))) for stem in ("particle", "dynamic_particle", "shape")),
            )

        template = [shape(actor) for actor in groups[0]]
        tets = sum(actor.kind == "tet" for actor in groups[0])
        for world, group in enumerate(groups):
            if len(group) != len(template):
                raise ValueError(
                    f"World {world} differs from world 0 in the number of actors: {len(group)} and {len(template)}"
                )
            for position, (actor, expected) in enumerate(zip(group, template, strict=True)):
                for (field, value), (_, reference) in zip(shape(actor), expected, strict=True):
                    if value != reference:
                        raise ValueError(
                            f"World {world} differs from world 0 in actor {position}: "
                            f"{field} is {value!r} and {reference!r}"
                        )
            # Tets are numbered by their smallest particle; with particles listed world by world the tets of
            # world w are w * T ... w * T + T - 1.
            numbers = [actor.source_index for actor in group if actor.kind == "tet"]
            if numbers != list(range(world * tets, (world + 1) * tets)):
                raise ValueError(
                    f"The tets of world {world} are numbered {numbers}, expected "
                    f"{list(range(world * tets, (world + 1) * tets))}: tets must be numbered world by world"
                )
        return groups

    @property
    def world_rows(self) -> int:
        """Scalar rows of one world."""
        return self.scalar_dof_count // self.world_count

    @property
    def tets(self) -> tuple[Actor, ...]:
        """The tet actors, one per connected tet body, in ascending tet number ``k``."""
        return tuple(actor for actor in self.actors if actor.kind == "tet")

    @property
    def tet_count(self) -> int:
        """Number of tet bodies of one world (of the template; every world holds as many).

        The one place that says whether a world has one tet or several: group
        names, per-tet det F minima, the split of contact pairs by tet and the
        radius messages follow it. A batch of worlds with one tet each is the
        one-tet case in every world. Code that needs the tets of the whole
        Model counts :attr:`tets`: tet contact, which several worlds do not
        admit, and the recording tools that serve one tet in one world.
        """
        return len(self.tets) // self.world_count

    def world_tets(self, world: int) -> range:
        """Tet numbers ``k`` of ``world``: tets are numbered world by world."""
        return range(world * self.tet_count, (world + 1) * self.tet_count)

    def shape_world(self, shape: int) -> int:
        """World of the actor that owns ``shape``; -1 for a shape no actor owns."""
        owner = self.maps["shape_owner"][shape]
        if owner < 0:
            return -1
        return self.actor_world[owner] if self.actor_world else 0

    @property
    def tet_rows(self) -> tuple[int, int]:
        """``(start, count)``: the first tet row and the number of tet rows of all worlds.

        In one world the tets' rows are one contiguous range, tets in ``k``
        order. Every further world holds the same range, moved by
        :attr:`world_rows`; the layout's ``indices("tet")`` lists them all.
        """
        tets = self.tets
        if not tets:
            return (0, 0)
        return (tets[0].dof_start, sum(actor.dof_count for actor in tets))

    def tet_actor(self):
        """The view of all tets as one actor for the shared tet objective, or ``None`` without tets."""
        tets = self.tets
        return tet_view(tets) if tets else None

    def layout_payload(self):
        """Return the complete versioned host description used by the layout digest."""
        return self._payload(self.actors, dict(self.maps), self.actor_world)

    @staticmethod
    def _payload(actors, maps, actor_world=()):
        descriptions = [asdict(a) for a in actors]
        material_mode = "theta_to_global" in maps
        if not material_mode:
            for actor in descriptions:
                del actor["theta_indices"], actor["free_theta_indices"]
        payload = {"version": 2 if material_mode else 1, "actors": descriptions, "maps": maps}
        if actor_world:
            # Several worlds only: the description of one world is the one it always had.
            payload["actor_world"] = list(actor_world)
        return json.dumps(payload, sort_keys=True).encode()
