# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Model sampling adapter for private swept patch queries and stable batch selections."""

import warnings
from typing import Any

import numpy as np
import warp as wp
from warp.utils import array_scan

from ...geometry import GeoType
from .aabb import _CandidateBounds
from .cable import _transport
from .contact_pool import _CONTACT_WORKERS, _merge_contact_keys
from .contact_query import _ContactQuery
from .contact_sampling import BOX_TRIANGLES, _surface_samples
from .contact_sweep import _ArticulationSweep, _length_upper, _product_upper, _sum_upper


@wp.func_native("""
    wp::uint64 bits;
    memcpy(&bits, &x, sizeof(bits));
    if (x == 0.0) bits = 0x8000000000000001ULL;
    else if (x > 0.0) --bits;
    else if (x > -INFINITY) ++bits;
    wp::float64 result;
    memcpy(&result, &bits, sizeof(result));
    return result;
""")
def _lower(x: wp.float64) -> wp.float64: ...


@wp.func
def _flag(status: wp.array[int], element_world: wp.array[int], element: int):
    """Mark an invalid envelope in the world of an element.

    One world keeps no table and one entry. With several worlds an element of
    no world (a target every world may meet) marks them all.
    """
    if element_world.shape[0] == 0:
        wp.atomic_or(status, 0, 1)
    else:
        world = element_world[element]
        if world < 0:
            for w in range(status.shape[0]):
                wp.atomic_or(status, w, 1)
        else:
            wp.atomic_or(status, world, 1)


@wp.kernel(enable_backward=False)
def _material_reach(
    samples: wp.array[int],
    radii: wp.array[wp.float64],
    edges: wp.array[wp.vec3i],
    x0: wp.array[Any],
    x1: wp.array[Any],
    directors: wp.array[Any],
    gamma: wp.float64,
    reach: wp.array[wp.float64],
    status: wp.array[int],
):
    i = wp.tid()
    sample = samples[i]
    if sample < 0:
        return
    a, b, angle = edges[sample][0], edges[sample][1], edges[sample][2]
    old = wp.normalize(x0[b] - x0[a])
    tangent = wp.normalize(x1[b] - x1[a])
    if type(old[0])(1.0) + wp.dot(old, tangent) <= type(old[0])(1e-10):
        # Cable material faces exist in one world only (several worlds refuse them): entry 0 is that world.
        wp.atomic_or(status, 0, 1)
        return
    d = _transport(old, tangent, directors[angle])
    v, w = wp.vec3d(d), wp.vec3d(wp.cross(tangent, d))
    # Frobenius norm bounds every angular phase, including native chart drift.
    current = wp.sqrt(wp.dot(v, v) + wp.dot(w, w))
    v, w = wp.vec3d(directors[angle]), wp.vec3d(wp.cross(old, directors[angle]))
    initial = wp.sqrt(wp.dot(v, v) + wp.dot(w, w))
    value = radii[i] * wp.max(current, initial) * (wp.float64(1.0) + gamma)
    reach[i] = -_lower(-value)
    if not wp.isfinite(value):
        wp.atomic_or(status, 0, 1)


@wp.kernel(enable_backward=False)
def _patch_bounds(
    shapes: wp.array[int],
    faces: wp.array[int],
    local_lo: wp.array[wp.vec3d],
    local_hi: wp.array[wp.vec3d],
    radii: wp.array[wp.float64],
    reach: wp.array[wp.float64],
    bodies: wp.array[int],
    transforms: wp.array[Any],
    kinds: wp.array[int],
    indices: wp.array[int],
    triangles: wp.array2d[int],
    x0: wp.array[Any],
    x1: wp.array[Any],
    poses0: wp.array[Any],
    com0: wp.array[Any],
    com1: wp.array[Any],
    displacement: wp.array[wp.float64],
    numerical: wp.array[wp.float64],
    gamma: wp.float64,
    tiny: wp.float64,
    lower: wp.array[wp.vec3d],
    upper: wp.array[wp.vec3d],
    status: wp.array[int],
    element_world: wp.array[int],
):
    i = wp.tid()
    shape = shapes[i]
    if shape < -1 or shape >= bodies.shape[0]:
        _flag(status, element_world, i)
        return
    lo, hi = wp.vec3d(wp.inf), wp.vec3d(-wp.inf)
    magnitude, motion = wp.float64(0.0), wp.float64(0.0)
    if shape < 0:
        if faces[i] < 0 or faces[i] >= triangles.shape[0]:
            _flag(status, element_world, i)
            return
        for node in range(3):
            particle = triangles[faces[i], node]
            if particle < 0 or particle >= x0.shape[0]:
                _flag(status, element_world, i)
                return
            a, b = wp.vec3d(x0[particle]), wp.vec3d(x1[particle])
            if not wp.isfinite(a) or not wp.isfinite(b):
                _flag(status, element_world, i)
                return
            lo, hi = wp.min(lo, wp.min(a, b)), wp.max(hi, wp.max(a, b))
            magnitude = wp.max(magnitude, wp.max(wp.length(a), wp.length(b)))
    else:
        body = bodies[shape]
        if body < -1 or body >= kinds.shape[0]:
            _flag(status, element_world, i)
            return
        local = int(-1)
        kind = int(-1)
        if body >= 0:
            if body >= kinds.shape[0]:
                _flag(status, element_world, i)
                return
            kind, local = kinds[body] + 0, indices[body] + 0
            limit = poses0.shape[0]
            if kind == 1:
                limit = com0.shape[0]
            if local < 0 or local >= limit or (kind != 0 and kind != 1):
                _flag(status, element_world, i)
                return
        if kind == 1:
            a, b = wp.vec3d(com0[local]), wp.vec3d(com1[local])
            if not wp.isfinite(a) or not wp.isfinite(b):
                _flag(status, element_world, i)
                return
            lo, hi = wp.min(a, b) - wp.vec3d(radii[i]), wp.max(a, b) + wp.vec3d(radii[i])
            magnitude = wp.max(wp.length(a), wp.length(b)) + radii[i]
        else:
            t = transforms[shape]
            pose = wp.transformd(wp.vec3d(wp.transform_get_translation(t)), wp.quatd(wp.transform_get_rotation(t)))
            if body >= 0:
                p = poses0[local]
                pose = (
                    wp.transformd(wp.vec3d(wp.transform_get_translation(p)), wp.quatd(wp.transform_get_rotation(p)))
                    * pose
                )
                motion = _sum_upper(displacement[local], numerical[local])
            for corner in range(8):
                point = local_lo[i]
                for axis in range(3):
                    if (corner & (1 << axis)) != 0:
                        point[axis] = local_hi[i][axis]
                world = wp.transform_point(pose, point)
                lo, hi = wp.min(lo, world), wp.max(hi, world)
                # Absolute operand magnitudes retain cancellation error at zero.
                magnitude = wp.max(magnitude, wp.length(wp.transform_get_translation(pose)) + wp.length(point))
            if body >= 0:
                magnitude += wp.length(wp.vec3d(wp.transform_get_translation(poses0[local])))
            magnitude += wp.length(wp.vec3d(wp.transform_get_translation(t)))
    padding = _sum_upper(_sum_upper(motion, reach[i]), _sum_upper(_product_upper(gamma, magnitude), tiny))
    for axis in range(3):
        lo[axis] = _lower(lo[axis] - padding)
        hi[axis] = -_lower(-hi[axis] - padding)
    if not wp.isfinite(lo) or not wp.isfinite(hi):
        _flag(status, element_world, i)
        lo, hi = wp.vec3d(), wp.vec3d()
    lower[i] = lo
    upper[i] = hi


@wp.kernel(enable_backward=False)
def _join_status(query_status: wp.array[int], sweep_status: wp.array[int], status: wp.array[int]):
    """Each world's envelopes are invalid when its query bounds or its links' sweep bounds are."""
    world = wp.tid()
    if query_status[world] != 0 or sweep_status[world] != 0:
        wp.atomic_or(status, world, 1)


@wp.kernel(enable_backward=False)
def _map_query_keys(
    keys: wp.array[wp.uint64],
    count: wp.array[int],
    dictionary: wp.array[wp.uint64],
    original: wp.array[wp.uint64],
    identities: wp.array[wp.uint64],
    indices: wp.array[int],
    status: wp.array[int],
    missing: wp.array[int],
):
    """Map each candidate key to its sampling identity.

    A key that is no sampling identity belongs to no world that could be
    named: it sets ``missing`` and the status of every world, and the
    selection is emptied.
    """
    i = wp.tid()
    if i < count[0]:
        lo, hi = int(0), dictionary.shape[0]
        key = keys[i]
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if dictionary[mid] < key:
                lo = mid + 1
            else:
                hi = mid
        if lo == dictionary.shape[0] or dictionary[lo] != key:
            # The check fails every world for it; the selection is emptied, so no world is served a key.
            wp.atomic_or(missing, 0, 1)
            identities[i] = wp.uint64(dictionary.shape[0])
        else:
            identities[i] = original[lo]
        indices[i] = i


@wp.kernel(enable_backward=False)
def _selection_count(
    source: wp.array[int], status: wp.array[int], missing: wp.array[int], single: int, count: wp.array[int]
):
    """Take the query's count; clear it when a key was no identity or, with one world, its envelopes are invalid."""
    count[0] = source[0]
    if missing[0] != 0 or (single != 0 and status[0] != 0):
        count[0] = 0


@wp.kernel
def _selection_packet(
    ids: wp.array[wp.uint64],
    count: wp.array[int],
    status: wp.array[int],
    query_status: wp.array[int],
    missing: wp.array[int],
    dropped: wp.array[wp.int64],
    legacy: int,
    material: int,
    packet: wp.array[wp.int64],
):
    """Pack the selection's flags and mode counts for one read.

    ``packet[0]`` is nonzero when any world's envelopes are invalid or the
    selection itself is (a key that is no identity, a count out of range);
    ``packet[5 + world]`` holds each world's own flag, and the selection's
    failure is every world's.
    """
    n = count[0]
    whole = missing[0] + 0
    if n < 0 or n > ids.shape[0]:
        whole = whole | 1
        n = 0
    flag = whole + 0
    for world in range(status.shape[0]):
        mine = status[world] | query_status[world] | whole
        packet[5 + world] = wp.int64(mine)
        flag = flag | mine
    lo, hi = int(0), n + 0
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if ids[mid] < wp.uint64(legacy):
            lo = mid + 1
        else:
            hi = mid
    packet[0] = wp.int64(flag)
    packet[1] = wp.int64(lo)
    packet[2] = wp.int64(n - lo)
    packet[3] = dropped[0]
    lo, hi = int(0), n + 0
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if ids[mid] < wp.uint64(material):
            lo = mid + 1
        else:
            hi = mid
    packet[4] = wp.int64(lo)


def _corners(lower, upper):
    return np.array([np.where(np.array([i & 1, i & 2, i & 4]) != 0, upper, lower) for i in range(8)])


def _transform_points(transform, points):
    """Evaluate stored binary transforms in FP64 for static radius construction."""
    t, v, w = transform[:3].astype(float), transform[3:6].astype(float), float(transform[6])
    return t + (2 * w * w - 1) * points + 2 * (points @ v)[:, None] * v + 2 * w * np.cross(v, points)


@wp.kernel(enable_backward=False)
def _mark_cloth_target(
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    target_lo: wp.array[wp.vec3],
    target_hi: wp.array[wp.vec3],
    status: wp.array[int],
    prefix: wp.array[int],
):
    i = wp.tid()
    prefix[i] = 0
    # Cloth groups exist in one world only (several worlds refuse them): entry 0 is that world.
    if i > 0 and status[0] == 0:
        face = 6 * (i - 1)
        overlap = True
        for axis in range(3):
            overlap = overlap and lower[face][axis] <= target_hi[0][axis]
            overlap = overlap and target_lo[0][axis] <= upper[face][axis]
        if overlap:
            prefix[i] = 6


@wp.kernel(enable_backward=False)
def _write_cloth_target(prefix: wp.array[int], keys: wp.array[wp.uint64], count: wp.array[int]):
    i = wp.tid()
    if i == 0:
        count[0] = prefix[prefix.shape[0] - 1]
    elif prefix[i] > prefix[i - 1]:
        for slot in range(6):
            keys[prefix[i - 1] + slot] = wp.uint64(6 * (i - 1) + slot)


#: What a refresh reports for envelopes or identities that cannot be used, of the batch or of one world.
INVALID_ENVELOPE = "Invalid spatial contact envelope or identity"


class _ContactSpatial:
    """Build swept candidates from the existing directed sampling owner.

    Construction and begin_step snapshot the physical-step start. Updates query q0→q1,
    vertex segments and COM segments. Trials consume the resulting frozen IDs;
    they can miss contacts outside these envelopes, without automatic repair.
    Candidate envelopes use the law's smoothing width with no extra margin.
    The solver lifecycle owner controls refresh/freeze and rollback.
    """

    def __init__(
        self, batch, kinematics, q0, x0, poses0, *, rigid_com=None, rigid_rotation=None, capacity, roots0=None
    ):
        c, m, k = batch.contact, batch.contact.model, kinematics
        if k.model is not m or k.dtype != c.dtype or k.count != c.nq or k.bodies != c.body_count:
            raise ValueError("Invalid spatial contact model")
        self.batch, self.kinematics, self.device, self.capacity = batch, k, m.device, capacity
        if rigid_com is None:
            rigid_com = batch._empty_vector
        for a, dtype, shape in (
            (q0, k.dtype, (k.count,)),
            (x0, c.vector, (m.particle_count,)),
            (poses0, c.transform, (k.bodies,)),
            (rigid_com, c.vector, (batch.rigid_count,)),
        ):
            if (
                not isinstance(a, wp.array)
                or (a.dtype, a.shape, a.device) != (dtype, shape, m.device)
                or not a.is_contiguous
            ):
                raise ValueError("Invalid native spatial contact start")
        fields = [getattr(batch.all_samples, n).numpy() for n in ("sources", "targets", "faces", "slots")]
        sources, targets, faces, _slots = fields
        # Face-grid faces of a box (same-tree pairs) meet only that pair's targets, its 12 triangles only
        # the others': give the grid faces their own permission key, shape_count + shape.
        grid = c.actor_samples.grid_sources if c.actor_samples is not None else {}
        virtual = m.shape_count
        if grid:
            sources = np.where((faces >= BOX_TRIANGLES) & np.isin(sources, list(grid)), sources + virtual, sources)
            fields[0] = sources
        if c.world_count > 1 and np.any(sources == -1):
            # The tet faces of a world meet the targets of that world and of none: each world's faces take
            # their own permission key, 2 * shape_count + world, so that a face of one world and a target of
            # another, which may stand in the same place, are no pair of the query.
            face_world = m.particle_world.numpy()[c.triangles.numpy()[:, 0]]
            tet = sources == -1
            sources = sources.copy()
            sources[tet] = 2 * virtual + face_world[faces[tet]]
            fields[0] = sources
        material = c._materials is not None
        slots_per_patch = 1 if material else 3
        sample_stride = int(max(_slots, default=0)) + 1
        if material:
            fields[2] = faces * sample_stride + _slots
            fields[3] = np.zeros_like(_slots)
            faces = fields[2]
        unique_faces = sorted(set(zip(sources.tolist(), faces.tolist(), strict=True)))
        unique_targets = sorted(set(targets.tolist()))
        self.face_index = {key: i for i, key in enumerate(unique_faces)}
        target_index = {key: i for i, key in enumerate(unique_targets)}
        allowed = sorted(set(zip(sources.tolist(), targets.tolist(), strict=True)))
        keys = np.array(
            [
                (self.face_index[s, f] * len(unique_targets) + target_index[t]) * slots_per_patch + slot
                for s, t, f, slot in zip(*fields, strict=True)
            ],
            dtype=np.uint64,
        )
        if len(np.unique(keys)) != c.count:
            raise ValueError("Duplicate spatial sampling identity")
        order = np.argsort(keys)
        self.dictionary = wp.array(keys[order], dtype=wp.uint64, device=self.device)
        self.original = wp.array(order.astype(np.uint64), dtype=wp.uint64, device=self.device)
        self.q0, self.x0, self.poses0 = wp.clone(q0), wp.clone(x0), wp.clone(poses0)
        self.com0 = wp.clone(rigid_com)
        if (roots0 is None) != (not k.floating_count):
            raise ValueError("Spatial contact requires exactly the native floating-root start poses")
        # Floating-root start poses; their sweep runs from here to the current roots.
        self.root_com0, self.root_rotation0 = (wp.clone(a) for a in (roots0 or k._empty_roots))
        self.world_count = c.world_count
        #: Invalid envelopes, one entry per world; ``_missing`` is set when a candidate key is no sampling
        #: identity, which no world can be named for.
        self.status = wp.zeros(self.world_count, dtype=int, device=self.device)
        self._missing, self.count = (wp.zeros(1, dtype=int, device=self.device) for _ in range(2))
        self.packet = wp.zeros(5 + self.world_count, dtype=wp.int64, device=self.device)
        #: Whether each world's envelopes or identities were invalid at the last check.
        self.world_invalid = (False,) * self.world_count
        self.mode_counts = None
        kinds, indices, body_com = (getattr(batch.support, n).numpy() for n in ("kinds", "indices", "com"))
        transforms, bodies, types, scales = (getattr(c, n).numpy() for n in ("transforms", "bodies", "types", "scales"))
        local_lo, local_hi, source_shapes, source_faces = [], [], [], []
        surface = {}
        bound_triangles = c.triangles.numpy().tolist()
        face_reach, face_material = [], []
        for key, ordinal in unique_faces:
            source = -1 if key >= 2 * virtual else key - virtual if key >= virtual else key
            face = ordinal // sample_stride if material else ordinal
            source_shapes.append(max(-1, source))
            face_material.append(face if source == -3 else -1)
            reach = 0.0
            bound_face = face
            if source == -3:
                edge = c.actor_samples.cable_edges[face]
                bound_face = len(bound_triangles)
                bound_triangles.append([edge[0], edge[1], edge[1]])
                reach = np.linalg.norm(c.actor_samples.cable_coordinates[face, 1:])
                reach = np.nextafter(reach * (1 + 128 * np.finfo(c.numpy_dtype).eps), np.inf)
            source_faces.append(bound_face)
            face_reach.append(reach)
            if source < 0:
                lo, hi = np.zeros(3), np.zeros(3)
            else:
                if source not in surface:
                    p, _, _, tri = _surface_samples(
                        types[source], scales[source].astype(float), m.shape_source[source], _return_triangles=True
                    )
                    spacing = c.actor_samples.grid_sources.get(source)
                    if spacing is not None:
                        # Face-grid faces follow the box's 12 triangles (see ContactSamples.grid_sources).
                        grid, _, _, grid_tri = _surface_samples(
                            types[source], scales[source].astype(float), box_spacing=spacing, _return_triangles=True
                        )
                        p, tri = np.concatenate((p, grid)), np.concatenate((tri, grid_tri))
                    surface[source] = (p.reshape(-1, 3, 3), tri)
                p, tri = surface[source]
                # Include both chord vertices and the actual native projected
                # samples; sphere barycentres lie outside their chord triangle.
                native = p[face].astype(c.numpy_dtype).astype(float)
                vertices = np.concatenate((tri[face], p[face], native))
                lo, hi = vertices.min(axis=0), vertices.max(axis=0)
            local_lo.append(lo)
            local_hi.append(hi)
        # Mesh targets use SDF domains and negative boundary extension, never
        # the source mesh vertices. Smooth fields additionally bound their jets.
        bounds = _CandidateBounds(m, (), unique_targets, ())
        target_lo = bounds.local_lo.numpy()[unique_targets].astype(float)
        target_hi = bounds.local_hi.numpy()[unique_targets].astype(float)
        if c.smooth_sdf is not None:
            descriptors, sdf_indices = c.table.numpy(), c.sdf_indices.numpy()
            for ordinal, target in enumerate(unique_targets):
                if types[target] not in (GeoType.MESH, GeoType.CONVEX_MESH):
                    continue
                index = int(sdf_indices[target])
                field = c.smooth_sdf.fields[index]
                coefficients = field.data.coefficients.numpy().astype(float)
                if field.representation == "c2-bspline":
                    minimum = min(0.0, float(coefficients.min()))
                else:
                    # On [0,1], endpoint Hermite bases <=1 and derivative
                    # bases <=4/27. Sum absolute jet bounds for all 8 corners.
                    jets = np.abs(coefficients.reshape(-1, 8)).max(axis=0)
                    dx = 1 / np.array(field.data.inv_dx, dtype=float)
                    factors = np.array(
                        [np.prod([4 / 27 * dx[a] for a in range(3) if jet & (1 << a)]) for jet in range(8)]
                    )
                    minimum = -float(8 * (jets @ factors))
                u = np.finfo(c.numpy_dtype).eps / 2
                # <=4096 value-evaluation operations, including basis weights.
                magnitude = max(abs(minimum), float(np.max(np.abs(coefficients))))
                extension = -minimum + (4096 * u / (1 - 4096 * u)) * magnitude
                scale = 1.0 if descriptors[index]["scale_baked"] else float(scales[target, 0])
                target_lo[ordinal] = (np.array(field.data.lower) - extension) * scale
                target_hi[ordinal] = (np.array(field.data.upper) + extension) * scale
        u = np.finfo(c.numpy_dtype).eps / 2
        gamma = 128 * u / (1 - 128 * u)
        self.gamma = wp.float64(gamma)
        self.tiny = wp.float64(128 * np.finfo(c.numpy_dtype).tiny)
        arm_radii = np.zeros(k.bodies)

        def geometry(prefix, shapes, face_ids, lo, hi, reach):
            radii = []
            for shape, a, b in zip(shapes, lo, hi, strict=True):
                radius = 0.0
                if shape >= 0:
                    body = int(bodies[shape])
                    points = _transform_points(transforms[shape], _corners(a, b))
                    local_radius = float(_length_upper(_corners(a, b)).max())
                    operands = local_radius + float(_length_upper(transforms[shape : shape + 1, :3]).max())
                    if body >= 0 and kinds[body] == 1:
                        points -= body_com[body]
                        operands += float(_length_upper(body_com[body : body + 1]).max())
                    radius = float(_length_upper(points).max())
                    # Account for all rotations accepted by the existing
                    # quaternion norm contract, plus native point arithmetic.
                    factor = 2 * (1 + c.quaternion_norm_tolerance) ** 2 - 1
                    # For a nonunit accepted quaternion, composed rotation
                    # differs from successive rotations by <=(factor-1)|p|.
                    radius = np.nextafter(
                        (radius + gamma * operands + float(self.tiny)) * factor + (factor - 1) * local_radius,
                        np.inf,
                    )
                    if body >= 0 and kinds[body] == 0:
                        arm_radii[indices[body]] = max(arm_radii[indices[body]], radius)
                radii.append(radius)
            for name, values, dtype in (
                ("shapes", shapes, int),
                ("faces", face_ids, int),
                ("local_lo", lo, wp.vec3d),
                ("local_hi", hi, wp.vec3d),
                ("radii", radii, wp.float64),
                ("reach", reach, wp.float64),
            ):
                setattr(self, prefix + "_" + name, wp.array(values, dtype=dtype, device=self.device))
            setattr(self, prefix + "_lo", wp.zeros(len(shapes), dtype=wp.vec3d, device=self.device))
            setattr(self, prefix + "_hi", wp.zeros(len(shapes), dtype=wp.vec3d, device=self.device))

        self.bound_triangles = wp.array(
            np.asarray(bound_triangles, dtype=np.int32).reshape(-1, 3), dtype=int, device=self.device
        )
        geometry("face", source_shapes, source_faces, local_lo, local_hi, face_reach)
        self.face_material = wp.array(face_material, dtype=int, device=self.device)
        self.face_radius = wp.array(face_reach, dtype=wp.float64, device=self.device)
        gaps = batch.all_samples.gaps.numpy().astype(float)
        reach = [float(gaps[targets == target].max()) + c.parameters[3] for target in unique_targets]
        geometry("target", unique_targets, np.zeros(len(unique_targets), np.int32), target_lo, target_hi, reach)
        face_world = target_world = None
        if c.world_count > 1:
            # World of every face: of its tet's particles, or of its source shape. World of every target: of
            # its shape, -1 for a shape of no world (the ground), which every world may meet.
            shape_world = m.shape_world.numpy()
            face_world = [
                key - 2 * virtual if key >= 2 * virtual else int(shape_world[key - virtual if key >= virtual else key])
                for key, _ in unique_faces
            ]
            target_world = [int(shape_world[target]) for target in unique_targets]
        # One world keeps no tables: every envelope is that world's.
        self._face_world = wp.array(face_world or [], dtype=int, device=self.device)
        self._target_world = wp.array(target_world or [], dtype=int, device=self.device)
        self.sweep = _ArticulationSweep(k, arm_radii, world_count=self.world_count)
        self._bounds(q0, x0, self.com0, self._roots(None))
        if self.status.numpy().any() or self.sweep.status.numpy().any():
            raise ValueError("Invalid initial contact envelopes")
        query_faces = unique_faces
        if material:
            query_faces = [(i, 0) for i in range(len(unique_faces))]
            allowed = sorted({(self.face_index[s, f], int(t)) for s, t, f in zip(sources, targets, faces, strict=True)})
        self.query = _ContactQuery(
            query_faces,
            unique_targets,
            allowed,
            planes=[t for t in unique_targets if types[t] == GeoType.PLANE],
            capacity=capacity,
            device=self.device,
            initial_bounds=(self.face_lo, self.face_hi, self.target_lo, self.target_hi),
            _samples_per_patch=slots_per_patch,
            world_count=c.world_count,
            face_world=face_world,
            target_world=target_world,
        )
        # Only complete cloth groups with one fixed sphere/mesh share all six boxes
        # and permissions. Keep capacity clipping on the original admission path.
        grouped = (
            material
            and bool(unique_faces)
            and len(unique_targets) == 1
            and types[unique_targets[0]] in (GeoType.SPHERE, GeoType.MESH)  # cloth never targets CONVEX_MESH
            and bodies[unique_targets[0]] == -1
            and sample_stride == 6
            and len(unique_faces) % 6 == 0
            and capacity >= c.count
            and all(source == -2 for source, _ in unique_faces)
        )
        if grouped:
            ordinals = np.asarray(unique_faces)[:, 1].reshape(-1, 6)
            grouped = bool(np.all(ordinals == (ordinals[:, :1] // 6) * 6 + np.arange(6)))
        self._cloth_target_prefix = wp.zeros(
            len(unique_faces) // 6 + 1 if grouped else 0, dtype=int, device=self.device
        )
        self._ids, self._scratch_ids = (wp.empty(capacity, dtype=wp.uint64, device=self.device) for _ in range(2))
        self._indices, self._scratch_indices = (wp.empty(capacity, dtype=int, device=self.device) for _ in range(2))
        self.identities = self._scratch_ids if (max(1, capacity) - 1).bit_length() % 2 else self._ids
        self._owned = {name: a for name, a in vars(self).items() if isinstance(a, wp.array)}
        self._metadata = (batch.all_samples, batch.support)
        if batch.material_surface is not None:
            self._metadata += (batch.material_surface,)
        self._borrowed = tuple((c, name, getattr(c, name)) for name in batch.METADATA_ARRAYS)
        self._borrowed += tuple(
            (owner, name, a) for owner in self._metadata for name, a in vars(owner).items() if isinstance(a, wp.array)
        )

    def buffers(self):
        return tuple(self._owned.values()) + self.sweep.buffers() + self.query.buffers()

    def validate_storage(self):
        metadata = (self.batch.all_samples, self.batch.support)
        if self.batch.material_surface is not None:
            metadata += (self.batch.material_surface,)
        if (
            metadata != self._metadata
            or any(getattr(self, name) is not a for name, a in self._owned.items())
            or any(getattr(owner, name) is not a for owner, name, a in self._borrowed)
        ):
            raise ValueError("Spatial contact storage changed")
        self.query.validate_storage()
        self.sweep.validate_storage()

    def _roots(self, roots):
        """Return current floating-root poses, defaulting to the start (None without roots)."""
        if not self.kinematics.floating_count:
            return None
        return (self.root_com0, self.root_rotation0) if roots is None else roots

    def begin_step(self, q, x, poses, *, rigid_com=None, roots=None):
        """Overwrite fixed physical-start snapshots; never reset them on Newton refresh."""
        self.validate_storage()
        com = self.com0 if rigid_com is None else rigid_com
        pairs = ((q, self.q0), (x, self.x0), (poses, self.poses0), (com, self.com0))
        if self.kinematics.floating_count:
            if roots is None:
                raise ValueError("Spatial contact requires the native floating-root start poses")
            pairs += ((roots[0], self.root_com0), (roots[1], self.root_rotation0))
        for source, target in pairs:
            if (
                not isinstance(source, wp.array)
                or (source.dtype, source.shape, source.device) != (target.dtype, target.shape, self.device)
                or not source.is_contiguous
            ):
                raise ValueError("Invalid native spatial contact start")
            if source.size and any(
                b.size and source.ptr < b.ptr + b.capacity and b.ptr < source.ptr + source.capacity
                for b in self.buffers()
                if b is not source
            ):
                raise ValueError("Spatial contact start aliases owned storage")
        for source, target in pairs:
            wp.copy(target, source)
        self.count.zero_()
        self.status.zero_()
        self._missing.zero_()
        self.mode_counts = None

    def _bounds(self, q, x, com, roots):
        self.status.zero_()
        roots0 = None if roots is None else (self.root_com0, self.root_rotation0)
        self.sweep.update(self.q0, q, roots0, roots)
        surface = self.batch.material_surface
        if surface is not None:
            wp.launch(
                _material_reach,
                self.face_material.size,
                [
                    self.face_material,
                    self.face_radius,
                    surface.edges,
                    self.x0,
                    x,
                    surface.anchor_d,
                    self.gamma,
                    self.face_reach,
                    self.status,
                ],
                device=self.device,
            )
        for prefix in ("face", "target"):
            data = [
                getattr(self, prefix + "_" + n) for n in ("shapes", "faces", "local_lo", "local_hi", "radii", "reach")
            ]
            c, s = self.batch.contact, self.batch.support
            wp.launch(
                _patch_bounds,
                len(data[0]),
                [
                    *data,
                    c.bodies,
                    c.transforms,
                    s.kinds,
                    s.indices,
                    self.bound_triangles,
                    self.x0,
                    x,
                    self.poses0,
                    self.com0,
                    com,
                    self.sweep.displacement,
                    self.sweep.numerical,
                    self.gamma,
                    self.tiny,
                    getattr(self, prefix + "_lo"),
                    getattr(self, prefix + "_hi"),
                    self.status,
                    self._face_world if prefix == "face" else self._target_world,
                ],
                device=self.device,
            )

    def update(self, q, x, *, rigid_com=None, roots=None):
        """Overwrite query and selection in a single capturable device chain."""
        self._query(q, x, rigid_com=rigid_com, roots=roots)
        self._order(self.capacity)

    def _query(self, q, x, *, rigid_com=None, roots=None):
        self.validate_storage()
        self.mode_counts = None
        com = self.com0 if rigid_com is None else rigid_com
        if self.kinematics.floating_count and roots is None:
            raise ValueError("Spatial contact query requires the current native floating-root poses")
        checked = ((q, self.q0), (x, self.x0), (com, self.com0))
        if roots is not None:
            checked += ((roots[0], self.root_com0), (roots[1], self.root_rotation0))
        for a, original in checked:
            if (
                not isinstance(a, wp.array)
                or (a.dtype, a.shape, a.device) != (original.dtype, original.shape, self.device)
                or not a.is_contiguous
            ):
                raise ValueError("Invalid native spatial contact state")
            if a.size and any(
                b.size and a.ptr < b.ptr + b.capacity and b.ptr < a.ptr + a.capacity
                for b in self.buffers()
                if b is not a
            ):
                raise ValueError("Spatial contact input aliases output")
        self._bounds(q, x, com, roots)
        # Only the mapped contact identities need ordering; sorting query keys first is redundant.
        if self._cloth_target_prefix.size:
            query = self.query
            query._prepare_bounds(self.face_lo, self.face_hi, self.target_lo, self.target_hi)
            wp.launch(
                _mark_cloth_target,
                self._cloth_target_prefix.size,
                [
                    query.face_lo,
                    query.face_hi,
                    query.target_lo,
                    query.target_hi,
                    query.status,
                    self._cloth_target_prefix,
                ],
                device=self.device,
            )
            array_scan(self._cloth_target_prefix, self._cloth_target_prefix)
            wp.launch(
                _write_cloth_target,
                self._cloth_target_prefix.size,
                [self._cloth_target_prefix, query.keys, query.count],
                device=self.device,
            )
        else:
            self.query.update(self.face_lo, self.face_hi, self.target_lo, self.target_hi, sort=False)

    def _order(self, span):
        self._missing.zero_()
        wp.launch(
            _join_status, self.world_count, [self.query.status, self.sweep.status, self.status], device=self.device
        )
        wp.launch(
            _map_query_keys,
            max(1, span),
            [
                self.query.keys,
                self.query.count,
                self.dictionary,
                self.original,
                self._ids,
                self._indices,
                self.status,
                self._missing,
            ],
            device=self.device,
        )
        wp.launch(
            _selection_count,
            1,
            [self.query.count, self.status, self._missing, int(self.world_count == 1), self.count],
            device=self.device,
        )
        ids, scratch, indices, scratch_indices = self._ids, self._scratch_ids, self._indices, self._scratch_indices
        run, workers = 1, min(span, _CONTACT_WORKERS)
        while run < span:
            wp.launch(
                _merge_contact_keys,
                workers,
                [ids, indices, scratch, scratch_indices, self.count, run, workers],
                device=self.device,
            )
            ids, scratch, indices, scratch_indices = scratch, ids, scratch_indices, indices
            run *= 2
        if span and ids is not self.identities:
            wp.copy(self.identities, ids, count=span)

    def check(self, *, warn=True, by_world=False):
        """Freeze host batch counts once with the existing Newton status readback.

        Invalid envelopes or identities raise. With ``by_world`` they raise
        only when no world is valid; otherwise :attr:`world_invalid` names the
        worlds that are, whose candidates the query did not produce, and the
        selection holds those of the other worlds.
        """
        wp.launch(
            _selection_packet,
            1,
            [
                self.identities,
                self.count,
                self.status,
                self.query.status,
                self._missing,
                self.query.dropped,
                self.batch.contact.legacy_count,
                self.batch.contact.legacy_count + self.batch.contact.actor_samples.material_start
                if self.batch.material_surface is not None
                else self.batch.contact.count,
                self.packet,
            ],
            device=self.device,
        )
        values = self.packet.numpy()
        flags, left, right, dropped, middle = map(int, values[:5])
        self.world_invalid = tuple(bool(value) for value in values[5:])
        # Some world is valid and the caller takes the others' failure world by world.
        partial = by_world and not all(self.world_invalid)
        valid = flags == 0 or partial
        self.mode_counts = (left, right) if valid else (0, 0)
        if self.batch.material_surface is not None:
            self.mode_counts = (left, middle - left, left + right - middle) if valid else (0, 0, 0)
        if not valid:
            raise ValueError(INVALID_ENVELOPE)
        if dropped and warn:
            warnings.warn(f"Contact query capacity dropped {dropped} candidates", RuntimeWarning, stacklevel=2)
        return dropped
