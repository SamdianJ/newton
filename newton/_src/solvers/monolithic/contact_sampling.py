# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed directed surface queries and actual two-endpoint scalar supports."""

import numpy as np

from ...geometry import GeoType, Mesh, ShapeFlags
from .actors import articulation_support

# CONVEX_MESH contacts through the MESH path: its own triangles as source, its texture SDF as target.
MESH_TYPES = (GeoType.MESH, GeoType.CONVEX_MESH)


def _check_convex(mesh, scale, label):
    """CONVEX_MESH contacts with its own triangles and SDF, so the mesh itself must be convex."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * np.asarray(scale, dtype=np.float64)
    tri = vertices[np.asarray(mesh.indices).reshape(-1, 3)]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    # Signed height of every vertex above every face plane; orientation is fixed by the centroid.
    height = np.einsum("fk,fvk->fv", normal, vertices[None, :, :] - tri[:, None, 0])
    inward = np.einsum("fk,fk->f", normal, vertices.mean(axis=0) - tri[:, 0]) > 0
    height[inward] *= -1
    # Mesh vertices are stored in their own precision (FP32 for Newton meshes): coplanar hull points
    # round off their planes by a few ulps of the coordinates.
    eps = (
        np.finfo(np.asarray(mesh.vertices).dtype).eps
        if np.issubdtype(np.asarray(mesh.vertices).dtype, np.floating)
        else 0.0
    )
    tolerance = 64 * max(eps, np.finfo(np.float64).eps) * float(np.abs(vertices).max())
    if height.max() > tolerance:
        raise ValueError(
            f"CONVEX_MESH shape {label!r} is not convex: a vertex lies {height.max():.3e} m outside a face plane. "
            "Monolithic contacts with the mesh triangles and SDF; pass its convex hull"
        )


def _sampled_source(geo, mesh):
    """Return whether a shape type can be a contact source surface."""
    return geo in (GeoType.SPHERE, GeoType.BOX, GeoType.CAPSULE) or (geo in MESH_TYPES and isinstance(mesh, Mesh))


def _sphere_grid():
    """Unit-sphere grid of the sphere sampler: 33 polar rings (pole to pole) by 32 azimuth slices."""
    theta, phi = np.linspace(0, np.pi, 33), np.arange(32) * (2 * np.pi / 32)
    return np.stack(
        (
            np.sin(theta[:, None]) * np.cos(phi),
            np.sin(theta[:, None]) * np.sin(phi),
            np.broadcast_to(np.cos(theta[:, None]), (33, 32)),
        ),
        axis=-1,
    )


def _sphere_faces(grid, rings):
    """Unit-sphere triangles of the given polar ring bands, with the pole triangles collapsed."""
    faces = []
    for i in rings:
        for j in range(32):
            a, b, c, d = grid[i, j], grid[i, (j + 1) % 32], grid[i + 1, j], grid[i + 1, (j + 1) % 32]
            if i > 0:
                faces.append((a, b, c))
            if i < 31:
                faces.append((b, d, c))
    return np.asarray(faces)


def _spherical_area(tri):
    """Exact unit-sphere area of each spherical triangle (Van Oosterom-Strackee)."""
    u, v, w = tri[:, 0], tri[:, 1], tri[:, 2]
    return 2 * np.arctan2(abs(np.einsum("ij,ij->i", u, np.cross(v, w))), 1 + np.sum(u * v + v * w + w * u, axis=1))


def _capsule_samples(radius, half_height, bary):
    """P1Q3 samples of a capsule along local z: two hemispherical caps and a cylinder band.

    Points lie on the exact surface with exact normals; weights are exact patch areas, so they
    sum to 4 pi r^2 + 4 pi r h. Caps use the sphere sampler's grid split at the equator; the band
    uses the same 32 azimuth slices and bands no taller than one slice's arc.
    """
    grid = _sphere_grid()
    points, normals, areas, triangles = [], [], [], []
    for rings, center in ((range(16), half_height), (range(16, 32), -half_height)):
        tri = _sphere_faces(grid, rings)
        on_sphere = np.einsum("qn,fni->fqi", bary, tri)
        n = on_sphere / np.linalg.norm(on_sphere, axis=2)[..., None]
        offset = np.array([0.0, 0.0, center])
        points.append(n * radius + offset)
        normals.append(n)
        areas.append(radius**2 * _spherical_area(tri))
        triangles.append(tri * radius + offset)
    if half_height > 0:
        bands = max(1, int(np.ceil(2 * half_height / (2 * np.pi * radius / 32))))
        z = np.linspace(-half_height, half_height, bands + 1)
        phi = np.arange(33) * (2 * np.pi / 32)
        params = []
        for k in range(bands):
            for j in range(32):
                a, b = (phi[j], z[k]), (phi[j + 1], z[k])
                c, d = (phi[j], z[k + 1]), (phi[j + 1], z[k + 1])
                params += [(a, b, c), (b, d, c)]
        params = np.asarray(params)  # (faces, 3 corners, (phi, z))
        sample = np.einsum("qn,fnk->fqk", bary, params)
        n = np.stack((np.cos(sample[..., 0]), np.sin(sample[..., 0]), np.zeros(sample.shape[:2])), axis=-1)
        points.append(n * radius + np.stack((np.zeros_like(sample[..., 1]),) * 2 + (sample[..., 1],), axis=-1))
        normals.append(n)
        dphi, dz = 2 * np.pi / 32, 2 * half_height / bands
        areas.append(np.full(len(params), radius * dphi * dz / 2))
        corners = np.stack((radius * np.cos(params[..., 0]), radius * np.sin(params[..., 0]), params[..., 1]), axis=-1)
        triangles.append(corners)
    return np.concatenate(points), np.concatenate(normals), np.concatenate(areas), np.concatenate(triangles)


BOX_TRIANGLES = 12
MAX_BOX_GRID_TRIANGLES = 1_000_000


def _box_grid_triangles(half_extents, spacing):
    """Box surface split into a grid of at most ``spacing`` per edge, two outward-wound triangles per cell."""
    h = np.asarray(half_extents, dtype=np.float64)[:3]
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError(f"Box sample spacing must be positive and finite, got {spacing}")
    # The relative slack keeps an edge of an exact multiple of the spacing (FP32 scales) at that many cells.
    cells = np.maximum(1, np.ceil(2 * h / spacing * (1 - 1e-6))).astype(int)
    count = 4 * (cells[0] * cells[1] + cells[1] * cells[2] + cells[0] * cells[2])
    if count > MAX_BOX_GRID_TRIANGLES:
        raise ValueError(
            f"Box of half extents {h.tolist()} m at box_sample_spacing {spacing} m needs {count} triangles "
            f"(limit {MAX_BOX_GRID_TRIANGLES}); use a larger spacing"
        )
    tris = []
    for axis in range(3):
        u, v = (a for a in range(3) if a != axis)
        gu = np.linspace(-h[u], h[u], cells[u] + 1)
        gv = np.linspace(-h[v], h[v], cells[v] + 1)
        for sign in (-1.0, 1.0):
            # (e_u x e_v) . e_axis is +1 for axes 0 and 2 and -1 for axis 1.
            flip = sign * (-1.0 if axis == 1 else 1.0) < 0
            for i in range(len(gu) - 1):
                for j in range(len(gv) - 1):
                    c = np.zeros((4, 3))
                    c[:, axis] = sign * h[axis]
                    c[:, u] = (gu[i], gu[i + 1], gu[i + 1], gu[i])
                    c[:, v] = (gv[j], gv[j], gv[j + 1], gv[j + 1])
                    for tri in (c[[0, 1, 2]], c[[0, 2, 3]]):
                        tris.append(tri[::-1] if flip else tri)
    return np.asarray(tris)


def _surface_samples(geo, scale, mesh=None, *, box_spacing=None, _return_triangles=False):
    """Return local P1Q3 points, outward normals and scaled surface weights.

    ``box_spacing`` [m] samples a box on a face grid of that spacing instead of its 12 triangles
    (same-tree contact: two coarse boxes can cross edge to edge with no sample inside).
    """
    bary = np.eye(3) * 0.5 + np.full((3, 3), 1 / 6)
    if geo == GeoType.CAPSULE:
        if not np.isfinite(scale).all() or scale[0] <= 0 or scale[1] < 0:
            raise ValueError("Invalid source capsule scale: radius must be positive and half_height nonnegative")
        points, normals, area, tri = _capsule_samples(float(scale[0]), float(scale[1]), bary)
    elif geo == GeoType.SPHERE:
        if not np.isfinite(scale).all() or scale[0] <= 0:
            raise ValueError("Invalid source sphere scale")
        theta, phi = np.linspace(0, np.pi, 33), np.arange(32) * (2 * np.pi / 32)
        grid = np.stack(
            (
                np.sin(theta[:, None]) * np.cos(phi),
                np.sin(theta[:, None]) * np.sin(phi),
                np.broadcast_to(np.cos(theta[:, None]), (33, 32)),
            ),
            axis=-1,
        )
        faces = []
        for i in range(32):
            for j in range(32):
                a, b, c, d = grid[i, j], grid[i, (j + 1) % 32], grid[i + 1, j], grid[i + 1, (j + 1) % 32]
                if i > 0:
                    faces.append((a, b, c))
                if i < 31:
                    faces.append((b, d, c))
        tri = np.asarray(faces)
        u, v, w = tri[:, 0], tri[:, 1], tri[:, 2]
        area = (
            2
            * scale[0] ** 2
            * np.arctan2(abs(np.einsum("ij,ij->i", u, np.cross(v, w))), 1 + np.sum(u * v + v * w + w * u, axis=1))
        )
        points = np.einsum("qn,fni->fqi", bary, tri)
        normals = points / np.linalg.norm(points, axis=2)[..., None]
        points = normals * scale[0]
        tri = tri * scale[0]
    else:
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Invalid source shape scale")
        if geo == GeoType.BOX and box_spacing is not None:
            tri = _box_grid_triangles(scale, box_spacing)
        else:
            if geo == GeoType.BOX:
                mesh = Mesh.create_box(1.0, compute_inertia=False)
            elif geo not in MESH_TYPES or not isinstance(mesh, Mesh):
                raise ValueError("Unsupported contact source shape")
            indices = np.asarray(mesh.indices)
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            if indices.size % 3 or vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                raise ValueError("Invalid source mesh topology")
            if not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0) or np.any(indices >= len(vertices)):
                raise ValueError("Invalid source mesh indices")
            tri = (vertices * scale)[indices.reshape(-1, 3)]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cross, axis=1) / 2
        if not len(area) or not np.isfinite(area).all() or np.any(area <= 0):
            raise ValueError("Source faces must have positive finite area")
        points = np.einsum("qn,fni->fqi", bary, tri)
        normals = np.repeat((cross / (2 * area[:, None]))[:, None], 3, axis=1)
    result = points.reshape(-1, 3), normals.reshape(-1, 3), np.repeat(area / 3, 3)
    return (*result, tri) if _return_triangles else result


def _canonical_shapes(actors, shapes):
    """Order shapes by owning actor and actor-local index, then unowned shapes in Model order.

    Contact sample identities, and so the order in which reductions add contact
    terms, follow this order rather than Model shape creation order.
    """
    owner, local = actors.maps["shape_owner"], actors.maps["shape_local"]
    unowned = len(actors.actors)
    return sorted((int(s) for s in shapes), key=lambda s: (owner[s], local[s]) if owner[s] >= 0 else (unowned, s))


def _checked_contact_capacity(count, support, triplets, base=0):
    if min(count, support, triplets, base) < 0 or max(3 * count + 1, support, base + triplets) >= 2**31:
        raise ValueError("Actor contact capacity exceeds int32")


def _shared_prefix(a, b):
    """Number of leading (column, entry) supports whose columns coincide."""
    n = 0
    while n < min(len(a), len(b)) and a[n][0] == b[n][0]:
        n += 1
    return n


class ContactSamples:
    """Freeze Model-selected directed keys without rebuilding collision filters."""

    def __init__(
        self,
        model,
        actors,
        *,
        radius,
        base_triplet_count,
        _expand_support=True,
        _materials=None,
        _self_pairs=frozenset(),
        _self_box_spacing=None,
    ):
        if type(_expand_support) is not bool:
            raise ValueError("Contact support expansion mode must be boolean")
        self.model = model
        self.actors = actors
        self.meshes = {}
        self.sources = {}
        self.count = 0
        self.triplet_capacity = 0
        self.support_size = 0
        self.fields = {}
        self.pair_kinds = {}
        #: Number of worlds, and for each class of samples (tet faces on rigid shapes, then actor surfaces) the
        #: first sample and the number of samples of one world. The samples of a class run world by world, each
        #: world in the order it has alone, so the world of a sample is an integer division.
        self.world_count = actors.world_count
        self.world_spans = ((0, 0), (0, 0))
        shape_types = model.shape_type.numpy()
        if _self_box_spacing is None and any(shape_types[s] == GeoType.BOX for p in _self_pairs for s in p):
            raise ValueError("Same-tree box pairs need a box sample spacing (the rest check samples the face grid)")
        # Box sources with face-grid samples (same-tree pairs) -> spacing. Their grid faces are numbered
        # after the box's 12 triangles, so a box that is also an ordinary source keeps faces 0-11.
        self.grid_sources = {}
        self.keys, self.supports, self.selectors = [], [], []
        self.body_kind = np.full(model.body_count, -1, dtype=np.int32)
        self.body_local = np.full(model.body_count, -1, dtype=np.int32)
        rigids = [a for a in actors.actors if a.kind == "rigid"]
        arms = tuple(a for a in actors.actors if a.kind == "articulation")
        if not rigids and _materials is None and not arms:
            # A contact-free scene still reports its (empty) target set.
            self.rigid_shapes, self.targets_used = (), ()
            return
        tree_support = articulation_support(model, arms)
        for body, (local, _) in tree_support.items():
            self.body_kind[body], self.body_local[body] = 0, local
        for i, actor in enumerate(rigids):
            self.body_kind[actor.body_indices[0]], self.body_local[actor.body_indices[0]] = 1, i
        self.rigid_shapes = tuple(s for a in rigids for s in a.shape_indices)
        for name in ("shape_flags", "shape_contact_pairs", "shape_world", "shape_collision_group"):
            self.sources[name] = getattr(model, name)
        self.values = {name: value.numpy().copy() for name, value in self.sources.items()}
        self.pair_count = model.shape_contact_pair_count
        self.filter_store = model._shape_collision_filter_store()
        self.filters = model.shape_collision_filter_pairs_array().copy()
        flags, pairs = self.values["shape_flags"], self.values["shape_contact_pairs"]
        if pairs.shape != (self.pair_count, 2) or np.any(pairs < 0) or np.any(pairs >= model.shape_count):
            raise ValueError("Invalid Model shape contact pairs")
        owner = actors.maps["shape_owner"]
        bodies, types, scales, margins = (
            getattr(model, n).numpy() for n in ("shape_body", "shape_type", "shape_scale", "shape_margin")
        )
        margins = margins.astype(np.float64)
        support = {body: columns for body, (_, columns) in tree_support.items()}
        for a in rigids:
            support[a.body_indices[0]] = [(a.dof_start + j, j) for j in range(6)]
        points, normals, weights, offsets, source_shapes, targets, faces, slots = [], [], [], [], [], [], [], []

        def append(source, target, face, slot, point, normal, area, gap_offset, columns, selectors):
            k = len(columns)
            self.count += 1
            self.support_size += 3 * k
            self.triplet_capacity += 3 * k * k
            _checked_contact_capacity(self.count, self.support_size, self.triplet_capacity, base_triplet_count)
            self.keys.append((source, target, face, slot))
            if _expand_support:
                self.supports.append(tuple(columns))
                self.selectors.append(tuple(selectors))
            points.append(point)
            normals.append(normal)
            weights.append(area)
            offsets.append(gap_offset)
            source_shapes.append(source)
            targets.append(target)
            faces.append(face)
            slots.append(slot)

        triangles = model.tri_indices.numpy() if model.tri_indices is not None else np.empty((0, 3), dtype=np.int32)
        rest = model.particle_q.numpy().astype(np.float64)
        rest_area = (
            np.linalg.norm(
                np.cross(rest[triangles[:, 1]] - rest[triangles[:, 0]], rest[triangles[:, 2]] - rest[triangles[:, 0]]),
                axis=1,
            )
            / 2
        )
        tet_targets = _canonical_shapes(
            actors, [s for s in self.rigid_shapes if flags[s] & int(ShapeFlags.COLLIDE_PARTICLES)]
        )
        cloth_faces = set() if _materials is None else {int(f) for obj in _materials.cloth for f in obj["triangle_ids"]}
        if _materials is not None:
            tet_targets = _canonical_shapes(actors, np.flatnonzero(flags & int(ShapeFlags.COLLIDE_PARTICLES)))
        # A face meets the targets of its own world (and those of no world). One world of rigid and tet actors
        # holds every target, so nothing is compared there.
        by_world = _materials is not None or self.world_count > 1
        particle_world = model.particle_world.numpy() if by_world else None
        for face, tri in enumerate(triangles):
            if face in cloth_faces:
                continue
            for slot in range(3):
                for target in tet_targets:
                    if by_world:
                        world = int(particle_world[tri[0]])
                        target_world = int(self.values["shape_world"][target])
                        if world >= 0 and target_world >= 0 and world != target_world:
                            continue
                    self.pair_kinds[-1, target] = "R-T" if _materials is None else "tet-shape"
                    cols, sels = [], []
                    for node, particle in enumerate(tri):
                        row = actors.maps["particle_to_global"][particle]
                        if row >= 0:
                            for j in range(3):
                                cols.append(row + j)
                                sels.append((0, 3 * node + j))
                    for col, j in support.get(int(bodies[target]), ()):
                        cols.append(col)
                        sels.append((1, j))
                    append(
                        -1,
                        target,
                        face,
                        slot,
                        np.zeros(3),
                        np.zeros(3),
                        rest_area[face] / 3,
                        radius + margins[target],
                        cols,
                        sels,
                    )
        face_samples = self.count
        surfaces, seen = {}, set()
        targets_used = set(tet_targets)
        # Each CONVEX_MESH shape is checked once, however many pairs and roles it takes.
        convex_checked = set()

        def check_convex(shape, scale):
            if types[shape] == GeoType.CONVEX_MESH and shape not in convex_checked:
                _check_convex(model.shape_source[shape], scale, model.shape_label[shape])
                convex_checked.add(shape)

        # Pairs, and each pair's two directions, follow the canonical shape order.
        rank = {s: i for i, s in enumerate(_canonical_shapes(actors, range(model.shape_count)))}
        ordered = sorted(
            (sorted(map(int, pair), key=rank.get) for pair in pairs), key=lambda p: (rank[p[0]], rank[p[1]])
        )
        for a, b in ordered:
            mechanical_pair = bodies[a] in tree_support and bodies[b] in tree_support
            self_pair = tuple(sorted((a, b))) in _self_pairs
            if owner[a] == owner[b] and not self_pair:
                continue
            collide = flags[a] & int(ShapeFlags.COLLIDE_SHAPES) and flags[b] & int(ShapeFlags.COLLIDE_SHAPES)
            if not collide and not (mechanical_pair or a in self.rigid_shapes or b in self.rigid_shapes):
                # Link-world pairs follow the shape flags, which scenes may clear after
                # finalization without rebuilding the Model's pair list.
                continue
            pair = tuple(sorted((a, b)))
            if pair in seen:
                raise ValueError("Duplicate effective Model shape pair")
            seen.add(pair)
            if not flags[a] & int(ShapeFlags.COLLIDE_SHAPES) or not flags[b] & int(ShapeFlags.COLLIDE_SHAPES):
                raise ValueError("Model shape pair conflicts with collision flags")
            dynamic = [bool(support.get(int(bodies[s]), ())) for s in (a, b)]
            if not any(dynamic):
                continue
            kind = (
                "A-self"
                if self_pair
                else "A-A"
                if mechanical_pair
                else "A-static"
                if not all(dynamic) and a not in self.rigid_shapes and b not in self.rigid_shapes
                else "rigid-static"
                if not all(dynamic)
                else "R-R"
                if all(s in self.rigid_shapes for s in (a, b))
                else "A-R"
            )
            arm = a if dynamic[0] else b
            other = b if arm == a else a
            if kind == "A-static" and types[arm] == GeoType.PLANE and types[other] == GeoType.PLANE:
                # Two planes have no surface to sample: neither is a source. Any other static
                # partner would lose contact with the link plane, so it fails below.
                continue
            if kind == "A-static" and not _sampled_source(types[arm], model.shape_source[arm]):
                # A link surface the solver cannot sample would have no contact with the world;
                # fail rather than drop the pair (clear COLLIDE_SHAPES to opt out).
                label = lambda s: model.shape_label[s] if s < len(model.shape_label) else str(s)  # noqa: E731
                body = int(bodies[arm])
                raise ValueError(
                    f"Link shape {label(arm)!r} (index {arm}, body {model.body_label[body]!r}, "
                    f"{GeoType(int(types[arm])).name}) cannot be a contact source; it is paired with static "
                    f"shape {label(other)!r}. Use a sphere, box, capsule or mesh, or clear its COLLIDE_SHAPES flag"
                )
            self.pair_kinds[pair] = kind
            for source, target, enabled in ((a, b, dynamic[0]), (b, a, dynamic[1])):
                if not enabled:
                    continue
                # Box sources of same-tree pairs use the finer face grid; every other source is unchanged.
                spacing = _self_box_spacing if self_pair and types[source] == GeoType.BOX else None
                if (source, spacing) not in surfaces:
                    surfaces[source, spacing] = _surface_samples(
                        types[source], scales[source].astype(float), model.shape_source[source], box_spacing=spacing
                    )
                if types[source] in MESH_TYPES:
                    mesh = model.shape_source[source]
                    check_convex(source, scales[source])
                    self.meshes[source] = (mesh, np.array(mesh.vertices, copy=True), np.array(mesh.indices, copy=True))
                targets_used.add(target)
                ps, ns, ws = surfaces[source, spacing]
                first_face = 0
                if spacing is not None:
                    self.grid_sources[source] = spacing
                    first_face = BOX_TRIANGLES
                cols, sels = [], []
                ends = [support.get(int(bodies[s]), ()) for s in (source, target)]
                # Same-tree ends share the columns on their common ancestors' root path (a prefix of both
                # sorted supports); those DoFs move both ends rigidly, so they carry no self-contact column.
                shared = _shared_prefix(ends[0], ends[1]) if self_pair else 0
                for end, columns in enumerate(ends):
                    for col, j in columns[shared:]:
                        cols.append(col)
                        sels.append((end, j))
                for index, (p, n, w) in enumerate(zip(ps, ns, ws, strict=True)):
                    append(
                        source,
                        target,
                        first_face + index // 3,
                        index % 3,
                        p,
                        n,
                        w * (0.5 if all(dynamic) else 1),
                        margins[source] + margins[target],
                        cols,
                        sels,
                    )
        self.material_start = self.count
        if _materials is not None:
            from .contact_material_sampling import _append_material_samples  # noqa: PLC0415

            material_targets = set(_append_material_samples(self, _materials, support, append))
            targets_used.update(material_targets)
        # Shapes that particles (tet surface, cloth, cable) contact. CAPSULE is a rigid/link target only.
        particle_targets = (set(tet_targets) if len(triangles) else set()) | (
            material_targets if _materials is not None else set()
        )
        used_shapes = targets_used | {s for s in source_shapes if s >= 0}
        for s in used_shapes:
            geo, scale = types[s], scales[s]
            if geo not in (GeoType.PLANE, GeoType.SPHERE, GeoType.BOX, GeoType.CAPSULE, *MESH_TYPES):
                raise ValueError("Unsupported actor contact target")
            if geo in (GeoType.CAPSULE, GeoType.CONVEX_MESH) and s in particle_targets:
                raise ValueError(
                    f"{GeoType(int(geo)).name} shape {s} is a particle (tet, cloth or cable) contact target; this "
                    "type supports only rigid and link contact. Clear its COLLIDE_PARTICLES flag or use a sphere, "
                    "box or mesh"
                )
            if geo == GeoType.CAPSULE and (scale[0] <= 0 or scale[1] < 0):
                raise ValueError("Invalid capsule target scale: radius must be positive and half_height nonnegative")
            if not np.isfinite(scale).all() or not np.isfinite(margins[s]) or margins[s] < 0:
                raise ValueError("Invalid target shape scale or margin")
            if geo == GeoType.PLANE and (
                s not in targets_used
                or np.any(scale[:2] != 0)
                or (_materials is None and support.get(int(bodies[s]), ()))
            ):
                raise ValueError("New plane target must be infinite and static outside material contact")
            if (geo == GeoType.SPHERE and scale[0] <= 0) or (geo == GeoType.BOX and np.any(scale <= 0)):
                raise ValueError("Invalid analytic target scale")
            if geo in MESH_TYPES:
                mesh = model.shape_source[s]
                _surface_samples(geo, scale.astype(float), mesh)
                check_convex(s, scale)
                self.meshes[s] = (mesh, np.array(mesh.vertices, copy=True), np.array(mesh.indices, copy=True))
        self.targets_used = tuple(sorted(targets_used))
        self.source_shapes = np.asarray(source_shapes, dtype=np.int32)
        self.targets = np.asarray(targets, dtype=np.int32)
        self.faces, self.slots = np.asarray(faces, dtype=np.int32), np.asarray(slots, dtype=np.int32)
        self.points, self.normals = np.asarray(points).reshape(-1, 3), np.asarray(normals).reshape(-1, 3)
        self.weights, self.offsets = np.asarray(weights), np.asarray(offsets)
        if self.world_count > 1:
            face_world = (particle_world[triangles[:, 0]] if len(triangles) else np.empty(0)).astype(np.int64)
            self.world_spans = self._spans_by_world(face_samples, face_world, types)
        if self.count:
            self.fields = {
                "actor_contact.rule": np.frombuffer(b"directed-p1q3/v1", dtype=np.uint8),
                "actor_contact.keys": np.asarray(self.keys, dtype=np.int32),
                "actor_contact.points": self.points,
                "actor_contact.normals": self.normals,
                "actor_contact.weights": self.weights,
                "actor_contact.offsets": self.offsets,
                "actor_contact.flags": flags,
                "actor_contact.pairs": pairs,
                "actor_contact.world": self.values["shape_world"],
                "actor_contact.group": self.values["shape_collision_group"],
                "actor_contact.filters": self.filters,
            }
            if _materials is not None:
                self.fields["material_contact.rule"] = np.frombuffer(b"shell-p1q3-rod-gauss2-ring64/v1", dtype=np.uint8)
                for name in ("cable_edges", "cable_coordinates", "cable_normals"):
                    self.fields["material_contact." + name] = getattr(self, name)
            for s, (_, vertices, indices) in self.meshes.items():
                self.fields[f"actor_contact.mesh.{s}.vertices"] = vertices
                self.fields[f"actor_contact.mesh.{s}.indices"] = indices

    def _spans_by_world(self, face_samples, face_world, types):
        """Return each sample class's ``(first sample, samples of one world)`` once every world holds world 0's.

        A world's samples must be those of world 0 with the shapes and faces
        of its own: the same sources and targets in the same order, the same
        faces and slots. The numbers of a sample (point, normal, weight,
        offset) are the world's own. A source whose number of samples follows
        its size (a capsule, by its radius and half height) must therefore
        have the same proportions in every world.
        """
        shape_world = self.values["shape_world"].astype(np.int64)
        members = [np.flatnonzero(shape_world == world) for world in range(self.world_count)]
        # Name of a shape within its world: its place among the world's shapes, or below -1 among those of none.
        # The last entry is read through index -1, the source of a tet face sample.
        local = np.full(len(shape_world) + 1, -1, dtype=np.int64)
        for shapes in members:
            local[shapes] = np.arange(len(shapes))
        static = np.flatnonzero(shape_world < 0)
        local[static] = -2 - np.arange(len(static))
        tet = self.source_shapes < 0
        sample_world = shape_world[np.maximum(self.source_shapes, 0)]
        sample_world[tet] = face_world[self.faces[tet]]
        faces = self.faces.astype(np.int64)
        faces[tet] -= np.searchsorted(face_world, sample_world[tet])
        keys = np.stack([local[self.source_shapes], local[self.targets], faces, self.slots], axis=1)
        spans = []
        for start, end in ((0, face_samples), (face_samples, self.material_start)):
            worlds = sample_world[start:end]
            if np.any(worlds < 0) or np.any(np.diff(worlds) < 0):
                raise ValueError("Contact samples of several worlds are not listed world by world")
            counts = np.bincount(worlds, minlength=self.world_count)
            firsts = start + np.r_[0, np.cumsum(counts)]
            reference = keys[firsts[0] : firsts[1]]
            for world in range(1, self.world_count):
                part = keys[firsts[world] : firsts[world + 1]]
                if len(part) == len(reference) and np.array_equal(part, reference):
                    continue
                # Name the first source whose samples differ in number, if there is one.
                ours, theirs = (
                    dict(zip(*np.unique(k[:, 0], return_counts=True), strict=True)) for k in (part, reference)
                )
                for source in sorted(set(ours) | set(theirs)):
                    if ours.get(source, 0) != theirs.get(source, 0) and source >= 0:
                        shape = int(members[world][source])
                        raise ValueError(
                            f"World {world} differs from world 0 in the contact samples of shape {shape} "
                            f"({GeoType(int(types[shape])).name}): {ours.get(source, 0)} and {theirs.get(source, 0)}. "
                            "The number of samples of a capsule follows its radius and half height, which must "
                            "have the same proportions in every world"
                        )
                raise ValueError(f"World {world} differs from world 0 in its contact samples")
            spans.append((start, int(counts[0])))
        return tuple(spans)

    def sample_worlds(self):
        """World of every sample: 0 throughout for one world, otherwise by division within the sample's class."""
        worlds = np.zeros(self.count, dtype=np.int32)
        if self.world_count > 1:
            for start, size in self.world_spans:
                if size:
                    worlds[start : start + size * self.world_count] = np.repeat(np.arange(self.world_count), size)
        return worlds

    def validate_identity(self):
        if not self.sources:
            return
        for name, source in self.sources.items():
            if getattr(self.model, name) is not source or not np.array_equal(source.numpy(), self.values[name]):
                raise ValueError(f"Actor contact model changed: {name}")
        if (
            self.model.shape_contact_pair_count != self.pair_count
            or self.model._shape_collision_filter_store() is not self.filter_store
        ):
            raise ValueError("Actor contact pair/filter storage changed")
        if not np.array_equal(self.model.shape_collision_filter_pairs_array(), self.filters):
            raise ValueError("Actor contact filters changed")
        for s, (mesh, vertices, indices) in self.meshes.items():
            if (
                self.model.shape_source[s] is not mesh
                or not np.array_equal(mesh.vertices, vertices)
                or not np.array_equal(mesh.indices, indices)
            ):
                raise ValueError("Actor contact source mesh changed")
