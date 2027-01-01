# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shape contact on the surface of bonded tets (``tet_attachment``).

A contact point on a tet face is ``p = sum_a beta_a x_a``. Its free vertices have columns of their own; the bonded
ones move with their link and give each joint ``i`` on the link's root path one more column,

    u_i = sum_a beta_a (jt_i + jw_i x s_a)    (a bonded),

which joins the contact's other columns: the joint rows then hold the force, the tangent and the roundoff of the
bonded part. Two kinds of samples are left out. A face with three bonded vertices moves rigidly with the link, whose
own shapes stand for it; and a tet does not touch the shapes of its link, nor of links welded to it, because their
relative motion is only the tet's own deformation at the edge of the bond. Links that are each fixed to the world are
not welded to one another: they keep their contact, as shapes of the world do.
"""

import warnings
from typing import Any

import numpy as np
import warp as wp

from ...geometry import GeoType, ShapeFlags
from ...geometry.kernels import sdf_box, sdf_capsule, sdf_cylinder, sdf_mesh, sdf_plane, sdf_sphere
from .actors import _tree_joint_mask, articulation_support
from .articulation import _packed_column
from .contact import _geometry_type, _response_type
from .contact_actor import _absolute_matrix
from .contact_batch import _batch_types, _project_contact_column
from .contact_pool import _pool_types
from .contact_roundoff import _abs_vector

wp.set_module_options({"enable_backward": False})

EXPOSED_EDGE_SHARE = 0.1
"""A face without samples counts as covered by its link up to this share of its shortest edge above the shapes."""


@wp.kernel
def _append_attached_columns(
    samples: Any,
    support: Any,
    geometry: Any,
    triangles: wp.array2d[int],
    slots: wp.array[int],
    links: wp.array[int],
    levers: wp.array[Any],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    normal: wp.array[Any],
    tangent: wp.array[Any],
    weights: wp.array2d[Any],
    local_r: wp.array[Any],
    response: Any,
    legacy: bool,
    candidates: Any,
    flags: wp.array[int],
):
    """Add the joint columns of the bonded vertices to the tet faces of a projected contact chunk."""
    i = wp.tid()
    if i >= candidates.count[0] or flags[0] != 0 or (not legacy and samples.sources[i] != -1):
        return
    n = normal[i]
    lever, reach = type(n)(0.0), type(n)(0.0)
    share = type(n[0])(0.0)
    link = int(-1)
    for node in range(3):
        slot = slots[triangles[samples.faces[i], node]]
        if slot >= 0:
            bary = type(n[0])(1.0) / type(n[0])(6.0)
            if node == samples.slots[i] % 3:
                bary = type(n[0])(2.0) / type(n[0])(3.0)
            share += bary
            lever += bary * levers[slot]
            reach += bary * _abs_vector(levers[slot])
            link = links[slot]
    if link < 0:
        return
    # The tangent frame of _project_contact_chunk.
    axis = type(n)(1.0, 0.0, 0.0)
    if wp.abs(n[1]) < wp.abs(n[0]) and wp.abs(n[1]) <= wp.abs(n[2]):
        axis = type(n)(0.0, 1.0, 0.0)
    elif wp.abs(n[2]) < wp.abs(n[0]):
        axis = type(n)(0.0, 0.0, 1.0)
    t = tangent[i]
    if weights[i, 1] != type(n[0])(0.0) and wp.length(t) == type(n[0])(0.0):
        t = wp.normalize(wp.cross(n, axis))
    transverse = wp.cross(n, t)
    rotation = geometry.rotation[i]
    k = candidates.support_counts[i] + 0
    for index in range(support.offsets[link], support.offsets[link + 1]):
        linear, angular = _packed_column(jt, support.local[index]), _packed_column(jw, support.local[index])
        column = share * linear + wp.cross(angular, lever)
        a = _abs_vector(angular)
        products = type(n)(
            a[1] * reach[2] + a[2] * reach[1], a[2] * reach[0] + a[0] * reach[2], a[0] * reach[1] + a[1] * reach[0]
        )
        eight = type(n[0])(8.0)
        magnitude = eight * (products + share * _abs_vector(linear)) + eight * _abs_vector(column)
        _project_contact_column(
            candidates,
            i,
            k,
            support.columns[index],
            wp.transpose(rotation) * column,
            local_r[i],
            geometry.gradient[i],
            t,
            transverse,
            False,
            type(n[0])(0.0),
            0,
            rotation,
            response.residual_magnitude[i],
            wp.transpose(_absolute_matrix(rotation)) * magnitude,
            type(n)(0.0),
            angular,
            # The joint turns the later columns of its own end; past every free vertex, whose columns have order 0.
            2 * (support.orders[index] + 1),
        )
        k += 1
    candidates.support_counts[i] = k


@wp.kernel
def _shape_clearance(
    points: wp.array[wp.vec3],
    shapes: wp.array[int],
    poses: wp.array[wp.transform],
    types: wp.array[int],
    scales: wp.array[wp.vec3],
    sources: wp.array[wp.uint64],
    clearance: wp.array[float],
):
    """Signed distance [m] of each point to the nearest of the ``shapes``; other shape types cover nothing."""
    i = wp.tid()
    nearest = float(wp.inf)
    for j in range(shapes.shape[0]):
        shape = shapes[j]
        point = wp.transform_point(wp.transform_inverse(poses[j]), points[i])
        kind, scale = types[shape], scales[shape]
        distance = float(wp.inf)
        if kind == GeoType.BOX:
            distance = sdf_box(point, scale[0], scale[1], scale[2])
        elif kind == GeoType.SPHERE:
            distance = sdf_sphere(point, scale[0])
        elif kind == GeoType.CAPSULE:
            distance = sdf_capsule(point, scale[0], scale[1], 2)
        elif kind == GeoType.CYLINDER:
            distance = sdf_cylinder(point, scale[0], scale[1], 2)
        elif kind == GeoType.PLANE:
            distance = sdf_plane(point, scale[0], scale[1])
        elif (kind == GeoType.MESH or kind == GeoType.CONVEX_MESH) and wp.min(scale) > 0.0:
            local = wp.cw_div(point, scale)
            distance = sdf_mesh(sources[shape], local, 1.0e6) * wp.min(scale)
        nearest = wp.min(nearest, distance)
    clearance[i] = nearest


def _welded(model):
    """A label for every body, equal for those that tree joints without motion join; the world joins none."""
    parents, children, starts = (getattr(model, n).numpy() for n in ("joint_parent", "joint_child", "joint_qd_start"))
    labels = np.arange(model.body_count)
    for joint in np.flatnonzero(_tree_joint_mask(model) & (parents >= 0) & (np.diff(starts) == 0)):
        labels[labels == labels[children[joint]]] = labels[parents[joint]]
    return labels


class BondedFaces:
    """The surface triangles of bonded tets: their joint columns, the samples left out and the link shapes excluded.

    ``rest`` is the FP64 tree at the Model's joint coordinates, ``radius`` the contact radius of tet faces [m]."""

    def __init__(self, model, actors, articulations, attachment, rest, *, radius):
        bonds, device = attachment.bonds, model.device
        self.particles = bonds.particles
        slots = np.full(model.particle_count, -1, dtype=np.int32)
        slots[bonds.particles] = np.arange(len(bonds.particles))
        triangles = model.tri_indices.numpy().reshape(-1, 3)
        held = slots[triangles] >= 0
        vertex_groups = bonds.groups
        group_of = {int(tet): g for g, tet in enumerate(bonds.tets)}
        self.groups = np.asarray([group_of.get(int(t), -1) for t in actors.face_tet], dtype=np.int32)
        """Bonded tet (its number among them) of each Model triangle, -1 for others."""
        first = slots[triangles[np.arange(len(triangles)), held.argmax(axis=1)]] if len(triangles) else slots[:0]
        self.links = np.where(held.any(axis=1), bonds.bodies[vertex_groups[np.maximum(first, 0)]], -1)
        """Model body whose joints move the face's bonded vertices, -1 without one."""
        self.dropped = held.all(axis=1)
        """Faces with three bonded vertices: no samples."""
        support = articulation_support(model, articulations)
        labels, bodies = _welded(model), model.shape_body.numpy()
        self.shapes = tuple(
            frozenset(np.flatnonzero((bodies >= 0) & (labels[bodies] == labels[link])).tolist())
            for link in bonds.bodies
        )
        """For each bonded tet the shapes of its link and of links welded to it."""
        self.slots, self.levers = attachment.slots, attachment.levers
        self.vertex_links = wp.array(bonds.bodies[vertex_groups], dtype=int, device=device)
        self._warn_exposed(model, support, rest, triangles, bonds, radius)

    def allows(self, face, shape):
        """Whether the contact samples of a Model triangle against a shape exist."""
        group = self.groups[face]
        return not self.dropped[face] and (group < 0 or int(shape) not in self.shapes[group])

    def keep(self, shapes):
        """The samples that exist among every triangle, its three points and every target of ``shapes`` (bool, flat)."""
        table = np.ones((len(self.groups), len(shapes)), dtype=bool)
        for group, own in enumerate(self.shapes):
            table[np.ix_(self.groups == group, np.isin(shapes, sorted(own)))] = False
        table[self.dropped] = False
        return np.repeat(table, 3, axis=0).ravel()

    def buffers(self):
        return self.slots, self.vertex_links, self.levers

    def append_columns(self, batch, state, legacy):
        """Add the bonded vertices' joint columns to the chunk ``batch`` has just projected."""
        wp.launch(
            _append_attached_columns,
            batch.batch_capacity,
            [
                batch.samples,
                batch.support,
                batch.current,
                batch.contact.triangles,
                self.slots,
                self.vertex_links,
                self.levers,
                state[3],
                state[4],
                batch.normal,
                batch.tangent,
                batch.weights,
                batch.local_r,
                batch.response,
                legacy,
                batch.pool.candidates,
                batch._flags,
            ],
            device=batch.device,
        )

    def _warn_exposed(self, model, support, rest, triangles, bonds, radius):
        """Name the faces without samples that no shape of their link covers: objects pass through them."""
        flags = model.shape_flags.numpy()
        collides = (flags & int(ShapeFlags.COLLIDE_PARTICLES | ShapeFlags.COLLIDE_SHAPES)) != 0
        com, turn = rest.com.numpy(), rest.rotations.numpy()
        local_com, transforms = model.body_com.numpy().astype(np.float64), model.shape_transform.numpy()
        x = model.particle_q.numpy().astype(np.float64)
        weights = np.full((3, 3), 1 / 6) + np.eye(3) / 2
        for g, own in enumerate(self.shapes):
            faces = np.flatnonzero(self.dropped & (self.groups == g))
            others = np.setdiff1d(np.flatnonzero(collides), sorted(own))
            if not faces.size or not others.size:
                continue
            covers = np.asarray([s for s in sorted(own) if collides[s]], dtype=np.int32)
            corners = x[triangles[faces]]
            edges = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).min(axis=1)
            clearance = np.full((len(faces), 3), np.inf)
            if covers.size:
                poses = []
                for shape in covers:
                    body = int(model.shape_body.numpy()[shape])
                    packed = support[body][0]
                    origin = com[packed] - turn[packed] @ local_com[body]
                    pose = wp.transform(wp.vec3(*origin), wp.quat_from_matrix(wp.mat33(*turn[packed].ravel())))
                    poses.append(pose * wp.transform(*transforms[shape]))
                out = wp.zeros(3 * len(faces), dtype=float, device=model.device)
                wp.launch(
                    _shape_clearance,
                    out.size,
                    [
                        wp.array(
                            np.einsum("qa,fac->fqc", weights, corners).reshape(-1, 3),
                            dtype=wp.vec3,
                            device=model.device,
                        ),
                        wp.array(covers, dtype=int, device=model.device),
                        wp.array(poses, dtype=wp.transform, device=model.device),
                        model.shape_type,
                        model.shape_scale,
                        model.shape_source_ptr,
                        out,
                    ],
                    device=model.device,
                )
                clearance = out.numpy().reshape(-1, 3)
            bare = faces[(clearance > radius + EXPOSED_EDGE_SHARE * edges[:, None]).all(axis=1)]
            if bare.size:
                warnings.warn(
                    f"tet_attachment: {bare.size} surface face(s) of tet {int(bonds.tets[g])} have three bonded vertices "
                    f"and lie outside the shapes of their link (first faces {bare[:5].tolist()}); they get no contact, "
                    "so objects pass through them there. Bond fewer vertices or give the link a shape behind them",
                    RuntimeWarning,
                    stacklevel=2,
                )


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        vectors, vectors2d, scalars2d = wp.array[vector], wp.array2d[vector], wp.array2d[dtype]
        samples, support = _batch_types(dtype)
        wp.overload(
            _append_attached_columns,
            {
                "samples": samples,
                "support": support,
                "geometry": _geometry_type(dtype),
                "levers": vectors,
                "jt": vectors2d,
                "jw": vectors2d,
                "normal": vectors,
                "tangent": vectors,
                "weights": scalars2d,
                "local_r": vectors,
                "response": _response_type(dtype),
                "candidates": _pool_types(dtype)[0],
            },
        )


_declare_overloads()
