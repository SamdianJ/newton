# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""What the surface of a tet body feels: its shape contact at the surface samples, read after a step.

The solver evaluates tet contact at three points of every surface triangle and keeps the loaded contacts of the
published step in its contact pool, in the order of the samples. This module gathers them per point without changing
any solver array: the reader exists only once a field has been asked for, and a second reading of the same state gives
the same bits, because every sum runs in the order of the samples.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from . import state_checks
from .contact import WEIGHTED_POLICIES, _geometry_type, _penalty64
from .contact_batch import _batch_types
from .contact_pool import _pool_types

wp.set_module_options({"enable_backward": False})

NO_CONTACT, STICK, SLIP = 0, 1, 2
_BLOCK = 64


@dataclass(slots=True)
class MonolithicSurfaceField:
    """Shape contact on the surface of one tet body, at three points of every surface triangle.

    Everything is given in the frame of the link the body is bonded to (its ``Model`` body frame, not the center of
    mass), or in the world for a body that is not bonded. Arrays are Warp arrays on the solver's device in its
    precision; sample ``3 * f + k`` lies in triangle ``triangles[f]``, nearest its corner ``k``. Tractions act on the tet
    body and are per deformed area, so the sum of ``area * (normal_traction + shear_traction)`` is ``force``. The pose of
    the link is that of ``state.body_q``, which is FP32 in both precisions: positions and displacements resolve about 1e-7
    of the distance to the origin of the world.

    Attributes:
        tet: Number of the tet body.
        body: Model body whose frame is used, -1 for the world.
        generation: Publication generation of the state that was read.
        converged: Whether the step that published the state met the convergence criterion; a stopped step's field is
            that of its last iterate.
        triangles: Model triangle of each face, shape ``(faces,)``. Faces whose three vertices are all bonded or
            prescribed are left out.
        position: Sample points [m].
        normal: Outward unit normals of the deformed surface.
        area: Deformed surface area of each sample [m^2].
        displacement: Motion of the sample points from their place in the Model [m]; for a bonded body relative to the
            link, so that rigid motion gives none.
        normal_traction: Contact force along the normals of the touched surfaces [Pa]; pressure is its length.
        shear_traction: Friction force [Pa].
        contact_state: 0 without contact, 1 where friction holds the point below its limit, 2 where friction is at its
            limit: the point slides at ``friction_velocity_scale`` or faster, or nothing holds it (no friction, or a
            point first touched in this step, since the limit is that of the normal force at the start of the step).
            Where several shapes touch one point, that of the largest force counts.
        force: Contact force on ``triangles`` [N], shape ``(1,)``. A face whose three vertices are prescribed can touch
            shapes, but its force is not in here.
        moment: Its moment about the origin of the frame [N m], shape ``(1,)``.
        bond_force: Force of a bonded body on its link [N], zero without a bond.
        bond_moment: Its moment about the origin of the frame [N m].
    """

    tet: int
    body: int
    generation: int
    converged: bool
    triangles: wp.array
    position: wp.array
    normal: wp.array
    area: wp.array
    displacement: wp.array
    normal_traction: wp.array
    shear_traction: wp.array
    contact_state: wp.array
    force: wp.array
    moment: wp.array
    bond_force: wp.array
    bond_moment: wp.array


@wp.kernel
def _count_differences(mine: wp.array[Any], theirs: wp.array[Any], differences: wp.array[int]):
    i = wp.tid()
    if not (mine[i] == theirs[i]):
        wp.atomic_max(differences, 0, 1)


@wp.kernel
def _generation_differs(mine: wp.array[wp.int64], theirs: wp.int64, differences: wp.array[int]):
    if mine[0] != theirs:
        wp.atomic_max(differences, 0, 1)


@wp.func
def _rotation_of(pose: wp.transform, like: Any):
    """The rotation of an FP32 pose in the precision of ``like``."""
    q = wp.transform_get_rotation(pose)
    return wp.quat_to_matrix(
        wp.normalize(wp.quaternion(type(like[0])(q[0]), type(like[0])(q[1]), type(like[0])(q[2]), type(like[0])(q[3])))
    )


@wp.func
def _origin_of(pose: wp.transform, like: Any):
    p = wp.transform_get_translation(pose)
    return type(like)(type(like[0])(p[0]), type(like[0])(p[1]), type(like[0])(p[2]))


@wp.func
def _frame(poses: wp.array[wp.transform], body: int):
    if body < 0:
        return wp.transform_identity()
    return poses[body]


@wp.func
def _first_record(identities: wp.array[wp.uint64], count: int, identity: wp.uint64):
    low, high = int(0), int(count)
    while low < high:
        middle = low + (high - low) // 2
        if identities[middle] < identity:
            low = middle + 1
        else:
            high = middle
    return low


@wp.func
def _gap_gradient(records: Any, contact: int, row: int, like: Any):
    """Gradient of a contact's gap by the coordinates of a free vertex of its face, whose first row is ``row``: that by
    the sample point times the vertex's share of the point."""
    begin = records.support_offsets[contact]
    size = records.support_offsets[contact + 1] - begin
    first = records.factor_offsets[3 * contact]
    gradient = type(like)(like[0] - like[0])
    for j in range(size - 2):
        if records.r_rows[begin + j] == row:
            for axis in range(3):
                gradient[axis] = records.factor_values[first + j + axis]
    return gradient


@wp.func
def _friction_state(energy: Any, limit: Any, falloff: Any):
    """Whether a contact's friction is below its ``limit`` [N] (``STICK``) or at it (``SLIP``), from its energy.

    The energy grows with the slip of the step and is two thirds of ``limit * falloff`` at the slip ``falloff``, from
    which on the force is the limit. The force itself is no measure: a small one is lost beside the normal force."""
    if type(energy)(3.0) * energy < type(energy)(2.0) * falloff * limit:
        return STICK
    return SLIP


@wp.kernel
def _read_samples(
    corners: wp.array2d[int],
    rest: wp.array2d[Any],
    rows: wp.array[int],
    nodes: wp.array[int],
    span_offsets: wp.array[int],
    spans: wp.array[wp.vec2i],
    x: wp.array[Any],
    poses: wp.array[wp.transform],
    body: int,
    records: Any,
    samples: Any,
    start: Any,
    weighted: bool,
    legacy_count: int,
    smoothing: Any,
    falloff: wp.array[Any],
    position: wp.array[Any],
    normal: wp.array[Any],
    area: wp.array[Any],
    displacement: wp.array[Any],
    normal_traction: wp.array[Any],
    shear_traction: wp.array[Any],
    contact_state: wp.array[int],
):
    i = wp.tid()
    face, slot = i // 3, i % 3
    a, b, c = x[corners[face, 0]], x[corners[face, 1]], x[corners[face, 2]]
    point, place = type(a)(a[0] - a[0]), type(a)(a[0] - a[0])
    for node in range(3):
        share = type(a[0])(1.0) / type(a[0])(6.0)
        if node == slot:
            share = type(a[0])(2.0) / type(a[0])(3.0)
        point += share * x[corners[face, node]]
        place += share * rest[face, node]
    pose = _frame(poses, body)
    turn = wp.transpose(_rotation_of(pose, a))
    local = turn * (point - _origin_of(pose, a))
    cross = wp.cross(b - a, c - a)
    size = wp.length(cross) / type(a[0])(6.0)
    position[i] = local
    displacement[i] = local - place
    normal[i] = turn * wp.normalize(cross)
    area[i] = size
    pressing, friction = type(a)(a[0] - a[0]), type(a)(a[0] - a[0])
    largest = a[0] - a[0]
    found = int(0)
    row = rows[corners[face, nodes[face]]]
    for j in range(span_offsets[i], span_offsets[i + 1]):
        contact = _first_record(records.identities, records.count[0], wp.uint64(spans[j][0]))
        while contact < records.count[0] and records.identities[contact] < wp.uint64(spans[j][1]):
            identity = int(records.identities[contact])
            # The pair's first end is the sampled surface.
            force = type(a)(records.pairs[contact, 0, 0], records.pairs[contact, 0, 1], records.pairs[contact, 0, 2])
            amount = wp.length(force)
            if amount > a[0] - a[0]:
                gradient = _gap_gradient(records, contact, row, a)
                n = wp.normalize(gradient)
                along = records.gap_and_force[contact, 1] * n
                pressing += along
                friction += force - along
                if amount > largest:
                    largest = amount
                    # The friction limit of a step has the normal load of its start, as in the contact law.
                    k = samples.stiffness[identity] * samples.area[identity]
                    if identity < legacy_count:
                        k /= type(k)(3.0)
                    _energy, limit, _curvature = _penalty64(
                        start.distance[identity] - samples.gaps[identity], samples.mu[identity] * k, smoothing
                    )
                    if weighted:
                        share = type(k)(1.0) / type(k)(6.0)
                        if nodes[face] == slot:
                            share = type(k)(2.0) / type(k)(3.0)
                        limit *= start.orientation[identity] * wp.length(gradient) / share
                    found = _friction_state(records.e_values[4 * contact + 1], limit, falloff[0])
            contact += 1
    normal_traction[i] = turn * pressing / size
    shear_traction[i] = turn * friction / size
    contact_state[i] = found


@wp.kernel
def _sum_blocks(
    position: wp.array[Any],
    area: wp.array[Any],
    normal_traction: wp.array[Any],
    shear_traction: wp.array[Any],
    sums: wp.array2d[Any],
):
    block = wp.tid()
    p = position[0]
    force, moment = type(p)(p[0] - p[0]), type(p)(p[0] - p[0])
    for i in range(_BLOCK * block, wp.min(_BLOCK * (block + 1), position.shape[0])):
        part = area[i] * (normal_traction[i] + shear_traction[i])
        force += part
        moment += wp.cross(position[i], part)
    sums[block, 0] = force
    sums[block, 1] = moment


@wp.kernel
def _sum_all(sums: wp.array2d[Any], force: wp.array[Any], moment: wp.array[Any]):
    p = sums[0, 0]
    total, turning = type(p)(p[0] - p[0]), type(p)(p[0] - p[0])
    for block in range(sums.shape[0]):
        total += sums[block, 0]
        turning += sums[block, 1]
    force[0] = total
    moment[0] = turning


@wp.kernel
def _bond_wrench(
    wrenches: wp.array[Any],
    group: int,
    poses: wp.array[wp.transform],
    body: int,
    com: wp.array[wp.vec3],
    force: wp.array[Any],
    moment: wp.array[Any],
):
    wrench = wrenches[group]
    like = force[0]
    pull = type(like)(wrench[0], wrench[1], wrench[2])
    twist = type(like)(wrench[3], wrench[4], wrench[5])
    turn = wp.transpose(_rotation_of(poses[body], like))
    center = com[body]
    arm = type(like)(type(like[0])(center[0]), type(like[0])(center[1]), type(like[0])(center[2]))
    force[0] = turn * pull
    moment[0] = turn * twist + wp.cross(arm, force[0])


class SurfaceReader:
    """The surface samples of one tet body and where their contacts are found in the solver's records."""

    def __init__(self, solver, tet):
        self.solver, self.tet = solver, tet
        contact, model = solver._contact, solver.model
        self.device, self.dtype = model.device, solver._dtype
        self.vector = wp.vec3d if self.dtype == wp.float64 else wp.vec3
        samples = contact._batch.all_samples
        source, target_face, slot = (getattr(samples, n).numpy() for n in ("sources", "faces", "slots"))
        triangles = contact.triangles.numpy().reshape(-1, 3)
        owner = np.asarray(solver._actors.face_tet, dtype=np.int64)
        rows = contact._batch.support.particles.numpy()
        free = rows[triangles] >= 0
        mine = (owner == tet) & free.any(axis=1)
        identities = np.flatnonzero((source == -1) & mine[np.where(source == -1, target_face, 0)])
        if not identities.size:
            raise ValueError(f"No shape can touch the surface of tet {tet}: its field is empty")
        keys = 3 * target_face[identities].astype(np.int64) + slot[identities] % 3
        order = np.lexsort((identities, keys))
        identities, keys = identities[order], keys[order]
        # Runs of consecutive samples of one point: static targets and moving ones have samples of their own.
        starts = np.flatnonzero(np.r_[True, (np.diff(keys) != 0) | (np.diff(identities) != 1)])
        sizes = np.diff(np.r_[starts, len(keys)])
        unique, runs = np.unique(keys[starts], return_counts=True)
        # A face has its three points or none.
        self.faces = unique[::3] // 3
        if not np.array_equal(unique, (3 * self.faces[:, None] + np.arange(3)).ravel()):
            raise RuntimeError("A surface triangle has contact samples at some of its points only")
        corners = triangles[self.faces]
        self.group, self.body = -1, -1
        place = model.particle_q.numpy().astype(np.float64)
        if solver._attachment is not None and tet in solver._attachment.bonds.tets:
            bonds = solver._attachment.bonds
            self.group = int(np.flatnonzero(bonds.tets == tet)[0])
            self.body = int(bonds.bodies[self.group])
            ids, offsets = solver._attachment.member_ids, solver._attachment.member_offsets
            place[ids] = (
                offsets + model.body_com.numpy().astype(np.float64)[bonds.bodies[solver._attachment.member_groups]]
            )
        array = lambda values, dtype: wp.array(values, dtype=dtype, device=self.device)  # noqa: E731
        self.triangles = array(self.faces.astype(np.int32), int)
        self.corners, self.rest = array(corners.astype(np.int32), int), array(place[corners], self.vector)
        self.nodes = array(free[self.faces].argmax(axis=1).astype(np.int32), int)
        self.span_offsets = array(np.r_[0, np.cumsum(runs)].astype(np.int32), int)
        first = identities[starts]
        self.spans = array(np.stack((first, first + sizes), axis=1).astype(np.int32), wp.vec2i)
        self.sums = wp.zeros((-(-len(unique) // _BLOCK), 2), dtype=self.vector, device=self.device)

    def allocate(self):
        """A field of zeros for this body."""
        n = 3 * len(self.faces)
        vectors = lambda size=n: wp.zeros(size, dtype=self.vector, device=self.device)  # noqa: E731
        return MonolithicSurfaceField(
            tet=self.tet,
            body=self.body,
            generation=0,
            converged=False,
            triangles=self.triangles,
            position=vectors(),
            normal=vectors(),
            area=wp.zeros(n, dtype=self.dtype, device=self.device),
            displacement=vectors(),
            normal_traction=vectors(),
            shear_traction=vectors(),
            contact_state=wp.zeros(n, dtype=int, device=self.device),
            force=vectors(1),
            moment=vectors(1),
            bond_force=vectors(1),
            bond_moment=vectors(1),
        )

    def read(self, state, field):
        solver, device = self.solver, self.device
        batch, history = solver._contact._batch, getattr(state, solver._states.namespace)
        n = field.position.shape[0]
        wp.launch(
            _read_samples,
            n,
            [
                self.corners,
                self.rest,
                batch.support.particles,
                self.nodes,
                self.span_offsets,
                self.spans,
                state.particle_q,
                state.body_q,
                self.body,
                batch.pool.records,
                batch.all_samples,
                batch.start,
                solver._contact._alignment_policy in WEIGHTED_POLICIES,
                solver._contact.legacy_count,
                self.dtype(solver._contact.parameters[3]),
                batch._falloff,
                field.position,
                field.normal,
                field.area,
                field.displacement,
                field.normal_traction,
                field.shear_traction,
                field.contact_state,
            ],
            device=device,
        )
        wp.launch(
            _sum_blocks,
            self.sums.shape[0],
            [field.position, field.area, field.normal_traction, field.shear_traction, self.sums],
            device=device,
        )
        wp.launch(_sum_all, 1, [self.sums, field.force, field.moment], device=device)
        if self.group >= 0:
            wp.launch(
                _bond_wrench,
                1,
                [
                    history.attachment_wrench,
                    self.group,
                    state.body_q,
                    self.body,
                    solver.model.body_com,
                    field.bond_force,
                    field.bond_moment,
                ],
                device=device,
            )
        stats = solver.last_stats
        field.generation, field.converged = int(stats.step_generation), bool(stats.converged)
        return field


COORDINATES = ("joint_q", "particle_q", "body_q", "rigid_com", "rigid_rotation")


def require_published(solver, state):
    """Raise unless ``state`` holds what the solver's last step published; one read from the device."""
    namespace, stats, accepted = solver._states.namespace, solver.last_stats, solver._accepted
    if getattr(state, namespace, None) is None:
        raise ValueError(f"state has no {namespace} history; it was not created by this solver")
    if accepted is None or stats.status == solver.Status.NOT_RUN:
        raise ValueError("No step has published a state yet")
    if stats.rolled_back:
        raise ValueError("The last step was rolled back; it has no contact to read")
    differences = wp.zeros(1, dtype=int, device=solver.model.device)
    history, known = getattr(state, namespace), getattr(accepted, namespace)
    wp.launch(
        _generation_differs,
        1,
        [history.force_generation, stats.step_generation, differences],
        device=differences.device,
    )
    for name in COORDINATES:
        mine, theirs = (getattr(owner, name, None) for owner in (state, accepted))
        if theirs is None:
            mine, theirs = getattr(history, name, None), getattr(known, name, None)
        if theirs is None or not theirs.size:
            continue
        if mine is None or (mine.shape, mine.dtype, mine.device) != (theirs.shape, theirs.dtype, theirs.device):
            raise ValueError(f"The state's {name} does not match this solver")
        mine, theirs = state_checks.scalar_view(mine), state_checks.scalar_view(theirs)
        wp.launch(_count_differences, theirs.size, [mine, theirs, differences], device=differences.device)
    if differences.numpy()[0]:
        raise ValueError(
            "The state is not the one the solver's last step published; read a field before the next step, and before "
            "changing the state"
        )


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, wrench in (
        (wp.float32, wp.vec3f, wp.spatial_vectorf),
        (wp.float64, wp.vec3d, wp.spatial_vectord),
    ):
        scalars, vectors, vectors2d = wp.array[dtype], wp.array[vector], wp.array2d[vector]
        wp.overload(_count_differences, {"mine": scalars, "theirs": scalars})
        fields = ("position", "normal", "displacement", "normal_traction", "shear_traction")
        wp.overload(
            _read_samples,
            {
                "rest": vectors2d,
                "x": vectors,
                "records": _pool_types(dtype)[1],
                "samples": _batch_types(dtype)[0],
                "start": _geometry_type(dtype),
                "smoothing": dtype,
                "falloff": scalars,
                "area": scalars,
                **dict.fromkeys(fields, vectors),
            },
        )
        wp.overload(
            _sum_blocks,
            {
                "position": vectors,
                "area": scalars,
                "normal_traction": vectors,
                "shear_traction": vectors,
                "sums": vectors2d,
            },
        )
        wp.overload(_sum_all, {"sums": vectors2d, "force": vectors, "moment": vectors})
        wp.overload(_bond_wrench, {"wrenches": wp.array[wrench], "force": vectors, "moment": vectors})


_declare_overloads()
