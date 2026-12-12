# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native-precision kinematics for the Monolithic articulation incremental objective."""

import hashlib
import itertools
import json
import struct
from typing import Any

import numpy as np
import warp as wp

from ...geometry import ShapeFlags
from ...sim import BodyFlags, JointType
from ...sim.articulation import transform_2d_rotational_axes
from . import ball, state_checks
from .actors import _joint_motion_types, articulation_view
from .convergence import abs3, axial_absolute
from .joint_parameters import _validate_joint_coordinate_layout
from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})

# Model axes and initial coordinates are authored in FP32.
D6_AXIS_TOL = float(8 * np.finfo(np.float32).eps)


@wp.kernel
def _initialize_d6_basis(
    starts: wp.array[int],
    dof_map: wp.array[int],
    authored: wp.array[wp.vec3],
    axes: wp.array[Any],
):
    # Newton forms its two-angle basis on the Model device in FP32. For oblique axes,
    # a different matrix-to-quaternion branch can select a different rotation.
    i = starts[wp.tid()]
    a, b = transform_2d_rotational_axes(authored[dof_map[i]], authored[dof_map[i + 1]], 0.0)
    u = wp.normalize(type(axes[0])(a))
    v = type(axes[0])(b)
    axes[i] = u
    axes[i + 1] = wp.normalize(v - wp.dot(u, v) * u)


@wp.kernel
def _forward(
    tree_joints: wp.array[int],
    types: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    starts: wp.array[int],
    angular_start: wp.array[int],
    axes: wp.array[Any],
    xp: wp.array[Any],
    xc: wp.array[Any],
    local_com: wp.array[Any],
    q: wp.array[Any],
    rotation_w: wp.array[int],
    poses: wp.array[Any],
    rotations: wp.array[Any],
    com: wp.array[Any],
    world_axes: wp.array[Any],
    pivots: wp.array[Any],
    joint_rotations: wp.array[Any],
    joint_translations: wp.array[Any],
    tree_floating: wp.array[int],
    root_com: wp.array[Any],
    root_rotation: wp.array[Any],
):
    # Each thread owns one tree, in parent-before-child order.
    tree = wp.tid()
    for j in range(tree_joints[tree], tree_joints[tree + 1]):
        if types[j] == JointType.FREE and parents[j] < 0:
            # A floating root: its native COM and rotation are state, not coordinates.
            f = tree_floating[tree]
            rotation = root_rotation[f]
            root = children[j]
            pose = type(xp[0])(root_com[f] - wp.quat_rotate(rotation, local_com[root]), rotation)
            pivots[j] = root_com[f]
            joint_rotations[j] = wp.quat_to_matrix(rotation)
            joint_translations[j] = root_com[f]
            poses[root] = pose
            rotations[root] = wp.quat_to_matrix(rotation)
            com[root] = root_com[f]
            continue
        parent = type(xp[0])(type(axes[0])(0.0), wp.quat_identity(dtype=q.dtype))
        if parents[j] >= 0:
            parent = poses[parents[j]]
        joint_frame = parent * xp[j]
        motion = type(xp[0])(type(axes[0])(0.0), wp.quat_identity(dtype=q.dtype))
        pivots[j] = wp.transform_get_translation(joint_frame)
        if types[j] == JointType.FREE:
            s = starts[j]
            motion = type(xp[0])(ball.triplet(q, s), wp.normalize(ball.packed_rotation(q, s + 3, rotation_w[j])))
        elif types[j] == JointType.BALL:
            motion = type(xp[0])(type(axes[0])(0.0), wp.normalize(ball.packed_rotation(q, starts[j], rotation_w[j])))
        elif types[j] == JointType.D6:
            slide = type(axes[0])(0.0)
            relative = wp.quat_identity(dtype=q.dtype)
            for i in range(starts[j], angular_start[j]):
                slide += axes[i] * q[i]
                world_axes[i] = wp.transform_vector(joint_frame, axes[i])
            for i in range(angular_start[j], starts[j + 1]):
                world_axes[i] = wp.transform_vector(joint_frame, wp.quat_rotate(relative, axes[i]))
                relative = relative * wp.quat_from_axis_angle(axes[i], q[i])
            motion = type(xp[0])(slide, relative)
            pivots[j] = wp.transform_point(joint_frame, slide)
        elif types[j] != JointType.FIXED:
            i = starts[j]
            axis = axes[i]
            world_axes[i] = wp.transform_vector(joint_frame, axis)
            if types[j] == JointType.REVOLUTE:
                motion = type(xp[0])(type(axes[0])(0.0), wp.quat_from_axis_angle(axis, q[i]))
            else:
                motion = type(xp[0])(axis * q[i], wp.quat_identity(dtype=q.dtype))
        joint_rotations[j] = wp.quat_to_matrix(wp.transform_get_rotation(motion))
        joint_translations[j] = wp.transform_get_translation(motion)
        child = children[j]
        pose = joint_frame * motion * wp.transform_inverse(xc[j])
        # Maintain a proper rotation through long fixed/revolute chains.
        pose = type(xp[0])(wp.transform_get_translation(pose), wp.normalize(wp.transform_get_rotation(pose)))
        poses[child] = pose
        rotations[child] = wp.quat_to_matrix(wp.transform_get_rotation(pose))
        com[child] = wp.transform_point(pose, local_com[child])
        if types[j] == JointType.FREE:
            pivots[j] = com[child]


@wp.func
def _rotation_step(q: Any):
    """Return ``R(q) - I`` of a unit quaternion near identity without cancellation."""
    v = type(q[0])(2.0) * wp.skew(wp.vector(q[0], q[1], q[2]))
    return q[3] * v + type(q[0])(0.5) * (v * v)


@wp.kernel
def _internal_free_translation(
    joints: wp.array[int],
    starts: wp.array[int],
    children: wp.array[int],
    xc: wp.array[Any],
    local_com: wp.array[Any],
    w: wp.array[int],
    coords: wp.array[int],
    qn: wp.array[Any],
    step: wp.array[Any],
    output: wp.array[Any],
    recover: bool,
):
    j = joints[wp.tid()]
    s = starts[j]
    rn = wp.normalize(ball.packed_rotation(qn, s + 3, w[j]))
    lever = wp.quat_rotate(rn, wp.transform_point(wp.transform_inverse(xc[j]), local_com[children[j]]))
    # Convert between relative anchor translation and relative COM displacement.
    turn = _rotation_step(ball.exp_rotation(ball.triplet(step, s + 3))) * lever
    for i in range(3):
        if recover:
            step[s + i] = step[s + i] + turn[i]
        else:
            output[coords[s + i]] = qn[s + i] + (step[s + i] - turn[i])


@wp.func
def _axis_rotation_step(axis: Any, angle: Any):
    """Return ``Rot(axis, angle) - I`` without cancellation for small angles."""
    k = wp.skew(axis)
    half = wp.sin(angle * type(angle)(0.5))
    return wp.sin(angle) * k + type(angle)(2.0) * half * half * (k * k)


@wp.kernel
def _forward_step(
    tree_joints: wp.array[int],
    types: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    starts: wp.array[int],
    axes: wp.array[Any],
    xp: wp.array[Any],
    xc: wp.array[Any],
    local_com: wp.array[Any],
    q: wp.array[Any],
    step: wp.array[Any],
    rn: wp.array[Any],
    axes_n: wp.array[Any],
    angular_start: wp.array[int],
    rotation_steps: wp.array[Any],
    translation_steps: wp.array[Any],
    com_steps: wp.array[Any],
    joint_rotation_steps: wp.array[Any],
    joint_translation_steps: wp.array[Any],
    tree_floating: wp.array[int],
    root_steps: wp.array[Any],
    root_rotation_steps: wp.array[Any],
):
    # Advance every link from its step-start pose by the joint increments, in
    # parent-before-child order: R = (I + E) R_n and t = t_n + d. Each update is
    # a sum of increment-size terms, so it keeps the increment's precision.
    zero = type(axes[0])(0.0)
    tree = wp.tid()
    for j in range(tree_joints[tree], tree_joints[tree + 1]):
        if types[j] == JointType.FREE and parents[j] < 0:
            # A floating root moves by its exact COM step and left rotation step.
            f = tree_floating[tree]
            root = children[j]
            e = _rotation_step(root_rotation_steps[f])
            rotation_steps[root] = e
            translation_steps[root] = root_steps[f] - e * (rn[root] * local_com[root])
            com_steps[root] = root_steps[f]
            joint_rotation_steps[j] = e
            joint_translation_steps[j] = root_steps[f]
            continue
        parent_e = wp.matrix(dtype=type(step[0]), shape=(3, 3))
        parent_d = zero
        parent_rn = wp.identity(n=3, dtype=type(step[0]))
        if parents[j] >= 0:
            parent_e = rotation_steps[parents[j]]
            parent_d = translation_steps[parents[j]]
            parent_rn = rn[parents[j]]
        world = wp.matrix(dtype=type(step[0]), shape=(3, 3))
        local = wp.matrix(dtype=type(step[0]), shape=(3, 3))
        slide = type(axes[0])(0.0)
        linear = type(axes[0])(0.0)
        if types[j] == JointType.FREE:
            # u = t + R * X_c^-1 * com_child is the relative COM in the parent anchor.
            # Propagate its additive step directly, including transport by the moving parent.
            s = starts[j]
            child = children[j]
            anchor = parent_rn * wp.quat_to_matrix(wp.transform_get_rotation(xp[j]))
            local = _rotation_step(ball.exp_rotation(ball.triplet(step, s + 3)))
            world = anchor * local * wp.transpose(anchor)
            e = parent_e + world + parent_e * world
            lever = rn[child] * (local_com[child] - wp.transform_get_translation(xc[j]))
            u_world = anchor * ball.triplet(q, s) + lever + world * lever
            slide = ball.triplet(step, s)
            dc = parent_d + parent_e * (parent_rn * wp.transform_get_translation(xp[j]) + u_world) + anchor * slide
            rotation_steps[child] = e
            com_steps[child] = dc
            translation_steps[child] = dc - e * (rn[child] * local_com[child])
            joint_rotation_steps[j] = local
            joint_translation_steps[j] = slide
            continue
        if types[j] == JointType.BALL:
            local = _rotation_step(ball.exp_rotation(ball.triplet(step, starts[j])))
            anchor = parent_rn * wp.quat_to_matrix(wp.transform_get_rotation(xp[j]))
            world = anchor * local * wp.transpose(anchor)
        elif types[j] == JointType.D6:
            for i in range(starts[j], angular_start[j]):
                slide += axes[i] * step[i]
                linear += parent_e * (axes_n[i] * q[i]) + axes_n[i] * step[i]
            # R(q+d) R(q)^T is the ordered product about the transported start axes.
            # Compose R-I directly so sub-ulp coordinate increments retain their precision.
            for i in range(angular_start[j], starts[j + 1]):
                turn = _axis_rotation_step(axes_n[i], step[i])
                world = world + turn + world * turn
            anchor = parent_rn * wp.quat_to_matrix(wp.transform_get_rotation(xp[j]))
            local = wp.transpose(anchor) * world * anchor
        elif types[j] != JointType.FIXED:
            i = starts[j]
            if types[j] == JointType.REVOLUTE:
                world = _axis_rotation_step(axes_n[i], step[i])
                local = _axis_rotation_step(axes[i], step[i])
            else:
                slide = axes[i] * step[i]
                linear = parent_e * (axes_n[i] * q[i]) + axes_n[i] * step[i]
        child = children[j]
        e = parent_e + world + parent_e * world
        d = parent_d + parent_e * (parent_rn * wp.transform_get_translation(xp[j])) + linear
        d -= e * (rn[child] * wp.transform_get_translation(xc[j]))
        rotation_steps[child] = e
        translation_steps[child] = d
        com_steps[child] = d + e * (rn[child] * local_com[child])
        joint_rotation_steps[j] = local
        joint_translation_steps[j] = slide


@wp.kernel
def _jacobians(
    ancestors: wp.array[int],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    body_dof_counts: wp.array[int],
    dof_joint: wp.array[int],
    parents: wp.array[int],
    xp: wp.array[Any],
    rotations: wp.array[Any],
    types: wp.array[int],
    starts: wp.array[int],
    angular_start: wp.array[int],
    axes: wp.array[Any],
    pivots: wp.array[Any],
    com: wp.array[Any],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
):
    body, local = wp.tid()
    if local >= body_dof_counts[body]:
        return
    dof = body_dof_starts[body] + local
    entry = jac_offsets[body] + local
    translation = type(com[0])(0.0)
    angular = type(com[0])(0.0)
    if ancestors[entry] != 0:
        joint = dof_joint[dof]
        if types[joint] == JointType.FREE:
            # The pivot is the child COM. Internal FREE axes move with the parent anchor.
            k = dof - starts[joint]
            unit = type(com[0])(0.0)
            unit[k % 3] = type(unit[0])(1.0)
            if parents[joint] >= 0:
                unit = rotations[parents[joint]] * wp.transform_vector(xp[joint], unit)
            if k < 3:
                translation = unit
            else:
                angular = unit
                translation = wp.cross(angular, com[body] - pivots[joint])
        elif types[joint] == JointType.BALL:
            unit = type(com[0])(0.0)
            unit[dof - starts[joint]] = type(unit[0])(1.0)
            angular = wp.transform_vector(xp[joint], unit)
            if parents[joint] >= 0:
                angular = rotations[parents[joint]] * angular
            translation = wp.cross(angular, com[body] - pivots[joint])
        elif dof >= angular_start[joint]:
            angular = axes[dof]
            translation = wp.cross(angular, com[body] - pivots[joint])
        else:
            translation = axes[dof]
    jt[entry / jt.shape[1], entry % jt.shape[1]] = translation
    jw[entry / jw.shape[1], entry % jw.shape[1]] = angular


@wp.func
def _packed_column(values: wp.array2d[Any], entry: int):
    """Read a scalar column of a packed tree-local rectangular block."""
    return values[entry / values.shape[1], entry % values.shape[1]]


@wp.kernel
def _recover_internal_free_rates(
    tree_joints: wp.array[int],
    types: wp.array[int],
    parents: wp.array[int],
    children: wp.array[int],
    starts: wp.array[int],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    link_v: wp.array[Any],
    link_w: wp.array[Any],
    rates: wp.array[Any],
    rate_map: wp.array[int],
    dof_map: wp.array[int],
    public_rates: wp.array[Any],
):
    # A chord of the relative COM in a rotating frame is not its endpoint velocity.
    # Recover the Newton twist using the same ancestor columns as the public FK.
    # Walk parent-first so nested FREE joints see already recovered ancestor rates.
    tree = wp.tid()
    for j in range(tree_joints[tree], tree_joints[tree + 1]):
        if types[j] == JointType.FREE and parents[j] >= 0:
            b, s = children[j], starts[j]
            offset = jac_offsets[b] - body_dof_starts[b]
            inherited_v, inherited_w = type(link_v[0])(0.0), type(link_w[0])(0.0)
            for i in range(body_dof_starts[b], s):
                rate = type(inherited_v[0])(rates[rate_map[i]])
                inherited_v += _packed_column(jt, offset + i) * rate
                inherited_w += _packed_column(jw, offset + i) * rate
            v, w = link_v[b] - inherited_v, link_w[b] - inherited_w
            for i in range(3):
                axis = _packed_column(jt, offset + s + i)
                linear, angular = wp.dot(axis, v), wp.dot(axis, w)
                rates[rate_map[s + i]] = linear
                rates[rate_map[s + i + 3]] = angular
                public_rates[dof_map[s + i]] = linear
                public_rates[dof_map[s + i + 3]] = angular


@wp.kernel
def _body_outputs(
    poses: wp.array[Any],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    body_dof_counts: wp.array[int],
    qd: wp.array[Any],
    body_map: wp.array[int],
    dof_map: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    b = wp.tid()
    linear, angular = type(jt[0, 0])(0.0), type(jt[0, 0])(0.0)
    for local in range(body_dof_counts[b]):
        i = body_dof_starts[b] + local
        rate = type(jt[0, 0][0])(qd[dof_map[i]])
        linear += _packed_column(jt, jac_offsets[b] + local) * rate
        angular += _packed_column(jw, jac_offsets[b] + local) * rate
    body_q[body_map[b]] = wp.transform(
        wp.vec3(wp.transform_get_translation(poses[b])), wp.quat(wp.transform_get_rotation(poses[b]))
    )
    body_qd[body_map[b]] = wp.spatial_vector(wp.vec3(linear), wp.vec3(angular))


@wp.kernel
def _gather_coordinates(source: wp.array[Any], mapping: wp.array[int], target: wp.array[Any]):
    i = wp.tid()
    # Floating-root DOFs have no scalar coordinate.
    target[i] = target.dtype(0.0)
    if mapping[i] >= 0:
        target[i] = target.dtype(source[mapping[i]])


@wp.kernel
def _root_world_rates(starts: wp.array[int], xp: wp.array[Any], qd: wp.array[Any]):
    # A FREE joint's rates are the COM velocity and angular velocity in its parent anchor frame.
    f = wp.tid()
    s = starts[f]
    rotation = wp.transform_get_rotation(xp[f])
    v = wp.quat_rotate(rotation, wp.vector(qd[s], qd[s + 1], qd[s + 2]))
    w = wp.quat_rotate(rotation, wp.vector(qd[s + 3], qd[s + 4], qd[s + 5]))
    for k in range(3):
        qd[s + k] = v[k]
        qd[s + 3 + k] = w[k]


def _configuration_digest(fields):
    digest = hashlib.sha256()
    for name, field in sorted(fields.items()):
        value = np.asarray(field)
        value = np.ascontiguousarray(value.astype(value.dtype.newbyteorder("<"), copy=False))
        metadata = json.dumps(
            {"schema_version": 1, "field_name": name, "shape": value.shape, "dtype": value.dtype.str},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        for part in (metadata, value.tobytes()):
            digest.update(struct.pack("<Q", len(part)))
            digest.update(part)
    return digest.digest()


@wp.kernel
def _inertia_entries(
    jt: wp.array[Any],
    jw: wp.array[Any],
    rotations: wp.array[Any],
    mass: wp.array[Any],
    inertia: wp.array[Any],
    armature: wp.array[Any],
    jac_offsets: wp.array[int],
    tree_bodies: wp.array[int],
    tree_dofs: wp.array[int],
    on_device: wp.array[int],
    work: wp.array2d[Any],
):
    """Lower-triangle entry (i, j) of a tree's effective inertia on its free DOFs, sum m t t^T + w (R I R^T) w^T +
    diag(armature), in the solver precision (trees checked on the device only)."""
    tree, i, j = wp.tid()
    d0 = tree_dofs[tree]
    n = tree_dofs[tree + 1] - d0
    if on_device[tree] == 0 or i >= n or j > i:
        return
    total = mass.dtype(0.0)
    for b in range(tree_bodies[tree], tree_bodies[tree + 1]):
        o = jac_offsets[b]
        rotation = rotations[b]
        # w_i^T R I R^T w_j in the body frame.
        wi = wp.transpose(rotation) * jw[o + i]
        wj = wp.transpose(rotation) * jw[o + j]
        total += mass[b] * wp.dot(jt[o + i], jt[o + j]) + wp.dot(wi, inertia[b] * wj)
    if i == j:
        total += armature[d0 + i]
    work[tree, i * n + j] = total


@wp.kernel
def _inertia_positive(
    work: wp.array2d[Any], tree_dofs: wp.array[int], on_device: wp.array[int], status: wp.array[int], index: int
):
    """Flag ``status[index]`` when a tree's effective inertia (``_inertia_entries``) is not positive definite: its
    Cholesky factorization in the solver precision meets a pivot that is not finite and positive."""
    tree = wp.tid()
    if on_device[tree] == 0:
        return
    n = tree_dofs[tree + 1] - tree_dofs[tree]
    for j in range(n):
        pivot = work[tree, j * n + j]
        for k in range(j):
            pivot -= work[tree, j * n + k] * work[tree, j * n + k]
        if not (wp.isfinite(pivot) and pivot > work.dtype(0.0)):
            status[index] = 1
            return
        root = wp.sqrt(pivot)
        work[tree, j * n + j] = root
        for i in range(j + 1, n):
            value = work[tree, i * n + j]
            for k in range(j):
                value -= work[tree, i * n + k] * work[tree, j * n + k]
            work[tree, i * n + j] = value / root


@wp.kernel
def _difference(a: wp.array[Any], b: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = a[i] - b[i]


@wp.kernel
def _gather_native(source: wp.array[Any], mapping: wp.array[int], target: wp.array[Any]):
    i = wp.tid()
    target[i] = target.dtype(source[mapping[i]])


class _TreeKinematics:
    """Own the immutable geometry and native scratch for one supported tree."""

    _fields = (
        "articulation_start",
        "articulation_end",
        "joint_type",
        "joint_parent",
        "joint_child",
        "joint_q_start",
        "joint_qd_start",
        "joint_dof_dim",
        "joint_enabled",
        "joint_axis",
        "joint_X_p",
        "joint_X_c",
        "body_com",
        "body_mass",
        "body_inertia",
        "body_flags",
        "body_world",
        "joint_armature",
        "joint_damping",
        "joint_target_mode",
        "joint_target_ke",
        "joint_target_kd",
        "joint_limit_lower",
        "joint_limit_upper",
        "joint_limit_ke",
        "joint_limit_kd",
        "joint_friction",
        "joint_effort_limit",
        "joint_velocity_limit",
        "joint_target_q_start",
        "shape_flags",
    )

    def __init__(self, model, *, actor=None, actors=None, extra_config=None, dtype=wp.float64, mimic=None):
        if actors is not None:
            if actor is not None:
                raise ValueError("Specify one mechanical view or a collection of trees")
            actors = tuple(actors)
            actor = articulation_view(actors)
        if dtype not in (wp.float64, wp.float32):
            raise ValueError("Articulation requires float64 or float32")
        self.dtype = dtype
        self.numpy_dtype = np.float64 if dtype == wp.float64 else np.float32
        self.vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        self.matrix = wp.mat33d if dtype == wp.float64 else wp.mat33
        self.transform = wp.transformd if dtype == wp.float64 else wp.transform
        self.quaternion = wp.quatd if dtype == wp.float64 else wp.quat
        coordinate_dofs = _validate_joint_coordinate_layout(model, actor)
        empty = actor is not None and not actor.joint_indices and not actor.body_indices and not actor.dof_indices
        if not empty and ((actor is None and model.articulation_count != 1) or not model.joint_dof_count):
            raise ValueError("Monolithic articulation requires one nonempty tree")
        if model.requires_grad or model.actuators:
            raise ValueError("Monolithic articulation does not support autograd or model actuators")
        if model.muscle_count:
            raise ValueError("Monolithic articulation does not support muscle forces")
        self.model, self.device = model, model.device
        self.counts = {
            name: getattr(model, name)
            for name in (
                "articulation_count",
                "particle_count",
                "tet_count",
                "joint_dof_count",
                "joint_coord_count",
                "joint_count",
                "body_count",
                "muscle_count",
                "constraint_mimic_count",
                "requires_grad",
            )
        }
        self.sources = {name: getattr(model, name) for name in self._fields}
        self._source_values = {name: array.numpy().copy() for name, array in self.sources.items()}
        v = dict(self._source_values)
        # Kernels consume motion types; checkpoint identity and mutation checks use the authored fields.
        v["joint_type"] = _joint_motion_types(v["joint_type"], v["joint_dof_dim"])
        if actor is None and (
            v["articulation_start"].tolist() != [0, model.joint_count]
            or v["articulation_end"].tolist() != [model.joint_count]
        ):
            raise ValueError("Unowned joints are unsupported")
        body_ids = list(range(model.body_count)) if actor is None else list(actor.body_indices)
        joint_ids = list(range(model.joint_count)) if actor is None else list(actor.joint_indices)
        dof_ids = list(range(model.joint_dof_count)) if actor is None else list(actor.dof_indices)
        if actor is not None:
            joint_fields = {
                "joint_type",
                "joint_parent",
                "joint_child",
                "joint_q_start",
                "joint_qd_start",
                "joint_dof_dim",
                "joint_enabled",
                "joint_X_p",
                "joint_X_c",
                "joint_target_q_start",
            }
            for name, value in v.items():
                if name.startswith("body_"):
                    v[name] = value[body_ids]
                elif name in joint_fields:
                    v[name] = value[joint_ids]
                elif name.startswith("joint_"):
                    v[name] = value[dof_ids]
            body_local = {body: i for i, body in enumerate(body_ids)}
            v["joint_parent"] = np.array([body_local[p] if p >= 0 else -1 for p in v["joint_parent"]], dtype=np.int32)
            v["joint_child"] = np.array([body_local[b] for b in v["joint_child"]], dtype=np.int32)
            widths = v["joint_dof_dim"].reshape(-1, 2).sum(axis=1)
            prefix = np.r_[0, np.cumsum(widths)].astype(np.int32)
            v["joint_q_start"] = v["joint_qd_start"] = prefix
        else:
            v["joint_q_start"] = v["joint_qd_start"]
        self.values = v
        self.joint_ids = joint_ids
        if not v["joint_enabled"].all() or (not empty and len(np.unique(v["body_world"])) != 1):
            raise ValueError("Monolithic requires enabled joints in one world")
        self.count, self.bodies, self.joints = len(dof_ids), len(body_ids), len(joint_ids)
        if not self.count and not empty:
            raise ValueError("Monolithic articulation requires one nonempty tree")
        sizes = (
            [(self.bodies, self.joints, self.count)]
            if actors is None and self.count
            else [(len(a.body_indices), len(a.joint_indices), a.dof_count) for a in (actors or ())]
        )
        self.projections = (
            {}
            if mimic is None
            else {
                i: mimic.projections[a.source_index]
                for i, a in enumerate(actors)
                if a.source_index in mimic.projections
            }
        )
        self.tree_count = len(sizes)
        tree_bodies = np.r_[0, np.cumsum([s[0] for s in sizes])].astype(np.int32)
        tree_joints = np.r_[0, np.cumsum([s[1] for s in sizes])].astype(np.int32)
        tree_dofs = np.r_[0, np.cumsum([s[2] for s in sizes])].astype(np.int32)
        body_dof_starts = np.repeat(tree_dofs[:-1], [s[0] for s in sizes]).astype(np.int32)
        body_dof_counts = np.repeat([s[2] for s in sizes], [s[0] for s in sizes]).astype(np.int32)
        self._tree_sizes = sizes
        self.max_dofs = max((s[2] for s in sizes), default=0)
        jac_offsets = np.r_[0, np.cumsum(body_dof_counts)].astype(np.int32)
        seen, roots = set(), 0
        ancestors = [np.zeros(count, dtype=np.int32) for count in body_dof_counts]
        dof_joint = np.zeros(self.count, dtype=np.int32)
        for j, (parent, child) in enumerate(zip(v["joint_parent"], v["joint_child"], strict=True)):
            if child < 0 or child >= self.bodies or child in seen or (parent != -1 and parent not in seen):
                raise ValueError("Monolithic requires a parent-before-child world-anchored tree")
            roots += int(parent == -1)
            seen.add(int(child))
            if parent >= 0:
                if body_dof_starts[parent] != body_dof_starts[child]:
                    raise ValueError("Mechanical parent must belong to the same articulation")
                ancestors[child][:] = ancestors[parent]
            if v["joint_type"][j] != JointType.FIXED:
                for dof in range(v["joint_q_start"][j], v["joint_q_start"][j + 1]):
                    ancestors[child][dof - body_dof_starts[child]] = 1
                    dof_joint[dof] = j
        if roots != self.tree_count or len(seen) != self.bodies:
            raise ValueError("Monolithic tree must own every body")
        if not np.isin(v["body_flags"], [int(BodyFlags.DYNAMIC), int(BodyFlags.KINEMATIC)]).all():
            raise ValueError(
                "Monolithic articulation requires dynamic or kinematic body flags; proxies are unsupported"
            )
        if np.any((v["body_flags"] == int(BodyFlags.KINEMATIC)) & np.array([a.any() for a in ancestors], dtype=bool)):
            raise ValueError("Monolithic articulation does not support kinematic bodies with movable ancestors")
        radial_joints = self._source_values["joint_type"][joint_ids] == JointType.DISTANCE
        radial_slots = v["joint_qd_start"][: self.joints][radial_joints]
        for name, value in v.items():
            finite = np.isfinite(value)
            if len(radial_slots) and name in ("joint_limit_lower", "joint_limit_upper"):
                # The distance constraint validates its own bounds, including
                # disabled sides. The articulation only integrates the FREE coordinates.
                finite[radial_slots] = True
            if not finite.all():
                raise ValueError(f"Nonfinite articulation configuration: {name}")
        inertia = v["body_inertia"].astype(self.numpy_dtype)
        second = (
            self.numpy_dtype(0.5)
            * np.trace(inertia, axis1=1, axis2=2)[:, None, None]
            * np.eye(3, dtype=self.numpy_dtype)
            - inertia
        )
        if (
            np.any(v["body_mass"] < 0)
            or not np.allclose(inertia, inertia.transpose(0, 2, 1), atol=0, rtol=1e-6)
            or np.any(np.linalg.eigvalsh(second) < 0)
        ):
            raise ValueError("Invalid physical mass or second moment")
        for name in ("joint_armature", "joint_damping"):
            if np.any(v[name] < 0):
                raise ValueError(f"Negative {name}")
        fields = dict(self._source_values)
        coord_ids = list(range(model.joint_coord_count)) if actor is None else list(actor.coord_indices)
        if self.tree_count > 1:
            # A single tree keeps its earlier identity, which frozen robot references
            # and checkpoints bind; several trees also identify their layout and order.
            fields.update(
                mechanical_bodies=np.asarray(body_ids, dtype=np.int32),
                mechanical_joints=np.asarray(joint_ids, dtype=np.int32),
                mechanical_coordinates=np.asarray(coord_ids, dtype=np.int32),
                mechanical_dofs=np.asarray(dof_ids, dtype=np.int32),
                mechanical_trees=np.asarray(sizes, dtype=np.int32).reshape(-1, 3),
            )
        # Floating roots: FREE joints with world parent, at most one per tree (ActorTable checks).
        root_joints = np.flatnonzero((v["joint_type"] == JointType.FREE) & (v["joint_parent"] == -1)).astype(np.int32)
        self.floating_count = len(root_joints)
        tree_floating = np.full(self.tree_count, -1, dtype=np.int32)
        for f, j in enumerate(root_joints):
            tree = int(np.searchsorted(tree_joints, j, side="right") - 1)
            if tree_joints[tree] != j or tree_floating[tree] >= 0:
                raise ValueError("A floating root must be the first joint of its tree")
            tree_floating[tree] = f
        if self.floating_count:
            fields["floating_roots"] = np.asarray(joint_ids, dtype=np.int32)[root_joints]
        fields.update({} if extra_config is None else extra_config)
        if dtype == wp.float32:
            fields["native_precision"] = np.array([32], dtype=np.int32)
        self.digest = _configuration_digest(fields)

        def array(data, dtype):
            return wp.array(data, dtype=dtype, device=self.device)

        self.body_map = array(body_ids, int)
        self.dof_map = array(dof_ids, int)
        self.types = array(v["joint_type"], int)
        self.parents = array(v["joint_parent"], int)
        self.children = array(v["joint_child"], int)
        self.starts = array(v["joint_q_start"], int)
        dims = v["joint_dof_dim"].reshape(-1, 2)
        angular_start = v["joint_qd_start"][:-1] + dims[:, 0]
        self.angular_start = array(angular_start, int)
        self.angular_rows = np.arange(self.count) >= angular_start[dof_joint]
        self.d6_indices = np.flatnonzero(v["joint_type"] == JointType.D6)
        self.d6_joints = array(self.d6_indices, int)
        self.three_angle_starts = angular_start[self.d6_indices[dims[self.d6_indices, 1] == 3]]
        self.dof_joint = array(dof_joint, int)
        self.ancestors = array(np.concatenate(ancestors) if ancestors else np.empty(0, dtype=np.int32), int)
        self.tree_joints = array(tree_joints, int)
        self.jac_offsets = array(jac_offsets, int)
        self.body_dof_starts = array(body_dof_starts, int)
        self.body_dof_counts = array(body_dof_counts, int)
        self.dof_body_starts = array(np.repeat(tree_bodies[:-1], [s[2] for s in sizes]), int)
        self.dof_body_ends = array(np.repeat(tree_bodies[1:], [s[2] for s in sizes]), int)
        self.matrix_rows = array(
            [i for start, end in itertools.pairwise(tree_dofs) for i in range(start, end) for _ in range(start, end)],
            int,
        )
        self.matrix_columns = array(
            [j for start, end in itertools.pairwise(tree_dofs) for _ in range(start, end) for j in range(start, end)],
            int,
        )
        axes = v["joint_axis"].astype(self.numpy_dtype)
        free_joints = v["joint_type"] == JointType.FREE
        axes[free_joints[dof_joint]] = np.tile(
            np.eye(3, dtype=self.numpy_dtype), (2 * np.count_nonzero(free_joints), 1)
        )
        norms = np.linalg.norm(axes, axis=1)
        if np.any(abs(norms - 1) > 1e-5):
            raise ValueError("Joint axes must be unit directions")
        axes = axes / norms[:, None]
        for j in self.d6_indices:
            start, split, end = v["joint_qd_start"][j], angular_start[j], v["joint_qd_start"][j + 1]
            for group in (axes[start:split], axes[split:end]):
                if len(group) > 1 and np.linalg.matrix_rank(group, tol=D6_AXIS_TOL) < len(group):
                    raise ValueError(
                        f"D6 joint {model.joint_label[joint_ids[j]]!r} requires independent axes within each group"
                    )
        self.axes = array(axes, self.vector)
        two_angle_starts = angular_start[self.d6_indices[dims[self.d6_indices, 1] == 2]]
        if len(two_angle_starts):
            wp.launch(
                _initialize_d6_basis,
                len(two_angle_starts),
                [array(two_angle_starts, int), self.dof_map, model.joint_axis, self.axes],
                device=self.device,
            )
        for name in ("joint_X_p", "joint_X_c"):
            transforms = v[name].astype(self.numpy_dtype)
            norms = np.linalg.norm(transforms[:, 3:], axis=1)
            if np.any(abs(norms - 1) > 1e-5):
                raise ValueError("Static joint rotations must be unit quaternions")
            transforms[:, 3:] /= norms[:, None]
            setattr(self, "xp" if name == "joint_X_p" else "xc", array(transforms, self.transform))
        self.local_com = array(v["body_com"].astype(self.numpy_dtype), self.vector)
        self.mass = array(v["body_mass"].astype(self.numpy_dtype), self.dtype)
        self.second = array(second, self.matrix)
        self.poses = wp.zeros(self.bodies, dtype=self.transform, device=self.device)
        self.rotations = wp.zeros(self.bodies, dtype=self.matrix, device=self.device)
        self.com = wp.zeros(self.bodies, dtype=self.vector, device=self.device)
        self.world_axes = wp.zeros(self.count, dtype=self.vector, device=self.device)
        self.pivots = wp.zeros(self.joints, dtype=self.vector, device=self.device)
        self.joint_rotations = wp.zeros(self.joints, dtype=self.matrix, device=self.device)
        self.joint_translations = wp.zeros(self.joints, dtype=self.vector, device=self.device)
        # Link and joint motion increments from the step-start pose.
        self.rotation_steps = wp.zeros(self.bodies, dtype=self.matrix, device=self.device)
        self.translation_steps = wp.zeros(self.bodies, dtype=self.vector, device=self.device)
        self.com_steps = wp.zeros(self.bodies, dtype=self.vector, device=self.device)
        self.joint_rotation_steps = wp.zeros(self.joints, dtype=self.matrix, device=self.device)
        self.joint_translation_steps = wp.zeros(self.joints, dtype=self.vector, device=self.device)
        jac_shape = (self.bodies, self.count) if self.tree_count <= 1 else (int(jac_offsets[-1]), 1)
        self.jt = wp.zeros(jac_shape, dtype=self.vector, device=self.device)
        self.jw = wp.zeros_like(self.jt)
        # Keep tangent rows DOF-aligned. Store the fourth quaternion component after those rows.
        internal = free_joints & (v["joint_parent"] >= 0)
        self.internal_free = array(np.flatnonzero(internal), int)
        rotations = np.flatnonzero((v["joint_type"] == JointType.BALL) | internal)
        self.relative_rotation_count = len(rotations)
        self.position_count = self.count + self.relative_rotation_count
        offsets = 3 * internal[rotations].astype(np.int32)
        self.rotation_starts = v["joint_qd_start"][rotations] + offsets
        w_slots = np.arange(self.count, self.position_count, dtype=np.int32)
        rotation_w = np.full(self.joints, -1, dtype=np.int32)
        rotation_w[rotations] = w_slots
        self.rotation_w = array(rotation_w, int)
        source_joints = np.asarray(joint_ids, dtype=np.int32)[rotations]
        qs = self._source_values["joint_q_start"][source_joints] + offsets
        vs = self._source_values["joint_qd_start"][source_joints] + offsets
        self.relative_rotations = array(np.column_stack((self.rotation_starts, w_slots, qs, vs)), int)
        # Host copies for error messages that name the offending joint.
        self.relative_rotation_joints = source_joints
        self.relative_rotation_q_starts = qs
        positions = np.r_[coordinate_dofs, qs + 3]
        for local, start in zip(self.rotation_starts, qs, strict=True):
            positions[local : local + 3] = np.arange(start, start + 3)
        self.coord_map = array(coordinate_dofs, int)
        self.position_map = array(positions, int) if self.relative_rotation_count else self.coord_map
        # Positive-definite effective inertia, checked on the device (validate_inertia, check_inertia) except on
        # trees with a mimic projection, whose projected inertia is checked on the host.
        self._tree_bodies = array(tree_bodies, int)
        self._tree_dofs = array(tree_dofs, int)
        self._local_inertia = array(inertia, self.matrix)
        self._armature = array(v["joint_armature"].astype(self.numpy_dtype), self.dtype)
        self._inertia_work = wp.zeros(
            (max(1, self.tree_count), max(1, self.max_dofs) ** 2), dtype=self.dtype, device=self.device
        )
        self._inertia_status = wp.zeros(1, dtype=int, device=self.device)
        self._inertia_on_device = array(
            [int(tree not in self.projections) for tree in range(max(1, self.tree_count))], int
        )
        self._checks = state_checks.Checks(self.device)
        # Floating roots always gather: their rows have no coordinate and rotate their rates.
        self._direct_q = coord_ids == list(range(model.joint_coord_count)) and not (
            self.floating_count or self.relative_rotation_count
        )
        self._direct_qd = dof_ids == list(range(model.joint_dof_count)) and not self.floating_count
        self.local_q = wp.zeros(self.position_count, dtype=self.dtype, device=self.device)
        self.local_qd = wp.zeros(self.count, dtype=self.dtype, device=self.device)
        self.tree_floating = array(tree_floating, int)
        self.root_joints = array(root_joints, int)
        self.root_bodies = array(v["joint_child"][root_joints], int)
        self.root_dof_starts = array(v["joint_q_start"][root_joints], int)
        self.root_rows = array(
            np.asarray([v["joint_q_start"][j] + k for j in root_joints for k in range(6)], dtype=np.int32).reshape(
                -1, 6
            ),
            int,
        )
        self.local_identity = array(np.arange(self.count, dtype=np.int32), int)
        self.root_xp = array(self.xp.numpy()[root_joints], self.transform)
        self._empty_roots = (
            wp.zeros(0, dtype=self.vector, device=self.device),
            wp.zeros(0, dtype=self.quaternion, device=self.device),
        )
        public_q = model.joint_q.numpy()
        self.check_unit_quaternions(public_q, tolerance=1e-5)
        q = np.where(positions >= 0, public_q[np.maximum(positions, 0)], 0)
        q = wp.array(q, dtype=self.dtype, device=self.device)
        self.evaluate(q, roots=self._model_roots(model, joint_ids, root_joints) if self.floating_count else None)
        self.validate_inertia()

    def check_unit_quaternions(self, joint_q, *, tolerance):
        """Raise for the first BALL or internal FREE quaternion that is nonfinite or not of unit length."""
        quats = np.asarray(joint_q)[self.relative_rotation_q_starts[:, None] + np.arange(4)]
        norms = np.linalg.norm(quats, axis=1) if quats.size else np.empty(0)
        bad = np.flatnonzero(~np.isfinite(quats).all(axis=1) | ~(np.abs(norms - 1) <= tolerance))
        if bad.size:
            joint = int(self.relative_rotation_joints[bad[0]])
            label = self.model.joint_label[joint] if joint < len(self.model.joint_label) else str(joint)
            raise ValueError(
                f"BALL and internal FREE coordinates require finite unit quaternions: joint {joint} '{label}' has "
                f"xyzw {quats[bad[0]].tolist()} (norm {float(norms[bad[0]]):.9g}); {bad.size} of {len(norms)} invalid"
            )

    def coordinate_difference(self, q, qn, step):
        """Recover translation at the relative COM and left rotation increments from two poses."""
        wp.launch(_difference, self.count, [q, qn, step], device=self.device)
        if self.relative_rotation_count:
            wp.launch(
                ball.coordinate_difference,
                self.relative_rotation_count,
                [self.relative_rotations, q, qn, step],
                device=self.device,
            )
        self.internal_free_translation(qn, step, q, recover=True)

    def internal_free_translation(self, qn, step, output, *, recover):
        if self.internal_free.size:
            wp.launch(
                _internal_free_translation,
                self.internal_free.size,
                [
                    self.internal_free,
                    self.starts,
                    self.children,
                    self.xc,
                    self.local_com,
                    self.rotation_w,
                    self.coord_map,
                    qn,
                    step,
                    output,
                    recover,
                ],
                device=self.device,
            )

    def _model_roots(self, model, joint_ids, root_joints):
        """Return native root COM and rotation arrays at the Model's FREE coordinates."""
        from .rigid import _initialize  # noqa: PLC0415 (rigid imports this module)

        joints = np.asarray(joint_ids, dtype=np.int32)[root_joints]
        count = len(joints)
        coordinates = model.joint_q.numpy()[[range(int(s), int(s) + 7) for s in model.joint_q_start.numpy()[joints]]]
        if not np.isfinite(coordinates).all() or np.any(abs(np.linalg.norm(coordinates[:, 3:], axis=1) - 1) > 1e-5):
            raise ValueError("Floating root Model coordinates require finite values and unit quaternions")

        def array(data, dtype):
            return wp.array(data, dtype=dtype, device=self.device)

        com = wp.zeros(count, dtype=self.vector, device=self.device)
        rotation = wp.zeros(count, dtype=self.quaternion, device=self.device)
        wp.launch(
            _initialize,
            count,
            [
                array(model.joint_q.numpy(), self.dtype),
                array(model.joint_qd.numpy(), self.dtype),
                array(model.joint_q_start.numpy()[joints], int),
                array(model.joint_qd_start.numpy()[joints], int),
                array(self.xp.numpy()[root_joints], self.transform),
                array(self.xc.numpy()[root_joints], self.transform),
                array(self.local_com.numpy()[self.root_bodies.numpy()], self.vector),
                com,
                rotation,
                wp.zeros_like(com),
                wp.zeros_like(com),
            ],
            device=self.device,
        )
        return com, rotation

    def gather_q(self, state):
        """Gather native positions with relative quaternion tails and floating-root placeholders."""
        if self._direct_q and state.joint_q.dtype == self.dtype:
            return state.joint_q
        wp.launch(
            _gather_coordinates,
            self.position_count,
            [state.joint_q, self.position_map, self.local_q],
            device=self.device,
        )
        return self.local_q

    def gather_qd(self, state):
        """Return native rates; floating-root rows are the world COM velocity and angular velocity."""
        if self._direct_qd and state.joint_qd.dtype == self.dtype:
            return state.joint_qd
        wp.launch(_gather_native, self.count, [state.joint_qd, self.dof_map, self.local_qd], device=self.device)
        if self.floating_count:
            wp.launch(
                _root_world_rates,
                self.floating_count,
                [self.root_dof_starts, self.root_xp, self.local_qd],
                device=self.device,
            )
        return self.local_qd

    def state_roots(self, state):
        """Return a coupled state's native floating-root COM and rotation arrays."""
        if not self.floating_count:
            return None
        history = state._monolithic_coupled
        return history.floating_com, history.floating_rotation

    def evaluate_state(self, state, *, publish=False):
        """Evaluate FK and Jacobians at a state's coordinates and native floating roots."""
        self.evaluate(self.gather_q(state), state=state if publish else None, roots=self.state_roots(state))

    def timestep(self, value):
        """Validate a timestep in the arithmetic used by this component."""
        with np.errstate(over="ignore", under="ignore"):
            value = self.numpy_dtype(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Articulation requires a representable finite positive dt")
        return value

    INERTIA_MESSAGE = "Articulation inertia must be positive definite on every free DOF"

    def check_inertia(self, status, index):
        """Set ``status[index]`` (device) when the effective inertia at the currently evaluated private FK is not
        positive definite on the free DOFs of some tree without a mimic projection; nothing is read back."""
        if not self.count:
            return
        wp.launch(
            _inertia_entries,
            (self.tree_count, self.max_dofs, self.max_dofs),
            [
                self.jt.flatten(),
                self.jw.flatten(),
                self.rotations,
                self.mass,
                self._local_inertia,
                self._armature,
                self.jac_offsets,
                self._tree_bodies,
                self._tree_dofs,
                self._inertia_on_device,
                self._inertia_work,
            ],
            device=self.device,
        )
        wp.launch(
            _inertia_positive,
            self.tree_count,
            [self._inertia_work, self._tree_dofs, self._inertia_on_device, status, index],
            device=self.device,
        )

    def validate_inertia(self, checks=None, error=ValueError):
        """Require physical positive inertia at the currently evaluated private FK, raising ``error``. Trees without
        a mimic projection are checked on the device and judged with ``checks`` (``state_checks.Checks``) or after
        one read; singular D6 angular axes and the projected inertia P^T M P of a mimic tree are checked on the
        host (scenes with them only)."""
        if not self.count:
            return
        if len(self.three_angle_starts):
            axes = self.world_axes.numpy()
            a = self.three_angle_starts
            volume = np.einsum("ij,ij->i", axes[a], np.cross(axes[a + 1], axes[a + 2]))
            if np.any(abs(volume) <= D6_AXIS_TOL):
                raise error("D6 angular axes are singular at this configuration")
        if self.projections:
            self._validate_projected_inertia(error)
        self._inertia_status.zero_()
        self.check_inertia(self._inertia_status, 0)

        def judge(status):
            if status[0]:
                raise error(self.INERTIA_MESSAGE)

        (self._checks if checks is None else checks).add(self._inertia_status, judge)

    def _validate_projected_inertia(self, error):
        """The projected effective inertia P^T M P of each tree with a mimic projection, on the host."""
        v = self.values
        jt, jw, rotation = self.jt.numpy().reshape(-1, 3), self.jw.numpy().reshape(-1, 3), self.rotations.numpy()
        world_inertia = rotation @ v["body_inertia"].astype(self.numpy_dtype) @ rotation.transpose(0, 2, 1)
        body, dof, offset = 0, 0, 0
        for tree, (bodies, _, count) in enumerate(self._tree_sizes):
            if tree in self.projections:
                t = jt[offset : offset + bodies * count].reshape(bodies, count, 3)
                w = jw[offset : offset + bodies * count].reshape(bodies, count, 3)
                effective_inertia = np.einsum("bni,bmi,b->nm", t, t, v["body_mass"][body : body + bodies])
                effective_inertia += np.einsum("bni,bij,bmj->nm", w, world_inertia[body : body + bodies], w)
                effective_inertia += np.diag(v["joint_armature"][dof : dof + count].astype(self.numpy_dtype))
                projection = self.projections[tree].astype(self.numpy_dtype, copy=False)
                effective_inertia = projection.T @ effective_inertia @ projection
                if not np.isfinite(effective_inertia).all() or np.linalg.eigvalsh(effective_inertia).min() <= 0:
                    raise error(self.INERTIA_MESSAGE)
            body, dof, offset = body + bodies, dof + count, offset + bodies * count

    def validate_identity(self):
        """Reject storage replacement and in-place configuration edits."""
        if self.model.actuators or any(getattr(self.model, name) != value for name, value in self.counts.items()):
            raise ValueError("Articulation configuration changed: unsupported scope or counts")
        for name, original in self.sources.items():
            current = getattr(self.model, name)
            if current is not original or not np.array_equal(current.numpy(), self._source_values[name]):
                raise ValueError(f"Articulation configuration changed: {name}")

    def evaluate(self, q, *, state=None, roots=None, recovered_rates=None):
        """Evaluate FK and COM/angular Jacobians without using public FP32 FK.

        ``roots`` holds the native COM and rotation of every floating root, required when the
        trees have one; ``state`` additionally publishes body poses and velocities.
        """
        if (q.shape, q.dtype, q.device) != ((self.position_count,), self.dtype, self.device):
            raise ValueError("Monolithic FK requires owned-shape native coordinates on the model device")
        if not self.joints:
            return
        if (roots is None) != (not self.floating_count):
            raise ValueError("Floating-base FK requires exactly the native root poses")
        if roots is None:
            roots = self._empty_roots
        wp.launch(
            _forward,
            self.tree_count,
            [
                self.tree_joints,
                self.types,
                self.parents,
                self.children,
                self.starts,
                self.angular_start,
                self.axes,
                self.xp,
                self.xc,
                self.local_com,
                q,
                self.rotation_w,
                self.poses,
                self.rotations,
                self.com,
                self.world_axes,
                self.pivots,
                self.joint_rotations,
                self.joint_translations,
                self.tree_floating,
                *roots,
            ],
            device=self.device,
        )
        wp.launch(
            _jacobians,
            (self.bodies, self.max_dofs),
            [
                self.ancestors,
                self.jac_offsets,
                self.body_dof_starts,
                self.body_dof_counts,
                self.dof_joint,
                self.parents,
                self.xp,
                self.rotations,
                self.types,
                self.starts,
                self.angular_start,
                self.world_axes,
                self.pivots,
                self.com,
                self.jt,
                self.jw,
            ],
            device=self.device,
        )
        if state is not None:
            # Floating roots publish from world rates, which only the gathered rates carry.
            rates, rate_map = (
                (self.gather_qd(state), self.local_identity) if self.floating_count else (state.joint_qd, self.dof_map)
            )
            if recovered_rates is not None and self.internal_free.size:
                wp.launch(
                    _recover_internal_free_rates,
                    self.tree_count,
                    [
                        self.tree_joints,
                        self.types,
                        self.parents,
                        self.children,
                        self.starts,
                        self.jac_offsets,
                        self.body_dof_starts,
                        self.jt,
                        self.jw,
                        *recovered_rates,
                        rates,
                        rate_map,
                        self.dof_map,
                        state.joint_qd,
                    ],
                    device=self.device,
                )
            wp.launch(
                _body_outputs,
                self.bodies,
                [
                    self.poses,
                    self.jt,
                    self.jw,
                    self.jac_offsets,
                    self.body_dof_starts,
                    self.body_dof_counts,
                    rates,
                    self.body_map,
                    rate_map,
                    state.body_q,
                    state.body_qd,
                ],
                device=self.device,
            )

    def evaluate_step(self, q, step, rn, axes_n, root_steps=None):
        """Evaluate link and joint motion increments from step-start rotations and world axes.

        ``root_steps`` holds every floating root's exact COM and left rotation increments.
        """
        if not self.joints:
            return
        if (root_steps is None) != (not self.floating_count):
            raise ValueError("Floating-base increments require exactly the native root steps")
        if root_steps is None:
            root_steps = self._empty_roots
        wp.launch(
            _forward_step,
            self.tree_count,
            [
                self.tree_joints,
                self.types,
                self.parents,
                self.children,
                self.starts,
                self.axes,
                self.xp,
                self.xc,
                self.local_com,
                q,
                step,
                rn,
                axes_n,
                self.angular_start,
                self.rotation_steps,
                self.translation_steps,
                self.com_steps,
                self.joint_rotation_steps,
                self.joint_translation_steps,
                self.tree_floating,
                *root_steps,
            ],
            device=self.device,
        )


class ArticulationKinematics(_TreeKinematics):
    """Retain the q-only entrance contract while sharing supported-tree FK."""

    def __init__(self, model, *, extra_config=None, dtype=wp.float64):
        if model.particle_count or model.tet_count:
            raise ValueError("Monolithic articulation requires one nonempty tree and no particles/tets")
        if np.any(model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES)):
            raise ValueError("Monolithic articulation requires collision-disabled shapes")
        super().__init__(model, extra_config=extra_config, dtype=dtype)


@wp.func
def _inner(a: Any, b: Any):
    result = type(a[0, 0])(0.0)
    for i in range(3):
        for j in range(3):
            result += a[i, j] * b[i, j]
    return result


@wp.func
def _limit_primitive(y: Any, dn: Any, width: Any):
    z = wp.min(wp.max(y, type(y)(0.0)), width)
    value = type(y)(0.75) * z * z * z * z / (width * width) - dn * z * z * z / (width * width)
    value += -type(y)(0.4) * z * z * z * z * z / (width * width * width) + dn * z * z * z * z / (
        type(y)(2.0) * width * width * width
    )
    if y > width:
        value += (y - width) * ((y + width) * type(y)(0.5) - dn)
    return value


@wp.func
def _limit_variation(d: Any, dn: Any, ke: Any, kd: Any, width: Any, h: Any):
    zero = type(d)(0.0)
    penetration = wp.max(d, zero)
    activation, derivative = zero, zero
    if d >= width:
        activation = type(d)(1.0)
    elif d > zero:
        t = d / width
        activation = t * t * (type(d)(3.0) - type(d)(2.0) * t)
        derivative = type(d)(6.0) * t * (type(d)(1.0) - t) / width
    outward = wp.max(d - dn, zero)
    energy = ke * penetration * penetration * type(d)(0.5)
    if d > wp.max(dn, zero):
        energy += kd / h * (_limit_primitive(d, dn, width) - _limit_primitive(wp.max(dn, zero), dn, width))
    residual = ke * penetration + kd / h * activation * outward
    tangent = kd / h * derivative * outward
    if d > zero:
        tangent += ke
    if d > dn:
        tangent += kd / h * activation
    return energy, residual, tangent


@wp.kernel
def _joint_variation(
    step: wp.array[Any],
    qn: wp.array[Any],
    vn: wp.array[Any],
    params: wp.array2d[Any],
    armature: wp.array[Any],
    damping: wp.array[Any],
    qt: wp.array[Any],
    vt: wp.array[Any],
    force: wp.array[Any],
    h_arg: Any,
    energy: wp.array[Any],
    residual: wp.array[Any],
    absolute: wp.array[Any],
    tangent: wp.array[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    # Terms read the exact step; offsets from the step start are fixed in a step.
    delta = step[i]
    v = delta / h
    inertial = delta - h * vn[i]
    e = (
        armature[i] * inertial * inertial / (type(h)(2.0) * h * h)
        + damping[i] * delta * delta / (type(h)(2.0) * h)
        - force[i] * delta
    )
    r = armature[i] * inertial / (h * h) + damping[i] * v - force[i]
    magnitude = wp.abs(armature[i] * inertial / (h * h)) + wp.abs(damping[i] * v) + wp.abs(force[i])
    b = armature[i] / (h * h) + damping[i] / h
    kp, kd, effort = params[i, 0], params[i, 1], params[i, 2]
    a = kp + kd / h
    if a > type(h)(0.0):
        u = kp * ((qn[i] - qt[i]) + delta) + kd * (v - vt[i])
        r += wp.clamp(u, -effort, effort)
        magnitude += wp.abs(wp.clamp(u, -effort, effort))
        if wp.abs(u) < effort:
            e += u * u / (type(h)(2.0) * a)
            b += a
        else:
            e += effort * (wp.abs(u) - effort * type(h)(0.5)) / a
    for side in range(2):
        sign = type(h)(1.0)
        bound = params[i, 4]
        if side == 1:
            sign = type(h)(-1.0)
            bound = params[i, 3]
        dn = sign * (qn[i] - bound)
        el, rl, bl = _limit_variation(dn + sign * delta, dn, params[i, 5], params[i, 6], params[i, 7], h)
        e += el
        r += sign * rl
        magnitude += wp.abs(rl)
        b += bl
    f, eps = params[i, 8], params[i, 9]
    # Scaled hypot avoids intermediate overflow for finite velocities.
    scale = wp.max(wp.abs(v), eps)
    denom = scale * wp.sqrt((v / scale) * (v / scale) + (eps / scale) * (eps / scale))
    e += h * f * v * (v / (denom + eps))
    r += f * (v / denom)
    magnitude += wp.abs(f * (v / denom))
    b += f / h * (eps / denom) * (eps / denom) / denom
    energy[i] = e
    residual[i] = r
    absolute[i] = magnitude
    tangent[i] = b


@wp.kernel
def _link_variation(
    com_step: wp.array[Any],
    rotation_step: wp.array[Any],
    r: wp.array[Any],
    rn: wp.array[Any],
    step_t: wp.array[Any],
    step_r: wp.array[Any],
    predicted_r: wp.array[Any],
    mass: wp.array[Any],
    second: wp.array[Any],
    force: wp.array[Any],
    torque: wp.array[Any],
    h_arg: Any,
    energy: wp.array[Any],
    translation_gradient: wp.array[Any],
    rotation_gradient: wp.array[Any],
    translation_absolute: wp.array[Any],
    rotation_absolute: wp.array[Any],
    rotation_tangent: wp.array[Any],
    build_tangent: bool,
):
    h = scalar_value(h_arg)
    b = wp.tid()
    # Differences from the prediction are formed between increments.
    dt = com_step[b] - step_t[b]
    dr = (rotation_step[b] - step_r[b]) * rn[b]
    rs = dr * second[b]
    energy[b] = (mass[b] * wp.dot(dt, dt) + _inner(rs, dr)) / (type(h)(2.0) * h * h) - wp.dot(force[b], com_step[b])
    # Same incremental work estimate as the free rigid body; the residual uses the exact world torque.
    e = rotation_step[b]
    spin = type(dt)(e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1])
    energy[b] = energy[b] - type(h)(0.5) * wp.dot(torque[b], spin)
    translation_gradient[b] = mass[b] * dt / (h * h) - force[b]
    translation_absolute[b] = abs3(mass[b] * dt / (h * h)) + abs3(force[b])
    a = rs * wp.transpose(r[b]) / (h * h)
    rotation_gradient[b] = type(dt)(a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]) - torque[b]
    rotation_absolute[b] = axial_absolute(a) + abs3(torque[b])
    if build_tangent:
        c = r[b] * second[b] * wp.transpose(predicted_r[b])
        local = (wp.identity(n=3, dtype=type(h)) * wp.trace(c) - (c + wp.transpose(c)) * type(h)(0.5)) / (h * h)
        vectors, values = wp.eig3(local)
        positive = type(dt)(
            wp.max(values[0], type(h)(0.0)), wp.max(values[1], type(h)(0.0)), wp.max(values[2], type(h)(0.0))
        )
        rotation_tangent[b] = vectors * wp.diag(positive) * wp.transpose(vectors)


@wp.kernel
def _reduced_variation(
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    dof_body_starts: wp.array[int],
    dof_body_ends: wp.array[int],
    rows: wp.array[int],
    columns: wp.array[int],
    mass: wp.array[Any],
    gt: wp.array[Any],
    gr: wp.array[Any],
    kr: wp.array[Any],
    joint_r: wp.array[Any],
    joint_b: wp.array[Any],
    gta: wp.array[Any],
    gra: wp.array[Any],
    joint_absolute: wp.array[Any],
    h_arg: Any,
    residual: wp.array[Any],
    absolute: wp.array[Any],
    tangent: wp.array2d[Any],
):
    h = scalar_value(h_arg)
    entry = wp.tid()
    i, j = rows[entry], columns[entry]
    b = type(h)(0.0)
    r = joint_r[i]
    magnitude = joint_absolute[i]
    if i == j:
        b = joint_b[i]
    for link in range(dof_body_starts[i], dof_body_ends[i]):
        base = jac_offsets[link] - body_dof_starts[link]
        ti, tj = _packed_column(jt, base + i), _packed_column(jt, base + j)
        wi, wj = _packed_column(jw, base + i), _packed_column(jw, base + j)
        b += mass[link] * wp.dot(ti, tj) / (h * h)
        b += (wp.dot(wi, kr[link] * wj) + wp.dot(wj, kr[link] * wi)) * type(h)(0.5)
        if i == j:
            r += wp.dot(ti, gt[link]) + wp.dot(wi, gr[link])
            magnitude += wp.dot(abs3(ti), gta[link]) + wp.dot(abs3(wi), gra[link])
    tangent[entry / tangent.shape[1], entry % tangent.shape[1]] = b
    if i == j:
        residual[i] = r
        absolute[i] = magnitude


@wp.kernel
def _reduced_residual(
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    dof_body_starts: wp.array[int],
    dof_body_ends: wp.array[int],
    gt: wp.array[Any],
    gr: wp.array[Any],
    joint_r: wp.array[Any],
    gta: wp.array[Any],
    gra: wp.array[Any],
    joint_absolute: wp.array[Any],
    residual: wp.array[Any],
    absolute: wp.array[Any],
):
    i = wp.tid()
    r = joint_r[i]
    magnitude = joint_absolute[i]
    for link in range(dof_body_starts[i], dof_body_ends[i]):
        entry = jac_offsets[link] + i - body_dof_starts[link]
        t, w = _packed_column(jt, entry), _packed_column(jw, entry)
        r += wp.dot(t, gt[link]) + wp.dot(w, gr[link])
        magnitude += wp.dot(abs3(t), gta[link]) + wp.dot(abs3(w), gra[link])
    residual[i] = r
    absolute[i] = magnitude


class ArticulationObjective:
    """Evaluate the frozen physical incremental objective on device in the kinematics dtype."""

    def __init__(self, kinematics, parameters):
        self.k = kinematics
        k = kinematics
        n, b, device = k.count, k.bodies, k.device
        self.params = wp.array(parameters, dtype=k.dtype, device=device)
        self.armature = wp.array(k.values["joint_armature"], dtype=k.dtype, device=device)
        self.damping = wp.array(k.values["joint_damping"], dtype=k.dtype, device=device)
        self.qn = wp.zeros(k.position_count, dtype=k.dtype, device=device)
        for name in (
            "vn",
            "qt",
            "vt",
            "joint_force",
            "joint_energy",
            "joint_r",
            "joint_absolute",
            "joint_b",
            "residual",
            "absolute",
        ):
            setattr(self, name, wp.zeros(n, dtype=k.dtype, device=device))
        # Step-start link poses and world joint axes, and the exact predicted
        # increments step_t = h v and step_r with R_p = (I + step_r) R_n.
        for name in ("tn", "predicted_t", "step_t", "force", "torque", "gt", "gr", "gta", "gra"):
            setattr(self, name, wp.zeros(b, dtype=k.vector, device=device))
        for name in ("rn", "predicted_r", "step_r", "kr"):
            setattr(self, name, wp.zeros(b, dtype=k.matrix, device=device))
        self.axes_n = wp.zeros_like(k.world_axes)
        self.step = wp.zeros(n, dtype=k.dtype, device=device)
        self.link_energy = wp.zeros(b, dtype=k.dtype, device=device)
        shape = (n, n) if k.tree_count <= 1 else (k.matrix_rows.size, 1)
        self.tangent = wp.zeros(shape, dtype=k.dtype, device=device)

    def begin(self, qn, *, roots=None):
        """Freeze the step-start coordinates, link poses and world joint axes at ``qn``."""
        k = self.k
        k.evaluate(qn, roots=roots)
        wp.copy(self.qn, qn)
        wp.copy(self.tn, k.com)
        wp.copy(self.rn, k.rotations)
        wp.copy(self.axes_n, k.world_axes)

    def evaluate(self, q, h, *, build_tangent=True, step=None, dt_buffer=None, roots=None, root_steps=None):
        """Evaluate without reading derived FP32 body outputs or changing history.

        ``step`` is the exact increment ``q - qn``; without it the increment is
        derived from the rounded coordinates.
        """
        k = self.k
        h = k.timestep(h)
        if step is None:
            step = self.step
            k.coordinate_difference(q, self.qn, step)
        k.evaluate(q, roots=roots)
        k.evaluate_step(q, step, self.rn, self.axes_n, root_steps)
        wp.launch(
            _joint_variation,
            k.count,
            [
                step,
                self.qn,
                self.vn,
                self.params,
                self.armature,
                self.damping,
                self.qt,
                self.vt,
                self.joint_force,
                k.dtype(h) if dt_buffer is None else dt_buffer,
                self.joint_energy,
                self.joint_r,
                self.joint_absolute,
                self.joint_b,
            ],
            device=k.device,
        )
        wp.launch(
            _link_variation,
            k.bodies,
            [
                k.com_steps,
                k.rotation_steps,
                k.rotations,
                self.rn,
                self.step_t,
                self.step_r,
                self.predicted_r,
                k.mass,
                k.second,
                self.force,
                self.torque,
                k.dtype(h) if dt_buffer is None else dt_buffer,
                self.link_energy,
                self.gt,
                self.gr,
                self.gta,
                self.gra,
                self.kr,
                build_tangent,
            ],
            device=k.device,
        )
        if not build_tangent:
            wp.launch(
                _reduced_residual,
                k.count,
                [
                    k.jt,
                    k.jw,
                    k.jac_offsets,
                    k.body_dof_starts,
                    k.dof_body_starts,
                    k.dof_body_ends,
                    self.gt,
                    self.gr,
                    self.joint_r,
                    self.gta,
                    self.gra,
                    self.joint_absolute,
                    self.residual,
                    self.absolute,
                ],
                device=k.device,
            )
            return
        wp.launch(
            _reduced_variation,
            k.matrix_rows.size,
            [
                k.jt,
                k.jw,
                k.jac_offsets,
                k.body_dof_starts,
                k.dof_body_starts,
                k.dof_body_ends,
                k.matrix_rows,
                k.matrix_columns,
                k.mass,
                self.gt,
                self.gr,
                self.kr,
                self.joint_r,
                self.joint_b,
                self.gta,
                self.gra,
                self.joint_absolute,
                k.dtype(h) if dt_buffer is None else dt_buffer,
                self.residual,
                self.absolute,
                self.tangent,
            ],
            device=k.device,
        )


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, matrix, quat, transform in (
        (wp.float32, wp.vec3f, wp.mat33f, wp.quatf, wp.transformf),
        (wp.float64, wp.vec3d, wp.mat33d, wp.quatd, wp.transformd),
    ):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        matrices = wp.array[matrix]
        quats = wp.array[quat]
        transforms = wp.array[transform]
        scalars2d = wp.array2d[dtype]
        vectors2d = wp.array2d[vector]
        wp.overload(
            _forward,
            {
                "axes": vectors,
                "xp": transforms,
                "xc": transforms,
                "local_com": vectors,
                "q": scalars,
                "poses": transforms,
                "rotations": matrices,
                "com": vectors,
                "world_axes": vectors,
                "pivots": vectors,
                "joint_rotations": matrices,
                "joint_translations": vectors,
                "root_com": vectors,
                "root_rotation": quats,
            },
        )
        wp.overload(
            _forward_step,
            {
                "axes": vectors,
                "xp": transforms,
                "xc": transforms,
                "local_com": vectors,
                "q": scalars,
                "step": scalars,
                "rn": matrices,
                "axes_n": vectors,
                "rotation_steps": matrices,
                "translation_steps": vectors,
                "com_steps": vectors,
                "joint_rotation_steps": matrices,
                "joint_translation_steps": vectors,
                "root_steps": vectors,
                "root_rotation_steps": quats,
            },
        )
        wp.overload(
            _jacobians,
            {
                "xp": transforms,
                "rotations": matrices,
                "axes": vectors,
                "pivots": vectors,
                "com": vectors,
                "jt": vectors2d,
                "jw": vectors2d,
            },
        )
        # Newton authors joint axes in FP32; the basis is written in the solver precision.
        wp.overload(_initialize_d6_basis, {"axes": vectors})
        wp.overload(_root_world_rates, {"xp": transforms, "qd": scalars})
        wp.overload(
            _internal_free_translation,
            {"xc": transforms, "local_com": vectors, "qn": scalars, "step": scalars, "output": scalars},
        )
        wp.overload(
            _recover_internal_free_rates,
            {
                "jt": vectors2d,
                "jw": vectors2d,
                "link_v": vectors,
                "link_w": vectors,
                "rates": scalars,
                "public_rates": scalars,
            },
        )
        wp.overload(_difference, {"a": scalars, "b": scalars, "out": scalars})
        wp.overload(
            _inertia_entries,
            {
                "jt": vectors,
                "jw": vectors,
                "rotations": matrices,
                "mass": scalars,
                "inertia": matrices,
                "armature": scalars,
                "work": scalars2d,
            },
        )
        wp.overload(_inertia_positive, {"work": scalars2d})
        # Step parameters (``*_arg``) are host scalars or one-element device arrays, see ``scalar_value``.
        for h in (dtype, scalars):
            wp.overload(
                _joint_variation,
                {
                    "step": scalars,
                    "qn": scalars,
                    "vn": scalars,
                    "params": scalars2d,
                    "armature": scalars,
                    "damping": scalars,
                    "qt": scalars,
                    "vt": scalars,
                    "force": scalars,
                    "h_arg": h,
                    "energy": scalars,
                    "residual": scalars,
                    "absolute": scalars,
                    "tangent": scalars,
                },
            )
        for h in (dtype, scalars):
            wp.overload(
                _link_variation,
                {
                    "com_step": vectors,
                    "rotation_step": matrices,
                    "r": matrices,
                    "rn": matrices,
                    "step_t": vectors,
                    "step_r": matrices,
                    "predicted_r": matrices,
                    "mass": scalars,
                    "second": matrices,
                    "force": vectors,
                    "torque": vectors,
                    "h_arg": h,
                    "energy": scalars,
                    "translation_gradient": vectors,
                    "rotation_gradient": vectors,
                    "translation_absolute": vectors,
                    "rotation_absolute": vectors,
                    "rotation_tangent": matrices,
                },
            )
        for h in (dtype, scalars):
            wp.overload(
                _reduced_variation,
                {
                    "jt": vectors2d,
                    "jw": vectors2d,
                    "mass": scalars,
                    "gt": vectors,
                    "gr": vectors,
                    "kr": matrices,
                    "joint_r": scalars,
                    "joint_b": scalars,
                    "gta": vectors,
                    "gra": vectors,
                    "joint_absolute": scalars,
                    "h_arg": h,
                    "residual": scalars,
                    "absolute": scalars,
                    "tangent": scalars2d,
                },
            )
        wp.overload(
            _reduced_residual,
            {
                "jt": vectors2d,
                "jw": vectors2d,
                "gt": vectors,
                "gr": vectors,
                "joint_r": scalars,
                "gta": vectors,
                "gra": vectors,
                "joint_absolute": scalars,
                "residual": scalars,
                "absolute": scalars,
            },
        )
        # Coordinates and rates come from the FP32 Newton state or from native arrays.
        for source in (wp.array[wp.float32], scalars):
            wp.overload(_body_outputs, {"poses": transforms, "jt": vectors2d, "jw": vectors2d, "qd": source})
            wp.overload(_gather_coordinates, {"source": source, "target": scalars})
            wp.overload(_gather_native, {"source": source, "target": scalars})


_declare_overloads()
