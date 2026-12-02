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
from .actors import articulation_view
from .convergence import abs3, axial_absolute
from .joint_parameters import _validate_joint_coordinate_layout
from .numeric_parameters import scalar_value


@wp.kernel
def _tree_inertia(
    jt: wp.array[Any],
    jw: wp.array[Any],
    rotations: wp.array[Any],
    inertia: wp.array[Any],
    mass: wp.array[Any],
    armature: wp.array[Any],
    tree_bodies: wp.array[int],
    tree_dofs: wp.array[int],
    jac_offsets: wp.array[int],
    matrix: wp.array3d[Any],
):
    """Lower triangle of one tree's joint-space inertia at the evaluated FK, entry by entry.

    ``J_t^T m J_t + J_w^T (R I R^T) J_w`` over the tree's bodies, plus the joint
    armature on the diagonal.
    """
    tree, i, j = wp.tid()
    count = tree_dofs[tree + 1] - tree_dofs[tree]
    if i >= count or j > i:
        return
    total = matrix.dtype(0.0)
    for body in range(tree_bodies[tree], tree_bodies[tree + 1]):
        base = jac_offsets[body]
        rotation = rotations[body]
        world = rotation * inertia[body] * wp.transpose(rotation)
        total += mass[body] * wp.dot(jt[base + i], jt[base + j]) + wp.dot(jw[base + i], world * jw[base + j])
    if i == j:
        total += armature[tree_dofs[tree] + i]
    matrix[tree, i, j] = total


@wp.kernel
def _tree_inertia_positive(
    matrix: wp.array3d[Any], tree_dofs: wp.array[int], tree_world: wp.array[int], flags: wp.array[int]
):
    """Flag the world of a tree whose inertia has no Cholesky factor or a nonfinite entry.

    Factors the lower triangle in place. A symmetric matrix is positive definite
    exactly when every pivot is positive.
    """
    tree = wp.tid()
    count = tree_dofs[tree + 1] - tree_dofs[tree]
    world = tree_world[tree]
    for i in range(count):
        for j in range(i + 1):
            value = matrix[tree, i, j]
            for k in range(j):
                value -= matrix[tree, i, k] * matrix[tree, j, k]
            if not wp.isfinite(value):
                wp.atomic_max(flags, world, 1)
                return
            if i == j:
                if value <= matrix.dtype(0.0):
                    wp.atomic_max(flags, world, 1)
                    return
                matrix[tree, i, j] = wp.sqrt(value)
            else:
                matrix[tree, i, j] = value / matrix[tree, j, j]


@wp.kernel
def _forward(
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
        if types[j] == JointType.FREE:
            # A floating root: its native COM and rotation are state, not coordinates.
            f = tree_floating[tree]
            rotation = root_rotation[f]
            root = children[j]
            pose = type(xp[0])(root_com[f] - wp.quat_rotate(rotation, local_com[root]), rotation)
            world_axes[j] = type(axes[0])(0.0)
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
        world_axes[j] = type(axes[0])(0.0)
        pivots[j] = wp.transform_get_translation(joint_frame)
        if types[j] != JointType.FIXED:
            i = starts[j]
            axis = axes[i]
            world_axes[j] = wp.transform_vector(joint_frame, axis)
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


@wp.func
def _rotation_step(q: Any):
    """Return ``R(q) - I`` of a unit quaternion near identity without cancellation."""
    v = type(q[0])(2.0) * wp.skew(wp.vector(q[0], q[1], q[2]))
    return q[3] * v + type(q[0])(0.5) * (v * v)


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
        if types[j] == JointType.FREE:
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
        slide, linear = zero, zero
        if types[j] != JointType.FIXED:
            i = starts[j]
            if types[j] == JointType.REVOLUTE:
                world = _axis_rotation_step(axes_n[j], step[i])
                local = _axis_rotation_step(axes[i], step[i])
            else:
                slide = axes[i] * step[i]
                linear = parent_e * (axes_n[j] * q[i]) + axes_n[j] * step[i]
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
    types: wp.array[int],
    starts: wp.array[int],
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
            # Floating-root columns: COM translation along world e_k, then rotation about world e_k
            # through the root COM (a left rotation increment).
            k = dof - starts[joint]
            unit = type(com[0])(0.0)
            if k < 3:
                unit[k] = type(unit[0])(1.0)
                translation = unit
            else:
                unit[k - 3] = type(unit[0])(1.0)
                angular = unit
                translation = wp.cross(angular, com[body] - pivots[joint])
        elif types[joint] == JointType.REVOLUTE:
            angular = axes[joint]
            translation = wp.cross(angular, com[body] - pivots[joint])
        else:
            translation = axes[joint]
    jt[entry / jt.shape[1], entry % jt.shape[1]] = translation
    jw[entry / jw.shape[1], entry % jw.shape[1]] = angular


@wp.func
def _packed_column(values: wp.array2d[Any], entry: int):
    """Read a scalar column of a packed tree-local rectangular block."""
    return values[entry / values.shape[1], entry % values.shape[1]]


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

    def __init__(self, model, *, actor=None, actors=None, extra_config=None, dtype=wp.float64):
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
        if model.requires_grad or model.constraint_mimic_count or model.actuators:
            raise ValueError("Monolithic articulation does not support autograd, mimic constraints or model actuators")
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
            # Local DOF prefix: a floating root (FREE with world parent) owns six DOFs.
            widths = (v["joint_type"] != JointType.FIXED).astype(np.int64)
            widths[(v["joint_type"] == JointType.FREE) & (v["joint_parent"] == -1)] = 6
            prefix = np.r_[0, np.cumsum(widths)].astype(np.int32)
            v["joint_q_start"] = v["joint_qd_start"] = prefix
        self.values = v
        self.joint_ids = joint_ids
        if not v["joint_enabled"].all() or (not empty and actors is None and len(np.unique(v["body_world"])) != 1):
            raise ValueError("Monolithic requires enabled joints in one world")
        self.count, self.bodies, self.joints = len(dof_ids), len(body_ids), len(joint_ids)
        if not self.count and not empty:
            raise ValueError("Monolithic articulation requires one nonempty tree")
        sizes = (
            [(self.bodies, self.joints, self.count)]
            if actors is None and self.count
            else [(len(a.body_indices), len(a.joint_indices), a.dof_count) for a in (actors or ())]
        )
        self.tree_count = len(sizes)
        tree_bodies = np.r_[0, np.cumsum([s[0] for s in sizes])].astype(np.int32)
        tree_joints = np.r_[0, np.cumsum([s[1] for s in sizes])].astype(np.int32)
        tree_dofs = np.r_[0, np.cumsum([s[2] for s in sizes])].astype(np.int32)
        body_dof_starts = np.repeat(tree_dofs[:-1], [s[0] for s in sizes]).astype(np.int32)
        body_dof_counts = np.repeat([s[2] for s in sizes], [s[0] for s in sizes]).astype(np.int32)
        self._tree_sizes = sizes
        if actors is not None and not empty:
            # Trees are packed in the order given. One world may hold them all; with several worlds every tree
            # lies in one world and the trees are listed world by world, as the actor table lists them.
            tree_worlds = [np.unique(v["body_world"][first:last]) for first, last in itertools.pairwise(tree_bodies)]
            split = next((t for t, worlds in enumerate(tree_worlds) if len(worlds) != 1), None)
            if split is not None:
                raise ValueError(
                    f"Monolithic requires each tree in one world: tree {split} has bodies in worlds "
                    f"{tree_worlds[split].tolist()}"
                )
            order = np.concatenate(tree_worlds)
            if np.any(np.diff(order) < 0) or (len(np.unique(order)) > 1 and order[0] < 0):
                raise ValueError(
                    "Monolithic requires the trees of several worlds listed world by world, each tree in a world"
                )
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
        for name, value in v.items():
            if not np.isfinite(value).all():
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
        # Floating-root DOFs use world unit columns; their Model axes are not read.
        root_dofs = np.isin(dof_joint, root_joints) if self.count else np.zeros(0, dtype=bool)
        axes[root_dofs] = np.tile(np.eye(3, dtype=self.numpy_dtype), (self.floating_count * 2, 1))
        norms = np.linalg.norm(axes, axis=1)
        if np.any(abs(norms - 1) > 1e-5):
            raise ValueError("Joint axes must be unit directions")
        self.axes = array(axes / norms[:, None], self.vector)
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
        # The physical inertia check: every tree's joint-space inertia is factored on the device and
        # a failure is flagged in the tree's world.
        self.body_inertia = array(inertia, self.matrix)
        self.inertia_armature = array(v["joint_armature"].astype(self.numpy_dtype), self.dtype)
        self.inertia_tree_bodies = array(tree_bodies, int)
        self.inertia_tree_dofs = array(tree_dofs, int)
        self.inertia_matrix = wp.zeros(
            (self.tree_count, self.max_dofs, self.max_dofs), dtype=self.dtype, device=self.device
        )
        self.bind_worlds()
        self.poses = wp.zeros(self.bodies, dtype=self.transform, device=self.device)
        self.rotations = wp.zeros(self.bodies, dtype=self.matrix, device=self.device)
        self.com = wp.zeros(self.bodies, dtype=self.vector, device=self.device)
        self.world_axes = wp.zeros(self.joints, dtype=self.vector, device=self.device)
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
        # Floating roots always gather: their rows have no coordinate and rotate their rates.
        self._direct_q = coord_ids == list(range(model.joint_coord_count)) and not self.floating_count
        self._direct_qd = dof_ids == list(range(model.joint_dof_count)) and not self.floating_count
        # Without floating roots every DOF has one scalar coordinate; a root's six map to -1.
        self.coord_map = array(coordinate_dofs if self.floating_count else coord_ids, int)
        self.local_q = wp.zeros(self.count, dtype=self.dtype, device=self.device)
        self.local_qd = wp.zeros_like(self.local_q)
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
        initial = np.where(np.asarray(coordinate_dofs) >= 0, model.joint_q.numpy()[np.maximum(coordinate_dofs, 0)], 0)
        q = initial if self.floating_count else model.joint_q.numpy()[coord_ids]
        q = wp.array(q, dtype=self.dtype, device=self.device)
        self.evaluate(q, roots=self._model_roots(model, joint_ids, root_joints) if self.floating_count else None)
        self.validate_inertia()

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
        """Return native scalar coordinates; floating-root rows are zero (their pose is native state)."""
        if self._direct_q and state.joint_q.dtype == self.dtype:
            return state.joint_q
        kernel = _gather_coordinates if self.floating_count else _gather_native
        wp.launch(kernel, self.count, [state.joint_q, self.coord_map, self.local_q], device=self.device)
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

    def effective_inertia(self):
        """Return every tree's joint-space inertia at the evaluated FK, formed on the host.

        The reference of the device check in :meth:`validate_inertia`; reads the
        Jacobians and rotations back.
        """
        v = self.values
        jt, jw, rotation = self.jt.numpy().reshape(-1, 3), self.jw.numpy().reshape(-1, 3), self.rotations.numpy()
        world_inertia = rotation @ v["body_inertia"].astype(self.numpy_dtype) @ rotation.transpose(0, 2, 1)
        matrices = []
        body, dof, offset = 0, 0, 0
        for bodies, _, count in self._tree_sizes:
            t = jt[offset : offset + bodies * count].reshape(bodies, count, 3)
            w = jw[offset : offset + bodies * count].reshape(bodies, count, 3)
            effective_inertia = np.einsum("bni,bmi,b->nm", t, t, v["body_mass"][body : body + bodies])
            effective_inertia += np.einsum("bni,bij,bmj->nm", w, world_inertia[body : body + bodies], w)
            effective_inertia += np.diag(v["joint_armature"][dof : dof + count].astype(self.numpy_dtype))
            matrices.append(effective_inertia)
            body, dof, offset = body + bodies, dof + count, offset + bodies * count
        return matrices

    def element_worlds(self, world_count):
        """World of every tree, link, tree joint and tree DOF, by element class.

        With one world every element is in world 0, whatever label the Model
        gives its bodies. With several, a tree lies in the world of its bodies
        (each tree lies in one world, checked when the trees were packed).
        """
        sizes = self._tree_sizes
        if int(world_count) == 1 or not sizes:
            trees = np.zeros(len(sizes), dtype=np.int32)
        else:
            first = np.r_[0, np.cumsum([size[0] for size in sizes])][:-1]
            trees = self.values["body_world"][first].astype(np.int32)
        return {
            "tree": trees,
            "link": np.repeat(trees, [size[0] for size in sizes]),
            "tree_joint": np.repeat(trees, [size[1] for size in sizes]),
            "tree_dof": np.repeat(trees, [size[2] for size in sizes]),
        }

    def bind_worlds(self, partition=None):
        """Take the world of every tree, link and tree DOF from the state's partition.

        The owner of the states binds its partition. Kinematics used without
        states stand alone in one world, also when their trees lie in several
        worlds of the Model: until a partition is bound, a failed inertia
        check is reported for world 0 whichever tree it is.

        Raises:
            ValueError: The partition does not hold the trees' elements, or puts
                one of them in another world than :meth:`element_worlds` does.
        """
        if partition is None:
            self.world_count = 1
            self.tree_world = wp.zeros(self.tree_count, dtype=int, device=self.device)
            self.link_world = wp.zeros(self.bodies, dtype=int, device=self.device)
            self.dof_world = wp.zeros(self.count, dtype=int, device=self.device)
        else:
            for element_class, size in (("tree", self.tree_count), ("link", self.bodies), ("tree_dof", self.count)):
                if partition.sizes.get(element_class) != size:
                    raise ValueError(f"World partition does not hold the {size} {element_class} elements of the trees")
            # A tree lies in the world of its bodies: a partition that says otherwise would flag one
            # world's failed check, and mask one world's writes, in another. Checked once, at binding.
            expected = self.element_worlds(partition.count)
            for element_class in ("tree", "link", "tree_dof"):
                found = partition.world(element_class).numpy()
                wrong = np.flatnonzero(found != expected[element_class])
                if wrong.size:
                    index = int(wrong[0])
                    raise ValueError(
                        f"World partition puts a {element_class} element of the trees in another world than its "
                        f"bodies: element {index} is in world {int(found[index])}, its tree's bodies in world "
                        f"{int(expected[element_class][index])}"
                    )
            self.world_count = partition.count
            self.tree_world = partition.world("tree")
            self.link_world = partition.world("link")
            self.dof_world = partition.world("tree_dof")
        # One flag per world: a tree of the world has no positive definite inertia.
        self.inertia_flags = wp.zeros(self.world_count, dtype=int, device=self.device)

    def check_inertia(self):
        """Factor every tree's joint-space inertia at the evaluated FK; flag failures in ``inertia_flags``."""
        self.inertia_flags.zero_()
        if not self.count:
            return
        wp.launch(
            _tree_inertia,
            self.inertia_matrix.shape,
            [
                self.jt.flatten(),
                self.jw.flatten(),
                self.rotations,
                self.body_inertia,
                self.mass,
                self.inertia_armature,
                self.inertia_tree_bodies,
                self.inertia_tree_dofs,
                self.jac_offsets,
                self.inertia_matrix,
            ],
            device=self.device,
        )
        wp.launch(
            _tree_inertia_positive,
            self.tree_count,
            [self.inertia_matrix, self.inertia_tree_dofs, self.tree_world, self.inertia_flags],
            device=self.device,
        )

    def validate_inertia(self):
        """Require physical positive inertia at the currently evaluated private FK.

        The check runs on the device and one read brings every world's outcome.
        """
        if not self.count:
            return
        self.check_inertia()
        self.report_inertia(self.inertia_flags.numpy())

    @staticmethod
    def report_inertia(flags):
        """Raise for the inertia flags of :meth:`check_inertia`, read back."""
        if flags.any():
            raise ValueError("Articulation inertia must be positive definite on every free DOF")

    def validate_identity(self):
        """Reject storage replacement and in-place configuration edits."""
        if self.model.actuators or any(getattr(self.model, name) != value for name, value in self.counts.items()):
            raise ValueError("Articulation configuration changed: unsupported scope or counts")
        for name, original in self.sources.items():
            current = getattr(self.model, name)
            if current is not original or not np.array_equal(current.numpy(), self._source_values[name]):
                raise ValueError(f"Articulation configuration changed: {name}")

    def evaluate(self, q, *, state=None, roots=None):
        """Evaluate FK and COM/angular Jacobians without using public FP32 FK.

        ``roots`` holds the native COM and rotation of every floating root, required when the
        trees have one; ``state`` additionally publishes body poses and velocities.
        """
        if (q.shape, q.dtype, q.device) != ((self.count,), self.dtype, self.device):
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
                self.axes,
                self.xp,
                self.xc,
                self.local_com,
                q,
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
                self.types,
                self.starts,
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
    translation_gradient[b] = mass[b] * dt / (h * h) - force[b]
    translation_absolute[b] = abs3(mass[b] * dt / (h * h)) + abs3(force[b])
    a = rs * wp.transpose(r[b]) / (h * h)
    rotation_gradient[b] = type(dt)(a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1])
    rotation_absolute[b] = axial_absolute(a)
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
        for name in (
            "qn",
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
        for name in ("tn", "predicted_t", "step_t", "force", "gt", "gr", "gta", "gra"):
            setattr(self, name, wp.zeros(b, dtype=k.vector, device=device))
        for name in ("rn", "predicted_r", "step_r", "kr"):
            setattr(self, name, wp.zeros(b, dtype=k.matrix, device=device))
        self.axes_n = wp.zeros(k.joints, dtype=k.vector, device=device)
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
            wp.launch(_difference, k.count, [q, self.qn, step], device=k.device)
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
