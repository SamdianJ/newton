# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Hard point connections between rigid endpoints of the coupled step."""

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import warp as wp

from ...core import MAXVAL
from ...sim import JointType
from ..mujoco.enums import EqType
from ..mujoco.equality import MjcEqualityTargetKind
from . import distance
from .actors import _tree_joint_mask, articulation_support
from .articulation import _packed_column
from .articulation_state import _initial_joint_rates
from .linear_types import MonolithicPcgWarmStart
from .loop_d6 import D6Axes
from .solver_types import Status, _StepFailure

wp.set_module_options({"enable_backward": False})


class _ReversedHingeAxes(ValueError):
    """A hinge loop whose child axis points opposite to its parent axis; its swing chart is singular."""


@dataclass(frozen=True)
class Connection:
    source: str
    bodies: tuple[int, int]
    anchors: tuple
    joint: int = -1
    frames: tuple | None = None
    torque_scale: float = 0.0
    motion: JointType | None = None
    axis: tuple | None = None
    d6: D6Axes | None = None
    bounds: tuple[float, float] | None = None
    tree_distance: bool = False


def connections(model):
    """Resolve geometric equalities and native loop joints, deduplicating importer projections."""
    rows = []
    if not model.joint_count and not getattr(getattr(model, "mujoco", None), "equality_constraint_type", None):
        return rows
    outside = ~_tree_joint_mask(model)
    kinds = model.joint_type.numpy()
    parents, children = model.joint_parent.numpy(), model.joint_child.numpy()
    enabled = model.joint_enabled.numpy()
    xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
    sources = set()
    ns = getattr(model, "mujoco", None)
    raw = getattr(ns, "equality_constraint_type", None)
    if raw is not None and raw.size:
        targets = ns.equality_constraint_target.numpy()
        target_kinds = ns.equality_constraint_target_kind.numpy()
        active = ns.equality_constraint_enabled.numpy()
        a, b = ns.equality_constraint_body1.numpy(), ns.equality_constraint_body2.numpy()
        local = ns.equality_constraint_anchor.numpy()
        second = getattr(ns, "equality_constraint_has_anchor2", None)
        have_anchor2 = second.numpy() if second is not None else np.zeros(raw.size, dtype=bool)
        anchor2 = ns.equality_constraint_anchor2.numpy() if np.any(have_anchor2) else None
        body_ref = model.body_q.numpy()

        def reference(body):
            if body == -1:
                return wp.transformd(wp.vec3d(0.0), wp.quatd(0.0, 0.0, 0.0, 1.0))
            if not 0 <= body < model.body_count:
                raise ValueError(f"Invalid CONNECT body {body}")
            pose = body_ref[body]
            return wp.transformd(wp.vec3d(pose[:3]), wp.normalize(wp.quatd(pose[3:])))

        identity = np.array([0.0, 0.0, 0.0, 1.0])
        raw_types = raw.numpy()
        relposes = ns.equality_constraint_relpose.numpy()
        scales = ns.equality_constraint_torquescale.numpy()
        for i in np.flatnonzero(np.isin(raw_types, [EqType.CONNECT, EqType.WELD])):
            kind = EqType(int(raw_types[i]))
            weld = kind == EqType.WELD
            ends = int(a[i]), int(b[i])
            label = f"MJCF {kind.name} {ns.equality_constraint_label[i]!r} row {i}, endpoints {ends}"
            j = int(targets[i])
            if target_kinds[i] == MjcEqualityTargetKind.JOINT:
                expected = JointType.FIXED if weld else JointType.BALL
                if j in sources or not 0 <= j < len(kinds) or not outside[j] or kinds[j] != expected:
                    raise ValueError(f"Invalid or repeated loop projection {j} for {label}")
                if {parents[j], children[j]} != set(ends):
                    raise ValueError(f"Loop projection endpoints disagree for {label}")
                sources.add(j)
            elif target_kinds[i] != MjcEqualityTargetKind.NONE or j != -1:
                raise ValueError(f"Invalid loop projection for {label}")
            if active[i] and weld:
                rel = relposes[i].astype(float)
                if not np.isfinite(rel).all() or not np.isfinite(scales[i]) or scales[i] < 0:
                    raise ValueError(f"Invalid weld target or torquescale for {label}")
                # A weld anchor is on body2. An all-zero target quaternion selects the reference pose.
                norm = np.linalg.norm(rel[3:])
                if norm == 0:
                    ref = wp.transform_inverse(reference(ends[0])) * reference(ends[1])
                    first = np.asarray(wp.transform_point(ref, wp.vec3d(local[i])), dtype=float)
                    orient = np.asarray(ref.q, dtype=float)
                else:
                    first, orient = rel[:3], rel[3:] / norm
                rows.append(Connection(label, ends, (first, local[i]), j, (orient, identity), float(scales[i])))
            elif active[i]:
                anchor = wp.vec3d(local[i])
                other = (
                    anchor2[i]
                    if have_anchor2[i]
                    else wp.transform_point(wp.transform_inverse(reference(ends[1])) * reference(ends[0]), anchor)
                )
                rows.append(Connection(label, ends, (local[i].astype(float), np.asarray(other, dtype=float)), j))
    loop_types = [
        JointType.BALL,
        JointType.FIXED,
        JointType.REVOLUTE,
        JointType.PRISMATIC,
        JointType.D6,
        JointType.DISTANCE,
    ]
    for j in np.flatnonzero(enabled & ((outside & np.isin(kinds, loop_types)) | (kinds == JointType.DISTANCE))):
        if j not in sources:
            ends = int(parents[j]), int(children[j])
            motion = JointType(int(kinds[j]))
            axis = None
            if motion in (JointType.PRISMATIC, JointType.REVOLUTE):
                slot = model.joint_qd_start.numpy()[j]
                direction = model.joint_axis.numpy()[slot].astype(float)
                norm = np.linalg.norm(direction)
                if not np.isfinite(norm) or abs(norm - 1) > 1e-5:
                    raise ValueError(f"Invalid loop axis for joint {model.joint_label[j]!r}")
                axis = tuple(direction / norm)
            rows.append(
                Connection(
                    f"Newton {JointType(int(kinds[j])).name} {model.joint_label[j]!r} index {j}, endpoints {ends}",
                    ends,
                    (xp[j, :3], xc[j, :3]),
                    int(j),
                    (xp[j, 3:], xc[j, 3:]) if motion not in (JointType.BALL, JointType.DISTANCE) else None,
                    1.0 if motion not in (JointType.BALL, JointType.DISTANCE) else 0.0,
                    motion,
                    axis,
                    D6Axes.from_model(model, j) if motion == JointType.D6 else None,
                    distance.bounds(model, j) if motion == JointType.DISTANCE else None,
                    motion == JointType.DISTANCE and not outside[j],
                )
            )
    for row in rows:
        a, b = row.bodies
        if min(a, b) < -1 or max(a, b) >= model.body_count:
            raise ValueError(f"Invalid body index for {row.source}")
        if min(a, b) >= 0 and model.body_world.numpy()[a] != model.body_world.numpy()[b]:
            raise ValueError(f"Constraint endpoints belong to different worlds for {row.source}")
        if row.frames is not None:
            frames = np.asarray(row.frames, dtype=float)
            if not np.isfinite(frames).all() or np.any(abs(np.linalg.norm(frames, axis=1) - 1.0) > 1e-5):
                raise ValueError(f"Invalid weld frame for {row.source}")
        if a == b or not np.isfinite(row.anchors).all():
            raise ValueError(f"Invalid endpoints or anchors for {row.source}")
    return rows


@wp.kernel
def _points(
    kind: wp.array[int],
    index: wp.array[int],
    anchor: wp.array[Any],
    poses: wp.array[Any],
    rigid_com: wp.array[Any],
    rigid_rotation: wp.array[Any],
    local_com: wp.array[Any],
    points: wp.array[Any],
):
    e = wp.tid()
    k, b = kind[e], index[e]
    p = anchor[e]
    if k == 0:
        p = wp.transform_point(poses[b], anchor[e])
    elif k == 1:
        p = rigid_com[b] + wp.quat_rotate(rigid_rotation[b], anchor[e] - local_com[b])
    points[e] = p


@wp.kernel
def _columns(
    ends: wp.array[int],
    entries: wp.array[int],
    kind: wp.array[int],
    index: wp.array[int],
    points: wp.array[Any],
    point_index: wp.array[int],
    com: wp.array[Any],
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    rigid_com: wp.array[Any],
    columns: wp.array[Any],
):
    i = wp.tid()
    e, col = ends[i], entries[i]
    b = index[e]
    point = points[point_index[e]]
    v = type(com[0])(0.0)
    if kind[e] == 0:
        v = _packed_column(jt, col) + wp.cross(_packed_column(jw, col), point - com[b])
    else:
        v[col % 3] = type(v[0])(1.0)
        if col >= 3:
            v = wp.cross(v, point - rigid_com[b])
    columns[i] = v


@wp.kernel
def _add_full_force(load: wp.array[Any], absolute: wp.array[Any], residual: wp.array[Any], magnitude: wp.array[Any]):
    i = wp.tid()
    # One thread per row: plain read-modify-write keeps the determinism guard's
    # ban on floating-point atomics (Warp compiles ``a[i] += v`` to an atomic).
    residual[i] = residual[i] + load[i]
    magnitude[i] = magnitude[i] + absolute[i]


def _schur_direction(jac, schur, rhs, dtype):
    # Geometric dependence is determined by J. A heavy and a light endpoint can
    # have independent unit rows and very different constraint-space compliance.
    u, singular, _ = np.linalg.svd(jac.astype(float), full_matrices=False)
    threshold = (singular[0] if singular.size else 0.0) * 32 * np.finfo(dtype).eps
    basis = u[:, singular > threshold]
    if not basis.shape[1]:
        return np.zeros_like(rhs)
    projected = basis.T @ schur @ basis
    factor = np.linalg.cholesky(0.5 * (projected + projected.T))
    return basis @ np.linalg.solve(factor.T, np.linalg.solve(factor, basis.T @ rhs))


class PointConnections:
    """Evaluate endpoint residuals and their sparse signed Jacobian in solver row order."""

    def __init__(self, rows, solver, scalar=None):
        self.rows, self.model = rows, solver.model
        self.scalar = scalar
        k, rigid = solver._kinematics, solver._rigid
        self.k, self.rigid = k, rigid
        self.q_rows = np.array(solver._layout.articulation_indices(), dtype=int)
        self.loop_rows = [
            i
            for i, r in enumerate(rows)
            if r.joint >= 0 and r.bounds is None and (r.frames is None or r.axis is not None or r.d6 is not None)
        ]
        self.loop_joints = [rows[i].joint for i in self.loop_rows]
        self.welds = [i for i, r in enumerate(rows) if r.frames is not None and r.torque_scale > 0]
        # Fully free translation/rotation contributes no Schur rows. The public
        # joint still has coordinates and a zero reaction for each released group.
        point_ids = [i for i, r in enumerate(rows) if r.d6 is None or len(r.d6.linear) < 3]
        rotation_ids = [
            len(rows) + k for k, i in enumerate(self.welds) if rows[i].d6 is None or len(rows[i].d6.angular) < 3
        ]
        self.groups = np.asarray(point_ids + rotation_ids, dtype=int)
        self.has_weld = any(r.frames is not None for r in rows)
        self.loop_data = []
        self.loop_dofs = np.empty(0, dtype=int)
        if self.loop_joints:
            joint = self.loop_joints
            xp, xc = solver.model.joint_X_p.numpy()[joint], solver.model.joint_X_c.numpy()[joint]
            ps, cs = solver.model.joint_parent.numpy()[joint], solver.model.joint_child.numpy()[joint]
            qs, vs = solver.model.joint_q_start.numpy()[joint], solver.model.joint_qd_start.numpy()[joint]
            self.loop_data = list(zip(self.loop_rows, ps, cs, xp, xc, qs, vs, strict=True))
            widths = solver.model.joint_qd_start.numpy()[np.asarray(joint) + 1] - vs
            self.loop_dofs = np.concatenate([np.arange(v, v + width) for v, width in zip(vs, widths, strict=True)])
            limit_dofs = np.asarray(
                [
                    d
                    for i, v, width in zip(self.loop_rows, vs, widths, strict=True)
                    if rows[i].axis is not None or rows[i].d6 is not None
                    for d in range(v, v + width)
                ],
                dtype=int,
            )
            if np.any(self.model.joint_limit_lower.numpy()[limit_dofs] > -MAXVAL) or np.any(
                self.model.joint_limit_upper.numpy()[limit_dofs] < MAXVAL
            ):
                raise ValueError(f"Passive loop coordinate limits are unsupported on {joint}")
            for field in ("joint_target_ke", "joint_target_kd", "joint_armature", "joint_damping", "joint_friction"):
                if np.any(getattr(solver.model, field).numpy()[self.loop_dofs]):
                    raise ValueError(f"Passive loop joint does not support {field} on {self.loop_joints}")
        distance_joints = [r.joint for r in rows if r.bounds is not None]
        outside_distances = [r.joint for r in rows if r.bounds is not None and not r.tree_distance]
        self.distance_dofs = self.model.joint_qd_start.numpy()[outside_distances, None] + np.arange(6)
        for field in ("joint_target_ke", "joint_target_kd", "joint_armature", "joint_damping", "joint_friction"):
            if np.any(getattr(self.model, field).numpy()[self.distance_dofs]):
                raise ValueError(f"Passive DISTANCE loop does not support {field} on {distance_joints}")
        support = articulation_support(self.model, solver._articulation_actors)
        rigid_map = {body: i for i, body in enumerate(rigid.body_indices)}
        self.support, self.rigid_map = support, rigid_map
        master = np.arange(solver._actors.scalar_dof_count)
        ratio = np.ones(len(master))
        if solver._mimic is not None:
            master, ratio = solver._mimic.master.numpy(), solver._mimic.ratio.numpy()
        kinds, indices, anchors, ends, columns, global_rows, weights = [], [], [], [], [], [], []
        raw_rows, signs = [], []
        for row in rows:
            for side, body in enumerate(row.bodies):
                e = len(kinds)
                if body == -1:
                    kind, local, cols = -1, -1, ()
                elif body in support:
                    kind = 0
                    local, cols = support[body]
                elif body in rigid_map:
                    kind, local = 1, rigid_map[body]
                    cols = zip(rigid.rows_numpy[local], range(6), strict=True)
                else:
                    raise ValueError(f"Unowned body {body} in {row.source}")
                kinds.append(kind)
                indices.append(local)
                anchors.append(row.anchors[side])
                for col, entry in cols:
                    ends.append(e)
                    columns.append(entry)
                    raw_rows.append(col)
                    signs.append(1 if side == 0 else -1)
                    global_rows.append(master[col])
                    weights.append((1 if side == 0 else -1) * ratio[col])

        def arr(data, dtype):
            return wp.array(data, dtype=dtype, device=k.device)

        self.kinds, self.indices, self.anchors = arr(kinds, int), arr(indices, int), arr(anchors, k.vector)
        self.ends, self.entries = arr(ends, int), arr(columns, int)
        point_index = np.arange(len(kinds))
        for i, row in enumerate(rows):
            if row.motion == JointType.PRISMATIC or (row.d6 is not None and len(row.d6.linear)):
                # Rotating the parent frame transports its velocity to the sliding child anchor.
                point_index[2 * i] = 2 * i + 1
        self.point_index = arr(point_index, int)
        self.points = wp.zeros(len(kinds), dtype=k.vector, device=k.device)
        self.columns = wp.zeros(len(ends), dtype=k.vector, device=k.device)
        self.indices_host = np.asarray(ends, dtype=int) // 2, np.asarray(global_rows, dtype=int)
        self.weights = np.asarray(weights, dtype=k.numpy_dtype)
        self.end_ids = np.asarray(ends, dtype=int)
        self.col_ids = np.asarray(columns, dtype=int)
        self.kind_ids = np.asarray(kinds, dtype=int)
        self.raw_rows = np.asarray(raw_rows, dtype=int)
        self.signs = np.asarray(signs, dtype=k.numpy_dtype)
        # A velocity impulse couples every DoF in either endpoint's mechanical tree.
        self.actor_blocks = []
        bodies = {b for row in rows for b in row.bodies}
        if scalar is not None:
            bodies.update(scalar.bodies)
        local_start, body_start = 0, 0
        for actor in solver._articulation_actors:
            n, nb = actor.dof_count, len(actor.body_indices)
            block = np.arange(actor.dof_start, actor.dof_start + n)
            if bodies.intersection(actor.body_indices):
                masters = np.unique(master[block])
                transform = (master[block, None] == masters) * ratio[block, None]
                self.actor_blocks.append((actor, masters, transform, local_start, body_start))
            local_start += n
            body_start += nb
        self.rigid_ids = [i for i, body in enumerate(rigid.body_indices) if body in bodies]
        self.size = len(master)
        self.dtype = k.numpy_dtype
        # Model anchors are authored in FP32, even for a native FP64 step.
        self.tolerance = 5e-7 if self.dtype == np.float32 else 5e-8
        self.rhs = wp.zeros(self.size, dtype=k.dtype, device=k.device)
        self.full_force = wp.zeros_like(self.rhs)
        self.full_magnitude = wp.zeros_like(self.rhs)
        self.failure = None
        self.solution = wp.zeros_like(self.rhs)
        self.response = wp.zeros_like(self.rhs)
        self.loads = {}
        self.geometry = {}
        self.geometric_count = 3 * len(self.groups)
        self.dlambda = np.zeros(
            self.geometric_count + (len(scalar.rows) if scalar is not None else 0), dtype=self.dtype
        )
        self.distance = (
            distance.DistanceLimits(rows, self.groups, len(self.dlambda), self.model) if distance_joints else None
        )

    def evaluate(self, state):
        if not self.rows:
            return np.empty((0, 3), dtype=self.dtype), np.empty((0, self.size), dtype=self.dtype)
        k, r = self.k, self.rigid
        h = state._monolithic_coupled
        c, rotation = h.rigid_com, h.rigid_rotation
        wp.launch(
            _points,
            self.points.size,
            [self.kinds, self.indices, self.anchors, k.poses, c, rotation, r.local_com, self.points],
            device=k.device,
        )
        wp.launch(
            _columns,
            self.ends.size,
            [
                self.ends,
                self.entries,
                self.kinds,
                self.indices,
                self.points,
                self.point_index,
                k.com,
                k.jt,
                k.jw,
                c,
                self.columns,
            ],
            device=k.device,
        )
        points = self.points.numpy().reshape(-1, 2, 3)
        jac = np.zeros((len(self.rows), self.size, 3), dtype=self.dtype)
        np.add.at(jac, self.indices_host, self.weights[:, None] * self.columns.numpy())
        gap = points[:, 0] - points[:, 1]
        if self.distance is not None:
            self.distance.transform(gap, jac, state)
        if self.welds:
            angular_gap, angular_jac = self.rotation_rows(state)
            for j, matrix in self.linear_maps.items():
                gap[j] = matrix @ gap[j]
                jac[j] = jac[j] @ matrix.T
            gap, jac = np.concatenate((gap, angular_gap)), np.concatenate((jac, angular_jac))
        return gap[self.groups], jac[self.groups].transpose(0, 2, 1).reshape(len(self.groups) * 3, self.size)

    def rotation_rows(self, state):
        # Normalize each positive torquescale row into angular units. Hard equality and the world
        # reaction are invariant to that scaling. Zero torquescale has no rotational rows.
        k = self.k
        poses, rigid = k.poses.numpy(), state._monolithic_coupled.rigid_rotation.numpy()

        def orientation(b):
            if b < 0:
                return wp.quatd(0.0, 0.0, 0.0, 1.0)
            if b in self.rigid_map:
                return wp.quatd(rigid[self.rigid_map[b]])
            return wp.quatd(poses[self.support[b][0], 3:])

        jw = k.jw.numpy().reshape(-1, 3)
        angular = np.zeros((len(self.end_ids), 3), dtype=self.dtype)
        art = self.kind_ids[self.end_ids] == 0
        angular[art] = jw[self.col_ids[art]]
        rot = ~art & (self.col_ids >= 3)
        angular[rot] = np.eye(3)[self.col_ids[rot] - 3]
        self.angular_columns = angular
        self.couple_maps = np.zeros((len(self.welds), 3, 3), dtype=self.dtype)
        self.linear_maps = {}
        gaps = np.empty((len(self.welds), 3), dtype=self.dtype)
        jac = np.zeros((len(self.welds), self.size, 3), dtype=self.dtype)
        for i, j in enumerate(self.welds):
            row = self.rows[j]
            a, b = [
                wp.normalize(orientation(body) * wp.quatd(frame))
                for body, frame in zip(row.bodies, row.frames, strict=True)
            ]
            q = np.asarray(wp.normalize(wp.quat_inverse(b) * a), dtype=float)
            if q[3] < 0:
                q = -q
            v, w = q[:3], q[3]
            skew = np.cross(np.eye(3), v)
            # d(2 vec(q)) = (wI - [v]x) R_B^T (omega_A - omega_B).
            rot_b = np.asarray(wp.quat_to_matrix(b), dtype=float).reshape(3, 3)
            matrix = (w * np.eye(3) - skew) @ rot_b.T
            gaps[i] = 2 * v
            if row.d6 is not None:
                rot_a = np.asarray(wp.quat_to_matrix(a), dtype=float).reshape(3, 3)
                if len(row.d6.linear):
                    self.linear_maps[j] = row.d6.linear_normal @ rot_a.T
                axes = row.d6.angular
                if len(axes) == 2:
                    # For R=R(e0,t0)R(e1,t1), e0 dot R e1 is invariant.
                    first, last = axes
                    m = rot_a.T @ rot_b @ last
                    gaps[i] = (first @ (m - last), 0.0, 0.0)
                    matrix = np.zeros((3, 3))
                    matrix[0] = np.cross(first, m) @ rot_a.T
                elif len(axes) == 3:
                    gaps[i] = 0
                    matrix = np.zeros((3, 3))
            single_axis = row.d6.angular[0] if row.d6 is not None and len(row.d6.angular) == 1 else row.axis
            if single_axis is not None:
                rot_a = np.asarray(wp.quat_to_matrix(a), dtype=float).reshape(3, 3)
                e = np.asarray(single_axis)
                if row.motion == JointType.PRISMATIC:
                    self.linear_maps[j] = (np.eye(3) - np.outer(e, e)) @ rot_a.T
                else:
                    # Two swing coordinates in the parent frame. Stereographic projection
                    # distinguishes a reversed hinge axis from an assembled hinge.
                    m = rot_a.T @ rot_b @ e
                    denom = 1 + e @ m
                    if denom < 1e-10:
                        raise _ReversedHingeAxes(f"Reversed hinge axes for {row.source}")
                    cross = np.cross(e, m)
                    gaps[i] = 2 * cross / denom
                    dm = np.cross(np.eye(3), m) @ rot_a.T
                    matrix = 2 * (np.cross(np.eye(3), e) - np.outer(cross, e) / denom) @ dm / denom
            self.couple_maps[i] = matrix.T
            selected = self.indices_host[0] == j
            np.add.at(
                jac[i], self.indices_host[1][selected], self.weights[selected, None] * (angular[selected] @ matrix.T)
            )
        return gaps, jac

    def check_control(self, control):
        if self.distance_dofs.size and np.any(control.joint_f.numpy()[self.distance_dofs]):
            raise ValueError("Passive DISTANCE loop does not support joint_f")
        if self.loop_dofs.size and np.any(control.joint_f.numpy()[self.loop_dofs]):
            raise ValueError(f"Passive loop joint does not support joint_f on joints {self.loop_joints}")

    def native_velocity(self, state):
        v = np.zeros(self.size)
        if self.k.count:
            v[self.q_rows] = self.k.gather_qd(state).numpy()
        if self.rigid.count:
            h = state._monolithic_coupled
            v[self.rigid.rows_numpy] = np.column_stack((h.rigid_v_com.numpy(), h.rigid_omega.numpy()))
        return v

    def reset(self, state):
        if self.distance is not None:
            self.distance.segment_start = None
        self.k.evaluate_state(state)
        gap, jac = self.evaluate(state)
        speed = (jac @ self.native_velocity(state)).reshape(-1, 3)
        if self.distance is not None:
            mask = self.distance.unilateral[: self.geometric_count].reshape(-1, 3)
            speed[mask] = np.where(gap[mask] >= -self.tolerance, np.maximum(0, speed[mask]), 0)
            gap[mask] = np.maximum(0, gap[mask])
            state._monolithic_coupled.distance_normal.assign(self.distance.normals)
            self.distance.publish_mirrors(self.model, state)
        groups = [*self.rows, *(self.rows[i] for i in self.welds)]
        for idx, g, v in zip(self.groups, gap, speed, strict=True):
            row = groups[idx]
            if np.max(abs(g)) > max(2e-7, self.tolerance) or np.max(abs(v)) > 2e-6:
                raise ValueError(f"Incompatible initial position or velocity for {row.source}: gap {g}, velocity {v}")
        if self.scalar is not None:
            self.scalar.check_state(state, max(2e-7, self.tolerance))
        self.publish_loop_coordinates(state)

    def publish_loop_coordinates(self, state):
        if not self.loop_data:
            return
        k = self.k
        h = state._monolithic_coupled
        poses = k.poses.numpy()
        jw = k.jw.numpy().reshape(-1, 3)
        velocity = self.native_velocity(state)
        rr, rw = h.rigid_rotation.numpy(), h.rigid_omega.numpy()
        host = {}

        def endpoint_data():
            # Read the endpoint points and Jacobian columns back once per publication.
            if not host:
                host["points"], host["columns"] = self.points.numpy(), self.columns.numpy()
            return host["points"], host["columns"]

        def orientation_and_rate(body):
            if body < 0:
                return wp.quatd(0.0, 0.0, 0.0, 1.0), np.zeros(3)
            if body in self.rigid_map:
                i = self.rigid_map[body]
                return wp.quatd(rr[i]), rw[i]
            i, cols = self.support[body]
            w = sum((jw[col] * velocity[d] for d, col in cols), start=np.zeros(3))
            return wp.quatd(poses[i, 3:]), w

        q, v = state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()
        for i, p, c, xp, xc, qs, vs in self.loop_data:
            rp, wp_world = orientation_and_rate(p)
            rc, wc_world = orientation_and_rate(c)
            ra = wp.normalize(rp * wp.quatd(xp[3:]))
            rel = np.asarray(wp.normalize(wp.quat_inverse(ra) * rc * wp.quatd(xc[3:])), dtype=float)
            row = self.rows[i]
            if row.d6 is not None:
                nl, na = len(row.d6.linear), len(row.d6.angular)
                inv_r = np.asarray(wp.quat_to_matrix(ra), dtype=float).reshape(3, 3).T
                if nl:
                    points, columns = endpoint_data()
                    pa, pb = points[2 * i : 2 * i + 2]
                    sel = self.indices_host[0] == i
                    relative = self.weights[sel, None] * columns[sel] * velocity[self.indices_host[1][sel], None]
                    inverse = np.linalg.pinv(row.d6.linear.T)
                    q[qs : qs + nl] = inverse @ inv_r @ (pb - pa)
                    v[vs : vs + nl] = -inverse @ inv_r @ relative.sum(axis=0)
                try:
                    angles, rates = row.d6.rotation_coordinates(
                        rel, q[qs + nl : qs + nl + na], inv_r @ (wc_world - wp_world)
                    )
                except ValueError as error:
                    raise ValueError(f"{row.source}: {error}") from error
                q[qs + nl : qs + nl + na] = angles
                v[vs + nl : vs + nl + na] = rates
                continue
            if row.axis is not None:
                axis = np.asarray(row.axis)
                world_axis = np.asarray(wp.quat_rotate(ra, wp.vec3d(axis)))
                if row.motion == JointType.PRISMATIC:
                    points, columns = endpoint_data()
                    pa, pb = points[2 * i : 2 * i + 2]
                    q[qs] = world_axis @ (pb - pa)
                    sel = self.indices_host[0] == i
                    relative = self.weights[sel, None] * columns[sel] * velocity[self.indices_host[1][sel], None]
                    v[vs] = -world_axis @ relative.sum(axis=0)
                else:
                    angle = 2 * np.arctan2(axis @ rel[:3], rel[3])
                    q[qs] += (angle - q[qs] + np.pi) % (2 * np.pi) - np.pi
                    v[vs] = world_axis @ (wc_world - wp_world)
                continue
            if rel @ q[qs : qs + 4] < 0:
                rel = -rel
            q[qs : qs + 4] = rel
            v[vs : vs + 3] = np.asarray(wp.quat_rotate_inv(ra, wp.vec3d(wc_world - wp_world)), dtype=float)
        state.joint_q.assign(q)
        state.joint_qd.assign(v)

    def begin(self, accepted, trial, initial, dt):
        if self.distance is not None:
            self.distance.segment_start = None
            self.k.evaluate_state(initial)
            self.evaluate(initial)
            points = self.points.numpy().reshape(-1, 2, 3)
            ids = [i for i, _ in self.distance.rows]
            start = points[ids, 0] - points[ids, 1]
            speed = np.zeros((len(self.rows), 3), dtype=self.dtype)
            components = self.native_velocity(initial)[self.indices_host[1]] * self.weights
            np.add.at(speed, self.indices_host[0], components[:, None] * self.columns.numpy())
            self.distance.begin(start, start + dt * speed[ids], accepted, trial)
        self.geometry.clear()
        self.loads = {id(state): np.zeros_like(self.dlambda) for state in (accepted, trial)}
        self.dlambda.fill(0)

    def prepare_residual(self, state):
        try:
            c, jac = self.evaluate(state)
        except _ReversedHingeAxes as error:
            # A line-search trial may rotate a hinge loop onto its chart singularity; reject that state.
            raise _StepFailure(Status.NONLINEAR_STAGNATION, str(error)) from error
        c = c.ravel()
        if self.scalar is not None:
            gap, tangent = self.scalar.evaluate(state)
            c, jac = np.concatenate((c, gap)), np.vstack((jac, tangent))
        self.geometry[id(state)] = c, jac
        force, magnitude = self.project_load(self.loads[id(state)], magnitude=True)
        self.full_force.assign(force)
        self.full_magnitude.assign(magnitude)

    def project_load(self, load, magnitude=False):
        """Return ``J^T load`` on the raw rows.

        With ``magnitude``, also return each row's rounding magnitude ``sum |J_ij load_j|`` over the
        individual products. Endpoint terms cancel on rows shared by both ends of a same-tree loop,
        and the components of one endpoint's product cancel when its lever arm is parallel to the
        force; ``|J^T load|`` would then understate the rounding error of the summed row.
        """
        force = np.zeros(self.size, dtype=self.dtype)
        absolute = np.zeros_like(force) if magnitude else None
        if self.scalar is not None:
            self.scalar.add_load(force, load[self.geometric_count :], absolute)
        if self.rows:
            load = load[: self.geometric_count]
            multipliers = self.world_forces(load)[self.indices_host[0]]
            columns = self.columns.numpy()
            np.add.at(force, self.raw_rows, self.signs * np.einsum("ij,ij->i", columns, multipliers))
            if magnitude:
                np.add.at(absolute, self.raw_rows, np.abs(columns * multipliers).sum(axis=1))
            if self.welds:
                couples = self.world_couples(load)[self.indices_host[0]]
                contribution = self.signs * np.einsum("ij,ij->i", self.angular_columns, couples)
                np.add.at(force, self.raw_rows, contribution)
                if magnitude:
                    np.add.at(absolute, self.raw_rows, np.abs(self.angular_columns * couples).sum(axis=1))
        return (force, absolute) if magnitude else force

    def expand_load(self, load):
        expanded = np.zeros((len(self.rows) + len(self.welds), 3), dtype=self.dtype)
        expanded[self.groups] = load.reshape(-1, 3)
        return expanded

    def world_forces(self, load):
        expanded = self.expand_load(load)
        forces = expanded[: len(self.rows)].copy()
        if self.distance is not None:
            self.distance.forces(expanded, forces)
        if self.welds:
            for j, matrix in self.linear_maps.items():
                forces[j] = matrix.T @ forces[j]
        return forces

    def world_couples(self, load):
        result = np.zeros((len(self.rows), 3), dtype=self.dtype)
        if self.welds:
            result[self.welds] = np.einsum("nij,nj->ni", self.couple_maps, self.expand_load(load)[len(self.rows) :])
        return result

    def add_residual(self, residual, magnitude):
        wp.launch(
            _add_full_force,
            self.size,
            [self.full_force, self.full_magnitude, residual, magnitude],
            device=self.k.device,
        )

    def feasibility(self, state):
        c = self.geometry[id(state)][0]
        if self.distance is not None:
            c = self.distance.violation(c, self.loads[id(state)])
        return np.max(np.abs(c), initial=0.0) / self.tolerance

    def trial(self, accepted, trial, alpha):
        if self.distance is not None:
            self.distance.planes[id(trial)] = self.distance.planes[id(accepted)].copy()
        self.loads[id(trial)][:] = self.loads[id(accepted)] + alpha * self.dlambda

    def constrain(self, solver, scale, pcg, residual, limits):
        """Eliminate the physical direction using the same regularized SPD operator as the free step.

        Returns False, with the cause in ``self.failure``, when this regularization cannot give a
        constrained direction; the caller then tries the next regularization.
        """
        self.failure = None
        c, jac = self.geometry[id(solver._accepted)]
        if not len(c):
            return True
        d = solver._delta.numpy().copy()
        diag = scale.numpy()
        columns = np.zeros_like(jac.T)
        relative = min(pcg.linear_tolerance, 2e-6 if self.dtype == np.float32 else 1e-10)
        for i, row in enumerate(jac):
            if not np.any(row):
                continue
            rhs = diag * row
            target = float(relative * np.linalg.norm(rhs))
            cfg = replace(
                pcg,
                linear_tolerance=relative,
                linear_absolute_tolerance=target,
                group_norm_limits=(target,) * len(solver._problem.blocks),
            )
            self.rhs.assign(rhs)
            result = solver._linear.solve_pcg(
                self.rhs,
                self.solution,
                generation=solver._generation,
                warm_start=MonolithicPcgWarmStart.ZERO,
                config=cfg,
                delta=self.response,
            )
            solver._metrics["linear_iterations"] += result.iterations
            solver._metrics["linear_scheduled_slots"] += result.scheduled_slots
            solver._metrics["preconditioner_applications"] += result.preconditioner_applications
            if not result.output_valid or result.status.value != 0:
                self.failure = f"constraint_column_pcg: {result.status.name} on constraint row {i} ({self.sources()})"
                return False
            columns[:, i] = self.response.numpy()
        # Solve only the range of the constraint matrix. The minimum-norm multiplier
        # gives zero reaction along unsupported axes of a parallel-slider connection.
        schur = jac.astype(np.float64) @ columns.astype(np.float64)
        rhs = c + jac @ d
        try:
            if self.distance is None:
                multiplier = _schur_direction(jac, schur, rhs, self.dtype)
                remaining = rhs - schur @ multiplier
            else:
                old = self.loads[id(solver._accepted)]
                total = distance.mixed_schur(
                    jac,
                    schur,
                    rhs + schur @ old,
                    self.distance.unilateral,
                    np.ones(len(rhs), dtype=bool),
                    self.dtype,
                    self.tolerance,
                    _schur_direction,
                )
                multiplier = total - old
                remaining = self.distance.violation(rhs - schur @ multiplier, total)
        except np.linalg.LinAlgError as exc:
            # LinAlgError subclasses ValueError, so it must be caught first. A Schur complement
            # that does not factor under this regularization is retried with the next one.
            self.failure = f"constraint_schur_factorization: {exc} ({self.sources()})"
            return False
        except ValueError as exc:
            raise _StepFailure(solver.Status.NONLINEAR_STAGNATION, f"Incompatible hard constraints: {exc}") from exc
        if np.max(abs(remaining), initial=0.0) > max(
            self.tolerance, 128 * np.finfo(self.dtype).eps * np.linalg.norm(rhs)
        ):
            raise _StepFailure(
                solver.Status.NONLINEAR_STAGNATION, f"Incompatible hard constraint rows: {self.sources()}"
            )
        self.dlambda[:] = multiplier
        solver._delta.assign(d - columns @ multiplier)
        # Recheck the regularized primal system with the multiplier load included.
        reaction = jac.T @ self.dlambda
        self.rhs.assign(residual.numpy() + reaction)
        error = solver._physical_linear_error(None, solver._delta, self.rhs, scale, device_result=True)
        norms = solver._problem.posterior_norms(error)
        missed = [
            name
            for (name, _), row in zip(solver._problem.blocks, norms, strict=True)
            if not row[0] <= max(limits[name], 128 * np.finfo(self.dtype).eps * row[2])
        ]
        if missed:
            self.failure = f"constraint_posterior: blocks {missed} ({self.sources()})"
        return not missed

    def sources(self):
        """Names of every hard constraint row, for failure messages."""
        return ", ".join([r.source for r in self.rows] + (list(self.scalar.sources) if self.scalar else []))

    def velocity_projection(self, solver, state):
        """Project the endpoint twist in the mechanical mass metric and return the B-end impulse."""
        k, rigid = solver._kinematics, solver._rigid
        hist = state._monolithic_coupled
        gap, g = self.geometry[id(state)]
        v = self.native_velocity(state)
        local = v[self.q_rows]
        gap_rate = g @ v
        impulse = np.zeros(len(g))
        if np.max(abs(gap_rate), initial=0.0) < (2e-7 if self.dtype == np.float32 else 1e-12):
            return impulse
        # Invert one mass block per participating actor. The Schur matrix alone
        # couples actors. A same-tree affine transmission reduces both M and G.
        inv_g = np.zeros((self.size, len(g)))
        jt, jw = k.jt.numpy().reshape(-1, 3), k.jw.numpy().reshape(-1, 3)
        starts = k.jac_offsets.numpy()
        rotations, second, masses = k.rotations.numpy(), k.second.numpy(), k.mass.numpy()
        armature = k.values["joint_armature"]
        body_jac = []
        for actor, masters, transform, s, b in self.actor_blocks:
            n, nb = actor.dof_count, len(actor.body_indices)
            trans = jt[starts[b] : starts[b + nb]].reshape(nb, n, 3).transpose(0, 2, 1)
            angular = jw[starts[b] : starts[b + nb]].reshape(nb, n, 3).transpose(0, 2, 1)
            m = np.diag(armature[s : s + n].astype(float))
            for j in range(nb):
                inertia = np.eye(3) * np.trace(second[b + j]) - second[b + j]
                wr = rotations[b + j].T @ angular[j]
                m += masses[b + j] * trans[j].T @ trans[j] + wr.T @ inertia @ wr
            inv_g[masters] = np.linalg.solve(transform.T @ m @ transform, g[:, masters].T)
            body_jac.append((trans, angular, m))
        for i in self.rigid_ids:
            ids = rigid.rows_numpy[i]
            sec = rigid.second.numpy()[i]
            rot = np.asarray(wp.quat_to_matrix(wp.quatd(hist.rigid_rotation.numpy()[i])), dtype=float).reshape(3, 3)
            inertia = rot @ (np.eye(3) * np.trace(sec) - sec) @ rot.T
            inv_g[ids[:3]] = g[:, ids[:3]].T / rigid.mass.numpy()[i]
            inv_g[ids[3:]] = np.linalg.solve(inertia, g[:, ids[3:]].T)
        schur = g @ inv_g
        if self.distance is None:
            try:
                impulse = _schur_direction(g, schur, gap_rate, self.dtype)
            except np.linalg.LinAlgError as exc:
                raise _StepFailure(
                    solver.Status.NONLINEAR_STAGNATION, f"Hard constraint velocity projection: {exc} ({self.sources()})"
                ) from exc
        else:
            available = ~self.distance.unilateral | (gap >= -self.tolerance)
            try:
                impulse = distance.mixed_schur(
                    g,
                    schur,
                    gap_rate,
                    self.distance.unilateral,
                    available,
                    self.dtype,
                    2e-7 if self.dtype == np.float32 else 1e-11,
                    _schur_direction,
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                raise _StepFailure(
                    solver.Status.NONLINEAR_STAGNATION, f"Inconsistent distance endpoint velocities: {exc}"
                ) from exc
        dv = -inv_g @ impulse
        remaining = gap_rate + g @ dv
        if self.distance is not None:
            remaining = np.where(available, self.distance.violation(remaining, impulse), 0)
        if np.max(abs(remaining), initial=0.0) > (2e-6 if self.dtype == np.float32 else 1e-9):
            raise _StepFailure(solver.Status.NONLINEAR_STAGNATION, "Inconsistent hard constraint endpoint velocities")
        full_impulse = self.project_load(impulse) if solver._mimic is not None else None
        local_delta = np.zeros_like(local)
        link_v, link_w = np.zeros((k.bodies, 3)), np.zeros((k.bodies, 3))
        for (actor, masters, transform, s, b), (trans, angular, m) in zip(self.actor_blocks, body_jac, strict=True):
            delta = transform @ dv[masters]
            n, nb = actor.dof_count, len(actor.body_indices)
            local_delta[s : s + n] = delta
            if full_impulse is not None:
                full_impulse[actor.dof_start : actor.dof_start + n] += m @ delta
            link_v[b : b + nb], link_w[b : b + nb] = trans @ delta, angular @ delta
        if full_impulse is not None:
            solver._mimic.raw.assign(solver._mimic.raw.numpy() + full_impulse / solver._dt)
        self.apply_impulse(solver, state, local_delta, link_v, link_w, dv)
        return impulse

    def apply_impulse(self, solver, state, local, link_v, link_w, delta):
        k, r = solver._kinematics, solver._rigid
        hist = state._monolithic_coupled
        dt = solver._dt

        def add_history(prefix, dv, dw):
            if not len(dv):
                return
            va = getattr(hist, prefix + "_v_com" if prefix != "joint" else "joint_v")
            wa, sa = getattr(hist, prefix + "_omega"), getattr(hist, prefix + "_vsym")
            va.assign(va.numpy() + dv)
            omega = wa.numpy() + dw
            ids = np.flatnonzero(np.any(dw != 0, axis=1))
            if len(ids):
                w = omega[ids]
                ww = np.sum(w * w, axis=1)
                if np.any(dt * dt * ww >= 1):
                    raise _StepFailure(
                        solver.Status.NONLINEAR_STAGNATION, "Constraint impulse left the angular velocity domain"
                    )
                sym = (np.eye(3) * ww[:, None, None] - w[:, :, None] * w[:, None, :]) * (
                    dt / (1 + np.sqrt(1 - dt * dt * ww))
                )[:, None, None]
                packed = sa.numpy().copy()
                packed[ids] = sym[:, (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]
                sa.assign(packed)
            wa.assign(omega)

        add_history("link", link_v, link_w)
        if r.count:
            rigid_delta = delta[r.rows_numpy]
            add_history("rigid", rigid_delta[:, :3], rigid_delta[:, 3:])
            r.publish(state)
        if k.count:
            jd, jw = wp.zeros_like(hist.joint_v), wp.zeros_like(hist.joint_omega)
            wp.launch(
                _initial_joint_rates,
                k.joints,
                [
                    k.types,
                    k.starts,
                    k.angular_start,
                    k.axes,
                    k.gather_q(state),
                    wp.array(local, dtype=k.dtype, device=k.device),
                    jd,
                    jw,
                ],
                device=k.device,
            )
            add_history("joint", jd.numpy(), jw.numpy())
            public = state.joint_qd.numpy().copy()
            public[k.dof_map.numpy()] += local
            state.joint_qd.assign(public)
            solver._floating.publish(state)
            k.evaluate_state(state, publish=True)

    def publish(self, solver, state):
        impulse = self.velocity_projection(solver, state)
        try:
            self.publish_loop_coordinates(state)
        except ValueError as error:
            raise _StepFailure(solver.Status.NONLINEAR_STAGNATION, str(error)) from error
        load = self.loads[id(state)] + impulse / solver._dt
        if self.scalar is not None:
            state._monolithic_coupled.scalar_force.assign(load[self.geometric_count :])
        load = load[: self.geometric_count]
        state._monolithic_coupled.connection_force.assign(self.world_forces(load))
        if self.distance is not None:
            state._monolithic_coupled.distance_normal.assign(self.distance.normals)
            self.distance.publish_mirrors(self.model, state)
        if self.has_weld:
            state._monolithic_coupled.connection_torque.assign(self.world_couples(load))


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, quat, transform in (
        (wp.float32, wp.vec3f, wp.quatf, wp.transformf),
        (wp.float64, wp.vec3d, wp.quatd, wp.transformd),
    ):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        vectors2d = wp.array2d[vector]
        wp.overload(
            _points,
            {
                "anchor": vectors,
                "poses": wp.array[transform],
                "rigid_com": vectors,
                "rigid_rotation": wp.array[quat],
                "local_com": vectors,
                "points": vectors,
            },
        )
        wp.overload(
            _columns,
            {
                "points": vectors,
                "com": vectors,
                "jt": vectors2d,
                "jw": vectors2d,
                "rigid_com": vectors,
                "columns": vectors,
            },
        )
        wp.overload(_add_full_force, {"load": scalars, "absolute": scalars, "residual": scalars, "magnitude": scalars})


_declare_overloads()
