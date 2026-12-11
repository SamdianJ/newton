# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Parent-frame geometry and inverse coordinates of passive D6 loop joints."""

from dataclasses import dataclass

import numpy as np
import warp as wp

from .articulation import D6_AXIS_TOL, _initialize_d6_basis


@dataclass(frozen=True)
class D6Axes:
    linear: np.ndarray
    angular: np.ndarray
    linear_normal: np.ndarray

    @classmethod
    def from_model(cls, model, joint):
        start, end = model.joint_qd_start.numpy()[joint : joint + 2]
        nl, na = model.joint_dof_dim.numpy()[joint]
        axes = model.joint_axis.numpy()[start:end].astype(float)
        norms = np.linalg.norm(axes, axis=1)
        if (
            not 0 <= nl <= 3
            or not 0 <= na <= 3
            or nl + na != end - start
            or not np.isfinite(norms).all()
            or np.any(abs(norms - 1.0) > 1e-5)
        ):
            raise ValueError(f"Invalid D6 axes for joint {model.joint_label[joint]!r}")
        axes /= norms[:, None]
        linear, angular = axes[:nl], axes[nl:]
        for group in (linear, angular):
            if len(group) and np.linalg.matrix_rank(group, tol=D6_AXIS_TOL) != len(group):
                raise ValueError(f"D6 loop {model.joint_label[joint]!r} requires independent axes within each group")
        if na == 2:
            # Use the same device-side Newton basis as the open-chain joint. Its
            # matrix-to-quaternion branch matters for oblique authored axis pairs.
            device = model.joint_axis.device
            effective = wp.empty(2, dtype=wp.vec3d, device=device)
            starts = wp.array([0], dtype=int, device=device)
            dofs = wp.array([start + nl, start + nl + 1], dtype=int, device=device)
            wp.launch(_initialize_d6_basis, 1, [starts, dofs, model.joint_axis, effective], device=device)
            angular = effective.numpy()
        linear_normal = np.eye(3)
        if nl == 3:
            linear_normal.fill(0.0)
        elif nl:
            linear_normal -= linear.T @ np.linalg.pinv(linear.T)
        return cls(linear, angular, linear_normal)

    def rotation_coordinates(self, target, prior, omega):
        """Invert the intrinsic rotations on the branch nearest the last accepted angles."""
        axes = self.angular
        n = len(axes)
        if not n:
            return np.zeros(0), np.zeros(0)
        goal = wp.normalize(wp.quatd(target))
        first, last = axes[0], axes[-1]

        def twist(rotation, axis):
            q = np.asarray(rotation)
            return 2 * np.arctan2(axis @ q[:3], q[3])

        def around(axis, angle):
            return wp.quat_from_axis_angle(wp.vec3d(axis), wp.float64(angle))

        def signed_angle(axis, start, end):
            # Remove the components along the axis before comparing azimuths.
            return np.arctan2(axis @ np.cross(start, end), start @ end - (axis @ start) * (axis @ end))

        if n == 1:
            candidates = [[twist(goal, first)]]
        else:
            moved = np.asarray(wp.quat_rotate(goal, wp.vec3d(last)))
            if n == 2:
                q0 = signed_angle(first, last, moved)
                q1 = twist(wp.quat_inverse(around(first, q0)) * goal, last)
                candidates = [[q0, q1]]
            else:
                # In R = R0 R1 R2, first dot R last depends on the middle angle
                # alone. Both inverse branches are legal for oblique and left-handed axes.
                middle = axes[1]
                offset = (first @ middle) * (middle @ last)
                cosine, sine = first @ last - offset, first @ np.cross(middle, last)
                magnitude = np.hypot(cosine, sine)
                ratio = (first @ moved - offset) / magnitude
                if abs(ratio) > 1 + 8 * np.finfo(np.float32).eps:
                    raise ValueError("orientation outside the intrinsic rotation chart")
                phase = np.arctan2(sine, cosine)
                arc = np.arccos(np.clip(ratio, -1.0, 1.0))
                candidates = []
                for q1 in (phase + arc, phase - arc):
                    r1 = around(middle, q1)
                    ref = np.asarray(wp.quat_rotate(r1, wp.vec3d(last)))
                    q0 = signed_angle(first, ref, moved)
                    prefix = around(first, q0) * r1
                    q2 = twist(wp.quat_inverse(prefix) * goal, last)
                    candidates.append([q0, q1, q2])
        branches = prior + (np.asarray(candidates) - prior + np.pi) % (2 * np.pi) - np.pi
        angles = branches[np.argmin(np.linalg.norm(branches - prior, axis=1))]
        prefix = wp.quatd(0.0, 0.0, 0.0, 1.0)
        columns = []
        for axis, angle in zip(axes, angles, strict=True):
            columns.append(np.asarray(wp.quat_rotate(prefix, wp.vec3d(axis))))
            prefix = prefix * around(axis, angle)
        basis = np.column_stack(columns)
        rates, _, rank, _ = np.linalg.lstsq(basis, omega, rcond=D6_AXIS_TOL)
        if rank < n:
            raise ValueError("singular intrinsic rotation axes")
        return angles, rates
