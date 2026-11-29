# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Radial hard constraints and their mixed equality/unilateral Schur solve."""

import numpy as np
import warp as wp


def bounds(model, joint):
    """Read the public first-axis limits, with negative values disabling a side."""
    offset = model.joint_qd_start.numpy()[joint]
    lower = float(model.joint_limit_lower.numpy()[offset])
    upper = float(model.joint_limit_upper.numpy()[offset])
    if np.isnan(lower) or np.isnan(upper) or np.isposinf(lower) or (upper >= 0 and lower > upper):
        raise ValueError(f"Invalid DISTANCE bounds for {model.joint_label[joint]!r}: {lower}, {upper}")
    return lower, upper


def mixed_schur(jac, schur, rhs, unilateral, available, dtype, tolerance, solve):
    """Solve equality rows and 0 <= lambda perpendicular to S lambda - rhs >= 0."""
    if not unilateral.any() and available.all():
        return solve(jac, schur, rhs, dtype)
    # Minimize (1/2) lambda.T S lambda - rhs.T lambda with unrestricted
    # equality multipliers and nonnegative unilateral multipliers. Starting
    # on the equality face permits nested and redundant distance bounds.
    active = available & ~unilateral
    load = np.zeros_like(rhs)
    eps = np.finfo(dtype).eps
    for _ in range(8 * (len(rhs) + 1) ** 2):
        ids = np.flatnonzero(active)
        trial = np.zeros_like(load)
        if ids.size:
            matrix = schur[np.ix_(ids, ids)]
            trial[ids] = solve(jac[ids], matrix, rhs[ids], dtype)
            delta = trial - load
            residual = rhs[ids] - matrix @ trial[ids]
            if np.linalg.norm(residual, ord=np.inf) > max(tolerance, 128 * eps * np.linalg.norm(rhs[ids])):
                # A rank-deficient active face can still admit a descent
                # direction in the null space of its Schur matrix. Move until
                # a multiplier hits zero, releasing the weaker inequality.
                basis, singular, _ = np.linalg.svd(jac[ids].astype(float), full_matrices=True)
                threshold = singular.max(initial=0.0) * 32 * eps
                null = basis[:, np.count_nonzero(singular > threshold) :]
                direction = null @ (null.T @ rhs[ids])
                delta.fill(0)
                delta[ids] = direction
                leaving = active & unilateral & (delta < -64 * eps * np.linalg.norm(delta))
                if not leaving.any():
                    raise ValueError("incompatible active distance or equality rows")
            else:
                leaving = active & unilateral & (trial < 0) & (delta < 0)
            if leaving.any():
                candidates = np.flatnonzero(leaving)
                steps = -load[candidates] / delta[candidates]
                chosen = np.argmin(steps)
                load += steps[chosen] * delta
                load[candidates[chosen]] = 0
                active[candidates[chosen]] = False
                continue
        load = trial
        error = rhs - schur @ load
        missing = available & ~active & (error > tolerance)
        if not missing.any():
            # Share a balanced reaction over identical tight bounds when the
            # minimum-norm solution also lies in the unilateral cone.
            tight = available & (active | (np.abs(error) <= tolerance))
            if np.any(tight & ~active):
                shared = solve(jac[tight], schur[np.ix_(tight, tight)], (schur @ load)[tight], dtype)
                if np.all(shared[unilateral[tight]] >= 0):
                    load[tight] = shared
            return load
        active[np.argmax(np.where(missing, error, -np.inf))] = True
    raise ValueError("distance active set failed to converge")


class DistanceLimits:
    """Keep distance channels in the endpoint slots, sharing the point and weld mass operator."""

    def __init__(self, rows, groups, count, model):
        self.rows = [(i, r) for i, r in enumerate(rows) if r.bounds is not None]
        self.unilateral = np.zeros(count, dtype=bool)
        self.maps = np.zeros((len(self.rows), 3, 3))
        self.normals = np.zeros((len(self.rows), 3))
        self.segment_start = None
        self.planes = {}
        self.mirrors = []
        for index, r in self.rows:
            lo, hi = r.bounds
            if lo != hi and hi != 0:
                slot = int(np.flatnonzero(groups == index)[0])
                self.unilateral[3 * slot : 3 * slot + 2] = [lo > 0, 0 < hi < np.inf]
            qs, vs = model.joint_q_start.numpy()[r.joint], model.joint_qd_start.numpy()[r.joint]
            if not r.tree_distance:
                self.mirrors.append((int(qs), int(vs), r))

    @staticmethod
    def crossing_plane(start, end, lower):
        """Return the entry normal when a chord penetrates and passes its closest approach."""
        delta = np.asarray(end, dtype=float) - start
        square = delta @ delta
        along = start @ delta
        if square == 0 or not 0 < -along < square:
            return None
        closest = start - (along / square) * delta
        penetration = lower * lower - closest @ closest
        # Treat exactly tangent paths at the precision of the authored geometry.
        if penetration <= 8 * np.finfo(start.dtype).eps * lower * lower:
            return None
        entry = (-along - np.sqrt(square * penetration)) / square
        if entry < -8 * np.finfo(start.dtype).eps:
            return None
        normal = start + max(entry, 0.0) * delta
        return normal / np.linalg.norm(normal)

    def begin(self, start, predicted, accepted, trial):
        self.segment_start = start
        planes = {}
        for k, (_, row) in enumerate(self.rows):
            lower, upper = row.bounds
            if lower > 0 and lower != upper:
                normal = self.crossing_plane(start[k], predicted[k], lower)
                if normal is not None:
                    planes[k] = normal
        self.planes = {id(accepted): planes, id(trial): planes.copy()}

    def transform(self, gap, jac, state):
        old = state._monolithic_coupled.distance_normal.numpy()
        for k, (i, r) in enumerate(self.rows):
            delta = gap[i].copy()
            length = np.linalg.norm(delta)
            lo, hi = r.bounds
            normal = delta / length if length > 0 else old[k]
            self.normals[k] = normal
            if hi == 0:
                self.maps[k] = np.eye(3)
                continue
            if length == 0 and lo > 0 and not np.any(normal):
                raise ValueError(f"Indeterminate DISTANCE normal at coincident endpoints of {r.source}")
            local = np.zeros((3, 3))
            c = np.zeros(3)
            if lo == hi and lo > 0:
                c[0], local[0] = length - lo, normal
            else:
                if lo > 0:
                    c[0], local[0] = lo - length, -normal
                    if self.segment_start is not None:
                        planes = self.planes[id(state)]
                        if k not in planes:
                            hit = self.crossing_plane(self.segment_start[k], delta, lo)
                            if hit is not None:
                                planes[k] = hit
                        if k in planes:
                            # The end of a fast crossing slides on the plane
                            # tangent at first impact. The step-start point also
                            # lies outside this plane, so the full chord is safe.
                            entry = planes[k]
                            c[0], local[0] = lo - entry @ delta, -entry
                if 0 < hi < np.inf:
                    c[1], local[1] = length - hi, normal
            gap[i] = c
            jac[i] = jac[i] @ local.T
            self.maps[k] = local

    def violation(self, c, load):
        value = c.copy()
        free = self.unilateral & (load <= 0)
        value[free] = np.maximum(value[free], 0)
        return value

    def forces(self, load, output):
        for k, (i, _) in enumerate(self.rows):
            output[i] = self.maps[k].T @ load.reshape(-1, 3)[i]

    def measurements(self, model, state):
        """Measure radial displacement and velocity directly from accepted body poses and COM twists."""
        poses, velocities, com = state.body_q.numpy(), state.body_qd.numpy(), model.body_com.numpy()
        normal = state._monolithic_coupled.distance_normal.numpy().copy()
        force = state._monolithic_coupled.connection_force.numpy()
        length, speed, tension = np.empty((3, len(self.rows)), dtype=normal.dtype)

        def endpoint(body, anchor):
            if body < 0:
                return np.asarray(anchor, dtype=float), np.zeros(3)
            rotation = wp.quatd(poses[body, 3:])
            position = poses[body, :3] + np.asarray(wp.quat_rotate(rotation, wp.vec3d(anchor)))
            lever = np.asarray(wp.quat_rotate(rotation, wp.vec3d(anchor - com[body])))
            return position, velocities[body, :3] + np.cross(velocities[body, 3:], lever)

        for k, (i, row) in enumerate(self.rows):
            (a, va), (b, vb) = (endpoint(body, anchor) for body, anchor in zip(row.bodies, row.anchors, strict=True))
            length[k] = np.linalg.norm(a - b)
            speed[k] = (va - vb) @ normal[k]
            tension[k] = force[i] @ normal[k]
        return (
            tuple(row.source for _, row in self.rows),
            np.asarray([row.bounds for _, row in self.rows]),
            normal,
            length,
            speed,
            tension,
        )

    def publish_mirrors(self, model, state):
        """DISTANCE has a relative anchor transform and a parent-frame relative child-COM twist."""
        if not self.mirrors:
            return
        poses, vel = state.body_q.numpy(), state.body_qd.numpy()
        com = model.body_com.numpy()
        q, qd = state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()
        xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()

        def transform(x):
            return wp.transformd(wp.vec3d(x[:3]), wp.quatd(x[3:]))

        for qs, vs, r in self.mirrors:
            parent, child = r.bodies
            parent_pose = wp.transformd() if parent < 0 else transform(poses[parent])
            child_pose = transform(poses[child])
            anchor = wp.transform_multiply(parent_pose, transform(xp[r.joint]))
            child_anchor = wp.transform_multiply(child_pose, transform(xc[r.joint]))
            relative = wp.transform_multiply(wp.transform_inverse(anchor), child_anchor)
            q[qs : qs + 7] = np.asarray(relative)
            v, w = vel[child, :3].astype(float), vel[child, 3:].astype(float)
            if parent >= 0:
                offset = np.asarray(wp.transform_point(child_pose, wp.vec3d(com[child]))) - np.asarray(
                    wp.transform_point(parent_pose, wp.vec3d(com[parent]))
                )
                v -= vel[parent, :3] + np.cross(vel[parent, 3:], offset)
                w -= vel[parent, 3:]
            rotation = wp.quatd(anchor[3:])
            qd[vs : vs + 3] = np.asarray(wp.quat_rotate_inv(rotation, wp.vec3d(v)))
            qd[vs + 3 : vs + 6] = np.asarray(wp.quat_rotate_inv(rotation, wp.vec3d(w)))
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
