# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Batched native COM dynamics for single-body world-root FREE actors."""

from typing import Any

import numpy as np
import warp as wp

from .articulation import _inner
from .articulation_state import _initial_symmetric, _predict, _skew
from .convergence import abs3, axial_absolute
from .numeric_parameters import scalar_value
from .rigid_pose import _derive_steps, _predict_pose, _recover, _rotation_step, _trial
from .world_fields import keep_first


@wp.kernel
def _freeze_forces(
    body_force: wp.array[wp.spatial_vector],
    joint_force: wp.array[float],
    gravity: wp.array[wp.vec3],
    worlds: wp.array[int],
    bodies: wp.array[int],
    dofs: wp.array[int],
    mass: wp.array[Any],
    force: wp.array[Any],
    torque: wp.array[Any],
    rigid_world: wp.array[int],
    has_torque: wp.array[int],
):
    i = wp.tid()
    body, dof = bodies[i], dofs[i]
    f, t = type(force[0])(), type(torque[0])()
    for axis in range(3):
        f[axis] = type(mass[0])(body_force[body][axis]) + type(mass[0])(joint_force[dof + axis])
        f[axis] += mass[i] * type(mass[0])(gravity[worlds[body]][axis])
        t[axis] = type(mass[0])(body_force[body][axis + 3]) + type(mass[0])(joint_force[dof + axis + 3])
        if t[axis] != type(mass[0])(0):
            wp.atomic_max(has_torque, rigid_world[i], 1)
    force[i] = f
    torque[i] = t


@wp.kernel
def _initialize(
    q: wp.array[Any],
    qd: wp.array[Any],
    qs: wp.array[int],
    vs: wp.array[int],
    xp: wp.array[Any],
    xc: wp.array[Any],
    local_com: wp.array[Any],
    com: wp.array[Any],
    rotation: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
):
    i = wp.tid()
    s, d = qs[i], vs[i]
    quat = wp.normalize(type(rotation[0])(q[s + 3], q[s + 4], q[s + 5], q[s + 6]))
    transform = xp[i] * type(xp[0])(type(com[0])(q[s], q[s + 1], q[s + 2]), quat) * wp.transform_inverse(xc[i])
    rotation[i] = wp.normalize(wp.transform_get_rotation(transform))
    com[i] = wp.transform_get_translation(transform) + wp.quat_rotate(rotation[i], local_com[i])
    parent_rotation = wp.transform_get_rotation(xp[i])
    v[i] = wp.quat_rotate(parent_rotation, type(com[0])(qd[d], qd[d + 1], qd[d + 2]))
    omega[i] = wp.quat_rotate(parent_rotation, type(com[0])(qd[d + 3], qd[d + 4], qd[d + 5]))


@wp.kernel
def _matrices(quats: wp.array[Any], rotations: wp.array[Any]):
    i = wp.tid()
    rotations[i] = wp.quat_to_matrix(quats[i])


@wp.kernel
def _mirrors(
    com: wp.array[Any],
    rotation: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
    xp: wp.array[Any],
    xc: wp.array[Any],
    local_com: wp.array[Any],
    q: wp.array2d[Any],
    qd: wp.array2d[Any],
    poses: wp.array[Any],
):
    i = wp.tid()
    poses[i] = type(xp[0])(com[i] - wp.quat_rotate(rotation[i], local_com[i]), rotation[i])
    free = wp.transform_inverse(xp[i]) * poses[i] * xc[i]
    p, r = wp.transform_get_translation(free), wp.normalize(wp.transform_get_rotation(free))
    linear = wp.quat_rotate_inv(wp.transform_get_rotation(xp[i]), v[i])
    angular = wp.quat_rotate_inv(wp.transform_get_rotation(xp[i]), omega[i])
    for j in range(3):
        q[i, j] = p[j]
        qd[i, j] = linear[j]
        qd[i, j + 3] = angular[j]
    for j in range(4):
        q[i, j + 3] = r[j]


@wp.kernel
def _publish(
    qlocal: wp.array2d[Any],
    vlocal: wp.array2d[Any],
    poses: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
    qs: wp.array[int],
    vs: wp.array[int],
    bodies: wp.array[int],
    q: wp.array[Any],
    qd: wp.array[Any],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    for j in range(7):
        q[qs[i] + j] = qlocal[i, j]
    for j in range(6):
        qd[vs[i] + j] = vlocal[i, j]
    p, r = wp.transform_get_translation(poses[i]), wp.transform_get_rotation(poses[i])
    body_q[bodies[i]] = wp.transform(wp.vec3(p), wp.quat(r))
    body_qd[bodies[i]] = wp.spatial_vector(wp.vec3(v[i]), wp.vec3(omega[i]))


@wp.kernel
def _terms(
    step: wp.array[Any],
    rotation_step: wp.array[Any],
    rotation: wp.array[Any],
    rotations: wp.array[Any],
    rn: wp.array[Any],
    step_t: wp.array[Any],
    step_r: wp.array[Any],
    predicted_r: wp.array[Any],
    mass: wp.array[Any],
    second: wp.array[Any],
    force: wp.array[Any],
    torque: wp.array[Any],
    h_arg: Any,
    tangent: bool,
    energy: wp.array[Any],
    residual: wp.array2d[Any],
    absolute: wp.array2d[Any],
    b: wp.array3d[Any],
    diagonal: wp.array2d[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    r = wp.quat_to_matrix(rotation[i])
    rotations[i] = r
    e = _rotation_step(rotation_step[i])
    # Differences from the prediction are formed between increments.
    dt, dr = step[i] - step_t[i], (e - step_r[i]) * rn[i]
    rs = dr * second[i]
    energy[i] = (mass[i] * wp.dot(dt, dt) + _inner(rs, dr)) / (type(h)(2.0) * h * h) - wp.dot(force[i], step[i])
    energy[i] = energy[i] + type(h)(0.5) * wp.trace(_skew(torque[i]) * e)
    a = rs * wp.transpose(r) / (h * h)
    rt = mass[i] * dt / (h * h) - force[i]
    rr = type(dt)(a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]) - torque[i]
    at = abs3(mass[i] * dt / (h * h)) + abs3(force[i])
    ar = axial_absolute(a) + abs3(torque[i])
    inertia = wp.trace(second[i]) * wp.identity(n=3, dtype=type(h)) - second[i]
    world = r * inertia * wp.transpose(r)
    for j in range(3):
        residual[i, j] = rt[j]
        residual[i, j + 3] = rr[j]
        absolute[i, j] = at[j]
        absolute[i, j + 3] = ar[j]
        diagonal[i, j] = mass[i] / (h * h)
        diagonal[i, j + 3] = world[j, j] / (h * h)
    if tangent:
        c = r * second[i] * wp.transpose(predicted_r[i])
        raw = (wp.trace(c) * wp.identity(n=3, dtype=type(h)) - (c + wp.transpose(c)) * type(h)(0.5)) / (h * h)
        vectors, values = wp.eig3(raw)
        positive = type(dt)(
            wp.max(values[0], type(h)(0.0)), wp.max(values[1], type(h)(0.0)), wp.max(values[2], type(h)(0.0))
        )
        projected = vectors * wp.diag(positive) * wp.transpose(vectors)
        for j in range(6):
            for k in range(6):
                value = type(h)(0.0)
                if j < 3 and k == j:
                    value = mass[i] / (h * h)
                elif j >= 3 and k >= 3:
                    value = projected[j - 3, k - 3]
                b[i, j, k] = value


@wp.kernel
def _scatter_residual(rows: wp.array2d[int], local: wp.array2d[Any], out: wp.array[Any]):
    i, j = wp.tid()
    out[rows[i, j]] = out[rows[i, j]] + local[i, j]


@wp.kernel
def _scatter_tangent(
    b: wp.array3d[Any],
    rows: wp.array2d[int],
    diagonal: wp.array2d[Any],
    offset: int,
    values: wp.array[Any],
    out_diagonal: wp.array[Any],
):
    i, j, k = wp.tid()
    values[offset + 36 * i + 6 * j + k] = b[i, j, k]
    if j == k:
        out_diagonal[rows[i, j]] = diagonal[i, j]


RIGID_STATE_MESSAGES = (
    "Invalid native rigid quaternion",
    "Invalid rigid discrete integration history",
    "Rigid pose changed; explicitly reset history",
    "FREE mirror disagrees with native rigid authority",
)
"""Failures of the rigid state validation, in the order they are checked and reported."""


@wp.func
def _close(value: Any, expected: Any, tolerance: Any):
    """``numpy.isclose(value, expected, rtol=tolerance, atol=tolerance)``.

    A NaN is close to nothing and an infinite ``expected`` only to itself.
    """
    if wp.isfinite(expected):
        return wp.abs(value - expected) <= tolerance + tolerance * wp.abs(expected)
    return value == expected


@wp.kernel
def _validate_state(
    rotation: wp.array[Any],
    com: wp.array[Any],
    bound_rotation: wp.array[Any],
    bound_com: wp.array[Any],
    vsym: wp.array2d[Any],
    omega: wp.array[Any],
    last_dt: wp.array[Any],
    force_valid: wp.array[int],
    mirror_q: wp.array2d[Any],
    mirror_v: wp.array2d[Any],
    joint_q: wp.array[Any],
    joint_qd: wp.array[Any],
    qs: wp.array[int],
    vs: wp.array[int],
    tolerance: Any,
    tolerance64: wp.float64,
    body_world: wp.array[int],
    flags: wp.array2d[int],
):
    """Check one rigid body's native state; flag each failed check in the body's world.

    The checks are those of :meth:`RigidObjective.validate_host`, in its order
    and arithmetic: every comparison is written so that a NaN fails where the
    host comparison fails.
    """
    i = wp.tid()
    w = body_world[i]
    one = type(tolerance)(1.0)
    # 0: unit quaternion.
    q = rotation[i]
    if wp.abs(wp.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) - one) > tolerance:
        wp.atomic_max(flags, w, 0, 1)
    # 1: a recovered discrete rate reconstructs an orthogonal relative rotation. Reset's forward
    # predictor uses the opposite sign. The products are taken in the state precision and the
    # orthogonality in double precision, as on the host.
    # The time step and the predictor's sign are those of the body's world.
    step = last_dt[w]
    if force_valid[w] != 0:
        step = -step
    wx, wy, wz = omega[i][0], omega[i][1], omega[i][2]
    relative = wp.mat33d(
        wp.float64(step * vsym[i, 0]),
        wp.float64(step * (vsym[i, 3] - wz)),
        wp.float64(step * (vsym[i, 4] + wy)),
        wp.float64(step * (vsym[i, 3] + wz)),
        wp.float64(step * vsym[i, 1]),
        wp.float64(step * (vsym[i, 5] - wx)),
        wp.float64(step * (vsym[i, 4] - wy)),
        wp.float64(step * (vsym[i, 5] + wx)),
        wp.float64(step * vsym[i, 2]),
    ) + wp.identity(n=3, dtype=wp.float64)
    product = relative * wp.transpose(relative)
    bound = tolerance64
    for a in range(3):
        for b in range(3):
            expected = wp.float64(0.0)
            if a == b:
                expected = wp.float64(1.0)
            if not (wp.abs(product[a, b] - expected) <= bound + bound * wp.abs(expected)):
                wp.atomic_max(flags, w, 1, 1)
    # 2: the native pose is the one the history was bound to, exactly.
    for a in range(3):
        if com[i][a] != bound_com[i][a]:
            wp.atomic_max(flags, w, 2, 1)
    for a in range(4):
        if rotation[i][a] != bound_rotation[i][a]:
            wp.atomic_max(flags, w, 2, 1)
    # 3: the FREE joint coordinates mirror the native pose. Quaternion signs encode the same
    # rotation; other native values remain bound exactly.
    dot = type(tolerance)(0.0)
    for a in range(3, 7):
        dot += joint_q[qs[i] + a] * mirror_q[i, a]
    sign = type(tolerance)(1.0)
    if dot < type(tolerance)(0.0):
        sign = type(tolerance)(-1.0)
    for a in range(7):
        expected_q = mirror_q[i, a]
        if a >= 3:
            expected_q = sign * expected_q
        if not _close(joint_q[qs[i] + a], expected_q, tolerance):
            wp.atomic_max(flags, w, 3, 1)
    for a in range(6):
        if not _close(joint_qd[vs[i] + a], mirror_v[i, a], tolerance):
            wp.atomic_max(flags, w, 3, 1)


class RigidObjective:
    """Own fixed rigid maps, native objective scratch and publication conversion."""

    def __init__(self, model, actors, *, dtype):
        self.model, self.device, self.dtype = model, model.device, dtype
        self.actors = tuple(a for a in actors.actors if a.kind == "rigid")
        self.count = len(self.actors)
        self.numpy_dtype = np.float64 if dtype == wp.float64 else np.float32
        self.vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        self.matrix = wp.mat33d if dtype == wp.float64 else wp.mat33
        self.transform = wp.transformd if dtype == wp.float64 else wp.transform
        self.quaternion = wp.quatd if dtype == wp.float64 else wp.quat
        self.body_indices = [a.body_indices[0] for a in self.actors]
        joint_indices = [a.joint_indices[0] for a in self.actors]
        self.coord_indices = np.array([a.coord_indices for a in self.actors], dtype=np.int32).reshape(-1, 7)
        self.dof_indices = np.array([a.dof_indices for a in self.actors], dtype=np.int32).reshape(-1, 6)
        self.rows_numpy = np.array([range(a.dof_start, a.dof_start + 6) for a in self.actors], dtype=np.int32).reshape(
            -1, 6
        )
        self.rows = wp.array(self.rows_numpy, dtype=int, device=self.device)
        self.qs = wp.array(self.coord_indices[:, 0], dtype=int, device=self.device)
        self.vs = wp.array(self.dof_indices[:, 0], dtype=int, device=self.device)
        self.bodies = wp.array(self.body_indices, dtype=int, device=self.device)
        self.sources = {}
        if self.count:
            for name in ("shape_flags", "shape_contact_pairs"):
                self.sources[name] = getattr(model, name)
            self.values = {name: value.numpy().copy() for name, value in self.sources.items()}
            for name in (
                "joint_target_ke",
                "joint_target_kd",
                "joint_limit_ke",
                "joint_limit_kd",
                "joint_friction",
                "joint_damping",
                "joint_armature",
            ):
                if np.any(getattr(model, name).numpy()[self.dof_indices] != 0):
                    raise ValueError(f"Unsupported FREE joint term: {name}")
        else:
            self.values = {}
        for name in ("joint_X_p", "joint_X_c"):
            value = getattr(model, name).numpy()[joint_indices].astype(self.numpy_dtype)
            if self.count:
                norm = np.linalg.norm(value[:, 3:], axis=1)
                if not np.isfinite(value).all() or np.any(abs(norm - 1) > 1e-5):
                    raise ValueError("Rigid joint anchors require finite unit rotations")
                value[:, 3:] /= norm[:, None]
            setattr(
                self, "xp" if name == "joint_X_p" else "xc", wp.array(value, dtype=self.transform, device=self.device)
            )
        self.mass = wp.array(model.body_mass.numpy()[self.body_indices], dtype=dtype, device=self.device)
        self.local_com = wp.array(model.body_com.numpy()[self.body_indices], dtype=self.vector, device=self.device)
        inertia = model.body_inertia.numpy()[self.body_indices].astype(self.numpy_dtype)
        second = np.trace(inertia, axis1=1, axis2=2)[:, None, None] / 2 * np.eye(3) - inertia
        self.second = wp.array(second, dtype=self.matrix, device=self.device)
        # Step-start poses and the exact predicted increments h v and
        # step_r with R_p = (I + step_r) R_n.
        for name in ("tn", "predicted_t", "step_t", "force", "torque"):
            setattr(self, name, wp.zeros(self.count, dtype=self.vector, device=self.device))
        for name in ("rn", "predicted_r", "step_r", "rotations"):
            setattr(self, name, wp.zeros(self.count, dtype=self.matrix, device=self.device))
        self.quat_n = wp.zeros(self.count, dtype=self.quaternion, device=self.device)
        # Increments of states the solver does not own, derived from their poses.
        self.external_steps = (
            wp.zeros(self.count, dtype=self.vector, device=self.device),
            wp.zeros(self.count, dtype=self.quaternion, device=self.device),
        )
        self.energy = wp.zeros(self.count, dtype=dtype, device=self.device)
        self.residual = wp.zeros((self.count, 6), dtype=dtype, device=self.device)
        self.absolute = wp.zeros((self.count, 6), dtype=dtype, device=self.device)
        self.tangent = wp.zeros((self.count, 6, 6), dtype=dtype, device=self.device)
        self.diagonal = wp.zeros((self.count, 6), dtype=dtype, device=self.device)
        self.mirror_q = wp.zeros((self.count, 7), dtype=dtype, device=self.device)
        self.mirror_v = wp.zeros((self.count, 6), dtype=dtype, device=self.device)
        self.poses = wp.zeros(self.count, dtype=self.transform, device=self.device)
        self._maps = {name: getattr(self, name) for name in ("rows", "qs", "vs", "bodies")}
        self._map_values = {name: value.numpy().copy() for name, value in self._maps.items()}
        self.has_torque = False
        self.bind_worlds()

    def bind_worlds(self, partition=None):
        """Take the world of every rigid body from the state's partition.

        The owner of the states binds its partition. Rigid bodies used without
        states stand alone in one world.
        """
        if partition is None:
            self.world_count = 1
            self.world = wp.zeros(self.count, dtype=int, device=self.device)
        else:
            if partition.sizes.get("rigid") != self.count:
                raise ValueError(f"World partition does not hold the {self.count} rigid bodies")
            self.world_count, self.world = partition.count, partition.world("rigid")
        # Per world: the outcome of every check of the state validation, and whether a body carries a torque.
        self.state_flags = wp.zeros((self.world_count, len(RIGID_STATE_MESSAGES)), dtype=int, device=self.device)
        self._torque_flag = wp.zeros(self.world_count, dtype=int, device=self.device)

    def validate_identity(self):
        for name, source in self._maps.items():
            if getattr(self, name) is not source or not np.array_equal(source.numpy(), self._map_values[name]):
                raise ValueError(f"Rigid mapping changed: {name}")
        for name, source in self.sources.items():
            if getattr(self.model, name) is not source or not np.array_equal(source.numpy(), self.values[name]):
                raise ValueError(f"Rigid contact eligibility changed: {name}")

    def _refuse(self, bad, message, failures):
        """Raise ``message`` when a body is ``bad``; with ``failures``, keep it as the first failure of its world."""
        if not bad.any():
            return
        if failures is None:
            raise ValueError(message)
        worlds = set(self.world.numpy()[bad].tolist())
        keep_first(failures, [message if world in worlds else None for world in range(self.world_count)])

    def initialize(self, state, h, failures=None):
        """Set the native poses and rates of the bodies from their FREE coordinates.

        With ``failures`` (one entry per world), a world whose bodies fail a check keeps its first failure
        there instead of raising, and every body is initialized.
        """
        history = state._monolithic_coupled
        q = state.joint_q.numpy()[self.coord_indices]
        self._refuse(
            abs(np.linalg.norm(q[:, 3:], axis=1) - 1) > 1e-5, "FREE coordinates require unit quaternions", failures
        )
        wp.launch(
            _initialize,
            self.count,
            [
                state.joint_q,
                state.joint_qd,
                self.qs,
                self.vs,
                self.xp,
                self.xc,
                self.local_com,
                history.rigid_com,
                history.rigid_rotation,
                history.rigid_v_com,
                history.rigid_omega,
            ],
            device=self.device,
        )
        self._refuse(
            h * np.linalg.norm(history.rigid_omega.numpy(), axis=1) >= 1,
            "Initial rigid angular velocity requires dt * |omega| < 1",
            failures,
        )
        wp.launch(
            _initial_symmetric, self.count, [history.rigid_omega, self.dtype(h), history.rigid_vsym], device=self.device
        )
        self.publish(state)

    def mirrors(self, history):
        wp.launch(
            _mirrors,
            self.count,
            [
                history.rigid_com,
                history.rigid_rotation,
                history.rigid_v_com,
                history.rigid_omega,
                self.xp,
                self.xc,
                self.local_com,
                self.mirror_q,
                self.mirror_v,
                self.poses,
            ],
            device=self.device,
        )

    def publish(self, state):
        history = state._monolithic_coupled
        self.mirrors(history)
        wp.launch(
            _publish,
            self.count,
            [
                self.mirror_q,
                self.mirror_v,
                self.poses,
                history.rigid_v_com,
                history.rigid_omega,
                self.qs,
                self.vs,
                self.bodies,
                state.joint_q,
                state.joint_qd,
                state.body_q,
                state.body_qd,
            ],
            device=self.device,
        )

    def check_state(self, state):
        """Check every rigid body's native state on the device; the outcome is left in ``state_flags``."""
        history = state._monolithic_coupled
        tolerance = 1e-10 if self.dtype == wp.float64 else 1e-6
        self.mirrors(history)
        self.state_flags.zero_()
        wp.launch(
            _validate_state,
            self.count,
            [
                history.rigid_rotation,
                history.rigid_com,
                history.rigid_bound_rotation,
                history.rigid_bound_com,
                history.rigid_vsym,
                history.rigid_omega,
                history.last_dt,
                history.force_valid,
                self.mirror_q,
                self.mirror_v,
                state.joint_q,
                state.joint_qd,
                self.qs,
                self.vs,
                self.dtype(tolerance),
                wp.float64(tolerance),
                self.world,
                self.state_flags,
            ],
            device=self.device,
        )

    def validate(self, state):
        """Reject a rigid state that is not a bound, consistent native state.

        The checks run on the device and one read brings every world's outcome;
        the first failed check, in the order of ``RIGID_STATE_MESSAGES``, is raised.
        """
        self.check_state(state)
        self.report_state(self.state_flags.numpy())

    @staticmethod
    def report_state(flags):
        """Raise the first failure, in the order of the checks, for the flags of :meth:`check_state`."""
        failed = flags.any(axis=0)
        for index, message in enumerate(RIGID_STATE_MESSAGES):
            if failed[index]:
                raise ValueError(message)

    def validate_host(self, state):
        """Validate the rigid state on the host, reading its arrays back.

        The reference of the device check in :meth:`validate`.
        """
        history = state._monolithic_coupled
        tolerance = 1e-10 if self.dtype == wp.float64 else 1e-6
        if np.any(abs(np.linalg.norm(history.rigid_rotation.numpy(), axis=1) - 1) > tolerance):
            raise ValueError("Invalid native rigid quaternion")
        # A recovered discrete rate reconstructs an orthogonal relative
        # rotation. Reset's forward predictor uses the opposite sign.
        sym = history.rigid_vsym.numpy()
        omega = history.rigid_omega.numpy()
        rate = np.zeros((self.count, 3, 3), dtype=self.numpy_dtype)
        rate[:, 0, 0], rate[:, 1, 1], rate[:, 2, 2] = sym[:, 0], sym[:, 1], sym[:, 2]
        rate[:, 0, 1], rate[:, 1, 0] = sym[:, 3] - omega[:, 2], sym[:, 3] + omega[:, 2]
        rate[:, 0, 2], rate[:, 2, 0] = sym[:, 4] + omega[:, 1], sym[:, 4] - omega[:, 1]
        rate[:, 1, 2], rate[:, 2, 1] = sym[:, 5] - omega[:, 0], sym[:, 5] + omega[:, 0]
        sign = -1 if history.force_valid.numpy()[0] else 1
        relative = np.eye(3) + sign * history.last_dt.numpy()[0] * rate
        if not np.allclose(relative @ np.swapaxes(relative, 1, 2), np.eye(3), atol=tolerance, rtol=tolerance):
            raise ValueError("Invalid rigid discrete integration history")
        for name in ("com", "rotation"):
            if not np.array_equal(
                getattr(history, "rigid_" + name).numpy(), getattr(history, "rigid_bound_" + name).numpy()
            ):
                raise ValueError("Rigid pose changed; explicitly reset history")
        self.mirrors(history)
        q, expected = state.joint_q.numpy()[self.coord_indices], self.mirror_q.numpy()
        # Quaternion signs encode the same rotation; other native values remain bound exactly.
        if self.count:
            sign = np.where(np.sum(q[:, 3:] * expected[:, 3:], axis=1) < 0, -1, 1)
            expected[:, 3:] *= sign[:, None]
        if not np.allclose(q, expected, atol=tolerance, rtol=tolerance) or not np.allclose(
            state.joint_qd.numpy()[self.dof_indices], self.mirror_v.numpy(), atol=tolerance, rtol=tolerance
        ):
            raise ValueError("FREE mirror disagrees with native rigid authority")

    def freeze_forces(self, state, control):
        """Freeze the step's body wrenches; whether one carries a torque is left in ``_torque_flag``."""
        self._torque_flag.zero_()
        if not self.count:
            return
        wp.launch(
            _freeze_forces,
            self.count,
            [
                state.body_f,
                control.joint_f,
                self.model.gravity,
                self.model.body_world,
                self.bodies,
                self.vs,
                self.mass,
                self.force,
                self.torque,
                self.world,
                self._torque_flag,
            ],
            device=self.device,
        )

    def prepare(self, state, control, dt, *, torque=None):
        """Freeze the step's wrenches and predict the step from the bound history.

        ``torque`` is ``_torque_flag`` already read back after :meth:`freeze_forces`
        (the step reads it with its other inputs); without it the wrenches are
        frozen here and the flag is read (one read).
        """
        if not self.count:
            return
        if torque is None:
            self.freeze_forces(state, control)
            torque = self._torque_flag.numpy()
        self.has_torque = bool(torque.any())
        history = state._monolithic_coupled
        wp.copy(self.tn, history.rigid_com)
        wp.copy(self.quat_n, history.rigid_rotation)
        wp.launch(_matrices, self.count, [history.rigid_rotation, self.rn], device=self.device)
        wp.launch(
            _predict,
            self.count,
            [
                self.tn,
                self.rn,
                history.rigid_v_com,
                history.rigid_omega,
                history.rigid_vsym,
                self.dtype(dt),
                self.predicted_t,
                self.predicted_r,
                self.step_t,
                self.step_r,
            ],
            device=self.device,
        )

    def predict_pose(self, state_in, accepted, steps, dt, *, dt_buffer=None):
        """Initialize both translations and rotations without changing the inertial objective."""
        if self.count:
            history = accepted._monolithic_coupled
            wp.launch(
                _predict_pose,
                self.count,
                [
                    self.predicted_t,
                    self.step_t,
                    self.quat_n,
                    state_in._monolithic_coupled.rigid_omega,
                    (self.dtype(dt) if dt_buffer is None else dt_buffer),
                    history.rigid_com,
                    history.rigid_rotation,
                    *steps,
                ],
                device=self.device,
            )

    def derive_steps(self, state):
        """Return the increments of a state the solver does not own from its rounded pose."""
        history = state._monolithic_coupled
        if self.count:
            wp.launch(
                _derive_steps,
                self.count,
                [history.rigid_com, history.rigid_rotation, self.tn, self.quat_n, *self.external_steps],
                device=self.device,
            )
        return self.external_steps

    def evaluate(self, state, steps, dt, tangent, *, dt_buffer=None):
        if not self.count:
            return
        history = state._monolithic_coupled
        wp.launch(
            _terms,
            self.count,
            [
                *steps,
                history.rigid_rotation,
                self.rotations,
                self.rn,
                self.step_t,
                self.step_r,
                self.predicted_r,
                self.mass,
                self.second,
                self.force,
                self.torque,
                (self.dtype(dt) if dt_buffer is None else dt_buffer),
                tangent,
                self.energy,
                self.residual,
                self.absolute,
                self.tangent,
                self.diagonal,
            ],
            device=self.device,
        )

    def trial(self, source_steps, target, target_steps, direction, alpha, *, alpha_buffer=None):
        if not self.count:
            return
        b = target._monolithic_coupled
        wp.launch(
            _trial,
            self.count,
            [
                *source_steps,
                self.rows,
                direction,
                (self.dtype(alpha) if alpha_buffer is None else alpha_buffer),
                self.tn,
                self.quat_n,
                *target_steps,
                b.rigid_com,
                b.rigid_rotation,
            ],
            device=self.device,
        )

    def recover(self, state, steps, dt, *, dt_buffer=None):
        if not self.count:
            return
        history = state._monolithic_coupled
        wp.launch(
            _recover,
            self.count,
            [
                *steps,
                (self.dtype(dt) if dt_buffer is None else dt_buffer),
                history.rigid_v_com,
                history.rigid_omega,
                history.rigid_vsym,
            ],
            device=self.device,
        )
        self.publish(state)
