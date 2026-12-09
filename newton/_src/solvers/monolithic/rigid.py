# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Batched native COM dynamics for single-body world-root FREE actors."""

from typing import Any

import numpy as np
import warp as wp

from ...sim import JointType
from .articulation import _inner
from .articulation_state import _initial_symmetric, _predict, _skew
from .convergence import abs3, axial_absolute
from .numeric_parameters import scalar_value
from .rigid_pose import _derive_steps, _predict_pose, _recover, _rotation_step, _trial

wp.set_module_options({"enable_backward": False})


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
            wp.atomic_max(has_torque, 0, 1)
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
                values = getattr(model, name).numpy()[self.dof_indices]
                if name in ("joint_limit_ke", "joint_limit_kd"):
                    values[model.joint_type.numpy()[joint_indices] == JointType.DISTANCE, 0] = 0
                if np.any(values != 0):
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
        self._torque_flag = wp.zeros(1, dtype=int, device=self.device)

    def validate_identity(self):
        for name, source in self._maps.items():
            if getattr(self, name) is not source or not np.array_equal(source.numpy(), self._map_values[name]):
                raise ValueError(f"Rigid mapping changed: {name}")
        for name, source in self.sources.items():
            if getattr(self.model, name) is not source or not np.array_equal(source.numpy(), self.values[name]):
                raise ValueError(f"Rigid contact eligibility changed: {name}")

    def initialize(self, state, h):
        history = state._monolithic_coupled
        q = state.joint_q.numpy()[self.coord_indices]
        if np.any(abs(np.linalg.norm(q[:, 3:], axis=1) - 1) > 1e-5):
            raise ValueError("FREE coordinates require unit quaternions")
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
        if np.any(h * np.linalg.norm(history.rigid_omega.numpy(), axis=1) >= 1):
            raise ValueError("Initial rigid angular velocity requires dt * |omega| < 1")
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

    def validate(self, state):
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

    def prepare(self, state, control, dt):
        if not self.count:
            return
        history = state._monolithic_coupled
        self._torque_flag.zero_()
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
                self._torque_flag,
            ],
            device=self.device,
        )
        self.has_torque = bool(self._torque_flag.numpy()[0])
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
        scalars3d = wp.array3d[dtype]
        wp.overload(_freeze_forces, {"mass": scalars, "force": vectors, "torque": vectors})
        wp.overload(
            _initialize,
            {
                "q": scalars,
                "qd": scalars,
                "xp": transforms,
                "xc": transforms,
                "local_com": vectors,
                "com": vectors,
                "rotation": quats,
                "v": vectors,
                "omega": vectors,
            },
        )
        wp.overload(_matrices, {"quats": quats, "rotations": matrices})
        wp.overload(
            _mirrors,
            {
                "com": vectors,
                "rotation": quats,
                "v": vectors,
                "omega": vectors,
                "xp": transforms,
                "xc": transforms,
                "local_com": vectors,
                "q": scalars2d,
                "qd": scalars2d,
                "poses": transforms,
            },
        )
        wp.overload(
            _publish,
            {
                "qlocal": scalars2d,
                "vlocal": scalars2d,
                "poses": transforms,
                "v": vectors,
                "omega": vectors,
                "q": scalars,
                "qd": scalars,
            },
        )
        wp.overload(_scatter_residual, {"local": scalars2d, "out": scalars})
        wp.overload(
            _scatter_tangent, {"b": scalars3d, "diagonal": scalars2d, "values": scalars, "out_diagonal": scalars}
        )
        # Step parameters (``*_arg``) are host scalars or one-element device arrays, see ``scalar_value``.
        for h in (dtype, scalars):
            wp.overload(
                _terms,
                {
                    "step": vectors,
                    "rotation_step": quats,
                    "rotation": quats,
                    "rotations": matrices,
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
                    "residual": scalars2d,
                    "absolute": scalars2d,
                    "b": scalars3d,
                    "diagonal": scalars2d,
                },
            )


_declare_overloads()
