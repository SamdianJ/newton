# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Private, explicitly owned native-precision articulation integration history."""

from typing import Any

import numpy as np
import warp as wp

from ...sim import JointType, Model
from . import ball, state_checks
from .articulation import _packed_column
from .numeric_parameters import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.func
def _skew(v: Any):
    return wp.matrix(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0, shape=(3, 3), dtype=type(v[0]))


SYMMETRIC_ENTRIES = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
"""Matrix entry of each stored component of a symmetric rate (``_store_symmetric``)."""


@wp.func
def _store_symmetric(a: Any, values: wp.array2d[Any], i: int):
    values[i, 0] = a[0, 0]
    values[i, 1] = a[1, 1]
    values[i, 2] = a[2, 2]
    values[i, 3] = (a[0, 1] + a[1, 0]) * type(a[0, 0])(0.5)
    values[i, 4] = (a[0, 2] + a[2, 0]) * type(a[0, 0])(0.5)
    values[i, 5] = (a[1, 2] + a[2, 1]) * type(a[0, 0])(0.5)


@wp.func
def _load_symmetric(values: wp.array2d[Any], i: int):
    return wp.matrix(
        values[i, 0],
        values[i, 3],
        values[i, 4],
        values[i, 3],
        values[i, 1],
        values[i, 5],
        values[i, 4],
        values[i, 5],
        values[i, 2],
        shape=(3, 3),
        dtype=type(values[0, 0]),
    )


@wp.kernel
def _initial_link_rates(
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    body_dof_counts: wp.array[int],
    qd: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
):
    b = wp.tid()
    linear, angular = type(v[0])(0.0), type(v[0])(0.0)
    for local in range(body_dof_counts[b]):
        i = body_dof_starts[b] + local
        linear += _packed_column(jt, jac_offsets[b] + local) * qd[i]
        angular += _packed_column(jw, jac_offsets[b] + local) * qd[i]
    v[b] = linear
    omega[b] = angular


@wp.kernel
def _initial_joint_rates(
    types: wp.array[int],
    starts: wp.array[int],
    angular_start: wp.array[int],
    axes: wp.array[Any],
    q: wp.array[Any],
    qd: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
):
    j = wp.tid()
    v[j] = type(v[0])(0.0)
    omega[j] = type(v[0])(0.0)
    s = starts[j]
    if types[j] == JointType.REVOLUTE:
        omega[j] = axes[s] * qd[s]
    elif types[j] == JointType.D6:
        linear, angular = type(v[0])(0.0), type(v[0])(0.0)
        prefix = wp.quat_identity(dtype=q.dtype)
        for i in range(s, angular_start[j]):
            linear += axes[i] * qd[i]
        for i in range(angular_start[j], starts[j + 1]):
            angular += wp.quat_rotate(prefix, axes[i]) * qd[i]
            prefix = prefix * wp.quat_from_axis_angle(axes[i], q[i])
        v[j] = linear
        omega[j] = angular
    elif types[j] == JointType.BALL:
        omega[j] = ball.triplet(qd, s)
    elif types[j] == JointType.PRISMATIC:
        v[j] = axes[s] * qd[s]
    elif types[j] == JointType.FREE:
        # Rates refer to the child COM, in world axes for a root or parent-anchor axes internally.
        v[j] = type(v[0])(qd[s], qd[s + 1], qd[s + 2])
        omega[j] = type(v[0])(qd[s + 3], qd[s + 4], qd[s + 5])


@wp.kernel
def _initial_symmetric(omega: wp.array[Any], h: Any, sym: wp.array2d[Any]):
    i = wp.tid()
    cross = _skew(omega[i])
    value = h * (cross * cross) / (type(h)(1.0) + wp.sqrt(type(h)(1.0) - h * h * wp.dot(omega[i], omega[i])))
    _store_symmetric(value, sym, i)


@wp.func
def _store_rates(step: Any, e: Any, h: Any, i: int, v: wp.array[Any], omega: wp.array[Any], sym: wp.array2d[Any]):
    # R = (I + E) R_n, so (R - R_n) R^T = E (I + E)^T.
    v[i] = step / h
    a = e * wp.transpose(e + wp.identity(n=3, dtype=type(h))) / h
    omega[i] = type(step)(a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]) * type(h)(0.5)
    _store_symmetric(a, sym, i)


@wp.kernel
def _recover_step(
    step: wp.array[Any],
    rotation_step: wp.array[Any],
    h_arg: Any,
    v: wp.array[Any],
    omega: wp.array[Any],
    sym: wp.array2d[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    _store_rates(step[i], rotation_step[i], h, i, v, omega, sym)


@wp.kernel
def _predict(
    t: wp.array[Any],
    r: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
    sym: wp.array2d[Any],
    h_arg: Any,
    predicted_t: wp.array[Any],
    predicted_r: wp.array[Any],
    step_t: wp.array[Any],
    step_r: wp.array[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    # The predicted increments are kept exactly; R_p = (I + step_r) R_n.
    step_t[i] = h * v[i]
    step_r[i] = h * (_skew(omega[i]) + _load_symmetric(sym, i))
    predicted_t[i] = t[i] + step_t[i]
    predicted_r[i] = r[i] + step_r[i] * r[i]


class ArticulationState:
    """Allocate and validate the complete version-one private State schema."""

    namespace = "_monolithic_articulation"
    version = 1

    def __init__(self, kinematics):
        self.kinematics = kinematics
        self.dtype, self.vector = kinematics.dtype, kinematics.vector
        self.model, self.device = kinematics.model, kinematics.device
        j, b = kinematics.joints, kinematics.bodies
        self._validation_status = None
        self._checks = state_checks.Checks(self.device)
        self._validation_digest = wp.array(
            np.frombuffer(kinematics.digest, dtype=np.uint8), dtype=wp.uint8, device=self.device
        )
        self._graphs = None
        self.schema = {
            "joint_v": ((j,), self.vector),
            "joint_omega": ((j,), self.vector),
            "joint_vsym": ((j, 6), self.dtype),
            "link_v_com": ((b,), self.vector),
            "link_omega": ((b,), self.vector),
            "link_vsym": ((b, 6), self.dtype),
            "bound_q": ((self.model.joint_coord_count,), self.dtype),
            "bound_qd": ((self.model.joint_dof_count,), self.dtype),
            "last_dt": ((1,), self.dtype),
            "schema_version": ((1,), wp.int32),
            "valid": ((1,), wp.int32),
            "config_digest": ((32,), wp.uint8),
        }

    def create(self, *, dt, source=None):
        """Initialize from coordinates/rates, never silently inherit old history."""
        state = self.model.state()
        source = self.model if source is None else source
        self._copy_coordinates(state, source)
        if getattr(source, "body_f", None) is not None:
            wp.copy(state.body_f, source.body_f)
        history = Model.AttributeNamespace(self.namespace)
        for name, (shape, dtype) in self.schema.items():
            setattr(history, name, wp.zeros(shape, dtype=dtype, device=self.device))
        setattr(state, self.namespace, history)
        self._initialize_history(state, source)
        self.reset(state, dt=dt)
        return state

    def _initialize_history(self, state, source):
        """Initialize nonzero component history before the first reset."""

    def copy(self, source):
        """Allocate an exact continuation without applying initialization rules."""
        self.validate(source)
        return self._copy_unchecked(source)

    def _copy_unchecked(self, source):
        state = self.model.state()
        self._copy_coordinates(state, source)
        history = Model.AttributeNamespace(self.namespace)
        previous = getattr(source, self.namespace, None)
        for name in self.schema:
            value = getattr(previous, name, None)
            if not isinstance(value, wp.array):
                raise ValueError(f"Invalid articulation history schema: missing {name}")
            setattr(history, name, wp.clone(value))
        setattr(state, self.namespace, history)
        state.assign(source)
        return state

    def _copy_coordinates(self, state, source):
        for name in ("joint_q", "joint_qd"):
            setattr(state, name, wp.array(getattr(source, name).numpy(), dtype=self.dtype, device=self.device))

    def _particle_schema(self):
        return dict.fromkeys(("particle_q", "particle_qd", "particle_f"), ((0,), wp.vec3))

    def save_checkpoint(self, state, path):
        """Save standard arrays and the complete owned history without pickles."""
        history = self.validate(state)
        arrays = {name: value.numpy() for name, value in vars(state).items() if isinstance(value, wp.array)}
        arrays.update({"history." + name: getattr(history, name).numpy() for name in self.schema})
        np.savez(path, **arrays)

    def load_checkpoint(self, state, path):
        """Validate a complete checkpoint in scratch before replacing its target."""
        scratch = self.copy(state)
        arrays = {name: value for name, value in vars(scratch).items() if isinstance(value, wp.array)}
        arrays.update({"history." + name: getattr(getattr(scratch, self.namespace), name) for name in self.schema})
        with np.load(path, allow_pickle=False) as checkpoint:
            if set(checkpoint.files) != arrays.keys():
                raise ValueError("Checkpoint must contain complete articulation state and history")
            for name, array in arrays.items():
                value, expected = checkpoint[name], array.numpy()
                if value.shape != expected.shape or value.dtype != expected.dtype:
                    raise ValueError(f"Invalid checkpoint field: {name}")
                array.assign(value)
        self.validate(scratch)
        state.assign(scratch)

    def validate(self, state, *, bound=True, checks=None):
        """Reject incomplete, incompatible, nonfinite or externally edited states.

        The device checks are judged with ``checks`` (``state_checks.Checks``; inside its batch, when the batch
        ends) or after one read."""
        checks = self._checks if checks is None else checks
        with checks.batch():
            return self._validate(state, bound, checks)

    def _validate(self, state, bound, checks):
        k = self.kinematics
        history = getattr(state, self.namespace, None)
        if not isinstance(history, Model.AttributeNamespace):
            raise ValueError("Monolithic requires a complete articulation state")
        actual = {name for name, value in vars(history).items() if isinstance(value, wp.array)}
        if actual != self.schema.keys():
            raise ValueError("Invalid articulation history schema")
        fields = {name: (getattr(history, name), shape, dtype) for name, (shape, dtype) in self.schema.items()}
        for name in ("joint_q", "joint_qd"):
            count = self.model.joint_coord_count if name == "joint_q" else self.model.joint_dof_count
            fields[name] = (getattr(state, name, None), (count,), self.dtype)
        standard = {"joint_q", "joint_qd", "body_q", "body_qd", "body_f", "particle_q", "particle_qd", "particle_f"}
        for name, dtype in (("body_q", wp.transform), ("body_qd", wp.spatial_vector), ("body_f", wp.spatial_vector)):
            fields[name] = (getattr(state, name, None), (self.model.body_count,), dtype)
        for name, (shape, dtype) in self._particle_schema().items():
            value = getattr(state, name, None)
            if value is not None:
                fields[name] = (value, shape, dtype)
        for name, value in vars(state).items():
            if isinstance(value, wp.array) and name not in standard:
                raise ValueError(f"Unsupported articulation state array: {name}")
            if isinstance(value, Model.AttributeNamespace) and name != self.namespace:
                raise ValueError(f"Unsupported articulation state namespace: {name}")
        for name, (array, shape, dtype) in fields.items():
            if not isinstance(array, wp.array) or (array.shape, array.dtype, array.device) != (
                shape,
                dtype,
                self.device,
            ):
                raise ValueError(f"Invalid articulation state array: {name}")
        size = len(fields)
        status_size = size + 3 + int(k.relative_rotation_count > 0)
        if self._validation_status is None or self._validation_status.size != status_size:
            self._validation_status = wp.zeros(status_size, dtype=int, device=self.device)
        status = self._validation_status
        finite = [
            (index, state_checks.scalar_view(array))
            for index, (array, _, _) in enumerate(fields.values())
            if getattr(array.dtype, "_wp_scalar_type_", array.dtype) in (wp.float32, wp.float64)
        ]

        def validate_device():
            status.zero_()
            for index, values in finite:
                if values.size:
                    wp.launch(state_checks.finite, values.size, [values, status, index], device=self.device)
            if k.relative_rotation_count:
                wp.launch(
                    ball.check_unit,
                    k.relative_rotation_count,
                    [k.relative_rotations, state.joint_q, status, size + 3],
                    device=self.device,
                )
            if bound:
                wp.launch(
                    state_checks.history_check,
                    max(32, state.joint_q.size, state.joint_qd.size),
                    [
                        history.schema_version,
                        history.valid,
                        history.last_dt,
                        history.config_digest,
                        self._validation_digest,
                        self.version,
                        state.joint_q,
                        state.joint_qd,
                        history.bound_q,
                        history.bound_qd,
                        status,
                        size,
                    ],
                    device=self.device,
                )

        if self._graphs is None:
            validate_device()
        else:
            buffers = [status, self._validation_digest, *(item[0] for item in fields.values()), *(v for _, v in finite)]
            self._graphs.run("state_validate", (bound, self.version), buffers, validate_device)

        def judge(result):
            for index, name in enumerate(fields):
                if result[index]:
                    raise ValueError(f"Nonfinite articulation state: {name}")
            for index, message in enumerate(
                (
                    "Invalid articulation state version/validity",
                    "Incompatible articulation state configuration",
                    "Coordinates/rates changed; explicitly reset articulation history",
                )
            ):
                if result[size + index]:
                    raise ValueError(message)
            if k.relative_rotation_count and result[size + 3]:
                # The device check flagged a quaternion; name it from the host copy (failure path only).
                k.check_unit_quaternions(state.joint_q.numpy(), tolerance=1.0e-5)  # same bound as ball.check_unit
                raise ValueError("BALL and internal FREE coordinates require unit quaternions")

        checks.add(status, judge)
        # Judged after the checks above: an invalid state's FK is evaluated but never certified.
        k.evaluate_state(state)
        k.validate_inertia(checks)
        return history

    def reset(self, state, *, dt):
        """Explicitly initialize discrete velocities from physical q/qd and dt."""
        k = self.kinematics
        dt = k.timestep(dt)
        self._initialize_roots(state)
        history = self.validate(state, bound=False)
        # Validate before modifying any published state, including on reset failure.
        local_qd = k.gather_qd(state)
        jac, velocity = k.jw.numpy().reshape(-1, 3), local_qd.numpy()
        omega = np.zeros((k.bodies, 3), dtype=k.numpy_dtype)
        body, dof, offset = 0, 0, 0
        for bodies, _, count in k._tree_sizes:
            omega[body : body + bodies] = np.einsum(
                "bni,n->bi",
                jac[offset : offset + bodies * count].reshape(bodies, count, 3),
                velocity[dof : dof + count],
            )
            body, dof, offset = body + bodies, dof + count, offset + bodies * count
        if len(k.d6_indices):
            parents = k.values["joint_parent"][k.d6_indices]
            relative = omega[k.values["joint_child"][k.d6_indices]].copy()
            relative[parents >= 0] -= omega[parents[parents >= 0]]
            if np.any(dt * np.linalg.norm(relative, axis=1) >= 1):
                raise ValueError("Initial D6 angular velocity requires dt * |omega| < 1")
        if (
            not np.isfinite(omega).all()
            or np.any(dt * np.linalg.norm(velocity[k.rotation_starts[:, None] + np.arange(3)], axis=1) >= 1)
            or np.any(dt * np.linalg.norm(omega, axis=1) >= 1)
            or np.any(dt * abs(velocity[k.values["joint_type"][k.dof_joint.numpy()] == JointType.REVOLUTE]) >= 1)
        ):
            raise ValueError("Initial angular velocity requires dt * |omega| < 1")
        self._initial_rates(history, local_qd, dt)
        wp.launch(
            _initial_joint_rates,
            k.joints,
            [
                k.types,
                k.starts,
                k.angular_start,
                k.axes,
                k.gather_q(state),
                local_qd,
                history.joint_v,
                history.joint_omega,
            ],
            device=self.device,
        )
        wp.launch(
            _initial_symmetric,
            k.joints,
            [history.joint_omega, self.dtype(dt), history.joint_vsym],
            device=self.device,
        )
        k.evaluate_state(state, publish=True)
        self.bind(state, dt=dt)

    def _initial_rates(self, history, local_qd, dt):
        """Write the link COM and angular rates of ``local_qd`` at the evaluated pose, with the symmetric part their
        first step continues."""
        k = self.kinematics
        wp.launch(
            _initial_link_rates,
            k.bodies,
            [
                k.jt,
                k.jw,
                k.jac_offsets,
                k.body_dof_starts,
                k.body_dof_counts,
                local_qd,
                history.link_v_com,
                history.link_omega,
            ],
            device=self.device,
        )
        wp.launch(
            _initial_symmetric,
            k.bodies,
            [history.link_omega, self.dtype(dt), history.link_vsym],
            device=self.device,
        )

    def _initialize_roots(self, state):
        """Initialize native floating-root poses from coordinates before validation reads them."""

    def bind(self, state, *, dt):
        """Bind metadata after complete initialization or physical-step recovery."""
        history = getattr(state, self.namespace)
        wp.copy(history.bound_q, state.joint_q)
        wp.copy(history.bound_qd, state.joint_qd)
        history.last_dt.fill_(dt)
        history.schema_version.fill_(self.version)
        history.valid.fill_(1)
        history.config_digest.assign(np.frombuffer(self.kinematics.digest, dtype=np.uint8))


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, matrix in ((wp.float32, wp.vec3f, wp.mat33f), (wp.float64, wp.vec3d, wp.mat33d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        matrices = wp.array[matrix]
        scalars2d = wp.array2d[dtype]
        vectors2d = wp.array2d[vector]
        wp.overload(
            _initial_link_rates, {"jt": vectors2d, "jw": vectors2d, "qd": scalars, "v": vectors, "omega": vectors}
        )
        wp.overload(
            _initial_joint_rates, {"axes": vectors, "q": scalars, "qd": scalars, "v": vectors, "omega": vectors}
        )
        wp.overload(_initial_symmetric, {"omega": vectors, "h": dtype, "sym": scalars2d})
        # Step parameters (``*_arg``) are host scalars or one-element device arrays, see ``scalar_value``.
        for h in (dtype, scalars):
            wp.overload(
                _recover_step,
                {
                    "step": vectors,
                    "rotation_step": matrices,
                    "h_arg": h,
                    "v": vectors,
                    "omega": vectors,
                    "sym": scalars2d,
                },
            )
        for h in (dtype, scalars):
            wp.overload(
                _predict,
                {
                    "t": vectors,
                    "r": matrices,
                    "v": vectors,
                    "omega": vectors,
                    "sym": scalars2d,
                    "h_arg": h,
                    "predicted_t": vectors,
                    "predicted_r": matrices,
                    "step_t": vectors,
                    "step_r": matrices,
                },
            )


_declare_overloads()
