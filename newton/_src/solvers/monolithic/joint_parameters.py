# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frozen scalar joint parameters and control snapshots shared by the coupled solver."""

from __future__ import annotations

import numpy as np
import warp as wp

from ...core.types import MAXVAL
from ...sim import JointTargetMode, JointType, Model
from . import state_checks
from .actors import _joint_layout

wp.set_module_options({"enable_backward": False})


def _floating_roots(model: Model, joints) -> np.ndarray:
    """Return the FREE world-root joints among ``joints``: the floating bases of their trees."""
    joints = np.asarray(joints, dtype=np.int32)
    types, parents = model.joint_type.numpy()[joints], model.joint_parent.numpy()[joints]
    return joints[np.isin(types, [JointType.FREE, JointType.DISTANCE]) & (parents == -1)]


def _validate_joint_coordinate_layout(model: Model, actor=None) -> np.ndarray:
    """Map scalar and internal FREE translation rows to Model coordinates."""
    types, starts, _, _ = _joint_layout(model)
    joints = np.arange(model.joint_count) if actor is None else np.asarray(actor.joint_indices, dtype=np.int32)
    roots = set() if actor is None else set(_floating_roots(model, joints).tolist())
    internal = set(joints[(types[joints] == JointType.FREE) & (model.joint_parent.numpy()[joints] >= 0)])
    scalar = [j for j in joints if j not in roots and j not in internal]
    if not np.isin(
        types[scalar], [JointType.FIXED, JointType.REVOLUTE, JointType.PRISMATIC, JointType.BALL, JointType.D6]
    ).all():
        raise ValueError(
            "Monolithic supports FIXED, REVOLUTE, PRISMATIC, BALL, D6, internal FREE and a FREE world root in an actor view"
        )
    coordinates = []
    for j in joints:
        if j in roots:
            coordinates.extend((-1,) * 6)
        elif j in internal:
            coordinates.extend(range(starts[j], starts[j] + 3))
            coordinates.extend((-1,) * 3)
        elif types[j] == JointType.BALL:
            coordinates.extend((-1,) * 3)
        elif types[j] != JointType.FIXED:
            coordinates.extend(range(starts[j], starts[j + 1]))
    return np.asarray(coordinates, dtype=np.int32)


@wp.kernel(enable_backward=False)
def _validate_joint_term_inputs(
    q_target: wp.array[float],
    v_target: wp.array[float],
    joint_f: wp.array[float],
    target_map: wp.array[int],
    dof_map: wp.array[int],
    driven: wp.array[int],
    status: wp.array[int],
):
    i = wp.tid()
    dof = dof_map[i]
    if not wp.isfinite(q_target[target_map[i]]) or not wp.isfinite(v_target[dof]) or not wp.isfinite(joint_f[dof]):
        wp.atomic_max(status, 0, 1)
    if driven[i] != 0 and joint_f[dof] != 0.0:
        wp.atomic_max(status, 0, 2)


@wp.kernel(enable_backward=False)
def _gather_joint_targets(
    q: wp.array[float],
    v: wp.array[float],
    targets: wp.array[int],
    dofs: wp.array[int],
    mode: wp.array[int],
    local_q: wp.array[float],
    local_v: wp.array[float],
):
    i = wp.tid()
    local_q[i] = q[targets[i]] if mode[i] != JointTargetMode.VELOCITY else 0.0
    local_v[i] = v[dofs[i]] if mode[i] != JointTargetMode.POSITION else 0.0


class JointParameters:
    """Validate and freeze model parameters and per-step scalar joint targets."""

    def __init__(
        self,
        model: Model,
        *,
        actor=None,
        implicit_pd: bool = False,
        limits: bool = False,
        friction: bool = False,
        limit_width: tuple[float, ...] | None = None,
        friction_velocity_scale: tuple[float, ...] | None = None,
    ):
        for value in (implicit_pd, limits, friction):
            if type(value) is not bool:
                raise ValueError("Joint term switches must be bool")
        _validate_joint_coordinate_layout(model, actor)
        dofs = tuple(range(model.joint_dof_count)) if actor is None else actor.dof_indices
        # Rows of floating-root DOFs carry no scalar joint terms; their 6D drive is FloatingRoots'.
        joints = () if actor is None else actor.joint_indices
        roots = _floating_roots(model, joints)
        qd_starts = model.joint_qd_start.numpy()
        root_dofs = {d for j in roots for d in range(int(qd_starts[j]), int(qd_starts[j]) + 6)}
        root_rows = np.array([d in root_dofs for d in dofs], dtype=bool)
        types = model.joint_type.numpy()
        dof_joints = np.repeat(np.arange(len(types)), np.diff(qd_starts))[list(dofs)]
        distance_dofs = types[dof_joints] == JointType.DISTANCE
        distance_bound = distance_dofs & (np.asarray(dofs, dtype=int) == qd_starts[dof_joints])
        self.passive_rows = (
            distance_dofs
            | (types[dof_joints] == JointType.BALL)
            | ((types[dof_joints] == JointType.FREE) & (model.joint_parent.numpy()[dof_joints] >= 0))
        )
        self.model, self.device, self.count = model, model.device, len(dofs)
        self.dof_map = wp.array(dofs, dtype=int, device=model.device)
        self.implicit_pd = implicit_pd
        nq = self.count
        allowed = set()
        # The distance law consumes its first axis limits and supplies the sole radial reaction.
        radial_defaults = {
            "joint_limit_lower": -MAXVAL,
            "joint_limit_upper": MAXVAL,
            "joint_limit_ke": 0.0,
            "joint_limit_kd": 0.0,
        }

        def read(name):
            array = getattr(model, name)
            if array is None or (array.shape, array.dtype, array.device) != (
                (model.joint_dof_count,),
                wp.float32,
                model.device,
            ):
                raise ValueError(f"Invalid joint parameter array: {name}")
            values = array.numpy()[list(dofs)]
            if name in radial_defaults:
                values[distance_bound] = radial_defaults[name]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite joint parameter: {name}")
            return values

        def scale(values, enabled, name):
            if not enabled:
                if values is not None:
                    raise ValueError(f"{name} requires its joint term enabled")
                return np.ones(nq, dtype=np.float32)
            if values is None:
                raise ValueError(f"{name} must specify each joint DOF")
            result = np.asarray(values, dtype=np.float32)
            if result.shape != (nq,) or not np.isfinite(result).all() or np.any(result <= 0):
                raise ValueError(f"{name} must be positive finite per-DOF values")
            return result

        if self.passive_rows.any():
            for name in ("joint_target_ke", "joint_target_kd", "joint_armature", "joint_damping", "joint_friction"):
                invalid = np.flatnonzero(self.passive_rows & (read(name) != 0))
                if invalid.size:
                    j = dof_joints[invalid[0]]
                    raise ValueError(
                        f"Passive {JointType(types[j]).name} joint {model.joint_label[j]!r} does not support {name}"
                    )
            bounded = (read("joint_limit_lower") > -MAXVAL) | (read("joint_limit_upper") < MAXVAL)
            invalid = np.flatnonzero(self.passive_rows & bounded)
            if invalid.size:
                j = dof_joints[invalid[0]]
                raise ValueError(
                    f"{JointType(types[j]).name} joint {model.joint_label[j]!r} does not support scalar limits"
                )
        if root_rows.any():
            names = (
                "joint_limit_ke",
                "joint_limit_kd",
                "joint_friction",
                "joint_armature",
                "joint_damping",
            )
            for name in names:
                values = read(name)[root_rows]
                if np.any(values != 0):
                    raise ValueError(
                        f"Floating root joint has nonzero {name}; a floating base supports only its 6D pose drive "
                        "(target_ke/target_kd/effort_limit) and joint_f"
                    )
        parameters = np.zeros((nq, 10), dtype=np.float32)
        parameters[:, 7] = scale(limit_width, limits, "limit_width")
        parameters[:, 9] = scale(friction_velocity_scale, friction, "friction_velocity_scale")
        driven = np.zeros(nq, dtype=np.int32)
        if implicit_pd:
            kp, kd = read("joint_target_ke"), read("joint_target_kd")
            # A root's gains drive its 6D pose term (validated there, by joint name), never the scalar PD
            # rows; joint_f on a driven root is a separate external wrench, so the duplicate-joint_f rule
            # does not apply.
            kp, kd = np.where(root_rows, 0, kp), np.where(root_rows, 0, kd)
            if np.any(kp < 0) or np.any(kd < 0):
                raise ValueError("PD gains must be nonnegative")
            driven = ((kp > 0) | (kd > 0)).astype(np.int32)
            modes = model.joint_target_mode
            if modes is None or (modes.shape, modes.dtype, modes.device) != (
                (model.joint_dof_count,),
                wp.int32,
                model.device,
            ):
                raise ValueError("Invalid joint_target_mode")
            mode = modes.numpy()[list(dofs)]
            mode[root_rows] = int(JointTargetMode.NONE)
            if not np.isin(mode, [int(m) for m in JointTargetMode]).all():
                raise ValueError("Unknown scalar joint target mode")
            if np.any((mode == int(JointTargetMode.NONE)) & (driven != 0)):
                raise ValueError("NONE joint target mode cannot supply implicit gains")
            position = np.isin(mode, [JointTargetMode.POSITION, JointTargetMode.POSITION_VELOCITY])
            velocity = position | (mode == int(JointTargetMode.VELOCITY))
            kp, kd = np.where(position, kp, 0), np.where(velocity, kd, 0)
            driven = ((kp > 0) | (kd > 0)).astype(np.int32)
            self.mode = wp.array(mode, dtype=int, device=model.device)
            effort, speed = read("joint_effort_limit"), read("joint_velocity_limit")
            if np.any(effort[driven != 0] <= 0) or np.any(speed[driven != 0] <= 0):
                raise ValueError("Driven joint effort/velocity limits must be positive")
            parameters[:, 0], parameters[:, 1], parameters[:, 2] = kp, kd, effort
            self.velocity_limit = wp.array(speed, dtype=float, device=model.device)
            allowed.update(("joint_target_ke", "joint_target_kd"))
        if limits:
            low, high = read("joint_limit_lower"), read("joint_limit_upper")
            ke, kd = read("joint_limit_ke"), read("joint_limit_kd")
            ke[self.passive_rows] = kd[self.passive_rows] = 0
            if np.any(low > high) or np.any(ke < 0) or np.any(kd < 0):
                raise ValueError("Invalid joint limit bounds or gains")
            parameters[:, 3], parameters[:, 4], parameters[:, 5], parameters[:, 6] = low, high, ke, kd
            allowed.update(("joint_limit_ke", "joint_limit_kd"))
        if friction:
            f = read("joint_friction")
            if np.any(f < 0):
                raise ValueError("Joint friction must be nonnegative")
            parameters[:, 8] = f
            allowed.add("joint_friction")
        self.allowed_properties = frozenset(allowed)
        starts = model.joint_target_q_start
        if starts is None or (starts.shape, starts.dtype, starts.device) != (
            (model.joint_count + 1,),
            wp.int32,
            model.device,
        ):
            raise ValueError("Invalid joint_target_q_start")
        target_starts = starts.numpy()
        target_ids = [
            int(target_starts[j]) + i
            for j in (range(model.joint_count) if actor is None else actor.joint_indices)
            for i in range(qd_starts[j + 1] - qd_starts[j])
        ]
        self.target_map = wp.array(target_ids, dtype=int, device=model.device)
        self.params = wp.array(parameters, dtype=float, device=model.device)
        self.driven = wp.array(driven, dtype=int, device=model.device)
        self.target_q = wp.zeros(nq, dtype=float, device=model.device)
        self.target_qd = wp.zeros(nq, dtype=float, device=model.device)
        self.status = wp.zeros(1, dtype=int, device=model.device)
        self._checks = state_checks.Checks(model.device)

    def snapshot_targets(self, control, checks=None) -> None:
        """Validate before copying inputs; no public/candidate state is mutated. With ``checks``
        (``state_checks.Checks``) the validation is judged and the inputs copied after its read."""
        if not self.implicit_pd:
            return
        for name, count in (
            ("joint_target_q", self.model.joint_target_q.size),
            ("joint_target_qd", self.model.joint_dof_count),
            ("joint_f", self.model.joint_dof_count),
        ):
            array = getattr(control, name)
            if array is None or (array.shape, array.dtype, array.device) != ((count,), wp.float32, self.device):
                raise ValueError(f"Invalid joint control array: {name}")
        self.status.zero_()
        wp.launch(
            _validate_joint_term_inputs,
            self.count,
            [
                control.joint_target_q,
                control.joint_target_qd,
                control.joint_f,
                self.target_map,
                self.dof_map,
                self.driven,
                self.status,
            ],
            device=self.device,
        )

        def copy(status):
            code = int(status[0])
            if code:
                raise ValueError("Duplicate driven joint_f" if code == 2 else "Nonfinite joint control")
            wp.launch(
                _gather_joint_targets,
                self.count,
                [
                    control.joint_target_q,
                    control.joint_target_qd,
                    self.target_map,
                    self.dof_map,
                    self.mode,
                    self.target_q,
                    self.target_qd,
                ],
                device=self.device,
            )

        (self._checks if checks is None else checks).add(self.status, copy)
