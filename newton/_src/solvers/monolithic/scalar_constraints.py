# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Scalar transmission equations in public joint coordinates and in the coupled solver's basis."""

from dataclasses import dataclass

import numpy as np

from ...sim import JointType
from .actors import _joint_motion_types
from .solver_types import Status, _StepFailure


@dataclass(frozen=True)
class ScalarRelation:
    follower: int
    leader: int
    coefficients: tuple[float, ...]
    source: str


def partition(model, actors, relations):
    """Keep affine, two-ended, same-tree rows on the exact elimination path."""
    kinds = _joint_motion_types(model.joint_type.numpy(), model.joint_dof_dim.numpy())
    owners = actors.maps["joint_owner"]
    worlds = model.joint_world.numpy()
    exact, hard = [], []
    for i, row in enumerate(relations):
        f, l = row.follower, row.leader
        ends = (f,) if l == -1 else (f, l)
        if any(
            not 0 <= j < len(kinds) or owners[j] < 0 or kinds[j] not in (JointType.PRISMATIC, JointType.REVOLUTE)
            for j in ends
        ):
            raise ValueError(f"Expected scalar tree joints: {row.source}")
        if l >= 0 and worlds[f] != worlds[l]:
            raise ValueError(f"Scalar constraint spans worlds: {row.source}")
        if not np.isfinite(row.coefficients).all():
            raise ValueError(f"Nonfinite scalar coefficients: {row.source}")
        if l >= 0 and owners[f] == owners[l] and not any(row.coefficients[2:]):
            exact.append(i)
        else:
            hard.append(i)
    return exact, hard


class ScalarCoordinates:
    """Evaluate the polynomial and its tangent without subtracting the MJCF reference twice."""

    def __init__(self, model, rows, dtype):
        self.rows = tuple(rows)
        self.sources = tuple(r.source for r in rows)
        self.follower = np.array([r.follower for r in rows], dtype=int)
        leader = np.array([r.leader for r in rows], dtype=int)
        self.has_leader = leader >= 0
        # A one-ended equality sets the follower to the constant term. Its independent variable is zero.
        self.joints = np.column_stack((self.follower, np.where(self.has_leader, leader, self.follower)))
        self.q_slots = model.joint_q_start.numpy()[self.joints]
        self.v_slots = model.joint_qd_start.numpy()[self.joints]
        coefficients = np.array([r.coefficients for r in rows], dtype=float)
        with np.errstate(over="ignore", under="ignore"):
            self.coefficients = coefficients.astype(dtype)
        if not np.isfinite(self.coefficients).all() or np.any((self.coefficients == 0) & (coefficients != 0)):
            raise ValueError(f"Unrepresentable scalar coefficients: {self.sources}")

    def geometry(self, state):
        y, x = state.joint_q.numpy()[self.q_slots].T
        x = np.where(self.has_leader, x, 0)
        a, b, c, d, e = self.coefficients.T
        with np.errstate(over="ignore", invalid="ignore"):
            target = a + x * (b + x * (c + x * (d + x * e)))
            slope = np.where(self.has_leader, b + x * (2 * c + x * (3 * d + x * 4 * e)), 0)
        return target - y, slope

    def diagnostics(self, state, force):
        gap, slope = self.geometry(state)
        follower_v, leader_v = state.joint_qd.numpy()[self.v_slots].T
        return {
            "sources": self.sources,
            "force": force,
            "leader_force": -slope * force,
            "position_error": -gap,
            "velocity_error": follower_v - slope * leader_v,
        }

    def check_state(self, state, position_tolerance):
        gap, slope = self.geometry(state)
        follower_v, leader_v = state.joint_qd.numpy()[self.v_slots].T
        speed = follower_v - slope * leader_v
        for source, g, v in zip(self.sources, gap, speed, strict=True):
            if not np.isfinite([g, v]).all() or abs(g) > position_tolerance or abs(v) > 2e-6:
                raise ValueError(f"Incompatible scalar constraint for {source}: gap {g}, velocity {v}")


class HardScalarRows(ScalarCoordinates):
    """C = P(x) - y, with the multiplier equal to the force applied to the follower."""

    def __init__(self, model, rows, solver):
        super().__init__(model, rows, solver._numpy_dtype)
        self.size = solver._actors.scalar_dof_count
        self.bodies = model.joint_child.numpy()[self.joints].ravel()
        self.raw = np.asarray(solver._actors.maps["joint_dof_to_global"])[self.v_slots]
        self.masters = self.raw
        self.ratio = np.ones_like(self.raw, dtype=solver._numpy_dtype)
        if solver._mimic is not None:
            self.masters = solver._mimic.master.numpy()[self.raw]
            self.ratio = solver._mimic.ratio.numpy()[self.raw]
        self.indices = np.arange(len(rows))
        self.slope = np.zeros(len(rows), dtype=solver._numpy_dtype)
        self.identity = np.column_stack((self.follower, [r.leader for r in rows], self.coefficients))

    def evaluate(self, state):
        gap, self.slope = self.geometry(state)
        if not np.isfinite(gap).all() or not np.isfinite(self.slope).all():
            raise _StepFailure(Status.NONFINITE, f"Nonfinite polynomial or derivative for {self.sources}")
        jac = np.zeros((len(self.rows), self.size), dtype=self.coefficients.dtype)
        jac[self.indices, self.masters[:, 0]] = -self.ratio[:, 0]
        np.add.at(jac, (self.indices, self.masters[:, 1]), self.ratio[:, 1] * self.slope)
        return gap, jac

    def add_load(self, out, load, magnitude=None):
        """Add the row loads to ``out`` and, if given, their absolute values to ``magnitude``."""
        np.add.at(out, self.raw[:, 0], -load)
        np.add.at(out, self.raw[:, 1], self.slope * load)
        if magnitude is not None:
            np.add.at(magnitude, self.raw[:, 0], np.abs(load))
            np.add.at(magnitude, self.raw[:, 1], np.abs(self.slope * load))
