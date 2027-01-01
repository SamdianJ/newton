# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent snapshots of published monolithic contact forces."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class MonolithicContactForces:
    """Read-only native-precision force snapshots, independent of subsequent solver operations.

    Attributes:
        particle_force: World contact forces in N, shape ``(particle_count, 3)``.
        body_wrench: World force (N), then torque about COM (N m), shape ``(body_count, 6)``: contact on the body's
            own shapes. Contact on tet vertices bonded to the body (``tet_attachment``) is not in it, but in
            ``particle_force``; :meth:`SolverMonolithic.get_attachment_wrenches` returns what the tet passes to the body.
        joint_force: Generalized contact forces, shape ``(joint_dof_count,)``, in N or N m, those of contact on bonded
            tet vertices included.
        cable_torque: Experimental generalized cable contact torque [N m], one per edge.
        force_valid: Whether the state has published forces; does not certify equilibrium.
        force_generation: Publication generation associated with these forces.
    """

    particle_force: np.ndarray
    body_wrench: np.ndarray
    joint_force: np.ndarray
    force_valid: bool
    force_generation: int

    cable_torque: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.cable_torque is None:
            object.__setattr__(self, "cable_torque", np.empty(0, dtype=self.joint_force.dtype))
        for name in ("particle_force", "body_wrench", "joint_force", "cable_torque"):
            value = np.array(getattr(self, name), copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
