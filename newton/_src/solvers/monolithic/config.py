# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Validated SolverMonolithic options and their checkpoint identity."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .contact_smoothing import ALIGNMENT_POLICIES
from .contact_stiffness import default_stiffness, stiffness_value
from .preconditioner_api import DEFAULT_METHOD, parse_preconditioner
from .solver_types import MassMode, MaterialModel, PCGMode, Precision

# The single supported contact law and trial acceptance (P8 production combination).
CONTACT_MODEL = "C-IE"
GLOBALIZATION = "ArmijoOrResNorm"
# Version 4: per-row physical convergence replaces the scaled-norm goals and the
# cable, cloth and joint residual tolerance options. Version 5: linear solves stop
# at the physical limits, and the absolute linear tolerance option is removed.
CONFIG_VERSION = 5


def _number(value):
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.integer, np.floating))


def _text(value):
    return np.frombuffer(value.encode(), dtype=np.uint8)


@dataclass(frozen=True)
class MonolithicConfig:
    """Every non-object SolverMonolithic option, validated without a Model.

    Model-dependent checks (CUDA availability, material scenes, actor
    ownership) remain in the solver constructor.
    """

    friction_velocity_scale: float
    contact_stiffness: Any = 1e7
    """One stiffness [Pa/m], or the table of :mod:`contact_stiffness`."""
    friction_coefficient: float = 0.5
    normal_smoothing: float = 1e-4
    box_smoothing: float = 0.0
    alignment_smoothing: float = 0.0
    material_model: MaterialModel = MaterialModel.SMITH_LOG_STABILIZED
    mass_mode: MassMode = MassMode.CONSISTENT
    min_det_f_guard: float = 0.2
    contact_factor_capacity: int | None = None
    contact_candidate_capacity: int | None = None
    publish_policy: str = "strict"
    alignment_policy: str = "guard"
    newton_max_iterations: int = 10
    line_search_max_iterations: int = 8
    linear_max_iterations: int = 200
    linear_tolerance: float = 1e-4
    pcg_mode: PCGMode = PCGMode.DIAGNOSTIC
    use_cuda_graph: bool = False
    precision: Precision = Precision.FP64
    pcg_initial_guess: str = "zero"
    tet_initial_guess: str = "velocity"
    joint_initial_guess: str = "velocity"
    contact_search_tangent: str = "signed"
    tet_volume_average: bool = False
    """Average the volume change of tetrahedra over their vertices (``tet_volume``)."""
    cloth_search_tangent: str = "projected"
    tet_search_tangent: str = "projected"
    preconditioner: Any = DEFAULT_METHOD
    """Particle block preconditioner, a ``PreconditionerOption`` after validation (``preconditioner_api``)."""

    def __post_init__(self):
        object.__setattr__(self, "preconditioner", parse_preconditioner(self.preconditioner))
        if self.contact_search_tangent not in ("signed", "positive_semidefinite"):
            raise ValueError("Unknown contact search tangent")
        if self.cloth_search_tangent not in ("projected", "exact"):
            raise ValueError("Unknown cloth search tangent")
        if self.cloth_search_tangent == "exact" and self.contact_search_tangent != "signed":
            # A projected search projects the contact and the shells together, so no round would use the exact form.
            raise ValueError('cloth_search_tangent="exact" requires contact_search_tangent="signed"')
        if self.tet_search_tangent not in ("projected", "exact"):
            raise ValueError("Unknown tet search tangent")
        if self.tet_search_tangent == "exact":
            if self.contact_search_tangent != "signed":
                raise ValueError('tet_search_tangent="exact" requires contact_search_tangent="signed"')
            if MaterialModel(self.material_model) != MaterialModel.SMITH_LOG_STABILIZED:
                raise ValueError('tet_search_tangent="exact" requires material_model="smith_log_stabilized"')
        if self.joint_initial_guess not in ("velocity", "implicit_drive", "contact_balanced_drive"):
            raise ValueError("Invalid articulation Newton initial guess")
        if self.tet_initial_guess not in ("velocity", "feasible_velocity", "previous_position"):
            raise ValueError("Invalid tetrahedral Newton initial guess")
        for name, kind in (
            ("material_model", MaterialModel),
            ("mass_mode", MassMode),
            ("pcg_mode", PCGMode),
            ("precision", Precision),
        ):
            object.__setattr__(self, name, kind(getattr(self, name)))
        for name, positive in (
            ("friction_velocity_scale", False),
            ("friction_coefficient", False),
            ("normal_smoothing", False),
            ("box_smoothing", False),
            ("alignment_smoothing", False),
        ):
            value = getattr(self, name)
            if not _number(value) or not math.isfinite(value) or value < 0 or (positive and value == 0):
                raise ValueError(f"Invalid {name}")
        stiffness_value(default_stiffness(self.contact_stiffness))
        if type(self.tet_volume_average) is not bool:
            raise ValueError("tet_volume_average must be a bool")
        if self.tet_volume_average and self.material_model != MaterialModel.SMITH_LOG_STABILIZED:
            raise ValueError("tet_volume_average requires material_model='smith_log_stabilized'")
        if self.friction_coefficient > 0 and self.friction_velocity_scale == 0:
            raise ValueError("Friction requires a positive friction_velocity_scale")
        if self.alignment_smoothing >= 1:
            raise ValueError("Alignment smoothing must be below one")
        if not _number(self.min_det_f_guard) or not math.isfinite(self.min_det_f_guard) or self.min_det_f_guard <= 0:
            raise ValueError("Invalid detF guard")
        if self.contact_factor_capacity is not None and (
            type(self.contact_factor_capacity) is not int or self.contact_factor_capacity < 0
        ):
            raise ValueError("Contact factor capacity must be a nonnegative integer")
        if self.contact_candidate_capacity is not None and (
            type(self.contact_candidate_capacity) is not int or not 0 <= self.contact_candidate_capacity < 2**31
        ):
            raise ValueError("Invalid spatial candidate capacity")
        if self.publish_policy not in ("strict", "last_accepted", "current_iterate"):
            raise ValueError("Unknown coupled publication policy")
        if self.alignment_policy not in ALIGNMENT_POLICIES:
            raise ValueError("Unknown contact alignment policy")
        if (self.box_smoothing > 0 or self.alignment_smoothing > 0) and self.alignment_policy != "frozen":
            raise ValueError("Contact smoothing requires frozen orientation")
        for value in (self.newton_max_iterations, self.line_search_max_iterations, self.linear_max_iterations):
            if type(value) is not int or value <= 0:
                raise ValueError("Iteration budgets must be positive integers")
        if not _number(self.linear_tolerance) or not math.isfinite(self.linear_tolerance) or self.linear_tolerance < 0:
            raise ValueError("Invalid linear tolerance")
        if self.pcg_initial_guess not in ("zero", "refined_banded", "sparse_cholesky"):
            raise ValueError("pcg_initial_guess must be zero, refined_banded or sparse_cholesky")
        if type(self.use_cuda_graph) is not bool or (self.use_cuda_graph and self.pcg_mode != PCGMode.PRODUCTION):
            raise ValueError("use_cuda_graph requires CUDA production PCG and a bool")

    def identity_fields(self):
        """Return the option part of checkpoint identity.

        Execution mode (PCG observation level, graph capture and the preconditioner) is excluded.
        Capacity options are excluded because their resolved values, including
        the device-independent contact batch size, belong to the contact
        resource identity.
        """
        fields = {
            "config_version": np.array([CONFIG_VERSION], dtype=np.int32),
            "contact_model": _text(CONTACT_MODEL),
            "globalization": _text(GLOBALIZATION),
            "contact_options": np.array(
                [
                    default_stiffness(self.contact_stiffness),
                    self.friction_coefficient,
                    self.friction_velocity_scale,
                    self.normal_smoothing,
                ],
                dtype=np.float64,
            ),
            "material_model": _text(self.material_model.value),
            "mass_mode": _text(self.mass_mode.value),
            "min_det_f_guard": np.array([self.min_det_f_guard], dtype=np.float64),
            "publish_policy": _text(self.publish_policy),
            "alignment_policy": _text(self.alignment_policy),
            "iteration_policy": np.array(
                [
                    self.newton_max_iterations,
                    self.line_search_max_iterations,
                    self.linear_max_iterations,
                    self.linear_tolerance,
                ],
                dtype=np.float64,
            ),
            "precision": _text(self.precision.value),
        }
        if self.contact_search_tangent != "signed":
            fields["contact_search_tangent"] = _text(self.contact_search_tangent)
        if self.cloth_search_tangent != "projected":
            fields["cloth_search_tangent"] = _text(self.cloth_search_tangent)
        if self.tet_search_tangent != "projected":
            fields["tet_search_tangent"] = _text(self.tet_search_tangent)
        if self.joint_initial_guess != "velocity":
            fields["joint_initial_guess"] = _text(self.joint_initial_guess)
        if self.tet_volume_average:
            fields["tet_volume_average"] = _text("vertex-average/v1")
        if self.tet_initial_guess != "velocity":
            fields["tet_initial_guess"] = _text(self.tet_initial_guess)
        if self.box_smoothing or self.alignment_smoothing:
            fields["contact_smoothing"] = np.array([self.box_smoothing, self.alignment_smoothing], dtype=np.float64)
        if self.alignment_policy == "frozen":
            fields["contact_orientation"] = _text("frozen-orientation/c-ie/v1")
        return fields
