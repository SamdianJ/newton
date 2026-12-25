# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``preconditioner`` option of SolverMonolithic and the particle block preconditioner protocol.

The actor preconditioner of the Monolithic PCG solves the articulation, rigid, cloth and cable rows with
their own block factors. The option selects how the dynamic-particle (tetrahedral) rows are preconditioned.
``"block_jacobi"``, the default, solves each particle's 3x3 Cholesky factor, as the solver always has.
Like ``pcg_mode``, the option is an execution mode: it changes the PCG path, not the problem solved, so it
is not part of the checkpoint identity.

A particle block preconditioner provides

- ``factor(workspace, tolerance)``: device work run after the actor factors, inside the factor graph
  segment, so without host reads or allocation. A failure (a nonpositive pivot) sets the workspace status
  that the regularization ladder reads; it never falls back to block Jacobi;
- ``apply(r, z, *, state=None, error=None)``: ``z = M^-1 r`` on the particle rows only. With ``state`` it
  runs inside the masked production PCG: it does nothing while ``state[0].enabled`` is zero and raises
  ``error`` on a non-finite result;
- ``buffers()`` and ``signature()``: the storage it owns, which factor graph keys and PCG plan bindings
  include.

M must be symmetric positive definite and fixed during one solve, reduce in a fixed order (two runs of the
same input are bit-identical), and support FP32 and FP64.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import warp as wp

from .pcg_production_kernels import _masked_x_solve
from .preconditioner import _apply_x_preconditioner

DEFAULT_METHOD = "block_jacobi"


@dataclass(frozen=True)
class PreconditionerOption:
    """A validated ``preconditioner`` option: the method and its sorted parameters."""

    method: str = DEFAULT_METHOD
    parameters: tuple[tuple[str, Any], ...] = ()

    def as_dict(self) -> dict:
        """The option as ``{"method": ..., **parameters}``, the form run records use."""
        return {"method": self.method, **dict(self.parameters)}


@dataclass(frozen=True)
class PreconditionerMethod:
    """What a method accepts and requires.

    ``validate`` maps the given parameters (keys already checked against ``keys``) to their normalized
    values; ``build(option, workspace)`` returns the particle block preconditioner of a linear workspace.
    """

    keys: tuple[str, ...]
    validate: Callable[[dict], dict]
    build: Callable[[PreconditionerOption, Any], Any]
    tets_only: bool = True
    single_world: bool = True


class ParticleBlockJacobi:
    """Block Jacobi on the dynamic-particle rows: each particle's 3x3 Cholesky factor, ``z = L^-T L^-1 r``.

    The factors belong to the actor factorization of the workspace (or a standalone PCG plan), which already
    computes them, so this preconditioner builds and owns nothing. Its applications launch the kernels the
    solver used before the option existed, with the same arguments.
    """

    method = DEFAULT_METHOD

    def __init__(self, factors: wp.array, x_start: int):
        self.factors = factors
        self.x_start = int(x_start)

    def factor(self, workspace, tolerance) -> None:
        """Nothing to build: the actor factorization holds the particle factors."""

    def buffers(self) -> tuple:
        return ()

    def signature(self) -> tuple:
        return ()

    def apply(self, r: wp.array, z: wp.array, *, state=None, error=None) -> None:
        if not self.factors.size:  # Static layout test, not a device-dependent branch.
            return
        if state is None:
            wp.launch(_apply_x_preconditioner, self.factors.size, [self.factors, self.x_start, r, z], device=r.device)
        else:
            wp.launch(
                _masked_x_solve,
                dim=self.factors.size,
                inputs=[self.factors, self.x_start, r, z, state, error],
                device=r.device,
            )


def _block_jacobi(option, workspace):
    return ParticleBlockJacobi(workspace._x_cholesky, workspace.layout.x_scalar_offset)


METHODS: dict[str, PreconditionerMethod] = {
    DEFAULT_METHOD: PreconditionerMethod(
        keys=(), validate=dict, build=_block_jacobi, tets_only=False, single_world=False
    ),
}
"""The accepted methods. Every method except block Jacobi acts on tetrahedra in one world."""


def parse_preconditioner(value) -> PreconditionerOption:
    """Validate a ``preconditioner`` option: a method name or a mapping with a ``"method"`` key."""
    if isinstance(value, PreconditionerOption):
        value = value.as_dict()
    if isinstance(value, str):
        given = {"method": value}
    elif isinstance(value, Mapping):
        given = dict(value)
    else:
        raise ValueError(
            f"preconditioner must be a method name or a mapping with a 'method' key, not {type(value).__name__}"
        )
    if any(not isinstance(key, str) for key in given):
        raise ValueError(f"preconditioner keys must be strings: {sorted(map(repr, given))}")
    method = given.pop("method", None)
    if not isinstance(method, str):
        raise ValueError(f"preconditioner needs a method name under 'method', got {method!r}")
    spec = METHODS.get(method)
    if spec is None:
        raise ValueError(f"Unknown preconditioner method {method!r}; known methods: {', '.join(sorted(METHODS))}")
    unknown = sorted(set(given) - set(spec.keys))
    if unknown:
        allowed = ", ".join(spec.keys) if spec.keys else "none"
        raise ValueError(f"Unknown {method} preconditioner keys {unknown}; allowed keys: {allowed}")
    parameters = spec.validate(given)
    return PreconditionerOption(method, tuple(sorted(parameters.items())))


def check_scene(option: PreconditionerOption, *, tet_count: int, world_count: int) -> None:
    """Reject a method the scene cannot use (no tetrahedra, more than one world)."""
    spec = METHODS[option.method]
    if spec.tets_only and tet_count == 0:
        raise ValueError(f"The {option.method} preconditioner acts on tetrahedra; the model has none")
    if spec.single_world and world_count > 1:
        raise ValueError(
            f"The {option.method} preconditioner supports one world; the linear system has {world_count} worlds"
        )


def build_particle_preconditioner(option: PreconditionerOption, workspace):
    """The particle block preconditioner of ``option`` for a linear workspace."""
    return METHODS[option.method].build(option, workspace)
