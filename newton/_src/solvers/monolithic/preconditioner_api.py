# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``preconditioner`` option of SolverMonolithic and the particle block preconditioner protocol.

The actor preconditioner of the Monolithic PCG solves the articulation, rigid, cloth and cable rows with
their own block factors. The option selects how the dynamic-particle (tetrahedral) rows are preconditioned.
``"block_jacobi"``, the default, solves each particle's 3x3 Cholesky factor, as the solver always has;
``{"method": "sgs", "sweeps": 1 or 2}`` applies colored block symmetric Gauss-Seidel over the tet-mesh couplings
(``tet_sgs_preconditioner``); ``{"method": "chebyshev", "degree": 3 or 5}`` a Chebyshev polynomial of the block
Jacobi preconditioned tet-mesh block (``tet_chebyshev_preconditioner``).
Like ``pcg_mode``, the option is an execution mode: it changes the PCG path, not the problem solved, so it
is not part of the checkpoint identity.

M approximates the particle rows of the matrix the workspace PCG solves, Khat = S K S + lambda I: the values
of ``workspace.k_global_scalar_bsr`` scaled by ``workspace.scale`` on both sides, plus ``workspace._lambda`` on
the diagonal. A particle block preconditioner provides

- ``prepare(workspace, topology)``: host work, called once by the solver after the fixed triplet pattern and
  the fixed BSR storage exist (``workspace._fixed_patterns``, ``workspace.ax_internal_bsr3``) and before the
  first assembly, with the tet topology (``ParticleTopology``). Static tables (colorings, index maps) are
  built here; a workspace used without a solver is never prepared;
- ``factor(workspace, tolerance)``: device work run after the actor factors (the particle 3x3 Cholesky
  factors ``workspace._x_cholesky`` are current), eagerly or inside the factor graph segment, so without host
  reads, allocation or host scalars that change between factorizations. The same input gives the same
  factors bit for bit. A failure sets ``workspace._status`` with ``wp.atomic_max`` to ``NON_POSITIVE_PIVOT``
  or ``NONFINITE_ITERATION`` (``MonolithicLinearStatus``), which the regularization ladder reads; it never
  falls back to block Jacobi. A factorization that has already failed (``workspace._status`` nonzero on entry,
  for example a particle pivot whose factor was never written and is still zero) keeps its status: the method
  may skip its work but does not change the code, so the report does not depend on the factor history;
- ``apply(r, z, *, state=None, error=None)``: ``z = M^-1 r`` on the particle rows. It reads only the particle
  rows of ``r``, writes only the particle rows of ``z`` and does not depend on their previous content. With
  ``state`` it runs inside the masked production PCG: it does nothing while ``state[0].enabled`` is zero and
  raises ``error`` to ``NONFINITE_ITERATION`` (``wp.atomic_max``) on a non-finite result, which the PCG reports
  as a non-finite solve;
- ``buffers()`` and ``signature()``: the factor storage it owns, which factor graph keys and factor bindings
  include, and the identity of everything an application uses (that storage and any application scratch),
  which PCG plan bindings include.

M must be symmetric positive definite and fixed (linear, the same operator) during one solve, reduce in a
fixed order (two runs of the same input are bit-identical), and support FP32 and FP64. The checks of
``newton/tests/monolithic_preconditioner_contract.py`` test these properties on an assembled system.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from .pcg_production_kernels import _masked_x_solve
from .preconditioner import _apply_x_preconditioner
from .tet_chebyshev_preconditioner import DEFAULT_DEGREE as CHEBYSHEV_DEFAULT_DEGREE
from .tet_chebyshev_preconditioner import DEGREES as CHEBYSHEV_DEGREES
from .tet_chebyshev_preconditioner import ParticleChebyshev
from .tet_sgs_preconditioner import SWEEPS as SGS_SWEEPS
from .tet_sgs_preconditioner import ParticleSgs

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
class ParticleTopology:
    """The tet topology a particle block preconditioner prepares from (host arrays).

    ``tet_indices`` holds the four Model particle ids of every tet, ``particle_to_dynamic`` the dynamic particle
    index (its particle block) of every Model particle, -1 for particles without a block (fixed vertices).
    """

    tet_indices: np.ndarray
    particle_to_dynamic: np.ndarray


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

    def prepare(self, workspace, topology) -> None:
        """Nothing to prepare."""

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


def _sgs_parameters(given: dict) -> dict:
    sweeps = given.get("sweeps", 1)
    if isinstance(sweeps, bool) or not isinstance(sweeps, (int, np.integer)) or int(sweeps) not in SGS_SWEEPS:
        raise ValueError(f"sgs sweeps must be one of {SGS_SWEEPS}, not {sweeps!r}")
    return {"sweeps": int(sweeps)}


def _sgs(option, workspace):
    return ParticleSgs(workspace, **dict(option.parameters))


def _chebyshev_parameters(given: dict) -> dict:
    degree = given.get("degree", CHEBYSHEV_DEFAULT_DEGREE)
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or int(degree) not in CHEBYSHEV_DEGREES:
        raise ValueError(
            f"chebyshev degree must be one of {CHEBYSHEV_DEGREES} (odd, so that the preconditioner stays positive "
            f"definite for any eigenvalue estimate), not {degree!r}"
        )
    return {"degree": int(degree)}


def _chebyshev(option, workspace):
    return ParticleChebyshev(workspace, **dict(option.parameters))


METHODS: dict[str, PreconditionerMethod] = {
    DEFAULT_METHOD: PreconditionerMethod(
        keys=(), validate=dict, build=_block_jacobi, tets_only=False, single_world=False
    ),
    "sgs": PreconditionerMethod(keys=("sweeps",), validate=_sgs_parameters, build=_sgs),
    "chebyshev": PreconditionerMethod(keys=("degree",), validate=_chebyshev_parameters, build=_chebyshev),
}
"""The accepted methods. Every method except block Jacobi acts on the dynamic tet particles of one world."""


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


def check_scene(option: PreconditionerOption, *, dynamic_particle_count: int, world_count: int) -> None:
    """Reject a method the linear system cannot use (no dynamic particles, more than one world)."""
    spec = METHODS[option.method]
    if spec.tets_only and dynamic_particle_count == 0:
        raise ValueError(
            f"The {option.method} preconditioner acts on dynamic tet particles; the linear system has none"
        )
    if spec.single_world and world_count > 1:
        raise ValueError(
            f"The {option.method} preconditioner supports one world; the linear system has {world_count} worlds"
        )


def build_particle_preconditioner(option: PreconditionerOption, workspace):
    """The particle block preconditioner of ``option`` for a linear workspace, after the scene checks."""
    layout = workspace.layout
    check_scene(option, dynamic_particle_count=layout.dynamic_particle_count, world_count=layout.world_count)
    return METHODS[option.method].build(option, workspace)
