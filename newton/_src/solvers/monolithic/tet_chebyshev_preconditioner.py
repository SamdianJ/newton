# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Chebyshev polynomial over block Jacobi on the dynamic-particle rows (the ``"chebyshev"`` preconditioner).

A is the tet-mesh block of Khat = S K S + lambda I that ``tet_sgs_preconditioner`` sweeps: the particle 3x3 diagonal
blocks and the assembled blocks of tet-mesh neighbors, without contact between bodies or other actors. D is its block
diagonal, D = L L^T with the block Jacobi Cholesky factors. An application runs ``degree`` steps of the Chebyshev
semi-iteration for A z = r, preconditioned by D, from z = 0 on the interval [lmax / KAPPA, lmax]:

    z = p(D^-1 A) D^-1 r,   1 - mu p(mu) = T_k((theta - mu) / delta) / T_k(theta / delta),

with theta and delta the center and half width of the interval and k the degree. M^-1 = D^-1/2 p(C) D^-1/2 with
C = D^-1/2 A D^-1/2 is symmetric, and positive definite exactly when p is positive on the spectrum of C. For odd k,
p(mu) > 0 for every real mu: T_k(x) reaches T_k(theta / delta) > 1 only at mu = 0 (|T_k| <= 1 on the interval, T_k
grows beyond it and is negative below -1). So M stays positive definite when lmax underestimates the spectrum or the
mesh block is indefinite; an underestimate only weakens the polynomial. Even degrees change sign at
mu = 2 theta = lmax (1 + 1 / KAPPA) and would need a guaranteed upper bound, which the block Gershgorin bound gives at
about twice lambda_max on the E1 and E2 systems, at 30-50 % more PCG iterations (P10d PR4); they are not offered.

``factor`` reads the neighbor blocks after every assembly as SGS does (``tet_sgs_preconditioner._gather_blocks``) and
estimates lmax: POWER_STEPS power steps of D^-1 A from a fixed unit start vector, ||D^-1 A v|| of the last unit v,
times SAFETY (the P10d PR0 screening). Each norm sums in a fixed order in one thread block, so the estimate and the
coefficients are bit-identical for the same input; they stay on the device, fixed during a solve. A non-finite
estimate fails the factor with NONFINITE_ITERATION, a non-positive one with NON_POSITIVE_PIVOT; a factorization that
has already failed keeps its status and gets no coefficients. An application is
``degree`` kernels with one thread per particle: the first z = c_0 D^-1 r, each further one fuses the residual update
with A, the next direction and its addition to z. D^-1 is applied with the block Jacobi factors in the arithmetic of
block Jacobi, and D v as L (L^T v).
"""

from typing import Any

import numpy as np
import warp as wp

from .linear_types import MonolithicLinearStatus
from .pcg_production_kernels import _NONFINITE, _DeviceResult
from .tet_sgs_preconditioner import _cholesky_solve, _gather_blocks, mesh_adjacency

wp.set_module_options({"enable_backward": False})

DEGREES = (3, 5)
"""Accepted ``degree`` values: odd, so that M is positive definite for any eigenvalue estimate."""
DEFAULT_DEGREE = 5
KAPPA = 30.0
"""Ratio lmax / lmin of the Chebyshev interval (P10d PR0 screening)."""
POWER_STEPS = 30
SAFETY = 1.05
"""Factor on the power estimate of lambda_max (P10d PR0 screening)."""
NORM_THREADS = 256
"""CUDA threads of the one block that sums a power-step norm."""
START_SEED = 0

_NON_POSITIVE_PIVOT = wp.constant(int(MonolithicLinearStatus.NON_POSITIVE_PIVOT))


@wp.func
def _factor_product(lower: Any, v: Any):
    """D v = L (L^T v) with the 3x3 Cholesky factor L of D."""
    t = wp.vector(v[0], v[1], v[2])
    for i in range(3):
        value = lower[i, i] * v[i]
        for j in range(i + 1, 3):
            value += lower[j, i] * v[j]
        t[i] = value
    out = wp.vector(t[0], t[1], t[2])
    for i in range(3):
        value = lower[i, i] * t[i]
        for j in range(i):
            value += lower[i, j] * t[j]
        out[i] = value
    return out


@wp.func
def _mesh_product(
    starts: wp.array[int], neighbors: wp.array[int], blocks: wp.array[Any], factor: Any, i: int, v: wp.array[Any]
):
    """(A v)_i of a particle-local vector v: D_i v_i plus A_ij v_j over the mesh neighbors j in list order."""
    own = _factor_product(factor, wp.vector(v[3 * i], v[3 * i + 1], v[3 * i + 2]))
    t0, t1, t2 = own[0], own[1], own[2]
    for e in range(starts[i], starts[i + 1]):
        j = 3 * neighbors[e]
        b = 9 * e
        t0 += blocks[b] * v[j] + blocks[b + 1] * v[j + 1] + blocks[b + 2] * v[j + 2]
        t1 += blocks[b + 3] * v[j] + blocks[b + 4] * v[j + 1] + blocks[b + 5] * v[j + 2]
        t2 += blocks[b + 6] * v[j] + blocks[b + 7] * v[j + 1] + blocks[b + 8] * v[j + 2]
    return wp.vector(t0, t1, t2)


@wp.kernel
def _power_step(
    starts: wp.array[int],
    neighbors: wp.array[int],
    blocks: wp.array[Any],
    factors: wp.array[Any],
    u: wp.array[Any],
    norms: wp.array[Any],
    step: int,
    w: wp.array[Any],
):
    """w = D^-1 A (u / ||u||), with ||u|| = norms[step]."""
    i = wp.tid()
    factor = factors[i]
    v = _cholesky_solve(factor, _mesh_product(starts, neighbors, blocks, factor, i, u))
    length = norms[step]
    for c in range(3):
        w[3 * i + c] = v[c] / length


@wp.kernel
def _norm(u: wp.array[Any], norms: wp.array[Any], step: int):
    """norms[step] = ||u||: each lane sums a fixed stride of u, then the block sums the lanes in a fixed tree."""
    _block, lane = wp.tid()
    total = u.dtype(0.0)
    for k in range(lane, u.shape[0], wp.block_dim()):
        total += u[k] * u[k]
    s = wp.tile_sum(wp.tile(total, preserve_type=True))[0]
    if lane == 0:
        norms[step] = wp.sqrt(s)


@wp.kernel
def _coefficients(
    norms: wp.array[Any],
    step: int,
    degree: int,
    safety: Any,
    kappa: Any,
    coefficients: wp.array[Any],
    status: wp.array[int],
):
    """The Chebyshev coefficients of [lmax / kappa, lmax], lmax = safety * norms[step]: c_0 = 1 / theta, then
    (rho_j rho_{j-1}, 2 rho_j / delta) for the steps j = 1 .. degree - 1; lmax last. A factorization that already
    failed keeps its status: a particle pivot that never factored leaves a zero Cholesky factor, whose power steps
    are not finite, and NONFINITE would replace NON_POSITIVE_PIVOT."""
    if status[0] != 0:
        return
    estimate = norms[step]
    if not wp.isfinite(estimate):
        wp.atomic_max(status, 0, _NONFINITE)
        return
    if estimate <= norms.dtype(0.0):
        wp.atomic_max(status, 0, _NON_POSITIVE_PIVOT)
        return
    one = norms.dtype(1.0)
    two = norms.dtype(2.0)
    lmax = safety * estimate
    lmin = lmax / kappa
    theta = (lmax + lmin) / two
    delta = (lmax - lmin) / two
    sigma = theta / delta
    rho = one / sigma
    coefficients[0] = one / theta
    for j in range(1, degree):
        following = one / (two * sigma - rho)
        coefficients[2 * j] = following * rho
        coefficients[2 * j + 1] = two * following / delta
        rho = following
    coefficients[2 * degree] = lmax


@wp.kernel
def _first_step(
    factors: wp.array[Any],
    x_start: int,
    r: wp.array[Any],
    coefficients: wp.array[Any],
    d: wp.array[Any],
    z: wp.array[Any],
    masked: int,
    state: wp.array[_DeviceResult],
    error: wp.array[int],
):
    """d = c_0 D^-1 r and z = d on the particle rows."""
    i = wp.tid()
    enabled = 1
    if masked != 0:
        enabled = state[0].enabled
    base = x_start + 3 * i
    v = _cholesky_solve(factors[i], wp.vector(r[base], r[base + 1], r[base + 2]))
    c = coefficients[0]
    for k in range(3):
        value = c * v[k]
        d[3 * i + k] = value
        if enabled != 0:
            z[base + k] = value
            if not wp.isfinite(value):
                wp.atomic_max(error, 0, _NONFINITE)


@wp.kernel
def _next_step(
    starts: wp.array[int],
    neighbors: wp.array[int],
    blocks: wp.array[Any],
    factors: wp.array[Any],
    x_start: int,
    residual_in: wp.array[Any],
    residual_offset: int,
    residual_out: wp.array[Any],
    coefficients: wp.array[Any],
    j: int,
    last: int,
    previous: wp.array[Any],
    following: wp.array[Any],
    z: wp.array[Any],
    masked: int,
    state: wp.array[_DeviceResult],
    error: wp.array[int],
):
    """Step j: res -= A d_previous, d_following = a_j d_previous + b_j D^-1 res, z += d_following. Every particle
    reads only its own residual, so ``residual_in`` may be ``residual_out``; the directions alternate between two
    buffers."""
    i = wp.tid()
    enabled = 1
    if masked != 0:
        enabled = state[0].enabled
    factor = factors[i]
    product = _mesh_product(starts, neighbors, blocks, factor, i, previous)
    at = residual_offset + 3 * i
    rest = wp.vector(residual_in[at] - product[0], residual_in[at + 1] - product[1], residual_in[at + 2] - product[2])
    v = _cholesky_solve(factor, rest)
    alpha, beta = coefficients[2 * j], coefficients[2 * j + 1]
    base = x_start + 3 * i
    for k in range(3):
        value = alpha * previous[3 * i + k] + beta * v[k]
        if last == 0:
            residual_out[3 * i + k] = rest[k]
            following[3 * i + k] = value
        if enabled != 0:
            total = z[base + k] + value
            z[base + k] = total
            if not wp.isfinite(total):
                wp.atomic_max(error, 0, _NONFINITE)


def coefficients_reference(lmax: float, degree: int) -> np.ndarray:
    """Host FP64 coefficients of ``_coefficients`` for a given lmax (tests and offline references)."""
    lmin = lmax / KAPPA
    theta, delta = 0.5 * (lmax + lmin), 0.5 * (lmax - lmin)
    sigma = theta / delta
    rho = 1.0 / sigma
    out = np.zeros(2 * degree + 1)
    out[0] = 1.0 / theta
    for j in range(1, degree):
        following = 1.0 / (2.0 * sigma - rho)
        out[2 * j], out[2 * j + 1] = following * rho, 2.0 * following / delta
        rho = following
    out[2 * degree] = lmax
    return out


class ParticleChebyshev:
    """Chebyshev polynomial over block Jacobi on the dynamic-particle rows (module docstring)."""

    method = "chebyshev"

    def __init__(self, workspace, degree: int):
        if degree not in DEGREES:
            raise ValueError(f"chebyshev degree must be one of {DEGREES}, not {degree!r}")
        self.degree = int(degree)
        self.factors = workspace._x_cholesky
        self.x_start = int(workspace.layout.x_scalar_offset)
        self.particle_count = int(workspace.layout.dynamic_particle_count)
        self.device = workspace.device
        self.dtype = workspace.dtype
        self._arrays = None
        self._scratch = ()
        # The unmasked application runs the masked kernels with this state; its error flag is never read.
        self._state = wp.zeros(1, dtype=_DeviceResult, device=self.device)
        self._error = wp.zeros(1, dtype=int, device=self.device)

    def prepare(self, workspace, topology) -> None:
        """Build the mesh neighbor lists and their blocks, the power start vector and the work vectors."""
        count = self.particle_count
        offsets, neighbors = mesh_adjacency(topology.tet_indices, np.asarray(topology.particle_to_dynamic), count)
        device, dtype = self.device, self.dtype
        start = np.random.default_rng(START_SEED).standard_normal(3 * count)
        start /= np.linalg.norm(start)
        self.order = wp.array(np.arange(count, dtype=np.int32), dtype=int, device=device)
        self.starts = wp.array(offsets.astype(np.int32), dtype=int, device=device)
        self.neighbors = wp.array(neighbors.astype(np.int32), dtype=int, device=device)
        self.blocks = wp.zeros(9 * len(neighbors), dtype=dtype, device=device)
        # _gather_blocks fills a lower and an upper list; every neighbor is in the first one here.
        self._empty_starts = wp.zeros(count + 1, dtype=int, device=device)
        self._empty_neighbors = wp.zeros(0, dtype=int, device=device)
        self._empty_blocks = wp.zeros(0, dtype=dtype, device=device)
        self.start = wp.array(start, dtype=dtype, device=device)
        self.power = (wp.zeros(3 * count, dtype=dtype, device=device), wp.zeros(3 * count, dtype=dtype, device=device))
        self.norms = wp.zeros(POWER_STEPS + 1, dtype=dtype, device=device)
        self.coefficients = wp.zeros(2 * self.degree + 1, dtype=dtype, device=device)
        self.residual = wp.zeros(3 * count, dtype=dtype, device=device)
        self.directions = (
            wp.zeros(3 * count, dtype=dtype, device=device),
            wp.zeros(3 * count, dtype=dtype, device=device),
        )
        self._arrays = (
            self.order,
            self.starts,
            self.neighbors,
            self.blocks,
            self._empty_starts,
            self._empty_neighbors,
            self._empty_blocks,
            self.start,
            *self.power,
            self.norms,
            self.coefficients,
        )
        # Application scratch: bound to PCG plans through the signature, not part of the factor.
        self._scratch = (self.residual, *self.directions)

    def _require_prepared(self):
        if self._arrays is None:
            raise ValueError(
                "The chebyshev preconditioner has no tet topology: it is prepared by SolverMonolithic, not by a bare "
                "linear workspace"
            )

    def buffers(self) -> tuple:
        """The factor storage: neighbor lists and blocks, power vectors and norms, coefficients."""
        return () if self._arrays is None else self._arrays

    def signature(self) -> tuple:
        """The factor storage and the application scratch (residual and directions)."""
        return (
            self.method,
            self.degree,
            self.x_start,
            self.particle_count,
            tuple((a.ptr, a.shape, str(a.dtype)) for a in (*self.buffers(), *self._scratch)),
        )

    @property
    def lmax(self) -> float:
        """The upper end of the current interval (a host read, for tests and diagnostics)."""
        return float(self.coefficients.numpy()[2 * self.degree])

    def factor(self, workspace, tolerance) -> None:
        """Read the neighbor blocks of the current assembly, estimate lambda_max and set the coefficients."""
        self._require_prepared()
        if not self.particle_count:
            return
        matrix = workspace.k_global_scalar_bsr
        device = self.device
        wp.launch(
            _gather_blocks,
            (self.particle_count, 3),
            [
                matrix.offsets,
                matrix.columns,
                matrix.values,
                workspace.scale,
                self.order,
                self.x_start,
                self.particle_count,
                self.starts,
                self.neighbors,
                self.blocks,
                self._empty_starts,
                self._empty_neighbors,
                self._empty_blocks,
                workspace._status,
            ],
            device=device,
        )
        self._norm(self.start, 0)
        source = self.start
        for step in range(POWER_STEPS):
            target = self.power[step % 2]
            wp.launch(
                _power_step,
                self.particle_count,
                [self.starts, self.neighbors, self.blocks, self.factors, source, self.norms, step, target],
                device=device,
            )
            self._norm(target, step + 1)
            source = target
        wp.launch(
            _coefficients,
            1,
            [
                self.norms,
                POWER_STEPS,
                self.degree,
                self.dtype(SAFETY),
                self.dtype(KAPPA),
                self.coefficients,
                workspace._status,
            ],
            device=device,
        )

    def _norm(self, u, step):
        wp.launch_tiled(_norm, dim=[1], inputs=[u, self.norms, step], block_dim=NORM_THREADS, device=self.device)

    def apply(self, r: wp.array, z: wp.array, *, state=None, error=None) -> None:
        self._require_prepared()
        masked = state is not None
        state, error = (state, error) if masked else (self._state, self._error)
        count, device = self.particle_count, self.device
        wp.launch(
            _first_step,
            count,
            [self.factors, self.x_start, r, self.coefficients, self.directions[0], z, int(masked), state, error],
            device=device,
        )
        for j in range(1, self.degree):
            first = j == 1
            wp.launch(
                _next_step,
                count,
                [
                    self.starts,
                    self.neighbors,
                    self.blocks,
                    self.factors,
                    self.x_start,
                    r if first else self.residual,
                    self.x_start if first else 0,
                    self.residual,
                    self.coefficients,
                    j,
                    int(j == self.degree - 1),
                    self.directions[(j - 1) % 2],
                    self.directions[j % 2],
                    z,
                    int(masked),
                    state,
                    error,
                ],
                device=device,
            )


def _declare_overloads():
    """Declare the kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, matrix in ((wp.float32, wp.mat33f), (wp.float64, wp.mat33d)):
        scalars = wp.array[dtype]
        factors = wp.array[matrix]
        wp.overload(_power_step, {"blocks": scalars, "factors": factors, "u": scalars, "norms": scalars, "w": scalars})
        wp.overload(_norm, {"u": scalars, "norms": scalars})
        wp.overload(_coefficients, {"norms": scalars, "safety": dtype, "kappa": dtype, "coefficients": scalars})
        wp.overload(
            _first_step, {"factors": factors, "r": scalars, "coefficients": scalars, "d": scalars, "z": scalars}
        )
        wp.overload(
            _next_step,
            {
                "blocks": scalars,
                "factors": factors,
                "residual_in": scalars,
                "residual_out": scalars,
                "coefficients": scalars,
                "previous": scalars,
                "following": scalars,
                "z": scalars,
            },
        )


_declare_overloads()
