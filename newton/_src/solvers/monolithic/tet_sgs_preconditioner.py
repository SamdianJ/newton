# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Linearized colored block symmetric Gauss-Seidel on the dynamic-particle rows (the ``"sgs"`` preconditioner).

Let A be the particle rows and columns of the matrix the PCG solves, Khat = S K S + lambda I, restricted to the 3x3
blocks of the diagonal and of tet-mesh neighbors (two dynamic particles of one tet). Couplings to other particles
(contact between bodies) and to other actors stay out of A. With A = D + L + L^T, D its block diagonal and L the
blocks (i, j) whose neighbor j has a lower color than i, one sweep applies

    z = M^-1 r,  M = (D + L) D^-1 (D + L)^T,

which is symmetric positive definite whenever D is (the particle 3x3 Cholesky factors of block Jacobi exist).
``sweeps = 2`` continues with a symmetric Gauss-Seidel iteration from that z, z <- z + M^-1 (r - A z). The two-sweep
operator M^-1 (2 M - A) M^-1 is symmetric positive definite whenever D is, also for an indefinite A: with
B = D^-1/2 L D^-1/2, D^-1/2 (2 M - A) D^-1/2 = (I + B)(I + B)^T + B B^T.

The coloring is static: ``prepare`` colors the tet-mesh adjacency of the dynamic particles with DSatur (ties by degree,
then particle index), so neighbors differ in color; every color costs one kernel launch per sweep direction, and
DSatur needs fewer colors than coloring by decreasing degree on the armadillo meshes (8 instead of 9 and 10). It then
splits every particle's neighbors into a lower and an upper list. ``factor`` reads the blocks of A from the assembled
matrix into those lists after every assembly; the pattern of the assembled matrix changes with contact, so no index
into it is kept. An application sweeps the colors
forward over the lower lists, then backward over the upper lists (the highest color's backward step is the identity
and is skipped). One CUDA warp gathers the neighbors of one particle and sums their products in a fixed order, so two
applications of the same input are bit-identical. D^-1 is applied with the block Jacobi Cholesky factors, in the
arithmetic of block Jacobi: a particle without neighbors is preconditioned exactly as block Jacobi does.
"""

import heapq
from typing import Any

import numpy as np
import warp as wp

from .pcg_production_kernels import _NONFINITE, _DeviceResult

wp.set_module_options({"enable_backward": False})

SWEEPS = (1, 2)
"""Accepted ``sweeps`` values."""
GATHER_THREADS = 32
"""CUDA threads that gather the neighbors of one particle (one warp)."""


@wp.func
def _cholesky_solve(lower: Any, v: Any):
    """D^-1 v with the 3x3 Cholesky factor of D, in the arithmetic of the block Jacobi kernels."""
    out = wp.vector(v[0], v[1], v[2])
    for i in range(3):
        value = v[i]
        for j in range(i):
            value -= lower[i, j] * out[j]
        out[i] = value / lower[i, i]
    for k in range(3):
        i = 2 - k
        value = out[i]
        for j in range(i + 1, 3):
            value -= lower[j, i] * out[j]
        out[i] = value / lower[i, i]
    return out


@wp.func
def _neighbor_sum(
    starts: wp.array[int],
    neighbors: wp.array[int],
    blocks: wp.array[Any],
    position: int,
    lane: int,
    stride: int,
    x_start: int,
    z: wp.array[Any],
    total: Any,
):
    """This lane's share of sum_j A_ij z_j over one neighbor list of the particle at ``position``, added to
    ``total``."""
    t0, t1, t2 = total[0], total[1], total[2]
    for e in range(starts[position] + lane, starts[position + 1], stride):
        j = x_start + 3 * neighbors[e]
        b = 9 * e
        t0 += blocks[b] * z[j] + blocks[b + 1] * z[j + 1] + blocks[b + 2] * z[j + 2]
        t1 += blocks[b + 3] * z[j] + blocks[b + 4] * z[j + 1] + blocks[b + 5] * z[j + 2]
        t2 += blocks[b + 6] * z[j] + blocks[b + 7] * z[j + 1] + blocks[b + 8] * z[j + 2]
    return wp.vector(t0, t1, t2)


@wp.kernel
def _sweep_color(
    order: wp.array[int],
    first: int,
    starts: wp.array[int],
    neighbors: wp.array[int],
    blocks: wp.array[Any],
    other_starts: wp.array[int],
    other_neighbors: wp.array[int],
    other_blocks: wp.array[Any],
    both: int,
    correction: int,
    factors: wp.array[Any],
    x_start: int,
    r: wp.array[Any],
    z: wp.array[Any],
    masked: int,
    state: wp.array[_DeviceResult],
    error: wp.array[int],
):
    """Update the particles of one color: z_i = D_i^-1 (r_i - s_i), or z_i -= D_i^-1 s_i with ``correction``, where
    s_i sums A_ij z_j over the given neighbor list (and the other list with ``both``).

    Every read comes first, so the loads of one particle overlap; only the writes wait for the mask (reads change
    nothing while the solve is disabled)."""
    block, lane = wp.tid()
    position = first + block
    particle = order[position]
    enabled = 1
    if masked != 0:
        enabled = state[0].enabled
    base = x_start + 3 * particle
    factor = factors[particle]
    r0, r1, r2 = r[base], r[base + 1], r[base + 2]
    stride = wp.block_dim()
    total = _neighbor_sum(
        starts,
        neighbors,
        blocks,
        position,
        lane,
        stride,
        x_start,
        z,
        wp.vector(z.dtype(0.0), z.dtype(0.0), z.dtype(0.0)),
    )
    if both != 0:
        total = _neighbor_sum(other_starts, other_neighbors, other_blocks, position, lane, stride, x_start, z, total)
    s = wp.tile_sum(wp.tile(total, preserve_type=True))[0]
    if lane == 0 and enabled != 0:
        if correction != 0:
            v = _cholesky_solve(factor, s)
            for i in range(3):
                v[i] = z[base + i] - v[i]
        else:
            v = _cholesky_solve(factor, wp.vector(r0 - s[0], r1 - s[1], r2 - s[2]))
        for i in range(3):
            z[base + i] = v[i]
            if not wp.isfinite(v[i]):
                wp.atomic_max(error, 0, _NONFINITE)


@wp.kernel
def _gather_blocks(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    scale: wp.array[Any],
    order: wp.array[int],
    x_start: int,
    particle_count: int,
    lower_starts: wp.array[int],
    lower_neighbors: wp.array[int],
    lower_blocks: wp.array[Any],
    upper_starts: wp.array[int],
    upper_neighbors: wp.array[int],
    upper_blocks: wp.array[Any],
    status: wp.array[int],
):
    """Row a of every neighbor block of the particle at ``position``: S_i K_ij S_j from the assembled matrix, zero
    where the matrix holds no entry. Rows and neighbor lists are sorted by column, so one merge reads the row."""
    position, a = wp.tid()
    zero = values.dtype(0.0)
    for e in range(lower_starts[position], lower_starts[position + 1]):
        for b in range(3):
            lower_blocks[9 * e + 3 * a + b] = zero
    for e in range(upper_starts[position], upper_starts[position + 1]):
        for b in range(3):
            upper_blocks[9 * e + 3 * a + b] = zero
    row = x_start + 3 * order[position] + a
    lower = lower_starts[position]
    lower_end = lower_starts[position + 1]
    upper = upper_starts[position]
    upper_end = upper_starts[position + 1]
    for k in range(offsets[row], offsets[row + 1]):
        column = columns[k]
        local = column - x_start
        if local >= 0 and local < 3 * particle_count:
            particle = local // 3
            b = local - 3 * particle
            # S_i S_j as one product: the (j, i) entry rounds to the transpose of the (i, j) entry bit for bit.
            value = values[k] * (scale[row] * scale[column])
            if not wp.isfinite(value):
                wp.atomic_max(status, 0, _NONFINITE)
            while lower < lower_end and lower_neighbors[lower] < particle:
                lower += 1
            if lower < lower_end and lower_neighbors[lower] == particle:
                lower_blocks[9 * lower + 3 * a + b] = value
            while upper < upper_end and upper_neighbors[upper] < particle:
                upper += 1
            if upper < upper_end and upper_neighbors[upper] == particle:
                upper_blocks[9 * upper + 3 * a + b] = value


def mesh_adjacency(tet_indices: np.ndarray, particle_to_dynamic: np.ndarray, count: int):
    """The tet-mesh adjacency of the dynamic particles as sorted CSR (offsets, neighbors), without self loops."""
    tets = np.asarray(tet_indices, dtype=np.int64).reshape(-1, 4)
    mapping = np.asarray(particle_to_dynamic, dtype=np.int64)
    rows, columns = [], []
    for a in range(4):
        for b in range(4):
            if a != b and len(tets):
                i, j = mapping[tets[:, a]], mapping[tets[:, b]]
                keep = (i >= 0) & (j >= 0)
                rows.append(i[keep])
                columns.append(j[keep])
    keys = np.unique(np.concatenate(rows) * count + np.concatenate(columns)) if rows else np.empty(0, np.int64)
    offsets = np.r_[0, np.cumsum(np.bincount(keys // count, minlength=count))].astype(np.int64)
    return offsets, (keys % count).astype(np.int64)


def greedy_coloring(offsets: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    """DSatur coloring: the uncolored particle with the most distinct neighbor colors (then the highest degree, then
    the lowest index) takes the lowest color its neighbors leave free."""
    count = len(offsets) - 1
    color = np.full(count, -1, dtype=np.int64)
    degree = np.diff(offsets)
    saturation = [set() for _ in range(count)]
    heap = [(0, -int(degree[particle]), particle) for particle in range(count)]
    heapq.heapify(heap)
    while heap:
        negative, _, particle = heapq.heappop(heap)
        if color[particle] >= 0 or -negative != len(saturation[particle]):
            continue  # Colored already, or an entry from before the particle's saturation grew.
        used = saturation[particle]
        value = 0
        while value in used:
            value += 1
        color[particle] = value
        for neighbor in neighbors[offsets[particle] : offsets[particle + 1]].tolist():
            if color[neighbor] < 0 and value not in saturation[neighbor]:
                saturation[neighbor].add(value)
                heapq.heappush(heap, (-len(saturation[neighbor]), -int(degree[neighbor]), neighbor))
    return color


class ParticleSgs:
    """Colored block symmetric Gauss-Seidel on the dynamic-particle rows (module docstring)."""

    method = "sgs"

    def __init__(self, workspace, sweeps: int):
        if sweeps not in SWEEPS:
            raise ValueError(f"sgs sweeps must be one of {SWEEPS}, not {sweeps!r}")
        self.sweeps = int(sweeps)
        self.factors = workspace._x_cholesky
        self.x_start = int(workspace.layout.x_scalar_offset)
        self.particle_count = int(workspace.layout.dynamic_particle_count)
        self.device = workspace.device
        self.dtype = workspace.dtype
        self.color_starts = None
        self._arrays = None
        # The unmasked application runs the masked kernels with this state; its error flag is never read.
        self._state = wp.zeros(1, dtype=_DeviceResult, device=self.device)
        self._error = wp.zeros(1, dtype=int, device=self.device)

    def prepare(self, workspace, topology) -> None:
        """Color the tet-mesh adjacency and allocate the neighbor lists and their blocks."""
        count = self.particle_count
        mapping = np.asarray(topology.particle_to_dynamic)
        offsets, neighbors = mesh_adjacency(topology.tet_indices, mapping, count)
        color = greedy_coloring(offsets, neighbors)
        colors = int(color.max()) + 1 if count else 0
        order = np.lexsort((np.arange(count), color))
        self.color_starts = tuple(int(v) for v in np.searchsorted(color[order], np.arange(colors + 1)))
        self.color = color
        lists = {}
        for name, keep in (("lower", np.less), ("upper", np.greater)):
            starts, entries = [0], []
            for particle in order:
                row = neighbors[offsets[particle] : offsets[particle + 1]]
                row = row[keep(color[row], color[particle])]
                entries.append(row)
                starts.append(starts[-1] + len(row))
            flat = np.concatenate(entries) if entries else np.empty(0, np.int64)
            lists[name] = (
                wp.array(np.asarray(starts, dtype=np.int32), dtype=int, device=self.device),
                wp.array(flat.astype(np.int32), dtype=int, device=self.device),
                wp.zeros(9 * len(flat), dtype=self.dtype, device=self.device),
            )
        self.order = wp.array(order.astype(np.int32), dtype=int, device=self.device)
        self.lower_starts, self.lower_neighbors, self.lower_blocks = lists["lower"]
        self.upper_starts, self.upper_neighbors, self.upper_blocks = lists["upper"]
        self._arrays = (
            self.order,
            self.lower_starts,
            self.lower_neighbors,
            self.lower_blocks,
            self.upper_starts,
            self.upper_neighbors,
            self.upper_blocks,
        )

    def _require_prepared(self):
        if self._arrays is None:
            raise ValueError(
                "The sgs preconditioner has no tet topology: it is prepared by SolverMonolithic, not by a bare "
                "linear workspace"
            )

    def buffers(self) -> tuple:
        return () if self._arrays is None else self._arrays

    def signature(self) -> tuple:
        return (
            self.method,
            self.sweeps,
            self.x_start,
            self.particle_count,
            self.color_starts,
            tuple((a.ptr, a.shape, str(a.dtype)) for a in self.buffers()),
        )

    def factor(self, workspace, tolerance) -> None:
        """Read the neighbor blocks of the current assembly (S, lambda and the Cholesky factors are current)."""
        self._require_prepared()
        if not self.particle_count:
            return
        matrix = workspace.k_global_scalar_bsr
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
                self.lower_starts,
                self.lower_neighbors,
                self.lower_blocks,
                self.upper_starts,
                self.upper_neighbors,
                self.upper_blocks,
                workspace._status,
            ],
            device=self.device,
        )

    def _sweep(self, color, lists, *, both, correction, r, z, masked, state, error):
        first, last = self.color_starts[color], self.color_starts[color + 1]
        other = self._lists("upper" if lists == "lower" else "lower")
        wp.launch_tiled(
            _sweep_color,
            dim=[last - first],
            inputs=[
                self.order,
                first,
                *self._lists(lists),
                *other,
                int(both),
                int(correction),
                self.factors,
                self.x_start,
                r,
                z,
                int(masked),
                state,
                error,
            ],
            block_dim=GATHER_THREADS,
            device=self.device,
        )

    def _lists(self, name):
        if name == "lower":
            return self.lower_starts, self.lower_neighbors, self.lower_blocks
        return self.upper_starts, self.upper_neighbors, self.upper_blocks

    def apply(self, r: wp.array, z: wp.array, *, state=None, error=None) -> None:
        self._require_prepared()
        colors = len(self.color_starts) - 1
        masked = state is not None
        state, error = (state, error) if masked else (self._state, self._error)
        common = {"r": r, "z": z, "masked": masked, "state": state, "error": error}
        for color in range(colors):
            self._sweep(color, "lower", both=False, correction=False, **common)
        for color in reversed(range(colors - 1)):
            self._sweep(color, "upper", both=False, correction=True, **common)
        for _ in range(self.sweeps - 1):
            # z <- z + M^-1 (r - A z) as one forward and one backward Gauss-Seidel sweep in place. The lowest color's
            # forward step repeats the backward step just taken, so it is skipped, as is the highest color's
            # backward step.
            for color in range(1, colors):
                self._sweep(color, "lower", both=True, correction=False, **common)
            for color in reversed(range(colors - 1)):
                self._sweep(color, "upper", both=True, correction=False, **common)


def _declare_overloads():
    """Declare the kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, matrix in ((wp.float32, wp.mat33f), (wp.float64, wp.mat33d)):
        scalars = wp.array[dtype]
        wp.overload(
            _sweep_color,
            {"blocks": scalars, "other_blocks": scalars, "factors": wp.array[matrix], "r": scalars, "z": scalars},
        )
        wp.overload(
            _gather_blocks, {"values": scalars, "scale": scalars, "lower_blocks": scalars, "upper_blocks": scalars}
        )


_declare_overloads()
