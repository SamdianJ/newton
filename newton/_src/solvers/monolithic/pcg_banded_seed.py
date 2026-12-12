# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional FP32 initial guess for a small explicitly assembled shell operator."""

import numpy as np


class BandedSeed:
    """Reuse a band factor only while its solution has a small residual on the current matrix."""

    def __init__(self):
        from scipy import linalg, sparse

        self.linalg = linalg
        self.sparse = sparse
        self.order = None
        self.factor = None

    def _factorize(self, matrix):
        if self.order is None:
            self.order = self.sparse.csgraph.reverse_cuthill_mckee(matrix, symmetric_mode=True)
        symmetric = (matrix + matrix.T) * np.float32(0.5)
        permuted = symmetric[self.order][:, self.order].tocoo()
        width = int(np.max(permuted.row - permuted.col, initial=0))
        if width > 768:
            # An earlier permutation can become a poor fit when contacts change.
            self.order = self.sparse.csgraph.reverse_cuthill_mckee(matrix, symmetric_mode=True)
            permuted = symmetric[self.order][:, self.order].tocoo()
            width = int(np.max(permuted.row - permuted.col, initial=0))
            if width > 768:
                self.factor = None
                return False
        band = np.zeros((width + 1, matrix.shape[0]), dtype=np.float32, order="F")
        lower = permuted.row >= permuted.col
        band[permuted.row[lower] - permuted.col[lower], permuted.col[lower]] = permuted.data[lower]
        try:
            self.factor = self.linalg.cholesky_banded(band, lower=True, overwrite_ab=True, check_finite=False)
        except np.linalg.LinAlgError:
            self.factor = None
        return self.factor is not None

    def _solve_factor(self, rhs):
        solution = np.empty_like(rhs)
        solution[self.order] = self.linalg.cho_solve_banded((self.factor, True), rhs[self.order], check_finite=False)
        return solution

    def solve(self, matrix, rhs):
        if not np.isfinite(rhs).all() or not np.isfinite(matrix.data).all() or not np.any(rhs):
            return None
        # The factor, updates and matvecs are FP32. Use a wider scalar norm to
        # decide whether a candidate is worth publishing across the FP32 range.
        rhs_norm = np.linalg.norm(rhs.astype(np.float64))

        def relative(residual):
            return np.linalg.norm(residual.astype(np.float64)) / rhs_norm

        ratio = np.inf
        if self.factor is not None:
            result = self._solve_factor(rhs)
            ratio = relative(rhs - matrix @ result)
        if not np.isfinite(ratio) or ratio > 0.015:
            if not self._factorize(matrix):
                return None
            result = self._solve_factor(rhs)
            ratio = relative(rhs - matrix @ result)
        if not np.isfinite(ratio) or ratio > 0.025:
            return None
        for _ in range(3):
            if ratio <= 5e-6:
                break
            trial = result + self._solve_factor(rhs - matrix @ result)
            trial_ratio = relative(rhs - matrix @ trial)
            if not np.isfinite(trial_ratio) or trial_ratio >= ratio:
                break
            result, ratio = trial, trial_ratio
        return result

    def prepare(self, plan, regularization):
        offsets = plan.offsets.numpy()
        count = int(offsets[-1])
        if offsets[0] != 0 or np.any(np.diff(offsets) < 0) or count > min(plan.columns.size, plan.values.size):
            return
        if count == 0:
            return
        columns = plan.columns[:count].numpy()
        if columns.min() < 0 or columns.max() >= plan.n:
            return
        values = plan.values[:count].numpy()
        scale = plan.scale.numpy()
        rows = np.repeat(np.arange(plan.n, dtype=np.int32), np.diff(offsets))
        matrix = self.sparse.csr_matrix(
            (values * scale[columns] * scale[rows], columns, offsets), shape=(plan.n, plan.n)
        )
        matrix.setdiag(matrix.diagonal() + np.float32(regularization))
        result = self.solve(matrix, plan.rhs.numpy())
        if result is not None:
            plan.y.assign(result)
            plan.zero_guess.fill_(0)
