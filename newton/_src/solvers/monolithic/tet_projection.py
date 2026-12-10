# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cooperative FP32 Smith nodal projection on CUDA, one warp per element."""

import warp as wp

from .tet_material import mat1212

wp.set_module_options({"enable_backward": False})


@wp.func_native("""
#ifdef __CUDA_ARCH__
    // A block has exactly one warp. Each lane owns independent rows of a rotation.
    constexpr unsigned mask = 0xffffffffu;
    constexpr int n = 12;
    const int lane = threadIdx.x;
    __shared__ float h[n][n];
    __shared__ float vectors[n][n];
    for (int index = lane; index < n*n; index += 32) {
        int i = index / n, j = index % n;
        h[i][j] = matrices.data[tet].data[i][j];
        vectors[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncwarp(mask);
    float scale, off_max;
    // Check after the final sweep as well. Preserve the scalar implementation's
    // pivot order, cutoffs, iteration limit and final convergence criterion.
    for (int sweep = 0; sweep <= 20; ++sweep) {
        scale = 0.0f;
        off_max = 0.0f;
        if (lane < n) {
            scale = fabsf(h[lane][lane]);
            for (int j = lane+1; j < n; ++j)
                off_max = fmaxf(off_max, fabsf(h[lane][j]));
        }
        for (int delta = 16; delta; delta /= 2) {
            scale = fmaxf(scale, __shfl_xor_sync(mask, scale, delta));
            off_max = fmaxf(off_max, __shfl_xor_sync(mask, off_max, delta));
        }
        scale = fmaxf(scale, 1.0e-20f);
        if (sweep == 20 || off_max <= epsilon * scale)
            break;
        for (int p = 0; p < n-1; ++p) {
            for (int q = p+1; q < n; ++q) {
                float off = h[p][q];
                if (fabsf(off) <= 0.1f * epsilon * scale)
                    continue;
                float hp = h[p][p], hq = h[q][q];
                float theta = 0.5f * atan2f(2.0f*off, hq-hp);
                float c = cosf(theta), s = sinf(theta);
                // All lanes have read this pivot before its diagonals are updated.
                __syncwarp(mask);
                if (lane == p) {
                    h[p][p] = c*c*hp - 2.0f*c*s*off + s*s*hq;
                    h[q][q] = s*s*hp + 2.0f*c*s*off + c*c*hq;
                    h[p][q] = h[q][p] = 0.0f;
                }
                if (lane < n) {
                    if (lane != p && lane != q) {
                        float a = h[lane][p], b = h[lane][q];
                        h[lane][p] = h[p][lane] = c*a - s*b;
                        h[lane][q] = h[q][lane] = s*a + c*b;
                    }
                    float a = vectors[lane][p], b = vectors[lane][q];
                    vectors[lane][p] = c*a - s*b;
                    vectors[lane][q] = s*a + c*b;
                }
                __syncwarp(mask);
            }
        }
    }
    if (!(off_max <= 8.0f*epsilon*scale)) {
        if (lane == 0) {
            valid.data[tet] = 0;
            atomicMax(flags.data, 5);
        }
        return;
    }
    for (int index = lane; index < n*n; index += 32) {
        int i = index / n, j = index % n;
        if (i > j)
            continue;
        float value = 0.0f;
        for (int k = 0; k < n; ++k)
            value += vectors[i][k] * fmaxf(h[k][k], 0.0f) * vectors[j][k];
        matrices.data[tet].data[i][j] = value;
        matrices.data[tet].data[j][i] = value;
    }
#endif
""")
def _jacobi_warp(tet: int, matrices: wp.array[mat1212], valid: wp.array[int], flags: wp.array[int], epsilon: float): ...


@wp.kernel(enable_backward=False)
def project_smith_elements(matrices: wp.array[mat1212], valid: wp.array[int], flags: wp.array[int], epsilon: float):
    tet = wp.tid() // 32
    if valid[tet] != 0:
        _jacobi_warp(tet, matrices, valid, flags, epsilon)
