# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Native shell E/r with projected or exact element tangents.

The element tangent has three terms: the membrane, the bending material (stiffness of the curvature change) and the
bending geometry (bending stress times the second derivative of the curvature). The projected form keeps the positive
part of the membrane term and leaves the bending geometry out, so it is positive semidefinite; the exact form is the
derivative of the residual.

An orthotropic face adds stiffness to the isotropic energies in the warp (1) and weft (2) axes of its reference frame:
a E11^2 / 2 + b E22^2 / 2 + d (2 E12)^2 / 2 in the Green strain E, and p k11^2 / 2 + q k22^2 / 2 in the curvature k.

Damping and drag are added by a second kernel, launched only for a batch that has them. They are potentials of the
step: the internal ones quadratic in the change of the strain and of the curvature since the step start, scaled by a
relaxation time over the time step; the drag cubic in the velocity.

The six-node curvature convention follows Mochi's fem_shell element. Missing
neighbors are eliminated by affine extrapolation before differentiation.
"""

from functools import lru_cache

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})


@lru_cache(maxsize=4)
def _kernels(dtype, orthotropic):
    """The element kernel. ``orthotropic`` is resolved at code generation: a branch at run time would change how the
    CUDA compiler contracts the isotropic arithmetic, and with it the rounding of every batch of isotropic sheets."""

    vec = wp.types.vector(3, dtype)
    points_type = wp.types.matrix((6, 3), dtype)
    normals_type = wp.types.matrix((4, 3), dtype)
    jac_type = wp.types.matrix((3, 18), dtype)
    mat6 = wp.types.matrix((6, 6), dtype)
    mat2 = wp.types.matrix((2, 2), dtype)
    mat3 = wp.types.matrix((3, 3), dtype)
    vec6 = wp.types.vector(6, dtype)
    map_type = wp.types.matrix((6, 9), dtype)

    @wp.func
    def curvature(p: points_type, dp: points_type):
        normals = normals_type()
        derivatives = normals_type()
        for face in range(4):
            a, b, c = int(0), int(1), int(2)
            if face > 0:
                opposite = face - 1
                a, b, c = 3 + opposite, (opposite + 2) % 3, (opposite + 1) % 3
            u, v = p[b] - p[a], p[c] - p[a]
            du, dv = dp[b] - dp[a], dp[c] - dp[a]
            cross = wp.cross(u, v)
            length = wp.length(cross)
            normal = cross / length
            dn = wp.cross(du, v) + wp.cross(u, dv)
            normals[face] = normal
            derivatives[face] = (dn - normal * wp.dot(normal, dn)) / length
        mean = mat3()
        dmean = mat3()
        for i in range(3):
            n = (normals[0] + normals[i + 1]) * dtype(0.5)
            dn = (derivatives[0] + derivatives[i + 1]) * dtype(0.5)
            norm = wp.dot(n, n)
            mean[i] = n / norm
            dmean[i] = dn / norm - n * (dtype(2.0) * wp.dot(n, dn) / (norm * norm))
        e, f = p[1] - p[0], p[0] - p[2]
        de, df = dp[1] - dp[0], dp[0] - dp[2]
        value = vec(wp.dot(mean[1] - mean[0], e), wp.dot(mean[0] - mean[2], f), wp.dot(mean[0], f)) * dtype(2.0)
        differential = vec(
            wp.dot(dmean[1] - dmean[0], e) + wp.dot(mean[1] - mean[0], de),
            wp.dot(dmean[0] - dmean[2], f) + wp.dot(mean[0] - mean[2], df),
            wp.dot(dmean[0], f) + wp.dot(mean[0], df),
        ) * dtype(2.0)
        return value, differential

    @wp.func
    def bending_gradient_change(p: points_type, dp: points_type, w: vec):
        """Derivative along ``dp`` of the gradient of ``dot(w, curvature(p))`` with respect to the nodes.

        ``curvature`` differentiated in reverse at constant weights, and each step of that forward along ``dp``.
        """
        two = dtype(2.0)
        four = dtype(4.0)
        normals = normals_type()
        dnormals = normals_type()
        for face in range(4):
            a, b, c = int(0), int(1), int(2)
            if face > 0:
                a, b, c = face + 2, (face + 1) % 3, face % 3
            u, v = p[b] - p[a], p[c] - p[a]
            cross = wp.cross(u, v)
            length = wp.length(cross)
            normal = cross / length
            dn = wp.cross(dp[b] - dp[a], v) + wp.cross(u, dp[c] - dp[a])
            normals[face] = normal
            dnormals[face] = (dn - normal * wp.dot(normal, dn)) / length
        # The value is the sum of dot(mean[i], arm[i]) with arms linear in the edges.
        e, f = p[1] - p[0], p[0] - p[2]
        de, df = dp[1] - dp[0], dp[0] - dp[2]
        arm = mat3()
        darm = mat3()
        arm[0] = (f * (w[1] + w[2]) - e * w[0]) * two
        darm[0] = (df * (w[1] + w[2]) - de * w[0]) * two
        arm[1] = e * (two * w[0])
        darm[1] = de * (two * w[0])
        arm[2] = f * (-two * w[1])
        darm[2] = df * (-two * w[1])
        dmean = mat3()
        adjoints = normals_type()
        dadjoints = normals_type()
        for i in range(3):
            q, dq = normals[0] + normals[i + 1], dnormals[0] + dnormals[i + 1]
            s, ds = wp.dot(q, q), two * wp.dot(q, dq)
            t, dt = wp.dot(arm[i], q), wp.dot(darm[i], q) + wp.dot(arm[i], dq)
            dmean[i] = (dq - q * (ds / s)) * (two / s)
            g = arm[i] * (two / s) - q * (four * t / (s * s))
            dg = darm[i] * (two / s) - arm[i] * (two * ds / (s * s))
            dg = dg - dq * (four * t / (s * s)) - q * ((four * dt - dtype(8.0) * t * ds / s) / (s * s))
            adjoints[0] = adjoints[0] + g
            adjoints[i + 1] = g
            dadjoints[0] = dadjoints[0] + dg
            dadjoints[i + 1] = dg
        change = points_type()
        edge = (dmean[1] - dmean[0]) * (two * w[0])
        other = ((dmean[0] - dmean[2]) * w[1] + dmean[0] * w[2]) * two
        change[0] = other - edge
        change[1] = edge
        change[2] = -other
        for face in range(4):
            a, b, c = int(0), int(1), int(2)
            if face > 0:
                a, b, c = face + 2, (face + 1) % 3, face % 3
            u, v = p[b] - p[a], p[c] - p[a]
            du, dv = dp[b] - dp[a], dp[c] - dp[a]
            length = wp.length(wp.cross(u, v))
            dlength = wp.dot(normals[face], wp.cross(du, v) + wp.cross(u, dv))
            n, dn = normals[face], dnormals[face]
            t = wp.dot(n, adjoints[face])
            dt = wp.dot(dn, adjoints[face]) + wp.dot(n, dadjoints[face])
            x = (adjoints[face] - n * t) / length
            dx = (dadjoints[face] - dn * t - n * dt - x * dlength) / length
            first = wp.cross(dv, x) + wp.cross(v, dx)
            second = wp.cross(dx, u) + wp.cross(x, du)
            change[a] = change[a] - first - second
            change[b] = change[b] + first
            change[c] = change[c] + second
        return change

    @wp.func
    def absolute_dot(a: vec, b: vec):
        return wp.abs(a[0] * b[0]) + wp.abs(a[1] * b[1]) + wp.abs(a[2] * b[2])

    @wp.func
    def curvature_magnitude(p: points_type):
        """Bound each curvature component's operands; it rounds to a few eps times this.

        Componentwise products keep the bound at zero where an axis-aligned flat
        stencil evaluates exactly.
        """
        normals = normals_type()
        for face in range(4):
            a, b, c = int(0), int(1), int(2)
            if face > 0:
                opposite = face - 1
                a, b, c = 3 + opposite, (opposite + 2) % 3, (opposite + 1) % 3
            cross = wp.cross(p[b] - p[a], p[c] - p[a])
            normals[face] = cross / wp.length(cross)
        mean = mat3()
        for i in range(3):
            n = (normals[0] + normals[i + 1]) * dtype(0.5)
            m = n / wp.dot(n, n)
            mean[i] = vec(wp.abs(m[0]), wp.abs(m[1]), wp.abs(m[2]))
        e, f = p[1] - p[0], p[0] - p[2]
        return vec(
            absolute_dot(mean[1] + mean[0], e), absolute_dot(mean[0] + mean[2], f), absolute_dot(mean[0], f)
        ) * dtype(2.0)

    @wp.func
    def strain(b: vec, transform: mat2):
        tensor = mat2(b[0], b[2], b[2], b[1])
        mapped = wp.transpose(transform) * tensor * transform
        return vec(mapped[0, 0], mapped[1, 1], wp.sqrt(dtype(2.0)) * mapped[0, 1])

    @wp.kernel
    def evaluate(
        origin: wp.array[vec],
        step: wp.array[vec],
        stencils: wp.array2d[int],
        transforms: wp.array[mat2],
        reference_curvature: wp.array[vec],
        areas: wp.array2d[dtype],
        materials: wp.array2d[dtype],
        added: wp.array2d[dtype],
        owners: wp.array[int],
        build_tangent: bool,
        exact_tangent: bool,
        defer_tangent: bool,
        energy: wp.array2d[dtype],
        residual: wp.array2d[dtype],
        rounding: wp.array2d[dtype],
        tangent: wp.array3d[dtype],
        flags: wp.array[int],
        tangent_flags: wp.array[int],
    ):
        face = wp.tid()
        # The energy is translation invariant; place the stencil relative to its
        # first node so a small step is not added to large absolute coordinates.
        first = stencils[face, 0]
        p = points_type()
        for i in range(6):
            node = stencils[face, i]
            if node >= 0:
                p[i] = (origin[node] - origin[first]) + (step[node] - step[first])
        for i in range(3):
            if stencils[face, i + 3] < 0:
                p[i + 3] = p[(i + 1) % 3] + p[(i + 2) % 3] - p[i]
        normals = normals_type()
        for k in range(4):
            a, b, c = int(0), int(1), int(2)
            if k > 0:
                a, b, c = k + 2, (k + 1) % 3, k % 3
            u, v = p[b] - p[a], p[c] - p[a]
            normal = wp.cross(u, v)
            length = wp.length(normal)
            bound = wp.max(
                wp.length(u) * wp.length(v), wp.max(wp.length(u) * wp.length(v - u), wp.length(v) * wp.length(v - u))
            )
            if not wp.isfinite(length) or length <= dtype(1e-8) * wp.max(areas[face, k], bound):
                wp.atomic_max(flags, owners[face], 1)
                return
            normals[k] = normal / length
            if k > 0 and wp.length_sq(normals[0] + normals[k]) <= dtype(1e-8):
                wp.atomic_max(flags, owners[face], 1)
                return
        transform = transforms[face]
        # Membrane frame f, g at the step start plus its exact step change. The
        # metric C - I is formed from the step-start metric, fixed within the
        # step, plus terms of the size of the change, so near rest it is never
        # the difference of unit-size products.
        edge_n, other_n = origin[stencils[face, 1]] - origin[first], origin[stencils[face, 2]] - origin[first]
        edge_d, other_d = step[stencils[face, 1]] - step[first], step[stencils[face, 2]] - step[first]
        fn = edge_n * transform[0, 0] + other_n * transform[1, 0]
        gn = edge_n * transform[0, 1] + other_n * transform[1, 1]
        df_step = edge_d * transform[0, 0] + other_d * transform[1, 0]
        dg_step = edge_d * transform[0, 1] + other_d * transform[1, 1]
        f, g = fn + df_step, gn + dg_step
        e00_n, e11_n, c01_n = wp.dot(fn, fn) - dtype(1.0), wp.dot(gn, gn) - dtype(1.0), wp.dot(fn, gn)
        de00 = dtype(2.0) * wp.dot(fn, df_step) + wp.dot(df_step, df_step)
        de11 = dtype(2.0) * wp.dot(gn, dg_step) + wp.dot(dg_step, dg_step)
        dc01 = wp.dot(fn, dg_step) + wp.dot(df_step, g)
        e00, e11, c01 = e00_n + de00, e11_n + de11, c01_n + dc01
        c00, c11 = dtype(1.0) + e00, dtype(1.0) + e11
        # j^2 - 1 = det(C) - 1 and j - 1 = (j^2 - 1) / (j + 1). Near area preservation
        # det(C) - 1 is a small sum of strain-sized terms: form it from its step-start
        # value, fixed within the step, plus the step's terms, so iterates differ by
        # rounding of the step's size rather than of the strain's.
        j2m1_n = e00_n + e11_n + e00_n * e11_n - c01_n * c01_n
        dj2m1 = de00 + de11 + de00 * e11_n + e00_n * de11 + de00 * de11 - (dtype(2.0) * c01_n + dc01) * dc01
        j2m1 = j2m1_n + dj2m1
        if dtype(1.0) + j2m1_n < dtype(0.01):
            # A face that starts the step crushed to a tenth of its area is no base: its stress dwarfs what the step
            # leaves, and its area ratio may round to nothing. The changes then count from the rest shape.
            e00_n, e11_n, c01_n, j2m1_n = dtype(0.0), dtype(0.0), dtype(0.0), dtype(0.0)
            de00, de11, dc01, dj2m1 = e00, e11, c01, j2m1
        # Operand sizes of the step-dependent parts, which bound their rounding.
        s00 = dtype(2.0) * absolute_dot(fn, df_step) + absolute_dot(df_step, df_step)
        s11 = dtype(2.0) * absolute_dot(gn, dg_step) + absolute_dot(dg_step, dg_step)
        s01 = absolute_dot(fn, dg_step) + absolute_dot(df_step, g)
        sj = s00 + s11 + s00 * wp.abs(e11) + wp.abs(e00) * s11 + dtype(2.0) * wp.abs(c01) * s01
        j_n, j = wp.sqrt(dtype(1.0) + j2m1_n), wp.sqrt(dtype(1.0) + j2m1)
        jm1_n, jm1, dj_step = j2m1_n / (j_n + dtype(1.0)), j2m1 / (j + dtype(1.0)), dj2m1 / (j + j_n)
        cross = wp.cross(f, g)
        n = cross / wp.length(cross)
        lam, mu = materials[face, 0], materials[face, 1]
        alpha, beta = materials[face, 2], materials[face, 3]
        area = areas[face, 0] * dtype(0.5)
        # W = mu (c00 + c11 - 2 j) / 2 + (lambda + mu) (j - 1)^2 / 2, where
        # c00 + c11 - 2 j = ((c00 - c11)^2 + 4 c01^2) / (c00 + c11 + 2 j).
        distortion = ((e00 - e11) * (e00 - e11) + dtype(4.0) * c01 * c01) / (c00 + c11 + dtype(2.0) * j)
        energy[face, 0] = area * dtype(0.5) * (mu * distortion + (lam + mu) * jm1 * jm1)
        # dW/dC from small quantities: 1 - c11 / j = (jm1 - e11) / j. Like the strain, the stress is its step-start
        # value plus the change in the step. Formed from the full strain, it would round with the strain's size at
        # every iterate: far above the stress across a steady pull, which nearly vanishes.
        bulk, pressure = lam + mu, (lam + mu) * jm1 - mu
        pressure_n = bulk * jm1_n - mu
        w00_n = dtype(0.5) * (mu * (jm1_n - e11_n) + bulk * jm1_n * (dtype(1.0) + e11_n)) / j_n
        w11_n = dtype(0.5) * (mu * (jm1_n - e00_n) + bulk * jm1_n * (dtype(1.0) + e00_n)) / j_n
        w01_n = -pressure_n * c01_n / j_n
        dw00 = (dtype(0.5) * (mu * (dj_step - de11) + bulk * (dj_step * c11 + jm1_n * de11)) - w00_n * dj_step) / j
        dw11 = (dtype(0.5) * (mu * (dj_step - de00) + bulk * (dj_step * c00 + jm1_n * de00)) - w11_n * dj_step) / j
        dw01 = -(bulk * dj_step * c01 + pressure_n * dc01 + w01_n * dj_step) / j
        # The rounding of the changes follows their operands; dj_step rounds with sj / (j + j_n).
        sm = sj / (j + j_n)
        n00 = dtype(0.5) * (wp.abs(mu) * (sm + s11) + wp.abs(bulk) * (sm * wp.abs(c11) + wp.abs(jm1_n) * s11))
        n11 = dtype(0.5) * (wp.abs(mu) * (sm + s00) + wp.abs(bulk) * (sm * wp.abs(c00) + wp.abs(jm1_n) * s00))
        n00, n11 = (n00 + wp.abs(w00_n) * sm) / j, (n11 + wp.abs(w11_n) * sm) / j
        n01 = (wp.abs(bulk) * sm * wp.abs(c01) + wp.abs(pressure_n) * s01 + wp.abs(w01_n) * sm) / j
        if orthotropic:
            # The added stiffnesses are nonnegative in the membrane and of any sign in bending. E11 = e00 / 2 and
            # 2 E12 = c01.
            warp, weft, shear = added[face, 0], added[face, 1], added[face, 2]
            warp_bending, weft_bending = added[face, 3], added[face, 4]
            stretched = dtype(0.125) * (warp * e00 * e00 + weft * e11 * e11) + dtype(0.5) * shear * c01 * c01
            energy[face, 0] = energy[face, 0] + area * stretched
            w00_n += dtype(0.25) * warp * e00_n
            w11_n += dtype(0.25) * weft * e11_n
            w01_n += shear * c01_n
            dw00 += dtype(0.25) * warp * de00
            dw11 += dtype(0.25) * weft * de11
            dw01 += shear * dc01
            n00 += dtype(0.25) * warp * s00
            n11 += dtype(0.25) * weft * s11
            n01 += shear * s01
        # The forces per rest edge normal, 2 w00 f + w01 g and 2 w11 g + w01 f, in the same way: the parts of a force
        # across the pull cancel inside the step-start value, which is the same at every iterate.
        two = dtype(2.0)
        pull0 = (two * w00_n * fn + w01_n * gn) + (two * (dw00 * f + w00_n * df_step) + dw01 * g + w01_n * dg_step)
        pull1 = (two * w11_n * gn + w01_n * fn) + (two * (dw11 * g + w11_n * dg_step) + dw01 * f + w01_n * df_step)
        # Exact six-dimensional material derivatives, independent of the nodal map.
        dn = points_type()
        dj = vec6()
        for a in range(6):
            df, dg = vec(), vec()
            if a < 3:
                df[a] = dtype(1.0)
            else:
                dg[a - 3] = dtype(1.0)
            dn[a] = wp.cross(df, g) + wp.cross(f, dg)
            dj[a] = wp.dot(n, dn[a])
        h = mat6()
        vectors = mat6()
        written = build_tangent
        if build_tangent:
            for a in range(6):
                vectors[a, a] = dtype(1.0)
                for b in range(6):
                    df, dg, ef, eg = vec(), vec(), vec(), vec()
                    if a < 3:
                        df[a] = dtype(1.0)
                    else:
                        dg[a - 3] = dtype(1.0)
                    if b < 3:
                        ef[b] = dtype(1.0)
                    else:
                        eg[b - 3] = dtype(1.0)
                    d2j = (wp.dot(dn[a], dn[b]) - dj[a] * dj[b]) / j + wp.dot(n, wp.cross(df, eg) + wp.cross(ef, dg))
                    h[a, b] = (lam + mu) * dj[a] * dj[b] + pressure * d2j
                    if a == b:
                        h[a, b] += mu
                    if orthotropic:
                        second = warp * (wp.dot(f, df) * wp.dot(f, ef) + dtype(0.5) * e00 * wp.dot(df, ef))
                        second += weft * (wp.dot(g, dg) * wp.dot(g, eg) + dtype(0.5) * e11 * wp.dot(dg, eg))
                        second += shear * (wp.dot(f, dg) + wp.dot(g, df)) * (wp.dot(f, eg) + wp.dot(g, ef))
                        second += shear * c01 * (wp.dot(df, eg) + wp.dot(dg, ef))
                        h[a, b] += second
        if build_tangent and not exact_tangent:
            # Cyclic Jacobi diagonalizes the entire symmetric material Hessian.
            for _sweep in range(16):
                for a in range(5):
                    for b in range(a + 1, 6):
                        off = h[a, b]
                        if wp.abs(off) > dtype(1e-12) * wp.max(mu, wp.max(wp.abs(h[a, a]), wp.abs(h[b, b]))):
                            tau = (h[b, b] - h[a, a]) / (dtype(2.0) * off)
                            t = dtype(1.0) / (wp.abs(tau) + wp.sqrt(dtype(1.0) + tau * tau))
                            if tau < dtype(0.0):
                                t = -t
                            cosine = dtype(1.0) / wp.sqrt(dtype(1.0) + t * t)
                            sine = t * cosine
                            h[a, a] -= t * off
                            h[b, b] += t * off
                            h[a, b] = dtype(0.0)
                            h[b, a] = dtype(0.0)
                            for k in range(6):
                                if k != a and k != b:
                                    ha, hb = h[k, a], h[k, b]
                                    h[k, a] = cosine * ha - sine * hb
                                    h[a, k] = h[k, a]
                                    h[k, b] = sine * ha + cosine * hb
                                    h[b, k] = h[k, b]
                                va, vb = vectors[k, a], vectors[k, b]
                                vectors[k, a] = cosine * va - sine * vb
                                vectors[k, b] = sine * va + cosine * vb
            diagonal_scale = mu
            off_max = dtype(0.0)
            for a in range(6):
                diagonal_scale = wp.max(diagonal_scale, wp.abs(h[a, a]))
                for b in range(a + 1, 6):
                    off_max = wp.max(off_max, wp.abs(h[a, b]))
            if not wp.isfinite(diagonal_scale) or off_max > dtype(1e-6) * diagonal_scale:
                if not defer_tangent:
                    wp.atomic_max(flags, owners[face], 2)
                    return
                # Energy and residual need no tangent: they are still written, and the face keeps its old tangent.
                wp.atomic_max(tangent_flags, owners[face], 1)
                written = False
        curvature_value, _unused = curvature(p, points_type())
        s = strain(curvature_value - reference_curvature[face], transform)
        stress = beta * s + alpha * (s[0] + s[1]) * vec(dtype(1.0), dtype(1.0), dtype(0.0))
        if orthotropic:
            stress += vec(warp_bending * s[0], weft_bending * s[1], dtype(0.0))
        energy[face, 1] = area * dtype(0.5) * wp.dot(s, stress)
        # Near rest the curvature difference cancels: its rounding follows the operand
        # sizes, not the small difference, so bound the bending stress from them.
        operands = curvature_magnitude(p)
        magnitude = mat2(operands[0], operands[2], operands[2], operands[1])
        absolute = mat2(
            wp.abs(transform[0, 0]), wp.abs(transform[0, 1]), wp.abs(transform[1, 0]), wp.abs(transform[1, 1])
        )
        mapped = wp.transpose(absolute) * magnitude * absolute
        s_bound = vec(mapped[0, 0], mapped[1, 1], wp.sqrt(dtype(2.0)) * mapped[0, 1])
        stress_bound = wp.abs(beta) * s_bound + wp.abs(alpha) * (s_bound[0] + s_bound[1]) * vec(
            dtype(1.0), dtype(1.0), dtype(0.0)
        )
        # The bending energy's derivative with respect to the untransformed curvature.
        root = stress[2] / wp.sqrt(dtype(2.0))
        moment = transform * mat2(stress[0], root, root, stress[1]) * wp.transpose(transform)
        weights = vec(moment[0, 0], moment[1, 1], dtype(2.0) * moment[0, 1])
        if orthotropic:
            stress_bound += vec(wp.abs(warp_bending) * s_bound[0], wp.abs(weft_bending) * s_bound[1], dtype(0.0))
        jac = jac_type()
        mapping = map_type()
        for column in range(18):
            dp = points_type()
            vertex, axis = column // 3, column % 3
            if stencils[face, vertex] >= 0:
                dp[vertex, axis] = dtype(1.0)
            for i in range(3):
                if stencils[face, i + 3] < 0:
                    dp[i + 3] = dp[(i + 1) % 3] + dp[(i + 2) % 3] - dp[i]
            _unused_b, db = curvature(p, dp)
            ds = strain(db, transform)
            for k in range(3):
                jac[k, column] = ds[k]
            value = wp.dot(ds, stress)
            bending_bound = wp.abs(ds[0]) * stress_bound[0] + wp.abs(ds[1]) * stress_bound[1]
            bending_bound += wp.abs(ds[2]) * stress_bound[2]
            if column < 9:
                de, dg_edge = dp[1] - dp[0], dp[2] - dp[0]
                df = de * transform[0, 0] + dg_edge * transform[1, 0]
                dg = de * transform[0, 1] + dg_edge * transform[1, 1]
                value += wp.dot(pull0, df) + wp.dot(pull1, dg)
                bending_bound += two * (n00 * absolute_dot(f, df) + n11 * absolute_dot(g, dg)) + n01 * (
                    absolute_dot(f, dg) + absolute_dot(g, df)
                )
                bending_bound += two * wp.abs(w00_n) * absolute_dot(df_step, df)
                bending_bound += two * wp.abs(w11_n) * absolute_dot(dg_step, dg)
                bending_bound += wp.abs(w01_n) * (absolute_dot(df_step, dg) + absolute_dot(dg_step, df))
                for k in range(3):
                    mapping[k, column] = df[k]
                    mapping[k + 3, column] = dg[k]
            if written and exact_tangent:
                change = bending_gradient_change(p, dp, weights)
                for i in range(3):
                    if stencils[face, i + 3] < 0:
                        change[(i + 1) % 3] = change[(i + 1) % 3] + change[i + 3]
                        change[(i + 2) % 3] = change[(i + 2) % 3] + change[i + 3]
                        change[i] = change[i] - change[i + 3]
                        change[i + 3] = vec()
                for row in range(column + 1):
                    tangent[face, row, column] = change[row // 3, row % 3]
            residual[face, column] = area * value
            rounding[face, column] = area * (wp.abs(value) + bending_bound)
        if written:
            force = map_type()
            if exact_tangent:
                force = h * mapping
            for a in range(18):
                for bcol in range(a, 18):
                    value = alpha * (jac[0, a] + jac[1, a]) * (jac[0, bcol] + jac[1, bcol])
                    for k in range(3):
                        value += beta * jac[k, a] * jac[k, bcol]
                    if orthotropic:
                        value += warp_bending * jac[0, a] * jac[0, bcol] + weft_bending * jac[1, a] * jac[1, bcol]
                    if exact_tangent:
                        value += tangent[face, a, bcol]
                        if bcol < 9:
                            for k in range(6):
                                value += mapping[k, a] * force[k, bcol]
                    elif a < 9 and bcol < 9:
                        for k in range(6):
                            va, vb = dtype(0.0), dtype(0.0)
                            for row in range(6):
                                va += vectors[row, k] * mapping[row, a]
                                vb += vectors[row, k] * mapping[row, bcol]
                            value += wp.max(h[k, k], dtype(0.0)) * va * vb
                    tangent[face, a, bcol] = area * value
                    tangent[face, bcol, a] = area * value

    @wp.kernel
    def dissipate(
        origin: wp.array[vec],
        step: wp.array[vec],
        stencils: wp.array2d[int],
        transforms: wp.array[mat2],
        areas: wp.array2d[dtype],
        materials: wp.array2d[dtype],
        added: wp.array2d[dtype],
        damping: wp.array2d[dtype],
        time_step: wp.array[dtype],
        owners: wp.array[int],
        build_tangent: bool,
        exact_tangent: bool,
        dissipation: wp.array2d[dtype],
        residual: wp.array2d[dtype],
        rounding: wp.array2d[dtype],
        tangent: wp.array3d[dtype],
        flags: wp.array[int],
        tangent_flags: wp.array[int],
    ):
        """Add the damping and drag terms to what ``evaluate`` wrote for a valid face."""
        face = wp.tid()
        for k in range(3):
            dissipation[face, k] = dtype(0.0)
        if flags[owners[face]] != 0:
            return
        written = build_tangent and tangent_flags[owners[face]] == 0
        zero, half, two = dtype(0.0), dtype(0.5), dtype(2.0)
        dt = time_step[0]
        area = areas[face, 0] * half
        transform = transforms[face]
        lam, mu = materials[face, 0], materials[face, 1]
        alpha, beta = materials[face, 2], materials[face, 3]
        source = face if orthotropic else 0
        first = stencils[face, 0]
        # The first three nodes: rest-frame weights of the edge vectors, start edges and step.
        a0 = vec(-transform[0, 0] - transform[1, 0], transform[0, 0], transform[1, 0])
        a1 = vec(-transform[0, 1] - transform[1, 1], transform[0, 1], transform[1, 1])
        edge_n, other_n = origin[stencils[face, 1]] - origin[first], origin[stencils[face, 2]] - origin[first]
        edge_d, other_d = step[stencils[face, 1]] - step[first], step[stencils[face, 2]] - step[first]

        rate = damping[face, 0] / dt
        if rate > zero:
            # Potential of the step: rate * dE : C : dE / 2 for the change dE of the Green strain and the stiffness C
            # of small strains. Its force vanishes under any rigid motion, since that leaves E unchanged.
            fn = edge_n * a0[1] + other_n * a0[2]
            gn = edge_n * a1[1] + other_n * a1[2]
            df_step, dg_step = edge_d * a0[1] + other_d * a0[2], edge_d * a1[1] + other_d * a1[2]
            f, g = fn + df_step, gn + dg_step
            d00 = wp.dot(fn, df_step) + half * wp.dot(df_step, df_step)
            d11 = wp.dot(gn, dg_step) + half * wp.dot(dg_step, dg_step)
            d01 = wp.dot(fn, dg_step) + wp.dot(df_step, g)
            c00 = rate * (lam + two * mu + added[source, 0])
            c11 = rate * (lam + two * mu + added[source, 1])
            c01, c66 = rate * lam, rate * (mu + added[source, 2])
            s00, s11, s01 = c00 * d00 + c01 * d11, c01 * d00 + c11 * d11, c66 * d01
            dissipation[face, 0] = area * half * (s00 * d00 + s11 * d11 + s01 * d01)
            b00 = absolute_dot(fn, df_step) + half * absolute_dot(df_step, df_step)
            b11 = absolute_dot(gn, dg_step) + half * absolute_dot(dg_step, dg_step)
            b01 = c66 * (absolute_dot(fn, dg_step) + absolute_dot(df_step, g))
            n00, n11 = c00 * b00 + wp.abs(c01) * b11, wp.abs(c01) * b00 + c11 * b11
            for i in range(3):
                for axis in range(3):
                    column = 3 * i + axis
                    value = a0[i] * (s00 * f[axis] + s01 * g[axis]) + a1[i] * (s11 * g[axis] + s01 * f[axis])
                    bound = wp.abs(a0[i]) * (n00 * wp.abs(f[axis]) + b01 * wp.abs(g[axis]))
                    bound += wp.abs(a1[i]) * (n11 * wp.abs(g[axis]) + b01 * wp.abs(f[axis]))
                    residual[face, column] = residual[face, column] + area * value
                    rounding[face, column] = rounding[face, column] + area * bound
            if written:
                # The second derivative of E carries the stress S: the exact form keeps it, the projected form its
                # positive part.
                t00, t11, t01 = s00, s11, s01
                if not exact_tangent:
                    mean, spread = half * (s00 + s11), wp.length(wp.vector(half * (s00 - s11), s01))
                    if mean + spread <= zero:
                        t00, t11, t01 = zero, zero, zero
                    elif mean - spread < zero:
                        scale, lower = half * (mean + spread) / spread, mean - spread
                        t00, t11, t01 = scale * (s00 - lower), scale * (s11 - lower), scale * s01
                unit = mat3(dtype(1.0), zero, zero, zero, dtype(1.0), zero, zero, zero, dtype(1.0))
                ff, gg, fg = wp.outer(f, f), wp.outer(g, g), wp.outer(f, g)
                hff = c00 * ff + c66 * gg + t00 * unit
                hgg = c11 * gg + c66 * ff + t11 * unit
                hfg = c01 * fg + c66 * wp.transpose(fg) + t01 * unit
                hgf = wp.transpose(hfg)
                for i in range(3):
                    for k in range(i, 3):
                        block = a0[i] * a0[k] * hff + a1[i] * a1[k] * hgg + a0[i] * a1[k] * hfg + a1[i] * a0[k] * hgf
                        for axis in range(3):
                            for other in range(3):
                                row, column = 3 * i + axis, 3 * k + other
                                if row <= column:
                                    tangent[face, row, column] = tangent[face, row, column] + area * block[axis, other]
                                    if row < column:
                                        tangent[face, column, row] = (
                                            tangent[face, column, row] + area * block[axis, other]
                                        )

        normal_drag, tangential_drag = damping[face, 2], damping[face, 3]
        if normal_drag > zero or tangential_drag > zero:
            # Force per rest area k |v| v of the centroid velocity, apart along the normal and in the plane of the
            # step start, which makes it the gradient of a convex potential of the step.
            velocity = (step[first] + step[stencils[face, 1]] + step[stencils[face, 2]]) / (dtype(3.0) * dt)
            normal = wp.normalize(wp.cross(edge_n, other_n))
            along = wp.dot(velocity, normal)
            across = velocity - along * normal
            speed, slip = wp.abs(along), wp.length(across)
            dissipation[face, 2] = (
                dt * area * (normal_drag * speed * speed * speed + tangential_drag * slip * slip * slip) / dtype(3.0)
            )
            push = normal_drag * speed * along * normal + tangential_drag * slip * across
            along_bound = absolute_dot(velocity, normal)
            for i in range(3):
                for axis in range(3):
                    bound = two * normal_drag * speed * along_bound * wp.abs(normal[axis])
                    bound += (
                        two * tangential_drag * slip * (wp.abs(velocity[axis]) + along_bound * wp.abs(normal[axis]))
                    )
                    residual[face, 3 * i + axis] = residual[face, 3 * i + axis] + area * push[axis] / dtype(3.0)
                    rounding[face, 3 * i + axis] = rounding[face, 3 * i + axis] + area * bound / dtype(3.0)
            if written:
                nn = wp.outer(normal, normal)
                block = (two * normal_drag * speed - tangential_drag * slip) * nn
                for axis in range(3):
                    block[axis, axis] += tangential_drag * slip
                if slip > zero:
                    block += (tangential_drag / slip) * wp.outer(across, across)
                block *= area / (dtype(9.0) * dt)
                for i in range(9):
                    for k in range(9):
                        tangent[face, i, k] = tangent[face, i, k] + block[i % 3, k % 3]

        rate = damping[face, 1] / dt
        if rate > zero:
            p, start = points_type(), points_type()
            for i in range(6):
                node = stencils[face, i]
                if node >= 0:
                    start[i] = origin[node] - origin[first]
                    p[i] = start[i] + (step[node] - step[first])
            for i in range(3):
                if stencils[face, i + 3] < 0:
                    p[i + 3] = p[(i + 1) % 3] + p[(i + 2) % 3] - p[i]
                    start[i + 3] = start[(i + 1) % 3] + start[(i + 2) % 3] - start[i]
            curvature_n, _unused = curvature(start, points_type())
            curvature_value, _unused_b = curvature(p, points_type())
            s = strain(curvature_value - curvature_n, transform)
            shape = vec(dtype(1.0), dtype(1.0), zero)
            stiffness = vec(beta + added[source, 3], beta + added[source, 4], beta)
            stress = rate * (wp.cw_mul(stiffness, s) + alpha * (s[0] + s[1]) * shape)
            dissipation[face, 1] = area * half * wp.dot(s, stress)
            operands = curvature_magnitude(p)
            magnitude = mat2(operands[0], operands[2], operands[2], operands[1])
            absolute = mat2(
                wp.abs(transform[0, 0]), wp.abs(transform[0, 1]), wp.abs(transform[1, 0]), wp.abs(transform[1, 1])
            )
            mapped = wp.transpose(absolute) * magnitude * absolute
            s_bound = vec(mapped[0, 0], mapped[1, 1], wp.sqrt(two) * mapped[0, 1])
            size = vec(wp.abs(stiffness[0]), wp.abs(stiffness[1]), beta)
            stress_bound = rate * (wp.cw_mul(size, s_bound) + wp.abs(alpha) * (s_bound[0] + s_bound[1]) * shape)
            root = stress[2] / wp.sqrt(two)
            moment = transform * mat2(stress[0], root, root, stress[1]) * wp.transpose(transform)
            weights = vec(moment[0, 0], moment[1, 1], two * moment[0, 1])
            jac, moments = jac_type(), jac_type()
            for column in range(18):
                dp = points_type()
                vertex, axis = column // 3, column % 3
                if stencils[face, vertex] >= 0:
                    dp[vertex, axis] = dtype(1.0)
                for i in range(3):
                    if stencils[face, i + 3] < 0:
                        dp[i + 3] = dp[(i + 1) % 3] + dp[(i + 2) % 3] - dp[i]
                _unused_c, db = curvature(p, dp)
                ds = strain(db, transform)
                dm = rate * (wp.cw_mul(stiffness, ds) + alpha * (ds[0] + ds[1]) * shape)
                for k in range(3):
                    jac[k, column] = ds[k]
                    moments[k, column] = dm[k]
                residual[face, column] = residual[face, column] + area * wp.dot(ds, stress)
                rounding[face, column] = rounding[face, column] + area * absolute_dot(ds, stress_bound)
                if written and exact_tangent:
                    change = bending_gradient_change(p, dp, weights)
                    for i in range(3):
                        if stencils[face, i + 3] < 0:
                            change[(i + 1) % 3] = change[(i + 1) % 3] + change[i + 3]
                            change[(i + 2) % 3] = change[(i + 2) % 3] + change[i + 3]
                            change[i] = change[i] - change[i + 3]
                            change[i + 3] = vec()
                    for row in range(18):
                        # Both halves, so that the element tangent stays symmetric to the last bit.
                        value = area * half * change[row // 3, row % 3]
                        tangent[face, row, column] = tangent[face, row, column] + value
                        tangent[face, column, row] = tangent[face, column, row] + value
            if written:
                for i in range(18):
                    for k in range(i, 18):
                        value = zero
                        for m in range(3):
                            value += jac[m, i] * moments[m, k]
                        tangent[face, i, k] = tangent[face, i, k] + area * value
                        if i < k:
                            tangent[face, k, i] = tangent[face, k, i] + area * value

    return evaluate, dissipate


class ClothObjective:
    """Own per-face native residuals and full shell tangents.

    ``exact_tangent`` is the form of the tangents (see the module) unless an evaluation asks for another.
    ``owners`` names the sheet of each face when one objective holds several; each sheet has its own entry of
    ``flags`` and ``tangent_flags`` (a failed projection that ``evaluate`` was asked to defer).
    ``damping`` holds per face the relaxation times [s] of the membrane and the bending and the normal and tangential
    drag [kg/m^3]. With it an evaluation needs the time step and also writes ``dissipation``, the potentials of the
    step of these three terms [J]: half the work of the two internal ones and a third of the drag's.
    """

    def __init__(
        self,
        positions,
        stencils,
        materials,
        *,
        dtype=wp.float64,
        device,
        owners=None,
        warp=None,
        added=None,
        damping=None,
    ):
        self.dtype, self.device = dtype, wp.get_device(device)
        self.vector = wp.vec3d if dtype == wp.float64 else wp.vec3
        stencils = np.asarray(stencils, dtype=np.int32)
        # ``warp`` holds a unit direction per face in its rest plane, zero for the frame of an isotropic face.
        warp = np.zeros((len(stencils), 3)) if warp is None else np.asarray(warp, dtype=float)
        p = np.asarray(positions, dtype=float)[np.maximum(stencils, 0)]
        for i in range(3):
            free = stencils[:, 3 + i] < 0
            p[free, 3 + i] = p[free, (i + 1) % 3] + p[free, (i + 2) % 3] - p[free, i]
        triangles = p[:, [[0, 1, 2], [3, 2, 1], [4, 0, 2], [5, 1, 0]]]
        normals = np.cross(triangles[:, :, 1] - triangles[:, :, 0], triangles[:, :, 2] - triangles[:, :, 0])
        areas = np.linalg.norm(normals, axis=2)
        normals /= areas[:, :, None]
        means = (normals[:, :1] + normals[:, 1:]) / 2
        means /= np.sum(means * means, axis=2)[:, :, None]
        e, f = p[:, 1] - p[:, 0], p[:, 0] - p[:, 2]
        pairs = ((means[:, 1] - means[:, 0], e), (means[:, 0] - means[:, 2], f), (means[:, 0], f))
        curvature = 2 * np.stack([(a[:, None] @ b[:, :, None])[:, 0, 0] for a, b in pairs], axis=1)
        edges = (p[:, 1:3] - p[:, :1]).transpose(0, 2, 1)
        transforms = np.linalg.cholesky(np.linalg.inv(edges.transpose(0, 2, 1) @ edges))
        turned = warp.any(axis=1)
        if turned.any():
            # The columns of ``edges @ transform`` are an orthonormal frame: turn its first axis to the warp.
            c, s = (warp[turned, None] @ (edges[turned] @ transforms[turned]))[:, 0].T
            turn = np.stack([np.stack([c, -s], axis=1), np.stack([s, c], axis=1)], axis=1)
            transforms[turned] = transforms[turned] @ (turn / np.hypot(c, s)[:, None, None])
        count = len(stencils)
        owners = np.zeros(count, dtype=np.int32) if owners is None else np.asarray(owners, dtype=np.int32)
        self.owners = wp.array(owners, dtype=int, device=device)
        self.stencils = wp.array(stencils, dtype=int, device=device)
        self.transforms = wp.array(transforms, dtype=wp.types.matrix((2, 2), dtype), device=device)
        self.curvature0 = wp.array(curvature, dtype=self.vector, device=device)
        self.areas = wp.array(areas, dtype=dtype, device=device)
        self.materials = wp.array(materials, dtype=dtype, device=device)
        # Added stiffnesses (warp, weft, shear; warp, weft bending) per face; none in a batch of isotropic sheets.
        self.orthotropic = added is not None
        self.added = wp.array(added if self.orthotropic else np.zeros((1, 5)), dtype=dtype, device=device)
        self.energy = wp.zeros((count, 2), dtype=dtype, device=device)
        self.damping = None if damping is None else wp.array(damping, dtype=dtype, ndim=2, device=device)
        self.dissipation = None if damping is None else wp.zeros((count, 3), dtype=dtype, device=device)
        self.residual = wp.zeros((count, 18), dtype=dtype, device=device)
        # Per-entry operand magnitude whose eps multiple bounds the residual rounding.
        self.rounding = wp.zeros((count, 18), dtype=dtype, device=device)
        self.tangent = wp.zeros((count, 18, 18), dtype=dtype, device=device)
        self.flags = wp.zeros(int(owners.max(initial=0)) + 1, dtype=int, device=device)
        self.tangent_flags = wp.zeros_like(self.flags)
        self.kernel, self.damping_kernel = _kernels(dtype, self.orthotropic)
        self.exact_tangent = False
        self._no_step = None

    def evaluate(self, positions, *, build_tangent=True, exact_tangent=None, defer_tangent=False, step=None, dt=None):
        """Overwrite element data without changing any reference quantity.

        With ``step``, the configuration is ``positions + step``: the step-start
        positions and the exact step displacement are combined only in
        stencil-relative differences. With ``defer_tangent`` a tangent whose
        projection fails sets ``tangent_flags`` instead of failing the
        evaluation. ``dt`` is the time step [s] as a one-element array; only
        a batch with damping or drag reads it.
        """
        if self.damping is not None and dt is None:
            raise ValueError("A batch with damping or drag needs the time step")
        if step is None:
            if self._no_step is None or self._no_step.size != positions.size:
                self._no_step = wp.zeros_like(positions)
            step = self._no_step
        exact_tangent = self.exact_tangent if exact_tangent is None else exact_tangent
        self.flags.zero_()
        self.tangent_flags.zero_()
        wp.launch(
            self.kernel,
            self.stencils.shape[0],
            [
                positions,
                step,
                self.stencils,
                self.transforms,
                self.curvature0,
                self.areas,
                self.materials,
                self.added,
                self.owners,
                build_tangent,
                exact_tangent,
                defer_tangent,
                self.energy,
                self.residual,
                self.rounding,
                self.tangent,
                self.flags,
                self.tangent_flags,
            ],
            device=self.device,
        )
        if self.damping is not None:
            wp.launch(
                self.damping_kernel,
                self.stencils.shape[0],
                [
                    positions,
                    step,
                    self.stencils,
                    self.transforms,
                    self.areas,
                    self.materials,
                    self.added,
                    self.damping,
                    dt,
                    self.owners,
                    build_tangent,
                    exact_tangent,
                    self.dissipation,
                    self.residual,
                    self.rounding,
                    self.tangent,
                    self.flags,
                    self.tangent_flags,
                ],
                device=self.device,
            )

    def evaluate_host(self, positions, step=None, dt=None):
        """Return local element E/r/B for mathematical validation only."""
        if step is not None:
            step = wp.array(step, dtype=self.vector, device=self.device)
        if dt is not None:
            dt = wp.array([dt], dtype=self.dtype, device=self.device)
        self.evaluate(wp.array(positions, dtype=self.vector, device=self.device), step=step, dt=dt)
        arrays = self.energy.numpy(), self.residual.numpy(), self.tangent.numpy()
        if self.flags.numpy().any() or not all(np.isfinite(a).all() for a in arrays):
            raise ValueError("Invalid shell geometry, projection or element values")
        return arrays


# Create every kernel at import; a kernel first added at a launch would rebuild the module.
for _dtype in (wp.float32, wp.float64):
    for _orthotropic in (False, True):
        _kernels(_dtype, _orthotropic)
