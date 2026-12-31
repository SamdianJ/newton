# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

"""NumPy reference for stable Neo-Hookean membrane and Mochi six-node curvature energy.

The curvature convention follows mochi_core/element_operations/fem_shell.h
and fem_shell.cpp in the workspace's superdex-reference-54ae749a checkout.
This small oracle imports no Newton/Warp code. Complex-step differentiation
provides an independent residual reference, not a production solver kernel.
PSD tangents below are independent references for the production approximation;
inertia, contact and Warp assembly are outside this module.
"""

import numpy as np


def _extrapolate(points, boundary):
    result = points.copy()
    for opposite, missing in enumerate(boundary):
        if missing:
            result[opposite + 3] = points[(opposite + 1) % 3] + points[(opposite + 2) % 3] - points[opposite]
    return result


def _normals(points):
    triangles = points[np.array([[0, 1, 2], [3, 2, 1], [4, 0, 2], [5, 1, 0]])]
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    normals = np.cross(a, b)
    # No conjugation: preserve the analytic extension used by complex-step differentiation.
    return normals / np.sqrt(np.sum(normals * normals, axis=1))[:, None]


def _curvature(points):
    normals = _normals(points)
    means = (normals[0] + normals[1:]) / 2
    averaged = means / np.sum(means * means, axis=1)[:, None]
    edge0, edge2 = points[1] - points[0], points[0] - points[2]
    off_diagonal = 2 * averaged[0] @ edge2
    return np.array(
        [
            [2 * (averaged[1] - averaged[0]) @ edge0, off_diagonal],
            [off_diagonal, 2 * (averaged[0] - averaged[2]) @ edge2],
        ]
    )


def _check_geometry(points):
    triangles = points[np.array([[0, 1, 2], [3, 2, 1], [4, 0, 2], [5, 1, 0]])]
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    relative_floor = 64 * np.finfo(np.float64).eps
    area = np.linalg.norm(np.cross(a, b), axis=1)
    if np.any(area <= relative_floor * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)):
        raise ValueError("Degenerate shell stencil triangle")
    normals = _normals(points)
    sums = normals[0] + normals[1:]
    if np.any(np.sum(sums * sums, axis=1) <= relative_floor):
        raise ValueError("Opposing shell normals make curvature singular")


def _prepare(reference, positions, material, boundary):
    for points in (reference, positions):
        if np.iscomplexobj(points):
            raise ValueError("Shell coordinates must be real")
    reference, positions = np.asarray(reference, dtype=np.float64), np.asarray(positions, dtype=np.float64)
    if any(points.shape != (6, 3) or not np.isfinite(points).all() for points in (reference, positions)):
        raise ValueError("Shell coordinates require six finite 3D vertices")
    boundary = np.asarray(boundary)
    if boundary.shape != (3,) or boundary.dtype != np.bool_:
        raise ValueError("Shell boundary requires three boolean flags")
    material = np.asarray(material, dtype=np.float64)
    if material.shape != (4,) or not np.isfinite(material).all():
        raise ValueError("Shell material requires four finite coefficients")
    lam, mu, alpha, beta = material
    if mu <= 0 or lam <= -mu or beta <= 0 or alpha <= -beta / 2:
        raise ValueError("Shell material must have positive membrane and bending response")
    reference = _extrapolate(reference, boundary)
    _check_geometry(reference)
    _check_geometry(_extrapolate(positions, boundary))
    edges = (reference[1:3] - reference[0]).T
    metric = edges.T @ edges
    area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1])) / 2
    return reference, positions, material, boundary, np.linalg.inv(metric), area


def _energy(reference, positions, material, boundary, inverse, area):
    points = _extrapolate(positions, boundary)
    edges = (points[1:3] - points[0]).T
    gradient = edges @ np.linalg.cholesky(inverse)
    current_metric = gradient.T @ gradient
    normal = np.cross(edges[:, 0], edges[:, 1])
    jacobian = np.sqrt(normal @ normal) / (2 * area)
    # tr(C)-2J = ((C00-C11)^2+4*C01^2)/(tr(C)+2J). Avoid cancellation
    # near rest and in small simple shear; do not clamp the area or its derivatives.
    distortion = ((current_metric[0, 0] - current_metric[1, 1]) ** 2 + 4 * current_metric[0, 1] ** 2) / (
        np.trace(current_metric) + 2 * jacobian
    )
    curvature = inverse @ (_curvature(reference) - _curvature(points))
    lam, mu, alpha, beta = material
    membrane = area / 2 * (mu * distortion + (lam + mu) * (jacobian - 1) ** 2)
    bending = area / 2 * (alpha * np.trace(curvature) ** 2 + beta * np.trace(curvature @ curvature))
    return np.array([membrane, bending])


def shell_energy(reference, positions, material, *, boundary=(False, False, False)):
    """Return membrane and bending energies [J] for a single reference triangle.

    Args:
        reference: Six rest positions [m]; nodes 3+i lie opposite node i across its opposite edge.
        positions: Six current positions [m], in the same stencil order.
        material: Two-dimensional Lame lambda/mu [N/m], followed by bending alpha/beta [N m].
        boundary: Missing-neighbor flags; missing coordinates are replaced by boundary extrapolation.

    Returns:
        Two energies for the central triangle only; adjacent triangles own their own terms.
    """
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = _energy(*_prepare(reference, positions, material, boundary))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite shell energy")
    return result


def shell_residual(reference, positions, material, *, boundary=(False, False, False)):
    """Differentiate the energy in all 18 coordinates by complex steps; return dE/dx [N]."""
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        reference, positions, material, boundary, inverse, area = _prepare(reference, positions, material, boundary)
        result = np.empty((6, 3))
        for index in range(18):
            trial = positions.astype(np.complex128)
            trial.flat[index] += 1e-30j
            result.flat[index] = _energy(reference, trial, material, boundary, inverse, area).sum().imag / 1e-30
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite shell residual")
    return result


def shell_membrane_derivatives(reference, positions, material):
    """Return analytic membrane dE/dx [N] and the exact 9x9 Hessian [N/m].

    Use the same six-node inputs as :func:`shell_energy`, but only the central
    triangle contributes. Neighbor slots are extrapolated and ignored. Return
    a (3, 3) residual and a (9, 9) matrix in node-major xyz order. The Hessian
    includes geometric stiffness and can be indefinite under compression;
    it is not the production PSD tangent or a curvature-bending derivative.
    """
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        _, positions, material, _, inverse, area = _prepare(reference, positions, material, (True, True, True))
        edges = (positions[1:3] - positions[0]).T
        normal = np.cross(edges[:, 0], edges[:, 1])
        norm = np.linalg.norm(normal)
        unit = normal / norm
        jacobian = norm / (2 * area)
        incidence = np.array([[-1, -1], [1, 0], [0, 1]])
        edge_derivatives = np.kron(incidence.T, np.eye(3))
        de, df = edge_derivatives[:3].T, edge_derivatives[3:].T
        dn = np.cross(de, edges[:, 1]) + np.cross(edges[:, 0], df)
        dj = dn @ unit / (2 * area)
        d2n = np.cross(de[:, None, :], df[None, :, :]) + np.cross(de[None, :, :], df[:, None, :])
        d2j = (dn @ (np.eye(3) - np.outer(unit, unit)) @ dn.T / norm + d2n @ unit) / (2 * area)
        lam, mu = material[:2]
        pressure = (lam + mu) * (jacobian - 1) - mu
        residual = area * (mu * incidence @ inverse @ edges.T + pressure * dj.reshape(3, 3))
        hessian = area * (
            mu * np.kron(incidence @ inverse @ incidence.T, np.eye(3)) + (lam + mu) * np.outer(dj, dj) + pressure * d2j
        )
    if not np.isfinite(residual).all() or not np.isfinite(hessian).all():
        raise ValueError("Nonfinite membrane derivatives")
    return residual, hessian


def shell_membrane_tangent(reference, positions, material):
    """Project the complete 6x6 material Hessian, then map to all nine vertex DoFs."""
    _, positions, material, _, inverse, area = _prepare(reference, positions, material, (True, True, True))
    transform = np.linalg.cholesky(inverse)
    gradient = (positions[1:3] - positions[0]).T @ transform
    f, g = gradient.T
    normal = np.cross(f, g)
    jacobian = np.linalg.norm(normal)
    unit = normal / jacobian
    df, dg = np.eye(6)[:, :3], np.eye(6)[:, 3:]
    dn = np.cross(df, g) + np.cross(f, dg)
    dj = dn @ unit
    d2n = np.cross(df[:, None, :], dg[None, :, :]) + np.cross(df[None, :, :], dg[:, None, :])
    d2j = dn @ (np.eye(3) - np.outer(unit, unit)) @ dn.T / jacobian + d2n @ unit
    lam, mu = material[:2]
    density_hessian = mu * np.eye(6) + (lam + mu) * np.outer(dj, dj) + ((lam + mu) * (jacobian - 1) - mu) * d2j
    values, vectors = np.linalg.eigh(density_hessian)
    projected = (vectors * np.maximum(values, 0)) @ vectors.T
    incidence = np.array([[-1, -1], [1, 0], [0, 1]])
    mapping = np.kron((incidence @ transform).T, np.eye(3))
    return area * mapping.T @ projected @ mapping


def shell_bending_tangent(reference, positions, material, *, boundary=(False, False, False)):
    """Return the full 18x18 curvature material tangent; omit geometric stiffness."""
    reference, positions, material, boundary, inverse, area = _prepare(reference, positions, material, boundary)
    transform = np.linalg.cholesky(inverse)
    jacobian = np.empty((3, 18))
    for index in range(18):
        trial = positions.astype(np.complex128)
        trial.flat[index] += 1e-30j
        curvature = transform.T @ _curvature(_extrapolate(trial, boundary)) @ transform
        jacobian[:, index] = np.array([curvature[0, 0], curvature[1, 1], np.sqrt(2) * curvature[0, 1]]).imag / 1e-30
    alpha, beta = material[2:]
    constitutive = beta * np.eye(3) + alpha * np.outer([1, 1, 0], [1, 1, 0])
    return area * jacobian.T @ constitutive @ jacobian


def orthotropic_energy(reference, positions, membrane, bending, warp, *, boundary=(False, False, False)):
    """Return the membrane and bending energies [J] of an orthotropic triangle.

    Written from the four stiffnesses of each response in the warp frame, not from the solver's added stiffnesses;
    ``positions`` may be complex for differentiation.

    Args:
        reference: Six rest positions [m], as in :func:`shell_energy`.
        positions: Six current positions [m].
        membrane: C11, C22, C12, C66 [N/m].
        bending: B11, B22, B12, B66 [N m].
        warp: Warp direction at rest; its part in the rest plane counts.
        boundary: Missing-neighbor flags.
    """
    reference = _extrapolate(np.asarray(reference, dtype=float), boundary)
    points = _extrapolate(np.asarray(positions), boundary)
    rest = (reference[1:3] - reference[0]).T
    normal = np.cross(rest[:, 0], rest[:, 1])
    area = np.linalg.norm(normal) / 2
    normal /= 2 * area
    first = np.asarray(warp, dtype=float) - (np.asarray(warp, dtype=float) @ normal) * normal
    first /= np.linalg.norm(first)
    # Columns: the warp and weft axes in the basis of the two rest edges.
    axes = np.linalg.solve(rest.T @ rest, rest.T @ np.stack([first, np.cross(normal, first)], axis=1))
    gradient = (points[1:3] - points[0]).T @ axes
    metric = gradient.T @ gradient
    jacobian = np.sqrt(metric[0, 0] * metric[1, 1] - metric[0, 1] ** 2)
    c11, c22, c12, c66 = membrane
    mu = min(c66, (min(c11, c22) - c12) / 2)
    isotropic = mu / 2 * (np.trace(metric) - 2 * jacobian) + (c12 + mu) / 2 * (jacobian - 1) ** 2
    e11, e22, shear = (metric[0, 0] - 1) / 2, (metric[1, 1] - 1) / 2, metric[0, 1]
    added = (c11 - c12 - 2 * mu) * e11**2 + (c22 - c12 - 2 * mu) * e22**2 + (c66 - mu) * shear**2
    curvature = axes.T @ (_curvature(points) - _curvature(reference)) @ axes
    b11, b22, b12, b66 = bending
    k1, k2, twist = curvature[0, 0], curvature[1, 1], curvature[0, 1] + curvature[1, 0]
    bent = b11 * k1**2 + b22 * k2**2 + 2 * b12 * k1 * k2 + b66 * twist**2
    return area * np.array([isotropic + added / 2, bent / 2])


def orthotropic_residual(reference, positions, membrane, bending, warp, *, boundary=(False, False, False)):
    """Differentiate :func:`orthotropic_energy` in all 18 coordinates by complex steps; return dE/dx [N]."""
    result = np.empty((6, 3))
    for index in range(18):
        trial = np.asarray(positions, dtype=float).astype(np.complex128)
        trial.flat[index] += 1e-30j
        energy = orthotropic_energy(reference, trial, membrane, bending, warp, boundary=boundary)
        result.flat[index] = energy.sum().imag / 1e-30
    return result


def damping_potential(reference, start, end, membrane, bending, warp, times, drag, dt, *, boundary=(False,) * 3):
    """Return the step potentials [J] of membrane damping, bending damping and air drag of one triangle.

    The first two are the time over ``dt`` times the small-strain energy of the change of the Green strain and of the
    curvature; the third is a third of the drag's work. ``end`` may be complex for differentiation.

    Args:
        reference: Six rest positions [m], as in :func:`shell_energy`.
        start: Six positions at the step start [m].
        end: Six positions at the step end [m].
        membrane: C11, C22, C12, C66 [N/m].
        bending: B11, B22, B12, B66 [N m].
        warp: Warp direction at rest.
        times: Relaxation times of the membrane and the bending [s].
        drag: Normal and tangential drag [kg/m^3].
        dt: Time step [s].
        boundary: Missing-neighbor flags.
    """
    reference, start, end = (_extrapolate(np.asarray(p), boundary) for p in (reference, start, end))
    rest = (reference[1:3] - reference[0]).T
    normal = np.cross(rest[:, 0], rest[:, 1])
    area = np.linalg.norm(normal) / 2
    normal = normal / (2 * area)
    first = np.asarray(warp, dtype=float) - (np.asarray(warp, dtype=float) @ normal) * normal
    first /= np.linalg.norm(first)
    axes = np.linalg.solve(rest.T @ rest, rest.T @ np.stack([first, np.cross(normal, first)], axis=1))

    def changes(measure):
        change = axes.T @ (measure(end) - measure(start)) @ axes
        return change[0, 0], change[1, 1], change[0, 1] + change[1, 0]

    def green(points):
        edges = (points[1:3] - points[0]).T
        return edges.T @ edges / 2

    def quadratic(stiffness, strain):
        c11, c22, c12, c66 = stiffness
        return c11 * strain[0] ** 2 + c22 * strain[1] ** 2 + 2 * c12 * strain[0] * strain[1] + c66 * strain[2] ** 2

    velocity = (end[:3] - start[:3]).sum(axis=0) / (3 * dt)
    face = np.cross(start[1] - start[0], start[2] - start[0])
    face = face / np.linalg.norm(face)
    along = velocity @ face
    across = velocity - along * face
    speed, slip = along * np.sign(along.real), np.sqrt(across @ across)
    return np.array(
        [
            times[0] / dt * area / 2 * quadratic(membrane, changes(green)),
            times[1] / dt * area / 2 * quadratic(bending, changes(_curvature)),
            dt * area / 3 * (drag[0] * speed**3 + drag[1] * slip**3),
        ]
    )


def damping_residual(reference, start, end, *args, **kwargs):
    """Differentiate :func:`damping_potential` in the 18 end coordinates by complex steps; return a (3, 6, 3) array [N]."""
    result = np.empty((3, 6, 3))
    for index in range(18):
        trial = np.asarray(end, dtype=float).astype(np.complex128)
        trial.flat[index] += 1e-30j
        potential = damping_potential(reference, start, trial, *args, **kwargs)
        result.reshape(3, 18)[:, index] = potential.imag / 1e-30
    return result


def orthotropic_modulus(membrane, angle):
    """The small-strain modulus [N/m] of a strip pulled at ``angle`` [rad] from the warp, free to contract and shear."""
    c11, c22, c12, c66 = membrane
    first, ratio = c11 - c12**2 / c22, c12 / c22
    second = c22 - c12**2 / c11
    c, s = np.cos(angle), np.sin(angle)
    return 1 / (c**4 / first + s**4 / second + (1 / c66 - 2 * ratio / first) * s**2 * c**2)


def orthotropic_rigidity(bending, angle):
    """The bending stiffness [N m] of a sheet bent to a cylinder whose curved direction is at ``angle`` from the warp."""
    b11, b22, b12, b66 = bending
    c, s = np.cos(angle), np.sin(angle)
    return b11 * c**4 + b22 * s**4 + 2 * (b12 + 2 * b66) * s**2 * c**2


def orthotropic_pull(membrane, angle, tension):
    """The homogeneous state of a free strip under end loads of ``tension`` [N/m] along its length, at any strain.

    The loads keep their direction and their line of action, so the length of the strip stays along them.

    Args:
        membrane: C11, C22, C12, C66 [N/m].
        angle: Angle of the length from the warp [rad].
        tension: End load per rest width [N/m].

    Returns:
        The stretch along the length, the stretch across and the shear: ``x' = a x + s y``, ``y' = b y``.
    """
    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    warp = np.array([np.cos(angle), -np.sin(angle), 0.0])
    boundary = (True, True, True)

    def gradient(state):
        result = np.empty(3)
        for index in range(3):
            a, b, s = state + 1e-30j * np.eye(3)[index]
            points = np.vstack([np.array([[0, 0, 0], [a, 0, 0], [s, b, 0]]), np.zeros((3, 3))])
            energy = orthotropic_energy(
                np.vstack([rest, np.zeros((3, 3))]), points, membrane, (1.0, 1.0, 0.0, 1.0), warp, boundary=boundary
            )
            result[index] = energy[0].imag / 1e-30 / 0.5
        return result - [tension, 0.0, 0.0]

    state = np.array([1.0, 1.0, 0.0])
    for _ in range(50):
        residual = gradient(state)
        if np.abs(residual).max() <= 1e-12 * max(membrane):
            return state
        tangent = np.stack([(gradient(state + h) - gradient(state - h)) / 2e-6 for h in 1e-6 * np.eye(3)], axis=1)
        change = np.linalg.solve(tangent, -residual)
        state = state + change * min(1.0, 0.05 / np.abs(change).max())
    raise ValueError(f"No equilibrium of the strip at {tension} N/m")
