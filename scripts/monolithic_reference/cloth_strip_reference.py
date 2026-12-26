# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""References for strip tests: a strip under its own weight as a plane beam, and one pulled between two clamps.

The beam is inextensible, for the shape at rest and the motion after a release. It is the thin-strip limit of the
solver's sheet bent about its width, written without any of its code: no width, no stretch, no shell element and
another time integration. ``run_cloth_calibration`` draws its test data from it. For a strip cut off the axes, which
twists, there is an orthotropic plate, for small drops only. The pulled strip stays flat; its law is the solver's, but
polynomials over the whole strip take the place of the triangles.
Imports no Newton or Warp code.
"""

import contextlib

import numpy as np

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    # Newton does not ask for it; without it the solves below are only slower.
    def threadpool_limits(_):
        return contextlib.nullcontext()


def cantilever_tip(load):
    """Reach and drop of the free end over the length, for a strip clamped level (the elastica).

    Args:
        load: Weight per area times the length cubed over the bending stiffness, ``rho g L^3 / B``.
    """
    from scipy.integrate import solve_bvp

    s = np.linspace(0, 1, 101)

    def slope(value):
        # The angle below the horizontal: B theta'' = -w (L - s) cos(theta), clamped at 0 and free of moment at 1.
        return lambda t, y: np.vstack((y[1], -value * (1 - t) * np.cos(y[0])))

    shape = np.zeros((2, s.size))
    for value in np.geomspace(min(load, 0.5), load, 12):
        solution = solve_bvp(slope(value), lambda a, b: np.array([a[0], b[1]]), s, shape, tol=1e-8, max_nodes=20000)
        if not solution.success:
            raise ValueError(f"No shape of the strip at load {value}: {solution.message}")
        shape = solution.sol(s)
    t = np.linspace(0, 1, 2001)
    angle = solution.sol(t)[0]
    return float(np.trapezoid(np.cos(angle), t)), float(np.trapezoid(np.sin(angle), t))


def plate_drop(length, width, angle, bending, pressure, *, order=(8, 5)):
    """Mean drop [m] of the free end of a clamped strip as an orthotropic plate, for drops far below its length.

    Ritz's method: the least energy among the polynomials x^2 .. x^(1 + order[0]) times 1 .. y^(order[1] - 1).

    Args:
        length: Free length [m].
        width: Width [m].
        angle: Angle from the warp to the strip [rad].
        bending: B11, B22, B12 and B66 [N m] in the axes of the cloth; the moment of the twist is 2 B66 w_12.
        pressure: Weight per area [Pa].
        order: The number of powers along and across the strip.
    """
    (x, a), (y, b) = (np.polynomial.legendre.leggauss(12) for _ in range(2))
    x, a, y, b = (x + 1) / 2, a / 2, y / 2, b / 2  # Along in lengths, across in widths.
    c, s = np.cos(angle), np.sin(angle)
    energy = 0.0

    def powers(points, exponents, derivative, scale):
        factor = np.prod([exponents - k for k in range(derivative)], axis=0) if derivative else 1.0
        return factor * points[:, None] ** np.maximum(exponents - derivative, 0) / scale**derivative

    along, across = np.arange(2, 2 + order[0]), np.arange(order[1])

    def field(i, j, points=x):
        return np.einsum("pm,qn->pqmn", powers(points, along, i, length), powers(y, across, j, width))

    xx, yy, xy = field(2, 0), field(0, 2), field(1, 1)
    # The second derivatives along the warp and the weft of the cloth.
    warp = c**2 * xx + s**2 * yy - 2 * s * c * xy
    weft = s**2 * xx + c**2 * yy + 2 * s * c * xy
    twist = s * c * (xx - yy) + (c**2 - s**2) * xy
    pairs = ((warp, warp, 1, 0), (weft, weft, 1, 1), (warp, weft, 2, 2), (twist, twist, 4, 3))
    for left, right, count, k in pairs:
        part = count * bending[k] * np.einsum("p,q,pqmn,pqkl->mnkl", a, b, left, right)
        energy = energy + (part + part.transpose(2, 3, 0, 1)) / 2
    work = pressure * np.einsum("p,q,pqmn->mn", a, b, field(0, 0))
    size = work.size
    shape = np.linalg.solve(energy.reshape(size, size), work.ravel()).reshape(work.shape)
    return float(np.einsum("q,pqmn,mn->", b, field(0, 0, np.ones(1)), shape))


def clamped_pull(membrane, angle, strain, *, length, width, degree=24):
    """The force [N] that holds a flat strip stretched between two clamps, and its width [m] in the middle.

    Ritz's method on the membrane energy of ``cloth_oracle.orthotropic_energy``, at any strain. The stress is singular
    at the corners of the clamps, so the error falls with the square of the degree only; what two degrees give is
    extrapolated.

    Args:
        membrane: C11, C22, C12 and C66 [N/m].
        angle: Angle from the warp to the strip [rad].
        strain: The distance of the clamps over that without force, less one.
        length: Free length without force [m].
        width: Width [m].
        degree: The higher degree of the polynomials, in either direction.
    """
    # A thread per core makes these solves a hundred times slower where the cores have other work.
    with threadpool_limits(4):
        coarse, fine = (_pull(membrane, angle, strain, length, width, d) for d in (degree // 2, degree))
    return fine + (fine - coarse) / ((degree / (degree // 2)) ** 2 - 1)


def _pull(membrane, angle, strain, length, width, degree):
    legendre = np.polynomial.legendre
    (x, a), (y, b) = (legendre.leggauss(degree + 6) for _ in range(2))
    slopes = legendre.legder(np.eye(degree + 1))
    p, q = legendre.legvander(x, degree), legendre.legvander(y, degree)
    dp, dq = legendre.legval(x, slopes).T, legendre.legval(y, slopes).T
    # Displacements beyond the uniform stretch: they vanish at the clamps and change sign with x and y together.
    i, j = np.array([(i, j) for i in range(degree + 1) for j in range(degree + 1) if (i + j) % 2]).T
    hold = 1 - x[:, None] ** 2
    along = ((hold * dp - 2 * x[:, None] * p)[:, None, i] * q[None, :, j]).reshape(-1, len(i)) * 2 / length
    across = ((hold * p)[:, None, i] * dq[None, :, j]).reshape(-1, len(i)) * 2 / width
    slope, area = np.stack([along, across], axis=1), np.outer(a, b).ravel() * length * width / 4
    # The energy per area is a sum of c / 2 (f A f / 2 - rest)^2 and a quadratic one, in the deformation gradient f.
    c11, c22, c12, c66 = membrane
    shear = min(c66, (min(c11, c22) - c12) / 2)
    warp, weft = np.array([np.cos(angle), -np.sin(angle)]), np.array([np.sin(angle), np.cos(angle)])
    determinant = np.fliplr(np.diag([1.0, -1.0, -1.0, 1.0]))
    plain = shear * (np.eye(4) - determinant)
    parts = (
        (c12 + shear, determinant, 1.0),
        (c11 - c12 - 2 * shear, np.kron(np.eye(2), np.outer(warp, warp)), 0.5),
        (c22 - c12 - 2 * shear, np.kron(np.eye(2), np.outer(weft, weft)), 0.5),
        (c66 - shear, np.kron(np.eye(2), np.outer(warp, weft) + np.outer(weft, warp)), 0.0),
    )
    unknown = np.zeros((2, len(i)))
    for _ in range(40):
        f = np.array([1 + strain, 0, 0, 1]) + np.einsum("im,njm->nij", unknown, slope).reshape(-1, 4)
        stress, tangent = f @ plain, np.broadcast_to(plain, (len(f), 4, 4)).copy()
        for stiffness, form, rest in parts:
            part = f @ form
            value = np.sum(f * part, axis=1) / 2 - rest
            stress += stiffness * value[:, None] * part
            tangent += stiffness * (value[:, None, None] * form + part[:, :, None] * part[:, None, :])
        residual = np.einsum("n,nij,njm->im", area, stress.reshape(-1, 2, 2), slope).ravel()
        weighted = area[:, None, None] * tangent

        def block(k, n, weighted=weighted):
            pairs = [(u, v) for u in range(2) for v in range(2)]
            return sum(slope[:, u].T @ (weighted[:, 2 * k + u, 2 * n + v, None] * slope[:, v]) for u, v in pairs)

        change = np.linalg.solve(np.block([[block(k, n) for n in range(2)] for k in range(2)]), -residual)
        if np.abs(change).max() <= 1e-10 * length:
            break
        unknown = unknown + change.reshape(2, -1)
    else:
        raise ValueError(f"No equilibrium of the strip at a strain of {strain}")
    ends = legendre.legvander([1.0], degree)[0] - legendre.legvander([-1.0], degree)[0]
    middle = (legendre.legvander([0.0], degree)[0][i] * ends[j]) @ unknown[1]
    return np.array([area @ stress[:, 0] / length, width + middle])


def released_tip(times, *, length, density, bending, relaxation, drag, gravity=9.81, cells=20):
    """Reach and drop [m] at ``times`` of the free end of a strip clamped level that was straight and at rest at time 0.

    The strip is a chain of rigid cells joined by hinges (:func:`chain_motion`). The error of the chain falls with the
    square of the cell and is extrapolated from ``cells`` and twice as many: with 20, a thousandth of a millimeter is
    left on a strip of 8 cm.

    Args:
        times: Increasing times [s].
        length: Free length [m].
        density: Mass per area [kg/m^2].
        bending: Bending stiffness along the strip [N m].
        relaxation: Relaxation time of the bending [s].
        drag: Normal and tangential air drag [kg/m^3].
        gravity: Gravity [m/s^2].
        cells: Rigid cells of the coarser chain.

    Returns:
        One row per time.
    """
    tips = []
    for n in (cells, 2 * cells):
        h, angle, _ = chain_motion(
            times,
            length=length,
            density=density,
            bending=bending,
            relaxation=relaxation,
            drag=drag,
            gravity=gravity,
            cells=n,
        )
        tips.append(np.c_[h / 2 + h * np.cos(angle).sum(axis=0), h * np.sin(angle).sum(axis=0)])
    ratio = ((2 * cells + 0.5) / (cells + 0.5)) ** 2
    return tips[1] + (tips[1] - tips[0]) / (ratio - 1)


def chain_motion(times, *, length, density, bending, relaxation, drag, gravity, cells):
    """The motion of the chain behind :func:`released_tip`: the cell [m], and per cell and time its angle below the
    horizontal [rad] and the rate of that [rad/s].

    The first hinge is half a cell from the clamp line. Each hinge and the free end carry the mass around them.
    """
    from scipy.integrate import solve_ivp

    times, h = np.asarray(times, dtype=float), length / (cells + 0.5)
    mass = np.full(cells, density * h)
    mass[-1] /= 2
    beyond = np.cumsum(mass[::-1])[::-1]
    order = np.arange(cells)
    inertia = beyond[np.maximum.outer(order, order)] * h**2
    hinge = np.eye(cells) - np.eye(cells, k=-1)
    stiffness = bending / h * hinge.T @ hinge

    def rate(_, state):
        # The unknowns are the angles of the cells below the horizontal; x runs outward, z up.
        angle, turn = state[:cells], state[cells:]
        c, s = np.cos(angle), np.sin(angle)
        ends = np.r_[[[0.0, 0.0]], np.cumsum(-h * turn[:, None] * np.c_[s, c], axis=0)]
        along, normal = np.c_[c, -s], np.c_[s, c]
        speed = (ends[1:] + ends[:-1]) / 2
        force = np.zeros((cells, 2))
        for direction, k in ((normal, drag[0]), (along, drag[1])):
            v = np.sum(speed * direction, axis=1)
            force -= k * h * (v * np.abs(v))[:, None] * direction
        nodes = (force + np.r_[force[1:], [[0.0, 0.0]]]) / 2
        nodes[:, 1] -= mass * gravity
        carried = np.cumsum(nodes[::-1], axis=0)[::-1]
        torque = -stiffness @ (angle + relaxation * turn) - h * np.sum(normal * carried, axis=1)
        relative = angle[:, None] - angle[None]
        acceleration = np.linalg.solve(inertia * np.cos(relative), torque - (inertia * np.sin(relative)) @ turn**2)
        return np.r_[turn, acceleration]

    def jacobian(_, state):
        # Of the stiff terms only. One from differences of ``rate`` stalls the integrator near the rest.
        block = -np.linalg.solve(inertia * np.cos(state[:cells, None] - state[None, :cells]), stiffness)
        return np.block([[np.zeros((cells, cells)), np.eye(cells)], [block, relaxation * block]])

    solution = solve_ivp(
        rate, (0.0, times[-1]), np.zeros(2 * cells), method="BDF", t_eval=times, jac=jacobian, rtol=1e-7, atol=1e-9
    )
    if not solution.success:
        raise ValueError(f"The released strip was not integrated: {solution.message}")
    return h, solution.y[:cells], solution.y[cells:]
