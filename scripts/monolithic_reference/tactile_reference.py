# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Axisymmetric reference of a rigid indenter pressed without friction into a bonded gel layer.

    python -m scripts.monolithic_reference.tactile_reference --recipe <json> ... --output <json>

The layer uses the solver's Smith energy and the penalty contact (force per rest area = stiffness x depth of
penetration) on nine-node quadrilaterals. The volume ratio is projected on linear functions per element, so the
mesh does not lock near incompressibility, and nothing is shared with the solver's linear tets. The travel of the
indenter at a given load is an unknown of the equilibrium. Every row is solved on two meshes; ``own_error`` is the
relative change of the travel between them. ``tactile_layer_criteria`` reads the table; a row is found by its full
input, so a reference of another material, thickness, indenter, stiffness or load is never used.
"""

import argparse
import hashlib
import itertools
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .tet_stress_scenes import lame

SCHEMA = "tactile-layer-reference/1"
ENERGY = "smith_log_stabilized"
OUTER_RADIUS = 0.05
"""Radius [m] of the bonded disc; its rim is held."""

MINIMUM_DETERMINANT = 0.5
"""Smallest volume ratio at an integration point for which the reference is trusted."""

_G, _W = np.polynomial.legendre.leggauss(3)


def _quadratic(x):
    """Values and derivatives of the three quadratic shape functions on [-1, 1], point index last."""
    return np.array([x * (x - 1) / 2, 1 - x * x, x * (x + 1) / 2]), np.array([x - 0.5, -2 * x, x + 0.5])


def signed_distance(indenter, r, z):
    """Distance [m] to a rigid indenter whose lowest point is z = 0, its gradient (r, z) and Hessian."""
    if indenter["kind"] == "ball":
        radius = float(indenter["radius_m"])
        offset, base = np.stack([r, z - radius], -1), radius
    elif indenter["kind"] == "punch":
        base = float(indenter["fillet_m"])
        if not 0 < base < float(indenter["radius_m"]):
            raise ValueError("The reference needs a punch with a fillet: the stress at a sharp edge has no limit")
        # Under the flat face the distance is -z at any depth; beside it the fillet joins the wall.
        beside = r - (float(indenter["radius_m"]) - base)
        offset = np.stack([np.maximum(beside, 0), -np.where(beside > 0, np.maximum(base - z, 0), 1.0)], -1)
    else:
        raise ValueError(f"Unknown indenter {indenter.get('kind')!r}")
    length = np.linalg.norm(offset, axis=-1)
    normal = offset / length[..., None]
    outer = np.einsum("...i,...j->...ij", normal, normal)
    distance, curved = length - base, np.ones_like(length, dtype=bool)
    if indenter["kind"] == "punch":
        distance, curved = np.where(beside > 0, distance, -z), (beside > 0) & (z < base)
    return distance, normal, np.where(curved[..., None, None], (np.eye(2) - outer) / length[..., None, None], 0)


def _radial_lines(indenter, refine):
    """Radial mesh lines: fine under a ball, finest at the edge of a punch, growing by a quarter outside."""
    radius = float(indenter["radius_m"])
    if indenter["kind"] == "ball":
        lines, step = list(np.arange(0, 5e-3 + 1e-12, 2.5e-4 / refine)), 2.5e-4 / refine
    else:
        fillet = float(indenter["fillet_m"])
        step = fillet / 6 / refine
        near = np.arange(radius - 2 * fillet, radius + fillet + step / 2, step)
        lines = [*np.linspace(0, near[0], int(np.ceil(near[0] / (2.5e-4 / refine))) + 1)[:-1], *near]
    while lines[-1] < OUTER_RADIUS:
        step *= 1.25 if refine == 1 else 1.25 ** (1 / refine)
        lines.append(lines[-1] + step)
    return np.array(lines)


class BondedLayer:
    """Nonlinear equilibrium of the layer under one indenter."""

    def __init__(self, indenter, thickness, young, poisson, stiffness, refine=1):
        mu, lam = lame(young, poisson)
        self.mu, self.mu_hat, self.lam_hat = mu, 4 * mu / 3, lam + 5 * mu / 6
        self.indenter, self.thickness, self.stiffness = indenter, thickness, stiffness
        z = thickness * (1 - (1 - np.linspace(0, 1, 10 * refine + 1)) ** 1.3)
        r, z = (np.sort(np.r_[a, (a[1:] + a[:-1]) / 2]) for a in (_radial_lines(indenter, refine), z))
        self.rest = np.stack(np.meshgrid(r, z, indexing="ij"), -1).reshape(-1, 2)
        ids = np.arange(len(r) * len(z)).reshape(len(r), len(z))
        columns, rows = range(0, len(r) - 1, 2), range(0, len(z) - 1, 2)
        elements = np.array([ids[i : i + 3, j : j + 3].ravel() for i in columns for j in rows])
        value, slope = _quadratic(_G)
        shape = np.einsum("ai,bj->ijab", value, value).reshape(9, 9)
        gradient = np.stack(
            [np.einsum("ai,bj->ijab", slope, value), np.einsum("ai,bj->ijab", value, slope)], -1
        ).reshape(9, 9, 2)
        jacobian = np.einsum("qni,enj->eqij", gradient, self.rest[elements])
        dn = np.einsum("eqij,qnj->eqni", np.linalg.inv(jacobian), gradient)
        radius = np.einsum("qn,en->eq", shape, self.rest[elements][..., 0])
        self.weight = np.linalg.det(jacobian) * np.outer(_W, _W).ravel() * 2 * np.pi * radius
        count = len(elements)
        self.strain = np.zeros((count, 9, 5, 18))  # F_rr F_rz F_zr F_zz F_tt from the element displacements
        self.strain[:, :, 0, 0::2], self.strain[:, :, 1, 0::2] = dn[..., 0], dn[..., 1]
        self.strain[:, :, 2, 1::2], self.strain[:, :, 3, 1::2] = dn[..., 0], dn[..., 1]
        self.strain[:, :, 4, 0::2] = shape[None] / radius[..., None]
        linear = np.stack([np.ones(9), np.repeat(_G, 3), np.tile(_G, 3)], -1)
        mass = np.einsum("eq,qi,qj->eij", self.weight, linear, linear)
        self.project = np.einsum("qi,eij,pj,ep->eqp", linear, np.linalg.inv(mass), linear, self.weight)
        self.dof = np.stack([2 * elements, 2 * elements + 1], -1).reshape(count, 18)
        self.top = np.array([ids[i : i + 3, -1] for i in columns])
        self.top_shape = value.T
        edge = self.rest[self.top][..., 0]
        self.top_weight = (edge @ slope) * _W * 2 * np.pi * (edge @ value)
        self.top_dof = np.stack([2 * self.top, 2 * self.top + 1], -1).reshape(-1, 6)
        held = np.zeros((len(self.rest), 2), bool)
        held[ids[:, 0]] = held[ids[-1]] = True
        held[ids[0], 0] = True
        self.size = 2 * len(self.rest)
        self.free = np.r_[np.flatnonzero(~held.ravel()), self.size]  # the last unknown is the travel
        self.solution = np.zeros(self.size + 1)

    def _invariants(self, u):
        f = np.einsum("eqij,ej->eqi", self.strain, u[self.dof]) + np.array([1, 0, 0, 1, 1.0])
        plane = f[..., 0] * f[..., 3] - f[..., 1] * f[..., 2]
        cofactor = np.stack(
            [f[..., 3] * f[..., 4], -f[..., 2] * f[..., 4], -f[..., 1] * f[..., 4], f[..., 0] * f[..., 4], plane], -1
        )
        return f, cofactor, plane * f[..., 4], (f**2).sum(-1)

    def _contact(self, unknowns):
        """Gap, gradient and Hessian of the surface points, and the points themselves (z above the base)."""
        x = np.einsum("qn,eni->eqi", self.top_shape, (self.rest + unknowns[:-1].reshape(-1, 2))[self.top])
        return signed_distance(self.indenter, x[..., 0], x[..., 1] - self.thickness + unknowns[-1])

    def energy(self, unknowns, load):
        """Potential [J] of the layer, the penalty and the load; infinite for an inverted point."""
        _, _, det, square = self._invariants(unknowns[:-1])
        if det.min() <= 0:
            return np.inf
        volume = np.einsum("eqp,ep->eq", self.project, det) - 1
        density = self.mu_hat / 2 * (square - 3 - np.log((square + 1) / 4)) - self.mu * (det - 1)
        depth = np.maximum(-self._contact(unknowns)[0], 0)
        elastic = (self.weight * (density + self.lam_hat / 2 * volume**2)).sum()
        return elastic + self.stiffness / 2 * (self.top_weight * depth**2).sum() - load * unknowns[-1]

    def system(self, unknowns, load):
        """Residual and exact tangent."""
        import scipy.sparse as sp

        f, cofactor, det, square = self._invariants(unknowns[:-1])
        scale = self.mu_hat * (1 - 1 / (square + 1))
        volume = np.einsum("eqp,ep->eq", self.project, det) - 1
        pull = self.lam_hat * volume - self.mu
        stress = scale[..., None] * f + pull[..., None] * cofactor
        second = np.zeros((5, 5, 5))  # third derivative of det F = (f0 f3 - f1 f2) f4
        for a, b, c, sign in ((0, 3, 4, 1), (1, 2, 4, -1)):
            for index in itertools.permutations((a, b, c)):
                second[index] = sign
        moduli = pull[..., None, None] * np.einsum("ijk,eqk->eqij", second, f) + scale[..., None, None] * np.eye(5)
        moduli += (2 * self.mu_hat / (square + 1) ** 2)[..., None, None] * np.einsum("eqi,eqj->eqij", f, f)
        residual = np.zeros(self.size + 1)
        np.add.at(residual, self.dof, np.einsum("eq,eqi,eqij->ej", self.weight, stress, self.strain))
        weighted = self.weight[..., None, None] * moduli
        tangent = np.einsum("eqia,eqij,eqjb->eab", self.strain, weighted, self.strain, optimize=True)
        swell = np.einsum("eqi,eqia->eqa", cofactor, self.strain)
        tangent += self.lam_hat * np.einsum(
            "eqa,eq,eqp,epb->eab", swell, self.weight, self.project, swell, optimize=True
        )
        gap, normal, curvature = self._contact(unknowns)
        depth = np.maximum(-gap, 0)
        push = -(self.stiffness * self.top_weight * depth)[..., None] * normal
        outer = np.einsum("eqi,eqj->eqij", normal, normal)
        bend = outer * (depth > 0)[..., None, None] - depth[..., None, None] * curvature
        bend = (self.stiffness * self.top_weight)[..., None, None] * bend
        # The travel moves every surface point against the indenter: a third column of unit vertical motion.
        spread = np.zeros((3, 2, 7))
        for n in range(3):
            spread[:, 0, 2 * n], spread[:, 1, 2 * n + 1] = self.top_shape[:, n], self.top_shape[:, n]
        spread[:, 1, 6] = 1
        dof = np.concatenate([self.top_dof, np.full((len(self.top_dof), 1), self.size)], 1)
        np.add.at(residual, dof, np.einsum("qia,eqi->ea", spread, push))
        contact = np.einsum("qia,eqij,qjb->eab", spread, bend, spread, optimize=True)
        residual[-1] -= load
        i = np.r_[np.repeat(self.dof, 18, 1).ravel(), np.repeat(dof, 7, 1).ravel()]
        j = np.r_[np.tile(self.dof, (1, 18)).ravel(), np.tile(dof, (1, 7)).ravel()]
        return residual, sp.csr_matrix((np.r_[tangent.ravel(), contact.ravel()], (i, j)), (self.size + 1,) * 2)

    def _solve(self, x, load, free, tolerance, iterations=30):
        """Newton iteration on the unknowns ``free`` with an energy line search; raises when it does not converge."""
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl

        for iteration in range(iterations):
            residual, tangent = self.system(x, load)
            if iteration and np.abs(residual[free]).max() < tolerance:
                return x
            matrix, shift, step = tangent[free][:, free].tocsc(), 0.0, np.zeros_like(x)
            for _ in range(12):  # shift the tangent until the step descends
                step[free] = -spl.spsolve(matrix + shift * sp.diags(np.abs(matrix.diagonal())), residual[free])
                if residual @ step < 0:
                    break
                shift = max(4 * shift, 1e-3)
            else:
                break
            before, fraction = self.energy(x, load), 1.0
            while fraction > 1e-6 and not self.energy(x + fraction * step, load) <= before + 1e-12 * abs(before):
                fraction /= 2
            x = x + fraction * step
        raise RuntimeError(f"No equilibrium at travel {x[-1]} m, load {load} N")

    def press(self, load, *, stride=0.02, tolerance=1e-9):
        """Equilibrium travel [m] under ``load`` [N], starting from the last solution.

        The travel is raised by ``stride`` thicknesses until the contact carries the load; a stride that does not
        converge is halved. The load is then prescribed and the travel solved with the layer.
        """
        x, step, smallest = self.solution.copy(), stride * self.thickness, stride * self.thickness / 64
        while self.contact_force(x) < load:
            trial = x.copy()
            trial[-1] += step
            try:
                x = self._solve(trial, 0.0, self.free[:-1], tolerance * max(load, 1.0))
            except RuntimeError:
                step /= 2
                if step < smallest:
                    raise
        x = self._solve(x, load, self.free, tolerance * load)
        lowest = float(self._invariants(x[:-1])[2].min())
        if lowest < MINIMUM_DETERMINANT:
            raise RuntimeError(f"The reference is too distorted at {load} N: smallest det F {lowest:.3f}")
        self.solution = x
        return self.solution[-1]

    def contact_force(self, unknowns=None):
        """Vertical force [N] of the penalty at ``unknowns``, by default the last solution."""
        gap, normal, _ = self._contact(self.solution if unknowns is None else unknowns)
        return -(self.stiffness * self.top_weight * np.maximum(-gap, 0) * normal[..., 1]).sum()


def row_input(recipe, variant, load):
    """The full input of a reference row for one load of a gel variant of ``recipe``.

    The half width does not enter the solution, a disk of radius 50 mm held at its rim: a free rim at the half widths
    of the recipes (15 and 20 mm) changes the travel by at most 0.13%. It is part of the key so that a narrower gel
    does not pick up this reference."""
    spec, gel = recipe["variants"][variant], recipe["gel"]
    return {
        "energy": ENERGY,
        "indenter": dict(recipe["indenter"], **spec.get("indenter", {})),
        "thickness_m": float(gel["thickness_m"]),
        "half_width_m": float(gel["half_width_m"]),
        "young_pa": float(gel["young_pa"]),
        "poisson": float(spec["poisson"]),
        "contact_stiffness_pa_m": float(spec["contact_stiffness_pa_m"]),
        "load_n": float(load),
    }


def travels(inputs, refine):
    """Travel [m] of the indenter for ``inputs`` that differ only in their load, in rising order of load."""
    first = inputs[0]
    layer = BondedLayer(
        {k: v for k, v in first["indenter"].items() if k != "mass_kg"},
        *(first[k] for k in ("thickness_m", "young_pa", "poisson", "contact_stiffness_pa_m")),
        refine,
    )
    found = []
    for row in inputs:
        depth = layer.press(row["load_n"])
        if abs(layer.contact_force() / row["load_n"] - 1) > 1e-6:
            raise RuntimeError(f"The contact carries {layer.contact_force()} N of {row['load_n']} N")
        found.append(depth)
    return found


def solve_groups(groups, solve=map):
    """Reference rows of ``groups`` of inputs, each solved on two meshes; ``solve`` maps like the builtin."""
    groups = [sorted(rows, key=lambda row: row["load_n"]) for rows in groups]
    tasks = [(rows, refine) for rows in groups for refine in (1, 2)]
    solved = list(solve(travels, *zip(*tasks, strict=True)))
    return [
        {"input": row, "depth_m": fine, "own_error": coarse / fine - 1}
        for k, rows in enumerate(groups)
        for row, coarse, fine in zip(rows, solved[2 * k], solved[2 * k + 1], strict=True)
    ]


def gel_rows(recipe):
    """Reference inputs a recipe needs, grouped by the variants that share everything but the load."""
    groups = {}
    for name, spec in recipe["variants"].items():
        if spec.get("target", "gel") == "gel":
            for load in spec["loads_n"]:
                row = row_input(recipe, name, load)
                key = json.dumps({k: v for k, v in row.items() if k != "load_n"}, sort_keys=True)
                groups.setdefault(key, {})[row["load_n"]] = row
    return [list(rows.values()) for rows in groups.values()]


def script_sha256():
    """Hash of this file, stored with a table so that a table of another version is noticed."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    groups = {}
    for path in args.recipe:
        for rows in gel_rows(json.loads(path.read_text())):
            for row in rows:
                key = json.dumps({k: v for k, v in row.items() if k != "load_n"}, sort_keys=True)
                groups.setdefault(key, {})[row["load_n"]] = row
    # The meshes are small: one thread each, all of them at once.
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with ProcessPoolExecutor(min(2 * len(groups), 8), multiprocessing.get_context("spawn")) as pool:
        solved = solve_groups([list(rows.values()) for rows in groups.values()], pool.map)
    for row in solved:
        given = row["input"]
        print(
            f"{given['indenter']['kind']} nu {given['poisson']} {given['load_n']} N:"
            f" depth {1e3 * row['depth_m']:.4f} mm, own error {row['own_error']:+.2%}"
        )
    record = {"schema": SCHEMA, "script_sha256": script_sha256(), "rows": solved}
    args.output.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
