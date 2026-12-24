# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Release a flat square sheet held at two corners (P13 E2), in SI units.

    python -m scripts.monolithic_reference.run_cloth_hang --cells N --recipe fixtures/cloth_hang_v1.json \\
        --device cuda:0 --precision fp32 --use-cuda-graph --output NEW_DIR

There is no contact, so the step cost is the shell, the linear solve and the per-step checks. ``--held-corners 1``
frees one of the two corners: the negative control of how they share the load. (The balance of the forces holds for
one corner as well; ``cloth_stage_criteria`` checks that gate against a sheet of the wrong stiffness.)
"""

import argparse
import json

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

from .cloth_contact_run import add_arguments, create_solver, execute, publication


def cross_grid(cells, width):
    """A square sheet of ``cells`` x ``cells`` with alternating diagonals: rest positions [m] and triangles."""
    if type(cells) is not int or cells < 2 or not np.isfinite(width) or width <= 0:
        raise ValueError(f"Require at least two cells per side and a positive width, got {cells} and {width}")
    ticks = np.linspace(0.0, width, cells + 1)
    points = np.array([(x, y, 0.0) for x in ticks for y in ticks])
    faces = []
    for i in range(cells):
        for j in range(cells):
            a = i * (cells + 1) + j
            b, c, d = a + cells + 1, a + cells + 2, a + 1
            faces += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return points, np.asarray(faces, dtype=np.int32)


class ClothHangScene:
    """A sheet under gravity with fixed corners; no contact and no artificial damping."""

    def __init__(self, recipe, *, cells, held_corners=2, device="cpu", precision="fp64", use_cuda_graph=False):
        if recipe.get("units") != "SI":
            raise ValueError("Require an SI cloth-hang recipe")
        if held_corners not in (1, 2):
            raise ValueError(f"Require one or two held corners, got {held_corners}")
        self.dt, duration = float(recipe["dt_s"]), float(recipe["duration_s"])
        if not np.isfinite([self.dt, duration]).all() or min(self.dt, duration) <= 0:
            raise ValueError("Require finite positive timestep and duration")
        if not np.isclose(duration / self.dt, round(duration / self.dt)):
            raise ValueError("Require an integral planned step count")
        self.total_steps = round(duration / self.dt)
        self.steps, self.phase = 0, "hang"
        material, width = recipe["material"], recipe["cloth"]["width_m"]
        rest, self.triangles = cross_grid(cells, width)
        rest = rest.astype(np.float32).astype(float)
        self.owners = np.zeros(len(self.triangles), dtype=int)
        self.thicknesses = np.full(len(self.triangles), material["thickness_m"])
        # The corners at y = width: the last vertex of the first and of the last column.
        held = [cells, len(rest) - 1][:held_corners]
        x = rest[self.triangles]
        areas = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
        mass = np.zeros(len(rest))
        np.add.at(mass, self.triangles.ravel(), np.repeat(areas * material["surface_density_kg_m2"] / 3, 3))
        mass[held] = 0.0
        gravity = (0.0, 0.0, -9.81)
        builder = newton.ModelBuilder(gravity=gravity)
        for point, value in zip(rest, mass, strict=True):
            builder.add_particle(wp.vec3(point), wp.vec3(0), float(value))
        lam, mu = material["membrane_lambda_N_m"], material["membrane_mu_N_m"]
        for face in self.triangles:
            builder.add_triangle(*map(int, face), tri_ke=mu, tri_ka=lam, tri_kd=0, tri_drag=0, tri_lift=0)
        self.model = builder.finalize(device=device)
        bending = (material["bending_alpha_N_m"], material["bending_beta_N_m"])
        inputs = [
            SolverMonolithic.ClothInput(
                triangle_ids=tuple(range(len(self.triangles))),
                bending=bending,
                thickness=material["thickness_m"],
                surface_density=material["surface_density_kg_m2"],
            )
        ]
        options = dict(
            recipe["solver"],
            precision=SolverMonolithic.Precision(precision),
            pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
            use_cuda_graph=use_cuda_graph,
        )
        self.solver = create_solver(self.model, inputs, options, "off", None)
        self.state = self.solver.create_state(dt=self.dt)
        self.control = self.solver.create_control()
        self.metadata = {
            "kind": "cloth-hang",
            "recipe": recipe,
            "cells": cells,
            "held_vertices": held,
            "method": "off",
            "method_config": None,
            "free_mass_kg": float(mass.sum()),
            "gravity_m_s2": list(gravity),
            "initial_state": "flat and at rest",
        }

    def reset(self):
        """Start again from t = 0 on the same solver."""
        self.state = self.solver.create_state(dt=self.dt)
        self.steps = 0
        return self.state

    def step(self):
        """Advance the physical clock only after a valid solver publication."""
        previous = self.solver.last_stats.step_generation
        self.solver.step(self.state, self.state, self.control, dt=self.dt)
        stats = self.solver.last_stats
        self.last_forces = self.solver.get_contact_forces(self.state)
        if publication(stats, self.last_forces, previous_generation=previous) == "HARD_FAILURE":
            raise RuntimeError(f"{stats.status}: {stats.failure_reason}")
        self.steps += 1
        return stats


def main():
    """Record the hanging sheet with the shared cloth receipts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--held-corners", type=int, choices=(1, 2), default=2)
    add_arguments(parser)
    args = parser.parse_args()
    if args.method != "off" or args.method_config is not None:
        parser.error("the hanging sheet has no contact; leave --method off")
    recipe = json.loads(args.recipe.read_text())
    return execute(
        lambda: ClothHangScene(
            recipe,
            cells=args.cells,
            held_corners=args.held_corners,
            device=args.device,
            precision=args.precision,
            use_cuda_graph=args.use_cuda_graph,
        ),
        args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
