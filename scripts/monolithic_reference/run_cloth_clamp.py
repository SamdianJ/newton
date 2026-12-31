# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Move the clamps of a cloth and compare what they feel with a reference and with the balance of momentum (P13 E4).

    python -m scripts.monolithic_reference.run_cloth_clamp --recipe fixtures/cloth_clamp_v1.json \\
        --device cuda:0 --precision fp32 --use-cuda-graph --output NEW_DIR

Two parts, one after the other:

- ``stretch``: a woven strip cut off its axes is pulled by one of its two clamps at a constant speed and then held;
- ``lift``: a sheet lies on a table and is lifted by one edge, over the table and off it, until it hangs.

``pull_error`` is the relative difference of the force that holds the strip at the end from ``clamped_pull``, which
shares no code with the solver, and ``start_difference`` that from the force on the same mesh when it starts stretched
at rest, as the calibration does. ``pull_balance`` is the sum of the forces of both clamps over that of one.
``momentum_error`` is the largest difference, in any step of the lift, between the clamp, the table and the weight
together and the change of momentum of the free vertices, in weights. ``hang_error`` is the difference of the mean
clamp force of the last ``hang_steps`` steps, about one swing of the hanging sheet, from the weight, also in weights.
``tracking_error_m`` is the largest distance of a clamped vertex from its target in either part.

``penetration_m`` is the depth of the deepest contact sample below the table. The samples of a cloth triangle lie
inside it, a sixth of its height from an edge, so the free edge of a sheet that stands upright on it sinks in by up to
that much before the table carries it. ``edge_depth_cells`` is the depth of the deepest vertex in cells
(``edge_depth_m`` in meters, without a gate); its limit is this sixth, a property of the contact samples and not of
the clamps. While the edge stays straight it follows from ``penetration_m``.

``--clamps still`` leaves the targets where they start: the negative control, which must fail ``pull_error``,
``hang_error`` and ``start_difference``.

Writes ``rows.json`` (the forces of every step), ``states.npz`` (for each part its triangles and the positions before the
first and after every step) and ``criteria.json`` as ``run_cloth_strips`` does.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

from .cloth_calibration import PULL_STEP, ClampedScene, StepFailed, tension_mesh
from .cloth_contact_run import publication
from .cloth_strip_reference import clamped_pull
from .feature_verdict import end_identity, run_identity
from .run_cloth_hang import cross_grid
from .run_cloth_strips import COUNTS, report

RECIPE = Path(__file__).with_name("fixtures") / "cloth_clamp_v1.json"
GATES = (
    "pull_error",
    "start_difference",
    "pull_balance",
    "momentum_error",
    "hang_error",
    "penetration_m",
    "edge_depth_cells",
    "tracking_error_m",
    "hard_failures",
    "stopped_steps",
)
#: The only configuration that can pass; still clamps are the negative control.
ACCEPTANCE = {"clamps": "moving", "device": "cuda:0", "precision": "fp32", "use_cuda_graph": True}
#: The contact samples of a cloth triangle, as weights of its corners.
SAMPLES = (np.ones((3, 3)) + 3 * np.eye(3)) / 6


class ClothClampScene:
    """The parts of a recipe in order; each builds its sheet when the one before it has ended."""

    def __init__(self, recipe, *, clamps="moving", device="cpu", precision="fp64", use_cuda_graph=False):
        if recipe.get("units") != "SI" or clamps not in ("moving", "still"):
            raise ValueError("Require an SI recipe and clamps moving or still")
        self.recipe, self.moving, self.parts = recipe, clamps == "moving", list(recipe["parts"])
        self.options = {"device": device, "precision": precision, "use_cuda_graph": use_cuda_graph}
        self.total_steps = sum(self._steps(part) for part in recipe["parts"].values())
        self.steps, self.counts, self.records, self.states = 0, dict.fromkeys(COUNTS, 0), {}, {}
        self._start(self.parts[0])

    @staticmethod
    def _steps(part):
        return sum(part[k] for k in ("rest_steps", "move_steps", "hold_steps"))

    def _start(self, name):
        part, sheet = self.recipe["parts"][name], self.recipe["parts"][name]["sheet"]
        builder, options, self.table = newton.ModelBuilder(gravity=(0, 0, -part["gravity_m_s2"])), {}, None
        if name == "stretch":
            points, faces, fixed = tension_mesh(sheet["length_m"], sheet["width_m"], sheet["cells"])
            self.moved = points[:, 0] == sheet["length_m"]
        elif name == "lift":
            points, faces = cross_grid(sheet["cells"], sheet["width_m"])
            points[:, 2] = sheet["thickness_m"] / 2
            self.moved = fixed = points[:, 0] == 0
            # The top of the table is the plane z = 0.
            self.table, options = sheet["thickness_m"] / 2, part["contact"]
            x, y, z = part["table_half_extents_m"]
            builder.add_shape_box(-1, xform=wp.transform((x / 2, 0, -z), wp.quat_identity()), hx=x, hy=y, hz=z)
        else:
            raise ValueError(f"Unknown part {name!r}")
        points = points.astype(np.float32).astype(float)
        edges = points[faces[:, 1:]] - points[faces[:, :1]]
        area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2
        share = np.bincount(faces.ravel(), np.repeat(area * sheet["surface_density_kg_m2"] / 3, 3))
        self.mass, self.weight = np.where(fixed, 0.0, share), share.sum() * part["gravity_m_s2"]
        for point, value in zip(points, self.mass, strict=True):
            builder.add_particle(wp.vec3(*point), wp.vec3(), float(value), radius=sheet["thickness_m"] / 2)
        for face in faces:
            builder.add_triangle(*map(int, face), tri_ke=0, tri_ka=0, tri_kd=0, tri_drag=0, tri_lift=0)
        angle = np.radians(sheet["angle_deg"])
        self.model = builder.finalize(device=self.options["device"])
        self.solver = SolverMonolithic(
            self.model,
            cloth_inputs=[
                SolverMonolithic.ClothInput(
                    triangle_ids=tuple(range(len(faces))),
                    membrane_stiffness=tuple(sheet["membrane_N_m"]),
                    bending=tuple(sheet["bending_N_m"]),
                    warp=(np.cos(angle), -np.sin(angle), 0.0),
                    thickness=sheet["thickness_m"],
                    surface_density=sheet["surface_density_kg_m2"],
                    membrane_damping=sheet["membrane_damping_s"],
                    bending_damping=sheet["bending_damping_s"],
                )
            ],
            precision=self.options["precision"],
            pcg_mode="production",
            use_cuda_graph=self.options["use_cuda_graph"],
            **{**self.recipe["solver"], **options},
        )
        self.dt = float(part["dt_s"])
        self.state, self.control = self.solver.create_state(dt=self.dt), self.solver.create_control()
        self.name, self.points, self.faces, self.fixed, self.done = name, points, faces, fixed, 0
        self.speed, self.records[name] = np.zeros(3), []
        self.states |= {f"{name}_triangles": faces, f"{name}_x": [self.state.particle_q.numpy().copy()]}

    def move(self, step):
        """How far the moving clamp is from its start [m] after ``step`` steps of the part."""
        part = self.recipe["parts"][self.name]
        way = np.clip((step - part["rest_steps"]) / part["move_steps"], 0, 1)
        if self.name == "lift":
            way = (1 - np.cos(np.pi * way)) / 2
        return way * np.array(part["move_m"], dtype=float) * self.moving

    def step(self):
        """One step; a hard failure raises."""
        if self.done == self._steps(self.recipe["parts"][self.name]):
            self._start(self.parts[self.parts.index(self.name) + 1])
        target = self.points.copy()
        target[self.moved] += self.move(self.done + 1)
        self.control._monolithic_cloth.target_position.assign(target)
        previous = self.solver.last_stats.step_generation
        self.solver.step(self.state, self.state, self.control, dt=self.dt)
        stats, contact = self.solver.last_stats, self.solver.get_contact_forces(self.state)
        label = publication(stats, contact, previous_generation=previous)
        self.counts[label] += 1
        if label == "HARD_FAILURE":
            raise RuntimeError(f"step {self.steps} ({self.name}): {stats.status}: {stats.failure_reason}")
        self.steps, self.done = self.steps + 1, self.done + 1
        q, held = self.state.particle_q.numpy(), self.solver.get_cloth_clamp_forces(self.state)
        self.states[f"{self.name}_x"].append(q.copy())
        momentum = self.mass @ self.state.particle_qd.numpy().astype(float)
        depth = np.zeros(len(q)) if self.table is None else self.table - q[:, 2].astype(float)
        self.records[self.name].append(
            {
                "moved_clamp_N": held[self.moved].sum(axis=0).tolist(),
                "clamps_N": held.sum(axis=0).tolist(),
                "contact_N": contact.particle_force.astype(float).sum(axis=0).tolist(),
                "inertia_N": ((momentum - self.speed) / self.dt).tolist(),
                "tracking_error_m": float(abs(q - target.astype(q.dtype))[self.fixed].max()),
                "sample_depth_m": float((depth[self.faces] @ SAMPLES).max()),
                "vertex_depth_m": float(depth.max()),
            }
        )
        self.speed = momentum


def run(scene, steps=None):
    """Advance ``steps`` steps (all by default); return the error that ended the run."""
    for _ in range(min(steps or scene.total_steps, scene.total_steps)):
        try:
            scene.step()
        except RuntimeError as failure:
            return str(failure)
    return None


def stretched_force(part, solver, **options):
    """The force [N] on the clamp of the strip of ``part`` when it starts stretched and at rest, on the same mesh."""
    sheet = {**part["sheet"], "kind": "tension", "air_drag_kg_m3": (0.0, 0.0)}
    sheet |= {"membrane_damping_s": 0.0, "bending_damping_s": 0.0}
    strain = part["move_m"][0] / sheet["length_m"]
    scene = ClampedScene([(sheet, sheet, strain)], cells=(sheet["cells"], 1), gravity=0.0, solver=solver, **options)
    crossing = sheet["length_m"] * np.sqrt(sheet["surface_density_kg_m2"] / sheet["membrane_N_m"][3])
    return float(scene.pull(PULL_STEP * crossing)[0])


def values(scene):
    """The numbers the gates are about; a part that did not end leaves out its values, which fails their gates."""
    recipe = scene.recipe
    result = {"hard_failures": scene.counts["HARD_FAILURE"], "stopped_steps": scene.counts["STOPPED_ACCEPTED"]}
    done = {
        k: {name: np.array([row[name] for row in scene.records[k]]) for name in scene.records[k][0]}
        for k, part in recipe["parts"].items()
        if len(scene.records.get(k, ())) == scene._steps(part)
    }
    if done:
        result["tracking_error_m"] = float(max(part["tracking_error_m"].max() for part in done.values()))
    if "stretch" in done:
        part, sheet = recipe["parts"]["stretch"], recipe["parts"]["stretch"]["sheet"]
        size = {"length": sheet["length_m"], "width": sheet["width_m"]}
        strain, angle = part["move_m"][0] / size["length"], np.radians(sheet["angle_deg"])
        exact = float(clamped_pull(sheet["membrane_N_m"], angle, strain, **size)[0])
        pull = done["stretch"]["moved_clamp_N"][-1]
        result |= {"exact_pull_N": exact, "pull_N": float(pull[0]), "pull_error": float(abs(pull[0] / exact - 1))}
        result["pull_balance"] = float(np.linalg.norm(done["stretch"]["clamps_N"][-1]) / exact)
        try:
            result["stretched_N"] = stretched_force(part, recipe["solver"], **scene.options)
            result["start_difference"] = float(abs(pull[0] / result["stretched_N"] - 1))
        except (RuntimeError, StepFailed) as failure:
            result["stretched_error"] = str(failure)
    if "lift" in done:
        part, rows, down = recipe["parts"]["lift"], done["lift"], np.array([0, 0, scene.weight])
        rest = rows["clamps_N"] + rows["contact_N"] - down - rows["inertia_N"]
        result["momentum_error"] = float(np.linalg.norm(rest, axis=1).max() / scene.weight)
        hang = rows["clamps_N"][-part["hang_steps"] :].mean(axis=0) - down
        result["hang_error"] = float(np.linalg.norm(hang) / scene.weight)
        result["penetration_m"] = float(max(rows["sample_depth_m"].max(), 0))
        cell = part["sheet"]["width_m"] / part["sheet"]["cells"]
        result["edge_depth_m"] = float(max(rows["vertex_depth_m"].max(), 0))
        result["edge_depth_cells"] = result["edge_depth_m"] / cell
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--clamps", choices=("moving", "still"), default="moving")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--use-cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    identity, content = run_identity(newton.__file__, args.recipe), args.recipe.read_bytes()
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = {k: getattr(args, k) for k in ACCEPTANCE}
    scene = ClothClampScene(json.loads(content), **configuration)
    error = run(scene)
    measured = values(scene)
    (args.output / "rows.json").write_text(
        json.dumps({"recipe": scene.recipe, **scene.records, "values": measured}, indent=1) + "\n"
    )
    np.savez_compressed(args.output / "states.npz", **scene.states)
    configuration["device"] = str(scene.model.device)
    end = end_identity(newton.__file__, args.recipe)
    frozen = {"frozen": RECIPE, "required": GATES, "acceptance": ACCEPTANCE}
    return report(
        args.output,
        "cloth-clamp/1",
        content,
        scene,
        measured,
        error,
        identity,
        configuration,
        identity_end=end,
        **frozen,
    )


if __name__ == "__main__":
    raise SystemExit(main())
