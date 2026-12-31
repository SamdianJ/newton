# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pull strips of a woven sheet in three directions and compare the strains with the exact homogeneous solution (P13).

    python -m scripts.monolithic_reference.run_cloth_strips --recipe fixtures/cloth_strips_v1.json \\
        --device cuda:0 --precision fp32 --use-cuda-graph --output NEW_DIR

The strips are cut at the recipe's angles from the warp and lie side by side in one solver. Each is free but for its
middle vertex, and both ends carry a uniform tension along its length that rises in ``levels`` steps, each held for
``steps_per_level`` time steps. Such a strip deforms homogeneously at any strain: ``cloth_oracle.orthotropic_pull``
gives its stretches and shear from the four stiffnesses. (Clamped ends would hinder the contraction and bend the 45
degree strip in its plane, which has no closed solution.)

``strain_error`` is the largest relative error of the Green strain, over the strips and the ends of the levels: the
norm of the difference between the strain of the fitted homogeneous deformation and the exact one, plus the part of the
displacement no homogeneous deformation has. ``--material isotropic`` gives the sheet the warp stiffness in every
direction: the negative control, which must fail it.

Writes ``rows.json`` (one entry per level and strip), and ``criteria.json`` with the gates of the recipe, the verdict
and the identity that ``feature_verdict cloth-strips`` reads. The verdict is FAIL when a gate fails, has no value or is
missing from the recipe; else PASS for the acceptance run (``ACCEPTANCE``) of a clean checkout with its committed
recipe and DIAGNOSTIC for any other, with what differs in ``deviations``. Exit 0 on PASS, 1 otherwise.
"""

import argparse
import json
import operator
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

from .cloth_contact_run import environment, publication
from .cloth_oracle import orthotropic_pull
from .feature_verdict import end_identity, run_identity

COMPARE = {"le": operator.le, "ge": operator.ge}
COUNTS = ("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE")
RECIPE = Path(__file__).with_name("fixtures") / "cloth_strips_v1.json"
GATES = ("strain_error", "hard_failures", "stopped_steps")
#: The only configuration that can pass; the isotropic material is the negative control.
ACCEPTANCE = {"material": "woven", "device": "cuda:0", "precision": "fp32", "use_cuda_graph": True}


def strip_mesh(length, width, across):
    """Rest points [m] about the middle vertex and triangles, in square cells with alternating diagonals."""
    along = round(across * length / width)
    if across < 2 or across % 2 or along % 2 or not np.isclose(along, across * length / width):
        raise ValueError(f"Require an even number of square cells both ways, got {across} across {width} x {length} m")
    points = [
        (x, y) for y in np.linspace(-width, width, across + 1) / 2 for x in np.linspace(-length, length, along + 1) / 2
    ]
    faces = []
    for j in range(across):
        for i in range(along):
            a = j * (along + 1) + i
            b, c, d = a + 1, a + along + 2, a + along + 1
            faces += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return np.array(points), np.array(faces)


class ClothStripsScene:
    """The strips of a recipe, their end loads and the exact strains they are compared with."""

    def __init__(self, recipe, *, material="woven", device="cpu", precision="fp64", use_cuda_graph=False):
        if recipe.get("units") != "SI" or len(recipe["angles_deg"]) != len(recipe["peak_tension_N_m"]):
            raise ValueError("Require an SI recipe with one peak tension per angle")
        self.recipe, self.dt = recipe, float(recipe["dt_s"])
        self.total_steps = recipe["levels"] * recipe["steps_per_level"]
        self.steps, self.counts = 0, dict.fromkeys(COUNTS, 0)
        length, width, across = (recipe["strip"][k] for k in ("length_m", "width_m", "cells_across"))
        self.points, faces = strip_mesh(length, width, across)
        self.angles, sheet = np.radians(recipe["angles_deg"]), recipe["material"]
        self.membrane = tuple(sheet["membrane_N_m"])
        given = self.membrane
        if material == "isotropic":
            c11, _, c12, _ = given
            given = (c11, c11, c12, (c11 - c12) / 2)
        elif material != "woven":
            raise ValueError(f"Unknown material {material!r}")
        mass = np.zeros(len(self.points))
        np.add.at(mass, faces.ravel(), sheet["surface_density_kg_m2"] * length * width / len(faces) / 3)
        mass[len(mass) // 2] = 0.0
        # A uniform tension on the ends, as forces on their vertices per unit of tension.
        side = np.isclose(self.points[:, 0], length / 2) * 1.0 - np.isclose(self.points[:, 0], -length / 2)
        edge = np.isclose(np.abs(self.points[:, 1]), width / 2)
        self.ends = side * np.where(edge, 0.5, 1.0) * width / across
        builder, inputs = newton.ModelBuilder(gravity=(0, 0, 0)), []
        for index, angle in enumerate(self.angles):
            first, triangle = builder.particle_count, builder.tri_count
            for (x, y), value in zip(self.points, mass, strict=True):
                builder.add_particle(wp.vec3(x, y + 1.5 * width * index, 0.0), wp.vec3(), float(value))
            for face in faces:
                builder.add_triangle(
                    *(int(first + n) for n in face), tri_ke=0, tri_ka=0, tri_kd=0, tri_drag=0, tri_lift=0
                )
            inputs.append(
                SolverMonolithic.ClothInput(
                    triangle_ids=tuple(range(triangle, triangle + len(faces))),
                    membrane_stiffness=given,
                    bending=tuple(sheet["bending_N_m"]),
                    warp=(np.cos(angle), -np.sin(angle), 0.0),
                    thickness=sheet["thickness_m"],
                    surface_density=sheet["surface_density_kg_m2"],
                )
            )
        self.solver = SolverMonolithic(
            builder.finalize(device=device),
            cloth_inputs=inputs,
            precision=precision,
            pcg_mode="production",
            use_cuda_graph=use_cuda_graph,
            **recipe["solver"],
        )
        self.state, self.control = self.solver.create_state(dt=self.dt), self.solver.create_control()
        self.rest = self.state.particle_q.numpy().astype(float)

    @property
    def tensions(self):
        """The tension of each strip in the coming step [N/m]."""
        level = min(self.steps // self.recipe["steps_per_level"], self.recipe["levels"] - 1) + 1
        return np.asarray(self.recipe["peak_tension_N_m"]) * level / self.recipe["levels"]

    def step(self):
        """One step; a hard failure raises."""
        forces = np.zeros_like(self.rest)
        forces[:, 0] = np.outer(self.tensions, self.ends).ravel()
        self.state.particle_f.assign(forces.astype(np.float32))
        previous = self.solver.last_stats.step_generation
        self.solver.step(self.state, self.state, self.control, dt=self.dt)
        stats = self.solver.last_stats
        label = publication(stats, self.solver.get_contact_forces(self.state), previous_generation=previous)
        self.counts[label] += 1
        if label == "HARD_FAILURE":
            raise RuntimeError(f"step {self.steps}: {stats.status}: {stats.failure_reason}")
        self.steps += 1

    def measure(self, tensions):
        """Per strip: the fitted and the exact strain and their relative difference."""
        rows = []
        moved = (self.state.particle_q.numpy().astype(float) - self.rest).reshape(len(self.angles), -1, 3)
        basis = np.c_[self.points, np.ones(len(self.points))]
        for angle, tension, displacement in zip(self.angles, tensions, moved, strict=True):
            fit = np.linalg.lstsq(basis, displacement, rcond=None)[0]
            gradient = np.eye(3)[:2] + fit[:2]
            a, b, s = orthotropic_pull(self.membrane, angle, tension)
            exact = np.array([[a, 0.0, 0.0], [s, b, 0.0]])
            strain, expected = ((g @ g.T - np.eye(2)) / 2 for g in (gradient, exact))
            size = np.linalg.norm(expected)
            # The largest displacement off the fit, as a strain over the half length of the strip.
            uneven = np.linalg.norm(displacement - basis @ fit, axis=1).max() / self.points[:, 0].max()
            rows.append(
                {
                    "angle_deg": float(np.degrees(angle)),
                    "tension_N_m": float(tension),
                    "strain": strain[[0, 1, 0], [0, 1, 1]].tolist(),
                    "exact_strain": expected[[0, 1, 0], [0, 1, 1]].tolist(),
                    "uneven": float(uneven / size),
                    "error": float(np.linalg.norm(strain - expected) / size + uneven / size),
                }
            )
        return rows


def run(scene, steps=None):
    """Advance ``steps`` steps (all by default); return the rows at the end of each level and the error that ended it."""
    rows, error = [], None
    for _ in range(min(steps or scene.total_steps, scene.total_steps)):
        tensions = scene.tensions
        try:
            scene.step()
        except RuntimeError as failure:
            error = str(failure)
            break
        if scene.steps % scene.recipe["steps_per_level"] == 0:
            rows += [{"step": scene.steps, **row} for row in scene.measure(tensions)]
    return rows, error


def values(scene, rows):
    """The numbers the gates are about; no level completed leaves no strain error, which fails its gate."""
    result = {"hard_failures": scene.counts["HARD_FAILURE"], "stopped_steps": scene.counts["STOPPED_ACCEPTED"]}
    if rows:
        result["strain_error"] = max(row["error"] for row in rows)
    return result


def judge(
    measured,
    gates,
    *,
    complete,
    configuration,
    recipe,
    identity,
    identity_end,
    frozen=RECIPE,
    required=GATES,
    acceptance=ACCEPTANCE,
):
    """The verdict of a run, its gates and what keeps it from being an acceptance run.

    ``frozen``, ``required`` and ``acceptance`` are the committed recipe, the gates it must have and the configuration
    that can pass; ``run_cloth_swing`` gives its own.
    """
    results = {}
    for name in sorted({*required, *gates}):
        value, gate = measured.get(name), gates.get(name)
        passed = gate is not None and value is not None and np.isfinite(value)
        passed = passed and COMPARE[gate["op"]](value, gate["limit"])
        results[name] = {"pass": bool(passed), "value": value, "limit": None if gate is None else gate["limit"]}
    deviations = [f"{k} {configuration[k]!r}, not {v!r}" for k, v in acceptance.items() if configuration[k] != v]
    if recipe != frozen.read_bytes():
        deviations.append(f"not the recipe {frozen.name}")
    if identity.get("clean") is not True:
        deviations.append("a checkout with uncommitted changes")
    if identity_end != identity:
        # A source or recipe that changed during the run leaves no physical verdict.
        verdict = "SOURCE_CHANGED"
    elif not complete or not all(gate["pass"] for gate in results.values()):
        verdict = "FAIL"
    else:
        verdict = "DIAGNOSTIC" if deviations else "PASS"
    return verdict, results, deviations


def report(output, schema, content, scene, measured, error, identity, configuration, **frozen):
    """Judge a finished run of ``scene`` (its steps and counts), write ``criteria.json`` and return the exit code."""
    complete = scene.steps == scene.total_steps
    verdict, gates, deviations = judge(
        measured,
        json.loads(content)["gates"],
        complete=complete,
        configuration=configuration,
        recipe=content,
        identity=identity,
        **frozen,
    )
    criteria = {
        "schema": schema,
        "verdict": verdict,
        "deviations": deviations,
        "run_status": "COMPLETE" if complete else "HARD_FAILURE",
        "error": error,
        "gates": gates,
        "publication_counts": scene.counts,
        **configuration,
        "source_sha": identity["source_sha"],
        "identity": identity,
        "identity_end": frozen["identity_end"],
        "environment": environment(configuration["device"]),
        "negative_control": "not part of this verdict: cloth_run_control binds the run to its control",
    }
    (output / "criteria.json").write_text(json.dumps(criteria, indent=1, default=str) + "\n")
    print(json.dumps({k: criteria[k] for k in ("verdict", "deviations", "gates", "error", "negative_control")}))
    return 0 if verdict == "PASS" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--material", choices=("woven", "isotropic"), default="woven")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--use-cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    identity, content = run_identity(newton.__file__, args.recipe), args.recipe.read_bytes()
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = {k: getattr(args, k) for k in ACCEPTANCE}
    scene = ClothStripsScene(json.loads(content), **configuration)
    rows, error = run(scene)
    (args.output / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    configuration["device"] = str(scene.solver.model.device)
    end = end_identity(newton.__file__, args.recipe)
    measured = values(scene, rows)
    return report(
        args.output, "cloth-strips/2", content, scene, measured, error, identity, configuration, identity_end=end
    )


if __name__ == "__main__":
    raise SystemExit(main())
