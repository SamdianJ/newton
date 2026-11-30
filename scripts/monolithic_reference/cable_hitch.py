# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the straight-start, three-turn cable hitch on a rigid mandrel (P9f E1) and record every step.

    python -m scripts.monolithic_reference.cable_hitch \\
        --recipe scripts/monolithic_reference/fixtures/friction_e1_hitch_v1.json \\
        --method scripts/monolithic_reference/fixtures/friction_method_frozen_v1.json \\
        --case lock --output <new directory>

The guide feeds a straight rod through three turns, every guide and grip is
withdrawn, and node zero carries a 12 mN load. A rolled-back attempt for one of
the method's allowed reasons is retried at half the step; any other rollback, a
step below the method's smallest step, an invalid publication or a nonfinite
state ends the run, which is then recorded with its reason as FAILED. Published
steps are CONVERGED or STOPPED_ACCEPTED; STOPPED is never counted as
converged. ``friction_criteria`` judges the record offline.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf

import newton
from scripts.monolithic_reference.cable_hitch_fixture import (
    CORE_RADIUS,
    DT,
    END,
    HALF_LENGTH,
    RADIUS,
    LockingHitch,
    smooth,
)
from scripts.monolithic_reference.cloth_contact_run import _memory, publication, write_json

SOURCE = Path(__file__).resolve().parents[2]
# Variables that can change what Warp or Newton compute or load; the verdict checks them.
ENVIRONMENT_PREFIXES = ("WARP_", "NEWTON_", "CUDA_")
STATUS_CODE = {"CONVERGED": 0, "STOPPED_ACCEPTED": 1}


def _git(*command):
    return subprocess.check_output(["git", *command], cwd=SOURCE, text=True).strip()


def _source_files():
    """Every Python file of the imported ``newton`` package and of these reference scripts."""
    return sorted((SOURCE / "newton").rglob("*.py")) + sorted(Path(__file__).parent.glob("*.py"))


def _digests():
    return {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in _source_files()}


def _device_identity(device):
    """The GPU (name, architecture, driver) or CPU the run computes on."""
    resolved = wp.get_device(device)
    identity = {"device_name": resolved.name, "device_arch": getattr(resolved, "arch", None)}
    if resolved.is_cuda:
        identity["cuda_driver_version"] = list(wp.get_cuda_driver_version())
    return identity


def load_recipe(path):
    """The E1 recipe; its fixture constants must equal the fixture module the run imports."""
    recipe = json.loads(Path(path).read_text())
    if recipe.get("scene") != "E1" or recipe.get("fixture") != "locking_hitch":
        raise ValueError(f"{path}: not an E1 locking_hitch recipe")
    geometry = {"dt_s": DT, "end_s": END, "cable_radius_m": RADIUS, "core_radius_m": CORE_RADIUS}
    geometry["core_half_length_m"] = HALF_LENGTH
    for key, value in geometry.items():
        if recipe["geometry"].get(key) != value:
            raise ValueError(
                f"{path}: geometry.{key} {recipe['geometry'].get(key)!r} differs from the fixture {value!r}"
            )
    return recipe


def load_method(path):
    method = json.loads(Path(path).read_text())
    if "E1" not in method.get("scenes", {}):
        raise ValueError(f"{path}: no E1 method section")
    return method["scenes"]["E1"]


def make_solver(points, device, recipe, method, case, *, precision, use_cuda_graph):
    """Build the mandrel, the rod and the solver from the recipe, the method and one case."""
    mandrel, cable = recipe["mandrel"], recipe["cable"]
    points = points.astype(np.float32).astype(float)
    count = len(points)
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    mesh = newton.Mesh.create_cylinder(CORE_RADIUS, HALF_LENGTH, up_axis=newton.Axis.Z, segments=mandrel["segments"])
    sdf = mandrel["sdf"]
    mesh.build_sdf(
        device=device,
        max_resolution=sdf["max_resolution"],
        margin=sdf["margin_m"],
        narrow_band_range=tuple(sdf["narrow_band_m"]),
        texture_format="float32",
        sign_method="winding",
    )
    builder.add_shape_mesh(-1, mesh=mesh, cfg=builder.ShapeConfig(density=0, margin=0))
    density = cable["linear_density_kg_per_m"]
    mass = np.zeros(count)
    halves = np.linalg.norm(np.diff(points, axis=0), axis=1) * density / 2
    mass[1:] += halves
    mass[:-1] += halves
    for p, m in zip(points, mass, strict=True):
        builder.add_particle(wp.vec3(p), wp.vec3(0), mass=float(m), radius=RADIUS)
    rod = SolverMonolithic.CableInput(
        particle_ids=tuple(range(count)),
        EA=cable["EA_N"],
        bending=np.eye(2) * cable["EI_N_m2"],
        GJ=cable["GJ_N_m2"],
        radius=RADIUS,
        linear_density=density,
        rest_theta=np.zeros(count - 1),
        rest_director=np.tile([0.0, 0.0, 1.0], (count - 1, 1)),
        fixed_theta=np.zeros(count - 1, bool),
    )
    contact = method["cable_contact"]
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        cable_inputs=[rod],
        cable_contact={
            **contact,
            "friction_coefficient": recipe["cases"][case]["cable_friction_coefficient"],
        },
        contact_stiffness=method["shape_contact_stiffness"],
        friction_coefficient=recipe["mandrel"]["friction_coefficient"],
        friction_velocity_scale=method["shape_friction_velocity_scale"],
        smooth_sdf=build_smooth_sdf(model),
        alignment_policy=method["alignment_policy"],
        box_smoothing=method["box_smoothing"],
        alignment_smoothing=method["alignment_smoothing"],
        precision=SolverMonolithic.Precision.FP32 if precision == "fp32" else SolverMonolithic.Precision.FP64,
        mass_mode=method["mass_mode"],
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        use_cuda_graph=use_cuda_graph,
        newton_max_iterations=method["newton_max_iterations"],
        publish_policy=method["publish_policy"],
    )
    return solver, solver.create_state(dt=DT), mass


class _Stop(Exception):
    """End the rollout with a recorded reason (the record stays, marked FAILED)."""


def rollout(recipe, method, case, *, device, precision, use_cuda_graph, max_time=None, on_step=None):
    """Advance the hitch to END (or ``max_time``); return the per-step arrays and the run summary."""
    fixture = LockingHitch()
    solver, state, mass = make_solver(
        fixture.initial_points, device, recipe, method, case, precision=precision, use_cuda_graph=use_cuda_graph
    )
    control = solver.create_control()
    policy, guide, load_spec = method["dt_policy"], recipe["guide"], recipe["load"]
    stop_time = END if max_time is None else min(END, max_time)
    q, v = state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()
    rows = {"t": [0.0], "positions": [q], "grips": [np.zeros_like(q, dtype=np.float64)]}
    rows.update(loads=[np.zeros(3)], contact_y=[0.0])
    steps = {k: [] for k in ("h", "status", "newton_iterations", "linear_iterations", "line_search_iterations")}
    steps.update(regularization_retries=[], predictor_fallbacks=[])
    labels, stopped, rollbacks, error = Counter(), [], [], None
    generation, h = 0, DT
    damping = guide["damping_ratio"] * np.sqrt(guide["stiffness_per_s2"] * mass)[:, None]
    k_guide, drag = guide["stiffness_per_s2"], method["drag_per_s"]
    force = np.asarray(load_spec["force_N"], dtype=np.float64)
    previous_target, _ = fixture.targets(0.0)
    try:
        while rows["t"][-1] < stop_time - 1e-10:
            h = min(h, stop_time - rows["t"][-1])
            t = rows["t"][-1] + h
            target, strength = fixture.targets(t)
            gain = 1.0 / (1.0 + (damping * h + k_guide * h * h) / mass[:, None])
            target_v = (target - previous_target) / h
            grip = strength[:, None] * gain * (k_guide * (target - q) + damping * (target_v - v))
            load = force * smooth((t - load_spec["start_s"]) / load_spec["ramp_s"])
            forces = -mass[:, None] * drag * v + grip
            forces[load_spec["node"]] += load
            state.particle_f.assign(forces)
            solver.step(state, state, control, dt=h)
            stats = solver.last_stats
            if stats.rolled_back:
                reason = stats.status.value
                rollbacks.append({"t": rows["t"][-1], "h": h, "reason": reason})
                if reason not in policy["rollback_reasons"]:
                    raise _Stop(f"rolled back at {t:.6f} s for {reason}, which the method does not retry")
                # The fork's rule: retry while the failed step is above the minimum (h <= DT/16 stops).
                if h <= DT * policy["min_dt_fraction"]:
                    raise _Stop(
                        f"rolled back at {t:.6f} s ({reason}) at step {h:.3e} s, at or below the method minimum"
                    )
                h *= policy["rollback_factor"]
                continue
            contact = solver.get_contact_forces(state)
            label = publication(stats, contact, previous_generation=generation)
            if label == "HARD_FAILURE":
                raise _Stop(f"invalid publication at {t:.6f} s: {stats.status.value}")
            generation = stats.step_generation
            labels[label] += 1
            if label == "STOPPED_ACCEPTED":
                stopped.append({"index": len(rows["t"]) - 1, "t": t, "reason": stats.status.value})
            q, v = state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()
            reaction = contact.particle_force.sum(axis=0, dtype=np.float64)
            if not all(np.isfinite(value).all() for value in (q, v, grip, reaction)):
                raise _Stop(f"nonfinite state or force at {t:.6f} s")
            for key, value in (
                ("t", t),
                ("positions", q),
                ("grips", grip),
                ("loads", load),
                ("contact_y", reaction[1]),
            ):
                rows[key].append(value)
            steps["h"].append(h)
            steps["status"].append(STATUS_CODE[label])
            for key in ("nonlinear_iterations", "linear_iterations", "line_search_iterations"):
                steps["newton_iterations" if key == "nonlinear_iterations" else key].append(getattr(stats, key))
            steps["regularization_retries"].append(stats.regularization_retries)
            steps["predictor_fallbacks"].append(stats.predictor_fallbacks)
            if on_step is not None:
                on_step(t)
            previous_target = target
            h = min(DT, policy["growth_factor"] * h)
    except _Stop as reason:
        error = str(reason)
    except Exception as failure:  # The solver raised mid-rollout: keep the published steps and the reason.
        error = f"{type(failure).__name__} after {rows['t'][-1]:.6f} s: {failure}"
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    arrays.update({k: np.asarray(v) for k, v in steps.items()})
    summary = {
        "counts": {"CONVERGED": labels["CONVERGED"], "STOPPED_ACCEPTED": labels["STOPPED_ACCEPTED"]},
        "stopped_steps": stopped,
        "rollbacks": rollbacks,
        "error": error,
        "reached_s": float(rows["t"][-1]),
        "memory": _memory(solver.model.device),
    }
    return arrays, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--case", required=True, help="a case of the recipe, e.g. lock or control")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--no-cuda-graph", action="store_true", help="diagnostic runs only")
    parser.add_argument("--max-time", type=float, help="stop early (the run is PARTIAL, never COMPLETE)")
    parser.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to the tested worktree {SOURCE}")
    recipe, method = load_recipe(args.recipe), load_method(args.method)
    if args.case not in recipe["cases"]:
        raise ValueError(f"Case {args.case!r} is not in the recipe cases {sorted(recipe['cases'])}")
    use_cuda_graph = not args.no_cuda_graph and str(args.device).startswith("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1,
        "tool": "cable_hitch",
        "scene": "E1",
        "case": args.case,
        "command": [sys.executable, "-m", "scripts.monolithic_reference.cable_hitch", *argv],
        "status": "RUNNING",
        "source_root": str(SOURCE),
        "source_sha": _git("rev-parse", "HEAD"),
        "git_status": _git("status", "--porcelain"),
        "source_files_sha256": _digests(),
        "recipe": str(args.recipe.resolve().relative_to(SOURCE)),
        "recipe_sha256": hashlib.sha256(args.recipe.read_bytes()).hexdigest(),
        "method": str(args.method.resolve().relative_to(SOURCE)),
        "method_sha256": hashlib.sha256(args.method.read_bytes()).hexdigest(),
        "configuration": {
            "precision": args.precision,
            "device": args.device,
            "use_cuda_graph": use_cuda_graph,
            "pcg_mode": "production",
            "publish_policy": method["publish_policy"],
            "max_time_s": args.max_time,
            "mounts": [],
        },
        "planned_end_s": END,
        "environment_variables": {
            k: v for k, v in sorted(os.environ.items()) if k.startswith(ENVIRONMENT_PREFIXES) or k == "PYTHONPATH"
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "warp": wp.__version__,
            "warp_path": wp.__file__,
            "newton": newton.__file__,
            "scipy": importlib.metadata.version("scipy"),
            **_device_identity(args.device),
        },
    }
    write_json(args.output / "manifest.json", manifest)
    start = time.perf_counter()
    try:
        arrays, summary = rollout(
            recipe,
            method,
            args.case,
            device=args.device,
            precision=args.precision,
            use_cuda_graph=use_cuda_graph,
            max_time=args.max_time,
        )
    except Exception as failure:  # Construction or the solver raised: keep a record with the reason.
        arrays, summary = None, {"error": f"{type(failure).__name__}: {failure}"}
    if arrays is not None:
        np.savez_compressed(args.output / "steps.npz", **arrays)
    end_digests = _digests()
    start_digests = manifest["source_files_sha256"]
    changed = sorted(k for k in set(start_digests) | set(end_digests) if start_digests.get(k) != end_digests.get(k))
    if summary.get("error"):
        status = "FAILED"
    else:
        status = "COMPLETE" if abs(summary["reached_s"] - END) <= 1e-9 else "PARTIAL"
    manifest.update(
        summary,
        status=status,
        records="steps.npz" if arrays is not None else None,
        source_sha_end=_git("rev-parse", "HEAD"),
        git_status_end=_git("status", "--porcelain"),
        source_files_changed_during_run=changed,
        total_seconds=time.perf_counter() - start,
    )
    write_json(args.output / "manifest.json", manifest)
    print(
        {"status": status, "counts": summary.get("counts"), "error": summary.get("error"), "output": str(args.output)}
    )
    return {"COMPLETE": 0, "PARTIAL": 2}.get(status, 1)


if __name__ == "__main__":
    raise SystemExit(main())
