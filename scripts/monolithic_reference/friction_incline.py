# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one P9f E2 case (per-pair friction of groups on one static incline) and record every step.

    python -m scripts.monolithic_reference.friction_incline \\
        --recipe scripts/monolithic_reference/fixtures/friction_e2_incline_v2.json \\
        --method scripts/monolithic_reference/fixtures/friction_method_frozen_v1.json \\
        --case material --output <new directory>

The scene (``friction_incline_scene``) places the case's groups on their own lanes of a static incline; in
``material`` mode every touching pair takes its group's coefficient through ``contact_friction`` overrides (a tet
group through its tet body's key ``("tet", i)``), in ``global`` mode every pair the recipe's ``global_mu``. A
rollback ends the run (the method retries none). Each published time records, one column per group in the case's
order, ``downhill_m`` (an R-R group's box relative to its plate), ``carrier_downhill_m`` (the R-R plate itself, NaN
for the other groups) and ``clearance_m`` (the group's lowest point above the surface it rests on), and the poses
``body_q`` and ``particle_q`` for rendering (``render_friction``; the summary's ``drawing`` names the box shapes). The summary
lists every override pair with the number of contact samples it reaches and the coefficients they resolved to.
``friction_criteria`` judges the record offline.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp

import newton
from scripts.monolithic_reference.cable_hitch import (
    ENVIRONMENT_PREFIXES,
    SOURCE,
    STATUS_CODE,
    _device_identity,
    _digests,
    _git,
)
from scripts.monolithic_reference.cloth_contact_run import _memory, publication, write_json
from scripts.monolithic_reference.friction_incline_scene import FrictionInclineScene


def load_recipe(path):
    recipe = json.loads(Path(path).read_text())
    if recipe.get("scene") != "E2":
        raise ValueError(f"{path}: not an E2 recipe")
    return recipe


def load_method(path):
    method = json.loads(Path(path).read_text())
    if "E2" not in method.get("scenes", {}):
        raise ValueError(f"{path}: no E2 method section")
    return method["scenes"]["E2"]


class _Stop(Exception):
    """End the rollout with a recorded reason (the record stays, marked FAILED)."""


def pair_coefficients(scene):
    """Per override pair of the scene: its keys, the override's mu, the contact samples it reaches and the
    coefficients they resolved to (min and max)."""
    solver = scene.solver
    samples = solver._contact._batch.all_samples
    sources, targets = samples.sources.numpy(), samples.targets.numpy()
    mu, faces = samples.mu.numpy().astype(np.float64), samples.faces.numpy()
    face_tet = np.asarray(solver._actors.face_tet, dtype=np.int64)
    tet = sources == -1
    body = np.full(len(sources), -1, dtype=np.int64)
    if tet.any():
        body[tet] = face_tet[faces[tet]]
    rows = []
    for override in scene.overrides:
        a, b = override["pair"]
        if isinstance(a, tuple):  # ("tet", i) against a shape
            selected = tet & (body == a[1]) & (targets == b)
        else:
            selected = ((sources == a) & (targets == b)) | ((sources == b) & (targets == a))
        values = mu[selected]
        rows.append(
            {
                "pair": [list(a) if isinstance(a, tuple) else a, b],
                "mu": override["mu"],
                "samples": int(selected.sum()),
                "resolved": [float(values.min()), float(values.max())] if values.size else None,
            }
        )
    return rows


def drawing(scene):
    """What a renderer needs besides the poses: every box shape (body, half extents, its transform in the body) and
    the static incline (transform, half extents)."""
    model = scene.model
    types, bodies = model.shape_type.numpy(), model.shape_body.numpy()
    scales, transforms = model.shape_scale.numpy(), model.shape_transform.numpy()
    boxes, incline = [], None
    for shape in np.flatnonzero(types == int(newton.GeoType.BOX)):
        entry = {"half_extents": scales[shape].tolist(), "transform": transforms[shape].tolist()}
        if bodies[shape] < 0:
            incline = entry
        else:
            boxes.append({"body": int(bodies[shape]), **entry})
    return {"boxes": boxes, "incline": incline}


def rollout(recipe, method, case, *, device, precision, use_cuda_graph, max_time=None):
    """Advance the case to the recipe's end (or ``max_time``); return the per-step arrays and the run summary."""
    scene = FrictionInclineScene(
        recipe, method, case=case, device=device, precision=precision, use_cuda_graph=use_cuda_graph
    )
    solver, state, control = scene.solver, scene.state, scene.control
    end = recipe["end_s"]
    stop_time = end if max_time is None else min(end, max_time)

    def sample():
        return scene.downhill_m(), scene.carrier_downhill_m(), scene.clearance_m()

    downhill, carrier, clearance = sample()
    body_q, particle_q = scene.poses()
    rows = {"t": [0.0], "downhill_m": [downhill], "carrier_downhill_m": [carrier], "clearance_m": [clearance]}
    rows.update(body_q=[body_q], particle_q=[particle_q])
    steps = {k: [] for k in ("h", "status", "newton_iterations", "linear_iterations", "line_search_iterations")}
    steps.update(regularization_retries=[], predictor_fallbacks=[])
    labels, stopped, rollbacks, error = Counter(), [], [], None
    generation = 0
    pairs = pair_coefficients(scene)
    try:
        while rows["t"][-1] < stop_time - 1e-10:
            h = min(scene.dt, stop_time - rows["t"][-1])
            t = rows["t"][-1] + h
            solver.step(state, state, control, dt=h)
            stats = solver.last_stats
            if stats.rolled_back:
                rollbacks.append({"t": rows["t"][-1], "h": h, "reason": stats.status.value})
                raise _Stop(f"rolled back at {t:.6f} s for {stats.status.value}; the method retries no rollback")
            contact = solver.get_contact_forces(state)
            label = publication(stats, contact, previous_generation=generation)
            if label == "HARD_FAILURE":
                raise _Stop(f"invalid publication at {t:.6f} s: {stats.status.value}")
            generation = stats.step_generation
            labels[label] += 1
            if label == "STOPPED_ACCEPTED":
                stopped.append({"index": len(rows["t"]) - 1, "t": t, "reason": stats.status.value})
            downhill, carrier, clearance = sample()
            # carrier is NaN by design for groups without a plate.
            if not (np.isfinite(downhill).all() and np.isfinite(clearance).all()):
                raise _Stop(f"nonfinite state at {t:.6f} s")
            body_q, particle_q = scene.poses()
            for key, value in (
                ("t", t),
                ("downhill_m", downhill),
                ("carrier_downhill_m", carrier),
                ("clearance_m", clearance),
                ("body_q", body_q),
                ("particle_q", particle_q),
            ):
                rows[key].append(value)
            steps["h"].append(h)
            steps["status"].append(STATUS_CODE[label])
            for key in ("nonlinear_iterations", "linear_iterations", "line_search_iterations"):
                steps["newton_iterations" if key == "nonlinear_iterations" else key].append(getattr(stats, key))
            steps["regularization_retries"].append(stats.regularization_retries)
            steps["predictor_fallbacks"].append(stats.predictor_fallbacks)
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
        "groups": [group["name"] for group in scene.groups],
        "pair_coefficients": pairs,
        "drawing": drawing(scene),
    }
    if not pairs:
        summary["pair_coefficients_absent"] = "global mode: every pair takes the recipe's global_mu"
    return arrays, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--case", required=True, help="a case of the recipe, e.g. material or global")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--no-cuda-graph", action="store_true", help="diagnostic runs only")
    parser.add_argument("--max-time", type=float, help="stop here when it is before the end (the run is PARTIAL)")
    parser.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to the tested worktree {SOURCE}")
    recipe, method = load_recipe(args.recipe), load_method(args.method)
    if args.case not in recipe["cases"]:
        raise ValueError(f"Case {args.case!r} is not in the recipe cases {sorted(recipe['cases'])}")
    end = recipe["end_s"]
    use_cuda_graph = not args.no_cuda_graph and str(args.device).startswith("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1,
        "tool": "friction_incline",
        "scene": "E2",
        "case": args.case,
        "command": [sys.executable, "-m", "scripts.monolithic_reference.friction_incline", *argv],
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
        "planned_end_s": end,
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
        status = "COMPLETE" if abs(summary["reached_s"] - end) <= 1e-9 else "PARTIAL"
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
