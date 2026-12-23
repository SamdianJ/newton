# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record a P10d tet stress run: a benchmark case (B) now, the twisting beam (E1) and armadillo (E2) with PR1.

    python -m scripts.monolithic_reference.run_tet_stress B --recipe <json> --case <id> \\
        --precision fp32|fp64 --device <dev> [--graph] [--pcg-mode production|diagnostic] [--timing] \\
        [--max-steps N] --output <new dir>

A B case holds its fixed vertices at the Model positions (a static pose such as a twisted beam end
or displaced armadillo hands) and settles. Frames of the recipe's stride (and every phase end and the
last step) store particle positions and velocities; every attempted step writes one row of Stats
counters to ``steps.jsonl``. ``tet_stress_criteria`` reads this record; the runner judges nothing.

The manifest binds the run: ``feature_verdict.run_identity`` at the start and at the end (source,
tree, code and input hashes), ``git status``, ``dirty.patch``, untracked file hashes, the recipe path
and bytes, the preconditioner and its method file, the asset and its listed hash, and every argument.
``--timing`` adds synchronized wall times of the PCG solves and actor factorizations per step: an
instrumented run for time shares only, never an acceptance or a timing baseline.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton

from . import feature_verdict
from .cloth_contact_run import _memory, _plain, publication, write_json
from .run_tet_contact import step_row
from .tet_stress_criteria import DEFAULT_PRECONDITIONER, frame_steps, parse_preconditioner, phase_windows
from .tet_stress_scenes import BEAM_SIZE, armadillo, incompressible_cube, stiffness_contrast_cube, twisting_beam

SOURCE = Path(__file__).resolve().parents[2]
ASSET_ROOT = SOURCE / "asset/monolithic"
BUILDERS = {
    "twisting_beam": lambda spec, options: twisting_beam(
        spec["cells"], angle=float(spec.get("angle_rad", 0.0)), size=tuple(spec.get("size_m", BEAM_SIZE)), **options
    ),
    "stiffness_contrast_cube": lambda spec, options: stiffness_contrast_cube(
        spec["cells"], ratio=float(spec["ratio"]), **options
    ),
    "incompressible_cube": lambda spec, options: incompressible_cube(
        spec["cells"], poisson=float(spec["poisson"]), **options
    ),
    "armadillo": lambda spec, options: armadillo(
        ASSET_ROOT / spec["mesh_path"], span_factor=float(spec.get("span_factor", 1.0)), **options
    ),
}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=("E1", "E2", "E2-ref", "B"))
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--case", help="B: case id of the recipe")
    parser.add_argument("--cells", type=int, nargs=3, help="E1: beam cells nx ny nz")
    parser.add_argument("--mesh", help="E2: mesh key of the recipe")
    parser.add_argument("--precision", choices=("fp64", "fp32"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true", help="CUDA production graphs (CUDA devices only)")
    parser.add_argument("--pcg-mode", choices=("production", "diagnostic"), default="production")
    parser.add_argument("--preconditioner", help='JSON, e.g. \'{"method": "block_jacobi"}\' (the default)')
    parser.add_argument("--method", type=Path, help="preconditioner method file of a non-default preconditioner")
    parser.add_argument("--target", choices=("recipe", "static"), default="recipe", help="E1/E2 negative control")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--timing", action="store_true", help="synchronized PCG and factorization wall times")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


class StepTimer:
    """Synchronized wall times of the PCG solves and actor factorizations of each step (instrumented)."""

    def __init__(self, device):
        self.device, self.current = device, {}

    def patches(self):
        from newton._src.solvers.monolithic.linear import MonolithicLinearWorkspace  # noqa: PLC0415

        timer = self

        def timed(original, key):
            def wrapper(*args, **kwargs):
                wp.synchronize_device(timer.device)
                start = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    wp.synchronize_device(timer.device)
                    timer.current[f"{key}_seconds"] = timer.current.get(f"{key}_seconds", 0.0) + (
                        time.perf_counter() - start
                    )
                    timer.current[f"{key}_calls"] = timer.current.get(f"{key}_calls", 0) + 1

            return wrapper

        return [
            patch.object(MonolithicLinearWorkspace, "solve_pcg", timed(MonolithicLinearWorkspace.solve_pcg, "pcg")),
            patch.object(
                MonolithicLinearWorkspace,
                "factor_actor_preconditioner",
                timed(MonolithicLinearWorkspace.factor_actor_preconditioner, "factor"),
            ),
        ]

    def take(self):
        row, self.current = self.current, {}
        return row


def _topology(scene, spec):
    """Static arrays the offline judge needs; it recomputes everything else from these."""
    model = scene.model
    materials = model.tet_materials.numpy().astype(float)
    topology = {
        "rest_positions": scene.rest,
        "start_positions": scene.start,
        "tet_indices": scene.tets,
        "tet_mu": materials[:, 0],
        "tet_lambda": materials[:, 1],
        "tet_poses": model.tet_poses.numpy().astype(float),
        "particle_mass": model.particle_mass.numpy().astype(float),
        "fixed": scene.fixed,
        "density": np.asarray([scene.density]),
        # The consistent-mass coefficients rho V / 20 the solver actually uses (the judge's kinetic energy).
        "tet_mass_coefficients": scene.solver._tet.physics.coefficients.numpy().astype(float),
        "gravity": np.asarray(model.gravity.numpy()[0] if hasattr(model.gravity, "numpy") else model.gravity, float),
        "dt": np.asarray([scene.dt]),
    }
    for name in ("root", "tip", "feet", "left", "right", "inclusion"):
        if hasattr(scene, name):
            topology[name] = np.asarray(getattr(scene, name), dtype=bool)
    return topology


def _repository_path(path):
    """``path`` relative to the tested checkout (the judge reads it at the run's commit), else absolute."""
    resolved = Path(path).resolve()
    return str(resolved.relative_to(SOURCE)) if resolved.is_relative_to(SOURCE) else str(resolved)


def _frame(scene, step):
    state = scene.state
    return {"step": np.int64(step), "x": state.particle_q.numpy().copy(), "v": state.particle_qd.numpy().copy()}


def _asset(spec):
    """Path, hash and provenance of a B case's mesh asset (None for generated meshes)."""
    if "mesh_path" not in spec:
        return None, []
    path = ASSET_ROOT / spec["mesh_path"]
    provenance = path.parent / "provenance.json"
    record = {
        "path": spec["mesh_path"],
        "resolved": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "provenance": str(Path(spec["mesh_path"]).parent / "provenance.json"),
        "provenance_sha256": hashlib.sha256(provenance.read_bytes()).hexdigest() if provenance.is_file() else None,
    }
    if spec.get("mesh_sha256") not in (None, record["sha256"]):
        raise ValueError(f"Mesh {path} has sha256 {record['sha256']}, the recipe pins {spec['mesh_sha256']}")
    return record, [path] + ([provenance] if provenance.is_file() else [])


def finite_publication(label, frame):
    """The label of a step whose state is ``frame``: a non-finite particle state is a hard failure, never published.

    Returns (label, error) with error None unless the state demoted the label."""
    if label == "HARD_FAILURE" or (np.isfinite(frame["x"]).all() and np.isfinite(frame["v"]).all()):
        return label, None
    return "HARD_FAILURE", f"Nonfinite particle state after a {label} step"


def resolve_case(recipe, args):
    """The scene builder's specification and the planned steps of this run."""
    if args.scene != "B":
        raise NotImplementedError(
            f"{args.scene} needs the tet moving boundary (P10d PR1); this runner records B cases only"
        )
    if recipe.get("scene") != "B":
        raise ValueError(f"Recipe {args.recipe} is for scene {recipe.get('scene')!r}, not B")
    if args.case not in (recipe.get("cases") or {}):
        raise ValueError(f"Recipe {args.recipe} has no case {args.case!r}; cases: {sorted(recipe.get('cases') or {})}")
    spec = dict(recipe["cases"][args.case])
    if spec.get("builder") not in BUILDERS:
        raise ValueError(f"Case {args.case} names an unknown builder {spec.get('builder')!r}")
    if "mesh" in spec:
        mesh = recipe["meshes"][spec["mesh"]]
        spec.update(mesh_path=mesh["path"], mesh_sha256=mesh["sha256"])
    return spec, int(spec["steps"])


def execute(args):
    """Run one case, keeping every attempt, publication and failure."""
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("Requested steps must be positive")
    if args.graph and not str(args.device).startswith("cuda"):
        raise ValueError("--graph requires a CUDA device")
    if args.target != "recipe" and args.scene == "B":
        raise ValueError("--target static applies to E1 and E2 only")
    preconditioner = parse_preconditioner(args.preconditioner)
    if preconditioner != DEFAULT_PRECONDITIONER:
        # The solver gets the preconditioner option in P10d PR2; never record a run it did not take.
        raise NotImplementedError(f"Preconditioner {preconditioner} needs the P10d PR2 option")
    recipe_bytes = args.recipe.read_bytes()
    recipe = json.loads(recipe_bytes)
    spec, planned = resolve_case(recipe, args)
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to the tested worktree {SOURCE}")
    asset, asset_files = _asset(spec)
    method = None if args.method is None else json.loads(args.method.read_text())
    inputs = [args.recipe.resolve(), *(p.resolve() for p in asset_files)]
    if args.method is not None:
        inputs.append(args.method.resolve())
    identity_start = feature_verdict.run_identity(newton.__file__, *inputs)
    args.output.mkdir(parents=True, exist_ok=False)

    def git(*command):
        return subprocess.check_output(["git", *command], cwd=SOURCE, text=True).strip()

    tracked = [SOURCE / name for name in git("ls-files", "--", "newton", "scripts/monolithic_reference").splitlines()]
    files = sorted({path.resolve() for path in tracked if path.is_file()} | set(inputs))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (args.output / "dirty.patch").write_text(git("diff", "--binary", "HEAD"))
    untracked = [line for line in git("ls-files", "--others", "--exclude-standard").splitlines() if line]
    stride = int(recipe.get("frame_stride", 1))
    manifest = {
        "schema_version": 1,
        "status": "STARTING",
        "source": SOURCE,
        "source_sha": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "arguments": vars(args),
        "recipe": recipe,
        "recipe_path": _repository_path(args.recipe),
        "recipe_status": recipe.get("status"),
        "recipe_sha256": hashlib.sha256(recipe_bytes).hexdigest(),
        "case_spec": spec,
        "preconditioner": preconditioner,
        "method": method,
        "method_path": None if args.method is None else _repository_path(args.method),
        "method_sha256": None if args.method is None else hashlib.sha256(args.method.read_bytes()).hexdigest(),
        "asset": asset,
        "frame_stride": stride,
        "identity_start": identity_start,
        "source_files_sha256": hashes,
        "untracked_files_sha256": {n: hashlib.sha256((SOURCE / n).read_bytes()).hexdigest() for n in untracked},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "warp": wp.__version__,
            "newton": newton.__file__,
        },
        "frames": "particle_q, particle_qd at step 0, every multiple of frame_stride, every phase end, last step",
    }
    write_json(args.output / "manifest.json", manifest)
    solver = recipe.get("solver") or {}
    options = {
        "device": args.device,
        "precision": args.precision,
        "use_cuda_graph": args.graph,
        "pcg_mode": args.pcg_mode,
        "newton_max_iterations": int(solver.get("newton_max_iterations", 50)),
        "linear_max_iterations": int(solver.get("linear_max_iterations", 1000)),
        "material_model": solver.get("material_model", "smith_log_stabilized"),
        "publish_policy": solver.get("publish_policy", "current_iterate"),
    }
    for key in ("dt", "density"):
        if key in spec:
            options[key] = float(spec[key])
    scene, error, stage = None, None, "construction"
    counts = dict.fromkeys(("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE"), 0)
    frames, chunks, stopped, published, attempted = [], [], [], 0, 0
    totals = dict.fromkeys(
        ("linear_iterations", "nonlinear_iterations", "non_positive_curvature", "regularization_retries"), 0
    )
    step_seconds, timings, pending = [], [], None
    rollout_start = rollout_seconds = None
    construction_start = time.perf_counter()
    expected = set(frame_steps(recipe if args.scene != "B" else {}, min(args.max_steps or planned, planned), stride))

    def flush():
        if frames:
            path = args.output / f"frames-{len(chunks):04d}.npz"
            np.savez_compressed(path, **{key: np.stack([f[key] for f in frames]) for key in frames[0]})
            chunks.append(path.name)
            frames.clear()

    with ExitStack() as stack:
        timer = None
        try:
            scene = BUILDERS[spec["builder"]](spec, options)
            if args.timing:
                timer = StepTimer(scene.model.device)
                for item in timer.patches():
                    stack.enter_context(item)
            manifest.update(
                status="RUNNING",
                planned_steps=planned,
                dt_s=scene.dt,
                construction_seconds=time.perf_counter() - construction_start,
                device=str(scene.model.device),
                solver_precision=scene.solver._precision.value,
                solver_material_model=options["material_model"],
                # The solver reports its preconditioner from P10d PR2 on; block Jacobi is the only one before.
                solver_preconditioner=getattr(scene.solver, "preconditioner_config", None),
                particle_count=int(scene.model.particle_count),
                tet_count=int(scene.model.tet_count),
                timing_scope="cold construction and rollout; lazy JIT and graph capture included; step_seconds is "
                "the solver step and device sync"
                + ("; --timing syncs around every PCG solve and factorization" if args.timing else ""),
            )
            write_json(args.output / "manifest.json", manifest)
            np.savez_compressed(args.output / "topology.npz", **_topology(scene, spec))
            np.savez_compressed(args.output / "initial.npz", **_frame(scene, 0))
            stop = min(args.max_steps or planned, planned)
            wp.synchronize_device(scene.model.device)
            rollout_start, stage = time.perf_counter(), "rollout"
            with (args.output / "steps.jsonl").open("w") as stream:
                for request in range(stop):
                    attempted += 1
                    previous = scene.solver.last_stats.step_generation
                    before = scene.steps
                    step_error = None
                    start = time.perf_counter()
                    try:
                        scene.step()
                        wp.synchronize_device(scene.model.device)
                    except Exception as failure:
                        step_error = f"{type(failure).__name__}: {failure}"
                    elapsed = time.perf_counter() - start
                    stats = scene.solver.last_stats
                    row = {
                        "request": request,
                        "step": before + 1,
                        "generation": stats.step_generation,
                        "status": stats.status,
                        "failure_reason": stats.failure_reason,
                        "step_seconds": elapsed,
                    }
                    if timer is not None:
                        row.update(timer.take())
                    if stats.step_generation > previous:
                        row.update(step_row(stats))
                        for key in totals:
                            totals[key] += int(row.get(key) or 0)
                    try:
                        forces = scene.solver.get_contact_forces(scene.state)
                        label = publication(stats, forces, previous_generation=previous)
                    except Exception as failure:
                        label = "HARD_FAILURE"
                        step_error = step_error or f"{type(failure).__name__}: {failure}"
                    frame = _frame(scene, before + 1) if label != "HARD_FAILURE" else None
                    label, nonfinite = finite_publication(label, frame)
                    step_error = step_error or nonfinite
                    counts[label] += 1
                    row["publication_status"] = label
                    if label == "HARD_FAILURE":
                        error = step_error or f"Invalid publication: {stats.status}: {stats.failure_reason}"
                        row["error"] = error
                    else:
                        published += 1
                        step_seconds.append(elapsed)
                        if timer is not None:
                            timings.append(row)
                        if label == "STOPPED_ACCEPTED":
                            stopped.append({"step": before + 1, "reason": stats.failure_reason})
                        if before + 1 in expected:
                            frames.append(frame)
                            pending = None
                        else:
                            pending = frame
                    stream.write(json.dumps(_plain(row), allow_nan=False) + "\n")
                    stream.flush()
                    if len(frames) >= 100:
                        flush()
                    if error:
                        break
            wp.synchronize_device(scene.model.device)
            rollout_seconds = time.perf_counter() - rollout_start
        except Exception as failure:
            error = error or f"{type(failure).__name__}: {failure}"
        finally:
            try:
                if pending is not None and int(pending["step"]) == published:
                    frames.append(pending)  # the last published step always has a frame
                flush()
            except Exception as failure:
                error = error or f"State recording failure: {failure}"
            if rollout_start is not None and rollout_seconds is None:
                rollout_seconds = time.perf_counter() - rollout_start
            if scene is not None:
                try:
                    name = "failed-state.npz" if error else "final-checkpoint.npz"
                    scene.solver.save_checkpoint(scene.state, args.output / name)
                    if error:
                        write_json(args.output / "failure-stats.json", scene.solver.last_stats)
                except Exception as failure:
                    manifest["final_state_error"] = str(failure)
    requested = min(args.max_steps or planned, planned)
    status = "HARD_FAILURE" if error else "COMPLETE" if published == planned else "PARTIAL"
    times = np.asarray(step_seconds)
    linear = [int(r.get("linear_iterations") or 0) for r in timings] if timings else None
    summary = {
        "status": status,
        "error": error,
        "failure_stage": stage if error else None,
        "scene": args.scene,
        "case": args.case,
        "precision": args.precision,
        "device": args.device,
        "use_cuda_graph": args.graph,
        "pcg_mode": args.pcg_mode,
        "preconditioner": preconditioner,
        "attempted_requests": attempted,
        "requested_steps": requested,
        "published_steps": published,
        "planned_steps": planned,
        "publication_counts": counts,
        "stopped_steps": stopped,
        "stopped_fraction": counts["STOPPED_ACCEPTED"] / max(1, published),
        "counters": totals,
        "step_seconds": None
        if not len(times)
        else {"median": float(np.median(times)), "max": float(times.max()), "first": float(times[0])},
        "timing": None
        if not timings
        else {
            "instrumented": True,
            "pcg_share": float(sum(r.get("pcg_seconds", 0.0) for r in timings) / max(1e-30, times.sum())),
            "factor_share": float(sum(r.get("factor_seconds", 0.0) for r in timings) / max(1e-30, times.sum())),
            "pcg_seconds_per_iteration": float(
                sum(r.get("pcg_seconds", 0.0) for r in timings) / max(1, sum(linear or [0]))
            ),
        },
        "construction_seconds": manifest.get("construction_seconds"),
        "rollout_seconds": rollout_seconds,
        "memory": _memory(None if scene is None else scene.model.device),
        "chunks": chunks,
        "phases": [name for name, *_ in phase_windows(recipe)] if args.scene != "B" else ["hold"],
    }
    manifest["source_files_changed_during_run"] = [
        name
        for name, digest in hashes.items()
        if not Path(name).is_file() or hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest
    ]
    manifest["identity_end"] = feature_verdict.end_identity(newton.__file__, *inputs)
    if asset is not None:
        asset["sha256_end"] = hashlib.sha256(Path(asset["resolved"]).read_bytes()).hexdigest()
    manifest["status"] = status
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "summary.json", summary)
    with (args.output / "files.sha256").open("w") as stream:
        for path in sorted(args.output.iterdir()):
            if path.is_file() and path.name != "files.sha256":
                stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    print(json.dumps(_plain({k: summary[k] for k in ("status", "error", "publication_counts", "published_steps")})))
    return 1 if error else 0


def main(argv=None):
    return execute(parse_arguments(argv))


if __name__ == "__main__":
    raise SystemExit(main())
