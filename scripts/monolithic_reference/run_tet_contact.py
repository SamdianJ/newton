# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record a P9e multi-tet contact scene (E1-E3) or a single-body baseline with compact per-frame data.

    python -m scripts.monolithic_reference.run_tet_contact <E1|E2|E3|single-cube|single-ball> \\
        --recipe <json> [--method <json>] [--tet-contact off|method] --precision fp32|fp64 \\
        --device <dev> [--graph] [--max-steps N] [--preconditioner <json>] [--object <asset>] --output <new dir>

Every published frame stores particle positions, velocities and the published contact
particle force (plus body poses and plate targets when the scene has plates, and the
tet-contact force field once the solver publishes it); every attempted step writes one
row of Stats counters to ``steps.jsonl``. Only the final state is checkpointed. Runs are
observations: ``tet_contact_criteria`` decides gates.

The receipt follows the P9c cable runner: source SHA, ``dirty.patch``, input and source
hashes, CONVERGED / STOPPED_ACCEPTED / HARD_FAILURE counts and every Stopped step with its
reason. ``--tet-contact method`` fails before construction on a checkout whose
SolverMonolithic has no ``tet_contact`` parameter. With ``--tet-contact off`` a method
file may still be given; it then only supplies eps and padding to the offline judge and
is recorded as unused by the solver. ``--preconditioner`` passes the solver's ``preconditioner`` option (P10d);
the manifest records the option and the solver's report, and the judge treats a run of another method than block
Jacobi as outside the acceptance configuration.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.preconditioner_api import parse_preconditioner as solver_preconditioner

from .cloth_contact_run import _memory, _plain, publication, write_json
from .tet_contact_scenes import (
    DENSITY,
    SCENES,
    TetContactScene,
    load_method,
    phase_at,
    scene_bodies,
    tet_contact_supported,
    total_steps,
    validate_recipe,
)
from .tet_stress_criteria import DEFAULT_PRECONDITIONER, parse_preconditioner

STAT_FIELDS = (
    "nonlinear_iterations",
    "linear_iterations",
    "linear_scheduled_slots",
    "line_search_iterations",
    "regularization_retries",
    "matrix_assembly_count",
    "factor_setup_count",
    "factor_failure_count",
    "triplet_count",
    "triplet_capacity",
    "active_sample_count",
    "min_det_f",
    "max_penetration",
    # S-003: 1 when the step restarted from its start x_n (domain or shape-contact geometry at the prediction).
    "predictor_fallbacks",
)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--method", type=Path, help="method file (tet_contact_method_*.json)")
    parser.add_argument("--tet-contact", choices=("off", "method"), default="off")
    parser.add_argument("--precision", choices=("fp64", "fp32"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true", help="CUDA production graphs (CUDA devices only)")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--preconditioner",
        help='method name or JSON, e.g. \'{"method": "block_jacobi"}\' (the default); others are diagnostic',
    )
    parser.add_argument("--object", help="asset of a single-cube/single-ball scene (default: recipe default_object)")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _graph_totals(variational):
    """Cumulative CUDA graph captures and replays of every segment cache the Stats report."""
    totals = {"graph_captures": 0, "graph_replays": 0}

    def visit(value):
        if isinstance(value, dict) or hasattr(value, "items"):
            segments = value.get("segments")
            if isinstance(segments, dict) or hasattr(segments, "items"):
                for entry in segments.values():
                    totals["graph_captures"] += int(entry.get("captures", 0))
                    totals["graph_replays"] += int(entry.get("replays", 0))
            for key, entry in value.items():
                if key != "segments":
                    visit(entry)

    visit(dict((variational or {}).items()))
    return totals


def step_row(stats):
    """Counters of one fresh Stats record (JSON-ready)."""
    v = stats.variational or {}
    row = {name: getattr(stats, name) for name in STAT_FIELDS}
    attempts = v.get("linear_direction_attempts") or []
    statuses = [a.get("status") for a in attempts]
    row["linear_direction_attempts"] = len(attempts)
    # Both map to Status.LINEAR_NON_POSITIVE_CURVATURE; they are counted separately (P9c-PCG-01).
    row["non_positive_curvature"] = statuses.count("NON_POSITIVE_CURVATURE")
    row["near_zero_curvature"] = statuses.count("NEAR_ZERO_CURVATURE")
    row["linear_failures"] = {
        name: statuses.count(name) for name in sorted({s for s in statuses if s not in (None, "SUCCESS")})
    }
    row["accepted_trials"] = v.get("accepted_count")
    row["contact_keys"] = v.get("contact_keys")
    spatial = v.get("contact_spatial")
    if spatial is not None:
        row["contact_candidates"] = spatial.get("candidates")
        row["contact_capacity_dropped"] = spatial.get("capacity_dropped")
    row.update(_graph_totals(v))
    stopped = v.get("stopped_candidate")
    if stopped is not None:
        row["stopped_final_ratios"] = stopped.get("final_ratios")
    fallback = v.get("predictor_fallback")
    if fallback is not None:
        row["predictor_fallback"] = {"trigger": fallback.get("trigger"), "reason": fallback.get("reason")}
    return row


def _topology(scene):
    """Static arrays the offline judge needs; everything else it recomputes from these."""
    model, info, recipe = scene.model, scene.info, scene.recipe
    materials = model.tet_materials.numpy().astype(float)
    ground = recipe["ground"]
    walls = info["walls"]
    plates = info["plates"]
    topology = {
        "particle_ranges": np.asarray(info["particle_ranges"], dtype=np.int64),
        "tet_ranges": np.asarray(info["tet_ranges"], dtype=np.int64),
        "rest_positions": model.particle_q.numpy().astype(float),
        "tet_indices": model.tet_indices.numpy().astype(np.int64),
        "tet_mu": materials[:, 0],
        "tet_lambda": materials[:, 1],
        "particle_mass": model.particle_mass.numpy().astype(float),
        "density": np.asarray([DENSITY]),
        "gravity": np.asarray(scene.gravity, dtype=float),
        "dt": np.asarray([scene.dt]),
        "ground_height": np.asarray([np.nan if ground is None else float(ground["height_m"])]),
        "particle_radius": np.asarray([float(recipe["particle_radius_m"])]),
        "shape_margin": np.asarray([float(recipe["shape_margin_m"])]),
        "wall_centers": np.asarray([w["center_m"] for w in walls], dtype=float).reshape(-1, 3),
        "wall_half_extents": np.asarray([w["half_extents_m"] for w in walls], dtype=float).reshape(-1, 3),
    }
    if plates is not None:
        topology["plate_bodies"] = np.asarray(plates["bodies"], dtype=np.int64)
        topology["plate_half_extents"] = np.asarray(recipe["plates"]["half_extents_m"], dtype=float)
    return topology


def _frame(scene, forces, step):
    state = scene.state
    frame = {
        "step": np.int64(step),
        "x": state.particle_q.numpy().copy(),
        "v": state.particle_qd.numpy().copy(),
        "contact_particle_force": forces.particle_force.copy(),
    }
    if scene.model.body_count:
        frame["body_q"] = state.body_q.numpy().copy()
        frame["body_qd"] = state.body_qd.numpy().copy()
        frame["joint_target_q"] = scene.control.joint_target_q.numpy().copy()
    history = state._monolithic_coupled
    split = getattr(history, "tet_contact_particle_force", None)
    if split is not None:
        frame["tet_contact_particle_force"] = split.numpy().copy()
    return frame


def execute(args):
    """Run one recipe scene, keeping every attempt, publication and failure."""
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("Requested steps must be positive")
    if args.graph and not str(args.device).startswith("cuda"):
        raise ValueError("--graph requires a CUDA device")
    recipe = json.loads(args.recipe.read_text())
    validate_recipe(recipe)
    scene_bodies(recipe, args.scene, args.object)  # Reject a scene/recipe/object mismatch before any output.
    method = load_method(args.method) if args.method is not None else None
    # The solver's normalized option; the judge treats any other than block Jacobi as outside acceptance.
    preconditioner = solver_preconditioner(parse_preconditioner(args.preconditioner)).as_dict()
    if args.tet_contact == "method":
        if method is None:
            raise ValueError("--tet-contact method needs --method <file>")
        if not tet_contact_supported():
            raise NotImplementedError(
                "--tet-contact method: tet-tet contact is not implemented in this checkout "
                "(SolverMonolithic has no tet_contact parameter; planned for P9e PR3a)"
            )
    source = Path(__file__).resolve().parents[2]
    if Path(newton.__file__).resolve() != source / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to the tested worktree {source}")
    args.output.mkdir(parents=True, exist_ok=False)

    def git(*command):
        return subprocess.check_output(["git", *command], cwd=source, text=True).strip()

    # Every tracked file under newton/ and scripts/monolithic_reference/, and the inputs: the end-of-run check
    # names any of them that changed while the run used it (plan section 5, P9e PR3b).
    tracked = [source / name for name in git("ls-files", "--", "newton", "scripts/monolithic_reference").splitlines()]
    files = {path.resolve() for path in tracked if path.is_file()} | {args.recipe.resolve()}
    if args.method is not None:
        files.add(args.method.resolve())
    files = sorted(files)
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (args.output / "dirty.patch").write_text(git("diff", "--binary", "HEAD"))
    # git diff omits untracked files; bind their content by hash.
    untracked = [line for line in git("ls-files", "--others", "--exclude-standard").splitlines() if line]
    untracked_hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in untracked}
    manifest = {
        "schema_version": 1,
        "status": "STARTING",
        "source": source,
        "source_sha": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "arguments": vars(args),
        "recipe": recipe,
        "recipe_status": recipe["status"],
        "recipe_sha256": hashlib.sha256(args.recipe.read_bytes()).hexdigest(),
        "method": method,
        "method_sha256": None if args.method is None else hashlib.sha256(args.method.read_bytes()).hexdigest(),
        "method_used_by_solver": args.tet_contact == "method",
        "preconditioner": preconditioner,
        "source_files_sha256": hashes,
        "untracked_files_sha256": untracked_hashes,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "warp": wp.__version__,
            "newton": newton.__file__,
        },
        "frames": "every published step: particle_q, particle_qd, contact_particle_force (+ body_q, body_qd, "
        "joint targets with plates; + tet_contact_particle_force when the solver publishes it)",
    }
    write_json(args.output / "manifest.json", manifest)
    scene, error, stage, not_applicable = None, None, "construction", None
    counts = dict.fromkeys(("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE"), 0)
    frames, chunks, stopped, published, attempted = [], [], [], 0, 0
    fallback_steps = []
    peaks = dict.fromkeys(
        (
            "non_positive_curvature_total",
            "near_zero_curvature_total",
            "regularization_retries_total",
            "linear_iterations_total",
        ),
        0,
    )
    peaks.update(contact_keys_max=0, triplet_count_max=0)
    step_seconds = []
    rollout_start = rollout_seconds = None
    construction_start = time.perf_counter()

    def flush():
        if frames:
            path = args.output / f"frames-{len(chunks):04d}.npz"
            np.savez_compressed(path, **{key: np.stack([f[key] for f in frames]) for key in frames[0]})
            chunks.append(path.name)
            frames.clear()

    try:
        try:
            scene = TetContactScene(
                recipe,
                args.scene,
                device=args.device,
                precision=args.precision,
                use_cuda_graph=args.graph,
                tet_contact=method["tet_contact"] if args.tet_contact == "method" else None,
                obj=args.object,
                preconditioner=None if preconditioner == DEFAULT_PRECONDITIONER else preconditioner,
            )
        except ValueError as failure:
            # The trunk (before P9e PR1) accepts at most one connected tet body.
            if "disconnected_tets" in str(failure):
                not_applicable = f"{type(failure).__name__}: {failure}"
            raise
        contact = getattr(scene.solver, "_tet_contact", None)
        if scene.solver.preconditioner_config != preconditioner:
            raise RuntimeError(f"The solver reports {scene.solver.preconditioner_config}, not {preconditioner}")
        manifest.update(
            status="RUNNING",
            solver_preconditioner=scene.solver.preconditioner_config,
            # The solver's resolved tet contact configuration (keys, defaults and module constants): the judge binds
            # its tet-tet law to this record, checked against the run's commit (plan section 5, PR3b).
            tet_contact_config=_plain(contact.config) if contact is not None else None,
            scene=scene.info,
            planned_steps=scene.total_steps,
            dt_s=scene.dt,
            construction_seconds=time.perf_counter() - construction_start,
            device=str(scene.model.device),
            solver_precision=scene.solver._precision.value,
            timing_scope="cold construction and rollout; lazy JIT and graph capture included; per-step step_seconds "
            "covers the solver step and device sync only, control_seconds the host control preparation",
        )
        write_json(args.output / "manifest.json", manifest)
        history = scene.state._monolithic_coupled
        summary_field = getattr(history, "tet_contact_summary", None)
        if args.tet_contact == "method" and (
            summary_field is None or getattr(history, "tet_contact_particle_force", None) is None
        ):
            # The judge's force balance needs the split field; never fall back to the total contact force.
            raise RuntimeError("--tet-contact method: the solver state publishes no tet_contact_* fields")
        np.savez_compressed(args.output / "topology.npz", **_topology(scene))
        initial = _frame(scene, scene.solver.get_contact_forces(scene.state), 0)
        np.savez_compressed(args.output / "initial.npz", **initial)
        stop = min(args.max_steps or scene.total_steps, scene.total_steps)
        wp.synchronize_device(scene.model.device)
        rollout_start, stage = time.perf_counter(), "rollout"
        with (args.output / "steps.jsonl").open("w") as stream:
            for request in range(stop):
                attempted += 1
                previous = scene.solver.last_stats.step_generation
                before = scene.steps
                step_error = None
                # Host control work (E2 plate targets) is timed apart from the solver step.
                start = time.perf_counter()
                control_seconds = None
                try:
                    scene.prepare_step()
                    control_seconds = time.perf_counter() - start
                    start = time.perf_counter()
                    scene.solve_step()
                    wp.synchronize_device(scene.model.device)
                except Exception as failure:
                    step_error = f"{type(failure).__name__}: {failure}"
                elapsed = time.perf_counter() - start
                stats = scene.solver.last_stats
                row = {
                    "request": request,
                    "step": before + 1,
                    "phase": phase_at(recipe, before + 1)["name"],
                    "generation": stats.step_generation,
                    "status": stats.status,
                    "failure_reason": stats.failure_reason,
                    "step_seconds": elapsed,
                    "control_seconds": control_seconds,
                }
                if stats.step_generation > previous:
                    row.update(step_row(stats))
                    if row.get("predictor_fallbacks"):
                        fallback_steps.append(before + 1)
                    peaks["non_positive_curvature_total"] += row["non_positive_curvature"]
                    peaks["near_zero_curvature_total"] += row["near_zero_curvature"]
                    peaks["regularization_retries_total"] += row["regularization_retries"]
                    peaks["linear_iterations_total"] += row["linear_iterations"]
                    peaks["contact_keys_max"] = max(peaks["contact_keys_max"], row.get("contact_keys") or 0)
                    peaks["triplet_count_max"] = max(peaks["triplet_count_max"], row["triplet_count"])
                try:
                    forces = scene.solver.get_contact_forces(scene.state)
                    label = publication(stats, forces, previous_generation=previous)
                except Exception as failure:
                    label, forces = "HARD_FAILURE", None
                    step_error = step_error or f"{type(failure).__name__}: {failure}"
                counts[label] += 1
                row["publication_status"] = label
                if label != "HARD_FAILURE" and summary_field is not None:
                    # The published tet contact diagnostics of this step (plan K3): read once per step.
                    values = summary_field.numpy()
                    row["tet_contact"] = {
                        "candidates": int(values[0]),
                        "active": int(values[1]),
                        "compressive_load_n": float(values[2]),
                        "max_intrusion_m": float(values[3]),
                        "inside_samples": int(values[4]),
                    }
                if label == "HARD_FAILURE":
                    error = step_error or f"Invalid publication: {stats.status}: {stats.failure_reason}"
                    row["error"] = error
                else:
                    published += 1
                    step_seconds.append(elapsed)
                    if label == "STOPPED_ACCEPTED":
                        stopped.append({"step": before + 1, "reason": stats.failure_reason})
                    frame = _frame(scene, forces, before + 1)
                    if not (np.isfinite(frame["x"]).all() and np.isfinite(frame["v"]).all()):
                        error = "Nonfinite published particle state"
                        row["error"] = error
                    frames.append(frame)
                stream.write(json.dumps(_plain(row), allow_nan=False) + "\n")
                stream.flush()
                if len(frames) >= 100:
                    flush()
                if error:
                    break
                if published % 100 == 0:
                    print(
                        json.dumps({"published_steps": published, "phase": row["phase"], "counts": counts}), flush=True
                    )
        flush()
        wp.synchronize_device(scene.model.device)
        rollout_seconds = time.perf_counter() - rollout_start
    except Exception as failure:
        error = error or f"{type(failure).__name__}: {failure}"
    finally:
        try:
            flush()
        except Exception as failure:
            error = error or f"State recording failure: {failure}"
        if rollout_start is not None and rollout_seconds is None:
            rollout_seconds = time.perf_counter() - rollout_start
        if scene is not None:
            try:
                # The final (or failed) state only; no per-frame checkpoints.
                name = "failed-state.npz" if error else "final-checkpoint.npz"
                scene.solver.save_checkpoint(scene.state, args.output / name)
                if error:
                    write_json(args.output / "failure-stats.json", scene.solver.last_stats)
            except Exception as failure:
                manifest["final_state_error"] = str(failure)
        planned = scene.total_steps if scene is not None else total_steps(recipe)
        requested = min(args.max_steps or planned, planned)
        if not_applicable:
            status = "NOT_APPLICABLE"
        else:
            status = "HARD_FAILURE" if error else "COMPLETE" if published == planned else "PARTIAL"
        times = np.asarray(step_seconds)
        summary = {
            "status": status,
            "error": error,
            "not_applicable_reason": not_applicable,
            "failure_stage": stage if error else None,
            "scene": args.scene,
            "object": None if scene is None else scene.info["object"],
            "precision": args.precision,
            "device": args.device,
            "use_cuda_graph": args.graph,
            "tet_contact": args.tet_contact,
            "attempted_requests": attempted,
            "requested_steps": requested,
            "published_steps": published,
            "planned_steps": planned,
            "publication_counts": counts,
            "stopped_steps": stopped,
            # Steps that restarted from x_n (published or not); their relative tolerances refer to r(x_n).
            "predictor_fallbacks": len(fallback_steps),
            "predictor_fallback_steps": fallback_steps,
            "stopped_fraction": counts["STOPPED_ACCEPTED"] / max(1, published),
            "counters": peaks,
            "step_seconds": None
            if not len(times)
            else {"median": float(np.median(times)), "max": float(times.max()), "first": float(times[0])},
            "construction_seconds": manifest.get("construction_seconds"),
            "rollout_seconds": rollout_seconds,
            "memory": _memory(None if scene is None else scene.model.device),
            "chunks": chunks,
            # Soft-minimum window statistics of the tet contact (P9e PR3s): one read after the run.
            "tet_contact_window": None
            if scene is None or getattr(scene.solver, "_tet_contact", None) is None
            else scene.solver._tet_contact.window_statistics(),
        }
        manifest["source_files_changed_during_run"] = [
            name
            for name, digest in hashes.items()
            if not Path(name).is_file() or hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest
        ]
        manifest["status"] = status
        write_json(args.output / "manifest.json", manifest)
        write_json(args.output / "summary.json", summary)
        with (args.output / "files.sha256").open("w") as stream:
            for path in sorted(args.output.iterdir()):
                if path.is_file() and path.name != "files.sha256":
                    stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
        print(json.dumps(_plain({k: summary[k] for k in ("status", "error", "publication_counts", "published_steps")})))
    return 2 if not_applicable else 1 if error else 0


def main(argv=None):
    return execute(parse_arguments(argv))


if __name__ == "__main__":
    raise SystemExit(main())
