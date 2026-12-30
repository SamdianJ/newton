# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record one variant of a tactile layer press (P14 E1, E1T, E1b); ``tactile_layer_criteria`` judges the record.

    python -m scripts.monolithic_reference.run_tactile_layer --recipe <json> --variant <name> \\
        --precision fp32|fp64 --device cuda:0 --graph [--without FEATURE ...] [--max-steps N] --output <new dir>

``--without`` leaves out features of the variant: the run of a negative control, or of a source that does not have
the feature yet. The manifest binds the run as in ``run_tet_stress``: source identity at the start and the end, the
recipe bytes, every argument, and the options the solver reports. Every attempted step writes a row; frames (the
particles and the slide) are stored every ``frame_stride`` steps and at the end of every ramp and hold. At the end of
every hold on a rigid plane the active contact samples are stored as well.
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
from newton.solvers.experimental.monolithic import inspection

import newton

from . import feature_verdict
from .cloth_contact_run import _memory, _plain, publication, write_json
from .run_tet_contact import step_row
from .tactile_layer_scenes import FEATURES, PressScene

SOURCE = Path(__file__).resolve().parents[2]
REPORTED_OPTIONS = (
    "alignment_policy",
    "contact_stiffness",
    "tet_volume_average",
    "normal_smoothing",
    "material_model",
    "friction_coefficient",
    "newton_max_iterations",
    "linear_max_iterations",
)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--without", nargs="+", choices=FEATURES, default=[], help="features to leave out")
    parser.add_argument("--precision", choices=("fp64", "fp32"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--graph", action="store_true", help="CUDA production graphs (CUDA devices only)")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def frame_steps(ramp, hold, levels, stride, published):
    """Steps of the stored frames up to ``published``: the stride, every phase end and the last step."""
    ends = {level * (ramp + hold) + end for level in range(levels) for end in (ramp, ramp + hold)}
    steps = {0, published} | {s for s in ends if s <= published} | set(range(0, published + 1, stride))
    return sorted(steps)


def enabled_features(recipe, variant, without):
    """The features of a variant that this run keeps; leaving out one it does not have is an error."""
    if variant not in recipe["variants"]:
        raise ValueError(f"The recipe has no variant {variant!r}; variants: {sorted(recipe['variants'])}")
    wanted = dict(recipe["variants"][variant]["features"])
    unknown = sorted(set(without) - {name for name, on in wanted.items() if on})
    if unknown:
        raise ValueError(f"Variant {variant} does not use {unknown}")
    return {name: bool(on) and name not in without for name, on in wanted.items()}


def reported_options(solver):
    """The options the solver runs with; an option this source does not have is None."""
    return {name: _plain(getattr(solver._options, name, None)) for name in REPORTED_OPTIONS}


def topology(scene):
    """Static arrays the judge recomputes everything from, read back from the Model."""
    arrays = {"dt": np.asarray([scene.dt]), "start_gap": np.asarray([scene.gap])}
    if scene.gel is not None:
        materials, mass = scene.model.tet_materials.numpy().astype(float), scene.model.particle_mass.numpy()
        arrays.update(
            rest_positions=scene.model.particle_q.numpy().astype(float),
            particle_mass=mass.astype(float),
            tet_indices=scene.model.tet_indices.numpy().astype(np.int64),
            tet_mu=materials[:, 0],
            tet_lambda=materials[:, 1],
            fixed=mass == 0,
        )
    if scene.indenter_points is not None:
        arrays.update(indenter_points=scene.indenter_points, indenter_faces=scene.indenter_faces)
    return arrays


def frame(scene, step):
    state = scene.state
    record = {
        "step": np.int64(step),
        "joint_q": state.joint_q.numpy().astype(float).copy(),
        "joint_qd": state.joint_qd.numpy().astype(float).copy(),
    }
    if scene.gel is not None:
        record["x"] = state.particle_q.numpy().copy()
    return record


def contact_samples(scene):
    """Active shape contact samples: identity, normal force [N] and the outward surface normal in the body frame."""
    names = ["contact_identity", "contact_source", "contact_normal_force", "contact_gap"]
    arrays = inspection.capture(scene.solver, scene.state, names)["arrays"]
    identity = arrays["contact_identity"].astype(np.int64)
    normals = scene.solver._contact._batch.all_samples.normals.numpy()[identity]
    return {
        "source_body": scene.model.shape_body.numpy()[arrays["contact_source"]],
        "normal_force": arrays["contact_normal_force"].astype(float),
        "gap": arrays["contact_gap"].astype(float),
        "normal": normals.astype(float),
    }


def execute(args):
    """Run one variant, keeping every attempt, publication and failure."""
    if args.graph and not str(args.device).startswith("cuda"):
        raise ValueError("--graph requires a CUDA device")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("Requested steps must be positive")
    recipe_path = args.recipe.resolve()
    recipe_bytes = recipe_path.read_bytes()
    recipe = json.loads(recipe_bytes)
    features = enabled_features(recipe, args.variant, args.without)
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to the tested worktree {SOURCE}")
    identity_start = feature_verdict.run_identity(newton.__file__, recipe_path)

    def git(*command):
        return subprocess.check_output(["git", *command], cwd=SOURCE, text=True).strip()

    args.output.mkdir(parents=True, exist_ok=False)
    untracked = [line for line in git("ls-files", "--others", "--exclude-standard").splitlines() if line]
    inside = recipe_path.is_relative_to(SOURCE)
    manifest = {
        "schema": "tactile-layer-run/1",
        "status": "STARTING",
        "source": SOURCE,
        "source_sha": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "untracked_files_sha256": {n: hashlib.sha256((SOURCE / n).read_bytes()).hexdigest() for n in untracked},
        "arguments": vars(args),
        "recipe": recipe,
        "recipe_path": str(recipe_path.relative_to(SOURCE)) if inside else str(recipe_path),
        "recipe_sha256": hashlib.sha256(recipe_bytes).hexdigest(),
        "features": features,
        "identity_start": identity_start,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "warp": wp.__version__,
            "newton": newton.__file__,
        },
    }
    write_json(args.output / "manifest.json", manifest)
    (args.output / "dirty.patch").write_text(git("diff", "--binary", "HEAD"))
    scene, error, planned, attempted, published = None, None, 0, 0, 0
    counts = dict.fromkeys(("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE"), 0)
    frames, seconds, stopped, samples = [], [], [], []
    try:
        start = time.perf_counter()
        scene = PressScene(
            recipe,
            args.variant,
            features,
            device=args.device,
            precision=args.precision,
            use_cuda_graph=args.graph,
        )
        planned = scene.planned_steps
        manifest.update(
            status="RUNNING",
            construction_seconds=time.perf_counter() - start,
            device=str(scene.model.device),
            solver_precision=scene.solver._precision.value,
            solver_options=reported_options(scene.solver),
            particle_count=int(scene.model.particle_count),
            tet_count=int(scene.model.tet_count),
        )
        write_json(args.output / "manifest.json", manifest)
        np.savez_compressed(args.output / "topology.npz", **topology(scene))
        frames.append(frame(scene, 0))
        requested = min(args.max_steps or planned, planned)
        period = scene.ramp + scene.hold
        stored = set(frame_steps(scene.ramp, scene.hold, len(scene.loads), int(recipe["frame_stride"]), requested))
        with (args.output / "steps.jsonl").open("w") as stream:
            for step in range(1, requested + 1):
                attempted += 1
                generation = scene.solver.last_stats.step_generation
                failure, start = None, time.perf_counter()
                try:
                    scene.step()
                    wp.synchronize_device(scene.model.device)
                except Exception as exception:
                    failure = f"{type(exception).__name__}: {exception}"
                elapsed = time.perf_counter() - start
                stats, label, force = scene.solver.last_stats, "HARD_FAILURE", None
                row = {"step": step, "load_n": scene.scheduled_load(step), "status": stats.status}
                row.update(step_row(stats) if stats.step_generation > generation else {})
                if failure is None:
                    forces = scene.solver.get_contact_forces(scene.state)
                    label = publication(stats, forces, previous_generation=generation)
                    force = float(forces.joint_force[0])
                    if not np.isfinite([force, *scene.state.joint_q.numpy()]).all():
                        label, failure = "HARD_FAILURE", "non-finite force or slide position"
                counts[label] += 1
                row.update(
                    publication_status=label,
                    failure_reason=stats.failure_reason,
                    step_seconds=elapsed,
                    contact_force_n=force,
                    slide_m=float(scene.state.joint_q.numpy()[0]),
                )
                if label == "HARD_FAILURE":
                    error = failure or f"{stats.status}: {stats.failure_reason}"
                    row["error"] = error
                stream.write(json.dumps(_plain(row), allow_nan=False) + "\n")
                stream.flush()
                if error:
                    break
                published += 1
                seconds.append(elapsed)
                if label == "STOPPED_ACCEPTED":
                    stopped.append({"step": step, "reason": stats.failure_reason})
                if step in stored:
                    frames.append(frame(scene, step))
                if scene.target == "plane" and step % period == 0:
                    samples.append(contact_samples(scene))
    except Exception as exception:
        error = error or f"{type(exception).__name__}: {exception}"
    if frames:
        np.savez_compressed(args.output / "frames.npz", **{k: np.stack([f[k] for f in frames]) for k in frames[0]})
    for level, arrays in enumerate(samples):
        np.savez_compressed(args.output / f"contact-{level}.npz", **arrays)
    status = "HARD_FAILURE" if error else "COMPLETE" if published == planned else "PARTIAL"
    manifest.update(status=status, identity_end=feature_verdict.end_identity(newton.__file__, recipe_path))
    summary = {
        "status": status,
        "error": error,
        "variant": args.variant,
        "precision": args.precision,
        "device": args.device,
        "planned_steps": planned,
        "attempted_steps": attempted,
        "published_steps": published,
        "publication_counts": counts,
        "stopped_steps": stopped,
        "step_seconds": {"median": float(np.median(seconds)), "max": float(max(seconds))} if seconds else None,
        "memory": _memory(None if scene is None else scene.model.device),
    }
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(_plain({k: summary[k] for k in ("status", "error", "publication_counts", "step_seconds")})))
    return 1 if error else 0


def main(argv=None):
    return execute(parse_arguments(argv))


if __name__ == "__main__":
    raise SystemExit(main())
