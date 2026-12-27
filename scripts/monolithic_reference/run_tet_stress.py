# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record a P10d tet stress run: the twisting beam (E1), the armadillo (E2, E2-ref) or a benchmark case (B).

    python -m scripts.monolithic_reference.run_tet_stress E1 --recipe <json> --cells NX NY NZ ...
    python -m scripts.monolithic_reference.run_tet_stress E2|E2-ref --recipe <json> --mesh <key> ...
    python -m scripts.monolithic_reference.run_tet_stress B --recipe <json> --case <id> ...
        ... --precision fp32|fp64 --device <dev> [--graph] [--pcg-mode production|diagnostic] [--timing] \\
        [--target recipe|static] [--max-steps N] --output <new dir>

E1 and E2 move their fixed vertices through the solver's tet control: before step s the runner sets the
targets of the recipe schedule at s (``tet_stress_criteria.scheduled_value``): E1 turns the x = L end face
to ``end_angle_rad`` about the beam axis, E2 shifts each hand rigidly outward to ``span_factor`` x the arm
span. E2-ref runs the E2 recipe with the hands held at rest (the recovery reference); ``--target static``
holds every fixed vertex at its Model position (the tracking negative control). A B case holds its fixed
vertices at the Model positions (a static pose such as a twisted beam end or displaced armadillo hands)
and settles. Frames of the recipe's stride (and every phase end and the last step) store particle
positions and velocities; every attempted step writes one row of Stats counters and its target to
``steps.jsonl``. With the ``feasible_velocity`` seed a row also has ``seed_rejections``, the mask of the
rejected seed lengths, and the summary lists the steps whose seed was shortened (``seed_shortened_steps``, None
under another seed policy). Manifest schema 2 marks a record that carries this seed record; schema 1 records
predate it. ``tet_stress_criteria`` reads this record; the runner judges nothing.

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
from newton._src.solvers.monolithic.preconditioner_api import parse_preconditioner as solver_preconditioner
from newton._src.solvers.monolithic.producers import TetProducer

from . import feature_verdict
from .cloth_contact_run import _memory, _plain, publication, write_json
from .run_tet_contact import step_row
from .tet_stress_criteria import (
    frame_steps,
    parse_preconditioner,
    phase_windows,
    recipe_material,
    scheduled_value,
)
from .tet_stress_scenes import (
    BEAM_SIZE,
    armadillo,
    armadillo_targets,
    beam_targets,
    incompressible_cube,
    stiffness_contrast_cube,
    twisting_beam,
)

SOURCE = Path(__file__).resolve().parents[2]
ASSET_ROOT = SOURCE / "asset/monolithic"
# Optional scene parameters of a case specification, by builder: specification key -> builder argument.
SCENE_PARAMETERS = {
    "twisting_beam": {"mu_pa": "mu", "lambda_pa": "lam", "particle_radius_m": "particle_radius"},
    "armadillo": {
        "height_m": "height",
        "young_pa": "young",
        "poisson": "poisson",
        "gravity_z_m_s2": "gravity",
        "feet_fraction": "feet_fraction",
        "hand_fraction": "hand_fraction",
        "shoulder": "shoulder",
    },
}


def _parameters(builder, spec):
    return {name: float(spec[key]) for key, name in SCENE_PARAMETERS.get(builder, {}).items() if key in spec}


BUILDERS = {
    "twisting_beam": lambda spec, options: twisting_beam(
        spec["cells"],
        angle=float(spec.get("angle_rad", 0.0)),
        size=tuple(spec.get("size_m", BEAM_SIZE)),
        **_parameters("twisting_beam", spec),
        **options,
    ),
    "stiffness_contrast_cube": lambda spec, options: stiffness_contrast_cube(
        spec["cells"], ratio=float(spec["ratio"]), **options
    ),
    "incompressible_cube": lambda spec, options: incompressible_cube(
        spec["cells"], poisson=float(spec["poisson"]), height_factor=float(spec.get("height_factor", 1.0)), **options
    ),
    "armadillo": lambda spec, options: armadillo(
        ASSET_ROOT / spec["mesh_path"],
        span_factor=float(spec.get("span_factor", 1.0)),
        **_parameters("armadillo", spec),
        **options,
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
    parser.add_argument(
        "--preconditioner", help='method name or JSON, e.g. \'{"method": "block_jacobi"}\' (the default)'
    )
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


def seed_rejections(solver):
    """The device mask of the tet seed lengths a ``feasible_velocity`` step rejects, else None.

    Bit k is set when the seed scaled to 2^-k of the inertial step puts a tet below the determinant guard (or makes
    its determinant non-finite); bit 0 set means the seed was shortened. The solver keeps the mask per step
    (``TetProducer.rejected_seeds``, zeroed when the step begins) without reporting it; the runner reads it once a
    step. A row whose ``predictor_fallbacks`` is set restarted from x_n, which discards the (shortened) seed."""
    producer = next((p for p in solver._producers if isinstance(p, TetProducer)), None)
    return None if producer is None else producer.rejected_seeds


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


def _scene_spec(recipe, args):
    """The builder specification of an E1 or E2 run: the recipe geometry, material, sets and step size."""
    model, mu, lam = recipe_material(recipe)
    if (recipe.get("solver") or {}).get("material_model", model) != model:
        raise ValueError(f"Recipe {args.recipe} solves with another material model than its material {model}")
    gravity = [float(g) for g in recipe.get("gravity_m_s2", (0.0, 0.0, 0.0))]
    spec = {"density": float(recipe["material"]["density_kg_m3"]), "dt": float(recipe["dt_s"])}
    if args.scene == "E1":
        if args.mesh is not None or args.cells is None:
            raise ValueError("E1 takes --cells and no --mesh")
        cells = [int(c) for c in args.cells]
        if cells not in [[int(c) for c in listed] for listed in recipe.get("cells") or []]:
            raise ValueError(f"Recipe {args.recipe} has no beam cells {cells}; cells: {recipe.get('cells')}")
        if gravity != [0.0, 0.0, 0.0]:
            raise ValueError(f"The twisting beam has no gravity; recipe {args.recipe} sets {gravity}")
        spec.update(
            builder="twisting_beam",
            cells=cells,
            size_m=[float(v) for v in recipe["size_m"]],
            mu_pa=mu,
            lambda_pa=lam,
            particle_radius_m=float(recipe.get("particle_radius_m", 0.001)),
        )
        return spec
    if args.cells is not None or args.mesh not in (recipe.get("meshes") or {}):
        raise ValueError(f"{args.scene} takes --mesh, one of {sorted(recipe.get('meshes') or {})}, and no --cells")
    if gravity[:2] != [0.0, 0.0]:
        raise ValueError(f"The armadillo takes gravity along z only; recipe {args.recipe} sets {gravity}")
    material, sets = recipe["material"], recipe.get("sets") or {}
    if "young_pa" not in material:
        raise ValueError(f"Recipe {args.recipe} must give the armadillo material as young_pa and poisson")
    if float(recipe.get("particle_radius_m", 0.001)) != 0.001:
        raise ValueError("The armadillo mesh builder uses a particle radius of 0.001 m")
    mesh = recipe["meshes"][args.mesh]
    spec.update(
        builder="armadillo",
        mesh=args.mesh,
        mesh_path=mesh["path"],
        mesh_sha256=mesh["sha256"],
        height_m=float(recipe["height_m"]),
        young_pa=float(material["young_pa"]),
        poisson=float(material["poisson"]),
        gravity_z_m_s2=gravity[2],
        **{key: float(sets[key]) for key in ("feet_fraction", "hand_fraction", "shoulder") if key in sets},
    )
    return spec


def resolve_case(recipe, args):
    """The scene builder's specification and the planned steps of this run."""
    expected = "E2" if args.scene == "E2-ref" else args.scene
    if recipe.get("scene") != expected:
        raise ValueError(f"Recipe {args.recipe} is for scene {recipe.get('scene')!r}, not {expected}")
    if args.scene != "B":
        windows = phase_windows(recipe)
        if not windows:
            raise ValueError(f"Recipe {args.recipe} has no phases")
        return _scene_spec(recipe, args), windows[-1][2]
    if args.case not in (recipe.get("cases") or {}):
        raise ValueError(f"Recipe {args.recipe} has no case {args.case!r}; cases: {sorted(recipe.get('cases') or {})}")
    spec = dict(recipe["cases"][args.case])
    if spec.get("builder") not in BUILDERS:
        raise ValueError(f"Case {args.case} names an unknown builder {spec.get('builder')!r}")
    if "mesh" in spec:
        mesh = recipe["meshes"][spec["mesh"]]
        spec.update(mesh_path=mesh["path"], mesh_sha256=mesh["sha256"])
    return spec, int(spec["steps"])


SOLVER_KEYS = frozenset(
    {"newton_max_iterations", "linear_max_iterations", "material_model", "publish_policy", "tet_initial_guess"}
)


def solver_settings(recipe):
    """The scene's solver options from the recipe's ``solver`` block; an unknown key is an error."""
    solver = recipe.get("solver") or {}
    unknown = sorted(set(solver) - SOLVER_KEYS)
    if unknown:
        raise ValueError(f"Recipe solver block has unknown keys {unknown}; known: {sorted(SOLVER_KEYS)}")
    settings = {
        "newton_max_iterations": int(solver.get("newton_max_iterations", 50)),
        "linear_max_iterations": int(solver.get("linear_max_iterations", 1000)),
        "material_model": solver.get("material_model", "smith_log_stabilized"),
        "publish_policy": solver.get("publish_policy", "current_iterate"),
    }
    if "tet_initial_guess" in solver:
        settings["solver_options"] = {"tet_initial_guess": str(solver["tet_initial_guess"])}
    return settings


def target_schedule(scene, recipe, args):
    """Return ``(targets, value)`` for this run: ``targets(step)`` gives the step's per-particle targets [m] (None
    keeps the Model positions of a B case) and ``value(step)`` the scheduled quantity recorded with the step."""
    if args.scene == "B":
        return (lambda _step: None), (lambda _step: None)
    if args.scene == "E1":
        key, place, initial = "end_angle_rad", beam_targets, 0.0
    else:
        key, place, initial = "span_factor", armadillo_targets, 1.0
    held = args.target == "static" or args.scene == "E2-ref"
    still = scene.model_positions()

    def value(step):
        return {key: initial if held else scheduled_value(recipe, key, step, initial=initial)}

    if args.target == "static":
        return (lambda _step: still), value
    return (lambda step: place(scene, value(step)[key])), value


def execute(args):
    """Run one case, keeping every attempt, publication and failure."""
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("Requested steps must be positive")
    if args.graph and not str(args.device).startswith("cuda"):
        raise ValueError("--graph requires a CUDA device")
    if args.target != "recipe" and args.scene not in ("E1", "E2"):
        raise ValueError("--target static applies to E1 and E2 only")
    preconditioner = parse_preconditioner(args.preconditioner)
    # Refuse an option the solver would refuse before anything is written.
    preconditioner = solver_preconditioner(preconditioner).as_dict()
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
        "schema_version": 2,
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
        "targets": {
            "B": "fixed vertices at their Model positions",
            "E1": "x = L face at the scheduled end_angle_rad about the beam axis, x = 0 face at rest",
            "E2": "hands shifted rigidly along x to the scheduled span_factor, feet at rest",
            "E2-ref": "hands and feet at rest",
        }[args.scene]
        + ("; --target static: every fixed vertex at its Model position" if args.target == "static" else ""),
    }
    write_json(args.output / "manifest.json", manifest)
    options = {
        "device": args.device,
        "precision": args.precision,
        "use_cuda_graph": args.graph,
        "pcg_mode": args.pcg_mode,
        **solver_settings(recipe),
    }
    options["solver_options"] = {**options.get("solver_options", {}), "preconditioner": preconditioner}
    for key in ("dt", "density"):
        if key in spec:
            options[key] = float(spec[key])
    scene, error, stage = None, None, "construction"
    counts = dict.fromkeys(("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE"), 0)
    frames, chunks, stopped, published, attempted = [], [], [], 0, 0
    seed_mask, shortened = None, []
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
            # Read before the manifest names the seed policy: a failure between the two would leave a
            # feasible_velocity record without its (empty) list of shortened steps.
            seed_mask = seed_rejections(scene.solver)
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
                solver_tet_initial_guess=scene.solver._options.tet_initial_guess,
                solver_preconditioner=scene.solver.preconditioner_config,
                particle_count=int(scene.model.particle_count),
                tet_count=int(scene.model.tet_count),
                timing_scope="cold construction and rollout; lazy JIT and graph capture included; step_seconds is "
                "the solver step and device sync"
                + ("; --timing syncs around every PCG solve and factorization" if args.timing else ""),
            )
            write_json(args.output / "manifest.json", manifest)
            np.savez_compressed(args.output / "topology.npz", **_topology(scene, spec))
            np.savez_compressed(args.output / "initial.npz", **_frame(scene, 0))
            targets, scheduled = target_schedule(scene, recipe, args)
            stop = min(args.max_steps or planned, planned)
            wp.synchronize_device(scene.model.device)
            rollout_start, stage = time.perf_counter(), "rollout"
            with (args.output / "steps.jsonl").open("w") as stream:
                for request in range(stop):
                    attempted += 1
                    previous = scene.solver.last_stats.step_generation
                    before = scene.steps
                    step_error = None
                    goal = targets(before + 1)
                    if goal is not None:
                        scene.set_targets(goal)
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
                        "target": scheduled(before + 1),
                    }
                    if timer is not None:
                        row.update(timer.take())
                    if stats.step_generation > previous:
                        row.update(step_row(stats))
                        for key in totals:
                            totals[key] += int(row.get(key) or 0)
                        if seed_mask is not None:
                            # Read after the step's sync, outside step_seconds (bits as in seed_rejections). A
                            # predictor fallback in the same row takes precedence: that step restarted from x_n.
                            row["seed_rejections"] = int(seed_mask.numpy()[0])
                            if row["seed_rejections"] & 1:
                                shortened.append(before + 1)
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
        # Steps whose feasible-velocity seed was shortened (None: another seed policy, nothing to shorten).
        "seed_shortened_steps": None if seed_mask is None else shortened,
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
