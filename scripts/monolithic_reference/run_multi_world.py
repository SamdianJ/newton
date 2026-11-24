# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a multi-world scene, or one of its worlds alone, and record per-step per-world digests.

    python -m scripts.monolithic_reference.run_multi_world --scene sharpa-recorded-10mm --worlds 1 \\
        --world-index 3 --precision fp32 --reset-plan <fixture.json> --output <new directory>
    python -m scripts.monolithic_reference.run_multi_world --scene small-basic --worlds 1 --world-index 2 \\
        --precision fp64 --device cpu --steps 50 --output <new directory>

Phase A advances every world through the scene's steps. With a reset plan,
phase B follows: the planned worlds return to their initial coordinates
through ``reset_state`` and replay their controls from the first step; the
other worlds keep the controls of the last phase-A step.

Penetration (where the scene measures it) and det F are recorded on every
published step of both phases.

Each step writes one line to ``steps.jsonl.gz`` with, per world: a digest of
the world's coordinates, history and published forces; a digest of the
batch identity arrays; the force generation; the publication and the Stats
counters. ``run.json`` holds the identity of the run and per-world totals.
A run cut short by ``--steps`` is PARTIAL and qualifies nothing.

Only ``--worlds 1`` runs until SolverMonolithic admits multi-world models.
"""

import argparse
import dataclasses
import enum
import gzip
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from scripts.monolithic_reference import multi_world as mw
from scripts.monolithic_reference import multi_world_scenes as mws

SOURCE = Path(__file__).resolve().parents[2]
SCHEMA = "monolithic-multi-world-run/v1"
SMALL = {f"small-{kind}": kind for kind in mws.KINDS}
SCENES = ("sharpa-recorded-10mm", *SMALL)
SMALL_STEPS = 200
# Advanced by every publication and not cleared by reset_state: reported apart from the state digest.
COUNTERS = ("force_generation",)
CAPACITIES = ("candidate_capacity", "triplet_capacity")


def load_reset_plan(path, world_count):
    """Read ``reset_plan`` from a JSON file and validate it against the worlds the scene defines."""
    plan = json.loads(Path(path).read_text()).get("reset_plan")
    if not isinstance(plan, dict):
        raise ValueError(f"{path}: no reset_plan")
    worlds = plan.get("worlds")
    if (
        not isinstance(plan.get("after_step"), int)
        or plan["after_step"] < 1
        or not isinstance(plan.get("replay_steps"), int)
        or plan["replay_steps"] < 1
        or not isinstance(worlds, list)
        or not worlds
        or len(set(worlds)) != len(worlds)
        or not all(isinstance(w, int) and 0 <= w < world_count for w in worlds)
    ):
        raise ValueError(f"{path}: reset_plan needs after_step, replay_steps and distinct worlds below {world_count}")
    return plan


def _git(*command):
    return subprocess.check_output(["git", "-C", str(SOURCE), *command], text=True).strip()


def _relative(path):
    """Path relative to the checkout when inside it, so a record names the committed file it used."""
    path = Path(path).resolve()
    return str(path.relative_to(SOURCE)) if path.is_relative_to(SOURCE) else str(path)


def _gpu():
    try:
        query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"]
        apps = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]
        return {
            "gpu": subprocess.check_output(query, text=True).strip(),
            "processes": subprocess.check_output(apps, text=True).strip().splitlines(),
        }
    except (OSError, subprocess.CalledProcessError) as failure:
        return {"error": str(failure)}


def digest(arrays, names):
    """SHA-256 over the named arrays: name, dtype, shape and raw bytes."""
    h = hashlib.sha256()
    for name in names:
        value = np.ascontiguousarray(arrays[name])
        h.update(name.encode() + str(value.dtype).encode() + str(value.shape).encode() + value.tobytes())
    return h.hexdigest()


def world_record(arrays, layout, world):
    """Digest one world's slice of named state arrays: numeric state, identity arrays and counters apart."""
    part = mw.extract_state_world(arrays, layout, world)
    classes = {name: mw.state_class(name, layout.world_count) for name in part}
    numeric = sorted(n for n in part if classes[n] != "identity" and n not in COUNTERS)
    identity = sorted(n for n in part if classes[n] == "identity")
    record = {"state": digest(part, numeric), "identity": digest(part, identity)}
    for name in COUNTERS:
        record[name] = [int(v) for v in np.asarray(part[name]).reshape(-1)]
    return record


def stats_record(stats):
    """Scalar Stats fields except wall-clock ones, plus the publication.

    NumPy scalars are converted first: in FP32 the solver stores some fields
    (the accepted step length among them) as ``np.float32``.
    """
    record = {}
    for field in dataclasses.fields(stats):
        value = getattr(stats, field.name)
        if isinstance(value, np.generic):
            value = value.item()
        if "time" not in field.name and isinstance(value, (int, float, str, bool, enum.Enum, type(None))):
            record[field.name] = repr(value)
    record["publication"] = str((stats.variational or {}).get("publication_status"))
    return record


def _extreme(values, pick):
    return pick(values) if values and all(np.isfinite(values)) else None


def _build(args, worlds):
    """Return the scene: solver, state, control setter, step count and an optional penetration measure."""
    if args.scene == "sharpa-recorded-10mm":
        from scripts.monolithic_reference.retained_assets import ASSET_ROOT, validate_inputs  # noqa: PLC0415

        if args.fixture is None:
            raise ValueError("The Sharpa scene needs --reset-plan or --fixture naming its world fixture")
        if args.reset_plan is not None and args.reset_plan.resolve() != args.fixture.resolve():
            raise ValueError("The Sharpa reset plan is part of its world fixture; give one file")
        if args.device != "cuda:0" or not args.graph:
            raise ValueError("The Sharpa scene runs on cuda:0 with CUDA graphs")
        fixture = mws.load_sharpa_fixture(args.fixture)
        payload = json.loads((ASSET_ROOT / "data/inputs/sharpa/recorded-control.json").read_text())
        scene = mws.sharpa_setup(payload, worlds, fixture, precision=args.precision)
        scene.world_count = len(fixture["worlds"])
        # Frozen inputs (recorded controls, hand and cube assets) checked against their manifest.
        scene.input_manifest_sha256 = validate_inputs()
        return scene
    kind = SMALL[args.scene]
    if len(worlds) != 1:
        raise NotImplementedError("Batches run once SolverMonolithic admits multi-world models")
    model = mws.build_model(kind, worlds, device=args.device)
    solver = mws.make_solver(model, kind, precision=args.precision, use_cuda_graph=args.graph)
    state, control = solver.create_state(dt=mws.DT), solver.create_control()
    return SimpleNamespace(
        model=model,
        solver=solver,
        state=state,
        control=control,
        dt=mws.DT,
        steps=SMALL_STEPS,
        set_control=lambda step: mws.set_control(control, kind, worlds, step),
        measure=None,
        world_count=None,
        input_manifest_sha256=None,
    )


def run(args):
    if args.worlds < 1:
        raise ValueError("--worlds must be positive")
    if args.worlds == 1:
        worlds = [args.world_index]
    elif args.world_index != 0:
        raise ValueError("--world-index selects the world of a single-world run; it cannot be combined with a batch")
    else:
        worlds = list(range(args.worlds))
    if args.fixture is None and args.reset_plan is not None:
        args.fixture = args.reset_plan
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to {SOURCE}")
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema": SCHEMA,
        "status": "RUNNING",
        "scene": args.scene,
        "worlds": worlds,
        "precision": args.precision,
        "device": args.device,
        "use_cuda_graph": args.graph,
        "source_sha": _git("rev-parse", "HEAD"),
        "tracked_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "tools_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("run_multi_world.py", "multi_world.py", "multi_world_scenes.py")
        },
        "fixture": None if args.fixture is None else _relative(args.fixture),
        "fixture_sha256": None if args.fixture is None else hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "gpu_before": _gpu() if args.device.startswith("cuda") else None,
    }
    (args.output / "run.json").write_text(json.dumps(receipt, indent=1) + "\n")
    scene = _build(args, worlds)
    solver, state, model = scene.solver, scene.state, scene.model
    if len(worlds) != 1:
        # Below, every world is given the solver's single Stats and the run ends at the first rollback.
        raise NotImplementedError("Per-world results are read once SolverMonolithic reports them for a batch")
    layout = mw.WorldLayout(model)
    plan = None
    if args.reset_plan is not None:
        plan = load_reset_plan(args.reset_plan, scene.world_count or max(worlds) + 1)
        if plan["after_step"] != scene.steps:
            raise ValueError(f"reset_plan.after_step {plan['after_step']} is not the scene length {scene.steps}")
    phase_a = scene.steps if args.steps is None else min(args.steps, scene.steps)
    phase_b = plan["replay_steps"] if plan is not None and phase_a == scene.steps else 0
    initial = {name: value.numpy().copy() for name, value in mw.state_arrays(state).items()}
    totals = [
        {"world": world, "A": Counter(), "B": Counter(), "det_f": [], "penetration": [], "failures": []}
        for world in worlds
    ]
    receipt.update(
        dt=scene.dt,
        scene_steps=scene.steps,
        phase_a_steps=phase_a,
        phase_b_steps=phase_b,
        reset_plan=plan,
        config_digest=solver._kinematics.digest.hex(),
        scalar_rows=int(solver._linear.layout.scalar_dof_count),
        fixture_world_count=scene.world_count,
        input_manifest_sha256=scene.input_manifest_sha256,
        # Both must exist: the record states the capacity every world ran with.
        contact_capacity={name: int(getattr(solver._contact, name)) for name in CAPACITIES},
        regularization_values=list(solver._config.regularization_values),
    )
    seconds = []
    with gzip.open(args.output / "steps.jsonl.gz", "wt") as log:

        def advance(phase, step, control_step):
            scene.set_control(control_step)
            if args.device.startswith("cuda"):
                wp.synchronize_device(model.device)
            started = time.perf_counter()
            solver.step(state, state, scene.control, dt=scene.dt)
            if args.device.startswith("cuda"):
                wp.synchronize_device(model.device)
            seconds.append(time.perf_counter() - started)
            stats = solver.last_stats
            arrays = {name: value.numpy() for name, value in mw.state_arrays(state).items()}
            row = {"phase": phase, "step": step, "worlds": []}
            for slot, total in enumerate(totals):
                record = world_record(arrays, layout, slot)
                record.update(world=total["world"], stats=stats_record(stats), min_det_f=float(stats.min_det_f))
                publication = record["stats"]["publication"]
                total[phase][publication] += 1
                if stats.rolled_back:
                    total["failures"].append(
                        {"phase": phase, "step": step, "status": str(stats.status), "reason": stats.failure_reason}
                    )
                else:
                    # Both phases: the physical gates cover every published step.
                    total["det_f"].append(float(stats.min_det_f))
                    if scene.measure is not None:
                        record["penetration_m"] = float(scene.measure(solver, state)["penetration"])
                        total["penetration"].append(record["penetration_m"])
                row["worlds"].append(record)
            log.write(json.dumps(row) + "\n")
            return not stats.rolled_back

        published = True
        for step in range(1, phase_a + 1):
            published = advance("A", step, step if args.scene.startswith("sharpa") else step - 1)
            if not published:
                break
        if published and phase_a == scene.steps:
            solver.save_checkpoint(state, args.output / "checkpoint-A.npz")
        if published and phase_b:
            selected = [slot for slot, world in enumerate(worlds) if world in plan["worlds"]]
            if selected:
                # One world per solver: restoring the whole state and resetting it resets that world.
                for name in ("joint_q", "joint_qd", "particle_q", "particle_qd", "body_q", "body_qd"):
                    getattr(state, name).assign(initial[name])
                solver.reset_state(state, dt=scene.dt)
            last = scene.steps if args.scene.startswith("sharpa") else scene.steps - 1
            first = 1 if args.scene.startswith("sharpa") else 0
            for step in range(1, phase_b + 1):
                published = advance("B", step, first + step - 1 if selected else last)
                if not published:
                    break
    complete = published and phase_a == scene.steps and (plan is None or phase_b == plan["replay_steps"])
    timing = np.asarray(seconds) if seconds else np.zeros(1)
    receipt.update(
        status=("COMPLETE" if complete else "FAILED" if not published else "PARTIAL"),
        totals=[
            {
                "world": t["world"],
                "A": dict(t["A"]),
                "B": dict(t["B"]),
                # Over both phases; None when a published step has no finite value: unmeasured is not a bound.
                "min_det_f": _extreme(t["det_f"], min),
                "max_penetration_m": _extreme(t["penetration"], max),
                "failures": t["failures"],
            }
            for t in totals
        ],
        step_seconds={"median": float(np.median(timing)), "p95": float(np.percentile(timing, 95))},
        gpu_after=_gpu() if args.device.startswith("cuda") else None,
    )
    (args.output / "run.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: receipt[k] for k in ("status", "scene", "worlds", "precision", "totals", "step_seconds")}))
    return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--world-index", type=int, default=0, help="World of a single-world run")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-graph", dest="graph", action="store_false", help="Disable CUDA graphs")
    parser.add_argument("--reset-plan", type=Path, help="JSON with a reset_plan; for Sharpa also the world fixture")
    parser.add_argument("--fixture", type=Path, help="Sharpa world fixture when no reset plan is run")
    parser.add_argument("--steps", type=int, help="Bounded smoke run of phase A only; always PARTIAL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.device.startswith("cuda"):
        args.graph = False
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
