# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run a frozen cable experiment and retain an auditable single-case receipt."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton

from .cable_benchmarks import RECIPES, CableBenchmark
from .feature_verdict import end_identity, run_identity
from .numerical_gates import loaded_reference_modules


def state_digest(positions, theta, twist, segments):
    """Hash the three physical cable arrays in checkpoint and result order."""
    digest = hashlib.sha256()
    for a, shape in ((positions, (segments + 1, 3)), (theta, (segments,)), (twist, (segments - 1,))):
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError("Incomplete or nonfinite cable state")
        digest.update(a.tobytes())
    return digest.hexdigest()


def checkpoint_state(path, step, segments):
    """Read the actual published step and cable state from a solver checkpoint."""
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["history.force_generation"], [step]):
            raise ValueError("Wrong checkpoint generation")
        return state_digest(data["particle_q"], data["history.cable_theta"], data["history.cable_ref_twist"], segments)


def balance_peaks(rows, gates, steps):
    """Locate the first excess and peak of each block using the frozen per-step floor."""
    if len(rows) != steps or any(type(row["step"]) is not int or row["step"] != i for i, row in enumerate(rows, 1)):
        raise ValueError("Incomplete cable balance history")
    result = {}
    for name in ("position", "theta"):
        gate = gates[f"raw_{name}_residual"]
        if type(gate) not in (float, int) or not np.isfinite(gate) or gate <= 0:
            raise ValueError(f"Invalid {name} gate")
        peak = {"first_excess": None, "step": None, "ratio": 0.0}
        for row in rows:
            value, floor = row[name], row[name + "_floor"]
            if (
                type(value) not in (float, int)
                or type(floor) not in (float, int)
                or not np.isfinite([value, floor]).all()
                or min(value, floor) < 0
            ):
                raise ValueError(f"Invalid {name} balance at step {row['step']}")
            ratio = value / max(gate, floor)
            if ratio > 1 and peak["first_excess"] is None:
                peak["first_excess"] = row["step"]
            if peak["step"] is None or ratio > peak["ratio"]:
                peak.update(step=row["step"], ratio=ratio)
        result[name] = peak
    return result


def main():
    """Execute actual solver steps; partial development runs never report PASS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("cantilever", "localized_helix"))
    parser.add_argument("--segments", type=int)
    parser.add_argument("--axis", type=int, choices=(1, 2), default=1)
    parser.add_argument("--ea-multiplier", type=float, default=1)
    parser.add_argument("--angle", type=float, default=0.0, help="Rotate the cantilever about z [deg]")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pcg-mode", choices=("diagnostic", "production"), default="diagnostic")
    parser.add_argument("--use-cuda-graph", action="store_true")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Save the resumable progress checkpoint every N completed steps",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.progress_every < 1:
        parser.error(f"--progress-every must be a positive step count, got {args.progress_every}")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    source = Path(__file__).resolve().parents[2]
    if Path(newton.__file__).resolve() != source / "newton/__init__.py":
        raise RuntimeError("Benchmark imported Newton outside the tested checkout")
    files = [
        *sorted((source / "newton/_src/solvers/monolithic").glob("*.py")),
        *loaded_reference_modules(),
        Path(__file__).with_name("cable_recipes.json"),
    ]
    receipt = {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "source": str(source),
        "environment": {
            "python": platform.python_version(),
            "warp": wp.__version__,
            "numpy": np.__version__,
            "newton": newton.__file__,
        },
        "sha256": {str(f.relative_to(source)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "status": "INCOMPLETE",
    }
    recipe = Path(__file__).with_name("cable_recipes.json")
    receipt["identity"] = run_identity(newton.__file__, recipe)
    progress = None
    progress_path = args.output / "progress.json"
    receipt_path = args.output / "receipt.json"
    if args.resume:
        previous = json.loads((args.output / "receipt.json").read_text())
        if previous["status"] == "FAIL":
            raise ValueError("A failed experiment cannot be resumed into an acceptance PASS")
        # The progress cadence only decides where a run can be resumed, like the step limit.
        ignored = {"output", "resume", "max_steps", "progress_every"}
        if previous.get("identity") != receipt["identity"] or (
            previous["status"] != "INCOMPLETE" and previous.get("identity_end") != receipt["identity"]
        ):
            raise ValueError("Resume requires identical source identity before and after the previous run")
        if previous["sha256"] != receipt["sha256"] or any(
            previous["arguments"].get(k) != v for k, v in receipt["arguments"].items() if k not in ignored
        ):
            raise ValueError("Resume requires identical source, recipe and execution arguments")
        raw = progress_path.read_bytes()
        progress = json.loads(raw)
        if (
            hashlib.sha256(raw).hexdigest() != previous.get("progress_sha256")
            or progress.get("identity") != receipt["identity"]
        ):
            raise ValueError("Progress was modified or belongs to another source")
        receipt["progress_sha256"] = previous["progress_sha256"]
        if hashlib.sha256((args.output / "progress.npz").read_bytes()).hexdigest() != progress["checkpoint_sha256"]:
            raise ValueError("Progress checkpoint and metadata do not match")
        receipt["resumed_from_step"] = progress["step"]
        if "first_excess" in progress:
            path = args.output / "before-first-excess.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != progress["first_excess"]["sha256"]:
                raise ValueError("Changed first-excess checkpoint")
            receipt["first_excess"] = progress["first_excess"]
        checkpoint_step = RECIPES[args.kind]["checkpoint_step"]
        if progress["step"] >= checkpoint_step:
            checkpoint = {
                "step": checkpoint_step,
                "sha256": hashlib.sha256((args.output / "checkpoint.npz").read_bytes()).hexdigest(),
            }
            checkpoint["restored_state"] = checkpoint_state(
                args.output / "checkpoint.npz", checkpoint_step, args.segments or RECIPES[args.kind]["segments"][-1]
            )
            if progress.get("checkpoint") != checkpoint:
                raise ValueError("Missing or changed benchmark checkpoint")
            receipt["checkpoint"] = checkpoint
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    start = time.perf_counter()
    elapsed = 0.0 if progress is None else progress["seconds"]
    case = None
    try:
        case = CableBenchmark(
            args.kind,
            segments=args.segments,
            axis=args.axis,
            ea_multiplier=args.ea_multiplier,
            angle=args.angle,
            device=args.device,
            pcg_mode=args.pcg_mode,
            use_cuda_graph=args.use_cuda_graph,
            precision=args.precision,
        )
        receipt["precision"] = case.solver.precision.value
        if progress is not None:
            case.solver.load_checkpoint(case.state, args.output / "progress.npz")
            case.steps = progress["step"]
            if case.state._monolithic_coupled.force_generation.numpy()[0] != case.steps:
                raise ValueError("Progress step differs from the restored state")
            case.maximum_residual = progress["maximum_residual"]
            if args.kind == "localized_helix":
                case.balance_history = progress["balance_history"]
                peaks = balance_peaks(case.balance_history, case.recipe["gates"], case.steps)
                for name, peak in peaks.items():
                    if (
                        peak["ratio"] != case.maximum_residual[name + "_excess"]
                        or max(row[name] for row in case.balance_history) != case.maximum_residual[name]
                    ):
                        raise ValueError("Checkpoint and cable balance history disagree")
        for _ in range(max(0, min(args.max_steps or case.total_steps, case.total_steps) - case.steps)):
            case.step()
            if (
                args.kind == "localized_helix"
                and "first_excess" not in receipt
                and any(case.maximum_residual[name + "_excess"] > 1 for name in ("position", "theta"))
            ):
                # The in-place solver retains the exact rollback state until the next step.
                path = args.output / "before-first-excess.npz"
                case.solver.save_checkpoint(case.solver._original, path)
                checkpoint_state(path, case.steps - 1, case.segments)
                receipt["first_excess"] = {"step": case.steps, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            if case.steps == case.recipe["checkpoint_step"]:
                checkpoint = args.output / "checkpoint.npz"
                case.restore_checkpoint(checkpoint)
                history = case.state._monolithic_coupled
                restored = state_digest(
                    case.state.particle_q.numpy(),
                    history.cable_theta.numpy(),
                    history.cable_ref_twist.numpy(),
                    case.segments,
                )
                if restored != checkpoint_state(checkpoint, case.steps, case.segments):
                    raise ValueError("Restored cable state differs from checkpoint")
                receipt["checkpoint"] = {
                    "restored_state": restored,
                    "step": case.steps,
                    "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                }
            if case.steps % args.progress_every == 0:
                checkpoint = args.output / "progress.npz"
                case.solver.save_checkpoint(case.state, checkpoint)
                progress = {
                    "step": case.steps,
                    "seconds": elapsed + time.perf_counter() - start,
                    "maximum_residual": case.maximum_residual,
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                }
                progress["identity"] = run_identity(newton.__file__, recipe)
                if progress["identity"] != receipt["identity"]:
                    raise ValueError("Benchmark source changed before saving progress")
                for key in ("checkpoint", "first_excess"):
                    if key in receipt:
                        progress[key] = receipt[key]
                if args.kind == "localized_helix":
                    progress["balance_history"] = case.balance_history
                raw = (json.dumps(progress, indent=2, allow_nan=False) + "\n").encode()
                progress_path.write_bytes(raw)
                receipt["progress_sha256"] = hashlib.sha256(raw).hexdigest()
                receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
                print(json.dumps({"step": case.steps, "seconds": progress["seconds"]}), flush=True)
        receipt["metrics"] = case.metrics()
        if args.kind == "localized_helix":
            receipt["balance_peaks"] = balance_peaks(case.balance_history, case.recipe["gates"], case.steps)
        if case.steps == case.total_steps:
            if case.segments == case.recipe["segments"][-1]:
                case.check_final()
                receipt["status"] = "EA_SAMPLE" if args.kind == "localized_helix" and args.ea_multiplier < 1 else "PASS"
            else:
                case.check_final(accuracy=False)
                receipt["status"] = "MESH_SAMPLE"
        else:
            receipt["status"] = "PARTIAL"
    except Exception as error:
        receipt["status"] = "FAIL"
        receipt["error"] = str(error)
        if case is not None:
            receipt["metrics"] = case.metrics()
            try:
                checkpoint = args.output / "failed-state.npz"
                case.solver.save_checkpoint(case.state, checkpoint)
                receipt["failed_checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            except Exception as checkpoint_error:
                receipt["checkpoint_error"] = str(checkpoint_error)
        raise
    finally:
        receipt["identity_end"] = end_identity(newton.__file__, recipe)
        receipt["seconds"] = elapsed + time.perf_counter() - start
        if case is not None:
            if args.kind == "localized_helix":
                history = args.output / "balance.json"
                history.write_text(json.dumps(case.balance_history, allow_nan=False) + "\n")
                receipt["balance_sha256"] = hashlib.sha256(history.read_bytes()).hexdigest()
            np.savez_compressed(
                args.output / "final.npz",
                positions=case.state.particle_q.numpy(),
                theta=case.state._monolithic_coupled.cable_theta.numpy(),
                reference_twist=case.state._monolithic_coupled.cable_ref_twist.numpy(),
            )
            receipt["final_sha256"] = hashlib.sha256((args.output / "final.npz").read_bytes()).hexdigest()
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({k: v for k, v in receipt.items() if k not in ("sha256", "error")}), flush=True)


if __name__ == "__main__":
    main()
