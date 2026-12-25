# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen quick regression windows and write per-case receipts and a summary.

Each case imports a snapshot, publishes its window with the recorded controls and
applies frozen gates. A failing or broken case never stops the other cases.
Comparison with earlier runs is diagnostic only and not part of this verdict.
A run with a preconditioner other than the default block Jacobi is diagnostic: its
summary status is DIAGNOSTIC, the gate verdict moves to ``gate_status`` and the run
exits nonzero like a failure. Each receipt records the requested preconditioner and
the one the window's solver reports; a window whose solver reports another one is an
error of its case.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import traceback
from pathlib import Path

from newton._src.solvers.monolithic.preconditioner_api import DEFAULT_METHOD
from newton._src.solvers.monolithic.preconditioner_api import parse_preconditioner as solver_preconditioner
from scripts.monolithic_reference.quick_gates import evaluate
from scripts.monolithic_reference.quick_manifest import PRECISIONS, load_manifest
from scripts.monolithic_reference.retained_assets import ASSET_ROOT
from scripts.monolithic_reference.tet_stress_criteria import parse_preconditioner

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("fixtures") / "quick_cases_v1.json"
SNAPSHOT_ROOT = ASSET_ROOT / "data"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


DEFAULT_PRECONDITIONER = {"method": DEFAULT_METHOD}


def run_case(case, precision, *, device, asset_root, windows, preconditioner=DEFAULT_PRECONDITIONER):
    """Return the receipt of one case at one precision with ``preconditioner`` (a normalized option); another
    method than the default reaches the window as a solver option."""
    from scripts.monolithic_reference.state_snapshots import load_snapshot  # noqa: PLC0415

    receipt = {"id": case["id"], "precision": precision, "scene": case["scene"], "snapshot": case["snapshot"]}
    if precision not in case["gates"]:
        return {**receipt, "status": "NOT_APPLICABLE"}
    diagnostic = preconditioner != DEFAULT_PRECONDITIONER
    receipt.update(preconditioner=preconditioner, solver_preconditioner=None)
    try:
        values, model_values = load_snapshot(asset_root / case["snapshot"]["path"], case["snapshot"]["sha256"])
        window = windows[case["scene"]](
            precision, device, **({"solver_options": {"preconditioner": preconditioner}} if diagnostic else {})
        )
        solver = getattr(window, "solver", None)
        reported = receipt["solver_preconditioner"] = None if solver is None else solver.preconditioner_config
        if reported != preconditioner and (diagnostic or reported is not None):
            raise ValueError(
                f"The {case['scene']} window's solver reports preconditioner {reported}, not {preconditioner}"
            )
        window.start(values, model_values, case["snapshot"]["step"])
        rows = []
        for _ in range(case["steps"]):
            rows.append(window.advance())
            if rows[-1]["publication"] == "HARD_FAILURE":
                break
        gates = evaluate(rows, case["gates"][precision], weight=window.weight, expected_steps=case["steps"])
        status = "PASS" if all(gate["passed"] for gate in gates.values()) else "FAIL"
        # Diagnostic, not a gate: steps that restarted from their start instead of the inertial prediction.
        fallback_steps = [row["step"] for row in rows if row.get("predictor_fallbacks")]
        return {
            **receipt,
            "status": status,
            "gates": gates,
            "predictor_fallbacks": len(fallback_steps),
            "predictor_fallback_steps": fallback_steps,
            "rows": rows,
            "scene_checks": window.scene_checks,
            "import": window.import_report,
        }
    except Exception as error:  # one broken case must not stop the others
        return {
            **receipt,
            "status": "ERROR",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }


def run(
    manifest_path, output, *, precisions, device, asset_root=SNAPSHOT_ROOT, windows=None, only=(), preconditioner=None
):
    """Run every selected case and precision; return the summary written to ``output``/summary.json.

    ``preconditioner`` is the solver option (a method name or a mapping); the default block Jacobi leaves the
    windows' solvers as the frozen recipes build them.
    """
    if windows is None:
        from scripts.monolithic_reference.quick_scenes import WINDOWS as windows  # noqa: PLC0415
    option = solver_preconditioner(parse_preconditioner(preconditioner)).as_dict()
    diagnostic = option != DEFAULT_PRECONDITIONER
    manifest = load_manifest(manifest_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    for case in manifest["cases"]:
        if only and case["id"] not in only:
            continue
        for precision in precisions:
            receipt = run_case(
                case,
                precision,
                device=device,
                asset_root=Path(asset_root),
                windows=windows,
                preconditioner=option,
            )
            path = output / case["id"] / precision / "receipt.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(receipt, indent=2) + "\n")
            names = ("id", "precision", "status", "gates", "error", "predictor_fallbacks", "predictor_fallback_steps")
            entry = {name: receipt.get(name) for name in names}
            cases.append({**entry, "receipt": str(path)})
    summary = {
        "manifest": manifest["path"],
        "manifest_version": manifest["version"],
        "manifest_sha256": manifest["sha256"],
        "commit": _commit(),
        "python": platform.python_version(),
        "precisions": list(precisions),
        "cases": cases,
        "preconditioner": option,
        "status": "PASS" if all(case["status"] in ("PASS", "NOT_APPLICABLE") for case in cases) else "FAIL",
    }
    if diagnostic:
        summary.update(diagnostic=True, gate_status=summary["status"], status="DIAGNOSTIC")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--precision", default="fp64,fp32", help="Comma-separated fp64,fp32")
    parser.add_argument("--case", action="append", default=[], help="Run only these case ids")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--preconditioner",
        help='method name or JSON, e.g. \'{"method": "block_jacobi"}\' (the default); others are diagnostic',
    )
    args = parser.parse_args()
    precisions = tuple(p for p in args.precision.split(",") if p)
    if not precisions or set(precisions) - set(PRECISIONS):
        parser.error("--precision takes fp64, fp32 or both")
    summary = run(
        args.manifest,
        args.output,
        precisions=precisions,
        device=args.device,
        only=set(args.case),
        preconditioner=args.preconditioner,
    )
    cases = [[c["id"], c["precision"], c["status"]] for c in summary["cases"]]
    print(json.dumps({"status": summary["status"], "gate_status": summary.get("gate_status"), "cases": cases}))
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
