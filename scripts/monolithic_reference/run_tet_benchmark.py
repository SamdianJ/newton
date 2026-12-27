# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one closed-form tet experiment, or summarize a complete recipe matrix.

``case`` executes real solver steps and writes an auditable receipt; truncated
runs are PARTIAL. Every step the solver ran also writes one row of its Stats
counters to ``steps.jsonl`` (the step that raised included), and the receipt sums
them in ``counters``: measurement only, no gate reads them. ``summarize`` applies
the mesh-convergence and mass-bias gates to one same-source receipt per expected
case. A PROPOSED recipe never yields PASS.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.preconditioner_api import parse_preconditioner as solver_preconditioner

from .cloth_contact_run import _plain
from .run_tet_contact import step_row
from .tet_benchmarks import DEFAULT_PRECONDITIONER, KINDS, RECIPES, TetBenchmark, qualify_matrix
from .tet_stress_criteria import parse_preconditioner

COUNTERS = ("nonlinear_iterations", "linear_iterations", "non_positive_curvature")

SOURCE = Path(__file__).resolve().parents[2]


def _generation(solver):
    stats = solver.last_stats
    return -1 if stats is None else stats.step_generation


def _step_record(stats, step):
    """One steps.jsonl row: the step's status, the method that ran and its Stats counters."""
    row = {"step": step, "status": stats.status, "failure_reason": stats.failure_reason, "converged": stats.converged}
    row["preconditioner_kind"] = stats.preconditioner_kind
    row.update(step_row(stats))
    return row


def source_hashes():
    files = [
        *sorted((SOURCE / "newton/_src/solvers/monolithic").glob("*.py")),
        *(Path(__file__).with_name(name) for name in ("run_tet_benchmark.py", "tet_benchmarks.py", "tet_analytic.py")),
        *(Path(__file__).with_name(name) for name in ("tet_oracle.py", "tet_recipes.json")),
    ]
    return {str(f.relative_to(SOURCE)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def run_case(args):
    """Advance one experiment through the public solver and record the single-case gates.

    A preconditioner other than block Jacobi marks the receipt diagnostic; its matrix never passes.
    """
    preconditioner = solver_preconditioner(parse_preconditioner(args.preconditioner)).as_dict()
    args.output.mkdir(parents=True, exist_ok=False)
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError("Benchmark imported Newton outside the tested checkout")
    receipt = {
        "kind": args.kind,
        "case": args.case,
        "cells": args.cells,
        "material_model": args.material_model,
        "mass_mode": args.mass_mode,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"},
        "recipe_status": RECIPES["status"],
        "environment": {
            "python": platform.python_version(),
            "warp": wp.__version__,
            "numpy": np.__version__,
            "newton": newton.__file__,
        },
        "sha256": source_hashes(),
        "preconditioner": preconditioner,
        "diagnostic": preconditioner != DEFAULT_PRECONDITIONER,
        "status": "INCOMPLETE",
    }
    start, case, rows = time.perf_counter(), None, []
    try:
        case = TetBenchmark(
            args.kind,
            case=args.case,
            cells=args.cells,
            material_model=args.material_model,
            mass_mode=args.mass_mode,
            device=args.device,
            pcg_mode=args.pcg_mode,
            use_cuda_graph=args.use_cuda_graph,
            precision=args.precision,
            preconditioner=None if preconditioner == DEFAULT_PRECONDITIONER else preconditioner,
        )
        if case.solver.preconditioner_config != preconditioner:
            raise RuntimeError(f"The solver reports {case.solver.preconditioner_config}, not {preconditioner}")
        receipt["cells"] = list(case.cells)
        receipt["precision"] = case.solver.precision.value
        for step in range(1, min(args.max_steps or case.total_steps, case.total_steps) + 1):
            previous = _generation(case.solver)
            try:
                case.step()
            finally:
                if case.solver.last_stats is not None and _generation(case.solver) > previous:
                    rows.append(_step_record(case.solver.last_stats, step))
        result = case.check_final()
        receipt["metrics"] = result["metrics"]
        receipt["status"] = result["status"] if case.steps == case.total_steps else "PARTIAL"
    except Exception as error:
        receipt["status"] = "FAIL"
        receipt["error"] = str(error)
        raise
    finally:
        receipt["seconds"] = time.perf_counter() - start
        receipt["counters"] = {
            "steps": len(rows),
            **{name: sum(int(r.get(name) or 0) for r in rows) for name in COUNTERS},
        }
        (args.output / "steps.jsonl").write_text("".join(json.dumps(_plain(r)) + "\n" for r in rows))
        if case is not None:
            np.savez_compressed(
                args.output / "final.npz",
                positions=case.state.particle_q.numpy(),
                history=np.asarray(case.history),
            )
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({k: v for k, v in receipt.items() if k not in ("sha256", "error")}), flush=True)


def summarize(args):
    """Collect every receipt under the input directory and apply the matrix gates."""
    receipts = [json.loads(path.read_text()) for path in sorted(args.input.rglob("receipt.json"))]
    receipts = [r for r in receipts if r["kind"] == args.kind]
    result = qualify_matrix(args.kind, receipts, recipe_status=RECIPES["status"])
    result.update(kind=args.kind, recipe_status=RECIPES["status"], receipts=len(receipts))
    (args.input / f"{args.kind}-matrix.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return int(result["status"] not in ("PASS", "PARTIAL"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    case = commands.add_parser("case", help="Run one experiment")
    case.add_argument("kind", choices=KINDS)
    case.add_argument("--case", choices=sorted(RECIPES["patch"]["cases"]))
    case.add_argument("--cells", type=int, nargs=3)
    case.add_argument("--material-model", default="smith_log_stabilized")
    case.add_argument("--mass-mode", default="consistent")
    case.add_argument("--device", default="cpu")
    case.add_argument("--pcg-mode", choices=("diagnostic", "production"), default="diagnostic")
    case.add_argument("--use-cuda-graph", action="store_true")
    case.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    case.add_argument(
        "--preconditioner",
        help='method name or JSON, e.g. \'{"method": "block_jacobi"}\' (the default); others are diagnostic',
    )
    case.add_argument("--max-steps", type=int)
    case.add_argument("--output", type=Path, required=True)
    case.set_defaults(func=run_case)
    matrix = commands.add_parser("summarize", help="Apply the matrix gates to collected receipts")
    matrix.add_argument("kind", choices=KINDS)
    matrix.add_argument("--input", type=Path, required=True)
    matrix.set_defaults(func=summarize)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
