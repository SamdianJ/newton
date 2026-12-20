# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Where the step time of the rigid contact-cost cases goes (spike S-008). Run on an idle GPU.

    python -m scripts.monolithic_reference.rigid_cost_breakdown --output NEW_DIR [--precision fp32] CASE ...

Ported from the 2026-12-18 baseline tool (experiment branch ``e67fff61``) onto ``rigid_perf_cases``. Per case
(``rigid_perf_cases.CASES``): a warm-up window, an uninstrumented timed window (per-step wall time, iteration
counts, and the candidate and pool counts read after each step outside the timed region), then an instrumented
window under ``SolverProfiler`` with the perf protocol's breakdown scopes. Every window starts from a new state at
t = 0 and stops after a rolled-back step. Instrumented times attribute cost and are not a timing result: a scope's
host time includes waits for GPU work queued before it.

The tool refuses a ``newton`` imported from outside its own checkout and a checkout with uncommitted changes under
``newton/`` or ``scripts/``; each case file records ``profiling.provenance()`` (commit, source hashes, versions,
GPU) and the precision.
"""

import argparse
import gc
import json
import subprocess
import time
import traceback
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import warp as wp

from scripts.monolithic_reference import rigid_perf_cases
from scripts.monolithic_reference.perf_breakdown import read_counter, scope_patches
from scripts.monolithic_reference.profiling import ROOT, SolverProfiler, provenance

SCHEMA = "s008-rigid-cost/1"
DEVICE = "cuda:0"
SCOPES = [
    ["problem", "evaluate", "evaluate.tangent|evaluate.residual"],
    ["problem", "refresh", "candidate_refresh"],
    ["problem", "assess", "assess"],
    ["problem", "domain", "domain"],
    ["problem", "trial_metrics", "trial_metrics"],
    ["iteration", "solve_direction", "solve_direction"],
]


def checkout_status():
    """Porcelain status of ``newton/`` and ``scripts/`` in this tool's checkout (tracked files only)."""
    return subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", "newton", "scripts"], cwd=ROOT, text=True
    ).strip()


def run_window(run, *, timed):
    """One window from t = 0; per step the wall time and work, and when ``timed`` the candidate and pool counts."""
    solver = run.solver
    run.reset()
    rows = []
    for i in range(1, run.steps + 1):
        wp.synchronize_device(solver.model.device)
        start = time.perf_counter()
        run.step()
        wp.synchronize_device(solver.model.device)
        ms = (time.perf_counter() - start) * 1000
        st = solver.last_stats
        row = {
            "step": i,
            "ms": ms,
            "publication": st.variational["publication_status"],
            "reason": st.failure_reason,
            "newton": int(st.nonlinear_iterations),
            "trials": int(st.line_search_iterations),
            "pcg": int(st.linear_iterations),
            "assemblies": int(st.matrix_assembly_count),
        }
        if timed and not st.rolled_back:
            contact = solver._contact
            if solver._contact_spatial:
                row["candidates"] = contact.spatial_diagnostics()["candidates"]
            if solver._contact_pool:
                row["pool"] = {
                    k: v for k, v in contact.evaluation_diagnostics().items() if isinstance(v, (int, float, bool))
                }
        rows.append(row)
        if st.rolled_back:
            break
    return rows


def measure(case, precision):
    run = rigid_perf_cases.build(case, DEVICE, precision, graph=True)
    solver = run.solver
    info = {
        "samples": int(solver._contact.count),
        "candidate_capacity": getattr(solver._contact, "candidate_capacity", None),
        "spatial": bool(solver._contact_spatial),
        "pool": bool(solver._contact_pool),
        "dt": run.dt,
        "steps": run.steps,
    }
    run_window(run, timed=False)  # warm-up: compilation and graph capture
    timed = run_window(run, timed=True)
    profiler, calls, reads = SolverProfiler(solver), Counter(), Counter()
    with ExitStack() as stack:
        for p in scope_patches(solver, SCOPES, profiler, calls):
            stack.enter_context(p)
        for p in read_counter(profiler, reads):
            stack.enter_context(p)
        wp.synchronize_device(solver.model.device)
        begin = time.perf_counter()
        with profiler:
            instrumented = run_window(run, timed=False)
        wp.synchronize_device(solver.model.device)
        seconds = time.perf_counter() - begin
    n = max(len(instrumented), 1)
    phases = {
        name: {
            "inclusive_ms": m["host_ms"]["inclusive"] / n,
            "self_ms": m["host_ms"]["self"] / n,
            "calls": m["calls"] / n,
            "gpu_interval_ms": m["gpu_interval_ms"]["inclusive"] / n,
            "gpu_self_ms": m["gpu_interval_ms"]["self"] / n,
        }
        for name, m in profiler.report()["modules"].items()
    }
    ms = np.array([r["ms"] for r in timed])
    candidates = [r["candidates"] for r in timed if "candidates" in r]
    summary = {
        "completed": len(timed),
        "counts": Counter(r["publication"] for r in timed),
        "ms_mean": float(ms.mean()),
        "ms_median": float(np.median(ms)),
        "ms_p95": float(np.percentile(ms, 95)),
        **{k: float(np.mean([r[k] for r in timed])) for k in ("newton", "trials", "pcg", "assemblies")},
        "candidates_mean": float(np.mean(candidates)) if candidates else None,
        "candidates_max": max(candidates, default=None),
        "instrumented_ms_per_step": 1000 * seconds / n,
        "reads_per_step": sum(reads.values()) / n,
        "calls_per_step": {k: v / n for k, v in calls.items()},
    }
    return {"info": info, "summary": summary, "phases": phases, "rows": timed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases", nargs="+", choices=rigid_perf_cases.CASES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    args = parser.parse_args(argv)
    status = checkout_status()
    if status:
        raise RuntimeError(f"Commit the tested checkout first; uncommitted changes:\n{status}")
    source = provenance()  # raises for a newton import from another checkout
    args.output.mkdir(parents=True, exist_ok=False)
    failed = False
    for case in args.cases:
        result = {"schema": SCHEMA, "case": case, "precision": args.precision, "provenance": source}
        print("start", case, flush=True)
        try:
            gc.collect()
            with wp.ScopedDevice(DEVICE):
                result.update(measure(case, args.precision))
            s = result["summary"]
            print(
                case, result["info"]["samples"], s["completed"], dict(s["counts"]), round(s["ms_mean"], 2), flush=True
            )
        except Exception:
            failed = True
            result["error"] = traceback.format_exc()
            print(result["error"], flush=True)
        result["source_unchanged"] = provenance()["source_hashes"] == source["source_hashes"]
        (args.output / f"{case}.json").write_text(json.dumps(result, allow_nan=False, default=float) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
