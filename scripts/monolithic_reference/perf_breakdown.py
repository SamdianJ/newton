# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Uninstrumented step time and instrumented phase breakdown of one frozen quick window (P10b W0, from M1).

    PYTHONPATH=<checkout> python -m scripts.monolithic_reference.perf_breakdown \\
        --protocol PROTOCOL --item ITEM --checkout CHECKOUT --output NEW_DIR

1. Uninstrumented: the checkout's ``benchmark_robot_windows.run`` (a whole warm-up window, then the timed window).
2. Instrumented: a fresh window, one warm-up pass, then the same window under ``SolverProfiler`` plus the
   protocol's ``breakdown_scopes`` (owner, method, label; ``evaluate`` is split into the evaluations of iterates,
   ``evaluate.tangent``, and all others, also those of trials that build tangents). A scope whose owner has no such
   method raises: a renamed function is never skipped silently. Blocking reads (``wp.array.numpy`` of a device
   array) are counted per innermost scope while a step runs.

Instrumented times attribute cost and are not the timing result: a scope's host self time includes waiting for
GPU work queued before it, because the profiler does not synchronize at scope boundaries.
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

SCHEMA = "p10b-perf-breakdown/1"
TOOL = Path(__file__).resolve()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def owners(solver):
    from newton._src.solvers.monolithic import iteration  # noqa: PLC0415

    return {"problem": solver._problem, "iteration": iteration}


def scope_patches(solver, scopes, profiler, calls):
    """Patches for the protocol's scopes; raises when a scope names a missing method."""
    table = owners(solver)
    patches = []
    for owner_name, method, label in scopes:
        owner = table.get(owner_name)
        if owner is None or not callable(getattr(owner, method, None)):
            raise AttributeError(f"breakdown scope {owner_name}.{method} does not exist in this checkout")
        original = getattr(owner, method)
        if label == "evaluate.tangent|evaluate.residual":

            def tag(*args, **kwargs):
                # The evaluations of iterates against those of trials, which may build tangents too.
                iterate = kwargs.get("iterate")
                iterate = kwargs.get("build_tangent") if iterate is None else iterate
                return "evaluate.tangent" if iterate else "evaluate.residual"
        else:

            def tag(*args, _label=label, **kwargs):
                return _label

        def wrapper(*args, _original=original, _tag=tag, **kwargs):
            name = _tag(*args, **kwargs)
            calls[name] += 1
            with profiler.scope(name):
                return _original(*args, **kwargs)

        patches.append(patch.object(owner, method, wrapper))
    return patches


def read_counter(profiler, reads):
    """Count blocking reads per innermost profiler scope while a step runs: ``numpy()`` of a device array, and a
    ``wp.copy`` from a device array into host memory (a pinned staging copy is still a read)."""
    numpy_original, copy_original = wp.array.numpy, wp.copy

    def numpy(self, *args, **kwargs):
        if profiler.stack and self.device is not None and self.device.is_cuda:
            reads[profiler.stack[-1]["name"]] += 1
        return numpy_original(self, *args, **kwargs)

    def copy(dest, src, *args, **kwargs):
        if profiler.stack and getattr(src, "device", None) is not None and src.device.is_cuda:
            if getattr(dest, "device", None) is not None and not dest.device.is_cuda:
                reads[profiler.stack[-1]["name"]] += 1
        return copy_original(dest, src, *args, **kwargs)

    return [patch.object(wp.array, "numpy", numpy), patch.object(wp, "copy", copy)]


def instrumented(case, precision, scopes):
    from scripts.monolithic_reference.benchmark_workload import check_gpu_idle  # noqa: PLC0415
    from scripts.monolithic_reference.profiling import SolverProfiler, capture_count  # noqa: PLC0415
    from scripts.monolithic_reference.quick_scenes import WINDOWS  # noqa: PLC0415
    from scripts.monolithic_reference.run_quick_regression import SNAPSHOT_ROOT  # noqa: PLC0415
    from scripts.monolithic_reference.state_snapshots import load_snapshot  # noqa: PLC0415

    values, model_values = load_snapshot(SNAPSHOT_ROOT / case["snapshot"]["path"], case["snapshot"]["sha256"])
    window = WINDOWS[case["scene"]](precision, "cuda:0")
    solver, steps, start = window.solver, case["steps"], case["snapshot"]["step"]
    window.start(values, model_values, start)
    for _ in range(steps):
        window.advance()
    wp.synchronize_device(solver.model.device)
    check_gpu_idle(solver.model.device)
    window.start(values, model_values, start)
    profiler, calls, reads, rows = SolverProfiler(solver), Counter(), Counter(), []
    with ExitStack() as stack:
        for p in scope_patches(solver, scopes, profiler, calls):
            stack.enter_context(p)
        for p in read_counter(profiler, reads):
            stack.enter_context(p)
        captures = capture_count(solver)
        wp.synchronize_device(solver.model.device)
        begin = time.perf_counter()
        with profiler:
            for _ in range(steps):
                row = window.advance()
                stats = solver.last_stats
                row.update(
                    pcg=int(stats.linear_iterations),
                    trials=int(stats.line_search_iterations),
                    assemblies=int(stats.matrix_assembly_count),
                )
                rows.append(row)
        wp.synchronize_device(solver.model.device)
        elapsed = time.perf_counter() - begin
    check_gpu_idle(solver.model.device)
    report = profiler.report()
    return {
        "seconds": elapsed,
        "captures": capture_count(solver) - captures,
        "calls": dict(calls),
        "reads": dict(reads),
        "modules": report["modules"],
        "rows": rows,
    }


def summarize(item, uninstrumented, instrumented_result, steps):
    """Per-step phase costs (instrumented host wall, inclusive and self) and per-step work and reads."""
    modules = instrumented_result["modules"]
    phases = {
        name: {
            "inclusive_ms": m["host_ms"]["inclusive"] / steps,
            "self_ms": m["host_ms"]["self"] / steps,
            "calls": m["calls"] / steps,
            "gpu_interval_self_ms": m["gpu_interval_ms"]["self"] / steps if "gpu_interval_ms" in m else None,
        }
        for name, m in modules.items()
    }
    rows = instrumented_result["rows"]
    return {
        "item": item,
        "uninstrumented_ms_per_step": 1000.0 * uninstrumented["total_seconds"] / steps,
        "uninstrumented_median_ms": uninstrumented["median_ms"],
        "instrumented_ms_per_step": 1000.0 * instrumented_result["seconds"] / steps,
        "phases": phases,
        "reads_per_step": {
            "total": sum(instrumented_result["reads"].values()) / steps,
            **{k: v / steps for k, v in instrumented_result["reads"].items()},
        },
        "assemblies_per_step": float(np.mean([r["assemblies"] for r in rows])),
        "newton_per_step": float(np.mean([r["newton"] for r in rows])),
        "pcg_per_step": float(np.mean([r["pcg"] for r in rows])),
        "trials_per_step": float(np.mean([r["trials"] for r in rows])),
        "calls_per_step": {k: v / steps for k, v in instrumented_result["calls"].items()},
        "captures_instrumented": instrumented_result["captures"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--item", required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from scripts.monolithic_reference.benchmark_robot_windows import run  # noqa: PLC0415
    from scripts.monolithic_reference.perf_sample import identity, source_hashes  # noqa: PLC0415
    from scripts.monolithic_reference.quick_manifest import load_manifest  # noqa: PLC0415
    from scripts.monolithic_reference.run_quick_regression import MANIFEST  # noqa: PLC0415

    protocol = json.loads(args.protocol.read_text())
    spec = protocol["items"][args.item]
    if spec["kind"] != "quick":
        raise ValueError("the breakdown covers quick windows only")
    scopes = protocol["breakdown_scopes"]
    args.output.mkdir(parents=True, exist_ok=False)
    who = identity(args.checkout)
    before = source_hashes(args.checkout)
    case = next(c for c in load_manifest(MANIFEST)["cases"] if c["id"] == spec["case"])
    bench = run(args.output / "uninstrumented", precision=spec["precision"], device="cuda:0", only=(spec["case"],))
    window = bench["cases"][0]
    if "samples" not in window:
        raise RuntimeError(window.get("error"))
    measured = next(s for s in window["samples"] if s["phase"] == "measured")
    result = instrumented(case, spec["precision"], scopes)
    summary = summarize(args.item, measured, result, case["steps"])
    summary.update(
        schema=SCHEMA,
        tool_sha256=sha256(TOOL),
        scopes_sha256=hashlib.sha256(json.dumps(scopes).encode()).hexdigest(),
        missing_scopes=[],
        source_unchanged=before == source_hashes(args.checkout),
        protocol_sha256=sha256(args.protocol),
        precision=spec["precision"],
        gates=window["status"],
        identity=who,
        measurement="instrumented phases are host wall per step and include waits for queued GPU work",
    )
    (args.output / "breakdown.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    (args.output / "instrumented.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(
        json.dumps(
            {k: summary[k] for k in ("item", "uninstrumented_ms_per_step", "newton_per_step", "assemblies_per_step")}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
