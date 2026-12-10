# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""GPU busy fraction, blocking device-to-host copies and launches per step of one quick window under nsys (P10b W0).

    PYTHONPATH=<checkout> python -m scripts.monolithic_reference.perf_nsys capture \\
        --protocol PROTOCOL --item ITEM --checkout CHECKOUT --output EXISTING_DIR

``capture`` runs ``nsys profile`` on the ``inner`` command of this module with the protocol's export settings
(``--cuda-graph-trace``, ``-t``), from ``cuProfilerStart`` to ``cuProfilerStop`` around ``nsys.steps`` steps of
the warmed window, exports SQLite and writes ``nsys.json``. The busy time is the union of kernel, memcpy, memset
and graph-execution intervals inside the CUDA API window; launches count ``cudaGraphLaunch`` and kernel-launch API
calls. The SQLite export is deleted after the analysis; the ``.nsys-rep`` stays. nsys adds overhead, so the wall
time here is not a timing result; the busy fraction and the counts are what this records. With graph-level tracing
an executing graph counts as busy for its whole span, idle gaps inside it included, so the busy fraction is an
upper bound; copies inside graphs are not counted as D2H.
"""

import argparse
import ctypes
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

SCHEMA = "p10b-perf-nsys/1"
TOOL = Path(__file__).resolve()
COPY_D2H = 2
ACTIVITY_TABLES = (
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
    "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def union_ms(intervals):
    """Total length of the union of [start, end) intervals in ns, as ms."""
    total, current = 0, None
    for start, end in sorted(intervals):
        if current is None:
            current = [start, end]
        elif start <= current[1]:
            current[1] = max(current[1], end)
        else:
            total += current[1] - current[0]
            current = [start, end]
    if current is not None:
        total += current[1] - current[0]
    return total / 1e6


def analyze(path, steps):
    """Busy fraction, copies and launches from an nsys SQLite export."""
    db = sqlite3.connect(path)
    tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        raise ValueError(f"{path} has no CUDA API records")
    t0, t1 = db.execute("select min(start), max(end) from CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()
    intervals = []
    for table in ACTIVITY_TABLES:
        if table in tables:
            intervals += db.execute(
                f"select max(start, ?), min(end, ?) from {table} where end > ? and start < ?", (t0, t1, t0, t1)
            ).fetchall()
    busy = union_ms(intervals)
    span = (t1 - t0) / 1e6
    d2h = 0
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        d2h = db.execute(
            "select count(*) from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind = ? and start >= ? and start < ?",
            (COPY_D2H, t0, t1),
        ).fetchone()[0]
    names = dict(db.execute("select id, value from StringIds")) if "StringIds" in tables else {}
    api = {}
    for name_id, count in db.execute("select nameId, count(*) from CUPTI_ACTIVITY_KIND_RUNTIME group by nameId"):
        api[names.get(name_id, str(name_id))] = count
    graph_launches = sum(c for n, c in api.items() if n.startswith("cudaGraphLaunch") or n.startswith("cuGraphLaunch"))
    kernel_launches = sum(c for n, c in api.items() if n.startswith(("cuLaunchKernel", "cudaLaunchKernel")))
    return {
        "api_span_ms": span,
        "gpu_busy_ms": busy,
        "gpu_busy_fraction": busy / span if span else None,
        "gpu_busy_ms_per_step": busy / steps,
        "d2h_per_step": d2h / steps,
        "graph_launches_per_step": graph_launches / steps,
        "kernel_launches_per_step": kernel_launches / steps,
        "api_calls": api,
    }


def inner(protocol, item, result_path):
    import warp as wp  # noqa: PLC0415

    from scripts.monolithic_reference.quick_manifest import load_manifest  # noqa: PLC0415
    from scripts.monolithic_reference.quick_scenes import WINDOWS  # noqa: PLC0415
    from scripts.monolithic_reference.run_quick_regression import MANIFEST, SNAPSHOT_ROOT  # noqa: PLC0415
    from scripts.monolithic_reference.state_snapshots import load_snapshot  # noqa: PLC0415

    spec = protocol["items"][item]
    steps = protocol["nsys"]["steps"]
    case = next(c for c in load_manifest(MANIFEST)["cases"] if c["id"] == spec["case"])
    if steps > case["steps"]:
        raise ValueError(f"nsys steps {steps} exceed the window's {case['steps']}")
    values, model_values = load_snapshot(SNAPSHOT_ROOT / case["snapshot"]["path"], case["snapshot"]["sha256"])
    window = WINDOWS[case["scene"]](spec["precision"], "cuda:0")
    start = case["snapshot"]["step"]
    window.start(values, model_values, start)
    for _ in range(case["steps"]):
        window.advance()
    window.start(values, model_values, start)
    device = window.solver.model.device
    cuda = ctypes.CDLL("libcuda.so.1")
    wp.synchronize_device(device)
    cuda.cuProfilerStart()
    begin = time.perf_counter()
    newton = 0
    rolled_back = 0
    for _ in range(steps):
        window._control(window.steps + 1)
        window.solver.step(window.state, window.state, window.control, dt=window.dt)
        stats = window.solver.last_stats
        newton += stats.nonlinear_iterations
        if stats.rolled_back:
            rolled_back += 1  # as in quick_scenes' advance: the control program does not move on
        else:
            window.steps += 1
    wp.synchronize_device(device)
    elapsed = time.perf_counter() - begin
    cuda.cuProfilerStop()
    Path(result_path).write_text(
        json.dumps({"steps": steps, "wall_s": elapsed, "newton": newton, "rolled_back": rolled_back}) + "\n"
    )


def capture(protocol_path, item, checkout, output):
    from scripts.monolithic_reference.perf_sample import source_hashes  # noqa: PLC0415

    before = source_hashes(checkout)
    protocol = json.loads(Path(protocol_path).read_text())
    settings = protocol["nsys"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report, inner_result = output / "nsys", output / "nsys-inner.json"
    command = [
        "nsys",
        "profile",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        f"--cuda-graph-trace={settings['cuda_graph_trace']}",
        "-t",
        settings["trace"],
        "--force-overwrite",
        "true",
        "-o",
        str(report),
        sys.executable,
        "-B",
        "-m",
        "scripts.monolithic_reference.perf_nsys",
        "inner",
        "--protocol",
        str(Path(protocol_path).resolve()),
        "--item",
        item,
        "--result",
        str(inner_result),
    ]
    env = dict(os.environ, PYTHONPATH=str(Path(checkout).resolve()))
    with open(output / "nsys.log", "w") as log:
        code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    if not inner_result.is_file():
        raise RuntimeError(f"the profiled window did not finish (nsys exit {code}); see {output / 'nsys.log'}")
    measured = json.loads(inner_result.read_text())
    sqlite = output / "nsys.sqlite"
    subprocess.run(
        [
            "nsys",
            "export",
            "--type",
            "sqlite",
            "--force-overwrite",
            "true",
            "-o",
            str(sqlite),
            str(report) + ".nsys-rep",
        ],
        check=True,
        capture_output=True,
    )
    result = analyze(sqlite, measured["steps"])
    sqlite.unlink()
    from scripts.monolithic_reference.perf_sample import identity  # noqa: PLC0415

    result.update(
        schema=SCHEMA,
        item=item,
        identity=identity(checkout),
        source_unchanged=before == source_hashes(checkout),
        rolled_back=measured["rolled_back"],
        tool_sha256=sha256(TOOL),
        protocol_sha256=sha256(protocol_path),
        settings=settings,
        wall_ms_per_step_under_nsys=1000.0 * measured["wall_s"] / measured["steps"],
        newton_per_step=measured["newton"] / measured["steps"],
    )
    (output / "nsys.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--protocol", type=Path, required=True)
    c.add_argument("--item", required=True)
    c.add_argument("--checkout", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    i = sub.add_parser("inner")
    i.add_argument("--protocol", type=Path, required=True)
    i.add_argument("--item", required=True)
    i.add_argument("--result", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "inner":
        inner(json.loads(args.protocol.read_text()), args.item, args.result)
        return 0
    result = capture(args.protocol, args.item, args.checkout, args.output)
    print(json.dumps({k: result[k] for k in ("item", "gpu_busy_fraction", "d2h_per_step", "graph_launches_per_step")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
