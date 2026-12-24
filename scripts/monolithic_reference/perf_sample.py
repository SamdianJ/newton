# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""One timing sample of one protocol item in this process (P10b W0); ``perf_paired`` starts one process per sample.

    PYTHONPATH=<checkout> python -m scripts.monolithic_reference.perf_sample \\
        --protocol PROTOCOL --item ITEM --checkout CHECKOUT --side A|B --output SAMPLE.json [--delay-ms MS]

Run from a directory outside both checkouts. ``newton`` and the existing scene and timing modules then import from
``CHECKOUT``; this file, absent from an older checkout, resolves into the tool's worktree through the namespace
package. The sample refuses a ``newton`` import from anywhere else.

A ``quick`` item calls the checkout's own ``benchmark_robot_windows.run``: a whole warm-up window, then the same
window timed from the frozen snapshot, with the frozen gates of both phases. A ``pr_e2e`` item runs the checkout's
``run_pr_e2e.run_case`` twice in this process, the first run as warm-up, and times the second by synchronized
``SolverMonolithic.step`` calls. A ``rigid`` item (spike S-008) builds a ``rigid_perf_cases`` case, runs a whole
warm-up window and times the same window from t = 0 on the same solver, with completion as its gate
(``run_rigid``). A ``cloth`` item (stage P13) does the same with a ``cloth_perf_cases`` case. All kinds record the
GPU-idle query, temperature, clocks and power at every phase boundary and the Warp module builds of each phase.
``--delay-ms`` sleeps inside every timed step: the timing negative control, never an acceptance sample.

The step time of this host-bound solver also moves with CPU work that ``nvidia-smi`` does not show. Each phase end
records the CPU the rest of the machine used during the phase (``foreign_cpu``): the total in cores from
``/proc/stat`` and every process that used at least ``CPU_LIST_CORES``. ``cpu_offenders`` applies the protocol's
``cpu_contention`` limits to it; the runner discards a sample over them and the verdict refuses one kept.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

SCHEMA = "p10b-perf-sample/1"
TOOL = Path(__file__).resolve()

#: Modules that build and time the scenes; perf_acceptance requires them byte-identical on both sides.
SCENE_MODULES = (
    "benchmark_robot_windows",
    "benchmark_workload",
    "quick_scenes",
    "quick_gates",
    "quick_manifest",
    "state_snapshots",
    "profiling",
    "retained_assets",
    "run_pr_e2e",
    "rigid_perf_cases",
    "rigid_scenes",
    "rigid_stack_scene",
    "cloth_perf_cases",
    "run_cloth_stack",
    "run_cloth_hang",
    "run_cloth_contact",
    "cloth_contact_run",
    "cloth_contact_method",
    "material_recipes",
)
ENV_FLAGS = ("CUDA_LAUNCH_BLOCKING", "WARP_CACHE_PATH", "CUDA_VISIBLE_DEVICES", "PYTHONPATH")
#: Environment variables that can change timing; every one with these prefixes is recorded.
ENV_PREFIXES = ("CUDA_", "WARP_", "OMP_", "MKL_", "OPENBLAS_", "NVIDIA_", "PYTHON")
WARP_FLAGS = ("mode", "verify_cuda", "verify_fp", "lineinfo", "max_unroll", "cache_kernels")
GPU_QUERY = "name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate"
#: Processes that used at least this many cores during a phase are listed by name in the sample.
CPU_LIST_CORES = 0.05
CLOCK_TICKS = os.sysconf("SC_CLK_TCK")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gpu_state():
    """Compute processes on the GPU (other than this one) and its temperature, clocks and power."""
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
    )
    others = [line.strip() for line in apps.splitlines() if line.strip() and int(line.split(",")[0]) != os.getpid()]
    values = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"], text=True
    ).splitlines()[0]
    fields = dict(zip(GPU_QUERY.split(","), (v.strip() for v in values.split(",")), strict=True))
    return {"time": time.time(), "other_compute_apps": others, **fields}


def cpu_ticks():
    """Busy CPU ticks of the machine (user, nice, system, irq, softirq, steal) and of every process, by pid."""
    with open("/proc/stat") as stat:
        values = [int(v) for v in stat.readline().split()[1:]]
    processes = {}
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            text = Path(entry.path, "stat").read_text()
        except OSError:
            continue  # the process exited during the scan
        fields = text[text.rindex(")") + 2 :].split()
        processes[int(entry.name)] = (text[text.index("(") + 1 : text.rindex(")")], int(fields[11]) + int(fields[12]))
    return {"time": time.time(), "busy": sum(values[i] for i in (0, 1, 2, 5, 6, 7)), "processes": processes}


def foreign_cpu(start, end, pid):
    """CPU used by everything but process ``pid`` between two ``cpu_ticks`` scans, in cores.

    ``total`` comes from the machine counters and so includes processes that started and ended in between; the
    listed processes are those alive at the end that used at least ``CPU_LIST_CORES``. A pid reused by another
    program counts from zero."""
    ticks = (end["time"] - start["time"]) * CLOCK_TICKS
    if ticks <= 0:
        raise ValueError(f"CPU scans are not in time order: {start['time']} then {end['time']}")

    def used(p, name, value):
        name_before, before = start["processes"].get(p, (None, 0))
        return value - before if name_before == name and value >= before else value

    own = used(pid, *end["processes"].get(pid, (None, 0)))
    listed = []
    for p, (name, value) in end["processes"].items():
        cores = used(p, name, value) / ticks
        if p != pid and cores >= CPU_LIST_CORES:
            try:
                command = Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                command = ""
            listed.append({"pid": p, "name": name, "cores": round(cores, 3), "command": command.strip()[:200]})
    listed.sort(key=lambda x: -x["cores"])
    return {
        "seconds": end["time"] - start["time"],
        "total_cores": round((end["busy"] - start["busy"] - own) / ticks, 3),
        "processes": listed,
    }


def cpu_offenders(window, limits):
    """The foreign CPU use of a phase over the protocol's ``cpu_contention`` limits, as messages (empty: quiet).

    ``limits``: ``total_max_cores`` for the whole machine; ``process_max_cores`` for any one process, except the
    desktop processes named in ``steady``, which count only in the total."""
    if not window or "total_cores" not in window:
        return ["foreign CPU use not recorded"]
    found = []
    if window["total_cores"] > limits["total_max_cores"]:
        found.append(f"cpu: the rest of the machine used {window['total_cores']} cores")
    steady = set(limits.get("steady", ()))
    for entry in window["processes"]:
        if entry["name"] not in steady and entry["cores"] > limits["process_max_cores"]:
            found.append(f"cpu: {entry['pid']} {entry['name']} used {entry['cores']} cores ({entry['command'][:80]})")
    return found


def boundary(counter, boundaries):
    """Append a phase boundary: builds, GPU state and a CPU scan; a phase end also gets the phase's foreign CPU."""
    mark = {"builds": counter.count, **gpu_state(), "cpu": cpu_ticks()}
    if len(boundaries) % 2:
        mark["foreign_cpu"] = foreign_cpu(boundaries[-1]["cpu"], mark["cpu"], os.getpid())
    boundaries.append(mark)


def compact(boundaries):
    """Keep the machine counters of each CPU scan, drop the per-process table."""
    for mark in boundaries:
        if "cpu" in mark:
            mark["cpu"] = {k: v for k, v in mark["cpu"].items() if k != "processes"}


class BuildCounter:
    """Count Warp module builds (CPU and CUDA) while installed."""

    def __init__(self):
        self.count = 0

    def install(self):
        import warp._src.build as build  # noqa: PLC0415

        patches = []
        for name in ("build_cpu", "build_cuda"):
            original = getattr(build, name)

            def counted(*args, _original=original, **kwargs):
                self.count += 1
                return _original(*args, **kwargs)

            patches.append(patch.object(build, name, counted))
        return patches


def _git(root, *command):
    try:
        return subprocess.check_output(["git", *command], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hashes(root):
    """sha256 of the solver, the reference scripts and the Monolithic examples of a checkout."""
    root = Path(root)
    paths = sorted((root / "newton/_src/solvers/monolithic").glob("*.py"))
    paths += sorted((root / "scripts/monolithic_reference").glob("*.py"))
    paths += sorted((root / "newton/examples/softbody").glob("monolithic_*.py"))
    return {str(p.relative_to(root)): sha256(p) for p in paths}


def cloth_fixtures():
    """sha256 of the recipes and contact methods of the timed cloth cases, by file name."""
    from scripts.monolithic_reference import cloth_perf_cases  # noqa: PLC0415

    names = sorted({name for case in cloth_perf_cases.TIMED for name in cloth_perf_cases.fixtures(case)})
    return {name: sha256(cloth_perf_cases.FIXTURES / name) for name in names}


def identity(checkout):
    """Where ``newton`` and the scene modules were imported from, and what the checkout holds."""
    import warp as wp  # noqa: PLC0415

    import newton  # noqa: PLC0415

    checkout = Path(checkout).resolve()
    root = Path(newton.__file__).resolve().parents[1]
    if root != checkout:
        raise RuntimeError(f"newton imports from {root}, not from the sample's checkout {checkout}")
    modules = {}
    for name in SCENE_MODULES:
        module = __import__(f"scripts.monolithic_reference.{name}", fromlist=["_"])
        path = Path(module.__file__).resolve()
        if checkout not in path.parents:
            raise RuntimeError(f"scene module {name} imports from {path}, outside {checkout}")
        modules[name] = sha256(path)
    data = checkout / "asset/monolithic/data"
    manifest = checkout / "asset/monolithic/files.sha256"
    fixtures = checkout / "scripts/monolithic_reference/fixtures"
    inputs = data / "inputs/frozen-inputs-rebuilt.json"
    return {
        "newton_file": str(Path(newton.__file__).resolve()),
        "checkout": str(checkout),
        "checkout_head": _git(checkout, "rev-parse", "HEAD"),
        "checkout_status": _git(checkout, "status", "--porcelain", "--untracked-files=no", "--", "newton", "scripts"),
        "tool": str(TOOL),
        "tool_sha256": sha256(TOOL),
        "scene_modules": modules,
        "quick_manifest_sha256": sha256(fixtures / "quick_cases_v1.json"),
        "pr_manifest_sha256": sha256(fixtures / "pr_e2e_cases_frozen_v1.json"),
        "rigid_fixture_sha256": sha256(fixtures / "rigid_drop_scenes_v1.json"),
        "cloth_fixture_sha256": cloth_fixtures(),
        "asset_root": str(data.resolve()),
        "asset_manifest_sha256": sha256(manifest) if manifest.is_file() else None,
        "frozen_inputs_sha256": sha256(inputs) if inputs.is_file() else None,
        "warp": wp.__version__,
        "python": sys.executable,
        "env": {name: os.environ.get(name) for name in ENV_FLAGS},
        "environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)},
        "warp_config": {name: getattr(wp.config, name, None) for name in WARP_FLAGS},
        "prefix": sys.prefix,
    }


def precision_name(solver):
    import numpy as np  # noqa: PLC0415

    return {np.dtype(np.float32): "fp32", np.dtype(np.float64): "fp64"}[np.dtype(solver._numpy_dtype)]


def _delayed_step(delay_ms):
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    original = SolverMonolithic.step

    def step(self, *args, **kwargs):
        import warp as wp  # noqa: PLC0415

        result = original(self, *args, **kwargs)
        # Wait for the step's GPU work first, so the delay adds its full length instead of overlapping it.
        wp.synchronize_device(self.model.device)
        time.sleep(delay_ms / 1000.0)
        return result

    return patch.object(SolverMonolithic, "step", step)


def run_quick(item, output, delay_ms, boundaries):
    """The checkout's benchmark_robot_windows on one quick case; GPU state and builds at each phase boundary."""
    from scripts.monolithic_reference import benchmark_robot_windows as bench  # noqa: PLC0415

    counter = BuildCounter()
    check = bench.check_gpu_idle

    def observed(device):
        boundary(counter, boundaries)
        return check(device)

    solver_facts = {}
    measure = bench.measure_window

    def measured_window(window, *args, **kwargs):
        solver = window.solver
        solver_facts.update(
            graph=bool(solver.use_cuda_graph), precision=precision_name(solver), pcg_mode=solver.pcg_mode.value
        )
        return measure(window, *args, **kwargs)

    patches = [
        *counter.install(),
        patch.object(bench, "check_gpu_idle", observed),
        patch.object(bench, "measure_window", measured_window),
    ]
    if delay_ms:
        patches.append(_delayed_step(delay_ms))
    for p in patches:
        p.start()
    try:
        report = bench.run(output / "window", precision=item["precision"], device="cuda:0", only=(item["case"],))
    finally:
        for p in reversed(patches):
            p.stop()
    case = report["cases"][0]
    if "samples" not in case:
        raise RuntimeError(case.get("error") or "the window produced no samples")
    if len(boundaries) != 4:
        raise RuntimeError(
            f"expected four phase boundaries (warm-up and measured, begin and end), got {len(boundaries)}"
        )
    measured = next(s for s in case["samples"] if s["phase"] == "measured")
    warmup = next(s for s in case["samples"] if s["phase"] == "warmup")
    rows = measured["rows"]
    return {
        "expected_steps": case["steps"],
        "warmup_steps": len(warmup["rows"]),
        "steps": len(rows),
        "seconds": measured["total_seconds"],
        "step_seconds": [r["seconds"] for r in rows],
        "newton": sum(r["newton"] for r in rows),
        "pcg": sum(r["pcg"] for r in rows),
        "trials": sum(r["trials"] for r in rows),
        "counts": measured["counts"],
        "captures": measured["captures"],
        "builds": {
            "warmup": boundaries[1]["builds"] - boundaries[0]["builds"],
            "measured": boundaries[3]["builds"] - boundaries[2]["builds"],
        },
        "gates": {"warmup": warmup["status"], "measured": measured["status"], "status": case["status"]},
        "source_unchanged": report["source_unchanged"],
        "precision": solver_facts.get("precision"),
        "graph": solver_facts.get("graph"),
        "pcg_mode": solver_facts.get("pcg_mode"),
        "device": report.get("device"),
        "boundaries": boundaries,
    }


def run_pr_e2e(item, output, delay_ms, boundaries):
    """The checkout's run_pr_e2e case twice; the second run is timed by synchronized solver steps."""
    import warp as wp  # noqa: PLC0415
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    from scripts.monolithic_reference import run_pr_e2e as runner  # noqa: PLC0415

    manifest = runner.load_manifest(runner.MANIFEST)
    case = next((c for c in manifest["cases"] if c["id"] == item["case"]), None)
    if case is None:
        raise ValueError(f"pr case {item['case']} is not in {runner.MANIFEST}")
    from scripts.monolithic_reference.profiling import capture_count  # noqa: PLC0415

    counter = BuildCounter()
    timing = {
        "on": False,
        "seconds": [],
        "graph": set(),
        "precision": set(),
        "pcg_mode": set(),
        "captures": 0,
        "warmup_calls": 0,
    }
    original = SolverMonolithic.step

    def step(self, *args, **kwargs):
        if not timing["on"]:
            timing["warmup_calls"] += 1
            return original(self, *args, **kwargs)
        timing["graph"].add(bool(self.use_cuda_graph))
        timing["pcg_mode"].add(self.pcg_mode.value)
        timing["precision"].add(precision_name(self))
        captures = capture_count(self)
        wp.synchronize_device(self.model.device)
        start = time.perf_counter()
        result = original(self, *args, **kwargs)
        wp.synchronize_device(self.model.device)
        timing["seconds"].append(time.perf_counter() - start)
        timing["captures"] += capture_count(self) - captures
        if delay_ms:
            start = time.perf_counter()
            time.sleep(delay_ms / 1000.0)
            timing["seconds"][-1] += time.perf_counter() - start
        return result

    receipts = {}
    patches = [*counter.install(), patch.object(SolverMonolithic, "step", step)]
    for p in patches:
        p.start()
    try:
        for phase in ("warmup", "measured"):
            boundary(counter, boundaries)
            timing["on"] = phase == "measured"
            receipts[phase] = runner.run_case(case, output / phase, device="cuda:0", manifest_sha256=None)
            timing["on"] = False
            boundary(counter, boundaries)
    finally:
        for p in reversed(patches):
            p.stop()
    measured = receipts["measured"]
    if measured.get("status") == "ERROR":
        raise RuntimeError(measured.get("error"))
    gates = measured.get("gates") or {}
    counts = {name: (gates.get(name) or {}).get("value") for name in ("stopped_steps", "hard_failures")}
    return {
        "expected_steps": case["steps"],
        "steps": len(timing["seconds"]),
        "warmup_steps": timing["warmup_calls"],
        "seconds": sum(timing["seconds"]),
        "step_seconds": timing["seconds"],
        "captures": timing["captures"],
        "counts": counts if all(isinstance(v, int) for v in counts.values()) else None,
        "builds": {
            "warmup": boundaries[1]["builds"] - boundaries[0]["builds"],
            "measured": boundaries[3]["builds"] - boundaries[2]["builds"],
        },
        "gates": {"warmup": receipts["warmup"]["status"], "measured": measured["status"], "status": measured["status"]},
        "precision": timing["precision"].pop() if len(timing["precision"]) == 1 else sorted(timing["precision"]),
        "graph": sorted(timing["graph"]) == [True],
        "pcg_mode": timing["pcg_mode"].pop() if len(timing["pcg_mode"]) == 1 else sorted(timing["pcg_mode"]),
        "device": "cuda:0",
        "boundaries": boundaries,
    }


#: Publication labels of a rigid or cloth window, as the pr cases count them.
WINDOW_LABELS = ("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE")


def _window(run, steps, *, timed, delay_ms, timing):
    """``steps`` synchronized steps of a rigid or cloth case from t = 0; stops after a rolled-back step. Returns the
    publication counts and whether a contact evaluation was incomplete."""
    import warp as wp  # noqa: PLC0415

    from scripts.monolithic_reference.profiling import capture_count  # noqa: PLC0415

    solver = run.solver
    run.reset()
    counts, tainted = dict.fromkeys(WINDOW_LABELS, 0), False
    for _ in range(steps):
        captures = capture_count(solver)
        wp.synchronize_device(solver.model.device)
        start = time.perf_counter()
        run.step()
        wp.synchronize_device(solver.model.device)
        if timed:
            timing["seconds"].append(time.perf_counter() - start)
            timing["captures"] += capture_count(solver) - captures
            if delay_ms:
                start = time.perf_counter()
                time.sleep(delay_ms / 1000.0)
                timing["seconds"][-1] += time.perf_counter() - start
        stats = solver.last_stats
        label = "CONVERGED" if stats.converged else "HARD_FAILURE" if stats.rolled_back else "STOPPED_ACCEPTED"
        counts[label] += 1
        tainted |= bool((stats.variational.get("contact_pool") or {}).get("tainted"))
        tainted |= bool((stats.variational.get("contact_spatial") or {}).get("tainted"))
        if label == "HARD_FAILURE":
            break
    return counts, tainted


def run_rigid(item, output, delay_ms, boundaries):
    """A ``rigid_perf_cases`` case (S-008), timed by ``_run_from_start``."""
    from scripts.monolithic_reference import rigid_perf_cases  # noqa: PLC0415

    return _run_from_start(rigid_perf_cases.build, item, delay_ms, boundaries)


def run_cloth(item, output, delay_ms, boundaries):
    """A ``cloth_perf_cases`` case (P13), timed by ``_run_from_start``; only the cases that can start again."""
    from scripts.monolithic_reference import cloth_perf_cases  # noqa: PLC0415

    if item["case"] not in cloth_perf_cases.TIMED:
        raise ValueError(f"cloth item {item['case']} is not one of the timed cases {list(cloth_perf_cases.TIMED)}")
    return _run_from_start(cloth_perf_cases.build, item, delay_ms, boundaries)


def _run_from_start(build, item, delay_ms, boundaries):
    """Build a case and run a whole warm-up window, then time the same window from t = 0 on the same solver by
    synchronized steps. ``item["steps"]`` (at most the case's full length) is the window. The window's gate is
    completion: every step published, none rolled back, no incomplete contact evaluation; the timing judges no
    physical gate of the case."""
    device = item.get("device", "cuda:0")
    counter, timing = BuildCounter(), {"seconds": [], "captures": 0}
    patches = counter.install()
    for p in patches:
        p.start()
    try:
        boundary(counter, boundaries)
        run = build(item["case"], device, item["precision"], graph=device.startswith("cuda"))
        steps = int(item["steps"])
        if not 1 <= steps <= run.steps:
            raise ValueError(f"{item['kind']} item {item['case']}: {steps} steps, the case has 1 to {run.steps}")
        phases = {"warmup": _window(run, steps, timed=False, delay_ms=0.0, timing=timing)}
        boundary(counter, boundaries)
        boundary(counter, boundaries)
        phases["measured"] = _window(run, steps, timed=True, delay_ms=delay_ms, timing=timing)
        boundary(counter, boundaries)
    finally:
        for p in reversed(patches):
            p.stop()
    gates = {
        phase: "PASS" if counts["HARD_FAILURE"] == 0 and sum(counts.values()) == steps and not tainted else "FAIL"
        for phase, (counts, tainted) in phases.items()
    }
    solver = run.solver
    counts = phases["measured"][0]
    return {
        "expected_steps": steps,
        "warmup_steps": sum(phases["warmup"][0].values()),
        "steps": len(timing["seconds"]),
        "seconds": sum(timing["seconds"]),
        "step_seconds": timing["seconds"],
        "captures": timing["captures"],
        "counts": {"stopped_steps": counts["STOPPED_ACCEPTED"], "hard_failures": counts["HARD_FAILURE"]},
        "publication_counts": counts,
        "builds": {
            "warmup": boundaries[1]["builds"] - boundaries[0]["builds"],
            "measured": boundaries[3]["builds"] - boundaries[2]["builds"],
        },
        "gates": {**gates, "status": "PASS" if set(gates.values()) == {"PASS"} else "FAIL"},
        "precision": precision_name(solver),
        "graph": bool(solver.use_cuda_graph),
        "pcg_mode": solver.pcg_mode.value,
        "device": device,
        "boundaries": boundaries,
    }


KINDS = {"quick": run_quick, "pr_e2e": run_pr_e2e, "rigid": run_rigid, "cloth": run_cloth}
SOLVER = "newton/_src/solvers/monolithic/"


def closure(checkout):
    """sha256 of every module this process imported from the checkout, by path, outside the interpreter's prefix;
    ``harness`` leaves out the solver under test (``newton/_src/solvers/monolithic``), which the sides may differ
    in; ``untracked`` lists imported files git does not track; ``foreign`` lists newton or reference-script modules
    imported from another checkout (other than these P10b tools), which a namespace package can silently do."""
    checkout = Path(checkout).resolve()
    prefixes = {Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
    files, foreign = {}, {}
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        path = Path(path).resolve()
        if path.suffix != ".py" or any(prefix == path or prefix in path.parents for prefix in prefixes):
            continue
        if checkout in path.parents:
            files[str(path.relative_to(checkout))] = sha256(path)
        elif name.split(".")[0] in ("newton", "scripts") and not (
            path.parent == TOOL.parent and path.name.startswith("perf_")
        ):
            foreign[name] = str(path)
    tracked = set()
    if files:
        listed = _git(checkout, "ls-files", "--", *files)
        tracked = set(listed.splitlines()) if listed is not None else set()
    return {
        "all": dict(sorted(files.items())),
        "harness": {k: v for k, v in sorted(files.items()) if not k.startswith(SOLVER)},
        "untracked": sorted(set(files) - tracked),
        "foreign": dict(sorted(foreign.items())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--item", required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--side", choices=("A", "B"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.delay_ms < 0:
        parser.error("--delay-ms must not be negative")
    protocol = json.loads(args.protocol.read_text())
    item = protocol["items"][args.item]
    work = args.output.with_suffix("")
    work.mkdir(parents=True, exist_ok=False)
    record = {
        "schema": SCHEMA,
        "item": args.item,
        "kind": item["kind"],
        "side": args.side,
        "pid": os.getpid(),
        "protocol_sha256": sha256(args.protocol),
        "delay_ms": args.delay_ms,
        "instrumented": False,
        "started": time.time(),
    }
    record["boundaries"] = boundaries = []
    try:
        record["identity"] = identity(args.checkout)
        record["source_before"] = source_hashes(args.checkout)
        record["measurement"] = KINDS[item["kind"]](item, work, args.delay_ms, boundaries)
        record["source_after"] = source_hashes(args.checkout)
        record["closure"] = closure(args.checkout)
        record["status"] = "OK"
    except Exception as failure:
        record.update(status="ERROR", error=f"{type(failure).__name__}: {failure}", traceback=traceback.format_exc())
    compact(boundaries)
    record["ended"] = time.time()
    args.output.write_text(json.dumps(record, indent=1, default=str) + "\n")
    return 0 if record["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
