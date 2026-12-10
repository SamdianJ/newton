# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Paired timing of two checkouts by the P10b protocol (plan section 2); ``perf_acceptance`` judges the run.

    python -m scripts.monolithic_reference.perf_paired run --suite SUITE --protocol PROTOCOL \\
        --a CHECKOUT_A --b CHECKOUT_B --cache-a WARP_CACHE_A --cache-b WARP_CACHE_B --output NEW_DIR \\
        [--only ITEM ...] [--negative-control delay=MS]

For each item of the suite, the pairs run in the protocol's order ("AB": A then B), then the suite's ``final``
sample. Every sample is a fresh process of ``perf_sample`` started from a directory outside both checkouts with
``PYTHONPATH`` set to its checkout and ``WARP_CACHE_PATH`` to its side's cache; both sides use this interpreter.
Before and after each sample the GPU must have no compute process, and the rest of the machine must stay within
the protocol's ``cpu_contention`` limits before the sample and during its timed window; a contended sample (here,
or at a phase boundary inside the sample) is discarded and run again, and counted. More discards than the protocol's
``discard_limit`` stop the item as DIAGNOSTIC. ``--negative-control delay=MS`` adds MS to every timed step of the
B side; such a run is marked NEGATIVE_CONTROL and can never pass.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.monolithic_reference import perf_sample

SCHEMA = "p10b-perf-run/1"
TOOLS = Path(__file__).resolve().parent
SAMPLE_TIMEOUT = 3 * 3600
BUSY_WAIT, BUSY_POLL = 1800.0, 30.0
#: Seconds over which the CPU use of the rest of the machine is measured before a sample.
CPU_PROBE = 5.0


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gpu_apps():
    """Compute processes on the GPU, as nvidia-smi lists them."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True
    )
    return [line.strip() for line in output.splitlines() if line.strip()]


def cpu_busy(limits):
    """The rest of the machine's CPU use over ``CPU_PROBE`` seconds against ``limits``, as messages."""
    start = perf_sample.cpu_ticks()
    time.sleep(CPU_PROBE)
    return perf_sample.cpu_offenders(perf_sample.foreign_cpu(start, perf_sample.cpu_ticks(), os.getpid()), limits)


def launch(command, env, cwd, timeout):
    """Run one sample process; return its exit code."""
    return subprocess.run(command, env=env, cwd=cwd, timeout=timeout, check=False).returncode


def head(checkout):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sequence(suite):
    """(pair index, side) of every sample of one item, in order."""
    order = [(index, side) for index, pair in enumerate(suite["pairs"]) for side in pair]
    if suite.get("final"):
        order.append((len(suite["pairs"]), suite["final"]))
    return order


def parse_negative(text):
    if text is None:
        return None
    key, _, value = text.partition("=")
    if key != "delay" or not value:
        raise ValueError(f"--negative-control takes delay=<ms>, got {text!r}")
    delay = float(value)
    if delay <= 0:
        raise ValueError("a negative-control delay must be positive")
    return {"delay_ms": delay}


def run(
    suite_name,
    protocol_path,
    checkouts,
    caches,
    output,
    *,
    only=(),
    negative=None,
    declarations=None,
    python=sys.executable,
    launcher=launch,
    gpu=gpu_apps,
    cpu=None,
    sleep=time.sleep,
):
    """Run the suite and write ``run.json``; return it. ``launcher``, ``gpu`` and ``cpu`` are injectable for tests."""
    protocol_path = Path(protocol_path).resolve()
    protocol = json.loads(protocol_path.read_text())
    limits = protocol.get("cpu_contention")
    if not limits or not all(k in limits for k in ("total_max_cores", "process_max_cores")):
        raise ValueError(f"{protocol_path} has no cpu_contention limits (total_max_cores, process_max_cores)")
    if cpu is None:

        def cpu():
            return cpu_busy(limits)

    def busy():
        return gpu() + cpu()

    suite = protocol["suites"][suite_name]
    items = [item for item in suite["items"] if not only or item in only]
    unknown = sorted(set(only) - set(suite["items"]))
    if unknown:
        raise ValueError(f"items {unknown} are not in suite {suite_name}")
    for side in ("A", "B"):
        if not (Path(checkouts[side]) / "newton/__init__.py").is_file():
            raise ValueError(f"checkout {side} {checkouts[side]} has no newton package")
    caches = {side: str(Path(path).resolve()) for side, path in caches.items()}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cwd = output / "cwd"
    cwd.mkdir()
    report = {
        "schema": SCHEMA,
        "suite": suite_name,
        "protocol": str(protocol_path),
        "protocol_sha256": sha256(protocol_path),
        "protocol_status": protocol.get("status"),
        "checkouts": {
            side: {"path": str(Path(path).resolve()), "head": head(path)} for side, path in checkouts.items()
        },
        "caches": caches,
        "python": python,
        "tools": {name: sha256(TOOLS / f"{name}.py") for name in ("perf_paired", "perf_sample")},
        "negative_control": negative,
        "declarations_sha256": sha256(declarations) if declarations else None,
        "discard_limit": protocol["discard_limit"],
        "cpu_contention": limits,
        "started": time.time(),
        "items": {},
    }
    path = output / "run.json"

    def save():
        path.write_text(json.dumps(report, indent=1) + "\n")

    for item in items:
        entry = {"order": sequence(suite), "samples": [], "discards": 0, "status": "RUNNING"}
        report["items"][item] = entry
        save()
        folder = output / "samples" / item
        folder.mkdir(parents=True)
        for index, (pair, side) in enumerate(entry["order"]):
            while True:
                attempt = sum(1 for s in entry["samples"] if s["index"] == index)
                file = folder / f"{index:02d}-{side}-{attempt}.json"
                record = {"index": index, "pair": pair, "side": side, "file": str(file.relative_to(output))}
                try:
                    before, waited = busy(), 0.0
                    # A busy machine is waited for, not sampled: a foreign process would only burn discards.
                    while before and waited < BUSY_WAIT:
                        sleep(BUSY_POLL)
                        waited += BUSY_POLL
                        before = busy()
                except (OSError, subprocess.SubprocessError) as failure:
                    before, waited = [f"idle check failed: {failure}"], 0.0
                record["waited_s"] = waited
                if before:
                    record.update(before=before, after=None, status="NOT_LAUNCHED", discarded=True)
                    record["reason"] = {"before": before, "after": None, "inside": []}
                    entry["discards"] += 1
                    entry["samples"].append(record)
                    save()
                    if entry["discards"] > protocol["discard_limit"]:
                        entry["status"] = "DIAGNOSTIC"
                        break
                    continue
                env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "WARP_CACHE_PATH")}
                env.update(PYTHONPATH=str(Path(checkouts[side]).resolve()), WARP_CACHE_PATH=caches[side])
                command = [python, "-B", "-m", "scripts.monolithic_reference.perf_sample"]
                command += ["--protocol", str(protocol_path), "--item", item, "--checkout", env["PYTHONPATH"]]
                command += ["--side", side, "--output", str(file)]
                if negative and side == "B":
                    command += ["--delay-ms", str(negative["delay_ms"])]
                try:
                    record["exit"] = launcher(command, env, cwd, SAMPLE_TIMEOUT)
                except (OSError, subprocess.SubprocessError) as failure:
                    record["exit"] = f"runner error: {type(failure).__name__}: {failure}"
                try:
                    after = gpu()
                except (OSError, subprocess.SubprocessError) as failure:
                    after = [f"idle check failed: {failure}"]
                inside = []
                record["before"], record["after"] = before, after
                if file.is_file():
                    record["sha256"] = sha256(file)
                    sample = json.loads(file.read_text())
                    record["pid"] = sample.get("pid")
                    record["status"] = sample.get("status")
                    # Boundaries sit at the top level, so a sample whose own idle check raised still shows why.
                    inside = [app for b in sample.get("boundaries") or [] for app in b.get("other_compute_apps", [])]
                    if "Another process is using the GPU" in str(sample.get("error")):
                        inside = inside or ["reported by the sample's idle check"]
                    marks = sample.get("boundaries") or []
                    if len(marks) == 4:
                        # The timed window ends at the fourth boundary.
                        inside += perf_sample.cpu_offenders(marks[3].get("foreign_cpu"), limits)
                else:
                    record["status"] = "MISSING"
                contended = before or after or inside
                record["discarded"] = bool(contended)
                if contended:
                    record["reason"] = {"before": before, "after": after, "inside": inside}
                    entry["discards"] += 1
                entry["samples"].append(record)
                save()
                if not contended:
                    break
                if entry["discards"] > protocol["discard_limit"]:
                    entry["status"] = "DIAGNOSTIC"
                    break
            if entry["status"] == "DIAGNOSTIC":
                break
        if entry["status"] == "RUNNING":
            entry["status"] = "COMPLETE"
        save()
    report["ended"] = time.time()
    save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--suite", required=True)
    r.add_argument("--protocol", type=Path, required=True)
    r.add_argument("--a", type=Path, required=True)
    r.add_argument("--b", type=Path, required=True)
    r.add_argument("--cache-a", type=Path, required=True)
    r.add_argument("--cache-b", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--only", nargs="+", default=[])
    r.add_argument("--negative-control")
    r.add_argument("--declarations", type=Path, help="the stage's numerics_declarations.json, bound into the run")
    args = parser.parse_args(argv)
    report = run(
        args.suite,
        args.protocol,
        {"A": args.a, "B": args.b},
        {"A": args.cache_a, "B": args.cache_b},
        args.output,
        only=args.only,
        negative=parse_negative(args.negative_control),
        declarations=args.declarations,
    )
    print(json.dumps({item: (e["status"], e["discards"]) for item, e in report["items"].items()}))
    return 0 if all(e["status"] == "COMPLETE" for e in report["items"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
