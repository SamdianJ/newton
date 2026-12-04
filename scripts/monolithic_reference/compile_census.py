# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Count Warp module builds per module and device, to show whether Monolithic module hashes are stable (stage TT).

    python -m scripts.monolithic_reference.compile_census run --device cpu|cuda:0 --cache <dir> --output <dir> \\
        [--workload fixtures/compile_census_workload_v1.json] [--items ID ...]
    python -m scripts.monolithic_reference.compile_census logs --output <json> LOG [LOG ...]
    python -m scripts.monolithic_reference.compile_census verdict --first <census.json> --second <census.json> \\
        --negative-control <census.json> --output <verdict.json>

Warp hashes a module over the kernel overloads created so far, so a generic kernel whose
overloads are first created at launch gives the same source several module hashes, each
built in full. ``run`` executes the workload items for one device, each in a fresh
interpreter with ``WARP_CACHE_PATH`` set to ``--cache`` (``CUDA_VISIBLE_DEVICES`` empty for
``cpu``), and lists the cache after every item: an entry ``wp_<module>_<hash>`` is one
build of one module content hash (its ``.o`` is the CPU build, its ``.cubin`` or ``.ptx`` the
CUDA build). Build times come from Warp's ``Module ... load on device
... (compiled)`` lines in the item logs. An item whose ``requires`` path is absent from
the checkout is NOT_PRESENT (a baseline before the item existed); a non-zero exit is FAILED.
``census.json`` records the checkout HEAD and ``git status`` before and after the run,
the ``newton`` import, the workload file and whether it equals the committed one, the
starting cache entries, the ``WARP_*`` environment and the tool's sha256.

``logs`` reads existing logs (for example a cloud suite's ``cpu.log``/``cuda.log``) and
reports the same per-module counts from the load lines; it cannot separate processes.

``verdict`` judges stage TT E2E E1 from a cold census (``--first``, empty starting cache)
and a second census of the same checkout, device and cache: PASS when every gate module
(``gate_prefixes``/``gate_patterns`` of the workload) has one content hash on the device,
the second run built nothing, every workload item for the device ran and exited 0, and a
negative control (a census of an earlier checkout with a gate module built under several
hashes on the same device) is supplied. A refused binding (dirty or changed source, a
``newton`` import outside the checkout, a workload copy that differs from the committed
file, another tool) or a failed gate is FAIL; a non-empty starting cache or a Warp
version other than the workload's is DIAGNOSTIC (outside the acceptance configuration).
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
WORKLOAD = TOOL.with_name("fixtures") / "compile_census_workload_v1.json"
SCHEMA = 1

ENTRY = re.compile(r"^wp_(?P<module>.+)_(?P<hash>[0-9a-f]{7})(?:\..+)?$")
LOAD = re.compile(
    r"Module (?P<module>\S+) (?P<hash>[0-9a-f]{7}) load on device '(?P<device>[^']+)' "
    r"took (?P<ms>[0-9.]+) ms\s+\((?P<kind>compiled|cached)\)"
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def device_class(device):
    """``cpu`` or ``cuda`` for a Warp device string."""
    return "cpu" if device == "cpu" else "cuda"


def inventory(cache):
    """{(device class, module, hash)} of the finished builds in a Warp kernel cache (any version subdirectory).

    A build is a directory ``wp_<module>_<hash>``; it holds a CPU object (``.o``) and/or a CUDA binary (``.cubin``
    or ``.ptx``) of that module content, one entry per device class. A directory without either is not a finished
    build."""
    cache = Path(cache)
    found = set()
    if not cache.exists():
        return found
    for path in (*cache.glob("wp_*"), *cache.glob("*/wp_*")):
        match = ENTRY.match(path.name)
        if not match or not path.is_dir():
            continue
        suffixes = {child.suffix for child in path.iterdir()}
        if ".o" in suffixes:
            found.add(("cpu", match["module"], match["hash"]))
        if suffixes & {".cubin", ".ptx"}:
            found.add(("cuda", match["module"], match["hash"]))
    return found


def parse_log(text):
    """Warp module load lines of a log as dicts (module, hash, device, ms, kind)."""
    return [
        {**match.groupdict(), "ms": float(match["ms"])} for line in text.splitlines() if (match := LOAD.search(line))
    ]


def module_counts(entries, loads, device):
    """Per module on one device class: sorted content hashes in the cache, compiled loads and compile seconds."""
    cls = device_class(device)
    modules = {}
    for kind, module, digest in entries:
        if kind == cls:
            modules.setdefault(module, {"hashes": set(), "compiled": 0, "compile_s": 0.0})["hashes"].add(digest)
    for load in loads:
        if device_class(load["device"]) == cls and load["kind"] == "compiled":
            record = modules.setdefault(load["module"], {"hashes": set(), "compiled": 0, "compile_s": 0.0})
            record["hashes"].add(load["hash"])
            record["compiled"] += 1
            record["compile_s"] += load["ms"] / 1000.0
    return {
        name: {"hashes": sorted(r["hashes"]), "compiled": r["compiled"], "compile_s": round(r["compile_s"], 3)}
        for name, r in sorted(modules.items())
    }


def is_gate(module, workload):
    return module.startswith(tuple(workload.get("gate_prefixes", ()))) or any(
        re.search(pattern, module) for pattern in workload.get("gate_patterns", ())
    )


def _git(*command):
    return subprocess.check_output(["git", "-C", str(ROOT), *command], text=True)


def source_identity():
    return {"head": _git("rev-parse", "HEAD").strip(), "status": _git("status", "--porcelain").splitlines()}


def workload_identity(path):
    """Path, sha256 and whether the file equals the committed one at HEAD."""
    path = Path(path).resolve()
    try:
        rel = path.relative_to(ROOT).as_posix()
        committed = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], capture_output=True, check=False)
        frozen = committed.returncode == 0 and committed.stdout == path.read_bytes()
    except ValueError:
        rel, frozen = str(path), False
    return {"path": rel, "sha256": sha256(path), "frozen": frozen}


def expand(argv, *, device, item_output):
    return [part.format(python=sys.executable, device=device, item_output=item_output) for part in argv]


def execute_items(items, *, device, cache, output, root=ROOT, env=None):
    """Run each item for ``device`` in a fresh interpreter; return the item records and every parsed load."""
    output = Path(output)
    base = dict(os.environ if env is None else env)
    base["WARP_CACHE_PATH"] = str(cache)
    if device == "cpu":
        base["CUDA_VISIBLE_DEVICES"] = ""
    base.pop("VIRTUAL_ENV", None)
    records, all_loads = [], []
    for item in items:
        record = {"id": item["id"], "argv": item["argv"]}
        if item.get("requires") and not (Path(root) / item["requires"]).exists():
            records.append({**record, "status": "NOT_PRESENT", "requires": item["requires"]})
            continue
        item_output = output / "items" / item["id"]
        item_output.mkdir(parents=True)
        argv = expand(item["argv"], device=device, item_output=str(item_output))
        log = output / f"{item['id']}.log"
        before = inventory(cache)
        start = time.monotonic()
        with log.open("w") as handle:
            returncode = subprocess.run(
                argv, cwd=root, env=base, stdout=handle, stderr=subprocess.STDOUT, check=False
            ).returncode
        wall = time.monotonic() - start
        loads = parse_log(log.read_text(errors="replace"))
        all_loads += loads
        new = inventory(cache) - before
        compiled = [x for x in loads if x["kind"] == "compiled" and device_class(x["device"]) == device_class(device)]
        records.append(
            {
                **record,
                "argv_expanded": argv,
                "status": "PASS" if returncode == 0 else "FAILED",
                "returncode": returncode,
                "wall_s": round(wall, 1),
                "log": log.name,
                "compiled": len(compiled),
                "compile_s": round(sum(x["ms"] for x in compiled) / 1000.0, 3),
                "new_builds": len([e for e in new if e[0] == device_class(device)]),
            }
        )
    return records, all_loads


def run(*, workload_path, device, cache, output, only=()):
    """Run the census and write ``census.json`` into ``output`` (a new directory)."""
    import warp as wp  # noqa: PLC0415

    import newton  # noqa: PLC0415

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    workload = json.loads(Path(workload_path).read_text())
    items = [i for i in workload["items"] if device in i["devices"] and (not only or i["id"] in only)]
    if not items:
        raise ValueError(f"workload has no item for device {device!r}" + (f" among {sorted(only)}" if only else ""))
    cache = Path(cache).resolve()
    start_entries = inventory(cache)
    start = source_identity()
    t0 = time.monotonic()
    records, loads = execute_items(items, device=device, cache=cache, output=output)
    census = {
        "schema": SCHEMA,
        "tool": str(TOOL),
        "tool_sha256": sha256(TOOL),
        "worktree": str(ROOT),
        "newton_file": str(Path(newton.__file__).resolve()),
        "python": sys.executable,
        "warp_version": wp.config.version,
        "device": device,
        "cache": str(cache),
        "start_cache_entries": len(start_entries),
        "workload": {**workload_identity(workload_path), "version": workload.get("version")},
        "filtered": bool(only),
        "source": {"start": start, "end": source_identity()},
        "env": {k: v for k, v in os.environ.items() if k.startswith("WARP_") or k == "CUDA_VISIBLE_DEVICES"},
        "items": records,
        "modules": module_counts(inventory(cache) - start_entries, loads, device),
        "wall_s": round(time.monotonic() - t0, 1),
    }
    gate = {name: r for name, r in census["modules"].items() if is_gate(name, workload)}
    census["gate_summary"] = {
        "modules": len(gate),
        "multi_hash": {name: len(r["hashes"]) for name, r in gate.items() if len(r["hashes"]) > 1},
        "compiled": sum(r["compiled"] for r in gate.values()),
        "compile_s": round(sum(r["compile_s"] for r in gate.values()), 1),
    }
    (output / "census.json").write_text(json.dumps(census, indent=2) + "\n")
    return census


def logs(paths):
    """Per-module counts from existing logs, both device classes."""
    loads = []
    for path in paths:
        loads += parse_log(Path(path).read_text(errors="replace"))
    return {
        "logs": [{"path": str(p), "sha256": sha256(p)} for p in paths],
        "devices": {cls: module_counts(set(), loads, "cpu" if cls == "cpu" else "cuda:0") for cls in ("cpu", "cuda")},
    }


def verdict(first, second, negative, *, workload):
    """Stage TT E1 conclusion (PASS, FAIL or DIAGNOSTIC) with its reasons."""
    fail, diagnostic = [], []
    device = first["device"]
    for name, census in (("first", first), ("second", second)):
        start, end = census["source"]["start"], census["source"]["end"]
        if start["status"] or end["status"]:
            fail.append(f"{name}: dirty checkout")
        if start["head"] != end["head"]:
            fail.append(f"{name}: source changed during the run ({start['head'][:8]} -> {end['head'][:8]})")
        if not Path(census["newton_file"]).is_relative_to(Path(census["worktree"]) / "newton"):
            fail.append(f"{name}: newton imported from {census['newton_file']}, outside {census['worktree']}")
        if not census["workload"]["frozen"]:
            fail.append(f"{name}: workload {census['workload']['path']} differs from the committed file")
        if census["workload"]["sha256"] != first["workload"]["sha256"]:
            fail.append(f"{name}: workload differs from the first run's")
        if census["tool_sha256"] != sha256(TOOL):
            fail.append(f"{name}: written by another census tool")
        if census.get("filtered"):
            fail.append(f"{name}: filtered workload")
        missing = [i["id"] for i in census["items"] if i["status"] != "PASS"]
        if missing:
            fail.append(f"{name}: workload items not run or failed: {missing}")
        if census.get("warp_version") != workload.get("warp_version"):
            diagnostic.append(
                f"{name}: Warp {census.get('warp_version')}, workload expects {workload.get('warp_version')}"
            )
    if second["source"]["start"]["head"] != first["source"]["start"]["head"]:
        fail.append("second run is on another commit")
    if (second["device"], second["cache"]) != (device, first["cache"]):
        fail.append("second run used another device or cache")
    if first["start_cache_entries"]:
        diagnostic.append(f"first run started with {first['start_cache_entries']} cache entries")
    gate = {name: r for name, r in first["modules"].items() if is_gate(name, workload)}
    if not gate:
        fail.append("no gate module was built")
    multi = {name: r["hashes"] for name, r in gate.items() if len(r["hashes"]) > 1}
    if multi:
        fail.append(f"gate modules with several hashes on {device}: {sorted(multi)}")
    compiled = sum(i.get("compiled", 0) for i in second["items"])
    added = sum(i.get("new_builds", 0) for i in second["items"])
    if compiled or added:
        fail.append(f"second run compiled {compiled} module load(s) and added {added} cache build(s)")
    if negative is None:
        fail.append("negative control missing")
    else:
        neg_multi = [n for n, r in negative["modules"].items() if is_gate(n, workload) and len(r["hashes"]) > 1]
        if negative["device"] != device or not neg_multi:
            fail.append("negative control has no gate module with several hashes on this device")
        elif negative["source"]["start"]["head"] == first["source"]["start"]["head"]:
            fail.append("negative control was run on the judged commit")
    conclusion = "FAIL" if fail else "DIAGNOSTIC" if diagnostic else "PASS"
    return {
        "e2e": "E1",
        "conclusion": conclusion,
        "fail": fail,
        "diagnostic": diagnostic,
        "device": device,
        "source_head": first["source"]["start"]["head"],
        "gate_modules": len(gate),
        "gate_compiled_first": sum(r["compiled"] for r in gate.values()),
        "gate_compile_s_first": round(sum(r["compile_s"] for r in gate.values()), 1),
        "negative_control": None
        if negative is None
        else {
            "head": negative["source"]["start"]["head"],
            "multi_hash": negative.get("gate_summary", {}).get("multi_hash"),
        },
        "tool": str(TOOL),
        "tool_sha256": sha256(TOOL),
        "workload_sha256": first["workload"]["sha256"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workload", type=Path, default=WORKLOAD)
    r.add_argument("--device", required=True)
    r.add_argument("--cache", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--items", nargs="*", default=())
    lg = sub.add_parser("logs")
    lg.add_argument("--output", type=Path, required=True)
    lg.add_argument("paths", nargs="+", type=Path)
    v = sub.add_parser("verdict")
    v.add_argument("--first", type=Path, required=True)
    v.add_argument("--second", type=Path, required=True)
    v.add_argument("--negative-control", type=Path)
    v.add_argument("--workload", type=Path, default=WORKLOAD)
    v.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        census = run(
            workload_path=args.workload, device=args.device, cache=args.cache, output=args.output, only=set(args.items)
        )
        print(
            json.dumps(
                {"gate_summary": census["gate_summary"], "items": [(i["id"], i["status"]) for i in census["items"]]}
            )
        )
        return 0 if all(i["status"] in ("PASS", "NOT_PRESENT") for i in census["items"]) else 1
    if args.command == "logs":
        args.output.write_text(json.dumps(logs(args.paths), indent=2) + "\n")
        return 0
    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    result = verdict(
        load(args.first),
        load(args.second),
        load(args.negative_control) if args.negative_control else None,
        workload=load(args.workload),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"E1 {result['conclusion']}: " + "; ".join(result["fail"] + result["diagnostic"]))
    return 0 if result["conclusion"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
