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
and a second census of the same checkout, device, cache and environment. PASS needs:

* the workload the user approved (D1, sha256 ``WORKLOAD_V1_SHA256``), equal to the
  committed file, used by both runs and passed to the verdict, every one of its items for
  the device run in order and exited 0;
* every Monolithic solver module that defines kernels (an import scan of the judged
  checkout) built on the device, and every gate module (``gate_prefixes``/
  ``gate_patterns``) with one content hash there;
* nothing compiled or added to the cache by the second run;
* a negative control: an unfiltered census from an empty cache and a clean checkout, of a
  commit whose solver tree is the trunk's (``REFERENCE_SOLVER_TREE``), counted by the same
  counter (``counter_sha256``: the source of the cache listing, log parsing, counting and
  item execution and every identity the record carries), with its ``newton`` import in its
  own checkout, the approved workload and its items for the device, no ``WARP_*``
  override, the same Warp version and device, and a gate module built under several
  hashes;
* the import scan made by this verdict process from the judged checkout at the judged
  commit, clean (its ``newton`` import, HEAD and status are checked and recorded).

A refused binding (dirty or changed source, a ``newton`` import outside the checkout,
another census tool, another device name or architecture) or a failed gate is FAIL; a
non-empty starting cache, ``WARP_*`` variables other than ``WARP_CACHE_PATH``, or a Warp
version other than the workload's is DIAGNOSTIC (outside the acceptance configuration).
The verdict records the sha256 of the three census files. ``compiled`` counts compile
events: parallel workers can compile the same hash at once, so ``duplicate_compiles``
is reported apart from the distinct builds.

``logs`` cannot separate the processes of interleaved logs; its counts are per log.
The source binding is the HEAD and ``git status`` at the start and end of a run: an edit
made and reverted while it runs is not detected.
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
# The workload approved by the user (D1, 2026-12-04; committed in dabad225).
WORKLOAD_V1_SHA256 = "d74006cd1ad348a38788caa05bf7d1d26f38788162b7f59ee3726d59b4249db3"
# Git tree of newton/_src/solvers/monolithic at trunk 765ac1e1: the negative control's solver code.
REFERENCE_SOLVER_TREE = "9969c5f7f00bbf75edccc188a68537f08255d982"
SOLVER_PACKAGE = "newton._src.solvers.monolithic"
SCHEMA = 2

ENTRY = re.compile(r"^wp_(?P<module>.+)_(?P<hash>[0-9a-f]{7})(?:\..+)?$")
LOAD = re.compile(
    r"Module (?P<module>\S+) (?P<hash>[0-9a-f]{7}) load on device '(?P<device>[^']+)' "
    r"took (?P<ms>[0-9.]+) ms\s+\((?P<kind>compiled|cached)\)"
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# The measuring code: everything that produces a census record (items run, cache listing, counts, identities),
# apart from the verdict that judges records.
COUNTER_FUNCTIONS = (
    "device_class",
    "inventory",
    "parse_log",
    "module_counts",
    "is_gate",
    "_git",
    "source_identity",
    "workload_identity",
    "device_identity",
    "expand",
    "execute_items",
    "run",
)


def counter_sha256():
    """sha256 of the measuring code (``COUNTER_FUNCTIONS`` as now defined in this module and the two patterns)."""
    import inspect  # noqa: PLC0415

    module = sys.modules[__name__]
    parts = [ENTRY.pattern, LOAD.pattern, str(SCHEMA)]
    parts += [inspect.getsource(getattr(module, name)) for name in COUNTER_FUNCTIONS]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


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
    """Per module on one device class: sorted content hashes in the cache, compile events and compile seconds."""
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
        name: {
            "hashes": sorted(r["hashes"]),
            "compiled": r["compiled"],
            "duplicate_compiles": max(0, r["compiled"] - len(r["hashes"])),
            "compile_s": round(r["compile_s"], 3),
        }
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


def solver_tree(head):
    """Git tree of the solver package at ``head`` of this checkout, or None."""
    done = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", f"{head}:newton/_src/solvers/monolithic"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else None


def expected_gate_modules():
    """Warp modules of every solver submodule that defines kernels, by importing the package of this checkout."""
    import importlib  # noqa: PLC0415
    import pkgutil  # noqa: PLC0415

    import warp as wp  # noqa: PLC0415

    package = importlib.import_module(SOLVER_PACKAGE)
    names = []
    for info in pkgutil.iter_modules(package.__path__, SOLVER_PACKAGE + "."):
        importlib.import_module(info.name)
        if wp.get_module(info.name).kernels:
            names.append(info.name)
    return sorted(names)


def scan_identity(newton_file):
    """The ``newton`` import of the scanning process with the HEAD and status of the checkout it comes from."""
    checkout = newton_file.parents[1]

    def git(*command):
        return subprocess.check_output(["git", "-C", str(checkout), *command], text=True)

    return {
        "newton_file": str(newton_file),
        "head": git("rev-parse", "HEAD").strip(),
        "status": git("status", "--porcelain").splitlines(),
    }


def device_identity(device):
    """Device name and architecture as the census process sees them."""
    import warp as wp  # noqa: PLC0415

    found = wp.get_device(device)
    return {"name": found.name, "arch": getattr(found, "arch", None) if found.is_cuda else "cpu"}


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
        "counter_sha256": counter_sha256(),
        "worktree": str(ROOT),
        "newton_file": str(Path(newton.__file__).resolve()),
        "python": sys.executable,
        "warp_version": wp.config.version,
        "device": device,
        "device_identity": device_identity(device),
        "cache": str(cache),
        "start_cache_entries": len(start_entries),
        "workload": {**workload_identity(workload_path), "version": workload.get("version")},
        "workload_json_sha256": hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest(),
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
        "distinct_builds": sum(len(r["hashes"]) for r in gate.values()),
        "compiled": sum(r["compiled"] for r in gate.values()),
        "duplicate_compiles": sum(r["duplicate_compiles"] for r in gate.values()),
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


def verdict(first, second, negative, *, workload, expected_modules, scan, tree_of=solver_tree):
    """Stage TT E1 conclusion (PASS, FAIL or DIAGNOSTIC) with its reasons. ``scan`` is the identity of the import
    scan that gave ``expected_modules``: {"newton_file", "head"} of the verdict process's checkout."""
    fail, diagnostic = [], []
    device = first["device"]
    workload_sha = hashlib.sha256(json.dumps(workload, sort_keys=True).encode()).hexdigest()
    wanted = [i["id"] for i in workload.get("items", []) if device in i["devices"]]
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
        if census["workload"]["sha256"] != WORKLOAD_V1_SHA256:
            fail.append(f"{name}: workload is not the approved v1 file (D1)")
        if census.get("workload_json_sha256") != workload_sha:
            fail.append(f"{name}: the verdict's workload is not the one the run used")
        if census["tool_sha256"] != sha256(TOOL):
            fail.append(f"{name}: written by another census tool")
        if census.get("filtered"):
            fail.append(f"{name}: filtered workload")
        ran = [i["id"] for i in census["items"]]
        if ran != wanted:
            fail.append(f"{name}: items {ran} are not the workload's items for {device}: {wanted}")
        missing = [i["id"] for i in census["items"] if i["status"] != "PASS"]
        if missing:
            fail.append(f"{name}: workload items not run or failed: {missing}")
        if census.get("warp_version") != workload.get("warp_version"):
            diagnostic.append(
                f"{name}: Warp {census.get('warp_version')}, workload expects {workload.get('warp_version')}"
            )
        if not isinstance(census.get("env"), dict):
            fail.append(f"{name}: environment not recorded")
        overrides = sorted(k for k in census.get("env") or {} if k.startswith("WARP_") and k != "WARP_CACHE_PATH")
        if overrides:
            diagnostic.append(f"{name}: Warp environment overrides {overrides}")
    if second["source"]["start"]["head"] != first["source"]["start"]["head"]:
        fail.append("second run is on another commit")
    if (second["device"], second["cache"]) != (device, first["cache"]):
        fail.append("second run used another device or cache")
    if second.get("device_identity") != first.get("device_identity") or not first.get("device_identity"):
        fail.append(
            f"device identity differs or is missing: {first.get('device_identity')} / {second.get('device_identity')}"
        )
    if first["start_cache_entries"]:
        diagnostic.append(f"first run started with {first['start_cache_entries']} cache entries")
    gate = {name: r for name, r in first["modules"].items() if is_gate(name, workload)}
    if not gate:
        fail.append("no gate module was built")
    if not Path(scan.get("newton_file") or "/").is_relative_to(Path(first["worktree"]) / "newton"):
        fail.append(f"import scan used newton from {scan.get('newton_file')}, not the judged checkout")
    if scan.get("head") != first["source"]["start"]["head"]:
        fail.append(f"import scan at {scan.get('head')}, judged commit {first['source']['start']['head']}")
    if scan.get("status") != []:
        fail.append(f"import scan from a dirty or unrecorded checkout: {scan.get('status')}")
    absent = sorted(set(expected_modules) - set(gate))
    if not expected_modules or absent:
        fail.append(f"solver modules with kernels not built on {device}: {absent or 'empty import scan'}")
    multi = {name: r["hashes"] for name, r in gate.items() if len(r["hashes"]) > 1}
    if multi:
        fail.append(f"gate modules with several hashes on {device}: {sorted(multi)}")

    def count(value):
        return type(value) is int and value >= 0

    if not all(count(i.get("compiled")) and count(i.get("new_builds")) for i in second["items"]):
        fail.append("second run lacks non-negative build counters")
    compiled = sum(i.get("compiled") if count(i.get("compiled")) else 0 for i in second["items"])
    added = sum(i.get("new_builds") if count(i.get("new_builds")) else 0 for i in second["items"])
    if compiled or added:
        fail.append(f"second run compiled {compiled} module load(s) and added {added} cache build(s)")
    if negative is None:
        fail.append("negative control missing")
    else:
        neg_head = negative["source"]["start"]["head"]
        neg_multi = [n for n, r in negative["modules"].items() if is_gate(n, workload) and len(r["hashes"]) > 1]
        if negative["device"] != device or not neg_multi:
            fail.append("negative control has no gate module with several hashes on this device")
        if neg_head == first["source"]["start"]["head"]:
            fail.append("negative control was run on the judged commit")
        if tree_of(neg_head) != REFERENCE_SOLVER_TREE:
            fail.append(f"negative control {neg_head[:8]} does not have the trunk 765ac1e1 solver tree")
        if negative.get("filtered") or negative.get("start_cache_entries"):
            fail.append("negative control is filtered or did not start from an empty cache")
        if any(i["status"] not in ("PASS", "NOT_PRESENT") for i in negative["items"]):
            fail.append("negative control has failed workload items")
        if negative.get("counter_sha256") != counter_sha256() or first.get("counter_sha256") != counter_sha256():
            fail.append("negative control or judged run counted by another counter")
        if negative["source"]["start"]["status"] or negative["source"]["end"]["status"]:
            fail.append("negative control of a dirty checkout")
        if negative["source"]["start"]["head"] != negative["source"]["end"]["head"]:
            fail.append("negative control source changed during its run")
        if negative["workload"]["sha256"] != WORKLOAD_V1_SHA256 or not negative["workload"]["frozen"]:
            fail.append("negative control ran another workload")
        if negative.get("warp_version") != first.get("warp_version"):
            fail.append("negative control ran another Warp version")
        if negative.get("device_identity") != first.get("device_identity"):
            fail.append("negative control ran on another device")
        if not Path(negative.get("newton_file") or "/").is_relative_to(
            Path(negative.get("worktree") or "/x") / "newton"
        ):
            fail.append(f"negative control imported newton from {negative.get('newton_file')}, outside its checkout")
        if [i["id"] for i in negative["items"]] != wanted:
            fail.append(f"negative control items are not the workload's items for {device}")
        if not isinstance(negative.get("env"), dict):
            fail.append("negative control environment not recorded")
        elif any(k.startswith("WARP_") and k != "WARP_CACHE_PATH" for k in negative["env"]):
            fail.append("negative control ran with WARP_* overrides")
    conclusion = "FAIL" if fail else "DIAGNOSTIC" if diagnostic else "PASS"
    return {
        "e2e": "E1",
        "conclusion": conclusion,
        "fail": fail,
        "diagnostic": diagnostic,
        "device": device,
        "device_identity": first.get("device_identity"),
        "source_head": first["source"]["start"]["head"],
        "newton_file": first["newton_file"],
        "scan": scan,
        "counter_sha256": counter_sha256(),
        "warp_version": first.get("warp_version"),
        "gate_modules": len(gate),
        "expected_modules": len(expected_modules),
        "gate_distinct_builds_first": sum(len(r["hashes"]) for r in gate.values()),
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
    import newton  # noqa: PLC0415

    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    try:
        result = verdict(
            load(args.first),
            load(args.second),
            load(args.negative_control) if args.negative_control else None,
            workload=load(args.workload),
            expected_modules=expected_gate_modules(),
            scan=scan_identity(Path(newton.__file__).resolve()),
        )
    except (KeyError, TypeError, AttributeError, OSError, subprocess.CalledProcessError) as error:
        result = {"e2e": "E1", "conclusion": "FAIL", "fail": [f"census field missing or malformed: {error!r}"]}
        result.update(diagnostic=[], tool=str(TOOL), tool_sha256=sha256(TOOL))
    result["inputs"] = {
        str(p): sha256(p) for p in (args.first, args.second, args.negative_control, args.workload) if p is not None
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"E1 {result['conclusion']}: " + "; ".join(result["fail"] + result["diagnostic"]))
    return 0 if result["conclusion"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
