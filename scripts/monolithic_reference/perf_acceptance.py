# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verdicts of the P10b stage E2E (plan sections 2 and 5): timing runs of ``perf_paired``, bitwise traces of
``tet_bitwise_trace`` and breakdowns of ``perf_breakdown``/``perf_nsys``.

    python -m scripts.monolithic_reference.perf_acceptance noise --run RUN [--run RUN ...]
    python -m scripts.monolithic_reference.perf_acceptance freeze --draft DRAFT --noise RUN ... --output FROZEN
    python -m scripts.monolithic_reference.perf_acceptance negative --run RUN --protocol FROZEN
    python -m scripts.monolithic_reference.perf_acceptance e1|e2 --run RUN --protocol FROZEN --negative-control RUN \\
        [--declarations FILE]
    python -m scripts.monolithic_reference.perf_acceptance e3 --parent TRACE --child TRACE --pr PR-NN \\
        --declarations FILE --perturbed TRACE
    python -m scripts.monolithic_reference.perf_acceptance e3-chain --declarations FILE --records E3_VERDICT ...
    python -m scripts.monolithic_reference.perf_acceptance e4 --a DIR --b DIR [--e1 RUN --protocol FROZEN]

Every verdict is one of REFUSED (the inputs cannot be judged: a protocol or manifest copy that differs from the
committed file, a dirty or changed checkout, an import from elsewhere, a reused process, a missing negative
control), FAIL, DIAGNOSTIC (not the acceptance configuration: instrumented, graph off, wrong precision or GPU,
compilation inside the timed window, too many contended samples, the day's A/A noise above its bound, a negative
control) or PASS, and only PASS passes. Missing gates, targets, pairs or steps are FAIL, never skipped. Each
verdict records the sha256 of this tool and of every input it judged.
"""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SCHEMA = "p10b-perf-verdict/1"
TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
FIXTURES = TOOL.with_name("fixtures")
SUITE_FOR_COMMAND = {"e1": "e1", "e2": "e2", "negative": "negative-timing"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def committed(relative):
    """The bytes of a file at this tool's checkout HEAD, or None when it is not committed."""
    try:
        return subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None


class Findings:
    """Problems found while judging, by the verdict they force."""

    ORDER = ("REFUSED", "FAIL", "DIAGNOSTIC")

    def __init__(self):
        self.items = {key: [] for key in self.ORDER}

    def add(self, kind, message):
        self.items[kind].append(message)

    def verdict(self):
        for kind in self.ORDER:
            if self.items[kind]:
                return kind
        return "PASS"

    def as_dict(self):
        return {kind.lower(): msgs for kind, msgs in self.items.items() if msgs}


# ---------------------------------------------------------------- timing runs


def load_run(folder):
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    for entry in run["items"].values():
        for record in entry["samples"]:
            path = folder / record["file"]
            record["sample"] = json.loads(path.read_text()) if path.is_file() else None
    run["folder"] = str(folder)
    return run


def sequence(suite):
    order = [[index, side] for index, pair in enumerate(suite["pairs"]) for side in pair]
    if suite.get("final"):
        order.append([len(suite["pairs"]), suite["final"]])
    return order


def check_protocol_copy(path, findings, *, frozen):
    """The judged protocol must be byte-identical to the committed file; acceptance needs the frozen one."""
    path = Path(path).resolve()
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        relative = None
    content = committed(relative.as_posix()) if relative is not None else None
    if content is None or content != path.read_bytes():
        findings.add("REFUSED", f"protocol {path} is not byte-identical to a file committed at this tool's HEAD")
    protocol = json.loads(path.read_text())
    if frozen and (protocol.get("status") != "FROZEN" or not protocol.get("delta")):
        findings.add("REFUSED", f"protocol {path.name} is not a frozen protocol with delta")
    return protocol


def check_manifests(identity, findings, where):
    for key, name in (
        ("quick_manifest_sha256", "quick_cases_v1.json"),
        ("pr_manifest_sha256", "pr_e2e_cases_frozen_v1.json"),
    ):
        content = committed(f"scripts/monolithic_reference/fixtures/{name}")
        if content is None or identity.get(key) != hashlib.sha256(content).hexdigest():
            findings.add("REFUSED", f"{where}: {name} differs from the file committed at this tool's HEAD")


def check_samples(run, protocol, suite_name, findings, *, items=None):
    """Bindings of every sample of a timing run (plan section 5); returns {item: [(pair, side, sample)]}."""
    suite = protocol["suites"].get(suite_name)
    if suite is None:
        findings.add("REFUSED", f"suite {suite_name} is not in the protocol")
        return {}
    if run.get("suite") != suite_name:
        findings.add("REFUSED", f"run suite {run.get('suite')!r} is not {suite_name!r}")
    if run.get("protocol_sha256") != sha256(protocol["_path"]):
        findings.add("REFUSED", "the run used another protocol file than the one judged")
    tools = run.get("tools") or {}
    if tools.get("perf_sample") != sha256(TOOL.with_name("perf_sample.py")):
        findings.add("REFUSED", "the run's perf_sample differs from the one at this tool's checkout")
    if tools.get("perf_paired") != sha256(TOOL.with_name("perf_paired.py")):
        findings.add("REFUSED", "the run's perf_paired differs from the one at this tool's checkout")
    if run.get("negative_control"):
        findings.add("DIAGNOSTIC", f"negative-control run {run['negative_control']}: never an acceptance sample")
    wanted = items if items is not None else suite["items"]
    result, pids, side_identity, side_sources, scene_modules, sidecars = {}, [], {}, {}, {}, set()
    for item in wanted:
        entry = run["items"].get(item)
        if entry is None:
            findings.add("FAIL", f"{item}: no samples")
            continue
        spec = protocol["items"][item]
        if entry["order"] != sequence(suite):
            findings.add("REFUSED", f"{item}: sample order differs from the protocol")
        if entry.get("status") == "DIAGNOSTIC" or entry.get("discards", 0) > protocol["discard_limit"]:
            findings.add("DIAGNOSTIC", f"{item}: {entry.get('discards')} contended samples, over the discard limit")
        kept = {}
        for record in entry["samples"]:
            if record.get("discarded"):
                continue
            if record["index"] in kept:
                findings.add("REFUSED", f"{item}: two kept samples for position {record['index']}")
            kept[record["index"]] = record
        samples = []
        for index, (pair, side) in enumerate(sequence(suite)):
            record = kept.get(index)
            sample = record and record.get("sample")
            if sample is None:
                findings.add("FAIL", f"{item}: sample {index} ({side}) is missing")
                continue
            where = f"{item} sample {index} ({side})"
            if record["side"] != side:
                findings.add("REFUSED", f"{where}: recorded side {record['side']}")
            if sample.get("status") != "OK":
                findings.add("FAIL", f"{where}: {sample.get('error')}")
                continue
            check_sample(sample, spec, side, run, protocol, findings, where)
            pids.append(sample.get("pid"))
            identity = sample["identity"]
            key = (identity.get("checkout_head"), json.dumps(sample.get("source_before"), sort_keys=True))
            side_identity.setdefault(side, set()).add(identity.get("checkout_head"))
            side_sources.setdefault(side, set()).add(key[1])
            scene_modules.setdefault(side, set()).add(json.dumps(identity.get("scene_modules"), sort_keys=True))
            sidecar = tuple(identity.get(k) for k in ("asset_root", "asset_manifest_sha256", "frozen_inputs_sha256"))
            if None in sidecar:
                findings.add("REFUSED", f"{where}: a sidecar is missing (asset root, asset manifest or frozen inputs)")
            sidecars.add(sidecar)
            samples.append((pair, side, sample))
        result[item] = samples
    if len(pids) != len(set(pids)):
        findings.add("REFUSED", "two samples share a process id: every sample must be a fresh process")
    for side, heads in side_identity.items():
        if len(heads) > 1:
            findings.add("REFUSED", f"side {side} mixes checkout SHAs {sorted(heads)}")
    for side, sources in side_sources.items():
        if len(sources) > 1:
            findings.add("REFUSED", f"side {side}: source changed between samples")
    if len(sidecars) > 1:
        findings.add(
            "REFUSED", f"asset root, asset manifest or frozen inputs differ between samples: {sorted(sidecars)}"
        )
    if len(set().union(*scene_modules.values()) if scene_modules else set()) > 1:
        pins = protocol.get("scene_module_pins")
        if not pins:
            findings.add("REFUSED", "scene and timing modules differ between the sides and the protocol pins none")
    return result


def check_sample(sample, spec, side, run, protocol, findings, where):
    identity = sample.get("identity") or {}
    checkout = Path(run["checkouts"][side]["path"])
    newton_file = Path(identity.get("newton_file", "/"))
    if checkout not in newton_file.parents:
        findings.add("REFUSED", f"{where}: newton imported from {newton_file}, outside {checkout}")
    if identity.get("checkout_head") != run["checkouts"][side]["head"]:
        findings.add("REFUSED", f"{where}: sample SHA {identity.get('checkout_head')} is not the run's checkout SHA")
    if identity.get("checkout_status"):
        findings.add("REFUSED", f"{where}: dirty checkout ({identity['checkout_status']!r})")
    if sample.get("source_before") != sample.get("source_after"):
        findings.add("REFUSED", f"{where}: source changed during the sample")
    if identity.get("tool_sha256") != (run.get("tools") or {}).get("perf_sample"):
        findings.add("REFUSED", f"{where}: perf_sample hash differs from the run's")
    check_manifests(identity, findings, where)
    env = identity.get("env") or {}
    if env.get("CUDA_LAUNCH_BLOCKING") not in (None, "", "0"):
        findings.add("DIAGNOSTIC", f"{where}: CUDA_LAUNCH_BLOCKING={env['CUDA_LAUNCH_BLOCKING']}")
    if sample.get("instrumented"):
        findings.add("DIAGNOSTIC", f"{where}: instrumented sample")
    m = sample.get("measurement") or {}
    if m.get("precision") != spec["precision"]:
        findings.add("DIAGNOSTIC", f"{where}: precision {m.get('precision')} is not {spec['precision']}")
    if m.get("graph") is not True:
        findings.add("DIAGNOSTIC", f"{where}: CUDA graphs not in use")
    boundaries = m.get("boundaries") or []
    if len(boundaries) != 4:
        findings.add("REFUSED", f"{where}: {len(boundaries)} GPU-idle records, expected 4")
    names = {b.get("name") for b in boundaries}
    if protocol.get("gpu_name") and names != {protocol["gpu_name"]}:
        findings.add("DIAGNOSTIC", f"{where}: GPU {sorted(map(str, names))} is not {protocol['gpu_name']}")
    if any(b.get("other_compute_apps") for b in boundaries):
        findings.add("REFUSED", f"{where}: kept although another compute process was on the GPU")
    builds = m.get("builds") or {}
    if builds.get("measured", 1) != 0:
        findings.add("DIAGNOSTIC", f"{where}: {builds.get('measured')} module builds inside the timed window")
    if m.get("steps") != m.get("expected_steps") or m.get("warmup_steps", m.get("expected_steps")) != m.get(
        "expected_steps"
    ):
        findings.add("FAIL", f"{where}: {m.get('steps')} timed steps of {m.get('expected_steps')}")
    gates = m.get("gates") or {}
    for phase in ("warmup", "measured"):
        if gates.get(phase) != "PASS":
            findings.add("FAIL", f"{where}: frozen gates {gates.get(phase)} in the {phase} window")
    if m.get("source_unchanged") is False:
        findings.add("REFUSED", f"{where}: the benchmark saw its source change")
    if sample.get("delay_ms"):
        findings.add("DIAGNOSTIC", f"{where}: negative-control delay {sample['delay_ms']} ms")


def pair_ratios(samples):
    """t_B / t_A of each AB or BA pair ("AB"), and t_2 / t_1 of each AA pair ("AA")."""
    by_pair = {}
    for pair, side, sample in samples:
        by_pair.setdefault(pair, []).append((side, sample["measurement"]["seconds"]))
    ratios = {"AB": [], "AA": []}
    for entries in by_pair.values():
        if len(entries) != 2:
            continue
        sides = "".join(side for side, _ in entries)
        if sides in ("AB", "BA"):
            times = dict(entries)
            ratios["AB"].append(times["B"] / times["A"])
        elif sides == "AA":
            ratios["AA"].append(entries[1][1] / entries[0][1])
    return ratios


def stopped(sample):
    counts = sample["measurement"].get("counts") or {}
    return int(counts.get("STOPPED_ACCEPTED", counts.get("stopped_steps", 0)) or 0)


def load_protocol(path, findings, *, frozen):
    protocol = check_protocol_copy(path, findings, frozen=frozen)
    protocol["_path"] = str(Path(path).resolve())
    return protocol


def noise(runs):
    """delta of each item: the largest |t_A2 / t_A1 - 1| over its A/A pairs."""
    findings, result = Findings(), {}
    for folder in runs:
        run = load_run(folder)
        protocol = load_protocol(run["protocol"], findings, frozen=False)
        samples = check_samples(run, protocol, run["suite"], findings)
        for item, entries in samples.items():
            aa = pair_ratios(entries)["AA"]
            if not aa:
                findings.add("FAIL", f"{item}: no A/A pair")
                continue
            result[item] = {"delta": max(abs(r - 1.0) for r in aa), "pairs": aa, "run": str(folder)}
    return {
        "schema": SCHEMA,
        "command": "noise",
        "verdict": findings.verdict(),
        "findings": findings.as_dict(),
        "items": result,
    }


def freeze(draft_path, noise_runs, output):
    """Write the frozen protocol: the draft plus delta from the A/A runs; refuses a noise verdict other than PASS."""
    result = noise(noise_runs)
    if result["verdict"] != "PASS":
        raise ValueError(f"noise runs are not clean: {result['findings']}")
    draft = json.loads(Path(draft_path).read_text())
    if draft.get("status") != "DRAFT":
        raise ValueError("freeze starts from the DRAFT protocol")
    measured = {item: round(entry["delta"], 6) for item, entry in result["items"].items()}
    needed = set()
    for name in ("e1", "e2"):
        needed |= set(draft["suites"][name]["items"])
    missing = sorted(needed - set(measured))
    if missing:
        raise ValueError(f"no A/A noise for {missing}")
    frozen = dict(draft, status="FROZEN", delta=measured)
    frozen["noise_runs"] = {str(Path(r).resolve()): sha256(Path(r) / "run.json") for r in noise_runs}
    Path(output).write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def negative(run_dir, protocol_path):
    """A negative-control run must be judged slower than 1 + delta on every item."""
    findings = Findings()
    protocol = load_protocol(protocol_path, findings, frozen=True)
    run = load_run(run_dir)
    if not run.get("negative_control"):
        findings.add("REFUSED", "not a negative-control run")
    inner = Findings()
    samples = check_samples(run, protocol, SUITE_FOR_COMMAND["negative"], inner)
    for kind in ("REFUSED", "FAIL"):
        for message in inner.items[kind]:
            findings.add(kind, message)
    detected = {}
    for item, entries in samples.items():
        ratios = pair_ratios(entries)["AB"]
        delta = (protocol.get("delta") or {}).get(item)
        if not ratios or delta is None:
            findings.add("FAIL", f"{item}: no ratio or no delta")
            continue
        mean = float(np.mean(ratios))
        detected[item] = {"mean_ratio": mean, "limit": 1.0 + delta, "slower": mean > 1.0 + delta}
        if not detected[item]["slower"]:
            findings.add("FAIL", f"{item}: injected delay not detected ({mean:.4f} <= {1 + delta:.4f})")
    verdict = findings.verdict()
    return {
        "schema": SCHEMA,
        "command": "negative",
        "verdict": "DETECTED" if verdict == "PASS" else verdict,
        "findings": findings.as_dict(),
        "items": detected,
        "run": str(run_dir),
        "delay": run.get("negative_control"),
        "tools": run.get("tools"),
        "tool_sha256": sha256(TOOL),
    }


def require_negative(folder, protocol_path, run, findings):
    if folder is None:
        findings.add("REFUSED", "no timing negative control given")
        return None
    result = negative(folder, protocol_path)
    if result["verdict"] != "DETECTED":
        findings.add("REFUSED", f"the timing negative control {folder} is {result['verdict']}, not DETECTED")
    if result.get("tools") != run.get("tools"):
        findings.add("REFUSED", "the negative control ran with other runner or sample tools than the judged run")
    return {"run": str(folder), "verdict": result["verdict"], "items": result["items"]}


def declared_stopped(declarations_path):
    if declarations_path is None:
        return set()
    data = json.loads(Path(declarations_path).read_text())
    return {pr for pr, entry in (data.get("prs") or {}).items() if entry.get("stopped_changes")}


def timing_verdict(command, run_dir, protocol_path, negative_dir, declarations_path=None, extension_dir=None):
    findings = Findings()
    protocol = load_protocol(protocol_path, findings, frozen=True)
    run = load_run(run_dir)
    samples = check_samples(run, protocol, SUITE_FOR_COMMAND[command], findings)
    extra = {}
    if extension_dir is not None:
        if command != "e1":
            findings.add("REFUSED", "only E1 has an extension rule")
        else:
            extension = load_run(extension_dir)
            extra = check_samples(extension, protocol, "e1-extension", findings)
            if extension.get("checkouts") != run.get("checkouts"):
                findings.add("REFUSED", "the extension run measured other checkouts")
    control = require_negative(negative_dir, protocol_path, run, findings)
    suite = protocol["suites"][SUITE_FOR_COMMAND[command]]
    deltas = protocol.get("delta") or {}
    stopped_ok = declared_stopped(declarations_path)
    items = {}
    for item in suite["items"]:
        entries = samples.get(item)
        if not entries:
            continue
        ratios = pair_ratios(entries)
        delta = deltas.get(item)
        if delta is None:
            findings.add("FAIL", f"{item}: no frozen delta")
            continue
        day = max((abs(r - 1.0) for r in ratios["AA"]), default=None)
        if command == "e1":
            if day is None:
                findings.add("FAIL", f"{item}: no A/A pair on the day")
            elif day > protocol["day_noise_factor"] * delta:
                findings.add(
                    "DIAGNOSTIC", f"{item}: day A/A {day:.4f} > {protocol['day_noise_factor']} x delta {delta:.4f}"
                )
            limit = (suite.get("targets") or {}).get(item)
        else:
            precision = protocol["items"][item]["precision"]
            rule = (suite.get("limits") or {}).get(precision)
            limit = 1.0 + delta if rule == "1+delta" else rule
        if limit is None:
            findings.add("FAIL", f"{item}: no target or limit")
            continue
        if not ratios["AB"]:
            findings.add("FAIL", f"{item}: no AB/BA pair")
            continue
        mean = float(np.mean(ratios["AB"]))
        if item in extra:
            # The protocol's one extension: only when the first pairs straddle the target by less than delta.
            if abs(mean - limit) >= delta:
                findings.add(
                    "REFUSED", f"{item}: extension used although {mean:.4f} is not within delta of {limit:.4f}"
                )
            ratios["AB"] = ratios["AB"] + pair_ratios(extra[item])["AB"]
            mean = float(np.mean(ratios["AB"]))
        a_stop = sum(stopped(s) for _, side, s in entries if side == "A")
        b_stop = sum(stopped(s) for _, side, s in entries if side == "B")
        a_n = sum(1 for _, side, _ in entries if side == "A")
        b_n = sum(1 for _, side, _ in entries if side == "B")
        more_stopped = b_n and a_n and b_stop / b_n > a_stop / a_n
        if more_stopped and not stopped_ok:
            findings.add("FAIL", f"{item}: B publishes more STOPPED steps per window than A without a declaration")
        if mean > limit:
            findings.add("FAIL", f"{item}: mean ratio {mean:.4f} > {limit:.4f}")
        items[item] = {
            "mean_ratio": mean,
            "limit": limit,
            "pair_ratios": ratios["AB"],
            "spread": float(np.std(ratios["AB"])),
            "day_aa": ratios["AA"],
            "delta": delta,
            "stopped_per_window": {"A": a_stop / max(a_n, 1), "B": b_stop / max(b_n, 1)},
        }
    return {
        "schema": SCHEMA,
        "command": command,
        "verdict": findings.verdict(),
        "findings": findings.as_dict(),
        "items": items,
        "run": str(run_dir),
        "protocol_sha256": sha256(protocol_path),
        "negative_control": control,
        "declarations_sha256": sha256(declarations_path) if declarations_path else None,
        "checkouts": run["checkouts"],
        "tool_sha256": sha256(TOOL),
    }


# ---------------------------------------------------------------- bitwise traces


def _value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _applies(rule, stats):
    when = rule.get("when") or {}
    return all(_value(stats.get(k)) == v or stats.get(k) == v for k, v in when.items())


def declared_rules(declarations_path, pr):
    data = json.loads(Path(declarations_path).read_text())
    entry = (data.get("prs") or {}).get(pr, {})
    return entry, entry.get("stats", [])


def e3(parent_path, child_path, pr, declarations_path, perturbed_path):
    """Compare two traces step by step; only the PR's declared Stats relations may differ."""
    from scripts.monolithic_reference import tet_bitwise_trace as trace_tool  # noqa: PLC0415

    findings = Findings()
    parent, child = (json.loads(Path(p).read_text()) for p in (parent_path, child_path))
    entry, rules = declared_rules(declarations_path, pr)
    if entry.get("changes_numerics"):
        findings.add("REFUSED", f"{pr} is declared as changing numerics; judge it by re-qualification, not e3")
    for name, report in (("parent", parent), ("child", child)):
        if report["identity"].get("checkout_newton_status"):
            findings.add("REFUSED", f"{name} trace from a dirty newton/ tree")
    if parent["identity"].get("tool_sha256") != child["identity"].get("tool_sha256"):
        findings.add("REFUSED", "parent and child traces were taken with different trace tools")
    if trace_tool.inputs_differ(parent, child):
        findings.add("REFUSED", f"trace inputs differ: {trace_tool.inputs_differ(parent, child)}")
    # Negative control: the perturbed trace of the parent must compare DIFFERENT.
    if perturbed_path is None:
        findings.add("REFUSED", "no perturbed trace given (bitwise negative control)")
    else:
        perturbed = json.loads(Path(perturbed_path).read_text())
        if perturbed["identity"].get("tool_sha256") != parent["identity"].get("tool_sha256"):
            findings.add("REFUSED", "the perturbed trace was taken with another trace tool")
        verdicts = trace_tool.compare(parent, perturbed)
        if not any(v["verdict"] == "DIFFERENT" for v in verdicts.values()):
            findings.add("REFUSED", "the perturbed trace does not compare DIFFERENT: the comparison cannot see a bit")
    configs = {}
    keys = sorted(set(parent["scenes"]) | set(child["scenes"]))
    for key in keys:
        x, y = parent["scenes"].get(key), child["scenes"].get(key)
        if x is None or y is None or x["status"] != y["status"]:
            findings.add("FAIL", f"{key}: missing or differing status")
            continue
        if x["status"] in ("NOT_APPLICABLE", "NOT_RUN"):
            configs[key] = x["status"]
            continue
        if x["status"] != "TRACED":
            findings.add("FAIL", f"{key}: {x['status']}")
            continue
        if len(x["records"]) != len(y["records"]) or not x["records"]:
            findings.add("FAIL", f"{key}: traced step counts {len(x['records'])} and {len(y['records'])}")
            continue
        verdict = "IDENTICAL"
        for step, (ra, rb) in enumerate(zip(x["records"], y["records"], strict=True), 1):
            for field in ("state", "forces", "error"):
                if ra.get(field) != rb.get(field):
                    findings.add("FAIL", f"{key} step {step}: {field} differs (never allowed)")
                    verdict = "DIFFERENT"
            sa, sb = ra["stats"], rb["stats"]
            for name in sorted(set(sa) | set(sb)):
                if sa.get(name) == sb.get(name):
                    continue
                rule = next((r for r in rules if r["field"] == name), None)
                if rule is None:
                    findings.add("FAIL", f"{key} step {step}: undeclared Stats difference in {name}")
                    verdict = "DIFFERENT"
                    continue
                if rule.get("any"):
                    continue
                a, b = _value(sa.get(name)), _value(sb.get(name))
                expected = a + rule["delta"] if _applies(rule, sa) else a
                if b != expected:
                    findings.add("FAIL", f"{key} step {step}: {name} {a} -> {b}, declared {expected}")
                    verdict = "DIFFERENT"
            if verdict != "IDENTICAL":
                break
        configs[key] = verdict
    if not any(v == "IDENTICAL" for v in configs.values()):
        findings.add("FAIL", "no configuration compared IDENTICAL")
    return {
        "schema": SCHEMA,
        "command": "e3",
        "pr": pr,
        "verdict": "IDENTICAL" if findings.verdict() == "PASS" else findings.verdict(),
        "findings": findings.as_dict(),
        "configurations": configs,
        "parent": {"path": str(parent_path), "head": parent["identity"].get("checkout_head")},
        "child": {"path": str(child_path), "head": child["identity"].get("checkout_head")},
        "declaration_sha256": hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest(),
        "perturbed": str(perturbed_path) if perturbed_path else None,
        "tool_sha256": sha256(TOOL),
    }


def e3_chain(declarations_path, records):
    """Every PR is IDENTICAL to its parent within its declaration, or declared numerics-changing and re-qualified."""
    findings = Findings()
    data = json.loads(Path(declarations_path).read_text())
    prs = data.get("prs") or {}
    seen = {}
    for path in records:
        record = json.loads(Path(path).read_text())
        pr = record.get("pr")
        seen[pr] = record
        entry = prs.get(pr, {})
        digest = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
        if record.get("declaration_sha256") != digest:
            findings.add("REFUSED", f"{pr}: its declaration changed after the e3 verdict was taken")
        if record.get("verdict") != "IDENTICAL":
            findings.add("FAIL", f"{pr}: e3 verdict {record.get('verdict')}")
    for pr in data.get("order", []):
        entry = prs.get(pr, {})
        if entry.get("changes_numerics"):
            evidence = entry.get("requalification") or []
            if not evidence:
                findings.add("FAIL", f"{pr}: changes numerics without a re-qualification record")
            for item in evidence:
                if not Path(item).exists():
                    findings.add("FAIL", f"{pr}: re-qualification record {item} is missing")
        elif pr not in seen:
            findings.add("FAIL", f"{pr}: no e3 record")
    return {
        "schema": SCHEMA,
        "command": "e3-chain",
        "verdict": findings.verdict(),
        "findings": findings.as_dict(),
        "declarations_sha256": sha256(declarations_path),
        "records": [str(r) for r in records],
        "tool_sha256": sha256(TOOL),
    }


# ---------------------------------------------------------------- breakdowns

E4_FIELDS = (
    ("breakdown", "uninstrumented_ms_per_step"),
    ("breakdown", "phases"),
    ("breakdown", "reads_per_step"),
    ("breakdown", "assemblies_per_step"),
    ("breakdown", "newton_per_step"),
    ("breakdown", "pcg_per_step"),
    ("breakdown", "trials_per_step"),
    ("nsys", "gpu_busy_fraction"),
    ("nsys", "d2h_per_step"),
    ("nsys", "graph_launches_per_step"),
    ("nsys", "kernel_launches_per_step"),
    ("hard_steps", "causes"),
)


def e4(a_dir, b_dir, e1_run=None, protocol_path=None):
    """Both sides measured by the same tools with every field; uninstrumented totals agree with E1 within delta."""
    findings = Findings()
    sides = {}
    for side, folder in (("A", Path(a_dir)), ("B", Path(b_dir))):
        cases = {}
        for path in sorted(folder.glob("*/breakdown.json")):
            case = path.parent.name
            data = {"breakdown": json.loads(path.read_text())}
            for name in ("nsys", "hard_steps"):
                extra = path.parent / f"{name}.json"
                data[name] = json.loads(extra.read_text()) if extra.is_file() else None
            for group, field in E4_FIELDS:
                if data[group] is None or data[group].get(field) is None:
                    findings.add("FAIL", f"{side} {case}: missing {group}.{field}")
            cases[case] = data
        if not cases:
            findings.add("FAIL", f"{side}: no breakdown in {folder}")
        sides[side] = cases
    if set(sides.get("A", {})) != set(sides.get("B", {})):
        findings.add("FAIL", "the sides cover different cases")
    tools = {
        side: {
            case: (
                d["breakdown"].get("tool_sha256"),
                (d["nsys"] or {}).get("tool_sha256"),
                (d["breakdown"].get("scopes_sha256")),
            )
            for case, d in cases.items()
        }
        for side, cases in sides.items()
    }
    if len({t for cases in tools.values() for t in cases.values()}) > 1:
        findings.add("REFUSED", "the sides were measured with different tools or scope lists")
    for side, cases in sides.items():
        for case, d in cases.items():
            if d["breakdown"].get("missing_scopes"):
                findings.add("FAIL", f"{side} {case}: scopes missing {d['breakdown']['missing_scopes']}")
    if e1_run is not None:
        protocol = json.loads(Path(protocol_path).read_text())
        run = load_run(e1_run)
        for side, cases in sides.items():
            for case, d in cases.items():
                item = d["breakdown"].get("item")
                entry = run["items"].get(item)
                delta = (protocol.get("delta") or {}).get(item)
                if entry is None or delta is None:
                    continue
                times = [
                    r["sample"]["measurement"]["seconds"] / r["sample"]["measurement"]["steps"] * 1000.0
                    for r in entry["samples"]
                    if r.get("sample")
                    and r["side"] == side
                    and not r.get("discarded")
                    and r["sample"].get("status") == "OK"
                ]
                if times and abs(d["breakdown"]["uninstrumented_ms_per_step"] / np.mean(times) - 1.0) > 2 * delta:
                    findings.add("FAIL", f"{side} {case}: breakdown total disagrees with E1 beyond 2 delta")
    return {
        "schema": SCHEMA,
        "command": "e4",
        "verdict": findings.verdict(),
        "findings": findings.as_dict(),
        "cases": {side: sorted(cases) for side, cases in sides.items()},
        "tool_sha256": sha256(TOOL),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    n = sub.add_parser("noise")
    n.add_argument("--run", type=Path, action="append", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--draft", type=Path, required=True)
    f.add_argument("--noise", type=Path, nargs="+", required=True)
    f.add_argument("--output", type=Path, required=True)
    g = sub.add_parser("negative")
    g.add_argument("--run", type=Path, required=True)
    g.add_argument("--protocol", type=Path, required=True)
    for name in ("e1", "e2"):
        e = sub.add_parser(name)
        e.add_argument("--run", type=Path, required=True)
        e.add_argument("--protocol", type=Path, required=True)
        e.add_argument("--negative-control", type=Path)
        e.add_argument("--declarations", type=Path)
        e.add_argument("--extension", type=Path, help="E1 only: the protocol's one extension run")
    t = sub.add_parser("e3")
    t.add_argument("--parent", type=Path, required=True)
    t.add_argument("--child", type=Path, required=True)
    t.add_argument("--pr", required=True)
    t.add_argument("--declarations", type=Path, required=True)
    t.add_argument("--perturbed", type=Path)
    c = sub.add_parser("e3-chain")
    c.add_argument("--declarations", type=Path, required=True)
    c.add_argument("--records", type=Path, nargs="+", required=True)
    b = sub.add_parser("e4")
    b.add_argument("--a", type=Path, required=True)
    b.add_argument("--b", type=Path, required=True)
    b.add_argument("--e1", type=Path)
    b.add_argument("--protocol", type=Path)
    for name, p in sub.choices.items():
        if name != "freeze":
            p.add_argument("--verdict", type=Path, help="write the full verdict JSON here")
    args = parser.parse_args(argv)
    if args.command == "noise":
        result = noise(args.run)
    elif args.command == "freeze":
        frozen = freeze(args.draft, args.noise, args.output)
        print(json.dumps({"status": frozen["status"], "delta": frozen["delta"]}))
        return 0
    elif args.command == "negative":
        result = negative(args.run, args.protocol)
    elif args.command in ("e1", "e2"):
        result = timing_verdict(
            args.command, args.run, args.protocol, args.negative_control, args.declarations, args.extension
        )
    elif args.command == "e3":
        result = e3(args.parent, args.child, args.pr, args.declarations, args.perturbed)
    elif args.command == "e3-chain":
        result = e3_chain(args.declarations, args.records)
    else:
        if args.e1 is not None and args.protocol is None:
            parser.error("--e1 needs --protocol")
        result = e4(args.a, args.b, args.e1, args.protocol)
    text = json.dumps(result, indent=1, default=str)
    if args.verdict is not None:
        args.verdict.write_text(text + "\n")
    print(
        json.dumps(
            {"command": result["command"], "verdict": result["verdict"], "findings": result["findings"]}, default=str
        )
    )
    return 0 if result["verdict"] in ("PASS", "IDENTICAL", "DETECTED") else 1


if __name__ == "__main__":
    sys.exit(main())
