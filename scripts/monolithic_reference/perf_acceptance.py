# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verdicts of the P10b stage E2E (plan sections 2 and 5): timing runs of ``perf_paired``, bitwise traces of
``tet_bitwise_trace`` and breakdowns of ``perf_breakdown``/``perf_nsys``.

    python -m scripts.monolithic_reference.perf_acceptance noise --run RUN [--run RUN ...]
    python -m scripts.monolithic_reference.perf_acceptance freeze --draft DRAFT --noise RUN ... --output FROZEN
    python -m scripts.monolithic_reference.perf_acceptance negative --run RUN --protocol FROZEN
    python -m scripts.monolithic_reference.perf_acceptance e1 --run RUN --protocol FROZEN --expect-b SHA \\
        --negative-control RUN --declarations FILE [--extension RUN]
    python -m scripts.monolithic_reference.perf_acceptance e2 --run RUN --protocol FROZEN --expect-b SHA \\
        --negative-control RUN --declarations FILE --quick QUICK_RESULT
    python -m scripts.monolithic_reference.perf_acceptance e3 --protocol PROTOCOL --parent TRACE --child TRACE \\
        --expect-parent SHA --expect-child SHA --pr PR-NN --declarations FILE --perturbed TRACE
    python -m scripts.monolithic_reference.perf_acceptance e3-chain --protocol PROTOCOL --declarations FILE \\
        --head SHA --records E3_VERDICT ...
    python -m scripts.monolithic_reference.perf_acceptance e4 --protocol FROZEN --a DIR --b DIR --e1 RUN

Every verdict is REFUSED (the inputs cannot be judged), FAIL, DIAGNOSTIC (not the acceptance configuration) or
PASS (IDENTICAL for e3, DETECTED for a negative control), and only those pass. Missing fields, gates, targets,
pairs, steps or configurations never default to a passing value. A is the protocol's ``baseline_sha``; B is the
SHA named on the command line. Every verdict records the sha256 of each input it judged and the judge's own
checkout HEAD; a judge running from a dirty tree refuses.
"""

import argparse
import ast
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

SCHEMA = "p10b-perf-verdict/2"
TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
SUITE_FOR_COMMAND = {"e1": "e1", "e2": "e2", "negative": "negative-timing"}
REQUALIFIED = {"CLEAN", "CLEAN_WITH_RETRIES", "KNOWN_ONLY", "PASS"}
IDENTITY_FIELDS = (
    "newton_file",
    "checkout_head",
    "tool_sha256",
    "quick_manifest_sha256",
    "pr_manifest_sha256",
    "asset_root",
    "asset_manifest_sha256",
    "frozen_inputs_sha256",
    "warp",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def committed(relative):
    """The bytes of a file at this tool's checkout HEAD, or None when it is not committed."""
    try:
        return subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None


def checkout_state():
    """(HEAD, porcelain status of newton/ and scripts/) of the judge's checkout; status None when git fails."""
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL)
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", "newton", "scripts"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return head.strip(), status.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, None


def is_ancestor(parent, child):
    """Whether ``parent`` is an ancestor of ``child`` in the judge's repository."""
    done = subprocess.run(
        ["git", "merge-base", "--is-ancestor", parent, child], cwd=ROOT, capture_output=True, check=False
    )
    return done.returncode == 0


class Findings:
    """Problems found while judging, by the verdict they force."""

    ORDER = ("REFUSED", "FAIL", "DIAGNOSTIC")

    def __init__(self):
        self.items = {key: [] for key in self.ORDER}

    def add(self, kind, message):
        self.items[kind].append(message)

    def merge(self, other, kinds=ORDER):
        for kind in kinds:
            self.items[kind].extend(other.items[kind])

    def verdict(self, passed="PASS"):
        for kind in self.ORDER:
            if self.items[kind]:
                return kind
        return passed

    def as_dict(self):
        return {kind.lower(): msgs for kind, msgs in self.items.items() if msgs}


def judge_identity(findings):
    """The judge's own identity; a dirty judge tree refuses."""
    head, status = checkout_state()
    if status is None or status:
        findings.add("REFUSED", f"the judge runs from an unknown or dirty tree ({status!r})")
    return {"tool_sha256": sha256(TOOL), "checkout_head": head, "checkout_status": status}


def outcome(command, findings, passed="PASS", **fields):
    identity = judge_identity(findings)
    return {
        "schema": SCHEMA,
        "command": command,
        "verdict": findings.verdict(passed),
        "findings": findings.as_dict(),
        "judge": identity,
        **fields,
    }


# ---------------------------------------------------------------- protocol


def check_protocol_copy(path, findings, *, frozen):
    """The judged protocol must be byte-identical to a committed file; acceptance needs the frozen one."""
    path = Path(path).resolve()
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        relative = None
    content = committed(relative.as_posix()) if relative is not None else None
    if content is None or content != path.read_bytes():
        findings.add("REFUSED", f"protocol {path} is not byte-identical to a file committed at the judge's HEAD")
    protocol = json.loads(path.read_text())
    if frozen and (protocol.get("status") != "FROZEN" or not protocol.get("delta")):
        findings.add("REFUSED", f"protocol {path.name} is not a frozen protocol with delta")
    if not protocol.get("baseline_sha"):
        findings.add("REFUSED", f"protocol {path.name} pins no baseline_sha")
    protocol["_path"] = str(path)
    return protocol


def check_manifests(identity, findings, where):
    for key, name in (
        ("quick_manifest_sha256", "quick_cases_v1.json"),
        ("pr_manifest_sha256", "pr_e2e_cases_frozen_v1.json"),
    ):
        content = committed(f"scripts/monolithic_reference/fixtures/{name}")
        if content is None or identity.get(key) != hashlib.sha256(content).hexdigest():
            findings.add("REFUSED", f"{where}: {name} differs from the file committed at the judge's HEAD")


# ---------------------------------------------------------------- timing runs


def load_run(folder):
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text())
    for entry in run["items"].values():
        for record in entry["samples"]:
            path = folder / record["file"]
            record["sample"] = json.loads(path.read_text()) if path.is_file() else None
            record["sha_ok"] = path.is_file() and record.get("sha256") == sha256(path)
    run["folder"] = str(folder)
    run["run_sha256"] = sha256(folder / "run.json")
    return run


def sequence(suite):
    order = [[index, side] for index, pair in enumerate(suite["pairs"]) for side in pair]
    if suite.get("final"):
        order.append([len(suite["pairs"]), suite["final"]])
    return order


def _positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def stopped(sample):
    """STOPPED publications of a sample's timed window, or None when its counts are missing or incomplete."""
    m = sample.get("measurement") or {}
    counts = m.get("counts")
    if not isinstance(counts, dict) or not counts:
        return None
    if "stopped_steps" in counts:
        value = counts["stopped_steps"]
        return value if isinstance(value, int) else None
    if sum(counts.values()) != m.get("steps"):
        return None
    return int(counts.get("STOPPED_ACCEPTED", 0))


def check_sample(sample, record, spec, side, run, protocol, findings, where):
    identity = sample.get("identity") or {}
    missing = [k for k in IDENTITY_FIELDS if identity.get(k) is None]
    if missing:
        findings.add("REFUSED", f"{where}: identity fields missing {missing}")
    if not isinstance(identity.get("checkout_status"), str):
        findings.add("REFUSED", f"{where}: unknown checkout status")
    elif identity["checkout_status"]:
        findings.add("REFUSED", f"{where}: dirty checkout ({identity['checkout_status']!r})")
    checkout = Path(run["checkouts"][side]["path"])
    newton_file = Path(identity.get("newton_file") or "/")
    if checkout not in newton_file.parents:
        findings.add("REFUSED", f"{where}: newton imported from {newton_file}, outside {checkout}")
    if identity.get("checkout_head") != run["checkouts"][side]["head"]:
        findings.add("REFUSED", f"{where}: sample SHA {identity.get('checkout_head')} is not the run's checkout SHA")
    before, after = sample.get("source_before"), sample.get("source_after")
    if not before or not after:
        findings.add("REFUSED", f"{where}: source hashes missing")
    elif before != after:
        findings.add("REFUSED", f"{where}: source changed during the sample")
    if identity.get("tool_sha256") != (run.get("tools") or {}).get("perf_sample"):
        findings.add("REFUSED", f"{where}: perf_sample hash differs from the run's")
    if not (sample.get("closure") or {}).get("harness"):
        findings.add("REFUSED", f"{where}: no import closure")
    check_manifests(identity, findings, where)
    env = identity.get("env") or {}
    if env.get("CUDA_LAUNCH_BLOCKING") not in (None, "", "0"):
        findings.add("DIAGNOSTIC", f"{where}: CUDA_LAUNCH_BLOCKING={env['CUDA_LAUNCH_BLOCKING']}")
    if env.get("WARP_CACHE_PATH") != (run.get("caches") or {}).get(side):
        findings.add("DIAGNOSTIC", f"{where}: WARP_CACHE_PATH is not the run's side-{side} cache")
    if sample.get("instrumented") is not False:
        if sample.get("instrumented"):
            findings.add("DIAGNOSTIC", f"{where}: instrumented sample")
        else:
            findings.add("REFUSED", f"{where}: instrumentation not recorded")
    if sample.get("delay_ms"):
        findings.add("DIAGNOSTIC", f"{where}: negative-control delay {sample['delay_ms']} ms")
    m = sample.get("measurement") or {}
    if m.get("precision") != spec["precision"]:
        findings.add("DIAGNOSTIC", f"{where}: precision {m.get('precision')} is not {spec['precision']}")
    if m.get("graph") is not True:
        findings.add("DIAGNOSTIC", f"{where}: CUDA graphs not in use")
    if m.get("device") != protocol.get("device", "cuda:0"):
        findings.add("DIAGNOSTIC", f"{where}: device {m.get('device')}")
    boundaries = sample.get("boundaries") or []
    if len(boundaries) != 4 or any("other_compute_apps" not in b for b in boundaries):
        findings.add("REFUSED", f"{where}: {len(boundaries)} GPU-idle records, expected 4")
    if any(b.get("other_compute_apps") for b in boundaries):
        findings.add("REFUSED", f"{where}: kept although another compute process was on the GPU")
    if record.get("before") != [] or record.get("after") != []:
        findings.add("REFUSED", f"{where}: the runner's idle check before and after the sample is missing or busy")
    builds = (m.get("builds") or {}).get("measured")
    if builds != 0:
        findings.add("DIAGNOSTIC", f"{where}: module builds inside the timed window: {builds}")
    steps, expected, warmup = m.get("steps"), m.get("expected_steps"), m.get("warmup_steps")
    if not isinstance(expected, int) or steps != expected or warmup != expected:
        findings.add("FAIL", f"{where}: {steps} timed and {warmup} warm-up steps of {expected}")
    if not _positive(m.get("seconds")):
        findings.add("FAIL", f"{where}: timed seconds {m.get('seconds')!r}")
    if not isinstance(m.get("captures"), int):
        findings.add("FAIL", f"{where}: capture count not recorded")
    gates = m.get("gates") or {}
    for phase in ("warmup", "measured"):
        if gates.get(phase) != "PASS":
            findings.add("FAIL", f"{where}: frozen gates {gates.get(phase)} in the {phase} window")
    if spec["kind"] == "quick" and m.get("source_unchanged") is not True:
        findings.add("REFUSED", f"{where}: the benchmark did not confirm its source unchanged")
    if stopped(sample) is None:
        findings.add("FAIL", f"{where}: publication counts missing")


def check_closures(closures, protocol, findings):
    """Harness modules (everything imported from a checkout outside the solver) are equal for the baseline and the
    judged checkout, or pinned. Closures are keyed by role: "A" for the baseline checkout, "B" for any other, so a
    negative control (the baseline on both sides) is held to the baseline's pins."""
    pins = protocol.get("harness_pins") or {}
    for path, sides in sorted(closures.items()):
        if path in pins:
            for side, digests in sides.items():
                if digests != {pins[path].get(side)}:
                    findings.add(
                        "REFUSED", f"{path}: role {side} imported {sorted(digests)}, pinned {pins[path].get(side)}"
                    )
            continue
        values = set().union(*sides.values())
        if len(sides) == 2 and len(values) > 1:
            findings.add(
                "REFUSED", f"harness module {path} differs between baseline and judged checkout and is not pinned"
            )
        elif any(len(d) > 1 for d in sides.values()):
            findings.add("REFUSED", f"harness module {path} changed between samples of one side")


def check_samples(run, protocol, suite_name, findings, *, expect, items=None):
    """Bindings of every kept sample of a timing run (plan section 5); returns {item: [(pair, side, sample)]}."""
    suite = protocol["suites"].get(suite_name)
    if suite is None:
        findings.add("REFUSED", f"suite {suite_name} is not in the protocol")
        return {}
    if run.get("suite") != suite_name:
        findings.add("REFUSED", f"run suite {run.get('suite')!r} is not {suite_name!r}")
    if run.get("protocol_sha256") != sha256(protocol["_path"]):
        findings.add("REFUSED", "the run used another protocol file than the one judged")
    tools = run.get("tools") or {}
    for name in ("perf_sample", "perf_paired"):
        if tools.get(name) != sha256(TOOL.with_name(f"{name}.py")):
            findings.add("REFUSED", f"the run's {name} differs from the one at the judge's checkout")
    if run.get("negative_control"):
        findings.add("DIAGNOSTIC", f"negative-control run {run['negative_control']}: never an acceptance sample")
    for side, sha in expect.items():
        if sha is not None and run["checkouts"][side]["head"] != sha:
            findings.add("REFUSED", f"side {side} measured {run['checkouts'][side]['head']}, not {sha}")
    found, pids, heads, sources, closures, sidecars, machine = {}, [], {}, {}, {}, set(), set()
    for item in suite["items"] if items is None else items:
        entry = run["items"].get(item)
        if entry is None:
            findings.add("FAIL", f"{item}: no samples")
            continue
        spec = protocol["items"][item]
        if entry["order"] != sequence(suite):
            findings.add("REFUSED", f"{item}: sample order differs from the protocol")
        discards = sum(1 for r in entry["samples"] if r.get("discarded"))
        if discards != entry.get("discards"):
            findings.add("REFUSED", f"{item}: run.json counts {entry.get('discards')} discards, the records {discards}")
        if entry.get("status") == "DIAGNOSTIC" or discards > protocol["discard_limit"]:
            findings.add("DIAGNOSTIC", f"{item}: {discards} contended samples, over the discard limit")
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
            where = f"{item} sample {index} ({side})"
            if sample is None:
                findings.add("FAIL", f"{where} is missing")
                continue
            if not record.get("sha_ok"):
                findings.add("REFUSED", f"{where}: the sample file does not match the sha256 in run.json")
            if record["side"] != side:
                findings.add("REFUSED", f"{where}: recorded side {record['side']}")
            if sample.get("status") != "OK":
                findings.add("FAIL", f"{where}: {sample.get('error')}")
                continue
            check_sample(sample, record, spec, side, run, protocol, findings, where)
            identity = sample["identity"]
            pids.append(sample.get("pid"))
            heads.setdefault(side, set()).add(identity.get("checkout_head"))
            sources.setdefault(side, set()).add(json.dumps(sample.get("source_before"), sort_keys=True))
            role = "A" if identity.get("checkout_head") == protocol.get("baseline_sha") else "B"
            for path, digest in ((sample.get("closure") or {}).get("harness") or {}).items():
                closures.setdefault(path, {}).setdefault(role, set()).add(digest)
            sidecars.add(
                tuple(identity.get(k) for k in ("asset_root", "asset_manifest_sha256", "frozen_inputs_sha256"))
            )
            for boundary in sample.get("boundaries") or []:
                machine.add((boundary.get("name"), boundary.get("driver_version"), identity.get("warp")))
            samples.append((pair, side, sample))
        found[item] = samples
    if len(pids) != len(set(pids)):
        findings.add("REFUSED", "two samples share a process id: every sample must be a fresh process")
    for side, values in heads.items():
        if len(values) > 1:
            findings.add("REFUSED", f"side {side} mixes checkout SHAs {sorted(map(str, values))}")
    for side, values in sources.items():
        if len(values) > 1:
            findings.add("REFUSED", f"side {side}: source changed between samples")
    if len(sidecars) > 1:
        findings.add(
            "REFUSED",
            f"asset root, asset manifest or frozen inputs differ between samples: {sorted(map(str, sidecars))}",
        )
    check_closures(closures, protocol, findings)
    if len(machine) > 1 or (machine and next(iter(machine))[0] != protocol.get("gpu_name")):
        findings.add(
            "DIAGNOSTIC",
            f"GPU, driver or Warp differ from the protocol or between samples: {sorted(map(str, machine))}",
        )
    return found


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


def noise(runs):
    """delta of each item: the largest |t_A2 / t_A1 - 1| over its A/A pairs in all runs."""
    findings, items, inputs = Findings(), {}, {}
    for folder in runs:
        run = load_run(folder)
        inputs[str(folder)] = run["run_sha256"]
        protocol = check_protocol_copy(run["protocol"], findings, frozen=False)
        samples = check_samples(
            run, protocol, run["suite"], findings, expect={"A": protocol.get("baseline_sha"), "B": None}
        )
        for item, entries in samples.items():
            aa = pair_ratios(entries)["AA"]
            if not aa:
                findings.add("FAIL", f"{item}: no A/A pair in {folder}")
                continue
            entry = items.setdefault(item, {"pairs": [], "runs": []})
            entry["pairs"] += aa
            entry["runs"].append(str(folder))
    for entry in items.values():
        entry["delta"] = max(abs(r - 1.0) for r in entry["pairs"])
    return outcome("noise", findings, items=items, inputs=inputs)


def freeze(draft_path, noise_runs, output):
    """Write the frozen protocol: the draft plus delta from its own A/A runs; refuses anything else."""
    result = noise(noise_runs)
    if result["verdict"] != "PASS":
        raise ValueError(f"noise runs are not clean: {result['findings']}")
    draft = json.loads(Path(draft_path).read_text())
    if draft.get("status") != "DRAFT":
        raise ValueError("freeze starts from the DRAFT protocol")
    for folder in noise_runs:
        if json.loads((Path(folder) / "run.json").read_text()).get("protocol_sha256") != sha256(draft_path):
            raise ValueError(f"{folder} ran another protocol than the draft {draft_path}")
    measured = {item: round(entry["delta"], 6) for item, entry in result["items"].items()}
    needed = set()
    for name in ("e1", "e2"):
        needed |= set(draft["suites"][name]["items"])
    missing = sorted(needed - set(measured))
    if missing:
        raise ValueError(f"no A/A noise for {missing}")
    frozen = dict(draft, status="FROZEN", delta={k: measured[k] for k in sorted(needed)})
    frozen["noise_runs"] = {str(Path(r).resolve()): sha256(Path(r) / "run.json") for r in noise_runs}
    Path(output).write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def negative(run_dir, protocol_path):
    """A negative-control run (B = A plus the protocol's delay) must be judged slower than 1 + delta everywhere."""
    findings = Findings()
    protocol = check_protocol_copy(protocol_path, findings, frozen=True)
    run = load_run(run_dir)
    control = protocol.get("negative_control") or {}
    if not run.get("negative_control"):
        findings.add("REFUSED", "not a negative-control run")
    elif run["negative_control"].get("delay_ms") != control.get("delay_ms"):
        findings.add(
            "REFUSED",
            f"delay {run['negative_control'].get('delay_ms')} ms is not the protocol's {control.get('delay_ms')}",
        )
    inner = Findings()
    baseline = protocol.get("baseline_sha")
    samples = check_samples(run, protocol, SUITE_FOR_COMMAND["negative"], inner, expect={"A": baseline, "B": baseline})
    findings.merge(inner, ("REFUSED", "FAIL"))
    detected = {}
    for item, entries in samples.items():
        ratios = pair_ratios(entries)["AB"]
        delta = (protocol.get("delta") or {}).get(item)
        if not ratios or delta is None:
            findings.add("FAIL", f"{item}: no ratio or no delta")
            continue
        a_seconds = [s["measurement"]["seconds"] for _, side, s in entries if side == "A"]
        b_steps = [s["measurement"]["steps"] for _, side, s in entries if side == "B"]
        injected = control.get("delay_ms", 0.0) / 1000.0 * float(np.mean(b_steps)) / float(np.mean(a_seconds))
        limit = (control.get("max_fraction") or {}).get(item)
        if limit is None or injected > limit:
            findings.add(
                "REFUSED", f"{item}: injected fraction {injected:.3f} exceeds the protocol's {limit} (blind control)"
            )
        mean = float(np.mean(ratios))
        detected[item] = {
            "mean_ratio": mean,
            "limit": 1.0 + delta,
            "injected_fraction": injected,
            "slower": mean > 1.0 + delta,
        }
        if not detected[item]["slower"]:
            findings.add("FAIL", f"{item}: injected delay not detected ({mean:.4f} <= {1 + delta:.4f})")
    return outcome(
        "negative",
        findings,
        passed="DETECTED",
        items=detected,
        run=str(run_dir),
        run_sha256=run["run_sha256"],
        delay=run.get("negative_control"),
        tools=run.get("tools"),
    )


def check_quick(path, expect_b, findings):
    if path is None:
        findings.add("REFUSED", "no quick v1 result given (E2 needs both precisions CLEAN)")
        return None
    data = json.loads(Path(path).read_text())
    if data.get("tier") != "quick-local" or (data.get("identity") or {}).get("source_sha") != expect_b:
        findings.add("REFUSED", f"{path} is not a local quick result of {expect_b}")
    if data.get("verdict") != "CLEAN":
        findings.add("FAIL", f"quick v1 is {data.get('verdict')}, not CLEAN")
    return {"path": str(path), "sha256": sha256(path), "verdict": data.get("verdict")}


def timing_verdict(
    command, run_dir, protocol_path, negative_dir, declarations_path, expect_b, extension_dir=None, quick_path=None
):
    findings = Findings()
    protocol = check_protocol_copy(protocol_path, findings, frozen=True)
    run = load_run(run_dir)
    if expect_b is None:
        findings.add("REFUSED", "no B SHA given: the judged HEAD must be named")
    expect = {"A": protocol.get("baseline_sha"), "B": expect_b}
    samples = check_samples(run, protocol, SUITE_FOR_COMMAND[command], findings, expect=expect)
    if declarations_path is None:
        findings.add("REFUSED", "no numerics declarations given")
        stopped_ok = False
    else:
        if run.get("declarations_sha256") != sha256(declarations_path):
            findings.add("REFUSED", "the declarations changed after the run (or the run did not bind them)")
        data = json.loads(Path(declarations_path).read_text())
        stopped_ok = any((data.get("prs") or {}).get(pr, {}).get("stopped_changes") for pr in data.get("order", []))
    control = None
    if negative_dir is None:
        findings.add("REFUSED", "no timing negative control given")
    else:
        result = negative(negative_dir, protocol_path)
        control = {"run": str(negative_dir), "verdict": result["verdict"], "run_sha256": result.get("run_sha256")}
        if result["verdict"] != "DETECTED":
            findings.add("REFUSED", f"the timing negative control {negative_dir} is {result['verdict']}, not DETECTED")
        if result.get("tools") != run.get("tools"):
            findings.add("REFUSED", "the negative control ran with other runner or sample tools than the judged run")
    quick = check_quick(quick_path, expect_b, findings) if command == "e2" else None
    extra, extension_sha = {}, None
    if extension_dir is not None:
        if command != "e1":
            findings.add("REFUSED", "only E1 has an extension rule")
        else:
            extension = load_run(extension_dir)
            extension_sha = extension["run_sha256"]
            present = [i for i in protocol["suites"]["e1-extension"]["items"] if i in extension["items"]]
            extra = check_samples(extension, protocol, "e1-extension", findings, expect=expect, items=present)
            if extension.get("checkouts") != run.get("checkouts"):
                findings.add("REFUSED", "the extension run measured other checkouts")
            if not extension.get("started", 0) >= run.get("ended", math.inf):
                findings.add("REFUSED", "the extension run did not start after the main run ended")
            pids = [s.get("pid") for entries in list(samples.values()) + list(extra.values()) for _, _, s in entries]
            if len(pids) != len(set(pids)):
                findings.add("REFUSED", "the extension reuses a process id of the main run")
    suite = protocol["suites"][SUITE_FOR_COMMAND[command]]
    deltas = protocol.get("delta") or {}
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
        if not ratios["AA"]:
            findings.add("FAIL", f"{item}: no A/A pair on the day")
        elif max(abs(r - 1.0) for r in ratios["AA"]) > protocol["day_noise_factor"] * delta:
            findings.add(
                "DIAGNOSTIC",
                f"{item}: day A/A {ratios['AA']} beyond {protocol['day_noise_factor']} x delta {delta:.4f}",
            )
        if command == "e1":
            limit = (suite.get("targets") or {}).get(item)
        else:
            rule = (suite.get("limits") or {}).get(protocol["items"][item]["precision"])
            limit = 1.0 + delta if rule == "1+delta" else rule
        if not isinstance(limit, (int, float)):
            findings.add("FAIL", f"{item}: no target or limit")
            continue
        if not ratios["AB"]:
            findings.add("FAIL", f"{item}: no AB/BA pair")
            continue
        mean = float(np.mean(ratios["AB"]))
        if item in extra:
            # The protocol's one extension: only when the first pairs lie within delta of the target.
            if abs(mean - limit) >= delta:
                findings.add(
                    "REFUSED", f"{item}: extension used although {mean:.4f} is not within delta of {limit:.4f}"
                )
            entries = entries + extra[item]
            ratios["AB"] += pair_ratios(extra[item])["AB"]
            mean = float(np.mean(ratios["AB"]))
        counts = {side: [stopped(s) for _, k, s in entries if k == side] for side in ("A", "B")}
        per_window = {side: (sum(v) / len(v) if v and None not in v else None) for side, v in counts.items()}
        if per_window["A"] is not None and per_window["B"] is not None and per_window["B"] > per_window["A"]:
            if not stopped_ok:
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
            "stopped_per_window": per_window,
            "captures": {
                side: sum(s["measurement"].get("captures") or 0 for _, k, s in entries if k == side)
                for side in ("A", "B")
            },
        }
    return outcome(
        command,
        findings,
        items=items,
        run=str(run_dir),
        inputs={
            "run_sha256": run["run_sha256"],
            "protocol_sha256": sha256(protocol_path),
            "declarations_sha256": sha256(declarations_path) if declarations_path else None,
            "negative_control": control,
            "quick": quick,
            "extension_sha256": extension_sha,
        },
        checkouts=run["checkouts"],
    )


# ---------------------------------------------------------------- bitwise traces


def _value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _applies(rule, stats):
    when = rule.get("when") or {}
    return all(stats.get(k) == v or _value(stats.get(k)) == v for k, v in when.items())


def compare_traces(a, b, rules, required, steps):
    """Per required configuration: IDENTICAL or the first difference (step, fields); structural problems apart."""
    verdicts, problems = {}, []
    for key in required:
        x, y = a["scenes"].get(key), b["scenes"].get(key)
        if x is None or y is None or x.get("status") != "TRACED" or y.get("status") != "TRACED":
            problems.append(f"{key}: not traced on both sides ({x and x.get('status')}, {y and y.get('status')})")
            continue
        if len(x["records"]) != steps or len(y["records"]) != steps:
            problems.append(
                f"{key}: {len(x['records'])} and {len(y['records'])} traced steps, the protocol needs {steps}"
            )
            continue
        if any(r.get("error") for r in x["records"] + y["records"]):
            problems.append(f"{key}: a traced step raised; an erroring scene proves nothing about bit identity")
            continue
        verdict = {"verdict": "IDENTICAL"}
        for step, (ra, rb) in enumerate(zip(x["records"], y["records"], strict=True), 1):
            fields = [f for f in ("state", "forces") if ra.get(f) != rb.get(f)]
            sa, sb = ra["stats"], rb["stats"]
            for name in sorted(set(sa) | set(sb)):
                applicable = [r for r in rules if r["field"] == name and _applies(r, sa)]
                if not applicable:
                    if sa.get(name) != sb.get(name):
                        fields.append(f"stats.{name}")
                    continue
                if any(r.get("any") for r in applicable):
                    continue
                expected = _value(sa.get(name)) + sum(r["delta"] for r in applicable)
                if _value(sb.get(name)) != expected:
                    fields.append(f"stats.{name}={sb.get(name)} declared {expected}")
            if fields:
                verdict = {"verdict": "DIFFERENT", "first_step": step, "fields": fields}
                break
        verdicts[key] = verdict
    return verdicts, problems


def e3(protocol_path, parent_path, child_path, expect_parent, expect_child, pr, declarations_path, perturbed_path):
    """Compare a PR's trace with its parent's: only the PR's declared Stats relations may differ."""
    from scripts.monolithic_reference import tet_bitwise_trace as trace_tool  # noqa: PLC0415

    findings = Findings()
    protocol = check_protocol_copy(protocol_path, findings, frozen=False)
    spec = protocol.get("e3") or {}
    required, steps = spec.get("configurations") or [], spec.get("steps")
    if not required or not isinstance(steps, int):
        findings.add("REFUSED", "the protocol defines no e3 configurations and steps")
    parent, child = (json.loads(Path(p).read_text()) for p in (parent_path, child_path))
    data = json.loads(Path(declarations_path).read_text())
    entry = (data.get("prs") or {}).get(pr)
    if entry is None:
        findings.add("REFUSED", f"{pr} is not declared")
        entry = {}
    if entry.get("changes_numerics"):
        findings.add("REFUSED", f"{pr} is declared as changing numerics; judge it by re-qualification, not e3")
    heads = {name: report["identity"].get("checkout_head") for name, report in (("parent", parent), ("child", child))}
    if heads["parent"] != expect_parent or heads["child"] != expect_child:
        findings.add("REFUSED", f"trace heads {heads} are not parent {expect_parent} and child {expect_child}")
    if expect_parent == expect_child:
        findings.add("REFUSED", "parent and child are the same commit")
    elif not is_ancestor(expect_parent, expect_child):
        findings.add("REFUSED", f"{expect_parent} is not an ancestor of {expect_child}")
    for name, report in (("parent", parent), ("child", child)):
        if report["identity"].get("checkout_newton_status") != "":
            findings.add("REFUSED", f"{name} trace from an unknown or dirty newton/ tree")
    tool = parent["identity"].get("tool_sha256")
    if tool is None or tool != child["identity"].get("tool_sha256"):
        findings.add("REFUSED", "parent and child traces were not taken with the same, recorded trace tool")
    if trace_tool.inputs_differ(parent, child):
        findings.add("REFUSED", f"trace inputs differ: {trace_tool.inputs_differ(parent, child)}")
    if trace_tool.modules_differ(parent, child):
        findings.add("REFUSED", f"scene-builder modules differ: {trace_tool.modules_differ(parent, child)}")
    if not trace_tool.assets_equal(parent, child):
        findings.add("REFUSED", "the traces used different or unrecorded retained assets")
    rules = entry.get("stats", [])
    verdicts, problems = compare_traces(parent, child, rules, required, steps)
    for problem in problems:
        findings.add("FAIL", problem)
    perturbed_sha = None
    if perturbed_path is None:
        findings.add("REFUSED", "no perturbed trace given (bitwise negative control)")
    else:
        perturbed = json.loads(Path(perturbed_path).read_text())
        perturbed_sha = sha256(perturbed_path)
        flip = perturbed.get("perturb") or {}
        if not flip.get("applied") or flip.get("key") not in required:
            findings.add("REFUSED", f"the perturbed trace's flip was not applied to a required configuration: {flip}")
        if (
            perturbed["identity"].get("checkout_head") != heads["parent"]
            or perturbed["identity"].get("tool_sha256") != tool
        ):
            findings.add("REFUSED", "the perturbed trace is not of the parent with the same trace tool")
        if trace_tool.inputs_differ(parent, perturbed):
            findings.add("REFUSED", "the perturbed trace used other inputs")
        seen, blind = compare_traces(parent, perturbed, [], required, steps)
        hit = seen.get(flip.get("key"), {})
        if blind or hit.get("first_step") != flip.get("step") or not set(hit.get("fields", [])) & {"state", "forces"}:
            findings.add("REFUSED", f"this comparison does not see the perturbed bit where it was flipped: {hit}")
        others = sorted(k for k, v in seen.items() if k != flip.get("key") and v["verdict"] != "IDENTICAL")
        if others:
            findings.add("REFUSED", f"re-tracing the parent is not deterministic: {others}")
    for key, verdict in verdicts.items():
        if verdict["verdict"] != "IDENTICAL":
            findings.add("FAIL", f"{key} DIFFERENT at step {verdict['first_step']}: {verdict['fields']}")
    result = outcome("e3", findings, passed="IDENTICAL", pr=pr, configurations=verdicts)
    if result["verdict"] == "FAIL" and not problems:
        result["verdict"] = "DIFFERENT"
    result.update(
        parent={"path": str(parent_path), "head": heads["parent"], "sha256": sha256(parent_path)},
        child={"path": str(child_path), "head": heads["child"], "sha256": sha256(child_path)},
        perturbed={"path": str(perturbed_path) if perturbed_path else None, "sha256": perturbed_sha},
        declaration_sha256=hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest(),
        protocol_sha256=sha256(protocol_path),
    )
    return result


def _verdict_head(data):
    for keys in (("source", "start", "head"), ("identity", "source_sha"), ("source_head",), ("head",)):
        value = data
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        if value:
            return value
    return None


def e3_chain(protocol_path, declarations_path, records, head):
    """From the baseline to ``head``, every PR is IDENTICAL to its parent within its declaration, or is declared
    numerics-changing and re-qualified at its own head."""
    findings = Findings()
    protocol = check_protocol_copy(protocol_path, findings, frozen=False)
    data = json.loads(Path(declarations_path).read_text())
    prs, order = data.get("prs") or {}, data.get("order") or []
    if not order:
        findings.add("FAIL", "the declarations list no PR")
    by_pr = {}
    for path in records:
        record = json.loads(Path(path).read_text())
        by_pr[record.get("pr")] = record
        digest = hashlib.sha256(json.dumps(prs.get(record.get("pr"), {}), sort_keys=True).encode()).hexdigest()
        if record.get("declaration_sha256") != digest:
            findings.add("REFUSED", f"{record.get('pr')}: its declaration changed after the e3 verdict was taken")
        for side in ("parent", "child", "perturbed"):
            info = record.get(side) or {}
            if not info.get("path") or not Path(info["path"]).is_file() or sha256(info["path"]) != info.get("sha256"):
                findings.add("REFUSED", f"{record.get('pr')}: the {side} trace is missing or changed after the verdict")
    previous = protocol.get("baseline_sha")
    for pr in order:
        entry = prs.get(pr) or {}
        pr_head = entry.get("head")
        if not pr_head:
            findings.add("FAIL", f"{pr}: no head in the declarations")
            continue
        if entry.get("changes_numerics"):
            evidence = entry.get("requalification") or []
            if not evidence:
                findings.add("FAIL", f"{pr}: changes numerics without a re-qualification record")
            for path in evidence:
                if not Path(path).is_file():
                    findings.add("FAIL", f"{pr}: re-qualification record {path} is missing")
                    continue
                record = json.loads(Path(path).read_text())
                status = record.get("conclusion") or record.get("verdict") or record.get("status")
                if status not in REQUALIFIED or _verdict_head(record) != pr_head:
                    findings.add(
                        "FAIL", f"{pr}: {path} is {status} at {_verdict_head(record)}, not a clean result of {pr_head}"
                    )
        else:
            record = by_pr.get(pr)
            if record is None:
                findings.add("FAIL", f"{pr}: no e3 record")
            else:
                if record.get("verdict") != "IDENTICAL":
                    findings.add("FAIL", f"{pr}: e3 verdict {record.get('verdict')}")
                compared = ((record.get("parent") or {}).get("head"), (record.get("child") or {}).get("head"))
                if compared != (previous, pr_head):
                    findings.add(
                        "FAIL",
                        f"{pr}: e3 compares {compared[0]} -> {compared[1]}, the chain needs {previous} -> {pr_head}",
                    )
        previous = pr_head
    if previous != head:
        findings.add("FAIL", f"the chain ends at {previous}, not at the stage HEAD {head}")
    return outcome(
        "e3-chain",
        findings,
        inputs={"declarations_sha256": sha256(declarations_path), "records": {str(r): sha256(r) for r in records}},
    )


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


def e4(a_dir, b_dir, e1_run, protocol_path):
    """Both sides measured by the same tools, complete, of the E1 checkouts; totals agree with E1 within delta."""
    findings = Findings()
    protocol = check_protocol_copy(protocol_path, findings, frozen=True)
    run = load_run(e1_run)
    sides, files = {}, {}
    for side, folder in (("A", Path(a_dir)), ("B", Path(b_dir))):
        cases = {}
        for path in sorted(folder.glob("*/breakdown.json")):
            case = path.parent.name
            data = {}
            for name in ("breakdown", "nsys", "hard_steps"):
                file = path.parent / f"{name}.json"
                data[name] = json.loads(file.read_text()) if file.is_file() else None
                if file.is_file():
                    files[str(file)] = sha256(file)
            for group, field in E4_FIELDS:
                if data[group] is None or data[group].get(field) is None:
                    findings.add("FAIL", f"{side} {case}: missing {group}.{field}")
            for group in ("breakdown", "nsys"):
                identity = (data[group] or {}).get("identity") or {}
                if (
                    identity.get("checkout_head") != run["checkouts"][side]["head"]
                    or identity.get("checkout_status") != ""
                ):
                    findings.add("REFUSED", f"{side} {case}: {group} is not of the clean E1 side-{side} checkout")
            b = data["breakdown"] or {}
            if b.get("gates") != "PASS" or b.get("precision") != (protocol["items"].get(case) or {}).get("precision"):
                findings.add("FAIL", f"{side} {case}: gates {b.get('gates')} or precision {b.get('precision')}")
            if b.get("missing_scopes"):
                findings.add("FAIL", f"{side} {case}: scopes missing {b['missing_scopes']}")
            cases[case] = data
        if not cases:
            findings.add("FAIL", f"{side}: no breakdown in {folder}")
        sides[side] = cases
    if set(sides.get("A", {})) != set(sides.get("B", {})):
        findings.add("FAIL", "the sides cover different cases")
    signatures = {
        (
            (d["breakdown"] or {}).get("tool_sha256"),
            (d["nsys"] or {}).get("tool_sha256"),
            (d["breakdown"] or {}).get("scopes_sha256"),
        )
        for cases in sides.values()
        for d in cases.values()
    }
    if len(signatures) > 1 or any(None in s for s in signatures):
        findings.add("REFUSED", "the sides were measured with different or unrecorded tools or scope lists")
    for side, cases in sides.items():
        for case, d in cases.items():
            entry, delta = run["items"].get(case), (protocol.get("delta") or {}).get(case)
            if entry is None or delta is None:
                findings.add("FAIL", f"{side} {case}: no E1 samples or no delta to compare the breakdown with")
                continue
            times = [
                r["sample"]["measurement"]["seconds"] / r["sample"]["measurement"]["steps"] * 1000.0
                for r in entry["samples"]
                if r.get("sample")
                and r["side"] == side
                and not r.get("discarded")
                and r["sample"].get("status") == "OK"
            ]
            total = (d["breakdown"] or {}).get("uninstrumented_ms_per_step")
            if not times or total is None or abs(total / np.mean(times) - 1.0) > delta:
                findings.add("FAIL", f"{side} {case}: breakdown total {total} disagrees with E1 beyond delta")
    return outcome(
        "e4",
        findings,
        cases={side: sorted(cases) for side, cases in sides.items()},
        inputs={"e1_run_sha256": run["run_sha256"], "protocol_sha256": sha256(protocol_path), "files": files},
    )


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
        e.add_argument("--expect-b", required=True)
        e.add_argument("--negative-control", type=Path, required=True)
        e.add_argument("--declarations", type=Path, required=True)
        if name == "e1":
            e.add_argument("--extension", type=Path, help="the protocol's one extension run")
        else:
            e.add_argument("--quick", type=Path, required=True, help="result.json of ci.py quick on the B HEAD")
    t = sub.add_parser("e3")
    t.add_argument("--protocol", type=Path, required=True)
    t.add_argument("--parent", type=Path, required=True)
    t.add_argument("--child", type=Path, required=True)
    t.add_argument("--expect-parent", required=True)
    t.add_argument("--expect-child", required=True)
    t.add_argument("--pr", required=True)
    t.add_argument("--declarations", type=Path, required=True)
    t.add_argument("--perturbed", type=Path, required=True)
    c = sub.add_parser("e3-chain")
    c.add_argument("--protocol", type=Path, required=True)
    c.add_argument("--declarations", type=Path, required=True)
    c.add_argument("--head", required=True)
    c.add_argument("--records", type=Path, nargs="+", required=True)
    b = sub.add_parser("e4")
    b.add_argument("--protocol", type=Path, required=True)
    b.add_argument("--a", type=Path, required=True)
    b.add_argument("--b", type=Path, required=True)
    b.add_argument("--e1", type=Path, required=True)
    for name, p in sub.choices.items():
        if name != "freeze":
            p.add_argument("--verdict", type=Path, help="write the full verdict JSON here")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        frozen = freeze(args.draft, args.noise, args.output)
        print(json.dumps({"status": frozen["status"], "delta": frozen["delta"]}))
        return 0
    if args.command == "noise":
        result = noise(args.run)
    elif args.command == "negative":
        result = negative(args.run, args.protocol)
    elif args.command in ("e1", "e2"):
        result = timing_verdict(
            args.command,
            args.run,
            args.protocol,
            args.negative_control,
            args.declarations,
            args.expect_b,
            getattr(args, "extension", None),
            getattr(args, "quick", None),
        )
    elif args.command == "e3":
        result = e3(
            args.protocol,
            args.parent,
            args.child,
            args.expect_parent,
            args.expect_child,
            args.pr,
            args.declarations,
            args.perturbed,
        )
    elif args.command == "e3-chain":
        result = e3_chain(args.protocol, args.declarations, args.records, args.head)
    else:
        result = e4(args.a, args.b, args.e1, args.protocol)
    text = json.dumps(result, indent=1, default=str)
    if args.verdict is not None:
        args.verdict.write_text(text + "\n")
    summary = {"command": result["command"], "verdict": result["verdict"], "findings": result["findings"]}
    print(json.dumps(summary, default=str))
    return 0 if result["verdict"] in ("PASS", "IDENTICAL", "DETECTED") else 1


if __name__ == "__main__":
    sys.exit(main())
