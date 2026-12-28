# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verdicts of the P10b stage E2E (plan sections 2 and 5): timing runs of ``perf_paired``, bitwise traces of
``tet_bitwise_trace`` and breakdowns of ``perf_breakdown``/``perf_nsys``.

    python -m scripts.monolithic_reference.perf_acceptance noise --run RUN [--run RUN ...]
    python -m scripts.monolithic_reference.perf_acceptance freeze --noise RUN ...
    python -m scripts.monolithic_reference.perf_acceptance negative --run RUN
    python -m scripts.monolithic_reference.perf_acceptance e1 --run RUN --expect-b SHA --negative-control RUN \\
        --declarations FILE [--extension RUN]
    python -m scripts.monolithic_reference.perf_acceptance e2 --run RUN --expect-b SHA --negative-control RUN \\
        --declarations FILE --quick QUICK_RESULT
    python -m scripts.monolithic_reference.perf_acceptance e3 --parent TRACE --child TRACE --expect-parent SHA \\
        --expect-child SHA --pr PR-NN --declarations FILE --perturbed TRACE
    python -m scripts.monolithic_reference.perf_acceptance e3-chain --declarations FILE --head SHA --records E3 ...
    python -m scripts.monolithic_reference.perf_acceptance e4 --a DIR --b DIR --e1 RUN --expect-b SHA

The protocol is never a command-line choice: noise runs use ``fixtures/perf_protocol_draft_v4.json``; every
other verdict uses ``fixtures/perf_protocol_frozen_v4.json``, which must equal the committed draft plus the delta
that its recorded A/A runs give again. v4 is the protocol of stage P13 (cloth step cost); the P10b verdicts of v2
and the S-008 verdicts of v3 were judged at their own HEADs. Harness modules that legitimately differ between the baseline and the judged
checkout are pinned in ``fixtures/perf_harness_pins_v1.json``. Each must be byte-identical to the judge's HEAD.

Every verdict is REFUSED (the inputs cannot be judged), FAIL, DIAGNOSTIC (not the acceptance configuration) or
PASS (IDENTICAL for e3, DETECTED for a negative control), and only those pass. Missing fields, gates, targets,
pairs, steps or configurations never default to a passing value. A is the protocol's ``baseline_sha``; B is the
SHA named on the command line. Every verdict records the sha256 of each input and the judge's own HEAD; a judge
running from a dirty tree refuses.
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

from scripts.monolithic_reference import cloth_perf_cases, perf_sample

SCHEMA = "p10b-perf-verdict/3"
TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
FIXTURES = "scripts/monolithic_reference/fixtures"
DRAFT = f"{FIXTURES}/perf_protocol_draft_v4.json"
FROZEN = f"{FIXTURES}/perf_protocol_frozen_v4.json"
RIGID_FIXTURE = "rigid_drop_scenes_v1.json"
PINS = f"{FIXTURES}/perf_harness_pins_v1.json"
TOOL_MODULES = "scripts/monolithic_reference/perf_"
SUITE_FOR_COMMAND = {"e1": "e1", "e2": "e2", "negative": "negative-timing"}
PR_CLEAN = {"CLEAN"}
STAGE_CLEAN = {"CLEAN", "CLEAN_WITH_RETRIES", "KNOWN_ONLY"}
EXTENSION_HOURS = 6.0
#: Contact pool counts that number evaluations; the others are contact results. The candidate refreshes are not here:
#: every iterate needs one, so a PR that changes their number is not judged by e3.
POOL_COUNTERS = {"evaluation_generation", "admission_generation"}
#: Environment variables that differ between the sides by design.
SIDE_VARIABLES = ("PYTHONPATH", "WARP_CACHE_PATH")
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


def digest_of(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def committed(relative):
    """The bytes of a file at this tool's checkout HEAD, or None when it is not committed."""
    try:
        return subprocess.check_output(["git", "show", f"HEAD:{relative}"], cwd=ROOT, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None


def asset_manifest(revision):
    """The bytes of the asset manifest committed at ``revision``, or None when git does not have it."""
    try:
        return subprocess.check_output(
            ["git", "show", f"{revision}:asset/monolithic/files.sha256"], cwd=ROOT, stderr=subprocess.DEVNULL
        )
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


def committed_json(relative, findings):
    """A fixture that must be byte-identical to the judge's HEAD; None (and REFUSED) when it is not."""
    path = ROOT / relative
    content = committed(relative)
    if not path.is_file() or content is None or content != path.read_bytes():
        findings.add(
            "REFUSED", f"{relative} is missing or not byte-identical to the file committed at the judge's HEAD"
        )
        return None
    return json.loads(path.read_text())


def load_protocol(findings, *, frozen):
    """The draft (noise runs) or the frozen protocol; the frozen one must re-derive from the draft and its runs."""
    protocol = committed_json(FROZEN if frozen else DRAFT, findings)
    if protocol is None:
        return None
    protocol["_path"] = str(ROOT / (FROZEN if frozen else DRAFT))
    if not protocol.get("baseline_sha"):
        findings.add("REFUSED", "the protocol pins no baseline_sha")
    if not frozen:
        return protocol
    if protocol.get("status") != "FROZEN" or not protocol.get("delta"):
        findings.add("REFUSED", "the frozen protocol is not FROZEN with delta")
        return protocol
    draft = committed_json(DRAFT, findings)
    if draft is not None:
        mine = {k: v for k, v in protocol.items() if k not in ("status", "delta", "noise_runs", "_path")}
        theirs = {k: v for k, v in draft.items() if k not in ("status", "delta")}
        if mine != theirs:
            findings.add(
                "REFUSED", "the frozen protocol differs from the committed draft in more than status and delta"
            )
    runs = protocol.get("noise_runs") or {}
    for folder, digest in runs.items():
        run_json = Path(folder) / "run.json"
        if not run_json.is_file() or sha256(run_json) != digest:
            findings.add("REFUSED", f"noise run {folder} is missing or changed since the freeze")
    if runs and not findings.items["REFUSED"]:
        measured = noise(list(runs))
        if measured["verdict"] != "PASS":
            findings.add("REFUSED", f"the frozen protocol's noise runs are not clean: {measured['findings']}")
        again = {item: round(entry["delta"], 6) for item, entry in measured["items"].items()}
        if any(again.get(item) != value for item, value in protocol["delta"].items()):
            findings.add("REFUSED", "the frozen delta is not what its recorded A/A runs give")
    return protocol


def check_manifests(identity, kind, findings, where):
    """The case lists of a sample are those at the judge's HEAD. Only an item of kind pr_e2e reads the pr cases, which
    a stage may extend between its baseline and the judged commit."""
    names = [("quick_manifest_sha256", "quick_cases_v1.json")]
    if kind == "pr_e2e":
        names.append(("pr_manifest_sha256", "pr_e2e_cases_frozen_v1.json"))
    for key, name in names:
        content = committed(f"{FIXTURES}/{name}")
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
    closure = sample.get("closure") or {}
    if not closure.get("harness"):
        findings.add("REFUSED", f"{where}: no import closure")
    if closure.get("untracked") is None or closure.get("untracked"):
        findings.add("REFUSED", f"{where}: imported modules not tracked by git: {closure.get('untracked')}")
    if closure.get("foreign") is None or closure.get("foreign"):
        findings.add("REFUSED", f"{where}: modules imported from another checkout: {closure.get('foreign')}")
    check_manifests(identity, spec["kind"], findings, where)
    if spec["kind"] == "rigid":
        content = committed(f"{FIXTURES}/{RIGID_FIXTURE}")
        if content is None or identity.get("rigid_fixture_sha256") != hashlib.sha256(content).hexdigest():
            findings.add("REFUSED", f"{where}: {RIGID_FIXTURE} differs from the file committed at the judge's HEAD")
    if spec["kind"] == "cloth":
        recorded = identity.get("cloth_fixture_sha256") or {}
        for name in cloth_perf_cases.fixtures(spec["case"]):
            content = committed(f"{FIXTURES}/{name}")
            if content is None or recorded.get(name) != hashlib.sha256(content).hexdigest():
                findings.add("REFUSED", f"{where}: {name} differs from the file committed at the judge's HEAD")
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
    if m.get("pcg_mode") != protocol.get("pcg_mode", "production"):
        findings.add(
            "DIAGNOSTIC", f"{where}: PCG mode {m.get('pcg_mode')} is not {protocol.get('pcg_mode', 'production')}"
        )
    if m.get("device") != protocol.get("device", "cuda:0"):
        findings.add("DIAGNOSTIC", f"{where}: device {m.get('device')}")
    boundaries = sample.get("boundaries") or []
    if len(boundaries) != 4 or any("other_compute_apps" not in b for b in boundaries):
        findings.add("REFUSED", f"{where}: {len(boundaries)} GPU-idle records, expected 4")
    if any(b.get("other_compute_apps") for b in boundaries):
        findings.add("REFUSED", f"{where}: kept although another compute process was on the GPU")
    limits = protocol.get("cpu_contention")
    if not limits:
        findings.add("REFUSED", f"{where}: the protocol has no cpu_contention limits")
    elif len(boundaries) == 4:
        offenders = perf_sample.cpu_offenders(boundaries[3].get("foreign_cpu"), limits)
        if offenders:
            findings.add("REFUSED", f"{where}: kept although the timed window was contended: {offenders}")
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


def check_closures(closures, pins, findings, role_count):
    """Harness modules (everything imported from a checkout outside the solver) are equal for the baseline and the
    judged checkout, or pinned. Closures are keyed by role: "A" for the baseline checkout, "B" for any other, so a
    negative control (the baseline on both sides) is held to the baseline's pins. When both roles were measured, a
    module that one role imports and the other does not is refused unless pinned; the P10b tools themselves are
    bound by their own sha256."""
    for path, roles in sorted(closures.items()):
        if path in pins:
            for role, digests in roles.items():
                if digests != {pins[path].get(role)}:
                    findings.add(
                        "REFUSED", f"{path}: role {role} imported {sorted(digests)}, pinned {pins[path].get(role)}"
                    )
            continue
        if any(len(d) > 1 for d in roles.values()):
            findings.add("REFUSED", f"harness module {path} changed between samples of one role")
        elif len(roles) == 2 and len(set().union(*roles.values())) > 1:
            findings.add(
                "REFUSED", f"harness module {path} differs between baseline and judged checkout and is not pinned"
            )
        elif len(roles) == 1 and role_count == 2 and not path.startswith(TOOL_MODULES):
            findings.add(
                "REFUSED", f"harness module {path} is imported by role {next(iter(roles))} only and is not pinned"
            )


def check_asset_manifests(manifests, baseline, findings):
    """The samples of all checkouts (sha256 of the asset manifest by checkout SHA) had the same files. A checkout may
    add files to those of the baseline, which cannot read them; it may not change or drop one."""
    if len({digest for digests in manifests.values() for digest in digests}) <= 1:
        return
    files = {}
    for head, digests in manifests.items():
        content = asset_manifest(head)
        if content is None or digests != {hashlib.sha256(content).hexdigest()}:
            findings.add("REFUSED", f"asset manifest of the samples of {head} is not the one committed there")
            return
        files[head] = dict(reversed(line.split(maxsplit=1)) for line in content.decode().splitlines() if line.strip())
    for head, listed in files.items():
        changed = sorted(path for path, digest in files.get(baseline, {}).items() if listed.get(path) != digest)
        if baseline not in files or changed:
            findings.add("REFUSED", f"asset manifest of {head} changes or drops files of the baseline: {changed[:5]}")


def check_samples(run, protocol, pins, suite_name, findings, *, expect, items=None):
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
    manifests = {}
    found, pids, heads, sources, closures, sidecars, machine, roles, settings = (
        {},
        [],
        {},
        {},
        {},
        set(),
        set(),
        set(),
        set(),
    )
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
        stopped_early = entry.get("status") == "DIAGNOSTIC" or discards > protocol["discard_limit"]
        if stopped_early:
            findings.add("DIAGNOSTIC", f"{item}: {discards} contended samples, over the discard limit: measure again")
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
                # An item the runner stopped at the discard limit is DIAGNOSTIC (measure again), not FAIL.
                if not stopped_early:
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
            roles.add(role)
            for path, digest in ((sample.get("closure") or {}).get("harness") or {}).items():
                closures.setdefault(path, {}).setdefault(role, set()).add(digest)
            sidecars.add(tuple(identity.get(k) for k in ("asset_root", "frozen_inputs_sha256")))
            manifests.setdefault(identity.get("checkout_head"), set()).add(identity.get("asset_manifest_sha256"))
            for boundary in sample.get("boundaries") or []:
                machine.add((boundary.get("name"), boundary.get("driver_version"), identity.get("warp")))
            settings.add(
                json.dumps(
                    {
                        "warp_config": identity.get("warp_config"),
                        "environment": {
                            k: v for k, v in (identity.get("environment") or {}).items() if k not in SIDE_VARIABLES
                        },
                    },
                    sort_keys=True,
                )
            )
            samples.append((pair, side, sample))
        # An item the runner stopped is measured again another day: no ratio is formed from its partial samples.
        found[item] = [] if stopped_early else samples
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
            f"asset root or frozen inputs differ between samples: {sorted(map(str, sidecars))}",
        )
    check_asset_manifests(manifests, protocol.get("baseline_sha"), findings)
    check_closures(closures, pins, findings, len(roles))
    if len(settings) > 1 or any(json.loads(x)["warp_config"] is None for x in settings):
        findings.add(
            "DIAGNOSTIC", "Warp configuration or timing-relevant environment differs between samples or is unrecorded"
        )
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


def load_pins(findings):
    data = committed_json(PINS, findings)
    return (data or {}).get("pins") or {}


def noise(runs):
    """delta of each item: the largest |t_A2 / t_A1 - 1| over its A/A pairs in all noise runs of the draft."""
    findings, items, inputs = Findings(), {}, {}
    protocol = load_protocol(findings, frozen=False)
    pins = load_pins(findings)
    for folder in runs:
        run = load_run(folder)
        inputs[str(folder)] = run["run_sha256"]
        if protocol is None:
            continue
        suite = str(run.get("suite", ""))
        if suite != "noise" and not suite.startswith("noise-"):
            findings.add("REFUSED", f"{folder} is a {run.get('suite')} run, not a noise run")
            continue
        samples = check_samples(
            run, protocol, pins, run["suite"], findings, expect={"A": protocol.get("baseline_sha"), "B": None}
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


def freeze(noise_runs):
    """Write the frozen protocol: the committed draft plus delta from its own A/A runs; refuses anything else."""
    result = noise(noise_runs)
    if result["verdict"] != "PASS":
        raise ValueError(f"noise runs are not clean: {result['findings']}")
    draft = json.loads((ROOT / DRAFT).read_text())
    if draft.get("status") != "DRAFT":
        raise ValueError("freeze starts from the DRAFT protocol")
    for folder in noise_runs:
        if json.loads((Path(folder) / "run.json").read_text()).get("protocol_sha256") != sha256(ROOT / DRAFT):
            raise ValueError(f"{folder} ran another protocol than the committed draft")
    measured = {item: round(entry["delta"], 6) for item, entry in result["items"].items()}
    needed = set()
    for name in ("e1", "e2"):
        needed |= set((draft["suites"].get(name) or {}).get("items", ()))
    if not needed:
        raise ValueError("the draft has neither an e1 nor an e2 suite to freeze a delta for")
    missing = sorted(needed - set(measured))
    if missing:
        raise ValueError(f"no A/A noise for {missing}")
    frozen = dict(draft, status="FROZEN", delta={k: measured[k] for k in sorted(needed)})
    frozen["noise_runs"] = {str(Path(r).resolve()): sha256(Path(r) / "run.json") for r in noise_runs}
    (ROOT / FROZEN).write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


EXPECTED_IN_CONTROL = ("negative-control",)


def negative(run_dir):
    """A negative-control run (B = A plus the protocol's delay) must be judged slower than 1 + delta everywhere."""
    findings = Findings()
    protocol = load_protocol(findings, frozen=True)
    pins = load_pins(findings)
    run = load_run(run_dir)
    if protocol is None:
        return outcome("negative", findings, passed="DETECTED", run=str(run_dir), run_sha256=run["run_sha256"])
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
    samples = check_samples(
        run, protocol, pins, SUITE_FOR_COMMAND["negative"], inner, expect={"A": baseline, "B": baseline}
    )
    for kind in Findings.ORDER:
        for message in inner.items[kind]:
            # The control's own delay is expected; anything else (graphs off, another GPU, builds) is not.
            if kind == "DIAGNOSTIC" and any(text in message for text in EXPECTED_IN_CONTROL):
                continue
            findings.add(kind, message)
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
    options = data.get("options") or {}
    if (
        sorted(options.get("precisions") or []) != ["fp32", "fp64"]
        or options.get("skip")
        or data.get("state") != "COMPLETE"
    ):
        findings.add("REFUSED", f"{path} is not a complete quick run of both precisions without skips")
    if data.get("verdict") != "CLEAN":
        findings.add("FAIL", f"quick v1 is {data.get('verdict')}, not CLEAN")
    return {"path": str(path), "sha256": sha256(path), "verdict": data.get("verdict")}


def timing_verdict(command, run_dir, negative_dir, declarations_path, expect_b, extension_dir=None, quick_path=None):
    findings = Findings()
    protocol = load_protocol(findings, frozen=True)
    pins = load_pins(findings)
    run = load_run(run_dir)
    if protocol is None:
        return outcome(command, findings, run=str(run_dir))
    if expect_b is None:
        findings.add("REFUSED", "no B SHA given: the judged HEAD must be named")
    expect = {"A": protocol.get("baseline_sha"), "B": expect_b}
    samples = check_samples(run, protocol, pins, SUITE_FOR_COMMAND[command], findings, expect=expect)
    stopped_items = set()
    if declarations_path is None:
        findings.add("REFUSED", "no numerics declarations given")
    else:
        if run.get("declarations_sha256") != sha256(declarations_path):
            findings.add("REFUSED", "the declarations changed after the run (or the run did not bind them)")
        data = json.loads(Path(declarations_path).read_text())
        for pr in data.get("order", []):
            entry = (data.get("prs") or {}).get(pr, {})
            if entry.get("stopped_changes") and not entry.get("changes_numerics"):
                findings.add("REFUSED", f"{pr} declares stopped changes without changing numerics")
            stopped_items |= set(entry.get("stopped_changes") or [])
    control = None
    if negative_dir is None:
        findings.add("REFUSED", "no timing negative control given")
    else:
        result = negative(negative_dir)
        control = {"run": str(negative_dir), "verdict": result["verdict"], "run_sha256": result.get("run_sha256")}
        if result["verdict"] != "DETECTED":
            findings.add("REFUSED", f"the timing negative control {negative_dir} is {result['verdict']}, not DETECTED")
        if result.get("tools") != run.get("tools"):
            findings.add("REFUSED", "the negative control ran with other runner or sample tools than the judged run")
        covered = {protocol["items"][i]["kind"] for i in result.get("items", {})}
        precisions = {protocol["items"][i]["precision"] for i in result.get("items", {})}
        kinds = {protocol["items"][i]["kind"] for i in protocol["suites"][SUITE_FOR_COMMAND[command]]["items"]}
        wanted = {protocol["items"][i]["precision"] for i in protocol["suites"][SUITE_FOR_COMMAND[command]]["items"]}
        if not kinds <= covered or not wanted <= precisions:
            findings.add(
                "REFUSED",
                f"the negative control covers {sorted(covered)}/{sorted(precisions)}, not every timing path of {command}",
            )
    quick = check_quick(quick_path, expect_b, findings) if command == "e2" else None
    extra, extension_sha = {}, None
    if extension_dir is not None:
        if command != "e1":
            findings.add("REFUSED", "only E1 has an extension rule")
        else:
            extension = load_run(extension_dir)
            extension_sha = extension["run_sha256"]
            present = [i for i in protocol["suites"]["e1-extension"]["items"] if i in extension["items"]]
            extra = check_samples(extension, protocol, pins, "e1-extension", findings, expect=expect, items=present)
            if extension.get("checkouts") != run.get("checkouts"):
                findings.add("REFUSED", "the extension run measured other checkouts")
            gap = extension.get("started", 0) - run.get("ended", math.inf)
            if not 0 <= gap <= EXTENSION_HOURS * 3600:
                findings.add(
                    "REFUSED", f"the extension run must start within {EXTENSION_HOURS} h after the main run ended"
                )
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
        near = abs(mean - limit) < delta
        if item in extra:
            # The protocol's one extension: only when the first pairs lie within delta of the target.
            if not near:
                findings.add(
                    "REFUSED", f"{item}: extension used although {mean:.4f} is not within delta of {limit:.4f}"
                )
            entries = entries + extra[item]
            ratios["AB"] += pair_ratios(extra[item])["AB"]
            mean = float(np.mean(ratios["AB"]))
        elif command == "e1" and near:
            findings.add(
                "DIAGNOSTIC",
                f"{item}: {mean:.4f} lies within delta of {limit:.4f}; the protocol requires its extension run",
            )
        counts = {side: [stopped(s) for _, k, s in entries if k == side] for side in ("A", "B")}
        per_window = {side: (sum(v) / len(v) if v and None not in v else None) for side, v in counts.items()}
        if per_window["A"] is not None and per_window["B"] is not None and per_window["B"] > per_window["A"]:
            if item not in stopped_items:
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
            "protocol_sha256": sha256(protocol["_path"]),
            "pins_sha256": sha256(ROOT / PINS) if (ROOT / PINS).is_file() else None,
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


def _applies(rule, stats, scene):
    """Whether a rule covers a record: one of its ``scenes`` (every scene when it names none), and its ``when``."""
    when = rule.get("when") or {}
    return scene in rule.get("scenes", (scene,)) and all(
        stats.get(k) == v or _value(stats.get(k)) == v for k, v in when.items()
    )


def _fewer_replays(a, b, removed=(), added=(), wrapped=(), fewer_captures=()):
    """``graph_captures`` ({segment: (captures, replays)}): the same segments with equal captures and replays not
    more. A PR that restructures segments declares ``removed`` ones (absent from the child) and ``added`` ones
    (absent from the parent); then the remaining segments keep captures and replays not more each (a segment that
    loses some of its uses also loses bindings), and the child's captures and replays over all segments are not
    more (an added segment cannot recapture more than the work it replaces). A PR that runs work the parent launched
    outside graphs as new segments declares them ``wrapped`` (absent from the parent): they are left out, since the
    parent's counts never included that work, and every other segment is compared as above. A PR that evaluates less
    may bind a variant of a segment later, or never: it names the segments whose captures may be ``fewer_captures``."""
    x, y = _value(a), _value(b)
    if not isinstance(x, dict) or not isinstance(y, dict):
        return False
    wrapped = set(wrapped)
    if wrapped & set(x):
        return False
    y = {k: v for k, v in y.items() if k not in wrapped}
    counts = [*x.values(), *y.values()]
    if not all(isinstance(v, tuple) and len(v) == 2 and all(isinstance(n, int) for n in v) for v in counts):
        return False
    removed, added = set(removed), set(added)
    if removed & set(y) or added & set(x) or set(x) - removed != set(y) - added:
        return False
    kept = set(x) - removed
    if not (removed or added):
        fewer = set(fewer_captures)
        if kept and fewer - kept:  # A scene without graphs has no segment to name.
            return False
        return all((y[k][0] <= x[k][0] if k in fewer else y[k][0] == x[k][0]) and y[k][1] <= x[k][1] for k in kept)
    if not all(y[k][0] <= x[k][0] and y[k][1] <= x[k][1] for k in kept):
        return False
    return all(sum(v[i] for v in y.values()) <= sum(v[i] for v in x.values()) for i in (0, 1))


def _pool_changes(a, b, declared):
    """Contact pool counts (canonical JSON objects) that differ between two records; a ``declared`` one may shrink."""
    x, y = (json.loads(v) if isinstance(v, str) else v for v in (a, b))
    if not isinstance(x, dict) or not isinstance(y, dict):
        return [] if x == y else ["pool"]
    changed = [k for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)]
    fewer = {k for k in declared if k in x and k in y and y[k] <= x[k]}
    return [f"pool.{k}" for k in changed if k not in fewer]


def compare_traces(a, b, rules, required, pool=()):
    """Per required configuration ({key: steps}): IDENTICAL or the first difference; structural problems apart.
    ``pool`` names the contact pool counts a PR declares as reduced; the published contact pairs and every other
    count must be equal."""
    verdicts, problems = {}, []
    for key, steps in required.items():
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
            fields = [f for f in ("state", "forces", "pairs") if ra.get(f) != rb.get(f)]
            fields += _pool_changes(ra.get("pool"), rb.get("pool"), pool)
            sa, sb = ra["stats"], rb["stats"]
            for name in sorted(set(sa) | set(sb)):
                applicable = [r for r in rules if r["field"] == name and _applies(r, sa, key.split("/")[0])]
                if not applicable:
                    if sa.get(name) != sb.get(name):
                        fields.append(f"stats.{name}")
                    continue
                replay_rules = [r for r in applicable if r.get("replays_not_more")]
                if replay_rules:
                    removed = [k for r in replay_rules for k in r.get("removed", ())]
                    added = [k for r in replay_rules for k in r.get("added", ())]
                    wrapped = [k for r in replay_rules for k in r.get("wrapped", ())]
                    fewer = [k for r in replay_rules for k in r.get("fewer_captures", ())]
                    if not _fewer_replays(sa.get(name), sb.get(name), removed, added, wrapped, fewer):
                        fields.append(f"stats.{name}: graph captures differ or replays grew")
                    continue
                expected = _value(sa.get(name)) + sum(r["delta"] for r in applicable)
                if _value(sb.get(name)) != expected:
                    fields.append(f"stats.{name}={sb.get(name)} declared {expected}")
            if fields:
                verdict = {"verdict": "DIFFERENT", "first_step": step, "fields": fields}
                break
        if pool:
            # Information only: the declared counts at the last step of both sides.
            last = [json.loads(r["records"][-1].get("pool") or "null") or {} for r in (x, y)]
            verdict["pool"] = {k: [counts.get(k) for counts in last] for k in pool}
        wrapped = {k for r in rules if r["field"] == "graph_captures" for k in r.get("wrapped", ())}
        if wrapped:
            # Information only: the wrapped segments' counts at the child's last step.
            last = _value(y["records"][-1]["stats"].get("graph_captures"))
            verdict["wrapped"] = {k: list(v) for k, v in (last or {}).items() if k in wrapped}
        fewer = {k for r in rules if r["field"] == "graph_captures" for k in r.get("fewer_captures", ())}
        if fewer:
            # Both sides' last counts, to be read next to the wrapped segments: work moved from one of these segments
            # into a wrapped one would pass, and shows here as captures that never come.
            last = [_value(r["records"][-1]["stats"].get("graph_captures")) or {} for r in (x, y)]
            verdict["fewer_captures"] = {k: [list(c[k]) if k in c else None for c in last] for k in sorted(fewer)}
        verdicts[key] = verdict
    return verdicts, problems


def _trace_identity(trace_tool, name, report, reference, findings):
    identity = report["identity"]
    if identity.get("checkout_newton_status") != "":
        findings.add("REFUSED", f"{name} trace from an unknown or dirty newton/ tree")
    if reference is not None:
        if trace_tool.inputs_differ(reference, report):
            findings.add("REFUSED", f"{name} trace inputs differ: {trace_tool.inputs_differ(reference, report)}")
        if trace_tool.modules_differ(reference, report):
            findings.add(
                "REFUSED", f"{name} scene-builder modules differ: {trace_tool.modules_differ(reference, report)}"
            )
        if not trace_tool.assets_equal(reference, report):
            findings.add("REFUSED", f"{name} trace used different or unrecorded retained assets")


def e3(parent_path, child_path, expect_parent, expect_child, pr, declarations_path, perturbed_path):
    """Compare a PR's trace with its parent's: only the PR's declared Stats relations may differ."""
    from scripts.monolithic_reference import tet_bitwise_trace as trace_tool  # noqa: PLC0415

    findings = Findings()
    protocol = load_protocol(findings, frozen=True) or {}
    required = (protocol.get("e3") or {}).get("configurations") or {}
    if not isinstance(required, dict) or not required or not all(isinstance(v, int) for v in required.values()):
        findings.add("REFUSED", "the protocol defines no e3 configurations with their steps")
        required = {}
    parent, child = (json.loads(Path(p).read_text()) for p in (parent_path, child_path))
    data = json.loads(Path(declarations_path).read_text())
    entry = (data.get("prs") or {}).get(pr)
    if entry is None:
        findings.add("REFUSED", f"{pr} is not declared")
        entry = {}
    if entry.get("changes_numerics"):
        findings.add("REFUSED", f"{pr} is declared as changing numerics; judge it by re-qualification, not e3")
    rules = entry.get("stats", [])
    if any(r.get("any") or not (isinstance(r.get("delta"), (int, float)) or r.get("replays_not_more")) for r in rules):
        findings.add("REFUSED", f"{pr} declares a Stats rule without an exact relation")
        rules = []
    for rule in rules:
        for key in ("removed", "added", "wrapped", "fewer_captures"):
            names = rule.get(key, [])
            if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
                findings.add("REFUSED", f"{pr} declares {key} graph segments that are not a list of names: {names!r}")
                rules = []
    known = {key.split("/")[0] for key in required}
    if any(not isinstance(r.get("scenes", []), list) or not set(r.get("scenes", [])) <= known for r in rules):
        findings.add("REFUSED", f"{pr} limits a Stats rule to scenes the protocol does not trace")
        rules = []
    if any(r.get("removed") for r in rules) and any(r.get("wrapped") for r in rules):
        # A removed segment renamed and declared wrapped would escape the totals of the restructuring.
        findings.add("REFUSED", f"{pr} declares both removed and wrapped graph segments")
        rules = []
    if any(r.get("fewer_captures") for r in rules) and any(r.get("removed") or r.get("added") for r in rules):
        # A restructuring already allows fewer captures per segment and bounds them in total.
        findings.add("REFUSED", f"{pr} declares fewer captures in a restructuring of the graph segments")
        rules = []
    pool = entry.get("pool", [])
    if not isinstance(pool, list) or not set(pool) <= POOL_COUNTERS:
        # Contact numbers are results; only how often they were computed may change without changing numerics.
        findings.add("REFUSED", f"{pr} declares contact pool counts other than {sorted(POOL_COUNTERS)}: {pool!r}")
        pool = []
    heads = {name: report["identity"].get("checkout_head") for name, report in (("parent", parent), ("child", child))}
    if heads["parent"] != expect_parent or heads["child"] != expect_child:
        findings.add("REFUSED", f"trace heads {heads} are not parent {expect_parent} and child {expect_child}")
    if not expect_parent or not expect_child:
        findings.add("REFUSED", f"the parent {expect_parent!r} and child {expect_child!r} commits must be named")
    elif expect_parent == expect_child:
        findings.add("REFUSED", "parent and child are the same commit")
    elif not is_ancestor(expect_parent, expect_child):
        findings.add("REFUSED", f"{expect_parent} is not an ancestor of {expect_child}")
    tool = parent["identity"].get("tool_sha256")
    if tool is None or tool != child["identity"].get("tool_sha256"):
        findings.add("REFUSED", "parent and child traces were not taken with the same, recorded trace tool")
    _trace_identity(trace_tool, "parent", parent, None, findings)
    _trace_identity(trace_tool, "child", child, parent, findings)
    verdicts, problems = compare_traces(parent, child, rules, required, pool)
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
        flipped_head = perturbed["identity"].get("checkout_head")
        # The control may be a trace of the parent or of an ancestor (PR-00 takes one for the stage); after a
        # numerics change in between, the flip is no longer seen at its step and the control is refused.
        same_head = flipped_head == heads["parent"]
        if perturbed["identity"].get("tool_sha256") != tool or not (
            same_head or (flipped_head and heads["parent"] and is_ancestor(flipped_head, heads["parent"]))
        ):
            findings.add("REFUSED", "the perturbed trace is not of the parent or an ancestor, with the same trace tool")
        _trace_identity(trace_tool, "perturbed", perturbed, parent, findings)
        seen, blind = compare_traces(parent, perturbed, [], required)
        hit = seen.get(flip.get("key"), {})
        if blind or hit.get("first_step") != flip.get("step") or not set(hit.get("fields", [])) & {"state", "forces"}:
            findings.add("REFUSED", f"this comparison does not see the perturbed bit where it was flipped: {hit}")
        others = sorted(k for k, v in seen.items() if k != flip.get("key") and v["verdict"] != "IDENTICAL")
        if others:
            findings.add("REFUSED", f"the perturbed trace differs from the parent outside its flip: {others}")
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
        declaration_sha256=digest_of(entry),
        protocol_sha256=sha256(protocol["_path"]) if protocol.get("_path") else None,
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


REQUALIFICATION = {"pr": PR_CLEAN, "local-stage": STAGE_CLEAN}


def e3_chain(declarations_path, records, head):
    """From the stage start (the protocol's ``stage_start_sha``, else its ``baseline_sha``) to ``head``, every PR is
    IDENTICAL to its parent (re-judged now from its bound traces), or is declared numerics-changing and re-qualified
    at its own head by a CLEAN pr tier and a clean local stage run. The timing baseline may move to a later trunk
    commit; the chain still starts where the stage did."""
    findings = Findings()
    protocol = load_protocol(findings, frozen=True) or {}
    data = json.loads(Path(declarations_path).read_text())
    prs, order = data.get("prs") or {}, data.get("order") or []
    if not order:
        findings.add("FAIL", "the declarations list no PR")
    by_pr = {}
    for path in records:
        record = json.loads(Path(path).read_text())
        pr = record.get("pr")
        by_pr[pr] = record
        if record.get("declaration_sha256") != digest_of(prs.get(pr, {})):
            findings.add("REFUSED", f"{pr}: its declaration changed after the e3 verdict was taken")
        for side in ("parent", "child", "perturbed"):
            info = record.get(side) or {}
            if not info.get("path") or not Path(info["path"]).is_file() or sha256(info["path"]) != info.get("sha256"):
                findings.add("REFUSED", f"{pr}: the {side} trace is missing or changed after the verdict")
    previous = protocol.get("stage_start_sha") or protocol.get("baseline_sha")
    if not previous:
        findings.add("REFUSED", "the frozen protocol names no stage start or baseline to begin the chain")
        order = []
    for pr in order:
        entry = prs.get(pr) or {}
        pr_head = entry.get("head")
        if not pr_head:
            findings.add("FAIL", f"{pr}: no head in the declarations")
            continue
        if previous is not None and not is_ancestor(previous, pr_head):
            findings.add("FAIL", f"{pr}: {previous} is not an ancestor of {pr_head}")
        if entry.get("changes_numerics"):
            evidence = {item.get("tier"): item for item in entry.get("requalification") or []}
            for tier, accepted in REQUALIFICATION.items():
                item = evidence.get(tier)
                path = Path(item["path"]) if item and item.get("path") else None
                if path is None or not path.is_file() or sha256(path) != item.get("sha256"):
                    findings.add("FAIL", f"{pr}: no {tier} re-qualification record bound by sha256")
                    continue
                result = json.loads(path.read_text())
                status = result.get("conclusion") or result.get("verdict")
                if status not in accepted or _verdict_head(result) != pr_head:
                    findings.add(
                        "FAIL", f"{pr}: {tier} {path} is {status} at {_verdict_head(result)}, not clean at {pr_head}"
                    )
        else:
            record = by_pr.get(pr)
            if record is None:
                findings.add("FAIL", f"{pr}: no e3 record")
            else:
                again = e3(
                    record["parent"]["path"],
                    record["child"]["path"],
                    previous,
                    pr_head,
                    pr,
                    declarations_path,
                    (record.get("perturbed") or {}).get("path"),
                )
                if again["verdict"] != "IDENTICAL":
                    findings.add(
                        "FAIL", f"{pr}: e3 re-judged from its bound traces is {again['verdict']}: {again['findings']}"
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


def _missing(value):
    return value is None or (isinstance(value, (dict, list)) and not value)


def e4(a_dir, b_dir, e1_run, expect_b):
    """Both sides measured by the frozen protocol's tools and settings, complete for every E1 item, of the E1
    checkouts; totals agree with E1 within delta."""
    findings = Findings()
    protocol = load_protocol(findings, frozen=True)
    run = load_run(e1_run)
    if protocol is None:
        return outcome("e4", findings)
    if run.get("suite") != "e1" or run.get("protocol_sha256") != sha256(protocol["_path"]):
        findings.add("REFUSED", "--e1 is not an E1 run of the frozen protocol")
    if run["checkouts"]["A"]["head"] != protocol.get("baseline_sha") or run["checkouts"]["B"]["head"] != expect_b:
        findings.add("REFUSED", f"the E1 run measured {run['checkouts']}, not the baseline and {expect_b}")
    protocol_sha = sha256(protocol["_path"])
    scopes_sha = digest_of(protocol.get("breakdown_scopes"))
    required = set(protocol["suites"]["e1"]["items"])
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
                if data[group] is None or _missing(data[group].get(field)):
                    findings.add("FAIL", f"{side} {case}: missing or empty {group}.{field}")
            for group in ("breakdown", "nsys", "hard_steps"):
                record = data[group] or {}
                identity = record.get("identity") or {}
                if (
                    identity.get("checkout_head") != run["checkouts"][side]["head"]
                    or identity.get("checkout_status") != ""
                ):
                    findings.add("REFUSED", f"{side} {case}: {group} is not of the clean E1 side-{side} checkout")
                if record.get("source_unchanged") is not True or not record.get("tool_sha256"):
                    findings.add("REFUSED", f"{side} {case}: {group} records no tool or an unconfirmed source")
            hard = data["hard_steps"] or {}
            spec = protocol["items"].get(case) or {}
            if hard.get("case") != spec.get("case") or hard.get("precision") != spec.get("precision"):
                findings.add(
                    "REFUSED",
                    f"{side} {case}: hard_steps is of {hard.get('case')} {hard.get('precision')}, "
                    f"not of the item's {spec.get('case')} {spec.get('precision')}",
                )
            for group in ("breakdown", "nsys"):
                if (data[group] or {}).get("protocol_sha256") != protocol_sha:
                    findings.add("REFUSED", f"{side} {case}: {group} was measured with another protocol")
            b, n = data["breakdown"] or {}, data["nsys"] or {}
            if b.get("scopes_sha256") != scopes_sha or n.get("settings") != protocol.get("nsys"):
                findings.add("REFUSED", f"{side} {case}: scopes or nsys settings are not the frozen protocol's")
            if b.get("gates") != "PASS" or b.get("precision") != (protocol["items"].get(case) or {}).get("precision"):
                findings.add("FAIL", f"{side} {case}: gates {b.get('gates')} or precision {b.get('precision')}")
            if b.get("missing_scopes"):
                findings.add("FAIL", f"{side} {case}: scopes missing {b['missing_scopes']}")
            cases[case] = data
        missing = sorted(required - set(cases))
        if missing:
            findings.add("FAIL", f"{side}: no breakdown of {missing}")
        sides[side] = cases
    signatures = {
        (
            (d["breakdown"] or {}).get("tool_sha256"),
            (d["nsys"] or {}).get("tool_sha256"),
            (d["hard_steps"] or {}).get("tool_sha256"),
        )
        for cases in sides.values()
        for d in cases.values()
    }
    if len(signatures) > 1:
        findings.add("REFUSED", "the sides were measured with different tools")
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
        inputs={"e1_run_sha256": run["run_sha256"], "protocol_sha256": protocol_sha, "files": files},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    n = sub.add_parser("noise")
    n.add_argument("--run", type=Path, action="append", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--noise", type=Path, nargs="+", required=True)
    g = sub.add_parser("negative")
    g.add_argument("--run", type=Path, required=True)
    for name in ("e1", "e2"):
        e = sub.add_parser(name)
        e.add_argument("--run", type=Path, required=True)
        e.add_argument("--expect-b", required=True)
        e.add_argument("--negative-control", type=Path, required=True)
        e.add_argument("--declarations", type=Path, required=True)
        if name == "e1":
            e.add_argument("--extension", type=Path, help="the protocol's one extension run")
        else:
            e.add_argument("--quick", type=Path, required=True, help="result.json of ci.py quick on the B HEAD")
    t = sub.add_parser("e3")
    t.add_argument("--parent", type=Path, required=True)
    t.add_argument("--child", type=Path, required=True)
    t.add_argument("--expect-parent", required=True)
    t.add_argument("--expect-child", required=True)
    t.add_argument("--pr", required=True)
    t.add_argument("--declarations", type=Path, required=True)
    t.add_argument("--perturbed", type=Path, required=True)
    c = sub.add_parser("e3-chain")
    c.add_argument("--declarations", type=Path, required=True)
    c.add_argument("--head", required=True)
    c.add_argument("--records", type=Path, nargs="+", required=True)
    b = sub.add_parser("e4")
    b.add_argument("--a", type=Path, required=True)
    b.add_argument("--b", type=Path, required=True)
    b.add_argument("--e1", type=Path, required=True)
    b.add_argument("--expect-b", required=True)
    for name, p in sub.choices.items():
        if name != "freeze":
            p.add_argument("--verdict", type=Path, help="write the full verdict JSON here")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        frozen = freeze(args.noise)
        print(json.dumps({"status": frozen["status"], "delta": frozen["delta"], "output": str(ROOT / FROZEN)}))
        return 0
    if args.command == "noise":
        result = noise(args.run)
    elif args.command == "negative":
        result = negative(args.run)
    elif args.command in ("e1", "e2"):
        result = timing_verdict(
            args.command,
            args.run,
            args.negative_control,
            args.declarations,
            args.expect_b,
            getattr(args, "extension", None),
            getattr(args, "quick", None),
        )
    elif args.command == "e3":
        result = e3(
            args.parent, args.child, args.expect_parent, args.expect_child, args.pr, args.declarations, args.perturbed
        )
    elif args.command == "e3-chain":
        result = e3_chain(args.declarations, args.records, args.head)
    else:
        result = e4(args.a, args.b, args.e1, args.expect_b)
    text = json.dumps(result, indent=1, default=str)
    if args.verdict is not None:
        args.verdict.write_text(text + "\n")
    summary = {"command": result["command"], "verdict": result["verdict"], "findings": result["findings"]}
    print(json.dumps(summary, default=str))
    return 0 if result["verdict"] in ("PASS", "IDENTICAL", "DETECTED") else 1


if __name__ == "__main__":
    sys.exit(main())
