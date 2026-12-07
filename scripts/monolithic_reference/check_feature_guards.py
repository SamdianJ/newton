# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the coverage registry: every merged feature is guarded in the unit, pr and daily tiers or has an approved
exemption, and every test, case, file and command the registry names exists (stage TT, PRD section 6).

    python -m scripts.monolithic_reference.check_feature_guards [--registry PATH] [--base REF]

The registry (``fixtures/feature_guards.json``) lists per feature an ``id``, the ``stage`` that delivered it, ``unit``
test ids per device (``{"cpu": [Class.method, ...], "cuda": [...]}``: the CPU ids run with CUDA hidden, the CUDA ids
are the CUDA tests the pr tier's CUDA part runs), ``pr`` cases of the frozen pr-e2e manifest (``<id>/<precision>``),
one ``daily`` CI job and an optional ``weekly`` FP64 job: ``{"job": "stage::fp32::<job>", "inputs": [repository
paths], "command": [[module, arg, ...], ...], "assets": [...], "expected_s": seconds | null}``. The command steps run
``scripts.monolithic_reference.<module>`` (``{output}`` and ``{assets}`` are filled by the CI job); every input must
be a command argument, a step's module file or listed in ``default_inputs`` (a file a step's module reads through
its constants), and an input must bind a gate or recipe (a ``.json`` file) unless
``gate_binding`` is ``"runner"`` (gates that are runner constants). A tier without a guard (an empty ``unit``
device list, an empty ``pr`` list, a null ``daily``) needs ``exempt[<tier>] = {"reason", "approved"}`` with tiers
``unit-cpu``, ``unit-cuda``, ``pr`` and ``daily``; an exemption beside a guard is an error, as is a repeated feature
id or daily job (the E4 judge refuses both).

Prints ``FEATURE <id> unit cpu=<n> cuda=<n> pr=<n|exempt> daily=<job|exempt>`` per feature, then ``PROBLEM`` lines:
a unit id not collected on its device (CUDA ids are checked only on a machine with CUDA; otherwise a ``NOTE`` says
so), a pr case not in the manifest, an input that is not a tracked file or not used by the command, a malformed
entry. With ``--base REF``, ``WEAKENED`` lines list what the registry committed at REF guarded that this one does not
(a feature, a unit id, a pr case, a daily or weekly job, input, command step or asset, a new exemption): reported,
not errors, since the guard hook asks the user before such a change; a base without a registry is said so. Exit 1
when there is a PROBLEM, 2 when REF does not resolve or a file cannot be read.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from scripts.monolithic_reference import test_tiers

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "scripts/monolithic_reference/fixtures/feature_guards.json"
PR_E2E_MANIFEST = "scripts/monolithic_reference/fixtures/pr_e2e_cases_frozen_v1.json"
MODULES = "scripts/monolithic_reference"
DEVICES = ("cpu", "cuda")
TIERS = ("unit-cpu", "unit-cuda", "pr", "daily")
JOB_PREFIX = {"daily": "stage::fp32::", "weekly": "stage::fp64::"}


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)


def _strings(value):
    """The string items of ``value`` when it is a list, else none (a malformed entry is reported elsewhere)."""
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def guards(registry):
    """{feature id: (set of guard strings, set of exempted tiers)}; the guard hook compares the same strings."""
    found = {}
    for feature in registry.get("features", []) if isinstance(registry, dict) else []:
        if not isinstance(feature, dict) or not isinstance(feature.get("id"), str):
            continue
        unit = feature.get("unit") if isinstance(feature.get("unit"), dict) else {}
        items = {f"unit:{d}:{t}" for d in DEVICES for t in _strings(unit.get(d))}
        items |= {f"pr:{c}" for c in _strings(feature.get("pr"))}
        for tier in ("daily", "weekly"):
            job = feature.get(tier) if isinstance(feature.get(tier), dict) else {}
            if job.get("job"):
                items.add(f"{tier}:{job['job']}")
                items |= {f"{tier}-input:{p}" for p in _strings(job.get("inputs"))}
                items |= {f"{tier}-asset:{a}" for a in _strings(job.get("assets"))}
                command = job.get("command") if isinstance(job.get("command"), list) else []
                items |= {f"{tier}-command:{json.dumps(s)}" for s in command}
        exempt = feature.get("exempt") if isinstance(feature.get("exempt"), dict) else {}
        found[feature["id"]] = (items, set(exempt))
    return found


def weakened(before, after):
    """What ``before`` guarded that ``after`` no longer does, and the exemptions ``after`` adds."""
    old, new = guards(before), guards(after)
    lines = [f"feature {f} removed" for f in sorted(set(old) - set(new))]
    for feature in sorted(set(old) & set(new)):
        lines += [f"{feature} drops {g}" for g in sorted(old[feature][0] - new[feature][0])]
    for feature in sorted(new):
        lines += [
            f"{feature} adds exempt:{t}"
            for t in sorted(new[feature][1] - (old[feature][1] if feature in old else set()))
        ]
    return lines


def _job_problems(label, tier, job, tracked):
    """Problems of one daily or weekly entry."""
    if not isinstance(job, dict) or not str(job.get("job", "")).startswith(JOB_PREFIX[tier]):
        return [f"{label}: {tier} must be {{'job': '{JOB_PREFIX[tier]}<job>', ...}} or null"]
    found = []
    inputs, command = job.get("inputs"), job.get("command")
    if not isinstance(inputs, list) or not inputs:
        found.append(f"{label}: {tier} job {job['job']} lists no input")
        inputs = inputs if isinstance(inputs, list) else []
    command = command if isinstance(command, list) else []
    steps = [s for s in command if isinstance(s, list) and s and all(isinstance(a, str) for a in s)]
    if not command or len(steps) != len(command):
        found.append(f"{label}: {tier} job {job['job']} needs a command: a list of [module, arg, ...] steps")
    used = {a for s in steps for a in s[1:]} | {f"{MODULES}/{s[0]}.py" for s in steps}
    for step in steps:
        if f"{MODULES}/{step[0]}.py" not in tracked:
            found.append(f"{label}: {tier} command module {step[0]} is not {MODULES}/{step[0]}.py")
    defaults = job.get("default_inputs", [])  # read by a step's module through its constants, not an argument
    strings = _strings(defaults)
    if not isinstance(defaults, list) or len(strings) != len(defaults) or not set(strings) <= set(_strings(inputs)):
        found.append(f"{label}: {tier} default_inputs must be a subset of its inputs")
        defaults = []
    for path in inputs:
        if not isinstance(path, str) or path not in tracked:
            found.append(f"{label}: {tier} input {path} is not a tracked file")
        elif path not in used and path not in defaults:
            found.append(f"{label}: {tier} input {path} is not used by the command")
    if job.get("gate_binding") != "runner" and not any(isinstance(p, str) and p.endswith(".json") for p in inputs):
        found.append(
            f"{label}: {tier} job {job['job']} binds no gate or recipe file (gate_binding 'runner' or a .json input)"
        )
    if not isinstance(job.get("assets"), list) or not all(isinstance(a, str) for a in job["assets"]):
        found.append(f"{label}: {tier} assets must be a list of asset paths")
    seconds = job.get("expected_s")
    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0):
        found.append(f"{label}: {tier} expected_s must be positive seconds or null")
    return found


def problems(registry, collected, pr_cases, tracked):
    """(per-feature summary lines, problem lines) of a registry against the collected test ids ({device: ids}; a
    device absent from ``collected`` is not checked), the pr-e2e manifest keys and the tracked repository paths."""
    summary, found = [], []
    features = registry.get("features") if isinstance(registry, dict) else None
    if not isinstance(registry, dict) or registry.get("version") != 1 or not isinstance(features, list) or not features:
        return summary, ["the registry needs version 1 and a non-empty features list"]
    ids, jobs = [], []
    for feature in features:
        label = feature.get("id") if isinstance(feature, dict) else None
        if not isinstance(label, str) or not label:
            found.append(f"a feature without an id: {feature!r}"[:200])
            continue
        ids.append(label)
        if not feature.get("stage"):
            found.append(f"{label}: no stage")
        exempt = feature.get("exempt", {})
        if not isinstance(exempt, dict):
            found.append(f"{label}: exempt must map tiers to {{'reason', 'approved'}}")
            exempt = {}
        for tier, approval in exempt.items():
            if (
                tier not in TIERS
                or not isinstance(approval, dict)
                or not approval.get("reason")
                or not approval.get("approved")
            ):
                found.append(f"{label}: exemption {tier} needs a tier in {TIERS}, a reason and an approval")
        unit = feature.get("unit")
        if not isinstance(unit, dict) or set(unit) - set(DEVICES):
            found.append(f"{label}: unit must be {{'cpu': [ids], 'cuda': [ids]}}")
            unit = {}
        guarded = {}
        for device in DEVICES:
            tests = unit.get(device) or []
            if not isinstance(tests, list) or not all(isinstance(t, str) for t in tests):
                found.append(f"{label}: unit {device} must be a list of test ids")
                tests = []
            guarded[f"unit-{device}"] = bool(tests)
            if device in collected:
                gone = [t for t in tests if t not in collected[device]]
                if gone:
                    found.append(f"{label}: unit {device} ids not collected: {gone[:5]}")
            if len(set(tests)) != len(tests):
                found.append(f"{label}: unit {device} repeats ids")
        cases = feature.get("pr") or []
        if not isinstance(cases, list):
            found.append(f"{label}: pr must be a list of cases")
            cases = []
        for case in cases:
            if not isinstance(case, str) or case not in pr_cases:
                found.append(f"{label}: pr case {case} is not in {PR_E2E_MANIFEST}")
        guarded["pr"] = bool(cases)
        for tier in ("daily", "weekly"):
            if feature.get(tier) is not None:
                found += _job_problems(label, tier, feature[tier], tracked)
                if tier == "daily" and isinstance(feature[tier], dict) and isinstance(feature[tier].get("job"), str):
                    jobs.append(feature[tier]["job"])
        guarded["daily"] = feature.get("daily") is not None
        for tier in TIERS:
            if not guarded[tier] and tier not in exempt:
                found.append(f"{label}: no {tier} guard and no approved exemption")
            if guarded[tier] and tier in exempt:
                found.append(f"{label}: {tier} has a guard and an exemption")
        counts = " ".join(f"{d}={len(unit.get(d) or [])}" for d in DEVICES)
        pr = len(cases) if cases else "exempt"
        daily = feature["daily"].get("job") if isinstance(feature.get("daily"), dict) else "exempt"
        weekly = f" weekly={feature['weekly'].get('job')}" if isinstance(feature.get("weekly"), dict) else ""
        summary.append(f"FEATURE {label} unit {counts} pr={pr} daily={daily}{weekly}")
    for name, values in (("feature ids", ids), ("daily jobs", jobs)):
        repeated = sorted({v for v in values if values.count(v) > 1}, key=str)
        if repeated:
            found.append(f"repeated {name}: {repeated}")
    return summary, found


def collected_ids():
    """{device: test ids}: the CPU tests run with CUDA hidden, and, when this machine has CUDA, the CUDA tests the pr
    tier's CUDA part runs (both without decorator-skipped tests)."""
    ids = {"cpu": [r["id"] for r in test_tiers.collect(cuda=False) if not r["decorator_skip"]]}
    try:
        rows = test_tiers.collect(cuda=True, require_cuda=True)
    except RuntimeError:  # no CUDA here: the CUDA variants (``_cuda_0``) are not collected
        return ids
    ids["cuda"] = [r["id"] for r in rows if test_tiers._cuda_name(r) and not r["decorator_skip"]]
    return ids


def base_registry(ref):
    """The registry committed at ``ref``, or None when that commit has none; raises ValueError for a bad ref."""
    if _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
        raise ValueError(f"--base {ref!r} does not name a commit")
    shown = _git("show", f"{ref}:{REGISTRY}")
    if shown.returncode != 0:
        if _git("cat-file", "-e", f"{ref}:{REGISTRY}").returncode != 0:
            return None
        raise ValueError(f"{REGISTRY} at {ref} cannot be read: {shown.stderr.strip()}")
    return json.loads(shown.stdout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", type=Path, default=ROOT / REGISTRY)
    parser.add_argument("--base", help="report what the registry committed at this ref guarded that this one does not")
    args = parser.parse_args(argv)
    try:
        registry = json.loads(args.registry.read_text())
        manifest = json.loads((ROOT / PR_E2E_MANIFEST).read_text())
        before = base_registry(args.base) if args.base else None
    except (OSError, ValueError) as error:
        print(f"check_feature_guards: {error}", file=sys.stderr)
        return 2
    pr_cases = {f"{c['id']}/{c['precision']}" for c in manifest.get("cases", [])}
    tracked = set(_git("ls-files").stdout.splitlines())
    collected = collected_ids()
    summary, found = problems(registry, collected, pr_cases, tracked)
    for line in summary:
        print(line)
    if "cuda" not in collected:
        print("NOTE no CUDA on this machine: the CUDA unit ids were not checked")
    for line in found:
        print(f"PROBLEM {line}")
    if args.base and before is None:
        print(f"BASE {args.base} has no {REGISTRY}: nothing to compare")
    elif args.base:
        for line in weakened(before, registry):
            print(f"WEAKENED {line}")
    print(f"REGISTRY features={len(summary)} problems={len(found)}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
