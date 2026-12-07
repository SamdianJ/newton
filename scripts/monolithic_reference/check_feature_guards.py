# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the coverage registry: every merged feature is guarded in the unit, pr and daily tiers or has an approved
exemption, and every test, case and file the registry names exists (stage TT, PRD section 6).

    python -m scripts.monolithic_reference.check_feature_guards [--registry PATH] [--base REF]

The registry (``fixtures/feature_guards.json``) lists per feature an ``id``, the ``stage`` that delivered it, ``unit``
patterns over test ids (``Class.method``, fnmatch: ``TestA.*``, ``TestA.test_x_*``), ``pr`` cases of the frozen
pr-e2e manifest (``<id>/<precision>``), one ``daily`` CI job (``{"job": "stage::fp32::<job>", "inputs": [repository
paths]}``) and an optional ``weekly`` job (``stage::fp64::<job>``). A tier without a guard (an empty ``unit`` or
``pr`` list, a null ``daily``) needs ``exempt[<tier>] = {"reason", "approved"}``; an exemption beside a guard is an
error, as is a repeated feature id or daily job (the E4 judge refuses both).

Prints ``FEATURE <id> unit cpu=<n> cuda=<n> pr=<n|exempt> daily=<job|exempt>`` per feature (test counts over the
collections with CUDA hidden and, when this machine has CUDA, visible), then ``PROBLEM`` lines: a unit pattern
matching no collected test, a pr case not in the manifest, an input that is not a tracked file, a malformed entry.
With ``--base REF``, ``WEAKENED`` lines list what the registry committed at REF guarded that this one no longer does
(a feature, a unit pattern, a pr case, a daily or weekly job or input, a new exemption): reported, not errors, since
the guard hook asks the user before such a change. Exit 1 when there is a PROBLEM.
"""

import argparse
import fnmatch
import json
import subprocess
import sys
from pathlib import Path

from scripts.monolithic_reference import test_tiers

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "scripts/monolithic_reference/fixtures/feature_guards.json"
PR_E2E_MANIFEST = "scripts/monolithic_reference/fixtures/pr_e2e_cases_frozen_v1.json"
TIERS = ("unit", "pr", "daily")
JOB_PREFIX = {"daily": "stage::fp32::", "weekly": "stage::fp64::"}


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)


def guards(registry):
    """{feature id: (set of guard strings, set of exempted tiers)}, the form the guard hook compares."""
    found = {}
    for feature in registry.get("features", []):
        if not isinstance(feature, dict) or not isinstance(feature.get("id"), str):
            continue
        items = {f"unit:{u}" for u in feature.get("unit") or [] if isinstance(u, str)}
        items |= {f"pr:{c}" for c in feature.get("pr") or [] if isinstance(c, str)}
        for tier in ("daily", "weekly"):
            job = feature.get(tier) if isinstance(feature.get(tier), dict) else {}
            if job.get("job"):
                items.add(f"{tier}:{job['job']}")
                items |= {f"{tier}-input:{p}" for p in job.get("inputs") or [] if isinstance(p, str)}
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


def problems(registry, collected, pr_cases, tracked):
    """(per-feature summary lines, problem lines) of a registry against the collected test ids ({device: ids}),
    the pr-e2e manifest keys and the tracked repository paths."""
    summary, found = [], []
    features = registry.get("features") if isinstance(registry, dict) else None
    if registry.get("version") != 1 or not isinstance(features, list) or not features:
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
        exempt = feature.get("exempt") or {}
        for tier, approval in exempt.items():
            if (
                tier not in TIERS
                or not isinstance(approval, dict)
                or not approval.get("reason")
                or not approval.get("approved")
            ):
                found.append(f"{label}: exemption {tier} needs a tier in {TIERS}, a reason and an approval")
        counts = {}
        for pattern in feature.get("unit") or []:
            matched = {d: [t for t in tests if fnmatch.fnmatchcase(t, pattern)] for d, tests in collected.items()}
            if not any(matched.values()):
                found.append(f"{label}: unit pattern {pattern} matches no collected test")
            for device, tests in matched.items():
                counts.setdefault(device, set()).update(tests)
        for case in feature.get("pr") or []:
            if case not in pr_cases:
                found.append(f"{label}: pr case {case} is not in {PR_E2E_MANIFEST}")
        for tier in ("daily", "weekly"):
            job = feature.get(tier)
            if job is None:
                continue
            if not isinstance(job, dict) or not str(job.get("job", "")).startswith(JOB_PREFIX[tier]):
                found.append(f"{label}: {tier} must be {{'job': '{JOB_PREFIX[tier]}<job>', 'inputs': [...]}} or null")
                continue
            if tier == "daily":
                jobs.append(job["job"])
            if not job.get("inputs"):
                found.append(f"{label}: {tier} job {job['job']} lists no input (gate, method or recipe file)")
            for path in job.get("inputs") or []:
                if path not in tracked:
                    found.append(f"{label}: {tier} input {path} is not a tracked file")
        guarded = {
            "unit": bool(feature.get("unit")),
            "pr": bool(feature.get("pr")),
            "daily": feature.get("daily") is not None,
        }
        for tier in TIERS:
            if not guarded[tier] and tier not in exempt:
                found.append(f"{label}: no {tier} guard and no approved exemption")
            if guarded[tier] and tier in exempt:
                found.append(f"{label}: {tier} has a guard and an exemption")
        devices = " ".join(f"{d}={len(counts.get(d, ()))}" for d in collected)
        pr = len(feature.get("pr") or []) if guarded["pr"] else "exempt"
        daily = feature["daily"]["job"] if guarded["daily"] and isinstance(feature.get("daily"), dict) else "exempt"
        weekly = f" weekly={feature['weekly']['job']}" if isinstance(feature.get("weekly"), dict) else ""
        summary.append(f"FEATURE {label} unit {devices} pr={pr} daily={daily}{weekly}")
    for name, values in (("feature ids", ids), ("daily jobs", jobs)):
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            found.append(f"repeated {name}: {repeated}")
    return summary, found


def collected_ids():
    """{device: test ids} collected with CUDA hidden and, when this machine has CUDA, visible."""
    ids = {"cpu": [r["id"] for r in test_tiers.collect(cuda=False)]}
    try:
        rows = test_tiers.collect(cuda=True, require_cuda=True)
    except RuntimeError:  # no CUDA here: the CUDA variants (``_cuda_0``) are not collected
        return ids
    ids["cuda"] = [r["id"] for r in rows if "cuda" in r["full"] or "CUDA" in r["full"]]
    return ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registry", type=Path, default=ROOT / REGISTRY)
    parser.add_argument("--base", help="report what the registry committed at this ref guarded that this one does not")
    args = parser.parse_args(argv)
    try:
        registry = json.loads(args.registry.read_text())
        manifest = json.loads((ROOT / PR_E2E_MANIFEST).read_text())
    except (OSError, ValueError) as error:
        print(f"check_feature_guards: {error}", file=sys.stderr)
        return 1
    pr_cases = {f"{c['id']}/{c['precision']}" for c in manifest.get("cases", [])}
    tracked = set(_git("ls-files").stdout.splitlines())
    summary, found = problems(registry, collected_ids(), pr_cases, tracked)
    for line in summary:
        print(line)
    for line in found:
        print(f"PROBLEM {line}")
    if args.base:
        shown = _git("show", f"{args.base}:{REGISTRY}")
        before = json.loads(shown.stdout) if shown.returncode == 0 else {"features": []}
        for line in weakened(before, registry):
            print(f"WEAKENED {line}")
    print(f"REGISTRY features={len(summary)} problems={len(found)}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
