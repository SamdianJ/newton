# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the coverage registry: every merged feature is guarded in the unit, pr and daily tiers or has an approved
exemption, and every test, case, file and command the registry names exists (stage TT, PRD section 6).

    python -m scripts.monolithic_reference.check_feature_guards [--registry PATH] [--base REF]

The registry (``fixtures/feature_guards.json``) lists per feature an ``id``, the ``stage`` that delivered it, ``unit``
test ids per device (``{"cpu": [Class.method, ...], "cuda": [...]}``: CPU ids are collected with CUDA hidden, CUDA ids
are CUDA tests in the sense of the pr tier's CUDA part; neither may be decorator-skipped), ``pr`` cases of the frozen
pr-e2e manifest (``<id>/<precision>``), one ``daily`` CI job, an optional ``weekly`` FP64 job, optional
``extra`` jobs (the feature's other stage E2Es: ``stage::fp32::feature/<id>/<name>``, each with ``role`` ``gate`` or
``diagnostic`` and ``open_items`` naming a known failure or why it is diagnostic) and optional ``known_failures``
(open-item ids): ``{"job": "stage::fp32::<job>", "inputs": [repository paths], "command": [[module,
arg, ...], ...], "assets": [...], "expected_s": seconds | null}``. The command steps run
``scripts.monolithic_reference.<module>``; the CI job fills ``{output}`` and ``{assets}`` (the asset root
``asset/monolithic/data``). Every input must be a command argument, a step's module file or listed in
``default_inputs`` (a file a step's module reads through its constants), and an input must bind a gate or recipe (a
``.json`` file) unless ``gate_binding`` is ``"runner"`` (gates that are runner constants). Every asset (a path under
the asset root) must have files in ``asset/monolithic/files.sha256``, unless ``pending_assets[<asset>] = {"reason",
"approved"}`` says it is not published yet; every ``{assets}/<path>`` argument must lie in a listed asset (no bare
``{assets}``, no ``.`` or ``..`` segment), and a ``--negative <dir>`` (or ``--negative=<dir>``) argument needs an
earlier step of the same module whose first argument is ``<dir>`` (the evaluation it reads). A feature job
(``stage::<precision>::feature/...``) must end with ``feature_verdict ... --output {output}/verdict.json``, the one
file the CI reads, and that step passes ``--expect-precision`` (the job's) and ``--expect-device cuda:0`` once each. A
feature whose pr cases run a method file with a ``preconditioner`` object (``pr_case_methods``) runs that one method in
every job: each ``run_tet_stress`` step passes its ``--preconditioner`` and ``--method`` once, the job lists the file as an
input and its verdict passes ``--expect-preconditioner``; every other feature's ``run_tet_stress`` steps run the
default block Jacobi (P10d PR3 review). A tier without a guard (an empty
``unit`` device list, an empty ``pr`` list, a null ``daily``) needs ``exempt[<tier>] = {"reason", "approved"}`` with
tiers ``unit-cpu``, ``unit-cuda``, ``pr`` and ``daily``; an exemption beside a guard is an error, as is a repeated
feature id or daily job (the E4 judge refuses both), an unknown key or a tier value of the wrong type.

Prints ``FEATURE <id> unit cpu=<n> cuda=<n> pr=<n|exempt> daily=<job|exempt>`` per feature (a unit count is followed
by ``(<n> slow or skipped)`` when that many of its ids are on the slow list or the expected runtime skips, which the
unit tier does not run), ``NOTE`` lines (no CUDA on this machine: the CUDA ids were not checked; an asset pending
publication), then ``PROBLEM`` lines: a unit id not collected on its device, a device whose ids the unit tier runs
none of, a pr case not in the manifest, an input that is not a tracked file or not used by the command, an asset not
in the asset manifest, a malformed entry. With ``--base REF``, ``WEAKENED`` lines list what the registry committed at REF guarded that this one does not
(a feature, a unit id, a pr case, a daily or weekly job, input, command step or asset, a new exemption): reported,
not errors, since such a change is a recorded decision (the guard hook notes it); a base without a registry is said
so. The slow list's ``guarded_by`` ids must be collected fast tests (``test_tiers.guard_problems``): a guard that is
not collected or is itself slow is a PROBLEM. Exit 1 when there is a PROBLEM, 2 when REF does not resolve, a file
cannot be read or test collection fails.
"""

import argparse
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

from scripts.monolithic_reference import test_tiers

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = "scripts/monolithic_reference/fixtures/feature_guards.json"
PR_E2E_MANIFEST = "scripts/monolithic_reference/fixtures/pr_e2e_cases_frozen_v1.json"
MODULES = "scripts/monolithic_reference"
ASSET_MANIFEST = "asset/monolithic/files.sha256"  # its paths are relative to asset/monolithic: data/<asset>/...
DEVICES = ("cpu", "cuda")
UNIT_KIND = {"cpu": "cpu-unit", "cuda": "cuda-affected"}  # the expected-skip kinds of each device's unit part
TIERS = ("unit-cpu", "unit-cuda", "pr", "daily")
JOB_PREFIX = {"daily": "stage::fp32::", "weekly": "stage::fp64::", "extra": "stage::fp32::feature/"}
TOP_KEYS = {"version", "note", "features"}
FEATURE_KEYS = {"id", "stage", "unit", "pr", "daily", "weekly", "extra", "exempt", "known_failures"}
JOB_KEYS = {"job", "inputs", "command", "assets", "expected_s", "default_inputs", "gate_binding", "pending_assets"}
EXTRA_KEYS = JOB_KEYS | {"role", "open_items"}
METHOD_RUNNERS = ("run_tet_stress",)  # the runners that take --preconditioner and --method
VERDICT = "{output}/verdict.json"  # the feature_verdict record every feature job writes; the CI reads only it
OPEN_ITEM = re.compile(r"[A-Za-z0-9]+(-[A-Za-z0-9]+)+")


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)


def _strings(value):
    """The string items of ``value`` when it is a list, else none (a malformed entry is reported elsewhere)."""
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def guards(registry):
    """{feature id: (set of guard strings, set of exemptions)}: unit ids, pr cases, daily, weekly and extra jobs with
    their inputs, assets and command steps; exempted tiers, ``<tier>-pending-asset:<asset>`` for an asset not yet
    published and ``extra-diagnostic:<job>`` for a diagnostic extra job. The guard hook compares the same strings."""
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
        exempt = set(feature.get("exempt")) if isinstance(feature.get("exempt"), dict) else set()
        for tier in ("daily", "weekly"):
            job = feature.get(tier) if isinstance(feature.get(tier), dict) else {}
            pending = job.get("pending_assets") if isinstance(job.get("pending_assets"), dict) else {}
            exempt |= {f"{tier}-pending-asset:{a}" for a in pending}
        extras = feature.get("extra") if isinstance(feature.get("extra"), list) else []
        for job in (e for e in extras if isinstance(e, dict) and isinstance(e.get("job"), str)):
            name = job["job"]
            items.add(f"extra:{name}")
            items |= {f"extra-input:{name}:{p}" for p in _strings(job.get("inputs"))}
            items |= {f"extra-asset:{name}:{a}" for a in _strings(job.get("assets"))}
            command = job.get("command") if isinstance(job.get("command"), list) else []
            items |= {f"extra-command:{name}:{json.dumps(s)}" for s in command}
            if job.get("role") == "diagnostic":  # a gate job turned diagnostic no longer guards
                exempt.add(f"extra-diagnostic:{name}")
            pending = job.get("pending_assets") if isinstance(job.get("pending_assets"), dict) else {}
            exempt |= {f"extra-pending-asset:{name}:{a}" for a in pending}
        found[feature["id"]] = (items, exempt)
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


def published(asset, asset_paths):
    """Whether the asset manifest has files of ``asset`` (one file or a directory under the asset root)."""
    return f"data/{asset}" in asset_paths or any(p.startswith(f"data/{asset}/") for p in asset_paths)


def _asset_problems(label, tier, job, steps, asset_paths):
    """Problems of a job's assets: listed, published or approved as pending, and covering ``{assets}/`` arguments."""
    found = []
    assets, pending = job.get("assets"), job.get("pending_assets", {})
    if not isinstance(assets, list) or len(_strings(assets)) != len(assets):
        found.append(f"{label}: {tier} assets must be a list of asset paths")
        assets = _strings(assets)
    if not isinstance(pending, dict):
        found.append(f"{label}: {tier} pending_assets must map assets to {{'reason', 'approved'}}")
        pending = {}
    for asset, approval in pending.items():
        if (
            asset not in assets
            or not isinstance(approval, dict)
            or not approval.get("reason")
            or not approval.get("approved")
        ):
            found.append(
                f"{label}: {tier} pending asset {asset} needs to be a listed asset with a reason and an approval"
            )
        elif published(asset, asset_paths):
            found.append(
                f"{label}: {tier} pending asset {asset} is published in {ASSET_MANIFEST}: drop it from pending_assets"
            )
    for asset in assets:
        if asset not in pending and not published(asset, asset_paths):
            found.append(f"{label}: {tier} asset {asset} has no file in {ASSET_MANIFEST}")
    for argument in (a for s in steps for a in s[1:]):
        for match in re.finditer(r"\{assets\}(/\S*)?", argument):
            path = (match.group(1) or "")[1:]
            if not path:
                found.append(f"{label}: {tier} argument {argument} names the whole asset root, not a listed asset")
            elif any(part in ("", ".", "..") for part in path.split("/")):
                found.append(f"{label}: {tier} argument {{assets}}/{path} has an empty, '.' or '..' path segment")
            elif not any(path == a or path.startswith(f"{a}/") for a in assets):
                found.append(f"{label}: {tier} argument {{assets}}/{path} is in no listed asset")
    return found


def _job_problems(label, tier, job, tracked, asset_paths):
    """Problems of one daily, weekly or extra entry."""
    prefix = f"{JOB_PREFIX[tier]}{label}/" if tier == "extra" else JOB_PREFIX[tier]
    if not isinstance(job, dict) or not str(job.get("job", "")).startswith(prefix):
        return [f"{label}: {tier} must be {{'job': '{prefix}<job>', ...}}" + ("" if tier == "extra" else " or null")]
    keys = EXTRA_KEYS if tier == "extra" else JOB_KEYS
    found = [f"{label}: {tier} has unknown keys {sorted(set(job) - keys)}"] if set(job) - keys else []
    inputs, command = job.get("inputs"), job.get("command")
    if not isinstance(inputs, list) or not inputs:
        found.append(f"{label}: {tier} job {job['job']} lists no input")
        inputs = inputs if isinstance(inputs, list) else []
    command = command if isinstance(command, list) else []
    steps = [s for s in command if isinstance(s, list) and s and all(isinstance(a, str) for a in s)]
    if not command or len(steps) != len(command):
        found.append(f"{label}: {tier} job {job['job']} needs a command: a list of [module, arg, ...] steps")
    used = {a for s in steps for a in s[1:]} | {f"{MODULES}/{s[0]}.py" for s in steps}
    for index, step in enumerate(steps):
        if f"{MODULES}/{step[0]}.py" not in tracked:
            found.append(f"{label}: {tier} command module {step[0]} is not {MODULES}/{step[0]}.py")
        negatives = [value for flag, value in itertools.pairwise(step) if flag == "--negative"]
        negatives += [a.split("=", 1)[1] for a in step[1:] if a.startswith("--negative=")]
        for value in negatives:  # the evaluation it reads (criteria.json) is written by the same module run on it
            if not any(len(s) > 1 and s[0] == step[0] and s[1] == value for s in steps[:index]):
                found.append(
                    f"{label}: {tier} step {index} reads --negative {value}, which no earlier {step[0]} step evaluates"
                )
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
    found += _asset_problems(label, tier, job, steps, asset_paths)
    if "::feature/" in job["job"] and (
        not steps or steps[-1][0] != "feature_verdict" or steps[-1][-2:] != ["--output", VERDICT]
    ):
        found.append(f"{label}: {tier} job {job['job']} must end with feature_verdict ... --output {VERDICT}")
    elif "::feature/" in job["job"]:
        # The verdict refuses a run of another precision or device (TT stage pre-review): it must name the job's own.
        precision = job["job"].split("::")[1]
        verdict_step = steps[-1]

        if _flag_values(verdict_step, "--expect-precision") != [precision]:
            found.append(
                f"{label}: {tier} job {job['job']} feature_verdict must pass --expect-precision {precision} once"
            )
        if _flag_values(verdict_step, "--expect-device") != ["cuda:0"]:  # the stage and daily jobs are CUDA runs
            found.append(f"{label}: {tier} job {job['job']} feature_verdict must pass --expect-device cuda:0 once")
    seconds = job.get("expected_s")
    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds <= 0):
        found.append(f"{label}: {tier} expected_s must be positive seconds or null")
    return found


def _flag_values(step, flag):
    """The values ``step`` gives ``flag``: as ``flag value``, ``flag=value`` or an abbreviation argparse would accept
    (a prefix of the flag), so a repeated flag (argparse keeps the last) is seen."""
    values = []
    for index, token in enumerate(step[1:], start=1):
        name, equals, given = token.partition("=")
        if len(name) > 2 and name.startswith("--") and flag.startswith(name):
            values.append(given if equals else (step[index + 1] if index + 1 < len(step) else None))
    return values


def _method_problems(label, job, methods):
    """Problems of a feature job against the method files its pr cases run ({path: preconditioner object}; none:
    the default block Jacobi): every runner step runs the method and the verdict checks the preconditioner, so the
    job cannot run block Jacobi under the feature's name (P10d PR3 review 2: the daily job of an SGS feature had no
    iteration gate, and its verdict bound source, precision and device only); without a method no runner step
    leaves block Jacobi, the path every other daily job guards (review 3)."""
    found, name = [], job.get("job")
    command = job.get("command") if isinstance(job.get("command"), list) else []
    steps = [s for s in command if isinstance(s, list) and s and all(isinstance(a, str) for a in s)]
    inputs = job.get("inputs") if isinstance(job.get("inputs"), list) else []

    def same(values, option):
        try:
            return len(values) == 1 and values[0] is not None and json.loads(values[0]) == option
        except ValueError:
            return False

    runs = [i for i, s in enumerate(steps) if s[0] in METHOD_RUNNERS]
    if len(methods) > 1:
        return [f"{label}: pr cases run more than one method file {sorted(methods)}; a feature runs one"]
    if not methods:
        for index in runs:
            for given in _flag_values(steps[index], "--preconditioner"):
                try:
                    option = json.loads(given) if given and given.lstrip().startswith("{") else {"method": given}
                except ValueError:
                    option = {"method": given}
                if not isinstance(option, dict) or option.get("method") != "block_jacobi":
                    found.append(
                        f"{label}: job {name} step {index} runs --preconditioner {given}, but no pr case of the feature "
                        "runs a method file: its jobs guard the default block Jacobi"
                    )
    for path, option in methods.items():
        spelled = json.dumps(option)
        if path not in inputs:
            found.append(f"{label}: job {name} does not list its pr method {path} as an input")
        if not runs:
            found.append(f"{label}: job {name} has no {'/'.join(METHOD_RUNNERS)} step running its pr method {path}")
        for index in runs:
            if _flag_values(steps[index], "--method") != [path] or not same(
                _flag_values(steps[index], "--preconditioner"), option
            ):
                found.append(
                    f"{label}: job {name} step {index} must pass --preconditioner {spelled} --method {path} once each"
                )
        verdicts = [s for s in steps if s[0] == "feature_verdict"]
        if verdicts and not same(_flag_values(verdicts[-1], "--expect-preconditioner"), option):
            found.append(f"{label}: job {name} feature_verdict must pass --expect-preconditioner {spelled} once")
    return found


def pr_case_methods(manifest):
    """{case key: {"path", "preconditioner"}} of the pr-e2e manifest's cases whose method file names a particle
    preconditioner (the tet-stress cases; the contact and cloth method files configure other things)."""
    methods = {}
    for case in manifest.get("cases", []):
        if case.get("method"):
            option = json.loads((ROOT / case["method"]).read_text()).get("preconditioner")
            if isinstance(option, dict):
                methods[f"{case['id']}/{case['precision']}"] = {"path": case["method"], "preconditioner": option}
    return methods


def problems(registry, collected, pr_cases, tracked, asset_paths, not_in_unit_tier=None, pr_methods=None):
    """(per-feature summary lines, problem lines) of a registry against the collected test ids ({device: ids}; a
    device absent from ``collected`` is not checked), the pr-e2e manifest keys, the tracked repository paths, the
    paths of the asset manifest, the ids the unit tier does not run ({device: ids}: slow or expected skips) and the
    method files of the pr cases that run one (``pr_case_methods``)."""
    summary, found = [], []
    not_in_unit_tier = not_in_unit_tier or {}
    pr_methods = pr_methods or {}
    features = registry.get("features") if isinstance(registry, dict) else None
    if not isinstance(registry, dict) or registry.get("version") != 1 or not isinstance(features, list) or not features:
        return summary, ["the registry needs version 1 and a non-empty features list"]
    if set(registry) - TOP_KEYS:
        found.append(f"the registry has unknown keys {sorted(set(registry) - TOP_KEYS)}")
    ids, jobs = [], []
    for feature in features:
        label = feature.get("id") if isinstance(feature, dict) else None
        if not isinstance(label, str) or not label:
            found.append(f"a feature without an id: {feature!r}"[:200])
            continue
        ids.append(label)
        if set(feature) - FEATURE_KEYS:
            found.append(f"{label}: unknown keys {sorted(set(feature) - FEATURE_KEYS)}")
        if not feature.get("stage"):
            found.append(f"{label}: no stage")
        known = feature.get("known_failures", [])
        if not isinstance(known, list) or (not known and "known_failures" in feature):
            found.append(f"{label}: known_failures must be a non-empty list of open-item ids")
        elif not all(isinstance(k, str) and OPEN_ITEM.fullmatch(k) for k in known):
            found.append(f"{label}: known_failures must be open-item ids such as P9d-SELF-01, got {known}")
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
        guarded, skipped = {}, {}
        for device in DEVICES:
            tests = unit.get(device, [])
            if not isinstance(tests, list) or not all(isinstance(t, str) for t in tests):
                found.append(f"{label}: unit {device} must be a list of test ids")
                tests = []
            guarded[f"unit-{device}"] = bool(tests)
            skipped[device] = sum(t in not_in_unit_tier.get(device, ()) for t in tests)
            if tests and skipped[device] == len(tests):
                found.append(
                    f"{label}: unit {device} ids are all slow or expected skips: the unit tier runs none of them"
                )
            if device in collected:
                gone = [t for t in tests if t not in collected[device]]
                if gone:
                    found.append(f"{label}: unit {device} ids not collected: {gone[:5]}")
            if len(set(tests)) != len(tests):
                found.append(f"{label}: unit {device} repeats ids")
        cases = feature.get("pr", [])
        if not isinstance(cases, list):
            found.append(f"{label}: pr must be a list of cases")
            cases = []
        for case in cases:
            if not isinstance(case, str) or case not in pr_cases:
                found.append(f"{label}: pr case {case} is not in {PR_E2E_MANIFEST}")
        guarded["pr"] = bool(cases)
        for tier in ("daily", "weekly"):
            if feature.get(tier) is not None:
                found += _job_problems(label, tier, feature[tier], tracked, asset_paths)
                if isinstance(feature[tier], dict) and isinstance(feature[tier].get("job"), str):
                    jobs.append(feature[tier]["job"])
        extras = feature.get("extra", [])
        if not isinstance(extras, list):
            found.append(f"{label}: extra must be a list of jobs")
            extras = []
        for job in extras:
            found += _job_problems(label, "extra", job, tracked, asset_paths)
            if not isinstance(job, dict):
                continue
            if isinstance(job.get("job"), str):
                jobs.append(job["job"])
            items = job.get("open_items", [])
            if job.get("role") not in ("gate", "diagnostic"):
                found.append(f"{label}: extra {job.get('job')} role must be 'gate' or 'diagnostic'")
            if not isinstance(items, list) or not all(isinstance(i, str) and OPEN_ITEM.fullmatch(i) for i in items):
                found.append(f"{label}: extra {job.get('job')} open_items must be open-item ids")
            elif job.get("role") == "diagnostic" and not items:
                found.append(f"{label}: extra {job.get('job')} is diagnostic without an open item saying why")
        methods = {
            pr_methods[c]["path"]: pr_methods[c]["preconditioner"]
            for c in cases
            if isinstance(c, str) and c in pr_methods
        }
        for job in [feature.get("daily"), feature.get("weekly"), *extras]:
            if isinstance(job, dict):
                found += _method_problems(label, job, methods)
        guarded["daily"] = feature.get("daily") is not None
        for tier in TIERS:
            if not guarded[tier] and tier not in exempt:
                found.append(f"{label}: no {tier} guard and no approved exemption")
            if guarded[tier] and tier in exempt:
                found.append(f"{label}: {tier} has a guard and an exemption")
        counts = " ".join(
            f"{d}={len(_strings(unit.get(d)))}" + (f" ({skipped[d]} slow or skipped)" if skipped[d] else "")
            for d in DEVICES
        )
        pr = len(cases) if cases else "exempt"
        daily = feature["daily"].get("job") if isinstance(feature.get("daily"), dict) else "exempt"
        weekly = f" weekly={feature['weekly'].get('job')}" if isinstance(feature.get("weekly"), dict) else ""
        extra = f" extra={len(extras)}" if extras else ""
        summary.append(f"FEATURE {label} unit {counts} pr={pr} daily={daily}{weekly}{extra}")
    for name, values in (("feature ids", ids), ("jobs", jobs)):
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
    except test_tiers.NoCudaError:  # no CUDA here: the CUDA variants (``_cuda_0``) are not collected
        return ids
    ids["cuda"] = [r["id"] for r in rows if test_tiers._cuda_name(r) and not r["decorator_skip"]]
    return ids


def not_in_unit_tier():
    """{device: ids} the unit tier does not run: the slow list and the expected runtime skips of its kind."""
    slow = set(test_tiers.slow_tests())
    return {d: slow | set(test_tiers.runtime_skips(kind)) for d, kind in UNIT_KIND.items()}


def asset_manifest_paths():
    """The paths listed in the asset manifest (``<sha256>  <path>`` lines)."""
    return {line.split(None, 1)[1] for line in (ROOT / ASSET_MANIFEST).read_text().splitlines() if line.strip()}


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
        asset_paths = asset_manifest_paths()
        collected, excluded = collected_ids(), not_in_unit_tier()
        methods = pr_case_methods(manifest)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"check_feature_guards: {error}", file=sys.stderr)
        return 2
    pr_cases = {f"{c['id']}/{c['precision']}" for c in manifest.get("cases", [])}
    tracked = set(_git("ls-files").stdout.splitlines())
    summary, found = problems(registry, collected, pr_cases, tracked, asset_paths, excluded, methods)
    slow_found, unchecked = test_tiers.guard_problems(test_tiers.slow_tests(), collected)
    found += slow_found
    for line in summary:
        print(line)
    if "cuda" not in collected:
        print("NOTE no CUDA on this machine: the CUDA unit ids were not checked")
    if unchecked:
        print(f"NOTE {len(unchecked)} slow-list guards were not checked without CUDA: {unchecked[:3]}")
    for feature, (_, exempt) in sorted(guards(registry).items()):
        for item in sorted(e for e in exempt if "-pending-asset:" in e):
            print(f"NOTE {feature} {item}: not in {ASSET_MANIFEST} yet (approved as pending)")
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
