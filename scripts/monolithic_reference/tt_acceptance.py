# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verdicts of stage TT E2E tests E2 (pr tier), E3 (bitwise quick windows) and E4 (daily) from their records.

    python -m scripts.monolithic_reference.tt_acceptance e2 --result <pr-local result.json> --head <SHA> \\
        --negative-controls <json> --output <verdict.json>
    python -m scripts.monolithic_reference.tt_acceptance e3 --reference-trace <a.json> --judged-trace <b.json> \\
        --perturbed-trace <p.json> --head <SHA> --output <verdict.json>
    python -m scripts.monolithic_reference.tt_acceptance e4 --suite <result.json> --nightly <result.json> \\
        --reference-suite <result.json> --reference-stage <result.json> --ci-sha <SHA> --head <SHA> \\
        [--approved <json>] --output <verdict.json>

Each verdict is PASS, FAIL or DIAGNOSTIC with its reasons, the judged commit (a full SHA,
compared exactly), this tool's path and sha256, the sha256 of every file it read, and the
``newton`` import and Warp version of the judging process. A missing record field, part,
case, configuration, step, count or job is FAIL, never a pass by omission. Expectations are
read from the judged commit itself (``git show <head>:<path>`` in this checkout), never from
the record being judged.

E2 reads the ``pr-local`` result of ``ci.py pr`` (schema ``PR_LOCAL_SCHEMA``). The four parts
(CPU unit, affected CUDA unit, quick, pr-e2e) must each be complete, CLEAN and carry their
build count; the run must bind the judged commit, a clean unchanged checkout whose
``newton`` import is inside it, the retained asset manifest committed at the judged commit
and the stage's own Warp caches (``dev/monolithic/test/cache/<stage>-cpu|cuda``). Each unit
part names its junit file (at its sha256): the junit test ids must equal the selection that
``scripts.monolithic_reference.test_tiers.selection`` computes at the judged commit, with no
failure or error. The quick and pr-e2e cases are those of ``quick_cases_v1.json`` and
``pr_e2e_cases_v1.json`` at the judged commit, case by case and precision by precision, each
with the manifest's step count and every manifest input (snapshot, recipe, gate and method
files) at the manifest's sha256; a pr-e2e case that lists no input is refused. Both run in
the ``production`` graph mode. Every pr-e2e case needs a feature-off negative control: a
``pr-e2e-case/1`` record at its sha256 of that case and precision with the feature off, run
on the stated commit, in which the listed gates failed. The wall clock must be at most
``E2_BUDGET_S``; a part that compiled modules or a GPU shared with another process makes it
DIAGNOSTIC.

E3 compares the traces itself with ``tet_bitwise_trace``: the reference trace of trunk
``REFERENCE_SHA`` and the trace of the judged commit, both written by the current trace
tool, with equal assets and inputs, no scene-builder module difference (no allowance),
clean ``newton/`` trees and no identity drift; every traced input and scene-builder module
must equal its bytes committed at the traced side's HEAD. Every quick window must be
IDENTICAL in FP64 and FP32 for its full length in ``quick_cases_v1.json``; the CPU
diagnostic configurations ``CPU_CONFIGURATIONS`` must be IDENTICAL, and a difference in any
other traced configuration blocks too (PRD 2.4). The negative control is a ``--perturb``
trace of the reference on a quick window after its first step, with the reference's inputs,
modules and assets: its perturbation must be applied, and its comparison with the
reference must differ first at the perturbed step.

E4 reads the two records one manual nightly writes for one SHA (``suite`` and ``nightly``):
both COMPLETE, bound to the judged commit and to the given CI commit, no worse than
KNOWN_ONLY, every planned item with a result and none NOT_RUN, nothing skipped, the
nightly an FP32 stage set. Their plans must contain the reference plans (the suite's tests,
the stage record's FP32 jobs) of the trunk records pinned by sha256 in
``REFERENCE_RECORDS``, less the removals and plus the additions of the user's approval file;
their KNOWN_FAIL sets must equal the reference's (the suite's, the stage record's FP32
items) plus the approved additions. The approval file is self-attested (``approved_by``,
``date``, ``source``); its sha256 is recorded with the other inputs.
"""

import argparse
import hashlib
import importlib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
REFERENCE_SHA = "765ac1e11869895bbc6edffdb6605846aaac964e"
E2_BUDGET_S = 1800.0
PR_LOCAL_SCHEMA = "pr-local/1"
PR_CASE_SCHEMA = "pr-e2e-case/1"
PR_PARTS = ("cpu-unit", "cuda-unit", "quick", "pr-e2e")
UNIT_PARTS = ("cpu-unit", "cuda-unit")
PART_GRAPH = {"quick": "production", "pr-e2e": "production"}
QUICK_MANIFEST = "scripts/monolithic_reference/fixtures/quick_cases_v1.json"
PR_E2E_MANIFEST = "scripts/monolithic_reference/fixtures/pr_e2e_cases_v1.json"
ASSET_MANIFEST = "asset/monolithic/files.sha256"
# Quick window scene of the trace tool -> quick case id (an FP32-only case carries the "-fp32" suffix).
QUICK_WINDOWS = {
    "quick-franka-grasp": "franka-grasp",
    "quick-franka-release": "franka-release",
    "quick-sharpa-close": "sharpa-close",
    "quick-sharpa-lift": "sharpa-lift",
}
# CPU configurations of the E3 trace: single tet and actor coupling in both precisions (plan TT-0).
CPU_CONFIGURATIONS = tuple(
    f"{scene}/cpu/{precision}" for scene in ("actor-coupling", "single-cube-r2") for precision in ("fp64", "fp32")
)
ACCEPTABLE = ("CLEAN", "CLEAN_WITH_RETRIES", "KNOWN_ONLY")
# Trunk records whose plans and KNOWN_FAIL sets are the E4 reference (P9e acceptance of 0b0a5a16; DOC_ONLY to
# 765ac1e1).
REFERENCE_RECORDS = {
    "stage": {
        "run_id": "47052560153",
        "source_sha": "0b0a5a16b0c4cbd3ae42b550c819d3c85030f05f",
        "sha256": "26669d31c12fe6ef8074977a771da48e93997d9fa518c683dee4726dacb6195b",
    },
    "suite": {
        "run_id": "47052287356",
        "source_sha": "0b0a5a16b0c4cbd3ae42b550c819d3c85030f05f",
        "sha256": "163f1efcd50feff21927fd12e9279894638fbe084f4e59f5c66af665e7b01019",
    },
}
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def committed(head, path, root=ROOT):
    """The bytes of ``path`` at commit ``head`` of this checkout, or None when absent there."""
    done = subprocess.run(["git", "-C", str(root), "show", f"{head}:{path}"], capture_output=True, check=False)
    return done.stdout if done.returncode == 0 else None


def _conclusion(fail, diagnostic):
    return "FAIL" if fail else "DIAGNOSTIC" if diagnostic else "PASS"


def _head_fail(head):
    return [] if head and FULL_SHA.match(head) else [f"--head must be a full 40-hex SHA, got {head!r}"]


def _read(path):
    return Path(path).read_bytes()


# --------------------------------------------------------------------------- E2


def quick_expectations(manifest):
    """{case/precision: (steps, {snapshot path: sha256})} of the quick manifest."""
    expected = {}
    for case in manifest["cases"]:
        for precision in case["gates"]:
            snapshot = case["snapshot"]
            expected[f"{case['id']}/{precision}"] = (case["steps"], {snapshot["path"]: snapshot["sha256"]})
    return expected


def pr_e2e_expectations(manifest):
    """{case/precision: (steps, {input path: sha256})}; a case without inputs maps to an empty dict."""
    return {
        f"{case['id']}/{case['precision']}": (case["steps"], dict(case.get("inputs", {}))) for case in manifest["cases"]
    }


def junit_ids(data):
    """(test ids ``Class.test`` of a junit file's bytes, number of failures and errors)."""
    ids, bad = [], 0
    for case in ET.fromstring(data).iter("testcase"):
        ids.append(f"{case.get('classname')}.{case.get('name')}")
        bad += len(case.findall("failure")) + len(case.findall("error"))
    return ids, bad


def unit_part_problems(name, part, select, read):
    """Why a unit part's junit (at its sha256) does not hold exactly the recomputed selection, cleanly."""
    junit, selection = part.get("junit") or {}, part.get("selection") or {}
    try:
        data = read(junit["path"])
    except (OSError, KeyError) as error:
        return [f"part {name}: junit missing: {error!r}"]
    if hashlib.sha256(data).hexdigest() != junit.get("sha256"):
        return [f"part {name}: junit {junit['path']} is not at its recorded sha256"]
    try:
        ids, bad = junit_ids(data)
    except ET.ParseError as error:
        return [f"part {name}: junit unreadable: {error!r}"]
    try:
        expected = select(selection["kind"], base=selection.get("base"))
    except Exception as error:
        return [f"part {name}: selection cannot be recomputed at the judged commit: {error!r}"]
    problems = []
    if not expected:
        problems.append(f"part {name}: the recomputed selection is empty")
    missing, extra = sorted(set(expected) - set(ids)), sorted(set(ids) - set(expected))
    if missing or extra:
        problems.append(f"part {name}: junit ids differ from the selection: missing {missing[:5]}, extra {extra[:5]}")
    if bad:
        problems.append(f"part {name}: {bad} failure(s) or error(s) in the junit")
    return problems


def control_problems(control, case_id, precision, read):
    """Why a feature-off negative control does not show that its case's gates detect the missing feature."""
    try:
        data = read(control["record"])
    except (OSError, KeyError) as error:
        return [f"record missing: {error!r}"]
    if hashlib.sha256(data).hexdigest() != control.get("sha256"):
        return ["record not at its stated sha256"]
    try:
        record = json.loads(data)
    except ValueError:
        return ["record is not JSON"]
    problems = []
    if record.get("schema") != PR_CASE_SCHEMA or record.get("case") != case_id or record.get("precision") != precision:
        problems.append(f"record is not a {PR_CASE_SCHEMA} result of {case_id}/{precision}")
    if record.get("feature_off") is not True:
        problems.append("record was not run with the feature off")
    if not control.get("commit") or record.get("source_head") != control.get("commit"):
        problems.append("record commit differs from the stated commit")
    gates = record.get("gates") or {}
    listed = control.get("failed_gates") or []
    if not listed or any((gates.get(gate) or {}).get("passed") is not False for gate in listed):
        problems.append(f"listed gates {listed} did not all fail in the record")
    return problems


def judge_e2(result, head, quick_manifest, pr_manifest, negative_controls, *, asset_manifest_sha, select, read=_read):
    """E2 from a ``pr-local`` result dict and the expectations at ``head``: (fail, diagnostic). ``select(kind,
    base=...)`` recomputes a unit part's test ids at ``head``; ``asset_manifest_sha`` is the sha256 of the asset
    manifest committed at ``head`` (None when absent)."""
    fail, diagnostic = _head_fail(head), []
    if result.get("schema") != PR_LOCAL_SCHEMA or result.get("tier") != "pr-local":
        return [*fail, f"not a {PR_LOCAL_SCHEMA} result"], []
    source = result.get("source", {})
    start, end = source.get("start", {}), source.get("end", {})
    if start.get("status") or end.get("status") or "status" not in start or "status" not in end:
        fail.append("dirty or unrecorded checkout state")
    if start.get("head") != head or end.get("head") != head:
        fail.append(f"result binds {start.get('head')} -> {end.get('head')}, judged commit is {head}")
    worktree, newton_file = result.get("worktree"), result.get("newton_file")
    if not worktree or not newton_file or not Path(newton_file).is_relative_to(Path(worktree) / "newton"):
        fail.append(f"newton imported from {newton_file}, outside {worktree}")
    assets = result.get("assets", {})
    if (
        assets.get("verified") is not True
        or not asset_manifest_sha
        or assets.get("manifest_sha256") != asset_manifest_sha
    ):
        fail.append(f"retained assets not verified against {ASSET_MANIFEST} at the judged commit")
    cache = result.get("cache", {})
    stage = Path(worktree or "/").name.removeprefix("Monolithic-").lower()
    cache_root = Path(worktree or "/").parent.parent / "dev" / "monolithic" / "test" / "cache"
    for side in ("cpu", "cuda"):
        if cache.get(side) != str(cache_root / f"{stage}-{side}"):
            fail.append(f"{side} Warp cache {cache.get(side)} is not the stage cache {cache_root / f'{stage}-{side}'}")
    if quick_manifest is None:
        fail.append(f"{QUICK_MANIFEST} absent at the judged commit")
    if pr_manifest is None:
        fail.append(f"{PR_E2E_MANIFEST} absent at the judged commit")
    expected = {
        "quick": quick_expectations(quick_manifest) if quick_manifest else {},
        "pr-e2e": pr_e2e_expectations(pr_manifest) if pr_manifest else {},
    }
    for key, (_, inputs) in expected["pr-e2e"].items():
        if not inputs:
            fail.append(f"pr-e2e case {key} lists no input (recipe, gate or method file) in the manifest")
    parts = result.get("parts", {})
    for name in PR_PARTS:
        part = parts.get(name)
        if part is None:
            fail.append(f"part {name} missing")
            continue
        if part.get("conclusion") != "CLEAN":
            fail.append(f"part {name}: {part.get('conclusion')}")
        if not part.get("complete"):
            fail.append(f"part {name} incomplete: {part.get('incomplete')}")
        if name in UNIT_PARTS:
            fail += unit_part_problems(name, part, select, read)
        if name in PART_GRAPH and part.get("graph") != PART_GRAPH[name]:
            fail.append(f"part {name} graph mode {part.get('graph')}, expected {PART_GRAPH[name]}")
        if name in expected:
            cases = part.get("cases") or {}
            missing, extra = sorted(set(expected[name]) - set(cases)), sorted(set(cases) - set(expected[name]))
            if missing:
                fail.append(f"{name} cases missing: {missing}")
            if extra:
                fail.append(f"{name} cases not in the manifest: {extra}")
            for key in sorted(set(expected[name]) & set(cases)):
                steps, inputs = expected[name][key]
                case = cases[key]
                if case.get("steps") != steps:
                    fail.append(f"{name} {key}: {case.get('steps')} of {steps} steps")
                for path, digest in sorted(inputs.items()):
                    if case.get("inputs", {}).get(path) != digest:
                        fail.append(f"{name} {key}: input {path} missing or not at the manifest sha256")
        if not isinstance(part.get("compiled"), int):
            fail.append(f"part {name} lacks its build count")
        elif part["compiled"]:
            diagnostic.append(f"part {name} compiled {part['compiled']} module(s): not a warm-cache wall clock")
    controls = (negative_controls or {}).get("cases", {})
    for key in sorted(expected["pr-e2e"]):
        case_id, precision = key.split("/")
        control = controls.get(case_id)
        if control is None:
            fail.append(f"pr-e2e {case_id}: no feature-off negative control")
            continue
        fail += [f"pr-e2e {case_id}: negative control {p}" for p in control_problems(control, case_id, precision, read)]
    if result.get("conclusion") != "CLEAN":
        fail.append(f"overall conclusion {result.get('conclusion')}")
    gpu = result.get("gpu", {})
    if gpu.get("exclusive") is not True:
        diagnostic.append(f"GPU shared with {gpu.get('other_processes')}: wall clock not usable")
    wall = result.get("wall_s")
    if wall is None:
        fail.append("wall clock not recorded")
    elif wall > E2_BUDGET_S:
        (diagnostic if diagnostic else fail).append(f"wall clock {wall:.0f} s over {E2_BUDGET_S:.0f} s")
    return fail, diagnostic


# --------------------------------------------------------------------------- E3


def _trace_tool():
    from scripts.monolithic_reference import tet_bitwise_trace  # noqa: PLC0415

    return tet_bitwise_trace


def window_steps(manifest):
    """{quick window key scene/cuda:0/precision: steps} from the quick manifest (the trace tool's case choice)."""
    steps = {}
    for scene, case_id in QUICK_WINDOWS.items():
        for precision in ("fp64", "fp32"):
            suffix = "-fp32" if precision == "fp32" else ""
            case = next(
                (c for c in manifest["cases"] if c["id"] in (case_id + suffix, case_id) and precision in c["gates"]),
                None,
            )
            steps[f"{scene}/cuda:0/{precision}"] = None if case is None else case["steps"]
    return steps


def committed_mismatches(report, show=committed):
    """Traced inputs and scene-builder modules whose recorded sha256 is not that of their bytes at the traced HEAD:
    a file under the traced checkout is read at ``checkout_head``, one under the tool's checkout at ``tool_head``."""
    identity = report["identity"]
    roots = {
        Path(identity["checkout"]): identity["checkout_head"],
        Path(identity["tool"]).parents[2]: identity["tool_head"],
    }
    bad = []
    for name, entry in [*identity["input_sha256"].items(), *identity["scene_modules"].items()]:
        path = Path(entry.get("path") or "/")
        root = next((r for r in roots if path.is_relative_to(r)), None)
        data = None if root is None else show(roots[root], path.relative_to(root).as_posix())
        if data is None or hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            bad.append(name)
    return sorted(bad)


def judge_e3(reference, judged, perturbed, head, manifest, trace_tool=None, show=committed):
    """E3 from three ``tet_bitwise_trace`` reports: (fail, diagnostic, details)."""
    tool = trace_tool or _trace_tool()
    fail = _head_fail(head)
    current = tool.tool_sha256()
    for name, report in (("reference", reference), ("judged", judged), ("perturbed", perturbed)):
        if report["identity"].get("tool_sha256") != current:
            fail.append(f"{name} trace written by another trace tool")
        if report.get("identity_drift") != {}:
            fail.append(f"{name} trace identity drifted or was not checked: {report.get('identity_drift')}")
        if not tool.newton_clean(report):
            fail.append(f"{name} trace of a dirty newton/ tree")
        uncommitted = committed_mismatches(report, show)
        if uncommitted:
            fail.append(f"{name} trace read inputs or modules not as committed at its HEAD: {uncommitted}")
    if reference["identity"]["checkout_head"] != REFERENCE_SHA:
        fail.append(f"reference trace is of {reference['identity']['checkout_head']}, expected {REFERENCE_SHA}")
    if judged["identity"]["checkout_head"] != head:
        fail.append(f"judged trace is of {judged['identity']['checkout_head']}, expected {head}")
    if not tool.assets_equal(reference, judged):
        fail.append("retained asset manifests differ")
    if tool.inputs_differ(reference, judged):
        fail.append(f"trace inputs differ: {tool.inputs_differ(reference, judged)}")
    if tool.modules_differ(reference, judged):
        fail.append(f"scene-builder modules differ: {tool.modules_differ(reference, judged)}")
    scenes = tool.compare(reference, judged)
    if manifest is None:
        fail.append(f"{QUICK_MANIFEST} absent at the judged commit")
        expected = {}
    else:
        expected = window_steps(manifest)
    for key, steps in sorted(expected.items()):
        entry = scenes.get(key, {})
        if entry.get("verdict") != "IDENTICAL":
            fail.append(f"{key}: {entry.get('verdict')}")
        elif steps is None or entry.get("steps") != steps:
            fail.append(f"{key}: {entry.get('steps')} traced steps, the quick window has {steps}")
    cpu = {key: scenes.get(key, {}).get("verdict") for key in CPU_CONFIGURATIONS}
    for key, verdict in cpu.items():
        if verdict != "IDENTICAL":
            fail.append(f"CPU diagnostic configuration {key}: {verdict}")
    for key, entry in sorted(scenes.items()):
        if (
            key not in expected
            and key not in cpu
            and entry["verdict"] not in ("IDENTICAL", "NOT_APPLICABLE", "NOT_RUN")
        ):
            fail.append(f"traced configuration {key}: {entry['verdict']}")
    marker = perturbed.get("perturb") or {}
    if perturbed["identity"]["checkout_head"] != REFERENCE_SHA:
        fail.append("negative control is not a perturbed trace of the reference commit")
    if tool.inputs_differ(reference, perturbed) or tool.modules_differ(reference, perturbed):
        fail.append("negative control traced other inputs or scene-builder modules than the reference")
    if not tool.assets_equal(reference, perturbed):
        fail.append("negative control used other retained assets than the reference")
    if not marker.get("applied") or marker.get("key") not in expected or not marker.get("step", 0) > 1:
        fail.append(f"negative control perturbation not applied on a quick window after step 1: {marker}")
    else:
        found = tool.compare(reference, perturbed).get(marker["key"], {})
        if found.get("verdict") != "DIFFERENT" or found.get("first_step") != marker["step"]:
            fail.append(f"negative control: {marker['key']} {found}, expected DIFFERENT first at step {marker['step']}")
    details = {
        "cpu_configurations": cpu,
        "quick_windows": {key: scenes.get(key, {}).get("verdict") for key in expected},
        "trace_tool_sha256": current,
    }
    return fail, [], details


# --------------------------------------------------------------------------- E4


def known_set(record, precision=None):
    return {
        item["id"]
        for item in record.get("items", [])
        if item.get("classification") == "KNOWN_FAIL" and (precision is None or f"::{precision}::" in item["id"])
    }


def reference_problems(paths):
    """Refusals for E4 reference records that are not the pinned trunk records."""
    return [
        f"reference {name} record {path} is not run {REFERENCE_RECORDS[name]['run_id']} (sha256 differs)"
        for name, path in paths.items()
        if sha256(path) != REFERENCE_RECORDS[name]["sha256"]
    ]


def judge_e4(suite, nightly, reference_suite, reference_stage, approved, head, ci_sha, reference_refusals):
    """E4 from the suite and nightly records of one manual nightly: (fail, diagnostic, details). ``approved`` is the
    user's file or None: ``items`` (added KNOWN_FAIL ids), ``planned_added`` and ``planned_removed`` (plan changes
    against the reference, e.g. feature E2E jobs and retired tests), ``approved_by``, ``date`` and ``source``."""
    fail = _head_fail(head) + list(reference_refusals)
    if not ci_sha or not FULL_SHA.match(ci_sha):
        fail.append(f"--ci-sha must be a full 40-hex SHA, got {ci_sha!r}")
    if approved is not None and (
        approved.get("approved_by") != "user" or not approved.get("date") or not approved.get("source")
    ):
        fail.append("approval file lacks approved_by=user, a date or the source document")
    approved = approved or {}
    added = set(approved.get("items", []))
    removed = set(approved.get("planned_removed", []))
    reference_plans = {
        "suite": set(reference_suite.get("planned") or []),
        "nightly": {i for i in reference_stage.get("planned") or [] if "::fp32::" in i},
    }
    reference_known = {"suite": known_set(reference_suite), "nightly": known_set(reference_stage, "fp32")}
    details = {"needs_user_disposition": [], "known_fail": {}, "ci_sha": ci_sha}
    for name, record, tier in (("suite", suite, "suite"), ("nightly", nightly, "nightly")):
        identity = record.get("identity", {})
        if record.get("tier") != tier or identity.get("tier") != tier:
            fail.append(f"{name} record tier {record.get('tier')}, expected {tier}")
        if record.get("state") != "COMPLETE":
            fail.append(f"{name} record {record.get('state')}")
        if identity.get("source_sha") != head:
            fail.append(f"{name} source {identity.get('source_sha')}, expected {head}")
        if identity.get("ci_sha") != ci_sha:
            fail.append(f"{name} CI commit {identity.get('ci_sha')}, expected {ci_sha}")
        if record.get("verdict") not in ACCEPTABLE:
            fail.append(f"{name} verdict {record.get('verdict')}")
        planned = record.get("planned") or []
        if not planned:
            fail.append(f"{name} record lists no planned item")
        with_result = {i["id"] for i in record.get("items", []) if i.get("outcome") not in (None, "NOT_RUN")}
        if set(planned) - with_result:
            fail.append(f"{name}: {len(set(planned) - with_result)} planned item(s) without a result")
        if record.get("run_errors"):
            fail.append(f"{name}: run errors {record['run_errors']}")
        if (record.get("options") or {}).get("skip"):
            fail.append(f"{name}: run skipped {record['options']['skip']}")
        in_scope = {i for i in approved.get("planned_added", []) if i.startswith("stage::") == (name == "nightly")}
        lacking = ((reference_plans[name] - removed) | in_scope) - set(planned)
        if lacking:
            fail.append(f"{name} plan lacks {len(lacking)} reference or approved item(s): {sorted(lacking)[:5]}")
        got = known_set(record)
        want = reference_known[name] | {i for i in added if i.startswith("stage::") == (name == "nightly")}
        details["known_fail"][name] = sorted(got)
        if got != want:
            fail.append(f"{name} KNOWN_FAIL set differs: new {sorted(got - want)}, absent {sorted(want - got)}")
        details["needs_user_disposition"] += [
            i["id"] for i in record.get("items", []) if i.get("classification") == "PASS_AFTER_RETRY"
        ]
    if (nightly.get("options") or {}).get("precisions") != ["fp32"]:
        fail.append(f"nightly stage precisions {(nightly.get('options') or {}).get('precisions')}, expected ['fp32']")
    return fail, [], details


# --------------------------------------------------------------------------- CLI


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e2 = sub.add_parser("e2")
    e2.add_argument("--result", type=Path, required=True)
    e2.add_argument("--negative-controls", type=Path, required=True)
    e3 = sub.add_parser("e3")
    e3.add_argument("--reference-trace", type=Path, required=True)
    e3.add_argument("--judged-trace", type=Path, required=True)
    e3.add_argument("--perturbed-trace", type=Path, required=True)
    e4 = sub.add_parser("e4")
    e4.add_argument("--suite", type=Path, required=True)
    e4.add_argument("--nightly", type=Path, required=True)
    e4.add_argument("--reference-suite", type=Path, required=True)
    e4.add_argument("--reference-stage", type=Path, required=True)
    e4.add_argument("--approved", type=Path, help="the user's approval file (KNOWN_FAIL additions, plan changes)")
    e4.add_argument("--ci-sha", required=True)
    for p in (e2, e3, e4):
        p.add_argument("--head", required=True)
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    def load(path):
        return json.loads(Path(path).read_text())

    def manifest(path):
        data = committed(args.head, path)
        return None if data is None else json.loads(data)

    def select(kind, *, base):
        tiers = importlib.import_module("scripts.monolithic_reference.test_tiers")
        return tiers.selection(kind, base=base, head=args.head)

    def existing(paths):
        return [Path(p) for p in paths if p and Path(p).is_file()]

    details, inputs = {}, existing(v for k, v in vars(args).items() if isinstance(v, Path) and k != "output")
    try:
        if args.command == "e2":
            result, controls = load(args.result), load(args.negative_controls)
            inputs += existing(c.get("record") for c in controls.get("cases", {}).values())
            inputs += existing((p.get("junit") or {}).get("path") for p in result.get("parts", {}).values())
            assets = committed(args.head, ASSET_MANIFEST)
            fail, diagnostic = judge_e2(
                result,
                args.head,
                manifest(QUICK_MANIFEST),
                manifest(PR_E2E_MANIFEST),
                controls,
                asset_manifest_sha=None if assets is None else hashlib.sha256(assets).hexdigest(),
                select=select,
            )
        elif args.command == "e3":
            fail, diagnostic, details = judge_e3(
                load(args.reference_trace),
                load(args.judged_trace),
                load(args.perturbed_trace),
                args.head,
                manifest(QUICK_MANIFEST),
            )
        else:
            refusals = reference_problems({"suite": args.reference_suite, "stage": args.reference_stage})
            fail, diagnostic, details = judge_e4(
                load(args.suite),
                load(args.nightly),
                load(args.reference_suite),
                load(args.reference_stage),
                load(args.approved) if args.approved else None,
                args.head,
                args.ci_sha,
                refusals,
            )
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        fail, diagnostic = [f"record field missing or malformed: {error!r}"], []
    import warp as wp  # noqa: PLC0415

    import newton  # noqa: PLC0415

    verdict = {
        "e2e": args.command.upper(),
        "conclusion": _conclusion(fail, diagnostic),
        "fail": fail,
        "diagnostic": diagnostic,
        "head": args.head,
        **details,
        "inputs": {str(p): sha256(p) for p in inputs},
        "tool": str(TOOL),
        "tool_sha256": sha256(TOOL),
        "newton_file": newton.__file__,
        "warp_version": wp.config.version,
    }
    args.output.write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"{verdict['e2e']} {verdict['conclusion']}: " + "; ".join(fail + diagnostic))
    return 0 if verdict["conclusion"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
