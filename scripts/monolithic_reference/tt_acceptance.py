# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verdicts of stage TT E2E tests E2 (pr tier), E3 (bitwise quick windows) and E4 (daily) from their records.

    python -m scripts.monolithic_reference.tt_acceptance e2 --result <run dir>/result.json --head <SHA> \\
        --negative-controls <json> --output <verdict.json>
    python -m scripts.monolithic_reference.tt_acceptance e3 --reference-trace <a.json> --judged-trace <b.json> \\
        --perturbed-trace <p.json> --head <SHA> --output <verdict.json>
    python -m scripts.monolithic_reference.tt_acceptance e4 --suite <result.json> --nightly <result.json> \\
        --reference-suite <result.json> --reference-stage <result.json> --ci-sha <SHA> --head <SHA> \\
        [--approved <workspace>/dev/monolithic/TT/e4_approvals_frozen_v1.json] --output <verdict.json>

The records are written by our own runners; the verdicts guard against a runner or a
configuration that is wrong (a dropped case, a skipped test, another limit, a truncated
plan, a duplicated id), not against a forged record.

Each verdict is PASS, FAIL or DIAGNOSTIC with its reasons, the judged commit (a full SHA,
compared exactly), this tool's path and sha256 and whether it equals the tool committed at
the judged commit (if not, or if the judging checkout is not clean at the judged commit,
the verdict is at best DIAGNOSTIC), the sha256 of every file it read (records, and the manifests read at the
judged commit), and the ``newton`` import and Warp version of the judging process. A
missing record field, part, case, gate, configuration, step, count or job is FAIL, never a
pass by omission; a duplicated test or item id is FAIL; a test that was skipped is not
coverage. Expectations are read from the judged commit itself (``git show <head>:<path>``
in this checkout), never from the record being judged. Formats:
``dev/monolithic/TT/interfaces.md``.

E2 reads the ``pr-local`` result of ``ci.py pr`` (schema ``PR_LOCAL_SCHEMA``). The four parts
(CPU unit, affected CUDA unit, quick, pr-e2e) must each be complete, CLEAN and carry their
build count; the run must bind the judged commit, a clean unchanged checkout whose
``newton`` import is inside it, the retained asset manifest committed at the judged commit
and the stage's own Warp caches (``dev/monolithic/test/cache/<stage>-cpu|cuda``). Each unit
part's junit must be a regular file in the run directory (after resolving), at its recorded
sha256, and hold exactly the selection that ``scripts.monolithic_reference.test_tiers.
selection`` computes at the judged commit (from a clean checkout at that commit) for the
part's fixed kind and the base this judge computes (the merge base with the trunk), with no
duplicate id, no failure or error and no skip the selection does not expect. The quick and
pr-e2e cases are those of ``quick_cases_v1.json`` and ``pr_e2e_cases_frozen_v1.json`` at the
judged commit (neither empty), case by case and precision by precision, each with the
manifest's steps, every manifest input at its sha256, and every gate's value passing the
manifest limit (recomputed here; the record's limit must be the manifest's). Both run in the
``production`` graph mode. Every pr-e2e case needs a feature-off negative control: a
``pr-e2e-case/1`` record (at its stated sha256, keyed by case and precision) of that case,
precision, steps and inputs with the feature off, run to completion from a clean checkout of
an ancestor of the judged commit, in which each listed gate of that case fails its manifest
limit (recomputed here). The quick part also carries the five stage jobs ``ci.py quick`` runs
(``QUICK_STAGE_JOBS``), each exited 0 with its own PASS status file in the run directory. The wall clock must be finite, non-negative and at
most ``E2_BUDGET_S``; a part that compiled modules or a GPU shared with another process makes
it DIAGNOSTIC.

E3 compares the traces itself with ``tet_bitwise_trace``: the reference trace of trunk
``REFERENCE_SHA`` and the trace of the judged commit, both written by the current trace
tool, with equal assets (or the manifest pair pinned in ``E3_ASSET_ALLOWANCES``) and inputs, no
scene-builder module difference other than one pinned in ``E3_MODULE_ALLOWANCES`` (both sides' bytes pinned), clean ``newton/`` trees and no identity drift; every traced input and scene-builder module
must equal its bytes committed at the traced side's HEAD. Every quick window must be
IDENTICAL in FP64 and FP32 for its full length in ``quick_cases_v1.json``; the CPU
diagnostic configurations ``CPU_CONFIGURATIONS`` must be IDENTICAL, and a difference in any
other traced configuration blocks too (PRD 2.4). The negative control is a ``--perturb``
trace of the reference on a quick window after its first step, with the reference's inputs,
modules and assets: its perturbation must be applied, and its comparison with the
reference must differ first at the perturbed step.

E4 reads the two records one manual nightly writes for one SHA (``suite`` and ``nightly``):
both COMPLETE, bound to the judged commit and to the given CI commit, no worse than
KNOWN_ONLY, every planned item with a result and none NOT_RUN, nothing skipped by option,
no duplicated item id, the nightly an FP32 stage set. Every item has a role; a diagnostic item is allowed only where
the reference has one or the approval file lists it, never under a required job. Every gate
item must be classified PASS, PASS_AFTER_RETRY, KNOWN_FAIL or (where allowed) SKIPPED, with
the outcome ``ci_results`` writes for that classification, whatever the record's overall
verdict says. Against the trunk records pinned by sha256 in ``REFERENCE_RECORDS`` (the
suite; the stage record's FP32 items): every reference job is planned, and every reference
gate item is present as a gate with an outcome at least as good (a reference PASS may not
become SKIPPED, FAIL or diagnostic); a new gate item may be SKIPPED only if approved; the
KNOWN_FAIL sets are equal. Every daily job of the feature registry committed at the judged
commit (not empty, no feature or job twice, a daily job for every feature unless exempted)
is a gate that passed and read its gate and method files at their committed sha256; so is
every approved added item. Plan, skip, diagnostic, exemption and KNOWN_FAIL changes come
only from the user's frozen approval file (``<workspace>/dev/monolithic/TT/
e4_approvals_frozen_v<N>.json``, a regular file that the workspace guard hook asks before
writing); the verdict lists every one of them.
"""

import argparse
import hashlib
import importlib
import json
import math
import operator
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TOOL = Path(__file__).resolve()
ROOT = TOOL.parents[2]
TOOL_PATH = "scripts/monolithic_reference/tt_acceptance.py"
REFERENCE_SHA = "765ac1e11869895bbc6edffdb6605846aaac964e"
EXPECTED_SKIPS = "newton/tests/monolithic_expected_skips.json"  # runtime skips a registered unit id may have (E4)
TRUNK_BRANCH = "SamiulJ/monolithic-refactor"
# The pr tier keeps the transitive CUDA selection since the trunk merge base, which a stage touching solver modules
# makes nearly the whole CUDA unit set (29 min at TT-3); user decision 2026-12-07: 60 min, full coverage.
E2_BUDGET_S = 3600.0
# Gates a solver struggle alone can fail: a negative control must fail a gate of the feature itself.
CONTROL_NOT_EVIDENCE = ("complete", "hard_failures", "stopped_steps")
PR_LOCAL_SCHEMA = "pr-local/1"
PR_CASE_SCHEMA = "pr-e2e-case/1"
PR_PARTS = ("cpu-unit", "cuda-unit", "quick", "pr-e2e")
# Selection kind of each unit part, fixed by the judge (never read from the record).
UNIT_KINDS = {"cpu-unit": "cpu-unit", "cuda-unit": "cuda-affected"}
PART_GRAPH = {"quick": "production", "pr-e2e": "production"}
PART_DEVICE = {"cpu-unit": "cpu", "cuda-unit": "cuda:0", "quick": "cuda:0", "pr-e2e": "cuda:0"}
# Stage jobs that `ci.py quick` runs beside the snapshot windows (CI quick.py QUICK_STAGE_JOBS; remote-tree is FP64
# only in stage.py), kept unchanged in the pr tier (PRD 4).
QUICK_STAGE_JOBS = (
    "tet/cantilever-2/fp64",
    "tet/cantilever-2/fp32",
    "tet/cantilever-4/fp64",
    "tet/cantilever-4/fp32",
    "remote-tree/fp64",
)
# Fields each job's status file must carry (tet receipts: run_tet_benchmark; remote tree: run_dexterous_tasks
# summary, FP64 only, no precision field).
STAGE_JOB_FIELDS = {
    "tet/cantilever-2": {"kind": "cantilever", "cells": [20, 2, 2]},
    "tet/cantilever-4": {"kind": "cantilever", "cells": [40, 4, 4]},
    "remote-tree": {"task": "turn-knob", "complete": True},
}
QUICK_MANIFEST = "scripts/monolithic_reference/fixtures/quick_cases_v1.json"
PR_E2E_MANIFEST = "scripts/monolithic_reference/fixtures/pr_e2e_cases_frozen_v1.json"
FEATURE_REGISTRY = "scripts/monolithic_reference/fixtures/feature_guards.json"
ASSET_MANIFEST = "asset/monolithic/files.sha256"
APPROVAL_FILE = re.compile(r"^e4_approvals_frozen_v\d+\.json$")
# Gates the quick runner reports (quick_gates.evaluate) -> (manifest limit key, comparison of value to limit).
QUICK_GATES = {
    "hard_failures": ("hard_failures_max", "le"),
    "stopped_steps": ("stopped_max", "le"),
    "penetration": ("penetration_max_m", "le"),
    "det_f": ("det_f_min", "gt"),
}
COMPARE = {"le": operator.le, "lt": operator.lt, "ge": operator.ge, "gt": operator.gt, "eq": operator.eq}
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
PASSED = ("PASS", "PASS_AFTER_RETRY")
# Outcomes a CI gate item may have for each classification, as ci_results.classify writes them: a retried item's
# outcome is PASS_AFTER_RETRY and so is its classification; KNOWN_FAIL comes from any failed outcome.
OUTCOMES = {
    "PASS": ("PASS",),
    "PASS_AFTER_RETRY": ("PASS_AFTER_RETRY",),
    "KNOWN_FAIL": ("FAIL", "ERROR", "TIMEOUT"),
    "SKIPPED": ("SKIPPED",),
}
# Trunk records whose plans, gate items and KNOWN_FAIL sets are the E4 reference (P9e acceptance of 0b0a5a16;
# DOC_ONLY to 765ac1e1).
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


def _root(root):
    return ROOT if root is None else root


def _git(*command, root=None):
    done = subprocess.run(["git", "-C", str(_root(root)), *command], capture_output=True, check=False)
    return done.stdout if done.returncode == 0 else None


def committed(head, path, root=None):
    """The bytes of ``path`` at commit ``head`` of the checkout (default: this tool's), or None when absent there."""
    return _git("show", f"{head}:{path}", root=root)


def is_ancestor(commit, head, root=None):
    """Whether ``commit`` is ``head`` or one of its ancestors in the checkout."""
    done = subprocess.run(
        ["git", "-C", str(_root(root)), "merge-base", "--is-ancestor", commit, head], capture_output=True, check=False
    )
    return done.returncode == 0


def checkout_identity(root=None):
    """HEAD and ``git status`` of the checkout."""
    head = _git("rev-parse", "HEAD", root=root)
    status = _git("status", "--porcelain", root=root)
    return {"head": head.decode().strip() if head else None, "status": status.decode().splitlines() if status else []}


def _conclusion(fail, diagnostic):
    return "FAIL" if fail else "DIAGNOSTIC" if diagnostic else "PASS"


def _head_fail(head):
    return [] if head and FULL_SHA.match(head) else [f"--head must be a full 40-hex SHA, got {head!r}"]


def _read(path):
    if Path(path).is_symlink() or not Path(path).is_file():
        raise OSError(f"{path} is not a regular file")
    return Path(path).read_bytes()


def _count(value):
    """A non-negative integer count (a bool is not a count)."""
    return type(value) is int and value >= 0


def _number(value):
    """A finite real number (a bool is not a number)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _duplicates(ids):
    seen, duplicated = set(), set()
    for key in ids:
        (duplicated if key in seen else seen).add(key)
    return sorted(duplicated)


# --------------------------------------------------------------------------- E2


def quick_expectations(manifest):
    """{case/precision: (steps, {snapshot path: sha256}, {gate: (limit, comparison)})} of the quick manifest. The
    gates are those ``quick_gates.evaluate`` reports; ``grasp`` keeps the manifest's grasp limits."""
    expected = {}
    for case in manifest["cases"]:
        for precision, limits in case["gates"].items():
            gates = {"complete": (case["steps"], "eq")}
            gates.update({name: (limits[key], op) for name, (key, op) in QUICK_GATES.items()})
            if "grasp" in limits:
                gates["grasp"] = (limits["grasp"], "grasp")
            snapshot = case["snapshot"]
            expected[f"{case['id']}/{precision}"] = (case["steps"], {snapshot["path"]: snapshot["sha256"]}, gates)
    return expected


def pr_e2e_expectations(manifest):
    """{case/precision: (steps, {input path: sha256}, {gate: (limit, comparison)})}; every case also requires the
    ``complete`` gate (value = steps), as quick does; missing inputs map to an empty dict."""
    return {
        f"{case['id']}/{case['precision']}": (
            case["steps"],
            dict(case.get("inputs", {})),
            {
                "complete": (case["steps"], "eq"),
                **{name: (gate["limit"], gate["op"]) for name, gate in (case.get("gates") or {}).items()},
            },
        )
        for case in manifest["cases"]
    }


def manifest_keys(manifest, quick):
    """Case/precision keys of a manifest in file order (duplicates kept, so they can be refused)."""
    if quick:
        return [f"{case['id']}/{precision}" for case in manifest["cases"] for precision in case["gates"]]
    return [f"{case['id']}/{case['precision']}" for case in manifest["cases"]]


def gate_problems(label, reported, expected):
    """Why the reported gates of one case do not pass the manifest limits (each recomputed here)."""
    problems = []
    for name, (limit, op) in sorted(expected.items()):
        gate = reported.get(name) or {}
        value = gate.get("value")
        if op == "grasp":
            # quick_gates: limit = ground_weight_fraction_max * weight of the held object.
            weight = gate.get("weight")
            ok = (
                _number(value)
                and _number(weight)
                and weight > 0
                and gate.get("limit") == limit["ground_weight_fraction_max"] * weight
                and value <= gate["limit"]
            )
        else:
            ok = _number(value) and gate.get("limit") == limit and op in COMPARE and COMPARE[op](value, limit)
        if not ok or gate.get("passed") is not True:
            problems.append(f"{label}: gate {name} {value} against {gate.get('limit')} does not pass {op} {limit}")
    return problems


def junit_cases(data):
    """([test id ``Class.test``, ...], {test id: "pass" | "skipped" | "failed"}) of a junit file's bytes."""
    ids, found = [], {}
    for case in ET.fromstring(data).iter("testcase"):
        key = f"{case.get('classname')}.{case.get('name')}"
        ids.append(key)
        if case.findall("failure") or case.findall("error"):
            found[key] = "failed"
        elif case.findall("skipped"):
            found[key] = "skipped" if found.get(key) != "failed" else "failed"
        else:
            found.setdefault(key, "pass")
    return ids, found


def unit_part_problems(name, part, select, read, run_dir, base, notes):
    """Why a unit part's junit does not hold exactly the recomputed selection, run cleanly."""
    junit = part.get("junit") or {}
    try:
        path = Path(junit["path"])
        if run_dir is None or not path.resolve().is_relative_to(Path(run_dir).resolve()):
            return [f"part {name}: junit {path} is not in the run directory {run_dir}"]
        data = read(path)
    except (OSError, KeyError, TypeError) as error:
        return [f"part {name}: junit missing: {error!r}"]
    if hashlib.sha256(data).hexdigest() != junit.get("sha256"):
        return [f"part {name}: junit {path} is not at its recorded sha256"]
    try:
        ids, cases = junit_cases(data)
    except ET.ParseError as error:
        return [f"part {name}: junit unreadable: {error!r}"]
    try:
        selection = select(UNIT_KINDS[name], base=None if name == "cpu-unit" else base)
        expected, allowed_skips = list(selection["tests"]), set(selection.get("expected_skips", []))
    except Exception as error:
        return [f"part {name}: selection cannot be recomputed at the judged commit: {error!r}"]
    notes[name] = {"selected": len(expected), "expected_skips": sorted(allowed_skips)}
    problems = []
    if not expected:
        problems.append(f"part {name}: the recomputed selection is empty")
    for label, duplicated in (("junit", _duplicates(ids)), ("selection", _duplicates(expected))):
        if duplicated:
            problems.append(f"part {name}: duplicated test ids in the {label}: {duplicated[:5]}")
    missing, extra = sorted(set(expected) - set(cases)), sorted(set(cases) - set(expected))
    if missing or extra:
        problems.append(f"part {name}: junit ids differ from the selection: missing {missing[:5]}, extra {extra[:5]}")
    failed = sorted(k for k, v in cases.items() if v == "failed")
    if failed:
        problems.append(f"part {name}: {len(failed)} failure(s) or error(s) in the junit: {failed[:5]}")
    skipped = sorted(k for k, v in cases.items() if v == "skipped" and k not in allowed_skips)
    if skipped:
        problems.append(f"part {name}: {len(skipped)} unexpected skip(s): {skipped[:5]}")
    return problems


def control_problems(control, case_id, precision, expectation, read, ancestor, manifest_sha):
    """Why a feature-off negative control does not show that its case's gates detect the missing feature.

    ``manifest_sha`` is the sha256 of the pr-e2e manifest committed at the judged commit: the control must have run
    that content, on the part's device and graph mode, to a clean end with an unchanged checkout."""
    steps, inputs, gates = expectation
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
    if record.get("steps") != steps or record.get("inputs") != inputs:
        problems.append("record did not run the manifest case (steps or inputs differ)")
    commit = control.get("commit") or ""
    if not FULL_SHA.match(commit) or record.get("source_head") != commit or not ancestor(commit):
        problems.append(f"record commit {commit!r} is not the stated commit or not an ancestor of the judged commit")
    if record.get("checkout_status") != [] or not _inside(record.get("newton_file"), record.get("worktree")):
        problems.append("record is not from a clean checkout with its own newton import")
    if record.get("end") != {"source_head": record.get("source_head"), "checkout_status": []}:
        problems.append(f"record's checkout changed during the case or is unrecorded: end {record.get('end')}")
    if record.get("device") != PART_DEVICE["pr-e2e"] or record.get("graph") != PART_GRAPH["pr-e2e"]:
        problems.append(
            f"record ran on {record.get('device')} with graph {record.get('graph')}, not the pr-e2e part's "
            f"{PART_DEVICE['pr-e2e']} with {PART_GRAPH['pr-e2e']}"
        )
    if record.get("status") not in ("PASS", "FAIL"):
        problems.append(f"record status {record.get('status')!r}: the control did not run to a judged end")
    if not manifest_sha or record.get("manifest_sha256") != manifest_sha:
        problems.append("record ran another pr-e2e manifest content than the one committed at the judged commit")
    listed = control.get("failed_gates") or []
    record_gates = record.get("gates") or {}
    feature = set(gates) - set(CONTROL_NOT_EVIDENCE)
    if not listed or not set(listed) <= feature:
        problems.append(f"listed gates {listed} are not feature gates of the case {sorted(feature)}")
        return problems
    for gate in listed:
        limit, op = gates[gate]
        reported = record_gates.get(gate) or {}
        value = reported.get("value")
        failing = _number(value) and reported.get("limit") == limit and op in COMPARE and not COMPARE[op](value, limit)
        if not failing or reported.get("passed") is not False:
            problems.append(f"listed gate {gate} {value} against {reported.get('limit')} does not fail {op} {limit}")
    if (record_gates.get("complete") or {}).get("value") != steps:
        problems.append("the feature-off run did not complete its steps")
    return problems


def _inside(path, worktree):
    """Whether ``path`` lies in ``<worktree>/newton`` after removing ``..`` lexically (a record may come from another
    host, so links are not resolved here). A link on this host that could redirect the import is refused: the
    worktree path itself, ``<worktree>/newton``, or any directory or file below it on the way to ``path``."""
    if not path or not worktree:
        return False
    root = Path(os.path.normpath(worktree))
    package = root / "newton"
    target = Path(os.path.normpath(path))
    if not target.is_relative_to(package) or root.is_symlink():
        return False
    node = package
    for part in ("", *target.relative_to(package).parts):
        node = node / part if part else node
        if node.is_symlink():
            return False
    return True


def stage_job_problems(jobs, run_dir, read, worktree, head=None):
    """Why the quick stage jobs of a pr-local result are not exactly ``QUICK_STAGE_JOBS``, each exited 0 with its own
    PASS status file (``STAGE_JOB_FIELDS``, its precision, the judged checkout's newton) in the run directory at its
    recorded sha256; the remote tree's run ``manifest.json`` (beside its task folder) must name the judged commit,
    the job's precision and a newton import in the judged checkout."""
    jobs = jobs or {}
    problems = []
    missing, extra = sorted(set(QUICK_STAGE_JOBS) - set(jobs)), sorted(set(jobs) - set(QUICK_STAGE_JOBS))
    if missing or extra:
        problems.append(f"quick stage jobs differ: missing {missing}, extra {extra}")
    paths = [str(((jobs.get(k) or {}).get("status_file") or {}).get("path")) for k in jobs]
    if _duplicates(paths):
        problems.append(f"quick stage jobs share status files: {_duplicates(paths)}")
    for key in sorted(set(QUICK_STAGE_JOBS) & set(jobs)):
        job = jobs[key] or {}
        status = job.get("status_file") or {}
        name, precision = key.rsplit("/", 1)
        try:
            path = Path(status["path"])
            if run_dir is None or not path.resolve().is_relative_to(Path(run_dir).resolve()):
                raise OSError(f"{path} is not in the run directory {run_dir}")
            data = read(path)
            record = json.loads(data)
            ok = hashlib.sha256(data).hexdigest() == status.get("sha256") and record.get("status") == "PASS"
            fields = STAGE_JOB_FIELDS[name]
            own = all(record.get(field) == value for field, value in fields.items())
            if name.startswith("tet/"):
                own = own and record.get("precision") == precision
                own = own and _inside((record.get("environment") or {}).get("newton"), worktree)
            else:
                own = own and record.get("steps") == record.get("expected_steps") and _count(record.get("steps"))
                manifest = json.loads(read(path.parent.parent / "manifest.json"))
                own = (
                    own
                    and manifest.get("precision") == precision
                    and manifest.get("task") == "turn-knob"
                    and manifest.get("remote_tree") is True
                    and manifest.get("git_head") == head
                    and _inside(manifest.get("newton_import"), worktree)
                )
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
            problems.append(f"quick stage job {key}: status file unusable: {error!r}")
            continue
        if not ok or job.get("exit_code") != 0:
            problems.append(f"quick stage job {key}: exit {job.get('exit_code')}, status file not PASS at its sha256")
        elif not own:
            problems.append(f"quick stage job {key}: the status file is not this job's ({fields}, {precision})")
    return problems


def judge_e2(
    result,
    head,
    quick_manifest,
    pr_manifest,
    negative_controls,
    *,
    asset_manifest_sha,
    pr_manifest_sha,
    select,
    run_dir,
    base,
    read=_read,
    ancestor=None,
    notes=None,
):
    """E2 from a ``pr-local`` result dict and the expectations at ``head``: (fail, diagnostic).

    ``select(kind, base=...)`` recomputes a unit part's selection at ``head``; ``run_dir`` is the directory of the
    result file; ``base`` is the merge base the judge computed; ``asset_manifest_sha`` is the sha256 of the asset
    manifest committed at ``head`` (None when absent); ``pr_manifest_sha`` that of the pr-e2e manifest at ``head``, which
    every negative control must have run; ``ancestor(commit)`` tells whether ``commit`` is an ancestor of
    ``head``; ``notes`` (a dict) receives each unit part's selection size and expected skips."""
    ancestor = ancestor or (lambda commit: is_ancestor(commit, head))
    notes = {} if notes is None else notes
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
    if not _inside(newton_file, worktree):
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
    for path, manifest, quick in ((QUICK_MANIFEST, quick_manifest, True), (PR_E2E_MANIFEST, pr_manifest, False)):
        if manifest is None:
            fail.append(f"{path} absent at the judged commit")
        elif not manifest.get("cases"):
            fail.append(f"{path} lists no case")
        elif _duplicates(manifest_keys(manifest, quick)):
            fail.append(f"{path} lists cases twice: {_duplicates(manifest_keys(manifest, quick))}")
    for case in (pr_manifest or {}).get("cases", []):
        if not case.get("gates"):
            fail.append(f"pr-e2e case {case.get('id')}/{case.get('precision')} lists no gate in the manifest")
        elif "complete" in case["gates"]:
            fail.append(f"pr-e2e case {case.get('id')}/{case.get('precision')} redefines the complete gate")
    if not base or not FULL_SHA.match(base):
        fail.append(f"no merge base with the trunk for the affected CUDA selection: {base!r}")
    expected = {
        "quick": quick_expectations(quick_manifest) if quick_manifest else {},
        "pr-e2e": pr_e2e_expectations(pr_manifest) if pr_manifest else {},
    }
    for key, (_, inputs, _) in expected["pr-e2e"].items():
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
        if part.get("complete") is not True:
            fail.append(f"part {name} incomplete: {part.get('incomplete')}")
        if part.get("device") != PART_DEVICE[name]:
            fail.append(f"part {name} ran on {part.get('device')}, expected {PART_DEVICE[name]}")
        if name in UNIT_KINDS:
            fail += unit_part_problems(name, part, select, read, run_dir, base, notes)
        if name == "quick":
            fail += stage_job_problems(part.get("stage_jobs"), run_dir, read, worktree, head)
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
                steps, inputs, gates = expected[name][key]
                case = cases[key]
                if case.get("steps") != steps:
                    fail.append(f"{name} {key}: {case.get('steps')} of {steps} steps")
                for path, digest in sorted(inputs.items()):
                    if (case.get("inputs") or {}).get(path) != digest:
                        fail.append(f"{name} {key}: input {path} missing or not at the manifest sha256")
                fail += gate_problems(f"{name} {key}", case.get("gates") or {}, gates)
        if not _count(part.get("compiled")):
            fail.append(f"part {name} lacks its build count")
        elif part["compiled"]:
            diagnostic.append(f"part {name} compiled {part['compiled']} module(s): not a warm-cache wall clock")
    controls = (negative_controls or {}).get("cases", {})
    for key, expectation in sorted(expected["pr-e2e"].items()):
        case_id, precision = key.split("/")
        control = controls.get(key)
        if control is None:
            fail.append(f"pr-e2e {key}: no feature-off negative control")
            continue
        fail += [
            f"pr-e2e {key}: negative control {problem}"
            for problem in control_problems(control, case_id, precision, expectation, read, ancestor, pr_manifest_sha)
        ]
    if result.get("conclusion") != "CLEAN":
        fail.append(f"overall conclusion {result.get('conclusion')}")
    gpu = result.get("gpu", {})
    if gpu.get("exclusive") is not True:
        diagnostic.append(f"GPU shared with {gpu.get('other_processes')}: wall clock not usable")
    wall = result.get("wall_s")
    if not _number(wall) or wall < 0:
        fail.append(f"wall clock not recorded as a finite non-negative number: {wall!r}")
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


# Scene-builder module differences E3 accepts, each pinned to the sha256 of the reference's and the judged
# module's bytes. User decision 2026-12-05 (TT-1): quick_scenes.py's window control programs no longer close over
# the window, which held the window and its solver in a reference cycle until the next cyclic collection; no other
# line changed. Any other module difference, or this module with other bytes on either side, still fails.
E3_MODULE_ALLOWANCES = {
    "quick_scenes": (
        "269f1015b8158b6bb619b3d66c91b2b191d3d22dd4ba4b7050897665596c3ae3",
        "87ca658aba044b04e389de63cb5a8b3392f714b4bc68b36fd43e4947956b896f",
    ),
}


# Retained asset manifest differences E3 accepts: (reference manifest sha256, judged manifest sha256). User decision
# 2026-12-09 (TT stage pre-review): TT-5 (W 0b50d4a4) added the GraspIt hand, 77 files under
# data/external/graspit_human_hand and nothing else, which no quick window or traced configuration reads; the traced
# inputs must still be equal. Any other manifest pair still fails.
E3_ASSET_ALLOWANCES = {
    (
        "35ecb17f08fed8b7805fd99bf85444fa2ef598acebaf6befd92a8649ccd75643",
        "924d9311259e21df7b142e8786a05a6f5aa5e0d6412fdba55b3a117ce0eb0be0",
    ),
}


def module_differences(tool, reference, judged):
    """(refused, allowed): differing scene-builder modules, split by whether ``E3_MODULE_ALLOWANCES`` pins exactly
    the reference and judged bytes; ``allowed`` maps each to its [reference, judged] sha256."""
    refused, allowed = [], {}
    for name in tool.modules_differ(reference, judged):
        pair = tuple(
            (report["identity"]["scene_modules"].get(name) or {}).get("sha256") for report in (reference, judged)
        )
        if E3_MODULE_ALLOWANCES.get(name) == pair:
            allowed[name] = list(pair)
        else:
            refused.append(name)
    return refused, allowed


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
    allowed_assets = None
    if not tool.assets_equal(reference, judged):
        pair = tuple((report["identity"].get("assets") or {}).get("manifest_sha256") for report in (reference, judged))
        if pair in E3_ASSET_ALLOWANCES:
            allowed_assets = list(pair)
        else:
            fail.append("retained asset manifests differ")
    if tool.inputs_differ(reference, judged):
        fail.append(f"trace inputs differ: {tool.inputs_differ(reference, judged)}")
    refused, allowed = module_differences(tool, reference, judged)
    if refused:
        fail.append(f"scene-builder modules differ: {refused}")
    scenes = tool.compare(reference, judged)
    if manifest is None:
        fail.append(f"{QUICK_MANIFEST} absent at the judged commit")
        expected = {}
    else:
        if _duplicates(manifest_keys(manifest, True)):
            fail.append(f"{QUICK_MANIFEST} lists cases twice: {_duplicates(manifest_keys(manifest, True))}")
        for scene, case_id in QUICK_WINDOWS.items():
            for precision in ("fp64", "fp32"):
                suffix = "-fp32" if precision == "fp32" else ""
                candidates = [
                    c["id"]
                    for c in manifest["cases"]
                    if c["id"] in (case_id + suffix, case_id) and precision in c["gates"]
                ]
                if len(candidates) > 1:
                    fail.append(f"{scene} {precision}: several quick cases could be its window: {candidates}")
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
        "allowed_module_differences": allowed,
        "allowed_asset_difference": allowed_assets,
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


def approval_problems(path, workspace):
    """Refusals for an approval file other than a regular ``<workspace>/dev/monolithic/TT/e4_approvals_frozen_v<N>``."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        return [f"approval file {path} is not a regular file"]
    folder = (Path(workspace) / "dev" / "monolithic" / "TT").resolve()
    if path.resolve().parent != folder or not APPROVAL_FILE.match(path.name):
        return [f"approval file {path} is not {folder}/e4_approvals_frozen_v<N>.json"]
    return []


def _gate_items(record, precision=None):
    return {
        item["id"]: item
        for item in record.get("items", [])
        if item.get("role") == "gate" and (precision is None or f"::{precision}::" in item["id"])
    }


def asset_digest(manifest_text, asset):
    """sha256 of the asset manifest lines (``<sha256>  data/<path>``) of ``asset``, a path under asset/monolithic/data
    naming one file or a directory: the matching lines sorted, each ending in a newline. None when no line matches.
    The CI computes the same digest from the files it has under ``{assets}/<asset>`` when it runs a registered job,
    each line from the sha256 of that file's bytes (not copied from a manifest), so a missing, extra or changed file
    gives another digest."""
    lines = sorted(
        line
        for line in manifest_text.splitlines()
        if len(parts := line.split(None, 1)) == 2
        and (parts[1] == f"data/{asset}" or parts[1].startswith(f"data/{asset}/"))
    )
    return hashlib.sha256("".join(f"{line}\n" for line in lines).encode()).hexdigest() if lines else None


SKIP_KIND_DEVICES = {"cpu-unit": "cpu", "cpu-affected": "cpu", "cuda-affected": "cuda"}


def expected_skip_pairs(skip_list):
    """(device, test id) pairs the expected-skip list allows: a skip listed for a CPU kind excuses only the CPU job."""
    pairs = set()
    for entry in (skip_list or {}).get("skips", []):
        for kind in entry.get("kinds") or []:
            if kind in SKIP_KIND_DEVICES:
                pairs.add((SKIP_KIND_DEVICES[kind], entry["id"]))
    return frozenset(pairs)


def judge_e4(
    suite,
    nightly,
    reference_suite,
    reference_stage,
    approved,
    head,
    ci_sha,
    reference_refusals,
    registry,
    show_sha,
    asset_sha,
    expected_skips=frozenset(),
):
    """E4 from the suite and nightly records of one manual nightly: (fail, diagnostic, details).

    ``approved`` is the user's frozen approval file (or None): ``items`` (added KNOWN_FAIL ids), ``known_removed``
    (reference KNOWN_FAIL ids the user approves removing: a fixed failure that must now pass as a gate, or, when also
    in ``planned_removed``, be absent from the record; never also in ``items``), ``planned_added``,
    ``planned_removed``, ``skips_allowed``, ``diagnostic_allowed`` and ``daily_exempt`` (plan, gate-item, skip,
    role and registry changes against the reference), ``approved_by``, ``date`` and ``source``; its path is checked by the caller. ``registry`` is the feature registry
    committed at ``head`` (None when absent); ``show_sha(path)`` is the sha256 of ``path`` committed at ``head`` (None
    when absent) and ``asset_sha(asset)`` the ``asset_digest`` of an asset in the asset manifest committed at ``head``
    (None when it lists no file of it). Each registered daily job's nightly item must carry the registered ``command``
    and ``assets: {asset: digest}`` for exactly the registered assets, besides its ``inputs``. Each feature's registered
    unit ids must have run in the daily suite on their device and passed, or been skipped with the id in
    ``expected_skips`` ((device, id) pairs from the expected-skip list at ``head``; TT stage pre-review: a CUDA guard the CUDA job's filter
    missed, P9f-NAME-01, went unnoticed)."""
    fail = _head_fail(head) + list(reference_refusals)
    if not ci_sha or not FULL_SHA.match(ci_sha):
        fail.append(f"--ci-sha must be a full 40-hex SHA, got {ci_sha!r}")
    if approved is not None and (
        approved.get("approved_by") != "user" or not approved.get("date") or not approved.get("source")
    ):
        fail.append("approval file lacks approved_by=user, a date or the source document")
    approved = approved or {}
    added = set(approved.get("items", []))
    known_removed = set(approved.get("known_removed", []))
    removed = set(approved.get("planned_removed", []))
    skips_allowed = set(approved.get("skips_allowed", []))
    diagnostic_allowed = set(approved.get("diagnostic_allowed", []))
    daily_exempt = set(approved.get("daily_exempt", []))
    registry_jobs = {}
    if registry is None:
        fail.append(f"{FEATURE_REGISTRY} absent at the judged commit")
    else:
        features = registry.get("features", [])
        ids = [f.get("id") for f in features]
        jobs = [(f.get("daily") or {}).get("job") for f in features if isinstance(f.get("daily"), dict)]
        if _duplicates(ids) or _duplicates(jobs):
            fail.append(f"{FEATURE_REGISTRY} repeats features or daily jobs: {_duplicates(ids) + _duplicates(jobs)}")
        for feature in features:
            daily = feature.get("daily")
            if isinstance(daily, dict) and daily.get("job"):
                registry_jobs[daily["job"]] = {
                    "inputs": list(daily.get("inputs") or []),
                    "command": daily.get("command"),
                    "assets": list(daily.get("assets") or []),
                }
            elif feature.get("id") not in daily_exempt:
                fail.append(f"registry feature {feature.get('id')} has no daily job and no approved exemption")
        if not registry_jobs:
            fail.append(f"{FEATURE_REGISTRY} lists no daily job")
    required_pass = set(registry_jobs) | set(approved.get("planned_added", []))
    reference = {
        "suite": (set(reference_suite.get("planned") or []), _gate_items(reference_suite), known_set(reference_suite)),
        "nightly": (
            {i for i in reference_stage.get("planned") or [] if "::fp32::" in i},
            _gate_items(reference_stage, "fp32"),
            known_set(reference_stage, "fp32"),
        ),
    }
    details = {
        "needs_user_disposition": [],
        "known_fail": {},
        "ci_sha": ci_sha,
        "approved_changes": {
            k: sorted(approved.get(k, []))
            for k in (
                "items",
                "known_removed",
                "planned_added",
                "planned_removed",
                "skips_allowed",
                "diagnostic_allowed",
                "daily_exempt",
            )
        },
        "registry_jobs": sorted(registry_jobs),
        "new_skips": {},
    }
    for name, record, tier in (("suite", suite, "suite"), ("nightly", nightly, "nightly")):
        ref_plan, ref_gates, ref_known = reference[name]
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
        duplicated = _duplicates([i.get("id") for i in record.get("items", [])]) + _duplicates(planned)
        if duplicated:
            fail.append(f"{name}: duplicated item ids {duplicated[:5]}")
        items = {i["id"]: i for i in record.get("items", [])}
        with_result = {k for k, i in items.items() if i.get("outcome") not in (None, "NOT_RUN")}
        if set(planned) - with_result:
            fail.append(f"{name}: {len(set(planned) - with_result)} planned item(s) without a result")
        if record.get("run_errors"):
            fail.append(f"{name}: run errors {record['run_errors']}")
        if (record.get("options") or {}).get("skip"):
            fail.append(f"{name}: run skipped {record['options']['skip']}")
        in_scope = {i for i in required_pass if i.startswith("stage::") == (name == "nightly")}
        lacking = ((ref_plan - removed) | in_scope) - set(planned)
        if lacking:
            fail.append(
                f"{name} plan lacks {len(lacking)} reference, registry or approved item(s): {sorted(lacking)[:5]}"
            )
        bad = []
        new_skips = []
        ref_roles = {i["id"]: i.get("role") for i in (reference_suite if name == "suite" else reference_stage)["items"]}
        for key, item in sorted(items.items()):
            role = item.get("role")
            if role not in ("gate", "diagnostic"):
                bad.append(f"{key}: role {role}")
                continue
            under_required = any(key.startswith(job + "::") for job in in_scope)
            if role == "diagnostic":
                if under_required or (ref_roles.get(key) != "diagnostic" and key not in diagnostic_allowed):
                    bad.append(f"{key}: diagnostic without the reference or an approval")
                continue
            outcome, classification = item.get("outcome"), item.get("classification")
            if outcome in (None, "NOT_RUN"):
                bad.append(f"{key}: outcome {outcome}")
            elif outcome not in OUTCOMES.get(classification, (outcome,)):
                bad.append(f"{key}: outcome {outcome} with classification {classification}")
            elif classification == "SKIPPED":
                ref_item = ref_gates.get(key)
                if ref_item is None and key not in skips_allowed:
                    new_skips.append(key)
                elif ref_item is not None and ref_item.get("classification") != "SKIPPED" and key not in skips_allowed:
                    bad.append(f"{key}: {ref_item.get('classification')} -> SKIPPED")
            elif classification not in (*PASSED, "KNOWN_FAIL"):
                bad.append(f"{key}: classification {classification}")
        details["new_skips"][name] = new_skips
        if new_skips:
            fail.append(f"{name}: {len(new_skips)} new gate item(s) SKIPPED without approval: {new_skips[:5]}")
        for key in sorted(in_scope):
            item = items.get(key) or {}
            ok = item.get("role") == "gate" and (
                item.get("classification") in PASSED or (item.get("classification") == "KNOWN_FAIL" and key in added)
            )
            if not ok:
                bad.append(f"{key}: required job is {item.get('role')} {item.get('classification')}")
        for key, ref_item in sorted(ref_gates.items()):
            if key in removed:
                continue
            got = items.get(key)
            if got is None or got.get("role") != "gate":
                bad.append(f"{key}: {'absent' if got is None else 'role ' + str(got.get('role'))}")
                continue
            was, now = ref_item.get("classification"), got.get("classification")
            if was in PASSED and now not in PASSED and not (now == "KNOWN_FAIL" and key in added):
                if not (now == "SKIPPED" and key in skips_allowed):
                    bad.append(f"{key}: {was} -> {now}")
        for key in sorted(known_removed & ref_known):
            got = items.get(key)
            if key in removed:  # retired: the fixed item left the plan with its failure
                if got is not None or key in planned:
                    bad.append(f"{key}: known_removed and planned_removed but still in the record")
            elif got is None or got.get("role") != "gate" or got.get("classification") not in PASSED:
                state = "absent" if got is None else f"{got.get('role')} {got.get('classification')}"
                bad.append(f"{key}: known_removed (fixed) must pass as a gate, got {state}")
        if bad:
            fail.append(f"{name}: {len(bad)} gate item(s) missing, weaker or not passing: {sorted(set(bad))[:5]}")
        got_known = known_set(record)
        want = (ref_known - known_removed) | {i for i in added if i.startswith("stage::") == (name == "nightly")}
        details["known_fail"][name] = sorted(got_known)
        if got_known != want:
            fail.append(
                f"{name} KNOWN_FAIL set differs: new {sorted(got_known - want)}, absent {sorted(want - got_known)}"
            )
        details["needs_user_disposition"] += [
            k for k, i in items.items() if i.get("classification") == "PASS_AFTER_RETRY"
        ]
    if added & known_removed:
        fail.append(f"approval lists ids both as added and as removed KNOWN_FAIL: {sorted(added & known_removed)}")
    reference_known = set().union(*(reference[name][2] for name in ("suite", "nightly")))
    if known_removed - reference_known:
        fail.append(
            f"known_removed names items that are not reference KNOWN_FAIL: {sorted(known_removed - reference_known)}"
        )
    nightly_items = {i["id"]: i for i in nightly.get("items", [])}
    for job, entry in sorted(registry_jobs.items()):
        item = nightly_items.get(job) or {}
        read = item.get("inputs") or {}
        for path in entry["inputs"]:
            committed_sha = show_sha(path)
            if committed_sha is None or read.get(path) != committed_sha:
                fail.append(f"registry job {job}: {path} not read at its sha256 committed at the judged commit")
        if not entry["inputs"]:
            fail.append(f"registry job {job} lists no gate or method file")
        if not entry["command"]:
            fail.append(f"registry job {job} lists no command")
        elif item.get("command") != entry["command"]:
            fail.append(f"registry job {job}: ran {str(item.get('command'))[:300]}, not the registered command")
        used = item.get("assets")
        if not isinstance(used, dict):
            fail.append(f"registry job {job}: no assets object (an empty one when the job registers no asset)")
            used = {}
        if set(used) != set(entry["assets"]):
            fail.append(f"registry job {job}: used assets {sorted(used)}, registered {sorted(entry['assets'])}")
        for asset in entry["assets"]:
            digest = asset_sha(asset)
            if digest is None:
                fail.append(f"registry job {job}: asset {asset} has no file in {ASSET_MANIFEST} at the judged commit")
            elif asset in used and used[asset] != digest:
                fail.append(
                    f"registry job {job}: asset {asset} not used at its {ASSET_MANIFEST} digest at the judged commit"
                )
    suite_items = {}
    for item in suite.get("items", []):
        job, _, rest = item.get("id", "").partition("::")
        parts = rest.split(".")
        if job in ("cpu", "cuda"):
            # ``module.Class.method``; the method of an example test has a dot itself (``test_softbody.example_...``).
            for start in range(len(parts) - 1):
                suite_items.setdefault((job, ".".join(parts[start:])), []).append(item.get("classification"))
    for feature in (registry or {}).get("features", []):
        unit = feature.get("unit") if isinstance(feature.get("unit"), dict) else {}
        for device in ("cpu", "cuda"):
            for test_id in unit.get(device) or []:
                found = suite_items.get((device, test_id))
                if not found:
                    fail.append(f"registry unit id {test_id} ({device}) did not run in the daily suite")
                elif not set(found) & set(PASSED):
                    if set(found) == {"SKIPPED"}:
                        if (device, test_id) not in expected_skips:
                            fail.append(f"registry unit id {test_id} ({device}) was SKIPPED in the daily suite")
                    else:
                        fail.append(f"registry unit id {test_id} ({device}) is {sorted(found)} in the daily suite")
    if (nightly.get("options") or {}).get("precisions") != ["fp32"]:
        fail.append(f"nightly stage precisions {(nightly.get('options') or {}).get('precisions')}, expected ['fp32']")
    return fail, [], details


# --------------------------------------------------------------------------- CLI


def judging_diagnostics(tool_committed, judging, head):
    """DIAGNOSTIC reasons when this tool is not the one committed at ``head`` or the judging checkout is not clean
    there: a verdict from other judging code proves nothing about the committed tool."""
    reasons = []
    if not tool_committed:
        reasons.append(f"this tool is not the {TOOL_PATH} committed at the judged commit")
    if judging.get("head") != head or judging.get("status"):
        reasons.append(f"the judging checkout is at {judging.get('head')} with status {judging.get('status', [])[:3]}")
    return reasons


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
    e4.add_argument("--approved", type=Path, help="<workspace>/dev/monolithic/TT/e4_approvals_frozen_v<N>.json")
    e4.add_argument("--ci-sha", required=True)
    for p in (e2, e3, e4):
        p.add_argument("--head", required=True)
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = ROOT
    read_at_head = {}

    def load(path):
        return json.loads(Path(path).read_text())

    def manifest(path):
        data = committed(args.head, path, root=root)
        read_at_head[path] = None if data is None else hashlib.sha256(data).hexdigest()
        return None if data is None else json.loads(data)

    selection_module = {}

    def select(kind, *, base):
        here = checkout_identity(root)
        if here["head"] != args.head or here["status"]:
            raise RuntimeError(f"the judging checkout is at {here['head']} with status {here['status'][:3]}")
        tiers = importlib.import_module("scripts.monolithic_reference.test_tiers")
        path = Path(tiers.__file__).resolve()
        if not path.is_relative_to(root):
            raise RuntimeError(f"test_tiers imported from {path}, outside {root}")
        selection_module.update(path=str(path), sha256=sha256(path))
        return tiers.selection(kind, base=base, head=args.head)

    def existing(paths):
        return [Path(p) for p in paths if p and Path(p).is_file()]

    details, inputs = {}, existing(v for k, v in vars(args).items() if isinstance(v, Path) and k != "output")
    try:
        if args.command == "e2":
            result, controls = load(args.result), load(args.negative_controls)
            inputs += existing(c.get("record") for c in controls.get("cases", {}).values())
            inputs += existing((p.get("junit") or {}).get("path") for p in result.get("parts", {}).values())
            stage_jobs = (result.get("parts", {}).get("quick") or {}).get("stage_jobs") or {}
            inputs += existing(((j or {}).get("status_file") or {}).get("path") for j in stage_jobs.values())
            remote = ((stage_jobs.get("remote-tree/fp64") or {}).get("status_file") or {}).get("path")
            inputs += existing([str(Path(remote).parent.parent / "manifest.json")] if remote else [])
            assets = committed(args.head, ASSET_MANIFEST, root=root)
            read_at_head[ASSET_MANIFEST] = None if assets is None else hashlib.sha256(assets).hexdigest()
            base = _git("merge-base", args.head, TRUNK_BRANCH, root=root)
            base = base.decode().strip() if base else None
            notes = {}
            fail, diagnostic = judge_e2(
                result,
                args.head,
                manifest(QUICK_MANIFEST),
                manifest(PR_E2E_MANIFEST),
                controls,
                asset_manifest_sha=read_at_head[ASSET_MANIFEST],
                pr_manifest_sha=read_at_head[PR_E2E_MANIFEST],
                select=select,
                run_dir=args.result.resolve().parent,
                base=base,
                ancestor=lambda commit: is_ancestor(commit, args.head, root=root),
                notes=notes,
            )
            details = {"base": base, "selection_module": selection_module, "unit_parts": notes}
        elif args.command == "e3":
            fail, diagnostic, details = judge_e3(
                load(args.reference_trace),
                load(args.judged_trace),
                load(args.perturbed_trace),
                args.head,
                manifest(QUICK_MANIFEST),
                show=lambda head, path: committed(head, path, root=root),
            )
        else:
            refusals = reference_problems({"suite": args.reference_suite, "stage": args.reference_stage})
            approval_refusals = [] if args.approved is None else approval_problems(args.approved, root.parents[1])
            refusals += approval_refusals
            approved = load(args.approved) if args.approved is not None and not approval_refusals else None

            def show_sha(path):
                data = committed(args.head, path, root=root)
                return None if data is None else hashlib.sha256(data).hexdigest()

            asset_text = committed(args.head, ASSET_MANIFEST, root=root)

            def asset_sha(asset):
                return None if asset_text is None else asset_digest(asset_text.decode(), asset)

            fail, diagnostic, details = judge_e4(
                load(args.suite),
                load(args.nightly),
                load(args.reference_suite),
                load(args.reference_stage),
                approved,
                args.head,
                args.ci_sha,
                refusals,
                manifest(FEATURE_REGISTRY),
                show_sha,
                asset_sha,
                expected_skips=expected_skip_pairs(manifest(EXPECTED_SKIPS)),
            )
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as error:
        fail, diagnostic = [f"record field missing or malformed: {error!r}"], []
    import warp as wp  # noqa: PLC0415

    import newton  # noqa: PLC0415

    tool_at_head = committed(args.head, TOOL_PATH, root=root)
    tool_committed = tool_at_head is not None and hashlib.sha256(tool_at_head).hexdigest() == sha256(TOOL)
    judging = checkout_identity(root)
    diagnostic = [*diagnostic, *judging_diagnostics(tool_committed, judging, args.head)]
    verdict = {
        "e2e": args.command.upper(),
        "conclusion": _conclusion(fail, diagnostic),
        "fail": fail,
        "diagnostic": diagnostic,
        "head": args.head,
        **details,
        "inputs": {str(p): sha256(p) for p in inputs},
        "read_at_head": read_at_head,
        "tool": str(TOOL),
        "tool_sha256": sha256(TOOL),
        "tool_committed_at_head": tool_committed,
        "judging_checkout": judging,
        "newton_file": newton.__file__,
        "warp_version": wp.config.version,
    }
    args.output.write_text(json.dumps(verdict, indent=2) + "\n")
    print(f"{verdict['e2e']} {verdict['conclusion']}: " + "; ".join(fail + diagnostic))
    return 0 if verdict["conclusion"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
