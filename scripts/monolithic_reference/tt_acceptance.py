# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verdicts of stage TT E2E tests E2 (pr tier), E3 (bitwise quick windows) and E4 (daily) from their records.

    python -m scripts.monolithic_reference.tt_acceptance e2 --result <pr-local result.json> --output <verdict.json>
    python -m scripts.monolithic_reference.tt_acceptance e3 --compare <compare.json> --negative-control <compare.json> \\
        --head <judged SHA> --output <verdict.json>
    python -m scripts.monolithic_reference.tt_acceptance e4 --suite <result.json> --nightly <result.json> \\
        --reference <stage result.json> [--approved-known <json>] --head <judged SHA> --output <verdict.json>

Each verdict is PASS, FAIL or DIAGNOSTIC and lists its reasons; it records this tool's path
and sha256 and the sha256 of every record it read. A missing record field, part, case,
configuration or job is FAIL, never a pass by omission.

E2 reads the ``pr-local`` result of ``ci.py pr`` (schema ``PR_LOCAL_SCHEMA``): the four parts
(CPU unit, affected CUDA unit, quick, pr-e2e) must each be complete and CLEAN, the run must
bind a clean, unchanged checkout whose ``newton`` import is inside it and frozen manifests,
quick must run FP64 and FP32 and pr-e2e FP32, both in the ``production`` graph mode, every
quick and pr-e2e case must run its expected steps with every input and method file at its
expected sha256, and the wall clock must be at most ``E2_BUDGET_S``. A part that compiled modules (not a warm cache)
or a GPU shared with another process makes the wall-clock gate DIAGNOSTIC.

E3 reads the output of ``tet_bitwise_trace compare`` (reference first): it must have passed,
its reference must be trunk ``REFERENCE_SHA`` and its other side the judged commit, every
quick window must be IDENTICAL in FP64 and FP32, and a CPU diagnostic configuration that
differs blocks as well. The negative control is a comparison of the reference with a
``--perturb`` trace of it, which must have found a difference.

E4 reads the two records a manual nightly writes for one SHA (``suite`` and ``nightly``):
both COMPLETE, bound to the judged commit, no worse than KNOWN_ONLY, no job NOT_RUN, the
nightly an FP32 stage set, and its KNOWN_FAIL set equal to the reference: the FP32
KNOWN_FAIL items of a reference stage record plus the user-approved additions.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOL = Path(__file__).resolve()
REFERENCE_SHA = "765ac1e1"
E2_BUDGET_S = 1800.0
PR_LOCAL_SCHEMA = "pr-local/1"
PR_PARTS = ("cpu-unit", "cuda-unit", "quick", "pr-e2e")
PART_PRECISIONS = {"quick": ["fp32", "fp64"], "pr-e2e": ["fp32"]}
QUICK_WINDOWS = ("quick-franka-grasp", "quick-franka-release", "quick-sharpa-close", "quick-sharpa-lift")
ACCEPTABLE = ("CLEAN", "CLEAN_WITH_RETRIES", "KNOWN_ONLY")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _conclusion(fail, diagnostic):
    return "FAIL" if fail else "DIAGNOSTIC" if diagnostic else "PASS"


def _verdict(e2e, fail, diagnostic, inputs, **extra):
    return {
        "e2e": e2e,
        "conclusion": _conclusion(fail, diagnostic),
        "fail": fail,
        "diagnostic": diagnostic,
        **extra,
        "inputs": {str(p): sha256(p) for p in inputs},
        "tool": str(TOOL),
        "tool_sha256": sha256(TOOL),
    }


def judge_e2(result):
    """E2 from a ``pr-local`` result dict: (fail, diagnostic)."""
    fail, diagnostic = [], []
    if result.get("schema") != PR_LOCAL_SCHEMA or result.get("tier") != "pr-local":
        return [f"not a {PR_LOCAL_SCHEMA} result"], []
    source = result.get("source", {})
    start, end = source.get("start", {}), source.get("end", {})
    if start.get("status") or end.get("status") or "status" not in start or "status" not in end:
        fail.append("dirty or unrecorded checkout state")
    if not start.get("head") or start.get("head") != end.get("head"):
        fail.append("source changed during the run or HEAD not recorded")
    worktree, newton_file = result.get("worktree"), result.get("newton_file")
    if not worktree or not newton_file or not Path(newton_file).is_relative_to(Path(worktree) / "newton"):
        fail.append(f"newton imported from {newton_file}, outside {worktree}")
    for name in ("quick_cases", "pr_e2e_cases"):
        manifest = result.get("manifests", {}).get(name)
        if not manifest or not manifest.get("frozen"):
            fail.append(f"manifest {name} missing or not equal to the committed file")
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
        if name in PART_PRECISIONS:
            if sorted(part.get("precisions", [])) != PART_PRECISIONS[name]:
                fail.append(f"part {name} ran precisions {part.get('precisions')}, expected {PART_PRECISIONS[name]}")
            if part.get("graph") != "production":
                fail.append(f"part {name} graph mode {part.get('graph')}, expected production")
        if name in PART_PRECISIONS:
            cases = part.get("cases") or {}
            if not cases:
                fail.append(f"part {name} lists no case")
            for case_id, case in sorted(cases.items()):
                if case.get("steps") is None or case.get("steps") != case.get("expected_steps"):
                    fail.append(f"{name} {case_id}: {case.get('steps')} of {case.get('expected_steps')} steps")
                for path, digest in sorted(case.get("inputs", {}).items()):
                    if not digest.get("actual") or digest.get("actual") != digest.get("expected"):
                        fail.append(f"{name} {case_id}: input {path} missing or changed")
        if part.get("compiled", 0):
            diagnostic.append(f"part {name} compiled {part['compiled']} module(s): not a warm-cache wall clock")
    if result.get("conclusion") != "CLEAN":
        fail.append(f"overall conclusion {result.get('conclusion')}")
    gpu = result.get("gpu", {})
    if not gpu.get("exclusive"):
        diagnostic.append(f"GPU shared with {gpu.get('other_processes')}: wall clock not usable")
    wall = result.get("wall_s")
    if wall is None:
        fail.append("wall clock not recorded")
    elif wall > E2_BUDGET_S:
        (diagnostic if diagnostic else fail).append(f"wall clock {wall:.0f} s over {E2_BUDGET_S:.0f} s")
    return fail, diagnostic


def judge_e3(compare, negative, head):
    """E3 from ``tet_bitwise_trace compare`` outputs: (fail, diagnostic)."""
    fail = []
    reference, judged = compare["a"]["checkout_head"] or "", compare["b"]["checkout_head"] or ""
    if not reference.startswith(REFERENCE_SHA):
        fail.append(f"reference side is {reference[:8]}, expected {REFERENCE_SHA}")
    if not head or not judged.startswith(head):
        fail.append(f"judged side is {judged[:8]}, expected {head}")
    if not compare.get("passed"):
        fail.append("comparison did not pass")
    scenes = compare.get("scenes", {})
    for window in QUICK_WINDOWS:
        for precision in ("fp64", "fp32"):
            key = f"{window}/cuda:0/{precision}"
            got = scenes.get(key, {}).get("verdict")
            if got != "IDENTICAL":
                fail.append(f"{key}: {got}")
    for key, entry in scenes.items():
        if key.split("/")[1] == "cpu" and entry["verdict"] not in ("IDENTICAL", "NOT_APPLICABLE", "NOT_RUN"):
            fail.append(f"CPU diagnostic configuration {key}: {entry['verdict']}")
    if negative is None:
        fail.append("negative control missing")
    else:
        neg_ref = negative["a"]["checkout_head"] or ""
        differs = [k for k, v in negative.get("scenes", {}).items() if v["verdict"] == "DIFFERENT"]
        if negative.get("passed") or not differs:
            fail.append("negative control found no difference")
        if not neg_ref.startswith(REFERENCE_SHA) or negative["b"]["checkout_head"] != negative["a"]["checkout_head"]:
            fail.append("negative control is not a reference-to-perturbed-reference comparison")
    return fail, []


def known_set(record, precision="fp32"):
    return {
        item["id"]
        for item in record["items"]
        if item.get("classification") == "KNOWN_FAIL" and f"::{precision}::" in item["id"]
    }


def judge_e4(suite, nightly, reference, approved, head):
    """E4 from the suite and nightly records of one manual nightly: (fail, diagnostic, details)."""
    fail = []
    for name, record, tier in (("suite", suite, "suite"), ("nightly", nightly, "nightly")):
        identity = record.get("identity", {})
        if record.get("tier") != tier or identity.get("tier") != tier:
            fail.append(f"{name} record tier {record.get('tier')}, expected {tier}")
        if record.get("state") != "COMPLETE":
            fail.append(f"{name} record {record.get('state')}")
        if not head or not identity.get("source_sha", "").startswith(head):
            fail.append(f"{name} source {identity.get('source_sha', '')[:8]}, expected {head}")
        if record.get("verdict") not in ACCEPTABLE:
            fail.append(f"{name} verdict {record.get('verdict')}")
        not_run = [i["id"] for i in record.get("items", []) if i.get("outcome") == "NOT_RUN"]
        if not_run:
            fail.append(f"{name}: {len(not_run)} item(s) NOT_RUN")
        if record.get("run_errors"):
            fail.append(f"{name}: run errors {record['run_errors']}")
    if suite.get("identity", {}).get("source_sha") != nightly.get("identity", {}).get("source_sha"):
        fail.append("suite and nightly records bind different commits")
    if nightly.get("options", {}).get("precisions") != ["fp32"]:
        fail.append(f"nightly stage precisions {nightly.get('options', {}).get('precisions')}, expected ['fp32']")
    planned = set(nightly.get("planned", []))
    ran = {i["id"] for i in nightly.get("items", []) if i.get("kind") == "scene"}
    if planned - ran:
        fail.append(f"planned jobs without a result: {sorted(planned - ran)}")
    expected = known_set(reference) | set(approved)
    got = known_set(nightly)
    if got != expected:
        fail.append(f"KNOWN_FAIL set differs: new {sorted(got - expected)}, absent {sorted(expected - got)}")
    retries = [
        i["id"] for r in (suite, nightly) for i in r.get("items", []) if i.get("classification") == "PASS_AFTER_RETRY"
    ]
    details = {"known_fail": sorted(got), "needs_user_disposition": retries}
    return fail, [], details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e2 = sub.add_parser("e2")
    e2.add_argument("--result", type=Path, required=True)
    e3 = sub.add_parser("e3")
    e3.add_argument("--compare", type=Path, required=True)
    e3.add_argument("--negative-control", type=Path)
    e3.add_argument("--head", required=True)
    e4 = sub.add_parser("e4")
    e4.add_argument("--suite", type=Path, required=True)
    e4.add_argument("--nightly", type=Path, required=True)
    e4.add_argument("--reference", type=Path, required=True)
    e4.add_argument("--approved-known", type=Path, help='{"items": [ids], "approved_by": ..., "date": ...}')
    e4.add_argument("--head", required=True)
    for p in (e2, e3, e4):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    def load(path):
        return json.loads(Path(path).read_text())

    if args.command == "e2":
        fail, diagnostic = judge_e2(load(args.result))
        result = _verdict("E2", fail, diagnostic, [args.result])
    elif args.command == "e3":
        negative = load(args.negative_control) if args.negative_control else None
        fail, diagnostic = judge_e3(load(args.compare), negative, args.head)
        inputs = [args.compare] + ([args.negative_control] if args.negative_control else [])
        result = _verdict("E3", fail, diagnostic, inputs, head=args.head, reference=REFERENCE_SHA)
    else:
        approved = load(args.approved_known)["items"] if args.approved_known else []
        fail, diagnostic, details = judge_e4(
            load(args.suite), load(args.nightly), load(args.reference), approved, args.head
        )
        inputs = [args.suite, args.nightly, args.reference] + ([args.approved_known] if args.approved_known else [])
        result = _verdict("E4", fail, diagnostic, inputs, head=args.head, **details)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['e2e']} {result['conclusion']}: " + "; ".join(result["fail"] + result["diagnostic"]))
    return 0 if result["conclusion"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
