# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""One verdict format for every registered feature E2E job (stage TT, TT-5).

    python -m scripts.monolithic_reference.feature_verdict FAMILY RESULT [--expect-precision P] [--expect-device D]
        [--expect-preconditioner JSON] [--expect-item ITEM] --output VERDICT

The last step of each job command in ``fixtures/feature_guards.json``. The runners and judges report in their own
formats; this reads one of them (``RESULT``) and writes ``VERDICT`` (schema ``feature-verdict/1``), the only file the
CI daily and weekly jobs read, so a newly registered E2E needs no CI change:

    {"schema": "feature-verdict/1", "family": ..., "evaluator": {"path", "sha256"},
     "result": {"path", "sha256"} | null,
     "run": {source_sha, precision, device, preconditioner, run_status when recorded},
     "status": "PASS" | "FAIL" | "ERROR", "reason": "..." | null,
     "gates": {name: {"passed": true | false | null, "value": ..., "limit": ...}}}

The run must be of the evaluating checkout's HEAD and, when given, of the expected precision, device and particle
preconditioner (the normalized option the judge records, e.g. ``{"method": "sgs", "sweeps": 1}``): a result that
records another source, precision, device or preconditioner, or none, is ERROR whatever its gates say (a runner that
fell back to CPU, FP64 or block Jacobi, or a stale result, says nothing about this run; TT stage pre-review, P10d
PR3 review). ``PASS`` needs the runner's own
verdict to be its acceptance pass and every gate passed; ``FAIL`` is a failed gate or
an incomplete run; ``ERROR`` is a missing or unreadable result or a verdict that is not a physical one (an identity or
configuration verdict such as a dirty source, draft gates or a non-acceptance run): the run says nothing about the
feature. A gate the result could not evaluate has ``passed: null``. Families:

- ``tet-criteria``, ``cable-criteria``: ``criteria.json`` of ``tet_contact_criteria`` / ``cable_contact_criteria``
  (``verdict``; ``gates: {name: {"pass", "value", "limit"}}``; ``complete`` from ``run_status``; tet ``missing_gates``
  fail, as the judge counts them);
- ``tet-stress``: ``criteria-<scene>.json`` of ``tet_stress_criteria`` (the same ``verdict``/``gates``/``run_status``
  layout; REFUSED, PASS_DIAGNOSTIC and MEASUREMENT are ERROR);
- ``tactile-layer``: the output of ``tactile_layer_criteria`` (the same fields);
- ``cloth-strips``, ``cloth-swing``, ``cloth-calibration``, ``cloth-clamp``: ``criteria.json`` of
  ``run_cloth_strips`` / ``run_cloth_swing`` / ``run_cloth_calibration`` / ``run_cloth_clamp`` (the same layout; a run
  that is not the acceptance run is ERROR);
- ``floating-verdict``, ``friction-verdict``: ``verdict.json`` of ``floating_hand_criteria --gates`` or
  ``friction_criteria --gates`` (``verdict``; ``checks``; DIAGNOSTIC, NOT_RUN and REFUSED are ERROR);
- ``admittance-summary``: ``summary.json`` of the admittance runners (``passed``; ``gates: {name: bool}``; an
  identity error, ``physical_status: NOT_RUN`` or a source or asset change during the run is ERROR);
- ``cloth-observation``: ``summary.json`` of ``run_cloth_stack`` / ``run_cloth_contact``, an observation-only E2E gated
  on completing every planned step with no hard failure. Point-cloud runs also require complete, lossless contact counts;
- ``cloth-stage``: the verdict of ``cloth_stage_criteria judge`` (P13 E1 to E3); REFUSED and DIAGNOSTIC are ERROR, and
  so is a verdict without ``--expect-item``, or of another item: each job names the run it stands for.

Check names that repeat in one result are ERROR: a failing check could otherwise hide behind a passing one.

Exit 0 when the verdict was written (whatever its status), 2 on a usage error.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

SCHEMA = "feature-verdict/1"
EVALUATOR_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
#: Copied when the run records them (_run_identity).
RUN_KEYS = ("source_sha", "precision", "device", "preconditioner", "run_status", "item")
ROOT = Path(__file__).resolve().parents[2]


class DuplicateCheck(ValueError):
    """A result lists one check name twice."""


def checkout_head():
    """The HEAD of the checkout this tool runs from, which is the source the job ran (None when unreadable)."""
    done = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else None


def run_identity(newton_path, *inputs):
    """Bind a run to its checkout, solver, reference tools and physical inputs."""
    if Path(newton_path).resolve() != ROOT / "newton/__init__.py":
        raise RuntimeError("Newton imported outside the tested checkout")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    head, tree = git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()
    files = [*(ROOT / "newton/_src/solvers/monolithic").glob("*.py"), *Path(__file__).parent.glob("*.py")]
    code = hashlib.sha256()
    for path in sorted(files):
        code.update(str(path.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return {
        "source_sha": head,
        "tree": tree,
        "clean": not git("status", "--porcelain"),
        "code_sha256": code.hexdigest(),
        "newton": str(Path(newton_path).resolve().relative_to(ROOT)),
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs if p is not None},
    }


def end_identity(newton_path, *inputs):
    """Keep the original failure record even when a source or input disappeared."""
    try:
        return run_identity(newton_path, *inputs)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        return {"clean": False, "error": str(error)}


def valid_publication(status, converged):
    """Mirror the solver's current-iterate publication policy."""
    if converged is True:
        return status == "success"
    return converged is False and status in (
        "nonlinear_max_iterations",
        "nonlinear_stagnation",
        "regularization_exhausted",
    )


def _number(value):
    """A JSON-safe value: non-finite floats become their string names."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _gate(passed, value=None, limit=None):
    return {"passed": passed if passed is None else bool(passed), "value": _number(value), "limit": _number(limit)}


def _own_criteria(schema):
    """``_criteria`` of a runner that names its layout: a result of another runner is an error, whatever it says."""

    def read(data):
        if data.get("schema") != schema:
            return "ERROR", f"the result is of schema {data.get('schema')!r}, not {schema!r}", {}
        return _criteria(data)

    return read


def _criteria(data, accepted=("PASS",), failed=("FAIL", "PARTIAL")):
    """Tet and cable criteria: their ``verdict`` and ``gates``. ``complete`` is the judged run's status (a hard failure
    is a FAIL verdict but not a complete run); a gate the record cannot support (tet ``missing_gates``) fails, as the
    judge counts it."""
    verdict = data.get("verdict")
    gates = {"complete": _gate(data.get("run_status") == "COMPLETE", data.get("run_status"), "COMPLETE")}
    for name, gate in (data.get("gates") or {}).items():
        if isinstance(gate, dict) and gate.get("status") == "NOT_APPLICABLE":
            continue  # a gate the scene does not have
        if isinstance(gate, dict) and "pass" in gate:
            gates[name] = _gate(gate["pass"], gate.get("value"), gate.get("limit"))
        else:
            gates[name] = _gate(None)
    for name in data.get("missing_gates") or {}:
        gates[name] = _gate(False, "NOT_AVAILABLE")
    if verdict in accepted:
        return "PASS", None, gates
    if verdict in failed:
        return "FAIL", f"runner verdict {verdict}", gates
    return "ERROR", f"runner verdict {verdict!r} is not a physical PASS or FAIL", gates


def _floating(data):
    gates = {}
    for check in data.get("checks") or []:
        result = check.get("result")
        if check.get("name") in gates:
            raise DuplicateCheck(f"check {check.get('name')!r} is listed twice")
        gates[check.get("name")] = _gate(
            None if result == "NOT_RUN" else result == "PASS", check.get("value"), check.get("limit")
        )
    verdict = data.get("verdict")
    if verdict == "PASS":
        return "PASS", None, gates
    if verdict == "FAIL":
        return "FAIL", "runner verdict FAIL", gates
    return "ERROR", f"runner verdict {verdict!r} is not a physical PASS or FAIL", gates


def _admittance(data):
    gates = {name: _gate(passed) for name, passed in (data.get("gates") or {}).items()}
    if data.get("physical_status") == "NOT_RUN":
        return "ERROR", f"identity check failed: {data.get('failure') or data.get('error')}", gates
    changed = [k for k in ("source_unchanged", "identity_unchanged") if data.get(k) is False]
    if changed or data.get("identity_error"):
        return (
            "ERROR",
            f"source or asset identity changed during the run: {changed or data.get('identity_error')}",
            gates,
        )
    if not gates:
        return "ERROR", "the summary lists no gate", gates
    if data.get("passed") is True and all(g["passed"] for g in gates.values()):
        return "PASS", None, gates
    return "FAIL", data.get("error") or "a gate failed", gates


def _cloth(data):
    counts = data.get("publication_counts") or {}
    hard = counts.get("HARD_FAILURE") if isinstance(counts, dict) else None
    gates = {
        "complete": _gate(
            data.get("status") == "COMPLETE"
            and data.get("published_steps") is not None
            and data.get("published_steps") == data.get("planned_steps"),
            data.get("published_steps"),
            data.get("planned_steps"),
        ),
        "hard_failures": _gate(None if hard is None else hard == 0 and not data.get("error"), hard, 0),
    }
    if (
        "contact_audit" in data
        or data.get("method") == "point-cloud"
        or ("attempted_requests" in data and data.get("method") != "off")
    ):
        audit = data.get("contact_audit")
        drops = ("shape_dropped", "query_dropped", "cloth_dropped", "cloth_overflow")
        gates["contact_coverage"] = _gate(
            isinstance(audit, dict)
            and type(audit.get("steps")) is int
            and audit["steps"] == data.get("planned_steps")
            and audit["steps"] > 0
            and data.get("attempted_requests", None if "method" in data else audit["steps"]) == audit["steps"]
            and isinstance(counts, dict)
            and all(type(counts.get(k)) is int and counts[k] >= 0 for k in ("CONVERGED", "STOPPED_ACCEPTED"))
            and counts["CONVERGED"] + counts["STOPPED_ACCEPTED"] == audit["steps"]
            and all(type(audit.get(k)) is int and audit[k] == 0 for k in drops)
        )
    if data.get("status") not in ("COMPLETE", "PARTIAL", "HARD_FAILURE"):
        return "ERROR", f"run status {data.get('status')!r}", gates
    if all(g["passed"] for g in gates.values()):
        return "PASS", None, gates
    return "FAIL", data.get("error") or f"run status {data.get('status')}", gates


def _cloth_stage(data):
    """``cloth-stage-verdict/1``: a refused or diagnostic record says nothing about the feature."""
    gates = {}
    for name, entry in (data.get("gates") or {}).items():
        gate = entry if isinstance(entry, dict) else {}
        limit = gate.get("limit")
        gates[name] = _gate(gate.get("pass"), gate.get("value"), None if limit is None else json.dumps(limit))
    verdict = data.get("verdict")
    if data.get("schema") != "cloth-stage-verdict/1" or verdict not in ("PASS", "FAIL"):
        return "ERROR", f"cloth stage verdict {verdict!r}: {data.get('reasons')}", gates
    if verdict == "PASS" and not gates:
        return "ERROR", "the cloth stage verdict lists no gate", gates
    return verdict, None if verdict == "PASS" else str(data.get("reasons")), gates


def _run_identity(data, path):
    """The run's source sha, precision, device and status as the result records them: top-level keys (tet, cable,
    admittance), the nested ``run`` of a floating-hand verdict, or the ``manifest.json`` beside a cloth summary."""
    found = {key: data[key] for key in RUN_KEYS if key in data}
    for alias in ("commit", "source_head"):  # admittance summaries; the GraspIt hand summary
        if "source_sha" not in found and isinstance(data.get(alias), str):
            found["source_sha"] = data[alias]
    nested = data.get("run") if isinstance(data.get("run"), dict) else {}
    found.update({key: nested[key] for key in RUN_KEYS if key in nested and key not in found})
    configuration = nested.get("configuration") if isinstance(nested.get("configuration"), dict) else {}
    found.update({k: configuration[k] for k in ("precision", "device") if k in configuration and k not in found})
    manifest_path = Path(path).with_name("manifest.json")
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
        except ValueError:
            manifest = {}
        arguments = manifest.get("arguments") if isinstance(manifest.get("arguments"), dict) else {}
        for key, value in (
            ("source_sha", manifest.get("source_sha")),
            ("precision", arguments.get("precision")),
            ("method", arguments.get("method")),
            ("device", manifest.get("device")),
        ):
            if value is not None and key not in found:
                found[key] = value
    return found


FAMILIES = {
    "tet-criteria": _criteria,
    "cable-criteria": _criteria,
    "tet-stress": _criteria,
    "tactile-layer": _criteria,
    "cloth-strips": _own_criteria("cloth-strips/2"),
    "cloth-swing": _own_criteria("cloth-swing/1"),
    "cloth-calibration": _own_criteria("cloth-calibration/1"),
    "cloth-clamp": _own_criteria("cloth-clamp/1"),
    "floating-verdict": _floating,
    "friction-verdict": _floating,  # friction_criteria writes the same verdict and checks layout
    "admittance-summary": _admittance,
    "cloth-observation": _cloth,
    "cloth-stage": _cloth_stage,
}


def identity_problem(run, expect):
    """Why the run identity does not match ``expect`` ({source_sha, precision, device, preconditioner, item}; a value
    of None is not checked), or None."""
    words = {"source_sha": "source", "precision": "precision", "device": "device"}
    words |= {"preconditioner": "preconditioner", "item": "item"}
    for key, wanted in (expect or {}).items():
        if wanted is None:
            continue
        if key not in run:
            return f"the result records no {words[key]}; expected {wanted}"
        if run[key] != wanted:
            return f"the result is of {words[key]} {run[key]}, expected {wanted}"
    return None


def verdict(family, result, expect=None):
    """The ``feature-verdict/1`` record of ``result`` (a path) read as ``family``; ``expect`` holds the source,
    precision, device and preconditioner the run must record."""
    record = {
        "schema": SCHEMA,
        "family": family,
        "evaluator": {"path": "scripts/monolithic_reference/feature_verdict.py", "sha256": EVALUATOR_SHA256},
        "result": None,
        "run": {},
        "status": "ERROR",
        "reason": None,
        "gates": {},
    }
    path = Path(result)
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, ValueError) as error:
        record["reason"] = f"no readable result {path}: {type(error).__name__}: {error}"
        return record
    record["result"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    if not isinstance(data, dict):
        record["reason"] = f"result {path} is not a JSON object"
        return record
    record["run"] = _run_identity(data, path)
    if family == "cloth-observation" and "method" in record["run"]:
        method = record["run"]["method"]
        if data.setdefault("method", method) != method:
            # A configuration that differs from the manifest is not a physical result.
            record["reason"] = "Cloth method differs from the manifest"
            return record
    try:
        status, reason, gates = FAMILIES[family](data)
    except DuplicateCheck as error:
        record["reason"] = str(error)
        return record
    if status == "PASS" and any(g["passed"] is not True for g in gates.values()):
        status, reason = "FAIL", "a gate failed or was not evaluated"
    if family == "cloth-stage" and not (expect or {}).get("item"):
        status, reason = "ERROR", "the job names no cloth stage item (--expect-item)"
    problem = identity_problem(record["run"], expect)
    if problem:
        reason = f"{reason}; {problem}" if status == "ERROR" and reason else problem  # keep the family's own reason
        status = "ERROR"
    record.update(status=status, reason=reason, gates=gates)
    if data.get("negative_control"):
        record["negative_control"] = data["negative_control"]  # what the runner says of it: its PASS is without one
    return record


def _preconditioner(text):
    """The ``--expect-preconditioner`` value: a JSON object."""
    try:
        value = json.loads(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"--expect-preconditioner {text!r} is not JSON: {error}") from None
    if not isinstance(value, dict) or not isinstance(value.get("method"), str):
        raise argparse.ArgumentTypeError(f"--expect-preconditioner {text!r} is not an object with a method")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family", choices=sorted(FAMILIES))
    parser.add_argument("result", type=Path, help="the runner's or judge's result file")
    parser.add_argument("--expect-precision", help="the precision the registered job runs (fp32 or fp64)")
    parser.add_argument("--expect-device", help="the device the registered job runs (cuda:0)")
    parser.add_argument(
        "--expect-preconditioner",
        type=_preconditioner,
        help="the particle preconditioner the registered job runs, as the JSON object its judge records",
    )
    parser.add_argument("--expect-item", help="the cloth stage item the registered job runs (E1, E2-40, ...)")
    parser.add_argument("--output", type=Path, required=True, help="where to write the feature verdict")
    args = parser.parse_args(argv)
    head = checkout_head()
    expect = {
        "source_sha": head or "<unreadable HEAD of the evaluating checkout>",
        "precision": args.expect_precision,
        "device": args.expect_device,
        "preconditioner": args.expect_preconditioner,
        "item": args.expect_item,
    }
    record = verdict(args.family, args.result, expect)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    notes = [record["reason"], record.get("negative_control") and f"negative control: {record['negative_control']}"]
    print(": ".join([f"FEATURE_VERDICT {record['status']} {args.output}", *filter(None, notes)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
