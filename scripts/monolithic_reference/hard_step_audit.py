# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Classify the stopped steps of a quick window and attribute their time (P10b W4-0).

    PYTHONPATH=<checkout> python -m scripts.monolithic_reference.hard_step_audit run --case CASE \\
        --precision fp32 --output RECORD.json [--timing SAMPLE.json ...]
    PYTHONPATH=<checkout> python -m scripts.monolithic_reference.hard_step_audit run --pr-case ID \\
        --output RECORD.json
    python -m scripts.monolithic_reference.hard_step_audit classify RECORD.json [--timing SAMPLE.json ...] \
        [--output SUMMARY.json]

``run`` steps the checkout's quick window from its frozen snapshot and records, per step, the publication, the
stop status and the per-attempt linear and line-search records of ``Stats.variational``. With ``--pr-case`` it runs a
frozen feature short E2E case of the pr tier (``run_pr_e2e``, in the case's precision) and records every step of the
case's solver the same way; the record must hold the case's planned steps, and the case's own verdict (PASS or FAIL
on its gates, judged by ``run_pr_e2e``) is carried into the summary. Step times are the
synchronized ``solver.step`` wall times of this run, or, with ``--timing`` (``run`` or ``classify``), the per-step
mean of ``perf_sample`` records of the same window (a quiet, uninstrumented timing).

``classify`` gives every retry of a Newton iteration that did not end in an accepted trial a cause:

- ``pcg_nonpositive``: the PCG stopped with NON_POSITIVE_CURVATURE or NON_POSITIVE_PRECONDITIONED_RESIDUAL
  (the P9c-PCG-01 signature);
- ``direction_posterior``: the direction's true residual missed a limit;
- ``line_search_jump``: the direction passed and no trial was accepted, and the energy change of the smallest
  trials stays above ``JUMP_NOISE`` times its rounding allowance without shrinking with alpha (at least ``PLATEAU``
  of the previous trial's): the objective has a step along the direction, as when a contact term is switched on
  or off by a sign test (the P8S-H4 signature);
- ``line_search``: the direction passed and no trial was accepted otherwise (a smooth objective the direction
  overshoots; a P9f-FRIC-01 candidate, whose slip-sign flips need a contact probe of the step);
- ``factor``: no PCG attempt for that retry, so the regularized system failed to factor or set up;
- ``linear_other``: any other linear failure;
- ``domain``: the direction passed and every trial of the retry left the local domain or failed to evaluate (no
  located trial record; ``problem.domain`` rejections leave none at all, they are counted from
  ``line_search_iterations``).

Retries the step counted beyond the last recorded one (a trailing factor failure) are ``unseen``. A stopped step's
main cause is its most frequent failed-retry cause. A stopped step without failed retries is ``switch_cycle`` when
the full-step trials of at least ``CYCLE`` iterations change the energy by about the same amount (within a factor
``CYCLE_SPREAD``, above ``JUMP_NOISE`` times the allowance) with alternating signs in at least half of the
consecutive pairs (the iterate crosses an energy step back and forth); ``stagnation`` when its last
``STAGNATION`` accepted trials improved neither the best energy nor the best merit; else ``other``.
Times: a stopped step's whole time goes to its main cause (``primary``) and is also split over its failed retries
in proportion to their count (``weighted``). The failed-retry causes of every step, converged ones included, are
also counted by publication (``retry_causes_by_publication``): a change to the globalization affects those too.
``rescues`` lists every step, of any publication, in which a retry above 0 was accepted after a line search of the
same iteration met an energy step, split by whether the step had already accepted a trial before that iteration:
an early stop at such a line search changes the steps of ``after_acceptance`` and cannot apply to the others.

``run`` refuses a checkout whose ``newton/`` or ``scripts/`` tree is not clean or scene modules imported from
elsewhere, records the tool's sha256 and refuses a window during which the checkout's sources (all of
``newton/_src``, ``scripts/monolithic_reference`` and the Monolithic examples) changed. ``classify`` refuses a record
of another schema, a window that did not run all its steps or changed sources, and its summary carries the record's
identity, tool hash, case and precision (the inputs ``perf_acceptance e4`` binds); quiet timing samples are bound by
sha256.

The step and cycle tests were written after looking at the sharpa-close records they classify (P10b PR-02); their
thresholds are diagnostic choices, not gates.
"""

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = "p10b-hard-step-audit/2"
TOOL = Path(__file__).resolve()
#: Scene and snapshot modules ``run`` uses; they must come from the audited checkout.
SCENE_MODULES = ("quick_manifest", "quick_scenes", "run_quick_regression", "state_snapshots", "run_pr_e2e")
CAUSES = (
    "pcg_nonpositive",
    "direction_posterior",
    "line_search_jump",
    "line_search",
    "factor",
    "linear_other",
    "domain",
    "unseen",
)
#: An energy change this many rounding allowances above zero is not rounding.
JUMP_NOISE = 10.0
#: The smallest trial keeps at least this fraction of the next larger trial's energy change (same sign): the change
#: did not shrink with alpha.
PLATEAU = 0.9
#: Iterations and magnitude spread of an energy step crossed back and forth.
CYCLE, CYCLE_SPREAD = 4, 1.5
NONPOSITIVE = {"NON_POSITIVE_CURVATURE", "NON_POSITIVE_PRECONDITIONED_RESIDUAL"}
#: Trailing accepted trials without improvement that make a stopped step without failed retries stagnant.
STAGNATION = 3
#: Trial fields kept per step: the acceptance inputs and verdicts of ``iteration.acceptance``.
TRIAL_FIELDS = (
    "iteration",
    "retry",
    "alpha",
    "accepted",
    "improved",
    "energy_change",
    "acceptance_slope",
    "energy_predicate",
    "ResNorm",
    "merit",
    "best_energy",
    "best_merit",
    "energy_noise",
    "residual_noise",
    "slope_noise",
    "tangent",
)


def step_record(index, row, stats, seconds):
    """The audit's view of one published or rolled-back step."""
    v = stats.variational or {}
    stopped = v.get("stopped_candidate") or {}
    return {
        "step": index,
        "publication": row["publication"],
        "status": stopped.get("original_status") or stats.status.value,
        "failure": stopped.get("original_failure"),
        "seconds": seconds,
        "newton": int(stats.nonlinear_iterations),
        "retries": int(stats.regularization_retries),
        "line_search_iterations": int(stats.line_search_iterations),
        "factor_failures": int(stats.factor_failure_count),
        "trials": [{k: t.get(k) for k in TRIAL_FIELDS} for t in v.get("trials", [])],
        "attempts": [
            {
                k: a.get(k)
                for k in ("iteration", "retry", "regularization", "iterations", "status", "failure_reason", "tangent")
            }
            for a in v.get("linear_direction_attempts", [])
        ],
        "final_ratios": stopped.get("final_ratios"),
    }


def collect(case_id, precision, device="cuda:0"):
    """Step the checkout's quick window ``case_id`` and return the per-step records."""
    import warp as wp  # noqa: PLC0415

    from scripts.monolithic_reference.quick_manifest import load_manifest  # noqa: PLC0415
    from scripts.monolithic_reference.quick_scenes import WINDOWS  # noqa: PLC0415
    from scripts.monolithic_reference.run_quick_regression import MANIFEST, SNAPSHOT_ROOT  # noqa: PLC0415
    from scripts.monolithic_reference.state_snapshots import load_snapshot  # noqa: PLC0415

    manifest = load_manifest(MANIFEST)
    case = next((c for c in manifest["cases"] if c["id"] == case_id), None)
    if case is None:
        raise ValueError(f"quick case {case_id!r} is not in {MANIFEST}")
    values, model_values = load_snapshot(SNAPSHOT_ROOT / case["snapshot"]["path"], case["snapshot"]["sha256"])
    window = WINDOWS[case["scene"]](precision, device)
    solver = window.solver
    window.start(values, model_values, case["snapshot"]["step"])
    records = []
    for index in range(1, case["steps"] + 1):
        wp.synchronize_device(device)
        start = time.perf_counter()
        row = window.advance()
        wp.synchronize_device(device)
        records.append(step_record(index, row, solver.last_stats, time.perf_counter() - start))
        if row["publication"] == "HARD_FAILURE":
            break
    return {
        "case": case_id,
        "precision": precision,
        "device": device,
        "expected_steps": case["steps"],
        "line_search_max_iterations": solver.line_search_max_iterations,
        "regularization_values": list(solver._config.regularization_values),
        "records": records,
    }


def collect_pr_case(case_id, device="cuda:0"):
    """Run the frozen pr short E2E case ``case_id`` and return the records of its solver's steps."""
    import tempfile  # noqa: PLC0415
    from unittest.mock import patch  # noqa: PLC0415

    import warp as wp  # noqa: PLC0415
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    from scripts.monolithic_reference import run_pr_e2e  # noqa: PLC0415

    manifest = run_pr_e2e.load_manifest(run_pr_e2e.MANIFEST)
    case = next((c for c in manifest["cases"] if c["id"] == case_id), None)
    if case is None:
        raise ValueError(f"pr case {case_id!r} is not in {run_pr_e2e.MANIFEST}")
    records, solvers, original = [], [], SolverMonolithic.step

    def recorded(solver, *args, **kwargs):
        wp.synchronize_device(device)
        start = time.perf_counter()
        try:
            return original(solver, *args, **kwargs)
        finally:
            wp.synchronize_device(device)
            seconds = time.perf_counter() - start
            if solver not in solvers:
                solvers.append(solver)
            stats = solver.last_stats
            row = {"publication": (stats.variational or {}).get("publication_status")}
            records.append(step_record(len(records) + 1, row, stats, seconds))

    with tempfile.TemporaryDirectory() as folder, patch.object(SolverMonolithic, "step", recorded):
        receipt = run_pr_e2e.run_case(case, Path(folder), device=device)
    if receipt["status"] == "ERROR":
        raise RuntimeError(f"pr case {case_id}: {receipt.get('error')}")
    if len(solvers) != 1:
        raise ValueError(f"pr case {case_id} stepped {len(solvers)} solvers; the audit reads one")
    solver = solvers[0]
    return {
        "case": f"pr/{case_id}",
        "precision": case["precision"],
        "device": device,
        "expected_steps": case["steps"],
        "pr_case_status": receipt["status"],
        "line_search_max_iterations": solver.line_search_max_iterations,
        "regularization_values": list(solver._config.regularization_values),
        "records": records,
    }


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(root):
    """sha256 of ``newton/_src``, the reference scripts and the Monolithic examples of a checkout."""
    root = Path(root)
    paths = sorted((root / "newton/_src").rglob("*.py"))
    paths += sorted((root / "scripts/monolithic_reference").glob("*.py"))
    paths += sorted((root / "newton/examples/softbody").glob("monolithic_*.py"))
    return {str(p.relative_to(root)): sha256(p) for p in paths}


def identity():
    """Where ``newton`` and the scene modules come from, the checkout's HEAD and status, and this tool's hash."""
    import importlib  # noqa: PLC0415

    import newton  # noqa: PLC0415

    root = Path(newton.__file__).resolve().parents[1]

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    modules = {}
    for name in SCENE_MODULES:
        module = importlib.import_module(f"scripts.monolithic_reference.{name}")
        modules[name] = str(Path(module.__file__).resolve())
    return {
        "newton_file": newton.__file__,
        "checkout": str(root),
        "checkout_head": git("rev-parse", "HEAD"),
        "checkout_status": git("status", "--porcelain", "--", "newton", "scripts"),
        "scene_modules": modules,
        "tool_sha256": sha256(TOOL),
    }


def check_identity(found):
    """Refuse a dirty or unknown checkout and scene modules from outside it."""
    if found.get("checkout_head") is None or found.get("checkout_status") is None:
        raise ValueError(f"{found.get('checkout')}: not a git checkout")
    if found["checkout_status"]:
        raise ValueError(f"{found['checkout']}: newton/ or scripts/ is not clean:\n{found['checkout_status']}")
    outside = {k: v for k, v in found["scene_modules"].items() if not v.startswith(found["checkout"] + "/")}
    if outside:
        raise ValueError(f"scene modules imported from outside {found['checkout']}: {outside}")


def run_audit(case_id, precision, device="cuda:0", *, pr_case=None):
    """``collect`` (or ``collect_pr_case`` for ``pr_case``) on a clean checkout, bound to its identity and to
    unchanged sources."""
    found = identity()
    check_identity(found)
    before = source_hashes(found["checkout"])
    records = collect_pr_case(pr_case, device) if pr_case is not None else collect(case_id, precision, device)
    report = {"schema": SCHEMA, "identity": found, **records}
    report["source_unchanged"] = source_hashes(found["checkout"]) == before
    if not report["source_unchanged"]:
        raise ValueError(f"{found['checkout']}: sources changed while the window ran")
    return report


def apply_timing(report, samples):
    """Replace the step times by the per-step mean of perf_sample records of the same window."""
    series = []
    for path in samples:
        sample = json.loads(Path(path).read_text())
        if sample.get("status") != "OK":
            raise ValueError(f"{path}: sample status {sample.get('status')}")
        seconds = (sample.get("measurement") or {}).get("step_seconds") or []
        if len(seconds) != len(report["records"]):
            raise ValueError(f"{path}: {len(seconds)} step times for {len(report['records'])} audited steps")
        series.append(seconds)
    for index, record in enumerate(report["records"]):
        record["seconds"] = sum(s[index] for s in series) / len(series)
    report["timing"] = {"source": "perf_sample", "samples": {str(p): sha256(p) for p in samples}}


def _located(trials):
    """Trials with an iteration and retry; a trial whose evaluation failed is recorded without them."""
    return [t for t in trials if t.get("iteration") is not None and t.get("retry") is not None]


def retry_causes(record):
    """Causes of the failed retries of one step, and the retries counted but not recorded.

    A retry without an attempt failed before the PCG (regularization or factorization): ``factor``. The step counts
    only retries above 0, so an iteration whose every retry failed before its first attempt (the last iteration of a
    ``regularization_exhausted`` step without any record) adds its retry 0 to ``unseen``."""
    trials = _located(record["trials"])

    # A round that searched again with the projected contact tangent climbs a second ladder with the same retries.
    def slot(entry):
        return entry["iteration"], entry.get("tangent", "signed"), entry["retry"]

    attempts = {slot(a): a for a in record["attempts"]}
    accepted = {slot(t) for t in trials if t.get("accepted")}
    groups = defaultdict(list)
    for t in trials:
        groups[slot(t)].append(t)
    last = defaultdict(int)
    for iteration, tangent, retry in [*attempts, *(slot(t) for t in trials)]:
        last[iteration, tangent] = max(last[iteration, tangent], retry)
    causes = []
    for iteration, tangent in sorted(last):
        for retry in range(last[iteration, tangent] + 1):
            key = (iteration, tangent, retry)
            if key in accepted:
                continue
            attempt = attempts.get(key)
            if attempt is None:
                causes.append("factor")
            elif attempt.get("status") in NONPOSITIVE:
                causes.append("pcg_nonpositive")
            elif attempt.get("failure_reason") == "direction_posterior":
                causes.append("direction_posterior")
            elif attempt.get("failure_reason"):
                causes.append("linear_other")
            elif not groups.get(key):
                causes.append("domain")
            else:
                causes.append("line_search_jump" if energy_step(groups[key]) else "line_search")
    unseen = record["retries"] - sum(last.values())
    if unseen < 0:
        raise ValueError(
            f"step {record['step']}: {record['retries']} regularization retries counted, {sum(last.values())} recorded"
        )
    if record.get("status") == "regularization_exhausted" and not any(i == record.get("newton") for i, _ in last):
        unseen += 1
    causes += ["unseen"] * unseen
    return Counter(causes)


def _above_noise(trial):
    change, noise = trial.get("energy_change"), trial.get("energy_noise")
    return change is not None and noise is not None and abs(change) > JUMP_NOISE * noise


def energy_step(trials):
    """Whether a failed line search met an energy step: the energy change of its two smallest-alpha trials is above
    rounding, of one sign and does not shrink with alpha (a step up, or a step down the acceptance still refused)."""
    trials = sorted((t for t in trials if t.get("alpha") is not None), key=lambda t: -t["alpha"])
    if len(trials) < 2:
        return False
    last, previous = trials[-1], trials[-2]
    if not (_above_noise(last) and _above_noise(previous)):
        return False
    a, b = last["energy_change"], previous["energy_change"]
    return (a > 0) == (b > 0) and abs(a) >= PLATEAU * abs(b)


def rescues(record):
    """(iteration, accepted retry, whether a trial was accepted in an earlier iteration) for every iteration in which
    a retry above 0 was accepted after a line search of that iteration met an energy step."""
    trials = _located(record["trials"])
    # A projected ladder (see ``retry_causes``) is a ladder of its own.
    groups = defaultdict(list)
    for t in trials:
        groups[(t["iteration"], t.get("tangent", "signed"), t["retry"])].append(t)
    found = []
    for iteration, tangent in sorted({(i, g) for i, g, _ in groups}):
        accepted = [
            r
            for (i, g, r), ts in groups.items()
            if (i, g) == (iteration, tangent) and any(t.get("accepted") for t in ts)
        ]
        if not accepted or min(accepted) == 0:
            continue
        retry = min(accepted)
        ladder = (groups[(iteration, tangent, r)] for r in range(retry) if (iteration, tangent, r) in groups)
        if any(energy_step(trials_of_retry) for trials_of_retry in ladder):
            earlier = any(t.get("accepted") for t in trials if t["iteration"] < iteration)
            found.append((iteration, retry, earlier))
    return found


def switch_cycle(record):
    """Whether the step's full-step trials cross an energy step back and forth (see the module notes)."""
    first = {}
    for t in _located(record["trials"]):
        first.setdefault(t["iteration"], t)
    changes = [t["energy_change"] for _, t in sorted(first.items()) if t.get("alpha") == 1.0 and _above_noise(t)]
    if len(changes) < CYCLE:
        return False
    sizes = [abs(c) for c in changes]
    flips = sum((a > 0) != (b > 0) for a, b in itertools.pairwise(changes))
    return max(sizes) <= CYCLE_SPREAD * min(sizes) and 2 * flips >= len(changes) - 1


def stagnant(record):
    """Whether the step's last ``STAGNATION`` accepted trials improved neither best energy nor best merit."""
    accepted = [t for t in _located(record["trials"]) if t.get("accepted")]
    tail = accepted[-STAGNATION:]
    return len(tail) == STAGNATION and not any(t.get("improved") for t in tail)


def check_record(report):
    """Refuse a record of another schema or a window that did not run all its steps."""
    if report.get("schema") != SCHEMA:
        raise ValueError(f"record schema {report.get('schema')!r} is not {SCHEMA!r}")
    missing = [k for k in ("identity", "expected_steps", "records", "source_unchanged") if k not in report]
    if missing:
        raise ValueError(f"record lacks {missing}")
    if report["source_unchanged"] is not True:
        raise ValueError("the checkout's sources changed while the window ran")
    if len(report["records"]) != report["expected_steps"]:
        last = report["records"][-1]["publication"] if report["records"] else None
        raise ValueError(
            f"{len(report['records'])} of {report['expected_steps']} window steps recorded (last: {last}); "
            "a truncated window has no time shares"
        )


def classify(report, record_sha256=None):
    """Per stopped step: failed-retry causes and the main cause; per cause: steps and time."""
    check_record(report)
    records = report["records"]
    total = sum(r["seconds"] for r in records)
    steps, primary, weighted, counts = [], Counter(), Counter(), Counter()
    by_publication = defaultdict(Counter)
    rescued = {"after_acceptance": [], "before_acceptance": []}
    for record in records:
        causes = retry_causes(record)
        by_publication[record["publication"]].update(causes)
        for iteration, retry, earlier in rescues(record):
            key = "after_acceptance" if earlier else "before_acceptance"
            rescued[key].append(
                {"step": record["step"], "publication": record["publication"], "iteration": iteration, "retry": retry}
            )
        if record["publication"] != "STOPPED_ACCEPTED":
            continue
        if causes:
            main = max(CAUSES, key=lambda c: (causes[c], -CAUSES.index(c)))
            failed = sum(causes.values())
            for cause, count in causes.items():
                weighted[cause] += record["seconds"] * count / failed
        else:
            main = "switch_cycle" if switch_cycle(record) else "stagnation" if stagnant(record) else "other"
            weighted[main] += record["seconds"]
        primary[main] += record["seconds"]
        counts[main] += 1
        steps.append(
            {
                "step": record["step"],
                "seconds": record["seconds"],
                "status": record["status"],
                "newton": record["newton"],
                "trials": len(record["trials"]),
                "retries": record["retries"],
                "causes": dict(causes),
                "main": main,
            }
        )
    stopped = sum(s["seconds"] for s in steps)
    names = [*CAUSES, "switch_cycle", "stagnation", "other"]
    found = report["identity"]
    return {
        "schema": SCHEMA,
        "record_sha256": record_sha256,
        "identity": found,
        "tool_sha256": found.get("tool_sha256"),
        "source_unchanged": report["source_unchanged"],
        "case": report.get("case"),
        # A pr short E2E case's own verdict (PASS or FAIL on its gates); its steps are complete either way.
        "pr_case_status": report.get("pr_case_status"),
        "precision": report.get("precision"),
        "timing": report.get("timing", {"source": "audit run"}),
        "steps": len(records),
        "seconds": total,
        "stopped_steps": len(steps),
        "stopped_seconds": stopped,
        "stopped_share": stopped / total if total else None,
        "causes": {
            name: {
                "main_steps": counts[name],
                "primary_seconds": primary[name],
                "primary_share": primary[name] / total if total else None,
                "weighted_seconds": weighted[name],
                "weighted_share": weighted[name] / total if total else None,
            }
            for name in names
        },
        "retry_causes_by_publication": {k: dict(v) for k, v in sorted(by_publication.items())},
        "rescues": rescued,
        "evaluation_failures": sum(len(r["trials"]) - len(_located(r["trials"])) for r in records),
        "domain_rejections": sum(r["line_search_iterations"] - len(r["trials"]) for r in records),
        "stopped": steps,
    }


def _plain(value):
    """JSON for NumPy scalars in the Stats records (trial alpha and energies are in solver precision)."""
    if hasattr(value, "item") and getattr(value, "shape", None) == ():
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    case = r.add_mutually_exclusive_group(required=True)
    case.add_argument("--case")
    case.add_argument("--pr-case")
    r.add_argument("--precision", choices=("fp32", "fp64"))
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--timing", type=Path, nargs="+", default=[])
    c = sub.add_parser("classify")
    c.add_argument("record", type=Path)
    c.add_argument("--timing", type=Path, nargs="+", default=[])
    c.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if (args.case is not None) != (args.precision is not None):
            parser.error("--case needs --precision; --pr-case takes the case's own precision")
        report = run_audit(args.case, args.precision, args.device, pr_case=args.pr_case)
        if args.timing:
            apply_timing(report, args.timing)
        args.output.write_text(json.dumps(report, indent=1, default=_plain) + "\n")
        summary = classify(report, sha256(args.output))
    else:
        report = json.loads(args.record.read_text())
        if args.timing:
            apply_timing(report, args.timing)
        summary = classify(report, sha256(args.record))
    if getattr(args, "output", None) and args.command == "classify":
        args.output.write_text(json.dumps(summary, indent=1, default=_plain) + "\n")
    print(json.dumps({k: summary[k] for k in ("stopped_steps", "stopped_share", "causes")}, indent=1, default=_plain))
    return 0


if __name__ == "__main__":
    sys.exit(main())
