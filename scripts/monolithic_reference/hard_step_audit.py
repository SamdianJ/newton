# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Classify the stopped steps of a quick window and attribute their time (P10b W4-0).

    PYTHONPATH=<checkout> python -m scripts.monolithic_reference.hard_step_audit run --case CASE \\
        --precision fp32 --output RECORD.json [--timing SAMPLE.json ...]
    python -m scripts.monolithic_reference.hard_step_audit classify RECORD.json [--timing SAMPLE.json ...] \
        [--output SUMMARY.json]

``run`` steps the checkout's quick window from its frozen snapshot and records, per step, the publication, the
stop status and the per-attempt linear and line-search records of ``Stats.variational``. Step times are the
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
- ``linear_other``: any other linear failure.

Retries the step counted beyond the last recorded one (a trailing factor failure) are ``unseen``. A stopped step's
main cause is its most frequent failed-retry cause. A stopped step without failed retries is ``switch_cycle`` when
the full-step trials of at least ``CYCLE`` iterations change the energy by about the same amount (within a factor
``CYCLE_SPREAD``, above ``JUMP_NOISE`` times the allowance) with alternating signs in at least half of the
consecutive pairs (the iterate crosses an energy step back and forth); ``stagnation`` when its last
``STAGNATION`` accepted trials improved neither the best energy nor the best merit; else ``other``.
Times: a stopped step's whole time goes to its main cause (``primary``) and is also split over its failed retries
in proportion to their count (``weighted``).
"""

import argparse
import itertools
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = "p10b-hard-step-audit/1"
CAUSES = (
    "pcg_nonpositive",
    "direction_posterior",
    "line_search_jump",
    "line_search",
    "factor",
    "linear_other",
    "unseen",
)
#: An energy change this many rounding allowances above zero is not rounding.
JUMP_NOISE = 10.0
#: The last trial keeps at least this fraction of the previous trial's energy change: it did not shrink with alpha.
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
        "factor_failures": int(stats.factor_failure_count),
        "trials": [{k: t.get(k) for k in TRIAL_FIELDS} for t in v.get("trials", [])],
        "attempts": [
            {k: a.get(k) for k in ("iteration", "retry", "regularization", "iterations", "status", "failure_reason")}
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
    report["timing"] = {"source": "perf_sample", "samples": [str(p) for p in samples]}


def retry_causes(record):
    """Causes of the failed retries of one step, and the retries counted but not recorded."""
    attempts = {(a["iteration"], a["retry"]): a for a in record["attempts"]}
    accepted = {(t["iteration"], t["retry"]) for t in record["trials"] if t.get("accepted")}
    groups = defaultdict(list)
    for t in record["trials"]:
        groups[(t["iteration"], t["retry"])].append(t)
    last = defaultdict(int)
    for iteration, retry in [*attempts, *((t["iteration"], t["retry"]) for t in record["trials"])]:
        last[iteration] = max(last[iteration], retry)
    causes = []
    for iteration in sorted(last):
        for retry in range(last[iteration] + 1):
            key = (iteration, retry)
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
            else:
                causes.append("line_search_jump" if energy_step(groups.get(key, [])) else "line_search")
    unseen = record["retries"] - sum(last.values())
    if unseen < 0:
        raise ValueError(
            f"step {record['step']}: {record['retries']} regularization retries counted, {sum(last.values())} recorded"
        )
    causes += ["unseen"] * unseen
    return Counter(causes)


def _above_noise(trial):
    change, noise = trial.get("energy_change"), trial.get("energy_noise")
    return change is not None and noise is not None and abs(change) > JUMP_NOISE * noise


def energy_step(trials):
    """Whether a failed line search met an energy step: the smallest trials' increase does not shrink with alpha."""
    if len(trials) < 2:
        return False
    last, previous = trials[-1], trials[-2]
    return (
        _above_noise(last)
        and last["energy_change"] > 0
        and last["energy_change"] >= PLATEAU * previous["energy_change"]
    )


def switch_cycle(record):
    """Whether the step's full-step trials cross an energy step back and forth (see the module notes)."""
    first = {}
    for t in record["trials"]:
        first.setdefault(t["iteration"], t)
    changes = [t["energy_change"] for _, t in sorted(first.items()) if t.get("alpha") == 1.0 and _above_noise(t)]
    if len(changes) < CYCLE:
        return False
    sizes = [abs(c) for c in changes]
    flips = sum((a > 0) != (b > 0) for a, b in itertools.pairwise(changes))
    return max(sizes) <= CYCLE_SPREAD * min(sizes) and 2 * flips >= len(changes) - 1


def stagnant(record):
    """Whether the step's last ``STAGNATION`` accepted trials improved neither best energy nor best merit."""
    accepted = [t for t in record["trials"] if t.get("accepted")]
    tail = accepted[-STAGNATION:]
    return len(tail) == STAGNATION and not any(t.get("improved") for t in tail)


def classify(report):
    """Per stopped step: failed-retry causes and the main cause; per cause: steps and time."""
    records = report["records"]
    total = sum(r["seconds"] for r in records)
    steps, primary, weighted, counts = [], Counter(), Counter(), Counter()
    for record in records:
        if record["publication"] != "STOPPED_ACCEPTED":
            continue
        causes = retry_causes(record)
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
    return {
        "schema": SCHEMA,
        "case": report.get("case"),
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
            if counts[name] or weighted[name]
        },
        "stopped": steps,
    }


def _plain(value):
    """JSON for NumPy scalars in the Stats records (trial alpha and energies are in solver precision)."""
    if hasattr(value, "item") and getattr(value, "shape", None) == ():
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def identity():
    import newton  # noqa: PLC0415

    root = Path(newton.__file__).resolve().parents[1]

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "newton_file": newton.__file__,
        "checkout_head": git("rev-parse", "HEAD"),
        "checkout_status": git("status", "--porcelain", "--untracked-files=no"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--timing", type=Path, nargs="+", default=[])
    c = sub.add_parser("classify")
    c.add_argument("record", type=Path)
    c.add_argument("--timing", type=Path, nargs="+", default=[])
    c.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        report = {"schema": SCHEMA, "identity": identity(), **collect(args.case, args.precision, args.device)}
        if args.timing:
            apply_timing(report, args.timing)
        args.output.write_text(json.dumps(report, indent=1, default=_plain) + "\n")
        summary = classify(report)
    else:
        report = json.loads(args.record.read_text())
        if args.timing:
            apply_timing(report, args.timing)
        summary = classify(report)
    if getattr(args, "output", None) and args.command == "classify":
        args.output.write_text(json.dumps(summary, indent=1, default=_plain) + "\n")
    print(json.dumps({k: summary[k] for k in ("stopped_steps", "stopped_share", "causes")}, indent=1, default=_plain))
    return 0


if __name__ == "__main__":
    sys.exit(main())
