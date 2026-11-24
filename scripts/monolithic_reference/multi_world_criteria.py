# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Offline verdict of a multi-world run against its single-world references.

    python -m scripts.monolithic_reference.multi_world_criteria <directory> [--gates <file>]

``<directory>`` holds the records of one precision written by
``run_multi_world`` and, for the recorded Sharpa grasp, by ``run_regression``:

    batch/                 the batch run
    solo-w<k>/             world k alone, same steps and reset plan
    regression-sharpa/     the existing single-world case with its recording kept

Four conditions are judged per world and written to ``criteria.json``:

1. gates    phases A and B together satisfy the frozen physical gates of the
            scene: hard failures and the stopped fraction over the steps of
            both phases, det F and penetration on every published step.
            Counts and det F come from the batch; penetration is measured on
            the solo run and attributed through condition 2, so a world that
            fails condition 2 has no penetration verdict and fails. The grasp
            window, where a scene has one, is reported and not judged here.
2. solo     every step of phases A and B equals the solo run: state digest,
            force generation, publication, status and iteration counts.
3. reset    a reset world replays its first steps: phase B equals phase A
            step for step, the force generation excepted. The force
            generation counts solver steps: it is checked to advance by one
            per step and to stay put on a rolled-back step.
4. scene    no contact overflow; for world 0, phase A of the solo run equals
            the regression recording frame for frame.

"State" is coordinates, rates, integration history and published forces.
Identity arrays (configuration and layout digests, versions) differ by design
between a batch and a single world; their equality is reported and not judged.

The per-step comparison covers what the run recorder writes: the publication,
the status and the iteration totals of the step. Contact candidate and factor
counts per world are not recorded yet.

``verdict.json`` is PASS only when every condition holds for every world of
the fixture and the records are bound: complete, from one clean commit and one
precision, with the gate file and the world fixture equal to the files
committed at that commit, and judged by an unmodified checkout of that
commit. A missing input or a binding problem gives NOT_RUN.
"""

import argparse
import gzip
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from scripts.monolithic_reference import multi_world as mw
from scripts.monolithic_reference.physical_gates import GATES_PATH, evaluate_robot, load_gates
from scripts.monolithic_reference.run_multi_world import COUNTERS, digest

SOURCE = Path(__file__).resolve().parents[2]
SCHEMA = "monolithic-multi-world-criteria/v1"
SCENE_FIXTURES = {"sharpa-recorded-10mm": "scripts/monolithic_reference/fixtures/multi_world_sharpa_v1.json"}
JUDGE_FILES = ("multi_world_criteria.py", "multi_world.py", "run_multi_world.py", "physical_gates.py")
# Per-step quantities that must agree between a world in a batch and the world alone.
STEP_FIELDS = (
    "publication",
    "status",
    "converged",
    "rolled_back",
    "nonlinear_iterations",
    "line_search_iterations",
    "linear_iterations",
    "regularization_retries",
    "accepted_alpha",
    "lambda_value",
    "min_det_f",
)
PUBLICATIONS = ("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE")


def load_run(directory):
    """Read ``run.json`` and ``steps.jsonl.gz``; rows are keyed by world, then by (phase, step)."""
    directory = Path(directory)
    receipt = json.loads((directory / "run.json").read_text())
    rows = {world: {} for world in receipt["worlds"]}
    with gzip.open(directory / "steps.jsonl.gz", "rt") as log:
        for line in log:
            row = json.loads(line)
            for record in row["worlds"]:
                rows[record["world"]][(row["phase"], row["step"])] = record
    return {"receipt": receipt, "rows": rows, "directory": str(directory)}


def _fields(record):
    missing = [name for name in STEP_FIELDS if name not in record["stats"]]
    if missing:
        raise ValueError(f"Step record lacks {missing}")
    return {name: record["stats"][name] for name in STEP_FIELDS}


def _differs(a, b, *, generation=True):
    """Return what differs between two step records, or ``None``."""
    out = []
    if a["state"] != b["state"]:
        out.append("state")
    if generation and a["force_generation"] != b["force_generation"]:
        out.append("force_generation")
    fa, fb = _fields(a), _fields(b)
    out.extend(name for name in STEP_FIELDS if fa[name] != fb[name])
    return out or None


def _phase(rows, phase):
    return sorted(step for p, step in rows if p == phase)


def compare_runs(a, b, phases=("A", "B")):
    """Condition 2 for one world: rows ``a`` (batch) against rows ``b`` (solo)."""
    compared, identity = 0, True
    for phase in phases:
        steps, other = _phase(a, phase), _phase(b, phase)
        if steps != other:
            return {"passed": False, "reason": f"phase {phase} has {len(steps)} steps, the reference {len(other)}"}
        for step in steps:
            x, y = a[(phase, step)], b[(phase, step)]
            differing = _differs(x, y)
            if differing:
                return {"passed": False, "phase": phase, "first_step": step, "fields": differing}
            identity &= x["identity"] == y["identity"]
            compared += 1
    if not compared:
        return {"passed": None, "reason": "no steps"}
    return {"passed": True, "steps": compared, "identity_arrays_equal": identity}


def _all_steps(rows):
    """Keys of one world's rows in run order: phase A, then phase B."""
    return [("A", step) for step in _phase(rows, "A")] + [("B", step) for step in _phase(rows, "B")]


def check_gates(rows, receipt, solo_rows, solo_passed, gates):
    """Condition 1 for one world, with the frozen robot gates of the scene, over both phases.

    A gate needs a finite measurement on every published step. A missing or
    non-finite det F or penetration is no measurement: the gate then fails
    instead of being skipped by ``min`` or ``max``.
    """
    counts = {phase: dict.fromkeys(PUBLICATIONS, 0) for phase in ("A", "B")}
    det_f = []
    for key in _all_steps(rows):
        record = rows[key]
        publication = record["stats"]["publication"]
        if publication not in counts[key[0]]:
            raise ValueError(f"Unknown publication {publication!r}")
        counts[key[0]][publication] += 1
        if publication != "HARD_FAILURE":
            det_f.append(float(record["min_det_f"]))
    total = {name: counts["A"][name] + counts["B"][name] for name in PUBLICATIONS}
    planned = receipt["scene_steps"] + (receipt["reset_plan"]["replay_steps"] if receipt.get("reset_plan") else 0)
    minimum = min(det_f) if det_f and all(math.isfinite(v) for v in det_f) else None
    penetration, measured = None, "not run" if solo_passed is None else "not established"
    if solo_passed and solo_rows is not None:
        values = [
            solo_rows[key].get("penetration_m")
            for key in _all_steps(solo_rows)
            if solo_rows[key]["stats"]["publication"] != "HARD_FAILURE"
        ]
        if values and all(v is not None and math.isfinite(v) for v in values):
            penetration, measured = max(values), "measured on the solo run"
        else:
            measured = "not measured on every published step of the solo run"
    summary = {
        "complete": total["CONVERGED"] + total["STOPPED_ACCEPTED"] == planned,
        "counts": total,
        # Without a measurement the gate fails; the frozen limits themselves are never changed.
        "maximum_penetration_m": float("inf") if penetration is None else penetration,
        "minimum_det_f": float("-inf") if minimum is None else minimum,
    }
    result = evaluate_robot(summary, gates)
    failures, passed = result["failures"], result["status"] == "PASS"
    if solo_passed is None:
        # No solo run to measure penetration on: the other gates can still fail, but they cannot pass alone.
        failures = [name for name in failures if name != "penetration"]
        passed = False if failures else None
    return {
        "passed": passed,
        "failures": failures,
        "counts": total,
        "counts_by_phase": counts,
        "planned_steps": planned,
        "stopped_fraction": total["STOPPED_ACCEPTED"] / max(sum(total.values()), 1),
        "minimum_det_f": minimum,
        "det_f": "measured" if minimum is not None else "not finite on every published step",
        "maximum_penetration_m": penetration,
        "penetration": measured,
    }


def check_reset(rows, world, plan):
    """Condition 3 for one world: the replay of a reset world, and the force generation of every world."""
    a, b = _phase(rows, "A"), _phase(rows, "B")
    result = {"reset": world in plan["worlds"]}
    if len(b) != plan["replay_steps"]:
        return {**result, "passed": None, "reason": f"phase B has {len(b)} of {plan['replay_steps']} steps"}
    if result["reset"]:
        for step in b:
            replay, first = rows[("B", step)], rows[("A", step)]
            differing = _differs(replay, first, generation=False) or []
            if replay["identity"] != first["identity"]:
                # Inside one run the identity arrays cannot change.
                differing.append("identity")
            if differing:
                return {**result, "passed": False, "first_step": step, "fields": differing}
    # The published generation is the solver's step count: +1 per step, unchanged by a rolled-back step,
    # so the first publication after k rolled-back steps is k + 1 above the last one.
    previous, pending = None, 0
    for phase, step in [("A", s) for s in a] + [("B", s) for s in b]:
        record = rows[(phase, step)]
        current = record["force_generation"]
        pending += 1
        if record["stats"]["publication"] == "HARD_FAILURE":
            expected = previous
        else:
            expected = None if previous is None else [value + pending for value in previous]
            pending = 0
        if expected is not None and current != expected:
            return {**result, "passed": False, "phase": phase, "first_step": step, "fields": list(COUNTERS)}
        previous = current
    return {**result, "passed": True, "steps": len(b)}


def recording_digests(recording):
    """Per-step state and identity digests of a ``run_regression`` recording, as ``run_multi_world`` writes them."""
    recording = Path(recording)
    index = json.loads((recording / "trajectory-index.json").read_text())
    out = {}
    for chunk in index["chunks"]:
        path = recording / chunk["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != chunk["sha256"]:
            raise ValueError(f"{path} does not match the recording index")
        with np.load(path, allow_pickle=False) as frames:
            names = {name.removeprefix("history."): name for name in frames.files if not name.startswith("frame_")}
            classes = {name: mw.state_class(name, 1) for name in names}
            numeric = sorted(n for n in names if classes[n] != "identity" and n not in COUNTERS)
            identity = sorted(n for n in names if classes[n] == "identity")
            data = {name: frames[source] for name, source in names.items()}
            for k, step in enumerate(frames["frame_steps"]):
                frame = {name: value[k] for name, value in data.items()}
                out[int(step)] = {
                    "state": digest(frame, numeric),
                    "identity": digest(frame, identity),
                    "force_generation": [int(v) for v in frame["force_generation"].reshape(-1)],
                    "publication": str(frames["frame_publication"][k]),
                }
    return out


def check_scene(rows, world, solo_rows, regression):
    """Condition 4 for one world: no overflow; world 0 alone equals the regression recording."""
    overflow = [
        [phase, step]
        for (phase, step), record in sorted(rows.items())
        if "CONTACT_OVERFLOW" in record["stats"]["status"]
    ]
    result = {"overflow_steps": overflow}
    if overflow:
        return {**result, "passed": False}
    if world != 0:
        return {**result, "passed": True}
    if regression is None or solo_rows is None:
        return {**result, "passed": None, "reason": "no regression recording or no solo run of world 0"}
    steps = _phase(solo_rows, "A")
    missing = [step for step in steps if step not in regression]
    if missing:
        return {**result, "passed": None, "reason": f"the recording lacks {len(missing)} of {len(steps)} steps"}
    identity = True
    for step in steps:
        ours, theirs = solo_rows[("A", step)], regression[step]
        differing = [name for name in ("state", "force_generation") if ours[name] != theirs[name]]
        if ours["stats"]["publication"] != theirs["publication"]:
            differing.append("publication")
        if differing:
            return {**result, "passed": False, "first_step": step, "fields": differing}
        identity &= ours["identity"] == theirs["identity"]
    return {**result, "passed": True, "regression_steps": len(steps), "identity_arrays_equal": identity}


def _git(*command):
    try:
        return subprocess.check_output(
            ["git", "-C", str(SOURCE), *command], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def judge_identity():
    """Commit of the judging checkout and the uncommitted changes of the judge and its inputs."""
    files = [str(Path(__file__).parent / name) for name in JUDGE_FILES]
    files += [str(GATES_PATH), *(str(SOURCE / path) for path in SCENE_FIXTURES.values())]
    return {"commit": _git("rev-parse", "HEAD"), "file_status": _git("status", "--porcelain", "--", *files)}


def committed_blob(commit, path):
    """Bytes of a file as committed at ``commit``; ``None`` when the commit or the file is not in this checkout."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(SOURCE), "show", f"{commit}:{path}"], stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def _sha256(blob):
    return None if blob is None else hashlib.sha256(blob).hexdigest()


def binding_problems(receipt, judge, gates_path):
    """Problems that keep a verdict from being bound to one commit, its frozen gates and its world fixture."""
    problems = []
    commit = receipt["source_sha"]
    if Path(gates_path).resolve() != GATES_PATH.resolve():
        problems.append("gates are not the repository's frozen file")
    if judge["file_status"] != "":
        problems.append("the judge or its inputs have uncommitted changes")
    if judge["commit"] != commit:
        problems.append("the judge is not at the commit that ran")
    committed_gates = committed_blob(commit, str(GATES_PATH.relative_to(SOURCE)))
    if hashlib.sha256(Path(gates_path).read_bytes()).hexdigest() != _sha256(committed_gates):
        problems.append("gates differ from the file committed at the commit that ran")
    worlds, plan = receipt["worlds"], receipt.get("reset_plan")
    path = SCENE_FIXTURES.get(receipt["scene"])
    blob = None if path is None else committed_blob(commit, path)
    if path is None or receipt.get("fixture") != path:
        problems.append("the run did not use the scene's committed world fixture")
    elif blob is None or receipt["fixture_sha256"] != _sha256(blob):
        problems.append("the world fixture differs from the file committed at the commit that ran")
    else:
        # The fixture defines what a complete run is: every world, the reset plan and the scene length.
        fixture = json.loads(blob)
        if receipt.get("fixture_world_count") != len(fixture["worlds"]) or worlds != list(
            range(len(fixture["worlds"]))
        ):
            problems.append(f"the batch holds worlds {worlds}, not all {len(fixture['worlds'])} worlds of the fixture")
        if plan != fixture.get("reset_plan"):
            problems.append("the reset plan is not the plan of the committed world fixture")
        elif plan is not None and receipt["scene_steps"] != plan["after_step"]:
            problems.append("the reset does not follow the complete scene")
    if plan is not None and not set(plan["worlds"]) <= set(worlds):
        problems.append("the batch lacks worlds of the reset plan")
    return problems


def evaluate(directory, gates_path=GATES_PATH):
    directory, gates_path = Path(directory), Path(gates_path)
    criteria = {"schema": SCHEMA, "directory": str(directory), "worlds": {}}
    judge = judge_identity()
    criteria["judged_by"] = {
        "checkout": str(SOURCE),
        **judge,
        "criteria_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gates_path": str(gates_path),
        "gates_sha256": hashlib.sha256(gates_path.read_bytes()).hexdigest(),
        "gates_canonical": gates_path.resolve() == GATES_PATH.resolve(),
    }
    if not (directory / "batch/run.json").is_file():
        criteria["binding_problems"] = ["no batch run"]
        return criteria, {"schema": SCHEMA, "verdict": "NOT_RUN", "reasons": ["no batch run"]}
    batch = load_run(directory / "batch")
    receipt = batch["receipt"]
    scene, worlds = receipt["scene"], receipt["worlds"]
    binding = binding_problems(receipt, judge, gates_path)
    all_gates = load_gates(gates_path, allow_proposed=True)
    if all_gates["status"] != "FROZEN":
        binding.append("gates are not frozen")
    if scene not in all_gates["robot"]:
        raise ValueError(f"No physical gates for scene {scene!r}")
    solos = {w: load_run(directory / f"solo-w{w}") for w in worlds if (directory / f"solo-w{w}/run.json").is_file()}
    for world in [w for w, run in solos.items() if run["receipt"]["worlds"] != [w]]:
        # A run of other worlds under this name (a copy of the batch, say) is no reference for world w.
        binding.append(f"solo-w{world} holds worlds {solos.pop(world)['receipt']['worlds']}, not world {world} alone")
    runs = {"batch": receipt, **{f"solo-w{w}": run["receipt"] for w, run in solos.items()}}
    for name, run in runs.items():
        if run["status"] != "COMPLETE":
            binding.append(f"{name} is {run['status']}")
        if run["tracked_changes"]:
            binding.append(f"{name} ran with tracked changes")
        for key in (
            "source_sha",
            "precision",
            "scene",
            "fixture",
            "fixture_sha256",
            "tools_sha256",
            "reset_plan",
            "input_manifest_sha256",
        ):
            # ``get``: a record written by an earlier recorder lacks newer keys and is then unbound, not an error.
            if run.get(key) != receipt.get(key):
                binding.append(f"{name} differs from the batch in {key}")
    if not isinstance(receipt.get("input_manifest_sha256"), str):
        binding.append("the batch did not record the frozen input manifest")
    regression, regression_dir = None, None
    recordings = sorted((directory / "regression-sharpa").glob("**/recording/trajectory-index.json"))
    if len(recordings) == 1:
        regression_dir = recordings[0].parent
        regression = recording_digests(regression_dir)
        case = json.loads((regression_dir.parent / "receipt.json").read_text())
        if case.get("commit") != receipt["source_sha"] or case.get("precision") != receipt["precision"]:
            binding.append("the regression recording is from another commit or precision")
        if case.get("input_manifest_sha256") != receipt["input_manifest_sha256"]:
            binding.append("the regression recording used other frozen inputs")
    elif recordings:
        binding.append("more than one regression recording")
    criteria["runs"] = {name: {k: run[k] for k in ("status", "source_sha", "precision")} for name, run in runs.items()}
    criteria["regression_recording"] = None if regression_dir is None else str(regression_dir)
    plan = receipt.get("reset_plan")
    for world in worlds:
        rows = batch["rows"][world]
        solo = solos[world]["rows"][world] if world in solos else None
        against_solo = {"passed": None, "reason": "no solo run"} if solo is None else compare_runs(rows, solo)
        criteria["worlds"][str(world)] = {
            "gates": check_gates(rows, receipt, solo, against_solo["passed"], all_gates["robot"][scene]),
            "solo": against_solo,
            "reset": {"passed": None, "reason": "no reset plan"} if plan is None else check_reset(rows, world, plan),
            "scene": check_scene(rows, world, solo, regression),
        }
    criteria["binding_problems"] = binding
    results = [c["passed"] for world in criteria["worlds"].values() for c in world.values()]
    failed = sorted(
        f"world {world}: {name}"
        for world, cs in criteria["worlds"].items()
        for name, c in cs.items()
        if c["passed"] is False
    )
    not_run = sorted(
        f"world {world}: {name}"
        for world, cs in criteria["worlds"].items()
        for name, c in cs.items()
        if c["passed"] is None
    )
    if failed:
        verdict = "FAIL"
    elif not_run or binding or not results:
        verdict = "NOT_RUN"
    else:
        verdict = "PASS"
    return criteria, {
        "schema": SCHEMA,
        "verdict": verdict,
        "scene": scene,
        "precision": receipt["precision"],
        "source_sha": receipt["source_sha"],
        "worlds": worlds,
        "failed": failed,
        "not_run": not_run,
        "binding_problems": binding,
        "judged_by": criteria["judged_by"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gates", type=Path, default=GATES_PATH, help="Diagnostic only: any other file cannot PASS")
    args = parser.parse_args(argv)
    criteria, verdict = evaluate(args.directory, args.gates)
    (args.directory / "criteria.json").write_text(json.dumps(criteria, indent=1) + "\n")
    (args.directory / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps({k: verdict[k] for k in ("verdict", "failed", "not_run", "binding_problems") if k in verdict}))
    return {"PASS": 0, "FAIL": 1}.get(verdict["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
