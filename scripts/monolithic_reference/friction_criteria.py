# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Offline criteria and verdicts for the P9f friction E2E runs.

    python -m scripts.monolithic_reference.friction_criteria --gates <gates.json> [--control <dir>] <run_dir>

Scenes: E1 cable hitch self-lock (``cable_hitch``), E2 per-pair friction on an
incline, E3 torsional and rolling friction. A run directory holds
``manifest.json`` and the per-step arrays it names (``records``):

- every scene: ``t`` (published times from 0, one more than steps), ``h``,
  ``status`` (0 CONVERGED, 1 STOPPED_ACCEPTED), ``newton_iterations``,
  ``linear_iterations``, ``predictor_fallbacks``;
- E1: ``positions``, ``grips``, ``loads``, ``contact_y`` (``cable_hitch``);
- E2: ``downhill_m`` and ``clearance_m``, one column per recipe group;
- E3: ``spin_rate`` (spin cases) or ``downhill_m`` (roll and incline cases),
  and ``clearance_m``.

The verdict is REFUSED when the record cannot be trusted as a record of what
ran (no or dirty git status, source changed during the run, a recipe or method
copy that differs from the one the run hashed, Newton imported from another
tree). Otherwise every gate check is PASS, FAIL or NOT_RUN: a missing value
fails, a PENDING limit is NOT_RUN. A run that is not an acceptance run (recipe,
method or gates not FROZEN as committed at the run's commit, an evaluator at
another commit, a commit off the acceptance branch, FP64, CPU or no CUDA
graph) is DIAGNOSTIC whatever the gates say; ``gate_outcome`` keeps their
result.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from scripts.monolithic_reference.floating_hand_criteria import _git, committed_fixture, evaluator_identity

FIXTURE_DIR = "scripts/monolithic_reference/fixtures/"
GATES = "friction_gates_frozen_v1.json"
METHOD = "friction_method_frozen_v1.json"
RECIPES = {
    "E1": "friction_e1_hitch_v1.json",
    "E2": "friction_e2_incline_v1.json",
    "E3": "friction_e3_spin_roll_v1.json",
}
ACCEPTANCE = {"precision": "fp32", "use_cuda_graph": True, "pcg_mode": "production", "max_time_s": None, "mounts": []}
CHECK_KEYS = frozenset({"metric", "op", "limit", "scale_of", "factor", "offset", "note"})
OPS = frozenset({"<=", ">=", "<", ">", "==", "within"})
TIME_TOL = 1e-9


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_run(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    arrays = {}
    if manifest.get("records"):
        with np.load(run_dir / manifest["records"]) as data:
            arrays = {key: data[key] for key in data.files}
    return manifest, arrays


# ---------------------------------------------------------------------------
# Bindings
# ---------------------------------------------------------------------------


def record_problems(manifest):
    """Why the record is not a trustworthy record of what ran: each one refuses the verdict."""
    problems = []
    status = manifest.get("git_status")
    if status is None:
        problems.append("the manifest records no git status")
    elif status:
        problems.append("the run's worktree had uncommitted changes")
    if manifest.get("source_sha_end") != manifest.get("source_sha") or manifest.get("git_status_end") != status:
        problems.append("the commit or the worktree status changed during the run")
    if manifest.get("source_files_changed_during_run") is None:
        problems.append("the manifest does not record whether source files changed during the run")
    elif manifest["source_files_changed_during_run"]:
        problems.append(f"source files changed during the run: {manifest['source_files_changed_during_run']}")
    root = manifest.get("source_root")
    imported = (manifest.get("environment") or {}).get("newton")
    if not root or not imported or not Path(imported).resolve().is_relative_to(Path(root).resolve()):
        problems.append(f"Newton was imported from {imported!r}, not from the run's worktree {root!r}")
    for kind in ("recipe", "method"):
        name, digest = manifest.get(kind), manifest.get(f"{kind}_sha256")
        if not root or not name or not digest:
            problems.append(f"the manifest does not identify its {kind}")
            continue
        path = Path(root) / name
        if not path.is_file():
            problems.append(f"the {kind} {name} is missing from {root}")
        elif _sha256(path) != digest:
            problems.append(f"the {kind} {name} differs from the copy the run hashed")
    return problems


def _on_branch(commit, branch):
    try:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, branch],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            check=True,
        )
    except (subprocess.CalledProcessError, OSError):
        return False
    return True


def acceptance_problems(manifest, gates, *, gates_sha256, evaluator):
    """Why a trustworthy run is not an acceptance run: each one makes the verdict DIAGNOSTIC."""
    problems = []
    commit, scene = manifest.get("source_sha"), manifest.get("scene")
    expected = {"recipe": RECIPES.get(scene), "method": METHOD}
    for kind, name in expected.items():
        recorded = manifest.get(kind) or ""
        if name is None or recorded != FIXTURE_DIR + name:
            problems.append(f"the {kind} is {recorded!r}, not {FIXTURE_DIR}{name}")
            continue
        try:
            digest, committed = committed_fixture(name, commit)
        except ValueError as error:
            problems.append(str(error))
            continue
        if manifest.get(f"{kind}_sha256") != digest:
            problems.append(f"the {kind} is not {name} as committed at {commit}")
        if committed.get("status") != "FROZEN":
            problems.append(f"{name} at {commit} has status {committed.get('status')!r}, not FROZEN")
    try:
        digest, committed = committed_fixture(GATES, commit)
        if gates_sha256 != digest:
            problems.append(f"the gates are not {GATES} as committed at {commit}")
        if committed.get("status") != "FROZEN":
            problems.append(f"{GATES} at {commit} has status {committed.get('status')!r}, not FROZEN")
    except ValueError as error:
        problems.append(str(error))
    if gates.get("status") != "FROZEN":
        problems.append(f"the gates have status {gates.get('status')!r}, not FROZEN")
    if evaluator.get("head") != commit:
        problems.append(f"the evaluator checkout is at {evaluator.get('head')}, not the run's {commit}")
    if evaluator.get("git_status"):
        problems.append("the evaluator checkout has uncommitted changes")
    branch = gates.get("acceptance_branch")
    if not branch or not commit or not _on_branch(commit, branch):
        problems.append(f"the run's commit {commit} is not on the acceptance branch {branch!r}")
    configuration = manifest.get("configuration") or {}
    for key, value in ACCEPTANCE.items():
        if configuration.get(key) != value:
            problems.append(f"{key} is {configuration.get(key)!r}, not {value!r}")
    if not str(configuration.get("device", "")).startswith("cuda"):
        problems.append(f"device {configuration.get('device')!r} is not CUDA")
    return problems


def control_problems(manifest, control, recipe, allowed):
    """Why ``control`` is not this run's negative control: same commit, recipe, method and settings."""
    problems = []
    if control.get("git_status") is None or control.get("git_status"):
        problems.append("the control run had uncommitted changes or no recorded git status")
    for key in ("source_sha", "recipe_sha256", "method_sha256", "configuration", "scene"):
        if control.get(key) != manifest.get(key):
            problems.append(f"the control run's {key} differs")
    cases = recipe.get("cases", {})
    mine, other = cases.get(manifest.get("case")), cases.get(control.get("case"))
    if mine is None or other is None or control.get("case") == manifest.get("case"):
        problems.append(f"the control case {control.get('case')!r} is not another case of the recipe")
    else:
        differing = sorted(k for k in set(mine) | set(other) if mine.get(k) != other.get(k))
        extra = [k for k in differing if k not in allowed]
        if extra:
            problems.append(f"the control case differs in {extra}, beyond {sorted(allowed)}")
        if not differing:
            problems.append("the control case does not differ from the run's case")
    return problems


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------


def step_metrics(manifest, arrays, recipe):
    """Completeness of the published window and the step-status counts."""
    t, h, status = (arrays.get(k) for k in ("t", "h", "status"))
    out = {"run_status": manifest.get("status"), "error": manifest.get("error")}
    counts = manifest.get("counts") or {}
    out["rollbacks"] = len(manifest.get("rollbacks") or [])
    if t is None or h is None or status is None or len(t) < 2:
        out["window_complete"] = False
        out["window_problem"] = "no published steps"
        return out
    end = manifest.get("planned_end_s")
    dt_max = recipe["geometry"]["dt_s"] if "geometry" in recipe else recipe["dt_s"]
    problems = []
    if abs(float(t[0])) > TIME_TOL:
        problems.append(f"the record starts at {t[0]} s, not 0")
    if np.any(np.diff(t) <= 0):
        problems.append("published times are not strictly increasing")
    if end is None or abs(float(t[-1]) - end) > TIME_TOL:
        problems.append(f"the record ends at {t[-1]} s, not at the planned {end} s")
    if len(h) != len(t) - 1 or len(status) != len(h):
        problems.append("step arrays do not match the published times")
    elif np.max(np.abs(np.cumsum(h) - (t[1:] - t[0]))) > TIME_TOL * len(h):
        problems.append("the step sizes do not add up to the published times")
    elif float(np.max(h)) > dt_max + TIME_TOL:
        problems.append(f"a published step of {float(np.max(h))} s exceeds the recipe step {dt_max} s")
    if len(status) == len(h):
        if counts.get("CONVERGED") != int(np.sum(status == 0)) or counts.get("STOPPED_ACCEPTED") != int(
            np.sum(status == 1)
        ):
            problems.append("the manifest counts disagree with the per-step status")
    for row in manifest.get("rollbacks") or []:
        if not row.get("reason") or not row.get("h"):
            problems.append(f"a rollback record has no reason or step size: {row}")
            break
    out["window_complete"] = not problems and manifest.get("status") == "COMPLETE"
    out["window_problem"] = "; ".join(problems) or None
    published = len(status)
    out["published_steps"] = published
    out["stopped_fraction"] = float(np.sum(status == 1)) / published
    out["newton_iterations_mean"] = (
        float(np.mean(arrays["newton_iterations"])) if "newton_iterations" in arrays else None
    )
    out["predictor_fallbacks"] = int(np.sum(arrays["predictor_fallbacks"])) if "predictor_fallbacks" in arrays else None
    return out


def evaluate_e1(arrays):
    from scripts.monolithic_reference.cable_hitch_criteria import evaluate_hitch  # noqa: PLC0415
    from scripts.monolithic_reference.cable_hitch_fixture import LockingHitch  # noqa: PLC0415

    return evaluate_hitch(
        LockingHitch(), arrays["t"], arrays["positions"], arrays["grips"], arrays["loads"], arrays["contact_y"]
    )


def _quadratic_acceleration(t, x):
    """Twice the leading coefficient of the least-squares quadratic through (t, x)."""
    return float(2.0 * np.polyfit(t, x, 2)[0])


def evaluate_e2(arrays, recipe, method):
    """Per group: creep of the sticking groups, fitted acceleration of the sliding ones, penetration."""
    t, downhill, clearance = arrays["t"], arrays["downhill_m"], arrays["clearance_m"]
    theta = np.radians(recipe["incline"]["angle_deg"])
    g, v_s = recipe["gravity_m_per_s2"], method["friction_velocity_scale"]
    start, end = recipe["fit_window_s"]
    window = (t >= start - TIME_TOL) & (t <= end + TIME_TOL)
    groups = {}
    for column, group in enumerate(recipe["groups"]):
        mu, x = group["mu"], downhill[:, column].astype(np.float64)
        expect = "stick" if mu > np.tan(theta) else "slide"
        if group["expect"] != expect:
            raise ValueError(f"E2 group {group['name']}: mu {mu} at {recipe['incline']['angle_deg']} deg must {expect}")
        out = {"expect": expect, "penetration_m": float(max(0.0, -np.min(clearance[:, column])))}
        if expect == "stick":
            creep_speed = v_s * (1.0 - np.sqrt(1.0 - np.tan(theta) / mu))
            out["creep_m"] = float(np.max(np.abs(x[window] - x[window][0])))
            out["creep_analytic_m"] = float(creep_speed * (t[window][-1] - t[window][0]))
        else:
            analytic = g * (np.sin(theta) - mu * np.cos(theta))
            fitted = _quadratic_acceleration(t[window], x[window])
            out.update(acceleration=fitted, acceleration_analytic=float(analytic))
            out["acceleration_relative_error"] = abs(fitted - analytic) / abs(analytic)
        groups[group["name"]] = out
    return {"groups": groups}


def _linear_rate(t, x):
    return float(-np.polyfit(t, x, 1)[0])


def evaluate_e3(arrays, recipe, method, case):
    """Spin, roll and incline cases of E3 against their analytic rates; omega_s from the method."""
    spec = recipe["cases"][case]
    body, kind = recipe["bodies"][spec["body"]], spec["kind"]
    t, clearance = arrays["t"], arrays["clearance_m"]
    g, omega_s = recipe["gravity_m_per_s2"], method.get("angular_friction_velocity_scale")
    mass, radius = body["mass_kg"], body["radius_m"]
    theta = np.radians(spec.get("incline_deg", 0.0))
    normal = mass * g * np.cos(theta)
    start, end = spec["fit_window_s"]
    window = (t >= start - TIME_TOL) & (t <= end + TIME_TOL)
    out = {"kind": kind, "penetration_m": float(max(0.0, -np.min(clearance)))}
    if kind == "spin":
        omega = arrays["spin_rate"].astype(np.float64)
        inertia = body["spin_inertia_kg_m2"]
        torque = normal * (spec["mu_torsional_m"] + body.get("face_lever_factor", 0.0) * spec["mu"] * radius)
        out["relative_change"] = abs(omega[-1] - omega[0]) / abs(omega[0])
        if torque > 0:
            out["deceleration_analytic"] = torque / inertia
            if omega_s is None:
                out["omega_s"] = None
            else:
                fit = window & (omega >= spec["fit_floor_factor"] * omega_s)
                out["deceleration"] = _linear_rate(t[fit], omega[fit])
                out["deceleration_relative_error"] = abs(out["deceleration"] - torque / inertia) / (torque / inertia)
                stopped = np.flatnonzero(omega <= omega_s)
                analytic = inertia * (omega[0] - omega_s) / torque
                out["stop_time_s"] = float(t[stopped[0]]) if len(stopped) else None
                out["stop_time_analytic_s"] = float(analytic)
                if len(stopped):
                    out["stop_time_relative_error"] = abs(float(t[stopped[0]]) - analytic) / analytic
        return out
    x = arrays["downhill_m"].astype(np.float64)
    rolling = body["roll_inertia_kg_m2"] + mass * radius * radius
    resist = spec["mu_rolling_m"] * normal * radius
    drive = mass * g * np.sin(theta) * radius * radius
    speed = np.gradient(x, t)
    out["relative_change"] = abs(speed[-1] - speed[0]) / abs(speed[0]) if abs(speed[0]) > 0 else None
    if kind == "roll" or (kind == "incline" and drive > resist):
        analytic = (drive - resist) / rolling if kind == "incline" else -resist / rolling
        out["acceleration_analytic"] = float(analytic)
        if analytic != 0:
            out["acceleration"] = _quadratic_acceleration(t[window], x[window])
            out["acceleration_relative_error"] = abs(out["acceleration"] - analytic) / abs(analytic)
    elif kind == "incline":
        if omega_s is None:
            out["omega_s"] = None
        else:
            creep_omega = omega_s * (1.0 - np.sqrt(1.0 - drive / resist))
            out["creep_m"] = float(np.max(np.abs(x[window] - x[window][0])))
            out["creep_analytic_m"] = float(creep_omega * radius * (t[window][-1] - t[window][0]))
    return out


def evaluate(manifest, arrays, recipe, method):
    """All measurements of one run; scene metrics only for a complete window."""
    metrics = {"steps": step_metrics(manifest, arrays, recipe)}
    if not metrics["steps"]["window_complete"]:
        return metrics
    scene = manifest["scene"]
    if scene == "E1":
        metrics["e1"] = evaluate_e1(arrays)
    elif scene == "E2":
        metrics["e2"] = evaluate_e2(arrays, recipe, method)
    elif scene == "E3":
        metrics["e3"] = evaluate_e3(arrays, recipe, method, manifest["case"])
    else:
        raise ValueError(f"Unknown friction scene {scene!r}")
    return metrics


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------


def _lookup(metrics, path):
    value = metrics
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def validate_gates(gates):
    """Reject gates the verdict cannot judge: unknown keys or ops, and PENDING limits in a FROZEN file."""
    if gates.get("status") not in ("FROZEN", "PROPOSED"):
        raise ValueError(f"Gates status {gates.get('status')!r} is neither FROZEN nor PROPOSED")
    for scene, spec in gates["scenes"].items():
        for case, case_spec in spec["cases"].items():
            unknown = set(case_spec) - {"checks", "negative_control"}
            if unknown:
                raise ValueError(f"Gates {scene}/{case} have keys the verdict does not judge: {sorted(unknown)}")
            control = case_spec.get("negative_control")
            if control is not None and set(control) - {"case", "allowed_recipe_differences", "checks"}:
                raise ValueError(f"Gates {scene}/{case} negative_control has unknown keys")
            for check in case_spec.get("checks", []) + (control or {}).get("checks", []):
                if set(check) - CHECK_KEYS or "metric" not in check or check.get("op") not in OPS:
                    raise ValueError(f"Gates {scene}/{case}: cannot judge check {check}")
                if gates["status"] == "FROZEN" and "PENDING" in (check.get("limit"), check.get("offset")):
                    raise ValueError(f"FROZEN gates {scene}/{case}: {check['metric']} has a PENDING limit")


def judge(checks, metrics, prefix=""):
    results = []
    for check in checks:
        value = _lookup(metrics, check["metric"])
        op, limit = check["op"], check.get("limit")
        if "scale_of" in check:
            reference = _lookup(metrics, check["scale_of"])
            offset = check.get("offset", 0.0)
            limit = None if reference is None or offset == "PENDING" else check["factor"] * reference + offset
            if offset == "PENDING":
                limit = "PENDING"
        if limit == "PENDING":
            result = "NOT_RUN"
        elif value is None or limit is None or isinstance(value, str):
            result = "FAIL"
        elif op == "within":
            result = "PASS" if limit[0] <= value <= limit[1] else "FAIL"
        else:
            result = {
                "<=": value <= limit,
                ">=": value >= limit,
                "<": value < limit,
                ">": value > limit,
                "==": value == limit,
            }[op]
            result = "PASS" if result else "FAIL"
        results.append({"name": prefix + check["metric"], "value": value, "op": op, "limit": limit, "result": result})
    return results


def gate_verdict(metrics, gates, scene, case, *, control=None, control_issues=(), configuration_issues=()):
    """Judge one run (and its negative control, when the case has one) against the gates."""
    validate_gates(gates)
    spec = gates["scenes"].get(scene, {}).get("cases", {}).get(case)
    if spec is None:
        raise ValueError(f"No gates for {scene}/{case}")
    steps = metrics["steps"]
    checks = [
        {"name": "steps.window_complete", "value": steps["window_complete"], "op": "==", "limit": True},
        {"name": "steps.error", "value": steps.get("error"), "op": "==", "limit": None},
    ]
    for item in checks:
        item["result"] = "PASS" if item["value"] == item["limit"] else "FAIL"
    checks += judge(spec.get("checks", []), metrics)
    negative = spec.get("negative_control")
    if negative is not None:
        if control is None:
            checks.append({"name": "negative_control", "value": None, "op": "==", "limit": "run", "result": "FAIL"})
        else:
            provenance = list(control_issues)
            checks.append(
                {
                    "name": "negative_control.provenance",
                    "value": provenance,
                    "op": "==",
                    "limit": [],
                    "result": "PASS" if not provenance else "FAIL",
                }
            )
            checks += judge(negative.get("checks", []), control, prefix="control.")
    results = {item["result"] for item in checks}
    outcome = "FAIL" if "FAIL" in results else "NOT_RUN" if "NOT_RUN" in results else "PASS"
    return {
        "scene": scene,
        "case": case,
        "verdict": "DIAGNOSTIC" if configuration_issues else outcome,
        "gate_outcome": outcome,
        "checks": checks,
        "configuration_issues": list(configuration_issues),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--control", type=Path, help="the negative-control run directory, when the case has one")
    args = parser.parse_args(argv)
    manifest, arrays = load_run(args.run_dir)
    refusals = record_problems(manifest)
    gates = json.loads(args.gates.read_text())
    try:
        validate_gates(gates)
    except ValueError as error:
        refusals.append(str(error))
    if refusals:
        verdict = {"verdict": "REFUSED", "reasons": refusals, "run": str(args.run_dir)}
        (args.run_dir / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        print(json.dumps(verdict, indent=2))
        return 3
    root = Path(manifest["source_root"])
    recipe = json.loads((root / manifest["recipe"]).read_text())
    method = json.loads((root / manifest["method"]).read_text())["scenes"][manifest["scene"]]
    metrics = evaluate(manifest, arrays, recipe, method)
    (args.run_dir / "criteria.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    control, issues = None, ()
    negative = gates["scenes"].get(manifest["scene"], {}).get("cases", {}).get(manifest["case"], {})
    negative = negative.get("negative_control")
    if args.control is not None:
        if negative is None:
            raise ValueError(f"{manifest['scene']}/{manifest['case']} has no negative control; do not pass one")
        control_manifest, control_arrays = load_run(args.control)
        issues = record_problems(control_manifest) + control_problems(
            manifest, control_manifest, recipe, negative["allowed_recipe_differences"]
        )
        if control_manifest.get("case") != negative["case"]:
            issues.append(f"the control run is case {control_manifest.get('case')!r}, not {negative['case']!r}")
        control = evaluate(control_manifest, control_arrays, recipe, method)
    gates_sha256 = _sha256(args.gates)
    evaluator = {**evaluator_identity(), "criteria_sha256": _sha256(__file__)}
    verdict = gate_verdict(
        metrics,
        gates,
        manifest["scene"],
        manifest["case"],
        control=control,
        control_issues=issues,
        configuration_issues=acceptance_problems(manifest, gates, gates_sha256=gates_sha256, evaluator=evaluator),
    )
    verdict.update(
        run={k: manifest.get(k) for k in ("source_sha", "recipe", "recipe_sha256", "method_sha256", "configuration")},
        gates_sha256=gates_sha256,
        evaluator=evaluator,
        evaluator_source=_git("rev-parse", "--show-toplevel").decode().strip(),
    )
    (args.run_dir / "verdict.json").write_text(json.dumps(verdict, indent=2, default=float) + "\n")
    print(json.dumps({"verdict": verdict["verdict"], "gate_outcome": verdict["gate_outcome"]}))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
