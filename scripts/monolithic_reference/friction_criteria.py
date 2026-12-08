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
  and ``clearance_m``; with a recipe ``settle_s``, ``settle_status``,
  ``settle_newton_iterations`` and ``settle_clearance_m`` for each settle step
  before the record (all CONVERGED; their clearance counts toward the
  penetration).

The verdict is REFUSED when the record cannot be trusted as a record of what
ran or is not bound to its inputs: an unfinished record, no 40-character
source commit, no or dirty git status, source changed during the run, a recipe
or method copy other than the one the run hashed, Newton imported from another
tree, a recipe, method or gates file other than the fixture committed at the
run's commit, a dirty evaluator checkout, or a negative control from another
commit, recipe or method, or whose case differs beyond the allowed fields.
Otherwise every gate check is PASS, FAIL or NOT_RUN: a missing value or a
missing control fails, a PENDING limit is NOT_RUN. A run that is not an
acceptance run (recipe, method or gates PROPOSED rather than FROZEN at the
run's commit, an evaluator at another commit, a commit that does not contain
the accepted commit, FP64, CPU or no CUDA graph) is DIAGNOSTIC whatever the gates say;
``gate_outcome`` keeps their result.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from scripts.monolithic_reference.floating_hand_criteria import _git, committed_fixture, evaluator_identity

FIXTURE_DIR = "scripts/monolithic_reference/fixtures/"
GATES = "friction_gates_frozen_v2.json"
METHOD = "friction_method_frozen_v1.json"
RECIPES = {
    "E1": "friction_e1_hitch_v1.json",
    "E2": "friction_e2_incline_v2.json",
    "E3": "friction_e3_spin_roll_v2.json",
}
ACCEPTANCE = {"precision": "fp32", "use_cuda_graph": True, "pcg_mode": "production", "max_time_s": None, "mounts": []}
CONFIGURATION_KEYS = frozenset({*ACCEPTANCE, "device", "publish_policy"})
# Recorded variables an acceptance run may set: the Warp cache, the import path (Newton and Warp must come from
# the run's tree and venv, checked separately), the device selection (the GPU is recorded) and the CUDA toolkit
# location, which Warp reads only when it builds its own libraries. Any other WARP_/NEWTON_/CUDA_ variable can
# change what is compiled or computed, so it makes the run diagnostic.
ENVIRONMENT_ALLOWED = frozenset(
    {"WARP_CACHE_PATH", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_VERSION"}
)
CHECK_KEYS = frozenset({"metric", "op", "limit", "scale_of", "factor", "offset", "note"})
OPS = frozenset({"<=", ">=", "<", ">", "==", "within"})
TIME_TOL = 1e-9
COMMIT = re.compile(r"[0-9a-f]{40}")


class RecipeError(ValueError):
    """A recipe whose groups contradict themselves (an expectation against its mu, a plate that cannot hold)."""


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
    status = manifest.get("status")
    if status in (None, "RUNNING") or "source_sha_end" not in manifest:
        return [f"the run did not finish writing its record (status {status!r}): it was stopped before the end"]
    problems = []
    commit = manifest.get("source_sha")
    if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
        problems.append(f"the source commit {commit!r} is not a 40-character commit id")
    git_status = manifest.get("git_status")
    if git_status is None:
        problems.append("the manifest records no git status")
    elif git_status:
        problems.append("the run's worktree had uncommitted changes")
    if manifest.get("source_sha_end") != commit or manifest.get("git_status_end") != git_status:
        problems.append("the commit or the worktree status changed during the run")
    if manifest.get("source_files_changed_during_run") is None:
        problems.append("the manifest does not record whether source files changed during the run")
    elif manifest["source_files_changed_during_run"]:
        problems.append(f"source files changed during the run: {manifest['source_files_changed_during_run']}")
    root = manifest.get("source_root")
    imported = (manifest.get("environment") or {}).get("newton")
    if not root or not imported or Path(imported).resolve() != (Path(root) / "newton/__init__.py").resolve():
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


def _bound_files(manifest):
    scene = manifest.get("scene")
    return (("recipe", RECIPES.get(scene)), ("method", METHOD), ("gates", GATES))


def binding_problems(manifest, *, gates_sha256, evaluator):
    """Why the recipe, method, gates or evaluator are not bound to the run's commit: each refuses the verdict.

    Each file must be byte-identical to the fixture committed at the run's commit; its status (PROPOSED
    or FROZEN) is judged by ``acceptance_problems``.
    """
    problems, commit = [], manifest.get("source_sha")
    for kind, name in _bound_files(manifest):
        if kind != "gates" and (name is None or manifest.get(kind) != FIXTURE_DIR + name):
            problems.append(f"the {kind} is {manifest.get(kind)!r}, not {FIXTURE_DIR}{name}")
            continue
        try:
            digest, _ = committed_fixture(name, commit)
        except ValueError as error:
            problems.append(str(error))
            continue
        actual = gates_sha256 if kind == "gates" else manifest.get(f"{kind}_sha256")
        if actual != digest:
            problems.append(f"the {kind} is not {name} as committed at {commit}")
    if evaluator.get("git_status"):
        problems.append("the evaluator checkout has uncommitted changes")
    return problems


def _contains_accepted(commit, accepted, root=None):
    """Whether ``commit`` contains the accepted commit (it is ``accepted`` or a descendant: the trunk and stage
    branches after the P9f merge, and their CI runs); ``root`` is the repository (default: this checkout)."""
    try:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", accepted, commit],
            cwd=root or Path(__file__).resolve().parents[2],
            capture_output=True,
            check=True,
        )
    except (subprocess.CalledProcessError, OSError):
        return False
    return True


def acceptance_problems(manifest, gates, *, evaluator, method):
    """Why a bound run is not an acceptance run: each one makes the verdict DIAGNOSTIC.

    ``method`` is the run's scene section of the method file (its publish policy must be the run's).
    """
    problems, commit = [], manifest.get("source_sha")
    for _, name in _bound_files(manifest):
        try:
            _, committed = committed_fixture(name, commit)
        except ValueError as error:
            problems.append(str(error))
            continue
        if committed.get("status") != "FROZEN":
            problems.append(f"{name} at {commit} has status {committed.get('status')!r}, not FROZEN")
    if evaluator.get("head") != commit:
        problems.append(f"the evaluator checkout is at {evaluator.get('head')}, not the run's {commit}")
    accepted = gates.get("acceptance_commit")
    if not accepted or not commit or not _contains_accepted(commit, accepted):
        problems.append(f"the run's commit {commit} does not contain the accepted commit {accepted!r}")
    configuration = manifest.get("configuration") or {}
    for key, value in ACCEPTANCE.items():
        if configuration.get(key) != value:
            problems.append(f"{key} is {configuration.get(key)!r}, not {value!r}")
    if not str(configuration.get("device", "")).startswith("cuda"):
        problems.append(f"device {configuration.get('device')!r} is not CUDA")
    unknown = sorted(set(configuration) - CONFIGURATION_KEYS)
    if unknown:
        problems.append(f"configuration keys {unknown} are not acceptance settings")
    if configuration.get("publish_policy") != method.get("publish_policy"):
        problems.append(
            f"publish_policy {configuration.get('publish_policy')!r} is not the method's {method.get('publish_policy')!r}"
        )
    warp = (manifest.get("environment") or {}).get("warp_path")
    root = manifest.get("source_root")
    if not warp or not root or not Path(warp).resolve().is_relative_to((Path(root) / ".venv").resolve()):
        problems.append(f"Warp was imported from {warp!r}, not from the run's venv {root!r}/.venv")
    variables = manifest.get("environment_variables")
    if variables is None:
        problems.append("the run records no environment variables")
    else:
        extra = sorted(set(variables) - ENVIRONMENT_ALLOWED)
        if extra:
            problems.append(
                f"environment variables {extra} are set; acceptance allows only {sorted(ENVIRONMENT_ALLOWED)}"
            )
    return problems


def control_problems(manifest, control, recipe, allowed):
    """Why ``control`` is not this run's negative control (same commit, recipe, method and settings): refusals."""
    problems = []
    if control.get("git_status") is None or control.get("git_status"):
        problems.append("the control run had uncommitted changes or no recorded git status")
    keys = ("source_sha", "recipe_sha256", "method_sha256", "configuration", "scene", "environment_variables")
    for key in (*keys, "environment"):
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


def _recipe_window(manifest, recipe):
    """(end time, largest step, per-step arrays the scene must record) of the run's scene and case."""
    scene, case = manifest.get("scene"), manifest.get("case")
    if scene == "E1":
        return recipe["geometry"]["end_s"], recipe["geometry"]["dt_s"], ("positions", "grips", "loads", "contact_y")
    if scene == "E2":
        return recipe["end_s"], recipe["dt_s"], ("downhill_m", "carrier_downhill_m", "clearance_m")
    spec = recipe["cases"][case]
    return spec["end_s"], recipe["dt_s"], ("spin_rate" if spec["kind"] == "spin" else "downhill_m", "clearance_m")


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
    end, dt_max, required = _recipe_window(manifest, recipe)
    problems = []
    if manifest.get("planned_end_s") != end:
        problems.append(f"the run planned {manifest.get('planned_end_s')} s, not the recipe's {end} s")
    if abs(float(t[0])) > TIME_TOL:
        problems.append(f"the record starts at {t[0]} s, not 0")
    if np.any(np.diff(t) <= 0):
        problems.append("published times are not strictly increasing")
    if abs(float(t[-1]) - end) > TIME_TOL:
        problems.append(f"the record ends at {t[-1]} s, not at the planned {end} s")
    if len(h) != len(t) - 1 or len(status) != len(h):
        problems.append("step arrays do not match the published times")
    elif np.max(np.abs(np.cumsum(h) - (t[1:] - t[0]))) > TIME_TOL * len(h):
        problems.append("the step sizes do not add up to the published times")
    elif float(np.max(h)) > dt_max + TIME_TOL:
        problems.append(f"a published step of {float(np.max(h))} s exceeds the recipe step {dt_max} s")
    for name in required:
        if name not in arrays or len(arrays[name]) != len(t):
            problems.append(f"the record has no {name} sample for every published time")
    if manifest.get("scene") == "E3":
        settle = round(recipe.get("settle_s", 0.0) / recipe["dt_s"])
        status_settle = arrays.get("settle_status", np.zeros(0, dtype=np.int64))
        lengths = {len(arrays.get(name, ())) for name in ("settle_clearance_m", "settle_newton_iterations")}
        if len(status_settle) != settle or lengths != {settle} or manifest.get("settle_steps", 0) != settle:
            problems.append(f"the record has {len(status_settle)} settle steps, not the recipe's {settle}")
        elif np.any(status_settle != 0):
            problems.append("a settle step did not converge")
    if not np.isin(status, (0, 1)).all():
        problems.append("a per-step status is neither CONVERGED (0) nor STOPPED_ACCEPTED (1)")
    elif len(status) == len(h) and (
        counts.get("CONVERGED") != int(np.sum(status == 0))
        or counts.get("STOPPED_ACCEPTED") != int(np.sum(status == 1))
    ):
        problems.append("the manifest counts disagree with the per-step status")
    for row in manifest.get("rollbacks") or []:
        start = row.get("t")
        if (
            not row.get("reason")
            or not row.get("h")
            or not isinstance(start, (int, float))
            or not np.any(np.abs(t - start) <= TIME_TOL)
        ):
            problems.append(f"a rollback record has no reason, no step size or no published start time: {row}")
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


def _penetration(*clearances):
    """Deepest penetration [m] of the clearance samples, or None when any sample is not finite (unmeasured, so its
    gate fails instead of reading the sample as no penetration)."""
    values = np.concatenate([np.asarray(c, dtype=np.float64).ravel() for c in clearances])
    if not np.all(np.isfinite(values)):
        return None
    return float(max(0.0, -values.min())) if values.size else 0.0


def evaluate_e1(arrays):
    from scripts.monolithic_reference.cable_hitch_criteria import evaluate_hitch  # noqa: PLC0415
    from scripts.monolithic_reference.cable_hitch_fixture import LockingHitch  # noqa: PLC0415

    return evaluate_hitch(
        LockingHitch(), arrays["t"], arrays["positions"], arrays["grips"], arrays["loads"], arrays["contact_y"]
    )


def _quadratic_acceleration(t, x):
    """Twice the leading coefficient of the least-squares quadratic through (t, x)."""
    return float(2.0 * np.polyfit(t, x, 2)[0])


def _creep_speed(v_s, ratio):
    """Steady creep speed of the regularized Coulomb law, psi'(r) = r(2 - r), at load ratio |F_t| / (mu N) < 1."""
    return v_s * (1.0 - np.sqrt(1.0 - ratio)) if ratio < 1.0 else None


def e2_group_rate(group, recipe, method):
    """A group's analytic motion on the E2 incline: ("slide", acceleration [m/s^2]) when its mu is below tan theta,
    otherwise ("stick", the regularized creep speed [m/s])."""
    theta = np.radians(recipe["incline"]["angle_deg"])
    mu = group["mu"]
    if mu > np.tan(theta):
        return "stick", _creep_speed(method["friction_velocity_scale"], np.tan(theta) / mu)
    return "slide", recipe["gravity_m_per_s2"] * (np.sin(theta) - mu * np.cos(theta))


def evaluate_e2(arrays, recipe, method, case):
    """Per group of the case (its column order): creep of sticking groups, fitted acceleration of sliding ones.

    An R-R group's ``downhill_m`` is its box relative to the plate, and ``carrier_downhill_m`` the plate
    itself (NaN for other groups): the plate must creep at most at its own regularized rate, with the
    box's tangential load on it (its weight when the box sticks, its kinetic friction when it slides).
    """
    t, downhill, clearance = arrays["t"], arrays["downhill_m"], arrays["clearance_m"]
    carrier = arrays["carrier_downhill_m"]
    theta = np.radians(recipe["incline"]["angle_deg"])
    g, v_s = recipe["gravity_m_per_s2"], method["friction_velocity_scale"]
    start, end = recipe["fit_window_s"]
    window = (t >= start - TIME_TOL) & (t <= end + TIME_TOL)
    by_name = {g["name"]: g for g in recipe["groups"]}
    groups = {}
    for column, name in enumerate(recipe["cases"][case]["groups"]):
        group = by_name[name]
        mu, x = group["mu"], downhill[:, column].astype(np.float64)
        expect, rate = e2_group_rate(group, recipe, method)
        if group["expect"] != expect:
            raise RecipeError(
                f"E2 group {group['name']}: mu {mu} at {recipe['incline']['angle_deg']} deg must {expect}"
            )
        out = {"expect": expect, "penetration_m": _penetration(clearance[:, column])}
        if expect == "stick":
            out["creep_m"] = float(np.max(np.abs(x[window] - x[window][0])))
            out["creep_analytic_m"] = float(rate * (t[window][-1] - t[window][0]))
        else:
            analytic = rate
            fitted = _quadratic_acceleration(t[window], x[window])
            out.update(acceleration=fitted, acceleration_analytic=float(analytic))
            out["acceleration_relative_error"] = abs(fitted - analytic) / abs(analytic)
        if group["kind"] == "R-R":
            plate, box = group["plate"], group["mass_kg"]
            on_plate = box * g * (np.sin(theta) if expect == "stick" else mu * np.cos(theta))
            load = plate["mass_kg"] * g * np.sin(theta) + on_plate
            ratio = load / (plate["mu"] * (plate["mass_kg"] + box) * g * np.cos(theta))
            if ratio >= 1.0:
                raise RecipeError(f"E2 group {group['name']}: the plate cannot hold (load ratio {ratio:.3f} >= 1)")
            speed = _creep_speed(v_s, ratio)
            y = carrier[:, column].astype(np.float64)
            out["carrier_creep_m"] = float(np.max(np.abs(y[window] - y[window][0])))
            out["carrier_creep_analytic_m"] = float(speed * (t[window][-1] - t[window][0]))
        groups[group["name"]] = out
    return {"groups": groups}


def _linear_rate(t, x):
    return float(-np.polyfit(t, x, 1)[0])


def e3_rates(recipe, method, case):
    """An E3 case's analytic values: spin cases ``torque`` [N m] and ``inertia`` [kg m^2] (their ratio the
    deceleration); roll and incline cases ``acceleration`` [m/s^2] when the body rolls (``None`` for a held incline)
    and, on a held incline, the regularized ``creep_speed`` [m/s] (``None`` without omega_s)."""
    spec = recipe["cases"][case]
    body = recipe["bodies"][spec["body"]]
    g, omega_s = recipe["gravity_m_per_s2"], method.get("angular_friction_velocity_scale")
    mass, radius = body["mass_kg"], body["radius_m"]
    theta = np.radians(spec.get("incline_deg", 0.0))
    normal = mass * g * np.cos(theta)
    if spec["kind"] == "spin":
        torque = normal * (spec["mu_torsional_m"] + body.get("face_lever_factor", 0.0) * spec["mu"] * radius)
        return {"torque": torque, "inertia": body["spin_inertia_kg_m2"]}
    rolling = body["roll_inertia_kg_m2"] + mass * radius * radius
    resist = spec["mu_rolling_m"] * normal * radius
    drive = mass * g * np.sin(theta) * radius * radius
    if spec["kind"] == "roll":
        return {"acceleration": -resist / rolling, "creep_speed": None}
    if drive > resist:
        return {"acceleration": (drive - resist) / rolling, "creep_speed": None}
    creep = None if omega_s is None else omega_s * (1.0 - np.sqrt(1.0 - drive / resist)) * radius
    return {"acceleration": None, "creep_speed": creep}


def evaluate_e3(arrays, recipe, method, case):
    """Spin, roll and incline cases of E3 against their analytic rates; omega_s from the method."""
    spec = recipe["cases"][case]
    kind = spec["kind"]
    t, clearance = arrays["t"], arrays["clearance_m"]
    omega_s = method.get("angular_friction_velocity_scale")
    rates = e3_rates(recipe, method, case)
    start, end = spec["fit_window_s"]
    window = (t >= start - TIME_TOL) & (t <= end + TIME_TOL)
    # The settle before the record (recipe settle_s) counts toward the penetration.
    out = {"kind": kind, "penetration_m": _penetration(clearance, arrays.get("settle_clearance_m", np.zeros(0)))}
    if kind == "spin":
        omega = arrays["spin_rate"].astype(np.float64)
        inertia, torque = rates["inertia"], rates["torque"]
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
    speed = np.gradient(x, t)
    out["relative_change"] = abs(speed[-1] - speed[0]) / abs(speed[0]) if abs(speed[0]) > 0 else None
    if rates["acceleration"] is not None:
        analytic = rates["acceleration"]
        out["acceleration_analytic"] = float(analytic)
        if analytic != 0:
            out["acceleration"] = _quadratic_acceleration(t[window], x[window])
            out["acceleration_relative_error"] = abs(out["acceleration"] - analytic) / abs(analytic)
    elif kind == "incline":
        if omega_s is None:
            out["omega_s"] = None
        else:
            out["creep_m"] = float(np.max(np.abs(x[window] - x[window][0])))
            out["creep_analytic_m"] = float(rates["creep_speed"] * (t[window][-1] - t[window][0]))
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
        metrics["e2"] = evaluate_e2(arrays, recipe, method, manifest["case"])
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


def _pending(value):
    return value == "PENDING" or (isinstance(value, list) and "PENDING" in value)


def validate_gates(gates):
    """Reject gates the verdict cannot judge: unknown keys or ops, malformed limits, PENDING in a FROZEN file."""
    unknown = set(gates) - {"version", "status", "approval", "acceptance", "acceptance_commit", "scenes"}
    if unknown:
        raise ValueError(f"Gates have top-level keys the verdict does not judge: {sorted(unknown)}")
    if gates.get("status") not in ("FROZEN", "PROPOSED"):
        raise ValueError(f"Gates status {gates.get('status')!r} is neither FROZEN nor PROPOSED")
    for scene, spec in gates["scenes"].items():
        if set(spec) != {"cases"}:
            raise ValueError(f"Gates {scene} have keys the verdict does not judge: {sorted(set(spec) - {'cases'})}")
        for case, case_spec in spec["cases"].items():
            unknown = set(case_spec) - {"checks", "negative_control"}
            if unknown:
                raise ValueError(f"Gates {scene}/{case} have keys the verdict does not judge: {sorted(unknown)}")
            control = case_spec.get("negative_control")
            if control is not None and set(control) != {"case", "allowed_recipe_differences", "checks", "proves"}:
                raise ValueError(
                    f"Gates {scene}/{case} negative_control needs exactly case, allowed_recipe_differences, checks, proves"
                )
            for check in case_spec.get("checks", []) + (control or {}).get("checks", []):
                if set(check) - CHECK_KEYS or "metric" not in check or check.get("op") not in OPS:
                    raise ValueError(f"Gates {scene}/{case}: cannot judge check {check}")
                if ("scale_of" in check) != ("factor" in check) or ("scale_of" in check) == ("limit" in check):
                    raise ValueError(
                        f"Gates {scene}/{case}: {check['metric']} needs either a limit or scale_of with factor"
                    )
                limit = check.get("limit")
                if (
                    check["op"] == "within"
                    and not _pending(limit)
                    and not (isinstance(limit, list) and len(limit) == 2)
                ):
                    raise ValueError(f"Gates {scene}/{case}: {check['metric']} 'within' needs [low, high]")
                if gates["status"] == "FROZEN" and (_pending(limit) or _pending(check.get("offset"))):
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
        if _pending(limit):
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


def gate_verdict(metrics, gates, scene, case, *, control=None, configuration_issues=()):
    """Judge one run (and its negative control, when the case has one) against the gates.

    ``control`` is the measurements of a control run whose provenance ``main`` has already bound
    (``control_problems`` refuses the verdict otherwise); a case with a negative control fails without one.
    """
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
            checks.append(
                {
                    "name": "control.steps.window_complete",
                    "value": control["steps"]["window_complete"],
                    "op": "==",
                    "limit": True,
                    "result": "PASS" if control["steps"]["window_complete"] else "FAIL",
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
        "negative_control": None
        if negative is None
        else {"case": negative["case"], "proves": negative["proves"], "judged": control is not None},
    }


def _refuse(run_dir, reasons):
    verdict = {"verdict": "REFUSED", "reasons": reasons, "run_dir": str(run_dir)}
    (run_dir / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return 3


def _identity(manifest, run_dir):
    keys = ("scene", "case", "source_sha", "source_root", "recipe", "recipe_sha256", "method", "method_sha256")
    return {
        **{k: manifest.get(k) for k in keys},
        "newton": (manifest.get("environment") or {}).get("newton"),
        "configuration": manifest.get("configuration"),
        "environment_variables": manifest.get("environment_variables"),
        "manifest_sha256": _sha256(Path(run_dir) / "manifest.json"),
        "run_dir": str(run_dir),
    }


JUDGEMENT_FILES = ("verdict.json", "criteria.json")


def _set_aside(run_dir):
    """Move an earlier judgement to ``<name>.previous[.N].json``, N above every generation still kept.

    No generation is overwritten, a new generation numbers above every kept one (deleting the newest kept
    generation by hand frees its N again), and one generation's verdict and criteria share N even when a
    refusal wrote no criteria.
    """
    present = [name for name in JUDGEMENT_FILES if (run_dir / name).exists()]
    if not present:
        return
    kept = [0]
    for name in JUDGEMENT_FILES:
        stem = name.removesuffix(".json")
        for path in run_dir.glob(f"{stem}.previous*.json"):
            middle = path.name[len(stem) + len(".previous") : -len(".json")]
            if middle == "":
                kept.append(1)
            elif re.fullmatch(r"\.[0-9]+", middle):
                kept.append(int(middle[1:]))
            else:
                raise ValueError(f"Unrecognized kept judgement {path}: expected {stem}.previous[.N].json")
    generation = max(kept) + 1
    suffix = ".previous.json" if generation == 1 else f".previous.{generation}.json"
    for name in present:
        (run_dir / name).replace(run_dir / name.replace(".json", suffix))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--control", type=Path, help="the negative-control run directory, when the case has one")
    args = parser.parse_args(argv)
    # An earlier judgement never stands beside this one, even if this one stops on an error; it is kept
    # aside, so re-judging an archived record does not destroy its original verdict.
    _set_aside(args.run_dir)
    manifest, arrays = load_run(args.run_dir)
    gates = json.loads(args.gates.read_text())
    gates_sha256 = _sha256(args.gates)
    evaluator = {**evaluator_identity(), "criteria_sha256": _sha256(__file__)}
    refusals = record_problems(manifest)
    try:
        validate_gates(gates)
    except ValueError as error:
        refusals.append(str(error))
    scene, case = manifest.get("scene"), manifest.get("case")
    if scene not in RECIPES:
        refusals.append(f"the run's scene {scene!r} is not one of {sorted(RECIPES)}")
    if refusals:
        return _refuse(args.run_dir, refusals)
    refusals = binding_problems(manifest, gates_sha256=gates_sha256, evaluator=evaluator)
    root = Path(manifest["source_root"])
    recipe = json.loads((root / manifest["recipe"]).read_text())
    method = json.loads((root / manifest["method"]).read_text()).get("scenes", {}).get(scene)
    if method is None:
        refusals.append(f"the method {manifest['method']} has no section for scene {scene}")
    case_gates = gates["scenes"].get(scene, {}).get("cases", {}).get(case)
    if case_gates is None:
        refusals.append(f"the gates have no case {scene}/{case}")
    negative = (case_gates or {}).get("negative_control")
    control, control_manifest = None, None
    if args.control is not None:
        if negative is None:
            refusals.append(f"{scene}/{case} has no negative control; none may be passed")
        else:
            control_manifest, control_arrays = load_run(args.control)
            issues = record_problems(control_manifest) or control_problems(
                manifest, control_manifest, recipe, negative["allowed_recipe_differences"]
            )
            if control_manifest.get("case") != negative["case"]:
                issues.append(f"the control run is case {control_manifest.get('case')!r}, not {negative['case']!r}")
            refusals += [f"control: {issue}" for issue in issues]
            if not issues and method is not None:
                try:
                    control = evaluate(control_manifest, control_arrays, recipe, method)
                except RecipeError as error:
                    refusals.append(f"control: the recipe is inconsistent: {error}")
    if refusals:
        return _refuse(args.run_dir, refusals)
    try:
        metrics = evaluate(manifest, arrays, recipe, method)
    except RecipeError as error:
        return _refuse(args.run_dir, [f"the recipe is inconsistent: {error}"])
    (args.run_dir / "criteria.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    verdict = gate_verdict(
        metrics,
        gates,
        scene,
        case,
        control=control,
        configuration_issues=acceptance_problems(manifest, gates, evaluator=evaluator, method=method),
    )
    verdict.update(
        run=_identity(manifest, args.run_dir),
        control_run=None if control_manifest is None else _identity(control_manifest, args.control),
        gates=str(args.gates),
        gates_sha256=gates_sha256,
        # The measurements the verdict judged: readers take criteria.json only when it is this one.
        criteria_json_sha256=_sha256(args.run_dir / "criteria.json"),
        evaluator=evaluator,
        evaluator_source=_git("rev-parse", "--show-toplevel").decode().strip(),
    )
    (args.run_dir / "verdict.json").write_text(json.dumps(verdict, indent=2, default=float) + "\n")
    print(json.dumps({"verdict": verdict["verdict"], "gate_outcome": verdict["gate_outcome"]}))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
