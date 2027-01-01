# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the feature short E2E cases of the pr tier and judge each on its gates (stage TT, PRD section 4).

    python -m scripts.monolithic_reference.run_pr_e2e --output DIR [--manifest PATH] [--case ID ...]
        [--device cuda:0] [--feature-off]

Each case runs its family's existing runner from the recipe's initial state in the case's precision with CUDA
production graphs (the family scenes hard-code ``pcg_mode="production"``) for the manifest's ``steps``, measures the
run with the family's offline criteria and compares every manifest gate ``{"limit", "op"}`` with its value. Where
the criteria cost grows with the frame count, the case's ``stride`` selects the frames checked (penetration and
intersection maxima are then over those frames). Every case also reports ``complete``: published steps, which must
equal ``steps``.

The manifest (``fixtures/pr_e2e_cases_frozen_v1.json``, frozen with the user's approval on 2026-12-07; a change
needs the user's approval again) lists per case ``id``, ``precision``, ``steps``, ``inputs`` (repository path: sha256 of the
recipe, gate and method files), ``gates``, and the runner fields ``family``, ``scene``, ``recipe``, optional
``method``, ``gates_file``, ``reference``, ``variant``, ``stride`` and ``feature_off`` (the runner switches of the negative control). A listed
input whose file differs from its sha256 is an ERROR before anything runs.

Writes ``<output>/<id>/<precision>/receipt.json`` (schema ``pr-e2e-case/1``: case, precision, steps, inputs as read,
feature_off, source_head, worktree, newton_file, checkout_status, gates ``{name: {value, limit, op, passed}}``,
status PASS | FAIL | ERROR, error) with the run under ``run/``, and ``summary.json``. With ``--feature-off`` every
case runs its negative control and ``negative-controls.json`` maps ``<id>/<precision>`` to the record, its sha256,
the commit and the gates that failed, as the E2 judge reads it; a control that fails no gate is a FAIL. ERROR never
counts as a skip. Exit 0 when every case passed (or every control failed a gate), 1 otherwise.
"""

import argparse
import gc
import hashlib
import json
import math
import operator
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures")
MANIFEST = FIXTURES / "pr_e2e_cases_frozen_v1.json"
CASE_SCHEMA = "pr-e2e-case/1"
SUMMARY_SCHEMA = "pr-e2e/1"
# Steps at the end of the rigid stack case over which the layer loads must match the supported weights.
LOAD_WINDOW = 10
# Gates a solver struggle alone can fail; a negative control must fail a gate of the feature itself.
NOT_FEATURE_EVIDENCE = ("complete", "hard_failures", "stopped_steps")
COMPARE = {"le": operator.le, "lt": operator.lt, "ge": operator.ge, "gt": operator.gt, "eq": operator.eq}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def load_manifest(path):
    """The manifest's cases, checked for the fields every case needs; a malformed case raises naming it."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError(f"{path}: expected a non-empty 'cases' list")
    seen = set()
    for case in data["cases"]:
        label = f"{case.get('id')}/{case.get('precision')}"
        missing = [
            f for f in ("id", "precision", "steps", "inputs", "gates", "family", "scene", "recipe") if not case.get(f)
        ]
        if missing:
            raise ValueError(f"{path}: case {label} misses {missing}")
        if label in seen:
            raise ValueError(f"{path}: case {label} is listed twice")
        seen.add(label)
        if case["family"] not in FAMILIES:
            raise ValueError(f"{path}: case {label} has unknown family {case['family']!r}; expected {sorted(FAMILIES)}")
        if type(case["steps"]) is not int or case["steps"] < 1:
            raise ValueError(f"{path}: case {label} steps must be a positive integer")
        if "complete" in case["gates"]:
            raise ValueError(f"{path}: case {label} must not define the complete gate (it is always added)")
        for name, gate in case["gates"].items():
            if gate.get("op") not in COMPARE or not _number(gate.get("limit")):
                raise ValueError(
                    f"{path}: case {label} gate {name} needs a numeric 'limit' and an op in {sorted(COMPARE)}"
                )
        for path_key in ("recipe", "method", "gates_file", "reference"):
            if case.get(path_key) and case[path_key] not in case["inputs"]:
                raise ValueError(f"{path}: case {label} {path_key} {case[path_key]} is not listed in its inputs")
    return data


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def judge(values, gates, published, steps):
    """{gate: {value, limit, op, passed}} for the manifest gates plus ``complete``; a missing value fails its gate."""
    result = {"complete": {"value": published, "limit": steps, "op": "eq", "passed": published == steps}}
    for name, gate in gates.items():
        value = values.get(name)
        value = (
            float(value) if isinstance(value, np.floating) else int(value) if isinstance(value, np.integer) else value
        )
        passed = _number(value) and COMPARE[gate["op"]](value, gate["limit"])
        result[name] = {"value": value, "limit": gate["limit"], "op": gate["op"], "passed": bool(passed)}
        if isinstance(value, float) and not math.isfinite(value):  # JSON has no NaN or infinity
            result[name].update(value=None, nonfinite=repr(value))
    return result


def _runner_args(switches):
    """Runner command-line options of a case's ``feature_off`` switches (``{"self_collision": "off"}``)."""
    return [item for name, value in switches.items() for item in (f"--{name.replace('_', '-')}", str(value))]


def _counts(counts):
    return {"hard_failures": int(counts["HARD_FAILURE"]), "stopped_steps": int(counts["STOPPED_ACCEPTED"])}


def floating_values(counts, criteria):
    """Gate values of a floating-hand run from its publication counts and floating_hand_criteria.evaluate."""
    values = _counts(counts)
    for name, measured in (criteria.get("penetration_m") or {}).items():
        if isinstance(measured, dict):
            values[f"penetration_{name}_m"] = measured["max"]
    if "root_tracking" in criteria:
        values["root_position_m"] = criteria["root_tracking"]["position_max_m"]
        values["root_angle_rad"] = criteria["root_tracking"]["angle_max_rad"]
    grasp = criteria.get("grasp")
    if grasp and grasp["window_complete"]:
        values["grasp_ground_force_fraction"] = grasp["max_ground_force_N"] / grasp["weight_N"]
        values["lift_ratio"] = grasp["lift_ratio_min"]
        values["com_rise_edge_fraction"] = grasp["min_com_rise_m"] / grasp["object_min_edge_m"]
    if grasp:
        # Object-table pairs that feed the ground force; without one the force reads 0 vacuously (P9d gate_verdict).
        values["grasp_table_pairs"] = grasp["table_pairs"]
    if "root_rows_contact_force" in criteria:
        # E3: internal self contact puts no force on the root rows (P9d gate_verdict: all zero).
        values["root_rows_contact_force_max_n"] = criteria["root_rows_contact_force"]["max_abs"]
    return values


def sampled_frames(frames, stride):
    """Every ``stride``-th frame and the last one, as (kept indices, frames)."""
    count = len(frames["step"])
    keep = sorted({*range(0, count, stride), count - 1})
    return keep, {name: array[keep] for name, array in frames.items()}


def solver_min_det_f(rows, published):
    """The solver's smallest det F over the published steps; None unless every published step reports one."""
    values = [row["min_det_f"] for row in rows if row.get("min_det_f") is not None]
    return min(values) if values and len(values) == published else None


def window_max(values, published, steps, window):
    """Largest of the last ``window`` per-step values of a run that published every step: None for a short run,
    infinity when one of them is not finite (Python's max would skip a NaN that is not first)."""
    if published != steps or len(values) < window:
        return None
    tail = [float(v) for v in values[-window:]]
    return max(tail) if all(math.isfinite(v) for v in tail) else math.inf


def layer_separation(z, per_layer):
    """Smallest mean height of a cloth layer above the layer below it, in one frame of vertex heights ``z`` (the
    layers' vertices stored layer after layer)."""
    means = np.asarray(z, dtype=np.float64).reshape(-1, per_layer).mean(axis=1)
    return float(np.diff(means).min())


def _floating_hand(case, run_dir, device, off):
    """Floating Allegro hand scenes (P9d): run_floating_hand, judged by floating_hand_criteria."""
    from scripts.monolithic_reference import floating_hand_criteria, run_floating_hand  # noqa: PLC0415
    from scripts.monolithic_reference.floating_hand_scenes import load_recipe  # noqa: PLC0415

    recipe = ROOT / case["recipe"]
    argv = [case["scene"], "--recipe", str(recipe), "--device", device, "--precision", case["precision"]]
    argv += ["--use-cuda-graph"] if device.startswith("cuda") else []
    argv += ["--max-steps", str(case["steps"]), "--output", str(run_dir), *_runner_args(off)]
    code = run_floating_hand.main(argv)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    counts = manifest["counts"]
    published = counts["CONVERGED"] + counts["STOPPED_ACCEPTED"]
    values, details = (
        _counts(counts),
        {"runner_exit": code, "status": manifest["status"], "error": manifest.get("error")},
    )
    if published:
        criteria = floating_hand_criteria.evaluate(run_dir, load_recipe(recipe), stride=case.get("stride", 1))
        values = floating_values(counts, criteria)
        # Penetration maxima are over the frames checked (every stride-th published frame), a lower bound.
        details.update(frames_checked=criteria.get("frames_checked"), published_frames=criteria.get("published_steps"))
        details["table_pairs"] = (criteria.get("grasp") or {}).get("table_pairs")
        details["root_rows_contact_force"] = criteria.get("root_rows_contact_force")
    return published, values, details


def _tet_contact(case, run_dir, device, off):
    """Multi-tet scenes (P9e): run_tet_contact, judged by tet_contact_criteria on every ``stride``-th frame."""
    from scripts.monolithic_reference import run_tet_contact, tet_contact_criteria  # noqa: PLC0415

    argv = [case["scene"], "--recipe", str(ROOT / case["recipe"]), "--method", str(ROOT / case["method"])]
    argv += ["--tet-contact", "method", "--precision", case["precision"], "--device", device]
    argv += ["--graph"] if device.startswith("cuda") else []
    argv += ["--max-steps", str(case["steps"]), "--output", str(run_dir), *_runner_args(off)]
    code = run_tet_contact.main(argv)
    run = tet_contact_criteria.load_run(run_dir)
    counts = run.summary["publication_counts"]
    published = counts["CONVERGED"] + counts["STOPPED_ACCEPTED"]
    values = _counts(counts)
    details = {"runner_exit": code, "status": run.summary["status"], "error": run.summary.get("error")}
    solver_det = solver_min_det_f([r for r in run.steps if "nonlinear_iterations" in r], published)
    if run.frames is not None and published:
        keep, frames = sampled_frames(run.frames, case.get("stride", 1))
        sampled = SimpleNamespace(
            manifest=run.manifest, summary=run.summary, topology=run.topology, frames=frames, steps=run.steps
        )
        criteria, _ = tet_contact_criteria.evaluate(sampled, json.loads((ROOT / case["gates_file"]).read_text()))
        gates = criteria["gates"]
        if "strict_intersection_max_pairs_per_frame" in gates:
            values["strict_intersections"] = gates["strict_intersection_max_pairs_per_frame"]["value"]
        if "envelope_intrusion_peak_m" in gates:
            values["envelope_intrusion_m"] = gates["envelope_intrusion_peak_m"]["value"]
        # det F: the FP64 recompute from published positions on the frames checked (the P9e definition) and the
        # solver's own value on every published step; the gate takes the smaller.
        fp64_det = gates.get("min_det_f", {}).get("value")
        if solver_det is not None and fp64_det is not None:
            values["min_det_f"] = min(solver_det, fp64_det)
        details.update(frames_checked=len(keep), min_det_f_fp64=fp64_det, min_det_f_solver=solver_det)
    return published, values, details


def _tet_stress(case, run_dir, device, off):
    """Tet stress scenes (P10d): run_tet_stress on the recipe's one mesh with the tet moving boundary, judged by
    the per-run gates of tet_stress_criteria (FP64 det F and self-intersection, twist or hand tracking, reaction
    balance, energy) on every published frame; det F also takes the solver's value of every published step.

    A case with a ``method`` file runs the file's ``preconditioner`` and binds the file to the run; a ``preconditioner``
    switch of the negative control replaces both; a run of another preconditioner than the case names is an error.
    ``pcg_iterations_total`` is the run's PCG iteration count and ``pcg_iterations_per_newton`` that count over the
    run's Newton iterations (None without one); unlike the total it does not grow in proportion to the steps the FP32
    floor stops at 50 Newton iterations (P10d-NUM-01). The details add the ratio over the CONVERGED steps. A record
    that disagrees with itself is an error, as for the judge: ``tet_stress_criteria.record_problems`` (rows, frames of
    the stride, finite frames and the seed record) once a step was published, ``seed_problems`` before that."""
    from scripts.monolithic_reference import run_tet_stress, tet_stress_criteria  # noqa: PLC0415

    recipe = json.loads((ROOT / case["recipe"]).read_text())
    shapes = recipe.get("cells") if case["scene"] == "E1" else sorted(recipe.get("meshes") or {})
    if case["scene"] not in ("E1", "E2") or not isinstance(shapes, list) or len(shapes) != 1:
        raise ValueError(f"tet-stress case {case['id']}: scene {case['scene']} needs an E1 or E2 recipe of one mesh")
    argv = [case["scene"], "--recipe", str(ROOT / case["recipe"]), "--precision", case["precision"]]
    expected = {"method": off.get("preconditioner", "block_jacobi")}
    if case.get("method") and "preconditioner" not in off:
        method = ROOT / case["method"]
        expected = json.loads(method.read_text()).get("preconditioner")
        if not isinstance(expected, dict):
            raise ValueError(f"tet-stress case {case['id']}: method {case['method']} has no preconditioner object")
        argv += ["--preconditioner", json.dumps(expected), "--method", str(method)]
    argv += ["--cells", *(str(c) for c in shapes[0])] if case["scene"] == "E1" else ["--mesh", shapes[0]]
    argv += ["--device", device] + (["--graph"] if device.startswith("cuda") else [])
    argv += ["--max-steps", str(case["steps"]), "--output", str(run_dir), *_runner_args(off)]
    code = run_tet_stress.main(argv)
    run = tet_stress_criteria.load_run(run_dir)
    ran = run.summary["preconditioner"]
    # The method file's object as written (the judge binds it to the normalized option); a control, its method.
    if (ran if case.get("method") and "preconditioner" not in off else {"method": ran.get("method")}) != expected:
        raise ValueError(f"tet-stress case {case['id']}: the run's preconditioner {ran} is not the case's {expected}")
    reported = run.manifest.get("solver_preconditioner")
    # The runner's option is what it asked for; the solver's report is what ran. A scene that failed to build has
    # no solver to report: its run is a failure with its own error, not a mismatch.
    if (reported is not None or run.summary["status"] == "COMPLETE") and reported != ran:
        raise ValueError(f"tet-stress case {case['id']}: the solver reports preconditioner {reported}, not {ran}")
    counts = run.summary["publication_counts"]
    published = counts["CONVERGED"] + counts["STOPPED_ACCEPTED"]
    # A run that published a step is checked whole, as the judge does; one that failed before its first step keeps
    # its own error and only its seed record is checked.
    if published:
        broken = tet_stress_criteria.record_problems(run)
        if broken:
            raise ValueError(f"tet-stress case {case['id']}: the run's record is broken: {broken}")
    else:
        broken = tet_stress_criteria.seed_problems(run)
        if broken:
            raise ValueError(f"tet-stress case {case['id']}: the run's seed record is broken: {broken}")
    values = _counts(counts)
    counters = run.summary["counters"]
    newton = int(counters["nonlinear_iterations"])
    values["pcg_iterations_total"] = int(counters["linear_iterations"])
    values["pcg_iterations_per_newton"] = values["pcg_iterations_total"] / newton if newton else None
    converged = [r for r in run.steps if r.get("publication_status") == "CONVERGED"]
    converged_newton = sum(int(r.get("nonlinear_iterations") or 0) for r in converged)
    details = {"runner_exit": code, "status": run.summary["status"], "error": run.summary.get("error")}
    details.update(preconditioner=ran, counters=counters)
    details["pcg_iterations_per_newton_converged"] = (
        sum(int(r.get("linear_iterations") or 0) for r in converged) / converged_newton if converged_newton else None
    )
    if published:
        gates = json.loads((ROOT / case["gates_file"]).read_text())
        result, diagnostics, missing, _series = tet_stress_criteria.evaluate_run(run, gates, case["scene"])
        values.update({name: gate["value"] for name, gate in result.items() if name not in values})
        solver_det = solver_min_det_f([r for r in run.steps if "nonlinear_iterations" in r], published)
        if solver_det is not None and _number(values.get("min_det_f")):
            values["min_det_f"] = min(values["min_det_f"], solver_det)
        details.update(
            missing=missing,
            min_det_f_solver=solver_det,
            stopped=diagnostics.get("stopped_steps"),
            seed=diagnostics.get("seed"),
        )
    return published, values, details


def _tactile_layer(case, run_dir, device, off):
    """Scenes of the tactile layer (P14): run_tactile_layer on the case's ``variant`` of the recipe, to the end of its
    schedule, measured by tactile_layer_criteria.evaluate_run (a press: travel against the reference solution, force
    balance, settling, det F, side share; a finger: the gates of tactile_finger_criteria). The negative control leaves
    out the features ``feature_off`` names in ``without``. A record that disagrees with itself, with the recipe or
    with the solver's own report of its options is an error, as is a control whose depth is off to the other side than
    the frozen gates expect."""
    from scripts.monolithic_reference import run_tactile_layer  # noqa: PLC0415
    from scripts.monolithic_reference import tactile_layer_criteria as criteria  # noqa: PLC0415

    recipe = json.loads((ROOT / case["recipe"]).read_text())
    spec = recipe["variants"][case["variant"]]
    planned = criteria.planned_steps(recipe, spec)
    if recipe["scene"] != case["scene"] or case["steps"] != planned:
        raise ValueError(
            f"tactile-layer case {case['id']}: scene {case['scene']} over {case['steps']} steps, the recipe has "
            f"{recipe['scene']} over {planned}"
        )
    without = list(off.get("without", ()))
    argv = ["--recipe", str(ROOT / case["recipe"]), "--variant", case["variant"], "--precision", case["precision"]]
    argv += ["--device", device] + (["--graph"] if device.startswith("cuda") else [])
    argv += ["--output", str(run_dir)] + (["--without", *without] if without else [])
    code = run_tactile_layer.main(argv)
    run = criteria.load_run(run_dir)
    values, published = _counts(run.summary["publication_counts"]), run.summary["published_steps"]
    details = {"runner_exit": code, "status": run.summary["status"], "error": run.summary["error"], "without": without}
    if published:
        features = run_tactile_layer.enabled_features(recipe, case["variant"], without)
        broken = [("BROKEN_RECORD", text) for text in criteria.record_problems(run)]
        broken += criteria.option_problems(run.manifest["solver_options"], recipe, spec, features)
        broken += criteria.scene_problems(run.topology, recipe, spec, features)
        if broken:
            raise ValueError(f"tactile-layer case {case['id']}: {broken}")
        gates = json.loads((ROOT / case["gates_file"]).read_text())
        reference = json.loads((ROOT / case["reference"]).read_text()) if "reference" in case else None
        broken = criteria.reference_problems(run, gates, reference)
        if broken:
            raise ValueError(f"tactile-layer case {case['id']}: {broken}")
        result, levels, missing = criteria.evaluate_run(run, gates, reference)
        # A gate without all it needs has no value, and fails.
        values.update({name: gate["value"] for name, gate in result.items() if name not in {"stopped", *missing}})
        solver_det = solver_min_det_f(run.steps, published)  # of every step, not only of the stored frames
        if solver_det is not None and _number(values.get("min_det_f")):
            values["min_det_f"] = min(values["min_det_f"], solver_det)
        details.update(levels=levels, missing=missing, step_seconds=run.summary["step_seconds"])
        for wanted in gates["controls"].get(case["scene"], ()):
            if [wanted["without"]] == without and wanted["variant"] == case["variant"] and "direction" in wanted:
                sign = criteria.DIRECTIONS[wanted["direction"]]
                if any(level["depth_error"] * sign <= 0 for level in levels):
                    raise ValueError(f"tactile-layer case {case['id']}: the control is not {wanted['direction']}")
    return published, values, details


def _cloth_stack(case, run_dir, device, off):
    """Point-cloud cloth stack (P9b): run_cloth_stack; the layer separation and observer geometry are measured here."""
    from scripts.monolithic_reference import cloth_contact_run, run_cloth_stack  # noqa: PLC0415

    parser = argparse.ArgumentParser()
    cloth_contact_run.add_arguments(parser)
    argv = ["--recipe", str(ROOT / case["recipe"]), "--device", device, "--precision", case["precision"]]
    argv += ["--use-cuda-graph"] if device.startswith("cuda") else []
    argv += ["--max-steps", str(case["steps"]), "--output", str(run_dir)]
    method = off.get("method", "point-cloud")
    argv += ["--method", method] + (["--method-config", str(ROOT / case["method"])] if method != "off" else [])
    args = parser.parse_args(argv)
    recipe = json.loads(args.recipe.read_text())
    config = json.loads(args.method_config.read_text()) if args.method_config else None
    code = cloth_contact_run.execute(
        lambda: run_cloth_stack.ClothStackScene(
            recipe,
            device=args.device,
            precision=args.precision,
            use_cuda_graph=args.use_cuda_graph,
            method=args.method,
            method_config=config,
        ),
        args,
    )
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    counts = summary["publication_counts"]
    published = counts["CONVERGED"] + counts["STOPPED_ACCEPTED"]
    values = _counts(counts)
    chunks = sorted(run_dir.glob("states-*.npz"))
    if chunks and published:
        with np.load(chunks[-1]) as data:
            last = data["x"][-1, :, 2]
        # The scene's particles are the cloth vertices, layer after layer (ClothStackScene); the layers start ordered.
        values["layer_separation_m"] = layer_separation(last, manifest["scene"]["vertices_per_layer"])
    quality = [json.loads(line) for line in (run_dir / "quality.jsonl").read_text().splitlines()]
    checked = [row for row in quality if row.get("geometry_checked")]
    details = {"runner_exit": code, "status": summary["status"], "error": summary.get("error")}
    if checked:
        # Diagnostics of the geometry observer (every 25th step); a distance is null when no pair lies in its radius.
        distances = [row["minimum_distance_m"] for row in checked if row.get("minimum_distance_m") is not None]
        details["observer"] = {
            "frames": len(checked),
            "intersections_max": max(len(row.get("intersections") or ()) for row in checked),
            "inter_owner_events": sum(row.get("inter_owner_events", 0) for row in checked),
            "minimum_distance_m": min(distances, default=None),
        }
    return published, values, details


def _cloth_strips(case, run_dir, device, off):
    """Strips of a woven sheet pulled in three directions (P13): run_cloth_strips against its exact strains."""
    from scripts.monolithic_reference import run_cloth_strips  # noqa: PLC0415

    run_dir.mkdir(parents=True)
    scene = run_cloth_strips.ClothStripsScene(
        json.loads((ROOT / case["recipe"]).read_text()),
        material=off.get("material", "woven"),
        device=device,
        precision=case["precision"],
        use_cuda_graph=device.startswith("cuda"),
    )
    rows, error = run_cloth_strips.run(scene, case["steps"])
    (run_dir / "rows.json").write_text(json.dumps(rows) + "\n")
    return scene.steps, run_cloth_strips.values(scene, rows), {"error": error}


def _cloth_swing(case, run_dir, device, off):
    """Strips released from a strained and a bent mode and a sheet stopped by drag (P13): run_cloth_swing."""
    from scripts.monolithic_reference import run_cloth_swing  # noqa: PLC0415

    run_dir.mkdir(parents=True)
    scene = run_cloth_swing.ClothSwingScene(
        json.loads((ROOT / case["recipe"]).read_text()),
        damping=off.get("damping", "on"),
        device=device,
        precision=case["precision"],
        use_cuda_graph=device.startswith("cuda"),
    )
    error, values = run_cloth_swing.run(scene, case["steps"]), run_cloth_swing.values(scene)
    (run_dir / "rows.json").write_text(json.dumps(scene.records) + "\n")
    return scene.steps, values, {"error": error}


def _cloth_clamp(case, run_dir, device, off):
    """A strip pulled and a sheet lifted from a table by their moving clamps (P13): run_cloth_clamp."""
    from scripts.monolithic_reference import run_cloth_clamp  # noqa: PLC0415

    run_dir.mkdir(parents=True)
    scene = run_cloth_clamp.ClothClampScene(
        json.loads((ROOT / case["recipe"]).read_text()),
        clamps=off.get("clamps", "moving"),
        device=device,
        precision=case["precision"],
        use_cuda_graph=device.startswith("cuda"),
    )
    error, values = run_cloth_clamp.run(scene, case["steps"]), run_cloth_clamp.values(scene)
    (run_dir / "rows.json").write_text(json.dumps(scene.records) + "\n")
    return scene.steps, values, {"error": error}


def _cable_contact(case, run_dir, device, off):
    """Cable self and inter contact scenes (P9c): run_cable_contact, judged by cable_contact_criteria."""
    from scripts.monolithic_reference import cable_contact_criteria, run_cable_contact  # noqa: PLC0415

    method = off.get("method", "cable-contact")
    argv = [case["scene"], "--recipe", str(ROOT / case["recipe"]), "--method", method]
    argv += ["--method-config", str(ROOT / case["method"])] if method != "off" else []
    argv += ["--device", device, "--precision", case["precision"]]
    argv += ["--use-cuda-graph"] if device.startswith("cuda") else []
    argv += ["--max-steps", str(case["steps"]), "--output", str(run_dir)]
    code = run_cable_contact.main(argv)
    run = cable_contact_criteria.load_run(run_dir)
    counts = run.summary["publication_counts"]
    published = counts["CONVERGED"] + counts["STOPPED_ACCEPTED"]
    values = _counts(counts)
    if published:
        criteria, _ = cable_contact_criteria.evaluate(run, json.loads((ROOT / case["gates_file"]).read_text()))
        values["penetration_radius_fraction"] = criteria["diagnostics"]["penetration_peak_radius_fraction"]
        details = {"crossing_events": criteria["diagnostics"]["crossing_events"]}
    else:
        details = {}
    return (
        published,
        values,
        {"runner_exit": code, "status": run.summary["status"], "error": run.summary.get("error"), **details},
    )


def _admittance_gripper(case, run_dir, device, off):
    """Two admittance fingers squeezing and releasing a fixed block (admittance E1); its own evaluate, as numbers."""
    from scripts.monolithic_reference import run_admittance_gripper as gripper  # noqa: PLC0415

    run_dir.mkdir(parents=True)
    scene = gripper.AdmittanceGripper(
        device=device, precision=case["precision"], control=off.get("control", "admittance")
    )
    rows, error = [], None
    try:
        for _ in range(case["steps"]):
            rows.append(scene.step())
    except (RuntimeError, ValueError) as failure:  # the gripper's own refusals: a rollback, an unaccepted
        error = f"{type(failure).__name__}: {failure}"  # publication or stale feedback; anything else is an ERROR
    (run_dir / "rows.json").write_text(json.dumps(rows) + "\n")
    metrics, _ = gripper.evaluate(rows)
    counts = {**metrics["counts"], "HARD_FAILURE": metrics["counts"]["HARD_FAILURE"] + (error is not None)}
    values = _counts(counts)
    for phase in ("low-force", "high-force"):
        name = phase.replace("-", "_")
        values[f"{name}_error_n"] = metrics[phase]["maximum_force_error_N"]
        values[f"{name}_speed_m_s"] = metrics[phase]["maximum_speed_m_s"]
    values["penetration_m"] = metrics["maximum_penetration_m"]
    values["release_force_n"] = metrics["release_force_N"]
    values["release_gap_m"] = metrics["release_minimum_gap_m"]
    return len(rows), values, {"error": error, "metrics": metrics}


def _rigid_stack(case, run_dir, device, off):
    """The 64-box stack (nightly recipe): spatial solver only, measured per step by run_rigid_stack.measure."""
    import itertools  # noqa: PLC0415

    from scripts.monolithic_reference import run_rigid_stack  # noqa: PLC0415
    from scripts.monolithic_reference.rigid_stack_scene import DT, stack_scene, stack_solver  # noqa: PLC0415

    recipe = json.loads((ROOT / case["recipe"]).read_text())
    run_rigid_stack.check_recipe(recipe)  # the pinned recipe must be the physics the code constants build
    run_dir.mkdir(parents=True)
    columns = [
        (x * recipe["pitch_m"], y * recipe["pitch_m"])
        for x, y in itertools.product(*(range(n) for n in recipe["grid"]))
    ]
    model = stack_scene(device, columns=columns, layers=recipe["layers"], box_pairs=off.get("box_pairs", "on") != "off")
    run = stack_solver(
        model,
        spatial=True,
        graph=model.device.is_cuda,
        query_capacity=recipe["query_capacity"],
        support_capacity=recipe["support_capacity"],
        precision=case["precision"],
    )
    state, control = run.create_state(dt=DT), model.control()
    expected = run_rigid_stack.expected_loads(len(columns), recipe["layers"])
    counts = dict.fromkeys(("CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE"), 0)
    peaks = {"ground_penetration_m": 0.0, "pair_penetration_m": 0.0, "force_balance_relative": 0.0}
    disorder, overflow, published, error, load = 0, 0, 0, None, []
    for _ in range(case["steps"]):
        run.step(state, state, control, dt=DT)
        stats = run.last_stats
        label = "CONVERGED" if stats.converged else "HARD_FAILURE" if stats.rolled_back else "STOPPED_ACCEPTED"
        counts[label] += 1
        if label == "HARD_FAILURE":
            error = f"step {published + 1}: {stats.status} {stats.failure_reason}"
            break
        published += 1
        row, _, _ = run_rigid_stack.measure(run, state, expected, recipe["layers"])
        for name, peak in peaks.items():
            peaks[name] = max(peak, row[name]) if np.isfinite(row[name]) else math.inf
        disorder += not row["layer_order"]
        load.append(row["layer_load_error_relative"])
        pool, query = row["pool"], row["query"]
        overflow += bool(pool["tainted"] or pool["dropped"] or query["tainted"] or query["capacity_dropped"])
    values = {**_counts(counts), **peaks, "layer_order_violations": disorder, "capacity_overflows": overflow}
    # Layer loads against the supported weights over the last LOAD_WINDOW steps: the stack carries its load.
    values["layer_load_error"] = window_max(load, published, case["steps"], LOAD_WINDOW)
    (run_dir / "rows.json").write_text(json.dumps({"counts": counts, "values": values}) + "\n")
    return published, values, {"error": error}


FAMILIES = {
    "floating-hand": _floating_hand,
    "tet-contact": _tet_contact,
    "tet-stress": _tet_stress,
    "tactile-layer": _tactile_layer,
    "cloth-stack": _cloth_stack,
    "cloth-strips": _cloth_strips,
    "cloth-swing": _cloth_swing,
    "cloth-clamp": _cloth_clamp,
    "cable-contact": _cable_contact,
    "admittance-gripper": _admittance_gripper,
    "rigid-stack": _rigid_stack,
}


def identity():
    import newton  # noqa: PLC0415

    return {
        "source_head": _git("rev-parse", "HEAD").strip(),
        "worktree": str(ROOT),
        "newton_file": str(Path(newton.__file__).resolve()),
        "checkout_status": _git("status", "--porcelain").splitlines(),
    }


def run_case(case, output, *, device, feature_off=False, manifest_sha256=None):
    """Run one case and write its receipt; an exception is an ERROR receipt, never a skip."""
    folder = output / case["id"] / case["precision"]
    folder.mkdir(parents=True)
    inputs = {path: sha256(ROOT / path) if (ROOT / path).is_file() else None for path in case["inputs"]}
    receipt = {
        "schema": CASE_SCHEMA,
        "case": case["id"],
        "precision": case["precision"],
        "steps": case["steps"],
        "inputs": inputs,
        "feature_off": feature_off,
        **identity(),
        "manifest_sha256": manifest_sha256,
        "device": device,
        "graph": "production" if device.startswith("cuda") else "none",
        "family": case["family"],
        "scene": case["scene"],
        "stride": case.get("stride", 1),
        "switches": case.get("feature_off", {}) if feature_off else {},
    }
    started = time.monotonic()
    try:
        changed = sorted(path for path, digest in case["inputs"].items() if inputs[path] != digest)
        if changed:
            raise ValueError(f"inputs differ from the manifest's sha256: {changed}")
        if feature_off and not case.get("feature_off"):
            raise ValueError("the case names no feature_off switch for its negative control")
        published, values, details = FAMILIES[case["family"]](
            case, folder / "run", device, case.get("feature_off", {}) if feature_off else {}
        )
        receipt["gates"] = judge(values, case["gates"], published, case["steps"])
        receipt["values"] = {k: v for k, v in values.items() if k not in case["gates"]}
        receipt["details"] = details
        receipt["status"] = "PASS" if all(g["passed"] for g in receipt["gates"].values()) else "FAIL"
        end = identity()
        receipt["end"] = {"source_head": end["source_head"], "checkout_status": end["checkout_status"]}
        if (end["source_head"], end["checkout_status"]) != (receipt["source_head"], receipt["checkout_status"]):
            raise RuntimeError(f"the checkout changed during the case: {receipt['end']}")
    except Exception as failure:
        receipt.update(status="ERROR", error=f"{type(failure).__name__}: {failure}", traceback=traceback.format_exc())
    receipt["seconds"] = round(time.monotonic() - started, 1)
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str) + "\n")
    gc.collect()  # free the case's solver before the next one allocates
    return receipt


def run(manifest_path, output, *, device="cuda:0", only=(), feature_off=False):
    """Run the manifest's cases (or ``only`` those ids); return the summary written to ``summary.json``."""
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    manifest = load_manifest(manifest_path)
    unknown = sorted(set(only) - {case["id"] for case in manifest["cases"]})
    if unknown:
        raise ValueError(f"cases not in {manifest_path}: {unknown}")
    output.mkdir(parents=True, exist_ok=False)
    started, digest = time.monotonic(), sha256(manifest_path)
    cases, controls = [], {}
    for case in manifest["cases"]:
        if only and case["id"] not in only:
            continue
        receipt = run_case(case, output, device=device, feature_off=feature_off, manifest_sha256=digest)
        path = output / case["id"] / case["precision"] / "receipt.json"
        # Only a feature gate whose measured number fails it shows the missing feature (a value the criteria could
        # not measure, None, is no evidence; neither is a hard failure or a Stopped step).
        failed = sorted(
            n
            for n, g in receipt.get("gates", {}).items()
            if n not in NOT_FEATURE_EVIDENCE and not g["passed"] and _number(g["value"])
        )
        status = receipt["status"]
        if feature_off and status != "ERROR":
            complete = receipt["gates"]["complete"]["passed"]
            # A valid control runs every step and fails at least one gate of the case.
            status = "PASS" if complete and failed else "FAIL"
            controls[f"{case['id']}/{case['precision']}"] = {
                "record": str(path),
                "sha256": sha256(path),
                "commit": receipt["source_head"],
                "failed_gates": failed,
            }
        cases.append(
            {
                "id": case["id"],
                "precision": case["precision"],
                "status": status,
                "gates": receipt.get("gates"),
                "failed_gates": failed,
                "error": receipt.get("error"),
                "seconds": receipt["seconds"],
                "receipt": str(path),
            }
        )
    summary = {
        "schema": SUMMARY_SCHEMA,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "device": device,
        "feature_off": feature_off,
        **identity(),
        "cases": cases,
        "status": "PASS" if cases and all(c["status"] == "PASS" for c in cases) else "FAIL",
        "wall_s": round(time.monotonic() - started, 1),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    if feature_off:
        (output / "negative-controls.json").write_text(json.dumps({"cases": controls}, indent=1) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--case", action="append", default=[], help="run only this case id (repeatable)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--feature-off", action="store_true", help="run each case's negative control")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = run(args.manifest, args.output, device=args.device, only=args.case, feature_off=args.feature_off)
    print(json.dumps({"status": summary["status"], "wall_s": summary["wall_s"], "output": str(args.output)}))
    print(json.dumps({c["id"]: [c["status"], c["failed_gates"], c["seconds"]] for c in summary["cases"]}))
    return int(summary["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
