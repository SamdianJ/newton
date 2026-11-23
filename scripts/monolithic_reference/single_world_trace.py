# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-step SHA-256 traces of single-world scenes that ``feature_off_trace`` does not cover.

    python -m scripts.monolithic_reference.single_world_trace trace --output a.json [--scenes ...] [--steps N]
    python -m scripts.monolithic_reference.single_world_trace compare a.json b.json
    python -m scripts.monolithic_reference.single_world_trace forms a.json

The scenes are the small multi-world templates in their two single-world
forms (entities in world 0, and entities in no world), a floating tree with a
free rigid body, capsule and convex-hull contact, and the two frozen
floating-hand windows. Each step records the ``feature_off_trace`` digests,
one digest per state array, and the number of CUDA graph captures so far.

``compare`` is diagnostic: it says whether two checkouts are bitwise
identical on these scenes and where they first differ. ``forms`` compares the
two single-world forms of each small scene inside one trace.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
from scripts.monolithic_reference import feature_off_trace as base_trace
from scripts.monolithic_reference import multi_world as mw
from scripts.monolithic_reference import multi_world_scenes as mws
from scripts.monolithic_reference.profiling import capture_count
from scripts.monolithic_reference.run_multi_world import stats_record

SOURCE = Path(__file__).resolve().parents[2]
FIXTURES = SOURCE / "scripts/monolithic_reference/fixtures"
WORLD = 2
# (device, precision, use_cuda_graph)
CONFIGS = {
    "small": (
        ("cpu", "fp64", False),
        ("cpu", "fp32", False),
        ("cuda:0", "fp64", False),
        ("cuda:0", "fp32", False),
        ("cuda:0", "fp32", True),
    ),
    "cuda": (("cuda:0", "fp64", False), ("cuda:0", "fp32", False), ("cuda:0", "fp32", True)),
    "window": (("cuda:0", "fp32", True),),
}


def _small(kind, form):
    def build(device, precision, graph):
        model = mws.build_model(kind, [WORLD], device=device, form=form)
        solver = mws.make_solver(model, kind, precision=precision, use_cuda_graph=graph)
        state, control = solver.create_state(dt=mws.DT), solver.create_control()
        clock = {"step": 0}

        def advance():
            mws.set_control(control, kind, [WORLD], clock["step"])
            clock["step"] += 1
            solver.step(state, state, control, dt=mws.DT)

        return solver, state, advance

    return build


def _floating_window(fixture, **options):
    """Replay a frozen floating-hand recipe from t = 0 to the start of its fixed window."""

    def build(device, precision, graph):
        from scripts.monolithic_reference.floating_hand_scenes import FloatingHandScene, load_recipe  # noqa: PLC0415

        fixed = json.loads((FIXTURES / fixture).read_text())
        if fixed["status"] != "FROZEN" or fixed["precision"] != precision or fixed["use_cuda_graph"] != graph:
            raise ValueError(f"{fixture} is frozen for {fixed['precision']} with graph {fixed['use_cuda_graph']}")
        scene = FloatingHandScene(
            load_recipe(SOURCE / fixed["recipe"]), device=device, precision=precision, use_cuda_graph=graph, **options
        )
        for _ in range(fixed["window_steps"][0]):
            scene.step()
        return scene.solver, scene.state, scene.step

    return build


# name -> (factory, configuration set, default step count)
SCENES = {
    "small-basic-world0": (_small("basic", "replicate"), "small", 30),
    "small-basic-global": (_small("basic", "global"), "small", 30),
    "small-floating-world0": (_small("floating", "replicate"), "small", 30),
    "small-floating-global": (_small("floating", "global"), "small", 30),
    "small-capsule-world0": (_small("capsule", "replicate"), "small", 30),
    "small-capsule-global": (_small("capsule", "global"), "small", 30),
    "small-convex-world0": (_small("convex", "replicate"), "cuda", 30),
    "small-convex-global": (_small("convex", "global"), "cuda", 30),
    "floating-hand-grasp-box": (
        _floating_window("floating_hand_fixed_grasp_box_v1.json", mount="floating", self_collision="off"),
        "window",
        100,
    ),
    "floating-hand-fist-self": (_floating_window("floating_hand_fixed_fist_self_v1.json"), "window", 100),
}
FORM_PAIRS = tuple((name, name.replace("-world0", "-global")) for name in SCENES if name.endswith("-world0"))


def step_record(solver, state):
    record = base_trace.step_record(solver, state)
    # The base record keeps Python scalars only; FP32 stores some Stats fields as NumPy scalars.
    record["stats"].update(stats_record(solver.last_stats))
    record["arrays"] = {
        name: hashlib.sha256(
            str(value.dtype).encode() + str(value.shape).encode() + np.ascontiguousarray(value.numpy()).tobytes()
        ).hexdigest()
        for name, value in sorted(mw.state_arrays(state).items())
    }
    record["graph_captures"] = capture_count(solver)
    return record


def trace(scenes, devices, steps=None):
    report = {"source": str(SOURCE), "newton": newton.__file__, "warp": wp.__version__, "scenes": {}}
    for name in scenes:
        factory, kind, default_steps = SCENES[name]
        for device, precision, graph in CONFIGS[kind]:
            if device not in devices:
                continue
            key = f"{name}/{device}/{precision}/graph{int(graph)}"
            try:
                solver, state, advance = factory(device, precision, graph)
                records = []
                for _ in range(default_steps if steps is None else steps):
                    try:
                        advance()
                        error = None
                    except Exception as failure:  # Keep the digest of the failing step too.
                        error = f"{type(failure).__name__}: {failure}"
                    record = step_record(solver, state)
                    record["error"] = error
                    records.append(record)
                report["scenes"][key] = {"status": "TRACED", "records": records}
            except Exception as failure:
                report["scenes"][key] = {"status": "NOT_RUN", "error": f"{type(failure).__name__}: {failure}"}
    return report


def is_baseline(report):
    """A trace is a baseline only when every scene ran and no step raised."""
    scenes = report["scenes"].values()
    return bool(scenes) and all(
        v["status"] == "TRACED" and v["records"] and not any(r["error"] for r in v["records"]) for v in scenes
    )


def _detail(x, y, verdict):
    """Add what differs at the first differing step, and compare the graph capture counts separately."""
    if verdict["verdict"] == "DIFFERENT" and "first_step" in verdict:
        ra, rb = x["records"][verdict["first_step"]], y["records"][verdict["first_step"]]
        names = sorted(set(ra["arrays"]) | set(rb["arrays"]))
        verdict["arrays"] = [n for n in names if ra["arrays"].get(n) != rb["arrays"].get(n)]
        shared = set(ra["stats"]) & set(rb["stats"])
        verdict["stats"] = sorted(n for n in shared if ra["stats"][n] != rb["stats"][n])
    if verdict["verdict"] in ("IDENTICAL", "DIFFERENT") and len(x["records"]) == len(y["records"]):
        captures = [(a["graph_captures"], b["graph_captures"]) for a, b in zip(x["records"], y["records"], strict=True)]
        differing = [i for i, (a, b) in enumerate(captures) if a != b]
        verdict["graph_captures"] = (
            {"verdict": "IDENTICAL", "final": captures[-1][0]}
            if not differing
            else {"verdict": "DIFFERENT", "first_step": differing[0], "final": list(captures[-1])}
        )
    return verdict


def compare(a, b):
    """``feature_off_trace.compare`` plus differing arrays and Stats fields, and graph capture counts apart."""
    result = base_trace.compare(a, b)
    for key, verdict in result.items():
        x, y = a["scenes"].get(key), b["scenes"].get(key)
        if x and y and x["status"] == y["status"] == "TRACED" and x["records"] and y["records"]:
            _detail(x, y, verdict)
    return result


def compare_forms(report):
    """Compare the two single-world forms of every small scene, configuration by configuration.

    The forms are different Models, so identity arrays of the state (digests
    and layout metadata) may differ; they are reported apart from the
    coordinates, history, forces and Stats, which decide the verdict.
    """
    result = {}
    for first, second in FORM_PAIRS:
        for key, x in report["scenes"].items():
            if not key.startswith(first + "/"):
                continue
            other = second + key[len(first) :]
            y = report["scenes"].get(other)
            name = f"{key} vs {other}"
            if y is None or x["status"] != "TRACED" or y["status"] != "TRACED" or not x["records"]:
                result[name] = {"verdict": "MISSING", "a": x["status"], "b": y and y["status"]}
                continue
            if len(x["records"]) != len(y["records"]):
                result[name] = {"verdict": "DIFFERENT", "reason": "step counts differ"}
                continue
            errors = sum(1 for r in x["records"] + y["records"] if r.get("error"))
            if errors:
                # Two forms that fail alike prove nothing about their equality.
                result[name] = {"verdict": "ERRORS", "steps": len(x["records"]), "error_records": errors}
                continue
            verdict, identity = {"verdict": "IDENTICAL", "steps": len(x["records"])}, set()
            for step, (ra, rb) in enumerate(zip(x["records"], y["records"], strict=True)):
                names = sorted(set(ra["arrays"]) | set(rb["arrays"]))
                differing = [n for n in names if ra["arrays"].get(n) != rb["arrays"].get(n)]
                numeric = [n for n in differing if mw.STATE_CLASSES.get(n) != "identity"]
                identity.update(n for n in differing if mw.STATE_CLASSES.get(n) == "identity")
                fields = [f for f in ("forces", "stats", "error") if ra.get(f) != rb.get(f)]
                if numeric or fields:
                    stats = sorted(n for n in set(ra["stats"]) & set(rb["stats"]) if ra["stats"][n] != rb["stats"][n])
                    verdict = {
                        "verdict": "DIFFERENT",
                        "first_step": step,
                        "fields": fields,
                        "arrays": numeric,
                        "stats": stats,
                    }
                    break
            if verdict["verdict"] == "IDENTICAL" and identity:
                verdict["verdict"] = "IDENTICAL_EXCEPT_IDENTITY"
            verdict["identity_arrays"] = sorted(identity)
            result[name] = verdict
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--scenes", nargs="+", choices=sorted(SCENES), default=sorted(SCENES))
    t.add_argument("--steps", type=int, help="Override every scene's default step count")
    t.add_argument("--devices", nargs="+", default=["cpu", "cuda:0"])
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    f = sub.add_parser("forms")
    f.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    if args.command == "trace":
        if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
            raise RuntimeError(f"Newton import {newton.__file__} does not belong to {SOURCE}")
        report = trace(args.scenes, args.devices, args.steps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report) + "\n")
        print(json.dumps({k: v["status"] for k, v in report["scenes"].items()}, indent=1))
        return 0 if is_baseline(report) else 1
    if args.command == "compare":
        result = compare(json.loads(args.a.read_text()), json.loads(args.b.read_text()))
    else:
        result = compare_forms(json.loads(args.report.read_text()))
    print(json.dumps(result, indent=1))
    accepted = ("IDENTICAL",) if args.command == "compare" else ("IDENTICAL", "IDENTICAL_EXCEPT_IDENTITY")
    return 0 if result and all(v["verdict"] in accepted for v in result.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
