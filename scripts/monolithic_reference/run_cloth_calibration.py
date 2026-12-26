# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Make strip tests of a known cloth and find its parameters again with ``cloth_calibration`` (P13).

    python -m scripts.monolithic_reference.run_cloth_calibration --recipe fixtures/cloth_calibration_v1.json \\
        --device cuda:0 --precision fp32 --use-cuda-graph --output NEW_DIR

The readings of the recipe's ``truth`` come from where its tests say: ``beam`` is the plane beam of
``cloth_strip_reference``, which shares no code, element or time integration with the solver; ``mesh`` is the solver on
a finer mesh and in double precision, for what has no beam solution: the strip cut on the bias, which twists, and the
drape. That the twist itself is right does not follow from this but from ``cloth_strip_reference.plate_drop``. The
search starts from the truth times each of ``start_factors``.

``bending_error``, ``damping_error`` and ``drag_error`` are the largest errors of the logarithms of those parameters,
``start_spread`` the largest difference between the ends of all starts. ``drape_error`` is the drape coefficient of the
material found on the mesh of the calibration less that of the truth on the finer one: with a good material it is the
error of the coarser mesh. ``stopped_steps`` counts the steps of released strips that did not converge; those on the way
to a rest are only reported (``STOPPED_SETTLING``), since no reading contains them. ``--data wrong-damping`` doubles the
bending damping of the truth when the readings are made: the negative control, which must fail ``damping_error`` and
nothing else. ``hard_failures`` counts steps the solver gave up; a run that ends without a result for another reason
fails the gates that need one.

Writes ``rows.json`` (the readings and the calibration) and ``criteria.json`` as ``run_cloth_strips`` does.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import newton

from .cloth_calibration import LABELS, PARAMETERS, SCHEMA, PoorFit, StepFailed, calibrate, cell_size, run_tests
from .cloth_strip_reference import cantilever_tip, released_tip
from .feature_verdict import end_identity, run_identity
from .run_cloth_strips import report

RECIPE = Path(__file__).with_name("fixtures") / "cloth_calibration_v1.json"
#: The parameters each error gate is about.
GROUPS = {"bending_error": "bending.", "damping_error": "bending_damping", "drag_error": "air_drag."}
GATES = (*GROUPS, "start_spread", "drape_error", "hard_failures", "stopped_steps")
#: The only configuration that can pass; the wrong data are the negative control.
ACCEPTANCE = {"data": "true", "device": "cuda:0", "precision": "fp32", "use_cuda_graph": True}


def beam_reading(test, material, gravity):
    """The reading of the plane beam, for a strip along the warp or the weft of a cloth without coupling."""
    if test["angle_deg"] not in (0, 90) or material["bending_N_m"][2] != 0:
        raise ValueError(f"test {test['name']!r}: no beam for a strip off the axes or with coupled bending")
    bending, length = material["bending_N_m"][int(test["angle_deg"] == 90)], test["length_m"]
    density = material["surface_density_kg_m2"]
    if test["kind"] == "cantilever":
        return length * np.array(cantilever_tip(density * gravity * length**3 / bending))
    moving = density + test.get("air_mass_kg_m2", 0)
    return released_tip(
        test["times_s"],
        length=length,
        density=moving,
        bending=bending,
        relaxation=material["bending_damping_s"],
        drag=material["air_drag_kg_m3"],
        gravity=gravity * density / moving,
    )


def make_problem(recipe, *, data="true", counts=None, **options):
    """The calibration problem of a recipe, with the readings of its truth. ``counts`` receives the step counts."""
    if recipe.get("units") != "SI" or data not in ("true", "wrong-damping"):
        raise ValueError("Require an SI recipe and data true or wrong-damping")
    truth, gravity, tests = recipe["truth"], recipe["gravity_m_s2"], []
    material = {**truth, "bending_damping_s": truth["bending_damping_s"] * (2 if data == "wrong-damping" else 1)}
    counts = {} if counts is None else counts
    for entry in recipe["tests"]:
        test = {k: v for k, v in entry.items() if k not in ("data", "duration_s", "rate_hz")}
        if test["kind"] == "release":
            readings = round(entry["duration_s"] * entry["rate_hz"])
            test["times_s"] = (np.arange(1, readings + 1) / entry["rate_hz"]).tolist()
        if entry["data"] == "beam":
            test["tip_m"], test["source"] = beam_reading(test, material, gravity).tolist(), {"kind": "analytic"}
        else:
            numerics, drape = {**recipe["numerics"], **recipe["data_numerics"]}, test["kind"] == "drape"
            (found,), steps = run_tests([test], [material], numerics, gravity, **{**options, "precision": "fp64"})
            for label, count in steps.items():
                counts[label] = counts.get(label, 0) + count
            if drape:
                test["coefficient"] = float(found.mean())
                cell = cell_size((test["side_m"] - test["support_m"]) / 2, numerics["drape_cells"])
            else:
                test["tip_m"] = (found.reshape(-1, 2) if test["kind"] == "release" else found[0]).tolist()
                cell = cell_size(test["length_m"], numerics["cells"])
            test["source"] = {"kind": "simulation", "cell_m": cell}
        tests.append(test)
    problem = {k: recipe[k] for k in ("units", "gravity_m_s2", "fit", "start_factors", "numerics")}
    return {"schema": SCHEMA, "material": truth, "tests": tests, **problem}


def values(recipe, result, counts):
    """The numbers the gates are about; without a result only the step counts, which fails the other gates."""
    measured = {"stopped_steps": counts["STOPPED_ACCEPTED"], "hard_failures": counts["HARD_FAILURE"]}
    if result:
        found = result["parameters"]
        truth = {}
        for name in found:
            key, index = PARAMETERS[name]
            truth[name] = recipe["truth"][key] if index is None else recipe["truth"][key][index]
        for gate, prefix in GROUPS.items():
            errors = [abs(np.log(found[n]["value"] / truth[n])) for n in found if n.startswith(prefix)]
            if errors:
                measured[gate] = float(max(errors))
        ends = np.log([start["value"] for start in result["per_start"]])
        measured["start_spread"] = float(np.ptp(ends, axis=0).max())
        drapes = [abs(t["difference"]) for t in result["tests"].values() if t.get("difference") is not None]
        if drapes:
            measured["drape_error"] = max(drapes)
    return measured


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--data", choices=("true", "wrong-damping"), default="true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--use-cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    identity, content = run_identity(newton.__file__, args.recipe), args.recipe.read_bytes()
    args.output.mkdir(parents=True, exist_ok=False)
    recipe, configuration = json.loads(content), {k: getattr(args, k) for k in ACCEPTANCE}
    options = {k: configuration[k] for k in ("device", "precision", "use_cuda_graph")}
    problem = result = error = None
    counts = dict.fromkeys((*LABELS, "HARD_FAILURE"), 0)
    try:
        problem = make_problem(recipe, data=args.data, counts=counts, **options)
        found = {}
        try:
            result = calibrate(
                problem, log=lambda line: print(line, file=sys.stderr, flush=True), counts=found, **options
            )
        finally:
            for label, count in found.items():
                counts[label] += count
    except (RuntimeError, ValueError) as failure:
        error, result = f"{type(failure).__name__}: {failure}", failure.result if isinstance(failure, PoorFit) else None
        counts["HARD_FAILURE"] = int(isinstance(failure, StepFailed))
    (args.output / "rows.json").write_text(json.dumps({"problem": problem, "result": result}, indent=1) + "\n")
    return report(
        args.output,
        "cloth-calibration/1",
        content,
        SimpleNamespace(steps=int(result is not None), total_steps=1, counts=counts),
        values(recipe, result, counts),
        error,
        identity,
        configuration,
        identity_end=end_identity(newton.__file__, args.recipe),
        frozen=RECIPE,
        required=GATES,
        acceptance=ACCEPTANCE,
    )


if __name__ == "__main__":
    raise SystemExit(main())
