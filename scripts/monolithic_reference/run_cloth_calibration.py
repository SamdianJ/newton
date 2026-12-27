# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Make strip tests of a known cloth and find its parameters again with ``cloth_calibration`` (P13).

    python -m scripts.monolithic_reference.run_cloth_calibration --recipe fixtures/cloth_calibration_v1.json \\
        --device cuda:0 --precision fp32 --use-cuda-graph --output NEW_DIR

``cloth_calibration_v1.json`` finds the bending, the damping and the drag, ``cloth_tension_v1.json`` the membrane.
The readings of the recipe's ``truth`` come from where its tests say: ``beam`` is the plane beam of
``cloth_strip_reference``, which shares no code, element or time integration with the solver; ``mesh`` is the solver on
a finer mesh and in double precision, for what has no beam solution: the strip cut on the bias, which twists, and the
drape. These take ten minutes to make, so the recipe holds them as ``tip_m`` and ``coefficient``; a copy of the recipe
without them makes them again and writes them to ``rows.json``. That the twist itself is right does not follow from this
but from ``cloth_strip_reference.plate_drop``.
``membrane`` is the pulled strip of ``cloth_strip_reference``, with the solver's law but without its triangles. The
search starts from the truth times each of ``start_factors``.

``membrane_error``, ``coupling_error``, ``bending_error``, ``damping_error`` and ``drag_error`` are the largest errors
of the logarithms of those parameters, ``start_spread`` the largest difference between the ends of all starts and
``coupling_spread`` that of the membrane coupling, which the tests fix less well: a start may end a tenth of a standard
error from the minimum.
``drape_error`` is the drape coefficient of the material found on the mesh of the calibration less that of the truth on
the finer one: with a good material it is the error of the coarser mesh. ``stopped_steps`` counts the steps of released
strips that did not converge; those on the way to a rest are only reported (``STOPPED_SETTLING``), since no reading
contains them. ``hard_failures`` counts steps the solver gave up; a run that ends without a result for another reason
fails the gates that need one. A result that the tool refuses, for its misfit or its cells, is no pass whatever its
gates say.

``--data`` makes the readings of a changed truth, for the negative controls: ``wrong-damping`` with twice the bending
damping, which must fail ``damping_error`` and nothing else, ``wrong-shear`` with twice the shear stiffness of the
membrane, which must fail ``membrane_error`` and nothing else.

Writes ``rows.json`` (the readings and the calibration) and ``criteria.json`` as ``run_cloth_strips`` does.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import newton

from .cloth_calibration import (
    LABELS,
    PARAMETERS,
    SCHEMA,
    PoorFit,
    StepFailed,
    calibrate,
    cell_size,
    run_tests,
    with_values,
)
from .cloth_strip_reference import cantilever_tip, clamped_pull, released_tip
from .feature_verdict import end_identity, run_identity
from .run_cloth_strips import report

#: What the names of the parameters that each error gate is about begin with.
GROUPS = {
    "membrane_error": ("membrane.warp", "membrane.weft", "membrane.shear"),
    "coupling_error": ("membrane.coupling",),
    "bending_error": ("bending.",),
    "damping_error": ("bending_damping",),
    "drag_error": ("air_drag.",),
}
COMMON = ("start_spread", "hard_failures")
#: The committed recipes and the gates each must have.
RECIPES = {
    "cloth_calibration_v1.json": (
        "bending_error",
        "damping_error",
        "drag_error",
        "drape_error",
        "stopped_steps",
        *COMMON,
    ),
    "cloth_tension_v1.json": ("membrane_error", "coupling_error", "coupling_spread", *COMMON),
}
RECIPE = Path(__file__).with_name("fixtures") / next(iter(RECIPES))
#: The parameter of the truth that the readings of a negative control have twice.
DOUBLED = {"wrong-damping": "bending_damping", "wrong-shear": "membrane.shear"}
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


def value_of(material, name):
    key, index = PARAMETERS[name]
    return material[key] if index is None else material[key][index]


def stored_reading(entry, doubled):
    """The reading that the recipe holds for a ``mesh`` test, or None if it has none or not for the ``doubled`` values.

    A shape at rest does not depend on the damping.
    """
    if doubled and (entry["kind"] == "release" or doubled != ["bending_damping"]):
        return None
    return entry.get("coefficient" if entry["kind"] == "drape" else "tip_m")


def make_problem(recipe, *, data="true", counts=None, **options):
    """The calibration problem of a recipe, with the readings of its truth. ``counts`` receives the step counts."""
    if recipe.get("units") != "SI" or data not in ("true", *DOUBLED):
        raise ValueError(f"Require an SI recipe and data true, {' or '.join(DOUBLED)}")
    truth, gravity, tests = recipe["truth"], recipe["gravity_m_s2"], []
    doubled = [DOUBLED[data]] if data in DOUBLED else []
    material = with_values(truth, doubled, [2 * value_of(truth, name) for name in doubled])
    counts = {} if counts is None else counts
    for entry in recipe["tests"]:
        test = {k: v for k, v in entry.items() if k not in ("data", "duration_s", "rate_hz", "tip_m", "coefficient")}
        if test["kind"] == "release":
            readings = round(entry["duration_s"] * entry["rate_hz"])
            test["times_s"] = (np.arange(1, readings + 1) / entry["rate_hz"]).tolist()
        if entry["data"] == "beam":
            test["tip_m"], test["source"] = beam_reading(test, material, gravity).tolist(), {"kind": "analytic"}
        elif entry["data"] == "membrane":
            size = {"length": test["length_m"], "width": test["width_m"]}
            pulls = [
                clamped_pull(material["membrane_N_m"], np.radians(test["angle_deg"]), strain, **size)
                for strain in test["strains"]
            ]
            test["force_N"], test["source"] = [float(force) for force, _ in pulls], {"kind": "analytic"}
        else:
            numerics, drape = {**recipe["numerics"], **recipe["data_numerics"]}, test["kind"] == "drape"
            key, reading = "coefficient" if drape else "tip_m", stored_reading(entry, doubled)
            if reading is None:
                (found,), steps = run_tests([test], [material], numerics, gravity, **{**options, "precision": "fp64"})
                for label, count in steps.items():
                    counts[label] = counts.get(label, 0) + count
                if drape:
                    reading = float(found.mean())
                else:
                    reading = (found.reshape(-1, 2) if test["kind"] == "release" else found[0]).tolist()
            test[key] = reading
            if drape:
                cell = cell_size((test["side_m"] - test["support_m"]) / 2, numerics["drape_cells"])
            else:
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
        truth = {name: value_of(recipe["truth"], name) for name in found}
        for gate, prefix in GROUPS.items():
            errors = [abs(np.log(found[n]["value"] / truth[n])) for n in found if n.startswith(prefix)]
            if errors:
                measured[gate] = float(max(errors))
        ends = np.ptp(np.log([start["value"] for start in result["per_start"]]), axis=0)
        spread = dict(zip(recipe["fit"], ends.tolist(), strict=True))
        if "membrane.coupling" in spread:
            measured["coupling_spread"] = spread.pop("membrane.coupling")
        measured["start_spread"] = max(spread.values(), default=0.0)
        drapes = [abs(t["difference"]) for t in result["tests"].values() if t.get("difference") is not None]
        if drapes:
            measured["drape_error"] = max(drapes)
    return measured


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--data", choices=("true", *DOUBLED), default="true")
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
        SimpleNamespace(steps=int(error is None), total_steps=1, counts=counts),
        values(recipe, result, counts),
        error,
        identity,
        configuration,
        identity_end=end_identity(newton.__file__, args.recipe),
        frozen=RECIPE.with_name(args.recipe.name) if args.recipe.name in RECIPES else RECIPE,
        required=RECIPES.get(args.recipe.name, COMMON),
        acceptance=ACCEPTANCE,
    )


if __name__ == "__main__":
    raise SystemExit(main())
