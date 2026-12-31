# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind the acceptance run of a cloth runner to its negative control.

    python -m scripts.monolithic_reference.cloth_run_control RUN_DIR CONTROL_DIR --output VERDICT

``run_cloth_strips``, ``run_cloth_swing``, ``run_cloth_clamp`` and ``run_cloth_calibration`` judge one run each. Their
PASS (that of the daily jobs) does not say whether the gates see the feature at that commit, and ``criteria.json`` says
so (``negative_control``). An acceptance needs this verdict too. It is PASS if the run passed, both runs are of the clean
checkout that judges them, with its committed recipe and no source change on the way, and the control

- ran the same Python, NumPy and Warp on the same GPU and driver,
- differs from the acceptance configuration only by one change that ``CONTROLS`` lists, and
- completed and got the verdict FAIL, by exactly the gates of that change, each on a number.

A run that did not pass gives FAIL. Anything else is REFUSED: it does not show what it is meant to show. Exit 0 on PASS,
1 otherwise. The record (``cloth-run-control/1``) names the judge and both runs with the SHA-256 of their files.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import newton

from .feature_verdict import run_identity

FIXTURES = Path(__file__).parent / "fixtures"
SCHEMA = "cloth-run-control/1"
#: The acceptance configuration of all runners, beside the option that a control changes.
COMMON = {"device": "cuda:0", "precision": "fp32", "use_cuda_graph": True}
#: By the schema of ``criteria.json``: the option, its value in the acceptance run, and the gates each change must fail.
CONTROLS = {
    "cloth-strips/2": ("material", "woven", {"isotropic": ("strain_error",)}),
    "cloth-swing/1": ("damping", "on", {"off": ("drag_error", "relaxation_time_error")}),
    "cloth-clamp/1": ("clamps", "moving", {"still": ("hang_error", "pull_error", "start_difference")}),
    "cloth-calibration/1": (
        "data",
        "true",
        {"wrong-damping": ("damping_error",), "wrong-shear": ("membrane_error",)},
    ),
}


class Refused(Exception):
    """The control does not show that the gates see the change."""


def digest(content):
    return hashlib.sha256(content).hexdigest()


def check_identity(name, criteria):
    """The run is of this clean checkout, with a committed recipe, from its start to its end."""
    identity = criteria.get("identity") or {}
    if criteria.get("identity_end") != identity:
        raise Refused(f"the source of the {name} changed during the run, or its end identity is missing")
    recipes = list(identity.get("inputs") or {})
    if len(recipes) != 1 or not (FIXTURES / Path(recipes[0]).name).is_file():
        raise Refused(f"the {name} is not of one committed recipe: {recipes}")
    expected = run_identity(newton.__file__, FIXTURES / Path(recipes[0]).name)
    if not expected["clean"]:
        raise Refused("the judge runs from a dirty tree")
    if identity != expected:
        changed = sorted(k for k in {*identity, *expected} if identity.get(k) != expected.get(k))
        raise Refused(f"the {name} differs from the judge's checkout in {changed}")


def judge(run, control):
    """The verdict of two ``criteria.json`` contents, its reason and the change with the gates it failed."""
    if run.get("schema") not in CONTROLS:
        raise Refused(f"the run has the schema {run.get('schema')!r}, not one of {sorted(CONTROLS)}")
    option, accepted, changes = CONTROLS[run["schema"]]
    if run.get("verdict") != "PASS":
        return "FAIL", f"the run is {run.get('verdict')!r}, not PASS", None
    for name, criteria in (("run", run), ("control", control)):
        check_identity(name, criteria)
    for key in ("schema", "identity", "environment"):
        if not run.get(key) or control.get(key) != run[key]:
            raise Refused(f"{key} of the control is {control.get(key)!r}, that of the run {run.get(key)!r}")
    if not (run["environment"].get("gpu") and run["environment"].get("driver")):
        raise Refused(f"the run does not name its GPU and driver: {run['environment']}")
    wrong = {key: control.get(key) for key, value in COMMON.items() if control.get(key) != value}
    if wrong or run.get(option) != accepted or control.get(option) not in changes:
        raise Refused(f"the control differs by {option}={control.get(option)!r} {wrong}, not by one of {list(changes)}")
    if control.get("run_status") != "COMPLETE":
        raise Refused(f"the control did not complete: {control.get('error')}")
    if control.get("verdict") != "FAIL":
        raise Refused(f"the verdict of the control is {control.get('verdict')!r}, not FAIL")
    change, gates = control[option], control["gates"]
    failed = {name: gate["value"] for name, gate in gates.items() if gate["pass"] is not True}
    if set(failed) != set(changes[change]) or set(gates) != set(run["gates"]):
        raise Refused(f"with {option}={change} the gates {sorted(failed)} fail, not {sorted(changes[change])}")
    unmeasured = [name for name, value in failed.items() if value is None or not math.isfinite(value)]
    if unmeasured:
        raise Refused(f"the control has no value of {unmeasured}")
    return "PASS", None, {"change": {option: change}, "failed_gates": {name: gates[name] for name in sorted(failed)}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="output folder of the acceptance run")
    parser.add_argument("control", type=Path, help="output folder of its negative control")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    tool = {"path": Path(__file__).name, "sha256": digest(Path(__file__).read_bytes()), "newton": newton.__file__}
    record = {"schema": SCHEMA, "verdict": "REFUSED", "reason": None, "shows": None, "judge": tool}
    try:
        contents = {}
        for name in ("run", "control"):
            path = getattr(args, name) / "criteria.json"
            content = path.read_bytes()
            contents[name] = json.loads(content)
            record[name] = {"path": str(path.resolve()), "sha256": digest(content)}
        record["source_sha"] = contents["run"].get("source_sha")
        record["verdict"], record["reason"], record["shows"] = judge(contents["run"], contents["control"])
    except (Refused, OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as failure:
        record["reason"] = str(failure) if isinstance(failure, Refused) else f"{type(failure).__name__}: {failure}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("verdict", "reason", "shows")}))
    return 0 if record["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
