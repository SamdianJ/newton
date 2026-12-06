# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic report of a P9f E4 run: the production Franka grasp in Model material mode.

An E4 run is ``example_monolithic_franka_grasp --friction-recipe <recipe> --output <dir>``. P9f has no E4 acceptance
judge (user decision 2026-12-06), so the report is always DIAGNOSTIC and holds no PASS: it says whether the run's
``summary.json`` is within the Franka gates of ``physical_gates_v2.json`` and which gates it misses, whether the run is
bound to the frozen E4 recipe, and the run's command. The binding is checked here again rather than taken from the
run's own flag: the recipe the run parsed must be the E4 recipe committed at the run's HEAD (sha256 and content),
FROZEN there, the checkout clean at the start and unchanged at the end, and no source file changed during the run.

An acceptance judge would also have to bind the gates and the gate code (``physical_gates.py``) to the run's HEAD,
record its own identity, and bind the run configuration (precision, device, CUDA graph, frozen asset inputs, command
flags); none of that is done here.

Usage: ``python -m scripts.monolithic_reference.friction_e4 <run dir>`` writes ``<run dir>/e4-report.json``.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from newton.examples.softbody.monolithic_franka import E4_RECIPE

from .physical_gates import GATES_PATH, evaluate_robot, load_gates

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def committed_recipe(head, root=ROOT):
    """The bytes of the E4 recipe committed at ``head``, read with git; a failure raises naming the commit."""
    result = subprocess.run(["git", "-C", str(root), "show", f"{head}:{E4_RECIPE}"], capture_output=True, check=False)
    if result.returncode != 0:
        message = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"git show {head}:{E4_RECIPE} failed in {root}: {message}")
    return result.stdout


def binding_problems(summary, record, committed=committed_recipe):
    """Every reason the run is not bound to the frozen E4 recipe; empty when it is.

    ``summary`` and ``record`` are the run's ``summary.json`` and ``friction-recipe.json`` (None when absent).
    """
    identity = summary.get("friction_recipe")
    if identity is None:
        return ["the summary has no friction_recipe: not a material-mode run"]
    problems = list(identity.get("not_bound") or [])
    if identity.get("recipe_bound") is not True and not problems:
        problems.append("the run did not record itself as bound")
    checkout, end = identity.get("checkout") or {}, identity.get("checkout_end")
    if "error" in checkout:
        problems.append(f"the run's checkout: {checkout['error']}")
    if end is None:
        problems.append("the run recorded no checkout at its end")
    elif end != checkout:
        problems.append("the checkout changed during the run")
    if checkout.get("git_status"):
        problems.append("the checkout has uncommitted changes")
    if identity.get("source_files_changed_during_run"):
        problems.append("source files changed during the run")
    head = checkout.get("head")
    if head is None:
        problems.append("the run recorded no HEAD")
        return list(dict.fromkeys(problems))
    try:
        data = committed(head)
    except ValueError as error:
        problems.append(str(error))
        return list(dict.fromkeys(problems))
    if hashlib.sha256(data).hexdigest() != identity.get("sha256"):
        problems.append(f"the recipe the run parsed is not {E4_RECIPE} at {head}")
    frozen = json.loads(data)
    if frozen.get("status") != "FROZEN":
        problems.append(f"{E4_RECIPE} at {head} is {frozen.get('status')!r}, not FROZEN")
    if record is None or record.get("recipe") != frozen:
        problems.append(f"friction-recipe.json does not hold {E4_RECIPE} at {head}")
    return list(dict.fromkeys(problems))


SUMMARY_FIELDS = ("complete", "counts", "maximum_penetration_m", "minimum_det_f")


def gates_diagnostic(summary, gates):
    """Where the summary stands against the Franka gates, in words that are not a verdict: ``within_gates`` and the
    failed gates. A summary without a field the gates read is outside them, with the field named."""
    counts = summary.get("counts")
    missing = [name for name in SUMMARY_FIELDS if name not in summary]
    if counts is not None and set(counts) != {"CONVERGED", "STOPPED_ACCEPTED", "HARD_FAILURE"}:
        missing.append("counts (CONVERGED, STOPPED_ACCEPTED and HARD_FAILURE)")
    if missing:
        return {"within_gates": False, "failures": [f"missing {name}" for name in missing], "steps": None}
    result = evaluate_robot(summary, gates)
    return {
        "within_gates": result["status"] == "PASS",
        "failures": result["failures"],
        "steps": result["steps"],
        "grasp_held": result["grasp"] == "PASS",
        "grasp_required": result["grasp_required"],
    }


def report_e4(run_dir, gates_path=GATES_PATH, committed=committed_recipe):
    """The diagnostic report of an E4 run directory: the Franka gate result and the recipe binding."""
    run_dir = Path(run_dir)
    summary_path, record_path, command_path = (
        run_dir / "summary.json",
        run_dir / "friction-recipe.json",
        run_dir / "command.json",
    )
    if not summary_path.is_file():
        raise ValueError(f"{run_dir} has no summary.json: the run did not close")
    summary = json.loads(summary_path.read_text())
    record = json.loads(record_path.read_text()) if record_path.is_file() else None
    franka = load_gates(gates_path)["robot"].get("franka-cube")
    if franka is None:
        raise ValueError(f"{gates_path} has no robot gates for franka-cube")
    problems = binding_problems(summary, record, committed)
    return {
        "scene": "E4",
        "verdict": "DIAGNOSTIC",
        "acceptance": "NOT_RUN: P9f has no E4 acceptance judge (user decision 2026-12-06)",
        "gates_diagnostic": gates_diagnostic(summary, franka),
        "recipe_bound": not problems,
        "not_bound": problems,
        "command": json.loads(command_path.read_text()).get("argv") if command_path.is_file() else None,
        "gates": str(gates_path),
        "gates_sha256": _sha256(gates_path),
        "recipe": E4_RECIPE,
        "head": ((summary.get("friction_recipe") or {}).get("checkout") or {}).get("head"),
        "report_tool_sha256": _sha256(__file__),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    report = report_e4(args.run_dir)
    (args.run_dir / "e4-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("verdict", "gates_diagnostic", "recipe_bound", "not_bound")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
