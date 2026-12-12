# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check a single full contact or helix replay against this checkout. Never infer a suite verdict."""

import argparse
import hashlib
import json
from pathlib import Path

import newton

from .cable_benchmarks import RECIPES, check_metrics
from .cloth_contact_run import contact_totals
from .feature_verdict import run_identity, verdict
from .run_cable_benchmark import balance_peaks
from .run_rigid_contact import DT, PRESET, STEPS, judge

HERE = Path(__file__).resolve().parent
CLOTH = {"sphere": 750, "sphere_mesh": 750, "table": 750, "pair": 1500, "self-fold": 1300}
RIGID = ("rigid-pile", "box-pair", "centered")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_identity(record, expected):
    if not expected["clean"] or record["identity"] != expected or record["identity_end"] != expected:
        raise ValueError("Dirty checkout or mismatched commit, tree, code, import or inputs")
    if "source" in record and Path(record["environment"]["newton"]) != Path(record["source"]) / expected["newton"]:
        raise ValueError("Newton import does not belong to the recorded checkout")


def check_cloth_rows(rows, quality, summary):
    n = summary["planned_steps"]
    if len(rows) != n or len(quality) != n or summary["observer_errors"]:
        raise ValueError("Incomplete cloth observations")
    counts = contact_totals(r["contact_counts"] for r in rows)
    if counts != summary["contact_audit"] or counts["steps"] != n or any(v for k, v in counts.items() if k != "steps"):
        raise ValueError("Missing evaluations or dropped contacts")
    stopped = []
    for step, (row, frame) in enumerate(zip(rows, quality, strict=True), 1):
        if (
            row["request"] != step - 1
            or row["requested_dt_s"] != 0.002
            or row["stats_fresh"] is not True
            or row["generation"] != step
            or row["force_generation"] != step
        ):
            raise ValueError(f"Invalid cloth request or publication {step}")
        label = row["publication_status"]
        if label not in ("CONVERGED", "STOPPED_ACCEPTED") or (label == "CONVERGED") != (row["status"] == "success"):
            raise ValueError(f"Invalid publication status at step {step}")
        if label == "STOPPED_ACCEPTED":
            stopped.append(step)
        if frame["step"] != step or frame["geometry_checked"] is not (step in (1, n) or step % 25 == 0):
            raise ValueError(f"Invalid geometry sample at step {step}")
    if [s["step"] for s in summary["stopped_steps"]] != stopped or summary["publication_counts"] != {
        "CONVERGED": n - len(stopped),
        "STOPPED_ACCEPTED": len(stopped),
        "HARD_FAILURE": 0,
    }:
        raise ValueError("Publication counts differ from the trajectory")


def check_cloth(folder, case):
    manifest = json.loads((folder / "manifest.json").read_text())
    stack = case not in ("pair", "self-fold")
    recipe = HERE / "fixtures" / (f"cloth_stack_{case}_v1.json" if stack else "cloth_contact_v1.json")
    config = HERE / "fixtures/cloth_stack_point_cloud_v1.json" if stack else HERE / "cloth_contact_point_cloud_v1.json"
    identity = run_identity(newton.__file__, recipe, config)
    check_identity(manifest, identity)
    args, scene = manifest["arguments"], manifest["scene"]
    if (
        manifest["source_files_changed_during_run"]
        or manifest["git_status"]
        or manifest["status"] != "COMPLETE"
        or args["method"] != "point-cloud"
        or args["geometry_stride"] != 25
        or args["use_cuda_graph"] is not True
        or args["device"] != "cuda:0"
        or args["max_steps"] is not None
        or manifest["dt_s"] != 0.002
        or (not stack and args["kind"] != case)
        or scene["recipe"] != json.loads(recipe.read_text())
        or scene["method_config"] != json.loads(config.read_text())
    ):
        raise ValueError("Incorrect cloth run configuration")
    checksums = {s.split("  ", 1)[1]: s.split("  ", 1)[0] for s in (folder / "files.sha256").read_text().splitlines()}
    for name in ("manifest.json", "summary.json", "steps.jsonl", "quality.jsonl"):
        if digest(folder / name) != checksums[name]:
            raise ValueError(f"Changed cloth file {name}")
    path = folder / "summary.json"
    report = verdict(
        "cloth-observation", path, {"source_sha": identity["source_sha"], "device": "cuda:0", "precision": "fp32"}
    )
    summary = json.loads(path.read_text())
    if (
        report["status"] != "PASS"
        or summary["planned_steps"] != CLOTH[case]
        or summary["attempted_requests"] != CLOTH[case]
    ):
        raise ValueError("Incomplete or failed cloth run")
    check_cloth_rows(lines(folder / "steps.jsonl"), lines(folder / "quality.jsonl"), summary)


def check_helix(folder):
    receipt = json.loads((folder / "receipt.json").read_text())
    check_identity(receipt, run_identity(newton.__file__, HERE / "cable_recipes.json"))
    args = receipt["arguments"]
    expected = {
        "kind": "localized_helix",
        "segments": 360,
        "device": "cuda:0",
        "precision": "fp64",
        "pcg_mode": "production",
        "use_cuda_graph": True,
        "axis": 1,
        "angle": 0,
        "ea_multiplier": 1,
        "max_steps": None,
    }
    if (
        any(args[k] != v for k, v in expected.items())
        or receipt["precision"] != "fp64"
        or receipt["status"] != "MESH_SAMPLE"
        or receipt["checkpoint"] != {"step": 1500, "sha256": digest(folder / "checkpoint.npz")}
        or receipt["balance_sha256"] != digest(folder / "balance.json")
    ):
        raise ValueError("Incorrect helix configuration, status or checkpoint")
    recipe = RECIPES["localized_helix"]
    metrics = receipt["metrics"]
    history = json.loads((folder / "balance.json").read_text())
    peaks = balance_peaks(history, recipe["gates"], 3000)
    if peaks != receipt["balance_peaks"] or metrics["steps"] != 3000 or metrics["complete"] is not True:
        raise ValueError("Incomplete helix history")
    for block, peak in peaks.items():
        name = f"raw_{block}_residual"
        if metrics[name] != max(r[block] for r in history) or metrics[name + "_excess"] != peak["ratio"]:
            raise ValueError(f"Inconsistent {block} peak")
    check_metrics(recipe, metrics, accuracy=False)


def check_rigid(folder, case, precision, device):
    summary = json.loads((folder / "summary.json").read_text())
    identity = run_identity(newton.__file__, PRESET)
    check_identity(summary, identity)
    path = folder / "steps.jsonl"
    if (
        summary["source_sha"] != identity["source_sha"]
        or summary["case"] != case
        or summary["device"] != device
        or summary["precision"] != precision
        or summary["use_cuda_graph"] is not (device == "cuda:0")
        or summary["dt"] != DT
        or summary["steps"] != STEPS
        or summary["steps_sha256"] != digest(path)
    ):
        raise ValueError("Incorrect rigid run configuration or trajectory digest")
    rows = lines(path)
    failures = judge(rows, summary["initial_energy"])
    if (
        failures
        or summary["status"] != "COMPLETE"
        or summary["failures"]
        or summary["rollbacks"]
        or summary["converged"] != sum(r["converged"] for r in rows)
        or summary["stopped"] != [r["step"] for r in rows if not r["converged"]]
        or len({r["state_hash"] for r in rows}) != STEPS
    ):
        raise ValueError(f"Failed rigid trajectory or inconsistent summary: {failures}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*RIGID, *CLOTH, "localized_helix"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    args = parser.parse_args()
    if not args.folder.is_dir():
        print(f"NOT_RUN {args.case}: missing run directory")
        return 2
    try:
        if args.case in RIGID:
            if args.device != "cpu" and args.precision != "fp32":
                raise ValueError("Rigid GPU checks require FP32")
            check_rigid(args.folder, args.case, args.precision, args.device)
        elif args.device != "cuda:0" or args.precision != ("fp64" if args.case == "localized_helix" else "fp32"):
            raise ValueError("Incorrect device or precision")
        elif args.case == "localized_helix":
            check_helix(args.folder)
        else:
            check_cloth(args.folder, args.case)
    except (AssertionError, KeyError, ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"FAIL {args.case}: {error}")
        return 1
    print(f"PASS {args.case} {args.precision} {args.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
