# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check a full replay or a fixed group of contact replays against this checkout."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

import newton

from .cable_benchmarks import RECIPES, check_metrics
from .cloth_contact_run import contact_totals
from .feature_verdict import run_identity, valid_publication, verdict
from .run_cable_benchmark import balance_peaks, checkpoint_state, state_digest
from .run_rigid_contact import DT, PRESET, STEPS, judge, setup

HERE = Path(__file__).resolve().parent
CLOTH = {"sphere": 750, "sphere_mesh": 750, "table": 750, "pair": 1500, "self-fold": 1300}
RIGID = ("rigid-pile", "box-pair", "centered")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Invalid record in {path.name}")
    return rows


def check_identity(record, expected):
    if not expected["clean"] or record["identity"] != expected or record["identity_end"] != expected:
        raise ValueError("Dirty checkout or mismatched commit, tree, code, import or inputs")
    if "arguments" in record and (
        not record.get("source") or Path(record["environment"]["newton"]) != Path(record["source"]) / expected["newton"]
    ):
        raise ValueError("Newton import does not belong to the recorded checkout")


def check_cloth_rows(rows, quality, summary, config):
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
        diagnostics = row["method_diagnostics"]
        if (
            diagnostics["method"] != config["method"]
            or diagnostics["enabled"] is not True
            or diagnostics["force_valid"] is not True
            or diagnostics["generation"] != step
            or any(diagnostics["configuration"].get(k) != v for k, v in config.items() if k != "method")
        ):
            raise ValueError(f"Invalid cloth contact configuration or feedback at step {step}")
        label = row["publication_status"]
        if label not in ("CONVERGED", "STOPPED_ACCEPTED") or not valid_publication(row["status"], label == "CONVERGED"):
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


def check_cloth_files(folder, steps):
    """Check the saved geometry and every published configuration in contiguous order."""
    checksums = {}
    for line in (folder / "files.sha256").read_text().splitlines():
        value, name = line.split("  ", 1)
        if name in checksums or Path(name).name != name:
            raise ValueError("Invalid cloth file inventory")
        checksums[name] = value
    chunks = sorted(folder.glob("states-*.npz"))
    for name in (
        "manifest.json",
        "summary.json",
        "steps.jsonl",
        "quality.jsonl",
        "mesh.npz",
        "initial-geometry.json",
        *(p.name for p in chunks),
    ):
        if checksums.get(name) != digest(folder / name):
            raise ValueError(f"Missing or changed cloth file {name}")
    with np.load(folder / "mesh.npz", allow_pickle=False) as mesh:
        reference = mesh["reference"]
        if reference.ndim != 2 or reference.shape[1] != 3 or not len(reference) or not np.isfinite(reference).all():
            raise ValueError("Invalid cloth reference positions")
    count = 0
    for i, path in enumerate(chunks):
        with np.load(path, allow_pickle=False) as chunk:
            n = len(chunk["step"])
            if (
                path.name != f"states-{i:04d}.npz"
                or not n
                or not np.array_equal(chunk["step"], np.arange(count + 1, count + n + 1))
            ):
                raise ValueError("Missing or reordered cloth frames")
            for key in ("x", "v"):
                values = chunk[key]
                if values.shape != (n, *reference.shape) or not np.isfinite(values).all():
                    raise ValueError("Invalid cloth state")
            count += n
    if count != steps:
        raise ValueError("Incomplete cloth trajectory")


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
        or manifest["source_sha"] != identity["source_sha"]
        or manifest["device"] != "cuda:0"
        or manifest["planned_steps"] != CLOTH[case]
        or args["precision"] != "fp32"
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
    check_cloth_files(folder, CLOTH[case])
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
    check_cloth_rows(lines(folder / "steps.jsonl"), lines(folder / "quality.jsonl"), summary, scene["method_config"])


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
        or receipt["checkpoint"]
        != {
            "step": 1500,
            "sha256": digest(folder / "checkpoint.npz"),
            "restored_state": checkpoint_state(folder / "checkpoint.npz", 1500, 360),
        }
        or receipt["final_sha256"] != digest(folder / "final.npz")
        or receipt["balance_sha256"] != digest(folder / "balance.json")
    ):
        raise ValueError("Incorrect helix configuration, status or checkpoint")
    recipe = RECIPES["localized_helix"]
    metrics = receipt["metrics"]
    history = json.loads((folder / "balance.json").read_text())
    with np.load(folder / "final.npz", allow_pickle=False) as data:
        state_digest(data["positions"], data["theta"], data["reference_twist"], 360)
    for row in history:
        if (
            row["converged"] is not True
            or type(row["iterations"]) is not int
            or row["iterations"] < 0
            or type(row["row"]) is not int
            or not 0 <= row["row"] < 3 * 361
            or any(
                type(row[k]) not in (int, float) or not np.isfinite(row[k]) or row[k] < 0
                for k in ("max_r", "tau", "reference_max")
            )
        ):
            raise ValueError("Invalid helix step diagnostic")
    peaks = balance_peaks(history, recipe["gates"], 3000)
    if peaks != receipt["balance_peaks"] or metrics["steps"] != 3000 or metrics["complete"] is not True:
        raise ValueError("Incomplete helix history")
    for block, peak in peaks.items():
        name = f"raw_{block}_residual"
        if metrics[name] != max(r[block] for r in history) or metrics[name + "_excess"] != peak["ratio"]:
            raise ValueError(f"Inconsistent {block} peak")
    check_metrics(recipe, metrics, accuracy=False)


def check_rigid_setup(rows, energy, case, precision, device):
    """Reconstruct displacements and bind the control or impact case inside the hashed steps."""
    expected = setup(case, device, precision)
    if not rows or rows[0].get("setup") != expected or rows[0]["initial_energy"] != energy:
        raise ValueError("Mismatched initial state or rigid configuration")
    previous = np.asarray(rows[0]["initial_position"], dtype=float)
    positions = np.array([obj["pos"] for obj in expected["objects"]], dtype=np.float32)
    if not np.array_equal(previous, positions):
        raise ValueError("Incorrect rigid initial positions")
    for row in rows:
        pos = np.asarray(row["position"], dtype=float)
        if pos.shape != previous.shape or not np.array_equal(pos[:, 2], row["z"]) or not np.isfinite(pos).all():
            raise ValueError("Missing or invalid rigid positions")
        if float(np.linalg.norm(pos - previous, axis=1).max()) != row["step_motion"]:
            raise ValueError("Inconsistent rigid motion")
        previous = pos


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
    check_rigid_setup(rows, summary["initial_energy"], case, precision, device)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*RIGID, *CLOTH, "localized_helix", "E2", "E3"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp64"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    args = parser.parse_args(argv)
    if args.case not in ("E2", "E3"):
        if not args.precision or not args.device:
            parser.error("Single runs require --precision and --device")
        return check_run(args.case, args.folder, args.precision, args.device)

    if args.precision or args.device:
        parser.error("Group checks have fixed precisions and devices")
    if args.case == "E2":
        runs = [(case, f"cloth-{case}", "fp32", "cuda:0") for case in CLOTH]
    else:
        runs = [(case, f"{case}-{p}", p, "cpu") for case in RIGID for p in ("fp32", "fp64")]
        runs.extend((case, f"{case}-cuda-fp32", "fp32", "cuda:0") for case in RIGID)
    results = [check_run(case, args.folder / name, p, d) for case, name, p, d in runs]
    print(f"{args.case} PASS={results.count(0)} FAIL={results.count(1)} NOT_RUN={results.count(2)}")
    return 1 if 1 in results else max(results)


def check_run(case, folder, precision, device):
    label = f"{case} {precision} {device}"
    if not folder.is_dir():
        print(f"NOT_RUN {label}: missing run directory")
        return 2
    try:
        if case in RIGID:
            if device != "cpu" and precision != "fp32":
                raise ValueError("Rigid GPU checks require FP32")
            check_rigid(folder, case, precision, device)
        elif device != "cuda:0" or precision != ("fp64" if case == "localized_helix" else "fp32"):
            raise ValueError("Incorrect device or precision")
        elif case == "localized_helix":
            check_helix(folder)
        else:
            check_cloth(folder, case)
    except (
        AssertionError,
        AttributeError,
        OverflowError,
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        EOFError,
        zipfile.BadZipFile,
    ) as error:
        print(f"FAIL {label}: {error}")
        return 1
    print(f"PASS {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
