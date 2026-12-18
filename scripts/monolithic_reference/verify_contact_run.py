# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check a full replay or a fixed group of contact replays against this checkout."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

import newton

from .cable_benchmarks import RECIPES, check_metrics
from .cloth_contact_run import contact_totals
from .feature_verdict import run_identity, valid_publication, verdict
from .rigid_scenes import FIXTURE as SCENES
from .rigid_scenes import Geometry, centroid, volume
from .rigid_scenes import inertia as inertia_of
from .rigid_scenes import rotation as quat_rotation
from .rigid_scenes import setup as scene_setup
from .run_cable_benchmark import balance_peaks, checkpoint_state, state_digest
from .run_rigid_contact import (
    DT,
    PRESET,
    STEPS,
    bounding_radii,
    depths,
    initial_rotations,
    judge,
    penetration_peaks,
    rotations,
    setup,
    surface_motion,
)
from .run_rigid_scene import CASES as SCENE_CASES
from .run_rigid_scene import energy_of, rise, steps_of
from .run_rigid_scene import judge as scene_judge
from .run_rigid_scene import origins as scene_origins
from .run_rigid_scene import peaks as scene_peaks

HERE = Path(__file__).resolve().parent
CLOTH = {"sphere": 750, "sphere_mesh": 750, "table": 750, "pair": 1500, "self-fold": 1300}
RIGID = ("rigid-pile", "box-pair", "centered")
#: Agreement of motions and depths recomputed from the recorded poses with the recorded values [m].
REPLAY_TOLERANCE = 1e-12
#: Unit-length tolerance of recorded quaternions, and their agreement with the preset at the start.
QUATERNION_TOLERANCE = 1e-6
#: Agreement of a scene run's initial pose with the scene [m, quaternion components] (FP32 rounding).
INITIAL_TOLERANCE = 1e-6
#: Agreement of a scene run's initial velocities with the scene [m/s, rad/s].
VELOCITY_TOLERANCE = 1e-5
#: Agreement of recorded masses with the scene's density times volume (relative).
MASS_TOLERANCE = 1e-5
#: Agreement of recomputed energies with the recorded ones [J].
ENERGY_TOLERANCE = 1e-9
#: Agreement of recorded rates with the recorded poses per precision: |v h - dx| [m] and |omega h - rotation|
#: [rad]. The solver recovers v = dx / h and omega from (R - R_n) R^T / h, so only rounding of the stored
#: state remains: at most 6e-8 m and 1.8e-7 rad in FP32 and 1e-15 in FP64 over the E4 runs, at up to
#: 0.19 rad per step.
RATE_TOLERANCE = {"fp32": 5e-7, "fp64": 1e-10}
#: Exit status of an invalid invocation, distinct from 2 (a missing run).
USAGE_ERROR = 3


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(USAGE_ERROR, f"{self.prog}: error: {message}\n")


def artifacts(folder):
    """SHA256 of every file in a run directory, by relative path: the bytes a verdict judged."""
    return {str(path.relative_to(folder)): digest(path) for path in sorted(folder.rglob("*")) if path.is_file()}


def digest(path):
    return digest_bytes(path.read_bytes())


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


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


def cloth_inputs(case):
    """The recipe and point-cloud configuration of an E2 cloth case, as its registered cloth-point-cloud job runs it."""
    if case == "pair":
        return HERE / "fixtures/cloth_contact_v1.json", HERE / "cloth_contact_point_cloud_v1.json"
    if case == "self-fold":
        return HERE / "fixtures/cloth_contact_v1.json", HERE / "fixtures/cloth_contact_self_fold_point_cloud_v1.json"
    return HERE / f"fixtures/cloth_stack_{case}_v1.json", HERE / "fixtures/cloth_stack_point_cloud_v1.json"


def check_cloth(folder, case):
    manifest = json.loads((folder / "manifest.json").read_text())
    recipe, config = cloth_inputs(case)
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
        or (case in ("pair", "self-fold") and args["kind"] != case)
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
    """Reconstruct motions and contact depths from the recorded poses and bind the control or impact case
    inside the hashed steps."""
    expected = setup(case, device, precision)
    if not rows or rows[0].get("setup") != expected or rows[0]["initial_energy"] != energy:
        raise ValueError("Mismatched initial state or rigid configuration")
    objects = expected["objects"]
    radii = bounding_radii(objects)
    previous = np.asarray(rows[0]["initial_position"], dtype=float)
    previous_q = np.asarray(rows[0]["initial_rotation"], dtype=float)
    positions = np.array([obj["pos"] for obj in objects], dtype=np.float32)
    rotations0 = np.array(initial_rotations(objects), dtype=np.float32)
    if (
        not np.array_equal(previous, positions)
        or previous_q.shape != rotations0.shape
        or not np.allclose(previous_q, rotations0, rtol=0.0, atol=QUATERNION_TOLERANCE)
    ):
        raise ValueError("Incorrect rigid initial positions or rotations")
    for row in rows:
        pos = np.asarray(row["position"], dtype=float)
        quat = np.asarray(row["rotation"], dtype=float)
        if pos.shape != previous.shape or not np.array_equal(pos[:, 2], row["z"]) or not np.isfinite(pos).all():
            raise ValueError("Missing or invalid rigid positions")
        if (
            quat.shape != previous_q.shape
            or not np.isfinite(quat).all()
            or np.abs(np.linalg.norm(quat, axis=1) - 1.0).max() > QUATERNION_TOLERANCE
        ):
            raise ValueError("Missing, non-unit or invalid rigid rotations")
        if float(np.linalg.norm(pos - previous, axis=1).max()) != row["step_motion"]:
            raise ValueError("Inconsistent rigid motion")
        # Recomputed on another machine, matrix products may differ in the last bits.
        if abs(surface_motion(previous, previous_q, pos, quat, radii) - row["surface_motion"]) > REPLAY_TOLERANCE:
            raise ValueError("Inconsistent rigid surface motion")
        overlap, pairs = depths(pos, rotations(quat), objects)
        recorded = row["penetration_pairs"]
        if (
            not isinstance(recorded, dict)
            or recorded.keys() != pairs.keys()
            or any(abs(depth - recorded[name]) > REPLAY_TOLERANCE for name, depth in pairs.items())
            or (overlap >= 0) is not row["impact"]
        ):
            raise ValueError("Recorded contact depths differ from the recorded poses")
        previous, previous_q = pos, quat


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
    detail = {
        "converged": sum(r["converged"] for r in rows),
        "stopped": [r["step"] for r in rows if not r["converged"] and not r["rollback"]],
        "rollbacks": [r["step"] for r in rows if r["rollback"]],
        "penetration_peaks": penetration_peaks(rows),
    }
    if (
        summary["failures"] != failures
        or summary["status"] != ("FAIL" if failures else "COMPLETE")
        or any(summary[key] != value for key, value in detail.items())
    ):
        raise ValueError(f"Summary disagrees with the recorded steps: {failures}")
    if len({r["state_hash"] for r in rows}) != STEPS:
        failures = sorted({*failures, "repeated state"})
    return {"failures": failures, **detail}


def check_scene_start(row, config, fixture):
    """Bind a scene run's first row to the scene: initial centers of mass, orientations and velocities,
    masses from the scene's density and the shapes' own volumes, gravity, positive definite inertias and
    the initial energy recomputed from them. Returns masses, inertias and gravity."""
    bodies = [b for b in config["spec"]["bodies"] if not b["static"]]
    keys = ("initial_position", "initial_rotation", "initial_velocity", "initial_omega", "mass", "inertia", "gravity")
    if any(row.get(key) is None for key in keys):
        raise ValueError("Missing initial scene state or mass properties")
    com, quat, velocity, omega, mass, inertia, gravity = (np.asarray(row[key], dtype=float) for key in keys)
    n = len(bodies)
    shapes = (com.shape, quat.shape, velocity.shape, omega.shape, mass.shape, inertia.shape, gravity.shape)
    if shapes != ((n, 3), (n, 4), (n, 3), (n, 3), (n,), (n, 3, 3), (3,)):
        raise ValueError("Initial scene state does not match the scene's dynamic bodies")
    expected_quat = np.array([np.asarray(b["quat"], dtype=float) / np.linalg.norm(b["quat"]) for b in bodies])
    expected_com = np.array(
        [
            np.asarray(b["pos"], dtype=float) + quat_rotation(b["quat"]) @ centroid(b["shape"], fixture["meshes"])
            for b in bodies
        ]
    )
    sign = np.where(np.sum(quat * expected_quat, axis=1) < 0, -1.0, 1.0)[:, None]
    if not np.allclose(com, expected_com, rtol=0.0, atol=INITIAL_TOLERANCE) or not np.allclose(
        quat * sign, expected_quat, rtol=0.0, atol=INITIAL_TOLERANCE
    ):
        raise ValueError("Initial scene pose differs from the scene")
    lin = [b["lin_vel"] for b in bodies]
    ang = [b["ang_vel"] for b in bodies]
    if not np.allclose(velocity, lin, rtol=0.0, atol=VELOCITY_TOLERANCE) or not np.allclose(
        omega, ang, rtol=0.0, atol=VELOCITY_TOLERANCE
    ):
        raise ValueError("Initial scene velocities differ from the scene")
    density_mass = np.array([b["density"] * volume(b["shape"], fixture["meshes"]) for b in bodies])
    if not np.allclose(mass, density_mass, rtol=MASS_TOLERANCE, atol=0.0):
        raise ValueError("Recorded masses differ from the scene's densities and volumes")
    # The Model keeps gravity in FP32.
    if not np.allclose(gravity, config["spec"]["gravity"], rtol=1e-6, atol=0.0):
        raise ValueError("Recorded gravity differs from the scene")
    density_inertia = np.array([inertia_of(b["shape"], fixture["meshes"], b["density"]) for b in bodies])
    scale = np.abs(density_inertia).max(axis=(1, 2))[:, None, None]
    if not (np.abs(inertia - density_inertia) <= MASS_TOLERANCE * scale).all():
        raise ValueError("Recorded inertias differ from the scene's densities and shapes")
    energy = energy_of(mass, inertia, gravity, com, quat, velocity, omega)
    if abs(energy - row["initial_energy"]) > ENERGY_TOLERANCE:
        raise ValueError("Recorded initial energy differs from the initial state")
    return mass, inertia, gravity


def check_scene_rates(previous, row, quat, dt, tolerance):
    """The recorded velocities of a published step must be the solver's recovery from its poses:
    v = (c - c_n) / h, and omega the axial part of (R - R_n) R^T / h, within ``tolerance`` [m or rad]."""
    p0, q0 = np.asarray(previous[0], dtype=float), np.asarray(previous[1], dtype=float)
    p1 = np.asarray(row["position"], dtype=float)
    if (np.abs(np.asarray(row["velocity"], dtype=float) * dt - (p1 - p0)) > tolerance).any():
        raise ValueError("Recorded velocities differ from the recorded positions")
    for k, (a, b) in enumerate(zip(q0, quat, strict=True)):
        r0, r1 = quat_rotation(a), quat_rotation(b)
        m = (r1 - r0) @ r1.T
        turn = 0.5 * np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
        if (np.abs(np.asarray(row["omega"][k], dtype=float) * dt - turn) > tolerance).any():
            raise ValueError("Recorded angular velocities differ from the recorded rotations")


def check_scene_rows(rows, config, fixture, geometry):
    """Replay the recorded steps of a scene run: the first row binds to the scene (``check_scene_start``),
    and every row's contact depths, surface motions, separations and energy are recomputed from its
    recorded state and compared with what was recorded."""
    mass, inertia, gravity = check_scene_start(rows[0], config, fixture)
    previous = (rows[0]["initial_position"], rows[0]["initial_rotation"])
    initial = geometry.separations(*scene_origins(config, fixture, *previous))
    recorded = rows[0].get("initial_separation")
    if (
        not isinstance(recorded, dict)
        or recorded.keys() != initial.keys()
        or any(abs(value - recorded[name]) > REPLAY_TOLERANCE for name, value in initial.items())
    ):
        raise ValueError("Recorded initial separations differ from the initial pose")
    count = len(previous[0])
    shapes = (("position", (count, 3)), ("rotation", (count, 4)), ("velocity", (count, 3)), ("omega", (count, 3)))
    for row in rows:
        if any(np.shape(row.get(key)) != shape for key, shape in shapes):
            raise ValueError("Missing or extra bodies in a recorded scene step")
        quat = np.asarray(row["rotation"], dtype=float)
        if not np.isfinite(quat).all() or np.abs(np.linalg.norm(quat, axis=1) - 1.0).max() > QUATERNION_TOLERANCE:
            raise ValueError("Missing, non-unit or invalid scene rotations")
        depths = geometry.depths(*scene_origins(config, fixture, row["position"], quat))
        recorded = row["depths"]
        if recorded.keys() != depths.keys() or any(
            abs(depth - recorded[name]) > REPLAY_TOLERANCE for name, depth in depths.items()
        ):
            raise ValueError("Recorded contact depths differ from the recorded poses")
        motion = geometry.motions(previous, (row["position"], quat))
        recorded = row.get("motion")
        if (
            not isinstance(recorded, list)
            or len(recorded) != len(motion)
            or any(abs(a - b) > REPLAY_TOLERANCE for a, b in zip(motion, recorded, strict=True))
        ):
            raise ValueError("Recorded surface motions differ from the recorded poses")
        separation = geometry.separations(*scene_origins(config, fixture, row["position"], quat))
        recorded = row.get("separation")
        if (
            not isinstance(recorded, dict)
            or recorded.keys() != separation.keys()
            or any(abs(value - recorded[name]) > REPLAY_TOLERANCE for name, value in separation.items())
        ):
            raise ValueError("Recorded separations differ from the recorded poses")
        if not row["rollback"]:
            check_scene_rates(previous, row, quat, config["spec"]["dt"], RATE_TOLERANCE[config["precision"]])
        energy = energy_of(mass, inertia, gravity, row["position"], quat, row["velocity"], row["omega"])
        if abs(energy - row["energy"]) > ENERGY_TOLERANCE:
            raise ValueError("Recorded energy differs from the recorded state")
        previous = (row["position"], quat)


def check_scene(folder, case, precision, device):
    """Check an E4 rigid scene run: identity, configuration, the recorded steps, contact depths recomputed
    from the recorded poses, the judgement and its summary."""
    scene, policy, refine = SCENE_CASES[case]
    summary = json.loads((folder / "summary.json").read_text())
    check_identity(summary, run_identity(newton.__file__, SCENES))
    config = scene_setup(scene, policy, precision, device, refine)
    path = folder / "steps.jsonl"
    steps = steps_of(config)
    if (
        summary["scene"] != scene
        or summary["policy"] != policy
        or summary["precision"] != precision
        or summary["device"] != device
        or summary["refine"] != refine
        or summary["use_cuda_graph"] is not config["use_cuda_graph"]
        or type(summary.get("graph_replays")) is not int
        or (summary["graph_replays"] > 0) is not config["use_cuda_graph"]
        or summary.get("state_dtype") != {"fp32": "float32", "fp64": "float64"}[precision]
        or summary.get("state_device") != device
        or summary["steps"] != steps
        or summary["steps_sha256"] != digest(path)
    ):
        raise ValueError("Incorrect scene run configuration, state precision or trajectory digest")
    rows = lines(path)
    if not rows or rows[0].get("setup") != config or rows[0].get("initial_energy") != summary["initial_energy"]:
        raise ValueError("Mismatched scene configuration or initial energy")
    geometry = Geometry(config)
    limits = geometry.limits()
    fixture = json.loads(SCENES.read_bytes())
    passage = geometry.passage_limits()
    check_scene_rows(rows, config, fixture, geometry)
    failures = scene_judge(rows, summary["initial_energy"], limits, steps, passage)
    detail = {
        "converged": sum(r["converged"] for r in rows),
        "stopped": [[r["step"], r["reason"]] for r in rows if not r["converged"] and not r["rollback"]],
        "rollbacks": [r["step"] for r in rows if r["rollback"]],
        "penetration_peaks": scene_peaks(rows),
    }
    if (
        summary["failures"] != failures
        or summary["limits"] != limits
        or summary.get("passage_limits") != {name: limit for name, (_, _, limit) in passage.items()}
        or summary.get("energy_rise_max") != rise(rows, summary["initial_energy"])
        or summary["status"] != ("FAIL" if failures else "COMPLETE")
        or any(summary[key] != value for key, value in detail.items())
    ):
        raise ValueError(f"Summary disagrees with the recorded steps: {failures}")
    return {"failures": failures, **detail}


def main(argv=None):
    parser = _Parser(description=__doc__)
    parser.add_argument("case", choices=(*RIGID, *CLOTH, *SCENE_CASES, "localized_helix", "E2", "E3", "E4"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp64"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    parser.add_argument("--output", type=Path, help="write the verdict, bound to this checkout, as JSON")
    args = parser.parse_args(argv)
    if args.case not in ("E2", "E3", "E4"):
        if not args.precision or not args.device:
            parser.error("Single runs require --precision and --device")
        runs = [(args.case, args.folder, args.precision, args.device)]
    elif args.precision or args.device:
        parser.error("Group checks have fixed precisions and devices")
    elif args.case == "E2":
        runs = [(case, args.folder / f"cloth-{case}", "fp32", "cuda:0") for case in CLOTH]
    elif args.case == "E4":
        runs = [(case, args.folder / f"{case}-{p}", p, "cuda:0") for case in SCENE_CASES for p in ("fp32", "fp64")]
    else:
        runs = [(case, args.folder / f"{case}-{p}", p, "cpu") for case in RIGID for p in ("fp32", "fp64")]
        runs.extend((case, args.folder / f"{case}-cuda-fp32", "fp32", "cuda:0") for case in RIGID)
    checked = [check_run(case, folder, p, d) for case, folder, p, d in runs]
    results = [code for code, _ in checked]
    counts = {"PASS": results.count(0), "FAIL": results.count(1), "NOT_RUN": results.count(2)}
    code = 1 if 1 in results else max(results)
    if args.case in ("E2", "E3", "E4"):
        print(f"{args.case} " + " ".join(f"{key}={value}" for key, value in counts.items()))
    if args.output is not None:
        rigid = [PRESET] if any(case in RIGID for case, *_ in runs) else []
        rigid += [SCENES] if any(case in SCENE_CASES for case, *_ in runs) else []
        record = {
            "tool": "verify_contact_run",
            "case": args.case,
            "identity": run_identity(newton.__file__, *rigid),
            "runs": [record for _, record in checked],
            "counts": counts,
            "exit": code,
        }
        args.output.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    return code


def check_run(case, folder, precision, device):
    """Check one replay: 0 PASS, 1 FAIL, 2 NOT_RUN, with a record of the result and its reasons."""
    label = f"{case} {precision} {device}"
    record = {"case": case, "folder": str(folder), "precision": precision, "device": device}
    if not folder.is_dir():
        print(f"NOT_RUN {label}: missing run directory")
        record.update(result="NOT_RUN", reason="missing run directory")
        return 2, record
    record["files"] = artifacts(folder)
    detail = None
    try:
        if case in RIGID:
            if device != "cpu" and precision != "fp32":
                raise ValueError("Rigid GPU checks require FP32")
            detail = check_rigid(folder, case, precision, device)
        elif case in SCENE_CASES:
            detail = check_scene(folder, case, precision, device)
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
        record.update(result="FAIL", reason=str(error))
        return 1, record
    if detail is not None:
        record.update(detail)
        peaks = " ".join(
            f"{name}={peak['depth']:.6g}@{peak['step']}" for name, peak in detail["penetration_peaks"].items()
        )
        stopped = [s[0] if isinstance(s, list) else s for s in detail["stopped"]]
        rollbacks = f" rollbacks={len(detail['rollbacks'])}" if detail.get("rollbacks") else ""
        label = f"{label}: stopped={stopped}{rollbacks} peaks {peaks}"
        if detail["failures"]:
            print(f"FAIL {label} failures={detail['failures']}")
            record.update(result="FAIL", reason=", ".join(detail["failures"]))
            return 1, record
    print(f"PASS {label}")
    record["result"] = "PASS"
    return 0, record


if __name__ == "__main__":
    raise SystemExit(main())
