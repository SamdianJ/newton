# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Replay the two-box edge impact and the full four-body pile from rest."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton
from newton._src.solvers.monolithic import inspection

from .articulation_oracle import transform
from .feature_verdict import end_identity, run_identity, valid_publication

DT = 0.002
STEPS = 68
HALF = (0.05, 0.04)
PRESET = Path(__file__).with_name("fixtures") / "rigid_pile_v1.json"


def setup(case, device, precision):
    """Bind the derived initial conditions and solver settings to the trajectory."""
    objects = json.loads(PRESET.read_bytes())["objects"]
    if case != "rigid-pile":
        objects = objects[:2]
    if case == "centered":
        objects[1]["pos"][0] = 0.0
    return {
        "case": case,
        "objects": objects,
        "device": device,
        "precision": precision,
        "dt": DT,
        "options": {
            "friction_velocity_scale": 0.01,
            "contact_stiffness": 1e7,
            "friction_coefficient": 0.5,
            "publish_policy": "current_iterate",
            "alignment_policy": "guard",
            "newton_max_iterations": 20,
            "pcg_mode": SolverMonolithic.PCGMode.PRODUCTION.value,
            "use_cuda_graph": device.startswith("cuda"),
        },
    }


def build(case, device, precision):
    """Preserve body order, free-joint frames, zero margins and the preset's initial velocities."""
    config = setup(case, device, precision)
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    b.add_shape_plane(
        body=-1,
        width=0.0,
        length=0.0,
        cfg=b.ShapeConfig(density=0.0, margin=0.0, has_particle_collision=False),
        label="ground",
    )
    for obj in config["objects"]:
        # For these four poses the only nonzero angles are x and z, in intrinsic XYZ order.
        x, _, z = np.deg2rad(obj["rot"]) / 2
        sx, cx, sz, cz = np.sin(x), np.cos(x), np.sin(z), np.cos(z)
        pose = wp.transform(wp.vec3(*obj["pos"]), wp.quat(sx * cz, -sx * sz, cx * sz, cx * cz))
        name = obj["id"]
        body = b.add_link(xform=pose, label=name)
        joint = b.add_joint_free(body, parent_xform=pose, label=f"{name}_free")
        b.add_articulation([joint])
        cfg = b.ShapeConfig(density=obj["density"], margin=0.0, has_particle_collision=False)
        if obj["shape"] == "box":
            hx, hy, hz = obj["half_extents"]
            b.add_shape_box(body, hx=hx, hy=hy, hz=hz, cfg=cfg, label=name)
        elif obj["shape"] == "sphere":
            b.add_shape_sphere(body, radius=obj["radius"], cfg=cfg, label=name)
        else:
            b.add_shape_capsule(body, radius=obj["radius"], half_height=obj["half_height"], cfg=cfg, label=name)
        start = b.joint_qd_start[joint]
        b.joint_qd[start : start + 6] = obj["lin_vel"] + obj["ang_vel"]
    model = b.finalize(device=device)
    options = config["options"].copy()
    options["pcg_mode"] = SolverMonolithic.PCGMode(options["pcg_mode"])
    solver = SolverMonolithic(model, precision=SolverMonolithic.Precision(precision), **options)
    return model, solver


def depths(p, r):
    """Use separating axes for the unequal boxes, independently of the contact sampler."""
    a, b = r[0], r[1]
    axes = np.vstack((a.T, b.T, np.cross(a.T[:, None], b.T[None]).reshape(9, 3)))
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-12]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    extent = sum(h * np.abs(axes @ q).sum(axis=1) for h, q in zip(HALF, (a, b), strict=True))
    overlap = float(np.min(extent - np.abs(axes @ (p[0] - p[1]))))
    depth = max(0.0, overlap, *(h * np.abs(r[i, 2]).sum() - p[i, 2] for i, h in enumerate(HALF)))
    if len(p) == 4:
        # Distance to a solid is 1-Lipschitz. Include half the sampling pitch to
        # bound the entire capsule axis, including points between samples.
        axis = p[3] + np.linspace(-0.06, 0.06, 601)[:, None] * r[3, :, 2]
        for points, radius in ((p[2:3], 0.04), (axis, 0.0251)):
            depth = max(depth, radius - points[:, 2].min())
            for i, h in enumerate(HALF):
                outside = np.maximum(np.abs((points - p[i]) @ r[i]) - h, 0)
                depth = max(depth, radius - np.linalg.norm(outside, axis=1).min())
        depth = max(depth, 0.0651 - np.linalg.norm(axis - p[2], axis=1).min())
    return overlap, float(depth)


def measure(history, mass, inertia):
    p = history.rigid_com.numpy().astype(float)
    v = history.rigid_v_com.numpy().astype(float)
    rot = np.stack([transform(np.r_[np.zeros(3), q])[:3, :3] for q in history.rigid_rotation.numpy()])
    omega = np.einsum("nji,nj->ni", rot, history.rigid_omega.numpy())
    energy = mass @ (9.81 * p[:, 2] + 0.5 * np.sum(v * v, axis=1)) + 0.5 * np.einsum("ni,nij,nj", omega, inertia, omega)
    overlap, depth = depths(p, rot)
    return p, {"energy": float(energy), "penetration": depth, "impact": bool(overlap >= 0)}


def judge(rows, initial_energy):
    """Return physical or completeness failures. Stopped publications remain distinct."""
    failures = []
    if [r["step"] for r in rows] != list(range(1, STEPS + 1)):
        failures.append("incomplete")
    if not any(r["impact"] is True for r in rows) or any(type(r["impact"]) is not bool for r in rows):
        failures.append("no impact")
    if not np.isfinite(initial_energy) or initial_energy <= 0:
        failures.append("invalid initial energy")
    for row in rows:
        if not valid_publication(row["status"], row["converged"]):
            failures.append("inconsistent publication")
        if row["rollback"] is not False or row["advanced"] is not True or row["step_motion"] <= 0:
            failures.append("no progress")
        values = [row[k] for k in ("energy", "penetration", "step_motion")]
        if not np.isfinite(values).all() or min(values) < 0:
            failures.append("invalid measurement")
        # Use the existing rigid-stack depth bound and the smallest radius in the pile.
        if row["penetration"] > 0.002:
            failures.append("penetration")
        if row["step_motion"] > 0.025:
            failures.append("discontinuous motion")
        if row["energy"] > initial_energy:
            failures.append("energy increase")
    return sorted(set(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("rigid-pile", "box-pair", "centered"), required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.steps <= STEPS:
        parser.error(f"--steps must be in [1,{STEPS}]")
    args.output.mkdir(parents=True)
    identity = run_identity(newton.__file__, PRESET)
    model, solver = build(args.case, args.device, args.precision)
    state, control = solver.create_state(dt=DT), solver.create_control()
    mass, inertia = model.body_mass.numpy().astype(float), model.body_inertia.numpy().astype(float)
    previous, initial = measure(state._monolithic_coupled, mass, inertia)
    rows = []
    with (args.output / "steps.jsonl").open("w") as stream:
        for step in range(1, args.steps + 1):
            solver.step(state, state, control, dt=DT)
            stats = solver.last_stats
            pos, row = measure(state._monolithic_coupled, mass, inertia)
            motion = float(np.max(np.linalg.norm(pos - previous, axis=1)))
            snapshot = inspection.capture(solver, state)
            hashes = {
                key: hashlib.sha256(value.tobytes()).hexdigest()
                for key, value in snapshot["arrays"].items()
                if snapshot["schema"]["fields"][key]["binding"] == "state"
            }
            if step == 1:
                row["setup"] = setup(args.case, str(model.device), solver.precision.value)
                row["initial_energy"] = initial["energy"]
                row["initial_position"] = previous.tolist()
            row.update(
                position=pos.tolist(),
                state_hash=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                step=step,
                step_motion=motion,
                advanced=motion > 0,
                converged=stats.converged,
                rollback=stats.rolled_back,
                status=stats.status.value,
                reason=stats.failure_reason,
                accepted=stats.variational["accepted_count"],
                trials=stats.line_search_iterations,
                fallback=stats.predictor_fallbacks,
                z=pos[:, 2].tolist(),
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            previous = pos
    failures = judge(rows, initial["energy"])
    summary = {
        "case": args.case,
        "steps": len(rows),
        "precision": args.precision,
        "device": str(model.device),
        "use_cuda_graph": model.device.is_cuda,
        "dt": DT,
        "initial_energy": initial["energy"],
        "source_sha": identity["source_sha"],
        "identity": identity,
        "identity_end": end_identity(newton.__file__, PRESET),
        "steps_sha256": hashlib.sha256((args.output / "steps.jsonl").read_bytes()).hexdigest(),
        "converged": sum(r["converged"] for r in rows),
        "rollbacks": [r["step"] for r in rows if r["rollback"]],
        "stopped": [r["step"] for r in rows if not r["converged"] and not r["rollback"]],
        "failures": failures,
        "status": "PARTIAL" if args.steps < STEPS else "FAIL" if failures else "COMPLETE",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(json.dumps(summary))
    return int(summary["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
