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
PRESET = Path(__file__).with_name("fixtures") / "rigid_pile_v1.json"
#: Depth bound of every contact pair [m], the bound of ``rigid_stack_large_v1.json``.
PENETRATION_LIMIT = 0.002
#: Bound on the motion of any surface point of a body in one step [m]: the capsule's radius, the
#: smallest half thickness in the pile. Two bodies then move by at most 50 mm relative to each other
#: between published frames, less than the 130 mm of the thinnest pairs (the capsule with box2 or with
#: the ball), so no body passes through another unseen; the ground is a half-space.
SURFACE_MOTION_LIMIT = 0.025
#: Samples along the capsule axis. The depth bound adds half their spacing, since the distance to a
#: solid is 1-Lipschitz.
AXIS_SAMPLES = 601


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


def initial_rotations(objects):
    """The preset's orientations as xyzw quaternions. For these four poses the only nonzero angles are x and z,
    in intrinsic XYZ order."""
    quaternions = []
    for obj in objects:
        x, y, z = np.deg2rad(obj["rot"]) / 2
        if y != 0:
            raise ValueError(f"{obj['id']}: only x and z rotations are supported")
        sx, cx, sz, cz = np.sin(x), np.cos(x), np.sin(z), np.cos(z)
        quaternions.append((sx * cz, -sx * sz, cx * sz, cx * cz))
    return quaternions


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
    for obj, q in zip(config["objects"], initial_rotations(config["objects"]), strict=True):
        pose = wp.transform(wp.vec3(*obj["pos"]), wp.quat(*q))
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


def shapes(objects):
    """The two boxes, then the ball and the capsule of the full pile, as the preset gives them."""
    boxes = [(o["id"], np.asarray(o["half_extents"], dtype=float)) for o in objects[:2]]
    if [o["shape"] for o in objects] not in (["box", "box"], ["box", "box", "sphere", "capsule"]):
        raise ValueError("The rigid replay measures two boxes, optionally with a ball and a capsule")
    return boxes, objects[2:]


def thinnest(objects):
    """The smallest half thickness of the bodies [m]: a box's shortest half extent, a sphere's or capsule's radius."""
    return min(min(o["half_extents"]) if o["shape"] == "box" else o["radius"] for o in objects)


def bounding_radii(objects):
    """Distance of the farthest surface point from each body's center [m]."""
    radii = {"box": lambda o: float(np.linalg.norm(o["half_extents"])), "sphere": lambda o: o["radius"]}
    radii["capsule"] = lambda o: o["half_height"] + o["radius"]
    return np.array([radii[o["shape"]](o) for o in objects])


def depths(p, r, objects):
    """Depth of every contact pair [m] and the signed box-box overlap, from separating axes and analytic
    distances, independently of the contact sampler and the solver's guard."""
    (name_a, ha), (name_b, hb) = shapes(objects)[0]
    rest = shapes(objects)[1]
    a, b = r[0], r[1]
    axes = np.vstack((a.T, b.T, np.cross(a.T[:, None], b.T[None]).reshape(9, 3)))
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-12]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    extent = np.abs(axes @ a) @ ha + np.abs(axes @ b) @ hb
    overlap = float(np.min(extent - np.abs(axes @ (p[0] - p[1]))))
    pairs = {f"{name_a}-{name_b}": overlap}
    for i, (name, h) in enumerate(((name_a, ha), (name_b, hb))):
        pairs[f"{name}-ground"] = float(np.abs(r[i, 2]) @ h - p[i, 2])
    if rest:
        ball, capsule = rest
        pitch = 2 * capsule["half_height"] / (AXIS_SAMPLES - 1)
        axis = p[3] + np.linspace(-capsule["half_height"], capsule["half_height"], AXIS_SAMPLES)[:, None] * r[3, :, 2]
        for points, radius, name in (
            (p[2:3], ball["radius"], ball["id"]),
            (axis, capsule["radius"] + pitch / 2, capsule["id"]),
        ):
            pairs[f"{name}-ground"] = float(radius - points[:, 2].min())
            for i, (box, h) in enumerate(((name_a, ha), (name_b, hb))):
                outside = np.maximum(np.abs((points - p[i]) @ r[i]) - h, 0)
                pairs[f"{name}-{box}"] = float(radius - np.linalg.norm(outside, axis=1).min())
        reach = ball["radius"] + capsule["radius"] + pitch / 2
        pairs[f"{ball['id']}-{capsule['id']}"] = float(reach - np.linalg.norm(axis - p[2], axis=1).min())
    if not np.isfinite([overlap, *pairs.values()]).all():
        raise ValueError(f"Non-finite contact depth: {pairs}")
    return overlap, {name: max(0.0, depth) for name, depth in pairs.items()}


def rotations(quaternions):
    return np.stack([transform(np.r_[np.zeros(3), q])[:3, :3] for q in quaternions])


def surface_motion(p0, q0, p1, q1, radii):
    """Bound on the step's largest surface-point motion [m]: |dc| + theta r for each body."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    # Rotation angle of conj(q0) * q1 (xyzw): its scalar part and the length of its vector part.
    w = np.sum(q0 * q1, axis=1)
    v = q0[:, 3:4] * q1[:, :3] - q1[:, 3:4] * q0[:, :3] - np.cross(q0[:, :3], q1[:, :3])
    theta = 2 * np.arctan2(np.linalg.norm(v, axis=1), np.abs(w))
    return float(np.max(np.linalg.norm(np.asarray(p1) - np.asarray(p0), axis=1) + theta * radii))


def measure(history, mass, inertia, objects):
    p = history.rigid_com.numpy().astype(float)
    v = history.rigid_v_com.numpy().astype(float)
    q = history.rigid_rotation.numpy().astype(float)
    rot = rotations(q)
    omega = np.einsum("nji,nj->ni", rot, history.rigid_omega.numpy())
    energy = mass @ (9.81 * p[:, 2] + 0.5 * np.sum(v * v, axis=1)) + 0.5 * np.einsum("ni,nij,nj", omega, inertia, omega)
    overlap, pairs = depths(p, rot, objects)
    row = {
        "energy": float(energy),
        "penetration": max(pairs.values()),
        "penetration_pairs": pairs,
        "impact": bool(overlap >= 0),
    }
    return p, q, row


def penetration_peaks(rows):
    """Largest depth of each contact pair over the trajectory and the first step that reaches it."""
    peaks = {}
    for row in rows:
        for name, depth in row["penetration_pairs"].items():
            if name not in peaks or depth > peaks[name]["depth"]:
                peaks[name] = {"depth": depth, "step": row["step"]}
    return peaks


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
        pairs = row.get("penetration_pairs")
        values = [row[k] for k in ("energy", "penetration", "step_motion", "surface_motion")]
        if not isinstance(pairs, dict) or not pairs:
            failures.append("invalid measurement")
            pairs = {}
        values += list(pairs.values())
        if not np.isfinite(values).all() or min(values) < 0:
            failures.append("invalid measurement")
        elif row["penetration"] != max(pairs.values(), default=-1.0) or row["surface_motion"] < row["step_motion"]:
            failures.append("invalid measurement")
        failures.extend(f"penetration:{name}" for name, depth in pairs.items() if depth > PENETRATION_LIMIT)
        if row["surface_motion"] > SURFACE_MOTION_LIMIT:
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
    if SURFACE_MOTION_LIMIT > thinnest(json.loads(PRESET.read_bytes())["objects"]):
        raise ValueError("The surface motion bound exceeds the thinnest body of the preset")
    args.output.mkdir(parents=True)
    identity = run_identity(newton.__file__, PRESET)
    model, solver = build(args.case, args.device, args.precision)
    state, control = solver.create_state(dt=DT), solver.create_control()
    mass, inertia = model.body_mass.numpy().astype(float), model.body_inertia.numpy().astype(float)
    objects = setup(args.case, args.device, args.precision)["objects"]
    radii = bounding_radii(objects)
    previous, previous_q, initial = measure(state._monolithic_coupled, mass, inertia, objects)
    rows = []
    with (args.output / "steps.jsonl").open("w") as stream:
        for step in range(1, args.steps + 1):
            solver.step(state, state, control, dt=DT)
            stats = solver.last_stats
            pos, quat, row = measure(state._monolithic_coupled, mass, inertia, objects)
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
                row["initial_rotation"] = previous_q.tolist()
            row.update(
                position=pos.tolist(),
                rotation=quat.tolist(),
                state_hash=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                step=step,
                step_motion=motion,
                surface_motion=surface_motion(previous, previous_q, pos, quat, radii),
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
            previous, previous_q = pos, quat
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
        "penetration_peaks": penetration_peaks(rows),
        "status": "PARTIAL" if args.steps < STEPS else "FAIL" if failures else "COMPLETE",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(json.dumps(summary))
    return int(summary["status"] == "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
