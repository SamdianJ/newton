# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one of Monolithic's rigid drop scenes (E2E E4) and judge it with the scenes' own geometry.

Hard checks: every step published (no rollback, a valid publication status), finite measurements,
kinetic plus gravitational energy never above the initial value, no contact pair as deep as the thinner
body's half thickness (a crossing), and no pair whose summed surface motion in one step reaches the limit
of an unseen passage (``Geometry.passage_limits``). Reported only: per-pair depth peaks, stopped steps with
their reasons, the final speed, the largest energy rise above the running minimum (the contact's elastic
energy is not counted, so a rise after a fall can be legitimate) and, for ball-ramp, the rolling
acceleration against 5/7 g sin(theta).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import newton

from .feature_verdict import end_identity, run_identity, valid_publication
from .rigid_scenes import FIXTURE, Geometry, build, centroid, load, rotation, setup

#: Agreement of the solver's center-of-mass offsets with the scenes' own centroids [m].
CENTROID_TOLERANCE = 1e-6
#: The E4 cases: scene, alignment policy and refinement of dynamic boxes, prisms and meshes [m].
CASES = {
    "mixed-drop-guard": ("mixed-drop", "guard", 0.0),
    "mixed-drop-mask": ("mixed-drop", "mask", 0.0),
    "ball-ramp-guard": ("ball-ramp", "guard", 0.0),
    "box-drop-refine10-guard": ("box-drop", "guard", 0.01),
}


def steps_of(config):
    spec = config["spec"]
    return round(spec["duration"] / spec["dt"])


def origins(config, fixture, positions, quaternions):
    """Body origin of every scene body: dynamic ones from their center of mass, static ones from the scene."""
    dynamic = iter(range(len(positions)))
    out = []
    for body in config["spec"]["bodies"]:
        if body["static"]:
            out.append((np.asarray(body["pos"], dtype=float), np.asarray(body["quat"], dtype=float)))
        else:
            k = next(dynamic)
            q = np.asarray(quaternions[k], dtype=float)
            c = centroid(body["shape"], fixture["meshes"])
            out.append((np.asarray(positions[k], dtype=float) - rotation(q) @ c, q))
    return [p for p, _ in out], [q for _, q in out]


def judge(rows, initial_energy, limits, steps, passage):
    """Physical or completeness failures of a recorded trajectory. ``limits`` are the crossing depths of the
    pairs, ``passage`` the pairs' body indices and the relative motion per step that could hide a passage;
    a pair counts only when its bounding spheres were within that motion at either end of the step (the
    first row carries the initial separations)."""
    failures = []
    before = rows[0].get("initial_separation", {}) if rows else {}
    if [r["step"] for r in rows] != list(range(1, steps + 1)):
        failures.append("incomplete")
    if not np.isfinite(initial_energy):
        failures.append("invalid initial energy")
    for row in rows:
        if row["rollback"] is not False:
            failures.append("rollback")
        elif not valid_publication(row["status"], row["converged"]):
            failures.append("inconsistent publication")
        depths = row["depths"]
        values = [row["energy"], *depths.values()]
        if depths.keys() != limits.keys() or not np.isfinite(values).all() or min(depths.values()) < 0:
            failures.append("invalid measurement")
            continue
        if row["energy"] > initial_energy:
            failures.append("energy increase")
        failures.extend(f"crossing:{name}" for name, depth in depths.items() if depth >= limits[name])
        motion, after = row.get("motion"), row.get("separation")
        if (
            not isinstance(motion, list)
            or not np.isfinite(motion).all()
            or min(motion, default=0.0) < 0
            or not isinstance(after, dict)
            or after.keys() != passage.keys()
            or before.keys() != passage.keys()
            or not np.isfinite([*after.values(), *before.values()]).all()
        ):
            failures.append("invalid measurement")
            continue
        for name, (i, j, limit) in passage.items():
            reach = motion[i] + motion[j]
            if reach >= limit and min(before[name], after[name]) <= reach:
                failures.append(f"passage:{name}")
        before = after
    return sorted(set(failures))


def peaks(rows):
    out = {}
    for row in rows:
        for name, depth in row["depths"].items():
            if name not in out or depth > out[name]["depth"]:
                out[name] = {"depth": depth, "step": row["step"]}
    return out


def rolling(config, rows):
    """ball-ramp: the ball's acceleration along the ramp from a quadratic fit over 0.1-0.8 s, and its
    relative error against a uniform ball rolling without slip (5/7 g sin(theta))."""
    if config["scene"] != "ball-ramp":
        return None
    spec = config["spec"]
    ramp = next(b for b in spec["bodies"] if b["static"])
    down = rotation(ramp["quat"]) @ [1.0, 0.0, 0.0]
    if down[2] > 0:
        down = -down
    g = np.linalg.norm(spec["gravity"])
    expected = 5.0 / 7.0 * g * abs(down[2])
    t = np.array([r["step"] * spec["dt"] for r in rows])
    s = np.array([np.asarray(r["position"][0]) @ down for r in rows])
    keep = (t >= 0.1) & (t <= 0.8)
    if keep.sum() < 3:
        return None
    accel = 2.0 * np.polyfit(t[keep], s[keep], 2)[0]
    return {"accel": float(accel), "expected": float(expected), "relative_error": float(accel / expected - 1.0)}


def energy_of(mass, inertia, gravity, com, q, v, w):
    """Kinetic plus gravitational energy [J]: masses [kg], body-frame inertias about the centers of mass
    [kg m^2], gravity [m/s^2], centers of mass, xyzw quaternions, world linear and angular velocities."""
    mass, inertia, gravity = np.asarray(mass, float), np.asarray(inertia, float), np.asarray(gravity, float)
    com, v, w = np.asarray(com, float), np.asarray(v, float), np.asarray(w, float)
    body_w = np.stack([rotation(qk).T @ wk for qk, wk in zip(q, w, strict=True)])
    return float(
        np.sum(mass * (-(com @ gravity) + 0.5 * np.sum(v * v, axis=1)))
        + 0.5 * np.einsum("ni,nij,nj", body_w, inertia, body_w)
    )


def rise(rows, initial_energy):
    """Largest energy rise above the running minimum [J], the initial energy included."""
    low, best = initial_energy, 0.0
    for row in rows:
        best = max(best, row["energy"] - low)
        low = min(low, row["energy"])
    return best


def mass_properties(model, dynamic):
    """Masses, body-frame inertias and gravity of the dynamic bodies, as recorded with a run."""
    return (
        model.body_mass.numpy().astype(float)[dynamic],
        model.body_inertia.numpy().astype(float)[dynamic],
        np.asarray(model.gravity.numpy(), dtype=float).reshape(-1)[:3],
    )


def measure(model, solver, state, slot_of, dynamic):
    h = state._monolithic_coupled
    com = h.rigid_com.numpy().astype(float)[[slot_of[b] for b in dynamic]]
    q = h.rigid_rotation.numpy().astype(float)[[slot_of[b] for b in dynamic]]
    v = h.rigid_v_com.numpy().astype(float)[[slot_of[b] for b in dynamic]]
    w = h.rigid_omega.numpy().astype(float)[[slot_of[b] for b in dynamic]]
    return com, q, v, w, energy_of(*mass_properties(model, dynamic), com, q, v, w)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--policy", choices=("guard", "mask"), required=True)
    parser.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--refine", type=float, default=0.0, help="subdivide dynamic boxes, prisms and meshes [m]")
    parser.add_argument("--steps", type=int, help="fewer steps than the scene's duration give a PARTIAL run")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    fixture = load()
    config = setup(args.scene, args.policy, args.precision, args.device, args.refine, fixture)
    total = steps_of(config)
    steps = total if args.steps is None else args.steps
    if not 1 <= steps <= total:
        parser.error(f"--steps must be in [1, {total}]")
    args.output.mkdir(parents=True)
    identity = run_identity(newton.__file__, FIXTURE)
    model, solver = build(config, fixture)
    dynamic = list(range(sum(not b["static"] for b in config["spec"]["bodies"])))
    slot_of = {int(b): k for k, b in enumerate(np.asarray(solver._rigid.body_indices))}
    body_com = model.body_com.numpy().astype(float)
    expected = [centroid(b["shape"], fixture["meshes"]) for b in config["spec"]["bodies"] if not b["static"]]
    if not np.allclose(body_com[dynamic], expected, rtol=0.0, atol=CENTROID_TOLERANCE):
        raise ValueError(f"Model centers of mass {body_com[dynamic].tolist()} differ from the scene centroids")
    geometry = Geometry(config, fixture)
    limits = geometry.limits()
    state, control = solver.create_state(dt=config["spec"]["dt"]), solver.create_control()
    com, q, v0, w0, initial = measure(model, solver, state, slot_of, dynamic)
    start = (com, q, v0, w0)
    mass, inertia, gravity = mass_properties(model, dynamic)
    h = state._monolithic_coupled
    rows = []
    with (args.output / "steps.jsonl").open("w") as stream:
        for step in range(1, steps + 1):
            solver.step(state, state, control, dt=config["spec"]["dt"])
            stats = solver.last_stats
            previous, previous_q = com, q
            com, q, v, w, energy = measure(model, solver, state, slot_of, dynamic)
            row = {
                "step": step,
                "status": stats.status.value,
                "converged": stats.converged,
                "rollback": stats.rolled_back,
                "reason": stats.failure_reason,
                "repeated_rollback": stats.variational.get("repeated_rollback"),
                "accepted": stats.variational.get("accepted_count"),
                "trials": stats.line_search_iterations,
                "position": com.tolist(),
                "rotation": q.tolist(),
                "velocity": v.tolist(),
                "omega": w.tolist(),
                "moved": float(np.linalg.norm(com - previous, axis=1).max()),
                "motion": geometry.motions((previous, previous_q), (com, q)),
                "separation": geometry.separations(*origins(config, fixture, com, q)),
                "energy": energy,
                "depths": geometry.depths(*origins(config, fixture, com, q)),
            }
            if step == 1:
                row["setup"] = config
                row["initial_energy"] = initial
                row["initial_separation"] = geometry.separations(*origins(config, fixture, start[0], start[1]))
                row["initial_position"] = start[0].tolist()
                row["initial_rotation"] = start[1].tolist()
                row["initial_velocity"] = start[2].tolist()
                row["initial_omega"] = start[3].tolist()
                row["mass"] = mass.tolist()
                row["inertia"] = inertia.tolist()
                row["gravity"] = gravity.tolist()
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
    graphs = solver.last_stats.variational.get("graphs", {}).get("segments", {})
    graph_replays = int(sum(entry["replays"] for entry in graphs.values()))
    passage = geometry.passage_limits()
    failures = judge(rows, initial, limits, total, passage)
    summary = {
        "scene": args.scene,
        "policy": args.policy,
        "precision": args.precision,
        "device": str(model.device),
        "refine": config["refine"],
        "use_cuda_graph": config["use_cuda_graph"],
        "graph_replays": graph_replays,
        "state_dtype": str(h.rigid_com.numpy().dtype),
        "state_device": str(h.rigid_com.device),
        "steps": len(rows),
        "initial_energy": initial,
        "source_sha": identity["source_sha"],
        "identity": identity,
        "identity_end": end_identity(newton.__file__, FIXTURE),
        "steps_sha256": hashlib.sha256((args.output / "steps.jsonl").read_bytes()).hexdigest(),
        "converged": sum(r["converged"] for r in rows),
        "stopped": [[r["step"], r["reason"]] for r in rows if not r["converged"] and not r["rollback"]],
        "rollbacks": [r["step"] for r in rows if r["rollback"]],
        "first_rollback": next((r["reason"] for r in rows if r["rollback"]), None),
        "failures": failures,
        "limits": limits,
        "passage_limits": {name: limit for name, (_, _, limit) in passage.items()},
        "penetration_peaks": peaks(rows),
        "final_speed": float(np.linalg.norm(np.asarray(rows[-1]["velocity"]), axis=1).max()),
        "energy_rise_max": rise(rows, initial),
        "rolling": rolling(config, rows),
        "status": "PARTIAL" if steps < total else "FAIL" if failures else "COMPLETE",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("scene", "policy", "precision", "status", "converged", "failures")}))
    return {"COMPLETE": 0, "FAIL": 1}.get(summary["status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
