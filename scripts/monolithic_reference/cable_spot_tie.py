# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run the straight-start seven-wire spot tie with removable guides in CUDA FP32.

    python -m scripts.monolithic_reference.cable_spot_tie --output <new directory> [--render]

A demonstration of cable self-friction (P9f D7), brought from the fork's ``9cbcba07`` without a gate: no stage
verdict depends on ``evaluate_spot_tie``, whose thresholds stay diagnostic. The launcher writes the run's identity
(``manifest.json``), the report and position frames for rendering. In the fork the third proof pull
(8 mN, after the 12 and 16 mN pulls) was added after the first results were seen. A complete rollout simulates
24.14 s (the fork author measured about 38 min) and runs only with the user's approval.
"""

import argparse
import os
import platform
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

from .cable_hitch_fixture import smooth
from .cable_spot_tie_criteria import evaluate_spot_tie
from .cable_spot_tie_fixture import (
    CORD_RADIUS,
    END,
    HALF_SPAN,
    SERVICE_START,
    WIRE_COUNT,
    WIRE_NODES,
    WIRE_RADIUS,
    SpotTie,
    grip_tensions,
)
from .cloth_contact_run import publication

DT = 0.003


def add_rod(builder, points, radius, *, support_ends, director=(0.0, 1.0, 0.0)):
    density = 0.015  # Common surrogate material, as in the mandrel comparison.
    edges = np.diff(points, axis=0)
    half_mass = 0.5 * density * np.linalg.norm(edges, axis=1)
    masses = np.r_[half_mass, 0.0] + np.r_[0.0, half_mass]
    if support_ends:
        masses[[0, -1]] = 0
    ids = [
        builder.add_particle(tuple(point), (0, 0, 0), mass=float(mass), radius=radius)
        for point, mass in zip(points, masses, strict=True)
    ]
    rod = SolverMonolithic.CableInput(
        particle_ids=tuple(ids),
        EA=14.0,
        bending=np.eye(2) * 1.5e-7,
        GJ=1e-7,
        radius=radius,
        linear_density=density,
        rest_theta=np.zeros(len(edges)),
        rest_director=np.tile(director, (len(edges), 1)),
        fixed_theta=np.zeros(len(edges), dtype=bool),
    )
    return rod, ids


def add_bundle(builder):
    # Preserve the previous 25 mm envelope so the outer contact radius is comparable.
    angles = np.arange(6) * np.pi / 3 + np.pi / 2
    centers = np.vstack(([0, 0], 2 * WIRE_RADIUS * np.column_stack((np.cos(angles), np.sin(angles)))))
    z = np.linspace(-HALF_SPAN, HALF_SPAN, WIRE_NODES)
    wires = []
    for x, y in centers:
        points = np.column_stack((np.full_like(z, x), np.full_like(z, y), z))
        rod, _ = add_rod(builder, points, WIRE_RADIUS, support_ends=True)
        wires.append(rod)
    return wires


def run_spot_tie(*, device="cuda:0", frames=None, frame_dt=0.04):
    """Return measurements from all accepted steps of the complete physical trajectory; with a ``frames`` list,
    also append ``(t, particle positions)`` about every ``frame_dt`` seconds for rendering."""
    fixture = SpotTie()
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    wires = add_bundle(builder)
    initial = fixture.initial_points.astype(np.float32).astype(float)
    cord, ids = add_rod(builder, initial, CORD_RADIUS, support_ends=False, director=(0, 0, 1))
    model = builder.finalize(device=device)
    mass = model.particle_mass.numpy().astype(float)[:, None]
    offset = ids[0]
    solver = SolverMonolithic(
        model,
        cable_inputs=[*wires, cord],
        cable_contact={
            "self": True,
            "inter": True,
            "normal_stiffness": 3e5,
            "candidate_capacity": 16384,
            "support_capacity": 12 * 16384,
            "friction_coefficient": 0.55,
            "friction_velocity_scale": 0.0005,
        },
        friction_velocity_scale=0.01,
        precision=SolverMonolithic.Precision.FP32,
        mass_mode="lumped",
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        alignment_policy="frozen",
        alignment_smoothing=0.05,
        use_cuda_graph=device.startswith("cuda"),
        newton_max_iterations=16,
        publish_policy="last_accepted",
    )
    state = solver.create_state(dt=DT)
    control = solver.create_control()
    q = state.particle_q.numpy().copy()
    v = state.particle_qd.numpy().copy()
    t, h, generation = 0.0, DT, 0
    previous_target, _ = fixture.targets(t)
    damping = 1.5 * np.sqrt(100.0 * mass[offset:])
    times, positions = [t], [q]
    next_frame = 0.0
    if frames is not None:
        frames.append((t, q))
        next_frame = frame_dt
    fixture_forces, end_grips = [0.0], [np.zeros((2, 3))]
    loads, reactions = [0.0], [0.0]
    stopped, retries = [], []
    publications = Counter()
    while t < END - 1e-10:
        if t + h >= 1.58:
            h = min(h, 0.0015)
        h = min(h, END - t)
        stamp = t + h
        target, strength = fixture.targets(stamp)
        gain = 1.0 / (1.0 + (damping * h + 100 * h * h) / mass[offset:])
        grip = (
            strength[:, None]
            * gain
            * (100 * (target - q[offset:]) + damping * ((target - previous_target) / h - v[offset:]))
        )
        grip[[0, -1]] += grip_tensions(stamp)
        load = 0.012 * smooth((stamp - SERVICE_START) / 0.04)
        force = -4.0 * mass * v
        force[offset:] += grip
        force[offset, 1] += load
        state.particle_f.assign(force)
        solver.step(state, state, control, dt=h)
        stats = solver.last_stats
        if stats.rolled_back:
            reason = stats.status.value
            retries.append((t, h, reason))
            if not np.array_equal(state.particle_q.numpy(), q) or not np.array_equal(state.particle_qd.numpy(), v):
                raise RuntimeError(f"Rollback changed the published state at {t:.6f} s")
            if (
                reason
                not in ("regularization_exhausted", "nonlinear_max_iterations", "line_search_exhausted", "nonfinite")
                or h <= DT / 32
            ):
                raise RuntimeError(f"Spot tie rolled back at {t:.6f} s: {reason}, dt={h}")
            h *= 0.5
            continue
        feedback = solver.get_contact_forces(state)
        label = publication(stats, feedback, previous_generation=generation)
        if label == "HARD_FAILURE":
            raise RuntimeError(f"Invalid contact publication at {stamp:.6f} s: {stats.status.value}")
        generation = stats.step_generation
        publications[label] += 1
        if not stats.converged:
            stopped.append((len(times), stamp, stats.status.value))
        q, v = state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()
        reaction = feedback.particle_force[offset:].sum(axis=0, dtype=float)
        if not all(np.isfinite(x).all() for x in (q, v, grip, reaction)):
            raise RuntimeError(f"Nonfinite spot tie state or force at {stamp:.6f} s")
        t = stamp
        previous_target = target
        times.append(t)
        positions.append(q)
        fixture_forces.append(float(np.linalg.norm(grip, axis=1).max()))
        end_grips.append(grip[[0, -1]])
        loads.append(load)
        reactions.append(reaction[1])
        if frames is not None and t >= next_frame - 1e-12:
            frames.append((t, q))
            next_frame += frame_dt
        h = min(DT, 1.3 * h)
    report = evaluate_spot_tie(
        np.asarray(times),
        np.asarray(positions),
        np.asarray(fixture_forces),
        np.asarray(end_grips),
        np.asarray(loads),
        np.asarray(reactions),
    )
    report.update(publications=dict(publications), stopped_steps=stopped, rolled_back_attempts=retries)
    return report


def render(directory, *, fps=25):
    """Draw the recorded frames into ``<directory>/media/spot-tie.gif``: the seven wires and the lace."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    with np.load(Path(directory) / "frames.npz") as data:
        t, x = data["t"], data["positions"]
    wires = x[:, : WIRE_COUNT * WIRE_NODES].reshape(len(t), WIRE_COUNT, WIRE_NODES, 3)
    cord = x[:, WIRE_COUNT * WIRE_NODES :]
    lower, upper = x.reshape(-1, 3).min(axis=0), x.reshape(-1, 3).max(axis=0)
    centre, half = (lower + upper) / 2, float(np.max(upper - lower)) / 2
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")

    def draw(k):
        ax.cla()
        for wire in wires[k]:
            ax.plot(*wire.T, color="0.55", linewidth=2.0)
        ax.plot(*cord[k].T, color="tab:red", linewidth=1.5)
        for axis, c in zip("xyz", centre, strict=True):
            getattr(ax, f"set_{axis}lim")(c - half, c + half)
        ax.set_title(f"Seven-wire spot tie (demonstration, no gate)  t = {t[k]:.2f} s", fontsize=8)

    media = Path(directory) / "media"
    media.mkdir(exist_ok=True)
    FuncAnimation(fig, draw, frames=range(len(t))).save(media / "spot-tie.gif", writer=PillowWriter(fps=fps))
    plt.close(fig)
    return media / "spot-tie.gif"


def main(argv=None):
    """Run the demonstration into a new directory: manifest.json (identity), report.json and frames.npz."""
    from .cable_hitch import ENVIRONMENT_PREFIXES, SOURCE, _device_identity, _digests, _git  # noqa: PLC0415
    from .cloth_contact_run import write_json  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--frame-dt", type=float, default=0.04, help="seconds between recorded frames")
    parser.add_argument("--render", action="store_true", help="also write media/spot-tie.gif")
    parser.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    if not (np.isfinite(args.frame_dt) and args.frame_dt > 0.0):
        parser.error(f"--frame-dt must be a finite positive number of seconds, got {args.frame_dt}")
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to the tested worktree {SOURCE}")
    args.output.mkdir(parents=True, exist_ok=False)
    environment = {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENVIRONMENT_PREFIXES)}
    manifest = {
        "tool": "cable_spot_tie",
        "scene": "D7",
        "gate": None,
        "command": [sys.executable, "-m", "scripts.monolithic_reference.cable_spot_tie", *argv],
        "status": "RUNNING",
        "source_root": str(SOURCE),
        "source_sha": _git("rev-parse", "HEAD"),
        "git_status": _git("status", "--porcelain"),
        "source_files_sha256": _digests(),
        "environment_variables": environment,
        "environment": {
            "python": platform.python_version(),
            "warp": wp.__version__,
            "newton": newton.__file__,
            **_device_identity(args.device),
        },
    }
    write_json(args.output / "manifest.json", manifest)
    start, frames, error, trace = time.perf_counter(), [], None, None
    try:
        report = run_spot_tie(device=args.device, frames=frames, frame_dt=args.frame_dt)
        write_json(args.output / "report.json", report)
    except Exception as failure:  # Keep a record with the reason, the traceback and the frames reached.
        error, trace = f"{type(failure).__name__}: {failure}", traceback.format_exc()
    if frames:
        np.savez_compressed(
            args.output / "frames.npz",
            t=np.asarray([t for t, _ in frames]),
            positions=np.asarray([q for _, q in frames], dtype=np.float32),
        )
    end = _digests()
    changed = sorted(
        k
        for k in set(end) | set(manifest["source_files_sha256"])
        if end.get(k) != manifest["source_files_sha256"].get(k)
    )
    manifest.update(
        status="FAILED" if error else "COMPLETE",
        error=error,
        traceback=trace,
        source_sha_end=_git("rev-parse", "HEAD"),
        git_status_end=_git("status", "--porcelain"),
        source_files_changed_during_run=changed,
        total_seconds=time.perf_counter() - start,
    )
    # One flag for a reader: the run started and ended on the same clean commit, its files unchanged.
    manifest["identity_intact"] = (
        not manifest["git_status"]
        and not manifest["git_status_end"]
        and manifest["source_sha_end"] == manifest["source_sha"]
        and not changed
    )
    write_json(args.output / "manifest.json", manifest)
    if args.render and frames:
        render(args.output)
    print({"status": manifest["status"], "error": error, "output": str(args.output)})
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
