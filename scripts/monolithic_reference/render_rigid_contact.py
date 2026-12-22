# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render a recorded rigid contact E2E run from its record; never reruns physics.

    python -m scripts.monolithic_reference.render_rigid_contact <run_dir> [--fps 25] [--output <dir>]

The run is a ``run_rigid_contact`` record (the E3 box pair and pile) or a ``run_rigid_scene`` record (the E4
drop scenes): ``steps.jsonl`` and ``summary.json``. Writes into ``<run_dir>/media`` (or ``--output``):

- ``motion.gif``: the bodies seen along +y, one frame per ``1 / (fps * dt)`` step requests, each titled with
  its step, publication (stopped or rolled back) and the simulated time of the state it shows;
- ``motion.png``: the last frame;
- ``series.png``: every pair's penetration depth after each step against the run's limit, and the energy
  against its initial value, over the step number, with the stopped and rolled-back steps marked.

A rolled-back step publishes nothing, so the state and its simulated time stay where they were: the simulated
time of state ``k`` is ``dt`` times the steps published up to ``k``, and the frames and the series follow the
step requests rather than that time.

Depths, limits, energies and publications are the runner's records; the renderer only builds the drawn surfaces.
``steps.jsonl`` must have the hash its summary records, and an E4 record must name the scene fixture by the
hash of the one in this tree. An E4 limit is the summary's; an E3 summary records none, so E3 runs are drawn
against ``run_rigid_contact.PENETRATION_LIMIT`` of this tree, as the plot says.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import rigid_scenes
from .render_friction import picks
from .run_rigid_contact import PENETRATION_LIMIT
from .run_rigid_scene import origins

LIGHT = np.array([-0.4, -0.8, 0.45]) / np.linalg.norm([-0.4, -0.8, 0.45])
COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown")


def ball_mesh(radius, segments=16):
    """A UV sphere of ``radius`` as outward triangles."""
    return capsule_mesh(radius, 0.0, segments)


def capsule_mesh(radius, half_height, segments=16):
    """A capsule along z (core segment [-half_height, half_height]) as outward triangles: two hemispheres whose
    equator rings, at +half_height and -half_height, bound the side."""
    quarter = segments // 4
    polar = np.linspace(0.0, np.pi / 2, quarter + 1)
    rings = [(theta, half_height) for theta in polar] + [(np.pi - theta, -half_height) for theta in polar[::-1]]
    azimuth = 2 * np.pi * np.arange(segments) / segments
    vertices = [
        [radius * np.sin(theta) * np.cos(phi), radius * np.sin(theta) * np.sin(phi), radius * np.cos(theta) + shift]
        for theta, shift in rings
        for phi in azimuth
    ]
    triangles = []
    for k in range(len(rings) - 1):
        for j in range(segments):
            a, b = k * segments + j, k * segments + (j + 1) % segments
            c, d = a + segments, b + segments
            triangles += [(a, c, d), (a, d, b)]
    return np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int32)


def body_mesh(shape, meshes):
    """The drawn surface of an E4 shape in its body frame."""
    if shape["kind"] == "ball":
        return ball_mesh(shape["radius"])
    if shape["kind"] == "capsule":
        return capsule_mesh(shape["radius"], shape["half_height"])
    return rigid_scenes.shape_mesh(shape, meshes)


def load(run_dir):
    """The run's rows and summary, and per body its id, drawn surface and world pose per published state (index 0
    the initial state, index k the state after step k)."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    steps = (run_dir / "steps.jsonl").read_bytes()
    if hashlib.sha256(steps).hexdigest() != summary.get("steps_sha256"):
        raise ValueError(f"{run_dir}: steps.jsonl differs from the summary's steps_sha256")
    rows = [json.loads(line) for line in steps.decode().splitlines() if line.strip()]
    if not rows or rows[0]["step"] != 1 or [r["step"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"{run_dir}: steps.jsonl must hold the steps 1, 2, ... in order")
    setup = rows[0]["setup"]
    positions = np.asarray([rows[0]["initial_position"]] + [r["position"] for r in rows], dtype=float)
    rotations = np.asarray([rows[0]["initial_rotation"]] + [r["rotation"] for r in rows], dtype=float)
    if "objects" in setup:
        kind, dt, ground = "E3", float(setup["dt"]), True
        bodies = []
        for k, obj in enumerate(setup["objects"]):
            if obj["shape"] == "box":
                mesh = rigid_scenes.box_mesh(obj["half_extents"])
            elif obj["shape"] == "sphere":
                mesh = ball_mesh(obj["radius"])
            elif obj["shape"] == "capsule":
                mesh = capsule_mesh(obj["radius"], obj["half_height"])
            else:
                raise ValueError(f"{run_dir}: unsupported E3 shape {obj['shape']!r}")
            bodies.append((obj["id"], mesh, positions[:, k], rotations[:, k]))
        limits = dict.fromkeys(rows[0]["penetration_pairs"], PENETRATION_LIMIT)
        depth_key, limit_source = "penetration_pairs", "run_rigid_contact.PENETRATION_LIMIT of this tree"
    elif "spec" in setup:
        kind, spec = "E4", setup["spec"]
        name = rigid_scenes.FIXTURE.name
        recorded = summary.get("identity", {}).get("inputs", {}).get(name)
        if recorded is None:
            raise ValueError(f"{run_dir}: summary.json names no {name} hash")
        if hashlib.sha256(rigid_scenes.FIXTURE.read_bytes()).hexdigest() != recorded:
            raise ValueError(f"{run_dir}: the run's {name} differs from {rigid_scenes.FIXTURE}")
        fixture = rigid_scenes.load()
        dt, ground = float(spec["dt"]), bool(spec["ground"])
        poses = [origins(setup, fixture, p, q) for p, q in zip(positions, rotations, strict=True)]
        bodies = []
        for k, body in enumerate(spec["bodies"]):
            mesh = body_mesh(body["shape"], fixture["meshes"])
            origin = np.asarray([pose[0][k] for pose in poses])
            quat = np.asarray([pose[1][k] for pose in poses])
            bodies.append((body["id"], mesh, origin, quat))
        limits, depth_key, limit_source = summary["limits"], "depths", "the summary's limits"
    else:
        raise ValueError(f"{run_dir}: not a run_rigid_contact or run_rigid_scene record")
    for r in rows:
        if r[depth_key].keys() != limits.keys():
            raise ValueError(
                f"{run_dir}: step {r['step']} measures the pairs {sorted(r[depth_key])}, not {sorted(limits)}"
            )
    t = dt * np.concatenate([[0], np.cumsum([not r["rollback"] for r in rows])])
    depths = {pair: np.asarray([r[depth_key][pair] for r in rows]) for pair in limits}
    energy = np.asarray([rows[0]["initial_energy"]] + [r["energy"] for r in rows], dtype=float)
    return {
        "kind": kind,
        "case": setup.get("case") or setup.get("scene"),
        "precision": setup["precision"],
        "rows": rows,
        "summary": summary,
        "bodies": bodies,
        "ground": ground,
        "dt": dt,
        "t": t,
        "depths": depths,
        "limits": limits,
        "limit_source": limit_source,
        "energy": energy,
    }


def publication(row):
    """A step's publication as the frame title shows it."""
    if row["rollback"]:
        return "ROLLED BACK"
    return "converged" if row["converged"] else "STOPPED"


def marked_steps(rows):
    """The stopped and the rolled-back step numbers."""
    stopped = [r["step"] for r in rows if not r["converged"] and not r["rollback"]]
    return stopped, [r["step"] for r in rows if r["rollback"]]


def draw_frame(ax, run, k, span):
    """Draw state ``k`` seen along +y: faces sorted far to near, shaded by their normal."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb

    faces = []
    for index, (_name, (vertices, triangles), origin, quat) in enumerate(run["bodies"]):
        world = vertices @ rigid_scenes.rotation(quat[k]).T + origin[k]
        tri = world[triangles]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        length = np.linalg.norm(normal, axis=1, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
        light = 0.35 + 0.65 * np.clip(normal @ LIGHT, 0.0, 1.0)
        base = np.asarray(to_rgb(COLORS[index % len(COLORS)]))
        for face, value, depth in zip(tri, light, tri[:, :, 1].mean(axis=1), strict=True):
            faces.append((depth, face[:, [0, 2]], np.clip(base * value, 0.0, 1.0)))
    faces.sort(key=lambda item: -item[0])
    ax.cla()
    ax.add_collection(PolyCollection([f[1] for f in faces], facecolors=[f[2] for f in faces], edgecolors="none"))
    if run["ground"]:
        ax.axhline(0.0, color="0.3", linewidth=1.5)
    ax.set_xlim(span[0], span[1])
    ax.set_ylim(span[2], span[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("z [m]")
    if k == 0:
        state = "initial"
    else:
        row = run["rows"][k - 1]
        state = f"step {row['step']}, {publication(row)}"
    ax.set_title(f"{run['kind']} {run['case']} {run['precision']}  {state}, t = {run['t'][k]:.3f} s")


def frame_span(run):
    """The x and z range of every drawn state, padded and squared up."""
    points = []
    for _name, (vertices, _triangles), origin, quat in run["bodies"]:
        for k in range(len(run["t"])):
            points.append(vertices @ rigid_scenes.rotation(quat[k]).T + origin[k])
    points = np.concatenate(points)
    lower, upper = points[:, [0, 2]].min(axis=0), points[:, [0, 2]].max(axis=0)
    if run["ground"]:
        lower[1] = min(lower[1], 0.0)
    half = float(np.max(upper - lower)) / 2 + 0.02
    centre = (lower + upper) / 2
    return centre[0] - half, centre[0] + half, centre[1] - half, centre[1] + half


def render_series(run, path, plt):
    stopped, rolled = marked_steps(run["rows"])
    steps = np.arange(len(run["t"]))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for index, (pair, depth) in enumerate(run["depths"].items()):
        color = COLORS[index % len(COLORS)]
        top.plot(steps[1:], 1e3 * depth, color=color, label=pair)
        top.axhline(1e3 * run["limits"][pair], color=color, linestyle=":", linewidth=1.0)
    top.set_ylabel("penetration [mm]")
    top.set_title(f"dotted: limit ({run['limit_source']})", fontsize=8)
    top.legend(fontsize=7, loc="upper left")
    bottom.plot(steps, run["energy"], color="k", label="energy")
    bottom.axhline(run["energy"][0], color="0.5", linestyle="--", linewidth=1.0, label="initial")
    for ax in (top, bottom):
        for x in stopped:
            ax.axvline(x, color="tab:orange", alpha=0.3, linewidth=0.8)
        for x in rolled:
            ax.axvline(x, color="tab:red", alpha=0.3, linewidth=0.8)
    bottom.set_ylabel("energy [J]")
    bottom.set_xlabel(f"step (dt = {run['dt']:g} s; orange: stopped, red: rolled back)")
    bottom.legend(fontsize=7)
    fig.suptitle(f"{run['kind']} {run['case']} {run['precision']}  {run['summary'].get('status', '')}")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def render(run_dir, fps=25, output=None):
    """Write the run's media; returns the written file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    run = load(run_dir)
    output = Path(output) if output is not None else Path(run_dir) / "media"
    output.mkdir(parents=True, exist_ok=True)
    span = frame_span(run)
    fig, ax = plt.subplots(figsize=(6, 6))
    frames = picks(run["dt"] * np.arange(len(run["t"])), fps)
    FuncAnimation(fig, lambda k: draw_frame(ax, run, k, span), frames=frames).save(
        output / "motion.gif", writer=PillowWriter(fps=fps)
    )
    draw_frame(ax, run, len(run["t"]) - 1, span)
    fig.savefig(output / "motion.png", dpi=100)
    plt.close(fig)
    render_series(run, output / "series.png", plt)
    return ["motion.gif", "motion.png", "series.png"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name in render(args.run_dir, fps=args.fps, output=args.output):
        print((args.output or args.run_dir / "media") / name)


if __name__ == "__main__":
    main()
