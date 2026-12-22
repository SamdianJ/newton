# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render recorded cloth-on-sphere E2 runs side by side from their records; never reruns physics.

    python -m scripts.monolithic_reference.render_cloth_sphere <run_dir> [<run_dir> ...] --output <dir> [--fps 25]

Each run is a ``cloth_contact_run`` record of a cloth stack dropped on a sphere (the E2 ``sphere`` and
``sphere_mesh`` cases): ``manifest.json``, ``summary.json``, ``mesh.npz`` and ``states-*.npz``, each with the
hash its ``files.sha256`` lists. The runs must share ``dt`` and their published step count. Writes into
``--output``:

- ``motion.gif``: the runs side by side at the same step, seen obliquely, the cloth coloured by layer and the
  sphere of the recipe the manifest records, each panel titled with the run's support, precision and the
  step's publication (converged or stopped);
- ``motion.png``: the last frame;
- ``clearance.png``: per run, the smallest distance from a cloth vertex to the sphere surface after each step
  (negative inside the sphere), and the stopped steps. The clearance is this renderer's vertex measurement for
  illustration; the judged geometry is the run's ``quality.jsonl``.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .render_friction import picks
from .render_rigid_contact import ball_mesh

AZIMUTH, ELEVATION = np.radians(-60.0), np.radians(20.0)
LIGHT = np.array([-0.4, -0.8, 0.45]) / np.linalg.norm([-0.4, -0.8, 0.45])
LAYERS = ("tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown")


def _checked(run_dir, listed, name):
    """The bytes of a record file whose hash ``files.sha256`` lists."""
    data = (run_dir / name).read_bytes()
    if listed.get(name) != hashlib.sha256(data).hexdigest():
        raise ValueError(f"{run_dir / name}: hash differs from files.sha256")
    return data


def load(run_dir):
    """The run's sphere, mesh, initial and published vertex positions, and its publications."""
    run_dir = Path(run_dir)
    listed = {}
    for line in (run_dir / "files.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name] = digest
    manifest = json.loads(_checked(run_dir, listed, "manifest.json"))
    summary = json.loads(_checked(run_dir, listed, "summary.json"))
    sphere = manifest["scene"]["recipe"].get("sphere")
    if sphere is None:
        raise ValueError(f"{run_dir}: not a cloth-on-sphere record")
    with np.load(io.BytesIO(_checked(run_dir, listed, "mesh.npz"))) as mesh:
        triangles, owners = mesh["triangles"], mesh["owners"]
        positions = [mesh["reference"].astype(float)]
    steps = []
    for name in sorted(n for n in listed if n.startswith("states-") and n.endswith(".npz")):
        with np.load(io.BytesIO(_checked(run_dir, listed, name))) as chunk:
            steps.extend(int(s) for s in chunk["step"])
            positions.extend(chunk["x"].astype(float))
    published = summary["published_steps"]
    if steps != list(range(1, published + 1)):
        raise ValueError(f"{run_dir}: the states must hold the published steps 1 to {published} in order")
    return {
        "dir": run_dir,
        "support": manifest["scene"]["sphere"],
        "precision": manifest["arguments"]["precision"],
        "device": manifest["arguments"]["device"],
        "dt": float(manifest["dt_s"]),
        "status": summary["status"],
        "stopped": sorted(s["step"] for s in summary["stopped_steps"]),
        "center": np.asarray(sphere["center_m"], dtype=float),
        "radius": float(sphere["radius_m"]),
        "triangles": triangles,
        "owners": owners,
        "x": np.asarray(positions),
    }


def clearance(run):
    """Per state, the smallest distance from a cloth vertex to the sphere surface."""
    return np.min(np.linalg.norm(run["x"] - run["center"], axis=2), axis=1) - run["radius"]


def view_axes(azimuth=AZIMUTH, elevation=ELEVATION):
    """Screen right, screen up and the direction towards the viewer."""
    toward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    return right, np.cross(toward, right), toward


def _faces(points, triangles, colors, two_sided):
    right, up, toward = view_axes()
    tri = points[triangles]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    light = normal @ LIGHT
    light = 0.35 + 0.65 * (np.abs(light) if two_sided else np.clip(light, 0.0, 1.0))
    screen = np.stack([tri @ right, tri @ up], axis=-1)
    depth = (tri @ toward).mean(axis=1)
    return [(d, s, np.clip(c * v, 0.0, 1.0)) for d, s, c, v in zip(depth, screen, colors, light, strict=True)]


def draw_frame(ax, run, k, span):
    """Draw state ``k`` of the run (0 the initial state), faces sorted far to near."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb

    vertices, triangles = ball_mesh(run["radius"], 24)
    faces = _faces(vertices + run["center"], triangles, np.tile(to_rgb("0.75"), (len(triangles), 1)), False)
    layer = np.asarray([to_rgb(LAYERS[o % len(LAYERS)]) for o in run["owners"]])
    faces += _faces(run["x"][k], run["triangles"], layer, True)
    faces.sort(key=lambda item: item[0])
    ax.cla()
    ax.add_collection(PolyCollection([f[1] for f in faces], facecolors=[f[2] for f in faces], edgecolors="none"))
    ax.set_xlim(span[0], span[1])
    ax.set_ylim(span[2], span[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    state = "initial" if k == 0 else f"step {k}, {'STOPPED' if k in run['stopped'] else 'converged'}"
    ax.set_title(
        f"{run['support'].split(';')[0]}\n{run['precision']} {run['device']}  {state}, t = {k * run['dt']:.3f} s",
        fontsize=8,
    )


def frame_span(runs):
    """The screen range of every drawn state of every run, padded and squared up."""
    right, up, _toward = view_axes()
    points = []
    for run in runs:
        points.append(run["x"].reshape(-1, 3))
        points.append(run["center"] + run["radius"] * np.vstack([np.eye(3), -np.eye(3)]))
    points = np.concatenate(points)
    screen = np.stack([points @ right, points @ up], axis=1)
    lower, upper = screen.min(axis=0), screen.max(axis=0)
    half = float(np.max(upper - lower)) / 2 + 0.02
    centre = (lower + upper) / 2
    return centre[0] - half, centre[0] + half, centre[1] - half, centre[1] + half


def render(run_dirs, output, fps=25):
    """Write the runs' media into ``output``; returns the written file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    runs = [load(d) for d in run_dirs]
    if len({(r["dt"], len(r["x"])) for r in runs}) != 1:
        raise ValueError("the runs must share dt and their published step count")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    span = frame_span(runs)
    fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 5), squeeze=False)

    def frame(k):
        for ax, run in zip(axes[0], runs, strict=True):
            draw_frame(ax, run, k, span)

    count = len(runs[0]["x"])
    FuncAnimation(fig, frame, frames=picks(runs[0]["dt"] * np.arange(count), fps)).save(
        output / "motion.gif", writer=PillowWriter(fps=fps)
    )
    frame(count - 1)
    fig.savefig(output / "motion.png", dpi=100)
    plt.close(fig)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    for index, run in enumerate(runs):
        color = LAYERS[index % len(LAYERS)]
        label = f"{run['support'].split(';')[0]} {run['precision']}"
        top.plot(np.arange(count), 1e3 * clearance(run), color=color, linewidth=0.8, label=label)
        bottom.plot(run["stopped"], np.full(len(run["stopped"]), index), "|", color=color, markersize=10)
    top.axhline(0.0, color="0.3", linewidth=1.0)
    top.set_ylabel("vertex to sphere surface [mm]")
    top.set_title("renderer's vertex clearance, not the judged geometry", fontsize=8)
    top.legend(fontsize=7)
    bottom.set_yticks(range(len(runs)), [f"{len(r['stopped'])} stopped" for r in runs], fontsize=7)
    bottom.set_ylim(-0.5, len(runs) - 0.5)
    bottom.set_xlabel(f"step (dt = {runs[0]['dt']:g} s)")
    fig.tight_layout()
    fig.savefig(output / "clearance.png", dpi=100)
    plt.close(fig)
    return ["motion.gif", "motion.png", "clearance.png"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()
    for name in render(args.run_dirs, args.output, fps=args.fps):
        print(args.output / name)


if __name__ == "__main__":
    main()
