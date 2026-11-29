# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render a recorded P9e multi-tet run from its saved frames; never reruns physics.

    python -m scripts.monolithic_reference.render_tet_contact <run dir> [--fps 25] [--output <dir>]

Writes into the run directory (or ``--output``):

- ``render.gif``: the boundary surfaces sampled at ``fps`` frames per simulated second, plus the last frame;
- ``preview.png``: the last frame;
- ``keyframe-<k>-<phase>.png``: the last recorded step of each recipe phase (E1 settle and rest, E2 approach,
  compress, hold, release and free, E3 settle and rest), the gallery stills;
- ``render.json``: the run identity, view, frame picks and colouring rule.

Colouring: each tet body has its own colour (tab10 by body index); particles carrying a nonzero published tet
contact force (``tet_contact_particle_force``) are marked in red; the ground plane, static walls and the driven
plates are drawn grey. One fixed camera per run (elevation 20, azimuth -60 degrees by default) frames every
recorded position.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .tet_contact_criteria import _phase_steps, load_run, make_bodies

ELEVATION, AZIMUTH = 20.0, -60.0


def _box_edges(center, half, rotation=None):
    """The 12 edges of a box as (2, 3) segments."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float) * half
    if rotation is not None:
        corners = corners @ rotation.T
    corners += center
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return [corners[[a, b]] for a, b in pairs]


def _quat_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def keyframes(recipe, steps):
    """(phase name, frame index) of the last recorded step of each recipe phase that the record reaches."""
    index = {int(step): k for k, step in enumerate(steps)}
    picks = []
    for name, (_first, last) in _phase_steps(recipe).items():
        reached = [s for s in index if s <= last]
        if reached and max(reached) >= _first:
            picks.append((name, index[max(reached)]))
    return picks


def render(directory, *, fps=25, output=None, dpi=100, elevation=ELEVATION, azimuth=AZIMUTH):
    """Render the record in ``directory``; returns the output directory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: PLC0415

    run = load_run(directory)
    if run.frames is None:
        raise ValueError(f"{directory} records no frames ({run.summary.get('status')}): nothing to render")
    topology, frames, recipe = run.topology, run.frames, run.manifest["recipe"]
    bodies = make_bodies(topology)
    dt = float(topology["dt"][0])
    steps = frames["step"]
    stride = max(1, round(1 / (fps * dt)))
    picks = list(range(0, len(steps), stride))
    if picks[-1] != len(steps) - 1:
        picks.append(len(steps) - 1)
    x = frames["x"]
    lower, upper = x.reshape(-1, 3).min(axis=0), x.reshape(-1, 3).max(axis=0)
    centre, half = (lower + upper) / 2, max(float(np.max(upper - lower)) / 2 * 1.1, 0.02)
    colours = plt.cm.tab10(np.arange(len(bodies)) % 10)
    split = frames.get("tet_contact_particle_force")
    scene = run.manifest["arguments"]["scene"]
    precision = run.manifest["arguments"]["precision"]
    sha = str(run.manifest.get("source_sha", ""))[:8]
    walls = list(zip(topology.get("wall_centers", []), topology.get("wall_half_extents", []), strict=True))
    plate_half = topology.get("plate_half_extents")
    plate_bodies = topology.get("plate_bodies")
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")

    def draw(k):
        ax.cla()
        for colour, body in zip(colours, bodies, strict=True):
            ax.add_collection3d(
                Poly3DCollection(body.tri_points(x[k]), facecolor=colour, edgecolor="0.25", linewidth=0.2, alpha=0.6)
            )
        if split is not None:
            loaded = np.flatnonzero(np.linalg.norm(split[k], axis=1) > 0)
            if len(loaded):
                ax.scatter(*x[k, loaded].T, color="red", s=4, depthshade=False)
        height = float(topology["ground_height"][0])
        if np.isfinite(height):
            grid = np.linspace(-half, half, 2)
            gx, gy = np.meshgrid(centre[0] + grid, centre[1] + grid)
            ax.plot_surface(gx, gy, np.full_like(gx, height), color="0.85", alpha=0.3)
        edges = [edge for c, h in walls for edge in _box_edges(np.asarray(c), np.asarray(h))]
        if plate_bodies is not None and "body_q" in frames:
            for body in np.atleast_1d(plate_bodies):
                pose = frames["body_q"][k][int(body)]
                edges += _box_edges(pose[:3], np.asarray(plate_half), _quat_matrix(pose[3:]))
        if edges:
            ax.add_collection3d(Line3DCollection(edges, colors="0.4", linewidths=0.6))
        ax.set_xlim(centre[0] - half, centre[0] + half)
        ax.set_ylim(centre[1] - half, centre[1] + half)
        ax.set_zlim(centre[2] - half, centre[2] + half)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elevation, azim=azimuth)
        ax.set_title(f"{scene} {precision} step {int(steps[k])}, t = {steps[k] * dt:.3f} s ({sha})")

    target = Path(output or directory)
    target.mkdir(parents=True, exist_ok=True)
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, str(target / "render.gif"), dpi=dpi):
        for k in picks:
            draw(k)
            writer.grab_frame()
    draw(len(steps) - 1)
    fig.savefig(target / "preview.png", dpi=2 * dpi)
    stills = []
    for number, (phase, k) in enumerate(keyframes(recipe, steps)):
        draw(k)
        name = f"keyframe-{number}-{phase}.png"
        fig.savefig(target / name, dpi=2 * dpi)
        stills.append({"phase": phase, "step": int(steps[k]), "file": name})
    plt.close(fig)
    (target / "render.json").write_text(
        json.dumps(
            {
                "run": str(Path(directory).resolve()),
                "source_sha": run.manifest.get("source_sha"),
                "scene": scene,
                "precision": precision,
                "view": {
                    "elevation_deg": elevation,
                    "azimuth_deg": azimuth,
                    "centre_m": centre.tolist(),
                    "half_m": half,
                },
                "gif_fps": fps,
                "gif_steps": [int(steps[k]) for k in picks],
                "keyframes": stills,
                "colouring": "tab10 per tet body; red: particles with a nonzero tet_contact_particle_force; grey: "
                "ground, walls and plates",
            },
            indent=1,
        )
        + "\n"
    )
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--elevation", type=float, default=ELEVATION)
    parser.add_argument("--azimuth", type=float, default=AZIMUTH)
    args = parser.parse_args(argv)
    print(render(args.run, fps=args.fps, output=args.output, elevation=args.elevation, azimuth=args.azimuth))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
