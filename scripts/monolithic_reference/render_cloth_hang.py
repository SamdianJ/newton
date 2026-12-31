# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render recorded hanging sheets (P13 E2) side by side from their records; never reruns physics.

    python -m scripts.monolithic_reference.render_cloth_hang <run_dir> [<run_dir> ...] --output <dir> [--fps 25]

Each run is a record of ``run_cloth_hang`` with both corners held, checked against its ``files.sha256``. The runs may
differ in their cells, but not in the recipe and the published step count. Writes into ``--output``:

- ``motion.gif``: the sheets at the same step, each side of the cloth in its own color;
- ``motion.png``: the last frame;
- ``corners.png``: per run, the vertical force of the shell on each corner after every step, as
  ``cloth_stage_criteria`` computes it from the positions, against half the weight of the free vertices.
"""

import argparse
from pathlib import Path

import numpy as np

from .cloth_stage_criteria import corner_forces, stencils_of, vertex_masses
from .render_cloth_sphere import raster, read_record, screen_span, shade, view_axes
from .render_friction import picks

SIDES = ("tab:blue", "tab:orange")
MATERIAL = ("membrane_lambda_N_m", "membrane_mu_N_m", "bending_alpha_N_m", "bending_beta_N_m")


def load(run_dir):
    """The record of a sheet hanging from two corners: its title, times, positions and corners."""
    manifest, summary, mesh, x = read_record(run_dir)
    arguments = manifest["arguments"]
    if arguments.get("held_corners") != 2:
        raise ValueError(f"{run_dir}: not a record of a sheet held at two corners")
    cells, dt = arguments["cells"], float(manifest["dt_s"])
    return {
        "title": f"{cells} x {cells} cells, {arguments['precision']} {arguments['device']}, {summary['status']}, "
        f"{len(summary['stopped_steps'])} of {summary['published_steps']} steps stopped",
        "recipe": manifest["scene"]["recipe"],
        "gravity": np.asarray(manifest["scene"]["gravity_m_s2"], dtype=float),
        "times": dt * np.arange(len(x)),
        "triangles": mesh["triangles"],
        "x": x,
        "held": [cells, x.shape[1] - 1],
    }


def corner_loads(run):
    """The vertical force [N] on each corner after every step, and half the weight [N] of the free vertices."""
    reference, material = run["x"][0], run["recipe"]["material"]
    magnitude = np.linalg.norm(run["gravity"])
    masses = vertex_masses(reference, run["triangles"], material["surface_density_kg_m2"])
    masses[run["held"]] = 0.0
    stencils = stencils_of(run["triangles"], len(reference))
    forces = corner_forces(reference, stencils, run["held"], [material[k] for k in MATERIAL], run["x"][1:])
    return forces @ (-run["gravity"] / magnitude), masses.sum() * magnitude / 2


def draw_frame(ax, run, k, span):
    """Draw state ``k`` of the run (0 the initial state) through a depth buffer."""
    from matplotlib.colors import to_rgb

    x, triangles = run["x"][k], run["triangles"]
    corners = x[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    colors = np.array([to_rgb(side) for side in SIDES])[(normals @ view_axes()[2] < 0).astype(int)]
    ax.cla()
    ax.imshow(raster([(x, triangles, shade(x, triangles, colors, True))], span), extent=span, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(f"{run['title']}\nt = {run['times'][k]:.3f} s", fontsize=8)


def render(run_dirs, output, fps=25):
    """Write the runs' media into ``output``; returns the written file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    runs = [load(run_dir) for run_dir in run_dirs]
    if any(run["recipe"] != runs[0]["recipe"] or len(run["x"]) != len(runs[0]["x"]) for run in runs):
        raise ValueError("the runs must share the recipe and their published step count")
    loads = [corner_loads(run) for run in runs]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    span = screen_span(np.concatenate([run["x"].reshape(-1, 3) for run in runs]))
    fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 5), squeeze=False)

    def frame(k):
        for ax, run in zip(axes[0], runs, strict=True):
            draw_frame(ax, run, k, span)

    frames = picks(runs[0]["times"], fps)
    FuncAnimation(fig, frame, frames=frames).save(output / "motion.gif", writer=PillowWriter(fps=fps))
    frame(frames[-1])
    fig.savefig(output / "motion.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(len(runs), 1, figsize=(8, 3 * len(runs)), sharex=True, squeeze=False)
    for ax, run, (forces, half) in zip(axes[:, 0], runs, loads, strict=True):
        for i, style in enumerate(("-", "--")):
            ax.plot(run["times"][1:], 1e3 * forces[:, i], style, linewidth=1, label=f"corner {i + 1}")
        ax.axhline(1e3 * half, color="0.4", linewidth=1, linestyle=":", label="half the weight")
        ax.set_title(run["title"], fontsize=8)
        ax.set_ylabel("force up [mN]", fontsize=8)
        ax.legend(fontsize=7)
    axes[-1, 0].set_xlabel("time [s]", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "corners.png", dpi=100)
    plt.close(fig)
    return ["motion.gif", "motion.png", "corners.png"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args(argv)
    for name in render(args.run_dirs, args.output, fps=args.fps):
        print(args.output / name)


if __name__ == "__main__":
    main()
