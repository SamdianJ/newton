# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Draw a run of the moving clamps (P13 E4) from its record; never runs the solver.

    python -m scripts.monolithic_reference.render_cloth_clamp <run_dir> [--output <dir>] [--fps 25]

``run_dir`` is the output of ``run_cloth_clamp``. Writes into ``--output`` (``<run_dir>/media`` by default):

- ``lift.gif``: the sheet lifted by one edge from the table, each side in its own color;
- ``lift.png``: four of its moments side by side;
- ``forces.png``: the force on the clamp that pulls the strip, with the reference solution, and the vertical forces of
  the clamp and the table on the lifted sheet, with its weight.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .render_cloth_hang import SIDES
from .render_cloth_sphere import raster, screen_span, shade, view_axes
from .render_friction import picks


def load(run_dir):
    """The parts of a complete run: per part its recipe, times, triangles, positions and forces."""
    run_dir = Path(run_dir)
    criteria, rows = (json.loads((run_dir / name).read_text()) for name in ("criteria.json", "rows.json"))
    if criteria.get("schema") != "cloth-clamp/1" or criteria["run_status"] != "COMPLETE":
        raise ValueError(f"{run_dir}: not a complete run of run_cloth_clamp")
    parts = {}
    with np.load(run_dir / "states.npz") as states:
        for name in ("stretch", "lift"):
            x, part = states[f"{name}_x"].astype(float), rows["recipe"]["parts"][name]
            if len(x) != len(rows[name]) + 1:
                raise ValueError(f"{run_dir}: states.npz and rows.json hold different steps of {name}")
            parts[name] = {
                "recipe": part,
                "times": part["dt_s"] * np.arange(len(x)),
                "triangles": states[f"{name}_triangles"],
                "x": x,
                **{
                    key: np.array([row[key] for row in rows[name]])
                    for key in ("moved_clamp_N", "clamps_N", "contact_N")
                },
            }
    title = f"{criteria['precision']} {criteria['device']}, clamps {criteria['clamps']}, {criteria['verdict']}"
    return parts, rows["values"], title


def table_top(part):
    """The corners and triangles of the top of the table, which is the plane z = 0."""
    x, y, _ = part["recipe"]["table_half_extents_m"]
    center = x / 2
    corners = np.array([[center - x, -y, 0], [center + x, -y, 0], [center + x, y, 0], [center - x, y, 0]])
    return corners, np.array([[0, 1, 2], [0, 2, 3]])


def draw_lift(ax, part, k, span):
    """Draw state ``k`` of the lift (0 the initial state) through a depth buffer."""
    from matplotlib.colors import to_rgb

    x, triangles = part["x"][k], part["triangles"]
    corners = x[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    colors = np.array([to_rgb(side) for side in SIDES])[(normals @ view_axes()[2] < 0).astype(int)]
    top, squares = table_top(part)
    gray = np.tile(to_rgb("0.8"), (len(squares), 1))
    surfaces = [(top, squares, shade(top, squares, gray, True)), (x, triangles, shade(x, triangles, colors, True))]
    ax.cla()
    ax.imshow(raster(surfaces, span), extent=span, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(f"t = {part['times'][k]:.2f} s", fontsize=8)


def draw_forces(parts, values, title, plt):
    """The forces of both parts over the time."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6))
    part = parts["stretch"]
    top.plot(part["times"][1:], 1e3 * part["moved_clamp_N"][:, 0], label="clamp")
    top.axhline(1e3 * values["exact_pull_N"], color="k", linestyle="--", linewidth=1, label="reference at rest")
    strain = part["recipe"]["move_m"][0] / part["recipe"]["sheet"]["length_m"]
    top.set_title(f"strip pulled to {100 * strain:g} %, {title}", fontsize=9)
    part, sheet = parts["lift"], parts["lift"]["recipe"]["sheet"]
    weight = sheet["surface_density_kg_m2"] * sheet["width_m"] ** 2 * part["recipe"]["gravity_m_s2"]
    for name, label in (("clamps_N", "clamp"), ("contact_N", "table")):
        bottom.plot(part["times"][1:], 1e3 * part[name][:, 2], label=label)
    bottom.axhline(1e3 * weight, color="k", linestyle="--", linewidth=1, label="weight")
    bottom.set_title("sheet lifted by one edge", fontsize=9)
    bottom.set_xlabel("time [s]", fontsize=8)
    top.set_ylabel("force along the strip [mN]", fontsize=8)
    bottom.set_ylabel("force up [mN]", fontsize=8)
    for ax in (top, bottom):
        ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(color="0.9", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def render(run_dir, output=None, fps=25):
    """Write the media; returns the written file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    parts, values, title = load(run_dir)
    output = Path(run_dir) / "media" if output is None else Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lift = parts["lift"]
    sheet = lift["x"].reshape(-1, 3)
    span = screen_span(np.concatenate([sheet, sheet * [1, 1, 0]]))
    fig, ax = plt.subplots(figsize=(5, 5))
    movie = FuncAnimation(fig, lambda k: draw_lift(ax, lift, k, span), frames=picks(lift["times"], fps))
    movie.save(output / "lift.gif", writer=PillowWriter(fps=fps))
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, k in zip(axes, np.linspace(0, len(lift["x"]) - 1, 4).round().astype(int), strict=True):
        draw_lift(ax, lift, k, span)
    fig.tight_layout()
    fig.savefig(output / "lift.png", dpi=130)
    plt.close(fig)
    fig = draw_forces(parts, values, title, plt)
    fig.savefig(output / "forces.png", dpi=130)
    plt.close(fig)
    return ["lift.gif", "lift.png", "forces.png"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args(argv)
    for name in render(args.run_dir, args.output, fps=args.fps):
        print(name)


if __name__ == "__main__":
    main()
