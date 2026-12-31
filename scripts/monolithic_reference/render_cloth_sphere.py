# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render recorded cloth-on-sphere E2 runs side by side from their records; never reruns physics.

    python -m scripts.monolithic_reference.render_cloth_sphere <run_dir> [<run_dir> ...] --output <dir> [--fps 25]

Each run is a ``cloth_contact_run`` record of a cloth stack dropped on a sphere (the E2 ``sphere`` and
``sphere_mesh`` cases): ``manifest.json``, ``summary.json``, ``mesh.npz`` and ``states-*.npz``, each with the
hash its ``files.sha256`` lists. The runs must share ``dt``, their published step count and the recipe up to
the sphere's ``mesh`` entry (the analytic and the mesh sphere recipes differ only there).
Writes into ``--output``:

- ``motion.gif``: the runs side by side at the same step, seen obliquely and drawn with a depth buffer, the
  cloth coloured by layer and the sphere of the recipe the manifest records; each panel is titled with the
  run's support, method, precision, device, status and published steps, and the step's publication (converged
  or stopped);
- ``motion.png``: the last frame;
- ``clearance.png``: per run, the smallest gap from a cloth vertex to the contact surface ``R + h/2`` of the
  recipe's analytic sphere after each step (negative inside), and the stopped steps. A mesh sphere collides
  with its inscribed mesh, whose facets lie slightly inside that reference. The gap is this renderer's vertex
  measurement for illustration; E2 does not judge the cloth-sphere gap (its ``quality.jsonl`` checks the
  cloth layers against each other).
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
SIZE = 480


def _checked(run_dir, listed, name):
    """The bytes of a record file whose hash ``files.sha256`` lists."""
    data = (run_dir / name).read_bytes()
    if listed.get(name) != hashlib.sha256(data).hexdigest():
        raise ValueError(f"{run_dir / name}: hash differs from files.sha256")
    return data


def read_record(run_dir):
    """The manifest, the summary and the mesh of a ``cloth_contact_run`` record, and the vertex positions before the
    first and after every published step."""
    run_dir = Path(run_dir)
    listed = {}
    for line in (run_dir / "files.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name] = digest
    manifest = json.loads(_checked(run_dir, listed, "manifest.json"))
    summary = json.loads(_checked(run_dir, listed, "summary.json"))
    with np.load(io.BytesIO(_checked(run_dir, listed, "mesh.npz"))) as arrays:
        mesh = {name: arrays[name] for name in arrays.files}
    positions, steps = [mesh["reference"].astype(float)], []
    for name in sorted(n for n in listed if n.startswith("states-") and n.endswith(".npz")):
        with np.load(io.BytesIO(_checked(run_dir, listed, name))) as chunk:
            steps.extend(int(s) for s in chunk["step"])
            positions.extend(chunk["x"].astype(float))
    published = summary["published_steps"]
    if steps != list(range(1, published + 1)):
        raise ValueError(f"{run_dir}: the states must hold the published steps 1 to {published} in order")
    return manifest, summary, mesh, np.asarray(positions)


def load(run_dir):
    """The run's sphere, mesh, initial and published vertex positions, and its publications."""
    run_dir = Path(run_dir)
    manifest, summary, mesh, positions = read_record(run_dir)
    sphere, thickness = manifest["scene"]["recipe"].get("sphere"), mesh["thicknesses"]
    if sphere is None:
        raise ValueError(f"{run_dir}: not a cloth-on-sphere record")
    if not np.all(thickness == thickness[0]):
        raise ValueError(f"{run_dir}: the cloth thickness varies, so no single contact surface R + h/2 exists")
    return {
        "dir": run_dir,
        "support": manifest["scene"]["sphere"],
        "method": manifest["arguments"]["method"],
        "precision": manifest["arguments"]["precision"],
        "device": manifest["arguments"]["device"],
        "dt": float(manifest["dt_s"]),
        "recipe": json.dumps(
            {**manifest["scene"]["recipe"], "sphere": {k: v for k, v in sphere.items() if k != "mesh"}}, sort_keys=True
        ),
        "status": summary["status"],
        "published": summary["published_steps"],
        "planned": summary["planned_steps"],
        "stopped": sorted(s["step"] for s in summary["stopped_steps"]),
        "center": np.asarray(sphere["center_m"], dtype=float),
        "radius": float(sphere["radius_m"]),
        "half_thickness": 0.5 * float(thickness[0]),
        "triangles": mesh["triangles"],
        "owners": mesh["owners"],
        "x": positions,
    }


def clearance(run):
    """Per state, the smallest gap from a cloth vertex to the contact surface ``R + h/2`` of the sphere."""
    distance = np.min(np.linalg.norm(run["x"] - run["center"], axis=2), axis=1)
    return distance - run["radius"] - run["half_thickness"]


def view_axes(azimuth=AZIMUTH, elevation=ELEVATION):
    """Screen right, screen up and the direction towards the viewer."""
    toward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    return right, np.cross(toward, right), toward


def shade(points, triangles, colors, two_sided):
    """Face colours lit by ``LIGHT``; a two-sided face is lit on the side the viewer sees."""
    _right, _up, toward = view_axes()
    tri = points[triangles]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    if two_sided:
        normal *= np.where(normal @ toward < 0.0, -1.0, 1.0)[:, None]
    light = 0.35 + 0.65 * np.clip(normal @ LIGHT, 0.0, 1.0)
    return np.clip(colors * light[:, None], 0.0, 1.0)


def raster(surfaces, span, size=SIZE):
    """An RGB image of ``surfaces`` (points, triangles, face colours) over the screen ``span``: per pixel the
    surface nearest the viewer, with the depth interpolated across each triangle."""
    if not np.isclose(span[1] - span[0], span[3] - span[2]):
        raise ValueError(f"the screen span {span} must be square")
    right, up, toward = view_axes()
    image = np.ones((size, size, 3))
    nearest = np.full((size, size), -np.inf)
    scale = size / (span[1] - span[0])
    for points, triangles, colors in surfaces:
        column, row, depth = (points @ right - span[0]) * scale, (span[3] - points @ up) * scale, points @ toward
        for corners, color in zip(triangles, colors, strict=True):
            xs, ys, zs = column[corners], row[corners], depth[corners]
            area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
            x0, x1 = max(int(np.floor(xs.min())), 0), min(int(np.ceil(xs.max())), size - 1)
            y0, y1 = max(int(np.floor(ys.min())), 0), min(int(np.ceil(ys.max())), size - 1)
            if abs(area) < 1e-12 or x0 > x1 or y0 > y1:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((xs[1] - gx) * (ys[2] - gy) - (xs[2] - gx) * (ys[1] - gy)) / area
            w1 = ((xs[2] - gx) * (ys[0] - gy) - (xs[0] - gx) * (ys[2] - gy)) / area
            w2 = 1.0 - w0 - w1
            z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
            block = nearest[y0 : y1 + 1, x0 : x1 + 1]
            win = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (z > block)
            block[win] = z[win]
            image[y0 : y1 + 1, x0 : x1 + 1][win] = color
    return image


def draw_frame(ax, run, k, span):
    """Draw state ``k`` of the run (0 the initial state) through a depth buffer."""
    from matplotlib.colors import to_rgb

    vertices, triangles = ball_mesh(run["radius"], 24)
    sphere = vertices + run["center"]
    gray = np.tile(to_rgb("0.75"), (len(triangles), 1))
    layer = np.asarray([to_rgb(LAYERS[o % len(LAYERS)]) for o in run["owners"]])
    surfaces = [
        (sphere, triangles, shade(sphere, triangles, gray, False)),
        (run["x"][k], run["triangles"], shade(run["x"][k], run["triangles"], layer, True)),
    ]
    ax.cla()
    ax.imshow(raster(surfaces, span), extent=span, interpolation="nearest")
    ax.set_axis_off()
    state = "initial" if k == 0 else f"step {k}, {'STOPPED' if k in run['stopped'] else 'converged'}"
    ax.set_title(
        f"{run['support'].split(';')[0]}\n{run['method']} {run['precision']} {run['device']}, {run['status']} "
        f"{run['published']} of {run['planned']} steps\n{state}, t = {k * run['dt']:.3f} s",
        fontsize=8,
    )


def frame_span(runs):
    """The screen range of every drawn state of every run, padded and squared up."""
    points = []
    for run in runs:
        points.append(run["x"].reshape(-1, 3))
        points.append(run["center"] + run["radius"] * np.vstack([np.eye(3), -np.eye(3)]))
    return screen_span(np.concatenate(points))


def screen_span(points):
    """The square screen range of ``points`` with a margin of 0.02 m."""
    right, up, _toward = view_axes()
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
    if len({(r["dt"], len(r["x"]), r["recipe"]) for r in runs}) != 1:
        raise ValueError("the runs must share dt, their published step count and the recipe up to the sphere mesh")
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
    top.set_ylabel("vertex gap to R + h/2 [mm]")
    top.set_title(
        "renderer's vertex gap to the contact surface of the recipe's analytic sphere; E2 does not judge it", fontsize=8
    )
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
