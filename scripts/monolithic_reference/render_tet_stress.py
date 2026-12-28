# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render recorded frames of a P10d tet stress run (``run_tet_stress``) to PNG images, offline.

    python -m scripts.monolithic_reference.render_tet_stress RUN --output <new dir> \\
        [--steps S [S ...] | --every N] [--color displacement|det_f] [--view ELEV AZIM] [--dpi D] [--gif FPS]

Each image draws the outward boundary triangles of the recorded positions (matplotlib, no solver import),
colored by the vertex displacement from the rest shape [m] or by det F of the triangle's tet, on one color
scale for all images of the call; fixed vertices are marked. The axes box is the union of all rendered
frames, so images of one call compare directly. ``--gif FPS`` also joins the images in step order into
``motion.gif`` (Pillow, looping). ``index.json`` lists every image (and the GIF) with its step, the color range
and the record digests; the images are for inspection only, never acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .tet_contact_criteria import TET_FACES, boundary_triangles
from .tet_stress_criteria import load_run, record_digests

COLORS = ("displacement", "det_f")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--steps", type=int, nargs="+", help="recorded steps to render")
    group.add_argument("--every", type=int, help="render every N-th recorded frame, plus the last one")
    parser.add_argument("--color", choices=COLORS, default="displacement")
    parser.add_argument("--view", type=float, nargs=2, default=(20.0, -60.0), metavar=("ELEV", "AZIM"))
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--gif", type=float, metavar="FPS", help="also write motion.gif at FPS frames per second")
    return parser.parse_args(argv)


def select_frames(steps, wanted=None, every=None):
    """Indices of the recorded frames to render: the listed steps, every N-th frame (and the last), or all."""
    steps = [int(s) for s in steps]
    if wanted is not None:
        missing = sorted(set(wanted) - set(steps))
        if missing:
            raise ValueError(f"Steps {missing} have no recorded frame; recorded: {steps[0]}..{steps[-1]}")
        return [steps.index(s) for s in dict.fromkeys(wanted)]
    if every is not None:
        if every < 1:
            raise ValueError("--every must be positive")
        return sorted(set(range(0, len(steps), every)) | {len(steps) - 1})
    return list(range(len(steps)))


def det_f(rest, x, tets):
    """det F of every tet at positions ``x`` against the rest shape."""
    a = rest[tets]
    b = x[tets]
    rest_edges = np.stack([a[:, 1] - a[:, 0], a[:, 2] - a[:, 0], a[:, 3] - a[:, 0]], axis=-1)
    edges = np.stack([b[:, 1] - b[:, 0], b[:, 2] - b[:, 0], b[:, 3] - b[:, 0]], axis=-1)
    return np.linalg.det(edges) / np.linalg.det(rest_edges)


def triangle_tets(tets, triangles):
    """The tet of each boundary triangle (its face key is unique on the boundary)."""
    faces = np.sort(np.asarray(tets, dtype=np.int64)[:, TET_FACES].reshape(-1, 3), axis=1)
    owner = np.repeat(np.arange(len(tets)), len(TET_FACES))
    lookup = {tuple(f): t for f, t in zip(faces.tolist(), owner.tolist(), strict=True)}
    return np.array([lookup[tuple(f)] for f in np.sort(triangles, axis=1).tolist()], dtype=np.int64)


def render(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: PLC0415

    if args.gif is not None and not args.gif > 0:
        raise ValueError(f"--gif must be a positive frame rate, not {args.gif}")
    run = load_run(args.run)
    if run.topology is None or run.frames is None:
        raise ValueError(f"{args.run} has no topology.npz or initial.npz")
    rest = np.asarray(run.topology["rest_positions"], dtype=float)
    tets = np.asarray(run.topology["tet_indices"], dtype=np.int64)
    fixed = np.asarray(run.topology["fixed"], dtype=bool)
    triangles = boundary_triangles(tets, rest)
    owners = triangle_tets(tets, triangles)
    chosen = select_frames(run.frames["step"], args.steps, args.every)
    positions = [run.frames["x"][i] for i in chosen]
    if args.color == "displacement":
        values = [np.linalg.norm(x - rest, axis=1)[triangles].mean(axis=1) for x in positions]
        label = "displacement from rest [m]"
    else:
        values = [det_f(rest, x, tets)[owners] for x in positions]
        label = "det F"
    low = float(min(v.min() for v in values))
    high = float(max(v.max() for v in values))
    if high <= low:
        high = low + 1.0
    every_point = np.concatenate(positions)
    lo, hi = every_point.min(axis=0), every_point.max(axis=0)
    center, half = 0.5 * (lo + hi), 0.5 * float((hi - lo).max()) or 1.0
    args.output.mkdir(parents=True, exist_ok=False)
    cmap = plt.get_cmap("viridis")
    images = []
    for index, x, value in zip(chosen, positions, values, strict=True):
        step = int(run.frames["step"][index])
        figure = plt.figure(figsize=(6.4, 4.8))
        axes = figure.add_subplot(projection="3d")
        mesh = Poly3DCollection(x[triangles], linewidths=0.1, edgecolors="k")
        mesh.set_facecolor(cmap((value - low) / (high - low)))
        axes.add_collection3d(mesh)
        if fixed.any():
            axes.scatter(*x[fixed].T, s=2, c="r", depthshade=False)
        for setter, c in zip((axes.set_xlim, axes.set_ylim, axes.set_zlim), center, strict=True):
            setter(c - half, c + half)
        axes.set_box_aspect((1, 1, 1))
        axes.view_init(elev=args.view[0], azim=args.view[1])
        axes.set_xlabel("x [m]")
        axes.set_ylabel("y [m]")
        axes.set_zlabel("z [m]")
        scale = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(low, high))
        figure.colorbar(scale, ax=axes, shrink=0.7, label=label)
        axes.set_title(f"{run.manifest['arguments'].get('scene')} step {step}")
        name = f"step-{step:05d}.png"
        figure.savefig(args.output / name, dpi=args.dpi)
        plt.close(figure)
        images.append(
            {"step": step, "file": name, "sha256": hashlib.sha256((args.output / name).read_bytes()).hexdigest()}
        )
    index = {
        "schema": "tet-stress-render/1",
        "run": str(Path(args.run).resolve()),
        "record_digests": record_digests(args.run),
        "color": args.color,
        "color_range": [low, high],
        "view": list(args.view),
        "images": images,
        "gif": None if args.gif is None else write_gif(args.output, images, args.gif),
        "purpose": "inspection only, never acceptance",
    }
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def write_gif(output, images, fps):
    """Join the rendered images in step order into ``motion.gif`` at ``fps`` frames per second, looping."""
    from PIL import Image

    ordered = sorted(images, key=lambda image: image["step"])
    frames = [Image.open(output / image["file"]).convert("RGB") for image in ordered]
    frames = [frame.quantize(colors=255) for frame in frames]
    path = output / "motion.gif"
    duration = max(1, round(1000.0 / fps))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0)
    return {
        "file": path.name,
        "fps": fps,
        "frames": len(frames),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main(argv=None):
    render(parse_arguments(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
