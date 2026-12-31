# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render the record of a finger or grip run of ``run_tactile_layer`` (E2, E2F, E3), offline.

    python -m scripts.monolithic_reference.render_tactile_layer RUN --output <new directory> \\
        [--steps S [S ...] | --every N] [--view PITCH YAW] [--fps F]

Each image shows the links, the object and the pads at one stored step beside what the pads read there: the pressure at
the touched points of each pad, with the friction as arrows on a part of them, red where friction is at its limit (sliding,
or touched only in that step), and the sums of the pads' pressure and friction over their area at every stored step. A pad
bonded to a link is shown in the frame of the link, otherwise in that of the world. All of it comes from the record;
nothing is solved again. The title names what sets the run apart (``remarks``) and a step that stopped before it
converged; the stopped steps are also marked on the time axis.

``--fps`` also joins the images in step order into ``motion.gif`` and, where ffmpeg is installed, ``motion.mp4``; each
image is shown equally long, however far apart the stored steps are. ``index.json`` lists the images with the digests of
the record. The images are for inspection only, never acceptance.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.viewer

from .render_tet_stress import select_frames, write_gif

SIZE = 720  # pixels of an image's height


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--steps", type=int, nargs="+", help="stored steps to render")
    group.add_argument("--every", type=int, help="render every N-th stored step, plus the last one")
    parser.add_argument("--view", type=float, nargs=2, default=(-12.0, 70.0), metavar=("PITCH", "YAW"))
    parser.add_argument("--fps", type=float, help="also write motion.mp4 and motion.gif")
    return parser.parse_args(argv)


def load(path):
    """The record of a run: its manifest, summary, static arrays, stored frames and each pad's field at every one but the first."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("schema") != "tactile-layer-run/1":
        raise ValueError(f"{path} is not a run of run_tactile_layer")
    summary = json.loads((path / "summary.json").read_text())
    topology, frames = (dict(np.load(path / name)) for name in ("topology.npz", "frames.npz"))
    if "x" not in frames or "body_q" not in frames:
        raise ValueError(f"{path} is a run of scene {manifest['recipe'].get('scene')}, which has no finger to show")
    samples = [dict(np.load(path / f"contact-{i}.npz")) for i in range(len(frames["step"]) - 1)]
    prefixes = sorted(k.removesuffix("field_position") for k in samples[0] if k.endswith("field_position"))
    fields = {
        prefix.rstrip("_") or "pad": [
            {k.removeprefix(f"{prefix}field_"): v for k, v in sample.items() if k.startswith(f"{prefix}field_")}
            for sample in samples
        ]
        for prefix in prefixes
    }
    return manifest, summary, topology, frames, fields


def scene_model(topology):
    """A Model that only serves to show the record."""
    builder, shape = newton.ModelBuilder(), newton.ModelBuilder.ShapeConfig(density=0.0)
    for q in topology["body_q"]:
        builder.add_body(xform=wp.transform(*q.tolist()))
    if "shape_body" in topology:
        boxes = zip(topology["shape_body"], topology["shape_transform"], topology["shape_scale"], strict=True)
    else:
        boxes = [(topology["tip"][0], topology["link_transform"], topology["link_scale"])]
        if "object_points" in topology:
            mesh = newton.Mesh(topology["object_points"], topology["object_faces"].ravel(), compute_inertia=False)
            builder.add_shape_mesh(-1, mesh=mesh, cfg=shape)
        else:
            boxes.append((-1, topology["object_transform"], topology["object_scale"]))
    for body, at, scale in boxes:
        half = [float(v) for v in scale]
        builder.add_shape_box(
            int(body), xform=wp.transform(*at.tolist()), hx=half[0], hy=half[1], hz=half[2], cfg=shape
        )
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=topology["rest_positions"].tolist(),
        indices=topology["tet_indices"].ravel().tolist(),
        density=1000.0,
        k_mu=1.0,
        k_lambda=1.0,
        k_damp=0.0,
    )
    return builder.finalize(device="cpu")


def pictures(topology, frames, chosen, view):
    """The scene at each chosen frame, seen from a camera that keeps the pads of all of them in sight."""
    model = scene_model(topology)
    state = model.state()
    viewer = newton.viewer.ViewerGL(width=SIZE, height=SIZE, headless=True)
    viewer.set_model(model)
    points = frames["x"][chosen].reshape(-1, 3)
    low, high = points.min(axis=0), points.max(axis=0)
    pitch, yaw = np.radians(view)
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    camera = 0.5 * (low + high) - 1.9 * np.linalg.norm(high - low) * forward
    viewer.set_camera(wp.vec3(*camera), pitch=view[0], yaw=view[1])
    for number, i in enumerate(chosen):
        state.body_q.assign(frames["body_q"][i])
        state.particle_q.assign(frames["x"][i])
        for _ in range(1 if number else 2):  # the first image of a new window is empty
            viewer.begin_frame(float(frames["step"][i] * topology["dt"][0]))
            viewer.log_state(state)
            viewer.end_frame()
        yield viewer.get_frame().numpy()
    viewer.close()


def face_axes(name, field):
    """The axis through the face of a pad and the two along it, from the touched points."""
    normals = np.concatenate([f["normal"] for f in field])
    if not len(normals):
        raise ValueError(f"The {name} pad touched nothing in the stored steps")
    through = int(np.argmax(np.abs(normals.mean(axis=0))))
    return through, [axis for axis in range(3) if axis != through]


def sum_forces(field):
    """Size of the summed pressure and of the summed friction [N] on a pad at each stored step.

    The contact force is not split along the axes of the face: on a curved face the pressure has a part along them.
    """
    parts = [[(f["area"][:, None] * f[f"{part}_traction"]).sum(axis=0) for f in field] for part in ("normal", "shear")]
    return tuple(np.linalg.norm(part, axis=1) for part in parts)


def spread(at, cells=12):
    """One of the points ``at`` [N, 2] per square of a grid with ``cells`` squares along the longer side: the nearest to
    its center."""
    low, size = at.min(0), max(float(np.ptp(at, axis=0).max()) / cells, 1e-9)
    square = np.minimum((at - low) // size, cells - 1)
    away = np.linalg.norm(at - low - (square + 0.5) * size, axis=1)
    order = np.lexsort((away, square[:, 1], square[:, 0]))
    return np.sort(order[np.unique(square[order], axis=0, return_index=True)[1]])


def remarks(manifest, summary):
    """What sets this run apart from a complete one of a committed recipe on CUDA with its graph, in words."""
    arguments, stopped = manifest["arguments"], summary["stopped_steps"]
    without, recipe = arguments.get("without") or [], Path(arguments["recipe"])
    found = [f"run {summary['status']}"] if summary["status"] != "COMPLETE" else []
    found += [f"without {' and '.join(without)}"] if without else []
    found += ["modified checkout"] if manifest.get("git_status") else []
    found += [] if recipe.parent.name == "fixtures" and "_frozen_" in recipe.name else [f"recipe {recipe.name}"]
    found += [] if str(manifest["device"]).startswith("cuda") else [f"on {manifest['device']}"]
    found += [] if arguments.get("graph") else ["no graph"]
    return found + ([f"{len(stopped)} of {summary['published_steps']} steps stopped"] if stopped else [])


def write_mp4(output, images, fps):
    """Join the images into ``motion.mp4`` at ``fps`` images per second; say so where ffmpeg is missing."""
    if not shutil.which("ffmpeg"):
        print("ffmpeg is not installed: no motion.mp4")
        return None
    names = output / "images.txt"
    names.write_text("".join(f"file '{image['file']}'\nduration {1 / fps}\n" for image in images))
    command = ["ffmpeg", "-loglevel", "error", "-f", "concat", "-i", names.name, "-vf", "format=yuv420p"]
    subprocess.run([*command, "-r", str(fps), "motion.mp4"], cwd=output, check=True)
    names.unlink()
    digest = hashlib.sha256((output / "motion.mp4").read_bytes()).hexdigest()
    return {"file": "motion.mp4", "fps": fps, "images": len(images), "sha256": digest}


def render(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest, summary, topology, frames, fields = load(args.run)
    chosen = sorted(i for i in select_frames(frames["step"], args.steps, args.every) if i > 0)
    if not chosen:
        raise ValueError("Step 0 has no contact to show; choose a later one")
    if args.fps is not None and not args.fps > 0:
        raise ValueError(f"--fps must be positive, not {args.fps}")
    time = frames["step"][1:] * topology["dt"][0]
    axes_of = {name: face_axes(name, field) for name, field in fields.items()}
    stopped = sorted(entry["step"] for entry in summary["stopped_steps"])
    remark = remarks(manifest, summary)
    top = max(np.linalg.norm(f["normal_traction"], axis=1).max(initial=0) for field in fields.values() for f in field)
    shear = max(np.linalg.norm(f["shear_traction"], axis=1).max(initial=0) for field in fields.values() for f in field)
    args.output.mkdir(parents=True, exist_ok=False)
    images = []
    for i, picture in zip(chosen, pictures(topology, frames, chosen, args.view), strict=True):
        figure = plt.figure(figsize=(SIZE * 16 / 9 / 100, SIZE / 100), dpi=100)
        left = figure.add_axes((0.0, 0.0, 9 / 16, 1.0))
        left.imshow(picture)
        left.axis("off")
        for k, (name, field) in enumerate(fields.items()):
            along = axes_of[name][1]
            now, every = field[i - 1], 1e3 * np.concatenate([f["position"] for f in field])[:, along]
            width = 0.36 / len(fields)
            axes = figure.add_axes((0.62 + k * 0.38 / len(fields), 0.55, width - 0.03 * (len(fields) > 1), 0.36))
            at, sliding = 1e3 * now["position"][:, along], now["contact_state"] == 2
            pressure = np.linalg.norm(now["normal_traction"], axis=1) / 1e3
            dots = axes.scatter(*at.T, c=pressure, s=14, cmap="viridis", vmin=0, vmax=top / 1e3)
            if shear > 0 and len(at):
                shown = spread(at)
                drawn = now["shear_traction"][shown][:, along]
                look = {"color": np.where(sliding[shown], "tab:red", "w"), "edgecolor": "k", "linewidth": 0.4}
                arrows = axes.quiver(*at[shown].T, *drawn.T, scale=7 * shear, width=0.012, **look)
                axes.quiverkey(
                    arrows,
                    0.86,
                    1.13,
                    shear,
                    f"{shear / 1e3:.3g} kPa",
                    labelpos="N",
                    fontproperties={"size": 6},
                    color="0.6",
                )
            for setter, c in zip((axes.set_xlim, axes.set_ylim), range(2), strict=True):
                setter(every[:, c].min() - 0.5, every[:, c].max() + 0.5)
            axes.set_aspect("equal")
            axes.set_title(f"{name}: pressure [kPa],\nred: friction at its limit", fontsize=8, loc="left")
            axes.tick_params(labelsize=7)
            axes.set_xlabel(f"{'xyz'[along[0]]} [mm]", fontsize=7)
            axes.set_ylabel(f"{'xyz'[along[1]]} [mm]", fontsize=7)
        bar = figure.add_axes((0.62, 0.465, 0.35, 0.012))
        figure.colorbar(dots, cax=bar, orientation="horizontal").ax.tick_params(labelsize=7)
        axes = figure.add_axes((0.62, 0.08, 0.35, 0.3))
        for k, (name, field) in enumerate(fields.items()):
            pressed, rubbed = sum_forces(field)
            # The pads of a grip read nearly the same: the first curve stays visible under the second.
            wide = 1.5 + 2.5 * (len(fields) - 1 - k)
            (line,) = axes.plot(time, pressed, "-", linewidth=wide, label=f"{name}: pressure")
            axes.plot(time, rubbed, "--", linewidth=wide, color=line.get_color(), label=f"{name}: friction")
        if stopped:
            at_axis = axes.get_xaxis_transform()
            axes.plot(
                np.array(stopped) * topology["dt"][0], [0.02] * len(stopped), "|", color="tab:red", markersize=9,
                transform=at_axis, label="stopped step",
            )  # fmt: skip
        axes.axvline(time[i - 1], color="k", linewidth=0.8)
        axes.set_xlabel("time [s]", fontsize=8)
        axes.set_ylabel("sum over the pad [N]", fontsize=8)
        axes.tick_params(labelsize=7)
        axes.legend(fontsize=7)
        step, name = int(frames["step"][i]), f"step-{int(frames['step'][i]):05d}.png"
        label = (
            f"{manifest['recipe']['scene']} {manifest['arguments']['variant']}, {manifest['arguments']['precision']}"
        )
        state = "STOPPED" if step in stopped else "converged"
        figure.text(0.01, 0.97, f"{label}, step {step} ({state}), {time[i - 1]:.3f} s", color="w", fontsize=10)
        if remark:
            figure.text(0.01, 0.94, "; ".join(remark), color="tab:orange", fontsize=10)
        figure.savefig(args.output / name)
        plt.close(figure)
        digest = hashlib.sha256((args.output / name).read_bytes()).hexdigest()
        images.append({"step": step, "converged": step not in stopped, "file": name, "sha256": digest})
    index = {
        "schema": "tactile-layer-render/1",
        "run": str(Path(args.run).resolve()),
        "source_sha": manifest["source_sha"],
        "status": summary["status"],
        "stopped_steps": stopped,
        "remarks": remark,
        "record_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(args.run).iterdir()) if p.is_file()
        },
        "view": list(args.view),
        "images": images,
        "gif": None if args.fps is None else write_gif(args.output, images, args.fps),
        "mp4": None if args.fps is None else write_mp4(args.output, images, args.fps),
        "purpose": "inspection only, never acceptance",
    }
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


if __name__ == "__main__":
    render(parse_arguments())
