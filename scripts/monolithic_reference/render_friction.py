# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Render a recorded P9f friction E2E run (E1, E2 or E3) from its record; never reruns physics.

    python -m scripts.monolithic_reference.render_friction <run_dir> [--fps 25] [--output <dir>]

Writes into ``<run_dir>/media`` (or ``--output``), with simulated time sampled at ``fps``:

- E1: ``hitch.gif`` (the lace around the mandrel) and ``hitch.png`` (its last frame);
- E2: ``incline.gif`` (the groups on the incline, titled with tan theta and each group's mu) and ``downhill.png``
  (each group's downhill displacement with its analytic curve: g (sin - mu cos) t^2 / 2 when it slides, the
  regularized creep when it sticks);
- E3: ``motion.gif`` (the body with a marker that turns with it: top view for spin cases, side view otherwise) and
  ``rate.png`` (spin rate or downhill displacement with its analytic curve).

The analytic values come from the judge's formulas (``friction_criteria.e2_group_rate``, ``e3_rates``) for the run's
own recipe and method copies, so a partial run renders too.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import friction_criteria as fc


def load(run_dir):
    """The run's manifest and arrays, and its own recipe and method copies (the method's scene section); a copy
    whose hash differs from the manifest's is refused."""
    manifest, arrays = fc.load_run(run_dir)
    if manifest.get("scene") not in ("E1", "E2", "E3"):
        raise ValueError(f"{run_dir}: scene {manifest.get('scene')!r} is not E1, E2 or E3")
    root = Path(manifest["source_root"])
    copies = {}
    for kind in ("recipe", "method"):
        path, recorded = root / manifest[kind], manifest.get(f"{kind}_sha256")
        if recorded is None:
            raise ValueError(f"{run_dir}: the manifest has no {kind}_sha256")
        if recorded != fc._sha256(path):
            raise ValueError(f"{run_dir}: the {kind} {manifest[kind]} differs from the copy the run hashed")
        copies[kind] = json.loads(path.read_text())
    return manifest, arrays, copies["recipe"], copies["method"]["scenes"][manifest["scene"]]


def picks(t, fps):
    """Frame indices that sample the published times at ``fps`` of simulated time, the last one included."""
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    indices = list(range(0, len(t), max(1, round(1.0 / (fps * step)))))
    if indices[-1] != len(t) - 1:
        indices.append(len(t) - 1)
    return indices


def rotation(q):
    """Rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def box_corners(center, matrix, half):
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
    return center + (signs * np.asarray(half)) @ matrix.T


EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def _animate(fig, draw, frames, path, fps):
    from matplotlib.animation import FuncAnimation, PillowWriter

    FuncAnimation(fig, draw, frames=frames).save(path, writer=PillowWriter(fps=fps))


def _limits(ax, points, margin):
    lower, upper = points.min(axis=0) - margin, points.max(axis=0) + margin
    centre, half = (lower + upper) / 2, float(np.max(upper - lower)) / 2
    for axis, c in zip("xyz", centre, strict=True):
        getattr(ax, f"set_{axis}lim")(c - half, c + half)


def render_e1(manifest, arrays, recipe, output, fps, plt):
    from .cable_hitch_fixture import CORE_RADIUS, HALF_LENGTH  # noqa: PLC0415

    t, q = arrays["t"], arrays["positions"]
    frames = picks(t, fps)
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    angle, height = np.meshgrid(np.linspace(0, 2 * np.pi, 40), [-HALF_LENGTH, HALF_LENGTH])
    span = np.concatenate([q[frames].reshape(-1, 3), [[CORE_RADIUS, CORE_RADIUS, HALF_LENGTH]]])

    def draw(k):
        ax.cla()
        ax.plot_surface(CORE_RADIUS * np.cos(angle), CORE_RADIUS * np.sin(angle), height, color="0.6", alpha=0.35)
        ax.plot(*q[k].T, color="tab:red", linewidth=2.0)
        _limits(ax, span, 0.005)
        ax.set_title(f"E1 {manifest['case']}  t = {t[k]:.2f} s")

    _animate(fig, draw, frames, output / "hitch.gif", fps)
    draw(len(t) - 1)
    fig.savefig(output / "hitch.png", dpi=100)
    plt.close(fig)
    return ["hitch.gif", "hitch.png"]


def render_e2(manifest, arrays, recipe, method, output, fps, plt):
    t, body_q, particles = arrays["t"], arrays["body_q"], arrays["particle_q"]
    theta = np.radians(recipe["incline"]["angle_deg"])
    by_name = {group["name"]: group for group in recipe["groups"]}
    names = recipe["cases"][manifest["case"]]["groups"]
    drawing = manifest["drawing"]
    incline = drawing["incline"]
    top = box_corners(
        np.asarray(incline["transform"][:3]), rotation(incline["transform"][3:]), incline["half_extents"]
    )[1::2]
    frames = picks(t, fps)
    title = f"E2 {manifest['case']}  tan theta = {np.tan(theta):.3f}; " + ", ".join(
        f"{name} {by_name[name]['mu']}" for name in names
    )
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")

    def draw(k):
        ax.cla()
        ax.plot_trisurf(top[:, 0], top[:, 1], top[:, 2], color="0.7", alpha=0.4)
        for box in drawing["boxes"]:
            pose = body_q[k, box["body"]]
            matrix = rotation(pose[3:]) @ rotation(box["transform"][3:])
            centre = pose[:3] + rotation(pose[3:]) @ np.asarray(box["transform"][:3])
            corners = box_corners(centre, matrix, box["half_extents"])
            for a, b in EDGES:
                ax.plot(*corners[[a, b]].T, color="tab:blue", linewidth=0.8)
        if particles.shape[1]:
            ax.scatter(*particles[k].T, s=2, color="tab:green")
        _limits(ax, top, 0.02)
        ax.set_title(f"{title}\nt = {t[k]:.2f} s", fontsize=7)

    _animate(fig, draw, frames, output / "incline.gif", fps)
    plt.close(fig)
    # The judge compares rates inside the fit window: the analytic curve starts there, from the measured position and
    # speed (from t = 0 for a record shorter than the window), so the start transient does not offset it.
    start = recipe["fit_window_s"][0]
    first = int(np.searchsorted(t, start - fc.TIME_TOL)) if t[-1] > start else 0
    tail = t[first:] - t[first]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for column, name in enumerate(names):
        x = arrays["downhill_m"][:, column]
        (line,) = ax.plot(t, 1000 * x, label=f"{name} (mu {by_name[name]['mu']})")
        expect, rate = fc.e2_group_rate(by_name[name], recipe, method)
        speed = float(np.gradient(x, t)[first]) if first else 0.0
        analytic = x[first] + (speed * tail + 0.5 * rate * tail * tail if expect == "slide" else rate * tail)
        ax.plot(t[first:], 1000 * analytic, "--", color=line.get_color(), linewidth=0.8)
    ax.set(
        xlabel="t [s]",
        ylabel="downhill [mm]",
        title=f"E2 {manifest['case']}: measured (solid), analytic from t = {t[first]:.2f} s (dashed)",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "downhill.png", dpi=100)
    plt.close(fig)
    return ["incline.gif", "downhill.png"]


def render_e3(manifest, arrays, recipe, method, output, fps, plt):
    case = manifest["case"]
    spec, t = recipe["cases"][case], arrays["t"]
    body = recipe["bodies"][spec["body"]]
    radius, kind = body["radius_m"], spec["kind"]
    rates = fc.e3_rates(recipe, method, case)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if kind == "spin":
        ax.plot(t, arrays["spin_rate"], label="measured")
        if rates["torque"] > 0:
            rate = rates["torque"] / rates["inertia"]
            ax.plot(t, np.maximum(spec["omega0_rad_per_s"] - rate * t, 0.0), "--", label="analytic")
        ax.set(ylabel="spin rate [rad/s]")
    else:
        ax.plot(t, 1000 * arrays["downhill_m"], label="measured")
        if rates["acceleration"] is not None:
            speed, acceleration = spec.get("speed0_m_per_s", 0.0), rates["acceleration"]
            # A rolling sphere stops at v = 0 rather than rolling back.
            stop = -speed / acceleration if acceleration < 0 else np.inf
            ts = np.minimum(t, stop)
            ax.plot(t, 1000 * (speed * ts + 0.5 * acceleration * ts * ts), "--", label="analytic")
        elif rates["creep_speed"] is not None:
            ax.plot(t, 1000 * rates["creep_speed"] * t, "--", label="analytic creep")
        ax.set(ylabel="downhill [mm]")
    ax.set(xlabel="t [s]", title=f"E3 {case}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "rate.png", dpi=100)
    plt.close(fig)
    poses = arrays["body_q"]
    frames = picks(t, fps)
    circle = np.linspace(0, 2 * np.pi, 60)
    fig, ax = plt.subplots(figsize=(5, 5))

    def draw(k):
        ax.cla()
        matrix = rotation(poses[k, 3:])
        if kind == "spin":  # top view: the body's local x axis turns about the normal
            centre, marker = poses[k, :2], matrix[:2, 0]
        else:  # side view in (downhill, normal): the body's local x axis turns as it rolls
            centre = np.array([arrays["downhill_m"][k], 0.0])
            marker = np.array([matrix[0, 0], matrix[2, 0]])
        ax.plot(centre[0] + radius * np.cos(circle), centre[1] + radius * np.sin(circle), color="tab:blue")
        ax.plot(*np.stack([centre, centre + radius * marker]).T, color="tab:red", linewidth=2)
        reach = radius * 1.5 + (0.0 if kind == "spin" else float(np.max(np.abs(arrays["downhill_m"]))))
        ax.set_xlim(-radius * 1.5, reach)
        ax.set_ylim(-reach / 2 - radius, reach / 2 + radius)
        ax.set_aspect("equal")
        ax.set_title(f"E3 {case}  t = {t[k]:.2f} s")

    _animate(fig, draw, frames, output / "motion.gif", fps)
    plt.close(fig)
    return ["motion.gif", "rate.png"]


def render(run_dir, *, fps=25, output=None):
    """Write the run's media; return their names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    manifest, arrays, recipe, method = load(run_dir)
    output = Path(output) if output else run_dir / "media"
    output.mkdir(parents=True, exist_ok=True)
    scene = manifest["scene"]
    if scene == "E1":
        return render_e1(manifest, arrays, recipe, output, fps, plt)
    if scene == "E2":
        return render_e2(manifest, arrays, recipe, method, output, fps, plt)
    return render_e3(manifest, arrays, recipe, method, output, fps, plt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    print(render(args.run, fps=args.fps, output=args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
