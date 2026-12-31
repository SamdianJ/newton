# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Draw a cloth calibration from its result; never runs the solver.

    python -m scripts.monolithic_reference.render_cloth_calibration <run_dir> [--output <dir>]

``run_dir`` is the output of ``cloth_calibration`` (``calibration.json``) or of the closed loop
``run_cloth_calibration`` (``rows.json``). Writes into ``--output`` (``<run_dir>/media`` by default):

- ``search.png``: every fitted parameter over the iterations, a line for each start, with the value found and its
  standard error, and for a closed loop the value of the recipe;
- ``fit.png``: the readings of every test with their errors, and what the material found gives for them.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .cloth_calibration import PARAMETERS

UNITS = {
    "membrane": "N/m",
    "bending": "N m",
    "membrane_damping": "s",
    "bending_damping": "s",
    "air_drag": "kg/m$^3$",
}
KINDS = {
    "cantilever": ("", "tip [mm]"),
    "release": ("time [s]", "tip [mm]"),
    "tension": ("strain [%]", "force [N]"),
    "drape": ("", "drape coefficient"),
}
#: The two parts of a tip reading.
PARTS = ("reach", "drop")


def load(run_dir):
    """The problem, the result and whether it is a closed loop, whose problem holds the material of the recipe."""
    run_dir = Path(run_dir)
    if (closed := run_dir / "rows.json").exists():
        rows = json.loads(closed.read_text())
        problem, result = rows["problem"], rows["result"]
    else:
        result = json.loads((run_dir / "calibration.json").read_text())
        problem = result.get("problem")
    if not problem or not result or "per_start" not in result:
        raise ValueError(f"{run_dir}: the run has no result to draw")
    found = result["tests"].values()
    if "path" not in result["per_start"][0] or not all("model" in test or "coefficient" in test for test in found):
        raise ValueError(f"{run_dir}: the result holds no path of the search or no readings of the material found")
    return problem, result, closed.exists()


def series(test, found):
    """What to draw of a test: per line its label, abscissas, readings, their error and those of the material found."""
    kind, sigma = test["kind"], test.get("sigma_N", test.get("sigma_m"))
    if kind == "drape":
        return [("drape", [0.0], [test.get("coefficient")], None, [found["coefficient"]])]
    model = np.array(found["model"], dtype=float)
    if kind == "tension":
        return [("force", 100 * np.array(test["strains"]), np.array(test["force_N"], dtype=float), sigma, model)]
    read, model = 1e3 * np.array(test["tip_m"], dtype=float).reshape(-1, 2), 1e3 * model.reshape(-1, 2)
    if kind == "release":
        return [(n, np.array(test["times_s"]), read[:, i], 1e3 * sigma, model[:, i]) for i, n in enumerate(PARTS)]
    return [(n, [float(i)], read[:, i], 1e3 * sigma, model[:, i]) for i, n in enumerate(PARTS)]


def draw_search(problem, result, closed, plt):
    """A panel for each parameter: the value over the iterations from every start."""
    names = list(result["parameters"])
    columns = min(3, len(names))
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False)
    for i, (ax, name) in enumerate(zip(axes.flat, names, strict=False)):
        found = result["parameters"][name]
        for k, start in enumerate(result["per_start"]):
            path = [point[i] for point in start["path"]]
            ax.plot(range(len(path)), path, "o-", markersize=3, linewidth=1, label=f"start {k + 1}")
        low, high = (found["value"] * np.exp(sign * found["standard_error"]) for sign in (-1, 1))
        ax.axhspan(low, high, color="0.85", zorder=0, label="found, one standard error")
        if closed:
            key, index = PARAMETERS[name]
            truth = problem["material"][key]
            ax.axhline(truth if index is None else truth[index], color="k", linestyle="--", linewidth=1, label="recipe")
        ax.set_yscale("log")
        error = 100 * (np.exp(found["standard_error"]) - 1)
        ax.set_title(f"{name}: {found['value']:.4g} {UNITS[name.split('.')[0]]} $\\pm$ {error:.2g} %", fontsize=9)
        ax.set_xlabel("iteration", fontsize=8)
        ax.tick_params(labelsize=7, which="both")
    for ax in axes.flat[len(names) :]:
        ax.set_axis_off()
    axes.flat[0].legend(fontsize=6)
    fig.tight_layout()
    return fig


def draw_fit(problem, result, plt):
    """A panel for each test: its readings and those of the material found."""
    entries = [(t.get("name", str(i)), t) for i, t in enumerate(problem["tests"])]
    columns = min(3, len(entries))
    rows = -(-len(entries) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False)
    for ax, (name, test) in zip(axes.flat, entries, strict=False):
        found = result["tests"][name]
        lines = series(test, found)
        for k, (label, x, read, sigma, model) in enumerate(lines):
            color = f"C{k}"
            if read[0] is not None:
                ax.errorbar(
                    x, read, yerr=sigma, fmt="o", markersize=3, color=color, linewidth=1, label=f"{label}, read"
                )
            style = "-" if len(x) > 3 else ""
            ax.plot(x, model, style, marker="" if style else "x", markersize=8, color=color, label=f"{label}, model")
        across, up = KINDS[test["kind"]]
        ax.set_ylabel(up, fontsize=8)
        ax.set_xlabel(across, fontsize=8)
        if len(lines[0][1]) == 1:
            ax.set_xlim(-0.8, len(lines) - 0.2)
            ax.set_xticks([x[0] for _, x, *_ in lines], [label for label, *_ in lines])
        if test["kind"] == "drape":
            ax.set_ylim(0, 1)
        title = f"{name}: {test['kind']}, {test['angle_deg']:g} deg"
        if "rms_in_reading_errors" in found:
            title += f"\nmisfit {found['rms_in_reading_errors']:.2g} reading errors"
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
    for ax in axes.flat[len(entries) :]:
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def render(run_dir, output=None):
    """Write the figures; returns the written file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    problem, result, closed = load(run_dir)
    output = Path(run_dir) / "media" if output is None else Path(output)
    figures = {"search.png": draw_search(problem, result, closed, plt), "fit.png": draw_fit(problem, result, plt)}
    output.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(output / name, dpi=130)
        plt.close(fig)
    return list(figures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    for name in render(args.run_dir, args.output):
        print(name)


if __name__ == "__main__":
    main()
