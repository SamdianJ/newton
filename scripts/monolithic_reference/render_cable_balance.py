# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Plot the per-step residual balance of a recorded localized helix run; never reruns physics.

    python -m scripts.monolithic_reference.render_cable_balance <run_dir> [--output <dir>]

The run is a ``run_cable_benchmark localized_helix`` output: ``receipt.json`` and the ``balance.json`` whose
hash the receipt records. Writes ``balance.png`` into ``<run_dir>/media`` (or ``--output``): the position and
angle residual excess of every step (the block norm over ``max(gate, rounding floor)``, as
``run_cable_benchmark.balance_peaks`` judges it; above 1 is an excess) and the Newton iterations per step, with
the rotation, shortening and hold phases marked. The gates come from ``cable_recipes.json``, which must have the
hash the run recorded. The title gives the peaks ``balance_peaks`` finds in the plotted rows; a receipt that
records other peaks is refused, and a run that stopped early is titled with the steps it recorded.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .run_cable_benchmark import balance_peaks

RECIPES = Path(__file__).with_name("cable_recipes.json")


def load(run_dir):
    """The run's receipt, its balance rows and the recipe of its kind; a balance or recipe file whose hash
    differs from the receipt's is refused."""
    run_dir = Path(run_dir)
    receipt = json.loads((run_dir / "receipt.json").read_text())
    kind = receipt["arguments"]["kind"]
    if kind != "localized_helix":
        raise ValueError(f"{run_dir}: a {kind} run records no per-step balance")
    balance = run_dir / "balance.json"
    if hashlib.sha256(balance.read_bytes()).hexdigest() != receipt.get("balance_sha256"):
        raise ValueError(f"{balance}: hash differs from the receipt's balance_sha256")
    recorded = receipt["identity"]["inputs"].get(RECIPES.name)
    if hashlib.sha256(RECIPES.read_bytes()).hexdigest() != recorded:
        raise ValueError(f"{run_dir}: the run's {RECIPES.name} differs from {RECIPES}")
    rows = json.loads(balance.read_text())
    if [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"{balance}: steps must be 1, 2, ... in order")
    return receipt, rows, json.loads(RECIPES.read_text())[kind]


def excess(rows, gates):
    """Per block, the excess ratio of every step: value / max(gate, floor)."""
    return {
        name: np.array([row[name] / max(gates[f"raw_{name}_residual"], row[f"{name}_floor"]) for row in rows])
        for name in ("position", "theta")
    }


def total_steps(recipe):
    """The steps of a complete run of the recipe."""
    return (
        recipe.get("ramp_steps", 0)
        + recipe.get("rotation_steps", 0)
        + recipe.get("shortening_steps", 0)
        + recipe["hold_steps"]
    )


def title(receipt, rows, recipe):
    """The plot title: the run, its status and the peaks of the rows; refuses a receipt with other peaks."""
    peaks = balance_peaks(rows, recipe["gates"], len(rows))
    recorded = receipt.get("balance_peaks")
    if recorded is not None and recorded != {name: peaks[name] for name in recorded}:
        raise ValueError(f"the receipt's balance_peaks {recorded} differ from the rows' {peaks}")
    segments = receipt["arguments"].get("segments") or recipe["segments"][-1]
    precision = receipt.get("precision") or receipt["arguments"]["precision"]
    status = receipt.get("status", "")
    if len(rows) != total_steps(recipe):
        status = f"{status}, {len(rows)} of {total_steps(recipe)} steps"
    summary = ", ".join(f"{k} peak {v['ratio']:.3g} at {v['step']}" for k, v in peaks.items())
    return f"localized_helix {segments} segments {precision}  {status}\n{summary}"


def render(run_dir, output=None):
    """Write the run's balance plot; returns the written file names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    receipt, rows, recipe = load(run_dir)
    output = Path(output) if output is not None else Path(run_dir) / "media"
    output.mkdir(parents=True, exist_ok=True)
    steps = np.array([row["step"] for row in rows])
    ratios = excess(rows, recipe["gates"])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name, color in (("position", "tab:blue"), ("theta", "tab:orange")):
        top.semilogy(steps, np.maximum(ratios[name], 1e-12), color=color, linewidth=0.8, label=name)
    top.axhline(1.0, color="tab:red", linestyle="--", linewidth=1.0, label="excess")
    top.set_ylabel("residual / max(gate, floor)")
    top.legend(fontsize=8, loc="lower right")
    bottom.plot(steps, [row["iterations"] for row in rows], color="k", linewidth=0.6)
    bottom.set_ylabel("Newton iterations")
    bottom.set_xlabel("step")
    edges = recipe.get("ramp_steps", 0) + np.cumsum([recipe["rotation_steps"], recipe["shortening_steps"]])
    for ax in (top, bottom):
        for edge in edges:
            ax.axvline(edge + 0.5, color="0.5", linestyle=":", linewidth=1.0)
    top.set_title("rotation | shortening | hold", fontsize=9)
    fig.suptitle(title(receipt, rows, recipe), fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "balance.png", dpi=100)
    plt.close(fig)
    return ["balance.png"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name in render(args.run_dir, output=args.output):
        print((args.output or args.run_dir / "media") / name)


if __name__ == "__main__":
    main()
