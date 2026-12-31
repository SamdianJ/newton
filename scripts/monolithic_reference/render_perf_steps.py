# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Draw the step times of a paired timing run before and after a change; times nothing itself.

    python -m scripts.monolithic_reference.render_perf_steps <run_dir> --verdict <verdict.json> --output <file.png>

``run_dir`` is an output of ``perf_paired`` and ``verdict.json`` that of ``perf_acceptance`` for it. A panel for each
item of the verdict shows the time of every step on side A and side B, the median over the samples of the side, and
the ratio B / A that the verdict gives for the whole window. ``--items`` picks some of them.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def step_times(run_dir, item):
    """Per side the times [s] (samples, steps) of an item; samples of different length are refused."""
    sides = {"A": [], "B": []}
    for path in sorted((Path(run_dir) / "samples" / item).glob("*.json")):
        sample = json.loads(path.read_text())
        if sample["item"] != item:
            raise ValueError(f"{path}: a sample of {sample['item']}, not {item}")
        sides[sample["side"]].append(sample["measurement"]["step_seconds"])
    if not all(sides.values()) or len({len(times) for side in sides.values() for times in side}) != 1:
        raise ValueError(f"{run_dir}: {item} needs samples of both sides with the same number of steps")
    return {side: np.array(times) for side, times in sides.items()}


def render(run_dir, verdict, output, items=None):
    """Write the figure to ``output``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    verdict = json.loads(Path(verdict).read_text())
    items = list(items or verdict["items"])
    if unknown := [item for item in items if item not in verdict["items"]]:
        raise ValueError(f"the verdict has no item {', '.join(unknown)}")
    heads = {
        side: entry["head"][:9]
        for side, entry in json.loads((Path(run_dir) / "run.json").read_text())["checkouts"].items()
    }
    times = {item: step_times(run_dir, item) for item in items}
    fig, axes = plt.subplots(len(items), 1, figsize=(9, 2.8 * len(items)), squeeze=False)
    for ax, item in zip(axes[:, 0], items, strict=True):
        for side, color in (("A", "0.55"), ("B", "tab:blue")):
            middle = 1e3 * np.median(times[item][side], axis=0)
            label = f"{side} {heads[side]}, {len(times[item][side])} samples"
            ax.plot(np.arange(1, len(middle) + 1), middle, color=color, linewidth=0.8, label=label)
        ax.set_title(f"{item}: B / A = {verdict['items'][item]['mean_ratio']:.3f} over the window", fontsize=9)
        ax.set_ylabel("step [ms]", fontsize=8)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
    axes[-1, 0].set_xlabel("step", fontsize=8)
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--verdict", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--items", nargs="+")
    args = parser.parse_args(argv)
    render(args.run_dir, args.verdict, args.output, args.items)
    print(args.output)


if __name__ == "__main__":
    main()
