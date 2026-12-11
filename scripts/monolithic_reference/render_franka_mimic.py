# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Plot a recorded Franka mimic run (``run_franka_mimic``) from its JSON record; never reruns physics.

    python -m scripts.monolithic_reference.render_franka_mimic <record.json> [<record.json> ...] [--output <dir>]

Writes ``<stem>.png`` for each record into ``--output`` (default: ``media/`` next to the record) with two panels over
simulated time: the leader and follower finger positions, and the follower reaction, the finger contact force and the
leader drive force. The checkpoint replay (steps 400-600) is drawn over the trajectory when the record has it. A record
that stopped early is plotted up to its last sample; a record without samples or without its step ``dt`` is refused.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .run_franka_mimic import REPLAY_START


def load(path):
    """The record's samples as an array with named columns, its replay samples, its step dt and its verdict."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    columns = record.get("columns")
    samples = record.get("samples") or []
    if not columns or not samples:
        raise ValueError(f"{path}: no samples to plot (verdict {record.get('verdict')!r})")
    history = np.asarray(samples, dtype=float)
    if history.ndim != 2 or history.shape[1] != len(columns):
        raise ValueError(f"{path}: samples have shape {history.shape}, expected (n, {len(columns)})")
    replay = np.asarray(record.get("replay_samples") or [], dtype=float).reshape(-1, len(columns))
    dt = record.get("dt")
    if not isinstance(dt, (int, float)) or not dt > 0:
        raise ValueError(f"{path}: no positive step dt in the record (got {dt!r})")
    return {name: i for i, name in enumerate(columns)}, history, replay, float(dt), record.get("verdict")


def render(path, *, output=None):
    """Write the PNG for one record and return its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    column, history, replay, dt, verdict = load(path)
    output = Path(output) if output is not None else path.parent / "media"
    output.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(history)) * dt
    t_replay = (REPLAY_START + np.arange(len(replay))) * dt
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    top.plot(t, 1000 * history[:, column["leader_m"]], label="leader")
    top.plot(t, 1000 * history[:, column["follower_m"]], "--", label="follower")
    if len(replay):
        top.plot(t_replay, 1000 * replay[:, column["leader_m"]], ":", color="k", label="replay leader")
    top.set_ylabel("finger position [mm]")
    top.legend(loc="best")
    for name, label in (
        ("reaction_n", "follower reaction"),
        ("contact_n", "finger contact"),
        ("drive_n", "leader drive"),
    ):
        bottom.plot(t, history[:, column[name]], label=label)
    bottom.set_xlabel("time [s]")
    bottom.set_ylabel("force [N]")
    bottom.legend(loc="best")
    fig.suptitle(f"{path.stem}: {verdict}")
    fig.tight_layout()
    target = output / f"{path.stem}.png"
    fig.savefig(target, dpi=100)
    plt.close(fig)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    for record in args.records:
        print(render(record, output=args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
