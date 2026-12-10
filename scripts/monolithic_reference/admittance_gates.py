# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frozen gate limits of the admittance task runners (stage TT, TT-5).

The limits moved unchanged from the runners' constants into ``fixtures/admittance_gates_frozen_v1.json`` so that a
change to one asks the user (frozen-file guard) instead of passing as an ordinary code change. Window lengths, sample
counts and the comparison operators stay in each runner.
"""

import json
from pathlib import Path

GATES_PATH = Path(__file__).with_name("fixtures") / "admittance_gates_frozen_v1.json"


def limits(runner):
    """The frozen limits of ``runner`` (``gripper``, ``franka``, ``graspit`` or ``hand_bottle``)."""
    data = json.loads(GATES_PATH.read_text())
    if data.get("status") != "FROZEN":
        raise ValueError(f"{GATES_PATH}: status {data.get('status')!r}, expected FROZEN")
    if runner not in data:
        raise ValueError(f"{GATES_PATH} has no limits for {runner!r}")
    return data[runner]
