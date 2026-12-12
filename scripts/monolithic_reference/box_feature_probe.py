# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare box face lifetimes in the CPU rigid-impact replay.

This intentionally changes the geometry seen by the contact law. The output
is diagnostic and cannot replace the unmodified solver's trajectory receipt.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import newton

from . import run_rigid_contact as scene


class BoxFaces:
    """Override only the local plane of already loaded, sharp box-box samples."""

    def __init__(self, batch, mode):
        contact = batch.contact
        if not batch.device.is_cpu or contact.box_smoothing or contact._alignment_policy != "guard":
            raise ValueError("This experiment requires CPU, sharp boxes and guard alignment")
        if mode not in ("raw", "step", "persistent", "finite"):
            raise ValueError(mode)
        self.mode = mode
        self.batch = batch
        self.original = batch._query
        # The candidate slot can change between two evaluations. Index both
        # buffers by the stable directed sample identity.
        self.history = np.zeros((contact.count, 3), dtype=contact.numpy_dtype)
        self.pending = np.zeros_like(self.history)

    def finish(self, *, rollback):
        """Only a published step can carry the chosen faces into the next one."""
        if not rollback and self.mode in ("persistent", "finite"):
            self.history, self.pending = self.pending, self.history
        self.pending.fill(0)

    def query(self, state, begin):
        self.original(state, begin)
        b = self.batch
        c = b.pool.candidates
        count = int(c.count.numpy()[0])
        if self.mode == "raw" or not count:
            return

        # CPU numpy views edit the scratch geometry before validation and
        # assembly. Preserve all native flags and the current relative motion.
        ids = c.identities.numpy()[:count]
        src = b.samples.sources.numpy()[:count]
        dst = b.samples.targets.numpy()[:count]
        types = b.contact.types.numpy()
        boxes = (src >= 0) & (types[src] == newton.GeoType.BOX) & (types[dst] == newton.GeoType.BOX)
        if np.any(b.samples.gaps.numpy()[:count][boxes] != 0):
            raise ValueError("The rigid replay requires zero box offsets")
        g = b.current
        gradient = g.gradient.numpy()[:count]
        distance = g.distance.numpy()[:count]
        if begin:
            # New contacts use the real SDF. Separation releases old history.
            active = boxes & (distance < 0)
            self.pending[ids[active]] = gradient[active]
            face = self.history[ids]
            locked = active & np.any(face != 0, axis=1)
        else:
            face = self.pending[ids]
            locked = boxes & np.any(face != 0, axis=1)
        if not locked.any():
            return
        half = b.contact.scales.numpy()[dst]
        y = g.y.numpy()[:count]
        if self.mode == "finite":
            # Leave the supporting plane when the projection leaves its
            # rectangle or the point crosses the middle of the box.
            locked &= np.all((face != 0) | (np.abs(y) <= half), axis=1)
            locked &= np.sum(y * face, axis=1) > 0
        if begin:
            self.pending[ids[locked]] = face[locked]
        n = face[locked]
        p = y[locked]
        gradient[locked] = n
        distance[locked] = np.sum(n * p - np.abs(n) * half[locked], axis=1)
        g.rounding.numpy()[:count][locked] = np.sum(np.abs(n * p), axis=1)
        g.hessian.numpy()[:count][locked] = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=("box-pair", "centered", "rigid-pile"))
    parser.add_argument("--mode", required=True, choices=("raw", "step", "persistent", "finite"))
    parser.add_argument("--precision", required=True, choices=("fp32", "fp64"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    identity = scene.run_identity(newton.__file__, scene.PRESET)
    model, solver = scene.build(args.case, "cpu", args.precision)
    state, control = solver.create_state(dt=scene.DT), solver.create_control()
    faces = BoxFaces(solver._contact._batch, args.mode)
    mass, inertia = model.body_mass.numpy().astype(float), model.body_inertia.numpy().astype(float)
    previous, initial = scene.measure(state._monolithic_coupled, mass, inertia)
    rows = []
    with patch.object(faces.batch, "_query", faces.query):
        for step in range(1, scene.STEPS + 1):
            solver.step(state, state, control, dt=scene.DT)
            stats = solver.last_stats
            faces.finish(rollback=stats.rolled_back)
            pos, row = scene.measure(state._monolithic_coupled, mass, inertia)
            motion = float(np.max(np.linalg.norm(pos - previous, axis=1)))
            row.update(
                step=step,
                status=stats.status.value,
                reason=stats.failure_reason,
                converged=stats.converged,
                rollback=stats.rolled_back,
                advanced=motion > 0,
                step_motion=motion,
                trials=stats.line_search_iterations,
                fallback=stats.predictor_fallbacks,
                accepted=stats.variational["accepted_count"],
                position=pos.tolist(),
            )
            rows.append(row)
            previous = pos
    result = {
        "scope": "diagnostic",
        "mode": args.mode,
        "setup": scene.setup(args.case, "cpu", args.precision),
        "identity": identity,
        "initial_energy": initial["energy"],
        "identity_end": scene.end_identity(newton.__file__, scene.PRESET),
        "converged": sum(r["converged"] for r in rows),
        "stopped": [r["step"] for r in rows if not r["converged"] and not r["rollback"]],
        "rollbacks": [r["step"] for r in rows if r["rollback"]],
        "max_depth_mm": 1000 * max(r["penetration"] for r in rows),
        "failures": scene.judge(rows, initial["energy"]),
        "rows": rows,
    }
    (args.output / "diagnostic.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print({k: result[k] for k in ("mode", "converged", "stopped", "rollbacks", "max_depth_mm", "failures")})
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
