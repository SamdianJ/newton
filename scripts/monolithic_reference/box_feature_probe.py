# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare box face lifetimes in the CPU rigid-impact replay.

This intentionally changes the geometry seen by the contact law. The output
is diagnostic and cannot replace the unmodified solver's trajectory receipt.
The smooth control uses all six target planes. Strict also keeps the original
sharp geometry wherever the original alignment check would reject a sample.
"""

import argparse
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.geometry import GeoType
from newton._src.solvers.monolithic.contact_batch import _ContactBatch
from newton._src.solvers.monolithic.contact_smoothing import box_field

from . import run_rigid_contact as scene

_MODES = ("raw", "step", "persistent", "finite", "smooth", "strict")


@wp.kernel(enable_backward=False)
def _edge_field(
    g: Any,
    samples: Any,
    types: wp.array[int],
    scales: wp.array[Any],
    width: Any,
    strict: bool,
    rejected: wp.array[int],
):
    i = wp.tid()
    src, dst = samples.sources[i], samples.targets[i]
    if src < 0 or types[src] != GeoType.BOX or types[dst] != GeoType.BOX:
        return
    # Preserve the sharp guard's decision at the same sample before replacing its geometry.
    if g.distance[i] < type(width)(0.0) and wp.dot(g.soft_normal[i], g.gradient[i]) > type(width)(0.0):
        rejected[i] = 1
        if strict:
            return
    y = g.y[i]
    d, n, h = box_field(scales[dst], y, width)
    g.distance[i] = d
    g.gradient[i] = n
    g.hessian[i] = h
    g.rounding[i] = wp.abs(y[0] * n[0]) + wp.abs(y[1] * n[1]) + wp.abs(y[2] * n[2])


class BoxFaces:
    """Compare sharp, frozen and smooth geometry on box-box samples only."""

    def __init__(self, batch, mode, *, width=None):
        contact = batch.contact
        if not batch.device.is_cpu or contact.box_smoothing or contact._alignment_policy != "guard":
            raise ValueError("This experiment requires CPU, sharp boxes and guard alignment")
        if mode not in _MODES:
            raise ValueError(mode)
        self.width = None
        self.sharp_keys = set()
        if mode in ("smooth", "strict"):
            self.width = contact.numpy_dtype(25e-6 if width is None else width)
            if not np.isfinite(self.width) or self.width <= 0:
                raise ValueError("Box field width must be finite and positive")
            self.rejected = wp.zeros(batch.batch_capacity, dtype=int, device=batch.device)
        elif width is not None:
            raise ValueError("Width applies only to the smooth and strict controls")
        # Lower box top triangle, directed at the upper box in the rigid-pile fixture.
        self.edge_key = contact.actor_samples.keys.index((1, 2, 11, 1))
        self.sharp_edge = None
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
        self.sharp_keys.clear()
        self.sharp_edge = None

    def query(self, state, begin):
        self.original(state, begin)
        b = self.batch
        c = b.pool.candidates
        count = int(c.count.numpy()[0])
        ids = c.identities.numpy()[:count]
        # Read before any override. Other chunks may not contain this sample.
        slots = np.flatnonzero(ids == self.edge_key)
        if slots.size:
            i = slots.item()
            g = b.current
            y = g.y.numpy()[i]
            n = g.gradient.numpy()[i]
            d = np.abs(y) - b.contact.scales.numpy()[b.samples.targets.numpy()[i]]
            self.sharp_edge = {
                "gradient": n.tolist(),
                "gap": float(g.distance.numpy()[i]),
                "dot": float(g.soft_normal.numpy()[i] @ n),
                "side_minus_bottom": float(d[1] - d[2]),
            }
        if self.mode == "raw" or not count:
            return

        # CPU numpy views edit the scratch geometry before validation and
        # assembly. Preserve all native flags and the current relative motion.
        src = b.samples.sources.numpy()[:count]
        dst = b.samples.targets.numpy()[:count]
        types = b.contact.types.numpy()
        boxes = (src >= 0) & (types[src] == newton.GeoType.BOX) & (types[dst] == newton.GeoType.BOX)
        if np.any(b.samples.gaps.numpy()[:count][boxes] != 0):
            raise ValueError("The rigid replay requires zero box offsets")
        if self.width is not None:
            self.rejected.zero_()
            wp.launch(
                _edge_field,
                count,
                [
                    b.current,
                    b.samples,
                    b.contact.types,
                    b.contact.scales,
                    b.dtype(self.width),
                    self.mode == "strict",
                    self.rejected,
                ],
                device=b.device,
            )
            self.sharp_keys.update(ids[self.rejected.numpy()[:count] != 0].tolist())
            return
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
    parser.add_argument("--mode", required=True, choices=_MODES)
    parser.add_argument("--width", type=float, help="Six-plane field width [m] for smooth and strict (default 25e-6)")
    parser.add_argument("--precision", required=True, choices=("fp32", "fp64"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    identity = scene.run_identity(newton.__file__, scene.PRESET)
    model, solver = scene.build(args.case, "cpu", args.precision)
    state, control = solver.create_state(dt=scene.DT), solver.create_control()
    faces = BoxFaces(solver._contact._batch, args.mode, width=args.width)
    # An independent full batch checks the actual state, including the last
    # publication. Trial flags alone cannot tell which geometry was published.
    sharp = _ContactBatch(solver._contact, batch_capacity=solver._contact.count, capacity=None)
    args.output.mkdir(parents=True)
    mass, inertia = model.body_mass.numpy().astype(float), model.body_inertia.numpy().astype(float)
    previous, initial = scene.measure(state._monolithic_coupled, mass, inertia)
    rows = []
    gravity_z = float(model.gravity.numpy().reshape(-1, 3)[0, 2])
    problem = solver._problem
    evaluate_trial = problem.evaluate_trial

    def trace_trial(dt):
        # Domain rejections omit the direction and step length from the solver log.
        direction = solver._variational["linear_direction_attempts"][-1]
        log_start = len(solver._variational["trials"])
        faces.sharp_edge = None
        result = evaluate_trial(dt)
        trace.append(
            {
                "log_start": log_start,
                "iteration": direction["iteration"],
                "retry": direction["retry"],
                "alpha": float(problem.alpha.numpy()[0]),
                "sharp_edge": faces.sharp_edge,
            }
        )
        return result

    with patch.object(faces.batch, "_query", faces.query), patch.object(problem, "evaluate_trial", trace_trial):
        for step in range(1, scene.STEPS + 1):
            trace = []
            vz = float(state._monolithic_coupled.rigid_v_com.numpy()[1, 2])
            solver.step(state, state, control, dt=scene.DT)
            stats = solver.last_stats
            # A failed path check may have no decision. Never shift the next trial onto it.
            decisions = stats.variational["trials"]
            end = len(decisions)
            for event in reversed(trace):
                start = event.pop("log_start")
                decision = decisions[start] if start < end else {"accepted": None}
                end = start
                for field in ("accepted", "domain_failure", "energy_predicate", "ResNorm"):
                    if field in decision:
                        event[field] = decision[field]
            keys = sorted(faces.sharp_keys) if faces.width is not None else None
            faces.finish(rollback=stats.rolled_back)
            k = solver._kinematics
            k.evaluate(k.gather_q(state), roots=k.state_roots(state))
            h = state._monolithic_coupled
            sharp.begin_step(
                state.particle_q, k.poses, k.com, k.jt, k.jw, rigid_com=h.rigid_com, rigid_rotation=h.rigid_rotation
            )
            pos, row = scene.measure(state._monolithic_coupled, mass, inertia)
            motion = float(np.max(np.linalg.norm(pos - previous, axis=1)))
            # Upper box vertical momentum balance [N s]. A rollback retains old forces.
            imbalance = None
            if not stats.rolled_back and h.force_valid.numpy()[0]:
                dv = float(h.rigid_v_com.numpy()[1, 2]) - vz
                imbalance = mass[1] * (dv - scene.DT * gravity_z) - scene.DT * float(h.contact_body_force.numpy()[1, 2])
            row.update(
                step=step,
                trial_trace=trace,
                upper_z_impulse_error=imbalance,
                sharp_query_keys=keys,
                sharp_state_flags=sharp.start_flags.numpy().tolist(),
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
        "edge_key": faces.edge_key,
        "mode": args.mode,
        "width": float(faces.width) if faces.width is not None else None,
        "invalid_states": [r["step"] for r in rows if r["sharp_state_flags"][0]],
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
    if result["invalid_states"]:
        result["failures"].append("sharp state geometry")
    (args.output / "diagnostic.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print({k: result[k] for k in ("mode", "converged", "stopped", "rollbacks", "max_depth_mm", "failures")})
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
