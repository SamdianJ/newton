# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one P9f E3 case (torsional and rolling friction of a rigid body on a static plane) and record every step.

    python -m scripts.monolithic_reference.friction_spin_roll \\
        --recipe scripts/monolithic_reference/fixtures/friction_e3_spin_roll_v2.json \\
        --method scripts/monolithic_reference/fixtures/friction_method_frozen_v1.json \\
        --case spin_sphere --output <new directory>

A sphere or a flat convex disc of the recipe's mass and inertia (shape density zero) starts on a static box whose
top face is the plane (tilted about y by the case's incline): spin cases turn about the plane normal at ``omega0``,
roll cases roll without slip at ``speed0``, incline cases start at rest. Every shape takes the case's ``mu``,
``mu_torsional`` and ``mu_rolling`` (``contact_friction`` source "model", so the pair has them); the angular
velocity scale and the translational velocity scale come from the method's E3 section. A rollback ends the run (the
method retries none). Each published time records ``spin_rate`` (the angular velocity along the normal) or
``downhill_m`` (the centre's displacement down the slope), and ``clearance_m`` (the lowest body point above the
plane). The recipe's settle (version 2) precedes the record: every settle step must converge with a finite state,
and its status, iterations and clearance are kept as ``settle_*`` arrays (the judge counts their penetration; a
failed settle keeps its rows so far). Diagnostics per published step: the angular friction pair's step-start load N
and coherence κ (the pair carries N·κ) and its torque on [body a, body b] at the step's last evaluation, absent when
the case builds no angular term (e.g. the negative controls); the summary names the pairs and their coefficients.
Every published time also records the body's pose ``body_q`` for rendering. ``friction_criteria`` judges the record
offline.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf

import newton
from scripts.monolithic_reference.cable_hitch import (
    ENVIRONMENT_PREFIXES,
    SOURCE,
    STATUS_CODE,
    _device_identity,
    _digests,
    _git,
)
from scripts.monolithic_reference.cloth_contact_run import _memory, publication, write_json

GROUND_HALF_EXTENTS = (1.0, 1.0, 0.05)  # [m] static box whose top face is the plane
# Texture SDF of the disc (a CONVEX_MESH target needs one, so disc cases run on CUDA only): the P9d hull settings.
DISC_SDF = {
    "max_resolution": 128,
    "margin": 0.02,
    "narrow_band_range": (-0.05, 0.05),
    "texture_format": "float32",
    "sign_method": "winding",
}


def load_recipe(path):
    recipe = json.loads(Path(path).read_text())
    if recipe.get("scene") != "E3":
        raise ValueError(f"{path}: not an E3 recipe")
    return recipe


def load_method(path):
    method = json.loads(Path(path).read_text())
    if "E3" not in method.get("scenes", {}):
        raise ValueError(f"{path}: no E3 method section")
    return method["scenes"]["E3"]


def _frames(angle_deg):
    """Plane normal, downhill direction and the plane's rotation (about y)."""
    theta = np.radians(angle_deg)
    normal = np.array([np.sin(theta), 0.0, np.cos(theta)])
    downhill = np.array([np.cos(theta), 0.0, -np.sin(theta)])
    return normal, downhill, wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(theta))


class SettleFailure(RuntimeError):
    """A settle step that did not converge or left a nonfinite state; ``records`` keeps the settle rows so far."""

    def __init__(self, message, records):
        super().__init__(message)
        self.records = records


class SpinRollScene:
    """Build the E3 model and solver of one case and set its initial motion."""

    def __init__(self, recipe, method, case, *, device, precision="fp32", use_cuda_graph=False):
        spec = recipe["cases"][case]
        body = recipe["bodies"][spec["body"]]
        self.recipe, self.spec, self.body = recipe, spec, body
        self.dt = float(recipe["dt_s"])
        self.normal, self.downhill, rotation = _frames(spec.get("incline_deg", 0.0))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -recipe["gravity_m_per_s2"]))
        cfg = builder.ShapeConfig(
            density=0.0, mu=spec["mu"], mu_torsional=spec["mu_torsional_m"], mu_rolling=spec["mu_rolling_m"]
        )
        hx, hy, hz = GROUND_HALF_EXTENTS
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0), rotation), hx=hx, hy=hy, hz=hz, cfg=cfg)
        self.surface = hz
        radius = body["radius_m"]
        if body["shape"] == "sphere":
            self.lowest = radius
            self.vertices = None
        elif body["shape"] == "convex_disc":
            if not wp.get_device(device).is_cuda:
                raise ValueError(f"E3 case {case!r}: the disc is a CONVEX_MESH contact target, which needs CUDA")
            self.lowest = body["half_height_m"]
            mesh = newton.Mesh.create_cylinder(
                radius, body["half_height_m"], up_axis=newton.Axis.Z, segments=body["segments"]
            )
            mesh.build_sdf(device=device, **DISC_SDF)
            self.vertices = np.asarray(mesh.vertices, dtype=np.float64)
        else:
            raise ValueError(f"E3 body shape {body['shape']!r} is neither sphere nor convex_disc")
        center = self.normal * (hz + self.lowest)
        spin, roll = body["spin_inertia_kg_m2"], body["roll_inertia_kg_m2"]
        link = builder.add_link(
            xform=wp.transform(wp.vec3(*center), rotation),
            mass=body["mass_kg"],
            inertia=wp.diag(wp.vec3(roll, roll, spin)),
            label=spec["body"],
        )
        if self.vertices is None:
            builder.add_shape_sphere(link, radius=radius, cfg=cfg, label=spec["body"])
        else:
            builder.add_shape_convex_hull(link, mesh=mesh, cfg=cfg, label=spec["body"])
        builder.add_articulation([builder.add_joint_free(link)])
        self.model = builder.finalize(device=device)
        self.solver = SolverMonolithic(
            self.model,
            contact_stiffness=recipe["contact_stiffness"],
            friction_velocity_scale=method["friction_velocity_scale"],
            angular_friction_velocity_scale=method["angular_friction_velocity_scale"],
            contact_friction={"source": "model"},
            precision=SolverMonolithic.Precision.FP32 if precision == "fp32" else SolverMonolithic.Precision.FP64,
            pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
            use_cuda_graph=use_cuda_graph,
            publish_policy=method["publish_policy"],
            smooth_sdf=None if self.vertices is None else build_smooth_sdf(self.model),
            **(
                {}
                if method.get("newton_max_iterations") is None
                else {"newton_max_iterations": method["newton_max_iterations"]}
            ),
        )
        self.state = self.solver.create_state(dt=self.dt)
        self.control = self.solver.create_control()
        self.start = self.state.joint_q.numpy()[:3].astype(np.float64).copy()
        self._settle(case, round(recipe.get("settle_s", 0.0) / self.dt))
        qd = self.state.joint_qd.numpy()
        qd[:] = 0.0
        if spec["kind"] == "spin":
            qd[3:6] = spec["omega0_rad_per_s"] * self.normal
        elif spec["kind"] == "roll":
            # Rolling without slip: the contact point v + omega x (-r n) is at rest.
            velocity = spec["speed0_m_per_s"] * self.downhill
            qd[0:3] = velocity
            qd[3:6] = np.cross(self.normal, velocity) / radius
        self.state.joint_qd.assign(qd)
        self.solver.reset_state(self.state, dt=self.dt)
        self.start = self.state.joint_q.numpy()[:3].astype(np.float64).copy()

    def _settle(self, case, steps):
        """The body starts at zero clearance, inside the penalty smoothing band; the recipe's settle time lets it come
        to rest on the plane before the recorded motion starts (no settle in recipe version 1). Every settle step
        must converge; its status, iterations and clearance are kept in ``settle``."""
        rows = {"settle_status": [], "settle_newton_iterations": [], "settle_clearance_m": []}
        generation = 0

        def kept():
            return {name: np.asarray(values) for name, values in rows.items()}

        for index in range(steps):
            self.solver.step(self.state, self.state, self.control, dt=self.dt)
            stats = self.solver.last_stats
            label = publication(stats, self.solver.get_contact_forces(self.state), previous_generation=generation)
            if label != "CONVERGED":
                raise SettleFailure(
                    f"E3 case {case!r}: settle step {index} is {label} ({stats.status.value}); the recorded motion "
                    "must start from a converged rest",
                    kept(),
                )
            generation = stats.step_generation
            clearance = self.sample()[2]
            if not np.isfinite(clearance):
                raise SettleFailure(f"E3 case {case!r}: settle step {index} left a nonfinite state", kept())
            rows["settle_status"].append(STATUS_CODE[label])
            rows["settle_newton_iterations"].append(stats.nonlinear_iterations)
            rows["settle_clearance_m"].append(clearance)
        self.settle = kept()
        self.settle_generation = generation

    def pose(self):
        """The body's pose [position 3, quaternion xyzw 4] for rendering."""
        return self.state.joint_q.numpy().astype(np.float64)[:7].copy()

    def sample(self):
        """(spin rate along the normal [rad/s], downhill displacement [m], clearance above the plane [m])."""
        q = self.state.joint_q.numpy().astype(np.float64)
        qd = self.state.joint_qd.numpy().astype(np.float64)
        center = q[:3]
        if self.vertices is None:
            lowest = float(self.normal @ center) - self.body["radius_m"]
        else:
            x, y, z, w = q[3:7]
            rotation = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            lowest = float(np.min((self.vertices @ rotation.T + center) @ self.normal))
        return float(qd[3:6] @ self.normal), float((center - self.start) @ self.downhill), lowest - self.surface


class _Stop(Exception):
    """End the rollout with a recorded reason (the record stays, marked FAILED)."""


def rollout(recipe, method, case, *, device, precision, use_cuda_graph, max_time=None):
    """Advance the case to its end (or ``max_time``); return the per-step arrays and the run summary."""
    scene = SpinRollScene(recipe, method, case, device=device, precision=precision, use_cuda_graph=use_cuda_graph)
    solver, state, control = scene.solver, scene.state, scene.control
    end = recipe["cases"][case]["end_s"]
    stop_time = end if max_time is None else min(end, max_time)
    spin, downhill, clearance = scene.sample()
    rows = {"t": [0.0], "spin_rate": [spin], "downhill_m": [downhill], "clearance_m": [clearance]}
    rows["body_q"] = [scene.pose()]
    steps = {k: [] for k in ("h", "status", "newton_iterations", "linear_iterations", "line_search_iterations")}
    steps.update(regularization_retries=[], predictor_fallbacks=[])
    angular = getattr(solver, "_angular", None)
    if angular is None:
        pairs = None
    else:
        pairs = {"shapes": angular.pair_shapes.numpy().tolist(), "mu": angular.pair_mu.numpy().tolist()}
        steps.update(angular_load=[], angular_coherence=[], angular_torque=[])
    labels, stopped, rollbacks, error = Counter(), [], [], None
    generation, h = getattr(scene, "settle_generation", 0), scene.dt
    try:
        while rows["t"][-1] < stop_time - 1e-10:
            h = min(scene.dt, stop_time - rows["t"][-1])
            t = rows["t"][-1] + h
            solver.step(state, state, control, dt=h)
            stats = solver.last_stats
            if stats.rolled_back:
                rollbacks.append({"t": rows["t"][-1], "h": h, "reason": stats.status.value})
                raise _Stop(f"rolled back at {t:.6f} s for {stats.status.value}; the method retries no rollback")
            contact = solver.get_contact_forces(state)
            label = publication(stats, contact, previous_generation=generation)
            if label == "HARD_FAILURE":
                raise _Stop(f"invalid publication at {t:.6f} s: {stats.status.value}")
            generation = stats.step_generation
            labels[label] += 1
            if label == "STOPPED_ACCEPTED":
                stopped.append({"index": len(rows["t"]) - 1, "t": t, "reason": stats.status.value})
            spin, downhill, clearance = scene.sample()
            if not all(np.isfinite(v) for v in (spin, downhill, clearance)):
                raise _Stop(f"nonfinite state at {t:.6f} s")
            for key, value in (("t", t), ("spin_rate", spin), ("downhill_m", downhill), ("clearance_m", clearance)):
                rows[key].append(value)
            rows["body_q"].append(scene.pose())
            steps["h"].append(h)
            steps["status"].append(STATUS_CODE[label])
            for key in ("nonlinear_iterations", "linear_iterations", "line_search_iterations"):
                steps["newton_iterations" if key == "nonlinear_iterations" else key].append(getattr(stats, key))
            steps["regularization_retries"].append(stats.regularization_retries)
            steps["predictor_fallbacks"].append(stats.predictor_fallbacks)
            if angular is not None:
                steps["angular_load"].append(angular.load.numpy().copy())
                steps["angular_coherence"].append(angular.coherence.numpy().copy())
                steps["angular_torque"].append(angular.pool.candidates.pairs.numpy()[:, :, 3:].copy())
    except _Stop as reason:
        error = str(reason)
    except Exception as failure:  # The solver raised mid-rollout: keep the published steps and the reason.
        error = f"{type(failure).__name__} after {rows['t'][-1]:.6f} s: {failure}"
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    arrays.update({k: np.asarray(v) for k, v in steps.items()})
    settle = getattr(scene, "settle", None)
    if settle is not None and len(settle["settle_status"]):
        arrays.update(settle)
    summary = {
        "counts": {"CONVERGED": labels["CONVERGED"], "STOPPED_ACCEPTED": labels["STOPPED_ACCEPTED"]},
        "stopped_steps": stopped,
        "rollbacks": rollbacks,
        "error": error,
        "reached_s": float(rows["t"][-1]),
        "memory": _memory(solver.model.device),
        "angular_pairs": pairs,
        "settle_steps": 0 if settle is None else len(settle["settle_status"]),
    }
    if pairs is None:
        summary["angular_pairs_absent"] = "the case builds no angular friction term (mu_torsional = mu_rolling = 0)"
    return arrays, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--case", required=True, help="a case of the recipe, e.g. spin_sphere or roll")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--no-cuda-graph", action="store_true", help="diagnostic runs only")
    parser.add_argument("--max-time", type=float, help="stop here when it is before the end (the run is PARTIAL)")
    parser.add_argument("--output", type=Path, required=True)
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(argv)
    if Path(newton.__file__).resolve() != SOURCE / "newton/__init__.py":
        raise RuntimeError(f"Newton import {newton.__file__} does not belong to the tested worktree {SOURCE}")
    recipe, method = load_recipe(args.recipe), load_method(args.method)
    if args.case not in recipe["cases"]:
        raise ValueError(f"Case {args.case!r} is not in the recipe cases {sorted(recipe['cases'])}")
    end = recipe["cases"][args.case]["end_s"]
    use_cuda_graph = not args.no_cuda_graph and str(args.device).startswith("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema_version": 1,
        "tool": "friction_spin_roll",
        "scene": "E3",
        "case": args.case,
        "command": [sys.executable, "-m", "scripts.monolithic_reference.friction_spin_roll", *argv],
        "status": "RUNNING",
        "source_root": str(SOURCE),
        "source_sha": _git("rev-parse", "HEAD"),
        "git_status": _git("status", "--porcelain"),
        "source_files_sha256": _digests(),
        "recipe": str(args.recipe.resolve().relative_to(SOURCE)),
        "recipe_sha256": hashlib.sha256(args.recipe.read_bytes()).hexdigest(),
        "method": str(args.method.resolve().relative_to(SOURCE)),
        "method_sha256": hashlib.sha256(args.method.read_bytes()).hexdigest(),
        "configuration": {
            "precision": args.precision,
            "device": args.device,
            "use_cuda_graph": use_cuda_graph,
            "pcg_mode": "production",
            "publish_policy": method["publish_policy"],
            "max_time_s": args.max_time,
            "mounts": [],
        },
        "planned_end_s": end,
        "environment_variables": {
            k: v for k, v in sorted(os.environ.items()) if k.startswith(ENVIRONMENT_PREFIXES) or k == "PYTHONPATH"
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "warp": wp.__version__,
            "warp_path": wp.__file__,
            "newton": newton.__file__,
            "scipy": importlib.metadata.version("scipy"),
            **_device_identity(args.device),
        },
    }
    write_json(args.output / "manifest.json", manifest)
    start = time.perf_counter()
    try:
        arrays, summary = rollout(
            recipe,
            method,
            args.case,
            device=args.device,
            precision=args.precision,
            use_cuda_graph=use_cuda_graph,
            max_time=args.max_time,
        )
    except Exception as failure:  # Construction or the solver raised: keep a record with the reason.
        # A failed settle keeps its rows (no published time, so the judge sees no window).
        arrays, summary = getattr(failure, "records", None), {"error": f"{type(failure).__name__}: {failure}"}
    if arrays is not None:
        np.savez_compressed(args.output / "steps.npz", **arrays)
    end_digests = _digests()
    start_digests = manifest["source_files_sha256"]
    changed = sorted(k for k in set(start_digests) | set(end_digests) if start_digests.get(k) != end_digests.get(k))
    if summary.get("error"):
        status = "FAILED"
    else:
        status = "COMPLETE" if abs(summary["reached_s"] - end) <= 1e-9 else "PARTIAL"
    manifest.update(
        summary,
        status=status,
        records="steps.npz" if arrays is not None else None,
        source_sha_end=_git("rev-parse", "HEAD"),
        git_status_end=_git("status", "--porcelain"),
        source_files_changed_during_run=changed,
        total_seconds=time.perf_counter() - start,
    )
    write_json(args.output / "manifest.json", manifest)
    print(
        {"status": status, "counts": summary.get("counts"), "error": summary.get("error"), "output": str(args.output)}
    )
    return {"COMPLETE": 0, "PARTIAL": 2}.get(status, 1)


if __name__ == "__main__":
    raise SystemExit(main())
