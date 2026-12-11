# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise a real Franka URDF transmission under follower effort and rigid block contact.

Every run writes ``--output``: the source identity, the status counts, each check with its measured value and limit,
and a verdict. Before anything else runs, the output is replaced by an INCOMPLETE record, so a run that is killed or
fails early never leaves an older result in place. A step that does not converge ends the run as FAIL at that step;
any other exception gives ERROR. The process exits nonzero unless the verdict is PASS.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

DT = 0.001
STEPS = 600
REPLAY_START = 400  # the checkpoint is saved after this many steps and the replay runs from it to STEPS
ROOT = Path(__file__).resolve().parents[2]
URDF = Path("asset/monolithic/data/inputs/franka/franka_emika_panda/urdf/fr3_franka_hand.urdf")
SHA256 = "2a270e19a9b9c7ca5eb62ec9d503d779281605b6bba881f5ac6e8090aa382497"
COLUMNS = ["leader_m", "follower_m", "leader_m_s", "follower_m_s", "reaction_n", "contact_n", "drive_n"]


class _StepNotConverged(RuntimeError):
    pass


def scene(urdf, device, block):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    builder.add_urdf(str(urdf), floating=False, collapse_fixed_joints=True, enable_self_collisions=False)
    (follower,) = builder.constraint_mimic_joint0
    (leader,) = builder.constraint_mimic_joint1
    if builder.constraint_mimic_enabled != [True]:
        raise ValueError(f"Expected one enabled finger mimic, got {builder.constraint_mimic_enabled}")
    if builder.constraint_mimic_coef1 != [1] or builder.constraint_mimic_coef0 != [0]:
        raise ValueError(
            f"Expected follower = leader, got coef0 {builder.constraint_mimic_coef0}, coef1 {builder.constraint_mimic_coef1}"
        )
    finger = builder.joint_child[follower]
    f, l = (builder.joint_qd_start[j] for j in (follower, leader))
    home = [0, -0.5, 0, -2.2, 0, 1.7, 0.7854, 0.02, 0.02]
    builder.joint_q[:] = home
    for i in range(len(home)):
        builder.joint_target_mode[i] = int(newton.JointTargetMode.POSITION)
        builder.joint_target_ke[i] = 20000 if i < 7 else 2000
        builder.joint_target_kd[i] = 200 if i < 7 else 10
        builder.joint_limit_ke[i] = builder.joint_limit_kd[i] = 0
    builder.joint_target_ke[f] = builder.joint_target_kd[f] = 0
    builder.joint_target_mode[f] = int(newton.JointTargetMode.EFFORT)
    for i, body in enumerate(builder.shape_body):
        # Preserve the authored contact boxes on both fingers in the block experiment.
        if not (block and "finger" in builder.body_label[body] and builder.shape_type[i] == newton.GeoType.BOX):
            builder.shape_flags[i] &= ~int(newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES)
    if block:
        probe = builder.finalize(device="cpu")
        state = probe.state()
        newton.eval_fk(probe, state.joint_q, state.joint_qd, state)
        tip = wp.transform(*state.body_q.numpy()[finger])
        # The follower's local +Y slide points outward; put the block at the center of the open jaw.
        center = wp.transform_point(tip, wp.vec3(0, -home[f], 0.04525))
        box = builder.add_body(xform=wp.transform(center, wp.transform_get_rotation(tip)), label="block")
        builder.add_shape_box(box, hx=0.008, hy=0.012, hz=0.008)
    return builder.finalize(device=device), f, l, finger, home


def identity(args):
    """Source, import and device identity; raise when newton is not imported from this checkout."""
    newton_file = Path(newton.__file__).resolve()
    if not newton_file.is_relative_to(ROOT.resolve()):
        raise RuntimeError(f"newton is imported from {newton_file}, not from this checkout {ROOT}")

    def git(*command):
        return subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True, check=True).stdout

    return {
        "source_commit": git("rev-parse", "HEAD").strip(),
        # Untracked files under newton/ or scripts/ can be imported, so they count as a dirty source.
        "source_dirty": bool(
            git("status", "--porcelain", "--untracked-files=normal", "--", "newton", "scripts").strip()
        ),
        "newton_file": str(newton_file),
        "warp_version": wp.config.version,
        "device": args.device,
        "device_name": wp.get_device(args.device).name,
        "precision": args.precision,
        "graph": args.graph,
        "block": args.block,
        "dt": DT,
    }


def _allclose_check(name, actual, desired, rtol, atol):
    """``np.testing.assert_allclose(actual, desired, rtol, atol)`` as a recorded check.

    The shapes must match (no broadcasting). Unlike numpy's default, a NaN or infinite value never passes.
    ``value`` is the largest error; ``ratio`` is the largest error over its bound (passing needs ratio <= 1).
    """
    actual, desired = np.asarray(actual, dtype=np.float64), np.asarray(desired, dtype=np.float64)
    if actual.shape != desired.shape:
        return {
            "name": name,
            "value": None,
            "limit": f"shapes {list(actual.shape)} and {list(desired.shape)} must match",
            "passed": False,
        }
    error = np.abs(actual - desired)
    bound = atol + rtol * np.abs(desired)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(error == 0.0, 0.0, error / bound)
    return {
        "name": name,
        "value": float(error.max(initial=0.0)),
        "ratio": float(ratio.max(initial=0.0)),
        "limit": f"|a - b| <= {atol} + {rtol} |b|",
        "passed": bool(np.all(error <= bound)),
    }


def _bound_check(name, value, low=None, high=None):
    value = float(value)
    passed = (low is None or value > low) and (high is None or value < high)
    limit = " and ".join(text for text in (low is not None and f"> {low}", high is not None and f"< {high}") if text)
    return {"name": name, "value": value, "limit": limit, "passed": bool(passed)}


def checks(history, replay, block):
    """The runner's original criteria, each recorded with its measured value; thresholds unchanged.

    rtol 1e-7 where the original relied on the default of ``np.testing.assert_allclose``; exact equality stays exact.
    Strict inequalities stay strict. NaN or infinite values fail (numpy's ``assert_allclose`` would accept two NaNs).
    """
    result = [
        _allclose_check("checkpoint replay matches", replay, history[REPLAY_START:], 1e-5, 1e-7),
        _allclose_check("follower position equals leader", history[:, 1], history[:, 0], 0.0, 0.0),
        _allclose_check("follower speed equals leader", history[:, 3], history[:, 2], 0.0, 0.0),
        _bound_check("leader open at step 100 [m]", history[99, 0], low=0.028),
        _bound_check("leader closed at step 300 [m]", history[299, 0], high=0.015),
    ]
    if block:
        hold = history[400:500]
        result += [
            _bound_check("minimum finger contact force while holding [N]", np.min(hold[:, 5]), low=0.1),
            _allclose_check("follower reaction balances contact", hold[:, 4], -hold[:, 5], 1e-7, 0.01),
            _allclose_check("leader drive carries both fingers", hold[:, 6], -2 * hold[:, 5], 1e-7, 0.02),
        ]
    else:
        result += [
            _bound_check(
                "opening under 2 N follower effort, steps 300-500 [m]",
                history[499, 0] - history[299, 0],
                low=0.0008,
                high=0.0012,
            ),
            _allclose_check("reaction and drive at step 500 [N]", history[499, [4, 6]], [-2, -2], 1e-7, 0.06),
            _bound_check(
                "return after the effort, |q(600) - q(300)| [m]", abs(history[599, 0] - history[299, 0]), high=0.0001
            ),
        ]
    return result


def run(args):
    digest = hashlib.sha256(args.urdf.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Unexpected Franka URDF digest {digest}")
    model, f, l, finger, home = scene(args.urdf, args.device, args.block)
    solver = SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        contact_stiffness=1e7,
        joint_terms=SolverMonolithic.JointTerms(
            implicit_pd=True, friction=True, friction_velocity_scale=(0.01,) * len(home)
        ),
        **({"alignment_policy": "frozen", "box_smoothing": 0.0002, "alignment_smoothing": 0.1} if args.block else {}),
        precision=SolverMonolithic.Precision(args.precision),
        use_cuda_graph=args.graph,
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION if args.graph else SolverMonolithic.PCGMode.DIAGNOSTIC,
    )
    state, ctrl = solver.create_state(dt=DT), model.control()
    target = ctrl.joint_target_q.numpy().copy()
    target[: len(home)] = home
    target[f] = -1.0  # An ignored follower target makes a duplicate drive immediately visible.
    force = np.zeros(model.joint_dof_count, dtype=np.float32)
    samples, replay = [], []
    counts = Counter()
    result = {"urdf_sha256": digest, "statuses": counts, "columns": COLUMNS, "samples": samples}  # filled in place

    def advance(i, phase):
        target[l] = 0.03 if i < 100 else 0.008
        if args.block and i >= 100:
            u = min(1.0, (i - 100) / 175)
            target[l] = 0.03 - 0.022 * u * u * (3 - 2 * u)
        force[f] = 2.0 if 300 <= i < 500 and not args.block else 0.0
        ctrl.joint_target_q.assign(target)
        ctrl.joint_f.assign(force)
        solver.step(state, state, ctrl, dt=DT)
        stats = solver.last_stats
        counts[stats.variational["publication_status"]] += 1
        if not stats.converged:
            raise _StepNotConverged(f"{phase} step {i + 1}: {stats.status}, {stats.failure_reason}")
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        h = state._monolithic_coupled
        contact = np.linalg.norm(h.contact_body_force.numpy()[finger, :3])
        return [
            float(x)
            for x in (
                q[l],
                q[f],
                v[l],
                v[f],
                h.mimic_force.numpy()[0],
                contact,
                np.clip(2000 * (target[l] - q[l]) - 10 * v[l], -100, 100),
            )
        ]

    try:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "hold.npz"
            for i in range(STEPS):
                samples.append(advance(i, "trajectory"))
                if i == REPLAY_START - 1:
                    solver.save_checkpoint(state, checkpoint)
            solver.load_checkpoint(state, checkpoint)
            for i in range(REPLAY_START, STEPS):
                replay.append(advance(i, "replay"))
    except _StepNotConverged as failure:
        result.update(verdict="FAIL", failure=str(failure), checks=[], replay_samples=replay)
        return result
    history = np.asarray(samples)
    result.update(
        checks=checks(history, np.asarray(replay), args.block),
        replay_steps=len(replay),
        max_position_error_m=float(max(abs(history[:, 0] - history[:, 1]))),
        max_speed_error_m_s=float(max(abs(history[:, 2] - history[:, 3]))),
        max_finger_contact_n=float(max(history[:, 5])),
    )
    result["verdict"] = "PASS" if all(c["passed"] for c in result["checks"]) else "FAIL"
    return result


def _json_safe(value):
    """Replace non-finite floats by their names so the record stays standard JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def write_record(path, record):
    """Write ``record`` to ``path`` atomically."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_json_safe(record), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--block", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    tokens = list(sys.argv[1:] if argv is None else argv)
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--output", type=Path)
    output = early.parse_known_args(tokens)[0].output
    try:
        args = parser.parse_args(tokens)
    except SystemExit as stop:
        # Invalid arguments replace any older result at --output with an ERROR record. --help (exit 0) runs nothing
        # and leaves the file alone.
        if stop.code not in (0, None) and output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            write_record(output, {"verdict": "ERROR", "failure": "invalid arguments", "arguments": tokens})
        raise
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Replace any older result before anything runs, so nothing that happens later can leave it in place.
    record = {"verdict": "INCOMPLETE", "arguments": {k: str(v) for k, v in vars(args).items()}}
    write_record(args.output, record)
    try:
        record.update(identity(args))
        record.update(run(args))
    except BaseException as error:
        record.update(verdict="ERROR", failure=f"{type(error).__name__}: {error}")
        write_record(args.output, record)
        raise
    write_record(args.output, record)
    print({k: v for k, v in record.items() if k not in ("samples", "replay_samples", "columns")})
    for check in record.get("checks", []):
        print(("PASS " if check["passed"] else "FAIL ") + f"{check['name']}: {check['value']} ({check['limit']})")
    return 0 if record["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
