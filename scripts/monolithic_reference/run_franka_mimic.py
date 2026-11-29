# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise a real Franka URDF transmission under follower effort and rigid block contact."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

DT = 0.001
URDF = Path("asset/monolithic/data/inputs/franka/franka_emika_panda/urdf/fr3_franka_hand.urdf")
SHA256 = "2a270e19a9b9c7ca5eb62ec9d503d779281605b6bba881f5ac6e8090aa382497"


def scene(urdf, device, block):
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    builder.add_urdf(str(urdf), floating=False, collapse_fixed_joints=True, enable_self_collisions=False)
    (follower,) = builder.constraint_mimic_joint0
    (leader,) = builder.constraint_mimic_joint1
    assert builder.constraint_mimic_enabled == [True]
    assert builder.constraint_mimic_coef1 == [1] and builder.constraint_mimic_coef0 == [0]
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
    samples = []
    counts = Counter()

    def advance(i):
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
            raise RuntimeError(f"Step {i + 1}: {stats.status}, {stats.failure_reason}")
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

    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "hold.npz"
        for i in range(600):
            samples.append(advance(i))
            if i == 399:
                solver.save_checkpoint(state, checkpoint)
        solver.load_checkpoint(state, checkpoint)
        replay = [advance(i) for i in range(400, 600)]
    history = np.asarray(samples)
    np.testing.assert_allclose(replay, history[400:], rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(history[:, 0], history[:, 1])
    np.testing.assert_array_equal(history[:, 2], history[:, 3])
    assert history[99, 0] > 0.028 and history[299, 0] < 0.015
    if args.block:
        hold = history[400:500]
        assert np.min(hold[:, 5]) > 0.1
        np.testing.assert_allclose(hold[:, 4], -hold[:, 5], atol=0.01)
        np.testing.assert_allclose(hold[:, 6], -2 * hold[:, 5], atol=0.02)
    else:
        assert 0.0008 < history[499, 0] - history[299, 0] < 0.0012
        np.testing.assert_allclose(history[499, [4, 6]], [-2, -2], atol=0.06)
        assert abs(history[599, 0] - history[299, 0]) < 0.0001
    return {
        "urdf_sha256": digest,
        "device": args.device,
        "precision": args.precision,
        "graph": args.graph,
        "block": args.block,
        "dt": DT,
        "statuses": dict(counts),
        "replay_steps": 200,
        "max_position_error_m": max(abs(history[:, 0] - history[:, 1])),
        "max_speed_error_m_s": max(abs(history[:, 2] - history[:, 3])),
        "max_finger_contact_n": max(history[:, 5]),
        "columns": ["leader_m", "follower_m", "leader_m_s", "follower_m_s", "reaction_n", "contact_n", "drive_n"],
        "samples": samples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--block", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in result.items() if k != "samples"})
