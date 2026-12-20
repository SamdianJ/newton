# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A line-search trial with a zero direction must reproduce the accepted rigid pose exactly.

The trial used to normalize the stored rotation step again. An FP32 unit quaternion is not always a fixed point of
normalize, so every trial moved the pose by up to an ulp before applying the Newton increment, which the linear model
of the accepted iterate does not see. In the floating-hold pr case (FP32) the held capsule's spin torque row then
changed sign between +-6e-8 N m at every Newton iteration (tolerance 9e-9 N m) and four steps stopped at the
iteration limit. The pose is still normalized once from the step; the step itself is the product of the increments.
"""

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import rigid_pose
from newton.tests.unittest_utils import add_function_test, get_test_devices


@wp.kernel
def _normalize(q: wp.array[wp.quatf], out: wp.array[wp.quatf]):
    i = wp.tid()
    out[i] = wp.normalize(q[i])


def _unit_steps_off_fixed_point(device, count=64):
    """Composed FP32 rotation steps (increment times previous step, before a trial normalizes them) whose
    normalized value normalize changes again."""
    rng = np.random.default_rng(7)
    raw = np.zeros((4096, 4), dtype=np.float32)
    raw[:, :3] = rng.normal(scale=2e-3, size=(4096, 3))  # small step rotations, w near 1
    raw[:, 3] = 1.0
    once = wp.zeros(len(raw), dtype=wp.quatf, device=device)
    twice = wp.zeros(len(raw), dtype=wp.quatf, device=device)
    wp.launch(_normalize, len(raw), [wp.array(raw, dtype=wp.quatf, device=device), once], device=device)
    wp.launch(_normalize, len(raw), [once, twice], device=device)
    a, b = once.numpy(), twice.numpy()
    moved = np.flatnonzero(np.any(a != b, axis=1))
    if not len(moved):
        raise unittest.SkipTest("no FP32 rotation step off the normalize fixed point in the sample")
    return raw[moved[:count]]


def test_zero_direction_trial_keeps_the_accepted_pose(test, device):
    steps = _unit_steps_off_fixed_point(device)
    n = len(steps)
    angle = 1.4
    axis = np.array([0.1, 0.995, 0.0]) / np.linalg.norm([0.1, 0.995, 0.0])
    quat_n = np.tile(np.array([*(np.sin(angle / 2) * axis), np.cos(angle / 2)], dtype=np.float32), (n, 1))
    rows = np.arange(6 * n, dtype=np.int32).reshape(n, 6)
    args = {
        "step": wp.zeros(n, dtype=wp.vec3f, device=device),
        "rotation_step": wp.array(steps, dtype=wp.quatf, device=device),
        "rows": wp.array(rows, dtype=int, device=device),
        "direction": wp.zeros(6 * n, dtype=wp.float32, device=device),
        "alpha": wp.array([1.0], dtype=wp.float32, device=device),
        "tn": wp.zeros(n, dtype=wp.vec3f, device=device),
        "quat_n": wp.array(quat_n, dtype=wp.quatf, device=device),
    }

    def trial(rotation_step):
        out = [wp.zeros(n, dtype=t, device=device) for t in (wp.vec3f, wp.quatf, wp.vec3f, wp.quatf)]
        wp.launch(
            rigid_pose._trial,
            n,
            [
                args["step"],
                rotation_step,
                args["rows"],
                args["direction"],
                args["alpha"],
                args["tn"],
                args["quat_n"],
                *out,
            ],
            device=device,
        )
        return out[1], out[3]

    # The accepted iterate is the output of an earlier trial; a trial from it with a zero direction is that iterate.
    accepted_step, accepted_pose = trial(args["rotation_step"])
    again_step, again_pose = trial(accepted_step)
    np.testing.assert_array_equal(again_step.numpy(), accepted_step.numpy())
    np.testing.assert_array_equal(again_pose.numpy(), accepted_pose.numpy())


class TestMonolithicRigidPoseTrial(unittest.TestCase):
    pass


add_function_test(
    TestMonolithicRigidPoseTrial,
    "test_zero_direction_trial_keeps_the_accepted_pose",
    test_zero_direction_trial_keeps_the_accepted_pose,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
