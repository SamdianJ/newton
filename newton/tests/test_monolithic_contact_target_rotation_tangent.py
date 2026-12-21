# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The contact tangent follows a dynamic target's rotation.

A shape-contact sample's force is formed in its target's frame, F = R_t r_local, so it turns with the target:
d(R_t^T u) / dtheta_t = -R_t^T (w x u). The Gauss-Newton tangent (one outer product per weighted factor) omitted this
block. In the FP32 64-box stack every Newton step answering the vertical rows' FP32 summation floor kept a fixed
rotation part, which the omission turned into about 1.5e-11 N of lateral imbalance against the 1e-11 N force target,
and step 279 stopped at the iteration limit (with the block, in an in-process counterfactual, one iteration).

Frictionless FP64 pair of FREE boxes, the upper pressed 0.2 mm into the lower: every block of the assembled tangent
coupling a translation and a rotation (of either box) must equal the central difference of the pool residual. The
rotation-rotation blocks keep further omitted terms (the source point's own second derivative) and are not checked.
"""

import unittest

import numpy as np

import newton
from newton.tests.test_monolithic_contact_actor_pairs import native_batch, query
from newton.tests.test_monolithic_contact_capsule import _free
from newton.tests.test_monolithic_contact_components import batch_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices

HALF = 0.02


def _left_rotate(quat, w):
    angle = np.linalg.norm(w)
    dq = np.r_[w * (np.sin(angle / 2) / angle if angle else 0.5), np.cos(angle / 2)]
    a, b = dq[:3], quat[:3]
    return np.r_[dq[3] * b + quat[3] * a + np.cross(a, b), dq[3] * quat[3] - a @ b]


def _box(builder, body, cfg):
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)


def test_translation_and_rotation_blocks_match_the_residual(test, device):
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _free(builder, _box, (0.0, 0.0, 0.0), mass=0.01, label="lower")
    _free(builder, _box, (0.001, 0.0005, 2 * HALF - 2e-4), mass=0.01, label="upper")
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model, friction_velocity_scale=0.01, friction_coefficient=0.0, contact_stiffness=1e5, precision="fp64"
    )
    state = run.create_state(dt=1e-3)
    batch = native_batch(run)
    query(batch, run, state, start=True)
    query(batch, run, state)
    rows = np.concatenate([actor.dof_start + np.arange(6) for actor in run._rigid.actors])
    matrix = batch_matrix(batch, frame=True)[np.ix_(rows, rows)]
    residual = batch.pool.residual.result.numpy()[rows]
    test.assertGreater(np.abs(residual).max(), 1e-3)  # the pair is loaded (0.032 N normal force)
    history = state._monolithic_coupled
    com = history.rigid_com.numpy().astype(np.float64)
    quat = history.rigid_rotation.numpy().astype(np.float64)
    h = 1e-7
    derivative = np.zeros((12, 12))
    for column in range(12):
        body, axis = divmod(column, 6)
        values = []
        for sign in (1, -1):
            c, q = com.copy(), quat.copy()
            if axis < 3:
                c[body, axis] += sign * h
            else:
                q[body] = _left_rotate(quat[body], sign * h * np.eye(3)[axis - 3])
            history.rigid_com.assign(c)
            history.rigid_rotation.assign(q)
            query(batch, run, state)
            values.append(batch.pool.residual.result.numpy()[rows].copy())
        derivative[:, column] = (values[0] - values[1]) / (2 * h)
    history.rigid_com.assign(com)
    history.rigid_rotation.assign(quat)
    translation = np.r_[0:3, 6:9]
    rotation = np.r_[3:6, 9:12]
    # The frame block itself is sizable: the lower box's turning moves the upper box's lateral rows by about the
    # load of the samples on it (half of the pair's 0.032 N).
    test.assertGreater(abs(derivative[6, 4]), 1e-3)
    scale = np.abs(derivative).max()
    for name, (r, c) in {
        "translation x rotation": (translation, rotation),
        "rotation x translation": (rotation, translation),
    }.items():
        with test.subTest(block=name):
            np.testing.assert_allclose(matrix[np.ix_(r, c)], derivative[np.ix_(r, c)], rtol=0, atol=1e-6 * scale)


class TestMonolithicContactTargetRotationTangent(unittest.TestCase):
    pass


add_function_test(
    TestMonolithicContactTargetRotationTangent,
    "test_translation_and_rotation_blocks_match_the_residual",
    test_translation_and_rotation_blocks_match_the_residual,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
