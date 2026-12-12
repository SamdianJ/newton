# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Local controls for the CPU box-face experiment."""

import unittest
from unittest.mock import patch

import numpy as np

from newton._src.solvers.monolithic.contact_batch import _ContactBatch
from newton.tests.test_monolithic_contact_actor_pairs import native_inputs
from scripts.monolithic_reference import run_rigid_contact as scene
from scripts.monolithic_reference.box_feature_probe import BoxFaces


class TestBoxFeatureProbe(unittest.TestCase):
    def test_face_lifetime(self):
        """Slide one loaded sample over the lower edge, then try a reversed normal."""
        _, solver = scene.build("box-pair", "cpu", "fp64")
        state = solver.create_state(dt=scene.DT)
        batch = _ContactBatch(solver._contact, batch_capacity=1, capacity=None)
        key = 34
        point = solver._contact.actor_samples.points[key]
        half = float(solver._contact.scales.numpy()[2, 2])
        h = state._monolithic_coupled
        batch._set_falloff(solver._contact.parameters[2] * scene.DT)

        def sample(clearance, *, begin=False, reverse=False):
            local = point.copy()
            if reverse:
                local[1:] *= -1
            rotation = [1.0, 0.0, 0.0, 0.0] if reverse else [0.0, 0.0, 0.0, 1.0]
            h.rigid_rotation.assign(np.array([rotation, [0.0, 0.0, 0.0, 1.0]]))
            y = [0.0, -half + clearance, -half + 0.0005]
            h.rigid_com.assign(np.stack([np.zeros(3), local - y]))
            args, options = native_inputs(solver, state)
            inputs = batch._state(*args, **options)
            if begin:
                inputs = batch._snapshot(inputs)
            batch.first.fill_(key)
            batch.pool.candidates.count.fill_(1)
            batch._stage(inputs, 3, scene.DT, begin=begin)
            return batch.current.gradient.numpy()[0].copy()

        faces = BoxFaces(batch, "finite")
        with patch.object(batch, "_query", faces.query):
            bottom = [0, 0, -1]
            np.testing.assert_array_equal(sample(0.001, begin=True), bottom)
            np.testing.assert_array_equal(sample(0.0004), bottom)
            self.assertGreater(batch.pool.candidates.gap_and_force.numpy()[0, 1], 0)
            np.testing.assert_array_equal(sample(-0.0005), [0, -1, 0])
            self.assertEqual(batch.pool.candidates.gap_and_force.numpy()[0, 1], 0)
            # A rejected, separated trial cannot release the face.
            np.testing.assert_array_equal(sample(0.0004), bottom)
            faces.finish(rollback=True)
            np.testing.assert_array_equal(sample(0.0004, begin=True), [0, -1, 0])
            faces.finish(rollback=True)
            sample(0.001, begin=True)
            faces.finish(rollback=False)
            np.testing.assert_array_equal(sample(0.0004, begin=True), bottom)
            sample(0.0004, reverse=True)
            self.assertEqual(batch._flags.numpy()[0], 2)
            faces.finish(rollback=True)
            np.testing.assert_array_equal(sample(0.0004, begin=True), bottom)
            self.assertEqual(batch._flags.numpy()[0], 0)
            faces.finish(rollback=False)
            sample(-0.0005, begin=True)
            faces.finish(rollback=False)
            np.testing.assert_array_equal(sample(0.0004, begin=True), [0, -1, 0])
