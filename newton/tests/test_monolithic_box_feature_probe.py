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
    def _sample_setup(self):
        _, solver = scene.build("box-pair", "cpu", "fp64")
        state = solver.create_state(dt=scene.DT)
        batch = _ContactBatch(solver._contact, batch_capacity=1, capacity=None)
        key = 34
        point = solver._contact.actor_samples.points[key]
        half = float(solver._contact.scales.numpy()[2, 2])
        h = state._monolithic_coupled
        batch._set_falloff(solver._contact.parameters[2] * scene.DT)

        def sample(clearance, *, begin=False, reverse=False, tilt=False):
            local = point.copy()
            if reverse:
                local[1:] *= -1
            rotation = [1.0, 0.0, 0.0, 0.0] if reverse else [0.0, 0.0, 0.0, 1.0]
            if tilt:
                # At a 10 um crossing the sharp side becomes back-facing, the bottom stays valid.
                angle = 0.01
                rotation = [np.sin(angle / 2), 0.0, 0.0, np.cos(angle / 2)]
                c, s = np.cos(angle), np.sin(angle)
                local[1:] = [c * local[1] - s * local[2], s * local[1] + c * local[2]]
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

        return batch, sample

    def test_face_lifetime(self):
        """Slide one loaded sample over the lower edge, then try a reversed normal."""
        batch, sample = self._sample_setup()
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

    def test_edge_release(self):
        """Check both the closest-face switch and the end of the finite support."""
        batch, sample = self._sample_setup()
        faces = BoxFaces(batch, "strict")
        candidates = batch.pool.candidates

        def response(clearance):
            sample(clearance)
            self.assertEqual(batch._flags.numpy()[0], 0)
            return candidates.pairs.numpy()[0, 0, :3].copy(), candidates.energy.numpy()[0].copy()

        with patch.object(batch, "_query", faces.query):
            sample(0.001, begin=True)
            for edge in (0.0, 0.0005):
                jumps = []
                for h in (1e-7, 1e-8, 1e-9):
                    left, right = response(edge - h), response(edge + h)
                    jumps.append([np.linalg.norm(a - b) for a, b in zip(left, right, strict=True)])
                # A finite jump would persist on refinement.
                self.assertTrue(np.all(np.array(jumps[1:]) < 0.2 * np.array(jumps[:-1])), jumps)
            # The normal law releases immediately. C-IE friction uses the
            # step-start load, so check full release again at zero slip.
            force, energy = response(-0.0005)
            self.assertEqual(candidates.gap_and_force.numpy()[0, 1], 0)
            self.assertEqual(energy[0], 0)
            # At 1 mm face separation the minor normal component is exp(-40).
            # A 1.5 mm displacement projects onto it, in the linear friction regime.
            stiffness, mu, velocity = batch.contact.parameters[:3]
            load = stiffness * batch.samples.area.numpy()[0] * 0.001
            expected = mu * load * 2 / (scene.DT * velocity) * 0.0015 * np.exp(-0.001 / faces.width)
            np.testing.assert_allclose(np.linalg.norm(force), expected, rtol=1e-6, atol=0)
            faces.finish(rollback=False)
            sample(-0.0005, begin=True)
            force, energy = response(-0.0005)
            np.testing.assert_array_equal(force, 0)
            np.testing.assert_array_equal(energy, 0)

    def test_field_width(self):
        batch, _ = self._sample_setup()
        for width in (0, -1, np.nan, np.inf):
            with self.subTest(width=width), self.assertRaises(ValueError):
                BoxFaces(batch, "strict", width=width)
        with self.assertRaises(ValueError):
            BoxFaces(batch, "finite", width=25e-6)

    def test_sharp_veto(self):
        """An existing contact must not hide a sharp rejection in a trial or a fresh step."""
        batch, sample = self._sample_setup()
        for mode, code in (("smooth", 0), ("strict", 2)):
            faces = BoxFaces(batch, mode)
            with self.subTest(mode=mode), patch.object(batch, "_query", faces.query):
                sample(0.001, begin=True, tilt=True)
                self.assertEqual(batch._flags.numpy()[0], 0)
                sample(0.00049, tilt=True)
                self.assertEqual(batch._flags.numpy()[0], code)
                self.assertEqual(faces.sharp_keys, {34})
                faces.finish(rollback=False)
                sample(0.00049, begin=True, tilt=True)
                self.assertEqual(batch._flags.numpy()[0], code)
                self.assertEqual(faces.sharp_keys, {34})

    def test_sharp_sample(self):
        """Distinguish a face switch from an alignment change on the same side."""
        batch, sample = self._sample_setup()
        for mode in ("raw", "smooth", "strict"):
            faces = BoxFaces(batch, mode)
            with self.subTest(mode=mode), patch.object(batch, "_query", faces.query):
                sample(0.001, begin=True)
                sample(0.00051)
                bottom = faces.sharp_edge
                sample(0.00049)
                side = faces.sharp_edge
                sample(0.00049, tilt=True)
                tilted = faces.sharp_edge
                self.assertEqual(bottom["gradient"], [0, 0, -1])
                self.assertEqual(side["gradient"], [0, -1, 0])
                self.assertEqual(tilted["gradient"], side["gradient"])
                self.assertAlmostEqual(bottom["gap"], -0.0005)
                self.assertAlmostEqual(tilted["gap"], -0.00049)
                self.assertLess(bottom["side_minus_bottom"], 0)
                self.assertGreater(side["side_minus_bottom"], 0)
                self.assertEqual(side["dot"], 0)
                self.assertGreater(tilted["dot"], 0)
                faces.finish(rollback=True)
                self.assertIsNone(faces.sharp_edge)
