# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The tactile pad example runs from its command line and passes its own check."""

import unittest
from unittest import mock

import numpy as np

import newton
from newton.examples.softbody import example_monolithic_tactile_pad as tactile_pad
from newton.tests.test_examples import add_example_test
from newton.tests.unittest_utils import NewtonTestCase, get_test_devices

# PCG on the CPU runs all its iterations.
COARSE = {"num-frames": 24, "cell": 3e-3, "layers": 2, "linear-iterations": 70}


class TestMonolithicTactilePadExample(NewtonTestCase):
    pass


class TestMonolithicTactilePadCheck(unittest.TestCase):
    def test_a_pad_without_friction_fails_the_check(self):
        """So does a field that contradicts itself, which is looked for first."""
        options = [f"--{name}={value}" for name, value in {"device": "cpu", **COARSE}.items()]
        with mock.patch.object(tactile_pad, "FRICTION", 0.0):
            args = tactile_pad.Example.create_parser().parse_args(options)
            example = tactile_pad.Example(newton.viewer.ViewerNull(num_frames=args.num_frames), args)
        for _ in range(args.num_frames):
            example.step()
        with self.assertRaisesRegex(ValueError, "Friction is .* against the drag"):
            example.test_final()
        for name, factor, message in (
            ("normal_traction", 0.0, "The traction adds up"),
            ("normal_traction", 10.0, "The traction adds up"),
            ("normal_traction", np.nan, "not finite"),
            ("bond_force", np.nan, "not finite"),
        ):
            with self.subTest(name, factor=factor):
                array = getattr(example.field, name)
                kept = array.numpy().copy()
                array.assign(factor * kept)
                with self.assertRaisesRegex(ValueError, message):
                    example.test_final()
                array.assign(kept)


add_example_test(
    TestMonolithicTactilePadExample,
    name="softbody.example_monolithic_tactile_pad",
    devices=get_test_devices(),
    test_options_cpu=COARSE,
    use_viewer=True,
)


if __name__ == "__main__":
    unittest.main()
