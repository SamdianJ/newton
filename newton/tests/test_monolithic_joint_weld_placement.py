# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Place a welded MJCF model and compare the support wrench at its authored world point."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.test_monolithic_joint_floating_base import make_solver
from newton.tests.unittest_utils import add_function_test, get_test_devices

# The body rotates (x, y, z) into (z, x, y). Both sites lie at (1.5, 2.25, -0.5)
# and have the same world orientation. All four welds share this point.
WELDED_MODEL = """<mujoco><option gravity="0 0 0"/><worldbody>
  <site name="support" pos="1.5 2.25 -.5" quat=".5 .5 .5 .5"/>
  <body name="tool" pos="1 2 -1" quat=".5 .5 .5 .5"><freejoint/>
    <inertial pos="0 0 0" mass="1" diaginertia=".2 .3 .4"/>
    <site name="tool_site" pos=".25 .5 .5"/>
  </body></worldbody><equality>
    <weld name="explicit" body1="tool" anchor="1.5 2.25 -.5" relpose=".25 .5 .5 .5 -.5 -.5 -.5"/>
    <weld name="reference" body1="tool" anchor="1.5 2.25 -.5"/>
    <weld name="world_B" site1="tool_site" site2="support"/>
    <weld name="world_A" site1="support" site2="tool_site"/>
  </equality></mujoco>"""


def check_placements(test, model, placements):
    solver = make_solver(model)
    state = solver.create_state(dt=0.001)
    force = np.array([0.8, -0.6, 1.2])
    torque = np.array([-0.24, 0.2, 0.1])
    state.body_f.assign(np.tile(np.r_[force, torque], (len(placements), 1)))
    solver.step(state, state, model.control(), dt=0.001)
    test.assertTrue(solver.last_stats.converged, solver.last_stats)
    reaction = solver.get_constraint_forces(state)
    test.assertEqual(len(reaction["sources"]), 4 * len(placements))

    for i, placement in enumerate(placements):
        point = wp.transform_point(placement, wp.vec3(1.5, 2.25, -0.5))
        com = wp.transform_point(placement, wp.vec3(1.0, 2.0, -1.0))
        np.testing.assert_allclose(state.body_q.numpy()[i, :3], np.asarray(com), rtol=0, atol=1e-6)
        total_couple = torque - np.cross(np.asarray(point - com), force)
        # Identical constraints receive the minimum-norm equal share. The world_A row
        # reports the opposite sign because its second endpoint is the moving body.
        signs = np.array([[1], [1], [1], [-1]])
        rows = slice(4 * i, 4 * i + 4)
        np.testing.assert_allclose(reaction["force"][rows], signs * force / 4, atol=2e-5)
        np.testing.assert_allclose(reaction["torque"][rows], signs * total_couple / 4, atol=2e-5)


def test_world_weld_placement(test, device):
    placement = wp.transform((3.0, 2.0, 1.0), wp.quat(0.5, -0.5, 0.5, 0.5))
    second = wp.transform((-1.0, 0.25, 2.0), wp.quat(-0.5, 0.5, 0.5, 0.5))
    for converted in (False, True):
        options = {"convert_mjc_equality_constraints": converted}
        with test.subTest(route="import", converted=converted):
            direct = newton.ModelBuilder(gravity=(0, 0, 0))
            direct.add_mjcf(WELDED_MODEL, xform=placement, **options)
            check_placements(test, direct.finalize(device=device), [placement])

        source = newton.ModelBuilder(gravity=(0, 0, 0))
        source.add_mjcf(WELDED_MODEL, **options)
        with test.subTest(route="add_builder", converted=converted):
            copies = newton.ModelBuilder(gravity=(0, 0, 0))
            copies.add_builder(source, xform=placement, label_prefix="one")
            copies.add_builder(source, xform=second, label_prefix="two")
            check_placements(test, copies.finalize(device=device), [placement, second])
        with test.subTest(route="add_world", converted=converted):
            world = newton.ModelBuilder(gravity=(0, 0, 0))
            world.add_world(source, xform=second)
            check_placements(test, world.finalize(device=device), [second])
        with test.subTest(route="original", converted=converted):
            check_placements(test, source.finalize(device=device), [wp.transform_identity()])


class TestWeldPlacement(unittest.TestCase):
    pass


add_function_test(
    TestWeldPlacement, test_world_weld_placement.__name__, test_world_weld_placement, devices=get_test_devices()
)
