# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Preserve cross-tree point and weld constraints when structural fixed links are merged."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.test_monolithic_joint_floating_base import make_solver


def collapse_fixture(kind, converted, *, reverse=False, body_form=False, default_pose=False, native=False):
    # A is a free root. B is fixed two meters along free root P's X axis and
    # rotated by pi around Z. The two sites initially coincide in world.
    site_a = (2.75, -0.125, 0.375)
    site_b = (0.25, 0.125, 0.375)
    eq_settings = 'site1="sb" site2="sa"' if reverse else 'site1="sa" site2="sb"'
    if body_form:
        eq_settings = 'body1="A" body2="B"'
        if kind == "connect":
            eq_settings += ' anchor="2.75 -.125 .375"'
        else:
            eq_settings += ' anchor=".25 .125 .375"'
            if not default_pose:
                eq_settings += ' relpose="2.75 -.125 .375 0 0 0 1"'
    xml = f"""<mujoco><option gravity="0 0 0"/><worldbody>
      <body name="A"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/>
        <site name="sa" pos="2.75 -.125 .375" quat="0 0 0 1"/></body>
      <body name="P" pos="1 0 0"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".2 .2 .2"/>
        <body name="B" pos="2 0 0" quat="0 0 0 1"><inertial pos="0 0 0" mass=".5" diaginertia=".1 .1 .1"/>
          <site name="sb" pos=".25 .125 .375"/></body></body></worldbody>
      <equality><{kind} name="coupling" {eq_settings}/></equality></mujoco>"""
    b = newton.ModelBuilder(gravity=(0, 0, 0))
    b.add_mjcf(
        xml,
        convert_mjc_equality_constraints=converted,
        skip_equality_constraints=native,
        collapse_fixed_joints=not native,
    )
    if native:
        add = b.add_joint_ball if kind == "connect" else b.add_joint_fixed
        add(
            0,
            2,
            parent_xform=wp.transform(site_a, wp.quat(0.0, 0.0, 1.0, 0.0)),
            child_xform=wp.transform(site_b, wp.quat_identity()),
            label="coupling",
        )
        b.collapse_fixed_joints()
    return b


class TestCollapsedJointConstraints(unittest.TestCase):
    def test_collapsed_anchors_and_projection(self):
        """Keep separate tree roots and express each authored point in its surviving body's frame."""
        a, p = np.array([2.75, -0.125, 0.375]), np.array([1.75, -0.125, 0.375])
        for kind in ("connect", "weld"):
            for converted in (False, True):
                for reverse in (False, True):
                    with self.subTest(kind=kind, converted=converted, reverse=reverse):
                        model = collapse_fixture(kind, converted, reverse=reverse).finalize(device="cpu")
                        self.assertEqual((model.body_count, model.articulation_count), (2, 2))
                        eq = model.mujoco
                        a_idx = int(eq.equality_constraint_body1.numpy()[0])
                        b_idx = int(eq.equality_constraint_body2.numpy()[0])
                        self.assertEqual((a_idx, b_idx), (1, 0) if reverse else (0, 1))
                        first, second = (p, a) if reverse else (a, p)
                        if kind == "connect":
                            np.testing.assert_allclose(eq.equality_constraint_anchor.numpy()[0], first)
                            np.testing.assert_allclose(eq.equality_constraint_anchor2.numpy()[0], second)
                        else:
                            target = eq.equality_constraint_relpose.numpy()[0]
                            np.testing.assert_allclose(target[:3], first)
                            np.testing.assert_allclose(abs(target[6]), 1.0, atol=1e-6)
                            np.testing.assert_allclose(eq.equality_constraint_anchor.numpy()[0], second)
                        self.assertEqual(eq.equality_constraint_target_kind.numpy()[0], int(converted))
                        if converted:
                            proxy = int(eq.equality_constraint_target.numpy()[0])
                            self.assertEqual(model.joint_articulation.numpy()[proxy], -1)
                            self.assertEqual(
                                (model.joint_parent.numpy()[proxy], model.joint_child.numpy()[proxy]), (a_idx, b_idx)
                            )
                        make_solver(model).create_state(dt=0.001)

    def test_collapsed_body_form_and_native(self):
        """Retain reference-pose, explicit-body and native endpoint geometry across repeated collapse."""
        for kind, body_form, default_pose, native in (
            ("connect", True, False, False),
            ("weld", True, False, False),
            ("weld", True, True, False),
            ("connect", False, False, True),
            ("weld", False, False, True),
        ):
            with self.subTest(kind=kind, native=native, default_pose=default_pose):
                b = collapse_fixture(kind, False, body_form=body_form, default_pose=default_pose, native=native)
                b.collapse_fixed_joints()
                model = b.finalize(device="cpu")
                self.assertEqual(model.body_count, 2)
                if native:
                    self.assertEqual(model.joint_count, 3)
                    self.assertEqual(tuple(model.joint_articulation.numpy()), (0, 1, -1))
                    np.testing.assert_allclose(model.joint_X_c.numpy()[2, :3], [1.75, -0.125, 0.375])
                if default_pose:
                    np.testing.assert_array_equal(model.mujoco.equality_constraint_relpose.numpy()[0, 3:], 0)
                make_solver(model).create_state(dt=0.001)
