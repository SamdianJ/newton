# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The effective-inertia check runs on the device (P10b W2b): it agrees with the host eigenvalue check it
replaced on positive and clearly non-positive definite inertia, in both precisions, and reads back once."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton.tests.test_monolithic_joint_precision import component
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.articulation_fixtures import specification


def host_positive(k):
    """The replaced host check, on the kinematics' current FK, masses, local inertias and armatures."""
    jt, jw, rotation = k.jt.numpy().reshape(-1, 3), k.jw.numpy().reshape(-1, 3), k.rotations.numpy()
    mass, armature = k.mass.numpy(), k._armature.numpy()
    world = rotation @ k._local_inertia.numpy() @ rotation.transpose(0, 2, 1)
    body, dof, offset = 0, 0, 0
    for bodies, _, count in k._tree_sizes:
        t = jt[offset : offset + bodies * count].reshape(bodies, count, 3)
        w = jw[offset : offset + bodies * count].reshape(bodies, count, 3)
        effective = np.einsum("bni,bmi,b->nm", t, t, mass[body : body + bodies])
        effective += np.einsum("bni,bij,bmj->nm", w, world[body : body + bodies], w)
        effective += np.diag(armature[dof : dof + count])
        if not np.isfinite(effective).all() or np.linalg.eigvalsh(effective).min() <= 0:
            return False
        body, dof, offset = body + bodies, dof + count, offset + bodies * count
    return True


def device_positive(k):
    status = wp.zeros(1, dtype=int, device=k.device)
    k.check_inertia(status, 0)
    return not bool(status.numpy()[0])


def modify(k, name):
    """Leave the physical inertia, or make it clearly non-positive definite (none near the boundary)."""
    if name == "negative armature":
        armature = k._armature.numpy()
        armature[0] = -1e3
        k._armature.assign(armature)
    elif name == "massless":
        k.mass.zero_()
        k._local_inertia.zero_()
        k._armature.zero_()
    elif name == "nonfinite mass":
        mass = k.mass.numpy()
        mass[-1] = np.nan
        k.mass.assign(mass)


def test_device_check_matches_host_eigenvalues(test, device):
    for case in specification()["cases"]:
        for dtype in (wp.float64, wp.float32):
            for name in ("physical", "negative armature", "massless", "nonfinite mass"):
                with test.subTest(case=case["id"], dtype=dtype, modification=name):
                    k = component(case, device, dtype)[0]
                    modify(k, name)
                    expected = host_positive(k)
                    test.assertEqual(expected, name == "physical")
                    test.assertEqual(device_positive(k), expected)


def test_every_tree_is_checked(test, device):
    """Packed multi-tree layouts, fixed-base trees and a floating root beside a fixed-base tree: a clearly
    non-positive inertia in any one tree is found, as by the host check, and the physical inertia passes."""
    from newton.tests.test_monolithic_contact_multitree import contact_trees, trees_solver  # noqa: PLC0415
    from newton.tests.test_monolithic_joint_floating_base import floating_chain, make_solver  # noqa: PLC0415

    def fixed_tree(builder):
        base = builder.add_link(mass=0.4, inertia=wp.diag(wp.vec3(1e-3)))
        builder.add_articulation([builder.add_joint_revolute(-1, base, axis=(0, 0, 1), limit_ke=0.0, limit_kd=0.0)])

    scenes = {
        "fixed trees": lambda precision: trees_solver(contact_trees(device), precision=precision),
        "floating and fixed trees": lambda precision: make_solver(floating_chain(device, edit=fixed_tree), precision),
    }
    for name, build in scenes.items():
        for precision in ("fp64", "fp32"):
            with test.subTest(scene=name, precision=precision):
                run = build(precision)
                k = run._kinematics
                test.assertGreater(k.tree_count, 1)
                k.evaluate_state(run.create_state(dt=0.001))
                test.assertTrue(host_positive(k))
                test.assertTrue(device_positive(k))
                saved, starts = k._armature.numpy().copy(), k._tree_dofs.numpy()
                for tree in range(k.tree_count):
                    if starts[tree + 1] == starts[tree]:
                        continue
                    armature = saved.copy()
                    armature[starts[tree]] = -1e3
                    k._armature.assign(armature)
                    test.assertFalse(host_positive(k), tree)
                    test.assertFalse(device_positive(k), tree)
                k._armature.assign(saved)


def test_validate_inertia_reads_once_and_keeps_its_message(test, device):
    k = component(specification()["cases"][0], device, wp.float32)[0]
    numpy_original = wp.array.numpy
    reads = []

    def counted(array, *args, **kwargs):
        reads.append(array)
        return numpy_original(array, *args, **kwargs)

    with patch.object(wp.array, "numpy", counted):
        k.validate_inertia()
    test.assertEqual(len(reads), 1)
    k._armature.fill_(-1e3)
    with test.assertRaisesRegex(ValueError, "Articulation inertia must be positive definite on every free DOF"):
        k.validate_inertia()


class TestMonolithicJointInertiaCheck(unittest.TestCase):
    pass


devices = get_test_devices()
for function in (
    test_device_check_matches_host_eigenvalues,
    test_every_tree_is_checked,
    test_validate_inertia_reads_once_and_keeps_its_message,
):
    add_function_test(TestMonolithicJointInertiaCheck, function.__name__, function, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
