# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise independent and repeated box orientation constraints at impact."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import box_activation_kernels as kernels
from newton._src.solvers.monolithic import contact_pipeline, contact_sampling, rigid_pose
from newton._src.solvers.monolithic.box_activation_modes import AreaModes
from newton.tests.test_monolithic_contact_actor_pairs import native_batch, native_inputs
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import run_rigid_contact as scene


def test_zero_rotation_increment(test, device):
    """Keep the original quaternion bits when restarting from an identity step."""
    q = [[0.00040702599648801216, -0.0013594343854036698, 0.17365196870994296, 0.9848060621417556]]
    start = wp.array(q, dtype=wp.quatd, device=device)
    result = wp.empty_like(start)
    identity = wp.array([[0, 0, 0, 1]], dtype=wp.quatd, device=device)
    origin = wp.zeros(1, dtype=wp.vec3d, device=device)
    rows = wp.array([range(6)], dtype=int, device=device)
    direction = wp.zeros(6, dtype=wp.float64, device=device)
    wp.launch(
        rigid_pose._trial,
        1,
        [
            origin,
            identity,
            rows,
            direction,
            wp.float64(0),
            origin,
            start,
            wp.empty_like(origin),
            wp.empty_like(identity),
            wp.empty_like(origin),
            result,
        ],
        device=device,
    )
    np.testing.assert_array_equal(result.numpy(), q)


def impact(device, precision, *, second_pair=None):
    # Start one step before contact with the approach rates from the 2 ms drop.
    cfg = scene.setup("box-pair", str(device), precision)
    lower, upper = cfg["objects"]
    lower.update(pos=[0, 0, 0.049921792], lin_vel=[0, 0, -0.0218844])
    upper.update(pos=[0.01, 0, 0.1417286], lin_vel=[0, 0, -1.05948])
    if second_pair:
        second = deepcopy(cfg["objects"])
        for obj in second:
            obj["pos"][1] += 0.25
            obj["id"] += "_second"
        if second_pair == "side":
            second[0]["rot"][2] = 90
            second[1]["rot"] = [-0.5, 0, 90]
            second[1]["pos"][:2] = [-0.001, 0.2558]
        else:
            second[1]["pos"][0] = 0.00995
        cfg["objects"].extend(second)
    else:
        lower["rot"] = [0, 0, 45]
        upper["pos"][:2] = [0, 0.0058 * np.sqrt(2)]
        upper["rot"] = [-0.5, 0, 45.3]
    with patch.object(scene, "setup", return_value=cfg):
        _, solver = scene.build("box-pair", str(device), precision)
    return solver


def check_activation(test, run, state, groups, *, full=0):
    """Re-query the published pose and neighbors outside the reduced solve."""
    stats = run.last_stats
    test.assertLessEqual(max(g["ratio"] for g in stats.variational["convergence_groups"].values()), 1)
    test.assertTrue(np.all(np.abs(stats.variational["residual"]) <= run._criterion.physical.numpy()))
    directions = [
        row["box_direction_ratio"]
        for row in stats.variational["trials"]
        if row["accepted"] and "box_direction_ratio" in row
    ]
    test.assertTrue(directions)
    test.assertLessEqual(max(directions), 1)
    records = run._contact.pool.records
    pairs = records.pairs.numpy()[: int(records.count.numpy()[0])]
    test.assertGreater(len(pairs), 0)
    np.testing.assert_array_equal(pairs[:, 0], -pairs[:, 1])
    batch = native_batch(run)
    args, options = native_inputs(run, state)
    rotations = options["rigid_rotation"]
    options["rigid_rotation"] = wp.clone(rotations)
    batch.begin_step(*args, **options)
    test.assertEqual(batch.start_flags.numpy()[0], 0)
    faces = batch.start.gradient.numpy().copy()
    gaps = batch.start.distance.numpy() - batch.all_samples.gaps.numpy()
    dots = np.sum(batch.start.soft_normal.numpy() * faces, axis=1)
    samples = batch.all_samples
    test.assertEqual(sum(group["weight"] == 1 for group in groups), full)
    for group in groups:
        test.assertTrue(0 < group["weight"] <= 1)
        test.assertLessEqual(group["dot"], 0)
        mask = (samples.sources.numpy() == group["source"]) & (samples.targets.numpy() == group["target"]) & (gaps < 0)
        for values, key in ((samples.normals.numpy(), "normal"), (faces, "face")):
            code = group[key]
            mask &= np.all(values == np.sign(code) * np.eye(3)[abs(code) - 1], axis=1)
        test.assertEqual(mask.sum(), group["samples"])
        np.testing.assert_array_equal(dots[mask], group["dot"])
        if group["dot"] == 0 or group["weight"] == 1:
            continue
        # A nonzero endpoint needs a positive witness on the same loaded face, one ulp away.
        test.assertGreater(group["neighbor_dot"], 0)
        q = rotations.numpy()
        for k in range(12):
            shape = group["source"] if k < 6 else group["target"]
            body = batch.support.indices.numpy()[run._contact.bodies.numpy()[shape]]
            near = q.copy()
            column = k // 2 % 3
            near[body, column] = np.nextafter(q[body, column], q.dtype.type(2 if k % 2 == 0 else -2))
            options["rigid_rotation"].assign(near)
            batch.begin_step(*args, **options)
            gradient = batch.start.gradient.numpy()[mask]
            result = np.sum(batch.start.soft_normal.numpy()[mask] * gradient, axis=1)
            if (
                np.all(result == group["neighbor_dot"])
                and np.array_equal(gradient, faces[mask])
                and np.all(batch.start.distance.numpy()[mask] < samples.gaps.numpy()[mask])
            ):
                test.assertEqual(batch.start_flags.numpy()[0], 2)
                break
        else:
            test.fail(f"No adjacent positive endpoint for {group}")


def test_crossing_faces(test, device):
    """Four simultaneous violations reduce to two different orientation weights."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            run = impact(device, precision)
            state = run.create_state(dt=scene.DT)
            control = run.create_control()
            nominal = run._contact._batch.all_samples.area.numpy().copy()
            for step in range(3):
                run.step(state, state, control, dt=scene.DT)
                stats = run.last_stats
                test.assertTrue(stats.converged, (step, stats.status, stats.failure_reason))
                test.assertFalse(stats.rolled_back)
                np.testing.assert_array_equal(run._contact._batch.all_samples.area.numpy(), nominal)
                groups = stats.variational.get("box_activation", [])
                if step != 1:
                    test.assertFalse(groups)
                    continue
                test.assertEqual(sorted(g["samples"] for g in groups), [2, 2])
                test.assertEqual({g["face"] for g in groups}, {-1, -2})
                test.assertGreater(abs(groups[0]["weight"] - groups[1]["weight"]), 0.1)
                check_activation(test, run, state, groups)


def test_permuted_faces(test, device):
    """Resolve a two-face guard after cyclically renumbering every P1Q3 triangle."""
    original = contact_sampling._surface_samples

    def cyclic(*args, **kwargs):
        points, normals, area = original(*args, **kwargs)
        order = np.arange(len(area)).reshape(-1, 3)[:, [2, 0, 1]].ravel()
        return points[order], normals[order], area[order]

    with patch.object(contact_sampling, "_surface_samples", cyclic):
        run = impact(device, "fp32")
    state = run.create_state(dt=scene.DT)
    # Native FP32 poses and world rates after 54 steps from rest. Rounding the
    # small ground response away loses the simultaneous guard regression.
    h = state._monolithic_coupled
    h.rigid_com.assign(
        np.array(
            [[7.52846678e-14, -2.85900503e-20, 0.0499217957], [-3.92060915e-19, 0.00820243824, 0.141728595]],
            dtype=np.float32,
        )
    )
    h.rigid_rotation.assign(
        np.array(
            [
                [3.02625031e-13, 7.30600747e-13, 0.382683456, 0.923879564],
                [-0.00402678689, 0.00168031408, 0.385097176, 0.922865748],
            ],
            dtype=np.float32,
        )
    )
    h.rigid_v_com.assign(
        np.array([[4.1636191e-12, -1.46283634e-18, -0.0218842216], [0, 0, -1.05948019]], dtype=np.float32)
    )
    h.rigid_omega.assign(np.array([[2.9259112e-17, 8.33610125e-11, -7.07591622e-20], [0, 0, 0]], dtype=np.float32))
    run._rigid.publish(state)
    run._states.bind(state, dt=scene.DT)
    control = run.create_control()
    for _ in range(2):
        run.step(state, state, control, dt=scene.DT)
        test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
    groups = run.last_stats.variational["box_activation"]
    test.assertEqual([g["samples"] for g in groups], [2, 2])
    test.assertEqual({g["face"] for g in groups}, {-1, -2})
    check_activation(test, run, state, groups)


def test_independent_pairs(test, device):
    """The same local face on two pairs cannot share a single weight."""
    # Make the first failed chunk and the second pair land in different batches.
    with patch.object(contact_pipeline, "CONTACT_BATCH_CAPACITY", 12):
        run = impact(device, "fp32", second_pair="single")
    state = run.create_state(dt=scene.DT)
    control = run.create_control()
    for step in range(4):
        run.step(state, state, control, dt=scene.DT)
        stats = run.last_stats
        test.assertTrue(stats.converged, (step, stats.failure_reason))
        groups = stats.variational.get("box_activation", [])
        if step in (1, 2):
            test.assertEqual([g["samples"] for g in groups], [1, 1])
            test.assertEqual(len({g["face"] for g in groups}), 1)
            test.assertEqual(len({(g["source"], g["target"]) for g in groups}), 2)
            test.assertGreater(abs(groups[0]["weight"] - groups[1]["weight"]), 0.001)
            check_activation(test, run, state, groups)
        else:
            test.assertFalse(groups)


def test_growing_faces(test, device):
    """An additional loaded face first encountered during the reduced solve must participate too."""
    run = impact(device, "fp32", second_pair="side")
    state = run.create_state(dt=scene.DT)
    control = run.create_control()
    for step, sizes in enumerate(([], [1, 2], [1], [])):
        run.step(state, state, control, dt=scene.DT)
        stats = run.last_stats
        test.assertTrue(stats.converged, (step, stats.failure_reason))
        groups = stats.variational.get("box_activation", [])
        test.assertEqual(sorted(g["samples"] for g in groups), sizes)
        if step == 1:
            test.assertEqual(stats.variational["box_activation_attempt"]["extensions"], [(0, 1, 2)])
        if groups:
            test.assertTrue(all(0 < g["weight"] < 1 for g in groups))
            check_activation(test, run, state, groups)


def test_released_face(test, device):
    """An unloaded side must not remove the other pair's active equation."""
    run = impact(device, "fp32", second_pair="side")
    state = run.create_state(dt=scene.DT)
    control = run.create_control()
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged)
    # Separate the two impacts at the start of this step. Keep all native rates.
    com = state._monolithic_coupled.rigid_com
    pose = com.numpy().copy()
    pose[-1, 2] += 0.00075
    com.assign(pose)
    run._rigid.publish(state)
    run._states.bind(state, dt=scene.DT)
    for count in (0, 2):
        run.step(state, state, control, dt=scene.DT)
        test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
        groups = run.last_stats.variational["box_activation"]
        test.assertEqual([g["samples"] for g in groups], [1, count])
        test.assertLess(groups[0]["weight"], 1)
        test.assertEqual(groups[1]["weight"], 1)
        check_activation(test, run, state, groups, full=1)


def shared_impact(device, precision):
    # Two separate shapes of the same moving support. Each upper box reaches two sides.
    cfg = scene.setup("box-pair", str(device), precision)
    lo, hi = cfg["objects"]
    lo.update(pos=[0, 0, 0.049921792], lin_vel=[0, 0, -0.0218844], rot=[0, 0, 45])
    hi.update(lin_vel=[0, 0, -1.05948], rot=[-0.5, 0, 45.3])
    cfg["objects"].append(deepcopy(hi))
    offsets = (-0.125, 0.125)
    for upper, y in zip(cfg["objects"][1:], offsets, strict=True):
        u = y / np.sqrt(2)
        upper.update(id=upper["id"] + str(y), pos=[-u, u + 0.0058 * np.sqrt(2), 0.1417286])
    add = newton.ModelBuilder.add_shape_box

    def add_boxes(builder, body, *, label, **kwargs):
        if body:
            return add(builder, body, label=label, **kwargs)
        for y in offsets:
            tf = wp.transform(wp.vec3(0, y, 0), wp.quat_identity())
            index = add(builder, body, xform=tf, label=label + str(y), **kwargs)
        return index

    with patch.object(scene, "setup", return_value=cfg), patch.object(newton.ModelBuilder, "add_shape_box", add_boxes):
        _, run = scene.build("box-pair", str(device), precision)
    return run


def check_shared_support(test, run):
    state = run.create_state(dt=scene.DT)
    control = run.create_control()
    nominal = run._contact._batch.all_samples.area.numpy().copy()
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged)
    test.assertNotIn("box_activation", run.last_stats.variational)
    # Replay the accepted step at the nominal areas to verify every published wrench.
    batch = native_batch(run)
    args, options = native_inputs(run, state)
    batch.begin_step(*args, **options)
    test.assertEqual(batch.start_flags.numpy()[0], 0)
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
    test.assertFalse(run.last_stats.rolled_back)
    groups = run.last_stats.variational["box_activation"]
    test.assertEqual([g["samples"] for g in groups], [2, 2, 2, 2])
    test.assertEqual(len({g["target"] for g in groups}), 2)
    check_activation(test, run, state, groups)
    args, options = native_inputs(run, state)
    steps = (*(wp.zeros_like(a) for a in batch._derived_steps[:3]), *run._rigid_steps(run._accepted))
    batch.evaluate(*args, **options, steps=steps, dt=scene.DT)
    test.assertEqual(batch.flags.numpy()[0], 0)
    records = run._contact.pool.records
    keys = records.identities.numpy()[: int(records.count.numpy()[0])]
    wrench = records.pairs.numpy()[: len(keys)]
    reference = batch.pool.candidates.pairs.numpy()
    eps = np.finfo(nominal.dtype).eps
    mode = run._box_activation.groups.modes
    # The projected coordinates retain four independent means of log-odds.
    P = mode.mode.numpy()
    tag = mode.tags.numpy()
    test.assertEqual(P.shape, (8, 4))
    np.testing.assert_allclose([P[tag == i].mean(axis=0) for i in range(4)], np.eye(4), rtol=0, atol=32 * eps)
    logits = P @ np.array([g["mean_logit"] for g in groups])
    np.testing.assert_allclose(mode.values.numpy(), 1 / (1 + np.exp(-logits)), rtol=32 * eps, atol=0)
    seen = set()
    for group in groups:
        weights = group["sample_weights"]
        test.assertEqual(len(weights), 2)
        test.assertGreater(abs(weights[0][1] - weights[1][1]), 0.01)
        test.assertAlmostEqual(group["weight"], np.mean([w for _, w in weights]), delta=8 * eps)
        for key, w in weights:
            test.assertTrue(0 < w <= 1)
            seen.add(key)
            test.assertEqual(np.count_nonzero(keys == key), 1)
            expected = reference[key] * w
            scale = np.max(abs(expected))
            test.assertGreater(scale, 0)
            np.testing.assert_allclose(wrench[keys == key][0], expected, rtol=0, atol=16 * eps * scale)
    test.assertEqual(len(seen), 8)
    np.testing.assert_array_equal(run._contact._batch.all_samples.area.numpy(), nominal)
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
    test.assertNotIn("box_activation", run.last_stats.variational)


def test_shared_support(test, device):
    """Eight contacts on four directed faces of a moving base span multiple batches."""
    with patch.object(contact_pipeline, "CONTACT_BATCH_CAPACITY", 12):
        run = shared_impact(device, "fp32")
    check_shared_support(test, run)


def test_shared_support_fp64(test, device):
    """Resolve and release the coupled impact with double precision geometry."""
    check_shared_support(test, shared_impact(device, "fp64"))


def test_changed_support(test, device):
    """Do not transfer a point weight to another face, even with the same group counts."""

    run = shared_impact(device, "fp32")
    state = run.create_state(dt=scene.DT)
    control = run.create_control()
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged)
    before = state._monolithic_coupled.rigid_com.numpy().copy()
    original = AreaModes.create

    def mismatched(solver, g):
        mode = original(solver, g)
        tags = mode.tags.numpy().copy()
        j = np.flatnonzero(tags != tags[0])[0]
        tags[[0, j]] = tags[[j, 0]]
        mode.tags.assign(tags)
        return mode

    with patch.object(AreaModes, "create", mismatched):
        run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.rolled_back)
    test.assertIn("Changed box area mode membership", run.last_stats.failure_reason)
    test.assertNotIn("box_activation", run.last_stats.variational)
    np.testing.assert_array_equal(state._monolithic_coupled.rigid_com.numpy(), before)
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)


def test_unresolved_rolls_back(test, device):
    """Withhold a partially solved contact even under current-iterate publication."""
    run = impact(device, "fp32")
    state = run.create_state(dt=scene.DT)
    control = run.create_control()
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged)
    h = state._monolithic_coupled
    arrays = (h.rigid_com, h.rigid_rotation, h.rigid_v_com, h.rigid_omega, h.contact_body_force, h.force_generation)
    before = [a.numpy().copy() for a in arrays]
    budget = run.newton_max_iterations
    run.newton_max_iterations = 2
    run.step(state, state, control, dt=scene.DT)
    test.assertIn("box_activation_attempt", run.last_stats.variational)
    test.assertEqual(run.last_stats.variational["box_activation_attempt"]["groups"], 2)
    test.assertTrue(run.last_stats.rolled_back)
    test.assertFalse(run.last_stats.converged)
    for arr, value in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(arr.numpy(), value)
    run.newton_max_iterations = budget
    run.step(state, state, control, dt=scene.DT)
    test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
    test.assertEqual(len(run.last_stats.variational["box_activation"]), 2)


def test_singular_faces(test, device):
    """Reject residual rank loss after grouping. A zero diagonal alone still permits a pivot."""
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        pair = kernels.Pair()
        pair.i, pair.j = 0, 1
        direction = np.zeros(12)
        direction[3:5] = [0.5, 0.25]
        failure = wp.empty(1, dtype=int, device=device)
        target = wp.empty(2, dtype=dtype, device=device)
        axes = wp.array([[1, 0, 0], [1, 0, 0]], dtype=vector, device=device)
        members = wp.ones(2, dtype=int, device=device)
        args = [
            wp.array(np.arange(12).reshape(2, 6), dtype=int, device=device),
            wp.array([pair, pair], dtype=kernels.Pair, device=device),
            axes,
            wp.zeros(2, dtype=dtype, device=device),
            members,
            wp.ones(2, dtype=dtype, device=device),
            wp.array(direction, dtype=dtype, device=device),
            wp.array(np.eye(12)[3:5], dtype=dtype, device=device),
            wp.empty((2, 3), dtype=dtype, device=device),
            target,
            2,
            dtype(np.finfo(np.float32 if dtype == wp.float32 else np.float64).eps),
            failure,
            False,
        ]
        wp.launch(kernels.reduce_system, 1, args, device=device)
        test.assertEqual(failure.numpy()[0], 1)
        members.assign(np.asarray([1, 0], dtype=np.int32))
        wp.launch(kernels.reduce_system, 1, args, device=device)
        test.assertEqual(failure.numpy()[0], 0)
        np.testing.assert_array_equal(target.numpy(), [0.5, 1.0])
        members.fill_(1)
        axes.assign(np.asarray([[0, 1, 0], [1, 0, 0]]))
        wp.launch(kernels.reduce_system, 1, args, device=device)
        test.assertEqual(failure.numpy()[0], 0)
        np.testing.assert_array_equal(target.numpy(), [0.5, 0.75])


def test_boundary_certificate(test, device):
    """A tiny negative alignment alone cannot qualify partial support."""
    one = wp.ones(1, dtype=wp.float32, device=device)
    packet = wp.empty(4, dtype=wp.float32, device=device)
    members = wp.ones(1, dtype=int, device=device)
    residual = wp.zeros_like(one)
    offset = 1.0e-20
    for dot, witness, weight, legal in (
        (-offset, 0, 0.5, False),
        (-offset, offset, 0.5, True),
        (offset, offset, 0.5, False),
        (0, -1, 0.5, False),
        (0, 0, 0.5, True),
        (0, 0, 0, False),
        (-0.5, 0, 1, True),
    ):
        values = [wp.full(1, x, dtype=wp.float32, device=device) for x in (dot, weight, witness)]
        wp.launch(
            kernels.assess,
            1,
            [residual, one, one, members, values[0], values[1], 1, packet, values[2]],
            device=device,
        )
        test.assertEqual(bool(packet.numpy()[3]), legal, (dot, witness, weight))


class TestBoxActivation(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_zero_rotation_increment,
        test_crossing_faces,
        test_permuted_faces,
        test_independent_pairs,
        test_growing_faces,
        test_released_face,
        test_shared_support,
        test_shared_support_fp64,
        test_changed_support,
        test_unresolved_rolls_back,
        test_singular_faces,
        test_boundary_certificate,
    ):
        add_function_test(TestBoxActivation, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
