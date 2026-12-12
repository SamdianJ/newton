# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native bounded contact generation against full geometry and independent C-IE oracles."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.geometry import GeoType
from newton._src.geometry.sdf_texture import TextureSDFData, create_sparse_sdf_textures
from newton._src.solvers.monolithic import contact_batch
from newton._src.solvers.monolithic.contact import ContactStatus
from newton._src.solvers.monolithic.contact_batch import (
    _add_reference,
    _contact_pool_failure,
    _contact_pool_start_flags,
    _ContactBatch,
    _merge_contact_chunk_flags,
    _reference_rows,
)
from newton.solvers.experimental.monolithic import build_smooth_sdf
from newton.tests.test_monolithic_contact_actor_pairs import native_inputs, perturb, physical
from newton.tests.test_monolithic_contact_components import batch_matrix, contact, fixture, state
from newton.tests.test_monolithic_contact_mesh import synthetic
from newton.tests.test_monolithic_contact_precision import native_inputs as precision_inputs
from newton.tests.test_monolithic_solver_actor_contacts import contact_scene, contact_solver, contact_state
from newton.tests.test_monolithic_solver_predictor_fallback import (
    DT,
    first_contact_step,
    impact_configurations,
    impact_solver,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.actor_contact_oracle import fixture_terms
from scripts.monolithic_reference.contact_oracle import evaluate


def test_batch_legacy(test, device):
    """Match the independent oracle when real particle-shape geometry is split across native chunks."""
    for shape in ("plane", "sphere", "box"):
        model, xn = fixture(device, shape)
        obj = contact(model, fixed=True)
        qn, q = np.zeros(2), np.array([0.003, 2e-6])
        x = xn + np.array([1e-6, 2e-6, 1e-6])
        x[0] = xn[0]
        oracle = evaluate(model, q, x, qn, xn, kinds=[shape], mapping=obj.mapping.numpy())
        batch = _ContactBatch(obj, batch_capacity=2, capacity=obj.count * 11, use_cuda_graph=device.is_cuda)
        batch.begin_step(*state(model, xn, qn))
        frozen = batch.start.y.numpy().copy()
        batch.evaluate(*state(model, x, q), dt=0.001)
        test.assertEqual(int(batch.flags.numpy()[0]), 0)
        test.assertEqual(int(batch.pool.records.flags.numpy()[0]), 0)
        np.testing.assert_allclose(batch.pool.energy.result.numpy()[:2], oracle[0].sum(axis=0), rtol=3e-10, atol=1e-15)
        np.testing.assert_allclose(batch.pool.residual.result.numpy(), oracle[1], rtol=3e-10, atol=1e-12)
        np.testing.assert_allclose(batch_matrix(batch), oracle[3], rtol=2e-5, atol=2e-4)
        np.testing.assert_array_equal(batch.start.y.numpy(), frozen)
        test.assertEqual(batch.current.jacobian_q.size, 0)
        test.assertEqual(batch.pool.candidates.factors.shape[0], 2)


def test_box_restart_face(test, device):
    """Rebuild the published FP32 box face at zero slip and reject a genuine crossing."""
    from scripts.monolithic_reference import run_rigid_contact  # noqa: PLC0415
    from scripts.monolithic_reference.articulation_oracle import transform  # noqa: PLC0415

    # First two COM poses at the end of request 56 in the rigid-pile replay.
    poses = np.array(
        [
            [2.54110855e-5, -6.30602472e-6, 0.0497067869, 7.84244839e-5, 0.000360575388, -1.68575627e-6, 1.0],
            [0.0100054527, 4.5138504e-6, 0.138930276, -0.000400314282, -0.000562654575, 0.173648417, 0.984807491],
        ],
        dtype=np.float32,
    )
    _, run = run_rigid_contact.build("rigid-pile", str(device), "fp32")
    state = run.create_state(dt=run_rigid_contact.DT)
    batch = _ContactBatch(run._contact, batch_capacity=run._contact.count, capacity=None, use_cuda_graph=device.is_cuda)
    h = state._monolithic_coupled
    com, rotation = h.rigid_com.numpy().copy(), h.rigid_rotation.numpy().copy()
    # Also check a nearly half-turned source, where the vector part rounds to unit length.
    half_turn = [2.54110855e-5, -6.30602472e-6, 0.049703877, 2.5240277e-4, -5.4897137e-5, 1.0, 1.6857563e-6]
    for key, source_pose in ((34, poses[0].copy()), (32, half_turn)):
        poses[0] = source_pose
        com[:2], rotation[:2] = poses[:, :3], poses[:, 3:]
        h.rigid_rotation.assign(rotation)
        local = run._contact.actor_samples.points[key].astype(float)
        for dz in (0.0, 1e-5):
            com[0, 2] = poses[0, 2] + dz
            h.rigid_com.assign(com)
            args, options = native_inputs(run, state)
            batch.begin_step(*args, **options)
            source, target = (transform(np.r_[com[i], rotation[i]]) for i in (0, 1))
            y = target[:3, :3].T @ ((source @ np.r_[local, 1.0])[:3] - target[:3, 3])
            axis = int(np.argmax(np.abs(y)))
            test.assertEqual(axis, 2 if dz == 0.0 else 1)
            np.testing.assert_array_equal(batch.start.gradient.numpy()[key], -np.eye(3)[axis])
            np.testing.assert_array_equal(batch.start.slip.numpy()[key], 0)
            test.assertAlmostEqual(float(batch.start.distance.numpy()[key]), abs(y[axis]) - 0.04, delta=2e-8)
            dot = batch.start.soft_normal.numpy()[key] @ batch.start.gradient.numpy()[key]
            test.assertEqual(bool(dot > 0), dz > 0)
            if dz == 0:
                test.assertEqual(int(batch.start_flags.numpy()[0]), 0)
                batch.evaluate(*args, dt=run_rigid_contact.DT, **options)
                test.assertEqual(int(batch.flags.numpy()[0]), 0)
                np.testing.assert_array_equal(batch.current.gradient.numpy()[key], -np.eye(3)[axis])
                test.assertEqual(batch.current.distance.numpy()[key], batch.start.distance.numpy()[key])
            else:
                np.testing.assert_array_equal(batch.start_flags.numpy(), [2, key, 4])


def test_batch_actor_pairs(test, device):
    """Generate A-R/R-R/R-T/static contacts from compact metadata, including COM and layout shifts."""
    for kind in ("A-R", "R-R", "R-T", "R-static", "chain"):
        run = contact_solver(contact_scene(device, kind, before=True), permuted=True)
        s = contact_state(run, kind)
        start = physical(s)
        batch = _ContactBatch(
            run._contact, batch_capacity=7, capacity=run._contact.count * 18, use_cuda_graph=device.is_cuda
        )
        inputs, options = native_inputs(run, s)
        batch.begin_step(*inputs, **options)
        direction = np.linspace(-0.2, 0.3, run._layout.scalar_dof_count)
        perturb(run, s, start, direction, 1e-6)
        inputs, options = native_inputs(run, s)
        batch.evaluate(*inputs, dt=0.001, **options)
        test.assertEqual(int(batch.flags.numpy()[0]), 0)
        test.assertEqual(int(batch.pool.records.flags.numpy()[0]), 0)
        expected_energy, expected_r, expected_b = fixture_terms(run.model, run._actors, physical(s), start)
        np.testing.assert_allclose(batch.pool.energy.result.numpy()[:2], expected_energy, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(batch.pool.residual.result.numpy(), expected_r, rtol=1e-8, atol=1e-10)
        test.assertLess(np.linalg.norm(batch_matrix(batch) - expected_b) / max(1, np.linalg.norm(expected_b)), 1e-5)
        pairs = batch.pool.records.pairs.numpy()[: int(batch.pool.records.count.numpy()[0])]
        np.testing.assert_allclose(pairs.sum(axis=1), 0, atol=1e-14)
        # Independent total world-origin force/torque balance, including fixed tet nodes.
        forces = batch.pool.force.result.numpy()
        particle = forces[: 3 * run.model.particle_count].reshape(-1, 3)
        body = forces[3 * run.model.particle_count :].reshape(-1, 6)
        qforce = -batch.pool.residual.result.numpy()
        test.assertTrue(np.isfinite(qforce).all())
        world_force = particle.sum(axis=0) + body[:, :3].sum(axis=0)
        centers = np.zeros((run.model.body_count, 3))
        centers[list(run._articulation_actor.body_indices)] = run._kinematics.com.numpy()
        for index, actor in enumerate(run._rigid.actors):
            centers[actor.body_indices[0]] = s._monolithic_coupled.rigid_com.numpy()[index]
        world_torque = np.cross(s.particle_q.numpy(), particle).sum(axis=0)
        world_torque += (body[:, 3:] + np.cross(centers, body[:, :3])).sum(axis=0)
        identities = batch.pool.records.identities.numpy()[: len(pairs)]
        sources, targets = batch.all_samples.sources.numpy(), batch.all_samples.targets.numpy()
        bodies = run.model.shape_body.numpy()
        for i, key in enumerate(identities):
            for end, shape in enumerate((sources[key], targets[key])):
                if shape >= 0 and bodies[shape] < 0:
                    world_force += pairs[i, end, :3]
                    world_torque += pairs[i, end, 3:]
        test.assertLess(np.linalg.norm(world_force), 1e-8)
        test.assertLess(np.linalg.norm(world_torque), 1e-9)


def test_batch_trial_and_failure(test, device):
    """Keep complete step-start references through activation, capacity drops, hard failure and graph reuse."""
    run = contact_solver(contact_scene(device, "R-static"))
    s = contact_state(run, "R-static")
    batch = _ContactBatch(run._contact, batch_capacity=5, capacity=0, use_cuda_graph=device.is_cuda)
    inputs, options = native_inputs(run, s)
    with test.assertRaises(ValueError):
        batch.evaluate(*inputs, dt=0.001, **options)
    batch.begin_step(*inputs, **options)
    frozen = batch.start.y.numpy().copy()
    for _ in range(3):
        batch.evaluate(*inputs, dt=0.001, **options)
        test.assertEqual(int(batch.flags.numpy()[0]), 0)
        test.assertGreater(int(batch.pool.records.dropped.numpy()[0]), 0)
        test.assertFalse(batch.pool.records.accepted.numpy().any())
    np.testing.assert_array_equal(batch.start.y.numpy(), frozen)
    bad = wp.clone(options["rigid_com"])
    bad.fill_(wp.vec3d(float("nan")))
    batch.evaluate(*inputs, dt=0.001, **{**options, "rigid_com": bad})
    test.assertNotEqual(int(batch.flags.numpy()[0]), 0)
    test.assertNotEqual(int(batch.pool.records.flags.numpy()[0]), 0)
    test.assertFalse(batch.pool.records.accepted.numpy().any())
    batch.evaluate(*inputs, dt=0.001, **options)
    test.assertEqual(int(batch.flags.numpy()[0]), 0)
    if device.is_cuda:
        # Reuse the complete evaluation graph, including all fixed producer chunks.
        test.assertLessEqual(batch.graphs.captures["contact_batch_eval"], 3)
        captures = batch.graphs.captures["contact_batch_eval"]
        run._contact.margins = wp.clone(run._contact.margins)
        batch.evaluate(*inputs, dt=0.001, **options)
        test.assertEqual(batch.graphs.captures["contact_batch_eval"], captures + 1)


def test_batch_precision(test, device):
    """Exercise FP32 geometry, zero/radial slip and finite factors against the FP64 oracle."""
    for shape in ("plane", "sphere", "box"):
        model, xn = fixture(device, shape)
        obj = contact(model, dtype=wp.float32)
        batch = _ContactBatch(obj, batch_capacity=2, capacity=obj.count * 11, use_cuda_graph=device.is_cuda)
        q, xn = np.zeros(2, np.float32), xn.astype(np.float32)
        batch.begin_step(*precision_inputs(model, xn, q, wp.float32))
        for ratio in (0, 1e-10, 0.25, 1, 2, -2, 0):
            x = xn + np.float32(ratio * 1e-5) * np.array([0.6, 0.8, 0], np.float32)
            batch.evaluate(*precision_inputs(model, x, q, wp.float32), dt=0.001)
            test.assertEqual(int(batch.flags.numpy()[0]), 0)
            # The oracle sees the same FP32-rounded coordinates in FP64 arithmetic.
            oracle = evaluate(model, q.astype(float), x.astype(float), q.astype(float), xn.astype(float), kinds=[shape])
            np.testing.assert_allclose(
                batch.pool.energy.result.numpy()[:2], oracle[0].sum(axis=0), atol=2e-5, rtol=1e-3
            )
            np.testing.assert_allclose(batch.pool.residual.result.numpy(), oracle[1], atol=2e-5, rtol=1e-3)
            matrix = batch_matrix(batch)
            test.assertTrue(np.isfinite(matrix).all())
            test.assertLess(np.linalg.norm(matrix - oracle[3]) / max(1, np.linalg.norm(oracle[3])), 1e-3)


def test_batch_new_activation(test, device):
    """Activate initially zero contacts and reject a trial by recomputing the step-start baseline."""
    run = contact_solver(contact_scene(device, "A-R"))
    s = contact_state(run, "A-R")
    accepted = physical(s)
    separated = accepted["com"] + np.array([0.1, 0, 0])
    s._monolithic_coupled.rigid_com.assign(separated)
    batch = _ContactBatch(
        run._contact, batch_capacity=5, capacity=run._contact.count * 12, use_cuda_graph=device.is_cuda
    )
    inputs, options = native_inputs(run, s)
    batch.begin_step(*inputs, **options)
    start = physical(s)
    batch.evaluate(*inputs, dt=0.001, **options)
    baseline = tuple(o.result.numpy().tobytes() for o in (batch.pool.energy, batch.pool.residual, batch.pool.force))
    frozen = batch.start.y.numpy().copy()
    test.assertEqual(int(batch.pool.records.count.numpy()[0]), 0)
    s._monolithic_coupled.rigid_com.assign(accepted["com"])
    inputs, options = native_inputs(run, s)
    batch.evaluate(*inputs, dt=0.001, **options)
    test.assertEqual(int(batch.flags.numpy()[0]), 0)
    test.assertGreater(int(batch.pool.records.count.numpy()[0]), 0)
    _, expected_r, _ = fixture_terms(run.model, run._actors, physical(s), start)
    np.testing.assert_allclose(batch.pool.residual.result.numpy(), expected_r, atol=1e-10, rtol=1e-8)
    np.testing.assert_array_equal(batch.start.y.numpy(), frozen)
    s._monolithic_coupled.rigid_com.assign(separated)
    inputs, options = native_inputs(run, s)
    batch.evaluate(*inputs, dt=0.001, **options)
    test.assertEqual(
        tuple(o.result.numpy().tobytes() for o in (batch.pool.energy, batch.pool.residual, batch.pool.force)),
        baseline,
    )
    np.testing.assert_array_equal(batch.start.y.numpy(), frozen)


def test_batch_mesh(test, device):
    """Keep CUDA texture and C2 actor mesh geometry independent of native chunking."""
    if not device.is_cuda:
        test.skipTest("Mesh SDF textures require CUDA")

    data = synthetic()
    descriptor, coarse, fine = create_sparse_sdf_textures(data, device=device)
    model, xn = fixture(device, "plane")
    model.shape_type.assign(np.array([int(GeoType.MESH)], np.int32))
    model.shape_scale.assign(np.ones((1, 3), np.float32))
    model._shape_sdf_index.assign(np.array([0], np.int32))
    model._texture_sdf_data = wp.array([descriptor], dtype=TextureSDFData, device=device)
    xn[:, 2] -= 0.0003
    obj = contact(model)
    x = xn + np.array([1e-6, 2e-6, 1e-6])
    oracle = evaluate(model, np.zeros(2), x, np.zeros(2), xn, kinds=[data])
    batch = _ContactBatch(obj, batch_capacity=2, capacity=obj.count * 11, use_cuda_graph=True)
    batch.begin_step(*state(model, xn, np.zeros(2)))
    batch.evaluate(*state(model, x, np.zeros(2)), dt=0.001)
    test.assertEqual(int(batch.flags.numpy()[0]), 0)
    np.testing.assert_allclose(batch.pool.residual.result.numpy(), oracle[1], atol=1e-12)
    test.assertIsNotNone(coarse)
    test.assertIsNotNone(fine)
    mesh_model = contact_scene(device, "A-R", mesh=True)
    run = contact_solver(mesh_model, smooth_sdf=build_smooth_sdf(mesh_model))
    s = contact_state(run, "A-R")
    inputs, options = native_inputs(run, s)
    results = []
    for capacity in (7, run._contact.count):
        batch = _ContactBatch(run._contact, batch_capacity=capacity, capacity=None, use_cuda_graph=True)
        batch.begin_step(*inputs, **options)
        batch.evaluate(*inputs, dt=0.001, **options)
        test.assertEqual(int(batch.flags.numpy()[0]), 0)
        results.append(batch.pool.residual.result.numpy().copy())
    test.assertGreater(np.linalg.norm(results[1]), 0)
    np.testing.assert_allclose(results[0], results[1], atol=1e-12, rtol=1e-10)


def test_batch_storage_contract(test, device):
    """Reject bad capacities and state/scratch alias before launch; handle an empty supported set."""
    model, xn = fixture(device, "plane")
    obj = contact(model)
    batch = _ContactBatch(obj, batch_capacity=2, capacity=obj.count * 11)
    inputs = list(state(model, xn, np.zeros(2)))
    backing = batch.pool.candidates.residual
    inputs[0] = wp.array(
        ptr=backing.ptr, dtype=wp.vec3d, shape=(model.particle_count,), capacity=backing.capacity, device=device
    )
    with patch.object(wp, "launch", side_effect=AssertionError("Launch before validating alias")):
        with test.assertRaises(ValueError):
            batch.begin_step(*inputs)
    external = wp.zeros(2 * model.particle_count, dtype=wp.vec3d, device=device)
    inputs[0] = external[::2]
    batch.current.gradient = external[model.particle_count : model.particle_count + 2]
    with patch.object(wp, "launch", side_effect=AssertionError("Launch before validating strided alias")):
        with test.assertRaises(ValueError):
            batch.begin_step(*inputs)
    with patch.object(wp, "array", side_effect=AssertionError("Allocation before validating capacity")):
        for b, c in ((True, 1), (0, 1), (obj.count + 1, 1), (2, -1), (2, True), (2, 2**31)):
            with test.assertRaises(ValueError):
                _ContactBatch(obj, batch_capacity=b, capacity=c)
    model.shape_flags.zero_()
    empty = contact(model)
    batch = _ContactBatch(empty, batch_capacity=0, capacity=0, use_cuda_graph=device.is_cuda)
    inputs = state(model, xn, np.zeros(2))
    batch.begin_step(*inputs)
    batch.evaluate(*inputs, dt=0.001)
    test.assertEqual(int(batch.flags.numpy()[0]), 0)
    test.assertEqual(int(batch.pool.records.count.numpy()[0]), 0)
    test.assertFalse(batch.pool.energy.result.numpy().any())


def test_batch_storage_rebinding(test, device):
    """Reject aliases introduced by workspace rebinding after successful state validation."""
    model, xn = fixture(device, "plane")
    obj = contact(model)
    batch = _ContactBatch(obj, batch_capacity=2, capacity=obj.count * 11, use_cuda_graph=device.is_cuda)
    inputs = list(state(model, xn, np.zeros(2)))
    external = wp.zeros(model.particle_count + 2, dtype=wp.vec3d, device=device)
    inputs[0] = external[2:]
    inputs[0].assign(xn)
    size = wp.types.type_size_in_bytes(wp.vec3d)
    for changed in (
        external[2:4],
        wp.array(ptr=external.ptr, dtype=wp.vec3d, shape=(3,), capacity=external.capacity, device=device),
        wp.array(
            ptr=external.ptr,
            dtype=wp.vec3d,
            shape=(2,),
            strides=(2 * size,),
            capacity=external.capacity,
            device=device,
        ),
        wp.array(ptr=external.ptr, dtype=wp.spatial_vectord, shape=(2,), capacity=external.capacity, device=device),
    ):
        batch.points = external[:2]
        batch.begin_step(*inputs)
        batch.points = changed
        with patch.object(wp, "launch", side_effect=AssertionError("Launch before validating rebound alias")):
            with test.assertRaisesRegex(ValueError, "aliases producer storage"):
                batch.begin_step(*inputs)
        batch.points = external[:2]
        batch.begin_step(*inputs)

    batch.initialize_reference()
    backing = batch.reference_residual
    inputs[0] = wp.array(
        ptr=backing.ptr, dtype=wp.vec3d, shape=(model.particle_count,), capacity=backing.capacity, device=device
    )
    with patch.object(wp, "launch", side_effect=AssertionError("Launch before validating new reference storage")):
        with test.assertRaisesRegex(ValueError, "aliases producer storage"):
            batch.begin_step(*inputs)


def test_reference_graph_submission(test, device):
    """Replay complete references with one submission and no accumulated prior output."""
    run = contact_solver(contact_scene(device, "R-static"))
    current = contact_state(run, "R-static")
    inputs, options = native_inputs(run, current)
    expected = None
    for graph in (False, True) if device.is_cuda else (False,):
        batch = _ContactBatch(run._contact, batch_capacity=5, capacity=0, use_cuda_graph=graph)
        batch.initialize_reference()
        batch.begin_step(*inputs, **options)
        batch.evaluate_reference(*inputs, dt=0.001, **options)
        if expected is None:
            expected = batch.reference_residual.numpy().copy()
        for _ in range(2):
            batch.reference_residual.fill_(float("nan"))
            with patch.object(wp, "capture_launch", wraps=wp.capture_launch) as launch:
                batch.evaluate_reference(*inputs, dt=0.001, **options)
            if graph:
                test.assertEqual(launch.call_count, 1)
            np.testing.assert_array_equal(batch.reference_residual.numpy(), expected)
            test.assertEqual(int(batch.flags.numpy()[0]), 0)


def test_batch_graph_submission(test, device):
    """Use bounded submissions while preserving whole-contact admission across chunks."""
    if not device.is_cuda:
        test.skipTest("CUDA graph submission check")
    run = contact_solver(contact_scene(device, "R-static"))
    current = contact_state(run, "R-static")
    inputs, options = native_inputs(run, current)
    expected = None
    for graph in (False, True):
        batch = _ContactBatch(run._contact, batch_capacity=5, capacity=run._contact.count * 12, use_cuda_graph=graph)
        batch.begin_step(*inputs, **options)
        batch.evaluate(*inputs, dt=0.001, **options)
        if expected is None:
            expected = batch.pool.residual.result.numpy().copy()
        for _ in range(2):
            with patch.object(wp, "capture_launch", wraps=wp.capture_launch) as launch:
                batch.evaluate(*inputs, dt=0.001, **options)
            if graph:
                test.assertEqual(launch.call_count, 2)
            np.testing.assert_array_equal(batch.pool.residual.result.numpy(), expected)
            test.assertEqual(int(batch.flags.numpy()[0]), 0)


def test_batch_failure_identity(test, device):
    """A rejected sample keeps its identity in the batch flags; -1 marks only a failure without one.

    The fast tet impact of the predictor-fallback tests evaluates its inertial prediction, where the
    ``guard`` policy rejects penetrating side-face samples whose outward normal points up (P9e-GND-01).
    """
    for precision, graph in impact_configurations(device):
        with test.subTest(precision=precision, graph=graph):
            model, run = impact_solver(device, precision, graph=graph)
            state, control, _ = first_contact_step(test, model, run)
            batch = run._contact._batch
            evaluate, calls = batch.evaluate, []

            def observe(x, *args, evaluate=evaluate, calls=calls, batch=batch, **kwargs):
                evaluate(x, *args, **kwargs)
                calls.append((x.numpy().astype(np.float64), batch.flags.numpy().tolist()))

            with patch.object(batch, "evaluate", side_effect=observe):
                run.step(state, state, control, dt=DT)
            x, flags = calls[0]
            test.assertEqual(flags[0], int(ContactStatus.INVALID_GEOMETRY))
            key = flags[1]
            test.assertGreaterEqual(key, 0, f"the failure names no sample: {flags}")
            # The prediction reports rejected sample geometry and nothing else.
            test.assertEqual(flags[2], 1 << int(ContactStatus.INVALID_GEOMETRY), f"reported codes: {flags}")
            samples, c = batch.all_samples, batch.contact
            test.assertLess(key, samples.faces.shape[0])
            # The named sample fails the guard: below the plane, with an outward normal pointing up.
            vertices = x[c.triangles.numpy()[int(samples.faces.numpy()[key])]]
            weights = np.full(3, 1.0 / 6.0)
            weights[int(samples.slots.numpy()[key]) % 3] = 2.0 / 3.0
            normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
            if np.dot(normal, vertices.mean(axis=0) - x.mean(axis=0)) < 0.0:
                normal = -normal
            gap = (
                (weights @ vertices)[2]
                - float(c.parameters[4])
                - float(c.margins.numpy()[samples.targets.numpy()[key]])
            )
            test.assertLess(gap, 0.0)
            test.assertGreater(normal[2], 0.0)


UNSET = 2147483647


def test_batch_reported_codes(test, device):
    """Carry every reported code into slot 2 of the batch flags through the merge, pool and reference kernels.

    The largest code alone hides a smaller one: a chunk whose rejected sample geometry (2) sits next to a
    nonfinite sample (1) reports code 2. Slot 2 keeps both, the pool records mark the nonfinite sample
    (bit 4) apart from other sample codes (bit 16), and a pool failure that no sample code reports adds
    bit 64 while keeping a sample identity already merged.
    """
    model, _ = fixture(device, "plane")
    batch = _ContactBatch(contact(model, fixed=True), batch_capacity=2, capacity=0, use_cuda_graph=False)
    records, candidates = batch.pool.records, batch.pool.candidates
    ids = wp.array(np.array([10, 20], dtype=np.uint64), dtype=wp.uint64, device=device)

    def merge(chunk):
        flags = wp.array([0, UNSET, 0], dtype=int, device=device)
        records.flags.zero_()
        wp.launch(
            _merge_contact_chunk_flags,
            1,
            [flags, wp.array(chunk, dtype=int, device=device), ids, records],
            device=device,
        )
        return flags.numpy().tolist(), int(records.flags.numpy()[0])

    def pool_failure(record_bits, flags):
        flags = wp.array(flags, dtype=int, device=device)
        records.flags.assign([record_bits])
        wp.launch(_contact_pool_failure, 1, [flags, records], device=device)
        return flags.numpy().tolist(), record_bits

    def start(flags):
        records.flags.zero_()
        wp.launch(_contact_pool_start_flags, 1, [records, wp.array(flags, dtype=int, device=device)], device=device)
        return flags, int(records.flags.numpy()[0])

    def add_reference(source, status):
        flags = wp.array([0, UNSET, 0], dtype=int, device=device)
        result = wp.zeros(1, dtype=wp.float64, device=device)
        source = wp.array([source], dtype=wp.float64, device=device)
        wp.launch(
            _add_reference, 1, [source, result, wp.array([status], dtype=int, device=device), flags], device=device
        )
        return flags.numpy().tolist(), None

    def reference_rows(energy):
        flags = wp.array([0, UNSET, 0], dtype=int, device=device)
        candidates.count.assign([1])
        candidates.support_counts.zero_()
        values = candidates.energy.numpy()
        values[0] = [energy, 0.0]
        candidates.energy.assign(values)
        rows = wp.zeros(2, dtype=int, device=device)
        identities = wp.zeros(2, dtype=wp.uint64, device=device)
        local = wp.zeros(2, dtype=int, device=device)
        output = wp.zeros(2, dtype=wp.float64, device=device)
        count = wp.zeros(1, dtype=int, device=device)
        wp.launch(
            _reference_rows, (1, 1), [candidates, rows, identities, local, output, count, flags, 0], device=device
        )
        return flags.numpy().tolist(), None

    nonfinite, geometry, uncertified = (1 << 1), (1 << 2), (1 << 5)
    table = (
        # (case, result, expected flags, expected record bits)
        ("merge: geometry hides a nonfinite sample", merge([2, 1, nonfinite | geometry]), [2, 20, 6], 4 | 16),
        ("merge: geometry and uncertified", merge([5, 0, geometry | uncertified]), [5, 10, 36], 16),
        ("merge: nonfinite only", merge([1, 0, nonfinite]), [1, 10, 2], 4),
        ("merge: clean chunk", merge([0, UNSET, 0]), [0, UNSET, 0], 0),
        ("pool: structural record and sample geometry", pool_failure(2 | 16, [2, 20, 4]), [2, 20, 4 | 64], None),
        ("pool: sample geometry only", pool_failure(16, [2, 20, 4]), [2, 20, 4], None),
        ("pool: nonfinite and geometry samples", pool_failure(4 | 16, [2, 20, 6]), [2, 20, 6], None),
        ("pool: overflow counter without a sample", pool_failure(1, [0, UNSET, 0]), [2, -1, 4 | 64], None),
        ("start: geometry hides a nonfinite sample", start([2, 3, nonfinite | geometry]), [2, 3, 6], 4 | 16),
        ("reference: nonfinite sum", add_reference(np.nan, 0), [2, UNSET, nonfinite], None),
        ("reference: failed reduction", add_reference(1.0, 1), [2, UNSET, nonfinite], None),
        ("reference: nonfinite candidate energy", reference_rows(np.inf), [2, UNSET, nonfinite], None),
    )
    for case, (flags, bits), expected, expected_bits in table:
        with test.subTest(case=case):
            test.assertEqual(flags, expected)
            if expected_bits is not None:
                test.assertEqual(bits, expected_bits)


class TestContactBatch(unittest.TestCase):
    def test_nested_storage_intervals(self):
        """Overlapping subviews must retain the outermost end and allow touching boundaries."""
        base = wp.zeros(64, dtype=wp.uint8, device="cpu")
        spans = [(26, 40), (5, 11), (34, 36), (21, 40), (45, 49)]
        for ranges in ([], spans, list(reversed(spans))):
            buffers = [base[lo:hi] for lo, hi in ranges]
            bounds = contact_batch._storage_bounds(buffers)
            for begin in range(54):
                for length in (1, 2, 7, 23):
                    end = begin + length
                    expected = any(begin < hi and lo < end for lo, hi in ranges)
                    self.assertEqual(
                        contact_batch._overlaps_storage(base.ptr + begin, base.ptr + end, bounds), expected
                    )


for _device in get_test_devices():
    for _test in (
        test_batch_graph_submission,
        test_reference_graph_submission,
        test_batch_legacy,
        test_batch_actor_pairs,
        test_box_restart_face,
        test_batch_trial_and_failure,
        test_batch_precision,
        test_batch_new_activation,
        test_batch_mesh,
        test_batch_storage_contract,
        test_batch_storage_rebinding,
        test_batch_failure_identity,
        test_batch_reported_codes,
    ):
        add_function_test(TestContactBatch, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
