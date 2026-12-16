# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise point-cloud candidate bounds and published-state lifecycle on each device."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.cloth_contact_point_cloud import _finish_query, _query_points
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_contact_point_cloud import _candidate_oracle, _pairs, _scene
from newton.tests.test_monolithic_material_state import snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices


def test_query_counter_limits(test, device):
    """Count beyond int32 without wrapping and publish bounded counts and overflow."""

    def array(values, dtype):
        return wp.array(values, dtype=dtype, device=device)

    x = array(((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0.01, 0.01, 0)), wp.vec3f)
    limit = np.iinfo(np.int32).max
    for initial, capacity in ((0, 0), (0, 1), (0, 4), (limit - 1, 1), (limit + 1, 1)):
        with test.subTest(initial=initial, capacity=capacity):
            total = array((initial,), wp.uint64)
            count = wp.zeros(1, dtype=int, device=device)
            overflow = wp.zeros(1, dtype=int, device=device)
            flags = wp.zeros(1, dtype=int, device=device)
            pairs = wp.full(capacity, -1, dtype=wp.vec2i, device=device)
            wp.launch(
                _query_points,
                2,
                [
                    x,
                    x,
                    x,
                    array(((0, 1, 2),), wp.vec3i),
                    array((0,), int),
                    array((3,), int),
                    array((1,), int),
                    array((0, 0), wp.float32),
                    array((-1, -1), int),
                    array((0,), int),
                    array((-1,), int),
                    wp.float32(1),
                    wp.float32(1),
                    wp.float32(0),
                    wp.float32(0),
                    wp.float32(1.5),
                    True,
                    False,
                    False,
                    pairs,
                    total,
                    flags,
                ],
                device=device,
            )
            test.assertEqual(int(total.numpy()[0]), initial + 2)
            wp.launch(_finish_query, 1, [total, count, overflow, capacity], device=device)
            test.assertEqual(int(count.numpy()[0]), min(initial + 2, capacity))
            test.assertEqual(int(overflow.numpy()[0]), min(max(initial + 2 - capacity, 0), limit))
            if initial:
                np.testing.assert_array_equal(pairs.numpy(), -1)
            else:
                actual = set(map(tuple, pairs.numpy()[: min(2, capacity)]))
                test.assertEqual(len(actual), min(2, capacity))
                test.assertTrue(actual <= {(0, 0), (1, 0)})


def test_self_contact_lifecycle(test, device, *, precision, graph):
    """Publish self forces, replay graphs and continue through a fresh checkpoint owner."""
    _, solver = _scene(self_owner=True, precision=precision, device=device, graph=graph)
    dt = 0.0001
    state = solver.create_state(dt=dt)
    test.assertEqual(state.particle_q.device, device)
    test.assertEqual(state.particle_q.numpy().dtype, np.float32 if precision.value == "fp32" else np.float64)
    contact = solver._cloth_contact
    contact.begin_step(state)
    contact.evaluate(wp.zeros_like(state.particle_q), dt)
    np.testing.assert_array_equal(contact.pool.force.result.numpy(), 0)
    test.assertEqual(float(contact.summary.numpy()[5]), 0)
    # Bend without stretching the reference segments or starting at a sharp crease.
    lengths = np.array([0.015, 0.015, 0.005, 0.015, 0.015])
    angles = np.arange(5) * np.pi / 4
    columns = np.vstack(
        (np.zeros(2), np.cumsum(lengths[:, None] * np.array([np.cos(angles), np.sin(angles)]).T, axis=0))
    )
    state.particle_q.assign([(x, y, z) for x, z in columns for y in (0.0, 0.02)])
    solver.reset_state(state, dt=dt)
    contact.begin_step(state)
    x = state.particle_q.numpy()
    test.assertEqual(_pairs(contact), _candidate_oracle(solver, x, x))

    def step(owner, current):
        previous = owner.last_stats.step_generation if owner.last_stats is not None else 0
        owner.step(current, current, owner.create_control(), dt=dt)
        stats = owner.last_stats
        force = owner.get_contact_forces(current)
        test.assertFalse(stats.rolled_back, stats)
        test.assertTrue(force.force_valid)
        test.assertGreater(force.force_generation, previous)
        test.assertEqual(force.force_generation, stats.step_generation)
        test.assertGreater(owner.get_cloth_contact_diagnostics(current)["self"]["active"], 0)
        test.assertGreater(np.linalg.norm(force.particle_force), 0)

    for _ in range(2):
        step(solver, state)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "cloth.npz"
        solver.save_checkpoint(state, path)
        _, restored_solver = _scene(self_owner=True, precision=precision, device=device, graph=graph)
        restored = restored_solver.create_state(dt=dt)
        restored_solver.load_checkpoint(restored, path)
    for key, value in snapshot(state).items():
        np.testing.assert_array_equal(snapshot(restored)[key], value, err_msg=key)
    step(solver, state)
    step(restored_solver, restored)
    actual = snapshot(restored)
    for key, expected in snapshot(state).items():
        # Diagnostic loads are summed in candidate identity order, so they match bit for bit too.
        np.testing.assert_array_equal(actual[key], expected, err_msg=key)
    if graph:
        for name in ("point_cloud_query", "point_cloud_response"):
            segment = contact.graphs.summary()["segments"][name]
            test.assertGreater(segment["captures"], 0)
            test.assertGreater(segment["replays"], segment["captures"])


def test_candidate_overflow_rollback(test, device, *, precision, graph):
    """Restore every published state and history array when zero or one slot cannot fit the candidates."""
    for capacity in (0, 1):
        with test.subTest(capacity=capacity):
            _, solver = _scene(capacity=capacity, precision=precision, device=device, graph=graph)
            state = solver.create_state(dt=0.001)
            before = snapshot(state)
            solver.step(state, state, solver.create_control(), dt=0.001)
            test.assertEqual(solver.last_stats.status, solver.Status.CONTACT_OVERFLOW)
            test.assertTrue(solver.last_stats.rolled_back)
            counts = solver.last_stats.variational["cloth_contact_counts"]
            test.assertGreater(counts["overflow"], 0)
            test.assertEqual(counts["dropped"], 0)
            for key, value in before.items():
                np.testing.assert_array_equal(snapshot(state)[key], value, err_msg=key)


# Point-cloud pool records read by problem_coordinates; problem_summary reads pool.magnitude.
_POOL_RECORDS = ("count", "support_offsets", "factor_columns", "rounding")


def test_problem_graph_keys_bind_point_cloud_storage(test, device):
    """problem_summary and problem_coordinates pass the point-cloud pool storage they read to the graph key."""
    _, solver = _scene(device=device)
    dt = 0.001
    state = solver.create_state(dt=dt)
    seen = {}
    run = solver._graphs.run

    def record(name, parameters, buffers, execute, **kwargs):
        seen.setdefault(name, set()).update(buffer.ptr for buffer in buffers if buffer is not None)
        return run(name, parameters, buffers, execute, **kwargs)

    with mock.patch.object(solver._graphs, "run", record):
        solver.step(state, state, solver.create_control(), dt=dt)
    test.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
    pool = solver._cloth_contact.pool
    named = {"magnitude": pool.magnitude, **{name: getattr(pool.records, name) for name in _POOL_RECORDS}}
    test.assertTrue(all(array.size for array in named.values()))
    for segment in ("problem_summary", "problem_coordinates"):
        with test.subTest(segment=segment):
            missing = sorted(name for name, array in named.items() if array.ptr not in seen[segment])
            test.assertEqual(missing, [])


def test_problem_graphs_recapture_after_pool_reallocation(test, device, *, precision):
    """Same-layout replacements of the pool storage recapture the problem graphs; graph and eager stay equal."""
    dt = 0.001
    results = {}
    for graph in (False, True):
        _, solver = _scene(precision=precision, device=device, graph=graph)
        state = solver.create_state(dt=dt)
        solver.step(state, state, solver.create_control(), dt=dt)
        pool = solver._cloth_contact.pool
        captured = dict(solver._graphs.captures)
        # Keep the old arrays alive so a stale replay reads them rather than freed memory.
        stale = (pool.magnitude, *(getattr(pool.records, name) for name in _POOL_RECORDS))
        pool.magnitude = wp.clone(pool.magnitude)
        for name in _POOL_RECORDS:
            setattr(pool.records, name, wp.clone(getattr(pool.records, name)))
        # NaN in the old magnitude fails a stale problem_summary replay; a stale problem_coordinates
        # replay is caught by the capture count below and by the graph-key test.
        stale[0].fill_(float("nan"))
        solver.step(state, state, solver.create_control(), dt=dt)
        test.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
        if graph:
            for name in ("problem_summary", "problem_coordinates"):
                with test.subTest(segment=name):
                    test.assertGreater(solver._graphs.captures[name], captured.get(name, 0))
        results[graph] = snapshot(state)
    for key, value in results[False].items():
        np.testing.assert_array_equal(results[True][key], value, err_msg=key)


def test_point_cloud_evaluation_reads_back_once(test, device):
    """One point-cloud evaluation reads one packed status array back to the host."""
    _, solver = _scene(device=device)
    dt = 0.001
    state = solver.create_state(dt=dt)
    solver.step(state, state, solver.create_control(), dt=dt)
    producer = next(p for p in solver._problem.producers if p.name == "cloth_contact")
    array_type = type(state.particle_q)
    original = array_type.numpy
    reads = []

    def counted(array):
        reads.append(array.shape)
        return original(array)

    with mock.patch.object(array_type, "numpy", counted):
        producer.evaluate(solver, state, dt, solver._complete_r, build_tangent=True)
    test.assertEqual(len(reads), 1, reads)


def test_point_cloud_status_selects_the_failure(test, device):
    """Overflow or dropped contacts roll back as CONTACT_OVERFLOW; record flags reject as NONFINITE."""
    _, solver = _scene(device=device)
    dt = 0.001
    state = solver.create_state(dt=dt)
    solver.step(state, state, solver.create_control(), dt=dt)
    producer = next(p for p in solver._problem.producers if p.name == "cloth_contact")
    contact = producer.contact
    for status, expected in (
        ((1, 0, 0), solver.Status.CONTACT_OVERFLOW),
        ((0, 1, 0), solver.Status.CONTACT_OVERFLOW),
        ((0, 0, 1), solver.Status.NONFINITE),
        # Overflow takes precedence over record flags.
        ((1, 0, 1), solver.Status.CONTACT_OVERFLOW),
        ((0, 0, 0), None),
    ):

        def evaluate(steps, dt, status=status):
            contact.pool.status.assign(np.asarray(status, dtype=np.int32))

        with test.subTest(status=status), mock.patch.object(contact, "evaluate", evaluate):
            if expected is None:
                producer.evaluate(solver, state, dt, solver._complete_r, build_tangent=True)
                continue
            with test.assertRaises(_StepFailure) as raised:
                producer.evaluate(solver, state, dt, solver._complete_r, build_tangent=True)
            test.assertEqual(raised.exception.status, expected)


def test_dropped_contacts_roll_back(test, device):
    """A support budget below the candidates' demand drops contacts and rolls the step back."""
    _, solver = _scene(device=device, contact_options={"support_capacity": 1})
    state = solver.create_state(dt=0.001)
    before = snapshot(state)
    solver.step(state, state, solver.create_control(), dt=0.001)
    test.assertEqual(solver.last_stats.status, solver.Status.CONTACT_OVERFLOW)
    test.assertTrue(solver.last_stats.rolled_back)
    overflow, dropped, flags = (int(v) for v in solver._cloth_contact.pool.status.numpy())
    test.assertEqual((overflow, flags), (0, 0))
    test.assertGreater(dropped, 0)
    for key, value in before.items():
        np.testing.assert_array_equal(snapshot(state)[key], value, err_msg=key)


def _box_beside_cloth(device, capacity):
    """A box resting on the ground and a cloth triangle away from it, so that the shape and point-cloud pools
    are both evaluated; ``capacity`` bounds the shape pool."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=builder.ShapeConfig(margin=0.0))
    pose = wp.transform(wp.vec3(0.0, 0.0, 0.049), wp.quat_identity())
    body = builder.add_link(xform=pose)
    builder.add_articulation([builder.add_joint_free(body, parent_xform=pose)])
    cfg = builder.ShapeConfig(density=1000.0, margin=0.0, has_particle_collision=False)
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    first = builder.particle_count
    for x, y in ((-0.02, -0.02), (0.02, -0.02), (0.0, 0.02)):
        builder.add_particle(wp.vec3(x + 2.0, y, 1.0), wp.vec3(0.0), 0.1)
    face = builder.tri_count
    builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0, tri_drag=0, tri_lift=0)
    points = np.asarray(builder.particle_q[first:], dtype=float)
    builder.particle_mass[first:] = [np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) / 6] * 3
    model = builder.finalize(device=device)
    return SolverMonolithic(
        model,
        cloth_inputs=[
            SolverMonolithic.ClothInput(triangle_ids=(face,), bending=(1, 1), thickness=0.01, surface_density=1)
        ],
        cloth_contact={"inter": False, "radius": 1 / 64},
        contact_factor_capacity=capacity,
        mass_mode="lumped",
        friction_velocity_scale=0.01,
        contact_stiffness=1e7,
        use_cuda_graph=False,
    )


def test_shape_drops_are_counted(test, device):
    """Count every shape pool evaluation of a step and its dropped contacts, also when they roll the step back."""
    solver = _box_beside_cloth(device, None)
    state = solver.create_state(dt=0.002)
    solver.step(state, state, solver.create_control(), dt=0.002)
    test.assertEqual(solver.last_stats.status, solver.Status.SUCCESS)
    shape = solver.last_stats.variational["shape_contact_counts"]
    cloth = solver.last_stats.variational["cloth_contact_counts"]
    test.assertEqual(shape["dropped"], 0)
    test.assertGreater(shape["peak_requested"], 1)
    test.assertGreater(shape["evaluations"], 0)
    # Both pools are evaluated at every evaluation of this scene, which has no reference evaluation.
    test.assertEqual(shape["evaluations"], cloth["evaluations"])

    solver = _box_beside_cloth(device, 1)
    state = solver.create_state(dt=0.002)
    before = snapshot(state)
    with test.assertWarns(RuntimeWarning):
        solver.step(state, state, solver.create_control(), dt=0.002)
    test.assertEqual(solver.last_stats.status, solver.Status.CONTACT_OVERFLOW)
    test.assertTrue(solver.last_stats.rolled_back)
    shape = solver.last_stats.variational["shape_contact_counts"]
    test.assertEqual(shape["evaluations"], 1)
    test.assertGreater(shape["dropped"], 0)
    for key, value in before.items():
        np.testing.assert_array_equal(snapshot(state)[key], value, err_msg=key)


class TestPointCloudRuntime(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(TestPointCloudRuntime, "test_query_counter_limits", test_query_counter_limits, devices=devices)
for _test in (
    test_problem_graph_keys_bind_point_cloud_storage,
    test_point_cloud_evaluation_reads_back_once,
    test_point_cloud_status_selects_the_failure,
    test_dropped_contacts_roll_back,
    test_shape_drops_are_counted,
):
    add_function_test(TestPointCloudRuntime, _test.__name__, _test, devices=devices)
for _precision in SolverMonolithic.Precision:
    add_function_test(
        TestPointCloudRuntime,
        f"test_problem_graphs_recapture_after_pool_reallocation_{_precision.value}",
        test_problem_graphs_recapture_after_pool_reallocation,
        devices=[device for device in devices if device.is_cuda],
        precision=_precision,
    )
for _precision in SolverMonolithic.Precision:
    for _graph in (False, True):
        for _test in (test_self_contact_lifecycle, test_candidate_overflow_rollback):
            add_function_test(
                TestPointCloudRuntime,
                f"{_test.__name__}_{_precision.value}_{'graph' if _graph else 'eager'}",
                _test,
                devices=[device for device in devices if not _graph or device.is_cuda],
                precision=_precision,
                graph=_graph,
            )


if __name__ == "__main__":
    unittest.main()
