# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sum the contact forces once, at the publication of a step, exactly as at every evaluation."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_material_state import scene, snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices

DT = 0.002


def layers(device, precision, *, lazy=True, body=False, speed=0.3):
    """Two sheets falling on each other and on the ground, each held at one corner; ``body`` drops a free box on them
    that also reaches the ground beside them."""
    builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
    builder.add_ground_plane()
    inputs = []
    for layer, height in enumerate((0.004, 0.012)):
        first, face = builder.particle_count, builder.tri_count
        for corner, (x, y) in enumerate(((0, 0), (0.03, 0), (0, 0.03), (0.03, 0.03))):
            shares = 2 if corner in (0, 3) else 1
            mass = shares * 0.5 * 0.03**2 / 3 if corner else 0
            velocity = wp.vec3(0.05 * layer, 0, -0.3) if corner else wp.vec3()
            builder.add_particle(wp.vec3(x + 0.004 * layer, y + 0.003 * layer, height), velocity, mass)
        for corners in ((0, 1, 3), (0, 3, 2)):
            builder.add_triangle(*(first + c for c in corners), tri_ke=200, tri_ka=200, tri_kd=0)
        inputs.append(
            SolverMonolithic.ClothInput(
                triangle_ids=(face, face + 1), bending=(1e-4, 1e-4), thickness=1e-3, surface_density=1
            )
        )
    if body:
        pose = wp.transform(wp.vec3(0.032, 0.012, 0.018), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 0.2))
        box = builder.add_body(xform=pose)
        builder.joint_qd[-6:] = (0.02, 0, -speed, 0, 0, 0)
        builder.add_shape_box(box, hx=0.012, hy=0.008, hz=0.004, cfg=builder.ShapeConfig(density=500.0, margin=0.0))
    graph = wp.get_device(device).is_cuda
    solver = SolverMonolithic(
        builder.finalize(device=device),
        cloth_inputs=inputs,
        cloth_contact={"radius": 0.01, "normal_stiffness": 1e3, "candidate_capacity": 512},
        friction_velocity_scale=0.01,
        friction_coefficient=0.3,
        precision=precision,
        newton_max_iterations=40,
        pcg_mode="production",
        use_cuda_graph=graph,
    )
    test_pools = (solver._contact.pool, solver._cloth_contact.pool)
    assert all(pool.lazy_force for pool in test_pools)
    if not lazy:
        # Nor does it keep the evaluation of an accepted trial (test_monolithic_solver_trial_reuse).
        solver._problem._reuse = None
        for pool in test_pools:
            pool.lazy_force = False
    return solver, solver.create_state(dt=DT)


def reductions(pool, counts, name):
    """Count the reductions of a pool's force rows (on the CPU every evaluation runs them; CUDA replays graphs)."""
    reduce = pool._force._reduce

    def counted(*args, **options):
        counts[name] = counts.get(name, 0) + 1
        return reduce(*args, **options)

    return patch.object(pool._force, "_reduce", counted)


def test_published_step_is_bitwise_the_eager_one(test, device):
    """State, forces, summary and support reactions agree bit for bit; the lazy solver sums the forces once a step."""
    for precision in ("fp32", "fp64"):
        records, sums, evaluations = [], [], []
        for lazy in (True, False):
            solver, state = layers(device, precision, lazy=lazy)
            shape, cloth, counts = solver._contact.pool, solver._cloth_contact.pool, {}
            if lazy:
                # The sums' storage holds whatever its last owner left; an evaluation must not judge it.
                for pool in (shape, cloth):
                    pool._force.flags.fill_(4)
                    pool._force.result.fill_(np.nan)
            steps = []
            with reductions(shape, counts, "shape"), reductions(cloth, counts, "cloth"):
                before = solver._cloth_contact.evaluation_generation
                for _ in range(12):
                    solver.step(state, state, solver.create_control(), dt=DT)
                    test.assertTrue(solver.last_stats.converged, solver.last_stats.failure_reason)
                    values = snapshot(state)
                    for sheet, raw in enumerate(solver._variational["cloth_reactions"]):
                        values[f"reaction_{sheet}"] = raw.numpy() if isinstance(raw, wp.array) else np.array(raw)
                    steps.append(values)
                evaluations.append(solver._cloth_contact.evaluation_generation - before)
            records.append(steps)
            sums.append(counts)
        for first, second in zip(*records, strict=True):
            test.assertEqual(set(first), set(second))
            for name, values in first.items():
                np.testing.assert_array_equal(values, second[name], err_msg=f"{precision} {name}")
        last = records[0][-1]
        test.assertGreater(abs(last["history.cloth_contact_particle_force"]).max(), 0)
        test.assertGreater(last["history.cloth_contact_summary"][2], 0)
        test.assertGreater(
            abs(last["history.contact_particle_force"] - last["history.cloth_contact_particle_force"]).max(), 0
        )
        if not wp.get_device(device).is_cuda:
            test.assertEqual(evaluations[0], evaluations[1])
            test.assertGreater(evaluations[0], 24)
            test.assertEqual(sums[0], {"shape": 12, "cloth": 12})
            test.assertEqual(sums[1]["cloth"], evaluations[1])


def test_overflowing_sums_roll_the_step_back(test, device):
    """Finite contributions whose sum overflows, left to the publication, fail that step and publish nothing."""
    huge = 3e38

    def forces(contact):
        # Two contributions to one row.
        records = contact.pool.records
        count = int(records.force_count.numpy()[0])
        rows, values = records.f_rows.numpy()[:count], records.f_values.numpy()
        values[np.flatnonzero(rows == rows[0])[:2]] = huge
        records.f_values.assign(values)

    def loads(solver):
        contact = solver._cloth_contact
        count = int(contact._load_count.numpy()[0])
        channels, values = contact._load_rows.numpy()[:count], contact._loads.numpy()
        values[np.flatnonzero(channels == channels[0])[:2]] = huge
        contact._loads.assign(values)

    def rows(solver):
        # Finite sums of the forces, one of each sign, on top of shell rows of the same size.
        records = solver._cloth_contact.pool.records
        rows, values = records.f_rows.numpy(), np.zeros_like(records.f_values.numpy())
        values[0], values[np.flatnonzero(rows != rows[0])[0]] = huge, -huge
        records.f_values.assign(values)
        solver._cloth_batch.raw.fill_(huge)

    for overflow, message in (
        (lambda solver: forces(solver._contact), "Invalid contact force sums"),
        (lambda solver: forces(solver._cloth_contact), "Invalid cloth contact records"),
        (loads, "Invalid cloth contact diagnostics"),
        (rows, "Final contact force is nonfinite"),
    ):
        solver, state = layers(device, "fp32")
        for _ in range(8):
            solver.step(state, state, solver.create_control(), dt=DT)
            test.assertTrue(solver.last_stats.converged, solver.last_stats.failure_reason)
        before, publish = snapshot(state), solver._problem.publish

        def overflowing(target, solver=solver, overflow=overflow, publish=publish):
            overflow(solver)
            publish(target)

        with test.subTest(message=message), patch.object(solver._problem, "publish", overflowing):
            solver.step(state, state, solver.create_control(), dt=DT)
            test.assertTrue(solver.last_stats.rolled_back)
            test.assertIn(message, solver.last_stats.failure_reason)
            for field, value in before.items():
                np.testing.assert_array_equal(snapshot(state)[field], value, err_msg=field)


def test_forces_belong_to_the_last_evaluation(test, device):
    """Refuse forces of an evaluation without its assembly or still open; a later one replaces the sums."""
    solver, state = layers(device, "fp64")
    solver.step(state, state, solver.create_control(), dt=DT)
    contact, steps = solver._cloth_contact, wp.zeros_like(solver._displacement(solver._accepted))
    contact.begin_step(state)
    contact.evaluate(steps, DT)
    first = contact.pool.force.result.numpy().copy()
    test.assertIs(contact.pool.force, contact.pool._force)
    moved = steps.numpy()
    moved[4:, 2] -= 1e-3
    contact.evaluate(wp.array(moved, dtype=steps.dtype, device=device), DT)
    second, summary = contact.pool.force.result.numpy().copy(), contact.summary.numpy().copy()
    test.assertGreater(abs(second).max(), abs(first).max())
    contact.pool.lazy_force = False
    contact.evaluate(wp.array(moved, dtype=steps.dtype, device=device), DT)
    np.testing.assert_array_equal(contact.pool.force.result.numpy(), second)
    np.testing.assert_array_equal(contact.summary.numpy(), summary)
    contact.pool.lazy_force = True
    contact.evaluate(steps, DT)
    producer = next(p for p in solver._producers if p.name == "cloth_contact")
    with test.assertRaisesRegex(ValueError, "final assembled evaluation"):
        producer.publish(solver, state)
    with patch.object(contact.pool, "_stream_started", True), test.assertRaisesRegex(ValueError, "finished evaluation"):
        _ = contact.pool.force


class TestLazyContactForce(unittest.TestCase):
    def test_scene_with_a_cable_sums_every_evaluation(self):
        """The gauge of a cable reads the contact forces during the solve."""
        _, solver = scene(cables=1)
        self.assertFalse(solver._contact.pool.lazy_force)
        _, solver = scene(cables=0)
        self.assertTrue(solver._contact.pool.lazy_force)


for function in (
    test_published_step_is_bitwise_the_eager_one,
    test_overflowing_sums_roll_the_step_back,
    test_forces_belong_to_the_last_evaluation,
):
    add_function_test(TestLazyContactForce, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
