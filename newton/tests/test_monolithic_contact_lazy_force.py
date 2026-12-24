# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sum the contact forces once, at the publication of a step, exactly as at every evaluation."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import producers
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_material_state import scene, snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices

DT = 0.002


def layers(device, precision, *, lazy=True):
    """Two sheets falling on each other and on the ground, each held at one corner."""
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


def test_force_sum_error_rolls_the_step_back(test, device):
    """An error of the sums a step left to its publication fails that step and publishes nothing."""
    for name, message in (("_contact", "Invalid contact force sums"), ("_cloth_contact", "Invalid cloth contact")):
        solver, state = layers(device, "fp32")
        solver.step(state, state, solver.create_control(), dt=DT)
        test.assertTrue(solver.last_stats.converged, solver.last_stats.failure_reason)
        before = snapshot(state)
        judge = producers._judge_deferred
        pool = getattr(solver, name).pool

        def failing(solver, flags, message, pool=pool, judge=judge):
            if flags is pool._force.flags:
                flags = wp.full(1, 4, dtype=int, device=flags.device)
            judge(solver, flags, message)

        with patch.object(producers, "_judge_deferred", failing):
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
    test_force_sum_error_rolls_the_step_back,
    test_forces_belong_to_the_last_evaluation,
):
    add_function_test(TestLazyContactForce, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
