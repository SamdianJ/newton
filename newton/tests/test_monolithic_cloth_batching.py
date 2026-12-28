# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Evaluate several cloths in one batch exactly as each on its own."""

import gc
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.cloth_system import ClothBatch
from newton._src.solvers.monolithic.material_inputs import _shell_geometry
from newton._src.solvers.monolithic.state_checks import CLOTH_ERRORS
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices

DT = 0.004


def sheets(device, precision, sizes=((3, 2), (1, 1), (2, 4))):
    """Wrinkled sheets of different sizes with one held corner each, in a scene of their own solver."""
    builder = newton.ModelBuilder(gravity=(0.3, 0, -9.81))
    generator = np.random.default_rng(3)
    inputs = []
    for index, (nx, ny) in enumerate(sizes):
        first, face = builder.particle_count, builder.tri_count
        grid = [
            (0.1 * i, 0.1 * j, 0.5 * index + 0.01 * generator.random()) for j in range(ny + 1) for i in range(nx + 1)
        ]
        faces = []
        for j in range(ny):
            for i in range(nx):
                a = j * (nx + 1) + i
                faces += [(a, a + 1, a + nx + 2), (a, a + nx + 2, a + nx + 1)]
        points = np.array(grid, dtype=np.float32).astype(float)
        mass = np.zeros(len(points))
        for f in faces:
            area = np.linalg.norm(np.cross(points[f[1]] - points[f[0]], points[f[2]] - points[f[0]])) / 2
            mass[list(f)] += 0.2 * area / 3
        mass[0] = 0
        for point, m in zip(grid, mass, strict=True):
            builder.add_particle(wp.vec3(*point), wp.vec3(), float(m))
        for f in faces:
            builder.add_triangle(
                *(first + k for k in f), tri_ke=50, tri_ka=20 + index, tri_kd=0, tri_drag=0, tri_lift=0
            )
        inputs.append(
            SolverMonolithic.ClothInput(
                triangle_ids=tuple(range(face, face + len(faces))),
                bending=(1e-4, 2e-4 * (index + 1)),
                thickness=1e-3,
                surface_density=0.2,
            )
        )
    solver = SolverMonolithic(
        builder.finalize(device=device),
        cloth_inputs=inputs,
        friction_velocity_scale=0.1,
        precision=precision,
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
    )
    return solver, solver.create_state(dt=DT)


def alone(solver):
    """Each cloth of the solver in a batch of its own."""
    actors = [actor for actor in solver._actors.actors if actor.kind == "cloth"]
    objects = [solver._materials.cloth[actor.source_index] for actor in actors]
    return [
        ClothBatch([obj], [actor], dtype=solver._dtype, device=solver.model.device)
        for obj, actor in zip(objects, actors, strict=True)
    ]


class _Triplets:
    """The one array ``ClothBatch.assemble`` writes."""

    def __init__(self, size, dtype, device):
        self.global_scalar_triplets = self
        self.values = wp.zeros(size, dtype=dtype, device=device)


def test_batch_is_each_cloth_alone(test, device):
    """Energies, residuals, magnitudes and matrix entries of the batch are bitwise those of the separate cloths."""
    for precision in ("fp32", "fp64"):
        solver, state = sheets(device, precision)
        batch, singles = solver._cloth_batch, alone(solver)
        test.assertEqual(len(solver._cloths), 3)
        generator, count = np.random.default_rng(5), solver.model.particle_count
        step = wp.array(1e-3 * generator.normal(size=(count, 3)), dtype=batch.step.dtype, device=device)
        velocity = wp.array(generator.normal(size=(count, 3)), dtype=state.particle_qd.dtype, device=device)
        state.particle_qd.assign(velocity)
        forces = wp.array(1e-3 * generator.normal(size=(count, 3)), dtype=wp.vec3, device=device)
        size = solver._layout.scalar_dof_count
        rows = [wp.zeros(size, dtype=solver._dtype, device=device) for _ in range(2)]
        for item, out in ((batch, rows[0]), *((single, rows[1]) for single in singles)):
            item.begin_step(state, forces)
            item.evaluate(step, solver.model.gravity, DT, out, build_tangent=True)
        test.assertGreater(np.count_nonzero(rows[0].numpy()), 0.9 * size)
        np.testing.assert_array_equal(rows[0].numpy(), rows[1].numpy())
        for block, single in zip(solver._cloths, singles, strict=True):
            for name in ("ids", "rows", "raw", "absolute", "external_energy"):
                np.testing.assert_array_equal(getattr(block, name).numpy(), getattr(single, name).numpy(), err_msg=name)
            for name in ("energy", "residual", "rounding", "tangent", "areas", "materials", "flags"):
                values = getattr(block.objective, name).numpy()
                np.testing.assert_array_equal(values, getattr(single.objective, name).numpy(), err_msg=name)
            test.assertGreater(abs(block.objective.tangent.numpy()).max(), 0)
        matrices = [_Triplets(len(item.triplet_rows), item.dtype, device) for item in (batch, *singles)]
        dt = wp.array([DT], dtype=solver._dtype, device=device)
        for item, matrix in zip((batch, *singles), matrices, strict=True):
            # The triplet route of a scene with mimic joints; the constant slots are compared with it in
            # test_monolithic_linear_cloth_assembly.
            with patch.object(item, "_blocks", None), patch.object(item, "triplet_offset", 0):
                item.assemble(matrix, DT, dt_buffer=dt)
        np.testing.assert_array_equal(
            matrices[0].values.numpy(), np.concatenate([m.values.numpy() for m in matrices[1:]])
        )
        for name in ("triplet_rows", "triplet_columns"):
            np.testing.assert_array_equal(getattr(batch, name), np.concatenate([getattr(s, name) for s in singles]))


def test_only_the_collapsing_cloth_falls_back(test, device):
    """The inertial guess that turns a triangle of one sheet over is dropped for that sheet alone."""
    for precision in ("fp32", "fp64"):
        solver, state = sheets(device, precision)
        velocity = np.zeros((solver.model.particle_count, 3))
        moving, collapsing = (block.ids.numpy() for block in (solver._cloths[0], solver._cloths[1]))
        velocity[moving[1:]] = [0.1, 0.0, 0.2]
        velocity[collapsing[-1]] = [-40.0, -40.0, 0.0]
        state.particle_qd.assign(velocity)
        batch = solver._cloth_batch
        start = wp.zeros(solver.model.particle_count, dtype=batch.step.dtype, device=device)
        step, trial = wp.zeros_like(start), solver.create_state(dt=DT)
        options = {"dt_buffer": wp.array([DT], dtype=solver._dtype, device=device)}
        # The first vertex of each sheet is fixed: it stays on its target whatever the guess.
        held, goal = [block.ids.numpy()[0] for block in solver._cloths], state.particle_q.numpy().copy()
        goal[held] += [1e-3, -2e-3, 0.0]
        target = wp.array(goal, dtype=batch.step.dtype, device=device)
        arguments = (start, state, trial, step, solver._delta, target, 0.0, DT)
        batch.begin_step(state, solver._frozen_force)
        batch.candidate(*arguments, predict=True, **options)
        test.assertGreater(abs(step.numpy()[collapsing[-1]]).max(), 0.1)
        batch.path_status.zero_()
        batch.check_path(state, start, step, batch.path_status)
        np.testing.assert_array_equal(batch.path_status.numpy(), [0, 1, 0])
        batch.candidate(*arguments, fallback=True, **options)
        free = moving[1:]
        expected = velocity[free].astype(solver._numpy_dtype) * solver._numpy_dtype(DT)
        np.testing.assert_allclose(step.numpy()[free], expected, rtol=1e-6)
        np.testing.assert_array_equal(step.numpy()[collapsing[1:]], 0)
        np.testing.assert_array_equal(trial.particle_q.numpy()[held], goal[held])
        test.assertGreater(abs(step.numpy()[held]).min(axis=0)[:2].min(), 0.9e-3)
        # One shared entry collects every sheet.
        batch.candidate(*arguments, predict=True, **options)
        shared = wp.zeros(1, dtype=int, device=device)
        batch.check_path(state, start, step, shared)
        test.assertEqual(shared.numpy()[0], 1)


def test_failure_names_its_cloth(test, device):
    """Only the sheet with a collapsed triangle raises its geometry flag."""
    solver, _ = sheets(device, "fp64")
    batch = solver._cloth_batch
    reference = np.concatenate([block.reference["positions"] for block in solver._cloths])
    corner = solver._cloths[2].vertices.start
    reference[corner + 1] = reference[corner]
    batch.objective.evaluate(wp.array(reference, dtype=batch.objective.vector, device=device))
    np.testing.assert_array_equal(batch.objective.flags.numpy(), [0, 0, 1])
    np.testing.assert_array_equal([block.objective.flags.numpy()[0] for block in solver._cloths], [0, 0, 1])


def host_error(solver, positions):
    """The state error for what the host geometry check of the inputs finds, on one sheet after the other."""
    for obj in solver._materials.cloth:
        faces = {tuple(sorted(face)): index for index, face in enumerate(obj["triangles"])}
        pairs = [
            (face, faces[tuple(sorted((stencil[(edge + 1) % 3], stencil[(edge + 2) % 3], opposite)))])
            for face, stencil in enumerate(obj["stencils"])
            for edge, opposite in enumerate(stencil[3:])
            if opposite >= 0
        ]
        try:
            with np.errstate(all="ignore"):
                areas = _shell_geometry(obj["triangles"], positions.astype(float), np.array(pairs).reshape(-1, 2))
        except ValueError as error:
            words = ("nondegenerate", "ill-conditioned", "antiparallel")
            return CLOTH_ERRORS[next(i for i, word in enumerate(words) if word in str(error))]
        if np.any(areas / obj["areas"] <= 1e-8):
            return "Cloth state has collapsed triangles"
    return None


def test_state_geometry_matches_the_host_check(test, device):
    """The device check of the current shape reports what the host check of the inputs reports, in the same order."""
    for precision in ("fp32", "fp64"):
        solver, state = sheets(device, precision)
        states, reference = solver._states, state.particle_q.numpy()
        first, second, third = (block.ids.numpy() for block in solver._cloths)
        needle, folded, tiny, degenerate, mixed, later = (reference.copy() for _ in range(6))
        # Faces of the unit sheet: (a, b, d) and (a, d, c), sharing the diagonal.
        a, b, c, d = second
        needle[[a, b, c, d]] = [[0, 0, 0.5], [0.1, 0, 0.5], [-1e-10, 0.05, 0.5], [0, 0.1, 0.5]]
        folded[c] = folded[b]
        tiny[second] = tiny[a] + 5e-5 * (tiny[second] - tiny[a])
        degenerate[third[-1]] = degenerate[third[-2]]
        mixed[second], mixed[third] = tiny[second], degenerate[third]
        later[first], later[third] = later[first][::-1], degenerate[third]
        fixed = states._fixed_positions.numpy()
        for positions, error in (
            (reference, None),
            (needle, 1),
            (folded, 2),
            (tiny, 3),
            (degenerate, 0),
            # The first sheet with an error reports.
            (mixed, 3),
            (later, 0),
        ):
            expected = None if error is None else CLOTH_ERRORS[error]
            state.particle_q.assign(positions)
            state._monolithic_coupled.bound_x.assign(positions)
            states._fixed_positions.assign(positions[states._fixed_ids.numpy()])
            with test.subTest(precision=precision, expected=expected):
                test.assertEqual(host_error(solver, positions), expected)
                if expected is None:
                    states.validate(state)
                else:
                    with test.assertRaisesRegex(ValueError, expected):
                        states.validate(state)
        states._fixed_positions.assign(fixed)


def test_state_geometry_limits(test, device):
    """The limits hold in FP64 on the stored positions, also where the solver precision cannot resolve them."""
    for precision in ("fp32", "fp64"):
        solver, state = sheets(device, precision)
        states, reference = solver._states, state.particle_q.numpy()
        a, b, c, d = solver._cloths[1].ids.numpy()
        fixed = states._fixed_positions.numpy()
        # A flat sheet whose first triangle has two sides of 0.1: the sine of its narrow angle and its area over the
        # reference area are both height / 0.1, against the limit 1e-8.
        cases = [
            (f"height {height}", [[0, 0, 0], [0.1, -height, 0], [0, 0.1, 0], [0.1, 0, 0]], error)
            for height, error in ((2e-9, None), (0.5e-9, 1))
        ]
        # Every coordinate is exact in FP32 and the sine is 1.19e-8, but the two products of the triangle's area round
        # to one FP32 value: only FP64 tells it from a collapsed one.
        one = 2**23
        b_, d_ = (np.array(v) * 2.0**-26 for v in ((one + 1, one, 0), (1.25 * one + 1, 1.25 * one, 0)))
        narrow, wide = np.float32(b_), np.float32(d_)
        test.assertEqual(narrow[0] * wide[1], narrow[1] * wide[0])
        test.assertGreater((b_[0] * d_[1] - b_[1] * d_[0]) / np.linalg.norm(b_) / np.linalg.norm(d_), 1e-8)
        cases.append(("FP32 cannot resolve", [[0, 0, 0], b_, [0, 0.1, 0], d_], None))
        for name, corners, error in cases:
            positions = reference.copy()
            positions[[a, b, c, d]] = corners
            state.particle_q.assign(positions)
            state._monolithic_coupled.bound_x.assign(positions)
            states._fixed_positions.assign(positions[states._fixed_ids.numpy()])
            with test.subTest(precision=precision, name=name):
                if error is None:
                    states.validate(state)
                else:
                    with test.assertRaisesRegex(ValueError, CLOTH_ERRORS[error]):
                        states.validate(state)
        states._fixed_positions.assign(fixed)


def test_state_check_reads_once(test, device):
    """A scene with cloth and no cable validates a state with one read of the device."""
    solver, state = sheets(device, "fp32")
    checks = solver._states._checks
    with patch.object(checks, "run", wraps=checks.run) as run:
        solver._states.validate(state)
    test.assertEqual(run.call_count, 1)


class TestClothBatching(unittest.TestCase):
    def test_only_the_first_producer_launches(self):
        """Every cloth keeps its name, rows and bindings; one producer runs the phases of all."""
        solver, _ = sheets("cpu", "fp64")
        cloths = [p for p in solver._producers if p.name.startswith("cloth_")]
        self.assertEqual([p.name for p in cloths], ["cloth_0", "cloth_1", "cloth_2"])
        self.assertEqual([p.launches for p in cloths], [True, False, False])
        self.assertEqual([p for p in solver._problem.owners if p in cloths], cloths[:1])
        for producer, block in zip(cloths, solver._cloths, strict=True):
            self.assertEqual(sorted(producer.rows), sorted(block.rows_host[block.rows_host >= 0]))
            self.assertIs(producer.energies[0][0], block.objective)

    def test_maps_say_which_entry_goes_where(self):
        """Each coordinate gathers its places in the faces in their order; each entry of a face or an inertia between
        free coordinates has its place in the matrix."""
        solver, _ = sheets("cpu", "fp64")
        batch = solver._cloth_batch
        rows, offsets, entries = (a.numpy() for a in (batch.rows, batch.offsets, batch.entries))
        stencils = batch.objective.stencils.numpy()
        corners = [(f, k, vertex) for f, stencil in enumerate(stencils) for k, vertex in enumerate(stencil)]
        self.assertTrue((stencils < 0).any() and (rows < 0).any())
        self.assertEqual(len(offsets), len(rows) + 1)
        for row in range(len(rows)):
            places = [18 * f + 3 * k + row % 3 for f, k, vertex in corners if vertex == row // 3]
            self.assertEqual(entries[offsets[row] : offsets[row + 1]].tolist(), places)
        wanted = {(int(row), int(row), -(i // 3) - 1) for i, row in enumerate(rows) if row >= 0}
        for f, stencil in enumerate(stencils):
            local = [int(rows[3 * v + axis]) if v >= 0 else -1 for v in stencil for axis in range(3)]
            wanted |= {
                (r, c, 324 * f + 18 * a + b) for a, r in enumerate(local) for b, c in enumerate(local) if min(r, c) >= 0
            }
        found = list(
            zip(
                *(np.asarray(a).tolist() for a in (batch.triplet_rows, batch.triplet_columns)),
                batch.tangent_entries.numpy().tolist(),
                strict=True,
            )
        )
        self.assertEqual(len(found), len(wanted))
        self.assertEqual(set(found), wanted)

    def test_dropped_solver_frees_the_batch(self):
        """The sheets refer to the batch, not the batch to them: no cycle keeps the arrays alive."""
        solver, state = sheets("cpu", "fp64")
        reference = weakref.ref(solver._cloth_batch)
        gc.collect()
        gc.disable()
        try:
            del solver, state
            self.assertIsNone(reference())
        finally:
            gc.enable()


for function in (
    test_batch_is_each_cloth_alone,
    test_only_the_collapsing_cloth_falls_back,
    test_failure_names_its_cloth,
    test_state_geometry_matches_the_host_check,
    test_state_geometry_limits,
    test_state_check_reads_once,
):
    add_function_test(TestClothBatching, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
