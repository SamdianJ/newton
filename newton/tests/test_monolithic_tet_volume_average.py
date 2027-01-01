# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Volume change averaged over the vertices (``tet_volume_average``) against an independent NumPy oracle.

Energy, forces and tangent of small blocks with one or two materials and fixed vertices, the compliance of a
nearly incompressible slab, the products of the part outside the assembled matrix, and whole steps of the
twisting beam: every preconditioner, CUDA graphs, checkpoints and refused options.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.config import MonolithicConfig
from newton._src.solvers.monolithic.solver_monolithic import SolverMonolithic
from newton._src.solvers.monolithic.tet_assembly import (
    TetScatterBuffers,
    assemble_tet_residual_tangent,
    build_tet_triplet_pattern,
    create_tet_assembly_workspace,
)
from newton._src.solvers.monolithic.tet_precision import TetObjective
from newton._src.solvers.monolithic.tet_volume import VolumeOperator
from newton.tests.test_monolithic_tet_multibody import make_solver, tet_builder
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tactile_layer_scenes import gel_slab
from scripts.monolithic_reference.tet_oracle import TetOracle, cofactor
from scripts.monolithic_reference.tet_stress_scenes import lame, soft_mesh_builder, tet_volumes, twisting_beam

YOUNG, POISSON, DENSITY, DT = 5e5, 0.49, 1000.0, 0.01
SMITH = "smith_log_stabilized"


def block(device, *, cells=2, layers=2, size=2e-3, fixed=False, split=False, gravity=(0.0, 0.0, 0.0), even=False):
    """A slab of ``cells x cells x layers`` cubes of edge ``size`` [m]; ``split`` softens the half x < 0.

    The rest vertices are shifted, so that the volumes of the tets at a vertex differ and a weight matters; an
    ``even`` slab keeps its cubes."""
    half = 0.5 * cells * size
    points, tets = gel_slab(
        {"cell_m": size, "fine_half_width_m": half, "growth": 1.5, "half_width_m": half, "thickness_m": layers * size},
        layers,
    )
    soft_half = points[tets, 0].mean(axis=1) < 0
    held = points[:, 2] < points[:, 2].min() + 1e-9 if fixed else np.zeros(len(points), dtype=bool)
    if not even:
        points = points + 0.15 * size * np.random.default_rng(7).uniform(-1, 1, points.shape)
        points = points.astype(np.float32).astype(np.float64)
    mu, lam = lame(YOUNG, POISSON)
    builder = soft_mesh_builder(points, tets, density=DENSITY, mu=mu, lam=lam, gravity=gravity)
    if split:
        for e in np.flatnonzero(soft_half):
            builder.tet_materials[e] = (*lame(0.3 * YOUNG, 0.45), 0.0)
    mass = np.bincount(tets.ravel(), np.repeat(DENSITY * tet_volumes(points, tets) / 4, 4))
    builder.particle_mass[:] = np.where(held, 0.0, mass).tolist()
    return builder.finalize(device=device), points, tets, held


def deformed(points, held, *, amplitude=0.06, seed=3):
    """Vertices moved by a part of the edge length, so that neighboring elements swell and shrink."""
    rng = np.random.default_rng(seed)
    edge = 2e-3
    out = points @ np.array([[1.05, 0.04, 0], [0.01, 0.97, 0.03], [0, 0, 1.02]]).T
    out += amplitude * edge * rng.uniform(-1, 1, points.shape)
    out[held] = points[held]
    return out


def objective(model, dtype=wp.float64, *, average=True, mass_mode="consistent"):
    density = wp.full(model.tet_count, DENSITY, device=model.device) if mass_mode == "consistent" else None
    return TetObjective(
        model, material_model=SMITH, mass_mode=mass_mode, density=density, dtype=dtype, volume_average=average
    )


def evaluate(obj, positions, initial, *, dt=DT, displacement=None):
    """Evaluate at ``positions`` from rest at ``initial``; returns (parts, residual, absolute) in FP64."""
    model, vector = obj.model, obj.vector
    x, xn = (wp.array(a, dtype=vector, device=model.device) for a in (positions, initial))
    forces = wp.full(model.particle_count, wp.vec3(2e-4), dtype=wp.vec3, device=model.device)
    if displacement is not None:
        displacement = wp.array(displacement, dtype=vector, device=model.device)
    obj.evaluate(x, xn, wp.zeros_like(xn), forces, model.gravity, dt=dt, displacement=displacement)
    return tuple(a.numpy().astype(np.float64) for a in (obj.parts, obj.residual, obj.absolute))


def tangent(obj, positions, initial, *, dt=DT, project=True):
    """Assemble at ``positions``; returns (dense assembled part, volume operator, assembly residual, workspace).

    Without ``project`` the element blocks are the derivatives of the element forces."""
    model, device = obj.model, obj.model.device
    scalar, matrix = (wp.float64, wp.mat33d) if obj.dtype == wp.float64 else (wp.float32, wp.mat33)
    pattern = build_tet_triplet_pattern(model.tet_indices.numpy(), obj.mapping.numpy(), x_dof_start=0)
    operator = None if obj.volume is None else VolumeOperator(obj.volume, first_row=0, size=3 * obj.ids.size)
    workspace = create_tet_assembly_workspace(
        pattern,
        tet_count=model.tet_count,
        device=device,
        physics=obj.physics,
        dtype=scalar,
        volume_operator=operator,
        keep_blocks=not project,
    )
    scatter = TetScatterBuffers(
        wp.empty(len(pattern.ax_rows), dtype=matrix, device=device),
        wp.empty(len(pattern.global_rows), dtype=scalar, device=device),
    )
    residual = wp.empty(obj.ids.size, dtype=obj.vector, device=device)
    x, xn = (wp.array(a, dtype=obj.vector, device=device) for a in (positions, initial))
    assemble_tet_residual_tangent(
        model,
        candidate_particle_q=x,
        particle_q_n=xn,
        particle_qd_n=wp.zeros_like(xn),
        frozen_particle_f=wp.full(model.particle_count, wp.vec3(2e-4), dtype=wp.vec3, device=device),
        dynamic_particle_ids=obj.ids,
        particle_to_dynamic=obj.mapping,
        residual_x=residual,
        dt=dt,
        min_det_f_guard=0.2,
        workspace=workspace,
        scatter=scatter,
        project=project,
    )
    dense, owner = np.zeros((3 * obj.ids.size,) * 2), np.zeros((3 * obj.ids.size,) * 2)
    np.add.at(dense, (pattern.global_rows, pattern.global_columns), scatter.global_values.numpy())
    for row, col, value in zip(pattern.ax_rows, pattern.ax_columns, scatter.ax_values.numpy(), strict=True):
        owner[3 * row : 3 * row + 3, 3 * col : 3 * col + 3] += value
    np.testing.assert_array_equal(owner, dense)
    return dense, operator, residual.numpy().astype(np.float64), workspace


def oracle_of(obj, model):
    return TetOracle(model, obj.physics, volume_average=obj.volume is not None)


def reference(obj, positions, initial, *, dt=DT, project=False):
    model = obj.model
    return oracle_of(obj, model).evaluate(
        positions,
        initial,
        np.zeros_like(initial),
        model.gravity.numpy()[-1].astype(float),
        np.full_like(initial, np.float32(2e-4)),
        float(np.float64(dt) if obj.dtype == wp.float64 else np.float32(dt)),
        project=project,
    )


def test_energy_and_forces(test, device):
    """Both precisions, one and two materials, free and held vertices, against the oracle."""
    for split, fixed, dtype in ((False, True, wp.float64), (True, False, wp.float64), (True, True, wp.float32)):
        with test.subTest(split=split, fixed=fixed, dtype=dtype):
            model, points, _, held = block(device, split=split, fixed=fixed, gravity=(1, -2, -9.81))
            obj = objective(model, dtype, mass_mode="lumped" if split and not fixed else "consistent")
            initial = model.particle_q.numpy().astype(np.float64)
            positions = deformed(points, held).astype(np.float32).astype(np.float64)
            positions[held] = initial[held]
            parts, residual, _ = evaluate(obj, positions, initial)
            test.assertEqual(int(obj.flags.numpy()[0]), 0)
            expected, expected_residual, _ = reference(obj, positions, initial)
            # The elements' modulus is rounded to FP32: about 1e-8 mu lies in the elements instead of the averages.
            rtol = 3e-9 if dtype == wp.float64 else 2e-4
            np.testing.assert_allclose(parts, [expected[0], expected[1], sum(expected[2:])], rtol=rtol, atol=1e-15)
            scale = np.abs(expected_residual).max()
            np.testing.assert_allclose(residual.ravel(), expected_residual, rtol=0, atol=rtol * scale)
            # The average differs from the element values here: the element form gives another energy.
            plain = evaluate(objective(model, dtype, average=False), positions, initial)[0]
            test.assertLess(parts[1], 0.9 * plain[1])


def test_residual_is_the_energy_gradient(test, device):
    model, points, _, held = block(device, split=True, fixed=True)
    obj = objective(model)
    initial = model.particle_q.numpy().astype(np.float64)
    positions = deformed(points, held)
    residual = evaluate(obj, positions, initial)[1].ravel()
    rng = np.random.default_rng(0)
    for _ in range(4):
        direction = np.where(held[:, None], 0.0, rng.standard_normal(points.shape))
        h = 1e-8
        energy = [evaluate(obj, positions + s * h * direction, initial)[0].sum() for s in (1, -1)]
        slope = float(residual @ direction[~held].ravel())
        test.assertAlmostEqual((energy[0] - energy[1]) / (2 * h) / slope, 1.0, delta=1e-6)


def test_tangent(test, device):
    """The assembled part plus the operator is the oracle's tangent. At rest and under tension no element Hessian is
    clamped, and it is the residual's derivative; elements left without the bulk modulus only just allow that."""
    for split, dtype in ((False, wp.float64), (True, wp.float64), (True, wp.float32)):
        with test.subTest(split=split, dtype=dtype):
            model, points, _, held = block(device, split=split, fixed=True)
            obj = objective(model, dtype)
            initial = model.particle_q.numpy().astype(np.float64)
            positions = deformed(points, held).astype(np.float32).astype(np.float64)
            positions[held] = initial[held]
            assembled, operator, residual, workspace = tangent(obj, positions, initial)
            test.assertEqual(int(workspace.failure_flags.numpy()[0]), 0)
            expected, expected_residual, _ = reference(obj, positions, initial)
            matrix = reference(obj, positions, initial, project=True)[2]
            rtol = 3e-9 if dtype == wp.float64 else 1e-4
            np.testing.assert_allclose(assembled + operator.dense(), matrix, rtol=0, atol=rtol * np.abs(matrix).max())
            np.testing.assert_allclose(
                residual.ravel(), expected_residual, rtol=0, atol=rtol * np.abs(expected_residual).max()
            )
            np.testing.assert_allclose(workspace.tet_energy.numpy().astype(float).sum(), expected[1], rtol=rtol)
            # Vertices that share no element are coupled only outside the assembled matrix.
            test.assertGreater(np.count_nonzero((assembled == 0) & (np.abs(matrix) > 1e-6 * np.abs(matrix).max())), 0)
    model, points, _, held = block(device, split=True, fixed=True)
    obj = objective(model)
    initial = model.particle_q.numpy().astype(np.float64)
    direction = np.where(held[:, None], 0.0, np.random.default_rng(1).standard_normal(points.shape))
    h = 1e-9
    for name, stretch in (("rest", (1.0, 1.0, 1.0)), ("tension", (1.008, 1.006, 1.004))):
        with test.subTest(name):
            positions = points @ np.diag(stretch)
            positions[held] = initial[held]
            assembled, operator, _, _ = tangent(obj, positions, initial)
            change = [evaluate(obj, positions + s * h * direction, initial)[1] for s in (1, -1)]
            derivative = ((change[0] - change[1]) / (2 * h)).ravel()
            exact = reference(obj, positions, initial)[2] @ direction[~held].ravel()
            np.testing.assert_allclose(derivative, exact, rtol=0, atol=1e-5 * np.abs(exact).max())
            product = (assembled + operator.dense()) @ direction[~held].ravel()
            np.testing.assert_allclose(product, exact, rtol=0, atol=3e-7 * np.abs(exact).max())


def test_operator_products(test, device):
    """The scaled product and its magnitude equal the dense matrix; a disabled product changes nothing."""
    for dtype, rtol in ((wp.float64, 1e-12), (wp.float32, 2e-5)):
        with test.subTest(dtype=dtype):
            model, points, _, held = block(device, split=True, fixed=True)
            obj = objective(model, dtype)
            initial = model.particle_q.numpy().astype(np.float64)
            operator = tangent(obj, deformed(points, held), initial)[1]
            dense, rng = operator.dense(), np.random.default_rng(2)
            vectors = rng.standard_normal((3, operator.size))
            x, out, magnitude = (wp.array(v, dtype=dtype, device=device) for v in vectors)
            scale_host = rng.uniform(0.5, 2.0, operator.size).astype(np.float32)
            scale = wp.array(scale_host, dtype=dtype, device=device)
            off = wp.zeros(1, dtype=int, device=device)
            operator.add_product(x, scale, out, magnitude=magnitude, active=off)
            for array, before in ((out, vectors[1]), (magnitude, vectors[2])):
                np.testing.assert_allclose(array.numpy(), before, rtol=1e-7)
            operator.add_product(x, scale, out, magnitude=magnitude)
            expected = vectors[1] + scale_host * (dense @ (scale_host * vectors[0]))
            limit = rtol * np.abs(expected).max()
            np.testing.assert_allclose(out.numpy(), expected, rtol=0, atol=limit)
            # The magnitude sums |c| |c^T| vertex by vertex: at least |K| |x|, and it covers the product.
            least = vectors[2] + scale_host * (np.abs(dense) @ np.abs(scale_host * vectors[0]))
            test.assertTrue(np.all(magnitude.numpy() >= least - limit))
            total = wp.zeros(operator.size, dtype=dtype, device=device)
            operator.add_abs_coordinates(wp.array(np.abs(vectors[0]), dtype=dtype, device=device), total)
            test.assertTrue(np.all(total.numpy() >= np.abs(dense) @ np.abs(vectors[0]) - limit))
            test.assertEqual(int(operator.error.numpy()[0]), 0)


def test_rigid_motion_and_uniform_strain(test, device):
    """A turned block carries no force; under one deformation gradient the averages change nothing."""
    model, points, _, _ = block(device)
    axis = np.ones(3) / np.sqrt(3.0)
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rotation = np.eye(3) + np.sin(0.7) * k + (1 - np.cos(0.7)) * k @ k
    turned = points @ rotation.T + np.array([0.02, -0.01, 0.03])
    strained = points @ (rotation @ np.array([[1.08, 0.05, 0], [0, 0.95, 0.02], [0, 0, 1.01]])).T
    results = {}
    for average in (False, True):
        obj = objective(model, average=average)
        # At rest in the moved place: no inertia, only the loads.
        parts, residual, _ = evaluate(obj, turned, turned)
        test.assertLess(abs(parts[1]), 1e-9)
        # FP32 rest poses against FP64 positions leave a strain of about one FP32 roundoff on faces of 4 mm^2.
        noise = 2 * lame(YOUNG, POISSON)[1] * float(np.finfo(np.float32).eps) * 4e-6
        np.testing.assert_allclose(residual, np.full_like(residual, -np.float32(2e-4)), rtol=0, atol=noise)
        results[average] = evaluate(obj, strained, strained)
    test.assertGreater(results[True][0][1], 1e-7)
    np.testing.assert_allclose(results[True][0], results[False][0], rtol=1e-6)
    # The FP32 rest poses give each element its own deformation gradient to one roundoff.
    np.testing.assert_allclose(results[True][1], results[False][1], atol=1e-5 * np.abs(results[False][1]).max())


def averaged_operands(oracle, x):
    """Per vertex the averaged stress forces of its elements summed without their signs."""
    averages, out = oracle.volume_averages(x), np.zeros_like(x)
    for ids, pose, (mu, lam) in zip(oracle.indices, oracle.poses, oracle.materials[:, :2], strict=True):
        f = (x[ids[1:]] - x[ids[0]]).T @ pose
        mean = np.mean([averages[(vertex, mu, lam)][1] for vertex in ids])
        stress = abs((lam + 2 * mu / 3) * mean) * np.abs(cofactor(f)[0])
        gradients = np.vstack((-pose.sum(axis=0), pose))
        out[ids] += np.abs(gradients) @ stress.T / (6 * np.linalg.det(pose))
    return out


def test_rounding_covers_float32(test, device):
    """The FP32 residual varies between nearby iterates by less than 32 roundoffs of its magnitude.

    The magnitude counts the averaged stress, at least its forces summed without their signs. It is no looser than
    that of the element form: of its size, near rest (where it counts the terms the averages cancel from) as well.
    """
    model, points, _, held = block(device, fixed=True)
    c, s = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    turned = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    objectives = {dtype: objective(model, dtype, mass_mode="lumped") for dtype in (wp.float32, wp.float64)}
    element_form = objective(model, wp.float32, mass_mode="lumped", average=False)
    for name, rotation in (("upright", np.eye(3)), ("turned", turned)):
        for amplitude in (0.0, 0.02):
            with test.subTest(name, amplitude=amplitude):
                start = (deformed(points, held, amplitude=amplitude) @ rotation.T).astype(np.float32)
                rng = np.random.default_rng(0)
                base = 1e-6 * rng.standard_normal(points.shape)
                errors, magnitudes = [], []
                for _ in range(12):
                    step = (base + 1e-9 * rng.standard_normal(points.shape)).astype(np.float32)
                    step[held] = 0.0
                    found = {
                        dtype: evaluate(obj, start + step, start, displacement=step)
                        for dtype, obj in objectives.items()
                    }
                    errors.append(found[wp.float32][1] - found[wp.float64][1])
                    magnitudes.append(found[wp.float32][2])
                allowance = 32.0 * float(np.finfo(np.float32).eps) * np.max(magnitudes, axis=0)
                test.assertLessEqual(float(np.max(np.ptp(errors, axis=0) / allowance)), 1.0)
                least = averaged_operands(oracle_of(objectives[wp.float64], model), start.astype(np.float64))
                test.assertGreater(float(least.max()), 0.0)
                test.assertTrue(np.all(np.min(magnitudes, axis=0) >= (1 - 1e-3) * least[~held]))
                plain = evaluate(element_form, start + step, start, displacement=step)[2]
                ratio = float(np.median(magnitudes[-1] / plain))
                test.assertGreater(ratio, 0.5)
                test.assertLess(ratio, 2.0)


def test_nonfinite_average_is_flagged(test, device):
    """An average that is not finite marks the evaluation, also where the elements themselves are sound."""
    model, points, _, held = block(device, fixed=True)
    for dtype in (wp.float32, wp.float64):
        for value in (np.inf, np.nan):
            with test.subTest(dtype=dtype, value=value):
                obj = objective(model, dtype)
                evaluate(obj, deformed(points, held), model.particle_q.numpy().astype(np.float64))
                volume, terms = obj.volume, wp.zeros(4 * model.tet_count, dtype=obj.vector, device=device)
                xn, still = (wp.zeros(model.particle_count, dtype=obj.vector, device=device) for _ in range(2))
                wp.copy(xn, wp.array(points, dtype=obj.vector, device=device))
                flags, parts = wp.zeros_like(obj.flags), wp.zeros_like(obj._element_parts)
                volume.add_terms(xn, still, terms, wp.zeros_like(terms), parts, flags)
                test.assertEqual(int(flags.numpy()[0]), 0)
                weights = volume.weights.numpy()
                weights[0] = value
                volume.weights.assign(weights)
                volume.add_terms(xn, still, terms, wp.zeros_like(terms), parts, flags)
                test.assertEqual(int(flags.numpy()[0]), 2)
                test.assertTrue(np.isfinite(parts.numpy()).all() and np.isfinite(terms.numpy()).all())


def test_materials_do_not_share_an_average(test, device):
    """Two materials side by side: the soft half's energy is that of the soft half alone."""
    model, points, tets, held = block(device, split=True)
    obj = objective(model, mass_mode="lumped")
    soft = obj.physics.materials.numpy()[:, 0] < lame(0.5 * YOUNG, POISSON)[0]
    shared = np.intersect1d(tets[soft], tets[~soft]).size
    test.assertEqual(obj.volume.node_count, len(points) + shared)
    positions = deformed(points, held)
    initial = model.particle_q.numpy().astype(np.float64)
    evaluate(obj, positions, initial)
    energy = obj._element_parts.numpy()[1]
    ids, local = np.unique(tets[soft], return_inverse=True)
    builder = soft_mesh_builder(
        points[ids], local.reshape(-1, 4), density=DENSITY, mu=1.0, lam=1.0, gravity=(0.0, 0.0, 0.0)
    )
    for e in range(int(soft.sum())):
        builder.tet_materials[e] = (*lame(0.3 * YOUNG, 0.45), 0.0)
    alone = objective(builder.finalize(device=device), mass_mode="lumped")
    evaluate(alone, positions[ids], initial[ids])
    np.testing.assert_allclose(alone._element_parts.numpy()[1], energy[soft], rtol=1e-6)


def test_locking(test, device):
    """Compliance of a bonded slab, nu 0.49, under a pressed patch: linear elements are too stiff.

    The compliance of the element form grows with refinement towards the exact value, so its value on the finer
    mesh is a lower bound. The averaged form passes that bound on the coarse mesh already, and against the finest
    value at hand it keeps less than half of the element form's error.
    """
    found = {}
    for average in (False, True):
        for cells, layers in ((4, 2), (8, 4)):
            model, points, tets, held = block(
                device, cells=cells, layers=layers, size=8e-3 / cells, fixed=True, even=True
            )
            obj = objective(model, average=average)
            initial = model.particle_q.numpy().astype(np.float64)
            assembled, operator, _, _ = tangent(obj, initial, initial, dt=1e3)  # no inertia left
            matrix = assembled if operator is None else assembled + operator.dense()
            faces = np.concatenate([tets[:, list(f)] for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))])
            top = faces[np.all(np.abs(points[faces, 2]) < 1e-9, axis=1)]
            top = top[np.all(np.abs(points[top].mean(axis=1)[:, :2]) < 2e-3, axis=1)]
            area = (
                np.linalg.norm(
                    np.cross(points[top[:, 1]] - points[top[:, 0]], points[top[:, 2]] - points[top[:, 0]]), axis=1
                )
                / 2
            )
            np.testing.assert_allclose(area.sum(), 16e-6, rtol=1e-6)
            load = np.zeros((len(points), 3))
            np.add.at(load[:, 2], top.ravel(), np.repeat(-area / 3, 3))
            load = load[~held].ravel()
            found[average, cells] = float(load @ np.linalg.solve(matrix, load))
    test.assertLess(found[False, 4], 0.9 * found[False, 8], found)
    test.assertGreater(found[True, 4], found[False, 8], found)
    best = found[True, 8]
    test.assertLess(abs(found[True, 4] / best - 1), 0.5 * abs(found[False, 4] / best - 1), found)


def beam(device, precision, *, graph=False, average=True, rounds=50, cells=(4, 2, 2), dt=0.1, **options):
    mu, lam = lame(1e6, POISSON)
    return twisting_beam(
        cells,
        dt=dt,
        mu=mu,
        lam=lam,
        precision=precision,
        device=device,
        use_cuda_graph=graph,
        newton_max_iterations=rounds,
        solver_options={"tet_volume_average": average, **options},
    )


def turn(test, scene, step):
    """Turn the x = L face by 0.05 rad per step."""
    targets = scene.model_positions()
    center = np.array([0.5 * scene.size[1], 0.5 * scene.size[2]])
    angle, tip = 0.05 * step, scene.tip
    arm = targets[tip][:, 1:] - center
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    targets[tip, 1:] = center + arm @ rotation.T
    scene.set_targets(targets)
    stats = scene.step()
    test.assertEqual(stats.status, scene.solver.Status.SUCCESS, stats.failure_reason)
    return stats


def test_preconditioners_agree(test, device, precision, limit):
    """The preconditioners see only the assembled part; the converged step is the same with each of them."""
    ends = {}
    for method in ("block_jacobi", "sgs", "chebyshev"):
        scene = beam(device, precision, preconditioner=method)
        turn(test, scene, 2)
        ends[method] = scene.positions()
    moved = np.abs(ends["block_jacobi"] - scene.model_positions()).max()
    for method, end in ends.items():
        test.assertLess(np.abs(end - ends["block_jacobi"]).max(), limit * moved, method)
    plain = beam(device, precision, average=False)
    turn(test, plain, 2)
    test.assertGreater(np.abs(plain.positions() - ends["block_jacobi"]).max(), 10 * limit * moved)


def test_cable_and_tet_together(test, device):
    """A cable next to the averaged tets: both operators act, and neither body notices the other."""
    options = {"tet_volume_average": True, "newton_max_iterations": 30, "linear_max_iterations": 1000}
    builder, cables = tet_builder(cable=True)
    both = make_solver(builder.finalize(device=device), cable_inputs=cables, **options)
    alone = make_solver(tet_builder()[0].finalize(device=device), **options)
    test.assertEqual(len(both._linear._material_operator.parts), 2)
    ends = []
    for solver in (both, alone):
        state, control = solver.create_state(dt=DT), solver.create_control()
        for _ in range(2):
            solver.step(state, state, control, dt=DT)
            test.assertEqual(solver.last_stats.status, solver.Status.SUCCESS, solver.last_stats.failure_reason)
        ends.append(state.particle_q.numpy())
    offset = len(ends[0]) - len(ends[1])
    fall = np.abs(ends[1] - alone.model.particle_q.numpy()).max()
    np.testing.assert_allclose(ends[0][offset:], ends[1], rtol=0, atol=1e-7 * fall)


def test_checkpoint_identity(test, device):
    """A checkpoint resumes bit for bit and is refused by a solver with the other element form."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "beam.npz"
        first = beam(device, "fp32")
        turn(test, first, 1)
        first.solver.save_checkpoint(first.state, path)
        turn(test, first, 2)
        second = beam(device, "fp32")
        second.solver.load_checkpoint(second.state, path)
        turn(test, second, 2)
        test.assertEqual(second.state.particle_q.numpy().tobytes(), first.state.particle_q.numpy().tobytes())
        other = beam(device, "fp32", average=False)
        with test.assertRaisesRegex(ValueError, "Incompatible articulation state configuration"):
            other.solver.load_checkpoint(other.state, path)


def test_graph_matches_eager(test, device):
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            graph, eager = beam(device, precision, graph=True), beam(device, precision)
            for step in (1, 2, 3):
                turn(test, graph, step)
                turn(test, eager, step)
                test.assertEqual(graph.state.particle_q.numpy().tobytes(), eager.state.particle_q.numpy().tobytes())


class TestTetVolumeAverage(unittest.TestCase):
    def test_options(self):
        """Off by default and then absent from the checkpoint identity; refused where it has no meaning."""
        plain = MonolithicConfig(friction_velocity_scale=0.01)
        self.assertNotIn("tet_volume_average", plain.identity_fields())
        self.assertIn(
            "tet_volume_average",
            MonolithicConfig(friction_velocity_scale=0.01, tet_volume_average=True).identity_fields(),
        )
        for options in ({"tet_volume_average": 1}, {"tet_volume_average": True, "material_model": "kim_stable_no_log"}):
            with self.assertRaisesRegex(ValueError, "tet_volume_average"):
                MonolithicConfig(friction_velocity_scale=0.01, **options)
        builder = newton.ModelBuilder()
        body = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
        builder.add_articulation([builder.add_joint_prismatic(-1, body, limit_ke=0.0, limit_kd=0.0)])
        with self.assertRaisesRegex(ValueError, "tet_volume_average requires a tet"):
            SolverMonolithic(builder.finalize(device="cpu"), friction_velocity_scale=0.01, tet_volume_average=True)
        # Between -5 mu / 6 and -2 mu / 3 the Smith energy is still accepted, but the averages have no modulus.
        model = block("cpu")[0]
        for lam, refused in ((-0.66, False), (-0.75, True)):
            materials = model.tet_materials.numpy()
            materials[:, :2] = 1e5, lam * 1e5
            model.tet_materials.assign(materials)
            with self.subTest(lam=lam):
                objective(model, average=False)
                if refused:
                    with self.assertRaisesRegex(ValueError, "nonnegative bulk modulus"):
                        objective(model)
                else:
                    objective(model)


TESTS = (
    test_energy_and_forces,
    test_residual_is_the_energy_gradient,
    test_tangent,
    test_operator_products,
    test_rigid_motion_and_uniform_strain,
    test_rounding_covers_float32,
    test_nonfinite_average_is_flagged,
    test_materials_do_not_share_an_average,
    test_locking,
    test_cable_and_tet_together,
    test_checkpoint_identity,
)
for _device in get_test_devices():
    for _test in (*TESTS, test_graph_matches_eager) if _device.is_cuda else TESTS:
        add_function_test(TestTetVolumeAverage, _test.__name__, _test, devices=[_device])
    for _precision, _limit in (("fp64", 1e-6), ("fp32", 1e-4)):
        add_function_test(
            TestTetVolumeAverage,
            f"test_preconditioners_agree_{_precision}",
            test_preconditioners_agree,
            devices=[_device],
            precision=_precision,
            limit=_limit,
        )


if __name__ == "__main__":
    unittest.main()
