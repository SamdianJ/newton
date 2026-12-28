# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``"sgs"`` particle preconditioner: colored block symmetric Gauss-Seidel over the tet-mesh couplings.

These tests check the option, the static coloring and neighbor lists, the application against a dense NumPy
SGS on the assembled matrix in both precisions and sweep counts, the contract of
``monolithic_preconditioner_contract`` on a twisting beam and on a solver-built mixed scene (articulation, rigid
contact, cloth and cable rows besides the tet rows), the symmetry of the forward and backward blocks, block
Jacobi as the case without neighbors, the other actor blocks unchanged, both sweep counts positive definite on an
indefinite mesh block, the regularization ladder on a failed pivot, checkpoints across methods, the storage
bindings of the PCG plan and the factor graph, and solver runs that repeat and replay bit for bit.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import preconditioner_api as api
from newton._src.solvers.monolithic import tet_sgs_preconditioner as sgs
from newton._src.solvers.monolithic.linear_types import MonolithicLinearStatus
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests import monolithic_preconditioner_contract as contract
from newton.tests import test_monolithic_linear_assembly as fixtures
from newton.tests.test_monolithic_linear_preconditioner_interface import (
    PRECISION_AGREEMENT,
    _meets_the_contract,
    _residual,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tet_stress_scenes import twisting_beam

PRECISIONS = ("fp64", "fp32")
SWEEPS = (1, 2)
FAN_RING = 40
"""Ring vertices of the fan mesh: its center has 42 neighbors, so the 32 lanes of a CUDA warp loop twice."""
REFERENCE = {"fp64": 1e-12, "fp32": 2e-5}
"""Application against the dense FP64 SGS of the same matrix, relative to its largest entry."""
DT = 1e-3


def _option(sweeps):
    return {"method": "sgs", "sweeps": sweeps}


def _beam(device, precision, preconditioner, *, use_cuda_graph=False):
    """The 6 x 2 x 2 twisting beam held at 0.8 rad (45 dynamic particles, four colors)."""
    return twisting_beam(
        (6, 2, 2),
        angle=0.8,
        dt=0.1,
        precision=precision,
        device=device,
        use_cuda_graph=use_cuda_graph,
        newton_max_iterations=50,
        linear_max_iterations=1000,
        solver_options={"preconditioner": preconditioner},
    )


def _mixed(device, precision, preconditioner):
    """Two tet grids on the ground, one under the box of a prismatic link, with a cloth triangle and a cable."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    shape = builder.ShapeConfig(density=0.0, margin=0.0)
    builder.add_shape_plane(width=0.0, length=0.0, cfg=shape)
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.01, 0.005, 0.015), wp.quat_identity()), mass=1.0, inertia=wp.diag(wp.vec3(0.01))
    )
    joint = builder.add_joint_prismatic(
        -1,
        body,
        axis=newton.Axis.X,
        parent_xform=wp.transform(wp.vec3(0.01, 0.005, 0.015), wp.quat_identity()),
        limit_ke=0.0,
        limit_kd=0.0,
    )
    builder.add_articulation([joint])
    builder.add_shape_box(body, hx=0.005, hy=0.005, hz=0.005, cfg=shape)
    first, face = builder.particle_count, builder.tri_count
    for position, mass in zip(((0.0, 0.3, 0.1), (0.05, 0.3, 0.1), (0.0, 0.35, 0.1)), (0.0, 1e-3, 1e-3), strict=True):
        builder.add_particle(wp.vec3(*position), wp.vec3(0.0), mass)
    builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0, tri_drag=0, tri_lift=0)
    cloth = SolverMonolithic.ClothInput(
        triangle_ids=(face,), bending=(1e-4, 2e-4), thickness=0.001, surface_density=2.4
    )
    ids = tuple(
        builder.add_particle(wp.vec3(0.0, -0.3 - 0.02 * k, 0.1), wp.vec3(0.0), mass)
        for k, mass in enumerate((0.0, 1e-3, 5e-4))
    )
    cable = SolverMonolithic.CableInput(
        particle_ids=ids,
        EA=10.0,
        bending=((2e-3, 0.0), (0.0, 1e-3)),
        GJ=1e-3,
        radius=0.002,
        linear_density=0.05,
        rest_theta=(0.0, 0.0),
        rest_director=((0, 0, 1), (0, 0, 1)),
        fixed_theta=(True, False),
    )
    for x in (0.0, 0.1):
        builder.add_soft_grid(
            pos=wp.vec3(x, 0.0, 0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=2,
            dim_y=1,
            dim_z=1,
            cell_x=0.01,
            cell_y=0.01,
            cell_z=0.01,
            density=1000.0,
            k_mu=3846.1538,
            k_lambda=5769.231,
            k_damp=0.0,
            add_surface_mesh_edges=False,
            particle_radius=0.0,
        )
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        mass_mode="lumped",
        cloth_inputs=[cloth],
        cable_inputs=[cable],
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        preconditioner=preconditioner,
    )
    state = solver.create_state(dt=DT)
    solver.step(state, state, solver.create_control(), dt=DT)
    if not solver.last_stats.converged:
        raise AssertionError(f"the mixed scene did not converge: {solver.last_stats.status}")
    return solver


def _fan(device, precision, preconditioner, ring=FAN_RING):
    """A bipyramid of 2 * ``ring`` tets around one center vertex: the center neighbors the ring and both apexes
    (``ring`` + 2 particles, more than one warp), every ring vertex five. One step of free fall from rest."""
    angles = 2.0 * np.pi * np.arange(ring) / ring
    vertices = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.0, 0.0, -0.02)]
    vertices += [(0.05 * np.cos(a), 0.05 * np.sin(a), 0.0) for a in angles]
    tets = []
    for k in range(ring):
        a, b = 3 + k, 3 + (k + 1) % ring
        tets += [(0, a, b, 1), (0, b, a, 2)]
    points = np.asarray(vertices)
    for t in tets:  # positive rest volumes
        e = points[list(t[1:])] - points[t[0]]
        if np.linalg.det(e) <= 0.0:
            raise AssertionError(f"fan tet {t} is not positively oriented")
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=[wp.vec3(*v) for v in vertices],
        indices=[i for t in tets for i in t],
        density=1000.0,
        k_mu=1.0e6,
        k_lambda=1.0e6,
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=0.0,
    )
    solver = SolverMonolithic(
        builder.finalize(device=device),
        friction_velocity_scale=0.01,
        mass_mode="lumped",
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        preconditioner=preconditioner,
    )
    state = solver.create_state(dt=DT)
    solver.step(state, state, solver.create_control(), dt=DT)
    if not solver.last_stats.converged:
        raise AssertionError(f"the fan did not converge: {solver.last_stats.status}")
    return solver


def _stepped_beam(device, precision, sweeps):
    beam = _beam(device, precision, _option(sweeps))
    stats = beam.step()
    if not stats.converged:
        raise AssertionError(f"the beam did not converge: {stats.status}")
    return beam


def _lists(particle):
    """Host copies of the order and the lower and upper neighbor lists."""
    return {
        name: getattr(particle, name).numpy()
        for name in (
            "order",
            "lower_starts",
            "lower_neighbors",
            "lower_blocks",
            "upper_starts",
            "upper_neighbors",
            "upper_blocks",
        )
    }


def _dense_sgs(workspace, r, sweeps):
    """The dense FP64 SGS of the assembled particle rows restricted to the mesh couplings of the preconditioner."""
    particle = workspace._particle_preconditioner
    lists = _lists(particle)
    oracle = workspace.densify_for_test(generation=workspace._generation)
    rows = contract.particle_rows(workspace)
    a = oracle.scaled_matrix[np.ix_(rows, rows)]
    diagonal, lower = np.zeros_like(a), np.zeros_like(a)
    for position, i in enumerate(lists["order"]):
        block = slice(3 * i, 3 * i + 3)
        diagonal[block, block] = a[block, block]
        for j in lists["lower_neighbors"][lists["lower_starts"][position] : lists["lower_starts"][position + 1]]:
            lower[block, 3 * j : 3 * j + 3] = a[block, 3 * j : 3 * j + 3]
    m = (diagonal + lower) @ np.linalg.inv(diagonal) @ (diagonal + lower.T)
    mesh = diagonal + lower + lower.T
    rp = np.asarray(r, dtype=np.float64)[rows]
    z = np.linalg.solve(m, rp)
    for _ in range(sweeps - 1):
        z = z + np.linalg.solve(m, rp - mesh @ z)
    return z, m, mesh, diagonal


class TestTetSgsPreconditioner(unittest.TestCase):
    def test_option(self):
        """``sweeps`` defaults to 1 and accepts 1 or 2; other values name the bad input."""
        self.assertEqual(api.parse_preconditioner("sgs").as_dict(), {"method": "sgs", "sweeps": 1})
        self.assertEqual(api.parse_preconditioner(_option(2)).as_dict(), {"method": "sgs", "sweeps": 2})
        self.assertEqual(
            api.parse_preconditioner({"method": "sgs", "sweeps": np.int64(2)}).parameters, (("sweeps", 2),)
        )
        for sweeps in (0, 3, True, 1.0, "1"):
            with self.subTest(sweeps=sweeps):
                with self.assertRaisesRegex(ValueError, rf"sgs sweeps must be one of \(1, 2\), not {sweeps!r}"):
                    api.parse_preconditioner({"method": "sgs", "sweeps": sweeps})
        with self.assertRaisesRegex(ValueError, r"Unknown sgs preconditioner keys \['omega'\]; allowed keys: sweeps"):
            api.parse_preconditioner({"method": "sgs", "omega": 1.0})

    def test_scene_checks(self):
        """SGS acts on the dynamic tet particles of one world."""
        option = api.parse_preconditioner("sgs")
        api.check_scene(option, dynamic_particle_count=8, world_count=1)
        with self.assertRaisesRegex(ValueError, "The sgs preconditioner acts on dynamic tet particles"):
            api.check_scene(option, dynamic_particle_count=0, world_count=1)
        with self.assertRaisesRegex(ValueError, "The sgs preconditioner supports one world"):
            api.check_scene(option, dynamic_particle_count=8, world_count=2)

    def test_coloring(self):
        """DSatur: the most saturated particle, then the highest degree, then the lowest index takes the lowest free
        color, so neighbors differ."""
        # A path 0-1-2-3 with a chord 1-3: degrees 1, 3, 2, 2.
        edges = [(0, 1), (1, 2), (2, 3), (1, 3)]
        offsets, neighbors = sgs.mesh_adjacency(
            np.array([[0, 1, 2, 3]]), np.array([0, 1, 2, 3]), 4
        )  # One tet: complete graph.
        np.testing.assert_array_equal(np.diff(offsets), [3, 3, 3, 3])
        self.assertEqual(sorted(sgs.greedy_coloring(offsets, neighbors).tolist()), [0, 1, 2, 3])
        adjacency = np.zeros((4, 4), dtype=bool)
        for i, j in edges:
            adjacency[i, j] = adjacency[j, i] = True
        offsets = np.r_[0, np.cumsum(adjacency.sum(1))]
        neighbors = np.concatenate([np.flatnonzero(row) for row in adjacency])
        np.testing.assert_array_equal(sgs.greedy_coloring(offsets, neighbors), [1, 0, 1, 2])

    def test_a_bare_workspace_is_refused(self):
        """Without the solver's tet topology the preconditioner refuses to factor rather than act as another
        method."""
        with self.assertRaisesRegex(ValueError, "The sgs preconditioner has no tet topology"):
            fixtures._ready_system("cpu", heterogeneous=True, preconditioner="sgs")


def test_neighbor_lists_follow_the_mesh(test, device):
    """Every mesh neighbor pair of dynamic particles appears once in the lower list of the higher color and once in
    the upper list of the lower color; neighbors differ in color, the order runs through the colors, and the lists
    are sorted by particle."""
    for name, solver in (
        ("beam", _stepped_beam(device, "fp32", 1).solver),
        ("mixed", _mixed(device, "fp32", "sgs")),
    ):
        with test.subTest(scene=name):
            particle = solver._linear._particle_preconditioner
            lists = _lists(particle)
            mapping = solver._particle_mapping.numpy()
            count = solver._linear.layout.dynamic_particle_count
            offsets, neighbors = sgs.mesh_adjacency(solver.model.tet_indices.numpy().reshape(-1, 4), mapping, count)
            color = particle.color
            np.testing.assert_array_equal(np.sort(lists["order"]), np.arange(count))
            test.assertTrue(np.all(np.diff(color[lists["order"]]) >= 0))
            test.assertEqual(particle.color_starts[-1], count)
            expected, seen = set(), set()
            for i in range(count):
                for j in neighbors[offsets[i] : offsets[i + 1]]:
                    test.assertNotEqual(color[i], color[j])
                    expected.add((int(i), int(j)))
            for side in ("lower", "upper"):
                starts, entries = lists[f"{side}_starts"], lists[f"{side}_neighbors"]
                for position, i in enumerate(lists["order"]):
                    row = entries[starts[position] : starts[position + 1]]
                    test.assertTrue(np.all(np.diff(row) > 0))
                    for j in row:
                        test.assertEqual(color[j] < color[i], side == "lower")
                        seen.add((int(i), int(j)))
            test.assertEqual(seen, expected)
            test.assertGreater(len(expected), 0)


def test_application_matches_the_dense_sgs(test, device):
    """One and two sweeps equal the dense FP64 SGS of the assembled matrix, in both precisions: on the beam, on the
    beam with lambda > 0 (lambda enters D only, the neighbor blocks stay S K S), and on the fan mesh, whose center
    has more neighbors than a CUDA warp has lanes. Both beam scenes use one stepped beam: each restores its factor."""
    for precision in PRECISIONS:
        for sweeps in SWEEPS:
            beam = contract.current_workspace(_stepped_beam(device, precision, sweeps).solver)
            for scene in ("beam", "beam-lambda", "fan"):
                with test.subTest(precision=precision, sweeps=sweeps, scene=scene):
                    if scene == "fan":
                        workspace = contract.current_workspace(_fan(device, precision, _option(sweeps)))
                        neighbors = np.diff(workspace._particle_preconditioner.lower_starts.numpy()) + np.diff(
                            workspace._particle_preconditioner.upper_starts.numpy()
                        )
                        test.assertEqual(neighbors.max(), FAN_RING + 2)
                    else:
                        workspace = beam
                    regularization = workspace._lambda
                    r = _residual(workspace)
                    try:
                        if scene == "beam-lambda":
                            unregularized = contract.apply(workspace, r)[0]
                            contract.refactor(workspace, regularization + 0.5)
                        expected = _dense_sgs(workspace, r, sweeps)[0]
                        z = contract.apply(workspace, r)[0][contract.particle_rows(workspace)].astype(np.float64)
                        atol = REFERENCE[precision] * np.abs(expected).max()
                        np.testing.assert_allclose(z, expected, rtol=0, atol=atol)
                        if scene == "beam-lambda":
                            test.assertFalse(np.allclose(unregularized[contract.particle_rows(workspace)], z))
                        masked, error = contract.apply(workspace, r, enabled=True)
                        np.testing.assert_array_equal(masked[contract.particle_rows(workspace)], z.astype(masked.dtype))
                        test.assertEqual(error, 0)
                    finally:
                        contract.refactor(workspace, regularization)


def test_sgs_meets_the_contract(test, device):
    """SGS passes the contract on the beam (particle rows only) in both precisions and sweep counts and on the mixed
    scene, where other actor rows surround the tet rows; FP32 agrees with FP64 on the beam's FP64 system."""
    for sweeps in SWEEPS:
        pair = {}
        for precision in PRECISIONS:
            with test.subTest(scene="beam", precision=precision, sweeps=sweeps):
                pair[precision] = contract.current_workspace(_stepped_beam(device, precision, sweeps).solver)
                _meets_the_contract(test, pair[precision], precision, mixed=False)
        with test.subTest(scene="beam", check="precision", sweeps=sweeps):
            contract.assert_precisions_agree(
                test, pair["fp32"], pair["fp64"], _residual(pair["fp64"]), rtol=PRECISION_AGREEMENT
            )
    for precision in PRECISIONS:
        with test.subTest(scene="mixed", precision=precision):
            workspace = contract.current_workspace(_mixed(device, precision, _option(2)))
            _meets_the_contract(test, workspace, precision, mixed=True)


def test_forward_and_backward_blocks_are_transposes(test, device):
    """The upper block (j, i) used by the backward sweep is the transpose of the lower block (i, j) of the forward
    sweep bit for bit: the assembled matrix is, and S_i S_j is one product."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            particle = contract.current_workspace(_stepped_beam(device, precision, 1).solver)._particle_preconditioner
            lists = _lists(particle)
            position = np.empty(len(lists["order"]), dtype=int)
            position[lists["order"]] = np.arange(len(lists["order"]))
            pairs = 0
            for p, i in enumerate(lists["order"]):
                for e in range(lists["lower_starts"][p], lists["lower_starts"][p + 1]):
                    j = lists["lower_neighbors"][e]
                    q = position[j]
                    row = lists["upper_neighbors"][lists["upper_starts"][q] : lists["upper_starts"][q + 1]]
                    f = lists["upper_starts"][q] + int(np.flatnonzero(row == i)[0])
                    lower = lists["lower_blocks"][9 * e : 9 * e + 9].reshape(3, 3)
                    upper = lists["upper_blocks"][9 * f : 9 * f + 9].reshape(3, 3)
                    np.testing.assert_array_equal(upper, lower.T)
                    pairs += 1
            test.assertGreater(pairs, 0)


def test_without_neighbors_it_is_block_jacobi(test, device):
    """With the neighbor blocks zeroed, one and two sweeps equal block Jacobi bit for bit, masked and unmasked."""
    for precision in PRECISIONS:
        for sweeps in SWEEPS:
            with test.subTest(precision=precision, sweeps=sweeps):
                workspace = contract.current_workspace(_stepped_beam(device, precision, sweeps).solver)
                particle = workspace._particle_preconditioner
                particle.lower_blocks.zero_()
                particle.upper_blocks.zero_()
                r = _residual(workspace)
                block_jacobi = api.ParticleBlockJacobi(workspace._x_cholesky, workspace.layout.x_scalar_offset)
                for enabled in (None, True):
                    zero = contract.apply(workspace, r, enabled=enabled)[0]
                    with mock.patch.object(workspace, "_particle_preconditioner", block_jacobi):
                        expected = contract.apply(workspace, r, enabled=enabled)[0]
                    np.testing.assert_array_equal(zero, expected)


def test_other_actor_blocks_are_unchanged(test, device):
    """On the mixed scene the actor preconditioner with SGS equals the one with block Jacobi bit for bit on every
    non-particle row (articulation, rigid, cloth, cable) and differs on the particle rows."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            workspace = contract.current_workspace(_mixed(device, precision, "sgs"))
            r = _residual(workspace)
            x = wp.array(r, dtype=workspace.dtype, device=workspace.device)
            outputs = []
            for particle in (
                workspace._particle_preconditioner,
                api.ParticleBlockJacobi(workspace._x_cholesky, workspace.layout.x_scalar_offset),
            ):
                out = wp.zeros_like(x)
                with mock.patch.object(workspace, "_particle_preconditioner", particle):
                    contract.refactor(workspace)  # The factor binding includes the particle preconditioner's storage.
                    workspace.preconditioner.matvec(x, out, out, 1.0, 0.0)
                outputs.append(out.numpy())
            contract.refactor(workspace)
            others, rows = contract.other_rows(workspace), contract.particle_rows(workspace)
            test.assertGreater(others.size, 6)
            np.testing.assert_array_equal(outputs[0][others], outputs[1][others])
            test.assertFalse(np.array_equal(outputs[0][rows], outputs[1][rows]))


def test_sweeps_stay_definite_on_an_indefinite_mesh_block(test, device):
    """Scaling the neighbor couplings by f makes the mesh block D + f O indefinite while D stays definite (f is 1.5
    times the smallest f that does, from the eigenvalues of D^-1/2 O D^-1/2). One sweep, M = (D + L) D^-1 (D + L)^T,
    and two sweeps, M^-1 (2 M - A) M^-1 with D^-1/2 (2 M - A) D^-1/2 = (I + B)(I + B)^T + B B^T, stay positive
    definite, and the applications give r^T z > 0 also for the direction of the mesh block's negative eigenvalue."""
    for precision in PRECISIONS:
        for sweeps in SWEEPS:
            with test.subTest(precision=precision, sweeps=sweeps):
                workspace = contract.current_workspace(_stepped_beam(device, precision, sweeps).solver)
                r = _residual(workspace)
                _z, _m, mesh, diagonal = _dense_sgs(workspace, r, sweeps)
                root = np.linalg.inv(np.linalg.cholesky(diagonal))
                coupling = np.linalg.eigvalsh(root @ (mesh - diagonal) @ root.T).min()
                test.assertLess(coupling, -1e-3)
                f = 1.5 / -coupling
                test.assertGreater(np.linalg.eigvalsh(mesh).min(), 0.0)  # The assembled mesh block is definite.
                matrix = workspace.k_global_scalar_bsr
                offsets, columns = matrix.offsets.numpy(), matrix.columns.numpy()
                saved = matrix.values.numpy().copy()
                start, count = workspace.layout.x_scalar_offset, workspace.layout.dynamic_particle_count
                scaled = saved.copy()
                for row in range(start, start + 3 * count):
                    for k in range(offsets[row], offsets[row + 1]):
                        column = columns[k]
                        if start <= column < start + 3 * count and (column - start) // 3 != (row - start) // 3:
                            scaled[k] = f * saved[k]
                try:
                    matrix.values.assign(scaled)
                    contract.refactor(workspace)
                    _z, m, mesh, _diagonal = _dense_sgs(workspace, r, sweeps)
                    values, vectors = np.linalg.eigh(mesh)
                    test.assertLess(values.min(), 0.0)
                    inverse = np.linalg.inv(m)
                    operator = inverse if sweeps == 1 else inverse @ (2.0 * m - mesh) @ inverse
                    test.assertGreater(np.linalg.eigvalsh(0.5 * (operator + operator.T)).min(), 0.0)
                    rows = contract.particle_rows(workspace)
                    for direction in (vectors[:, 0], np.asarray(r, dtype=np.float64)[rows]):
                        rhs = np.zeros(workspace.layout.scalar_dof_count)
                        rhs[rows] = direction
                        z = contract.apply(workspace, rhs)[0][rows].astype(np.float64)
                        test.assertGreater(float(direction @ z), 0.0)
                finally:
                    matrix.values.assign(saved)
                    contract.refactor(workspace)


def test_nonfinite_neighbor_block_fails_the_factor(test, device):
    """A non-finite mesh coupling fails the SGS factorization with NONFINITE_ITERATION and leaves no current factor;
    block Jacobi, which never reads that entry, factors the same matrix, and SGS stays the particle method."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            workspace = contract.current_workspace(_stepped_beam(device, precision, 1).solver)
            particle = workspace._particle_preconditioner
            lists = _lists(particle)
            position = int(np.flatnonzero(np.diff(lists["lower_starts"]) > 0)[0])
            i, j = int(lists["order"][position]), int(lists["lower_neighbors"][lists["lower_starts"][position]])
            matrix = workspace.k_global_scalar_bsr
            offsets, columns = matrix.offsets.numpy(), matrix.columns.numpy()
            start = workspace.layout.x_scalar_offset
            row, column = start + 3 * i, start + 3 * j
            entry = offsets[row] + int(np.flatnonzero(columns[offsets[row] : offsets[row + 1]] == column)[0])
            saved = matrix.values.numpy().copy()
            broken = saved.copy()
            broken[entry] = np.inf
            block_jacobi = api.ParticleBlockJacobi(workspace._x_cholesky, workspace.layout.x_scalar_offset)
            try:
                matrix.values.assign(broken)
                status = workspace.factor_actor_preconditioner(generation=workspace._generation, pivot_tolerance=0.0)
                test.assertEqual(status, MonolithicLinearStatus.NONFINITE_ITERATION)
                test.assertFalse(workspace._factor_is_current())
                test.assertIs(workspace._particle_preconditioner, particle)
                with mock.patch.object(workspace, "_particle_preconditioner", block_jacobi):
                    status = workspace.factor_actor_preconditioner(
                        generation=workspace._generation, pivot_tolerance=0.0
                    )
                    test.assertEqual(status, MonolithicLinearStatus.SUCCESS)
            finally:
                matrix.values.assign(saved)
                contract.refactor(workspace)


def test_failed_pivot_climbs_the_ladder(test, device):
    """A non-positive pivot in the first SGS factorization fails that attempt: the step solves on the next
    regularization value with SGS, and its Stats count the failed attempt."""
    original = sgs.ParticleSgs.factor
    calls = []

    def factor(self, workspace, tolerance):
        original(self, workspace, tolerance)
        calls.append(tolerance)
        if len(calls) == 1:
            workspace._status.fill_(int(MonolithicLinearStatus.NON_POSITIVE_PIVOT.value))

    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            calls.clear()
            with mock.patch.object(sgs.ParticleSgs, "factor", factor):
                stats = _beam(device, precision, "sgs").step()
            test.assertTrue(stats.converged, stats.status)
            test.assertEqual(stats.preconditioner_kind, "sgs")
            test.assertEqual(stats.factor_failure_count, 1)
            test.assertEqual(stats.factor_setup_count, len(calls))
            test.assertGreaterEqual(stats.regularization_retries, 1)


def _frames(beam, steps):
    out = []
    for _ in range(steps):
        stats = beam.step()
        out.append((stats.status, beam.state.particle_q.numpy().tobytes(), beam.state.particle_qd.numpy().tobytes()))
    return out


def test_checkpoints_cross_methods(test, device):
    """A checkpoint saved with block Jacobi or SGS loads into a solver of the other method, which saves it again
    unchanged; resumed with the saving method its next step is bit for bit, and the other method steps on from it."""
    methods = ("block_jacobi", "sgs")
    for precision in PRECISIONS:
        for saver, other in (methods, methods[::-1]):
            with test.subTest(precision=precision, saver=saver), tempfile.TemporaryDirectory() as directory:
                first = _beam(device, precision, saver)
                first.step()
                path, again = Path(directory) / "first.npz", Path(directory) / "again.npz"
                first.solver.save_checkpoint(first.state, path)
                reference = _frames(first, 1)
                crossing = _beam(device, precision, other)
                crossing.solver.load_checkpoint(crossing.state, path)
                crossing.solver.save_checkpoint(crossing.state, again)
                with np.load(path) as left, np.load(again) as right:
                    test.assertEqual(sorted(left.files), sorted(right.files))
                    for name in left.files:
                        np.testing.assert_array_equal(left[name], right[name], err_msg=name)
                resumed = _beam(device, precision, saver)
                resumed.solver.load_checkpoint(resumed.state, again)
                test.assertEqual(_frames(resumed, 1), reference)
                for status, _q, _qd in _frames(crossing, 1):
                    test.assertEqual(status, crossing.solver.Status.SUCCESS)


def test_storage_bindings(test, device):
    """Replacing storage SGS owns invalidates the PCG plan bound to it ("Particle preconditioner storage changed")
    and, on CUDA, keys a new factor graph; the solver steps on with a new plan."""
    beam = _beam(device, "fp32", "sgs", use_cuda_graph=wp.get_device(device).is_cuda)
    beam.step()
    linear = beam.solver._linear
    plan = linear._masked_pcg_plan
    particle = linear._particle_preconditioner
    particle.lower_blocks = wp.zeros_like(particle.lower_blocks)
    particle._arrays = (*particle._arrays[:3], particle.lower_blocks, *particle._arrays[4:])
    with test.assertRaisesRegex(ValueError, "Particle preconditioner storage changed"):
        plan.set_solve_parameters(regularization=linear._lambda)
    graphs = linear._segment_graphs
    captures = graphs.captures["factor"] if graphs is not None else 0
    stats = beam.step()
    test.assertTrue(stats.converged, stats.status)
    test.assertIsNot(linear._masked_pcg_plan, plan)
    if graphs is not None and graphs.enabled:
        test.assertGreater(graphs.captures["factor"], captures)


def test_runs_repeat_and_graphs_replay(test, device):
    """Two SGS runs of the beam give bit-identical frames, and on CUDA a run with graphs equals the eager run."""
    graphs = (False, True) if wp.get_device(device).is_cuda else (False,)
    for sweeps in SWEEPS:
        with test.subTest(sweeps=sweeps):
            runs = [_frames(_beam(device, "fp32", _option(sweeps), use_cuda_graph=g), 3) for g in graphs]
            test.assertEqual(_frames(_beam(device, "fp32", _option(sweeps)), 3), runs[0])
            for run in runs[1:]:
                test.assertEqual(run, runs[0])


devices = get_test_devices()
for _test in (
    test_neighbor_lists_follow_the_mesh,
    test_application_matches_the_dense_sgs,
    test_sgs_meets_the_contract,
    test_forward_and_backward_blocks_are_transposes,
    test_without_neighbors_it_is_block_jacobi,
    test_other_actor_blocks_are_unchanged,
    test_sweeps_stay_definite_on_an_indefinite_mesh_block,
    test_nonfinite_neighbor_block_fails_the_factor,
    test_failed_pivot_climbs_the_ladder,
    test_checkpoints_cross_methods,
    test_storage_bindings,
    test_runs_repeat_and_graphs_replay,
):
    add_function_test(TestTetSgsPreconditioner, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
