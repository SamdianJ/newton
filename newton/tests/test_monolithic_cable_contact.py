# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cable self and inter-cable contact through the public coupled solver."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_material_state import snapshot
from scripts.monolithic_reference import cable_contact_oracle as oracle

R = 0.002  # cable radius [m]
L = 0.007  # rest edge length [m]
DENSITY = 0.015  # linear density [kg/m]


def cable_input(ids, points, *, radius=R, fixed_theta=None):
    """A soft cable through ``points[ids]`` with unit directors perpendicular to each edge of the FP32 Model."""
    ids = tuple(int(i) for i in ids)
    tangents = np.diff(np.asarray(points, dtype=np.float32).astype(np.float64)[list(ids)], axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    hint = np.where(np.abs(tangents[:, 1:2]) > 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    directors = hint - np.sum(hint * tangents, axis=1, keepdims=True) * tangents
    directors /= np.linalg.norm(directors, axis=1, keepdims=True)
    return SolverMonolithic.CableInput(
        particle_ids=ids,
        EA=1000.0,
        bending=np.eye(2) * 1e-4,
        GJ=1e-4,
        radius=radius,
        linear_density=DENSITY,
        rest_theta=np.zeros(len(ids) - 1),
        rest_director=directors,
        fixed_theta=np.zeros(len(ids) - 1, dtype=bool) if fixed_theta is None else np.asarray(fixed_theta, dtype=bool),
    )


def cable_contact_solver(
    points,
    chains,
    *,
    config=None,
    radii=None,
    fixed=(),
    fixed_theta=None,
    ground=None,
    gravity=(0.0, 0.0, 0.0),
    device="cpu",
    precision=SolverMonolithic.Precision.FP64,
    pcg_mode=SolverMonolithic.PCGMode.DIAGNOSTIC,
    use_cuda_graph=False,
    **options,
):
    """A solver over cables through ``points`` (lumped masses from the linear density) with cable contact.

    ``ground`` adds a fixed plane at that height, so shape contact also acts on the cables.
    """
    points = np.asarray(points, dtype=float)
    mass = np.zeros(len(points))
    for chain in chains:
        ids = list(chain)
        half = np.linalg.norm(np.diff(points[ids], axis=0), axis=1) * DENSITY / 2
        mass[ids[:-1]] += half
        mass[ids[1:]] += half
    mass[list(fixed)] = 0.0
    builder = newton.ModelBuilder(gravity=gravity)
    if ground is not None:
        builder.add_shape_plane(
            xform=wp.transform(wp.vec3(0.0, 0.0, ground), wp.quat_identity()),
            width=0.0,
            length=0.0,
            cfg=builder.ShapeConfig(density=0.0, margin=0.0),
        )
    for point, value in zip(points, mass, strict=True):
        builder.add_particle(tuple(point), (0.0, 0.0, 0.0), mass=float(value))
    model = builder.finalize(device=device)
    radii = [R] * len(chains) if radii is None else radii
    fixed_theta = [None] * len(chains) if fixed_theta is None else fixed_theta
    solver = SolverMonolithic(
        model,
        cable_inputs=[
            cable_input(chain, points, radius=r, fixed_theta=f)
            for chain, r, f in zip(chains, radii, fixed_theta, strict=True)
        ],
        cable_contact=config,
        friction_velocity_scale=0.01,
        mass_mode="lumped",
        precision=precision,
        pcg_mode=pcg_mode,
        use_cuda_graph=use_cuda_graph,
        **{"newton_max_iterations": 20, **options},
    )
    return solver, solver.create_state(dt=0.001)


def hairpin(leg=20, overlap=0.0004):
    """One cable folded into a hairpin whose legs press together; contact pairs are |i - j| >= 4 edges apart."""
    first = np.column_stack([L * np.arange(leg), np.zeros(leg), np.zeros(leg)])
    turn = np.array([[first[-1, 0] + 0.003, 0.0, 0.0018]])
    back = np.column_stack([first[::-1, 0], np.zeros(leg), np.full(leg, 2 * R - overlap)])
    points = np.vstack([first, turn, back])
    return points, [range(len(points))]


def strands(count=12, overlap=0.0004, shift=0.0):
    """Two parallel straight cables, the second laid on the first with the given overlap."""
    line = np.column_stack([L * np.arange(count), np.zeros(count), np.zeros(count)])
    upper = line + np.array([shift, 0.0, 2 * R - overlap])
    return np.vstack([line, upper]), [range(count), range(count, 2 * count)]


def hairpin_and_helix(pitch=0.0045):
    """The hairpin of ``hairpin`` followed by a second cable wound as a helix (default: turns 0.5 mm apart)."""
    points, _ = hairpin()
    u = np.linspace(0, 6 * np.pi, 120)
    helix = np.column_stack([0.02 * np.cos(u), 0.02 * np.sin(u), pitch * u / (2 * np.pi)]) + np.array([0, 0.2, 0])
    return np.vstack([points, helix]), [range(len(points)), range(len(points), len(points) + len(helix))]


def crossing(degrees=60.0, count=10, overlap=0.0004):
    """Two straight cables, the second laid across the first at ``degrees`` with the given overlap."""
    s = L * (np.arange(count) - (count - 1) / 2)
    lower = np.column_stack([s, np.zeros(count), np.zeros(count)])
    c, si = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    upper = np.column_stack([s * c + 0.0011, s * si + 0.0007, np.full(count, 2 * R - overlap)])
    return np.vstack([lower, upper]), [range(count), range(count, 2 * count)]


def groove(degrees=20.0, count=9, overlap=0.0004):
    """A straight cable pressed across the inside of a cable bent by ``2 * degrees`` at its middle vertex: samples
    near the bend project inside both arms (the concave side)."""
    s = 0.006 * (np.arange(count) - (count - 1) / 2)
    straight = np.column_stack([np.full(count, 0.0003), s, np.full(count, 2 * R - overlap)])
    vee = np.column_stack([s, np.zeros(count), np.abs(s) * np.tan(np.radians(degrees))])
    return np.vstack([straight, vee]), [range(count), range(count, 2 * count)]


def pool_tangent(solver, state, steps, h=1e-9):
    """The cable contact pool's signed and projected tangents and the central difference of its residual over the
    step displacements of the free particles, on those rows (FP64)."""
    from newton._src.solvers.monolithic.contact_pipeline import _remove_negative_factors  # noqa: PLC0415

    contact = solver._cable_contact
    contact.begin_step(state)
    rows = contact.rows.numpy()
    size = contact.pool.row_count

    def residual(values):
        contact.evaluate(wp.array(values, dtype=wp.vec3d, device=solver.model.device), 1e-3)
        if int(contact.flags.numpy()[0]) != 0:
            raise AssertionError("cable contact evaluation failed")
        return contact.pool.residual.result.numpy().astype(float)

    residual(steps)
    records = contact.pool.records
    count = int(records.triplet_count.numpy()[0])
    values = records.triplet_values.numpy()
    projected = wp.array(values, dtype=wp.float64, device=solver.model.device)
    zero = wp.zeros(1, dtype=int, device=solver.model.device)
    wp.launch(_remove_negative_factors, 32, [records, projected, zero, zero, 1], device=solver.model.device)
    matrices = []
    for triplets in (values, projected.numpy()):
        matrix = np.zeros((size, size))
        np.add.at(
            matrix, (records.triplet_rows.numpy()[:count], records.triplet_columns.numpy()[:count]), triplets[:count]
        )
        matrices.append(matrix)
    active = [rows[p] + axis for p in range(len(rows)) if rows[p] >= 0 for axis in range(3)]
    derivative = np.zeros((size, size))
    for p in range(len(rows)):
        if rows[p] < 0:
            continue
        for axis in range(3):
            moved = [steps.copy(), steps.copy()]
            moved[0][p, axis] += h
            moved[1][p, axis] -= h
            derivative[:, rows[p] + axis] = (residual(moved[0]) - residual(moved[1])) / (2 * h)
    # Leave the records of the given steps.
    residual(steps)
    window = np.ix_(active, active)
    return matrices[0][window], matrices[1][window], derivative[window]


def positive_factors(records, size, *, negative=False):
    """The sum of a contact pool's factor outer products with positive (or ``negative``) weight, ``size`` rows."""
    count = int(records.count.numpy()[0])
    offsets, supports = records.factor_offsets.numpy(), records.support_offsets.numpy()
    columns, values = records.factor_columns.numpy(), records.factor_values.numpy().astype(float)
    weights = records.factor_weights.numpy().astype(float)
    matrix = np.zeros((size, size))
    for factor in range(3 * count):
        weight = weights[factor]
        if (weight < 0) != negative or weight == 0:
            continue
        contact = factor // 3
        span = slice(offsets[factor], offsets[factor] + supports[contact + 1] - supports[contact])
        np.add.at(matrix, np.ix_(columns[span], columns[span]), weight * np.outer(values[span], values[span]))
    return matrix


def check_pool_tangent(test, device):
    """FP64 cable contact pools at a random step: the assembled tangent (the production response, slots and pool)
    equals the central difference of the pool residual over the free particles' steps. Cables crossing at 60
    degrees (pairs inside their segment, with tilt), parallel strands with fixed particles, a hairpin (self contact,
    straight and convex vertices) and a straight cable pressed into a bend (the concave side, where the vertex pair
    carries its subtracted Hessian). The projected tangent (the Gauss-Newton part) does not."""
    scenes = {
        "crossing": (*crossing(), {"self": False, "inter": True}, ()),
        "parallel-fixed": (*strands(count=8), {"self": False, "inter": True}, tuple(range(4))),
        "hairpin": (*hairpin(leg=10), {"self": True, "inter": False}, ()),
        "groove": (*groove(), {"self": False, "inter": True}, ()),
    }
    for name, (points, chains, config, fixed) in scenes.items():
        with test.subTest(scene=name):
            solver, state = cable_contact_solver(points, chains, config=config, fixed=fixed, device=device)
            steps = np.random.default_rng(0).normal(scale=2e-5, size=(len(points), 3))
            signed, projected, derivative = pool_tangent(solver, state, steps)
            scale = np.abs(derivative).max()
            test.assertGreater(scale, 0.0)
            # The difference quotient's error is near 1e-9 of the largest entry here.
            np.testing.assert_allclose(signed, derivative, rtol=0, atol=1e-7 * scale)
            test.assertGreater(np.abs(projected - derivative).max(), 1e-2 * scale)
            # The projected tangent is the positive-weight factor outer products alone.
            records, rows = solver._cable_contact.pool.records, solver._cable_contact.rows.numpy()
            active = [rows[p] + axis for p in range(len(rows)) if rows[p] >= 0 for axis in range(3)]
            positive = positive_factors(records, solver._cable_contact.pool.row_count)[np.ix_(active, active)]
            np.testing.assert_allclose(projected, positive, rtol=0, atol=1e-12 * scale)
            if name == "groove":
                # Vertex pairs on the concave side carry their subtracted Gauss-Newton term (signed slot).
                records = solver._cable_contact.pool.records
                weights = records.factor_weights.numpy().reshape(-1, 3)[: int(records.count.numpy()[0])]
                test.assertGreater(np.count_nonzero(weights[:, 1] < 0), 0)


def reference_gradient(solver, rest, chains, positions, *, stiffness=1e5, smoothing=1e-4):
    """FP64 reference energy and gradient over every allowed pair at ``positions``.

    The rest geometry is the Model's, whose particle positions are stored in FP32.
    """
    rest = np.asarray(rest, dtype=np.float32).astype(np.float64)
    ranges = [(min(c), max(c) + 1) for c in chains]
    radii = [R] * len(chains)
    contact = solver._cable_contact
    segments = oracle.segment_table(rest, ranges, radii)
    samples = oracle.sample_table(segments, contact.samples_per_edge)
    pairs = oracle.all_pairs(samples, segments, index_span=contact.index_exclusion, arc_factor=contact.arc_factor)
    energy, gradient, _ = oracle.evaluate(positions, segments, samples, pairs, stiffness=stiffness, smoothing=smoothing)
    return energy, gradient, (segments, samples, pairs)


def cloth_and_cable_solver(
    *, device=None, precision=SolverMonolithic.Precision.FP64, cable_contact=None, cloth_pair=False, **options
):
    """Two pressed cable strands and a separate cloth triangle with cloth and cable contact both enabled.

    ``cloth_pair`` adds a second triangle 5 mm above the first, inside the cloth contact radius. ``options`` go to
    the solver (for example ``pcg_mode`` and ``use_cuda_graph``).
    """
    points, chains = strands()
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    mass = np.zeros(len(points))
    for chain in chains:
        ids = list(chain)
        half = np.linalg.norm(np.diff(points[ids], axis=0), axis=1) * DENSITY / 2
        mass[ids[:-1]] += half
        mass[ids[1:]] += half
    for point, value in zip(points, mass, strict=True):
        builder.add_particle(tuple(point), (0.0, 0.0, 0.0), mass=float(value))
    first, face = builder.particle_count, builder.tri_count
    for x, y in ((0.0, 0.05), (0.03, 0.05), (0.0, 0.08)):
        builder.add_particle(wp.vec3(x, y, 0.0), wp.vec3(0.0), 0.00015)
    builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0)
    faces = [face]
    if cloth_pair:
        first, faces = builder.particle_count, [*faces, builder.tri_count]
        for x, y in ((0.0, 0.05), (0.03, 0.05), (0.0, 0.08)):
            builder.add_particle(wp.vec3(x, y, 0.005), wp.vec3(0.0), 0.00015)
        builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0)
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        cloth_inputs=[
            SolverMonolithic.ClothInput(triangle_ids=(f,), bending=(0.01, 0.01), thickness=0.01, surface_density=1)
            for f in faces
        ],
        cable_inputs=[cable_input(chain, points) for chain in chains],
        cloth_contact={"radius": 0.02, "normal_stiffness": 1e3, "candidate_capacity": 64},
        cable_contact={} if cable_contact is None else cable_contact,
        friction_velocity_scale=0.01,
        mass_mode="lumped",
        newton_max_iterations=20,
        precision=precision,
        **options,
    )
    return solver, solver.create_state(dt=0.001)


class TestMonolithicCableContact(unittest.TestCase):
    precisions = (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32)

    def test_published_force_matches_the_reference(self):
        """Pressed strands: the published contact force is minus the reference gradient at the published positions."""
        for precision in self.precisions:
            for shift in (0.0, 0.37 * L):
                points, chains = strands(shift=shift)
                solver, state = cable_contact_solver(points, chains, config={"self": False}, precision=precision)
                solver.step(state, state, solver.create_control(), dt=0.001)
                stats = solver.last_stats
                force = solver.get_contact_forces(state).particle_force.astype(float)
                positions = state.particle_q.numpy().astype(float)
                _, gradient, _ = reference_gradient(solver, points, chains, positions)
                with self.subTest(precision=precision.value, shift=shift):
                    self.assertFalse(stats.rolled_back, stats)
                    scale = np.abs(gradient).max()
                    self.assertGreater(scale, 0.0)
                    tolerance = 1e-11 if precision == SolverMonolithic.Precision.FP64 else 2e-3
                    np.testing.assert_allclose(force, -gradient, rtol=0, atol=tolerance * scale)
                    # Equal and opposite: no net force or torque on the pair of strands.
                    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=tolerance * scale)
                    np.testing.assert_allclose(np.cross(positions, force).sum(axis=0), 0.0, atol=tolerance * scale)

    def test_published_self_force_matches_the_reference(self):
        """Self contact (hairpin; hairpin and a helix with pressed turns): the force is minus the reference gradient.

        The reference counts every allowed self pair of both cables, so a device predicate stricter than the
        self-exclusion rule would show as a missing force here; forces balance with no net torque.
        """
        pressed = hairpin_and_helix(pitch=2 * R - 0.0002)
        for precision in self.precisions:
            for name, (points, chains) in (("hairpin", hairpin()), ("hairpin_and_pressed_helix", pressed)):
                solver, state = cable_contact_solver(points, chains, config={}, precision=precision)
                solver.step(state, state, solver.create_control(), dt=0.001)
                stats = solver.last_stats
                force = solver.get_contact_forces(state).particle_force.astype(float)
                positions = state.particle_q.numpy().astype(float)
                _, gradient, _ = reference_gradient(solver, points, chains, positions)
                with self.subTest(precision=precision.value, scene=name):
                    self.assertFalse(stats.rolled_back, stats)
                    scale = np.abs(gradient).max()
                    self.assertGreater(scale, 0.0)
                    tolerance = 1e-11 if precision == SolverMonolithic.Precision.FP64 else 2e-3
                    np.testing.assert_allclose(force, -gradient, rtol=0, atol=tolerance * scale)
                    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=tolerance * scale)
                    np.testing.assert_allclose(np.cross(positions, force).sum(axis=0), 0.0, atol=tolerance * scale)
                    for chain in chains:
                        # Every cable carries contact force (the helix through its pressed turns).
                        self.assertGreater(np.abs(force[list(chain)]).max(), 0.1 * scale)

    def test_lateral_pull_over_a_pressed_strand_converges(self):
        """A strand pressed by 3.5 N onto a fixed parallel one and pulled sideways rolls around its crown. The pair
        tangent carries the distance's second-order term, whose negative lateral stiffness -N / d the Gauss-Newton
        tangent lacked: Newton then contracted by about 0.85 per iterate and used all 40 in FP64, 38 frictionless
        and all 40 with friction in FP32 (P9f-NRM-01). Frictionless and with sliding friction alike, in both
        precisions, the step now converges quadratically (FP64 4 and 9 iterations, FP32 3 and 9)."""
        press, dt = 3.5, 1e-3
        cases = itertools.product(self.precisions, ((0.0, 0.1, 6), (0.35, 1.1, 12)))
        for precision, (friction, pull, limit) in cases:
            points, chains = strands(count=12, overlap=0.0)
            lower, upper = list(chains[0]), list(chains[1])
            config = {"self": False, "inter": True}
            if friction:
                config.update(friction_coefficient=friction, friction_velocity_scale=0.01)
            solver, state = cable_contact_solver(
                points, chains, fixed=lower, config=config, newton_max_iterations=40, precision=precision
            )
            mass = solver.model.particle_mass.numpy().astype(np.float64)
            share = mass[upper] / mass[upper].sum()
            force = np.zeros_like(state.particle_q.numpy())
            force[upper, 2] = -press * share
            control = solver.create_control()
            for _ in range(20):
                state.particle_f.assign(force)
                solver.step(state, state, control, dt=dt)
                state.particle_qd.zero_()
                solver.reset_state(state, dt=dt)
            force[upper, 1] = pull * 0.35 * press * share
            state.particle_f.assign(force)
            solver.step(state, state, control, dt=dt)
            stats = solver.last_stats
            with self.subTest(precision=precision.value, friction=friction):
                message = f"{stats.status.value} after {stats.nonlinear_iterations} iterations"
                self.assertEqual(stats.status, SolverMonolithic.Status.SUCCESS, message)
                self.assertLessEqual(stats.nonlinear_iterations, limit, message)

    def test_pool_tangent_is_the_residual_derivative(self):
        """FP64 cable contact pools at a random step: the assembled tangent equals the residual's difference
        (``check_pool_tangent``)."""
        check_pool_tangent(self, "cpu")

    def test_projected_search_assembly_drops_the_curvature_blocks(self):
        """A projected search assembly appends the cable pool after the other producers' triplets and removes its
        second-order blocks and negative-weight factors there (pressed strands; a strand pressed into a fixed bend,
        whose concave-side vertex pairs carry a negative Gauss-Newton term): the signed and projected global matrices
        differ by exactly those."""
        import scipy.sparse as sparse

        scenes = (("strands", strands(count=12, overlap=0.0004), ()), ("groove", groove(), tuple(range(9, 18))))
        for name, (points, chains), fixed in scenes:
            solver, state = cable_contact_solver(points, chains, config={"self": False, "inter": True}, fixed=fixed)
            solver.step(state, state, solver.create_control(), dt=1e-3)
            size = solver._coordinates.size
            solver._problem.evaluate_accepted(1e-3)
            matrices = {}
            for project in (False, True):
                solver._assemble(0, project_contact=project)
                bsr = solver._linear.k_global_scalar_bsr
                offsets = bsr.offsets.numpy()[: size + 1]
                matrices[project] = sparse.csr_matrix(
                    (bsr.values.numpy()[: offsets[size]].astype(float), bsr.columns.numpy()[: offsets[size]], offsets),
                    shape=(size, size),
                ).toarray()
            contact = solver._cable_contact
            records = contact.pool.records
            count = int(records.count.numpy()[0])
            removed = positive_factors(records, size, negative=True)
            offsets, supports = records.triplet_offsets.numpy(), records.support_offsets.numpy()
            weights = records.factor_weights.numpy().reshape(-1, 3)
            rows, columns, values = (
                getattr(records, n).numpy() for n in ("triplet_rows", "triplet_columns", "triplet_values")
            )
            for i in range(count):
                width = supports[i + 1] - supports[i]
                first = offsets[i] + int(np.count_nonzero(weights[i])) * width * width
                span = slice(first, offsets[i + 1])
                np.add.at(removed, (rows[span], columns[span]), values[span])
            with self.subTest(scene=name):
                self.assertEqual(solver.last_stats.status, SolverMonolithic.Status.SUCCESS)
                self.assertGreater(int(contact._append_base.numpy()[0]), 0)
                self.assertGreater(np.abs(removed).max(), 0.0)
                if name == "groove":
                    self.assertGreater(np.count_nonzero(weights[:count, 1] < 0), 0)
                np.testing.assert_allclose(
                    matrices[False] - matrices[True], removed, rtol=0, atol=1e-12 * np.abs(removed).max()
                )

    def test_pressed_into_a_groove_settles(self):
        """A strand pressed by 1 N across four fixed V-bent cables (bends of 20 degrees, the concave side) settles with
        every step converging in at most 6 iterations, in FP64 and FP32. Without the concave vertex pairs' and the
        distances' second-order terms FP64 used 15-16 and FP32 up to 9."""
        n, m = 9, 12
        s = 0.006 * (np.arange(n) - (n - 1) / 2)
        straight = np.column_stack([np.full(m, 0.0003), 0.006 * (np.arange(m) - (m - 1) / 2), np.full(m, 2 * R + 2e-4)])
        cradles = [
            np.column_stack([s, np.full(n, y), np.abs(s) * np.tan(np.radians(10.0))])
            for y in (-0.02, -0.0067, 0.0067, 0.02)
        ]
        points = np.vstack([straight, *cradles])
        chains = [range(m)] + [range(m + k * n, m + (k + 1) * n) for k in range(4)]
        upper, lower = list(range(m)), list(range(m, m + 4 * n))
        for precision in self.precisions:
            solver, state = cable_contact_solver(
                points,
                chains,
                fixed=lower,
                config={"self": False, "inter": True},
                newton_max_iterations=40,
                precision=precision,
            )
            mass = solver.model.particle_mass.numpy().astype(np.float64)
            force = np.zeros_like(state.particle_q.numpy())
            force[upper, 2] = -1.0 * mass[upper] / mass[upper].sum()
            control = solver.create_control()
            iterations = []
            for _ in range(10):
                state.particle_f.assign(force)
                solver.step(state, state, control, dt=1e-3)
                self.assertEqual(solver.last_stats.status, SolverMonolithic.Status.SUCCESS)
                iterations.append(solver.last_stats.nonlinear_iterations)
                state.particle_qd.zero_()
                solver.reset_state(state, dt=1e-3)
            with self.subTest(precision=precision.value):
                self.assertLessEqual(max(iterations), 6, iterations)
                # Resting in the grooves, above the cradles' crowns (the strand neither sank through nor rose).
                height = state.particle_q.numpy()[upper, 2].astype(float)
                self.assertTrue(np.all((height > 0.0) & (height < 2 * R)), height)

    def test_gauge_decision_is_unchanged_by_contact(self):
        """At the step's first evaluation the twist residual and the gauge decision equal those without contact."""
        points, chains = strands()
        seen = {}
        for config in (None, {}):
            solver, state = cable_contact_solver(points, chains, config=config)
            gauges = solver._gauges
            original = gauges.qualify

            def qualify(owner, checks=None, gauges=gauges, original=original, key=config is None):
                if key not in seen:
                    raw = [block.raw.numpy()[3 * len(block.ids) :].copy() for block in owner._cables]
                    original(owner, checks)
                    seen[key] = (raw, gauges.blocked.numpy().copy(), gauges.pins.numpy().copy())
                    return None
                return original(owner, checks)

            gauges.qualify = qualify
            solver.step(state, state, solver.create_control(), dt=0.001)
            self.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
            self.assertTrue(gauges.eligible.numpy().any())
        (raw_on, blocked_on, pins_on), (raw_off, blocked_off, pins_off) = seen[False], seen[True]
        for on, off in zip(raw_on, raw_off, strict=True):
            np.testing.assert_array_equal(on, off)
        np.testing.assert_array_equal(blocked_on, blocked_off)
        np.testing.assert_array_equal(pins_on, pins_off)

    def test_candidates_obey_both_exclusions(self):
        """Self bounds equal the reference rule; every candidate is allowed; adjacent helix turns are candidates."""
        points, chains = hairpin_and_helix()
        solver, state = cable_contact_solver(points, chains, config={})
        contact = solver._cable_contact
        tables = contact.host_tables
        segments, samples = tables["segments"], tables["samples"]
        count = len(segments["first"])
        sample, target = np.divmod(np.arange(len(samples["edge"]) * count), count)
        allowed = oracle.allowed(samples, segments, sample, target, index_span=3, arc_factor=np.pi / 2)
        allowed = allowed.reshape(len(samples["edge"]), count)
        same = segments["cable"][samples["edge"]][:, None] == segments["cable"][None, :]
        expected = np.where((allowed & same).any(axis=1), np.argmax(allowed & same, axis=1), count)
        np.testing.assert_array_equal(tables["self_bounds"], expected)
        solver.step(state, state, solver.create_control(), dt=0.001)
        self.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
        pairs = contact.pairs.numpy()[: contact._candidate_count]
        segment_pairs = pairs[pairs[:, 2] == 0]
        self.assertTrue(np.all(allowed[segment_pairs[:, 0], segment_pairs[:, 1]]))
        # Vertex pairs come only with both of their segments, and the flags match those pairs.
        keys = {(int(s), int(j)) for s, j in segment_pairs[:, :2]}
        for s, j, _, _bits in pairs[pairs[:, 2] == 1]:
            self.assertIn((s, j), keys)
            self.assertIn((s, j + 1), keys)
        for s, j, _, bits in segment_pairs:
            self.assertEqual(
                bool(bits & 2), (s, j + 1) in keys and segments["cable"][j] == segments["cable"][min(j + 1, count - 1)]
            )
            self.assertEqual(
                bool(bits & 1), j > 0 and (s, j - 1) in keys and segments["cable"][j] == segments["cable"][j - 1]
            )
        helix = segments["cable"][segment_pairs[:, 1]] == 1
        self.assertGreater(np.count_nonzero(helix & (segments["cable"][samples["edge"][segment_pairs[:, 0]]] == 1)), 50)
        hairpin_legs = (segments["cable"][segment_pairs[:, 1]] == 0) & (
            segment_pairs[:, 1] - samples["edge"][segment_pairs[:, 0]] > 3
        )
        self.assertGreater(np.count_nonzero(hairpin_legs), 50)

    def test_contact_adds_no_twist_reaction(self):
        """Contact acts on centerline positions only: its residual on twist rows and the cable torque stay zero."""
        solver, state = cable_contact_solver(*hairpin(), config={})
        solver.step(state, state, solver.create_control(), dt=0.001)
        self.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
        contact = solver._cable_contact
        residual = contact.pool.residual.result.numpy()
        theta_rows = np.asarray(solver._actors.maps["theta_to_global"])
        theta_rows = theta_rows[theta_rows >= 0]
        self.assertGreater(len(theta_rows), 0)
        self.assertGreater(np.abs(residual).max(), 0.0)
        np.testing.assert_array_equal(residual[theta_rows], 0.0)
        producer = next(p for p in solver._problem.producers if p.name == "cable_contact")
        self.assertEqual(producer._reactions.jobs.size, 3 * sum(len(block.ids) for block in solver._cables))
        np.testing.assert_array_equal(state._monolithic_coupled.contact_cable_torque.numpy(), 0.0)

    def test_invalid_configuration_names_the_field(self):
        """Every invalid key or value is rejected at construction and names its field."""
        points, chains = strands()
        for config, pattern in (
            ({"mu": 0.1}, "Unknown cable contact fields: \\['mu'\\]"),
            ({"friction": 0.1}, "friction"),
            ({"self": False, "inter": False}, "self or inter"),
            ({"self": 1}, "bool"),
            ({"normal_stiffness": 0.0}, "normal_stiffness"),
            ({"normal_stiffness": float("nan")}, "normal_stiffness"),
            ({"normal_stiffness": True}, "normal_stiffness"),
            ({"normal_stiffness": 1e300}, "normal_stiffness"),
            ({"index_exclusion": 2}, "index_exclusion"),
            ({"index_exclusion": 3.0}, "index_exclusion"),
            ({"arc_exclusion_factor": -1.0}, "arc_exclusion_factor"),
            ({"samples_per_edge": 4}, "samples_per_edge"),
            ({"candidate_capacity": -1}, "candidate_capacity"),
            ({"support_capacity": 1.5}, "support_capacity"),
            ({"candidate_padding": -0.001}, "candidate_padding"),
            ("on", "dict"),
        ):
            precision = SolverMonolithic.Precision.FP32 if config == {"normal_stiffness": 1e300} else None
            options = {} if precision is None else {"precision": precision}
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, pattern):
                cable_contact_solver(points, chains, config=config, **options)
        with self.assertRaisesRegex(ValueError, "longer than 4 x"):
            cable_contact_solver(points, chains, config={}, radii=[R, 0.0015])
        # 7 mm edges at r = 2 mm next to 5 mm edges at r = 1.5 mm: only self contact (own radii) allows it.
        mixed = np.vstack(
            [
                np.column_stack([L * np.arange(6), np.zeros(6), np.zeros(6)]),
                np.column_stack([0.005 * np.arange(6), np.full(6, 0.05), np.zeros(6)]),
            ]
        )
        cable_contact_solver(mixed, [range(6), range(6, 12)], config={"inter": False}, radii=[R, 0.0015])
        with self.assertRaisesRegex(ValueError, "smallest contact radius 0.0015 m"):
            cable_contact_solver(mixed, [range(6), range(6, 12)], config={}, radii=[R, 0.0015])
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for x, y in ((0.0, 0.0), (0.03, 0.0), (0.0, 0.03)):
            builder.add_particle(wp.vec3(x, y, 0.0), wp.vec3(0.0), 0.00015)
        builder.add_triangle(0, 1, 2, tri_ke=2, tri_ka=3, tri_kd=0)
        cloth = SolverMonolithic.ClothInput(triangle_ids=(0,), bending=(0.01, 0.01), thickness=0.01, surface_density=1)
        with self.assertRaisesRegex(ValueError, "requires cable_inputs"):
            SolverMonolithic(builder.finalize(), cloth_inputs=[cloth], cable_contact={}, friction_velocity_scale=0.01)

    def test_configuration_enters_the_checkpoint_identity(self):
        """Enabling cable contact or changing its configuration rejects an older checkpoint unchanged."""
        points, chains = strands()
        solver, state = cable_contact_solver(points, chains, config={})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cable.npz"
            solver.save_checkpoint(state, path)
            for config, accepted in (({}, True), ({"normal_stiffness": 2e5}, False), (None, False)):
                other, target = cable_contact_solver(points, chains, config=config)
                before = snapshot(target)
                with self.subTest(config=config):
                    if accepted:
                        other.load_checkpoint(target, path)
                    else:
                        with self.assertRaises(ValueError):
                            other.load_checkpoint(target, path)
                        for name, value in before.items():
                            np.testing.assert_array_equal(snapshot(target)[name], value, err_msg=name)

    def test_disabled_contact_builds_nothing(self):
        """Without cable_contact nothing new is built: no contact, producer, state field or triplet capacity."""
        points, chains = strands()
        disabled, disabled_state = cable_contact_solver(points, chains, config=None)
        enabled, enabled_state = cable_contact_solver(points, chains, config={})
        # Only an enabled cable contact adds its state fields (schema 9); without it the trunk material layout stays 6.
        versions = [s._monolithic_coupled.schema_version.numpy().tolist() for s in (enabled_state, disabled_state)]
        self.assertEqual(versions, [[9], [6]])
        self.assertFalse(hasattr(disabled_state._monolithic_coupled, "cable_contact_summary"))
        self.assertIsNone(disabled._cable_contact)
        self.assertNotIn("cable_contact", [p.name for p in disabled._problem.producers])
        self.assertIn("cable_contact", [p.name for p in enabled._problem.producers])
        self.assertNotIn("cable_contact", disabled._coupled_config)
        extra = enabled._cable_contact.pool.triplet_capacity
        self.assertEqual(
            enabled._linear.capacities.global_scalar_triplet_count,
            disabled._linear.capacities.global_scalar_triplet_count + extra,
        )

    def test_cloth_and_cable_contact_together(self):
        """Cloth and cable contact construct and step together; cable contact only pairs cable samples and segments."""
        solver, state = cloth_and_cable_solver()
        # Both contacts add their state fields: schema 10.
        self.assertEqual(state._monolithic_coupled.schema_version.numpy().tolist(), [10])
        solver.step(state, state, solver.create_control(), dt=0.001)
        self.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
        names = [p.name for p in solver._problem.producers]
        self.assertLess(names.index("cloth_contact"), names.index("cable_contact"))
        contact = solver._cable_contact
        pairs = contact.pairs.numpy()[: contact._candidate_count]
        cable_particles = set(contact.particles.tolist())
        segments = contact.host_tables["segments"]
        targets = contact.particles[segments["first"][pairs[:, 1]]]
        self.assertTrue(set(targets.tolist()) <= cable_particles)
        self.assertGreater(len(pairs), 0)
        # Both diagnostics are published; the strands are two cables, so their pairs are inter-cable.
        cable = solver.get_cable_contact_diagnostics(state)
        self.assertEqual(solver.get_cloth_contact_diagnostics(state)["method"], "point-cloud")
        self.assertGreater(cable["inter"]["active"], 0)
        self.assertEqual(cable["self"]["candidates"], 0)

    def test_diagnostics_off_and_on(self):
        """Without cable contact the accessor reports it off; with it, counts, loads and overlap are consistent."""
        points, chains = strands()
        disabled, disabled_state = cable_contact_solver(points, chains, config=None)
        self.assertEqual(disabled.get_cable_contact_diagnostics(disabled_state), {"method": "off", "enabled": False})
        solver, state = cable_contact_solver(points, chains, config={"self": False})
        # At rest every normal is vertical, so the summed compressive load is the vertical contact force on the
        # upper strand (the vertex pairs subtract the double count at its interior vertices in both).
        contact = solver._cable_contact
        contact.begin_step(state)
        contact.evaluate(wp.zeros_like(state.particle_q), 0.001)
        force = contact.pool.force.result.numpy().reshape(-1, 3)
        self.assertAlmostEqual(
            float(contact.summary.numpy()[2]), float(force[list(chains[1]), 2].sum()), delta=1e-12 * np.abs(force).sum()
        )
        self.assertGreater(float(contact.summary.numpy()[2]), 0.0)
        solver.step(state, state, solver.create_control(), dt=0.001)
        self.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
        result = solver.get_cable_contact_diagnostics(state)
        self.assertEqual((result["method"], result["enabled"], result["force_valid"]), ("cable-contact", True, True))
        inter = result["inter"]
        self.assertGreater(inter["candidates"], 0)
        self.assertTrue(0 < inter["active"] <= inter["candidates"])
        self.assertGreater(inter["compressive_load_N"], 0.0)
        # Independent FP64 check from the published positions: cable 0 samples (three Gauss points per edge
        # and both free ends) against the segments of cable 1, as counted one way between cables.
        x = state.particle_q.numpy().astype(np.float64)
        lower, upper = x[list(chains[0])], x[list(chains[1])]
        gauss = np.array([0.5 - 0.5 * np.sqrt(0.6), 0.5, 0.5 + 0.5 * np.sqrt(0.6)])
        samples = np.vstack(
            [
                lower[0],
                lower[-1],
                ((1 - gauss)[None, :, None] * lower[:-1, None] + gauss[None, :, None] * lower[1:, None]).reshape(-1, 3),
            ]
        )
        a, e = upper[:-1], upper[1:] - upper[:-1]
        t = np.clip(np.einsum("sij,ij->si", samples[:, None] - a[None], e) / np.einsum("ij,ij->i", e, e), 0.0, 1.0)
        distance = np.linalg.norm(samples[:, None] - (a[None] + t[..., None] * e[None]), axis=2).min(axis=1)
        expected = max(0.0, float((2 * R - distance).max()))
        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(inter["max_overlap_m"], expected, delta=1e-12)
        self.assertEqual(
            result["self"], {"candidates": 0, "active": 0, "compressive_load_N": 0.0, "max_overlap_m": 0.0}
        )
        np.testing.assert_array_equal(
            result["particle_force_N"], state._monolithic_coupled.cable_contact_particle_force.numpy()
        )
        self.assertGreaterEqual(solver.last_stats.variational["cable_used_shift_max"], 0.0)


@unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
class TestMonolithicCableContactCUDA(unittest.TestCase):
    def test_pool_tangent_is_the_residual_derivative(self):
        """The CPU test's scenes on CUDA (``check_pool_tangent``)."""
        check_pool_tangent(self, "cuda:0")

    def test_published_forces_match_the_reference(self):
        """On CUDA with production PCG and CUDA graphs, inter-cable (pressed strands) and self contact (hairpin)
        forces are minus the reference gradient at the published positions, balanced and torque-free."""
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            for name, (points, chains), config in (("strands", strands(), {"self": False}), ("hairpin", hairpin(), {})):
                solver, state = cable_contact_solver(
                    points,
                    chains,
                    config=config,
                    precision=precision,
                    device="cuda:0",
                    pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
                    use_cuda_graph=True,
                )
                # One step, as on CPU (the pressed strands separate after it); its later Newton iterations replay
                # the graphs the first one captured.
                solver.step(state, state, solver.create_control(), dt=0.001)
                self.assertFalse(solver.last_stats.rolled_back, solver.last_stats)
                force = solver.get_contact_forces(state).particle_force.astype(float)
                positions = state.particle_q.numpy().astype(float)
                _, gradient, _ = reference_gradient(solver, points, chains, positions)
                with self.subTest(precision=precision.value, scene=name):
                    replays = sum(s["replays"] for s in solver._graphs.summary()["segments"].values())
                    self.assertGreater(replays, 0)
                    scale = np.abs(gradient).max()
                    self.assertGreater(scale, 0.0)
                    tolerance = 1e-11 if precision == SolverMonolithic.Precision.FP64 else 2e-3
                    np.testing.assert_allclose(force, -gradient, rtol=0, atol=tolerance * scale)
                    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=tolerance * scale)
                    np.testing.assert_allclose(np.cross(positions, force).sum(axis=0), 0.0, atol=tolerance * scale)


if __name__ == "__main__":
    unittest.main()
