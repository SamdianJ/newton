# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""RIGID-DIAG-01: a non-positive assembled diagonal from the finite negative curvature of the contact energy.

A rigid sample pressed into a convex target loses penetration when it slides tangentially: the exact Hessian of
the penalty energy has the tangential part -load * H of the target field, negative on a convex target. Pressed
deep enough, that term exceeds the inertia m/h^2 and the exact step Hessian has non-positive diagonal entries.
Such a configuration must publish (the bug: every step rolls back with INVALID_DIAGONAL), while the scaling still
rejects what is an assembly error: a negative factor on a flat target, a non-positive dynamic (inertia) diagonal,
a non-finite entry (and, at the kernel level, a missing diagonal, see test_monolithic_linear_assembly).

Before the fix the two "publishes" tests failed with INVALID_DIAGONAL rollbacks; the characterization and the
controls pass before and after. A Newton round whose signed tangent fails the scaling takes its direction from the
projected contact tangent (``Stats.variational["projected_search"]``); the final validation keeps the signed law,
so a sign error that persists to the published iterate still rolls the step back. One present only at searched
iterates is searched past like curvature (``test_sign_error_only_at_the_predictor_is_searched_past``).
"""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_contact_actor_pairs import native_batch, query
from newton.tests.test_monolithic_contact_components import batch_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices

RADIUS = 0.1  # static sphere [m]
HALF = 0.01  # box half extent [m]
DENSITY = 1000.0  # box mass 8 g, translational inertia m/h^2 = 115.2 N/m at h = 1/120 s
DT = 1.0 / 120.0
DEEP = RADIUS + HALF - 0.007  # box center height: the bottom face 7 mm inside the sphere


def sphere_box(device, precision, *, z=DEEP, mu=0.0, search="signed"):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_shape_sphere(
        body=-1, radius=RADIUS, cfg=builder.ShapeConfig(margin=0.0, density=0.0, has_particle_collision=False)
    )
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
    builder.add_articulation([builder.add_joint_free(body)])
    builder.add_shape_box(
        body,
        hx=HALF,
        hy=HALF,
        hz=HALF,
        cfg=builder.ShapeConfig(margin=0.0, density=DENSITY, has_particle_collision=False),
    )
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model,
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        friction_velocity_scale=0.01,
        contact_stiffness=1e7,
        friction_coefficient=mu,
        alignment_policy="mask",
        publish_policy="current_iterate",
        newton_max_iterations=20,
        contact_search_tangent=search,
    )
    return model, run


def sliding_box(device, precision, *, search="signed"):
    """A box sliding on the ground plane (flat target, H = 0) 1 mm deep, friction 0.5: positive tangential weights."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = builder.ShapeConfig(margin=0.0, density=0.0, mu=0.5, has_particle_collision=False)
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=cfg)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, HALF - 0.001), wp.quat_identity()))
    joint = builder.add_joint_free(body)
    builder.add_articulation([joint])
    start = builder.joint_qd_start[joint]
    builder.joint_qd[start : start + 6] = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    builder.add_shape_box(
        body,
        hx=HALF,
        hy=HALF,
        hz=HALF,
        cfg=builder.ShapeConfig(margin=0.0, density=DENSITY, mu=0.5, has_particle_collision=False),
    )
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model,
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        friction_velocity_scale=0.01,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        alignment_policy="mask",
        publish_policy="current_iterate",
        newton_max_iterations=20,
        contact_search_tangent=search,
    )
    return model, run


def com_z(run, state):
    return float(state._monolithic_coupled.rigid_com.numpy()[0, 2])


def snapshot(run, state):
    h = state._monolithic_coupled
    return [h.rigid_com.numpy().copy(), h.rigid_rotation.numpy().copy(), h.rigid_v_com.numpy().copy()]


def test_concave_contact_hessian_is_exact(test, device):
    """Characterization (FP64): the box's translation block of the contact tangent is the central difference of the
    frictionless residual (the sphere is an exact distance field, nothing is dropped), and with the inertia m/h^2
    the exact step Hessian has negative x and y diagonal entries: the curvature is the energy's, not an assembly
    sign error."""
    model, run = sphere_box(device, "fp64")
    state = run.create_state(dt=DT)
    batch = native_batch(run)
    query(batch, run, state, start=True)
    query(batch, run, state)
    rows = run._rigid.actors[0].dof_start + np.arange(3)
    block = batch_matrix(batch)[np.ix_(rows, rows)]
    history = state._monolithic_coupled
    com = history.rigid_com.numpy().astype(np.float64)
    h = 1e-8
    columns = []
    for axis in range(3):
        values = []
        for sign in (1, -1):
            shifted = com.copy()
            shifted[0, axis] += sign * h
            history.rigid_com.assign(shifted)
            query(batch, run, state)
            values.append(batch.pool.residual.result.numpy()[rows].copy())
        history.rigid_com.assign(com)
        columns.append((values[0] - values[1]) / (2 * h))
    derivative = np.stack(columns, axis=1)
    np.testing.assert_allclose(block, derivative, rtol=0, atol=1e-5 * np.abs(derivative).max())
    inertia = float(model.body_mass.numpy()[0]) / DT**2
    for axis in (0, 1):
        test.assertLess(derivative[axis, axis] + inertia, -0.5 * inertia, derivative)
    test.assertGreater(derivative[2, 2] + inertia, inertia)


def test_concave_contact_energy_publishes(test, device):
    """The bug: the configuration above rolls back with INVALID_DIAGONAL at every step. It must publish three steps,
    in FP64 and FP32, without rollback, and the box must be pushed out of the sphere."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            _model, run = sphere_box(device, precision)
            state, control = run.create_state(dt=DT), run.create_control()
            z0 = com_z(run, state)
            for step in range(3):
                run.step(state, state, control, dt=DT)
                stats = run.last_stats
                test.assertFalse(stats.rolled_back, f"step {step}: {stats.status.value} {stats.failure_reason}")
                test.assertNotIn("INVALID_DIAGONAL", stats.failure_reason or "")
                if step == 0:
                    # The predictor's round met the non-positive diagonal and searched with the projected tangent;
                    # both of its assemblies count (signed, projected, then the next round and the final validation).
                    test.assertIn(0, stats.variational.get("projected_search", []))
                    test.assertEqual(stats.matrix_assembly_count, 4)
            test.assertTrue(np.isfinite(snapshot(run, state)[0]).all())
            test.assertGreater(com_z(run, state), z0)


def _inject(records, value):
    """Replace the largest tangential factor weight of one contact (and its COO block) by ``value``."""
    n = int(records.count.numpy()[0])
    w = records.factor_weights.numpy()
    tangential = [(abs(w[3 * c + a]), c, a) for c in range(n) for a in (1, 2) if w[3 * c + a] != 0]
    if not tangential:
        return None
    _, c, a = max(tangential)
    supports = records.support_offsets.numpy()
    triplets = records.triplet_offsets.numpy()
    factors = records.factor_offsets.numpy()
    factor_values = records.factor_values.numpy()
    values = records.triplet_values.numpy()
    k = int(supports[c + 1] - supports[c])
    order = [b for b in range(3) if w[3 * c + b] != 0].index(a)
    start = int(triplets[c]) + order * k * k
    first = factors[3 * c + a]
    factor = factor_values[first : first + k].astype(np.float64)
    values[start : start + k * k] = (value * np.outer(factor, factor)).ravel()
    w[3 * c + a] = value
    records.triplet_values.assign(values)
    records.factor_weights.assign(w)
    return c, a


def _with_injected_factor(run, value, *, count=None):
    """Every contact assembly sees the injected factor (search and final signed assemblies alike), or only the
    first ``count`` assemblies."""
    pipeline = run._contact
    original = pipeline.assemble_tangent
    seen = []

    def assemble_tangent(assembly):
        if count is None or len(seen) < count:
            seen.append(_inject(pipeline.pool.records, value))
        return original(assembly)

    pipeline.assemble_tangent = assemble_tangent
    return seen


def test_flat_target_negative_factor_is_rejected(test, device):
    """Control: a negative tangential factor on the ground plane (zero field curvature) is an assembly sign error,
    not energy curvature. With the default search tangent and with the projected one, the step must still roll
    back with INVALID_DIAGONAL and leave the state unchanged. Without the injection the same step publishes."""
    for search in ("signed", "positive_semidefinite"):
        for precision in ("fp64", "fp32"):
            with test.subTest(search=search, precision=precision):
                _model, run = sliding_box(device, precision, search=search)
                state, control = run.create_state(dt=DT), run.create_control()
                run.step(state, state, control, dt=DT)
                test.assertFalse(run.last_stats.rolled_back, run.last_stats.failure_reason)
                # A positive tangent needs no projected round.
                test.assertNotIn("projected_search", run.last_stats.variational)
                _model, run = sliding_box(device, precision, search=search)
                state, control = run.create_state(dt=DT), run.create_control()
                before = snapshot(run, state)
                seen = _with_injected_factor(run, -1e7)
                run.step(state, state, control, dt=DT)
                test.assertTrue(any(s is not None for s in seen))
                stats = run.last_stats
                test.assertTrue(stats.rolled_back)
                test.assertIn("INVALID_DIAGONAL", stats.failure_reason or "")
                # The search rounds projected the error away; the final signed validation rejected it.
                test.assertNotIn("projected_search_failed", stats.variational)
                if search == "signed":
                    test.assertIn(0, stats.variational.get("projected_search", []))
                else:
                    # The projected search tangent never needs the fallback.
                    test.assertNotIn("projected_search", stats.variational)
                for a, b in zip(before, snapshot(run, state), strict=True):
                    np.testing.assert_array_equal(a, b)


def test_sign_error_only_at_the_predictor_is_searched_past(test, device):
    """The limit of the control above: a sign error injected into the predictor's assembly only is indistinguishable
    there from curvature. Its round searches with the projected tangent, the later rounds and the final validation
    see the signed tangent without it, and the step publishes. Forces and trials never saw the error."""
    _model, run = sliding_box(device, "fp64")
    state, control = run.create_state(dt=DT), run.create_control()
    seen = _with_injected_factor(run, -1e7, count=1)
    run.step(state, state, control, dt=DT)
    stats = run.last_stats
    test.assertIsNotNone(seen[0])
    test.assertFalse(stats.rolled_back, stats.failure_reason)
    test.assertEqual(stats.variational.get("projected_search"), [0])


def test_nonfinite_contact_entry_is_rejected(test, device):
    """Control: a non-finite contact tangent entry fails the step (no publication, state unchanged)."""
    for search in ("signed", "positive_semidefinite"):
        with test.subTest(search=search):
            _model, run = sliding_box(device, "fp64", search=search)
            state, control = run.create_state(dt=DT), run.create_control()
            before = snapshot(run, state)
            _with_injected_factor(run, float("nan"))
            run.step(state, state, control, dt=DT)
            stats = run.last_stats
            test.assertTrue(stats.rolled_back)
            # Judged as a contribution before any scaling: the projected round never runs.
            test.assertEqual(stats.failure_reason, "NONFINITE_CONTRIBUTION")
            test.assertNotIn("projected_search", stats.variational)
            for a, b in zip(before, snapshot(run, state), strict=True):
                np.testing.assert_array_equal(a, b)


def test_nonpositive_inertia_row_is_rejected(test, device):
    """Control: in the concave configuration, a zero or negative dynamic (inertia) diagonal on the box's x row is
    still INVALID_DIAGONAL, whatever explains the assembled row: the fix may accept negative curvature only
    against a finite positive inertia."""
    for value in (0.0, -1.0):
        for search in ("signed", "positive_semidefinite"):
            with test.subTest(value=value, search=search):
                _model, run = sphere_box(device, "fp64", search=search)
                state, control = run.create_state(dt=DT), run.create_control()
                row = int(run._rigid.rows_numpy[0, 0])
                linear = run._linear
                original = linear.build_scaling

                def build_scaling(dynamic, *args, original=original, row=row, value=value, **kwargs):
                    values = dynamic.numpy()
                    values[row] = value
                    dynamic.assign(values)
                    return original(dynamic, *args, **kwargs)

                linear.build_scaling = build_scaling
                run.step(state, state, control, dt=DT)
                stats = run.last_stats
                test.assertTrue(stats.rolled_back)
                test.assertIn("INVALID_DIAGONAL", stats.failure_reason or "")
                test.assertNotIn("projected_search", stats.variational)
                # The signed round fell back and its projected assembly failed too.
                test.assertEqual("projected_search_failed" in stats.variational, search == "signed")


def test_mixed_drop_bracket_edge_publishes(test, device):
    """The original failure (CUDA, texture SDF): E4 mixed-drop under mask reaches step 32, where a prism sample sits
    8.8 mm inside the bracket foot on the bisector plane of its convex bottom edge (smoothed SDF tangential
    curvature 670 1/m, load 41.5 N, against the prism's m/h^2 = 6902 N/m). Every step up to 32 must publish
    (converged or stopped) in both precisions and no pair may cross: every depth stays below the thinner body's half
    thickness. Since the mask decision is taken at the step start (PR-07a) step 32 no longer needs the projected
    round: this is now a regression of the mixed-drop scene publishing up to the original failure without a
    crossing, not of the mechanism, which the box on an analytic sphere keeps covering."""
    from scripts.monolithic_reference.rigid_scenes import Geometry, build, load, setup  # noqa: PLC0415
    from scripts.monolithic_reference.run_rigid_scene import origins  # noqa: PLC0415

    fixture = load()
    for precision in ("fp32", "fp64"):
        with test.subTest(precision=precision):
            config = setup("mixed-drop", "mask", precision, str(device), 0.0, fixture)
            _model, run = build(config, fixture)
            geometry = Geometry(config, fixture)
            limits = geometry.limits()
            # The scene's dynamic bodies in model order, as the E4 runner reads them.
            slot_of = {int(b): k for k, b in enumerate(np.asarray(run._rigid.body_indices))}
            order = [slot_of[b] for b in range(sum(not b["static"] for b in config["spec"]["bodies"]))]
            dt = config["spec"]["dt"]
            state, control = run.create_state(dt=dt), run.create_control()
            for step in range(1, 33):
                run.step(state, state, control, dt=dt)
                stats = run.last_stats
                test.assertFalse(stats.rolled_back, f"step {step}: {stats.status.value} {stats.failure_reason}")
                history = state._monolithic_coupled
                com = history.rigid_com.numpy().astype(np.float64)[order]
                rotation = history.rigid_rotation.numpy().astype(np.float64)[order]
                depths = geometry.depths(*origins(config, fixture, com, rotation))
                for pair, depth in depths.items():
                    test.assertLess(depth, limits[pair], f"step {step}: {pair}")


EDGE_CUBE = 0.04  # soft cube edge [m]
EDGE_HEIGHT = 3.9e-6  # cube bottom above the box top [m]: each bottom sample carries about 0.0145 N
EDGE_SPEED = 0.02  # cube speed along -y [m/s]
EDGE_BOX = (0.05, 0.05, 0.005)  # static box half extents [m]


def _bottom_sample_ys(points, triangles):
    """The y [m] of every bottom-face sample point (2/3 of its slot vertex, 1/6 of the other two)."""
    z = points[:, 2]
    ys = set()
    for t in triangles:
        if np.all(np.isclose(z[t], z.min())):
            for slot in range(3):
                w = np.full(3, 1.0 / 6.0)
                w[slot] = 2.0 / 3.0
                ys.add(round(float(w @ points[t, 1]), 9))
    return np.array(sorted(ys))


def cube_past_box_edge(device, precision, beyond, *, friction=0.0, alignment="mask", publish="current_iterate"):
    """A soft cube sliding off a static box: one row of bottom samples is predicted ``beyond`` [m] past the box's
    -y edge (inside the top face when negative). The Franka cube's contact settings (``alignment`` the policy,
    ``publish`` the publication policy), without friction unless given, gravity off, dt 1 ms. Friction sliding beyond its falloff adds nothing across the slip (as at the Franka step);
    its onset is ``test_monolithic_contact_friction_reversal``'s scene. Returns the solver, its state, the step and
    the y [m] of the box edge and of the bottom sample rows."""
    from newton.examples.softbody.monolithic_soft_cube import generate_cube  # noqa: PLC0415

    dt = 1e-3
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_soft_mesh(
        pos=wp.vec3(0.0, 0.0, EDGE_HEIGHT + 0.5 * EDGE_CUBE),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0, -EDGE_SPEED, 0.0),
        mesh=generate_cube(2),
        particle_radius=2e-4,
        add_surface_mesh_edges=False,
    )
    probe = builder.finalize(device="cpu")
    ys = _bottom_sample_ys(probe.particle_q.numpy().astype(np.float64), probe.tri_indices.numpy())
    # The second lowest row: every lower row is predicted more than 1 mm past the edge (unloaded), every higher
    # row over the top face.
    edge_y = ys[1] - EDGE_SPEED * dt + beyond
    builder.add_shape_box(
        body=-1,
        xform=wp.transform(wp.vec3(0.0, edge_y + EDGE_BOX[1], -EDGE_BOX[2]), wp.quat_identity()),
        hx=EDGE_BOX[0],
        hy=EDGE_BOX[1],
        hz=EDGE_BOX[2],
        cfg=builder.ShapeConfig(density=0.0, margin=0.0),
    )
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model,
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        use_cuda_graph=False,
        tet_rest_density=wp.full(model.tet_count, 1000.0, dtype=float, device=model.device),
        contact_stiffness=1e7,
        friction_coefficient=friction,
        friction_velocity_scale=0.01,
        normal_smoothing=1e-4,
        material_model="smith_log_stabilized",
        mass_mode="consistent",
        alignment_policy=alignment,
        newton_max_iterations=10,
        linear_max_iterations=200,
        publish_policy=publish,
    )
    return run, run.create_state(dt=dt), dt, edge_y, ys


def _signed_rounds(stats):
    """The Newton rounds that solved a direction with the signed contact tangent."""
    attempts = stats.variational.get("linear_direction_attempts", [])
    return {a["iteration"] for a in attempts if a.get("tangent") == "signed"}


def test_tet_sample_past_a_box_edge_publishes(test, device):
    """S002-F2 (Franka FP32 step 4404 of S-007): outside a box edge the distance Hessian is (I - n n^T - t t^T) / l
    (t the edge direction; (I - n n^T) / l only past a corner), so a sample loaded with N newtons at l from the edge
    adds about -N / l to the block across the edge; sliding across the
    edge (slip beyond the friction falloff) nothing offsets it. A row predicted 3.5 um past the edge, about
    0.0145 N at l = 5.2 um, gives -2.8e3 N/m against about +200 N/m of mass and elasticity per cube row: the
    signed assembly of the first round has a non-positive diagonal (before: the step rolled back with
    INVALID_DIAGONAL in both precisions). That round must search with the projected tangent without a signed
    direction, and the step and the next two must converge without the cube sinking into the box. Control: the
    same row predicted 50 um inside the top face converges with the signed tangent throughout."""
    for precision in ("fp64", "fp32"):
        for beyond in (3.5e-6, -50e-6):
            with test.subTest(precision=precision, beyond=beyond):
                run, state, dt, edge_y, ys = cube_past_box_edge(device, precision, beyond)
                predicted = ys - EDGE_SPEED * dt
                test.assertLess(predicted[0], edge_y - 1e-3)
                test.assertGreater(predicted[2], edge_y)
                if beyond > 0:
                    test.assertLess(np.hypot(beyond, EDGE_HEIGHT), 6e-6)
                control = run.create_control()
                lowest = float(state.particle_q.numpy()[:, 2].min())
                for step in range(3):
                    run.step(state, state, control, dt=dt)
                    stats = run.last_stats
                    detail = f"step {step}: {stats.status.value} {stats.failure_reason}"
                    test.assertEqual(stats.status, run.Status.SUCCESS, detail)
                    test.assertTrue(stats.converged, detail)
                    projected = stats.variational.get("projected_search", [])
                    if step == 0 and beyond > 0:
                        test.assertEqual(projected, [0], detail)
                        test.assertNotIn(0, _signed_rounds(stats), detail)
                    elif beyond < 0:
                        test.assertEqual(projected, [], detail)
                    q = state.particle_q.numpy()
                    over = q[:, 1] > edge_y
                    test.assertGreater(float(q[over, 2].min()), lowest - 1e-5, detail)


def test_projected_search_needs_curvature_and_no_update(test, device):
    """A ladder searches again with the projected tangent only when it is signed, found no direction and met
    non-positive curvature; any other outcome is final."""
    from newton._src.solvers.monolithic import iteration  # noqa: PLC0415

    curvature = SolverMonolithic.Status.LINEAR_NON_POSITIVE_CURVATURE.value
    other = SolverMonolithic.Status.LINEAR_MAX_ITERATIONS.value
    for accepted, projected, directed, failures, expected in (
        (False, False, False, [curvature] * 8, True),
        (False, False, False, [curvature, other, "direction_posterior"], True),
        (False, False, False, [SolverMonolithic.Status.PRECONDITIONER_FACTORIZATION_FAILED.value], True),
        (False, False, False, ["constraint_column_pcg: NON_POSITIVE_CURVATURE on constraint row 3"], True),
        (False, False, False, ["constraint_column_pcg: NEAR_ZERO_CURVATURE on constraint row 3"], True),
        (True, False, True, [curvature], False),
        (False, True, False, [curvature], False),
        (False, False, True, [curvature], False),
        (False, False, False, [], False),
        (False, False, False, [other, "direction_posterior", None], False),
    ):
        with test.subTest(accepted=accepted, projected=projected, directed=directed, failures=failures):
            test.assertEqual(iteration._needs_projected_search(accepted, projected, directed, failures), expected)


def test_projected_search_needs_negative_contact_curvature(test, device):
    """With every direction of the ladder failing on curvature, a round searches again only when its contact records
    carry negative curvature for the projection to remove: a box on the flat ground has none, a cloth triangle landing
    on a sphere has some (with every diagonal entry positive, so the round does not take the non-positive diagonal
    route)."""
    from newton._src.solvers.monolithic import iteration  # noqa: PLC0415

    def failing(solver, residual, scale, limits, pcg, *, iteration, retry, regularization):
        solver._variational.setdefault("linear_direction_attempts", []).append(
            {
                "iteration": iteration,
                "retry": retry,
                "status": "NON_POSITIVE_CURVATURE",
                "failure_reason": SolverMonolithic.Status.LINEAR_NON_POSITIVE_CURVATURE.value,
            }
        )
        return False

    cases = (
        ("ground", lambda: sliding_box(device, "fp64")[1], DT, False),
        ("sphere", lambda: falling_triangle(device, "fp64", 1.0)[0], CLOTH_DT, True),
    )
    for name, build, dt, expected in cases:
        with test.subTest(target=name):
            run = build()
            state, control = run.create_state(dt=dt), run.create_control()
            with patch.object(iteration, "solve_direction", failing):
                run.step(state, state, control, dt=dt)
            stats = run.last_stats
            test.assertEqual(stats.status, SolverMonolithic.Status.REGULARIZATION_EXHAUSTED, stats.failure_reason)
            test.assertEqual("projected_search" in stats.variational, expected)
            ladders = {a.get("tangent") for a in stats.variational["linear_direction_attempts"]}
            test.assertEqual(ladders, {"signed", "projected"} if expected else {"signed"})


# CLOTH-CURV-01 (S002-F4): cloth landing on a convex target. One E2-sized cloth triangle (20 mm legs, lumped node
# mass 1.2e-5 kg, m/h^2 = 3 N/m at h = 2 ms) falls flat onto the apex of a fixed analytic sphere (R = 0.12 m), out
# of contact at the step start, with the E2 contact law and ``current_iterate``. The signed cloth-shape tangent's
# tangential term -load * H (negative on a convex target), spread over the triangle's nodes by the Q3 weights,
# makes the tangent indefinite while every diagonal entry stays positive: every regularization of the ladder fails
# with non-positive curvature. Before the fix the step stopped REGULARIZATION_EXHAUSTED without an update and
# published the inertial predictor inside the sphere; in the E2 cloth stacks this repeated for 24 steps until the
# shape pool overflowed at request 127.

CLOTH_SPHERE = 0.12  # sphere [m]
CLOTH_DT = 0.002  # [s]
GAP0 = 3e-4  # step-start gap of the triangle above the apex [m], larger than the smoothing width
THICKNESS = 0.0005  # [m]
CLOTH_DENSITY = 0.18  # [kg/m^2]
LEG = 0.02  # [m]
# E2 shell material (young 1e5 Pa, poisson 0.3, thickness 0.5 mm) as Lame/bending coefficients.
MATERIAL = {
    "young_modulus_Pa": 1e5,
    "poisson_ratio": 0.3,
    "thickness_m": THICKNESS,
    "surface_density_kg_m2": CLOTH_DENSITY,
}


def _shell_coefficients():
    from scripts.monolithic_reference.material_recipes import shell_coefficients  # noqa: PLC0415

    return shell_coefficients(MATERIAL)


def falling_triangle(device, precision, speed, *, search="signed", policy="current_iterate"):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_shape_sphere(-1, xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()), radius=CLOTH_SPHERE)
    corners = np.array([[-LEG / 3, -LEG / 3], [2 * LEG / 3, -LEG / 3], [-LEG / 3, 2 * LEG / 3]])
    mass = LEG * LEG / 2 * CLOTH_DENSITY / 3
    z = CLOTH_SPHERE + THICKNESS / 2 + GAP0
    for x, y in corners:
        builder.add_particle(wp.vec3(x, y, z), wp.vec3(0.0, 0.0, -speed), mass, radius=THICKNESS / 2)
    lam, mu, alpha, beta = _shell_coefficients()
    builder.add_triangle(0, 1, 2, tri_ke=mu, tri_ka=lam, tri_kd=0, tri_drag=0, tri_lift=0)
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        cloth_inputs=[
            SolverMonolithic.ClothInput(
                triangle_ids=(0,), bending=(alpha, beta), thickness=THICKNESS, surface_density=CLOTH_DENSITY
            )
        ],
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        friction_velocity_scale=0.01,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        normal_smoothing=1e-4,
        newton_max_iterations=10,
        mass_mode="lumped",
        publish_policy=policy,
        contact_search_tangent=search,
        use_cuda_graph=wp.get_device(device).is_cuda,
    )
    return solver, solver.create_state(dt=CLOTH_DT)


def _penetration(state):
    """Largest particle penetration of the cloth mid-surface offset [m] (positive inside)."""
    x = state.particle_q.numpy().astype(np.float64)
    return float((CLOTH_SPHERE + THICKNESS / 2 - np.linalg.norm(x, axis=1)).max())


def test_cloth_on_convex_target_takes_an_update(test, device):
    """Predictor depth 1.7 mm (1 m/s) and 5.7 mm (3 m/s): the step must accept a Newton update and stop the
    triangle at the surface instead of publishing the inertial predictor inside the sphere."""
    for precision, speed, policy in itertools.product(("fp64", "fp32"), (1.0, 3.0), ("current_iterate", "strict")):
        with test.subTest(precision=precision, speed=speed, policy=policy):
            solver, state = falling_triangle(device, precision, speed, policy=policy)
            solver.step(state, state, solver.create_control(), dt=CLOTH_DT)
            stats = solver.last_stats
            variational = stats.variational or {}
            attempts = [a["status"] for a in variational.get("linear_direction_attempts") or []]
            detail = f"{stats.status.value}: {stats.failure_reason}; attempts {attempts}"
            test.assertEqual(stats.status, solver.Status.SUCCESS, detail)
            test.assertFalse(variational.get("zero_accepted_publication", False), detail)
            test.assertGreater(variational.get("accepted_count", 0), 0, detail)
            # The signed ladder found no direction; the round searched with the projected tangent.
            test.assertIn(0, variational.get("projected_search", []), detail)
            # Physical outcome: the sphere decelerates the triangle and it stays outside the contact band.
            test.assertLess(_penetration(state), 1e-4, detail)
            test.assertGreater(float(state.particle_qd.numpy()[:, 2].max()), -0.5 * speed, detail)


def test_projected_search_control_converges(test, device):
    """Control (passes before and after): the projected contact search tangent converges from the same input, so a
    descent direction exists and the signed run's failure is the missing route to it."""
    for precision in ("fp64", "fp32"):
        for speed in (1.0, 3.0):
            with test.subTest(precision=precision, speed=speed):
                solver, state = falling_triangle(device, precision, speed, search="positive_semidefinite")
                solver.step(state, state, solver.create_control(), dt=CLOTH_DT)
                stats = solver.last_stats
                test.assertEqual(stats.status, solver.Status.SUCCESS, stats.failure_reason)
                test.assertLess(_penetration(state), 1e-4)


def test_projected_ladder_judges_trials_on_its_scale(test, device):
    """The merit of the iterate that the projected ladder's trials are compared with is the projected round's, not
    the signed assessment's (the trial merits are measured with the projected tangent's row tolerances)."""
    from newton._src.solvers.monolithic import iteration  # noqa: PLC0415

    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            solver, state = falling_triangle(device, precision, 1.0)
            merits = []
            search_projected = iteration._search_projected

            def recorded(*args, search_projected=search_projected, merits=merits, **kwargs):
                scale, assessment = search_projected(*args, **kwargs)
                merits.append(float(assessment.merit))
                return scale, assessment

            with patch.object(iteration, "_search_projected", recorded):
                solver.step(state, state, solver.create_control(), dt=CLOTH_DT)
            variational = solver.last_stats.variational
            trials = [t for t in variational["trials"] if t.get("tangent") == "projected"]
            test.assertTrue(merits and trials)
            # Round 0 reached the projected tangent through its signed ladder, not a non-positive diagonal.
            signed = [
                a for a in variational["linear_direction_attempts"] if a["iteration"] == 0 and a["tangent"] == "signed"
            ]
            test.assertTrue(signed and all(iteration._curvature_failure(a["failure_reason"]) for a in signed))
            native = np.float64 if precision == "fp64" else np.float32
            eps = np.finfo(native).eps
            for trial in (t for t in trials if t["iteration"] == 0):
                # Round 0 has no earlier best: the projected merit is the best merit.
                test.assertEqual(float(trial["best_merit"]), merits[0])
                noise = native(128) * eps * max(native(1e-30), native(merits[0]), native(trial["merit"]))
                test.assertAlmostEqual(float(trial["residual_noise"]), float(noise), delta=1e-6 * float(noise))


class TestContactNegativeCurvature(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_concave_contact_hessian_is_exact,
        test_concave_contact_energy_publishes,
        test_flat_target_negative_factor_is_rejected,
        test_sign_error_only_at_the_predictor_is_searched_past,
        test_nonfinite_contact_entry_is_rejected,
        test_nonpositive_inertia_row_is_rejected,
        test_cloth_on_convex_target_takes_an_update,
        test_projected_search_control_converges,
        test_projected_search_needs_curvature_and_no_update,
        test_projected_search_needs_negative_contact_curvature,
        test_projected_ladder_judges_trials_on_its_scale,
        test_tet_sample_past_a_box_edge_publishes,
    ):
        add_function_test(TestContactNegativeCurvature, _test.__name__, _test, devices=[_device])
    if _device.is_cuda:
        add_function_test(
            TestContactNegativeCurvature,
            test_mixed_drop_bracket_edge_publishes.__name__,
            test_mixed_drop_bracket_edge_publishes,
            devices=[_device],
        )


if __name__ == "__main__":
    unittest.main()
