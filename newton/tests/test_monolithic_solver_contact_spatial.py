# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Guard spatial candidates at the real Newton lifecycle boundaries."""

import dataclasses
import enum
import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import contact_pipeline, contact_query, solver_monolithic
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests import test_monolithic_contact_materials as materials
from newton.tests import test_monolithic_contact_tet as tet
from newton.tests.test_monolithic_contact_actor_pairs import native_inputs
from newton.tests.test_monolithic_contact_components import batch_matrix
from newton.tests.test_monolithic_solver_actor_contacts import contact_scene, contact_solver, contact_state, frame
from newton.tests.test_monolithic_solver_contact_pool import pooled_solver
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, snapshot
from newton.tests.test_monolithic_solver_rigid import assert_physical
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.workload_scene import build_scene


def spatial_solver(model, *, capacity=4096, **options):
    """Select an explicit spatial candidate capacity through the public constructor."""
    return contact_solver(model, contact_candidate_capacity=capacity, **options)


def test_trial_contact_inputs(test, device):
    """Only byte-identical contact geometry and ordered candidate IDs may reuse a trial's records."""
    cache = contact_pipeline._TrialContactBuffers(device)
    point = wp.array([wp.vec3(1.0, -0.0, 2.0)], dtype=wp.vec3, device=device)
    ids = wp.array([4, 9], dtype=wp.uint64, device=device)
    cache.save((point,), ids)
    test.assertTrue(cache.matches((point,), ids))
    point.assign([wp.vec3(1.0, 0.0, 2.0)])
    test.assertFalse(cache.matches((point,), ids))
    point.assign([wp.vec3(1.0, -0.0, 2.0)])
    ids.assign([4, 10])
    test.assertFalse(cache.matches((point,), ids))
    test.assertFalse(cache.matches((point,), ids[:1]))
    cache.save((point,), ids[:1])
    test.assertTrue(cache.matches((point,), ids[:1]))


def test_spatial_default(test, device):
    """Match ordinary construction to an explicit spatial recipe and restore its checkpoint."""
    model = contact_scene(device, "chain")
    options = {"mode": "production", "graph": device.is_cuda}
    run = contact_solver(model, **options)
    test.assertTrue(run._contact_spatial)
    test.assertEqual(run._contact.candidate_capacity, run._contact.count)
    explicit = spatial_solver(model, capacity=run._contact.count, **options)
    test.assertEqual(run._kinematics.digest, explicit._kinematics.digest)
    states = [contact_state(owner, "chain") for owner in (run, explicit)]
    for _ in range(2):
        for owner, state in zip((run, explicit), states, strict=True):
            owner.step(state, state, model.control(), dt=0.001)
            test.assertTrue(owner.last_stats.converged, owner.last_stats)
            test.assertFalse(owner.last_stats.variational["contact_spatial"]["tainted"])
        assert_snapshot(test, states[1], snapshot(states[0]))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.npz"
        run.save_checkpoint(states[0], path)
        restored = contact_solver(model, **options)
        target = restored.create_state(dt=0.001)
        restored.load_checkpoint(target, path)
        assert_snapshot(test, target, snapshot(states[0]))


def test_spatial_capacity_option(test, device):
    """Select the public candidate capacity and roll back when it cannot hold the contacts."""
    model = contact_scene(device, "chain")
    run = contact_solver(model, contact_candidate_capacity=7)
    test.assertEqual(run._contact.candidate_capacity, 7)
    state = contact_state(run, "chain")
    before = snapshot(state)
    with test.assertWarnsRegex(RuntimeWarning, "capacity exceeded"):
        run.step(state, state, model.control(), dt=0.001)
    test.assertTrue(run.last_stats.rolled_back, run.last_stats)
    test.assertEqual(run.last_stats.status, run.Status.CONTACT_OVERFLOW)
    assert_snapshot(test, state, before)
    with test.assertRaisesRegex(ValueError, "candidate capacity"):
        contact_solver(model, contact_candidate_capacity=-1)


def test_spatial_rounds(test, device):
    """Refresh once per Newton check, freeze trials/final, and preserve step-start authority."""
    modes = [("diagnostic", False), ("production", False)]
    if device.is_cuda:
        modes.append(("production", True))
    for mode, graph in modes:
        options = {"mode": mode, "graph": graph, "permuted": True}
        run = spatial_solver(contact_scene(device, "chain"), **options)
        full = pooled_solver(contact_scene(device, "chain"), **options)
        states = [contact_state(owner, "chain") for owner in (run, full)]
        for _ in range(2):
            start = states[0].particle_q.numpy().copy()
            for owner, state in zip((run, full), states, strict=True):
                owner.step(state, state, owner.model.control(), dt=0.001)
                test.assertTrue(owner.last_stats.converged, owner.last_stats)
            test.assertEqual(
                run.last_stats.variational["contact_spatial"]["refreshes"], run.last_stats.nonlinear_iterations + 1
            )
            np.testing.assert_array_equal(run._contact._spatial.x0.numpy(), start)
            test.assertFalse(run.last_stats.variational["contact_spatial"]["tainted"])
            assert_physical(test, frame(full, states[1]), frame(run, states[0]))
            np.testing.assert_allclose(
                run._reference_residual.numpy(), full._reference_residual.numpy(), rtol=1e-8, atol=1e-10
            )
            expected = run._contact.pool.force.result.numpy()
            force = run.get_contact_forces(states[0])
            n = 3 * run.model.particle_count
            np.testing.assert_array_equal(force.particle_force.ravel(), expected[:n])
            np.testing.assert_array_equal(force.body_wrench.ravel(), expected[n:])
            test.assertEqual(run._generation.contact_generation, run._contact.evaluation_generation)


def test_spatial_retry_freeze(test, device):
    """Retain one list through shrink and lambda retry, including the final budget check."""
    run = spatial_solver(
        contact_scene(device, "chain"),
        mode="production",
        graph=device.is_cuda,
        line_search_max_iterations=2,
        newton_max_iterations=1,
    )
    run._config = replace(run._config, regularization_values=(0.0, 0.01))
    state = contact_state(run, "chain")
    before = snapshot(state)
    calls, queries = [], []
    original_refresh, original_evaluate = run._refresh_candidates, run._problem.evaluate
    original_acceptance = solver_monolithic.iterate.__globals__["acceptance"]

    def refresh():
        original_refresh()
        s = run._contact._spatial
        queries.append((run._contact.candidate_generation, s.identities.numpy()[: int(s.count.numpy()[0])].copy()))

    def evaluate(candidate, dt, **options):
        result = original_evaluate(candidate, dt, **options)
        if not run._contact._reference_mode:
            s = run._contact._spatial
            test.assertEqual(run._contact.candidate_generation, queries[-1][0])
            np.testing.assert_array_equal(s.identities.numpy()[: int(s.count.numpy()[0])], queries[-1][1])
            calls.append((candidate is run._accepted, result[0]))
        return result

    accepted_calls = 0

    def reject_first_retry(*args, **options):
        nonlocal accepted_calls
        accepted_calls += 1
        if accepted_calls <= 2:
            return False, False, False, False
        return original_acceptance(*args, **options)

    with (
        patch.object(run, "_refresh_candidates", refresh),
        patch.object(run._problem, "evaluate", evaluate),
        patch.dict(solver_monolithic.iterate.__globals__, acceptance=reject_first_retry),
    ):
        run.step(state, state, run.model.control(), dt=0.001)
    test.assertTrue(any(t.get("retry", 0) > 0 for t in run.last_stats.variational["trials"]))
    test.assertEqual(len(queries), 2)  # Round zero and the budget's final check.
    test.assertEqual(sum(accepted for accepted, _ in calls), 2)
    test.assertTrue(run.last_stats.rolled_back)
    assert_snapshot(test, state, before)


def test_spatial_miss_and_reference(test, device):
    """Detect a frozen-list miss without automatic handling and discover it using the original reference."""
    run = spatial_solver(contact_scene(device, "A-R"), mode="production", graph=device.is_cuda)
    state = contact_state(run, "A-R")
    touching = run._states.copy(state)
    state._monolithic_coupled.rigid_com.fill_(wp.vec3d(10))
    run._rigid.publish(state)
    run._states.bind(state, dt=0.001)
    before = snapshot(state)

    def probe(current, dt):
        c = current._contact
        current._initial_reference(dt)
        frozen = {name: getattr(c._batch.start, name).numpy().copy() for name in ("y", "gradient", "distance")}
        # Start and accepted can be far while this deliberately unbounded trial
        # touches. This is an accepted approximation, not an automatic reject.
        current._refresh_candidates()
        test.assertEqual(c._spatial.count.numpy()[0], 0)
        current._trial.assign(touching)
        generation = c.candidate_generation
        trial = current._trial_evaluation(dt)
        test.assertIsNotNone(trial)
        test.assertEqual(c.candidate_generation, generation)
        test.assertEqual(c.pool.records.count.numpy()[0], 0)
        inputs, options = native_inputs(current, current._trial)
        c._batch.evaluate(*inputs, dt=dt, **options)
        test.assertGreater(np.linalg.norm(c.residual.numpy()), 0)
        test.assertGreater(np.linalg.norm(batch_matrix(c._batch)), 0)
        # A new round discovers samples; their yn/gn still use the complete
        # original physical-start reference, never the discovery state.
        current._accepted.assign(current._trial)
        current._refresh_candidates()
        test.assertGreater(c._spatial.count.numpy()[0], 0)
        current._evaluate(current._accepted, dt)
        current._assemble(1)
        for name, value in frozen.items():
            np.testing.assert_array_equal(getattr(c._batch.start, name).numpy(), value)
        np.testing.assert_array_equal(c._spatial.com0.numpy(), np.full((*c._spatial.com0.shape, 3), 10))
        return current.Status.NONLINEAR_MAX_ITERATIONS

    with patch.object(solver_monolithic, "iterate", probe):
        run.step(state, state, run.model.control(), dt=0.001)
    test.assertTrue(run.last_stats.rolled_back)
    assert_snapshot(test, state, before)


def test_spatial_hard_and_stopped(test, device):
    """Roll back query hard errors and publish only the accepted ledger after rejected trial scratch."""
    for field in ("particle_q", "rigid_com"):
        run = spatial_solver(contact_scene(device, "chain"), mode="production", graph=device.is_cuda)
        state = contact_state(run, "chain")
        before = snapshot(state)

        def invalid(current, dt, field=field):
            current._initial_reference(dt)
            owner = current._accepted if field == "particle_q" else current._accepted._monolithic_coupled
            getattr(owner, field).fill_(wp.vec3d(np.nan))
            current._refresh_candidates()

        with patch.object(solver_monolithic, "iterate", invalid):
            run.step(state, state, run.model.control(), dt=0.001)
        test.assertTrue(run.last_stats.rolled_back)
        test.assertEqual(run.last_stats.status, run.Status.NONFINITE)
        test.assertEqual(run.last_stats.variational["contact_spatial"]["capacity_dropped"], 0)
        assert_snapshot(test, state, before)

    run = spatial_solver(
        contact_scene(device, "chain"), mode="production", graph=device.is_cuda, publish_policy="last_accepted"
    )
    state = contact_state(run, "chain")
    original = solver_monolithic.iterate
    ledger = {}

    def stopped(current, dt):
        original(current, dt)
        c, s = current._contact, current._contact._spatial
        generation = c.candidate_generation
        identities = s.identities.numpy().copy()
        ledger.update({n: getattr(c.pool, n).result.numpy().copy() for n in ("energy", "residual", "force")})
        current._trial.assign(current._accepted)
        current._trial.particle_q.fill_(wp.vec3d(np.nan))
        test.assertIsNone(current._trial_evaluation(dt))
        test.assertEqual(c.candidate_generation, generation)
        np.testing.assert_array_equal(s.identities.numpy(), identities)
        raise solver_monolithic._StepFailure(current.Status.NONLINEAR_MAX_ITERATIONS, "controlled stopped publication")

    with patch.object(solver_monolithic, "iterate", stopped):
        run.step(state, state, run.model.control(), dt=0.001)
    test.assertFalse(run.last_stats.rolled_back)
    test.assertFalse(run.last_stats.converged)
    test.assertEqual(run.last_stats.variational["publication_status"], "STOPPED_ACCEPTED")
    for n, values in ledger.items():
        np.testing.assert_array_equal(getattr(run._contact.pool, n).result.numpy(), values)


def test_spatial_reference_batches(test, device):
    """Retain full reference across batch tails in native FP64/FP32 even with both budgets zero."""
    original = contact_pipeline._ContactBatch

    def small_batch(*args, **options):
        options["batch_capacity"] = min(7, args[0].count)
        return original(*args, **options)

    for precision in ("fp64", "fp32"):
        references = []
        for factory in (pooled_solver, partial(spatial_solver, capacity=0, contact_factor_capacity=0)):
            with patch.object(contact_pipeline, "_ContactBatch", small_batch):
                run = factory(
                    contact_scene(device, "chain"),
                    precision=precision,
                    mode="production",
                    graph=device.is_cuda,
                )
            state = contact_state(run, "chain")
            test.assertGreater(run._contact.count, run._contact._batch.batch_capacity)

            def probe(current, dt, results=references):
                results.append(current._initial_reference(dt).copy())
                return current.Status.NONLINEAR_MAX_ITERATIONS

            with patch.object(solver_monolithic, "iterate", probe):
                run.step(state, state, run.model.control(), dt=0.001)
        test.assertEqual(references[0].dtype, np.float64 if precision == "fp64" else np.float32)
        np.testing.assert_allclose(
            references[1],
            references[0],
            rtol=1e-8 if precision == "fp64" else 1e-3,
            atol=1e-10 if precision == "fp64" else 2e-5,
        )


def test_spatial_device_iteration(test, device):
    """Keep the full native reference and original energy gates in the A+T device loop."""
    runs, states = [], []
    for algorithm in ("pooled", "spatial"):
        model, run, state, _ = build_scene(
            "tiny-contact",
            device=device,
            graph=device.is_cuda,
            contact_dataflow=algorithm,
            spatial={"candidate_capacity": 256} if algorithm == "spatial" else None,
        )
        run.step(state, state, model.control(), dt=0.001)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        runs.append(run)
        states.append(state)
    np.testing.assert_allclose(
        runs[0]._reference_residual.numpy(), runs[1]._reference_residual.numpy(), rtol=1e-8, atol=1e-10
    )
    assert_physical(test, frame(runs[0], states[0]), frame(runs[1], states[1]))
    test.assertEqual(
        runs[1].last_stats.variational["contact_spatial"]["refreshes"], runs[1].last_stats.nonlinear_iterations + 1
    )


def test_spatial_capacity_reference(test, device):
    """Keep a complete native reference under query/pool overflow and distinguish both drop sources."""
    references = []
    for candidate_capacity, factor_capacity in ((4096, None), (0, None), (4096, 0)):
        run = spatial_solver(
            contact_scene(device, "A-R"),
            capacity=candidate_capacity,
            contact_factor_capacity=factor_capacity,
            mode="production",
            graph=device.is_cuda,
        )
        state = contact_state(run, "A-R")

        def probe(current, dt):
            references.append(current._initial_reference(dt).copy())
            current._refresh_candidates()
            current._evaluate(current._accepted, dt)
            return current.Status.NONLINEAR_MAX_ITERATIONS

        with patch.object(solver_monolithic, "iterate", probe):
            if candidate_capacity == 0 or factor_capacity == 0:
                with test.assertWarnsRegex(RuntimeWarning, "capacity exceeded"):
                    run.step(state, state, run.model.control(), dt=0.001)
            else:
                run.step(state, state, run.model.control(), dt=0.001)
        spatial, pool = run.last_stats.variational["contact_spatial"], run.last_stats.variational["contact_pool"]
        test.assertEqual(spatial["tainted"], candidate_capacity == 0)
        test.assertEqual(pool["dropped"] > 0, factor_capacity == 0)
        test.assertEqual(pool["tainted"], candidate_capacity == 0 or factor_capacity == 0)
        if candidate_capacity == 0 or factor_capacity == 0:
            test.assertEqual(run.last_stats.status, run.Status.CONTACT_OVERFLOW)
            test.assertTrue(run.last_stats.rolled_back)
    for r in references[1:]:
        np.testing.assert_array_equal(r, references[0])


def test_spatial_checkpoint(test, device):
    """Resume exact physical authority, bind spatial strategy, and reuse graphs after content changes."""
    model = contact_scene(device, "chain")
    options = {"mode": "production", "graph": device.is_cuda}
    run = spatial_solver(model, **options)
    state = contact_state(run, "chain")
    run.step(state, state, model.control(), dt=0.001)
    test.assertTrue(run.last_stats.converged, run.last_stats)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "spatial.npz"
        run.save_checkpoint(state, path)
        resumed = spatial_solver(model, **options)
        restored = resumed.create_state(dt=0.001)
        resumed.load_checkpoint(restored, path)
        for other in (pooled_solver(model, **options), spatial_solver(model, capacity=2048, **options)):
            target = other.create_state(dt=0.001)
            before = snapshot(target)
            with test.assertRaises(ValueError):
                other.load_checkpoint(target, path)
            assert_snapshot(test, target, before)
        for owner, s in ((run, state), (resumed, restored)):
            owner.step(s, s, model.control(), dt=0.001)
            test.assertTrue(owner.last_stats.converged, owner.last_stats)
        assert_snapshot(test, restored, snapshot(state))
        if device.is_cuda:
            captures = run._contact.query_graphs.captures["contact_candidates"]
            for _ in range(2):
                run._refresh_candidates()
            test.assertEqual(run._contact.query_graphs.captures["contact_candidates"], captures)


def test_spatial_graph_storage(test, device):
    """Reject a replaced BVH even when an existing query graph would bypass Python update validation."""
    run = spatial_solver(contact_scene(device, "chain"), mode="production", graph=device.is_cuda)
    state = contact_state(run, "chain")
    run.step(state, state, run.model.control(), dt=0.001)
    run._refresh_candidates()
    c, k = run._contact, run._kinematics
    retired = c._spatial.query.bvh
    c._spatial.query.bvh = None
    try:
        with test.assertRaisesRegex(ValueError, "storage changed"):
            c.refresh(
                k.gather_q(run._accepted),
                run._accepted.particle_q,
                rigid_com=run._accepted._monolithic_coupled.rigid_com,
            )
    finally:
        c._spatial.query.bvh = retired
    # The objective's metadata arrays, which the spatial selection reads through its batch, are checked too.
    margins = c.margins
    c.margins = wp.clone(margins)
    try:
        with test.assertRaisesRegex(ValueError, "Spatial contact storage changed"):
            c.refresh(
                k.gather_q(run._accepted),
                run._accepted.particle_q,
                rigid_com=run._accepted._monolithic_coupled.rigid_com,
            )
    finally:
        c.margins = margins


@contextmanager
def unbounded_planes():
    """Build spatial queries with every plane target unbounded: all allowed plane candidates, as before S-008."""
    original = contact_query._ContactQuery.__init__

    def init(self, *args, **kwargs):
        kwargs.pop("plane_halfspaces", None)
        original(self, *args, **kwargs)

    with patch.object(contact_query._ContactQuery, "__init__", init):
        yield


def plane_reach(run):
    """Reach of the scene's one plane target: its samples' largest gap plus the law's smoothing width [m]."""
    spatial = run._contact._spatial
    (plane,) = spatial.query.planes
    return float(spatial.target_reach.numpy()[list(spatial.query.targets).index(plane)])


def box_on_plane(device, precision, distance, *, link=False, velocity=0.0, gravity=0.0, tilt=0.0, shift=0.0):
    """A 40 x 40 x 20 mm box whose bottom face lies ``distance`` above a static ground plane, falling at
    ``velocity`` (mode 3 samples); returns the solver and its state. A free box is a rigid actor, whose face
    envelopes are spheres about its centre of mass (any rotation); a ``link`` slides on a prismatic joint along the
    plane normal, and each face envelope is the face's box plus the link's motion. ``tilt`` [rad] turns the plane
    and the box together about x; ``shift`` [m] then moves the box along the plane (its turned y axis)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity))
    cfg = builder.ShapeConfig(density=500.0, margin=0.0, has_particle_collision=False)
    turn = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), tilt)
    pose = wp.transform(wp.quat_rotate(turn, wp.vec3(0.0, shift, 0.01 + distance)), turn)
    body = builder.add_link(xform=pose)
    builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.01, cfg=cfg)
    if link:
        axis = builder.JointDofConfig(axis=newton.Axis.Z, limit_ke=0, limit_kd=0)
        joint = builder.add_joint_prismatic(-1, body, axis=axis, parent_xform=pose)
        builder.joint_qd[builder.joint_qd_start[joint]] = -velocity
    else:
        joint = builder.add_joint_free(body, parent_xform=pose)
        builder.joint_qd[builder.joint_qd_start[joint] + 2] = -velocity
    builder.add_articulation([joint])
    builder.add_shape_plane(body=-1, xform=wp.transform(wp.vec3(0.0), turn), width=0.0, length=0.0, cfg=cfg)
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model,
        precision=precision,
        contact_stiffness=1e7,
        friction_velocity_scale=0.01,
        normal_smoothing=1e-4,
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
        use_cuda_graph=device.is_cuda,
    )
    return run, run.create_state(dt=1e-3)


def step(run, state, *, unbounded=False):
    """One 1 ms step; ``unbounded`` builds and refreshes the spatial query (created at the first step) with every
    plane unbounded."""
    with unbounded_planes() if unbounded else nullcontext():
        run.step(state, state, run.create_control(), dt=1e-3)


def tet_on_plane(device, precision, distance):
    """A 10 mm tet cube whose bottom face lies ``distance`` above the ground plane (mode 2: tet surface samples)."""
    model, _, _, _ = tet.tet_model(device, [tet.cube((0.0, 0.0, distance))], ground=True)
    run = tet.make_solver(model, precision=precision)
    return run, run.create_state(dt=1e-3)


def cloth_on_plane(device, precision, distance):
    """A one-triangle cloth lying flat ``distance`` above the ground plane (mode 4: cloth samples)."""
    run = materials.contact_solver(device=device, precision=precision)
    source = run.model.state()
    x = source.particle_q.numpy()
    x[:, 2] = distance
    source.particle_q.assign(x)
    return run, run.create_state(dt=1e-3, source=source)


def cable_on_plane(device, precision, distance):
    """A three-node cable of radius 10 mm lying straight, its tube surface ``distance`` above the ground plane
    (mode 4: cable samples on the tube surface, gap 0)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_shape_plane(width=0.0, length=0.0)
    ids = tuple(
        builder.add_particle((float(i), 0.0, 0.01 + distance), (0.0, 0.0, 0.0), mass)
        for i, mass in enumerate((0.5, 1.0, 0.5))
    )
    cable = SolverMonolithic.CableInput(
        particle_ids=ids,
        EA=100,
        bending=((1, 0), (0, 1)),
        GJ=1,
        radius=0.01,
        linear_density=1,
        rest_theta=(0, 0),
        rest_director=((0, 1, 0), (0, 1, 0)),
        fixed_theta=(False, False),
    )
    run = SolverMonolithic(
        builder.finalize(device=device),
        cable_inputs=[cable],
        friction_velocity_scale=0.1,
        contact_stiffness=100,
        normal_smoothing=1e-5,
        mass_mode="lumped",
        precision=precision,
    )
    return run, run.create_state(dt=1e-3)


def contact_output(run, state):
    """Active pool records of the step and the largest published contact force or wrench component."""
    forces = run.get_contact_forces(state)
    largest = max(
        float(np.abs(getattr(forces, name)).max(initial=0.0))
        for name in ("particle_force", "body_wrench")
        if getattr(forces, name, None) is not None
    )
    return run.last_stats.variational["contact_pool"]["admitted"], largest


def test_plane_limit_covers_the_law_support(test, device):
    """For tet surface (mode 2), rigid and link (mode 3), cloth and cable (mode 4) samples, and a tilted plane, the
    plane target's reach bounds the law's support: a sample inside it is a candidate and carries force, one just
    beyond it carries none and raises no contact flag. The plane half-space starts at that reach, so it never drops a
    sample the law would load."""
    cases = (
        ("tet", tet_on_plane),
        ("rigid", box_on_plane),
        ("link", partial(box_on_plane, link=True)),
        ("tilted", partial(box_on_plane, tilt=0.5)),
        # A link 1 m up a vertical wall: a plane frame taken as the world z axis would cull its loaded face.
        ("wall", partial(box_on_plane, link=True, tilt=0.5 * np.pi, shift=1.0)),
        ("cloth", cloth_on_plane),
        ("cable", cable_on_plane),
    )
    for precision in ("fp64", "fp32"):
        for name, build in cases:
            probe, probe_state = build(device, precision, 1.0)
            step(probe, probe_state)
            reach = plane_reach(probe)
            test.assertGreater(reach, 0.0)
            for fraction, loaded in ((0.5, True), (1.01, False)):
                run, state = build(device, precision, fraction * reach)
                step(run, state)
                where = (name, precision, fraction)
                test.assertTrue(run.last_stats.converged, (where, run.last_stats))
                test.assertFalse(run.last_stats.variational["contact_spatial"]["tainted"], where)
                admitted, force = contact_output(run, state)
                if loaded:
                    test.assertGreater(run.last_stats.variational["contact_spatial"]["candidates"], 0, where)
                    test.assertGreater(admitted, 0, where)
                    test.assertGreater(force, 0.0, where)
                else:
                    test.assertEqual((admitted, force), (0, 0.0), where)
                    # [largest status code, smallest flagged key, status bits]: no code and no bit.
                    flags = run._contact.flags.numpy()
                    test.assertEqual((int(flags[0]), int(flags[2])), (0, 0), where)


def test_motion_envelope_keeps_approaching_samples(test, device):
    """Negative control of the plane culling: a sliding box link that starts 3 mm above the ground (beyond the
    reach) and falls 4 mm within the step stays a candidate through its swept envelope and lands in that step,
    publishing the same states, forces and contact pairs as with an unbounded plane, in FP64 and FP32."""
    for precision in ("fp64", "fp32"):
        runs = [box_on_plane(device, precision, 0.003, link=True, velocity=4.0) for _ in range(2)]
        for index in range(3):
            for unbounded, (run, state) in enumerate(runs):
                step(run, state, unbounded=bool(unbounded))
                test.assertTrue(run.last_stats.converged, (precision, index, run.last_stats))
            assert_snapshot(test, runs[0][1], snapshot(runs[1][1]))
            stats = [run.last_stats.variational for run, _ in runs]
            test.assertEqual(stats[0]["actor_contact_pairs"], stats[1]["actor_contact_pairs"])
            test.assertEqual(stats[0]["contact_pool"], stats[1]["contact_pool"])
            if index == 0:
                test.assertGreater(0.003, plane_reach(runs[0][0]))
                test.assertGreater(contact_output(*runs[0])[0], 0, precision)


def stats_scalars(stats):
    """Exact repr of every scalar Stats field (energies, norms, counts, statuses), wall-clock times left out."""
    plain = (int, float, str, bool, enum.Enum, type(None))
    return {
        f.name: repr(getattr(stats, f.name))
        for f in dataclasses.fields(stats)
        if "time" not in f.name and "seconds" not in f.name and isinstance(getattr(stats, f.name), plain)
    }


def test_culled_samples_change_no_output(test, device):
    """A box link resting on a level or tilted ground under gravity: culling its top face's plane candidates leaves
    every published state, force, contact pair, pool count, contact flag, residual and scalar Stats field (energies,
    norms, iteration counts) of five steps unchanged, with fewer candidates."""
    for precision, tilt in ((p, t) for p in ("fp64", "fp32") for t in (0.0, 0.5)):
        runs = [box_on_plane(device, precision, 5e-5, link=True, gravity=9.81, tilt=tilt) for _ in range(2)]
        for index in range(5):
            for unbounded, (run, state) in enumerate(runs):
                step(run, state, unbounded=bool(unbounded))
                test.assertTrue(run.last_stats.converged, (precision, tilt, index, run.last_stats))
            where = (precision, tilt, index)
            assert_snapshot(test, runs[0][1], snapshot(runs[1][1]))
            stats = [run.last_stats for run, _ in runs]
            for name in ("actor_contact_pairs", "contact_pool", "publication_status"):
                test.assertEqual(stats[0].variational[name], stats[1].variational[name], (where, name))
            test.assertEqual(stats_scalars(stats[0]), stats_scalars(stats[1]), where)
            np.testing.assert_array_equal(
                stats[0].variational["residual"], stats[1].variational["residual"], err_msg=str(where)
            )
            np.testing.assert_array_equal(runs[0][0]._contact.flags.numpy(), runs[1][0]._contact.flags.numpy())
            forces = [run.get_contact_forces(state).body_wrench for run, state in runs]
            np.testing.assert_array_equal(forces[0], forces[1], err_msg=str(where))
            counts = [s.variational["contact_spatial"]["candidates"] for s in stats]
            test.assertLess(counts[0], counts[1], where)
            test.assertGreater(counts[0], 0, where)


def test_moving_plane_is_not_culled(test, device):
    """A plane on a body (material contact only) moves within the step and stays unbounded: a cloth 0.5 m above it
    keeps all its plane candidates."""
    for unbounded in (False, True):
        run = materials.contact_solver(device=device, plane=True, body=True)
        source = run.model.state()
        x = source.particle_q.numpy()
        x[:, 2] = 0.5
        source.particle_q.assign(x)
        state = run.create_state(dt=1e-3, source=source)
        step(run, state, unbounded=unbounded)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        count = run.last_stats.variational["contact_spatial"]["candidates"]
        if unbounded:
            test.assertEqual(count, bounded)
        bounded = count
    test.assertEqual(bounded, run._contact.count)


class TestSolverContactSpatial(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_trial_contact_inputs,
        test_spatial_default,
        test_spatial_capacity_option,
        test_spatial_rounds,
        test_spatial_retry_freeze,
        test_spatial_miss_and_reference,
        test_spatial_capacity_reference,
        test_spatial_checkpoint,
        test_spatial_hard_and_stopped,
        test_spatial_reference_batches,
        test_spatial_graph_storage,
        test_spatial_device_iteration,
        test_plane_limit_covers_the_law_support,
        test_motion_envelope_keeps_approaching_samples,
        test_culled_samples_change_no_output,
        test_moving_plane_is_not_culled,
    ):
        add_function_test(TestSolverContactSpatial, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
