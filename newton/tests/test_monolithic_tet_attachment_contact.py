# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shape contact on tets bonded to articulation links (``tet_attachment``)."""

import itertools
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_tet_attachment import (
    CELL,
    COORDINATES,
    DT,
    TIGHT,
    advance,
    bonded_scene,
    capture,
    coordinates,
    copy_steps,
    dense_tangent,
    joint_parts,
    link_poses,
    make_solver,
    mass_matrix,
    moving_state,
    quat_matrix,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

BOX = np.array([0.004, 0.02, 0.02])
"""Half extents of the box beside the gel [m]."""
STILL = {kind: [0.0] * (len(q) - (kind in ("mixed", "free"))) for kind, q in COORDINATES.items()}
CONTACT = {"contact_stiffness": 1e8, "normal_smoothing": 1e-6}


def shape_config(density=0.0):
    return newton.ModelBuilder.ShapeConfig(density=density, margin=0.0)


def box_beside(target, cells=(1, 1, 1), overlap=2e-5, half=BOX):
    """Add a box that overlaps the gel's +x side in the frame of its link, so that every loaded face has bonded
    vertices. ``target`` is ``"world"``, ``"body"`` (a free body) or the index of the link that carries it."""

    def add(builder, body, poses):
        pose = poses[body]
        offset = np.array([0.5 * cells[0] * CELL + half[0] - overlap, 0.0, -0.02 - 0.5 * cells[2] * CELL])
        world = wp.transform(wp.vec3(*(pose[:3] + quat_matrix(pose[3:]) @ offset)), wp.quat(*pose[3:]))
        size = dict(zip(("hx", "hy", "hz"), half, strict=True))
        if target == "body":
            builder.add_shape_box(builder.add_body(xform=world), **size, cfg=shape_config(500.0))
        elif target == "world":
            builder.add_shape_box(-1, xform=world, **size, cfg=shape_config())
        else:
            parent = wp.transform(wp.vec3(*poses[target][:3]), wp.quat(*poses[target][3:]))
            builder.add_shape_box(target, xform=wp.transform_inverse(parent) * world, **size, cfg=shape_config())

    return add


def quiet(call, *args, **kwargs):
    """Build a scene whose bonded top layer has no link shape behind it (see test_uncovered_faces_are_named)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="tet_attachment: ", category=RuntimeWarning)
        return call(*args, **kwargs)


def test_contact_matches_finite_differences(test, device):
    """The force on bonded vertices reaches the joints: energy, residual and tangent agree on both contact routes.

    Against a target that no unknown moves the tangent leaves out the turning of the pressed points, as for the shapes
    of links."""
    step = 1e-7  # rad and m
    for kind, target in (("hinge", "world"), ("free", "body"), ("mixed", 0), ("mixed", 1), ("mimic", "body")):
        with test.subTest(kind=kind, target=target):
            model, attachments, density = bonded_scene(
                device, kind, cells=(1, 1, 1), stretch=1.05, joint_q=coordinates(kind), add=box_beside(target)
            )
            solver = quiet(make_solver, model, attachments, density, linear_max_iterations=20, **CONTACT)
            legacy = 0 if target == "body" else solver._contact.count
            test.assertEqual((solver._contact.legacy_count, solver._contact.count), (legacy, 30))
            capture(solver, moving_state(solver, model, STILL[kind]))
            count, joints = solver._layout.scalar_dof_count, solver._layout.q_dof_count
            scale = np.where(np.arange(count) < joints, 2e-5, 2e-6)
            solver._delta.assign(scale * np.random.default_rng(1).uniform(-1, 1, count))
            solver._take_trial(1.0, DT)
            solver._accepted, solver._trial = solver._trial, solver._accepted
            solver._refresh_candidates()
            problem = solver._problem
            problem.evaluate_accepted(DT)
            residual, (own, own_tangent) = solver._complete_r.numpy().copy(), joint_parts(solver)
            test.assertEqual(int(solver._contact.pool.records.count.numpy()[0]), 6)
            problem.linearize(0)
            tangent = dense_tangent(solver)
            tangent[:joints, :joints] -= own_tangent
            gradient, jacobian = np.zeros(count), np.zeros((count, count))
            for i in range(count):
                energies, residuals = [], []
                for sign in (1, -1):
                    delta = np.zeros(count)
                    delta[i] = sign * step
                    solver._delta.assign(delta)
                    solver._take_trial(1.0, DT)
                    energy, value, _ = problem.evaluate(solver._trial, DT, build_tangent=False)
                    energies.append(float(energy))
                    residuals.append(value.numpy() - joint_parts(solver)[0])
                gradient[i] = (energies[0] - energies[1]) / (2 * step)
                jacobian[:, i] = (residuals[0] - residuals[1]) / (2 * step)
            rows = np.arange(count)
            if solver._mimic is not None:
                rows = np.flatnonzero(solver._mimic.master.numpy() == rows)
            joint = int(np.count_nonzero(rows < joints))
            test.assertGreater(np.abs((residual - own)[:joints]).max(), 1e-4)
            np.testing.assert_allclose(gradient[rows], residual[rows], rtol=1e-9, atol=1e-9)
            size = np.sqrt(np.abs(np.diag(tangent))[rows])
            error = ((jacobian + jacobian.T) / 2 - tangent)[np.ix_(rows, rows)] / np.outer(size, size)
            turning = np.abs(error[:joint, :joint]).max()
            if target == "world":
                test.assertGreater(turning, 1e-6)
                test.assertLess(turning, 1e-4)
                error[:joint, :joint] = 0.0
            test.assertLess(np.abs(error).max(), 1e-9)


def total(array):
    return array.numpy().astype(np.float64).sum(axis=0)


def test_wrench_carries_the_contact_force(test, device):
    """Contact force, weight and rate of momentum of a pressed gel add up to its wrench on the link, and that wrench
    drives the joint. On the free box the contact force is taken from the box's own motion. In FP32 the balances hold to
    its rounding; the driven finger of the tactile scenes (E2) loads no face with bonded vertices, so this is their
    FP32 check. The published joint force holds the contact on the bonded vertices, the link's body wrench does not."""
    gravity = np.array([1.0, 2.0, -9.81], dtype=np.float32).astype(np.float64)
    options = {"friction_coefficient": 0.5, "friction_velocity_scale": 1e-3, "linear_max_iterations": 80}
    graphs = wp.get_device(device).is_cuda
    # The mixed tree's links soon part: its first step has the force.
    for kind, target, steps, overlap, precision in (
        ("hinge", "world", 2, 2e-5, "fp64"),
        ("hinge", "body", 2, 2e-5, "fp64"),
        ("mixed", 0, 1, 2e-4, "fp64"),
        ("hinge", "world", 2, 2e-5, "fp32"),
        ("hinge", "body", 2, 2e-5, "fp32"),
    ):
        exact = precision == "fp64"
        tight = {"residual_tolerances": TIGHT} if exact else {"use_cuda_graph": graphs}
        # Measured in FP32 on the CPU: at most 1.9e-3, 4.2e-4 and 1.2e-5 m of the contact force.
        push_error, force_error, moment_error = (2e-5, 1e-7, 1e-9) if exact else (1e-2, 2e-3, 1e-4)
        for volume_average in (False, True):
            with test.subTest(kind=kind, target=target, volume_average=volume_average, precision=precision):
                model, attachments, density = bonded_scene(
                    device,
                    kind,
                    cells=(1, 1, 1),
                    joint_q=coordinates(kind),
                    gravity=gravity,
                    add=box_beside(target, overlap=overlap),
                )
                solver = quiet(
                    make_solver, model, attachments, density, precision=precision,
                    tet_volume_average=volume_average, **tight, **CONTACT, **options,
                )  # fmt: skip
                state = advance(solver, moving_state(solver, model, STILL[kind]), steps - 1)
                before, box_before = (a.numpy().astype(np.float64) for a in (state.particle_qd, state.body_qd))
                state = advance(solver, state, 1)
                rate = (state.particle_qd.numpy() - before) / DT
                matrix = mass_matrix(solver, model)
                weight = matrix.sum(axis=1)[:, None] * gravity - matrix @ rate
                contact = state._monolithic_coupled.contact_particle_force.numpy().astype(np.float64)
                size = np.linalg.norm(contact.sum(axis=0))
                bonded = np.asarray(attachments[0]["particles"])
                test.assertGreater(np.linalg.norm(contact[bonded].sum(axis=0)), 0.2 * size)
                test.assertGreater(size, 1e-3)
                if target == "body":
                    box = model.body_count - 1
                    push = (state.body_qd.numpy()[box, :3] - box_before[box, :3]) / DT - gravity
                    push *= model.body_mass.numpy()[box]
                    np.testing.assert_allclose(contact.sum(axis=0), -push, rtol=0, atol=push_error * size)
                published = solver.get_contact_forces(state)
                if kind == "hinge":
                    share_error = 1e-9 if exact else 1e-4  # measured in FP32 on the CPU: at most 6.4e-7
                    pivot = model.joint_X_p.numpy()[0].astype(np.float64)
                    axis = quat_matrix(pivot[3:])[:, 1]
                    arms = state.particle_q.numpy()[bonded].astype(np.float64) - pivot[:3]
                    torque = np.cross(arms, contact[bonded]).sum(axis=0) @ axis
                    test.assertGreater(abs(torque), 1e-3 * size)
                    np.testing.assert_allclose(published.joint_force[0], torque, rtol=share_error)
                    np.testing.assert_array_equal(published.body_wrench[attachments[0]["body"]], 0.0)
                    if target == "body":
                        pushed = published.body_wrench[model.body_count - 1, :3]
                        np.testing.assert_allclose(pushed, -contact.sum(axis=0), rtol=0, atol=share_error * size)
                poses, _ = link_poses(solver, state)
                link = solver._attachment.packed_bodies[0]
                force = weight + contact
                moment = np.cross(state.particle_q.numpy() - poses[link], force)
                wrenches = solver.get_attachment_wrenches(state)
                np.testing.assert_allclose(wrenches["force"][0], force.sum(axis=0), rtol=0, atol=force_error * size)
                np.testing.assert_allclose(wrenches["moment"][0], moment.sum(axis=0), rtol=0, atol=moment_error * size)
                if kind != "hinge":
                    continue
                solver._problem.evaluate(solver._accepted, DT, build_tangent=False)
                own = float(solver._objective.residual.numpy()[0])
                frame = model.joint_X_p.numpy()[0].astype(np.float64)
                axis = quat_matrix(frame[3:])[:, 1]
                torque = (wrenches["moment"][0] + np.cross(poses[link] - frame[:3], wrenches["force"][0])) @ axis
                left = float(solver._criterion.tau.numpy()[0])
                test.assertGreater(abs(torque), 1e-5)
                test.assertLess(abs(own - torque), left + force_error * abs(torque))


def test_samples_leave_out_the_link(test, device):
    """A bonded tet gets no samples against the shapes of its link and of links welded to it, nor on faces with three
    bonded vertices. The samples that stay keep their own friction and stiffness, on both routes."""

    def add(builder, body, poses):
        # On "fixed" the bonded link is welded to the one before it; all four boxes stand beside the first gel.
        for target in (body, body - 1, "world", "body"):
            box_beside(target, overlap=2e-5 if isinstance(target, int) else -1e-3)(builder, body, poses)
        for a, b in itertools.combinations(range(4), 2):
            builder.add_shape_collision_filter_pair(a, b)

    model, attachments, density = bonded_scene(
        device, "fixed", cells=(1, 1, 1), gels=2, joint_q=coordinates("fixed"), gravity=(0.0, 0.0, 0.0), add=add
    )
    first = attachments[:1]
    link, welded, wall, free = range(4)
    mu = {(0, wall): 0.1, (0, free): 0.2, (1, link): 0.3, (1, welded): 0.4, (1, wall): 0.5, (1, free): 0.6}
    pairs = [(("tet", g), s) for g, s in mu]
    options = {
        "friction_velocity_scale": 1e-3,
        "friction_coefficient": 0.9,
        "contact_friction": {
            "overrides": [{"pair": p, "mu": v} for p, v in zip(pairs, mu.values(), strict=True)],
        },
        "contact_stiffness": {
            "default": 1e7,
            "overrides": [{"pair": p, "stiffness": 1e8 * v} for p, v in zip(pairs, mu.values(), strict=True)],
        },
        "normal_smoothing": 1e-6,
        "linear_max_iterations": 40,
    }
    solver = quiet(make_solver, model, first, density, **options)
    contact = solver._contact
    test.assertEqual(contact.bonded_faces.shapes, (frozenset((link, welded)),))
    table = contact._batch.all_samples
    sources, faces, targets = (getattr(table, name).numpy() for name in ("sources", "faces", "targets"))
    test.assertTrue((sources[: contact.legacy_count] == -1).all())
    tet = sources == -1
    triangles = model.tri_indices.numpy()
    whole = np.isin(triangles, first[0]["particles"]).all(axis=1)
    test.assertEqual(np.count_nonzero(whole), 2)
    gels = np.asarray(solver._actors.face_tet)
    expected = {
        (f, slot, s) for f in range(len(triangles)) for slot in range(3) for g, s in mu if gels[f] == g and not whole[f]
    }
    slots = table.slots.numpy()
    found = list(zip(faces[tet].tolist(), slots[tet].tolist(), targets[tet].tolist(), strict=True))
    test.assertEqual(len(found), len(expected))
    test.assertEqual(set(found), expected)
    values = np.array([mu[int(gels[f]), s] for f, _, s in found])
    np.testing.assert_allclose(table.mu.numpy()[tet], values, rtol=1e-12)
    np.testing.assert_allclose(table.stiffness.numpy()[tet], 1e8 * values, rtol=1e-12)
    # An entry for a pair that is left out is an unused one.
    for name, value in (("contact_friction", {"mu": 0.7}), ("contact_stiffness", {"stiffness": 1e8})):
        table = {**options[name], "overrides": [*options[name]["overrides"], {"pair": (("tet", 0), link), **value}]}
        with test.assertRaisesRegex(ValueError, rf"{name} overrides\[6\].*no contact sample"):
            quiet(make_solver, model, first, density, **{**options, name: table})
    # The gel rests inside both link boxes without a force. Only the first gel's faces would meet them.
    state = solver.create_state(dt=DT)
    state = advance(solver, state, 2)
    test.assertEqual(float(np.abs(state._monolithic_coupled.contact_particle_force.numpy()).max()), 0.0)


def test_links_on_the_world_are_told_apart(test, device):
    """Links that never move are one body with the bonded link only where a joint without motion joins them; what
    stands on the world by itself keeps its contact, a link like a shape."""
    base = []

    def add(builder, body, poses):
        inertia = wp.diag(wp.vec3(1e-5))
        for _ in range(2):
            links = [builder.add_link(xform=wp.transform(*poses[body]), mass=0.02, inertia=inertia) for _ in range(3)]
            place = wp.transform(*poses[body])
            joints = [
                builder.add_joint_fixed(-1, links[0], parent_xform=place),
                builder.add_joint_fixed(links[0], links[1]),
                builder.add_joint_revolute(links[1], links[2], axis=wp.vec3(0.0, 1.0, 0.0)),
            ]
            builder.add_articulation(joints)
            base.append(links)
        for link in [*base[0], *base[1], -1]:
            builder.add_shape_sphere(link, radius=0.001, cfg=shape_config())

    model, attachments, density = bonded_scene(device, "hinge", cells=(1, 1, 1), add=add)
    entry = [{**attachments[0], "body": base[0][0]}]
    solver = quiet(make_solver, model, entry, density, linear_max_iterations=20, **CONTACT)
    test.assertEqual(solver._contact.bonded_faces.shapes, (frozenset((0, 1)),))


def test_uncovered_faces_are_named(test, device):
    """Faces with three bonded vertices get no contact; those without a link shape behind them are reported."""

    def behind(width, mesh=False):
        def add(builder, body, poses):
            size = (0.5 * width, 0.01, 0.005)
            builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=shape_config())
            pose = wp.transform(wp.vec3(0.5 * width - CELL, 0.0, -0.02 + size[2]), wp.quat_identity())
            if mesh:
                source = newton.Mesh.create_box(*size, compute_normals=False, compute_uvs=False)
                source.build_sdf(device=device, max_resolution=32, texture_format="float32")
                builder.add_shape_mesh(body, xform=pose, mesh=source, cfg=shape_config())
            elif width:
                builder.add_shape_box(body, xform=pose, hx=size[0], hy=size[1], hz=size[2], cfg=shape_config())

        return add

    # Two by two cells: the box behind the gel covers all of the bonded side, half of it, or nothing.
    for name, add, count in (
        ("covered", behind(2 * CELL), 0),
        ("half", behind(CELL), 4),
        ("bare", behind(0.0), 8),
        ("nothing to touch", None, 0),
        ("mesh", behind(CELL, True), 4),
    ):
        if name == "mesh" and device.is_cpu:
            continue  # Mesh contact needs a CUDA texture SDF.
        with test.subTest(name), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model, attachments, density = bonded_scene(device, "hinge", cells=(2, 2, 1), add=add)
            make_solver(model, attachments, density, linear_max_iterations=20, **CONTACT)
            messages = [str(w.message) for w in caught if "three bonded vertices" in str(w.message)]
            test.assertEqual(len(messages), int(count > 0))
            if count:
                test.assertIn(f"{count} surface face(s) of tet 0", messages[0])


def test_capacity_counts_the_joint_columns(test, device):
    """A pool too small for the joint columns fails the step by name."""
    model, attachments, density = bonded_scene(
        device, "mixed", cells=(1, 1, 1), joint_q=coordinates("mixed"), add=box_beside("body")
    )
    needed = quiet(make_solver, model, attachments, density, **CONTACT)._contact._batch.pool.max_support
    # The free box's six columns, the tree's six and two free vertices; the face without bonded vertices has 15.
    test.assertEqual(needed, 6 + 6 + 6)
    solver = quiet(make_solver, model, attachments, density, contact_factor_capacity=needed, **CONTACT)
    state = solver.create_state(dt=DT)
    with test.assertWarnsRegex(RuntimeWarning, "Contact capacity exceeded"):
        solver.step(state, state, solver.create_control(), None, DT)
    test.assertEqual(solver.last_stats.status, solver.Status.CONTACT_OVERFLOW)


def test_rounding_allowance_covers_the_contact(test, device):
    """The FP32 residual's scatter between nearby iterates of a pressed gel stays within its rounding allowance."""
    rng = np.random.default_rng(3)
    for target in ("world", "body"):
        with test.subTest(target=target):
            model, attachments, density = bonded_scene(
                device, "hinge", cells=(1, 1, 1), joint_q=[np.pi / 2], young=2e6, poisson=0.45, add=box_beside(target)
            )
            solvers = []
            for precision in ("fp32", "fp64"):
                solver = quiet(make_solver, model, attachments, density, precision=precision, **CONTACT)
                capture(solver, moving_state(solver, model, [0.0]))
                solver._refresh_candidates()
                solvers.append(solver)
            single, double = solvers
            copy_steps(single, double, single._original, double._original)
            rows = single._layout.scalar_dof_count
            scale = np.where(np.arange(rows) < single._layout.q_dof_count, 1e-6, 1e-8)

            def move(size, solver=single, scale=scale):
                solver._delta.assign((size * scale * rng.uniform(-1, 1, len(scale))).astype(np.float32))
                solver._take_trial(1.0, DT)

            # The gel carries a load where the allowance is taken.
            move(100.0)
            single._accepted, single._trial = single._trial, single._accepted
            single._problem.evaluate_accepted(DT)
            single._problem.linearize(0)
            single._problem.assess(single._complete_r, single._complete_r)
            test.assertEqual(int(single._contact.pool.records.count.numpy()[0]), 6)
            allowance = single._criterion.noise.numpy() * single._criterion.magnitude.numpy()
            errors = []
            for _ in range(8):
                move(1.0)
                copy_steps(single, double, single._trial, double._trial)
                double._attachment.place(double, double._trial)
                values = [s._problem.evaluate(s._trial, DT, build_tangent=False)[1].numpy() for s in solvers]
                errors.append(values[0] - values[1])
            scatter = np.ptp(errors, axis=0) / allowance
            # Measured: at most 0.030.
            test.assertLess(scatter.max(), 0.5)


def test_joint_columns_count_their_rounding(test, device):
    """The operation magnitude of a bonded column has the terms of the sums that form it, |t| and |w| x |s|, also where
    they cancel. The residual's scatter alone does not show them: the elastic forces round more."""

    def cross_abs(a, b):
        return np.abs(a[[1, 2, 0]] * b[[2, 0, 1]]) + np.abs(a[[2, 0, 1]] * b[[1, 2, 0]])

    for target in ("world", "body"):
        with test.subTest(target=target):
            model, attachments, density = bonded_scene(
                device, "hinge", cells=(1, 1, 1), joint_q=[0.4], add=box_beside(target)
            )
            solver = quiet(make_solver, model, attachments, density, linear_max_iterations=20, **CONTACT)
            state = moving_state(solver, model, [0.0])
            capture(solver, state)
            solver._problem.evaluate(solver._trial, DT, build_tangent=False)
            poses, _ = link_poses(solver, state)
            frame, com = model.joint_X_p.numpy()[0].astype(np.float64), poses[solver._attachment.packed_bodies[0]]
            axis = quat_matrix(frame[3:])[:, 1]
            linear = np.cross(axis, com - frame[:3])
            batch, triangles = solver._contact._batch, model.tri_indices.numpy()
            pool, x = batch.pool.candidates, state.particle_q.numpy().astype(np.float64)
            bonded = set(attachments[0]["particles"])
            count = int(pool.count.numpy()[0])
            faces, slots, sources = (getattr(batch.samples, n).numpy() for n in ("faces", "slots", "sources"))
            columns, supports, magnitude = (
                getattr(pool, n).numpy() for n in ("columns", "support_counts", "magnitude")
            )
            force, noise = batch.local_r.numpy(), batch.response.residual_magnitude.numpy()
            rotation, checked = batch.current.rotation.numpy(), 0
            for i in range(count):
                if (target == "body" and sources[i] != -1) or not np.any(force[i]):
                    continue
                share = products = arm = 0.0
                for node, vertex in enumerate(triangles[faces[i]]):
                    if int(vertex) in bonded:
                        weight = 2 / 3 if node == slots[i] % 3 else 1 / 6
                        lever = x[vertex] - com
                        share, arm = share + weight, arm + weight * lever
                        products = products + weight * cross_abs(axis, lever)
                if not share:
                    continue
                column = share * linear + np.cross(axis, arm)
                sums = 8 * (share * np.abs(linear) + products + np.abs(column))
                turn, load = rotation[i].T, np.abs(force[i])
                expected = np.abs(turn @ column) @ (noise[i] + 8 * load) + (np.abs(turn) @ sums) @ load
                found = magnitude[i, : supports[i]][columns[i, : supports[i]] == 0]
                test.assertEqual(len(found), 1)
                np.testing.assert_allclose(found[0], expected, rtol=1e-6)
                test.assertGreater((np.abs(turn) @ sums) @ load, 0.05 * expected)
                checked += 1
            test.assertGreaterEqual(checked, 3)


def test_graphs_match_eager_steps(test, device):
    """CUDA graphs bind the arrays of the bonded columns: graph and eager steps agree bit for bit."""
    for precision in ("fp32", "fp64"):
        for target in ("world", "body"):
            with test.subTest(precision=precision, target=target):
                model, attachments, density = bonded_scene(
                    device, "hinge", joint_q=coordinates("hinge"), add=box_beside(target, (2, 2, 2))
                )
                options = {"precision": precision, "alignment_policy": "projected", "tet_volume_average": True}
                options["pcg_mode"] = SolverMonolithic.PCGMode.PRODUCTION
                ends = []
                for graph in (False, True):
                    solver = quiet(make_solver, model, attachments, density, use_cuda_graph=graph, **CONTACT, **options)
                    state = advance(solver, moving_state(solver, model, [0.5]), 4)
                    wrenches = solver.get_attachment_wrenches(state)
                    ends.append([getattr(state, name).numpy() for name in ("joint_q", "joint_qd", "particle_q")])
                    ends[-1] += [wrenches["force"], wrenches["moment"]]
                for eager, captured in zip(*ends, strict=True):
                    np.testing.assert_array_equal(captured, eager)


class TestMonolithicTetAttachmentContact(unittest.TestCase):
    pass


devices = get_test_devices()
for function, chosen in (
    (test_contact_matches_finite_differences, [d for d in devices if wp.get_device(d).is_cpu]),
    (test_wrench_carries_the_contact_force, devices),
    (test_samples_leave_out_the_link, devices),
    (test_links_on_the_world_are_told_apart, devices),
    (test_uncovered_faces_are_named, devices),
    (test_capacity_counts_the_joint_columns, devices),
    (test_rounding_allowance_covers_the_contact, devices),
    (test_joint_columns_count_their_rounding, devices),
    (test_graphs_match_eager_steps, [d for d in devices if wp.get_device(d).is_cuda]),
):
    add_function_test(TestMonolithicTetAttachmentContact, function.__name__, function, devices=chosen)

if __name__ == "__main__":
    unittest.main(verbosity=2)
