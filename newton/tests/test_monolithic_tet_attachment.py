# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tet vertices bonded to articulation links (``tet_attachment``)."""

import contextlib
import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.solver_monolithic import SolverMonolithic
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.tet_oracle import material

DT = 2e-3
DENSITY = 1000.0
CELL = 4e-3
"""Edge of the grid cubes [m]."""
TIGHT = SolverMonolithic.ResidualTolerances(force=1e-12, torque=1e-14, relative=1e-12)


class _Captured(Exception):
    """Raised in place of the Newton iteration, leaving the step's prediction in the solver."""


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def tree(builder, kind, com=(0.003, -0.002, 0.004), mass=0.02):
    """Links with offset centers of mass; returns the last link's index."""

    def link():
        inertia = wp.mat33((mass * np.diag([1e-4, 1.5e-4, 1.25e-4])).astype(np.float32))
        return builder.add_link(mass=mass, inertia=inertia, com=wp.vec3(*com), label=f"link{len(links)}")

    links, joints = [], []
    down = wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity())
    if kind == "free":
        links.append(link())
        joints.append(builder.add_joint_free(links[-1], label="root"))
        parent, first = links[-1], wp.transform(wp.vec3(0.01, 0.0, -0.03), wp.quat_identity())
    else:
        parent, first = -1, wp.transform(wp.vec3(0.01, 0.02, 0.1), wp.quat_rpy(0.2, -0.1, 0.3))
    if kind in ("hinge", "free", "mixed", "mimic"):
        links.append(link())
        joints.append(
            builder.add_joint_revolute(
                parent, links[-1], parent_xform=first, child_xform=down, axis=wp.vec3(0.0, 1.0, 0.0), label="hinge"
            )
        )
    elif kind == "fixed":
        links.append(link())
        joints.append(
            builder.add_joint_revolute(
                parent, links[-1], parent_xform=first, child_xform=down, axis=wp.vec3(0.0, 1.0, 0.0)
            )
        )
        links.append(link())
        joints.append(
            builder.add_joint_fixed(
                links[-2],
                links[-1],
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.01), wp.quat_identity()),
                child_xform=down,
            )
        )
    if kind == "mixed":
        shift = wp.transform(wp.vec3(0.0, 0.004, -0.02), wp.quat_rpy(0.1, 0.2, 0.0))
        links.append(link())
        joints.append(
            builder.add_joint_prismatic(
                links[-2], links[-1], parent_xform=shift, axis=wp.vec3(0.6, 0.0, 0.8), label="slide"
            )
        )
        links.append(link())
        joints.append(builder.add_joint_ball(links[-2], links[-1], parent_xform=shift, child_xform=down, label="ball"))
        links.append(link())
        joints.append(
            builder.add_joint_revolute(
                links[-2], links[-1], parent_xform=shift, child_xform=down, axis=wp.vec3(1.0, 0.0, 0.0), label="tip"
            )
        )
    if kind == "mimic":
        links.append(link())
        shift = wp.transform(wp.vec3(0.0, 0.0, -0.02), wp.quat_identity())
        joints.append(
            builder.add_joint_revolute(
                links[-2],
                links[-1],
                parent_xform=shift,
                child_xform=down,
                axis=wp.vec3(0.0, 1.0, 0.0),
                label="follower",
            )
        )
    builder.add_articulation(joints, label=kind)
    if kind == "mimic":
        builder.add_constraint_mimic(joint0=joints[-1], joint1=joints[-2], coef0=0.0, coef1=0.7)
    return links[-1]


def finalize_pose(builder, joint_q):
    """The FP64 world pose of every body at ``joint_q`` (host)."""
    model = builder.finalize(device="cpu")
    state = model.state()
    q = wp.array(np.asarray(joint_q, dtype=np.float32), dtype=float, device="cpu")
    newton.eval_fk(model, q, wp.zeros_like(model.joint_qd), state)
    return state.body_q.numpy().astype(np.float64)


def quat_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def bonded_scene(
    device,
    kind="hinge",
    *,
    cells=(2, 2, 2),
    young=2e5,
    poisson=0.4,
    stretch=1.0,
    gravity=(0.0, 0.0, -9.81),
    joint_q=None,
    joint_qd=None,
    gels=1,
    com=(0.003, -0.002, 0.004),
    link_mass=0.02,
    drive=None,
    add=None,
):
    """A tree with a block of tets below its last link, bonded by its top layer.

    ``add(builder, body, poses)`` adds to the scene; ``body`` is the bonded link, ``poses`` are the FP64 poses of
    all links. ``stretch`` is the uniform deformation gradient the Model positions already have (tension above 1).
    Returns (model, attachments, density array)."""
    builder = newton.ModelBuilder()
    builder.default_joint_cfg.limit_ke = builder.default_joint_cfg.limit_kd = 0.0
    body = tree(builder, kind, com, link_mass)
    if drive is not None:
        dofs = builder.joint_dof_count
        builder.joint_target_mode = [int(newton.JointTargetMode.POSITION_VELOCITY)] * dofs
        builder.joint_target_ke, builder.joint_target_kd = [drive[0]] * dofs, [drive[1]] * dofs
    q = np.asarray(builder.joint_q, dtype=np.float64) if joint_q is None else np.asarray(joint_q, dtype=np.float64)
    poses = finalize_pose(builder, q)
    pose = poses[body]
    turn = quat_matrix(pose[3:])
    builder.joint_q = q.tolist()
    if joint_qd is not None:
        builder.joint_qd = list(joint_qd)
    mu, lam = young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    attachments = []
    for gel in range(gels):
        low = np.array([-0.5 * cells[0] * CELL + 0.03 * gel, -0.5 * cells[1] * CELL, -0.02 - cells[2] * CELL])
        first, first_tet = builder.particle_count, builder.tet_count
        builder.add_soft_grid(
            pos=wp.vec3(*(pose[:3] + turn @ low).tolist()),
            rot=wp.quat(*pose[3:].tolist()),
            vel=wp.vec3(0.0),
            dim_x=cells[0],
            dim_y=cells[1],
            dim_z=cells[2],
            cell_x=CELL,
            cell_y=CELL,
            cell_z=CELL,
            density=DENSITY,
            k_mu=mu,
            k_lambda=lam,
            k_damp=0.0,
            particle_radius=0.0,
        )
        x = np.asarray(builder.particle_q[first:], dtype=np.float64)
        height = (x - pose[:3]) @ turn[:, 2]
        top = np.flatnonzero(height > height.max() - 1e-5) + first
        attachments.append({"body": body, "particles": top.tolist()})
        # The grid's own vertex masses follow its cells; the consistent mass needs the tets' row sums.
        for p in range(first, builder.particle_count):
            builder.particle_mass[p] = 0.0
        for e in range(first_tet, builder.tet_count):
            corners = np.asarray([builder.particle_q[p] for p in builder.tet_indices[e]], dtype=np.float64)
            for p in builder.tet_indices[e]:
                builder.particle_mass[p] += DENSITY * abs(np.linalg.det(corners[1:] - corners[0])) / 24
            builder.tet_poses[e] = (stretch * np.asarray(builder.tet_poses[e])).tolist()
    if add is not None:
        add(builder, body, poses)
    model = builder.finalize(device=device)
    model.set_gravity(gravity)
    density = wp.full(model.tet_count, DENSITY * stretch**3, dtype=float, device=device)
    return model, attachments, density


def make_solver(model, attachments, density, *, precision="fp64", mass_mode="consistent", **options):
    base = {
        "friction_velocity_scale": 0.0,
        "friction_coefficient": 0.0,
        "newton_max_iterations": 20,
        "linear_max_iterations": 200,
        "linear_tolerance": 1e-6,
    }
    if options.get("use_cuda_graph"):  # Graphs hold the production PCG only.
        base["pcg_mode"] = SolverMonolithic.PCGMode.PRODUCTION
    return SolverMonolithic(
        model,
        tet_attachment=attachments,
        mass_mode=mass_mode,
        tet_rest_density=density if mass_mode == "consistent" else None,
        precision=precision,
        **{**base, **options},
    )


def capture(solver, state, dt=DT, control=None):
    """Prepare one step of ``solver`` from ``state`` and stop before its first Newton round."""
    control = solver.create_control() if control is None else control
    out = solver._states.copy(state)
    with patch.object(solver, "_iterate_articulation", side_effect=_Captured), contextlib.suppress(_Captured):
        solver.step(state, out, control, None, dt)
    solver._refresh_candidates()


def moving_state(solver, model, joint_qd, dt=DT):
    """A state at the Model's coordinates with ``joint_qd``, its bonded tets moving with their links."""
    source = model.state()
    source.joint_qd.assign(np.asarray(joint_qd, dtype=np.float32))
    solver.place_attached_tets(source, dt=dt)
    return solver.create_state(dt=dt, source=source)


def advance(solver, state, steps, dt=DT, control=None):
    """Take converged steps in place of ``state``; returns the last state."""
    control = solver.create_control() if control is None else control
    out = solver._states.copy(state)
    for step in range(steps):
        solver.step(state, out, control, None, dt)
        stats = solver.last_stats
        if stats.status != solver.Status.SUCCESS:
            raise AssertionError(f"step {step}: {stats.status}: {stats.failure_reason}")
        state, out = out, state
    return state


def link_poses(solver, state):
    """FP64 COM and rotation of every packed link at a state, from the solver's own kinematics."""
    solver._kinematics.evaluate_state(state)
    return tuple(a.numpy().astype(np.float64) for a in (solver._kinematics.com, solver._kinematics.rotations))


def dense_tangent(solver):
    matrix = solver._linear.k_global_scalar_bsr
    out = np.zeros((matrix.nrow, matrix.nrow))
    offsets, columns, values = matrix.offsets.numpy(), matrix.columns.numpy(), matrix.values.numpy()
    for row in range(matrix.nrow):
        np.add.at(out[row], columns[offsets[row] : offsets[row + 1]], values[offsets[row] : offsets[row + 1]])
    return out


COORDINATES = {
    "hinge": [0.4],
    "fixed": [0.4],
    "mimic": [0.5, 0.35],
    "mixed": [0.4, 0.01, 0.096, 0.192, -0.096, 0.972, 0.3],
    "free": [0.1, 0.0, 0.2, 0.096, 0.192, -0.096, 0.972, 0.5],
}
RATES = {
    "hinge": [30.0],
    "fixed": [30.0],
    "mimic": [30.0, 21.0],
    "mixed": [20.0, 0.3, 8.0, -10.0, 5.0, 25.0],
    "free": [0.2, -0.1, 0.3, 10.0, -8.0, 12.0, 20.0],
}


def coordinates(kind):
    q = np.asarray(COORDINATES[kind])
    start = {"mixed": 2, "free": 3}.get(kind)
    if start is not None:
        q[start : start + 4] /= np.linalg.norm(q[start : start + 4])
    return q


def tensioned(device, kind, mass_mode="consistent", seed=1, stretch=1.05, **options):
    """A solver at a random iterate of a step in which a stretched bonded tet turns quickly with its link."""
    model, attachments, density = bonded_scene(device, kind, stretch=stretch, joint_q=coordinates(kind))
    solver = make_solver(model, attachments, density, mass_mode=mass_mode, linear_max_iterations=20, **options)
    capture(solver, moving_state(solver, model, RATES[kind]))
    layout = solver._layout
    scale = np.full(layout.scalar_dof_count, 2e-5)
    scale[: layout.q_dof_count] = 5e-4
    solver._delta.assign(scale * np.random.default_rng(seed).uniform(-1, 1, len(scale)))
    solver._take_trial(1.0, DT)
    solver._accepted, solver._trial = solver._trial, solver._accepted
    solver._refresh_candidates()
    return model, solver


def joint_parts(solver):
    """The joint rows' residual and tangent without the links' own terms, folded for mimic followers."""
    count = solver._layout.q_dof_count
    residual = np.zeros(solver._layout.scalar_dof_count)
    residual[:count] = solver._objective.residual.numpy()
    tangent = np.zeros((count, count))
    tangent[:] = solver._objective.tangent.numpy().reshape(count, count)
    if solver._mimic is not None:
        fold = solver._mimic.projections[0]
        keep = np.flatnonzero(solver._mimic.master.numpy()[:count] == np.arange(count))
        residual[keep] = fold.T @ residual[:count]
        reduced = fold.T @ tangent @ fold
        tangent = np.zeros((count, count))
        tangent[np.ix_(keep, keep)] = reduced
    return residual, tangent


def check_finite_differences(test, device, kind, mass_mode, volume_average, **scene):
    """The residual is the energy's gradient and the tangent the residual's symmetrized Jacobian.

    The links' own joint terms are taken off both sides: their tangent leaves out the turning of their mass's force."""
    step = 1e-7  # rad and m; the gel's stiffening makes a longer step's own error visible
    _, solver = tensioned(device, kind, mass_mode, tet_volume_average=volume_average, **scene)
    problem, count = solver._problem, solver._layout.scalar_dof_count
    joints = solver._layout.q_dof_count
    problem.evaluate_accepted(DT)
    residual = solver._complete_r.numpy().copy()
    own, own_tangent = joint_parts(solver)
    attachment = solver._attachment
    magnitude, forces = (wp.zeros(count, dtype=wp.float64, device=device) for _ in range(2))
    attachment._add_rows(solver._kinematics, True, magnitude)
    attachment._add_rows(solver._kinematics, False, forces)
    test.assertTrue((magnitude.numpy()[:joints] >= np.abs(forces.numpy()[:joints])).all())
    if solver._mimic is None:
        test.assertTrue((solver._complete_a.numpy()[:joints] >= magnitude.numpy()[:joints]).all())
    problem.linearize(0, search=True)
    outside = np.zeros((count, count))
    operator = solver._linear._material_operator
    if volume_average:
        outside = operator.dense()
        test.assertGreater(np.abs(outside[:joints]).max(), 0.01 * np.abs(dense_tangent(solver)[:joints]).max())
        x = np.random.default_rng(2).normal(size=count)
        product, size = (wp.zeros(count, dtype=wp.float64, device=device) for _ in range(2))
        operator.add_product(wp.array(x, dtype=wp.float64, device=device), operator.ones, product, magnitude=size)
        expected = outside @ x
        np.testing.assert_allclose(product.numpy(), expected, rtol=0, atol=1e-13 * np.abs(expected).max())
        test.assertTrue((size.numpy() * (1 + 1e-12) >= np.abs(product.numpy())).all())
    tangent = dense_tangent(solver) + outside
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
    if volume_average:
        # The trials moved the Jacobians; the operator still holds the assembled state's tangent.
        np.testing.assert_array_equal(operator.dense(), outside)
    rows = np.arange(count)
    if solver._mimic is not None:
        rows = np.flatnonzero(solver._mimic.master.numpy() == rows)
    joint = rows[rows < joints]
    test.assertGreater(np.abs(residual[joint] - own[joint]).max(), 5e-5)
    np.testing.assert_allclose(gradient[rows], residual[rows], rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(tangent[joints:, joints:], tangent[joints:, joints:].T)
    np.testing.assert_array_equal(tangent[:joints, joints:], tangent[joints:, :joints].T)
    size = np.sqrt(np.abs(np.diag(tangent))[rows])
    scale = np.outer(size, size)
    error = (jacobian + jacobian.T)[np.ix_(rows, rows)] / 2 - tangent[np.ix_(rows, rows)]
    test.assertLess(np.abs(error / scale).max(), 1e-9)
    # A projected search tangent drops the second-order term, which leaves a positive semidefinite matrix.
    test.assertTrue(problem.projection_changes_tangent())
    solver._assemble(0, project_contact=True)
    test.assertEqual(problem.projection_changes_tangent(), solver._options.tet_search_tangent == "exact")
    projected = dense_tangent(solver) + (operator.dense() if volume_average else 0.0)
    projected[:joints, :joints] -= own_tangent
    projected = projected[np.ix_(rows, rows)] / scale
    test.assertLess(np.abs(projected - projected.T).max(), 1e-12)
    test.assertGreater(np.linalg.eigvalsh(projected).min(), -1e-9)
    test.assertGreater(np.abs(projected - tangent[np.ix_(rows, rows)] / scale).max(), 1e-7)


def test_residual_and_tangent_match_finite_differences(test, device):
    """Forces and stiffness of the bonded vertices on every kind of joint row, in both mass modes."""
    for kind in COORDINATES:
        for mass_mode in ("consistent", "lumped"):
            with test.subTest(kind=kind, mass_mode=mass_mode):
                check_finite_differences(test, device, kind, mass_mode, False)


def test_averaged_volume_tangent_matches_finite_differences(test, device):
    """The same with ``tet_volume_average``, part of whose tangent stays outside the assembled matrix."""
    for kind, mass_mode in (("mimic", "consistent"), ("mixed", "lumped"), ("free", "consistent")):
        with test.subTest(kind=kind, mass_mode=mass_mode):
            check_finite_differences(test, device, kind, mass_mode, True)


def test_exact_tangent_of_a_compressed_gel(test, device):
    """Compressed elements lose a part of their Hessian to the projection; ``tet_search_tangent="exact"`` keeps it in
    the joint rows and between them and the free vertices as well."""
    for kind, volume_average in (("mixed", False), ("free", True)):
        with test.subTest(kind=kind, volume_average=volume_average):
            check_finite_differences(
                test, device, kind, "consistent", volume_average, stretch=0.85, tet_search_tangent="exact"
            )
    with test.assertRaisesRegex(AssertionError, "not less than 1e-09"):
        check_finite_differences(test, device, "mixed", "consistent", False, stretch=0.85)


def equivalent_model(solver, model, kind, joint_q, device, com=(0.003, -0.002, 0.004)):
    """The tree without particles, the gel's discrete mass matrix merged into its link."""
    attachment = solver._attachment
    ids, r = attachment.member_ids, attachment.member_offsets
    index = {int(p): i for i, p in enumerate(ids)}
    matrix = np.zeros((len(r), len(r)))
    if attachment.lumped:
        matrix[np.diag_indices(len(r))] = model.particle_mass.numpy()[ids]
    else:
        for tet, weight in zip(model.tet_indices.numpy(), solver._tet.physics.coefficients.numpy(), strict=True):
            for a in tet:
                for b in tet:
                    matrix[index[int(a)], index[int(b)]] += weight * (2 if a == b else 1)
    body = int(attachment.bonds.bodies[0])
    inertia = model.body_inertia.numpy()[body].astype(np.float64)
    gel, first = matrix.sum(), matrix.sum(axis=0) @ r
    mass = float(model.body_mass.numpy()[body]) + gel
    shift = first / mass
    spread = np.trace(inertia) / 2 * np.eye(3) - inertia + r.T @ matrix @ r - mass * np.outer(shift, shift)
    inertia = np.trace(spread) * np.eye(3) - spread
    builder = newton.ModelBuilder()
    builder.default_joint_cfg.limit_ke = builder.default_joint_cfg.limit_kd = 0.0
    tree(builder, kind, com)
    builder.joint_q = list(joint_q)
    other = builder.finalize(device=device)
    other.gravity.assign(model.gravity)
    for array, value in (
        (other.body_mass, mass),
        (other.body_inv_mass, 1 / mass),
        (other.body_inertia, inertia),
        (other.body_inv_inertia, np.linalg.inv(inertia)),
        (other.body_com, model.body_com.numpy()[body] + shift),
    ):
        values = array.numpy()
        values[body] = value
        array.assign(values)
    return other


def test_stiff_gel_moves_like_the_same_mass_in_its_link(test, device):
    """From rest under gravity the tree turns as if the gel were rigid, with the inertia of its mass matrix.

    A term missing from both the energy and the residual passes a finite-difference check; it fails here. The gap
    left by the gel's elasticity falls with its modulus."""
    options = {"linear_tolerance": 1e-10, "linear_max_iterations": 40, "newton_max_iterations": 30}
    options["residual_tolerances"] = TIGHT
    for kind, joint_q in (("hinge", [0.4]), ("mixed", [0.4, 0.01, 0.0, 0.0, 0.0, 1.0, 0.3])):
        for mass_mode in ("consistent", "lumped"):
            with test.subTest(kind=kind, mass_mode=mass_mode):
                gaps = []
                for young in (2e7, 2e9):
                    model, attachments, density = bonded_scene(
                        device, kind, cells=(1, 1, 1), joint_q=joint_q, young=young, poisson=0.3
                    )
                    solver = make_solver(model, attachments, density, mass_mode=mass_mode, **options)
                    other = equivalent_model(solver, model, kind, joint_q, device)
                    rigid = SolverMonolithic(
                        other, precision="fp64", friction_velocity_scale=0.0, friction_coefficient=0.0, **options
                    )
                    gel, reference = solver.create_state(dt=DT), rigid.create_state(dt=DT)
                    gap = 0.0
                    for _ in range(5):
                        gel, reference = advance(solver, gel, 1), advance(rigid, reference, 1)
                        rates = reference.joint_qd.numpy()
                        gap = max(gap, np.abs(gel.joint_qd.numpy() - rates).max() / np.abs(rates).max())
                    gaps.append(gap)
                # Measured: 9.2e-7 and at most 5.1e-8.
                test.assertLess(gaps[0], 5e-6)
                test.assertLess(gaps[1], 2e-7)


def placement_error(solver, state):
    """Largest distance [m] of a bonded vertex from ``c_b + R_b r_a`` at the state's own joint coordinates."""
    attachment = solver._attachment
    com, turn = link_poses(solver, state)
    body = attachment.bodies.numpy()
    expected = com[body] + np.einsum("nij,nj->ni", turn[body], attachment.offsets_host)
    return np.abs(state.particle_q.numpy()[attachment.bonds.particles] - expected).max()


def test_bonded_vertices_have_no_rows(test, device):
    """The free vertices alone own tet rows; the bond adds to joint rows that the articulation writes."""
    for precision in ("fp32", "fp64"):
        model, attachments, density = bonded_scene(device, "mixed", joint_q=coordinates("mixed"))
        solver = make_solver(model, attachments, density, precision=precision)
        bonded = np.asarray(attachments[0]["particles"])
        layout, mapping = solver._layout, solver._tet.mapping.numpy()
        free = np.setdiff1d(np.arange(model.particle_count), bonded)
        test.assertEqual(layout.q_dof_count, 6)
        test.assertEqual(layout.scalar_dof_count, 6 + 3 * len(free))
        np.testing.assert_array_equal(mapping[bonded], -1)
        np.testing.assert_array_equal(np.sort(mapping[free]), np.arange(len(free)))
        np.testing.assert_array_equal(solver._attachment.rows_host, np.arange(6))
        # Bonded vertices keep their mass, so they are not prescribed boundary vertices.
        np.testing.assert_array_equal(solver._tet_prescribed_host[bonded], 0)


def test_every_evaluation_uses_the_state_it_is_given(test, device):
    """A rejected trial leaves nothing behind, and a restart puts the bonded vertices back at the step start."""
    for kind in ("hinge", "mixed", "free"):
        for precision in ("fp32", "fp64"):
            with test.subTest(kind=kind, precision=precision):
                model, attachments, density = bonded_scene(device, kind, joint_q=coordinates(kind))
                solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=20)
                capture(solver, moving_state(solver, model, RATES[kind]))
                bonded = solver._attachment.bonds.particles
                problem = solver._problem
                problem.evaluate_accepted(DT)
                residual, magnitude = solver._complete_r.numpy().copy(), solver._complete_a.numpy().copy()
                position = solver._accepted.particle_q.numpy().copy()
                step = np.full(solver._layout.scalar_dof_count, 1e-4)
                step[: solver._layout.q_dof_count] = 0.3
                solver._delta.assign(step)
                solver._take_trial(1.0, DT)
                with contextlib.suppress(_StepFailure):  # An inverted element rejects the largest of these trials.
                    problem.evaluate(solver._trial, DT, build_tangent=False)
                test.assertLess(placement_error(solver, solver._trial), 1e-7 if precision == "fp32" else 1e-15)
                test.assertGreater(np.abs(solver._trial.particle_q.numpy()[bonded] - position[bonded]).max(), 1e-3)
                problem.evaluate_accepted(DT)
                np.testing.assert_array_equal(solver._complete_r.numpy(), residual)
                np.testing.assert_array_equal(solver._complete_a.numpy(), magnitude)
                np.testing.assert_array_equal(solver._accepted.particle_q.numpy(), position)
                solver._restart_from_step_start("domain", "test")
                test.assertFalse(np.any(solver._displacement(solver._accepted).numpy()))
                np.testing.assert_array_equal(solver._accepted.particle_q.numpy(), solver._original.particle_q.numpy())


def test_first_iterate_keeps_the_gel_on_its_link(test, device):
    """Every seed places the bonded vertices on the predicted link and lets the free ones follow it rigidly."""
    drives = {"joint_terms": SolverMonolithic.JointTerms(implicit_pd=True)}
    for joint_guess in ("velocity", "implicit_drive"):
        for guess in ("velocity", "feasible_velocity", "previous_position"):
            with test.subTest(joint_guess=joint_guess, guess=guess):
                model, attachments, density = bonded_scene(device, "hinge", joint_q=[0.4], drive=(5.0, 0.01))
                solver = make_solver(
                    model, attachments, density, tet_initial_guess=guess, joint_initial_guess=joint_guess, **drives
                )
                state, control = moving_state(solver, model, [30.0]), solver.create_control()
                control.joint_target_q.fill_(0.9)
                capture(solver, state, control=control)
                accepted = solver._accepted
                turned = float(accepted.joint_q.numpy()[0] - state.joint_q.numpy()[0])
                # The drive's own prediction moves the link further than its velocity does.
                (test.assertAlmostEqual if joint_guess == "velocity" else test.assertGreater)(turned, 30.0 * DT)
                test.assertLess(placement_error(solver, accepted), 1e-15)
                attachment = solver._attachment
                com, turn = link_poses(solver, accepted)
                rigid = com[-1] + attachment.member_offsets @ turn[-1].T
                x = accepted.particle_q.numpy()[attachment.member_ids]
                # With a velocity seed a free vertex continues its own velocity relative to the link, here none.
                test.assertLess(np.abs(x - rigid).max(), 1e-9)
                if guess == "feasible_velocity":
                    inverted = state.particle_qd.numpy()
                    free = np.setdiff1d(attachment.member_ids, attachment.bonds.particles)
                    away = state.particle_q.numpy()[free] - state.particle_q.numpy()[attachment.bonds.particles].mean(0)
                    inverted[free] -= 1.2 * away / DT
                    state.particle_qd.assign(inverted)
                    solver.reset_state(state, dt=DT)
                    capture(solver, state, control=control)
                    x = solver._accepted.particle_q.numpy()
                    corners = x[model.tet_indices.numpy()]
                    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
                    test.assertGreater(volume.min(), 0.05 * CELL**3 / 6)
                    test.assertLess(placement_error(solver, solver._accepted), 1e-15)


def test_long_turns_publish_the_link_pose(test, device):
    """Over a turn of more than two radians the bonded vertices stay at their link pose within rounding."""
    for precision, limit in (("fp32", 1.5e-7), ("fp64", 1e-15)):
        with test.subTest(precision=precision):
            model, attachments, density = bonded_scene(
                device, "free", cells=(1, 1, 1), joint_q=coordinates("free"), gravity=(0, 0, 0)
            )
            solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=40)
            state = moving_state(solver, model, [0.2, -0.1, 0.3, 40.0, -30.0, 50.0, 60.0])
            start = link_poses(solver, state)[1][-1]
            drift = 0.0
            for _ in range(30):
                state = advance(solver, state, 1)
                test.assertLess(placement_error(solver, state), limit)
                drift = max(drift, solver.last_stats.variational["tet_attachment_deviation"])
            # The increments end within rounding of the pose, and publishing removes that error.
            test.assertGreater(drift, 0.0)
            test.assertLess(drift, limit)
            end = link_poses(solver, state)[1][-1]
            test.assertLess(np.trace(end @ start.T), 1 + 2 * np.cos(2.0))


def mass_matrix(solver, model):
    if solver._attachment.lumped:
        return np.diag(model.particle_mass.numpy().astype(np.float64))
    matrix = np.zeros((model.particle_count,) * 2)
    for tet, weight in zip(model.tet_indices.numpy(), solver._tet.physics.coefficients.numpy(), strict=True):
        matrix[np.ix_(tet, tet)] += weight * (np.ones((4, 4)) + np.eye(4))
    return matrix


def test_published_wrench_balances_the_gel(test, device):
    """The wrench on the link is the gel's weight minus its rate of momentum, and it drives the joint.

    The lumped case averages the volume changes, which adds no force of its own."""
    gravity = np.array([1.0, 2.0, -9.81], dtype=np.float32).astype(np.float64)
    # Relative to the gel's weight; the free rows' convergence tolerances set the FP32 one (measured 3.3e-3).
    for precision, limit, options in (("fp32", 1e-2, {}), ("fp64", 1e-9, {"residual_tolerances": TIGHT})):
        for mass_mode in ("consistent", "lumped"):
            with test.subTest(precision=precision, mass_mode=mass_mode):
                model, attachments, density = bonded_scene(device, "hinge", joint_q=[0.4], gravity=gravity, gels=2)
                modes = {"mass_mode": mass_mode, "tet_volume_average": mass_mode == "lumped"}
                solver = make_solver(model, attachments, density, precision=precision, **modes, **options)
                state = advance(solver, moving_state(solver, model, [20.0]), 2)
                before = state.particle_qd.numpy().astype(np.float64)
                state = advance(solver, state, 1)
                rate = (state.particle_qd.numpy() - before) / DT
                matrix = mass_matrix(solver, model)
                force = matrix.sum(axis=1)[:, None] * gravity - matrix @ rate
                com = link_poses(solver, state)[0][0]
                lever = state.particle_q.numpy() - com
                wrenches = solver.get_attachment_wrenches(state)
                test.assertEqual(wrenches["tet"], (0, 1))
                test.assertEqual(wrenches["body"], (attachments[0]["body"],) * 2)
                test.assertTrue(wrenches["valid"])
                count = model.particle_count // 2
                for gel, vertices in enumerate((slice(0, count), slice(count, None))):
                    expected = force[vertices].sum(axis=0)
                    moment = np.cross(lever[vertices], force[vertices]).sum(axis=0)
                    size = np.linalg.norm(expected)
                    test.assertGreater(size, 1e-3)
                    test.assertLess(np.abs(wrenches["force"][gel] - expected).max(), limit * size)
                    test.assertLess(np.abs(wrenches["moment"][gel] - moment).max(), limit * size * 0.05)
                # The hinge row without the gels, at the converged state, equals their moment about its axis.
                solver._problem.evaluate(solver._accepted, DT, build_tangent=False)
                own = float(solver._objective.residual.numpy()[0])
                frame = model.joint_X_p.numpy()[0].astype(np.float64)
                axis = quat_matrix(frame[3:])[:, 1]
                torque = (wrenches["moment"] + np.cross(com - frame[:3], wrenches["force"])).sum(axis=0) @ axis
                test.assertGreater(abs(torque), 1e-5)
                # What the hinge row was left with: at most its own tolerance (FP32: 4.6e-6 of 1.8e-4 N m).
                left = float(solver._criterion.tau.numpy()[0])
                test.assertLess(left, 0.05 * abs(torque))
                test.assertLess(abs(own - torque), left + 1e-9 * abs(torque))


def test_prescribing_the_link_motion_gives_the_same_gel(test, device):
    """The free vertices of a gel on a falling link move and stretch as when the bonded ones are fixed vertices that
    follow the recorded positions through the tet control."""
    options = {"linear_tolerance": 1e-12, "linear_max_iterations": 80, "newton_max_iterations": 30}
    options["residual_tolerances"] = SolverMonolithic.ResidualTolerances(force=1e-14, torque=1e-16, relative=1e-10)
    for mass_mode, average in (("consistent", False), ("lumped", True)):
        with test.subTest(mass_mode=mass_mode, average=average):
            model, attachments, density = bonded_scene(device, joint_q=[0.4], poisson=0.45)
            options |= {"mass_mode": mass_mode, "tet_volume_average": average}
            solver = make_solver(model, attachments, density, **options)
            fixed = bonded_scene(device, joint_q=[0.4], poisson=0.45)[0]
            bonded = np.asarray(attachments[0]["particles"])
            for array in (fixed.particle_mass, fixed.particle_inv_mass):
                values = array.numpy()
                values[bonded] = 0.0
                array.assign(values)
            replay = make_solver(fixed, None, density, **options)
            control = replay.create_control()
            target = control._monolithic_tet.target_position
            free = np.setdiff1d(np.arange(model.particle_count), bonded)
            indices, poses = model.tet_indices.numpy(), model.tet_poses.numpy().astype(np.float64)
            materials = model.tet_materials.numpy()

            def stresses(x, indices=indices, poses=poses, materials=materials):
                f = np.stack([x[indices[:, k]] - x[indices[:, 0]] for k in (1, 2, 3)], axis=2) @ poses
                return np.array([material(g, m[0], m[1], True)[1] for g, m in zip(f, materials, strict=True)])

            state, other = solver.create_state(dt=DT), replay.create_state(dt=DT)
            start, worst, sizes = state.particle_q.numpy()[free], [0.0, 0.0], [0.0, 0.0]
            for _ in range(10):
                state = advance(solver, state, 1)
                positions = target.numpy()
                positions[bonded] = state.particle_q.numpy()[bonded]
                target.assign(positions)
                other = advance(replay, other, 1, control=control)
                x, y = state.particle_q.numpy(), other.particle_q.numpy()
                pairs = ((x[free] - start, y[free] - start), (stresses(x), stresses(y)))
                for k, (left, right) in enumerate(pairs):
                    worst[k] = max(worst[k], np.abs(left - right).max())
                    sizes[k] = max(sizes[k], np.abs(right).max())
            relative = np.asarray(worst) / sizes
            # Measured over 20 steps: 1e-13 of the displacement and 1.8e-10 of the stress.
            test.assertLess(relative.max(), 1e-6)


def momentum(solver, model, state):
    """Linear and angular momentum of links and gel, from the published velocities."""
    history = getattr(state, solver._states.namespace)
    com, turn = link_poses(solver, state)
    rate, spin = history.link_v_com.numpy().astype(np.float64), history.link_omega.numpy().astype(np.float64)
    mass, inertia = model.body_mass.numpy().astype(np.float64), model.body_inertia.numpy().astype(np.float64)
    position, matrix = state.particle_q.numpy().astype(np.float64), mass_matrix(solver, model)
    flow, gel = mass[:, None] * rate, matrix @ state.particle_qd.numpy().astype(np.float64)
    turning = np.einsum("nij,njk,nlk,nl->ni", turn, inertia, turn, spin)
    return flow.sum(0) + gel.sum(0), (np.cross(com, flow) + turning).sum(0) + np.cross(position, gel).sum(0)


def test_floating_tree_conserves_momentum(test, device):
    """Linear momentum is conserved to rounding; the angular error is the time step's own, half at half the step."""
    errors = []
    for precision, dt, steps in (("fp64", DT, 6), ("fp64", DT / 2, 12), ("fp32", DT, 6)):
        model, attachments, density = bonded_scene(
            device, "free", cells=(1, 1, 1), joint_q=coordinates("free"), young=2e4, gravity=(0, 0, 0)
        )
        options = {"residual_tolerances": TIGHT} if precision == "fp64" else {}
        solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=40, **options)
        state = moving_state(solver, model, RATES["free"], dt)
        linear, angular = momentum(solver, model, state)
        state = advance(solver, state, steps, dt)
        end, turned = momentum(solver, model, state)
        # Measured: 7e-18 and 2.8e-8 kg m/s of 0.016.
        test.assertLess(np.abs(end - linear).max(), (1e-14 if precision == "fp64" else 1e-5) * np.linalg.norm(linear))
        errors.append(np.linalg.norm(turned - angular) / np.linalg.norm(angular))
    test.assertLess(errors[0], 1.5e-2)
    test.assertAlmostEqual(errors[0] / errors[1], 2.0, delta=0.2)
    test.assertAlmostEqual(errors[2], errors[0], delta=0.05 * errors[0])


def test_initial_velocities_follow_the_link(test, device):
    """A turning link refuses a gel at rest, takes ``v + w x s`` and starts like the same mass in the link."""
    # The link's center of mass is the gel's own, so that merging the gel does not move it.
    com = (0.0, 0.0, -0.022)
    scene = {"cells": (1, 1, 1), "joint_q": [0.4], "com": com, "poisson": 0.3, "young": 2e9}
    options = {"linear_tolerance": 1e-10, "linear_max_iterations": 40, "newton_max_iterations": 30}
    model, attachments, density = bonded_scene(device, "hinge", **scene)
    solver = make_solver(model, attachments, density, residual_tolerances=TIGHT, **options)
    source = model.state()
    source.joint_qd.fill_(30.0)
    with test.assertRaisesRegex(ValueError, r"particle \d+ has velocity .* m/s away .*place_attached_tets"):
        solver.create_state(dt=DT, source=source)
    placed = solver._states.copy(moving_state(solver, model, [30.0]))
    newton.eval_fk(model, source.joint_q, source.joint_qd, source)
    pose, twist = source.body_q.numpy()[0].astype(np.float64), source.body_qd.numpy()[0].astype(np.float64)
    lever = source.particle_q.numpy() - (pose[:3] + quat_matrix(pose[3:]) @ com)
    velocity = twist[:3] + np.cross(twist[3:], lever)
    source.particle_qd.assign(velocity.astype(np.float32))
    given = solver.create_state(dt=DT, source=source)
    bonded = np.asarray(attachments[0]["particles"])
    change = np.abs(given.particle_qd.numpy() - velocity)
    test.assertGreater(change[bonded].max(), 1e-3)
    test.assertLess(change[bonded].max(), DT * 30.0**2 * np.linalg.norm(lever, axis=1).max())
    np.testing.assert_array_equal(
        np.delete(given.particle_qd.numpy(), bonded, 0), np.delete(velocity.astype(np.float32), bonded, 0)
    )
    np.testing.assert_allclose(
        given.particle_qd.numpy()[bonded], placed.particle_qd.numpy()[bonded], rtol=0, atol=1e-14
    )
    other = equivalent_model(solver, model, "hinge", [0.4], device, com)
    rigid = SolverMonolithic(
        other,
        precision="fp64",
        friction_velocity_scale=0.0,
        friction_coefficient=0.0,
        residual_tolerances=TIGHT,
        **options,
    )
    reference = other.state()
    reference.joint_qd.fill_(30.0)
    reference = advance(rigid, rigid.create_state(dt=DT, source=reference), 1)
    expected = float(reference.joint_qd.numpy()[0])
    gaps = []
    for state in (placed, given):
        gaps.append(abs(float(advance(solver, solver._states.copy(state), 1).joint_qd.numpy()[0]) - expected))
    # Measured with the placed gel 8.5e-10 of 29.8 rad/s. The other gel starts its free vertices with the link's
    # instantaneous velocity, which differs from a step's chord in second order.
    test.assertLess(gaps[0], 1e-8)
    test.assertLess(gaps[1], 1e-5)

    # A position away from the link is refused as well, and the state is left as it was.
    moved = solver._states.copy(placed)
    x = moved.particle_q.numpy()
    x[bonded[1]] += (0.0, 1e-5, 0.0)
    moved.particle_q.assign(x)
    with test.assertRaisesRegex(ValueError, rf"particle {bonded[1]} has position 1e-05 m away"):
        solver.reset_state(moved, dt=DT)
    np.testing.assert_array_equal(moved.particle_q.numpy(), x)


def test_a_turning_state_can_be_reset(test, device):
    for precision in ("fp32", "fp64"):
        for kind in ("hinge", "mixed", "mimic"):
            with test.subTest(precision=precision, kind=kind):
                model, attachments, density = bonded_scene(device, kind, cells=(1, 1, 1), joint_q=coordinates(kind))
                solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=40)
                state = advance(solver, moving_state(solver, model, RATES[kind]), 3)
                free = np.setdiff1d(np.arange(model.particle_count), attachments[0]["particles"])
                x, v = state.particle_q.numpy()[free], state.particle_qd.numpy()[free]
                solver.reset_state(state, dt=DT)
                np.testing.assert_array_equal(state.particle_q.numpy()[free], x)
                np.testing.assert_array_equal(state.particle_qd.numpy()[free], v)
                test.assertFalse(np.any(solver.get_attachment_wrenches(state)["force"]))
                advance(solver, state, 1)


def test_checkpoints_name_the_bond(test, device):
    """A checkpoint resumes bit for bit and is refused by a solver with another bond."""
    model, attachments, density = bonded_scene(device, "mixed", cells=(1, 1, 1), joint_q=coordinates("mixed"))
    for precision in ("fp32", "fp64"):
        options = {"precision": precision, "linear_max_iterations": 40}
        solver = make_solver(model, attachments, density, **options)
        state = advance(solver, moving_state(solver, model, RATES["mixed"]), 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bond.npz"
            solver.save_checkpoint(state, path)
            again = make_solver(model, attachments, density, **options)
            resumed = again.create_state(dt=DT)
            again.load_checkpoint(resumed, path)
            for name in ("force", "moment"):
                np.testing.assert_array_equal(
                    again.get_attachment_wrenches(resumed)[name], solver.get_attachment_wrenches(state)[name]
                )
            first, second = advance(solver, state, 1), advance(again, resumed, 1)
            for name in ("joint_q", "joint_qd", "particle_q", "particle_qd"):
                np.testing.assert_array_equal(getattr(first, name).numpy(), getattr(second, name).numpy())
            fewer = [{**attachments[0], "particles": attachments[0]["particles"][:-1]}]
            other_link = [{**attachments[0], "body": attachments[0]["body"] - 1}]
            for bond in (fewer, other_link, None):
                other = make_solver(model, bond, density, **options)
                target = other.create_state(dt=DT)
                before = target.particle_q.numpy()
                with test.assertRaises(ValueError):
                    other.load_checkpoint(target, path)
                np.testing.assert_array_equal(target.particle_q.numpy(), before)


def test_a_failed_step_returns_its_input(test, device):
    model, attachments, density = bonded_scene(device, "hinge", cells=(1, 1, 1), joint_q=[0.4])
    for precision in ("fp32", "fp64"):
        solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=40)
        state = advance(solver, moving_state(solver, model, [20.0]), 1)
        history = getattr(state, solver._states.namespace)
        names = [name for name in solver._states.schema if name not in ("force_generation", "force_valid")]
        before = {name: getattr(history, name).numpy() for name in names}
        position = state.particle_q.numpy()
        out = solver._states.copy(state)
        with patch.object(solver, "_iterate_articulation", return_value=solver.Status.NONFINITE):
            solver.step(state, out, solver.create_control(), None, DT)
        test.assertEqual(solver.last_stats.status, solver.Status.NONFINITE)
        np.testing.assert_array_equal(out.particle_q.numpy(), position)
        for name in names:
            np.testing.assert_array_equal(getattr(getattr(out, solver._states.namespace), name).numpy(), before[name])


def loaded_scene(device, ratio, side, *, kp=0.05, dt=0.01, **options):
    """A light link held by a drive while the gel's weight pulls (``side`` 1) or pushes (-1) along it.

    Returns the solver, a state and a control that holds the load. ``ratio`` is about F L / K: the wrench's
    second-order stiffness over the joint row's own."""
    mass, lever = DENSITY * (2 * CELL) ** 3, 0.044
    stiffness = kp + (mass * lever**2 + 3e-7) / dt**2
    angle = 0.5 if side > 0 else 0.5 + np.pi
    model, attachments, density = bonded_scene(
        device,
        "hinge",
        joint_q=[angle],
        young=1e6,
        poisson=0.3,
        link_mass=2e-4,
        com=(0.0, 0.0, -0.02),
        gravity=(0.0, 0.0, -ratio * stiffness / (mass * lever)),
        drive=(kp, 1e-4),
    )
    options = {"linear_max_iterations": 60, "newton_max_iterations": 15, **options}
    solver = make_solver(
        model, attachments, density, joint_terms=SolverMonolithic.JointTerms(implicit_pd=True), **options
    )
    state, control = solver.create_state(dt=dt), solver.create_control()
    axis = quat_matrix(model.joint_X_p.numpy()[0, 3:].astype(np.float64))[:, 1]
    position = state.particle_q.numpy() - model.joint_X_p.numpy()[0, :3]
    weight = np.outer(model.particle_mass.numpy(), model.gravity.numpy()[0])
    control.joint_target_q.fill_(angle - float(np.cross(position, weight).sum(axis=0) @ axis) / kp)
    return solver, state, control


def test_second_order_term_carries_a_heavy_load(test, device):
    """With a load near the joint's own stiffness the steps converge; without the second-order term they stop."""
    for precision in ("fp32", "fp64"):
        for side, ratio in ((1, 1.0), (-1, 0.25)):
            with test.subTest(precision=precision, side=side):
                solver, state, control = loaded_scene(device, ratio, side, precision=precision)
                advance(solver, state, 3, 0.01, control)
        solver, state, control = loaded_scene(device, 1.0, 1, precision=precision)
        solver._attachment.second_order = False
        solver.step(state, solver._states.copy(state), control, None, 0.01)
        test.assertNotEqual(solver.last_stats.status, solver.Status.SUCCESS)


def test_negative_bond_curvature_falls_back(test, device):
    """A round whose directions all meet the bond's negative curvature searches again without its second-order term."""
    for precision in ("fp32", "fp64"):
        # The step starts with the whole gel compressed, whose push on the link outweighs the inertia.
        model, attachments, density = bonded_scene(
            device, "hinge", cells=(1, 1, 1), joint_q=[0.4], young=1e7, poisson=0.3, stretch=0.85, link_mass=1e-3
        )
        solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=40)
        # The unregularized solve and the smallest regularization only: larger ones hide the curvature.
        solver._config = dataclasses.replace(solver._config, regularization_values=(0.0, 1e-6))
        state = solver.create_state(dt=5e-3)
        solver.step(state, solver._states.copy(state), solver.create_control(), None, 5e-3)
        record = solver.last_stats.variational
        test.assertEqual(record["linear_direction_attempts"][0]["failure_reason"], "linear_non_positive_curvature")
        test.assertEqual(record["projected_search"][0], 0)
        test.assertTrue(any(trial["accepted"] and trial["tangent"] == "projected" for trial in record["trials"]))
        # With exact elements the round tries one regularization and then projects; otherwise it tries them in order.
        orders = {
            "exact": [("signed", 0.0), ("signed", 0.01), ("projected", 0.0)],
            "projected": [("signed", 0.0), ("signed", 1e-6)],
        }
        for form, order in orders.items():
            solver = make_solver(
                model, attachments, density, precision=precision, linear_max_iterations=200, tet_search_tangent=form
            )
            state = solver.create_state(dt=5e-3)
            solver.step(state, solver._states.copy(state), solver.create_control(), None, 5e-3)
            record = solver.last_stats.variational
            attempts = [
                (attempt["tangent"], attempt["regularization"]) for attempt in record["linear_direction_attempts"]
            ]
            test.assertEqual(attempts[: len(order)], order)
            if form == "exact":
                test.assertEqual(solver.last_stats.status, solver.Status.SUCCESS, solver.last_stats.failure_reason)
                test.assertEqual(record["projected_search"], [0])


def copy_steps(source, target, state, other):
    """Give the FP64 solver's ``other`` the FP32 solver's coordinates, rates and increments, bonded vertices apart."""
    history = (getattr(state, source._states.namespace), getattr(other, target._states.namespace))
    for (a, b), names in (
        ((state, other), ("joint_q", "joint_qd", "body_q", "body_qd", "particle_q", "particle_qd")),
        (history, [name for name, (_, kind) in source._states.schema.items() if kind not in (int, wp.int32, wp.int64)]),
    ):
        for name in names:
            if getattr(a, name).size:
                getattr(b, name).assign(getattr(a, name).numpy().astype(np.float64))
    for name in ("rigid_rotation", "rigid_bound_rotation"):
        if name in source._states.schema:
            turn = getattr(history[1], name)
            turn.assign(turn.numpy() / np.linalg.norm(turn.numpy(), axis=1, keepdims=True))
    for a, b in zip(source._steps[id(state)], target._steps[id(other)], strict=True):
        b.assign(a.numpy().astype(np.float64))


def test_rounding_allowance_covers_a_turning_gel(test, device):
    """The FP32 residual's scatter between nearby iterates stays within its rounding allowance as the gel turns.

    The scatter is what FP32 adds to the change of the FP64 residual at the same increments. Rounding of the step
    start is the same at every iterate, so it only moves the solution."""
    rng = np.random.default_rng(3)
    for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.6, 0.48, 0.64)):
        for angle in (0.2, np.pi / 4, np.pi / 2):
            with test.subTest(axis=axis, angle=angle):
                q = [0.1, 0.0, 0.2, *(np.sin(angle / 2) * np.asarray(axis)), np.cos(angle / 2), 0.0]
                model, attachments, density = bonded_scene(device, "free", joint_q=q, young=2e6, poisson=0.45)
                source = model.state()
                source.joint_qd.assign(np.asarray([0, 0, 0, *(5.0 * np.asarray(axis)), 0], dtype=np.float32))
                solvers = []
                for precision in ("fp32", "fp64"):
                    solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=20)
                    solver.place_attached_tets(source, dt=DT)
                    capture(solver, solver.create_state(dt=DT, source=source))
                    solvers.append(solver)
                single, double = solvers
                copy_steps(single, double, single._original, double._original)
                single._problem.evaluate_accepted(DT)
                single._problem.linearize(0)
                single._problem.assess(single._complete_r, single._complete_r)
                allowance = single._criterion.noise.numpy() * single._criterion.magnitude.numpy()
                rows = len(allowance)
                errors = []
                for _ in range(6):
                    scale = np.where(np.arange(rows) < single._layout.q_dof_count, 1e-6, 1e-8)
                    single._delta.assign((scale * rng.uniform(-1, 1, rows)).astype(np.float32))
                    single._take_trial(1.0, DT)
                    copy_steps(single, double, single._trial, double._trial)
                    double._attachment.place(double, double._trial)
                    values = [s._problem.evaluate(s._trial, DT, build_tangent=False)[1].numpy() for s in solvers]
                    errors.append(values[0] - values[1])
                scatter = np.ptp(errors, axis=0) / allowance
                # Measured: at most 0.032 on the joint rows and 0.25 on the free ones.
                test.assertLess(scatter.max(), 0.5)


def test_gel_rests_at_any_joint_angle(test, device):
    """A gel placed on a link turned away from the Model's coordinates starts without force or motion."""
    for precision, limit in (("fp32", 1e-6), ("fp64", 1e-7)):
        for kind, turned in (
            ("hinge", [1.3]),
            ("mimic", [1.0, 0.7]),
            ("mixed", [-0.7, 0.02, 0.5, 0.5, -0.5, 0.5, 1.1]),
        ):
            with test.subTest(precision=precision, kind=kind):
                model, attachments, density = bonded_scene(
                    device, kind, cells=(1, 1, 1), joint_q=coordinates(kind), gravity=(0, 0, 0)
                )
                solver = make_solver(model, attachments, density, precision=precision, linear_max_iterations=40)
                source = model.state()
                source.joint_q.assign(np.asarray(turned, dtype=np.float32))
                with test.assertRaisesRegex(ValueError, "position .* away from its place"):
                    solver.create_state(dt=DT, source=source)
                solver.place_attached_tets(source, dt=DT)
                state = solver.create_state(dt=DT, source=source)
                state = advance(solver, state, 2)
                # The rounding of the Model's rest shape: 2.9e-7 rad/s in FP32 and 4.6e-9 in FP64.
                test.assertLess(np.abs(state.joint_qd.numpy()).max(), limit)


def test_invalid_attachments_are_refused(test, device):
    """Every unsupported input stops construction with a message that names it."""
    model, attachments, density = bonded_scene(device, "fixed", joint_q=[0.4])
    body, particles = attachments[0]["body"], attachments[0]["particles"]
    free = next(p for p in range(model.particle_count) if p not in particles)
    entry = {"body": body, "particles": particles}

    def refused(pattern, value, scene=(model, density), **options):
        with test.subTest(pattern=pattern), test.assertRaisesRegex(ValueError, pattern):
            make_solver(scene[0], value, scene[1], **options)

    refused("must be a list", {body: particles})
    refused("entry 0 must be", [{"body": body}])
    refused("entry 0 must be", [{**entry, "stiffness": 1.0}])
    refused("got -1; hold vertices at a fixed place", [{**entry, "body": -1}])
    refused(f"in \\[0, {model.body_count}\\), got {model.body_count}", [{**entry, "body": model.body_count}])
    refused("got True", [{**entry, "body": True}])
    refused("nonempty list of particle indices", [{**entry, "particles": []}])
    refused("nonempty list of particle indices", [{**entry, "particles": [0.5]}])
    refused("particle 9999 is out of range", [{**entry, "particles": [9999]}])
    refused(f"particle {particles[0]} twice", [entry, {"body": body - 1, "particles": particles[:1]}])
    refused(f"particle {particles[0]} twice", [{**entry, "particles": [particles[0], *particles]}])
    refused(
        r"tet 0 to several bodies \(0 \('link0'\), 1 \('link1'\)\)",
        [entry, {"body": body - 1, "particles": [free]}],
    )
    refused("every movable vertex of tet 0", [{**entry, "particles": list(range(model.particle_count))}])
    refused("does not support material_model", [entry], material_model="kim_stable_no_log")

    def variant(change):
        builder = newton.ModelBuilder()
        builder.default_joint_cfg.limit_ke = builder.default_joint_cfg.limit_kd = 0.0
        link = tree(builder, "hinge")
        loose = builder.add_body(mass=0.1, inertia=wp.mat33(np.eye(3) * 1e-5), label="loose")
        for x in (0.0, 0.1):
            builder.add_soft_grid(
                pos=wp.vec3(x, 0.0, 0.0),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=1,
                dim_y=1,
                dim_z=1,
                cell_x=CELL,
                cell_y=CELL,
                cell_z=CELL,
                density=DENSITY,
                k_mu=1e5,
                k_lambda=1e5,
                k_damp=0.0,
            )
        change(builder, link)
        other = builder.finalize(device=device)
        return (other, wp.full(other.tet_count, DENSITY, dtype=float, device=device)), link, loose

    scene, link, loose = variant(lambda builder, link: None)
    refused(
        f"names body {loose} \\('loose'\\), a free rigid body",
        [{"body": loose, "particles": [0]}],
        scene,
        mass_mode="lumped",
    )
    scene, link, _ = variant(lambda builder, link: builder.add_particle(wp.vec3(0.0), wp.vec3(0.0), 0.01))
    count = scene[0].particle_count
    refused(f"particle {count - 1} is not a tetrahedron vertex", [{"body": link, "particles": [count - 1]}], scene)

    # Contact between tet bodies, and a cloth or a cable in the same scene.
    scene, link, _ = variant(lambda builder, link: None)
    bonded = [{"body": link, "particles": [0]}]
    refused("does not support tet_contact", bonded, scene, tet_contact={"normal_stiffness": 1e9, "thickness": 1e-3})
    added = []

    def sheet(builder, link):
        corners = [builder.add_particle(wp.vec3(1.0 + x, y, 0.0), wp.vec3(), 1e-3) for x, y in ((0, 0), (1, 0), (0, 1))]
        added.append(builder.tri_count)
        builder.add_triangle(*corners, tri_ke=2000, tri_ka=2000, tri_kd=0, tri_drag=0, tri_lift=0)

    scene, link, _ = variant(sheet)
    cloth = SolverMonolithic.ClothInput(
        triangle_ids=(added.pop(),), bending=(1e-4, 1e-4), thickness=1e-3, surface_density=0.006
    )
    refused("does not support cloth_inputs", bonded, scene, cloth_inputs=[cloth])

    def cable(builder, link):
        added.append(
            tuple(builder.add_particle(wp.vec3(1.0, 0.02 * k, 0.0), wp.vec3(), (0.0, 1e-3, 5e-4)[k]) for k in range(3))
        )

    scene, link, _ = variant(cable)
    wire = SolverMonolithic.CableInput(
        particle_ids=added.pop(),
        EA=10.0,
        bending=((2e-3, 0.0), (0.0, 1e-3)),
        GJ=1e-3,
        radius=0.002,
        linear_density=0.05,
        rest_theta=(0.0, 0.0),
        rest_director=((0, 0, 1), (0, 0, 1)),
        fixed_theta=(True, False),
    )
    refused("does not support cable_inputs", bonded, scene, cable_inputs=[wire])

    def pin(builder, link):
        builder.particle_mass[2] = 0.0

    scene, link, _ = variant(pin)
    refused("particle 2 is a fixed vertex", [{"body": link, "particles": [2]}], scene)


def test_interface_without_attachments(test, device):
    model, _, density = bonded_scene(device, "hinge", cells=(1, 1, 1))
    for value in (None, []):
        solver = make_solver(model, value, density)
        state = solver.create_state(dt=DT)
        test.assertEqual(solver.get_attachment_wrenches(state)["tet"], ())
        test.assertFalse(hasattr(getattr(state, solver._states.namespace), "attachment_wrench"))
        with test.assertRaisesRegex(ValueError, "requires tet_attachment"):
            solver.place_attached_tets(state, dt=DT)


def test_graphs_match_eager_steps(test, device):
    """CUDA graphs bind every array of the bond: graph and eager steps agree bit for bit."""
    for precision in ("fp32", "fp64"):
        for kind, average in (("mimic", True), ("mixed", False)):
            with test.subTest(precision=precision, kind=kind):
                model, attachments, density = bonded_scene(device, kind, joint_q=coordinates(kind), stretch=1.05)
                options = {"precision": precision, "tet_volume_average": average}
                options["pcg_mode"] = SolverMonolithic.PCGMode.PRODUCTION
                ends = []
                for graph in (False, True):
                    solver = make_solver(model, attachments, density, use_cuda_graph=graph, **options)
                    state = advance(solver, moving_state(solver, model, RATES[kind]), 4)
                    wrenches = solver.get_attachment_wrenches(state)
                    ends.append([getattr(state, name).numpy() for name in ("joint_q", "joint_qd", "particle_q")])
                    ends[-1] += [wrenches["force"], wrenches["moment"]]
                for eager, captured in zip(*ends, strict=True):
                    np.testing.assert_array_equal(captured, eager)


class TestMonolithicTetAttachment(unittest.TestCase):
    pass


devices = get_test_devices()
cpu = [d for d in devices if wp.get_device(d).is_cpu]
for function in (
    test_residual_and_tangent_match_finite_differences,
    test_averaged_volume_tangent_matches_finite_differences,
    test_exact_tangent_of_a_compressed_gel,
    test_stiff_gel_moves_like_the_same_mass_in_its_link,
    test_prescribing_the_link_motion_gives_the_same_gel,
):
    add_function_test(TestMonolithicTetAttachment, function.__name__, function, devices=cpu)
for function in (
    test_bonded_vertices_have_no_rows,
    test_every_evaluation_uses_the_state_it_is_given,
    test_first_iterate_keeps_the_gel_on_its_link,
    test_long_turns_publish_the_link_pose,
    test_published_wrench_balances_the_gel,
    test_floating_tree_conserves_momentum,
    test_initial_velocities_follow_the_link,
    test_a_turning_state_can_be_reset,
    test_checkpoints_name_the_bond,
    test_a_failed_step_returns_its_input,
    test_second_order_term_carries_a_heavy_load,
    test_negative_bond_curvature_falls_back,
    test_rounding_allowance_covers_a_turning_gel,
    test_gel_rests_at_any_joint_angle,
    test_invalid_attachments_are_refused,
    test_interface_without_attachments,
):
    add_function_test(TestMonolithicTetAttachment, function.__name__, function, devices=devices)
add_function_test(
    TestMonolithicTetAttachment,
    "test_graphs_match_eager_steps",
    test_graphs_match_eager_steps,
    devices=[d for d in devices if wp.get_device(d).is_cuda],
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
