# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The contact tangent follows a dynamic target's rotation.

A shape-contact sample's force is formed in its target's frame, F = R_t r_local, so it turns with the target:
d(R_t^T u) / dtheta_t = -R_t^T (w x u). The Gauss-Newton tangent (one outer product per weighted factor) omitted this
block. In the FP32 64-box stack every Newton step answering the vertical rows' FP32 summation floor kept a fixed
rotation part, which the omission turned into about 1.5e-11 N of lateral imbalance against the 1e-11 N force target,
and step 279 stopped at the iteration limit (with the block, in an in-process counterfactual, one iteration).

Frictionless FP64 scenes pressed 0.2 mm into contact: the whole assembled tangent must equal the central difference
of the pool residual. A pair of FREE boxes is each the target of the other's samples, so a box's rotation block holds
both the target frame's turning and, as a source, its sample points' own turning. On a joint chain the joint first on
the root path turns the frame and the point a later joint moves (a slide after a hinge adds nothing; two hinges are
not symmetric), checked with a tet on a chain and with a chain pressing on a free box.
"""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.test_monolithic_contact_actor_pairs import native_batch, query
from newton.tests.test_monolithic_contact_capsule import _free
from newton.tests.test_monolithic_contact_components import batch_matrix
from newton.tests.unittest_utils import add_function_test, get_test_devices

HALF = 0.02
# Of the largest tangent entry: four times the antisymmetric part of the box pairs' difference quotient (5e-8), which
# no symmetric tangent goes below; a missing source term of the box pair is ten times this.
TOLERANCE = 2e-7


def _left_rotate(quat, w):
    angle = np.linalg.norm(w)
    dq = np.r_[w * (np.sin(angle / 2) / angle if angle else 0.5), np.cos(angle / 2)]
    a, b = dq[:3], quat[:3]
    return np.r_[dq[3] * b + quat[3] * a + np.cross(a, b), dq[3] * quat[3] - a @ b]


def _box(builder, body, cfg):
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)


def test_free_box_pair_tangent_matches_the_residual(test, device):
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    _free(builder, _box, (0.0, 0.0, 0.0), mass=0.01, label="lower")
    _free(builder, _box, (0.001, 0.0005, 2 * HALF - 2e-4), mass=0.01, label="upper")
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model, friction_velocity_scale=0.01, friction_coefficient=0.0, contact_stiffness=1e5, precision="fp64"
    )
    state = run.create_state(dt=1e-3)
    batch = native_batch(run)
    query(batch, run, state, start=True)
    query(batch, run, state)
    rows = np.concatenate([actor.dof_start + np.arange(6) for actor in run._rigid.actors])
    matrix = batch_matrix(batch, frame=True)[np.ix_(rows, rows)]
    residual = batch.pool.residual.result.numpy()[rows]
    test.assertGreater(np.abs(residual).max(), 1e-3)  # the pair is loaded (0.032 N normal force)
    history = state._monolithic_coupled
    com = history.rigid_com.numpy().astype(np.float64)
    quat = history.rigid_rotation.numpy().astype(np.float64)
    h = 1e-7
    derivative = np.zeros((12, 12))
    for column in range(12):
        body, axis = divmod(column, 6)
        values = []
        for sign in (1, -1):
            c, q = com.copy(), quat.copy()
            if axis < 3:
                c[body, axis] += sign * h
            else:
                q[body] = _left_rotate(quat[body], sign * h * np.eye(3)[axis - 3])
            history.rigid_com.assign(c)
            history.rigid_rotation.assign(q)
            query(batch, run, state)
            values.append(batch.pool.residual.result.numpy()[rows].copy())
        derivative[:, column] = (values[0] - values[1]) / (2 * h)
    history.rigid_com.assign(com)
    history.rigid_rotation.assign(quat)
    # The frame block itself is sizable: the lower box's turning moves the upper box's lateral rows by about the
    # load of the samples on it (half of the pair's 0.032 N).
    test.assertGreater(abs(derivative[6, 4]), 1e-3)
    # Frictionless free bodies: with the target frame's turning and the source point's own, every block (each box's
    # translation and rotation, on itself and across the pair) is the exact Hessian.
    np.testing.assert_allclose(matrix, derivative, rtol=0, atol=TOLERANCE * np.abs(derivative).max())


def _pool_derivative(run, state, batch, h):
    """Central difference of the pool residual along every scalar coordinate (articulation, particle and rigid)."""
    from newton.tests.test_monolithic_contact_actor_pairs import perturb, physical  # noqa: PLC0415

    start = physical(state)
    size = run._layout.scalar_dof_count
    derivative = np.zeros((size, size))
    for column in range(size):
        values = []
        for sign in (1, -1):
            perturb(run, state, start, sign * np.eye(size)[column], h)
            query(batch, run, state)
            values.append(batch.pool.residual.result.numpy().copy())
        derivative[:, column] = (values[0] - values[1]) / (2 * h)
    perturb(run, state, start, np.zeros(size), 0.0)
    query(batch, run, state)
    return derivative


def _scene_tangent(device, kind):
    from newton.tests.test_monolithic_solver_actor_contacts import (  # noqa: PLC0415
        contact_scene,
        contact_solver,
        contact_state,
    )

    run = contact_solver(contact_scene(device, kind), friction_coefficient=0.0)
    state = contact_state(run, kind)
    batch = native_batch(run)
    query(batch, run, state, start=True)
    query(batch, run, state)
    return run, state, batch


def test_tet_on_rigid_target_tangent_matches_the_residual(test, device):
    """R-T (frictionless): tet surface samples press on a free box. The particles turn no frame of their own, so the
    whole contact tangent, the box's rotation block included, is the exact Hessian of the pool energy."""
    run, state, batch = _scene_tangent(device, "R-T")
    matrix = batch_matrix(batch, frame=True)
    derivative = _pool_derivative(run, state, batch, 1e-7)
    rigid = run._rigid.actors[0]
    rotation = rigid.dof_start + 3 + np.arange(3)
    test.assertGreater(np.abs(derivative[:, rotation]).max(), 1e-3)
    np.testing.assert_allclose(matrix, derivative, rtol=0, atol=TOLERANCE * np.abs(derivative).max())


def test_hinged_target_tangent_matches_the_residual(test, device):
    """A free box pressed on a box hinged about y through its center (frictionless). The upper box's samples turn
    with the hinge through the joint's angular column, and the hinged box's samples on the upper box turn with the
    hinge as their source: the whole tangent is exact."""
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = builder.ShapeConfig(density=0.0, margin=0.0, has_particle_collision=False)
    hinged = builder.add_link(xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()), mass=0.01, label="hinged")
    builder.body_inertia[hinged] = wp.mat33(np.eye(3) * 1e-5)
    builder.body_inv_inertia[hinged] = wp.inverse(builder.body_inertia[hinged])
    builder.add_shape_box(hinged, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    builder.add_articulation([builder.add_joint_revolute(-1, hinged, axis=(0.0, 1.0, 0.0), limit_ke=0, limit_kd=0)])
    _free(builder, _box, (0.001, 0.0005, 2 * HALF - 2e-4), mass=0.01, label="upper")
    model = builder.finalize(device=device)
    run = SolverMonolithic(
        model, friction_velocity_scale=0.01, friction_coefficient=0.0, contact_stiffness=1e5, precision="fp64"
    )
    state = run.create_state(dt=1e-3)
    batch = native_batch(run)
    query(batch, run, state, start=True)
    query(batch, run, state)
    matrix = batch_matrix(batch, frame=True)
    derivative = _pool_derivative(run, state, batch, 1e-7)
    upper = run._rigid.actors[0].dof_start + np.arange(6)
    hinge = np.asarray(run._layout.indices("articulation"))
    test.assertEqual(len(hinge), 1)
    # The hinge turns the upper box's lateral rows by about the load of its samples.
    test.assertGreater(abs(derivative[upper[0], hinge[0]]), 1e-3)
    np.testing.assert_allclose(matrix, derivative, rtol=0, atol=TOLERANCE * np.abs(derivative).max())


def _chain_box(builder, second, z):
    """A box centered at height ``z`` on the second link of a chain: a hinge about y 5 cm aside and 3 cm above the box
    center, then ``second`` at the box center (a hinge about y or a slide along x)."""
    base = (-0.05, 0.0, z + 0.03)
    links = []
    for label, origin in (("link", base), ("chain box", (0.0, 0.0, z))):
        link = builder.add_link(xform=wp.transform(origin, wp.quat_identity()), mass=0.01, label=label)
        builder.body_inertia[link] = wp.mat33(np.eye(3) * 1e-5)
        builder.body_inv_inertia[link] = wp.inverse(builder.body_inertia[link])
        links.append(link)
    cfg = builder.ShapeConfig(density=0.0, margin=0.0, has_particle_collision=True)
    builder.add_shape_box(links[1], hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    hinge = builder.add_joint_revolute(
        -1, links[0], parent_xform=wp.transform(base, wp.quat_identity()), axis=(0.0, 1.0, 0.0), limit_ke=0, limit_kd=0
    )
    add = builder.add_joint_revolute if second == "hinge" else builder.add_joint_prismatic
    axis = (0.0, 1.0, 0.0) if second == "hinge" else (1.0, 0.0, 0.0)
    joint = add(
        links[0],
        links[1],
        parent_xform=wp.transform((0.05, 0.0, -0.03), wp.quat_identity()),
        axis=axis,
        limit_ke=0,
        limit_kd=0,
    )
    builder.add_articulation([hinge, joint])


def _chain_tangent(test, builder, device):
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    model = builder.finalize(device=device)
    tet = {}
    if model.tet_count:
        tet["tet_rest_density"] = wp.full(model.tet_count, 1000.0, dtype=float, device=device)
    run = SolverMonolithic(
        model, friction_velocity_scale=0.01, friction_coefficient=0.0, contact_stiffness=1e5, precision="fp64", **tet
    )
    state = run.create_state(dt=1e-3)
    batch = native_batch(run)
    query(batch, run, state, start=True)
    query(batch, run, state)
    matrix = batch_matrix(batch, frame=True)
    derivative = _pool_derivative(run, state, batch, 1e-7)
    chain = np.asarray(run._layout.indices("articulation"))
    test.assertEqual(len(chain), 2)
    # The hinge turns the chain box's frame by a sizable share of the load.
    test.assertGreater(np.abs(derivative[np.ix_(chain, chain)]).max(), 1e-3)
    np.testing.assert_allclose(matrix, derivative, rtol=0, atol=TOLERANCE * np.abs(derivative).max())


def test_tet_on_joint_chain_tangent_matches_the_residual(test, device):
    """A tet cube (a source only) pressed on the box of a hinge-hinge and a hinge-slide chain (frictionless)."""
    radius, edge = 0.002, 0.02
    vertices = np.array(list(itertools.product((-edge / 2, edge / 2), repeat=3)))
    tets = []
    for axes in itertools.permutations((4, 2, 1)):
        ids = [0, axes[0], axes[0] + axes[1], 7]
        if np.linalg.det((vertices[ids[1:]] - vertices[ids[0]]).T) < 0:
            ids[1], ids[2] = ids[2], ids[1]
        tets.extend(ids)
    for second in ("hinge", "slide"):
        with test.subTest(second=second):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            _chain_box(builder, second, 0.0)
            builder.add_soft_mesh(
                pos=(0.003, 0.002, HALF + radius - 2e-4 + edge / 2),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=(0.0, 0.0, 0.0),
                vertices=vertices.tolist(),
                indices=tets,
                density=1000.0,
                k_mu=1e4,
                k_lambda=1e4,
                k_damp=0.0,
                particle_radius=radius,
                tri_ke=0.0,
                tri_ka=0.0,
                tri_kd=0.0,
                tri_drag=0.0,
                tri_lift=0.0,
                edge_ke=0.0,
                edge_kd=0.0,
            )
            _chain_tangent(test, builder, device)


def test_joint_chain_on_free_box_tangent_matches_the_residual(test, device):
    """The box of a hinge-hinge and a hinge-slide chain pressed on a free box and the free box on it (frictionless):
    the chain is the source of its samples and the target of the free box's."""
    for second, above in itertools.product(("hinge", "slide"), (True, False)):
        with test.subTest(second=second, above=above):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            _chain_box(builder, second, 2 * HALF - 2e-4 if above else 0.0)
            _free(builder, _box, (0.001, 0.0005, 0.0 if above else 2 * HALF - 2e-4), mass=0.01, label="free")
            _chain_tangent(test, builder, device)


class TestMonolithicContactTargetRotationTangent(unittest.TestCase):
    pass


for _test in (
    test_free_box_pair_tangent_matches_the_residual,
    test_tet_on_rigid_target_tangent_matches_the_residual,
    test_hinged_target_tangent_matches_the_residual,
    test_tet_on_joint_chain_tangent_matches_the_residual,
    test_joint_chain_on_free_box_tangent_matches_the_residual,
):
    add_function_test(TestMonolithicContactTargetRotationTangent, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
