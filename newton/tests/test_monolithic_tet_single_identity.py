# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Structural identity of single-tet Monolithic scenes (P9e set X1).

Multi-tet support must leave every single-tet scene structurally identical to the trunk:
actor layout payload and identity, configuration and physics digests, layout groups,
problem blocks, convergence rows, producer order, triplet capacities, state schema,
tet contact sample sources and the pair diagnostic fields. ``EXPECTED`` was captured on
the reference checkout of trunk 026f3881 (``dev/monolithic/test/scratch/P9e/ref-026f3881``,
CPU, ``PYTHONPATH`` pointing to that checkout) by importing this file and calling
``capture()``; it equals the earlier 11fa4b1d capture. It is a structural identity
check, not a parameter regression: recapture only when the trunk itself legitimately
changes these values, and record why.

One value has changed since: the ``tet_cloth`` triplet capacity is 42 less (22326 before). The cloth's own
entries, 6 of inertia and 36 of its one face with two free vertices, are now constant matrix slots.

Each tet rests on the ground; the tree link and FREE body touch its top face. On the trunk,
``actor_contact_pairs`` lists no tet-ground pair in non-material mode and no tree-link pair;
the FREE body's tet pair is listed as kind ``R-T``, and in material mode (cloth, cable) the
tet-ground pair is listed as ``tet-shape``. ``tet_pair_loaded`` records that a listed tet pair
carries load.

The quick snapshot cases compare the ``history.actor_layout`` and ``history.layout_digest``
the trunk wrote into the six quick snapshots with the ``ActorTable`` rebuilt from the
quick scenes' Models. Those Models need CUDA (texture SDF build) and the retained assets;
without them the case is skipped with the reason, and a skip is not coverage.
"""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.actors import ActorTable
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.unittest_utils import add_function_test, get_test_devices

REFERENCE_SHA = "026f3881"
FIXTURES = ("tet", "tet_tree", "tet_free", "tet_cloth", "tet_cable")
PRECISIONS = ("fp64", "fp32")


def build_fixture(name, device, precision):
    """Small single-tet scenes: tet alone, with a fixed-base tree, a FREE rigid body, a cloth or a cable."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    shape = builder.ShapeConfig(density=0.0, margin=0.0)
    builder.add_shape_plane(width=0.0, length=0.0, cfg=shape)
    # Every tet rests on the ground; the tree link and the FREE body touch its top face (z = 0.01). On the trunk,
    # without materials (tet, tet_tree, tet_free) actor_contact_pairs does not list the tet-ground contact, nor
    # the tree link; the FREE body's tet pair is listed with kind "R-T" and loaded. In material mode
    # (tet_cloth, tet_cable) the tet-ground pair is listed as "tet-shape" and loaded. EXPECTED pins all of this.
    if name == "tet_tree":
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0.01, 0.005, 0.015), wp.quat_identity()),
            mass=1.0,
            inertia=wp.diag(wp.vec3(0.01)),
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
    if name == "tet_free":
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.01, 0.005, 0.015), wp.quat_identity()),
            mass=1e-3,
            inertia=wp.diag(wp.vec3(1e-8)),
        )
        builder.add_shape_box(body, hx=0.005, hy=0.005, hz=0.005, cfg=shape)
    cloths, cables = [], []
    if name == "tet_cloth":
        first, face = builder.particle_count, builder.tri_count
        for position, mass in zip(
            ((0.0, 0.3, 0.1), (0.05, 0.3, 0.1), (0.0, 0.35, 0.1)), (0.0, 1e-3, 1e-3), strict=True
        ):
            builder.add_particle(wp.vec3(*position), wp.vec3(0.0), mass)
        builder.add_triangle(first, first + 1, first + 2, tri_ke=2, tri_ka=3, tri_kd=0, tri_drag=0, tri_lift=0)
        cloths.append(
            SolverMonolithic.ClothInput(
                triangle_ids=(face,), bending=(1e-4, 2e-4), thickness=0.001, surface_density=2.4
            )
        )
    if name == "tet_cable":
        ids = tuple(
            builder.add_particle(wp.vec3(0.0, -0.3 - 0.02 * k, 0.1), wp.vec3(0.0), mass)
            for k, mass in enumerate((0.0, 1e-3, 5e-4))
        )
        cables.append(
            SolverMonolithic.CableInput(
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
        )
    builder.add_soft_grid(
        pos=wp.vec3(0.0, 0.0, 0.0),  # resting on the ground: tet-shape pairs carry load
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
    return SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        mass_mode="lumped",
        cloth_inputs=cloths,
        cable_inputs=cables,
        precision=SolverMonolithic.Precision(precision),
        pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
    )


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def structural_identity(solver):
    """The structural values that must not change for a single-tet scene; one step supplies the pair fields."""
    actors, layout = solver._actors, solver._layout
    sources = solver._contact._batch.all_samples.sources.numpy()
    metadata = solver._states.layout_metadata
    state = solver.create_state(dt=1e-3)
    control = solver.create_control()
    solver.step(state, state, control, dt=1e-3)
    pairs = solver.last_stats.variational.get("actor_contact_pairs") or []
    return {
        "layout_payload_sha256": _sha(actors.layout_payload()),
        "layout_identity": actors.identity,
        "layout_version": int(metadata["layout_version"][0]),
        "actor_kinds": [actor.kind for actor in actors.actors],
        "config_digest": solver._kinematics.digest.hex(),
        "physics_digest": solver._tet.physics.identity,
        "layout_groups": [list(group) for group in layout.groups],
        "problem_blocks": [name for name, _ in solver._problem.blocks],
        "criterion_rows": list(solver._criterion.rows.names),
        "producers": [producer.name for producer in solver._producers],
        "global_triplet_capacity": int(solver._linear.capacities.global_scalar_triplet_count),
        "internal_triplet_capacity": int(solver._linear.capacities.internal_mat33_triplet_count),
        "schema_version": int(solver._states.version),
        "schema_fields": sorted(solver._states.schema),
        "negative_sample_sources": sorted({int(s) for s in sources[sources < 0]}),
        "tet_sample_count": int(np.count_nonzero(sources == -1)),
        "pair_fields": sorted({key for pair in pairs for key in pair}),
        "pair_keys": sorted([int(p["source"]), int(p["target"]), str(p["kind"])] for p in pairs),
        # Tet-shape pairs (source -1; kind "R-T" without materials, "tet-shape" with them) carry load.
        "tet_pair_loaded": any(np.any(np.asarray(p["world_wrench"]) != 0) for p in pairs if p["source"] == -1),
        "publication": solver.last_stats.variational["publication_status"],
    }


def capture(device="cpu"):
    """Reference capture entry point (run on the reference checkout)."""
    return {
        f"{name}/{precision}": structural_identity(build_fixture(name, device, precision))
        for name in FIXTURES
        for precision in PRECISIONS
    }


# Captured on trunk 026f3881 (P9d merged; reference checkout dev/monolithic/test/scratch/P9e/ref-026f3881, CPU,
# 2026-11-22, sync checkpoint S). Every value equals the 11fa4b1d capture: the P9d additions (floating-root
# schema +100 and digest field, self-collision identity) are gated on features these fixtures do not use.
# Material-mode scenes also carry cloth (-2) or cable (-3) sample sources.
EXPECTED = {
    "tet/fp32": {
        "actor_kinds": ["tet"],
        "config_digest": "6a5d16d92881c3928b72061016e3f16b9ba47879a538b8fa0c81e836150d9937",
        "criterion_rows": ["x"],
        "global_triplet_capacity": 20988,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 36], ["tet", 0, 36]],
        "layout_identity": "95aeabf4e95d217d49c36917a38be37f87d703a931cec41de7c92848188198df",
        "layout_payload_sha256": "95aeabf4e95d217d49c36917a38be37f87d703a931cec41de7c92848188198df",
        "layout_version": 1,
        "negative_sample_sources": [-1],
        "pair_fields": [],
        "pair_keys": [],
        "physics_digest": "fd55ed1c3794d4d97759ddb1f68837a9dd8d1efa16d20d688a83e294d7375185",
        "problem_blocks": ["global", "x"],
        "producers": ["tet", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "config_digest",
            "contact_body_force",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 4,
        "tet_pair_loaded": False,
        "tet_sample_count": 60,
    },
    "tet/fp64": {
        "actor_kinds": ["tet"],
        "config_digest": "37b9cdde7a7e04ef653f77c963387907fa16c91fa4d407195590295cf1e102f1",
        "criterion_rows": ["x"],
        "global_triplet_capacity": 20988,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 36], ["tet", 0, 36]],
        "layout_identity": "95aeabf4e95d217d49c36917a38be37f87d703a931cec41de7c92848188198df",
        "layout_payload_sha256": "95aeabf4e95d217d49c36917a38be37f87d703a931cec41de7c92848188198df",
        "layout_version": 1,
        "negative_sample_sources": [-1],
        "pair_fields": [],
        "pair_keys": [],
        "physics_digest": "fd55ed1c3794d4d97759ddb1f68837a9dd8d1efa16d20d688a83e294d7375185",
        "problem_blocks": ["global", "x"],
        "producers": ["tet", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "config_digest",
            "contact_body_force",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 4,
        "tet_pair_loaded": False,
        "tet_sample_count": 60,
    },
    "tet_cable/fp32": {
        "actor_kinds": ["tet", "cable"],
        "config_digest": "4ebfe768d6e33493127816e2b73690fe190ac57309a48ca00d61a6653ae93ec3",
        "criterion_rows": ["x", "cable_0_x", "cable_0_theta"],
        "global_triplet_capacity": 113154,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 43], ["tet", 0, 36], ["cable_0_x", 36, 6], ["cable_0_theta", 42, 1]],
        "layout_identity": "ce93f28b58175507349eadf5869414372f25a1e600ded55e187e663b26bc793e",
        "layout_payload_sha256": "ce93f28b58175507349eadf5869414372f25a1e600ded55e187e663b26bc793e",
        "layout_version": 2,
        "negative_sample_sources": [-3, -1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[-3, 0, "cable-shape"], [-1, 0, "tet-shape"]],
        "physics_digest": "bafa25f2976fad960dbc62fa6ccb29fdacc3fea7cadccf224648d1b76ac9345b",
        "problem_blocks": ["global", "x", "cable_0_x", "cable_0_theta"],
        "producers": ["tet", "cable_0", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "cable_bound_ref_director",
            "cable_bound_ref_twist",
            "cable_bound_theta",
            "cable_ref_director",
            "cable_ref_twist",
            "cable_theta",
            "config_digest",
            "contact_body_force",
            "contact_cable_torque",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 6,
        "tet_pair_loaded": True,
        "tet_sample_count": 60,
    },
    "tet_cable/fp64": {
        "actor_kinds": ["tet", "cable"],
        "config_digest": "a2437f095cef96208bc9037a3ed09d98c444895874dff7fae3ed7843c3d64e18",
        "criterion_rows": ["x", "cable_0_x", "cable_0_theta"],
        "global_triplet_capacity": 113154,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 43], ["tet", 0, 36], ["cable_0_x", 36, 6], ["cable_0_theta", 42, 1]],
        "layout_identity": "ce93f28b58175507349eadf5869414372f25a1e600ded55e187e663b26bc793e",
        "layout_payload_sha256": "ce93f28b58175507349eadf5869414372f25a1e600ded55e187e663b26bc793e",
        "layout_version": 2,
        "negative_sample_sources": [-3, -1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[-3, 0, "cable-shape"], [-1, 0, "tet-shape"]],
        "physics_digest": "bafa25f2976fad960dbc62fa6ccb29fdacc3fea7cadccf224648d1b76ac9345b",
        "problem_blocks": ["global", "x", "cable_0_x", "cable_0_theta"],
        "producers": ["tet", "cable_0", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "cable_bound_ref_director",
            "cable_bound_ref_twist",
            "cable_bound_theta",
            "cable_ref_director",
            "cable_ref_twist",
            "cable_theta",
            "config_digest",
            "contact_body_force",
            "contact_cable_torque",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 6,
        "tet_pair_loaded": True,
        "tet_sample_count": 60,
    },
    "tet_cloth/fp32": {
        "actor_kinds": ["tet", "cloth"],
        "config_digest": "4f1374145957f9b3bdc2204174215a714753272a6e3f48fab48b483dfb501a36",
        "criterion_rows": ["x", "cloth_0_x"],
        "global_triplet_capacity": 22284,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 42], ["tet", 0, 36], ["cloth_0_x", 36, 6]],
        "layout_identity": "f80d00380270672df54e6ff0be9ac432550e66800260fc528d6767637edd8fbc",
        "layout_payload_sha256": "f80d00380270672df54e6ff0be9ac432550e66800260fc528d6767637edd8fbc",
        "layout_version": 2,
        "negative_sample_sources": [-2, -1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[-2, 0, "cloth-shape"], [-1, 0, "tet-shape"]],
        "physics_digest": "88fa6667471a3f1091a737715b8d0fb48a02898132f52144ec705550a754f11d",
        "problem_blocks": ["global", "x", "cloth_0_x"],
        "producers": ["tet", "cloth_0", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "cable_bound_ref_director",
            "cable_bound_ref_twist",
            "cable_bound_theta",
            "cable_ref_director",
            "cable_ref_twist",
            "cable_theta",
            "config_digest",
            "contact_body_force",
            "contact_cable_torque",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 6,
        "tet_pair_loaded": True,
        "tet_sample_count": 60,
    },
    "tet_cloth/fp64": {
        "actor_kinds": ["tet", "cloth"],
        "config_digest": "4a55f641d968cd0d66bbbd01f6306abb466a345664cf11ca0c60509264233a45",
        "criterion_rows": ["x", "cloth_0_x"],
        "global_triplet_capacity": 22284,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 42], ["tet", 0, 36], ["cloth_0_x", 36, 6]],
        "layout_identity": "f80d00380270672df54e6ff0be9ac432550e66800260fc528d6767637edd8fbc",
        "layout_payload_sha256": "f80d00380270672df54e6ff0be9ac432550e66800260fc528d6767637edd8fbc",
        "layout_version": 2,
        "negative_sample_sources": [-2, -1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[-2, 0, "cloth-shape"], [-1, 0, "tet-shape"]],
        "physics_digest": "88fa6667471a3f1091a737715b8d0fb48a02898132f52144ec705550a754f11d",
        "problem_blocks": ["global", "x", "cloth_0_x"],
        "producers": ["tet", "cloth_0", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "cable_bound_ref_director",
            "cable_bound_ref_twist",
            "cable_bound_theta",
            "cable_ref_director",
            "cable_ref_twist",
            "cable_theta",
            "config_digest",
            "contact_body_force",
            "contact_cable_torque",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 6,
        "tet_pair_loaded": True,
        "tet_sample_count": 60,
    },
    "tet_free/fp32": {
        "actor_kinds": ["rigid", "tet"],
        "config_digest": "2d17fb2805761bf1762aec78f6a69f9ccb2c5b5602aa6f96192310dde1f29c00",
        "criterion_rows": ["rigid_0_t", "rigid_0_r", "x"],
        "global_triplet_capacity": 100944,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 42], ["rigid_0_t", 0, 3], ["rigid_0_r", 3, 3], ["tet", 6, 36]],
        "layout_identity": "b720083aeef9bede6868abde24431945229f7110f01d5165254d20a3a50ba21c",
        "layout_payload_sha256": "b720083aeef9bede6868abde24431945229f7110f01d5165254d20a3a50ba21c",
        "layout_version": 1,
        "negative_sample_sources": [-1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[-1, 1, "R-T"], [0, 1, "rigid-static"]],
        "physics_digest": "fd55ed1c3794d4d97759ddb1f68837a9dd8d1efa16d20d688a83e294d7375185",
        "problem_blocks": ["global", "rigid_0_t", "rigid_0_r", "x"],
        "producers": ["rigid", "tet", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "config_digest",
            "contact_body_force",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 4,
        "tet_pair_loaded": True,
        "tet_sample_count": 120,
    },
    "tet_free/fp64": {
        "actor_kinds": ["rigid", "tet"],
        "config_digest": "a2657203be57c9f1c5e795e4da960a10ad84754300c23b6d8e9471e6695f395c",
        "criterion_rows": ["rigid_0_t", "rigid_0_r", "x"],
        "global_triplet_capacity": 100944,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 42], ["rigid_0_t", 0, 3], ["rigid_0_r", 3, 3], ["tet", 6, 36]],
        "layout_identity": "b720083aeef9bede6868abde24431945229f7110f01d5165254d20a3a50ba21c",
        "layout_payload_sha256": "b720083aeef9bede6868abde24431945229f7110f01d5165254d20a3a50ba21c",
        "layout_version": 1,
        "negative_sample_sources": [-1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[-1, 1, "R-T"], [0, 1, "rigid-static"]],
        "physics_digest": "fd55ed1c3794d4d97759ddb1f68837a9dd8d1efa16d20d688a83e294d7375185",
        "problem_blocks": ["global", "rigid_0_t", "rigid_0_r", "x"],
        "producers": ["rigid", "tet", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "config_digest",
            "contact_body_force",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 4,
        "tet_pair_loaded": True,
        "tet_sample_count": 120,
    },
    "tet_tree/fp32": {
        "actor_kinds": ["articulation", "tet"],
        "config_digest": "f02d567f0c12e1068a215a062168f3d3742264fe4129a72b8ac499a26a8d2fa1",
        "criterion_rows": ["q_force", "x"],
        "global_triplet_capacity": 48589,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 37], ["articulation", 0, 1], ["tet", 1, 36]],
        "layout_identity": "0e661a3e67b6198013d4cee7d04463a57a0216738dd9b72cdfb1c84afb0e5049",
        "layout_payload_sha256": "0e661a3e67b6198013d4cee7d04463a57a0216738dd9b72cdfb1c84afb0e5049",
        "layout_version": 1,
        "negative_sample_sources": [-1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[0, 1, "A-static"]],
        "physics_digest": "fd55ed1c3794d4d97759ddb1f68837a9dd8d1efa16d20d688a83e294d7375185",
        "problem_blocks": ["global", "q", "x"],
        "producers": ["articulation", "tet", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "config_digest",
            "contact_body_force",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 4,
        "tet_pair_loaded": False,
        "tet_sample_count": 120,
    },
    "tet_tree/fp64": {
        "actor_kinds": ["articulation", "tet"],
        "config_digest": "cf56297649b8bd562888db07ef472ae8e554caf3c0b0bc2535801b5fec8a8cd5",
        "criterion_rows": ["q_force", "x"],
        "global_triplet_capacity": 48589,
        "internal_triplet_capacity": 172,
        "layout_groups": [["global", 0, 37], ["articulation", 0, 1], ["tet", 1, 36]],
        "layout_identity": "0e661a3e67b6198013d4cee7d04463a57a0216738dd9b72cdfb1c84afb0e5049",
        "layout_payload_sha256": "0e661a3e67b6198013d4cee7d04463a57a0216738dd9b72cdfb1c84afb0e5049",
        "layout_version": 1,
        "negative_sample_sources": [-1],
        "pair_fields": ["bounds", "force_generation", "kind", "source", "target", "world_wrench"],
        "pair_keys": [[0, 1, "A-static"]],
        "physics_digest": "fd55ed1c3794d4d97759ddb1f68837a9dd8d1efa16d20d688a83e294d7375185",
        "problem_blocks": ["global", "q", "x"],
        "producers": ["articulation", "tet", "contact"],
        "publication": "CONVERGED",
        "schema_fields": [
            "actor_layout",
            "bound_q",
            "bound_qd",
            "bound_v",
            "bound_x",
            "config_digest",
            "contact_body_force",
            "contact_joint_force",
            "contact_particle_force",
            "force_generation",
            "force_valid",
            "joint_omega",
            "joint_v",
            "joint_vsym",
            "last_dt",
            "layout_digest",
            "layout_version",
            "link_omega",
            "link_v_com",
            "link_vsym",
            "precision",
            "rigid_bound_com",
            "rigid_bound_rotation",
            "rigid_com",
            "rigid_omega",
            "rigid_rotation",
            "rigid_v_com",
            "rigid_vsym",
            "schema_version",
            "valid",
        ],
        "schema_version": 4,
        "tet_pair_loaded": False,
        "tet_sample_count": 120,
    },
}


def _test_structural_identity(test, device):
    if EXPECTED is None:
        test.fail("EXPECTED reference values are missing")
    for name in FIXTURES:
        for precision in PRECISIONS:
            key = f"{name}/{precision}"
            with test.subTest(fixture=key):
                actual = structural_identity(build_fixture(name, device, precision))
                expected = EXPECTED[key]
                test.assertEqual(sorted(actual), sorted(expected))
                for field, value in expected.items():
                    test.assertEqual(actual[field], value, msg=f"{key}: {field}")
                # Tet contact samples keep source -1 (PRD section 4).
                test.assertIn(-1, actual["negative_sample_sources"])


def _test_quick_snapshot_layouts(test, device):
    """The actor layout the trunk wrote into each quick snapshot equals the rebuilt scene's ActorTable."""
    try:
        from scripts.monolithic_reference.retained_assets import ASSET_ROOT, INPUTS  # noqa: PLC0415
    except ImportError as error:
        test.skipTest(f"scripts.monolithic_reference is not importable: {error}")
    root = Path(__file__).resolve().parents[2]
    cases = json.loads((root / "scripts/monolithic_reference/fixtures/quick_cases_v1.json").read_text())["cases"]
    missing = [c["snapshot"]["path"] for c in cases if not (ASSET_ROOT / "data" / c["snapshot"]["path"]).is_file()]
    if missing or not (INPUTS / "frozen-inputs-rebuilt.json").is_file():
        test.skipTest(f"retained quick snapshot assets are missing: {missing or 'inputs'}")
    if not wp.get_device(device).is_cuda:
        test.skipTest("the quick scene Models need CUDA (texture SDF build of the Franka/Sharpa meshes)")
    tables = {}
    with wp.ScopedDevice(device):
        from newton.examples.softbody.monolithic_franka import build_model  # noqa: PLC0415
        from newton.examples.softbody.monolithic_sharpa_recorded import build_recorded  # noqa: PLC0415

        # The snapshots were recorded with the historical two-drive fingers.
        tables["franka"] = ActorTable.from_model(
            build_model(INPUTS / "franka/sdf-cache", device=device, frozen_independent_fingers=True)[0]
        )
        payload = json.loads((INPUTS / "sharpa/recorded-control.json").read_text())
        tables["sharpa"] = ActorTable.from_model(build_recorded(payload)[0])
    for case in cases:
        with test.subTest(case=case["id"]):
            with np.load(ASSET_ROOT / "data" / case["snapshot"]["path"], allow_pickle=False) as data:
                layout = data["history.actor_layout"].tobytes()
                digest = data["history.layout_digest"].tobytes().hex()
            table = tables[case["scene"]]
            test.assertEqual(layout, table.layout_payload())
            test.assertEqual(digest, table.identity)


class TestMonolithicTetSingleIdentity(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(
    TestMonolithicTetSingleIdentity, "test_structural_identity", _test_structural_identity, devices=devices
)
add_function_test(
    TestMonolithicTetSingleIdentity, "test_quick_snapshot_layouts", _test_quick_snapshot_layouts, devices=devices
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
