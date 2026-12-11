# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep complete-system residual checks independent of spatial convergence."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from newton.examples.softbody.monolithic_recording import serial
from newton.tests.test_monolithic_contact_materials import scene as material_scene
from newton.tests.test_monolithic_solver_actor_contacts import contact_scene, contact_state, frame
from newton.tests.test_monolithic_solver_contact_pool import pooled_solver
from newton.tests.test_monolithic_solver_contact_spatial import spatial_solver
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, snapshot
from newton.tests.test_monolithic_solver_rigid import assert_physical
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import run_actor_coupling as coupling
from scripts.monolithic_reference.actor_recording import check_actor, compare_actor
from scripts.monolithic_reference.contact_audit import compare_actor_contact_recordings
from scripts.monolithic_reference.contact_system_audit import ContactSystemAudit
from scripts.monolithic_reference.robot_contact_acceptance import FrozenRobotFactory


def test_cloth_robot_recording(test, device):
    """Include shell inertia/internal forces in complete residuals and report shell-ground loads."""
    for precision in ("fp64", "fp32"):
        model, _, _, cloth, _ = material_scene(device=device)
        factory = FrozenRobotFactory("franka-cube", dataflow="default", precision=precision)
        run = factory(
            model,
            cloth_inputs=cloth,
            mass_mode="lumped",
            precision=precision,
            contact_stiffness=1000,
            normal_smoothing=1e-5,
            friction_velocity_scale=0.01,
            pcg_mode="production",
            newton_max_iterations=2,
            linear_max_iterations=40,
            use_cuda_graph=device.is_cuda,
            publish_policy="current_iterate",
        )
        state = run.create_state(dt=0.001)
        run.step(state, state, run.create_control(), dt=0.001)
        test.assertFalse(run.last_stats.rolled_back)
        before = state.particle_q.numpy().copy()
        raw = run._cloths[0].raw.numpy().copy()
        measured = factory.measure(run, state)
        test.assertGreater(measured["ground_force"][2], 0)
        np.testing.assert_allclose(
            measured["ground_force"], run.get_contact_forces(state).particle_force.sum(axis=0), rtol=2e-6, atol=1e-9
        )
        np.testing.assert_array_equal(state.particle_q.numpy(), before)
        np.testing.assert_array_equal(run._cloths[0].raw.numpy(), raw)
        test.assertTrue(any(name.startswith("cloth") for name in measured["full_system"]["blocks"]))


def test_full_system_residual(test, device):
    """Check every active block and preserve production state, diagnostics and candidate generation."""
    for mode, graph in [("diagnostic", False), ("production", device.is_cuda)]:
        options = {"mode": mode, "graph": graph, "permuted": True}
        run = spatial_solver(contact_scene(device), **options)
        full = pooled_solver(contact_scene(device), **options)
        # The native full stream does not consume the auditor's admission budget.
        audit_run = pooled_solver(contact_scene(device), contact_factor_capacity=0, **options)
        audit = ContactSystemAudit(run, audit_run)
        states = [contact_state(owner, "chain") for owner in (run, full)]
        for _ in range(2):
            for owner, state in zip((run, full), states, strict=True):
                owner.step(state, state, owner.model.control(), dt=0.001)
                test.assertTrue(owner.last_stats.converged, owner.last_stats)
            before = snapshot(states[0])
            metrics, variational = serial(run._metrics), serial(run._variational)
            candidates = run._contact._spatial.identities.numpy().copy()
            count = run._contact._spatial.count.numpy().copy()
            generation = run._contact.candidate_generation
            result = audit.evaluate()
            test.assertEqual(result["status"], "PASS_FULL_RESIDUAL", result)
            test.assertEqual(len(result["blocks"]), 7)
            np.testing.assert_allclose(audit.residual.numpy(), full._complete_r.numpy(), rtol=1e-5, atol=1e-8)
            assert_physical(test, frame(full, states[1]), frame(run, states[0]))
            assert_snapshot(test, states[0], before)
            test.assertEqual(serial(run._metrics), metrics)
            test.assertEqual(serial(run._variational), variational)
            np.testing.assert_array_equal(run._contact._spatial.identities.numpy(), candidates)
            np.testing.assert_array_equal(run._contact._spatial.count.numpy(), count)
            test.assertEqual(run._contact.candidate_generation, generation)


def test_full_system_precision(test, device):
    """Audit an FP32 run against an FP32 complete objective; mixed precisions are not comparable."""
    options = {"mode": "production", "graph": device.is_cuda, "precision": "fp32"}
    run = spatial_solver(contact_scene(device), **options)
    audit = ContactSystemAudit(run, pooled_solver(contact_scene(device), contact_factor_capacity=0, **options))
    state = contact_state(run, "chain")
    for _ in range(2):
        run.step(state, state, run.model.control(), dt=0.001)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        result = audit.evaluate()
        test.assertEqual(result["status"], "PASS_FULL_RESIDUAL", result)
        test.assertEqual(len(result["blocks"]), 7)
        # Every contributing sample is a candidate, so the complete and clipped contact
        # residuals differ only by FP32 summation order when both use the exact increments.
        scale = np.linalg.norm(run._contact.residual.numpy().astype(float))
        test.assertLess(result["residual_difference_l2"], 1e-5 * scale)
    mixed = pooled_solver(contact_scene(device), contact_factor_capacity=0, mode="production", graph=device.is_cuda)
    with test.assertRaisesRegex(ValueError, "one precision"):
        ContactSystemAudit(run, mixed)


def test_full_system_detects_miss(test, device):
    """Reject clipped convergence when a deliberately omitted contact violates the full residual gate."""
    options = {"mode": "production", "graph": device.is_cuda}
    run = spatial_solver(contact_scene(device), **options)
    audit = ContactSystemAudit(run, pooled_solver(contact_scene(device), contact_factor_capacity=0, **options))
    state = contact_state(run, "chain")
    refresh = run._contact.refresh

    def omit(*args, **kwargs):
        refresh(*args, **kwargs)
        run._contact._spatial.count.zero_()

    with patch.object(run._contact, "refresh", omit):
        run.step(state, state, run.model.control(), dt=0.001)
    test.assertTrue(run.last_stats.converged, run.last_stats)
    result = audit.evaluate()
    test.assertEqual(result["candidate_count"], 0)
    test.assertEqual(result["status"], "FAIL_FULL_RESIDUAL", result)
    test.assertGreater(result["residual_difference_l2"], 0)
    test.assertTrue(all(b["clipped_pass"] for b in result["blocks"].values()))
    with patch.object(run._contact, "_tainted", True):
        with test.assertRaisesRegex(ValueError, "untainted"):
            audit.evaluate()


def test_actor_system_report(test, device):
    """Bind complete-system reports to a short actor recording without changing its trajectory schema."""
    options = {"mode": "production", "graph": device.is_cuda}
    run = coupling.make_solver(
        coupling.build_model(device=device),
        contact_dataflow="spatial",
        spatial={"candidate_capacity": 4096},
        **options,
    )
    complete = coupling.make_solver(
        coupling.build_model(device=device), contact_dataflow="pooled", contact_factor_capacity=0, **options
    )
    audit = ContactSystemAudit(run, complete)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "recording"
        result = coupling.record_run(
            run, run.create_state(dt=0.001), path, end_step=3, checkpoint_step=2, system_audit=audit
        )
        test.assertEqual(result["status"], "PASS_PREFIX", result)
        report = result["full_system"]
        test.assertEqual(report["checked_steps"], 3)
        test.assertEqual(report["sha256"], coupling.sha(path / report["file"]))
        rows = [json.loads(line) for line in (path / report["file"]).read_text().splitlines()]
        test.assertEqual([row["step"] for row in rows], [1, 2, 3])
        test.assertTrue(all(row["status"] == "PASS_FULL_RESIDUAL" for row in rows))
        check_actor(path, expected_run=run, require_complete=False)
        restored = coupling.make_solver(
            coupling.build_model(device=device),
            contact_dataflow="spatial",
            spatial={"candidate_capacity": 4096},
            **options,
        )
        target = restored.create_state(dt=0.001)
        coupling.restore_midpoint(restored, target, path / "midpoint.npz", 2)
        complete = coupling.make_solver(
            coupling.build_model(device=device), contact_dataflow="pooled", contact_factor_capacity=0, **options
        )
        resumed_path = Path(folder) / "resumed"
        resumed = coupling.record_run(
            restored,
            target,
            resumed_path,
            start_step=2,
            end_step=3,
            system_audit=ContactSystemAudit(restored, complete),
        )
        test.assertEqual(resumed["status"], "PASS_PREFIX", resumed)
        test.assertEqual(resumed["full_system"]["checked_steps"], 1)
        test.assertEqual(
            compare_actor(path, resumed_path, reference_run=run, actual_run=restored, require_complete=False)["status"],
            "PASS_FROZEN_ENVELOPE",
        )
        bad = json.loads((path / "summary.json").read_text())
        bad["full_system"]["sha256"] = "00" * 32
        (path / "summary.json").write_text(json.dumps(bad))
        with test.assertRaisesRegex(ValueError, "report identity"):
            check_actor(path, expected_run=run, require_complete=False)
        (path / "summary.json").write_text(json.dumps(result))
        damaged = [dict(row) for row in rows]
        damaged[0] = {
            **rows[0],
            "blocks": {
                **rows[0]["blocks"],
                "global": {**rows[0]["blocks"]["global"], "full_ratio": 2.0},
            },
        }
        (path / report["file"]).write_text("".join(json.dumps(row) + "\n" for row in damaged))
        result["full_system"]["sha256"] = coupling.sha(path / report["file"])
        (path / "summary.json").write_text(json.dumps(result))
        with test.assertRaisesRegex(ValueError, "physical gate"):
            check_actor(path, expected_run=run, require_complete=False)


def test_actor_contact_trajectories(test, device):
    """Compare independent B2/B3 histories and reject source or physical input substitutions."""
    options = {"mode": "production", "graph": device.is_cuda}
    full = coupling.make_solver(coupling.build_model(device=device), contact_dataflow="pooled", **options)
    spatial = coupling.make_solver(
        coupling.build_model(device=device),
        contact_dataflow="spatial",
        spatial={"candidate_capacity": 4096},
        **options,
    )
    audit_run = coupling.make_solver(
        coupling.build_model(device=device), contact_dataflow="pooled", contact_factor_capacity=0, **options
    )
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory) / name for name in ("complete", "spatial")]
        for run, path in zip((full, spatial), paths, strict=True):
            summary = coupling.record_run(
                run,
                run.create_state(dt=0.001),
                path,
                end_step=3,
                system_audit=ContactSystemAudit(run, audit_run) if run._contact_spatial else None,
            )
            test.assertEqual(summary["status"], "PASS_PREFIX", summary)
        with test.assertRaises(ValueError):
            compare_actor(*paths, reference_run=full, actual_run=spatial, require_complete=False)
        options = {"reference_run": full, "actual_run": spatial, "require_complete": False}
        result = compare_actor_contact_recordings(*paths, **options)
        test.assertEqual(result["status"], "PASS_FROZEN_ENVELOPE")
        test.assertEqual(result["frames"], 4)
        source = paths[1] / "source-hashes.json"
        hashes = json.loads(source.read_text())
        source.write_text(json.dumps({**hashes, "changed": "00" * 32}))
        with test.assertRaisesRegex(ValueError, "Mixed source"):
            compare_actor_contact_recordings(*paths, **options)
        source.write_text(json.dumps(hashes))
        altered = {**hashes, "scripts/monolithic_reference/run_actor_coupling.py": "00" * 32}
        for path in paths:
            (path / "source-hashes.json").write_text(json.dumps(altered))
        with test.assertRaisesRegex(ValueError, "current source"):
            compare_actor_contact_recordings(*paths, **options)
        for path in paths:
            (path / "source-hashes.json").write_text(json.dumps(hashes))
        with patch.object(spatial, "linear_tolerance", full.linear_tolerance * 2):
            with test.assertRaises(ValueError):
                compare_actor_contact_recordings(*paths, **options)


def test_full_system_several_tets(test, device):
    """The complete-system audit reads the whole tet row range: two tets on the ground pass per tet block."""
    from newton.tests.test_monolithic_tet_multibody import make_solver, tet_builder  # noqa: PLC0415
    from scripts.monolithic_reference.contact_routes import pooled_audit_route  # noqa: PLC0415

    options = {
        "contact_stiffness": 1e7,
        "friction_coefficient": 0.5,
        "normal_smoothing": 1e-4,
        "pcg_mode": "production",
        "use_cuda_graph": device.is_cuda,
    }

    def build():
        return tet_builder(ground=True)[0].finalize(device=device)

    run = make_solver(build(), contact_candidate_capacity=4096, **options)
    with pooled_audit_route():
        complete = make_solver(build(), contact_factor_capacity=0, **options)
    audit = ContactSystemAudit(run, complete)
    state = run.create_state(dt=0.001)
    for _ in range(2):
        run.step(state, state, run.create_control(), dt=0.001)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        result = audit.evaluate()
        test.assertEqual(result["status"], "PASS_FULL_RESIDUAL", result)
        test.assertEqual(list(result["blocks"]), ["global", "tet_0_x", "tet_1_x"])


def _mimic_slider_in_contact(device):
    """A leader slider pushes a follower box (mimic, ratio 1) onto the ground: contact acts on the follower."""
    import warp as wp  # noqa: PLC0415

    import newton  # noqa: PLC0415

    builder = newton.ModelBuilder()
    root = builder.add_link(mass=1.0, inertia=wp.diag(wp.vec3(0.01)))
    joints = [builder.add_joint_fixed(-1, root, parent_xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))]
    links = []
    for offset in (-0.03, 0.03):
        link = builder.add_link(mass=0.1, inertia=wp.diag(wp.vec3(1e-4)))
        joints.append(
            builder.add_joint_prismatic(
                root,
                link,
                axis="z",
                parent_xform=wp.transform((offset, 0.0, 0.0), wp.quat_identity()),
                limit_ke=0,
                limit_kd=0,
            )
        )
        links.append(link)
    builder.add_shape_box(links[1], hx=0.01, hy=0.01, hz=0.01)
    builder.add_articulation(joints)
    leader, follower = joints[1:]
    builder.add_constraint_mimic(follower, leader)
    builder.joint_q[:] = [-0.0402, -0.0402]  # box bottom 0.2 mm below the ground
    builder.add_ground_plane()
    return builder.finalize(device=device)


def test_full_system_mimic(test, device):
    """With a mimic transmission the audited complete residual is the reduced one the solver solves."""
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415
    from scripts.monolithic_reference.contact_routes import pooled_audit_route  # noqa: PLC0415

    options = {"friction_velocity_scale": 0.01, "contact_stiffness": 1e5}
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            run = SolverMonolithic(
                _mimic_slider_in_contact(device), precision=precision, contact_candidate_capacity=4096, **options
            )
            with pooled_audit_route():
                complete = SolverMonolithic(
                    _mimic_slider_in_contact(device), precision=precision, contact_factor_capacity=0, **options
                )
            test.assertIsNotNone(run._mimic)
            audit = ContactSystemAudit(run, complete)
            state = run.create_state(dt=0.001)
            loaded = False
            for _ in range(3):
                run.step(state, state, run.model.control(), dt=0.001)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                result = audit.evaluate()
                test.assertEqual(result["status"], "PASS_FULL_RESIDUAL", result)
                loaded = loaded or float(np.max(np.abs(run._contact.residual.numpy()))) > 0
            test.assertTrue(loaded, "the follower box never touched the ground")


def _connected_sliders_in_contact(device):
    """Two vertical sliders in separate trees joined by a hard CONNECT; only the first one touches the ground."""
    import newton  # noqa: PLC0415

    xml = """<mujoco><worldbody>
      <body name="a" pos="-0.03 0 0.05"><joint name="a_slide" type="slide" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <geom type="box" size=".01 .01 .01"/></body>
      <body name="b" pos="0.03 0 0.05"><joint name="b_slide" type="slide" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="1e-4 1e-4 1e-4"/></body>
      </worldbody><equality><connect name="pin" body1="a" body2="b" anchor="0.03 0 0"/></equality></mujoco>"""
    builder = newton.ModelBuilder()
    builder.add_mjcf(xml, convert_mjc_equality_constraints=False)
    builder.joint_limit_ke[:] = builder.joint_limit_kd[:] = [0.0] * builder.joint_dof_count
    builder.joint_q[:] = [-0.0402, -0.0402]  # box bottom 0.2 mm below the ground
    builder.add_ground_plane()
    return builder.finalize(device=device)


def test_full_system_hard_constraint(test, device):
    """A hard constraint load is part of the audited complete residual, with and without contact."""
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415
    from scripts.monolithic_reference.contact_routes import pooled_audit_route  # noqa: PLC0415

    options = {"friction_velocity_scale": 0.01, "contact_stiffness": 1e5}
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            run = SolverMonolithic(
                _connected_sliders_in_contact(device), precision=precision, contact_candidate_capacity=4096, **options
            )
            with pooled_audit_route():
                complete = SolverMonolithic(
                    _connected_sliders_in_contact(device), precision=precision, contact_factor_capacity=0, **options
                )
            test.assertIsNotNone(run._connections)
            audit = ContactSystemAudit(run, complete)
            state = run.create_state(dt=0.001)
            loaded = constrained = False
            for _ in range(3):
                run.step(state, state, run.model.control(), dt=0.001)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                result = audit.evaluate()
                test.assertEqual(result["status"], "PASS_FULL_RESIDUAL", result)
                loaded = loaded or float(np.max(np.abs(run._contact.residual.numpy()))) > 0
                constrained = constrained or float(np.max(np.abs(run._connections.full_force.numpy()))) > 0
            test.assertTrue(loaded, "the box never touched the ground")
            test.assertTrue(constrained, "the connection never carried a load")


class TestContactSystemAudit(unittest.TestCase):
    def test_actor_coupling_roles_reject_several_tets(self):
        """Actor coupling roles serve one tet; an actor table with two tet actors is rejected (P9e K15)."""
        from newton.tests.test_monolithic_tet_multibody import tet_solver  # noqa: PLC0415

        run = tet_solver("cpu")
        with self.assertRaisesRegex(ValueError, "Actor coupling supports at most one tet actor; .* has 2"):
            coupling.roles(run.model, run._actors)


for device in get_test_devices():
    for name in (
        "test_cloth_robot_recording",
        "test_full_system_residual",
        "test_full_system_precision",
        "test_full_system_detects_miss",
        "test_actor_system_report",
        "test_actor_contact_trajectories",
        "test_full_system_several_tets",
        "test_full_system_mimic",
        "test_full_system_hard_constraint",
    ):
        add_function_test(TestContactSystemAudit, name, globals()[name], devices=[device])


if __name__ == "__main__":
    unittest.main()
