# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read-only state capture: schema, values, binding roles, non-perturbation and guards."""

import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import numpy as np
import warp as wp

import newton.solvers
from newton._src.solvers.monolithic import inspection, tet_precision
from newton._src.solvers.monolithic.convergence import Unit
from newton._src.solvers.monolithic.segment_graph import capture_graph
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton.examples.softbody.monolithic_recording import serial
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import cable_contact_solver, cloth_and_cable_solver, strands
from newton.tests.test_monolithic_contact_point_cloud import _scene as point_cloud_scene
from newton.tests.test_monolithic_material_state import scene
from newton.tests.test_monolithic_solver_actor_contacts import CASE, contact_scene, contact_solver, contact_state
from newton.tests.test_monolithic_solver_coupled import snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices

# Frozen schema version 9: name -> (binding, unit, frame). A change here needs a new schema version. Version 2
# (P9e K8) added tet_element_tet and pair_tet to version 1; version 3 (P9e PR3b) the tet contact state fields;
# version 4 (P9f PR3b) the angular friction pair fields; version 5 (#16, P11, merged after P9f) contact_gap
# and contact_normal_force; version 6 (P10d PR1) tet_fixed_particles and tet_target_position; version 7
# (P13 PR5b) cloth_fixed_particles and cloth_target_position; version 9 (P14 PR2b) the attachment fields
# (stage P10e's records use 8). A stage merged later takes the next number (user 2026-11-29).
FIELDS_V9 = {
    "joint_q": ("state", "joint", "joint"),
    "joint_qd": ("state", "joint_rate", "joint"),
    "particle_q": ("state", "m", "world"),
    "particle_qd": ("state", "m/s", "world"),
    "rigid_com": ("state", "m", "world"),
    "rigid_rotation": ("state", "quaternion", "world"),
    "rigid_v_com": ("state", "m/s", "world"),
    "rigid_omega": ("state", "rad/s", "world"),
    "cable_theta": ("state", "rad", "material"),
    "contact_particle_force": ("state", "N", "world"),
    "tet_contact_particle_force": ("state", "N", "world"),
    "tet_contact_summary": ("state", "1|1|N|m|1", "none"),
    "contact_body_force": ("state", "N|N m", "world"),
    "contact_joint_force": ("state", "joint_force", "joint"),
    "contact_cable_torque": ("state", "N m", "material"),
    "force_generation": ("state", "1", "none"),
    "force_valid": ("state", "1", "none"),
    "residual": ("last_evaluation", "row_unit", "row"),
    "row_unit": ("static", "1", "row"),
    "row_producer": ("static", "1", "row"),
    "row_block": ("static", "1", "row"),
    "row_group": ("static", "1", "row"),
    "energy_terms": ("last_evaluation", "J", "none"),
    "energy_term_producer": ("static", "1", "none"),
    "producer_energy": ("last_evaluation", "J", "none"),
    "tet_min_det_f": ("last_evaluation", "1", "none"),
    "tet_det_f": ("derived", "1", "element"),
    "tet_element_tet": ("static", "1", "element"),
    "tet_fixed_particles": ("static", "1", "particle"),
    "tet_target_position": ("last_evaluation", "m", "world"),
    "cloth_fixed_particles": ("static", "1", "particle"),
    "cloth_target_position": ("last_evaluation", "m", "world"),
    "attachment_particles": ("static", "1", "particle"),
    "attachment_group": ("static", "1", "particle"),
    "attachment_tet": ("static", "1", "none"),
    "attachment_body": ("static", "1", "none"),
    "attachment_faces_without_contact": ("static", "1", "none"),
    "attachment_wrench": ("state", "N|N m", "world"),
    "contact_identity": ("last_evaluation", "1", "none"),
    "contact_source": ("last_evaluation", "1", "none"),
    "contact_target": ("last_evaluation", "1", "none"),
    "contact_gap": ("last_evaluation", "m", "none"),
    "contact_normal_force": ("last_evaluation", "N", "none"),
    "contact_wrench": ("last_evaluation", "N|N m", "world"),
    "pair_source": ("last_evaluation", "1", "none"),
    "pair_target": ("last_evaluation", "1", "none"),
    "pair_tet": ("last_evaluation", "1", "none"),
    "pair_wrench": ("last_evaluation", "N|N m", "world"),
    "angular_pair_shapes": ("static", "1", "none"),
    "angular_pair_mu": ("static", "m", "none"),
    "angular_pair_load": ("last_evaluation", "N", "none"),
    "angular_pair_coherence": ("last_evaluation", "1", "none"),
    "angular_pair_normal": ("last_evaluation", "1", "world"),
    "angular_pair_rotation": ("last_evaluation", "rad", "world"),
    "angular_pair_torque": ("last_evaluation", "N m", "world"),
}
ATTACHMENT = tuple(name for name in FIELDS_V9 if name.startswith("attachment_"))
ANGULAR = tuple(name for name in FIELDS_V9 if name.startswith("angular_"))
STEP_BOUND = {name for name, (binding, _, _) in FIELDS_V9.items() if binding in ("last_evaluation", "derived")}


def chain(device, precision="fp64", *, graph=False, mode="production"):
    model = contact_scene(device, "chain")
    run = contact_solver(model, mode=mode, graph=graph, precision=precision)
    return run, contact_state(run, "chain"), model.control()


def step_chain(run, state, control, step):
    case = json.loads(CASE.read_text())
    targets = control.joint_target_q.numpy()
    targets[list(run._articulation_actor.target_indices)] = (step + 1) * case["target_increment_per_step"]
    control.joint_target_q.assign(targets)
    run.step(state, state, control, dt=case["dt"])


def precisions():
    return ("fp32", "fp64")


def test_schema_stable(test, device):
    """Freeze schema version 9 (P9e: 2 added tet_element_tet and pair_tet, 3 the tet contact state fields; P9f: 4 the
    angular friction pair fields and the angular_cancelled_pairs scalar; P11 (#16): 5 the per-contact gap and normal
    force; P10d: 6 the fixed tet vertices and their targets; P13: 7 those of the cloth; P14: 9 the bonded tet
    vertices) and round-trip it through disk."""
    shapes = {}
    for precision in precisions():
        with test.subTest(precision=precision):
            run, state, control = chain(device, precision)
            step_chain(run, state, control, 0)
            result = inspection.capture(run, state)
            schema, arrays = result["schema"], result["arrays"]
            test.assertEqual(schema["schema_version"], 9)
            test.assertEqual(inspection.SCHEMA_VERSION, 9)
            for name in ("tet_contact_particle_force", "tet_contact_summary"):
                test.assertEqual(schema["absent"][name], "tet contact not enabled")
            for name in ANGULAR:
                test.assertEqual(schema["absent"][name], "angular friction not enabled")
            for name in ATTACHMENT:
                test.assertEqual(schema["absent"][name], "tet_attachment not enabled")
            test.assertIsNone(schema["scalars"]["angular_cancelled_pairs"])
            names = set(schema["fields"]) | set(schema["absent"])
            test.assertEqual(names, set(FIELDS_V9))
            test.assertEqual(set(schema["fields"]), set(arrays))
            for name, spec in schema["fields"].items():
                test.assertEqual((spec["binding"], spec["unit"], spec["frame"]), FIELDS_V9[name], name)
                for key in ("dtype", "shape", "meaning", "source", "valid_when"):
                    test.assertIn(key, spec, name)
                test.assertEqual(spec["dtype"], str(arrays[name].dtype), name)
                test.assertEqual(tuple(spec["shape"]), arrays[name].shape, name)
            for key in ("precision", "device", "configuration", "layout", "step_generation", "role"):
                test.assertIn(key, schema)
            for name, spec in schema["fields"].items():
                binding = FIELDS_V9[name][0]
                expected_role = "published" if binding in ("last_evaluation", "derived") else binding
                test.assertEqual(spec["role"], expected_role, name)
                if binding in ("last_evaluation", "derived"):
                    test.assertIn("role == published", spec["valid_when"], name)
            test.assertEqual(schema["row_units"][Unit.FORCE], "N")
            test.assertEqual(schema["row_units"][Unit.TORQUE], "N m")
            test.assertEqual(len(schema["row_units"]), len(Unit))
            trials = run.last_stats.variational["trials"]
            trials.append({"energy": float("nan"), "merit": float("inf"), "slope": float("-inf"), "accepted": False})
            try:
                marked = inspection.capture(run, state)
            finally:
                trials.pop()
            last = len(trials)
            test.assertIsNone(marked["records"]["trials"][last]["energy"])
            test.assertEqual(
                {k: v for k, v in marked["schema"]["nonfinite"].items() if k.startswith(f"records.trials[{last}]")},
                {
                    f"records.trials[{last}].energy": "nan",
                    f"records.trials[{last}].merit": "inf",
                    f"records.trials[{last}].slope": "-inf",
                },
            )
            stats = run.last_stats
            run._last_stats = dataclasses.replace(
                stats, variational=MappingProxyType({**stats.variational, "objective_total": float("nan")})
            )
            try:
                nan_total = inspection.capture(run, state)["schema"]
            finally:
                run._last_stats = stats
            test.assertIsNone(nan_total["scalars"]["objective_total"])
            test.assertEqual(nan_total["nonfinite"].get("scalars.objective_total"), "nan")
            test.assertTrue(schema["host_synchronizing"])
            test.assertIsInstance(schema["reads"], list)
            test.assertEqual(schema["precision"], precision)
            floating = np.float32 if precision == "fp32" else np.float64
            test.assertEqual(arrays["particle_q"].dtype, floating)
            test.assertEqual(arrays["residual"].dtype, floating)
            shapes[precision] = {n: (s["shape"], s["binding"]) for n, s in schema["fields"].items()}
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "capture"
                inspection.save_capture(result, target, metadata={"sha": "test"})
                loaded = inspection.load_capture(target)
                test.assertEqual(set(loaded["arrays"]), set(arrays))
                for name, value in arrays.items():
                    np.testing.assert_array_equal(loaded["arrays"][name], value, err_msg=name)
                    test.assertEqual(loaded["arrays"][name].dtype, value.dtype, name)

                def reject(value):
                    raise ValueError(value)

                text = (target / "schema.json").read_text()
                test.assertEqual(json.loads(text, parse_constant=reject)["metadata"], {"sha": "test"})
                with test.assertRaises(FileExistsError):
                    inspection.save_capture(result, target)

                # Only the current version loads; older captures are read with the code that wrote them.
                document = json.loads(text, parse_constant=reject)
                for version in (*range(1, inspection.SCHEMA_VERSION), inspection.SCHEMA_VERSION + 1):
                    with test.subTest(schema_version=version):
                        (target / "schema.json").write_text(json.dumps({**document, "schema_version": version}))
                        with test.assertRaisesRegex(ValueError, "Unsupported capture schema version"):
                            inspection.load_capture(target)
    test.assertEqual(shapes["fp32"], shapes["fp64"])


def test_state_fields(test, device):
    """State-bound fields equal the state and the public force snapshot, and never alias."""
    for precision in precisions():
        with test.subTest(precision=precision):
            check_state_fields(test, *chain(device, precision))


def check_state_fields(test, run, state, control):
    step_chain(run, state, control, 0)
    result = inspection.capture(run, state)
    arrays = result["arrays"]
    h = state._monolithic_coupled
    for name, source in (
        ("joint_q", state.joint_q),
        ("joint_qd", state.joint_qd),
        ("particle_q", state.particle_q),
        ("particle_qd", state.particle_qd),
        ("rigid_com", h.rigid_com),
        ("rigid_rotation", h.rigid_rotation),
        ("rigid_v_com", h.rigid_v_com),
        ("rigid_omega", h.rigid_omega),
        ("contact_particle_force", h.contact_particle_force),
        ("contact_body_force", h.contact_body_force),
        ("contact_joint_force", h.contact_joint_force),
        ("force_generation", h.force_generation),
        ("force_valid", h.force_valid),
    ):
        np.testing.assert_array_equal(arrays[name], source.numpy(), err_msg=name)
    forces = run.get_contact_forces(state)
    np.testing.assert_array_equal(arrays["contact_particle_force"], forces.particle_force)
    np.testing.assert_array_equal(arrays["contact_body_force"], forces.body_wrench)
    np.testing.assert_array_equal(arrays["contact_joint_force"], forces.joint_force)
    kept = {name: value.copy() for name, value in arrays.items()}
    step_chain(run, state, control, 1)
    for name, value in kept.items():
        np.testing.assert_array_equal(arrays[name], value, err_msg=f"{name} changed by a later step")


def test_solver_fields_match_stats(test, device):
    """Evaluation-bound fields agree with Stats on a published step."""
    for precision in precisions():
        with test.subTest(precision=precision):
            run, state, control = chain(device, precision)
            for step in range(2):
                step_chain(run, state, control, step)
            stats = run.last_stats
            test.assertTrue(stats.converged, stats)
            result = inspection.capture(run, state)
            schema, arrays = result["schema"], result["arrays"]
            test.assertEqual(schema["role"], "published")
            test.assertEqual(schema["step_generation"], stats.step_generation)
            np.testing.assert_array_equal(arrays["residual"], stats.variational["residual"])
            rows = arrays["residual"].size
            producers = arrays["row_producer"]
            test.assertEqual(producers.shape, (rows,))
            test.assertTrue((producers >= 0).all())
            for index, producer in enumerate(run._problem.producers):
                test.assertEqual(sorted(np.flatnonzero(producers == index)), sorted(producer.rows.tolist()))
            test.assertEqual(schema["aggregate_block"], run._problem.blocks[0][0])
            test.assertTrue((arrays["row_block"] >= 0).all())
            for index, (name, part) in enumerate(run._problem.blocks[1:]):
                test.assertEqual(schema["blocks"][index], name)
                test.assertTrue((arrays["row_block"][part] == index).all())
            np.testing.assert_array_equal(arrays["row_unit"], run._criterion.rows.units)
            np.testing.assert_array_equal(arrays["row_group"], run._criterion.rows.groups)
            names = [p.name for p in run._problem.producers]
            test.assertEqual(schema["producers"], names)
            total = stats.variational["objective_total"]
            values = arrays["energy_terms"][0].astype(np.float64)
            eps = float(np.finfo(arrays["energy_terms"].dtype).eps)
            bound = values.size * eps * float(np.sum(np.abs(values)))
            test.assertLessEqual(abs(float(np.sum(arrays["producer_energy"])) - float(total)), bound)
            for index in range(len(names)):
                expected = math.fsum(values[arrays["energy_term_producer"] == index])
                test.assertEqual(arrays["producer_energy"][index], expected)
            test.assertEqual(arrays["tet_min_det_f"].item(), stats.min_det_f)
            test.assertEqual(arrays["tet_det_f"].min(), stats.min_det_f)
            test.assertEqual(arrays["tet_det_f"].shape, (run.model.tet_count,))
            test.assertEqual(result["records"]["trials"], json.loads(json.dumps(serial(stats.variational["trials"]))))
            pairs = stats.variational["actor_contact_pairs"]
            test.assertEqual(arrays["pair_wrench"].shape, (len(pairs), 2, 6))
            for index, pair in enumerate(pairs):
                test.assertEqual(arrays["pair_source"][index], pair["source"])
                test.assertEqual(arrays["pair_target"][index], pair["target"])
                np.testing.assert_array_equal(arrays["pair_wrench"][index], np.asarray(pair["world_wrench"]))
            test.assertGreater(arrays["contact_wrench"].shape[0], 0)
            test.assertEqual(arrays["contact_wrench"].shape[1:], (2, 6))
            fields = schema["fields"]
            for name in ("contact_source", "contact_target", "pair_source", "pair_target"):
                test.assertIn("shape index", fields[name]["meaning"], name)
            for code, what in (("-1", "tet surface"), ("-2", "cloth"), ("-3", "cable")):
                test.assertIn(f"{code}: {what}", fields["contact_source"]["meaning"])
                test.assertIn(f"{code} {what}", fields["pair_source"]["meaning"])
            test.assertIn("legacy", fields["pair_wrench"]["meaning"])
            for name in ("contact_wrench", "pair_wrench"):
                test.assertIn("world origin", fields[name]["meaning"], name)
            test.assertIn("centre of mass", fields["contact_body_force"]["meaning"])
            # Re-sum the per-contact records with pair_diagnostics' fixed tree; it must give the pairs bit for bit.
            contact = run._contact
            kinds = contact.actor_samples.pair_kinds
            grouped = {pair: [] for pair in kinds}
            order = np.argsort(arrays["contact_identity"].astype(np.int64), kind="stable")
            for i in order:
                if int(arrays["contact_identity"][i]) < contact.legacy_count:
                    continue
                source, target = int(arrays["contact_source"][i]), int(arrays["contact_target"][i])
                label = (source, target) if source < 0 else tuple(sorted((source, target)))
                test.assertIn(label, kinds)
                if source >= 0:
                    test.assertLess(source, run.model.shape_count)
                wrench = arrays["contact_wrench"][i]
                grouped[label].append(wrench[::-1] if source >= 0 and source != label[0] else wrench)
            sums = {}
            for label, entries in grouped.items():
                tree = np.zeros((1 << max(0, len(entries) - 1).bit_length(), 2, 6), dtype=run._numpy_dtype)
                if entries:
                    tree[: len(entries)] = entries
                step = 1
                while step < len(tree):
                    tree[:: 2 * step] += tree[step :: 2 * step]
                    step *= 2
                sums[label] = tree[0]
            test.assertEqual(len(sums), len(pairs))
            # A shape-shape pair is labelled (smaller, larger) shape index; a surface pair keeps its negative code first.
            test.assertTrue(((arrays["pair_source"] < 0) | (arrays["pair_source"] < arrays["pair_target"])).all())
            for index in range(len(pairs)):
                label = (int(arrays["pair_source"][index]), int(arrays["pair_target"][index]))
                np.testing.assert_array_equal(sums[label], arrays["pair_wrench"][index], err_msg=str(label))


def test_binding_roles(test, device):
    """Solver-held fields are exported only for the published step and absent, with a reason, otherwise."""
    for precision in precisions():
        with test.subTest(precision=precision):
            check_binding_roles(test, device, precision)


def check_binding_roles(test, device, precision):
    run, state, control = chain(device, precision)
    result = inspection.capture(run, state)
    test.assertEqual(result["schema"]["role"], "none")
    test.assertTrue(STEP_BOUND <= set(result["schema"]["absent"]))
    with test.assertRaisesRegex(ValueError, "residual"):
        inspection.capture(run, state, fields=["residual"])
    old = run._states.copy(state)
    step_chain(run, state, control, 0)
    test.assertEqual(inspection.capture(run, state)["schema"]["role"], "published")
    check_unpublished(test, run, old)

    _, stopped = scene(
        device=device, publish_policy="current_iterate", pcg_mode="production", tet=True, precision=precision
    )
    stopped_state, stopped_control = stopped.create_state(dt=0.001), stopped.create_control()
    iterate = stopped._iterate_articulation

    def stop(dt, iterate=iterate, run=stopped):
        iterate(dt)
        return run.Status.NONLINEAR_MAX_ITERATIONS

    with patch.object(stopped, "_iterate_articulation", stop):
        stopped.step(stopped_state, stopped_state, stopped_control, dt=0.001)
    schema = inspection.capture(stopped, stopped_state)["schema"]
    test.assertEqual(schema["role"], "published")
    test.assertEqual(schema["publication_status"], "STOPPED_ACCEPTED")

    _, failed = scene(device=device, pcg_mode="production", tet=True, precision=precision)
    failed_state, failed_control = failed.create_state(dt=0.001), failed.create_control()
    failed.step(failed_state, failed_state, failed_control, dt=0.001)
    finish = failed._finish_candidate

    def fail_after_finish(candidate, dt, finish=finish, run=failed):
        finish(candidate, dt)
        raise _StepFailure(run.Status.NONFINITE, "injected publication failure")

    with patch.object(failed, "_finish_candidate", side_effect=fail_after_finish):
        failed.step(failed_state, failed_state, failed_control, dt=0.001)
    test.assertTrue(failed.last_stats.rolled_back)
    check_unpublished(test, failed, failed_state)

    calls = []

    def fail_trial(dt, evaluate=failed._problem.evaluate_trial, run=failed):
        calls.append(dt)
        evaluate(dt)
        raise _StepFailure(run.Status.NONFINITE, "injected failure inside a trial evaluation")

    with patch.object(failed._problem, "evaluate_trial", side_effect=fail_trial):
        failed.step(failed_state, failed_state, failed_control, dt=0.001)
    # An FP32 step of this scene can converge without any trial evaluation, so the injection may not
    # fire there; in FP64 it must. The publication-failure case above covers rollback in both precisions.
    test.assertTrue(calls or precision == "fp32", "the trial injection never fired in FP64")
    if calls:
        test.assertTrue(failed.last_stats.rolled_back)
        check_unpublished(test, failed, failed_state)


def check_unpublished(test, run, state):
    """Off the published path no solver-held value is exported; each absence says why."""
    schema = inspection.capture(run, state)["schema"]
    test.assertNotEqual(schema["role"], "published")
    test.assertFalse(schema["describes_state"])
    test.assertTrue(STEP_BOUND <= set(schema["absent"]), STEP_BOUND - set(schema["absent"]))
    test.assertFalse(STEP_BOUND & set(schema["fields"]))
    for name in STEP_BOUND & set(schema["absent"]):
        if name in ANGULAR and schema["absent"][name] == "angular friction not enabled":
            continue  # absent by structure: the solver has no angular friction pairs
        if schema["absent"][name] in ("no fixed tet vertex", "no fixed cloth vertex"):
            continue  # absent by structure: no vertex follows a target
        test.assertIn("published", schema["absent"][name], name)


def without_wall_clock(value):
    """Drop wall-clock timing fields (``*_seconds``); they never repeat between runs."""
    if isinstance(value, dict):
        return {k: without_wall_clock(v) for k, v in value.items() if not str(k).endswith("_seconds")}
    if isinstance(value, list):
        return [without_wall_clock(v) for v in value]
    return value


def frames(run, state, control, steps, *, hook=None):
    result = []
    for step in range(steps):
        step_chain(run, state, control, step)
        if hook is not None:
            hook(run, state, control, step)
        result.append({"snapshot": snapshot(state), "stats": without_wall_clock(serial(run.last_stats))})
    return result


def same(left, right):
    for a, b in zip(left, right, strict=True):
        if a["stats"] != b["stats"] or a["snapshot"].keys() != b["snapshot"].keys():
            return False
        for name, value in a["snapshot"].items():
            if not np.array_equal(value, b["snapshot"][name]):
                return False
    return True


def test_capture_does_not_perturb(test, device):
    """Capturing after every step leaves every later step, Stats and graph cache bit for bit unchanged."""
    graphs = (False, True) if device.is_cuda else (False,)
    for precision, graph in [(p, g) for p in precisions() for g in graphs]:
        with test.subTest(precision=precision, graph=graph):

            def captured(run, state, control, step):
                first = inspection.capture(run, state)
                if step == 2:
                    second = inspection.capture(run, state)
                    for name, value in first["arrays"].items():
                        np.testing.assert_array_equal(second["arrays"][name], value, err_msg=name)

            def nudge(run, state, control, step):
                # A tiny external input change; editing the state itself is rejected by the solver.
                if step == 2:
                    forces = state.particle_f.numpy()
                    forces[0, 0] += 1e-6
                    state.particle_f.assign(forces)

            control_a = frames(*chain(device, precision, graph=graph), 6)
            control_b = frames(*chain(device, precision, graph=graph), 6)
            if not same(control_a, control_b):
                test.skipTest("runs without capture are not bitwise repeatable here; inconclusive")
            test.assertTrue(same(control_a, frames(*chain(device, precision, graph=graph), 6, hook=captured)))
            # The comparator must see a tiny input change, or the equality above proves nothing.
            test.assertFalse(same(control_a, frames(*chain(device, precision, graph=graph), 6, hook=nudge)))


def test_det_f_uses_solver_arithmetic(test, device):
    """Per-element det F compiles like the tet evaluation and its minimum is Stats.min_det_f at every step."""
    for option in ("fuse_fp", "fast_math"):
        test.assertEqual(
            wp.get_module(inspection.__name__).options[option],
            wp.get_module(tet_precision.__name__).options[option],
            option,
        )
    for precision in precisions():
        with test.subTest(precision=precision):
            run, state, control = chain(device, precision)
            for step in range(4):
                step_chain(run, state, control, step)
                arrays = inspection.capture(run, state, fields=["tet_det_f", "tet_min_det_f"])["arrays"]
                test.assertEqual(arrays["tet_det_f"].min(), run.last_stats.min_det_f, f"step {step}")


def test_material_contact_codes(test, device):
    """Cloth and cable samples carry the -2 and -3 source codes and their pairs, with real cloth contact records."""
    for precision in precisions():
        with test.subTest(precision=precision):
            _, run = scene(
                shape_radius=0.3, cloth=1, cables=1, pcg_mode="production", device=device, precision=precision
            )
            state, control = run.create_state(dt=0.001), run.create_control()
            run.step(state, state, control, dt=0.001)
            result = inspection.capture(run, state)
            test.assertEqual(result["schema"]["role"], "published")
            test.assertIn("force_valid == 1", result["schema"]["fields"]["contact_cable_torque"]["valid_when"])
            arrays, kinds = result["arrays"], run._contact.actor_samples.pair_kinds
            shapes = run.model.shape_count
            sources = run._contact._batch.all_samples.sources.numpy()
            test.assertTrue({-2, -3} <= set(sources.tolist()))
            test.assertTrue(set(sources.tolist()) <= {-1, -2, -3} | set(range(shapes)))
            test.assertEqual({kinds[k] for k in kinds if k[0] == -2}, {"cloth-shape"})
            test.assertEqual({kinds[k] for k in kinds if k[0] == -3}, {"cable-shape"})
            # The cloth sheet touches the sphere, so real records with source -2 must exist.
            test.assertIn(-2, set(arrays["contact_source"].tolist()))
            test.assertTrue(set(arrays["contact_source"].tolist()) <= {-1, -2, -3} | set(range(shapes)))
            targets = arrays["contact_target"]
            test.assertTrue(((targets >= 0) & (targets < shapes)).all())
            expected_kind = {-2: "cloth-shape", -3: "cable-shape"}
            for raw_source, raw_target in zip(arrays["contact_source"], targets, strict=True):
                source, target = int(raw_source), int(raw_target)
                label = (source, target) if source < 0 else tuple(sorted((source, target)))
                test.assertIn(label, kinds)
                if source in expected_kind:
                    test.assertEqual(kinds[label], expected_kind[source])
            for source, target in zip(arrays["pair_source"], arrays["pair_target"], strict=True):
                test.assertIn((int(source), int(target)), kinds)


def test_point_cloud_contact_capture(test, device):
    """Capture a point-cloud cloth scene: its forces are inside contact_particle_force, not in the contact records."""
    for precision in precisions():
        with test.subTest(precision=precision):
            _, run = point_cloud_scene(precision=SolverMonolithic.Precision[precision.upper()], device=device)
            state = run.create_state(dt=0.001)
            run.step(state, state, run.create_control(), dt=0.001)
            test.assertFalse(run.last_stats.rolled_back, run.last_stats)
            result = inspection.capture(run, state)
            test.assertEqual(result["schema"]["role"], "published")
            test.assertIn("cloth_contact", result["schema"]["producers"])
            cloth = state._monolithic_coupled.cloth_contact_particle_force.numpy()
            test.assertGreater(np.linalg.norm(cloth), 0)
            # No shape contact in this scene, so the published particle force is the cloth force alone.
            np.testing.assert_array_equal(result["arrays"]["contact_particle_force"].reshape(-1), cloth.reshape(-1))
            test.assertEqual(result["arrays"]["contact_identity"].size, 0)
            meaning = result["schema"]["fields"]["contact_particle_force"]["meaning"]
            test.assertIn("cloth_contact_particle_force", meaning)


def test_cable_contact_capture(test, device):
    """Cable contact forces are inside contact_particle_force, alone or added to cloth contact; never in the records."""
    for precision in precisions():
        native = SolverMonolithic.Precision[precision.upper()]
        with test.subTest(precision=precision, cloth=False):
            run, state = cable_contact_solver(*strands(), config={"self": False}, device=device, precision=native)
            run.step(state, state, run.create_control(), dt=0.001)
            test.assertFalse(run.last_stats.rolled_back, run.last_stats)
            result = inspection.capture(run, state)
            test.assertIn("cable_contact", result["schema"]["producers"])
            cable = state._monolithic_coupled.cable_contact_particle_force.numpy()
            test.assertGreater(np.linalg.norm(cable), 0)
            # No shape contact in this scene, so the published particle force is the cable force alone.
            np.testing.assert_array_equal(result["arrays"]["contact_particle_force"].reshape(-1), cable.reshape(-1))
            test.assertEqual(result["arrays"]["contact_identity"].size, 0)
            meaning = result["schema"]["fields"]["contact_particle_force"]["meaning"]
            test.assertIn("cable_contact_particle_force", meaning)
            test.assertNotIn("cable_contact_particle_force", result["arrays"])
        with test.subTest(precision=precision, cloth=True):
            run, state = cloth_and_cable_solver(device=device, precision=native)
            run.step(state, state, run.create_control(), dt=0.001)
            test.assertFalse(run.last_stats.rolled_back, run.last_stats)
            result = inspection.capture(run, state)
            test.assertTrue({"cloth_contact", "cable_contact"} <= set(result["schema"]["producers"]))
            history = state._monolithic_coupled
            cloth, cable = history.cloth_contact_particle_force.numpy(), history.cable_contact_particle_force.numpy()
            # Published as shape contact (none here), then cloth, then cable contact.
            np.testing.assert_array_equal(
                result["arrays"]["contact_particle_force"].reshape(-1), (cloth + cable).reshape(-1)
            )


def test_self_collision_capture(test, device):
    """A published self contact is exported as an A-self pair with equal and opposite wrenches; the joint
    force matches the published one, its shared (hub) row is zero, and the meaning text names A-self."""
    from newton.tests.test_monolithic_contact_self_collision import H, make_solver, two_branch_tree  # noqa: PLC0415

    for precision in precisions():
        with test.subTest(precision=precision):
            run = make_solver(two_branch_tree(device), precision)
            state, control = run.create_state(dt=H), run.create_control()
            for _ in range(60):
                run.step(state, state, control, dt=H)
                test.assertFalse(run.last_stats.rolled_back, run.last_stats)
                if run.last_stats.variational["self_collision"]["active_pairs"]:
                    break
            test.assertEqual(run.last_stats.variational["self_collision"]["active_pairs"], 1)
            result = inspection.capture(run, state)
            arrays, fields = result["arrays"], result["schema"]["fields"]
            pairs = run.last_stats.variational["actor_contact_pairs"]
            (index,) = [i for i, pair in enumerate(pairs) if pair["kind"] == "A-self"]
            test.assertEqual({int(arrays["pair_source"][index]), int(arrays["pair_target"][index])}, {0, 1})
            wrench = arrays["pair_wrench"][index]
            np.testing.assert_array_equal(wrench, np.asarray(pairs[index]["world_wrench"]))
            np.testing.assert_allclose(wrench[0], -wrench[1], rtol=0, atol=1e-12 * np.abs(wrench).max())
            joint = arrays["contact_joint_force"].reshape(-1)
            np.testing.assert_array_equal(joint, run.get_contact_forces(state).joint_force.reshape(-1))
            test.assertEqual(float(joint[0]), 0.0)
            test.assertGreater(np.abs(joint[1:]).max(), 0.0)
            test.assertIn("A-self", fields["contact_joint_force"]["meaning"])
            test.assertIn("floating root's six rows are world-frame", fields["contact_joint_force"]["meaning"])


def test_guards(test, device):
    """Reject foreign states, unknown fields, graph capture and existing output, and stay off the step path."""
    for precision in precisions():
        with test.subTest(precision=precision):
            check_guards(test, device, precision)


def check_guards(test, device, precision):
    run, state, control = chain(device, precision)
    step_chain(run, state, control, 0)
    with test.assertRaisesRegex(ValueError, "no_such_field"):
        inspection.capture(run, state, fields=["no_such_field"])
    _, other = scene(device=device, pcg_mode="production", tet=True, precision=precision)
    with test.assertRaises(ValueError):
        inspection.capture(run, other.create_state(dt=0.001))
    if device.is_cuda:
        with capture_graph(device=device, force_module_load=False):
            with test.assertRaisesRegex(RuntimeError, "graph capture"):
                inspection.capture(run, state)
    public = newton.solvers.experimental.monolithic.__all__
    test.assertNotIn("inspection", public)
    test.assertNotIn("capture", public)
    with patch.object(inspection, "capture", side_effect=AssertionError("capture on the step path")):
        step_chain(run, state, control, 1)
    test.assertTrue(run.last_stats.converged)


def test_predictor_fallback_scalar(test, device):
    """The capture's scalars record the S-003 restart from the step start: 0 for an ordinary step, 1 for a step
    whose prediction was forced out of the local domain."""
    from unittest import mock  # noqa: PLC0415

    run, state, control = chain(device, "fp64")
    step_chain(run, state, control, 0)
    test.assertEqual(inspection.capture(run, state)["schema"]["scalars"]["predictor_fallbacks"], 0)
    domain, forced = type(run)._domain, []

    def outside_once(solver, accepted):
        if not forced:
            forced.append(accepted)
            return False
        return domain(solver, accepted)

    with mock.patch.object(type(run), "_domain", outside_once):
        step_chain(run, state, control, 1)
    test.assertEqual(len(forced), 1)
    test.assertEqual(run.last_stats.predictor_fallbacks, 1, run.last_stats.failure_reason)
    test.assertEqual(inspection.capture(run, state)["schema"]["scalars"]["predictor_fallbacks"], 1)


def test_tet_contact_capture(test, device):
    """With tet contact the capture exports the published split force and summary as state fields with their
    units and meanings, equal to the state, and the contact force meaning names the tet contact share; they
    round-trip through disk."""
    from newton.tests.test_monolithic_contact_tet import contact_solver, plates  # noqa: PLC0415

    run, state, _ranges = contact_solver(device, plates(2.0e-4), fixed=(0,))
    run.step(state, state, run.create_control(), dt=0.001)
    result = inspection.capture(run, state)
    schema, arrays = result["schema"], result["arrays"]
    history = state._monolithic_coupled
    for name in ("tet_contact_particle_force", "tet_contact_summary"):
        test.assertNotIn(name, schema["absent"])
        spec = schema["fields"][name]
        test.assertEqual((spec["binding"], spec["unit"], spec["frame"]), FIELDS_V9[name])
        test.assertIn("tet_contact enabled", spec["valid_when"])
        np.testing.assert_array_equal(arrays[name], getattr(history, name).numpy())
    test.assertIn("tet-tet", schema["fields"]["tet_contact_summary"]["meaning"])
    test.assertIn("tet_contact_particle_force", schema["fields"]["contact_particle_force"]["meaning"])
    test.assertGreater(arrays["tet_contact_summary"][1], 0)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "capture"
        inspection.save_capture(result, path)
        loaded = inspection.load_capture(path)
        np.testing.assert_array_equal(loaded["arrays"]["tet_contact_summary"], arrays["tet_contact_summary"])


def test_several_tets_capture(test, device):
    """Schema 4 with two tets on the ground: tet_element_tet numbers each element, pair_tet each tet-shape pair."""
    from newton.tests.test_monolithic_tet_multibody import (  # noqa: PLC0415
        face_tet_by_position,
        make_solver,
        tet_builder,
    )

    builder, cables = tet_builder(ground=True, cable=True)
    model = builder.finalize(device=device)
    run = make_solver(model, cable_inputs=cables)
    state = run.create_state(dt=0.001)
    run.step(state, state, run.create_control(), dt=0.001)
    test.assertTrue(run.last_stats.converged, run.last_stats)
    result = inspection.capture(run, state)
    schema, arrays = result["schema"], result["arrays"]
    test.assertEqual(schema["schema_version"], 9)
    # Element -> tet from rest positions (grid 0 near x = 0, grid 1 near x = 0.1), independent of the solver tables.
    centers = model.particle_q.numpy()[model.tet_indices.numpy()][:, :, 0].mean(axis=1)
    element_tet = np.where(centers < 0.05, 0, 1)
    np.testing.assert_array_equal(arrays["tet_element_tet"], element_tet)
    # min det F checked independently of the solver's per-tet slots: the capture's per-element det F (its own
    # kernel on the published step) grouped by the rest-position element -> tet map. The capture field
    # tet_min_det_f is the global scalar; the per-tet tuple is Stats.variational["per_tet_min_det_f"].
    stats = run.last_stats
    per_tet = stats.variational["per_tet_min_det_f"]
    test.assertNotIn("tet_min_det_f", stats.variational)
    test.assertEqual(len(per_tet), 2)
    for k in (0, 1):
        test.assertEqual(per_tet[k], float(arrays["tet_det_f"][element_tet == k].min()), f"tet {k}")
    test.assertEqual(stats.min_det_f, float(arrays["tet_det_f"].min()))
    test.assertEqual(arrays["tet_min_det_f"].shape, (1,))
    test.assertEqual(arrays["tet_min_det_f"].item(), stats.min_det_f)
    pairs = run.last_stats.variational["actor_contact_pairs"]
    expected = [p["tet"] if p["source"] == -1 else -1 for p in pairs]
    test.assertEqual(sorted(t for t in expected if t >= 0), [0, 1])
    np.testing.assert_array_equal(arrays["pair_tet"], expected)
    test.assertTrue((arrays["pair_tet"][arrays["pair_source"] != -1] == -1).all())
    # Each tet-shape pair wrench is the sum of the records of its tet's faces.
    faces = run._contact._batch.all_samples.faces.numpy()[arrays["contact_identity"].astype(np.int64)]
    face_tet = face_tet_by_position(model)
    for index in np.flatnonzero(arrays["pair_source"] == -1):
        mask = (arrays["contact_source"] == -1) & (face_tet[faces] == arrays["pair_tet"][index])
        mask &= arrays["contact_identity"].astype(np.int64) >= run._contact.legacy_count
        wrench = arrays["pair_wrench"][index]
        # The summation order differs (fixed tree vs. sequential): components that cancel to ~1e-20 differ there.
        np.testing.assert_allclose(
            wrench,
            arrays["contact_wrench"][mask].astype(np.float64).sum(axis=0),
            rtol=1e-12,
            atol=1e-12 * np.abs(wrench).max(),
        )


def test_attachment_capture(test, device):
    """With bonded tets the capture exports their vertices, links and wrenches and names the faces without contact."""
    from newton.tests.test_monolithic_tet_attachment import (  # noqa: PLC0415
        DT,
        advance,
        bonded_scene,
        coordinates,
        make_solver,
    )
    from newton.tests.test_monolithic_tet_attachment_contact import CONTACT, box_beside, quiet  # noqa: PLC0415

    model, attachments, density = bonded_scene(
        device, "mixed", cells=(1, 1, 1), gels=2, joint_q=coordinates("mixed"), add=box_beside("world")
    )
    run = quiet(make_solver, model, attachments, density, **CONTACT)
    state = advance(run, run.create_state(dt=DT), 1)
    result = inspection.capture(run, state)
    schema, arrays = result["schema"], result["arrays"]
    for name in ATTACHMENT:
        test.assertNotIn(name, schema["absent"])
        spec = schema["fields"][name]
        test.assertEqual((spec["binding"], spec["unit"], spec["frame"]), FIELDS_V9[name])
        test.assertIn("tet_attachment enabled", spec["valid_when"])
    wrenches = run.get_attachment_wrenches(state)
    np.testing.assert_array_equal(arrays["attachment_tet"], wrenches["tet"])
    np.testing.assert_array_equal(arrays["attachment_body"], wrenches["body"])
    np.testing.assert_array_equal(
        arrays["attachment_wrench"], np.concatenate((wrenches["force"], wrenches["moment"]), axis=1)
    )
    test.assertGreater(np.abs(arrays["attachment_wrench"]).min(axis=0).max(), 0.0)
    links = {}
    for entry in attachments:
        links.update(dict.fromkeys(map(int, entry["particles"]), entry["body"]))
    found = arrays["attachment_body"][arrays["attachment_group"]]
    test.assertEqual(dict(zip(arrays["attachment_particles"].tolist(), found.tolist(), strict=True)), links)
    # The tet of a bonded vertex is the tet of the elements around it.
    elements = model.tet_indices.numpy()
    for particle, group in zip(arrays["attachment_particles"], arrays["attachment_group"], strict=True):
        around = arrays["tet_element_tet"][(elements == particle).any(axis=1)]
        test.assertEqual(set(around.tolist()), {int(arrays["attachment_tet"][group])})
    whole = np.isin(model.tri_indices.numpy(), arrays["attachment_particles"]).all(axis=1)
    test.assertTrue(whole.any())
    np.testing.assert_array_equal(arrays["attachment_faces_without_contact"], np.flatnonzero(whole))
    # det F of the published step includes the step of the bonded vertices.
    test.assertEqual(float(arrays["tet_det_f"].min()), run.last_stats.min_det_f)


def test_angular_friction_capture(test, device):
    """T16: with angular friction the pair fields hold the final evaluation's values, the torques are opposite on
    the two ends, unpublished steps list the step-bound fields as absent, and capturing after every step leaves
    later steps bit for bit unchanged."""
    from newton.tests.test_monolithic_contact_angular_friction import (  # noqa: PLC0415
        _settle,
        _spin,
        sphere_scene,
        sphere_solver,
    )

    model = sphere_scene(device)
    run = sphere_solver(model, device)
    state, control = _settle(run, steps=5)
    _spin(run, state, (0.0, 0.0, 2.0))
    unpublished = inspection.capture(run, state)["schema"]["absent"]
    for name in ANGULAR:
        if FIELDS_V9[name][0] == "last_evaluation":
            test.assertIn("not the published step", unpublished[name], name)
    run.step(state, state, control, dt=0.002)
    result = inspection.capture(run, state)
    schema, arrays = result["schema"], result["arrays"]
    angular = run._angular
    test.assertEqual(set(ANGULAR) - set(arrays), set())
    np.testing.assert_array_equal(arrays["angular_pair_shapes"], angular.pair_shapes.numpy())
    np.testing.assert_array_equal(arrays["angular_pair_load"], angular.load.numpy())
    np.testing.assert_array_equal(arrays["angular_pair_rotation"], angular.rotation.numpy())
    torque = arrays["angular_pair_torque"]
    test.assertEqual(torque.shape, (angular.count, 2, 3))
    test.assertGreater(np.abs(torque[:, 0]).max(), 0.0)
    np.testing.assert_array_equal(torque[:, 1], -torque[:, 0])
    test.assertEqual(schema["scalars"]["angular_cancelled_pairs"], 0)
    test.assertEqual(schema["producers"][-1], "angular_friction")

    def run_frames(hook):
        model = sphere_scene(device)
        run = sphere_solver(model, device)
        state, control = _settle(run, steps=3)
        _spin(run, state, (0.0, 0.0, 2.0))
        rows = []
        for _ in range(4):
            run.step(state, state, control, dt=0.002)
            if hook:
                inspection.capture(run, state)
            rows.append(state.joint_qd.numpy().copy())
        return rows

    for a, b in zip(run_frames(False), run_frames(True), strict=True):
        np.testing.assert_array_equal(a, b)


def test_angular_cancelled_pair_capture(test, device):
    """U14: a pair whose step-start loads cancel (two equal loads on opposite normals) is exported with load N > 0,
    zero normal, coherence 0 and no torque, and counted in the scalar angular_cancelled_pairs."""
    from newton.tests.test_monolithic_contact_angular_kinematics import resting_scene, solver_for  # noqa: PLC0415

    model, _ = resting_scene(device)
    run = solver_for(model)
    state, control = run.create_state(dt=0.002), run.create_control()
    run.step(state, state, control, dt=0.002)
    angular, batch = run._angular, run._contact._batch
    start, samples = batch.start, batch.all_samples
    begin_step = angular.begin_step

    def cancelling_start(begin_step=begin_step):
        # Two loaded samples of equal load and opposite normals, every other sample far away, for the pair load
        # only: the shape contact keeps its own step start.
        keys = angular.sample_keys.numpy()
        arrays = (start.distance, start.gradient, start.soft_normal, start.uncertified, start.orientation)
        arrays += (samples.area, samples.gaps)
        saved = [a.numpy().copy() for a in arrays]
        distance, gradient, soft_normal, uncertified, orientation, area, gaps = (v.copy() for v in saved)
        first, second = keys[np.argsort(distance[keys])[:2]]
        depth = distance[first]
        distance[:] = 1.0
        distance[first] = distance[second] = depth
        gradient[second] = -gradient[first]
        soft_normal[[first, second]] = -gradient[[first, second]]
        uncertified[:] = 0
        orientation[:] = 1.0
        area[second], gaps[second] = area[first], gaps[first]
        for array, values in zip(
            arrays, (distance, gradient, soft_normal, uncertified, orientation, area, gaps), strict=True
        ):
            array.assign(values)
        begin_step()
        for array, values in zip(arrays, saved, strict=True):
            array.assign(values)

    with patch.object(angular, "begin_step", side_effect=cancelling_start):
        run.step(state, state, control, dt=0.002)
    test.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
    result = inspection.capture(run, state)
    arrays = result["arrays"]
    test.assertEqual(result["schema"]["scalars"]["angular_cancelled_pairs"], 1)
    test.assertGreater(float(arrays["angular_pair_load"][0]), 0.0)
    np.testing.assert_array_equal(arrays["angular_pair_normal"][0], 0.0)
    test.assertEqual(float(arrays["angular_pair_coherence"][0]), 0.0)
    np.testing.assert_array_equal(arrays["angular_pair_torque"][0], 0.0)


class TestToolingInspection(unittest.TestCase):
    def test_sequences_are_written_as_lists(self):
        """Capture metadata converts read-only sequences, such as the published contact pairs, to JSON lists of their
        items instead of a string."""
        from newton._src.solvers.monolithic.contact_pipeline import _PairList  # noqa: PLC0415
        from newton._src.solvers.monolithic.inspection import _jsonable  # noqa: PLC0415

        wrench = np.arange(12, dtype=np.float32).reshape(1, 2, 6)
        pairs = _PairList([(0, 1, "R-R", None)], wrench)
        expected = [
            {"source": 0, "target": 1, "kind": "R-R", "world_wrench": wrench[0].tolist(), "bounds": {}},
        ]
        self.assertEqual(_jsonable({"pairs": pairs, "pair": ("a", 1)}), {"pairs": expected, "pair": ["a", 1]})
        self.assertEqual(_jsonable("text"), "text")

    pass


for function in (
    test_schema_stable,
    test_state_fields,
    test_solver_fields_match_stats,
    test_binding_roles,
    test_capture_does_not_perturb,
    test_det_f_uses_solver_arithmetic,
    test_material_contact_codes,
    test_point_cloud_contact_capture,
    test_cable_contact_capture,
    test_self_collision_capture,
    test_guards,
    test_several_tets_capture,
    test_tet_contact_capture,
    test_predictor_fallback_scalar,
    test_attachment_capture,
    test_angular_friction_capture,
    test_angular_cancelled_pair_capture,
):
    add_function_test(TestToolingInspection, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
