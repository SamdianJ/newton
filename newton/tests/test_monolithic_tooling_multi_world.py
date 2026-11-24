# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Multi-world tooling: world layout and extraction, bitwise comparison, scenes, traces and the run recorder."""

import contextlib
import gzip
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices
from scripts.monolithic_reference import multi_world as mw
from scripts.monolithic_reference import multi_world_criteria as criteria
from scripts.monolithic_reference import multi_world_scenes as mws
from scripts.monolithic_reference import run_multi_world as runner
from scripts.monolithic_reference import single_world_trace as trace

FIXTURE = Path(mws.__file__).parent / "fixtures/multi_world_sharpa_v1.json"
WORLDS = [3, 0, 5]


def _kinds(device):
    return mws.KINDS if wp.get_device(device).is_cuda else tuple(k for k in mws.KINDS if k != "convex")


def test_replicated_worlds_are_contiguous_copies(test, device):
    """``replicate`` lists every world's entities contiguously, in template order, without cross-world pairs."""
    for kind in _kinds(device):
        with test.subTest(kind=kind):
            model = mws.build_model(kind, WORLDS, device=device)
            layout = mw.WorldLayout(model)
            test.assertEqual(layout.world_count, len(WORLDS))
            for name, attribute in (("body", "body_world"), ("joint", "joint_world"), ("particle", "particle_world")):
                worlds = getattr(model, attribute).numpy()
                for world, (start, end) in enumerate(layout.ranges[name]):
                    np.testing.assert_array_equal(worlds[start:end], world)
            shape_world = model.shape_world.numpy()
            pairs = model.shape_contact_pairs.numpy()
            owners = shape_world[pairs]
            both = (owners[:, 0] >= 0) & (owners[:, 1] >= 0)
            test.assertTrue(np.all(owners[both, 0] == owners[both, 1]), "contact pair joins two worlds")
            np.testing.assert_array_equal(shape_world[layout.static_shapes], -1)
            # Replicas share geometry sources and carry the template's labels again.
            pointers, shapes = model.shape_source_ptr.numpy(), layout.ranges["shape"]
            bodies = layout.ranges["body"]
            for world in range(1, len(WORLDS)):
                np.testing.assert_array_equal(
                    pointers[slice(*shapes[world])], pointers[slice(*shapes[0])], err_msg="geometry is not shared"
                )
                test.assertEqual(
                    model.body_label[slice(*bodies[world])], model.body_label[slice(*bodies[0])], "labels differ"
                )


def test_extracted_world_equals_the_world_built_alone(test, device):
    for kind in _kinds(device):
        with test.subTest(kind=kind):
            batch = mws.build_model(kind, WORLDS, device=device)
            layout = mw.WorldLayout(batch)
            parts = [mw.extract_model_world(batch, slot, layout) for slot in range(len(WORLDS))]
            for slot, world in enumerate(WORLDS):
                solo = mw.extract_model_world(mws.build_model(kind, [world], device=device), 0)
                test.assertIsNone(mw.first_difference(parts[slot], solo), f"world {world} differs from its solo model")
            # The worlds carry different numbers, so the comparison above is not vacuous.
            test.assertIsNotNone(mw.first_difference(parts[0], parts[1]))
            # Gravity is per world: the form without world contexts carries the same value, and a batch
            # world given another gravity no longer equals its solo model.
            solo = mw.extract_model_world(mws.build_model(kind, [WORLDS[1]], device=device), 0)
            alone = mws.build_model(kind, [WORLDS[1]], device=device, form="global")
            np.testing.assert_array_equal(mw.extract_model_world(alone, 0)["gravity"], solo["gravity"])
            gravity = batch.gravity.numpy()
            gravity[1] = (0.0, 0.0, -1.62)
            batch.gravity.assign(gravity)
            changed = mw.first_difference(mw.extract_model_world(batch, 1, layout), solo)
            test.assertEqual((changed["field"], changed["index"][0]), ("gravity", 0))
            test.assertIsNone(mw.first_difference(mw.extract_model_world(batch, 0, layout), parts[0]))
            # Extracted arrays are copies: assigning the Model afterwards does not change them.
            masses = batch.body_mass.numpy().copy()
            batch.body_mass.assign(masses * 2.0)
            test.assertEqual(
                mw.first_difference(mw.extract_model_world(batch, 0, layout), parts[0])["field"], "body_mass"
            )
            np.testing.assert_array_equal(parts[0]["body_mass"], masses[slice(*layout.ranges["body"][0])])


def test_inhomogeneous_or_unowned_entities_are_rejected(test, device):
    builder = newton.ModelBuilder(gravity=mws.GRAVITY)
    builder.replicate(mws.template("capsule"), 2)
    extra = builder.add_link(label="unowned")
    builder.add_articulation([builder.add_joint_free(extra)])
    with test.assertRaisesRegex(ValueError, "belong to a world"):
        mw.WorldLayout(builder.finalize(device=device))
    builder = newton.ModelBuilder(gravity=mws.GRAVITY)
    builder.replicate(mws.template("capsule"), 1)
    builder.replicate(mws.template("floating"), 1)
    with test.assertRaisesRegex(ValueError, "not homogeneous"):
        mw.WorldLayout(builder.finalize(device=device))


def test_state_arrays_have_element_classes(test, device):
    """Every array of a solver state has a class; a single world extracts to itself."""
    for kind in _kinds(device):
        with test.subTest(kind=kind):
            model = mws.build_model(kind, [1], device=device)
            solver = mws.make_solver(model, kind)
            arrays = mw.state_arrays(solver.create_state(dt=mws.DT))
            test.assertIn("config_digest", arrays)
            layout = mw.WorldLayout(model)
            part = mw.extract_state_world(arrays, layout, 0)
            test.assertIsNone(mw.first_difference(part, {name: value.numpy() for name, value in arrays.items()}))
            # Extracted slices are copies: after a step they still hold the earlier state.
            control = solver.create_control()
            state = solver.create_state(dt=mws.DT)
            before = mw.extract_state_world(mw.state_arrays(state), layout, 0)
            kept = {name: value.copy() for name, value in before.items()}
            mws.set_control(control, kind, [1], 0)
            solver.step(state, state, control, dt=mws.DT)
            test.assertIsNone(mw.first_difference(before, kept))
            test.assertIsNotNone(mw.first_difference(before, mw.extract_state_world(mw.state_arrays(state), layout, 0)))
    with test.assertRaisesRegex(KeyError, "no element class"):
        mw.state_class("unknown_array", 1)
    with test.assertRaisesRegex(ValueError, "multi-world batches do not hold"):
        mw.state_class("cable_theta", 2)
    # Single-world material history is numeric data compared whole, not identity.
    test.assertEqual(mw.state_class("cable_theta", 1), "whole")
    test.assertEqual(mw.state_class("config_digest", 1), "identity")
    whole = mw.extract_state_world({"cable_theta": np.arange(4.0)}, mw.WorldLayout(model), 0)
    np.testing.assert_array_equal(whole["cable_theta"], np.arange(4.0))
    # A slice is refused when the array does not have the class's element count.
    batch = mw.WorldLayout(mws.build_model("capsule", WORLDS, device=device))
    test.assertEqual(batch.slice("body", 1, 6), slice(2, 4))
    with test.assertRaisesRegex(ValueError, "not of class 'body'"):
        batch.slice("body", 1, 5)
    with test.assertRaisesRegex(ValueError, "do not divide"):
        batch.slice("rigid", 1, 5)
    with test.assertRaisesRegex(ValueError, "outside the batch"):
        batch.slice("body", 3, 6)
    with test.assertRaisesRegex(KeyError, "no element class"):
        mw.model_class("new_model_array")


def test_single_world_forms_step_identically(test, device):
    """Entities in world 0 and entities in no world give the same steps; only identity arrays may differ."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            states = []
            for form in ("replicate", "global"):
                model = mws.build_model("basic", [2], device=device, form=form)
                solver = mws.make_solver(model, "basic", precision=precision)
                state, control = solver.create_state(dt=mws.DT), solver.create_control()
                history = []
                for step in range(6):
                    mws.set_control(control, "basic", [2], step)
                    solver.step(state, state, control, dt=mws.DT)
                    test.assertTrue(solver.last_stats.converged, solver.last_stats.failure_reason)
                    history.append({name: value.numpy().copy() for name, value in mw.state_arrays(state).items()})
                states.append(history)
            identity = set()
            for a, b in zip(*states, strict=True):
                numeric = {n: v for n, v in a.items() if mw.STATE_CLASSES[n] != "identity"}
                test.assertIsNone(mw.first_difference(numeric, {n: b[n] for n in numeric}))
                identity |= {n for n in a if mw.STATE_CLASSES[n] == "identity" and a[n].tobytes() != b[n].tobytes()}
            test.assertLessEqual(identity, {"config_digest"})


def test_reset_replays_the_first_steps(test, device):
    """Initial coordinates plus ``reset_state`` restore the created state; a replay repeats it but for counters."""
    for kind in ("basic", "floating"):
        with test.subTest(kind=kind):
            model = mws.build_model(kind, [2], device=device)
            solver = mws.make_solver(model, kind, precision="fp32")
            state, control = solver.create_state(dt=mws.DT), solver.create_control()
            initial = {name: value.numpy().copy() for name, value in mw.state_arrays(state).items()}

            def advance(count, solver=solver, state=state, control=control, kind=kind):
                out = []
                for step in range(count):
                    mws.set_control(control, kind, [2], step)
                    solver.step(state, state, control, dt=mws.DT)
                    out.append({name: value.numpy().copy() for name, value in mw.state_arrays(state).items()})
                return out

            # The floating tree touches the ground after about six steps: replay through contact.
            count = 12 if kind == "floating" else 5
            first = advance(count)
            moved = mw.first_difference(first[-1], initial)
            test.assertIsNotNone(moved, "the state did not move, so the replay would prove nothing")
            for name in ("joint_q", "joint_qd", "particle_q", "particle_qd", "body_q", "body_qd"):
                getattr(state, name).assign(initial[name])
            solver.reset_state(state, dt=mws.DT)
            test.assertIsNone(mw.first_difference(mw.state_arrays(state), initial))
            if kind == "floating":
                # The fingers carry load by step 8 (the recorder test replays 8 steps) and at the end.
                tree = [i for i, label in enumerate(model.body_label) if label.rsplit("/", 1)[-1] in ("left", "right")]
                for index in (7, count - 1):
                    test.assertGreater(float(np.abs(first[index]["contact_body_force"][tree, :3]).max()), 1.0e-3)
            # The trace tool records every compared Stats field, also those kept as NumPy scalars in FP32.
            test.assertLessEqual(set(criteria.STEP_FIELDS), set(trace.step_record(solver, state)["stats"]))
            for a, b in zip(first, advance(count), strict=True):
                differing = {name for name in a if a[name].tobytes() != b[name].tobytes()}
                test.assertLessEqual(differing, set(runner.COUNTERS))


def test_floating_tree_is_in_contact(test, device):
    """The floating scene loads its tree, not only the free ball, within the first traced steps."""
    model = mws.build_model("floating", [2], device=device)
    solver = mws.make_solver(model, "floating", precision="fp32")
    state, control = solver.create_state(dt=mws.DT), solver.create_control()
    tree = [i for i, label in enumerate(model.body_label) if label.rsplit("/", 1)[-1] in ("palm", "left", "right")]
    test.assertEqual(len(tree), 3)
    loaded = 0.0
    for step in range(20):
        mws.set_control(control, "floating", [2], step)
        solver.step(state, state, control, dt=mws.DT)
        test.assertFalse(solver.last_stats.rolled_back, solver.last_stats.failure_reason)
        loaded = max(loaded, float(np.abs(solver.get_contact_forces(state).body_wrench[tree, :3]).max()))
    # The tree weighs about 0.2 N; resting on its fingers it carries a force of that order.
    test.assertGreater(loaded, 0.02)


def test_force_generation_across_a_rollback(test, device):
    """The published generation counts solver steps and skips rolled-back ones; the judge's rule follows it."""
    model = mws.build_model("capsule", [2], device=device)
    solver = mws.make_solver(model, "capsule", precision="fp64", publish_policy="strict")
    state, control = solver.create_state(dt=mws.DT), solver.create_control()
    layout, budget, rows = mw.WorldLayout(model), solver.newton_max_iterations, {}
    for step in range(1, 11):
        # One Newton update is not enough for the settling capsule: steps 6 and 7 roll back.
        solver.newton_max_iterations = 1 if step in (6, 7) else budget
        solver.step(state, state, control, dt=mws.DT)
        record = runner.world_record({n: v.numpy() for n, v in mw.state_arrays(state).items()}, layout, 0)
        record["stats"] = runner.stats_record(solver.last_stats)
        rows[("A", step)] = record
    publications = [rows[("A", step)]["stats"]["publication"] for step in range(1, 11)]
    test.assertEqual(publications, ["CONVERGED"] * 5 + ["HARD_FAILURE"] * 2 + ["CONVERGED"] * 3)
    generations = [rows[("A", step)]["force_generation"] for step in range(1, 11)]
    test.assertEqual(generations, [[1], [2], [3], [4], [5], [5], [5], [8], [9], [10]])
    plan = {"worlds": [], "replay_steps": 0}
    test.assertTrue(criteria.check_reset(rows, 0, plan)["passed"])
    rows[("A", 8)]["force_generation"] = [6]
    test.assertEqual(criteria.check_reset(rows, 0, plan)["first_step"], 8)


def test_checkpoint_world_extraction(test, device):
    """A world extracted from a saved checkpoint equals the world extracted from the state."""
    model = mws.build_model("basic", [2], device=device)
    solver = mws.make_solver(model, "basic", precision="fp32")
    state, control = solver.create_state(dt=mws.DT), solver.create_control()
    for step in range(3):
        mws.set_control(control, "basic", [2], step)
        solver.step(state, state, control, dt=mws.DT)
    layout = mw.WorldLayout(model)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "state.npz"
        solver.save_checkpoint(state, path)
        saved = mw.checkpoint_arrays(path)
    test.assertEqual(set(saved), set(mw.state_arrays(state)))
    from_state = mw.extract_state_world(mw.state_arrays(state), layout, 0)
    test.assertIsNone(mw.first_difference(mw.extract_state_world(saved, layout, 0), from_state))
    test.assertGreater(int(from_state["force_generation"][0]), 0)


# Structural identity of the small scenes (kinematics digest, layout payload, state schema, producer order,
# contact samples and capacities, pair kinds), hashed. Captured on trunk 026f3881; CPU and CUDA agree.
# This guards the solver's single-world structure under these scenes, as the feature-off identity test does
# for the trunk scenes: recapture only when the trunk legitimately changes it, and say so in the PR record.
STRUCTURE = {
    "basic/global/fp32": "81e688b5efd5",
    "basic/global/fp64": "c0b51d7930f3",
    "basic/replicate/fp32": "5325c8f8a68c",
    "basic/replicate/fp64": "a56c3a7cb3b2",
    "capsule/global/fp32": "0a23e40bcb68",
    "capsule/global/fp64": "4f2323cf7145",
    "capsule/replicate/fp32": "c30370ce999f",
    "capsule/replicate/fp64": "5ca451123326",
    "convex/global/fp32": "8677b91bfe3f",
    "convex/global/fp64": "f37120dfed0b",
    "convex/replicate/fp32": "01b0d882ecb8",
    "convex/replicate/fp64": "faeecc3766a5",
    "floating/global/fp32": "6f4343eab204",
    "floating/global/fp64": "df4af61da6ff",
    "floating/replicate/fp32": "653151b1314c",
    "floating/replicate/fp64": "be6102980caa",
}


def test_small_scene_structure(test, device):
    from newton.tests.test_monolithic_solver_feature_off_identity import structural_identity  # noqa: PLC0415

    for kind in _kinds(device):
        for form in ("replicate", "global"):
            for precision in ("fp64", "fp32"):
                with test.subTest(kind=kind, form=form, precision=precision):
                    model = mws.build_model(kind, [2], device=device, form=form)
                    identity = structural_identity(mws.make_solver(model, kind, precision=precision))
                    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
                    test.assertEqual(digest, STRUCTURE[f"{kind}/{form}/{precision}"], identity)


def test_recorder_small_scene(test, device):
    """The run recorder writes per-world digests; a reset world replays its first steps bit for bit.

    The scene is the floating tree in FP32, long enough to replay through contact, and the real
    records go through the judge's readers: every compared step field must be present.
    """
    steps, replay = 12, 8
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        plan = root / "plan.json"
        plan.write_text(json.dumps({"reset_plan": {"after_step": steps, "worlds": [2], "replay_steps": replay}}))
        arguments = ["--scene", "small-floating", "--worlds", "1", "--world-index", "2", "--precision", "fp32"]
        arguments += ["--device", str(device), "--no-graph", "--reset-plan", str(plan), "--output", str(root / "run")]
        original = runner.SMALL_STEPS
        runner.SMALL_STEPS = steps
        try:
            test.assertEqual(runner.main(arguments), 0)
            with test.assertRaises(FileExistsError):
                runner.main(arguments)
        finally:
            runner.SMALL_STEPS = original
        receipt = json.loads((root / "run/run.json").read_text())
        test.assertEqual(
            (receipt["status"], receipt["phase_a_steps"], receipt["phase_b_steps"]), ("COMPLETE", steps, replay)
        )
        test.assertEqual(receipt["totals"][0]["A"], {"CONVERGED": steps})
        test.assertEqual(set(receipt["contact_capacity"]), set(runner.CAPACITIES))
        with gzip.open(root / "run/steps.jsonl.gz", "rt") as log:
            rows = [json.loads(line) for line in log]
        a = [r["worlds"][0] for r in rows if r["phase"] == "A"]
        b = [r["worlds"][0] for r in rows if r["phase"] == "B"]
        test.assertEqual([x["state"] for x in a[:replay]], [x["state"] for x in b])
        test.assertEqual([x["force_generation"] for x in b], [[steps + k] for k in range(1, replay + 1)])
        test.assertEqual({x["identity"] for x in a + b}, {a[0]["identity"]})
        test.assertTrue((root / "run/checkpoint-A.npz").is_file())
        # The judge reads these records: each compared field is recorded, also those the solver keeps
        # as NumPy scalars in FP32 (the accepted step length), and a taken step has a finite one.
        for record in a + b:
            test.assertLessEqual(set(criteria.STEP_FIELDS), set(record["stats"]))
        test.assertTrue(all(np.isfinite(float(x["stats"]["accepted_alpha"])) for x in a))
        # det F is recorded on every published step of both phases (this scene has no penetration measure).
        test.assertTrue(all(np.isfinite(x["min_det_f"]) for x in a + b))
        test.assertEqual(receipt["totals"][0]["min_det_f"], min(x["min_det_f"] for x in a + b))
        run = criteria.load_run(root / "run")
        compared = criteria.compare_runs(run["rows"][2], run["rows"][2])
        test.assertEqual((compared["passed"], compared["steps"]), (True, steps + replay))
        reset = criteria.check_reset(run["rows"][2], 2, run["receipt"]["reset_plan"])
        test.assertEqual((reset["passed"], reset["reset"], reset["steps"]), (True, True, replay))


def test_sharpa_single_world_matches_recorded_scene(test, device):
    """The replicated Sharpa build with one world is the recorded scene: Model, controls and the first steps."""
    from scripts.monolithic_reference.retained_assets import ASSET_ROOT  # noqa: PLC0415

    control_path = ASSET_ROOT / "data/inputs/sharpa/recorded-control.json"
    if not control_path.is_file():
        test.skipTest("Frozen Sharpa inputs not present")
    from newton.examples.softbody import monolithic_sharpa_recorded as recorded  # noqa: PLC0415
    from scripts.monolithic_reference.robot_contact_acceptance import FrozenRobotFactory  # noqa: PLC0415

    payload = json.loads(control_path.read_text())
    fixture = mws.load_sharpa_fixture(FIXTURE)
    reference = recorded.build_recorded(payload)
    model, _, mappings, curve, terms, trajectory, palms = mws.build_sharpa_recorded(payload, [0], fixture)
    test.assertIsNone(mw.first_difference(mw.extract_model_world(model, 0), mw.extract_model_world(reference[0], 0)))
    test.assertEqual((mappings[0], terms, palms[0]), (reference[2], reference[4], reference[6]))
    for step in (0, 1, 3240, trajectory.steps):
        ours = recorded.targets(trajectory, curve, mappings[0], step * trajectory.dt)
        theirs = recorded.targets(reference[5], reference[3], reference[2], step * trajectory.dt)
        np.testing.assert_array_equal(ours[0], theirs[0])
        np.testing.assert_array_equal(ours[1], theirs[1])
    batch, _, batch_mappings, *_ = mws.build_sharpa_recorded(payload, [5, 0], fixture)
    # Joint offsets are relative to each world's own block, so every world has the template's mapping.
    test.assertEqual(batch_mappings[0], batch_mappings[1])
    test.assertEqual(batch_mappings[0], mappings[0])
    layout = mw.WorldLayout(batch)
    for slot, world in enumerate((5, 0)):
        solo = mws.build_sharpa_recorded(payload, [world], fixture)[0]
        difference = mw.first_difference(mw.extract_model_world(batch, slot, layout), mw.extract_model_world(solo, 0))
        test.assertIsNone(difference, f"world {world} differs from its solo model")
    # The fixture numbers reach the Model: world 5 against world 0 of the same batch.
    numbers = fixture["worlds"][5]
    particles, tets = layout.ranges["particle"], layout.ranges["tet"]
    positions, materials = batch.particle_q.numpy(), batch.tet_materials.numpy()
    shift = positions[slice(*particles[0])] - positions[slice(*particles[1])]
    np.testing.assert_allclose(shift[:, :2], np.broadcast_to(numbers["cube_offset_m"], (len(shift), 2)), atol=1e-8)
    np.testing.assert_array_equal(shift[:, 2], 0.0)
    scaled, plain = materials[slice(*tets[0])], materials[slice(*tets[1])]
    np.testing.assert_allclose(scaled[:, 0] / plain[:, 0], numbers["shear_modulus_scale"], rtol=1e-6)
    np.testing.assert_array_equal(scaled[:, 1:], plain[:, 1:])
    test.assertEqual((numbers["cube_offset_m"], numbers["shear_modulus_scale"]), ([0.0007, 0.0007], 1.03))
    # The first steps through the tool's solver setup equal the existing scene setup.
    factory = FrozenRobotFactory("sharpa-recorded-10mm", dataflow="spatial", precision="fp32")
    arguments = SimpleNamespace(
        trajectory=control_path, precision="fp32", solver_factory=factory, contact_recorder=factory.measure
    )
    with wp.ScopedDevice(device):
        existing = recorded.setup(arguments)
    ours = mws.sharpa_setup(payload, [0], fixture, precision="fp32")
    for step in range(1, 6):
        target, rate, _, _ = recorded.targets(
            existing.trajectory, existing.curve, existing.mapping, step * existing.trajectory.dt
        )
        existing.control.joint_target_q.assign(target)
        existing.control.joint_target_qd.assign(rate)
        existing.solver.step(existing.state, existing.state, existing.control, dt=existing.trajectory.dt)
        ours.set_control(step)
        ours.solver.step(ours.state, ours.state, ours.control, dt=ours.dt)
        a, b = mw.state_arrays(ours.state), mw.state_arrays(existing.state)
        numeric = {n: v for n, v in a.items() if mw.STATE_CLASSES[n] != "identity"}
        test.assertIsNone(mw.first_difference(numeric, {n: b[n] for n in numeric}), f"step {step}")
        test.assertEqual(ours.solver.last_stats.linear_iterations, existing.solver.last_stats.linear_iterations)


SCENE_STEPS, REPLAY, RESET_WORLDS = 200, 5, [1]
PLAN = {"after_step": SCENE_STEPS, "worlds": RESET_WORLDS, "replay_steps": REPLAY}
# The committed world fixture of the synthetic cases: three worlds and the plan above.
FIXTURE_BLOB = json.dumps({"worlds": [{}, {}, {}], "reset_plan": PLAN}).encode()


def _record(world, state, generation, *, publication="CONVERGED", status="<Status.SUCCESS: 'success'>", det_f=0.9):
    stats = dict.fromkeys(criteria.STEP_FIELDS, "0")
    stats.update(publication=publication, status=status, min_det_f=repr(det_f))
    return {
        "world": world,
        "state": state,
        "identity": "identity",
        "force_generation": [generation],
        "stats": stats,
        "min_det_f": det_f,
    }


def _world_rows(world, tokens, edit=None, replay_steps=REPLAY):
    """Phase A and B records of one world; ``edit(phase, step, record)`` changes a record before it is counted.

    The force generation follows the solver: it counts steps, and a rolled-back step leaves the published value.
    """
    rows, step_count, published = [], 0, 0
    for phase, count in (("A", SCENE_STEPS), ("B", replay_steps)):
        for step in range(1, count + 1):
            replay = phase == "B" and world in RESET_WORLDS
            state = tokens[step] if phase == "A" or replay else f"{world}-hold-{step}"
            record = _record(world, state, 0)
            if edit is not None:
                edit(phase, step, record)
            step_count += 1
            if record["stats"]["publication"] != "HARD_FAILURE":
                published = step_count
            if record["force_generation"] == [0]:
                record["force_generation"] = [published]
            rows.append((phase, step, record))
    return rows


def _write_run(directory, worlds, rows, **receipt):
    directory.mkdir(parents=True)
    base = {
        "status": "COMPLETE",
        "scene": "sharpa-recorded-10mm",
        "worlds": worlds,
        "precision": "fp32",
        "source_sha": "c" * 40,
        "tracked_changes": False,
        "tools_sha256": {"run_multi_world.py": "t"},
        "fixture": criteria.SCENE_FIXTURES["sharpa-recorded-10mm"],
        "fixture_sha256": hashlib.sha256(FIXTURE_BLOB).hexdigest(),
        "fixture_world_count": 3,
        "input_manifest_sha256": "m",
        "scene_steps": SCENE_STEPS,
        "reset_plan": PLAN,
    }
    (directory / "run.json").write_text(json.dumps({**base, **receipt}))
    with gzip.open(directory / "steps.jsonl.gz", "wt") as log:
        for index in range(len(rows[worlds[0]])):
            phase, step, _ = rows[worlds[0]][index]
            log.write(json.dumps({"phase": phase, "step": step, "worlds": [rows[w][index][2] for w in worlds]}) + "\n")


def _write_recording(directory, *, change=None):
    """A ``run_regression`` case directory with a recording of world 0; returns its per-step state digests."""
    recording = directory / "regression-sharpa/case/recording"
    (recording / "trajectory").mkdir(parents=True)
    count = SCENE_STEPS + 1
    joint_q = np.arange(count * 3, dtype=np.float64).reshape(count, 3)
    if change is not None:
        joint_q[change] += 1.0
    chunk = recording / "trajectory/frames-000000-000200.npz"
    np.savez_compressed(
        chunk,
        **{
            "joint_q": joint_q,
            "history.config_digest": np.zeros((count, 32), dtype=np.uint8),
            "history.force_generation": np.arange(count, dtype=np.int64).reshape(count, 1),
            "frame_steps": np.arange(count),
            "frame_publication": np.array(["INITIAL"] + ["CONVERGED"] * SCENE_STEPS, dtype="U16"),
        },
    )
    index = {
        "chunks": [
            {"path": "trajectory/frames-000000-000200.npz", "sha256": hashlib.sha256(chunk.read_bytes()).hexdigest()}
        ]
    }
    (recording / "trajectory-index.json").write_text(json.dumps(index))
    receipt = {"commit": "c" * 40, "precision": "fp32", "input_manifest_sha256": "m"}
    (recording.parent / "receipt.json").write_text(json.dumps(receipt))
    return {step: row["state"] for step, row in criteria.recording_digests(recording).items()}


def _write_case(
    root,
    *,
    batch_edit=None,
    solo_edit=None,
    edit=None,
    penetration=None,
    skip_solo=(),
    batch_worlds=(0, 1, 2),
    replay_steps=REPLAY,
    recordings=1,
    recording_receipt=None,
    plan=None,
    penetration_steps=None,
    solo_copies_of_batch=(),
    **receipts,
):
    """A complete synthetic result directory: batch of three worlds, their solo runs and the world-0 recording.

    ``edit`` applies to the batch and the solo run alike (the world behaves the same in both);
    ``batch_edit`` and ``solo_edit`` to one side only. Each takes (world, phase, step, record).
    ``plan`` replaces the reset plan in every receipt; ``penetration_steps`` maps (world, step) to a
    penetration, or to ``None`` for a step without the measurement.
    """
    shared = {} if plan is None else {"reset_plan": plan}
    worlds = [0, 1, 2]
    regression = _write_recording(root)
    for extra in range(1, recordings):
        shutil.copytree(root / "regression-sharpa/case", root / f"regression-sharpa/case-{extra}")
    if recording_receipt is not None:
        receipt_path = root / "regression-sharpa/case/receipt.json"
        receipt_path.write_text(json.dumps({**json.loads(receipt_path.read_text()), **recording_receipt}))
    tokens = {
        0: regression,
        1: {s: f"1-{s}" for s in range(1, SCENE_STEPS + 1)},
        2: {s: f"2-{s}" for s in range(1, SCENE_STEPS + 1)},
    }

    def rows(world, side):
        def apply(phase, step, record):
            for change in (edit, side):
                if change is not None:
                    change(world, phase, step, record)

        return _world_rows(world, tokens[world], apply, replay_steps)

    batch_worlds = list(batch_worlds)
    _write_run(
        root / "batch",
        batch_worlds,
        {w: rows(w, batch_edit) for w in batch_worlds},
        **{**shared, **receipts.get("batch", {})},
    )
    for world in worlds:
        if world in skip_solo:
            continue
        solo = rows(world, solo_edit)
        for phase, step, record in solo:
            if record["stats"]["publication"] != "HARD_FAILURE":
                record["penetration_m"] = (penetration or {}).get(world, 1.0e-4)
                # Keys are (world, step) for phase A, or (world, phase, step).
                steps = penetration_steps or {}
                key = (world, phase, step) if (world, phase, step) in steps else (world, step)
                if key in steps and (len(key) == 3 or phase == "A"):
                    value = steps[key]
                    if value is None:
                        del record["penetration_m"]
                    else:
                        record["penetration_m"] = value
        _write_run(root / f"solo-w{world}", [world], {world: solo}, **{**shared, **receipts.get(f"solo-w{world}", {})})
    for world in solo_copies_of_batch:
        shutil.rmtree(root / f"solo-w{world}")
        shutil.copytree(root / "batch", root / f"solo-w{world}")


COMMIT = "c" * 40


def _at(world, phase, step, **change):
    """An edit that changes one record: state, identity, force generation, det F or a Stats field."""

    def edit(w, p, s, record):
        if (w, p, s) == (world, phase, step):
            for name, value in change.items():
                if name in ("state", "identity", "force_generation"):
                    record[name] = value
                elif name == "det_f":
                    record["min_det_f"], record["stats"]["min_det_f"] = value, repr(value)
                else:
                    record["stats"][name] = value

    return edit


class TestMultiWorldCriteria(unittest.TestCase):
    def _judge(self, expect, *, gates=None, judge=None, committed=None, **options):
        """Judge a synthetic case with a clean judge at the commit that ran, unless overridden."""

        def blob(commit, path):
            if commit != COMMIT:
                return None
            return criteria.GATES_PATH.read_bytes() if path.endswith("physical_gates_v2.json") else FIXTURE_BLOB

        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(criteria, "judge_identity", lambda: {"commit": COMMIT, "file_status": "", **(judge or {})})
            )
            stack.enter_context(patch.object(criteria, "committed_blob", committed or blob))
            root = Path(directory) / "fp32"
            _write_case(root, **options)
            arguments = [str(root)]
            if gates == "copy":
                copy = Path(directory) / "gates.json"
                copy.write_text(criteria.GATES_PATH.read_text())
                arguments += ["--gates", str(copy)]
            self.assertEqual(criteria.main(arguments), {"PASS": 0, "FAIL": 1, "NOT_RUN": 2}[expect])
            detail = json.loads((root / "criteria.json").read_text())
            verdict = json.loads((root / "verdict.json").read_text())
        self.assertEqual(verdict["verdict"], expect)
        return detail, verdict

    def test_complete_record_passes(self):
        detail, verdict = self._judge("PASS")
        self.assertEqual((verdict["failed"], verdict["not_run"], verdict["binding_problems"]), ([], [], []))
        self.assertTrue(verdict["judged_by"]["gates_canonical"])
        world = detail["worlds"]["1"]
        self.assertEqual((world["reset"]["reset"], world["gates"]["penetration"]), (True, "measured on the solo run"))
        self.assertEqual(detail["worlds"]["0"]["scene"]["regression_steps"], SCENE_STEPS)
        self.assertEqual(sorted(detail["worlds"]), ["0", "1", "2"])

    def test_each_violation_fails_its_condition_and_world(self):
        def stopped(world, phase, step, record):
            if world == 1 and phase == "A" and step in (10, 20, 30):
                record["stats"]["publication"] = "STOPPED_ACCEPTED"

        def stuck(world, phase, step, record):
            if world == 2 and phase == "B" and step >= 3:
                record["force_generation"] = [SCENE_STEPS + 2]

        overflow = "<Status.CONTACT_OVERFLOW: 'contact_overflow'>"
        nan = float("nan")
        cases = {
            # A hard failure fails the gates only: the generation skips the rolled-back step, as in the solver.
            "hard failure": ({"edit": _at(2, "A", 50, publication="HARD_FAILURE")}, ["world 2: gates"]),
            "hard failure in the batch only": (
                {"batch_edit": _at(2, "A", 50, publication="HARD_FAILURE")},
                ["world 2: gates", "world 2: solo"],
            ),
            "stopped above one percent": ({"edit": stopped}, ["world 1: gates"]),
            "det F": ({"edit": _at(0, "A", 5, det_f=0.15)}, ["world 0: gates"]),
            "det F not measured": ({"edit": _at(0, "A", 5, det_f=nan)}, ["world 0: gates"]),
            "penetration": ({"penetration": {1: 0.003}}, ["world 1: gates"]),
            # One unmeasured step among measured ones: max() would skip the NaN and pass.
            "penetration not finite on one step": ({"penetration_steps": {(1, 77): nan}}, ["world 1: gates"]),
            "penetration missing on one step": ({"penetration_steps": {(1, 77): None}}, ["world 1: gates"]),
            "differs from solo": ({"batch_edit": _at(2, "A", 7, state="other")}, ["world 2: gates", "world 2: solo"]),
            "iteration count differs from solo": (
                {"batch_edit": _at(2, "A", 12, linear_iterations="7")},
                ["world 2: gates", "world 2: solo"],
            ),
            # The gates cover phase B: a held world (2) and a reset world (1) are judged there too.
            "hard failure of a held world in phase B": (
                {"edit": _at(2, "B", 2, publication="HARD_FAILURE")},
                ["world 2: gates"],
            ),
            "det F in phase B": ({"edit": _at(2, "B", 4, det_f=0.15)}, ["world 2: gates"]),
            "penetration in phase B": ({"penetration_steps": {(2, "B", 3): 0.003}}, ["world 2: gates"]),
            "penetration not measured in phase B": ({"penetration_steps": {(1, "B", 1): None}}, ["world 1: gates"]),
            "replay differs": ({"edit": _at(1, "B", 3, state="other")}, ["world 1: reset"]),
            "identity changes inside the run": ({"edit": _at(1, "B", 3, identity="other")}, ["world 1: reset"]),
            "generation stuck": ({"edit": stuck}, ["world 2: reset"]),
            "generation advances on a rolled-back step": (
                {"edit": _at(2, "A", 50, publication="HARD_FAILURE", force_generation=[50])},
                ["world 2: gates", "world 2: reset"],
            ),
            "overflow": ({"edit": _at(1, "A", 9, status=overflow)}, ["world 1: scene"]),
            "recording differs": ({"solo_edit": _at(0, "A", 40, state="other")}, None),
        }
        for label, (options, expected) in cases.items():
            with self.subTest(label=label):
                _, verdict = self._judge("FAIL", **options)
                if expected is not None:
                    self.assertEqual(verdict["failed"], expected)
                else:
                    self.assertIn("world 0: scene", verdict["failed"])
        detail, _ = self._judge("FAIL", batch_edit=_at(2, "A", 7, state="other"))
        self.assertEqual(detail["worlds"]["2"]["gates"]["penetration"], "not established")
        self.assertEqual(detail["worlds"]["2"]["gates"]["failures"], ["penetration"])
        self.assertEqual(detail["worlds"]["2"]["solo"]["first_step"], 7)

        # Stopped steps count over both phases: 2 of 205 is within one percent, 3 of 205 is not.
        def stopped_in_both(extra):
            def edit(world, phase, step, record):
                if world == 2 and (phase, step) in {("A", 10), ("B", 2), *extra}:
                    record["stats"]["publication"] = "STOPPED_ACCEPTED"

            return edit

        detail, _ = self._judge("PASS", edit=stopped_in_both(()))
        gates = detail["worlds"]["2"]["gates"]
        self.assertEqual((gates["planned_steps"], gates["counts"]["STOPPED_ACCEPTED"]), (SCENE_STEPS + REPLAY, 2))
        self.assertEqual(gates["counts_by_phase"]["B"]["STOPPED_ACCEPTED"], 1)
        _, verdict = self._judge("FAIL", edit=stopped_in_both({("B", 4)}))
        self.assertEqual(verdict["failed"], ["world 2: gates"])
        detail, _ = self._judge("FAIL", edit=_at(0, "A", 5, det_f=nan))
        self.assertEqual(detail["worlds"]["0"]["gates"]["failures"], ["det_f"])
        self.assertIsNone(detail["worlds"]["0"]["gates"]["minimum_det_f"])
        # A record without the force generation is malformed, not equal.
        with self.assertRaises(KeyError), tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "fp32"
            _write_case(root, edit=lambda w, p, s, record: record.pop("force_generation", None))
            criteria.evaluate(root)

    def test_incomplete_or_unbound_records_do_not_pass(self):
        short = {**PLAN, "replay_steps": REPLAY - 2}
        cases = {
            "copied gates": ({"gates": "copy"}, "gates are not the repository's frozen file"),
            "gates edited after the run": (
                {"committed": lambda commit, path: b"{}" if path.endswith("physical_gates_v2.json") else FIXTURE_BLOB},
                "gates differ from the file committed at the commit that ran",
            ),
            # Every run agrees on a shorter replay than the committed fixture plans.
            "private reset plan": (
                {"plan": short, "replay_steps": REPLAY - 2},
                "the reset plan is not the plan of the committed world fixture",
            ),
            "solo run is a copy of the batch": (
                {"solo_copies_of_batch": (1,)},
                "solo-w1 holds worlds [0, 1, 2], not world 1 alone",
            ),
            "recording of other inputs": (
                {"recording_receipt": {"input_manifest_sha256": "x"}},
                "the regression recording used other frozen inputs",
            ),
            "solo run of other inputs": (
                {"solo-w2": {"input_manifest_sha256": "x"}},
                "solo-w2 differs from the batch in input_manifest_sha256",
            ),
            "modified judge": (
                {"judge": {"file_status": " M scripts/monolithic_reference/multi_world_criteria.py"}},
                "the judge or its inputs have uncommitted changes",
            ),
            "judge at another commit": ({"judge": {"commit": "d" * 40}}, "the judge is not at the commit that ran"),
            "private fixture": (
                {"batch": {"fixture": "/tmp/fixture.json"}},
                "the run did not use the scene's committed world fixture",
            ),
            "fixture edited": (
                {"batch": {"fixture_sha256": "g"}},
                "the world fixture differs from the file committed at the commit that ran",
            ),
            "one world as a batch": (
                {"batch_worlds": (0,), "skip_solo": (1, 2)},
                "the batch holds worlds [0], not all 3 worlds of the fixture",
            ),
            # Receipt and batch agree on two worlds; only the committed fixture knows there are three.
            "batch and receipt agree on fewer worlds": (
                {"batch_worlds": (0, 1), "skip_solo": (2,), "batch": {"fixture_world_count": 2}},
                "the batch holds worlds [0, 1], not all 3 worlds of the fixture",
            ),
            "batch without the input manifest": (
                {
                    "batch": {"input_manifest_sha256": None},
                    **{f"solo-w{w}": {"input_manifest_sha256": None} for w in range(3)},
                    "recording_receipt": {"input_manifest_sha256": None},
                },
                "the batch did not record the frozen input manifest",
            ),
            "batch without a reset world": (
                {"batch_worlds": (0, 2)},
                "the batch lacks worlds of the reset plan",
            ),
            "partial batch": ({"batch": {"status": "PARTIAL"}}, "batch is PARTIAL"),
            "other commit": ({"solo-w1": {"source_sha": "d" * 40}}, "solo-w1 differs from the batch in source_sha"),
            "tracked changes": ({"solo-w2": {"tracked_changes": True}}, "solo-w2 ran with tracked changes"),
            "other precision": ({"solo-w0": {"precision": "fp64"}}, "solo-w0 differs from the batch in precision"),
            "recording of another commit": (
                {"recording_receipt": {"commit": "d" * 40}},
                "the regression recording is from another commit or precision",
            ),
            "recording of another precision": (
                {"recording_receipt": {"precision": "fp64"}},
                "the regression recording is from another commit or precision",
            ),
            "two recordings": ({"recordings": 2}, "more than one regression recording"),
        }
        for label, (options, problem) in cases.items():
            with self.subTest(label=label):
                _, verdict = self._judge("NOT_RUN", **options)
                self.assertEqual(verdict["failed"], [])
                self.assertIn(problem, verdict["binding_problems"])
        # A solo record of an earlier recorder, without the newer keys: unbound, not an exception.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "fp32"
            _write_case(root)
            path = root / "solo-w1/run.json"
            old = json.loads(path.read_text())
            del old["input_manifest_sha256"], old["fixture"]
            path.write_text(json.dumps(old))
            with (
                patch.object(criteria, "judge_identity", lambda: {"commit": COMMIT, "file_status": ""}),
                patch.object(
                    criteria,
                    "committed_blob",
                    lambda c, p: FIXTURE_BLOB if "sharpa" in p else criteria.GATES_PATH.read_bytes(),
                ),
            ):
                _, verdict = criteria.evaluate(root)
            self.assertEqual(verdict["verdict"], "NOT_RUN")
            self.assertIn("solo-w1 differs from the batch in input_manifest_sha256", verdict["binding_problems"])
            self.assertIn("solo-w1 differs from the batch in fixture", verdict["binding_problems"])
        # The reset must follow the complete scene.
        receipt = {
            "source_sha": COMMIT,
            "scene": "sharpa-recorded-10mm",
            "worlds": [0, 1, 2],
            "fixture": criteria.SCENE_FIXTURES["sharpa-recorded-10mm"],
            "fixture_sha256": hashlib.sha256(FIXTURE_BLOB).hexdigest(),
            "fixture_world_count": 3,
            "reset_plan": PLAN,
            "scene_steps": SCENE_STEPS,
        }
        judge = {"commit": COMMIT, "file_status": ""}
        blob = lambda c, p: FIXTURE_BLOB if "sharpa" in p else criteria.GATES_PATH.read_bytes()  # noqa: E731
        with patch.object(criteria, "committed_blob", blob):
            self.assertEqual(criteria.binding_problems(receipt, judge, criteria.GATES_PATH), [])
            shorter = criteria.binding_problems({**receipt, "scene_steps": SCENE_STEPS - 1}, judge, criteria.GATES_PATH)
        self.assertEqual(shorter, ["the reset does not follow the complete scene"])
        _, verdict = self._judge("NOT_RUN", skip_solo=(2,))
        self.assertEqual((verdict["failed"], verdict["not_run"]), ([], ["world 2: gates", "world 2: solo"]))
        # A phase B shorter than planned: the replay has no verdict, and the run is incomplete,
        # which the frozen recipe counts as a failed gate.
        detail, verdict = self._judge("FAIL", replay_steps=REPLAY - 2)
        self.assertEqual(verdict["not_run"], [f"world {w}: reset" for w in range(3)])
        self.assertEqual(verdict["failed"], [f"world {w}: gates" for w in range(3)])
        self.assertEqual(detail["worlds"]["0"]["gates"]["failures"], ["complete"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "fp32"
            _write_case(root)
            shutil.rmtree(root / "regression-sharpa")
            with (
                patch.object(criteria, "judge_identity", lambda: {"commit": COMMIT, "file_status": ""}),
                patch.object(criteria, "committed_blob", lambda commit, path: None),
            ):
                _, verdict = criteria.evaluate(root)
            self.assertEqual((verdict["verdict"], verdict["not_run"]), ("NOT_RUN", ["world 0: scene"]))
            self.assertIn("gates differ from the file committed at the commit that ran", verdict["binding_problems"])
            _, verdict = criteria.evaluate(Path(directory))
            self.assertEqual(verdict["verdict"], "NOT_RUN")

    def test_identity_arrays_are_reported_not_judged(self):
        def identity(world, phase, step, record):
            record["identity"] = "batch-identity"

        detail, _ = self._judge("PASS", batch_edit=identity)
        self.assertFalse(detail["worlds"]["1"]["solo"]["identity_arrays_equal"])

    def test_judge_reads_this_checkout(self):
        """The unpatched binding helpers: the judge's commit, and a committed file's digest."""
        identity = criteria.judge_identity()
        self.assertRegex(identity["commit"], "^[0-9a-f]{40}$")
        self.assertIsNotNone(identity["file_status"])
        relative = str(criteria.GATES_PATH.relative_to(criteria.SOURCE))
        committed = criteria.committed_blob(identity["commit"], relative)
        if "physical_gates_v2.json" not in identity["file_status"]:
            self.assertEqual(committed, criteria.GATES_PATH.read_bytes())
        self.assertIsNone(criteria.committed_blob("0" * 40, relative))
        self.assertIsNone(criteria.committed_blob(identity["commit"], "no/such/file"))
        # The committed Sharpa fixture is what the binding reads: eight worlds and their reset plan.
        fixture = json.loads(
            criteria.committed_blob(identity["commit"], criteria.SCENE_FIXTURES["sharpa-recorded-10mm"])
        )
        if "multi_world_sharpa_v1.json" not in identity["file_status"]:
            self.assertEqual(fixture, mws.load_sharpa_fixture(FIXTURE))


class TestMultiWorldTooling(unittest.TestCase):
    def test_first_difference_locates_one_bit(self):
        a = {"x": np.arange(12, dtype=np.float32).reshape(3, 4), "n": np.array([1, 2], dtype=np.int32)}
        b = {name: value.copy() for name, value in a.items()}
        self.assertIsNone(mw.first_difference(a, b))
        b["x"].view(np.uint32)[2, 1] ^= np.uint32(1 << 7)
        found = mw.first_difference(a, b)
        self.assertEqual(
            (found["field"], found["reason"], found["index"], found["differing_elements"]), ("x", "value", [2, 1], 1)
        )
        self.assertEqual(found["differing_bits_first"], 1)
        # Raw bytes: signed zeros differ, equal NaN payloads do not.
        self.assertIsNotNone(mw.first_difference({"z": np.array([0.0])}, {"z": np.array([-0.0])}))
        self.assertIsNone(mw.first_difference({"z": np.array([np.nan])}, {"z": np.array([np.nan])}))
        self.assertEqual(mw.first_difference({"x": a["x"]}, {"x": a["x"].astype(np.float64)})["reason"], "layout")
        self.assertEqual(mw.first_difference({"x": a["x"]}, {"x": a["x"][:2]})["reason"], "layout")
        self.assertEqual(mw.first_difference(a, {"x": a["x"]}), {"field": "n", "reason": "missing", "present": "a"})

    def test_sharpa_fixture(self):
        fixture = mws.load_sharpa_fixture(FIXTURE)
        self.assertEqual(len(fixture["worlds"]), 8)
        for world in fixture["worlds"]:
            # Stage PRD: offsets of at most 1 mm in the table plane, shear modulus within 5 percent.
            self.assertLessEqual(float(np.linalg.norm(world["cube_offset_m"])), 1.0e-3 + 1e-12)
            self.assertLessEqual(abs(world["shear_modulus_scale"] - 1.0), 0.05 + 1e-12)
        self.assertEqual(len({json.dumps(w, sort_keys=True) for w in fixture["worlds"][1:]}), 7)
        plan = runner.load_reset_plan(FIXTURE, len(fixture["worlds"]))
        self.assertEqual(plan, fixture["reset_plan"])
        good = json.loads(FIXTURE.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            for label, change in (
                ("schema", lambda f: f.update(schema="other")),
                ("world 0", lambda f: f["worlds"][0].update(shear_modulus_scale=1.01)),
                ("scale", lambda f: f["worlds"][2].update(shear_modulus_scale=0.0)),
                ("offset", lambda f: f["worlds"][2].update(cube_offset_m=[0.0])),
                ("plan world", lambda f: f["reset_plan"].update(worlds=[1, 8])),
                ("plan duplicate", lambda f: f["reset_plan"].update(worlds=[1, 1])),
                ("plan steps", lambda f: f["reset_plan"].update(replay_steps=0)),
            ):
                broken = json.loads(json.dumps(good))
                change(broken)
                path.write_text(json.dumps(broken))
                with self.subTest(label=label), self.assertRaises(ValueError):
                    mws.load_sharpa_fixture(path)
            path.write_text(json.dumps({"worlds": good["worlds"]}))
            with self.assertRaisesRegex(ValueError, "no reset_plan"):
                runner.load_reset_plan(path, 8)

    def test_runner_rejects_inconsistent_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            base = ["--scene", "small-basic", "--precision", "fp64", "--device", "cpu"]
            with self.assertRaisesRegex(ValueError, "single-world run"):
                runner.main([*base, "--worlds", "2", "--world-index", "1", "--output", f"{directory}/a"])
            with self.assertRaisesRegex(ValueError, "positive"):
                runner.main([*base, "--worlds", "0", "--output", f"{directory}/b"])
            with self.assertRaisesRegex(NotImplementedError, "multi-world"):
                runner.main([*base, "--worlds", "2", "--output", f"{directory}/c"])
            sharpa = ["--scene", "sharpa-recorded-10mm", "--worlds", "1", "--device", "cuda:0"]
            with self.assertRaisesRegex(ValueError, "world fixture"):
                runner.main([*sharpa, "--output", f"{directory}/d"])
            # The Sharpa reset plan is the fixture's: a second file cannot replace it.
            other = Path(directory) / "plan.json"
            other.write_text(json.dumps({"reset_plan": {"after_step": 8667, "worlds": [0], "replay_steps": 1}}))
            with self.assertRaisesRegex(ValueError, "give one file"):
                runner.main(
                    [*sharpa, "--fixture", str(FIXTURE), "--reset-plan", str(other), "--output", f"{directory}/e"]
                )

    def test_trace_comparisons(self):
        def record(state, arrays, captures=0, stats=None):
            return {
                "state": state,
                "forces": "f",
                "stats": stats or {"nonlinear_iterations": "2", "publication": "CONVERGED"},
                "arrays": arrays,
                "graph_captures": captures,
                "error": None,
            }

        def report(records):
            return {"scenes": {"s/cpu/fp64/graph0": {"status": "TRACED", "records": records}}}

        base = report([record("a", {"joint_q": "1", "config_digest": "d"}, 1)])
        self.assertEqual(trace.compare(base, base)["s/cpu/fp64/graph0"]["verdict"], "IDENTICAL")
        # Identical state and counters with a different number of graph captures: reported apart.
        recaptured = trace.compare(base, report([record("a", {"joint_q": "1", "config_digest": "d"}, 3)]))
        verdict = recaptured["s/cpu/fp64/graph0"]
        self.assertEqual((verdict["verdict"], verdict["graph_captures"]["verdict"]), ("IDENTICAL", "DIFFERENT"))
        changed = trace.compare(base, report([record("b", {"joint_q": "2", "config_digest": "d"}, 1)]))
        verdict = changed["s/cpu/fp64/graph0"]
        self.assertEqual((verdict["verdict"], verdict["first_step"], verdict["arrays"]), ("DIFFERENT", 0, ["joint_q"]))
        slower = record("a", {"joint_q": "1", "config_digest": "d"}, 1, {"nonlinear_iterations": "3"})
        verdict = trace.compare(base, report([slower]))["s/cpu/fp64/graph0"]
        self.assertEqual((verdict["verdict"], verdict["stats"]), ("DIFFERENT", ["nonlinear_iterations"]))

        def forms(first, second):
            return {
                "scenes": {
                    "small-basic-world0/cpu/fp64/graph0": {"status": "TRACED", "records": [first]},
                    "small-basic-global/cpu/fp64/graph0": {"status": "TRACED", "records": [second]},
                }
            }

        key = "small-basic-world0/cpu/fp64/graph0 vs small-basic-global/cpu/fp64/graph0"
        same = trace.compare_forms(
            forms(
                record("a", {"joint_q": "1", "config_digest": "d"}), record("b", {"joint_q": "1", "config_digest": "e"})
            )
        )
        self.assertEqual(
            (same[key]["verdict"], same[key]["identity_arrays"]), ("IDENTICAL_EXCEPT_IDENTITY", ["config_digest"])
        )
        other = trace.compare_forms(
            forms(
                record("a", {"joint_q": "1", "config_digest": "d"}), record("b", {"joint_q": "2", "config_digest": "d"})
            )
        )
        self.assertEqual((other[key]["verdict"], other[key]["arrays"]), ("DIFFERENT", ["joint_q"]))
        # Two forms that raise alike on a step agree on every digest and prove nothing.
        failing = record("a", {"joint_q": "1", "config_digest": "d"})
        failing["error"] = "RuntimeError: same failure"
        self.assertEqual(trace.compare_forms(forms(failing, dict(failing)))[key]["verdict"], "ERRORS")
        # Only a trace in which every scene ran and no step raised is a baseline.
        good = forms(record("a", {"joint_q": "1"}), record("a", {"joint_q": "1"}))
        self.assertTrue(trace.is_baseline(good))
        self.assertFalse(trace.is_baseline(forms(failing, record("a", {"joint_q": "1"}))))
        self.assertFalse(trace.is_baseline({"scenes": {"s": {"status": "NOT_RUN", "error": "no device"}}}))
        self.assertFalse(trace.is_baseline({"scenes": {"s": {"status": "TRACED", "records": []}}}))
        self.assertFalse(trace.is_baseline({"scenes": {}}))
        missing = forms(record("a", {"joint_q": "1"}), record("a", {"joint_q": "1"}))
        del missing["scenes"]["small-basic-global/cpu/fp64/graph0"]
        self.assertEqual(trace.compare_forms(missing)[key]["verdict"], "MISSING")


devices = get_test_devices()
for _test in (
    test_replicated_worlds_are_contiguous_copies,
    test_extracted_world_equals_the_world_built_alone,
    test_inhomogeneous_or_unowned_entities_are_rejected,
    test_state_arrays_have_element_classes,
    test_single_world_forms_step_identically,
    test_reset_replays_the_first_steps,
    test_floating_tree_is_in_contact,
    test_force_generation_across_a_rollback,
    test_checkpoint_world_extraction,
    test_small_scene_structure,
):
    add_function_test(TestMultiWorldTooling, _test.__name__, _test, devices=devices)
# The recorder prints its receipt.
add_function_test(
    TestMultiWorldTooling,
    test_recorder_small_scene.__name__,
    test_recorder_small_scene,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestMultiWorldTooling,
    test_sharpa_single_world_matches_recorded_scene.__name__,
    test_sharpa_single_world_matches_recorded_scene,
    devices=get_cuda_test_devices(),
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
