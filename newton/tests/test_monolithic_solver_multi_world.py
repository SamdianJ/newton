# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that a solver of several worlds steps every world as a solver of that world alone does."""

import gc
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import floating, inspection, iteration, iteration_device
from newton._src.solvers.monolithic.contact import ContactStatus
from newton._src.solvers.monolithic.linear_types import MonolithicLinearStatus
from newton._src.solvers.monolithic.solver_types import _StepFailure
from newton._src.solvers.monolithic.step_control import PHASES
from newton.tests import test_monolithic_solver_predictor_fallback as fallback
from newton.tests import test_monolithic_tet_multibody as tet
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

PRECISIONS = ("fp64", "fp32")


def world_slices(solver, state):
    """The bytes of every state array, world by world: ``{name: [bytes of world 0, ...]}``.

    Arrays that describe the whole batch (schema, layout identity) are left out.
    """
    states = solver._states
    slices = {}
    for name, array, _, element_class in states.copy_fields(state, state):
        if element_class in (None, "batch") or not array.size:
            continue
        values = array.numpy()
        world = states.worlds.world(element_class).numpy()
        slices[name] = [values[world == index].tobytes() for index in range(states.worlds.count)]
    return slices


def run(
    device,
    kind,
    worlds,
    precision,
    steps,
    *,
    graph=False,
    spoil=None,
    in_place=True,
    edit=None,
    disturb=None,
    disturb_out=None,
    prepare=None,
    schedule=None,
    start=None,
    **options,
):
    """Step the listed worlds together; return the solver, the final state and a record of every step.

    ``spoil(step, control)`` may change the control of a step after it is
    set. The state is stepped in place, or, without ``in_place``, into a
    second state that takes its turn as the input of the next step. A step's
    record holds the slices of the output state before and after it, the
    step's Stats and, for several worlds, what became of each world.
    ``edit(model)`` may change the Model before the solver is built,
    ``prepare(solver)`` the solver before its first step,
    ``disturb(step, state)`` the incoming state of a step and
    ``disturb_out(step, out)`` the output state of a step that is not in
    place. ``schedule(step)`` names the step whose control a step applies.
    ``start(solver, state)`` may change the state the first step starts from.
    """
    # A solver holds its contact storage (gigabytes for a few worlds of the scenes with shape contact) in
    # reference cycles: collect the solvers of earlier runs before the next one allocates.
    gc.collect()
    model = mws.build_model(kind, worlds, device=device)
    if edit is not None:
        edit(model)
    solver = mws.make_solver(model, kind, precision=precision, use_cuda_graph=graph, **options)
    state, out = solver.create_state(dt=mws.DT), solver.create_state(dt=mws.DT)
    control = solver.create_control()
    if prepare is not None:
        prepare(solver)
    if start is not None:
        start(solver, state)
    records = []
    for step in range(steps):
        mws.set_control(control, kind, worlds, step if schedule is None else schedule(step))
        if spoil is not None:
            spoil(step, control)
        if in_place:
            out = state
        if disturb is not None:
            disturb(step, state)
        if disturb_out is not None and not in_place:
            disturb_out(step, out)
        before = world_slices(solver, out)
        solver.step(state, out, control, None, mws.DT)
        state, out = out, state
        stats = solver.last_stats
        records.append(
            {
                "before": before,
                "after": world_slices(solver, state),
                "stats": stats,
                "worlds": stats.variational.get("worlds"),
                # The device record of the step, one entry per world.
                "entries": solver.read_world_results().copy(),
            }
        )
    return solver, state, records


def modes(device):
    """Direct execution everywhere; the captured graphs as well on CUDA."""
    return (False, True) if device.is_cuda else (False,)


def assert_as_alone(test, batch, alone, world, label):
    """Every step of world ``world`` of the batch is the step of that world alone, bit for bit."""
    for step, (mine, single) in enumerate(zip(batch, alone, strict=True)):
        stats = single["stats"]
        outcome = mine["worlds"][world]
        if (outcome["status"], outcome["published"]) != (stats.status.value, not stats.rolled_back):
            test.fail(f"{label}: step {step}: {outcome} in the batch, {stats.status.value} alone")
        for name, values in mine["after"].items():
            if values[world] != single["after"][name][0]:
                test.fail(f"{label}: step {step}: {name} differs from the world alone")
        # The world's entry of the record: its conclusion and its own counters, as alone.
        entry, expected = mine["entries"][world], single["entries"][0]
        for name in entry.dtype.names:
            if entry[name].tobytes() != expected[name].tobytes():
                test.fail(f"{label}: step {step}: record field {name} is {entry[name]}, alone {expected[name]}")


def test_worlds_step_as_alone(test, device):
    """Each world of a batch is, at every step, what a solver of that world alone publishes.

    The worlds have their own parameters, initial states and controls, stand
    at different places of the batch and need different numbers of Newton
    iterations; none of that reaches another world.
    """
    # Steps of each scene: enough for its worlds to need different numbers of iterations. The scene with a
    # tet and contact separates them once contact sets in (worlds 0, 1 and 2 at step 22 in FP64 and at step
    # 24 in FP32, on CPU); the floating scene at once. The hull and the ball of the convex scene fall freely
    # until they touch, and the worlds, which differ in mass alone, are then the same problem in FP32: their
    # states part at step 9.
    steps = {"basic": 26, "floating": 8, "capsule": 8, "convex": 14}
    kinds = ("basic", "floating", "capsule") + (("convex",) if device.is_cuda else ())
    for kind in kinds:
        # Five worlds of the scene whose solver is small in memory.
        batches = ((0, 1), (2, 0, 1), *(((4, 1, 3, 0, 2),) if kind == "basic" else ()))
        for precision in PRECISIONS:
            for graph in modes(device):
                count = steps[kind]
                alone = {
                    world: run(device, kind, [world], precision, count, graph=graph)[2]
                    for world in sorted({world for batch in batches for world in batch})
                }
                for worlds in batches:
                    _, _, records = run(device, kind, list(worlds), precision, count, graph=graph)
                    label = f"{kind} {precision} graph={graph} worlds={worlds}"
                    if kind == "floating" and precision == PRECISIONS[0] and not graph:
                        # Stepping into a second state gives the same states as stepping in place.
                        two = run(device, kind, list(worlds), precision, count, in_place=False)[2]
                        with test.subTest(kind=kind, precision=precision, worlds=worlds, check="two states"):
                            test.assertTrue(all(a["after"] == b["after"] for a, b in zip(two, records, strict=True)))
                    with test.subTest(kind=kind, precision=precision, graph=graph, worlds=worlds):
                        for place, world in enumerate(worlds):
                            assert_as_alone(test, records, alone[world], place, f"{label} world {world}")
                        # The batch converges when every world does; its counters are the worlds' sums.
                        for step, record in enumerate(records):
                            singles = [alone[world][step]["stats"] for world in worlds]
                            stats = record["stats"]
                            test.assertEqual(stats.converged, all(each.converged for each in singles), (label, step))
                            for name in ("nonlinear_iterations", "line_search_iterations", "linear_iterations"):
                                total = sum(getattr(each, name) for each in singles)
                                test.assertEqual(getattr(stats, name), total, (label, step, name))
                            counts = stats.variational["world_status_counts"]
                            test.assertEqual(sum(counts.values()), len(worlds))
                            # Each world's entry carries its own largest ratio and its own contacts.
                            for place, each in enumerate(singles):
                                entry = record["entries"][place]
                                test.assertEqual(float(entry["convergence_ratio"]), each.convergence_ratio)
                        if kind == "basic":
                            used = [record["entries"]["contact_used"].tolist() for record in records]
                            test.assertTrue(any(min(row) > 0 for row in used), label)
                # The fixture: no two worlds are the same problem.
                finals = [alone[world][-1]["after"] for world in sorted(alone)]
                test.assertTrue(all(a != b for k, a in enumerate(finals) for b in finals[:k]), (kind, precision))
                if kind in ("basic", "floating"):
                    # The fixture separates the worlds: at some step they need different numbers of iterations.
                    counts = {
                        tuple(alone[world][step]["stats"].nonlinear_iterations for world in batches[1])
                        for step in range(count)
                    }
                    test.assertTrue(any(len(set(each)) > 1 for each in counts), (kind, precision, counts))


def test_start_from_a_reset_state(test, device):
    """Worlds that start from a state the caller wrote and reset step as alone from the first step on.

    The solver makes its own states in the first step; none of them may
    stand in for what the caller's state holds.
    """
    kind, worlds, steps = "floating", (2, 0, 1), 4

    def started(listed):
        def start(solver, state):
            values = state.joint_q.numpy().copy()
            size = len(values) // len(listed)
            for place, world in enumerate(listed):
                # The first hinge of the world's tree, by an angle of its own.
                values[place * size + 7] += 0.004 * (world + 1)
            state.joint_q.assign(values)
            solver.reset_state(state, dt=mws.DT)

        return start

    for precision in PRECISIONS:
        plain = run(device, kind, [worlds[0]], precision, 1)[2]
        alone = {world: run(device, kind, [world], precision, steps, start=started([world]))[2] for world in worlds}
        _, _, records = run(device, kind, list(worlds), precision, steps, start=started(worlds))
        with test.subTest(precision=precision):
            # The fixture: the start differs from the Model's initial state.
            test.assertTrue(plain[0]["after"] != alone[worlds[0]][0]["after"])
            for place, world in enumerate(worlds):
                assert_as_alone(test, records, alone[world], place, f"{precision} world {world}")


def test_batch_failures(test, device):
    """A state of another configuration raises for the batch, and a failure of the batch rolls every world back."""
    kind, worlds, bad_step = "basic", (0, 1, 2), 1
    count = len(worlds)
    for precision in PRECISIONS:
        # What no single world can be blamed for raises, as with one world, and nothing is written.
        for name, value, message in (
            ("config_digest", 255, "Incompatible articulation state configuration"),
            ("schema_version", 0, "Invalid articulation state version/validity"),
        ):
            for listed in ([worlds[0]], list(worlds)):
                solver, state, _ = run(device, kind, listed, precision, 1)
                array = getattr(state._monolithic_coupled, name)
                values = array.numpy().copy()
                values[0] = value
                array.assign(values)
                before = world_slices(solver, state)
                control = solver.create_control()
                with test.subTest(precision=precision, field=name, worlds=len(listed)):
                    with test.assertRaisesRegex(ValueError, message):
                        solver.step(state, state, control, None, mws.DT)
                    test.assertTrue(world_slices(solver, state) == before)
        # A failure of the candidate refresh is the batch's: no world is published, each with that failure.
        armed = [False]

        def prepare(solver, armed=armed):
            original = solver._refresh_candidates

            def refresh():
                if armed[0]:
                    raise _StepFailure(solver.Status.NONFINITE, "injected refresh failure")
                return original()

            solver._refresh_candidates = refresh

        def spoil(step, control, armed=armed):
            armed[0] = step == bad_step

        solver, _, records = run(device, kind, list(worlds), precision, bad_step + 2, prepare=prepare, spoil=spoil)
        record = records[bad_step]
        with test.subTest(precision=precision, check="refresh"):
            stats = record["stats"]
            test.assertEqual((stats.status, stats.rolled_back), (solver.Status.NONFINITE, True))
            expected = {
                "status": "nonfinite",
                "failure": "injected refresh failure",
                "phase": "refresh",
                "published": False,
            }
            test.assertEqual(list(record["worlds"]), [expected] * count)
            test.assertTrue(record["after"] == record["before"])
            entries = record["entries"]
            test.assertEqual(entries["status"].tolist(), [list(solver.Status).index(solver.Status.NONFINITE)] * count)
            test.assertEqual(entries["phase"].tolist(), [PHASES.index("refresh")] * count)
            test.assertEqual(entries["published"].tolist(), [0] * count)
            # The step after publishes every world again.
            test.assertTrue(all(world["published"] for world in records[bad_step + 1]["worlds"]))


def test_refused_world_is_rolled_back(test, device):
    """A control that is not finite fails the step of its world alone; one world alone raises."""
    kind, worlds, bad_step = "floating", (0, 1, 2), 2
    for precision, in_place in ((PRECISIONS[0], True), (PRECISIONS[1], True), (PRECISIONS[0], False)):
        alone = {world: run(device, kind, [world], precision, bad_step + 1)[2] for world in worlds}
        for place in range(len(worlds)):

            def spoil(step, control, place=place):
                if step == bad_step:
                    values = control.joint_f.numpy().copy()
                    values[place * (len(values) // len(worlds))] = np.nan
                    control.joint_f.assign(values)

            solver, _, records = run(
                device, kind, list(worlds), precision, bad_step + 2, spoil=spoil, in_place=in_place
            )
            record = records[bad_step]
            stats = record["stats"]
            with test.subTest(precision=precision, place=place, in_place=in_place):
                # The batch reports its worst world; the world itself says what failed and where.
                test.assertEqual(
                    (stats.status, stats.converged, stats.rolled_back), (solver.Status.NONFINITE, False, True)
                )
                test.assertEqual(stats.failure_reason, "Invalid articulation control: joint_f")
                outcome = record["worlds"][place]
                test.assertEqual(
                    outcome,
                    {
                        "status": "nonfinite",
                        "failure": "Invalid articulation control: joint_f",
                        "phase": "input",
                        "published": False,
                    },
                )
                for name, values in record["after"].items():
                    # The refused world keeps what the output state held before the step (stepped in place,
                    # the state the step started from); the others step as alone.
                    test.assertTrue(values[place] == record["before"][name][place], name)
                    for other, world in enumerate(worlds):
                        if other != place:
                            test.assertTrue(values[other] == alone[world][bad_step]["after"][name][0], (name, other))
                for other in range(len(worlds)):
                    if other != place:
                        test.assertEqual(
                            (record["worlds"][other]["status"], record["worlds"][other]["published"]),
                            ("success", True),
                        )
                # The device record of the refused step: the world's entry says so, the others' are as alone.
                entries = record["entries"]
                test.assertEqual(
                    (int(entries["status"][place]), int(entries["phase"][place]), int(entries["published"][place])),
                    (list(solver.Status).index(solver.Status.NONFINITE), PHASES.index("input"), 0),
                )
                for other, world in enumerate(worlds):
                    if other != place:
                        expected = alone[world][bad_step]["entries"][0]
                        for name in entries.dtype.names:
                            test.assertEqual(entries[name][other].tobytes(), expected[name].tobytes(), (name, other))
                # The step after, with a clean control, publishes every world again.
                test.assertTrue(all(world["published"] for world in records[bad_step + 1]["worlds"]))
        # The device record of the step: one entry per world.
        entries = solver._control.read()
        with test.subTest(precision=precision, in_place=in_place, check="record"):
            test.assertEqual(entries["published"].tolist(), [1] * len(worlds))
            test.assertEqual(entries["phase"].tolist(), [PHASES.index("none")] * len(worlds))

        def spoil_single(step, control):
            values = control.joint_f.numpy().copy()
            values[0] = np.nan
            control.joint_f.assign(values)

        with test.subTest(precision=precision, in_place=in_place, check="one world raises"):
            with test.assertRaisesRegex(ValueError, "Invalid articulation control: joint_f"):
                run(device, kind, [0], precision, 1, spoil=spoil_single)


def _spoiled(field, place, count, when):
    """Return the state disturbance that puts a NaN into ``field`` of the world at ``place`` at step ``when``."""

    def disturb(step, state):
        if step == when:
            array = getattr(state, field)
            values = array.numpy().copy()
            values[place * (len(values) // count)] = np.nan
            array.assign(values)

    return disturb


def test_refused_state_is_rolled_back(test, device):
    """A world whose incoming state is not finite is refused alone, also where the worlds share the contact query.

    The first step of a solver included: its own states and the contact
    query are then built with the refused world in them.
    """
    worlds = (0, 1, 2)
    count = len(worlds)
    # (scene, field, message, step of the disturbance)
    cases = (
        ("floating", "joint_q", "Nonfinite articulation state: joint_q", 1),
        ("basic", "particle_q", "Nonfinite articulation state: particle_q", 1),
        ("basic", "joint_q", "Nonfinite articulation state: joint_q", 1),
        ("basic", "particle_q", "Nonfinite articulation state: particle_q", 0),
        ("floating", "joint_q", "Nonfinite articulation state: joint_q", 0),
    )
    for kind, field, message, bad_step in cases:
        for precision in PRECISIONS:
            alone = {world: run(device, kind, [world], precision, bad_step + 2)[2] for world in worlds}
            for place in range(count):
                disturb = _spoiled(field, place, count, bad_step)
                solver, _, records = run(device, kind, list(worlds), precision, bad_step + 2, disturb=disturb)
                with test.subTest(kind=kind, field=field, precision=precision, place=place, bad_step=bad_step):
                    if kind == "basic":
                        # The fixture: one candidate query serves every world.
                        test.assertTrue(solver._contact_spatial)
                    # The state stays as it is until the caller resets the world: it is refused again.
                    for step in (bad_step, bad_step + 1):
                        test.assertIsNotNone(records[step]["worlds"])
                        outcome = records[step]["worlds"][place]
                        test.assertEqual(
                            outcome, {"status": "nonfinite", "failure": message, "phase": "input", "published": False}
                        )
                        for name, values in records[step]["after"].items():
                            test.assertTrue(values[place] == records[step]["before"][name][place], name)
                    # The others step as alone, in the refused step and after it.
                    for other, world in enumerate(worlds):
                        if other != place:
                            label = f"{kind} {field} {precision} place {place}, world {world}"
                            assert_as_alone(test, records, alone[world], other, label)

            with test.subTest(kind=kind, field=field, precision=precision, check="one world raises"):
                with test.assertRaisesRegex(ValueError, message):
                    run(device, kind, [0], precision, 1, disturb=_spoiled(field, 0, 1, 0))


def test_refused_output_state(test, device):
    """A world that is not finite in the output state of a step is refused alone; one world alone raises."""
    kind, worlds, bad_step, field = "floating", (0, 1, 2), 1, "joint_q"
    count = len(worlds)
    message = "Nonfinite articulation state: joint_q"
    for precision in PRECISIONS:
        alone = {world: run(device, kind, [world], precision, bad_step + 1)[2] for world in worlds}
        for place in range(count):
            spoil = _spoiled(field, place, count, bad_step)
            _, _, records = run(device, kind, list(worlds), precision, bad_step + 1, in_place=False, disturb_out=spoil)
            record = records[bad_step]
            with test.subTest(precision=precision, place=place):
                test.assertEqual(
                    record["worlds"][place],
                    {"status": "nonfinite", "failure": message, "phase": "input", "published": False},
                )
                for name, values in record["after"].items():
                    # Nothing of the refused world is written to the output state.
                    test.assertTrue(values[place] == record["before"][name][place], name)
                    for other, world in enumerate(worlds):
                        if other != place:
                            test.assertTrue(values[other] == alone[world][bad_step]["after"][name][0], (name, other))
        with test.subTest(precision=precision, check="one world raises"):
            with test.assertRaisesRegex(ValueError, message):
                run(device, kind, [0], precision, 1, in_place=False, disturb_out=_spoiled(field, 0, 1, 0))


def test_repaired_world_goes_on(test, device):
    """A refused world whose state the caller repairs goes on as if the refused step had not been.

    Nothing of the step in which it was parked stays behind: from the repair
    on it publishes what it publishes alone under the controls it then gets.
    """
    kind, worlds, steps, bad_step, field = "basic", (0, 1, 2), 5, 1, "joint_q"
    count = len(worlds)
    for precision in PRECISIONS:
        whole = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}
        for place in range(count):
            kept = {}

            def disturb(step, state, place=place, kept=kept):
                array = getattr(state, field)
                if step == bad_step:
                    kept["values"] = array.numpy().copy()
                    values = kept["values"].copy()
                    values[place * (len(values) // count)] = np.nan
                    array.assign(values)
                elif step == bad_step + 1:
                    # The repair: the world's coordinates as they were, the other worlds as they are now.
                    values = array.numpy().copy()
                    size = len(values) // count
                    values[place * size : (place + 1) * size] = kept["values"][place * size : (place + 1) * size]
                    array.assign(values)

            _, _, records = run(device, kind, list(worlds), precision, steps, disturb=disturb)
            # Alone, the world never sees the control of the refused step.
            skipped = run(
                device,
                kind,
                [worlds[place]],
                precision,
                steps - 1,
                schedule=lambda step: step if step < bad_step else step + 1,
            )[2]
            with test.subTest(precision=precision, place=place):
                refused = records[bad_step]["worlds"][place]
                test.assertEqual(
                    (refused["status"], refused["phase"], refused["published"]), ("nonfinite", "input", False)
                )
                # The fixture: the world's path without the refused step is not its path with it.
                test.assertTrue(skipped[bad_step]["after"] != whole[worlds[place]][bad_step + 1]["after"])
                for step in range(bad_step + 1, steps):
                    outcome = records[step]["worlds"][place]
                    test.assertEqual((outcome["status"], outcome["published"]), ("success", True), step)
                    for name, values in records[step]["after"].items():
                        if "force_generation" in name:
                            # The generation counts the steps of the batch, of which the world missed one.
                            continue
                        test.assertTrue(values[place] == skipped[step - 1]["after"][name][0], (step, name))
                for other, world in enumerate(worlds):
                    if other != place:
                        assert_as_alone(test, records, whole[world], other, f"{precision} place {place}, world {world}")


def test_root_controls_are_reported_by_world(test, device):
    """The report of the floating roots' controls names the roots of the world it is asked for, and no other."""
    if device.is_cuda:
        test.skipTest("Host report; covered on CPU")
    worlds = (0, 1, 2)
    solver, _, _ = run(device, "floating", list(worlds), "fp64", 0)
    roots = solver._floating
    root_world = roots.world.numpy()
    test.assertEqual(sorted(root_world.tolist()), list(range(len(worlds))))
    status = np.zeros(roots.count, dtype=np.int32)
    status[int(np.flatnonzero(root_world == 1)[0])] = floating._NONUNIT_TARGET
    status[int(np.flatnonzero(root_world == 2)[0])] = floating._NONFINITE_JOINT_F
    roots.status.assign(status)
    flags = np.zeros((len(worlds), 2), dtype=np.int32)
    flags[1:, 0] = 1
    # Each world is told of its own root's failure; the world without one passes.
    roots.report_controls(flags[0:1], 0)
    with test.assertRaisesRegex(ValueError, "Floating root joint .* target quaternion must be unit"):
        roots.report_controls(flags[1:2], 1)
    with test.assertRaisesRegex(ValueError, "Floating root joint .*: nonfinite joint_f"):
        roots.report_controls(flags[2:3], 2)
    # A world flagged without a root of its own to name is a disagreement of the flags and the statuses.
    flags[0, 0] = 1
    with test.assertRaisesRegex(RuntimeError, "disagree"):
        roots.report_controls(flags[0:1], 0)


def _driven_roots(limits):
    """Return the Model edit that gives every tree root a position-velocity drive.

    ``limits`` holds each world's ``(force [N], torque [N m])`` effort limit,
    in the order of the Model's worlds. The free rigid bodies of the scene
    take no drive.
    """

    def edit(model):
        starts = model.joint_qd_start.numpy()
        names = ("joint_target_ke", "joint_target_kd", "joint_effort_limit", "joint_target_mode")
        ke, kd, limit, modes = (getattr(model, name).numpy() for name in names)
        roots = [joint for joint, label in enumerate(model.joint_label) if label.split("/")[-1] == "free"]
        for (force, torque), joint in zip(limits, roots, strict=True):
            d = int(starts[joint])
            ke[d : d + 6], kd[d : d + 6] = (400, 400, 400, 2, 2, 2), (40, 40, 40, 0.3, 0.3, 0.3)
            limit[d : d + 6] = (force, force, force, torque, torque, torque)
            modes[d : d + 6] = int(newton.JointTargetMode.POSITION_VELOCITY)
        for name, values in zip(names, (ke, kd, limit, modes), strict=True):
            getattr(model, name).assign(values)

    return edit


def _root_targets(box, offsets, *, bad=None):
    """Return the control edit that targets every root at its initial pose raised by its world's offset [m].

    ``bad`` is ``(step, place, values)``: at that step the root target of the
    world at ``place`` takes those seven values instead.
    """

    def spoil(step, control):
        model = box["solver"].model
        values = model.joint_q.numpy().astype(np.float32).copy()
        size = len(values) // len(offsets)
        for place, offset in enumerate(offsets):
            values[place * size + 2] += offset
        if bad is not None and step == bad[0]:
            values[bad[1] * size : bad[1] * size + 7] = bad[2]
        control.joint_target_q.assign(values)

    return spoil


def _driven(device, worlds, precision, steps, limits, offsets, *, bad=None):
    """Step worlds whose roots are driven; return the solver and the records of :func:`run`."""
    box = {}

    def prepare(solver):
        box["solver"] = solver

    solver, _, records = run(
        device,
        "floating",
        list(worlds),
        precision,
        steps,
        edit=_driven_roots([limits[world] for world in worlds]),
        prepare=prepare,
        spoil=_root_targets(box, [offsets[world] for world in worlds], bad=bad),
        joint_terms=newton.solvers.experimental.monolithic.SolverMonolithic.JointTerms(implicit_pd=True),
    )
    return solver, records


def test_driven_roots_by_world(test, device):
    """A driven floating root's invalid target refuses its world alone; its saturation is its world's.

    Every world's root is driven towards its initial pose raised by the
    world's own offset. One world's force limit is too small for its offset:
    its drive is clipped, and the record of that world says so wherever it
    stands in the batch. A target that is not finite, or a target quaternion
    that is not unit, refuses the world it belongs to at the step's input
    checks; the others step as alone.
    """
    steps, bad_step = 4, 2
    limits = {0: (1e6, 1e6), 1: (0.05, 1e6), 2: (1e6, 1e6)}
    offsets = {0: 0.0, 1: 0.01, 2: 0.01}
    for precision in PRECISIONS:
        alone = {world: _driven(device, [world], precision, steps, limits, offsets) for world in limits}
        with test.subTest(precision=precision, check="fixture"):
            # Alone, world 1 is force limited at every step and the others are not: bit 0 of its root.
            for world, (_, records) in alone.items():
                bits = [int(record["entries"]["root_saturation"][0]) for record in records]
                test.assertEqual(bits, [int(world == 1)] * steps, world)
                limited = records[-1]["stats"].variational["floating_root_saturation"][0]
                test.assertEqual((limited["force_limited"], limited["torque_limited"]), (world == 1, False))
        for worlds in ((0, 1, 2), (2, 0, 1)):
            _, records = _driven(device, worlds, precision, steps, limits, offsets)
            with test.subTest(precision=precision, worlds=worlds, check="saturation"):
                for place, world in enumerate(worlds):
                    assert_as_alone(test, records, alone[world][1], place, f"{precision} driven {worlds}: {world}")
                for record in records:
                    test.assertEqual(
                        record["entries"]["root_saturation"].tolist(), [int(world == 1) for world in worlds]
                    )
        worlds = (0, 1, 2)
        # A target that is not finite is caught by the articulation's input check, a quaternion that is not
        # unit by the root's: whichever check it is, the world of a batch reports what the world alone raises.
        for name, values, check in (
            ("not finite", (np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), "Invalid articulation control: joint_target_q"),
            ("not unit", (0.0, 0.0, 0.0102, 0.0, 0.0, 0.0, 2.0), "target quaternion must be unit"),
        ):
            for place in range(len(worlds)):
                _, records = _driven(device, worlds, precision, steps, limits, offsets, bad=(bad_step, place, values))
                with test.assertRaises(ValueError) as raised:
                    _driven(device, [worlds[place]], precision, steps, limits, offsets, bad=(bad_step, 0, values))
                message = str(raised.exception)
                with test.subTest(precision=precision, target=name, place=place):
                    test.assertIn(check, message)
                    test.assertEqual(
                        records[bad_step]["worlds"][place],
                        {"status": "nonfinite", "failure": message, "phase": "input", "published": False},
                    )
                    for field, slices in records[bad_step]["after"].items():
                        test.assertTrue(slices[place] == records[bad_step]["before"][field][place], field)
                    # The refused world is parked for that step; the others step as alone throughout.
                    for other, world in enumerate(worlds):
                        if other != place:
                            label = f"{precision} {name} target at {place}: {world}"
                            assert_as_alone(test, records, alone[world][1], other, label)


def test_publish_policies_by_world(test, device):
    """Each publish policy decides world by world: a world that stops is published or rolled back alone."""
    kind, worlds, steps = "floating", (0, 1), 6
    for precision in PRECISIONS:
        for policy in ("strict", "last_accepted", "current_iterate"):
            options = {"publish_policy": policy, "newton_max_iterations": 1}
            alone = {world: run(device, kind, [world], precision, steps, **options)[2] for world in worlds}
            solver, _, records = run(device, kind, list(worlds), precision, steps, **options)
            success, stopped = solver.Status.SUCCESS, solver.Status.NONLINEAR_MAX_ITERATIONS
            with test.subTest(precision=precision, policy=policy):
                for place, world in enumerate(worlds):
                    assert_as_alone(test, records, alone[world], place, f"{precision} {policy} world {world}")
                # The fixture separates the worlds: at some step one converges and the other stops at the limit.
                statuses = [[alone[world][step]["stats"].status for world in worlds] for step in range(steps)]
                separating = [step for step, pair in enumerate(statuses) if len(set(pair)) > 1]
                test.assertTrue(separating, statuses)
                step = separating[0]
                test.assertEqual(set(statuses[step]), {success, stopped})
                late = statuses[step].index(stopped)
                stats = records[step]["stats"]
                test.assertEqual(stats.status, stopped)
                test.assertFalse(stats.converged)
                # Rolled back says whether any world was; strict rolls the stopped world back.
                test.assertEqual(stats.rolled_back, policy == "strict")
                test.assertEqual(records[step]["worlds"][late]["published"], policy != "strict")
                test.assertTrue(records[step]["worlds"][1 - late]["published"])


def test_batch_statistics_summarize_the_worlds(test, device):
    """The Stats of a batch name its most severe world, sum the worlds' counters and count their statuses.

    A world that failed comes before one that stopped without converging, and
    that before a converged one, wherever they stand in the batch; among
    equals the first world names the batch.
    """
    kind, worlds, steps = "floating", (0, 1, 2), 5
    count = len(worlds)
    halted = ("nonlinear_max_iterations", "nonlinear_stagnation", "regularization_exhausted")
    counters = (
        "nonlinear_iterations",
        "matrix_assembly_count",
        "regularization_retries",
        "line_search_iterations",
        "linear_iterations",
        "linear_scheduled_slots",
    )

    def poison(fields, bad_step):
        """Return the disturbance that makes the first value of a field not finite, for ``{place: field}``."""

        def disturb(step, state):
            if step != bad_step:
                return
            for place, field in fields.items():
                array = getattr(state, field)
                values = array.numpy().copy()
                values[place * (len(values) // count)] = np.nan
                array.assign(values)

        return disturb

    for precision in PRECISIONS:
        for policy in ("strict", "last_accepted"):
            options = {"publish_policy": policy, "newton_max_iterations": 1}
            alone = [run(device, kind, [world], precision, steps, **options)[2] for world in worlds]
            statuses = [[each[step]["stats"].status.value for each in alone] for step in range(steps)]
            # The steps at which a converged world stands before one that stopped. The refusals come at the
            # last of them (the second step in FP64 and the fourth in FP32, on CPU), after published steps.
            mixed = [
                step
                for step, row in enumerate(statuses)
                if "success" in row and any(name in halted for name in row[row.index("success") :])
            ]
            with test.subTest(precision=precision, policy=policy, check="fixture"):
                test.assertTrue(mixed and 1 <= mixed[-1] < steps - 1, statuses)
                # At that step a world that stopped stands before the last world.
                test.assertTrue(any(name in halted for name in statuses[mixed[-1]][:-1]), statuses)
            bad_step = mixed[-1]
            # No world refused; the last world refused; the first and the last refused for different fields.
            for refused in ({}, {count - 1: "joint_q"}, {0: "joint_qd", count - 1: "joint_q"}):
                _, _, records = run(
                    device,
                    kind,
                    list(worlds),
                    precision,
                    steps,
                    disturb=poison(refused, bad_step) if refused else None,
                    **options,
                )
                for step, record in enumerate(records):
                    stats, outcome, entries = record["stats"], record["worlds"], record["entries"]
                    names = [world["status"] for world in outcome]
                    out = step >= bad_step and refused
                    with test.subTest(precision=precision, policy=policy, refused=tuple(refused), step=step):
                        for place in range(count):
                            expected = "nonfinite" if out and place in refused else statuses[step][place]
                            test.assertEqual(names[place], expected, place)
                        # The most severe world, and among equals the first.
                        failed = [
                            place for place in range(count) if names[place] != "success" and names[place] not in halted
                        ]
                        stopped = [place for place in range(count) if names[place] in halted]
                        lead = (failed or stopped or [0])[0]
                        test.assertEqual(stats.status.value, names[lead])
                        if out:
                            message = f"Nonfinite articulation state: {refused[min(refused)]}"
                            test.assertEqual((lead, outcome[lead]["failure"]), (min(refused), message))
                            test.assertEqual(stats.failure_reason, message)
                        else:
                            test.assertEqual(stats.failure_reason, alone[lead][step]["stats"].failure_reason)
                        published = [world["published"] for world in outcome]
                        test.assertEqual(stats.converged, all(published) and set(names) == {"success"})
                        test.assertEqual(stats.rolled_back, not all(published))
                        # The counters are the sums of the worlds' own; a refused world has none.
                        for name in counters:
                            test.assertEqual(getattr(stats, name), int(entries[name].sum()), name)
                            single = sum(
                                getattr(alone[place][step]["stats"], name)
                                for place in range(count)
                                if not (out and place in refused)
                            )
                            test.assertEqual(getattr(stats, name), single, name)
                        detail = stats.variational
                        test.assertEqual(
                            detail["world_status_counts"], {name: names.count(name) for name in set(names)}
                        )
                        test.assertEqual(
                            detail["accepted_count"],
                            sum(
                                alone[place][step]["stats"].variational["accepted_count"]
                                for place in range(count)
                                if not (out and place in refused)
                            ),
                        )
                        kinds = {True: "CONVERGED", False: "HARD_FAILURE" if stats.rolled_back else "STOPPED_ACCEPTED"}
                        test.assertEqual(detail["publication_status"], kinds[stats.converged])
                        # What belongs to one world is in that world's record, not in the summary.
                        test.assertTrue(np.isnan(stats.convergence_ratio))
                        test.assertNotIn("convergence_groups", detail)


def _invert(place, count):
    """Return the Model edit that pushes the first node of a world's first tet through the opposite face."""

    def edit(model):
        tets = model.tet_indices.numpy().reshape(-1, 4)
        tet = tets[place * (len(tets) // count)]
        points = model.particle_q.numpy().copy()
        centre = points[tet[1:]].mean(axis=0)
        points[tet[0]] = centre + 1.5 * (centre - points[tet[0]])
        model.particle_q.assign(points)

    return edit


def test_tet_inversion_fails_its_world(test, device):
    """A world that starts with an inverted tet fails with TET_INVERSION at every step; the others step as alone."""
    kind, worlds, steps = "basic", (0, 1, 2), 3
    for precision in PRECISIONS:
        alone = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}
        count = len(worlds)
        for place in range(count):
            solver, _, records = run(device, kind, list(worlds), precision, steps, edit=_invert(place, count))
            single = run(device, kind, [worlds[place]], precision, 1, edit=_invert(0, 1))
            with test.subTest(precision=precision, place=place):
                # The world alone fails the same way.
                stats = single[2][0]["stats"]
                test.assertEqual((stats.status, stats.rolled_back), (solver.Status.TET_INVERSION, True))
                for step, record in enumerate(records):
                    outcome = record["worlds"][place]
                    test.assertEqual(
                        (outcome["status"], outcome["phase"], outcome["published"]),
                        ("tet_inversion", "evaluate", False),
                    )
                    test.assertEqual(record["stats"].status, solver.Status.TET_INVERSION)
                    for name, values in record["after"].items():
                        test.assertTrue(values[place] == record["before"][name][place], name)
                        for other, world in enumerate(worlds):
                            if other != place:
                                test.assertTrue(values[other] == alone[world][step]["after"][name][0], (name, other))
                # The failed world's entry of the record is the entry of that world alone; the other worlds
                # keep their own det F, and the batch reports the smallest of those that evaluated.
                entries, expected = records[0]["entries"], single[2][0]["entries"][0]
                for name in entries.dtype.names:
                    test.assertEqual(entries[name][place].tobytes(), expected[name].tobytes(), name)
                others = [entries["min_det_f"][other] for other in range(len(worlds)) if other != place]
                test.assertTrue(all(value > 0.5 for value in others), others)
                # The record names the tet that inverted (the world's only one) and no tet of the others.
                expected = [0 if other == place else -1 for other in range(len(worlds))]
                test.assertEqual(entries["inverted_tet"].tolist(), expected)
                test.assertEqual(records[0]["stats"].min_det_f, min(others))


def _mirror_tets(place, at, box):
    """Return the disturbance that reflects one world's tet particles through their centre at one step."""

    def disturb(step, state):
        if step != at:
            return
        model = box["model"]
        points = state.particle_q.numpy().copy()
        tets = model.tet_indices.numpy().reshape(-1, 4)
        world_of_tet = model.particle_world.numpy()[tets[:, 0]]
        selected = np.zeros(len(points), dtype=bool)
        selected[tets[world_of_tet == box["worlds"][place]].reshape(-1)] = True
        centre = points[selected].mean(axis=0)
        points[selected] = centre + 1.5 * (centre - points[selected])
        state.particle_q.assign(points)
        # A legal state: the bound positions follow, as they would after an explicit reset.
        history = state._monolithic_coupled
        bound = history.bound_x.numpy().copy()
        bound[selected] = points[selected]
        history.bound_x.assign(bound)

    return disturb


def test_inversion_after_published_steps(test, device):
    """A world that inverts after published steps fails alone at that step and steps on afterwards."""
    kind, worlds, steps, failed = "basic", (0, 1, 2), 4, 2
    count = len(worlds)
    for precision in PRECISIONS:
        box = {"worlds": list(worlds)}

        def prepare(solver, box=box):
            box["model"] = solver.model

        alone = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}
        for place in range(count):
            _, _, records = run(
                device,
                kind,
                list(worlds),
                precision,
                steps,
                prepare=prepare,
                disturb=_mirror_tets(place, failed, box),
            )
            with test.subTest(precision=precision, place=place):
                # The published steps are those of the batch; the failure comes after them.
                for step in range(failed):
                    for other, world in enumerate(worlds):
                        for name, values in records[step]["after"].items():
                            test.assertTrue(values[other] == alone[world][step]["after"][name][0], (step, name, other))
                outcome = records[failed]["worlds"][place]
                test.assertEqual(
                    (outcome["status"], outcome["phase"], outcome["published"]), ("tet_inversion", "evaluate", False)
                )
                # The failed world is rolled back to what its state held at the step's start (the inverted
                # state the caller gave); the others step as alone.
                for name, values in records[failed]["after"].items():
                    test.assertTrue(values[place] == records[failed]["before"][name][place], name)
                    for other, world in enumerate(worlds):
                        if other != place:
                            test.assertTrue(values[other] == alone[world][failed]["after"][name][0], (name, other))
                # The inverted world keeps failing at the next step; the others step as alone throughout.
                outcome = records[failed + 1]["worlds"][place]
                test.assertEqual(
                    (outcome["status"], outcome["phase"], outcome["published"]), ("tet_inversion", "evaluate", False)
                )
                for other, world in enumerate(worlds):
                    for name, values in records[failed + 1]["after"].items():
                        if other != place:
                            test.assertTrue(records[failed + 1]["worlds"][other]["published"], other)
                            test.assertTrue(values[other] == alone[world][failed + 1]["after"][name][0], (name, other))


def _two_tets(device, worlds, precision, steps, *, invert=None, graph=False):
    """Step worlds that hold two soft grids each; return the solver and, per step, Stats and particle bytes by world.

    The grids of world index ``w`` stand at heights that follow ``w``, so the
    worlds are different problems. ``invert`` names the place of a world
    whose second grid starts with a tet pushed through itself.
    """
    gc.collect()
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    for world in worlds:
        builder.begin_world()
        tet.add_grid(builder, 0.0, z=0.002 * world)
        tet.add_grid(builder, 0.1, z=0.001 * world)
        builder.end_world()
    cfg = builder.ShapeConfig(density=0.0, margin=0.0, has_particle_collision=True)
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=cfg, label="ground")
    model = builder.finalize(device=device)
    count = len(worlds)
    if invert is not None:
        tets = model.tet_indices.numpy().reshape(-1, 4)
        size = len(tets) // count
        # The first element of the world's second grid.
        element = tets[invert * size + size // 2]
        points = model.particle_q.numpy().copy()
        centre = points[element[1:]].mean(axis=0)
        points[element[0]] = centre + 1.5 * (centre - points[element[0]])
        model.particle_q.assign(points)
    solver = tet.make_solver(model, precision, contact_stiffness=1.0e7, use_cuda_graph=graph)
    state, control = solver.create_state(dt=tet.DT), solver.create_control()
    records = []
    for _ in range(steps):
        solver.step(state, state, control, None, tet.DT)
        arrays = [state.particle_q.numpy().reshape(count, -1), state.particle_qd.numpy().reshape(count, -1)]
        records.append(
            (solver.last_stats, [tuple(array[world].tobytes() for array in arrays) for world in range(count)])
        )
    return solver, records


def test_two_tets_in_every_world(test, device):
    """Worlds of two tets each step as alone, and an inverted tet is named within its own world."""
    worlds, steps = (0, 1, 2), 12
    for precision in PRECISIONS:
        for graph in modes(device):
            alone = {world: _two_tets(device, [world], precision, steps, graph=graph)[1] for world in worlds}
            solver, records = _two_tets(device, list(worlds), precision, steps, graph=graph)
            with test.subTest(precision=precision, graph=graph):
                test.assertEqual((solver._actors.tet_count, solver._actors.world_count), (2, len(worlds)))
                # The fixture: the worlds need different numbers of iterations.
                last = [alone[world][-1][0].nonlinear_iterations for world in worlds]
                test.assertGreater(len(set(last)), 1, last)
                for step, (stats, slices) in enumerate(records):
                    test.assertTrue(stats.converged, step)
                    for place, world in enumerate(worlds):
                        test.assertTrue(slices[place] == alone[world][step][1][0], (step, world))
            for place in range(len(worlds)):
                _, single = _two_tets(device, [worlds[place]], precision, 1, invert=0, graph=graph)
                solver, records = _two_tets(device, list(worlds), precision, 1, invert=place, graph=graph)
                with test.subTest(precision=precision, graph=graph, place=place, check="inversion"):
                    expected = single[0][0]
                    test.assertEqual(expected.status, solver.Status.TET_INVERSION)
                    test.assertIn("det F below the guard", expected.failure_reason)
                    test.assertIn("tet 1 (min det F", expected.failure_reason)
                    # The world's message names its own tets, as alone.
                    outcome = records[0][0].variational["worlds"][place]
                    test.assertEqual(
                        (outcome["status"], outcome["failure"]), ("tet_inversion", expected.failure_reason)
                    )
                    inverted = solver.read_world_results()["inverted_tet"].tolist()
                    test.assertEqual(inverted, [1 if other == place else -1 for other in range(len(worlds))])
                    for other, world in enumerate(worlds):
                        if other != place:
                            test.assertTrue(records[0][1][other] == alone[world][0][1][0], world)


def _lift(places, count):
    """Return the Model edit that raises the soft block of the worlds at ``places`` clear of the ground."""

    def edit(model):
        points = model.particle_q.numpy().copy()
        size = len(points) // count
        for place in places:
            points[place * size : (place + 1) * size, 2] += 0.05
        model.particle_q.assign(points)

    return edit


def test_contact_overflow_fails_its_world(test, device):
    """A world whose contacts exceed its share of the capacity fails alone with CONTACT_OVERFLOW.

    The capacity given to the solver is that of one world, whatever the number
    of worlds: the worlds without contact step as they do alone, and a
    capacity that suffices gives the states of the full one.
    """
    kind, worlds, steps, small = "basic", (0, 1, 2), 3, {"contact_factor_capacity": 64}
    count = len(worlds)
    for precision in PRECISIONS:
        lifted = {
            world: run(device, kind, [world], precision, steps, edit=_lift([0], 1), **small)[2] for world in worlds
        }
        resting = run(device, kind, [worlds[0]], precision, 1, **small)
        with test.subTest(precision=precision, check="alone"):
            # The fixture: a world resting on the ground does not fit the small capacity; a lifted one does.
            stats = resting[2][0]["stats"]
            test.assertEqual((stats.status, stats.rolled_back), (resting[0].Status.CONTACT_OVERFLOW, True))
            test.assertEqual(stats.failure_reason, "Incomplete contact evaluation")
            test.assertTrue(all(record["stats"].converged for records in lifted.values() for record in records))
        for place in range(count):
            others = [other for other in range(count) if other != place]
            solver, _, records = run(device, kind, list(worlds), precision, steps, edit=_lift(others, count), **small)
            with test.subTest(precision=precision, place=place):
                for record in records:
                    test.assertEqual(
                        record["worlds"][place],
                        {
                            "status": "contact_overflow",
                            "failure": "Incomplete contact evaluation",
                            "phase": "evaluate",
                            "published": False,
                        },
                    )
                    test.assertEqual(record["stats"].status, solver.Status.CONTACT_OVERFLOW)
                    for name, values in record["after"].items():
                        test.assertTrue(values[place] == record["before"][name][place], name)
                    # The record says what the world dropped and the capacity it asks for, as alone.
                    entries, expected = record["entries"], resting[2][0]["entries"][0]
                    test.assertGreater(int(entries["contact_dropped"][place]), 0)
                    for name in ("contact_dropped", "contact_requested", "contact_used"):
                        test.assertEqual(int(entries[name][place]), int(expected[name]), name)
                    test.assertGreater(int(entries["contact_requested"][place]), small["contact_factor_capacity"] // 3)
                    test.assertEqual([int(entries["contact_dropped"][other]) for other in others], [0] * len(others))
                for other in others:
                    label = f"{precision} overflow at {place}, world {other}"
                    assert_as_alone(test, records, lifted[worlds[other]], other, label)
            # The same world with a tet inverted from the start: as alone, the overflow is what it reports.

            def both(model, place=place, others=others):
                _lift(others, count)(model)
                _invert(place, count)(model)

            # The fixture: with room for its contacts, the same world fails for its tet.
            roomy = run(device, kind, list(worlds), precision, 1, edit=both)[2][0]["worlds"][place]
            test.assertEqual(roomy["status"], "tet_inversion")
            alone_both = run(device, kind, [worlds[place]], precision, 1, edit=_invert(0, 1), **small)[2][0]["stats"]
            _, _, records = run(device, kind, list(worlds), precision, 1, edit=both, **small)
            with test.subTest(precision=precision, place=place, check="inverted and over its share"):
                test.assertEqual(alone_both.status.value, "contact_overflow")
                outcome = records[0]["worlds"][place]
                test.assertEqual(
                    (outcome["status"], outcome["failure"]), ("contact_overflow", alone_both.failure_reason)
                )
        # A capacity that every world fits gives, bit for bit, the states of the full capacity. It is the
        # capacity of one world: what suffices for one alone suffices for each of three.
        single = run(device, kind, [worlds[0]], precision, 1, contact_factor_capacity=4096)[2][0]["stats"]
        test.assertTrue(single.converged)
        full = run(device, kind, list(worlds), precision, steps)[2]
        enough = run(device, kind, list(worlds), precision, steps, contact_factor_capacity=4096)[2]
        with test.subTest(precision=precision, check="capacity that suffices"):
            test.assertTrue(all(record["stats"].converged for record in enough))
            test.assertTrue(all(a["after"] == b["after"] for a, b in zip(full, enough, strict=True)))


def test_dropped_candidates_fail_their_world(test, device):
    """A world whose candidate query dropped candidates fails alone with CONTACT_OVERFLOW.

    The ground of the scenes is a plane, which every face of every world is a
    candidate for whatever the state, so no state makes one world of replicas
    exceed its share of the candidates and not the others. The count the query
    keeps for a world is therefore set by hand after every refresh, as the
    query sets it for a world over its share.
    """
    kind, worlds, steps = "basic", (0, 1, 2), 2
    count = len(worlds)
    for precision in PRECISIONS:
        alone = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}
        for place in range(count):

            def prepare(solver, place=place):
                contact = solver._contact
                original = contact.refresh

                def refresh(*args, **kwargs):
                    original(*args, **kwargs)
                    dropped = contact._spatial.query.world_dropped
                    values = dropped.numpy().copy()
                    values[place] = 3
                    dropped.assign(values)

                contact.refresh = refresh

            solver, _, records = run(device, kind, list(worlds), precision, steps, prepare=prepare)
            with test.subTest(precision=precision, place=place):
                for record in records:
                    test.assertEqual(
                        record["worlds"][place],
                        {
                            "status": "contact_overflow",
                            "failure": "Incomplete contact evaluation",
                            "phase": "evaluate",
                            "published": False,
                        },
                    )
                    test.assertEqual(record["stats"].status, solver.Status.CONTACT_OVERFLOW)
                    for name, values in record["after"].items():
                        test.assertTrue(values[place] == record["before"][name][place], name)
                for other in range(count):
                    if other != place:
                        label = f"{precision} dropped candidates, world {other}"
                        assert_as_alone(test, records, alone[worlds[other]], other, label)


def _lower(place, count, at):
    """Return the disturbance that sets one world's lifted soft block back on the ground at one step.

    The bound positions follow, as they would after an explicit reset: the
    state stays one the step's checks accept.
    """

    def disturb(step, state):
        if step != at:
            return
        points = state.particle_q.numpy().copy()
        size = len(points) // count
        rows = slice(place * size, (place + 1) * size)
        points[rows, 2] -= 0.05
        state.particle_q.assign(points)
        history = state._monolithic_coupled
        bound = history.bound_x.numpy().copy()
        bound[rows] = points[rows]
        history.bound_x.assign(bound)

    return disturb


def test_contact_failures_after_published_steps(test, device):
    """A world whose contact fails after published steps fails alone from that step on.

    Both failures of a world's contact arise at the third step, after two
    published ones: its contacts exceed its share of the capacity, or its
    candidate query drops candidates. The other worlds step as alone, and the
    failed world keeps the state it had when the step started.
    """
    kind, worlds, steps, at, small = "basic", (0, 1, 2), 4, 2, {"contact_factor_capacity": 64}
    count = len(worlds)
    failed = {"status": "contact_overflow", "failure": "Incomplete contact evaluation", "phase": "evaluate"}
    for precision in PRECISIONS:
        # Over its share: every world starts lifted clear of the ground, which fits the small capacity.
        lifted = {
            world: run(device, kind, [world], precision, steps, edit=_lift([0], 1), **small)[2] for world in worlds
        }
        for place in range(count):
            lowered = run(
                device, kind, [worlds[place]], precision, steps, edit=_lift([0], 1), disturb=_lower(0, 1, at), **small
            )[2]
            _, _, records = run(
                device,
                kind,
                list(worlds),
                precision,
                steps,
                edit=_lift(range(count), count),
                disturb=_lower(place, count, at),
                **small,
            )
            with test.subTest(precision=precision, place=place, failure="over its share"):
                # The fixture: alone, the world publishes until it is set down and overflows from then on.
                statuses = [(record["stats"].status.value, record["stats"].rolled_back) for record in lowered]
                test.assertEqual(statuses, [("success", False)] * at + [("contact_overflow", True)] * (steps - at))
                for step in range(at, steps):
                    test.assertEqual(records[step]["worlds"][place], {**failed, "published": False}, step)
                    test.assertGreater(int(records[step]["entries"]["contact_dropped"][place]), 0)
                    for name, values in records[step]["after"].items():
                        test.assertTrue(values[place] == records[step]["before"][name][place], (step, name))
                # With the same history the world is, at every step, the world alone; so are the others.
                for other, world in enumerate(worlds):
                    expected = lowered if other == place else lifted[world]
                    assert_as_alone(test, records, expected, other, f"{precision} late overflow at {place}: {other}")
        # Dropped candidates: the count the query keeps for a world is set by hand from that step on (see
        # ``test_dropped_candidates_fail_their_world``).
        alone = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}
        for place in range(count):
            current = {}

            def note(step, control, current=current):
                current["step"] = step

            def prepare(solver, place=place, current=current):
                contact = solver._contact
                original = contact.refresh

                def refresh(*args, **kwargs):
                    original(*args, **kwargs)
                    if current["step"] >= at:
                        dropped = contact._spatial.query.world_dropped
                        values = dropped.numpy().copy()
                        values[place] = 3
                        dropped.assign(values)

                contact.refresh = refresh

            _, _, records = run(device, kind, list(worlds), precision, steps, prepare=prepare, spoil=note)
            with test.subTest(precision=precision, place=place, failure="dropped candidates"):
                for step in range(at):
                    outcome = records[step]["worlds"][place]
                    test.assertEqual((outcome["status"], outcome["published"]), ("success", True), step)
                for step in range(at, steps):
                    test.assertEqual(records[step]["worlds"][place], {**failed, "published": False}, step)
                    # The world keeps what it published last, which is what it publishes alone at that step.
                    for name, values in records[step]["after"].items():
                        test.assertTrue(values[place] == alone[worlds[place]][at - 1]["after"][name][0], (step, name))
                for other, world in enumerate(worlds):
                    if other != place:
                        assert_as_alone(
                            test, records, alone[world], other, f"{precision} late drop at {place}: {other}"
                        )


def _far(place, count, at, distance):
    """Return the disturbance that moves one world's soft block far away at one step.

    The bound positions follow, as they would after an explicit reset: the
    coordinates are finite and the state is one the step's checks accept.
    """

    def disturb(step, state):
        if step != at:
            return
        points = state.particle_q.numpy().copy()
        size = len(points) // count
        rows = slice(place * size, (place + 1) * size)
        points[rows, 0] += distance
        state.particle_q.assign(points)
        history = state._monolithic_coupled
        bound = history.bound_x.numpy().copy()
        bound[rows] = points[rows]
        history.bound_x.assign(bound)

    return disturb


def test_invalid_contact_envelope_fails_its_world(test, device):
    """A world whose contact envelopes cannot be formed fails alone at the candidate refresh.

    The soft block of one world is set beyond the range of the single
    precision the candidate query keeps its boxes in. Its coordinates are
    finite, so the step's checks accept the state; its envelopes are not, and
    the refresh fails that world. The others refresh their candidates and
    step as they do alone.
    """
    kind, worlds, steps, at, distance = "basic", (0, 1, 2), 4, 2, 1e39
    count = len(worlds)
    message = "Invalid spatial contact envelope or identity"
    # The boxes of the query are single precision whatever the solver's: the distance needs FP64 coordinates.
    precision = "fp64"
    alone = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}
    for place in range(count):
        lost = run(device, kind, [worlds[place]], precision, steps, disturb=_far(0, 1, at, distance))[2]
        _, _, records = run(device, kind, list(worlds), precision, steps, disturb=_far(place, count, at, distance))
        with test.subTest(place=place):
            # The fixture: alone, the world fails at the refresh from that step on, having published before.
            for step, record in enumerate(lost):
                stats = record["stats"]
                expected = ("success", None) if step < at else ("nonfinite", message)
                test.assertEqual((stats.status.value, stats.failure_reason), expected, step)
            for step in range(at, steps):
                test.assertEqual(
                    records[step]["worlds"][place],
                    {"status": "nonfinite", "failure": message, "phase": "refresh", "published": False},
                    step,
                )
                for name, values in records[step]["after"].items():
                    test.assertTrue(values[place] == records[step]["before"][name][place], (step, name))
            for other, world in enumerate(worlds):
                expected = lost if other == place else alone[world]
                assert_as_alone(test, records, expected, other, f"envelope of {place}: world {other}")


def _steered(places, count, at, what):
    """Return ``(directed, spoil)``: the first direction of step ``at`` is changed for the worlds at ``places``.

    ``directed`` replaces ``iteration.solve_direction``. After the solve, the
    particle rows of those worlds' direction are edited: ``"lower"`` adds a
    drop of 5 cm, which sets a lifted block on the ground at the full step;
    ``"invert"`` pushes the first node of the world's first tet through the
    opposite face; ``"both"`` does both. The trial is formed from the
    direction as usual, so its positions and its step increments agree.
    """
    current, original = {}, iteration.solve_direction

    def directed(solver, *args, **kwargs):
        qualified = original(solver, *args, **kwargs)
        if current.get("step") != at or current["done"]:
            return qualified
        current["done"] = True
        model, ids = solver.model, solver._dynamic_ids_host
        delta = solver._delta.numpy().copy()
        # The scalar row of each dynamic particle's x: with several worlds a world's particle rows are
        # followed by the other rows of that world, so the particles of the batch are not one run.
        start, (block, gap) = int(solver._layout.x_scalar_offset), (int(v) for v in solver._x_step)
        order = np.arange(len(ids))
        first = start + 3 * order + gap * (order // block)
        points = solver._accepted.particle_q.numpy()
        particle_world = model.particle_world.numpy()
        tets = model.tet_indices.numpy().reshape(-1, 4)
        for place in places:
            world = place if count > 1 else int(particle_world[ids[0]])
            if what in ("lower", "both"):
                delta[first[particle_world[ids] == world] + 2] -= 0.05
            if what in ("invert", "both"):
                tet = tets[np.flatnonzero(particle_world[tets[:, 0]] == world)[0]]
                centre = points[tet[1:]].mean(axis=0)
                row = int(first[np.flatnonzero(ids == tet[0])[0]])
                delta[row : row + 3] += 2.5 * (centre - points[tet[0]])
        solver._delta.assign(delta)
        return qualified

    def spoil(step, control):
        current["step"], current["done"] = step, False

    return directed, spoil


def test_trial_failures_by_world(test, device):
    """A trial that inverts a tet is rejected at its step length; one that overflows concludes its world.

    In the third step one world's first direction is steered so that its
    full-step trial inverts a tet, exceeds its share of the contact capacity,
    or both. An inversion rejects that step length alone: the world halves
    and goes on. An overflow concludes the world's step, and a trial that does
    both reports the overflow. The other worlds, whose trials are evaluated in
    the same launches, step as alone.
    """
    kind, worlds, steps, at, small = "basic", (0, 1, 2), 4, 2, {"contact_factor_capacity": 64}
    count = len(worlds)
    for precision in PRECISIONS:
        lifted = {
            world: run(device, kind, [world], precision, steps, edit=_lift([0], 1), **small)[2] for world in worlds
        }
        for what in ("invert", "lower", "both"):
            for place in range(count):
                directed, spoil = _steered([0], 1, at, what)
                with patch.object(iteration, "solve_direction", directed):
                    steered = run(
                        device, kind, [worlds[place]], precision, steps, edit=_lift([0], 1), spoil=spoil, **small
                    )[2]
                directed, spoil = _steered([place], count, at, what)
                with patch.object(iteration, "solve_direction", directed):
                    _, _, records = run(
                        device,
                        kind,
                        list(worlds),
                        precision,
                        steps,
                        edit=_lift(range(count), count),
                        spoil=spoil,
                        **small,
                    )
                with test.subTest(precision=precision, trial=what, place=place):
                    # The fixture: what the world alone does with that trial.
                    stats, entry = steered[at]["stats"], steered[at]["entries"][0]
                    if what == "invert":
                        # Rejected at the full step, accepted at a shorter one: the step still publishes.
                        test.assertFalse(stats.rolled_back)
                        test.assertGreater(
                            stats.line_search_iterations, lifted[worlds[place]][at]["stats"].line_search_iterations
                        )
                        test.assertEqual(int(entry["contact_dropped"]), 0)
                    else:
                        test.assertEqual((stats.status.value, stats.rolled_back), ("contact_overflow", True))
                        test.assertEqual(stats.failure_reason, "Incomplete contact evaluation")
                        test.assertGreater(int(entry["contact_dropped"]), 0)
                        outcome = records[at]["worlds"][place]
                        test.assertEqual(
                            (outcome["status"], outcome["failure"], outcome["phase"], outcome["published"]),
                            ("contact_overflow", "Incomplete contact evaluation", "evaluate", False),
                        )
                    # The steered path is not the unsteered one.
                    test.assertTrue(steered[at]["after"] != lifted[worlds[place]][at]["after"])
                    for other, world in enumerate(worlds):
                        expected = steered if other == place else lifted[world]
                        label = f"{precision} {what} trial at {place}: {other}"
                        assert_as_alone(test, records, expected, other, label)


def _pair_wrenches(pairs):
    """Kind and wrench of every contact pair, in the order reported (shape indices differ between Models)."""
    return [(pair["kind"], pair.get("tet"), pair["world_wrench"]) for pair in pairs]


def test_contact_pairs_by_world(test, device):
    """The contact pairs of a world, asked for, are those of the world alone; a batch keeps none in its Stats."""
    kind, worlds, steps = "floating", (2, 0, 1), 8
    for precision in PRECISIONS:
        alone = {world: run(device, kind, [world], precision, steps) for world in worlds}
        solver, _, records = run(device, kind, list(worlds), precision, steps)
        with test.subTest(precision=precision):
            test.assertNotIn("actor_contact_pairs", records[-1]["stats"].variational)
            with test.assertRaisesRegex(ValueError, "Contact pairs are reported for one world"):
                solver._contact.pair_diagnostics()
            for place, world in enumerate(worlds):
                expected = alone[world][2][-1]["stats"].variational["actor_contact_pairs"]
                # The fixture: the world has a pair that carries force.
                test.assertTrue(any(np.any(np.asarray(pair["world_wrench"])) for pair in expected), world)
                found = solver._contact.pair_diagnostics(place)
                test.assertEqual(_pair_wrenches(found), _pair_wrenches(expected), world)


def test_solves_leave_concluded_worlds_out(test, device):
    """A world takes part in the linear solves of its own Newton iterations and in no other."""
    kind, worlds, precision = "floating", (0, 1), "fp64"
    alone = [run(device, kind, [world], precision, 1)[2][0]["stats"] for world in worlds]
    # The fixture: the worlds need different numbers of iterations, each with one solve and no retry.
    test.assertEqual(len({stats.nonlinear_iterations for stats in alone}), len(worlds))
    test.assertTrue(all(stats.regularization_retries == 0 for stats in alone))
    model = mws.build_model(kind, list(worlds), device=device)
    solver = mws.make_solver(model, kind, precision=precision)
    state, control = solver.create_state(dt=mws.DT), solver.create_control()
    mws.set_control(control, kind, list(worlds), 0)
    masks, original = [], solver._problem.set_participation

    def recorded(selected):
        if selected is not None:
            masks.append(tuple(bool(each) for each in selected))
        return original(selected)

    with patch.object(solver._problem, "set_participation", recorded):
        solver.step(state, state, control, None, mws.DT)
    for place, stats in enumerate(alone):
        test.assertEqual(sum(mask[place] for mask in masks), stats.nonlinear_iterations, (place, masks))
    # Once out, a world does not come back.
    for place in range(len(worlds)):
        taking = [mask[place] for mask in masks]
        test.assertEqual(taking, sorted(taking, reverse=True), (place, masks))


def _failing(places, entry, status_array, code, *, step, call=1):
    """Return ``(prepare, spoil)`` that fail the worlds at ``places`` in one call of a linear entry point.

    The call is the ``call``-th of the entry point (a method of the linear
    workspace) in step ``step``. It runs as it does; then those worlds'
    entries of the status the entry point keeps on the device are set to
    ``code``, as the kernels set them for a block without a factor or a row
    that cannot be scaled, and the call reports what it then reads. The
    factors and the scaling themselves stay as computed: the injection
    exercises the control flow, not the numerics of a failed factorization.
    """
    calls = [None]

    def prepare(solver):
        linear = solver._linear
        original = getattr(linear, entry)

        def failing(*args, **kwargs):
            status = original(*args, **kwargs)
            if calls[0] is None:
                return status
            calls[0] += 1
            if calls[0] != call:
                return status
            array = getattr(linear, status_array)
            values = array.numpy().copy()
            values[list(places)] = int(code)
            array.assign(values)
            status = linear._read_status(array)
            if entry == "factor_actor_preconditioner":
                linear._factor_valid = linear._any_world()
                linear._factor_binding = linear._factor_storage_binding() if linear._factor_valid else None
            else:
                linear._scaling_valid = linear._any_world()
            return status

        setattr(linear, entry, failing)

    def spoil(index, control):
        calls[0] = 0 if index == step else None

    return prepare, spoil


def test_linear_failures_by_world(test, device):
    """A world whose blocks have no factor takes the next regularization alone; one that cannot be scaled fails alone.

    The failures arise in the third step, after two published ones.
    """
    kind, worlds, steps, bad_step = "floating", (0, 1, 2), 4, 2
    count = len(worlds)
    pivot, diagonal = MonolithicLinearStatus.NON_POSITIVE_PIVOT, MonolithicLinearStatus.INVALID_DIAGONAL
    factor = ("factor_actor_preconditioner", "_status", pivot)
    scaling = ("build_scaling", "_scaling_status", diagonal)

    def injected(worlds_of, places, entry):
        prepare, spoil = _failing(places, *entry, step=bad_step)
        return run(device, kind, list(worlds_of), precision, steps, prepare=prepare, spoil=spoil)

    for precision in PRECISIONS:
        alone = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}
        retried = {world: injected([world], [0], factor)[2] for world in worlds}
        unscaled = {world: injected([world], [0], scaling) for world in worlds}
        for world in worlds:
            with test.subTest(precision=precision, world=world, check="alone"):
                # The fixture: alone, the world retries once in that step and still converges; and a world
                # that cannot be scaled fails the step.
                stats = retried[world][bad_step]["stats"]
                test.assertEqual((stats.converged, stats.regularization_retries), (True, 1))
                solver, _, records = unscaled[world]
                stats = records[bad_step]["stats"]
                test.assertEqual((stats.status, stats.rolled_back), (solver.Status.NONFINITE, True))
                test.assertEqual(stats.failure_reason, "INVALID_DIAGONAL")
        for places in ([0], [1], [2], [0, 1, 2]):
            # The first factorization of the step fails for these worlds.
            _, _, records = injected(worlds, places, factor)
            with test.subTest(precision=precision, places=places, case="factorization"):
                for other, world in enumerate(worlds):
                    expected = retried[world] if other in places else alone[world]
                    assert_as_alone(test, records, expected, other, f"{precision} factorization world {other}")
                # Only those worlds went to the next regularization.
                retries = records[bad_step]["entries"]["regularization_retries"].tolist()
                test.assertEqual(retries, [int(other in places) for other in range(count)])
        for place in range(count):
            # The scaling of the step's first assembly fails for one world: it concludes there.
            _, _, records = injected(worlds, [place], scaling)
            with test.subTest(precision=precision, place=place, case="scaling"):
                test.assertEqual(
                    records[bad_step]["worlds"][place],
                    {"status": "nonfinite", "failure": "INVALID_DIAGONAL", "phase": "assemble", "published": False},
                )
                for other, world in enumerate(worlds):
                    expected = unscaled[world][2] if other == place else alone[world]
                    assert_as_alone(test, records, expected, other, f"{precision} scaling world {other}")


def _unfactored(places, at):
    """Return ``(prepare, spoil)``: every factorization of step ``at`` fails for the worlds at ``places``.

    As :func:`_failing` does for one call, the status the factorization keeps
    on the device is set after it ran: the worlds find no direction at any
    regularization of that step and accept no trial.
    """
    current = {}

    def prepare(solver):
        linear = solver._linear
        original = linear.factor_actor_preconditioner

        def failing(*args, **kwargs):
            status = original(*args, **kwargs)
            if current.get("step") != at:
                return status
            values = linear._status.numpy().copy()
            values[list(places)] = int(MonolithicLinearStatus.NON_POSITIVE_PIVOT)
            linear._status.assign(values)
            status = linear._read_status(linear._status)
            linear._factor_valid = linear._any_world()
            linear._factor_binding = linear._factor_storage_binding() if linear._factor_valid else None
            return status

        linear.factor_actor_preconditioner = failing

    def spoil(step, control):
        current["step"] = step

    return prepare, spoil


def test_world_without_an_accepted_trial(test, device):
    """A world that stops having accepted no trial is published or rolled back by the policy, as alone.

    In the third step no factorization succeeds for one world: it exhausts the
    regularizations without a trial. ``last_accepted`` has nothing of it to
    publish and rolls it back; ``current_iterate`` publishes the iterate it
    stopped at. The other worlds accept their trials and publish theirs.
    """
    kind, worlds, steps, at = "floating", (0, 1, 2), 4, 2
    count = len(worlds)
    for precision in PRECISIONS:
        for policy in ("strict", "last_accepted", "current_iterate"):
            options = {"publish_policy": policy}
            alone = {world: run(device, kind, [world], precision, steps, **options)[2] for world in worlds}
            for place in range(count):
                prepare, spoil = _unfactored([0], at)
                starved = run(device, kind, [worlds[place]], precision, steps, prepare=prepare, spoil=spoil, **options)[
                    2
                ]
                prepare, spoil = _unfactored([place], at)
                _, _, records = run(
                    device, kind, list(worlds), precision, steps, prepare=prepare, spoil=spoil, **options
                )
                with test.subTest(precision=precision, policy=policy, place=place):
                    # The fixture: alone, the world stops in that step without an accepted trial, and only
                    # ``current_iterate`` publishes it.
                    stats = starved[at]["stats"]
                    test.assertEqual(stats.status.value, "regularization_exhausted")
                    test.assertEqual(stats.variational["accepted_count"], 0)
                    test.assertEqual(stats.rolled_back, policy != "current_iterate")
                    test.assertEqual(stats.variational["zero_accepted_publication"], policy == "current_iterate")
                    outcome = records[at]["worlds"][place]
                    test.assertEqual(
                        (outcome["status"], outcome["published"]),
                        ("regularization_exhausted", policy == "current_iterate"),
                    )
                    # The other worlds accepted trials in that step: the policy looks at each world's own.
                    others = [other for other in range(count) if other != place]
                    test.assertTrue(
                        all(alone[worlds[other]][at]["stats"].variational["accepted_count"] for other in others)
                    )
                    for other, world in enumerate(worlds):
                        expected = starved if other == place else alone[world]
                        assert_as_alone(
                            test, records, expected, other, f"{precision} {policy} starved {place}: {other}"
                        )
                    # The summary: the batch stopped, and is rolled back when its stopped world is.
                    stats = records[at]["stats"]
                    test.assertEqual(stats.status.value, "regularization_exhausted")
                    test.assertEqual(stats.rolled_back, policy != "current_iterate")
                    test.assertEqual(
                        stats.variational["accepted_count"],
                        sum(alone[worlds[other]][at]["stats"].variational["accepted_count"] for other in others),
                    )


def _impacts(device, precision, speeds, steps, *, graph=False):
    """Step the fast tet impact of the predictor-fallback tests, one cube per world, and record every step.

    World ``k`` falls at ``speeds[k]`` [m/s]. At ``fallback.SPEED`` the cube is in contact after the first
    step and its next inertial prediction holds penetrating samples that the contact geometry check
    rejects, so the second step restarts from its start; a slower cube does not get there. The records
    are those of :func:`run`.
    """
    gc.collect()
    template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    template.add_soft_mesh(
        pos=wp.vec3(0.0, 0.0, fallback.BOTTOM_Z + 0.5 * fallback.EDGE),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        mesh=fallback.generate_cube(2),
        particle_radius=fallback.RADIUS,
        add_surface_mesh_edges=False,
    )
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(template, len(speeds))
    for particle, world in enumerate(builder.particle_world):
        builder.particle_qd[particle] = (0.0, 0.0, -float(speeds[world]))
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=builder.ShapeConfig(density=0.0, margin=0.0))
    model = builder.finalize(device=device)
    solver = fallback.SolverMonolithic(
        model,
        precision=fallback.SolverMonolithic.Precision(precision),
        pcg_mode=fallback.SolverMonolithic.PCGMode.PRODUCTION,
        use_cuda_graph=graph,
        tet_rest_density=wp.full(model.tet_count, fallback.DENSITY, dtype=float, device=model.device),
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        friction_velocity_scale=0.01,
        normal_smoothing=1e-4,
        material_model="smith_log_stabilized",
        mass_mode="consistent",
        min_det_f_guard=0.2,
        newton_max_iterations=20,
        line_search_max_iterations=8,
        linear_max_iterations=300,
        publish_policy="current_iterate",
    )
    state, control = solver.create_state(dt=fallback.DT), solver.create_control()
    records = []
    for _ in range(steps):
        before = world_slices(solver, state)
        solver.step(state, state, control, None, fallback.DT)
        stats = solver.last_stats
        records.append(
            {
                "before": before,
                "after": world_slices(solver, state),
                "stats": stats,
                "worlds": stats.variational.get("worlds"),
                "entries": solver.read_world_results().copy(),
            }
        )
    return records


def test_impact_restarts_its_world(test, device):
    """A world whose prediction the contact geometry check rejects restarts by itself, the others go on.

    Nothing is injected: of three cubes falling onto the ground, one comes in at the speed at which the
    prediction of its second step penetrates with back-facing samples. That world restarts from its step
    start and publishes the step; the slower worlds never restart. Every world's steps are those of the
    world alone, at every position of the fast world.
    """
    steps, restart = 3, 1
    slow = (0.5 * fallback.SPEED, 0.25 * fallback.SPEED)
    for precision in PRECISIONS:
        for graph in modes(device):
            alone = {
                speed: _impacts(device, precision, [speed], steps, graph=graph) for speed in (fallback.SPEED, *slow)
            }
            for place in range(3):
                speeds = list(slow)
                speeds.insert(place, fallback.SPEED)
                records = _impacts(device, precision, speeds, steps, graph=graph)
                with test.subTest(precision=precision, graph=graph, place=place):
                    # The fixture: alone, only the fast cube restarts, in its second step, because of the
                    # contact geometry, and publishes that step.
                    for speed, single in alone.items():
                        counts = [record["stats"].predictor_fallbacks for record in single]
                        test.assertEqual(
                            counts, [int(speed == fallback.SPEED and step == restart) for step in range(steps)]
                        )
                    stats = alone[fallback.SPEED][restart]["stats"]
                    test.assertEqual(stats.variational["predictor_fallback"]["trigger"], "contact_geometry")
                    test.assertFalse(stats.rolled_back, f"{stats.status}: {stats.failure_reason}")
                    for step in range(steps):
                        test.assertEqual(
                            records[step]["entries"]["predictor_fallbacks"].tolist(),
                            [int(step == restart and other == place) for other in range(3)],
                        )
                    # The batch names the restart of that world alone. Its reason is the world's own failure,
                    # which leaves out the smallest failed sample (kept for the batch, not for each world).
                    named = records[restart]["stats"].variational["predictor_fallback_worlds"]
                    test.assertEqual([entry is not None for entry in named], [other == place for other in range(3)])
                    test.assertEqual(
                        named[place], {"trigger": "contact_geometry", "reason": "Invalid contact geometry: [2]"}
                    )
                    test.assertTrue(
                        stats.variational["predictor_fallback"]["reason"].startswith("Invalid contact geometry: [2, ")
                    )
                    for other, speed in enumerate(speeds):
                        assert_as_alone(
                            test, records, alone[speed], other, f"{precision} graph {graph} fast at {place}: {other}"
                        )


def _restarting(places, at, trigger):
    """Return ``(prepare, spoil)``: in step ``at`` the worlds at ``places`` restart from their step start.

    ``"domain"``: the first domain check of the step, that of the inertial
    prediction, reports those worlds outside. ``"contact_geometry"``: after the
    step's first contact evaluation, the status and the reported codes of those
    worlds are set as a rejected sample geometry sets them. Neither occurs by
    itself in the small scenes; the restart that follows is the solver's own.
    """
    current = {}

    def prepare(solver):
        if trigger == "domain":

            def first_outside(original, several):
                def reported(*args, **kwargs):
                    inside = original(*args, **kwargs)
                    if current.get("step") != at or current.get("done"):
                        return inside
                    current["done"] = True
                    if not several:
                        return False
                    return [flag and world not in places for world, flag in enumerate(inside)]

                return reported

            solver._domain = first_outside(solver._domain, False)
            solver._problem.domain_worlds = first_outside(solver._problem.domain_worlds, True)
            return
        batch = solver._contact._batch
        original = batch.evaluate

        def rejected(*args, **kwargs):
            result = original(*args, **kwargs)
            if current.get("step") == at and not current.get("done"):
                current["done"] = True
                code = int(ContactStatus.INVALID_GEOMETRY)
                for array, value in ((batch.flags, code), (batch.flag_seen, 1 << code)):
                    values = array.numpy().copy()
                    values[list(places)] = value
                    array.assign(values)
            return result

        batch.evaluate = rejected

    def spoil(step, control):
        current.update(step=step, done=False)

    return prepare, spoil


def test_restarts_by_world(test, device):
    """A world whose inertial prediction cannot be used restarts from its own step start, as alone.

    In the third step one world's prediction is reported outside its local
    domain, or its first contact evaluation as a rejected sample geometry. That
    world returns to its step start, is evaluated there and goes on; its record
    counts the restart. The other worlds keep their prediction: every world's
    step is the step of that world alone, the restarted one's with the same
    report.
    """
    worlds, steps, at = (0, 1, 2), 4, 2
    count = len(worlds)
    for kind, trigger in (("floating", "domain"), ("basic", "contact_geometry")):
        for precision in PRECISIONS:
            for graph in modes(device):
                alone = {world: run(device, kind, [world], precision, steps, graph=graph)[2] for world in worlds}
                restarted_alone = {}
                for place in range(count):
                    prepare, spoil = _restarting([0], at, trigger)
                    restarted = run(
                        device, kind, [worlds[place]], precision, steps, graph=graph, prepare=prepare, spoil=spoil
                    )[2]
                    restarted_alone[place] = restarted
                    prepare, spoil = _restarting([place], at, trigger)
                    _, _, records = run(
                        device, kind, list(worlds), precision, steps, graph=graph, prepare=prepare, spoil=spoil
                    )
                    with test.subTest(kind=kind, trigger=trigger, precision=precision, graph=graph, place=place):
                        # The fixture: alone, the world restarts in that step, publishes it, and the step
                        # is not the one it takes from its prediction.
                        stats = restarted[at]["stats"]
                        test.assertEqual(stats.predictor_fallbacks, 1)
                        test.assertEqual(stats.variational["predictor_fallback"]["trigger"], trigger)
                        test.assertFalse(stats.rolled_back, f"{stats.status}: {stats.failure_reason}")
                        test.assertNotEqual(restarted[at]["after"], alone[worlds[place]][at]["after"])
                        for step in range(steps):
                            expected = [int(step == at and other == place) for other in range(count)]
                            test.assertEqual(records[step]["entries"]["predictor_fallbacks"].tolist(), expected)
                            test.assertEqual(records[step]["stats"].predictor_fallbacks, int(step == at))
                        # The batch names the trigger of each world that restarted; one world's Stats name its own.
                        named = records[at]["stats"].variational["predictor_fallback_worlds"]
                        test.assertEqual(
                            [None if entry is None else entry["trigger"] for entry in named],
                            [trigger if other == place else None for other in range(count)],
                        )
                        if trigger == "domain":
                            test.assertEqual(named[place], dict(stats.variational["predictor_fallback"]))
                        else:
                            # A world's contact failure leaves out the smallest failed sample of the batch.
                            test.assertEqual(named[place]["reason"], "Invalid contact geometry: [2]")
                        test.assertNotIn("predictor_fallback_worlds", records[at - 1]["stats"].variational)
                        for other, world in enumerate(worlds):
                            assert_as_alone(
                                test,
                                records,
                                restarted if other == place else alone[world],
                                other,
                                f"{kind} {trigger} {precision} graph {graph} restarted {place}: {other}",
                            )
                # Two worlds restart in the same step, each as alone; the one between them does not.
                both = (0, count - 1)
                prepare, spoil = _restarting(list(both), at, trigger)
                _, _, records = run(
                    device, kind, list(worlds), precision, steps, graph=graph, prepare=prepare, spoil=spoil
                )
                with test.subTest(kind=kind, trigger=trigger, precision=precision, graph=graph, place="first and last"):
                    expected = [int(other in both) for other in range(count)]
                    test.assertEqual(records[at]["entries"]["predictor_fallbacks"].tolist(), expected)
                    test.assertEqual(records[at]["stats"].predictor_fallbacks, len(both))
                    for other, world in enumerate(worlds):
                        assert_as_alone(
                            test,
                            records,
                            restarted_alone[other] if other in both else alone[world],
                            other,
                            f"{kind} {trigger} {precision} graph {graph} restarted {both}: {other}",
                        )


def test_failure_beside_a_restart(test, device):
    """A world that fails its first evaluation while another restarts fails as alone; the restart is as alone.

    In the third step one world's first contact evaluation is reported as a rejected sample geometry, and
    the tets of another world arrive inverted. The first restarts from its step start and publishes; the
    second fails that same first evaluation with its inverted tet and is rolled back, with the record it
    has alone; the third steps on.
    """
    kind, worlds, steps, at = "basic", (0, 1, 2), 4, 2
    for precision in PRECISIONS:
        # ``_mirror_tets`` names a world by its place in the Model: alone, every world is the Model's world 0.
        boxes = {world: {"worlds": [0]} for world in worlds}
        alone = {world: run(device, kind, [world], precision, steps)[2] for world in worlds}

        def keep(box):
            def remember(solver):
                box["model"] = solver.model

            return remember

        for restarts, inverts in ((0, 1), (2, 0), (1, 2)):
            prepare, spoil = _restarting([0], at, "contact_geometry")
            restarted = run(device, kind, [worlds[restarts]], precision, steps, prepare=prepare, spoil=spoil)[2]
            box = boxes[worlds[inverts]]
            inverted = run(
                device, kind, [worlds[inverts]], precision, steps, prepare=keep(box), disturb=_mirror_tets(0, at, box)
            )[2]
            batch = {"worlds": list(range(len(worlds)))}
            restart, spoil = _restarting([restarts], at, "contact_geometry")

            def prepare(solver, restart=restart, batch=batch):
                batch["model"] = solver.model
                restart(solver)

            _, _, records = run(
                device,
                kind,
                list(worlds),
                precision,
                steps,
                prepare=prepare,
                spoil=spoil,
                disturb=_mirror_tets(inverts, at, batch),
            )
            with test.subTest(precision=precision, restarts=restarts, inverts=inverts):
                # The fixture: alone, the one restarts and publishes, the other fails its evaluation.
                test.assertEqual(restarted[at]["stats"].predictor_fallbacks, 1)
                test.assertFalse(restarted[at]["stats"].rolled_back)
                test.assertEqual(inverted[at]["stats"].status.value, "tet_inversion")
                test.assertTrue(inverted[at]["stats"].rolled_back)
                outcome = records[at]["worlds"]
                test.assertEqual(
                    (outcome[inverts]["status"], outcome[inverts]["phase"], outcome[inverts]["published"]),
                    ("tet_inversion", "evaluate", False),
                )
                test.assertEqual(outcome[inverts]["failure"], inverted[at]["stats"].failure_reason)
                test.assertTrue(outcome[restarts]["published"])
                entries = records[at]["entries"]["predictor_fallbacks"].tolist()
                test.assertEqual(entries, [int(other == restarts) for other in range(len(worlds))])
                for other, world in enumerate(worlds):
                    expected = restarted if other == restarts else inverted if other == inverts else alone[world]
                    assert_as_alone(
                        test, records, expected, other, f"{precision} restart {restarts} inverted {inverts}: {other}"
                    )


def test_restarted_world_without_a_trial(test, device):
    """A restarted world that accepts no trial is rolled back with the failure of that world alone.

    In the third step one world restarts from its step start and no
    factorization succeeds for it: it stops at its restart point. Publishing
    that point would discard the step-start momentum, so it is rolled back
    under every policy. Where the policy alone would have published the stop,
    the world's failure names the restart, as the failure of one world does;
    where the policy rolls the stop back anyway, it does not. The other worlds
    are not affected.
    """
    kind, worlds, steps, at = "floating", (0, 1, 2), 4, 2
    count = len(worlds)

    def both(places):
        restart, starve = _restarting(places, at, "domain"), _unfactored(places, at)

        def prepare(solver):
            restart[0](solver)
            starve[0](solver)

        def spoil(step, control):
            restart[1](step, control)
            starve[1](step, control)

        return {"prepare": prepare, "spoil": spoil}

    for precision in PRECISIONS:
        for policy in ("strict", "current_iterate"):
            options = {"publish_policy": policy}
            alone = {world: run(device, kind, [world], precision, steps, **options)[2] for world in worlds}
            for place in range(count):
                stuck = run(device, kind, [worlds[place]], precision, steps, **both([0]), **options)[2]
                _, _, records = run(device, kind, list(worlds), precision, steps, **both([place]), **options)
                with test.subTest(precision=precision, policy=policy, place=place):
                    # The fixture: alone, the world restarts, exhausts the regularizations without a trial
                    # and is rolled back; only where the policy would publish the stop does the failure
                    # name the restart.
                    stats = stuck[at]["stats"]
                    test.assertEqual(stats.status.value, "regularization_exhausted")
                    test.assertEqual(stats.predictor_fallbacks, 1)
                    test.assertEqual(stats.variational["accepted_count"], 0)
                    test.assertTrue(stats.rolled_back)
                    named = stats.failure_reason.startswith("Restarted step (domain: ")
                    test.assertEqual(named, policy == "current_iterate", stats.failure_reason)
                    outcome = records[at]["worlds"][place]
                    test.assertEqual((outcome["status"], outcome["published"]), ("regularization_exhausted", False))
                    test.assertEqual(outcome["failure"], stats.failure_reason)
                    for other, world in enumerate(worlds):
                        assert_as_alone(
                            test,
                            records,
                            stuck if other == place else alone[world],
                            other,
                            f"{precision} {policy} stuck {place}: {other}",
                        )


def _halved(places, at):
    """Return ``(decided, spoil)``: the full-step trials of step ``at`` are rejected for the worlds at ``places``.

    ``decided`` replaces ``iteration.decide_trial``. The device decides every
    trial as it does; for those worlds the decision on a trial at the full
    step is then overwritten on the device and in the decisions the loop
    reads, as a rejection the merit did not earn. They go on to half the
    step, whose trial the device decides alone.
    """
    current, original = {}, iteration.decide_trial

    def decided(solver, residual, eps):
        trial = original(solver, residual, eps)
        problem = solver._problem
        if current.get("step") != at or float(problem.alpha.numpy()[0]) != 1.0:
            return trial
        mask = problem.accept_mask.numpy().copy()
        rejected = iteration_device.TRIAL_REJECTED
        for place in places:
            if problem.trials[place].inside:
                mask[place] = 0
                problem.trials[place] = problem.trials[place]._replace(
                    status=rejected, armijo=False, resnorm=False, improved=False
                )
        problem.accept_mask.assign(mask)
        return problem.trials[0]

    def spoil(step, control):
        current["step"] = step

    return decided, spoil


def test_worlds_leave_the_line_search_at_different_steps(test, device):
    """Worlds that accept trials at different step lengths of one line search each take their own.

    The small scenes accept every trial at the full step (measured on all
    three worlds of each, 12 to 30 steps, both precisions), so the shorter
    step is forced: in the third step of the batch one world's full-step
    trials are rejected by hand and it accepts at half the step, while the
    others accept the full step in the same searches.
    """
    kind, worlds, steps, at = "floating", (0, 1, 2), 4, 2
    count = len(worlds)
    for precision in PRECISIONS:
        for graph in modes(device):
            alone = {world: run(device, kind, [world], precision, steps, graph=graph)[2] for world in worlds}
            for place in range(count):
                decided, spoil = _halved([0], at)
                with patch.object(iteration, "decide_trial", decided):
                    halved = run(device, kind, [worlds[place]], precision, steps, graph=graph, spoil=spoil)[2]
                decided, spoil = _halved([place], at)
                with patch.object(iteration, "decide_trial", decided):
                    _, _, records = run(device, kind, list(worlds), precision, steps, graph=graph, spoil=spoil)
                with test.subTest(precision=precision, graph=graph, place=place):
                    # The fixture: alone, the world accepts at half the step in that step and takes another
                    # path than it does unforced; the others accept the full step.
                    entry = halved[at]["entries"][0]
                    test.assertEqual(float(entry["accepted_alpha"]), 0.5)
                    test.assertTrue(halved[at]["after"] != alone[worlds[place]][at]["after"])
                    alphas = records[at]["entries"]["accepted_alpha"].tolist()
                    test.assertEqual(alphas, [0.5 if other == place else 1.0 for other in range(count)])
                    searches = records[at]["entries"]["line_search_iterations"].tolist()
                    test.assertGreater(
                        searches[place], max(searches[other] for other in range(count) if other != place)
                    )
                    for other, world in enumerate(worlds):
                        expected = halved if other == place else alone[world]
                        assert_as_alone(
                            test, records, expected, other, f"{precision} graph={graph} halved {place}: {other}"
                        )


def test_last_searching_world_fails_its_solve(test, device):
    """A linear solve that no world passes sends the worlds still searching to the next regularization.

    The world that iterates longest loses its factors when it is the only one
    still searching: no world enters that solve.
    """
    kind, worlds, precision, steps = "floating", (0, 1), "fp64", 3
    for graph in modes(device):
        alone = {world: run(device, kind, [world], precision, steps, graph=graph)[2] for world in worlds}
        counts = [[alone[world][step]["stats"].nonlinear_iterations for world in worlds] for step in range(steps)]
        # The fixture: a step in which the second world iterates longer than the first.
        step = next((index for index, (first, second) in enumerate(counts) if first < second), None)
        test.assertIsNotNone(step, counts)
        # The world's factorizations of the step: one per iteration but the converged one. This is the first
        # that the other world, converged by then, takes no part in.
        call = counts[step][0] + 1
        entry = ("factor_actor_preconditioner", "_status", MonolithicLinearStatus.NON_POSITIVE_PIVOT)
        prepare, spoil = _failing([0], *entry, step=step, call=call)
        single = run(device, kind, [worlds[1]], precision, steps, graph=graph, prepare=prepare, spoil=spoil)[2]
        test.assertEqual(single[step]["stats"].regularization_retries, 1)
        fail, arm = _failing([1], *entry, step=step, call=call)
        masks, recording = [], [False]

        def prepare_batch(solver, fail=fail, masks=masks, recording=recording):
            fail(solver)
            original = solver._problem.set_participation

            def recorded(selected):
                if selected is not None and recording[0]:
                    masks.append(tuple(bool(each) for each in selected))
                return original(selected)

            solver._problem.set_participation = recorded

        def spoil_batch(index, control, arm=arm, recording=recording, step=step):
            recording[0] = index == step
            arm(index, control)

        _, _, records = run(
            device, kind, list(worlds), precision, steps, graph=graph, prepare=prepare_batch, spoil=spoil_batch
        )
        assert_as_alone(test, records, alone[worlds[0]], 0, "world 0")
        assert_as_alone(test, records, single, 1, "world 1")
        test.assertEqual(records[step]["entries"]["regularization_retries"].tolist(), [0, 1])
        # The solve that failed was asked for the second world alone.
        test.assertEqual(masks[call - 1], (False, True), masks)


def test_publication_reads_each_worlds_trials(test, device):
    """Whether a stopped world may be published follows the trials that world accepted, not the batch's."""
    kind, worlds, precision = "floating", (0, 1), "fp64"
    options = {"publish_policy": "last_accepted", "newton_max_iterations": 1}
    alone = [run(device, kind, [world], precision, 1, **options)[2][0]["stats"] for world in worlds]
    expected = [(stats.status, stats.variational["accepted_count"]) for stats in alone]
    # The fixture: every world accepted a trial, so the count of the batch is no world's own; and one of
    # them stopped, so that the count decides its publication.
    test.assertTrue(all(accepted > 0 for _, accepted in expected), expected)
    test.assertIn("NONLINEAR_MAX_ITERATIONS", [status.name for status, _ in expected])
    seen = []

    def prepare(solver):
        original = solver._can_publish_world

        def recorded(status, accepted, unmoved):
            seen.append((status, accepted))
            # No world restarted from its step start in this step.
            test.assertFalse(unmoved)
            return original(status, accepted, unmoved)

        solver._can_publish_world = recorded

    _, _, records = run(device, kind, list(worlds), precision, 1, prepare=prepare, **options)
    test.assertEqual(seen, expected)
    # The batch counts the accepted trials of all its worlds.
    test.assertEqual(records[0]["stats"].variational["accepted_count"], sum(accepted for _, accepted in expected))


def test_problem_binds_contact_storage_once(test, device):
    """With two worlds the Problem binds the contact's energy and flags in place, the same storage every time.

    The contact's energy of several worlds is a slice of the pool's rows: two
    rows of every world, then their absolute rows. A view that were made anew
    and not contiguous at every access would be copied by every evaluation and
    change the key of the evaluation graph.
    """
    kind, worlds, steps = "basic", (0, 1), 3
    count = len(worlds)

    def pointers(problem):
        """Where the bound energies (an energy without absolute rows has ``None``) and flags lie."""
        energies = tuple((e.ptr, None if a is None else a.ptr) for e, a in problem.energies)
        return energies, tuple(flags.ptr for flags, _, _ in problem.checks)

    def recording(seen):
        def prepare(solver):
            problem = solver._problem
            original = problem._bind_evaluation

            def bound():
                original()
                seen.append((len(problem._evaluation_copies), *pointers(problem)))

            problem._bind_evaluation = bound

        return prepare

    for precision in PRECISIONS:
        seen = []
        solver, _, records = run(device, kind, list(worlds), precision, steps, prepare=recording(seen))
        problem, contact = solver._problem, solver._contact
        with test.subTest(precision=precision):
            # The fixture: the steps evaluate many times, with contact in use.
            test.assertGreater(len(seen), 3 * steps)
            test.assertTrue(any(min(record["entries"]["contact_used"].tolist()) > 0 for record in records))
            # Nothing is copied, and every evaluation binds the same arrays.
            test.assertEqual({copies for copies, _, _ in seen}, {0})
            test.assertEqual(len(set(seen)), 1)
            # The contact's rows: two of each world, the absolute rows behind them, in the pool's storage.
            rows = contact.pool.energy.result
            energy, absolute = contact.energy, contact.absolute_energy
            test.assertEqual((energy.shape[0], absolute.shape[0]), (2 * count, 2 * count))
            test.assertTrue(energy.is_contiguous and absolute.is_contiguous)
            test.assertEqual(energy.ptr, rows.ptr)
            test.assertEqual(absolute.ptr, rows[2 * count : 4 * count].ptr)
            test.assertIn((energy.ptr, absolute.ptr), pointers(problem)[0])
            # The contact's flags are bound as they are: one entry per world.
            test.assertEqual(contact.flags.shape[0], count)
            test.assertIn(contact.flags.ptr, pointers(problem)[1])


def test_capture_takes_one_world(test, device):
    """A state capture describes one world: a solver of several refuses, the world alone is captured."""
    solver, state, _ = run(device, "capsule", [0, 1], "fp64", 1)
    with test.assertRaisesRegex(ValueError, "capture describes one world; the solver holds 2"):
        inspection.capture(solver, state)
    solver, state, _ = run(device, "capsule", [1], "fp64", 1)
    test.assertIn("arrays", inspection.capture(solver, state))


class TestMonolithicSolverMultiWorld(unittest.TestCase):
    pass


for function in (
    test_worlds_step_as_alone,
    test_start_from_a_reset_state,
    test_batch_failures,
    test_refused_world_is_rolled_back,
    test_refused_state_is_rolled_back,
    test_refused_output_state,
    test_repaired_world_goes_on,
    test_root_controls_are_reported_by_world,
    test_driven_roots_by_world,
    test_publish_policies_by_world,
    test_batch_statistics_summarize_the_worlds,
    test_tet_inversion_fails_its_world,
    test_inversion_after_published_steps,
    test_two_tets_in_every_world,
    test_contact_overflow_fails_its_world,
    test_dropped_candidates_fail_their_world,
    test_contact_failures_after_published_steps,
    test_trial_failures_by_world,
    test_invalid_contact_envelope_fails_its_world,
    test_contact_pairs_by_world,
    test_solves_leave_concluded_worlds_out,
    test_linear_failures_by_world,
    test_world_without_an_accepted_trial,
    test_impact_restarts_its_world,
    test_restarts_by_world,
    test_failure_beside_a_restart,
    test_restarted_world_without_a_trial,
    test_worlds_leave_the_line_search_at_different_steps,
    test_last_searching_world_fails_its_solve,
    test_publication_reads_each_worlds_trials,
    test_problem_binds_contact_storage_once,
    test_capture_takes_one_world,
):
    add_function_test(TestMonolithicSolverMultiWorld, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
