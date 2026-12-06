# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the reset of selected worlds of a solver of several worlds, and its checkpoints."""

import gc
import os
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.world_fields import STANDARD
from newton.tests import test_monolithic_solver_predictor_fallback as fallback
from newton.tests.test_monolithic_solver_multi_world import PRECISIONS, assert_as_alone, modes, run, world_slices
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

#: What a caller writes before a reset: the coordinates and rates of the worlds it resets.
COORDINATES = ("joint_q", "joint_qd", "particle_q", "particle_qd")


def coordinates(solver, state):
    """The coordinates and rates of every world: ``{name: [values of world 0, ...]}``."""
    worlds = solver._states.worlds
    values = {}
    for name in COORDINATES:
        array = getattr(state, name)
        if array.size:
            world = worlds.world(STANDARD[name]).numpy()
            values[name] = [array.numpy()[world == index].copy() for index in range(worlds.count)]
    return values


def write(solver, state, world, values, source=None):
    """Write the coordinates and rates ``values`` hold for world ``source`` into world ``world`` of ``state``."""
    worlds = solver._states.worlds
    source = world if source is None else source
    for name, parts in values.items():
        array = getattr(state, name)
        data = array.numpy().copy()
        data[worlds.world(STANDARD[name]).numpy() == world] = parts[source]
        array.assign(data)


def mask_of(solver, places, *, also_global=False):
    """The reset mask that selects the worlds at ``places``."""
    count = solver._states.worlds.count
    values = [index in places for index in range(count)] + [also_global]
    return wp.array(values, dtype=wp.bool, device=solver.model.device)


def _resetting(places, at, box, *, alone=False):
    """Return ``(prepare, disturb)``: before step ``at`` the worlds at ``places`` go back to where they were.

    The caller writes the coordinates and rates they had after the first step,
    a state in motion that differs from world to world, and resets them: with
    ``reset`` and a mask, or, for a solver of that world alone, with
    ``reset_state``. ``box`` receives what the reset left of every world.
    """

    def prepare(solver):
        box["solver"] = solver

    def disturb(step, state):
        solver = box["solver"]
        if step == 1:
            box["moving"] = coordinates(solver, state)
        if step != at:
            return
        for place in places:
            write(solver, state, place, box["moving"])
        before = world_slices(solver, state)
        if alone:
            solver.reset_state(state, dt=mws.DT)
        else:
            solver.reset(state, mask_of(solver, places))
        box["before"], box["after"] = before, world_slices(solver, state)

    return prepare, disturb


def test_reset_worlds_as_alone(test, device):
    """A reset world goes on as that world alone after ``reset_state``; the others are not touched.

    Before the fourth step the selected worlds are put back to the coordinates
    and rates they had after the first step, and reset. The reset writes no byte of any other world, and
    from there every world steps as it does alone: a reset world as the world
    alone that was put back and reset with ``reset_state`` before the same
    step, the others as if nothing had happened. The floating scene rebuilds
    each reset world's native root pose from its own root coordinates.
    """
    worlds, steps, at = (0, 1, 2), 6, 3
    count = len(worlds)
    for kind in ("basic", "floating", "capsule"):
        for precision in PRECISIONS:
            for graph in modes(device):
                options = {"graph": graph}
                alone = {world: run(device, kind, [world], precision, steps, **options)[2] for world in worlds}
                put_back = {}
                for place, world in enumerate(worlds):
                    prepare, disturb = _resetting([0], at, {}, alone=True)
                    put_back[place] = run(
                        device, kind, [world], precision, steps, prepare=prepare, disturb=disturb, **options
                    )[2]
                for places in ((1,), (0, 2)):
                    box = {}
                    prepare, disturb = _resetting(places, at, box)
                    _, _, records = run(
                        device, kind, list(worlds), precision, steps, prepare=prepare, disturb=disturb, **options
                    )
                    with test.subTest(kind=kind, precision=precision, graph=graph, places=places):
                        for place in range(count):
                            changed = [
                                name for name in box["after"] if box["after"][name][place] != box["before"][name][place]
                            ]
                            if place in places:
                                # The fixture: the reset changed the world, and the world then steps differently.
                                test.assertTrue(changed)
                                test.assertNotEqual(put_back[place][at]["after"], alone[worlds[place]][at]["after"])
                            else:
                                test.assertEqual(changed, [], f"the reset wrote world {place}")
                        for place, world in enumerate(worlds):
                            assert_as_alone(
                                test,
                                records,
                                put_back[place] if place in places else alone[world],
                                place,
                                f"{kind} {precision} graph {graph} reset {places}: {place}",
                            )


#: Ways a world of the floating scene cannot start a history, each found by another check of a reset.
SPOILED = ("nonfinite", "root not unit", "hinge too fast", "body too fast")


def _spoil(solver, state, world, what):
    """Give world ``world`` of the floating scene coordinates or rates that cannot start a history.

    The world's coordinates begin with its floating root (position, then quaternion) and its rates with the
    root's six, followed by the hinges of the tree; its last coordinates and rates are a free body's.
    """
    worlds = solver._states.worlds
    name = "joint_q" if what in ("nonfinite", "root not unit") else "joint_qd"
    array = getattr(state, name)
    data = array.numpy().copy()
    own = np.flatnonzero(worlds.world(STANDARD[name]).numpy() == world)
    if what == "nonfinite":
        data[own[-1]] = np.nan
    elif what == "root not unit":
        data[own[3:7]] *= 2.0
    else:
        # dt * |omega| >= 1: of a hinge of the tree, or of the free body.
        data[own[6] if what == "hinge too fast" else own[-1]] = 2.0 / mws.DT
    array.assign(data)


def test_reset_refuses_bad_worlds(test, device):
    """A selected world that cannot be reset is named, and then no world is reset; other worlds do not matter."""
    kind, worlds = "floating", (0, 1, 2)
    for precision in PRECISIONS:
        solver, state, _ = run(device, kind, list(worlds), precision, 2)
        single, alone, _ = run(device, kind, [worlds[1]], precision, 2)
        messages = set()
        for what in SPOILED:
            with test.subTest(precision=precision, what=what):
                # Alone, the world's reset is refused; that message is the world's in the batch.
                bad = single._states.copy(alone)
                _spoil(single, bad, 0, what)
                with test.assertRaises(ValueError) as refused:
                    single.reset_state(bad, dt=mws.DT)
                expected = str(refused.exception)
                messages.add(expected)
                for selected, bad_places in (((0, 1), (1,)), ((0, 1, 2), (0, 2)), ((1,), (1,))):
                    spoiled = solver._states.copy(state)
                    for place in bad_places:
                        _spoil(solver, spoiled, place, what)
                    before = world_slices(solver, spoiled)
                    with test.assertRaises(ValueError) as refused:
                        solver.reset(spoiled, mask_of(solver, selected))
                    message = str(refused.exception)
                    for place in range(len(worlds)):
                        test.assertEqual(f"world {place}: " in message, place in bad_places, message)
                    test.assertIn(f"world {bad_places[0]}: {expected}", message)
                    # Nothing was reset: the state is as the caller gave it, the good selected worlds included.
                    test.assertEqual(world_slices(solver, spoiled), before)
                # A world that is not selected may hold anything: the others are reset as if it were sound.
                spoiled, sound = solver._states.copy(state), solver._states.copy(state)
                _spoil(solver, spoiled, 2, what)
                before = world_slices(solver, spoiled)
                solver.reset(spoiled, mask_of(solver, (0, 1)))
                solver.reset(sound, mask_of(solver, (0, 1)))
                after, reference = world_slices(solver, spoiled), world_slices(solver, sound)
                for name, values in after.items():
                    test.assertEqual(values[2], before[name][2], name)
                    test.assertEqual(values[:2], reference[name][:2], name)
        # The fixture: each way is found by a check of its own.
        test.assertEqual(len(messages), len(SPOILED), messages)


def test_reset_arguments(test, device):
    """The mask, the flags and the step of a reset."""
    kind, worlds, precision = "floating", (0, 1, 2), "fp64"
    solver, state, _ = run(device, kind, list(worlds), precision, 2)
    states = solver._states
    count = len(worlds)

    def reset(*args, **kwargs):
        copy = states.copy(state)
        solver.reset(copy, *args, **kwargs)
        return world_slices(solver, copy), copy

    unchanged = world_slices(solver, state)
    everything = reset()[0]
    test.assertTrue(
        all(
            everything[name][world] != unchanged[name][world]
            for name in ("_monolithic_coupled.force_generation",)
            for world in range(count)
        )
    )
    # Every world: no mask, a mask of every world, and ``reset_state``.
    test.assertEqual(reset(mask_of(solver, range(count)))[0], everything)
    copy = states.copy(state)
    solver.reset_state(copy, dt=mws.DT)
    test.assertEqual(world_slices(solver, copy), everything)
    # No world: an empty selection, and the entry of the entities of no world alone.
    test.assertEqual(reset(mask_of(solver, ()))[0], unchanged)
    test.assertEqual(reset(mask_of(solver, (), also_global=True))[0], unchanged)
    # That entry does not add to a selection.
    one = reset(mask_of(solver, (1,)))[0]
    test.assertEqual(reset(mask_of(solver, (1,), also_global=True))[0], one)
    for name, values in one.items():
        test.assertEqual((values[0], values[2]), (unchanged[name][0], unchanged[name][2]), name)
        test.assertEqual(values[1], everything[name][1], name)
    # The deprecated mask of the worlds alone selects the same worlds.
    legacy = wp.array([False, True, False], dtype=wp.bool, device=solver.model.device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        test.assertEqual(reset(legacy)[0], one)
    test.assertTrue(any(issubclass(warning.category, DeprecationWarning) for warning in caught))
    for bad, error in (
        (wp.zeros(count + 2, dtype=wp.bool, device=solver.model.device), ValueError),
        (wp.zeros(count + 1, dtype=int, device=solver.model.device), TypeError),
        (np.zeros(count + 1, dtype=bool), TypeError),
    ):
        with test.assertRaises(error):
            solver.reset(states.copy(state), bad)
    # The history is reset whole.
    test.assertEqual(reset(None, newton.StateFlags.ALL)[0], everything)
    for flags in (newton.StateFlags.JOINT_Q, 0, int(newton.StateFlags.ALL) | (1 << 30)):
        with test.assertRaisesRegex(ValueError, "StateFlags.ALL"):
            solver.reset(states.copy(state), None, flags)
    # The step: the one the worlds record, or the one given, which the reset worlds then record.
    half = 0.5 * mws.DT
    slices, copy = reset(mask_of(solver, (1,)), dt=half)
    recorded = copy._monolithic_coupled.last_dt.numpy()
    test.assertEqual(
        recorded.tolist(), [recorded.dtype.type(mws.DT), recorded.dtype.type(half), recorded.dtype.type(mws.DT)]
    )
    test.assertNotEqual(slices["_monolithic_coupled.joint_vsym"][1], one["_monolithic_coupled.joint_vsym"][1])
    # Without a step, a world is reset at the step it records itself, not at another world's.
    kept = states.copy(copy)
    solver.reset(kept, mask_of(solver, (1,)))
    test.assertEqual(world_slices(solver, kept), slices)
    # Worlds that record different steps need the step to be given.
    with test.assertRaisesRegex(ValueError, "different steps"):
        solver.reset(states.copy(copy), mask_of(solver, (0, 1)))
    solver.reset(states.copy(copy), mask_of(solver, (0, 2)))
    again = states.copy(copy)
    solver.reset(again, mask_of(solver, (0, 1)), dt=mws.DT)
    for name, values in world_slices(solver, again).items():
        test.assertEqual(values[:2], everything[name][:2], name)
        test.assertEqual(values[2], unchanged[name][2], name)
    # A state that is not this solver's has no step to take; nor has a world whose record is spoiled.
    with test.assertRaisesRegex(ValueError, "pass dt"):
        solver.reset(solver.model.state())
    spoiled = states.copy(state)
    recorded = spoiled._monolithic_coupled.last_dt.numpy().copy()
    recorded[1] = np.nan
    spoiled._monolithic_coupled.last_dt.assign(recorded)
    with test.assertRaisesRegex(ValueError, r"records no step for the selected worlds \[1\]"):
        solver.reset(spoiled, mask_of(solver, (0, 1)))
    solver.reset(spoiled, mask_of(solver, (0, 2)))


def everything(solver, state):
    """The bytes of every array of a state, those that describe the whole batch included."""
    return {name: array.numpy().tobytes() for name, array, _, _ in solver._states.copy_fields(state, state)}


def test_reset_of_some_worlds_keeps_the_batch(test, device):
    """A reset of some worlds does not make a foreign state this solver's; a reset of every world does.

    A state whose configuration or layout identity is another solver's is
    refused by a step. The reset of one world would leave the other worlds
    with the history they have under an identity that says it is this
    solver's: it is refused and nothing is written. ``reset_state`` and the
    reset of every world rebuild every world's history and adopt the state.
    """
    kind, worlds, precision = "floating", (0, 1, 2), "fp64"
    solver, state, _ = run(device, kind, list(worlds), precision, 2)
    states = solver._states
    batch = [name for name, element_class in states.classes.items() if element_class == "batch"]
    test.assertIn("config_digest", batch)
    edited_fields = [name for name in ("config_digest", "layout_digest", "schema_version") if name in batch]
    test.assertGreater(len(edited_fields), 1, batch)
    for name in edited_fields:
        with test.subTest(field=name):
            foreign = states.copy(state)
            array = getattr(foreign._monolithic_coupled, name)
            values = array.numpy().copy()
            values.flat[0] += 1
            array.assign(values)
            # The fixture: the state is no longer this solver's.
            with test.assertRaises(ValueError):
                states.validate(foreign)
            before = everything(solver, foreign)
            for places in ((1,), (0, 2)):
                with test.assertRaisesRegex(ValueError, "needs a state of this solver"):
                    solver.reset(foreign, mask_of(solver, places))
                test.assertEqual(everything(solver, foreign), before)
            # Every world: the state is adopted, by either entry alike.
            adopted = states._copy_unchecked(foreign)
            solver.reset_state(adopted, dt=mws.DT)
            solver.reset(foreign, mask_of(solver, range(len(worlds))), dt=mws.DT)
            test.assertEqual(everything(solver, foreign), everything(solver, adopted))
            states.validate(foreign)
    # The same solver resets again and again from one scratch state: each reset starts from the state given.
    first, second = states.copy(state), states.copy(state)
    solver.reset(first, mask_of(solver, (1,)))
    write(solver, second, 1, coordinates(solver, state), source=0)
    solver.reset(second, mask_of(solver, (1,)))
    again = states.copy(state)
    solver.reset(again, mask_of(solver, (1,)))
    test.assertEqual(everything(solver, again), everything(solver, first))
    test.assertNotEqual(everything(solver, second), everything(solver, first))


def test_reset_of_one_world(test, device):
    """A solver of one world resets as ``reset_state`` does, whether its Model has a world or none."""
    kind, precision = "floating", "fp64"
    for form in ("replicate", "global"):
        gc.collect()
        model = mws.build_model(kind, [1], device=device, form=form)
        solver = mws.make_solver(model, kind, precision=precision)
        state, control = solver.create_state(dt=mws.DT), solver.create_control()
        for step in range(2):
            mws.set_control(control, kind, [1], step)
            solver.step(state, state, control, None, mws.DT)
        unchanged = world_slices(solver, state)
        expected = solver._states.copy(state)
        solver.reset_state(expected, dt=mws.DT)
        expected = world_slices(solver, expected)
        test.assertNotEqual(expected, unchanged)
        # The mask holds the Model's one world, then the entities of no world. The solver's world is the one
        # its bodies and particles are in: world 0 of the replicated Model, no world of the global one.
        test.assertEqual(int(model.world_count), 1)
        home = int(model.body_world.numpy()[0])
        test.assertEqual(home, 0 if form == "replicate" else -1)
        selecting, other = ([True, False], [False, True]) if home == 0 else ([False, True], [True, False])
        cases = ((None, expected), (selecting, expected), (other, unchanged), ([False, False], unchanged))
        for mask, result in cases:
            with test.subTest(form=form, mask=mask):
                copy = solver._states.copy(state)
                solver.reset(copy, None if mask is None else wp.array(mask, dtype=wp.bool, device=model.device))
                test.assertEqual(world_slices(solver, copy), result)
        # A refused reset leaves the state as it was, and raises what ``reset_state`` raises.
        bad = solver._states.copy(state)
        _spoil(solver, bad, 0, "hinge too fast")
        before = world_slices(solver, bad)
        with test.assertRaises(ValueError) as refused:
            solver.reset_state(solver._states._copy_unchecked(bad), dt=mws.DT)
        expected_message = str(refused.exception)
        with test.assertRaises(ValueError) as refused:
            solver.reset(bad)
        test.assertEqual(str(refused.exception), expected_message)
        test.assertEqual(world_slices(solver, bad), before)
    # One world is one world: a Model with entities in a world and in none is refused at construction, so the
    # world of the first body is the world of them all.
    builder = newton.ModelBuilder(gravity=mws.GRAVITY)
    builder.replicate(mws.template(kind, device), 1)
    mws._free_body(builder, wp.transform((0.3, 0.0, 0.2), wp.quat_identity()), "outside")
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=builder.ShapeConfig(density=0.0, margin=0.0))
    mixed = builder.finalize(device=device)
    test.assertEqual(sorted(set(mixed.body_world.numpy().tolist())), [-1, 0])
    with test.assertRaisesRegex(ValueError, "share one valid world"):
        mws.make_solver(mixed, kind, precision=precision)


def test_reset_makes_the_initial_checks(test, device):
    """The reset of one world makes the checks ``reset_state`` makes after it: self-collision and tet contact."""
    gc.collect()
    solver = fallback.stacked_impact_solver(device, "fp64")[1]
    test.assertIsNotNone(solver._tet_contact)
    with warnings.catch_warnings():
        # The stacked cubes start pre-compressed, which the check reports as a warning.
        warnings.simplefilter("ignore", RuntimeWarning)
        state = solver.create_state(dt=fallback.DT)
        for entry in (solver.reset_state, solver.reset):
            with (
                patch.object(solver._self_collision, "check", wraps=solver._self_collision.check) as overlap,
                patch.object(solver._tet_contact, "check", wraps=solver._tet_contact.check) as intersection,
            ):
                if entry is solver.reset:
                    entry(state)
                else:
                    entry(state, dt=fallback.DT)
            with test.subTest(entry=entry.__name__):
                overlap.assert_called_once_with(state)
                intersection.assert_called_once_with(state.particle_q)


def test_checkpoint_of_several_worlds(test, device):
    """A checkpoint of several worlds continues as the run it was taken from, in the same solver or a new one."""
    worlds, first, more = (0, 1, 2), 3, 3
    for kind in ("basic", "floating"):
        for precision in PRECISIONS:
            solver, state, records = run(device, kind, list(worlds), precision, first + more)
            reference = [record["after"] for record in records]
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "batch.npz")

                def stepped(kind=kind, precision=precision, path=path, listed=worlds):
                    """A new solver of the worlds ``listed`` stepped to the checkpoint, which the first one saves."""
                    gc.collect()
                    model = mws.build_model(kind, list(listed), device=device)
                    other = mws.make_solver(model, kind, precision=precision)
                    current, control = other.create_state(dt=mws.DT), other.create_control()
                    for step in range(first):
                        mws.set_control(control, kind, list(listed), step)
                        other.step(current, current, control, None, mws.DT)
                    return other, current, control

                other, current, control = stepped()
                other.save_checkpoint(current, path)
                with test.subTest(kind=kind, precision=precision):
                    test.assertEqual(world_slices(other, current), reference[first - 1])
                    # The same solver, into another of its states; and a solver that has not stepped.
                    loaded = other.create_state(dt=mws.DT)
                    other.load_checkpoint(loaded, path)
                    test.assertEqual(world_slices(other, loaded), reference[first - 1])
                    gc.collect()
                    fresh = mws.make_solver(
                        mws.build_model(kind, list(worlds), device=device), kind, precision=precision
                    )
                    restored, fresh_control = fresh.create_state(dt=mws.DT), fresh.create_control()
                    fresh.load_checkpoint(restored, path)
                    for step in range(first, first + more):
                        for run_solver, run_state, run_control in (
                            (other, loaded, control),
                            (fresh, restored, fresh_control),
                        ):
                            mws.set_control(run_control, kind, list(worlds), step)
                            run_solver.step(run_state, run_state, run_control, None, mws.DT)
                            test.assertEqual(world_slices(run_solver, run_state), reference[step], step)
                    # Another batch does not take it: fewer worlds, or the same worlds in another order.
                    for listed in ((worlds[1],), (2, 0, 1)):
                        stranger, theirs, _ = stepped(listed=listed)
                        before = world_slices(stranger, theirs)
                        with test.assertRaises(ValueError):
                            stranger.load_checkpoint(theirs, path)
                        test.assertEqual(world_slices(stranger, theirs), before)
            del solver, state


class TestMonolithicSolverWorldReset(unittest.TestCase):
    pass


for function in (
    test_reset_worlds_as_alone,
    test_reset_refuses_bad_worlds,
    test_reset_arguments,
    test_reset_of_some_worlds_keeps_the_batch,
    test_reset_of_one_world,
    test_reset_makes_the_initial_checks,
    test_checkpoint_of_several_worlds,
):
    add_function_test(TestMonolithicSolverWorldReset, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
