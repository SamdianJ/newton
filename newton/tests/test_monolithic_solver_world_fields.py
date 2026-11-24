# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check element classes of the solver state, copies restricted to worlds and acceptance by copy."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import world_fields
from newton._src.solvers.monolithic.problem import (
    STEP_CLASSES,
    _copy_flag,
    _energy_terms,
    _finite,
    _MonolithicProblem,
)
from newton._src.solvers.monolithic.producers import _rotation_domain
from newton._src.solvers.monolithic.state_checks import scalar_view
from newton.tests.test_monolithic_material_state import scene
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

WORLDS = 3
# Element counts of a synthetic three-world layout; ``cable_twist`` is empty on purpose.
SIZES = {
    "particle": 7,
    "body": 4,
    "joint_coord": 5,
    "joint_dof": 5,
    "tree_joint": 3,
    "tree_dof": 4,
    "link": 3,
    "rigid": 3,
    "floating_root": 3,
    "cable_theta": 4,
    "cable_twist": 0,
}
# (name, element class, dtype, columns of a 2-D scalar array or None)
FIELDS = (
    ("particle_q", "particle", wp.vec3d, None),
    ("particle_f", "particle", wp.vec3, None),
    ("body_q", "body", wp.transform, None),
    ("contact_body_force", "body", wp.spatial_vectord, None),
    ("joint_q", "joint_coord", wp.float32, None),
    ("contact_joint_force", "joint_dof", wp.float64, None),
    ("joint_vsym", "tree_joint", wp.float64, 6),
    ("joint_step", "tree_dof", wp.float32, None),
    ("link_omega", "link", wp.vec3d, None),
    ("rigid_rotation", "rigid", wp.quatd, None),
    ("floating_com", "floating_root", wp.vec3, None),
    ("floating_rotation", "floating_root", wp.quat, None),
    ("cable_theta", "cable_theta", wp.float64, None),
    ("cable_ref_twist", "cable_twist", wp.float64, None),
    ("force_generation", "world", wp.int64, None),
    ("force_valid", "world", wp.int32, None),
    ("config_digest", "batch", wp.uint8, None),
)


def _partition(device):
    """Every nonempty class has elements in each of the three worlds."""
    partition = world_fields.WorldPartition(WORLDS, device=device)
    for name, size in SIZES.items():
        worlds = np.sort(np.arange(size) % WORLDS).astype(np.int32)
        if name == "particle":
            # Worlds need not be contiguous for a copy.
            worlds = np.array([2, 0, 1, 1, 0, 2, 2], dtype=np.int32)
        partition.declare(name, size, worlds)
    return partition


def _arrays(partition, device, rng):
    """Arrays of arbitrary bit patterns, NaN payloads and negative zeros included."""
    arrays = {}
    for name, element_class, dtype, columns in FIELDS:
        count = 32 if element_class == "batch" else partition.sizes[element_class]
        scalar = getattr(dtype, "_wp_scalar_type_", dtype)
        length = getattr(dtype, "_length_", 1)
        shape = (count, columns) if columns is not None else (count, length) if length > 1 else (count,)
        native = np.dtype(wp.dtype_to_numpy(scalar))
        raw = rng.integers(0, 256, size=int(np.prod(shape)) * native.itemsize, dtype=np.uint8)
        arrays[name] = wp.array(raw.view(native).reshape(shape), dtype=dtype, device=device)
    return arrays


def test_selected_copy(test, device):
    """Copy every element class for the selected worlds only; all other bytes stay."""
    rng = np.random.default_rng(7)
    partition = _partition(device)
    for mask in ([0, 0, 0], [0, 1, 0], [1, 0, 1], [1, 1, 1]):
        source, target = _arrays(partition, device, rng), _arrays(partition, device, rng)
        before = {name: value.numpy().copy() for name, value in target.items()}
        origin = {name: value.numpy().copy() for name, value in source.items()}
        plan = partition.plan([(name, source[name], target[name], cls) for name, cls, _, _ in FIELDS])
        plan.run(wp.array(mask, dtype=int, device=device))
        for name, element_class, _, _ in FIELDS:
            with test.subTest(mask=mask, field=name):
                got = target[name].numpy()
                if element_class == "batch":
                    take = np.full(got.shape[0], any(mask))
                else:
                    take = np.asarray(mask, dtype=bool)[partition.world(element_class).numpy()]
                expected = before[name].copy()
                expected[take] = origin[name][take]
                test.assertEqual(got.tobytes(), expected.tobytes())
                test.assertEqual(source[name].numpy().tobytes(), origin[name].tobytes())
                if element_class != "batch" and got.size:
                    # The fixture selects and leaves elements of every nonempty class in the mixed masks.
                    test.assertEqual(take.any(), any(mask))
                    test.assertEqual(take.all(), all(mask))
    test.assertEqual(partition.sizes["cable_twist"], 0)


def test_partition_contracts(test, device):
    """Reject undeclared classes, mismatched layouts and missing worlds with the offending name."""
    partition = world_fields.WorldPartition(2, device=device)
    partition.declare("particle", 3, [0, 1, 1])
    a, b = (wp.zeros(3, dtype=wp.vec3, device=device) for _ in range(2))
    with test.assertRaisesRegex(ValueError, "already declared"):
        partition.declare("particle", 3, [0, 0, 1])
    with test.assertRaisesRegex(ValueError, "already declared"):
        partition.declare("world", 2, [0, 1])
    with test.assertRaisesRegex(ValueError, "Missing the world of the body elements"):
        partition.declare("body", 2)
    with test.assertRaisesRegex(ValueError, r"outside 0\.\.1"):
        partition.declare("body", 2, [0, 2])
    with test.assertRaisesRegex(ValueError, r"shape \(3,\), expected \(2,\)"):
        partition.declare("body", 2, [0, 1, 1])
    with test.assertRaisesRegex(ValueError, "at least one world"):
        world_fields.WorldPartition(0, device=device)
    with test.assertRaisesRegex(ValueError, "particle_q has no declared element class"):
        partition.plan([("particle_q", a, b, None)])
    with test.assertRaisesRegex(ValueError, "x has no declared element class"):
        partition.plan([("x", a, b, "body")])
    with test.assertRaisesRegex(ValueError, "x has 4 elements, class particle has 3"):
        long = wp.zeros(4, dtype=wp.vec3, device=device)
        partition.plan([("x", long, wp.zeros_like(long), "particle")])
    with test.assertRaisesRegex(ValueError, "x differs in layout"):
        partition.plan([("x", a, wp.zeros(3, dtype=wp.vec3d, device=device), "particle")])
    with test.assertRaisesRegex(ValueError, "x is not a contiguous device array"):
        partition.plan([("x", wp.zeros(6, dtype=wp.vec3, device=device)[::2], b, "particle")])
    plan = partition.plan([("x", a, b, "particle")])
    test.assertTrue(plan.matches([("x", a, b, "particle")]))
    test.assertFalse(plan.matches([("x", b, a, "particle")]))
    for selection in (
        wp.ones(3, dtype=int, device=device),
        wp.ones(2, dtype=wp.int64, device=device),
        np.ones(2, dtype=np.int32),
    ):
        with test.assertRaisesRegex(ValueError, "int array of length 2"):
            plan.run(selection)
    # One world needs no world arrays: every element is in world 0.
    single = world_fields.WorldPartition(1, device=device)
    single.declare("particle", 3)
    np.testing.assert_array_equal(single.world("particle").numpy(), 0)
    with test.assertRaisesRegex(ValueError, "No per-element world for element class 'link'"):
        single.world("link")


def test_world_routing(test, device):
    """Flags reach the world of the element that raised them, in three worlds."""
    partition = _partition(device)
    # Rotation chart of rigid actors: five actors in three worlds, not in world order.
    eye, rigid_world = np.eye(3), [2, 0, 1, 1, 0]
    for bad in range(len(rigid_world)):
        rotations = np.array([eye] * len(rigid_world))
        rotations[bad, 0, 0] = -1
        # As long as the actor list, so that a flag written at the actor index stays in bounds and is seen.
        flags = wp.zeros(len(rigid_world), dtype=int, device=device)
        wp.launch(
            _rotation_domain,
            len(rigid_world),
            [
                wp.array(rotations, dtype=wp.mat33d, device=device),
                wp.array(np.array([eye] * len(rigid_world)), dtype=wp.mat33d, device=device),
                wp.array(rigid_world, dtype=int, device=device),
                flags,
            ],
            device=device,
        )
        test.assertEqual(flags.numpy().tolist(), [int(w == rigid_world[bad]) for w in range(len(rigid_world))])
    # Finite check: ``values`` holds whole repeats of the elements (two metric rows over seven particles here).
    world = partition.world("particle").numpy()
    for bad in (0, 3, 6, 7, 12):
        values = np.ones(2 * world.size)
        values[bad] = np.nan if bad % 2 else np.inf
        flags = wp.zeros((WORLDS, 2), dtype=int, device=device)
        wp.launch(
            _finite,
            values.size,
            [wp.array(values, dtype=wp.float64, device=device), partition.world("particle"), flags],
            device=device,
        )
        expected = np.zeros((WORLDS, 2), dtype=np.int32)
        expected[world[bad % world.size], 0] = 1
        np.testing.assert_array_equal(flags.numpy(), expected)
    # A producer's flag array holds one code per world; each lands in its world's row.
    source = wp.array([0, 7, -3], dtype=int, device=device)
    flags = wp.zeros((WORLDS, 3), dtype=int, device=device)
    wp.launch(_copy_flag, WORLDS, [source, 2, flags], device=device)
    np.testing.assert_array_equal(flags.numpy(), [[0, 0, 0], [0, 0, 7], [0, 0, -3]])
    # The host takes the first flagged world's code per check; a negative code is a failure too.
    np.testing.assert_array_equal(
        _MonolithicProblem._flagged(np.array([[0, 0, 0, 0], [0, 4, -3, 0], [0, 1, 5, 2]], dtype=np.int32)),
        [0, 4, -3, 2],
    )
    np.testing.assert_array_equal(_MonolithicProblem._flagged(np.zeros((WORLDS, 0), dtype=np.int32)), [])

    def check(flags, single, count=WORLDS):
        stub = SimpleNamespace(worlds=SimpleNamespace(count=count))
        return _MonolithicProblem._world_flags(stub, flags, "flags", single)

    test.assertIs(check(source, False), source)
    two = wp.zeros(2, dtype=int, device=device)
    with test.assertRaisesRegex(ValueError, r"have 2 entries, expected one per world \(3\)"):
        check(two, False)
    with test.assertRaisesRegex(ValueError, "not laid out by world; they support one world"):
        check(two, True)
    # A single-world producer keeps further entries of its own (contact: status and smallest failing key).
    test.assertIs(check(two, True, count=1), two)
    with test.assertRaisesRegex(ValueError, r"have 2 entries, expected one per world \(1\)"):
        check(two, False, count=1)
    with test.assertRaisesRegex(ValueError, "one-dimensional int array"):
        check(wp.zeros((1, 1), dtype=int, device=device), False, count=1)
    with test.assertRaisesRegex(ValueError, "one-dimensional int array"):
        check(wp.zeros(3, dtype=wp.int64, device=device), False)


def test_energy_groups(test, device):
    """Energy terms sum per world in their stored order, with vector-valued and multi-column energy arrays."""
    partition = _partition(device)
    rng = np.random.default_rng(11)
    arrays = {
        "rigid_energy": (wp.array(rng.normal(size=3), dtype=wp.float64, device=device), "rigid"),
        # Three scalar terms per element, as in the cable bend-twist energy.
        "vector_energy": (wp.array(rng.normal(size=(7, 3)), dtype=wp.vec3d, device=device), "particle"),
        "column_energy": (wp.array(rng.normal(size=(3, 2)), dtype=wp.float64, device=device), "link"),
    }
    owner = SimpleNamespace(**{name: array for name, (array, _) in arrays.items()})
    producer = SimpleNamespace(
        name="stub",
        energies=tuple((owner, name, None) for name in arrays),
        energy_classes={name: element_class for name, (_, element_class) in arrays.items()},
    )
    stub = SimpleNamespace(
        worlds=partition,
        producers=(producer,),
        energies=[(scalar_view(array), None) for array, _ in arrays.values()],
    )
    count = sum(energy.size for energy, _ in stub.energies)
    test.assertEqual(count, 3 + 21 + 6)
    # The problem's own grouping: worlds of the terms and one reduction group per world.
    stub._energy_worlds = lambda: _MonolithicProblem._energy_worlds(stub)
    _MonolithicProblem._group_energies(stub, count, wp.float64, device)
    test.assertEqual(stub.energy_world.shape, (count,))
    terms = wp.zeros((2, count), dtype=wp.float64, device=device)
    offset = 0
    for energy, _ in stub.energies:
        wp.launch(_energy_terms, energy.size, [energy, energy, False, offset, terms], device=device)
        offset += energy.size
    stub.energy_reduction.reduce(terms)
    result = stub.energy_reduction.result.numpy()
    # Expected sums from the stored arrays, element by element: every scalar of element e belongs to e's world.
    expected = np.zeros((WORLDS, 2))
    for array, element_class in arrays.values():
        rows = array.numpy().reshape(array.shape[0], -1)
        for element, world in enumerate(partition.world(element_class).numpy()):
            expected[world] += [rows[element].sum(), np.abs(rows[element]).sum()]
    test.assertTrue((expected[:, 1] > 0).all())
    np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13)

    # A class whose element count does not divide the scalar terms, and an energy without a class in a batch.
    producer.energy_classes["rigid_energy"] = "particle"
    with test.assertRaisesRegex(ValueError, "stub/rigid_energy has 3 scalar terms, not a multiple of the 7"):
        _MonolithicProblem._energy_worlds(stub)
    del producer.energy_classes["rigid_energy"]
    with test.assertRaisesRegex(ValueError, "stub/rigid_energy is not laid out by world"):
        _MonolithicProblem._energy_worlds(stub)
    # In one world every term of an unclassified energy belongs to world 0.
    single = world_fields.WorldPartition(1, device=device)
    for name, size in SIZES.items():
        single.declare(name, size)
    stub.worlds = single
    np.testing.assert_array_equal(_MonolithicProblem._energy_worlds(stub), np.zeros(count, dtype=np.int32))
    # A grouping that leaves terms without a world is rejected.
    stub._energy_worlds = lambda: np.zeros(count - 1, dtype=np.int32)
    with test.assertRaisesRegex(ValueError, f"Energy terms without a world: {count} terms, {count - 1} worlds"):
        _MonolithicProblem._group_energies(stub, count, wp.float64, device)


def _solver_arrays(run, state):
    """Every array acceptance must carry: the state, its private history and the step increments."""
    arrays = {name: value for name, value in vars(state).items() if isinstance(value, wp.array)}
    history = getattr(state, run._states.namespace)
    arrays.update({f"history.{name}": getattr(history, name) for name in run._states.schema})
    arrays.update({f"step.{index}": value for index, value in enumerate(run._steps[id(state)])})
    return arrays


def _bytes(arrays):
    return {name: value.numpy().tobytes() for name, value in arrays.items()}


def _scenes(device):
    """Solvers covering every element class: material scene with a rigid body and a tet, and a floating tree."""
    for precision in ("fp64", "fp32"):
        _, run = scene(
            mechanical=True,
            rigid=True,
            tet=True,
            precision=precision,
            device=device,
            pcg_mode="production",
            use_cuda_graph=device.is_cuda,
        )
        yield f"material-{precision}", run, run.create_control(), 0.001
        model = mws.build_model("floating", [0], device=device)
        run = mws.make_solver(model, "floating", precision=precision, use_cuda_graph=device.is_cuda)
        control = run.create_control()
        mws.set_control(control, "floating", [0], 0)
        yield f"floating-{precision}", run, control, mws.DT


def test_schema_classes(test, device):
    """Every state array and step increment of real solvers has an element class of the right length."""
    seen = set()
    for label, run, control, dt in _scenes(device):
        with test.subTest(scene=label):
            state = run.create_state(dt=dt)
            run.step(state, state, control, dt=dt)
            states, worlds = run._states, run._states.worlds
            test.assertEqual(set(states.classes), set(states.schema))
            test.assertEqual(worlds.count, 1)
            fields = states.copy_fields(run._trial, run._accepted)
            names = {name for name, _, _, _ in fields}
            test.assertEqual(
                names,
                {n for n, v in vars(run._accepted).items() if isinstance(v, wp.array)}
                | {f"{states.namespace}.{n}" for n in states.schema},
            )
            for name, source, _, element_class in fields:
                test.assertIsNotNone(element_class, name)
                seen.add(element_class)
                if element_class != "batch":
                    test.assertEqual(source.shape[0], worlds.sizes[element_class], name)
            steps = run._steps[id(run._accepted)]
            test.assertEqual(len(steps), len(STEP_CLASSES))
            for increment, element_class in zip(steps, STEP_CLASSES, strict=True):
                test.assertEqual(increment.shape[0], worlds.sizes[element_class], element_class)
            test.assertEqual(worlds.sizes["row"], run._layout.scalar_dof_count)
            test.assertEqual(run._problem.alpha.shape, (1,))
            test.assertEqual(run._problem.domain_flags.shape, (1,))
            test.assertEqual(run._problem.flags.shape, (1, 1 + len(run._problem.checks)))
            test.assertEqual(run._tet.min_det_f.shape, (1,))
            # Every scalar energy term has a world and is summed: vector-valued energy arrays count per component.
            problem = run._problem
            count = problem.energy_terms.shape[1]
            test.assertEqual(count, sum(energy.size for energy, _ in problem.energies))
            np.testing.assert_array_equal(problem.energy_world.numpy(), np.zeros(count, dtype=np.int32))
            np.testing.assert_array_equal(problem.energy_reduction.rows.numpy(), np.arange(count))
    test.assertEqual(
        seen,
        {"particle", "body", "joint_coord", "joint_dof", "tree_joint", "link", "rigid", "floating_root"}
        | {"cable_theta", "cable_twist", "world", "batch"},
    )


def test_class_sizes_checked_at_construction(test, device):
    """A state field or step increment whose length differs from its class fails when the solver is built."""
    if device.is_cuda:
        test.skipTest("Host construction checks; covered on CPU")
    model = mws.build_model("basic", [0], device=device)
    declare = world_fields.WorldPartition.declare

    def shrink(self, element_class, size, worlds=None):
        # Declare one particle fewer than the Model has.
        declare(self, element_class, size - 1 if element_class == "particle" else size, worlds)

    with patch.object(world_fields.WorldPartition, "declare", shrink):
        with test.assertRaisesRegex(ValueError, r"State field \w+ has \d+ elements, its class particle has \d+"):
            mws.make_solver(model, "basic")
    run = mws.make_solver(model, "basic")
    short = (wp.zeros(1, dtype=run._states.vector, device=device), *run._external_steps[1:])
    with patch.object(run, "_external_steps", short):
        with test.assertRaisesRegex(ValueError, "Step increment 0 has 1 elements, its class particle has"):
            _MonolithicProblem(run)
    # A State array without an element class never reaches a step: state validation rejects it.
    extended = mws.build_model("basic", [0], device=device)
    extended.request_state_attributes("body_qdd")
    with test.assertRaisesRegex(ValueError, "Unsupported articulation state array: body_qdd"):
        mws.make_solver(extended, "basic").create_state(dt=mws.DT)


def test_single_world_producers(test, device):
    """Producers that are not laid out by world say so, and a batch names them when it rejects them."""
    if device.is_cuda:
        test.skipTest("Host construction checks; covered on CPU")
    _, run = scene(mechanical=True, rigid=True, tet=True, device=device)
    single = {producer.name: producer.single_world for producer in run._producers}
    test.assertEqual(
        single,
        {"articulation": False, "rigid": False, "tet": True, "cloth_0": True, "cable_0": True, "cable_1": True}
        | {"contact": True},
    )
    batch = world_fields.WorldPartition(2, device=device)
    with patch.object(run._states, "worlds", batch):
        with test.assertRaisesRegex(
            ValueError, "Producers that support one world only: tet, cloth_0, cable_0, cable_1, contact"
        ):
            _MonolithicProblem(run)


def test_accept_copies_trial(test, device):
    """Acceptance moves the trial into the accepted state and keeps both objects; a rejected trial moves nothing."""
    for label, run, control, dt in _scenes(device):
        with test.subTest(scene=label):
            state = run.create_state(dt=dt)
            run.step(state, state, control, dt=dt)
            accepted, trial = run._accepted, run._trial
            rng = np.random.default_rng(3)
            direction = rng.uniform(-1e-4, 1e-4, run._delta.size).astype(run._numpy_dtype)
            run._delta.assign(direction)

            # A rejected trial: candidate and evaluation run, acceptance does not.
            run._problem.evaluate_accepted(dt)
            before = _bytes(_solver_arrays(run, accepted))
            tangents = {"articulation": run._objective.tangent, "rigid": run._rigid.tangent}
            tangent_before = _bytes(tangents)
            run._take_trial(run._numpy_dtype(0.5), dt)
            run._problem.evaluate_trial(dt)
            test.assertEqual(_bytes(_solver_arrays(run, accepted)), before)
            # The accepted tangents survive the trial evaluation as well.
            test.assertEqual(_bytes(tangents), tangent_before)
            proposed = _bytes(_solver_arrays(run, trial))
            moved = [name for name in proposed if proposed[name] != before[name]]
            # The fixture moves coordinates and increments, so the copy below is observable.
            test.assertTrue(any(name.startswith("step.") for name in moved), moved)
            test.assertTrue(any(not name.startswith("step.") for name in moved), moved)

            run._problem.accept()
            test.assertIs(run._accepted, accepted)
            test.assertIs(run._trial, trial)
            test.assertEqual(_bytes(_solver_arrays(run, accepted)), proposed)
            test.assertEqual(_bytes(_solver_arrays(run, trial)), proposed)

            # A world left out of the mask keeps its accepted iterate.
            run._take_trial(run._numpy_dtype(0.25), dt)
            run._problem.accept_mask.zero_()
            run._problem.accept()
            run._problem.accept_mask.fill_(1)
            test.assertEqual(_bytes(_solver_arrays(run, accepted)), proposed)
            test.assertNotEqual(_bytes(_solver_arrays(run, trial)), proposed)


def test_accept_keeps_graph_bindings(test, device):
    """Repeated acceptance does not add buffer bindings to the nonlinear graph segments."""
    if not device.is_cuda:
        test.skipTest("CUDA graphs need a CUDA device")
    _, run = scene(
        mechanical=True,
        rigid=True,
        tet=True,
        precision="fp32",
        device=device,
        pcg_mode="production",
        use_cuda_graph=True,
    )
    state = run.create_state(dt=0.001)
    control = run.create_control()
    for _ in range(3):
        run.step(state, state, control, dt=0.001)
        test.assertTrue(run.last_stats.converged, run.last_stats)
    direction = np.linspace(-1e-4, 2e-4, run._delta.size, dtype=run._numpy_dtype)
    run._delta.assign(direction)
    for index in range(8):
        run._take_trial(run._numpy_dtype(2.0**-index), 0.001)
        run._problem.evaluate_trial(0.001)
        run._problem.difference(run._accepted, run._trial)
        run._problem.domain(run._accepted, run._trial)
        run._problem.accept()
        run._problem.evaluate_accepted(0.001)
    segments = run._graphs.summary()["segments"]
    # Accepted and trial keep their roles. With the former reference swap this sequence left 2 candidate,
    # 2 difference, 3 domain, 4 owner and 4 summary graphs resident (measured on the parent commit).
    expected = {
        "problem_candidate": 1,
        "problem_difference": 1,
        "problem_accept": 1,
        # (accepted, trial) in the line search and (accepted, accepted) at the step boundaries.
        "problem_domain": 2,
        # The accepted iterate with tangents and the trial without.
        "problem_owners": 2,
        "problem_summary": 2,
    }
    for name, count in expected.items():
        test.assertEqual(segments[name]["resident_graphs"], count, name)
        test.assertEqual(segments[name]["captures"], count, name)
        test.assertEqual(segments[name]["evictions"], 0, name)


class TestSolverWorldFields(unittest.TestCase):
    pass


for function in (
    test_selected_copy,
    test_partition_contracts,
    test_world_routing,
    test_energy_groups,
    test_class_sizes_checked_at_construction,
    test_single_world_producers,
    test_schema_classes,
    test_accept_copies_trial,
    test_accept_keeps_graph_bindings,
):
    add_function_test(TestSolverWorldFields, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
