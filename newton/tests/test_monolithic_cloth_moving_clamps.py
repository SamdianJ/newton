# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Moving clamps of cloth: fixed vertices follow ``control._monolithic_cloth.target_position``.

The scene is a woven strip clamped at both ends; ``pull`` moves the right clamp. The prediction and every trial put a
fixed vertex on its target with the velocity (target - x_n) / dt of implicit Euler. The forces are checked against the
exact uniform state of a stretched strip and against the momentum of the free vertices.
"""

import functools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import inspection
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cloth_rest_shape import DENSITY, cloth, grid
from newton.tests.test_monolithic_tet_multibody import make_solver, tet_builder
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.cloth_oracle import orthotropic_pull

CELL = 0.02
DT = 0.01
STRIDE = np.array([4e-4, 0.0, 3e-4])
"""Movement of the right clamp per step [m]."""
PRECISIONS = ("fp64", "fp32")


class Strip:
    """A strip of 4 x 2 cells, clamped at both ends."""

    def __init__(self, device, precision, *, gravity=0.0, sphere=None, newton_max_iterations=None, **values):
        self.rest, self.faces = grid(4, 2, CELL)
        self.fixed = np.isin(self.rest[:, 0].round(6), (0, 4 * CELL))
        self.right = self.rest[:, 0] > 3.5 * CELL
        self.model, self.values = cloth(
            self.rest, self.faces, self.rest, self.fixed, gravity=gravity, sphere=sphere, device=device, **values
        )
        self.solver = SolverMonolithic(
            self.model,
            cloth_inputs=[SolverMonolithic.ClothInput(**self.values)],
            precision=precision,
            use_cuda_graph=self.model.device.is_cuda,
            pcg_mode="production",
            friction_velocity_scale=0.1,
            **({} if newton_max_iterations is None else {"newton_max_iterations": newton_max_iterations}),
        )
        self.dtype = np.float64 if precision == "fp64" else np.float32
        self.start = self.model.particle_q.numpy().astype(self.dtype)
        self.state, self.control = self.solver.create_state(dt=DT), self.solver.create_control()

    def target(self, move):
        """The Model positions with the right clamp moved by ``move`` [m]."""
        out = self.model.particle_q.numpy().astype(np.float64)
        out[self.right] += move
        return out.astype(self.dtype)

    def step(self, target=None, dt=DT):
        if target is not None:
            self.control._monolithic_cloth.target_position.assign(target)
        self.solver.step(self.state, self.state, self.control, dt=dt)
        return self.solver.last_stats

    def snapshot(self):
        return self.state.particle_q.numpy().copy(), self.state.particle_qd.numpy().copy()


def on_strip(**values):
    """Run ``check(test, strip)`` on a fresh strip in each precision."""

    def decorate(check):
        @functools.wraps(check)
        def run(test, device):
            for precision in PRECISIONS:
                with test.subTest(precision=precision):
                    check(test, Strip(device, precision, **values))

        return run

    return decorate


def assert_converged(test, stats):
    test.assertTrue(stats.converged, stats.failure_reason)


def assert_unchanged(strip, before):
    for left, right in zip(strip.snapshot(), before, strict=True):
        np.testing.assert_array_equal(left, right)


@on_strip()
def test_clamps_follow_targets(test, strip):
    """Exactly, with the velocity (target - x_n) / dt; the free vertices follow, and without the control the step is
    refused until the clamps are back."""
    previous = strip.start
    for i in (1, 2, 3):
        goal = strip.target(i * STRIDE)
        assert_converged(test, strip.step(goal))
        x, v = strip.snapshot()
        np.testing.assert_array_equal(x[strip.fixed], goal[strip.fixed])
        np.testing.assert_array_equal(v[strip.fixed], (goal[strip.fixed] - previous[strip.fixed]) / strip.dtype(DT))
        previous = x
    moved = (previous - strip.start)[~strip.fixed]
    test.assertTrue((moved[:, 0] > 0).all() and moved[:, 0].max() < 3 * STRIDE[0])
    namespace, before = strip.control._monolithic_cloth, strip.snapshot()
    del strip.control._monolithic_cloth
    first = int(np.flatnonzero(strip.right)[0])
    with test.assertRaisesRegex(ValueError, rf"Fixed cloth vertex {first} \(3 in total\) is off its Model"):
        strip.step()
    assert_unchanged(strip, before)
    strip.control._monolithic_cloth = namespace
    assert_converged(test, strip.step(strip.start))
    del strip.control._monolithic_cloth
    assert_converged(test, strip.step())
    x, v = strip.snapshot()
    np.testing.assert_array_equal(x[strip.fixed], strip.start[strip.fixed])
    np.testing.assert_array_equal(v[strip.fixed], 0)


@on_strip(membrane_damping=5e-3)
def test_pulled_strip_has_the_exact_tension(test, strip):
    """A strip pulled to 4 % in four steps and held until it rests: both clamps carry the force of the uniform state."""
    length = 4 * CELL
    for i in range(24):
        assert_converged(test, strip.step(strip.target([0.04 * length * min(i + 1, 4) / 4, 0, 0])))
    low, high = 0.0, 40.0
    for _ in range(40):
        middle = (low + high) / 2
        stretch = orthotropic_pull(strip.values["membrane_stiffness"], 0.0, middle)[0]
        low, high = (middle, high) if stretch < 1.04 else (low, middle)
    pull = low * 2 * CELL
    test.assertGreater(pull, 0.3)
    forces = strip.solver.get_cloth_clamp_forces(strip.state)
    np.testing.assert_allclose(forces[strip.right].sum(axis=0), [pull, 0, 0], atol=2e-3 * pull)
    np.testing.assert_allclose(forces[strip.fixed & ~strip.right].sum(axis=0), [-pull, 0, 0], atol=2e-3 * pull)


@on_strip(gravity=9.81, sphere=(2 * CELL, CELL, -0.0505, 0.05), membrane_damping=2e-3, bending_damping=0.02)
def test_moving_clamps_balance_the_sheet(test, strip):
    """In every step the clamps, the weight and the contact with a sphere add up to the change of momentum of the free
    vertices: the solver gives a fixed vertex no inertia. Damping forces are inner forces and cancel."""
    mass, areas = strip.model.particle_mass.numpy().astype(float), len(strip.faces) * CELL**2 / 2
    weight, touched = 9.81 * DENSITY * areas, 0.0
    for i in range(8):
        old = strip.snapshot()[1].astype(float)
        assert_converged(test, strip.step(strip.target([0, 0, -2e-4 * (i + 1)])))
        contact = strip.solver.get_contact_forces(strip.state).particle_force.astype(float)
        clamp = strip.solver.get_cloth_clamp_forces(strip.state)
        change = (strip.snapshot()[1].astype(float) - old)[~strip.fixed]
        momentum = mass[~strip.fixed] @ change / DT
        total = clamp.sum(axis=0) + contact.sum(axis=0) - [0, 0, weight]
        np.testing.assert_allclose(total, momentum, atol=3e-3 * weight)
        touched = max(touched, contact[:, 2].sum())
    test.assertGreater(touched, 0.05 * weight)


@on_strip(membrane_damping=0.02, bending_damping=0.05)
def test_carried_sheet_is_not_strained(test, strip):
    """Clamps that both move at one velocity carry the strip along: once it follows, damping takes no work and no
    clamp pulls."""
    velocity = np.array([0.02, -0.01, 0.03])
    for i in range(60):
        goal = strip.model.particle_q.numpy().astype(np.float64)
        goal[strip.fixed] += (i + 1) * DT * velocity
        assert_converged(test, strip.step(goal.astype(strip.dtype)))
        if i == 0:
            first = strip.solver.get_cloth_dissipation(strip.state)[0]
            test.assertGreater(first["bending"], 0)
    np.testing.assert_allclose(strip.snapshot()[1], np.tile(velocity, (len(strip.rest), 1)), atol=1e-3)
    last = strip.solver.get_cloth_dissipation(strip.state)[0]
    test.assertLess(last["membrane"] + last["bending"], 1e-3 * (first["membrane"] + first["bending"]))


def test_model_targets_match_no_control(test, device):
    """Targets at the Model positions and no cloth control step bit for bit alike (the feature off)."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            strips = [Strip(device, precision, gravity=9.81) for _ in range(2)]
            del strips[1].control._monolithic_cloth
            for _ in range(3):
                stats = [strip.step() for strip in strips]
                for one in stats:
                    assert_converged(test, one)
                test.assertEqual(*((s.nonlinear_iterations, s.linear_iterations) for s in stats))
                for left, right in zip(*(strip.snapshot() for strip in strips), strict=True):
                    test.assertEqual(left.tobytes(), right.tobytes())
            np.testing.assert_array_equal(strips[1].snapshot()[0][strips[1].fixed], strips[1].start[strips[1].fixed])
            test.assertGreater(np.abs(strips[1].snapshot()[0] - strips[1].start).max(), 1e-5)


@on_strip()
def test_invalid_targets_are_refused(test, strip):
    free, held = int(np.flatnonzero(~strip.fixed)[0]), int(np.flatnonzero(strip.right)[0])
    before = strip.snapshot()
    moved, nonfinite = strip.target(STRIDE), strip.target(STRIDE)
    moved[free, 2] += strip.dtype(1e-3)
    nonfinite[held, 1] = np.nan
    for values, message in (
        (moved, rf"Cloth control target_position moves particle {free}\b.*not a fixed cloth vertex"),
        (nonfinite, rf"Nonfinite cloth control target_position at particle {held}\b"),
    ):
        with test.assertRaisesRegex(ValueError, message):
            strip.step(values)
        assert_unchanged(strip, before)
    namespace = strip.control._monolithic_cloth
    good = namespace.target_position
    for wrong in (None, wp.zeros(len(strip.rest) - 1, dtype=good.dtype, device=strip.model.device)):
        namespace.target_position = wrong
        with test.assertRaisesRegex(ValueError, "Invalid cloth control: target_position"):
            strip.step()
    namespace.target_position = good
    # The cable control's array covers every particle, but moves no cloth.
    cable = strip.control._monolithic_cable.target_position
    for particle, hint in ((held, "; a fixed cloth vertex follows control._monolithic_cloth"), (free, "$")):
        values = strip.model.particle_q.numpy().astype(strip.dtype)
        values[particle, 0] += strip.dtype(1e-3)
        cable.assign(values)
        with test.assertRaisesRegex(ValueError, rf"moves particle {particle}, .* off its Model position{hint}"):
            strip.step(strip.target(STRIDE))
        assert_unchanged(strip, before)
    cable.assign(strip.start)
    assert_converged(test, strip.step(strip.target(STRIDE)))


@on_strip()
def test_refused_step_leaves_no_stale_target(test, strip):
    """A step refused after its targets were read must not move the clamps of the next step, which has no control."""
    joint_f = strip.control.joint_f
    strip.control.joint_f = wp.zeros(3, dtype=float, device=strip.model.device)
    with test.assertRaisesRegex(ValueError, "Invalid articulation control: joint_f"):
        strip.step(strip.target(STRIDE))
    strip.control.joint_f = joint_f
    del strip.control._monolithic_cloth
    assert_converged(test, strip.step())
    np.testing.assert_array_equal(strip.snapshot()[0][strip.fixed], strip.start[strip.fixed])


@on_strip()
def test_restart_keeps_targets(test, strip):
    """A step restarted from its start still puts the clamps on their targets."""
    original, calls = strip.solver._domain, []

    def first_outside(candidate, original=original, calls=calls):
        calls.append(candidate)
        return False if len(calls) == 1 else original(candidate)

    goal = strip.target(STRIDE)
    with patch.object(strip.solver, "_domain", side_effect=first_outside):
        stats = strip.step(goal)
    test.assertEqual(stats.predictor_fallbacks, 1)
    assert_converged(test, stats)
    np.testing.assert_array_equal(strip.snapshot()[0][strip.fixed], goal[strip.fixed])


@on_strip()
def test_target_too_far_is_named(test, strip):
    """A clamp put onto the next column of vertices leaves collapsed triangles: the step rolls back and names the
    move; the published targets stay, and smaller moves go on."""
    assert_converged(test, strip.step(strip.target(STRIDE)))
    before = strip.snapshot()
    beside = strip.target([0, 0, 0])
    beside[strip.right] = before[0][np.isclose(strip.rest[:, 0], 3 * CELL)]
    stats = strip.step(beside)
    test.assertTrue(stats.rolled_back)
    named = "|".join(map(str, np.flatnonzero(strip.right)))
    test.assertRegex(stats.failure_reason, rf"fixed cloth vertices moved in this step, vertex ({named}) by 0\.02")
    assert_unchanged(strip, before)
    np.testing.assert_array_equal(strip.solver._published_target_x.numpy(), strip.target(STRIDE))
    assert_converged(test, strip.step(strip.target(2 * STRIDE)))


@on_strip(newton_max_iterations=1)
def test_out_of_iterations_names_the_move(test, strip):
    """A step that runs out of iterations has no reason of its own; the move is one, and only when a clamp moved."""
    stats = strip.step(strip.target(10 * STRIDE))
    test.assertEqual(stats.status, SolverMonolithic.Status.NONLINEAR_MAX_ITERATIONS)
    test.assertTrue(stats.rolled_back)
    test.assertRegex(stats.failure_reason, r"^fixed cloth vertices moved in this step, vertex \d+ by 0\.005 m")
    strip.state.particle_f.assign(np.outer(~strip.fixed, (0.0, 0.0, 0.1)))
    stats = strip.step(strip.start)
    test.assertTrue(stats.rolled_back)
    test.assertIsNone(stats.failure_reason)


@on_strip()
def test_moved_clamps_need_their_history(test, strip):
    """create_state and reset_state start fixed vertices at their Model positions at rest; a moved clamp goes on only
    through its history, also through a checkpoint, bit for bit."""
    source = strip.model.state()
    velocity = source.particle_qd.numpy()
    velocity[strip.right] = (0.0, 0.1, 0.0)
    source.particle_qd.assign(velocity)
    with test.assertRaisesRegex(ValueError, "Fixed particles must retain their position and zero velocity"):
        strip.solver.create_state(dt=DT, source=source)
    for i in (1, 2):
        assert_converged(test, strip.step(strip.target(i * STRIDE)))
    with test.assertRaisesRegex(ValueError, "Fixed particles must retain their position and zero velocity"):
        strip.solver.reset_state(strip.state, dt=DT)
    other = Strip(strip.model.device, "fp64" if strip.dtype is np.float64 else "fp32")
    with tempfile.TemporaryDirectory() as directory:
        strip.solver.save_checkpoint(strip.state, Path(directory) / "moved.npz")
        other.solver.load_checkpoint(other.state, Path(directory) / "moved.npz")
    for i in (3, 4):
        for one in (strip, other):
            assert_converged(test, one.step(strip.target(i * STRIDE)))
        for left, right in zip(strip.snapshot(), other.snapshot(), strict=True):
            test.assertEqual(left.tobytes(), right.tobytes())


@on_strip()
def test_capture_exports_targets(test, strip):
    names = ("cloth_fixed_particles", "cloth_target_position")
    ids, goal = np.flatnonzero(strip.fixed), strip.target(STRIDE)
    assert_converged(test, strip.step(goal))
    result = inspection.capture(strip.solver, strip.state, fields=names)
    np.testing.assert_array_equal(result["arrays"]["cloth_fixed_particles"], ids)
    np.testing.assert_array_equal(result["arrays"]["cloth_target_position"], goal[ids])
    with test.assertRaisesRegex(ValueError, "tet_target_position: no fixed tet vertex"):
        inspection.capture(strip.solver, strip.state, fields=("tet_target_position",))
    # A refused step leaves the targets of the published one.
    with test.assertRaisesRegex(ValueError, "Nonfinite cloth control"):
        strip.step(np.full_like(goal, np.nan))
    result = inspection.capture(strip.solver, strip.state, fields=names)
    np.testing.assert_array_equal(result["arrays"]["cloth_target_position"], goal[ids])


def test_each_kind_follows_its_own_targets(test, device):
    """A cable, a tet body and a cloth in one solver: their controls share one array of targets. Each moves its own
    fixed vertices only, in any combination, and those without a control stay at their Model positions."""
    builder, cables = tet_builder((0.0,), gravity=(0.0, 0.0, 0.0), cable=True, fix_left=True)
    first, triangle = builder.particle_count, builder.tri_count
    rest, faces = grid(2, 1, CELL)
    mass = np.bincount(faces.ravel(), np.full(faces.size, CELL**2 / 2 * DENSITY / 3))
    for i, ((x, y, z), value) in enumerate(zip(rest, mass, strict=True)):
        builder.add_particle(wp.vec3(float(x) + 1.0, float(y), float(z)), wp.vec3(), 0.0 if i == 2 else float(value))
    for face in faces:
        builder.add_triangle(*(int(first + n) for n in face), tri_ke=100, tri_ka=100, tri_kd=0, tri_drag=0, tri_lift=0)
    sheet = SolverMonolithic.ClothInput(
        triangle_ids=tuple(range(triangle, triangle + len(faces))),
        bending=(1e-5, 2e-5),
        thickness=1e-3,
        surface_density=DENSITY,
    )
    model = builder.finalize(device=device)
    start = model.particle_q.numpy().copy()
    held = np.flatnonzero(model.particle_inv_mass.numpy() == 0)
    owned = {"cable": held[held < 3], "tet": held[(held >= 3) & (held < first)], "cloth": held[held >= first]}
    test.assertEqual([len(owned[k]) for k in ("cable", "cloth")], [1, 1])
    test.assertGreater(len(owned["tet"]), 3)
    solver = make_solver(model, "fp32", cable_inputs=cables, cloth_inputs=[sheet], use_cuda_graph=model.device.is_cuda)
    move = {"cable": (1e-4, 0, 0), "tet": (0, 1e-4, 0), "cloth": (0, 0, 1e-4)}
    for moved in (("cable", "tet", "cloth"), ("cable",), ("tet",), ("cloth",), ("cable", "cloth")):
        with test.subTest(moved=moved):
            state, control, goal = solver.create_state(dt=DT), solver.create_control(), start.copy()
            for kind, ids in owned.items():
                if kind in moved:
                    target = start.copy()
                    target[ids] += np.array(move[kind], dtype=np.float32)
                    goal[ids] = target[ids]
                    getattr(control, f"_monolithic_{kind}").target_position.assign(target)
                elif kind != "cable":
                    delattr(control, f"_monolithic_{kind}")
            solver.step(state, state, control, dt=DT)
            assert_converged(test, solver.last_stats)
            np.testing.assert_array_equal(state.particle_q.numpy()[held], goal[held])


def test_changed_model_values_are_refused(test, device):
    """The solver keeps the materials and masses it was built with, so a later change of the Model is an error."""
    strip = Strip(device, "fp32")
    for name in ("tri_materials", "particle_mass", "particle_inv_mass", "particle_flags"):
        array = getattr(strip.model, name)
        values, before = array.numpy().copy(), strip.snapshot()
        changed = values.copy()
        changed[-1] = 0 if name == "particle_flags" else 0.5
        array.assign(changed)
        with test.assertRaisesRegex(ValueError, rf"Model\.{name} of a cloth changed after the solver was built"):
            strip.step()
        assert_unchanged(strip, before)
        setattr(strip.model, name, wp.zeros(1, dtype=array.dtype, device=strip.model.device))
        with test.assertRaisesRegex(ValueError, rf"Model\.{name} of a cloth changed"):
            strip.step()
        array.assign(values)
        setattr(strip.model, name, array)
        assert_converged(test, strip.step())


class TestClothMovingClamps(unittest.TestCase):
    """The solver runs."""

    def test_only_the_cloth_part_of_the_model_counts(self):
        """A hinge and a particle mass of the tet body beside the cloth may change; a hinge of the cloth may not."""
        rest, faces = grid(2, 2, CELL)
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        mass = np.bincount(faces.ravel(), np.full(faces.size, CELL**2 / 2 * DENSITY / 3))
        for i, (point, value) in enumerate(zip(rest, mass, strict=True)):
            builder.add_particle(wp.vec3(*map(float, point)), wp.vec3(), 0.0 if i < 3 else float(value))
        for face in faces:
            builder.add_triangle(*map(int, face), tri_ke=100, tri_ka=100, tri_kd=0, tri_drag=0, tri_lift=0)
        builder.add_soft_mesh(
            pos=wp.vec3(1.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(),
            vertices=[wp.vec3(*p) for p in ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1))],
            indices=[0, 1, 2, 3],
            density=1000,
            k_mu=1e4,
            k_lambda=1e4,
            k_damp=0,
            add_surface_mesh_edges=False,
        )
        # A hinge of the cloth and one of the tet body, both without stiffness.
        for corners in ((1, 3, 0, 4), (9, 10, 11, 12)):
            builder.add_edge(*corners, edge_ke=0.0, edge_kd=0.0)
        model = builder.finalize(device="cpu")
        sheet = SolverMonolithic.ClothInput(
            triangle_ids=tuple(range(len(faces))), bending=(1e-5, 2e-5), thickness=1e-3, surface_density=DENSITY
        )
        solver = SolverMonolithic(
            model,
            cloth_inputs=[sheet],
            tet_rest_density=wp.full(model.tet_count, 1000, dtype=float, device=model.device),
            pcg_mode="production",
            friction_velocity_scale=0.1,
        )
        state, control = solver.create_state(dt=DT), solver.create_control()
        bending, masses = np.zeros((2, 2)), model.particle_mass.numpy().copy()
        bending[1, 0], masses[-1] = 1.0, 2 * masses[-1]
        model.edge_bending_properties.assign(bending)
        model.particle_mass.assign(masses)
        solver.step(state, state, control, dt=DT)
        self.assertTrue(solver.last_stats.converged, solver.last_stats.failure_reason)
        bending[0, 0] = 1.0
        model.edge_bending_properties.assign(bending)
        with self.assertRaisesRegex(ValueError, r"Model\.edge_bending_properties of a cloth changed"):
            solver.step(state, state, control, dt=DT)


for _test in (
    test_clamps_follow_targets,
    test_pulled_strip_has_the_exact_tension,
    test_moving_clamps_balance_the_sheet,
    test_carried_sheet_is_not_strained,
    test_model_targets_match_no_control,
    test_invalid_targets_are_refused,
    test_refused_step_leaves_no_stale_target,
    test_restart_keeps_targets,
    test_target_too_far_is_named,
    test_out_of_iterations_names_the_move,
    test_moved_clamps_need_their_history,
    test_capture_exports_targets,
    test_each_kind_follows_its_own_targets,
    test_changed_model_values_are_refused,
):
    add_function_test(TestClothMovingClamps, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
