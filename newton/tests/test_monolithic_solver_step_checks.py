# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The step's own checks (P10b W2b): its input checks come back in one read before the inertial prediction's
domain check, its publication checks in two and the diagnostics of every step in one; each check keeps its message
and its place in the order, and a failed publication restores the output.

A read is a ``numpy()`` of an array on the solver's device or a ``wp.copy`` from a CUDA array into host memory.
The input phase runs from the step's entry to the Newton loop, the publication phase from the end of the loop to
the step's diagnostics, the diagnostics phase from there to the end of the step; a repeated final evaluation,
assembly and assessment inside the publication phase (a stopped step, a verdict not reused, or an FP32 step that met
its physical bounds before assembling) is not counted. Rigid actors and cloth or
cable material history keep their own host checks; these scenes have none."""

import contextlib
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import solver_monolithic
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, scene, snapshot, solver
from newton.tests.unittest_utils import add_function_test, get_test_devices

PRECISIONS = ("fp64", "fp32")
INERTIA = "Articulation inertia must be positive definite on every free DOF"
UNIT_TARGET = "Floating root joint .*: a driven root's target quaternion must be unit"
FORCES = "Articulation requires finite spatial wrenches and gravity"


def build(device, precision):
    model = scene(device)
    run = solver(model, precision=precision, mode="production", graph=device.is_cuda)
    state = run.create_state(dt=0.001)
    return model, run, state


def build_driven(device, precision):
    """The coupled scene with an implicit PD drive on the revolute DOF (its targets are copied after their checks)."""
    model = scene(device)
    model.joint_target_ke.assign(np.array([10.0, 0.0], dtype=np.float32))
    model.joint_target_kd.assign(np.array([0.1, 0.0], dtype=np.float32))
    modes = model.joint_target_mode.numpy()
    modes[0] = int(newton.JointTargetMode.POSITION_VELOCITY)
    model.joint_target_mode.assign(modes)
    run = SolverMonolithic(
        model,
        friction_velocity_scale=0.01,
        tet_rest_density=wp.full(model.tet_count, 1000, dtype=float, device=device),
        pcg_mode="production",
        use_cuda_graph=device.is_cuda,
        precision=precision,
        joint_terms=SolverMonolithic.JointTerms(implicit_pd=True, limits=True, limit_width=(0.01, 0.01)),
    )
    state = run.create_state(dt=0.001)
    return model, run, state


def build_floating(device, precision):
    """A floating-base chain beside a fixed-base tree."""
    from newton.tests.test_monolithic_joint_floating_base import floating_chain, make_solver  # noqa: PLC0415

    def fixed_tree(builder):
        base = builder.add_link(mass=0.4, inertia=wp.diag(wp.vec3(1e-3)))
        builder.add_articulation([builder.add_joint_revolute(-1, base, axis=(0, 0, 1), limit_ke=0.0, limit_kd=0.0)])

    model = floating_chain(device, edit=fixed_tree)
    run = make_solver(model, precision, pcg_mode="production", use_cuda_graph=device.is_cuda)
    state = run.create_state(dt=0.001)
    return model, run, state


def build_driven_floating(device, precision):
    """The floating chain with its root driven (its target quaternion is checked by the root snapshot)."""
    from newton.tests.test_monolithic_joint_floating_base import make_solver  # noqa: PLC0415
    from newton.tests.test_monolithic_joint_floating_drive import driven_chain  # noqa: PLC0415

    model = driven_chain(device)
    run = make_solver(
        model,
        precision,
        pcg_mode="production",
        use_cuda_graph=device.is_cuda,
        joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
    )
    state = run.create_state(dt=0.001)
    return model, run, state


class PhaseReads:
    """Reads per step in the input, publication and diagnostics phases."""

    def __init__(self, run):
        self.run, self.device = run, run.model.device
        self.phase, self.reading, self.excluded = None, False, 0
        self.steps = []

    def _count(self):
        if self.phase is not None and not self.excluded:
            self.steps[-1][self.phase] += 1

    def patches(self):
        counter, run = self, self.run
        numpy_original, copy_original = wp.array.numpy, wp.copy

        def numpy(array, *args, **kwargs):
            if array.device == counter.device and not counter.reading:
                counter._count()
            # A device array's numpy() copies to the host itself; that copy is the same read.
            reading, counter.reading = counter.reading, True
            try:
                return numpy_original(array, *args, **kwargs)
            finally:
                counter.reading = reading

        def copy(dest, src, *args, **kwargs):
            device = getattr(src, "device", None)
            if device is not None and device.is_cuda and not dest.device.is_cuda and not counter.reading:
                counter._count()
            return copy_original(dest, src, *args, **kwargs)

        step, iterate, diagnostics = run.step, run._iterate_articulation, run._step_diagnostics

        def counted_step(*args, **kwargs):
            counter.steps.append({"input": 0, "publication": 0, "diagnostics": 0})
            counter.phase = "input"
            try:
                return step(*args, **kwargs)
            finally:
                counter.phase = None

        def counted_iterate(*args, **kwargs):
            counter.phase = None
            try:
                return iterate(*args, **kwargs)
            finally:
                counter.phase = "publication"

        def counted_diagnostics(*args, **kwargs):
            counter.phase = "diagnostics"
            return diagnostics(*args, **kwargs)

        def excluded(owner, name):
            original = getattr(owner, name)

            def wrapper(*args, **kwargs):
                counter.excluded += 1
                try:
                    return original(*args, **kwargs)
                finally:
                    counter.excluded -= 1

            return patch.object(owner, name, wrapper)

        return [
            patch.object(wp.array, "numpy", numpy),
            patch.object(wp, "copy", copy),
            patch.object(run, "step", counted_step),
            patch.object(run, "_iterate_articulation", counted_iterate),
            patch.object(run, "_step_diagnostics", counted_diagnostics),
            excluded(run._problem, "evaluate_accepted"),
            excluded(run._problem, "linearize"),
            excluded(run._problem, "record_residual"),
            excluded(solver_monolithic, "measure"),
        ]


def test_step_checks_read_once_before_the_prediction_and_twice_to_publish(test, device):
    """After the first step (which allocates its scratch states): at most two reads in the input phase (the input
    checks and the inertial prediction's domain), two in the publication phase (the final candidate's domain, gates
    and inertia; the publication's force, state checks, joint force and floating-root diagnostics) and one for the
    diagnostics of every step. With floating roots their checks, snapshot and saturation add no read."""
    for name, builder in (("coupled", build), ("floating", build_floating)):
        for precision in PRECISIONS:
            with test.subTest(scene=name, precision=precision):
                model, run, state = builder(device, precision)
                out = run.create_state(dt=0.001)
                control = model.control()
                run.step(state, out, control, dt=0.001)
                counter = PhaseReads(run)
                with contextlib.ExitStack() as stack:
                    for p in counter.patches():
                        stack.enter_context(p)
                    for _ in range(3):
                        run.step(state, out, control, dt=0.001)
                        test.assertTrue(run.last_stats.converged, run.last_stats)
                        state, out = out, state
                for reads in counter.steps:
                    test.assertLessEqual(reads["input"], 2, counter.steps)
                    test.assertLessEqual(reads["publication"], 2, counter.steps)
                    test.assertLessEqual(reads["diagnostics"], 1, counter.steps)


def test_input_errors_keep_their_order(test, device):
    """With several invalid inputs the step reports the one the checks met first, leaves both states untouched and
    steps normally once the inputs are valid again."""

    def nonfinite(array, index=0):
        values = array.numpy().copy()
        values.reshape(len(values), -1)[index, 0] = np.nan
        array.assign(values)

    def nonfinite_gravity():
        gravity = current["run"].model.gravity
        values = gravity.numpy().copy()
        values[0, 2] = np.nan
        gravity.assign(values)

    def changed_rate(state):
        bound = state._monolithic_coupled.bound_qd
        values = bound.numpy().copy()
        values[-1] += 0.01
        bound.assign(values)

    def short_control(control):
        control.joint_f = wp.zeros(control.joint_f.size + 1, dtype=wp.float32, device=control.joint_f.device)

    current = {}

    def nonunit_root_target(control):
        # The w component of the driven root's target quaternion (finite, so only the root snapshot sees it).
        t = int(current["run"]._floating.target_starts.numpy()[0])
        values = control.joint_target_q.numpy()
        values[t + 6] = 2.0
        control.joint_target_q.assign(values)

    def duplicate_drive(control):
        # A force on the driven DOF, with new targets that a copy before the check would take.
        control.joint_f.assign(np.array([1.0, 0.0], dtype=np.float32))
        control.joint_target_q.assign(np.full(control.joint_target_q.size, 0.3, dtype=np.float32))

    cases = (
        # (scene, edits of state_in, state_out and control, expected message)
        (
            "state_in before control",
            lambda s, o, c: (nonfinite(s.particle_q), nonfinite(c.joint_f)),
            "Nonfinite articulation state: particle_q",
        ),
        # Its FK is not finite either; the state check reports before the inertia check.
        ("joint_q before the inertia", lambda s, o, c: nonfinite(s.joint_q), "Nonfinite articulation state: joint_q"),
        (
            "state_out before a host control check",
            lambda s, o, c: (changed_rate(o), short_control(c)),
            "Coordinates/rates changed",
        ),
        (
            "control before forces",
            lambda s, o, c: (nonfinite(c.joint_f), nonfinite_gravity()),
            "Invalid articulation control: joint_f",
        ),
        ("forces", lambda s, o, c: nonfinite_gravity(), FORCES),
        ("host control check", lambda s, o, c: short_control(c), "Invalid articulation control: joint_f"),
        ("driven: duplicate joint_f", lambda s, o, c: duplicate_drive(c), "Duplicate driven joint_f"),
        (
            "driven: duplicate joint_f before forces",
            lambda s, o, c: (duplicate_drive(c), nonfinite_gravity()),
            "Duplicate driven joint_f",
        ),
        (
            "driven: state before duplicate joint_f",
            lambda s, o, c: (nonfinite(s.joint_q), duplicate_drive(c)),
            "Nonfinite articulation state: joint_q",
        ),
        ("floating: root target", lambda s, o, c: nonunit_root_target(c), UNIT_TARGET),
        (
            "floating: root target before forces",
            lambda s, o, c: (nonunit_root_target(c), nonfinite_gravity()),
            UNIT_TARGET,
        ),
        (
            "floating: control before root target",
            lambda s, o, c: (nonunit_root_target(c), nonfinite(c.joint_f)),
            "Invalid articulation control: joint_f",
        ),
        (
            "floating: state before root target",
            lambda s, o, c: (nonfinite(s.joint_q, -1), nonunit_root_target(c)),
            "Nonfinite articulation state: joint_q",
        ),
    )
    builders = {"driven": build_driven, "floating": build_driven_floating}
    for precision in PRECISIONS:
        for name, edit, message in cases:
            with test.subTest(precision=precision, case=name):
                model, run, state = builders.get(name.split(":")[0], build)(device, precision)
                current["run"] = run
                out = run.create_state(dt=0.001)
                run.step(state, out, model.control(), dt=0.001)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                saved, gravity = (snapshot(state), snapshot(out)), model.gravity.numpy().copy()
                control = model.control()
                edit(state, out, control)
                before, after = snapshot(state), snapshot(out)
                targets = run._joint_terms.target_q.numpy().copy()
                with test.assertRaisesRegex(ValueError, message):
                    run.step(state, out, control, dt=0.001)
                assert_snapshot(test, state, before)
                assert_snapshot(test, out, after)
                # Rejected targets are never copied.
                np.testing.assert_array_equal(run._joint_terms.target_q.numpy(), targets)
                model.gravity.assign(gravity)
                for target, values in zip((state, out), saved, strict=True):
                    for key, value in values.items():
                        owner = target._monolithic_coupled if key.startswith("history.") else target
                        getattr(owner, key.removeprefix("history.")).assign(value)
                run.step(state, out, model.control(), dt=0.001)
                test.assertTrue(run.last_stats.converged, run.last_stats)


def test_publication_failures_keep_their_messages_and_output(test, device):
    """A final candidate outside its domain, with non-positive inertia or nonfinite contact force fails the step
    with its own status and message, and an invalid published state raises; the first failure in the original
    order reports, the output keeps its previous values, the failed step records no published-step diagnostics
    (contact force identity, floating-root saturation) and the next step publishes them."""

    @contextlib.contextmanager
    def final_domain(run):
        validate, check = run._validate_final, run._problem.check_domain

        def outside(*args, **kwargs):
            flags = check(*args, **kwargs)
            flags.fill_(1)
            return flags

        def validate_final(*args, **kwargs):
            with patch.object(run._problem, "check_domain", outside):
                return validate(*args, **kwargs)

        with patch.object(run, "_validate_final", validate_final):
            yield

    @contextlib.contextmanager
    def final_inertia(run):
        validate, armature = run._validate_final, run._kinematics._armature
        saved = armature.numpy().copy()

        def validate_final(*args, **kwargs):
            result = validate(*args, **kwargs)
            armature.fill_(armature.dtype(-1e3))
            return result

        try:
            with patch.object(run, "_validate_final", validate_final):
                yield
        finally:
            armature.assign(saved)

    @contextlib.contextmanager
    def contact_force(run):
        publish = run._problem.publish

        def nonfinite(state, *args, **kwargs):
            result = publish(state, *args, **kwargs)
            force = state._monolithic_coupled.contact_joint_force
            force.fill_(force.dtype(np.nan))
            return result

        with patch.object(run._problem, "publish", nonfinite):
            yield

    @contextlib.contextmanager
    def published_state(run):
        bind = run._states.bind

        def invalid(state, *args, **kwargs):
            bind(state, *args, **kwargs)
            state._monolithic_coupled.valid.fill_(0)

        with patch.object(run._states, "bind", invalid):
            yield

    cases = (
        ("domain", (final_domain,), "Final coupled candidate left the local domain", False),
        ("inertia", (final_inertia,), INERTIA, False),
        (
            "domain before inertia",
            (final_domain, final_inertia),
            "Final coupled candidate left the local domain",
            False,
        ),
        ("contact force", (contact_force,), "Final contact force is nonfinite", False),
        ("published state", (published_state,), "Invalid articulation state version/validity", True),
        (
            "contact force before the published state",
            (contact_force, published_state),
            "Final contact force is nonfinite",
            False,
        ),
    )
    for (scene_name, builder), precision, (name, injections, message, raises) in itertools.product(
        (("coupled", build), ("floating", build_floating)), PRECISIONS, cases
    ):
        with test.subTest(scene=scene_name, precision=precision, case=name):
            model, run, state = builder(device, precision)
            out = run.create_state(dt=0.001)
            control = model.control()
            run.step(state, out, control, dt=0.001)
            test.assertTrue(run.last_stats.converged, run.last_stats)
            before, after = snapshot(state), snapshot(out)
            with contextlib.ExitStack() as stack:
                for injection in injections:
                    stack.enter_context(injection(run))
                if raises:
                    with test.assertRaisesRegex(ValueError, message):
                        run.step(state, out, control, dt=0.001)
                else:
                    run.step(state, out, control, dt=0.001)
            stats = run.last_stats
            test.assertTrue(stats.rolled_back, stats)
            test.assertEqual(stats.status, run.Status.NONFINITE)
            test.assertEqual(stats.failure_reason, message)
            # Diagnostics of a published step are recorded only after its checks pass.
            if not raises:
                test.assertNotIn("contact_force_generation", stats.variational)
            test.assertNotIn("floating_root_saturation", stats.variational)
            assert_snapshot(test, state, before)
            assert_snapshot(test, out, after)
            run.step(state, out, control, dt=0.001)
            test.assertTrue(run.last_stats.converged, run.last_stats)
            test.assertIn("contact_force_generation", run.last_stats.variational)
            test.assertEqual("floating_root_saturation" in run.last_stats.variational, scene_name == "floating")


class TestMonolithicSolverStepChecks(unittest.TestCase):
    pass


devices = get_test_devices()
for function in (
    test_step_checks_read_once_before_the_prediction_and_twice_to_publish,
    test_input_errors_keep_their_order,
    test_publication_failures_keep_their_messages_and_output,
):
    add_function_test(TestMonolithicSolverStepChecks, function.__name__, function, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
