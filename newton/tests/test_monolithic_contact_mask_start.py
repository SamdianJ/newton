# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``mask`` alignment policy decides each sample's mask once per physical step, at its start (P8S-H4).

Under ``alignment_policy="mask"`` a sample whose own surface normal and the target's distance gradient have a
positive dot product is on the wrong side of the target, and its whole contact term (energy, normal force and
friction) is omitted. Judged at each iterate, the decision changed within a step and switched a whole term on or off
between two trials: a finite energy step along the Newton direction that no line search passes. It now comes from
the step-start geometry and holds for every evaluation of the step.

Scene: a 60 mm box turned 30 degrees about x rests over the +y top edge of a 100 mm box on the ground, its lowest
edge 2 mm below the lower box's top face and 1 mm inside its +y edge (stiffness 1e7 N/m^3, friction 0.5, 4 mm face
grid, ``current_iterate``). Two ways a sample's iterate-side decision changes within a step occur here:

- a medial plane: a sample of the lower box's +y side face lies inside the upper box 12 um closer to its bottom face
  (unit dot product 0.5: masked) than to its -x face (0: kept); 25 um of downward motion switches its nearest face;
- a zero dot product: samples on the upper box's x faces see the lower box's top face and lower box samples see the
  upper box's x faces, each at a dot product of exactly 0 (kept). Any pitch of the upper box gives one of each mirror
  pair a positive product. In the first step of this scene that swapped the masks of two mirror pairs between the
  accepted iterate and every trial: FP64 stopped on an energy step of 1.3e-8 J at Newton iteration 8, FP32 found no
  trial after 14 regularization retries.

An observer batch holding every sample begins the step at the scene's state and is evaluated along fixed motions of
the upper box: every loaded sample's mask bit must be its step-start decision and the normal contact energy must be
continuous across both events. The control checks that samples on the wrong side at the step start stay masked with
no energy and that ordinary face contacts are kept. The first step of the scene must converge without deepening the
overlap.

Friction is not continuous at a medial plane even with a fixed mask: its load is a constant of the step, but the
slip is split along the current gradient. The energy check covers the normal energy, the term the mask switched.
"""

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.monolithic.contact_batch import _ContactBatch
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_contact_guard_crossing import _axis, _builder, _cfg, _free, rotations
from newton.tests.unittest_utils import add_function_test, get_test_devices

PRECISIONS = ("fp64", "fp32")
UNSET = 2147483647
DT = 2e-3
#: Half extents [m] of the lower and the upper box.
LOWER, UPPER = 0.05, 0.03
#: Motions of the upper box: a translation [m] down and a rotation [rad] about the world y axis through its centre.
DOWN, PITCH = "down", "pitch"
#: Sweep of each motion.
SWEEPS = {DOWN: np.linspace(0.0, 1.0e-4, 11), PITCH: np.linspace(-2.0e-3, 2.0e-3, 11)}
#: Bisection width of the medial-plane crossing [m] and the pitch step [rad] per precision. FP32 rounds the
#: 0.14 m coordinate to 1.5e-8 m and a quaternion to 6e-8.
WIDTH = {"fp64": 1.0e-10, "fp32": 2.0e-8}
TILT = {"fp64": 1.0e-9, "fp32": 1.0e-6}


def tilted_box(device, precision, *, degrees=30.0, gap=-0.002, inset=0.001):
    builder = _builder()
    _free(
        builder,
        (0.0, 0.0, LOWER),
        (0, 0, 0, 1),
        lambda b: builder.add_shape_box(b, hx=LOWER, hy=LOWER, hz=LOWER, cfg=_cfg(builder)),
    )
    quat = _axis((1, 0, 0), degrees)
    corners = np.array(np.meshgrid(*[[-UPPER, UPPER]] * 3)).reshape(3, -1).T @ rotations(np.array([quat]))[0].T
    lowest = corners[np.argmin(corners[:, 2])]
    center = np.array([0.0, LOWER - inset, 2 * LOWER + gap]) - [0.0, lowest[1], lowest[2]]
    _free(
        builder,
        tuple(center),
        quat,
        lambda b: builder.add_shape_box(b, hx=UPPER, hy=UPPER, hz=UPPER, cfg=_cfg(builder)),
    )
    model = builder.finalize(device=device)
    solver = SolverMonolithic(
        model,
        precision=precision,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        friction_velocity_scale=0.01,
        publish_policy="current_iterate",
        newton_max_iterations=20,
        pcg_mode="production",
        use_cuda_graph=wp.get_device(device).is_cuda,
        alignment_policy="mask",
        box_sample_spacing=0.004,
    )
    assert solver._contact.alignment_policy == "mask"
    return solver


def _multiply(a, b):
    """Quaternion product a b, both xyzw."""
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )
    )


class Observer:
    """A batch holding every sample, begun at the scene's state; evaluates the upper box moved along a motion."""

    def __init__(self, solver, state):
        self.solver, self.state, contact = solver, state, solver._contact
        self.count = n = contact.count
        self.batch = _ContactBatch(contact, batch_capacity=n, capacity=None)
        k, h = solver._kinematics, state._monolithic_coupled
        k.evaluate(k.gather_q(state))
        self.batch.begin_step(
            state.particle_q, k.poses, k.com, k.jt, k.jw, rigid_com=h.rigid_com, rigid_rotation=h.rigid_rotation
        )
        self.start_flags = self.batch.start_flags.numpy().tolist()
        self.start_dot = self._dot(self.batch.start.soft_normal, self.batch.start.gradient)
        self.start_masked = self.start_dot > 0
        self.com, self.rotation = h.rigid_com.numpy().copy(), h.rigid_rotation.numpy().copy()
        self.area = self.batch.samples.area.numpy()[:n].astype(float)
        self.gaps = self.batch.samples.gaps.numpy()[:n].astype(float)
        self.stiffness = float(contact.parameters[0])

    def _dot(self, a, b):
        n = self.count
        return np.sum(a.numpy()[:n].astype(float) * b.numpy()[:n].astype(float), axis=1)

    def at(self, motion, t):
        """Evaluate at the upper box moved by ``t``. Returns the flags, the [normal, friction] energy [J], the mask
        bits (1 kept, 2 masked, 0 unloaded), the iterate-side decision, each sample's [normal, friction] energy [J]
        and its gap [m]."""
        solver, state, batch, n = self.solver, self.state, self.batch, self.count
        k, h = solver._kinematics, state._monolithic_coupled
        com, rotation = self.com.copy(), self.rotation.copy()
        if motion == DOWN:
            com[1, 2] -= t
        else:
            rotation[1] = _multiply(_axis((0, 1, 0), np.rad2deg(t)), rotation[1].astype(float))
        h.rigid_com.assign(com)
        h.rigid_rotation.assign(rotation)
        k.evaluate(k.gather_q(state))
        batch.evaluate(
            state.particle_q, k.poses, k.com, k.jt, k.jw, dt=DT, rigid_com=h.rigid_com, rigid_rotation=h.rigid_rotation
        )
        current = batch.current
        return (
            batch.flags.numpy().tolist(),
            batch.pool.energy.result.numpy()[:2].astype(float),
            batch.mask.numpy()[:n].copy(),
            self._dot(current.soft_normal, current.gradient) > 0,
            batch.pool.candidates.energy.numpy()[:n].astype(float),
            current.distance.numpy()[:n].astype(float) - self.gaps,
        )

    def term(self, keys, gap):
        """The normal energy k A u^2 / 2 [J] the mask switches for penetrating samples."""
        depth = np.maximum(-gap[keys], 0.0)
        return float(np.sum(0.5 * self.stiffness * self.area[keys] * depth * depth))


def _check_bits(test, observer, bits, where):
    loaded = np.flatnonzero(bits != 0)
    test.assertGreater(loaded.size, 0, where)
    wrong = loaded[bits[loaded] != np.where(observer.start_masked[loaded], 2, 1)]
    test.assertEqual(
        wrong.size,
        0,
        f"{where}: samples {wrong[:6].tolist()} have mask bits {bits[wrong[:6]].tolist()}, "
        f"masked at the step start {observer.start_masked[wrong[:6]].tolist()}",
    )


def _check_continuous(test, observer, before, after, smooth, switched, where):
    """The normal energy changes across an event by no more than four times its change ``smooth`` [J] over an
    equal interval next to the event, where nothing switches, and 2 % of the switched samples' terms."""
    term = observer.term(switched, before[5])
    jump = after[1][0] - before[1][0]
    test.assertGreater(term, 20.0 * smooth, f"{where}: the switched term must stand out of the smooth change")
    test.assertLess(
        abs(jump),
        4.0 * smooth + 0.02 * term,
        f"{where}: samples {switched[:6].tolist()} switch; normal energy step {jump:.3e} J, their terms {term:.3e} J,"
        f" smooth change {smooth:.3e} J (friction energy step {after[1][1] - before[1][1]:.3e} J)",
    )


def test_mask_decision_holds_within_the_step(test, device):
    """Every loaded sample keeps its step-start mask along both motions, and the normal energy has no step at a
    medial plane or where a zero dot product changes sign."""
    for precision in PRECISIONS:
        solver = tilted_box(device, precision)
        observer = Observer(solver, solver.create_state(dt=DT))
        test.assertEqual(observer.start_flags, [0, UNSET, 0])
        for motion, sweep in SWEEPS.items():
            with test.subTest(precision=precision, motion=motion, check="mask bits"):
                for t in sweep:
                    flags, _energy, bits, _decision, _e, _gap = observer.at(motion, t)
                    test.assertEqual(flags, [0, UNSET, 0], t)
                    _check_bits(test, observer, bits, f"{motion} {t:g}")

        with test.subTest(precision=precision, motion=DOWN, check="energy"):
            previous, crossing = None, None
            for t in SWEEPS[DOWN]:
                _flags, _energy, bits, decision, _e, gap = observer.at(DOWN, t)
                if crossing is None and previous is not None:
                    moved = np.flatnonzero(observer.start_masked & (bits != 0) & (gap < 0) & (decision != previous[1]))
                    if moved.size:
                        crossing = previous[0], t, int(moved[0])
                previous = t, decision
            test.assertIsNotNone(crossing, "no sample masked at the step start crosses a medial plane")
            lower, upper, key = crossing
            side = observer.at(DOWN, lower)[3][key]
            while upper - lower > WIDTH[precision]:
                middle = 0.5 * (lower + upper)
                lower, upper = (middle, upper) if observer.at(DOWN, middle)[3][key] == side else (lower, middle)
            before, after = observer.at(DOWN, lower), observer.at(DOWN, upper)
            test.assertNotEqual(before[3][key], after[3][key])
            smooth = abs(before[1][0] - observer.at(DOWN, lower - (upper - lower))[1][0])
            _check_continuous(test, observer, before, after, smooth, np.array([key]), f"down {lower * 1e3:.6f} mm")

        with test.subTest(precision=precision, motion=PITCH, check="energy"):
            level = observer.at(PITCH, 0.0)
            zero = (observer.start_dot == 0.0) & (level[2] != 0) & (level[5] < 0)
            tilt = TILT[precision]
            for sign in (1.0, -1.0):
                tilted = observer.at(PITCH, sign * tilt)
                switched = np.flatnonzero(zero & tilted[3])
                # Mirror pairs: each pitch gives some of them a positive product.
                test.assertGreater(switched.size, 0, sign)
                # The smooth change over the next equal interval, where no product changes sign.
                beyond = observer.at(PITCH, 2.0 * sign * tilt)
                test.assertTrue(np.array_equal(beyond[3][zero], tilted[3][zero]))
                smooth = abs(beyond[1][0] - tilted[1][0])
                _check_continuous(test, observer, level, tilted, smooth, switched, f"pitch {sign * tilt:g} rad")


def test_wrong_side_samples_stay_masked(test, device):
    """Control: the step-start decision still masks. Penetrating samples on the wrong side at the step start and at
    the evaluated state are masked and carry no energy, and penetrating samples on a kept face at both are kept with
    their energy, among them the upper box's bottom face on the lower box's top face. (A sample the motion carries
    from a masked face to a kept one stays masked: ``test_mask_decision_holds_within_the_step``.)"""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = tilted_box(device, precision)
            observer = Observer(solver, solver.create_state(dt=DT))
            ordinary = set()
            for motion, sweep in SWEEPS.items():
                for t in sweep:
                    _flags, _energy, bits, decision, e, gap = observer.at(motion, t)
                    masked = np.flatnonzero(observer.start_masked & decision & (gap < 0))
                    # The edge region holds tens of wrong-side samples.
                    test.assertGreater(masked.size, 10)
                    test.assertTrue(np.all(bits[masked] == 2), (motion, t, bits[masked]))
                    np.testing.assert_array_equal(e[masked], 0.0)
                    kept = np.flatnonzero(~observer.start_masked & ~decision & (gap < 0))
                    test.assertTrue(np.all(bits[kept] == 1), (motion, t, bits[kept]))
                    test.assertTrue(np.all(e[kept, 0] > 0.0), (motion, t))
                    ordinary.update(kept.tolist())
            # The bottom face on the top face: a unit dot product of -cos 30.
            ordinary = np.array(sorted(ordinary))
            test.assertGreater(int(np.sum(np.abs(observer.start_dot[ordinary] + np.cos(np.pi / 6)) < 1e-6)), 10)


def overlap(state):
    """Overlap depth [m] of the two boxes by separating axes, independent of the sampler."""
    h = state._monolithic_coupled
    p, r = h.rigid_com.numpy().astype(float), rotations(h.rigid_rotation.numpy().astype(float))
    a, b = r[0], r[1]
    axes = np.vstack((a.T, b.T, np.cross(a.T[:, None], b.T[None]).reshape(9, 3)))
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-12]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    extent = LOWER * np.abs(axes @ a).sum(axis=1) + UPPER * np.abs(axes @ b).sum(axis=1)
    return float(np.min(extent - np.abs(axes @ (p[0] - p[1]))))


def test_uncertified_start_keeps_the_iterate_decision(test, device):
    """A step start outside the certified field cannot decide the mask for the whole step. Samples unloaded at the
    step start get a reversed step-start gradient, so the step-start decision opposes the iterate's; pushed into
    contact, they follow the reversed step-start decision while the step start is certified and the iterate's own
    decision once it is marked uncertified or its step-start gradient is zero."""
    for precision in PRECISIONS:
        for case in ("certified", "uncertified", "no gradient"):
            with test.subTest(precision=precision, case=case):
                solver = tilted_box(device, precision)
                observer = Observer(solver, solver.create_state(dt=DT))
                batch, n = observer.batch, observer.count
                smoothing = float(solver._contact.parameters[3])
                start_gap = batch.start.distance.numpy()[:n].astype(float) - observer.gaps
                # Unloaded at the step start, with a step-start decision that reversing the gradient reverses.
                chosen = np.flatnonzero(
                    (start_gap >= 2.0 * smoothing) & (start_gap < 1.5e-3) & (observer.start_dot != 0)
                )
                test.assertGreater(chosen.size, 0)
                gradient = batch.start.gradient.numpy()
                gradient[chosen] = 0 if case == "no gradient" else -gradient[chosen]
                batch.start.gradient.assign(gradient)
                if case == "uncertified":
                    flags = batch.start.uncertified.numpy()
                    flags[chosen] = 1
                    batch.start.uncertified.assign(flags)
                result = observer.at(DOWN, 1.6e-3)
                test.assertEqual(result[0][0], 0, result[0])
                bits, iterate = result[2], result[3]
                loaded = chosen[bits[chosen] != 0]
                test.assertGreater(loaded.size, 0)
                # The reversed step-start decision differs from the iterate's for some of them, so the cases differ.
                test.assertTrue(np.any(iterate[loaded] != ~observer.start_masked[loaded]))
                decision = ~observer.start_masked[loaded] if case == "certified" else iterate[loaded]
                test.assertTrue(np.array_equal(bits[loaded], np.where(decision, 2, 1)), int(loaded.size))


def test_resting_tilted_box_step_converges(test, device):
    """The first step of the resting scene converges, without a stop, a retry or a rollback, and does not deepen
    the overlap."""
    for precision in PRECISIONS:
        with test.subTest(precision=precision):
            solver = tilted_box(device, precision)
            state, control = solver.create_state(dt=DT), solver.create_control()
            before = overlap(state)
            solver.step(state, state, control, dt=DT)
            stats = solver.last_stats
            test.assertFalse(stats.rolled_back, stats.failure_reason)
            test.assertEqual(stats.variational.get("publication_status"), "CONVERGED", stats.failure_reason)
            test.assertTrue(stats.converged, stats.failure_reason)
            test.assertEqual(stats.regularization_retries, 0, stats.failure_reason)
            after = overlap(state)
            test.assertGreater(before, 1.0e-3)
            # Pressed 2 mm in at k = 1e7, the contact pushes the box back: the overlap does not deepen.
            test.assertLessEqual(after, before, (before, after))


class TestMonolithicContactMaskStart(unittest.TestCase):
    pass


for _test in (
    test_mask_decision_holds_within_the_step,
    test_wrong_side_samples_stay_masked,
    test_resting_tilted_box_step_converges,
    test_uncertified_start_keeps_the_iterate_decision,
):
    add_function_test(TestMonolithicContactMaskStart, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
