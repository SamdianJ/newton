# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Reduced normal-alignment constraints for loaded faces of sharp FREE boxes."""

from dataclasses import replace

import numpy as np
import warp as wp

from ...geometry import GeoType
from . import box_activation_kernels as kernels
from . import iteration
from .box_activation_modes import SWEEP, AreaModes
from .contact_actor import _actor_geometry
from .solver_types import _StepFailure


class BoxActivation:
    """Collect only certified, loaded, sharp BOX/BOX orientation conflicts."""

    def __init__(self, solver):
        self.device = solver.model.device
        self.count = 0
        self.forecast_seen = False
        # Relative orientation has at most 3*(n-1) independent angular rows.
        self.pairs = wp.empty(3 * (solver._rigid.count - 1), dtype=kernels.Pair, device=self.device)
        self.found = wp.zeros(3, dtype=int, device=self.device)
        self.forecast = wp.empty_like(solver._delta)
        self.groups = None

    def buffers(self):
        yield self.pairs
        yield self.found
        if self.count:
            yield from self.groups.buffers()

    def reset(self):
        self.count = 0
        self.forecast_seen = False

    def prepare(self):
        if self.count:
            self.groups.load.zero_()
            self.groups.members.zero_()
            self.groups.axes.zero_()
            self.groups.dots.zero_()
            if self.groups.modes is not None:
                self.groups.modes.status.zero_()
        self.found.zero_()

    def apply(self, batch):
        g = self.groups
        wp.launch(
            kernels.apply,
            batch.batch_capacity,
            [
                batch.samples,
                batch.current,
                batch.pool.candidates,
                self.pairs,
                g.trial if g.modes is None else g.modes.values,
                self.count,
                g.member,
                g.modes.keys if g.modes is not None else batch._empty_int,
                g.modes.tags if g.modes is not None else batch._empty_int,
                g.modes.status if g.modes is not None else batch._empty_int,
            ],
            device=self.device,
        )

    def collect(self, batch):
        contact = batch.contact
        out = batch.pool.candidates
        if self.count:
            g = self.groups
            wp.launch(
                kernels.gather,
                self.count,
                [
                    self.pairs,
                    batch.current,
                    out,
                    g.trial,
                    g.member,
                    g.members,
                    g.axes,
                    g.dots,
                    g.load,
                    batch._flags,
                    g.modes is None,
                ],
                device=self.device,
            )
        wp.launch(
            kernels.detect,
            1,
            [
                batch._flags,
                batch.samples,
                batch.current,
                out,
                contact.types,
                contact.bodies,
                batch.support,
                self.pairs,
                self.found,
                self.count,
            ],
            device=self.device,
        )

    def _detected(self, identity):
        n, unsupported, first = self.found.numpy()
        return int(n) if not unsupported and first == identity + 1 else 0

    def save_forecast(self, solver, identity):
        if self._detected(identity):
            wp.copy(self.forecast, solver._problem.difference(solver._original, solver._accepted))
            self.forecast_seen = True

    def begin(self, solver, identity):
        added = self._detected(identity)
        # A point basis is valid only for the original set of loaded faces.
        if not added or (self.count and self.groups.modes is not None):
            return
        previous = self.count
        self.count += added
        if not previous:
            solver._variational["box_activation_attempt"] = {"iteration": solver._metrics["nonlinear_iterations"]}
        attempt = solver._variational["box_activation_attempt"]
        attempt["groups"] = self.count
        if previous:
            attempt.setdefault("extensions", []).append((solver._metrics["nonlinear_iterations"], previous, self.count))
        old = self.groups
        if old is None or old.capacity < self.count:
            self.groups = _Groups(solver, self.count, self.pairs, self.forecast)
            if previous:
                wp.copy(self.groups.weights, old.weights, count=previous)
        self.groups.count = self.count
        self.groups.modes = None
        # Keep accepted weights only. The rejected trial may have proposed other values.
        self.groups.weights[previous : self.count].fill_(1)
        wp.copy(self.groups.trial, self.groups.weights, count=self.count)

    def initialize(self, solver, dt):
        # The projected predictor can expose another face. Each retry adds at least
        # one distinct group, up to the dimension of the relative rotations.
        while True:
            before = self.count
            self.groups.initialize(solver, dt)
            if self.count == before:
                return


class _Probes:
    """One real, loaded representative per group. All group members share its angular equation."""

    def __init__(self, batch, n, width=kernels.VARIANTS):
        size = width * n
        device = batch.device
        self.geometry = batch._geometry(size, rotation=True)
        self.count = wp.zeros(1, dtype=int, device=device)
        self.flags = wp.zeros(3, dtype=int, device=device)
        self.body = wp.array(np.arange(2 * size, dtype=np.int32), device=device)
        self.sources = wp.array(np.arange(0, 2 * size, 2, dtype=np.int32), device=device)
        self.targets = wp.array(np.arange(1, 2 * size, 2, dtype=np.int32), device=device)
        self.kinds = wp.ones(2 * size, dtype=int, device=device)
        self.types = wp.full(2 * size, int(GeoType.BOX), dtype=int, device=device)
        self.sdf = wp.full(2 * size, -1, dtype=int, device=device)
        self.steps = wp.zeros(2 * size, dtype=batch.vector, device=device)
        self.rotation_steps = wp.empty(2 * size, dtype=batch._empty_rotation.dtype, device=device)
        self.rotation_steps.fill_(batch._empty_rotation.dtype(0, 0, 0, 1))
        self.origins = wp.empty_like(self.steps)
        self.proposals = wp.empty_like(self.steps)
        self.offsets = wp.empty_like(self.steps)
        self.sizes = wp.empty_like(self.steps)
        self.orientations = wp.empty_like(self.rotation_steps)
        self.frames = wp.empty(2 * size, dtype=batch.contact.transform, device=device)
        self.points = wp.empty(size, dtype=batch.vector, device=device)
        self.normals = wp.empty_like(self.points)
        self.world = wp.empty_like(self.points)

    def query(self, solver, groups, *, verify):
        c = solver._contact
        b = c._batch
        state = solver._accepted
        h = state._monolithic_coupled
        k = solver._kinematics
        joint = None if verify else groups.modes
        width = kernels.PROBES if verify else kernels.VARIANTS
        if joint is not None:
            width = SWEEP * kernels.PROBES
        size = groups.count * width
        self.count.fill_(size)
        self.flags.zero_()
        wp.launch(
            kernels.neighbors,
            size,
            [
                groups.pairs,
                b.all_samples,
                c.bodies,
                b.support.com,
                c.transforms,
                c.scales,
                h.rigid_com,
                h.rigid_rotation,
                self.origins,
                self.offsets,
                self.frames,
                self.sizes,
                self.orientations,
                self.points,
                self.normals,
                width,
                solver._rigid.rows,
                solver._rigid.quat_n,
                solver._rigid_steps(state)[1],
                solver._delta,
                self.proposals,
                joint.proposals if joint is not None else self.proposals.reshape((-1, 1)),
            ],
            device=b.device,
        )
        # Keep these probes separate from the solver's contact caches, pool, flags and physical state.
        wp.launch(
            _actor_geometry,
            size,
            [
                state.particle_q,
                k.poses,
                k.com,
                k.jt,
                k.jw,
                self.origins,
                self.orientations,
                *b._derived_steps[:3],
                self.steps,
                self.rotation_steps,
                b._empty_vector,
                b._empty_vector,
                False,
                self.offsets,
                self.kinds,
                self.body,
                self.body,
                self.frames,
                self.sources,
                self.targets,
                b._empty_int,
                b._empty_int,
                self.points,
                self.normals,
                c.triangles,
                self.types,
                self.sizes,
                self.sdf,
                c.table,
                c.smooth_table,
                b._empty_int,
                b._empty_selector,
                b._empty_vector,
                0,
                b.dtype(c.quaternion_norm_tolerance),
                self.geometry,
                self.world,
                self.flags,
                False,
                self.count,
                b.dtype(0),
                False,
            ],
            device=b.device,
        )
        if joint is not None:
            joint.assign(solver, groups, self.geometry.soft_normal)
            return
        if not verify:
            wp.launch(
                kernels.closest,
                1,
                [
                    groups.pairs,
                    groups.count,
                    groups.trial,
                    self.geometry,
                    self.proposals,
                    solver._rigid.rows,
                    solver._delta,
                ],
                device=b.device,
            )
            return
        wp.launch(
            kernels.bracket,
            groups.count,
            [groups.pairs, b.all_samples.gaps, groups.dots, self.geometry, self.flags, groups.witness],
            device=b.device,
        )


class _Groups:
    """Device storage for a reduced solve. Grow only on the first conflict of a new size."""

    def __init__(self, solver, n, pairs, forecast):
        batch = solver._contact._batch
        self.capacity = n
        self.modes = None
        self.pairs = pairs
        self.forecast = forecast
        self.device = batch.device
        self.dtype = batch.dtype
        self.dofs = solver._delta.shape[0]
        # The projected predictor can span multiple contact batches.
        self.member = wp.full(solver._contact.count, -1, dtype=int, device=self.device)
        self.members = wp.empty(n, dtype=int, device=self.device)
        self.axes = wp.empty(n, dtype=batch.vector, device=self.device)

        def array(shape):
            return wp.empty(shape, dtype=self.dtype, device=self.device)

        self.dots = array(n)
        self.witness = wp.zeros(n, dtype=self.dtype, device=self.device)
        self.probes = _Probes(batch, n)
        self.best = array(self.dofs)
        self.fixed_axes = wp.empty_like(self.axes)
        self.fixed_dots = array(n)
        self.fixed_members = wp.empty_like(self.members)
        self.weights = array(n)
        self.trial = array(n)
        self.target = array(n)
        self.correction = array(n)
        self.norms = array(n)
        self.load = array((n, self.dofs))
        self.columns = array((n, self.dofs))
        self.response = array((n, self.dofs))
        self.matrix = array((n, n + 1))
        self.base = array(self.dofs)
        self.adjusted = array(self.dofs)
        self.packet = array(4)
        self.failure = wp.empty(1, dtype=int, device=self.device)

    def buffers(self):
        yield from (self.member, self.members, self.axes, self.dots, self.trial, self.load)
        if self.modes is not None:
            yield from self.modes.buffers()

    def assess(self, solver, residual, scale, *, converged=True):
        if self.modes is not None and self.modes.changed():
            raise _StepFailure(solver.Status.NONLINEAR_STAGNATION, "Changed box area mode membership")
        if converged:
            self.probes.query(solver, self, verify=True)
        wp.launch(
            kernels.assess,
            1,
            [
                residual,
                solver._criterion.physical,
                scale,
                self.members,
                self.dots,
                self.weights if self.modes is None else self.modes.minimum,
                self.count,
                self.packet,
                self.witness,
            ],
            device=self.device,
        )
        peak, bound, ready, legal = self.packet.numpy()
        self.ready = bool(ready)
        self.bound = bound
        return bool(legal and peak <= 1)

    def freeze(self):
        wp.copy(self.fixed_axes, self.axes)
        wp.copy(self.fixed_members, self.members)
        wp.copy(self.fixed_dots, self.dots)
        if self.modes is not None:
            self.modes.freeze(self.columns)
        else:
            wp.copy(self.columns, self.load)

    def accept(self):
        wp.copy(self.weights, self.trial)

    def report(self, solver):
        n = self.count
        pairs = self.pairs[:n].numpy()
        members = self.members[:n].numpy()
        dots = self.dots[:n].numpy()
        weights = self.weights[:n].numpy()
        witness = self.witness[:n].numpy()
        solver._variational["box_activation"] = [
            {
                "source": int(pairs[i]["source"]),
                "target": int(pairs[i]["target"]),
                "normal": int(pairs[i]["normal"]),
                "face": int(pairs[i]["face"]),
                "samples": int(members[i]),
                "dot": float(dots[i]),
                "weight": float(weights[i]),
                "neighbor_dot": float(witness[i]),
            }
            for i in range(n)
        ]

        if self.modes is not None:
            self.modes.report(solver._variational["box_activation"])

    def propose(self, solver, alpha, *, seed=False):
        wp.launch(
            kernels.retract,
            1,
            [
                solver._rigid.rows,
                solver._rigid.quat_n,
                solver._rigid_steps(solver._accepted)[1],
                solver._contact.transforms,
                self.pairs,
                self.weights,
                self.target,
                self.trial,
                self.forecast if seed else self.base,
                solver._delta,
                self.response,
                self.matrix,
                self.correction,
                self.count,
                self.dtype(alpha),
                seed,
                self.fixed_members,
                self.failure,
                self.axes,
                self.best,
                self.modes is not None,
            ],
            device=self.device,
        )
        if self.modes is not None:
            if not self.modes.propose(self, solver):
                return False
        elif self.failure.numpy()[0]:
            return False
        self.probes.query(solver, self, verify=False)
        return True

    def initialize(self, solver, dt):
        # A retracted predictor is an initial guess only. Never publish it
        # on a stop or change the physical reference from the original restart.
        self.target.fill_(1)
        if self.propose(solver, 1, seed=True):
            problem = solver._problem
            problem.candidate(solver._numpy_dtype(1), dt)
            if problem.evaluate_trial(dt) is not None and problem.domain(solver._accepted, solver._trial):
                problem.accept()
                self.accept()
                self.modes = AreaModes.create(solver, self)
                if self.modes is not None:
                    # With point modes these two arrays hold a quarter of the mean log-odds.
                    self.weights.zero_()
                    self.trial.zero_()
                    if self.probes.points.shape[0] < self.count * SWEEP * kernels.PROBES:
                        self.probes = _Probes(solver._contact._batch, self.count, SWEEP * kernels.PROBES)
                solver._variational["box_activation_attempt"]["predictor"] = True
                return
        wp.copy(self.trial, self.weights)

    def direction_solve(self, solver, residual, scale, limits, caps, k, retry, regularization):
        problem = solver._problem
        native = solver._numpy_dtype
        if self.modes is not None and self.modes.changed():
            raise _StepFailure(solver.Status.NONLINEAR_STAGNATION, "Missing point area contact record")

        def solve(value, bounds, goal):
            config = problem.pcg_config({name: x / 8 for name, x in goal.items()})
            return iteration.solve_direction(
                solver,
                value,
                scale,
                bounds,
                replace(config, linear_tolerance=config.linear_tolerance / 8),
                iteration=k,
                retry=retry,
                regularization=regularization,
            )

        wp.launch(kernels.set_rhs, self.dofs, [solver._rhs, residual, scale], device=self.device)
        fine = max(native(solver.linear_tolerance) * solver._rhs_norms_host[0], native(0.5) * self.bound)
        if not solve(residual, limits, {name: min(fine, x) for name, x in limits.items()}):
            return False
        wp.copy(self.base, solver._delta)
        n = self.count
        if not self.ready:
            self.target.fill_(1)
            self.response.zero_()
            self.columns.zero_()
            return True
        wp.launch(kernels.norms, n, [self.columns, scale, self.norms], device=self.device)
        for i, norm in enumerate(self.norms[:n].numpy()):
            if norm == 0:
                self.response[i].zero_()
                continue
            bounds = {name: max(caps[name], native(solver.linear_tolerance) * norm) for name in limits}
            wp.launch(kernels.set_rhs, self.dofs, [solver._rhs, self.columns[i], scale], device=self.device)
            if not solve(self.columns[i], bounds, bounds):
                return False
            wp.copy(self.response[i], solver._delta)
        wp.launch(
            kernels.reduce_system,
            1,
            [
                solver._rigid.rows,
                self.pairs,
                self.fixed_axes,
                self.fixed_dots,
                self.fixed_members,
                self.weights,
                self.base,
                self.response,
                self.matrix,
                self.target,
                n,
                self.dtype(np.finfo(native).eps),
                self.failure,
                self.modes is not None,
            ],
            device=self.device,
        )
        if self.failure.numpy()[0]:
            raise _StepFailure(solver.Status.NONLINEAR_STAGNATION, "Rank-deficient box orientation system")
        return True

    def posterior_ratio(self, solver, residual, scale, limits, alpha):
        """Check H dx + C dw + residual after all corrections, in the original PCG units."""
        wp.launch(
            kernels.equation,
            self.dofs,
            [
                residual,
                self.columns,
                self.weights,
                self.trial,
                self.count,
                self.dtype(alpha),
                solver._delta,
                self.adjusted,
                solver._rhs,
                scale,
            ],
            device=self.device,
        )
        error = solver._physical_linear_error(None, None, self.adjusted, scale, device_result=True)
        norms = solver._problem.posterior_norms(error)
        return float(np.max([norms[i, 0] / limits[name] for i, (name, _) in enumerate(solver._problem.blocks)]))
