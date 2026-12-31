# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Keep the evaluation of an accepted trial as that of the next Newton iterate."""

import warp as wp

from .producers import ClothProducer, ContactProducer, RigidProducer, _ClothContactProducer

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel
def _raise_flag(source: wp.array[int], flags: wp.array[int], slot: int):
    if source[wp.tid()] != 0:
        wp.atomic_max(flags, slot, 1)


class _TrialReuse:
    """Spare the evaluation of an accepted trial's state after the candidate refresh.

    An accepted trial was evaluated with the contact candidates of the previous iterate. Its state is then evaluated
    again with refreshed ones, which gives the same energy, residual and tangent whenever the same contacts
    contribute: a candidate that contributes nothing changes none of them, and sums run in identity order. So the trials
    of these scenes also build their tangents, and after the refresh only the contact responses are computed and
    compared, by identity, with the contacts of the trial. Any difference, flag, overflow or failed trial tangent leaves
    the iterate to a full evaluation.

    Cloth scenes only: free rigid bodies, sheets and their contact. The operator of a cable reads live tangents, which a
    rejected trial would change; joints, hard constraints and tets are not covered.
    """

    PRODUCERS = (RigidProducer, ClothProducer, ContactProducer, _ClothContactProducer)

    def __init__(self, problem):
        # The problem owns this object: it is passed in, not kept, so that a dropped solver leaves no cycle.
        solver = problem.solver
        self.contacts = tuple(
            p for p in problem.interactions if isinstance(p, (ContactProducer, _ClothContactProducer))
        )
        for producer in self.contacts:
            producer.contact.pool.enable_matching()
        # [the trial's evaluation does not hold, a row lies outside its physical bound].
        device = solver.model.device
        self._flags = wp.zeros(2, dtype=int, device=device)
        self._host = wp.zeros_like(self._flags, device="cpu", pinned=True) if device.is_cuda else None
        self._kept = None

    @classmethod
    def supports(cls, problem):
        solver = problem.solver
        return bool(
            solver._cloths
            and all(type(producer) in cls.PRODUCERS for producer in problem.producers)
            and solver._connections is None
            and solver._mimic is None
            and solver._contact_spatial
            and solver._contact.pool.lazy_force
        )

    def _identity(self, solver, state, dt, refreshed=0):
        evaluations = tuple(producer.contact.evaluation_generation for producer in self.contacts)
        # The refresh after an acceptance advances the candidate set of each contact by one.
        candidates = tuple(producer.contact.candidate_generation - refreshed for producer in self.contacts)
        return id(state), float(dt), solver._evaluation_count, evaluations, candidates

    def clear(self):
        self._kept = None

    def keep(self, problem, dt, energy, absolute):
        """Keep the trial evaluation that just passed its checks."""
        solver = problem.solver
        self._kept = self._identity(solver, solver._trial, dt), energy, absolute

    def take(self, problem, dt):
        """The accepted state's energies and whether every row is inside its physical bound, from the kept trial; None
        when the state has to be evaluated."""
        kept, self._kept = self._kept, None
        solver = problem.solver
        state = solver._accepted
        # The state objects change places when a trial is accepted.
        if kept is None or kept[0][0] != id(state):
            return None
        counts = solver._variational.setdefault("trial_reuse", {"accepted": 0, "reused": 0})
        counts["accepted"] += 1
        if solver._current_state is not state or kept[0] != self._identity(solver, state, dt, refreshed=1):
            return None
        sources = [solver._cloth_batch.objective.tangent_flags]
        for producer in self.contacts:
            producer.match(solver, state, dt)
            sources.extend(array[:1] for array in (producer.contact.flags, producer.contact.pool.match_buffers()[0]))
        bound = [solver._complete_r, solver._complete_a, solver._criterion.physical, solver._criterion.noise]

        def execute():
            self._flags.zero_()
            for source in sources:
                wp.launch(_raise_flag, source.size, [source, self._flags, 0], device=solver.model.device)
            if problem._physical_bound:
                problem._judge_rows(self._flags, 1)

        solver._graphs.run("problem_reuse", (), [*sources, *bound, self._flags], execute)
        different, outside = (int(value) for value in problem._read(self._flags, self._host))
        if different:
            return None
        counts["reused"] += 1
        # An evaluation of this iterate like any other to whoever tracks them (``_iterate_token``).
        solver._evaluation_count += 1
        for producer in self.contacts:
            producer.reuse(solver)
        return kept[1], kept[2], problem._physical_bound and not outside
