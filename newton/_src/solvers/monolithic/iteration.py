# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton, regularization and line-search policy for one bound nonlinear problem."""

import math

import numpy as np

from . import iteration_device
from .linear_types import MonolithicPcgWarmStart
from .solver_types import _StepFailure


def acceptance(
    current,
    trial,
    slope,
    alpha,
    merit,
    trial_merit,
    *,
    energy_noise,
    residual_noise,
    slope_noise,
    best_energy=None,
    best_merit=None,
    dtype=np.float64,
):
    """Accept a trial when either the Armijo or the residual-norm predicate holds.

    Both predicates are returned so callers can report which one accepted.
    """
    if not all(math.isfinite(v) for v in (current, trial, slope, merit, trial_merit)):
        raise ValueError("Nonfinite variational trial")
    if not 0 < alpha <= 1 or not all(math.isfinite(v) and v >= 0 for v in (energy_noise, residual_noise, slope_noise)):
        raise ValueError("Invalid variational acceptance parameters")
    a = slope < -slope_noise and trial <= current + dtype(1.0e-4) * alpha * slope + energy_noise
    r = trial_merit <= merit + residual_noise
    # Either metric may rise, but alternating rises must not undo both records.
    a = a and trial <= (current if best_energy is None else best_energy) + energy_noise
    r = r and trial_merit <= (merit if best_merit is None else best_merit) + residual_noise
    accepted = a or r
    improved = accepted and ((a and trial < current - energy_noise) or (r and trial_merit < merit - residual_noise))
    return bool(accepted), bool(a), bool(r), bool(improved)


def blocks(solver):
    return solver._problem.blocks


def measure(solver, residual, reference, scale):
    return solver._problem.assess(residual, reference)


def _measured(solver, residual, reference, scale):
    """Assess through ``measure``, the seam tools wrap; a failed assessment is recorded and ``None`` returned."""
    try:
        return measure(solver, residual, reference, scale)
    except _StepFailure as error:
        return solver._control.fail(error.status, str(error), "assess")


def decide_trial(solver, residual, eps):
    """Read the device's decision on the evaluated trial; the seam tests and tools wrap.

    A wrapper that changes the decision writes it back with ``problem.force_trial``.
    """
    return solver._problem.trial_packet(residual, eps)


def solve_direction(solver, residual, scale, limits, pcg, *, iteration, retry, regularization, device_limits=False):
    """Solve once, then qualify the direction on the device by its true residual in the solver precision.

    The solve stops at the limits and the absolute tolerance of ``pcg`` and the
    direction is held to ``limits``, as given. With ``device_limits`` both take
    what the last assessment wrote on the device instead: ``limits`` and the
    limits of ``pcg`` are then the host's copies of those values, for the
    records, and nothing is uploaded. The Newton loop calls it that way.

    Returns whether a direction qualified. With several worlds that is
    whether any world's did; ``solver._direction_worlds`` then says which.
    """
    self = solver
    several = self._problem.worlds.count > 1
    # With several worlds: whether each world's direction qualified. None did until the solve says so.
    self._direction_worlds = [False] * self._problem.worlds.count if several else None
    if not device_limits:
        self._problem.force_limits(limits)
    native = self._numpy_dtype
    attempt = {
        "iteration": iteration,
        "retry": retry,
        "regularization": regularization,
        "iterations": 0,
        "status": None,
        "failure_reason": None,
    }
    self._variational.setdefault("linear_direction_attempts", []).append(attempt)
    result = self._linear.solve_pcg(
        self._rhs,
        self._y,
        generation=self._generation,
        warm_start=MonolithicPcgWarmStart.ZERO,
        config=pcg,
        delta=self._delta,
        limits=(self._decisions.pcg_absolute, self._decisions.pcg_limits) if device_limits else None,
    )
    self._metrics["linear_iterations"] += result.iterations
    self._metrics["linear_scheduled_slots"] += result.scheduled_slots
    if several:
        # Each world's own solve: a world that did not enter it has none.
        entered = [each.entered for each in result.world_results]
        self._control.count("linear_iterations", entered, [each.iterations for each in result.world_results])
        self._control.count("linear_scheduled_slots", entered, [each.iteration_slots for each in result.world_results])
    attempt.update(
        iterations=result.iterations,
        status=result.status.name,
        graph_rebuilt=result.graph_rebuilt,
        capture_seconds=result.capture_seconds,
    )
    # A failed solve is this direction's failure, not the step's: the caller tries the next regularization.
    failure = self._linear_failure(result.status)
    if several:
        # The summary names the first world that failed; the worlds that solved go on.
        solved = [r.entered and int(r.status) == 0 and r.output_valid for r in result.world_results]
        if any(solved):
            failure = None
        elif failure is None:
            failure = (self.Status.NONFINITE, "Invalid PCG output")
    elif failure is None and not result.output_valid:
        failure = (self.Status.NONFINITE, "Invalid PCG output")
    if failure is not None:
        attempt["failure_reason"] = failure[0].value
        return False
    self._project_gauges()
    direction = self._delta
    error = self._physical_linear_error(None, direction, residual, scale, device_result=True)
    norms = self._problem.posterior_norms(error)
    if not several:
        # The record of one world's posterior check; several worlds keep none (one entry per group of every world
        # on every solve).
        postchecks = {}
        for index, (name, _) in enumerate(blocks(self)):
            # The limit includes the rounding floor: the stored direction resolves its residual only to
            # the rounding of |A| |y|; in FP32 an ill-conditioned limit can lie below it.
            error_norm, _rhs_norm, _magnitude, original, term, internal, limit, floor, _ = norms[index]
            postchecks[name] = {
                "residual": error_norm,
                "limit": limit,
                "rounding_floor": floor,
                "original_residual": original,
                "regularization_term": term,
                "internal_residual": internal,
                "external_minus_internal_norm": error_norm - internal,
            }
        self._variational["linear_postchecks"].append(
            {
                "residual": postchecks[self._problem.aggregate_name]["residual"],
                "limit": min(row["limit"] for row in postchecks.values()),
                "regularization": regularization,
                "actual_regularization": float(native(regularization)),
                "equation": "regularized" if native(regularization) else "original",
                "iteration": iteration,
                "retry": retry,
                "iterations": result.iterations,
                "blocks": postchecks,
            }
        )
    if several:
        # Each world's outcome stands in the rows of its groups; a world that did not solve has none.
        first = self._decisions.aggregate_host
        self._direction_worlds = [
            solved[world] and int(norms[first[world], 8]) == iteration_device.DIRECTION_ACCEPTED
            for world in range(len(solved))
        ]
        if not any(self._direction_worlds):
            attempt["failure_reason"] = "direction_posterior"
        return any(self._direction_worlds)
    decision = int(norms[0, 8])
    if decision == iteration_device.DIRECTION_NONFINITE:
        attempt["failure_reason"] = "nonfinite_posterior"
        return False
    if decision == iteration_device.DIRECTION_ACCEPTED:
        return True
    # A direction whose true residual misses a limit is a linear failure; the
    # caller retries with the next regularization rather than correcting it.
    attempt["failure_reason"] = "direction_posterior"
    return False


def iterate(solver, dt):
    """Keep one direction, one line search, and every row's physical tolerance per iterate.

    Returns the step's status. A failure is recorded in ``solver._control`` and its
    status returned; the conclusions SUCCESS and NONLINEAR_MAX_ITERATIONS record nothing.

    The decisions are taken on the device, per world: whether an iterate has
    converged, stagnated or used its budget, the limits of its linear solve,
    whether a direction qualifies, and whether a trial is accepted. This loop
    reads them back through its packets and reports them; it does not decide.

    Every world iterates for itself. The loop runs while a world has no
    conclusion, a regularization is tried while a world has accepted no trial
    in this iteration, and a step length while a world is in the line search
    of this regularization. Each world's conclusion is kept in
    ``solver._control.worlds``. A world that has its conclusion is still
    evaluated with the others, but nothing of it is written any more: not its
    accepted iterate, not its decisions, and it takes no part in the linear
    solves.
    """
    try:
        return _iterate(solver, dt)
    finally:
        # Outside the loop ``accept`` takes the trial for every world, and the assessment, the trial
        # decision and the linear solve act on every world.
        solver._problem.accept_mask.fill_(1)
        solver._decisions.every_world()
        solver._problem.set_participation(None)


def _iterate(solver, dt):
    self = solver
    control, decisions = self._control, self._decisions
    native = getattr(self, "_numpy_dtype", np.float64)
    eps = native(np.finfo(native).eps)
    config = self._config
    problem = self._problem
    count = control.world_count
    several = count > 1
    worlds = range(count)
    reference = None
    # Host copies of the running bests, for the trial records; the device keeps the ones it decides with.
    best_energy = best_merit = math.inf
    decisions.begin_step(self.newton_max_iterations, self._dtype(self.linear_tolerance))

    def fail(failures, phase):
        """Conclude every running world that has a failure; return whether a world still runs."""
        running = control.running
        for world, failure in enumerate(failures):
            if failure is not None and running[world]:
                control.conclude(world, failure[0], failure[1], phase)
        return any(control.running)

    def pending():
        """A failure a loop-facing entry recorded for the whole step is that of every running world."""
        failure = (control.status, control.message, control.phase)
        for world in worlds:
            control.conclude(world, *failure)

    def finish():
        if not several:
            return control.status if control.failed else control.worlds[0][0]
        # The worlds are published one by one from their conclusions; the status returned names the batch.
        return self._batch_status([conclusion[0] for conclusion in control.worlds])

    for iteration in range(self.newton_max_iterations + 1):
        failures = problem.refresh_worlds()
        if failures is None:
            # The refresh failed as a whole: one world, or no world of several has valid envelopes.
            pending()
            return finish()
        # A world whose contact envelopes are invalid has no candidates and concludes alone.
        if not fail(failures, "refresh"):
            return finish()
        if iteration == 0:
            # The step's first iterate is the inertial prediction x_n + h v_n. A world in which only the
            # shape-contact geometry check rejects it (codes 2 and 5, a finite evaluation and no other
            # failed check) restarts once from its step start x_n, whose geometry passed the step-start
            # checks, and is evaluated there. Any other failure, a failure at the restart point and a
            # failure after an earlier restart in the step end the world's step.
            energies, residual, failures = problem.evaluate_accepted_worlds(dt, control.running, first=True)
            running = control.running
            restart = [
                running[world]
                and failures[world] is not None
                and control.restarts[world] is None
                and problem.evaluation_failures[world] is not None
                and problem.contact_geometry_failure(problem.evaluation_failures[world], world)
                for world in worlds
            ]
            if any(restart):
                # A world that failed otherwise concludes with this evaluation, as it does without a restart
                # beside it; the evaluation repeated below is for the worlds that go on.
                control.note("inverted_tet", running, problem.inverted_tet)
                problem.note_contacts(running)
                fail([None if restart[world] else failures[world] for world in worlds], "evaluate")
                reasons = [failures[world][1] if restart[world] else None for world in worlds]
                self._restart_from_step_start("contact_geometry", reasons, restart)
                # Every world is refreshed and evaluated again; those that did not restart are where they
                # were, and their candidates and evaluation are the same.
                failures = problem.refresh_worlds()
                if failures is None:
                    pending()
                    return finish()
                if not fail(failures, "refresh"):
                    return finish()
                energies, residual, failures = problem.evaluate_accepted_worlds(dt, control.running)
            elif not several and failures[0] is not None:
                # One world: its failure, taken back for this decision, is the step's pending failure again.
                problem._fail(failures[0][0], failures[0][1], "evaluate")
        else:
            energies, residual, failures = problem.evaluate_accepted_worlds(dt, control.running)
        # What a failure is read from: the tet that inverted, and the contacts the world asked for.
        control.note("inverted_tet", control.running, problem.inverted_tet)
        problem.note_contacts(control.running)
        if not fail(failures, "evaluate"):
            return finish()
        # As alone, a world's counters and scalars are taken once the phase has succeeded for it.
        control.note("min_det_f", control.running, problem.min_det_f)
        if iteration == 0:
            # Relative tolerances follow the predictor's residual. The step-start
            # residual r(x_n) carries the inertia M v / h that the predictor
            # cancels, so a fast body would loosen its whole block's tolerance
            # and stop at the predictor with its load unresolved. A step that
            # restarted from x_n (the prediction was not evaluable) has only
            # r(x_n), as for every restart.
            reference = problem.freeze_reference(residual)
        scale, failures = problem.linearize_worlds(iteration)
        if not fail(failures, "assemble"):
            return finish()
        control.count("matrix_assembly_count", control.running)
        self._reference_residual = reference
        decisions.iteration.fill_(iteration)
        running = control.running
        decisions.set_mask("running", running)
        assessment = _measured(self, residual, reference, scale)
        if assessment is None:
            pending()
            return finish()
        e, merit = energies[0], assessment.merit
        best_energy, best_merit = min(best_energy, e), min(best_merit, merit)
        self._metrics["nonlinear_iterations"] = iteration
        if iteration == 0:
            problem.record_initial_merit()
        problem.record_residual(e, residual)
        # Worlds that have accepted no trial in this iteration; they take part in its linear solves.
        searching = [False] * count
        for world in worlds:
            if not running[world]:
                continue
            # One world reads the conclusion a wrapped assessment may have replaced.
            conclusion = assessment.conclusions[world] if several else assessment.conclusion
            if conclusion in (
                iteration_device.CONVERGED,
                iteration_device.STAGNATED,
                iteration_device.BUDGET_EXHAUSTED,
                iteration_device.NEED_DIRECTION,
            ):
                control.tally["nonlinear_iterations"][world] = iteration
                if several:
                    control.tally["convergence_ratio"][world] = problem.world_ratios[world]
            if conclusion == iteration_device.CONVERGED:
                control.conclude(world, self.Status.SUCCESS)
            elif conclusion == iteration_device.STAGNATED:
                control.conclude(
                    world,
                    self.Status.NONLINEAR_STAGNATION,
                    "Unrepresentable step with unresolved physical residual",
                    "iterate",
                )
            elif conclusion == iteration_device.BUDGET_EXHAUSTED:
                control.conclude(world, self.Status.NONLINEAR_MAX_ITERATIONS)
            elif conclusion != iteration_device.NEED_DIRECTION:
                control.conclude(world, self.Status.NONFINITE, "Nonfinite convergence summary", "assess")
            else:
                searching[world] = True
        if not any(searching):
            return finish()
        # The limits were written to the linear solve on the device; the host copy checks that
        # they are representable and names them in the records.
        limits = problem.searching_limits(assessment.limits, searching)
        pcg = problem.pcg_config(limits)
        for retry, regularization in enumerate(config.regularization_values):
            self._metrics["regularization_retries"] += int(retry > 0)
            self._metrics["lambda_value"] = regularization
            control.count("regularization_retries", searching, int(retry > 0))
            control.note("lambda_value", searching, float(regularization))
            # A regularization that cannot be set or factored is skipped, not a failure of the step. A
            # world whose blocks have no factor is left out of the solve; the others go on.
            if (
                self._linear_failure(self._linear.set_regularization(regularization, generation=self._generation))
                is not None
            ):
                continue
            # The factorization's outcome is not read back: the solve leaves out the worlds it failed and
            # reports every world's status with its result packet, which also keeps the record's counters.
            factored = self._linear_failure(
                self._linear.factor_actor_preconditioner(generation=self._generation, pivot_tolerance=0.0, read=False)
            )
            if factored is not None and not (several and self._linear._factor_valid):
                # One world, or no world of several, has factors; only a stale or invalid call gets here.
                continue
            problem.set_participation(searching)
            qualified = solve_direction(
                self,
                residual,
                scale,
                limits,
                pcg,
                iteration=iteration,
                retry=retry,
                regularization=regularization,
                device_limits=True,
            )
            directions = self._direction_worlds if several else (qualified,)
            # Worlds in the line search of this regularization.
            line = [searching[world] and bool(directions[world]) for world in worlds]
            if not any(line):
                continue
            for search in range(self.line_search_max_iterations):
                alpha = native(0.5**search)
                self._metrics["line_search_iterations"] += 1
                control.count("line_search_iterations", line)
                problem.candidate(alpha, dt)
                trial_energies, failures = problem.evaluate_trial_worlds(dt, line)
                # A contact overflow concludes its world; any other failure rejects its trial at this step.
                for world, failure in enumerate(failures):
                    if failure is not None and line[world] and failure[2]:
                        # The contacts of the trial that overflowed.
                        problem.note_contacts([other == world for other in worlds])
                        control.conclude(world, failure[0], failure[1], "evaluate")
                        line[world] = searching[world] = False
                if control.failed:
                    return finish()
                deciding = [line[world] and failures[world] is None for world in worlds]
                if not any(deciding):
                    if not any(line):
                        break
                    continue
                control.note("min_det_f", deciding, problem.min_det_f)
                decisions.set_mask("deciding", deciding)
                decision = decide_trial(self, residual, eps)
                trials = problem.trials if several else (decision,)
                accepted = []
                for world in worlds:
                    if not deciding[world] or not trials[world].inside:
                        continue
                    trial = trials[world]
                    invalid = {
                        iteration_device.TRIAL_NONFINITE: "Nonfinite variational trial",
                        iteration_device.TRIAL_INVALID: "Invalid variational acceptance parameters",
                    }.get(trial.status)
                    if invalid is not None:
                        if not several:
                            raise ValueError(invalid)
                        control.conclude(world, self.Status.NONFINITE, invalid, "iterate")
                        line[world] = searching[world] = False
                        continue
                    if not several:
                        te = trial_energies[0]
                        conservative = problem.conservative_energy()
                        self._variational["trials"].append(
                            {
                                "iteration": iteration,
                                "retry": retry,
                                "alpha": alpha,
                                "energy": te,
                                "merit": trial.merit,
                                "slope": trial.slope if conservative else None,
                                "Armijo": trial.armijo if conservative else None,
                                "acceptance_slope": trial.slope,
                                "energy_predicate": trial.armijo,
                                "energy_change": te - e,
                                "energy_noise": trial.energy_noise,
                                "residual_noise": trial.residual_noise,
                                "slope_noise": trial.slope_noise,
                                "ResNorm": trial.resnorm,
                                "accepted": trial.accepted,
                                "improved": trial.improved,
                                "best_energy": best_energy,
                                "best_merit": best_merit,
                            }
                        )
                    if trial.accepted:
                        accepted.append(world)
                        control.accepted[world] += 1
                        control.tally["accepted_alpha"][world] = float(alpha)
                        line[world] = searching[world] = False
                if accepted:
                    problem.record_step(trials[accepted[0]].moved)
                    problem.accept()
                    self._metrics["accepted_alpha"] = alpha
                if not any(line):
                    break
            if not any(searching):
                break
        for world in worlds:
            if searching[world]:
                control.conclude(
                    world,
                    self.Status.REGULARIZATION_EXHAUSTED,
                    "No direction/trial passed unchanged physical gates",
                    "iterate",
                )
        if not any(control.running):
            return finish()
    raise AssertionError("Unreachable")
