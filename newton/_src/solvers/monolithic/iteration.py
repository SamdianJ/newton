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
    """
    self = solver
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
    attempt.update(
        iterations=result.iterations,
        status=result.status.name,
        graph_rebuilt=result.graph_rebuilt,
        capture_seconds=result.capture_seconds,
    )
    # A failed solve is this direction's failure, not the step's: the caller tries the next regularization.
    failure = self._linear_failure(result.status)
    if failure is None and not result.output_valid:
        failure = (self.Status.NONFINITE, "Invalid PCG output")
    if failure is not None:
        attempt["failure_reason"] = failure[0].value
        return False
    self._project_gauges()
    direction = self._delta
    error = self._physical_linear_error(None, direction, residual, scale, device_result=True)
    norms = self._problem.posterior_norms(error)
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
    """
    try:
        return _iterate(solver, dt)
    finally:
        # Outside the loop ``accept`` takes the trial for every world.
        solver._problem.accept_mask.fill_(1)


def _iterate(solver, dt):
    self = solver
    control, decisions = self._control, self._decisions

    def concluded(status, message, phase="iterate"):
        control.fail(status, message, phase)
        return status

    native = getattr(self, "_numpy_dtype", np.float64)
    eps = native(np.finfo(native).eps)
    config = self._config
    problem = self._problem
    reference = None
    # Host copies of the running bests, for the trial records; the device keeps the ones it decides with.
    best_energy = best_merit = math.inf
    decisions.begin_step(self.newton_max_iterations, self._dtype(self.linear_tolerance))
    for iteration in range(self.newton_max_iterations + 1):
        if not problem.refresh():
            return control.status
        evaluated = problem.evaluate_accepted(dt)
        if evaluated is None:
            return control.status
        e, residual, _ = evaluated
        if iteration == 0:
            # Relative tolerances follow the predictor's residual. The step-start
            # residual r(x_n) carries the inertia M v / h that the predictor
            # cancels, so a fast body would loosen its whole block's tolerance
            # and stop at the predictor with its load unresolved.
            reference = problem.freeze_reference(residual)
        scale = problem.linearize(iteration)
        if scale is None:
            return control.status
        self._reference_residual = reference
        decisions.iteration.fill_(iteration)
        assessment = _measured(self, residual, reference, scale)
        if assessment is None:
            return control.status
        merit = assessment.merit
        best_energy, best_merit = min(best_energy, e), min(best_merit, merit)
        self._metrics["nonlinear_iterations"] = iteration
        if iteration == 0:
            problem.record_initial_merit()
        problem.record_residual(e, residual)
        conclusion = assessment.conclusion
        if conclusion == iteration_device.CONVERGED:
            return self.Status.SUCCESS
        if conclusion == iteration_device.STAGNATED:
            return concluded(self.Status.NONLINEAR_STAGNATION, "Unrepresentable step with unresolved physical residual")
        if conclusion == iteration_device.BUDGET_EXHAUSTED:
            return self.Status.NONLINEAR_MAX_ITERATIONS
        if conclusion != iteration_device.NEED_DIRECTION:
            return concluded(self.Status.NONFINITE, "Nonfinite convergence summary", "assess")
        # The limits were written to the linear solve on the device; the host copy checks that
        # they are representable and names them in the records.
        limits = assessment.limits
        pcg = problem.pcg_config(limits)
        accepted = False
        for retry, regularization in enumerate(config.regularization_values):
            self._metrics["regularization_retries"] += int(retry > 0)
            self._metrics["lambda_value"] = regularization
            # A regularization that cannot be set or factored is skipped, not a failure of the step.
            if (
                self._linear_failure(self._linear.set_regularization(regularization, generation=self._generation))
                is not None
                or self._linear_failure(
                    self._linear.factor_actor_preconditioner(generation=self._generation, pivot_tolerance=0.0)
                )
                is not None
            ):
                continue
            if not solve_direction(
                self,
                residual,
                scale,
                limits,
                pcg,
                iteration=iteration,
                retry=retry,
                regularization=regularization,
                device_limits=True,
            ):
                continue
            for search in range(self.line_search_max_iterations):
                alpha = native(0.5**search)
                self._metrics["line_search_iterations"] += 1
                problem.candidate(alpha, dt)
                trial = problem.evaluate_trial(dt)
                if control.failed:
                    return control.status
                if trial is None:
                    continue
                te, _, _ = trial
                decision = decide_trial(self, residual, eps)
                if not decision.inside:
                    continue
                if decision.status == iteration_device.TRIAL_NONFINITE:
                    raise ValueError("Nonfinite variational trial")
                if decision.status == iteration_device.TRIAL_INVALID:
                    raise ValueError("Invalid variational acceptance parameters")
                conservative = problem.conservative_energy()
                self._variational["trials"].append(
                    {
                        "iteration": iteration,
                        "retry": retry,
                        "alpha": alpha,
                        "energy": te,
                        "merit": decision.merit,
                        "slope": decision.slope if conservative else None,
                        "Armijo": decision.armijo if conservative else None,
                        "acceptance_slope": decision.slope,
                        "energy_predicate": decision.armijo,
                        "energy_change": te - e,
                        "energy_noise": decision.energy_noise,
                        "residual_noise": decision.residual_noise,
                        "slope_noise": decision.slope_noise,
                        "ResNorm": decision.resnorm,
                        "accepted": decision.accepted,
                        "improved": decision.improved,
                        "best_energy": best_energy,
                        "best_merit": best_merit,
                    }
                )
                if decision.accepted:
                    problem.record_step(decision.moved)
                    problem.accept()
                    self._metrics["accepted_alpha"] = alpha
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            return concluded(self.Status.REGULARIZATION_EXHAUSTED, "No direction/trial passed unchanged physical gates")
    raise AssertionError("Unreachable")
