# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Newton, regularization and line-search policy for one bound nonlinear problem."""

import math

import numpy as np

from .linear_types import MonolithicPcgWarmStart
from .pcg_common import linear_rounding, linear_rounding_floor
from .solver_types import Status, _StepFailure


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


#: An energy step along a direction (P8S-H4): the energy change of the two smallest-alpha trials of a failed line
#: search is above ``STEP_NOISE`` times its rounding allowance, of one sign, and at least ``STEP_PLATEAU`` of the
#: larger trial's (it does not shrink with alpha). The hard-step audit's ``energy_step`` criterion.
STEP_NOISE, STEP_PLATEAU = 10.0, 0.9


def energy_step(trials):
    """Whether a failed line search met an energy step, from its trial records (``alpha``, ``energy_change``,
    ``energy_noise``): a step up, or a step down the acceptance still refused."""
    located = sorted((t for t in trials if t.get("alpha") is not None), key=lambda t: -t["alpha"])
    if len(located) < 2:
        return False
    last, previous = located[-1], located[-2]

    def above(trial):
        change, noise = trial.get("energy_change"), trial.get("energy_noise")
        return change is not None and noise is not None and abs(float(change)) > STEP_NOISE * float(noise)

    if not (above(last) and above(previous)):
        return False
    # In FP64 whatever the solver precision, as the audit judges its records.
    a, b = float(last["energy_change"]), float(previous["energy_change"])
    return (a > 0) == (b > 0) and abs(a) >= STEP_PLATEAU * abs(b)


def blocks(solver):
    return solver._problem.blocks


def _constraint_note(solver, iteration):
    """The last hard-constraint failure of a direction of ``iteration``, for a stop's message."""
    reasons = [
        a["failure_reason"]
        for a in solver._variational.get("linear_direction_attempts", [])
        if a["iteration"] == iteration and str(a["failure_reason"]).startswith("constraint_")
    ]
    return f"; last hard-constraint direction failure: {reasons[-1]}" if reasons else ""


_CURVATURE_FAILURES = frozenset(
    {
        Status.LINEAR_NON_POSITIVE_CURVATURE.value,
        Status.PRECONDITIONER_FACTORIZATION_FAILED.value,
        Status.LINEAR_PRECONDITIONER_NOT_SPD.value,
    }
)
"""Linear failures of a search direction that the projected contact tangent can resolve."""


_CURVATURE_STATUSES = (
    "NON_POSITIVE_CURVATURE",
    "NEAR_ZERO_CURVATURE",
    "NON_POSITIVE_PIVOT",
    "NON_POSITIVE_PRECONDITIONED",
)


def _curvature_failure(reason):
    """Whether a linear failure of a search direction shows non-positive curvature of the tangent: a main PCG or
    factor failure, or a constraint column PCG reporting one of the linear statuses ``_require_linear`` maps to
    curvature."""
    return reason in _CURVATURE_FAILURES or (
        isinstance(reason, str) and any(status in reason for status in _CURVATURE_STATUSES)
    )


_EARLY_REGULARIZATION = 1e-2
"""The one regularization that a round of exact tets tries after negative curvature, before it searches with the projected
tangent (``problem.projects_early``). Smaller ones rarely make the tangent definite; larger ones shorten the direction so
much that the projected tangent gains more."""


def _needs_projected_search(accepted, projected, directed, failures):
    """Whether a Newton round's ladder that ended with ``failures`` may search again with the projected tangent:
    a signed round whose ladder found no direction (so evaluated no trial: the contact records are still the
    iterate's) and met non-positive curvature. The caller also requires that the projection changes the tangent. A
    round that found a direction keeps its outcome."""
    return not accepted and not projected and not directed and any(_curvature_failure(reason) for reason in failures)


def _search_projected(solver, iteration, residual, reference):
    """Assemble, scale and assess this round with the projected contact tangent (negative local contact curvature
    removed). It passes the same assembly and scaling checks as the signed tangent; a round whose projected
    assembly fails too is recorded in ``projected_search_failed``."""
    try:
        with solver._checks.batch():
            scale = solver._problem.linearize(iteration, search=True, project_contact=True)
            solver._reference_residual = reference
            assessment = measure(solver, residual, reference, scale)
    except _StepFailure:
        solver._variational["projected_search_failed"] = iteration
        raise
    solver._variational.setdefault("projected_search", []).append(iteration)
    return scale, assessment


def measure(solver, residual, reference, scale):
    return solver._problem.assess(residual, reference)


def solve_direction(solver, residual, scale, limits, pcg, *, iteration, retry, regularization):
    """Solve once, then qualify the direction by its true residual in the solver precision."""
    self = solver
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
    try:
        result = self._linear.solve_pcg(
            self._rhs,
            self._y,
            generation=self._generation,
            warm_start=(MonolithicPcgWarmStart[self._options.pcg_initial_guess.upper()]),
            config=pcg,
            delta=self._delta,
        )
        self._metrics["linear_iterations"] += result.iterations
        self._metrics["linear_scheduled_slots"] += result.scheduled_slots
        self._metrics["preconditioner_applications"] += result.preconditioner_applications
        attempt.update(
            iterations=result.iterations,
            preconditioner_applications=result.preconditioner_applications,
            status=result.status.name,
            graph_rebuilt=result.graph_rebuilt,
            capture_seconds=result.capture_seconds,
        )
        self._require_linear(result.status)
        if not result.output_valid:
            raise _StepFailure(self.Status.NONFINITE, "Invalid PCG output")
        self._project_gauges()
    except _StepFailure as error:
        attempt["failure_reason"] = error.status.value
        return False
    direction = self._delta
    error = self._physical_linear_error(None, direction, residual, scale, device_result=True)
    norms = self._problem.posterior_norms(error)
    # The stored direction resolves its residual only to the rounding of
    # |A| |y|; in FP32 an ill-conditioned limit can lie below it.
    rounding = linear_rounding(native)
    system = norms[0][1] if self._linear.long_rows.count else 0.0
    postchecks = {}
    for index, (name, _) in enumerate(blocks(self)):
        error_norm, rhs_norm, magnitude, original, term, internal = norms[index]
        floor = native(linear_rounding_floor(rounding, magnitude, rhs_norm, system))
        postchecks[name] = {
            "residual": error_norm,
            "limit": max(limits[name], floor),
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
    if any(not np.isfinite(row["residual"]) for row in postchecks.values()):
        attempt["failure_reason"] = "nonfinite_posterior"
        return False
    if all(row["residual"] <= row["limit"] for row in postchecks.values()):
        connections = getattr(self, "_connections", None)
        if connections is not None:
            if connections.constrain(self, scale, pcg, residual, limits):
                return True
            attempt["failure_reason"] = connections.failure
            return False
        return True
    # A direction whose true residual misses a limit is a linear failure; the
    # caller retries with the next regularization rather than correcting it.
    attempt["failure_reason"] = "direction_posterior"
    return False


def evaluate_first(solver, dt):
    """Refresh and evaluate the step's first iterate, the inertial prediction x_n + h v_n.

    When only the shape-contact geometry check rejects the prediction (codes 2
    and 5, a finite evaluation and no other failed check), restart once from
    the step start x_n, whose geometry passed the step-start checks, and
    evaluate there. Any other failure, a failure at the restart point and a
    failure after an earlier restart in the step end the step.
    """
    problem = solver._problem
    try:
        problem.refresh()
        return problem.evaluate_accepted(dt)
    except _StepFailure as error:
        if solver._metrics["predictor_fallbacks"] or not problem.contact_geometry_failure(error):
            raise
        solver._restart_from_step_start("contact_geometry", str(error))
    problem.refresh()
    return problem.evaluate_accepted(dt)


def iterate(solver, dt):
    """Keep one direction, one line search, and every row's physical tolerance per iterate."""
    self = solver
    native = getattr(self, "_numpy_dtype", np.float64)
    eps = native(np.finfo(native).eps)
    tiny = native(1e-30)
    config = self._config
    problem = self._problem
    reference = None
    small = False
    best_energy = best_merit = math.inf
    for iteration in range(self.newton_max_iterations + 1):
        if iteration == 0:
            e, residual, absolute = evaluate_first(self, dt)
            # Relative tolerances follow the predictor's residual. The step-start
            # residual r(x_n) carries the inertia M v / h that the predictor
            # cancels, so a fast body would loosen its whole block's tolerance
            # and stop at the predictor with its load unresolved. A step that
            # restarted from x_n (the prediction was not evaluable) has only
            # r(x_n), as for every restart.
            reference = problem.freeze_reference(residual)
        else:
            problem.refresh()
            e, residual, absolute = problem.evaluate_accepted(dt, check_physical_bound=True)
        if iteration and problem.meets_physical_bound and problem.side_conditions():
            # The predictor reference is frozen for the step. The final validation assembles this evaluation and
            # checks every physical row and finite tangent (see ``_validate_final``).
            # Row bounds do not see hard-constraint feasibility, which assess also requires.
            self._metrics["nonlinear_iterations"] = iteration
            self._converged_energy, self._converged_token = e, self._iterate_token()
            self._converged_assessed = False
            return self.Status.SUCCESS
        # The assembly's value checks are read with the assessment (one read).
        projected = problem.search_projects_contact
        try:
            with self._checks.batch():
                scale = problem.linearize(iteration, search=True)
                self._reference_residual = reference
                assessment = measure(self, residual, reference, scale)
        except _StepFailure as failure:
            # A load on a curved target makes the signed contact tangent's curvature finite and negative; deep in a
            # contact, or just outside an unsmoothed box edge where the curvature is the inverse distance to the edge,
            # it can outweigh the inertia on a diagonal. This round's direction then uses the projected
            # contact tangent (negative local curvature removed), which must pass the same assembly and scaling
            # checks: a missing, nonfinite or non-positive inertia row fails both. Forces, trials and the final
            # validation keep the signed law, so a contact sign error that persists to the published iterate still
            # fails there; one present only at searched iterates is searched past like curvature. (Cloth and cable
            # rows use a fixed coordinate scaling that does not inspect the assembled diagonal.)
            if projected or str(failure) != "INVALID_DIAGONAL":
                raise
            projected = True
            # The signed assembly ran; its count was dropped with its failed checks.
            self._metrics["matrix_assembly_count"] += 1
            scale, assessment = _search_projected(self, iteration, residual, reference)
        merit = assessment.merit
        best_merit_before = best_merit
        best_energy, best_merit = min(best_energy, e), min(best_merit, merit)
        self._metrics["nonlinear_iterations"] = iteration
        if iteration == 0:
            problem.record_initial_merit()
        problem.record_residual(e, residual)
        if assessment.converged:
            # This round evaluated, assembled and assessed the iterate being published; the final validation
            # reuses that instead of repeating it on the unchanged iterate (see ``_iterate_token``). A round
            # assembled with the projected search tangent is not the signed tangent the publication checks: the
            # final validation assembles and assesses again.
            if not projected:
                self._converged_energy, self._converged_token = e, self._iterate_token()
                self._converged_assessed = True
            return self.Status.SUCCESS
        if small:
            raise _StepFailure(
                self.Status.NONLINEAR_STAGNATION, "Unrepresentable step with unresolved physical residual"
            )
        if iteration == self.newton_max_iterations:
            return self.Status.NONLINEAR_MAX_ITERATIONS
        accepted = False
        while True:
            caps = assessment.caps
            # Inexact Newton with one global forcing term: each direction reduces the
            # whole scaled residual by the linear tolerance, or already lies within
            # half of every row tolerance. A per-block forcing term would ask FP32 PCG
            # for absolute accuracy that coupling to larger blocks cannot provide.
            rhs_norm = self._rhs_norms_host[0]
            forcing = native(self.linear_tolerance) * rhs_norm
            limits = {name: max(caps[name], forcing) for name, _ in blocks(self)}
            pcg = problem.pcg_config(limits)
            failures, directed, tangent = [], False, "projected" if projected else "signed"
            for retry, regularization in enumerate(config.regularization_values):
                if problem.projects_early and _needs_projected_search(accepted, projected, directed, failures):
                    if regularization < _EARLY_REGULARIZATION:
                        continue
                    if regularization > _EARLY_REGULARIZATION:
                        break
                self._metrics["regularization_retries"] += int(retry > 0)
                self._metrics["lambda_value"] = regularization
                try:
                    self._require_linear(self._linear.set_regularization(regularization, generation=self._generation))
                    setups, failed = self._linear.factor_setup_count, self._linear.factor_failure_count
                    status = self._linear.factor_actor_preconditioner(generation=self._generation, pivot_tolerance=0.0)
                    # The workspace counts per assembly; the step's Stats total its factor attempts.
                    self._metrics["factor_setup_count"] += self._linear.factor_setup_count - setups
                    self._metrics["factor_failure_count"] += self._linear.factor_failure_count - failed
                    self._require_linear(status)
                except _StepFailure as failure:
                    failures.append(failure.status.value)
                    continue
                recorded = len(self._variational.setdefault("linear_direction_attempts", []))
                checked = len(self._variational.setdefault("linear_postchecks", []))
                solved = solve_direction(
                    self, residual, scale, limits, pcg, iteration=iteration, retry=retry, regularization=regularization
                )
                attempts = self._variational["linear_direction_attempts"][recorded:]
                for attempt in attempts:
                    attempt["tangent"] = tangent
                for postcheck in self._variational["linear_postchecks"][checked:]:
                    postcheck["tangent"] = tangent
                if not solved:
                    failures.append(attempts[-1].get("failure_reason") if attempts else None)
                    continue
                directed = True
                searched = len(self._variational["trials"])
                for search in range(self.line_search_max_iterations):
                    alpha = native(0.5**search)
                    self._metrics["line_search_iterations"] += 1
                    problem.candidate(alpha, dt)
                    trial = problem.evaluate_trial(dt)
                    if trial is None:
                        continue
                    # Domain, merit, step statistics and representability of the trial, read together (None: it left
                    # a domain).
                    metrics = problem.trial_metrics(residual, eps)
                    if metrics is None:
                        continue
                    te, _, ta = trial
                    trial_value, slope_dot, weighted, moved, trial_small = metrics
                    slope = slope_dot / alpha
                    # Rounding allowances in the selected precision for energy, merit and slope.
                    allowance = native(128) * eps
                    en = allowance * max(tiny, absolute, ta)
                    rn = allowance * max(tiny, merit, trial_value)
                    sn = allowance * max(tiny, weighted)
                    passes, a, r, improved = acceptance(
                        e,
                        te,
                        slope,
                        alpha,
                        merit,
                        trial_value,
                        energy_noise=en,
                        residual_noise=rn,
                        slope_noise=sn,
                        best_energy=best_energy,
                        best_merit=best_merit,
                        dtype=native,
                    )
                    connections = getattr(self, "_connections", None)
                    if connections is not None and connections.feasibility(self._trial) > 1:
                        passes = r and passes
                    conservative = problem.conservative_energy()
                    self._variational["trials"].append(
                        {
                            "iteration": iteration,
                            "retry": retry,
                            "alpha": alpha,
                            "energy": te,
                            "merit": trial_value,
                            "slope": slope if conservative else None,
                            "Armijo": a if conservative else None,
                            "acceptance_slope": slope,
                            "energy_predicate": a,
                            "energy_change": te - e,
                            "energy_noise": en,
                            "residual_noise": rn,
                            "slope_noise": sn,
                            "ResNorm": r,
                            "accepted": passes,
                            "improved": improved,
                            "best_energy": best_energy,
                            "best_merit": best_merit,
                            "tangent": tangent,
                        }
                    )
                    if passes:
                        problem.record_step(moved)
                        # No coordinate changed by more than its rounding: further iterations cannot move.
                        small = trial_small
                        if connections is not None and np.any(connections.dlambda):
                            small = False
                        problem.accept()
                        self._metrics["accepted_alpha"] = alpha
                        accepted = True
                        break
                if accepted:
                    break
                # An energy step along the direction (P8S-H4): a larger regularization turns and shortens the direction
                # toward the gradient, and on the Sharpa windows the trials it then accepted after an earlier accepted
                # trial were tiny steps that never led the step to converge (P10b PR-10 audits). Once the step has
                # accepted a trial (any iteration after the first), end it where the policy publishes the stop; under
                # ``strict`` the stop would roll the step back, so the ladder is still climbed.
                if (
                    iteration
                    and self._policy_publishes(self.Status.REGULARIZATION_EXHAUSTED)
                    and energy_step(self._variational["trials"][searched:])
                ):
                    raise _StepFailure(
                        self.Status.REGULARIZATION_EXHAUSTED,
                        f"No trial passed at an energy step along the direction (regularization {regularization}); "
                        "larger regularizations not tried" + _constraint_note(self, iteration),
                    )
            # A signed tangent that is indefinite with a positive diagonal (finite negative contact curvature
            # spread over several coordinates) passes the scaling, but the regularizations of the ladder meet
            # non-positive curvature or pivots and the step would publish no update. A round whose ladder found no
            # direction after such a failure, and whose contact records carry negative curvature for the projection
            # to remove, searches again with the projected contact tangent, as for a non-positive diagonal; any other
            # round is final.
            if (
                not _needs_projected_search(accepted, projected, directed, failures)
                or not problem.projection_changes_tangent()
            ):
                break
            projected = True
            scale, assessment = _search_projected(self, iteration, residual, reference)
            # The trials of the projected ladder are judged on its scale: so is the iterate they are compared with.
            merit = assessment.merit
            best_merit = min(best_merit_before, merit)
        if not accepted:
            message = "No direction/trial passed unchanged physical gates" + _constraint_note(self, iteration)
            raise _StepFailure(self.Status.REGULARIZATION_EXHAUSTED, message)
    raise AssertionError("Unreachable")
