# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the nonlinear decisions taken on the device against their host references, per world."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import iteration
from newton._src.solvers.monolithic import iteration_device as device_layer
from newton._src.solvers.monolithic.iteration import acceptance
from newton._src.solvers.monolithic.pcg_common import LINEAR_ROUNDING_CAP, linear_rounding
from newton._src.solvers.monolithic.problem import Assessment
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

WORLDS = 3
PRECISIONS = ((wp.float64, np.float64), (wp.float32, np.float32))
COLUMN = {name: index for index, name in enumerate(device_layer.TRIAL_COLUMNS)}
# Layout of the kernel-level fixtures: seven row groups and five convergence groups in three worlds,
# not in world order, so that a value taken from another world's group is seen.
GROUP_WORLD = np.array([1, 0, 2, 0, 1, 2, 0], dtype=np.int32)
AGGREGATE = np.array([3, 4, 2], dtype=np.int32)
CRITERION_WORLD = np.array([2, 0, 1, 0, 2], dtype=np.int32)


def _step(value, count):
    """Move ``value`` by ``count`` units in the last place (toward minus infinity when negative)."""
    native = type(value)
    for _ in range(abs(count)):
        value = np.nextafter(value, native(np.inf if count > 0 else -np.inf))
    return value


def _array(values, dtype, device):
    return wp.array(np.asarray(values), dtype=dtype, device=device)


def _same(a, b):
    """Bitwise equality of two scalars, with any two NaNs equal: the payload of a NaN is the device's."""
    return a.tobytes() == b.tobytes() or bool(np.isnan(a) and np.isnan(b))


def _column(cases, name, dtype, device):
    """One value per world from a batch of cases."""
    return _array([case[name] for case in cases], dtype, device)


# ---------------------------------------------------------------- trial decision


def _trial_cases(native):
    """Trials around every threshold of the acceptance, labelled by the predicate they bracket."""
    eps = native(np.finfo(native).eps)
    allowance = native(128) * eps
    big = native(37 * 16.0)  # trial merit 4: the residual-norm predicate fails against merit 3
    base = {
        "label": "plain",
        "e": native(1.0),
        "absolute": native(2.0),
        "merit": native(3.0),
        "best_e": native(1.0),
        "best_m": native(3.0),
        "te": native(0.5),
        "ta": native(1.5),
        "square": native(37 * 4.0),  # trial merit 2
        "rows": 37,
        "slope_dot": native(-0.25),
        "weighted": native(0.75),
        "alpha": native(0.5),
        "outside": 0,
        "moved": 3,
    }
    cases = []

    def add(label="plain", **changes):
        cases.append({**base, "label": label, **changes})

    add()
    add(te=native(2.0), square=big)
    slope = base["slope_dot"] / base["alpha"]
    en = allowance * max(base["absolute"], base["ta"])
    threshold = base["e"] + native(1.0e-4) * base["alpha"] * slope + en
    sn = allowance * base["weighted"]
    trial_merit = native(2.0)
    for count in range(-2, 3):
        # Sufficient decrease: trial energy within two units in the last place of its threshold.
        add("armijo", te=_step(threshold, count), square=big)
        # Slope against its rounding allowance (alpha is a power of two, so the division is exact).
        add("slope", slope_dot=_step(-sn, count) * base["alpha"], square=big)
        # Trial energy against the best energy so far.
        add("best-energy", best_e=native(0.4), te=_step(native(0.4) + en, count), square=big)
        # Trial merit against the current merit plus its allowance; the energy predicate fails (te = 5).
        add("resnorm", merit=_step(trial_merit - allowance * trial_merit, count), best_m=native(10), te=native(5))
        # Trial merit against the best merit so far.
        add("best-merit", best_m=_step(trial_merit - allowance * native(3.0), count), te=native(5))
        # Strict improvement of the merit.
        add("improved", merit=_step(trial_merit / (native(1) - allowance), count), best_m=native(10), te=native(5))
    add("outside", outside=1)
    add("nonfinite", te=native(np.nan))
    add("nonfinite", square=native(np.inf))
    add("nonfinite", alpha=native(0.0))
    add("invalid", alpha=native(2.0))
    add("invalid", alpha=native(-0.5))
    add("invalid", ta=native(np.inf))
    add("small", moved=0)
    add("small", moved=0, te=native(2.0), square=big)
    add(rows=0, square=native(4.0))
    rng = np.random.default_rng(5)
    for _ in range(60):
        add(
            "random",
            e=native(rng.normal()),
            absolute=native(abs(rng.normal()) + 1),
            merit=native(10.0 ** rng.uniform(-3, 3)),
            best_e=native(rng.normal()),
            best_m=native(10.0 ** rng.uniform(-3, 3)),
            te=native(rng.normal()),
            ta=native(abs(rng.normal()) + 1),
            square=native(37 * 10.0 ** rng.uniform(-6, 6)),
            slope_dot=native(rng.normal() * 10.0 ** rng.uniform(-8, 0)),
            weighted=native(10.0 ** rng.uniform(-8, 0)),
            alpha=native(0.5 ** rng.integers(0, 8)),
            moved=int(rng.integers(0, 2)),
        )
    return cases


def _host_trial(case, native):
    """The decision as the host loop took it: its allowances, then ``iteration.acceptance``."""
    eps, tiny = native(np.finfo(native).eps), native(1e-30)
    with np.errstate(all="ignore"):
        merit = native(np.sqrt(case["square"] / native(max(1, case["rows"]))))
        slope = case["slope_dot"] / case["alpha"]
        allowance = native(128) * eps
        en = allowance * max(tiny, case["absolute"], case["ta"])
        rn = allowance * max(tiny, case["merit"], merit)
        sn = allowance * max(tiny, case["weighted"])
    values = {"merit": merit, "slope": slope, "energy_noise": en, "residual_noise": rn, "slope_noise": sn}
    if case["outside"]:
        return device_layer.TRIAL_OUTSIDE, values, None
    try:
        passes, a, r, improved = acceptance(
            case["e"],
            case["te"],
            slope,
            case["alpha"],
            case["merit"],
            merit,
            energy_noise=en,
            residual_noise=rn,
            slope_noise=sn,
            best_energy=case["best_e"],
            best_merit=case["best_m"],
            dtype=native,
        )
    except ValueError as error:
        status = device_layer.TRIAL_NONFINITE if "Nonfinite" in str(error) else device_layer.TRIAL_INVALID
        return status, values, None
    status = device_layer.TRIAL_ACCEPTED if passes else device_layer.TRIAL_REJECTED
    return status, values, (a, r, improved)


def test_trial_decision(test, device):
    """The device decides every trial as ``iteration.acceptance`` does, bit for bit, each world on its own data."""
    for dtype, native in PRECISIONS:
        cases = _trial_cases(native)
        cases += cases[: (-len(cases)) % WORLDS]
        # Rotate, so that every case is decided in each of the three worlds.
        seen = {}
        for shift in range(WORLDS):
            order = cases[shift:] + cases[:shift]
            for start in range(0, len(order), WORLDS):
                batch = order[start : start + WORLDS]
                groups = len(GROUP_WORLD)
                sums = np.full((groups, 5), 123.0, dtype=native)
                evaluation = np.full((WORLDS, 4), 55.0)
                for world, case in enumerate(batch):
                    sums[AGGREGATE[world], 0] = case["slope_dot"]
                    sums[AGGREGATE[world], 1] = case["weighted"]
                    evaluation[world, :2] = case["te"], case["ta"]
                small = wp.full(WORLDS, 7, dtype=int, device=device)
                accept = wp.full(WORLDS, 7, dtype=int, device=device)
                packet = wp.zeros((groups + WORLDS, len(COLUMN)), dtype=wp.float64, device=device)
                eps = np.finfo(native).eps

                def decide(
                    deciding, small, accept, packet, batch=batch, sums=sums, evaluation=evaluation, eps=eps, dtype=dtype
                ):
                    wp.launch(
                        device_layer._decide_trial,
                        WORLDS,
                        [
                            _array(evaluation, wp.float64, device),
                            _array(sums, dtype, device),
                            _column(batch, "square", dtype, device),
                            _array(AGGREGATE, int, device),
                            _column(batch, "rows", int, device),
                            _column(batch, "alpha", dtype, device),
                            _column(batch, "outside", int, device),
                            _column(batch, "moved", int, device),
                            _column(batch, "e", dtype, device),
                            _column(batch, "absolute", dtype, device),
                            _column(batch, "merit", dtype, device),
                            _column(batch, "best_e", dtype, device),
                            _column(batch, "best_m", dtype, device),
                            dtype(eps),
                            dtype(1e-30),
                            dtype(1.0e-4),
                            small,
                            deciding,
                            accept,
                            packet,
                        ],
                        device=device,
                    )

                decide(wp.ones(WORLDS, dtype=int, device=device), small, accept, packet)
                rows = packet.numpy()[groups:]
                np.testing.assert_array_equal(packet.numpy()[:groups], 0)
                for world, case in enumerate(batch):
                    status, values, predicates = _host_trial(case, native)
                    row = rows[world]
                    with test.subTest(dtype=native.__name__, label=case["label"], world=world, shift=shift):
                        test.assertEqual(int(row[COLUMN["status"]]), status)
                        test.assertEqual(int(row[COLUMN["outside"]]), case["outside"])
                        accepted = status == device_layer.TRIAL_ACCEPTED
                        test.assertEqual(int(accept.numpy()[world]), int(accepted))
                        # Stagnation is noted on acceptance only: no row moved by more than its rounding.
                        test.assertEqual(int(small.numpy()[world]), int(case["moved"] == 0) if accepted else 7)
                        for name, value in values.items():
                            test.assertTrue(_same(native(row[COLUMN[name]]), native(value)), name)
                        if predicates is not None:
                            got = tuple(bool(row[COLUMN[name]]) for name in ("armijo", "resnorm", "improved"))
                            test.assertEqual(got, predicates)
                            seen.setdefault(case["label"], set()).add(predicates)
                # A world that is not deciding accepts nothing and keeps its row and its stagnation flag; the
                # other worlds decide as they do with every world deciding.
                left = (shift + start // WORLDS) % WORLDS
                mask = np.ones(WORLDS, dtype=np.int32)
                mask[left] = 0
                small_masked = wp.full(WORLDS, 7, dtype=int, device=device)
                accept_masked = wp.full(WORLDS, 7, dtype=int, device=device)
                packet_masked = wp.full(packet.shape, -3.0, dtype=wp.float64, device=device)
                decide(_array(mask, int, device), small_masked, accept_masked, packet_masked)
                with test.subTest(dtype=native.__name__, shift=shift, start=start, check="not deciding"):
                    test.assertEqual(int(accept_masked.numpy()[left]), 0)
                    test.assertEqual(int(small_masked.numpy()[left]), 7)
                    np.testing.assert_array_equal(packet_masked.numpy()[groups + left], -3.0)
                    others = np.flatnonzero(mask)
                    test.assertEqual(accept_masked.numpy()[others].tolist(), accept.numpy()[others].tolist())
                    test.assertEqual(small_masked.numpy()[others].tolist(), small.numpy()[others].tolist())
                    test.assertEqual(
                        packet_masked.numpy()[groups + others].tobytes(), packet.numpy()[groups + others].tobytes()
                    )
        # The table brackets every threshold: both outcomes of the predicate occur around it.
        with test.subTest(dtype=native.__name__, check="thresholds bracketed"):
            for label, index in (
                ("armijo", 0),
                ("slope", 0),
                ("best-energy", 0),
                ("resnorm", 1),
                ("best-merit", 1),
                ("improved", 2),
            ):
                test.assertEqual({p[index] for p in seen[label]}, {True, False}, label)


# ---------------------------------------------------------------- assessment decision


def _host_assessment(case, native):
    with np.errstate(all="ignore"):
        merit = native(np.sqrt(case["square"] / native(max(1, case["rows"]))))
        forcing = native(case["tolerance"]) * native(np.sqrt(case["rhs_square"]))
        limits = [max(native(0.5) * minimum, forcing) for minimum in case["minima"]]
    worst = case["worst"]
    bad = not np.isfinite(case["square"]) or not all(np.isfinite(worst))
    ratio = max([native(0), *worst])
    if bad:
        conclusion = device_layer.NONFINITE
    elif ratio <= 1:
        conclusion = device_layer.CONVERGED
    elif case["small"]:
        conclusion = device_layer.STAGNATED
    elif case["iteration"] >= case["newton_max"]:
        conclusion = device_layer.BUDGET_EXHAUSTED
    else:
        conclusion = device_layer.NEED_DIRECTION
    return {
        "merit": merit,
        "limits": limits,
        "best_e": min(case["best_e"], case["e"]),
        "best_m": min(case["best_m"], merit),
        "conclusion": conclusion,
    }


def test_assessment_decision(test, device):
    """The device concludes an iterate and sets its linear limits as the host loop did, per world."""
    for dtype, native in PRECISIONS:
        one = native(1.0)
        # (worst ratios of the world's convergence groups, small, at the iteration limit)
        conclusions = (
            ([one, native(0.25)], 1, True),  # converged at exactly one, although stagnant and out of budget
            ([_step(one, 1), native(0.5)], 1, True),  # stagnated before the budget
            ([native(3.0), native(0.5)], 0, True),  # budget
            ([native(3.0), native(0.5)], 0, False),  # needs a direction
            ([native(np.inf), native(0.5)], 0, False),  # nonfinite ratio
            ([native(0.5), native(0.25)], 0, False),  # nonfinite merit, see below
        )
        rng = np.random.default_rng(9)
        seen = set()
        # One iteration counter serves a launch, so the cases at the limit and those below it form
        # separate batches; within a batch every case takes each world in turn.
        for shift in range(WORLDS):
            for triple, iteration_now in (((0, 1, 2), 6), ((3, 4, 5), 4)):
                newton_max = 6
                picks = [triple[(world + shift) % WORLDS] for world in range(WORLDS)]
                groups, criteria = len(GROUP_WORLD), len(CRITERION_WORLD)
                sums = np.zeros((groups, 5), dtype=native)
                sums[:, 0] = 10.0 ** rng.uniform(-6, 2, groups)
                sums[:, 4] = 10.0 ** rng.uniform(-8, -2, groups)
                # One group whose forcing term exceeds half its smallest row tolerance, and one below.
                sums[AGGREGATE[0], 0], sums[1, 4] = native(1e4), native(1e-9)
                worst = np.zeros(criteria, dtype=native)
                cases = []
                for world, pick in enumerate(picks):
                    ratios, small, _ = conclusions[pick]
                    mine = np.flatnonzero(CRITERION_WORLD == world)
                    # The first ratio decides the case; a world with one convergence group takes only it.
                    worst[mine] = ratios[: mine.size]
                    cases.append(
                        {
                            "e": native(rng.normal()),
                            "absolute": native(abs(rng.normal()) + 1),
                            "square": native(np.nan) if pick == 5 else native(10.0 ** rng.uniform(-3, 3)),
                            "rows": int(rng.integers(0, 50)),
                            "worst": [worst[g] for g in mine],
                            "rhs_square": sums[AGGREGATE[world], 0],
                            "minima": [sums[g, 4] for g in np.flatnonzero(GROUP_WORLD == world)],
                            "tolerance": 1e-4,
                            "small": small,
                            "iteration": iteration_now,
                            "newton_max": newton_max,
                            "best_e": native(rng.normal()),
                            "best_m": native(10.0 ** rng.uniform(-3, 3)),
                        }
                    )
                evaluation = np.full((WORLDS, 4), 55.0)
                for world, case in enumerate(cases):
                    evaluation[world, :2] = case["e"], case["absolute"]
                energy, absolute, merit = (wp.zeros(WORLDS, dtype=dtype, device=device) for _ in range(3))
                best_e, best_m = _column(cases, "best_e", dtype, device), _column(cases, "best_m", dtype, device)
                limits = wp.zeros(groups, dtype=dtype, device=device)
                pcg_limits = wp.zeros(groups, dtype=wp.float32, device=device)
                pcg_absolute = wp.zeros(WORLDS, dtype=wp.float32, device=device)
                conclusion = wp.full(WORLDS, 7, dtype=int, device=device)
                running = wp.ones(WORLDS, dtype=int, device=device)
                inputs = [
                    _array(evaluation, wp.float64, device),
                    _array(sums, dtype, device),
                    _array(worst, dtype, device),
                    _column(cases, "square", dtype, device),
                    _array(CRITERION_WORLD, int, device),
                    _array(GROUP_WORLD, int, device),
                    _array(AGGREGATE, int, device),
                    _column(cases, "rows", int, device),
                    _array([iteration_now], int, device),
                    _array([newton_max], int, device),
                    _array([native(1e-4)], dtype, device),
                    _column(cases, "small", int, device),
                    energy,
                    absolute,
                    merit,
                    best_e,
                    best_m,
                    limits,
                    pcg_limits,
                    pcg_absolute,
                    running,
                    conclusion,
                ]
                wp.launch(device_layer._decide_assessment, WORLDS, inputs, device=device)
                for world, (case, pick) in enumerate(zip(cases, picks, strict=True)):
                    expected = _host_assessment(case, native)
                    seen.add(expected["conclusion"])
                    mine = np.flatnonzero(GROUP_WORLD == world)
                    with test.subTest(dtype=native.__name__, world=world, case=pick, shift=shift):
                        test.assertEqual(int(conclusion.numpy()[world]), expected["conclusion"])
                        test.assertEqual(energy.numpy()[world].tobytes(), case["e"].tobytes())
                        test.assertEqual(absolute.numpy()[world].tobytes(), case["absolute"].tobytes())
                        test.assertTrue(_same(merit.numpy()[world], expected["merit"]))
                        test.assertEqual(np.isnan(expected["merit"]), pick == 5)
                        test.assertEqual(best_e.numpy()[world].tobytes(), native(expected["best_e"]).tobytes())
                        # A NaN merit does not replace the best merit.
                        test.assertEqual(best_m.numpy()[world].tobytes(), native(expected["best_m"]).tobytes())
                        test.assertFalse(np.isnan(expected["best_m"]))
                        host = np.array(expected["limits"], dtype=native)
                        test.assertEqual(limits.numpy()[mine].tobytes(), host.tobytes())
                        # The linear solve receives the limits in single precision, as the host upload did.
                        test.assertEqual(pcg_limits.numpy()[mine].tobytes(), host.astype(np.float32).tobytes())
                        largest = np.float32(max(expected["limits"]))
                        test.assertEqual(pcg_absolute.numpy()[world].tobytes(), largest.tobytes())
                # A world that has its conclusion is left alone: nothing of it is written, and the other
                # worlds conclude as they do with every world running.
                done = shift
                again = list(inputs)
                outputs = {12: energy, 13: absolute, 14: merit, 17: limits, 18: pcg_limits, 19: pcg_absolute}
                for index, array in outputs.items():
                    again[index] = wp.full(array.shape, -3.0, dtype=array.dtype, device=device)
                again[15], again[16] = _column(cases, "best_e", dtype, device), _column(cases, "best_m", dtype, device)
                again[20] = _array([int(world != done) for world in range(WORLDS)], int, device)
                again[21] = wp.full(WORLDS, 7, dtype=int, device=device)
                wp.launch(device_layer._decide_assessment, WORLDS, again, device=device)
                with test.subTest(dtype=native.__name__, shift=shift, iteration=iteration_now, check="not running"):
                    test.assertEqual(int(again[21].numpy()[done]), 7)
                    test.assertEqual(again[15].numpy()[done].tobytes(), cases[done]["best_e"].tobytes())
                    test.assertEqual(again[16].numpy()[done].tobytes(), cases[done]["best_m"].tobytes())
                    for index, array in outputs.items():
                        by_world = array.shape[0] == WORLDS
                        mine = np.array([done]) if by_world else np.flatnonzero(GROUP_WORLD == done)
                        rest = np.setdiff1d(np.arange(array.shape[0]), mine)
                        np.testing.assert_array_equal(again[index].numpy()[mine], -3.0)
                        test.assertEqual(again[index].numpy()[rest].tobytes(), array.numpy()[rest].tobytes())
                    rest = [world for world in range(WORLDS) if world != done]
                    test.assertEqual(again[21].numpy()[rest].tolist(), conclusion.numpy()[rest].tolist())
                    for index, array in ((15, best_e), (16, best_m)):
                        test.assertEqual(again[index].numpy()[rest].tobytes(), array.numpy()[rest].tobytes())
        with test.subTest(dtype=native.__name__, check="all conclusions seen"):
            test.assertEqual(seen, set(range(5)))


# ---------------------------------------------------------------- direction decision


def test_direction_decision(test, device):
    """The device qualifies a direction by its true residual against each group's limit and rounding floor."""
    groups = len(GROUP_WORLD)
    for dtype, native in PRECISIONS:
        rounding, cap = native(linear_rounding(dtype)), native(LINEAR_ROUNDING_CAP)
        rng = np.random.default_rng(13)
        # What each world's groups look like; the three worlds take every assignment in turn.
        # In the order of the outcome codes: accepted, nonfinite, inaccurate.
        kinds = ("accepted", "nonfinite", "inaccurate")
        for shift in range(WORLDS):
            packet = np.zeros((groups, 9), dtype=native)
            packet[:, 0] = 10.0 ** rng.uniform(-8, -4, groups)  # squared true residual
            packet[:, 1] = 10.0 ** rng.uniform(-2, 2, groups)  # squared right-hand side
            packet[:, 2] = 10.0 ** rng.uniform(-2, 2, groups)  # squared rounding magnitude
            limits = np.zeros(groups, dtype=native)
            expected = {}
            for world in range(WORLDS):
                kind = kinds[(world + shift) % WORLDS]
                mine = np.flatnonzero(GROUP_WORLD == world)
                error = np.sqrt(packet[mine, 0])
                # Limits exactly at the residual: equality qualifies.
                limits[mine] = error
                if kind == "inaccurate":
                    # One group a unit in the last place below its residual; its floor is capped by a
                    # small right-hand side, so the floor does not excuse it.
                    limits[mine[-1]] = _step(error[-1], -1)
                    packet[mine[-1], 1] = native(1e-30)
                elif kind == "nonfinite":
                    packet[mine[0], 0] = native(np.inf)
                    limits[mine[-1]] = native(0)  # also inaccurate: the nonfinite outcome prevails
                    packet[mine[-1], 1] = native(1e-30)
                else:
                    # One group far above its limit but within its rounding floor.
                    limits[mine[0]] = native(0)
                    packet[mine[0], 2] = native(1e30)
                    packet[mine[0], 1] = native(1e30)
                expected[world] = kinds.index(kind)
            data = wp.array(packet, dtype=dtype, device=device)
            direction = wp.full(WORLDS, 7, dtype=int, device=device)
            wp.launch(
                device_layer._decide_posterior,
                WORLDS,
                [
                    data,
                    _array(limits, dtype, device),
                    _array(GROUP_WORLD, int, device),
                    dtype(rounding),
                    dtype(cap),
                    direction,
                ],
                device=device,
            )
            result = data.numpy()
            with np.errstate(all="ignore"):
                floor = np.minimum(rounding * np.sqrt(packet[:, 2]), cap * np.sqrt(packet[:, 1])).astype(native)
            limit = np.maximum(limits, floor)
            with test.subTest(dtype=native.__name__, shift=shift):
                test.assertEqual(result[:, :6].tobytes(), packet[:, :6].tobytes())
                test.assertEqual(result[:, 7].tobytes(), floor.tobytes())
                test.assertEqual(result[:, 6].tobytes(), limit.tobytes())
                for world in range(WORLDS):
                    test.assertEqual(int(direction.numpy()[world]), expected[world], world)
                    np.testing.assert_array_equal(result[GROUP_WORLD == world, 8], expected[world])
                # The reference outcome of each world from the same numbers.
                with np.errstate(all="ignore"):
                    error = np.sqrt(packet[:, 0])
                for world in range(WORLDS):
                    mine = GROUP_WORLD == world
                    code = 1 if not np.isfinite(error[mine]).all() else 0 if (error[mine] <= limit[mine]).all() else 2
                    test.assertEqual(code, expected[world])


# ---------------------------------------------------------------- in a solver


def _scene(device, precision, kind="basic"):
    model = mws.build_model(kind, [0], device=device)
    run = mws.make_solver(model, kind, precision=precision, use_cuda_graph=device.is_cuda)
    return run, run.create_control(), run.create_state(dt=mws.DT)


def _advance(run, control, state, steps, kind="basic"):
    """Step the scene and return, per step, the state bytes, the counters and the trial records."""
    rows = []
    for step in range(steps):
        mws.set_control(control, kind, [0], step)
        run.step(state, state, control, dt=mws.DT)
        stats = run.last_stats
        rows.append(
            {
                "state": {n: v.numpy().tobytes() for n, v in vars(state).items() if isinstance(v, wp.array)},
                "counters": (
                    stats.status,
                    stats.nonlinear_iterations,
                    stats.line_search_iterations,
                    stats.linear_iterations,
                    stats.regularization_retries,
                ),
                "trials": list(stats.variational["trials"]),
                "postchecks": list(stats.variational["linear_postchecks"]),
            }
        )
    return rows


def test_decisions_in_a_step(test, device):
    """In real steps the device decides as the host arithmetic does from the same inputs, and the solve gets its limits.

    The allowances, the slope and the predicate are formed here from what the
    evaluations and the reductions returned, not from the decision's own
    summaries, so a decision bound to the wrong array is seen.
    """
    for precision in ("fp32", "fp64"):
        for kind in ("basic", "floating"):
            run, control, state = _scene(device, precision, kind)
            native = run._numpy_dtype
            eps, tiny = native(np.finfo(native).eps), native(1e-30)
            current, solves, decided = [], [], []
            measure, solve, decide = iteration.measure, iteration.solve_direction, iteration.decide_trial
            problem = run._problem
            evaluate, evaluate_trial = problem.evaluate_accepted, problem.evaluate_trial
            last = {}

            def evaluated(dt, evaluate=evaluate, current=current):
                result = evaluate(dt)
                current.append({"e": result[0], "absolute": result[2]})
                return result

            def measured(solver, *args, measure=measure, current=current):
                assessment = measure(solver, *args)
                # The limits as the host loop formed them: half the smallest row tolerance or the forcing term.
                forcing = solver._numpy_dtype(solver.linear_tolerance) * solver._rhs_norms_host[0]
                limits = {name: max(cap, forcing) for name, cap in assessment.caps.items()}
                current[-1].update(merit=assessment.merit, limits=limits)
                return assessment

            def solved(solver, residual, scale, limits, pcg, *, solve=solve, solves=solves, current=current, **options):
                accepted = solve(solver, residual, scale, limits, pcg, **options)
                plan, decisions = solver._linear._masked_pcg_plan, solver._decisions
                solves.append(
                    (
                        plan.residual_norm_limits.numpy().copy(),
                        plan.absolute_tolerance.numpy().copy(),
                        decisions.pcg_limits.numpy().copy(),
                        decisions.pcg_absolute.numpy().copy(),
                        np.array([limits[name] for name, _ in solver._problem.blocks], dtype=solver._numpy_dtype),
                        np.array(
                            [current[-1]["limits"][name] for name, _ in solver._problem.blocks],
                            dtype=solver._numpy_dtype,
                        ),
                        options.get("device_limits"),
                    )
                )
                return accepted

            def trial_evaluated(dt, evaluate_trial=evaluate_trial, last=last):
                last["trial"] = evaluate_trial(dt)
                return last["trial"]

            def deciding(solver, residual, eps, decide=decide, decided=decided, last=last, current=current):
                trial = decide(solver, residual, eps)
                if trial.inside:
                    # The trial merit as the host loop read it: the square sum over the row count.
                    decided.append((dict(current[-1]), last["trial"], trial, solver._problem.merit()))
                return trial

            with (
                patch.object(problem, "evaluate_accepted", evaluated),
                patch.object(problem, "evaluate_trial", trial_evaluated),
                patch.object(iteration, "measure", measured),
                patch.object(iteration, "solve_direction", solved),
                patch.object(iteration, "decide_trial", deciding),
                # The loop holds its directions to the device's limits and writes none of its own.
                patch.object(problem, "force_limits", side_effect=AssertionError("limits written in the loop")),
            ):
                rows = []
                for step in range(8):
                    current.clear()
                    decided.clear()
                    mws.set_control(control, kind, [0], step)
                    run.step(state, state, control, dt=mws.DT)
                    test.assertFalse(run.last_stats.rolled_back, run.last_stats)
                    rows.append((list(decided), list(run.last_stats.variational["trials"])))
            trials = 0
            for inputs, records in rows:
                test.assertEqual(len(inputs), len(records))
                for (iterate, (te, _, ta), trial, trial_merit), record in zip(inputs, records, strict=True):
                    with test.subTest(precision=precision, kind=kind, trial=trials):
                        # The host loop's arithmetic before this change, on the inputs it used.
                        alpha = record["alpha"]
                        slope = trial.slope_dot / alpha
                        allowance = native(128) * eps
                        noise = {
                            "energy_noise": allowance * max(tiny, iterate["absolute"], ta),
                            "residual_noise": allowance * max(tiny, iterate["merit"], trial_merit),
                            "slope_noise": allowance * max(tiny, trial.weighted),
                        }
                        expected = acceptance(
                            iterate["e"],
                            te,
                            slope,
                            alpha,
                            iterate["merit"],
                            trial_merit,
                            **noise,
                            best_energy=record["best_energy"],
                            best_merit=record["best_merit"],
                            dtype=native,
                        )
                        got = (record["accepted"], record["energy_predicate"], record["ResNorm"], record["improved"])
                        test.assertEqual(got, expected)
                        host = {"energy": te, "merit": trial_merit, "acceptance_slope": slope, **noise}
                        for name, value in host.items():
                            test.assertIs(type(record[name]), native, name)
                            test.assertTrue(_same(record[name], native(value)), (name, record[name], value))
                    trials += 1
            test.assertGreater(trials, 8)
            test.assertGreater(len(solves), 8)
            for index, (plan_limits, plan_absolute, device_limits, device_absolute, read, host, flag) in enumerate(
                solves
            ):
                with test.subTest(precision=precision, kind=kind, solve=index):
                    # What the solve used is what the device wrote, and equals what the host would have uploaded.
                    test.assertIs(flag, True)
                    test.assertEqual(plan_limits.tobytes(), device_limits.tobytes())
                    test.assertEqual(plan_absolute.tobytes(), device_absolute.tobytes())
                    test.assertEqual(read.tobytes(), host.tobytes())
                    test.assertEqual(plan_limits.tobytes(), host.astype(np.float32).tobytes())
                    test.assertEqual(plan_absolute.tobytes(), np.float32([host.max()]).tobytes())
                    test.assertTrue((host > 0).all())


def test_trial_decision_inputs(test, device):
    """A solver's trial decision reads each of its inputs from the array that holds it.

    At the first trial of a step, the accepted energy, its absolute sum, the
    accepted merit and the two running bests are set on the device to values
    that each change the decision, and the trial is decided again for every
    setting; the decision must be the host predicate's on the same values.
    """
    names = ("energy", "absolute", "merit", "best_energy", "best_merit")
    for precision in ("fp32", "fp64"):
        run, control, state = _scene(device, precision)
        native = run._numpy_dtype
        problem, decisions = run._problem, run._decisions
        decide, evaluate_trial = iteration.decide_trial, problem.evaluate_trial
        last, rows = {}, []

        def trial_evaluated(dt, evaluate_trial=evaluate_trial, last=last):
            last["trial"] = evaluate_trial(dt)
            return last["trial"]

        def deciding(solver, residual, eps, decide=decide, last=last, rows=rows, native=native, decisions=decisions):
            trial = decide(solver, residual, eps)
            if rows or not trial.inside:
                return trial
            te, _, ta = last["trial"]
            tiny, allowance = native(1e-30), native(128) * native(np.finfo(native).eps)
            alpha = native(solver._problem.alpha.numpy()[0])
            trial_merit = solver._problem.merit()
            slope = trial.slope_dot / alpha
            kept = {name: getattr(decisions, name).numpy().copy() for name in (*names, "small")}
            high = te + abs(alpha * slope) + abs(te) + native(1)
            low = te - abs(te) - native(1)
            scale = max(ta, native(1))
            # The energy route alone (the merit is too small for the residual norm route), with the
            # trial exactly at the best energy.
            by_energy = {
                "energy": high,
                "absolute": native(4) * scale,
                "merit": trial_merit / native(2),
                "best_energy": te,
                "best_merit": native(2) * trial_merit,
            }
            # The residual norm route alone, with the trial exactly at the accepted merit: no improvement.
            by_merit = {**by_energy, "energy": low, "best_energy": high, "merit": trial_merit}
            settings = {
                "by energy": by_energy,
                "energy": {**by_energy, "energy": low},
                "best_energy": {**by_energy, "best_energy": low},
                "absolute": {**by_energy, "absolute": native(64) * scale},
                "by merit": by_merit,
                "merit": {**by_merit, "merit": trial_merit / native(2)},
                "best_merit": {**by_merit, "best_merit": trial_merit / native(2)},
            }
            for label, values in settings.items():
                for name in names:
                    getattr(decisions, name).fill_(values[name])
                got = solver._problem.trial_packet(residual, eps)
                noise = {
                    "energy_noise": allowance * max(tiny, values["absolute"], ta),
                    "residual_noise": allowance * max(tiny, values["merit"], trial_merit),
                    "slope_noise": allowance * max(tiny, trial.weighted),
                }
                expected = acceptance(
                    values["energy"],
                    te,
                    slope,
                    alpha,
                    values["merit"],
                    trial_merit,
                    **noise,
                    best_energy=values["best_energy"],
                    best_merit=values["best_merit"],
                    dtype=native,
                )
                rows.append((label, got, expected, noise, slope))
            # The loop goes on from the decision it had.
            for name, values in kept.items():
                getattr(decisions, name).assign(values)
            again = decide(solver, residual, eps)
            test.assertEqual(again._replace(moved=None), trial._replace(moved=None))
            np.testing.assert_array_equal(again.moved, trial.moved)
            return again

        with (
            patch.object(problem, "evaluate_trial", trial_evaluated),
            patch.object(iteration, "decide_trial", deciding),
        ):
            mws.set_control(control, "basic", [0], 0)
            run.step(state, state, control, dt=mws.DT)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        test.assertEqual(len(rows), 7)
        found = {}
        for label, got, expected, noise, slope in rows:
            with test.subTest(precision=precision, setting=label):
                test.assertLess(slope, -noise["slope_noise"])
                test.assertEqual((got.accepted, got.armijo, got.resnorm, got.improved), expected)
                for name, value in noise.items():
                    test.assertTrue(_same(getattr(got, name), native(value)), (name, getattr(got, name), value))
            found[label] = got
        with test.subTest(precision=precision, check="every input changes the decision"):
            energy, merit = found["by energy"], found["by merit"]
            test.assertEqual((energy.armijo, energy.resnorm, energy.improved), (True, False, True))
            test.assertEqual((merit.armijo, merit.resnorm, merit.improved), (False, True, False))
            for label in ("energy", "best_energy", "merit", "best_merit"):
                test.assertFalse(found[label].accepted, label)
            test.assertNotEqual(found["absolute"].energy_noise, energy.energy_noise)


def test_host_copies_are_not_fed_back(test, device):
    """Corrupting everything the host reads back, except the decisions themselves, leaves the steps unchanged."""
    for precision in ("fp32", "fp64"):
        clean = _advance(*_scene(device, precision), 6)
        run, control, state = _scene(device, precision)
        measure, decide = iteration.measure, iteration.decide_trial
        norms = run._problem.posterior_norms

        def measured(solver, *args, measure=measure):
            assessment = measure(solver, *args)
            return replace(
                assessment,
                merit=assessment.merit * 7,
                caps={name: value * 3 for name, value in assessment.caps.items()},
                # Limits loose enough to end a solve that used them before its first iteration.
                limits={name: value * type(value)(1e20) for name, value in assessment.limits.items()},
            )

        def decided(solver, residual, eps, decide=decide):
            trial = decide(solver, residual, eps)
            return trial._replace(
                merit=trial.merit * 7,
                slope=-trial.slope,
                energy_noise=trial.energy_noise * 3,
                residual_noise=trial.residual_noise * 3,
                slope_noise=trial.slope_noise * 3,
                armijo=not trial.armijo,
                resnorm=not trial.resnorm,
                improved=not trial.improved,
            )

        def posterior(error, norms=norms):
            values = norms(error).copy()
            values[:, :8] *= 9
            return values

        with (
            patch.object(iteration, "measure", measured),
            patch.object(iteration, "decide_trial", decided),
            patch.object(run._problem, "posterior_norms", posterior),
        ):
            corrupted = _advance(run, control, state, 6)
        for step, (a, b) in enumerate(zip(clean, corrupted, strict=True)):
            with test.subTest(precision=precision, step=step):
                test.assertEqual(a["counters"], b["counters"])
                test.assertEqual(a["state"], b["state"])
                # The corruption reached the records, so the wrappers were in the loop.
                test.assertTrue(a["trials"] and a["postchecks"])
                test.assertNotEqual(a["trials"][0]["merit"], b["trials"][0]["merit"])
                test.assertNotEqual(a["trials"][0]["ResNorm"], b["trials"][0]["ResNorm"])
                test.assertNotEqual(a["postchecks"][0]["residual"], b["postchecks"][0]["residual"])
                test.assertEqual([t["accepted"] for t in a["trials"]], [t["accepted"] for t in b["trials"]])


def test_decision_state_contracts(test, device):
    """The decision state needs its world maps for more than one world and resets per step."""
    with test.assertRaisesRegex(ValueError, "at least one world"):
        device_layer._Decisions(0, 1, 1, 4, dtype=wp.float64, device=device)
    for name in ("group_world", "criterion_world", "aggregate", "rows"):
        maps = {
            "group_world": GROUP_WORLD,
            "criterion_world": CRITERION_WORLD,
            "aggregate": AGGREGATE,
            "rows": np.array([4, 5, 6], dtype=np.int32),
        }
        del maps[name]
        with test.assertRaisesRegex(ValueError, f"Decisions of 3 worlds need {name}"):
            device_layer._Decisions(3, 7, 5, 15, dtype=wp.float64, device=device, **maps)
    with test.assertRaisesRegex(ValueError, r"group_world has shape \(2,\), expected \(7,\)"):
        device_layer._Decisions(1, 7, 5, 15, dtype=wp.float64, device=device, group_world=[0, 0])
    decisions = device_layer._Decisions(1, 7, 5, 15, dtype=wp.float32, device=device)
    np.testing.assert_array_equal(decisions.rows.numpy(), [15])
    np.testing.assert_array_equal(decisions.group_world.numpy(), 0)
    decisions.small.fill_(1)
    decisions.best_energy.fill_(-3.0)
    decisions.begin_step(9, wp.float32(1e-4))
    np.testing.assert_array_equal(decisions.small.numpy(), 0)
    test.assertTrue(
        np.isposinf(decisions.best_energy.numpy()).all() and np.isposinf(decisions.best_merit.numpy()).all()
    )
    test.assertEqual(int(decisions.newton_max.numpy()[0]), 9)
    test.assertEqual(decisions.tolerance.numpy()[0], np.float32(1e-4))
    # The budget and the tolerance follow a change between steps.
    decisions.begin_step(9, wp.float32(1e-4))
    decisions.begin_step(2, wp.float32(1e-3))
    test.assertEqual(int(decisions.newton_max.numpy()[0]), 2)
    test.assertEqual(decisions.tolerance.numpy()[0], np.float32(1e-3))
    decisions.begin_step(2, wp.float32(1e-4))
    test.assertEqual(decisions.tolerance.numpy()[0], np.float32(1e-4))
    test.assertEqual(decisions.pcg_limits.dtype, wp.float32)
    # An assessment's ``converged`` and ``conclusion`` state the same thing: the loop reads one, the
    # final check the other.
    test.assertEqual(Assessment(True, 0.5, {}).conclusion, device_layer.CONVERGED)
    test.assertEqual(Assessment(False, 0.5, {}).conclusion, device_layer.NEED_DIRECTION)
    for conclusion in (device_layer.STAGNATED, device_layer.BUDGET_EXHAUSTED, device_layer.NONFINITE):
        test.assertFalse(Assessment(False, 0.5, {}, None, conclusion).converged)
    stopped = Assessment(False, 0.5, {}, None, device_layer.NEED_DIRECTION)
    for flipped in (
        lambda: replace(stopped, converged=True),
        lambda: Assessment(False, 0.5, {}, None, device_layer.CONVERGED),
    ):
        with test.assertRaisesRegex(ValueError, "Assessment has converged="):
            flipped()


class TestSolverDecisions(unittest.TestCase):
    pass


for function in (
    test_trial_decision,
    test_assessment_decision,
    test_direction_decision,
    test_decisions_in_a_step,
    test_trial_decision_inputs,
    test_host_copies_are_not_fed_back,
    test_decision_state_contracts,
):
    add_function_test(TestSolverDecisions, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
