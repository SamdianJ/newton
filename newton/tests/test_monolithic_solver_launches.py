# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Host launches of the CUDA graph mode (P10b W2c): work that the solver repeats with the same arguments runs in
segment graphs, so a round of assembly and assessment issues few launches outside them. An eager ``wp.launch`` costs
its argument packing on the host every time (a graph replay or a recorded launch replays it).

A launch counts when ``wp.launch`` is called outside every ``_SegmentGraphCache.run`` (recorded launches, created with
``record_cmd=True`` and replayed, do not count), in a round of assembly and assessment (from ``problem.linearize`` to
the end of ``problem.assess``) that captures no new graph."""

import dataclasses
import unittest
from unittest.mock import patch

import warp as wp

from newton._src.solvers.monolithic import segment_graph
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_gauge import _clamped_cable
from newton.tests.test_monolithic_solver_coupled import snapshot
from newton.tests.test_monolithic_solver_final_validation import (
    assert_same,
    cable,
    cloth,
    contact_forces,
    coupled,
    rigid,
    tet,
    without_work_counters,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices

SCENES = {"coupled": coupled, "rigid": rigid}
#: The linear workspace's segments, run as graphs in the CUDA graph mode.
LINEAR_SEGMENTS = {"assembly_initialize", "scaling", "factor"}


def launches_per_round(run, steps, state, control, dt):
    """Eager launches by kernel in each round of assembly and assessment that captures no new graph (recordings of a
    launch marked ``recorded``), and the number of rounds, captured or not."""
    problem = run._problem
    rounds, depth, active, captured, total = [], [0], [False], [False], [0]
    launch_original = wp.launch
    run_original = segment_graph._SegmentGraphCache.run
    linearize, assess = problem.linearize, problem.assess

    def launch(kernel, *args, **kwargs):
        if active[0] and not depth[0]:
            # A recording is marked: a steady round replays its recorded launches and records none.
            name = getattr(kernel, "key", str(kernel))
            rounds[-1].append(f"recorded {name}" if kwargs.get("record_cmd") else name)
        return launch_original(kernel, *args, **kwargs)

    def segment(cache, name, *args, **kwargs):
        before = cache.captures[name]
        depth[0] += 1
        try:
            return run_original(cache, name, *args, **kwargs)
        finally:
            depth[0] -= 1
            captured[0] |= cache.captures[name] != before

    def counted_linearize(*args, **kwargs):
        rounds.append([])
        active[0], captured[0] = True, False
        return linearize(*args, **kwargs)

    def counted_assess(*args, **kwargs):
        try:
            return assess(*args, **kwargs)
        finally:
            active[0] = False
            total[0] += 1
            if captured[0]:
                rounds.pop()

    with (
        patch.object(wp, "launch", launch),
        patch.object(segment_graph._SegmentGraphCache, "run", segment),
        patch.object(problem, "linearize", counted_linearize),
        patch.object(problem, "assess", counted_assess),
    ):
        for _ in range(steps):
            run.step(state, state, control, dt=dt)
    return rounds, total[0]


def test_linear_segments_run_as_graphs(test, device):
    """In the CUDA graph mode the linear workspace captures its assembly initialization, scaling and preconditioner
    factorization (and, in FP32, the built-value checks) as segments of the solver's graph cache."""
    for name, build in SCENES.items():
        for precision in ("fp64", "fp32"):
            with test.subTest(scene=name, precision=precision):
                run, state, control, dt, steps = build(device, precision)
                for _ in range(steps):
                    run.step(state, state, control, dt=dt)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                segments = set(run._graphs.summary()["segments"])
                expected = LINEAR_SEGMENTS | ({"assembly_validate"} if precision == "fp32" else set())
                test.assertLessEqual(expected, segments, sorted(segments))


def step_record(run, state):
    """State, contact forces and Stats of the last step, without wall-clock entries, work counters and graph counts
    (the run with linear segments has more segments)."""
    stats = run.last_stats
    record = {"state": snapshot(state), "forces": contact_forces(run, state), "stats": {}}
    for field in dataclasses.fields(stats):
        if "time" in field.name or "seconds" in field.name:
            continue
        value = getattr(stats, field.name)
        if field.name == "variational":
            value = {k: v for k, v in without_work_counters(value).items() if k != "graphs"}
        record["stats"][field.name] = value
    return record


def pinned_cable(device, precision):
    """A clamped cable without a permanent gauge in production PCG with CUDA graphs: its common spin is pinned every
    step (``test_monolithic_cable_gauge``); the end force is applied before each step."""
    run, force = _clamped_cable(
        device, SolverMonolithic.Precision(precision), (1.0, 2.0, 3.0), far_shape=True, pcg_mode="production"
    )
    state = run.create_state(dt=0.01)
    return run, state, run.create_control(), 0.01, 4, lambda s: s.particle_f.assign(force)


def test_linear_segments_match_eager_linear_work(test, device):
    """The linear segments reproduce the eager linear work bit for bit: states, histories, contact forces and Stats
    (apart from wall-clock entries, work counters and graph counts) over several steps, in scenes with articulation,
    cable (pinned gauges, cable contact, coordinate rows), cloth (coordinate rows), tet and rigid contact with
    friction, and a cable whose common spin is pinned, in both precisions. The segments run: assembly
    initialization, scaling and factorization (and in FP32 the built-value checks) replay in every scene, and the
    gauge is pinned at every step of the pinned cable."""
    scenes = {
        "coupled": coupled,
        "cable": cable,
        "cloth": cloth,
        "tet": tet,
        "rigid": rigid,
        "pinned cable": pinned_cable,
    }
    for name, build in scenes.items():
        for precision in ("fp64", "fp32"):
            with test.subTest(scene=name, precision=precision):
                runs = [(*build(device, precision), None)[:6] for _ in range(2)]
                runs[1][0]._linear._segment_graphs = None
                test.assertIs(runs[0][0]._linear._segment_graphs, runs[0][0]._graphs)
                for step in range(2 * runs[0][4]):
                    records = []
                    for run, state, control, dt, _, before in runs:
                        if before is not None:
                            before(state)
                        run.step(state, state, control, dt=dt)
                        records.append(step_record(run, state))
                    assert_same(test, records[0], records[1], f"{name} {precision} step {step + 1}")
                    if name == "pinned cable":
                        test.assertTrue((runs[0][0]._gauges.accepted_pins.numpy() >= 0).all(), f"step {step + 1}")
                graphs = runs[0][0]._graphs
                scaling = "mixed_scaling" if name in ("cable", "cloth", "pinned cable") else "scaling"
                for segment in ("assembly_initialize", scaling, "factor") + (
                    ("assembly_validate",) if precision == "fp32" else ()
                ):
                    test.assertGreater(graphs.replays[segment], graphs.captures[segment], segment)


def test_regularized_factorization_runs_eagerly(test, device):
    """Only the unregularized preconditioner factorization runs as a segment graph. The regularization value keys
    its graph, and rounds that climb the regularization ladder (eight values; the cache keeps six graphs per
    segment) would recapture the factorization in turn: a recorded Sharpa window captured 229 factorization graphs
    in 270 steps."""
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            run, state, control, dt, steps = coupled(device, precision)
            run._config = dataclasses.replace(run._config, regularization_values=(1e-6, 1e-5))
            regularizations = []
            for _ in range(steps):
                run.step(state, state, control, dt=dt)
                test.assertTrue(run.last_stats.converged, run.last_stats)
                regularizations.append(run.last_stats.lambda_value)
            # Newton directions were factored, each with a regularization.
            test.assertIn(1e-6, regularizations)
            segments = run._graphs.summary()["segments"]
            test.assertNotIn("factor", sorted(segments))
            test.assertIn("scaling", segments, sorted(segments))


#: Eager launches per steady round: the assembly flags, each contact interaction's triplet reservation and copy, the
#: counts packet and the triplet check of each nonempty buffer before the counts are read; the dynamic diagonal,
#: rounding, row tolerances, assessment flattening and fixed-BSR status publication after. FP64 also checks its built
#: values eagerly. The rigid scene has two contact interactions (spatial contact and angular friction) and one
#: nonempty triplet buffer.
ROUND_LIMITS = {("coupled", "fp32"): 12, ("coupled", "fp64"): 16, ("rigid", "fp32"): 13, ("rigid", "fp64"): 16}


def test_few_launches_per_round(test, device):
    """A steady round of assembly and assessment issues at most the eager launches listed in ``ROUND_LIMITS``."""
    for name, build in SCENES.items():
        for precision in ("fp64", "fp32"):
            with test.subTest(scene=name, precision=precision):
                run, state, control, dt, steps = build(device, precision)
                rounds, total = launches_per_round(run, 2 * steps, state, control, dt)
                test.assertGreaterEqual(2 * len(rounds), total, f"{len(rounds)} of {total} rounds without a capture")
                worst = max(rounds, key=len)
                test.assertLessEqual(len(worst), ROUND_LIMITS[name, precision], sorted(worst))
                recorded = [k for r in rounds for k in r if k.startswith("recorded")]
                test.assertFalse(recorded, recorded)


class TestMonolithicSolverLaunches(unittest.TestCase):
    pass


devices = [device for device in get_test_devices() if wp.get_device(device).is_cuda]
for function in (
    test_linear_segments_run_as_graphs,
    test_linear_segments_match_eager_linear_work,
    test_regularized_factorization_runs_eagerly,
    test_few_launches_per_round,
):
    add_function_test(TestMonolithicSolverLaunches, function.__name__, function, devices=devices)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
