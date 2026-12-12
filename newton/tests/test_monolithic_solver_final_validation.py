# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Final validation before publication: a converged step reuses the loop's last evaluation, assembly and
assessment instead of repeating them (P10b W1); a stopped step is still re-evaluated. Both publish the same state,
contact forces and Stats, apart from one assembly fewer on converged steps whose loop verdict applies (an FP32 step
that met its physical bounds before assembling validates once either way). On CUDA the scenes run with production
CUDA graphs; the equivalence is checked in FP64 and FP32, and on a step restarted from its start (S-003)."""

import contextlib
import dataclasses
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cable_contact import cable_contact_solver, strands
from newton.tests.test_monolithic_contact_angular_friction import sphere_scene, sphere_solver
from newton.tests.test_monolithic_solver_coupled import scene, snapshot
from newton.tests.test_monolithic_solver_coupled import solver as coupled_solver
from newton.tests.test_monolithic_solver_predictor_fallback import DT as IMPACT_DT
from newton.tests.test_monolithic_solver_predictor_fallback import impact_solver
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.cloth_benchmarks import ClothBenchmark
from scripts.monolithic_reference.tet_benchmarks import TetBenchmark

#: Stats fields that may differ when the final validation is not repeated (counts of work, not results).
WORK_FIELDS = {"matrix_assembly_count"}
#: Per-step generation counters of the contact pool: one evaluation fewer per converged step. CUDA graph replay
#: counts are work counters too (``replays``); capture counts must stay equal.
WORK_COUNTERS = ("evaluation_generation", "admission_generation")


def graphs(device):
    """Production PCG with CUDA graphs on CUDA; the default diagnostic path on CPU."""
    return {"pcg_mode": "production", "use_cuda_graph": True} if wp.get_device(device).is_cuda else {}


def coupled(device, precision="fp64", **options):
    model = scene(device)
    graph = graphs(device)
    run = coupled_solver(
        model,
        graph=bool(graph),
        mode=graph.get("pcg_mode", "diagnostic"),
        precision=SolverMonolithic.Precision(precision),
        **options,
    )
    state, control = run.create_state(dt=0.001), run.create_control()
    control.joint_f.assign(np.full(model.joint_dof_count, 0.01, dtype=np.float32))
    return run, state, control, 0.001, 4


def cable(device, precision="fp64", **options):
    points, chains = strands(count=8, overlap=0.0002)
    lower, _ = map(list, chains)
    run, _ = cable_contact_solver(
        points,
        chains,
        fixed=lower,
        gravity=(0.0, 0.0, -9.81),
        device=device,
        config={"inter": True, "self": False, "friction_coefficient": 0.35, "friction_velocity_scale": 0.01},
        precision=SolverMonolithic.Precision(precision),
        **graphs(device),
        **options,
    )
    return run, run.create_state(dt=0.002), run.create_control(), 0.002, 4


def tet(device, precision="fp64"):
    case = TetBenchmark("patch", case="shear", cells=(2, 2, 2), device=device, precision=precision, **graphs(device))
    return case.solver, case.solver.create_state(dt=0.001, source=case.state), case.control, 0.001, 3


def cloth(device, precision="fp64"):
    case = ClothBenchmark("patch", device=device, precision=precision, **graphs(device))
    state = case.solver.create_state(dt=0.001)
    force = np.zeros_like(state.particle_f.numpy())
    force[case.center, 2] = case.recipe["force"]
    state.particle_f.assign(force)
    return case.solver, state, case.control, 0.001, 3


def rigid(device, precision="fp64", **options):
    """A free sphere resting on static ground with sliding, torsional and rolling friction."""
    run = sphere_solver(sphere_scene(device), device, precision=precision, graph=bool(graphs(device)), **options)
    return run, run.create_state(dt=0.002), run.create_control(), 0.002, 4


def restart(device, precision="fp64"):
    """The impact cube after its first contact step: the next step's prediction fails the shape-contact checks, so
    that step restarts from its start (S-003) before it converges."""
    _, run = impact_solver(device, precision, graph=bool(graphs(device)))
    state, control = run.create_state(dt=IMPACT_DT), run.create_control()
    run.step(state, state, control, dt=IMPACT_DT)
    return run, state, control, IMPACT_DT, 2


SCENES = {"coupled": coupled, "cable": cable, "tet": tet, "cloth": cloth, "rigid": rigid, "restart": restart}


def run_steps(build, device, *, precision="fp64", repeat_final=False, assessed=False, **options):
    """Step a scene; ``repeat_final`` forces the repeated final evaluation on every step (the previous path);
    ``assessed`` makes every converged step converge by its assessment (an FP32 iterate inside its physical bounds
    is assembled and assessed instead of returned)."""
    run, state, control, dt, steps = build(device, precision, **options)
    original, reusable = run._validate_final, [False]

    def final(dt_, status):
        # Whether the loop's verdict applies to this iterate (an FP32 step that met its physical bounds returns
        # before assembling and has none).
        reusable[0] = (
            status == run.Status.SUCCESS
            and run._converged_energy is not None
            and run._converged_token == run._iterate_token()
        )
        if repeat_final:
            run._converged_energy = None
        return original(dt_, status)

    rows, records = [], []
    bound = patch.object(run._problem, "side_conditions", return_value=False) if assessed else contextlib.nullcontext()
    with patch.object(run, "_validate_final", final), bound:
        for _ in range(steps):
            reusable[0] = False
            run.step(state, state, control, dt=dt)
            stats = run.last_stats
            rows.append(
                (
                    stats.variational["publication_status"],
                    int(stats.nonlinear_iterations),
                    int(stats.matrix_assembly_count),
                    int(stats.predictor_fallbacks),
                    reusable[0],
                )
            )
            records.append(
                {
                    "state": snapshot(state),
                    "forces": contact_forces(run, state),
                    "stats": {
                        f.name: without_work_counters(getattr(stats, f.name))
                        if f.name == "variational"
                        else getattr(stats, f.name)
                        for f in dataclasses.fields(stats)
                        if f.name not in WORK_FIELDS and "time" not in f.name and "seconds" not in f.name
                    },
                    "counters": {
                        **{k: (stats.variational.get("contact_pool") or {}).get(k) for k in WORK_COUNTERS},
                        **replays(stats.variational),
                    },
                }
            )
    return rows, records


def without_clock(value):
    """``value`` without wall-clock entries (keys naming seconds) and CUDA graph replay counts, at any depth."""
    if isinstance(value, dict):
        return {
            k: without_clock(v)
            for k, v in value.items()
            if not (isinstance(k, str) and ("seconds" in k or k == "replays"))
        }
    if isinstance(value, (list, tuple)):
        return type(value)(without_clock(v) for v in value)
    return value


def replays(value, path="variational"):
    """Every CUDA graph replay count in ``value`` by its path (solver and contact graph segments)."""
    found = {}
    if isinstance(value, dict):
        for k, v in value.items():
            if k == "replays":
                found[path] = v
            else:
                found.update(replays(v, f"{path}.{k}"))
    return found


def without_work_counters(variational):
    """Stats.variational without the per-step work counters (contact pool generations, CUDA graph replays) and
    without wall-clock entries; graph capture counts stay."""
    result = {k: without_clock(v) for k, v in variational.items()}
    if isinstance(result.get("contact_pool"), dict):
        result["contact_pool"] = {k: v for k, v in result["contact_pool"].items() if k not in WORK_COUNTERS}
    return result


def contact_forces(run, state):
    forces = run.get_contact_forces(state)
    return {
        name: np.array(getattr(forces, name), copy=True)
        for name in ("particle_force", "body_wrench", "joint_force", "cable_torque")
        if getattr(forces, name, None) is not None
    }


def assert_same(test, a, b, where):
    test.assertEqual(a.keys(), b.keys(), where)
    for key, value in a.items():
        if isinstance(value, dict):
            assert_same(test, value, b[key], f"{where}.{key}")
        else:
            # assert_equal treats NaN as equal to NaN (unset Stats fields are NaN in both runs).
            np.testing.assert_equal(value, b[key], err_msg=f"{where}.{key}")


def test_converged_step_assembles_once_per_round(test, device):
    """A converged step assembles once per Newton round (its directions plus the converged check), not again."""
    for name, build in SCENES.items():
        with test.subTest(scene=name):
            rows, _ = run_steps(build, device)
            converged = [r for r in rows if r[0] == "CONVERGED"]
            test.assertTrue(any(n >= 1 for _, n, *_ in converged), rows)
            for _, newton, assemblies, *_ in converged:
                test.assertEqual(assemblies, newton + 1, (name, rows))
            if name == "restart":
                test.assertEqual(rows[0][0], "CONVERGED", rows)
                test.assertEqual(rows[0][3], 1, "the first measured step must restart from its start")


#: The equivalence tests split the scenes in two so that each test stays short on CPU.
SCENE_GROUPS = (("coupled", "cable", "rigid"), ("tet", "cloth", "restart"))


def assert_reuse_matches_repetition(test, device, precision, names, *, assessed=False):
    for name in names:
        build = SCENES[name]
        with test.subTest(scene=name, precision=precision, assessed=assessed):
            rows, records = run_steps(build, device, precision=precision, assessed=assessed)
            old_rows, old_records = run_steps(build, device, precision=precision, repeat_final=True, assessed=assessed)
            # The comparison must cover converged steps (and the restart, where the scene has one).
            test.assertTrue(any(r[0] == "CONVERGED" and r[1] >= 1 for r in rows), (name, rows))
            if name == "restart":
                test.assertEqual(rows[0][3], 1, "the first measured step must restart from its start")
            test.assertEqual([(r[0], r[1], r[3]) for r in rows], [(r[0], r[1], r[3]) for r in old_rows])
            for step, (new, old) in enumerate(zip(records, old_records, strict=True)):
                counters, old_counters = new.pop("counters"), old.pop("counters")
                # States, forces, Stats and graph captures equal; work counters and graph replays not more.
                assert_same(test, new, old, f"{name} step {step + 1}")
                test.assertEqual(counters.keys(), old_counters.keys(), name)
                for key, value in counters.items():
                    if value is not None:
                        test.assertLessEqual(value, old_counters[key], (name, key))
            for (publication, _, assemblies, _, reusable), (_, _, old_assemblies, *_) in zip(
                rows, old_rows, strict=True
            ):
                # One assembly fewer where the loop's verdict was reused. In FP64 that is every converged step; an
                # FP32 step that met its physical bounds before assembling validates once either way.
                test.assertEqual(old_assemblies - assemblies, int(reusable), (name, rows))
                if precision == "fp64":
                    test.assertEqual(reusable, publication == "CONVERGED", (name, rows))
            if precision == "fp64" or assessed:
                test.assertTrue(any(r[4] for r in rows), (name, rows))


def test_reuse_publishes_what_the_repeated_validation_published(test, device):
    """Skipping the repeated evaluation publishes bit-identical states, contact forces and Stats (FP64, contact
    scenes)."""
    assert_reuse_matches_repetition(test, device, "fp64", SCENE_GROUPS[0])


def test_reuse_publishes_what_the_repeated_validation_published_volumes(test, device):
    """The same for tet, cloth and the restarted step (FP64)."""
    assert_reuse_matches_repetition(test, device, "fp64", SCENE_GROUPS[1])


def test_reuse_publishes_what_the_repeated_validation_published_fp32(test, device):
    """The same in FP32, whose rounding allowances and graph segments differ (contact scenes)."""
    assert_reuse_matches_repetition(test, device, "fp32", SCENE_GROUPS[0])


def test_reuse_publishes_what_the_repeated_validation_published_volumes_fp32(test, device):
    """The same in FP32 for tet, cloth and the restarted step."""
    assert_reuse_matches_repetition(test, device, "fp32", SCENE_GROUPS[1])


def test_reuse_publishes_what_the_repeated_validation_published_assessed_fp32(test, device):
    """FP32 steps that converge by their assessment (their physical-bound return disabled) reuse it and publish
    what the repeated validation published (contact scenes)."""
    assert_reuse_matches_repetition(test, device, "fp32", ("coupled", "rigid"), assessed=True)


def test_stale_verdict_is_validated_again(test, device):
    """A verdict whose iterate was evaluated (with or without an assembly) after it is not reused: the final
    validation re-evaluates (one more assembly) and the step still converges."""
    for assemble in (True, False):
        with test.subTest(assemble=assemble):
            run, state, control, dt, steps = coupled(device)
            iterate = run._iterate_articulation

            def evaluated_again(dt_, iterate=iterate, run=run, assemble=assemble):
                status = iterate(dt_)
                if assemble:
                    run._problem.evaluate_accepted(dt_)
                    run._problem.linearize(run._metrics["nonlinear_iterations"])
                else:
                    run._problem.evaluate(run._accepted, dt_, build_tangent=False)
                return status

            with patch.object(run, "_iterate_articulation", evaluated_again):
                for _ in range(steps):
                    run.step(state, state, control, dt=dt)
                    stats = run.last_stats
                    test.assertTrue(stats.converged, stats.failure_reason)
                    # The loop's rounds, the extra assembly (if any) and the final validation's own.
                    test.assertEqual(stats.matrix_assembly_count, stats.nonlinear_iterations + 2 + int(assemble))


def test_comparison_sees_one_ulp(test, device):
    """The equivalence comparison above resolves a single ulp in a published array (mutation check)."""
    _, records = run_steps(coupled, device)
    record = records[-1]
    record.pop("counters")
    mutated = {**record, "state": dict(record["state"])}
    name = next(k for k, v in record["state"].items() if v.dtype.kind == "f" and v.size and np.isfinite(v).all())
    value = record["state"][name].copy()
    flat = value.reshape(-1)
    flat[0] = np.nextafter(flat[0], np.inf)
    mutated["state"][name] = value
    with test.assertRaises(AssertionError):
        assert_same(test, mutated, record, "mutated")


def test_stopped_step_is_still_validated_again(test, device):
    """A step stopped at the iteration budget keeps the repeated evaluation of its published iterate."""
    rows, _ = run_steps(coupled, device, newton_max_iterations=1, publish_policy="last_accepted")
    stopped = [r for r in rows if r[0] == "STOPPED_ACCEPTED"]
    test.assertTrue(stopped, rows)
    for _, newton, assemblies, *_ in stopped:
        test.assertEqual(assemblies, newton + 2, rows)


class TestMonolithicSolverFinalValidation(unittest.TestCase):
    pass


devices = get_test_devices()
for function in (
    test_converged_step_assembles_once_per_round,
    test_reuse_publishes_what_the_repeated_validation_published,
    test_reuse_publishes_what_the_repeated_validation_published_volumes,
    test_reuse_publishes_what_the_repeated_validation_published_fp32,
    test_reuse_publishes_what_the_repeated_validation_published_volumes_fp32,
    test_reuse_publishes_what_the_repeated_validation_published_assessed_fp32,
    test_stale_verdict_is_validated_again,
    test_comparison_sees_one_ulp,
    test_stopped_step_is_still_validated_again,
):
    add_function_test(TestMonolithicSolverFinalValidation, function.__name__, function, devices=devices)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
