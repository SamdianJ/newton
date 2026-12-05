# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A dropped Monolithic solver frees its device memory at once, without waiting for the cyclic garbage collector.

A solver held in a reference cycle keeps every array it owns until Python's cyclic collector runs, and that
collector is triggered by Python object allocations, not by device memory. A process that builds solvers one after
another (tests, runners, RL environments rebuilt per episode) then accumulates device memory: in stage TT, a trace
of the quick windows grew to 11.6 GB on a 12 GB GPU and ran out, while with a collection between cases it peaked at
5.5 GB. Each case below builds a scene, steps it, drops it with the cyclic collector disabled, and requires every
Warp array created for it to be gone. The scenes cover tet, cable and cloth materials, rigid and articulated actors,
shape, cloth, cable and tet contact, same-tree self-collision, a step that restarts from its start, and the
recording example's contact measurement; all in FP32, on CPU without and on CUDA with CUDA graphs.

Each scene is built and dropped once before it is measured. A first build runs first-use imports, and Warp's kernel
and function decorators keep the frame they run in (it refers to itself), with every caller frame and its locals,
until a collection; that happens once per import, not per solver.
"""

import gc
import unittest
import weakref

import warp as wp


def _live_arrays():
    return {id(o): o for o in gc.get_objects() if isinstance(o, wp.array)}


def _scenes(device, graph):
    from newton.examples.softbody.monolithic_recording import measure  # noqa: PLC0415
    from newton.tests import test_monolithic_solver_coupled as coupled  # noqa: PLC0415
    from newton.tests import test_monolithic_solver_predictor_fallback as impact  # noqa: PLC0415
    from newton.tests.test_monolithic_cable_contact import cloth_and_cable_solver  # noqa: PLC0415
    from newton.tests.test_monolithic_contact_self_collision import make_solver, two_branch_tree  # noqa: PLC0415
    from scripts.monolithic_reference import tet_bitwise_trace as trace  # noqa: PLC0415
    from scripts.monolithic_reference.cable_benchmarks import CableBenchmark  # noqa: PLC0415
    from scripts.monolithic_reference.cloth_benchmarks import ClothBenchmark  # noqa: PLC0415
    from scripts.monolithic_reference.tet_benchmarks import TetBenchmark  # noqa: PLC0415

    def bench(cls, *args, **kwargs):
        def build():
            run = cls(*args, device=device, pcg_mode="production", use_cuda_graph=graph, precision="fp32", **kwargs)
            return run, run.step

        return build

    def traced(name):
        def build():
            solver, state, advance = trace.SCENES[name][0](device, "fp32", graph)
            return (solver, state), advance

        return build

    def self_collision():
        solver = make_solver(
            two_branch_tree(device, gap=2e-3, rate=0.5),
            precision="fp32",
            contact_factor_capacity=64,
            pcg_mode="production",
            use_cuda_graph=graph,
        )
        state, control = solver.create_state(dt=1e-3), solver.create_control()
        return (solver, state, control), lambda: solver.step(state, state, control, dt=1e-3)

    def production(run, state, control, dt):
        return (run, state, control), lambda: run.step(state, state, control, dt=dt)

    def cloth_and_cable_contact():
        run, state = cloth_and_cable_solver(
            device=device, precision="fp32", pcg_mode="production", use_cuda_graph=graph
        )
        return production(run, state, run.create_control(), 1e-3)

    def tet_contact():
        _, run, state = impact.stacked_impact_solver(device, "fp32", graph=graph)
        return production(run, state, run.create_control(), impact.DT)

    def restart():
        # The impact cube: its second step restarts from the step start (predictor fallback).
        _, run = impact.impact_solver(device, "fp32", graph=graph)
        state, control, fallbacks = run.create_state(dt=impact.DT), run.create_control(), []

        def advance():
            run.step(state, state, control, dt=impact.DT)
            fallbacks.append(run.last_stats.predictor_fallbacks)
            if len(fallbacks) == 2 and fallbacks != [0, 1]:
                raise AssertionError(f"the second impact step must restart from its start: {fallbacks}")

        return (run, state, control), advance

    def measured():
        # Articulated arm, rigid bodies and particles with shape contact, measured by the recording example.
        model = coupled.scene(device)
        run = coupled.solver(model, graph=graph, mode="production", precision="fp32")
        state, control = run.create_state(dt=1e-3), model.control()

        def advance():
            run.step(state, state, control, dt=1e-3)
            measure(run, state)

        return (run, state, control), advance

    return {
        "tet-cantilever": bench(TetBenchmark, "cantilever", cells=(20, 2, 2)),
        "cable-cantilever": bench(CableBenchmark, "cantilever"),
        "cloth-patch": bench(ClothBenchmark, "patch"),
        "actor-coupling": traced("actor-coupling"),
        "single-cube": traced("single-cube-r2"),
        "multi-tet": traced("multi-e1-off"),
        "self-collision": self_collision,
        "cloth-and-cable-contact": cloth_and_cable_contact,
        "tet-contact": tet_contact,
        "restart": restart,
        "recording-measure": measured,
    }


# Two groups, so each test stays within the unit time budget (stage TT, PRD section 3).
MATERIAL_SCENES = ("tet-cantilever", "cable-cantilever", "cloth-patch", "actor-coupling", "single-cube", "multi-tet")
CONTACT_SCENES = ("self-collision", "cloth-and-cable-contact", "tet-contact", "restart", "recording-measure")


def leftovers(device, graph, names):
    """{scene: (Warp arrays created for it that outlive it without the cyclic collector, arrays created, error)} for
    the named scenes; a scene that fails to build or step (or whose precondition fails) reports its error and the
    others still run."""
    scenes = _scenes(device, graph)
    result = {}
    for name in names:
        build = scenes[name]
        try:
            holder, advance = build()
            advance()
            del holder, advance
        except Exception as error:  # reported per scene; the test fails on it
            result[name] = (None, None, f"{type(error).__name__}: {error}")
            continue
        gc.collect()
        gc.disable()
        try:
            before = _live_arrays()
            holder, advance = build()
            for _ in range(2):
                advance()
            wp.synchronize_device(device)
            created = [weakref.ref(a) for key, a in _live_arrays().items() if key not in before]
            del holder, advance, before
            result[name] = (sum(ref() is not None for ref in created), len(created), None)
        except Exception as error:  # reported per scene; the test fails on it
            result[name] = (None, None, f"{type(error).__name__}: {error}")
        finally:
            gc.enable()
            gc.collect()
    return result


class TestMonolithicOwnerReferences(unittest.TestCase):
    def test_owned_objects_name_a_dropped_owner(self):
        """The problem, the objective's own contact batch and the cable material surface refer to their owners weakly
        and name an owner that no longer exists; a standalone batch keeps its objective alive."""
        from newton._src.solvers.monolithic.contact_batch import _ContactBatch  # noqa: PLC0415
        from scripts.monolithic_reference.cable_benchmarks import CableBenchmark  # noqa: PLC0415

        run = CableBenchmark("cantilever", device="cpu", pcg_mode="production", precision="fp32")
        run.step()
        solver = run.solver
        problem, objective = solver._problem, solver._contact
        batch = objective._batch
        surface = batch.material_surface
        self.assertIsNotNone(surface)
        self.assertIs(problem.solver, solver)
        self.assertIs(batch.contact, objective)
        self.assertIs(surface.batch, batch)
        standalone = _ContactBatch(objective, batch_capacity=objective.count, capacity=None)
        # Frames a first-use import keeps until a collection must not hold the scene; nothing is dropped yet.
        gc.collect()
        gc.disable()
        try:
            del run, solver, objective
            with self.assertRaisesRegex(RuntimeError, "SolverMonolithic that owns this nonlinear problem"):
                _ = problem.solver
            # The problem's producers own the objective; without them the standalone batch keeps it alive.
            del problem
            self.assertIs(standalone.contact, batch.contact)
            del standalone
            with self.assertRaisesRegex(RuntimeError, "contact objective that owns this contact batch"):
                _ = batch.contact
            del batch
            with self.assertRaisesRegex(RuntimeError, "contact batch that owns this material surface"):
                _ = surface.batch
        finally:
            gc.enable()


class TestMonolithicSolverLifetime(unittest.TestCase):
    def test_scene_groups_cover_every_scene(self):
        self.assertEqual(sorted(MATERIAL_SCENES + CONTACT_SCENES), sorted(_scenes("cpu", False)))

    def check(self, device, graph, names):
        report = leftovers(device, graph, names)
        self.assertEqual(sorted(report), sorted(names))
        for name, (alive, created, error) in report.items():
            with self.subTest(name):
                self.assertIsNone(error, f"the {name} scene did not build and step as intended")
                self.assertGreater(created, 0)
                self.assertEqual(alive, 0, f"{alive} of {created} arrays outlive the dropped {name} scene")

    def test_dropped_material_scenes_free_their_arrays_cpu(self):
        self.check("cpu", graph=False, names=MATERIAL_SCENES)

    def test_dropped_contact_scenes_free_their_arrays_cpu(self):
        self.check("cpu", graph=False, names=CONTACT_SCENES)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_dropped_material_scenes_free_their_arrays_cuda(self):
        self.check("cuda:0", graph=True, names=MATERIAL_SCENES)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_dropped_contact_scenes_free_their_arrays_cuda(self):
        self.check("cuda:0", graph=True, names=CONTACT_SCENES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
