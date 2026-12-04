# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A dropped Monolithic solver frees its device memory at once, without waiting for the cyclic garbage collector.

A solver held in a reference cycle keeps every array it owns until Python's cyclic collector runs, and that
collector is triggered by Python object allocations, not by device memory. A process that builds solvers one after
another (tests, runners, RL environments rebuilt per episode) then accumulates device memory: in stage TT, a trace
of the quick windows grew to 11.6 GB on a 12 GB GPU and ran out, while with a collection between cases it peaked at
5.5 GB. Each case below builds a scene, steps it, drops it with the cyclic collector disabled, and requires every
Warp array created for it to be gone.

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
        solver = make_solver(two_branch_tree(device, gap=2e-3, rate=0.5), precision="fp32", contact_factor_capacity=64)
        state, control = solver.create_state(dt=1e-3), solver.create_control()
        return (solver, state, control), lambda: solver.step(state, state, control, dt=1e-3)

    return {
        "tet-cantilever": bench(TetBenchmark, "cantilever", cells=(20, 2, 2)),
        "cable-cantilever": bench(CableBenchmark, "cantilever"),
        "cloth-patch": bench(ClothBenchmark, "patch"),
        "actor-coupling": traced("actor-coupling"),
        "single-cube": traced("single-cube-r2"),
        "multi-tet": traced("multi-e1-off"),
        "self-collision": self_collision,
    }


def leftovers(device, graph):
    """{scene: number of Warp arrays created for it that outlive it without the cyclic collector}."""
    result = {}
    for name, build in _scenes(device, graph).items():
        holder, advance = build()
        advance()
        del holder, advance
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
            result[name] = (sum(ref() is not None for ref in created), len(created))
        finally:
            gc.enable()
            gc.collect()
    return result


class TestMonolithicSolverLifetime(unittest.TestCase):
    def check(self, device, graph):
        report = leftovers(device, graph)
        for name, (alive, created) in report.items():
            with self.subTest(name):
                self.assertGreater(created, 0)
                self.assertEqual(alive, 0, f"{alive} of {created} arrays outlive the dropped {name} scene")

    def test_dropped_solver_frees_its_arrays_cpu(self):
        self.check("cpu", graph=False)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_dropped_solver_frees_its_arrays_cuda(self):
        self.check("cuda:0", graph=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
