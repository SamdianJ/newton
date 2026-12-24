# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P10b breakdown and nsys analysis: scope binding, per-scope read counts, per-step summary and GPU busy union."""

import sqlite3
import tempfile
import types
import unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import warp as wp

from scripts.monolithic_reference import perf_breakdown, perf_nsys


class FakeProfiler:
    def __init__(self):
        self.stack, self.names = [], []

    @contextmanager
    def scope(self, name):
        self.names.append(name)
        self.stack.append({"name": name})
        try:
            yield
        finally:
            self.stack.pop()


class FakeProblem:
    def evaluate(self, state, dt, *, build_tangent, iterate=None):
        return build_tangent

    def refresh(self):
        return "refreshed"


class TestPerfBreakdown(unittest.TestCase):
    def test_missing_scope_raises(self):
        solver = types.SimpleNamespace(_problem=FakeProblem())
        with self.assertRaisesRegex(AttributeError, "problem.assess does not exist"):
            perf_breakdown.scope_patches(solver, [["problem", "assess", "assess"]], FakeProfiler(), Counter())

    def test_evaluate_is_split_by_iterate(self):
        """The evaluation of an iterate builds tangents; one of a trial may, and still counts as a trial's."""
        problem, profiler, calls = FakeProblem(), FakeProfiler(), Counter()
        solver = types.SimpleNamespace(_problem=problem)
        scopes = [["problem", "evaluate", "evaluate.tangent|evaluate.residual"], ["problem", "refresh", "refresh"]]
        patches = perf_breakdown.scope_patches(solver, scopes, profiler, calls)
        for p in patches:
            p.start()
        try:
            self.assertTrue(problem.evaluate(None, 0.1, build_tangent=True))
            self.assertFalse(problem.evaluate(None, 0.1, build_tangent=False))
            self.assertTrue(problem.evaluate(None, 0.1, build_tangent=True, iterate=False))
            self.assertTrue(problem.evaluate(None, 0.1, build_tangent=True, iterate=True))
            self.assertEqual(problem.refresh(), "refreshed")
        finally:
            for p in patches:
                p.stop()
        self.assertEqual(calls, Counter({"evaluate.tangent": 2, "evaluate.residual": 2, "refresh": 1}))
        residual, tangent = "evaluate.residual", "evaluate.tangent"
        self.assertEqual(profiler.names, [tangent, residual, residual, tangent, "refresh"])

    def test_reads_counted_per_scope_on_device_arrays_only(self):
        profiler, reads = FakeProfiler(), Counter()
        cuda = types.SimpleNamespace(device=types.SimpleNamespace(is_cuda=True))
        cpu = types.SimpleNamespace(device=types.SimpleNamespace(is_cuda=False))
        with patch.object(wp.array, "numpy", lambda self: "values"), patch.object(wp, "copy", lambda d, s: "copied"):
            patches = perf_breakdown.read_counter(profiler, reads)
            for p in patches:
                p.start()
            try:
                wp.array.numpy(cuda)  # outside any scope: not a step read
                with profiler.scope("assess"):
                    wp.array.numpy(cuda)
                    wp.array.numpy(cpu)
                    wp.copy(cpu, cuda)  # a staged device-to-host copy is a read too
                    wp.copy(cuda, cuda)
                    with profiler.scope("domain"):
                        self.assertEqual(wp.array.numpy(cuda), "values")
            finally:
                for p in reversed(patches):
                    p.stop()
        self.assertEqual(reads, Counter({"assess": 2, "domain": 1}))

    def test_summary_per_step(self):
        modules = {
            "step": {"calls": 4, "host_ms": {"inclusive": 100.0, "self": 20.0}, "gpu_interval_ms": {"self": 18.0}},
            "assemble": {"calls": 8, "host_ms": {"inclusive": 40.0, "self": 10.0}},
        }
        rows = [{"newton": n, "pcg": 10 * n, "trials": n, "assemblies": n + 2} for n in (1, 2, 1, 2)]
        result = {
            "modules": modules,
            "rows": rows,
            "seconds": 0.2,
            "reads": {"assess": 8},
            "calls": {"assess": 8},
            "captures": 0,
        }
        summary = perf_breakdown.summarize("w", {"total_seconds": 0.1, "median_ms": 24.0}, result, 4)
        self.assertAlmostEqual(summary["uninstrumented_ms_per_step"], 25.0)
        self.assertAlmostEqual(summary["phases"]["step"]["inclusive_ms"], 25.0)
        self.assertAlmostEqual(summary["phases"]["assemble"]["calls"], 2.0)
        self.assertAlmostEqual(summary["assemblies_per_step"], 3.5)
        self.assertAlmostEqual(summary["reads_per_step"]["total"], 2.0)


class TestPerfNsys(unittest.TestCase):
    def test_union(self):
        self.assertAlmostEqual(
            perf_nsys.union_ms([(0, 2_000_000), (1_000_000, 3_000_000), (5_000_000, 6_000_000)]), 4.0
        )
        self.assertEqual(perf_nsys.union_ms([]), 0.0)

    def test_analyze_synthetic_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.sqlite"
            db = sqlite3.connect(path)
            db.execute("create table StringIds (id integer, value text)")
            db.executemany(
                "insert into StringIds values (?, ?)",
                [(1, "cudaGraphLaunch_v10000"), (2, "cuLaunchKernel"), (3, "cudaMemcpyAsync")],
            )
            db.execute("create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, nameId int)")
            db.executemany(
                "insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, ?)",
                [(0, 1, 1), (2, 3, 1), (4, 5, 2), (6, 10_000_000, 3)],
            )
            db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int)")
            db.executemany(
                "insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?)", [(0, 2_000_000), (1_000_000, 3_000_000)]
            )
            db.execute("create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start int, end int)")
            db.execute("insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values (4000000, 5000000)")
            db.execute("create table CUPTI_ACTIVITY_KIND_MEMCPY (start int, end int, copyKind int)")
            db.executemany(
                "insert into CUPTI_ACTIVITY_KIND_MEMCPY values (?, ?, ?)",
                [(6_000_000, 6_500_000, 2), (7_000_000, 7_100_000, 1), (20_000_000, 21_000_000, 2)],
            )
            db.commit()
            db.close()
            result = perf_nsys.analyze(path, steps=2)
        self.assertAlmostEqual(result["gpu_busy_ms"], 4.6)
        self.assertAlmostEqual(result["gpu_busy_fraction"], 0.46)
        self.assertEqual(result["d2h_per_step"], 0.5)
        self.assertEqual(result["graph_launches_per_step"], 1.0)
        self.assertEqual(result["kernel_launches_per_step"], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
