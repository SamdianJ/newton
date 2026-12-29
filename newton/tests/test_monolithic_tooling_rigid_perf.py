# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tools of spike S-008 (rigid contact cost): trace records of the published contact pairs and pool counts, the
rigid and pr trace scenes, the ``rigid`` timing kind and the cost breakdown's refusals. CPU only."""

import copy
import hashlib
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from newton.tests.test_monolithic_tooling_perf_acceptance import (
    B_HEAD,
    CPU_LIMITS,
    PR_CASES,
    PR_PATH,
    QUICK,
    QUICK_PATH,
    sample,
)
from scripts.monolithic_reference import cloth_perf_cases, perf_sample, rigid_cost_breakdown, rigid_perf_cases
from scripts.monolithic_reference import perf_acceptance as pa
from scripts.monolithic_reference import tet_bitwise_trace as trace

PAIRS = [
    {"kind": "A-shape", "source": 0, "target": 1, "world_wrench": ((0.0, 0.0, 1.5), (0.25, -0.5, 0.0))},
    {"kind": "A-shape", "source": 0, "target": -1, "world_wrench": ((0.0, 0.0, 2.0), (0.0, 0.0, 0.0))},
]


def record(**fields):
    base = {"state": "s", "forces": "f", "stats": {"status": "ok"}, "pairs": "p", "pool": "{}", "error": None}
    return {**base, **fields}


def report(*records):
    return {"scenes": {"rigid-box-drop/cpu/fp64": {"status": "TRACED", "records": list(records)}}}


class TestPairRecords(unittest.TestCase):
    def test_pairs_digest_sees_one_bit_and_the_sign_of_zero(self):
        reference = trace.pairs_digest(PAIRS)
        flipped = copy.deepcopy(PAIRS)
        flipped[0]["world_wrench"] = ((0.0, 0.0, np.nextafter(1.5, 2.0)), flipped[0]["world_wrench"][1])
        self.assertNotEqual(trace.pairs_digest(flipped), reference)
        signed = copy.deepcopy(PAIRS)
        signed[1]["world_wrench"] = ((0.0, 0.0, 2.0), (-0.0, 0.0, 0.0))
        self.assertNotEqual(trace.pairs_digest(signed), reference)
        # The published order of the pairs is part of the record; the order of a dictionary's keys is not.
        self.assertNotEqual(trace.pairs_digest(PAIRS[::-1]), reference)
        reordered = [dict(reversed(list(p.items()))) for p in PAIRS]
        self.assertEqual(trace.pairs_digest(reordered), reference)
        # Exact values in another container type (numpy scalars, arrays, a read-only sequence) give the same digest.
        typed = [dict(p, source=np.int32(p["source"]), world_wrench=np.array(p["world_wrench"])) for p in PAIRS]
        self.assertEqual(trace.pairs_digest(tuple(typed)), reference)
        with self.assertRaisesRegex(TypeError, "no exact JSON form for a object"):
            trace.pairs_digest([{"bad": object()}])

    def test_compare_lists_candidate_counts_and_compares_pairs_and_pool(self):
        a = report(record(diagnostics={"candidates": 36, "refreshes": 2}))
        b = report(record(diagnostics={"candidates": 12, "refreshes": 2}))
        verdict = trace.compare(a, b)["rigid-box-drop/cpu/fp64"]
        self.assertEqual(verdict["verdict"], "IDENTICAL")
        self.assertEqual(verdict["candidates"]["a"]["mean"], 36.0)
        self.assertEqual(verdict["candidates"]["b"]["max"], 12)
        for field in ("pairs", "pool"):
            changed = report(record(**{field: "other"}))
            verdict = trace.compare(a, changed)["rigid-box-drop/cpu/fp64"]
            self.assertEqual((verdict["verdict"], verdict["fields"]), ("DIFFERENT", [field]))
            self.assertNotIn("stopped_at_rollback", verdict)

    def test_compare_names_the_step_where_a_trace_ended_early(self):
        """The verdict of traces that end at a rolled-back step covers no step after it, and says so."""
        a, whole = report(record()), report(record())
        a["scenes"]["rigid-box-drop/cpu/fp64"]["stopped_at_rollback"] = 1
        for b, ends in ((a, {"a": 1, "b": 1}), (whole, {"a": 1, "b": None})):
            self.assertEqual(trace.compare(a, b)["rigid-box-drop/cpu/fp64"]["stopped_at_rollback"], ends)


class TestRigidTraceScenes(unittest.TestCase):
    def test_rigid_scene_traces_bitwise_and_records_contact(self):
        a = trace.trace(["rigid-ball-ramp"], 2, ["cpu"])
        b = trace.trace(["rigid-ball-ramp"], 2, ["cpu"])
        entry = a["scenes"]["rigid-ball-ramp/cpu/fp64"]
        self.assertEqual(entry["status"], "TRACED")
        self.assertEqual(a["scenes"]["rigid-ball-ramp/cuda:0/fp32"]["status"], "NOT_RUN")
        last = entry["records"][-1]
        self.assertGreater(json.loads(last["pool"])["admitted"], 0)
        self.assertNotEqual(last["pairs"], trace.pairs_digest([]))
        self.assertEqual(trace.compare(a, b)["rigid-ball-ramp/cpu/fp64"]["verdict"], "IDENTICAL")

    def test_mesh_scenes_are_not_applicable_on_cpu(self):
        result = trace.trace(["rigid-mixed-drop"], 1, ["cpu"])
        self.assertEqual(result["scenes"]["rigid-mixed-drop/cpu/fp64"]["status"], "NOT_APPLICABLE")
        self.assertTrue(rigid_perf_cases.needs_cuda("mixed-drop"))
        self.assertTrue(rigid_perf_cases.needs_cuda("box-drop-refine10"))
        self.assertFalse(rigid_perf_cases.needs_cuda("box-drop"))

    def test_a_rigid_trace_ends_at_the_first_rollback(self):
        stats = [types.SimpleNamespace(rolled_back=i == 1, variational={}) for i in range(4)]
        solver = types.SimpleNamespace(last_stats=stats[0])

        def advance():
            solver.last_stats = stats.pop(0)

        factory = lambda device, precision, graph: (solver, types.SimpleNamespace(), advance)  # noqa: E731
        with (
            patch.dict(trace.SCENES, {"rigid-box-drop": (factory, "rigid-analytic")}),
            patch.object(trace, "step_record", lambda solver, state: {"state": "s"}),
            patch.object(trace, "state_array_names", lambda state: []),
        ):
            entry = trace.trace(["rigid-box-drop"], 4, ["cpu"])["scenes"]["rigid-box-drop/cpu/fp64"]
        self.assertEqual((entry["status"], entry["stopped_at_rollback"], len(entry["records"])), ("TRACED", 2, 2))

    def test_pr_case_records_every_solver_step(self):
        from scripts.monolithic_reference import run_pr_e2e  # noqa: PLC0415

        def run_case(case, output, *, device, manifest_sha256, solvers=1):
            for _ in range(solvers):
                run = rigid_perf_cases.build("box-drop", "cpu", "fp64", graph=False)
                for _ in range(3):
                    run.step()
            return {"status": "PASS"}

        with patch.object(run_pr_e2e, "run_case", run_case):
            entry = trace.trace_pr_case("rigid-stack-short", "cpu", "fp32")
        self.assertEqual((entry["status"], entry["solvers"], len(entry["records"])), ("TRACED", 1, 3))
        self.assertTrue(all(r["error"] is None and "pairs" in r for r in entry["records"]))
        with patch.object(run_pr_e2e, "run_case", lambda *a, **k: run_case(*a, **k, solvers=2)):
            entry = trace.trace_pr_case("rigid-stack-short", "cpu", "fp32")
        self.assertEqual(entry["status"], "ERROR")
        self.assertIn("stepped 2 solvers", entry["error"])
        with self.assertRaisesRegex(ValueError, "frozen in fp32, not fp64"):
            trace.trace_pr_case("rigid-stack-short", "cpu", "fp64")


class TestRigidTiming(unittest.TestCase):
    def test_rigid_kind_times_a_completed_window(self):
        item = {"kind": "rigid", "case": "box-drop", "precision": "fp64", "steps": 3, "device": "cpu"}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(perf_sample, "gpu_state", lambda: {"other_compute_apps": []}),
        ):
            m = perf_sample.run_rigid(item, Path(folder), 0.0, [])
            with self.assertRaisesRegex(ValueError, "241 steps, the case has 1 to 240"):
                perf_sample.run_rigid(dict(item, steps=241), Path(folder), 0.0, [])
        self.assertEqual((m["expected_steps"], m["warmup_steps"], m["steps"]), (3, 3, 3))
        self.assertEqual(m["gates"], {"warmup": "PASS", "measured": "PASS", "status": "PASS"})
        self.assertEqual(m["counts"], {"stopped_steps": 0, "hard_failures": 0})
        self.assertEqual((m["precision"], m["graph"], m["device"]), ("fp64", False, "cpu"))
        self.assertEqual(len(m["boundaries"]), 4)
        self.assertTrue(all(s > 0 for s in m["step_seconds"]))
        self.assertIsInstance(m["captures"], int)

    def test_judge_refuses_a_rigid_sample_from_a_dirty_tree_or_another_fixture(self):
        fixture = Path(rigid_perf_cases.__file__).with_name("fixtures") / pa.RIGID_FIXTURE
        files = {QUICK_PATH: QUICK, PR_PATH: PR_CASES, f"{pa.FIXTURES}/{pa.RIGID_FIXTURE}": fixture.read_bytes()}
        spec = {"kind": "rigid", "case": "box-drop", "precision": "fp32", "steps": 10}
        run = {"checkouts": {"B": {"path": "/ckB", "head": B_HEAD}}, "tools": {"perf_sample": None}, "caches": {}}
        protocol = {"cpu_contention": CPU_LIMITS}

        def judge(mutate):
            s = sample(spec, "B", B_HEAD, 1.0, 1, "/cacheB")
            run["tools"]["perf_sample"] = s["identity"]["tool_sha256"]
            s["identity"]["rigid_fixture_sha256"] = hashlib.sha256(fixture.read_bytes()).hexdigest()
            s["measurement"]["counts"] = {"stopped_steps": 0, "hard_failures": 0}
            mutate(s)
            findings = pa.Findings()
            with patch.object(pa, "committed", files.get):
                pa.check_sample(s, {"before": [], "after": []}, spec, "B", run, protocol, findings, "w")
            return findings.items["REFUSED"]

        self.assertEqual(judge(lambda s: None), [])
        dirty = judge(lambda s: s["identity"].update(checkout_status=" M newton/x.py"))
        self.assertTrue(any("dirty checkout" in m for m in dirty))
        other = judge(lambda s: s["identity"].update(rigid_fixture_sha256="0" * 64))
        self.assertTrue(any("rigid_drop_scenes_v1.json differs" in m for m in other))


class TestClothTiming(unittest.TestCase):
    """The ``cloth`` timing kind of stage P13: the same window logic on ``cloth_perf_cases``."""

    def test_cloth_kind_times_a_completed_window(self):
        item = {"kind": "cloth", "case": "stack-small", "precision": "fp64", "steps": 2, "device": "cpu"}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(perf_sample, "gpu_state", lambda: {"other_compute_apps": []}),
        ):
            with self.assertRaisesRegex(ValueError, "stack-small is not one of the timed cases"):
                perf_sample.run_cloth(item, Path(folder), 0.0, [])
            with patch.object(cloth_perf_cases, "TIMED", ("stack-small",)):
                m = perf_sample.run_cloth(item, Path(folder), 0.0, [])
        self.assertEqual((m["expected_steps"], m["warmup_steps"], m["steps"]), (2, 2, 2))
        self.assertEqual(m["gates"], {"warmup": "PASS", "measured": "PASS", "status": "PASS"})
        self.assertEqual((m["precision"], m["graph"], m["pcg_mode"]), ("fp64", False, "production"))
        self.assertEqual(len(m["boundaries"]), 4)

    def test_window_restarts_from_the_same_state(self):
        run = cloth_perf_cases.build("stack-small", "cpu", "fp64", False)
        run.step()
        first = run.state.particle_q.numpy().copy()
        run.reset()
        run.step()
        np.testing.assert_array_equal(run.state.particle_q.numpy(), first)
        self.assertEqual(run.steps, cloth_perf_cases.default_steps("stack-small"))

    def test_judge_refuses_a_cloth_sample_with_another_recipe(self):
        folder = cloth_perf_cases.FIXTURES
        names = cloth_perf_cases.fixtures("stack-sphere")
        files = {QUICK_PATH: QUICK, PR_PATH: PR_CASES}
        files.update({f"{pa.FIXTURES}/{name}": (folder / name).read_bytes() for name in names})
        spec = {"kind": "cloth", "case": "stack-sphere", "precision": "fp32", "steps": 10}
        run = {"checkouts": {"B": {"path": "/ckB", "head": B_HEAD}}, "tools": {}, "caches": {}}

        def judge(recorded):
            s = sample(spec, "B", B_HEAD, 1.0, 1, "/cacheB")
            run["tools"]["perf_sample"] = s["identity"]["tool_sha256"]
            s["identity"]["cloth_fixture_sha256"] = recorded
            s["measurement"]["counts"] = {"stopped_steps": 13, "hard_failures": 0}
            findings = pa.Findings()
            with patch.object(pa, "committed", files.get):
                pa.check_sample(
                    s, {"before": [], "after": []}, spec, "B", run, {"cpu_contention": CPU_LIMITS}, findings, "w"
                )
            return findings.items["REFUSED"]

        recorded = perf_sample.cloth_fixtures()
        self.assertLessEqual(set(names), set(recorded))
        self.assertEqual(judge(recorded), [])
        for name in names:
            refused = judge({**recorded, name: "0" * 64})
            self.assertEqual(len(refused), 1)
            self.assertIn(f"{name} differs", refused[0])
        self.assertEqual(len(judge(None)), 2)


class TestRigidCostBreakdown(unittest.TestCase):
    def test_refuses_a_dirty_tree_and_a_foreign_newton(self):
        import newton  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out"
            with (
                patch.object(rigid_cost_breakdown, "checkout_status", lambda: " M newton/x.py"),
                self.assertRaisesRegex(RuntimeError, "Commit the tested checkout first"),
            ):
                rigid_cost_breakdown.main(["box-drop", "--output", str(output)])
            with (
                patch.object(rigid_cost_breakdown, "checkout_status", lambda: ""),
                patch.object(newton, "__file__", "/elsewhere/newton/__init__.py"),
                self.assertRaisesRegex(RuntimeError, "does not belong to the tested worktree"),
            ):
                rigid_cost_breakdown.main(["box-drop", "--output", str(output)])
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
