# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""feature_verdict: each runner's or judge's result becomes one feature-verdict/1 record; only a physical PASS with
every gate passed is PASS, a failed gate or incomplete run is FAIL, anything else is ERROR."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from scripts.monolithic_reference import feature_verdict as fv


class TestFeatureVerdict(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def read(self, family, data):
        path = Path(self.folder.name) / "result.json"
        path.write_text(json.dumps(data))
        return fv.verdict(family, path)

    def assertVerdict(self, record, status, gates):
        self.assertEqual(record["schema"], "feature-verdict/1")
        self.assertEqual(record["status"], status, record["reason"])
        self.assertEqual({name: gate["passed"] for name, gate in record["gates"].items()}, gates)

    def test_criteria_families(self):
        gates = {
            "hard_failures": {"value": 0, "limit": 0, "pass": True},
            "min_det_f": {"value": 0.2, "limit": 0.1, "pass": True},
        }
        for family in ("tet-criteria", "cable-criteria"):
            with self.subTest(family):
                record = self.read(family, {"verdict": "PASS", "run_status": "COMPLETE", "gates": gates})
                self.assertVerdict(record, "PASS", {"complete": True, "hard_failures": True, "min_det_f": True})
                self.assertEqual(record["gates"]["min_det_f"], {"passed": True, "value": 0.2, "limit": 0.1})
                failed = {**gates, "min_det_f": {"value": 0.05, "limit": 0.1, "pass": False}}
                record = self.read(family, {"verdict": "FAIL", "run_status": "COMPLETE", "gates": failed})
                self.assertVerdict(record, "FAIL", {"complete": True, "hard_failures": True, "min_det_f": False})
                record = self.read(family, {"verdict": "PARTIAL", "run_status": "PARTIAL", "gates": gates})
                self.assertVerdict(record, "FAIL", {"complete": False, "hard_failures": True, "min_det_f": True})
                # A hard failure is a FAIL verdict, not a complete run (P9e E1 publishes 530 of 2000 steps).
                record = self.read(family, {"verdict": "FAIL", "run_status": "HARD_FAILURE", "gates": failed})
                self.assertVerdict(record, "FAIL", {"complete": False, "hard_failures": True, "min_det_f": False})
                self.assertEqual(record["gates"]["complete"]["value"], "HARD_FAILURE")
                passing = {"verdict": "PASS", "gates": gates}  # no run status: not shown complete
                self.assertEqual(self.read(family, passing)["status"], "FAIL")
                for other in ("DIRTY_SOURCE", "PASS_ON_DRAFT_GATES", "NOT_FROZEN_RECIPE", "BROKEN_RECORD", None):
                    data = {"verdict": other, "run_status": "COMPLETE", "gates": gates}
                    self.assertEqual(self.read(family, data)["status"], "ERROR")

    def test_cloth_runners_are_told_apart(self):
        """The strips, the swing and the clamps write the same layout: each family reads only the schema of its own
        runner."""
        schemas = {"cloth-strips": "cloth-strips/2", "cloth-swing": "cloth-swing/1", "cloth-clamp": "cloth-clamp/1"}
        gates = {"hard_failures": {"value": 0, "limit": 0, "pass": True}}
        for family, own in schemas.items():
            for schema in (*schemas.values(), None):
                data = {"schema": schema, "verdict": "PASS", "run_status": "COMPLETE", "gates": gates}
                record = self.read(family, data)
                self.assertEqual(record["status"], "PASS" if schema == own else "ERROR", (family, schema))
                self.assertNotIn("negative_control", record)
            noted = self.read(family, {**data, "schema": own, "negative_control": "not part of this verdict"})
            self.assertEqual((noted["status"], noted["negative_control"]), ("PASS", "not part of this verdict"))

    def test_tet_missing_and_not_applicable_gates(self):
        """A gate the record cannot support fails, as the tet judge counts it (the accepted P9e E1 record lists
        force_balance and energy_nonincrease there); a gate the scene does not have is left out of a PASS."""
        data = {
            "verdict": "FAIL",
            "run_status": "HARD_FAILURE",
            "gates": {"hard_failures": {"value": 1, "limit": 0, "pass": False}},
            "missing_gates": {"force_balance": "after the hard failure", "energy_nonincrease": "law not bound"},
        }
        record = self.read("tet-criteria", data)
        expected = {"complete": False, "hard_failures": False, "force_balance": False, "energy_nonincrease": False}
        self.assertVerdict(record, "FAIL", expected)
        self.assertEqual(record["gates"]["force_balance"]["value"], "NOT_AVAILABLE")
        data = {"verdict": "PASS", "run_status": "COMPLETE", "gates": {"force_balance": {"status": "NOT_APPLICABLE"}}}
        self.assertVerdict(self.read("tet-criteria", data), "PASS", {"complete": True})

    def test_floating_checks(self):
        checks = [
            {"name": "penetration.self", "value": 0.003, "limit": 0.0008, "op": "<=", "result": "FAIL"},
            {"name": "hard_failures", "value": 0, "limit": 0, "op": "<=", "result": "PASS"},
            {"name": "negative_control.self", "value": None, "limit": 0.0008, "op": ">", "result": "NOT_RUN"},
        ]
        record = self.read("floating-verdict", {"verdict": "FAIL", "checks": checks})
        self.assertVerdict(
            record, "FAIL", {"penetration.self": False, "hard_failures": True, "negative_control.self": None}
        )
        self.assertEqual(record["gates"]["penetration.self"]["limit"], 0.0008)
        passing = [dict(c, result="PASS") for c in checks]
        self.assertEqual(self.read("floating-verdict", {"verdict": "PASS", "checks": passing})["status"], "PASS")
        for other in ("DIAGNOSTIC", "NOT_RUN"):
            self.assertEqual(self.read("floating-verdict", {"verdict": other, "checks": passing})["status"], "ERROR")

    def test_friction_verdict(self):
        """friction_criteria writes the floating layout: only its PASS is a pass (P9f E1 lock fails one check)."""
        checks = [
            {"name": "steps.window_complete", "value": True, "op": "==", "limit": True, "result": "PASS"},
            {"name": "steps.stopped_fraction", "value": 0.892, "op": "<=", "limit": 0.8, "result": "FAIL"},
        ]
        record = self.read("friction-verdict", {"verdict": "FAIL", "checks": checks, "run": {"source_sha": "d" * 40}})
        self.assertVerdict(record, "FAIL", {"steps.window_complete": True, "steps.stopped_fraction": False})
        self.assertEqual(record["run"], {"source_sha": "d" * 40})
        passing = [dict(c, result="PASS") for c in checks]
        self.assertEqual(self.read("friction-verdict", {"verdict": "PASS", "checks": passing})["status"], "PASS")
        for other in ("DIAGNOSTIC", "NOT_RUN", "REFUSED"):
            self.assertEqual(self.read("friction-verdict", {"verdict": other, "checks": passing})["status"], "ERROR")

    def test_admittance_summary(self):
        gates = {"complete": True, "penetration": True, "release": True}
        self.assertVerdict(self.read("admittance-summary", {"passed": True, "gates": gates}), "PASS", gates)
        failed = {**gates, "release": False}
        self.assertVerdict(self.read("admittance-summary", {"passed": False, "gates": failed}), "FAIL", failed)
        record = self.read("admittance-summary", {"passed": True, "gates": failed})
        self.assertEqual(record["status"], "FAIL")  # passed=True with a failed gate is not a pass
        identity = {"passed": False, "physical_status": "NOT_RUN", "gates": {}, "failure": "dirty tree"}
        self.assertEqual(self.read("admittance-summary", identity)["status"], "ERROR")
        self.assertEqual(self.read("admittance-summary", {"passed": True, "gates": {}})["status"], "ERROR")
        # A source or asset change during the run is not a physical result, even with every gate passed.
        for change in ({"source_unchanged": False}, {"identity_unchanged": False}, {"identity_error": "hash differs"}):
            with self.subTest(change):
                record = self.read("admittance-summary", {"passed": False, "gates": gates, **change})
                self.assertEqual(record["status"], "ERROR")

    def test_cloth_observation_gates_completion_and_hard_failures(self):
        """User D2: the observation-only cloth E2E passes on completing with no hard failure; STOPPED does not fail."""
        counts = {"CONVERGED": 615, "STOPPED_ACCEPTED": 135, "HARD_FAILURE": 0}
        complete = {"status": "COMPLETE", "published_steps": 750, "planned_steps": 750, "publication_counts": counts}
        self.assertVerdict(self.read("cloth-observation", complete), "PASS", {"complete": True, "hard_failures": True})
        hard = dict(complete, status="HARD_FAILURE", error="RuntimeError: x", published_steps=300)
        hard["publication_counts"] = {**counts, "HARD_FAILURE": 1}
        self.assertVerdict(self.read("cloth-observation", hard), "FAIL", {"complete": False, "hard_failures": False})
        partial = dict(complete, status="PARTIAL", published_steps=600)
        self.assertVerdict(self.read("cloth-observation", partial), "FAIL", {"complete": False, "hard_failures": True})
        self.assertEqual(self.read("cloth-observation", dict(complete, status="RUNNING"))["status"], "ERROR")

    def test_run_identity_from_each_family_layout(self):
        """The run identity comes from top-level keys, a floating verdict's nested run, or a cloth manifest."""
        floating = {
            "verdict": "PASS",
            "checks": [],
            "run": {"source_sha": "f" * 40, "precision": "fp32", "device": "cuda:0"},
        }
        self.assertEqual(
            self.read("floating-verdict", floating)["run"],
            {"source_sha": "f" * 40, "precision": "fp32", "device": "cuda:0"},
        )
        manifest = {"source_sha": "c" * 40, "device": "cuda:0", "arguments": {"precision": "fp32"}}
        Path(self.folder.name, "manifest.json").write_text(json.dumps(manifest))
        cloth = {
            "status": "COMPLETE",
            "published_steps": 1,
            "planned_steps": 1,
            "publication_counts": {"HARD_FAILURE": 0},
        }
        self.assertEqual(
            self.read("cloth-observation", cloth)["run"],
            {"source_sha": "c" * 40, "precision": "fp32", "device": "cuda:0"},
        )

    def test_run_identity_from_admittance_and_friction_layouts(self):
        """Admittance summaries record the source as `commit`; friction verdicts nest precision and device in
        run.configuration."""
        admittance = {
            "passed": True,
            "gates": {"complete": True},
            "commit": "a" * 40,
            "precision": "fp32",
            "device": "cuda:0",
        }
        self.assertEqual(
            self.read("admittance-summary", admittance)["run"],
            {"source_sha": "a" * 40, "precision": "fp32", "device": "cuda:0"},
        )
        graspit = {**admittance, "source_head": "c" * 40}
        del graspit["commit"]
        self.assertEqual(self.read("admittance-summary", graspit)["run"]["source_sha"], "c" * 40)
        friction = {
            "verdict": "PASS",
            "checks": [],
            "run": {
                "source_sha": "b" * 40,
                "configuration": {"precision": "fp32", "device": "cuda:0", "use_cuda_graph": True},
            },
        }
        self.assertEqual(
            self.read("friction-verdict", friction)["run"],
            {"source_sha": "b" * 40, "precision": "fp32", "device": "cuda:0"},
        )

    def test_a_result_of_another_source_precision_or_device_is_an_error(self):
        """TT stage pre-review: the run identity was copied but never checked, so a runner that fell back to CPU or
        FP64, or a stale result of another source, still counted as an FP32 CUDA daily PASS."""
        base = {
            "verdict": "PASS",
            "run_status": "COMPLETE",
            "gates": {},
            "source_sha": "a" * 40,
            "precision": "fp32",
            "device": "cuda:0",
        }
        expect = {"source_sha": "a" * 40, "precision": "fp32", "device": "cuda:0"}
        path = Path(self.folder.name) / "criteria.json"
        path.write_text(json.dumps(base))
        self.assertEqual(fv.verdict("cable-criteria", path, expect)["status"], "PASS")
        for change, words in (
            ({"source_sha": "b" * 40}, "source"),
            ({"precision": "fp64"}, "precision"),
            ({"device": "cpu"}, "device"),
        ):
            with self.subTest(change):
                path.write_text(json.dumps({**base, **change}))
                record = fv.verdict("cable-criteria", path, expect)
                self.assertEqual(record["status"], "ERROR")
                self.assertIn(words, record["reason"])
        for missing in ("source_sha", "precision", "device"):
            with self.subTest(missing=missing):
                path.write_text(json.dumps({k: v for k, v in base.items() if k != missing}))
                record = fv.verdict("cable-criteria", path, expect)
                self.assertEqual(record["status"], "ERROR")
                self.assertIn("records no", record["reason"])
        # The family's own ERROR reason stays next to the identity problem (TT pre-review round 2).
        no_source = {k: v for k, v in base.items() if k != "source_sha"}
        path.write_text(json.dumps({**no_source, "verdict": "DIRTY_SOURCE"}))
        record = fv.verdict("cable-criteria", path, expect)
        self.assertEqual(record["status"], "ERROR")
        self.assertIn("DIRTY_SOURCE", record["reason"])
        self.assertIn("records no source", record["reason"])
        failing = {**base, "verdict": "FAIL", "precision": "fp64"}  # a wrong configuration outranks a failed gate
        path.write_text(json.dumps(failing))
        self.assertEqual(fv.verdict("cable-criteria", path, expect)["status"], "ERROR")

    def test_a_result_of_another_preconditioner_is_an_error(self):
        """P10d PR3 review 2: the verdict bound source, precision and device but not the preconditioner, so a
        block Jacobi run judged under an SGS job's name was a PASS."""
        option = {"method": "sgs", "sweeps": 1}
        base = {"verdict": "PASS", "run_status": "COMPLETE", "gates": {}, "source_sha": "a" * 40}
        base.update(precision="fp32", device="cuda:0", preconditioner=option)
        expect = {"source_sha": "a" * 40, "precision": "fp32", "device": "cuda:0", "preconditioner": option}
        path = Path(self.folder.name) / "criteria-E1.json"
        path.write_text(json.dumps(base))
        record = fv.verdict("tet-stress", path, expect)
        self.assertEqual((record["status"], record["run"]["preconditioner"]), ("PASS", option))
        for ran in ({"method": "block_jacobi"}, {"method": "sgs", "sweeps": 2}):
            with self.subTest(ran=ran):
                path.write_text(json.dumps({**base, "preconditioner": ran}))
                record = fv.verdict("tet-stress", path, expect)
                self.assertEqual(record["status"], "ERROR")
                self.assertIn("preconditioner", record["reason"])
                self.assertEqual(fv.verdict("tet-stress", path, {**expect, "preconditioner": None})["status"], "PASS")
        path.write_text(json.dumps({k: v for k, v in base.items() if k != "preconditioner"}))
        self.assertIn("records no preconditioner", fv.verdict("tet-stress", path, expect)["reason"])
        # The command line takes the option as a JSON object and refuses anything else.
        path.write_text(json.dumps({**base, "preconditioner": {"method": "block_jacobi"}}))
        output = Path(self.folder.name) / "verdict.json"
        argv = ["tet-stress", str(path), "--expect-precision", "fp32", "--output", str(output)]
        with mock.patch.object(fv, "checkout_head", return_value="a" * 40):
            for given, status in ((json.dumps(option), "ERROR"), ('{"method": "block_jacobi"}', "PASS")):
                self.assertEqual(fv.main([*argv, "--expect-preconditioner", given]), 0)
                self.assertEqual(json.loads(output.read_text())["status"], status)
            for bad in ("sgs", "[1]", '{"sweeps": 1}'):
                with self.subTest(bad=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    fv.main([*argv, "--expect-preconditioner", bad])

    def test_duplicate_check_names_are_an_error(self):
        """A failing check must not hide behind a passing one of the same name (TT stage pre-review)."""
        checks = [
            {"name": "x", "result": "FAIL", "value": 1, "limit": 0},
            {"name": "x", "result": "PASS", "value": 0, "limit": 0},
        ]
        for family in ("floating-verdict", "friction-verdict"):
            with self.subTest(family):
                record = self.read(family, {"verdict": "FAIL", "checks": checks})
                self.assertEqual(record["status"], "ERROR")
                self.assertIn("twice", record["reason"])

    def test_cloth_complete_needs_every_planned_step(self):
        """COMPLETE with fewer published than planned steps is not complete (TT stage pre-review)."""
        short = {
            "status": "COMPLETE",
            "published_steps": 749,
            "planned_steps": 750,
            "publication_counts": {"HARD_FAILURE": 0},
        }
        self.assertVerdict(self.read("cloth-observation", short), "FAIL", {"complete": False, "hard_failures": True})

    def test_missing_or_unreadable_result_is_an_error(self):
        record = fv.verdict("tet-criteria", Path(self.folder.name) / "absent.json")
        self.assertEqual((record["status"], record["result"]), ("ERROR", None))
        self.assertIn("no readable result", record["reason"])
        self.assertEqual(self.read("cloth-observation", [1, 2])["status"], "ERROR")

    def test_command_line_writes_the_record_and_exits_zero(self):
        result = Path(self.folder.name) / "criteria.json"
        data = {"verdict": "FAIL", "run_status": "COMPLETE", "source_sha": "a" * 40, "precision": "fp32"}
        result.write_text(json.dumps({**data, "gates": {"x": {"value": float("nan"), "pass": False}}}))
        output = Path(self.folder.name) / "out" / "verdict.json"
        saved = fv.checkout_head
        fv.checkout_head = lambda: "a" * 40  # the evaluating checkout is the run's source
        try:
            argv = ["cable-criteria", str(result), "--expect-precision", "fp32", "--output", str(output)]
            self.assertEqual(fv.main(argv), 0)
            record = json.loads(output.read_text())
            self.assertEqual(record["status"], "FAIL")
            fv.checkout_head = lambda: "b" * 40  # a result left by another source
            self.assertEqual(fv.main(argv), 0)
            self.assertEqual(json.loads(output.read_text())["status"], "ERROR")
            fv.checkout_head = lambda: "a" * 40
            self.assertEqual(fv.main([*argv[:2], "--expect-precision", "fp64", "--output", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text())["status"], "ERROR")
        finally:
            fv.checkout_head = saved
        self.assertEqual(fv.main([*argv[:2], "--expect-precision", "fp32", "--output", str(output)]), 0)
        self.assertEqual(json.loads(output.read_text())["status"], "ERROR")  # this checkout's HEAD is not "a" * 40
        fv.checkout_head = lambda: "a" * 40
        try:
            fv.main(argv)
        finally:
            fv.checkout_head = saved
        record = json.loads(output.read_text())
        self.assertEqual(record["status"], "FAIL")
        self.assertEqual(record["evaluator"]["sha256"], fv.EVALUATOR_SHA256)
        self.assertEqual(record["gates"]["x"]["value"], "nan")
        self.assertEqual(len(record["result"]["sha256"]), 64)
        self.assertEqual(record["run"], {"source_sha": "a" * 40, "precision": "fp32", "run_status": "COMPLETE"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
