# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""check_test_budget reports unit tests over budget, slow tests that became fast, and slow tests no junit ran."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.monolithic_reference import check_test_budget, test_tiers

JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="newton-tests">
  <testcase classname="TestA" name="test_fast_cpu" time="2.5" />
  <testcase classname="TestA" name="test_long_cpu" time="45.0" />
  <testcase classname="TestB" name="test_listed_cpu" time="12.0" />
  <testcase classname="TestB" name="test_still_slow_cpu" time="300.0" />
  <testcase classname="TestB" name="test_failed_early_cpu" time="1.0"><failure message="x" /></testcase>
  <testcase classname="TestC" name="test_skipped" time="99.0"><skipped message="CUDA unavailable" /></testcase>
  <testcase classname="_SubTest" name="runTest" time="80.0"><skipped message="cuda:0 is not available" /></testcase>
</testsuite></testsuites>
"""


def entry(test):
    return {
        "id": test,
        "seconds": {"cpu": 100.0},
        "reason": "r",
        "guarded_by": ["TestA.test_fast_cpu"],
        "disposition": "shortened",
    }


class TestCheckTestBudget(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "newton/tests").mkdir(parents=True)
        slow = [
            "TestB.test_listed_cpu",
            "TestB.test_still_slow_cpu",
            "TestB.test_failed_early_cpu",
            "TestD.test_renamed_cpu",
        ]
        (root / test_tiers.SLOW_LIST).write_text(json.dumps({"schema": 1, "tests": [entry(t) for t in slow]}))
        self.junit = root / "cpu.xml"
        self.junit.write_text(JUNIT)
        patch = mock.patch.object(test_tiers, "ROOT", root)
        patch.start()
        self.addCleanup(patch.stop)

    def run_tool(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check_test_budget.main([str(self.junit), *args])
        return code, out.getvalue().splitlines()

    def test_over_fast_and_absent_are_reported(self):
        code, lines = self.run_tool()
        self.assertEqual(code, 0)
        self.assertEqual(
            lines,
            [
                f"OVER 45.0 TestA.test_long_cpu {self.junit}",
                f"FAST 12.0 TestB.test_listed_cpu {self.junit}",
                "ABSENT TestB.test_failed_early_cpu",
                "ABSENT TestD.test_renamed_cpu",
                "BUDGET over=1 fast=1 absent=2 budget=30",
            ],
        )

    def test_budget_is_a_parameter(self):
        _, lines = self.run_tool("--budget", "2")
        self.assertIn(f"OVER 2.5 TestA.test_fast_cpu {self.junit}", lines)
        self.assertIn("BUDGET over=2 fast=0 absent=2 budget=2", lines)

    def test_unreadable_input_fails_with_a_message(self):
        self.junit.write_text("<testsuites>")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(check_test_budget.main([str(self.junit)]), 1)
        self.assertIn("check_test_budget:", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
