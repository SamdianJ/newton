# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""cloth_run_control: a passed run of a cloth runner is accepted only with a control of the same commit that fails
exactly the gates of its change."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.monolithic_reference import (
    cloth_run_control,
    run_cloth_calibration,
    run_cloth_clamp,
    run_cloth_strips,
    run_cloth_swing,
)

RUNNERS = {
    "cloth-strips/2": run_cloth_strips,
    "cloth-swing/1": run_cloth_swing,
    "cloth-clamp/1": run_cloth_clamp,
    "cloth-calibration/1": run_cloth_calibration,
}


def criteria(schema, change=None):
    """The ``criteria.json`` of the acceptance run, or of its control with the ``change``."""
    option, accepted, changes = cloth_run_control.CONTROLS[schema]
    failed = changes[change] if change else ()
    names = {"stopped_steps", *(name for gates in changes.values() for name in gates)}
    return {
        "schema": schema,
        "verdict": "FAIL" if change else "PASS",
        "run_status": "COMPLETE",
        "error": None,
        "gates": {n: {"pass": n not in failed, "value": 1.0 if n in failed else 0.0, "limit": 0.1} for n in names},
        **cloth_run_control.COMMON,
        option: change or accepted,
        "source_sha": "a",
        "identity": {"source_sha": "a", "clean": True, "inputs": {"recipe.json": "b"}},
        "environment": {"warp": "1.0", "gpu": "a GPU"},
    }


class TestClothRunControl(unittest.TestCase):
    def judge(self, run, control):
        """The exit code and the record of the command; ``control`` None leaves its folder empty."""
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(name)
            for part, content in (("run", run), ("control", control)):
                (folder / part).mkdir()
                if content is not None:
                    (folder / part / "criteria.json").write_text(json.dumps(content))
            arguments = [str(folder / "run"), str(folder / "control"), "--output", str(folder / "verdict.json")]
            code = cloth_run_control.main(arguments)
            return code, json.loads((folder / "verdict.json").read_text())

    def refused(self, control, text, run=None):
        code, record = self.judge(run or criteria("cloth-clamp/1"), control)
        self.assertEqual((code, record["verdict"]), (1, "REFUSED"), record)
        self.assertIn(text, record["reason"])

    def test_table_is_that_of_the_runners(self):
        self.assertEqual(set(RUNNERS), set(cloth_run_control.CONTROLS))
        for schema, (option, accepted, changes) in cloth_run_control.CONTROLS.items():
            with self.subTest(schema=schema):
                runner = RUNNERS[schema]
                self.assertEqual(runner.ACCEPTANCE, {option: accepted, **cloth_run_control.COMMON})
                recipes = getattr(runner, "RECIPES", {runner.RECIPE.name: None})
                gates = [set(json.loads(runner.RECIPE.with_name(name).read_text())["gates"]) for name in recipes]
                for names in changes.values():
                    self.assertTrue(any(set(names) <= known for known in gates), names)

    def test_each_control_is_accepted(self):
        for schema, (option, _, changes) in cloth_run_control.CONTROLS.items():
            for change, gates in changes.items():
                with self.subTest(schema=schema, change=change):
                    code, record = self.judge(criteria(schema), criteria(schema, change))
                    self.assertEqual((code, record["verdict"], record["source_sha"]), (0, "PASS", "a"), record)
                    self.assertEqual(record["shows"]["change"], {option: change})
                    self.assertEqual(set(record["shows"]["failed_gates"]), set(gates))

    def test_missing_control_is_refused(self):
        self.refused(None, "FileNotFoundError")

    def test_failed_run_fails(self):
        run = criteria("cloth-clamp/1") | {"verdict": "DIAGNOSTIC"}
        code, record = self.judge(run, criteria("cloth-clamp/1", "still"))
        self.assertEqual((code, record["verdict"]), (1, "FAIL"))
        self.assertIn("DIAGNOSTIC", record["reason"])

    def test_control_of_another_run_is_refused(self):
        still = criteria("cloth-clamp/1", "still")
        for changed, text in (
            ({"identity": still["identity"] | {"source_sha": "c"}}, "identity of the control"),
            ({"identity": still["identity"] | {"inputs": {"recipe.json": "c"}}}, "identity of the control"),
            ({"environment": {"warp": "1.0", "gpu": "another GPU"}}, "environment of the control"),
            ({"schema": "cloth-swing/1"}, "schema of the control"),
            ({"precision": "fp64"}, "'precision': 'fp64'"),
            ({"use_cuda_graph": False}, "'use_cuda_graph': False"),
            ({"clamps": "moving"}, "clamps='moving'"),
            ({"run_status": "HARD_FAILURE", "error": "step 3"}, "did not complete: step 3"),
        ):
            with self.subTest(changed=changed):
                self.refused(still | changed, text)
        nowhere = {"environment": {"warp": "1.0", "gpu": None}}
        self.refused(still | nowhere, "names no GPU", run=criteria("cloth-clamp/1") | nowhere)
        old = criteria("cloth-clamp/1")
        del old["environment"]
        self.refused({k: v for k, v in still.items() if k != "environment"}, "environment of the control", run=old)

    def test_control_must_fail_the_gates_of_its_change(self):
        still = criteria("cloth-clamp/1", "still")
        blind, broken, unmeasured, unnamed = (copy.deepcopy(still) for _ in range(4))
        blind["gates"]["hang_error"]["pass"] = True
        broken["gates"]["stopped_steps"].update({"pass": False, "value": 7})
        unmeasured["gates"]["hang_error"]["value"] = None
        del unnamed["gates"]["stopped_steps"]
        self.refused(blind, "gates ['pull_error', 'start_difference'] fail")
        self.refused(broken, "'stopped_steps'] fail")
        self.refused(unmeasured, "no value of ['hang_error']")
        self.refused(unnamed, "fail, not")


if __name__ == "__main__":
    unittest.main(verbosity=2)
