# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""check_feature_guards: every feature guarded in the unit (per device), pr and daily tiers or exempted, and the
registry's test ids, cases, inputs and command modules exist; weakening against a base is reported."""

import copy
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from scripts.monolithic_reference import check_feature_guards as cfg

COLLECTED = {"cpu": ["TestA.test_x", "TestA.test_y", "TestB.test_z"], "cuda": ["TestA.test_x_cuda_0"]}
CASES = {"case-a/fp32"}
M = cfg.MODULES
TRACKED = {
    "fixtures/a.json",
    "fixtures/g.json",
    f"{M}/run_a.py",
    f"{M}/run_b.py",
    f"{M}/check_b.py",
    f"{M}/feature_verdict.py",
}
VERDICT_STEP = [
    "feature_verdict",
    "cable-criteria",
    "{output}/run/criteria.json",
    "--expect-precision",
    "fp32",
    "--expect-device",
    "cuda:0",
    "--output",
    "{output}/verdict.json",
]
APPROVED = {"reason": "no E2E of its own", "approved": "user 2026-12-07"}
ASSETS = {"data/inputs/a/mesh.obj", "data/inputs/a/sdf.npz", "data/inputs/tolerances.json"}
SLOW = {"cpu": {"TestA.test_y", "TestB.test_slow"}, "cuda": set()}


def registry(**changes):
    features = [
        {
            "id": "a",
            "stage": "P0",
            "unit": {"cpu": ["TestA.test_x", "TestA.test_y"], "cuda": ["TestA.test_x_cuda_0"]},
            "pr": ["case-a/fp32"],
            "daily": {
                "job": "stage::fp32::other/a",
                "inputs": ["fixtures/a.json", "fixtures/g.json"],
                "command": [
                    ["run_a", "--recipe", "fixtures/a.json", "--gates", "fixtures/g.json", "--out", "{output}"]
                ],
                "assets": ["inputs/a"],
                "expected_s": 600,
            },
        },
        {
            "id": "b",
            "stage": "P0",
            "unit": {"cpu": ["TestB.test_z"], "cuda": []},
            "pr": [],
            "daily": None,
            "exempt": {"unit-cuda": dict(APPROVED), "pr": dict(APPROVED), "daily": dict(APPROVED)},
            "weekly": {
                "job": "stage::fp64::other/b",
                "inputs": ["fixtures/a.json", f"{M}/check_b.py"],
                "command": [["run_b", "--out", "{output}"], ["check_b", "{output}"]],
                "default_inputs": ["fixtures/a.json"],
                "assets": [],
                "expected_s": None,
            },
        },
    ]
    data = {"version": 1, "features": features}
    for path, value in changes.items():
        index, key = path.split("__")
        features[int(index)][key] = value
    return data


def daily(**changes):
    """Feature a's daily entry with ``changes``."""
    entry = copy.deepcopy(registry()["features"][0]["daily"])
    entry.update(changes)
    return {"0__daily": entry}


def check(data, collected=COLLECTED):
    return cfg.problems(data, collected, CASES, TRACKED, ASSETS, SLOW)


class TestRegistryCheck(unittest.TestCase):
    def test_a_guarded_and_exempted_registry_passes_with_device_counts(self):
        summary, problems = check(registry())
        self.assertEqual(problems, [])
        self.assertEqual(
            summary,
            [
                "FEATURE a unit cpu=2 (1 slow or skipped) cuda=1 pr=1 daily=stage::fp32::other/a",
                "FEATURE b unit cpu=1 cuda=0 pr=exempt daily=exempt weekly=stage::fp64::other/b",
            ],
        )

    def test_each_problem_is_named(self):
        cases = {
            "unit cpu ids not collected: ['TestA.test_gone']": {
                "0__unit": {"cpu": ["TestA.test_x", "TestA.test_gone"], "cuda": ["TestA.test_x_cuda_0"]}
            },
            "unit cuda ids not collected: ['TestA.test_y_cuda_0']": {
                "0__unit": {"cpu": ["TestA.test_x"], "cuda": ["TestA.test_y_cuda_0"]}
            },
            "unit cpu repeats ids": {
                "0__unit": {"cpu": ["TestA.test_x", "TestA.test_x"], "cuda": ["TestA.test_x_cuda_0"]}
            },
            "unit must be {'cpu': [ids], 'cuda': [ids]}": {"0__unit": ["TestA.*"]},
            "no unit-cuda guard and no approved exemption": {"0__unit": {"cpu": ["TestA.test_x"], "cuda": []}},
            "is not in": {"0__pr": ["case-x/fp32"]},
            "no pr guard and no approved exemption": {"0__pr": []},
            "pr has a guard and an exemption": {"0__exempt": {"pr": dict(APPROVED)}},
            "exemption pr needs a tier": {
                "1__exempt": {"unit-cuda": dict(APPROVED), "pr": {"reason": "x"}, "daily": dict(APPROVED)}
            },
            "exemption weekly needs a tier": {
                "1__exempt": {
                    "unit-cuda": dict(APPROVED),
                    "pr": dict(APPROVED),
                    "daily": dict(APPROVED),
                    "weekly": dict(APPROVED),
                }
            },
            "no stage": {"0__stage": ""},
            "daily must be {'job': 'stage::fp32::": daily(job="stage::fp64::feature/a"),
            "weekly must be {'job': 'stage::fp64::": {"1__weekly": {"job": "stage::fp32::feature/b"}},
            "lists no input": daily(inputs=[]),
            "input fixtures/x.json is not a tracked file": daily(
                inputs=["fixtures/a.json", "fixtures/g.json", "fixtures/x.json"]
            ),
            "input fixtures/g.json is not used by the command": daily(
                command=[["run_a", "--recipe", "fixtures/a.json"]]
            ),
            "needs a command": daily(command=[]),
            "command module run_gone is not": daily(command=[["run_gone", "fixtures/a.json", "fixtures/g.json"]]),
            "default_inputs must be a subset": daily(default_inputs=["fixtures/x.json"]),
            "binds no gate or recipe file": {
                "1__weekly": dict(registry()["features"][1]["weekly"], inputs=[f"{M}/check_b.py"], default_inputs=[])
            },
            "assets must be a list": daily(assets="inputs/a"),
            "expected_s must be positive": daily(expected_s=0),
            "repeated jobs": {
                "1__daily": registry()["features"][0]["daily"],
                "1__exempt": {"unit-cuda": dict(APPROVED), "pr": dict(APPROVED)},
            },
            "asset inputs/b has no file in asset/monolithic/files.sha256": daily(assets=["inputs/a", "inputs/b"]),
            "asset inputs/a/mes has no file": daily(assets=["inputs/a", "inputs/a/mes"]),
            "pending asset inputs/a is published": daily(pending_assets={"inputs/a": dict(APPROVED)}),
            "pending asset inputs/c needs to be a listed asset": daily(pending_assets={"inputs/c": dict(APPROVED)}),
            "pending asset inputs/b needs to be a listed asset with a reason": daily(
                assets=["inputs/a", "inputs/b"], pending_assets={"inputs/b": {"reason": "later"}}
            ),
            "argument {assets}/external/hand is in no listed asset": daily(
                command=[["run_a", "fixtures/a.json", "fixtures/g.json", "--asset-dir", "{assets}/external/hand"]]
            ),
            "step 1 reads --negative {output}/off, which no earlier run_a step evaluates": daily(
                command=[
                    ["run_a", "fixtures/a.json", "--output", "{output}/off"],
                    ["run_a", "{output}/run", "--gates", "fixtures/g.json", "--negative", "{output}/off"],
                ]
            ),
            "step 1 reads --negative {output}/off, which no earlier check_b step evaluates": daily(
                command=[
                    ["run_b", "{output}/off", "fixtures/a.json"],
                    ["check_b", "{output}/run", "--gates", "fixtures/g.json", "--negative", "{output}/off"],
                ],
                inputs=["fixtures/a.json", "fixtures/g.json", f"{M}/check_b.py"],
            ),
            "step 0 reads --negative {output}/x, which no earlier run_a step evaluates": daily(
                command=[["run_a", "fixtures/a.json", "fixtures/g.json", "--negative={output}/x"]]
            ),
            "argument {assets} names the whole asset root": daily(
                command=[["run_a", "fixtures/a.json", "fixtures/g.json", "--asset-dir", "{assets}"]]
            ),
            "argument {assets}/inputs/a/../../external/x has an empty, '.' or '..' path segment": daily(
                command=[["run_a", "fixtures/a.json", "fixtures/g.json", "{assets}/inputs/a/../../external/x"]]
            ),
            "daily has unknown keys ['asset']": daily(asset=["inputs/a"]),
            "a: unknown keys ['weekley']": {"0__weekley": {"job": "stage::fp64::feature/a"}},
            "known_failures must be open-item ids": {"0__known_failures": ["self collision"]},
            "known_failures must be a non-empty list": {"0__known_failures": "P9d-SELF-01"},
            "pr must be a list of cases": {"0__pr": ""},
            "unit cpu must be a list of test ids": {"0__unit": {"cpu": "", "cuda": ["TestA.test_x_cuda_0"]}},
            "unit cpu ids are all slow or expected skips": {
                "0__unit": {"cpu": ["TestA.test_y"], "cuda": ["TestA.test_x_cuda_0"]}
            },
        }
        for message, change in cases.items():
            with self.subTest(message):
                _, problems = check(registry(**change))
                self.assertTrue(any(message in p for p in problems), problems)

    def test_a_negative_control_evaluated_first_and_an_approved_pending_asset_pass(self):
        command = [
            ["run_a", "fixtures/a.json", "--asset-dir", "{assets}/external/hand", "--output", "{output}/off"],
            ["check_b", "{output}/off"],
            ["check_b", "{output}/run", "--gates", "fixtures/g.json", "--negative", "{output}/off"],
        ]
        job = {
            "command": command,
            "assets": ["inputs/a", "external/hand"],
            "inputs": ["fixtures/a.json", "fixtures/g.json", f"{M}/check_b.py"],
        }
        change = daily(**job, pending_assets={"external/hand": dict(APPROVED)})
        _, problems = check(registry(**change, **{"0__known_failures": ["P9d-SELF-01"]}))
        self.assertEqual(problems, [])
        before = registry(**daily(**job))
        self.assertEqual(cfg.weakened(before, registry(**change)), ["a adds exempt:daily-pending-asset:external/hand"])

    def test_a_feature_job_ends_with_the_feature_verdict(self):
        """A stage::<p>::feature/ job must write {output}/verdict.json with feature_verdict as its last step."""
        command = [["run_a", "--recipe", "fixtures/a.json", "--gates", "fixtures/g.json", "--out", "{output}/run"]]
        _, problems = check(registry(**daily(job="stage::fp32::feature/a", command=command)))
        self.assertIn(
            "a: daily job stage::fp32::feature/a must end with feature_verdict ... --output {output}/verdict.json",
            problems,
        )
        _, problems = check(registry(**daily(job="stage::fp32::feature/a", command=[*command, VERDICT_STEP])))
        self.assertEqual(problems, [])
        wrong = [*command, [*VERDICT_STEP[:-1], "{output}/run/verdict.json"]]
        _, problems = check(registry(**daily(job="stage::fp32::feature/a", command=wrong)))
        self.assertTrue(any("must end with feature_verdict" in p for p in problems), problems)

    def test_the_feature_verdict_checks_the_job_precision_and_device(self):
        """TT stage pre-review: the verdict step names the precision of the job's tier and a device, so a run that
        fell back to another precision or device is ERROR, not coverage."""
        command = [["run_a", "--recipe", "fixtures/a.json", "--gates", "fixtures/g.json", "--out", "{output}/run"]]
        bare = ["feature_verdict", "cable-criteria", "{output}/run/criteria.json", "--output", "{output}/verdict.json"]
        fp64 = [*VERDICT_STEP[:4], "fp64", *VERDICT_STEP[5:]]
        no_device = [*VERDICT_STEP[:5], *VERDICT_STEP[7:]]
        cpu = [*VERDICT_STEP[:6], "cpu", *VERDICT_STEP[7:]]  # a CPU run must not count as CUDA coverage
        for step, message in (
            (bare, "--expect-precision fp32"),
            (fp64, "--expect-precision fp32"),
            (no_device, "--expect-device cuda:0"),
            (cpu, "--expect-device cuda:0"),
        ):
            with self.subTest(step=step):
                _, problems = check(registry(**daily(job="stage::fp32::feature/a", command=[*command, step])))
                self.assertTrue(any(message in p for p in problems), problems)

    def test_a_job_runs_the_method_of_its_pr_case(self):
        """A feature whose pr case runs a method file runs that method on every runner step of its jobs, and its
        verdict checks the preconditioner: a job that dropped either ran block Jacobi under the feature's name and
        still passed (P10d PR3 review 2)."""
        option = {"method": "sgs", "sweeps": 1}
        text, method = json.dumps(option), "fixtures/m.json"
        methods = {"case-a/fp32": {"path": method, "preconditioner": option}}
        tracked = TRACKED | {method, f"{M}/run_tet_stress.py"}
        run = ["run_tet_stress", "E1", "--gates", "fixtures/g.json", "--output", "{output}/run"]
        with_method = [*run[:4], "--preconditioner", text, "--method", method, *run[4:]]
        verdict = [*VERDICT_STEP[:7], "--expect-preconditioner", text, *VERDICT_STEP[7:]]

        def problems(command, inputs=("fixtures/g.json", method), given=methods):
            entry = daily(job="stage::fp32::feature/a", inputs=list(inputs), command=command, assets=[])
            return cfg.problems(registry(**entry), COLLECTED, CASES, tracked, ASSETS, SLOW, given)[1]

        self.assertEqual(problems([with_method, verdict]), [])
        other = [*run[:4], "--preconditioner", json.dumps({**option, "sweeps": 2}), "--method", method, *run[4:]]
        for command, inputs, message in (
            ([run, verdict], ("fixtures/g.json",), "does not list its pr method"),
            ([run, verdict], ("fixtures/g.json", "fixtures/a.json"), "step 0 must pass --preconditioner"),
            ([with_method, run, verdict], ("fixtures/g.json", method), "step 1 must pass --preconditioner"),
            ([other, verdict], ("fixtures/g.json", method), "step 0 must pass --preconditioner"),
            ([with_method, VERDICT_STEP], ("fixtures/g.json", method), "--expect-preconditioner"),
            ([verdict], (method,), "has no run_tet_stress step"),
        ):
            with self.subTest(message=message, command=len(command)):
                found = problems(command, inputs)
                self.assertTrue(any(message in p for p in found), found)
        # A repeated or abbreviated flag is read as argparse reads it: the last one wins (review 3: a second
        # --preconditioner block_jacobi after the method passed the check and ran block Jacobi).
        bj = json.dumps({"method": "block_jacobi"})
        doubled = [*with_method[:-2], "--preconditioner", bj, *with_method[-2:]]
        abbreviated = [*with_method[:-2], "--precon", bj, *with_method[-2:]]
        expect_twice = [*verdict[:-2], "--expect-preconditioner", bj, *verdict[-2:]]
        precision_twice = [*verdict[:-2], "--expect-precision", "fp64", *verdict[-2:]]
        for command, message in (
            ([doubled, verdict], "step 0 must pass --preconditioner"),
            ([abbreviated, verdict], "step 0 must pass --preconditioner"),
            ([with_method, expect_twice], "--expect-preconditioner"),
            ([with_method, precision_twice], "--expect-precision fp32 once"),
        ):
            with self.subTest(message=message, repeated=command):
                found = problems(command)
                self.assertTrue(any(message in p for p in found), found)
        # A feature whose pr cases run no method file guards the default block Jacobi: its runner steps may name block
        # Jacobi but no other method (review 3: an SGS switch in a block Jacobi job checked clean).
        self.assertEqual(problems([run, VERDICT_STEP], ("fixtures/g.json",), given={}), [])
        named = [*run[:4], "--preconditioner", "block_jacobi", *run[4:]]
        self.assertEqual(problems([named, VERDICT_STEP], ("fixtures/g.json",), given={}), [])
        for spelled in ("sgs", text, "--preconditioner=sgs"):
            switched = [
                *run[:4],
                *(["--preconditioner", spelled] if not spelled.startswith("--") else [spelled]),
                *run[4:],
            ]
            with self.subTest(switched=spelled):
                found = problems([switched, VERDICT_STEP], ("fixtures/g.json",), given={})
                self.assertTrue(any("guard the default block Jacobi" in p for p in found), found)
        two = {**methods, "case-b/fp32": {"path": "fixtures/n.json", "preconditioner": {"method": "sgs", "sweeps": 2}}}
        data = registry(
            **daily(
                job="stage::fp32::feature/a",
                inputs=["fixtures/g.json", method],
                command=[with_method, verdict],
                assets=[],
            )
        )
        data["features"][0]["pr"] = ["case-a/fp32", "case-b/fp32"]
        found = cfg.problems(data, COLLECTED, CASES | {"case-b/fp32"}, tracked, ASSETS, SLOW, two)[1]
        self.assertTrue(any("more than one method file" in p for p in found), found)

    def test_extra_jobs(self):
        """Extra jobs (a feature's other stage E2Es) are named under the feature, carry a role and open items, and are
        checked like daily jobs."""
        extra = {
            "job": "stage::fp32::feature/a/e9",
            "inputs": ["fixtures/a.json", "fixtures/g.json"],
            "command": [["run_a", "fixtures/a.json", "fixtures/g.json", "--output", "{output}/run"], VERDICT_STEP],
            "assets": [],
            "expected_s": None,
            "role": "gate",
            "open_items": ["P9d-BOX-01"],
        }
        summary, problems = check(registry(**{"0__extra": [extra]}))
        self.assertEqual(problems, [])
        self.assertTrue(summary[0].endswith("daily=stage::fp32::other/a extra=1"), summary)
        cases = {
            "extra must be {'job': 'stage::fp32::feature/a/<job>'": dict(extra, job="stage::fp32::feature/b/e9"),
            "role must be 'gate' or 'diagnostic'": dict(extra, role="observation"),
            "open_items must be open-item ids": dict(extra, open_items=["box sinks"]),
            "is diagnostic without an open item": dict(extra, role="diagnostic", open_items=[]),
            "extra has unknown keys ['roles']": dict(extra, roles="gate"),
            "must end with feature_verdict": dict(extra, command=extra["command"][:1]),
            "extra input fixtures/x.json is not a tracked file": dict(
                extra, inputs=[*extra["inputs"], "fixtures/x.json"]
            ),
        }
        for message, job in cases.items():
            with self.subTest(message):
                _, problems = check(registry(**{"0__extra": [job]}))
                self.assertTrue(any(message in p for p in problems), problems)
        _, problems = check(registry(**{"0__extra": [dict(extra, job="stage::fp32::feature/a/e9"), extra]}))
        self.assertIn("repeated jobs: ['stage::fp32::feature/a/e9']", problems)
        _, problems = check(registry(**{"0__extra": "e9"}))
        self.assertIn("a: extra must be a list of jobs", problems)
        before = registry(**{"0__extra": [extra]})
        self.assertIn("a drops extra:stage::fp32::feature/a/e9", cfg.weakened(before, registry()))
        diagnostic = registry(**{"0__extra": [dict(extra, role="diagnostic")]})
        self.assertEqual(cfg.weakened(before, diagnostic), ["a adds exempt:extra-diagnostic:stage::fp32::feature/a/e9"])

    def test_runner_gate_binding_and_default_inputs_pass(self):
        """A job whose gates are runner constants binds no .json file; a default input needs no argument."""
        weekly = dict(
            registry()["features"][1]["weekly"], inputs=[f"{M}/check_b.py"], default_inputs=[], gate_binding="runner"
        )
        _, problems = check(registry(**{"1__weekly": weekly}))
        self.assertEqual(problems, [])

    def test_a_device_absent_from_the_collection_is_not_checked(self):
        _, problems = check(
            registry(**{"0__unit": {"cpu": ["TestA.test_x"], "cuda": ["TestA.test_new_cuda_0"]}}),
            {"cpu": COLLECTED["cpu"]},
        )
        self.assertEqual(problems, [])

    def test_malformed_entries_are_problems_not_exceptions(self):
        for data in (
            None,
            {"version": 2, "features": [registry()["features"][0]]},
            {"version": 1, "features": "a"},
            {"version": 1, "features": ["a", {"stage": "P0"}]},
            registry(**{"0__exempt": ["pr"], "0__daily": "stage::fp32::other/a", "0__pr": "case-a/fp32"}),
            registry(
                **{
                    "0__unit": {"cpu": "TestA.test_x", "cuda": [1]},
                    "1__weekly": {"job": "stage::fp64::b", "command": "run_b"},
                }
            ),
            registry(
                **{"0__daily": dict(registry()["features"][0]["daily"], command=[["run_a"], "run_a", []], inputs=[3])}
            ),
            registry(**daily(inputs=5, command=7, assets=3, default_inputs=[["x"]]), **{"0__pr": [["case-a/fp32"]]}),
            registry(
                **{"1__daily": {"job": {"x": 1}}, "1__exempt": {"unit-cuda": dict(APPROVED), "pr": dict(APPROVED)}}
            ),
        ):
            with self.subTest(repr(data)[:60]):
                _, problems = check(data)
                self.assertTrue(problems)
                cfg.guards(data)
                cfg.weakened(data, registry())

    def test_repeated_ids_and_daily_jobs_are_refused(self):
        twin = registry()
        twin["features"].append(copy.deepcopy(twin["features"][0]))
        _, problems = check(twin)
        self.assertIn("repeated feature ids: ['a']", problems)
        self.assertIn("repeated jobs: ['stage::fp32::other/a']", problems)
        _, problems = check({"version": 1, "features": []})
        self.assertEqual(problems, ["the registry needs version 1 and a non-empty features list"])


class TestWeakening(unittest.TestCase):
    def test_additions_are_not_listed(self):
        more = registry(
            **{"0__unit": {"cpu": ["TestA.test_x", "TestA.test_y", "TestB.test_z"], "cuda": ["TestA.test_x_cuda_0"]}}
        )
        self.assertEqual(cfg.weakened(registry(), more), [])
        self.assertEqual(cfg.weakened(registry(), registry(**daily(assets=["inputs/a", "inputs/b"]))), [])

    def test_each_dropped_guard_and_new_exemption_is_listed(self):
        before = registry()
        cases = {
            "a drops unit:cpu:TestA.test_y": {"0__unit": {"cpu": ["TestA.test_x"], "cuda": ["TestA.test_x_cuda_0"]}},
            "a drops unit:cuda:TestA.test_x_cuda_0": {"0__unit": {"cpu": ["TestA.test_x", "TestA.test_y"], "cuda": []}},
            "a drops daily-input:fixtures/g.json": daily(inputs=["fixtures/a.json"]),
            "a drops daily-asset:inputs/a": daily(assets=[]),
            'a drops daily-command:["run_a", "--recipe", "fixtures/a.json", "--gates", "fixtures/g.json", "--out", "{output}"]': daily(
                command=[
                    [
                        "run_a",
                        "--recipe",
                        "fixtures/a.json",
                        "--gates",
                        "fixtures/g.json",
                        "--out",
                        "{output}",
                        "--max-steps",
                        "10",
                    ]
                ]
            ),
            "b drops weekly:stage::fp64::other/b": {"1__weekly": None},
            "a adds exempt:pr": {"0__pr": [], "0__exempt": {"pr": dict(APPROVED)}},
        }
        for line, change in cases.items():
            with self.subTest(line):
                self.assertIn(line, cfg.weakened(before, registry(**change)))
        removed = registry()
        del removed["features"][1]
        self.assertEqual(cfg.weakened(before, removed), ["feature b removed"])


def _done(returncode, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class TestBase(unittest.TestCase):
    def test_a_ref_that_names_no_commit_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "does not name a commit"):
            cfg.base_registry("no-such-ref-tt4")
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(cfg.main(["--base", "no-such-ref-tt4"]), 2)
        self.assertIn("--base 'no-such-ref-tt4' does not name a commit", stderr.getvalue())

    def test_a_base_without_a_registry_is_said_so(self):
        def git(*args):
            return _done(0) if args[0] == "rev-parse" else _done(128, stderr="path does not exist")

        with mock.patch.object(cfg, "_git", side_effect=git):
            self.assertIsNone(cfg.base_registry("abc"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "registry.json"
            path.write_text(json.dumps(registry()))
            stdout = io.StringIO()
            with (
                mock.patch.object(cfg, "base_registry", return_value=None),
                mock.patch.object(cfg, "collected_ids", return_value={"cpu": COLLECTED["cpu"]}),
                mock.patch.object(cfg, "asset_manifest_paths", return_value=ASSETS),
                redirect_stdout(stdout),
            ):
                cfg.main(["--registry", str(path), "--base", "abc"])
        out = stdout.getvalue()
        self.assertIn(f"BASE abc has no {cfg.REGISTRY}: nothing to compare", out)
        self.assertIn("NOTE no CUDA on this machine", out)
        self.assertNotIn("WEAKENED", out)

    def test_a_failed_cuda_collection_is_an_error_not_a_machine_without_cuda(self):
        """Only a collecting process that sees no CUDA skips the CUDA ids; a failing collection exits 2."""
        rows = [{"id": "TestA.test_x", "decorator_skip": False}]

        def collect(cuda, require_cuda=False):
            if cuda:
                raise failure
            return rows

        failure = cfg.test_tiers.NoCudaError("sees no CUDA device")
        with mock.patch.object(cfg.test_tiers, "collect", side_effect=collect):
            self.assertEqual(cfg.collected_ids(), {"cpu": ["TestA.test_x"]})
        failure = RuntimeError("test collection failed (1): ImportError")
        stderr = io.StringIO()
        with mock.patch.object(cfg.test_tiers, "collect", side_effect=collect), redirect_stderr(stderr):
            self.assertEqual(cfg.main([]), 2)
        self.assertIn("test collection failed", stderr.getvalue())

    def test_an_unreadable_base_registry_is_an_error(self):
        def git(*args):
            return _done(0) if args[0] in ("rev-parse", "cat-file") else _done(128, stderr="bad object")

        with mock.patch.object(cfg, "_git", side_effect=git):
            with self.assertRaisesRegex(ValueError, "cannot be read: bad object"):
                cfg.base_registry("abc")


class TestCommittedRegistry(unittest.TestCase):
    def test_the_committed_registry_checks_clean_on_cpu(self):
        """Every CPU id, case, input, asset and command module of fixtures/feature_guards.json exists and every
        --negative control is evaluated before it is read (the CUDA ids are checked by the checker itself on a CUDA
        machine)."""
        collected = {"cpu": [r["id"] for r in cfg.test_tiers.collect(cuda=False) if not r["decorator_skip"]]}
        data = json.loads((cfg.ROOT / cfg.REGISTRY).read_text())
        manifest = json.loads((cfg.ROOT / cfg.PR_E2E_MANIFEST).read_text())
        cases = {f"{c['id']}/{c['precision']}" for c in manifest["cases"]}
        tracked = set(cfg._git("ls-files").stdout.splitlines()) | {cfg.REGISTRY}
        excluded = cfg.not_in_unit_tier()
        methods = cfg.pr_case_methods(manifest)
        summary, problems = cfg.problems(data, collected, cases, tracked, cfg.asset_manifest_paths(), excluded, methods)
        self.assertEqual(problems, [])
        self.assertEqual(len(summary), len(data["features"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
