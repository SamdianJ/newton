# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""check_feature_guards: every feature guarded in the unit, pr and daily tiers or exempted, and the registry's names
exist; weakening against a base is reported."""

import copy
import json
import unittest
from unittest import mock

from scripts.monolithic_reference import check_feature_guards as cfg

COLLECTED = {"cpu": ["TestA.test_x_cpu", "TestA.test_y_cpu", "TestB.test_z"], "cuda": ["TestA.test_x_cuda_0"]}
CASES = {"case-a/fp32"}
TRACKED = {"fixtures/a.json", "fixtures/g.json"}
APPROVED = {"reason": "no E2E of its own", "approved": "user 2026-12-07"}


def registry(**changes):
    features = [
        {
            "id": "a",
            "stage": "P0",
            "unit": ["TestA.*"],
            "pr": ["case-a/fp32"],
            "daily": {"job": "stage::fp32::feature/a", "inputs": ["fixtures/a.json", "fixtures/g.json"]},
        },
        {
            "id": "b",
            "stage": "P0",
            "unit": ["TestB.test_z"],
            "pr": [],
            "daily": None,
            "exempt": {"pr": dict(APPROVED), "daily": dict(APPROVED)},
            "weekly": {"job": "stage::fp64::feature/b", "inputs": ["fixtures/a.json"]},
        },
    ]
    data = {"version": 1, "features": features}
    for path, value in changes.items():
        index, key = path.split("__")
        features[int(index)][key] = value
    return data


def check(data):
    return cfg.problems(data, COLLECTED, CASES, TRACKED)


class TestRegistryCheck(unittest.TestCase):
    def test_a_guarded_and_exempted_registry_passes_with_device_counts(self):
        summary, problems = check(registry())
        self.assertEqual(problems, [])
        self.assertEqual(
            summary,
            [
                "FEATURE a unit cpu=2 cuda=1 pr=1 daily=stage::fp32::feature/a",
                "FEATURE b unit cpu=1 cuda=0 pr=exempt daily=exempt weekly=stage::fp64::feature/b",
            ],
        )

    def test_each_problem_is_named(self):
        cases = {
            "matches no collected test": {"0__unit": ["TestA.*", "TestGone.*"]},
            "is not in": {"0__pr": ["case-x/fp32"]},
            "is not a tracked file": {"0__daily": {"job": "stage::fp32::feature/a", "inputs": ["fixtures/x.json"]}},
            "lists no input": {"0__daily": {"job": "stage::fp32::feature/a", "inputs": []}},
            "must be {'job': 'stage::fp32::": {
                "0__daily": {"job": "stage::fp64::feature/a", "inputs": ["fixtures/a.json"]}
            },
            "no pr guard and no approved exemption": {"0__pr": []},
            "has a guard and an exemption": {"0__exempt": {"pr": dict(APPROVED)}},
            "needs a tier": {"1__exempt": {"pr": {"reason": "x"}, "daily": dict(APPROVED)}},
            "no stage": {"0__stage": ""},
        }
        for message, change in cases.items():
            with self.subTest(message):
                _, problems = check(registry(**change))
                self.assertTrue(any(message in p for p in problems), problems)

    def test_repeated_ids_and_daily_jobs_are_refused(self):
        twin = registry()
        twin["features"].append(copy.deepcopy(twin["features"][0]))
        _, problems = check(twin)
        self.assertIn("repeated feature ids: ['a']", problems)
        self.assertIn("repeated daily jobs: ['stage::fp32::feature/a']", problems)
        _, problems = check({"version": 1, "features": []})
        self.assertEqual(problems, ["the registry needs version 1 and a non-empty features list"])

    def test_weakening_is_listed_and_additions_are_not(self):
        before = registry()
        self.assertEqual(cfg.weakened(before, registry(**{"0__unit": ["TestA.*", "TestC.*"]})), [])
        after = registry(**{"0__daily": {"job": "stage::fp32::feature/a", "inputs": ["fixtures/a.json"]}})
        self.assertEqual(cfg.weakened(before, after), ["a drops daily-input:fixtures/g.json"])
        after = registry(**{"0__pr": [], "0__exempt": {"pr": dict(APPROVED)}})
        self.assertEqual(cfg.weakened(before, after), ["a drops pr:case-a/fp32", "a adds exempt:pr"])
        removed = registry()
        del removed["features"][1]
        self.assertEqual(cfg.weakened(before, removed), ["feature b removed"])


class TestCommittedRegistry(unittest.TestCase):
    def test_the_committed_registry_checks_clean(self):
        """Every pattern, case and input of fixtures/feature_guards.json exists (CUDA hidden: CPU collection)."""
        with mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}):
            collected = {"cpu": [r["id"] for r in cfg.test_tiers.collect(cuda=False)]}
        data = json.loads((cfg.ROOT / cfg.REGISTRY).read_text())
        manifest = json.loads((cfg.ROOT / cfg.PR_E2E_MANIFEST).read_text())
        cases = {f"{c['id']}/{c['precision']}" for c in manifest["cases"]}
        tracked = set(cfg._git("ls-files").stdout.splitlines()) | {cfg.REGISTRY}
        summary, problems = cfg.problems(data, collected, cases, tracked)
        self.assertEqual(problems, [])
        self.assertEqual(len(summary), len(data["features"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
