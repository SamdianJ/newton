# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""test_tiers selects unit tests: transitive affected files, the slow and expected-skip lists, the junit id format."""

import json
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from scripts.monolithic_reference import test_tiers, tt_acceptance

real_collect = test_tiers.collect

# Lines of a real newton.tests junit (cloud suite 47489846730, CPU job, commit 46857b05): a function test registered
# per device, a method test and a class skipped by its decorator.
JUNIT_SAMPLE = b"""<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="newton-tests">
  <testcase classname="TestJointFloatingDrive" name="test_target_conventions_cpu" time="1201.300" />
  <testcase classname="TestSolverPrecision" name="test_far_steps_in_float32" time="4.656" />
  <testcase classname="TestQuickScenesCUDA" name="test_sharpa_window_two_steps" time="0.000">
    <skipped message="requires CUDA and Sharpa inputs" />
  </testcase>
</testsuite></testsuites>
"""


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def write(root, path, text):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(textwrap.dedent(text))


class Repository:
    """A throwaway repository shaped like a worktree: solver modules, scripts, tests and the two tier lists."""

    def __init__(self, root):
        self.root = root
        git(root, "init", "-q", "-b", "main")
        git(root, "config", "user.email", "t@t")
        git(root, "config", "user.name", "t")
        write(root, "newton/__init__.py", "")
        write(root, "newton/tests/__init__.py", "")
        write(root, "newton/_src/__init__.py", "")
        write(root, "newton/_src/solvers/__init__.py", "")
        write(root, "newton/_src/solvers/monolithic/__init__.py", "from .solver import Solver\n")
        write(
            root,
            "newton/_src/solvers/monolithic/solver.py",
            "from . import contact_pipeline\n\n\nclass Solver:\n    pass\n",
        )
        # Like newton/solvers.py: the public package path exists only through a runtime import.
        write(
            root,
            "newton/solvers.py",
            """
            import importlib
            import sys
            import types

            experimental = types.ModuleType("newton.solvers.experimental")
            experimental.__path__ = []
            sys.modules["newton.solvers.experimental"] = experimental
            experimental.monolithic = importlib.import_module("newton._src.solvers.monolithic")
            sys.modules["newton.solvers.experimental.monolithic"] = experimental.monolithic
            """,
        )
        write(root, "newton/_src/solvers/monolithic/contact_batch.py", "X = 1\n")
        write(root, "newton/_src/solvers/monolithic/contact_pipeline.py", "from .contact_batch import X\n")
        write(root, "newton/_src/solvers/monolithic/joint.py", "Y = 1\n")
        # scripts and scripts.monolithic_reference are namespace packages, as in the worktree.
        write(root, "scripts/monolithic_reference/fixtures/case.json", "{}\n")
        write(
            root,
            "newton/tests/test_monolithic_pipeline.py",
            """
            import unittest


            class TestPipeline(unittest.TestCase):
                def test_cpu_path(self):
                    from newton._src.solvers.monolithic.contact_pipeline import X  # noqa: PLC0415

                    self.assertEqual(X, 1)

                def test_cuda_path(self):
                    pass


            @unittest.skip("CUDA unavailable")
            class TestPipelineCUDA(unittest.TestCase):
                def test_graph(self):
                    pass
            """,
        )
        write(
            root,
            "newton/tests/test_monolithic_public.py",
            """
            import unittest

            from newton.solvers.experimental.monolithic import Solver  # noqa: F401


            class TestPublic(unittest.TestCase):
                def test_solver_cuda(self):
                    pass
            """,
        )
        write(
            root,
            "newton/tests/test_monolithic_joint.py",
            """
            import unittest

            from newton._src.solvers.monolithic.joint import Y


            class TestJoint(unittest.TestCase):
                def test_joint(self):
                    self.assertEqual(Y, 1)

                def test_fixture_cuda(self):
                    self.assertIn("case.json", "fixtures/case.json")
            """,
        )
        self.lists()
        git(root, "add", "-A")
        git(root, "commit", "-qm", "base")
        self.base = self.head()

    def lists(self, slow=(), skips=()):
        write(self.root, test_tiers.SLOW_LIST, json.dumps({"schema": 1, "tests": list(slow)}))
        write(self.root, test_tiers.EXPECTED_SKIPS, json.dumps({"schema": 1, "skips": list(skips)}))

    def head(self):
        return subprocess.run(
            ["git", "-C", str(self.root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(self, path, text, message="change"):
        write(self.root, path, text)
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", message)
        return self.head()


class TestTestTiers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Repository(Path(self.tmp.name))
        patch = mock.patch.object(test_tiers, "ROOT", self.repo.root)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def affected(self, head):
        return test_tiers.affected_test_files(test_tiers.changed_files(self.repo.base, head))

    def test_indirect_import_is_affected(self):
        """A change to contact_batch affects a test that reaches it only through contact_pipeline (inside a test
        function), and one that imports the public alias of the package; a test of another module is not."""
        head = self.repo.commit("newton/_src/solvers/monolithic/contact_batch.py", "X = 2\n")
        self.assertEqual(
            self.affected(head),
            ["newton/tests/test_monolithic_pipeline.py", "newton/tests/test_monolithic_public.py"],
        )

    def test_string_references_data_files_and_dependencies(self):
        """A module run with -m, a code string naming the package, a data file a helper names, and a dependency
        change select the tests that depend on them; imports alone would miss the first three."""
        write(self.repo.root, "scripts/monolithic_reference/run_tool.py", "X = 1\n")
        write(self.repo.root, "scripts/monolithic_reference/gates.py", 'GATES = "fixtures/case.json"\n')
        write(
            self.repo.root,
            "newton/tests/test_monolithic_runs_tool.py",
            'import subprocess, sys\n\n\ndef run():\n    subprocess.run([sys.executable, "-m", "scripts.monolithic_reference.run_tool"])\n',
        )
        write(
            self.repo.root,
            "newton/tests/test_monolithic_probe.py",
            'PROBE = "import newton._src.solvers.monolithic as package"\n',
        )
        write(
            self.repo.root,
            "newton/tests/test_monolithic_gates.py",
            "from scripts.monolithic_reference.gates import GATES\n",
        )
        self.repo.base = self.repo.commit("README", "string references\n")
        tool = self.repo.commit("scripts/monolithic_reference/run_tool.py", "X = 2\n")
        self.assertEqual(self.affected(tool), ["newton/tests/test_monolithic_runs_tool.py"])
        self.repo.base = tool
        solver = self.repo.commit("newton/_src/solvers/monolithic/joint.py", "Y = 2\n")
        self.assertIn("newton/tests/test_monolithic_probe.py", self.affected(solver))
        write(
            self.repo.root,
            "newton/tests/test_monolithic_scripts.py",
            'CODE = "from scripts.monolithic_reference import run_tool"\n',
        )
        self.repo.base = self.repo.commit("README", "a code string naming the namespace package\n")
        tool = self.repo.commit("scripts/monolithic_reference/run_tool.py", "X = 3\n")
        self.assertEqual(
            self.affected(tool),
            ["newton/tests/test_monolithic_runs_tool.py", "newton/tests/test_monolithic_scripts.py"],
        )
        self.repo.base = tool
        data = self.repo.commit("scripts/monolithic_reference/fixtures/case.json", '{"y": 1}\n')
        # gates.py names the file; test_monolithic_scripts reaches gates through the namespace package string.
        self.assertEqual(
            self.affected(data),
            [
                "newton/tests/test_monolithic_gates.py",
                "newton/tests/test_monolithic_joint.py",
                "newton/tests/test_monolithic_scripts.py",
            ],
        )
        self.repo.base = data
        dependencies = self.repo.commit("pyproject.toml", "[project]\n")
        self.assertEqual(len(self.affected(dependencies)), 7)  # every test file

    def test_docstrings_relative_import_module_and_asset_files(self):
        """A docstring naming a package is not a dependency; a relative import_module is an import; a tracked asset
        file a helper names starts from that helper."""
        write(self.repo.root, "newton/tests/test_monolithic_doc.py", '"""Covers newton._src.solvers.monolithic."""\n')
        write(self.repo.root, "scripts/monolithic_reference/method.py", "M = 1\n")
        write(
            self.repo.root,
            "scripts/monolithic_reference/runner.py",
            'import importlib\n\n\ndef load():\n    return importlib.import_module(".method", __package__)\n',
        )
        write(
            self.repo.root,
            "newton/tests/test_monolithic_runner.py",
            "from scripts.monolithic_reference import runner\n",
        )
        write(self.repo.root, "asset/monolithic/files.sha256", "a  x\n")
        write(self.repo.root, "scripts/monolithic_reference/assets.py", 'MANIFEST = "files.sha256"\n')
        write(
            self.repo.root,
            "newton/tests/test_monolithic_assets.py",
            "from scripts.monolithic_reference import assets\n",
        )
        self.repo.base = self.repo.commit("README", "more modules\n")
        joint = self.repo.commit("newton/_src/solvers/monolithic/joint.py", "Y = 5\n")
        self.assertNotIn("newton/tests/test_monolithic_doc.py", self.affected(joint))
        self.repo.base = joint
        method = self.repo.commit("scripts/monolithic_reference/method.py", "M = 2\n")
        self.assertEqual(self.affected(method), ["newton/tests/test_monolithic_runner.py"])
        self.repo.base = method
        manifest = self.repo.commit("asset/monolithic/files.sha256", "b  x\n")
        self.assertEqual(self.affected(manifest), ["newton/tests/test_monolithic_assets.py"])

    def test_data_file_named_only_by_another_data_file(self):
        """A recipe that only a frozen gate file names (by hash) selects the test that reads the gate file; a document
        that mentions the recipe does not pass the change on to what names the document."""
        write(self.repo.root, "scripts/monolithic_reference/fixtures/recipe_v1.json", "{}\n")
        write(self.repo.root, "scripts/monolithic_reference/fixtures/README.md", "recipe_v1.json is the recipe.\n")
        write(self.repo.root, "newton/tests/test_monolithic_readme.py", 'DOC = "fixtures/README.md"\n')
        write(
            self.repo.root,
            "scripts/monolithic_reference/fixtures/gates_frozen_v1.json",
            '{"recipes_sha256": {"recipe_v1.json": "abc"}}\n',
        )
        write(
            self.repo.root,
            "newton/tests/test_monolithic_frozen.py",
            'GATES = "scripts/monolithic_reference/fixtures/gates_frozen_v1.json"\n',
        )
        self.repo.base = self.repo.commit("README", "a gate file naming a recipe\n")
        recipe = self.repo.commit("scripts/monolithic_reference/fixtures/recipe_v1.json", '{"k": 1}\n')
        self.assertEqual(self.affected(recipe), ["newton/tests/test_monolithic_frozen.py"])

    def test_file_name_templates_select_their_data_files(self):
        """A data file an f-string template names selects the template's file; a template without a literal prefix
        (it would match any file) or without a literal extension (an attribute name) selects nothing."""
        write(self.repo.root, "scripts/monolithic_reference/fixtures/material_v7.json", "{}\n")
        write(
            self.repo.root,
            "newton/tests/test_monolithic_versions.py",
            'def recipe(version):\n    return f"fixtures/material_v{version}.json"\n',
        )
        write(
            self.repo.root,
            "newton/tests/test_monolithic_outputs.py",
            'def output(root, name):\n    return root / f"{name}.json"\n\n\n'
            'def key(name):\n    return f"material_{name}"\n',
        )
        self.repo.base = self.repo.commit("README", "templates\n")
        material = self.repo.commit("scripts/monolithic_reference/fixtures/material_v7.json", '{"k": 1}\n')
        self.assertEqual(self.affected(material), ["newton/tests/test_monolithic_versions.py"])

    def test_code_string_imports_count(self):
        """A code string run in a child interpreter that imports a module outside the expanded packages depends on
        it; a string that mentions import but is not code adds nothing and does not fail."""
        write(self.repo.root, "newton/tests/test_monolithic_helper.py", "H = 1\n")
        write(
            self.repo.root,
            "newton/tests/test_monolithic_probe_helper.py",
            'PROBE = r"""\ndef main():\n    from newton.tests import test_monolithic_helper as helper\n'
            '    print(helper.H)\n"""\nMESSAGE = "cannot import the solver"\n',
        )
        self.repo.base = self.repo.commit("README", "a probe\n")
        helper = self.repo.commit("newton/tests/test_monolithic_helper.py", "H = 2\n")
        self.assertEqual(
            self.affected(helper),
            ["newton/tests/test_monolithic_helper.py", "newton/tests/test_monolithic_probe_helper.py"],
        )

    def test_untracked_files_make_a_head_selection_refuse(self):
        write(self.repo.root, "newton/tests/test_monolithic_untracked.py", "import unittest\n")
        with self.assertRaisesRegex(RuntimeError, "not a clean"):
            test_tiers.selection("cpu-unit", base=None, head=self.repo.head())

    def test_collection_keeps_a_chosen_gpu_and_drops_a_hidden_one(self):
        seen = []

        def fake_run(argv, **kwargs):
            seen.append(kwargs["env"].get("CUDA_VISIBLE_DEVICES"))
            return subprocess.CompletedProcess(argv, 0, stdout="TT_COLLECT_CUDA true\nCOLLECT []\n", stderr="")

        for inherited, expected in (("", None), ("1", "1")):
            with (
                mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": inherited}),
                mock.patch.object(test_tiers.subprocess, "run", fake_run),
            ):
                test_tiers.collect(cuda=True, require_cuda=True)
            self.assertEqual(seen[-1], expected)

    def test_slow_entries_have_a_known_disposition(self):
        entry = {"id": "TestJoint.test_joint", "seconds": {"cpu": 45.0}, "reason": "long", "guarded_by": ["x"]}
        for disposition in (None, "Whole", "split"):
            with self.subTest(disposition=disposition):
                self.repo.lists(slow=[{**entry, "disposition": disposition} if disposition else entry])
                with self.assertRaisesRegex(ValueError, "'disposition' is not one of"):
                    test_tiers.slow_tests()
        self.repo.lists(slow=[{**entry, "disposition": "shortened"}])
        self.assertEqual(list(test_tiers.slow_tests()), ["TestJoint.test_joint"])

    def test_whole_slow_entries_name_their_gap(self):
        entry = {"id": "TestJoint.test_joint", "seconds": {"cpu": 45.0}, "reason": "long", "guarded_by": ["x"]}
        self.repo.lists(slow=[{**entry, "disposition": "whole"}])
        with self.assertRaisesRegex(ValueError, "without a 'gap'"):
            test_tiers.slow_tests()
        self.repo.lists(slow=[{**entry, "disposition": "whole", "gap": "no fast test covers it"}])
        self.assertEqual(list(test_tiers.slow_tests()), ["TestJoint.test_joint"])

    def test_slow_guards_must_be_collected_fast_tests(self):
        """TT stage pre-review: a renamed or removed guard left a slow test without a fast guard and nothing reported
        it. A guard must be collected on some device and must not itself be slow; without a CUDA collection the
        guards it cannot see are unchecked, not problems."""
        slow = {
            "TestA.test_long_cpu": {"guarded_by": ["TestA.test_short_cpu", "TestA.test_short_cuda_0"]},
            "TestB.test_long": {"guarded_by": ["TestB.test_renamed"]},
            "TestC.test_long": {"guarded_by": ["TestA.test_long_cpu"]},
        }
        collected = {
            "cpu": ["TestA.test_short_cpu", "TestA.test_long_cpu", "TestC.test_long"],
            "cuda": ["TestA.test_short_cuda_0"],
        }
        problems, unchecked = test_tiers.guard_problems(slow, collected)
        self.assertEqual(
            problems,
            [
                "slow test TestB.test_long: guard TestB.test_renamed is not collected",
                "slow test TestC.test_long: guard TestA.test_long_cpu is itself a slow test",
            ],
        )
        self.assertEqual(unchecked, [])
        problems, unchecked = test_tiers.guard_problems(slow, {"cpu": collected["cpu"]})
        self.assertEqual(unchecked, ["TestA.test_short_cuda_0", "TestB.test_renamed"])
        self.assertEqual(problems, ["slow test TestC.test_long: guard TestA.test_long_cpu is itself a slow test"])

    def test_deleted_module_selects_its_importers(self):
        git(self.repo.root, "rm", "-q", "newton/_src/solvers/monolithic/joint.py")
        git(self.repo.root, "commit", "-qm", "delete joint")
        self.assertEqual(self.affected(self.repo.head()), ["newton/tests/test_monolithic_joint.py"])

    def test_cuda_affected_needs_cuda(self):
        head = self.repo.commit("newton/_src/solvers/monolithic/contact_batch.py", "X = 2\n")
        with (
            mock.patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": ""}),
            mock.patch.object(test_tiers, "collect") as fake,
        ):
            fake.side_effect = lambda cuda, require_cuda=False: real_collect(cuda=False, require_cuda=require_cuda)
            with self.assertRaisesRegex(test_tiers.NoCudaError, "sees no CUDA device"):
                test_tiers.selection("cuda-affected", base=self.repo.base, head=head)

    def test_changed_package_init_affects_importers_of_its_modules(self):
        """A changed package __init__ affects every test importing one of its modules, without following further."""
        head = self.repo.commit("newton/_src/solvers/monolithic/__init__.py", "from .solver import Solver  # edited\n")
        self.assertEqual(
            self.affected(head),
            [
                "newton/tests/test_monolithic_joint.py",
                "newton/tests/test_monolithic_pipeline.py",
                "newton/tests/test_monolithic_public.py",
            ],
        )

    def test_changed_test_file_and_named_data_file_are_affected(self):
        head = self.repo.commit("scripts/monolithic_reference/fixtures/case.json", '{"x": 1}\n')
        self.assertEqual(self.affected(head), ["newton/tests/test_monolithic_joint.py"])
        self.repo.base = head
        head = self.repo.commit("newton/tests/test_monolithic_public.py", "import unittest\n")
        self.assertEqual(self.affected(head), ["newton/tests/test_monolithic_public.py"])

    def test_working_tree_changes_count_without_head(self):
        write(self.repo.root, "newton/_src/solvers/monolithic/joint.py", "Y = 3\n")
        self.assertEqual(self.affected(None), ["newton/tests/test_monolithic_joint.py"])

    def test_cpu_unit_drops_slow_tests_and_lists_expected_skips(self):
        self.repo.lists(
            slow=[
                {
                    "id": "TestJoint.test_joint",
                    "seconds": {"cpu": 45.0},
                    "reason": "long",
                    "guarded_by": ["x"],
                    "disposition": "whole",
                    "gap": "none",
                }
            ],
            skips=[{"id": "TestPipeline.test_cuda_path", "kinds": ["cpu-unit"], "reason": "needs CUDA"}],
        )
        head = self.repo.commit("README", "lists\n")
        selected = test_tiers.selection("cpu-unit", base=None, head=head)
        self.assertEqual(selected["slow"], ["TestJoint.test_joint"])
        self.assertNotIn("TestJoint.test_joint", selected["tests"])
        self.assertIn("TestJoint.test_fixture_cuda", selected["tests"])
        self.assertEqual(selected["expected_skips"], ["TestPipeline.test_cuda_path", "TestPipelineCUDA.test_graph"])
        # A listed runtime skip carries the text its skip message must contain (ci.py pr checks it).
        self.assertEqual(selected["skip_messages"], {"TestPipeline.test_cuda_path": "needs CUDA"})

    def test_cuda_affected_keeps_cuda_tests_of_affected_files(self):
        head = self.repo.commit("newton/_src/solvers/monolithic/contact_batch.py", "X = 2\n")
        with mock.patch.object(test_tiers, "REQUIRE_CUDA", False):  # the selection logic, on any machine
            selected = test_tiers.selection("cuda-affected", base=self.repo.base, head=head)
        self.assertEqual(
            selected["tests"],
            ["TestPipeline.test_cuda_path", "TestPipelineCUDA.test_graph", "TestPublic.test_solver_cuda"],
        )
        self.assertEqual(selected["expected_skips"], ["TestPipelineCUDA.test_graph"])
        with self.assertRaisesRegex(ValueError, "needs a base"), mock.patch.object(test_tiers, "REQUIRE_CUDA", False):
            test_tiers.selection("cuda-affected", base=None, head=head)
        cpu = test_tiers.selection("cpu-affected", base=self.repo.base, head=head)
        self.assertEqual(
            cpu["tests"],
            [
                "TestPipeline.test_cpu_path",
                "TestPipeline.test_cuda_path",
                "TestPipelineCUDA.test_graph",
                "TestPublic.test_solver_cuda",
            ],
        )

    def test_refusals_name_the_problem(self):
        head = self.repo.head()
        with self.assertRaisesRegex(ValueError, "unknown kind"):
            test_tiers.selection("cpu", base=None, head=head)
        write(self.repo.root, "newton/_src/solvers/monolithic/joint.py", "Y = 4\n")
        with self.assertRaisesRegex(RuntimeError, "not a clean"):
            test_tiers.selection("cpu-unit", base=None, head=head)
        git(self.repo.root, "checkout", "--", ".")
        self.repo.lists(slow=[{"id": "TestJoint.test_joint", "seconds": {"cpu": 45.0}, "reason": "long"}])
        with self.assertRaisesRegex(ValueError, r"'TestJoint.test_joint' misses \['guarded_by'\]"):
            test_tiers.slow_tests()
        write(
            self.repo.root,
            "newton/tests/test_monolithic_twin.py",
            "import unittest\n\n\nclass TestJoint(unittest.TestCase):\n    def test_joint(self):\n        pass\n",
        )
        with self.assertRaisesRegex(ValueError, "duplicated test ids"):
            test_tiers.collect(cuda=False)


class TestJunitFormat(unittest.TestCase):
    def test_collected_ids_match_the_junit(self):
        """The ids selection collects are the ids a real newton.tests junit writes, and the E2 judge reads them so."""
        ids, cases = tt_acceptance.junit_cases(JUNIT_SAMPLE)
        collected = {row["id"]: row for row in test_tiers.collect(cuda=False)}
        for test in ids:
            with self.subTest(test):
                self.assertIn(test, collected)
        self.assertTrue(collected["TestQuickScenesCUDA.test_sharpa_window_two_steps"]["decorator_skip"])
        self.assertEqual(cases["TestQuickScenesCUDA.test_sharpa_window_two_steps"], "skipped")
        self.assertFalse(collected["TestJointFloatingDrive.test_target_conventions_cpu"]["decorator_skip"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
