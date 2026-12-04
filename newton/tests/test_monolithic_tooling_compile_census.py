# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compile census: cache inventory, Warp load-line parsing, module hash counting and the stage TT E1 verdict."""

import copy
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts.monolithic_reference import compile_census as census_tool

WORKLOAD = json.loads(census_tool.WORKLOAD.read_text())
GATE = "newton._src.solvers.monolithic.tet_assembly"
HEAD = "a" * 40
OLD_HEAD = "b" * 40

PROBE_MODULE = """
from typing import Any

import warp as wp


@wp.kernel
def fill(a: wp.array[Any]):
    i = wp.tid()
    a[i] = a.dtype(2.0)
"""
DECLARE = """
wp.overload(fill, {"a": wp.array[wp.float32]})
wp.overload(fill, {"a": wp.array[wp.float64]})
"""
PROBE_RUN = """
import sys

import warp as wp

sys.path.insert(0, sys.argv[1])
import census_probe  # noqa: E402

for dtype in (wp.float64, wp.float32):
    a = wp.zeros(4, dtype=dtype, device="cpu")
    wp.launch(census_probe.fill, dim=4, inputs=[a], device="cpu")
    assert a.numpy()[0] == 2.0
"""


def _census(head=HEAD, *, hashes=1, items=None, start_entries=0, device="cuda:0"):
    """A census record as ``run`` writes it, with one gate module built under ``hashes`` content hashes."""
    worktree = "/w/Monolithic-tt"
    return {
        "schema": census_tool.SCHEMA,
        "tool": str(census_tool.TOOL),
        "tool_sha256": census_tool.sha256(census_tool.TOOL),
        "worktree": worktree,
        "newton_file": worktree + "/newton/__init__.py",
        "warp_version": WORKLOAD["warp_version"],
        "device": device,
        "cache": "/cache/e1",
        "start_cache_entries": start_entries,
        "workload": {"path": "w.json", "sha256": "c" * 64, "frozen": True, "version": 1},
        "filtered": False,
        "source": {"start": {"head": head, "status": []}, "end": {"head": head, "status": []}},
        "items": items
        if items is not None
        else [{"id": "quick-fp64", "status": "PASS", "returncode": 0, "compiled": 0, "new_builds": 0}],
        "modules": {
            GATE: {"hashes": [f"{i:07x}" for i in range(hashes)], "compiled": hashes, "compile_s": 1.0 * hashes},
            "warp._src.utils": {"hashes": ["1111111", "2222222"], "compiled": 2, "compile_s": 0.1},
        },
        "gate_summary": {"multi_hash": {GATE: hashes} if hashes > 1 else {}},
    }


def _judge(first=None, second=None, negative="default"):
    first = first or _census()
    second = second or _census()
    negative = _census(OLD_HEAD, hashes=49) if negative == "default" else negative
    return census_tool.verdict(first, second, negative, workload=WORKLOAD)


class TestCensusInventory(unittest.TestCase):
    def test_inventory_classifies_builds_by_their_binaries(self):
        """A build directory counts for the CPU with an ``.o``, for CUDA with a ``.cubin``/``.ptx``; any version
        subdirectory counts; a directory without a binary or with another name is not a build."""

        def build(name, *suffixes):
            path = root / name
            path.mkdir(parents=True)
            for suffix in suffixes:
                (path / f"{name}{suffix}").touch()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "1.17.0"
            build("wp_newton._src.solvers.monolithic.tet_assembly_07084da", ".cu", ".meta", ".sm120.cubin")
            build("wp_newton._src.solvers.monolithic.tet_assembly_1234567", ".cpp", ".cpu2a6e475d.o", ".meta")
            build("wp_freeze_step_forces_56e3b027_2173bdf", ".cu", ".meta", ".sm120.ptx")
            build("wp_newton._src.solvers.monolithic.bsr_abcdef0", ".cpp", ".meta")  # compile not finished
            build("wp_newton._src.solvers.monolithic.bsr_abcdef0_p4242", ".cpp", ".o")  # not a build name
            found = census_tool.inventory(folder)
        self.assertEqual(
            found,
            {
                ("cuda", "newton._src.solvers.monolithic.tet_assembly", "07084da"),
                ("cpu", "newton._src.solvers.monolithic.tet_assembly", "1234567"),
                ("cuda", "freeze_step_forces_56e3b027", "2173bdf"),
            },
        )

    def test_load_lines_and_gate_scope(self):
        """Parse compiled and cached loads per device; gate modules are the solver, reference scripts and unique kernels."""
        text = textwrap.dedent(
            """\
            Module newton._src.solvers.monolithic.contact_batch 5f22d31 load on device 'cuda:0' took 1539.50 ms  (compiled)
            noise Module test_x f6f3f8d load on device 'cpu' took 29.42 ms  (cached)
            """
        )
        loads = census_tool.parse_log(text)
        self.assertEqual([(x["device"], x["kind"]) for x in loads], [("cuda:0", "compiled"), ("cpu", "cached")])
        counts = census_tool.module_counts(set(), loads, "cuda:0")
        self.assertEqual(counts["newton._src.solvers.monolithic.contact_batch"]["compiled"], 1)
        self.assertNotIn("test_x", counts)
        for name, gate in (
            ("newton._src.solvers.monolithic.producers", True),
            ("scripts.monolithic_reference.quick_scenes", True),
            ("freeze_step_forces_56e3b027", True),
            ("_make_products_kernel__locals__products_kernel_f7269c54", True),
            ("newton.examples.cable.example_monolithic_cable_helix", True),
            ("newton._src.geometry.kernels", False),
            ("warp._src.utils", False),
        ):
            with self.subTest(name):
                self.assertEqual(census_tool.is_gate(name, WORKLOAD), gate)

    def test_workload_copy_outside_checkout_is_not_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            copy_path = Path(folder) / "workload.json"
            copy_path.write_bytes(census_tool.WORKLOAD.read_bytes())
            self.assertFalse(census_tool.workload_identity(copy_path)["frozen"])


class TestCensusProbe(unittest.TestCase):
    """A real CPU build: lazily created overloads give the module two hashes, declared overloads one."""

    def _hashes(self, declare):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "census_probe.py").write_text(PROBE_MODULE + (DECLARE if declare else ""))
            script = folder / "probe_run.py"
            script.write_text(PROBE_RUN)
            items = [{"id": "probe", "argv": ["{python}", "-B", str(script), str(folder)]}]
            env = {k: v for k, v in os.environ.items() if k != "WARP_CACHE_PATH"}
            records, loads = census_tool.execute_items(
                items, device="cpu", cache=folder / "cache", output=folder, env=env
            )
            self.assertEqual(records[0]["status"], "PASS", (folder / "probe.log").read_text()[-2000:])
            counts = census_tool.module_counts(census_tool.inventory(folder / "cache"), loads, "cpu")
            cached = census_tool.module_counts(census_tool.inventory(folder / "cache"), [], "cpu")
            # The cache listing alone finds the builds the load lines report.
            self.assertEqual(cached["census_probe"]["hashes"], counts["census_probe"]["hashes"])
            self.assertEqual(counts["census_probe"]["compiled"], len(counts["census_probe"]["hashes"]))
            return counts["census_probe"]["hashes"]

    def test_lazy_overloads_build_two_hashes(self):
        self.assertEqual(len(self._hashes(declare=False)), 2)

    def test_declared_overloads_build_one_hash(self):
        self.assertEqual(len(self._hashes(declare=True)), 1)

    def test_absent_required_item_is_not_present(self):
        with tempfile.TemporaryDirectory() as folder:
            items = [{"id": "warm", "requires": "no/such/file.py", "argv": ["{python}", "-c", "pass"]}]
            records, _ = census_tool.execute_items(items, device="cpu", cache=Path(folder) / "c", output=folder)
        self.assertEqual(records[0]["status"], "NOT_PRESENT")


class TestCensusVerdict(unittest.TestCase):
    def assertFails(self, result, text):
        self.assertEqual(result["conclusion"], "FAIL", result)
        self.assertTrue(any(text in reason for reason in result["fail"]), result["fail"])

    def test_stable_hashes_pass(self):
        result = _judge()
        self.assertEqual(result["conclusion"], "PASS", result)
        self.assertEqual(result["negative_control"]["head"], OLD_HEAD)

    def test_verdict_records_tool_identity(self):
        """The verdict names its tool and sha256; a census written by another tool is refused."""
        result = _judge()
        self.assertEqual(result["tool_sha256"], census_tool.sha256(census_tool.TOOL))
        other = _census()
        other["tool_sha256"] = "0" * 64
        self.assertFails(_judge(first=other), "another census tool")

    def test_dirty_tree_is_refused(self):
        dirty = _census()
        dirty["source"]["end"]["status"] = [" M newton/_src/solvers/monolithic/cloth.py"]
        self.assertFails(_judge(second=dirty), "dirty checkout")

    def test_source_change_during_run_is_refused(self):
        moved = _census()
        moved["source"]["end"]["head"] = OLD_HEAD
        self.assertFails(_judge(first=moved), "source changed")

    def test_second_run_on_another_commit_or_cache_is_refused(self):
        self.assertFails(_judge(second=_census(OLD_HEAD)), "another commit")
        other = _census()
        other["cache"] = "/cache/other"
        self.assertFails(_judge(second=other), "another device or cache")

    def test_newton_import_outside_worktree_is_refused(self):
        outside = _census()
        outside["newton_file"] = "/w/Monolithic-refactor/newton/__init__.py"
        self.assertFails(_judge(first=outside), "outside")

    def test_modified_workload_copy_is_refused(self):
        copied = _census()
        copied["workload"]["frozen"] = False
        self.assertFails(_judge(first=copied), "differs from the committed file")

    def test_missing_workload_item_is_fail(self):
        for status in ("NOT_PRESENT", "FAILED"):
            with self.subTest(status):
                items = [{"id": "warm", "status": status}]
                self.assertFails(_judge(first=_census(items=items)), "not run or failed")
        filtered = _census()
        filtered["filtered"] = True
        self.assertFails(_judge(first=filtered), "filtered")

    def test_missing_gate_is_fail(self):
        empty = _census()
        empty["modules"] = {"warp._src.utils": {"hashes": ["1111111"], "compiled": 1, "compile_s": 0.1}}
        self.assertFails(_judge(first=empty), "no gate module")

    def test_several_hashes_or_second_run_builds_fail(self):
        self.assertFails(_judge(first=_census(hashes=2)), "several hashes")
        items = [{"id": "quick-fp64", "status": "PASS", "returncode": 0, "compiled": 3, "new_builds": 1}]
        self.assertFails(_judge(second=_census(items=items)), "second run compiled 3")

    def test_negative_control_without_provenance_is_refused(self):
        self.assertFails(_judge(negative=None), "negative control missing")
        self.assertFails(_judge(negative=_census(OLD_HEAD, hashes=1)), "negative control has no gate module")
        self.assertFails(_judge(negative=_census(HEAD, hashes=49)), "on the judged commit")
        self.assertFails(_judge(negative=_census(OLD_HEAD, hashes=49, device="cpu")), "negative control has no gate")

    def test_nonempty_start_cache_is_diagnostic(self):
        result = _judge(first=_census(start_entries=12))
        self.assertEqual(result["conclusion"], "DIAGNOSTIC", result)

    def test_outside_acceptance_configuration_is_diagnostic(self):
        other = _census()
        other["warp_version"] = "1.18.0"
        result = _judge(first=other, second=copy.deepcopy(other))
        self.assertEqual(result["conclusion"], "DIAGNOSTIC", result)


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]])
