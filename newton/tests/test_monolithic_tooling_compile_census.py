# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compile census: cache inventory, Warp load-line parsing, module hash counting and the stage TT E1 verdict."""

import copy
import hashlib
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts.monolithic_reference import compile_census as census_tool

WORKLOAD = json.loads(census_tool.WORKLOAD.read_text())
WORKLOAD_JSON = hashlib.sha256(json.dumps(WORKLOAD, sort_keys=True).encode()).hexdigest()
GATE = "newton._src.solvers.monolithic.tet_assembly"
OTHER_GATE = "newton._src.solvers.monolithic.contact_batch"
EXPECTED = [GATE, OTHER_GATE]
HEAD = "a" * 40
OLD_HEAD = "b" * 40
CUDA_ITEMS = [i["id"] for i in WORKLOAD["items"] if "cuda:0" in i["devices"]]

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


def _tree(head):
    return census_tool.REFERENCE_SOLVER_TREE if head == OLD_HEAD else "f" * 40


def _census(head=HEAD, *, hashes=1, items=None, start_entries=0, device="cuda:0"):
    """A census record as ``run`` writes it, with one gate module built under ``hashes`` content hashes."""
    worktree = "/w/Monolithic-tt"
    if items is None:
        ids = CUDA_ITEMS if device == "cuda:0" else [i["id"] for i in WORKLOAD["items"] if "cpu" in i["devices"]]
        items = [{"id": i, "status": "PASS", "returncode": 0, "compiled": 0, "new_builds": 0} for i in ids]
    return {
        "schema": census_tool.SCHEMA,
        "tool": str(census_tool.TOOL),
        "tool_sha256": census_tool.sha256(census_tool.TOOL),
        "counter_sha256": census_tool.counter_sha256(),
        "worktree": worktree,
        "newton_file": worktree + "/newton/__init__.py",
        "warp_version": WORKLOAD["warp_version"],
        "device": device,
        "device_identity": {"name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "arch": 120},
        "cache": "/cache/e1",
        "start_cache_entries": start_entries,
        "workload": {"path": "w.json", "sha256": census_tool.WORKLOAD_V1_SHA256, "frozen": True, "version": 1},
        "workload_json_sha256": WORKLOAD_JSON,
        "filtered": False,
        "source": {"start": {"head": head, "status": []}, "end": {"head": head, "status": []}},
        "env": {"WARP_CACHE_PATH": "/cache/e1"},
        "items": items,
        "modules": {
            GATE: {"hashes": [f"{i:07x}" for i in range(hashes)], "compiled": hashes, "compile_s": 1.0 * hashes},
            OTHER_GATE: {"hashes": ["abcdef0"], "compiled": 1, "compile_s": 1.0},
            "warp._src.utils": {"hashes": ["1111111", "2222222"], "compiled": 2, "compile_s": 0.1},
        },
        "gate_summary": {"multi_hash": {GATE: hashes} if hashes > 1 else {}},
    }


SCAN = {"newton_file": "/w/Monolithic-tt/newton/__init__.py", "head": HEAD, "status": []}


def _judge(first=None, second=None, negative="default", workload=None, expected=None, scan=None):
    first = first or _census()
    second = second or _census()
    if negative == "default":
        negative = _census(OLD_HEAD, hashes=49)
        negative["items"][0]["status"] = "NOT_PRESENT"  # the baseline predates warm
    return census_tool.verdict(
        first,
        second,
        negative,
        workload=WORKLOAD if workload is None else workload,
        expected_modules=EXPECTED if expected is None else expected,
        scan=SCAN if scan is None else scan,
        tree_of=_tree,
    )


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

    def test_load_lines_duplicates_and_gate_scope(self):
        """Parse compiled and cached loads per device; a hash compiled twice is one build and one duplicate; gate
        modules are the solver, reference scripts, Monolithic examples and the two unique kernels."""
        text = textwrap.dedent(
            """\
            Module newton._src.solvers.monolithic.contact_batch 5f22d31 load on device 'cuda:0' took 1539.50 ms  (compiled)
            Module newton._src.solvers.monolithic.contact_batch 5f22d31 load on device 'cuda:0' took 1500.00 ms  (compiled)
            noise Module test_x f6f3f8d load on device 'cpu' took 29.42 ms  (cached)
            """
        )
        loads = census_tool.parse_log(text)
        self.assertEqual([(x["device"], x["kind"]) for x in loads], [("cuda:0", "compiled")] * 2 + [("cpu", "cached")])
        record = census_tool.module_counts(set(), loads, "cuda:0")["newton._src.solvers.monolithic.contact_batch"]
        self.assertEqual((record["hashes"], record["compiled"], record["duplicate_compiles"]), (["5f22d31"], 2, 1))
        self.assertNotIn("test_x", census_tool.module_counts(set(), loads, "cuda:0"))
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

    def test_pinned_workload_is_the_committed_file(self):
        """The approved workload sha256 is the file's; a copy outside the checkout is not 'frozen'."""
        self.assertEqual(census_tool.sha256(census_tool.WORKLOAD), census_tool.WORKLOAD_V1_SHA256)
        with tempfile.TemporaryDirectory() as folder:
            copy_path = Path(folder) / "workload.json"
            copy_path.write_bytes(census_tool.WORKLOAD.read_bytes())
            self.assertFalse(census_tool.workload_identity(copy_path)["frozen"])

    def test_import_scan_lists_solver_modules_with_kernels(self):
        expected = census_tool.expected_gate_modules()
        self.assertIn(GATE, expected)
        self.assertIn("newton._src.solvers.monolithic.contact_pool", expected)
        self.assertNotIn("newton._src.solvers.monolithic.config", expected)  # no kernel there
        self.assertEqual(census_tool.solver_tree("765ac1e1"), census_tool.REFERENCE_SOLVER_TREE)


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
        self.assertEqual(result["device_identity"]["arch"], 120)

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

    def test_second_run_on_another_commit_cache_or_device_is_refused(self):
        self.assertFails(_judge(second=_census(OLD_HEAD)), "another commit")
        other = _census()
        other["cache"] = "/cache/other"
        self.assertFails(_judge(second=other), "another device or cache")
        gpu = _census()
        gpu["device_identity"] = {"name": "NVIDIA RTX 5880 Ada Generation", "arch": 89}
        self.assertFails(_judge(second=gpu), "device identity")

    def test_newton_import_outside_worktree_is_refused(self):
        outside = _census()
        outside["newton_file"] = "/w/Monolithic-refactor/newton/__init__.py"
        self.assertFails(_judge(first=outside), "outside")

    def test_modified_workload_copy_is_refused(self):
        copied = _census()
        copied["workload"]["frozen"] = False
        self.assertFails(_judge(first=copied), "differs from the committed file")

    def test_workload_not_d1_frozen_is_refused(self):
        """A committed edit of the workload (another sha256 than the approved v1) is refused."""
        edited = _census()
        edited["workload"]["sha256"] = "e" * 64
        self.assertFails(_judge(first=edited), "not the approved v1")

    def test_verdict_workload_differs_from_census_is_refused(self):
        """Judging with a narrowed workload than the run used is refused, even if it would hide a multi-hash."""
        narrowed = copy.deepcopy(WORKLOAD)
        narrowed["gate_prefixes"] = ["scripts.monolithic_reference."]
        result = _judge(first=_census(hashes=3), workload=narrowed)
        self.assertFails(result, "not the one the run used")

    def test_census_items_differ_from_workload_is_fail(self):
        for items in ([], [{"id": "quick-fp64", "status": "PASS"}]):
            with self.subTest(items=len(items)):
                self.assertFails(_judge(first=_census(items=items)), "not the workload's items")

    def test_missing_workload_item_is_fail(self):
        for status in ("NOT_PRESENT", "FAILED"):
            with self.subTest(status):
                census = _census()
                census["items"][0]["status"] = status
                self.assertFails(_judge(first=census), "not run or failed")
        filtered = _census()
        filtered["filtered"] = True
        self.assertFails(_judge(first=filtered), "filtered")

    def test_missing_gate_is_fail(self):
        empty = _census()
        empty["modules"] = {"warp._src.utils": {"hashes": ["1111111"], "compiled": 1, "compile_s": 0.1}}
        self.assertFails(_judge(first=empty), "no gate module")
        self.assertFails(_judge(expected=[*EXPECTED, "newton._src.solvers.monolithic.cloth"]), "not built")
        self.assertFails(_judge(expected=[]), "empty import scan")

    def test_expected_modules_from_another_checkout_is_refused(self):
        """The import scan must come from the judged checkout at the judged commit."""
        self.assertFails(
            _judge(scan={**SCAN, "newton_file": "/w/Monolithic-refactor/newton/__init__.py"}), "import scan used"
        )
        self.assertFails(_judge(scan={**SCAN, "head": OLD_HEAD}), "import scan at")
        self.assertFails(_judge(scan={**SCAN, "status": [" D newton/_src/solvers/monolithic/aabb.py"]}), "dirty")
        self.assertFails(_judge(scan={"newton_file": SCAN["newton_file"], "head": HEAD}), "dirty or unrecorded")

    def test_scan_error_writes_a_fail_verdict(self):
        import subprocess  # noqa: PLC0415

        def broken(newton_file):
            raise subprocess.CalledProcessError(128, ["git", "rev-parse"])

        original = census_tool.scan_identity
        with tempfile.TemporaryDirectory() as temporary:
            paths = {}
            for label in ("first", "second", "negative"):
                paths[label] = Path(temporary) / f"{label}.json"
                paths[label].write_text(json.dumps(_census()))
            out = Path(temporary) / "verdict.json"
            try:
                census_tool.scan_identity = broken
                argv = ["verdict", "--first", str(paths["first"]), "--second", str(paths["second"])]
                code = census_tool.main([*argv, "--negative-control", str(paths["negative"]), "--output", str(out)])
            finally:
                census_tool.scan_identity = original
            verdict = json.loads(out.read_text())
        self.assertEqual(code, 1)
        self.assertEqual(verdict["conclusion"], "FAIL")
        self.assertIn("CalledProcessError", verdict["fail"][0])

    def test_counter_covers_census_fields(self):
        """The counter hash changes with the code that writes a census record (run and its helpers), not with the
        verdict."""
        before = census_tool.counter_sha256()
        original_run, original_verdict = census_tool.run, census_tool.verdict

        def run(**kwargs):  # a census that would count the whole cache
            return original_run(**kwargs)

        def verdict(*args, **kwargs):
            return original_verdict(*args, **kwargs)

        try:
            census_tool.verdict = verdict
            self.assertEqual(census_tool.counter_sha256(), before)
            census_tool.run = run
            self.assertNotEqual(census_tool.counter_sha256(), before)
        finally:
            census_tool.run, census_tool.verdict = original_run, original_verdict

    def test_second_run_without_counters_is_fail(self):
        for compiled, new_builds in ((None, 0), (False, 0), (-1, 1), (0, "0")):
            with self.subTest(compiled=compiled, new_builds=new_builds):
                second = _census()
                second["items"][1].update(compiled=compiled, new_builds=new_builds)
                self.assertFails(_judge(second=second), "lacks non-negative build counters")

    def test_missing_environment_is_fail(self):
        for target in ("first", "negative"):
            with self.subTest(target):
                census = _census() if target == "first" else _census(OLD_HEAD, hashes=49)
                del census["env"]
                self.assertFails(_judge(**{target: census}), "environment not recorded")

    def test_several_hashes_or_second_run_builds_fail(self):
        self.assertFails(_judge(first=_census(hashes=2)), "several hashes")
        second = _census()
        second["items"][1].update(compiled=3, new_builds=1)
        self.assertFails(_judge(second=second), "second run compiled 3")

    def test_negative_control_without_provenance_is_refused(self):
        self.assertFails(_judge(negative=None), "negative control missing")
        self.assertFails(_judge(negative=_census(OLD_HEAD, hashes=1)), "negative control has no gate module")
        self.assertFails(_judge(negative=_census(HEAD, hashes=49)), "on the judged commit")
        self.assertFails(_judge(negative=_census(OLD_HEAD, hashes=49, device="cpu")), "negative control has no gate")
        other_tree = _census("c" * 40, hashes=49)
        self.assertFails(_judge(negative=other_tree), "trunk 765ac1e1 solver tree")
        warm = _census(OLD_HEAD, hashes=49, start_entries=5)
        self.assertFails(_judge(negative=warm), "empty cache")
        broken = _census(OLD_HEAD, hashes=49)
        broken["items"][1]["status"] = "FAILED"
        self.assertFails(_judge(negative=broken), "failed workload items")
        for change, text in (
            (lambda c: c.update(counter_sha256="0" * 64), "another counter"),
            (lambda c: c.pop("counter_sha256"), "another counter"),
            (lambda c: c["source"]["end"].update(status=[" M x.py"]), "dirty checkout"),
            (lambda c: c["workload"].update(sha256="e" * 64), "another workload"),
            (lambda c: c.update(warp_version="1.16.0"), "another Warp version"),
            (lambda c: c.update(device_identity={"name": "other", "arch": 89}), "another device"),
            (lambda c: c["source"]["end"].update(head="c" * 40), "source changed during its run"),
            (lambda c: c["workload"].update(frozen=False), "another workload"),
            (lambda c: c.update(newton_file="/elsewhere/newton/__init__.py"), "outside its checkout"),
            (lambda c: c.update(items=[]), "negative control items"),
            (lambda c: c["env"].update(WARP_MODE="debug"), "WARP_* overrides"),
        ):
            with self.subTest(text):
                negative = _census(OLD_HEAD, hashes=49)
                change(negative)
                self.assertFails(_judge(negative=negative), text)

    def test_nonempty_start_cache_is_diagnostic(self):
        result = _judge(first=_census(start_entries=12))
        self.assertEqual(result["conclusion"], "DIAGNOSTIC", result)

    def test_outside_acceptance_configuration_is_diagnostic(self):
        other = _census()
        other["warp_version"] = "1.18.0"
        negative = _census(OLD_HEAD, hashes=49)
        negative["warp_version"] = "1.18.0"
        result = _judge(first=other, second=copy.deepcopy(other), negative=negative)
        self.assertEqual(result["conclusion"], "DIAGNOSTIC", result)
        tuned = _census()
        tuned["env"]["WARP_OPTIMIZATION_LEVEL"] = "1"
        self.assertEqual(_judge(first=tuned)["conclusion"], "DIAGNOSTIC")


if __name__ == "__main__":
    unittest.main(verbosity=2, argv=[sys.argv[0]])
