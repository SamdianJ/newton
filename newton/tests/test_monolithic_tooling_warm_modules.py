# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""warm_modules loads every Monolithic kernel module once and names any module that fails to load."""

import inspect
import types
import unittest
from unittest import mock

import warp as wp

from scripts.monolithic_reference import warm_modules


class TestWarmModules(unittest.TestCase):
    def test_modules_are_loaded_with_their_final_hash(self):
        """Every module is loaded after all imports, so its hash at load is the one solver runs build."""
        hashes = {}

        def record(module=None, device=None, block_dim=None, **kwargs):
            self.assertEqual(block_dim, 1)  # as a CPU launch builds it
            hashes[module.name] = module.hash_module()

        with mock.patch.object(wp, "load_module", record):
            warm_modules.warm("cpu")
        for name, digest in hashes.items():
            with self.subTest(name):
                self.assertEqual(wp.get_module(name).hash_module(), digest)

    def test_cuda_loads_at_the_launch_block_size(self):
        """On CUDA every module is loaded at wp.launch's default block size, as solver launches build it, and the
        modules with warp-per-item launches also at those launches' block size."""
        sizes = {}

        def record(module=None, device=None, block_dim=None, **kwargs):
            sizes.setdefault(module.name, []).append(block_dim)

        with (
            mock.patch.object(wp, "get_device", return_value=types.SimpleNamespace(is_cpu=False)),
            mock.patch.object(wp, "load_module", record),
        ):
            warm_modules.warm("cuda:0")
        default = inspect.signature(wp.launch).parameters["block_dim"].default
        self.assertLessEqual(set(warm_modules.EXTRA_CUDA_BLOCK_DIMS), set(sizes))
        for name, loaded in sizes.items():
            with self.subTest(name):
                self.assertEqual(loaded, [default, *warm_modules.EXTRA_CUDA_BLOCK_DIMS.get(name, ())])

    def test_every_kernel_module_once_and_failures_named(self):
        calls = []

        def fake_load(module=None, device=None, block_dim=None, **kwargs):
            calls.append(module.name)
            if module.name.endswith(".tet_assembly"):
                raise RuntimeError("compile error")

        with mock.patch.object(wp, "load_module", fake_load):
            report = warm_modules.warm("cpu")
        self.assertEqual(len(calls), len(set(calls)), "a module was loaded twice")
        self.assertIn("newton._src.solvers.monolithic.contact_pool", report["loaded"])
        self.assertTrue(any(name.startswith("freeze_step_forces") for name in report["loaded"]))
        self.assertNotIn("newton._src.solvers.monolithic.config", calls)  # no kernel there
        self.assertEqual(list(report["failed"]), ["newton._src.solvers.monolithic.tet_assembly"])
        with mock.patch.object(wp, "load_module", fake_load):
            self.assertEqual(warm_modules.main(["--device", "cpu"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
