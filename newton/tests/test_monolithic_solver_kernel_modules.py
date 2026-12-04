# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Every Monolithic kernel module is complete at import: overloads declared, no kernel added later, no backward.

Warp hashes a module over the kernel overloads created so far. A generic kernel whose overload is first created at
a launch changes its module, which is then rebuilt in full with every earlier overload; different processes and test
orders create different overload sets, so one source gets many module hashes and the kernel cache rarely hits (stage
TT: the CPU component set built 49 gate modules under 1937 hashes at 765ac1e1). Declaring the FP32 and FP64
overloads at import gives one build per module and device. Monolithic never differentiates through its kernels, so
modules also skip the adjoint code (``enable_backward`` off), which halves what each build compiles.

The probe runs in a fresh interpreter: it imports every ``newton._src.solvers.monolithic`` module, records each
generic kernel's overloads and each Warp module's kernels, then builds and steps small representative scenes in
both precisions (tet cantilever, actor coupling with rigid boxes and a tet, single-tet contact, several tet bodies,
cable, cloth, same-tree self-collision) and records them again. Nothing may be added after import.
"""

import json
import os
import subprocess
import sys
import unittest

import warp as wp

PROBE = r"""
import importlib, json, pkgutil, sys

import warp as wp
from warp._src.context import Kernel

import newton._src.solvers.monolithic as package

DEVICE = sys.argv[1]
modules = [importlib.import_module(info.name) for info in pkgutil.iter_modules(package.__path__, package.__name__ + ".")]


def kernels():
    found = {}
    for module in modules:
        warp_module = wp.get_module(module.__name__)
        for kernel in warp_module.kernels.values():
            found[f"{module.__name__}:{kernel.key}"] = kernel
        for value in vars(module).values():  # kernels in their own ("unique") Warp modules
            if isinstance(value, Kernel) and value.module is not warp_module:
                found[f"{module.__name__}:{value.key}"] = value
    return found


def snapshot():
    return {name: sorted(kernel.overloads) if kernel.is_generic else None for name, kernel in kernels().items()}


before = snapshot()
undeclared = sorted(name for name, overloads in before.items() if overloads == [])
backward = sorted(
    module.__name__
    for module in modules
    if wp.get_module(module.__name__).kernels and wp.get_module(module.__name__).options.get("enable_backward", True)
)

from scripts.monolithic_reference import tet_bitwise_trace as trace  # noqa: E402
from scripts.monolithic_reference.cable_benchmarks import CableBenchmark  # noqa: E402
from scripts.monolithic_reference.cloth_benchmarks import ClothBenchmark  # noqa: E402
from scripts.monolithic_reference.tet_benchmarks import TetBenchmark  # noqa: E402


def self_collision(device, precision):
    from newton.tests.test_monolithic_contact_self_collision import make_solver, two_branch_tree  # noqa: PLC0415

    solver = make_solver(two_branch_tree(device, gap=2e-3, rate=0.5), precision=precision, contact_factor_capacity=64)
    state, control = solver.create_state(dt=1e-3), solver.create_control()
    return lambda: solver.step(state, state, control, dt=1e-3)


def bench(cls, *args, **kwargs):
    def build(device, precision):
        run = cls(*args, device=device, pcg_mode="production", use_cuda_graph=False, precision=precision, **kwargs)
        return run.step

    return build


def traced(name):
    def build(device, precision):
        return trace.SCENES[name][0](device, precision, False)[2]

    return build


SCENES = {
    "tet-cantilever": bench(TetBenchmark, "cantilever", cells=(20, 2, 2)),
    "cable-cantilever": bench(CableBenchmark, "cantilever"),
    "cloth-patch": bench(ClothBenchmark, "patch"),
    "actor-coupling": traced("actor-coupling"),
    "single-cube": traced("single-cube-r2"),
    "multi-tet": traced("multi-e1-off"),
    "self-collision": self_collision,
}
errors = {}
for name, build in SCENES.items():
    for precision in ("fp64", "fp32"):
        try:
            advance = build(DEVICE, precision)
            for _ in range(2):
                advance()
        except Exception as error:  # report, the test fails on it
            errors[f"{name}/{precision}"] = f"{type(error).__name__}: {error}"

after = snapshot()
added_kernels = sorted(set(after) - set(before))
lazy = {
    name: sorted(set(overloads) - set(before.get(name) or []))
    for name, overloads in after.items()
    if overloads is not None and set(overloads) - set(before.get(name) or [])
}
print("PROBE " + json.dumps(
    {"undeclared": undeclared, "backward": backward, "added_kernels": added_kernels, "lazy": lazy, "errors": errors}
))
"""


def probe(device):
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    done = subprocess.run(
        [sys.executable, "-B", "-c", PROBE, device], capture_output=True, text=True, env=env, timeout=3600, check=False
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("PROBE ")]
    if done.returncode != 0 or len(lines) != 1:
        raise AssertionError(f"probe failed ({done.returncode}): {done.stderr[-3000:]}")
    return json.loads(lines[0][len("PROBE ") :])


class TestMonolithicKernelModules(unittest.TestCase):
    def check(self, report):
        self.assertEqual(report["errors"], {}, "representative scenes must build and step")
        self.assertEqual(report["undeclared"], [], "generic kernels without overloads at import")
        self.assertEqual(report["backward"], [], "modules that still generate adjoint code")
        self.assertEqual(report["added_kernels"], [], "kernels added to a module after import")
        self.assertEqual(report["lazy"], {}, "overloads first created at a launch")

    def test_modules_complete_at_import_cpu(self):
        self.check(probe("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_modules_complete_at_import_cuda(self):
        self.check(probe("cuda:0"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
