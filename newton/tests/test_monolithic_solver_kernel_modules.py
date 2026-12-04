# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Every Monolithic kernel module is complete at import: one module hash from its own import onward, no backward.

Warp hashes a module over the kernel overloads created so far. A generic kernel whose overload is first created at
a launch changes its module, which is then rebuilt in full with every earlier overload; different processes and test
orders create different overload sets, so one source gets many module hashes and the kernel cache rarely hits (stage
TT: the CPU component set built 49 gate modules under 1937 hashes at 765ac1e1). Declaring the FP32 and FP64
overloads at import gives one build per module and device. Monolithic never differentiates through its kernels, so
modules also skip the adjoint code (``enable_backward`` off).

The probe runs in a fresh interpreter. An import hook records each Warp module's hash and live kernel count right
after its Python module's body ran (whichever module imported it first); the probe then imports every solver module
and the Monolithic reference scripts and example that hold kernels, and records them again after all imports, and again after building and stepping small representative scenes in
both precisions (tet cantilever, actor coupling with rigid boxes and a tet, single-tet contact, several tet bodies,
cable, cloth, same-tree self-collision; on CUDA with CUDA graphs, plus a mesh target through a texture SDF). All three
must be equal, so a module that a later import, a launch or a factory changes fails, whatever changed it. The probe
also requires every generic kernel whose parameters carry a float precision to have overloads in both FP32 and
FP64 at import (``SINGLE_PRECISION`` lists the kernels that run in one precision only) and every module to have ``enable_backward`` off.

Paths these scenes do not reach (smooth and sparse SDF fields, FP32 mesh contact, the robot snapshot windows) are
covered by the TT compile census, which requires one hash per module per device over the CPU component set and the
quick windows, and by the cloud suite's second same-commit run, which must compile nothing.
"""

import json
import os
import subprocess
import sys
import unittest

import warp as wp

# Generic kernels that run in one precision only, by design.
SINGLE_PRECISION = {
    # The external Style3D and Kamino PCG backends are FP32 only.
    "scripts.monolithic_reference.pcg_backends:_scale_vector",
}

PROBE = r"""
import importlib, importlib.abc, importlib.machinery, json, pkgutil, sys

import warp as wp
from warp._src.context import Kernel

DEVICE = sys.argv[1]
GRAPH = DEVICE != "cpu"
EXTRA = (
    "scripts.monolithic_reference.observe_precision",
    "scripts.monolithic_reference.pcg_backends",
    "newton.examples.softbody.monolithic_paper_box",
)

def warp_modules(module):
    # The module's own Warp module (if it has kernels) and the "unique" Warp modules of kernels defined in it.
    found = {}
    own = wp.get_module(module.__name__)
    if own.kernels:
        found[module.__name__] = own
    for value in vars(module).values():
        if isinstance(value, Kernel) and value.func.__module__ == module.__name__ and value.module is not own:
            found[value.module.name] = value.module
    return found


def state(warp_module):
    return [warp_module.hash_module().hex(), len(warp_module._get_live_kernels())]


PREFIXES = ("newton._src.solvers.monolithic.", *EXTRA)
own_import = {}


def record(module):
    for key, warp_module in warp_modules(module).items():
        own_import.setdefault(key, state(warp_module))


class FirstImport(importlib.abc.MetaPathFinder):
    # Records each Monolithic module's Warp modules right after the module body ran, whoever imported it first.
    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(PREFIXES):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            record(module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, FirstImport())
import newton._src.solvers.monolithic as package  # noqa: E402

names = [info.name for info in pkgutil.iter_modules(package.__path__, package.__name__ + ".")] + list(EXTRA)
modules = [importlib.import_module(name) for name in names]




def snapshot():
    return {key: state(m) for module in modules for key, m in warp_modules(module).items()}


def kernels():
    found = {}
    for module in modules:
        for key, warp_module in warp_modules(module).items():
            for kernel in warp_module.kernels.values():
                found[f"{module.__name__}:{kernel.key}"] = kernel
    return found


imported = snapshot()
generic = {name: sorted(k.overloads) for name, k in kernels().items() if k.is_generic}
undeclared = sorted(name for name, sigs in generic.items() if not sigs)
import warp._src.codegen as codegen  # noqa: E402
import warp._src.types as wtypes  # noqa: E402


def floats(t, seen=()):
    # Float precisions a type carries: scalars, array dtypes, vector and matrix scalars, struct fields.
    if t is wp.float32:
        return {"f4"}
    if t is wp.float64:
        return {"f8"}
    if wtypes.is_array(t):
        return floats(t.dtype, seen)
    if getattr(t, "_wp_scalar_type_", None) is not None:
        return floats(t._wp_scalar_type_, seen)
    if isinstance(t, codegen.Struct) and id(t) not in seen:
        return set().union(set(), *(floats(v.type, (*seen, id(t))) for v in t.vars.values()))
    return set()


precisions = {
    name: sorted(set().union(set(), *(floats(t) for o in k.overloads.values() for t in o.adj.arg_types.values())))
    for name, k in kernels().items()
    if k.is_generic
}
backward = sorted(
    key for module in modules for key, m in warp_modules(module).items() if m.options.get("enable_backward", True)
)

from scripts.monolithic_reference import tet_bitwise_trace as trace  # noqa: E402
from scripts.monolithic_reference.cable_benchmarks import CableBenchmark  # noqa: E402
from scripts.monolithic_reference.cloth_benchmarks import ClothBenchmark  # noqa: E402
from scripts.monolithic_reference.tet_benchmarks import TetBenchmark  # noqa: E402


def self_collision(device, precision):
    from newton.tests.test_monolithic_contact_self_collision import make_solver, two_branch_tree  # noqa: PLC0415

    solver = make_solver(two_branch_tree(device, gap=2e-3, rate=0.5), precision=precision, contact_factor_capacity=64)
    state_, control = solver.create_state(dt=1e-3), solver.create_control()
    return lambda: solver.step(state_, state_, control, dt=1e-3)


def mesh_contact(device, precision):
    # A mesh target through a texture SDF (CUDA only; the contact batch runs in FP64).
    if device == "cpu" or precision != "fp64":
        return None
    import numpy as np  # noqa: PLC0415

    from newton.tests import test_monolithic_contact_mesh as mesh  # noqa: PLC0415

    data = mesh.synthetic()
    descriptor, coarse, fine = mesh.create_sparse_sdf_textures(data, device=device)  # the textures must outlive the batch
    model, xn = mesh.fixture(device, "plane")
    model.shape_type.assign(np.array([int(mesh.GeoType.MESH)], dtype=np.int32))
    model.shape_scale.assign(np.ones((1, 3), dtype=np.float32))
    model._shape_sdf_index.assign(np.array([0], dtype=np.int32))
    model._texture_sdf_data = wp.array([descriptor], dtype=mesh.TextureSDFData, device=device)
    xn[:, 2] -= 0.0003
    q = np.zeros(2)
    batch = mesh.native(mesh.contact(model))
    batch.begin_step(*mesh.state(model, xn, q))
    x = xn + np.array([1e-6, 2e-6, 1e-6])
    textures = (coarse, fine)

    def advance():
        assert textures
        batch.evaluate(*mesh.state(model, x, q), dt=0.001)

    return advance


def bench(cls, *args, **kwargs):
    def build(device, precision):
        run = cls(*args, device=device, pcg_mode="production", use_cuda_graph=GRAPH, precision=precision, **kwargs)
        return run.step

    return build


def traced(name):
    def build(device, precision):
        return trace.SCENES[name][0](device, precision, GRAPH)[2]

    return build


SCENES = {
    "tet-cantilever": bench(TetBenchmark, "cantilever", cells=(20, 2, 2)),
    "cable-cantilever": bench(CableBenchmark, "cantilever"),
    "cloth-patch": bench(ClothBenchmark, "patch"),
    "actor-coupling": traced("actor-coupling"),
    "single-cube": traced("single-cube-r2"),
    "multi-tet": traced("multi-e1-off"),
    "self-collision": self_collision,
    "mesh-contact": mesh_contact,
}
errors, ran = {}, []
for name, build in SCENES.items():
    for precision in ("fp64", "fp32"):
        try:
            advance = build(DEVICE, precision)
            if advance is None:
                continue
            for _ in range(2):
                advance()
            ran.append(f"{name}/{precision}")
        except Exception as error:  # reported; the test fails on it
            errors[f"{name}/{precision}"] = f"{type(error).__name__}: {error}"

stepped = snapshot()
changed = {
    key: {"own_import": own_import.get(key), "imported": imported.get(key), "stepped": stepped.get(key)}
    for key in sorted(set(own_import) | set(imported) | set(stepped))
    if not own_import.get(key) == imported.get(key) == stepped.get(key)
}
lazy = {
    name: sorted(set(k.overloads) - set(generic.get(name, [])))
    for name, k in kernels().items()
    if k.is_generic and set(k.overloads) - set(generic.get(name, []))
}
print("PROBE " + json.dumps({
    "modules": len(imported), "ran": ran, "errors": errors, "undeclared": undeclared, "precisions": precisions,
    "backward": backward, "changed": changed, "lazy": lazy,
}))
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
    def check(self, report, scenes):
        self.assertEqual(report["errors"], {}, "representative scenes must build and step")
        self.assertEqual(len(report["ran"]), scenes, report["ran"])
        self.assertGreater(report["modules"], 40)
        self.assertEqual(report["undeclared"], [], "generic kernels without overloads at import")
        # A kernel with no float parameter is precision-independent; one with a single precision must be listed.
        single = sorted(k for k, p in report["precisions"].items() if len(p) == 1 and k not in SINGLE_PRECISION)
        self.assertEqual(single, [], "generic kernels declared for one precision only")
        self.assertEqual(report["backward"], [], "modules that still generate adjoint code")
        self.assertEqual(report["changed"], {}, "module hash or kernel count changed after the module's own import")
        self.assertEqual(report["lazy"], {}, "overloads first created at a launch")

    def test_modules_complete_at_import_cpu(self):
        self.check(probe("cpu"), scenes=14)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_modules_complete_at_import_cuda(self):
        self.check(probe("cuda:0"), scenes=15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
