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
and every Monolithic reference script and example that holds kernels (``EXTRA``), and records them again after all
imports, and again after building and stepping small representative scenes in both precisions (tet cantilever, actor
coupling with rigid boxes and a tet, single-tet contact, several tet bodies, cable, cloth, same-tree self-collision; on
CUDA with CUDA graphs, plus a mesh target through a texture SDF). All three must be equal, so a module that a later
import, a launch or a factory changes fails, whatever changed it. The probe also requires every generic kernel whose
generic parameters carry a float precision to have, at import, an overload whose generic parameters are all FP32 and
one whose generic parameters carry FP64 (``missing_precisions``; fixed float parameters do not count, so a kernel
declared for FP64 only is caught even when it also takes an FP32 scalar; ``SINGLE_PRECISION`` lists the kernels that
run in one precision only), and every module to have ``enable_backward`` off.

Paths these scenes do not reach (smooth and sparse SDF fields, FP32 mesh contact, the robot snapshot windows) are
covered by the TT compile census, which requires one hash per module per device over the CPU component set and the
quick windows, and by the cloud suite's second same-commit run, which must compile nothing.
"""

import json
import os
import subprocess
import sys
import unittest
from typing import Any

import warp as wp
import warp._src.codegen as codegen
import warp._src.types as wtypes

# Generic kernels that run in one precision only, by design.
SINGLE_PRECISION = {
    # The external Style3D and Kamino PCG backends are FP32 only.
    "scripts.monolithic_reference.pcg_backends:_scale_vector",
    # The cooperative Smith tet path is CUDA FP32 only; its blocks are FP32 arrays.
    "newton._src.solvers.monolithic.tet_assembly:_scatter_smith_elements",
}


def floats(t, seen=()):
    """Float precisions a type carries: scalars (``float`` is FP32 in a kernel), array dtypes, vector and matrix
    scalars, struct fields."""
    if t is wp.float32 or t is float:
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


def missing_precisions(kernel):
    """Precisions a generic kernel lacks at import: an overload whose generic parameters are all FP32, and one whose
    generic parameters carry FP64 (an FP32 model with an FP64 solver state counts). Fixed parameters are ignored, so
    an FP32 scalar beside FP64 arrays does not make an FP64-only declaration look like both. Empty when the generic
    parameters carry no float."""
    generic = [name for name, t in kernel.adj.arg_types.items() if wtypes.type_is_generic(t)]
    sets = [set().union(set(), *(floats(o.adj.arg_types[name]) for name in generic)) for o in kernel.overloads.values()]
    if not any(sets):
        return []
    return [p for p, present in (("f4", {"f4"} in sets), ("f8", any("f8" in s for s in sets))) if not present]


PROBE = r"""
import importlib, importlib.abc, importlib.machinery, json, pkgutil, sys

import warp as wp
from warp._src.context import Kernel

DEVICE = sys.argv[1]
GRAPH = DEVICE != "cpu"
EXTRA = (
    "scripts.monolithic_reference.observe_precision",
    "scripts.monolithic_reference.pcg_backends",
    "scripts.monolithic_reference.linear_reference",
    "scripts.monolithic_reference.verify_smooth_sdf",
    "scripts.monolithic_reference.prepare_sharpa_contact",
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
from newton.tests.test_monolithic_solver_kernel_modules import missing_precisions  # noqa: E402

missing_precision = {name: missing_precisions(k) for name, k in kernels().items() if k.is_generic}
missing_precision = {name: missing for name, missing in missing_precision.items() if missing}
backward = sorted(
    key for module in modules for key, m in warp_modules(module).items() if m.options.get("enable_backward", True)
)

from scripts.monolithic_reference import tet_bitwise_trace as trace  # noqa: E402
from scripts.monolithic_reference.cable_benchmarks import CableBenchmark  # noqa: E402
from scripts.monolithic_reference.cloth_benchmarks import ClothBenchmark  # noqa: E402
from scripts.monolithic_reference.tet_benchmarks import TetBenchmark  # noqa: E402


def self_collision(device, precision):
    from newton.tests.test_monolithic_contact_self_collision import make_solver, two_branch_tree  # noqa: PLC0415

    solver = make_solver(
        two_branch_tree(device, gap=2e-3, rate=0.5),
        precision=precision,
        contact_factor_capacity=64,
        pcg_mode="production",
        use_cuda_graph=GRAPH,
    )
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

    def advance(textures=(coarse, fine)):  # the default argument keeps the textures the descriptor reads alive
        batch.evaluate(*mesh.state(model, x, q), dt=0.001)

    return advance


def angular_friction(device, precision):
    # A spinning sphere on the ground with Model torsional and rolling coefficients (contact_angular, P9f).
    from newton.tests import test_monolithic_contact_angular_friction as angular  # noqa: PLC0415

    run = angular.sphere_solver(angular.sphere_scene(device), device, precision, GRAPH)
    if run._angular is None:
        raise RuntimeError("angular friction is not active in the probe scene")
    state_, control = run.create_state(dt=0.002), run.create_control()
    angular._spin(run, state_, (0.0, 0.0, 2.0))
    return lambda: run.step(state_, state_, control, dt=0.002)


def pair_friction(device, precision):
    # Per-pair Model coefficients on rigid-static, R-R, A-R and A-A pairs (contact mu table, P9f).
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415
    from newton.tests import test_monolithic_contact_material_mu as material  # noqa: PLC0415

    model, _ = material.rigid_scene(device)
    run = material.solver_for(
        model,
        device,
        precision=SolverMonolithic.Precision(precision),
        use_cuda_graph=GRAPH,
        contact_friction={"source": "model"},
    )
    state_, control = run.create_state(dt=0.002), run.create_control()

    def advance():
        run.step(state_, state_, control, dt=0.002)
        if len(set(run._contact._batch.all_samples.mu.numpy().tolist())) < 2:
            raise RuntimeError("the probe's contact samples do not carry per-pair coefficients")

    return advance


def cable_friction(device, precision):
    # An upper strand sliding on a fixed lower one with cable friction (cable_friction, P9f).
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415
    from newton.tests.test_monolithic_cable_friction import sliding_fixture  # noqa: PLC0415

    options = {"pcg_mode": SolverMonolithic.PCGMode.PRODUCTION, "use_cuda_graph": True} if GRAPH else {}
    solver, state_, _ = sliding_fixture(0.3, device, precision=SolverMonolithic.Precision(precision), **options)
    if not solver._cable_contact.mu:
        raise RuntimeError("cable friction is not active in the probe scene")
    control = solver.create_control()
    return lambda: solver.step(state_, state_, control, dt=1e-3)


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
    "angular-friction": angular_friction,
    "pair-friction": pair_friction,
    "cable-friction": cable_friction,
}
errors, ran = {}, []
selected = sys.argv[2].split(",")
for name in selected:
    build = SCENES[name]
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
    "modules": len(imported), "ran": ran, "errors": errors, "undeclared": undeclared, "missing_precision": missing_precision,
    "backward": backward, "changed": changed, "lazy": lazy, "all_scenes": sorted(SCENES),
}))
"""


# Each test probes one group in its own interpreter, so it stays within the unit time budget (stage TT, PRD 3);
# the import-time checks run in both.
MATERIAL_SCENES = ("tet-cantilever", "cable-cantilever", "cloth-patch", "actor-coupling")
CONTACT_SCENES = ("single-cube", "multi-tet", "self-collision", "mesh-contact")
# P9f's friction paths (TT stage pre-review: the probe had none, so a CUDA-only friction launch outside the declared
# overloads would rebuild its module unnoticed).
FRICTION_SCENES = ("angular-friction", "pair-friction", "cable-friction")


def probe(device, scenes):
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    done = subprocess.run(
        [sys.executable, "-B", "-c", PROBE, device, ",".join(scenes)],
        capture_output=True,
        text=True,
        env=env,
        timeout=3600,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("PROBE ")]
    if done.returncode != 0 or len(lines) != 1:
        raise AssertionError(f"probe failed ({done.returncode}): {done.stderr[-3000:]}")
    return json.loads(lines[0][len("PROBE ") :])


class TestMonolithicKernelModules(unittest.TestCase):
    def check(self, report, scenes):
        self.assertEqual(report["errors"], {}, "representative scenes must build and step")
        self.assertEqual(len(report["ran"]), scenes, report["ran"])
        self.assertEqual(
            sorted(MATERIAL_SCENES + CONTACT_SCENES + FRICTION_SCENES), report["all_scenes"], "every scene in one group"
        )
        self.assertGreater(report["modules"], 40)
        self.assertEqual(report["undeclared"], [], "generic kernels without overloads at import")
        # A kernel whose generic parameters carry no float is precision-independent; one precision must be listed.
        single = {k: p for k, p in report["missing_precision"].items() if k not in SINGLE_PRECISION}
        self.assertEqual(single, {}, "generic kernels without an FP32 or an FP64 overload at import")
        self.assertEqual(report["backward"], [], "modules that still generate adjoint code")
        self.assertEqual(report["changed"], {}, "module hash or kernel count changed after the module's own import")
        self.assertEqual(report["lazy"], {}, "overloads first created at a launch")

    def test_precision_check_counts_generic_parameters_only(self):
        """Synthetic control: an FP64-only declaration is caught although a fixed FP32 scalar sits beside it; an
        all-FP32 overload with one mixing an FP32 model and FP64 state is complete."""

        @wp.kernel(module="unique")
        def scaled(values: wp.array[Any], scale: wp.float32):
            i = wp.tid()
            values[i] = values[i]

        wp.overload(scaled, {"values": wp.array[wp.float64], "scale": wp.float32})
        every_parameter = set().union(*(floats(t) for o in scaled.overloads.values() for t in o.adj.arg_types.values()))
        self.assertEqual(every_parameter, {"f4", "f8"})  # what counting every parameter would have accepted
        self.assertEqual(missing_precisions(scaled), ["f4"])
        wp.overload(scaled, {"values": wp.array[wp.float32], "scale": wp.float32})
        self.assertEqual(missing_precisions(scaled), [])

        @wp.kernel(module="unique")
        def mixed(model: wp.array[Any], state: wp.array[Any]):
            i = wp.tid()
            state[i] = state[i]

        wp.overload(mixed, {"model": wp.array[wp.float32], "state": wp.array[wp.float64]})
        self.assertEqual(missing_precisions(mixed), ["f4"])
        wp.overload(mixed, {"model": wp.array[wp.float32], "state": wp.array[wp.float32]})
        self.assertEqual(missing_precisions(mixed), [])

        @wp.kernel(module="unique")
        def indices(values: wp.array[Any], scale: float):
            i = wp.tid()
            values[i] = values[i]

        wp.overload(indices, {"values": wp.array[wp.int32], "scale": float})
        self.assertEqual(missing_precisions(indices), [])  # generic over an integer: precision-independent

    def test_modules_complete_after_material_scenes_cpu(self):
        self.check(probe("cpu", MATERIAL_SCENES), scenes=8)

    def test_modules_complete_after_contact_scenes_cpu(self):
        self.check(probe("cpu", CONTACT_SCENES), scenes=6)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_modules_complete_after_material_scenes_cuda(self):
        self.check(probe("cuda:0", MATERIAL_SCENES), scenes=8)

    def test_modules_complete_after_friction_scenes_cpu(self):
        self.check(probe("cpu", FRICTION_SCENES), scenes=6)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_modules_complete_after_contact_scenes_cuda(self):
        self.check(probe("cuda:0", CONTACT_SCENES), scenes=7)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA unavailable")
    def test_modules_complete_after_friction_scenes_cuda(self):
        self.check(probe("cuda:0", FRICTION_SCENES), scenes=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
