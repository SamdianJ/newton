# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compile every Monolithic kernel module for one device, so the kernel cache holds one build per module.

    python -m scripts.monolithic_reference.warm_modules --device cpu|cuda:0

Imports every ``newton._src.solvers.monolithic`` submodule first (their generic kernels declare the FP32 and FP64
overloads at import), then loads each Warp module that has kernels on the device at the block size the solver
launches it with (one thread per block on CPU, ``wp.launch``'s default on CUDA); kernels in their own ("unique") Warp modules are loaded too. Not warmed: the PCG tile
products kernels, which ``pcg_production`` creates per tile size and precision at run time (one unique module each,
launched with ``block_dim=128``). On CUDA the modules in ``EXTRA_CUDA_BLOCK_DIMS``, some of whose kernels the solver
launches with another block size, are loaded at those sizes as well. Run with ``WARP_CACHE_PATH`` set
to the stage cache (``ci.py warm`` does), after creating a worktree or syncing the trunk, so later tests and quick
runs start from a warm cache. It is the ``warm`` item of the compile census workload (stage TT, E1). A module that
fails to load is reported by name and the exit status is 1.
"""

import argparse
import importlib
import inspect
import json
import pkgutil
import sys
import time

# Modules some of whose CUDA launches use another block size than wp.launch's default; Warp builds a module once per
# block size, so each of these sizes is loaded too (module name -> extra block sizes).
EXTRA_CUDA_BLOCK_DIMS = {
    "newton._src.solvers.monolithic.cable_preconditioner": (128,),  # the apply kernels: APPLY_THREADS
    "newton._src.solvers.monolithic.preconditioner": (32,),  # _factor_q_columns: one warp per q column
    "newton._src.solvers.monolithic.tet_chebyshev_preconditioner": (256,),  # _norm: one block of NORM_THREADS
    "newton._src.solvers.monolithic.tet_projection": (32,),  # project_smith_elements: one warp per element
    "newton._src.solvers.monolithic.tet_sgs_preconditioner": (32,),  # _sweep_color: one warp per particle
}


def warm(device):
    """Load every Monolithic kernel module on ``device``; return {"loaded": [...], "failed": {name: error}}."""
    import warp as wp  # noqa: PLC0415
    from warp._src.context import Kernel  # noqa: PLC0415

    import newton._src.solvers.monolithic as package  # noqa: PLC0415

    # CPU launches always use one thread per block; CUDA launches use wp.launch's default, whatever a module's
    # options say (load_module without a block size would take the module option instead).
    block_dim = 1 if wp.get_device(device).is_cpu else inspect.signature(wp.launch).parameters["block_dim"].default
    loaded, failed, seen = [], {}, set()
    names = [info.name for info in pkgutil.iter_modules(package.__path__, package.__name__ + ".")]
    modules = [importlib.import_module(name) for name in names]  # all imports first: one may declare for another
    for module in modules:
        name = module.__name__
        warp_module = wp.get_module(name)
        targets = [(name, warp_module)] if warp_module.kernels else []
        # Kernels in their own ("unique") Warp modules; kernels imported from sibling modules are loaded with those.
        targets += [
            (value.module.name, value.module)
            for value in vars(module).values()
            if isinstance(value, Kernel) and not value.module.name.startswith(package.__name__)
        ]
        for name, target in targets:
            if name in seen:
                continue
            seen.add(name)
            extra = () if block_dim == 1 else EXTRA_CUDA_BLOCK_DIMS.get(name, ())
            for size in (block_dim, *extra):
                label = name if size == block_dim else f"{name} (block_dim {size})"
                try:
                    wp.load_module(module=target, device=device, block_dim=size)
                    loaded.append(label)
                except Exception as error:
                    failed[label] = f"{type(error).__name__}: {error}"
    return {"loaded": loaded, "failed": failed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True)
    args = parser.parse_args(argv)
    start = time.monotonic()
    report = warm(args.device)
    print(
        json.dumps(
            {
                "device": args.device,
                "loaded": len(report["loaded"]),
                "failed": report["failed"],
                "seconds": round(time.monotonic() - start, 1),
            }
        )
    )
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
