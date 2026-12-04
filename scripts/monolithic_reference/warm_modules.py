# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compile every Monolithic kernel module for one device, so the kernel cache holds one build per module.

    python -m scripts.monolithic_reference.warm_modules --device cpu|cuda:0

Imports every ``newton._src.solvers.monolithic`` submodule (their generic kernels declare the FP32 and FP64
overloads at import) and loads each Warp module that has kernels on the device at its default block size, as the
solver launches them; kernels in their own ("unique") Warp modules are loaded too. Run with ``WARP_CACHE_PATH`` set
to the stage cache (``ci.py warm`` does), after creating a worktree or syncing the trunk, so later tests and quick
runs start from a warm cache. It is the ``warm`` item of the compile census workload (stage TT, E1). A module that
fails to load is reported by name and the exit status is 1.
"""

import argparse
import importlib
import json
import pkgutil
import sys
import time


def warm(device):
    """Load every Monolithic kernel module on ``device``; return {"loaded": [...], "failed": {name: error}}."""
    import warp as wp  # noqa: PLC0415
    from warp._src.context import Kernel  # noqa: PLC0415

    import newton._src.solvers.monolithic as package  # noqa: PLC0415

    loaded, failed, seen = [], {}, set()
    for info in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
        module = importlib.import_module(info.name)
        warp_module = wp.get_module(info.name)
        targets = [(info.name, warp_module)] if warp_module.kernels else []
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
            try:
                wp.load_module(module=target, device=device)
                loaded.append(name)
            except Exception as error:
                failed[name] = f"{type(error).__name__}: {error}"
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
