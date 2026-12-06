# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Restore frozen spatial candidates at the existing workload boundaries."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.benchmark_workload import benchmark
from scripts.monolithic_reference.profiling import ROOT, capture_count
from scripts.monolithic_reference.record_workload import record
from scripts.monolithic_reference.workload_io import load_arrays
from scripts.monolithic_reference.workload_objective import replay_objective
from scripts.monolithic_reference.workload_scene import build_scene


def spatial_workload(test, device, *, scene, candidate_capacity, call_ordinals):
    """Record ``scene`` with the spatial dataflow, replay its window and the snapshots of the ``call_ordinals`` calls
    in fresh processes and reject damaged snapshots; return the recorded snapshot names."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "bundle"
        manifest = record(
            root,
            scene=scene,
            device=device,
            graph=device.is_cuda,
            contact_dataflow="spatial",
            spatial={"candidate_capacity": candidate_capacity},
            steps=2,
            windows=[(1, 1)],
            boundaries=("objective", "assembly"),
            call_ordinals=call_ordinals,
        )
        for mode in ("window", "hotspot"):
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "scripts.monolithic_reference.replay_workload",
                    "--bundle",
                    str(root),
                    "--mode",
                    mode,
                    "--device",
                    str(device),
                    "--repeat",
                    "1",
                    "--output",
                    str(Path(directory) / mode),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            test.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        # The benchmark's own GPU-exclusivity check is for timing runs; a test job shares the GPU.
        with patch("scripts.monolithic_reference.benchmark_workload.check_gpu_idle"):
            test.assertEqual(benchmark(root, device=device, warmup=1, repeat=1)["status"], "PASS")
        for name in manifest["snapshots"]:
            path = root / name
            metadata = json.loads((path / "call.json").read_text())
            arrays = load_arrays(path / "input.npz", metadata["input_schema"])
            expected = load_arrays(path / "output.npz", metadata["output_schema"])
            test.assertIn("contact.spatial.identities", arrays)
            test.assertIn("contact.spatial.q0", arrays)
            missing = {k: v for k, v in arrays.items() if k != "contact.spatial.count"}
            with test.assertRaises(ValueError):
                replay_objective(
                    missing, metadata, expected, scene=manifest["scene"], device=device, graph=device.is_cuda, repeat=1
                )
            damaged = copy.deepcopy(metadata)
            damaged["spatial"]["selection_ready"] = 1
            with test.assertRaises(ValueError):
                replay_objective(
                    arrays, damaged, expected, scene=manifest["scene"], device=device, graph=device.is_cuda, repeat=1
                )
        _, run, _, _ = build_scene(
            "tiny-contact",
            device=device,
            graph=device.is_cuda,
            contact_dataflow="spatial",
            spatial={"candidate_capacity": 256},
        )
        before = capture_count(run)
        run._contact.query_graphs.captures["probe"] = 3
        run._contact._batch.reference_rows.graphs.captures["probe"] = 2
        test.assertEqual(capture_count(run), before + 5)
    with test.assertRaises(ValueError):
        build_scene(
            "tiny-contact",
            device=device,
            graph=device.is_cuda,
            contact_dataflow="spatial",
            spatial={"candidate_capacity": -1},
        )
    return manifest["snapshots"]


def test_spatial_workload_long(test, device):
    """Replay one small recorded window and frozen reference/current/assembly calls in fresh processes."""
    spatial_workload(
        test,
        device,
        scene="actor-coupling-permuted",
        candidate_capacity=4096,
        call_ordinals={"objective": [0, 1, 2], "assembly": [0]},
    )


def test_spatial_workload(test, device):
    """Shortened ``test_spatial_workload_long``: records ``tiny-contact`` (spatial candidate capacity 256) instead of
    ``actor-coupling-permuted`` and snapshots only the first objective and the first assembly call of the window,
    which must both exist.

    Keeps every assertion of the long test: the window and hotspot replays in fresh processes, the benchmark, the
    spatial arrays in each snapshot, the rejection of a snapshot without the candidate count and of a damaged
    selection lifecycle, the capture accounting of the spatial query and reference-row graphs and the rejected
    negative capacity. Only the long version records the articulation, rigid and tet actors in a permuted layout
    and the later objective calls of the window (ordinals 1 and 2)."""
    snapshots = spatial_workload(
        test, device, scene="tiny-contact", candidate_capacity=256, call_ordinals={"objective": [0], "assembly": [0]}
    )
    test.assertEqual(sorted(snapshots), ["snapshots/000001-assembly-0", "snapshots/000001-objective-0"])


class TestContactSpatialWorkload(unittest.TestCase):
    pass


for _device in get_test_devices():
    add_function_test(TestContactSpatialWorkload, "test_spatial_workload", test_spatial_workload, devices=[_device])
    add_function_test(
        TestContactSpatialWorkload, "test_spatial_workload_long", test_spatial_workload_long, devices=[_device]
    )


if __name__ == "__main__":
    unittest.main()
