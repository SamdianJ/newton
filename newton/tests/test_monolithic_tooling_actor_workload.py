# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify complete mixed-actor computational snapshots and independent replay."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.profiling import ROOT
from scripts.monolithic_reference.record_workload import record
from scripts.monolithic_reference.replay_workload import replay
from scripts.monolithic_reference.run_actor_coupling import build_model, make_solver
from scripts.monolithic_reference.workload_io import load_arrays
from scripts.monolithic_reference.workload_objective import arrays_for, replay_objective
from scripts.monolithic_reference.workload_pcg import replay_pcg


def actor_snapshots(test, device, scenes, graphs, *, damaged_objectives=None):
    """Recompute all mixed boundaries and reject missing native or mapping inputs.

    Every PCG snapshot gets the damaged-input replays; so do the objective and assembly snapshots, or only the
    first ``damaged_objectives`` objective snapshots when that is set. The structural checks cover every snapshot.
    """
    for scene in scenes:
        for graph in graphs:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "bundle"
                manifest = record(
                    root,
                    scene=scene,
                    device=device,
                    graph=graph,
                    steps=10,
                    windows=[(6, 10)],
                    boundaries=("objective", "assembly", "pcg"),
                    call_ordinals={"objective": [0, 1, 2, 3], "assembly": [0], "pcg": [0]},
                )
                boundaries, damaged_count = set(), 0
                for name in manifest["snapshots"]:
                    path = root / name
                    metadata = json.loads((path / "call.json").read_text())
                    arrays = load_arrays(path / "input.npz", metadata["input_schema"])
                    expected = load_arrays(path / "output.npz", metadata["output_schema"])
                    boundaries.add(metadata["boundary"])
                    if metadata["boundary"] == "production_pcg_core":
                        test.assertEqual(arrays["rigid_cholesky"].shape, (2, 6, 6))
                        test.assertEqual(len(arrays["limits"]), 7)
                        damaged = {k: v.copy() for k, v in arrays.items()}
                        damaged["rigid_rows"][0, 0] = len(arrays["rhs_hat"])
                        with test.assertRaises(ValueError):
                            replay_pcg(damaged, metadata, expected, metadata["result"], device=device, repeat=1)
                        damaged_meta = copy.deepcopy(metadata)
                        damaged_meta["source_hashes"] = {}
                        with test.assertRaises(ValueError):
                            replay_pcg(arrays, damaged_meta, expected, metadata["result"], device=device, repeat=1)
                        damaged = {k: v.copy() for k, v in arrays.items() if k != "rigid_cholesky"}
                        with test.assertRaises(ValueError):
                            replay_pcg(damaged, metadata, expected, metadata["result"], device=device, repeat=1)
                        continue
                    test.assertIn("_rigid.tn", arrays)
                    test.assertIn("contact.batch.start.y", arrays)
                    test.assertEqual(arrays["_original.history.rigid_com"].dtype, np.float64)
                    test.assertEqual(arrays["_accepted.history.rigid_rotation"].shape, (2, 4))
                    if damaged_objectives is not None:
                        if metadata["boundary"] != "objective" or damaged_count >= damaged_objectives:
                            continue
                        damaged_count += 1
                    for key in ("_rigid.tn", "contact.batch.start.y", "_accepted.history.rigid_rotation"):
                        damaged = {k: v.copy() for k, v in arrays.items() if k != key}
                        with test.assertRaises(ValueError):
                            replay_objective(
                                damaged, metadata, expected, scene=scene, device=device, graph=graph, repeat=1
                            )
                    damaged = {k: v.copy() for k, v in arrays.items()}
                    damaged["contact.batch.support.columns"][0] += 1
                    with test.assertRaises(ValueError):
                        replay_objective(damaged, metadata, expected, scene=scene, device=device, graph=graph, repeat=1)
                    damaged_meta = copy.deepcopy(metadata)
                    damaged_meta["layout"]["identity"] = "foreign"
                    with test.assertRaises(ValueError):
                        replay_objective(
                            arrays, damaged_meta, expected, scene=scene, device=device, graph=graph, repeat=1
                        )
                    damaged = {k: v.copy() for k, v in arrays.items()}
                    damaged["_accepted.history.rigid_rotation"] = np.zeros((2, 7), dtype=np.float64)
                    with test.assertRaises(ValueError):
                        replay_objective(damaged, metadata, expected, scene=scene, device=device, graph=graph, repeat=1)
                test.assertEqual(boundaries, {"objective", "assembly", "production_pcg_core"})
                test.assertEqual(damaged_count, damaged_objectives or 0)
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
                            "5",
                            "--output",
                            str(Path(temporary) / mode),
                        ],
                        cwd=ROOT,
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    test.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                manifest["source"]["source_hashes"] = {}
                (root / "manifest.json").write_text(json.dumps(manifest))
                with test.assertRaises(ValueError):
                    replay(root, device=device)


def test_actor_snapshots_long(test, device):
    """Recompute all mixed boundaries and reject missing native or mapping inputs.

    Three actor-coupling scenes (reference, creation order before, permuted layout), eager and on CUDA also graph;
    damaged-input replays on every recorded objective, assembly and PCG snapshot.
    """
    graphs = (False, True) if device.is_cuda else (False,)
    actor_snapshots(test, device, ("actor-coupling", "actor-coupling-before", "actor-coupling-permuted"), graphs)


def test_actor_snapshots(test, device):
    """Shortened ``test_actor_snapshots_long``: the permuted actor-coupling scene only, eager on CPU and graph on CUDA.

    Keeps the recording of the same objective, assembly and PCG snapshots with their structural checks, the
    damaged-input rejections on the first objective snapshot and the PCG snapshot, both fresh-process replays
    (window and hotspot) and the rejection of a foreign source identity. Only the long version covers the reference
    and creation-order scenes, the eager route on CUDA and damaged inputs on the other objective and assembly
    snapshots.
    """
    actor_snapshots(test, device, ("actor-coupling-permuted",), (device.is_cuda,), damaged_objectives=1)


class TestActorWorkload(unittest.TestCase):
    def test_native_owners(self):
        """Include rigid predictors and both contact frames without serializing handles."""
        run = make_solver(build_model(device="cpu"), mode="production", graph=False)
        state = run.create_state(dt=0.001)
        # One step begins the spatial lifecycle whose owners are snapshotted.
        run.step(state, state, run.model.control(), dt=0.001)
        arrays = arrays_for(run)
        self.assertIn("_rigid.predicted_r", arrays)
        self.assertIn("contact.batch.current.rotation", arrays)
        self.assertIn("_trial.history.rigid_vsym", arrays)
        self.assertIn("_trial.step.2", arrays)
        self.assertFalse(any(name.endswith(".table") for name in arrays))


add_function_test(TestActorWorkload, "test_actor_snapshots", test_actor_snapshots, devices=get_test_devices())
add_function_test(TestActorWorkload, "test_actor_snapshots_long", test_actor_snapshots_long, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
