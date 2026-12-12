# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The Franka mimic plot on small synthetic records (no physics)."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.monolithic_reference import render_franka_mimic, run_franka_mimic


def _record(path, samples, replay=(), verdict="PASS"):
    record = {
        "verdict": verdict,
        "dt": run_franka_mimic.DT,
        "columns": run_franka_mimic.COLUMNS,
        "samples": samples,
        "replay_samples": list(replay),
    }
    path.write_text(json.dumps(record))
    return path


class TestRenderFrankaMimic(unittest.TestCase):
    def test_full_and_partial_records_plot(self):
        width = len(run_franka_mimic.COLUMNS)
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            full = _record(tmp / "block.json", [[0.01 * i] * width for i in range(600)], [[0.0] * width] * 200)
            partial = _record(tmp / "load.json", [[0.0] * width] * 37, verdict="FAIL")
            for record in (full, partial):
                target = render_franka_mimic.render(record)
                self.assertEqual(target, tmp / "media" / f"{record.stem}.png")
                self.assertGreater(target.stat().st_size, 0)

    def test_record_without_samples_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            record = Path(directory) / "incomplete.json"
            record.write_text(json.dumps({"verdict": "INCOMPLETE"}))
            with self.assertRaisesRegex(ValueError, "no samples"):
                render_franka_mimic.render(record)

    def test_record_without_dt_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            record = _record(Path(directory) / "old.json", [[0.0] * len(run_franka_mimic.COLUMNS)])
            data = json.loads(record.read_text())
            del data["dt"]
            record.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "dt"):
                render_franka_mimic.render(record)

    def test_mismatched_columns_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            record = _record(Path(directory) / "bad.json", [[0.0, 1.0]])
            with self.assertRaisesRegex(ValueError, "expected"):
                render_franka_mimic.render(record)


if __name__ == "__main__":
    unittest.main(verbosity=2)
