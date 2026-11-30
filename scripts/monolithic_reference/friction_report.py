# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Write the README of judged P9f friction E2E runs from their manifest, criteria and verdict.

    python -m scripts.monolithic_reference.friction_report <run_dir> [<run_dir> ...] --output README.md

Each run gets its command, source and input identity, configuration, verdict
with every gate check, step status (CONVERGED, STOPPED_ACCEPTED and rollbacks
with their reasons, never merged) and a media section. A run without
``verdict.json`` is reported as not judged, never as passed.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _value(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return "—" if value is None else str(value)


def run_section(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    verdict_path = run_dir / "verdict.json"
    verdict = json.loads(verdict_path.read_text()) if verdict_path.is_file() else None
    run = (verdict or {}).get("run")
    bound = run.get("manifest_sha256") if isinstance(run, dict) else None
    stale = verdict is not None and verdict.get("verdict") != "REFUSED" and bound is not None
    stale = stale and bound != _sha256(run_dir / "manifest.json")
    scene, case = manifest.get("scene"), manifest.get("case")
    configuration = manifest.get("configuration") or {}
    lines = [f"## {scene} / {case}", ""]
    if manifest.get("command"):
        lines += ["```bash", " ".join(manifest["command"]), "```", ""]
    lines += [
        "| Item | Value |",
        "| --- | --- |",
        f"| Source | `{manifest.get('source_sha')}` (git status {'clean' if manifest.get('git_status') == '' else 'DIRTY'}) |",
        f"| Recipe | `{manifest.get('recipe')}` sha256 `{str(manifest.get('recipe_sha256'))[:16]}` |",
        f"| Method | `{manifest.get('method')}` sha256 `{str(manifest.get('method_sha256'))[:16]}` |",
        f"| Precision / device / CUDA graph | {configuration.get('precision')} / {configuration.get('device')} / "
        f"{configuration.get('use_cuda_graph')} |",
        f"| Run status | {manifest.get('status')}{'; ' + manifest['error'] if manifest.get('error') else ''} |",
        f"| Newton / Warp | `{(manifest.get('environment') or {}).get('newton')}` / "
        f"`{(manifest.get('environment') or {}).get('warp_path')}` |",
        f"| GPU | {(manifest.get('environment') or {}).get('device_name')} |",
        f"| Wall time | {_value(manifest.get('total_seconds'))} s |",
    ]
    counts = manifest.get("counts") or {}
    rollbacks = Counter(row.get("reason") for row in manifest.get("rollbacks") or [])
    stopped = Counter(row.get("reason") for row in manifest.get("stopped_steps") or [])
    lines += [
        f"| Published steps | CONVERGED {counts.get('CONVERGED')}, STOPPED_ACCEPTED {counts.get('STOPPED_ACCEPTED')} "
        f"({', '.join(f'{k} {v}' for k, v in sorted(stopped.items())) or 'none'}) |",
        f"| Rolled-back attempts | {sum(rollbacks.values())} "
        f"({', '.join(f'{k} {v}' for k, v in sorted(rollbacks.items())) or 'none'}) |",
        "",
    ]
    if verdict is None:
        lines += ["**Not judged**: no `verdict.json`.", ""]
    elif stale:
        lines += ["**Not judged**: `verdict.json` was written for another `manifest.json` (stale verdict).", ""]
    elif verdict["verdict"] == "REFUSED":
        lines += ["**Verdict: REFUSED**", "", *[f"- {reason}" for reason in verdict["reasons"]], ""]
    else:
        evaluator = verdict.get("evaluator") or {}
        lines += [
            f"**Verdict: {verdict['verdict']}** (gates: {verdict['gate_outcome']})",
            "",
            *(
                []
                if bound
                else [
                    "The verdict does not bind a manifest hash (written by an older judge); check its run fields.",
                    "",
                ]
            ),
            f"Judged by `friction_criteria.py` sha256 `{str(evaluator.get('criteria_sha256'))[:16]}` at "
            f"`{evaluator.get('head')}`, gates sha256 `{str(verdict.get('gates_sha256'))[:16]}`.",
            "",
        ]
        for issue in verdict.get("configuration_issues") or []:
            lines.append(f"- not an acceptance run: {issue}")
        negative = verdict.get("negative_control")
        if negative:
            lines.append(f"- negative control `{negative['case']}`: {negative['proves']}")
        lines += ["", "| Check | Value | Limit | Result |", "| --- | --- | --- | --- |"]
        for check in verdict["checks"]:
            limit = f"{check['op']} {_value(check['limit'])}"
            lines.append(f"| `{check['name']}` | {_value(check['value'])} | {limit} | {check['result']} |")
        lines.append("")
    lines += ["### Media", "", "Video and plots are added with the gallery entry (P9f PR4).", ""]
    return lines


def report(run_dirs):
    lines = ["# P9f friction E2E runs", ""]
    for run_dir in run_dirs:
        lines += run_section(run_dir)
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.write_text(report(args.run_dirs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
