# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Write the README of a judged P9e E2E record directory (the plan section 7 template).

    python -m scripts.monolithic_reference.tet_contact_readme <run dir> [--negative-control <dir>]

Every section but the last is filled from the record: command, identity (source commit and tree, the runner's
newton import, the judge's identity, gates, recipe, method and tet contact configuration), verdict and gate
table, diagnostics with the STOPPED list, the negative control and the media. The record must have been judged
(``criteria.json``); media are listed when ``render.json`` exists. The last section, the per-case analysis, is a
template with the questions it has to answer; it is written by a person and never generated.
"""

import argparse
import json
from pathlib import Path

from .tet_contact_criteria import record_digests

ANALYSIS = """## Analysis

Write this section by hand; do not leave the prompts in a published record.

- What the run shows against the stage goal (PRD), in one paragraph.
- Each failed gate, and each gate within 10 % of its limit: the measured value, the cause, the evidence.
- Each STOPPED step or cluster: its classification (stalled contact, slow linear convergence, intersection,
  other) and the evidence; STOPPED is not convergence.
- Differences from the previous record of the same scene, with both identities.
- Open items this record adds to or closes.
"""


def _load(path):
    return json.loads(Path(path).read_text())


def _value(entry):
    value = entry.get("value")
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def readme(directory, *, negative_control=None):
    """Return the README text of the judged record in ``directory``."""
    directory = Path(directory)
    if not (directory / "criteria.json").is_file():
        raise ValueError(f"{directory} has no criteria.json: judge the record before writing its README")
    manifest, summary, criteria = (
        _load(directory / name) for name in ("manifest.json", "summary.json", "criteria.json")
    )
    if criteria.get("record_sha256") != record_digests(directory):
        raise ValueError(f"{directory}/criteria.json was not computed from these record files: judge the record again")
    arguments = manifest["arguments"]
    command = " ".join(
        [
            "python -m scripts.monolithic_reference.run_tet_contact",
            str(arguments["scene"]),
            f"--recipe {arguments.get('recipe')}",
            *([f"--method {arguments['method']}"] if arguments.get("method") else []),
            f"--tet-contact {arguments.get('tet_contact')}",
            f"--precision {arguments['precision']}",
            f"--device {arguments['device']}",
            *(["--graph"] if arguments.get("graph") else []),
            *([f"--max-steps {arguments['max_steps']}"] if arguments.get("max_steps") else []),
            *([f"--object {arguments['object']}"] if arguments.get("object") else []),
            f"--output {arguments.get('output')}",
        ]
    )
    evaluator = criteria.get("evaluator", {})
    qualification = criteria.get("qualification", {})
    lines = [
        f"# {arguments['scene']} {arguments['precision']} {arguments['device']}"
        f"{' graph' if arguments.get('graph') else ''}: {criteria['verdict']}",
        "",
        "## Command",
        "",
        f"    {command}",
        "",
        "## Identity",
        "",
        "| item | value |",
        "| --- | --- |",
        f"| source commit | `{manifest.get('source_sha')}` |",
        f"| source tree clean | {qualification.get('source_clean')} (git status {manifest.get('git_status')!r}, "
        f"changed during run {manifest.get('source_files_changed_during_run')}) |",
        f"| runner newton import | `{criteria.get('runner_newton')}` (from the source tree: "
        f"{qualification.get('newton_from_source')}) |",
        f"| solver precision and device as run | {manifest.get('solver_precision')} on {manifest.get('device')} "
        f"(equal to the arguments: {qualification.get('configuration_bound')}) |",
        f"| judge | `{evaluator.get('file')}` sha256 `{evaluator.get('sha256')}` at `{evaluator.get('source_sha')}`, "
        f"file status {evaluator.get('file_status')!r}, newton `{evaluator.get('newton')}`, "
        f"imported modules {evaluator.get('inputs_sha256')} |",
        f"| gates | `{criteria.get('gates_file')}` sha256 `{criteria.get('gates_sha256')}` "
        f"(canonical: {criteria.get('gates_canonical')}, status {criteria.get('gates_status')}) |",
        f"| recipe | sha256 `{manifest.get('recipe_sha256')}` (status {manifest.get('recipe_status')}) |",
        f"| method | sha256 `{manifest.get('method_sha256')}` |",
        f"| tet contact law bound | {qualification.get('tet_identity_bound')}"
        f"{' — ' + qualification['tet_identity_reason'] if qualification.get('tet_identity_reason') else ''} |",
        f"| scope | {criteria.get('verdict_scope')} |",
        "",
        "## Verdict and gates",
        "",
        f"Verdict **{criteria['verdict']}**; run status {summary['status']}, published steps "
        f"{summary.get('published_steps')} of {summary.get('planned_steps')}.",
        "",
        "| gate | value | limit | pass |",
        "| --- | --- | --- | --- |",
    ]
    for name, entry in criteria.get("gates", {}).items():
        lines.append(f"| {name} | {_value(entry)} | {entry.get('limit')} | {entry.get('pass')} |")
    for name, reason in (criteria.get("missing_gates") or {}).items():
        lines.append(f"| {name} | NOT_AVAILABLE | — | False ({reason}) |")
    if criteria.get("record_problems"):
        lines += ["", f"Record problems: {criteria['record_problems']}"]
    diagnostics = criteria.get("diagnostics", {})
    counts = summary.get("publication_counts", {})
    lines += [
        "",
        "## Diagnostics",
        "",
        f"- Publication: {counts}; STOPPED fraction {diagnostics.get('stopped_fraction')}.",
        f"- STOPPED steps (step, reason): {summary.get('stopped_steps', [])[:100]}"
        f"{' (first 100)' if len(summary.get('stopped_steps', [])) > 100 else ''}.",
        f"- Intrusion peak by sample kind [m]: {diagnostics.get('intrusion_peak_by_kind_m')}; inside samples max "
        f"{diagnostics.get('inside_samples_max')}; strict intersections max {diagnostics.get('strict_intersection_pairs_max')}.",
        f"- Tet contact counts (solver): {diagnostics.get('tet_contact_counts')}.",
        f"- Lateral slip [m]: {diagnostics.get('lateral_slip_max_m')}; relative approach max "
        f"{diagnostics.get('relative_approach_max_m')} m.",
        f"- PCG iterations {diagnostics.get('pcg_iterations_total')}, Newton iterations "
        f"{diagnostics.get('newton_iterations_total')}, regularization retries "
        f"{diagnostics.get('regularization_retries_total')}, non-positive curvature "
        f"{diagnostics.get('non_positive_curvature_count')}.",
        f"- Step time median {diagnostics.get('step_seconds_median')} s, max {diagnostics.get('step_seconds_max')} s; "
        f"memory {summary.get('memory')}.",
        f"- Soft-minimum window statistics: {summary.get('tet_contact_window')}.",
        "",
        "## Negative control",
        "",
    ]
    if criteria.get("negative_control"):
        control = criteria["negative_control"]
        lines += [
            f"This run is a negative control: **{control['verdict']}** for `{control['acceptance_run']}` "
            f"(commit `{control['acceptance_source_sha']}`); conditions {control['conditions']}.",
            f"It proves: {control['proves']}.",
        ]
    elif negative_control is not None:
        control_criteria = _load(Path(negative_control) / "criteria.json")
        control = control_criteria.get("negative_control") or {}
        if control.get("acceptance_run") != str(directory.resolve()):
            raise ValueError(
                f"{negative_control} is the negative control of {control.get('acceptance_run')}, not of {directory}"
            )
        if control.get("acceptance_source_sha") != manifest.get("source_sha"):
            raise ValueError(
                f"{negative_control} was judged against commit {control.get('acceptance_source_sha')}, this run is at "
                f"{manifest.get('source_sha')}: judge the negative control again"
            )
        if control_criteria.get("record_sha256") != record_digests(negative_control):
            raise ValueError(
                f"{negative_control}/criteria.json was not computed from these record files: judge the negative "
                "control again"
            )
        lines.append(
            f"Negative control: `{Path(negative_control).resolve()}`, verdict {control.get('verdict', 'NOT_JUDGED')}."
        )
    else:
        lines.append("No negative control is recorded for this run.")
    lines += ["", "## Media", ""]
    if (directory / "render.json").is_file():
        render = _load(directory / "render.json")
        lines.append(f"View {render['view']}; colouring: {render['colouring']}.")
        lines.append("")
        lines += [f"- `render.gif` ({render['gif_fps']} fps of simulated time), `preview.png` (last frame)"]
        lines += [f"- `{k['file']}`: phase {k['phase']}, step {k['step']}" for k in render["keyframes"]]
    else:
        lines.append("No media rendered (run `python -m scripts.monolithic_reference.render_tet_contact`).")
    return "\n".join(lines) + "\n\n" + ANALYSIS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--negative-control", type=Path, help="the judged negative-control run of this record")
    args = parser.parse_args(argv)
    path = args.run / "README.md"
    path.write_text(readme(args.run, negative_control=args.negative_control))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
