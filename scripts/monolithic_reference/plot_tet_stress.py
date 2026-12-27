# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Plot the curves of judged P10d tet stress runs from their records, offline (matplotlib, no solver import).

    python -m scripts.monolithic_reference.plot_tet_stress E1 <criteria-E1.json> --output <new dir> \\
        [--pair <criteria-E1.json>] [--dpi D]
    python -m scripts.monolithic_reference.plot_tet_stress E2 <criteria-E2.json> --output <new dir> \\
        [--pair <criteria-E2.json>] [--dpi D]

The input is a ``tet_stress_criteria`` output and the run records it names (and, for E1, its
``-series.npz``). E1 draws ``torque-angle.png`` (tip torque against tip angle of every mesh, with the
Saint-Venant line G J theta / L), ``saint-venant.png`` (the judged mid-span stiffness of each mesh against the
cell length, its Richardson extrapolation, G J with the gate's band and the scaled shear-modulus controls) and
``pcg.png`` (PCG iterations of every published step of the finest mesh, STOPPED steps marked). E2 draws
``recovery.png`` (the largest vertex distance from the reference settle run over the height at every step both
runs recorded, the phases shaded and the gate's limit at the end of its phase) and ``pcg.png`` (the judged mesh).
``--pair`` adds a second judged run of the same scene, precision, device, recipe and meshes to ``pcg.png``, for
example the block Jacobi run beside the selected preconditioner's. A run record that differs from the one its
criteria judged (``record_sha256``) is an error. ``index.json`` lists every image with its sha256 and the digests of
the criteria files and of every record drawn; the images are for inspection only, never acceptance.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .tet_stress_criteria import load_run, phase_windows, record_digests

SCENES = ("E1", "E2")
PUBLISHED = ("CONVERGED", "STOPPED_ACCEPTED")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("criteria", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair", type=Path, help="criteria of a second judged run of the scene, drawn in pcg.png")
    parser.add_argument("--dpi", type=int, default=120)
    return parser.parse_args(argv)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_criteria(path, scene):
    """The criteria of ``scene`` and the run records they name, finest mesh last (E1 by cells, E2 by vertices)."""
    criteria = json.loads(Path(path).read_text())
    if criteria.get("schema") != "tet-stress-criteria/1" or criteria.get("scene") != scene:
        raise ValueError(f"{path} is not {scene} tet-stress criteria: {criteria.get('schema')} {criteria.get('scene')}")
    runs = [load_run(Path(directory)) for directory in criteria.get("runs") or []]
    if not runs:
        raise ValueError(f"{path} names no run")
    judged = {}
    for key, digests in (criteria.get("record_sha256") or {}).items():
        judged.setdefault(Path(key).name, []).append(digests)
    for run in runs:
        found = judged.get(run.directory.name) or []
        if len(found) != 1 or found[0] != record_digests(run.directory):
            raise ValueError(f"{run.directory} is not the record {path} judged (record_sha256 differs or is missing)")
    if scene == "E1":
        runs.sort(key=lambda run: run.manifest["arguments"]["cells"][0])
    else:
        runs.sort(key=lambda run: len(run.topology["rest_positions"]))
    return criteria, runs


def check_pair(criteria, runs, pair_criteria, pair_runs):
    """The pair is judged on the same scene, precision, device, recipe and meshes as the criteria."""
    for key in ("scene", "precision", "device"):
        if criteria.get(key) != pair_criteria.get(key):
            raise ValueError(f"--pair differs in {key}: {pair_criteria.get(key)} against {criteria.get(key)}")

    def meshes(items):
        return sorted(
            (
                json.dumps(r.manifest["arguments"].get("cells") or r.manifest["arguments"].get("mesh")),
                str(r.manifest.get("recipe_sha256")),
            )
            for r in items
        )

    if meshes(runs) != meshes(pair_runs):
        raise ValueError(f"--pair has other meshes or recipe bytes: {meshes(pair_runs)} against {meshes(runs)}")


def label(criteria):
    """The preconditioner of the judged runs as one short label."""
    option = criteria.get("preconditioner") or {"method": "block_jacobi"}
    rest = ", ".join(f"{k} {v}" for k, v in option.items() if k != "method")
    return f"{option['method']} ({rest})" if rest else option["method"]


def pcg_rows(run):
    """(steps, PCG iterations, STOPPED mask) of the run's published steps; a row without the count is an error."""
    rows = [r for r in run.steps if r.get("publication_status") in PUBLISHED]
    missing = [r.get("step") for r in rows if not isinstance(r.get("linear_iterations"), int)]
    if missing:
        raise ValueError(f"{run.directory}: published steps {missing[:5]} record no linear_iterations")
    steps = np.array([r["step"] for r in rows], dtype=np.int64)
    pcg = np.array([r["linear_iterations"] for r in rows], dtype=np.int64)
    stopped = np.array([r["publication_status"] == "STOPPED_ACCEPTED" for r in rows], dtype=bool)
    return steps, pcg, stopped


def recovery_curve(run, reference):
    """(steps, largest vertex distance from the reference over the height) at every step both runs recorded."""
    steps = np.intersect1d(run.frames["step"], reference.frames["step"])
    if not len(steps):
        raise ValueError(f"{run.directory} and its reference {reference.directory} share no recorded step")
    at = {int(s): i for i, s in enumerate(run.frames["step"])}
    ref = {int(s): i for i, s in enumerate(reference.frames["step"])}
    height = float(run.manifest["recipe"]["height_m"])
    distance = [
        float(np.linalg.norm(run.frames["x"][at[int(s)]] - reference.frames["x"][ref[int(s)]], axis=1).max())
        for s in steps
    ]
    return steps, np.array(distance) / height


def _figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(6.4, 4.4))
    return plt, figure, axes


def _save(plt, figure, output, name, dpi, images):
    figure.tight_layout()
    figure.savefig(output / name, dpi=dpi)
    plt.close(figure)
    images.append({"file": name, "sha256": _sha256(output / name)})


def _plot_pcg(criteria, runs, pair, output, dpi, images):
    plt, figure, axes = _figure()
    for item, item_runs, style in ((criteria, runs, "-"), *(((pair[0], pair[1], "--"),) if pair else ())):
        run = item_runs[-1]
        steps, pcg, stopped = pcg_rows(run)
        line = axes.plot(steps, pcg, style, linewidth=1.0, label=f"{label(item)}: {run.directory.name}")[0]
        if stopped.any():
            axes.scatter(steps[stopped], pcg[stopped], s=12, marker="x", color=line.get_color())
    axes.set_xlabel("step")
    axes.set_ylabel("PCG iterations per step")
    axes.set_title(f"{criteria['scene']} {criteria['precision']}: PCG iterations (x: STOPPED step)")
    axes.legend(fontsize=8)
    _save(plt, figure, output, "pcg.png", dpi, images)


def _plot_e1(criteria, runs, series_path, output, dpi, images):
    series = np.load(series_path)
    saint_venant = criteria["saint_venant"]
    gj = float(saint_venant["shear_modulus_pa"]) * float(saint_venant["torsion_constant_m4"])
    length = float(runs[0].manifest["recipe"]["size_m"][0])
    plt, figure, axes = _figure()
    largest = 0.0
    for run in runs:
        name = run.directory.name
        if f"{name}/tip_angle" not in series.files:
            raise ValueError(f"{series_path} has no series of {name}")
        angle, torque = series[f"{name}/tip_angle"], series[f"{name}/torque_tip"]
        cells = "x".join(str(c) for c in run.manifest["arguments"]["cells"])
        axes.plot(angle, torque, linewidth=1.0, label=cells)
        largest = max(largest, float(np.nanmax(angle)))
    reach = np.linspace(0.0, min(largest, 0.5), 20)
    axes.plot(reach, gj * reach / length, "k--", linewidth=0.8, label="Saint-Venant G J theta / L")
    axes.set_xlabel("tip angle [rad]")
    axes.set_ylabel("tip torque [N m]")
    axes.set_title(f"E1 {criteria['precision']}, {label(criteria)}: torque against angle")
    axes.legend(fontsize=8)
    _save(plt, figure, output, "torque-angle.png", dpi, images)

    mid = saint_venant["mid_span"]
    rows = sorted(saint_venant["rows"], key=lambda row: row["cells"][0])
    cell = np.array([length / row["cells"][0] for row in rows])
    plt, figure, axes = _figure()
    gate = criteria["gates"].get("saint_venant_extrapolation") or {}
    if "limit" in gate:
        limit = float(gate["limit"])
        axes.axhspan(gj * (1 - limit), gj * (1 + limit), color="0.9", label=f"G J +/- {limit:g} (gate)")
    axes.axhline(gj, color="k", linewidth=0.8, label=f"G J = {gj:.4g} N m^2")
    for scale in sorted(saint_venant.get("shear_modulus_controls_pass") or {}, key=float):
        axes.axhline(gj * float(scale), color="r", linestyle=":", linewidth=0.8, label=f"control {scale} G J")
    axes.plot(cell, mid["values"], "o-", label="mid-span T / theta'")
    axes.plot([0.0], [mid["extrapolated"]], "s", label=f"extrapolated, error {mid['extrapolated_relative_error']:.3g}")
    axes.set_xlim(left=-0.05 * cell.max())
    axes.set_xlabel("cell length along the beam [m]")
    axes.set_ylabel("torsional stiffness [N m^2]")
    axes.set_title(f"E1 {criteria['precision']}: Saint-Venant check, order {mid['minimum_observed_order']:.3g}")
    axes.legend(fontsize=7)
    _save(plt, figure, output, "saint-venant.png", dpi, images)


def _plot_e2(criteria, runs, output, dpi, images):
    if not criteria.get("reference"):
        raise ValueError("the E2 criteria name no reference settle run")
    run, reference = runs[-1], load_run(Path(criteria["reference"]))
    steps, fraction = recovery_curve(run, reference)
    plt, figure, axes = _figure()
    shades = ("0.95", "0.88")
    for index, (name, first, last, _phase) in enumerate(phase_windows(run.manifest["recipe"])):
        axes.axvspan(first - 0.5, last + 0.5, color=shades[index % 2], linewidth=0)
        axes.text(
            0.5 * (first + last), 1.0, name, transform=axes.get_xaxis_transform(), ha="center", va="top", fontsize=7
        )
    axes.plot(steps, fraction, linewidth=1.0, label=f"{label(criteria)}: {run.directory.name}")
    gate = criteria["gates"].get("recovery") or {}
    found = criteria.get("recovery") or {}
    if "limit" in gate and "step" in found:
        axes.plot([found["step"]], [found["fraction"]], "o", label=f"gate value {found['fraction']:.3g}")
        axes.axhline(float(gate["limit"]), color="r", linestyle=":", linewidth=0.8, label=f"limit {gate['limit']:g}")
    axes.set_yscale("log")
    axes.set_xlabel("step")
    axes.set_ylabel("max distance from the reference / height")
    axes.set_title(f"E2 {criteria['precision']}: recovery against the reference settle run")
    axes.legend(fontsize=8, loc="lower left")
    _save(plt, figure, output, "recovery.png", dpi, images)


def plot(args):
    criteria, runs = load_criteria(args.criteria, args.scene)
    pair = load_criteria(args.pair, args.scene) if args.pair is not None else None
    if pair is not None:
        check_pair(criteria, runs, *pair)
    series = Path(args.criteria).with_name(Path(args.criteria).stem + "-series.npz")
    if args.scene == "E1" and not series.is_file():
        raise ValueError(f"{args.criteria} has no series file {series.name}")
    args.output.mkdir(parents=True, exist_ok=False)
    images = []
    if args.scene == "E1":
        _plot_e1(criteria, runs, series, args.output, args.dpi, images)
    else:
        _plot_e2(criteria, runs, args.output, args.dpi, images)
    _plot_pcg(criteria, runs, pair, args.output, args.dpi, images)
    inputs = [Path(args.criteria)] + ([series] if series.is_file() else []) + ([Path(args.pair)] if pair else [])
    records = [*runs, *(pair[1] if pair else [])]
    if args.scene == "E2":
        records.append(load_run(Path(criteria["reference"])))
    index = {
        "schema": "tet-stress-plots/1",
        "scene": args.scene,
        "criteria": str(Path(args.criteria).resolve()),
        "pair": None if pair is None else str(Path(args.pair).resolve()),
        "inputs_sha256": {str(path.resolve()): _sha256(path) for path in inputs},
        "records_sha256": {str(run.directory.resolve()): record_digests(run.directory) for run in records},
        "verdict": criteria.get("verdict"),
        "images": images,
        "purpose": "inspection only, never acceptance",
    }
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def main(argv=None):
    plot(parse_arguments(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
