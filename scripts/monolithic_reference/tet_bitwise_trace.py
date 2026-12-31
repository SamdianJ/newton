# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-step SHA-256 traces of single-tet scenes and P9d floating-base scenes, for bitwise comparison of two
checkouts (P9e set X2).

    python -m scripts.monolithic_reference.tet_bitwise_trace trace --output a.json \\
        [--scenes ...] [--steps N | --scene-steps SCENE=N ...] [--devices cpu] [--expect-checkout DIR] \\
        [--perturb KEY:STEP [--perturb-field velocity|force]]
    python -m scripts.monolithic_reference.tet_bitwise_trace compare a.json b.json [--output c.json]

Each step hashes every Warp array of the state (including the solver's private
namespaces), the published contact forces and the Stats counters (status, Newton,
line-search and PCG counts, regularization, linear attempt statuses, graph captures;
wall-clock fields excluded). The quick snapshot windows need CUDA (Sharpa/Franka
meshes); their CPU entries are NOT_APPLICABLE, not PASS. ``identity`` refuses an empty scene or
device list.

To trace another checkout with this tool, run from a directory outside both checkouts
with ``PYTHONPATH=<checkout>``: ``newton`` and the existing ``scripts.monolithic_reference``
modules then resolve into that checkout, while this file (absent there) resolves into
the tool's worktree through the namespace package. ``--expect-checkout`` makes the
trace refuse a ``newton`` import from anywhere else; the report records the import, the
checkout HEAD and its ``newton/`` status. ``--perturb KEY:STEP`` flips the lowest bit of
one array right after step STEP of the configuration KEY (``scene/device/precision``):
a particle velocity (with its bound history copy; the dynamics then diverge) or, with
``--perturb-field force``, only the published contact particle force in the solver's
history, to prove that ``compare`` detects a one-bit change in that field.

A requested configuration whose construction raises is recorded as ERROR; ``compare``
exits non-zero unless every configuration is IDENTICAL, NOT_APPLICABLE, or NOT_RUN
because its device was not requested on either side, and at least one is IDENTICAL.
The trace command exits non-zero when any requested configuration is ERROR or INACTIVE,
and a ``--perturb`` that names no traced configuration and step raises; one whose
configuration fails to build, or has no particle arrays to flip (the floating hand), is
written to the report with the reason and exits non-zero.

Scenes: five single-tet scenes; ``floating-hand-e1a``, a P9d floating-base recipe traced
from t = 0 (its first steps are the approach: floating-root drive and dynamics, no
contact); and two frozen P9d fixed-state windows on CUDA, ``floating-grasp-box``
(hand-object contact) and ``floating-fist-self`` (same-tree self-collision). The fixtures
store no state: their protocol replays the recipe from t = 0 to the window start, which
the trace does before tracing the window (CPU entries NOT_APPLICABLE: 1100-2600 replay
steps at about 0.9 s per step). The fixtures freeze FP32 with CUDA graphs; the trace also
runs an FP64 graph entry of each window, which is a diagnostic extension and not the P9d
frozen protocol (each entry records ``protocol``). The window factory refuses a fixture
whose frozen precision and graph setting are not among the traced configurations. The
digest of the replayed window-start state and the replayed step count are recorded and
compared separately from the window records, so a replay difference is told apart from
a difference inside the window.

Activity: each floating configuration records per-step activity from the published
``actor_contact_pairs`` (loaded hand-object pairs, loaded ``A-self`` pairs). A step
counts only when ``advance()`` returned without raising, the solver's step generation
moved and the step was not rolled back. The entry records ``steps_active`` and the
traced ``steps``. A window is INACTIVE, which fails the trace and the comparison, when
its required activity breaks the window's rule: ``floating-fist-self`` needs self
contact on every traced step (its fixture was selected as the earliest window with self
contact on every step); ``floating-grasp-box`` needs hand-object contact on at least one
step (its fixture is the hold phase of an analytic grasp state, selected without a
per-step activity rule).

Set X2' (plan PR3a): ``multi-e1-off``, ``multi-e2-off`` and ``multi-e3-off`` trace the E1-E3 recipes
(several tet bodies) with tet contact off, on CPU FP64 eager and CUDA FP32 graph. A checkout without
multi-tet support cannot build them, so they are traced only when named with ``--scenes`` (the default
scene list is the single-tet and floating set of X2).

Spike S-008 (rigid contact cost) adds opt-in scenes, traced only when named. ``rigid-<case>`` runs a
``rigid_perf_cases`` case from t = 0 over its full length (box-drop, ball-ramp and the 64-box stack also on CPU
FP64; the refined box and the mixed drop need CUDA) and ends after the first rolled-back step
(``stopped_at_rollback``). ``pr-<case>`` runs a frozen pr case through the checkout's ``run_pr_e2e.run_case`` in
this process over its frozen length and records every ``SolverMonolithic.step`` (``trace_pr_case``); a case that
steps more than one solver, or whose receipt is ERROR, is ERROR. Every step record also holds ``pairs``, the
SHA-256 of the published ``actor_contact_pairs`` with every float as ``float.hex`` (``pairs_digest``), and
``pool``, the contact pool counts of the step; ``compare`` compares both. ``diagnostics`` (spatial candidate and
refresh counts) is listed in the comparison and never compared.

Stage P13 (cloth) adds opt-in scenes, traced only when named: ``cloth-<case>`` runs a ``cloth_perf_cases`` case from
t = 0 over its full length on CUDA in both precisions, and ``cloth-stack-small`` also on CPU. Each step record's
activity counts active cloth and shape contacts, stopped steps, linear retries and rejected trials; a scene whose
``CLOTH_ACTIVITY`` is not reached is INACTIVE (a trace of the sphere stack that ends before its first stopped step
does not test one). The sheets that fall or hang end after their first rolled-back step, like a rigid trace; the step
of ``cloth-pair`` and ``cloth-self-fold`` raises there instead, so their trace goes on and ``compare`` gives ERRORS.

Steps: 100 per configuration by default, the fixture window length (200) for the fixed
windows. ``--steps`` sets every configuration, ``--scene-steps`` one scene. Only the inputs
of the scenes a trace builds are hashed (same device predicate as the trace); a missing
input fails the trace, and ``compare`` counts an input hashed on one side only, or not at
all, as a difference. The path and sha256 of the scene-builder modules those scenes import
are recorded as well; ``compare`` fails on a module whose bytes differ unless it is named
with ``--allow-module-diff`` (an acknowledged builder change, kept in the comparison
output). The retained asset root and the sha256 of its tracked manifest are recorded,
and ``compare`` requires equal manifests. ``compare`` also fails when either traced
checkout's ``newton/`` status is not empty (unknown counts as dirty), and ``trace``
recomputes the checkout HEAD and ``newton/`` status, the tool and its HEAD, the inputs,
the scene-builder modules and the retained assets (root, resolved data link, manifest
sha256) after tracing and exits non-zero on any change (``identity_drift``); an identity
that can no longer be computed at the end (a deleted input or module) is a drift too. ``compare`` fails when either report lacks ``identity_drift`` or
was written by a tool other than the one comparing (``tool_sha256``). The comparison
output records ``passed`` and ``unacknowledged_module_diffs``.

The report records the solver's graph capture/replay totals from its Stats and the
hashed state array names.
"""

import argparse
import collections.abc
import dataclasses
import enum
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton

from .run_tet_contact import _graph_totals

TOOL = Path(__file__).resolve()
# (device, precision, use_cuda_graph)
CONFIGS = {
    "quick-windows": (("cuda:0", "fp64", True), ("cuda:0", "fp32", True)),
    "floating-windows": (("cuda:0", "fp64", True), ("cuda:0", "fp32", True)),
    "default": (("cpu", "fp64", False), ("cpu", "fp32", False), ("cuda:0", "fp64", True), ("cuda:0", "fp32", True)),
    # Set X2': several tet bodies with tet contact off (plan PR3a).
    "multi-off": (("cpu", "fp64", False), ("cuda:0", "fp32", True)),
    # S-008 rigid cases: analytic shapes also on CPU FP64; texture SDF meshes on CUDA only.
    "rigid-analytic": (("cpu", "fp64", False), ("cuda:0", "fp64", True), ("cuda:0", "fp32", True)),
    "rigid-mesh": (("cuda:0", "fp64", True), ("cuda:0", "fp32", True)),
    # P13 cloth cases: the full scenes on CUDA, the small stack also on CPU.
    "cloth": (("cuda:0", "fp64", True), ("cuda:0", "fp32", True)),
    "cloth-small": (("cpu", "fp64", False), ("cpu", "fp32", False), ("cuda:0", "fp32", True)),
    # S-008 frozen pr cases, each in its manifest precision (FP32) with CUDA graphs.
    "pr-cases": (("cuda:0", "fp32", True),),
}


def _arrays(obj, prefix, seen):
    """Yield (name, numpy array) for every Warp array reachable through plain newton attributes."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    for name, value in sorted(vars(obj).items()):
        if isinstance(value, wp.array):
            yield f"{prefix}{name}", value.numpy()
        elif hasattr(value, "__dict__") and not callable(value) and type(value).__module__.startswith("newton"):
            yield from _arrays(value, f"{prefix}{name}.", seen)


def digest(pairs):
    """SHA-256 over (name, dtype, shape, raw bytes) of each named array, in the given order."""
    h = hashlib.sha256()
    for name, raw in pairs:
        value = np.asarray(raw)
        h.update(name.encode())
        h.update(str(value.dtype).encode() + str(value.shape).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def _plain_scalar(value):
    return isinstance(value, (int, float, str, bool, enum.Enum, type(None)))


def stats_record(stats):
    """Exact repr of every Stats scalar and numeric tuple, without wall-clock fields."""
    record = {}
    for field in dataclasses.fields(stats):
        if "time" in field.name or "seconds" in field.name:
            continue
        value = getattr(stats, field.name)
        if _plain_scalar(value) or (isinstance(value, tuple) and all(_plain_scalar(v) for v in value)):
            record[field.name] = repr(value)
    v = stats.variational or {}
    record["publication"] = str(v.get("publication_status"))
    record["linear_attempts"] = repr(
        [
            (a.get("iteration"), a.get("retry"), a.get("iterations"), a.get("status"))
            for a in v.get("linear_direction_attempts", [])
        ]
    )
    graphs = v.get("graphs") or {}
    record["graph_captures"] = repr(
        {name: (s.get("captures"), s.get("replays")) for name, s in (graphs.get("segments") or {}).items()}
    )
    residual = v.get("residual")
    if isinstance(residual, np.ndarray):
        record["residual"] = digest([("residual", residual)])
    return record


def canonical(value):
    """A JSON value of ``value`` that keeps every bit: floats as ``float.hex`` (``-0.0`` differs from ``0.0``),
    mappings with sorted string keys, sequences as lists in their order. Anything else raises TypeError."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    if isinstance(value, np.ndarray):
        return [canonical(v) for v in value.tolist()]
    if isinstance(value, collections.abc.Mapping):
        return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, collections.abc.Sequence):
        return [canonical(v) for v in value]
    raise TypeError(f"no exact JSON form for a {type(value).__name__}")


def pairs_digest(pairs):
    """SHA-256 of the canonical JSON of the published ``actor_contact_pairs`` (order kept, every float bit)."""
    text = json.dumps(canonical(pairs), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


#: Spatial candidate diagnostics a record lists without comparing them (S-008 changes them on purpose).
DIAGNOSTIC_SKIP = ("graphs", "reference_graphs", "scope")


def step_record(solver, state):
    """Hashes of the state and published forces, the Stats record, the published contact pairs (``pairs``, a
    digest) and contact pool counts (``pool``), all compared; ``diagnostics`` (spatial candidate counts, kept trial
    evaluations) is listed only."""
    stats = solver.last_stats
    record = {"state": digest(_arrays(state, "", set()))}
    if not stats.rolled_back:
        forces = solver.get_contact_forces(state)
        record["forces"] = digest(
            (name, getattr(forces, name))
            for name in ("particle_force", "body_wrench", "joint_force", "cable_torque")
            if getattr(forces, name, None) is not None
        )
    record["stats"] = stats_record(stats)
    v = stats.variational or {}
    if "actor_contact_pairs" in v:
        record["pairs"] = pairs_digest(v["actor_contact_pairs"])
    if "contact_pool" in v:
        record["pool"] = json.dumps(canonical(v["contact_pool"]), sort_keys=True)
    spatial = v.get("contact_spatial")
    if isinstance(spatial, collections.abc.Mapping):
        record["diagnostics"] = {
            k: value
            for k, value in spatial.items()
            if k not in DIAGNOSTIC_SKIP and isinstance(value, (bool, int, float))
        }
    if "trial_reuse" in v:
        # Accepted trials and those whose evaluation the next iterate kept.
        record.setdefault("diagnostics", {})["trial_reuse"] = dict(v["trial_reuse"])
    return record


def state_array_names(state):
    """Names of the arrays a state record hashes (the solver's private namespaces included)."""
    return [name for name, _ in _arrays(state, "", set())]


PERTURB_FIELDS = ("velocity", "force")


def flip_lowest_bit(state, field="velocity"):
    """Flip the lowest bit of the first nonzero component of one array; returns (array names, flat index).

    ``velocity`` flips the particle velocity consistently in the state and the solver's bound history copy
    (the solver rejects a state that differs from it), so the dynamics diverge from that step on. ``force``
    flips only the published ``_monolithic_coupled.contact_particle_force``, which the next step overwrites:
    it tests that the force record and the private history arrays are hashed, independently of dynamics.
    """
    if getattr(state, "particle_qd", None) is None or state.particle_qd.size == 0:
        raise ValueError(
            "the configuration has no particle arrays; --perturb flips a particle velocity or the particle contact "
            "force only"
        )
    history = state._monolithic_coupled
    if field == "velocity":
        arrays = {"particle_qd": state.particle_qd, "_monolithic_coupled.bound_v": history.bound_v}
    elif field == "force":
        arrays = {"_monolithic_coupled.contact_particle_force": history.contact_particle_force}
    else:
        raise ValueError(f"Unknown perturbation field {field!r}; use one of {PERTURB_FIELDS}")
    first = next(iter(arrays.values())).numpy().reshape(-1)
    index = int(np.flatnonzero(first != 0)[0]) if np.any(first != 0) else 0
    for array in arrays.values():
        values = array.numpy()
        bits = values.reshape(-1).view(np.uint32 if values.dtype == np.float32 else np.uint64)
        bits[index] ^= 1
        array.assign(values)
    return sorted(arrays), index


# ---------------------------------------------------------------------------
# Scenes: each factory returns (solver, state, advance) where advance() runs one step.
# ---------------------------------------------------------------------------


def _quick(case_id):
    def build(device, precision, graph):
        from scripts.monolithic_reference.quick_scenes import WINDOWS  # noqa: PLC0415
        from scripts.monolithic_reference.retained_assets import ASSET_ROOT  # noqa: PLC0415
        from scripts.monolithic_reference.state_snapshots import load_snapshot  # noqa: PLC0415

        fixtures = Path(sys.modules["scripts.monolithic_reference.quick_scenes"].__file__).with_name("fixtures")
        cases = json.loads((fixtures / "quick_cases_v1.json").read_text())["cases"]
        suffix = "-fp32" if precision == "fp32" else ""
        case = next(c for c in cases if c["id"] in (case_id + suffix, case_id) and precision in c["gates"])
        window = WINDOWS[case["scene"]](precision, device)
        values, model_values = load_snapshot(ASSET_ROOT / "data" / case["snapshot"]["path"], case["snapshot"]["sha256"])
        window.start(values, model_values, case["snapshot"]["step"])
        return window.solver, window.state, window.advance

    return build


def _tet(cells):
    def build(device, precision, graph):
        from scripts.monolithic_reference.tet_benchmarks import TetBenchmark  # noqa: PLC0415

        bench = TetBenchmark(
            "cantilever", cells=cells, device=device, pcg_mode="production", use_cuda_graph=graph, precision=precision
        )
        return bench.solver, bench.state, bench.step

    return build


def _actor_coupling(device, precision, graph):
    """actor_coupling_v1.json (pusher, two rigid boxes, one tet) from t = 0 with its recorded control program."""
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    from scripts.monolithic_reference.run_actor_coupling import (  # noqa: PLC0415
        build_model,
        load_case,
        production_solver_options,
        targets,
    )

    case = load_case()
    model = build_model(device=device)
    options = production_solver_options(case["solver"])
    options.update(precision=precision, use_cuda_graph=graph, pcg_mode="production")
    solver = SolverMonolithic(
        model,
        **options,
        contact_stiffness=case["contact_stiffness"],
        normal_smoothing=case["normal_smoothing_m"],
        friction_coefficient=case["friction_coefficient"],
        friction_velocity_scale=case["friction_velocity_scale"],
        joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
        tet_rest_density=wp.full(model.tet_count, case["density_kg_m3"], dtype=float, device=model.device),
    )
    state, control = solver.create_state(dt=case["dt"]), model.control()
    actor = solver._articulation_actor
    clock = {"step": 0}

    def advance():
        clock["step"] += 1
        q, v, _ = targets(case, clock["step"])
        tq, tv = control.joint_target_q.numpy(), control.joint_target_qd.numpy()
        tq[list(actor.target_indices)] = q
        tv[list(actor.dof_indices)] = v
        control.joint_target_q.assign(tq)
        control.joint_target_qd.assign(tv)
        solver.step(state, state, control, dt=case["dt"])

    return solver, state, advance


def _single(scene, obj):
    def build(device, precision, graph):
        from scripts.monolithic_reference.tet_contact_scenes import (  # noqa: PLC0415
            FIXTURES,
            TetContactScene,
            load_recipe,
        )

        recipe = load_recipe(FIXTURES / "tet_contact_single_frozen_v1.json")
        run = TetContactScene(recipe, scene, device=device, precision=precision, use_cuda_graph=graph, obj=obj)
        return run.solver, run.state, run.step

    return build


def _multi(scene, recipe_name):
    """An E1-E3 recipe scene (several tet bodies) with tet contact off, from t = 0 (set X2')."""

    def build(device, precision, graph):
        from scripts.monolithic_reference.tet_contact_scenes import (  # noqa: PLC0415
            FIXTURES,
            TetContactScene,
            load_recipe,
        )

        recipe = load_recipe(FIXTURES / recipe_name)
        run = TetContactScene(recipe, scene, device=device, precision=precision, use_cuda_graph=graph)
        return run.solver, run.state, run.step

    return build


def _rigid(case):
    """An S-008 rigid case (``rigid_perf_cases``) from t = 0 with zero control."""

    def build(device, precision, graph):
        from scripts.monolithic_reference import rigid_perf_cases  # noqa: PLC0415

        run = rigid_perf_cases.build(case, device, precision, graph)
        return run.solver, run.state, run.step

    return build


def _cloth(case):
    """A P13 cloth case (``cloth_perf_cases``) from t = 0, with its activity probe."""

    def build(device, precision, graph):
        from scripts.monolithic_reference import cloth_perf_cases  # noqa: PLC0415

        run = cloth_perf_cases.build(case, device, precision, graph)
        return run.solver, run.state, run.step, lambda stats: cloth_perf_cases.activity(run)

    return build


def _pr_manifest():
    """The frozen pr cases of this tool's checkout, by id."""
    path = Path(__file__).with_name("fixtures") / "pr_e2e_cases_frozen_v1.json"
    return {case["id"]: case for case in json.loads(path.read_text())["cases"]}


def trace_pr_case(case_id, device, precision):
    """Trace a frozen pr case over its full frozen length: the checkout's ``run_pr_e2e.run_case`` runs in this
    process (into a temporary directory) while every ``SolverMonolithic.step`` call is recorded after it returns.
    Returns the configuration entry; a case that steps more than one solver, or whose receipt is ERROR, is ERROR."""
    from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

    from scripts.monolithic_reference import run_pr_e2e as runner  # noqa: PLC0415

    case = next((c for c in runner.load_manifest(runner.MANIFEST)["cases"] if c["id"] == case_id), None)
    if case is None:
        raise ValueError(f"pr case {case_id} is not in {runner.MANIFEST}")
    if case["precision"] != precision:
        raise ValueError(f"pr case {case_id} is frozen in {case['precision']}, not {precision}")
    original = SolverMonolithic.step
    records, solvers, last = [], set(), {}

    def step(self, state_in, state_out, *args, **kwargs):
        solvers.add(id(self))
        try:
            result = original(self, state_in, state_out, *args, **kwargs)
        except Exception as failure:  # Keep the hash of the failing step's state too.
            records.append(
                {"state": digest(_arrays(state_out, "", set())), "error": f"{type(failure).__name__}: {failure}"}
            )
            raise
        record = step_record(self, state_out)
        record["error"] = None
        records.append(record)
        last.update(solver=self, state=state_out)
        return result

    with tempfile.TemporaryDirectory() as folder, patch.object(SolverMonolithic, "step", step):
        receipt = runner.run_case(case, Path(folder), device=device, manifest_sha256=None)
    entry = {
        "status": "TRACED",
        "steps": case["steps"],
        "graph_requested": str(device).startswith("cuda"),
        "receipt_status": receipt.get("status"),
        "solvers": len(solvers),
        "records": records,
    }
    if last:
        entry.update(_graph_totals(last["solver"].last_stats.variational))
        entry["state_arrays"] = state_array_names(last["state"])
    if receipt.get("status") == "ERROR":
        entry.update(status="ERROR", error=receipt.get("error"))
    elif len(solvers) != 1:
        entry.update(status="ERROR", error=f"the case stepped {len(solvers)} solvers; the trace expects one")
    return entry


def _floating_module():
    from scripts.monolithic_reference import floating_hand_scenes  # noqa: PLC0415

    return floating_hand_scenes


def activity_probe(model, object_body):
    """Per-step activity counter from the published ``actor_contact_pairs``: loaded hand-object pairs (one shape on
    ``object_body``, the other on a dynamic hand body; object-table and other static pairs do not count) and loaded
    same-tree self-collision pairs (kind ``A-self``)."""
    bodies = model.shape_body.numpy()
    object_shapes = set() if object_body is None else {int(s) for s in np.flatnonzero(bodies == object_body)}
    hand_shapes = {int(s) for s in np.flatnonzero(bodies >= 0)} - object_shapes

    def probe(stats):
        pairs = (stats.variational or {}).get("actor_contact_pairs") or ()
        loaded = [p for p in pairs if any(abs(x) > 0 for end in p.get("world_wrench", ()) for x in end)]
        return {
            "object_active_pairs": sum(
                (p["source"] in object_shapes and p["target"] in hand_shapes)
                or (p["target"] in object_shapes and p["source"] in hand_shapes)
                for p in loaded
            ),
            "self_active_pairs": sum(p.get("kind") == "A-self" for p in loaded),
        }

    return probe


def _floating_hand(recipe_name):
    """A P9d floating-base recipe (floating mount) traced from t = 0. In E1a the first 100 steps are the approach:
    floating-root dynamics and drive only, without hand-object or self contact."""

    def build(device, precision, graph):
        module = _floating_module()
        recipe = module.load_recipe(Path(module.__file__).with_name("fixtures") / recipe_name)
        scene = module.FloatingHandScene(recipe, device=device, precision=precision, use_cuda_graph=graph)
        if scene.mount != "floating" or not scene.solver._floating.count:
            raise ValueError(f"{recipe_name} does not build a floating-base tree")
        return scene.solver, scene.state, scene.step, activity_probe(scene.model, scene.object_body)

    return build


def _floating_window(fixed_name):
    """A frozen P9d fixed-state window (floating mount): the recipe is replayed deterministically from t = 0 to the
    window start (the fixture's protocol; no state file exists), then the window is traced.

    The fixture freezes one precision and graph setting (FP32 with graphs); that configuration must be among the
    traced ones (``CONFIGS["floating-windows"]``), otherwise this raises. Other traced configurations (FP64) are a
    diagnostic extension, labelled ``protocol: extension``. The fifth element is the replayed window start: the
    step count reached and the digest of the state there."""

    def build(device, precision, graph):
        module = _floating_module()
        root = Path(module.__file__).resolve().parents[2]
        fixed = json.loads((root / _FIXTURES / fixed_name).read_text())
        if fixed.get("status") != "FROZEN" or "floating" not in fixed["mounts"]:
            raise ValueError(f"{fixed_name} is not a FROZEN fixed state with a floating mount")
        frozen = (fixed.get("precision"), bool(fixed.get("use_cuda_graph")))
        traced = {(p, g) for _, p, g in CONFIGS["floating-windows"]}
        if frozen not in traced:
            raise ValueError(
                f"{fixed_name} freezes precision/graph {frozen}, which is not among the traced configurations "
                f"{sorted(traced)}"
            )
        recipe = module.load_recipe(root / fixed["recipe"])
        scene = module.FloatingHandScene(
            recipe, device=device, precision=precision, use_cuda_graph=graph, mount="floating"
        )
        start = int(fixed["window_steps"][0])
        while scene.steps < start:
            before = scene.steps
            scene.step()
            if scene.steps == before:
                raise RuntimeError(f"{fixed_name}: replay to the window start rolled back at step {before}")
        window_start = {
            "steps": scene.steps,
            "state": digest(_arrays(scene.state, "", set())),
            "protocol": "frozen" if (precision, bool(graph)) == frozen else "extension",
        }
        return scene.solver, scene.state, scene.step, activity_probe(scene.model, scene.object_body), window_start

    return build


DEFAULT_STEPS = 100
#: S-008 rigid scenes: trace name -> (``rigid_perf_cases`` case, CONFIGS kind). Box and ball scenes use analytic
#: shapes; the refined box and the mixed drop need texture SDF meshes.
RIGID_KINDS = {
    "rigid-box-drop": ("box-drop", "rigid-analytic"),
    "rigid-box-drop-refine10": ("box-drop-refine10", "rigid-mesh"),
    "rigid-ball-ramp": ("ball-ramp", "rigid-analytic"),
    "rigid-mixed-drop": ("mixed-drop", "rigid-mesh"),
    "rigid-stack-64": ("stack-64", "rigid-analytic"),
}
RIGID_SCENES = {name: case for name, (case, _) in RIGID_KINDS.items()}
#: S-008 pr scenes: trace name -> frozen pr case (``pr_e2e_cases_frozen_v1.json`` of this tool's checkout).
PR_SCENES = {f"pr-{case_id}": case for case_id, case in _pr_manifest().items()}
#: P13 cloth scenes: trace name -> (``cloth_perf_cases`` case, CONFIGS kind).
CLOTH_KINDS = {
    "cloth-stack-small": ("stack-small", "cloth-small"),
    **{
        f"cloth-{case}": (case, "cloth")
        for case in ("stack-sphere", "stack-table", "stack-sphere-mesh", "pair", "self-fold", "hang-40", "hang-64")
    },
}
CLOTH_SCENES = {name: case for name, (case, _) in CLOTH_KINDS.items()}
_BOTH_CONTACTS = (("cloth_contacts", "any"), ("shape_contacts", "any"))
#: Activity each cloth scene must reach; the hanging sheets have no contact.
CLOTH_ACTIVITY = {
    "cloth-stack-small": _BOTH_CONTACTS,
    "cloth-stack-sphere": (
        *_BOTH_CONTACTS,
        ("stopped_steps", "any"),
        ("retries", "any"),
        ("rejected_trials", "any"),
    ),
    "cloth-stack-table": _BOTH_CONTACTS,
    "cloth-stack-sphere-mesh": _BOTH_CONTACTS,
    "cloth-pair": (("cloth_contacts", "any"),),
    "cloth-self-fold": (("cloth_contacts", "any"),),
}
#: Scenes whose trace ends at the first rolled-back step: later steps would retry the same state.
ROLLBACK_ENDS = (*RIGID_SCENES, *CLOTH_SCENES)
FLOATING_RECIPE = "floating_hand_e1a_capsule_v1.json"
# name -> (fixture, required activity, rule). "every": the activity on every traced step (fist-self was selected as
# the earliest window with self contact on every step); "any": on at least one step (grasp-box is the hold phase of an
# analytic grasp state, selected without a per-step activity rule).
FLOATING_WINDOWS = {
    "floating-grasp-box": ("floating_hand_fixed_grasp_box_v1.json", "object_active_pairs", "any"),
    "floating-fist-self": ("floating_hand_fixed_fist_self_v1.json", "self_active_pairs", "every"),
}
# Activity a scene must show in its traced steps; a window that breaks its rule is INACTIVE (it would not test contact).
# One (activity, rule) or a tuple of them.
REQUIRED_ACTIVITY = {
    **{name: (required, rule) for name, (_, required, rule) in FLOATING_WINDOWS.items()},
    **CLOTH_ACTIVITY,
}
CPU_NOT_APPLICABLE = {
    "quick-windows": "quick snapshot windows need CUDA (Sharpa/Franka meshes and SDF)",
    "cloth": "the full cloth scenes take hours on CPU; cloth-stack-small covers it",
    "rigid-mesh": "prism, mesh and refined box shapes need a CUDA texture SDF",
    "pr-cases": "the frozen pr cases are CUDA FP32 graph runs",
    "floating-windows": "fixed-state floating windows replay 1100-2600 recipe steps first, about 0.9 s per step "
    "on CPU; traced on CUDA only",
}


def fixed_window_steps(name):
    """Length of a fixed-state window (window_steps of its FROZEN fixture)."""
    fixed = json.loads((Path(__file__).with_name("fixtures") / FLOATING_WINDOWS[name][0]).read_text())
    first, last = fixed["window_steps"]
    return int(last) - int(first)


def default_steps(name, device):
    """Default traced steps: the fixture window for fixed-state floating windows, else DEFAULT_STEPS."""
    if name in FLOATING_WINDOWS:
        return fixed_window_steps(name)
    if name in RIGID_SCENES:
        from scripts.monolithic_reference import rigid_perf_cases  # noqa: PLC0415

        return rigid_perf_cases.default_steps(RIGID_SCENES[name])
    if name in CLOTH_SCENES:
        from scripts.monolithic_reference import cloth_perf_cases  # noqa: PLC0415

        return cloth_perf_cases.default_steps(CLOTH_SCENES[name])
    if name in PR_SCENES:
        return int(PR_SCENES[name]["steps"])
    return DEFAULT_STEPS


SCENES = {
    "quick-sharpa-close": (_quick("sharpa-close"), "quick-windows"),
    "quick-sharpa-lift": (_quick("sharpa-lift"), "quick-windows"),
    "quick-franka-grasp": (_quick("franka-grasp"), "quick-windows"),
    "quick-franka-release": (_quick("franka-release"), "quick-windows"),
    "tet-cantilever-2": (_tet((20, 2, 2)), "default"),
    "tet-cantilever-4": (_tet((40, 4, 4)), "default"),
    "actor-coupling": (_actor_coupling, "default"),
    "single-cube-r2": (_single("single-cube", "cube_r2"), "default"),
    "single-ball-r2": (_single("single-ball", "ball_r2"), "default"),
    # P9d floating base (Allegro hand on a floating wrist, capsule object) from t = 0: approach only, no contact.
    "floating-hand-e1a": (_floating_hand(FLOATING_RECIPE), "default"),
    # P9d fixed-state windows (CUDA): hand-object contact (grasp box hold) and same-tree self-collision (fist).
    **{name: (_floating_window(fixed), "floating-windows") for name, (fixed, *_) in FLOATING_WINDOWS.items()},
    # Set X2' (several tet bodies, tet contact off); traced only when named.
    "multi-e1-off": (_multi("E1", "tet_contact_e1_stack_frozen_v1.json"), "multi-off"),
    "multi-e2-off": (_multi("E2", "tet_contact_e2_balls_frozen_v1.json"), "multi-off"),
    "multi-e3-off": (_multi("E3", "tet_contact_e3_bin_frozen_v1.json"), "multi-off"),
    # S-008 rigid cases (full length; a trace stops after a rolled-back step) and frozen pr cases.
    **{name: (_rigid(case), kind) for name, (case, kind) in RIGID_KINDS.items()},
    **dict.fromkeys(PR_SCENES, (None, "pr-cases")),
    # P13 cloth cases (full length; a trace stops after a rolled-back step).
    **{name: (_cloth(case), kind) for name, (case, kind) in CLOTH_KINDS.items()},
}
#: Scenes traced only when named: checkouts without multi-tet support cannot build the multi scenes, and the S-008
#: rigid and pr scenes and the P13 cloth scenes are long acceptance traces.
OPT_IN_SCENES = ("multi-e1-off", "multi-e2-off", "multi-e3-off", *RIGID_SCENES, *PR_SCENES, *CLOTH_SCENES)
DEFAULT_SCENES = tuple(sorted(name for name in SCENES if name not in OPT_IN_SCENES))
# Inputs per scene, as (path, owner): "helpers" files are read through the P9e scene helpers (tet_contact_scenes),
# wherever that module resolves; "checkout" files are read by modules of the traced checkout. A trace hashes only
# the inputs of the scenes it builds; a missing one fails the trace.
_FIXTURES = "scripts/monolithic_reference/fixtures/"
_QUICK_INPUTS = ((_FIXTURES + "quick_cases_v1.json", "checkout"),)


def _cloth_inputs(case):
    """Recipe and contact method of a cloth case, read by the traced checkout's modules."""
    from scripts.monolithic_reference import cloth_perf_cases  # noqa: PLC0415

    root = Path(cloth_perf_cases.__file__).resolve().parents[2]
    paths = [(cloth_perf_cases.FIXTURES / name).resolve() for name in cloth_perf_cases.fixtures(case)]
    return tuple((str(path.relative_to(root)), "checkout") for path in paths)


SCENE_INPUTS = {
    "quick-sharpa-close": _QUICK_INPUTS,
    "quick-sharpa-lift": _QUICK_INPUTS,
    "quick-franka-grasp": _QUICK_INPUTS,
    "quick-franka-release": _QUICK_INPUTS,
    "tet-cantilever-2": (("scripts/monolithic_reference/tet_recipes.json", "checkout"),),
    "tet-cantilever-4": (("scripts/monolithic_reference/tet_recipes.json", "checkout"),),
    "actor-coupling": (
        (_FIXTURES + "actor_coupling_v1.json", "checkout"),
        (_FIXTURES + "soft_cube_40mm/cube_r1.npz", "checkout"),
    ),
    "single-cube-r2": (
        (_FIXTURES + "tet_contact_single_frozen_v1.json", "helpers"),
        (_FIXTURES + "soft_cube_40mm/cube_r2.npz", "helpers"),
    ),
    "single-ball-r2": (
        (_FIXTURES + "tet_contact_single_frozen_v1.json", "helpers"),
        (_FIXTURES + "soft_ball/ball_r2.npz", "helpers"),
    ),
    "floating-hand-e1a": ((_FIXTURES + FLOATING_RECIPE, "checkout"),),
    "floating-grasp-box": (
        (_FIXTURES + "floating_hand_fixed_grasp_box_v1.json", "checkout"),
        (_FIXTURES + "floating_hand_wrist_box_baseline_v1.json", "checkout"),
    ),
    "floating-fist-self": (
        (_FIXTURES + "floating_hand_fixed_fist_self_v1.json", "checkout"),
        (_FIXTURES + "floating_hand_e3_fist_v1.json", "checkout"),
    ),
    "multi-e1-off": (
        (_FIXTURES + "tet_contact_e1_stack_frozen_v1.json", "helpers"),
        (_FIXTURES + "soft_cube_40mm/cube_r2.npz", "helpers"),
    ),
    "multi-e2-off": (
        (_FIXTURES + "tet_contact_e2_balls_frozen_v1.json", "helpers"),
        (_FIXTURES + "soft_ball/ball_r3.npz", "helpers"),
    ),
    "multi-e3-off": (
        (_FIXTURES + "tet_contact_e3_bin_frozen_v1.json", "helpers"),
        (_FIXTURES + "soft_cube_40mm/cube_r1.npz", "helpers"),
    ),
    **{
        name: ((_FIXTURES + "rigid_drop_scenes_v1.json", "checkout"),)
        for name in RIGID_SCENES
        if name != "rigid-stack-64"
    },
    "rigid-stack-64": (),
    **{name: _cloth_inputs(case) for name, case in CLOTH_SCENES.items()},
    **{
        name: (
            (_FIXTURES + "pr_e2e_cases_frozen_v1.json", "checkout"),
            *((path, "checkout") for path in case["inputs"]),
        )
        for name, case in PR_SCENES.items()
    },
}


# Scene-builder modules (``scripts.monolithic_reference.<name>``) each scene imports, with their module-level
# dependencies; their path and sha256 are recorded, so a builder change between checkouts is visible.
_QUICK_MODULES = ("quick_scenes", "retained_assets", "robot_contact_acceptance", "state_snapshots")
#: Runner and criteria modules of each pr family (``run_pr_e2e.FAMILIES``).
PR_FAMILY_MODULES = {
    "floating-hand": ("run_floating_hand", "floating_hand_criteria", "floating_hand_scenes"),
    "tet-contact": ("run_tet_contact", "tet_contact_criteria", "tet_contact_scenes"),
    "cloth-stack": ("cloth_contact_run", "run_cloth_stack"),
    "cloth-strips": ("cloth_contact_run", "run_cloth_strips", "cloth_oracle"),
    "cloth-swing": ("cloth_contact_run", "run_cloth_swing", "run_cloth_strips", "cloth_oracle"),
    "cloth-clamp": (
        *("cloth_contact_run", "run_cloth_clamp", "run_cloth_hang", "run_cloth_strips", "cloth_oracle"),
        *("cloth_calibration", "cloth_strip_reference"),
    ),
    "cable-contact": ("run_cable_contact", "cable_contact_criteria"),
    "admittance-gripper": ("run_admittance_gripper",),
    "rigid-stack": ("run_rigid_stack", "rigid_stack_scene"),
    "tet-stress": ("run_tet_stress", "tet_stress_criteria", "tet_stress_scenes"),
    "tactile-layer": ("run_tactile_layer", "tactile_layer_criteria", "tactile_layer_scenes"),
}
_CLOTH_RUNNERS = {
    "stack": ("run_cloth_stack", "run_cloth_contact", "cloth_contact_run", "cloth_contact_method", "material_recipes"),
    "driven": ("run_cloth_contact", "cloth_contact_run", "cloth_contact_method", "material_recipes"),
    "hang": ("run_cloth_hang", "cloth_contact_run"),
}
_CLOTH_FAMILY = {
    name: "hang" if case.startswith("hang") else "stack" if case.startswith("stack") else "driven"
    for name, case in CLOTH_SCENES.items()
}
_FLOATING_MODULES = ("floating_hand_scenes", "retained_assets", "floating_hand_criteria")
SCENE_MODULES = {
    "quick-sharpa-close": _QUICK_MODULES,
    "quick-sharpa-lift": _QUICK_MODULES,
    "quick-franka-grasp": _QUICK_MODULES,
    "quick-franka-release": _QUICK_MODULES,
    "tet-cantilever-2": ("tet_benchmarks", "tet_analytic"),
    "tet-cantilever-4": ("tet_benchmarks", "tet_analytic"),
    "actor-coupling": ("run_actor_coupling", "check_recording", "contact_routes"),
    "single-cube-r2": ("tet_contact_scenes",),
    "single-ball-r2": ("tet_contact_scenes",),
    "floating-hand-e1a": _FLOATING_MODULES,
    "floating-grasp-box": _FLOATING_MODULES,
    "floating-fist-self": _FLOATING_MODULES,
    "multi-e1-off": ("tet_contact_scenes",),
    "multi-e2-off": ("tet_contact_scenes",),
    "multi-e3-off": ("tet_contact_scenes",),
    **{name: ("rigid_perf_cases", "rigid_scenes") for name in RIGID_SCENES if name != "rigid-stack-64"},
    "rigid-stack-64": ("rigid_perf_cases", "rigid_stack_scene", "contact_routes"),
    **{name: ("cloth_perf_cases", *_CLOTH_RUNNERS[kind]) for name, kind in _CLOTH_FAMILY.items()},
    **{name: ("run_pr_e2e", *PR_FAMILY_MODULES[case["family"]]) for name, case in PR_SCENES.items()},
}
# Helpers of this tool, hashed for every trace.
TOOL_MODULES = ("run_tet_contact", "cloth_contact_run")


def _built(scenes, devices):
    """Scenes with a CONFIGS device among ``devices``: those ``trace`` builds."""
    return [name for name in scenes if any(device in devices for device, _, _ in CONFIGS[SCENES[name][1]])]


def scene_modules(scenes, devices):
    """{module: {path, sha256}} of the tool helpers and the builder modules of the scenes that will be built; a
    module that cannot be found raises ModuleNotFoundError."""
    names = list(TOOL_MODULES)
    for name in _built(scenes, devices):
        if name not in SCENE_MODULES:
            raise KeyError(f"Scene {name!r} has no SCENE_MODULES entry; list the builder modules it imports")
        names += [m for m in SCENE_MODULES[name] if m not in names]
    modules = {}
    for name in names:
        spec = importlib.util.find_spec(f"scripts.monolithic_reference.{name}")
        if spec is None or spec.origin is None:
            raise ModuleNotFoundError(f"Scene-builder module scripts.monolithic_reference.{name} is not importable")
        path = Path(spec.origin).resolve()
        modules[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return modules


def scene_inputs(scenes, devices):
    """(path, owner) inputs of the scenes that will be built: those with a CONFIGS device among ``devices`` (the
    same predicate ``trace`` uses)."""
    wanted = []
    for name in _built(scenes, devices):
        for entry in SCENE_INPUTS[name]:
            if entry not in wanted:
                wanted.append(entry)
    return wanted


def _git(root, *command):
    try:
        return subprocess.check_output(["git", *command], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def identity(expect_checkout=None, scenes=(), devices=()):
    """Where newton and the scene helpers were imported from, and the content of the tool and of the inputs of
    the scenes to be traced (a missing input raises FileNotFoundError) and of the scene-builder modules they import
    (``scene_modules``). The retained asset root and the sha256 of its tracked manifest
    (``asset/monolithic/files.sha256``) are recorded too."""
    if not scenes or not devices:
        raise ValueError(f"identity needs the traced scenes and devices, got scenes={scenes!r}, devices={devices!r}")
    checkout = Path(newton.__file__).resolve().parents[1]
    if expect_checkout is not None and checkout != Path(expect_checkout).resolve():
        raise RuntimeError(f"newton imports from {checkout}, not from the expected checkout {expect_checkout}")
    from scripts.monolithic_reference import tet_contact_scenes  # noqa: PLC0415

    roots = {"checkout": checkout, "helpers": Path(tet_contact_scenes.__file__).resolve().parents[2]}
    inputs = {}
    for name, owner in scene_inputs(scenes, devices):
        path = roots[owner] / name
        if not path.is_file():
            raise FileNotFoundError(f"Trace input {name} is missing at {path}")
        inputs[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    from scripts.monolithic_reference.retained_assets import ASSET_ROOT  # noqa: PLC0415

    manifest = ASSET_ROOT / "files.sha256"
    assets = {
        "asset_root": str(ASSET_ROOT),
        "data_resolved": str((ASSET_ROOT / "data").resolve()),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None,
    }
    return {
        "assets": assets,
        "newton_file": newton.__file__,
        "checkout": str(checkout),
        "checkout_head": _git(checkout, "rev-parse", "HEAD"),
        "checkout_newton_status": _git(checkout, "status", "--porcelain", "--", "newton"),
        "tool": str(TOOL),
        "tool_sha256": hashlib.sha256(TOOL.read_bytes()).hexdigest(),
        "tool_head": _git(TOOL.parents[2], "rev-parse", "HEAD"),
        "warp": wp.__version__,
        "numpy": np.__version__,
        "input_sha256": inputs,
        "scene_modules": scene_modules(scenes, devices),
    }


def config_steps(name, device, steps=None, scene_steps=None):
    """Traced steps of one configuration: --scene-steps, else --steps, else the scene default."""
    if scene_steps and name in scene_steps:
        return int(scene_steps[name])
    return int(steps) if steps is not None else default_steps(name, device)


def trace(scenes, steps, devices, *, perturb=None, scene_steps=None):
    """Trace each requested configuration; ``perturb`` is (configuration key, step, field) or None.

    A configuration on a requested device whose construction raises is recorded as ERROR, never NOT_RUN;
    NOT_RUN only marks devices that were not requested. A perturbation must name a configuration that is
    traced here and a step within that configuration's steps (otherwise this raises ValueError before
    tracing). ``steps`` None uses each scene's default (``default_steps``); ``scene_steps`` overrides it per
    scene. Whether the perturbation was applied is recorded in ``report["perturb"]``; if its configuration
    failed to build or has no particle arrays, that entry keeps the reason and ``main`` still writes the
    report and exits non-zero.
    """
    if perturb is not None:
        traced = {
            f"{name}/{device}/{precision}": config_steps(name, device, steps, scene_steps)
            for name in scenes
            for device, precision, _ in CONFIGS[SCENES[name][1]]
            if device in devices and SCENES[name][1] != "pr-cases"
        }
        if perturb[0] not in traced or not 1 <= perturb[1] <= traced[perturb[0]]:
            raise ValueError(
                f"--perturb {perturb[0]}:{perturb[1]} names no traced configuration and step "
                f"(configurations and steps {dict(sorted(traced.items()))})"
            )
    applied, perturb_error = False, None
    report = {"steps": steps, "scene_steps": dict(scene_steps or {}), "scenes": {}}
    for name in scenes:
        factory, kind = SCENES[name]
        configs = CONFIGS[kind]
        if kind in CPU_NOT_APPLICABLE:
            for precision in ("fp64", "fp32"):
                report["scenes"][f"{name}/cpu/{precision}"] = {
                    "status": "NOT_APPLICABLE",
                    "reason": CPU_NOT_APPLICABLE[kind],
                }
        for device, precision, graph in configs:
            key = f"{name}/{device}/{precision}"
            if device not in devices:
                report["scenes"][key] = {"status": "NOT_RUN", "reason": f"device {device} not requested"}
                continue
            if kind == "pr-cases":
                try:
                    report["scenes"][key] = trace_pr_case(PR_SCENES[name]["id"], device, precision)
                except Exception as failure:
                    report["scenes"][key] = {"status": "ERROR", "error": f"{type(failure).__name__}: {failure}"}
                continue
            try:
                built = factory(device, precision, graph and device.startswith("cuda"))
            except Exception as failure:
                report["scenes"][key] = {"status": "ERROR", "error": f"{type(failure).__name__}: {failure}"}
                continue
            solver, state, advance = built[:3]
            probe = built[3] if len(built) > 3 else None
            window_start = built[4] if len(built) > 4 else None
            requirements = REQUIRED_ACTIVITY.get(name, ())
            if requirements and isinstance(requirements[0], str):
                requirements = (requirements,)
            fields = [field for field, _ in requirements]
            if name not in CLOTH_SCENES:
                fields += [f for f in ("object_active_pairs", "self_active_pairs") if f not in fields]
            activity = {field: [] for field in fields}
            records, perturbed = [], None
            count = config_steps(name, device, steps, scene_steps)
            for step in range(1, count + 1):
                generation = _step_generation(solver)
                try:
                    advance()
                    error = None
                except Exception as failure:  # Keep the hash of the failing step too.
                    error = f"{type(failure).__name__}: {failure}"
                if perturb is not None and perturb[:2] == (key, step):
                    try:
                        perturbed = flip_lowest_bit(state, perturb[2])
                        applied = True
                    except ValueError as failure:
                        perturb_error = f"{key}: {failure}"
                record = step_record(solver, state)
                record["error"] = error
                records.append(record)
                # A step counts only if it ran (no exception), published a new generation and was not rolled back;
                # otherwise last_stats may still describe the previous step.
                moved = generation is not None and _step_generation(solver) != generation
                if probe is not None:
                    counted = error is None and moved and not solver.last_stats.rolled_back
                    sample = probe(solver.last_stats) if counted else dict.fromkeys(activity, 0)
                    for field, value in sample.items():
                        activity.setdefault(field, []).append(value)
                if name in ROLLBACK_ENDS and error is None and solver.last_stats.rolled_back:
                    rolled_back = step
                    break
            else:
                rolled_back = None
            entry = {
                "status": "TRACED",
                "steps": count,
                "graph_requested": bool(graph and device.startswith("cuda")),
                # Cumulative CUDA graph captures and replays reported by the solver's Stats after the last step.
                **_graph_totals(solver.last_stats.variational),
                "state_arrays": state_array_names(state),
                "records": records,
            }
            if rolled_back is not None:
                # A rigid or cloth trace ends at its first rolled-back step: later steps would retry the same state.
                entry["stopped_at_rollback"] = rolled_back
            if window_start is not None:
                entry["window_start"] = window_start
            if probe is not None:
                entry["activity"] = {
                    field: {"steps_active": sum(v > 0 for v in values), "steps": count, "max": max(values, default=0)}
                    for field, values in activity.items()
                }
            missing = []
            for field, rule in requirements:
                active = 0 if probe is None else entry["activity"][field]["steps_active"]
                if active == 0 or (rule == "every" and active < count):
                    missing.append(
                        f"{field} > 0 on {active} of {count} steps; the window rule needs it on "
                        f"{'every step' if rule == 'every' else 'at least one step'}, so the window does not test "
                        + ("that contact" if field.endswith(("pairs", "contacts")) else "it")
                    )
            if missing:
                entry["status"] = "INACTIVE"
                entry["error"] = "; ".join(missing)
            if perturbed is not None:
                entry["perturbed"] = {
                    "step": perturb[1],
                    "field": perturb[2],
                    "arrays": perturbed[0],
                    "flat_index": perturbed[1],
                }
            report["scenes"][key] = entry
    if perturb is not None:
        target = report["scenes"].get(perturb[0], {})
        report["perturb"] = {
            "key": perturb[0],
            "step": perturb[1],
            "field": perturb[2],
            "applied": applied,
            "error": None
            if applied
            else perturb_error or target.get("error") or f"configuration status {target.get('status')}",
        }
    return report


def _step_generation(solver):
    """The solver's published step generation, or None when the solver does not expose one."""
    return getattr(solver, "_step_generation", None)


ACKNOWLEDGED_STATS = {
    "preconditioner_kind": "names the particle preconditioner method; the actor_block label before the option",
    "factor_setup_count": "counts the factor attempts of a step; always 0 before the preconditioner option",
    "factor_failure_count": "counts the failed factor attempts of a step; always 0 before the preconditioner option",
}
"""The Stats fields a comparison may list instead of comparing (``--allow-stats-diff``), with the change each
stands for: reports whose meaning changed, not numerics."""


def compare(a, b, allowed_stats=()):
    """Per configuration: IDENTICAL, DIFFERENT (first step and fields), ERRORS, ERROR, INACTIVE, MISSING, NOT_RUN or
    NOT_APPLICABLE. NOT_RUN (device not requested on both sides) and NOT_APPLICABLE are the only non-traced
    verdicts that ``main`` accepts.

    ``allowed_stats`` names Stats fields whose acknowledged change (a renamed report, a counter that was never
    filled) is listed under ``stats_allowed_to_differ`` with the steps it differs on and its distinct value pairs,
    and not compared; every other record field still is. Only the fields of ``ACKNOWLEDGED_STATS`` may be listed.

    ``stopped_at_rollback`` names the step at which a trace ended early: the verdict covers no step after it.
    """
    allowed_stats = set(allowed_stats)
    if allowed_stats - set(ACKNOWLEDGED_STATS):
        raise ValueError(
            f"Stats fields {sorted(allowed_stats - set(ACKNOWLEDGED_STATS))} are not acknowledged changes; "
            f"--allow-stats-diff takes {sorted(ACKNOWLEDGED_STATS)}"
        )
    result = {}
    for key in sorted(set(a["scenes"]) | set(b["scenes"])):
        x, y = a["scenes"].get(key), b["scenes"].get(key)
        if (
            x is not None
            and y is not None
            and x["status"] == y["status"]
            and x["status"] in ("NOT_APPLICABLE", "NOT_RUN")
        ):
            result[key] = {
                "verdict": x["status"],
                "a": x.get("reason") or x.get("error"),
                "b": y.get("reason") or y.get("error"),
            }
            continue
        failed = [e["status"] for e in (x, y) if e is not None and e["status"] in ("ERROR", "INACTIVE")]
        if failed:
            result[key] = {
                "verdict": "ERROR" if "ERROR" in failed else "INACTIVE",
                "a": x and (x.get("error") or x["status"]),
                "b": y and (y.get("error") or y["status"]),
            }
            continue
        if x is None or y is None or x["status"] != "TRACED" or y["status"] != "TRACED":
            result[key] = {"verdict": "MISSING", "a": x and x["status"], "b": y and y["status"]}
            continue
        if len(x["records"]) != len(y["records"]):
            result[key] = {"verdict": "DIFFERENT", "reason": "step counts differ"}
            continue
        if not x["records"]:
            result[key] = {"verdict": "MISSING", "reason": "no traced steps"}
            continue
        errors = sum(1 for r in x["records"] + y["records"] if r.get("error"))
        # A scene that fails in a checkout proves nothing about bit identity, even if both fail alike.
        verdict = {"verdict": "ERRORS" if errors else "IDENTICAL", "steps": len(x["records"]), "error_records": errors}
        fields_a, fields_b = set(x["records"][0]["stats"]), set(y["records"][0]["stats"])
        if fields_a != fields_b:
            # A Stats field added or removed between checkouts is not a numeric difference.
            verdict["stats_fields"] = {"only_a": sorted(fields_a - fields_b), "only_b": sorted(fields_b - fields_a)}
        shared = (fields_a & fields_b) - allowed_stats
        listed_stats = {}
        for name in sorted((fields_a & fields_b) & allowed_stats):
            pairs = [(ra["stats"][name], rb["stats"][name]) for ra, rb in zip(x["records"], y["records"], strict=True)]
            listed_stats[name] = {
                "steps_differ": sum(1 for u, v in pairs if u != v),
                "pairs": [list(pair) for pair in sorted(set(pairs))],
            }
        if listed_stats:
            verdict["stats_allowed_to_differ"] = listed_stats
        for i, (ra, rb) in enumerate(zip(x["records"], y["records"], strict=True)):
            p = dict(ra, stats={k: v for k, v in ra["stats"].items() if k in shared})
            q = dict(rb, stats={k: v for k, v in rb["stats"].items() if k in shared})
            fields = [f for f in ("state", "forces", "stats", "pairs", "pool", "error") if p.get(f) != q.get(f)]
            if fields:
                stats = sorted(k for k in shared if p["stats"][k] != q["stats"][k]) if "stats" in fields else []
                verdict = {"verdict": "DIFFERENT", "first_step": i + 1, "fields": fields, "stats_fields": stats}
                if listed_stats:
                    verdict["stats_allowed_to_differ"] = listed_stats
                break
        if x.get("stopped_at_rollback") or y.get("stopped_at_rollback"):
            verdict["stopped_at_rollback"] = {"a": x.get("stopped_at_rollback"), "b": y.get("stopped_at_rollback")}
        listed = candidate_listing(x["records"]), candidate_listing(y["records"])
        if any(listed):
            # Listed, never compared: S-008 changes the candidate counts on purpose.
            verdict["candidates"] = {"a": listed[0], "b": listed[1]}
        if "window_start" in x or "window_start" in y:
            # A replayed window: its start is compared apart from the window records.
            same_start = x.get("window_start") is not None and x.get("window_start") == y.get("window_start")
            verdict["window_start"] = "IDENTICAL" if same_start else "DIFFERENT"
            if not same_start and verdict["verdict"] == "IDENTICAL":
                verdict["verdict"] = "DIFFERENT"
                verdict["reason"] = "the replayed window start differs"
        result[key] = verdict
    return result


def candidate_listing(records):
    """Mean and largest spatial candidate count and the last refresh count of a configuration, or None."""
    counts = [r["diagnostics"]["candidates"] for r in records if "candidates" in (r.get("diagnostics") or {})]
    if not counts:
        return None
    refreshes = [r["diagnostics"].get("refreshes") for r in records if "refreshes" in (r.get("diagnostics") or {})]
    return {"mean": float(np.mean(counts)), "max": max(counts), "refreshes": refreshes[-1] if refreshes else None}


def inputs_differ(a, b):
    """Inputs whose content differs between the two traces (paths may differ, bytes must not)."""
    x, y = a["identity"]["input_sha256"], b["identity"]["input_sha256"]

    def digest_of(inputs, key):
        return (inputs.get(key) or {}).get("sha256")

    # An input hashed on one side only, or not hashed (None) on either side, counts as a difference.
    return sorted(
        k
        for k in set(x) | set(y)
        if digest_of(x, k) is None or digest_of(y, k) is None or digest_of(x, k) != digest_of(y, k)
    )


def modules_differ(a, b):
    """Scene-builder modules whose bytes differ between the two traces, or that one trace did not hash."""
    x, y = a["identity"].get("scene_modules") or {}, b["identity"].get("scene_modules") or {}
    return sorted(
        k
        for k in set(x) | set(y)
        if (x.get(k) or {}).get("sha256") is None or x[k]["sha256"] != (y.get(k) or {}).get("sha256")
    )


# Identity fields that must not change while a trace runs: the traced checkout's HEAD and newton/ status, the
# tool (content and its checkout's HEAD), the inputs, the scene-builder modules and the retained assets (root,
# resolved data link and manifest sha256). ``trace`` recomputes them at the end and fails on any change, so a
# commit made in the traced worktree during a trace (clean before and after) is caught by the HEAD, and a
# replaced asset manifest or data link by ``assets``.
STABLE_IDENTITY = (
    "checkout_head",
    "checkout_newton_status",
    "tool_sha256",
    "tool_head",
    "input_sha256",
    "scene_modules",
    "assets",
)


def identity_drift(initial, scenes, devices):
    """Fields of ``STABLE_IDENTITY`` whose value at the end of a trace differs from ``initial``: {field: (before,
    after)}. An identity that can no longer be computed (a deleted input, a builder module that is no longer
    importable, a scene without its module list) is a drift of ``identity``, so the report is still written."""
    try:
        now = identity(None, scenes, devices)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as failure:
        return {"identity": (None, f"{type(failure).__name__}: {failure}")}
    if now["checkout"] != initial.get("checkout"):
        return {"checkout": (initial.get("checkout"), now["checkout"])}
    return {name: (initial.get(name), now[name]) for name in STABLE_IDENTITY if initial.get(name) != now[name]}


def tool_sha256():
    """sha256 of this tool's file as it runs now."""
    return hashlib.sha256(TOOL.read_bytes()).hexdigest()


def newton_clean(report):
    """The traced checkout's newton/ tree was clean (git status empty; unknown or missing counts as dirty)."""
    return report["identity"].get("checkout_newton_status") == ""


def assets_equal(a, b):
    """Both traces used retained assets with the same tracked manifest (a missing manifest never matches)."""
    x = (a["identity"].get("assets") or {}).get("manifest_sha256")
    y = (b["identity"].get("assets") or {}).get("manifest_sha256")
    return x is not None and x == y


def _perturbation(text):
    # The key may contain ':' (cuda:0); the step follows the last ':'.
    key, _, step = text.rpartition(":")
    if not key or not step.isdigit() or int(step) < 1:
        raise argparse.ArgumentTypeError("--perturb takes scene/device/precision:STEP with STEP >= 1")
    return key, int(step)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--scenes", nargs="+", choices=sorted(SCENES), default=list(DEFAULT_SCENES))
    t.add_argument("--steps", type=int, help="steps of every configuration (default: per scene, see default_steps)")
    t.add_argument("--scene-steps", nargs="+", default=[], metavar="SCENE=N", help="per-scene step overrides")
    t.add_argument("--devices", nargs="+", default=["cpu", "cuda:0"])
    t.add_argument("--expect-checkout", type=Path)
    t.add_argument("--perturb", type=_perturbation)
    t.add_argument("--perturb-field", choices=PERTURB_FIELDS, default="velocity")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--output", type=Path)
    c.add_argument(
        "--allow-module-diff",
        nargs="+",
        default=[],
        metavar="MODULE",
        help="scene-builder modules whose acknowledged difference does not fail the comparison",
    )
    c.add_argument(
        "--allow-stats-diff",
        nargs="+",
        default=[],
        choices=sorted(ACKNOWLEDGED_STATS),
        metavar="FIELD",
        help=f"Stats fields whose acknowledged change is listed per configuration and not compared: "
        f"{', '.join(sorted(ACKNOWLEDGED_STATS))}",
    )
    args = parser.parse_args(argv)
    if args.command == "trace":
        if args.steps is not None and args.steps < 1:
            raise SystemExit("--steps must be positive")
        scene_steps = {}
        for item in args.scene_steps:
            name, _, value = item.partition("=")
            if name not in SCENES or not value.isdigit() or int(value) < 1:
                raise SystemExit(f"--scene-steps takes SCENE=N with a known scene and N >= 1, got {item!r}")
            scene_steps[name] = int(value)
        report = {"identity": identity(args.expect_checkout, args.scenes, args.devices)}
        perturb = None if args.perturb is None else (*args.perturb, args.perturb_field)
        report.update(trace(args.scenes, args.steps, args.devices, perturb=perturb, scene_steps=scene_steps))
        # The checkout, the tool and the scene builders must be the ones hashed at the start.
        report["identity_drift"] = identity_drift(report["identity"], args.scenes, args.devices)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report) + "\n")
        print(json.dumps({k: v["status"] for k, v in report["scenes"].items()}, indent=1))
        if report["identity_drift"]:
            print(f"identity changed during the trace: {sorted(report['identity_drift'])}", file=sys.stderr)
            return 1
        if perturb is not None and not report["perturb"]["applied"]:
            print(f"--perturb was not applied: {report['perturb']['error']}", file=sys.stderr)
            return 1
        # A requested configuration that could not be traced (ERROR), or a window without its required activity
        # (INACTIVE), fails the trace command.
        return 1 if any(v["status"] in ("ERROR", "INACTIVE") for v in report["scenes"].values()) else 0
    a, b = json.loads(args.a.read_text()), json.loads(args.b.read_text())
    result = {
        "a": {"file": str(args.a), **{k: a["identity"][k] for k in ("checkout", "checkout_head", "newton_file")}},
        "b": {"file": str(args.b), **{k: b["identity"][k] for k in ("checkout", "checkout_head", "newton_file")}},
        "tool_sha256_equal": a["identity"]["tool_sha256"] == b["identity"]["tool_sha256"],
        # Both traces were made by the tool that compares them (a report of an older tool may lack checks).
        "tool_sha256_matches_compare": {
            "a": a["identity"].get("tool_sha256") == tool_sha256(),
            "b": b["identity"].get("tool_sha256") == tool_sha256(),
        },
        # A trace of a dirty (or unknown) newton/ tree, or one whose identity drifted while tracing (or that did
        # not record the end-of-trace check at all), proves nothing.
        "newton_clean": {"a": newton_clean(a), "b": newton_clean(b)},
        "identity_drift": {"a": a.get("identity_drift"), "b": b.get("identity_drift")},
        "assets_equal": assets_equal(a, b),
        "inputs_differ": inputs_differ(a, b),
        "modules_differ": modules_differ(a, b),
        "modules_allowed_to_differ": sorted(args.allow_module_diff),
        "stats_allowed_to_differ": {name: ACKNOWLEDGED_STATS[name] for name in sorted(args.allow_stats_diff)},
        "scenes": compare(a, b, args.allow_stats_diff),
    }
    verdicts = {v["verdict"] for v in result["scenes"].values()}
    # Any requested configuration that was not traced on either side (ERROR, MISSING) fails the comparison.
    identical = verdicts <= {"IDENTICAL", "NOT_APPLICABLE", "NOT_RUN"} and "IDENTICAL" in verdicts
    result["unacknowledged_module_diffs"] = sorted(set(result["modules_differ"]) - set(args.allow_module_diff))
    result["passed"] = bool(
        identical
        and result["tool_sha256_equal"]
        and result["assets_equal"]
        and not result["inputs_differ"]
        and not result["unacknowledged_module_diffs"]
        and all(result["tool_sha256_matches_compare"].values())
        and all(result["newton_clean"].values())
        and all(drift == {} for drift in result["identity_drift"].values())
    )
    text = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
