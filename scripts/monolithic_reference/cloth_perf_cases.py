# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The cloth cases of stage P13: one definition for its bitwise traces and its timing.

The stack, pair and self-fold cases are the frozen point-cloud recipes of the ``cloth-point-cloud`` feature; the
hanging sheets are ``run_cloth_hang`` at 40 and 64 cells per side. ``stack-small`` is a trace-only reduction of the
sphere recipe (three layers of 6 x 6 cells released just above the sphere) that is small enough for the CPU. Every
case runs from t = 0.
"""

import json
from dataclasses import dataclass
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures")
STACK_METHOD = "cloth_stack_point_cloud_v1.json"
#: Stack cases: recipe, all with ``STACK_METHOD``.
STACKS = {
    "stack-sphere": "cloth_stack_sphere_v1.json",
    "stack-table": "cloth_stack_table_v1.json",
    "stack-sphere-mesh": "cloth_stack_sphere_mesh_v1.json",
}
SMALL = "stack-small"
#: Driven cases: ``run_cloth_contact`` kind and method file (relative to the fixtures).
DRIVEN = {
    "pair": ("pair", "../cloth_contact_point_cloud_v1.json"),
    "self-fold": ("self-fold", "cloth_contact_self_fold_point_cloud_v1.json"),
}
DRIVEN_RECIPE = "cloth_contact_v1.json"
#: Hanging cases: cells per side.
HANGS = {"hang-40": 40, "hang-64": 64}
HANG_RECIPE = "cloth_hang_v1.json"
CASES = (*STACKS, SMALL, *DRIVEN, *HANGS)
#: Cases ``perf_sample`` can time: they start again from t = 0 on the same solver.
TIMED = ("stack-sphere", *HANGS)
SMALL_STEPS = 40


@dataclass
class ClothRun:
    """A built case: its scene and full length; ``reset`` starts a new state at t = 0 on the same solver."""

    scene: object
    steps: int

    @property
    def solver(self):
        return self.scene.solver

    @property
    def state(self):
        return self.scene.state

    def reset(self):
        self.scene.state = self.scene.solver.create_state(dt=self.scene.dt)
        self.scene.steps = 0
        return self.scene.state

    def step(self):
        """One solver step, without the runner's force readback; the caller judges ``solver.last_stats``."""
        scene = self.scene
        scene.solver.step(scene.state, scene.state, scene.control, dt=scene.dt)


@dataclass
class DrivenRun(ClothRun):
    """A case whose external forces follow a recorded program: only the runner's own step advances it."""

    def reset(self):
        raise ValueError("a driven cloth case starts from its own initial shape; build it again instead")

    def step(self):
        self.scene.step()


def _unknown(case):
    return ValueError(f"Unknown cloth case {case!r}; use one of {list(CASES)}")


def _load(name):
    return json.loads((FIXTURES / name).read_text())


def fixtures(case):
    """Fixture files of a case, relative to the fixture directory: the recipe, then the contact method if any."""
    if case in STACKS:
        return (STACKS[case], STACK_METHOD)
    if case == SMALL:
        return (STACKS["stack-sphere"], STACK_METHOD)
    if case in DRIVEN:
        return (DRIVEN_RECIPE, DRIVEN[case][1])
    if case in HANGS:
        return (HANG_RECIPE,)
    raise _unknown(case)


def needs_cuda(case):
    """Whether the case builds a texture SDF mesh, which needs CUDA."""
    if case not in CASES:
        raise _unknown(case)
    return case in STACKS and "mesh" in _load(STACKS[case]).get("sphere", {})


def recipe_of(case):
    """The recipe a case runs; ``stack-small`` reduces the sphere recipe."""
    recipe = _load(fixtures(case)[0])
    if case == SMALL:
        recipe["cloth"].update(
            layers=3, cells_per_side=6, layer_gap_m=0.0123, sphere_clearance_m=0.002, rotation_z_deg=[0, 5, 10]
        )
        recipe["duration_s"] = SMALL_STEPS * recipe["dt_s"]
    return recipe


def default_steps(case):
    """Full length of a case in steps."""
    recipe = recipe_of(case)
    if case in DRIVEN:
        return round(recipe[DRIVEN[case][0]]["times_s"][-1] / recipe["dt_s"])
    return round(recipe["duration_s"] / recipe["dt_s"])


def build(case, device, precision, graph):
    """Build the case on ``device`` in ``precision`` ("fp32" or "fp64"), with CUDA graphs when ``graph``."""
    recipe = recipe_of(case)
    options = {"device": device, "precision": precision, "use_cuda_graph": bool(graph)}
    if case in HANGS:
        from scripts.monolithic_reference.run_cloth_hang import ClothHangScene  # noqa: PLC0415

        return ClothRun(ClothHangScene(recipe, cells=HANGS[case], **options), default_steps(case))
    options.update(method="point-cloud", method_config=_load(fixtures(case)[1]))
    if case in DRIVEN:
        from scripts.monolithic_reference.run_cloth_contact import ClothContactScene  # noqa: PLC0415

        return DrivenRun(ClothContactScene(DRIVEN[case][0], recipe, **options), default_steps(case))
    from scripts.monolithic_reference.run_cloth_stack import ClothStackScene  # noqa: PLC0415

    return ClothRun(ClothStackScene(recipe, **options), default_steps(case))


def activity(run):
    """What the last published step exercised, for the trace's activity rules: active cloth and shape contacts, and
    whether the step stopped, retried its linear direction or rejected a trial."""
    solver = run.solver
    stats = solver.last_stats
    contacts = {"cloth_contacts": 0, "shape_contacts": 0}
    pool = (stats.variational or {}).get("contact_pool")
    if pool is not None:
        contacts["shape_contacts"] = int(pool["admitted"])
        detail = solver.get_cloth_contact_diagnostics(run.state)
        if detail["enabled"]:
            contacts["cloth_contacts"] = int(detail["inter"]["active"] + detail["self"]["active"])
    return {
        **contacts,
        "stopped_steps": int(not stats.converged),
        "retries": int(stats.regularization_retries),
        "rejected_trials": max(0, int(stats.line_search_iterations) - int(stats.nonlinear_iterations)),
    }
