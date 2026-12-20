# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The rigid contact-cost cases of spike S-008: one definition for its cost breakdown, bitwise traces and timing.

Four drop cases come from ``fixtures/rigid_drop_scenes_v1.json`` (``rigid_scenes``) with the trunk's default
``guard`` alignment policy: ``box-drop`` (one analytic box, 12 surface triangles), ``box-drop-refine10`` (the same
box as a texture SDF mesh split to edges of at most 10 mm), ``ball-ramp`` and ``mixed-drop`` (capsule, prism and L
bracket). ``stack-64`` is the 64-box stack of the 2026-12-18 baseline: 4 x 4 columns of four boxes at a 60 mm pitch
around the origin, spatial candidates with a query capacity of 65536 (``rigid_stack_scene``). Every case runs from
t = 0 with zero control. Cases with a prism, mesh or refined box need CUDA.
"""

from dataclasses import dataclass

#: Drop cases: fixture scene and refinement of dynamic boxes, prisms and meshes [m].
DROPS = {
    "box-drop": ("box-drop", 0.0),
    "box-drop-refine10": ("box-drop", 0.01),
    "ball-ramp": ("ball-ramp", 0.0),
    "mixed-drop": ("mixed-drop", 0.0),
}
STACK = "stack-64"
CASES = (*DROPS, STACK)
POLICY = "guard"
STACK_PITCH = 0.06
STACK_GRID = 4
STACK_LAYERS = 4
STACK_QUERY_CAPACITY = 65536


@dataclass
class RigidRun:
    """A built case: its solver and control, step size and full length; ``reset`` starts a new state at t = 0."""

    solver: object
    control: object
    dt: float
    steps: int
    state: object = None

    def reset(self):
        self.state = self.solver.create_state(dt=self.dt)
        return self.state

    def step(self):
        self.solver.step(self.state, self.state, self.control, dt=self.dt)


def _unknown(case):
    return ValueError(f"Unknown rigid case {case!r}; use one of {list(CASES)}")


def needs_cuda(case):
    """Whether the case builds a texture SDF mesh (prism, mesh or refined box), which needs CUDA."""
    if case == STACK:
        return False
    if case not in DROPS:
        raise _unknown(case)
    from scripts.monolithic_reference import rigid_scenes  # noqa: PLC0415

    scene, refine = DROPS[case]
    bodies = rigid_scenes.load()["scenes"][scene]["bodies"]
    return any(
        b["shape"]["kind"] in ("prism", "mesh") or (refine > 0 and not b["static"] and b["shape"]["kind"] == "box")
        for b in bodies
    )


def default_steps(case):
    """Full length of a case: the fixture duration over dt for a drop, ``rigid_stack_scene.STEPS`` for the stack."""
    if case == STACK:
        from scripts.monolithic_reference.rigid_stack_scene import STEPS  # noqa: PLC0415

        return STEPS
    if case not in DROPS:
        raise _unknown(case)
    from scripts.monolithic_reference import rigid_scenes  # noqa: PLC0415

    spec = rigid_scenes.load()["scenes"][DROPS[case][0]]
    return round(spec["duration"] / spec["dt"])


def build(case, device, precision, graph):
    """Build the case on ``device`` in ``precision`` ("fp32" or "fp64"), with CUDA graphs when ``graph``; the state
    is created at t = 0."""
    if case == STACK:
        from scripts.monolithic_reference.rigid_stack_scene import DT, stack_scene, stack_solver  # noqa: PLC0415

        offset = 0.5 * (STACK_GRID - 1)
        columns = tuple(
            (STACK_PITCH * (i - offset), STACK_PITCH * (j - offset))
            for i in range(STACK_GRID)
            for j in range(STACK_GRID)
        )
        model = stack_scene(device, columns=columns, layers=STACK_LAYERS)
        solver = stack_solver(
            model, spatial=True, graph=graph, query_capacity=STACK_QUERY_CAPACITY, precision=precision
        )
        run = RigidRun(solver, model.control(), DT, default_steps(case))
    elif case in DROPS:
        from scripts.monolithic_reference import rigid_scenes  # noqa: PLC0415

        scene, refine = DROPS[case]
        fixture = rigid_scenes.load()
        config = rigid_scenes.setup(scene, POLICY, precision, str(device), refine, fixture)
        config["use_cuda_graph"] = bool(graph)
        _, solver = rigid_scenes.build(config, fixture)
        run = RigidRun(solver, solver.create_control(), config["spec"]["dt"], default_steps(case))
    else:
        raise _unknown(case)
    run.reset()
    return run
