# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Multi-tet contact scenes (P9e E1-E3 and single-body baselines) in SI units.

A recipe places several frozen 40 mm volume assets in one Model, each through its own
``add_soft_mesh`` call, together with a ground plane (E1, E3, single), two driven plates
(E2) or a static bin (E3). The Model is built independently of the solver: before P9e
PR1 the trunk solver rejects a Model with more than one tet body
(``TetBoundaryError("disconnected_tets")``), but the scene, the offline criteria and the
geometric survey still need the Model.

E2 plates: Monolithic accepts kinematic bodies only without movable ancestors, so a moving
plate cannot be kinematic. Each plate is instead a dynamic box link on its own fixed-base
prismatic joint along the recipe axis, driven by implicit joint PD toward a smooth
position/velocity target (``JointTerms(implicit_pd=True)``, ``POSITION_VELOCITY``), as in
``actor_coupling_v1.json``. The plates are therefore stiff servo-driven bodies, not
exactly kinematic; the recipe records the PD gains, effort and velocity limits.

A body may carry an optional ``yaw_deg``: the asset is turned by that angle about the vertical
axis through its placement point (the diagnostic recipe ``tet_contact_e1_stack_yaw_v1.json``,
P9e PR3s, not frozen). The frozen recipes have none.
"""

import inspect
import itertools
import json
import math
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton
from newton.examples.softbody.monolithic_soft_ball import DENSITY, load_ball
from newton.examples.softbody.monolithic_soft_cube import load_cube

FIXTURES = Path(__file__).with_name("fixtures")
ASSETS = {
    "cube_r1": ("soft_cube_40mm/cube_r1.npz", "cube"),
    "cube_r2": ("soft_cube_40mm/cube_r2.npz", "cube"),
    "cube_r3": ("soft_cube_40mm/cube_r3.npz", "cube"),
    "ball_r1": ("soft_ball/ball_r1.npz", "ball"),
    "ball_r2": ("soft_ball/ball_r2.npz", "ball"),
    "ball_r3": ("soft_ball/ball_r3.npz", "ball"),
}
SCENES = ("E1", "E2", "E3", "single-cube", "single-ball")
KIND_OF_SCENE = {"E1": "stack", "E2": "plates", "E3": "bin", "single-cube": "single", "single-ball": "single"}
COMMON_FIELDS = (
    "schema_version",
    "units",
    "status",
    "scene",
    "kind",
    "description",
    "dt_s",
    "gravity_m_s2",
    "particle_radius_m",
    "shape_margin_m",
    "min_initial_gap_m",
    "ground",
    "solver",
    "phases",
)
SOLVER_FIELDS = (
    "contact_stiffness",
    "friction_coefficient",
    "friction_velocity_scale",
    "normal_smoothing",
    "material_model",
    "mass_mode",
    "min_det_f_guard",
    "newton_max_iterations",
    "line_search_max_iterations",
    "linear_max_iterations",
    "publish_policy",
)
PHASE_FIELDS = ("name", "steps", "driven")
BODY_FIELDS = ("asset", "position_m")
BODY_OPTIONAL = ("yaw_deg",)
KIND_FIELDS = {
    "stack": {"bodies": None, "roles": ("bottom", "supported", "hold_phase")},
    "plates": {
        "bodies": None,
        "plates": ("axis", "centers_m", "half_extents_m", "mass_kg", "pd", "inward_end_m"),
    },
    "bin": {
        "bodies": None,
        "bin": ("inner_half_extents_m", "wall_thickness_m", "wall_height_m"),
        "dcd_max_relative_approach_m": None,
    },
    "single": {"objects": None, "default_object": None},
}
PD_FIELDS = ("ke", "kd", "effort_limit", "velocity_limit")


def _require_fields(block, required, where, optional=()):
    """Reject a missing or an unknown field, naming it."""
    if not isinstance(block, dict):
        raise ValueError(f"Recipe field {where or 'recipe'} must be an object")
    prefix = f"{where}." if where else ""
    for name in required:
        if name not in block:
            raise ValueError(f"Recipe lacks field {prefix}{name}")
    extra = sorted(set(block) - set(required) - set(optional))
    if extra:
        raise ValueError(f"Recipe has unknown field {prefix}{extra[0]}")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"Recipe field {name} must be a finite positive number")
    return float(value)


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
        raise ValueError(f"Recipe field {name} must be a finite nonnegative number")
    return float(value)


def _integer(value, name, *, minimum=1):
    """Step counts are JSON integers; 1000.0, '1000' and True are rejected."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Recipe field {name} must be an integer >= {minimum}")
    return value


def _vector(value, name, size=3):
    array = np.asarray(value, dtype=float) if isinstance(value, (list, tuple)) else None
    if array is None or array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Recipe field {name} must be {size} finite numbers")
    return array


def _body(spec, where):
    _require_fields(spec, BODY_FIELDS, where, BODY_OPTIONAL)
    if spec["asset"] not in ASSETS:
        raise ValueError(f"Recipe field {where}.asset must be one of {sorted(ASSETS)}")
    _vector(spec["position_m"], f"{where}.position_m")
    if "yaw_deg" in spec:
        value = spec["yaw_deg"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"Recipe field {where}.yaw_deg must be a finite number")


def validate_recipe(recipe):
    """Check every field of a recipe; the error names the first missing, unknown or invalid field."""
    if not isinstance(recipe, dict):
        raise ValueError("Recipe must be a JSON object")
    for name in COMMON_FIELDS:
        if name not in recipe:
            raise ValueError(f"Recipe lacks field {name}")
    kind = recipe["kind"]
    if kind not in KIND_FIELDS:
        raise ValueError(f"Recipe field kind must be one of {sorted(KIND_FIELDS)}")
    _require_fields(recipe, COMMON_FIELDS + tuple(KIND_FIELDS[kind]), "")
    if recipe["schema_version"] != 1 or recipe["units"] != "SI":
        raise ValueError("Recipe field schema_version must be 1 and units 'SI'")
    if recipe["status"] not in ("draft", "frozen"):
        raise ValueError("Recipe field status must be 'draft' or 'frozen'")
    if KIND_OF_SCENE.get(recipe["scene"], kind if recipe["scene"] == "single" else None) != kind:
        raise ValueError(f"Recipe field scene {recipe['scene']!r} does not belong to kind {kind!r}")
    _positive(recipe["dt_s"], "dt_s")
    _vector(recipe["gravity_m_s2"], "gravity_m_s2")
    _nonnegative(recipe["particle_radius_m"], "particle_radius_m")
    _nonnegative(recipe["shape_margin_m"], "shape_margin_m")
    _positive(recipe["min_initial_gap_m"], "min_initial_gap_m")
    if recipe["ground"] is not None:
        _require_fields(recipe["ground"], ("type", "height_m"), "ground")
        if recipe["ground"]["type"] != "plane":
            raise ValueError("Recipe field ground.type must be 'plane'")
        if isinstance(recipe["ground"]["height_m"], bool) or not np.isfinite(recipe["ground"]["height_m"]):
            raise ValueError("Recipe field ground.height_m must be finite")
    solver = recipe["solver"]
    _require_fields(solver, SOLVER_FIELDS, "solver")
    for name in ("contact_stiffness", "friction_velocity_scale", "min_det_f_guard"):
        _positive(solver[name], f"solver.{name}")
    for name in ("friction_coefficient", "normal_smoothing"):
        _nonnegative(solver[name], f"solver.{name}")
    for name in ("newton_max_iterations", "line_search_max_iterations", "linear_max_iterations"):
        _integer(solver[name], f"solver.{name}")
    phases = recipe["phases"]
    if not isinstance(phases, list) or not phases:
        raise ValueError("Recipe field phases must be a nonempty list")
    names = []
    phase_fields = PHASE_FIELDS + (("plate_inward_end_m",) if kind == "plates" else ())
    for index, phase in enumerate(phases):
        _require_fields(phase, phase_fields, f"phases[{index}]")
        _integer(phase["steps"], f"phases[{index}].steps")
        if not isinstance(phase["driven"], bool):
            raise ValueError(f"Recipe field phases[{index}].driven must be a bool")
        if kind == "plates":
            _nonnegative(phase["plate_inward_end_m"], f"phases[{index}].plate_inward_end_m")
        names.append(phase["name"])
    if len(set(names)) != len(names) or not all(isinstance(n, str) and n for n in names):
        raise ValueError("Recipe field phases[].name must be unique nonempty strings")
    if kind == "single":
        objects = recipe["objects"]
        if not isinstance(objects, dict) or not objects:
            raise ValueError("Recipe field objects must be a nonempty object")
        for name, spec in objects.items():
            if name not in ASSETS:
                raise ValueError(f"Recipe field objects.{name} is not a known asset")
            _require_fields(spec, ("position_m",), f"objects.{name}")
            _vector(spec["position_m"], f"objects.{name}.position_m")
        _require_fields(recipe["default_object"], ("single-cube", "single-ball"), "default_object")
        for scene, name in recipe["default_object"].items():
            if name not in objects or ASSETS[name][1] != scene.split("-")[1]:
                raise ValueError(f"Recipe field default_object.{scene} must name a {scene.split('-')[1]} object")
        return
    bodies = recipe["bodies"]
    if not isinstance(bodies, list) or len(bodies) < 2:
        raise ValueError("Recipe field bodies must list at least two bodies")
    for index, spec in enumerate(bodies):
        _body(spec, f"bodies[{index}]")
    if kind == "stack":
        roles = recipe["roles"]
        _require_fields(roles, KIND_FIELDS["stack"]["roles"], "roles")
        count = len(bodies)
        supported = roles["supported"]
        if (
            _integer(roles["bottom"], "roles.bottom", minimum=0) >= count
            or not isinstance(supported, list)
            or not supported
            or any(_integer(i, "roles.supported[]", minimum=0) >= count or i == roles["bottom"] for i in supported)
        ):
            raise ValueError("Recipe field roles must name distinct body indices")
        if roles["hold_phase"] not in names:
            raise ValueError("Recipe field roles.hold_phase must name a phase")
    elif kind == "plates":
        plates = recipe["plates"]
        _require_fields(plates, KIND_FIELDS["plates"]["plates"], "plates")
        axis = _vector(plates["axis"], "plates.axis")
        if not np.isclose(np.linalg.norm(axis), 1.0):
            raise ValueError("Recipe field plates.axis must be a unit vector")
        centers = plates["centers_m"]
        if not isinstance(centers, list) or len(centers) != 2:
            raise ValueError("Recipe field plates.centers_m must hold two centers")
        for i, center in enumerate(centers):
            _vector(center, f"plates.centers_m[{i}]")
        for i, value in enumerate(_vector(plates["half_extents_m"], "plates.half_extents_m")):
            _positive(value, f"plates.half_extents_m[{i}]")
        _positive(plates["mass_kg"], "plates.mass_kg")
        _require_fields(plates["pd"], PD_FIELDS, "plates.pd")
        for name in PD_FIELDS:
            _positive(plates["pd"][name], f"plates.pd.{name}")
        _nonnegative(plates["inward_end_m"], "plates.inward_end_m")
        if phases[-1]["plate_inward_end_m"] != plates["inward_end_m"]:
            raise ValueError("Recipe field plates.inward_end_m must equal the last phase's plate_inward_end_m")
    elif kind == "bin":
        box = recipe["bin"]
        _require_fields(box, KIND_FIELDS["bin"]["bin"], "bin")
        for i, value in enumerate(_vector(box["inner_half_extents_m"], "bin.inner_half_extents_m", size=2)):
            _positive(value, f"bin.inner_half_extents_m[{i}]")
        _positive(box["wall_thickness_m"], "bin.wall_thickness_m")
        _positive(box["wall_height_m"], "bin.wall_height_m")
        _positive(recipe["dcd_max_relative_approach_m"], "dcd_max_relative_approach_m")
        if recipe["ground"] is None:
            raise ValueError("Recipe kind bin needs a ground plane as its floor")


def load_recipe(path):
    """Read and validate a recipe file."""
    recipe = json.loads(Path(path).read_text())
    validate_recipe(recipe)
    return recipe


def total_steps(recipe):
    return sum(phase["steps"] for phase in recipe["phases"])


def phase_at(recipe, step):
    """Return the phase dict that contains published step ``step`` (1-based); step 0 is the first phase."""
    end = 0
    for phase in recipe["phases"]:
        end += phase["steps"]
        if step <= end:
            return phase
    raise ValueError(f"Step {step} lies beyond the recipe duration")


def smootherstep(u):
    """C2 ramp from 0 to 1 and its derivative on [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    return u**3 * (10 - 15 * u + 6 * u * u), 30 * u * u * (1 - u) ** 2


def plate_inward(recipe, t):
    """Inward displacement [m] and velocity [m/s] of both plates at time t [s] (E2)."""
    dt, start, previous = recipe["dt_s"], 0.0, 0.0
    for phase in recipe["phases"]:
        duration = phase["steps"] * dt
        end = phase["plate_inward_end_m"]
        if t <= start + duration + 1e-12:
            s, ds = smootherstep((t - start) / duration)
            return previous + (end - previous) * s, (end - previous) * ds / duration
        start, previous = start + duration, end
    return previous, 0.0


def scene_bodies(recipe, scene, obj=None):
    """Return the (asset, position, yaw_deg or None) list a scene places; single scenes select one object."""
    if recipe["kind"] != "single":
        if obj is not None:
            raise ValueError("Only single scenes select an object")
        if recipe["scene"] != scene:
            raise ValueError(f"Scene argument {scene!r} differs from the recipe scene {recipe['scene']!r}")
        return [(b["asset"], np.asarray(b["position_m"], dtype=float), b.get("yaw_deg")) for b in recipe["bodies"]]
    if scene not in ("single-cube", "single-ball"):
        raise ValueError(f"Recipe kind single serves single-cube and single-ball, not {scene!r}")
    obj = obj or recipe["default_object"][scene]
    if obj not in recipe["objects"] or ASSETS[obj][1] != scene.split("-")[1]:
        raise ValueError(f"Object {obj!r} is not a {scene.split('-')[1]} object of this recipe")
    return [(obj, np.asarray(recipe["objects"][obj]["position_m"], dtype=float), None)]


def _aabb_gap(lo_a, hi_a, lo_b, hi_b):
    """Lower bound of the distance between two point sets from their bounding boxes (largest axis gap)."""
    return float(np.max(np.maximum(lo_b - hi_a, lo_a - hi_b)))


def _box_inertia(mass, half):
    size = 2 * np.asarray(half, dtype=float)
    return mass / 12 * (np.sum(size**2) - size**2)


def build_model(recipe, scene, *, device="cpu", obj=None):
    """Build the Model of one recipe scene; returns (model, info). Never constructs a solver."""
    validate_recipe(recipe)
    gravity = np.asarray(recipe["gravity_m_s2"], dtype=float)
    builder = newton.ModelBuilder(gravity=tuple(gravity))
    cfg = builder.ShapeConfig(density=0.0, margin=float(recipe["shape_margin_m"]))
    shapes, obstacles = [], []
    ground = recipe["ground"]
    if ground is not None:
        shapes.append(
            builder.add_shape_plane(
                xform=wp.transform(wp.vec3(0.0, 0.0, float(ground["height_m"])), wp.quat_identity()),
                width=0.0,
                length=0.0,
                cfg=cfg,
            )
        )
    plates = None
    if recipe["kind"] == "plates":
        spec = recipe["plates"]
        axis = np.asarray(spec["axis"], dtype=float)
        half = np.asarray(spec["half_extents_m"], dtype=float)
        pd = spec["pd"]
        plates = {"joints": [], "bodies": [], "inward_sign": [], "axis": axis.tolist()}
        for index, listed in enumerate(spec["centers_m"]):
            center = np.asarray(listed, dtype=float)
            link = builder.add_link(
                xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
                mass=float(spec["mass_kg"]),
                inertia=wp.diag(wp.vec3(*_box_inertia(spec["mass_kg"], half))),
                label=f"plate_{index}",
            )
            joint = builder.add_joint_prismatic(
                -1,
                link,
                axis=wp.vec3(*axis),
                parent_xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
                target_ke=float(pd["ke"]),
                target_kd=float(pd["kd"]),
                effort_limit=float(pd["effort_limit"]),
                velocity_limit=float(pd["velocity_limit"]),
                actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
                limit_ke=0.0,
                limit_kd=0.0,
                friction=0.0,
                damping=0.0,
                armature=0.0,
            )
            builder.add_articulation([joint])
            shapes.append(builder.add_shape_box(link, hx=half[0], hy=half[1], hz=half[2], cfg=cfg))
            # The plate moves toward the scene centre along its axis.
            plates["inward_sign"].append(-1.0 if float(center @ axis) > 0 else 1.0)
            plates["joints"].append(joint)
            plates["bodies"].append(link)
            obstacles.append(("plate", center - half, center + half))
    walls = []
    if recipe["kind"] == "bin":
        box = recipe["bin"]
        hx, hy = box["inner_half_extents_m"]
        t, h = box["wall_thickness_m"], box["wall_height_m"]
        z = float(ground["height_m"]) + h / 2
        for center, half in (
            ((hx + t / 2, 0.0, z), (t / 2, hy + t, h / 2)),
            ((-hx - t / 2, 0.0, z), (t / 2, hy + t, h / 2)),
            ((0.0, hy + t / 2, z), (hx, t / 2, h / 2)),
            ((0.0, -hy - t / 2, z), (hx, t / 2, h / 2)),
        ):
            shapes.append(
                builder.add_shape_box(
                    -1,
                    xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
                    hx=half[0],
                    hy=half[1],
                    hz=half[2],
                    cfg=cfg,
                )
            )
            walls.append({"center_m": list(center), "half_extents_m": list(half)})
            obstacles.append(("wall", np.asarray(center) - half, np.asarray(center) + half))
    bodies = scene_bodies(recipe, scene, obj)
    ranges, tet_ranges, assets = [], [], []
    for asset, position, yaw in bodies:
        relative, shape = ASSETS[asset]
        path = FIXTURES / relative
        mesh = load_cube(path) if shape == "cube" else load_ball(path)
        first, first_tet = len(builder.particle_q), len(builder.tet_indices)
        rotation = wp.quat_identity()
        if yaw is not None:
            rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), math.radians(float(yaw)))
        builder.add_soft_mesh(
            pos=wp.vec3(*position),
            rot=rotation,
            scale=1.0,
            vel=wp.vec3(0.0),
            mesh=mesh,
            particle_radius=float(recipe["particle_radius_m"]),
            add_surface_mesh_edges=False,
        )
        ranges.append((first, len(builder.particle_q)))
        tet_ranges.append((first_tet, len(builder.tet_indices)))
        assets.append(
            {"asset": asset, "path": str(path.relative_to(FIXTURES.parents[2])), "position_m": position.tolist()}
        )
        if yaw is not None:
            assets[-1]["yaw_deg"] = float(yaw)
    model = builder.finalize(device=device)
    x = model.particle_q.numpy().astype(float)
    # Initial clearances (decision 3: assets start apart): bounding-box lower bounds, exact for the axis-aligned
    # cube faces and the ball poles that face each other in these recipes.
    boxes = [(x[a:b].min(axis=0), x[a:b].max(axis=0)) for a, b in ranges]
    gaps = {}
    minimum = float(recipe["min_initial_gap_m"])
    for i, j in itertools.combinations(range(len(boxes)), 2):
        gaps[f"{i}-{j}"] = gap = _aabb_gap(*boxes[i], *boxes[j])
        if gap < minimum:
            raise ValueError(f"Recipe bodies {i} and {j} start {gap:.6g} m apart, below min_initial_gap_m {minimum}")
    radius = float(recipe["particle_radius_m"]) + float(recipe["shape_margin_m"])
    for i, (lo, hi) in enumerate(boxes):
        if ground is not None:
            clearance = float(lo[2] - ground["height_m"] - radius)
            gaps[f"{i}-ground"] = clearance
            if clearance <= 0:
                raise ValueError(f"Recipe body {i} starts on or below the ground (clearance {clearance:.6g} m)")
        for k, (name, olo, ohi) in enumerate(obstacles):
            clearance = _aabb_gap(lo, hi, olo, ohi) - radius
            gaps[f"{i}-{name}{k}"] = clearance
            if clearance <= 0:
                raise ValueError(f"Recipe body {i} starts touching {name} {k} (clearance {clearance:.6g} m)")
    info = {
        "scene": scene,
        "object": obj if recipe["kind"] != "single" else bodies[0][0],
        "bodies": assets,
        "particle_ranges": ranges,
        "tet_ranges": tet_ranges,
        "plates": plates,
        "walls": walls,
        "initial_gaps_m": gaps,
        "total_mass_kg": float(model.particle_mass.numpy().sum()),
    }
    return model, info


def tet_contact_supported():
    """Whether this checkout's SolverMonolithic accepts a ``tet_contact`` configuration (P9e PR3a)."""
    return "tet_contact" in inspect.signature(SolverMonolithic.__init__).parameters


def load_method(path):
    """Read a method file: metadata plus the ``tet_contact`` dictionary handed to the solver."""
    method = json.loads(Path(path).read_text())
    if not isinstance(method, dict) or not isinstance(method.get("tet_contact"), dict):
        raise ValueError(f"Method file {path} lacks the tet_contact object")
    for name in ("thickness", "normal_stiffness"):
        _positive(method["tet_contact"].get(name), f"tet_contact.{name}")
    return method


class TetContactScene:
    """Build one recipe scene and advance it through the public monolithic step transaction."""

    def __init__(
        self,
        recipe,
        scene,
        *,
        device="cpu",
        precision="fp64",
        use_cuda_graph=False,
        tet_contact=None,
        obj=None,
        preconditioner=None,
    ):
        validate_recipe(recipe)
        if tet_contact is not None and not tet_contact_supported():
            raise NotImplementedError(
                "Tet-tet contact is not implemented in this checkout: SolverMonolithic has no tet_contact "
                "parameter (planned for P9e PR3a)"
            )
        self.recipe, self.scene = recipe, scene
        self.dt = float(recipe["dt_s"])
        self.total_steps, self.steps = total_steps(recipe), 0
        self.phase = recipe["phases"][0]["name"]
        self.model, self.info = build_model(recipe, scene, device=device, obj=obj)
        self.gravity = np.asarray(recipe["gravity_m_s2"], dtype=float)
        solver = dict(recipe["solver"])
        options = dict(
            solver,
            precision=SolverMonolithic.Precision(precision),
            pcg_mode=SolverMonolithic.PCGMode.PRODUCTION,
            use_cuda_graph=use_cuda_graph,
        )
        if solver["mass_mode"] == "consistent":
            options["tet_rest_density"] = wp.full(self.model.tet_count, DENSITY, dtype=float, device=self.model.device)
        if self.info["plates"] is not None:
            options["joint_terms"] = SolverMonolithic.JointTerms(implicit_pd=True)
        if tet_contact is not None:
            options["tet_contact"] = tet_contact
        if preconditioner is not None:
            options["preconditioner"] = preconditioner
        # Raises TetBoundaryError("disconnected_tets") on a trunk without multi-tet actors (before P9e PR1).
        self.solver = SolverMonolithic(self.model, **options)
        self.state = self.solver.create_state(dt=self.dt)
        self.control = self.solver.create_control()
        if self.info["plates"] is not None:
            starts = self.model.joint_q_start.numpy()
            dof_starts = self.model.joint_qd_start.numpy()
            self._coords = [int(starts[j]) for j in self.info["plates"]["joints"]]
            self._dofs = [int(dof_starts[j]) for j in self.info["plates"]["joints"]]
            self.assign_plate_targets(0.0)

    def assign_plate_targets(self, t):
        """Write both plates' joint position [m] and velocity [m/s] targets for time t [s]."""
        u, du = plate_inward(self.recipe, t)
        q, qd = self.control.joint_target_q.numpy(), self.control.joint_target_qd.numpy()
        for coord, dof, sign in zip(self._coords, self._dofs, self.info["plates"]["inward_sign"], strict=True):
            q[coord], qd[dof] = sign * u, sign * du
        self.control.joint_target_q.assign(q)
        self.control.joint_target_qd.assign(qd)
        return u, du

    def prepare_step(self):
        """Host work before a step: the phase and, with plates, the end-of-step joint targets."""
        t = (self.steps + 1) * self.dt
        self.phase = phase_at(self.recipe, self.steps + 1)["name"]
        if self.info["plates"] is not None:
            self.assign_plate_targets(t)

    def solve_step(self):
        """Advance one step with the prepared controls and return the Stats (publication is the caller's)."""
        self.solver.step(self.state, self.state, self.control, dt=self.dt)
        stats = self.solver.last_stats
        if not stats.rolled_back:
            self.steps += 1
        return stats

    def step(self):
        """Prescribe end-of-step targets, solve one step and return the Stats (publication is the caller's)."""
        self.prepare_step()
        return self.solve_step()
