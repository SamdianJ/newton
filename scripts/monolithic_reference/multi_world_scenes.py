# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Small homogeneous multi-world scenes: one template, per-world numbers, batch and solo models.

A scene kind defines a template (the entities of one world) and, for every world
index, numbers that differ between worlds (material scale, initial coordinates,
control). ``build_model`` replicates the template with co-located worlds and
applies the numbers of the requested worlds; the model of world ``w`` alone is
the same call with ``worlds=[w]``. Static ground geometry is global (world -1).

The numbers of a world depend only on its index, so a world receives the same
float32 Model values in a batch and alone.
"""

import math

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf

import newton

KINDS = ("basic", "floating", "capsule", "convex")
DT = 1.0e-3
GRAVITY = (0.0, 0.0, -9.81)
# Soft block: 4 x 4 x 3 cells of 10 mm give 100 nodes, 300 rows per world.
BLOCK_CELLS, BLOCK_CELL = (4, 4, 3), 0.01
BLOCK_DENSITY, BLOCK_MU, BLOCK_LAMBDA, PARTICLE_RADIUS = 1000.0, 3846.0, 5769.0, 2.0e-4
JOINT = {
    "armature": 0.0,
    "damping": 0.0,
    "friction": 0.0,
    "limit_ke": 0.0,
    "limit_kd": 0.0,
    "target_ke": 0.0,
    "target_kd": 0.0,
    "actuator_mode": newton.JointTargetMode.NONE,
}


def _unit(world, salt):
    """Deterministic number in [-0.5, 0.5] for a world index."""
    return ((world * 7 + salt * 3) % 11) / 10.0 - 0.5


def _soft_block(builder):
    nx, ny, nz = BLOCK_CELLS
    first = len(builder.particle_q)
    builder.add_soft_grid(
        pos=wp.vec3(-0.5 * nx * BLOCK_CELL, -0.5 * ny * BLOCK_CELL, PARTICLE_RADIUS),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=nx,
        dim_y=ny,
        dim_z=nz,
        cell_x=BLOCK_CELL,
        cell_y=BLOCK_CELL,
        cell_z=BLOCK_CELL,
        density=BLOCK_DENSITY,
        k_mu=BLOCK_MU,
        k_lambda=BLOCK_LAMBDA,
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=PARTICLE_RADIUS,
    )
    # The consistent mass option requires the tet row sums, not the grid helper's cell masses.
    mass = np.zeros(len(builder.particle_q) - first)
    for ids, pose in zip(builder.tet_indices, builder.tet_poses, strict=True):
        volume = 1.0 / (6.0 * np.linalg.det(np.asarray(pose, dtype=float).reshape(3, 3)))
        np.add.at(mass, [i - first for i in ids], BLOCK_DENSITY * volume / 4.0)
    for i, value in enumerate(mass):
        builder.particle_mass[first + i] = float(value)


def _basic(builder):
    """A soft block on the ground, pressed by the ball tip of a prismatic-revolute-revolute arm."""
    _soft_block(builder)
    inertia = wp.diag(wp.vec3(1.0e-6, 1.0e-6, 1.0e-6))
    slider = builder.add_link(mass=0.01, inertia=inertia, label="slider")
    elbow = builder.add_link(mass=0.005, inertia=inertia, label="elbow")
    tip = builder.add_link(mass=0.005, inertia=inertia, label="tip")
    drop = wp.transform((0.0, 0.0, 0.01), wp.quat_identity())
    joints = [
        builder.add_joint_prismatic(
            -1, slider, axis=(0, 0, 1), parent_xform=wp.transform((0.0, 0.0, 0.06), wp.quat_identity()), **JOINT
        ),
        builder.add_joint_revolute(slider, elbow, axis=(0, 1, 0), child_xform=drop, **JOINT),
        builder.add_joint_revolute(elbow, tip, axis=(1, 0, 0), child_xform=drop, **JOINT),
    ]
    builder.add_articulation(joints)
    builder.add_shape_sphere(body=tip, radius=0.008, cfg=builder.ShapeConfig(density=0.0), label="tip_ball")


def _free_body(builder, pose, label):
    body = builder.add_link(xform=pose, label=label)
    builder.add_articulation([builder.add_joint_free(body, parent_xform=pose)])
    return body


def _floating(builder):
    """A floating two-finger tree settling on the ground next to a free rigid ball."""
    cfg = builder.ShapeConfig(density=500.0, margin=0.0, has_particle_collision=False)
    # The finger spheres (radius 10 mm) start 0.2 mm above the ground, so the tree is in contact within a few steps.
    pose = wp.transform((0.0, 0.0, 0.0102), wp.quat_identity())
    palm = builder.add_link(xform=pose, label="palm")
    left = builder.add_link(label="left")
    right = builder.add_link(label="right")
    hinge = {"limit_ke": 0.0, "limit_kd": 0.0}
    joints = [
        builder.add_joint_free(palm, parent_xform=pose, label="free"),
        builder.add_joint_revolute(
            palm, left, axis=(0, 1, 0), parent_xform=wp.transform((0.03, 0.0, 0.0), wp.quat_identity()), **hinge
        ),
        builder.add_joint_revolute(
            palm, right, axis=(0, 1, 0), parent_xform=wp.transform((-0.03, 0.0, 0.0), wp.quat_identity()), **hinge
        ),
    ]
    builder.add_articulation(joints)
    builder.add_shape_box(palm, hx=0.02, hy=0.02, hz=0.008, cfg=cfg, label="palm_box")
    builder.add_shape_sphere(left, xform=wp.transform((0.012, 0.0, 0.0), wp.quat_identity()), radius=0.01, cfg=cfg)
    builder.add_shape_sphere(right, xform=wp.transform((-0.012, 0.0, 0.0), wp.quat_identity()), radius=0.01, cfg=cfg)
    ball = _free_body(builder, wp.transform((0.0, 0.08, 0.0152), wp.quat_identity()), "ball")
    builder.add_shape_sphere(ball, radius=0.015, cfg=cfg, label="ball_shape")


def _capsule(builder):
    """A free capsule lying on the ground with a free ball resting on it."""
    cfg = builder.ShapeConfig(density=500.0, margin=0.0, has_particle_collision=False)
    s = math.sqrt(0.5)
    capsule = _free_body(builder, wp.transform((0.0, 0.0, 0.0101), wp.quat(0.0, s, 0.0, s)), "capsule")
    builder.add_shape_capsule(capsule, radius=0.01, half_height=0.03, cfg=cfg, label="capsule_shape")
    ball = _free_body(builder, wp.transform((0.0, 0.0, 0.0352), wp.quat_identity()), "ball")
    builder.add_shape_sphere(ball, radius=0.015, cfg=cfg, label="ball_shape")


def _convex(builder, device):
    """A free convex hull lying on the ground with a free ball resting on it (the hull's SDF needs CUDA)."""
    from scripts.monolithic_reference import floating_hand_scenes as fhs  # noqa: PLC0415

    points, indices = fhs.convex_hull_asset({"radius": 0.02, "half_height": 0.04})
    mesh = newton.Mesh(points, indices)
    mesh.build_sdf(device=device, **fhs.CONVEX_HULL_SDF)
    cfg = builder.ShapeConfig(density=500.0, margin=0.0, has_particle_collision=False)
    s = math.sqrt(0.5)
    hull = _free_body(builder, wp.transform((0.0, 0.0, 0.0205), wp.quat(0.0, s, 0.0, s)), "hull")
    builder.add_shape_convex_hull(hull, mesh=mesh, cfg=cfg, label="hull_shape")
    ball = _free_body(builder, wp.transform((0.0, 0.0, 0.0565), wp.quat_identity()), "ball")
    builder.add_shape_sphere(ball, radius=0.015, cfg=cfg, label="ball_shape")


def template(kind, device=None):
    """Return the builder holding one world's entities."""
    if kind not in KINDS:
        raise ValueError(f"Unknown multi-world scene kind {kind!r}; expected one of {KINDS}")
    builder = newton.ModelBuilder(gravity=GRAVITY)
    if kind == "basic":
        _basic(builder)
    elif kind == "floating":
        _floating(builder)
    elif kind == "capsule":
        _capsule(builder)
    else:
        if device is None or not wp.get_device(device).is_cuda:
            raise ValueError("The convex scene builds a mesh SDF and requires a CUDA device")
        _convex(builder, device)
    return builder


def _members(worlds_of, world):
    return [i for i, value in enumerate(worlds_of) if value == world]


def _apply_world(builder, kind, model_world, world):
    """Give the entities tagged ``model_world`` in ``builder`` the numbers of world index ``world``."""
    if kind == "basic":
        particles = _members(builder.particle_world, model_world)
        shift = (2.0e-4 * _unit(world, 1), 2.0e-4 * _unit(world, 2), 0.0)
        for i in particles:
            q = builder.particle_q[i]
            builder.particle_q[i] = (q[0] + shift[0], q[1] + shift[1], q[2] + shift[2])
        owned = set(particles)
        scale = 1.0 + 0.04 * _unit(world, 3)
        for t, ids in enumerate(builder.tet_indices):
            if ids[0] in owned:
                mu, lam, damp = builder.tet_materials[t]
                builder.tet_materials[t] = (mu * scale, lam * scale, damp)
        offsets = (-2.0e-4 * (1.0 + _unit(world, 4)), 0.02 * _unit(world, 5), 0.02 * _unit(world, 6))
        for joint, offset in zip(_members(builder.joint_world, model_world), offsets, strict=True):
            builder.joint_q[builder.joint_q_start[joint]] += offset
    else:
        # Free bodies and floating trees: per-world inertial scale; their poses stay the template's.
        scale = 1.0 + 0.1 * _unit(world, 7)
        for body in _members(builder.body_world, model_world):
            builder.body_mass[body] *= scale
            builder.body_inv_mass[body] /= scale
            builder.body_inertia[body] = wp.mat33(*(np.asarray(builder.body_inertia[body]).reshape(-1) * scale))
            builder.body_inv_inertia[body] = wp.mat33(*(np.asarray(builder.body_inv_inertia[body]).reshape(-1) / scale))


def build_model(kind, worlds, *, device, form="replicate"):
    """Finalize the model holding the listed world indices, in order.

    ``form="replicate"`` puts world ``worlds[k]`` into Model world ``k``.
    ``form="global"`` (one world only) leaves every entity in world -1, the
    layout of scenes built without world contexts.
    """
    worlds = [int(w) for w in worlds]
    if not worlds or min(worlds) < 0:
        raise ValueError("Require at least one nonnegative world index")
    if form == "global":
        if len(worlds) != 1:
            raise ValueError("The global form holds exactly one world")
        builder = template(kind, device)
        _apply_world(builder, kind, -1, worlds[0])
    elif form == "replicate":
        builder = newton.ModelBuilder(gravity=GRAVITY)
        builder.replicate(template(kind, device), len(worlds))
        for model_world, world in enumerate(worlds):
            _apply_world(builder, kind, model_world, world)
    else:
        raise ValueError(f"Unknown model form {form!r}")
    static = builder.ShapeConfig(density=0.0, margin=0.0, has_particle_collision=kind == "basic")
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=static, label="ground")
    return builder.finalize(device=device)


def make_solver(model, kind, *, precision="fp64", pcg_mode="production", use_cuda_graph=False, **options):
    """Build the solver every multi-world check of ``kind`` uses."""
    settings = {
        "friction_velocity_scale": 0.01,
        "friction_coefficient": 0.5,
        "publish_policy": "current_iterate",
        "precision": precision,
        "pcg_mode": pcg_mode,
        "use_cuda_graph": use_cuda_graph,
    }
    if kind == "basic":
        settings.update(
            contact_stiffness=1.0e7,
            material_model="smith_log_stabilized",
            mass_mode="consistent",
            tet_rest_density=wp.full(model.tet_count, BLOCK_DENSITY, dtype=float, device=model.device),
        )
    else:
        settings["contact_stiffness"] = 1.0e9
        if kind == "convex":
            settings["smooth_sdf"] = build_smooth_sdf(model)
    settings.update(options)
    return SolverMonolithic(model, **settings)


def joint_force(kind, world, step, dof_count):
    """Generalized force [N or N m] of world index ``world`` at ``step``, in the template's DOF order."""
    force = np.zeros(dof_count, dtype=np.float32)
    phase = 2.0 * math.pi * step / 200.0 + world
    if kind == "basic":
        force[:] = (0.03 * math.sin(phase), 2.0e-5 * math.cos(phase), 2.0e-5 * math.sin(2.0 * phase))
    elif kind == "floating":
        # World-frame wrench at the floating root's center of mass, then the two hinges.
        force[:6] = (0.02 * math.sin(phase), 0.0, 0.0, 0.0, 2.0e-4 * math.cos(phase), 0.0)
        force[6:8] = (1.0e-4 * math.sin(phase), -1.0e-4 * math.sin(phase))
    return force


def set_control(control, kind, worlds, step):
    """Write the control of every listed world, each occupying one template-sized block of ``joint_f``."""
    count = control.joint_f.shape[0] // len(worlds)
    values = np.concatenate([joint_force(kind, world, step, count) for world in worlds])
    control.joint_f.assign(values)


# ---------------------------------------------------------------------------
# Recorded Sharpa cube grasp, replicated
# ---------------------------------------------------------------------------

SHARPA_FIXTURE_SCHEMA = "monolithic-multi-world-sharpa/v1"


def load_sharpa_fixture(path):
    """Read and validate the per-world numbers and reset plan of the multi-world Sharpa grasp."""
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    fixture = json.loads(Path(path).read_text())
    if fixture.get("schema") != SHARPA_FIXTURE_SCHEMA or fixture.get("scene") != "sharpa-recorded-10mm":
        raise ValueError(f"{path}: expected schema {SHARPA_FIXTURE_SCHEMA} for sharpa-recorded-10mm")
    worlds = fixture.get("worlds")
    if not isinstance(worlds, list) or not worlds:
        raise ValueError(f"{path}: 'worlds' must list at least one world")
    for index, world in enumerate(worlds):
        offset, scale = world.get("cube_offset_m"), world.get("shear_modulus_scale")
        if (
            not isinstance(offset, list)
            or len(offset) != 2
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in offset)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError(f"{path}: world {index} needs a finite two-component cube_offset_m and a positive scale")
    if worlds[0]["cube_offset_m"] != [0.0, 0.0] or worlds[0]["shear_modulus_scale"] != 1.0:
        raise ValueError(f"{path}: world 0 must be the unchanged scene")
    plan = fixture.get("reset_plan")
    if plan is not None:
        selected = plan.get("worlds")
        if (
            not isinstance(plan.get("after_step"), int)
            or plan["after_step"] < 1
            or not isinstance(plan.get("replay_steps"), int)
            or plan["replay_steps"] < 1
            or not isinstance(selected, list)
            or not selected
            or len(set(selected)) != len(selected)
            or not all(isinstance(w, int) and 0 <= w < len(worlds) for w in selected)
        ):
            raise ValueError(f"{path}: reset_plan needs after_step, replay_steps and distinct world indices")
    return fixture


def build_sharpa_recorded(payload, worlds, fixture):
    """Build the recorded Sharpa grasp holding the listed fixture worlds, in order, as Model worlds 0, 1, ...

    Follows ``monolithic_sharpa_recorded.build_recorded`` step by step, with
    the hand-and-cube template replicated before finalization and the
    recorded scene bound to every world. Returns the Model, a description of
    the scene and, per world, the joint mapping and the palm body.
    """
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    from newton import ShapeFlags  # noqa: PLC0415
    from newton.examples.softbody.monolithic_grasp_trajectory import RecordedGrasp  # noqa: PLC0415
    from newton.examples.softbody.monolithic_sharpa_assets import build_contact_hand  # noqa: PLC0415
    from newton.examples.softbody.monolithic_sharpa_scene import ASSETS, REPO  # noqa: PLC0415
    from newton.examples.softbody.monolithic_soft_cube import load_cube, validate_cube  # noqa: PLC0415
    from newton.examples.softbody.sharpa_close import ClosureTrajectory, finalize_hand, load_fixture  # noqa: PLC0415

    worlds = [int(w) for w in worlds]
    if not worlds or any(not 0 <= w < len(fixture["worlds"]) for w in worlds):
        raise ValueError(f"World indices must lie in [0, {len(fixture['worlds'])})")
    count = len(worlds)
    trajectory = RecordedGrasp(payload)
    manifest = json.loads((ASSETS / "sharpa/close-18/manifest.json").read_text())
    parameters = load_fixture(REPO / "newton/examples/softbody/sharpa_g1h.json")
    cube_path = REPO / "scripts/monolithic_reference/fixtures/soft_cube_40mm/cube_r2.npz"
    mesh = load_cube(cube_path)
    validate_cube(mesh.vertices, mesh.tet_indices.reshape(-1, 4))
    template, hand = build_contact_hand(
        ASSETS / "sharpa/left_sharpa_wave",
        ASSETS / "sharpa/hand",
        device="cuda:0",
        parameters=parameters,
        resolution=128,
        _mount=manifest["mount"],
    )
    template.add_soft_mesh(
        pos=manifest["object_position_m"],
        rot=wp.quat_identity(),
        scale=1.0,
        vel=(0, 0, 0),
        mesh=mesh,
        particle_radius=0.0002,
        add_surface_mesh_edges=False,
    )
    builder = newton.ModelBuilder(gravity=tuple(parameters["gravity"]))
    builder.replicate(template, count)
    if count == 1:
        model, loaded = finalize_hand(builder, hand, device="cuda:0")
        if loaded["inertia_corrections"] != manifest["inertia_corrections"]:
            raise ValueError("Frozen inertia identity changed")
    else:
        model, loaded = builder.finalize(device="cuda:0"), dict(hand)
    if (model.body_count, model.joint_dof_count, model.shape_count) != (34 * count, 23 * count, 55 * count):
        raise ValueError("Replicated Sharpa import lost bodies, joints or meshes")
    flags = model.shape_flags.numpy().copy()
    flags &= ~int(ShapeFlags.COLLIDE_SHAPES)
    model.shape_flags.assign(flags)
    if not np.all(model.particle_inv_mass.numpy() > 0):
        raise ValueError("Soft object must have all dynamic nodes")

    joints, coords, dofs = (
        getattr(model, name).numpy()
        for name in ("joint_world_start", "joint_coord_world_start", "joint_dof_world_start")
    )
    starts = [getattr(model, name).numpy() for name in ("joint_q_start", "joint_qd_start", "joint_target_q_start")]
    labels = [label.rsplit("/", 1)[-1] for label in model.joint_label]
    names = [*loaded["joint_names"], "monolithic_lift"]
    mappings, lifts = [], []
    for k in range(count):
        local = labels[joints[k] : joints[k + 1]]
        if any(local.count(name) != 1 for name in names):
            raise ValueError("Missing or duplicate hand/carriage joint")
        # Offsets relative to this world's first coordinate and DOF, as in the single-world mapping.
        # Position targets are laid out like coordinates or like DOFs, as the Model was built.
        target_base = coords[k] if model.use_coord_layout_targets else dofs[k]
        base = (int(coords[k]), int(dofs[k]), int(target_base))
        mappings.append(
            {
                name: tuple(
                    int(start[joints[k] + local.index(name)]) - b for start, b in zip(starts, base, strict=True)
                )
                for name in names
            }
        )
        lifts.append(int(joints[k]) + local.index("monolithic_lift"))
    xp, xc = model.joint_X_p.numpy(), model.joint_X_c.numpy()
    for lift in lifts:
        xp[lift] = [*trajectory.position[0], 0, 0, 0, 1]
        # Keep the prismatic axis in world Z while orienting the palm independently.
        xc[lift] = [0, 0, 0, *(-trajectory.quaternion[:3]), trajectory.quaternion[3]]
    model.joint_X_p.assign(xp)
    model.joint_X_c.assign(xc)
    planes = np.flatnonzero(model.shape_type.numpy() == int(newton.GeoType.PLANE))
    if len(planes) != count:
        raise ValueError("Require one support plane per world")
    transforms = model.shape_transform.numpy()
    transforms[planes] = [0, 0, 0, 0, 0, 0, 1]
    model.shape_transform.assign(transforms)
    with np.load(cube_path) as data:
        vertices = data["vertices"]
    particles = model.particle_world_start.numpy()
    positions, materials = model.particle_q.numpy(), model.tet_materials.numpy()
    tets = len(materials) // count
    for k, world in enumerate(worlds):
        numbers = fixture["worlds"][world]
        offset = np.array([numbers["cube_offset_m"][0], numbers["cube_offset_m"][1], 0.02], dtype=np.float32)
        positions[particles[k] : particles[k + 1]] = vertices + offset
        materials[k * tets : (k + 1) * tets, 0] *= np.float32(numbers["shear_modulus_scale"])
    model.particle_q.assign(positions)
    model.tet_materials.assign(materials)

    curve_dofs = [mappings[0][name][1] for name in loaded["joint_names"]]
    curve = ClosureTrajectory(
        ASSETS / "sharpa/Ball_catch - Left_hand_motion_rad.csv",
        loaded["joint_names"],
        model.joint_limit_lower.numpy()[curve_dofs],
        model.joint_limit_upper.numpy()[curve_dofs],
        model.joint_velocity_limit.numpy()[curve_dofs],
    )
    # Match the recorder's FP32 CSV interpolation before filling control buffers.
    curve.q = curve.q.astype(np.float32)
    curve.slopes = (np.diff(curve.q, axis=0) / np.diff(curve.time)[:, None]).astype(np.float32)
    width, velocity = np.empty(23), np.empty(23)
    for name, (_, dof, _) in mappings[0].items():
        cfg = manifest["fixture"]["carriage"] if name == "monolithic_lift" else parameters["joints"][name]
        width[dof], velocity[dof] = cfg["limit_width"], cfg["friction_velocity_scale"]
    terms = SolverMonolithic.JointTerms(
        implicit_pd=True,
        limits=True,
        friction=True,
        limit_width=tuple(np.tile(width, count)),
        friction_velocity_scale=tuple(np.tile(velocity, count)),
    )
    scene = {
        "worlds": worlds,
        "world_numbers": [fixture["worlds"][w] for w in worlds],
        "object_position_m": [0, 0, 0.02],
        "mount": {**manifest["mount"], "support_height": 0.0},
        "palm_initial_position_m": trajectory.position[0],
        "palm_initial_quaternion_xyzw": trajectory.quaternion,
        "source_physical_fixture": manifest,
        "cube_sha256": hashlib.sha256(cube_path.read_bytes()).hexdigest(),
        "loaded_assets": loaded,
    }
    palms = [int(model.joint_child.numpy()[lift]) for lift in lifts]
    return model, scene, mappings, curve, terms, trajectory, palms


def sharpa_setup(payload, worlds, fixture, *, precision):
    """Build the solver, initial state and control of the recorded Sharpa grasp for the listed fixture worlds.

    Mirrors ``monolithic_sharpa_recorded.setup`` with the frozen robot recipe
    (complete static contact bounds, spatial dataflow). Batches are not
    available before the solver admits several worlds.
    """
    from types import SimpleNamespace  # noqa: PLC0415

    from newton.examples.softbody.monolithic_sharpa_recorded import targets  # noqa: PLC0415
    from newton.examples.softbody.monolithic_sharpa_scene import ASSETS  # noqa: PLC0415
    from scripts.monolithic_reference.robot_contact_acceptance import FrozenRobotFactory  # noqa: PLC0415

    if len(worlds) != 1:
        raise NotImplementedError(
            "The recorded Sharpa grasp runs one world per solver until SolverMonolithic admits multi-world models"
        )
    model, scene, mappings, curve, terms, trajectory, palms = build_sharpa_recorded(payload, worlds, fixture)
    smooth = build_smooth_sdf(model, qualified_directory=ASSETS / "sharpa/geometry-rebuilt")
    factory = FrozenRobotFactory("sharpa-recorded-10mm", dataflow="spatial", precision=precision)
    solver = factory(
        model,
        alignment_policy="mask",
        publish_policy="current_iterate",
        friction_velocity_scale=0.01,
        contact_stiffness=1e7,
        friction_coefficient=0.5,
        normal_smoothing=1e-4,
        material_model="smith_log_stabilized",
        mass_mode="consistent",
        tet_rest_density=wp.full(model.tet_count, 1000.0, dtype=float, device=model.device),
        joint_terms=terms,
        pcg_mode="production",
        use_cuda_graph=True,
        precision=precision,
        smooth_sdf=smooth,
    )
    source, control = model.state(), model.control()
    q, _, _, _ = targets(trajectory, curve, mappings[0], 0)
    initial = source.joint_q.numpy()
    for coord, _, slot in mappings[0].values():
        initial[coord] = q[slot]
    source.joint_q.assign(initial)
    source.joint_qd.zero_()
    newton.eval_fk(model, source.joint_q, source.joint_qd, source)
    state = solver.create_state(dt=trajectory.dt, source=source)
    # As in the recorded scene's setup: every world's palm starts at the recorded pose, in the solver's precision.
    poses = solver._kinematics.poses.numpy().astype(float)
    position_tolerance, rotation_tolerance = (1e-8, 1e-12) if precision == "fp64" else (2e-6, 2e-6)
    for world, palm in zip(worlds, palms, strict=True):
        if np.abs(poses[palm, :3] - trajectory.position[0]).max() > position_tolerance:
            raise ValueError(f"Initial palm position of world {world} does not match the recording")
        if abs(abs(np.dot(poses[palm, 3:], trajectory.quaternion)) - 1) > rotation_tolerance:
            raise ValueError(f"Initial palm orientation of world {world} does not match the recording")

    def set_targets(step):
        target, rate, _, _ = targets(trajectory, curve, mappings[0], step * trajectory.dt)
        control.joint_target_q.assign(target)
        control.joint_target_qd.assign(rate)

    return SimpleNamespace(
        model=model,
        solver=solver,
        state=state,
        control=control,
        dt=trajectory.dt,
        steps=trajectory.steps,
        set_control=set_targets,
        measure=factory.measure,
        scene=scene,
    )
