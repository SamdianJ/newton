# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Two fingers with bonded gel pads that grip a block, lift it off a table and have it pulled out sideways (P14 E3).

A carriage moves along z. It carries two fingers, each with a slide along x and a hinge about y behind its pad; all five
joints have position drives. The targets of the slides move the pads against the block and stay; how hard they press
follows from the stiffness of the drives. Then the carriage rises, and in the end a stage that moves along y at a constant
speed pulls the block by a spring, as a tensile tester does: the force grows until the block slides and then stays, instead
of throwing the block out. Without the feature ``friction`` nothing but this spring holds the block.
"""

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, inspection

import newton

from .tactile_finger_scenes import GRAVITY, link_box, pad_mesh, readout
from .tactile_layer_scenes import _supported, feature_options
from .tet_stress_scenes import lame, tet_volumes

SCENES = ("E3",)
PHASES = ("close_steps", "hold_steps", "lift_steps", "rest_steps", "pull_steps")
SIDES = {"left": -1.0, "right": 1.0}
JOINTS = ("lift", "left slide", "left hinge", "right slide", "right hinge")


def phase_ends(schedule):
    """Last step of closing, holding, lifting, resting and pulling."""
    return np.cumsum([int(schedule[name]) for name in PHASES]).tolist()


def planned_steps(schedule):
    return phase_ends(schedule)[-1]


def frame_steps(schedule, stride, published):
    """Steps of the stored frames up to ``published``: the stride, every phase end and the last step."""
    ends = {step for step in phase_ends(schedule) if step <= published}
    return sorted({0, published} | ends | set(range(0, published + 1, stride)))


def targets(schedule, step):
    """Targets [m] at the end of the 1-based ``step``: how far each pad is moved towards the block, and the height of the
    carriage, which starts and stops without a jump of its speed."""
    held, lifted = phase_ends(schedule)[1:3]
    closed = min(step / int(schedule["close_steps"]), 1.0) * float(schedule["close_m"])
    way = np.clip((step - held) / (lifted - held), 0.0, 1.0)
    return closed, float(schedule["lift_m"]) * (1 - np.cos(np.pi * way)) / 2


def stage(schedule, step, dt):
    """How far [m] the stage that pulls the block has moved at the end of the 1-based ``step``."""
    return float(schedule["pull_speed_m_s"]) * dt * max(step - phase_ends(schedule)[3], 0)


def pull_force(schedule, step, dt, moved):
    """Force [N] along y on the block in the 1-based ``step``, which starts with the block displaced by ``moved``. The spring
    also pushes, so that a block without friction follows the stage and stays between the pads."""
    if step <= phase_ends(schedule)[3]:
        return 0.0
    return float(schedule["pull_ke_n_m"]) * (stage(schedule, step, dt) - moved)


def pad_turn(side):
    """Rotation of a pad and what is behind it: the pressed face, z = 0 in the frame of the pad, faces the block."""
    return np.array([[0.0, 0.0, side], [0.0, 1.0, 0.0], [-side, 0.0, 0.0]])


def pad_place(recipe, side):
    """Position of the middle of a pad's pressed face at the start."""
    half = recipe["block"]["half_extents_m"]
    return np.array([side * (float(half[0]) + float(recipe["start_gap_m"])), 0.0, float(half[2])])


def hinge_place(recipe, pad, side):
    """Position of the hinge behind a pad, on its middle axis."""
    back = float(pad.center[2]) + float(recipe["finger"]["hinge_height_m"])
    return pad_place(recipe, side) + pad_turn(side) @ [0.0, 0.0, back]


def grip_links(recipe, pad):
    """Names, places, masses and inertias of the carriage and the four links of the fingers."""
    finger, middle = recipe["finger"], pad_place(recipe, 1.0) * [0.0, 0.0, 1.0]
    link = float(finger["link_mass_kg"]), float(finger["link_inertia_kg_m2"])
    found = [("carriage", middle, float(finger["carriage_mass_kg"]), link[1])]
    for name, side in SIDES.items():
        found += [(f"{name} {part}", hinge_place(recipe, pad, side), *link) for part in ("slide", "hinge")]
    return found


class GripScene:
    """Own the Model, solver, state and control of one grip."""

    def __init__(self, recipe, variant, features, *, device, precision, use_cuda_graph, pcg_mode="production"):
        spec, settings = recipe["variants"][variant], recipe["solver"]
        self.recipe, self.schedule, self.finger = recipe, recipe["schedule"], recipe["finger"]
        self.dt, self.steps = 1.0 / float(recipe["steps_per_second"]), 0
        stiffness = float(spec["contact_stiffness_pa_m"])
        options = grip_options(features, spec, stiffness)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
        self.pad = pad_mesh(recipe["pad"])
        for side in SIDES.values():
            self._add_pad(builder, recipe["pad"], side)
        self._add_fingers(builder)
        self._add_block(builder)
        self.model = builder.finalize(device=device)
        self.attached = bool(features.get("attachment"))
        if self.attached:
            count = len(self.pad.points)
            options["tet_attachment"] = [
                {"body": tip, "particles": (np.flatnonzero(self.pad.bonded) + k * count).tolist()}
                for k, tip in enumerate(self.tips)
            ]
        _supported(options)
        held = bool(features.get("friction"))
        self.solver = SolverMonolithic(
            self.model,
            friction_velocity_scale=float(settings["friction_velocity_scale"]) if held else 0.0,
            friction_coefficient=float(spec["friction_coefficient"]) if held else 0.0,
            normal_smoothing=float(settings["normal_smoothing_m"]),
            newton_max_iterations=int(settings["newton_max_iterations"]),
            linear_max_iterations=int(settings["linear_max_iterations"]),
            material_model="smith_log_stabilized",
            publish_policy="current_iterate",
            pcg_mode=SolverMonolithic.PCGMode(pcg_mode),
            use_cuda_graph=use_cuda_graph,
            precision=SolverMonolithic.Precision(precision),
            tet_rest_density=wp.full(
                self.model.tet_count, float(recipe["pad"]["density_kg_m3"]), dtype=float, device=self.model.device
            ),
            joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
            **options,
        )
        self.state = self.solver.create_state(dt=self.dt)
        self.control = self.solver.create_control()
        self._pull = 0.0
        self._velocities = [wp.clone(getattr(self.state, name)) for name in ("joint_qd", "body_qd", "particle_qd")]

    def _add_pad(self, builder, pad, side):
        points, tets = self.pad.points, self.pad.tets
        density = float(pad["density_kg_m3"])
        mu, lam = lame(float(pad["young_pa"]), float(pad["poisson"]))
        first = builder.particle_count
        builder.add_soft_mesh(
            pos=(0, 0, 0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0, 0, 0),
            vertices=(points @ pad_turn(side).T + pad_place(self.recipe, side)).tolist(),
            indices=tets.ravel().tolist(),
            density=density,
            k_mu=mu,
            k_lambda=lam,
            k_damp=0.0,
            particle_radius=0.0,
            tri_ke=0.0,
            tri_ka=0.0,
            tri_kd=0.0,
        )
        mass = np.bincount(tets.ravel(), np.repeat(density * tet_volumes(points, tets) / 4, 4))
        builder.particle_mass[first:] = mass.tolist()

    def _add_fingers(self, builder):
        finger = self.finger
        links = []
        for _, place, mass, inertia in grip_links(self.recipe, self.pad):
            at = wp.transform(wp.vec3(*place), wp.quat_identity())
            links.append(builder.add_link(xform=at, mass=mass, inertia=wp.diag(wp.vec3(inertia))))
        builder.default_joint_cfg.limit_ke = builder.default_joint_cfg.limit_kd = 0.0
        common = {"actuator_mode": newton.JointTargetMode.POSITION_VELOCITY, "armature": 0.0, "friction": 0.0}

        def drive(name, unit):
            return {
                "target_ke": float(finger[f"{name}_ke_{unit[0]}"]),
                "target_kd": float(finger[f"{name}_kd_{unit[1]}"]),
            }

        line, turn = ("n_m", "n_s_m"), ("n_m", "n_m_s")
        places = [place for _, place, _, _ in grip_links(self.recipe, self.pad)]
        start = wp.transform(wp.vec3(*places[0]), wp.quat_identity())
        joints = [
            builder.add_joint_prismatic(
                -1, links[0], parent_xform=start, axis=(0, 0, 1), **drive("lift", line), **common
            )
        ]
        for k, side in enumerate(SIDES.values()):
            slide, tip = links[1 + 2 * k], links[2 + 2 * k]
            at = wp.transform(wp.vec3(*(places[1 + 2 * k] - places[0])), wp.quat_identity())
            joints += [
                builder.add_joint_prismatic(
                    links[0], slide, parent_xform=at, axis=(-side, 0, 0), **drive("slide", line), **common
                ),
                builder.add_joint_revolute(slide, tip, axis=(0, 1, 0), **drive("hinge", turn), **common),
            ]
        builder.add_articulation(joints)
        self.tips = [links[2], links[4]]
        shape = newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0)
        half, center, turned = link_box(finger, self.pad)
        self.link_shapes = []
        for tip, side in zip(self.tips, SIDES.values(), strict=True):
            matrix = pad_turn(side) @ turned
            at = wp.transform(wp.vec3(*(pad_turn(side) @ center)), wp.quat_from_matrix(wp.mat33(*matrix.ravel())))
            self.link_shapes.append(builder.add_shape_box(tip, xform=at, hx=half[0], hy=half[1], hz=half[2], cfg=shape))

    def _add_block(self, builder):
        shape = newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0)
        half, mass = np.array(self.recipe["block"]["half_extents_m"], float), float(self.recipe["block"]["mass_kg"])
        inertia = mass / 3 * ((half**2).sum() - half**2)
        at = wp.transform(wp.vec3(0.0, 0.0, half[2]), wp.quat_identity())
        self.block = builder.add_body(xform=at, mass=mass, inertia=wp.diag(wp.vec3(*inertia)))
        self.block_shape = builder.add_shape_box(self.block, hx=half[0], hy=half[1], hz=half[2], cfg=shape)
        wide = [float(v) for v in self.recipe["table_half_extents_m"]]
        at = wp.transform(wp.vec3(0.0, 0.0, -wide[2]), wp.quat_identity())
        self.table_shape = builder.add_shape_box(-1, xform=at, hx=wide[0], hy=wide[1], hz=wide[2], cfg=shape)

    @property
    def planned_steps(self):
        return planned_steps(self.schedule)

    def stored_steps(self, stride, requested):
        return frame_steps(self.schedule, stride, requested)

    def scheduled_load(self, step):
        """Position [m] of the stage that pulls: the force on the block also depends on where the block is."""
        return stage(self.schedule, step, self.dt)

    def step(self):
        number = self.steps + 1
        closed, height = targets(self.schedule, number)
        goal = self.control.joint_target_q.numpy()
        goal[:5] = [height, closed, 0.0, closed, 0.0]
        self.control.joint_target_q.assign(goal)
        self._pull = pull_force(self.schedule, number, self.dt, float(self.state.body_q.numpy()[self.block, 1]))
        forces = np.zeros((self.model.body_count, 6), dtype=np.float32)
        forces[self.block, 1] = self._pull
        self.state.body_f.assign(forces)
        for before, name in zip(self._velocities, ("joint_qd", "body_qd", "particle_qd"), strict=True):
            wp.copy(before, getattr(self.state, name))
        try:
            self.solver.step(self.state, self.state, self.control, dt=self.dt)
        finally:
            self.steps += 1

    def topology(self):
        """Static arrays the judge recomputes everything from, read back from the Model and the solver."""
        model = self.model
        materials, attached = model.tet_materials.numpy().astype(float), np.zeros(model.particle_count, dtype=bool)
        if self.attached:
            wrenches = self.solver.get_attachment_wrenches(self.state)
            if wrenches["body"] != tuple(self.tips):
                raise ValueError(f"The solver bonded the pads to bodies {wrenches['body']}, not to {self.tips}")
            attached[self.solver._attachment.bonds.particles] = True
        shapes = [*self.link_shapes, self.block_shape, self.table_shape]
        return {
            "dt": np.asarray([self.dt]),
            "rest_positions": model.particle_q.numpy().astype(float),
            "particle_mass": model.particle_mass.numpy().astype(float),
            "tet_indices": model.tet_indices.numpy().astype(np.int64),
            "tet_mu": materials[:, 0],
            "tet_lambda": materials[:, 1],
            "fixed": attached,
            "tips": np.asarray(self.tips),
            "block": np.asarray([self.block]),
            "shape_scale": model.shape_scale.numpy().astype(float)[shapes],
            "shape_transform": model.shape_transform.numpy().astype(float)[shapes],
            "shape_body": model.shape_body.numpy()[shapes],
            "body_q": model.body_q.numpy().astype(float),
            "body_mass": model.body_mass.numpy().astype(float),
            "body_inertia": model.body_inertia.numpy().astype(float),
            "target_ke": model.joint_target_ke.numpy().astype(float),
            "target_kd": model.joint_target_kd.numpy().astype(float),
        }

    def frame(self, step):
        state, wrench = self.state, np.zeros((2, 6))
        if self.attached:
            found = self.solver.get_attachment_wrenches(state)
            wrench = np.concatenate([found["force"], found["moment"]], axis=1).astype(float)
        joint, body, particle = (a.numpy().astype(float) for a in self._velocities)
        forces = self.solver.get_contact_forces(state)
        return {
            "step": np.int64(step),
            "joint_q": state.joint_q.numpy().astype(float)[:5],
            "joint_qd": state.joint_qd.numpy().astype(float)[:5],
            "joint_qd_before": joint[:5],
            "body_q": state.body_q.numpy().astype(float).copy(),
            "body_qd": state.body_qd.numpy().astype(float).copy(),
            "body_qd_before": body,
            "x": state.particle_q.numpy().copy(),
            "xd": state.particle_qd.numpy().astype(float).copy(),
            "xd_before": particle,
            "contact_force": forces.particle_force.astype(float).copy(),
            "block_wrench": forces.body_wrench[self.block].astype(float).copy(),
            "pull": np.float64(self._pull),
            "wrench": wrench,
        }

    def record(self, forces):
        """Per-step values of the row: the force that pulls the block, where the block and the joints are."""
        state = self.state
        row = {
            "pull_n": self._pull,
            "block_q": state.body_q.numpy()[self.block].astype(float).tolist(),
            "block_v": state.body_qd.numpy()[self.block, :3].astype(float).tolist(),
            "joint_q": state.joint_q.numpy().astype(float)[:5].tolist(),
        }
        if self.attached:
            row["bond_deviation_m"] = float(self.solver.last_stats.variational["tet_attachment_deviation"])
        return row

    def samples(self, step, stored):
        """The surface field of both pads at the stored steps (``readout``) and the gaps [m] of their contact with the
        block."""
        if step not in stored:
            return None
        names = ["contact_identity", "contact_source", "contact_target", "contact_gap"]
        arrays = inspection.capture(self.solver, self.state, names)["arrays"]
        faces = self.solver._contact._batch.all_samples.faces.numpy()
        mine = (arrays["contact_source"] == -1) & (arrays["contact_target"] == self.block_shape)
        owner = np.asarray(self.solver._actors.face_tet)[faces[arrays["contact_identity"][mine].astype(np.int64)]]
        found = {}
        for k, name in enumerate(SIDES):
            field = readout(self.solver, self.state, k)
            found |= {f"{name}_{key}": value for key, value in field.items()}
            found[f"{name}_gap"] = arrays["contact_gap"][mine][owner == k].astype(float)
        return found


def grip_options(features, spec, stiffness):
    """Solver options of the enabled features; a stiffness table names both pads."""
    options = feature_options(features, spec, stiffness=stiffness)
    if isinstance(options["contact_stiffness"], dict):
        options["contact_stiffness"]["sides"] = {("tet", k): stiffness for k in range(len(SIDES))}
    return options
