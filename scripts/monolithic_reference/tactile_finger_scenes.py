# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A driven finger with a bonded gel pad that presses a fixed object and drags over it, forth and back (P14 E2F, E2).

The finger has three joints: a slide along x with a position drive, a slide along z that carries a prescribed downward
force, and a hinge about y with a position drive that holds the pad level. The pad is bonded to the last link. The slide
along x stands still while the force ramps up and holds, then moves at a constant speed, then turns back. Without the
feature ``attachment`` the pad lies loose between the link and the object, held by friction alone.

A pad is a flat slab, or the middle of a fingertip elastomer cut from its closed surface mesh: the part of the solid
under a rectangle on its flat inner face, which is the bonded one. The object is a block or a round bar across the drag.
"""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf, inspection

import newton

from .tactile_layer_scenes import _supported, feature_options, gel_slab, lattice
from .tet_stress_scenes import lame, tet_volumes

SCENES = ("E2F", "E2")
ROOT = Path(__file__).resolve().parents[2]
GRAVITY = 9.81
PHASES = ("ramp_steps", "hold_steps", "forth_steps", "back_steps")


def phase_ends(schedule):
    """Last step of the ramp, the hold, the way forth and the way back."""
    return np.cumsum([int(schedule[name]) for name in PHASES]).tolist()


def planned_steps(schedule):
    return phase_ends(schedule)[-1]


def frame_steps(schedule, stride, published):
    """Steps of the stored frames up to ``published``: the stride, every phase end and the last step."""
    ends = {step for step in phase_ends(schedule) if step <= published}
    return sorted({0, published} | ends | set(range(0, published + 1, stride)))


def scheduled_load(schedule, step):
    """Downward force [N] on the finger in the 1-based ``step``."""
    return float(schedule["load_n"]) * min(step / int(schedule["ramp_steps"]), 1.0)


def scheduled_slide(schedule, step, dt):
    """Target [m] of the slide along x at the end of the 1-based ``step``."""
    _, held, forth, _ = phase_ends(schedule)
    moved = max(min(step, forth) - held, 0) - max(step - forth, 0)
    return float(schedule["speed_m_s"]) * dt * moved


def surface_mesh(path, digest):
    """Triangles [m] of a binary STL file in the repository, whose content must have the sha256 ``digest``."""
    data = (ROOT / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} is not the mesh of the recipe: its sha256 is {hashlib.sha256(data).hexdigest()}")
    facet = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + count * facet.itemsize:
        raise ValueError(f"{path} is not a binary STL file")
    return np.frombuffer(data, dtype=facet, count=count, offset=84)["corners"].astype(float)


def flat_face(triangles):
    """Unit outward normal and corners of the largest flat face of a closed surface."""
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    normal = cross / np.maximum(2 * area, 1e-300)[:, None]
    height = np.einsum("ij,ij->i", normal, triangles[:, 0])
    _, group = np.unique(np.round(np.c_[normal * 1e2, height * 1e5]), axis=0, return_inverse=True)
    face = group.ravel() == np.bincount(group.ravel(), area).argmax()
    mean = (normal[face] * area[face, None]).sum(0)
    return mean / np.linalg.norm(mean), triangles[face].reshape(-1, 3)


def depth_below(points, direction, triangles):
    """Distance from each point to the farthest crossing of the surface along ``direction``, -inf without one."""
    first, second = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    turned = np.cross(direction, second)
    det = np.einsum("ij,ij->i", first, turned)
    good = np.abs(det) > 1e-12 * np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    first, second, turned, det, origin = (a[good] for a in (first, second, turned, det, triangles[:, 0]))
    found = np.empty(len(points))
    for k, point in enumerate(points):
        offset = point - origin
        u = np.einsum("ij,ij->i", offset, turned) / det
        across = np.cross(offset, first)
        v = across @ direction / det
        hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        found[k] = np.max(np.einsum("ij,ij->i", across, second)[hit] / det[hit], initial=-np.inf)
    return found


def pad_mesh(pad):
    """Points and tets of a pad with its lowest point at z = 0, its bonded vertices, and the center, rotation and half
    extents of its bonded face; the face is level for a slab, and tilted about y under an elastomer whose pressed middle
    is level."""
    layers = int(pad["layers"])
    if pad.get("kind", "slab") == "slab":
        points, tets = gel_slab(pad, layers)
        points = points * [1.0, -1.0, -1.0]  # half a turn about x
        thickness = float(pad["thickness_m"])
        half = np.abs(points[:, :2]).max(0)
        return SimpleNamespace(
            points=points, tets=tets, bonded=points[:, 2] > thickness - 1e-9, center=np.array([0.0, 0.0, thickness]),
            turn=np.eye(3), half=half,
        )  # fmt: skip
    if pad["kind"] != "elastomer":
        raise ValueError(f"Unknown pad {pad['kind']!r}")
    triangles = surface_mesh(pad["mesh"], pad["mesh_sha256"])
    normal, corners = flat_face(triangles)
    along = np.cross([1.0, 0.0, 0.0], normal)  # the mesh is symmetric about its plane x = 0
    axes = np.stack([along / np.linalg.norm(along), np.cross(normal, along / np.linalg.norm(along)), normal])
    local = corners @ axes.T
    middle = (local.min(0) + local.max(0)) / 2
    half = [float(pad["half_length_m"]), float(pad["half_width_m"])]
    lines = [np.linspace(-h, h, 2 * max(int(round(h / float(pad["cell_m"]))), 1) + 1) for h in half]
    points, tets = lattice(*lines, np.linspace(-1.0, 0.0, layers + 1))
    columns = points.reshape(-1, layers + 1, 3)
    starts = np.c_[columns[:, 0, :2], np.zeros(len(columns))] + middle
    depth = depth_below(starts @ axes, -normal, triangles)
    if not depth.min() >= float(pad["min_thickness_m"]):
        raise ValueError(f"The elastomer is {depth.min():.3g} m thick at the edge of the pad")
    points[:, 2] *= np.repeat(depth, layers + 1)
    # Level the free face where it is pressed: its slope along x in the middle of the pad.
    free = columns[:, 0]
    near = np.abs(free[:, :2] / half).max(1) <= 0.5
    slope = np.polyfit(free[near, 0], free[near, 2], 1)[0]
    c, s = np.array([1.0, slope]) / np.hypot(1.0, slope)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    points = points @ turn.T
    shift = np.array([-points[:, 0].mean(), 0.0, -points[:, 2].min()])
    bonded = np.tile(np.arange(layers + 1) == layers, len(columns))
    return SimpleNamespace(
        points=points + shift, tets=tets, bonded=bonded, center=shift, turn=turn, half=np.array(half)
    )


def pad_of(recipe, spec):
    """The pad of a variant: that of the recipe with the variant's own entries."""
    return dict(recipe["pad"], **spec.get("pad", {}))


def hinge_height(finger, pad):
    """Height [m] of the hinge above the lowest point of the pad; its axis passes over the middle of the bonded face."""
    return float(pad.center[2]) + float(finger["hinge_height_m"])


def link_box(finger, pad):
    """Half extents, center in the frame of the last link and rotation of the box whose lowest face is the bonded one."""
    half = np.array([*pad.half, float(finger["link_half_height_m"])])
    center = pad.turn @ [0.0, 0.0, half[2]] + pad.center - [0.0, 0.0, hinge_height(finger, pad)]
    return half, center, pad.turn


def bar_mesh(radius, half_length, segments=96):
    """Closed round bar along y with its highest line at z = 0."""
    angle = 2 * np.pi * np.arange(segments) / segments
    ring = np.stack([radius * np.sin(angle), np.zeros(segments), radius * np.cos(angle) - radius], 1)
    ends = [[0.0, -half_length, -radius], [0.0, half_length, -radius]]
    side = np.array([0.0, half_length, 0.0])
    points = np.concatenate([ring - side, ring + side, ends])
    low = np.arange(segments)
    high, after = low + segments, np.roll(low, -1)
    faces = [np.stack([low, high, after], 1), np.stack([after, high, after + segments], 1)]
    faces += [np.stack([np.full(segments, 2 * segments), low, after], 1)]
    faces += [np.stack([np.full(segments, 2 * segments + 1), after + segments, high], 1)]
    return points, np.concatenate(faces)


def readout(solver, state, tet=0):
    """The surface field of a pad where it is touched, for the judge: the arrays of ``read_surface_field``, the vertices
    of each point's triangle from the nearest one on, and the force and the size of its normal part [N] that the captured
    contacts put on the same points."""
    field = solver.read_surface_field(state, tet)
    names = ["contact_identity", "contact_source", "contact_normal_force", "contact_wrench"]
    found = inspection.capture(solver, state, names)["arrays"]
    mine, every = found["contact_source"] == -1, solver._contact._batch.all_samples
    identity = found["contact_identity"][mine].astype(np.int64)
    first = np.full(int(solver.model.tri_count), -1)
    first[field.triangles.numpy()] = 3 * np.arange(len(field.triangles))
    begin = first[every.faces.numpy()[identity]]
    point = (begin + every.slots.numpy()[identity] % 3)[begin >= 0]
    force = found["contact_wrench"][mine, 0, :3].astype(float)[begin >= 0]
    captured, normal = np.zeros((len(field.position), 3)), np.zeros(len(field.position))
    np.add.at(captured, point, force)
    np.add.at(normal, point, found["contact_normal_force"][mine].astype(float)[begin >= 0])
    touched = np.flatnonzero((field.contact_state.numpy() != 0) | captured.any(1))
    names = ("position", "normal", "area", "displacement", "normal_traction", "shear_traction", "contact_state")
    values = {name: getattr(field, name).numpy()[touched] for name in names}
    values |= {name: getattr(field, name).numpy()[0] for name in ("force", "moment", "bond_force", "bond_moment")}
    values |= {"body": np.int64(field.body), "captured": captured[touched], "captured_normal": normal[touched]}
    corners = solver.model.tri_indices.numpy()[field.triangles.numpy()][touched // 3].astype(np.int64)
    values["corners"] = np.take_along_axis(corners, (touched[:, None] + np.arange(3)) % 3, axis=1)
    return {f"field_{name}": value for name, value in values.items()}


class FingerScene:
    """Own the Model, solver, state and control of one finger."""

    def __init__(self, recipe, variant, features, *, device, precision, use_cuda_graph, pcg_mode="production"):
        spec, settings = recipe["variants"][variant], recipe["solver"]
        self.schedule, self.finger = recipe["schedule"], recipe["finger"]
        self.dt, self.gap, self.steps = 1.0 / float(recipe["steps_per_second"]), float(recipe["start_gap_m"]), 0
        options = feature_options(features, spec, stiffness=float(spec["contact_stiffness_pa_m"]))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
        material = pad_of(recipe, spec)
        self.pad = pad_mesh(material)
        self._add_pad(builder, material)
        self._add_finger(builder)
        self.object_shape = self._add_object(builder, spec["object"], device)
        self.model = builder.finalize(device=device)
        if spec["object"]["kind"] == "bar":
            options["smooth_sdf"] = build_smooth_sdf(self.model)
        self.attached = bool(features.get("attachment"))
        if self.attached:
            options["tet_attachment"] = [{"body": self.tip, "particles": np.flatnonzero(self.pad.bonded).tolist()}]
        _supported(options)
        self.solver = SolverMonolithic(
            self.model,
            friction_velocity_scale=float(settings["friction_velocity_scale"]),
            friction_coefficient=float(spec["friction_coefficient"]),
            normal_smoothing=float(settings["normal_smoothing_m"]),
            newton_max_iterations=int(settings["newton_max_iterations"]),
            linear_max_iterations=int(settings["linear_max_iterations"]),
            material_model="smith_log_stabilized",
            publish_policy="current_iterate",
            pcg_mode=SolverMonolithic.PCGMode(pcg_mode),
            use_cuda_graph=use_cuda_graph,
            precision=SolverMonolithic.Precision(precision),
            tet_rest_density=wp.full(
                self.model.tet_count, float(material["density_kg_m3"]), dtype=float, device=self.model.device
            ),
            joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
            **options,
        )
        self.state = self.solver.create_state(dt=self.dt)
        self.control = self.solver.create_control()
        self._velocities = [wp.clone(getattr(self.state, name)) for name in ("joint_qd", "body_qd", "particle_qd")]

    def _add_pad(self, builder, pad):
        points, tets = self.pad.points, self.pad.tets
        density = float(pad["density_kg_m3"])
        mu, lam = lame(float(pad["young_pa"]), float(pad["poisson"]))
        builder.add_soft_mesh(
            pos=(0, 0, self.gap),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0, 0, 0),
            vertices=points.tolist(),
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
        builder.particle_mass[:] = mass.tolist()

    def _add_finger(self, builder):
        finger = self.finger
        shape = newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0)
        hinge = wp.transform(wp.vec3(0.0, 0.0, self.gap + hinge_height(finger, self.pad)), wp.quat_identity())
        mass, inertia = float(finger["link_mass_kg"]), wp.diag(wp.vec3(float(finger["link_inertia_kg_m2"])))
        cross, lift, self.tip = (builder.add_link(xform=hinge, mass=mass, inertia=inertia) for _ in range(3))
        builder.default_joint_cfg.limit_ke = builder.default_joint_cfg.limit_kd = 0.0
        drive = newton.JointTargetMode.POSITION_VELOCITY
        joints = [
            builder.add_joint_prismatic(
                -1, cross, parent_xform=hinge, axis=(1, 0, 0), actuator_mode=drive, armature=0.0, friction=0.0,
                target_ke=float(finger["slide_ke_n_m"]), target_kd=float(finger["slide_kd_n_s_m"]),
            ),
            builder.add_joint_prismatic(cross, lift, axis=(0, 0, 1), armature=0.0, friction=0.0),
            builder.add_joint_revolute(
                lift, self.tip, axis=(0, 1, 0), actuator_mode=drive, armature=0.0, friction=0.0,
                target_ke=float(finger["hinge_ke_n_m"]), target_kd=float(finger["hinge_kd_n_m_s"]),
            ),
        ]  # fmt: skip
        builder.add_articulation(joints)
        half, center, turn = link_box(finger, self.pad)
        at = wp.transform(wp.vec3(*center), wp.quat_from_matrix(wp.mat33(*turn.ravel())))
        self.link_shape = builder.add_shape_box(self.tip, xform=at, hx=half[0], hy=half[1], hz=half[2], cfg=shape)

    def _add_object(self, builder, spec, device):
        shape = newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0)
        self.object_mesh = None
        if spec["kind"] == "bar":
            points, faces = self.object_mesh = bar_mesh(float(spec["radius_m"]), float(spec["half_length_m"]))
            mesh = newton.Mesh(points, faces.ravel(), compute_inertia=False)
            mesh.build_sdf(
                device=device,
                target_voxel_size=float(spec["voxel_m"]),
                narrow_band_range=(-2e-3, 2e-3),
                margin=2e-3,
                texture_format="float32",
            )
            return builder.add_shape_mesh(-1, mesh=mesh, cfg=shape)
        if spec["kind"] != "block":
            raise ValueError(f"Unknown object {spec['kind']!r}")
        half = [float(v) for v in spec["half_extents_m"]]
        at = wp.transform(wp.vec3(0.0, 0.0, -half[2]), wp.quat_identity())
        return builder.add_shape_box(-1, xform=at, hx=half[0], hy=half[1], hz=half[2], cfg=shape)

    @property
    def planned_steps(self):
        return planned_steps(self.schedule)

    def stored_steps(self, stride, requested):
        return frame_steps(self.schedule, stride, requested)

    def scheduled_load(self, step):
        return scheduled_load(self.schedule, step)

    def step(self):
        number = self.steps + 1
        self.control.joint_f.assign([0.0, -self.scheduled_load(number), 0.0])
        self.control.joint_target_q.assign([scheduled_slide(self.schedule, number, self.dt), 0.0, 0.0])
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
            if wrenches["body"] != (self.tip,):
                raise ValueError(f"The solver bonded the pad to bodies {wrenches['body']}, not to {self.tip}")
            attached[self.solver._attachment.bonds.particles] = True
        scale, at = model.shape_scale.numpy().astype(float), model.shape_transform.numpy().astype(float)
        mesh = (
            {}
            if self.object_mesh is None
            else dict(zip(("object_points", "object_faces"), self.object_mesh, strict=True))
        )
        return mesh | {
            "dt": np.asarray([self.dt]),
            "start_gap": np.asarray([self.gap]),
            "rest_positions": model.particle_q.numpy().astype(float),
            "particle_mass": model.particle_mass.numpy().astype(float),
            "tet_indices": model.tet_indices.numpy().astype(np.int64),
            "tet_mu": materials[:, 0],
            "tet_lambda": materials[:, 1],
            "fixed": attached,
            "tip": np.asarray([self.tip]),
            "object_shape": np.asarray([self.object_shape]),
            "object_scale": scale[self.object_shape],
            "object_transform": at[self.object_shape],
            "link_scale": scale[self.link_shape],
            "link_transform": at[self.link_shape],
            "body_q": model.body_q.numpy().astype(float),
            "body_mass": model.body_mass.numpy().astype(float),
            "body_inertia": model.body_inertia.numpy().astype(float),
            "target_ke": model.joint_target_ke.numpy().astype(float),
            "target_kd": model.joint_target_kd.numpy().astype(float),
        }

    def frame(self, step):
        state = self.state
        wrench = np.zeros(6)
        if self.attached:
            found = self.solver.get_attachment_wrenches(state)
            wrench = np.concatenate([found["force"][0], found["moment"][0]]).astype(float)
        joint, body, particle = (a.numpy().astype(float) for a in self._velocities)
        return {
            "step": np.int64(step),
            "joint_q": state.joint_q.numpy().astype(float).copy(),
            "joint_qd": state.joint_qd.numpy().astype(float).copy(),
            "joint_qd_before": joint,
            "body_q": state.body_q.numpy().astype(float).copy(),
            "body_qd": state.body_qd.numpy().astype(float).copy(),
            "body_qd_before": body,
            "x": state.particle_q.numpy().copy(),
            "xd": state.particle_qd.numpy().astype(float).copy(),
            "xd_before": particle,
            "contact_force": self.solver.get_contact_forces(state).particle_force.astype(float).copy(),
            "wrench": wrench,
        }

    def record(self, forces):
        """Per-step values of the row; ``bond_deviation_m`` is how far the step left a bonded vertex from its place."""
        total = np.asarray(forces.particle_force, dtype=float).sum(axis=0)
        row = {"contact_force_n": total.tolist(), "joint_q": self.state.joint_q.numpy().astype(float).tolist()}
        if self.attached:
            row["bond_deviation_m"] = float(self.solver.last_stats.variational["tet_attachment_deviation"])
        return row

    def samples(self, step, stored):
        """Active contact samples between the pad and the object at the stored steps: forces [N], gap and point [m];
        with them the surface field of the pad (``readout``)."""
        if step not in stored:
            return None
        names = ["contact_identity", "contact_source", "contact_target"]
        names += ["contact_normal_force", "contact_wrench", "contact_gap"]
        arrays = inspection.capture(self.solver, self.state, names)["arrays"]
        mine = (arrays["contact_source"] == -1) & (arrays["contact_target"] == self.object_shape)
        every, identity = self.solver._contact._batch.all_samples, arrays["contact_identity"][mine].astype(np.int64)
        corners = self.solver._contact.triangles.numpy()[every.faces.numpy()[identity]]
        weights = np.full((len(identity), 3), 1.0 / 6.0)
        weights[np.arange(len(identity)), every.slots.numpy()[identity] % 3] = 2.0 / 3.0
        return readout(self.solver, self.state) | {
            "point": np.einsum("ij,ijk->ik", weights, self.state.particle_q.numpy().astype(float)[corners]),
            "normal_force": arrays["contact_normal_force"][mine].astype(float),
            "force": arrays["contact_wrench"][mine, 0, :3].astype(float),
            "gap": arrays["contact_gap"][mine].astype(float),
        }
