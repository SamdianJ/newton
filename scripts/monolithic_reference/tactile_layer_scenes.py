# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Press scenes of the tactile layer: a rigid indenter on a slide against a bonded gel slab or a rigid plane.

The indenter (a ball or a flat punch) has one prismatic degree of freedom along z, no gravity and no friction, and is
pushed down by a prescribed joint force. A variant of the recipe names the target, the material, the loads and the
*features*: solver options that the acceptance run needs and a negative control leaves out.
"""

import inspect
import itertools
from types import SimpleNamespace

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf, inspection

import newton

from .tet_stress_scenes import lame, tet_volumes

FEATURES = ("volume_average", "projected_area", "stiffness_table", "attachment", "friction")


def slab_lines(cell, fine_half_width, growth, half_width):
    """Symmetric mesh lines [m]: constant ``cell`` inside, growing by ``growth`` until ``half_width`` is covered."""
    half = list(np.arange(int(round(fine_half_width / cell)) + 1) * cell)
    step = cell
    while half[-1] < half_width:
        step *= growth
        half.append(half[-1] + step)
    half = np.array(half)
    return np.r_[-half[:0:-1], half]


def gel_slab(gel, layers):
    """Points and tets (six per cell) of the slab; its bonded face is z = -thickness, its free face z = 0."""
    x = slab_lines(gel["cell_m"], gel["fine_half_width_m"], gel["growth"], gel["half_width_m"])
    return lattice(x, x, np.linspace(-gel["thickness_m"], 0, layers + 1))


def lattice(x, y, z):
    """Points (x varies slowest) and tets (six per cell) of a box with the given ascending mesh lines."""
    points = np.array(list(itertools.product(x, y, z)))
    ids = np.arange(len(points)).reshape(len(x), len(y), len(z))
    corner = np.stack(np.meshgrid(*(np.arange(n - 1) for n in ids.shape), indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for order in itertools.permutations(range(3)):
        at, path = corner.copy(), [ids[tuple(corner.T)]]
        for axis in order:
            at[:, axis] += 1
            path.append(ids[tuple(at.T)])
        if order in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):
            path[0], path[1] = path[1], path[0]
        tets.append(np.stack(path, 1))
    return points, np.stack(tets, 1).reshape(-1, 4)


def punch_mesh(radius, fillet, *, height=4e-3, size=2.5e-4, segments=128):
    """Closed surface of a flat punch with its lowest face at z = 0; the wall is finest beside the edge."""
    flat = np.linspace(0, radius - fillet, int(np.ceil((radius - fillet) / size)) + 1)
    profile = [(r, 0.0) for r in flat]
    if fillet > 0:
        turn = np.linspace(0, np.pi / 2, 9)[1:]
        profile += [(radius - fillet + fillet * np.sin(a), fillet - fillet * np.cos(a)) for a in turn]
    step, z = size / 5, fillet
    while z < height:
        z = min(z + step, height)
        profile.append((radius, z))
        step *= 1.3
    profile = np.array(profile)
    angle = 2 * np.pi * np.arange(segments) / segments
    rings = profile[1:, None, :1] * np.stack([np.cos(angle), np.sin(angle)], -1)[None]
    rings = np.concatenate([rings, np.broadcast_to(profile[1:, None, 1:], (*rings.shape[:2], 1))], -1)
    points = np.concatenate([[[0.0, 0.0, 0.0]], rings.reshape(-1, 3), [[0.0, 0.0, height]]])

    def ring(k):
        return 1 + segments * k + np.arange(segments)

    def after(ids):
        return np.roll(ids, -1)

    faces = [np.stack([np.zeros(segments, int), after(ring(0)), ring(0)], 1)]
    for k in range(len(rings) - 1):
        low, high = ring(k), ring(k + 1)
        faces += [np.stack([low, after(low), after(high)], 1), np.stack([low, after(high), high], 1)]
    top = ring(len(rings) - 1)
    faces.append(np.stack([np.full(segments, len(points) - 1), top, after(top)], 1))
    return points, np.concatenate(faces)


def feature_options(features, variant, *, stiffness):
    """Solver options of the enabled ``features`` of a variant; the scene itself adds those of ``attachment``."""
    unknown = sorted(set(features) - set(FEATURES))
    if unknown:
        raise ValueError(f"Unknown tactile features {unknown}; known: {list(FEATURES)}")
    options = {"contact_stiffness": stiffness}
    if features.get("volume_average"):
        options["tet_volume_average"] = True
    if features.get("projected_area"):
        options["alignment_policy"] = "projected"
    if variant.get("stiffness_table"):
        # The variant gives the gel its own stiffness; without the feature every pair keeps the default.
        default = float(variant["stiffness_table"]["default_pa_m"])
        options["contact_stiffness"] = default
        if features.get("stiffness_table"):
            options["contact_stiffness"] = {"default": default, "sides": {("tet", 0): stiffness}}
    return options


def _supported(options):
    """Refuse an option this solver does not have, instead of an unspecific TypeError."""
    missing = sorted(set(options) - set(inspect.signature(SolverMonolithic.__init__).parameters))
    if missing:
        raise ValueError(f"SolverMonolithic of this source has no option {missing}; run with --without to leave it out")


class PressScene:
    """Own the Model, solver, state and control of one press."""

    def __init__(self, recipe, variant, features, *, device, precision, use_cuda_graph, pcg_mode="production"):
        spec, settings = recipe["variants"][variant], recipe["solver"]
        indenter = dict(recipe["indenter"], **spec.get("indenter", {}))
        self.target, self.loads = spec.get("target", "gel"), [float(v) for v in spec["loads_n"]]
        self.dt, self.gap = 1.0 / float(recipe["steps_per_second"]), float(recipe["start_gap_m"])
        self.ramp, self.hold, self.steps = int(recipe["ramp_steps"]), int(recipe["hold_steps"]), 0
        if self.target not in ("gel", "plane"):
            raise ValueError(f"Unknown target {self.target!r} of variant {variant}")
        options = feature_options(features, spec, stiffness=float(spec["contact_stiffness_pa_m"]))
        _supported(options)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        self.gel = None
        if self.target == "gel":
            self.gel = self._add_gel(builder, recipe["gel"], spec)
            options["tet_rest_density"] = None
        else:
            builder.add_shape_plane(body=-1, plane=(0.0, 0.0, 1.0, 0.0), width=0.0, length=0.0)
        self._add_indenter(builder, indenter, device)
        self.model = builder.finalize(device=device)
        if self.gel is not None:
            density = float(recipe["gel"]["density_kg_m3"])
            options["tet_rest_density"] = wp.full(self.model.tet_count, density, dtype=float, device=self.model.device)
        if self.target == "gel" and indenter["kind"] == "punch":
            options["smooth_sdf"] = build_smooth_sdf(self.model)
        self.solver = SolverMonolithic(
            self.model,
            friction_velocity_scale=float(settings["friction_velocity_scale"]),
            friction_coefficient=0.0,
            normal_smoothing=float(settings["normal_smoothing_m"]),
            newton_max_iterations=int(settings["newton_max_iterations"]),
            linear_max_iterations=int(settings["linear_max_iterations"]),
            material_model="smith_log_stabilized",
            publish_policy="current_iterate",
            pcg_mode=SolverMonolithic.PCGMode(pcg_mode),
            use_cuda_graph=use_cuda_graph,
            precision=SolverMonolithic.Precision(precision),
            **options,
        )
        self.state = self.solver.create_state(dt=self.dt)
        self.control = self.solver.create_control()

    def _add_gel(self, builder, gel, spec):
        points, tets = gel_slab(gel, int(spec.get("layers", gel["layers"])))
        volume, density = tet_volumes(points, tets), float(gel["density_kg_m3"])
        mu, lam = lame(float(gel["young_pa"]), float(spec["poisson"]))
        builder.add_soft_mesh(
            pos=(0, 0, 0),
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
        fixed = points[:, 2] < -float(gel["thickness_m"]) + 1e-9
        mass = np.zeros(len(points))
        np.add.at(mass, tets.ravel(), np.repeat(density * volume / 4, 4))
        for i, value in enumerate(mass):
            builder.particle_mass[i] = 0.0 if fixed[i] else float(value)
        return SimpleNamespace(points=points, tets=tets, fixed=fixed, mu=mu, lam=lam, density=density)

    def _add_indenter(self, builder, indenter, device):
        shape = newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0)
        lowest = float(indenter["radius_m"]) if indenter["kind"] == "ball" else 0.0
        at = wp.transform(wp.vec3(0, 0, lowest + self.gap), wp.quat_identity())
        body = builder.add_link(xform=at, mass=float(indenter["mass_kg"]), inertia=wp.diag(wp.vec3(4e-6)))
        self.indenter_points = self.indenter_faces = None
        if indenter["kind"] == "ball":
            builder.add_shape_sphere(body, radius=float(indenter["radius_m"]), cfg=shape)
        elif indenter["kind"] == "punch":
            points, faces = punch_mesh(float(indenter["radius_m"]), float(indenter["fillet_m"]))
            mesh = newton.Mesh(points, faces.ravel(), compute_inertia=False)
            if self.target == "gel":
                mesh.build_sdf(
                    device=device,
                    target_voxel_size=float(indenter["voxel_m"]),
                    narrow_band_range=(-2e-3, 2e-3),
                    margin=2e-3,
                    texture_format="float32",
                )
            builder.add_shape_mesh(body, mesh=mesh, cfg=shape)
            self.indenter_points, self.indenter_faces = points, faces
        else:
            raise ValueError(f"Unknown indenter {indenter['kind']!r}")
        joint = builder.add_joint_prismatic(
            -1, body, axis=(0, 0, 1), parent_xform=at, armature=0.0, friction=0.0, limit_ke=0.0, limit_kd=0.0
        )
        builder.add_articulation([joint])

    @property
    def planned_steps(self):
        return len(self.loads) * (self.ramp + self.hold)

    def scheduled_load(self, step):
        """Load [N] of 1-based ``step``: a linear ramp from the previous level, then a hold."""
        return scheduled_load(self.loads, self.ramp, self.hold, step)

    def step(self):
        self.control.joint_f.assign([-self.scheduled_load(self.steps + 1)])
        try:
            self.solver.step(self.state, self.state, self.control, dt=self.dt)
        finally:
            self.steps += 1

    def stored_steps(self, stride, requested):
        return frame_steps(self.ramp, self.hold, len(self.loads), stride, requested)

    def topology(self):
        """Static arrays the judge recomputes everything from, read back from the Model."""
        arrays = {"dt": np.asarray([self.dt]), "start_gap": np.asarray([self.gap])}
        if self.gel is not None:
            materials, mass = self.model.tet_materials.numpy().astype(float), self.model.particle_mass.numpy()
            arrays.update(
                rest_positions=self.model.particle_q.numpy().astype(float),
                particle_mass=mass.astype(float),
                tet_indices=self.model.tet_indices.numpy().astype(np.int64),
                tet_mu=materials[:, 0],
                tet_lambda=materials[:, 1],
                fixed=mass == 0,
            )
        if self.indenter_points is not None:
            arrays.update(indenter_points=self.indenter_points, indenter_faces=self.indenter_faces)
        return arrays

    def frame(self, step):
        record = {
            "step": np.int64(step),
            "joint_q": self.state.joint_q.numpy().astype(float).copy(),
            "joint_qd": self.state.joint_qd.numpy().astype(float).copy(),
        }
        if self.gel is not None:
            record["x"] = self.state.particle_q.numpy().copy()
        return record

    def record(self, forces):
        """Per-step values of the row."""
        return {"contact_force_n": float(forces.joint_force[0]), "slide_m": float(self.state.joint_q.numpy()[0])}

    def samples(self, step, stored):
        """At the end of a hold on the plane, the active shape contact samples: normal force [N] and the outward surface
        normal in the body frame."""
        if self.target != "plane" or step % (self.ramp + self.hold):
            return None
        names = ["contact_identity", "contact_source", "contact_normal_force", "contact_gap"]
        arrays = inspection.capture(self.solver, self.state, names)["arrays"]
        identity = arrays["contact_identity"].astype(np.int64)
        normals = self.solver._contact._batch.all_samples.normals.numpy()[identity]
        return {
            "source_body": self.model.shape_body.numpy()[arrays["contact_source"]],
            "normal_force": arrays["contact_normal_force"].astype(float),
            "gap": arrays["contact_gap"].astype(float),
            "normal": normals.astype(float),
        }


def travel(slide, gap):
    """Travel [m] of the indenter past first touch; its lowest point starts ``gap`` above the target at slide 0."""
    return -slide - gap


def scheduled_load(loads, ramp, hold, step):
    """Load [N] of the 1-based ``step`` of a schedule of ramps to each load followed by a hold."""
    level, inside = divmod(step - 1, ramp + hold)
    before = loads[level - 1] if level else 0.0
    return before + (loads[level] - before) * min((inside + 1) / ramp, 1.0)


def frame_steps(ramp, hold, levels, stride, published):
    """Steps of the stored frames up to ``published``: the stride, every phase end and the last step."""
    ends = {level * (ramp + hold) + end for level in range(levels) for end in (ramp, ramp + hold)}
    steps = {0, published} | {s for s in ends if s <= published} | set(range(0, published + 1, stride))
    return sorted(steps)
