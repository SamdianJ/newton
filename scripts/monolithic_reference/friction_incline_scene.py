# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""P9f E2 scene: groups resting on one static incline, each on its own lateral lane.

The incline is a static box whose top face has the normal ``n = (sin t, 0, cos t)``,
so ``d = (cos t, 0, -sin t)`` points downhill. Group kinds:

- ``rigid-static``: a FREE box on the incline;
- ``R-R``: a FREE box on a FREE plate that rests on the incline;
- ``A-static``: a floating-base tree (box base, FIXED child box) on the incline;
- ``tet-shape``: a soft tet block on the incline (several tet groups are separate tet bodies, each with its own
  ``("tet", i)`` friction key).

A recipe case lists its groups in column order and its mode. ``global`` gives
every contact pair the recipe's ``global_mu`` (the trunk behaviour; used as an
X2 bitwise scene). ``material`` reads the Model materials (every shape at zero
friction, no torsional or rolling friction, P9f U16) and sets each touching pair
through ``contact_friction`` overrides: a group body on the incline, a plate on
the incline and its box on the plate, and the tet block on the incline. An R-R
group reports its box relative to its plate, so the plate's own creep does not
enter the box-on-plate measurement.
"""

import numpy as np
import warp as wp

import newton

SLIDE_START_M = -0.35  # downhill coordinate of every group's start, near the uphill end
LANE_PITCH_M = 0.08


def _frames(angle_deg):
    theta = np.radians(angle_deg)
    normal = np.array([np.sin(theta), 0.0, np.cos(theta)])
    downhill = np.array([np.cos(theta), 0.0, -np.sin(theta)])
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(theta))
    return normal, downhill, rotation


def _box_inertia(mass, h):
    h = np.asarray(h, dtype=float) * 2
    return wp.diag(wp.vec3(*(mass * (h[[1, 0, 0]] ** 2 + h[[2, 2, 1]] ** 2) / 12)))


class FrictionInclineScene:
    """Build the E2 model and solver from the recipe and the E2 method section."""

    def __init__(self, recipe, method, *, case, device, precision="fp32", use_cuda_graph=False):
        from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

        spec = recipe["cases"][case]
        mode = spec["mode"]
        if mode not in ("global", "material"):
            raise ValueError(f"E2 case {case}: mode must be 'global' or 'material', got {mode!r}")
        self.recipe, self.dt = recipe, float(recipe["dt_s"])
        self.normal, self.downhill, rotation = _frames(recipe["incline"]["angle_deg"])
        incline = np.asarray(recipe["incline"]["half_extents_m"], dtype=float)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -recipe["gravity_m_per_s2"]))
        cfg = builder.ShapeConfig(density=0.0, margin=0.0)
        if mode == "material":
            cfg = builder.ShapeConfig(density=0.0, margin=0.0, mu=0.0, mu_torsional=0.0, mu_rolling=0.0)
        ground = builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0), rotation), hx=incline[0], hy=incline[1], hz=incline[2], cfg=cfg
        )
        overrides = []

        def pair(a, b, mu):
            overrides.append({"pair": (a, b), "mu": float(mu), "mu_torsional": 0.0, "mu_rolling": 0.0})

        surface = self.normal * incline[2]
        self.surface = surface
        self.tracked = []  # per group: ("body", index) or ("particles", indices)
        # Per group, what touches what: (kind, body or particles, half extents[, carrier, its half extents]).
        self.supports = []
        tets = 0
        by_name = {g["name"]: g for g in recipe["groups"]}
        self.groups = [by_name[name] for name in spec["groups"]]
        lanes = (np.arange(len(self.groups)) - (len(self.groups) - 1) / 2) * LANE_PITCH_M
        for group, lane in zip(self.groups, lanes, strict=True):
            base = surface + self.downhill * SLIDE_START_M + np.array([0.0, lane, 0.0])
            kind, h = group["kind"], group["half_extent_m"]
            if kind == "rigid-static":
                body, shape = self._free_box(
                    builder, base + self.normal * h, rotation, group["mass_kg"], (h, h, h), cfg
                )
                pair(shape, ground, group["mu"])
                self.tracked.append(("body", body))
                self.supports.append(("box", body, (h, h, h)))
            elif kind == "R-R":
                plate = group["plate"]
                ph = np.asarray(plate["half_extents_m"], dtype=float)
                center = base + self.downhill * (ph[0] - h) + self.normal * ph[2]
                carrier, plate_shape = self._free_box(builder, center, rotation, plate["mass_kg"], ph, cfg)
                body, shape = self._free_box(
                    builder, base + self.normal * (2 * ph[2] + h), rotation, group["mass_kg"], (h,) * 3, cfg
                )
                pair(plate_shape, ground, plate["mu"])
                pair(shape, plate_shape, group["mu"])
                self.tracked.append(("relative", (body, carrier)))
                self.supports.append(("stack", body, (h, h, h), carrier, tuple(ph)))
            elif kind == "A-static":
                child = group["child"]
                center = base + self.normal * h
                body = builder.add_link(
                    xform=wp.transform(wp.vec3(*center), rotation),
                    mass=group["mass_kg"],
                    inertia=_box_inertia(group["mass_kg"], (h, h, h)),
                    label=f"{group['name']}_base",
                )
                pair(builder.add_shape_box(body, hx=h, hy=h, hz=h, cfg=cfg), ground, group["mu"])
                ch = child["half_extent_m"]
                top = builder.add_link(
                    xform=wp.transform(wp.vec3(*(center + self.normal * (h + ch))), rotation),
                    mass=child["mass_kg"],
                    inertia=_box_inertia(child["mass_kg"], (ch, ch, ch)),
                    label=f"{group['name']}_child",
                )
                builder.add_shape_box(top, hx=ch, hy=ch, hz=ch, cfg=cfg)
                joints = [
                    builder.add_joint_free(body),
                    builder.add_joint_fixed(
                        body, top, parent_xform=wp.transform(wp.vec3(0.0, 0.0, h + ch), wp.quat_identity())
                    ),
                ]
                builder.add_articulation(joints)
                self.tracked.append(("body", body))
                self.supports.append(("box", body, (h, h, h)))
            elif kind == "tet-shape":
                cells, cell = group["cells"], 2 * h / group["cells"][0]
                young, poisson = group["young_Pa"], group["poisson"]
                corner = base - (np.array(wp.quat_rotate(rotation, wp.vec3(h, h, 0.0))))
                first = len(builder.particle_q)
                builder.add_soft_grid(
                    pos=wp.vec3(*corner),
                    rot=rotation,
                    vel=wp.vec3(0.0),
                    dim_x=cells[0],
                    dim_y=cells[1],
                    dim_z=cells[2],
                    cell_x=cell,
                    cell_y=cell,
                    cell_z=cell,
                    density=group["density_kg_per_m3"],
                    k_mu=young / (2 * (1 + poisson)),
                    k_lambda=young * poisson / ((1 + poisson) * (1 - 2 * poisson)),
                    k_damp=0.0,
                    add_surface_mesh_edges=False,
                    particle_radius=0.0,
                )
                # Tet bodies are numbered by their smallest particle id: the order of the tet groups.
                pair(("tet", tets), ground, group["mu"])
                tets += 1
                self.tracked.append(("particles", np.arange(first, len(builder.particle_q))))
                self.supports.append(("particles", self.tracked[-1][1], None))
            else:
                raise ValueError(f"E2 group {group['name']}: unknown kind {kind!r}")
        self.model = builder.finalize(device=device)
        self.overrides = overrides if mode == "material" else []
        self.solver = SolverMonolithic(
            self.model,
            friction_coefficient=recipe["global_mu"],
            friction_velocity_scale=method["friction_velocity_scale"],
            contact_stiffness=recipe["contact_stiffness"],
            mass_mode="lumped",
            pcg_mode="production",
            use_cuda_graph=use_cuda_graph,
            precision=precision,
            publish_policy=method["publish_policy"],
            **(
                {}
                if method.get("newton_max_iterations") is None
                else {"newton_max_iterations": method["newton_max_iterations"]}
            ),
            **({} if mode == "global" else {"contact_friction": self._material_friction(overrides)}),
        )
        self.state = self.solver.create_state(dt=self.dt)
        self.control = self.solver.create_control()
        self.steps = 0
        self.origin = self.positions()
        body_q = self.state.body_q.numpy().astype(float)
        self.carrier_origin = [body_q[index[1], :3] if kind == "relative" else None for kind, index in self.tracked]

    def _material_friction(self, overrides):
        """Every shape and the tet side at zero friction, so only the listed pairs carry a coefficient."""
        option = {"source": "model", "overrides": overrides}
        if any(group["kind"] == "tet-shape" for group in self.groups):
            option["tet"] = {"mu": 0.0}
        return option

    @staticmethod
    def _free_box(builder, center, rotation, mass, h, cfg):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(*center), rotation), mass=mass, inertia=_box_inertia(mass, h)
        )
        shape = builder.add_shape_box(body, hx=h[0], hy=h[1], hz=h[2], cfg=cfg)
        builder.add_articulation([builder.add_joint_free(body)])
        return body, shape

    def positions(self):
        """Per group: its body origin, its box minus its plate (R-R), or the mean of its particles."""
        body_q = self.state.body_q.numpy().astype(float)
        particles = self.state.particle_q.numpy().astype(float) if self.model.particle_count else None
        out = []
        for kind, index in self.tracked:
            if kind == "body":
                out.append(body_q[index, :3])
            elif kind == "relative":
                out.append(body_q[index[0], :3] - body_q[index[1], :3])
            else:
                out.append(particles[index].mean(axis=0))
        return np.asarray(out)

    def clearance_m(self):
        """Per group: the lowest point of its bodies above the surface each rests on [m], negative when it
        penetrates: box corners above the incline (a tree's base box), an R-R box above its plate's top face and
        the plate above the incline (the smaller), a tet block's particles above the incline.

        Every box shape sits at its body's origin with the body's orientation (as this scene builds them), and the
        plate's top face counts as an infinite plane: a box that tips past the plate's edge (stack_slide,
        P9f-EDGE-01) reads as penetrating it.
        """
        body_q = self.state.body_q.numpy().astype(float)
        particles = self.state.particle_q.numpy().astype(float) if self.model.particle_count else None
        level = self.normal @ self.surface

        def corners(body, h):
            x, y, z, w = body_q[body, 3:7]
            rotation = np.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
            return body_q[body, :3] + (signs * np.asarray(h)) @ rotation.T, rotation

        out = []
        for kind, index, h, *carrier in self.supports:
            if kind == "particles":
                out.append(float(np.min(particles[index] @ self.normal)) - level)
            elif kind == "box":
                out.append(float(np.min(corners(index, h)[0] @ self.normal)) - level)
            else:
                plate, ph = carrier
                plate_corners, rotation = corners(plate, ph)
                up = rotation[:, 2]
                top = up @ body_q[plate, :3] + ph[2]
                out.append(
                    min(
                        float(np.min(corners(index, h)[0] @ up)) - top,
                        float(np.min(plate_corners @ self.normal)) - level,
                    )
                )
        return np.asarray(out)

    def poses(self):
        """Body poses (body_q) and particle positions (empty without particles) for rendering."""
        particles = self.state.particle_q.numpy().copy() if self.model.particle_count else np.zeros((0, 3))
        return self.state.body_q.numpy().copy(), particles

    def downhill_m(self):
        return (self.positions() - self.origin) @ self.downhill

    def carrier_downhill_m(self):
        """Per group: its plate's own downhill displacement (R-R groups); NaN for the other groups."""
        body_q = self.state.body_q.numpy().astype(float)
        out = np.full(len(self.tracked), np.nan)
        for column, (kind, index) in enumerate(self.tracked):
            if kind == "relative":
                out[column] = (body_q[index[1], :3] - self.carrier_origin[column]) @ self.downhill
        return out

    def step(self):
        self.solver.step(self.state, self.state, self.control, dt=self.dt)
        self.steps += 1
