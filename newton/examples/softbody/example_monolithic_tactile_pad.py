# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Monolithic Tactile Pad
#
# A soft gel pad bonded to the tip of a driven finger presses a ball and is
# then dragged over it. Each step reads what the surface of the pad feels:
# pressure, friction and whether a point sticks or slides, in the frame of
# the fingertip. The traction is drawn again above the finger, where nothing
# hides it, 3 mm for 100 kPa: blue where the pad sticks, orange where it
# slides or was touched only in this step.
#
# Command: python -m newton.examples monolithic_tactile_pad
#
###########################################################################

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton
import newton.examples

GRAVITY = 9.81
HALF_WIDTH, THICKNESS = 6.0e-3, 3.0e-3  # of the pad [m]
YOUNG, POISSON, DENSITY = 5.0e5, 0.49, 1000.0  # of the gel [Pa, 1, kg/m^3]
FRICTION, RADIUS = 0.5, 8.0e-3
DRIVE, DAMPING = 2.0e4, 20.0  # of both slides [N/m, N s/m]
ARROW = 3.0e-8  # length of the traction arrows [m/Pa]
PRESS, DRAG = 4.0e-4, 1.2e-3  # travel of the finger [m]
PRESSED, DRAG_FROM = 1 / 3, 1 / 2  # the pad is pressed, and the drag begins, after these shares of the frames


def pad_mesh(cell, layers):
    """Vertices and tets of a flat pad whose pressed face lies at z = 0 and whose bonded face at z = ``THICKNESS``."""
    count = max(round(2 * HALF_WIDTH / cell), 2)
    line, height = np.linspace(-HALF_WIDTH, HALF_WIDTH, count + 1), np.linspace(0.0, THICKNESS, layers + 1)
    points = np.stack(np.meshgrid(line, line, height, indexing="ij"), axis=-1).reshape(-1, 3)
    i, j, k = (a.ravel() for a in np.meshgrid(range(count), range(count), range(layers), indexing="ij"))

    def corner(a, b, c):
        return ((i + a) * (count + 1) + j + b) * (layers + 1) + k + c

    # Six tets around the diagonal of each cell, so that neighboring cells share their face diagonals.
    ways = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0)]
    tets = []
    for n, way in enumerate(ways):
        steps = np.cumsum([[0, 0, 0], *(np.eye(3, dtype=int)[axis] for axis in way)], axis=0)
        ids = np.stack([corner(*step) for step in steps], axis=1)
        tets.append(ids if n < 3 else ids[:, [1, 0, 2, 3]])
    return points, np.concatenate(tets)


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.frame_dt = 1.0 / 240.0
        self.sim_time, self.frame, self.frames = 0.0, 0, args.num_frames

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
        builder.default_joint_cfg.limit_ke = builder.default_joint_cfg.limit_kd = 0.0
        exact = newton.ModelBuilder.ShapeConfig(density=0.0, margin=0.0)
        builder.add_shape_sphere(-1, radius=RADIUS, cfg=exact)

        # The finger: a slide along x and one along z, both with position drives. Its tip lies at the bonded face.
        start = wp.transform(wp.vec3(0.0, 0.0, RADIUS + 2.0e-5 + THICKNESS), wp.quat_identity())
        drives = {"actuator_mode": newton.JointTargetMode.POSITION_VELOCITY, "target_ke": DRIVE, "target_kd": DAMPING}
        arm = builder.add_link(xform=start, mass=0.05, inertia=wp.diag(wp.vec3(1.0e-5)))
        self.tip = builder.add_link(xform=start, mass=0.05, inertia=wp.diag(wp.vec3(1.0e-5)))
        slide = builder.add_joint_prismatic(-1, arm, parent_xform=start, axis=(1, 0, 0), armature=0.0, **drives)
        lift = builder.add_joint_prismatic(arm, self.tip, axis=(0, 0, 1), armature=0.0, **drives)
        builder.add_articulation([slide, lift])
        back = wp.transform(wp.vec3(0.0, 0.0, 2.0e-3), wp.quat_identity())
        builder.add_shape_box(self.tip, xform=back, hx=HALF_WIDTH, hy=HALF_WIDTH, hz=2.0e-3, cfg=exact)

        points, tets = pad_mesh(args.cell, args.layers)
        shear = YOUNG / (2 * (1 + POISSON))
        builder.add_soft_mesh(
            pos=wp.vec3(0.0, 0.0, RADIUS + 2.0e-5),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=points.tolist(),
            indices=tets.ravel().tolist(),
            density=DENSITY,
            k_mu=shear,
            k_lambda=2 * shear * POISSON / (1 - 2 * POISSON),
            k_damp=0.0,
            particle_radius=0.0,
        )
        self.model = builder.finalize(device=args.device)
        device = self.model.device

        self.solver = SolverMonolithic(
            self.model,
            contact_stiffness=1.0e10,  # [Pa/m]: the ball sinks about 10 um in at 0.1 MPa
            alignment_policy="projected",
            friction_coefficient=FRICTION,
            friction_velocity_scale=1.0e-3,
            normal_smoothing=1.0e-6,
            material_model="smith_log_stabilized",
            tet_volume_average=True,
            tet_rest_density=wp.full(self.model.tet_count, DENSITY, dtype=float, device=device),
            tet_attachment=[{"body": self.tip, "particles": np.flatnonzero(points[:, 2] == THICKNESS).tolist()}],
            joint_terms=SolverMonolithic.JointTerms(implicit_pd=True),
            newton_max_iterations=30,
            linear_max_iterations=args.linear_iterations,
            precision=SolverMonolithic.Precision("fp32"),
            pcg_mode=SolverMonolithic.PCGMode("production"),
            use_cuda_graph=device.is_cuda,
        )
        self.state = self.solver.create_state(dt=self.frame_dt)
        self.control = self.solver.create_control()
        self.field = None
        self.history = []

        viewer.set_model(self.model)
        viewer.set_camera(wp.vec3(0.014, -0.034, 0.030), pitch=-25, yaw=112)

    def step(self):
        self.frame += 1
        share = self.frame / self.frames
        pressed = PRESS * min(share / PRESSED, 1.0)
        dragged = DRAG * float(np.clip((share - DRAG_FROM) / (1.0 - DRAG_FROM), 0.0, 1.0))
        self.control.joint_target_q.assign(np.array([dragged, -pressed], dtype=np.float32))
        self.solver.step(self.state, self.state, self.control, dt=self.frame_dt)
        self.sim_time += self.frame_dt
        # The arrays stay on the device and are used again for the next reading.
        self.field = self.solver.read_surface_field(self.state, out=self.field)
        force, state = self.field.force.numpy()[0].astype(float), self.field.contact_state.numpy()
        self.history.append((self.field.converged, *force, int((state == 1).sum()), int((state == 2).sum())))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        if self.field is not None:
            field = self.field
            state = field.contact_state.numpy()
            traction = field.normal_traction.numpy() + field.shear_traction.numpy()
            position = field.position.numpy()
            # Positions and tractions are in the frame of the tip.
            tip = wp.transform(*self.state.body_q.numpy()[self.tip])
            lifted = position + np.array([0.0, 0.0, THICKNESS + 6.0e-3])
            starts = np.array([wp.transform_point(tip, wp.vec3(*p)) for p in lifted])
            arrows = ARROW * np.array([wp.transform_vector(tip, wp.vec3(*v)) for v in traction])
            colors = np.array([(0.5, 0.5, 0.5), (0.1, 0.4, 1.0), (1.0, 0.5, 0.0)])[state]
            shown = (position - field.displacement.numpy())[:, 2] < -0.9 * THICKNESS  # the pressed face, at rest
            starts, ends, colors = (
                wp.array(a[shown].astype(np.float32), dtype=wp.vec3, device=self.model.device)
                for a in (starts, starts + arrows, colors)
            )
            self.viewer.log_points("face", starts, radii=1.0e-4, colors=colors)
            self.viewer.log_lines("traction", starts, ends, colors, width=4.0e-4)
        self.viewer.end_frame()

    def test_final(self):
        """Require convergence, a pad that slides at the friction limit in the end, and forces that balance."""
        history, field = np.array(self.history, dtype=float), self.field
        traction = [a.numpy().astype(float) for a in (field.normal_traction, field.shear_traction)]
        bond = field.bond_force.numpy()[0].astype(float)
        q, qd, target = (
            a.numpy().astype(float) for a in (self.state.joint_q, self.state.joint_qd, self.control.joint_target_q)
        )
        if not all(np.isfinite(a).all() for a in (history, *traction, bond, q, qd)):
            raise ValueError("The field or the state has values that are not finite")
        if not history[:, 0].all():
            raise ValueError(f"{int((history[:, 0] == 0).sum())} steps did not converge")
        felt = history[-1, 1:4]
        if felt[2] < 0.1:
            raise ValueError(f"The pad feels only {felt[2]:.3g} N")

        # The traction that is drawn adds up to the force.
        normal, shear = (field.area.numpy()[:, None] * a for a in traction)
        left = (normal + shear).sum(axis=0) - felt
        if np.linalg.norm(left) > 0.01 * felt[2]:
            raise ValueError(f"The traction adds up to {np.linalg.norm(left):.3g} N less or more than the force")

        # The drag along +x has moved every loaded point to the friction limit, against the drag.
        pressed = np.linalg.norm(normal, axis=1)
        limit = FRICTION * pressed.sum()
        along, total = -shear[:, 0].sum() / limit, np.linalg.norm(shear, axis=1).sum() / limit
        if along < 0.95 or total > 1.02:
            raise ValueError(f"Friction is {total:.3g} of its limit, {along:.3g} against the drag")
        sliding = pressed[field.contact_state.numpy() == 2].sum() / pressed.sum()
        if sliding < 0.9:
            raise ValueError(f"Points with only {sliding:.3g} of the normal force slide at the end of the drag")

        # The finger hardly accelerates: its drives carry what the pad feels, and so does the bond, up to the weights.
        gel = float(self.model.particle_mass.numpy().sum())
        drive = DRIVE * (target - q) - DAMPING * qd
        weight = GRAVITY * (float(self.model.body_mass.numpy()[self.tip]) + gel)
        left = np.array([drive[0] + felt[0], drive[1] + felt[2] - weight])
        if np.linalg.norm(left) > 0.02 * felt[2]:
            raise ValueError(f"The drives carry {np.linalg.norm(left):.3g} N less or more than the pad feels")
        left = felt - np.array([0.0, 0.0, GRAVITY * gel]) - bond
        if np.linalg.norm(left) > 0.01 * felt[2]:
            raise ValueError(f"The bond carries {np.linalg.norm(left):.3g} N less or more than the pad feels")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.add_argument("--cell", type=float, default=1.0e-3, help="Edge length of the pad's cells [m].")
        parser.add_argument("--layers", type=int, default=4, help="Cells through the thickness of the pad.")
        parser.add_argument("--linear-iterations", type=int, default=1000, help="Linear iterations per Newton step.")
        parser.set_defaults(num_frames=120)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
