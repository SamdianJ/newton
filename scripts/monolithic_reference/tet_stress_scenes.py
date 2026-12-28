# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Scene builders for the tet stress cases: twisting beam, armadillo and the benchmark matrix.

Each builder returns a :class:`TetStressScene` that owns one Model, one ``SolverMonolithic`` and its
state. Fixed vertices have zero mass; the solver holds them at their Model positions. A static pose
(a twisted beam end, displaced armadillo hands) is therefore set through the Model positions while the
rest shape stays in the tet poses. A moving boundary (E1, E2) is driven through the solver's tet control
``control._monolithic_tet.target_position``, which the scene creates; ``beam_targets`` and
``armadillo_targets`` give the scheduled positions.
"""

from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

BEAM_SIZE = (0.5, 0.05, 0.05)
"""Twisting beam size [m]: the frozen tet cantilever cross-section and length."""


def lame(young, poisson):
    """Return the Lame parameters (mu, lambda) [Pa] of an isotropic material."""
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    return mu, lam


def tet_volumes(points, tets):
    """Return the signed volume [m^3] of every tet."""
    p = np.asarray(points, dtype=float)[np.asarray(tets)]
    return np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0


def twist_about_x(points, angles, center):
    """Rotate each point about the x-parallel axis through ``center`` (y, z) by its angle [rad]."""
    p = np.array(points, dtype=float)
    c, s = np.cos(angles), np.sin(angles)
    y, z = p[:, 1] - center[0], p[:, 2] - center[1]
    p[:, 1], p[:, 2] = center[0] + c * y - s * z, center[1] + s * y + c * z
    return p


class TetStressScene:
    """Own one tet scene: Model, solver, state and control.

    ``start`` gives the Model positions (fixed vertices stay there unless the tet control moves them); the
    builder's tet poses keep the rest shape. Masses are the consistent-mass row sums, as in
    ``tet_benchmarks.TetBenchmark``.
    """

    def __init__(
        self,
        builder,
        start,
        fixed,
        *,
        density,
        dt,
        precision="fp32",
        device="cuda:0",
        use_cuda_graph=True,
        pcg_mode="production",
        newton_max_iterations=50,
        linear_max_iterations=1000,
        material_model="smith_log_stabilized",
        publish_policy="current_iterate",
        solver_options=None,
    ):
        rest = np.asarray(builder.particle_q, dtype=float)
        fixed = np.asarray(fixed, dtype=bool)
        start = np.asarray(start, dtype=float)
        if start.shape != rest.shape or fixed.shape != (len(rest),):
            raise ValueError(f"start {start.shape} and fixed {fixed.shape} must match {len(rest)} particles")
        tets = np.asarray(builder.tet_indices, dtype=np.int64)
        volume = tet_volumes(rest, tets)
        if np.any(volume <= 0):
            raise ValueError(f"{int((volume <= 0).sum())} tets have non-positive rest volume")
        mass = np.zeros(len(rest))
        np.add.at(mass, tets.ravel(), np.repeat(density * volume / 4.0, 4))
        for i, x in enumerate(start):
            builder.particle_q[i] = wp.vec3(*x)
            builder.particle_mass[i] = 0.0 if fixed[i] else float(mass[i])
        self.rest, self.start, self.fixed, self.tets, self.dt = rest, start, fixed, tets, float(dt)
        self.density = float(density)
        self.model = builder.finalize(device=device)
        self.solver = SolverMonolithic(
            self.model,
            friction_velocity_scale=0.01,
            material_model=material_model,
            mass_mode="consistent",
            tet_rest_density=wp.full(self.model.tet_count, density, dtype=float, device=self.model.device),
            publish_policy=publish_policy,
            newton_max_iterations=newton_max_iterations,
            linear_max_iterations=linear_max_iterations,
            pcg_mode=SolverMonolithic.PCGMode(pcg_mode),
            use_cuda_graph=use_cuda_graph,
            precision=SolverMonolithic.Precision(precision),
            **(solver_options or {}),
        )
        self.state = self.solver.create_state(dt=self.dt, source=self.model.state())
        self.control = self.solver.create_control()
        self.steps = 0

    def set_targets(self, targets):
        """Set the end positions [m] of the fixed vertices for the following steps.

        ``targets`` holds one position per particle; every entry of a free vertex must equal its Model
        position (the solver refuses the step otherwise).
        """
        native = np.float64 if self.solver.precision.value == "fp64" else np.float32
        self.control._monolithic_tet.target_position.assign(np.asarray(targets, dtype=native))

    def step(self):
        """Advance one step and return the solver's step statistics."""
        self.solver.step(self.state, self.state, self.control, dt=self.dt)
        self.steps += 1
        return self.solver.last_stats

    def positions(self):
        """Return native-precision particle positions [m]."""
        return self.state.particle_q.numpy().astype(float)

    def model_positions(self):
        """Return the Model particle positions [m] (the targets of a step that moves nothing)."""
        return self.model.particle_q.numpy().astype(float)


def twisting_beam(
    cells,
    *,
    angle=0.0,
    size=BEAM_SIZE,
    density=1000.0,
    mu=1.0e6,
    lam=0.0,
    particle_radius=0.001,
    dt=0.1,
    **scene_options,
):
    """Build the twisting beam with its x = L end held at ``angle`` [rad] about the beam axis.

    Both end faces are fixed. Interior vertices start on the helix that rotates linearly along the
    beam; the rest shape is the straight beam. ``angle = 0`` is the untwisted beam at rest.
    """
    nx, ny, nz = (int(c) for c in cells)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_soft_grid(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=nx,
        dim_y=ny,
        dim_z=nz,
        cell_x=size[0] / nx,
        cell_y=size[1] / ny,
        cell_z=size[2] / nz,
        density=density,
        k_mu=mu,
        k_lambda=lam,
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=particle_radius,
    )
    rest = np.asarray(builder.particle_q, dtype=float)
    tol = 1e-6 * max(size)
    root, tip = rest[:, 0] < tol, rest[:, 0] > size[0] - tol
    start = twist_about_x(rest, angle * rest[:, 0] / size[0], (0.5 * size[1], 0.5 * size[2]))
    scene = TetStressScene(builder, start, root | tip, density=density, dt=dt, **scene_options)
    scene.root, scene.tip, scene.size, scene.angle = root, tip, tuple(size), float(angle)
    return scene


def beam_targets(scene, angle):
    """Targets [m] of a twisting beam: the x = L face turned by ``angle`` [rad] about the beam axis, every other
    particle at its Model position."""
    out = scene.model_positions()
    center = (0.5 * scene.size[1], 0.5 * scene.size[2])
    out[scene.tip] = twist_about_x(out[scene.tip], np.full(int(scene.tip.sum()), float(angle)), center)
    return out


def load_tet_mesh(path):
    """Load a frozen tet mesh (``vertices`` [m], ``tets``) from an ``.npz`` file."""
    with np.load(Path(path)) as data:
        return np.asarray(data["vertices"], dtype=float), np.asarray(data["tets"], dtype=np.int64)


def soft_mesh_builder(vertices, tets, *, density, mu, lam, gravity, particle_radius=0.001):
    """Return a builder with one soft tet mesh at its given coordinates."""
    builder = newton.ModelBuilder(gravity=gravity)
    builder.add_soft_mesh(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        scale=1.0,
        vel=wp.vec3(0.0),
        vertices=[wp.vec3(*v) for v in vertices],
        indices=np.asarray(tets, dtype=np.int32).ravel().tolist(),
        density=density,
        k_mu=mu,
        k_lambda=lam,
        k_damp=0.0,
        particle_radius=particle_radius,
    )
    return builder


def stiffness_contrast_cube(
    cells, *, ratio, size=0.1, density=1000.0, young=1.0e5, poisson=0.3, dt=0.01, **scene_options
):
    """Build a cube fixed at its base with a stiff central inclusion (Young's modulus times ``ratio``).

    The inclusion is the tets whose centroid lies in the middle third of the cube along every axis.
    """
    n = int(cells)
    mu, lam = lame(young, poisson)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_soft_grid(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        dim_z=n,
        cell_x=size / n,
        cell_y=size / n,
        cell_z=size / n,
        density=density,
        k_mu=mu,
        k_lambda=lam,
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=0.001,
    )
    rest = np.asarray(builder.particle_q, dtype=float)
    tets = np.asarray(builder.tet_indices, dtype=np.int64)
    centroid = rest[tets].mean(axis=1)
    inside = np.all((centroid > size / 3) & (centroid < 2 * size / 3), axis=1)
    for i in np.flatnonzero(inside):
        builder.tet_materials[i] = (mu * ratio, lam * ratio, 0.0)
    fixed = rest[:, 2] < 1e-6 * size
    scene = TetStressScene(builder, rest, fixed, density=density, dt=dt, **scene_options)
    scene.inclusion = inside
    return scene


def incompressible_cube(
    cells, *, poisson, height_factor=1.0, size=0.1, density=1000.0, young=1.0e5, dt=0.01, **scene_options
):
    """Build a cube fixed at its base under gravity with Poisson ratio ``poisson``.

    ``height_factor`` below 1 compresses it (P10d plan D10): every vertex starts at ``height_factor`` times its
    rest height and the top face is fixed there too, so the body settles from a homogeneous axial compression.
    """
    if not 0.0 < float(height_factor) <= 1.0:
        raise ValueError(f"height_factor {height_factor} must be in (0, 1]")
    n = int(cells)
    mu, lam = lame(young, poisson)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_soft_grid(
        pos=wp.vec3(0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=n,
        dim_y=n,
        dim_z=n,
        cell_x=size / n,
        cell_y=size / n,
        cell_z=size / n,
        density=density,
        k_mu=mu,
        k_lambda=lam,
        k_damp=0.0,
        add_surface_mesh_edges=False,
        particle_radius=0.001,
    )
    rest = np.asarray(builder.particle_q, dtype=float)
    fixed, start = rest[:, 2] < 1e-6 * size, rest
    if float(height_factor) != 1.0:
        start = rest.copy()
        start[:, 2] *= float(height_factor)
        fixed = fixed | (rest[:, 2] > size - 1e-6 * size)
    return TetStressScene(builder, start, fixed, density=density, dt=dt, **scene_options)


def armadillo_frame(vertices, *, height):
    """Map raw armadillo coordinates (y up, facing -z) to z up, feet at z = 0, scaled to ``height`` [m]."""
    v = np.asarray(vertices, dtype=float)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    v -= [0.5 * (v[:, 0].min() + v[:, 0].max()), 0.5 * (v[:, 1].min() + v[:, 1].max()), v[:, 2].min()]
    return v * (height / v[:, 2].max())


def armadillo_sets(points, *, feet_fraction=0.04, hand_fraction=0.08):
    """Return the feet (lowest ``feet_fraction`` of the height) and the two hand vertex sets.

    A hand is every vertex in the upper half within ``hand_fraction`` of the arm span from that side's
    extreme x (the feet reach almost as far out as the hands).
    """
    p = np.asarray(points, dtype=float)
    span = p[:, 0].max() - p[:, 0].min()
    low, high = p[:, 2].min(), p[:, 2].max()
    feet = p[:, 2] < low + feet_fraction * (high - low)
    upper = p[:, 2] > 0.5 * (low + high)
    left = upper & (p[:, 0] < p[:, 0].min() + hand_fraction * span)
    right = upper & (p[:, 0] > p[:, 0].max() - hand_fraction * span)
    if (feet & (left | right)).any():
        raise ValueError("feet and hand sets overlap")
    return feet, left, right


def armadillo_stretch(rest, left, right, span_factor, *, shoulder=0.35):
    """Return positions with each hand shifted outward along x and the arm blended smoothly.

    The blend weight rises from 0 at ``shoulder`` x the half span to 1 at the hand set's inner edge
    (smoothstep), only for upper-half vertices; hands get the full shift.
    """
    p = np.array(rest, dtype=float)
    center = 0.5 * (p[:, 0].min() + p[:, 0].max())
    half = 0.5 * (p[:, 0].max() - p[:, 0].min())
    shift = (span_factor - 1.0) * half
    upper = p[:, 2] > 0.5 * (p[:, 2].min() + p[:, 2].max())
    for hand, sign in ((left, -1.0), (right, 1.0)):
        reach = sign * (p[:, 0] - center)
        inner = reach[hand].min()
        u = np.clip((reach - shoulder * half) / (inner - shoulder * half), 0.0, 1.0)
        w = np.where(upper & (sign * (p[:, 0] - center) > 0), u * u * (3.0 - 2.0 * u), 0.0)
        w[hand] = 1.0
        p[:, 0] += sign * shift * w
    return p


def armadillo_targets(scene, span_factor):
    """Targets [m] of the armadillo: each hand shifted rigidly outward along x by (``span_factor`` - 1) x half
    the rest arm span, every other particle at its Model position."""
    out = scene.model_positions()
    shift = (float(span_factor) - 1.0) * 0.5 * (scene.rest[:, 0].max() - scene.rest[:, 0].min())
    out[scene.left, 0] -= shift
    out[scene.right, 0] += shift
    return out


def armadillo(
    mesh,
    *,
    span_factor=1.0,
    height=0.5,
    density=1000.0,
    young=1.0e6,
    poisson=0.3,
    dt=0.01,
    gravity=-9.81,
    feet_fraction=0.04,
    hand_fraction=0.08,
    shoulder=0.35,
    **scene_options,
):
    """Build the armadillo with fixed feet and hands; the hands are held at ``span_factor`` x the arm span.

    ``mesh`` is a frozen ``.npz`` tet mesh. Each hand moves rigidly along x by half the span increase;
    the arms between ``shoulder`` x the half span and the hand start on a smooth blend of that shift
    (``armadillo_stretch``). The fractions select the vertex sets (``armadillo_sets``).
    """
    vertices, tets = load_tet_mesh(mesh)
    points = armadillo_frame(vertices, height=height)
    feet, left, right = armadillo_sets(points, feet_fraction=feet_fraction, hand_fraction=hand_fraction)
    mu, lam = lame(young, poisson)
    builder = soft_mesh_builder(points, tets, density=density, mu=mu, lam=lam, gravity=(0.0, 0.0, gravity))
    rest = np.asarray(builder.particle_q, dtype=float)
    start = armadillo_stretch(rest, left, right, span_factor, shoulder=shoulder)
    scene = TetStressScene(builder, start, feet | left | right, density=density, dt=dt, **scene_options)
    scene.feet, scene.left, scene.right, scene.span_factor = feet, left, right, float(span_factor)
    return scene
