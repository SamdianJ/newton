# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Find the stiffnesses, the bending damping and the air drag of a cloth from tests on strips cut from it (P13).

    python -m scripts.monolithic_reference.cloth_calibration PROBLEM.json --device cuda:0 --precision fp32 \\
        --use-cuda-graph --output NEW_DIR

Three tests, each with a strip cut at ``angle_deg`` from the warp. In the first two it is clamped at one end, with its
free length level:

- ``cantilever``: the reach and the drop of the free end at rest, ``tip_m = [reach, drop]``;
- ``release``: the strip is held straight and let go at time 0; the reach and the drop of its free end at ``times_s``,
  ``tip_m = [[reach, drop], ...]``. ``null`` marks a value that was not read. ``air_mass_kg_m2`` is the mass of the
  air that moves with the strip, per area. A strip of width b that moves broadside in free air carries about
  pi / 4 * 1.2 kg/m^3 * b, a porous one less: 0.02 kg/m^2 at 25 mm, a sixth of a light cloth, and leaving that out
  makes the stiffness found from the release alone 40 % too small. Half of it already costs 18 % and shows in no
  misfit, so a measured release must give the number, 0 if that is meant;
- ``tension``: the strip is pulled flat between two clamps; ``force_N`` for each of ``strains``, the distance of the
  clamps over ``length_m``, less one. The strip stays flat here; a real one may wrinkle. The clamps keep it from
  narrowing, so on the bias it takes a fifth more force than a free one at 0.1 m by 0.04 m. The strains count from
  the length without force: a strip that hung slack by 0.0005 seems 3 % too soft at strains of 0.005, 0.01 and 0.02,
  and a misfit shows it only where the forces are read to better than half a percent.

Pulled strips along the warp, the weft and the bias fix the membrane stiffnesses but for ``membrane.coupling``: a strip
longer than wide narrows, and what it shows is C11 - C12^2 / C22. One more strip, twice as wide as long, shows C11
itself and with it the coupling, as well as the forces are read: at C12^2 = 0.04 C11 C22 the standard error of C12 is
7 % with 1 mN and 21 % with half a percent of the force; at 0.01, as in a stiff weave, 25 % and 64 %, and the second is
refused. A strip four times as wide as long about halves these. Without one the coupling has to be given. Twice the
right value makes C11 and C22 3 % too large at 0.01 and 20 % at 0.09; no misfit shows it.

One more checks the result and takes no part in the search, because a soft sheet can fold in more than one way:

- ``drape``: a square sheet of ``side_m`` lies on a square support of ``support_m`` in its middle, with its sides at
  ``angle_deg`` from the warp and the weft. ``coefficient`` is the drape coefficient: the part of the overhang that
  still covers the floor seen from above, 1 for a plate. The prediction is the mean over ``drape_starts`` runs from
  sheets with different small dents, and ``scatter`` its range. It changes with the cells: 10 and 20 cells on the
  overhang differ by 0.02, as much as 10 % of stiffness.

The problem file (schema ``cloth-calibration/1``, SI) holds the ``tests``, each with ``length_m``, ``width_m``, the
reading error ``sigma_m``, or ``sigma_N`` of a force, and its ``source``; the ``material``, whose values are the start
of the search for the parameters named in ``fit`` and are taken as given for the rest; and the ``numerics``.
``PARAMETERS`` lists the names; ``fixtures/cloth_calibration_v1.json`` and ``cloth_tension_v1.json`` have an example of
each. The time step that brings a sheet to rest, ``settling_step`` in swing times sqrt(L / g) of the overhang L, does
not change where that is, but whether the linear solve gets there: on 20 cells 0.05 takes a tenth of the work of 0.5.
The same goes for ``linear_tolerance``. In single precision strips this soft do not reach 0.001; the solver then tries
every regularization in turn, and one step can take a hundred times as long. With 0.01 the ends of the strips were
within 1 um of those in double precision.

The solver runs every candidate material as its own strips in one model. The search is Levenberg-Marquardt in the
logarithms of the parameters, with parts of the undamped step beside the damped ones, from several starts at once. The
result is refused

- with ``NotIdentifiable`` when the reading errors alone leave a parameter uncertain by more than ``MAX_ERROR``;
- with ``PoorFit`` when the best material misses a test by more than ``MAX_MISFIT`` reading errors: then the cloth does
  something the model does not, a given value is wrong or the reading error is too small;
- with ``CoarseMesh`` when the two meshes of a pulled strip differ by more than ``MAX_MESH_CHANGE`` of its force;
- with ``SearchFailed`` when a start does not end at a minimum.

The standard errors follow from the reading errors and the misfit. They do not know of the error of the cells, nor of
errors in what is given: a free length 0.5 mm off in 80 mm moves the stiffness by 4 % and the damping by 8 % without a
visible misfit, and a wrong ``bending.coupling`` moves the twist stiffness by half its error the other way.

A source ``{"kind": "simulation", "cell_m": h}`` must have cells well below those of the calibration, or the search
would only find the errors of its own mesh again. ``cell_m`` is the finer one if it was extrapolated from two meshes.

What the discretization would otherwise put into the parameters:

- the clamp line lies midway between the last two fixed vertex columns. With the clamp on the last column itself the
  strip bends too easily, and the stiffness found is too large: on 20 cells by 24 % at a load rho g L^3 / B of 18 and by
  10 % at a small one, and the error falls only with the first power of the cell. Midway it is 2 % too small and falls
  with the second;
- strips run on two meshes, ``cells`` along the strip and half as many, and are extrapolated to vanishing cells. On the
  bias the error falls more slowly than with the square, which leaves up to 0.2 % of the drop;
- pulled strips have ``tension_cells``, each of four triangles: with two, the yarns of a strip on the bias cannot turn,
  which on 10 cells makes it 40 % stiffer. The stress is singular at the corners of the clamps, so the error falls with
  the first power of the cell. After the extrapolation 20 cells leave 0.1 % of the force along the warp and the weft and
  up to 1 % on the bias. Cut between them, a cloth with C66 = C11 / 60 is off by 2 % and one with C11 / 450 by 25 %. The
  error was below the change from one mesh to the other in every case tried. ``mesh_change`` of a test is that change;
- the coupling comes from the small difference of two strips and gets fifty times the error of each at
  C12^2 = 0.04 C11 C22: together 1.5 % on 20 cells and 0.6 % on 40. ``mesh_change`` does not see that, so run once more
  with twice the cells to know it;
- releases run with three time steps, ``release_dt_s``, twice and four times that, and are extrapolated to a vanishing
  one: a step h damps about as much as a relaxation time of h.

Writes ``calibration.json``, which ``render_cloth_calibration`` draws: the search from every start, and the readings
against those of the material found. Exit 0 with a result, 1 when the parameters are not identifiable or a step fails.
"""

import argparse
import itertools
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

from .cloth_contact_run import publication
from .feature_verdict import end_identity, run_identity

SCHEMA = "cloth-calibration/1"
#: Name of a parameter: where the material holds it.
PARAMETERS = {
    "membrane.warp": ("membrane_N_m", 0),
    "membrane.weft": ("membrane_N_m", 1),
    "membrane.coupling": ("membrane_N_m", 2),
    "membrane.shear": ("membrane_N_m", 3),
    "bending.warp": ("bending_N_m", 0),
    "bending.weft": ("bending_N_m", 1),
    "bending.coupling": ("bending_N_m", 2),
    "bending.twist": ("bending_N_m", 3),
    "membrane_damping": ("membrane_damping_s", None),
    "bending_damping": ("bending_damping_s", None),
    "air_drag.normal": ("air_drag_kg_m3", 0),
    "air_drag.tangential": ("air_drag_kg_m3", 1),
}
#: The largest root mean square of what a test misses by, in reading errors.
MAX_MISFIT = 3.0
#: The largest change of the force of a pulled strip from one mesh to the other, as a part of it.
MAX_MESH_CHANGE = 0.05
#: The largest strain of a pulled strip: the law is one for small strains, and percents are a likely mistake.
MAX_STRAIN = 0.2
#: The most vertices of pulled strips in one solver, which takes 3 GB on the host to build; more strips take turns.
LARGEST_SCENE = 75000
#: The first three are strips.
KINDS = ("cantilever", "release", "tension", "drape")
STRIPS = KINDS[:3]
#: What a step can end as. One that stops on the way to rest does not enter a reading: the rest takes converged steps.
LABELS = ("CONVERGED", "STOPPED_ACCEPTED", "STOPPED_SETTLING")
#: The largest standard error of the logarithm of a parameter that counts as found.
MAX_ERROR = 0.5
#: Half the interval of the difference quotients, and the largest step of the search, in the logarithm.
DIFFERENCE, LONGEST_STEP = 0.05, np.log(4)
#: The farthest the search may go from a start, in the logarithm.
FARTHEST = np.log(1000)
#: The square of the distance to the minimum, in standard errors, at which the search ends. Less changes nothing that
#: could be known, and the single-precision runs do not resolve it.
CLOSE = 1e-2
#: The relaxation time of a sheet brought to rest, in swing times sqrt(L / g) of the overhang.
SETTLING_TIME = 1.0
#: A simulated source needs cells this many times smaller than those of the calibration.
FINER = 1.5
#: The time step that brings a pulled strip to rest at once, in the times a wave of its least stiffness needs along it.
PULL_STEP = 100.0


class NotIdentifiable(ValueError):
    """The tests leave parameters open."""


class StepFailed(RuntimeError):
    """The solver gave up a step."""


class SearchFailed(RuntimeError):
    """The search did not end at a minimum."""


class PoorFit(ValueError):
    """The best material does not reproduce the tests; ``result`` holds what was found."""

    status = "POOR_FIT"

    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


class CoarseMesh(PoorFit):
    """The forces of the material found still change with the cells."""

    status = "COARSE_MESH"


def cell_size(length, cells):
    """The cell [m] of a strip whose free vertices begin a cell and a half from the clamp line."""
    return length / (cells + 0.5)


def strip_mesh(length, width, cells):
    """Rest points [m] and triangles of a strip clamped at x = 0, and which of its vertices are fixed.

    Two columns are fixed, half a cell before and after the clamp line. The diagonals are parallel: alternating ones
    stiffen the twist of a strip cut on the bias at any cell size.
    """
    cell = cell_size(length, cells)
    x = cell * (np.arange(cells + 2) - 0.5)
    across = max(2, 2 * round(width / cell / 2))
    points = np.array([(a, b, 0.0) for b in np.linspace(-width / 2, width / 2, across + 1) for a in x])
    corners = np.array([j * len(x) + i for j in range(across) for i in range(cells + 1)])
    return points, _split(corners, len(x)), points[:, 0] < cell


def tension_mesh(length, width, cells, finer=1):
    """Rest points [m] and triangles of a strip between two clamps, and which of its vertices are fixed: the columns
    at both ends. Four triangles meet in the middle of each cell. ``finer`` cells take the place of each, in both
    directions."""
    across, cells = finer * max(1, round(width / length * cells)), finer * cells
    x = np.linspace(0, length, cells + 1)
    points = np.array([(a, b, 0.0) for b in np.linspace(-width / 2, width / 2, across + 1) for a in x])
    a = np.array([j * len(x) + i for j in range(across) for i in range(cells)])
    corners = np.stack([a, a + 1, a + 1 + len(x), a + len(x)], axis=1)
    middle = len(points) + np.arange(len(corners))
    faces = np.stack([np.stack([corners[:, k], corners[:, k - 3], middle], axis=1) for k in range(4)], axis=1)
    points = np.concatenate([points, points[corners].mean(axis=1)])
    return points, faces.reshape(-1, 3), (points[:, 0] == 0) | (points[:, 0] == length)


def drape_mesh(side, support, cells):
    """Rest points [m] and triangles of a square sheet, which vertices its support fixes, and its outline in order.

    The edge of the support lies midway between two fixed columns all around, as the clamp line of a strip does;
    ``cells`` free columns follow. The triangles inside the inner of the two take no part and are left out.
    """
    cell = (side - support) / 2 / (cells + 0.5)
    out = support / 2 + cell * (np.arange(cells + 2) - 0.5)
    core = np.linspace(-out[0], out[0], max(1, round(2 * out[0] / cell)) + 1)
    x = np.r_[-out[:0:-1], core, out[1:]]
    points = np.array([(a, b, 0.0) for b in x for a in x])
    n, within = len(x), np.abs(points[:, :2]).max(axis=1)
    faces = _split(np.array([j * n + i for j in range(n - 1) for i in range(n - 1)]), n)
    faces = faces[~np.all(within[faces] <= out[0] + 1e-3 * cell, axis=1)]
    used, faces = np.unique(faces, return_inverse=True)
    number = np.full(len(points), -1)
    number[used] = np.arange(len(used))
    line = np.arange(n - 1)
    outline = number[np.r_[line, line * n + n - 1, n * n - 1 - line, (n - 1 - line) * n]]
    return points[used], faces.reshape(-1, 3), within[used] <= out[1] + 1e-3 * cell, outline


def _split(corners, stride):
    """Two triangles for each cell with the given first corner, all with the same diagonal."""
    a, b, c, d = corners, corners + 1, corners + stride + 1, corners + stride
    return np.stack([a, b, c, a, c, d], axis=1).reshape(-1, 3)


class ClampedScene:
    """Sheets in one solver, each held level by its fixed vertices, flat and still at the start.

    They share the place at the origin, where single precision is best; without cloth contact none feels another.
    """

    def __init__(self, sheets, *, cells, gravity, solver, device="cpu", precision="fp64", use_cuda_graph=False):
        """``sheets``: for each a test, a material and how it starts: a drape with the seed of its dents (None: flat),
        a pulled strip with its strain. Pulled strips take ``cells`` as the last two arguments of
        :func:`tension_mesh`."""
        builder, inputs = newton.ModelBuilder(gravity=(0, 0, -gravity)), []
        self.firsts, self.reads = [], []
        starts, places, masses, corners, first, triangle = [], [], [], [], 0, 0
        for test, material, at in sheets:
            if test["kind"] == "drape":
                points, faces, fixed, reads = drape_mesh(test["side_m"], test["support_m"], cells)
            elif test["kind"] == "tension":
                points, faces, fixed = tension_mesh(test["length_m"], test["width_m"], *cells)
                reads = np.flatnonzero(points[:, 0] == test["length_m"])
            else:
                points, faces, fixed = strip_mesh(test["length_m"], test["width_m"], cells)
                reads = np.flatnonzero(np.isclose(points[:, 0], test["length_m"], atol=1e-6))
            # The solver compares the masses with those of the rest positions it holds, in single precision.
            points = points.astype(np.float32).astype(float)
            density = material["surface_density_kg_m2"]
            edges = points[faces[:, 1:]] - points[faces[:, :1]]
            area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / 2
            mass = np.where(fixed, 0.0, np.bincount(faces.ravel(), np.repeat(area * density / 3, 3)))
            start, rest = points.copy(), None
            if test["kind"] == "tension":
                rest, start[:, 0] = points, points[:, 0] * (1 + at)
            elif at is not None:
                dents = np.random.default_rng(at).standard_normal(len(points))
                start[~fixed, 2] += 0.2 * np.sqrt(area.mean()) * dents[~fixed]
            places.append(points if rest is None else start)
            masses.append(mass)
            corners.append(first + faces)
            starts.append(start)
            self.firsts.append(first)
            self.reads.append(first + reads)
            angle = np.radians(test["angle_deg"])
            inputs.append(
                SolverMonolithic.ClothInput(
                    triangle_ids=tuple(range(triangle, triangle + len(faces))),
                    membrane_stiffness=tuple(material["membrane_N_m"]),
                    bending=tuple(material["bending_N_m"]),
                    warp=(np.cos(angle), -np.sin(angle), 0.0),
                    thickness=material["thickness_m"],
                    surface_density=density,
                    membrane_damping=material["membrane_damping_s"],
                    bending_damping=material["bending_damping_s"],
                    air_drag=tuple(material["air_drag_kg_m3"]),
                    rest_positions=rest,
                )
            )
            first, triangle = first + len(points), triangle + len(faces)
        places, corners, none = np.concatenate(places), np.concatenate(corners), [0.0] * triangle
        builder.add_particles(places.tolist(), np.zeros_like(places).tolist(), np.concatenate(masses).tolist())
        builder.add_triangles(*corners.T, tri_ke=none, tri_ka=none, tri_kd=none, tri_drag=none, tri_lift=none)
        self.solver = SolverMonolithic(
            builder.finalize(device=device),
            cloth_inputs=inputs,
            precision=precision,
            pcg_mode="production",
            use_cuda_graph=use_cuda_graph,
            **solver,
        )
        self.source = self.solver.model.state()
        self.source.particle_q.assign(np.concatenate(starts).astype(np.float32))
        self.control, self.counts = self.solver.create_control(), dict.fromkeys(LABELS, 0)

    def tips(self, q):
        """The reach and the drop [m] of the free end of every strip at the positions ``q``."""
        return np.array([q[end].mean(axis=0) for end in self.reads])[:, [0, 2]] * [1, -1]

    def shadows(self, q):
        """The area [m^2] inside the outline of every sheet seen from above."""
        x, y = np.array([q[outline, :2] for outline in self.reads]).transpose(2, 0, 1)
        return np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1) / 2

    def _step(self, state, dt, stopped="STOPPED_ACCEPTED"):
        """The positions after a step, which is counted as ``stopped`` if it did not converge."""
        previous = self.solver.last_stats.step_generation
        self.solver.step(state, state, self.control, dt=dt)
        stats = self.solver.last_stats
        label = publication(stats, self.solver.get_contact_forces(state), previous_generation=previous)
        if label == "HARD_FAILURE":
            raise StepFailed(f"A step of {dt} s failed: {stats.status}: {stats.failure_reason}")
        self.counts[stopped if label == "STOPPED_ACCEPTED" else label] += 1
        return state.particle_q.numpy().astype(float)

    def rest(self, length, gravity, settling_step, *, brake=False, still=2e-4, steps=2000):
        """The positions [m] at rest: for a quarter of a swing no vertex was faster than ``still`` lengths a swing time.

        ``length`` is the longest overhang and ``settling_step`` the time step in its swing times
        sqrt(length / gravity). Five steps of 0.05 also fit the turning point of a slow swing, up to 0.14 %
        of the length away. Only converged steps count: a step that stopped early can leave the sheet where it was.
        ``brake`` stops each sheet whenever it begins to slow down, which is where it passes its place of rest; strips
        that swing until the damping has stopped them take twice as many steps or more. It changes the way to the rest,
        so it is only for sheets that have a single one.
        """
        dt, last, quiet = settling_step * np.sqrt(length / gravity), self.source.particle_q.numpy(), 0
        limit, enough = still * settling_step * length, max(5, int(np.ceil(np.pi / 2 / settling_step)))
        state, before = self.solver.create_state(dt=dt, source=self.source), np.zeros(len(self.firsts))
        for _ in range(steps):
            q = self._step(state, dt, "STOPPED_SETTLING")
            way, last = np.abs(q - last), q
            slow = np.maximum.reduceat(way.max(axis=1), self.firsts) <= limit
            quiet = quiet + 1 if slow.all() and self.solver.last_stats.converged else 0
            if quiet == enough:
                return q
            if brake:
                energy = np.add.reduceat(np.sum(way**2, axis=1), self.firsts)
                past = energy < before
                before = np.where(past, 0.0, energy)
                if past.any():
                    speed = state.particle_qd.numpy()
                    speed[np.repeat(past, np.diff(self.firsts, append=len(q)))] = 0.0
                    state.particle_qd.assign(speed)
                    self.solver.reset_state(state, dt=dt)
        raise RuntimeError(f"The sheets did not come to rest in {steps} steps")

    def pull(self, dt, *, close=1e-4, steps=20):
        """The force [N] on the far clamp of every strip along it, once a step changes none by more than ``close`` of
        it."""
        state, last = self.solver.create_state(dt=dt, source=self.source), None
        for _ in range(steps):
            self._step(state, dt, "STOPPED_SETTLING")
            held = self.solver.get_cloth_clamp_forces(state)[:, 0]
            force = np.array([held[end].sum() for end in self.reads])
            settled = last is not None and np.all(abs(force - last) <= close * abs(force))
            if settled and self.solver.last_stats.converged:
                return force
            last = force
        raise RuntimeError(f"The pulled strips did not come to rest in {steps} steps")

    def release(self, duration, dt):
        """Times [s] and, per time and strip, the reach and the drop [m]."""
        steps = int(np.ceil(duration / dt - 1e-9))
        state = self.solver.create_state(dt=dt, source=self.source)
        track = [self.tips(state.particle_q.numpy().astype(float))]
        for _ in range(steps):
            track.append(self.tips(self._step(state, dt)))
        return dt * np.arange(steps + 1), np.array(track)


def _with_air(material, slower):
    """The material of a strip whose air mass is taken out of the motion.

    With m of air per area rho + m moves but only rho has weight. In a time that runs ``slower`` = sqrt(1 + m / rho)
    times slower the same path belongs to rho alone, with the relaxation times divided by it and the drag by its square.
    """
    return {
        **material,
        "membrane_damping_s": material["membrane_damping_s"] / slower,
        "bending_damping_s": material["bending_damping_s"] / slower,
        "air_drag_kg_m3": [k / slower**2 for k in material["air_drag_kg_m3"]],
    }


def _pull(tests, materials, numerics, cells, counts, options):
    """Per test an array (materials, strains) of the force [N], without extrapolation of the cells."""
    # The rest does not depend on what damps the motion.
    still = {"membrane_damping_s": 0.0, "bending_damping_s": 0.0, "air_drag_kg_m3": [0.0, 0.0]}
    sheets = [(test, {**m, **still}, strain) for test in tests for m in materials for strain in test["strains"]]
    crossing = max(
        t["length_m"] * np.sqrt(m["surface_density_kg_m2"] / min(m["membrane_N_m"][i] for i in (0, 1, 3)))
        for t, m, _ in sheets
    )

    def pull(part):
        scene = ClampedScene(part, cells=cells, gravity=0.0, solver=numerics["solver"], **options)
        found = scene.pull(PULL_STEP * crossing)
        _add(counts, scene.counts)
        return found

    scenes, room = [], 0
    for sheet in sheets:
        size = len(tension_mesh(sheet[0]["length_m"], sheet[0]["width_m"], *cells)[0])
        if size > room:
            scenes.append([])
            room = LARGEST_SCENE
        scenes[-1].append(sheet)
        room -= size
    force = np.concatenate([pull(part) for part in scenes])
    ends = np.cumsum([len(materials) * len(test["strains"]) for test in tests])
    return [part.reshape(len(materials), -1) for part in np.split(force, ends[:-1])]


def _run_kind(kind, tests, materials, numerics, cells, gravity, counts, options):
    """Per test of one ``kind`` an array (materials, readings), on ``cells`` cells and without extrapolation of them."""
    drape, shape = kind == "drape", (len(materials), len(tests), -1)
    seeds = range(numerics["drape_starts"]) if drape else [None]
    lengths = [(test["side_m"] - test["support_m"]) / 2 if drape else test["length_m"] for test in tests]
    longest, step = max(lengths), numerics["settling_step"]
    if kind != "release":
        # The rest position does not depend on the damping: choose the one that gets there soon.
        materials = [{**m, "bending_damping_s": SETTLING_TIME * np.sqrt(longest / gravity)} for m in materials]
    slower = np.array([(1 + t.get("air_mass_kg_m2", 0) / materials[0]["surface_density_kg_m2"]) ** 0.5 for t in tests])
    sheets = [
        (t, _with_air(m, s), seed) for m in materials for t, s in zip(tests, slower, strict=True) for seed in seeds
    ]
    scene = ClampedScene(sheets, cells=cells, gravity=gravity, solver=numerics["solver"], **options)
    if kind == "cantilever":
        found = scene.tips(scene.rest(longest, gravity, step, brake=True)).reshape(shape).transpose(1, 0, 2)
    elif drape:
        areas = scene.shadows(scene.rest(longest, gravity, step)).reshape(shape)
        sizes = [(test["side_m"] ** 2, test["support_m"] ** 2) for test in tests]
        found = [(areas[:, k] - inner) / (whole - inner) for k, (whole, inner) in enumerate(sizes)]
    else:
        times = [np.array(test["times_s"]) / s for test, s in zip(tests, slower, strict=True)]
        end = max(t[-1] for t in times)
        from scipy.interpolate import CubicSpline

        # The errors are a h + b h^2 in the step h; these weights cancel both.
        weights, found = {1: 8 / 3, 2: -2.0, 4: 1 / 3}, [0.0] * len(tests)
        for factor, weight in weights.items():
            clock, track = scene.release(end, factor * numerics["release_dt_s"])
            between = CubicSpline(clock, track)
            for k in range(len(tests)):
                read = between(times[k])[:, k :: len(tests)].transpose(1, 0, 2)
                found[k] = found[k] + weight * read.reshape(len(materials), -1)
    _add(counts, scene.counts)
    return found


def _add(counts, more):
    for label, count in more.items():
        counts[label] = counts.get(label, 0) + count


def run_tests(tests, materials, numerics, gravity=9.81, *, changes=None, **options):
    """What the solver gives for each test, and the step counts.

    A list with an array per test: (materials, readings) for strips, the drape coefficients (materials, starts) for
    sheets. ``changes``: a list that is set to the largest change of a force from one mesh to the other, as a part of
    it, for each pulled strip.
    """
    results, counts = [None] * len(tests), dict.fromkeys(LABELS, 0)
    for kind in KINDS:
        chosen = [i for i, test in enumerate(tests) if test["kind"] == kind]
        if not chosen:
            continue
        cells = numerics[{"drape": "drape_cells", "tension": "tension_cells"}.get(kind, "cells")]
        arguments = (kind, [tests[i] for i in chosen], materials, numerics)
        if kind == "tension":
            coarse, fine = (_pull(*arguments[1:], (cells // 2, finer), counts, options) for finer in (1, 2))
            found = [2 * a - b for a, b in zip(fine, coarse, strict=True)]
            if changes is not None:
                changes[:] = [float(np.abs(b / a - 1).max()) for a, b in zip(fine, coarse, strict=True)]
        else:
            found = _run_kind(*arguments, cells, gravity, counts, options)
        if kind in ("cantilever", "release"):
            coarse = _run_kind(*arguments, cells // 2, gravity, counts, options)
            ratio = (cell_size(1, cells // 2) / cell_size(1, cells)) ** 2
            found = [a + (a - b) / (ratio - 1) for a, b in zip(found, coarse, strict=True)]
        for i, part in zip(chosen, found, strict=True):
            results[i] = part
    return results, counts


def fit(predict, values, errors, starts, names, *, iterations=20, tolerance=1e-3, log=None):
    """Fit positive parameters to readings in their logarithms, from every start at once.

    Args:
        predict: Maps an array of parameter vectors (n, parameters) to readings (n, readings).
        values: The readings.
        errors: Their standard errors.
        starts: Start vectors (starts, parameters).
        names: The names of the parameters, for the messages.
        iterations: The most iterations.
        tolerance: A start has converged when the undamped step to the minimum moves no logarithm by more than this,
            or is a tenth of a standard error long.
        log: Called with a line of text after each iteration.

    Returns:
        A dict: ``value`` and ``standard_error`` (of the logarithm, widened by the misfit where that is above 1) at the
        best start, ``misfit`` (squared error per degree of freedom), ``spread`` (of the logarithms over the starts
        that ended there), ``elsewhere`` (how many ended at a worse minimum), ``per_start`` (with the ``path``: the
        start and the vector after each iteration) and ``iterations``.

    Raises:
        NotIdentifiable: If the readings leave a parameter uncertain by more than ``MAX_ERROR``.
        SearchFailed: If a start has not converged or ran away, or a reading is not a number. The search does not step
            to where ``predict`` gives infinite readings.
    """
    x = np.log(np.asarray(starts, dtype=float))
    origin, paths = x.copy(), [[point] for point in np.exp(x).tolist()]
    count, size = x.shape
    if len(values) <= size:
        raise NotIdentifiable(f"{len(values)} readings cannot fix {size} parameters: {', '.join(names)}")
    offsets = np.concatenate([np.zeros((1, size)), DIFFERENCE * np.eye(size), -DIFFERENCE * np.eye(size)])

    def residuals(points):
        r = (np.asarray(predict(np.exp(points))) - values) / errors
        if np.isnan(r).any():
            listed = ", ".join(f"{v:.4g}" for v in np.exp(points[np.isnan(r).any(axis=1)][0]))
            raise SearchFailed(f"A reading is not a number at {', '.join(names)} = {listed}")
        return r

    weight, information = np.full(count, 1e-3), np.zeros((count, size, size))
    cost, open_, stuck = np.full(count, np.inf), np.ones(count, dtype=bool), np.zeros(count, dtype=bool)
    done = 0
    while open_.any() and done < iterations:
        done, active = done + 1, np.flatnonzero(open_)
        r = residuals((x[active, None] + offsets).reshape(-1, size)).reshape(len(active), len(offsets), -1)
        # Where one side of a parameter has no readings, the difference is that from the middle to the other.
        known = np.isfinite(r).all(axis=2)
        up, down = known[:, 1 : size + 1], known[:, size + 1 :]
        if not (known[:, :1] & (up | down)).all():
            raise SearchFailed("The search is at the edge of the materials the solver takes and cannot go on")
        above = np.where(up[..., None], r[:, 1 : size + 1], r[:, :1])
        below = np.where(down[..., None], r[:, size + 1 :], r[:, :1])
        jacobian = (above - below) / (DIFFERENCE * (up.astype(int) + down)[..., None])
        cost[active] = np.sum(r[:, 0] ** 2, axis=1)
        information[active] = np.einsum("kin,kjn->kij", jacobian, jacobian)
        # Less than this and not even a factor of e^10 in the parameter shows in the readings.
        blind = np.einsum("kii->ki", information[active]).max(axis=0) < 0.01
        if blind.any():
            raise NotIdentifiable(f"No test depends on {', '.join(n for n, b in zip(names, blind, strict=True) if b)}")
        gradient = np.einsum("kin,kn->ki", jacobian, r[:, 0])
        # Judge by the undamped step: a damped one is short wherever the damping is heavy.
        whole = np.zeros((len(active), size))
        for k, start in enumerate(active):
            whole[k] = -np.linalg.lstsq(information[start], gradient[k], rcond=1e-12)[0]
            open_[start] = -gradient[k] @ whole[k] > CLOSE and np.abs(whole[k]).max() > tolerance
        waiting = open_[active]
        for attempt in range(4):
            if not waiting.any():
                break
            # Three damping weights and two parts of the undamped step at once; the smallest cost wins. Damping turns
            # the step out of a narrow valley, such as that of the membrane coupling, where a shorter one stays in it.
            todo, trials = np.flatnonzero(waiting), []
            for k in todo:
                scale = max(np.trace(information[active[k]]), 1e-300)
                for factor in (1e-2, 1.0, 1e2):
                    damped = information[active[k]] + weight[active[k]] * factor * scale * np.eye(size)
                    trials.append(np.clip(-np.linalg.solve(damped, gradient[k]), -LONGEST_STEP, LONGEST_STEP))
                longest = max(np.abs(whole[k]).max() / LONGEST_STEP, 1.0)
                trials += [whole[k] / longest * part * 0.25**attempt for part in (0.5, 0.25)]
            trials = np.array(trials).reshape(len(todo), 5, size)
            found = np.sum(residuals((x[active[todo], None] + trials).reshape(-1, size)) ** 2, axis=1).reshape(-1, 5)
            for k, steps, costs in zip(todo, trials, found, strict=True):
                start, best = active[k], np.argmin(costs)
                step = steps[best]
                if costs[best] < cost[start]:
                    x[start] += step
                    weight[start] = np.clip(weight[start] * (1e-2, 1.0, 1e2, 1e-2, 1e-2)[best], 1e-9, 1e3)
                    cost[start], waiting[k] = costs[best], False
                else:
                    weight[start] *= 1e4
        # No step helps although the minimum is not here: the readings are rougher than the model of the search.
        stuck[active[waiting]], open_[active[waiting]] = True, False
        for start in active:
            paths[start].append(np.exp(x[start]).tolist())
        if log is not None:
            best = int(np.argmin(cost))
            listed = ", ".join(f"{n} {v:.4g}" for n, v in zip(names, np.exp(x[best]), strict=True))
            state = f"{int(open_.sum())} of {count} starts open, squared error {cost[best]:.4g}"
            log(f"iteration {done}: {state} at {listed}")
        far = np.abs(x - origin).max(axis=0) > FARTHEST
        if far.any():
            listed = ", ".join(n for n, b in zip(names, far, strict=True) if b)
            raise SearchFailed(f"The search left the start by a factor of 1000 in {listed}: no material fits the tests")
    best = int(np.argmin(cost))
    strength, directions = np.linalg.eigh(information[best])
    with np.errstate(divide="ignore"):
        variance = np.where(strength > 1e-12 * max(strength.max(), 1e-300), 1 / strength, np.inf)
    weak = np.where(np.isinf(variance) & (np.abs(directions) > 1e-3), np.inf, 0.0)
    known = np.where(np.isinf(variance), 0.0, variance)
    error = np.sqrt(np.sum(directions**2 * known + weak, axis=1))
    if np.any(error > MAX_ERROR):
        listed = ", ".join(f"{n} ({e:.2g})" for n, e in zip(names, error, strict=True) if e > MAX_ERROR)
        raise NotIdentifiable(
            f"The tests do not fix {listed}: the standard error of the logarithm in brackets is above {MAX_ERROR}. "
            "Give these values instead, or add a test that depends on them"
        )
    if (open_ | stuck).any():
        raise SearchFailed(
            f"No convergence from {int((open_ | stuck).sum())} of {count} starts in {done} iterations; "
            f"{int(stuck.sum())} found no step that helps"
        )
    misfit, there = float(cost[best] / (len(values) - size)), cost <= cost[best] + max(1.0, 0.01 * cost[best])
    return {
        "value": np.exp(x[best]).tolist(),
        "standard_error": (error * max(1.0, misfit) ** 0.5).tolist(),
        "spread": np.ptp(x[there], axis=0).tolist(),
        "elsewhere": int(np.sum(~there)),
        "misfit": misfit,
        "per_start": [
            {"start": path[0], "value": path[-1], "squared_error": float(c), "path": path}
            for path, c in zip(paths, cost, strict=True)
        ],
        "iterations": done,
    }


def _positive(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (np.isfinite(value) and value > 0):
        raise ValueError(f"{what} must be a positive number, got {value!r}")
    return float(value)


def sigma_key(test):
    return "sigma_N" if test["kind"] == "tension" else "sigma_m"


def check_test(test, cells):
    """The readings of a test as a flat array [m or N] with NaN for ``null``; a problem with the test is named."""
    name = f"test {test.get('name', '?')!r}"
    if test.get("kind") not in STRIPS:
        raise ValueError(f"{name}: kind {test.get('kind')!r} is none of {', '.join(STRIPS)}")
    for key in ("length_m", "width_m", sigma_key(test)):
        _positive(test.get(key), f"{name}: {key}")
    if not np.isfinite(test.get("angle_deg", np.nan)):
        raise ValueError(f"{name}: angle_deg must be a number")
    air = test.get("air_mass_kg_m2", 0)
    if air != 0 and (test["kind"] != "release" or _positive(air, f"{name}: air_mass_kg_m2") != air):
        raise ValueError(f"{name}: air_mass_kg_m2 belongs to a release; it changes no strip at rest")
    if (
        test["kind"] == "release"
        and "air_mass_kg_m2" not in test
        and (test.get("source") or {}).get("kind") == "measured"
    ):
        raise ValueError(
            f"{name}: a measured release needs air_mass_kg_m2, 0 if the air that moves with it is left out"
        )
    if test["kind"] == "tension":
        strains, force = (np.asarray(test.get(key), dtype=float) for key in ("strains", "force_N"))
        if strains.ndim != 1 or not len(strains) or not np.all(np.diff(strains, prepend=0.0) > 0):
            raise ValueError(f"{name}: strains must rise from above 0")
        if not strains[-1] <= MAX_STRAIN:
            raise ValueError(f"{name}: strains are fractions of the length, at most {MAX_STRAIN}, got {strains[-1]:g}")
        if force.shape != strains.shape:
            raise ValueError(f"{name}: force_N needs a force for each of the {len(strains)} strains")
        if np.isnan(force).all():
            raise ValueError(f"{name}: force_N has no reading")
        check_source(test, test["length_m"] / cells)
        return force
    tip = np.array(test.get("tip_m"), dtype=float)
    if test["kind"] == "release":
        times = np.asarray(test.get("times_s"), dtype=float)
        if times.ndim != 1 or not len(times) or not np.all(np.diff(times, prepend=0.0) > 0):
            raise ValueError(f"{name}: times_s must rise from above 0")
        if tip.shape != (len(times), 2):
            raise ValueError(f"{name}: tip_m needs a reach and a drop for each of the {len(times)} times")
    elif tip.shape != (2,):
        raise ValueError(f"{name}: tip_m must be [reach, drop]")
    if np.isnan(tip).all():
        raise ValueError(f"{name}: tip_m has no reading")
    if np.any(np.linalg.norm(np.atleast_2d(tip), axis=1) > 1.05 * test["length_m"]):
        raise ValueError(f"{name}: a tip_m lies farther from the clamp than the strip is long")
    check_source(test, cell_size(test["length_m"], cells))
    return tip.ravel()


def check_source(test, cell):
    """Refuse a test that does not say where it comes from, or that comes from a mesh of about this ``cell`` [m]."""
    name, source = f"test {test.get('name', '?')!r}", test.get("source") or {}
    if source.get("kind") == "simulation":
        if not _positive(source.get("cell_m"), f"{name}: source.cell_m") * FINER <= cell:
            raise ValueError(
                f"{name}: simulated with cells of {source['cell_m']:g} m and calibrated with {cell:g} m. Data from the "
                f"same mesh only return its own errors; it needs cells at least {FINER} times smaller"
            )
    elif source.get("kind") not in ("measured", "analytic"):
        raise ValueError(f"{name}: source.kind must be measured, analytic or simulation, got {source.get('kind')!r}")


def check_drape(test, cells):
    """The measured drape coefficient, or None; a problem with the test is named."""
    name = f"test {test.get('name', '?')!r}"
    side, support = (_positive(test.get(key), f"{name}: {key}") for key in ("side_m", "support_m"))
    if support >= side:
        raise ValueError(f"{name}: support_m {support} must be smaller than side_m {side}")
    if not np.isfinite(test.get("angle_deg", np.nan)):
        raise ValueError(f"{name}: angle_deg must be a number")
    if test.get("coefficient") is None:
        return None
    check_source(test, (side - support) / 2 / (cells + 0.5))
    return float(test["coefficient"])


def with_values(material, names, values):
    """A copy of ``material`` with the named parameters set."""
    result = deepcopy(material)
    for name, value in zip(names, values, strict=True):
        key, index = PARAMETERS[name]
        if index is None:
            result[key] = float(value)
        else:
            result[key] = [float(value) if i == index else v for i, v in enumerate(result[key])]
    return result


def is_allowed(material):
    """Whether the solver takes the stiffnesses; ``SolverMonolithic.ClothInput`` states the conditions."""
    (c11, c22, c12, c66), (b11, b22, b12, b66) = material["membrane_N_m"], material["bending_N_m"]
    shear = min(c66, (min(c11, c22) - c12) / 2)
    return shear > 0 and c12 > -shear and min(b11, b66) > 0 and b11 * b22 > b12**2


def check_numerics(numerics, kinds):
    """Name a numerical setting that cannot work for tests of these ``kinds``."""
    whole = [("cells", 2)] if {"cantilever", "release"} & set(kinds) else []
    whole += [("drape_cells", 1), ("drape_starts", 1)] if "drape" in kinds else []
    for key, least in whole:
        if type(numerics.get(key)) is not int or numerics[key] < least:
            raise ValueError(f"numerics: {key} must be a whole number from {least}, got {numerics.get(key)!r}")
    if "tension" in kinds and (type(pulled := numerics.get("tension_cells")) is not int or pulled < 2 or pulled % 2):
        raise ValueError(f"numerics: tension_cells must be an even number from 2, got {pulled!r}")
    settling = {"cantilever", "drape"} & set(kinds)
    for key in ["settling_step"] * bool(settling) + ["release_dt_s"] * ("release" in kinds):
        _positive(numerics.get(key), f"numerics: {key}")


def calibrate(problem, *, log=None, counts=None, **options):
    """The result of :func:`fit` for a problem file, with the material found and the fit of each test.

    ``log``: called with a line of text after each iteration. ``counts``: a dict to which the step counts are added as
    they come, so that a failed run has them too. ``options``: the device, precision and use_cuda_graph of the solver.
    ``stopped_at_result`` is the number of steps that did not converge in the releases of the material found; the
    ``model`` of a test holds what that material gives for its readings, in their order.
    """
    counts, changes = {} if counts is None else counts, []
    if problem.get("schema") != SCHEMA or problem.get("units") != "SI":
        raise ValueError(f"Require schema {SCHEMA} and units SI")
    names, material, numerics = (problem[k] for k in ("fit", "material", "numerics"))
    named = [{"name": str(i), **test} for i, test in enumerate(problem["tests"])]
    labels = [test["name"] for test in named]
    twice = sorted({label for label in labels if labels.count(label) > 1})
    if twice:
        listed = ", ".join(map(repr, twice))
        raise ValueError(f"tests: more than one is named {listed}; the results go by name")
    tests, drapes = ([t for t in named if (t.get("kind") == "drape") == d] for d in (False, True))
    unknown = [name for name in names if name not in PARAMETERS]
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f"fit must name each parameter once; unknown: {unknown}; known: {', '.join(PARAMETERS)}")
    for key in ("membrane_N_m", "bending_N_m"):
        if len(material[key]) != 4:
            raise ValueError(f"material: {key} needs four stiffnesses: warp, weft, coupling and shear or twist")
    start = []
    for name in names:
        key, index = PARAMETERS[name]
        value = material[key] if index is None else material[key][index]
        start.append(_positive(value, f"material: the start of {name}"))
    check_numerics(numerics, [test.get("kind") for test in problem["tests"]])
    readings = [check_test(t, numerics.get("tension_cells" if t.get("kind") == "tension" else "cells")) for t in tests]
    draped = [check_drape(test, numerics["drape_cells"]) for test in drapes]
    values = np.concatenate(readings)
    errors = np.concatenate([np.full(len(r), t[sigma_key(t)]) for r, t in zip(readings, tests, strict=True)])
    read = np.isfinite(values)
    # Solve each test once for the candidates that differ only in what it does not depend on.
    acts = {"cantilever": ("membrane.", "bending."), "release": "", "tension": "membrane."}
    split = {kind: [i for i, name in enumerate(names) if name.startswith(parts)] for kind, parts in acts.items()}
    columns = {kind: [i for i, test in enumerate(tests) if test["kind"] == kind] for kind in split}

    def predict(vectors):
        """The readings of each material, infinite for one that the solver does not take."""
        allowed = np.array([is_allowed(with_values(material, names, v)) for v in vectors])
        readings = np.full((len(vectors), len(values)), np.inf)
        if allowed.any():
            readings[allowed] = run(vectors[allowed])
        return readings

    def run(vectors):
        parts = [None] * len(tests)
        for kind, chosen in columns.items():
            if chosen:
                _, first, back = np.unique(vectors[:, split[kind]], axis=0, return_index=True, return_inverse=True)
                materials = [with_values(material, names, vectors[i]) for i in first]
                gravity, more = problem.get("gravity_m_s2", 9.81), {"changes": changes} if kind == "tension" else {}
                found, steps = run_tests([tests[i] for i in chosen], materials, numerics, gravity, **more, **options)
                for i, part in zip(chosen, found, strict=True):
                    parts[i] = part[back.ravel()]
                _add(counts, steps)
        return np.concatenate(parts, axis=1)

    factors = problem.get("start_factors", [1.0])
    starts = [np.multiply(start, factor) for factor in factors]
    for vector in starts:
        if not is_allowed(with_values(material, names, vector)):
            listed = ", ".join(f"{name} {value:.4g}" for name, value in zip(names, vector, strict=True))
            raise ValueError(f"The solver does not take the material of the start {listed}")
    result = fit(lambda v: predict(v)[:, read], values[read], errors[read], starts, names, log=log)
    result["parameters"] = {
        name: {"value": v, "standard_error": e, "spread": s}
        for name, v, e, s in zip(
            names, result.pop("value"), result.pop("standard_error"), result.pop("spread"), strict=True
        )
    }
    result["material"] = with_values(material, names, [p["value"] for p in result["parameters"].values()])
    before = counts.get("STOPPED_ACCEPTED", 0)
    model = predict(np.array([[p["value"] for p in result["parameters"].values()]]))[0]
    left = (model - values) / errors
    result["stopped_at_result"] = counts.get("STOPPED_ACCEPTED", 0) - before
    bounds = list(itertools.accumulate((len(r) for r in readings), initial=0))
    result["tests"] = {
        test["name"]: {
            "rms_in_reading_errors": float(np.sqrt(np.nanmean(left[a:b] ** 2))),
            "model": model[a:b].tolist(),
        }
        for test, (a, b) in zip(tests, itertools.pairwise(bounds), strict=True)
    }
    result["publication_counts"] = counts
    # The last run was that of the material found.
    for i, change in zip(columns["tension"], changes, strict=True):
        result["tests"][tests[i]["name"]]["mesh_change"] = change
    rough = {n: t["mesh_change"] for n, t in result["tests"].items() if t.get("mesh_change", 0) > MAX_MESH_CHANGE}
    if rough:
        listed = ", ".join(f"{n} ({100 * v:.3g} %)" for n, v in rough.items())
        raise CoarseMesh(
            f"The cells are too large for {listed}: in brackets the change of the force from one mesh to the other, "
            f"above {100 * MAX_MESH_CHANGE:g} %. Use more tension_cells, or strips cut along the warp, the weft and "
            "the bias",
            result,
        )
    poor = {
        n: t["rms_in_reading_errors"] for n, t in result["tests"].items() if t["rms_in_reading_errors"] > MAX_MISFIT
    }
    if poor:
        listed = ", ".join(f"{n} ({v:.3g})" for n, v in poor.items())
        raise PoorFit(
            f"The best material misses {listed}: in brackets the root mean square in reading errors, above "
            f"{MAX_MISFIT:g}. The cloth does something the model does not, a given value is wrong, or the reading "
            "error is too small",
            result,
        )
    if drapes:
        found, steps = run_tests(drapes, [result["material"]], numerics, problem.get("gravity_m_s2", 9.81), **options)
        _add(counts, steps)
        for test, coefficients, given in zip(drapes, found, draped, strict=True):
            mean = float(coefficients.mean())
            result["tests"][test["name"]] = {
                "coefficient": mean,
                "scatter": float(np.ptp(coefficients)),
                "difference": None if given is None else mean - given,
            }
    return result


def _progress(line):
    print(line, file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problem", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--use-cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    identity, problem = run_identity(newton.__file__, args.problem), json.loads(args.problem.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    options = {k: getattr(args, k) for k in ("device", "precision", "use_cuda_graph")}
    record, counts = {"schema": "cloth-calibration-result/1", "identity": identity, "problem": problem, **options}, {}
    try:
        record |= {"status": "FOUND", **calibrate(problem, log=_progress, counts=counts, **options)}
    except NotIdentifiable as refusal:
        record |= {"status": "NOT_IDENTIFIABLE", "error": str(refusal)}
    except PoorFit as refusal:
        record |= {"status": refusal.status, "error": str(refusal), **refusal.result}
    except (RuntimeError, ValueError) as failure:
        # ValueError: a problem that cannot work, or a material of the search that the solver refuses.
        record |= {"status": "FAILED", "error": f"{type(failure).__name__}: {failure}"}
    record["publication_counts"] = counts
    if end_identity(newton.__file__, args.problem) != identity:
        record["status"] = "SOURCE_CHANGED"
    (args.output / "calibration.json").write_text(json.dumps(record, indent=1) + "\n")
    shown = ("status", "error", "parameters", "misfit", "elsewhere", "stopped_at_result", "publication_counts")
    print(json.dumps({k: record[k] for k in shown if k in record}))
    return 0 if record["status"] == "FOUND" else 1


if __name__ == "__main__":
    raise SystemExit(main())
