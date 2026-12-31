# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Release a strained strip, a bent strip and a moving sheet and compare how they come to rest with exact solutions (P13).

    python -m scripts.monolithic_reference.run_cloth_swing --recipe fixtures/cloth_swing_v1.json \\
        --device cuda:0 --precision fp32 --use-cuda-graph --output NEW_DIR

Three parts without gravity, one after the other, each with its own time step and only its own coefficient:

- ``stretch``: a strip held at both ends is released from a sine displacement along its length, the first
  longitudinal mode, with membrane damping;
- ``bend``: a free strip is released from its first bending mode, with bending damping;
- ``throw``: a free sheet moves across and along its plane at once and is stopped by air drag.

A mode of angular frequency w under the implicit step obeys ``(1 + tau w^2 h + w^2 h^2) x[n+1] = (2 + tau w^2 h) x[n]
- x[n-1]`` for the relaxation time tau and the time step h. ``identify`` fits those two coefficients to the recorded
amplitude and returns w and tau, so the numerical damping of the step is not mistaken for that of the material.
``relaxation_time_error`` is the larger relative error of the two times and ``frequency_error`` that of the two
frequencies against the continuous string and beam (the sheet has no lateral contraction, and its diagonals are
parallel). ``drag_error`` is the largest relative error of the speeds lost across and along the plane, against the
exact implicit step of ``rho v' = -k v |v|``, and of the reported drag work. ``--damping off`` leaves every coefficient
out: the negative control, which must fail the times and the drag but not the frequencies. Each time is found at one
frequency and one time step, so this case does not see a damping of another form that agrees there;
``test_monolithic_cloth_damping`` checks the form.

Writes ``rows.json`` (the recorded amplitudes and speeds) and ``criteria.json`` as ``run_cloth_strips`` does.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic

import newton

from .cloth_contact_run import publication
from .feature_verdict import end_identity, run_identity
from .run_cloth_strips import COUNTS, report

RECIPE = Path(__file__).with_name("fixtures") / "cloth_swing_v1.json"
GATES = ("relaxation_time_error", "frequency_error", "drag_error", "hard_failures", "stopped_steps")
#: The only configuration that can pass; without damping it is the negative control.
ACCEPTANCE = {"damping": "on", "device": "cuda:0", "precision": "fp32", "use_cuda_graph": True}
#: The first root of cos(z) cosh(z) = 1: the first bending mode of a free beam of length L has the wave number z / L.
FREE_BEAM = 4.730040744862704


def free_beam_mode(x, length):
    """The first bending mode of a free beam at ``x`` in [0, length], 1 at the ends."""
    z = FREE_BEAM * np.asarray(x) / length
    ratio = (np.cosh(FREE_BEAM) - np.cos(FREE_BEAM)) / (np.sinh(FREE_BEAM) - np.sin(FREE_BEAM))
    return (np.cosh(z) + np.cos(z) - ratio * (np.sinh(z) + np.sin(z))) / 2


def identify(amplitude, dt):
    """The angular frequency [1/s] and the relaxation time [s] of a recorded mode of the implicit step."""
    x = np.asarray(amplitude, dtype=float)
    (a, b), *_ = np.linalg.lstsq(np.c_[x[1:-1], x[:-2]], x[2:], rcond=None)
    # The recurrence is x[n+1] = a x[n] + b x[n-1] with a = (2 + c) / d and b = -1 / d, d = 1 + c + (w dt)^2, where
    # c = tau w^2 dt.
    c = -a / b - 2
    square = -1 / b - 1 - c
    return (float(np.sqrt(square)) / dt, float(c * dt / square)) if square > 0 else (float("nan"), float("nan"))


def stopping_speeds(speed, drag, density, dt, steps):
    """The speeds of ``rho v' = -k v^2`` after each implicit step."""
    speeds, a = [speed], drag * dt / density
    for _ in range(steps):
        speeds.append(speeds[-1] if a == 0 else (np.sqrt(1 + 4 * a * speeds[-1]) - 1) / (2 * a))
    return np.array(speeds)


class ClothSwingScene:
    """The parts of a recipe in order; each builds its sheet when the one before it has ended."""

    def __init__(self, recipe, *, damping="on", device="cpu", precision="fp64", use_cuda_graph=False):
        if recipe.get("units") != "SI" or damping not in ("on", "off"):
            raise ValueError("Require an SI recipe and damping on or off")
        self.recipe, self.damping, self.parts = recipe, damping == "on", list(recipe["parts"])
        self.options = {"device": device, "precision": precision, "use_cuda_graph": use_cuda_graph}
        self.total_steps = sum(part["steps"] for part in recipe["parts"].values())
        self.steps, self.counts, self.records = 0, dict.fromkeys(COUNTS, 0), {}
        self._start(self.parts[0])

    def _start(self, name):
        sheet, material, part = self.recipe["sheet"], self.recipe["material"], self.recipe["parts"][name]
        length, width, across = sheet["length_m"], sheet["width_m"], sheet["cells_across"]
        along, density = round(across * length / width), material["surface_density_kg_m2"]
        x, y = np.meshgrid(np.linspace(0, length, along + 1), np.linspace(0, width, across + 1))
        points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        corners = [j * (along + 1) + i for j in range(across) for i in range(along)]
        faces = np.array([f for a in corners for f in ((a, a + 1, a + along + 2), (a, a + along + 2, a + along + 1))])
        mass = np.bincount(faces.ravel()) * density * length * width / len(faces) / 3
        moved, velocity = points.copy(), np.zeros_like(points)
        if name == "stretch":
            mass[np.isclose(points[:, 0], 0) | np.isclose(points[:, 0], length)] = 0
            moved[:, 0] += part["amplitude_m"] * np.sin(np.pi * points[:, 0] / length)
            damping = {"membrane_damping": material["membrane_damping_s"]}
        elif name == "bend":
            moved[:, 2] += part["amplitude_m"] * free_beam_mode(points[:, 0], length)
            damping = {"bending_damping": material["bending_damping_s"]}
        elif name == "throw":
            velocity[:, [2, 0]] = part["velocity_m_s"]
            damping = {"air_drag": tuple(material["air_drag_kg_m3"])}
        else:
            raise ValueError(f"Unknown part {name!r}")
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for point, value in zip(points, mass, strict=True):
            builder.add_particle(wp.vec3(*point), wp.vec3(), float(value))
        for face in faces:
            # No lateral contraction: lambda = 0, so the stiffness along the strip is 2 mu.
            builder.add_triangle(
                *(int(i) for i in face), tri_ke=material["membrane_N_m"] / 2, tri_ka=0, tri_kd=0, tri_drag=0, tri_lift=0
            )
        self.model = builder.finalize(device=self.options["device"])
        self.solver = SolverMonolithic(
            self.model,
            cloth_inputs=[
                SolverMonolithic.ClothInput(
                    triangle_ids=tuple(range(len(faces))),
                    bending=(0.0, material["bending_N_m"]),
                    thickness=material["thickness_m"],
                    surface_density=density,
                    **(damping if self.damping else {}),
                )
            ],
            precision=self.options["precision"],
            pcg_mode="production",
            use_cuda_graph=self.options["use_cuda_graph"],
            **self.recipe["solver"],
        )
        source = self.model.state()
        source.particle_q.assign(moved.astype(np.float32))
        source.particle_qd.assign(velocity.astype(np.float32))
        self.dt = float(part["dt_s"])
        self.state, self.control = self.solver.create_state(dt=self.dt, source=source), self.solver.create_control()
        self.name, self.points, self.mass, self.remaining = name, points, mass, part["steps"]
        self.records[name] = [self._read()]

    def _read(self):
        """The amplitude of the mode [m], or the speeds [m/s] across and along the plane and the drag work [J]."""
        if self.name == "throw":
            v = self.state.particle_qd.numpy().astype(float)
            speeds = (self.mass @ v)[[2, 0]] / self.mass.sum()
            work = self.solver.get_cloth_dissipation(self.state)[0]["drag"] if "throw" in self.records else 0.0
            return [*speeds.tolist(), work]
        moved = self.state.particle_q.numpy().astype(float) - self.points
        x, length = self.points[:, 0], self.recipe["sheet"]["length_m"]
        if self.name == "stretch":
            return float(moved[np.isclose(x, length / 2), 0].mean())
        # The ends against the middle, which leaves out any rigid motion.
        ends = np.isclose(x, 0) | np.isclose(x, length)
        return float(moved[ends, 2].mean() - moved[np.isclose(x, length / 2), 2].mean())

    def step(self):
        """One step; a hard failure raises."""
        if self.remaining == 0:
            self._start(self.parts[self.parts.index(self.name) + 1])
        previous = self.solver.last_stats.step_generation
        self.solver.step(self.state, self.state, self.control, dt=self.dt)
        stats = self.solver.last_stats
        label = publication(stats, self.solver.get_contact_forces(self.state), previous_generation=previous)
        self.counts[label] += 1
        if label == "HARD_FAILURE":
            raise RuntimeError(f"step {self.steps} ({self.name}): {stats.status}: {stats.failure_reason}")
        self.steps, self.remaining = self.steps + 1, self.remaining - 1
        self.records[self.name].append(self._read())


def run(scene, steps=None):
    """Advance ``steps`` steps (all by default); return the error that ended the run."""
    for _ in range(min(steps or scene.total_steps, scene.total_steps)):
        try:
            scene.step()
        except RuntimeError as failure:
            return str(failure)
    return None


def values(scene):
    """The numbers the gates are about; a part that did not end leaves out its values, which fails their gates."""
    recipe, material = scene.recipe, scene.recipe["material"]
    length, density = recipe["sheet"]["length_m"], material["surface_density_kg_m2"]
    result = {"hard_failures": scene.counts["HARD_FAILURE"], "stopped_steps": scene.counts["STOPPED_ACCEPTED"]}
    done = {k for k, part in recipe["parts"].items() if len(scene.records.get(k, ())) == part["steps"] + 1}
    if {"stretch", "bend"} <= done:
        exact = {
            "stretch": (np.pi / length * np.sqrt(material["membrane_N_m"] / density), material["membrane_damping_s"]),
            "bend": (
                (FREE_BEAM / length) ** 2 * np.sqrt(material["bending_N_m"] / density),
                material["bending_damping_s"],
            ),
        }
        found = {k: identify(scene.records[k], recipe["parts"][k]["dt_s"]) for k in exact}
        errors = [np.abs(np.divide(found[k], exact[k]) - 1) for k in exact]
        result["frequency_error"], result["relaxation_time_error"] = np.max(errors, axis=0).tolist()
        result["identified"] = found
    if "throw" in done:
        part, record = recipe["parts"]["throw"], np.array(scene.records["throw"])
        exact = np.array(
            [
                stopping_speeds(speed, drag, density, part["dt_s"], part["steps"])
                for speed, drag in zip(part["velocity_m_s"], material["air_drag_kg_m3"], strict=True)
            ]
        ).T
        lost = np.abs((record[-1, :2] - exact[-1]) / (exact[0] - exact[-1]))
        # The drag takes k A |v|^3 dt a step; the rest of the lost kinetic energy is numerical.
        area = length * recipe["sheet"]["width_m"]
        work = part["dt_s"] * area * (exact[1:] ** 3 @ np.array(material["air_drag_kg_m3"])).sum()
        result["drag_error"] = float(max(*lost, abs(record[:, 2].sum() / work - 1)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--damping", choices=("on", "off"), default="on")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--use-cuda-graph", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    identity, content = run_identity(newton.__file__, args.recipe), args.recipe.read_bytes()
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = {k: getattr(args, k) for k in ACCEPTANCE}
    scene = ClothSwingScene(json.loads(content), **configuration)
    error = run(scene)
    measured = values(scene)
    (args.output / "rows.json").write_text(json.dumps({**scene.records, "values": measured}, indent=1) + "\n")
    configuration["device"] = str(scene.model.device)
    end = end_identity(newton.__file__, args.recipe)
    frozen = {"frozen": RECIPE, "required": GATES, "acceptance": ACCEPTANCE}
    return report(
        args.output,
        "cloth-swing/1",
        content,
        scene,
        measured,
        error,
        identity,
        configuration,
        identity_end=end,
        **frozen,
    )


if __name__ == "__main__":
    raise SystemExit(main())
