# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""cloth_calibration: the search finds known parameters and refuses what the readings do not fix, the beam reference
matches closed solutions, and the strips of the solver match the beam."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import cloth_calibration, feature_verdict, run_cloth_calibration
from scripts.monolithic_reference.cloth_calibration import NotIdentifiable, PoorFit, SearchFailed, StepFailed, fit
from scripts.monolithic_reference.cloth_strip_reference import cantilever_tip, chain_motion, plate_drop, released_tip


def oscillator(vectors):
    """Readings of a damped oscillator (stiffness, damping) and, without effect, a third number."""
    t = np.linspace(0.1, 3, 40)
    return np.array([np.exp(-v[1] * t) * np.cos(np.sqrt(v[0]) * t) for v in np.atleast_2d(vectors)])


class TestClothCalibrationSearch(unittest.TestCase):
    def test_every_start_finds_the_parameters(self):
        truth = np.array([4.0, 0.3])
        starts = truth * [[1.5, 3.0], [0.6, 0.3], [1.0, 1.0]]
        result = fit(oscillator, oscillator(truth)[0], np.full(40, 0.01), starts, ["stiffness", "damping"])
        np.testing.assert_allclose(result["value"], truth, rtol=1e-4)
        self.assertLess(max(result["spread"]), 1e-3)
        self.assertLess(result["misfit"], 1e-6)

    def test_standard_error_covers_the_noise(self):
        """The spread of the parameters found from noisy readings is the standard error that is reported, also where the
        readings are three times worse than was said. Where they are better, the error that was said counts."""
        truth = np.array([4.0, 0.3])
        for said, ratio in ((0.02, 1.0), (0.02 / 3, 1.0), (0.04, 0.5)):
            rng, found = np.random.default_rng(0), []
            for _ in range(60):
                readings = oscillator(truth)[0] + 0.02 * rng.standard_normal(40)
                result = fit(oscillator, readings, np.full(40, said), [truth], ["stiffness", "damping"])
                found.append(np.log(result["value"] / truth) / result["standard_error"])
            np.testing.assert_allclose(np.std(found, axis=0), ratio, atol=0.3 * ratio)

    def test_no_start_ends_far_from_the_minimum(self):
        """In a steep curved valley the search takes short steps: it may give up, but not call that the minimum."""

        def valley(vectors):
            x, y = np.log(vectors).T
            return np.stack([100 * (y - x**2), 10 * (1 - x), 0 * x], axis=1)

        ends, given_up = [], 0
        for start in np.exp(np.random.default_rng(0).uniform(-2, 2, (60, 2))):
            try:
                result = fit(valley, np.zeros(3), np.ones(3), [start], ["one", "two"], iterations=60)
                ends.append(result["per_start"][0]["squared_error"])
            except SearchFailed:
                given_up += 1
        self.assertLess(max(ends), 0.1)
        self.assertLess(given_up, 20)

    def test_a_worse_minimum_is_told_apart(self):
        """The start that ends in the higher of two minima widens no spread and is counted."""

        def wells(vectors):
            x = np.log(vectors[:, 0])
            return np.stack([10 * (x**2 - 1), 3 * (x - 1), 0 * x], axis=1)

        starts = np.exp([[0.8], [1.3], [-1.2]])
        result = fit(wells, np.zeros(3), np.ones(3), starts, ["one"])
        self.assertAlmostEqual(np.log(result["value"][0]), 1.0, delta=5e-3)
        self.assertEqual(result["elsewhere"], 1)
        self.assertLess(result["spread"][0], 1e-2)

    def test_open_parameters_are_named(self):
        truth, names, errors = np.array([4.0, 0.3, 1.0]), ["stiffness", "damping", "colour"], np.full(40, 0.01)
        readings = oscillator(truth[:2])[0]
        with self.assertRaisesRegex(NotIdentifiable, "No test depends on colour"):
            fit(oscillator, readings, errors, [truth], names)

        def product(vectors):
            return np.array([np.r_[v[0] * v[1], oscillator(v[2:])[0]] for v in vectors])

        with self.assertRaisesRegex(NotIdentifiable, r"do not fix one \(inf\), other \(inf\)"):
            truth = np.array([2.0, 3.0, 4.0, 0.3])
            fit(product, product([truth])[0], np.full(41, 0.01), [truth], ["one", "other", "stiffness", "damping"])
        with self.assertRaisesRegex(NotIdentifiable, "damping"):
            fit(oscillator, readings, np.full(40, 3.0), [truth[2:]], ["stiffness", "damping"])
        with self.assertRaisesRegex(NotIdentifiable, "2 readings cannot fix 2"):
            fit(oscillator, readings[:2], errors[:2], [truth[2:]], ["stiffness", "damping"])

    def test_a_search_that_does_not_end_is_an_error(self):
        truth = np.array([4.0, 0.3])
        with self.assertRaisesRegex(SearchFailed, "No convergence from 1 of 2 starts in 1 iterations"):
            starts = [truth, 3 * truth]
            fit(oscillator, oscillator(truth)[0], np.full(40, 0.01), starts, ["stiffness", "damping"], iterations=1)

        def rough(vectors):  # Falls toward 1 over the difference quotient, and rises wherever a step can end.
            x = np.log(vectors[:, 0]).round(9)
            on_grid = np.isin(x, [0, cloth_calibration.DIFFERENCE, -cloth_calibration.DIFFERENCE])
            return np.where(on_grid, 10 * (1 - x), 11)[:, None] * np.ones(3)

        with self.assertRaisesRegex(SearchFailed, "1 of 1 starts in 1 iterations; 1 found no step that helps"):
            fit(rough, np.zeros(3), np.ones(3), [[1.0]], ["one"])

    def test_a_search_that_runs_away_is_an_error(self):
        with self.assertRaisesRegex(SearchFailed, "factor of 1000 in one"):
            fit(lambda v: np.log(v) * np.ones(3), np.full(3, 50.0), np.ones(3), [[1.0]], ["one"])


class TestClothStripReference(unittest.TestCase):
    def test_small_loads_give_the_linear_beam(self):
        reach, drop = cantilever_tip(1e-3)
        self.assertAlmostEqual(drop / (1e-3 / 8), 1.0, places=4)
        self.assertAlmostEqual(reach, 1.0, places=6)

    def test_released_strip_swings_like_a_cantilever(self):
        """In a weak field the first mode: frequency 1.875^2 sqrt(B / (rho L^4)) and damping ratio w tau / 2."""
        length, density, bending, relaxation = 0.1, 0.2, 1e-4, 0.004
        w = 1.875104**2 * np.sqrt(bending / (density * length**4))
        t = np.linspace(0.02, 4 * np.pi / w, 200)
        load = density * 1e-3 * length**4 / bending
        drop = released_tip(
            t, length=length, density=density, bending=bending, relaxation=relaxation, drag=(0, 0), gravity=1e-3
        )[:, 1]
        about = drop - load / 8
        shape = np.c_[np.cos(w * t), np.sin(w * t)] * np.exp(-w * relaxation / 2 * w * t)[:, None]
        rest = about - shape @ np.linalg.lstsq(shape, about, rcond=None)[0]
        self.assertLess(np.abs(rest).max() / np.abs(about).max(), 0.05)

    def test_chain_keeps_its_energy(self):
        """The kinetic, potential and bending energy fall by what damping and drag take, and stay without them."""
        cells, density, bending, gravity = 8, 0.15, 4e-6, 9.81
        times = np.linspace(0, 0.4, 801)
        for relaxation, drag in ((0, (0, 0)), (0.01, (0.9, 0.3))):
            h, angle, turn = chain_motion(
                times,
                length=0.08,
                density=density,
                bending=bending,
                relaxation=relaxation,
                drag=drag,
                gravity=gravity,
                cells=cells,
            )
            mass = density * h * np.r_[np.ones(cells - 1), 0.5]
            height = -h * np.cumsum(np.sin(angle), axis=0)
            velocity = h * np.cumsum([-np.sin(angle) * turn, -np.cos(angle) * turn], axis=1)
            kinetic = mass @ np.sum(velocity**2, axis=0) / 2
            bent = bending / h * np.sum(np.diff(angle, axis=0, prepend=0.0) ** 2, axis=0) / 2
            self.assertGreater(np.abs(angle).max(), 1.4)  # Far beyond small angles.
            middle = velocity - np.diff(velocity, axis=1, prepend=0.0) / 2
            along = middle[0] * np.cos(angle) - middle[1] * np.sin(angle)
            normal = middle[0] * np.sin(angle) + middle[1] * np.cos(angle)
            power = h * np.sum(drag[0] * np.abs(normal) ** 3 + drag[1] * np.abs(along) ** 3, axis=0)
            power += relaxation * bending / h * np.sum(np.diff(turn, axis=0, prepend=0.0) ** 2, axis=0)
            taken = np.r_[0, np.cumsum(power[1:] + power[:-1]) * times[1] / 2]
            total = kinetic + mass @ height * gravity + bent + taken
            np.testing.assert_allclose(total, 0, atol=1e-4 * kinetic.max())
        self.assertGreater(taken[-1], kinetic.max() / 2)

    def test_released_strip_does_not_depend_on_the_cells(self):
        strip = {"length": 0.08, "density": 0.15, "bending": 1.6e-5, "relaxation": 0.01, "drag": (0.9, 0.05)}
        few, more = (released_tip([0.1, 0.2, 0.3], cells=n, **strip) for n in (7, 14))
        np.testing.assert_allclose(few, more, atol=1e-4)

    def test_released_strip_comes_to_rest_on_the_elastica(self):
        tip = released_tip([2.0], length=0.05, density=0.15, bending=1.6e-5, relaxation=0.05, drag=(1.0, 0.0))[0]
        np.testing.assert_allclose(tip / 0.05, cantilever_tip(0.15 * 9.81 * 0.05**3 / 1.6e-5), atol=2e-3)

    def test_plate_bends_like_a_beam(self):
        """Without a contraction across it: an isotropic one at any angle, an orthotropic one along its axes."""
        for angle, bending, along in (
            (0.0, (3e-4, 1e-4, 0.0, 2e-4), 3e-4),
            (np.pi / 2, (3e-4, 1e-4, 0.0, 2e-4), 1e-4),
            (0.5, (3e-4, 3e-4, 0.0, 1.5e-4), 3e-4),
        ):
            self.assertAlmostEqual(plate_drop(0.05, 0.02, angle, bending, 1.5) / (1.5 * 0.05**4 / (8 * along)), 1.0)


MATERIAL = {
    "surface_density_kg_m2": 0.15,
    "thickness_m": 5e-4,
    "membrane_N_m": [20.0, 20.0, 0.0, 10.0],  # Soft enough for a short linear solve, too stiff to show.
    "bending_N_m": [2.5e-5, 1.6e-5, 0.0, 8e-6],
    "membrane_damping_s": 0.0,
    "bending_damping_s": 0.02,
    "air_drag_kg_m3": [5.0, 0.05],  # Heavy air: it takes a tenth of the drop within 0.1 s.
}
SOFT = {**MATERIAL, "bending_N_m": [2.5e-5, 1e-5, 0.0, 5e-6]}


def small_numerics(**changes):
    """The recipe's numerics for a few cells on the CPU, where the linear solve always runs all of its iterations."""
    numerics = json.loads(run_cloth_calibration.RECIPE.read_text())["numerics"]
    numerics["solver"]["linear_max_iterations"] = 100
    return {**numerics, "settling_step": 0.5, **changes}


def stand_in(test, material):
    """Readings that depend on the material roughly as those of the solver do, for free."""
    b11, b22, b12, b66 = material["bending_N_m"]
    c, s = np.cos(np.radians(test["angle_deg"])), np.sin(np.radians(test["angle_deg"]))
    length = test["length_m"] if "length_m" in test else (test["side_m"] - test["support_m"]) / 2
    load = 1.5 * length**3 / (b11 * c**4 + b22 * s**4 + 2 * (b12 + 2 * b66) * s**2 * c**2)
    if test["kind"] == "drape":
        return np.array([1 / (1 + load / 20)])
    drop = length * load / (8 + load)
    if test["kind"] == "cantilever":
        return np.array([np.sqrt(length**2 - drop**2), drop])
    t, w = np.array(test["times_s"]), np.sqrt(9.81 / length * (1 + 12 / load))
    fade = np.exp(-material["bending_damping_s"] * w**2 * t / 2) / (1 + material["air_drag_kg_m3"][0] * w * t / 3)
    drop = drop * (1 - fade * np.cos(w * t))
    return np.stack([length - drop / 2, drop], axis=1).ravel() / 2


def stand_in_beam(test, material, _):
    reading = stand_in(test, material)
    return reading.reshape(-1, 2) if test["kind"] == "release" else reading


def stand_in_runs(tests, materials, *_, **options):
    # The readings of the finer mesh need the double precision, in which its steps converge.
    if len(materials) == 1 and "tip_m" not in tests[0] and "coefficient" not in tests[0]:
        assert options["precision"] == "fp64", options
    return [np.array([stand_in(test, m) for m in materials]) for test in tests], {
        "CONVERGED": 7,
        "STOPPED_ACCEPTED": 0,
        "STOPPED_SETTLING": 1,
    }


class TestClothCalibration(unittest.TestCase):
    def close(self, *arguments):
        """The runner with the committed recipe and ``stand_in`` for the solver and the beam."""
        quiet = contextlib.redirect_stderr(io.StringIO())
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), quiet:
            with (
                mock.patch.object(run_cloth_calibration, "beam_reading", stand_in_beam),
                mock.patch.object(run_cloth_calibration, "run_tests", stand_in_runs),
                mock.patch.object(cloth_calibration, "run_tests", stand_in_runs),
            ):
                output = Path(folder) / "run"
                recipe = str(run_cloth_calibration.RECIPE)
                code = run_cloth_calibration.main(["--recipe", recipe, "--output", str(output), *arguments])
            criteria = json.loads((output / "criteria.json").read_text())
            expect = {"precision": criteria["precision"], "device": criteria["device"]}
            record = feature_verdict.verdict("cloth-calibration", output / "criteria.json", expect)
            return code, criteria, json.loads((output / "rows.json").read_text()), record

    def test_closure_finds_the_truth(self):
        """Every gate holds from every start; on the CPU it is no acceptance run and no PASS."""
        code, criteria, rows, record = self.close()
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "DIAGNOSTIC", "ERROR"), criteria)
        self.assertEqual(set(criteria["gates"]), set(run_cloth_calibration.GATES))
        self.assertTrue(all(gate["pass"] for gate in criteria["gates"].values()), criteria["gates"])
        for name in ("bending_error", "damping_error", "drag_error", "start_spread", "drape_error"):
            self.assertLess(criteria["gates"][name]["value"], 5e-3, name)
        self.assertEqual(
            [t["source"]["kind"] for t in rows["problem"]["tests"]],
            ["analytic"] * 2 + ["simulation"] + ["analytic", "simulation"],
        )
        self.assertEqual(rows["result"]["material"]["air_drag_kg_m3"][1], 0.05)
        self.check_starts(rows)

    def check_starts(self, rows):
        """Every search began at the truth of the recipe times its factors, whatever the data."""
        recipe = json.loads(run_cloth_calibration.RECIPE.read_text())
        truth = [1.6e-5, 9e-6, 5e-6, 0.01, 0.9]
        for start, factors in zip(rows["result"]["per_start"], recipe["start_factors"], strict=True):
            np.testing.assert_allclose(start["start"], np.multiply(truth, factors))

    def test_only_the_acceptance_configuration_passes(self):
        """Its only deviation can be a checkout with changes, in which nobody accepts anything."""
        full = ["--device", "cuda:0", "--precision", "fp32", "--use-cuda-graph"]
        _, criteria, *_ = self.close(*full)
        self.assertLessEqual(set(criteria["deviations"]), {"a checkout with uncommitted changes"})
        self.assertEqual(criteria["verdict"], "DIAGNOSTIC" if criteria["deviations"] else "PASS")
        for change, name in (
            (full[:-1], "use_cuda_graph"),
            ([*full, "--precision", "fp64"], "precision"),
            ([*full, "--device", "cpu"], "device"),
        ):
            _, criteria, *_ = self.close(*change)
            self.assertEqual(criteria["verdict"], "DIAGNOSTIC")
            self.assertTrue(any(name in deviation for deviation in criteria["deviations"]), criteria["deviations"])

    def test_a_run_without_a_result_is_told_apart(self):
        """The steps taken so far are kept; only a step that failed is a hard failure."""
        steps = {"CONVERGED": 5, "STOPPED_ACCEPTED": 3, "STOPPED_SETTLING": 1}
        for failure, hard in (
            (SearchFailed("no"), 0),
            (StepFailed("step"), 1),
            (RuntimeError("not at rest"), 0),
            (PoorFit("poor", {}), 0),
        ):

            def fail(*_, counts, failure=failure, **__):
                counts.update(steps)
                raise failure

            with self.subTest(failure), mock.patch.object(run_cloth_calibration, "calibrate", fail):
                _, criteria, _, record = self.close()
                self.assertEqual((criteria["verdict"], record["status"]), ("FAIL", "FAIL"))
                self.assertEqual(criteria["publication_counts"]["HARD_FAILURE"], hard)
                self.assertEqual(criteria["gates"]["stopped_steps"]["value"], 3)
                self.assertIn(type(failure).__name__, criteria["error"])

    def find(self, change=lambda problem: None, runs=stand_in_runs):
        """The outcome of the tool for the problem of the recipe after ``change``, with ``stand_in`` for the solver."""
        with (
            mock.patch.object(run_cloth_calibration, "beam_reading", stand_in_beam),
            mock.patch.object(run_cloth_calibration, "run_tests", stand_in_runs),
        ):
            problem = run_cloth_calibration.make_problem(json.loads(run_cloth_calibration.RECIPE.read_text()))
        change(problem)
        quiet = contextlib.redirect_stderr(io.StringIO())
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), quiet:
            (Path(folder) / "problem.json").write_text(json.dumps(problem))
            with mock.patch.object(cloth_calibration, "run_tests", runs):
                code = cloth_calibration.main([str(Path(folder) / "problem.json"), "--output", folder + "/run"])
            return code, json.loads((Path(folder) / "run" / "calibration.json").read_text())

    def test_outcomes_of_the_tool(self):
        """A material that misses a test, one the tests leave open and a solver that refuses one are no results."""
        code, record = self.find()
        self.assertEqual((code, record["status"], record["stopped_at_result"]), (0, "FOUND", 0))
        self.assertGreater(record["publication_counts"]["CONVERGED"], 0)

        def bend(problem):  # Three millimeters at the end of the track, as no material does.
            track = next(t for t in problem["tests"] if t["kind"] == "release")["tip_m"]
            for k, tip in enumerate(track):
                tip[0] -= 3e-3 * (-1) ** k

        code, record = self.find(bend)
        self.assertEqual((code, record["status"]), (1, "POOR_FIT"))
        self.assertRegex(record["error"], r"The best material misses .* \([34][.\d]*\): .*above 3")
        self.assertIn("bending.warp", record["parameters"])
        code, record = self.find(lambda p: p.update(fit=[*p["fit"], "bending_coupling"]))
        self.assertEqual((code, record["status"]), (1, "FAILED"))

        def refuse(tests, materials, *_, **__):
            raise ValueError("bending is not positive")

        code, record = self.find(runs=refuse)
        self.assertEqual((code, record["status"]), (1, "FAILED"))
        self.assertIn("ValueError: bending is not positive", record["error"])
        code, record = self.find(lambda p: p.update(tests=[t for t in p["tests"] if t["kind"] != "release"]))
        self.assertEqual((code, record["status"]), (1, "NOT_IDENTIFIABLE"))
        self.assertGreater(record["publication_counts"]["CONVERGED"], 0)

    def test_gates_take_the_worst_of_their_group(self):
        """Each parameter, start and drape that is off shows in its gate."""
        recipe = json.loads(run_cloth_calibration.RECIPE.read_text())
        exact = dict(zip(recipe["fit"], [1.6e-5, 9e-6, 5e-6, 0.01, 0.9], strict=True))
        counts = {"CONVERGED": 9, "STOPPED_ACCEPTED": 2, "STOPPED_SETTLING": 5, "HARD_FAILURE": 1}

        def gates(off=None, spread=None, difference=0.0):
            # The spread of the parameters does not count the starts that ended elsewhere; the gate does.
            found = {n: {"value": v * (1.5 if n == off else 1), "spread": 0.0} for n, v in exact.items()}
            ends = [{"value": [v * np.exp(0.3 * k * (n == spread)) for n, v in exact.items()]} for k in (0, 1)]
            tests = {"warp": {}, "drape": {"difference": 0.001}, "other": {"difference": difference}}
            return run_cloth_calibration.values(
                recipe, {"parameters": found, "tests": tests, "per_start": ends}, counts
            )

        self.assertEqual((gates()["stopped_steps"], gates()["hard_failures"]), (2, 1))
        self.assertEqual(gates(difference=-0.2)["drape_error"], 0.2)
        for name in exact:
            wrong = next(g for g, prefix in run_cloth_calibration.GROUPS.items() if name.startswith(prefix))
            self.assertAlmostEqual(gates(spread=name)["start_spread"], 0.3)
            for gate in run_cloth_calibration.GROUPS:
                self.assertAlmostEqual(gates(off=name)[gate], np.log(1.5) if gate == wrong else 0.0, msg=(name, gate))

    def test_beam_readings(self):
        """A strip along the weft bends with the weft stiffness; there is no beam for one on the bias."""
        truth = json.loads(run_cloth_calibration.RECIPE.read_text())["truth"]
        entry = {"name": "a", "kind": "cantilever", "angle_deg": 90, "length_m": 0.045}
        beam = 0.045 * np.array(cantilever_tip(0.15 * 9.81 * 0.045**3 / 9e-6))
        np.testing.assert_allclose(run_cloth_calibration.beam_reading(entry, truth, 9.81), beam)
        # The air that moves along makes the strip slower and no heavier.
        release, damped = {**entry, "kind": "release", "times_s": [0.03, 2.0]}, {**truth, "bending_damping_s": 0.1}
        free, slow = (
            run_cloth_calibration.beam_reading({**release, "air_mass_kg_m2": m}, damped, 9.81) for m in (0, 0.05)
        )
        self.assertLess(slow[0, 1], 0.8 * free[0, 1])
        np.testing.assert_allclose(slow[1], beam, atol=1e-4)
        with self.assertRaisesRegex(ValueError, "test 'a': no beam for a strip off the axes"):
            run_cloth_calibration.beam_reading({**entry, "angle_deg": 45}, truth, 9.81)
        with self.assertRaisesRegex(ValueError, "or with coupled bending"):
            coupled = {**truth, "bending_N_m": [1.6e-5, 9e-6, 1e-6, 5e-6]}
            run_cloth_calibration.beam_reading(entry, coupled, 9.81)

    def test_cells_and_time_steps_are_extrapolated(self):
        """Errors of the square of the cell and of the first and second power of the step vanish, test by test."""

        class Scene:
            def __init__(self, sheets, *, cells, **_):
                self.counts = {"CONVERGED": 1, "STOPPED_ACCEPTED": 0, "STOPPED_SETTLING": 2}
                self.size = np.array([(t["length_m"], m["surface_density_kg_m2"]) for t, m, _ in sheets])
                self.cell = cloth_calibration.cell_size(self.size[:, 0], cells) / self.size[:, 0]

            def tips(self, _):
                return self.size + 3 * self.cell[:, None] ** 2

            def rest(self, *_):
                pass

            def release(self, duration, dt):
                clock = dt * np.arange(round(duration / dt) + 2)
                return clock, np.sin(5 * clock)[:, None, None] * self.tips(None) + 2 * dt - 40 * dt**2

        def tests(kind, lengths, **extra):
            return [{"kind": kind, "angle_deg": 0, "length_m": x, "width_m": 0.01, **extra} for x in lengths]

        materials = [{**MATERIAL, "surface_density_kg_m2": x} for x in (0.1, 0.2, 0.3)]
        times = [0.013, 0.05, 0.09]
        entries = [*tests("release", (0.05, 0.06), times_s=times), *tests("cantilever", (0.03, 0.04))]
        with mock.patch.object(cloth_calibration, "ClampedScene", Scene):
            found, counts = cloth_calibration.run_tests(entries, materials, small_numerics(cells=6, release_dt_s=0.002))
        self.assertEqual(counts, {"CONVERGED": 4, "STOPPED_ACCEPTED": 0, "STOPPED_SETTLING": 8})
        for entry, part in zip(entries, found, strict=True):
            swing = np.sin(5 * np.array(times)) if entry["kind"] == "release" else np.ones(1)
            exact = [np.outer(swing, (entry["length_m"], m["surface_density_kg_m2"])).ravel() for m in materials]
            np.testing.assert_allclose(part, exact, atol=1e-6)

    def scene(self, steps):
        """A scene without a solver: each entry of ``steps`` is how far the only vertex moves, or None for a stop."""
        scene, steps = object.__new__(cloth_calibration.ClampedScene), iter(steps)
        place = np.zeros((1, 3), dtype=np.float32)

        def step(*_, **__):
            move = next(steps)
            scene.solver.last_stats = SimpleNamespace(step_generation=0, converged=move is not None)
            place[0, 0] += move or 0.0

        state = SimpleNamespace(particle_q=SimpleNamespace(numpy=place.copy))
        scene.solver = SimpleNamespace(
            step=step,
            create_state=lambda **_: state,
            get_contact_forces=lambda _: None,
            last_stats=SimpleNamespace(step_generation=0),
        )
        scene.source, scene.control, scene.reads = state, None, [[0]]
        scene.counts = dict.fromkeys(cloth_calibration.LABELS, 0)
        return scene, steps

    def test_stopped_steps_and_rest(self):
        """Rest takes five slow converged steps in a row; a stop on the way is counted apart from one of a release."""

        def label(stats, *_, **__):
            return "CONVERGED" if stats.converged else "STOPPED_ACCEPTED"

        slow = 1e-5
        with mock.patch.object(cloth_calibration, "publication", label):
            scene, left = self.scene([slow] * 4 + [1.0, slow, slow, None] + [slow] * 6)
            scene.rest(1.0, 1.0, 1.0)
            self.assertEqual(list(left), [slow])
            self.assertEqual(scene.counts, {"CONVERGED": 12, "STOPPED_ACCEPTED": 0, "STOPPED_SETTLING": 1})
            with self.assertRaisesRegex(RuntimeError, "did not come to rest in 6 steps"):
                self.scene([1.0] * 6)[0].rest(1.0, 1.0, 1.0, steps=6)
            scene, _ = self.scene([slow, None, slow])
            scene.release(0.3, 0.1)
            self.assertEqual(scene.counts, {"CONVERGED": 2, "STOPPED_ACCEPTED": 1, "STOPPED_SETTLING": 0})

    def test_wrong_data_fail_only_the_damping(self):
        code, criteria, rows, record = self.close("--data", "wrong-damping")
        self.check_starts(rows)
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "FAIL", "FAIL"))
        self.assertEqual([k for k, gate in criteria["gates"].items() if not gate["pass"]], ["damping_error"])
        self.assertAlmostEqual(criteria["gates"]["damping_error"]["value"], np.log(2), places=2)

    def test_drape_mesh(self):
        """The support line lies midway between the two fixed columns and the outline runs once around the sheet."""
        points, faces, fixed, outline = cloth_calibration.drape_mesh(0.3, 0.18, 3)
        cell = 0.06 / 3.5
        reach = np.abs(points[:, :2]).max(axis=1)
        self.assertEqual(sorted(set(reach[fixed].round(9))), sorted({round(0.09 + s * cell / 2, 9) for s in (-1, 1)}))
        self.assertAlmostEqual(reach[~fixed].min(), 0.09 + 1.5 * cell)
        edges = points[faces[:, 1:]] - points[faces[:, :1]]
        area = np.cross(edges[:, 0], edges[:, 1])[:, 2] / 2
        self.assertGreater(area.min(), 0)
        self.assertAlmostEqual(area.sum(), 0.3**2 - (0.18 - cell) ** 2)
        x, y = points[outline, :2].T
        self.assertAlmostEqual(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2, 0.3**2)
        self.assertEqual(len(set(outline)), len(outline))

    def test_bad_problems_are_named(self):
        test = {
            "name": "a",
            "kind": "cantilever",
            "angle_deg": 0,
            "length_m": 0.05,
            "width_m": 0.02,
            "sigma_m": 5e-4,
            "tip_m": [0.03, 0.03],
            "source": {"kind": "measured"},
        }
        track = {"times_s": [0.1, 0.2], "tip_m": [[0.03, 0.03], [None, 0.03]]}
        release = {**test, **track, "kind": "release", "air_mass_kg_m2": 0}
        np.testing.assert_array_equal(np.isnan(cloth_calibration.check_test(release, 10)), [False, False, True, False])
        same = {"kind": "simulation", "cell_m": 0.05 / 10.5}
        for change, message in (
            ({"kind": "tension"}, "kind 'tension'"),
            ({"length_m": 0}, "length_m must be a positive"),
            ({"sigma_m": None}, "sigma_m must be a positive"),
            ({"tip_m": [0.05, 0.05]}, "farther from the clamp"),
            ({"tip_m": [0.05]}, "must be .reach, drop."),
            ({"source": None}, "source.kind must be"),
            ({"source": same}, "same mesh only return its own errors"),
            ({"source": {"kind": "simulation"}}, "source.cell_m"),
            ({**release, "times_s": [0.2, 0.1]}, "times_s must rise"),
            ({**release, "times_s": [0.1]}, "each of the 1 times"),
            ({**track, "kind": "release"}, "a measured release needs air_mass_kg_m2"),
            ({**release, "air_mass_kg_m2": -0.02}, "air_mass_kg_m2 must be a positive"),
            ({"air_mass_kg_m2": 0.02}, "air_mass_kg_m2 belongs to a release"),
        ):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "test 'a': .*" + message):
                cloth_calibration.check_test({**test, **change}, 10)
        cloth_calibration.check_test({**test, "source": {"kind": "simulation", "cell_m": 0.05 / 20.5}}, 10)
        drape = {"name": "d", "kind": "drape", "angle_deg": 0, "side_m": 0.3, "support_m": 0.18}
        self.assertIsNone(cloth_calibration.check_drape(drape, 10))
        for change, message in (
            ({"support_m": 0.3}, "must be smaller than side_m"),
            ({"coefficient": 0.5}, "source.kind must be"),
            ({"coefficient": 0.5, "source": {"kind": "simulation", "cell_m": 0.06 / 10.5}}, "same mesh"),
        ):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "test 'd': .*" + message):
                cloth_calibration.check_drape({**drape, **change}, 10)
        problem = {"schema": cloth_calibration.SCHEMA, "units": "SI", "material": MATERIAL, "tests": [test]}
        numerics = {"cells": 10, "settling_step": 0.1}
        for kind, change, message in (
            ("cantilever", {"cells": 1}, "cells must be a whole number from 2, got 1"),
            ("cantilever", {"settling_step": 0}, "settling_step must be a positive"),
            ("release", {}, "release_dt_s must be a positive"),
            ("drape", {"drape_cells": 10.5}, "drape_cells must be a whole number from 1, got 10.5"),
            ("drape", {"drape_cells": 10}, "drape_starts must be a whole number from 1, got None"),
        ):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "numerics: " + message):
                cloth_calibration.check_numerics({**numerics, **change}, [kind])
        problem["numerics"] = numerics
        for names, message in ((["bending.wrap"], "unknown: .'bending.wrap'."), (["bending.coupling"], "the start of")):
            with self.subTest(names), self.assertRaisesRegex(ValueError, message):
                cloth_calibration.calibrate({**problem, "fit": names})

    def test_values_are_set_in_a_copy(self):
        changed = cloth_calibration.with_values(MATERIAL, ["bending.weft", "bending_damping"], [1.0, 2.0])
        self.assertEqual((changed["bending_N_m"], changed["bending_damping_s"]), ([2.5e-5, 1.0, 0.0, 8e-6], 2.0))
        self.assertEqual(MATERIAL["bending_N_m"][1], 1.6e-5)


def options_on(device):
    return {"device": device, "use_cuda_graph": device.is_cuda, "precision": "fp32" if device.is_cuda else "fp64"}


def test_strips_rest_on_the_elastica(test, device):
    """Two strips of two cloths on two cells; their drops differ by more than the error of so few."""
    tests = [{"kind": "cantilever", "angle_deg": 90, "length_m": x, "width_m": 0.01} for x in (0.04, 0.03)]
    found, counts = cloth_calibration.run_tests(tests, [MATERIAL, SOFT], small_numerics(cells=2), **options_on(device))
    test.assertEqual(counts["STOPPED_ACCEPTED"], 0)
    for entry, tips in zip(tests, found, strict=True):
        length = entry["length_m"]
        for bending, tip in zip((1.6e-5, 1e-5), tips, strict=True):
            beam = length * np.array(cantilever_tip(0.15 * 9.81 * length**3 / bending))
            np.testing.assert_allclose(tip, beam, atol=0.05 * length)


def test_strip_on_the_bias_bends_like_a_plate(test, device):
    """The twist stiffness and the coupling, which no beam contains; four cells leave 1 to 4 % of the drop."""
    material = {**MATERIAL, "bending_N_m": [4e-4, 2e-4, 6e-5, 1.2e-4]}
    tests = [{"kind": "cantilever", "angle_deg": a, "length_m": 0.04, "width_m": 0.016} for a in (45, -45)]
    found, _ = cloth_calibration.run_tests(tests, [material], small_numerics(cells=4), **options_on(device))
    for entry, tips in zip(tests, found, strict=True):
        plate = plate_drop(0.04, 0.016, np.radians(entry["angle_deg"]), material["bending_N_m"], 0.15 * 9.81)
        np.testing.assert_allclose(tips[0, 1], plate, rtol=0.05)


def test_released_strip_follows_the_beam(test, device):
    """The first swing on few cells, with the cells and the time steps extrapolated away, without and with the mass of
    the air."""
    entry = {"name": "a", "kind": "release", "angle_deg": 90, "length_m": 0.04, "width_m": 0.01}
    tests = [{**entry, "times_s": [0.03, 0.06, 0.1]}, {**entry, "times_s": [0.03, 0.07, 0.12], "air_mass_kg_m2": 0.06}]
    numerics = small_numerics(cells=4, release_dt_s=0.005)
    found, counts = cloth_calibration.run_tests(tests, [MATERIAL], numerics, **options_on(device))
    test.assertEqual(counts["STOPPED_ACCEPTED"], 0)
    for entry, track in zip(tests, found, strict=True):
        beam = run_cloth_calibration.beam_reading(entry, MATERIAL, 9.81)
        # The damping, the drag and the mass of the air each move the end by 3 mm.
        np.testing.assert_allclose(track[0].reshape(-1, 2), beam, atol=2.5e-4)


def test_drape_depends_on_the_stiffness(test, device):
    """A stiff sheet covers nearly all of the floor under its overhang and a soft one much less."""
    numerics = small_numerics(drape_cells=2, drape_starts=2, settling_step=0.1)
    sheet = {"kind": "drape", "angle_deg": 0, "side_m": 0.18, "support_m": 0.06}
    stiff = cloth_calibration.with_values(MATERIAL, ["bending.warp", "bending.weft", "bending.twist"], [1e-2] * 3)
    numerics["solver"]["linear_max_iterations"] = 2000
    (found,), _ = cloth_calibration.run_tests([sheet], [stiff, MATERIAL], numerics, **options_on(device))
    test.assertEqual(found.shape, (2, 2))
    # The soft sheet has more than one rest, so its two starts need not agree.
    test.assertGreater(found[0].min(), 0.99)
    test.assertLess(found[1].max(), found[0].min() - 0.2)


class TestClothCalibrationRuns(unittest.TestCase):
    """The solver runs of the calibration; the drape takes minutes on the CPU."""


for device in get_test_devices():
    functions = [
        test_strips_rest_on_the_elastica,
        test_strip_on_the_bias_bends_like_a_plate,
        test_released_strip_follows_the_beam,
    ]
    if device.is_cuda:
        functions.append(test_drape_depends_on_the_stiffness)
    for function in functions:
        add_function_test(TestClothCalibrationRuns, function.__name__, function, devices=[device])


if __name__ == "__main__":
    unittest.main()
