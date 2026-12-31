# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""cloth_calibration: the search finds known parameters and refuses what the readings do not fix, the references match
closed solutions, and the strips of the solver match the references."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from newton._src.solvers.monolithic.material_inputs import orthotropic_bending, orthotropic_membrane
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import (
    cloth_calibration,
    feature_verdict,
    render_cloth_calibration,
    run_cloth_calibration,
)
from scripts.monolithic_reference.cloth_calibration import (
    CoarseMesh,
    NotIdentifiable,
    PoorFit,
    SearchFailed,
    StepFailed,
    fit,
)
from scripts.monolithic_reference.cloth_oracle import orthotropic_pull
from scripts.monolithic_reference.cloth_strip_reference import (
    cantilever_tip,
    chain_motion,
    clamped_pull,
    plate_drop,
    released_tip,
)

TENSION = run_cloth_calibration.RECIPE.with_name("cloth_tension_v1.json")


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

    def test_a_search_goes_around_what_has_no_readings(self):
        """A trial step to where there are none is not taken, nor a difference from there; a minimum beyond the edge is
        an error."""

        def lines(edge, top=np.inf):
            def predict(vectors):
                x = np.log(vectors[:, 0])
                # Steep at first, so that the first step goes too far.
                readings = np.stack([np.arctan(3 * x), 0 * x, 0 * x], axis=1)
                return np.where(((x < edge) | (x > top))[:, None], np.inf, readings)

            return predict

        result = fit(lines(-1.0), np.zeros(3), np.full(3, 1e-2), [np.exp([0.8])], ["one"])
        self.assertAlmostEqual(np.log(result["value"][0]), 0.0, delta=1e-3)
        result = fit(lines(-0.02), np.zeros(3), np.full(3, 1e-2), [np.exp([0.8])], ["one"])
        self.assertAlmostEqual(np.log(result["value"][0]), 0.0, delta=1e-3)
        # The slope there is 3, also from the readings of one side.
        self.assertAlmostEqual(result["standard_error"][0], 1e-2 / 3, delta=1e-4)
        with self.assertRaisesRegex(SearchFailed, "No convergence from 1 of 1 starts"):
            fit(lines(0.2), np.zeros(3), np.full(3, 1e-2), [np.exp([0.8])], ["one"], iterations=60)
        # None at all, none but above the start and none but at it.
        for edges in ((np.inf,), (0.82,), (0.79, 0.81)):
            with self.subTest(edges), self.assertRaisesRegex(SearchFailed, "at the edge of the materials"):
                fit(lines(*edges), np.zeros(3), np.full(3, 1e-2), [np.exp([0.8])], ["one"])

    def test_a_search_follows_a_narrow_valley(self):
        """Long strips see C11 - C12^2 / C22 and the wide one little more, so the coupling may move with the others and
        shows with its square: a whole step goes too far and a damped one leaves the valley."""

        def forces(vectors):
            c11, c22, c12, c66 = vectors.T
            wide = 0.25 * (c11 - 0.5 * c12**2 / c22)
            readings = [0.1 * (c11 - 0.85 * c12**2 / c22), 0.1 * (c22 - 0.85 * c12**2 / c11), 0.5 * c66, wide]
            return np.concatenate([np.outer(r, (0.002, 0.004, 0.008)) for r in readings], axis=1)

        truth, names = np.array([900.0, 400.0, 120.0, 15.0]), ["warp", "weft", "coupling", "shear"]
        for factors in ((1.0, 1.0, 0.3, 1.0), (1.0, 1.0, 3.0, 1.0), (0.5, 0.5, 0.5, 0.5), (2.0, 2.0, 2.0, 2.0)):
            with self.subTest(factors):
                result = fit(forces, forces(truth[None])[0], np.full(12, 1e-3), [truth * factors], names)
                np.testing.assert_allclose(result["value"], truth, rtol=5e-3)
                self.assertLessEqual(result["iterations"], 12)

    def test_a_reading_that_is_not_a_number_is_an_error(self):
        """It is no material that the solver does not take."""

        def predict(vectors):
            return np.where(vectors[:, :1] < 1.99, np.nan, vectors[:, :1] * np.ones(3))

        with self.assertRaisesRegex(SearchFailed, "A reading is not a number at one = 1.9"):
            fit(predict, np.zeros(3), np.ones(3), [[2.0]], ["one"])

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

    def test_long_pulled_strips_forget_their_clamps(self):
        """What the clamps add to the force falls with the length; without them it is the uniform state of the oracle,
        which knows the energy of a triangle and nothing of polynomials."""
        woven, film = (900.0, 400.0, 60.0, 15.0), (400.0, 500.0, 200.0, 250.0)
        for membrane, angle, tension in (
            (woven, 0.0, 18.0),
            (woven, np.pi / 2, 8.0),
            (woven, np.pi / 4, 1.2),
            (film, np.pi / 4, 9.0),
        ):
            stretch, narrow, _ = orthotropic_pull(membrane, angle, tension)
            short, long = (
                clamped_pull(membrane, angle, stretch - 1, length=k * 0.02, width=0.02, degree=16) for k in (10, 20)
            )
            self.assertGreater(short[0], long[0])
            np.testing.assert_allclose((2 * long - short) / 0.02, [tension, narrow], rtol=3e-3)

    def test_pulled_strip_does_not_depend_on_the_degree(self):
        size = {"length": 0.1, "width": 0.04}
        coarse, fine = (clamped_pull((900.0, 400.0, 60.0, 15.0), 0.8, 0.02, **size, degree=n) for n in (16, 24))
        np.testing.assert_allclose(coarse, fine, rtol=1e-3)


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


def stand_in_pull(membrane, angle, strain, *, length, width):
    """The force and the width at small strains: of a free strip if it is longer than wide, else of one that cannot
    narrow."""
    c11, c22, c12, c66 = membrane
    if width > length:
        assert angle == 0
        return width * strain * c11, width
    c, s = np.cos(angle), np.sin(angle)
    soft = (c22 * c**4 + c11 * s**4 - 2 * c12 * s**2 * c**2) / (c11 * c22 - c12**2) + s**2 * c**2 / c66
    return width * strain / soft, width


def stand_in(test, material):
    """Readings that depend on the material roughly as those of the solver do, for free."""
    if test["kind"] == "tension":
        angle, size = np.radians(test["angle_deg"]), {"length": test["length_m"], "width": test["width_m"]}
        return np.array([stand_in_pull(material["membrane_N_m"], angle, e, **size)[0] for e in test["strains"]])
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
    if len(materials) == 1 and not {"tip_m", "coefficient", "force_N"} & set(tests[0]):
        assert options["precision"] == "fp64", options
    if tests[0]["kind"] == "tension":
        options["changes"][:] = [4e-4 * (1 + test["angle_deg"]) for test in tests]
    return [np.array([stand_in(test, m) for m in materials]) for test in tests], {
        "CONVERGED": 7,
        "STOPPED_ACCEPTED": 0,
        "STOPPED_SETTLING": 1,
    }


class TestClothCalibration(unittest.TestCase):
    def close(self, *arguments, recipe=run_cloth_calibration.RECIPE):
        """The runner with a committed recipe and ``stand_in`` for the solver and the references."""
        quiet = contextlib.redirect_stderr(io.StringIO())
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), quiet:
            with (
                mock.patch.object(run_cloth_calibration, "beam_reading", stand_in_beam),
                mock.patch.object(run_cloth_calibration, "clamped_pull", stand_in_pull),
                mock.patch.object(run_cloth_calibration, "stored_reading", lambda *_: None),
                mock.patch.object(run_cloth_calibration, "run_tests", stand_in_runs),
                mock.patch.object(cloth_calibration, "run_tests", stand_in_runs),
            ):
                output = Path(folder) / "run"
                code = run_cloth_calibration.main(["--recipe", str(recipe), "--output", str(output), *arguments])
            criteria = json.loads((output / "criteria.json").read_text())
            expect = {"precision": criteria["precision"], "device": criteria["device"]}
            record = feature_verdict.verdict("cloth-calibration", output / "criteria.json", expect)
            return code, criteria, json.loads((output / "rows.json").read_text()), record

    def test_closure_finds_the_truth(self):
        """Every gate holds from every start; on the CPU it is no acceptance run and no PASS."""
        code, criteria, rows, record = self.close()
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "DIAGNOSTIC", "ERROR"), criteria)
        self.assertEqual(set(criteria["gates"]), set(run_cloth_calibration.RECIPES["cloth_calibration_v1.json"]))
        self.assertTrue(all(gate["pass"] for gate in criteria["gates"].values()), criteria["gates"])
        for name in ("bending_error", "damping_error", "drag_error", "start_spread", "drape_error"):
            self.assertLess(criteria["gates"][name]["value"], 5e-3, name)
        self.assertEqual(
            [t["source"]["kind"] for t in rows["problem"]["tests"]],
            ["analytic"] * 2 + ["simulation"] + ["analytic", "simulation"],
        )
        self.assertEqual(rows["result"]["material"]["air_drag_kg_m3"][1], 0.05)
        self.check_starts(rows)

    def test_closure_finds_the_membrane(self):
        code, criteria, rows, record = self.close(recipe=TENSION)
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "DIAGNOSTIC", "ERROR"), criteria)
        self.assertEqual(set(criteria["gates"]), set(run_cloth_calibration.RECIPES[TENSION.name]))
        self.assertTrue(all(gate["pass"] for gate in criteria["gates"].values()), criteria["gates"])
        self.assertFalse([d for d in criteria["deviations"] if "recipe" in d])
        for gate in ("membrane_error", "coupling_error", "start_spread", "coupling_spread"):
            self.assertLess(criteria["gates"][gate]["value"], 2e-3)
        changes = {name: test["mesh_change"] for name, test in rows["result"]["tests"].items()}
        self.assertEqual(changes, {"warp": 4e-4, "weft": 4e-4 * 91, "bias": 4e-4 * 46, "wide": 4e-4})
        self.assertEqual(rows["result"]["material"]["bending_N_m"], [1.6e-5, 9e-6, 0.0, 5e-6])
        code, criteria, rows, record = self.close("--data", "wrong-shear", recipe=TENSION)
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "FAIL", "FAIL"))
        self.assertEqual([k for k, gate in criteria["gates"].items() if not gate["pass"]], ["membrane_error"])
        self.assertAlmostEqual(criteria["gates"]["membrane_error"]["value"], np.log(2), places=2)
        np.testing.assert_allclose(rows["result"]["material"]["membrane_N_m"], [900, 400, 120, 30], rtol=2e-3)

    def test_figures_show_the_search_and_the_fit(self):
        """From either output, which they leave as it was; the curves are the readings and those of the material."""
        for recipe in (run_cloth_calibration.RECIPE, TENSION):
            with self.subTest(recipe.name), tempfile.TemporaryDirectory() as folder:
                rows = self.close(recipe=recipe)[2]
                (Path(folder) / "rows.json").write_text(json.dumps(rows))
                self.assertEqual(render_cloth_calibration.render(folder), ["search.png", "fit.png"])
                self.assertEqual(json.loads((Path(folder) / "rows.json").read_text()), rows)
                self.assertGreater(min(f.stat().st_size for f in (Path(folder) / "media").iterdir()), 10000)
                problem, result, closed = render_cloth_calibration.load(folder)
                self.assertTrue(closed)
                for test in problem["tests"]:
                    for label, x, read, _, model in render_cloth_calibration.series(
                        test, result["tests"][test["name"]]
                    ):
                        self.assertEqual({len(x), len(read)}, {len(model)}, (test["name"], label))
                        np.testing.assert_allclose(model, read, rtol=2e-2, atol=2e-2)
                for start in result["per_start"]:
                    self.assertEqual((start["path"][0], start["path"][-1]), (start["start"], start["value"]))
                    self.assertTrue(2 < len(start["path"]) <= result["iterations"] + 1)
        _, record = self.find(recipe=TENSION)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "calibration.json").write_text(json.dumps(record))
            self.assertFalse(render_cloth_calibration.load(folder)[2])
            render_cloth_calibration.render(folder, Path(folder) / "figures")
            self.assertEqual({f.name for f in (Path(folder) / "figures").iterdir()}, {"search.png", "fit.png"})
            for broken in ({"status": "FAILED"}, {**record, "problem": None}):
                (Path(folder) / "calibration.json").write_text(json.dumps(broken))
                with self.assertRaisesRegex(ValueError, "no result to draw"):
                    render_cloth_calibration.load(folder)
            del record["per_start"][0]["path"]
            (Path(folder) / "calibration.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "no path of the search"):
                render_cloth_calibration.load(folder)

    def test_a_recipe_by_another_name_does_not_pass(self):
        """Neither one without gates nor a changed copy under the committed name."""
        recipe = json.loads(TENSION.read_text())
        with tempfile.TemporaryDirectory() as folder:
            loose = {name: {"limit": 9.0, "op": "le"} for name in recipe["gates"]}
            for name, gates in (("own.json", {}), (TENSION.name, loose)):
                (Path(folder) / name).write_text(json.dumps({**recipe, "gates": gates}))
                full = ["--device", "cuda:0", "--precision", "fp32", "--use-cuda-graph"]
                _, criteria, *_ = self.close(*full, recipe=Path(folder) / name)
                self.assertEqual(criteria["verdict"], "FAIL" if name == "own.json" else "DIAGNOSTIC")
                self.assertTrue([d for d in criteria["deviations"] if d.startswith("not the recipe cloth_")])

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

    def test_a_refused_result_does_not_pass(self):
        """What the tool refuses fails the closure, even with every parameter within its gate."""
        for kind in (PoorFit, CoarseMesh):

            def refuse(*arguments, kind=kind, **options):
                raise kind("refused", cloth_calibration.calibrate(*arguments, **options))

            with self.subTest(kind), mock.patch.object(run_cloth_calibration, "calibrate", refuse):
                code, criteria, rows, record = self.close(recipe=TENSION)
                self.assertTrue(all(gate["pass"] for gate in criteria["gates"].values()), criteria["gates"])
                self.assertEqual((code, criteria["verdict"], record["status"]), (1, "FAIL", "FAIL"))
                self.assertEqual(criteria["error"], f"{kind.__name__}: refused")
                self.assertIn("membrane.warp", rows["result"]["parameters"])

    def find(self, change=lambda problem: None, runs=stand_in_runs, recipe=run_cloth_calibration.RECIPE):
        """The outcome of the tool for the problem of the recipe after ``change``, with ``stand_in`` for the solver."""
        with (
            mock.patch.object(run_cloth_calibration, "beam_reading", stand_in_beam),
            mock.patch.object(run_cloth_calibration, "clamped_pull", stand_in_pull),
            mock.patch.object(run_cloth_calibration, "stored_reading", lambda *_: None),
            mock.patch.object(run_cloth_calibration, "run_tests", stand_in_runs),
        ):
            problem = run_cloth_calibration.make_problem(json.loads(recipe.read_text()))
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

    def test_cells_too_large_for_a_pulled_strip_are_an_error(self):
        """Judged for the material found, not for those on the way there."""

        def runs(limit):
            def run(tests, materials, *arguments, changes, **options):
                result = stand_in_runs(tests, materials, *arguments, changes=changes, **options)
                changes[2] = limit if len(materials) == 1 else 0.5
                return result

            return run

        code, record = self.find(runs=runs(0.049), recipe=TENSION)
        self.assertEqual((code, record["status"]), (0, "FOUND"), record.get("error"))
        self.assertEqual(record["tests"]["bias"]["mesh_change"], 0.049)
        code, record = self.find(runs=runs(0.06), recipe=TENSION)
        self.assertEqual((code, record["status"]), (1, "COARSE_MESH"))
        self.assertIn("The cells are too large for bias (6 %): ", record["error"])
        self.assertIn("membrane.warp", record["parameters"])

    def test_long_strips_do_not_fix_the_coupling(self):
        """Without the wide strip it has to be given, and a wrong value moves the others without a misfit."""

        def narrow(problem):
            problem["tests"] = [test for test in problem["tests"] if test["name"] != "wide"]

        code, record = self.find(narrow, recipe=TENSION)
        self.assertEqual((code, record["status"]), (1, "NOT_IDENTIFIABLE"))
        self.assertIn("membrane.coupling", record["error"])

        def give(problem):
            narrow(problem)
            problem["material"]["membrane_N_m"][2] *= 2
            problem["fit"].remove("membrane.coupling")
            problem["start_factors"] = [[1.5, 1.0, 0.5]]

        code, record = self.find(give, recipe=TENSION)
        self.assertEqual((code, record["status"]), (0, "FOUND"))
        self.assertLess(record["misfit"], 1e-3)
        found = [record["parameters"][f"membrane.{name}"]["value"] for name in ("warp", "weft")]
        # C11 - C12^2 / C22 and C22 - C12^2 / C11 are kept.
        moduli = np.array([900.0, 400.0]) * (1 - 120.0**2 / (900 * 400))
        np.testing.assert_allclose(np.array(found) * (1 - 240.0**2 / (found[0] * found[1])), moduli, rtol=1e-3)
        self.assertGreater(found[0], 1.1 * 900)

    def test_the_search_stays_with_materials_the_solver_takes(self):
        """Its own rule for them is that of the solver, and it goes around the others."""
        rng = np.random.default_rng(0)
        counts = [0, 0]
        for _ in range(400):
            membrane, bending = (rng.uniform([-0.1, -0.1, -0.7, -0.1], 1.0) * [1, 1, 0.6, 0.5] for _ in range(2))
            try:
                orthotropic_membrane(membrane, "membrane")
                orthotropic_bending(bending, "bending")
                taken = True
            except ValueError:
                taken = False
            counts[taken] += 1
            material = {"membrane_N_m": membrane, "bending_N_m": bending}
            self.assertEqual(cloth_calibration.is_allowed(material), taken, material)
        self.assertGreater(min(counts), 40)
        starts = {"start_factors": [[1.0, 1.0, 4.0, 1.0]]}
        code, record = self.find(lambda problem: problem.update(starts), recipe=TENSION)
        self.assertEqual((code, record["status"]), (1, "FAILED"))
        self.assertIn("does not take the material of the start membrane.warp 900,", record["error"])

        refused = []

        def soft(material):
            refused.append(material["membrane_N_m"][3] > 15.9)
            return not refused[-1]

        def runs(tests, materials, *arguments, **options):
            self.assertTrue(all(material["membrane_N_m"][3] <= 15.9 for material in materials))
            return stand_in_runs(tests, materials, *arguments, **options)

        # The first step from a third of the shear stiffness goes to four times that, beyond the edge set here.
        starts = {"start_factors": [[1.0, 1.0, 1.0, 0.3]]}
        with mock.patch.object(cloth_calibration, "is_allowed", soft):
            code, record = self.find(lambda problem: problem.update(starts), runs=runs, recipe=TENSION)
        self.assertEqual((code, record["status"]), (0, "FOUND"), record.get("error"))
        self.assertTrue(any(refused))
        self.assertAlmostEqual(record["parameters"]["membrane.shear"]["value"], 15.0, delta=0.05)

    def test_tests_are_solved_once_for_materials_they_cannot_tell_apart(self):
        """A pulled strip knows only the membrane, one at rest no damping."""
        first = {}

        def runs(tests, materials, *arguments, **options):
            first.setdefault(tests[0]["kind"], len(materials))
            return stand_in_runs(tests, materials, *arguments, **options)

        pulled = json.loads(TENSION.read_text())["tests"][0]
        force = stand_in_pull(
            json.loads(TENSION.read_text())["truth"]["membrane_N_m"], 0.0, 0.01, length=0.1, width=0.04
        )

        def change(problem):
            problem["material"]["membrane_N_m"] = [900.0, 400.0, 60.0, 15.0]
            problem["fit"].append("membrane.warp")
            problem["start_factors"] = [[*factors, 1.0] for factors in problem["start_factors"][:1]]
            problem["numerics"]["tension_cells"] = 4
            entry = {**pulled, "strains": [0.01], "force_N": [float(force[0])], "source": {"kind": "measured"}}
            problem["tests"].append({k: v for k, v in entry.items() if k not in ("data", "name")})

        _, record = self.find(change, runs=runs)
        self.assertEqual(record["status"], "FOUND", record.get("error"))
        # The differences around one start with six parameters: two sides of each and the middle.
        self.assertEqual((first["release"], first["cantilever"], first["tension"]), (13, 9, 3))
        # A test without a name goes by its number.
        self.assertIn("mesh_change", record["tests"]["5"])

    def test_gates_take_the_worst_of_their_group(self):
        """Each parameter, start and drape that is off shows in its gate."""
        recipe = json.loads(run_cloth_calibration.RECIPE.read_text())
        exact = dict(zip(recipe["fit"], [1.6e-5, 9e-6, 5e-6, 0.01, 0.9], strict=True))
        counts = {"CONVERGED": 9, "STOPPED_ACCEPTED": 2, "STOPPED_SETTLING": 5, "HARD_FAILURE": 1}

        def gates(off=None, spread=None, difference=0.0, recipe=recipe, exact=exact):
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
            for gate in ("bending_error", "damping_error", "drag_error"):
                self.assertAlmostEqual(gates(off=name)[gate], np.log(1.5) if gate == wrong else 0.0, msg=(name, gate))
            self.assertNotIn("coupling_spread", gates())
        recipe = json.loads(TENSION.read_text())
        exact = dict(zip(recipe["fit"], recipe["truth"]["membrane_N_m"], strict=True))
        for name in exact:
            found = gates(spread=name, recipe=recipe, exact=exact)
            apart = [0.3, 0.0] if name == "membrane.coupling" else [0.0, 0.3]
            np.testing.assert_allclose([found["coupling_spread"], found["start_spread"]], apart, atol=1e-12)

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

            def rest(self, *_, **__):
                pass

            def release(self, duration, dt):
                clock = dt * np.arange(round(duration / dt) + 2)
                return clock, np.sin(5 * clock)[:, None, None] * self.tips(None) + 2 * dt - 40 * dt**2

        class Pulled:
            def __init__(self, sheets, *, cells, gravity, **_):
                assert gravity == 0
                self.counts = {"CONVERGED": 1, "STOPPED_ACCEPTED": 0, "STOPPED_SETTLING": 0}
                self.force = np.array([t["width_m"] * m["surface_density_kg_m2"] * e for t, m, e in sheets])
                self.force += 0.3 / np.prod(cells)

            def pull(self, _):
                return self.force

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
        entries = [{**tests("tension", (0.1,))[0], "width_m": w, "strains": e} for w, e in ((2.0, [3, 4]), (5.0, [6]))]
        with mock.patch.object(cloth_calibration, "ClampedScene", Pulled):
            changes = ["old"]
            numerics = small_numerics(tension_cells=6)
            found, _ = cloth_calibration.run_tests(entries, materials, numerics, changes=changes)
        # The least force changes most: 0.6 and 3 without cells get 0.1 from the larger ones and 0.05 from the others.
        np.testing.assert_allclose(changes, [0.7 / 0.65 - 1, 3.1 / 3.05 - 1])
        for part, exact in zip(found, ([[0.6, 0.8], [1.2, 1.6], [1.8, 2.4]], [[3.0], [6.0], [9.0]]), strict=True):
            np.testing.assert_allclose(part, exact)

    def test_many_pulled_strips_take_turns(self):
        """No scene has more vertices than allowed but one of a single strip, and the forces stay in their order."""
        scenes = []

        class Pulled:
            def __init__(self, sheets, *, cells, **_):
                strips = [(t["length_m"], t["width_m"]) for t, _, _ in sheets]
                scenes.append([len(cloth_calibration.tension_mesh(*strip, *cells)[0]) for strip in strips])
                self.counts = {"CONVERGED": 1, "STOPPED_ACCEPTED": 0, "STOPPED_SETTLING": 0}
                self.force = np.array([t["width_m"] * m["membrane_N_m"][0] * e for t, m, e in sheets])

            def pull(self, _):
                return self.force

        tests = [
            {"kind": "tension", "angle_deg": 0, "length_m": 0.1, "width_m": w, "strains": e}
            for w, e in ((0.02, [0.01, 0.02, 0.03]), (0.2, [0.01, 0.02]))
        ]
        materials = [cloth_calibration.with_values(MATERIAL, ["membrane.warp"], [x]) for x in (300.0, 400.0)]
        small, large = (len(cloth_calibration.tension_mesh(0.1, w, 4, 1)[0]) for w in (0.02, 0.2))
        self.assertGreater(large, 2 * small)
        with mock.patch.object(cloth_calibration, "ClampedScene", Pulled):
            for limit, expected in (
                (10**6, [[small] * 6 + [large] * 4]),
                (2 * small, [[small] * 2] * 3 + [[large]] * 4),
            ):
                scenes.clear()
                with mock.patch.object(cloth_calibration, "LARGEST_SCENE", limit):
                    counts = {}
                    found = cloth_calibration._pull(tests, materials, small_numerics(), (4, 1), counts, {})
                self.assertEqual(scenes, expected)
                self.assertEqual(counts["CONVERGED"], len(scenes))
                for test, forces in zip(tests, found, strict=True):
                    exact = np.outer([300.0, 400.0], test["strains"]) * test["width_m"]
                    np.testing.assert_allclose(forces, exact)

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
        scene.source, scene.control, scene.firsts, scene.reads = state, None, [0], [[0]]
        scene.counts = dict.fromkeys(cloth_calibration.LABELS, 0)
        return scene, steps

    def test_stopped_steps_and_rest(self):
        """Rest takes a quarter of a swing of slow converged steps, at least five; a stop on the way is counted apart from one of a release."""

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

    def test_a_strip_is_stopped_where_it_passes_its_rest(self):
        """Two sheets that swing with little damping, one of them slower and with a fixed vertex, are read at their places
        of rest and not where they turn. The brake takes a fraction of the steps, and no sheet is stopped by another."""
        rates, places, dt = np.array([0.0, 0.7, 1.3]), np.array([0.0, 0.02, 0.01]), 0.05
        stopped = []

        def swinging():
            scene = object.__new__(cloth_calibration.ClampedScene)
            q, v = np.zeros((3, 3), dtype=np.float32), np.zeros((3, 3), dtype=np.float32)

            def step(*_, dt, **__):
                # One implicit step of z'' = -w^2 (z - rest) - 0.05 z'.
                v[:, 2] = (v[:, 2] - dt * rates**2 * (q[:, 2] - places)) / (1 + 0.05 * dt + (rates * dt) ** 2)
                q[:] += dt * v

            state = SimpleNamespace(
                particle_q=SimpleNamespace(numpy=q.copy),
                particle_qd=SimpleNamespace(numpy=v.copy, assign=lambda new: v.__setitem__(slice(None), new)),
            )
            scene.solver = SimpleNamespace(
                step=step,
                create_state=lambda **_: state,
                reset_state=lambda _, dt: stopped.append(np.flatnonzero(~v.any(axis=1)).tolist()),
                get_contact_forces=lambda _: None,
                last_stats=SimpleNamespace(step_generation=0, converged=True),
            )
            scene.source, scene.control, scene.firsts = state, None, [0, 2]
            scene.counts = dict.fromkeys(cloth_calibration.LABELS, 0)
            return scene

        with mock.patch.object(cloth_calibration, "publication", lambda *_, **__: "CONVERGED"):
            steps = []
            for brake in (True, False):
                scene = swinging()
                q = scene.rest(1.0, 1.0, dt, brake=brake)
                steps.append(scene.counts["CONVERGED"])
                # The largest swing of the slower sheet that stays below the limit for a quarter of a swing time pi / 2
                # around its turning point.
                np.testing.assert_allclose(q[:, 2], places, atol=2e-4 / (0.7 * np.sin(0.7 * np.pi / 4)))
            self.assertLess(3 * steps[0], steps[1])
        # Vertex 0 is always still, so the first sheet alone gives [0, 1] and the second [0, 2].
        self.assertEqual({tuple(s) for s in stopped} - {(0, 1, 2)}, {(0, 1), (0, 2)})

    def test_a_pulled_strip_is_read_at_rest(self):
        """The force counts after a converged step that changed it by less than a ten thousandth."""

        def label(stats, *_, **__):
            return "CONVERGED" if stats.converged else "STOPPED_ACCEPTED"

        with mock.patch.object(cloth_calibration, "publication", label):
            # The force is the place of the only vertex, times two for the second direction that must not count.
            scene, left = self.scene([1.0, 1e-3, None, 5e-5, 9.0])
            scene.solver.get_cloth_clamp_forces = lambda state: state.particle_q.numpy() * [1, 0, 0] + [0, 5, 7]
            self.assertAlmostEqual(scene.pull(1.0)[0], 1.00105, places=6)
            self.assertEqual(list(left), [9.0])
            self.assertEqual(scene.counts, {"CONVERGED": 3, "STOPPED_ACCEPTED": 0, "STOPPED_SETTLING": 1})
            scene, _ = self.scene([1.0] * 4)
            scene.solver.get_cloth_clamp_forces = lambda state: state.particle_q.numpy()
            with self.assertRaisesRegex(RuntimeError, "pulled strips did not come to rest in 4 steps"):
                scene.pull(1.0, steps=4)

    def test_tension_mesh(self):
        """Both ends are held, the cells are nearly square and the finer mesh splits each into four."""
        coarse, fine = (cloth_calibration.tension_mesh(0.1, 0.025, 5, finer) for finer in (1, 2))
        for (points, faces, fixed), rows in ((coarse, 1), (fine, 2)):
            edges = points[faces[:, 1:]] - points[faces[:, :1]]
            area = np.cross(edges[:, 0], edges[:, 1])[:, 2] / 2
            np.testing.assert_allclose(area, area.mean())
            self.assertAlmostEqual(area.sum(), 0.1 * 0.025)
            self.assertEqual(len(faces), 4 * 5 * rows * rows)
            self.assertEqual(sorted(set(points[fixed][:, 0])), [0.0, 0.1])
            self.assertEqual(fixed.sum(), 2 * (rows + 1))
            self.assertEqual(sorted(set(faces.ravel())), list(range(len(points))))
        grid = {tuple(p) for p in fine[0].round(9)}
        self.assertTrue({tuple(p) for p in coarse[0].round(9)} <= grid)

    def test_wrong_data_fail_only_the_damping(self):
        code, criteria, rows, record = self.close("--data", "wrong-damping")
        self.check_starts(rows)
        self.assertEqual((code, criteria["verdict"], record["status"]), (1, "FAIL", "FAIL"))
        self.assertEqual([k for k, gate in criteria["gates"].items() if not gate["pass"]], ["damping_error"])
        self.assertAlmostEqual(criteria["gates"]["damping_error"]["value"], np.log(2), places=2)

    def test_readings_of_the_recipe_are_not_made_again(self):
        """But for data whose doubled value they depend on, and where the recipe holds none."""
        recipe = json.loads(run_cloth_calibration.RECIPE.read_text())
        bias, drape = recipe["tests"][2], recipe["tests"][4]
        solved = []

        def runs(tests, *arguments, **options):
            solved.append(tests[0]["name"])
            return stand_in_runs(tests, *arguments, **options)

        with mock.patch.object(run_cloth_calibration, "run_tests", runs):
            for data in ("true", "wrong-damping"):
                tests = run_cloth_calibration.make_problem(recipe, data=data)["tests"]
                self.assertEqual((tests[2]["tip_m"], tests[4]["coefficient"]), (bias["tip_m"], drape["coefficient"]))
                sources = [{"kind": "simulation", "cell_m": cell} for cell in (0.045 / 40.5, 0.06 / 20.5)]
                self.assertEqual([tests[2]["source"], tests[4]["source"]], sources)
            self.assertEqual(solved, [])
            run_cloth_calibration.make_problem(recipe, data="wrong-shear")
            self.assertEqual(solved, ["bias", "drape"])
            del bias["tip_m"]
            tests = run_cloth_calibration.make_problem(recipe)["tests"]
            self.assertEqual(solved, ["bias", "drape", "bias"])
            np.testing.assert_allclose(tests[2]["tip_m"], stand_in(tests[2], recipe["truth"]))
            released = {**recipe["tests"][3], "data": "mesh", "tip_m": [[0.0, 0.0]] * 40}
            run_cloth_calibration.make_problem({**recipe, "tests": [released]}, data="wrong-damping")
            self.assertEqual(solved[3:], ["warp release"])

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
        pulled = {"kind": "tension", "strains": [0.01, 0.02], "force_N": [0.1, None], "sigma_N": 1e-3}
        np.testing.assert_array_equal(np.isnan(cloth_calibration.check_test({**test, **pulled}, 10)), [False, True])
        for change, message in (
            ({"kind": "shear"}, "kind 'shear' is none of cantilever, release, tension"),
            ({"kind": "tension"}, "sigma_N must be a positive"),
            ({**pulled, "strains": [0.02, 0.01]}, "strains must rise from above 0"),
            ({**pulled, "strains": [0.0, 0.01]}, "strains must rise from above 0"),
            ({**pulled, "strains": [0.5, 1.0]}, "strains are fractions of the length, at most 0.2, got 1"),
            ({**pulled, "strains": [0.01, np.inf]}, "strains are fractions of the length, at most 0.2, got inf"),
            ({**pulled, "force_N": [0.1]}, "a force for each of the 2 strains"),
            ({**pulled, "force_N": [None, None]}, "force_N has no reading"),
            ({**pulled, "source": {"kind": "simulation", "cell_m": 0.05 / 14}}, "same mesh only return its own"),
            ({"length_m": 0}, "length_m must be a positive"),
            ({"sigma_m": None}, "sigma_m must be a positive"),
            ({"tip_m": [0.05, 0.05]}, "farther from the clamp"),
            ({"tip_m": [0.05]}, "must be .reach, drop."),
            ({"tip_m": [None, None]}, "tip_m has no reading"),
            ({**release, "tip_m": [[None, None]] * 2}, "tip_m has no reading"),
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
            ("tension", {"tension_cells": 7}, "tension_cells must be an even number from 2, got 7"),
            ("tension", {}, "tension_cells must be an even number from 2, got None"),
            ("drape", {"drape_cells": 10.5}, "drape_cells must be a whole number from 1, got 10.5"),
            ("drape", {"drape_cells": 10}, "drape_starts must be a whole number from 1, got None"),
        ):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "numerics: " + message):
                cloth_calibration.check_numerics({**numerics, **change}, [kind])
        problem["numerics"] = numerics
        with self.assertRaisesRegex(ValueError, "material: membrane_N_m needs four stiffnesses"):
            isotropic = {**MATERIAL, "membrane_N_m": [50.0, 20.0]}
            cloth_calibration.calibrate({**problem, "material": isotropic, "fit": ["bending.warp"]})
        with self.assertRaisesRegex(ValueError, "tests: more than one is named 'a', 'b'; the results go by name"):
            again = [{**test, "name": name} for name in "bacab"]
            cloth_calibration.calibrate({**problem, "tests": again, "fit": ["bending.warp"]})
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
    # The rest looks at each strip on its own.
    sheets = [({**tests[0], "width_m": width}, MATERIAL, None) for width in (0.02, 0.08, 0.02)]
    solver = small_numerics()["solver"]
    scene = cloth_calibration.ClampedScene(sheets, cells=2, gravity=9.81, solver=solver, **options_on(device))
    sizes = [len(cloth_calibration.strip_mesh(0.04, entry["width_m"], 2)[0]) for entry, _, _ in sheets]
    test.assertNotEqual(sizes[0], sizes[1])
    test.assertEqual(np.diff(scene.firsts, append=scene.source.particle_count).tolist(), sizes)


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


def test_pulled_strip_follows_the_membrane(test, device):
    """The forces of a woven cloth and of one that is stiffer in shear than an isotropic one, along and off the axes; on
    the bias the clamps alone take a fifth of the first. A mistake in the order of the strips, materials and strains
    would show."""
    cloths = [[900.0, 400.0, 60.0, 15.0], [400.0, 500.0, 200.0, 250.0]]
    strip = {"kind": "tension", "length_m": 0.1, "width_m": 0.04}
    tests = [{**strip, "angle_deg": a, "strains": e} for a, e in ((0, [0.005, 0.02]), (90, [0.01]), (45, [0.01]))]
    tests.append({**strip, "angle_deg": 0, "strains": [0.01], "length_m": 0.05, "width_m": 0.1})
    numerics = small_numerics(tension_cells=4)
    numerics["solver"]["linear_max_iterations"] = 2000
    materials = [{**MATERIAL, "membrane_N_m": cloth} for cloth in cloths]
    found, counts = cloth_calibration.run_tests(tests, materials, numerics, **options_on(device))
    test.assertEqual((counts["STOPPED_ACCEPTED"], counts["STOPPED_SETTLING"]), (0, 0))
    for entry, forces in zip(tests, found, strict=True):
        for cloth, row in zip(cloths, forces, strict=True):
            angle = np.radians(entry["angle_deg"])
            size = {"length": entry["length_m"], "width": entry["width_m"], "degree": 16}
            exact = [clamped_pull(cloth, angle, e, **size)[0] for e in entry["strains"]]
            np.testing.assert_allclose(row, exact, rtol=0.01)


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
        test_pulled_strip_follows_the_membrane,
    ]
    if device.is_cuda:
        functions.append(test_drape_depends_on_the_stiffness)
    for function in functions:
        add_function_test(TestClothCalibrationRuns, function.__name__, function, devices=[device])


if __name__ == "__main__":
    unittest.main()
