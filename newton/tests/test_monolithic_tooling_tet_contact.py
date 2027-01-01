# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Offline judge, survey, recipes, receipts and bitwise tracing for multi-tet contact (P9e PR0)."""

import contextlib
import copy
import hashlib
import importlib
import io
import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

from newton.examples.softbody.monolithic_soft_ball import DENSITY, POISSON_RATIO, YOUNG_MODULUS
from scripts.monolithic_reference import tet_bitwise_trace, tet_contact_criteria, tet_contact_oracle
from scripts.monolithic_reference.tet_contact_criteria import (
    FROZEN_GATES,
    FROZEN_METHOD,
    FROZEN_METHOD_SHA256,
    TET_CONSTANTS,
    Body,
    TetEnergy,
    acceptance_configuration,
    bind_verdict,
    boundary_triangles,
    box_signed_distance,
    check_gates,
    closest_point_triangle,
    elastic_energy_density,
    evaluate,
    graph_replay_growth,
    load_run,
    momentum_contact_force,
    passing_verdict,
    pd_potential,
    plate_energy,
    qualification,
    relative_approach,
    strict_intersections,
    strict_tri_tri,
    surface_signed_distance,
    tet_contact_identity,
    winding_number,
)
from scripts.monolithic_reference.tet_contact_scenes import (
    build_model,
    load_recipe,
    plate_inward,
    tet_contact_supported,
    validate_recipe,
)
from scripts.monolithic_reference.tet_contact_survey import survey
from scripts.monolithic_reference.tet_oracle import material as oracle_material

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "scripts/monolithic_reference/fixtures"
RECIPES = {
    "E1": FIXTURES / "tet_contact_e1_stack_frozen_v1.json",
    "E2": FIXTURES / "tet_contact_e2_balls_frozen_v1.json",
    "E3": FIXTURES / "tet_contact_e3_bin_frozen_v2.json",
    "single": FIXTURES / "tet_contact_single_frozen_v1.json",
}
GATES = json.loads((FIXTURES / "tet_contact_gates_frozen_v2.json").read_text())
# v1 (frozen 2026-11-23, superseded by v2 on 2026-12-03): its energy allowance scales |E| with the gravity potential.
GATES_V1 = json.loads((FIXTURES / "tet_contact_gates_frozen_v1.json").read_text())
# Synthetic trace reports for compare: written by this tool, with an empty end-of-trace identity drift.
TOOL_SHA = hashlib.sha256(tet_bitwise_trace.TOOL.read_bytes()).hexdigest()
# The ladder's first rung (draft gates) is exercised with an explicit draft copy.
DRAFT_GATES = dict(GATES, status="draft")
METHOD = FIXTURES / "tet_contact_method_draft_v1.json"
# The recipes' solver normal_smoothing: what the solver's tet contact takes when the method omits it.
SOLVER_SMOOTHING = json.loads(RECIPES["E1"].read_text())["solver"]["normal_smoothing"]


def _current_constants():
    """The tet contact constants of this working tree (what committed_tet_constants reads at a clean HEAD)."""
    values = {}
    for key, (path, name) in TET_CONSTANTS.items():
        values[key] = tet_contact_criteria._constant_values((ROOT / path).read_text())[name]
    return values


def _tet_config(method=None, **changes):
    """A resolved tet contact configuration as the runner records it: the constants plus the method keys."""
    method = json.loads(METHOD.read_text()) if method is None else method
    tet = method["tet_contact"]
    config = {
        **_current_constants(),
        "normal_stiffness": float(tet["normal_stiffness"]),
        "thickness": float(tet["thickness"]),
        "candidate_padding": float(tet.get("candidate_padding", tet["thickness"])),
        "normal_smoothing": float(tet.get("normal_smoothing", SOLVER_SMOOTHING)),
    }
    config.update(changes)
    return config


def _committed(manifest):
    return _current_constants(), None


MU = YOUNG_MODULUS / (2 * (1 + POISSON_RATIO))
LAMBDA = YOUNG_MODULUS * POISSON_RATIO / ((1 + POISSON_RATIO) * (1 - 2 * POISSON_RATIO))


def _asset(name):
    with np.load(FIXTURES / name, allow_pickle=False) as data:
        return data["vertices"].astype(float), data["tet_indices"].reshape(-1, 4).astype(np.int64)


def _cube(edge=1.0):
    """Unit (or scaled) cube of five tets, centred at the origin."""
    v = np.array(list(itertools.product((0.0, 1.0), repeat=3))) - 0.5
    tets = np.array([[0, 1, 2, 4], [1, 3, 2, 7], [1, 2, 4, 7], [1, 4, 5, 7], [2, 4, 7, 6]])
    return v * edge, tets


class TestTriangleIntersection(unittest.TestCase):
    def tri(self, *points):
        return np.asarray(points, dtype=float)[None]

    def test_crossing_triangles_intersect(self):
        """A triangle piercing another through its interior is a strict intersection."""
        a = self.tri((0, 0, 0), (1, 0, 0), (0, 1, 0))
        b = self.tri((0.2, 0.2, -0.5), (0.2, 0.2, 0.5), (0.6, 0.1, 0.5))
        self.assertTrue(strict_tri_tri(a, b)[0])
        self.assertTrue(strict_tri_tri(b, a)[0])

    def test_separate_triangles(self):
        a = self.tri((0, 0, 0), (1, 0, 0), (0, 1, 0))
        b = self.tri((0.2, 0.2, 0.1), (0.8, 0.1, 0.1), (0.1, 0.8, 0.2))
        self.assertFalse(strict_tri_tri(a, b)[0])
        # Same plane offset by one FP64 step above: still apart.
        c = a + np.array([0.0, 0.0, np.nextafter(0.0, 1.0)])
        self.assertFalse(strict_tri_tri(a, c)[0])

    def test_coplanar_and_shared_features_are_not_strict(self):
        """Coplanar overlap, a shared edge, a shared vertex and a vertex touching the interior are contact only."""
        a = self.tri((0, 0, 0), (1, 0, 0), (0, 1, 0))
        cases = {
            "coplanar overlap": self.tri((0.1, 0.1, 0), (0.9, 0.1, 0), (0.1, 0.9, 0)),
            "shared edge": self.tri((0, 0, 0), (1, 0, 0), (0.3, 0.2, 0.7)),
            "shared vertex": self.tri((0, 0, 0), (-1, 0.3, 0.2), (-0.2, -1, 0.5)),
            "vertex on interior": self.tri((0.2, 0.2, 0), (0.5, 0.2, 1), (0.2, 0.5, 1)),
        }
        for name, b in cases.items():
            with self.subTest(case=name):
                self.assertFalse(strict_tri_tri(a, b)[0])

    def test_edge_through_interior_counts_from_either_side(self):
        """The crossing is found whichever triangle owns the piercing edge (asymmetric T configuration)."""
        a = self.tri((0, 0, 0), (2, 0, 0), (0, 2, 0))
        b = self.tri((0.5, 0.5, -1), (0.5, 0.5, 1), (5, 5, 0.3))
        self.assertTrue(strict_tri_tri(a, b)[0])

    def test_body_pairs(self):
        """Two five-tet cubes: apart, face-touching and interpenetrating."""
        v, tets = _cube()
        rest = np.vstack([v, v])
        tet_all = np.vstack([tets, tets + 8])
        a = Body(0, (0, 8), (0, 5), tet_all, rest)
        b = Body(1, (8, 16), (5, 10), tet_all, rest)
        for shift, expected in ((1.5, False), (1.0, False), (0.7, True)):
            with self.subTest(shift=shift):
                x = np.vstack([v, v + np.array([shift, 0.1, 0.05])])
                self.assertEqual(len(strict_intersections(a, b, x)[0]) > 0, expected)


class TestSignedDistance(unittest.TestCase):
    def test_closest_point_regions(self):
        """Face, edge and vertex regions of the closest-point query against analytic answers."""
        a, b, c = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])
        cases = {
            (0.2, 0.2, 0.5): (0.2, 0.2, 0.0),
            (-1.0, -1.0, 0.0): (0.0, 0.0, 0.0),
            (2.0, -0.5, 0.0): (1.0, 0.0, 0.0),
            (0.5, -1.0, 0.3): (0.5, 0.0, 0.0),
            (1.0, 1.0, 0.0): (0.5, 0.5, 0.0),
            (-0.5, 0.5, 0.0): (0.0, 0.5, 0.0),
            (-0.2, 3.0, 0.0): (0.0, 1.0, 0.0),
        }
        for point, expected in cases.items():
            q, bary = closest_point_triangle(np.array(point), a, b, c)
            np.testing.assert_allclose(q, expected, atol=1e-15)
            np.testing.assert_allclose(bary.sum(), 1.0, atol=1e-15)

    def test_cube_matches_box_distance(self):
        """The 40 mm cube asset surface is the box itself: signed distances match the analytic box SDF."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        tris = v[boundary_triangles(tets, v)]
        rng = np.random.default_rng(3)
        points = rng.uniform(-0.024, 0.024, size=(400, 3))
        # The analytic box of the asset's own (float32) corner coordinates.
        lo, hi = v.min(axis=0), v.max(axis=0)
        exact = box_signed_distance(points, (lo + hi) / 2, np.eye(3), (hi - lo) / 2)
        d, _, _, inside, _ = surface_signed_distance(points, tris, reach=0.05)
        np.testing.assert_allclose(d, exact, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(inside, exact < 0)
        self.assertGreater(np.count_nonzero(inside), 50)
        self.assertGreater(np.count_nonzero(~inside), 50)

    def test_ball_matches_sphere_within_facet_bound(self):
        """Signed distances to the ball asset match |p| - R within the facet sagitta of the tessellation."""
        v, tets = _asset("soft_ball/ball_r3.npz")
        tris = v[boundary_triangles(tets, v)]
        radius = 0.020
        # Hausdorff bound between the inscribed polyhedron and the sphere: deepest facet below the sphere.
        centroid_q, _ = closest_point_triangle(np.zeros((len(tris), 3)), tris[:, 0], tris[:, 1], tris[:, 2])
        bound = float(np.max(radius - np.linalg.norm(centroid_q, axis=1)))
        self.assertLess(bound, 0.05 * radius)
        rng = np.random.default_rng(5)
        directions = rng.normal(size=(300, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        radii = np.concatenate(
            [rng.uniform(0.3 * radius, radius - 2 * bound, 150), rng.uniform(radius + bound, 0.03, 150)]
        )
        points = directions * radii[:, None]
        d, _, _, inside, _ = surface_signed_distance(points, tris, reach=0.03)
        # Asset coordinates are float32: allow their rounding (about 1e-9 m) on top of the facet bound.
        np.testing.assert_array_less(np.abs(d - (radii - radius)), bound + 1e-8)
        np.testing.assert_array_equal(inside, radii < radius)

    def test_deep_point_distance_is_an_upper_bound(self):
        """A deep inside point far from every candidate triangle keeps an upper-bound distance and is flagged."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        tris = v[boundary_triangles(tets, v)]
        half = float(v.max())
        # The near point selects only +z face candidates; the deep point is 10 mm from the +x face.
        points = np.array([[0.0, 0.0, half - 0.0005], [0.01, 0.0, 0.0]])
        d, _, _, inside, deep = surface_signed_distance(points, tris, reach=0.001)
        np.testing.assert_array_equal(inside, [True, True])
        np.testing.assert_array_equal(deep, [False, True])
        exact = box_signed_distance(points, np.zeros(3), np.eye(3), v.max(axis=0))
        self.assertAlmostEqual(d[0], exact[0], delta=1e-15)
        self.assertGreater(-d[1], -exact[1] + 0.005)  # depth over-estimated: an upper bound

    def test_winding_number(self):
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        tris = v[boundary_triangles(tets, v)]
        w = winding_number(np.array([[0, 0, 0], [0.019, -0.019, 0.01], [0.03, 0, 0], [0, 0, -0.05]]), tris)
        np.testing.assert_allclose(w, [1, 1, 0, 0], atol=1e-12)

    def test_boundary_and_samples(self):
        """Outward boundary of the cube asset: 192 triangles, area 6 x 0.04^2, P1Q3 weights sum to the area."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        body = Body(0, (0, len(v)), (0, len(tets)), tets, v)
        self.assertEqual(len(body.triangles), 192)
        half = v.max(axis=0)  # float32 asset coordinates: 0.02 to within 1e-9
        np.testing.assert_allclose(
            body.sample_weight.sum(), 8 * (half[0] * half[1] + half[1] * half[2] + half[0] * half[2]), rtol=1e-12
        )
        tri = v[body.triangles]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertTrue(np.all(np.einsum("ij,ij->i", normals, tri.mean(axis=1)) > 0))
        samples = body.samples(v)
        np.testing.assert_allclose(samples[0], (2 / 3) * tri[0, 0] + (1 / 6) * (tri[0, 1] + tri[0, 2]), atol=1e-15)


class TestEnergyAndForce(unittest.TestCase):
    def test_elastic_density_matches_tet_oracle(self):
        rng = np.random.default_rng(11)
        f = np.eye(3) + 0.2 * rng.normal(size=(20, 3, 3))
        f = f[np.linalg.det(f) > 0.2]
        for model, smith in (("smith_log_stabilized", True), ("kim_stable_no_log", False)):
            ours = elastic_energy_density(f, MU, LAMBDA, model)
            reference = [oracle_material(g, MU, LAMBDA, smith)[0] for g in f]
            np.testing.assert_allclose(ours, reference, rtol=1e-13, atol=1e-12)
            self.assertAlmostEqual(float(elastic_energy_density(np.eye(3)[None], MU, LAMBDA, model)[0]), 0.0, places=12)

    def test_consistent_kinetic_energy_matches_assembled_mass(self):
        v, tets = _cube(0.04)
        topology = _topology([v], [tets], density=DENSITY)
        energy = TetEnergy(topology, "smith_log_stabilized", "consistent")
        rng = np.random.default_rng(2)
        vel = rng.normal(size=v.shape)
        mass = np.zeros((len(v), len(v)))
        for ids, volume in zip(tets, energy.volume, strict=True):
            mass[np.ix_(ids, ids)] += DENSITY * volume / 20 * (np.ones((4, 4)) + np.eye(4))
        expected = 0.5 * np.einsum("ia,ij,ja->", vel, mass, vel)
        self.assertAlmostEqual(energy.kinetic(vel), expected, delta=1e-14 * abs(expected))
        # Row sums equal the lumped masses, so momentum is the same with either mass.
        np.testing.assert_allclose(mass.sum(axis=1), topology["particle_mass"], rtol=1e-13)

    def test_momentum_contact_force(self):
        mass = np.array([1.0, 2.0])
        g = np.array([0.0, 0.0, -10.0])
        rest = np.zeros((2, 3))
        np.testing.assert_allclose(momentum_contact_force(mass, rest, rest, 0.01, g), [0, 0, 30.0])
        falling = rest + np.array([0.0, 0.0, -0.1])
        np.testing.assert_allclose(momentum_contact_force(mass, rest, falling, 0.01, g), [0, 0, 0.0], atol=1e-12)

    def test_stack_judge_positive_and_negative(self):
        """Synthetic resting stacks: balanced, without load path, overlapping and energy-gaining records."""
        with tempfile.TemporaryDirectory() as directory:
            good = _write_stack(Path(directory) / "good", gap=0.0003)
            criteria, _ = evaluate(load_run(good), DRAFT_GATES)
            gates = criteria["gates"]
            self.assertAlmostEqual(gates["force_balance_ratio"]["value"], 1.0, places=9)
            self.assertTrue(gates["force_balance_ratio"]["pass"])
            self.assertEqual(gates["strict_intersection_max_pairs_per_frame"]["value"], 0)
            # Float32 asset coordinates: the 0.3 mm gap holds to about 1e-9 m.
            self.assertAlmostEqual(gates["envelope_intrusion_peak_m"]["value"], 0.0002, delta=1e-8)
            self.assertTrue(gates["envelope_intrusion_peak_m"]["pass"])
            self.assertTrue(gates["energy_nonincrease"]["pass"])
            self.assertEqual(criteria["verdict"], "PASS_ON_DRAFT_GATES")
            no_load = _write_stack(Path(directory) / "no-load", gap=0.0003, ground_carries="bottom")
            gates = evaluate(load_run(no_load), GATES)[0]["gates"]
            self.assertAlmostEqual(gates["force_balance_ratio"]["value"], 0.0, places=9)
            self.assertFalse(gates["force_balance_ratio"]["pass"])
            # Offset sideways: exactly aligned overlapping cubes cross only through coplanar faces and edges,
            # which the strict test does not count (the intrusion criterion still sees them).
            aligned = _write_stack(Path(directory) / "aligned", gap=-0.002)
            criteria = evaluate(load_run(aligned), GATES)[0]
            self.assertEqual(criteria["gates"]["strict_intersection_max_pairs_per_frame"]["value"], 0)
            self.assertFalse(criteria["gates"]["envelope_intrusion_peak_m"]["pass"])
            deep = _write_stack(Path(directory) / "deep", gap=-0.002, shift=(0.003, 0.002))
            criteria = evaluate(load_run(deep), GATES)[0]
            self.assertGreater(criteria["gates"]["strict_intersection_max_pairs_per_frame"]["value"], 0)
            self.assertAlmostEqual(criteria["gates"]["envelope_intrusion_peak_m"]["value"], 0.0025, delta=1e-8)
            self.assertGreater(criteria["diagnostics"]["inside_samples_max"], 0)
            self.assertEqual(criteria["verdict"], "FAIL")
            hot = _write_stack(Path(directory) / "hot", gap=0.0003, kick=0.1)
            gates = evaluate(load_run(hot), GATES)[0]["gates"]
            self.assertFalse(gates["energy_nonincrease"]["pass"])

    def test_energy_gate_ignores_the_gravity_origin(self):
        """Gates v2: a 5e-5 J kick in the rest phase fails wherever the scene sits. Under v1 the allowance scales
        |E| with the gravity potential, so the same record passes once the scene (ground included) is 1 m higher."""
        with tempfile.TemporaryDirectory() as directory:
            probe = _write_stack(Path(directory) / "probe", gap=0.0003)
            top_mass = np.load(probe / "topology.npz")["particle_mass"][250:].sum()
            kick = float(np.sqrt(2.0 * 5e-5 / top_mass))
            reports = {}
            for lift in (0.0, 1.0):
                run = _write_stack(Path(directory) / f"lift{lift}", gap=0.0003, kick=kick, lift=lift)
                for name, gates in (("v1", GATES_V1), ("v2", GATES)):
                    criteria = evaluate(load_run(run), gates)[0]
                    reports[name, lift] = criteria["gates"]["energy_nonincrease"]["phases"]["rest"]
            for lift in (0.0, 1.0):
                self.assertAlmostEqual(reports["v2", lift]["max_frame_increment_J"], 5e-5, delta=1e-12)
                self.assertFalse(reports["v2", lift]["pass"])
            self.assertAlmostEqual(reports["v2", 0.0]["tolerance_J"], reports["v2", 1.0]["tolerance_J"], delta=1e-15)
            self.assertAlmostEqual(
                reports["v2", 0.0]["relative_basis_J"], reports["v2", 1.0]["relative_basis_J"], delta=1e-12
            )
            self.assertFalse(reports["v1", 0.0]["pass"])
            self.assertTrue(reports["v1", 1.0]["pass"])

    def test_energy_gate_bounds_the_net_change(self):
        """Gates v2: a steady gain of 0.6e-6 J per frame stays under the 1e-6 J frame allowance but adds 1.8e-6 J
        over the rest phase, which v2 fails and v1 (frame increments only) passes."""
        with tempfile.TemporaryDirectory() as directory:
            probe = _write_stack(Path(directory) / "probe", gap=0.0003)
            top_mass = np.load(probe / "topology.npz")["particle_mass"][250:].sum()
            speeds = {step: float(np.sqrt(2.0 * 0.6e-6 * (step - 1) / top_mass)) for step in (2, 3, 4)}
            run = _write_stack(Path(directory) / "ramp", gap=0.0003, kick=speeds)
            v1 = evaluate(load_run(run), GATES_V1)[0]["gates"]["energy_nonincrease"]["phases"]["rest"]
            v2 = evaluate(load_run(run), GATES)[0]["gates"]["energy_nonincrease"]["phases"]["rest"]
            self.assertAlmostEqual(v2["max_frame_increment_J"], 0.6e-6, delta=1e-12)
            self.assertAlmostEqual(v2["net_change_J"], 1.8e-6, delta=1e-12)
            self.assertEqual(v2["tolerance_J"], 1e-6)
            self.assertFalse(v2["pass"])
            self.assertTrue(v1["pass"])

    def test_gates_energy_options_are_checked(self):
        """An energy option value the judge does not implement is an error, not ignored."""
        for field in ("relative_basis", "net_increase"):
            with self.subTest(field=field):
                gates = json.loads(json.dumps(GATES))
                gates["energy"][field] = "something_else"
                with self.assertRaisesRegex(ValueError, f"energy.{field}"):
                    check_gates(gates)

    def test_split_force_field_and_sign(self):
        """The published tet-contact split field decides the balance, with its sign: down on the bottom body."""
        with tempfile.TemporaryDirectory() as directory:
            for sign, ratio in ((1.0, 1.0), (-1.0, -1.0)):
                run = _write_stack(Path(directory) / f"split{sign}", gap=0.0003, tet_contact="method", split=sign)
                criteria = evaluate(load_run(run), GATES)[0]
                balance = criteria["gates"]["force_balance_ratio"]
                self.assertEqual(balance["source"], "tet_contact_particle_force")
                self.assertAlmostEqual(balance["value"], ratio, places=12)
                self.assertAlmostEqual(balance["supported_reaction_ratio_mean"], ratio, places=12)
                # The supported blocks rest, so their momentum balance carries their weight: it agrees with the
                # published split when its sign is right and shows the discrepancy when it is not.
                self.assertAlmostEqual(balance["momentum_reaction_ratio_mean"], 1.0, places=9)
                self.assertAlmostEqual(balance["momentum_minus_split_ratio"], 1.0 - ratio, places=9)
                self.assertEqual(balance["pass"], sign > 0)

    def test_tet_penalty_law_must_be_bound(self):
        """Tet contact on: the tet-tet energy needs the solver's resolved configuration in the manifest, bound to
        the constants at the run's commit; without it the energy criterion is NOT_AVAILABLE, not defaulted. Bound,
        it is the solver's law recomputed (alpha-rule P1Q3 and vertex samples, soft minimum, C-IE penalty): equal to
        a per-sample evaluation with the oracle's ``soft_min`` over every triangle of the other body."""
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(tet_contact_criteria, "committed_tet_constants", _committed),
        ):
            run = _write_stack(Path(directory) / "unbound", gap=0.0003, tet_contact="method", split=1.0)
            criteria = evaluate(load_run(run), GATES)[0]
            self.assertNotIn("energy_nonincrease", criteria["gates"])
            self.assertEqual(criteria["diagnostics"]["energy_nonincrease"]["status"], "NOT_AVAILABLE")
            self.assertIn("tet_contact_config", criteria["diagnostics"]["energy_nonincrease"]["reason"])
            self.assertFalse(criteria["qualification"]["tet_identity_bound"])
            method = json.loads(METHOD.read_text())
            method["tet_contact"]["normal_smoothing"] = 0.0
            config = _tet_config(method)
            run = _write_stack(
                Path(directory) / "bound", gap=0.0003, tet_contact="method", split=1.0, method=method, config=config
            )
            loaded = load_run(run)
            criteria, series = evaluate(loaded, GATES)
            self.assertTrue(criteria["qualification"]["tet_identity_bound"], criteria["qualification"])
            self.assertTrue(criteria["gates"]["energy_nonincrease"]["pass"])
            bodies = tet_contact_criteria.make_bodies(loaded.topology)
            x = loaded.frames["x"][0]
            expected = 0.0
            for src, dst in itertools.permutations(bodies, 2):
                tri = dst.triangles
                for points, weights in src.tet_samples(x, config["vertex_fraction"]).values():
                    sign = np.where(winding_number(points, dst.tri_points(x)) > 0.5, -1.0, 1.0)
                    for point, weight, s in zip(points, weights, sign, strict=True):
                        result = tet_contact_oracle.soft_min(
                            point,
                            x,
                            tri,
                            kappa=config["distance_smoothing"],
                            window=config["distance_window"],
                            terms=config["distance_terms"],
                            taper=config["distance_taper"],
                        )
                        expected += (
                            config["direction_weight"]
                            * weight
                            * tet_contact_criteria.penalty(
                                s * result["D"] - config["thickness"], config["normal_stiffness"], 0.0
                            )
                        )
            self.assertGreater(expected, 0.0)
            self.assertAlmostEqual(series["tet_penalty"][0], expected, delta=1e-12 * expected)
            # Two interfaces, 0.2 mm compression on both faces, weight 0.5 per direction, before the soft-minimum
            # offset (vertex samples over the other face's tied ring) and the rim shares of the vertex samples.
            area = 0.04**2
            planar = 2 * 2 * 0.5 * area * 6.0e6 * 0.0002**2 / 2
            self.assertGreater(series["tet_penalty"][0], planar)
            self.assertLess(series["tet_penalty"][0], 1.1 * planar)

    def test_tet_contact_identity_reasons(self):
        """Each way the recorded tet contact law can fail to bind is named."""
        base = {
            "arguments": {"tet_contact": "method"},
            "method": json.loads(METHOD.read_text()),
            "recipe": json.loads(RECIPES["E1"].read_text()),
            "source": str(ROOT),
            "source_sha": "HEAD",
        }
        with mock.patch.object(tet_contact_criteria, "committed_tet_constants", _committed):
            self.assertEqual(tet_contact_identity({**base, "arguments": {"tet_contact": "off"}}), (None, None))
            config, reason = tet_contact_identity({**base, "tet_contact_config": _tet_config()})
            self.assertIsNone(reason)
            self.assertEqual(config["distance_taper"], _current_constants()["distance_taper"])
            for manifest_change, text in (
                ({}, "records no resolved solver configuration"),
                ({"tet_contact_config": {k: v for k, v in _tet_config().items() if k != "distance_window"}}, "lacks"),
                ({"tet_contact_config": _tet_config(distance_window=41.0)}, "constants at the run's commit"),
                ({"tet_contact_config": _tet_config(thickness=0.001)}, "method file"),
                # The method omits normal_smoothing: the solver took the recipe's, and so must the record.
                ({"tet_contact_config": _tet_config(normal_smoothing=2.0e-4)}, "recipe's solver normal_smoothing"),
            ):
                with self.subTest(text=text):
                    config, reason = tet_contact_identity({**base, **manifest_change})
                    self.assertIsNone(config)
                    self.assertIn(text, reason)
        # The real reader: constants at this checkout's HEAD; an unknown commit is named, not defaulted.
        committed, reason = tet_contact_criteria.committed_tet_constants(base)
        self.assertIsNone(reason)
        self.assertEqual(set(committed), set(TET_CONSTANTS))
        committed, reason = tet_contact_criteria.committed_tet_constants({**base, "source_sha": "0" * 40})
        self.assertIsNone(committed)
        self.assertIn("cannot read", reason)
        # A retired source worktree: the commit is read from the judge's repository (shared object store).
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        retired = {**base, "source": str(ROOT / "no-such-retired-worktree"), "source_sha": head}
        committed, reason = tet_contact_criteria.committed_tet_constants(retired)
        self.assertIsNone(reason)
        self.assertEqual(set(committed), set(TET_CONSTANTS))

    def test_deep_samples_have_a_tet_penalty(self):
        """Samples deep inside the other body, with no target triangle within eps + padding of any of them, still
        get the soft-minimum distance over every target triangle (as ``surface_signed_distance`` does), instead of
        an empty candidate set."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        small = 0.05 * v
        rest = np.vstack([v, small])
        topology = {
            "rest_positions": rest,
            "tet_indices": np.vstack([tets, tets + len(v)]),
            "particle_ranges": np.array([[0, len(v)], [len(v), 2 * len(v)]]),
            "tet_ranges": np.array([[0, len(tets)], [len(tets), 2 * len(tets)]]),
        }
        outer, inner = tet_contact_criteria.make_bodies(topology)
        config = _tet_config(normal_smoothing=0.0)
        reach = config["thickness"] + config["candidate_padding"]
        energy = tet_contact_criteria.tet_tet_penalty(inner, outer, rest, reach, config)
        # Every inner sample is about 19 mm inside: d ~ -19 mm, penalty k (eps - d)^2 / 2 per unit weight.
        self.assertTrue(np.isfinite(energy))
        self.assertGreater(energy, 0.0)

    def test_soft_min_batch_matches_soft_min(self):
        """The vectorized soft minimum equals the per-point oracle (window, truncation, taper, nearest row) on
        points above, along and inside a cube's faces, edges and corners, including exact ties."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        body = Body(0, (0, len(v)), (0, len(tets)), tets, v)
        rng = np.random.default_rng(3)
        corners = np.array([[0.02, 0.02, 0.02], [0.02, 0.0, 0.02], [0.0, 0.0, 0.02]])
        offsets = np.array([[0, 0, 1e-4], [1e-4, 1e-4, 1e-4], [0, 0, 2e-5], [0, 0, -3e-5], [3e-6, -2e-6, 1e-5]])
        points = np.vstack([c + o for c in corners for o in offsets] + [rng.uniform(-0.021, 0.021, (40, 3))])
        constants = {"kappa": 1e-6, "window": 40.0, "terms": 6, "taper": 30.0}
        batch = tet_contact_oracle.soft_min_batch(points, body.tri_points(v), **constants)
        for i, point in enumerate(points):
            single = tet_contact_oracle.soft_min(point, v, body.triangles, **constants)
            self.assertEqual(batch["nearest"][i], single["nearest"])
            self.assertEqual(batch["count"][i], single["count"])
            self.assertEqual(batch["d_min"][i], single["d_min"])
            self.assertAlmostEqual(batch["D"][i], single["D"], delta=1e-15 + 1e-12 * abs(single["D"]))
            self.assertAlmostEqual(batch["tau"][i], single["tau"], delta=1e-15)
        self.assertGreater(int((batch["count"] > 1).sum()), 5)

    def test_relative_approach_catches_tunnelling(self):
        """A block that moves 3 mm into its neighbour within one step shows a 3 mm normal approach."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        rest = np.vstack([v, v + np.array([0.0, 0.0, 0.0403])])
        tet_all = np.vstack([tets, tets + len(v)])
        a = Body(0, (0, len(v)), (0, len(tets)), tet_all, rest)
        b = Body(1, (len(v), 2 * len(v)), (len(tets), 2 * len(tets)), tet_all, rest)
        moved = rest.copy()
        moved[len(v) :, 2] -= 0.003
        reach = 0.001
        previous = relative_approach(b, a, rest, rest, reach, np.empty(0, dtype=np.int64))[1]
        value, _ = relative_approach(b, a, rest, moved, reach, previous)
        self.assertAlmostEqual(value, 0.003, delta=1e-8)
        still, _ = relative_approach(b, a, rest, rest, reach, previous)
        self.assertEqual(still, 0.0)

    def test_relative_approach_uses_exact_distances_for_samples_entering_reach(self):
        """A block that drops 0.6 mm from 1.27 mm above its neighbour shows a 0.6 mm approach. Its samples were beyond
        reach in the previous frame, and one raised corner of the lower top face passes a box filter inflated by reach
        alone, so the previous distance of the other samples came from that corner (an upper bound, E3 step 49: 27.8 mm
        for an exact 0.68 mm)."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        lower = v.copy()
        corner = int(np.argmax(v @ np.array([1.0, 1.0, 1.0])))
        lower[corner, 2] += 4.0e-4
        rest = np.vstack([lower, v + np.array([0.0, 0.0, 0.04 + 1.27e-3])])
        tet_all = np.vstack([tets, tets + len(v)])
        a = Body(0, (0, len(v)), (0, len(tets)), tet_all, rest)
        b = Body(1, (len(v), 2 * len(v)), (len(tets), 2 * len(tets)), tet_all, rest)
        moved = rest.copy()
        moved[len(v) :, 2] -= 6.0e-4
        reach = 0.001
        previous = relative_approach(b, a, rest, rest, reach, np.empty(0, dtype=np.int64))[1]
        # Only the vertex sample over the raised corner (0.87 mm) is within reach before; the rest enter it.
        self.assertEqual(len(previous), 1)
        value, near = relative_approach(b, a, rest, moved, reach, previous)
        self.assertGreater(len(near), 0)
        self.assertAlmostEqual(value, 6.0e-4, delta=1e-9)

    def test_tet_penalty_covers_a_smoothing_wider_than_the_padding(self):
        """With the method's smoothing wider than the candidate padding, samples beyond eps + padding but within the
        loaded range eps + smoothing + kappa log M still carry the solver's penalty: the result equals a judge pad
        that holds everything."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        rest = np.vstack([v, v + np.array([0.0, 0.0, 0.04 + 1.5e-3])])
        tet_all = np.vstack([tets, tets + len(v)])
        a = Body(0, (0, len(v)), (0, len(tets)), tet_all, rest)
        b = Body(1, (len(v), 2 * len(v)), (len(tets), 2 * len(tets)), tet_all, rest)
        config = _tet_config(json.loads(FROZEN_METHOD.read_text()), normal_smoothing=2.0e-3)
        reach = config["thickness"] + config["candidate_padding"]
        energy = tet_contact_criteria.tet_tet_penalty(b, a, rest, reach, config)
        reference = tet_contact_criteria.tet_tet_penalty(b, a, rest, 0.05, config)
        self.assertGreater(reference, 0.0)
        self.assertAlmostEqual(energy, reference, delta=1e-12 * reference)

    def test_tet_penalty_pad_covers_the_soft_minimum_window(self):
        """The pad also covers the soft-min window beyond the loaded range: a target triangle whose box lies farther
        than eps + smoothing + kappa log M (but within the window of the nearest one) stays a candidate. Two target
        cubes side by side, the right one 0.3 mm lower, a small sample cube 2.4 mm over the left one near the joint;
        kappa raised to 0.1 mm so the right top lies 3 kappa beyond the nearest term and at box distance 2.70 mm, beyond
        the loaded range 2.68 mm. A pad without the window term drops it and changes the energy."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        right = v + np.array([0.04, 0.0, -3.0e-4])
        tiny = (v - v.mean(axis=0)) * 1.0e-3
        # Over the middle of a grid edge (y = 5 mm), so the left cube contributes a few near-tied terms only and the
        # right cube's terms are kept in the window of at most DISTANCE_TERMS.
        tiny += np.array([0.02 - 5.0e-5, 5.0e-3, v[:, 2].max() + 2.4e-3]) - np.array([0.0, 0.0, tiny[:, 2].min()])
        rest = np.vstack([v, right, tiny])
        n = len(v)
        tet_all = np.vstack([tets, tets + n, tets + 2 * n])
        target = Body(0, (0, 2 * n), (0, 2 * len(tets)), tet_all, rest)
        source = Body(1, (2 * n, 3 * n), (2 * len(tets), 3 * len(tets)), tet_all, rest)
        config = _tet_config(json.loads(FROZEN_METHOD.read_text()), normal_smoothing=2.0e-3, distance_smoothing=1.0e-4)
        reach = config["thickness"] + config["candidate_padding"]
        energy = tet_contact_criteria.tet_tet_penalty(source, target, rest, reach, config)
        reference = tet_contact_criteria.tet_tet_penalty(source, target, rest, 0.05, config)
        self.assertGreater(reference, 0.0)
        self.assertAlmostEqual(energy, reference, delta=1e-12 * reference)

    def test_relative_approach_includes_vertex_samples(self):
        """A cube that comes down corner first: its corner vertex sample is the only sample within reach, and its
        0.3 mm drop is the approach (the P1Q3 points near that corner stay beyond reach)."""
        v, tets = _asset("soft_cube_40mm/cube_r1.npz")
        axis = np.ones(3) / np.sqrt(3.0)
        down = np.array([0.0, 0.0, -1.0])
        cross, cosine = np.cross(axis, down), float(axis @ down)
        skew = np.array([[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]])
        rotation = np.eye(3) + skew + skew @ skew / (1.0 + cosine)
        upper = (v - v.mean(axis=0)) @ rotation.T
        corner = int(np.argmin(upper[:, 2]))
        upper += np.array([0.0, 0.0, v[:, 2].max() + 8.0e-4]) - upper[corner]
        rest = np.vstack([v, upper])
        tet_all = np.vstack([tets, tets + len(v)])
        a = Body(0, (0, len(v)), (0, len(tets)), tet_all, rest)
        b = Body(1, (len(v), 2 * len(v)), (len(tets), 2 * len(tets)), tet_all, rest)
        moved = rest.copy()
        moved[len(v) :, 2] -= 3.0e-4
        reach = 0.001
        self.assertGreater(surface_signed_distance(b.samples(rest), a.tri_points(rest), reach)[0].min(), reach)
        previous = relative_approach(b, a, rest, rest, reach, np.empty(0, dtype=np.int64))[1]
        self.assertEqual(len(previous), 1)
        value, _ = relative_approach(b, a, rest, moved, reach, previous)
        self.assertAlmostEqual(value, 3.0e-4, delta=1e-9)

    def test_plate_energy(self):
        """Driven plates: kinetic m v^2 / 2 and PD spring ke (q - target)^2 / 2 against the recipe target."""
        recipe = load_recipe(RECIPES["E2"])
        centers = np.asarray(recipe["plates"]["centers_m"])
        body_q = np.zeros((1, 2, 7))
        body_q[0, :, :3], body_q[0, :, 6] = centers, 1.0
        body_qd = np.zeros((1, 2, 6))
        frames = {"step": np.array([0]), "body_q": body_q.copy(), "body_qd": body_qd}
        kinetic, spring = plate_energy(recipe, frames, recipe["dt_s"], [0, 1])
        self.assertEqual((kinetic[0], spring[0]), (0.0, 0.0))
        frames["body_q"][0, 0, 0] += 0.001
        frames["body_qd"][0, 1, 0] = 0.1
        kinetic, spring = plate_energy(recipe, frames, recipe["dt_s"], [0, 1])
        self.assertAlmostEqual(kinetic[0], 0.5 * 1.0 * 0.01, places=15)
        # ke 1e5 N/m, effort 50 N: the clamp starts at 0.5 mm, so a 1 mm offset is on the linear branch.
        self.assertAlmostEqual(spring[0], 50.0 * (0.001 - 50.0 / (2 * 1.0e5)), places=12)
        frames["body_q"][0, 0, 0] -= 0.0008
        _, spring = plate_energy(recipe, frames, recipe["dt_s"], [0, 1])
        self.assertAlmostEqual(spring[0], 0.5 * 1.0e5 * 0.0002**2, places=14)
        # Plates are found through the recorded body indices, not their order.
        swapped = {key: value[:, ::-1] if key != "step" else value for key, value in frames.items()}
        _, spring_swapped = plate_energy(recipe, swapped, recipe["dt_s"], [1, 0])
        self.assertEqual(spring_swapped[0], spring[0])

    def test_pd_potential_is_clamped(self):
        """The stored PD energy is quadratic below effort / ke and linear (slope effort) above, C1 at the clamp."""
        ke, effort = 1.0e5, 50.0
        knee = effort / ke
        self.assertAlmostEqual(float(pd_potential(0.5 * knee, ke, effort)), 0.5 * ke * (0.5 * knee) ** 2, places=15)
        self.assertAlmostEqual(float(pd_potential(knee, ke, effort)), 0.5 * effort * knee, places=15)
        self.assertAlmostEqual(float(pd_potential(-3 * knee, ke, effort)), effort * (3 * knee - 0.5 * knee), places=15)
        h = 1e-9
        slope = (pd_potential(knee + h, ke, effort) - pd_potential(knee - h, ke, effort)) / (2 * h)
        self.assertAlmostEqual(float(slope), effort, delta=1e-3)

    def test_force_balance_unavailable_without_split_field(self):
        """With tet contact on, the published contact force cannot be split before the solver publishes it."""
        with tempfile.TemporaryDirectory() as directory:
            run = _write_stack(Path(directory) / "on", gap=0.0003, tet_contact="method")
            criteria = evaluate(load_run(run), GATES)[0]
            self.assertNotIn("force_balance_ratio", criteria["gates"])
            self.assertEqual(criteria["diagnostics"]["force_balance"]["status"], "NOT_AVAILABLE")
            # A gate the scene has but the record cannot support fails (plan section 5), with its reason named.
            self.assertEqual(criteria["verdict"], "FAIL")
            self.assertIn("force_balance", criteria["missing_gates"])


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestQualification(unittest.TestCase):
    """PASS binds frozen gates, the canonical frozen recipe and method, eps, the tet contact identity and a clean
    source (P9c ladder)."""

    def setUp(self):
        patcher = mock.patch.object(tet_contact_criteria, "committed_tet_constants", _committed)
        patcher.start()
        self.addCleanup(patcher.stop)

    def manifest(self, scene="E1", recipe_file=None, *, tet_contact="method", method_file=None, **changes):
        recipe_file = recipe_file or RECIPES["E1"]
        method_file = FROZEN_METHOD if method_file is None else method_file
        manifest = {
            "tet_contact_config": _tet_config(json.loads(Path(method_file).read_text()))
            if tet_contact == "method"
            else None,
            "arguments": {"scene": scene, "tet_contact": tet_contact, "precision": "fp32", "device": "cuda:0"},
            "device": "cuda:0",
            "solver_precision": "fp32",
            "recipe": json.loads(Path(recipe_file).read_text()),
            "recipe_sha256": _sha(recipe_file),
            "method": json.loads(Path(method_file).read_text()),
            "method_sha256": _sha(method_file),
            "source": str(ROOT),
            "environment": {"newton": str(ROOT / "newton/__init__.py")},
            "git_status": "",
            "untracked_files_sha256": {},
            "source_files_changed_during_run": [],
        }
        manifest.update(changes)
        return manifest

    def test_committed_gates_are_frozen(self):
        """The committed gates file itself is frozen: the unmodified GATES qualify a canonical record."""
        self.assertEqual(GATES["status"], "frozen")
        self.assertEqual(json.loads(FROZEN_GATES.read_text()), GATES)
        with tempfile.TemporaryDirectory() as name:
            method = Path(name) / "method_frozen.json"
            method.write_bytes(FROZEN_METHOD.read_bytes())
            failed, details = qualification("E1", GATES, self.manifest(), frozen_method=method)
        self.assertIsNone(failed, details)
        self.assertTrue(details["gates_frozen"])

    def test_committed_method_is_frozen(self):
        """The committed method file is the user's K12 freeze (k = 9.6e7 Pa/m, eps of the gates), pinned by sha256;
        it qualifies a canonical record at its own path."""
        method = json.loads(FROZEN_METHOD.read_text())
        self.assertEqual(method["status"], "frozen")
        self.assertEqual(method["tet_contact"]["normal_stiffness"], 9.6e7)
        self.assertEqual(method["tet_contact"]["thickness"], GATES["eps_m"])
        self.assertEqual(_sha(FROZEN_METHOD), FROZEN_METHOD_SHA256)
        failed, details = qualification("E1", GATES, self.manifest())
        self.assertIsNone(failed, details)

    def test_bind_verdict_requires_the_frozen_gates_path(self):
        """The frozen gates path keeps a PASS; an identical copy elsewhere demotes it to NON_CANONICAL_GATES."""
        for verdict in ("PASS", "PASS_DIAGNOSTIC"):
            criteria = bind_verdict({"verdict": verdict, "evaluator": {"file_status": ""}}, FROZEN_GATES)
            self.assertTrue(criteria["gates_canonical"])
            self.assertEqual(criteria["verdict"], verdict)
            self.assertEqual(criteria["gates_sha256"], _sha(FROZEN_GATES))
        with tempfile.TemporaryDirectory() as name:
            copy_path = Path(name) / FROZEN_GATES.name
            copy_path.write_bytes(FROZEN_GATES.read_bytes())
            criteria = bind_verdict({"verdict": "PASS", "evaluator": {"file_status": ""}}, copy_path)
        self.assertFalse(criteria["gates_canonical"])
        self.assertEqual(criteria["verdict"], "NON_CANONICAL_GATES")
        self.assertEqual(criteria["gates_sha256"], _sha(FROZEN_GATES))

    def test_ladder(self):
        frozen = dict(GATES, status="frozen")
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            canonical_method = directory / "method_frozen.json"
            canonical_method.write_bytes(FROZEN_METHOD.read_bytes())
            changed_method = json.loads(FROZEN_METHOD.read_text())
            changed_method["tet_contact"]["normal_stiffness"] = 1.2e7
            changed_method_file = directory / "method_changed.json"
            changed_method_file.write_text(json.dumps(changed_method))
            # A same-named file that keeps "status": "frozen" and matches its record: the pinned sha256 rejects it.
            edited_method = json.loads(FROZEN_METHOD.read_text())
            edited_method["tet_contact"]["normal_stiffness"] = 2.4e7
            edited_method_file = directory / "edited-method" / FROZEN_METHOD.name
            edited_method_file.parent.mkdir()
            edited_method_file.write_text(json.dumps(edited_method, indent=2) + "\n")
            thick = json.loads(FROZEN_METHOD.read_text())
            thick["tet_contact"]["thickness"] = 0.001
            thick_file = directory / "method_thick.json"
            thick_file.write_text(json.dumps(thick))
            recipe = json.loads(RECIPES["E1"].read_text())
            recipe["phases"][1]["steps"] = 900
            changed_recipe = directory / "tet_contact_e1_stack_frozen_v1.json"
            changed_recipe.write_text(json.dumps(recipe, indent=2) + "\n")
            edited_dir = directory / "edited"
            edited_dir.mkdir()
            edited_recipe = edited_dir / RECIPES["E1"].name
            content = json.loads(RECIPES["E1"].read_text())
            content["solver"]["contact_stiffness"] = 2.0e7
            self.assertEqual(content["status"], "frozen")
            edited_recipe.write_text(json.dumps(content, indent=2) + "\n")
            edited = edited_dir
            draft = json.loads(RECIPES["E1"].read_text())
            draft["status"] = "draft"
            draft_recipe = directory / "draft.json"
            draft_recipe.write_text(json.dumps(draft))
            cases = [
                (DRAFT_GATES, self.manifest(), canonical_method, "PASS_ON_DRAFT_GATES"),
                (frozen, self.manifest(recipe_file=draft_recipe), canonical_method, "NOT_FROZEN_RECIPE"),
                (frozen, self.manifest(recipe_file=changed_recipe), canonical_method, "NON_CANONICAL_RECIPE"),
                # Canonical hash but altered content in the record.
                (frozen, self.manifest(recipe=recipe), canonical_method, "NON_CANONICAL_RECIPE"),
                (frozen, self.manifest(tet_contact="off"), canonical_method, "METHOD_OFF"),
                (frozen, self.manifest(), None, "NOT_FROZEN_METHOD"),  # no method file at the frozen path
                (frozen, self.manifest(method_file=changed_method_file), canonical_method, "NOT_FROZEN_METHOD"),
                (frozen, self.manifest(method_file=edited_method_file), edited_method_file, "NOT_FROZEN_METHOD"),
                # The tet-tet law the judge recomputes must be recorded and match the commit and the method file.
                (frozen, self.manifest(tet_contact_config=None), canonical_method, "TET_IDENTITY_MISMATCH"),
                (
                    frozen,
                    self.manifest(tet_contact_config=_tet_config(distance_taper=100.0)),
                    canonical_method,
                    "TET_IDENTITY_MISMATCH",
                ),
                (
                    frozen,
                    self.manifest(
                        tet_contact_config=_tet_config(json.loads(FROZEN_METHOD.read_text()), normal_smoothing=2e-4)
                    ),
                    canonical_method,
                    "TET_IDENTITY_MISMATCH",
                ),
                (frozen, self.manifest(git_status=" M x.py"), canonical_method, "DIRTY_SOURCE"),
                (frozen, self.manifest(untracked_files_sha256={"y.py": "0"}), canonical_method, "DIRTY_SOURCE"),
                # The runner's newton import must be the recorded source tree's.
                (
                    frozen,
                    self.manifest(environment={"newton": "/elsewhere/newton/__init__.py"}),
                    canonical_method,
                    "FOREIGN_NEWTON",
                ),
                (frozen, self.manifest(environment={}), canonical_method, "FOREIGN_NEWTON"),
                # What ran must be what was asked: the solver's precision and the model's device.
                (frozen, self.manifest(solver_precision="fp64"), canonical_method, "CONFIGURATION_MISMATCH"),
                (frozen, self.manifest(device="cpu"), canonical_method, "CONFIGURATION_MISMATCH"),
                (frozen, self.manifest(solver_precision=None), canonical_method, "CONFIGURATION_MISMATCH"),
                (frozen, self.manifest(), canonical_method, None),
                # A committed content change that keeps "status": "frozen": the pinned sha256 rejects it.
                (frozen, self.manifest(recipe_file=edited_recipe), canonical_method, "NON_CANONICAL_RECIPE", edited),
                # Single-body baselines run without tet contact; the method file then only supplies eps.
                (
                    frozen,
                    self.manifest("single-cube", RECIPES["single"], tet_contact="off"),
                    canonical_method,
                    None,
                ),
            ]
            for gates, manifest, method, expected, *fixtures in cases:
                with self.subTest(expected=expected, recipe=manifest["recipe"]["status"]):
                    failed, details = qualification(
                        manifest["arguments"]["scene"],
                        gates,
                        manifest,
                        frozen_method=method if method is not None else directory / "absent.json",
                        fixtures=fixtures[0] if fixtures else None,
                    )
                    self.assertEqual(failed, expected, details)
            # EPS_MISMATCH lies past the method rung: a thicker method that the pin would accept.
            with mock.patch.object(tet_contact_criteria, "FROZEN_METHOD_SHA256", _sha(thick_file)):
                failed, details = qualification(
                    "E1", frozen, self.manifest(method_file=thick_file), frozen_method=thick_file
                )
            self.assertEqual(failed, "EPS_MISMATCH", details)

    def test_modified_recipe_record_is_not_pass(self):
        """The synthetic stack changes the E1 phases: even with frozen gates its verdict is not PASS."""
        with tempfile.TemporaryDirectory() as directory:
            run = _write_stack(Path(directory) / "good", gap=0.0003)
            criteria = evaluate(load_run(run), dict(GATES, status="frozen"))[0]
            self.assertEqual(criteria["verdict"], "NON_CANONICAL_RECIPE")
            self.assertFalse(criteria["qualification"]["recipe_canonical"])
            self.assertFalse(criteria["acceptance_configuration"])
            self.assertTrue(criteria["verdict_scope"].startswith("diagnostic"))

    def test_pass_label_depends_on_configuration(self):
        """Only FP32 CUDA graph runs with measured replays can be PASS; anything else is PASS_DIAGNOSTIC."""
        acceptance = {"precision": "fp32", "device": "cuda:0", "graph": True}
        replayed = [{"graph_replays": 0}, {"graph_replays": 7}]
        self.assertEqual(passing_verdict(acceptance, [{"graph_replays": 7}, {"graph_replays": 7}]), "PASS_DIAGNOSTIC")
        self.assertEqual(passing_verdict(acceptance, replayed), "PASS")
        # --graph requested but no replay in any step row: not evidence of the production graph path.
        self.assertEqual(passing_verdict(acceptance, [{"graph_replays": 0}, {"graph_replays": 0}]), "PASS_DIAGNOSTIC")
        self.assertEqual(passing_verdict(acceptance, []), "PASS_DIAGNOSTIC")
        for change in ({"precision": "fp64"}, {"device": "cpu", "graph": False}, {"graph": False}):
            arguments = dict(acceptance, **change)
            self.assertEqual(passing_verdict(arguments, replayed), "PASS_DIAGNOSTIC")

    def test_evaluate_requires_measured_graph_replays(self):
        """A complete canonical single-body FP32 CUDA graph record: PASS only when its rows show replays growing."""
        frozen = dict(GATES, status="frozen")
        with tempfile.TemporaryDirectory() as directory:
            flat = _write_single(Path(directory) / "flat", replays=lambda step: 0)
            criteria = evaluate(load_run(flat), frozen)[0]
            self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC", criteria["qualification"])
            self.assertFalse(criteria["acceptance_configuration"])
            self.assertEqual(criteria["graph_replays_measured"], 0)
            self.assertFalse(criteria["graph_replay_growth"]["grows"])
            self.assertTrue(all(criteria["qualification"].values()))
            # Launch counts that grow only with captures (every launch is a capture launch) are not replay evidence.
            recaptured = _write_single(
                Path(directory) / "recaptured", replays=lambda step: 3 * step, captures=lambda step: 3 * step
            )
            criteria = evaluate(load_run(recaptured), frozen)[0]
            self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
            self.assertFalse(criteria["graph_replay_growth"]["grows"])
            growing = _write_single(Path(directory) / "growing", replays=lambda step: 3 * step)
            criteria = evaluate(load_run(growing), frozen)[0]
            self.assertEqual(criteria["verdict"], "PASS")
            self.assertTrue(criteria["acceptance_configuration"])
            # Replays of captured graphs: 6000 launches minus 4 captures.
            self.assertEqual(criteria["graph_replays_measured"], 5996)
            self.assertEqual(criteria["graph_replay_growth"]["broken_rows"], 0)
            # Fewer launches than captures in a row: a broken record, never replay evidence.
            broken = _write_single(
                Path(directory) / "broken", replays=lambda step: 3 * step, captures=lambda step: 4 + step // 1000
            )
            rows = [json.loads(line) for line in (broken / "steps.jsonl").read_text().splitlines()]
            self.assertTrue(all(r["graph_replays"] >= 4 for r in rows[1:]))
            criteria = evaluate(load_run(broken), frozen)[0]
            self.assertEqual(criteria["verdict"], "PASS_DIAGNOSTIC")
            self.assertEqual(criteria["graph_replay_growth"]["broken_rows"], 1)
            self.assertFalse(criteria["graph_replay_growth"]["grows"])

    def test_replays_below_captures_are_a_broken_record(self):
        """graph_replays counts launches (each capture is launched once); a row with replays < captures is broken."""
        rows = [{"graph_replays": 2, "graph_captures": 3}, {"graph_replays": 9, "graph_captures": 3}]
        self.assertEqual(graph_replay_growth(rows), (False, -1, 6, 0, 1))
        graph = {"precision": "fp32", "device": "cuda:0", "graph": True}
        self.assertFalse(acceptance_configuration(graph, rows))
        rows[0]["graph_replays"] = 3
        self.assertEqual(graph_replay_growth(rows), (True, 0, 6, 0, 0))
        self.assertTrue(acceptance_configuration(graph, rows))

    def test_acceptance_configuration(self):
        self.assertTrue(acceptance_configuration({"precision": "fp32", "device": "cuda:0", "graph": True}))
        graph = {"precision": "fp32", "device": "cuda:0", "graph": True}
        self.assertFalse(acceptance_configuration(graph, [{"graph_replays": 0}]))
        self.assertTrue(acceptance_configuration(graph, [{"graph_replays": 1}, {"graph_replays": 3}]))
        # A single row, a flat counter or a decreasing counter shows no growth.
        for counts in ([3], [5, 5, 5], [7, 3, 9]):
            self.assertFalse(acceptance_configuration(graph, [{"graph_replays": c} for c in counts]), counts)
        for change in ({"precision": "fp64"}, {"device": "cpu"}, {"graph": False}):
            arguments = dict({"precision": "fp32", "device": "cuda:0", "graph": True}, **change)
            self.assertFalse(acceptance_configuration(arguments))


class TestJudgeIntegrity(unittest.TestCase):
    """Plan section 5 checks of the judge (P9e PR3b): each one has a record or file it rejects."""

    def test_unknown_gate_field_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            run = load_run(_write_stack(Path(directory) / "run", gap=0.0003))
            for gates, name in (
                (dict(GATES, intrusion_p99_max=1e-4), "intrusion_p99_max"),
                (dict(GATES, min_det_f=dict(GATES["min_det_f"], max=1.0)), "min_det_f.max"),
            ):
                with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                    evaluate(run, gates)

    def test_deleted_step_row_breaks_the_record(self):
        """A step row deleted (or duplicated) from steps.jsonl: BROKEN_RECORD, with the problem named."""
        with tempfile.TemporaryDirectory() as directory:
            run = _write_stack(Path(directory) / "run", gap=0.0003)
            self.assertEqual(evaluate(load_run(run), GATES)[0]["record_problems"], [])
            lines = (run / "steps.jsonl").read_text().splitlines()
            for name, kept in (("deleted", lines[:1] + lines[2:]), ("duplicated", [*lines[:2], lines[1], *lines[2:]])):
                with self.subTest(change=name):
                    (run / "steps.jsonl").write_text("\n".join(kept) + "\n")
                    criteria = evaluate(load_run(run), GATES)[0]
                    self.assertEqual(criteria["verdict"], "BROKEN_RECORD")
                    self.assertTrue(any("step rows" in problem for problem in criteria["record_problems"]))

    def test_gates_bytes_are_pinned(self):
        """At the frozen path, gates whose bytes differ from the pinned sha256 are not canonical."""
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / FROZEN_GATES.name
            path.write_bytes(FROZEN_GATES.read_bytes())
            with mock.patch.object(tet_contact_criteria, "FROZEN_GATES", path):
                criteria = bind_verdict({"verdict": "PASS", "evaluator": {"file_status": ""}}, path)
                self.assertTrue(criteria["gates_canonical"])
                self.assertEqual(criteria["verdict"], "PASS")
                path.write_bytes(FROZEN_GATES.read_bytes().replace(b'"hard_failure_max": 0', b'"hard_failure_max": 1'))
                criteria = bind_verdict({"verdict": "PASS", "evaluator": {"file_status": ""}}, path)
                self.assertFalse(criteria["gates_canonical"])
                self.assertEqual(criteria["verdict"], "NON_CANONICAL_GATES")

    def test_judge_identity_covers_its_imports(self):
        """Every module the judge imports is in its identity, and a changed byte in one of them demotes a PASS to
        DIRTY_JUDGE (shown on a temporary repository holding copies of the judge files)."""
        source = Path(tet_contact_criteria.__file__).read_text()
        imported = set(re.findall(r"from \.(\w+) import", source)) | set(re.findall(r"from \. import (\w+)", source))
        names = {path.stem for path in tet_contact_criteria.judge_files()}
        self.assertEqual(imported - names, set())
        # The newton package the judge process itself imports is recorded with its identity.
        self.assertEqual(
            tet_contact_criteria.evaluator_identity()["newton"], str((ROOT / "newton/__init__.py").resolve())
        )
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            target = root / "scripts/monolithic_reference"
            target.mkdir(parents=True)
            copies = []
            for path in tet_contact_criteria.judge_files():
                copy_path = target / path.name
                copy_path.write_bytes(path.read_bytes())
                copies.append(copy_path)
            for command in (
                ["init", "-q"],
                ["add", "."],
                ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"],
            ):
                subprocess.run(["git", *command], cwd=root, check=True)
            with mock.patch.object(tet_contact_criteria, "judge_files", lambda: copies):
                identity = tet_contact_criteria.evaluator_identity()
                self.assertEqual(identity["file_status"], "")
                self.assertIn("tet_contact_scenes.py", identity["inputs_sha256"])
                scenes = target / "tet_contact_scenes.py"
                scenes.write_bytes(scenes.read_bytes() + b"\n")
                identity = tet_contact_criteria.evaluator_identity()
            self.assertNotEqual(identity["file_status"], "")
            criteria = bind_verdict({"verdict": "PASS", "evaluator": identity}, FROZEN_GATES)
            self.assertEqual(criteria["verdict"], "DIRTY_JUDGE")

    def test_negative_control(self):
        """A tet-contact-off run is the negative control of an acceptance run only at the same commit, recipe and
        configuration, with each run's recorded solver precision and device equal to its arguments, both trees clean
        and importing newton from their source, judged by a clean judge on the
        canonical gates with an intact record, and only when its bodies strictly intersect. A demoted verdict of the
        control stays (never replaced by NEGATIVE_CONTROL_*)."""
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            accepted = _write_stack(directory / "accepted", gap=0.0003, tet_contact="method")
            control = _write_stack(directory / "control", gap=-0.002, shift=(0.003, 0.002))
            separated = _write_stack(directory / "separated", gap=0.0003)

            def judged(run):
                criteria = bind_verdict(evaluate(load_run(run), GATES)[0], FROZEN_GATES)
                # A clean judge: the tree under test may carry uncommitted changes.
                criteria["evaluator"]["file_status"] = ""
                return criteria

            record = tet_contact_criteria.negative_control(judged(control), load_run(control).manifest, accepted)
            self.assertEqual(record["verdict"], "NEGATIVE_CONTROL_CONFIRMED", record)
            self.assertEqual(record["acceptance_run"], str(accepted.resolve()))
            record = tet_contact_criteria.negative_control(judged(separated), load_run(separated).manifest, accepted)
            self.assertEqual(record["verdict"], "NEGATIVE_CONTROL_NOT_CONFIRMED")
            self.assertFalse(record["conditions"]["strict_intersections"])
            base = load_run(control).manifest
            for change, condition in (
                ({"source_sha": "other"}, "same_source_sha"),
                ({"git_status": " M x.py"}, "clean_trees"),
                ({"arguments": {**base["arguments"], "tet_contact": "method"}}, "tet_contact_off"),
                ({"arguments": {**base["arguments"], "precision": "fp32"}}, "same_configuration"),
                ({"environment": {"newton": "/elsewhere/newton/__init__.py"}}, "newton_from_source"),
                ({"solver_precision": "fp32"}, "configuration_bound"),
                ({"solver_precision": None}, "configuration_bound"),
                ({"device": "cuda:0"}, "configuration_bound"),
            ):
                with self.subTest(condition=condition):
                    record = tet_contact_criteria.negative_control(judged(control), {**base, **change}, accepted)
                    self.assertEqual(record["verdict"], "NEGATIVE_CONTROL_NOT_CONFIRMED")
                    self.assertFalse(record["conditions"][condition])
            for change, condition in (
                ({"evaluator": {"file_status": " M tet_contact_criteria.py"}}, "clean_judge"),
                ({"gates_canonical": False}, "canonical_gates"),
                ({"record_problems": ["3 step rows for 4 attempted requests"]}, "intact_record"),
            ):
                with self.subTest(condition=condition):
                    record = tet_contact_criteria.negative_control({**judged(control), **change}, base, accepted)
                    self.assertEqual(record["verdict"], "NEGATIVE_CONTROL_NOT_CONFIRMED")
                    self.assertFalse(record["conditions"][condition])
            # The acceptance run's recorded configuration is bound too.
            manifest_path = accepted / "manifest.json"
            original = manifest_path.read_text()
            manifest_path.write_text(json.dumps(dict(json.loads(original), solver_precision="fp32")))
            record = tet_contact_criteria.negative_control(judged(control), base, accepted)
            self.assertEqual(record["verdict"], "NEGATIVE_CONTROL_NOT_CONFIRMED")
            self.assertFalse(record["conditions"]["configuration_bound"])
            manifest_path.write_text(original)
            # The command line: a broken control record keeps BROKEN_RECORD.
            rows = (control / "steps.jsonl").read_text().splitlines()
            (control / "steps.jsonl").write_text("\n".join(rows[:-1]) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                tet_contact_criteria.main([str(control), "--negative-control-of", str(accepted)])
            criteria = json.loads((control / "criteria.json").read_text())
            self.assertEqual(criteria["verdict"], "BROKEN_RECORD")
            self.assertEqual(criteria["negative_control"]["verdict"], "NEGATIVE_CONTROL_NOT_CONFIRMED")
            self.assertFalse(criteria["negative_control"]["conditions"]["intact_record"])

    def test_record_checks_cover_the_summary_and_the_body_count(self):
        """A summary without attempted_requests, and a gated scene whose topology decodes to fewer bodies than its
        recipe lists, are record problems (BROKEN_RECORD), not silently skipped."""
        with tempfile.TemporaryDirectory() as name:
            run = _write_stack(Path(name) / "run", gap=0.0003)
            summary = json.loads((run / "summary.json").read_text())
            del summary["attempted_requests"]
            (run / "summary.json").write_text(json.dumps(summary))
            manifest = json.loads((run / "manifest.json").read_text())
            manifest["recipe"]["bodies"].append(dict(manifest["recipe"]["bodies"][-1]))
            (run / "manifest.json").write_text(json.dumps(manifest))
            criteria = evaluate(load_run(run), GATES)[0]
        self.assertEqual(criteria["verdict"], "BROKEN_RECORD")
        self.assertIn("summary records no attempted_requests", criteria["record_problems"])
        self.assertIn("the topology decodes to 3 bodies for the recipe's 4", criteria["record_problems"])


class TestRender(unittest.TestCase):
    def test_render_writes_media_from_the_record(self):
        """The renderer reads only the record: a GIF, the last-frame preview, one still per recipe phase and its
        index (identity, view, picks, colouring rule)."""
        from scripts.monolithic_reference.render_tet_contact import keyframes, render  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as directory:
            run = _write_stack(Path(directory) / "run", gap=0.0003, tet_contact="method", split=1.0)
            out = render(run, fps=1000, output=Path(directory) / "media")
            for name in ("render.gif", "preview.png", "keyframe-0-settle.png", "keyframe-1-rest.png", "render.json"):
                self.assertTrue((out / name).is_file(), name)
            index = json.loads((out / "render.json").read_text())
            self.assertEqual([k["phase"] for k in index["keyframes"]], ["settle", "rest"])
            self.assertEqual([k["step"] for k in index["keyframes"]], [1, 4])
            self.assertEqual(index["source_sha"], "synthetic")
        recipe = {"phases": [{"name": "a", "steps": 2}, {"name": "b", "steps": 3}, {"name": "c", "steps": 4}]}
        # A partial record keeps the phases it reaches, each at its last recorded step.
        self.assertEqual(keyframes(recipe, np.arange(0, 4)), [("a", 2), ("b", 3)])

    def test_readme_template_is_filled_from_the_judged_record(self):
        """The README generator refuses an unjudged record; judged, every section but the analysis comes from the
        record (identity, verdict and gate table, STOPPED list, negative control, media), and the analysis is a
        hand-written template."""
        from scripts.monolithic_reference import tet_contact_readme  # noqa: PLC0415
        from scripts.monolithic_reference.render_tet_contact import render  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as directory:
            run = _write_stack(Path(directory) / "run", gap=0.0003)
            with self.assertRaisesRegex(ValueError, "judge the record"):
                tet_contact_readme.readme(run)
            tet_contact_criteria.main([str(run), "--gates", str(FROZEN_GATES)])
            render(run, fps=1000)
            text = tet_contact_readme.readme(run)
            criteria = json.loads((run / "criteria.json").read_text())
            for needle in (
                f"# E1 fp64 cpu: {criteria['verdict']}",
                "| source commit | `synthetic` |",
                "| solver precision and device as run | fp64 on cpu (equal to the arguments: True) |",
                f"newton `{criteria['evaluator']['newton']}`",
                f"sha256 `{criteria['gates_sha256']}`",
                "| hard_failures | 0 | 0 | True |",
                "STOPPED steps (step, reason): []",
                "No negative control is recorded",
                "`keyframe-1-rest.png`: phase rest, step 4",
                "## Analysis",
            ):
                self.assertIn(needle, text)
            control = _write_stack(Path(directory) / "control", gap=-0.002, shift=(0.003, 0.002))
            tet_contact_criteria.main([str(control), "--gates", str(FROZEN_GATES), "--negative-control-of", str(run)])
            self.assertIn("NEGATIVE_CONTROL_NOT_CONFIRMED", tet_contact_readme.readme(control))
            self.assertIn(str(control.resolve()), tet_contact_readme.readme(run, negative_control=control))
            # A control judged against another commit of this directory, or rewritten after judging, is refused.
            control_criteria = json.loads((control / "criteria.json").read_text())
            moved = copy.deepcopy(control_criteria)
            moved["negative_control"]["acceptance_source_sha"] = "an earlier commit"
            (control / "criteria.json").write_text(json.dumps(moved))
            with self.assertRaisesRegex(ValueError, "judged against commit"):
                tet_contact_readme.readme(run, negative_control=control)
            (control / "criteria.json").write_text(json.dumps(control_criteria))
            control_summary = (control / "summary.json").read_text()
            (control / "summary.json").write_text(json.dumps({**json.loads(control_summary), "status": "PARTIAL"}))
            with self.assertRaisesRegex(ValueError, "judge the negative control again"):
                tet_contact_readme.readme(run, negative_control=control)
            (control / "summary.json").write_text(control_summary)
            self.assertIn(str(control.resolve()), tet_contact_readme.readme(run, negative_control=control))
            # The control of another run is refused.
            other = _write_stack(Path(directory) / "other", gap=0.0003)
            foreign = _write_stack(Path(directory) / "foreign", gap=-0.002, shift=(0.003, 0.002))
            tet_contact_criteria.main([str(foreign), "--negative-control-of", str(other)])
            with self.assertRaisesRegex(ValueError, "not of"):
                tet_contact_readme.readme(run, negative_control=foreign)
            # A record rewritten after it was judged is refused.
            summary = json.loads((run / "summary.json").read_text())
            (run / "summary.json").write_text(json.dumps({**summary, "status": "PARTIAL"}))
            with self.assertRaisesRegex(ValueError, "judge the record again"):
                tet_contact_readme.readme(run)


def _topology(vertex_sets, tet_sets, *, density=DENSITY, ground=0.0, radius=0.0002):
    rest = np.vstack(vertex_sets)
    ranges, tet_ranges, tets, start, tet_start = [], [], [], 0, 0
    for v, t in zip(vertex_sets, tet_sets, strict=True):
        ranges.append((start, start + len(v)))
        tet_ranges.append((tet_start, tet_start + len(t)))
        tets.append(t + start)
        start, tet_start = start + len(v), tet_start + len(t)
    tets = np.vstack(tets)
    volume = np.abs(np.linalg.det(np.stack([rest[tets[:, k]] - rest[tets[:, 0]] for k in (1, 2, 3)], axis=-1))) / 6
    mass = np.zeros(len(rest))
    np.add.at(mass, tets.ravel(), np.repeat(density * volume / 4, 4))
    return {
        "particle_ranges": np.asarray(ranges),
        "tet_ranges": np.asarray(tet_ranges),
        "rest_positions": rest,
        "tet_indices": tets,
        "tet_mu": np.full(len(tets), MU),
        "tet_lambda": np.full(len(tets), LAMBDA),
        "particle_mass": mass,
        "density": np.array([density]),
        "gravity": np.array([0.0, 0.0, -9.81]),
        "dt": np.array([0.001]),
        "ground_height": np.array([ground]),
        "particle_radius": np.array([radius]),
        "shape_margin": np.array([0.0]),
        "wall_centers": np.zeros((0, 3)),
        "wall_half_extents": np.zeros((0, 3)),
    }


def _write_stack(
    directory,
    *,
    gap,
    ground_carries="all",
    kick=0.0,
    tet_contact="off",
    shift=(0.0, 0.0),
    split=None,
    method=None,
    config=None,
    lift=0.0,
):
    """A record of three resting cube_r1 blocks (E1 roles) over four published steps.

    ``kick`` is the top block's x speed at step 3, or a {step: speed} map. ``lift`` raises the whole scene,
    ground plane included, so only the gravity origin moves.

    ``split`` adds a tet_contact_particle_force field: the weight W of the upper blocks pushes down on the
    bottom block's top face and up on the middle block's bottom face (times ``split``, so -1 flips the sign).
    """
    v, tets = _asset("soft_cube_40mm/cube_r1.npz")
    radius = 0.0002
    z0 = 0.02 + radius + lift
    offsets = [np.array([*(shift if k == 1 else (0.0, 0.0)), z0 + k * (0.04 + gap)]) for k in range(3)]
    bodies = [v + offset for offset in offsets]
    topology = _topology(bodies, [tets] * 3, radius=radius, ground=lift)
    # The rest geometry is each block's own asset shape; only the placement differs.
    x = np.vstack(bodies)
    mass = topology["particle_mass"]
    force = np.zeros_like(x)
    bottom = np.flatnonzero(np.isclose(x[:125, 2], radius + lift))
    carried = mass.sum() if ground_carries == "all" else mass[:125].sum()
    force[bottom, 2] = carried * 9.81 / len(bottom)
    split_force = None
    if split is not None:
        weight = mass[125:].sum() * 9.81
        top = np.flatnonzero(np.isclose(x[:125, 2], x[:125, 2].max()))
        lower = 125 + np.flatnonzero(np.isclose(x[125:250, 2], x[125:250, 2].min()))
        split_force = np.zeros_like(x)
        split_force[top, 2] = -split * weight / len(top)
        split_force[lower, 2] = split * weight / len(lower)
    recipe = load_recipe(RECIPES["E1"])
    recipe["phases"] = [{"name": "settle", "steps": 1, "driven": False}, {"name": "rest", "steps": 3, "driven": False}]
    recipe["bodies"] = [{"asset": "cube_r1", "position_m": [0, 0, z0 + k * (0.04 + gap)]} for k in range(3)]
    recipe["ground"] = dict(recipe["ground"], height_m=lift)
    directory.mkdir(parents=True)
    frames = {"step": [], "x": [], "v": [], "contact_particle_force": []}
    if split_force is not None:
        frames["tet_contact_particle_force"] = []
    speeds = kick if isinstance(kick, dict) else ({3: kick} if kick else {})
    for step in range(5):
        velocity = np.zeros_like(x)
        velocity[250:] = [speeds.get(step, 0.0), 0, 0]
        # As the solver publishes since PR3b: the contact particle force includes the tet-tet split.
        published = force if split_force is None else force + split_force
        for key, value in (("step", step), ("x", x), ("v", velocity), ("contact_particle_force", published)):
            frames[key].append(np.asarray(value))
        if split_force is not None:
            frames["tet_contact_particle_force"].append(split_force)
    np.savez(directory / "initial.npz", **{k: v[0] for k, v in frames.items()})
    np.savez(directory / "frames-0000.npz", **{k: np.stack(v[1:]) for k, v in frames.items()})
    np.savez(directory / "topology.npz", **topology)
    if method is None and tet_contact == "method":
        method = json.loads(METHOD.read_text())
    manifest = {
        "recipe": recipe,
        "arguments": {"scene": "E1", "precision": "fp64", "device": "cpu", "graph": False, "tet_contact": tet_contact},
        "device": "cpu",
        "solver_precision": "fp64",
        "source": str(ROOT),
        "source_sha": "synthetic",
        "environment": {"newton": str(ROOT / "newton/__init__.py")},
        "git_status": "",
        "recipe_sha256": None,
        "method": method,
        "tet_contact_config": config,
        "untracked_files_sha256": {},
        "source_files_changed_during_run": [],
    }
    summary = {
        "status": "COMPLETE",
        "publication_counts": {"CONVERGED": 4, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": 0},
        "published_steps": 4,
        "attempted_requests": 4,
        "stopped_steps": [],
        "chunks": ["frames-0000.npz"],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "summary.json").write_text(json.dumps(summary))
    row = {
        "nonlinear_iterations": 2,
        "linear_iterations": 10,
        "regularization_retries": 0,
        "triplet_count": 0,
        "step_seconds": 0.1,
        "graph_captures": 0,
        "publication_status": "CONVERGED",
    }
    (directory / "steps.jsonl").write_text("".join(json.dumps({"step": k, **row}) + "\n" for k in range(1, 5)))
    return directory


def _write_single(directory, *, replays, captures=None):
    """A complete canonical single-cube record (frozen single recipe, cube_r2 at rest on the ground, 2000 steps,
    FP32 CUDA graph arguments) whose steps.jsonl rows carry ``replays(step)`` cumulative graph launches and
    ``captures(step)`` cumulative captures (default: 4, but never more than the launches, as in a valid record)."""
    if captures is None:

        def captures(step):
            return min(4, replays(step))

    recipe_file = RECIPES["single"]
    recipe = json.loads(recipe_file.read_text())
    v, tets = _asset("soft_cube_40mm/cube_r2.npz")
    radius = float(recipe["particle_radius_m"])
    x = v + np.array([0.0, 0.0, 0.02 + radius])
    topology = _topology([x], [tets], radius=radius)
    mass = topology["particle_mass"]
    force = np.zeros_like(x)
    bottom = np.flatnonzero(np.isclose(x[:, 2], radius))
    force[bottom, 2] = mass.sum() * 9.81 / len(bottom)
    steps = sum(phase["steps"] for phase in recipe["phases"])
    directory.mkdir(parents=True)
    frame = {"x": x, "v": np.zeros_like(x), "contact_particle_force": force}
    np.savez(directory / "initial.npz", step=np.int64(0), **frame)
    np.savez(
        directory / "frames-0000.npz",
        step=np.arange(1, steps + 1, dtype=np.int64),
        **{key: np.repeat(value[None], steps, axis=0) for key, value in frame.items()},
    )
    np.savez(directory / "topology.npz", **topology)
    manifest = {
        "recipe": recipe,
        "recipe_sha256": _sha(recipe_file),
        "arguments": {
            "scene": "single-cube",
            "precision": "fp32",
            "device": "cuda:0",
            "graph": True,
            "tet_contact": "off",
        },
        "device": "cuda:0",
        "solver_precision": "fp32",
        "source": str(ROOT),
        "source_sha": "synthetic",
        "environment": {"newton": str(ROOT / "newton/__init__.py")},
        "git_status": "",
        "method": None,
        "method_sha256": None,
        "untracked_files_sha256": {},
        "source_files_changed_during_run": [],
    }
    summary = {
        "status": "COMPLETE",
        "publication_counts": {"CONVERGED": steps, "STOPPED_ACCEPTED": 0, "HARD_FAILURE": 0},
        "published_steps": steps,
        "attempted_requests": steps,
        "stopped_steps": [],
        "chunks": ["frames-0000.npz"],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "summary.json").write_text(json.dumps(summary))
    rows = [
        {
            "step": step,
            "nonlinear_iterations": 2,
            "linear_iterations": 10,
            "regularization_retries": 0,
            "triplet_count": 0,
            "step_seconds": 0.01,
            "graph_captures": captures(step),
            "graph_replays": replays(step),
            "publication_status": "CONVERGED",
        }
        for step in range(1, steps + 1)
    ]
    (directory / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return directory


class TestRecipes(unittest.TestCase):
    def test_fixtures_validate_and_build(self):
        """All draft recipes validate; models place each asset separately and start apart."""
        expected = {"E1": (3, 1029), "E2": (2, 686), "E3": (8, 1000)}
        for scene, (bodies, particles) in expected.items():
            with self.subTest(scene=scene):
                recipe = load_recipe(RECIPES[scene])
                self.assertEqual(recipe["status"], "frozen")
                self.assertEqual(sum(p["steps"] for p in recipe["phases"]), {"E1": 2000, "E2": 2300, "E3": 2500}[scene])
                model, info = build_model(recipe, scene)
                self.assertEqual(len(info["particle_ranges"]), bodies)
                self.assertEqual(model.particle_count, particles)
                self.assertGreaterEqual(min(info["initial_gaps_m"].values()), 0.0)
        single = load_recipe(RECIPES["single"])
        for scene in ("single-cube", "single-ball"):
            model, info = build_model(single, scene)
            self.assertEqual(len(info["particle_ranges"]), 1)

    def test_missing_unknown_and_invalid_fields_are_named(self):
        base = load_recipe(RECIPES["E2"])
        cases = [
            (lambda r: r.pop("dt_s"), "lacks field dt_s"),
            (lambda r: r["solver"].pop("contact_stiffness"), "lacks field solver.contact_stiffness"),
            (lambda r: r["plates"]["pd"].pop("ke"), "lacks field plates.pd.ke"),
            (lambda r: r["phases"][1].pop("plate_inward_end_m"), r"lacks field phases\[1\].plate_inward_end_m"),
            (lambda r: r.update(extra=1), "unknown field extra"),
            (lambda r: r["solver"].update(contact_model="C-IE"), "unknown field solver.contact_model"),
            (lambda r: r["phases"][0].update(steps=300.0), r"phases\[0\].steps must be an integer"),
            (lambda r: r["phases"][0].update(steps="300"), r"phases\[0\].steps must be an integer"),
            (lambda r: r["phases"][0].update(steps=True), r"phases\[0\].steps must be an integer"),
            (
                lambda r: r["solver"].update(newton_max_iterations=2.5),
                "solver.newton_max_iterations must be an integer",
            ),
            (lambda r: r.update(dt_s=-1), "dt_s must be a finite positive number"),
            (lambda r: r["bodies"][0].update(asset="cube_r9"), r"bodies\[0\].asset must be one of"),
        ]
        for mutate, message in cases:
            with self.subTest(message=message):
                recipe = copy.deepcopy(base)
                mutate(recipe)
                with self.assertRaisesRegex(ValueError, message):
                    validate_recipe(recipe)

    def test_yaw_recipe_turns_blocks(self):
        """The diagnostic yaw recipe (P9e PR3s, not frozen) is the frozen E1 recipe with the middle block turned
        +10 degrees and the top block -7 degrees about the vertical axis through its placement point."""
        frozen = load_recipe(RECIPES["E1"])
        recipe = load_recipe(FIXTURES / "tet_contact_e1_stack_yaw_v1.json")
        self.assertEqual(recipe["status"], "draft")
        self.assertEqual([b.get("yaw_deg") for b in recipe["bodies"]], [None, 10.0, -7.0])
        stripped = copy.deepcopy(recipe)
        for body in stripped["bodies"]:
            body.pop("yaw_deg", None)
        for key in ("status", "description"):
            stripped[key] = frozen[key]
        self.assertEqual(stripped, frozen)
        model, info = build_model(recipe, "E1")
        reference, _info = build_model(frozen, "E1")
        x, x0 = model.particle_q.numpy().astype(float), reference.particle_q.numpy().astype(float)
        self.assertEqual([b.get("yaw_deg") for b in info["bodies"]], [None, 10.0, -7.0])
        for (a, b), body in zip(info["particle_ranges"], recipe["bodies"], strict=True):
            angle = np.radians(body.get("yaw_deg", 0.0))
            turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0, 0, 1.0]])
            centre = np.asarray(body["position_m"])
            np.testing.assert_allclose(x[a:b], (x0[a:b] - centre) @ turn.T + centre, rtol=0.0, atol=1e-7)
        for value in ("10", True, float("nan")):
            with self.subTest(yaw_deg=value):
                bad = copy.deepcopy(recipe)
                bad["bodies"][1]["yaw_deg"] = value
                with self.assertRaisesRegex(ValueError, r"bodies\[1\].yaw_deg must be a finite number"):
                    validate_recipe(bad)

    def test_overlapping_start_is_rejected(self):
        recipe = load_recipe(RECIPES["E1"])
        recipe["bodies"][1]["position_m"][2] = recipe["bodies"][0]["position_m"][2] + 0.0402
        with self.assertRaisesRegex(ValueError, "bodies 0 and 1 start"):
            build_model(recipe, "E1")

    def test_plate_profile(self):
        """E2 plates follow the recipe's phase end displacements with C2 ramps and zero end velocity."""
        recipe = load_recipe(RECIPES["E2"])
        ends, t = [], 0.0
        for phase in recipe["phases"]:
            t += phase["steps"] * recipe["dt_s"]
            u, du = plate_inward(recipe, t)
            ends.append(u)
            self.assertAlmostEqual(du, 0.0, places=12)
        self.assertEqual(ends, [p["plate_inward_end_m"] for p in recipe["phases"]])

    def test_survey_counts(self):
        """Packed E1: two 72-triangle interfaces, three samples each, both directions."""
        report = survey(load_recipe(RECIPES["E1"]), json.loads(METHOD.read_text()))
        self.assertEqual(report["samples_total"], 3 * 432 * 3)
        self.assertEqual(report["states"]["initial"]["contacts"], 0)
        packed = report["states"]["packed"]
        self.assertEqual(packed["contacts"], 2 * 72 * 3 * 2)
        self.assertEqual(packed["pre_compressed_samples"], 2 * 72 * 3 * 2)
        self.assertEqual(packed["inside_samples"], 0)
        self.assertEqual(packed["strict_intersections"], 0)


class TestRunnerReceipt(unittest.TestCase):
    def test_receipt_binds_sha_and_inputs(self):
        from scripts.monolithic_reference.run_tet_contact import main as run_main  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            code = run_main(
                [
                    "single-cube",
                    "--recipe",
                    str(RECIPES["single"]),
                    "--method",
                    str(METHOD),
                    "--precision",
                    "fp64",
                    "--max-steps",
                    "1",
                    "--output",
                    str(output),
                ]
            )
            self.assertEqual(code, 0)
            manifest = json.loads((output / "manifest.json").read_text())
            summary = json.loads((output / "summary.json").read_text())
            # The real receipt binds the pinned frozen single recipe (content and hash).
            _, conditions = qualification("single-cube", dict(GATES, status="frozen"), manifest)
            self.assertTrue(conditions["recipe_canonical"], conditions)
            self.assertTrue(conditions["recipe_frozen"])
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            self.assertEqual(manifest["source_sha"], head)
            self.assertEqual(manifest["recipe_sha256"], hashlib.sha256(RECIPES["single"].read_bytes()).hexdigest())
            self.assertEqual(manifest["method_sha256"], hashlib.sha256(METHOD.read_bytes()).hexdigest())
            self.assertFalse(manifest["method_used_by_solver"])
            self.assertIsNone(manifest["tet_contact_config"])
            hashes = manifest["source_files_sha256"]
            self.assertEqual(hashes[str(RECIPES["single"].resolve())], manifest["recipe_sha256"])
            self.assertIn(str((ROOT / "scripts/monolithic_reference/run_tet_contact.py").resolve()), hashes)
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertEqual(sum(summary["publication_counts"].values()), 1)
            for line in (output / "files.sha256").read_text().splitlines():
                digest, name = line.split("  ")
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            with np.load(output / "frames-0000.npz") as frames:
                self.assertEqual(set(frames.files), {"step", "x", "v", "contact_particle_force"})
            row = json.loads((output / "steps.jsonl").read_text().splitlines()[0])
            for name in ("non_positive_curvature", "near_zero_curvature", "control_seconds", "step_seconds"):
                self.assertIn(name, row)

    def test_receipt_tracks_sources_through_a_failure(self):
        """The receipt hashes every tracked file under newton/ and scripts/monolithic_reference/ (not only the
        monolithic solver directory) and the inputs; when the rollout raises, the end-of-run check is still
        written, and an input changed during the run is named."""
        from scripts.monolithic_reference import run_tet_contact  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as directory:
            recipe = Path(directory) / "recipe.json"
            recipe.write_bytes(RECIPES["single"].read_bytes())

            def fail(scene):
                recipe.write_text(recipe.read_text() + "\n")
                raise RuntimeError("injected rollout failure")

            output = Path(directory) / "run"
            with mock.patch.object(run_tet_contact.TetContactScene, "solve_step", fail):
                code = run_tet_contact.main(
                    [
                        "single-cube",
                        "--recipe",
                        str(recipe),
                        "--precision",
                        "fp64",
                        "--max-steps",
                        "1",
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(code, 1)
            manifest = json.loads((output / "manifest.json").read_text())
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["status"], "HARD_FAILURE")
            self.assertIn("injected rollout failure", summary["error"])
            self.assertEqual(manifest["source_files_changed_during_run"], [str(recipe.resolve())])
            hashes = manifest["source_files_sha256"]
            for name in (
                "newton/_src/sim/model.py",
                "newton/__init__.py",
                "scripts/monolithic_reference/tet_contact_criteria.py",
            ):
                self.assertIn(str((ROOT / name).resolve()), hashes)

    def test_receipt_records_predictor_fallbacks(self):
        """Each step row records the S-003 restart from the step start (count, trigger, reason) and the summary
        lists the restarted steps; the judge reports them. The restart is forced at the second step's prediction
        through the domain check."""
        from newton._src.solvers.monolithic.solver_monolithic import SolverMonolithic  # noqa: PLC0415
        from scripts.monolithic_reference.run_tet_contact import main as run_main  # noqa: PLC0415

        domain, forced = SolverMonolithic._domain, []

        def outside_at_step_two(solver, state):
            if solver._step_generation == 2 and not forced:
                forced.append(state)
                return False
            return domain(solver, state)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(SolverMonolithic, "_domain", outside_at_step_two),
        ):
            output = Path(directory) / "run"
            code = run_main(
                [
                    "single-cube",
                    "--recipe",
                    str(RECIPES["single"]),
                    "--precision",
                    "fp64",
                    "--max-steps",
                    "3",
                    "--output",
                    str(output),
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(len(forced), 1)
            rows = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines()]
            self.assertEqual([r["predictor_fallbacks"] for r in rows], [0, 1, 0])
            self.assertEqual(rows[1]["predictor_fallback"]["trigger"], "domain")
            self.assertNotIn("predictor_fallback", rows[0])
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["predictor_fallbacks"], 1)
            self.assertEqual(summary["predictor_fallback_steps"], [2])
            criteria, _ = evaluate(load_run(output), GATES)
            self.assertEqual(criteria["diagnostics"]["predictor_fallbacks"], 1)
            self.assertEqual(criteria["diagnostics"]["predictor_fallback_steps"], [2])

    def test_runner_runs_and_records_a_preconditioner(self):
        """``--preconditioner`` reaches the solver and the manifest (the option and the solver's report); a run of
        another method than block Jacobi is outside the acceptance configuration, so it never passes plainly."""
        from scripts.monolithic_reference.run_tet_contact import main as run_main  # noqa: PLC0415
        from scripts.monolithic_reference.tet_contact_criteria import acceptance_configuration  # noqa: PLC0415

        option = {"method": "chebyshev", "degree": 5}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            arguments = ["single-cube", "--recipe", str(RECIPES["single"]), "--precision", "fp64", "--max-steps", "1"]
            code = run_main([*arguments, "--preconditioner", json.dumps(option), "--output", str(output)])
            self.assertEqual(code, 0)
            manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual((manifest["preconditioner"]["method"], manifest["preconditioner"]["degree"]), ("chebyshev", 5))
        self.assertEqual(manifest["solver_preconditioner"], manifest["preconditioner"])
        accepted = {"precision": "fp32", "device": "cuda:0", "graph": True}
        self.assertTrue(acceptance_configuration(accepted))
        self.assertTrue(acceptance_configuration({**accepted, "preconditioner": "block_jacobi"}))
        self.assertFalse(acceptance_configuration({**accepted, "preconditioner": json.dumps(option)}))

    def test_runner_refuses_a_state_without_the_split_fields(self):
        """--tet-contact method refuses a solver state that publishes no tet_contact_* fields (the judge's force
        balance needs the split force) instead of falling back to the total contact force; the failure is
        recorded."""
        from newton._src.solvers.monolithic import solver_monolithic  # noqa: PLC0415
        from scripts.monolithic_reference.run_tet_contact import main as run_main  # noqa: PLC0415

        original = solver_monolithic.CoupledState

        def without_split_fields(*args, **kwargs):
            return original(*args, **{**kwargs, "tet_contact": False})

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            with mock.patch.object(solver_monolithic, "CoupledState", without_split_fields):
                code = run_main(
                    [
                        "E1",
                        "--recipe",
                        str(RECIPES["E1"]),
                        "--method",
                        str(METHOD),
                        "--tet-contact",
                        "method",
                        "--precision",
                        "fp64",
                        "--max-steps",
                        "1",
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(code, 1)
            summary = json.loads((output / "summary.json").read_text())
        self.assertNotEqual(summary["status"], "COMPLETE")
        self.assertIn("publishes no tet_contact_* fields", summary["error"])

    def test_receipt_records_the_tet_contact_configuration(self):
        """With tet contact on, the manifest records the solver's resolved configuration, and it binds to the
        constants at the run's commit (the judge's tet-tet law)."""
        from scripts.monolithic_reference.run_tet_contact import main as run_main  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            code = run_main(
                [
                    "E1",
                    "--recipe",
                    str(RECIPES["E1"]),
                    "--method",
                    str(METHOD),
                    "--tet-contact",
                    "method",
                    "--precision",
                    "fp64",
                    "--max-steps",
                    "1",
                    "--output",
                    str(output),
                ]
            )
            self.assertEqual(code, 0)
            manifest = json.loads((output / "manifest.json").read_text())
            config = manifest["tet_contact_config"]
            self.assertEqual(set(TET_CONSTANTS) - set(config), set())
            self.assertEqual(config["thickness"], json.loads(METHOD.read_text())["tet_contact"]["thickness"])
            if manifest["git_status"] == "":
                bound, reason = tet_contact_identity(manifest)
                self.assertIsNone(reason)
                self.assertEqual(bound, config)

    def test_method_and_scene_errors(self):
        from scripts.monolithic_reference.run_tet_contact import main as run_main  # noqa: PLC0415

        with tempfile.TemporaryDirectory() as directory:
            base = ["--precision", "fp64", "--output", str(Path(directory) / "x")]
            if not tet_contact_supported():
                with self.assertRaisesRegex(NotImplementedError, "not implemented in this checkout"):
                    run_main(
                        [
                            "E1",
                            "--recipe",
                            str(RECIPES["E1"]),
                            "--method",
                            str(METHOD),
                            "--tet-contact",
                            "method",
                            *base,
                        ]
                    )
            with self.assertRaisesRegex(ValueError, "needs --method"):
                run_main(["E1", "--recipe", str(RECIPES["E1"]), "--tet-contact", "method", *base])
            with self.assertRaisesRegex(ValueError, "differs from the recipe scene"):
                run_main(["E2", "--recipe", str(RECIPES["E1"]), *base])
            with self.assertRaisesRegex(ValueError, "requires a CUDA device"):
                run_main(["E1", "--recipe", str(RECIPES["E1"]), "--graph", *base])
            self.assertFalse((Path(directory) / "x").exists())


class TestBitwiseTrace(unittest.TestCase):
    def test_digest_detects_one_bit(self):
        values = np.linspace(0.0, 1.0, 12).reshape(4, 3)
        flipped = values.copy()
        flipped.reshape(-1).view(np.uint64)[5] ^= 1
        self.assertNotEqual(tet_bitwise_trace.digest([("x", values)]), tet_bitwise_trace.digest([("x", flipped)]))
        self.assertEqual(tet_bitwise_trace.digest([("x", values)]), tet_bitwise_trace.digest([("x", values.copy())]))
        # Same bytes under another dtype or shape are a different record.
        self.assertNotEqual(
            tet_bitwise_trace.digest([("x", values)]), tet_bitwise_trace.digest([("x", values.reshape(3, 4))])
        )

    def test_repeated_trace_is_identical_and_perturbation_is_detected(self):
        scenes, steps, key = ["single-cube-r2"], 2, "single-cube-r2/cpu/fp64"
        a = tet_bitwise_trace.trace(scenes, steps, ["cpu"])
        b = tet_bitwise_trace.trace(scenes, steps, ["cpu"])
        same = tet_bitwise_trace.compare(a, b)
        self.assertEqual(same[key]["verdict"], "IDENTICAL")
        self.assertEqual(same["single-cube-r2/cpu/fp32"]["verdict"], "IDENTICAL")
        self.assertEqual(same["single-cube-r2/cuda:0/fp64"]["verdict"], "NOT_RUN")
        entry = a["scenes"][key]
        # Graph capture/replay totals come from the solver's Stats (eager CPU: none).
        self.assertEqual((entry["graph_captures"], entry["graph_replays"]), (0, 0))
        self.assertFalse(entry["graph_requested"])
        names = entry["state_arrays"]
        self.assertIn("_monolithic_coupled.contact_particle_force", names)
        self.assertIn("_monolithic_coupled.bound_v", names)
        self.assertIn("particle_q", names)
        # A one-bit velocity change (with its bound history copy) changes the dynamics from that step on.
        velocity = tet_bitwise_trace.trace(scenes, steps, ["cpu"], perturb=(key, 2, "velocity"))
        changed = tet_bitwise_trace.compare(a, velocity)
        self.assertEqual(changed[key]["verdict"], "DIFFERENT")
        self.assertEqual(changed[key]["first_step"], 2)
        self.assertIn("state", changed[key]["fields"])
        self.assertEqual(changed["single-cube-r2/cpu/fp32"]["verdict"], "IDENTICAL")
        # A one-bit change of the published force alone: only the private history array and the force record.
        force = tet_bitwise_trace.trace(scenes, steps, ["cpu"], perturb=(key, 2, "force"))
        self.assertEqual(force["scenes"][key]["perturbed"]["arrays"], ["_monolithic_coupled.contact_particle_force"])
        changed = tet_bitwise_trace.compare(a, force)
        self.assertEqual(changed[key]["verdict"], "DIFFERENT")
        self.assertEqual(changed[key]["first_step"], 2)
        self.assertEqual(changed[key]["fields"], ["state", "forces"])
        # An acknowledged Stats change is listed, not compared; the state still is.
        renamed = copy.deepcopy(b)
        for record in renamed["scenes"][key]["records"]:
            record["stats"]["preconditioner_kind"] = repr("renamed")
        self.assertEqual(tet_bitwise_trace.compare(a, renamed)[key]["verdict"], "DIFFERENT")
        listed = tet_bitwise_trace.compare(a, renamed, ["preconditioner_kind"])[key]
        self.assertEqual(listed["verdict"], "IDENTICAL")
        old = a["scenes"][key]["records"][0]["stats"]["preconditioner_kind"]
        self.assertEqual(
            listed["stats_allowed_to_differ"]["preconditioner_kind"], {"steps_differ": 2, "pairs": [[old, "'renamed'"]]}
        )
        listed = tet_bitwise_trace.compare(velocity, renamed, ["preconditioner_kind"])[key]
        self.assertEqual(listed["verdict"], "DIFFERENT")
        self.assertIn("state", listed["fields"])
        # Only an acknowledged report change may be listed: a numeric Stats field is refused.
        with self.assertRaisesRegex(ValueError, r"\['linear_iterations'\] are not acknowledged"):
            tet_bitwise_trace.compare(a, renamed, ["preconditioner_kind", "linear_iterations"])
        quick = tet_bitwise_trace.trace(["quick-franka-grasp"], 1, ["cpu"])
        self.assertEqual(quick["scenes"]["quick-franka-grasp/cpu/fp64"]["status"], "NOT_APPLICABLE")

    def test_multi_tet_scenes_are_opt_in(self):
        """Set X2' scenes (E1-E3 with tet contact off) are traced only when named, on CPU FP64 eager and CUDA FP32
        graph, hash their recipe and asset; a repeated one-step E1 trace is identical."""
        opt_in = ("multi-e1-off", "multi-e2-off", "multi-e3-off")
        # The S-008 rigid and pr scenes and the P13 cloth scenes are opt-in as well.
        self.assertEqual(
            tet_bitwise_trace.OPT_IN_SCENES,
            (
                *opt_in,
                "rigid-box-drop",
                "rigid-box-drop-refine10",
                "rigid-ball-ramp",
                "rigid-mixed-drop",
                "rigid-stack-64",
                "pr-floating-hold",
                "pr-convex-capsule-drop",
                "pr-fist-self",
                "pr-tet-stack",
                "pr-cloth-point-cloud",
                "pr-cable-pile",
                "pr-cable-cross",
                "pr-admittance-hold",
                "pr-rigid-stack-short",
                "pr-tet-twist-short",
                "pr-tet-twist-sgs",
                "pr-tet-twist-chebyshev",
                "pr-cloth-orthotropic",
                "pr-cloth-swing-short",
                "pr-cloth-clamp-short",
                "pr-tactile-press-short",
                "pr-tactile-stiffness-short",
                "pr-tactile-punch-short",
                "pr-tactile-finger-short",
                "cloth-stack-small",
                "cloth-stack-sphere",
                "cloth-stack-table",
                "cloth-stack-sphere-mesh",
                "cloth-pair",
                "cloth-self-fold",
                "cloth-hang-40",
                "cloth-hang-64",
            ),
        )
        self.assertFalse(set(opt_in) & set(tet_bitwise_trace.DEFAULT_SCENES))
        self.assertEqual(
            set(tet_bitwise_trace.DEFAULT_SCENES) | set(tet_bitwise_trace.OPT_IN_SCENES), set(tet_bitwise_trace.SCENES)
        )
        self.assertEqual(tet_bitwise_trace.CONFIGS["multi-off"], (("cpu", "fp64", False), ("cuda:0", "fp32", True)))
        for name in opt_in:
            self.assertEqual(tet_bitwise_trace.SCENES[name][1], "multi-off")
            self.assertEqual(tet_bitwise_trace.SCENE_MODULES[name], ("tet_contact_scenes",))
        inputs = tet_bitwise_trace.identity(None, ["multi-e1-off"], ["cpu"])["input_sha256"]
        self.assertEqual(
            set(inputs),
            {
                "scripts/monolithic_reference/fixtures/tet_contact_e1_stack_frozen_v1.json",
                "scripts/monolithic_reference/fixtures/soft_cube_40mm/cube_r2.npz",
            },
        )
        a = tet_bitwise_trace.trace(["multi-e1-off"], 1, ["cpu"])
        b = tet_bitwise_trace.trace(["multi-e1-off"], 1, ["cpu"])
        same = tet_bitwise_trace.compare(a, b)
        self.assertEqual(same["multi-e1-off/cpu/fp64"]["verdict"], "IDENTICAL")
        self.assertEqual(same["multi-e1-off/cuda:0/fp32"]["verdict"], "NOT_RUN")
        self.assertNotIn("multi-e1-off/cpu/fp32", a["scenes"])

    def test_inputs_are_scoped_and_required(self):
        """A trace hashes only the inputs of the scenes it builds; a missing input fails it."""
        single = tet_bitwise_trace.identity(None, ["single-cube-r2"], ["cpu"])["input_sha256"]
        self.assertEqual(
            set(single),
            {
                "scripts/monolithic_reference/fixtures/tet_contact_single_frozen_v1.json",
                "scripts/monolithic_reference/fixtures/soft_cube_40mm/cube_r2.npz",
            },
        )
        quick_cpu = tet_bitwise_trace.identity(None, ["quick-franka-grasp"], ["cpu"])["input_sha256"]
        self.assertEqual(quick_cpu, {})  # not built on CPU
        quick_cuda = tet_bitwise_trace.identity(None, ["quick-franka-grasp"], ["cuda:0"])["input_sha256"]
        self.assertEqual(set(quick_cuda), {"scripts/monolithic_reference/fixtures/quick_cases_v1.json"})
        # The same device predicate as the trace: quick windows are configured on cuda:0 only.
        self.assertEqual(tet_bitwise_trace.scene_inputs(["quick-franka-grasp"], ["cuda:1"]), [])
        for scenes, devices in (([], ["cpu"]), (["single-cube-r2"], [])):
            with self.assertRaisesRegex(ValueError, "needs the traced scenes and devices"):
                tet_bitwise_trace.identity(None, scenes, devices)
        assets = tet_bitwise_trace.identity(None, ["single-cube-r2"], ["cpu"])["assets"]
        manifest = ROOT / "asset/monolithic/files.sha256"
        self.assertEqual(assets["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
        missing = {"single-cube-r2": (("scripts/monolithic_reference/fixtures/absent_v1.json", "helpers"),)}
        with mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, missing):
            with self.assertRaisesRegex(FileNotFoundError, "absent_v1.json"):
                tet_bitwise_trace.identity(None, ["single-cube-r2"], ["cpu"])

    def test_unhashed_input_is_a_difference(self):
        """An input hashed as None (older reports) on both sides, or on one side only, fails the comparison."""
        scenes = {
            "key/cpu/fp64": {"status": "TRACED", "records": [{"state": "s", "forces": "f", "stats": {}, "error": None}]}
        }
        identity = {
            "checkout": "x",
            "checkout_head": "0",
            "newton_file": "x",
            "tool_sha256": TOOL_SHA,
            "checkout_newton_status": "",
            "assets": {"manifest_sha256": "m"},
        }
        cases = (
            ({"f": {"sha256": None}}, {"f": {"sha256": None}}),
            ({"f": {"sha256": "a"}}, {}),
            ({"f": {"sha256": "a"}}, {"f": {"sha256": "b"}}),
        )
        for left, right in cases:
            a = {"identity": dict(identity, input_sha256=left), "scenes": scenes, "identity_drift": {}}
            b = {"identity": dict(identity, input_sha256=right), "scenes": scenes, "identity_drift": {}}
            self.assertEqual(tet_bitwise_trace.inputs_differ(a, b), ["f"])
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                paths = [Path(directory) / "a.json", Path(directory) / "b.json"]
                for path, report in zip(paths, (a, b), strict=True):
                    path.write_text(json.dumps(report))
                self.assertEqual(tet_bitwise_trace.main(["compare", *map(str, paths)]), 1)
        same = {"identity": dict(identity, input_sha256={"f": {"sha256": "a"}}), "scenes": scenes, "identity_drift": {}}
        self.assertEqual(tet_bitwise_trace.inputs_differ(same, same), [])
        # Equal inputs but different (or missing) asset manifests fail the comparison.
        other = {
            "identity": dict(same["identity"], assets={"manifest_sha256": "n"}),
            "scenes": scenes,
            "identity_drift": {},
        }
        unknown = {"identity": dict(same["identity"], assets={"manifest_sha256": None}), "scenes": scenes}
        self.assertTrue(tet_bitwise_trace.assets_equal(same, same))
        self.assertFalse(tet_bitwise_trace.assets_equal(same, other))
        self.assertFalse(tet_bitwise_trace.assets_equal(unknown, unknown))
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            paths = [Path(directory) / "a.json", Path(directory) / "b.json"]
            for path, report in zip(paths, (same, same), strict=True):
                path.write_text(json.dumps(report))
            self.assertEqual(tet_bitwise_trace.main(["compare", *map(str, paths)]), 0)
            paths[1].write_text(json.dumps(other))
            self.assertEqual(tet_bitwise_trace.main(["compare", *map(str, paths)]), 1)

    def test_perturbation_without_particles_is_reported(self):
        """--perturb on a configuration without particle arrays: reason recorded, report written, exit 1."""

        def no_particles(device, precision, graph):
            from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

            solver = SimpleNamespace(
                last_stats=SolverMonolithic.Stats(SolverMonolithic.Status.SUCCESS, rolled_back=True, variational={})
            )
            state = SimpleNamespace(particle_qd=wp.zeros(0, dtype=wp.vec3, device="cpu"))
            return solver, state, lambda: None

        with (
            mock.patch.dict(tet_bitwise_trace.SCENES, {"rigid": (no_particles, "default")}),
            mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, {"rigid": ()}),
            mock.patch.dict(tet_bitwise_trace.SCENE_MODULES, {"rigid": ()}),
        ):
            report = tet_bitwise_trace.trace(["rigid"], 2, ["cpu"], perturb=("rigid/cpu/fp64", 1, "velocity"))
            self.assertFalse(report["perturb"]["applied"])
            self.assertIn("no particle arrays", report["perturb"]["error"])
            self.assertEqual(report["scenes"]["rigid/cpu/fp64"]["status"], "TRACED")
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                output = Path(directory) / "trace.json"
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    code = tet_bitwise_trace.main(
                        [
                            *("trace", "--scenes", "rigid", "--steps", "2", "--devices", "cpu"),
                            *("--perturb", "rigid/cpu/fp64:1", "--output", str(output)),
                        ]
                    )
                self.assertEqual(code, 1)
                self.assertIn("no particle arrays", stderr.getvalue())
                self.assertIn("no particle arrays", json.loads(output.read_text())["perturb"]["error"])

    def test_scene_steps(self):
        """Per-scene steps: fixed floating windows trace their fixture window; overrides apply per scene."""
        for name, (fixed, *_) in tet_bitwise_trace.FLOATING_WINDOWS.items():
            first, last = json.loads((FIXTURES / fixed).read_text())["window_steps"]
            self.assertEqual(tet_bitwise_trace.default_steps(name, "cuda:0"), last - first)
        self.assertEqual(tet_bitwise_trace.default_steps("floating-hand-e1a", "cuda:0"), 100)
        self.assertEqual(tet_bitwise_trace.default_steps("floating-hand-e1a", "cpu"), 100)
        self.assertEqual(tet_bitwise_trace.default_steps("single-cube-r2", "cuda:0"), 100)
        self.assertEqual(tet_bitwise_trace.config_steps("floating-hand-e1a", "cuda:0", steps=7), 7)
        self.assertEqual(
            tet_bitwise_trace.config_steps("floating-hand-e1a", "cpu", steps=7, scene_steps={"floating-hand-e1a": 3}), 3
        )
        with self.assertRaisesRegex(ValueError, "names no traced configuration"):
            tet_bitwise_trace.trace(
                ["single-cube-r2"], None, ["cpu"], perturb=("single-cube-r2/cpu/fp64", 101, "force")
            )
        # Fixed windows are CUDA-only: CPU entries are NOT_APPLICABLE without building anything.
        report = tet_bitwise_trace.trace(["floating-fist-self"], None, ["cpu"])
        self.assertEqual(report["scenes"]["floating-fist-self/cpu/fp32"]["status"], "NOT_APPLICABLE")
        self.assertEqual(report["scenes"]["floating-fist-self/cuda:0/fp32"]["status"], "NOT_RUN")

    def test_activity_probe_and_inactive_window(self):
        """Loaded hand-object and A-self pairs are counted; a window without its required activity is INACTIVE."""
        model = SimpleNamespace(shape_body=wp.array(np.array([-1, 0, 1, 2], dtype=np.int32), device="cpu"))
        probe = tet_bitwise_trace.activity_probe(model, object_body=2)
        loaded, idle = [[1.0, 0, 0, 0, 0, 0], [0.0] * 6], [[0.0] * 6, [0.0] * 6]
        pairs = [
            {"source": 1, "target": 3, "kind": "A-R", "world_wrench": loaded},  # hand-object, loaded
            {"source": 3, "target": 0, "kind": "R-static", "world_wrench": loaded},  # object-ground, loaded
            {"source": 1, "target": 3, "kind": "A-R", "world_wrench": idle},  # hand-object, idle
            {"source": 1, "target": 2, "kind": "A-self", "world_wrench": loaded},  # self pair, loaded
        ]
        counts = probe(SimpleNamespace(variational={"actor_contact_pairs": pairs}))
        # Only the loaded hand (body 0) - object (body 2) pair counts; object-ground (body -1) does not.
        self.assertEqual(counts, {"object_active_pairs": 1, "self_active_pairs": 1})

        def quiet(device, precision, graph):
            from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

            solver = SimpleNamespace(last_stats=SolverMonolithic.Stats(SolverMonolithic.Status.SUCCESS, variational={}))
            state = SimpleNamespace(particle_qd=wp.zeros(0, dtype=wp.vec3, device="cpu"))
            return solver, state, lambda: None, lambda stats: {"object_active_pairs": 0, "self_active_pairs": 0}

        with (
            mock.patch.dict(tet_bitwise_trace.SCENES, {"quiet": (quiet, "default")}),
            mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, {"quiet": ()}),
            mock.patch.dict(tet_bitwise_trace.SCENE_MODULES, {"quiet": ()}),
            mock.patch.dict(tet_bitwise_trace.REQUIRED_ACTIVITY, {"quiet": ("object_active_pairs", "any")}),
            mock.patch.object(tet_bitwise_trace, "step_record", lambda solver, state: {"state": "s", "stats": {}}),
        ):
            report = tet_bitwise_trace.trace(["quiet"], 3, ["cpu"])
            entry = report["scenes"]["quiet/cpu/fp64"]
            self.assertEqual(entry["status"], "INACTIVE")
            self.assertEqual(entry["activity"]["object_active_pairs"], {"steps_active": 0, "steps": 3, "max": 0})
            self.assertIn("does not test that contact", entry["error"])
            self.assertEqual(tet_bitwise_trace.compare(report, report)["quiet/cpu/fp64"]["verdict"], "INACTIVE")
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                output = Path(directory) / "trace.json"
                code = tet_bitwise_trace.main(
                    ["trace", "--scenes", "quiet", "--steps", "3", "--devices", "cpu", "--output", str(output)]
                )
                self.assertEqual(code, 1)

    def _scripted(self, loaded_steps, raise_at=None, rule="any", steps=3):
        """Trace a mock window whose step ``i`` publishes a loaded pair when ``i`` is in ``loaded_steps``; step
        ``raise_at`` raises before publishing (the previous loaded Stats stay in place)."""
        from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

        def scripted(device, precision, graph):
            solver = SimpleNamespace(_step_generation=0, last_stats=None)
            solver.last_stats = SolverMonolithic.Stats(SolverMonolithic.Status.SUCCESS, variational={})
            clock = {"step": 0}

            def advance():
                clock["step"] += 1
                if clock["step"] == raise_at:
                    raise RuntimeError("advance failed")
                solver._step_generation += 1
                solver.last_stats = SolverMonolithic.Stats(
                    SolverMonolithic.Status.SUCCESS, variational={"loaded": clock["step"] in loaded_steps}
                )

            def probe(stats):
                return {"object_active_pairs": int(stats.variational["loaded"]), "self_active_pairs": 0}

            state = SimpleNamespace(particle_qd=wp.zeros(0, dtype=wp.vec3, device="cpu"))
            return solver, state, advance, probe

        with (
            mock.patch.dict(tet_bitwise_trace.SCENES, {"scripted": (scripted, "default")}),
            mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, {"scripted": ()}),
            mock.patch.dict(tet_bitwise_trace.SCENE_MODULES, {"scripted": ()}),
            mock.patch.dict(tet_bitwise_trace.REQUIRED_ACTIVITY, {"scripted": ("object_active_pairs", rule)}),
            mock.patch.object(tet_bitwise_trace, "step_record", lambda solver, state: {"state": "s", "stats": {}}),
        ):
            return tet_bitwise_trace.trace(["scripted"], steps, ["cpu"])["scenes"]["scripted/cpu/fp64"]

    def test_activity_counts_only_published_steps(self):
        """A step whose advance() raises (stale loaded Stats, generation unchanged) is not counted as active."""
        entry = self._scripted({1, 2}, raise_at=2, steps=2)
        self.assertEqual(entry["activity"]["object_active_pairs"], {"steps_active": 1, "steps": 2, "max": 1})
        self.assertEqual(entry["records"][1]["error"], "RuntimeError: advance failed")
        self.assertEqual(entry["status"], "TRACED")

    def test_activity_rules(self):
        """ "every" needs the activity on every traced step; "any" on at least one."""
        self.assertEqual(self._scripted({1, 3}, rule="any")["status"], "TRACED")
        partial = self._scripted({1, 3}, rule="every")
        self.assertEqual(partial["status"], "INACTIVE")
        self.assertIn("on 2 of 3 steps", partial["error"])
        self.assertEqual(self._scripted({1, 2, 3}, rule="every")["status"], "TRACED")
        self.assertEqual(self._scripted({1, 2, 3}, raise_at=2, rule="every")["status"], "INACTIVE")
        self.assertEqual(tet_bitwise_trace.REQUIRED_ACTIVITY["floating-fist-self"], ("self_active_pairs", "every"))
        self.assertEqual(tet_bitwise_trace.REQUIRED_ACTIVITY["floating-grasp-box"], ("object_active_pairs", "any"))

    def test_fixed_window_protocol_must_be_traced(self):
        """The fixture's frozen precision and graph setting must be among the traced configurations."""
        for name, (fixed, *_) in tet_bitwise_trace.FLOATING_WINDOWS.items():
            frozen = json.loads((FIXTURES / fixed).read_text())
            self.assertIn(
                (frozen["precision"], frozen["use_cuda_graph"]),
                {(p, g) for _, p, g in tet_bitwise_trace.CONFIGS["floating-windows"]},
            )
            with mock.patch.dict(tet_bitwise_trace.CONFIGS, {"floating-windows": (("cuda:0", "fp64", True),)}):
                with self.assertRaisesRegex(ValueError, "not among the traced configurations"):
                    tet_bitwise_trace.SCENES[name][0]("cuda:0", "fp64", True)

    def test_window_start_is_compared_separately(self):
        """A replayed window start that differs makes the configuration DIFFERENT and is reported on its own."""
        record = {"state": "s", "forces": "f", "stats": {}, "error": None}
        start = {"steps": 1100, "state": "a", "protocol": "frozen"}

        def report(window_start):
            entry = {"status": "TRACED", "records": [record]}
            if window_start is not None:
                entry["window_start"] = window_start
            return {"scenes": {"w/cuda:0/fp32": entry}}

        same = tet_bitwise_trace.compare(report(start), report(dict(start)))["w/cuda:0/fp32"]
        self.assertEqual((same["verdict"], same["window_start"]), ("IDENTICAL", "IDENTICAL"))
        for other in (dict(start, state="b"), dict(start, steps=1099), None):
            result = tet_bitwise_trace.compare(report(start), report(other))["w/cuda:0/fp32"]
            self.assertEqual((result["verdict"], result["window_start"]), ("DIFFERENT", "DIFFERENT"))
            self.assertEqual(result["reason"], "the replayed window start differs")
        plain = tet_bitwise_trace.compare(report(None), report(None))["w/cuda:0/fp32"]
        self.assertNotIn("window_start", plain)

    def test_scene_modules_are_recorded_and_compared(self):
        """identity() hashes the builder modules of the built scenes; compare fails on an unacknowledged change."""
        modules = tet_bitwise_trace.identity(None, ["single-cube-r2"], ["cpu"])["scene_modules"]
        self.assertEqual(set(modules), {"run_tet_contact", "cloth_contact_run", "tet_contact_scenes"})
        path = Path(modules["tet_contact_scenes"]["path"])
        self.assertEqual(modules["tet_contact_scenes"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        # Quick windows are not built on CPU: only the tool helpers are hashed.
        self.assertEqual(
            set(tet_bitwise_trace.scene_modules(["quick-franka-grasp"], ["cpu"])), set(tet_bitwise_trace.TOOL_MODULES)
        )
        self.assertIn("quick_scenes", tet_bitwise_trace.scene_modules(["quick-franka-grasp"], ["cuda:0"]))
        identity = {
            "checkout": "x",
            "checkout_head": "0",
            "newton_file": "x",
            "tool_sha256": TOOL_SHA,
            "checkout_newton_status": "",
            "input_sha256": {},
            "assets": {"manifest_sha256": "m"},
            "scene_modules": {"m1": {"path": "a/m1.py", "sha256": "1"}},
        }
        scenes = {
            "key/cpu/fp64": {"status": "TRACED", "records": [{"state": "s", "forces": "f", "stats": {}, "error": None}]}
        }
        a = {"identity": identity, "scenes": scenes, "identity_drift": {}}
        b = {
            "identity": dict(identity, scene_modules={"m1": {"path": "b/m1.py", "sha256": "1"}}),
            "scenes": scenes,
            "identity_drift": {},
        }
        c = {
            "identity": dict(identity, scene_modules={"m1": {"path": "a/m1.py", "sha256": "2"}}),
            "scenes": scenes,
            "identity_drift": {},
        }
        self.assertEqual(tet_bitwise_trace.modules_differ(a, b), [])  # paths may differ, bytes must not
        self.assertEqual(tet_bitwise_trace.modules_differ(a, c), ["m1"])
        self.assertEqual(tet_bitwise_trace.modules_differ(a, {"identity": dict(identity, scene_modules={})}), ["m1"])
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            paths = [Path(directory) / "a.json", Path(directory) / "c.json"]
            for path, report in zip(paths, (a, c), strict=True):
                path.write_text(json.dumps(report))
            self.assertEqual(tet_bitwise_trace.main(["compare", *map(str, paths)]), 1)
            output = Path(directory) / "out.json"
            code = tet_bitwise_trace.main(
                ["compare", *map(str, paths), "--allow-module-diff", "m1", "--output", str(output)]
            )
            self.assertEqual(code, 0)
            written = json.loads(output.read_text())
            self.assertEqual((written["modules_differ"], written["modules_allowed_to_differ"]), (["m1"], ["m1"]))

    @staticmethod
    def _report(status="", drift=None, *, tool=None):
        identity = {
            "checkout": "x",
            "checkout_head": "0",
            "newton_file": "x",
            "tool_sha256": TOOL_SHA,
            "input_sha256": {},
            "assets": {"manifest_sha256": "m"},
            "scene_modules": {},
        }
        if status is not None:
            identity["checkout_newton_status"] = status
        scenes = {
            "key/cpu/fp64": {"status": "TRACED", "records": [{"state": "s", "forces": "f", "stats": {}, "error": None}]}
        }
        if tool is not None:
            identity["tool_sha256"] = tool
        report = {"identity": identity, "scenes": scenes}
        if drift != "missing":
            report["identity_drift"] = {} if drift is None else drift
        return report

    def _compare(self, a, b):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            paths = [Path(directory) / "a.json", Path(directory) / "b.json"]
            for path, report in zip(paths, (a, b), strict=True):
                path.write_text(json.dumps(report))
            output = Path(directory) / "out.json"
            code = tet_bitwise_trace.main(["compare", *map(str, paths), "--output", str(output)])
            return code, json.loads(output.read_text())

    def test_compare_requires_clean_newton_trees(self):
        """A dirty or unknown newton/ status, a drift, a missing drift record or another tool's report fails the
        comparison; passed is recorded."""
        code, result = self._compare(self._report(), self._report())
        self.assertEqual((code, result["passed"], result["unacknowledged_module_diffs"]), (0, True, []))
        for a, b in (
            (self._report(" M newton/_src/x.py"), self._report()),
            (self._report(), self._report(" M newton/_src/x.py")),
            (self._report(None), self._report()),
        ):
            code, result = self._compare(a, b)
            self.assertEqual(code, 1)
            self.assertFalse(result["passed"])
            self.assertFalse(all(result["newton_clean"].values()))
        code, result = self._compare(self._report(drift={"tool_sha256": ["0", "1"]}), self._report())
        self.assertEqual((code, result["passed"]), (1, False))
        # Reports without the end-of-trace check (an older tool) or from another tool version never pass.
        code, result = self._compare(self._report(drift="missing"), self._report(drift="missing"))
        self.assertEqual((code, result["passed"], result["identity_drift"]), (1, False, {"a": None, "b": None}))
        code, result = self._compare(self._report(tool="0"), self._report(tool="0"))
        self.assertTrue(result["tool_sha256_equal"])
        self.assertEqual(
            (code, result["passed"], result["tool_sha256_matches_compare"]), (1, False, {"a": False, "b": False})
        )

    def test_trace_fails_when_identity_changes(self):
        """trace recomputes the checkout HEAD and newton/ status, the tool and its HEAD, the inputs, the
        scene-builder modules and the retained assets at the end and fails on any change; an unchanged trace
        passes."""
        from scripts.monolithic_reference import retained_assets  # noqa: PLC0415

        def quiet(device, precision, graph):
            from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

            solver = SimpleNamespace(last_stats=SolverMonolithic.Stats(SolverMonolithic.Status.SUCCESS, variational={}))
            state = SimpleNamespace(particle_qd=wp.zeros(0, dtype=wp.vec3, device="cpu"))
            return solver, state, changes.pop(0) if changes else (lambda: None)

        git = tet_bitwise_trace._git
        with tempfile.TemporaryDirectory() as directory:
            tool, data = Path(directory) / "tool.py", Path(directory) / "input.json"
            # A patched retained-asset root: its tracked manifest is rewritten during one trace.
            asset_root = Path(directory) / "asset"
            (asset_root / "data").mkdir(parents=True)
            manifest = asset_root / "files.sha256"
            git_state = {"status": "", "head": "a" * 40}

            def fake_git(root, *command):
                if command[:1] == ("status",):
                    return git_state["status"]
                if command == ("rev-parse", "HEAD"):
                    return git_state["head"]
                return git(root, *command)

            modules = {}
            cases = {
                None: (lambda: None, set()),
                "checkout_newton_status": (lambda: git_state.update(status=" M newton/_src/x.py"), None),
                # A commit in the traced worktree while tracing: the tree is clean before and after, HEAD moves.
                "checkout_head": (lambda: git_state.update(head="b" * 40), {"checkout_head", "tool_head"}),
                "tool_sha256": (lambda: tool.write_text("edited"), None),
                "input_sha256": (lambda: data.write_text("rewritten"), None),
                "scene_modules": (lambda: modules.update(value={"m": {"path": "m.py", "sha256": "2"}}), None),
                "assets": (lambda: manifest.write_text("0" * 64 + "  data/replaced.npz\n"), None),
            }
            for field, (change, expected) in cases.items():
                with self.subTest(field=field):
                    git_state.update(status="", head="a" * 40)
                    modules["value"] = {"m": {"path": "m.py", "sha256": "1"}}
                    tool.write_text("tool")
                    data.write_text("input")
                    manifest.write_text("1" * 64 + "  data/asset.npz\n")
                    changes = [change]
                    output = Path(directory) / f"{field}.json"
                    # An absolute input name resolves to itself under any root.
                    with (
                        mock.patch.dict(tet_bitwise_trace.SCENES, {"quiet": (quiet, "default")}),
                        mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, {"quiet": ((str(data), "checkout"),)}),
                        mock.patch.dict(tet_bitwise_trace.SCENE_MODULES, {"quiet": ()}),
                        mock.patch.object(tet_bitwise_trace, "_git", fake_git),
                        mock.patch.object(tet_bitwise_trace, "TOOL", tool),
                        mock.patch.object(tet_bitwise_trace, "scene_modules", lambda *_: dict(modules["value"])),
                        mock.patch.object(tet_bitwise_trace, "step_record", lambda s, x: {"state": "s", "stats": {}}),
                        mock.patch.object(retained_assets, "ASSET_ROOT", asset_root),
                        contextlib.redirect_stdout(io.StringIO()),
                        contextlib.redirect_stderr(io.StringIO()) as stderr,
                    ):
                        code = tet_bitwise_trace.main(
                            ["trace", "--scenes", "quiet", "--steps", "1", "--devices", "cpu", "--output", str(output)]
                        )
                    report = json.loads(output.read_text())
                    self.assertEqual(report["identity"]["assets"]["asset_root"], str(asset_root))
                    drift = report["identity_drift"]
                    self.assertEqual(set(drift), {field} if expected is None else expected)
                    if field is None:
                        self.assertEqual(code, 0, stderr.getvalue())
                    else:
                        self.assertEqual(code, 1)
                        self.assertIn("identity changed during the trace", stderr.getvalue())

    def test_trace_reports_an_identity_it_cannot_recompute(self):
        """An identity that can no longer be computed at the end of a trace (a builder module deleted before it
        was ever imported, a scene that lost its module list) is reported as a drift of ``identity``: the report
        is written and the trace exits non-zero instead of raising."""

        def quiet(device, precision, graph):
            from newton.solvers.experimental.monolithic import SolverMonolithic  # noqa: PLC0415

            solver = SimpleNamespace(last_stats=SolverMonolithic.Stats(SolverMonolithic.Status.SUCCESS, variational={}))
            state = SimpleNamespace(particle_qd=wp.zeros(0, dtype=wp.vec3, device="cpu"))
            return solver, state, changes.pop(0) if changes else (lambda: None)

        name = f"_trace_probe_{uuid.uuid4().hex[:12]}"
        with tempfile.TemporaryDirectory() as directory:
            # A namespace portion of scripts.monolithic_reference that holds one not-yet-imported module.
            portion = Path(directory) / "scripts" / "monolithic_reference"
            portion.mkdir(parents=True)
            module = portion / f"{name}.py"
            data = Path(directory) / "input.json"
            data.write_text("input")

            def delete_module():
                module.unlink()
                importlib.invalidate_caches()

            def drop_module_list():
                del tet_bitwise_trace.SCENE_MODULES["quiet"]

            cases = {"ModuleNotFoundError": delete_module, "KeyError": drop_module_list}
            for error, change in cases.items():
                with self.subTest(error=error):
                    module.write_text("VALUE = 1\n")
                    importlib.invalidate_caches()
                    changes = [change]
                    output = Path(directory) / f"{error}.json"
                    with (
                        mock.patch.object(sys, "path", [*sys.path, directory]),
                        mock.patch.dict(tet_bitwise_trace.SCENES, {"quiet": (quiet, "default")}),
                        mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, {"quiet": ((str(data), "checkout"),)}),
                        mock.patch.dict(tet_bitwise_trace.SCENE_MODULES, {"quiet": (name,)}),
                        mock.patch.object(tet_bitwise_trace, "step_record", lambda s, x: {"state": "s", "stats": {}}),
                        contextlib.redirect_stdout(io.StringIO()),
                        contextlib.redirect_stderr(io.StringIO()) as stderr,
                    ):
                        code = tet_bitwise_trace.main(
                            ["trace", "--scenes", "quiet", "--steps", "1", "--devices", "cpu", "--output", str(output)]
                        )
                    self.assertNotIn(f"scripts.monolithic_reference.{name}", sys.modules)
                    report = json.loads(output.read_text())
                    # The start identity hashed the module; the end could not.
                    self.assertEqual(report["identity"]["scene_modules"][name]["path"], str(module.resolve()))
                    self.assertEqual(set(report["identity_drift"]), {"identity"})
                    self.assertTrue(report["identity_drift"]["identity"][1].startswith(f"{error}: "))
                    self.assertEqual(code, 1)
                    self.assertIn("identity changed during the trace", stderr.getvalue())

    def test_floating_windows_are_active_on_cuda(self):
        """CUDA only: both fixed-state windows replay to their start and show their required activity, in every
        requested precision (FP32 graph is the frozen P9d protocol, FP64 graph an extension)."""
        from scripts.monolithic_reference import floating_hand_scenes  # noqa: PLC0415

        if not wp.get_cuda_device_count():
            self.skipTest("fixed-state floating windows need CUDA")
        if not floating_hand_scenes.ALLEGRO.is_dir():
            self.skipTest(f"retained Allegro asset missing at {floating_hand_scenes.ALLEGRO}")
        report = tet_bitwise_trace.trace(list(tet_bitwise_trace.FLOATING_WINDOWS), 5, ["cuda:0"])
        for name, (fixed, required, rule) in tet_bitwise_trace.FLOATING_WINDOWS.items():
            frozen = json.loads((FIXTURES / fixed).read_text())
            for _, precision, _ in tet_bitwise_trace.CONFIGS["floating-windows"]:
                with self.subTest(name=name, precision=precision):
                    entry = report["scenes"][f"{name}/cuda:0/{precision}"]
                    self.assertEqual(entry["status"], "TRACED", entry.get("error"))
                    active = entry["activity"][required]["steps_active"]
                    if rule == "every":
                        self.assertEqual(active, 5)
                    else:
                        self.assertGreater(active, 0)
                    self.assertEqual(entry["window_start"]["steps"], frozen["window_steps"][0])
                    expected = "frozen" if precision == frozen["precision"] else "extension"
                    self.assertEqual(entry["window_start"]["protocol"], expected)

    def test_floating_hand_factory_steps_on_cpu(self):
        """The P9d floating-base window builds a floating tree and publishes one CPU FP64 step."""
        from scripts.monolithic_reference import floating_hand_scenes  # noqa: PLC0415

        if not floating_hand_scenes.ALLEGRO.is_dir():
            self.skipTest(f"retained Allegro asset missing at {floating_hand_scenes.ALLEGRO}")
        factory, kind = tet_bitwise_trace.SCENES["floating-hand-e1a"]
        self.assertEqual(kind, "default")
        solver, _state, advance, probe = factory("cpu", "fp64", False)
        self.assertGreater(solver._floating.count, 0)
        advance()
        stats = solver.last_stats
        self.assertFalse(stats.rolled_back)
        self.assertIn(stats.variational["publication_status"], ("CONVERGED", "STOPPED_ACCEPTED"))
        self.assertIn("floating_com", solver._states.schema)
        # The approach step has no hand-object or self contact (E1a has no self-collision block).
        self.assertEqual(probe(stats), {"object_active_pairs": 0, "self_active_pairs": 0})

    def test_perturbation_must_fire(self):
        """A misspelled key or a step beyond --steps raises; a target that fails to build is reported and fails."""

        def broken(device, precision, graph):
            raise RuntimeError("scene construction failed")

        with self.assertRaisesRegex(ValueError, "names no traced configuration"):
            tet_bitwise_trace.trace(["single-cube-r2"], 2, ["cpu"], perturb=("single-cube-r2/cpu/fp16", 1, "force"))
        with self.assertRaisesRegex(ValueError, "names no traced configuration"):
            tet_bitwise_trace.trace(["single-cube-r2"], 2, ["cpu"], perturb=("single-cube-r2/cpu/fp64", 3, "force"))
        with self.assertRaisesRegex(ValueError, "names no traced configuration"):
            tet_bitwise_trace.trace(["single-cube-r2"], 2, ["cpu"], perturb=("single-cube-r2/cuda:0/fp64", 1, "force"))
        with (
            mock.patch.dict(tet_bitwise_trace.SCENES, {"broken": (broken, "default")}),
            mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, {"broken": ()}),
            mock.patch.dict(tet_bitwise_trace.SCENE_MODULES, {"broken": ()}),
        ):
            report = tet_bitwise_trace.trace(["broken"], 1, ["cpu"], perturb=("broken/cpu/fp64", 1, "force"))
            self.assertFalse(report["perturb"]["applied"])
            self.assertIn("scene construction failed", report["perturb"]["error"])
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                output = Path(directory) / "trace.json"
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    code = tet_bitwise_trace.main(
                        [
                            "trace",
                            "--scenes",
                            "broken",
                            "--steps",
                            "1",
                            "--devices",
                            "cpu",
                            "--perturb",
                            "broken/cpu/fp64:1",
                            "--perturb-field",
                            "force",
                            "--output",
                            str(output),
                        ]
                    )
                self.assertEqual(code, 1)
                self.assertIn("scene construction failed", stderr.getvalue())
                written = json.loads(output.read_text())  # the report is still written
                self.assertFalse(written["perturb"]["applied"])
                self.assertIn("scene construction failed", written["perturb"]["error"])
                self.assertEqual(written["scenes"]["broken/cpu/fp64"]["status"], "ERROR")

    def test_failed_requested_configuration_is_an_error(self):
        """A requested configuration whose construction raises is ERROR, and compare exits non-zero."""

        def broken(device, precision, graph):
            raise RuntimeError("scene construction failed")

        with (
            mock.patch.dict(tet_bitwise_trace.SCENES, {"broken": (broken, "default")}),
            mock.patch.dict(tet_bitwise_trace.SCENE_INPUTS, {"broken": ()}),
            mock.patch.dict(tet_bitwise_trace.SCENE_MODULES, {"broken": ()}),
        ):
            report = tet_bitwise_trace.trace(["broken"], 1, ["cpu"])
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                output = Path(directory) / "trace.json"
                code = tet_bitwise_trace.main(
                    ["trace", "--scenes", "broken", "--steps", "1", "--devices", "cpu", "--output", str(output)]
                )
                self.assertEqual(code, 1)  # the trace command itself fails on an ERROR entry
                self.assertEqual(json.loads(output.read_text())["scenes"]["broken/cpu/fp32"]["status"], "ERROR")
        self.assertEqual(report["scenes"]["broken/cpu/fp64"]["status"], "ERROR")
        self.assertIn("scene construction failed", report["scenes"]["broken/cpu/fp64"]["error"])
        self.assertEqual(report["scenes"]["broken/cuda:0/fp64"]["status"], "NOT_RUN")
        result = tet_bitwise_trace.compare(report, report)
        self.assertEqual(result["broken/cpu/fp64"]["verdict"], "ERROR")
        identity = {
            "checkout": "x",
            "checkout_head": "0",
            "newton_file": "x",
            "tool_sha256": TOOL_SHA,
            "checkout_newton_status": "",
            "input_sha256": {},
            "assets": {"manifest_sha256": "m"},
        }
        good = {
            "key/cpu/fp64": {"status": "TRACED", "records": [{"state": "s", "forces": "f", "stats": {}, "error": None}]}
        }
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for name, scenes in (("good", good), ("broken", {**good, **report["scenes"]})):
                paths[name] = Path(directory) / f"{name}.json"
                paths[name].write_text(json.dumps({"identity": identity, "scenes": scenes, "identity_drift": {}}))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(tet_bitwise_trace.main(["compare", str(paths["good"]), str(paths["good"])]), 0)
                self.assertEqual(tet_bitwise_trace.main(["compare", str(paths["broken"]), str(paths["broken"])]), 1)
                # A configuration traced on one side only is MISSING and fails as well.
                self.assertEqual(tet_bitwise_trace.main(["compare", str(paths["good"]), str(paths["broken"])]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
