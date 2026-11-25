# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tet-tet contact geometry (P9e PR2): sample-to-surface signed distance, sign methods, local response and the
initial intersection check, against the independent FP64 reference ``tet_contact_oracle``.

Plan items (dev/monolithic/P9e/plan.md, PR2): 1 region continuity and gradient, 2 signs at features and deep
penetration, 3 planar press load, 4 bounded load under translation, 5 action and reaction, 6 candidate order, 7
FP32 against the FP64 reference, 8 initial intersections. Every sign method is tested; the choice between them
(K9) is the user's.
"""

import itertools
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import tet_contact_geometry as geometry
from newton._src.solvers.monolithic.actors import ActorTable
from newton._src.solvers.monolithic.tet_contact_geometry import (
    P1Q3,
    REGION_DEGENERATE,
    REGION_FACE,
    REGION_VERTEX0,
    SIGN_METHODS,
    STATUS_NO_CANDIDATE,
    STATUS_NONFINITE,
    STATUS_VALID,
    SUPPORT_COMPONENTS,
    Surface,
    TetIntersectionError,
    build_tables,
    device_surface,
    find_initial_intersections,
    initial_intersections,
    nearest_triangle,
    sample_position,
    support_component,
    tables_from_model,
    tet_pair_response,
    tet_signed_distance,
    triangle_closest_point,
)
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import tet_contact_oracle as oracle

FIXTURES = Path(__file__).resolve().parents[2] / "scripts/monolithic_reference/fixtures"
EPS = 5.0e-4  # contact thickness [m]
K = 1.0e6  # face stiffness [Pa/m]
TAU = 0.1  # hybrid ambiguity threshold
DTYPES = {"fp64": (wp.float64, wp.vec3d, np.float64), "fp32": (wp.float32, wp.vec3f, np.float32)}
# Unit roundoff of each precision.
UNIT = {"fp64": 2.0**-53, "fp32": 2.0**-24}


@wp.kernel
def _evaluate(
    x0: wp.array[Any],
    u: wp.array[Any],
    surface: Surface,
    sample_vertices: wp.array[wp.vec3i],
    beta: wp.array[Any],
    target: wp.array[int],
    candidates: wp.array[int],
    start: wp.array[int],
    end: wp.array[int],
    method: int,
    tau: Any,
    weight: wp.array[Any],
    eps: Any,
    stiffness: Any,
    smoothing: Any,
    status: wp.array[int],
    distance: wp.array[Any],
    triangle: wp.array[int],
    gamma: wp.array[Any],
    region: wp.array[int],
    normal: wp.array[Any],
    ambiguous: wp.array[int],
    energy: wp.array[Any],
    load: wp.array[Any],
    coefficient: wp.array[Any],
    support: wp.array2d[Any],
):
    i = wp.tid()
    p = sample_position(x0, u, sample_vertices[i], beta[i])
    s, d, t, g, r, n, a = tet_signed_distance(
        method, tau, p, x0, u, sample_vertices[i][0], surface, target[i], candidates, start[i], end[i]
    )
    status[i] = s
    distance[i] = d
    triangle[i] = t
    gamma[i] = g
    region[i] = r
    normal[i] = n
    ambiguous[i] = a
    if s == 0:
        rs, e, f, c = tet_pair_response(d, weight[i], eps, stiffness, smoothing)
        status[i] = rs
        energy[i] = e
        load[i] = f
        coefficient[i] = c
        for k in range(18):
            support[i, k] = support_component(beta[i], g, n, k)


@wp.kernel
def _distance_squared(
    x0: wp.array[Any],
    u: wp.array[Any],
    surface: Surface,
    sample_vertices: wp.array[wp.vec3i],
    beta: wp.array[Any],
    candidates: wp.array[int],
    out: wp.array[Any],
):
    """Squared distance of sample 0 to each candidate alone (one candidate per thread)."""
    j = wp.tid()
    p = sample_position(x0, u, sample_vertices[0], beta[0])
    _t, d2, _c, _b, _r, _f = nearest_triangle(p, x0, u, sample_vertices[0][0], surface, candidates, j, j + 1)
    out[j] = d2


@wp.kernel
def _closest(
    p: wp.array[Any],
    a: wp.array[Any],
    b: wp.array[Any],
    c: wp.array[Any],
    out: wp.array[Any],
    bary: wp.array[Any],
    region: wp.array[int],
):
    i = wp.tid()
    q, w, r = triangle_closest_point(p[i], a[i], b[i], c[i])
    out[i] = q
    bary[i] = w
    region[i] = r


@wp.kernel
def _response(
    d: wp.array[Any],
    weight: Any,
    eps: Any,
    stiffness: Any,
    smoothing: Any,
    status: wp.array[int],
    energy: wp.array[Any],
    load: wp.array[Any],
    coefficient: wp.array[Any],
):
    i = wp.tid()
    s, e, f, c = tet_pair_response(d[i], weight, eps, stiffness, smoothing)
    status[i] = s
    energy[i] = e
    load[i] = f
    coefficient[i] = c


# ---- meshes ---------------------------------------------------------------------------------------------------


def grid_body(shape, spacing, origin=(0.0, 0.0, 0.0), cells=None):
    """Kuhn (6-tet) split of the cells of a grid; ``cells`` selects a subset of (i, j, k). Returns (vertices, tets)."""
    shape = tuple(int(v) for v in shape)
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (3,))
    cells = sorted(itertools.product(*(range(n) for n in shape))) if cells is None else sorted(cells)
    nodes = {}

    def node(i, j, k):
        return nodes.setdefault((i, j, k), len(nodes))

    tets = []
    for i, j, k in cells:
        for order in itertools.permutations(range(3)):
            corner = [i, j, k]
            path = [node(*corner)]
            for axis in order:
                corner[axis] += 1
                path.append(node(*corner))
            tets.append(path)
    vertices = np.zeros((len(nodes), 3))
    for (i, j, k), index in nodes.items():
        vertices[index] = np.asarray(origin) + spacing * (i, j, k)
    tets = np.asarray(tets, dtype=np.int64)
    # Positive rest volume (ModelBuilder.add_soft_mesh rejects inverted elements).
    flip = oracle.orient(*(vertices[tets[:, i]] for i in range(4))) < 0
    tets[flip, 0], tets[flip, 1] = tets[flip, 1], tets[flip, 0].copy()
    return vertices, tets


def fixture_body(name, offset=(0.0, 0.0, 0.0), rotation=None):
    with np.load(FIXTURES / name, allow_pickle=False) as data:
        vertices = data["vertices"].astype(float)
        tets = data["tet_indices"].reshape(-1, 4).astype(np.int64)
    if rotation is not None:
        vertices = vertices @ np.asarray(rotation).T
    return vertices + np.asarray(offset), tets


def rotation(axis, degrees):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


class Scene:
    """Several bodies in one particle array: tables (solver), oracle bodies and the Model-free tet arrays."""

    def __init__(self, *bodies):
        positions, tets, owner = [], [], []
        base = 0
        for k, (vertices, body_tets) in enumerate(bodies):
            positions.append(vertices)
            tets.append(body_tets + base)
            owner.append(np.full(len(body_tets), k))
            base += len(vertices)
        self.positions = np.concatenate(positions)
        self.tets = np.concatenate(tets)
        self.element_tet = np.concatenate(owner)
        self.tables = build_tables(self.positions, self.tets, self.element_tet)
        self.bodies = [oracle.Body(self.positions, self.tets[self.element_tet == k]) for k in range(len(bodies))]

    def triangle_key(self, index):
        return tuple(sorted(int(v) for v in self.tables.triangles[index]))


def evaluate(
    device,
    precision,
    scene,
    queries,
    target,
    method,
    *,
    positions=None,
    increments=None,
    candidates=None,
    tau=TAU,
    weight=1.0e-6,
    eps=EPS,
    stiffness=K,
    smoothing=0.0,
    sample_size=2.0e-3,
    samples=None,
):
    """Evaluate sample points against body ``target`` on the device.

    ``queries`` (Q, 3) become the P1Q3 point (2/3, 1/6, 1/6) of a small sample triangle appended to the particles
    (``samples`` instead gives (particle triangles, barycentrics) of existing particles). ``candidates`` is one
    triangle list per query (default: every triangle of the target). Returns host arrays and the FP64 sample
    points rebuilt from the (rounded) inputs.
    """
    scalar, vector, numpy_type = DTYPES[precision]
    x = scene.positions if positions is None else np.asarray(positions, dtype=float)
    if samples is None:
        queries = np.atleast_2d(np.asarray(queries, dtype=float))
        e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        v0 = queries - sample_size / 6 * (e1 + e2)
        extra = np.stack([v0, v0 + sample_size * e1, v0 + sample_size * e2], axis=1).reshape(-1, 3)
        base = len(x)
        x = np.concatenate([x, extra])
        triangles = base + np.arange(3 * len(queries)).reshape(-1, 3)
        beta = np.tile(P1Q3[0], (len(queries), 1))
    else:
        triangles, beta = (np.asarray(v) for v in samples)
    count = len(triangles)
    du = (
        np.zeros_like(x)
        if increments is None
        else np.concatenate([increments, np.zeros((len(x) - len(increments), 3))])
    )
    rounded = x.astype(numpy_type).astype(float), du.astype(numpy_type).astype(float)
    beta_rounded = beta.astype(numpy_type).astype(float)
    with wp.ScopedDevice(device):
        x0 = wp.array(x.astype(numpy_type), dtype=vector)
        u = wp.array(du.astype(numpy_type), dtype=vector)
        surface = device_surface(scene.tables, device)
        start_t, end_t = (int(v) for v in scene.tables.tet_triangle_start[target : target + 2])
        lists = [
            np.arange(start_t, end_t) if candidates is None else np.asarray(c) for c in (candidates or [None] * count)
        ]
        offsets = np.r_[0, np.cumsum([len(c) for c in lists])].astype(np.int32)
        flat = np.concatenate(lists).astype(np.int32) if offsets[-1] else np.zeros(1, dtype=np.int32)
        out = {
            "status": wp.zeros(count, dtype=int),
            "d": wp.zeros(count, dtype=scalar),
            "triangle": wp.zeros(count, dtype=int),
            "gamma": wp.zeros(count, dtype=vector),
            "region": wp.zeros(count, dtype=int),
            "n": wp.zeros(count, dtype=vector),
            "ambiguous": wp.zeros(count, dtype=int),
            "energy": wp.zeros(count, dtype=scalar),
            "load": wp.zeros(count, dtype=scalar),
            "coefficient": wp.zeros(count, dtype=scalar),
            "support": wp.zeros((count, SUPPORT_COMPONENTS), dtype=scalar),
        }
        wp.launch(
            _evaluate,
            dim=count,
            inputs=[
                x0,
                u,
                surface,
                wp.array(np.asarray(triangles, dtype=np.int32), dtype=wp.vec3i),
                wp.array(beta.astype(numpy_type), dtype=vector),
                wp.array(np.full(count, target, dtype=np.int32), dtype=int),
                wp.array(flat, dtype=int),
                wp.array(offsets[:-1], dtype=int),
                wp.array(offsets[1:], dtype=int),
                SIGN_METHODS[method],
                scalar(tau),
                wp.array(np.broadcast_to(np.asarray(weight, dtype=float), (count,)).astype(numpy_type), dtype=scalar),
                scalar(eps),
                scalar(stiffness),
                scalar(smoothing),
                *out.values(),
            ],
        )
        result = {key: value.numpy() for key, value in out.items()}
    current = rounded[0] + rounded[1]
    result["points"] = np.einsum("si,sij->sj", beta_rounded, current[np.asarray(triangles)])
    result["positions"] = current
    result["triangles"] = np.asarray(triangles)
    result["beta"] = beta_rounded
    return result


def p1q3_weights(tables):
    """The PR2 sample weights of the geometry tests, 0.5 rest_area / 3 per P1Q3 sample (the solver's rule, with
    vertex samples, is ``tet_contact.sample_weights``; the host tables carry no weight)."""
    return np.repeat(0.5 * tables.rest_area / 3.0, 3)


def truth(scene, positions, points, target):
    """FP64 winding-number signed distance (the reference sign) of points to body ``target``."""
    return oracle.signed_distance(points, positions, scene.bodies[target], "winding_number")


def cube_scene():
    """A 10 mm cube (2 x 2 x 2 cells): convex 90 degree edges and corners, flat internal edges."""
    return Scene(grid_body((2, 2, 2), 5.0e-3))


def l_scene():
    """An L-shaped prism (cells (0,0), (1,0), (0,1), 5 mm, two layers): a concave edge along z at (5, 5) mm."""
    return Scene(grid_body((2, 2, 2), 5.0e-3, cells=[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)]))


# ---- 1. region continuity and gradient ------------------------------------------------------------------------


def _paths():
    """(name, scene, points) paths that cross face, edge and vertex regions at 0.3 mm, outside and inside."""
    cube, l_prism = cube_scene(), l_scene()
    angles = np.radians(np.linspace(-60.0, 150.0, 1401))
    paths = []
    for r in (3.0e-4, -3.0e-4):
        # Around the convex edge x = 10 mm, z = 10 mm at y = 3 mm: face z -> edge -> face x (outside), the
        # bisector switch of the two faces (inside).
        arc = np.stack(
            [1.0e-2 + abs(r) * np.sin(angles), np.full_like(angles, 3.0e-3), 1.0e-2 + abs(r) * np.cos(angles)], 1
        )
        if r < 0:
            # 1 mm deep, across the bisector plane x = z.
            line = np.linspace(-0.9e-3, 0.9e-3, 1401)
            arc = np.stack([9.0e-3 + line, np.full_like(line, 3.0e-3), 9.0e-3 - line], 1)
        paths.append((f"convex_edge_{'out' if r > 0 else 'in'}", cube, arc))
        # A straight line past the corner (10, 10, 10) mm at offset r: face -> edge -> vertex -> edge -> face.
        t = np.linspace(-2.0e-3, 2.0e-3, 1601)
        corner = np.stack([1.0e-2 + t, 1.0e-2 + r * np.ones_like(t), 1.0e-2 + r * np.ones_like(t)], 1)
        paths.append((f"corner_{'out' if r > 0 else 'in'}", cube, corner))
        # Across the concave edge x = y = 5 mm at z = 3 mm: bisector switch outside, inside the edge region.
        line = np.linspace(-1.5e-3, 1.5e-3, 1501)
        concave = np.stack([5.0e-3 + r + line, 5.0e-3 + r - line, np.full_like(line, 3.0e-3)], 1)
        paths.append((f"concave_edge_{'out' if r > 0 else 'in'}", l_prism, concave))
        # Over a flat face crossing internal mesh edges.
        flat = np.stack([np.linspace(1.0e-3, 9.0e-3, 801), np.full(801, 4.0e-3), np.full(801, 1.0e-2 + r)], 1)
        paths.append((f"flat_{'out' if r > 0 else 'in'}", cube, flat))
    return paths


def test_regions_are_continuous(test, device):
    """The signed distance is 1-Lipschitz along paths that cross face, edge and vertex regions (outside and
    inside, convex and concave), equals the FP64 reference, and n_pseudo . (x - c) would not be."""
    for name, scene, points in _paths():
        reference = truth(scene, scene.positions, points, 0)
        for method in SIGN_METHODS:
            with test.subTest(path=name, method=method):
                result = evaluate(device, "fp64", scene, points, 0, method)
                test.assertTrue((result["status"] == STATUS_VALID).all())
                np.testing.assert_allclose(result["d"], reference["d"], rtol=0, atol=1e-15)
                step = np.linalg.norm(np.diff(result["points"], axis=0), axis=1)
                jump = np.abs(np.diff(result["d"]))
                test.assertTrue((jump <= step * (1 + 1e-9) + 1e-17).all(), f"max jump/step {np.max(jump / step)}")
        # The rejected formula d = n_pseudo . (x - c) jumps at the region boundaries of the outside paths.
        if name in ("convex_edge_out", "corner_out"):
            pitfall = oracle.formula_pitfall(points, scene.positions, scene.bodies[0])
            step = np.linalg.norm(np.diff(points, axis=0), axis=1)
            test.assertGreater(np.max(np.abs(np.diff(pitfall)) / step), 10.0, name)


def test_gradient_matches_finite_differences(test, device):
    """The 18-component gradient of w phi(d - eps) equals central differences of the device energy (FP64) in
    face, edge and vertex regions, outside (0 < d < eps), inside (d < 0) and inside the smoothing band
    (|eps - d| < smoothing)."""
    scene = cube_scene()
    # (point, expected region kind) away from region boundaries.
    points = np.array(
        [
            [3.2e-3, 2.1e-3, 1.0e-2 + 2.0e-4],  # face, outside
            [3.2e-3, 2.1e-3, 1.0e-2 - 2.0e-4],  # face, inside
            [4.1e-3, 6.2e-3, 1.0e-2 + 4.5e-4],  # face, |eps - d| = 50 um < smoothing (100 um): the C2 band
            [1.0e-2 + 1.5e-4, 3.3e-3, 1.0e-2 + 2.0e-4],  # convex edge, outside
            [1.0e-2 + 1.5e-4, 1.0e-2 + 2.0e-4, 1.0e-2 + 1.0e-4],  # corner, outside
        ]
    )
    expect = ["face", "face", "face", "edge", "vertex"]
    for method in SIGN_METHODS:
        base = evaluate(device, "fp64", scene, points, 0, method, smoothing=1.0e-4, weight=2.0e-6)
        x = base["positions"]
        for q in range(len(points)):
            with test.subTest(method=method, point=q):
                region = int(base["region"][q])
                kind = "face" if region == REGION_FACE else ("vertex" if region >= REGION_VERTEX0 else "edge")
                test.assertEqual(kind, expect[q])
                vertices = np.r_[base["triangles"][q], scene.tables.triangles[base["triangle"][q]]]
                gradient = -base["load"][q] * base["support"][q].reshape(6, 3)
                h = 1.0e-9
                numeric = np.zeros((6, 3))
                for v, axis in itertools.product(range(6), range(3)):
                    energies = []
                    for sign in (1.0, -1.0):
                        shifted = x.copy()
                        shifted[vertices[v], axis] += sign * h
                        moved = evaluate(
                            device,
                            "fp64",
                            scene,
                            None,
                            0,
                            method,
                            positions=shifted,
                            smoothing=1.0e-4,
                            weight=2.0e-6,
                            samples=(base["triangles"][q : q + 1], base["beta"][q : q + 1]),
                        )
                        energies.append(moved["energy"][0])
                    numeric[v, axis] = (energies[0] - energies[1]) / (2 * h)
                scale = np.abs(gradient).max()
                np.testing.assert_allclose(gradient, numeric, rtol=0, atol=1e-6 * scale)


# ---- 2. signs at features, deep penetration (R4) --------------------------------------------------------------


def _feature_points(scene, features, depths):
    """Points c + h n at features (c, outward direction n), for every h in depths (positive outside)."""
    points, inside = [], []
    for c, direction in features:
        n = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        for h in depths:
            points.append(np.asarray(c) + h * n)
            inside.append(h < 0)
    return np.asarray(points), np.asarray(inside)


def test_signs_at_features(test, device):
    """Every sign method classifies points at convex edges, concave edges, convex corners and saddle vertices,
    1 um to 1 mm on either side, like the FP64 winding number; the hybrid also when GWN arbitrates."""
    depths = [s * h for h in (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3) for s in (1.0, -1.0)]
    cases = {
        "convex_edge": (cube_scene(), [((1.0e-2, 3.0e-3, 1.0e-2), (1, 0, 1)), ((0.0, 7.0e-3, 0.0), (-1, 0, -1))]),
        "convex_corner": (cube_scene(), [((1.0e-2, 1.0e-2, 1.0e-2), (1, 1, 1)), ((0.0, 1.0e-2, 0.0), (-1, 1, -1))]),
        "concave_edge": (l_scene(), [((5.0e-3, 5.0e-3, 3.0e-3), (1, 1, 0)), ((5.0e-3, 5.0e-3, 7.0e-3), (1, 1, 0))]),
        # Where the concave edge meets the top face: a saddle vertex.
        "saddle_vertex": (l_scene(), [((5.0e-3, 5.0e-3, 1.0e-2), (1, 1, 1)), ((5.0e-3, 5.0e-3, 0.0), (1, 1, -1))]),
    }
    for name, (scene, features) in cases.items():
        points, inside = _feature_points(scene, features, depths)
        reference = truth(scene, scene.positions, points, 0)
        test.assertTrue(np.array_equal(reference["d"] < 0, inside), name)
        for method in SIGN_METHODS:
            with test.subTest(case=name, method=method):
                result = evaluate(device, "fp64", scene, points, 0, method)
                np.testing.assert_array_equal(result["d"] < 0, inside)
                np.testing.assert_allclose(np.abs(result["d"]), np.abs(reference["d"]), rtol=0, atol=1e-15)
                if method == "hybrid":
                    # GWN decides wherever the pseudo-normal says inside.
                    test.assertTrue(result["ambiguous"][inside].all())


def test_deep_penetration_is_recorded(test, device):
    """R4 (record only): a point past the mid-plane of a 2 mm slab is inside for every method, and the nearest
    face is the far one, so n points through the far side; with only the entry face as candidates the depth is
    measured from the entry face and n points back out of it."""
    scene = Scene(grid_body((2, 2, 1), (5.0e-3, 5.0e-3, 2.0e-3)))
    point = np.array([[3.3e-3, 4.1e-3, 2.0e-3 - 1.5e-3]])  # 1.5 mm below the top face of a 2 mm slab
    top = [
        t
        for t in range(scene.tables.tet_triangle_start[1])
        if np.allclose(scene.positions[scene.tables.triangles[t], 2], 2.0e-3)
    ]
    for method in SIGN_METHODS:
        with test.subTest(method=method):
            full = evaluate(device, "fp64", scene, point, 0, method)
            test.assertAlmostEqual(full["d"][0], -0.5e-3, delta=1e-15)
            np.testing.assert_allclose(full["n"][0], (0.0, 0.0, -1.0), atol=1e-12)
            entry = evaluate(device, "fp64", scene, point, 0, method, candidates=[top])
            test.assertAlmostEqual(entry["d"][0], -1.5e-3, delta=1e-15)
            np.testing.assert_allclose(entry["n"][0], (0.0, 0.0, 1.0), atol=1e-12)


# ---- 3. planar press ------------------------------------------------------------------------------------------


def _all_pairs(device, precision, scene, method, *, eps=EPS, positions=None):
    """Every (sample, other body) pair of the scene, both directions: per pair results with sample ids."""
    tables = scene.tables
    x = scene.positions if positions is None else positions
    results = []
    for source in range(tables.tet_count):
        rows = np.flatnonzero(tables.sample_tet == source)
        triangles = tables.triangles[tables.sample_triangle[rows]]
        for target in range(tables.tet_count):
            if target == source:
                continue
            r = evaluate(
                device,
                precision,
                scene,
                None,
                target,
                method,
                positions=x,
                eps=eps,
                weight=p1q3_weights(tables)[rows],
                samples=(triangles, tables.sample_bary[rows]),
            )
            r["source"], r["target"], r["rows"] = source, target, rows
            results.append(r)
    return results


def test_planar_press_load(test, device):
    """Two aligned 20 x 20 mm plates at gap g < eps: the total normal load of both directions is
    k (eps - g) A (0.5 per direction), it pushes the plates apart, and side samples carry none."""
    gap = 2.5e-4
    lower = grid_body((4, 4, 1), 5.0e-3)
    upper = grid_body((4, 4, 1), 5.0e-3, origin=(0.0, 0.0, 5.0e-3 + gap))
    scene = Scene(lower, upper)
    area = 4.0e-4
    for precision in DTYPES:
        for method in SIGN_METHODS:
            with test.subTest(precision=precision, method=method):
                results = _all_pairs(device, precision, scene, method)
                total = sum(float(np.sum(r["load"].astype(float))) for r in results)
                tolerance = 1e-12 if precision == "fp64" else 2e-5
                test.assertAlmostEqual(total / (K * (EPS - gap) * area), 1.0, delta=tolerance)
                for r in results:
                    loaded = r["load"] > 0
                    # Only the facing faces carry load; the force on the target is along -n (apart).
                    up = 1.0 if r["source"] == 0 else -1.0
                    np.testing.assert_allclose(r["n"][loaded], np.tile((0.0, 0.0, -up), (loaded.sum(), 1)), atol=1e-6)
                    test.assertEqual(loaded.sum(), 96)


# ---- 4. bounded load under translation ------------------------------------------------------------------------


def test_translation_changes_load_boundedly(test, device):
    """A 10 x 10 mm plate pressed at gap g on a 40 mm cube face, translated by half a target triangle (x, y and
    diagonal, also rotated 30 degrees): the plate-to-cube load is unchanged (every plate sample is over the flat
    face, so its d is the plane distance g whatever the phase), and the cube-to-plate load changes at most by
    k eps sum(w) over the cube's top samples that are not under the plate footprint in both positions nor at
    least eps outside it in both (bound source: a sample under the footprint in both positions keeps d = g; a
    sample at least eps outside it laterally in both has d >= eps, hence no load; every sample's load is at most
    k w eps since d >= 0)."""
    gap = 2.0e-4
    cube = fixture_body("soft_cube_40mm/cube_r1.npz")
    half = 0.5 * 1.0e-2  # half of the 10 mm target triangle leg
    for method, degrees in itertools.product(SIGN_METHODS, (0.0, 30.0)):
        plate_vertices, plate_tets = grid_body((2, 2, 1), 5.0e-3, origin=(-5.0e-3, -5.0e-3, 0.0))
        plate_vertices = plate_vertices @ rotation((0, 0, 1), degrees).T + (1.3e-3, -2.2e-3, 2.0e-2 + gap)
        for shift in ((half, 0.0, 0.0), (0.0, half, 0.0), (half, half, 0.0)):
            loads = []
            for offset in (np.zeros(3), np.asarray(shift)):
                scene = Scene(cube, (plate_vertices + offset, plate_tets))
                results = _all_pairs(device, "fp64", scene, method)
                loads.append({(r["source"], r["target"]): float(np.sum(r["load"])) for r in results})
            with test.subTest(method=method, degrees=degrees, shift=shift):
                test.assertAlmostEqual(loads[1][(1, 0)] / loads[0][(1, 0)], 1.0, delta=1e-12)
                tables = scene.tables
                rows = np.flatnonzero(tables.sample_tet == 0)
                points = oracle.Body(scene.positions, scene.tets[scene.element_tet == 0]).samples(scene.positions)
                top = np.abs(points[:, 2] - 2.0e-2) < 1e-9
                # Chebyshev distance (negative inside) of each sample to the footprint boundary, in the plate
                # frame, for both plate positions; it never exceeds the Euclidean lateral distance outside.
                frame = rotation((0, 0, 1), degrees)[:2, :2]
                chebyshev = [
                    np.max(np.abs((points[:, :2] - (1.3e-3, -2.2e-3) - offset[:2]) @ frame), axis=1) - 5.0e-3
                    for offset in (np.zeros(3), np.asarray(shift))
                ]
                unchanged = ((chebyshev[0] < 0) & (chebyshev[1] < 0)) | ((chebyshev[0] >= EPS) & (chebyshev[1] >= EPS))
                strip = top & ~unchanged
                test.assertGreater(strip.sum(), 0)
                bound = K * EPS * p1q3_weights(tables)[rows][strip].sum()
                test.assertLessEqual(abs(loads[1][(0, 1)] - loads[0][(0, 1)]), bound)


# ---- 5. action and reaction -----------------------------------------------------------------------------------


def test_action_reaction(test, device):
    """A tilted cube pressed into another cube's corner region (face, edge and vertex pairs, outside and inside):
    each pair's 18 force components sum to zero and their torque about any point vanishes, both to rounding
    (32 u sum |r_k| |F_k|, u the unit roundoff)."""
    lower = grid_body((2, 2, 2), 5.0e-3)
    upper_vertices, upper_tets = grid_body((2, 2, 2), 5.0e-3, origin=(-5.0e-3, -5.0e-3, -5.0e-3))
    upper_vertices = upper_vertices @ rotation((1, -1, 0.3), 40.0).T + (1.1e-2, 1.1e-2, 1.55e-2)
    scene = Scene(lower, (upper_vertices, upper_tets))
    origin = np.array([0.3, -0.2, 0.1])
    for precision in DTYPES:
        for method in SIGN_METHODS:
            results = _all_pairs(device, precision, scene, method, eps=2.0e-3)
            pairs = 0
            for r in results:
                for q in np.flatnonzero(r["load"] > 0):
                    with test.subTest(precision=precision, method=method, pair=(r["source"], q)):
                        vertices = np.r_[r["triangles"][q], scene.tables.triangles[r["triangle"][q]]]
                        forces = r["load"][q].astype(float) * r["support"][q].astype(float).reshape(6, 3)
                        arms = r["positions"][vertices] - origin
                        scale = np.sum(np.linalg.norm(forces, axis=1))
                        np.testing.assert_allclose(forces.sum(axis=0), 0.0, atol=32 * UNIT[precision] * scale)
                        torque = np.cross(arms, forces).sum(axis=0)
                        bound = (
                            32 * UNIT[precision] * np.sum(np.linalg.norm(arms, axis=1) * np.linalg.norm(forces, axis=1))
                        )
                        test.assertLessEqual(np.linalg.norm(torque), bound)
                        pairs += 1
            regions = np.concatenate([r["region"][r["load"] > 0] for r in results])
            inside = np.concatenate([r["d"][r["load"] > 0] < 0 for r in results])
            # The configuration exercises face, edge and vertex regions, and samples inside the other body.
            kinds = {"face" if g == REGION_FACE else ("vertex" if g >= REGION_VERTEX0 else "edge") for g in regions}
            test.assertEqual(kinds, {"face", "edge", "vertex"})
            test.assertTrue(inside.any() and (~inside).any())
            test.assertGreater(pairs, 10)


# ---- 6. candidate order ---------------------------------------------------------------------------------------


def test_candidate_order_is_irrelevant(test, device):
    """Shuffled candidate lists give bitwise identical results, including exact ties at a cube corner and edge,
    where the smallest triangle index among the tied minima is taken."""
    scene = cube_scene()
    points = np.array(
        [
            [1.0e-2 + 3.0e-4, 1.0e-2 + 3.0e-4, 1.0e-2 + 3.0e-4],  # corner: every triangle at the corner ties
            [1.0e-2 + 3.0e-4, 4.0e-3, 1.0e-2 + 3.0e-4],  # convex edge: the triangles of both faces tie
            [2.6e-3, 6.1e-3, 1.0e-2 + 1.0e-4],  # face
            [2.6e-3, 6.1e-3, 1.0e-2 - 2.0e-3],  # inside
        ]
    )
    start, end = (int(v) for v in scene.tables.tet_triangle_start[:2])
    rng = np.random.default_rng(7)
    for precision, (scalar, vector, numpy_type) in DTYPES.items():
        for method in SIGN_METHODS:
            reference = evaluate(device, precision, scene, points, 0, method)
            for trial in range(4):
                lists = [rng.permutation(np.arange(start, end)) for _ in points]
                shuffled = evaluate(device, precision, scene, points, 0, method, candidates=lists)
                with test.subTest(precision=precision, method=method, trial=trial):
                    keys = ("status", "d", "triangle", "gamma", "region", "n", "ambiguous", "energy", "load")
                    for key in (*keys, "coefficient", "support"):
                        np.testing.assert_array_equal(shuffled[key], reference[key], key)
        # Tie rule: the chosen triangle is the smallest index with the minimal squared distance.
        for q in range(2):
            with test.subTest(precision=precision, tie=q):
                single = evaluate(device, precision, scene, points[q : q + 1], 0, "winding_number")
                x = single["positions"].astype(numpy_type)
                out = wp.zeros(end - start, dtype=scalar, device=device)
                wp.launch(
                    _distance_squared,
                    dim=end - start,
                    inputs=[
                        wp.array(x, dtype=vector, device=device),
                        wp.zeros(len(x), dtype=vector, device=device),
                        device_surface(scene.tables, device),
                        wp.array(single["triangles"].astype(np.int32), dtype=wp.vec3i, device=device),
                        wp.array(single["beta"].astype(numpy_type), dtype=vector, device=device),
                        wp.array(np.arange(start, end, dtype=np.int32), dtype=int, device=device),
                        out,
                    ],
                    device=device,
                )
                d2 = out.numpy()
                tied = np.flatnonzero(d2 == d2.min()) + start
                test.assertGreater(len(tied), 1)
                test.assertEqual(single["triangle"][0], tied.min())


# ---- 7. FP32 against the FP64 reference -----------------------------------------------------------------------


def test_fp32_signs_and_rounding(test, device):
    """cube_r1 at a world offset of (0.3, -0.2, 0.15) m in FP32, anchor-relative inputs: at 1 um and 10 um from
    faces, convex edges and corners every method has the sign of the FP64 winding number on the same rounded
    inputs, and |d32 - d64| <= 64 u32 L with L the largest anchor-relative coordinate (rounding of the relative
    coordinates and of the closest-point arithmetic)."""
    offset = np.array([0.3, -0.2, 0.15])
    scene = Scene(fixture_body("soft_cube_40mm/cube_r1.npz", offset))
    h = 2.0e-2
    features = [
        (offset + np.array((3.3e-3, -4.4e-3, h)), (0, 0, 1)),
        (offset + np.array((h, 1.7e-3, h)), (1, 0, 1)),
        (offset + np.array((-h, h, -1.3e-3)), (-1, 1, 0)),
        (offset + np.array((h, h, h)), (1, 1, 1)),
        (offset + np.array((-h, -h, h)), (-1, -1, 1)),
    ]
    points, inside = _feature_points(scene, features, [1.0e-6, -1.0e-6, 1.0e-5, -1.0e-5])
    for method in SIGN_METHODS:
        with test.subTest(method=method):
            result = evaluate(device, "fp32", scene, points, 0, method)
            reference = truth(scene, result["positions"], result["points"], 0)
            np.testing.assert_array_equal(reference["d"] < 0, inside)
            np.testing.assert_array_equal(result["d"] < 0, inside)
            x = result["positions"]
            for q in range(len(points)):
                anchor = x[result["triangles"][q, 0]]
                used = np.r_[x[result["triangles"][q]], x[scene.tables.triangles[result["triangle"][q]]]] - anchor
                bound = 64 * UNIT["fp32"] * np.abs(used).max()
                test.assertLessEqual(abs(float(result["d"][q]) - reference["d"][q]), bound, q)


# ---- 8. initial intersections ---------------------------------------------------------------------------------


def test_initial_intersections(test, device):
    """Overlapping bodies are rejected with tet, triangle and depth; a body inside another without crossing
    triangles is rejected by its samples; touching (d = 0) and pre-compressed (0 <= d < eps) samples are
    returned separately, matching the FP64 reference."""
    del device
    lower = grid_body((2, 2, 2), 5.0e-3)
    cases = {
        "overlap": (grid_body((2, 2, 2), 5.0e-3, origin=(3.0e-3, 2.0e-3, 1.0e-2 - 1.2e-3)), True),
        "nested": (grid_body((1, 1, 1), 2.0e-3, origin=(4.0e-3, 4.0e-3, 4.0e-3)), True),
        "touching": (grid_body((2, 2, 2), 5.0e-3, origin=(0.0, 0.0, 1.0e-2)), False),
        "pre_compressed": (grid_body((2, 2, 2), 5.0e-3, origin=(2.5e-3, 1.5e-3, 1.0e-2 + 2.0e-4)), False),
        "apart": (grid_body((2, 2, 2), 5.0e-3, origin=(0.0, 0.0, 1.0e-2 + 1.0e-3)), False),
    }
    for name, (upper, rejected) in cases.items():
        with test.subTest(case=name):
            scene = Scene(lower, upper)
            reference, reference_pre = oracle.initial_intersections(scene.positions, scene.bodies, EPS)
            found, pre = find_initial_intersections(scene.positions, scene.tables, EPS)
            test.assertEqual(bool(found), rejected)
            test.assertEqual(bool(reference), rejected)
            # Same intersecting triangle pairs and inside samples as the reference (by particle triples).
            ours = {
                ("triangles", tuple(sorted(scene.triangle_key(t) for t in item["triangles"])))
                for item in found
                if item["kind"] == "triangles"
            }
            theirs = {
                (
                    "triangles",
                    tuple(
                        sorted(
                            tuple(sorted(scene.bodies[b].triangles[t]))
                            for b, t in zip(item["tets"], item["triangles"], strict=True)
                        )
                    ),
                )
                for item in reference
                if item["kind"] == "triangles"
            }
            test.assertEqual(ours, theirs)
            # Samples by (source tet, target tet, body-local sample index): the tables number samples globally.
            start = 3 * np.asarray(scene.tables.tet_triangle_start)
            depth = {
                (*item["tets"], item["sample"] - start[item["tets"][0]]): item["depth"]
                for item in found
                if item["kind"] == "sample"
            }
            expected = {
                (*item["tets"], item["sample"]): item["depth"] for item in reference if item["kind"] == "sample"
            }
            test.assertEqual(set(depth), set(expected))
            for key, value in depth.items():
                test.assertAlmostEqual(value, expected[key], delta=1e-15)
            ours_pre = sorted((int(a), int(b), int(s - start[a])) for a, s, b, _d in pre)
            test.assertEqual(ours_pre, sorted((a, b, s) for a, s, b, _d in reference_pre))
            if rejected:
                with test.assertRaises(TetIntersectionError) as raised:
                    initial_intersections(scene.positions, scene.tables, EPS)
                message = str(raised.exception)
                test.assertIn("must start with a gap", message)
                test.assertIn("tet 0", message)
                test.assertIn("tet 1", message)
                test.assertIn("triangle", message)
                test.assertIn("depth", message)
            else:
                returned = initial_intersections(scene.positions, scene.tables, EPS)
                test.assertEqual(len(returned), len(pre))
                if name in ("touching", "pre_compressed"):
                    test.assertGreater(len(pre), 0)
                    test.assertTrue(all(0.0 <= d < EPS for *_rest, d in pre))
                else:
                    test.assertEqual(len(pre), 0)


# ---- tables ---------------------------------------------------------------------------------------------------


def test_tables_from_model(test, device):
    """Tables from a two-body Model: each tet's boundary equals its Model faces (ids kept), outward winding,
    P1Q3 samples weighted 0.5 rest_area / 3, closed edge and vertex adjacency; a mismatched tri_indices is
    rejected."""
    builder = newton.ModelBuilder()
    for origin in ((0.0, 0.0, 0.0), (0.05, 0.0, 0.0)):
        vertices, tets = grid_body((2, 1, 1), 5.0e-3, origin=origin)
        builder.add_soft_mesh(
            pos=(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=(0.0, 0.0, 0.0),
            vertices=[wp.vec3(*v) for v in vertices],
            indices=tets.ravel().tolist(),
            density=1000.0,
            k_mu=1.0e4,
            k_lambda=1.0e4,
            k_damp=0.0,
        )
    model = builder.finalize(device=device)
    actors = ActorTable.from_model(model)
    tables = tables_from_model(model, actors)
    rest = model.particle_q.numpy().astype(float)
    test.assertEqual(tables.tet_count, 2)
    tri_indices = model.tri_indices.numpy()
    for k in range(2):
        rows = range(tables.tet_triangle_start[k], tables.tet_triangle_start[k + 1])
        ours = {tuple(sorted(tables.triangles[t])) for t in rows}
        faces = [f for f, owner in enumerate(actors.face_tet) if owner == k]
        test.assertEqual(ours, {tuple(sorted(tri_indices[f])) for f in faces})
        for t in rows:
            test.assertEqual(tuple(sorted(tri_indices[tables.triangle_face[t]])), tuple(sorted(tables.triangles[t])))
        body = oracle.Body(rest, model.tet_indices.numpy()[np.asarray(actors.element_tet) == k])
        tri = rest[tables.triangles[list(rows)]]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        outside = tri.mean(axis=1) + 1.0e-5 * normal / np.linalg.norm(normal, axis=1, keepdims=True)
        np.testing.assert_allclose(oracle.winding_number(outside, rest, body), 0.0, atol=1e-9)
    area = (
        np.linalg.norm(np.cross(*(rest[tables.triangles[:, i]] - rest[tables.triangles[:, 0]] for i in (1, 2))), axis=1)
        / 2
    )
    np.testing.assert_allclose(tables.rest_area, area, rtol=1e-15)
    # Weights are the solver's (tet_contact.sample_weights), not a table field.
    test.assertFalse(hasattr(tables, "sample_weight"))
    np.testing.assert_allclose(tables.sample_bary, np.tile(P1Q3, (len(area), 1)), rtol=0)
    for t, edges in enumerate(tables.triangle_edges):
        for local, edge in enumerate(edges):
            test.assertIn(t, tables.edge_triangles[edge])
            pair = {int(tables.triangles[t][local]), int(tables.triangles[t][(local + 1) % 3])}
            test.assertEqual(pair, set(tables.edge_vertices[edge].tolist()))
    test.assertTrue((tables.edge_triangles >= 0).all())
    ring_sizes = np.diff(tables.ring_start)
    test.assertEqual(ring_sizes.sum(), 3 * len(tables.triangles))
    with test.assertRaisesRegex(ValueError, "tri_indices"):
        build_tables(rest, model.tet_indices.numpy(), np.asarray(actors.element_tet), tri_indices=tri_indices[1:])


# ---- incomplete candidates (K9 record) ------------------------------------------------------------------------


def with_samples(positions, queries, sample_size=2.0e-3):
    """``positions`` with one small sample triangle per query appended, its P1Q3 point (2/3, 1/6, 1/6) at the
    query; returns (positions, sample triangles, barycentrics)."""
    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    e1, e2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    v0 = queries - sample_size / 6 * (e1 + e2)
    extra = np.stack([v0, v0 + sample_size * e1, v0 + sample_size * e2], axis=1).reshape(-1, 3)
    base = len(positions)
    triangles = base + np.arange(3 * len(queries)).reshape(-1, 3)
    return np.concatenate([positions, extra]), triangles, np.tile(P1Q3[0], (len(queries), 1))


def _x5_face_above_corner(scene):
    """Boundary triangles of the L-prism's x = 5 mm face at y in [5, 10] mm (the y-arm's +x face)."""
    x = scene.positions[scene.tables.triangles]
    return [t for t in range(len(x)) if np.allclose(x[t, :, 0], 5.0e-3) and (x[t, :, 1] > 5.0e-3 - 1e-12).all()]


def test_incomplete_candidates_are_recorded(test, device):
    """Record (K9 input, no fix): a sample 0.1 mm inside the L-prism's x-arm at (8.0, 4.9, 3.0) mm with only the
    triangles of the x = 5 mm face at y in [5, 10] mm as candidates (the arm's y = 5 mm face, its nearest feature, is
    missing). Every method measures |x - c| to the concave edge point (5, 5, 3) mm, sqrt(3^2 + 0.1^2) mm. The
    pseudo-normal and the hybrid ((x - c) . n_hat = 0.68 |x - c| >= tau) call the sample outside, d = +3.0017 mm;
    inside-element and the winding number read the whole target and call it inside, d = -3.0017 mm. With every
    triangle as a candidate all methods give the true d = -0.1 mm."""
    scene = l_scene()
    point = np.array([[8.0e-3, 4.9e-3, 3.0e-3]])
    candidates = _x5_face_above_corner(scene)
    test.assertGreater(len(candidates), 1)
    magnitude = np.hypot(3.0e-3, 1.0e-4)
    for precision, method in itertools.product(DTYPES, SIGN_METHODS):
        with test.subTest(precision=precision, method=method):
            tolerance = 1e-15 if precision == "fp64" else 64 * UNIT["fp32"] * 1.0e-2
            partial = evaluate(device, precision, scene, point, 0, method, candidates=[candidates])
            test.assertEqual(partial["status"][0], STATUS_VALID)
            sign = 1.0 if method in ("pseudo_normal", "hybrid") else -1.0
            test.assertAlmostEqual(float(partial["d"][0]), sign * magnitude, delta=tolerance)
            test.assertEqual(partial["ambiguous"][0], 0)
            full = evaluate(device, precision, scene, point, 0, method)
            test.assertAlmostEqual(float(full["d"][0]), -1.0e-4, delta=tolerance)


def test_false_inside_with_incomplete_candidates_is_recorded(test, device):
    """Record (K9 input): the pseudo-normal can also call a sample inside that is outside. Candidates are the 10 mm
    cube's top-face triangles (as at a refresh with the sample above the top); the sample has slid past the convex
    edge x = z = 10 mm to beside the side face, h = 0.1 mm outside it and delta = 1 mm below the top: (10.1, 3.3,
    9.0) mm. The nearest candidate point is on the edge, c = (10, 3.3, 10) mm, n_hat = (n_top + n_side)/sqrt 2 and
    (x - c) . n_hat = (h - delta)/sqrt 2 < 0, so the pseudo-normal gives d = -sqrt(h^2 + delta^2) = -1.005 mm for a
    sample that does not penetrate (a spurious deep penalty force). The hybrid sends (x - c) . n_hat <= 0 to the
    winding number, so it, inside-element and the winding number give d = +1.005 mm (outside; |d| over-estimated,
    the true distance is 0.1 mm). With every triangle as a candidate all give +0.1 mm."""
    scene = cube_scene()
    x = scene.positions[scene.tables.triangles]
    top = [t for t in range(len(x)) if np.allclose(x[t, :, 2], 1.0e-2)]
    point = np.array([[1.0e-2 + 1.0e-4, 3.3e-3, 1.0e-2 - 1.0e-3]])
    magnitude = np.hypot(1.0e-4, 1.0e-3)
    for precision, method in itertools.product(DTYPES, SIGN_METHODS):
        with test.subTest(precision=precision, method=method):
            tolerance = 1e-15 if precision == "fp64" else 64 * UNIT["fp32"] * 1.0e-2
            partial = evaluate(device, precision, scene, point, 0, method, candidates=[top])
            test.assertEqual(partial["status"][0], STATUS_VALID)
            sign = -1.0 if method == "pseudo_normal" else 1.0
            test.assertAlmostEqual(float(partial["d"][0]), sign * magnitude, delta=tolerance)
            test.assertEqual(partial["ambiguous"][0], 1 if method == "hybrid" else 0)
            full = evaluate(device, precision, scene, point, 0, method)
            test.assertAlmostEqual(float(full["d"][0]), 1.0e-4, delta=tolerance)


def test_sign_switches_with_incomplete_candidates(test, device):
    """Record (K9 input): with the candidates of ``test_incomplete_candidates_are_recorded``, d jumps by 2 |x - c|
    wherever a method's sign changes while |x - c| > 0, and the energy w phi(d - eps) jumps with it.

    Path 1, y = 4.9 mm, z = 3 mm, x from 5.02 to 5.6 mm, all inside the x-arm, |x - c| 0.10-0.61 mm: the
    pseudo-normal switches at (x - c) . n_hat = 0 and the hybrid at (x - c) . n_hat = tau |x - c| (tau = 0.1; every
    point is checked against the rule, so the tau branch is exercised); inside-element and the winding number stay
    inside and continuous. Path 2, x = 8 mm, z = 3 mm, y from 4.8 to 5.2 mm, crossing the arm's top face: the
    whole-target methods switch at the true surface where |x - c| is about 3 mm, so d jumps by about 6 mm, while the
    pseudo-normal and the hybrid stay outside and continuous (and wrong for y < 5 mm). Path 3, the 10 mm cube with
    only its top-face triangles as candidates (``test_false_inside_with_incomplete_candidates_is_recorded``), y =
    3.3 mm, z = 9 mm, x from 9.8 to 10.3 mm, crossing the side face: (x - c) . n_hat < 0 on the whole path, so the
    hybrid follows the winding number and, like inside-element and the winding number, jumps by about 2 mm at the
    true surface inside its arbitration zone; the pseudo-normal stays inside and continuous (false inside for x > 10
    mm). With every triangle as a candidate all paths are 1-Lipschitz for every method (FP64)."""
    step = 1.0e-6
    l_prism, cube = l_scene(), cube_scene()
    cube_triangles = cube.positions[cube.tables.triangles]
    top = [t for t in range(len(cube_triangles)) if np.allclose(cube_triangles[t, :, 2], 1.0e-2)]
    s1 = np.arange(5.02e-3, 5.6e-3, step)
    s2 = np.arange(4.8e-3, 5.2e-3, step)
    s3 = np.arange(9.8e-3, 10.3e-3, step)
    paths = {
        "x_arm": (
            l_prism,
            _x5_face_above_corner(l_prism),
            np.stack([s1, np.full_like(s1, 4.9e-3), np.full_like(s1, 3.0e-3)], axis=1),
        ),
        "top_face": (
            l_prism,
            _x5_face_above_corner(l_prism),
            np.stack([np.full_like(s2, 8.0e-3), s2, np.full_like(s2, 3.0e-3)], axis=1),
        ),
        "side_face": (cube, top, np.stack([s3, np.full_like(s3, 3.3e-3), np.full_like(s3, 9.0e-3)], axis=1)),
    }
    for name, (scene, candidates, points) in paths.items():
        body = scene.bodies[0]
        lists = [candidates] * len(points)
        reference = oracle.signed_distance(points, scene.positions, body, "pseudo_normal", candidates=candidates)
        distance = np.abs(reference["d"])
        along = np.einsum("ij,ij->i", points - reference["closest"], reference["n_pseudo"])
        inside = oracle.winding_number(points, scene.positions, body) > 0.5
        rules = {
            "pseudo_normal": np.where(along >= 0, 1.0, -1.0),
            "inside_element": np.where(inside, -1.0, 1.0),
            "winding_number": np.where(inside, -1.0, 1.0),
            "hybrid": np.where((along > 0) & (along >= TAU * distance), 1.0, np.where(inside, -1.0, 1.0)),
        }
        for method in SIGN_METHODS:
            with test.subTest(path=name, method=method):
                partial = evaluate(device, "fp64", scene, points, 0, method, candidates=lists)
                np.testing.assert_allclose(partial["d"], rules[method] * distance, rtol=0, atol=1e-15)
                jumps = np.flatnonzero(np.abs(np.diff(partial["d"])) > 3 * step)
                for j in jumps:
                    # A sign switch at |x - c| > 0: the jump is 2 |x - c|.
                    test.assertAlmostEqual(abs(partial["d"][j + 1] - partial["d"][j]), 2 * distance[j], delta=4 * step)
                expected = {
                    ("x_arm", "pseudo_normal"): 1,
                    ("x_arm", "hybrid"): 1,
                    ("top_face", "inside_element"): 1,
                    ("top_face", "winding_number"): 1,
                    ("side_face", "inside_element"): 1,
                    ("side_face", "winding_number"): 1,
                    ("side_face", "hybrid"): 1,
                }.get((name, method), 0)
                test.assertEqual(len(jumps), expected)
                if (name, method) == ("x_arm", "hybrid"):
                    j = jumps[0]
                    # The hybrid switches where (x - c) . n_hat crosses tau |x - c|, not where it crosses 0.
                    test.assertLess(along[j] - TAU * distance[j], 0.0)
                    test.assertGreaterEqual(along[j + 1] - TAU * distance[j + 1], 0.0)
                    test.assertGreater(along[j], 0.0)
                if (name, method) == ("side_face", "hybrid"):
                    j = jumps[0]
                    # Inside the arbitration zone: the switch is at the true surface x = 10 mm.
                    test.assertTrue((along < 0).all())
                    test.assertLess(points[j, 0], 1.0e-2 + step)
                    test.assertGreaterEqual(points[j + 1, 0], 1.0e-2 - step)
                complete = evaluate(device, "fp64", scene, points, 0, method)
                gaps = np.abs(np.diff(complete["d"]))
                test.assertTrue(
                    (gaps <= np.linalg.norm(np.diff(complete["points"], axis=0), axis=1) * (1 + 1e-9) + 1e-17).all()
                )


# ---- increments (anchor-relative inputs) ----------------------------------------------------------------------


def test_increments_are_exact(test, device):
    """Positions enter as (x0_i - x0_a) + (u_i - u_a). cube_r1 at a world offset of (0.3, -0.2, 0.15) m, the same
    current positions split three ways between x0 and u (random per-particle increments up to 1 mm, up to 0.5 mm,
    none): in FP32 every method has the sign of the FP64 winding number on that split's own rounded inputs, 1 um
    and 10 um from faces, edges and corners, and |d32 - d64| <= 64 u32 L as in test 7; two splits agree within the
    sum of their bounds plus twice the largest difference of their rounded current positions (d is 1-Lipschitz in
    every position). In FP64 the energy gradient with respect to u equals central differences of the device
    energy."""
    offset = np.array([0.3, -0.2, 0.15])
    scene = Scene(fixture_body("soft_cube_40mm/cube_r1.npz", offset))
    h = 2.0e-2
    features = [
        (offset + np.array((3.3e-3, -4.4e-3, h)), (0, 0, 1)),
        (offset + np.array((h, 1.7e-3, h)), (1, 0, 1)),
        (offset + np.array((h, h, h)), (1, 1, 1)),
    ]
    points, inside = _feature_points(scene, features, [1.0e-6, -1.0e-6, 1.0e-5, -1.0e-5])
    current, triangles, beta = with_samples(scene.positions, points)
    rng = np.random.default_rng(13)
    splits = {"none": np.zeros_like(current)}
    splits["1mm"] = rng.uniform(-1.0e-3, 1.0e-3, current.shape)
    splits["0.5mm"] = rng.uniform(-5.0e-4, 5.0e-4, current.shape)
    for method in SIGN_METHODS:
        results = {}
        for name, du in splits.items():
            with test.subTest(method=method, split=name):
                r = evaluate(
                    device,
                    "fp32",
                    scene,
                    None,
                    0,
                    method,
                    positions=current - du,
                    increments=du,
                    samples=(triangles, beta),
                )
                reference = truth(scene, r["positions"], r["points"], 0)
                np.testing.assert_array_equal(reference["d"] < 0, inside)
                np.testing.assert_array_equal(r["d"] < 0, inside)
                bounds = np.empty(len(points))
                for q in range(len(points)):
                    anchor = r["positions"][triangles[q, 0]]
                    used = np.r_[r["positions"][triangles[q]], r["positions"][scene.tables.triangles[r["triangle"][q]]]]
                    bounds[q] = 64 * UNIT["fp32"] * np.abs(used - anchor).max()
                np.testing.assert_array_less(np.abs(r["d"].astype(float) - reference["d"]), bounds)
                results[name] = (r, bounds)
        for a, b in itertools.combinations(results, 2):
            (ra, ba), (rb, bb) = results[a], results[b]
            moved = np.abs(ra["positions"] - rb["positions"]).max()
            difference = np.abs(ra["d"].astype(float) - rb["d"].astype(float))
            np.testing.assert_array_less(difference, ba + bb + 2 * np.sqrt(3) * moved + 1e-18)
    # FP64 gradient with respect to u, with nonzero increments.
    base_points = np.array([[1.2e-3, 2.3e-3, 2.0e-2 + 2.0e-4], [2.0e-2 + 1.5e-4, 3.1e-3, 2.0e-2 + 2.0e-4]]) + offset
    current, triangles, beta = with_samples(scene.positions, base_points)
    du = rng.uniform(-1.0e-3, 1.0e-3, current.shape)
    x0 = current - du
    for method in SIGN_METHODS:
        base = evaluate(
            device,
            "fp64",
            scene,
            None,
            0,
            method,
            positions=x0,
            increments=du,
            samples=(triangles, beta),
            smoothing=1.0e-4,
            weight=2.0e-6,
        )
        for q in range(len(base_points)):
            with test.subTest(method=method, gradient=q):
                vertices = np.r_[triangles[q], scene.tables.triangles[base["triangle"][q]]]
                gradient = -base["load"][q] * base["support"][q].reshape(6, 3)
                numeric = np.zeros((6, 3))
                for v, axis in itertools.product(range(6), range(3)):
                    energies = []
                    for sign in (1.0, -1.0):
                        moved = du.copy()
                        moved[vertices[v], axis] += sign * 1.0e-9
                        r = evaluate(
                            device,
                            "fp64",
                            scene,
                            None,
                            0,
                            method,
                            positions=x0,
                            increments=moved,
                            samples=(triangles[q : q + 1], beta[q : q + 1]),
                            smoothing=1.0e-4,
                            weight=2.0e-6,
                        )
                        energies.append(r["energy"][0])
                    numeric[v, axis] = (energies[0] - energies[1]) / 2.0e-9
                np.testing.assert_allclose(gradient, numeric, rtol=0, atol=1e-6 * np.abs(gradient).max())


# ---- response, slivers, degenerate and non-finite inputs ------------------------------------------------------


def test_response_matches_penalty(test, device):
    """tet_pair_response against oracle.penalty for d in the zero branch (d - eps >= smoothing), on both edges and
    inside the C2 band (|d - eps| < smoothing) and in the deep branch, also for d < 0: energy w phi, load w k P P'
    and the Gauss-Newton coefficient w phi'' (>= 0); in FP64 the coefficient equals -d(load)/dd by central
    differences."""
    eps, smoothing, weight = 5.0e-4, 1.0e-4, 2.0e-6
    d = np.array([7.0e-4, 6.0e-4, 5.7e-4, 5.0e-4, 4.6e-4, 4.0e-4, 2.0e-4, -3.0e-4])
    phi, load, curvature = oracle.penalty(d - eps, K, smoothing)

    def run(precision, values):
        scalar, _vector, numpy_type = DTYPES[precision]
        out = [wp.zeros(len(values), dtype=t, device=device) for t in (int, scalar, scalar, scalar)]
        wp.launch(
            _response,
            dim=len(values),
            inputs=[
                wp.array(values.astype(numpy_type), dtype=scalar, device=device),
                scalar(weight),
                scalar(eps),
                scalar(K),
                scalar(smoothing),
                *out,
            ],
            device=device,
        )
        return [a.numpy() for a in out]

    for precision in DTYPES:
        with test.subTest(precision=precision):
            status, energy, force, coefficient = run(precision, d)
            rtol = 1e-13 if precision == "fp64" else 2e-5
            test.assertTrue((status == STATUS_VALID).all())
            for ours, theirs in ((energy, weight * phi), (force, weight * load), (coefficient, weight * curvature)):
                np.testing.assert_allclose(ours.astype(float), theirs, rtol=rtol, atol=rtol * np.abs(theirs).max())
            test.assertTrue((coefficient >= 0).all())
            test.assertEqual(coefficient[0], 0.0)
    step = 1.0e-10
    _s, _e, plus, _c = run("fp64", d + step)
    _s, _e, minus, _c = run("fp64", d - step)
    _s, _e, _f, coefficient = run("fp64", d)
    np.testing.assert_allclose(-(plus - minus) / (2 * step), coefficient, rtol=1e-6, atol=1e-6 * coefficient.max())


def test_slivers_and_degenerate_triangles(test, device):
    """Nearest points on caps and needles of aspect A = 1e3 and 1e4 (L = 5 mm long) against an exact reference: the
    squared distance in rational arithmetic on the same rounded inputs (``oracle.closest_distance_exact``).

    Points lie along -0.25..1.25 L, -h..2h from the long edge in the triangle's plane (h = L / A) and, for half of
    them, exactly in the plane (z = 0), else +-0.25 mm off it; at least 5% fall in the face region (asserted). The
    error of an accepted face point comes from the rounding of its barycentrics (triple products over |n|^2 with
    |n| = L h): the point slides along the sliver by about s = u |a p| A, and |p - c| errs by up to s as z -> 0.
    Each in-plane point must stay within -8 u L .. s + 8 u L of the reference (u the unit roundoff). The constant 1
    in front of s is empirical: on this test's points (CPU) the largest in-plane error is 0.26 s (FP64) and 0.30 s
    (FP32), both for the A = 1e4 cap; the 0.48 s of the PR2 record came from a probe's point set. Off-plane points
    keep the FP64 bound of 1e-15 m (measured <= 4e-19 m); off-plane FP32 points use the in-plane bound. The FP32
    subtest at A = 1e3 (bound about 3.7e-7 m, measured 2.7e-8 m, height 5 um) is the one that separates a face test
    falling back to an edge (error up to h, the round-2 failure) and the previous Ericson code (9.9 um); at A = 1e4
    the bound (about 3.7e-6 m) exceeds the 0.5 um height.

    The solver evaluates the target triangle relative to the sample's anchor, so its vertex a is not at the origin.
    A second set translates every point by 10 mm (a random direction): the differences b - a, c - a and p - a now
    round by about u |a| as well, which the bound covers by s = u (|a p| + |a|) A and the rounding 8 u M (M the
    largest input norm of the row); at the origin |a| = 0 and M < 7.5 mm, so both reduce to the bounds above.
    Measured on this test's translated points (CPU): in-plane errors at most 0.06 s, and no error below -0.14 of
    the rounding term.

    Barycentrics lie in [0, 1], sum to 1 and rebuild the point. A triangle with a zero normal is DEGENERATE, skipped
    among candidates, and only-degenerate candidates give STATUS_NO_CANDIDATE."""
    length = 5.0e-3
    for shift in (0.0, 1.0e-2):
        rng = np.random.default_rng(0)
        for kind, aspect in itertools.product(("cap", "needle"), (1.0e3, 1.0e4)):
            n = 4000
            a = np.zeros((n, 3))
            b = np.tile([length, 0.0, 0.0], (n, 1))
            c = np.tile([length / 2 if kind == "cap" else length / aspect, length / aspect, 0.0], (n, 1))
            frame = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            height = length / aspect
            offset = np.where(np.arange(n) % 2 == 0, 0.0, rng.uniform(-2.5e-4, 2.5e-4, n))
            local = np.stack(
                [rng.uniform(-0.25, 1.25, n) * length, rng.uniform(-height, 2 * height, n), offset],
                axis=1,
            )
            a, b, c = a @ frame.T, b @ frame.T, c @ frame.T
            p = local @ frame.T
            if shift:
                direction = rng.normal(size=3)
                translation = shift * direction / np.linalg.norm(direction)
                a, b, c, p = a + translation, b + translation, c + translation, p + translation
            for precision, (_scalar, vector, numpy_type) in DTYPES.items():
                with test.subTest(kind=kind, aspect=aspect, precision=precision, shift=shift):
                    arrays = [wp.array(v.astype(numpy_type), dtype=vector, device=device) for v in (p, a, b, c)]
                    out = wp.zeros(n, dtype=vector, device=device)
                    bary = wp.zeros(n, dtype=vector, device=device)
                    region = wp.zeros(n, dtype=int, device=device)
                    wp.launch(_closest, dim=n, inputs=[*arrays, out, bary, region], device=device)
                    pr, ar, br, cr = (v.astype(numpy_type).astype(float) for v in (p, a, b, c))
                    reference = oracle.closest_distance_exact(pr, ar, br, cr)
                    q, w = out.numpy().astype(float), bary.numpy().astype(float)
                    error = np.linalg.norm(pr - q, axis=1) - reference
                    largest = np.max([np.linalg.norm(v, axis=1) for v in (pr, ar, br, cr)], axis=0)
                    test.assertTrue(shift or (largest < 7.5e-3).all())
                    rounding = 8 * UNIT[precision] * np.maximum(7.5e-3, largest)
                    slide = UNIT[precision] * (np.linalg.norm(pr - ar, axis=1) + np.linalg.norm(ar, axis=1)) * aspect
                    in_plane = offset == 0
                    np.testing.assert_array_less(-rounding, error)
                    if precision == "fp64":
                        np.testing.assert_array_less(error[in_plane], slide[in_plane] + rounding[in_plane])
                        test.assertLessEqual(np.abs(error[~in_plane]).max(), 1e-15)
                    else:
                        np.testing.assert_array_less(error, slide + rounding)
                    test.assertTrue((region.numpy() >= 0).all())
                    test.assertGreater(int((region.numpy() == REGION_FACE).sum()), n // 20)
                    test.assertTrue((w >= 0).all() and (w <= 1).all())
                    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=8 * UNIT[precision])
                    rebuilt = w[:, :1] * ar + w[:, 1:2] * br + w[:, 2:3] * cr
                    np.testing.assert_allclose(rebuilt, q, rtol=0, atol=rounding.max())
    # A zero-normal triangle in a scene: collapse a top-face triangle by moving one vertex onto another.
    scene = cube_scene()
    x = scene.positions.copy()
    tri = scene.tables.triangles
    top = [t for t in range(len(tri)) if np.allclose(x[tri[t], 2], 1.0e-2)]
    collapsed = top[0]
    x[tri[collapsed][2]] = x[tri[collapsed][0]]
    other = next(t for t in top if not set(tri[t]) & set(tri[collapsed]))
    centre = x[tri[other]].mean(axis=0) + np.array([0.0, 0.0, 3.0e-4])
    for precision, method in itertools.product(DTYPES, SIGN_METHODS):
        with test.subTest(precision=precision, method=method, degenerate=True):
            only = evaluate(device, precision, scene, centre, 0, method, positions=x, candidates=[[collapsed]])
            test.assertEqual(only["status"][0], STATUS_NO_CANDIDATE)
            both = evaluate(device, precision, scene, centre, 0, method, positions=x, candidates=[[collapsed, other]])
            test.assertEqual(both["status"][0], STATUS_VALID)
            test.assertEqual(both["triangle"][0], other)
    _scalar, vector, _numpy_type = DTYPES["fp64"]
    flat = [
        wp.array(np.array([v], dtype=np.float64), dtype=vector, device=device)
        for v in ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0))
    ]
    out, bary, region = (
        wp.zeros(1, dtype=vector, device=device),
        wp.zeros(1, dtype=vector, device=device),
        wp.zeros(1, dtype=int, device=device),
    )
    wp.launch(_closest, dim=1, inputs=[*flat, out, bary, region], device=device)
    test.assertEqual(region.numpy()[0], REGION_DEGENERATE)


def test_nonfinite_inputs(test, device):
    """A NaN or Inf in a candidate triangle's vertex (first or last in the list) or in the sample triangle gives
    STATUS_NONFINITE for every method, never a silently ignored candidate. A NaN in a target vertex outside the
    candidates is read by inside-element and the winding number (NONFINITE); the pseudo-normal does not read it,
    nor does the hybrid when it keeps the pseudo-normal's sign (recorded: VALID)."""
    scene = cube_scene()
    x = scene.positions
    tri = scene.tables.triangles
    top = [t for t in range(len(tri)) if np.allclose(x[tri[t], 2], 1.0e-2)]
    query = np.array([[2.6e-3, 6.1e-3, 1.0e-2 + 3.0e-4]])
    reference = evaluate(device, "fp64", scene, query, 0, "winding_number", candidates=[top])
    nearest = int(reference["triangle"][0])
    far = next(t for t in top if not set(tri[t]) & set(tri[nearest]))
    poisoned_vertex = int(next(v for v in tri[far] if v not in tri[nearest]))
    bottom_vertex = int(next(v for v in range(len(x)) if np.isclose(x[v, 2], 0.0) and v not in np.unique(tri[top])))
    for precision, method in itertools.product(DTYPES, SIGN_METHODS):
        for value in (np.nan, np.inf):
            with test.subTest(precision=precision, method=method, value=value):
                bad = x.copy()
                bad[poisoned_vertex, 0] = value
                ordered = [far] + [t for t in top if t != far]
                for order in (ordered, ordered[::-1]):
                    r = evaluate(device, precision, scene, query, 0, method, positions=bad, candidates=[order])
                    test.assertEqual(r["status"][0], STATUS_NONFINITE, order[0])
                current, triangles, beta = with_samples(x, query)
                current[triangles[0, 1], 2] = value
                r = evaluate(
                    device,
                    precision,
                    scene,
                    None,
                    0,
                    method,
                    positions=current,
                    samples=(triangles, beta),
                    candidates=[top],
                )
                test.assertEqual(r["status"][0], STATUS_NONFINITE)
                bad = x.copy()
                bad[bottom_vertex, 1] = value
                r = evaluate(device, precision, scene, query, 0, method, positions=bad, candidates=[top])
                expected = STATUS_NONFINITE if method in ("inside_element", "winding_number") else STATUS_VALID
                test.assertEqual(r["status"][0], expected)
                # A non-finite sample with an empty candidate list.
                current, triangles, beta = with_samples(x, query)
                current[triangles[0, 0], 0] = value
                r = evaluate(
                    device,
                    precision,
                    scene,
                    None,
                    0,
                    method,
                    positions=current,
                    samples=(triangles, beta),
                    candidates=[[]],
                )
                test.assertEqual(r["status"][0], STATUS_NONFINITE)
    # +Inf in a far-side vertex of a tilted cube, read only by the whole-target methods: the arctangents can all
    # stay finite (atan2(inf, inf)), so the winding number must track the vertices it reads.
    vertices, tets = grid_body((2, 2, 2), 5.0e-3)
    frame = rotation((0.3, -0.5, 0.8), 37.0)
    tilted = Scene((vertices @ frame.T, tets))
    xt = tilted.positions
    tt = tilted.tables.triangles
    up = frame @ np.array([0.0, 0.0, 1.0])
    top_tilted = [t for t in range(len(tt)) if np.allclose(xt[tt[t]] @ up, 1.0e-2)]
    query_tilted = (np.array([2.6e-3, 6.1e-3, 1.0e-2 - 3.0e-4]) @ frame.T)[None]
    far_vertex = 18
    test.assertNotIn(far_vertex, np.unique(tt[top_tilted]))
    # The premise: with +Inf in this vertex's x, the unguarded Van Oosterom-Strackee sum is finite (and wrong).
    poisoned = xt.copy()
    poisoned[far_vertex, 0] = np.inf
    with np.errstate(all="ignore"):
        r = poisoned[tt] - query_tilted[0]
        la, lb, lc = (np.linalg.norm(r[:, k], axis=1) for k in range(3))
        dots = [np.einsum("ij,ij->i", r[:, i], r[:, j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        numerator = np.einsum("ij,ij->i", r[:, 0], np.cross(r[:, 1], r[:, 2]))
        unguarded = np.arctan2(numerator, la * lb * lc + dots[0] * lc + dots[1] * lb + dots[2] * la).sum() / (2 * np.pi)
    test.assertTrue(np.isfinite(unguarded))
    for precision, method in itertools.product(DTYPES, SIGN_METHODS):
        with test.subTest(precision=precision, method=method, far_side_inf=True):
            bad = xt.copy()
            bad[far_vertex, 0] = np.inf
            r = evaluate(device, precision, tilted, query_tilted, 0, method, positions=bad, candidates=[top_tilted])
            # Inside: the hybrid consults the winding number too.
            expected = STATUS_VALID if method == "pseudo_normal" else STATUS_NONFINITE
            test.assertEqual(r["status"][0], expected)


# ---- initial check rules --------------------------------------------------------------------------------------


def test_initial_check_inside_is_the_winding_number(test, device):
    """The K5 host check calls a sample inside when the winding number says so, whatever the pseudo-normal says
    (checked with the host pseudo-normals flipped); a sample exactly on the plane of its nearest feature is
    touching either way."""
    del device
    lower = grid_body((2, 2, 2), 5.0e-3)
    original = geometry._host_feature_normal
    with mock.patch.object(geometry, "_host_feature_normal", lambda *args: -original(*args)):
        nested = Scene(lower, grid_body((1, 1, 1), 2.0e-3, origin=(4.0e-3, 4.0e-3, 4.0e-3)))
        found, _pre = find_initial_intersections(nested.positions, nested.tables, EPS)
        inside = [item for item in found if item["kind"] == "sample"]
        test.assertEqual(len(inside), len(nested.tables.sample_triangle) - 3 * int(nested.tables.tet_triangle_start[1]))
        touching = Scene(lower, grid_body((2, 2, 2), 5.0e-3, origin=(0.0, 0.0, 1.0e-2)))
        found, pre = find_initial_intersections(touching.positions, touching.tables, EPS)
        test.assertEqual(found, [])
        test.assertGreater(len(pre), 0)


def test_initial_check_tilted_touching_is_recorded(test, device):
    """Record (K5 limit, open decision): two 10 mm cubes touching face to face are exactly intersection-free, but
    tilted by a rotation that is not about the contact normal their FP64 positions no longer share a plane, and the
    zero-tolerance check reports intersections at rounding depth (<= 1e-15 m; about 2e-18 m here) and raises.
    Rotated about the contact normal, the contact plane stays exact and nothing is reported. A tolerance would
    change the K5 rule; it is the user's decision (PR-02.md section 10)."""
    del device
    lower = grid_body((2, 2, 2), 5.0e-3)
    upper = grid_body((2, 2, 2), 5.0e-3, origin=(0.0, 0.0, 1.0e-2))
    for axis, degrees, rejected in (
        ((0.3, -0.5, 0.8), 37.0, True),
        ((1.0, 1.0, 0.0), 20.0, True),
        ((0.0, 0.0, 1.0), 45.0, False),
    ):
        with test.subTest(axis=axis, degrees=degrees):
            frame = rotation(axis, degrees)
            scene = Scene((lower[0] @ frame.T, lower[1]), (upper[0] @ frame.T, upper[1]))
            found, pre = find_initial_intersections(scene.positions, scene.tables, EPS)
            test.assertEqual(bool(found), rejected)
            test.assertGreater(len(pre), 0)
            if rejected:
                test.assertLessEqual(max(item["depth"] for item in found), 1e-15)
                with test.assertRaises(TetIntersectionError):
                    initial_intersections(scene.positions, scene.tables, EPS)


def test_initial_triangle_depth_is_the_corner_depth(test, device):
    """A cube corner pushed delta = 0.7 mm into another cube's top face, far from its sides: the strictly
    intersecting triangle pairs are reported with the analytic depth delta (the corner vertex is the deepest vertex
    of either triangle inside the other body), like the oracle's pairs."""
    del device
    delta = 7.0e-4
    lower = grid_body((2, 2, 2), 5.0e-3)
    vertices, tets = grid_body((2, 2, 2), 5.0e-3, origin=(-5.0e-3, -5.0e-3, -5.0e-3))
    axis = np.cross((-1.0, -1.0, -1.0), (0.0, 0.0, -1.0))
    angle = np.degrees(np.arccos(1.0 / np.sqrt(3.0)))
    vertices = vertices @ rotation(axis, angle).T
    corner = int(np.argmin(vertices[:, 2]))
    vertices += np.array([5.3e-3, 4.6e-3, 1.0e-2 - delta]) - vertices[corner]
    scene = Scene(lower, (vertices, tets))
    found, _pre = find_initial_intersections(scene.positions, scene.tables, EPS)
    pairs = [item for item in found if item["kind"] == "triangles"]
    test.assertGreater(len(pairs), 0)
    test.assertAlmostEqual(max(item["depth"] for item in pairs), delta, delta=1e-15)
    reference, _ = oracle.initial_intersections(scene.positions, scene.bodies, EPS)
    test.assertEqual(len(pairs), sum(1 for item in reference if item["kind"] == "triangles"))


def test_oracle_guards(test, device):
    """The FP64 oracle refuses what it cannot answer instead of returning NaN or a wrong point: a non-finite input or
    a degenerate or nearly collinear triangle reached in the face branch (closest point; decided by |ab x ac|^2,
    whatever the query's distance), face barycentrics outside [0, 1], coincident vertices in the exact reference, a
    non-finite query or vertex, or a query on a vertex (winding number). The exact reference matches analytic
    distances in vertex, edge and face regions."""
    del device
    a, b, c = np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    point, _bary, region = oracle.closest_point(np.array([0.2, 0.3, 0.5]), a, b, c)
    np.testing.assert_allclose(point, (0.2, 0.3, 0.0))
    test.assertEqual(int(region), oracle.FACE)
    with test.assertRaisesRegex(ValueError, "finite"):
        oracle.closest_point(np.array([np.nan, 0.0, 0.0]), a, b, c)

    def sine_squared(a, b, c):
        normal = np.cross(b - a, c - a)
        return float(normal @ normal / (((b - a) @ (b - a)) * ((c - a) @ (c - a))))

    # A nearly collinear triangle with non-representable vertices reaches the face branch with rounding-sized
    # va, vb, vc (the unguarded result was a "face" point 1.5e-5 m farther than the segment): refused, since
    # |ab x ac|^2 / (|ab|^2 |ac|^2) is far below 1e-12.
    collinear = (np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5, 0.6]), np.array([0.7, 0.8, 0.9]))
    test.assertLess(sine_squared(*collinear), 1e-24)
    with test.assertRaisesRegex(ValueError, "nearly collinear"):
        oracle.closest_point(np.array([0.5327930025449658, 0.6332550881259066, 0.7186277941469303]), *collinear)
    # A far query (1e6 m off a tilted triangle of height 1e-8 m on a 1 m base, sin^2 = 4e-16): the rounding of
    # the query-dependent va + vb + vc lifts it to about 2e-10 |ab|^2 |ac|^2, which a threshold on that sum let
    # through to a wrong face point (barycentrics (0.25, 0.25, 0.5) for the true (0.35, 0.35, 0.3)); the
    # query-independent |ab x ac|^2 refuses it.
    sliver = (
        np.zeros(3),
        np.array([-0.23813772081825824, 0.8979892602955535, 0.37000772196986603]),
        np.array([-0.11906886996242495, 0.44899462866859513, 0.1850038584263083]),
    )
    test.assertLess(sine_squared(*sliver), 1e-12)
    with test.assertRaisesRegex(ValueError, "nearly collinear"):
        oracle.closest_point(np.array([-175031.0115605591, -414409.3802015977, 893100.7841186039]), *sliver)
    # The same far query on a regular triangle is answered: distance to rounding.
    far = np.array([0.2, 0.3, 1.0e6])
    point, _bary, region = oracle.closest_point(far, a, b, c)
    test.assertEqual(int(region), oracle.FACE)
    test.assertEqual(float(np.linalg.norm(far - point)), 1.0e6)
    # The barycentric guard of the face branch (rounding can only reach it, so its inputs are set directly).
    ab, ac = b - a, c - a
    v, w = oracle.face_barycentrics(ab, ac, np.array(0.5), np.array(0.2), np.array(0.3), np.array(True))
    test.assertEqual((float(v), float(w)), (0.2, 0.3))
    for va, vb, vc in ((0.5, -0.1, 0.6), (0.5, 0.6, -0.1), (-0.5, 0.8, 0.7)):
        with test.assertRaisesRegex(ValueError, "outside"):
            oracle.face_barycentrics(ab, ac, np.array(va), np.array(vb), np.array(vc), np.array(True))
        # Rows outside the face branch are not checked.
        oracle.face_barycentrics(ab, ac, np.array(va), np.array(vb), np.array(vc), np.array(False))
    # The exact reference: face, edge and vertex regions against analytic distances.
    for p, expected in (
        ((0.2, 0.3, 0.5), 0.5),  # face
        ((-0.3, -0.4, 0.12), np.sqrt(0.3**2 + 0.4**2 + 0.12**2)),  # vertex a
        ((1.5, -0.5, 0.2), np.sqrt(0.5**2 + 0.5**2 + 0.2**2)),  # vertex b
        ((-0.1, 1.25, -0.3), np.sqrt(0.1**2 + 0.25**2 + 0.3**2)),  # vertex c
        ((0.4, -0.7, 0.3), np.sqrt(0.7**2 + 0.3**2)),  # edge ab
        ((0.8, 0.8, -0.1), np.sqrt(0.6**2 / 2 + 0.1**2)),  # edge bc
        ((-0.25, 0.5, 0.1), np.sqrt(0.25**2 + 0.1**2)),  # edge ca
    ):
        with test.subTest(exact=p):
            distance = oracle.closest_distance_exact(np.array(p), a, b, c)[0]
            test.assertAlmostEqual(distance, expected, delta=4e-16)
            test.assertAlmostEqual(
                distance,
                float(np.linalg.norm(np.array(p) - oracle.closest_point(np.array(p), a, b, c)[0])),
                delta=4e-16,
            )
    # Coincident vertices (a zero-length edge) raise naming the row and its vertices, not ZeroDivisionError.
    for corners in ((a, a, c), (a, b, b), (c, b, c)):
        with test.assertRaisesRegex(ValueError, r"triangle 1 has coincident vertices"):
            oracle.closest_distance_exact(
                np.array([[0.3, 0.2, 0.1], [0.5, 0.2, 1.0]]),
                np.stack([a, corners[0]]),
                np.stack([b, corners[1]]),
                np.stack([c, corners[2]]),
            )
    # Exactly degenerate triangles resolve in Ericson's vertex and edge branches (finite points on the segment).
    for corners in ((a, b, 2 * b), (a, a, c), (b, b, b)):
        point, _bary, region = oracle.closest_point(np.array([0.5, 0.2, 1.0]), *corners)
        test.assertTrue(np.isfinite(point).all())
        test.assertNotEqual(int(region), oracle.FACE)
    scene = cube_scene()
    body = scene.bodies[0]
    test.assertEqual(
        oracle.winding_number(np.array([[5.0e-3, 5.0e-3, 5.0e-3]]), scene.positions, body)[0].round(12), 1.0
    )
    with test.assertRaisesRegex(ValueError, "finite"):
        oracle.winding_number(np.array([[np.nan, 0.0, 0.0]]), scene.positions, body)
    with test.assertRaisesRegex(ValueError, "vertex"):
        oracle.winding_number(scene.positions[body.vertices[:1]], scene.positions, body)


def test_inside_element_is_closed_on_shared_faces(test, device):
    """Points on faces shared by two elements lie inside the body, and every sign method says so in FP64 and FP32.
    Each shared face is itself the sample triangle (three anchors, two points each), so the sample point comes from
    the same anchor-relative vertices as the elements and lies on the face up to rounding. An inclusive test
    (barycentric volumes >= 0) has holes there: both elements can round the shared volume below zero (CPU here; on
    CUDA, FMA contraction does so even at exactly symmetric points, test 2)."""
    vertices, tets = grid_body((2, 2, 2), 5.0e-3)
    rng = np.random.default_rng(0)
    # A smooth deformation and a world offset: no symmetric coordinates; every element stays positive.
    x = vertices + 4.0e-4 * np.sin(397.0 * vertices[:, [1, 2, 0]] + rng.uniform(0.0, 6.0, 3)) + (0.3, -0.2, 0.15)
    test.assertTrue((oracle.orient(*(x[tets[:, i]] for i in range(4))) > 0).all())
    scene = Scene((x, tets))
    owners = {}
    for tet in tets:
        for skip in range(4):
            owners.setdefault(tuple(sorted(int(v) for v in np.delete(tet, skip))), []).append(tet)
    shared = [face for face, elements in owners.items() if len(elements) == 2]
    triangles = np.array([np.roll(face, r % 3) for face in shared for r in range(6)])
    beta = 0.1 + 0.7 * rng.dirichlet((2.0, 2.0, 2.0), len(triangles))  # each in [0.1, 0.8]
    for precision in DTYPES:
        for method in SIGN_METHODS:
            with test.subTest(precision=precision, method=method):
                result = evaluate(device, precision, scene, None, 0, method, samples=(triangles, beta))
                reference = truth(scene, result["positions"], result["points"], 0)
                test.assertTrue((reference["d"] < 0).all())
                outside = np.flatnonzero(~(result["d"] < 0))
                test.assertEqual(len(outside), 0, f"{len(outside)} of {len(triangles)} points not inside: {outside}")


def test_inside_element_slack_is_capped(test, device):
    """The closed inside-element test moves a boundary face outward by at most 48 u L^3 / A (A the face area, L the
    largest distance from the point to the face's vertices; ``inside_element``): a point 4 times that far outside a
    boundary face of a rotated cube is outside, in FP64 and FP32. One point over the centroid of each of the 48
    boundary triangles; the FP64 reference confirms each point lies outside its face by the intended height on the
    rounded inputs."""
    vertices, tets = grid_body((2, 2, 2), 5.0e-3, origin=(-5.0e-3, -5.0e-3, -5.0e-3))
    vertices = vertices @ rotation((1, 2, 3), 37.0).T
    scene = Scene((vertices, tets))
    corners = vertices[scene.tables.triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = 0.5 * np.linalg.norm(normal, axis=1)
    unit = normal / (2.0 * area[:, None])
    centroid = corners.mean(axis=1)
    reach = np.linalg.norm(corners - centroid[:, None, :], axis=2).max(axis=1)
    for precision in DTYPES:
        with test.subTest(precision=precision):
            height = 4.0 * 48.0 * UNIT[precision] * reach**3 / area
            points = centroid + height[:, None] * unit
            result = evaluate(device, precision, scene, points, 0, "inside_element")
            reference = truth(scene, result["positions"], result["points"], 0)
            np.testing.assert_allclose(reference["d"], height, rtol=0.05)
            outside = np.flatnonzero(~(result["d"] > 0))
            test.assertEqual(len(outside), 0, f"{len(outside)} of {len(points)} points not outside: {outside}")


class TestMonolithicContactTetGeometry(unittest.TestCase):
    pass


devices = get_test_devices()
for _test in (
    test_regions_are_continuous,
    test_gradient_matches_finite_differences,
    test_signs_at_features,
    test_inside_element_is_closed_on_shared_faces,
    test_inside_element_slack_is_capped,
    test_deep_penetration_is_recorded,
    test_planar_press_load,
    test_translation_changes_load_boundedly,
    test_action_reaction,
    test_candidate_order_is_irrelevant,
    test_fp32_signs_and_rounding,
    test_initial_intersections,
    test_tables_from_model,
    test_incomplete_candidates_are_recorded,
    test_sign_switches_with_incomplete_candidates,
    test_increments_are_exact,
    test_response_matches_penalty,
    test_slivers_and_degenerate_triangles,
    test_nonfinite_inputs,
    test_initial_check_inside_is_the_winding_number,
    test_initial_triangle_depth_is_the_corner_depth,
    test_false_inside_with_incomplete_candidates_is_recorded,
    test_initial_check_tilted_touching_is_recorded,
    test_oracle_guards,
):
    add_function_test(TestMonolithicContactTetGeometry, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
