# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check BVH candidates against a small independent allowed-pair enumeration."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import contact_query
from newton._src.solvers.monolithic.contact_query import _ContactQuery
from newton._src.solvers.monolithic.segment_graph import capture_graph
from newton.tests.unittest_utils import add_function_test, get_test_devices


def fixture(device, capacity=32):
    """Build mixed tet/shape patches, directed permissions and an unbounded plane."""
    faces = np.array([[-1, 0], [-1, 1], [0, 0], [0, 1], [2, 0]])
    targets = [1, 3, 4]
    allowed = [[-1, 1], [0, 1], [2, 3], [-1, 4], [0, 4], [2, 4], [0, 1]]
    query = _ContactQuery(faces, targets, allowed, planes=[4], capacity=capacity, device=device)
    lower = np.array([[x - 0.25, -0.25, -0.25] for x in (0, 5, 0, 10, 0)])
    upper = lower + 0.5
    target_lo = np.array([[0.25, -0.25, -0.25], [-0.25, -0.25, -0.25], [0, 0, 0]])
    target_hi = target_lo.copy()
    bounds = [wp.array(a, dtype=wp.vec3d, device=device) for a in (lower, upper, target_lo, target_hi)]
    return query, bounds


EPS64 = np.finfo(np.float64).eps


def below(face_lo, face_hi, normal, limit):
    """FP64 half-space oracle of a plane target: the lowest corner of the face box along the normal lies at most
    ``limit`` above the origin, with the kernel's rounding allowance of 4 eps per unit of |n_i x_i|."""
    corner = np.where(np.asarray(normal) >= 0, face_lo, face_hi).astype(np.float64)
    terms = np.asarray(normal, dtype=np.float64) * corner
    return float(np.sum(terms)) <= limit + 4 * EPS64 * float(np.sum(np.abs(terms)))


def enumerate_keys(query, bounds, halfspaces=None):
    """Use original binary64 boxes and host pair membership, without BVH or its conversion. A plane target is
    unbounded unless ``halfspaces`` (normals and limits in ``query.planes`` order) bounds it; its test reads the
    query's own outward-rounded float32 face boxes."""
    lo, hi, target_lo, target_hi = [a.numpy() for a in bounds]
    face_lo, face_hi = query.face_lo.numpy(), query.face_hi.numpy()
    allowed = set(map(tuple, query.allowed))
    keys = []
    for face, (source, _) in enumerate(query.faces):
        for target, shape in enumerate(query.targets):
            if shape in query.planes:
                plane = query.planes.index(shape)
                overlap = halfspaces is None or below(
                    face_lo[face], face_hi[face], halfspaces[0][plane], halfspaces[1][plane]
                )
            else:
                overlap = np.all(lo[face] <= target_hi[target]) and np.all(target_lo[target] <= hi[face])
            if (source, shape) in allowed and overlap:
                keys.extend(
                    (face * len(query.targets) + target) * query.samples_per_patch + slot
                    for slot in range(query.samples_per_patch)
                )
    return np.asarray(keys, dtype=np.uint64)


def selected(query):
    """Copy only published candidate identities, ignoring stale fixed-capacity tails."""
    return query.keys.numpy()[: int(query.count.numpy()[0])].copy()


def test_allowed_candidates(test, device):
    """Retain tangency and all slots, filter directed pairs, and replay changed bounds deterministically."""
    query, bounds = fixture(device)
    for offset in (0, 5, 0):
        targets = bounds[2].numpy().copy()
        targets[0, 0] = 0.25 + offset
        bounds[2].assign(targets)
        bounds[3].assign(targets)
        query.update(*bounds)
        query.check()
        expected = enumerate_keys(query, bounds)
        np.testing.assert_array_equal(selected(query), expected)
        test.assertEqual(int(query.dropped.numpy()[0]), 0)
    # BVH traversal and permission duplicates cannot create duplicate contacts.
    test.assertEqual(len(selected(query)), len(set(selected(query))))
    plane = _ContactQuery([[0, 0]], [1], [[0, 1]], planes=[1], capacity=3, device=device)
    point = wp.zeros(1, dtype=wp.vec3d, device=device)
    plane.update(point, point, point, point)
    plane.check()
    test.assertIsNone(plane.bvh)
    np.testing.assert_array_equal(selected(plane), [0, 1, 2])


def test_query_capacity(test, device):
    """Drop whole candidate records at zero, partial and exact capacity, without requiring overflow determinism."""
    for capacity in (0, 1, 2, 7, 24):
        query, bounds = fixture(device, capacity)
        query.update(*bounds)
        expected = enumerate_keys(query, bounds)
        keys = selected(query)
        test.assertEqual(len(keys), min(capacity, len(expected)))
        test.assertEqual(int(query.dropped.numpy()[0]), max(0, len(expected) - capacity))
        test.assertTrue(set(keys).issubset(expected))
        test.assertEqual(len(set(keys)), len(keys))
        if capacity < len(expected):
            with test.assertWarns(RuntimeWarning):
                query.check()
        else:
            query.check()


def test_query_bounds_and_storage(test, device):
    """Round binary64 boxes outward, keep fixed scratch, and discard invalid generations before traversal."""
    query, bounds = fixture(device)
    value = np.nextafter(float(np.float32(0.25)), np.inf)
    host = bounds[0].numpy().copy()
    host[0, 0] = value
    bounds[0].assign(host)
    bounds[1].assign(host + 0.5)
    query.update(*bounds)
    test.assertTrue(np.all(query.face_lo.numpy().astype(float) <= bounds[0].numpy()))
    test.assertTrue(np.all(query.face_hi.numpy().astype(float) >= bounds[1].numpy()))
    test.assertTrue(set(enumerate_keys(query, bounds)).issubset(selected(query)))
    pointers = [a.ptr for a in query.buffers()]
    with patch.object(device.get_allocator(), "allocate", side_effect=AssertionError("runtime allocation")):
        query.update(*bounds)
    test.assertEqual(pointers, [a.ptr for a in query.buffers()])
    good = bounds[0].numpy().copy()
    for invalid in (np.nan, np.inf, np.finfo(np.float64).max, 99):
        host = good.copy()
        host[0, 0] = invalid
        bounds[0].assign(host)
        query.update(*bounds)
        with test.assertRaises(ValueError):
            query.check()
        test.assertEqual(int(query.count.numpy()[0]), 0)
        test.assertEqual(int(query.dropped.numpy()[0]), 0)
    bounds[0].assign(good)
    query.update(*bounds)
    query.check()
    with test.assertRaises(ValueError):
        query.update(wp.zeros(len(query.faces) + 1, dtype=wp.vec3d, device=device), *bounds[1:])
    with test.assertRaises(ValueError):
        query.update(query.face_lo, *bounds[1:])


def test_query_graph(test, device):
    """Refit and query changing boxes in one graph, including hard failure and recovery."""
    if not device.is_cuda:
        test.skipTest("CUDA graph requires CUDA")
    query, bounds = fixture(device)
    query.update(*bounds)
    with capture_graph(device=device) as capture:
        query.update(*bounds)
    original = bounds[2].numpy().copy()
    for offset in (5, np.nan, 0):
        host = original.copy()
        host[0, 0] += offset
        bounds[2].assign(host)
        bounds[3].assign(host)
        wp.capture_launch(capture.graph)
        if np.isnan(offset):
            with test.assertRaises(ValueError):
                query.check()
            test.assertEqual(int(query.count.numpy()[0]), 0)
        else:
            query.check()
            np.testing.assert_array_equal(selected(query), enumerate_keys(query, bounds))


def test_query_rounding(test, device):
    """Enclose original binary64 point boxes at signed, subnormal and large float32 rounding boundaries."""
    query = _ContactQuery([[0, 0]], [1], [[0, 1]], capacity=3, device=device)
    point = wp.zeros(1, dtype=wp.vec3d, device=device)
    values = [0, 1e-300, np.nextafter(0.25, np.inf), np.nextafter(0.25, -np.inf), 1000000001.0]
    for sign in (-1, 1):
        for value in values:
            point.assign([[sign * value] * 3])
            query.update(point, point, point, point)
            query.check()
            test.assertTrue(np.all(query.face_lo.numpy().astype(float) <= point.numpy()))
            test.assertTrue(np.all(query.face_hi.numpy().astype(float) >= point.numpy()))
            np.testing.assert_array_equal(selected(query), [0, 1, 2])
    single = wp.zeros(1, dtype=wp.vec3, device=device)
    query.update(single, single, single, single)
    query.check()
    np.testing.assert_array_equal(selected(query), [0, 1, 2])


def test_query_full_capacity(test, device):
    """Preserve complete identities without global reservation, including stale tails and graph replay."""
    original_launch = wp.launch

    def no_reservation(kernel, *args, **kwargs):
        test.assertNotIn(kernel, (contact_query._query_faces, contact_query._query_planes))
        return original_launch(kernel, *args, **kwargs)

    for slots, planes in ((1, ()), (3, ()), (1, (4,)), (3, (4,))):
        template, bounds = fixture(device)
        # Permissions permit ten face/target pairs, less than the Cartesian product of fifteen.
        query = _ContactQuery(
            template.faces,
            template.targets,
            template.allowed,
            planes=planes,
            capacity=10 * slots,
            device=device,
            _samples_per_patch=slots,
        )
        with patch.object(wp, "launch", side_effect=no_reservation):
            query.update(*bounds)
        query.check()
        np.testing.assert_array_equal(selected(query), enumerate_keys(query, bounds))
        pointers = [a.ptr for a in query.buffers()]
        original = [a.numpy().copy() for a in bounds]
        if device.is_cuda:
            with capture_graph(device=device) as capture:
                query.update(*bounds, sort=False)
        for shift in (0, 100, np.nan, 0):
            query._candidate_keys.fill_(np.iinfo(np.uint64).max)
            for array, values in zip(bounds[:2], original[:2], strict=True):
                array.assign(values + shift)
            if device.is_cuda:
                wp.capture_launch(capture.graph)
            else:
                query.update(*bounds, sort=False)
            if np.isnan(shift):
                with test.assertRaises(ValueError):
                    query.check()
                test.assertEqual(int(query.count.numpy()[0]), 0)
                continue
            query.check()
            expected = enumerate_keys(query, bounds)
            np.testing.assert_array_equal(np.sort(selected(query)), expected)
            test.assertEqual(int(query.dropped.numpy()[0]), 0)
        test.assertEqual(pointers, [a.ptr for a in query.buffers()])
        for name in ("_candidate_starts", "_candidate_keys", "_candidate_prefix"):
            with patch.object(query, name, wp.clone(getattr(query, name))):
                with test.assertRaisesRegex(ValueError, "storage changed"):
                    query.validate_storage()
                with test.assertRaisesRegex(ValueError, "storage changed"):
                    query.update(*bounds)
        query.update(*bounds)
        query.check()
        np.testing.assert_array_equal(selected(query), enumerate_keys(query, bounds))


def plane_fixture(device, normal, capacity):
    """Twelve one-face patches stacked along ``normal`` (5 mm cubes every 10 mm from -20 mm) against one plane
    target through the origin, and one finite target far away; every patch may touch both."""
    normal = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
    faces = [[0, i] for i in range(12)]
    centers = np.outer(np.arange(12) * 0.01 - 0.02, normal)
    lower, upper = centers - 0.0025, centers + 0.0025
    query = _ContactQuery(
        faces,
        [1, 2],
        [[0, 1], [0, 2]],
        planes=[1],
        plane_halfspaces=([normal], [0.0]),
        capacity=capacity,
        device=device,
    )
    far = np.array([[100.0, 100.0, 100.0], [100.0, 100.0, 100.0]])
    bounds = [wp.array(a, dtype=wp.vec3d, device=device) for a in (lower, upper, far, far)]
    return query, bounds, normal


def lowest(query, face, normal):
    """FP64 lowest point of the query's float32 face box along ``normal``."""
    lo, hi = query.face_lo.numpy()[face].astype(np.float64), query.face_hi.numpy()[face].astype(np.float64)
    return float(np.sum(normal * np.where(normal >= 0, lo, hi)))


def test_plane_halfspace_culls_far_faces(test, device):
    """Keep a plane candidate whose face box reaches the half-space (its lowest corner within 1 ulp on either
    side of the limit, so the culling stays conservative) and drop one clearly above, for axis-aligned and tilted
    normals, on the complete-capacity and the reserving routes, and in a replayed CUDA graph."""
    for normal in ((0.0, 0.0, 1.0), (0.3, -0.2, 0.9)):
        for capacity in (72, 20):
            query, bounds, n = plane_fixture(device, normal, capacity)
            test.assertEqual(query._full_capacity, capacity == 72)
            query.update(*bounds)
            query.check(warn=False)
            halfspaces = ([n], [0.0])
            expected = enumerate_keys(query, bounds, halfspaces)
            np.testing.assert_array_equal(np.sort(selected(query)), expected)
            # Faces 0-2 reach the plane through the origin; faces 3-11 lie 3.6 mm or more above it.
            test.assertEqual(expected.tolist(), [(face * 2) * 3 + slot for face in range(3) for slot in range(3)])
            # The limit within one ulp of face 4's lowest corner, on either side: face 4 kept, face 5 culled.
            d = lowest(query, 4, n)
            for limit in (np.nextafter(d, -np.inf), d, np.nextafter(d, np.inf)):
                ahead = _ContactQuery(
                    query.faces,
                    query.targets,
                    query.allowed,
                    planes=[1],
                    plane_halfspaces=([n], [limit]),
                    capacity=capacity,
                    device=device,
                )
                ahead.update(*bounds)
                ahead.check(warn=False)
                keys = set(selected(ahead).tolist())
                test.assertLessEqual({(4 * 2) * 3 + slot for slot in range(3)}, keys, (normal, capacity, limit))
                test.assertFalse({(5 * 2) * 3 + slot for slot in range(3)} & keys, (normal, capacity, limit))
            if device.is_cuda:
                with capture_graph(device=device) as capture:
                    query.update(*bounds)
                original = [a.numpy().copy() for a in bounds[:2]]
                # Down 15 mm faces 0-3 reach the plane: twelve candidates, within both capacities.
                for shift in (0.015, 0.0):
                    for array, values in zip(bounds[:2], original, strict=True):
                        array.assign(values - shift * n)
                    wp.capture_launch(capture.graph)
                    query.check()
                    expected = enumerate_keys(query, bounds, halfspaces)
                    test.assertEqual(len(expected), 12 if shift else 9)
                    np.testing.assert_array_equal(np.sort(selected(query)), expected)


def test_plane_tolerance_covers_the_whole_box(test, device):
    """``plane_tolerance`` widens a half-space by that fraction of the face box's largest coordinate per axis,
    wherever in the box a sample lies: a box 1 km long in x whose lowest corner sits at x = 0, 0.5 mm above the
    plane, is kept with tolerance 1e-6 (an allowance of about 1 mm) and culled without it, and a box 2 mm above is
    culled with it."""
    for capacity in (3, 2):
        for height, tolerance, kept in ((5e-4, 1e-6, True), (5e-4, 0.0, False), (2e-3, 1e-6, False)):
            query = _ContactQuery(
                [[0, 0]],
                [1],
                [[0, 1]],
                planes=[1],
                plane_halfspaces=([[0.0, 0.0, 1.0]], [0.0]),
                plane_tolerance=tolerance,
                capacity=capacity,
                device=device,
            )
            test.assertEqual(query._full_capacity, capacity == 3)
            lower, upper = np.array([[0.0, 0.0, height]]), np.array([[1000.0, 1.0, height + 1.0]])
            target = np.zeros((1, 3))
            bounds = [wp.array(a, dtype=wp.vec3d, device=device) for a in (lower, upper, target, target)]
            query.update(*bounds)
            query.check(warn=False)
            test.assertEqual(len(selected(query)) > 0, kept, (capacity, height, tolerance))


def test_plane_halfspace_matches_a_large_box(test, device):
    """An axis-aligned plane at height h with limit h + r selects what the finite-target rule selects for a box
    whose top face is the plane (half extent 1 km) with the same padding r: planes are as conservative as boxes."""
    h, r = 0.003, 0.0011
    query, bounds, n = plane_fixture(device, (0.0, 0.0, 1.0), 72)
    plane = _ContactQuery(
        query.faces, [1], [[0, 1]], planes=[1], plane_halfspaces=([n], [h + r]), capacity=72, device=device
    )
    box = _ContactQuery(query.faces, [1], [[0, 1]], capacity=72, device=device)
    top = np.array([[1000.0 + r, 1000.0 + r, h + r]])
    bottom = np.array([[-1000.0 - r, -1000.0 - r, h - 2000.0 - r]])
    target = [wp.array(a, dtype=wp.vec3d, device=device) for a in (bottom, top)]
    plane.update(*bounds[:2], *target)
    box.update(*bounds[:2], *target)
    plane.check()
    box.check()
    np.testing.assert_array_equal(np.sort(selected(plane)), np.sort(selected(box)))
    test.assertGreater(len(selected(box)), 0)
    test.assertLess(len(selected(box)), 36)


def test_plane_without_halfspace_emits_all(test, device):
    """Without half-spaces a plane stays unbounded: every allowed patch is a candidate, however far."""
    query = _ContactQuery([[0, i] for i in range(4)], [1], [[0, 1]], planes=[1], capacity=12, device=device)
    lower = np.array([[0.0, 0.0, 10.0 * i] for i in range(4)])
    bounds = [wp.array(a, dtype=wp.vec3d, device=device) for a in (lower, lower + 1.0, lower[:1], lower[:1])]
    query.update(*bounds)
    query.check()
    np.testing.assert_array_equal(selected(query), np.arange(12))


class TestContactQuery(unittest.TestCase):
    def test_static_metadata_and_empty(self):
        """Reject ambiguous face identities and malformed permissions, while supporting empty models."""
        for faces, targets, allowed in (
            ([[0, 0], [0, 0]], [1], [[0, 1]]),
            ([[0, -1]], [1], [[0, 1]]),
            ([[0.5, 0]], [1], [[0, 1]]),
            ([[0, 0]], [1], [[2, 1]]),
            ([[0, 0]], [1], [[0, 2]]),
        ):
            with self.assertRaises(ValueError):
                _ContactQuery(faces, targets, allowed, capacity=4, device="cpu")
        query = _ContactQuery([], [], [], capacity=0, device="cpu")
        empty = wp.zeros(0, dtype=wp.vec3d, device="cpu")
        query.update(empty, empty, empty, empty)
        query.check()
        self.assertEqual(int(query.count.numpy()[0]), 0)

    def test_plane_halfspaces_are_validated(self):
        """Refuse half-spaces that do not match the planes, a normal that is not unit or finite, and a limit that
        is NaN or -inf, naming the bad input."""
        faces, targets, allowed = [[0, 0]], [1, 2], [[0, 1], [0, 2]]
        for halfspaces, message in (
            (([[0, 0, 1]], [0.0, 1.0]), "limits"),
            (([[0, 0, 1], [0, 1, 0]], [0.0, 0.0]), "normals"),
            (([[0, 0, 2]], [0.0]), "unit"),
            (([[0, 0, np.nan]], [0.0]), "finite"),
            (([[0, 0, 1]], [np.nan]), "limit"),
            (([[0, 0, 1]], [-np.inf]), "limit"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                _ContactQuery(
                    faces, targets, allowed, planes=[1], plane_halfspaces=halfspaces, capacity=6, device="cpu"
                )
        with self.assertRaisesRegex(ValueError, "plane"):
            _ContactQuery(faces, targets, allowed, plane_halfspaces=([[0, 0, 1]], [0.0]), capacity=6, device="cpu")
        for tolerance in (-1e-9, np.nan, np.inf, True):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                _ContactQuery(faces, targets, allowed, planes=[1], plane_tolerance=tolerance, capacity=6, device="cpu")
        query = _ContactQuery(
            faces, targets, allowed, planes=[1], plane_halfspaces=([[0, 0, 1]], [np.inf]), capacity=6, device="cpu"
        )
        # A limit of +inf leaves the plane unbounded: the face 1 km above it is still a candidate.
        far = wp.array([[0.0, 0.0, 1000.0]], dtype=wp.vec3d, device="cpu")
        away = wp.array([[5.0, 5.0, 5.0]] * 2, dtype=wp.vec3d, device="cpu")
        query.update(far, far, away, away)
        query.check()
        np.testing.assert_array_equal(selected(query), [0, 1, 2])


for _test in (
    test_allowed_candidates,
    test_query_capacity,
    test_query_bounds_and_storage,
    test_query_graph,
    test_query_rounding,
    test_query_full_capacity,
    test_plane_halfspace_culls_far_faces,
    test_plane_halfspace_matches_a_large_box,
    test_plane_without_halfspace_emits_all,
    test_plane_tolerance_covers_the_whole_box,
):
    add_function_test(TestContactQuery, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
