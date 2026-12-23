# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinned armadillo tet meshes of the tet stress E2 (P10d): identity, provenance, quality and scene sets."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from scripts.monolithic_reference.tet_contact_criteria import boundary_triangles
from scripts.monolithic_reference.tet_stress_scenes import (
    armadillo_frame,
    armadillo_sets,
    armadillo_stretch,
    load_tet_mesh,
    tet_volumes,
)

ROOT = Path(__file__).resolve().parents[2] / "asset/monolithic"
ARMADILLO = ROOT / "data/tet/armadillo"
TIERS = ("10k", "20k")


def _require_asset(test):
    if not (ARMADILLO / "provenance.json").is_file():
        test.skipTest(f"armadillo asset not present at {ARMADILLO}; it is pinned under asset/monolithic/data")


def _listed():
    listed = {}
    for line in (ROOT / "files.sha256").read_text().splitlines():
        digest, _, name = line.partition("  ")
        listed[name] = digest
    return listed


class TestArmadilloAsset(unittest.TestCase):
    def test_files_match_the_asset_manifest(self):
        """Meshes, provenance and license are listed in files.sha256 with their bytes; provenance pins the meshes."""
        _require_asset(self)
        listed = _listed()
        for name in (*(f"{tier}.npz" for tier in TIERS), "provenance.json", "LICENSE.txt"):
            data = (ARMADILLO / name).read_bytes()
            self.assertEqual(listed.get(f"data/tet/armadillo/{name}"), hashlib.sha256(data).hexdigest(), name)
        provenance = json.loads((ARMADILLO / "provenance.json").read_text())
        for tier in TIERS:
            self.assertEqual(provenance["meshes"][tier]["sha256"], listed[f"data/tet/armadillo/{tier}.npz"])
        license_text = (ARMADILLO / "LICENSE.txt").read_text()
        self.assertIn("credit is given to the Stanford Computer Graphics Laboratory", license_text)
        self.assertIn("not to be used for commercial purposes", license_text)

    def test_meshes_are_valid_tet_bodies(self):
        """Every tet has positive volume; the boundary is a closed 2-manifold of one body; quality is reported."""
        _require_asset(self)
        provenance = json.loads((ARMADILLO / "provenance.json").read_text())
        for tier in TIERS:
            with self.subTest(tier=tier):
                vertices, tets = load_tet_mesh(ARMADILLO / f"{tier}.npz")
                volume = tet_volumes(vertices, tets)
                self.assertTrue(np.all(volume > 0), f"{int((volume <= 0).sum())} non-positive tets")
                self.assertEqual(len(np.unique(tets)), len(vertices))  # no unused vertex
                triangles = boundary_triangles(tets, vertices)
                edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1)
                _, counts = np.unique(edges, axis=0, return_counts=True)
                self.assertTrue(np.all(counts == 2))
                quality = provenance["meshes"][tier]["quality"]
                self.assertEqual((quality["vertices"], quality["tets"]), (len(vertices), len(tets)))
                # R8: the frozen fTetWild parameters keep slivers bounded (reported, P10d PR0).
                self.assertGreater(quality["min_dihedral_deg"], 10.0)
                self.assertGreater(quality["min_volume_ratio"], 0.05)

    def test_scene_sets_and_stretch(self):
        """Feet and hands are disjoint, non-empty sets; the stretched start keeps every tet positive."""
        _require_asset(self)
        vertices, tets = load_tet_mesh(ARMADILLO / "10k.npz")
        points = armadillo_frame(vertices, height=0.5)
        self.assertAlmostEqual(points[:, 2].min(), 0.0)
        self.assertAlmostEqual(points[:, 2].max(), 0.5)
        feet, left, right = armadillo_sets(points)
        self.assertTrue(feet.any() and left.any() and right.any())
        self.assertFalse((feet & (left | right)).any() or (left & right).any())
        start = armadillo_stretch(points, left, right, 1.15)
        span = points[:, 0].max() - points[:, 0].min()
        self.assertAlmostEqual(start[:, 0].max() - start[:, 0].min(), 1.15 * span, places=9)
        self.assertTrue(np.all(tet_volumes(start, tets) > 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
