# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Follow which cloth vertices have passed through other cloth triangles between published frames.

Intersecting triangles show two sheets that are partly through each other; once a flat sheet has passed completely,
nothing intersects any more. This follows the passage itself: between two frames every vertex and triangle moves on a
straight line, and a vertex that meets a triangle of another layer, or a triangle of its own layer that it does not
belong to, is counted with the side it came from. The count returns to zero when the vertex passes back. A layer that
ends on the wrong side therefore stays visible in every later frame, whatever the inspection stride.

What the counts are not:

- They are a history, not the side a vertex is on now: a vertex that passes through and comes back around the free edge
  stays counted, so look at the final order of the layers before calling a settled count a defect.
- Only vertices through triangles are followed. Two ridges can cross edge through edge without a vertex passing; that
  shows as intersecting triangles, on the inspected frames only.
- A vertex that passes both leaves of a fold in one step has a net count of zero; ``passages`` counts it twice.
- When a frame leaves a vertex within rounding of the plane of an edge or corner of the other mesh, the triangles there
  can disagree about its side, and single vertices of aligned meshes are then missed or stay counted.

NumPy and SciPy only; independent of the solver's contact code.
"""

from itertools import pairwise

import numpy as np

#: Parts of a step in which a vertex can meet the plane of one triangle at most once each.
_PARTS = 8
_BISECTIONS = 45
#: Barycentric tolerance: a vertex that passes exactly between two triangles must not slip through.
_EDGE = 1e-9


def _volume(p, a, b, c):
    """Six times the signed volume of (a, b, c, p); positive on the side of the triangle's normal."""
    return np.einsum("ij,ij->i", p - a, np.cross(b - a, c - a))


def _at(before, after, s):
    return before + s[:, None] * (after - before)


def passages(before, after, triangles, vertices, faces):
    """(pair index, direction) of every meeting of ``vertices[k]`` with triangle ``faces[k]`` between two frames.

    Direction is +1 when the vertex passes towards the side of the triangle's normal, else -1.
    """
    corners = triangles[faces]
    ends = [(x[vertices], *(x[corners[:, i]] for i in range(3))) for x in (before, after)]
    start, stop = (_volume(*points) for points in ends)
    # The volume is a cubic in time; its Bernstein coefficients bound it, so pairs of one sign never meet.
    p, a, b, c = ends[0]
    dp, da, db, dc = (y - x for x, y in zip(*ends, strict=True))
    e, f, r, de, df, dr = b - a, c - a, p - a, db - da, dc - da, dp - da
    normal = np.cross(e, f)
    rate = np.cross(e, df) + np.cross(de, f)
    c1 = np.einsum("ij,ij->i", r, rate) + np.einsum("ij,ij->i", dr, normal)
    c2 = np.einsum("ij,ij->i", r, np.cross(de, df)) + np.einsum("ij,ij->i", dr, rate)
    bernstein = np.stack([start, start + c1 / 3, start + (2 * c1 + c2) / 3, stop])
    near = np.flatnonzero(~((bernstein > 0).all(axis=0) | (bernstein < 0).all(axis=0)))
    if not near.size:
        return near, np.zeros(0, dtype=int)
    ends = [[x[near] for x in points] for points in ends]

    def volume(s, index):
        return _volume(*(_at(x[index], y[index], s) for x, y in zip(*ends, strict=True)))

    everything = np.arange(near.size)
    # The end values come from the frames themselves, so a vertex on a plane at a frame counts in one step only.
    signs = [start[near] >= 0]
    signs += [volume(np.full(near.size, k / _PARTS), everything) >= 0 for k in range(1, _PARTS)]
    signs.append(stop[near] >= 0)
    pairs, directions = [], []
    for part, (first, last) in enumerate(pairwise(signs)):
        index = np.flatnonzero(first != last)
        if not index.size:
            continue
        low, high = (np.full(index.size, (part + k) / _PARTS) for k in (0, 1))
        for _ in range(_BISECTIONS):
            middle = (low + high) / 2
            same = (volume(middle, index) >= 0) == first[index]
            low, high = np.where(same, middle, low), np.where(same, high, middle)
        p, a, b, c = (_at(x[index], y[index], high) for x, y in zip(*ends, strict=True))
        normal = np.cross(b - a, c - a)
        size = np.einsum("ij,ij->i", normal, normal)
        weights = [
            np.einsum("ij,ij->i", np.cross(y - x, p - x), normal) >= -_EDGE * size for x, y in ((a, b), (b, c), (c, a))
        ]
        inside = np.logical_and.reduce(weights)
        pairs.append(near[index[inside]])
        directions.append(np.where(last[index[inside]], 1, -1))
    if not pairs:
        return near[:0], np.zeros(0, dtype=int)
    return np.concatenate(pairs), np.concatenate(directions)


class Crossings:
    """Net passages of every vertex through every layer, followed frame by frame."""

    def __init__(self, triangles, owners, positions):
        self.triangles, self.owners = np.asarray(triangles), np.asarray(owners)
        self.x = np.asarray(positions, dtype=float)
        self.layer = np.full(len(self.x), -1)
        self.layer[self.triangles] = self.owners[:, None]
        self.net = np.zeros((len(self.x), int(self.owners.max()) + 1), dtype=int)

    def advance(self, positions):
        """Move to the next frame; returns the vertices that are through another layer, those through their own layer,
        and the passages of this step in either direction."""
        from scipy.spatial import cKDTree

        before, after = self.x, np.asarray(positions, dtype=float)
        centers = before[self.triangles].mean(axis=1)
        reach = np.linalg.norm(before[self.triangles] - centers[:, None], axis=2).max()
        # A vertex can only meet a triangle whose center it is within reach of, plus what the two move in the step.
        motion = np.linalg.norm(after - before, axis=1).max()
        # A vertex that meets the edge between two triangles meets both, but passes the layer once.
        forth, back = (np.zeros(self.net.shape, dtype=bool) for _ in range(2))
        if motion:
            near = cKDTree(before).sparse_distance_matrix(
                cKDTree(centers), (reach + 2 * motion) * (1 + 1e-9), output_type="ndarray"
            )
            vertices, faces = near["i"], near["j"]
            keep = (self.layer[vertices] >= 0) & (self.triangles[faces] != vertices[:, None]).all(axis=1)
            vertices, faces = vertices[keep], faces[keep]
            pairs, directions = passages(before, after, self.triangles, vertices, faces)
            for passed, sign in ((forth, 1), (back, -1)):
                chosen = pairs[directions == sign]
                passed[vertices[chosen], self.owners[faces[chosen]]] = True
            self.net += forth.astype(int) - back
        self.x = after
        through = self.net != 0
        own = np.zeros(len(self.x), dtype=bool)
        cloth = np.flatnonzero(self.layer >= 0)
        own[cloth] = through[cloth, self.layer[cloth]]
        through[cloth, self.layer[cloth]] = False
        return int(through.any(axis=1).sum()), int(own.sum()), int(forth.sum() + back.sum())


def follow(triangles, owners, first, frames):
    """Vertices that are through another layer, vertices through their own, and passages since the frame before, for
    each of ``frames`` (frames, 3) when no vertex is through a layer in ``first``."""
    state = Crossings(triangles, owners, first)
    return np.array([state.advance(x) for x in frames]).reshape(-1, 3)
