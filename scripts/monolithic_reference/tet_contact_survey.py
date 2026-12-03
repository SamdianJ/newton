# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Host FP64 geometric survey of P9e recipes: samples, tet-tet candidates, pre-compressed pairs, capacity.

    python -m scripts.monolithic_reference.tet_contact_survey --recipe <json> [--recipe ...] \\
        --method <json> [--output <json>]

For each recipe the Model is built on the CPU (no solver) and surveyed in two states:

- ``initial``: the recipe positions;
- ``packed``: a rest estimate for scenes with a ground plane, each body lowered along -z
  (in order of height) until it rests 0.5 eps above the body below it or touches the
  ground with its particle radius. Horizontal settling is not modelled. E2 (plates, no
  ground) has no packed estimate.

Counts use the judge's distance functions (``tet_contact_criteria``):

- samples: P1Q3 samples per body (3 per boundary triangle);
- query candidates: (sample, triangle of another body) pairs whose triangle bounding box,
  inflated by eps + padding, contains the sample (the PR3a hash-grid query semantics);
- distance candidates: the subset within eps + padding by exact point-triangle distance;
- contacts: (sample, other body) pairs within eps + padding (one contact each, K3);
- pre-compressed: samples with 0 <= d < eps, i.e. -eps <= g < 0 for the gap g = d - eps
  (PRD decision 3 diagnostic); inside: d < 0 (must be 0 initially).

The capacity suggestion is max(K3 default, 4 x the largest query-candidate count), where
the K3 default is min(2^20, max(64, 16 x samples)).
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .cloth_contact_run import write_json
from .tet_contact_criteria import (
    _aabb,
    _overlap,
    closest_point_triangle,
    make_bodies,
    sample_distances,
    strict_intersections,
)
from .tet_contact_scenes import build_model, load_method, load_recipe

SURVEY_SCENES = {"stack": "E1", "plates": "E2", "bin": "E3"}


def topology_of(model, info):
    return {
        "particle_ranges": np.asarray(info["particle_ranges"], dtype=np.int64),
        "tet_ranges": np.asarray(info["tet_ranges"], dtype=np.int64),
        "rest_positions": model.particle_q.numpy().astype(float),
        "tet_indices": model.tet_indices.numpy().astype(np.int64),
    }


def packed_positions(x, bodies, recipe, eps):
    """Lower each body along -z, lowest first, onto the ground or a body below (0.5 eps apart)."""
    ground = recipe["ground"]
    if ground is None:
        return None
    x = x.copy()
    radius = float(recipe["particle_radius_m"]) + float(recipe["shape_margin_m"])
    order = sorted(range(len(bodies)), key=lambda i: x[bodies[i].particles, 2].min())
    placed = []
    for i in order:
        p = x[bodies[i].particles]
        lo, hi = p.min(axis=0), p.max(axis=0)
        drop = lo[2] - float(ground["height_m"]) - radius
        for j in placed:
            q = x[bodies[j].particles]
            qlo, qhi = q.min(axis=0), q.max(axis=0)
            if np.all(lo[:2] < qhi[:2]) and np.all(qlo[:2] < hi[:2]):
                drop = min(drop, lo[2] - qhi[2] - 0.5 * eps)
        x[bodies[i].particles, 2] -= max(drop, 0.0)
        placed.append(i)
    return x


def query_candidates(src, dst, x, reach):
    """(sample, triangle) pairs whose triangle box inflated by ``reach`` contains the sample; exact-distance subset."""
    samples, tb = src.samples(x), dst.tri_points(x)
    lo, hi = tb.min(axis=1), tb.max(axis=1)
    near = np.flatnonzero(_overlap(samples, samples, *_aabb(tb), pad=reach))
    query = within = 0
    for start in range(0, len(near), 512):
        p = samples[near[start : start + 512]]
        mask = _overlap(p[:, None], p[:, None], lo[None], hi[None], pad=reach)
        r, c = np.nonzero(mask)
        query += len(r)
        if len(r):
            closest, _ = closest_point_triangle(p[r], tb[c, 0], tb[c, 1], tb[c, 2])
            within += int(np.count_nonzero(np.linalg.norm(p[r] - closest, axis=1) <= reach))
    return query, within


def survey_state(x, bodies, eps, padding):
    reach = eps + padding
    result = {
        "samples_per_body": [int(len(b.sample_weight)) for b in bodies],
        "query_candidates": 0,
        "distance_candidates": 0,
        "contacts": 0,
        "pre_compressed_samples": 0,
        "inside_samples": 0,
        "strict_intersections": 0,
        "min_signed_distance_m": None,
        "pairs": {},
    }
    smallest = np.inf
    for i, j in itertools.combinations(range(len(bodies)), 2):
        a, b = bodies[i], bodies[j]
        entry = {"query_candidates": 0, "distance_candidates": 0, "contacts": 0, "pre_compressed": 0, "inside": 0}
        entry["strict_intersections"] = int(len(strict_intersections(a, b, x)[0]))
        for src, dst in ((a, b), (b, a)):
            q, w = query_candidates(src, dst, x, reach)
            entry["query_candidates"] += q
            entry["distance_candidates"] += w
            _, d, _, _, inside, _ = sample_distances(src, dst, x, reach)
            if len(d):
                smallest = min(smallest, float(d.min()))
                entry["contacts"] += int(np.count_nonzero(d <= reach))
                entry["pre_compressed"] += int(np.count_nonzero((d >= 0) & (d < eps)))
                entry["inside"] += int(inside.sum())
        if any(entry.values()):
            result["pairs"][f"{i}-{j}"] = entry
        result["query_candidates"] += entry["query_candidates"]
        result["distance_candidates"] += entry["distance_candidates"]
        result["contacts"] += entry["contacts"]
        result["pre_compressed_samples"] += entry["pre_compressed"]
        result["inside_samples"] += entry["inside"]
        result["strict_intersections"] += entry["strict_intersections"]
    result["min_signed_distance_m"] = None if not np.isfinite(smallest) else smallest
    return result


def survey(recipe, method, *, scene=None):
    config = method["tet_contact"]
    eps = float(config["thickness"])
    padding = float(config.get("candidate_padding", eps))
    scene = scene or SURVEY_SCENES.get(recipe["kind"])
    if scene is None:
        raise ValueError("Survey single-body recipes per object is meaningless: they have no tet-tet pairs")
    model, info = build_model(recipe, scene)
    bodies = make_bodies(topology_of(model, info))
    x = model.particle_q.numpy().astype(float)
    samples = sum(len(b.sample_weight) for b in bodies)
    states = {"initial": survey_state(x, bodies, eps, padding)}
    packed = packed_positions(x, bodies, recipe, eps)
    states["packed"] = (
        survey_state(packed, bodies, eps, padding)
        if packed is not None
        else {"status": "NOT_AVAILABLE", "reason": "no ground plane: rest packing along gravity is undefined"}
    )
    peak = max(s["query_candidates"] for s in states.values() if "query_candidates" in s)
    default = min(1 << 20, max(64, 16 * samples))
    return {
        "scene": scene,
        "recipe_status": recipe["status"],
        "eps_m": eps,
        "padding_m": padding,
        "bodies": [b["asset"] for b in info["bodies"]],
        "samples_total": samples,
        "states": states,
        "capacity": {
            "k3_default": default,
            "peak_query_candidates": peak,
            "suggested_candidate_capacity": max(default, 4 * peak),
            "rule": "max(K3 default min(2^20, max(64, 16 samples)), 4 x peak query candidates of the surveyed states)",
            "scope": "initial and packed (vertical rest estimate) states only; dynamic peaks (impacts, E2 compression, "
            "horizontal settling) are not surveyed",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", type=Path, action="append", required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    method = load_method(args.method)
    report = {"method_file": str(args.method), "recipes": {}}
    for path in args.recipe:
        report["recipes"][path.name] = survey(load_recipe(path), method)
    if args.output is not None:
        write_json(args.output, report)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
