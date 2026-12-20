# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Monolithic's rigid drop scenes of the E2E E4: build them and measure their trajectories.

The scenes live in ``fixtures/rigid_drop_scenes_v1.json``. The measures here use their own geometry and
never the solver's contact queries: each body is a union of convex parts (planes of a polytope, or a point
or segment core with a radius), its surface is sampled every ``PITCH``, and the depth of a contact pair is
the deepest sample of either body inside the other. For a part union the depth is the largest over the
parts, a lower bound of the depth in the union: in the inner corner of the L bracket it can read 16.6 mm
where the depth in the bracket is 23.4 mm, a place where no body crosses a plate.
"""

import json
from pathlib import Path

import numpy as np
import warp as wp
from newton.solvers.experimental.monolithic import SolverMonolithic, build_smooth_sdf

import newton

FIXTURE = Path(__file__).with_name("fixtures") / "rigid_drop_scenes_v1.json"
#: Surface sample spacing of the depth measure [m].
PITCH = 1e-3
#: Face sample spacing of static bodies [m]; their edges keep ``PITCH``. A static face pressed into a body is
#: seen by that body's own samples, an edge or corner by the edge samples.
STATIC_FACE_PITCH = 5e-3


def load(path=FIXTURE):
    return json.loads(Path(path).read_bytes())


def prism_mesh(sides, radius, half_height):
    """A regular ``sides``-gon of circumradius ``radius`` in the xy plane, vertex 0 on +x, extruded over
    ``[-half_height, half_height]`` along z; outward triangles."""
    angles = 2 * np.pi * np.arange(sides) / sides
    ring = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    vertices = np.vstack([np.c_[ring, np.full(sides, -half_height)], np.c_[ring, np.full(sides, half_height)]])
    triangles = []
    for k in range(sides):
        j = (k + 1) % sides
        triangles += [(k, j, sides + j), (k, sides + j, sides + k)]
    for k in range(1, sides - 1):
        triangles += [(0, k + 1, k), (sides, sides + k, sides + k + 1)]
    return vertices, np.array(triangles, dtype=np.int32)


def box_mesh(half_extents):
    """The box as twelve outward triangles."""
    h = np.asarray(half_extents, dtype=float)
    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * h
    triangles = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1)]
    triangles += [(2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return vertices, np.array(triangles, dtype=np.int32)


def _split(vertices, triangles):
    """One midpoint subdivision: every triangle into four, shared edge midpoints merged."""
    points, middle, out = list(vertices), {}, []

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in middle:
            middle[key] = len(points)
            points.append(0.5 * (vertices[a] + vertices[b]))
        return middle[key]

    for a, b, c in triangles:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return np.array(points), np.array(out, dtype=np.int64)


def subdivide(vertices, triangles, max_edge):
    """Split every triangle into four at its edge midpoints until no edge exceeds ``max_edge``; same surface."""
    vertices, triangles = np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=np.int64)
    while np.linalg.norm(vertices[triangles[:, [1, 2, 0]]] - vertices[triangles], axis=2).max() > max_edge:
        vertices, triangles = _split(vertices, triangles)
    return vertices, triangles.astype(np.int32)


def shape_mesh(shape, meshes):
    """The triangle mesh of a box, prism or mesh shape in its body frame."""
    if shape["kind"] == "box":
        return box_mesh(shape["half_extents"])
    if shape["kind"] == "prism":
        return prism_mesh(shape["sides"], shape["radius"], shape["half_height"])
    if shape["kind"] == "mesh":
        mesh = meshes[shape["mesh"]]
        return np.asarray(mesh["vertices"], dtype=float), np.asarray(mesh["triangles"], dtype=np.int32)
    raise ValueError(f"No triangle mesh for a {shape['kind']} shape")


def centroid(shape, meshes):
    """Center of mass of a uniform shape in its body frame [m]: zero for the symmetric primitives, the
    volume centroid of a mesh from its signed tetrahedra."""
    if shape["kind"] != "mesh":
        return np.zeros(3)
    vertices, triangles = shape_mesh(shape, meshes)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    return (volume[:, None] * (a + b + c) / 4.0).sum(axis=0) / volume.sum()


def volume(shape, meshes):
    """Volume of a shape [m^3], from its own geometry: analytic for box, ball and capsule, from the signed
    tetrahedra of the triangle mesh for prisms and meshes."""
    if shape["kind"] == "box":
        return float(np.prod(np.asarray(shape["half_extents"], dtype=float)) * 8.0)
    if shape["kind"] == "ball":
        return float(4.0 / 3.0 * np.pi * shape["radius"] ** 3)
    if shape["kind"] == "capsule":
        r, h = shape["radius"], shape["half_height"]
        return float(np.pi * r * r * 2.0 * h + 4.0 / 3.0 * np.pi * r**3)
    vertices, triangles = shape_mesh(shape, meshes)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def inertia(shape, meshes, density):
    """Inertia tensor about the center of mass in the body frame [kg m^2] of a uniform shape: analytic for
    box, ball and capsule (cylinder and two hemispheres), integrated over signed tetrahedra for prisms and
    meshes."""
    kind = shape["kind"]
    if kind == "box":
        a, b, c = (2.0 * h for h in shape["half_extents"])
        m = density * a * b * c
        return m / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
    if kind == "ball":
        r = shape["radius"]
        m = density * 4.0 / 3.0 * np.pi * r**3
        return 0.4 * m * r * r * np.eye(3)
    if kind == "capsule":
        r, height = shape["radius"], 2.0 * shape["half_height"]
        cylinder = density * np.pi * r * r * height
        spheres = density * 4.0 / 3.0 * np.pi * r**3
        # Each hemisphere about its own center plus its offset h/2 + 3 r / 8, summed over both.
        side = cylinder * (r * r / 4.0 + height * height / 12.0) + spheres * (
            83.0 / 320.0 * r * r + (height / 2.0 + 3.0 * r / 8.0) ** 2
        )
        return np.diag([side, side, (0.5 * cylinder + 0.4 * spheres) * r * r])
    vertices, triangles = shape_mesh(shape, meshes)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    volume6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    # Second moment of each tetrahedron (origin, a, b, c): V / 20 (sum x x^T + (sum x)(sum x)^T).
    s = a + b + c
    second = (volume6 / 120.0)[:, None, None] * (
        np.einsum("ni,nj->nij", a, a)
        + np.einsum("ni,nj->nij", b, b)
        + np.einsum("ni,nj->nij", c, c)
        + np.einsum("ni,nj->nij", s, s)
    )
    moment = density * second.sum(axis=0)
    mass = density * volume6.sum() / 6.0
    center = centroid(shape, meshes)
    about_origin = np.trace(moment) * np.eye(3) - moment
    return about_origin - mass * (center @ center * np.eye(3) - np.outer(center, center))


def setup(scene, policy, precision, device, refine=0.0, fixture=None):
    """Everything that defines a run, bound to its trajectory."""
    fixture = load() if fixture is None else fixture
    if scene not in fixture["scenes"]:
        raise ValueError(f"Unknown scene {scene!r}")
    if policy not in ("guard", "mask"):
        raise ValueError(f"Unknown alignment policy {policy!r}")
    return {
        "scene": scene,
        "spec": fixture["scenes"][scene],
        "settings": fixture["settings"],
        "policy": policy,
        "precision": precision,
        "device": device,
        "refine": float(refine),
        "use_cuda_graph": device.startswith("cuda"),
    }


def build(config, fixture=None):
    """The Model and SolverMonolithic of a run: dynamic bodies on free joints with their shape at the body
    origin, static bodies on the world, boxes, balls and capsules analytic, prisms and meshes (and refined
    dynamic boxes) as texture SDF meshes, which need CUDA."""
    fixture = load() if fixture is None else fixture
    spec, settings = config["spec"], config["settings"]
    builder = newton.ModelBuilder(gravity=tuple(float(g) for g in spec["gravity"]))

    def cfg(density=0.0):
        return builder.ShapeConfig(density=density, margin=0.0, mu=spec["mu"], has_particle_collision=False)

    if spec["ground"]:
        builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=cfg(), label="ground")
    need_sdf = False
    for b in spec["bodies"]:
        pose = wp.transform(wp.vec3(*b["pos"]), wp.quat(*b["quat"]))
        if b["static"]:
            body, xform, c = -1, pose, cfg()
        else:
            body = builder.add_link(xform=pose, label=b["id"])
            joint = builder.add_joint_free(body, label=f"{b['id']}_free")
            builder.add_articulation([joint])
            start = builder.joint_qd_start[joint]
            builder.joint_qd[start : start + 6] = [*map(float, b["lin_vel"]), *map(float, b["ang_vel"])]
            xform, c = wp.transform_identity(), cfg(b["density"])
        s = b["shape"]
        refine = config["refine"] > 0 and not b["static"] and s["kind"] in ("box", "prism", "mesh")
        if s["kind"] == "box" and not refine:
            hx, hy, hz = s["half_extents"]
            builder.add_shape_box(body, xform=xform, hx=hx, hy=hy, hz=hz, cfg=c, label=b["id"])
        elif s["kind"] == "ball":
            builder.add_shape_sphere(body, xform=xform, radius=s["radius"], cfg=c, label=b["id"])
        elif s["kind"] == "capsule":
            builder.add_shape_capsule(
                body, xform=xform, radius=s["radius"], half_height=s["half_height"], cfg=c, label=b["id"]
            )
        elif s["kind"] in ("box", "prism", "mesh"):
            if not wp.get_device(config["device"]).is_cuda:
                raise ValueError(f"{config['scene']}/{b['id']}: mesh shapes need a CUDA texture SDF")
            vertices, triangles = shape_mesh(s, fixture["meshes"])
            if refine:
                vertices, triangles = subdivide(vertices, triangles, config["refine"])
            points = np.asarray(vertices, dtype=np.float32)
            extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
            mesh = newton.Mesh(points, np.asarray(triangles, dtype=np.int32).reshape(-1))
            mesh.build_sdf(
                device=config["device"],
                max_resolution=settings["sdf_max_resolution"],
                margin=0.1 * extent,
                narrow_band_range=(-0.25 * extent, 0.25 * extent),
                texture_format="float32",
                sign_method="winding",
            )
            need_sdf = True
            builder.add_shape_mesh(body, xform=xform, mesh=mesh, cfg=c, label=b["id"])
        else:
            raise ValueError(f"{config['scene']}/{b['id']}: unsupported shape {s['kind']!r}")
    model = builder.finalize(device=config["device"])
    options = {
        "friction_velocity_scale": settings["friction_velocity_scale"],
        "contact_stiffness": settings["contact_stiffness"],
        "friction_coefficient": spec["mu"],
        "publish_policy": settings["publish_policy"],
        "alignment_policy": config["policy"],
        "newton_max_iterations": settings["newton_max_iterations"],
        "precision": SolverMonolithic.Precision(config["precision"]),
        "pcg_mode": SolverMonolithic.PCGMode.PRODUCTION,
        "use_cuda_graph": config["use_cuda_graph"],
    }
    if need_sdf:
        options["smooth_sdf"] = build_smooth_sdf(model)
    return model, SolverMonolithic(model, **options)


def _sphere_points(radius, pitch):
    count = max(8, int(np.ceil(4 * np.pi * radius * radius / (pitch * pitch))))
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    phi = np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z * z)
    return radius * np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _triangle_points(vertices, triangles, pitch, edge_pitch=None):
    """Points on the triangles every ``pitch``, and along their edges every ``edge_pitch`` when given."""
    out = []
    corners = np.asarray(vertices, dtype=float)[np.asarray(triangles)]
    if edge_pitch is not None:
        for a, b in (pair for tri in corners for pair in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / edge_pitch)))
            out.append(a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a))
    for a, b, c in corners:
        n = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / pitch)))
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        u, v = i[keep] / n, j[keep] / n
        out.append(a + u[:, None] * (b - a) + v[:, None] * (c - a))
    return np.unique(np.round(np.concatenate(out), 12), axis=0)


def _planes(vertices, triangles):
    """Outward unit normals and offsets of a convex mesh's faces, one per distinct plane."""
    v = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles)
    normal = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    offset = np.sum(normal * v[t[:, 0]], axis=1)
    planes = np.unique(np.round(np.c_[normal, offset], 12), axis=0)
    return planes[:, :3], planes[:, 3]


class Body:
    """One scene body in its own frame: convex parts, surface samples and its thinnest half thickness."""

    def __init__(self, spec, meshes, pitch=PITCH):
        s = spec["shape"]
        self.id, self.static = spec["id"], spec["static"]
        self.parts = []
        face, edge = (STATIC_FACE_PITCH, pitch) if self.static else (pitch, None)
        if s["kind"] in ("box", "prism"):
            vertices, triangles = shape_mesh(s, meshes)
            self.parts.append(("poly", *_planes(vertices, triangles)))
            self.samples = _triangle_points(vertices, triangles, face, edge)
            half = (
                min(s["half_extents"])
                if s["kind"] == "box"
                else min(s["half_height"], s["radius"] * np.cos(np.pi / s["sides"]))
            )
        elif s["kind"] == "mesh":
            vertices, triangles = shape_mesh(s, meshes)
            self.samples = _triangle_points(vertices, triangles, face, edge)
            half = np.inf
            for part in meshes[s["mesh"]]["parts"]:
                if part["kind"] != "box":
                    raise ValueError(f"{self.id}: mesh parts must be boxes")
                v, t = box_mesh(part["half_extents"])
                self.parts.append(("poly", *_planes(v + np.asarray(part["center"]), t)))
                half = min(half, *part["half_extents"])
        elif s["kind"] == "ball":
            self.parts.append(("round", np.zeros(3), np.zeros(3), s["radius"]))
            self.samples = _sphere_points(s["radius"], pitch)
            half = s["radius"]
        elif s["kind"] == "capsule":
            r, h = s["radius"], s["half_height"]
            self.parts.append(("round", np.array([0.0, 0.0, -h]), np.array([0.0, 0.0, h]), r))
            ring = _sphere_points(r, pitch)
            n = max(1, int(np.ceil(2 * h / pitch)))
            count = max(8, int(np.ceil(2 * np.pi * r / pitch)))
            angle = 2 * np.pi * np.arange(count) / count
            z = np.linspace(-h, h, n + 1)
            side = np.stack(
                [
                    np.repeat(r * np.cos(angle)[None], n + 1, 0),
                    np.repeat(r * np.sin(angle)[None], n + 1, 0),
                    np.repeat(z[:, None], count, 1),
                ],
                axis=2,
            ).reshape(-1, 3)
            caps = ring + np.where(ring[:, 2:3] >= 0, [0.0, 0.0, h], [0.0, 0.0, -h])
            self.samples = np.vstack([side, caps])
            half = r
        else:
            raise ValueError(f"{self.id}: unsupported shape {s['kind']!r}")
        self.half_thickness = float(half)
        #: Center of mass in the body frame [m], and the distance of the farthest surface sample from it [m].
        self.center = centroid(s, meshes)
        # Round shapes analytically: their sampled caps miss the farthest point by up to a few micrometres.
        if s["kind"] == "capsule":
            self.radius = float(s["half_height"] + s["radius"])
        elif s["kind"] == "ball":
            self.radius = float(s["radius"])
        else:
            self.radius = float(np.linalg.norm(self.samples - self.center, axis=1).max())

    def depth(self, points):
        """Depth of world-frame points expressed in this body's frame inside the body (0 outside)."""
        best = np.zeros(len(points))
        for part in self.parts:
            if part[0] == "poly":
                _, normal, offset = part
                d = np.min(offset[None] - points @ normal.T, axis=1)
            else:
                _, a, b, r = part
                ab = b - a
                t = np.zeros(len(points)) if not ab.any() else np.clip((points - a) @ ab / (ab @ ab), 0.0, 1.0)
                d = r - np.linalg.norm(points - (a + t[:, None] * ab), axis=1)
            best = np.maximum(best, d)
        return best


def rotation(q):
    """Rotation matrix of an xyzw quaternion (normalized)."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Geometry:
    """The scene's bodies, ground and contact pairs for the depth measure."""

    def __init__(self, config, fixture=None):
        fixture = load() if fixture is None else fixture
        spec = config["spec"]
        self.bodies = [Body(b, fixture["meshes"]) for b in spec["bodies"]]
        self.ground = bool(spec["ground"])
        self.pairs = []
        for i, a in enumerate(self.bodies):
            if self.ground and not a.static:
                self.pairs.append((f"{a.id}-ground", i, None, a.half_thickness))
            for j in range(i + 1, len(self.bodies)):
                b = self.bodies[j]
                if not (a.static and b.static):
                    self.pairs.append((f"{a.id}-{b.id}", i, j, min(a.half_thickness, b.half_thickness)))

    def depths(self, origins, quaternions):
        """Depth of every contact pair [m] for body origin positions and xyzw orientations, in body order."""
        frames = [(np.asarray(p, dtype=float), rotation(q)) for p, q in zip(origins, quaternions, strict=True)]
        world = [p + body.samples @ r.T for body, (p, r) in zip(self.bodies, frames, strict=True)]
        out = {}
        for name, i, j, _ in self.pairs:
            if j is None:
                depth = float(max(0.0, -world[i][:, 2].min()))
            else:
                (pi, ri), (pj, rj) = frames[i], frames[j]
                depth = max(
                    float(self.bodies[j].depth((world[i] - pj) @ rj).max()),
                    float(self.bodies[i].depth((world[j] - pi) @ ri).max()),
                    0.0,
                )
            if not np.isfinite(depth):
                raise ValueError(f"Non-finite depth of {name}")
            out[name] = depth
        return out

    def passage_limits(self):
        """Pairs of bodies with the scene body indices and the relative surface motion per step at which one
        could pass through the other between two published frames unseen [m]. A pair may overlap by up to
        the thinner half thickness at both frames without failing the crossing check, on opposite faces of
        the other body, so a passage needs only 2 (hA + hB) - 2 min(hA, hB) = 2 max(hA, hB); less two
        sample pitches for the sampled depths. The ground is a half-space and cannot be passed through."""
        return {
            name: (i, j, 2.0 * max(self.bodies[i].half_thickness, self.bodies[j].half_thickness) - 2.0 * PITCH)
            for name, i, j, _ in self.pairs
            if j is not None
        }

    def motions(self, previous, current):
        """Bound on each scene body's largest surface-point motion between two poses, ``|dc| + theta r`` [m]:
        ``previous`` and ``current`` are (centers of mass, xyzw quaternions) of the dynamic bodies in order;
        static bodies do not move."""
        (p0, q0), (p1, q1) = previous, current
        out, k = [], 0
        for body in self.bodies:
            if body.static:
                out.append(0.0)
                continue
            a, b = np.asarray(q0[k], dtype=float), np.asarray(q1[k], dtype=float)
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            w = float(a @ b)
            v = a[3] * b[:3] - b[3] * a[:3] - np.cross(a[:3], b[:3])
            theta = 2.0 * np.arctan2(np.linalg.norm(v), abs(w))
            move = np.linalg.norm(np.asarray(p1[k], dtype=float) - np.asarray(p0[k], dtype=float))
            out.append(float(move + theta * body.radius))
            k += 1
        return out

    def separations(self, origins, quaternions):
        """Bounding-sphere gap of every pair of bodies [m]: the distance between their centers of mass less
        both radii. Bodies whose gaps at both ends of a step exceed their summed motion did not meet."""
        centers = [
            np.asarray(p, dtype=float) + rotation(q) @ body.center
            for body, p, q in zip(self.bodies, origins, quaternions, strict=True)
        ]
        return {
            name: float(np.linalg.norm(centers[i] - centers[j]) - self.bodies[i].radius - self.bodies[j].radius)
            for name, i, j, _ in self.pairs
            if j is not None
        }

    def limits(self):
        """Depth at which a pair counts as a crossing: the thinner body's half thickness [m]."""
        return {name: limit for name, _, _, limit in self.pairs}
