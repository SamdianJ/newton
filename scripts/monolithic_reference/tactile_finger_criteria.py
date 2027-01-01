# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The gates of the driven finger with a bonded pad (P14 E2F, E2); ``tactile_layer_criteria`` binds the record and calls this.

Every gate is recomputed from the stored frames and contact samples:

- ``bond``: how far the bonded vertices are from their place on the link, over the rounding of the numbers: of the
  stored frames, and of the step itself, which the solver reports before it puts them back on their place;
- ``readout``: the forces of ``read_surface_field`` against the other ways out of the solver: the force and its normal
  part at every touched point against the captured contacts there, the resultant against the published forces on the
  vertices, and the wrench on the link against the published one, relative to the load (moments: load x half width of
  the pad). The gates ``reaction`` and ``slip`` use this field;
- ``geometry``: its points, normals, areas and displacements against those of the stored vertices and link, over the
  rounding of the numbers;
- ``state``: the share of the normal force on points that it calls sticking or sliding against their speed over the
  object, at the end of the hold and of both ways;
- ``reaction``: the wrench of the pad on the link against the contact force on the pad, its weight and its rate of
  momentum, relative to the load;
- ``elastic``: the same wrench against the elastic force on the bonded vertices, recomputed from the stored positions,
  with their own share of contact, weight and momentum. A step puts the bonded vertices back on their place after it has
  balanced the forces, and a pad is so stiff across its thickness that the 1e-8 m this moves them in FP32 changes the
  force by up to some percent of the load. What the move that the solver reports for the step can change
  (``Finger.resolution``) is subtracted; the rest is judged;
- ``drive``: forces and torques of the three joints against that wrench, the weight and the inertia of the links (the
  torque relative to load x height of the hinge above the object);
- ``slip``: at the end of the way forth and of the way back every point slides against the motion: the friction summed
  over the points is the friction coefficient times the summed normal force, and all of it points along the drag;
- ``stick``: before that the pad sticks on both ways: the longest part of the way on which the pressed face stays within
  ``FOLLOWS`` times what the finger moves, over the shear the pad gains on that way. A pad under dry friction that
  shears evenly has 1 or more; a face that slides from the start, or that slides backwards, has almost none;
- ``penetration``: the deepest contact sample of the stored frames over the mean thickness of the pad;
- ``midplane``: how far the pad reaches below the top of the object over half the object's height: beyond the middle of
  the object the nearest surface is that of the other side. Only a bar is lower than its pad is thick;
- ``min_det_f`` over the stored frames, and ``stopped``: steps published without convergence.

The press need not come to rest: every balance includes the inertia. How much the finger still sinks between the last two
stored frames of the hold is reported, not judged.
"""

from types import SimpleNamespace

import numpy as np

from .cloth_contact_run import _plain
from .tactile_finger_scenes import (
    GRAVITY,
    bar_mesh,
    frame_steps,
    hinge_height,
    link_box,
    pad_mesh,
    pad_of,
    phase_ends,
    scheduled_load,
    scheduled_slide,
)
from .tactile_finger_scenes import planned_steps as schedule_steps
from .tactile_layer_scenes import feature_options
from .tet_stress_criteria import _gate, _worse
from .tet_stress_scenes import lame, tet_volumes

GATES = (
    "stopped",
    "min_det_f",
    "bond",
    "readout",
    "geometry",
    "state",
    "reaction",
    "elastic",
    "drive",
    "slip",
    "stick",
)
GATES += ("penetration", "midplane")
GATE_FIELDS = frozenset(("schema", "status", "description", "max_stopped_steps", "controls", *GATES[1:]))
STICKS, SLIDES = 1, 2
"""``contact_state`` of a point whose friction is below its limit, and at it."""
POINT = np.array([2.0, 1.0, 1.0]) / np.array([3.0, 6.0, 6.0])
"""Weights of a triangle's corners in the sample point nearest the first of them."""
FOLLOWS = 0.2
"""A face that moves by less than this share of the finger's motion sticks: the friction law is smooth, so a face under
friction below the limit still creeps, at up to ``friction_velocity_scale``."""


def planned_steps(recipe, spec):
    return schedule_steps(recipe["schedule"])


# ---- binding ----------------------------------------------------------------------------------


def option_problems(reported, recipe, spec, features):
    """The options the solver reports are those the features ask for."""
    settings = recipe["solver"]
    wanted = feature_options(features, spec, stiffness=float(spec["contact_stiffness_pa_m"]))
    expected = {
        "alignment_policy": wanted.get("alignment_policy", "guard"),
        "contact_stiffness": _plain(wanted["contact_stiffness"]),
        "tet_volume_average": bool(wanted.get("tet_volume_average", False)),
        "normal_smoothing": float(settings["normal_smoothing_m"]),
        "material_model": "smith_log_stabilized",
        "friction_coefficient": float(spec["friction_coefficient"]),
        "friction_velocity_scale": float(settings["friction_velocity_scale"]),
        "newton_max_iterations": int(settings["newton_max_iterations"]),
        "linear_max_iterations": int(settings["linear_max_iterations"]),
    }
    found = dict(reported, tet_volume_average=bool(reported.get("tet_volume_average")))
    return [
        ("FEATURE_MISMATCH", f"the solver ran with {key} {found.get(key)!r}, the run asks for {value!r}")
        for key, value in expected.items()
        if found.get(key) != value
    ]


def scene_problems(topology, recipe, spec, features):
    """The recorded pad, bond, finger, object and timing are those the recipe describes."""
    if topology is None:
        return [("SCENE_MISMATCH", "the record has no topology")]
    pad, finger, gap = pad_of(recipe, spec), recipe["finger"], float(recipe["start_gap_m"])
    built = pad_mesh(pad)
    points, tets, bonded = built.points, built.tets, built.bonded
    mu, lam = lame(float(pad["young_pa"]), float(pad["poisson"]))
    checks = {}
    try:
        checks["dt"] = np.isclose(float(topology["dt"][0]), 1.0 / float(recipe["steps_per_second"]), rtol=1e-12)
        checks["start gap"] = float(topology["start_gap"][0]) == gap
        # The Model stores the vertices in FP32.
        rounding = 2 * np.finfo(np.float32).eps * np.abs(points).max()
        checks["pad mesh"] = np.abs(topology["rest_positions"] - points - [0.0, 0.0, gap]).max() <= rounding
        checks["pad tets"] = np.array_equal(topology["tet_indices"].reshape(-1, 4), tets)
        checks["pad material"] = np.allclose(topology["tet_mu"], mu, rtol=1e-6) and np.allclose(
            topology["tet_lambda"], lam, rtol=1e-6
        )
        lumps = np.repeat(float(pad["density_kg_m3"]) * tet_volumes(points, tets) / 4, 4)
        checks["pad mass"] = np.allclose(topology["particle_mass"], np.bincount(tets.ravel(), lumps), rtol=1e-6, atol=0)
        checks["bonded vertices"] = np.array_equal(topology["fixed"], bonded & bool(features.get("attachment")))
        pose = np.array([0.0, 0.0, gap + hinge_height(finger, built), 0.0, 0.0, 0.0, 1.0])
        checks["finger"] = topology["body_q"].shape == (3, 7) and np.allclose(topology["body_q"], pose, atol=1e-8)
        checks["link masses"] = np.allclose(topology["body_mass"], float(finger["link_mass_kg"]), rtol=1e-6)
        inertia = float(finger["link_inertia_kg_m2"]) * np.eye(3)
        checks["link inertia"] = np.allclose(topology["body_inertia"].reshape(-1, 3, 3), inertia, rtol=1e-6, atol=0)
        for name, unit in (("ke", "n_m"), ("kd", None)):
            slide, turn = ("slide_ke_n_m", "hinge_ke_n_m") if unit else ("slide_kd_n_s_m", "hinge_kd_n_m_s")
            gains = [float(finger[slide]), 0.0, float(finger[turn])]
            driven = [0, 2]
            checks[f"drive {name}"] = np.allclose(topology[f"target_{name}"][driven], np.take(gains, driven), rtol=1e-6)
        half, center, turn = link_box(finger, built)
        checks["link shape"] = (
            np.allclose(topology["link_scale"], half, rtol=1e-6)
            and np.allclose(topology["link_transform"][:3], center, atol=1e-8)
            and np.allclose(rotation(topology["link_transform"][3:]), turn, atol=1e-6)
        )
        place = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        if spec["object"]["kind"] == "bar":
            points, faces = bar_mesh(float(spec["object"]["radius_m"]), float(spec["object"]["half_length_m"]))
            checks["object"] = np.array_equal(topology["object_faces"], faces) and np.allclose(
                topology["object_points"], points, atol=1e-12
            )
        else:
            half = [float(v) for v in spec["object"]["half_extents_m"]]
            place[2] = -half[2]
            checks["object"] = np.allclose(topology["object_scale"], half, rtol=1e-6)
        checks["object"] &= np.allclose(topology["object_transform"], place, atol=1e-8)
    except (KeyError, ValueError, IndexError) as error:
        checks[f"topology ({type(error).__name__}: {error})"] = False
    return [("SCENE_MISMATCH", f"{name} differs from the recipe") for name, good in checks.items() if not good]


def record_problems(run, spec):
    """Missing or contradictory loads, frames or samples; the step rows are checked by the caller."""
    recipe, published, problems = run.manifest["recipe"], run.summary["published_steps"], []
    schedule = recipe["schedule"]
    if any(not 1 <= r["step"] <= schedule_steps(schedule) for r in run.steps):
        return ["a step row lies outside the schedule"]
    if any(not np.isclose(r.get("load_n", np.nan), scheduled_load(schedule, r["step"])) for r in run.steps):
        problems.append("a step row carries another load than the schedule")
    found = frame_problems(run, frame_steps(schedule, int(recipe["frame_stride"]), published))
    if run.frames is None or len(run.samples) != len(run.frames["step"]) - 1:
        return problems + found
    problems += found
    for step, sample, total in zip(run.frames["step"][1:], run.samples, run.frames["contact_force"][1:], strict=True):
        normal, force = sample["normal_force"], sample["force"]
        if len(normal) != len(force):
            problems.append(
                f"the contact record of step {step} has {len(force)} forces for {len(normal)} normal forces"
            )
        elif len(normal) and normal.min() < 0:
            problems.append(f"the contact record of step {step} has a pulling normal force of {normal.min():.3g} N")
        elif np.abs(force.sum(0) - total.sum(0)).max() > 1e-4 * max(np.abs(total).sum(), 1e-9) and _bonded(run):
            problems.append(f"the contact samples of step {step} do not add up to the published force on the pad")
    return problems


def frame_problems(run, expected):
    """Missing or contradictory frames of a scene that starts at rest, with one contact record for every later frame."""
    if run.frames is None:
        return ["the record has no frames"]
    problems, frames = [], run.frames
    if run.summary.get("status") != "HARD_FAILURE" and frames["step"].tolist() != expected:
        problems.append(f"{len(frames['step'])} frames, the stride gives {len(expected)}")
    if not all(np.isfinite(v).all() for v in frames.values()):
        problems.append("a frame has a non-finite value")
    if np.any(frames["joint_q"][0] != 0) or np.any(frames["joint_qd"][0] != 0):
        problems.append("the finger does not start at rest at its Model position")
    if run.topology is not None and not np.array_equal(frames["x"][0], run.topology["rest_positions"]):
        problems.append("the pad does not start at rest")
    wanted = {"fp32": np.float32, "fp64": np.float64}.get((run.manifest.get("arguments") or {}).get("precision"))
    if frames["x"].dtype != wanted:
        problems.append(f"the frames hold {frames['x'].dtype} positions")
    if len(run.samples) != len(frames["step"]) - 1:
        problems.append(f"{len(run.samples)} contact records for {len(frames['step']) - 1} frames after the start")
    for step, sample in zip(frames["step"][1:], run.samples, strict=False):
        found = [name for name, values in sample.items() if not np.isfinite(values).all()]
        if found:
            problems.append(f"the contact record of step {step} has a non-finite {', '.join(found)}")
    return problems


def _bonded(run):
    """Whether the pad is bonded: only then the object alone touches it."""
    return bool(run.manifest["features"].get("attachment"))


# ---- mechanics --------------------------------------------------------------------------------


def rotation(q):
    """Matrix of a quaternion (x, y, z, w) that is normalized to the precision it was stored in."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def surface_faces(tets):
    """The outward triangles of tets of positive volume that belong to one tet only."""
    faces = np.concatenate([tets[:, way] for way in ([0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3])])
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]]


def _face_codes(faces, count):
    """One number for every triangle among ``count`` vertices, the same whichever corner comes first."""
    start = np.argmin(faces, axis=1)
    a, b, c = (np.take_along_axis(faces, (start + n)[:, None] % 3, axis=1)[:, 0].astype(np.int64) for n in range(3))
    return (a * count + b) * count + c


class Finger:
    """Recompute forces of one frame from the positions, velocities and published contact forces."""

    def __init__(self, run, gel, spec):
        self.run, self.gel, self.recipe, self.t = run, gel, run.manifest["recipe"], run.topology
        self.dt = float(self.t["dt"][0])
        self.material = pad_of(self.recipe, spec)
        self.pad = pad_mesh(self.material)
        self.bonded = self.pad.bonded
        self.tip = int(self.t["tip"][0])
        self.weight = np.array([0.0, 0.0, -GRAVITY])
        self.thickness = float(self.gel.volume.sum() / (4 * self.pad.half.prod()))
        rest, pose = self.t["rest_positions"], self.t["body_q"][self.tip]
        self.offset = (rest[self.bonded] - pose[:3]) @ rotation(pose[3:])
        self.surface = _face_codes(surface_faces(self.gel.tets), len(rest))
        flat = (self.pad.points - self.pad.center) @ self.pad.turn
        self.walls = np.abs(flat[:, :2]) >= self.pad.half * (1 - 1e-6)
        self.walls = np.c_[self.walls & (flat[:, :2] > 0), self.walls & (flat[:, :2] < 0)]

    def mass_times(self, a):
        """The consistent mass matrix of the pad times one vector per vertex."""
        tets, out = self.gel.tets, np.zeros_like(a)
        share = float(self.material["density_kg_m3"]) * self.gel.volume[:, None, None] / 20
        corners = a[tets]
        np.add.at(out, tets, share * (corners + corners.sum(1, keepdims=True)))
        return out

    def bond(self, k):
        """Largest distance of a bonded vertex from its place on the link over the rounding of the stored numbers."""
        pose, x = self.run.frames["body_q"][k][self.tip], np.asarray(self.run.frames["x"][k], float)[self.bonded]
        arm = self.offset @ rotation(pose[3:]).T
        error = np.linalg.norm(x - pose[:3] - arm, axis=1)
        bound = 32 * np.finfo(np.float32).eps * (np.linalg.norm(x, axis=1) + 2 * np.linalg.norm(arm, axis=1))
        return float((error / bound).max()), float(error.max())

    def step_bond(self):
        """The largest distance the solver reports of any step over the rounding of its precision, None if one has none."""
        frames = self.run.frames
        found = [r.get("bond_deviation_m") for r in self.run.steps if r["publication_status"] != "HARD_FAILURE"]
        if not found or any(value is None for value in found):
            return None
        x = np.asarray(frames["x"], float)[:, self.bonded]
        size = np.linalg.norm(x, axis=2) + 2 * np.linalg.norm(self.offset, axis=1)
        return max(found) / (32 * np.finfo(frames["x"].dtype).eps * float(size.max()))

    def resolution(self, k, deviation):
        """The most the elastic force [N] and moment [N m] on the bonded vertices can change when every coordinate of
        each of them moves by up to ``deviation``: the forces are the gradient of an energy, so the change of their
        resultant along a rigid motion is the change of the forces under that motion of the bonded face."""
        x = np.asarray(self.run.frames["x"][k], float)
        arm = x[self.bonded] - self.run.frames["body_q"][k][self.tip][:3]
        found = []
        for axis in np.eye(3):
            for motion in (np.broadcast_to(axis, arm.shape), np.cross(axis, arm)):
                step = np.zeros_like(x)
                step[self.bonded] = motion * (1e-7 / np.abs(motion).max())
                change = self.gel.forces(x + step) - self.gel.forces(x - step)
                found.append(np.abs(change[self.bonded]).sum() * np.abs(motion).max() / 2e-7 * deviation)
        return float(np.linalg.norm(found[::2])), float(np.linalg.norm(found[1::2]))

    def field(self, k):
        """The surface field of a frame in the world [N, N m], moments about the center of the link: the normal and the
        friction force at the touched points, their resultant, and the wrench of the pad on the link."""
        sample, pose = self.run.samples[k - 1], self.run.frames["body_q"][k][self.tip]
        area = np.asarray(sample["field_area"], float)[:, None]
        # A loose pad is read in the world.
        turn, origin = (rotation(pose[3:]), np.zeros(3)) if sample["field_body"] >= 0 else (np.eye(3), pose[:3])
        wrenches = []
        for part in ("", "bond_"):
            force, moment = turn @ sample[f"field_{part}force"], turn @ sample[f"field_{part}moment"]
            wrenches.append(np.concatenate([force, moment - np.cross(origin, force)]))
        return SimpleNamespace(
            normal=area * sample["field_normal_traction"] @ turn.T,
            friction=area * sample["field_shear_traction"] @ turn.T,
            state=sample["field_contact_state"],
            contact=wrenches[0],
            bond=wrenches[1],
        )

    def readout(self, k, field):
        """The largest force [N] and moment [N m] by which the surface field differs from the captured contacts, from
        the published forces on the vertices and from the published wrench on the link."""
        frames = self.run.frames
        force = frames["contact_force"][k]
        arm = np.asarray(frames["x"][k], float) - frames["body_q"][k][self.tip][:3]
        total = np.concatenate([force.sum(0), np.cross(arm, force).sum(0)]) - field.contact
        bond = frames["wrench"][k] - field.bond
        sample = self.run.samples[k - 1]
        points = np.linalg.norm(field.normal + field.friction - sample["field_captured"], axis=1)
        normal = np.abs(np.linalg.norm(field.normal, axis=1) - sample["field_captured_normal"])
        return (
            float(np.max([*points, *normal, np.linalg.norm(total[:3]), np.linalg.norm(bond[:3])])),
            float(np.max([np.linalg.norm(total[3:]), np.linalg.norm(bond[3:])])),
        )

    def geometry(self, k):
        """The largest error of the points, displacements, normals and areas of the surface field against the stored
        vertices and link, over the rounding of these; infinite for a triangle that is not on the pad's surface."""
        sample, frames = self.run.samples[k - 1], self.run.frames
        corners = sample["field_corners"]
        if not len(corners):
            return 0.0
        if not np.isin(_face_codes(corners, len(self.t["rest_positions"])), self.surface).all():
            return np.inf
        loose, places = np.r_[np.zeros(6), 1.0], []
        x, rest = (np.asarray(a, float)[corners] for a in (frames["x"][k], self.t["rest_positions"]))
        for points, poses in ((rest, self.t["body_q"]), (x, frames["body_q"][k])):
            pose = poses[self.tip] if sample["field_body"] >= 0 else loose
            turn = rotation(pose[3:])
            places.append((POINT @ points - pose[:3]) @ turn)
        cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        size = np.linalg.norm(cross, axis=1)
        low = size / np.linalg.norm(x - x[:, [1, 2, 0]], axis=2).max(1)  # the least height of the triangle
        bound = 32 * np.finfo(np.float32).eps * (np.linalg.norm(x, axis=2).max(1) + np.linalg.norm(places[1], axis=1))
        errors = [
            np.linalg.norm(sample["field_position"] - places[1], axis=1),
            np.linalg.norm(sample["field_displacement"] - (places[1] - places[0]), axis=1) / 2,
            np.linalg.norm(sample["field_normal"] - cross / size[:, None] @ turn, axis=1) * low,
            np.abs(6 * sample["field_area"] / size - 1) * low,
        ]
        return float(np.max(errors / bound))

    def misjudged(self, k, field, chosen=slice(None), center=0.0, velocity=0.0, spin=(0.0, 0.0, 0.0)):
        """The share of the normal force of the ``chosen`` points on those whose state contradicts their speed over the
        object, which moves with ``velocity`` and turns with ``spin`` about ``center``: the friction of a step reaches its
        limit at the slip ``friction_velocity_scale`` times the time step. All of it if nothing is touched."""
        held = self.run.manifest["features"].get("friction", True)
        scale = float(self.recipe["solver"]["friction_velocity_scale"]) if held else 0.0
        corners = self.run.samples[k - 1]["field_corners"][chosen]
        point, rate = (POINT @ np.asarray(self.run.frames[name][k], float)[corners] for name in ("x", "xd"))
        slip = rate - velocity - np.cross(spin, point - center)
        normal, state = field.normal[chosen], field.state[chosen]
        size = np.linalg.norm(normal, axis=1)
        if not size.sum() > 0:
            return 1.0
        up = normal / np.maximum(size, 1e-300)[:, None]
        speed = np.linalg.norm(slip - (slip * up).sum(1, keepdims=True) * up, axis=1)
        right = np.where(state == SLIDES, speed >= 0.99 * scale, (state == STICKS) & (speed <= 1.01 * scale))
        return float(size[~right].sum() / size.sum())

    def rim(self, k, field):
        """What the four walls of the pad, where it was cut out, add to the contact of a frame: the points on them, their
        share of the normal force, that of all triangles that reach them, and the depth of the deepest sample away from
        those triangles over the thickness. A wall that folds under the pad carries a pressure the mesh does not resolve."""
        sample, pose = self.run.samples[k - 1], self.run.frames["body_q"][k][self.tip]
        corners = self.walls[sample["field_corners"]]
        side, near = corners.all(1).any(1), corners.any((1, 2))
        size = np.linalg.norm(field.normal, axis=1)
        place = np.asarray(sample["field_position"], float)
        if sample["field_body"] >= 0:
            place = place @ rotation(pose[3:]).T + pose[:3]
        inside = np.ones(len(sample["gap"]), dtype=bool)
        if len(near):  # a phase may end without contact: its gates fail, this report must not
            away = np.linalg.norm(np.asarray(sample["point"], float)[:, None] - place, axis=2)
            inside = ~near[np.argmin(away, axis=1)]
        total = max(float(size.sum()), 1e-300)
        return {
            "side_points": int(side.sum()),
            "side_share": float(size[side].sum()) / total,
            "rim_share": float(size[near].sum()) / total,
            "penetration_inside": max(-float(np.min(sample["gap"][inside], initial=0.0)), 0.0) / self.thickness,
        }

    def reactions(self, k, field):
        """The wrench of the pad on the link about its center: as read, from the free body and from the bonded side."""
        frames = self.run.frames
        x = np.asarray(frames["x"][k], float)
        body = self.mass_times(self.weight - (frames["xd"][k] - frames["xd_before"][k]) / self.dt)
        arm = x - frames["body_q"][k][self.tip][:3]
        side = (body + frames["contact_force"][k] - self.gel.forces(x))[self.bonded]
        return (
            field.bond,
            field.contact + np.concatenate([body.sum(0), np.cross(arm, body).sum(0)]),
            np.concatenate([side.sum(0), np.cross(arm[self.bonded], side).sum(0)]),
        )

    def joints(self, k):
        """What the three joints fail to carry: force along x and z [N] and torque about the hinge [N m]."""
        frames, finger, step = self.run.frames, self.recipe["finger"], int(self.run.frames["step"][k])
        mass, wrench = float(finger["link_mass_kg"]), frames["wrench"][k]
        q, qd = frames["joint_q"][k], frames["joint_qd"][k]
        rate = (qd - frames["joint_qd_before"][k]) / self.dt
        target = scheduled_slide(self.recipe["schedule"], step, self.dt)
        slide = float(finger["slide_ke_n_m"]) * (target - q[0]) - float(finger["slide_kd_n_s_m"]) * qd[0]
        turn = -float(finger["hinge_ke_n_m"]) * q[2] - float(finger["hinge_kd_n_m_s"]) * qd[2]
        # The hinge passes through the center of mass of every link.
        return (
            float(slide + wrench[0] - 3 * mass * rate[0]),
            float(wrench[2] - scheduled_load(self.recipe["schedule"], step) - 2 * mass * (GRAVITY + rate[1])),
            float(turn + wrench[4] - float(finger["link_inertia_kg_m2"]) * rate[2]),
        )


def friction(field, sign):
    """Friction and normal force summed over the points an object touches from below [N], the share of the friction
    that points against a motion along ``sign`` times x, measured along the surface touched there, and the share of the
    normal force on points that slide."""
    below = field.normal[:, 2] > 0  # a link presses a loose pad from above
    normal, force = field.normal[below], field.friction[below]
    up = normal / np.linalg.norm(normal, axis=1)[:, None]
    ahead = [1.0, 0.0, 0.0] - up[:, :1] * up
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    tangential = float(np.linalg.norm(force, axis=1).sum())
    against = -sign * float((force * ahead).sum()) / max(tangential, 1e-300)
    size = np.linalg.norm(normal, axis=1)
    return (
        tangential,
        float(size.sum()),
        against,
        float(size[field.state[below] == SLIDES].sum()) / max(float(size.sum()), 1e-300),
    )


def sticking(run, begin, end, free):
    """The longest part of the finger's way between two stored frames on which the pressed face stays in place
    (``FOLLOWS``) over the shear the pad gains from frame ``begin`` to ``end``. The face are those ``free`` vertices that
    carry more than half the contact force of the one with the largest at ``begin``."""
    x, q = np.asarray(run.frames["x"], float), run.frames["joint_q"][:, 0]
    force = np.where(free, np.linalg.norm(run.frames["contact_force"][begin], axis=1), 0.0)
    face = x[begin : end + 1, force > 0.5 * force.max(), 0].mean(1)
    q = q[begin : end + 1]
    sheared, longest = abs((q[-1] - face[-1]) - (q[0] - face[0])), 0.0
    for first in range(len(q)):
        way, later = np.abs(q[first:] - q[first]), face[first:]
        spread = np.maximum.accumulate(later) - np.minimum.accumulate(later)
        longest = max(longest, float(way[spread <= FOLLOWS * way].max(initial=0.0)))
    return longest / max(float(sheared), 1e-6)


# ---- evaluation -------------------------------------------------------------------------------


class Results(dict):
    """The worst value of every gate."""

    def judge(self, key, value, limit, bound=None):
        options = {} if bound is None else {"bound": bound}
        gate = _gate(value >= limit if bound == "min" else value <= limit, float(value), limit, **options)
        if key not in self or _worse(gate, self[key]):
            self[key] = gate


def judge_pad(finger, k, results, gates, worst, load, deviation):
    """The gates ``bond``, ``readout``, ``geometry``, ``reaction`` and ``elastic`` of one pad in frame ``k``, whose step moved
    the bonded vertices by ``deviation``; returns its surface field."""
    wide = float(finger.pad.half.max())
    ratio, distance = finger.bond(k)
    results.judge("bond", ratio, float(gates["bond"]))
    field = finger.field(k)
    error = finger.readout(k, field)
    error = float(np.max([error[0] / load, error[1] / (load * wide)]))
    results.judge("readout", error, float(gates["readout"]))
    shape = finger.geometry(k)
    results.judge("geometry", shape, float(gates["geometry"]))
    read, free, side = finger.reactions(k, field)
    known = finger.resolution(k, deviation) if deviation else (0.0, 0.0)
    found = {"readout": error, "geometry": shape, "bond_m": distance}
    found["resolution"] = max(known[0] / load, known[1] / (load * wide))
    for name, other, slack in (("reaction", free, (0.0, 0.0)), ("elastic", side, known)):
        error = np.linalg.norm(read[:3] - other[:3]), np.linalg.norm(read[3:] - other[3:])
        found[name] = float(np.max([error[0] / load, error[1] / (load * wide)]))
        over = np.max([(error[0] - slack[0]) / load, (error[1] - slack[1]) / (load * wide), 0.0])
        results.judge(name, over, float(gates[name]))
    for name, value in found.items():
        worst[name] = max(worst[name], value)
    return field


def evaluate_run(run, gates, spec, gel_of, stopped):
    """Gate results, per-phase diagnostics and gates that cannot be evaluated, of one bound run; ``gel_of`` gives the
    elastic forces of the pad from the topology."""
    gel = gel_of(run.topology)
    recipe, frames, results, missing = run.manifest["recipe"], run.frames, Results(), {}
    schedule, finger, judge = recipe["schedule"], Finger(run, gel, spec), results.judge
    load, height = float(schedule["load_n"]), hinge_height(recipe["finger"], finger.pad)
    block = spec["object"]["kind"] == "block"
    middle = float(spec["object"]["half_extents_m"][2] if block else spec["object"]["radius_m"])
    # How far each step moved the bonded vertices when it put them back; a loose pad is not put back.
    moved = {row["step"]: row.get("bond_deviation_m") if _bonded(run) else 0.0 for row in run.steps}
    judge("stopped", stopped, int(gates["max_stopped_steps"]))
    judge("min_det_f", min(float(gel.determinants(x)[1].min()) for x in frames["x"]), float(gates["min_det_f"]), "min")
    names = ("readout", "geometry", "reaction", "elastic", "resolution", "slide", "lift", "hinge", "bond_m")
    worst = dict.fromkeys(names, 0.0)
    for k in range(1, len(frames["step"])):
        deviation = moved.get(int(frames["step"][k]))
        if deviation is None:
            missing["elastic"] = missing["bond"] = "a published step has no bond_deviation_m"
        judge_pad(finger, k, results, gates, worst, load, deviation)
        for name, value, size in zip(("slide", "lift", "hinge"), finger.joints(k), (1.0, 1.0, height), strict=True):
            worst[name] = max(worst[name], abs(value) / (load * size))
            judge("drive", abs(value) / (load * size), float(gates["drive"]))
        gaps = run.samples[k - 1]["gap"]
        judge(
            "penetration", max(-float(np.min(gaps, initial=0.0)), 0.0) / finger.thickness, float(gates["penetration"])
        )
        judge("midplane", -float(frames["x"][k][:, 2].min()) / middle, float(gates["midplane"]))
    if _bonded(run):
        ratio = finger.step_bond()
        if ratio is None:
            missing["bond"] = "a published step has no bond_deviation_m"
        else:
            judge("bond", ratio, float(gates["bond"]))
    at = {int(step): k for k, step in enumerate(frames["step"])}
    _, held, forth, back = phase_ends(schedule)
    levels = [dict(worst)]
    if held in at:
        k = at[held]
        height_now, before = frames["joint_q"][k, 1], frames["joint_q"][k - 1, 1]
        sinks = float(abs(height_now - before) / abs(height_now))
        levels.append({"phase": "hold", "depth_m": float(-height_now - run.topology["start_gap"][0]), "sinks": sinks})
        field = finger.field(k)
        levels[-1] |= finger.rim(k, field)
        judge("state", finger.misjudged(k, field, field.normal[:, 2] > 0), float(gates["state"]))
    mu = float(spec["friction_coefficient"])
    for phase, begin, end, sign in (("forth", held, forth, 1.0), ("back", forth, back, -1.0)):
        if end not in at:
            missing[phase] = "the way was not finished"
            continue
        field = finger.field(at[end])
        tangential, normal, against, sliding = friction(field, sign)
        ratio = tangential / normal if normal > 0 else 0.0
        judge("slip", np.max([abs(ratio / mu - 1), 1 - against]), float(gates["slip"]))
        judge("state", finger.misjudged(at[end], field, field.normal[:, 2] > 0), float(gates["state"]))
        stick = sticking(run, at[begin], at[end], ~finger.bonded)
        judge("stick", stick, float(gates["stick"]), "min")
        levels.append(
            {"phase": phase, "friction_ratio": ratio, "friction_against": against, "normal_force_n": normal}
            | {"force_n": field.contact[:3].tolist(), "stick": stick, "joint_q": frames["joint_q"][at[end]].tolist()}
            | {"sliding": sliding}
            | finger.rim(at[end], field)
        )
    for key in GATES:
        if key not in results:
            missing.setdefault(key, "not evaluated")
    return results, levels, missing
