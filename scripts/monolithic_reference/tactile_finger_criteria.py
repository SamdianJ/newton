# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The gates of the driven finger with a bonded pad (P14 E2F, E2); ``tactile_layer_criteria`` binds the record and calls this.

Every gate is recomputed from the stored frames and contact samples:

- ``bond``: how far the bonded vertices are from their place on the link, over the rounding of the numbers: of the
  stored frames, and of the step itself, which the solver reports before it puts them back on their place;
- ``reaction``: the published wrench of the pad on the link against the contact force on the pad, its weight and its
  rate of momentum, relative to the load (moments: load x half width of the pad);
- ``elastic``: the same wrench against the elastic force on the bonded vertices, recomputed from the stored positions,
  with their own share of contact, weight and momentum. A step puts the bonded vertices back on their place after it has
  balanced the forces, and a pad is so stiff across its thickness that the 1e-8 m this moves them in FP32 changes the
  force by up to some percent of the load. What the move that the solver reports for the step can change
  (``Finger.resolution``) is subtracted; the rest is judged;
- ``drive``: forces and torques of the three joints against that wrench, the weight and the inertia of the links (the
  torque relative to load x height of the hinge above the object);
- ``slip``: at the end of the way forth and of the way back every sample slides against the motion: the friction summed
  over the samples is the friction coefficient times the summed normal force, and all of it points along the drag;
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

GATES = ("stopped", "min_det_f", "bond", "reaction", "elastic", "drive", "slip", "stick", "penetration", "midplane")
GATE_FIELDS = frozenset(("schema", "status", "description", "max_stopped_steps", "controls", *GATES[1:]))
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
    if run.frames is None:
        return [*problems, "the record has no frames"]
    expected = frame_steps(schedule, int(recipe["frame_stride"]), published)
    if run.summary.get("status") != "HARD_FAILURE" and run.frames["step"].tolist() != expected:
        problems.append(f"{len(run.frames['step'])} frames, the stride gives {len(expected)}")
    if not all(np.isfinite(v).all() for v in run.frames.values()):
        problems.append("a frame has a non-finite value")
    if np.any(run.frames["joint_q"][0] != 0) or np.any(run.frames["joint_qd"][0] != 0):
        problems.append("the finger does not start at rest at its Model position")
    if run.topology is not None and not np.array_equal(run.frames["x"][0], run.topology["rest_positions"]):
        problems.append("the pad does not start at rest")
    wanted = {"fp32": np.float32, "fp64": np.float64}.get((run.manifest.get("arguments") or {}).get("precision"))
    if run.frames["x"].dtype != wanted:
        problems.append(f"the frames hold {run.frames['x'].dtype} positions")
    if len(run.samples) != len(run.frames["step"]) - 1:
        problems.append(f"{len(run.samples)} contact records for {len(run.frames['step']) - 1} frames after the start")
        return problems
    for step, sample, total in zip(run.frames["step"][1:], run.samples, run.frames["contact_force"][1:], strict=True):
        normal, force = sample["normal_force"], sample["force"]
        if len(normal) != len(force) or not (np.isfinite(normal).all() and np.isfinite(force).all()):
            problems.append(f"the contact record of step {step} is not finite")
        elif len(normal) and normal.min() < 0:
            problems.append(f"the contact record of step {step} has a pulling normal force of {normal.min():.3g} N")
        elif np.abs(force.sum(0) - total.sum(0)).max() > 1e-4 * max(np.abs(total).sum(), 1e-9) and _bonded(run):
            problems.append(f"the contact samples of step {step} do not add up to the published force on the pad")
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

    def reactions(self, k):
        """The wrench of the pad on the link about its center: published, from the free body and from the bonded side."""
        frames = self.run.frames
        x, contact = np.asarray(frames["x"][k], float), frames["contact_force"][k]
        load = contact + self.mass_times(self.weight - (frames["xd"][k] - frames["xd_before"][k]) / self.dt)
        arm = x - frames["body_q"][k][self.tip][:3]
        side = (load - self.gel.forces(x))[self.bonded]
        return (
            frames["wrench"][k],
            np.concatenate([load.sum(0), np.cross(arm, load).sum(0)]),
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


def friction(sample, sign, radius=None):
    """Friction and normal force summed over the samples [N], the total force on the pad [N], and the share of the
    friction that points against a motion along ``sign`` times x: on a flat top, or across a bar of the ``radius``."""
    normal, force = np.asarray(sample["normal_force"], float), np.asarray(sample["force"], float)
    tangential = np.sqrt(np.maximum((force**2).sum(1) - normal**2, 0.0))
    # Across the bar the friction has the size the normal force leaves; it points to the side of the surface normal,
    # which passes through the axis of the bar, on which the force lies.
    across = np.sqrt(np.maximum(force[:, 0] ** 2 + force[:, 2] ** 2 - normal**2, 0.0))
    lean = force[:, 0]
    if radius is not None:
        point = np.asarray(sample["point"], float)
        lean = force[:, 0] * (point[:, 2] + radius) - force[:, 2] * point[:, 0]
    against = -sign * float((np.sign(lean) * across).sum()) / max(float(tangential.sum()), 1e-300)
    return float(tangential.sum()), float(normal.sum()), force.sum(0), against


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


def evaluate_run(run, gates, spec, gel, stopped):
    """Gate results, per-phase diagnostics and gates that cannot be evaluated, of one bound run."""
    recipe, frames, results, missing = run.manifest["recipe"], run.frames, {}, {}
    schedule, finger = recipe["schedule"], Finger(run, gel, spec)
    load, height = float(schedule["load_n"]), hinge_height(recipe["finger"], finger.pad)
    wide = float(finger.pad.half.max())
    block = spec["object"]["kind"] == "block"
    middle = float(spec["object"]["half_extents_m"][2] if block else spec["object"]["radius_m"])
    # How far each step moved the bonded vertices when it put them back; a loose pad is not put back.
    moved = {row["step"]: row.get("bond_deviation_m") if _bonded(run) else 0.0 for row in run.steps}

    def judge(key, value, limit, **options):
        gate = _gate(
            value >= limit if options.get("bound") == "min" else value <= limit, float(value), limit, **options
        )
        if key not in results or _worse(gate, results[key]):
            results[key] = gate

    judge("stopped", stopped, int(gates["max_stopped_steps"]))
    judge(
        "min_det_f",
        min(float(gel.determinants(x)[1].min()) for x in frames["x"]),
        float(gates["min_det_f"]),
        bound="min",
    )
    worst = dict.fromkeys(("reaction", "elastic", "resolution", "slide", "lift", "hinge", "bond_m"), 0.0)
    for k in range(1, len(frames["step"])):
        ratio, distance = finger.bond(k)
        judge("bond", ratio, float(gates["bond"]))
        published, free, side = finger.reactions(k)
        deviation = moved.get(int(frames["step"][k]))
        if deviation is None:
            missing["elastic"] = missing["bond"] = "a published step has no bond_deviation_m"
        known = finger.resolution(k, deviation) if deviation else (0.0, 0.0)
        for name, other, slack in (("reaction", free, (0.0, 0.0)), ("elastic", side, known)):
            error = np.linalg.norm(published[:3] - other[:3]), np.linalg.norm(published[3:] - other[3:])
            worst[name] = max(worst[name], float(error[0] / load), float(error[1] / (load * wide)))
            over = max((error[0] - slack[0]) / load, (error[1] - slack[1]) / (load * wide), 0.0)
            judge(name, over, float(gates[name]))
        worst["resolution"] = max(worst["resolution"], known[0] / load, known[1] / (load * wide))
        for name, value, size in zip(("slide", "lift", "hinge"), finger.joints(k), (1.0, 1.0, height), strict=True):
            worst[name] = max(worst[name], abs(value) / (load * size))
            judge("drive", abs(value) / (load * size), float(gates["drive"]))
        worst["bond_m"] = max(worst["bond_m"], distance)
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
    mu = float(spec["friction_coefficient"])
    for phase, begin, end, sign in (("forth", held, forth, 1.0), ("back", forth, back, -1.0)):
        if end not in at:
            missing[phase] = "the way was not finished"
            continue
        tangential, normal, force, against = friction(run.samples[at[end] - 1], sign, None if block else middle)
        ratio = tangential / normal if normal > 0 else 0.0
        judge("slip", max(abs(ratio / mu - 1), 1 - against), float(gates["slip"]))
        stick = sticking(run, at[begin], at[end], ~finger.bonded)
        judge("stick", stick, float(gates["stick"]), bound="min")
        levels.append(
            {"phase": phase, "friction_ratio": ratio, "friction_against": against, "normal_force_n": normal}
            | {"force_n": force.tolist(), "stick": stick, "joint_q": frames["joint_q"][at[end]].tolist()}
        )
    for key in GATES:
        if key not in results:
            missing.setdefault(key, "not evaluated")
    return results, levels, missing
