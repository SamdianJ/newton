# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The gates of two fingers that grip, lift and lose a block (P14 E3); ``tactile_layer_criteria`` binds the record and calls this.

``bond``, ``readout``, ``geometry``, ``reaction`` and ``elastic`` are those of ``tactile_finger_criteria``, for each of the
two pads, and so is ``state``, at the end of the hold, of the rest and of the pull.
Forces are relative to the grip, the force the drives of the slides exert at their targets, and moments to grip x half
width of a pad. The other gates:

- ``drive``: forces and torques of the five joints against the wrenches of the pads, the weight and the inertia of the
  links (the torque of a hinge relative to grip x its height above the pressed face);
- ``weight``: the balance of the block: its weight, the pulling force and its inertia against the published contact wrench,
  and, once it is off the table, against what the surface fields of the two pads say they exert;
- ``creep``: how far [m] the block moves or turns over the pressed faces from the end of the hold to the end of the rest:
  while it is lifted, and held up. The friction law lets a held block slide slowly; what it predicts for the friction
  at the end of the rest is reported beside it;
- ``onset``: the pulling force when the block starts to slide, against the limit of the friction beside the weight. The
  block slides once it moves faster than half the speed of the stage: before, it only follows the shear of the pads;
- ``slip``: at the end the friction summed over the points of both pads is the friction coefficient times the summed
  normal force, and all of it points along the motion of the block over the fingers;
- ``penetration``: the deepest contact sample of the stored frames over the thickness of a pad;
- ``min_det_f`` over the stored frames, and ``stopped``: steps published without convergence.
"""

from types import SimpleNamespace

import numpy as np

from .cloth_contact_run import _plain
from .tactile_finger_criteria import Finger, Results, frame_problems, judge_pad, rotation
from .tactile_finger_scenes import GRAVITY, link_box, pad_mesh
from .tactile_grip_scenes import (
    JOINTS,
    SIDES,
    frame_steps,
    grip_links,
    grip_options,
    pad_place,
    pad_turn,
    phase_ends,
    pull_force,
    stage,
    targets,
)
from .tactile_grip_scenes import planned_steps as schedule_steps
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
    "weight",
    "creep",
)
GATES += ("onset", "slip", "penetration")
GATE_FIELDS = frozenset(("schema", "status", "description", "max_stopped_steps", "controls", *GATES[1:]))


def planned_steps(recipe, spec):
    return schedule_steps(recipe["schedule"])


def grip_force(recipe):
    """What the drive of a slide exerts [N] when the pad stays where it first touches the block."""
    reach = float(recipe["schedule"]["close_m"]) - float(recipe["start_gap_m"])
    return float(recipe["finger"]["slide_ke_n_m"]) * reach


# ---- binding ----------------------------------------------------------------------------------


def option_problems(reported, recipe, spec, features):
    """The options the solver reports are those the features ask for."""
    settings, held = recipe["solver"], bool(features.get("friction"))
    wanted = grip_options(features, spec, float(spec["contact_stiffness_pa_m"]))
    expected = {
        "alignment_policy": wanted.get("alignment_policy", "guard"),
        "contact_stiffness": _plain(wanted["contact_stiffness"]),
        "tet_volume_average": bool(wanted.get("tet_volume_average", False)),
        "normal_smoothing": float(settings["normal_smoothing_m"]),
        "material_model": "smith_log_stabilized",
        "friction_coefficient": float(spec["friction_coefficient"]) if held else 0.0,
        "friction_velocity_scale": float(settings["friction_velocity_scale"]) if held else 0.0,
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
    """The recorded pads, bonds, fingers, block, table and timing are those the recipe describes."""
    if topology is None:
        return [("SCENE_MISMATCH", "the record has no topology")]
    pad, finger, checks = recipe["pad"], recipe["finger"], {}
    built, links = pad_mesh(pad), None
    count, wide = len(built.points), np.array(recipe["table_half_extents_m"], float)
    mu, lam = lame(float(pad["young_pa"]), float(pad["poisson"]))
    block, half = recipe["block"], np.array(recipe["block"]["half_extents_m"], float)
    try:
        checks["dt"] = np.isclose(float(topology["dt"][0]), 1.0 / float(recipe["steps_per_second"]), rtol=1e-12)
        points = np.concatenate([built.points @ pad_turn(s).T + pad_place(recipe, s) for s in SIDES.values()])
        # The Model stores the vertices in FP32.
        rounding = 4 * np.finfo(np.float32).eps * np.abs(points).max()
        checks["pad meshes"] = np.abs(topology["rest_positions"] - points).max() <= rounding
        tets = np.concatenate([built.tets + k * count for k in range(len(SIDES))])
        checks["pad tets"] = np.array_equal(topology["tet_indices"].reshape(-1, 4), tets)
        checks["pad material"] = np.allclose(topology["tet_mu"], mu, rtol=1e-6) and np.allclose(
            topology["tet_lambda"], lam, rtol=1e-6
        )
        lumps = np.repeat(float(pad["density_kg_m3"]) * tet_volumes(built.points, built.tets) / 4, 4)
        mass = np.tile(np.bincount(built.tets.ravel(), lumps), len(SIDES))
        checks["pad mass"] = np.allclose(topology["particle_mass"], mass, rtol=1e-6, atol=0)
        bonded = np.tile(built.bonded, len(SIDES)) & bool(features.get("attachment"))
        checks["bonded vertices"] = np.array_equal(topology["fixed"], bonded)
        links = grip_links(recipe, built)
        places = np.array([place for _, place, _, _ in links] + [[0.0, 0.0, half[2]]])
        poses = np.concatenate([places, np.tile([0.0, 0.0, 0.0, 1.0], (len(places), 1))], axis=1)
        checks["fingers and block"] = topology["body_q"].shape == poses.shape and np.allclose(
            topology["body_q"], poses, atol=1e-8
        )
        masses = [mass for _, _, mass, _ in links] + [float(block["mass_kg"])]
        checks["masses"] = np.allclose(topology["body_mass"], masses, rtol=1e-6)
        inertia = [i * np.eye(3) for _, _, _, i in links]
        inertia.append(np.diag(float(block["mass_kg"]) / 3 * ((half**2).sum() - half**2)))
        checks["inertias"] = np.allclose(topology["body_inertia"].reshape(-1, 3, 3), inertia, rtol=1e-6, atol=1e-12)
        for name, line, turn in (("ke", "ke_n_m", "ke_n_m"), ("kd", "kd_n_s_m", "kd_n_m_s")):
            gains = [float(finger[f"lift_{line}"])] + 2 * [
                float(finger[f"slide_{line}"]),
                float(finger[f"hinge_{turn}"]),
            ]
            checks[f"drive {name}"] = np.allclose(topology[f"target_{name}"][: len(gains)], gains, rtol=1e-6)
        size, center, turned = link_box(finger, built)
        shapes = [(size, pad_turn(s) @ center, pad_turn(s) @ turned, 2 + 2 * k) for k, s in enumerate(SIDES.values())]
        shapes += [(half, np.zeros(3), np.eye(3), len(links)), (wide, np.array([0.0, 0.0, -wide[2]]), np.eye(3), -1)]
        checks["shapes"] = len(topology["shape_scale"]) == len(shapes) and all(
            np.allclose(topology["shape_scale"][k], extents, rtol=1e-6)
            and np.allclose(topology["shape_transform"][k, :3], place, atol=1e-8)
            and np.allclose(rotation(topology["shape_transform"][k, 3:]), matrix, atol=1e-6)
            and int(topology["shape_body"][k]) == body
            for k, (extents, place, matrix, body) in enumerate(shapes)
        )
        checks["tips and block"] = topology["tips"].tolist() == [2, 4] and int(topology["block"][0]) == len(links)
    except (KeyError, ValueError, IndexError) as error:
        checks[f"topology ({type(error).__name__}: {error})"] = False
    return [("SCENE_MISMATCH", f"{name} differs from the recipe") for name, good in checks.items() if not good]


def record_problems(run, spec):
    """Missing or contradictory forces, frames or samples; the step rows are checked by the caller."""
    recipe, published, problems = run.manifest["recipe"], run.summary["published_steps"], []
    schedule, dt = recipe["schedule"], 1.0 / float(recipe["steps_per_second"])
    if any(not 1 <= r["step"] <= schedule_steps(schedule) for r in run.steps):
        return ["a step row lies outside the schedule"]
    if any(not np.isclose(r.get("load_n", np.nan), stage(schedule, r["step"], dt), atol=1e-12) for r in run.steps):
        problems.append("a step row has the pulling stage at another place than the schedule")
    problems += frame_problems(run, frame_steps(schedule, int(recipe["frame_stride"]), published))
    # The spring pulls from where the block was before the step.
    rows, before = [r for r in run.steps if r["publication_status"] != "HARD_FAILURE"], 0.0
    for row in rows:
        if not np.isclose(row.get("pull_n", np.nan), pull_force(schedule, row["step"], dt, before), atol=1e-9):
            problems.append(f"the pulling force of step {row['step']} is not that of the spring")
            break
        before = row["block_q"][1]
    if run.frames is not None:
        pulls = {row["step"]: row.get("pull_n") for row in rows} | {0: 0.0}
        if any(pulls.get(int(s)) != p for s, p in zip(run.frames["step"], run.frames["pull"], strict=True)):
            problems.append("a frame has another pulling force than its step row")
    return problems


# ---- mechanics --------------------------------------------------------------------------------


def split_pads(run, spec, gel_of):
    """A ``Finger`` for each pad: its share of the frames, and its own mesh and elastic forces."""
    count, found = len(run.topology["rest_positions"]) // len(SIDES), []
    tets = np.asarray(run.topology["tet_indices"]).reshape(-1, 4)
    for k, name in enumerate(SIDES):
        mine, own = slice(k * count, (k + 1) * count), slice(k * len(tets) // 2, (k + 1) * len(tets) // 2)
        topology = {key: run.topology[key][own] for key in ("tet_mu", "tet_lambda")}
        topology |= {key: run.topology[key][mine] for key in ("rest_positions", "fixed")}
        topology |= {"tet_indices": tets[own] - k * count, "tip": run.topology["tips"][k : k + 1]}
        topology |= {key: run.topology[key] for key in ("dt", "body_q")}
        frames = {key: run.frames[key][:, mine] for key in ("x", "xd", "xd_before", "contact_force")}
        frames |= {"wrench": run.frames["wrench"][:, k], "body_q": run.frames["body_q"], "step": run.frames["step"]}
        prefix = f"{name}_"
        samples = [{key.removeprefix(prefix): v for key, v in s.items() if key.startswith(prefix)} for s in run.samples]
        samples = [s | {"field_corners": s["field_corners"] - k * count} for s in samples]
        view = SimpleNamespace(
            manifest=run.manifest, steps=run.steps, frames=frames, samples=samples, topology=topology
        )
        found.append(Finger(view, gel_of(topology), spec))
    return found


def joint_errors(run, k):
    """What each of the five joints fails to carry: forces of the lift and the slides [N], torques of the hinges [N m]."""
    frames, recipe = run.frames, run.manifest["recipe"]
    finger, step, dt = recipe["finger"], int(frames["step"][k]), float(run.topology["dt"][0])
    closed, height = targets(recipe["schedule"], step)
    q, qd, wrench = frames["joint_q"][k], frames["joint_qd"][k], frames["wrench"][k]
    rate = (qd - frames["joint_qd_before"][k]) / dt
    mass, inertia = float(finger["link_mass_kg"]), float(finger["link_inertia_kg_m2"])

    def drive(name, unit, goal, j):
        return float(finger[f"{name}_ke_{unit[0]}"]) * (goal - q[j]) - float(finger[f"{name}_kd_{unit[1]}"]) * qd[j]

    line, turn = ("n_m", "n_s_m"), ("n_m", "n_m_s")
    moving = float(finger["carriage_mass_kg"]) + 4 * mass
    errors = [drive("lift", line, height, 0) + wrench[:, 2].sum() - moving * (GRAVITY + rate[0])]
    for i, side in enumerate(SIDES.values()):
        slide, hinge = 1 + 2 * i, 2 + 2 * i
        errors.append(drive("slide", line, closed, slide) - side * wrench[i, 0] - 2 * mass * rate[slide])
        # The hinge passes through the center of mass of the last link.
        errors.append(drive("hinge", turn, 0.0, hinge) + wrench[i, 4] - inertia * rate[hinge])
    return np.abs(errors)


def block_errors(run, k, fields, tips):
    """What is left over of the block's balance, force [N] and moment about its center [N m]: with the published contact
    wrench, and with the surface fields of the pads (moments ``fields`` about the centers of their links)."""
    frames, block, recipe = run.frames, int(run.topology["block"][0]), run.manifest["recipe"]
    dt, mass = float(run.topology["dt"][0]), float(recipe["block"]["mass_kg"])
    pose, rate = frames["body_q"][k], (frames["body_qd"][k] - frames["body_qd_before"][k])[block] / dt
    turn = rotation(pose[block, 3:])
    inertia = turn @ run.topology["body_inertia"].reshape(-1, 3, 3)[block] @ turn.T
    spin = frames["body_qd"][k][block, 3:]
    free = np.zeros(6)
    free[:3] = [0.0, frames["pull"][k], -mass * GRAVITY] - mass * rate[:3]
    free[3:] = -(inertia @ rate[3:] + np.cross(spin, inertia @ spin))
    pads = np.zeros(6)
    for field, tip in zip(fields, tips, strict=True):
        arm = pose[tip][:3] - pose[block][:3]
        pads[:3] -= field.contact[:3]
        pads[3:] -= field.contact[3:] + np.cross(arm, field.contact[:3])
    return [
        (float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:])))
        for e in (free + frames["block_wrench"][k], free + pads)
    ]


def crept(run, pads, begin, end):
    """The farthest [m] the block moves over a pressed face from frame ``begin`` to ``end``, None if a pad presses nowhere at
    ``begin``. The block carries the points of the face it touches at ``begin`` along; the difference to where the pad has
    them at ``end`` is slip. Of it counts the common way and the turn, at the point farthest from the middle."""
    block, found = int(run.topology["block"][0]), 0.0
    poses = [run.frames["body_q"][k][block] for k in (begin, end)]
    for pad in pads:
        force = np.where(pad.bonded, 0.0, np.linalg.norm(pad.run.frames["contact_force"][begin], axis=1))
        if not force.max() > 0:
            return None
        face = force > 0.5 * force.max()
        before, after = (
            ((np.asarray(pad.run.frames["x"][k][face], float) - p[:3]) @ rotation(p[3:]))[:, 1:]
            for k, p in zip((begin, end), poses, strict=True)
        )
        way, arm = after - before, before - before.mean(0)
        turn = (arm[:, 0] * way[:, 1] - arm[:, 1] * way[:, 0]).sum() / max((arm**2).sum(), 1e-300)
        found = np.max([found, np.linalg.norm(way.mean(0)) + abs(turn) * np.linalg.norm(arm, axis=1).max()])
    return float(found)


def law_of_creep(fields, spec, recipe, steps, dt):
    """How far [m] the friction law lets the block slide in ``steps`` steps under the friction of the ``fields``: a share f of
    the limit takes the slip 1 - sqrt(1 - f) times ``friction_velocity_scale``."""
    speeds = [0.0]
    for field in fields:
        tangential, normal, _ = sliding_friction([field], np.array([0.0, 0.0, 1.0]))
        share = tangential / max(float(spec["friction_coefficient"]) * normal, 1e-300)
        speeds.append((1 - np.sqrt(1 - min(share, 1.0))) * float(recipe["solver"]["friction_velocity_scale"]))
    return float(max(speeds) * steps * dt)


def sliding_friction(fields, motion):
    """Friction and normal force summed over the points of both pads [N], and the share of the friction along the
    ``motion`` of the block over the pads."""
    friction, normal = (np.concatenate([getattr(f, name) for f in fields]) for name in ("friction", "normal"))
    tangential = float(np.linalg.norm(friction, axis=1).sum())
    along = float((friction @ motion).sum()) / max(float(np.linalg.norm(motion)) * tangential, 1e-300)
    return tangential, float(np.linalg.norm(normal, axis=1).sum()), along


# ---- evaluation -------------------------------------------------------------------------------


def evaluate_run(run, gates, spec, gel_of, stopped):
    """Gate results, per-phase diagnostics and gates that cannot be evaluated, of one bound run; ``gel_of`` gives the
    elastic forces of a pad from its topology."""
    recipe, frames, results, missing = run.manifest["recipe"], run.frames, Results(), {}
    schedule, pads, judge = recipe["schedule"], split_pads(run, spec, gel_of), results.judge
    load, wide = grip_force(recipe), float(pads[0].pad.half.max())
    arm = float(recipe["finger"]["hinge_height_m"]) + float(recipe["pad"]["thickness_m"])
    rows = [r for r in run.steps if r["publication_status"] != "HARD_FAILURE"]
    moved = {row["step"]: row.get("bond_deviation_m") for row in rows}
    _, held, lifted, rested, _ = phase_ends(schedule)
    tips = [int(t) for t in run.topology["tips"]]
    judge("stopped", stopped, int(gates["max_stopped_steps"]))
    names = ("readout", "geometry", "reaction", "elastic", "resolution", "bond_m", "weight", "weight_readout", *JOINTS)
    worst, fields = dict.fromkeys(names, 0.0), {}
    for pad in pads:
        lowest = min(float(pad.gel.determinants(x)[1].min()) for x in pad.run.frames["x"])
        judge("min_det_f", lowest, float(gates["min_det_f"]), "min")
        ratio = pad.step_bond()
        if ratio is None:
            missing["bond"] = "a published step has no bond_deviation_m"
        else:
            judge("bond", ratio, float(gates["bond"]))
    for k in range(1, len(frames["step"])):
        step = int(frames["step"][k])
        if moved.get(step) is None:
            missing["elastic"] = missing["bond"] = "a published step has no bond_deviation_m"
        fields[k] = [judge_pad(pad, k, results, gates, worst, load, moved.get(step)) for pad in pads]
        for name, error in zip(JOINTS, joint_errors(run, k), strict=True):
            share = float(error) / (load * (arm if name.endswith("hinge") else 1.0))
            worst[name] = max(worst[name], share)
            judge("drive", share, float(gates["drive"]))
        # On the table the block has a second support, which only the published wrench holds.
        found = block_errors(run, k, fields[k], tips)
        for name, (force, moment) in zip(
            ("weight", "weight_readout"), found if step >= lifted else found[:1], strict=False
        ):
            error = max(force / load, moment / (load * wide))
            worst[name] = max(worst[name], error)
            judge("weight", error, float(gates["weight"]))
        for name in SIDES:
            gap = float(np.min(run.samples[k - 1][f"{name}_gap"], initial=0.0))
            judge("penetration", -gap / pads[0].thickness, float(gates["penetration"]))
    at, levels = {int(step): k for k, step in enumerate(frames["step"])}, [worst]
    block, dt = int(run.topology["block"][0]), float(run.topology["dt"][0])

    def judge_state(k):
        pose, rate = frames["body_q"][k][block], frames["body_qd"][k][block]
        for pad, field in zip(pads, fields[k], strict=True):
            judge(
                "state",
                pad.misjudged(k, field, center=pose[:3], velocity=rate[:3], spin=rate[3:]),
                float(gates["state"]),
            )

    slid = crept(run, pads, at[held], at[rested]) if held in at and rested in at else None
    if slid is not None:
        judge("creep", slid, float(gates["creep"]))
        judge_state(at[held])
        judge_state(at[rested])
        height = frames["body_q"][at[rested]][block, 2] - frames["body_q"][at[held]][block, 2]
        levels.append({"phase": "lift", "creep_m": slid, "raised_m": float(height)})
        levels[-1]["creep_of_the_law_m"] = law_of_creep(fields[at[rested]], spec, recipe, rested - held, dt)
        levels[-1]["normal_force_n"] = [float(np.linalg.norm(f.normal, axis=1).sum()) for f in fields[at[rested]]]
    else:
        missing["creep"] = "the block was not gripped and lifted to the end"
    if schedule_steps(schedule) not in at:
        missing["onset"] = missing["slip"] = "the block was not pulled to the end"
        return results, levels, missing
    mu, weight = float(spec["friction_coefficient"]), float(recipe["block"]["mass_kg"]) * GRAVITY
    speed, last = float(schedule["pull_speed_m_s"]) / 2, len(frames["step"]) - 1
    onset, level = next((r for r in rows if r["step"] > rested and r["block_v"][1] > speed), None), {"phase": "pull"}
    if onset is None:
        judge("onset", 1.0, float(gates["onset"]))
    else:
        near = int(np.argmin(np.abs(frames["step"][1:] - onset["step"]))) + 1
        normal = sum(float(np.linalg.norm(f.normal, axis=1).sum()) for f in fields[near])
        limit = np.sqrt(max((mu * normal) ** 2 - weight**2, 1e-300))
        judge("onset", abs(onset["pull_n"] / limit - 1), float(gates["onset"]))
        level |= {"onset_step": onset["step"], "onset_n": onset["pull_n"], "limit_n": float(limit)}
    over = frames["body_qd"][last][block, :3] - np.mean([frames["body_qd"][last][tip, :3] for tip in tips], axis=0)
    tangential, normal, along = sliding_friction(fields[last], over * [0.0, 1.0, 1.0])
    ratio = tangential / normal if normal > 0 else 0.0
    judge("slip", np.max([abs(ratio / mu - 1), 1 - along]), float(gates["slip"]))
    judge_state(last)
    level |= {"friction_ratio": ratio, "friction_along": along, "normal_force_n": normal}
    level |= {"pull_n": float(frames["pull"][last]), "slid_m": crept(run, pads, at[rested], last)}
    levels.append(level | {"velocity_m_s": over.tolist()})
    for key in GATES:
        if key not in results:
            missing.setdefault(key, "not evaluated")
    return results, levels, missing
