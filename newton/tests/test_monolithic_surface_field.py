# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The contact field on the surface of a tet body (``SolverMonolithic.read_surface_field``)."""

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.monolithic.surface_field import NO_CONTACT, SLIP, STICK, _friction_state
from newton.solvers.experimental.monolithic import MonolithicSurfaceField, inspection
from newton.tests.test_monolithic_tet_attachment import (
    CELL,
    DT,
    advance,
    bonded_scene,
    coordinates,
    make_solver,
    moving_state,
    quat_matrix,
)
from newton.tests.test_monolithic_tet_attachment_contact import STILL, quiet, shape_config
from newton.tests.unittest_utils import add_function_test, get_test_devices

CELLS = (2, 2, 2)
MU = 0.5
SCALE = 2e-3
OPTIONS = {
    "friction_coefficient": MU,
    "friction_velocity_scale": SCALE,
    "contact_stiffness": 1e8,
    "normal_smoothing": 1e-6,
    "linear_max_iterations": 120,
}
ARRAYS = ("position", "normal", "area", "displacement", "normal_traction", "shear_traction", "contact_state", "force")
ARRAYS += ("moment", "bond_force", "bond_moment")


def floor(target, overlap=2e-5, half=(0.02, 0.02, 0.004), shift=(0.0, 0.0), count=1, tilt=0.0, margin=0.0):
    """Add ``count`` equal boxes below the gel, level in the frame of its link: ``"world"``, a free ``"body"`` each, or
    ``"both"`` in turn. With a ``tilt`` about y the face of the box cuts off the gel's lower edge at +x. A ``margin`` presses
    from a box that is that much lower."""

    def add(builder, body, poses):
        pose, bottom = poses[body], -0.02 - CELLS[2] * CELL - margin
        offset = np.array([*shift, bottom - half[2] + overlap])
        if tilt:
            up = np.array([-np.sin(tilt), 0.0, np.cos(tilt)])
            offset = np.array([CELLS[0] * CELL / 2, 0.0, bottom]) + (overlap - half[2]) * up
        turn = wp.quat(*pose[3:]) * wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -tilt)
        world = wp.transform(wp.vec3(*(pose[:3] + quat_matrix(pose[3:]) @ offset)), turn)
        size = dict(zip(("hx", "hy", "hz"), half, strict=True))
        first = builder.shape_count
        for k in range(count):
            fixed = target == "world" or (target == "both" and k % 2 == 0)
            parent, at = (-1, world) if fixed else (builder.add_body(xform=world), wp.transform_identity())
            config = shape_config(500.0 if parent >= 0 else 0.0)
            config.margin = margin
            builder.add_shape_box(parent, xform=at, **size, cfg=config)
        for a in range(first, builder.shape_count):
            for b in range(a + 1, builder.shape_count):
                builder.add_shape_collision_filter_pair(a, b)

    return add


def pressed(device, kind="hinge", *, target="world", bonded=True, precision="fp64", rate=0.0, steps=2, **options):
    """A gel below a link, pressed ``overlap`` deep into a box, after ``steps`` steps; the hinge starts at ``rate``."""
    boxes = {k: options.pop(k) for k in ("overlap", "shift", "count", "half", "tilt", "margin") if k in options}
    scene = {k: options.pop(k) for k in ("joint_q", "gravity") if k in options}
    scene.setdefault("joint_q", coordinates(kind))
    model, attachments, density = bonded_scene(device, kind, cells=CELLS, add=floor(target, **boxes), **scene)
    options = {**OPTIONS, "use_cuda_graph": wp.get_device(device).is_cuda, **options}
    solver = quiet(make_solver, model, attachments if bonded else None, density, precision=precision, **options)
    speeds = np.asarray(STILL[kind]) + (np.eye(1, len(STILL[kind]))[0] * rate)
    state = moving_state(solver, model, speeds) if bonded else solver.create_state(dt=DT)
    return model, solver, advance(solver, state, steps)


def host(field):
    return {name: getattr(field, name).numpy().astype(np.float64) for name in ARRAYS}


def frame_of(model, state, body):
    """Origin and rotation matrix of the frame of ``body``, the world for -1."""
    if body < 0:
        return np.zeros(3), np.eye(3)
    pose = state.body_q.numpy()[body].astype(np.float64)
    return pose[:3], quat_matrix(pose[3:])


def reference(model, solver, state, body):
    """The field from the captured contacts and the state, with the surface normals of the level boxes."""
    names = ["contact_identity", "contact_source", "contact_target", "contact_normal_force", "contact_wrench"]
    found = inspection.capture(solver, state, names)["arrays"]
    samples = solver._contact._batch.all_samples
    faces, slots = samples.faces.numpy(), samples.slots.numpy() % 3
    triangles, x = model.tri_indices.numpy(), state.particle_q.numpy().astype(np.float64)
    origin, turn = frame_of(model, state, body)
    corners = x[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    weights = np.full((3, 3), 1 / 6) + np.eye(3) / 2
    pressing, friction = np.zeros((2, len(triangles), 3, 3))
    for k, identity in enumerate(found["contact_identity"].astype(np.int64)):
        if found["contact_source"][k] != -1:
            continue
        force = found["contact_wrench"][k, 0, :3].astype(np.float64)
        shape = found["contact_target"][k]
        up = quat_matrix(model.shape_transform.numpy()[shape, 3:].astype(np.float64))[:, 2]
        if model.shape_body.numpy()[shape] >= 0:
            up = frame_of(model, state, model.shape_body.numpy()[shape])[1][:, 2]
        along = found["contact_normal_force"][k] * up
        pressing[faces[identity], slots[identity]] += along
        friction[faces[identity], slots[identity]] += force - along
    return {
        "position": (np.einsum("qn,fnj->fqj", weights, corners) - origin) @ turn,
        "normal": np.repeat((cross / np.linalg.norm(cross, axis=1)[:, None])[:, None], 3, axis=1) @ turn,
        "area": np.repeat(np.linalg.norm(cross, axis=1)[:, None] / 6, 3, axis=1),
        "pressing": pressing @ turn,
        "friction": friction @ turn,
    }


def test_field_matches_the_contacts(test, device):
    """Tractions, points and resultants against the captured contacts and the published forces, bonded and loose."""
    for kind, target, bonded, precision in (
        ("hinge", "world", True, "fp64"),
        ("hinge", "world", True, "fp32"),
        ("hinge", "body", True, "fp64"),
        ("free", "body", True, "fp32"),
        ("hinge", "world", False, "fp64"),
        ("hinge", "body", False, "fp32"),
        ("hinge", "both", True, "fp64"),
    ):
        with test.subTest(kind=kind, target=target, bonded=bonded, precision=precision):
            # A free box is carried along rather than pressed: without gravity it stays for a step.
            still = {"gravity": (0.0, 0.0, 0.0), "steps": 1} if target != "world" else {"steps": 2 if bonded else 1}
            rate, still["count"] = 0.2 if kind == "hinge" else 0.0, 2 if target == "both" else 1
            model, solver, state = pressed(
                device, kind, target=target, bonded=bonded, precision=precision, rate=rate, **still
            )
            test.assertEqual(solver._surface_readers, {})
            field = solver.read_surface_field(state)
            test.assertIsInstance(field, MonolithicSurfaceField)
            test.assertEqual((field.tet, field.converged), (0, True))
            test.assertEqual(field.generation, solver.last_stats.step_generation)
            test.assertEqual(field.body, solver._attachment.bonds.bodies[0] if bonded else -1)
            values, faces = host(field), field.triangles.numpy()
            for name in ARRAYS:
                test.assertEqual(getattr(field, name).device, wp.get_device(device), name)
            held = np.isin(model.tri_indices.numpy(), solver._attachment.bonds.particles).all(1) if bonded else None
            expected = np.flatnonzero(~held) if bonded else np.arange(model.tri_count)
            np.testing.assert_array_equal(faces, expected)
            known = {
                k: v[faces].reshape(-1, *v.shape[2:]) for k, v in reference(model, solver, state, field.body).items()
            }
            np.testing.assert_allclose(values["position"], known["position"], atol=1e-7)
            np.testing.assert_allclose(values["normal"], known["normal"], atol=1e-4)
            np.testing.assert_allclose(values["area"], known["area"], rtol=1e-4)
            size = np.linalg.norm(known["pressing"].sum(axis=0))
            test.assertGreater(size, 2e-3)
            exact = 1e-6 if precision == "fp64" else 1e-5
            for name, forces in (("normal_traction", "pressing"), ("shear_traction", "friction")):
                np.testing.assert_allclose(values[name] * values["area"][:, None], known[forces], atol=exact * size)
            loaded = np.linalg.norm(known["pressing"] + known["friction"], axis=1) > 0
            np.testing.assert_array_equal(values["contact_state"] != NO_CONTACT, loaded)
            test.assertTrue(0 < loaded.sum() < len(loaded))
            # The published forces on the vertices have the same resultants.
            origin, turn = frame_of(model, state, field.body)
            force = solver.get_contact_forces(state).particle_force.astype(np.float64) @ turn
            place = (state.particle_q.numpy() - origin) @ turn
            np.testing.assert_allclose(values["force"][0], force.sum(0), atol=exact * size)
            np.testing.assert_allclose(values["moment"][0], np.cross(place, force).sum(0), atol=exact * size * 0.05)
            if not bonded:
                np.testing.assert_array_equal(values["bond_force"], 0)
                continue
            wrench = solver.get_attachment_wrenches(state)
            com = model.body_com.numpy()[field.body]
            pull = wrench["force"][0] @ turn
            np.testing.assert_allclose(values["bond_force"][0], pull, atol=exact * size)
            np.testing.assert_allclose(
                values["bond_moment"][0], wrench["moment"][0] @ turn + np.cross(com, pull), atol=exact * size * 0.05
            )


def shape_frame(model, state, shape):
    """Position and rotation matrix of a shape at a state, in FP64."""
    pose, body = model.shape_transform.numpy()[shape].astype(np.float64), model.shape_body.numpy()[shape]
    origin, turn = frame_of(model, state, body)
    return origin + turn @ pose[:3], turn @ quat_matrix(pose[3:])


def slide(device, precision, **options):
    """The field after two steps, and at its points the slip [m] over the box in the second step and the normal force [N]
    at its start."""
    model, solver, state = pressed(device, steps=1, precision=precision, **options)
    field = solver.read_surface_field(state)
    before, corners = host(field), model.tri_indices.numpy()[field.triangles.numpy()]
    weights, points = np.full((3, 3), 1 / 6) + np.eye(3) / 2, []
    for step in range(2):
        state = advance(solver, state, 1) if step else state
        origin, turn = shape_frame(model, state, 0)
        x = state.particle_q.numpy().astype(np.float64)[corners]
        points.append((np.einsum("qn,fnj->fqj", weights, x).reshape(-1, 3) - origin) @ turn)
    slip = points[1] - points[0]
    slip[:, 2] = 0  # the box presses with its upper face
    field = solver.read_surface_field(state)
    slip = slip @ turn.T @ frame_of(model, state, field.body)[1]
    return host(field), slip, np.linalg.norm(before["normal_traction"], axis=1) * before["area"]


def test_friction_state_follows_the_slip(test, device):
    """The state of a loaded point is that of its motion over the box in the step, and its friction that of the law at
    this slip under the normal force at the start of the step, against the motion."""
    moving = {"target": "body", "gravity": (0.0, 0.0, 0.0)}
    # On the edge the gradient of the gap and the surface make an angle, which weighs the area of a projected point.
    edge = {"tilt": 0.8, "overlap": 1e-3, "alignment_policy": "projected"}
    seen = set()
    for coefficient, rate, precision, near, scene in (
        (0.5, 0.05, "fp64", False, {}),
        (0.5, 0.05, "fp32", False, {}),
        (0.02, 4.0, "fp64", True, {"margin": 1e-3}),
        (0.02, 4.0, "fp32", True, {"alignment_policy": "projected"}),
        (0.02, 2.0, "fp64", True, edge),
        (0.5, 0.05, "fp64", False, moving | {"alignment_policy": "projected"}),
        (0.02, 0.5, "fp64", True, moving | {"margin": 1e-3}),
        (0.02, 0.5, "fp64", True, moving | edge),
    ):
        options = scene | {"rate": rate, "friction_coefficient": coefficient}
        scales = [SCALE]
        if near:  # once more with the limit shortly below and above the slip of the first run
            _, slip, load = slide(device, precision, **options)
            scales = np.median(np.linalg.norm(slip[load > 0], axis=1)) / DT * np.array([0.9, 1.08])
        for scale in scales:
            with test.subTest(precision=precision, scale=scale, **options):
                after, slip, load = slide(device, precision, friction_velocity_scale=float(scale), **options)
                both = (load > 0) & (after["contact_state"] != NO_CONTACT)
                test.assertGreater(both.sum(), 5)
                length = np.linalg.norm(slip[both], axis=1)
                share = length / (scale * DT)
                known = np.where(share < 1, STICK, SLIP)
                np.testing.assert_array_equal(after["contact_state"][both], known)
                if near:
                    test.assertTrue((np.abs(share - 1) < 0.15).any(), share)
                    seen |= {(state, options.get("target"), "tilt" in options) for state in known}
                force, share = after["shear_traction"] * after["area"][:, None], np.minimum(share, 1.0)
                expected = -(coefficient * load[both] * share * (2 - share) / length)[:, None] * slip[both]
                # The published pose of a moving box is FP32 in both precisions; on the edge the area weight of the last
                # step, with which the normal force was published, is not that of this one.
                exact = 1e-4 if precision == "fp64" and "target" not in options else 1e-2
                exact = 5e-2 if "tilt" in options else exact
                limit = exact * coefficient * load.max()
                np.testing.assert_allclose(force[both], expected, atol=limit)
    states, targets = (STICK, SLIP), (None, "body")
    test.assertEqual(seen, {(s, target, tilted) for s in states for target in targets for tilted in (False, True)})


def test_points_without_friction_count_as_sliding(test, device):
    for name, options in (
        ("frictionless", {"friction_coefficient": 0.0, "friction_velocity_scale": 0.0}),
        ("first touch", {"overlap": -5e-6, "rate": 4.0, "steps": 1}),
        ("barely loaded before", {"overlap": -1e-6, "rate": -4.0, "steps": 1}),
    ):
        for precision in ("fp64", "fp32"):
            with test.subTest(name, precision=precision):
                _, solver, state = pressed(device, precision=precision, **options)
                values = host(solver.read_surface_field(state))
                test.assertEqual(set(values["contact_state"]), {NO_CONTACT, SLIP})
                size = np.abs(values["normal_traction"]).max()
                np.testing.assert_allclose(values["shear_traction"], 0, atol=1e-6 * size)


def test_shapes_at_one_point_add_up(test, device):
    """Two equal boxes in one place press like one box of twice the stiffness."""
    fields = []
    for count, stiffness in ((2, 1e8), (1, 2e8)):
        _, solver, state = pressed(device, count=count, contact_stiffness=stiffness, rate=0.2)
        fields.append(host(solver.read_surface_field(state)))
    for name in ARRAYS:
        size = max(np.abs(fields[1][name]).max(), 1e-12)
        np.testing.assert_allclose(fields[0][name], fields[1][name], atol=1e-6 * size, err_msg=name)


def test_state_of_the_largest_force_counts(test, device):
    """Of two boxes at one point, the still one is far stiffer or far softer than the one that runs along below the gel."""
    for stiffer, expected in ((0, STICK), (1, SLIP)):
        with test.subTest(stiffer=stiffer):
            model, attachments, density = bonded_scene(
                device,
                "hinge",
                cells=CELLS,
                add=floor("both", count=2),
                joint_q=coordinates("hinge"),
                gravity=(0.0, 0.0, 0.0),
            )
            table = {"default": 1e8, "sides": {stiffer: 2e8, 1 - stiffer: 2e6}}
            options = {**OPTIONS, "contact_stiffness": table, "use_cuda_graph": wp.get_device(device).is_cuda}
            solver = quiet(make_solver, model, attachments, density, **options)
            speeds = np.zeros(model.joint_dof_count)
            speeds[model.joint_qd_start.numpy()[1] + 1] = 1.0  # of the free box along y; friction soon stops a slow one
            state = moving_state(solver, model, speeds)
            values = host(solver.read_surface_field(advance(solver, state, 1)))
            touched = values["contact_state"] != NO_CONTACT
            test.assertGreater(touched.sum(), 10)
            np.testing.assert_array_equal(values["contact_state"][touched], expected)


def test_field_turns_with_the_link(test, device):
    """The same press in another attitude of the link and box gives the same field in the frame of the link."""
    fields = []
    for angle in (0.4, 2.1):
        _, solver, state = pressed(device, joint_q=[angle], gravity=(0.0, 0.0, 0.0), rate=0.6, steps=3)
        fields.append(host(solver.read_surface_field(state)))
    test.assertGreater(np.linalg.norm(fields[0]["shear_traction"], axis=1).max(), 1.0)
    for name in ARRAYS:
        size = max(np.abs(fields[0][name]).max(), 1e-12)
        limit = 1e-7 if name in ("position", "displacement") else 2e-3 * size
        np.testing.assert_allclose(fields[1][name], fields[0][name], atol=limit, err_msg=name)


def test_displacement_leaves_out_rigid_motion(test, device):
    """A bonded gel that only turns with its link has no displacement; a loose one shows its motion in the world."""
    model, solver, state = pressed(device, "fixed", overlap=-1e-3, gravity=(0.0, 0.0, 0.0), steps=1)
    values = host(solver.read_surface_field(state))
    np.testing.assert_allclose(values["displacement"], 0, atol=5e-8)
    np.testing.assert_array_equal(values["contact_state"], NO_CONTACT)
    for name in ("normal_traction", "shear_traction", "force", "moment"):
        np.testing.assert_array_equal(values[name], 0)
    model, solver, state = pressed(device, bonded=False, overlap=-1e-3, steps=3)
    values = host(solver.read_surface_field(state))
    moved = (state.particle_q.numpy() - model.particle_q.numpy()).mean(axis=0)
    test.assertLess(moved[2], -1e-5)
    np.testing.assert_allclose(values["displacement"], np.tile(moved, (len(values["area"]), 1)), atol=5e-8)


def test_reading_changes_nothing(test, device):
    """Steps with a reading after each give the bits of steps without; two readings of a state agree, also into the
    arrays of an earlier field."""
    for precision in ("fp32", "fp64"):
        ends = []
        for reading in (False, True):
            _, solver, state = pressed(device, rate=0.6, steps=1, precision=precision)
            for _ in range(3):
                if reading:
                    field = solver.read_surface_field(state)
                    first = host(field)
                    test.assertIs(solver.read_surface_field(state, out=field), field)
                    for name, values in host(field).items():
                        np.testing.assert_array_equal(values, first[name])
                state = advance(solver, state, 1)
            ends.append([getattr(state, n).numpy() for n in ("particle_q", "particle_qd", "joint_q", "body_q")])
        for plain, read in zip(*ends, strict=True):
            np.testing.assert_array_equal(plain, read)


def test_stopped_steps_are_marked(test, device):
    model, attachments, density = bonded_scene(
        device, "hinge", cells=CELLS, joint_q=coordinates("hinge"), add=floor("world")
    )
    options = {**OPTIONS, "newton_max_iterations": 1, "publish_policy": "current_iterate"}
    solver = quiet(make_solver, model, attachments, density, **options)
    state = moving_state(solver, model, [2.0])
    out = solver._states.copy(state)
    solver.step(state, out, solver.create_control(), None, DT)
    test.assertFalse(solver.last_stats.converged or solver.last_stats.rolled_back)
    field = solver.read_surface_field(out)
    test.assertFalse(field.converged)
    test.assertGreater(np.linalg.norm(field.force.numpy()), 0)


def test_rolled_back_steps_are_refused(test, device):
    model, attachments, density = bonded_scene(
        device, "hinge", cells=CELLS, joint_q=coordinates("hinge"), add=floor("world")
    )
    options = {**OPTIONS, "newton_max_iterations": 1, "publish_policy": "strict"}
    solver = quiet(make_solver, model, attachments, density, **options)
    state = moving_state(solver, model, [2.0])
    out = solver._states.copy(state)
    solver.step(state, out, solver.create_control(), None, DT)
    test.assertTrue(solver.last_stats.rolled_back)
    with test.assertRaisesRegex(ValueError, "rolled back"):
        solver.read_surface_field(out)


@wp.kernel
def _states(energy: wp.array[wp.float64], limit: wp.array[wp.float64], states: wp.array[int]):
    i = wp.tid()
    states[i] = _friction_state(energy[i], limit[i], wp.float64(1.0))


class TestSurfaceField(unittest.TestCase):
    def test_friction_state_on_the_law(self):
        """The energy of the friction law tells on which side of the limit the slip is, also without any slip."""
        slip = np.array([0.0, 1e-9, 0.3, 1 - 1e-9, 1 + 1e-9, 1.7, 1e6, 0.0])
        load = np.array([1.0, 2.0, 1e-9, 3.0, 3.0, 1e-9, 5.0, 0.0])
        energy = load * np.where(slip < 1, slip**2 - slip**3 / 3, slip - 1 / 3)
        states = wp.zeros(len(slip), dtype=int, device="cpu")
        inputs = [wp.array(v, dtype=wp.float64, device="cpu") for v in (energy, load)]
        wp.launch(_states, len(slip), [*inputs, states], device="cpu")
        np.testing.assert_array_equal(states.numpy(), [STICK] * 4 + [SLIP] * 4)

    def test_only_the_published_state_is_read(self):
        model, attachments, density = bonded_scene(
            "cpu",
            "hinge",
            cells=CELLS,
            gels=2,
            joint_q=coordinates("hinge"),
            add=floor("world", half=(0.05, 0.02, 0.004)),
        )
        solver = quiet(make_solver, model, attachments[:1], density, **OPTIONS)
        state = moving_state(solver, model, [0.0])
        with self.assertRaisesRegex(ValueError, "No step has published"):
            solver.read_surface_field(state, 0)
        first = advance(solver, state, 1)
        for tet in (None, 2, -1, True, 0.0):
            with self.subTest(tet=tet), self.assertRaisesRegex(ValueError, "one of the tet bodies"):
                solver.read_surface_field(first, tet)
        one, two = (solver.read_surface_field(first, tet) for tet in (0, 1))
        self.assertEqual((one.body, two.body), (int(solver._attachment.bonds.bodies[0]), -1))
        with self.assertRaisesRegex(ValueError, "not a field of tet 1"):
            solver.read_surface_field(first, 1, out=one)
        copy = solver._states.copy(first)
        np.testing.assert_array_equal(solver.read_surface_field(copy, 0).force.numpy(), one.force.numpy())
        moved = copy.particle_q.numpy()
        moved[3, 1] += 1e-6
        copy.particle_q.assign(moved)
        # One edited coordinate is enough while its step is still the last one.
        with self.assertRaisesRegex(ValueError, "not the one the solver's last step published"):
            solver.read_surface_field(copy, 0)
        second = advance(solver, first, 1)
        for wrong in (copy, solver._states.copy(state)):
            with self.assertRaisesRegex(ValueError, "not the one the solver's last step published"):
                solver.read_surface_field(wrong, 0)
        self.assertEqual(solver.read_surface_field(second, 0).generation, one.generation + 1)
        with self.assertRaisesRegex(ValueError, "was not created by this solver"):
            solver.read_surface_field(model.state(), 0)

    def test_a_body_without_targets_is_refused(self):
        model, attachments, density = bonded_scene("cpu", "hinge", cells=(1, 1, 1), joint_q=coordinates("hinge"))
        solver = make_solver(model, attachments, density)
        state = advance(solver, moving_state(solver, model, [0.0]), 1)
        with self.assertRaisesRegex(ValueError, "No shape can touch"):
            solver.read_surface_field(state)


TESTS = (
    test_field_matches_the_contacts,
    test_friction_state_follows_the_slip,
    test_points_without_friction_count_as_sliding,
    test_shapes_at_one_point_add_up,
    test_state_of_the_largest_force_counts,
    test_field_turns_with_the_link,
    test_displacement_leaves_out_rigid_motion,
    test_reading_changes_nothing,
    test_stopped_steps_are_marked,
    test_rolled_back_steps_are_refused,
)
for _test in TESTS:
    add_function_test(TestSurfaceField, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
