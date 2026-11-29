# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Admission of Models of several worlds: actor table and linear layout of replicated worlds."""

import types
import unittest
from dataclasses import replace

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import world_admission
from newton._src.solvers.monolithic.actors import ActorTable
from newton._src.solvers.monolithic.articulation import _TreeKinematics
from newton._src.solvers.monolithic.contact_sampling import ContactSamples
from newton._src.solvers.monolithic.linear import MonolithicLinearWorkspace
from newton._src.solvers.monolithic.linear_types import MonolithicLinearCapacities, MonolithicLinearLayout
from newton._src.solvers.monolithic.tet_common import tet_particle_radius
from newton.tests.test_monolithic_tet_multibody import tet_builder
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

WORLD_SETS = ([0], [0, 1], [3, 0, 5, 1, 2])
# Element class of each index list of an actor.
CLASSES = {"body": "body", "joint": "joint", "dof": "joint_dof", "coord": "joint_coord", "particle": "particle"}
CLASSES["shape"] = "shape"


def _kinds(device):
    # The convex scene builds a mesh SDF, which needs CUDA.
    return [kind for kind in mws.KINDS if kind != "convex" or device.is_cuda]


def _edited(model, name, edit):
    """Overwrite one Model array with ``edit`` applied to a copy of its values."""
    array = getattr(model, name)
    values = array.numpy().copy()
    edit(values)
    array.assign(values)
    return model


def test_worlds_are_the_template_moved(test, device):
    """Every world of a batch holds the actors and the layout of the same world built alone, world first."""
    for kind in _kinds(device):
        alone = ActorTable.from_model(mws.build_model(kind, [0], device=device))
        layout = MonolithicLinearLayout.from_actors(alone)
        test.assertEqual((alone.world_count, alone.actor_world, alone.world_bases), (1, (), ()))
        # A Model built without world contexts is the same single world.
        scattered = ActorTable.from_model(mws.build_model(kind, [0], device=device, form="global"))
        test.assertEqual(scattered.identity, alone.identity)
        rows, count = alone.scalar_dof_count, len(alone.actors)
        for worlds in WORLD_SETS[1:]:
            model = mws.build_model(kind, worlds, device=device)
            table, ranges = ActorTable.from_model(model), world_admission.WorldRanges(model)
            with test.subTest(kind=kind, worlds=len(worlds)):
                test.assertEqual(table.world_count, len(worlds))
                test.assertEqual(table.world_rows, rows)
                test.assertEqual(table.scalar_dof_count, rows * len(worlds))
                test.assertEqual(table.actor_world, tuple(np.repeat(np.arange(len(worlds)), count)))
                test.assertNotEqual(table.identity, alone.identity)
                for world in range(len(worlds)):
                    group = table.actors[world * count : (world + 1) * count]
                    for actor, reference in zip(group, alone.actors, strict=True):
                        test.assertEqual(
                            (actor.kind, actor.dof_start - world * rows, actor.dof_count, actor.state_count),
                            (reference.kind, reference.dof_start, reference.dof_count, reference.state_count),
                        )
                        # The actor owns the elements of its world: the template's, moved by the world's share.
                        for stem in ("body", "joint", "dof", "coord", "particle", "shape"):
                            ours, theirs = getattr(actor, stem + "_indices"), getattr(reference, stem + "_indices")
                            if theirs:
                                shift = {a - b for a, b in zip(ours, theirs, strict=True)}
                                test.assertEqual(shift, {ranges.base(CLASSES[stem], world)}, stem)
                batch = MonolithicLinearLayout.from_actors(table)
                test.assertEqual(batch.world_segments, tuple(range(0, rows * len(worlds) + 1, rows)))
                groups, per_world = batch.world_groups, len(layout.world_groups)
                # The table is built once for a layout and for every layout equal to it.
                test.assertIs(MonolithicLinearLayout.from_actors(table).world_groups, groups)
                test.assertEqual(len(groups), per_world * len(worlds))
                for world in range(len(worlds)):
                    part = groups[world * per_world : (world + 1) * per_world]
                    # Names, positions and sizes are those of the world alone.
                    test.assertEqual(
                        tuple((w, name, start - world * rows, size) for w, name, start, size in part),
                        tuple((world, *group[1:]) for group in layout.world_groups),
                    )
                # The tet rows are each world's own, at the template's place in the world.
                test.assertEqual(
                    batch.indices("tet").tolist(),
                    [row + world * rows for world in range(len(worlds)) for row in layout.indices("tet").tolist()],
                )
                # Users that place the tet rows from one offset refuse tets in several worlds until they are
                # converted; a world alone, and worlds without tets, pass.
                layout.require_one_tet_block("A user")
                if kind == "basic":
                    with test.assertRaisesRegex(
                        ValueError,
                        f"A linear workspace places the tet rows from one offset .* tet rows in {len(worlds)} worlds",
                    ):
                        MonolithicLinearWorkspace(
                            batch,
                            MonolithicLinearCapacities(32, 1, 0, 80, 82),
                            wp.zeros(0, dtype=int, device=device),
                            device=device,
                        )
                    with test.assertRaisesRegex(ValueError, "A PCG plan places the tet rows from one offset"):
                        batch.require_one_tet_block("A PCG plan")
                else:
                    batch.require_one_tet_block("A user")
                # Rows map to the Model's DOFs and particles world by world: each world's map is the template's,
                # moved by the world's rows.
                for name, stem in (("joint_dof_to_global", "joint_dof"), ("particle_to_global", "particle")):
                    ours, theirs = np.asarray(table.maps[name]), np.asarray(alone.maps[name])
                    for world, (first, last) in enumerate(ranges.ranges[stem]):
                        moved = np.where(theirs >= 0, theirs + world * rows, theirs)
                        test.assertTrue(np.array_equal(ours[first:last], moved), name)


def test_worlds_that_differ_are_named(test, device):
    """A world that is not a replica of world 0 is refused, naming the first such world and the field."""
    if device.is_cuda:
        test.skipTest("Host admission checks; covered on CPU")

    def basic(worlds=3):
        return mws.build_model("basic", list(range(worlds)), device=device)

    def last_world(model, name):
        ranges = world_admission.WorldRanges(model)
        return ranges.ranges[name][-1]

    ok = basic()
    joints, particles = last_world(ok, "joint"), last_world(ok, "particle")
    tets, shapes = last_world(ok, "tet"), last_world(ok, "shape")
    prismatic = int(ok.joint_type.numpy()[joints[0]])

    def joint_type(values):
        values[joints[0] + 1] = prismatic  # a revolute joint of the last world

    def parent(values):
        values[joints[0] + 2] = values[joints[0]]

    def tet(values):
        values[tets[0], [0, 1]] = values[tets[0], [1, 0]]

    def group(values):
        values[shapes[0]] += 5

    def source(values):
        values[shapes[0]] += 1

    def fixed(values):
        values[particles[0] + 7] = 0.0

    for name, edit, field in (
        ("joint_type", joint_type, "Model.joint_type"),
        ("joint_parent", parent, "Model.joint_parent"),
        ("tet_indices", tet, "Model.tet_indices"),
        ("shape_collision_group", group, "Model.shape_collision_group"),
        ("shape_source_ptr", source, "Model.shape_source_ptr"),
        ("particle_inv_mass", fixed, r"which particles are fixed \(Model.particle_inv_mass\)"),
    ):
        with test.subTest(field=name):
            with test.assertRaisesRegex(ValueError, f"World 2 differs from world 0 in {field}$"):
                ActorTable.from_model(_edited(basic(), name, edit))
    # Flags, and the fixed and offset arrays of the same scene.
    bodies = last_world(ok, "body")
    triangles = len(ok.tri_indices.numpy()) // 3

    def flip(values):
        values[shapes[0]] ^= int(newton.ShapeFlags.COLLIDE_PARTICLES)

    def kinematic(values):
        values[bodies[0] + 2] = int(newton.BodyFlags.KINEMATIC)

    def inactive(values):
        values[particles[0] + 3] = 0

    def triangle(values):
        values[2 * triangles, [0, 1]] = values[2 * triangles, [1, 0]]

    def tip(values):
        values[shapes[0]] -= 1

    for name, edit in (
        ("shape_flags", flip),
        ("body_flags", kinematic),
        ("particle_flags", inactive),
        ("tri_indices", triangle),
        ("shape_body", tip),
    ):
        with test.subTest(field=name):
            with test.assertRaisesRegex(ValueError, f"World 2 differs from world 0 in Model.{name}$"):
                ActorTable.from_model(_edited(basic(), name, edit))
    # A value that names an element of another world is not taken for a replica's.
    first_body = last_world(ok, "body")[0]

    def foreign_parent(values):
        values[joints[0]] = first_body - 1  # the root of world 2 hangs from the tip of world 1

    def foreign_body(values):
        values[shapes[0]] = first_body - 1

    for name, edit in (("joint_parent", foreign_parent), ("shape_body", foreign_body)):
        with test.subTest(field=name, check="another world"):
            with test.assertRaisesRegex(
                ValueError, f"Model.{name} of world 2 names body {first_body - 1}, which is not in world 2"
            ):
                ActorTable.from_model(_edited(basic(), name, edit))
    # The world labels say what the world starts say.

    def relabel(values):
        values[shapes[0]] = 0

    with test.assertRaisesRegex(
        ValueError, "Model.shape_world disagrees with Model.shape_world_start: shape 2 is labelled world 0 and stands"
    ):
        ActorTable.from_model(_edited(basic(), "shape_world", relabel))
    # The first world that differs is named, whatever the order of the fields.
    two = basic()
    second = world_admission.WorldRanges(two).ranges["shape"][1]

    def sphere_to_box(values):
        values[second[0]] = int(newton.GeoType.BOX)

    _edited(two, "joint_type", joint_type)  # world 2, compared first
    _edited(two, "shape_type", sphere_to_box)  # world 1
    with test.assertRaisesRegex(ValueError, "World 1 differs from world 0 in Model.shape_type$"):
        ActorTable.from_model(two)
    # Two worlds that differ in one field: the first is named.
    middle = world_admission.WorldRanges(ok).ranges["joint"][1]

    def both(values):
        values[middle[0] + 1] = prismatic
        values[joints[0] + 1] = prismatic

    with test.assertRaisesRegex(ValueError, "World 1 differs from world 0 in Model.joint_type$"):
        ActorTable.from_model(_edited(basic(), "joint_type", both))
    # A shape of another type, on the floating scene (the basic scene's world has one shape).
    floating = mws.build_model("floating", [0, 1], device=device)
    first = world_admission.WorldRanges(floating).ranges["shape"][1, 0]
    other = int(floating.shape_type.numpy()[first + 1])

    def shape_type(values):
        values[first] = other

    test.assertNotEqual(int(floating.shape_type.numpy()[first]), other)
    with test.assertRaisesRegex(ValueError, "World 1 differs from world 0 in Model.shape_type$"):
        ActorTable.from_model(_edited(floating, "shape_type", shape_type))

    # A contact pair missing in the last world (replaced by a copy of another of its pairs).
    floating = mws.build_model("floating", [0, 1], device=device)
    last = world_admission.WorldRanges(floating).ranges["shape"][1]

    def pairs(values):
        own = np.flatnonzero(((values >= last[0]) & (values < last[1])).any(axis=1))
        test.assertGreater(len({tuple(row) for row in values[own].tolist()}), 1)
        values[own[0]] = values[own[-1]]

    with test.assertRaisesRegex(ValueError, "World 1 differs from world 0 in Model.shape_contact_pairs$"):
        ActorTable.from_model(_edited(floating, "shape_contact_pairs", pairs))

    # A pair that joins two worlds; a shape of no world on a body.
    def across(values):
        own = np.flatnonzero(((values >= last[0]) & (values < last[1])).all(axis=1))
        values[own[0], 0] -= last[1] - last[0]

    with test.assertRaisesRegex(ValueError, r"Shape contact pair \(\d+, \d+\) joins worlds 0 and 1"):
        ActorTable.from_model(
            _edited(mws.build_model("floating", [0, 1], device=device), "shape_contact_pairs", across)
        )
    ground = mws.build_model("floating", [0, 1], device=device)
    plane = ground.shape_count - 1

    def attach(values):
        values[plane] = 0

    with test.assertRaisesRegex(ValueError, f"Shape {plane} belongs to no world but is attached to body 0"):
        ActorTable.from_model(_edited(ground, "shape_body", attach))

    # A tet that joins two worlds.
    def joined(values):
        values[0, 3] = particles[0]

    with test.assertRaisesRegex(ValueError, r"Model.tet_indices element 0 joins particles of worlds \[0, 2\]"):
        ActorTable.from_model(_edited(basic(), "tet_indices", joined))
    # Counts: one more body in the second world; a body in no world.
    template = mws.template("floating", device)
    builder = newton.ModelBuilder(gravity=mws.GRAVITY)
    builder.add_world(template)
    builder.begin_world()
    builder.add_builder(template)
    body = builder.add_link(label="extra")
    builder.add_articulation([builder.add_joint_free(body)])
    builder.end_world()
    with test.assertRaisesRegex(ValueError, "World 1 differs from world 0 in the number of body elements: 5 and 4"):
        ActorTable.from_model(builder.finalize(device=device))
    builder = newton.ModelBuilder(gravity=mws.GRAVITY)
    builder.replicate(template, 2)
    body = builder.add_link(label="shared")
    builder.add_articulation([builder.add_joint_free(body)])
    with test.assertRaisesRegex(ValueError, "every body must belong to a world: 1 belong to none"):
        ActorTable.from_model(builder.finalize(device=device))
    # A particle in no world.
    builder = newton.ModelBuilder(gravity=mws.GRAVITY)
    builder.replicate(mws.template("basic", device), 2)
    builder.add_particle((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 1.0e-3)
    with test.assertRaisesRegex(ValueError, "every particle must belong to a world: 1 belong to none"):
        ActorTable.from_model(builder.finalize(device=device))
    # One world and entities of none: the rule of one world, as before worlds were admitted.
    builder = mws.template("basic", device)
    for body in range(len(builder.body_world)):
        builder.body_world[body] = 0
    for joint in range(len(builder.joint_world)):
        builder.joint_world[joint] = 0
    mixed = builder.finalize(device=device)
    test.assertFalse(world_admission.several_worlds(mixed))
    with test.assertRaisesRegex(ValueError, "Actors must share one valid world"):
        ActorTable.from_model(mixed)
    # Cloth and cable are not admitted in several worlds, whoever builds the table.
    cloth = types.SimpleNamespace(cloth=({},), cable=())
    with test.assertRaisesRegex(ValueError, "Several worlds admit articulations, rigid bodies and tets; not cloth"):
        ActorTable.from_model(basic(), materials=cloth)
    # A structure array the Model does not have cannot be skipped.
    missing = basic()
    missing._shape_sdf_index = None
    with test.assertRaisesRegex(ValueError, "Model._shape_sdf_index is missing; the worlds cannot be compared"):
        ActorTable.from_model(missing)
    # The split of the actors by world checks what admission established, on its own terms.
    table = ActorTable.from_model(basic(2))
    arm, tet, arm_1, tet_1 = table.actors
    counted = types.SimpleNamespace(count=2)
    body_world, particle_world = ok.body_world.numpy(), ok.particle_world.numpy()
    for actors, message in (
        ([arm, tet, arm_1], "World 1 differs from world 0 in the number of actors: 1 and 2"),
        ([arm, tet, tet_1, arm_1], "World 1 differs from world 0 in actor 0: kind is 'tet' and 'articulation'"),
        ([arm, tet, arm_1, replace(tet_1, source_index=5)], r"The tets of world 1 are numbered \[5\], expected \[1\]"),
        (
            [replace(arm, body_indices=(*arm.body_indices[:-1], arm_1.body_indices[-1])), tet, arm_1, tet_1],
            r"The articulation of joints 0..2 joins worlds \[0, 1\]; an actor belongs to one world",
        ),
    ):
        with test.subTest(message=message):
            with test.assertRaisesRegex(ValueError, message):
                ActorTable._by_world(actors, counted, body_world, particle_world)
    # The batch that was edited back is admitted.
    test.assertEqual(ActorTable.from_model(basic()).world_count, 3)


def test_tets_of_several_worlds(test, device):
    """Each world numbers its own tets: two tets per world are tet 0 and tet 1 in every world."""
    template, _ = tet_builder(gravity=(0.0, 0.0, 0.0))
    alone = MonolithicLinearLayout.from_actors(ActorTable.from_model(template.finalize(device=device)))
    test.assertEqual([name for name, _, _ in alone.groups], ["global", "tet_0_x", "tet_1_x"])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(tet_builder(gravity=(0.0, 0.0, 0.0))[0], 3)
    model = builder.finalize(device=device)
    table = ActorTable.from_model(model)
    # The table counts the tets of one world; the Model numbers them world by world.
    test.assertEqual((table.world_count, table.tet_count, len(table.tets)), (3, 2, 6))
    test.assertEqual([list(table.world_tets(world)) for world in range(3)], [[0, 1], [2, 3], [4, 5]])
    test.assertEqual([actor.source_index for actor in table.tets], list(range(6)))
    test.assertEqual(table.actor_world, (0, 0, 1, 1, 2, 2))
    # Elements and faces carry the Model's tet number, world by world.
    test.assertEqual(sorted(set(table.element_tet)), list(range(6)))
    layout = MonolithicLinearLayout.from_actors(table)
    rows = table.world_rows
    test.assertEqual(
        layout.world_groups,
        tuple((world, name, start + world * rows, count) for world in range(3) for name, start, count in alone.groups),
    )
    # The tet rows are those of each world in turn, each at the template's place.
    first, count = alone.x_scalar_offset, 3 * alone.dynamic_particle_count
    test.assertEqual(
        layout.indices("tet").tolist(),
        [row for world in range(3) for row in range(first + world * rows, first + world * rows + count)],
    )
    test.assertEqual(alone.indices("tet").tolist(), list(range(first, first + count)))
    # All tet particles of all worlds have one radius; a world with another is named.
    test.assertEqual(tet_particle_radius(model, table), float(model.particle_radius.numpy()[0]))
    last = list(table.tets[4].particle_indices)

    def radius(values):
        values[last] += 1.0e-3

    with test.assertRaisesRegex(ValueError, "tet particles of all worlds require one radius: world 0 has .* world 2"):
        tet_particle_radius(_edited(model, "particle_radius", radius), table)
    model.particle_radius.assign(np.full(model.particle_count, model.particle_radius.numpy()[0]))
    # A tet without free particles has no rows; it still counts in its world, also as the last actor of a
    # world, where its rows would not tell its world.
    fixed, _ = tet_builder(gravity=(0.0, 0.0, 0.0))
    for particle in range(len(fixed.particle_q) // 2, len(fixed.particle_q)):
        fixed.particle_mass[particle] = 0.0
    single = MonolithicLinearLayout.from_actors(ActorTable.from_model(fixed.finalize(device=device)))
    test.assertEqual([name for name, _, _ in single.groups], ["global", "tet_0_x"])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(fixed, 2)
    held = ActorTable.from_model(builder.finalize(device=device))
    test.assertEqual([actor.dof_count > 0 for actor in held.tets], [True, False, True, False])
    both = MonolithicLinearLayout.from_actors(held)
    test.assertEqual(both.actor_worlds, (0, 0, 1, 1))
    test.assertEqual(
        both.world_groups,
        tuple(
            (world, name, start + world * held.world_rows, count)
            for world in range(2)
            for name, start, count in single.groups
        ),
    )
    # A layout given lists is the layout given tuples, and has the same group table.
    listed = MonolithicLinearLayout(
        0, 4, actor_ranges=[["tet", 0, 6], ["tet", 6, 6]], world_segments=[0, 6, 12], actor_worlds=[0, 1]
    )
    test.assertEqual(
        listed,
        MonolithicLinearLayout(
            0, 4, actor_ranges=(("tet", 0, 6), ("tet", 6, 6)), world_segments=(0, 6, 12), actor_worlds=(0, 1)
        ),
    )
    test.assertEqual([name for _, name, _, _ in listed.world_groups], ["global", "tet", "global", "tet"])
    with test.assertRaisesRegex(ValueError, "Actor worlds require the world of every actor range"):
        MonolithicLinearLayout(
            0, 4, actor_ranges=(("tet", 0, 6), ("tet", 6, 6)), world_segments=(0, 6, 12), actor_worlds=(1, 0)
        )
    # The order of the template's actors is chosen once and applies in every world; the tets of a world
    # stay contiguous in ascending order.
    with test.assertRaisesRegex(ValueError, "complete permutation of the 2 actors of one world"):
        ActorTable.from_model(model, actor_order=[0, 1, 2, 3, 4, 5])
    with test.assertRaisesRegex(ValueError, "contiguous in ascending tet order; position 0 holds tet 1"):
        ActorTable.from_model(model, actor_order=[1, 0])
    same = ActorTable.from_model(model, actor_order=[0, 1])
    test.assertEqual(same.identity, table.identity)


def test_actor_order_applies_in_every_world(test, device):
    """A permutation of the template's actors reorders every world the same way."""
    model = mws.build_model("floating", [0, 1, 2], device=device)
    table = ActorTable.from_model(model)
    # Shapes of the actors of a world are in that world; the ground is in none.
    test.assertEqual(
        [table.shape_world(shape) for shape in range(model.shape_count)], model.shape_world.numpy().tolist()
    )
    test.assertEqual(sorted(set(model.shape_world.numpy().tolist())), [-1, 0, 1, 2])
    swapped = ActorTable.from_model(model, actor_order=[1, 0])
    test.assertEqual([actor.kind for actor in table.actors], ["articulation", "rigid"] * 3)
    test.assertEqual([actor.kind for actor in swapped.actors], ["rigid", "articulation"] * 3)
    rows = table.world_rows
    for world in range(3):
        rigid, tree = swapped.actors[2 * world : 2 * world + 2]
        test.assertEqual((rigid.dof_start, tree.dof_start), (world * rows, world * rows + 6))
    layout = MonolithicLinearLayout.from_actors(swapped)
    names = [name for _, name, _, _ in layout.world_groups]
    test.assertEqual(names, ["global", "rigid_3_t", "rigid_3_r", "articulation"] * 3)


def _block_and_ball(worlds, device):
    """The soft block with two free balls its faces may touch and a static box, in every world.

    A wall of no world is listed before the worlds and the ground after them.
    """
    template = newton.ModelBuilder(gravity=mws.GRAVITY)
    mws._soft_block(template)
    for k, height in enumerate((0.06, 0.11)):
        pose = wp.transform((0.0, 0.0, height), wp.quat_identity())
        ball = template.add_link(xform=pose, label=f"ball_{k}")
        template.add_articulation([template.add_joint_free(ball, parent_xform=pose)])
        template.add_shape_sphere(ball, radius=0.02, cfg=template.ShapeConfig(density=500.0, margin=1.0e-4))
    static = template.ShapeConfig(density=0.0, has_particle_collision=False)
    template.add_shape_box(
        body=-1, xform=wp.transform((0.2, 0.0, 0.05), wp.quat_identity()), hx=0.02, hy=0.02, hz=0.05, cfg=static
    )
    builder = newton.ModelBuilder(gravity=mws.GRAVITY)
    builder.add_shape_box(
        body=-1, xform=wp.transform((-0.3, 0.0, 0.05), wp.quat_identity()), hx=0.02, hy=0.2, hz=0.05, cfg=static
    )
    builder.replicate(template, len(worlds))
    for model_world, world in enumerate(worlds):
        # Each world its own ball size and margin, so that the numbers of the samples differ by world.
        for shape in mws._members(builder.shape_world, model_world):
            if builder.shape_body[shape] >= 0:
                builder.shape_scale[shape] = (0.02 + 0.001 * world, 0.0, 0.0)
                builder.shape_margin[shape] = 1.0e-4 * (1 + world)
    builder.add_shape_plane(body=-1, width=0.0, length=0.0, cfg=static, label="ground")
    return builder.finalize(device=device)


def _local_shapes(model, world):
    """Name each shape a world sees by its place among the world's shapes or among the shapes of no world."""
    names, shape_world = {-1: -1}, model.shape_world.numpy()
    for label, members in (("own", np.flatnonzero(shape_world == world)), ("static", np.flatnonzero(shape_world < 0))):
        names.update({int(shape): (label, place) for place, shape in enumerate(members)})
    return names


def _same_rows(test, ours, theirs, name):
    """Compare two long lists, naming the first row that differs (assertEqual would print them whole)."""
    test.assertEqual(len(ours), len(theirs), name)
    if ours != theirs:
        row = next(i for i, (a, b) in enumerate(zip(ours, theirs, strict=True)) if a != b)
        test.fail(f"{name} differ first at row {row}: {ours[row]} and {theirs[row]}")


def test_contact_samples_by_world(test, device):
    """The sample table holds each world's samples as the world has them alone; no sample joins two worlds."""
    builds = [(kind, lambda worlds, kind=kind: mws.build_model(kind, worlds, device=device)) for kind in _kinds(device)]
    builds.append(("block and ball", lambda worlds: _block_and_ball(worlds, device)))
    for kind, build in builds:
        for worlds in WORLD_SETS[1:]:
            model = build(worlds)
            table = ActorTable.from_model(model)
            samples = ContactSamples(model, table, radius=mws.PARTICLE_RADIUS, base_triplet_count=0)
            sample_world = samples.sample_worlds()
            keys = np.asarray(samples.keys, dtype=np.int64).reshape(-1, 4)
            shape_world, rows = model.shape_world.numpy(), table.world_rows
            triangles = model.tri_indices.numpy() if model.tri_count else np.empty((0, 3), dtype=np.int32)
            face_world = model.particle_world.numpy()[triangles[:, 0]]
            faces = len(triangles) // len(worlds)
            with test.subTest(kind=kind, worlds=len(worlds)):
                test.assertEqual(samples.world_count, len(worlds))
                test.assertGreater(samples.count, 0)
                # Both ends of a sample are in the sample's world, or a shape of no world.
                tet_face = keys[:, 0] < 0
                source_world = shape_world[keys[:, 0]]
                source_world[tet_face] = face_world[keys[tet_face, 2]]
                test.assertTrue(np.array_equal(source_world, sample_world))
                target_world = shape_world[keys[:, 1]]
                test.assertTrue(np.all((target_world == sample_world) | (target_world < 0)))
                # Supports stay within the world's rows.
                for world, columns in zip(sample_world.tolist(), samples.supports, strict=True):
                    test.assertTrue(all(world * rows <= column < (world + 1) * rows for column in columns))
                for world, index in enumerate(worlds):
                    single = build([index])
                    single_table = ActorTable.from_model(single)
                    alone = ContactSamples(single, single_table, radius=mws.PARTICLE_RADIUS, base_triplet_count=0)
                    trees = [actor for actor in single_table.actors if actor.kind == "articulation"]
                    tree_rows = {row for a in trees for row in range(a.dof_start, a.dof_start + a.dof_count)}
                    jacobian = sum(len(a.body_indices) * a.dof_count for a in trees)
                    test.assertEqual(samples.count, alone.count * len(worlds))
                    own = np.flatnonzero(sample_world == world)
                    ours, theirs = _local_shapes(model, world), _local_shapes(single, 0)
                    _same_rows(
                        test,
                        [
                            (ours[a], ours[b], face - world * faces if a < 0 else face, slot)
                            for a, b, face, slot in keys[own].tolist()
                        ],
                        [(theirs[a], theirs[b], face, slot) for a, b, face, slot in alone.keys],
                        "keys",
                    )
                    for name in ("points", "normals", "weights", "offsets"):
                        test.assertTrue(np.array_equal(getattr(samples, name)[own], getattr(alone, name)), name)
                    _same_rows(
                        test,
                        [tuple(column - world * rows for column in samples.supports[i]) for i in own],
                        alone.supports,
                        "supports",
                    )
                    # A selector of a tree row names an entry of the packed Jacobians, which hold the worlds'
                    # trees in turn; every other selector is local to its end.
                    _same_rows(
                        test,
                        [
                            tuple(
                                (end, entry - world * jacobian if column - world * rows in tree_rows else entry)
                                for column, (end, entry) in zip(samples.supports[i], samples.selectors[i], strict=True)
                            )
                            for i in own
                        ],
                        alone.selectors,
                        "selectors",
                    )


def test_sample_counts_that_differ_by_world(test, device):
    """A capsule's samples follow its proportions: worlds whose capsules differ in them are refused by name."""
    if device.is_cuda:
        test.skipTest("Host sample table; covered on CPU")

    def table(scale):
        model = mws.build_model("capsule", [0, 1], device=device)
        capsule = int(np.flatnonzero(model.shape_type.numpy() == int(newton.GeoType.CAPSULE))[1])
        test.assertEqual(int(model.shape_world.numpy()[capsule]), 1)
        scales = model.shape_scale.numpy()
        scales[capsule, :2] *= scale
        model.shape_scale.assign(scales)
        return capsule, lambda: ContactSamples(model, ActorTable.from_model(model), radius=0.0, base_triplet_count=0)

    # The same proportions at another size: as many samples, world by world.
    _, build = table((1.5, 1.5))
    samples = build()
    test.assertEqual(samples.world_spans[1][1] * 2, samples.count)
    test.assertEqual(np.bincount(samples.sample_worlds()).tolist(), [samples.count // 2] * 2)
    # A longer capsule in world 1 has more bands of samples.
    capsule, build = table((1.0, 5.0 / 3.0))
    with test.assertRaisesRegex(
        ValueError, rf"World 1 differs from world 0 in the contact samples of shape {capsule} \(CAPSULE\): \d+ and \d+"
    ):
        build()


def test_trees_of_several_worlds(test, device):
    """Trees of several worlds are packed world by world; each world's kinematics are those it has alone."""
    worlds = WORLD_SETS[2]
    model = mws.build_model("basic", worlds, device=device)
    arms = [actor for actor in ActorTable.from_model(model).actors if actor.kind == "articulation"]
    for dtype in (wp.float64, wp.float32):
        batch = _TreeKinematics(model, actors=arms, dtype=dtype)
        test.assertEqual(batch.tree_count, len(worlds))
        batch.evaluate(batch.gather_q(model.state()))
        for world, index in enumerate(worlds):
            single = mws.build_model("basic", [index], device=device)
            arm = [actor for actor in ActorTable.from_model(single).actors if actor.kind == "articulation"]
            alone = _TreeKinematics(single, actors=arm, dtype=dtype)
            alone.evaluate(alone.gather_q(single.state()))
            bodies, count = alone.bodies, alone.count
            for name, size in (("poses", bodies), ("com", bodies), ("rotations", bodies), ("pivots", alone.joints)):
                ours = getattr(batch, name).numpy()[world * size : (world + 1) * size]
                test.assertTrue(np.array_equal(ours, getattr(alone, name).numpy()), name)
            for name in ("jt", "jw"):
                ours = (
                    getattr(batch, name).numpy().reshape(-1, 3)[world * bodies * count : (world + 1) * bodies * count]
                )
                test.assertTrue(np.array_equal(ours, getattr(alone, name).numpy().reshape(-1, 3)), name)
    # Floating trees pack the same way: one root per world, first in its tree.
    model = mws.build_model("floating", [0, 1, 2], device=device)
    arms = [actor for actor in ActorTable.from_model(model).actors if actor.kind == "articulation"]
    batch = _TreeKinematics(model, actors=arms)
    test.assertEqual((batch.tree_count, batch.floating_count), (3, 3))
    # A tree whose bodies lie in two worlds, and trees that are not listed world by world, are refused.
    worlds_of = model.body_world.numpy().copy()
    moved = worlds_of.copy()
    moved[arms[1].body_indices[-1]] = 2
    model.body_world.assign(moved)
    with test.assertRaisesRegex(ValueError, r"each tree in one world: tree 1 has bodies in worlds \[1, 2\]"):
        _TreeKinematics(model, actors=arms)
    model.body_world.assign(worlds_of)
    with test.assertRaisesRegex(ValueError, "trees of several worlds listed world by world"):
        _TreeKinematics(model, actors=arms[::-1])


def test_replicas_share_sdf_assets(test, device):
    """A world whose shape names another SDF asset is refused; replicated mesh shapes name one asset."""
    kind = "convex" if device.is_cuda else "capsule"
    model = mws.build_model(kind, [0, 1], device=device)
    index = model._shape_sdf_index.numpy()
    first = world_admission.WorldRanges(model).ranges["shape"]
    if device.is_cuda:
        # The hull has an SDF, built once: both worlds name it.
        test.assertGreaterEqual(index[first[0, 0] : first[0, 1]].max(), 0)
        test.assertTrue(np.array_equal(index[first[0, 0] : first[0, 1]], index[first[1, 0] : first[1, 1]]))
        test.assertEqual(ActorTable.from_model(model).world_count, 2)

    def other(values):
        values[first[1, 0]] += 1

    with test.assertRaisesRegex(ValueError, "World 1 differs from world 0 in Model._shape_sdf_index$"):
        ActorTable.from_model(_edited(model, "_shape_sdf_index", other))


def test_solver_refuses_several_worlds(test, device):
    """What several worlds do not support is refused by name, all of it at once; then the worlds themselves."""
    if device.is_cuda:
        test.skipTest("Host checks of the constructor; covered on CPU")
    model = mws.build_model("basic", [0, 1], device=device)
    given = {
        "cloth_inputs": ({},),
        "cable_inputs": ({},),
        "cloth_contact": {},
        "cable_contact": {},
        "self_collision": {},
        "tet_contact": {},
    }
    names = {"cloth_inputs": r"cloth actors \(cloth_inputs\)", "cable_inputs": r"cable actors \(cable_inputs\)"}
    for option, value in given.items():
        with test.subTest(option=option):
            with test.assertRaisesRegex(
                ValueError, f"A Model of several worlds does not support {names.get(option, option)};"
            ):
                mws.make_solver(model, "basic", **{option: value})
    with test.assertRaisesRegex(
        ValueError,
        r"does not support cloth actors \(cloth_inputs\), cable actors \(cable_inputs\), cloth_contact, "
        "cable_contact, self_collision, tet_contact;",
    ):
        mws.make_solver(model, "basic", **given)
    # A world that is not a replica is reported before the worlds are refused as such.
    particles = world_admission.WorldRanges(model).ranges["particle"][1]

    def fixed(values):
        values[particles[0] + 7] = 0.0

    with test.assertRaisesRegex(ValueError, "World 1 differs from world 0 in which particles are fixed"):
        mws.make_solver(_edited(mws.build_model("basic", [0, 1], device=device), "particle_inv_mass", fixed), "basic")
    with test.assertRaisesRegex(ValueError, "does not solve several worlds yet: the Model has 2 worlds"):
        mws.make_solver(model, "basic")
    # One world is asked nothing: the same options reach their own checks.
    world_admission.refuse_unsupported(mws.build_model("basic", [0], device=device), **dict.fromkeys(given, True))


class TestActorMultiWorld(unittest.TestCase):
    pass


for function in (
    test_worlds_are_the_template_moved,
    test_worlds_that_differ_are_named,
    test_tets_of_several_worlds,
    test_actor_order_applies_in_every_world,
    test_contact_samples_by_world,
    test_sample_counts_that_differ_by_world,
    test_trees_of_several_worlds,
    test_replicas_share_sdf_assets,
    test_solver_refuses_several_worlds,
):
    add_function_test(TestActorMultiWorld, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
