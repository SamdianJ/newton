# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact of Models of several worlds: each world's samples and candidates are those it has alone."""

import itertools
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import contact as contact_kernels
from newton._src.solvers.monolithic import contact_batch
from newton._src.solvers.monolithic.actors import ActorTable, articulation_support, articulation_view
from newton._src.solvers.monolithic.articulation import _TreeKinematics
from newton._src.solvers.monolithic.bsr import ASSEMBLY_STRUCTS, _create_triplets
from newton._src.solvers.monolithic.contact import CHUNK_FLAG_HEADER, _chunk_failed, _failure
from newton._src.solvers.monolithic.contact_pipeline import _SpatialContactObjective
from newton._src.solvers.monolithic.contact_pool import _ContactPool, _ContactRows
from newton._src.solvers.monolithic.contact_query import _ContactQuery
from newton._src.solvers.monolithic.contact_spatial import _ContactSpatial
from newton._src.solvers.monolithic.linear_types import MonolithicLinearLayout
from newton.solvers.experimental.monolithic import build_smooth_sdf
from newton.tests.test_monolithic_contact_pool import assign_contacts, contact_payload, row_inputs
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference import multi_world_scenes as mws

WORLD_SETS = ([0, 1], [3, 0, 5, 1, 2])
# How far the first body of a rigid scene sinks into the ground and the second into the first [m], before the
# world's own step: the capsule scene starts 0.1 mm clear, the hull scene 0.5 mm and 1 mm.
RIGID_PRESS = {"capsule": (2.0e-4, 2.0e-4), "convex": (7.0e-4, 1.3e-3)}
# Travel of the prismatic joint that brings the tip ball onto the block [m].
PRESS = 0.003


def _objective(kind, worlds, device, dtype=wp.float64, model=None, **options):
    """The contact objective of a scene's Model, built as the solver builds it; its pool is not allocated yet."""
    model = mws.build_model(kind, worlds, device=device) if model is None else model
    table = ActorTable.from_model(model)
    layout = MonolithicLinearLayout.from_actors(table)
    arms = [actor for actor in table.actors if actor.kind == "articulation"]
    mapping = np.full(model.particle_count, -1, dtype=np.int32)
    dynamic = model.particle_inv_mass.numpy() > 0
    mapping[dynamic] = np.arange(np.count_nonzero(dynamic))
    if kind == "convex":
        # The hull is a mesh target: its distance comes from the smooth field of the Model's SDF.
        options["smooth_sdf"] = build_smooth_sdf(model).for_precision(dtype)
    contact = _SpatialContactObjective(
        model,
        mapping,
        q_dof_count=layout.q_dof_count,
        layout=layout,
        articulation_actor=articulation_view(arms),
        actors=table,
        normal_stiffness=1.0e7,
        friction_coefficient=0.5,
        friction_velocity_scale=0.01,
        smoothing_width=1.0e-4,
        particle_radius=mws.PARTICLE_RADIUS if kind == "basic" else 0.0,
        dtype=dtype,
        **options,
    )
    return model, table, layout, arms, contact


def _world_energy(result, world, count):
    """The two energy rows of a world followed by its two absolute rows."""
    return np.r_[result[2 * world : 2 * world + 2], result[2 * count + 2 * world : 2 * count + 2 * world + 2]]


def _world_triplets(contact, world, rows, zeros=False):
    """Tangent entries of the rows of one world, as sorted (row, column, value) relative to the world.

    Entries of value zero are left out unless ``zeros`` is set: a void world keeps its entries with value zero.
    """
    records = contact.pool.records
    count = int(records.triplet_count.numpy()[0])
    row, column = records.triplet_rows.numpy()[:count], records.triplet_columns.numpy()[:count]
    values = records.triplet_values.numpy()[:count]
    own = (row >= world * rows) & (row < (world + 1) * rows)
    if not zeros:
        own &= values != 0
    entries = zip(
        (row[own] - world * rows).tolist(), (column[own] - world * rows).tolist(), values[own].tolist(), strict=True
    )
    return sorted(entries)


class _Contact:
    """The contact objective of a basic-scene Model with its spatial query, built as the solver builds them."""

    def __init__(self, worlds, device, dtype=wp.float64, factor_capacity=None, **options):
        self.model, self.table, self.layout, arms, self.contact = _objective("basic", worlds, device, dtype, **options)
        model = self.model
        share = self.contact.count // len(worlds)
        self.contact.initialize_pool(3 * share if factor_capacity is None else factor_capacity, use_cuda_graph=False)
        self.kinematics = k = _TreeKinematics(model, actors=arms, dtype=dtype)
        state = model.state()
        # Lower every arm until its tip ball presses the block: the block's faces then have the ball, a shape
        # of their own world, among their candidates.
        q = k.gather_q(state).numpy().copy()
        q[:: len(q) // len(worlds)] -= [PRESS + 0.005 * (index % 2) for index in worlds]
        # Worlds of odd index swing the elbow, which carries the ball to other faces of the block.
        q[1 :: len(q) // len(worlds)] += [1.0 * (index % 2) for index in worlds]
        self.q = wp.array(q, dtype=dtype, device=device)
        k.evaluate(self.q)
        self.x = wp.array(state.particle_q.numpy(), dtype=self.contact.vector, device=device)
        self.spatial = _ContactSpatial(
            self.contact._batch, k, self.q, self.x, k.poses, capacity=self.contact.candidate_capacity
        )

    def evaluate(self):
        """Begin a step at the pressed state and evaluate contact there, through the objective as the solver does."""
        k, contact = self.kinematics, self.contact
        state = (self.x, k.poses, k.com, k.jt, k.jw)
        contact.begin_step(*state, kinematics=k, q0=self.q)
        contact.refresh(self.q, self.x, rigid_com=None)
        contact.evaluate(*state, dt=mws.DT)
        return contact

    def candidates(self):
        """Sample identities of the current candidates, ascending."""
        self.spatial.update(self.q, self.x)
        test_dropped = self.spatial.check(warn=False)
        count = int(self.spatial.count.numpy()[0])
        return self.spatial.identities.numpy()[:count].astype(np.int64), test_dropped

    def sample_worlds(self):
        """World of every sample identity: the tet face samples by their face, then the actor samples."""
        contact = self.contact
        _, faces, _ = contact.legacy_samples()
        triangles = self.model.tri_indices.numpy()
        face_world = self.model.particle_world.numpy()[triangles[:, 0]]
        legacy = np.maximum(face_world[faces], 0) if len(faces) else np.empty(0, dtype=np.int64)
        return np.r_[legacy, contact.actor_samples.sample_worlds()]


class _RigidContact:
    """Contact of a scene of free rigid bodies (capsule, convex hull), each world pressed by its own depth."""

    def __init__(self, kind, worlds, device, dtype=wp.float64):
        self.model, self.table, _, _, self.contact = _objective(kind, worlds, device, dtype)
        contact, model = self.contact, self.model
        contact.initialize_pool(3 * contact.count, use_cuda_graph=False)
        self.kinematics = k = _TreeKinematics(model, actors=[], dtype=dtype)
        self.q = wp.zeros(0, dtype=dtype, device=device)
        k.evaluate(self.q)
        self.x = wp.zeros(0, dtype=contact.vector, device=device)
        rigid = [actor for actor in self.table.actors if actor.kind == "rigid"]
        per_world = len(rigid) // len(worlds)
        poses, com = model.body_q.numpy().astype(np.float64), model.body_com.numpy().astype(np.float64)
        centers, rotations = [], []
        for place, actor in enumerate(rigid):
            body = actor.body_indices[0]
            # The Model stores single precision: renormalize the rotation in double.
            poses[body, 3:] /= np.linalg.norm(poses[body, 3:])
            position, (x, y, z, w) = poses[body, :3], poses[body, 3:]
            u, v = np.array([x, y, z]), com[body]
            center = position + v + 2.0 * np.cross(u, np.cross(u, v) + w * v)
            # The first body of a world sinks into the ground and the second into the first, by the world's depth.
            step = 1.0e-4 * (worlds[place // per_world] % 3)
            first, second = RIGID_PRESS[kind]
            center[2] -= (first + step) if place % per_world == 0 else (first + second + 2.0 * step)
            centers.append(center)
            rotations.append(poses[body, 3:])
        quaternion = wp.quatd if dtype == wp.float64 else wp.quat
        self.rigid = {
            "rigid_com": wp.array(np.array(centers), dtype=contact.vector, device=device),
            "rigid_rotation": wp.array(np.array(rotations), dtype=quaternion, device=device),
        }

    def evaluate(self):
        """Candidates at the pressed state and the contact evaluated on them."""
        k, contact = self.kinematics, self.contact
        state = (self.x, k.poses, k.com, k.jt, k.jw)
        contact.begin_step(*state, kinematics=k, q0=self.q, **self.rigid)
        contact.refresh(self.q, self.x, rigid_com=self.rigid["rigid_com"])
        contact.evaluate(*state, dt=mws.DT, **self.rigid)
        spatial = contact._spatial
        count = int(spatial.count.numpy()[0])
        return contact, spatial.identities.numpy()[:count].astype(np.int64)


def energy_ptr(contact):
    return contact.pool.energy.result.ptr


def energy_size(contact):
    return wp.types.type_size_in_bytes(contact.pool.energy.result.dtype)


def test_rigid_shapes_by_world(test, device):
    """Capsule sources and targets, and a convex hull target (CUDA): each world as it is alone."""
    kinds = ("capsule", "convex") if device.is_cuda else ("capsule",)
    for kind in kinds:
        for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
            worlds = [3, 0, 5, 1]
            count = len(worlds)
            batch = _RigidContact(kind, worlds, device, dtype)
            contact, found = batch.evaluate()
            sample_world = contact.actor_samples.sample_worlds()
            rows, per_world = batch.table.world_rows, contact.count // count
            residual, energy = contact.residual.numpy(), contact.pool.energy.result.numpy()
            force = contact.pool.force.result.numpy()
            bodies = batch.model.body_count // count
            test.assertEqual(contact.flags.numpy().tolist(), [0] * count)
            test.assertTrue(np.all(contact.pool.status.numpy() == 0))
            for world, index in enumerate(worlds):
                single, expected = _RigidContact(kind, [index], device, dtype).evaluate()
                with test.subTest(kind=kind, dtype=native.__name__, world=world):
                    test.assertEqual(single.flags.numpy().tolist(), [0])
                    test.assertTrue(np.array_equal(found[sample_world[found] == world] - world * per_world, expected))
                    part = residual[world * rows : (world + 1) * rows]
                    test.assertGreater(np.count_nonzero(part), 0)
                    test.assertEqual(part.tobytes(), single.residual.numpy().tobytes())
                    test.assertEqual(
                        _world_energy(energy, world, count).tobytes(), single.pool.energy.result.numpy().tobytes()
                    )
                    test.assertEqual(
                        force[6 * bodies * world : 6 * bodies * (world + 1)].tobytes(),
                        single.pool.force.result.numpy().tobytes(),
                    )
            test.assertGreater(len({residual[w * rows : (w + 1) * rows].tobytes() for w in range(count)}), 1)
            kinds_found = set(contact.actor_samples.pair_kinds.values())
            test.assertLessEqual({"R-R", "rigid-static"}, kinds_found)


def test_contact_rows_by_world(test, device):
    """Evaluated through the batches: each world's residual rows, energy and forces are those it has alone."""
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        for worlds in WORLD_SETS:
            count = len(worlds)
            batch = _Contact(worlds, device, dtype)
            contact = batch.evaluate()
            rows = batch.table.world_rows
            particles, bodies = batch.model.particle_count // count, batch.model.body_count // count
            residual, energy = contact.residual.numpy(), contact.pool.energy.result.numpy()
            force, magnitude = contact.pool.force.result.numpy(), contact.pool.magnitude.numpy()
            status = contact.pool.status.numpy().reshape(count, 3)
            test.assertTrue(np.all(status == 0), status)
            test.assertEqual(contact.flags.numpy().tolist(), [0] * count)
            if count > 2:
                # One class of candidates of the batch is cut into several chunks; chunks are cut class by class.
                test.assertGreater(max(contact._spatial.mode_counts), contact._batch.batch_capacity)
            # Two energy terms of every world, world by world, in storage that is bound once.
            test.assertEqual((contact.energy.shape, contact.absolute_energy.shape), ((2 * count,),) * 2)
            test.assertTrue(contact.energy.is_contiguous and contact.absolute_energy.is_contiguous)
            test.assertEqual(
                (contact.energy.ptr, contact.absolute_energy.ptr - contact.energy.ptr),
                (energy_ptr(contact), 2 * count * energy_size(contact)),
            )
            test.assertEqual(contact.pool.payload_bytes, sum(a.capacity for a in contact.pool.buffers()))
            admitted = contact.pool.records.admitted.numpy()
            for world, index in enumerate(worlds):
                alone = _Contact([index], device, dtype)
                single = alone.evaluate()
                with test.subTest(dtype=native.__name__, worlds=count, world=world):
                    test.assertEqual(single.flags.numpy()[0], 0)
                    # Each class of candidates of a world alone fits one chunk.
                    test.assertLessEqual(max(single._spatial.mode_counts), single._batch.batch_capacity)
                    expected = single.residual.numpy()
                    test.assertGreater(np.count_nonzero(expected), 0)
                    test.assertEqual(residual[world * rows : (world + 1) * rows].tobytes(), expected.tobytes())
                    test.assertEqual(
                        magnitude[world * rows : (world + 1) * rows].tobytes(), single.pool.magnitude.numpy().tobytes()
                    )
                    test.assertEqual(
                        _world_energy(energy, world, count).tobytes(), single.pool.energy.result.numpy().tobytes()
                    )
                    theirs = single.pool.force.result.numpy()
                    ours = np.r_[
                        force[3 * particles * world : 3 * particles * (world + 1)],
                        force[3 * particles * count :][6 * bodies * world : 6 * bodies * (world + 1)],
                    ]
                    test.assertEqual(ours.tobytes(), theirs.tobytes())
                    test.assertEqual(int(admitted[world]), int(single.pool.records.admitted.numpy()[0]))
                    # The tangent entries on the world's rows, whatever their place in the dense records.
                    test.assertEqual(_world_triplets(contact, world, rows), _world_triplets(single, 0, rows))
                    # With the entries of value zero as well: a live world holds no entry it does not hold alone.
                    test.assertEqual(
                        _world_triplets(contact, world, rows, zeros=True), _world_triplets(single, 0, rows, zeros=True)
                    )
                    # The share of a world is what the world's own pool holds.
                    test.assertEqual(contact.pool.capacity, single.pool.capacity)
                    test.assertEqual(contact.pool.support_capacity, count * single.pool.support_capacity)
                    test.assertGreater(int(admitted[world]), 0)
            # The worlds are not copies of one another.
            test.assertGreater(len({residual[w * rows : (w + 1) * rows].tobytes() for w in range(count)}), 1)
            k = batch.kinematics
            with test.assertRaisesRegex(
                ValueError, "reference evaluation sums over all samples; it supports one world"
            ):
                contact._batch.evaluate_reference(batch.x, k.poses, k.com, k.jt, k.jw, dt=mws.DT)
            if count == 2 and dtype == wp.float64:
                # A factor capacity that is smaller but holds every world's contacts gives the same rows.
                # The limit counts three factors for each unit of support a world asks for.
                requested = contact.pool.records.requested.numpy()
                share = 3 * (int(requested.max()) + 8)
                smaller = _Contact(worlds, device, dtype, factor_capacity=share).evaluate()
                test.assertLess(smaller.pool.capacity, contact.pool.capacity)
                test.assertTrue(np.all(smaller.pool.status.numpy() == 0))
                test.assertEqual(smaller.residual.numpy().tobytes(), residual.tobytes())
                test.assertEqual(smaller.pool.energy.result.numpy().tobytes(), energy.tobytes())


def test_geometry_failures_stay_in_their_world(test, device):
    """A sample whose geometry is not finite fails its world; the other worlds' rows are those they have alone."""
    worlds = [3, 0, 5]
    count = len(worlds)
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        alone = []
        for index in worlds:
            single = _Contact([index], device, dtype).evaluate()
            alone.append((single.residual.numpy().tobytes(), single.pool.energy.result.numpy().tobytes()))
        batch = _Contact(worlds, device, dtype)
        contact = batch.evaluate()
        rows, particles = batch.table.world_rows, batch.model.particle_count // count
        test.assertEqual(contact.flags.numpy().tolist(), [0] * count)
        admitted = contact.pool.records.admitted.numpy().tolist()
        good = batch.x.numpy()
        k = batch.kinematics
        for place in range(count):
            # The highest particle of the world's block is under the ball: a trial that sends it to infinity.
            own = np.arange(place * particles, (place + 1) * particles)
            top = int(own[np.argmax(good[own, 2])])
            bad = good.copy()
            bad[top, 2] = np.inf
            x = wp.array(bad, dtype=contact.vector, device=device)
            contact.evaluate(x, k.poses, k.com, k.jt, k.jw, dt=mws.DT)
            flags, seen = contact.flags.numpy(), contact._batch.flag_seen.numpy()
            status = contact.pool.status.numpy().reshape(count, 3)
            residual, energy = contact.residual.numpy(), contact.pool.energy.result.numpy()
            magnitude, force = contact.pool.magnitude.numpy(), contact.pool.force.result.numpy()
            records = contact.pool.records
            contacts = int(records.count.numpy()[0])
            # Published contacts by world: the mask is kept by staging slot, the world comes from the identity.
            published = records.accepted.numpy()[records.source_slots.numpy()[:contacts]]
            contact_world = batch.sample_worlds()[records.identities.numpy()[:contacts].astype(np.int64)]
            published = np.bincount(contact_world[published != 0], minlength=count)
            for world in range(count):
                with test.subTest(dtype=native.__name__, place=place, world=world):
                    part = residual[world * rows : (world + 1) * rows]
                    if world == place:
                        # Whichever code the geometry gives an infinite point, it is the world's own, and
                        # among the codes reported for that world.
                        test.assertNotEqual(int(flags[world]), 0)
                        test.assertTrue(int(seen[world]) & (1 << int(flags[world])), f"{flags} {seen}")
                        test.assertNotEqual(int(status[world, 2]), 0)
                        test.assertFalse(part.any())
                        test.assertFalse(_world_energy(energy, world, count).any())
                        test.assertFalse(magnitude[world * rows : (world + 1) * rows].any())
                        test.assertFalse(force[3 * particles * world : 3 * particles * (world + 1)].any())
                        test.assertEqual(_world_triplets(contact, world, rows), [])
                        test.assertEqual(int(published[world]), 0)
                    else:
                        test.assertEqual((int(flags[world]), int(seen[world]), int(status[world, 2])), (0, 0, 0))
                        test.assertEqual((part.tobytes(), _world_energy(energy, world, count).tobytes()), alone[world])
                        test.assertEqual(int(published[world]), admitted[world])
                        test.assertGreater(admitted[world], 0)
            # A step that starts at the bad state flags the same world alone.
            contact._batch.begin_step(x, k.poses, k.com, k.jt, k.jw)
            started = contact.start_flags.numpy()
            test.assertEqual([int(v != 0) for v in started], [int(w == place) for w in range(count)])
            codes = contact._batch.start_flag_seen.numpy()
            test.assertEqual([int(v != 0) for v in codes], [int(w == place) for w in range(count)])
            contact._batch.begin_step(batch.x, k.poses, k.com, k.jt, k.jw)
        contact._batch.begin_step(batch.x, k.poses, k.com, k.jt, k.jw)
        test.assertEqual(contact.start_flags.numpy().tolist(), [0] * count)
        test.assertEqual(contact._batch.start_flag_seen.numpy().tolist(), [0] * count)
        # The next evaluation at the good state is whole again.
        contact.evaluate(batch.x, k.poses, k.com, k.jt, k.jw, dt=mws.DT)
        test.assertEqual(contact.flags.numpy().tolist(), [0] * count)
        test.assertEqual(contact._batch.flag_seen.numpy().tolist(), [0] * count)
        # So is the last chunk it staged: no status and no reported code of any world is left from the bad ones.
        chunk = contact._batch._flags.numpy()
        test.assertEqual(chunk[:4].tolist(), [0, 2147483647, 0, count])
        test.assertFalse(chunk[CHUNK_FLAG_HEADER : CHUNK_FLAG_HEADER + 2 * count].any())
        for world in range(count):
            test.assertEqual(contact.residual.numpy()[world * rows : (world + 1) * rows].tobytes(), alone[world][0])


@wp.kernel
def _report_samples(flags: wp.array[int], keys: wp.array[int], codes: wp.array[int]):
    i = wp.tid()
    _failure(flags, keys[i], codes[i])


@wp.kernel
def _staging_void(flags: wp.array[int], result: wp.array[int]):
    i = wp.tid()
    result[i] = wp.where(_chunk_failed(flags, i), 1, 0)


def test_reported_codes_stay_in_their_world(test, device):
    """The codes a chunk's failed samples report are kept by world, through the merge into the batch and the pool.

    A status is the largest code of its world; a smaller one behind it (a nonfinite sample behind a rejected
    geometry) shows only in the codes reported. Both belong to the world of the sample: the other worlds of
    the chunk, of the batch and of the pool records stay clean, and the staging of their samples stands.
    """
    unset = 2147483647
    nonfinite, geometry, uncertified = (1 << 1), (1 << 2), (1 << 5)
    count, sample_world = 3, [0, 1, 1, 2, 2]

    def staged():
        chunk = np.zeros(CHUNK_FLAG_HEADER + 2 * count + len(sample_world), dtype=np.int32)
        chunk[1], chunk[3] = unset, count
        chunk[CHUNK_FLAG_HEADER + 2 * count :] = sample_world
        return wp.array(chunk, dtype=int, device=device)

    def report(flags, keys, codes):
        arrays = [wp.array(values, dtype=int, device=device) for values in (keys, codes)]
        wp.launch(_report_samples, len(keys), [flags, *arrays], device=device)
        values = flags.numpy()
        worlds = values[CHUNK_FLAG_HEADER : CHUNK_FLAG_HEADER + 2 * count].reshape(2, count).tolist()
        void = wp.zeros(len(sample_world), dtype=int, device=device)
        wp.launch(_staging_void, void.size, [flags, void], device=device)
        test.assertEqual(values[CHUNK_FLAG_HEADER + 2 * count :].tolist(), sample_world)
        test.assertEqual(int(values[3]), count)
        return values[:3].tolist(), worlds[0], worlds[1], void.numpy().tolist()

    # World 1: a rejected geometry (sample 1) and a nonfinite sample (2). World 2: an uncertified boundary (4).
    flags = staged()
    summary, status, codes, void = report(flags, [1, 2, 4], [2, 1, 5])
    test.assertEqual(summary, [5, 1, nonfinite | geometry | uncertified])
    test.assertEqual(status, [0, 2, 5])
    test.assertEqual(codes, [0, nonfinite | geometry, uncertified])
    test.assertEqual(void, [0, 1, 1, 1, 1])
    # The next chunk starts clean: the status, sample and codes of the chunk and of every world; the world
    # count and the samples' worlds stay.
    wp.launch(contact_kernels._reset_chunk_flags, CHUNK_FLAG_HEADER + 2 * count, [flags], device=device)
    test.assertEqual(flags.numpy().tolist(), staged().numpy().tolist())
    summary, status, codes, void = report(flags, [1, 2, 4], [2, 1, 5])
    test.assertEqual((status, codes), ([0, 2, 5], [0, nonfinite | geometry, uncertified]))
    # A failure that names no sample of the chunk is that of every world.
    summary, status, codes, void = report(staged(), [-1], [2])
    test.assertEqual((summary, status, codes, void), ([2, -1, geometry], [2] * count, [geometry] * count, [1] * 5))

    contact = _Contact([3, 0, 5], device).evaluate()
    records = contact.pool.records
    ids = wp.array(np.arange(10, 15, dtype=np.uint64), dtype=wp.uint64, device=device)

    def arrays(status, codes, key):
        return [wp.array(values, dtype=int, device=device) for values in (status, codes, [key])]

    try:
        # The merge of that chunk: each world's status and codes, the smallest sample, and the pool's record bits
        # (4 for a nonfinite sample, 16 for any other code).
        status, codes, key = arrays([0] * count, [0] * count, unset)
        records.flags.zero_()

        def merge(chunk, stop):
            inputs = [status, codes, key, chunk, ids, records, stop]
            wp.launch(contact_batch._merge_contact_chunk_flags, count, inputs, device=device)
            arrays = (status, codes, key, records.flags)
            return tuple(array.numpy().tolist() for array in arrays)

        merged = merge(flags, 1)
        test.assertEqual(merged, ([0, 2, 5], [0, nonfinite | geometry, uncertified], [11], [0, 4 | 16, 16]))
        # A later chunk of the same evaluation: world 0 fails for the first time (sample 0, a rejected
        # geometry), world 2 reports a nonfinite sample (3) after its failure. In an evaluation of a sparse
        # selection the world that had failed takes nothing more, as its staging ends alone; the sample is
        # still the batch's smallest.
        later = staged()
        report(later, [0, 3], [2, 1])
        merged = merge(later, 1)
        test.assertEqual(merged, ([2, 2, 5], [geometry, nonfinite | geometry, uncertified], [10], [16, 4 | 16, 16]))
        # Where every chunk is staged for one world as well (the step start, a dense evaluation), it adds up.
        merged = merge(later, 0)
        test.assertEqual(
            merged,
            ([2, 2, 5], [geometry, nonfinite | geometry, uncertified | nonfinite], [10], [16, 4 | 16, 4 | 16]),
        )
        # A step that starts with those flags marks the records of each world by its own codes.
        records.flags.zero_()
        wp.launch(contact_batch._contact_pool_start_flags, count, [records, status, codes], device=device)
        test.assertEqual(records.flags.numpy().tolist(), [16, 4 | 16, 4 | 16])
        # The pool's own failures, world by world: a record no sample code set (bit 64), a sample geometry, a
        # nonfinite sample. A world without a sample leaves the batch's sample at -1 only when none was named.
        for named, expected in ((unset, -1), (11, 11)):
            status, codes, key = arrays([0] * count, [0] * count, named)
            records.flags.assign([1, 16, 4])
            wp.launch(contact_batch._contact_pool_failure, count, [status, codes, key, records], device=device)
            failed = (status.numpy().tolist(), codes.numpy().tolist(), key.numpy().tolist())
            test.assertEqual(failed, ([2, 2, 1], [geometry | 64, geometry, nonfinite], [expected]))
    finally:
        records.flags.zero_()


def test_candidate_shares(test, device):
    """Each world finds its candidates within its own share: a world over it contributes none, the others all."""
    worlds = WORLD_SETS[1]
    count = len(worlds)
    full = _Contact(worlds, device)
    test.assertTrue(full.spatial.query._full_capacity)
    expected, _ = full.candidates()
    sample_world = full.sample_worlds()
    found = np.bincount(sample_world[expected], minlength=count)
    test.assertGreater(len(set(found.tolist())), 1, found)
    contact = full.evaluate()
    rows = full.table.world_rows
    reference = contact.residual.numpy().copy()
    for share, over in ((int(found.max()), []), (int(found.max()) - 3, np.flatnonzero(found == found.max()).tolist())):
        batch = _Contact(worlds, device, candidate_capacity=share)
        query = batch.spatial.query
        # Not every potential candidate of a world fits its share: the worlds reserve as they find.
        test.assertFalse(query._full_capacity)
        test.assertEqual((query.share, query.capacity), (share, share * count))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            candidates, dropped = batch.candidates()
            evaluated = batch.evaluate()
        kept = np.isin(sample_world[expected], over, invert=True)
        with test.subTest(share=share, over=over):
            test.assertTrue(np.array_equal(candidates, expected[kept]))
            lost = query.world_dropped.numpy()
            test.assertEqual(lost.tolist(), [int(found[w]) if w in over else 0 for w in range(count)])
            test.assertEqual(dropped, int(lost.sum()))
            residual = evaluated.residual.numpy()
            for world in range(count):
                part = residual[world * rows : (world + 1) * rows]
                if world in over:
                    test.assertFalse(part.any())
                else:
                    test.assertEqual(part.tobytes(), reference[world * rows : (world + 1) * rows].tobytes())
    # A share of zero: every world drops all it finds, and the totals say so.
    batch = _Contact(worlds, device, candidate_capacity=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        candidates, dropped = batch.candidates()
    test.assertEqual(len(candidates), 0)
    test.assertEqual((int(batch.spatial.query.count.numpy()[0]), int(batch.spatial.count.numpy()[0])), (0, 0))
    test.assertEqual(batch.spatial.query.world_dropped.numpy().tolist(), found.tolist())
    test.assertEqual(dropped, int(found.sum()))
    # The share given is one world's; a query of several worlds needs its faces' worlds and an equal split.
    with test.assertRaisesRegex(ValueError, "A contact query of 2 worlds needs the world of each of 1 faces"):
        _ContactQuery([[0, 0]], [1], [[0, 1]], capacity=4, device=device, world_count=2)
    with test.assertRaisesRegex(ValueError, "2 worlds cannot share a query capacity of 3 equally"):
        _ContactQuery([[0, 0]], [1], [[0, 1]], capacity=3, device=device, world_count=2, face_world=[1])
    with test.assertRaisesRegex(ValueError, "A contact query of one world takes no face worlds"):
        _ContactQuery([[0, 0]], [1], [[0, 1]], capacity=3, device=device, face_world=[0])


def test_invalid_envelopes_stay_in_their_world(test, device):
    """A world whose contact envelopes cannot be formed has no candidates; the other worlds keep theirs.

    The block of one world is set beyond the range of the single precision
    the query keeps its boxes in. The check of the whole batch raises, as it
    does for one world; asked world by world it names that world, and the
    selection holds exactly the candidates the other worlds have when no
    world is invalid. Both query routes are taken: the one that reserves every
    candidate and the one that clips each world to its share.
    """
    worlds = [3, 0, 5]
    count = len(worlds)
    table = _Contact(worlds, device, wp.float64).contact._batch._identity_world.numpy()

    def selected(batch, x):
        """Each world's candidates for the particle positions ``x``, asked world by world."""
        spatial = batch.spatial
        spatial.update(batch.q, x)
        spatial.check(warn=False, by_world=True)
        found = spatial.identities.numpy()[: int(spatial.count.numpy()[0])].astype(np.int64)
        # The selection is ascending, as the batches that follow require.
        test.assertTrue(np.all(np.diff(found) > 0))
        return [found[table[found] == world].tolist() for world in range(count)]

    full = _Contact(worlds, device, wp.float64)
    whole = selected(full, full.x)
    # The fixture: every world has candidates and none is invalid.
    test.assertTrue(all(whole))
    test.assertEqual(full.spatial.world_invalid, (False,) * count)
    test.assertTrue(full.spatial.query._full_capacity)
    # A share that does not hold every potential candidate of a world: the query clips each world as it finds.
    limited = _Contact(worlds, device, wp.float64, candidate_capacity=max(len(w) for w in whole) - 3)
    clipped = selected(limited, limited.x)
    test.assertFalse(limited.spatial.query._full_capacity)
    # A world over its share drops all it found: the fixture needs one that does not.
    test.assertTrue(any(clipped))
    particles = full.model.particle_count // count
    for batch, reference in ((full, whole), (limited, clipped)):
        spatial = batch.spatial
        for place in range(count):
            x = batch.x.numpy().copy()
            x[place * particles : (place + 1) * particles, 0] += 1e39
            far = wp.array(x, dtype=batch.contact.vector, device=device)
            with test.subTest(capacity=spatial.query.capacity, place=place):
                spatial.update(batch.q, far)
                with test.assertRaisesRegex(ValueError, "Invalid spatial contact envelope or identity"):
                    spatial.check(warn=False)
                found = selected(batch, far)
                test.assertEqual(spatial.world_invalid, tuple(world == place for world in range(count)))
                test.assertEqual(spatial.status.numpy().tolist(), [int(world == place) for world in range(count)])
                test.assertEqual(found[place], [])
                for other in range(count):
                    if other != place:
                        test.assertTrue(found[other] == reference[other], other)
    # Every world invalid: nothing is left to go on with, and the check raises also world by world.
    x = full.x.numpy().copy()
    x[:, 0] += 1e39
    full.spatial.update(full.q, wp.array(x, dtype=full.contact.vector, device=device))
    with test.assertRaisesRegex(ValueError, "Invalid spatial contact envelope or identity"):
        full.spatial.check(warn=False, by_world=True)
    test.assertEqual(full.spatial.world_invalid, (True,) * count)
    # The valid state again: the flags are cleared by the next update.
    test.assertEqual(selected(full, full.x), whole)
    test.assertEqual(full.spatial.world_invalid, (False,) * count)
    # The query needs the world of each target of several worlds, and takes none for one.
    with test.assertRaisesRegex(ValueError, "A contact query of 2 worlds needs the world of each of 1 targets"):
        _ContactQuery([[0, 0]], [1], [[0, 1]], capacity=4, device=device, world_count=2, face_world=[1])
    with test.assertRaisesRegex(ValueError, "A contact query of one world takes no target worlds"):
        _ContactQuery([[0, 0]], [1], [[0, 1]], capacity=3, device=device, target_world=[0])


def test_sweep_failures_stay_in_their_world(test, device):
    """An invalid link bound is flagged in the world of its link, whose bounds alone are cleared."""
    batch = _Contact([0, 1], device, wp.float64)
    k, sweep = batch.kinematics, batch.spatial.sweep
    test.assertEqual(sweep.world_count, 2)
    # One joint of every world moves: each world's links have a bound to sweep.
    q1 = batch.q.numpy().copy()
    for world in range(2):
        q1[np.flatnonzero(k.element_worlds(2)["tree_dof"] == world)[0]] += 0.01
    q1 = wp.array(q1, dtype=k.dtype, device=device)
    sweep.update(batch.q, q1)
    test.assertEqual(sweep.status.numpy().tolist(), [0, 0])
    good = sweep.displacement.numpy().copy()
    links = k.element_worlds(2)["link"]
    # The fixture: both worlds sweep a bound.
    test.assertTrue(np.any(good[links == 0]) and np.any(good[links == 1]))
    original = k.parents.numpy().copy()
    parents = original.copy()
    # One joint of world 1's tree gets a parent that is no joint: every link under it is invalid.
    parents[np.flatnonzero(k.element_worlds(2)["tree_joint"] == 1)[-1]] = -2
    k.parents.assign(parents)
    try:
        sweep.update(batch.q, q1)
        test.assertEqual(sweep.status.numpy().tolist(), [0, 1])
        moved = sweep.displacement.numpy()
        np.testing.assert_array_equal(moved[links == 1], 0.0)
        # The other world keeps its bounds: the failure is that world's.
        np.testing.assert_array_equal(moved[links == 0], good[links == 0])
    finally:
        k.parents.assign(original)
    sweep.update(batch.q, q1)
    test.assertEqual(sweep.status.numpy().tolist(), [0, 0])
    np.testing.assert_array_equal(sweep.displacement.numpy(), good)


def test_missing_candidate_identity_fails_every_world(test, device):
    """A candidate key that is no sampling identity belongs to no world: it fails every world.

    The query's keys are store-owned; a key outside the sampling dictionary can
    only come from corrupt storage, and no world can be named for it. The
    selection is emptied and the check raises also when asked world by world.
    """
    batch = _Contact([3, 0, 5], device, wp.float64)
    spatial = batch.spatial
    spatial._query(batch.q, batch.x, rigid_com=None)
    keys = spatial.query.keys.numpy().copy()
    test.assertGreater(int(spatial.query.count.numpy()[0]), 0)
    keys[0] = np.iinfo(np.uint64).max
    spatial.query.keys.assign(keys)
    spatial._order(spatial.capacity)
    with test.assertRaisesRegex(ValueError, "Invalid spatial contact envelope or identity"):
        spatial.check(warn=False, by_world=True)
    test.assertEqual(spatial.world_invalid, (True, True, True))
    test.assertEqual(int(spatial.count.numpy()[0]), 0)


def test_pairs_of_different_trees_share_no_column(test, device):
    """Only a same-tree pair may share support columns between its ends; any other pair that does is refused."""
    if device.is_cuda:
        test.skipTest("Host construction check; covered on CPU")
    # A floating tree and a free ball in each of two worlds: tree-rigid, tree-ground and rigid-ground pairs.
    model, table, _, _, contact = _objective("floating", [0, 1], device)
    contact.initialize_pool(3 * contact.count, use_cuda_graph=False)
    support = contact._batch.support
    offsets, columns = support.offsets.numpy(), support.columns.numpy()
    bodies, rows = model.shape_body.numpy(), table.world_rows
    kinds = contact.actor_samples.pair_kinds
    test.assertIn("A-R", kinds.values())
    checked = 0
    for (first, second), kind in kinds.items():
        ends = [columns[offsets[bodies[s]] : offsets[bodies[s] + 1]] if bodies[s] >= 0 else [] for s in (first, second)]
        if kind == "A-self" or not len(ends[0]) or not len(ends[1]):
            continue
        # Both ends are of one world and their first columns differ: no common prefix.
        test.assertEqual({int(c) // rows for end in ends for c in end}, {int(ends[0][0]) // rows})
        test.assertNotEqual(int(ends[0][0]), int(ends[1][0]))
        checked += int(ends[0][0]) // rows == 1
    test.assertGreater(checked, 0)
    # A support table in which the tree's bodies begin with the first row of the rigid ball of their world.
    rigid_rows = {
        table.actor_world[i]: actor.dof_start for i, actor in enumerate(table.actors) if actor.kind == "rigid"
    }
    body_world = model.body_world.numpy()

    def shared(model, arms):
        support = articulation_support(model, arms)
        return {
            body: (local, ((rigid_rows[int(body_world[body])], 0), *entries))
            for body, (local, entries) in support.items()
        }

    _, _, _, _, broken = _objective("floating", [0, 1], device)
    with patch.object(contact_batch, "articulation_support", shared):
        with test.assertRaisesRegex(
            ValueError, r"Contact pair of shapes \d+ and \d+ \(A-R\) on bodies \d+ and \d+ shares its first 1 support"
        ):
            broken.initialize_pool(3 * broken.count, use_cuda_graph=False)
    # Two trees in each world whose balls overlap: bodies of different trees share no column either.
    template = newton.ModelBuilder(gravity=mws.GRAVITY)
    for x in (-0.05, 0.05):
        link = template.add_link(mass=0.01, inertia=wp.diag(wp.vec3(1.0e-6, 1.0e-6, 1.0e-6)))
        anchor = wp.transform((x, 0.0, 0.2), wp.quat_identity())
        template.add_articulation(
            [template.add_joint_prismatic(-1, link, axis=(0, 0, 1), parent_xform=anchor, **mws.JOINT)]
        )
        template.add_shape_sphere(body=link, radius=0.06, cfg=template.ShapeConfig(density=0.0))

    def two_trees():
        builder = newton.ModelBuilder(gravity=mws.GRAVITY)
        builder.replicate(template, 2)
        return builder.finalize(device=device)

    _, table, _, _, contact = _objective("trees", [0, 1], device, model=two_trees())
    test.assertEqual(sorted(contact.actor_samples.pair_kinds.values()), ["A-A", "A-A"])
    contact.initialize_pool(3 * contact.count, use_cuda_graph=False)
    first_rows = {}
    for place, actor in enumerate(table.actors):
        first_rows.setdefault(table.actor_world[place], actor.dof_start)

    def joined(model, arms):
        # Every tree's support begins with the first row of the first tree of its world.
        support = articulation_support(model, arms)
        world_of = model.body_world.numpy()
        return {
            body: (
                local,
                entries
                if entries[0][0] == first_rows[int(world_of[body])]
                else ((first_rows[int(world_of[body])], 0), *entries),
            )
            for body, (local, entries) in support.items()
        }

    _, _, _, _, broken = _objective("trees", [0, 1], device, model=two_trees())
    with patch.object(contact_batch, "articulation_support", joined):
        with test.assertRaisesRegex(ValueError, r"\(A-A\) on bodies \d+ and \d+ shares its first 1 support column"):
            broken.initialize_pool(3 * broken.count, use_cuda_graph=False)


def test_published_records_by_world(test, device):
    """Host readers of the pool take the published contacts: a world whose contact failed has none.

    The other worlds' published contacts are what they are when no world
    fails. A world the pool voids at the end of an evaluation (a row sum that
    is not finite) keeps its records in the dense arrays with their accepted
    marks cleared; that state is made by hand here, by clearing the marks.
    """
    worlds = [3, 0, 5]
    count = len(worlds)
    for dtype in (wp.float64, wp.float32):
        batch = _Contact(worlds, device, dtype)
        contact = batch.evaluate()
        k, good = batch.kinematics, batch.x.numpy()
        identity_world = contact._identity_worlds()

        def published(world, contact=contact):
            identities, values = contact.published_records(world)
            order = np.argsort(identities, kind="stable")
            return identities[order].tolist(), values[order].tobytes()

        whole = [published(world) for world in range(count)]
        every = contact.published_records()[0].astype(np.int64)
        with test.subTest(dtype=dtype.__name__, check="whole"):
            # The fixture: every world has published contacts, and together they are all the records.
            test.assertTrue(all(identities for identities, _ in whole))
            test.assertEqual(sorted(every.tolist()), sorted(key for identities, _ in whole for key in identities))
            test.assertEqual(len(every), int(contact.pool.records.count.numpy()[0]))
        # Voided after admission: the records stay, their accepted marks are cleared.
        records = contact.pool.records
        accepted, slots = records.accepted.numpy().copy(), records.source_slots.numpy()[: len(every)]
        raw = records.identities.numpy()[: len(every)].astype(np.int64)
        for place in range(count):
            marks = accepted.copy()
            marks[slots[identity_world[raw] == place]] = 0
            records.accepted.assign(marks)
            with test.subTest(dtype=dtype.__name__, place=place, check="voided"):
                test.assertEqual(published(place)[0], [])
                test.assertFalse(np.any(identity_world[contact.published_records()[0].astype(np.int64)] == place))
                for other in range(count):
                    if other != place:
                        test.assertEqual(published(other), whole[other], other)
            records.accepted.assign(accepted)
        # Failed before admission: a particle that is not finite.
        particles = batch.model.particle_count // count
        for place in range(count):
            own = np.arange(place * particles, (place + 1) * particles)
            bad = good.copy()
            bad[int(own[np.argmax(good[own, 2])]), 2] = np.inf
            contact.evaluate(wp.array(bad, dtype=contact.vector, device=device), k.poses, k.com, k.jt, k.jw, dt=mws.DT)
            with test.subTest(dtype=dtype.__name__, place=place, check="failed"):
                test.assertNotEqual(int(contact.flags.numpy()[place]), 0)
                test.assertEqual(published(place)[0], [])
                for other in range(count):
                    if other != place:
                        test.assertEqual(published(other), whole[other], other)


def test_contact_tangent_by_world(test, device):
    """The contact tangent is appended for the worlds that have one, whatever became of the others."""
    worlds = [3, 0, 5]
    count = len(worlds)
    for dtype, native in ((wp.float64, np.float64), (wp.float32, np.float32)):
        batch = _Contact(worlds, device, dtype)
        contact = batch.evaluate()
        rows, total = batch.table.world_rows, batch.layout.scalar_dof_count
        expected = [_world_triplets(contact, world, rows) for world in range(count)]
        entries = int(contact.pool.records.triplet_count.numpy()[0])
        test.assertGreater(min(len(part) for part in expected), 0)
        token = wp.ones(1, dtype=int, device=device)
        generation = [100]

        def append(
            status,
            capacity=entries + 8,
            contact=contact,
            token=token,
            generation=generation,
            dtype=dtype,
            total=total,
            expected_token=1,
        ):
            """Append the pool's tangent to triplets whose worlds start with ``status``; return them."""
            triplets = _create_triplets(
                ASSEMBLY_STRUCTS[dtype].scalar,
                capacity,
                total,
                dtype,
                device,
                token,
                expected_token,
                worlds=len(status),
            )
            triplets.status.assign(np.array(status, dtype=np.int32))
            generation[0] += 1
            identity = SimpleNamespace(contact_generation=contact.evaluation_generation, sequence=generation[0])
            contact.assemble_tangent(SimpleNamespace(generation=identity, global_scalar_triplets=triplets))
            return triplets

        def appended(triplets, world, rows=rows):
            n = int(triplets.count.numpy()[0])
            row, column = triplets.rows.numpy()[:n], triplets.columns.numpy()[:n]
            values = triplets.values.numpy()[:n]
            own = (row >= world * rows) & (row < (world + 1) * rows) & (values != 0)
            return sorted(
                zip(
                    (row[own] - world * rows).tolist(),
                    (column[own] - world * rows).tolist(),
                    values[own].tolist(),
                    strict=True,
                )
            )

        label = {"dtype": native.__name__}
        triplets = append([0] * count)
        with test.subTest(**label, check="whole"):
            test.assertEqual(int(triplets.count.numpy()[0]), entries)
            test.assertEqual(triplets.status.numpy().tolist(), [0] * count)
            test.assertEqual([appended(triplets, world) for world in range(count)], expected)
        # A world whose assembly failed elsewhere does not keep the other worlds' contact entries out.
        for place in range(count):
            status = [7 if world == place else 0 for world in range(count)]
            triplets = append(status)
            with test.subTest(**label, check="one world failed elsewhere", place=place):
                test.assertEqual(int(triplets.count.numpy()[0]), entries)
                test.assertEqual(triplets.status.numpy().tolist(), status)
                test.assertEqual([appended(triplets, world) for world in range(count)], expected)
        # Nothing is appended when no world is left, or when the entries do not fit: a failure of every world.
        triplets = append([7] * count)
        with test.subTest(**label, check="every world failed elsewhere"):
            test.assertEqual(int(triplets.count.numpy()[0]), 0)
        triplets = append([0] * count, capacity=entries - 1)
        with test.subTest(**label, check="capacity"):
            test.assertEqual(int(triplets.count.numpy()[0]), 0)
            test.assertEqual(triplets.status.numpy().tolist(), [4] * count)
        # Triplets of an assembly that is no longer open, and a pool whose entry count is not one of its
        # storage: refused for every world.
        triplets = append([0] * count, expected_token=2)
        with test.subTest(**label, check="stale assembly"):
            test.assertEqual(int(triplets.count.numpy()[0]), 0)
            test.assertEqual(triplets.status.numpy().tolist(), [2] * count)
        records = contact.pool.records
        records.triplet_count.fill_(records.triplet_values.shape[0] + 1)
        triplets = append([0] * count)
        records.triplet_count.fill_(entries)
        with test.subTest(**label, check="entry count"):
            test.assertEqual(int(triplets.count.numpy()[0]), 0)
            test.assertEqual(triplets.status.numpy().tolist(), [1] * count)
        # A world whose contact failed fails its assembly, as it does alone, and has zeros on its rows; the
        # others append what they have alone.
        k, good = batch.kinematics, batch.x.numpy()
        particles = batch.model.particle_count // count
        for place in range(count):
            own = np.arange(place * particles, (place + 1) * particles)
            bad = good.copy()
            bad[int(own[np.argmax(good[own, 2])]), 2] = np.inf
            x = wp.array(bad, dtype=contact.vector, device=device)
            contact.evaluate(x, k.poses, k.com, k.jt, k.jw, dt=mws.DT)
            triplets = append([0] * count)
            with test.subTest(**label, check="one world's contact failed", place=place):
                test.assertEqual(
                    triplets.status.numpy().tolist(), [7 if world == place else 0 for world in range(count)]
                )
                for world in range(count):
                    test.assertEqual(appended(triplets, world), [] if world == place else expected[world])
            # Its failure comes before a refusal of the append, which is every other world's. (The pool
            # holds fewer entries now, so the room is taken away altogether.)
            triplets = append([0] * count, capacity=1)
            with test.subTest(**label, check="one world's contact failed, no room", place=place):
                test.assertEqual(int(triplets.count.numpy()[0]), 0)
                test.assertEqual(
                    triplets.status.numpy().tolist(), [7 if world == place else 4 for world in range(count)]
                )
            # A stale assembly is refused for every world, the one whose contact failed included, with
            # room or without.
            for capacity in (entries + 8, 1):
                triplets = append([0] * count, capacity=capacity, expected_token=2)
                with test.subTest(**label, check="one world's contact failed, stale assembly", place=place):
                    test.assertEqual(int(triplets.count.numpy()[0]), 0)
                    test.assertEqual(triplets.status.numpy().tolist(), [2] * count)
            # A world that failed elsewhere and whose contact failed too reports the contact, as alone.
            triplets = append([3] * count)
            with test.subTest(**label, check="one world's contact failed, all failed elsewhere", place=place):
                test.assertEqual(int(triplets.count.numpy()[0]), 0)
                test.assertEqual(
                    triplets.status.numpy().tolist(), [7 if world == place else 3 for world in range(count)]
                )
        # The pool and the batch each report a world's failure; either alone fails its assembly.
        batch.evaluate()
        for name, flags in (("pool", contact.pool.records.flags), ("batch", contact.flags)):
            for place in range(count):
                clean = flags.numpy().copy()  # On the CPU ``numpy()`` is a view of the array.
                test.assertFalse(clean.any())
                marked = clean.copy()
                marked[place] = 1
                flags.assign(marked)
                triplets = append([0] * count)
                flags.assign(clean)
                with test.subTest(**label, check=f"flag of the {name} alone", place=place):
                    test.assertEqual(int(triplets.count.numpy()[0]), entries)
                    test.assertEqual(
                        triplets.status.numpy().tolist(), [7 if world == place else 0 for world in range(count)]
                    )
        # One world alone, in every combination of a stale assembly, a failed contact, an entry count that
        # is not one of the storage, no room and a status that is not a success already.
        single = _Contact(worlds[:1], device, dtype)
        alone = single.evaluate()
        size = int(alone.pool.records.triplet_count.numpy()[0])
        test.assertGreater(size, 1)
        storage = alone.pool.records.triplet_values.shape[0]
        for stale, failed, miscount, full, before in itertools.product((False, True), repeat=5):
            flags = alone.pool.records.flags
            flags.fill_(int(failed))
            alone.pool.records.triplet_count.fill_(storage + 1 if miscount else size)
            triplets = append(
                [3 if before else 0],
                capacity=size - 1 if full else size + 8,
                contact=alone,
                total=single.layout.scalar_dof_count,
                expected_token=2 if stale else 1,
            )
            flags.zero_()
            alone.pool.records.triplet_count.fill_(size)
            expected = 2 if stale else 7 if failed else 1 if miscount else 4 if full else 3 if before else 0
            case = {"stale": stale, "failed": failed, "miscount": miscount, "full": full, "before": before}
            with test.subTest(**label, check="one world", **case):
                test.assertEqual(triplets.status.numpy().tolist(), [expected])
                test.assertEqual(int(triplets.count.numpy()[0]), 0 if expected else size)
        # The assembly keeps one status per world of the contact.
        with test.subTest(**label, check="status count"), test.assertRaisesRegex(ValueError, "one assembly status"):
            append([0])
        # Every world's contact failed: the append is refused for all.
        contact.evaluate(
            wp.array(np.full_like(good, np.inf), dtype=contact.vector, device=device),
            k.poses,
            k.com,
            k.jt,
            k.jw,
            dt=mws.DT,
        )
        triplets = append([0] * count)
        with test.subTest(**label, check="every world's contact failed"):
            test.assertEqual(int(triplets.count.numpy()[0]), 0)
            test.assertEqual(triplets.status.numpy().tolist(), [7] * count)


def test_candidates_by_world(test, device):
    """Worlds standing in the same place: each world's samples and candidates are those it has alone."""
    for worlds in WORLD_SETS:
        batch = _Contact(worlds, device)
        contact, count = batch.contact, len(worlds)
        sample_world = batch.sample_worlds()
        targets = contact._batch.all_samples.targets.numpy()
        sources = contact._batch.all_samples.sources.numpy()
        shape_world = batch.model.shape_world.numpy()
        with test.subTest(worlds=count, check="samples"):
            test.assertEqual(len(sample_world), contact.count)
            # The rows of the dynamic particles in the batch's support are the layout's particle rows.
            support = contact._batch.support.particles.numpy()
            test.assertEqual(support[support >= 0].tolist(), batch.layout.particle_rows().tolist())
            # No sample joins two worlds: the target is of the sample's world or of none.
            test.assertTrue(np.all((shape_world[targets] == sample_world) | (shape_world[targets] < 0)))
            own = sources >= 0
            test.assertTrue(np.array_equal(shape_world[sources[own]], sample_world[own]))
        found, dropped = batch.candidates()
        test.assertEqual(dropped, 0)
        test.assertGreater(len(found), 0)
        legacy, per_class = contact.legacy_count, None
        for world, index in enumerate(worlds):
            alone = _Contact([index], device)
            single = alone.contact
            with test.subTest(worlds=count, world=world):
                test.assertEqual(contact.count, count * single.count)
                test.assertEqual(legacy, count * single.legacy_count)
                per_class = (single.legacy_count, single.count - single.legacy_count)
                expected, dropped = alone.candidates()
                test.assertEqual(dropped, 0)
                test.assertGreater(len(expected), 0)
                # The world's identities, class by class, less the world's place in the class.
                mine = found[sample_world[found] == world]
                local = np.where(
                    mine < legacy, mine - world * per_class[0], mine - legacy - world * per_class[1] + per_class[0]
                )
                test.assertTrue(np.array_equal(local, expected), (len(local), len(expected)))
                # The samples themselves are the world's own.
                part = np.flatnonzero(sample_world == world)
                for name in ("faces", "slots", "area", "gaps", "points", "normals"):
                    ours = getattr(contact._batch.all_samples, name).numpy()[part]
                    theirs = getattr(single._batch.all_samples, name).numpy()
                    if name == "faces":
                        tet = sources[part] < 0
                        ours = np.where(tet, ours - world * (len(batch.model.tri_indices.numpy()) // count), ours)
                    test.assertTrue(np.array_equal(ours, theirs), name)
        # The block's faces have the ball of their world among their candidates, and the worlds differ in them.
        ball = np.flatnonzero(batch.model.shape_body.numpy() >= 0)
        on_ball = found[(found < legacy) & np.isin(targets[found], ball)]
        per_world = np.bincount(sample_world[on_ball], minlength=count)
        test.assertTrue(np.all(per_world > 0), per_world)
        faces = contact._batch.all_samples.faces.numpy()
        own_faces = len(batch.model.tri_indices.numpy()) // count
        touched = {
            tuple(sorted(set((faces[on_ball[sample_world[on_ball] == world]] - world * own_faces).tolist())))
            for world in range(count)
        }
        test.assertGreater(len(touched), 1)


ROWS, FORCE_ROWS, IDENTITIES, SUPPORT = 4, 2, 64, 3


def _world_payload(world, native):
    """The pool test payload with the numbers of one world: every value scaled by a factor of the world."""
    data = contact_payload(native)
    scale = native(1.0 + 0.375 * world)
    for name in ("residual", "weights", "factors", "energy", "forces", "pairs"):
        data[name] = (data[name] * scale).astype(native)
    return data


def _batch_payload(worlds, native, order):
    """The payloads of the worlds staged together: rows, force rows and identities moved to each world's place."""
    parts = []
    for world, index in enumerate(worlds):
        data = _world_payload(index, native)
        data["identities"] = np.asarray(data["identities"]) + world * IDENTITIES
        data["columns"] = data["columns"] + world * ROWS
        data["force_rows"] = data["force_rows"] + world * FORCE_ROWS
        parts.append(data)
    merged = {"count": [5 * len(worlds)], "overflow": [0]}
    for name in parts[0]:
        if name not in merged:
            merged[name] = np.concatenate([np.asarray(part[name]) for part in parts])[order]
    return merged


def _world_pool(count, capacity, dtype, device, **options):
    return _ContactPool(
        ROWS * count,
        FORCE_ROWS * count,
        5 * count,
        capacity,
        SUPPORT,
        IDENTITIES * count,
        dtype,
        device,
        world_count=count,
        row_world=np.repeat(np.arange(count), ROWS),
        force_row_world=np.repeat(np.arange(count), FORCE_ROWS),
        identity_world=np.repeat(np.arange(count), IDENTITIES),
        **options,
    )


def _world_outputs(pool, world, count):
    """What a pool holds for one world, with rows and identities taken relative to the world."""
    records = pool.records
    triplets = int(records.triplet_count.numpy()[0])
    rows = records.triplet_rows.numpy()[:triplets]
    own = (rows >= world * ROWS) & (rows < (world + 1) * ROWS)
    contacts = int(records.count.numpy()[0])
    identities = records.identities.numpy()[:contacts].astype(np.int64)
    # The contacts the pool published: the dense records keep those of a void world, unpublished.
    published = records.accepted.numpy()[records.source_slots.numpy()[:contacts]] != 0
    mine = (identities // IDENTITIES == world) & published
    own &= records.triplet_values.numpy()[:triplets] != 0
    return {
        "residual": pool.residual.result.numpy()[world * ROWS : (world + 1) * ROWS].tobytes(),
        "magnitude": pool.magnitude.numpy()[world * ROWS : (world + 1) * ROWS].tobytes(),
        "energy": _world_energy(pool.energy.result.numpy(), world, count).tobytes(),
        "force": pool.force.result.numpy()[world * FORCE_ROWS : (world + 1) * FORCE_ROWS].tobytes(),
        "triplets": (
            (rows[own] - world * ROWS).tolist(),
            (records.triplet_columns.numpy()[:triplets][own] - world * ROWS).tolist(),
            records.triplet_values.numpy()[:triplets][own].tobytes(),
        ),
        "identities": (identities[mine] - world * IDENTITIES).tolist(),
        "pairs": records.pairs.numpy()[:contacts][mine].tobytes(),
        "status": tuple(int(v) for v in pool.status.numpy()[3 * world : 3 * world + 3]),
        "counts": tuple(int(getattr(records, name).numpy()[world]) for name in ("used", "requested", "dropped")),
    }


def test_rows_fail_by_world(test, device):
    """Row sums of several worlds: a sum that is not finite fails the world of its row; a bad key fails all."""
    count, rows = 3, 2
    for dtype, native in ((wp.float32, np.float32), (wp.float64, np.float64)):
        owner = _ContactRows(
            count * rows,
            2 * count * rows,
            64,
            1,
            dtype,
            device,
            world_count=count,
            row_world=np.repeat(np.arange(count), rows),
        )
        large = native(np.finfo(native).max / 1.5)
        # Two entries on every row; world 1's second row sums two large values.
        row_ids = np.repeat(np.arange(count * rows), 2)
        values = np.arange(1, 2 * count * rows + 1).astype(native)
        values[row_ids == 3] = large
        inputs = row_inputs(row_ids, np.arange(len(row_ids)), np.zeros(len(row_ids)), values, device, dtype)
        owner.reduce(*inputs)
        result = owner.result.numpy()
        with test.subTest(dtype=native.__name__, check="sum"):
            test.assertEqual(owner.flags.numpy().tolist(), [0, 4, 0])
            np.testing.assert_array_equal(result, [3, 7, 0, 0, 19, 23])
            # The offsets stay: two worlds still read them.
            np.testing.assert_array_equal(owner.offsets.numpy(), np.arange(0, 2 * count * rows + 1, 2))
        # A row outside the table belongs to no world: every world fails and nothing is published.
        row_ids = row_ids.copy()
        row_ids[0] = count * rows
        values = np.arange(1, 2 * count * rows + 1).astype(native)
        owner.reduce(*row_inputs(row_ids, np.arange(len(row_ids)), np.zeros(len(row_ids)), values, device, dtype))
        with test.subTest(dtype=native.__name__, check="key"):
            test.assertTrue(np.all(owner.flags.numpy() & 2))
            np.testing.assert_array_equal(owner.result.numpy(), 0)
            np.testing.assert_array_equal(owner.offsets.numpy(), 0)


def test_pool_worlds_as_alone(test, device):
    """A pool of several worlds holds for each world what the world's own pool holds, in any staging order."""
    worlds = [3, 0, 5, 1, 2]
    count = len(worlds)
    rng = np.random.default_rng(31)
    for dtype, native in ((wp.float32, np.float32), (wp.float64, np.float64)):
        for capacity in (8, 15):
            alone = []
            for index in worlds:
                pool = _ContactPool(ROWS, FORCE_ROWS, 5, capacity, SUPPORT, IDENTITIES, dtype, device)
                assign_contacts(pool, _world_payload(index, native))
                pool.evaluate()
                test.assertEqual(tuple(pool.status.numpy()), (0, 0, 0))
                alone.append(_world_outputs(pool, 0, 1))
            test.assertGreater(len({outputs["residual"] for outputs in alone}), 1)
            batch = _world_pool(count, capacity, dtype, device, use_cuda_graph=device.is_cuda)
            test.assertEqual((batch.contact_capacity, batch.support_capacity), (5 * count, capacity * count))
            for trial in range(4):
                order = rng.permutation(5 * count) if trial else np.arange(5 * count)
                assign_contacts(batch, _batch_payload(worlds, native, order))
                batch.evaluate()
                for world in range(count):
                    with test.subTest(dtype=native.__name__, capacity=capacity, trial=trial, world=world):
                        outputs = _world_outputs(batch, world, count)
                        test.assertEqual(outputs, alone[world])
                        # Eight units asked for and used, nothing dropped.
                        test.assertEqual(outputs["counts"], (8, 8, 0))
                test.assertEqual(batch.records.admitted.numpy().tolist(), [4] * count)
                accepted = batch.records.accepted.numpy()
                # Contact 3 of every world is all zero and asks for nothing.
                test.assertEqual(int(accepted.sum()), 4 * count)


def _stream(pool, data, batch):
    """Evaluate staged contacts through the pool's batches of ``batch`` candidates."""
    total = int(data["count"][0])
    pool.begin()
    for first in range(0, total, batch):
        chunk = {"count": [min(batch, total - first)], "overflow": [0]}
        for name, values in data.items():
            if name not in chunk:
                part = np.asarray(values)[first : first + batch]
                padded = np.zeros((batch, *part.shape[1:]), dtype=part.dtype)
                padded[: len(part)] = part
                chunk[name] = padded
        assign_contacts(pool, chunk)
        pool.append()
    pool.finish()


def test_stream_shares(test, device):
    """Staged in batches that cut through the worlds: a world over its share holds nothing, as it does alone."""
    worlds = [3, 0, 5]
    count, capacity, batch = len(worlds), 8, 4
    for dtype, native in ((wp.float32, np.float32), (wp.float64, np.float64)):
        for place in (None, 0, 1, 2):
            data = _batch_payload(worlds, native, np.arange(5 * count))
            if place is not None:
                # The all-zero contact of the world becomes a live one: nine units for a share of eight, of
                # which the world's first batch alone would fit.
                data["energy"][5 * place + 3] = [1.0, 0.5]
            pool = _world_pool(count, capacity, dtype, device, batch_capacity=batch)
            _stream(pool, data, batch)
            for world, index in enumerate(worlds):
                single = _world_payload(index, native)
                if world == place:
                    single["energy"][3] = [1.0, 0.5]
                alone = _ContactPool(
                    ROWS, FORCE_ROWS, 5, capacity, SUPPORT, IDENTITIES, dtype, device, batch_capacity=5
                )
                _stream(alone, single, 5)
                with test.subTest(dtype=native.__name__, place=place, world=world):
                    outputs = _world_outputs(pool, world, count)
                    test.assertEqual(outputs, _world_outputs(alone, 0, 1))
                    if world == place:
                        test.assertEqual((outputs["status"], outputs["counts"]), ((0, 5, 0), (0, 9, 5)))
                        test.assertEqual(outputs["identities"], [])
                        test.assertFalse(np.frombuffer(outputs["residual"], dtype=native).any())
                    else:
                        test.assertEqual(outputs["status"], (0, 0, 0))
                        test.assertEqual(len(outputs["identities"]), 4)
        # A world over its share whose earlier batches admitted two contacts with a row sum that is not finite:
        # it is over its share, as when its contacts come in one batch, not flagged for a sum over a part.
        for place in range(count):
            order = np.arange(5 * count)
            order[5 * place : 5 * place + 5] = 5 * place + np.array([0, 4, 1, 2, 3])
            large = native(np.finfo(native).max / 1.5)

            def over_with_sum(data, first, large=large):
                data["energy"][first + 3] = [1.0, 0.5]
                data["residual"][first, 1] = large
                data["residual"][first + 4, 0] = large

            data = _batch_payload(worlds, native, np.arange(5 * count))
            over_with_sum(data, 5 * place)
            data = {name: values if name in ("count", "overflow") else values[order] for name, values in data.items()}
            pool = _world_pool(count, capacity, dtype, device, batch_capacity=batch)
            _stream(pool, data, batch)
            single = _world_payload(worlds[place], native)
            over_with_sum(single, 0)
            alone = _ContactPool(ROWS, FORCE_ROWS, 5, capacity, SUPPORT, IDENTITIES, dtype, device, batch_capacity=5)
            _stream(alone, single, 5)
            with test.subTest(dtype=native.__name__, over_with_sum=place):
                outputs = _world_outputs(pool, place, count)
                test.assertEqual(outputs, _world_outputs(alone, 0, 1))
                test.assertEqual((outputs["status"], outputs["counts"]), ((0, 5, 0), (0, 9, 5)))
        # The end of an evaluation executed twice, as a captured graph does when it warms up: a world flagged
        # by a row sum keeps what it reported the first time.
        data = _batch_payload(worlds, native, np.arange(5 * count))
        data["residual"][0, 1] = data["residual"][4, 0] = native(np.finfo(native).max / 1.5)
        counts = []
        for repeats in (1, 2):
            pool = _world_pool(count, capacity, dtype, device, batch_capacity=batch)
            finish = pool._finish_stream
            pool._finish_stream = lambda spans, finish=finish, repeats=repeats: [finish(spans) for _ in range(repeats)]
            _stream(pool, data, batch)
            counts.append([_world_outputs(pool, world, count) for world in range(count)])
        test.assertEqual(counts[0], counts[1])
        test.assertEqual(counts[0][0]["counts"], (0, 8, 0))
        test.assertEqual(counts[0][0]["status"][2] & 4, 4)
        # A share of five: every world is over it once its third contact is staged. One world's last contact
        # is not finite, staged after the world went over its share: it is flagged, with no drop and no request
        # to report, as when its contacts come in one batch and the invalid one is seen before any is admitted.
        for place in range(count):
            data = _batch_payload(worlds, native, np.arange(5 * count))
            data["residual"][5 * place + 4, 0] = np.nan
            pool = _world_pool(count, 5, dtype, device, batch_capacity=2)
            _stream(pool, data, 2)
            for world, index in enumerate(worlds):
                single = _world_payload(index, native)
                if world == place:
                    single["residual"][4, 0] = np.nan
                alone = _ContactPool(ROWS, FORCE_ROWS, 5, 5, SUPPORT, IDENTITIES, dtype, device, batch_capacity=5)
                _stream(alone, single, 5)
                with test.subTest(dtype=native.__name__, invalid=place, world=world):
                    outputs = _world_outputs(pool, world, count)
                    test.assertEqual(outputs, _world_outputs(alone, 0, 1))
                    if world == place:
                        test.assertEqual(outputs["status"][:2], (0, 0))
                        test.assertEqual(outputs["status"][2] & 4, 4)
                        test.assertEqual(outputs["counts"], (0, 0, 0))
                    else:
                        test.assertEqual((outputs["status"], outputs["counts"]), ((0, 4, 0), (0, 8, 4)))


def test_stream_conclusion_in_graphs(test, device):
    """With captured graphs a world flagged by a row sum reports the same on capture and on replay, and recovers."""
    worlds = [3, 0, 5]
    count, capacity, batch = len(worlds), 8, 4
    for dtype, native in ((wp.float32, np.float32), (wp.float64, np.float64)):
        good = _batch_payload(worlds, native, np.arange(5 * count))
        bad = _batch_payload(worlds, native, np.arange(5 * count))
        bad["residual"][0, 1] = bad["residual"][4, 0] = native(np.finfo(native).max / 1.5)
        pool = _world_pool(count, capacity, dtype, device, batch_capacity=batch, use_cuda_graph=device.is_cuda)
        reference = _world_pool(count, capacity, dtype, device, batch_capacity=batch)
        _stream(reference, good, batch)
        expected = [_world_outputs(reference, world, count) for world in range(count)]
        # The first evaluation captures the graphs, the second replays them.
        for round_ in range(2):
            _stream(pool, bad, batch)
            with test.subTest(dtype=native.__name__, round=round_):
                failed = _world_outputs(pool, 0, count)
                test.assertEqual(failed["counts"], (0, 8, 0))
                test.assertEqual(failed["status"][2] & 4, 4)
                test.assertEqual(failed["identities"], [])
                for world in range(1, count):
                    test.assertEqual(_world_outputs(pool, world, count), expected[world])
        for round_ in range(2):
            _stream(pool, good, batch)
            with test.subTest(dtype=native.__name__, recovered=round_):
                test.assertEqual([_world_outputs(pool, world, count) for world in range(count)], expected)
        if device.is_cuda:
            test.assertEqual(pool.graphs.captures["contact_stream_finish"], 1)


def test_pool_failures_stay_in_their_world(test, device):
    """A world over its share, or with a nonfinite contact, fails alone: the others are as without it."""
    worlds = [3, 0, 5]
    count, capacity = len(worlds), 8
    for dtype, native in ((wp.float32, np.float32), (wp.float64, np.float64)):
        alone = []
        for index in worlds:
            pool = _ContactPool(ROWS, FORCE_ROWS, 5, capacity, SUPPORT, IDENTITIES, dtype, device)
            assign_contacts(pool, _world_payload(index, native))
            pool.evaluate()
            alone.append(_world_outputs(pool, 0, 1))
        zero = np.zeros(ROWS, dtype=native).tobytes()
        for place in range(count):
            for kind in ("share", "nonfinite", "sum"):
                data = _batch_payload(worlds, native, np.arange(5 * count))
                if kind == "share":
                    # The all-zero contact of the world becomes a live one: nine units for a share of eight.
                    data["energy"][5 * place + 3] = [1.0, 0.5]
                elif kind == "nonfinite":
                    data["residual"][5 * place + 4, 0] = np.nan
                else:
                    # Two finite contributions to one row of the world whose sum is not finite: found by the
                    # row reduction, after both contacts were admitted.
                    large = native(np.finfo(native).max / 1.5)
                    data["residual"][5 * place, 1] = large
                    data["residual"][5 * place + 4, 0] = large
                batch = _world_pool(count, capacity, dtype, device)
                assign_contacts(batch, data)
                batch.evaluate()
                label = {"dtype": native.__name__, "place": place, "kind": kind}
                for world in range(count):
                    outputs = _world_outputs(batch, world, count)
                    with test.subTest(**label, world=world):
                        if world != place:
                            test.assertEqual(outputs, alone[world])
                            continue
                        test.assertEqual((outputs["residual"], outputs["magnitude"], outputs["energy"]), (zero,) * 3)
                        test.assertEqual(outputs["force"], np.zeros(FORCE_ROWS, dtype=native).tobytes())
                        if kind == "share":
                            # Five live contacts dropped; nothing used; no flag: an overflow is not an error.
                            test.assertEqual(outputs["status"], (0, 5, 0))
                            test.assertEqual(outputs["counts"], (0, 9, 5))
                            test.assertEqual(outputs["identities"], [])
                        else:
                            test.assertEqual(outputs["status"][:2], (0, 0))
                            test.assertEqual(outputs["status"][2] & 4, 4)
                            # A failed world reports no use and no drop, whenever it failed.
                            test.assertEqual(outputs["counts"][0], 0)
                            test.assertEqual(int(batch.records.admitted.numpy()[world]), 0)
                            test.assertFalse(np.frombuffer(outputs["triplets"][2], dtype=native).any())
                accepted = batch.records.accepted.numpy().reshape(count, 5)
                test.assertEqual(accepted.sum(axis=1).tolist(), [0 if world == place else 4 for world in range(count)])
        # A contact that reaches a residual row or a force row of another world is an error of every world.
        for name, value in (("columns", ROWS), ("force_rows", FORCE_ROWS)):
            data = _batch_payload(worlds, native, np.arange(5 * count))
            data[name][0, 0] = value  # world 0's first contact on the first row of world 1
            batch = _world_pool(count, capacity, dtype, device)
            assign_contacts(batch, data)
            batch.evaluate()
            with test.subTest(dtype=native.__name__, reaches=name):
                test.assertTrue(np.all(batch.status.numpy().reshape(count, 3)[:, 2] & 2))
                test.assertEqual(int(batch.records.accepted.numpy().sum()), 0)
                test.assertEqual(int(batch.records.count.numpy()[0]), 0)
                for owner in (batch.energy, batch.residual, batch.force):
                    np.testing.assert_array_equal(owner.result.numpy(), 0)
    # World tables are required and checked.
    with test.assertRaisesRegex(ValueError, r"Contact rows of 2 worlds need the world of every one \(row_world\)"):
        _ContactPool(8, 4, 10, 8, 3, 128, wp.float64, device, world_count=2)
    with test.assertRaisesRegex(ValueError, "row_world must name a world in 0..1 for each of 8 rows"):
        _ContactPool(8, 4, 10, 8, 3, 128, wp.float64, device, world_count=2, row_world=np.arange(8))
    tables = {
        "world_count": 2,
        "row_world": np.repeat([0, 1], 4),
        "force_row_world": np.repeat([0, 1], 2),
        "identity_world": np.repeat([0, 1], 64),
    }
    with test.assertRaisesRegex(ValueError, "force_row_world must name a world in 0..1 for each of 4 force rows"):
        _ContactPool(8, 4, 10, 8, 3, 128, wp.float64, device, **{**tables, "force_row_world": np.zeros(3)})
    with test.assertRaisesRegex(ValueError, r"identities of 2 worlds need the world of every one \(identity_world\)"):
        _ContactPool(8, 4, 10, 8, 3, 128, wp.float64, device, **{**tables, "identity_world": None})
    # Worlds without any contact sample: the one identity kept for the keys belongs to no contact.
    empty = _ContactPool(8, 4, 0, 0, 3, 1, wp.float64, device, **{**tables, "identity_world": np.empty(0)})
    empty.evaluate()
    test.assertEqual(empty.status.numpy().tolist(), [0] * 6)
    with test.assertRaisesRegex(ValueError, "2 worlds cannot share 9 contact candidates equally"):
        _ContactPool(
            8,
            4,
            9,
            8,
            3,
            128,
            wp.float64,
            device,
            world_count=2,
            row_world=np.repeat([0, 1], 4),
            force_row_world=np.repeat([0, 1], 2),
            identity_world=np.repeat([0, 1], 64),
        )


class TestContactMultiWorld(unittest.TestCase):
    pass


for function in (
    test_candidates_by_world,
    test_contact_rows_by_world,
    test_rigid_shapes_by_world,
    test_geometry_failures_stay_in_their_world,
    test_reported_codes_stay_in_their_world,
    test_published_records_by_world,
    test_contact_tangent_by_world,
    test_candidate_shares,
    test_invalid_envelopes_stay_in_their_world,
    test_sweep_failures_stay_in_their_world,
    test_missing_candidate_identity_fails_every_world,
    test_pairs_of_different_trees_share_no_column,
    test_rows_fail_by_world,
    test_pool_worlds_as_alone,
    test_stream_shares,
    test_stream_conclusion_in_graphs,
    test_pool_failures_stay_in_their_world,
):
    add_function_test(TestContactMultiWorld, function.__name__, function, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
