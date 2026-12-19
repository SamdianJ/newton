# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Published contact pairs: the per-pair wrench sums, their readback with the step's checks, and the Stats that
read them (force generation, active self-collision pairs)."""

import collections.abc
import json
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import solver_monolithic
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests import test_monolithic_contact_self_collision as self_collision
from newton.tests import test_monolithic_tet_multibody as multibody
from newton.tests.test_monolithic_contact_material_mu import solver_for, tet_scene
from newton.tests.test_monolithic_solver_actor_contacts import contact_scene, contact_solver, contact_state
from newton.tests.test_monolithic_solver_coupled import assert_snapshot, snapshot
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.rigid_stack_scene import DT, stack_scene, stack_solver

#: Samples per pair in the synthetic records, cycled over the pairs: trees of one leaf to several 32-leaf subtrees.
SEGMENTS = (1, 2, 3, 5, 8, 9, 33)
#: The same for the densely sampled boxes, whose few pairs have hundreds of samples each.
LONG = (200, 65, 64)


def host_pairs(contact):
    """The pair wrenches as the host computed them at 5f4ecb591 (``_PooledContactObjective.pair_diagnostics``):
    the records of actor samples ordered by (pair label, identity), flipped to the pair's canonical endpoint order,
    summed per pair in a fixed binary tree padded with +0.0 to a power of two."""
    if not contact.actor_samples.pair_kinds:
        return []
    records = contact.pool.records
    count = int(records.count.numpy()[0])
    identities = records.identities[:count].numpy() if count else np.empty(0, dtype=np.uint64)
    active = np.flatnonzero(identities >= contact.legacy_count)
    sample_ids = identities[active] - contact.legacy_count
    keys = contact._wrench_keys[sample_ids]
    order = np.lexsort((identities[active], keys))
    keys = keys[order]
    starts = np.searchsorted(keys, contact._wrench_labels)
    ends = np.searchsorted(keys, contact._wrench_labels, side="right")
    values = np.empty((0, 2, 6), dtype=contact.numpy_dtype)
    if active.size:
        values = records.pairs[:count].numpy()[active[order]]
        flip = contact._wrench_flip[sample_ids[order]]
        values[flip] = values[flip, ::-1]
    zero = np.zeros((2, 6), dtype=contact.numpy_dtype)
    result = []
    for (source, target, kind, tet), start, end in zip(contact._wrench_records, starts, ends, strict=True):
        size = int(end - start)
        wrench = zero
        if size:
            tree = np.zeros((1 << (size - 1).bit_length(), 2, 6), dtype=contact.numpy_dtype)
            tree[:size] = values[start:end]
            step = 1
            while step < len(tree):
                tree[:: 2 * step] += tree[step :: 2 * step]
                step *= 2
            wrench = tree[0]
        record = {"source": source, "target": target, "kind": kind, "world_wrench": wrench.tolist(), "bounds": {}}
        if tet is not None:
            record["tet"] = tet
        result.append(record)
    return result


def exact(pairs):
    """Pairs with every wrench component as ``float.hex``, so -0.0 and +0.0 differ."""
    return [{**p, "world_wrench": [[float(v).hex() for v in row] for row in p["world_wrench"]]} for p in list(pairs)]


def inject(contact, rng, *, empty=False, segments=SEGMENTS):
    """Overwrite the pool's records with synthetic ones in identity order: per pair label a run of samples cycling
    through ``SEGMENTS`` (both directions of a pair, so flips occur), some legacy identities in between, random
    wrenches with exact +0.0 and -0.0 entries. Returns the segment lengths used."""
    records = contact.pool.records
    keys = contact._wrench_keys
    chosen, lengths = [], []
    for index, label in enumerate(contact._wrench_labels):
        samples = np.flatnonzero(keys == label)
        length = min(segments[index % len(segments)], len(samples))
        if length:
            chosen.extend(rng.choice(samples, length, replace=False).tolist())
            lengths.append(length)
    legacy = rng.choice(contact.legacy_count, min(4, contact.legacy_count), replace=False).tolist()
    identities = np.sort(np.array(legacy + [contact.legacy_count + s for s in chosen], dtype=np.uint64))
    count = 0 if empty else min(len(identities), records.identities.shape[0])
    identities = identities[:count]
    values = records.pairs.numpy()
    payload = rng.standard_normal((count, 2, 6)).astype(values.dtype)
    payload[rng.random((count, 2, 6)) < 0.1] = 0.0
    payload[rng.random((count, 2, 6)) < 0.1] = -0.0
    values[:count] = payload
    ids = records.identities.numpy()
    ids[:count] = identities
    records.pairs.assign(values)
    records.identities.assign(ids)
    records.count.assign([count])
    return lengths


def scenes(device, precision):
    """Solvers with named contact pairs after one step: a two-column box stack on the ground (box-box pairs in both
    directions), two tets on the ground (a tet-shape pair split per tet), the A+R+T chain and a tet between static
    boxes beside a free box (legacy tet samples below the actor samples)."""
    model = stack_scene(device, columns=((-0.03, 0.0), (0.03, 0.0)), layers=2)
    run = stack_solver(model, spatial=True, precision=precision)
    state = run.create_state(dt=DT)
    run.step(state, state, model.control(), dt=DT)
    yield "stack", run
    # Two boxes sampled every 4 mm: hundreds of samples per pair, trees of several 32-leaf subtrees.
    model = stack_scene(device, columns=((0.0, 0.0),), layers=2)
    run = SolverMonolithic(
        model, friction_velocity_scale=0.01, precision=precision, publish_policy="strict", box_sample_spacing=0.004
    )
    state = run.create_state(dt=DT)
    run.step(state, state, model.control(), dt=DT)
    yield "dense", run
    builder, cables = multibody.tet_builder(ground=True, cable=True)
    run = multibody.make_solver(builder.finalize(device=device), precision, cable_inputs=cables)
    state = run.create_state(dt=multibody.DT)
    run.step(state, state, run.create_control(), dt=multibody.DT)
    yield "tets", run
    run = contact_solver(contact_scene(device, "chain"), precision=precision)
    state = contact_state(run, "chain")
    run.step(state, state, run.model.control(), dt=0.001)
    yield "chain", run
    run = solver_for(tet_scene(device, rigid=True)[0], device=device, precision=precision)
    state = run.create_state(dt=1e-3)
    run.step(state, state, run.create_control(), dt=1e-3)
    yield "legacy", run


def test_pair_diagnostics_match_the_host_tree(test, device):
    """The published pair wrenches equal the host tree of 5f4ecb591 bit for bit, for synthetic records with trees
    of 1, 2, 3, 5, 8 and 9 leaves, flipped samples, tets split per tet, legacy identities, signed zeros and no
    records at all, in FP64 and FP32."""
    rng = np.random.default_rng(8)
    seen, legacy = set(), False
    for precision in ("fp64", "fp32"):
        for name, run in scenes(device, precision):
            contact = run._contact
            test.assertTrue(run.last_stats.converged, (name, precision, run.last_stats))
            legacy |= contact.legacy_count > 0
            for empty in (False, True):
                seen.update(inject(contact, rng, empty=empty, segments=LONG if name == "dense" else SEGMENTS))
                ids = contact.pool.records.identities.numpy()[: int(contact.pool.records.count.numpy()[0])]
                test.assertTrue(np.all(ids[1:] > ids[:-1]), "records are in identity order")
                host = host_pairs(contact)
                expected = exact(host)
                test.assertEqual(exact(contact.pair_diagnostics()), expected, (name, precision, empty))
                if empty:
                    test.assertTrue(all(v == 0.0 for p in host for row in p["world_wrench"] for v in row))
            if name == "tets":
                test.assertEqual(sorted(p.get("tet") for p in expected if p["source"] == -1), [0, 1])
    test.assertLessEqual(set(SEGMENTS) | set(LONG), seen)
    test.assertTrue(legacy, "no scene has legacy identities")


def test_publish_reads_pairs_with_the_step_checks(test, device):
    """A published step reads its contact pairs with the step's batched checks: ``publish`` itself reads nothing
    back from the device, and the Stats hold the same pairs a direct ``pair_diagnostics`` call computes."""
    model = stack_scene(device, columns=((-0.03, 0.0), (0.03, 0.0)), layers=2)
    run = stack_solver(model, spatial=True, graph=device.is_cuda)
    state = run.create_state(dt=DT)
    for _ in range(15):  # the boxes settle onto each other and the ground
        run.step(state, state, model.control(), dt=DT)
    contact, reads, inside = run._contact, [], []
    original_numpy, original_publish = wp.array.numpy, contact.publish

    def numpy(self, *args, **kwargs):
        if inside:
            reads.append(self.shape)
        return original_numpy(self, *args, **kwargs)

    def publish(*args, **kwargs):
        inside.append(True)
        try:
            return original_publish(*args, **kwargs)
        finally:
            inside.pop()

    with patch.object(wp.array, "numpy", numpy), patch.object(contact, "publish", publish):
        run.step(state, state, model.control(), dt=DT)
    test.assertTrue(run.last_stats.converged, run.last_stats)
    test.assertEqual(reads, [])
    pairs = run.last_stats.variational["actor_contact_pairs"]
    test.assertEqual({p.pop("force_generation") for p in pairs}, {run._step_generation})
    test.assertEqual(exact(pairs), exact(host_pairs(contact)))
    test.assertTrue(any(any(any(row) for row in p["world_wrench"]) for p in pairs))


def test_published_pairs_are_built_when_read(test, device):
    """A step publishes its pairs as a read-only sequence built on first access: equal to the host tree with the
    step's force generation, refused by the JSON encoder, and counting its loaded pairs from the wrench table."""
    model = stack_scene(device, columns=((-0.03, 0.0), (0.03, 0.0)), layers=2)
    run = stack_solver(model, spatial=True)
    state = run.create_state(dt=DT)
    for _ in range(15):
        run.step(state, state, model.control(), dt=DT)
    pairs = run.last_stats.variational["actor_contact_pairs"]
    test.assertIsInstance(pairs, collections.abc.Sequence)
    test.assertNotIsInstance(pairs, list)
    with test.assertRaises(TypeError):
        json.dumps(pairs)
    test.assertEqual(len(pairs), len(run._contact._wrench_records))
    built = [dict(p) for p in pairs]
    test.assertEqual({p.pop("force_generation") for p in built}, {run._step_generation})
    test.assertEqual(exact(built), exact(host_pairs(run._contact)))
    test.assertEqual(pairs, list(pairs))
    loaded = sum(1 for p in pairs if p["kind"] == "R-R" and any(any(row) for row in p["world_wrench"]))
    test.assertEqual(pairs.loaded("R-R"), loaded)
    test.assertGreater(loaded, 0)


def test_force_generation_and_self_collision_are_unchanged(test, device):
    """Every published pair carries the step's force generation, the self-collision Stats count the loaded A-self
    pairs among them, and a step that fails at publication publishes neither."""
    model = self_collision.two_branch_tree(device, gap=5e-5, rate=0.0, tip="box")
    run = self_collision.make_solver(model)
    state = run.create_state(dt=1e-3)
    most = 0
    for _ in range(3):
        run.step(state, state, run.create_control(), dt=1e-3)
        test.assertTrue(run.last_stats.converged, run.last_stats)
        stats = run.last_stats.variational
        pairs = stats["actor_contact_pairs"]
        test.assertTrue(pairs)
        test.assertEqual({p["force_generation"] for p in pairs}, {run._step_generation})
        loaded = sum(1 for p in pairs if p["kind"] == "A-self" and any(any(row) for row in p["world_wrench"]))
        test.assertEqual(stats["self_collision"], {"pairs": len(run._self_collision.pairs), "active_pairs": loaded})
        most = max(most, loaded)
    test.assertGreater(most, 0)
    failure = solver_monolithic._StepFailure(run.Status.NONFINITE, "injected publication failure")
    with patch.object(run, "_finish_candidate", side_effect=failure):
        run.step(state, state, run.create_control(), dt=1e-3)
    test.assertTrue(run.last_stats.rolled_back, run.last_stats)
    for key in ("actor_contact_pairs", "self_collision"):
        test.assertNotIn(key, run.last_stats.variational)
    # The pair judge records the pairs; the force check judged after it fails on a nonfinite published force.
    original = run._problem.publish

    def publish(state):
        original(state)
        state._monolithic_coupled.contact_body_force.fill_(float("nan"))

    with patch.object(run._problem, "publish", publish):
        run.step(state, state, run.create_control(), dt=1e-3)
    test.assertTrue(run.last_stats.rolled_back, run.last_stats)
    test.assertEqual(run.last_stats.status, run.Status.NONFINITE)
    test.assertIn("nonfinite", run.last_stats.failure_reason)
    for key in ("actor_contact_pairs", "self_collision"):
        test.assertNotIn(key, run.last_stats.variational)


def test_pair_records_outside_the_samples_are_refused(test, device):
    """A pool record whose identity names no actor sample fails the pair reduction with a message, never an index
    past the label table."""
    model = stack_scene(device, columns=((-0.03, 0.0), (0.03, 0.0)), layers=2)
    run = stack_solver(model, spatial=True)
    state = run.create_state(dt=DT)
    run.step(state, state, model.control(), dt=DT)
    contact = run._contact
    records = contact.pool.records
    ids = records.identities.numpy()
    ids[0] = contact.legacy_count + len(contact._wrench_keys)
    records.identities.assign(ids)
    records.count.assign([1])
    outside = contact.legacy_count + len(contact._wrench_keys)
    with test.assertRaisesRegex(ValueError, f"identity {outside}\\), outside the {len(contact._wrench_keys)} actor"):
        contact.pair_diagnostics()
    # Within a step the check's judge raises: the step fails, restores its state and publishes no pairs.
    run.step(state, state, model.control(), dt=DT)
    before = snapshot(state)
    original = contact.publish_pairs

    def publish_pairs(checks, judge):
        ids = records.identities.numpy()
        ids[0] = outside
        records.identities.assign(ids)
        records.count.assign([max(1, int(records.count.numpy()[0]))])
        original(checks, judge)

    with patch.object(contact, "publish_pairs", publish_pairs), test.assertRaisesRegex(ValueError, "outside the"):
        run.step(state, state, model.control(), dt=DT)
    assert_snapshot(test, state, before)
    test.assertNotIn("actor_contact_pairs", run._variational)


class TestContactPairDiagnostics(unittest.TestCase):
    pass


for _test in (
    test_pair_diagnostics_match_the_host_tree,
    test_publish_reads_pairs_with_the_step_checks,
    test_published_pairs_are_built_when_read,
    test_force_generation_and_self_collision_are_unchanged,
    test_pair_records_outside_the_samples_are_refused,
):
    add_function_test(TestContactPairDiagnostics, _test.__name__, _test, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
