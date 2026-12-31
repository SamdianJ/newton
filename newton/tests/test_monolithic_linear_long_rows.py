# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Rows with thousands of entries: products added in chunks that carry their rounding losses."""

import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from newton._src.solvers.monolithic import iteration
from newton._src.solvers.monolithic import pcg_production as impl
from newton._src.solvers.monolithic.linear_types import MonolithicLinearLayout
from newton._src.solvers.monolithic.long_rows import LONG_ROW_CHUNK as CHUNK
from newton._src.solvers.monolithic.long_rows import LongRows
from newton._src.solvers.monolithic.pcg_common import linear_rounding_floor, residual_converged
from newton.tests.test_monolithic_tet_attachment import CELL, advance, bonded_scene, make_solver
from newton.tests.test_monolithic_tet_attachment_contact import CONTACT, box_beside, quiet
from newton.tests.unittest_utils import add_function_test, get_test_devices

NATIVE = {wp.float32: np.float32, wp.float64: np.float64}


class Rows:
    """A sparse matrix from its rows, ``(columns, values)`` with ascending columns."""

    def __init__(self, rows):
        self.size = len(rows)
        self.offsets = np.cumsum([0] + [len(columns) for columns, _ in rows]).astype(np.int32)
        self.columns = np.concatenate([columns for columns, _ in rows]).astype(np.int32)
        self.values = np.concatenate([values for _, values in rows]).astype(float)
        self.rows = np.repeat(np.arange(self.size), np.diff(self.offsets))

    def product(self, x, dtype=wp.float64, magnitude=False):
        """The product of the stored values, in double precision or better."""
        terms = self.values.astype(NATIVE[dtype]).astype(np.longdouble) * x[self.columns].astype(NATIVE[dtype])
        total = np.zeros(self.size, dtype=np.longdouble)
        np.add.at(total, self.rows, np.abs(terms) if magnitude else terms)
        return total

    def diagonal(self):
        found = np.zeros(self.size)
        on = self.rows == self.columns
        found[self.rows[on]] = self.values[on]
        return found


def link_rows(count, gap):
    """A joint row that carries ``count`` equal vertex rows: its diagonal all but cancels their pull."""
    pull = 0.98 / np.sqrt(count)
    first = (np.arange(count + 1), np.r_[count * pull**2 + gap, np.full(count, pull)])
    return [first] + [(np.array([0, i]), np.array([pull, 1.0])) for i in range(1, count + 1)]


def bind(device, matrix, rhs, *, dtype=wp.float32, config=None, nq=1, worlds=None, scale=1.0, long_rows=()):
    """A plan over a matrix with diagonal factors: ``nq`` joint rows and vertices, or rigid bodies in ``worlds``."""
    native, n = NATIVE[dtype], matrix.size
    root = np.sqrt(np.where(matrix.diagonal() > 0, matrix.diagonal(), 1.0)).astype(native)
    layout = MonolithicLinearLayout(nq, (n - nq) // 3)
    more = {}
    if worlds:
        starts, nq = np.arange(0, n, 6), 0
        layout = MonolithicLinearLayout(
            0,
            0,
            actor_ranges=tuple(("rigid", int(start), 6) for start in starts),
            rigid_ranges=tuple(enumerate(map(int, starts))),
            world_segments=tuple(range(0, n + 1, n // worlds)),
        )
        factors = np.array([np.diag(root[i : i + 6]) for i in starts])
        more["rigid_cholesky"] = wp.array(factors, dtype=dtype, device=device)
        more["rigid_rows"] = wp.array(np.add.outer(starts, np.arange(6)).astype(np.int32), dtype=int, device=device)
    blocks = np.array([] if worlds else [np.diag(root[i : i + 3]) for i in range(nq, n, 3)]).reshape(-1, 3, 3)
    return impl.MaskedPcgPlan(
        offsets=wp.array(matrix.offsets, dtype=int, device=device),
        columns=wp.array(matrix.columns, dtype=int, device=device),
        values=wp.array(matrix.values.astype(native), dtype=dtype, device=device),
        scale=wp.array(np.broadcast_to(np.asarray(scale, dtype=native), n), dtype=dtype, device=device),
        q_cholesky=wp.array(np.diag(root[:nq]), dtype=dtype, device=device),
        x_cholesky=wp.array(blocks.astype(native), dtype=wp.mat33 if dtype == wp.float32 else wp.mat33d, device=device),
        rhs_hat=wp.array(np.asarray(rhs, dtype=native), dtype=dtype, device=device),
        y=wp.zeros(n, dtype=dtype, device=device),
        config=config or impl.MaskedPcgConfig(maximum_iterations=20, true_residual_interval=1),
        layout=layout,
        long_rows=LongRows(long_rows, layout, dtype=dtype, device=device),
        **more,
    )


def product(plan, x, regularization=0.0):
    """``A x`` and ``|A| |x|`` of an enabled checkpoint."""
    plan.set_solve_parameters(regularization=regularization)
    wp.launch(impl._initialize_state, 1, [plan.state, plan.error, plan.scalars, 20], device=plan.device)
    plan._emit_matvec(wp.array(x, dtype=plan.dtype, device=plan.device), checkpoint=True)
    return plan.ap.numpy(), plan.magnitude.numpy()


def test_products_resolve_a_cancelling_sum(test, device):
    """Every length around the chunk size gives the exact product to its own rounding, and |A| |y|."""
    # Powers of two scale without rounding.
    lengths = (1, 2, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, 2999, 3, 5)
    k, n, rng = len(lengths), len(lengths) + 3000, np.random.default_rng(3)
    x, rows = rng.random(n), []
    scale = 2.0 ** rng.integers(-2, 3, n)
    for i, length in enumerate(lengths):
        others = np.sort(rng.choice(np.arange(k, n), length - 1, replace=False))
        values = 0.01 * (1 + 0.1 * rng.random(length - 1))
        if length > 1:  # The diagonal cancels all but 1e-4 of the others' sum.
            x[i] = -(values @ x[others]) * (1 - 1e-4)
        rows.append((np.r_[i, others], np.r_[1.0, values]))
    matrix = Rows(rows + [(np.array([i]), np.ones(1)) for i in range(k, n)])
    for dtype, eps in ((wp.float32, 2.0**-23), (wp.float64, 2.0**-52)):
        plan = bind(device, matrix, np.ones(n), dtype=dtype, nq=k, scale=scale, long_rows=np.arange(k))
        found, bound = product(plan, x / scale, regularization=0.5)
        shift = 0.5 * x.astype(NATIVE[dtype]) / scale
        magnitude = (scale * matrix.product(x, dtype, magnitude=True) + np.abs(shift)).astype(float)
        # One rounding of each product and of the completed sum.
        error = np.abs(found - (scale * matrix.product(x, dtype) + shift)).astype(float)
        np.testing.assert_array_less(error, 1.01 * eps * magnitude + 1e-300)
        np.testing.assert_allclose(bound, magnitude, rtol=2 * CHUNK * eps)
        test.assertEqual(int(plan.error.numpy()[0]), 0)


def test_solves_reach_the_stopping_rule(test, device):
    """A sum in stored order rounds equal terms the same way and drifts: the solve then stalls, or accepts a direction
    whose true residual misses the rule. In chunks the same systems take a few iterations and meet it. Both compare the
    true residual after every iteration, as scenes with free bodies do. Those also restart from it where it drifted from
    the recurrence; here some loads restart every time, which makes PCG steepest descent: slower, as accurate."""
    count, native = 3000, np.float32
    never, production = 1e30, impl.MaskedPcgConfig().residual_replacement_threshold
    drifts = []
    for gap, size in ((1e-3, 0.75), (1e-3, 1.3), (1e-2, 1.3)):
        matrix, rhs = Rows(link_rows(count, gap)), np.r_[gap * size, np.zeros(count)].astype(native)
        solves = {}
        for name, rows, threshold in (("stored", (), never), ("chunks", [0], never), ("restarts", [0], production)):
            config = impl.MaskedPcgConfig(
                maximum_iterations=200,
                true_residual_interval=1,
                linear_tolerance=1e-4,
                residual_replacement_threshold=threshold,
            )
            plan = bind(device, matrix, rhs, config=config, long_rows=rows)
            plan.set_solve_parameters(regularization=0.0)
            plan.enqueue_solve()
            result, y = plan.collect_result(), plan.y.numpy()
            rounding = 4 * np.finfo(native).eps * np.linalg.norm(matrix.product(y, wp.float32, True).astype(float))
            limit = np.linalg.norm(rhs) * max(1e-4, min(rounding / np.linalg.norm(rhs), 1e-2))
            missed = np.linalg.norm((rhs - matrix.product(y, wp.float32)).astype(float)) / limit
            solves[name] = result.status, result.iterations, missed
        with test.subTest(gap=gap, size=size, **solves):
            for name, most in (("chunks", 5), ("restarts", 100)):
                status, iterations, missed = solves[name]
                test.assertEqual(status, impl.ProductionStatus.SUCCESS)
                test.assertLessEqual(iterations, most)
                test.assertLess(missed, 1.1)
        drifts.append(solves["stored"][2])
    test.assertGreater(max(drifts), 3)  # Where depends on how the compiler fuses products into sums.


def test_worlds_keep_their_own_chunks(test, device):
    """A row gets the chunks its world can fill, so its product does not depend on the other worlds."""
    count = 2 * CHUNK + 43  # 300 rows per world: three chunks.
    first, second = link_rows(count, 1e-2), link_rows(count, 3e-2)
    x = np.random.default_rng(8).normal(size=2 * (count + 1))
    both = Rows(first + [(columns + count + 1, values) for columns, values in second])
    plan = bind(device, both, np.ones(both.size), worlds=2, long_rows=[count + 1, 0])
    np.testing.assert_array_equal(plan._long_rows.row_chunks.numpy(), [0, 3, 6])
    found, bound = product(plan, x)
    for rows, part in ((first, slice(0, count + 1)), (second, slice(count + 1, None))):
        alone = bind(device, Rows(rows), np.ones(count + 1), worlds=1, long_rows=[0])
        for pair in zip(product(alone, x[part]), (found[part], bound[part]), strict=True):
            np.testing.assert_array_equal(*pair)


def test_every_entry_enters_once(test, device):
    """The chunks of a row are fixed at construction and take each of its entries once, whatever the pattern holds later:
    no entry, a different number, or more than the world has rows."""
    sizes = (132, 702)  # rows of two worlds of rigid bodies
    first, n = sizes[0], sum(sizes)
    starts, rng = np.arange(0, n, 6), np.random.default_rng(5)
    layout = MonolithicLinearLayout(
        0,
        0,
        actor_ranges=tuple(("rigid", int(start), 6) for start in starts),
        rigid_ranges=tuple(enumerate(map(int, starts))),
        world_segments=(0, first, n),
    )
    rows = [first + 1, 0, 5, n - 1]
    long_rows = LongRows(rows, layout, dtype=wp.float32, device=device)
    np.testing.assert_array_equal(long_rows.row_chunks.numpy(), [0, 6, 8, 10, 16])
    ones = wp.ones(n, dtype=wp.float32, device=device)
    for counts in ((0, 1, 132, 702), (702, 0, 129, CHUNK), (5 * CHUNK + 1, 500, CHUNK + 1, 3000)):
        lengths = np.full(n, 2)
        lengths[rows] = counts
        offsets = np.r_[0, np.cumsum(lengths)]
        values = rng.integers(1, 100, offsets[-1])  # Sums of small integers are exact.
        arrays = (wp.array(a, dtype=int, device=device) for a in (offsets, rng.integers(0, n, offsets[-1])))
        long_rows.add(*arrays, wp.array(values, dtype=wp.float32, device=device), ones)
        partials, chunks = long_rows.partials.numpy(), long_rows.row_chunks.numpy()
        for r, row in enumerate(rows):
            with test.subTest(counts=counts, row=row):
                expected = values[offsets[row] : offsets[row + 1]].sum()
                found = partials[chunks[r] : chunks[r + 1]].sum(axis=0)
                np.testing.assert_array_equal(found, [expected, 0, expected])


def test_the_check_of_a_direction_adds_the_same_way(test, device):
    """The solver judges each direction by its residual in the unscaled system. With bonded tets the rows of the joints
    and of the bodies the tets press on resolve that residual to a fraction of the rounding of |A| |y|, which a sum in
    stored order misses."""
    beside = box_beside("body", cells=(1, 20, 20), half=(CELL, 11 * CELL, 11 * CELL))
    scenes = {
        "bond": ({"cells": (20, 20, 1)}, {"tet_volume_average": True}),
        "body": ({"cells": (1, 20, 20), "add": beside}, CONTACT),
    }
    for name, (scene, options) in scenes.items():
        model, bonds, density = bonded_scene(device, "hinge", **scene)
        solver = quiet(make_solver, model, bonds, density, precision="fp32", mass_mode="lumped", **options)
        linear, layout = solver._linear, solver._layout
        bodies = [np.arange(start, start + 6) for _, start in layout.rigid_ranges]
        test.assertEqual(len(bodies), name == "body")
        rows = np.concatenate([layout.articulation_indices(), *bodies])
        np.testing.assert_array_equal(np.sort(linear.long_rows.rows.numpy()), np.sort(rows))
        ratios, real = [], solver._physical_linear_error

        def check(matrix, direction, residual, scale, *, ratios=ratios, real=real, solver=solver, rows=rows, **options):
            found = real(matrix, direction, residual, scale, **options).numpy()
            b, operator = solver._linear.k_global_scalar_bsr, solver._linear._material_operator
            offsets, columns, values = b.offsets.numpy(), b.columns.numpy(), b.values.numpy().astype(float)
            delta, r = solver._delta.numpy().astype(float), residual.numpy().astype(float)
            scaling, shift = solver._linear.scale.numpy().astype(float), float(solver._linear._lambda)
            elements = np.zeros((1, len(r))) if operator is None else operator.dense()[rows]
            for row, element in zip(rows, np.broadcast_to(elements, (len(rows), len(r))), strict=True):
                entries = slice(offsets[row], offsets[row + 1])
                terms, others = values[entries] * delta[columns[entries]], element * delta
                size = np.abs(terms).sum() + np.abs(others).sum() + abs(r[row])
                unit = np.finfo(np.float32).eps * size or 1.0  # an unloaded row
                stored = np.cumsum(np.r_[np.float32(0), terms.astype(np.float32)], dtype=np.float32)[-1]
                exact = terms.sum() + others.sum() + r[row] + shift * delta[row] / scaling[row] ** 2
                ratios.append([abs(found[row] / scaling[row] - exact) / unit, abs(stored - terms.sum()) / unit])
            return solver._post_error if options.get("device_result") else found

        with test.subTest(name), patch.object(solver, "_physical_linear_error", check):
            advance(solver, solver.create_state(dt=2e-3), 3)
            mine, stored = np.max(ratios, axis=0)
            test.assertLess(mine, 0.7)
            test.assertGreater(stored, 1.5)


@wp.kernel
def converged(
    norms: wp.array[float],
    floors: wp.array[float],
    limits: wp.array[float],
    rounding: float,
    bonded: bool,
    out: wp.array[bool],
):
    out[0] = residual_converged(norms, 3, floors, 1e-4, 0.0, limits, 6, rounding, bonded)


def test_a_carried_block_is_judged_by_the_system(test, device):
    """Rows that only follow a link have a large ``y`` and next to no right-hand side. What their residual may reach by
    rounding is then capped by one percent of the system's right-hand side instead of their own, on the device and in the
    check after the solve alike."""
    rounding, system = 4 * 2.0**-23, 7.9e-4
    for residual, magnitude, alone, bonded in (
        (2.7e-8, 3.7, True, True),  # one percent of the rows' own right-hand side
        (3e-7, 3.7, False, True),  # what the finger of P14 E2F reaches in its first step
        (1.8e-6, 3.7, False, False),  # beyond the rounding of |A| |y|
        (7.8e-6, 3.7e6, False, True),
        (8e-6, 3.7e6, False, False),  # The rounding of a nearly singular block excuses no more than that percent.
    ):
        for block, loads in (("articulation", (2.75e-6, 1e-4)), ("tet", (1e-4, 2.75e-6))):
            carried = loads.index(2.75e-6)
            left = [1e-9, 1e-9]
            left[carried] = residual
            norms = [residual, *left, system, *loads, magnitude, magnitude, magnitude]
            arrays = [wp.array(a, dtype=float, device=device) for a in (norms, [0.0] * 3, [np.inf] * 3)]
            for rule, expected in ((False, alone), (True, bonded)):
                out = wp.zeros(1, dtype=bool, device=device)
                wp.launch(converged, 1, [*arrays, rounding, rule], [out], device=device)
                floor = linear_rounding_floor(rounding, magnitude, loads[carried], system if rule else 0.0)
                with test.subTest(block=block, residual=residual, magnitude=magnitude, bonded=rule):
                    test.assertEqual(bool(out.numpy()[0]), expected)
                    test.assertEqual(residual <= floor, expected)


def test_a_push_on_the_joints_alone_is_solved_at_once(test, device):
    """A floating link with a bonded pad, pushed in the air. No solution reaches the target of the pad's own rows, which
    have no right-hand side: PCG used to run into its limit for five regularizations in a row."""
    model, bonds, density = bonded_scene(
        device, "free", cells=(8, 8, 4), young=5e5, poisson=0.49, gravity=(0.0, 0.0, 0.0)
    )
    options = {"tet_volume_average": True, "linear_tolerance": 1e-4, "linear_max_iterations": 1000}
    for attached in (bonds, None):
        solver = quiet(make_solver, model, attached, density, precision="fp32", mass_mode="lumped", **options)
        control = solver.create_control()
        control.joint_f.assign([0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0])
        state = solver.create_state(dt=1 / 240)
        with patch.object(iteration, "linear_rounding_floor", side_effect=linear_rounding_floor) as floors:
            for _ in range(3 if attached else 1):
                state = advance(solver, state, 1, 1 / 240, control)
                attempts = solver._variational["linear_direction_attempts"]
                test.assertEqual([a["failure_reason"] for a in attempts], [None] * len(attempts))
                test.assertLess(max(a["iterations"] for a in attempts), 500)
        # The blocks of a check start with the whole system.
        calls = [call.args for call in floors.call_args_list]
        blocks = len(solver._problem.blocks)
        test.assertEqual(len(calls) % blocks, 0)
        for k, (_, _, _, system) in enumerate(calls):
            test.assertEqual(system, calls[k - k % blocks][2] if attached else 0.0)
        test.assertGreater(max(call[2] for call in calls), 0.0)


def test_scenes_without_bonds_keep_their_sums(test, device):
    model, _, density = bonded_scene(device, "hinge", cells=(1, 1, 1))
    test.assertEqual(make_solver(model, None, density)._linear.long_rows.count, 0)
    matrix = Rows(link_rows(3, 1e-2))
    for rows, bonded in (((), False), ([0], True)):  # nor does their stopping rule change
        test.assertEqual(bind(device, matrix, np.ones(4), long_rows=rows).params.bonded, bonded)


def test_a_finished_solve_writes_nothing(test, device):
    plan = bind(device, Rows(link_rows(300, 1e-2)), np.r_[1e-2, np.zeros(300)], long_rows=[0])
    plan.set_solve_parameters(regularization=0.0)
    plan.enqueue_solve()
    test.assertEqual(plan.collect_result().status, impl.ProductionStatus.SUCCESS)
    arrays = {name: getattr(plan, name) for name in ("ap", "magnitude", "error", "norms")}
    arrays["partials"] = plan._long_rows.partials
    before = {name: array.numpy().copy() for name, array in arrays.items()}
    plan.values.fill_(np.nan)
    plan._emit_matvec(plan.p, checkpoint=False)
    plan._emit_checkpoint(10)
    for name, array in arrays.items():
        np.testing.assert_equal(array.numpy(), before[name], err_msg=name)


def test_nonfinite_entries_are_reported(test, device):
    plan = bind(device, Rows(link_rows(300, 1e-2)), np.r_[1e-2, np.zeros(300)], long_rows=[0])
    plan.values.fill_(np.inf)
    plan.set_solve_parameters(regularization=0.0)
    plan.enqueue_solve()
    test.assertEqual(plan.collect_result().status, impl.ProductionStatus.NONFINITE_ITERATION)


def test_row_lists_are_checked(test, device):
    matrix = Rows(link_rows(300, 1e-2))
    for rows in ([0, 0], [-1], [301], [[0]], [0.5]):
        with test.assertRaisesRegex(ValueError, "long_rows"):
            bind(device, matrix, np.ones(301), long_rows=rows)


class TestMonolithicLongRows(unittest.TestCase):
    pass


for fn in (
    test_products_resolve_a_cancelling_sum,
    test_solves_reach_the_stopping_rule,
    test_worlds_keep_their_own_chunks,
    test_every_entry_enters_once,
    test_the_check_of_a_direction_adds_the_same_way,
    test_a_carried_block_is_judged_by_the_system,
    test_a_push_on_the_joints_alone_is_solved_at_once,
    test_scenes_without_bonds_keep_their_sums,
    test_a_finished_solve_writes_nothing,
    test_nonfinite_entries_are_reported,
    test_row_lists_are_checked,
):
    add_function_test(TestMonolithicLongRows, fn.__name__, fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
