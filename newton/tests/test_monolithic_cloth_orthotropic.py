# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Orthotropic shells against energies written from their stiffnesses and the classical off-axis formulas."""

import itertools
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.cloth import ClothObjective
from newton._src.solvers.monolithic.material_inputs import _MaterialInputs, orthotropic_bending, orthotropic_membrane
from newton._src.solvers.monolithic.material_usd import export_materials_usd
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_cloth_material import flat_stencil, folded_stencil
from newton.tests.unittest_utils import add_function_test, get_test_devices
from scripts.monolithic_reference.cloth_oracle import (
    orthotropic_energy,
    orthotropic_modulus,
    orthotropic_residual,
    orthotropic_rigidity,
)

#: A woven sheet (stiff warp, softer weft, soft shear), one whose shear exceeds the isotropic value, and bending with
#: a coupling below that of an isotropic sheet.
MEMBRANES = {"woven": (900.0, 400.0, 60.0, 15.0), "stiff shear": (120.0, 100.0, 40.0, 70.0)}
BENDING = (0.09, 0.03, -0.012, 0.01)


def element(device, dtype, rest, warp, membrane, bending, boundary=(False, False, False)):
    """One orthotropic face, split as the input validation splits it."""
    (mu, lam), added = orthotropic_membrane(membrane, "membrane")
    (alpha, beta), bent = orthotropic_bending(bending, "bending")
    stencil = np.arange(6)[None, :]
    stencil[0, 3:][list(boundary)] = -1
    normal = np.cross(rest[1] - rest[0], rest[2] - rest[0])
    direction = np.asarray(warp, float) - (warp @ normal) / (normal @ normal) * normal
    return ClothObjective(
        rest,
        stencil,
        [(lam, mu, alpha, beta)],
        dtype=dtype,
        device=device,
        warp=[direction / np.linalg.norm(direction)],
        added=[np.r_[added, bent]],
    )


def test_element_matches_the_stiffnesses(test, device):
    """Energy, residual and exact tangent against the oracle; the projected tangent is positive semidefinite."""
    rest = folded_stencil(0.4)
    bent = folded_stencil(0.9) * [1.2, 0.9, 1.0]
    bent[:, 0] += 0.2 * bent[:, 1]
    squeezed = flat_stencil() * [0.8, 0.9, 1.0]
    squeezed[:, 2] = 0.1 * np.sin(np.arange(6) * 2.3)
    warps = (np.array([1.0, 0.0, 0.0]), np.array([1.0, 2.0, 0.7]))
    for (name, membrane), warp, x, boundary in itertools.product(
        MEMBRANES.items(), warps, (bent, squeezed), ((False,) * 3, (True, False, True))
    ):
        energy = orthotropic_energy(rest, x, membrane, BENDING, warp, boundary=boundary)
        residual = orthotropic_residual(rest, x, membrane, BENDING, warp, boundary=boundary).ravel()
        expected = np.empty((18, 18))
        for column in range(18):
            sides = []
            for sign in (1e-6, -1e-6):
                trial = x.copy()
                trial.flat[column] += sign
                sides.append(orthotropic_residual(rest, trial, membrane, BENDING, warp, boundary=boundary).ravel())
            expected[:, column] = (sides[0] - sides[1]) / 2e-6
        for dtype, limit in ((wp.float64, 2e-8), (wp.float32, 2e-5)):
            with test.subTest(dtype=dtype.__name__, membrane=name, warp=warp.tolist(), boundary=boundary):
                shell = element(device, dtype, rest, warp, membrane, BENDING, boundary)
                e, r, projected = (a[0].copy() for a in shell.evaluate_host(x))
                np.testing.assert_allclose(e, energy, rtol=limit, atol=limit * energy.sum())
                test.assertLess(np.linalg.norm(r - residual), limit * np.linalg.norm(residual))
                smallest = np.linalg.eigvalsh(projected.astype(float)).min()
                test.assertGreater(smallest, -limit * np.abs(projected).max())
                shell.exact_tangent = True
                exact = shell.evaluate_host(x)[2][0]
                test.assertLess(np.linalg.norm(exact - expected), limit * np.linalg.norm(expected))


def test_rounding_covers_the_response_in_float32(test, device):
    """The FP32 error of the response to a step stays within a few eps of the rounding bound, vertex by vertex.

    The sheet is prestretched, so the added membrane stress acts at every step. Rounding turns the triangle normals a
    little, which puts an error on components whose exact force vanishes; the vertex is therefore the unit here, for
    isotropic sheets as well.
    """
    eps = np.finfo(np.float32).eps
    rest, warp, rng = folded_stencil(0.4), np.array([1.0, 0.6, 0.0]), np.random.default_rng(5)
    start = (rest * [1.01, 0.99, 1.0]).astype(np.float32).astype(float)
    for name, membrane in MEMBRANES.items():
        with test.subTest(membrane=name):
            shell = element(device, wp.float32, rest, warp, membrane, BENDING)

            def error(step, shell=shell, membrane=membrane):
                measured = shell.evaluate_host(start, step)[1][0].astype(float)
                exact = orthotropic_residual(rest, start + step, membrane, BENDING, warp).ravel()
                bound = np.abs(measured) + shell.rounding.numpy()[0].astype(float)
                return (measured - exact).reshape(6, 3), bound.reshape(6, 3).max(axis=1)

            offset, _ = error(np.zeros((6, 3)))
            for size in (1e-6, 1e-4, 1e-2):
                for _ in range(10):
                    step = (size * rng.standard_normal((6, 3))).astype(np.float32).astype(float)
                    change, bound = error(step)
                    ratio = np.abs(change - offset).max(axis=1) / (eps * bound)
                    test.assertLess(ratio.max(), 6.0, size)


def test_off_axis_moduli(test, device):
    """Homogeneous strains of one triangle give the compliance of the classical transformation formula."""
    rest = flat_stencil()
    modes = np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]], [[0, 0.5], [0.5, 0]]], dtype=float)
    fields = np.array([np.c_[rest[:, :2] @ mode.T, np.zeros(6)].ravel() for mode in modes])
    for name, membrane in MEMBRANES.items():
        for degrees in (0, 15, 45, 75, 90):
            with test.subTest(membrane=name, degrees=degrees):
                # The pull is along x: the warp lies at minus the angle of the pull from the warp.
                angle = np.radians(degrees)
                warp = np.array([np.cos(angle), -np.sin(angle), 0.0])
                shell = element(device, wp.float64, rest, warp, membrane, BENDING)
                tangent = shell.evaluate_host(rest)[2][0]
                stiffness = fields @ tangent @ fields.T / (shell.areas.numpy()[0, 0] / 2)
                modulus = 1 / np.linalg.inv(stiffness)[0, 0]
                test.assertAlmostEqual(modulus / orthotropic_modulus(membrane, angle), 1, delta=1e-10)


def grid_shell(count, size, warp, diagonals, device):
    """The rest points of a square grid of ``count`` vertices a side, its woven shell and which faces lie inside."""
    grid = np.array([(size * i, size * j) for j in range(count) for i in range(count)])
    faces = []
    for j, i in itertools.product(range(count - 1), repeat=2):
        a, b, c, d = (j * count + i + n for n in (0, 1, count + 1, count))
        same = diagonals == "parallel" or (i + j) % 2 == 0
        faces += [(a, b, c), (a, c, d)] if same else [(a, b, d), (b, c, d)]
    opposite = {}
    for face in faces:
        for k in range(3):
            opposite[face[(k + 1) % 3], face[(k + 2) % 3]] = face[k]
    stencils = np.array([[*f, *(opposite.get((f[(k + 2) % 3], f[(k + 1) % 3]), -1) for k in range(3))] for f in faces])
    (mu, lam), added = orthotropic_membrane(MEMBRANES["woven"], "membrane")
    (alpha, beta), bent = orthotropic_bending(BENDING, "bending")
    shell = ClothObjective(
        np.c_[grid, np.zeros(len(grid))],
        stencils,
        np.tile((lam, mu, alpha, beta), (len(faces), 1)),
        device=device,
        warp=np.tile(warp, (len(faces), 1)),
        added=np.tile(np.r_[added, bent], (len(faces), 1)),
    )
    return grid, shell, np.all(stencils >= 0, axis=1)


def test_cylindrical_bending(test, device):
    """The bending energy of a sheet on a cylinder, at several angles of the warp from the curved direction."""
    count, size, radius = 9, 0.01, 0.5
    for degrees in (0, 30, 45, 60, 90):
        with test.subTest(degrees=degrees):
            angle = np.radians(degrees)
            grid, shell, inner = grid_shell(count, size, (np.cos(angle), np.sin(angle), 0.0), "parallel", device)
            x = np.c_[radius * np.sin(grid[:, 0] / radius), grid[:, 1], radius * (1 - np.cos(grid[:, 0] / radius))]
            density = shell.evaluate_host(x)[0][inner, 1].sum() / (inner.sum() * size**2 / 2)
            rigidity = 2 * density * radius**2
            test.assertAlmostEqual(rigidity / orthotropic_rigidity(BENDING, angle), 1, delta=1e-3)


def test_twist_depends_on_the_mesh(test, device):
    """The bending energy of a twisted sheet: exact with parallel diagonals, too large with alternating ones.

    The curvature of a face comes from the normals of its three neighbors. With alternating diagonals each face reads a
    twist also as curvatures of the same size along both axes, whose sign alternates from cell to cell at any
    resolution. Their bending energy adds to that of the twist: a sheet whose twist or bias bending matters needs
    parallel diagonals.
    """
    size, twist = 0.01, 0.5
    b11, b22, b12, b66 = BENDING
    # kappa_11 = kappa_22 = +-twist beside kappa_12 = twist.
    spurious = (b11 + b22 + 2 * b12) / (4 * b66)
    for count in (9, 17):
        for diagonals, factor in (("parallel", 1.0), ("alternating", 1 + spurious)):
            with test.subTest(count=count, diagonals=diagonals):
                grid, shell, inner = grid_shell(count, size, (1.0, 0.0, 0.0), diagonals, device)
                x, y = (grid - grid.mean(axis=0)).T
                density = shell.evaluate_host(np.c_[grid, twist * x * y])[0][inner, 1].sum()
                density /= inner.sum() * size**2 / 2
                test.assertAlmostEqual(density / (b66 * (2 * twist) ** 2 / 2), factor, delta=5e-3 * factor)


def sheet(device=None, *, stiffness=(50.0, 20.0), **values):
    """A flat 2x1 sheet as Model and input, with ``values`` replacing those of an isotropic input."""
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    for y in (0.0, 0.1):
        for x in (0.0, 0.1, 0.2):
            builder.add_particle(wp.vec3(x, y, 0.0), wp.vec3(), 0.0)
    for face in ((0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)):
        builder.add_triangle(*face, tri_ke=stiffness[0], tri_ka=stiffness[1], tri_kd=0, tri_drag=0, tri_lift=0)
    values = {"triangle_ids": (0, 1, 2, 3), "bending": (1e-4, 2e-4), "thickness": 1e-3, "surface_density": 0.2} | values
    return builder.finalize(device=device), SolverMonolithic.ClothInput(**values)


def test_isotropic_numbers_give_the_isotropic_sheet(test, device):
    """Four isotropic stiffnesses act as the two coefficients, whatever the warp."""
    lam, mu, alpha, beta = 30.0, 40.0, 0.02, 0.07
    rest, x = folded_stencil(0.4), folded_stencil(0.9) * [1.2, 0.9, 1.0]
    membrane = (lam + 2 * mu, lam + 2 * mu, lam, mu)
    bending = (alpha + beta, alpha + beta, alpha, beta / 2)
    plain = ClothObjective(rest, np.arange(6)[None, :], [(lam, mu, alpha, beta)], device=device)
    expected = [a.copy() for a in plain.evaluate_host(x)]
    for warp in (np.array([1.0, 0, 0]), np.array([1.0, -3.0, 0.2])):
        actual = element(device, wp.float64, rest, warp, membrane, bending).evaluate_host(x)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * np.abs(b).max())


def test_inputs_reach_the_elements(test, device):
    """Three naturally curved sheets in one solver: in a bent and sheared state every face has the energies and forces
    of its own input, with orthotropic membrane and bending, either alone, and a warp per sheet or per face."""
    density, points = (
        0.2,
        np.array([(0.1 * i, 0.1 * j, 0.01 * np.sin(2.0 * i + j)) for j in range(3) for i in range(3)]),
    )
    faces = np.array([f for a in (0, 1, 3, 4) for f in ((a, a + 1, a + 4), (a, a + 4, a + 3))])
    lam, mu, alpha, beta = 20.0, 30.0, 0.02, 0.05
    plain = {
        "membrane": (lam + 2 * mu, lam + 2 * mu, lam, mu),
        "bending": (alpha + beta, alpha + beta, alpha, beta / 2),
    }
    turning = tuple((float(np.cos(k)), float(np.sin(k)), 0.1) for k in range(len(faces)))
    sheets = (
        {"membrane": MEMBRANES["stiff shear"], "bending": BENDING, "warp": (1.0, 0.4, 0.0)},
        {"membrane": MEMBRANES["stiff shear"], "bending": plain["bending"], "warp": turning},
        {"membrane": plain["membrane"], "bending": BENDING, "warp": (-0.3, 1.0, 0.2)},
    )
    builder, inputs = newton.ModelBuilder(gravity=(0, 0, 0)), []
    for index, given in enumerate(sheets):
        corners = points[faces]
        areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
        masses = np.bincount(faces.ravel(), np.repeat(areas * density / 3, 3))
        first, triangle = builder.particle_count, builder.tri_count
        for point, mass in zip(points, masses, strict=True):
            builder.add_particle(wp.vec3(point[0], point[1] + 0.5 * index, point[2]), wp.vec3(), float(mass))
        woven = given["membrane"] is not plain["membrane"]
        ke, ka = (0, 0) if woven else (mu, lam)
        for face in faces:
            builder.add_triangle(
                *(int(first + n) for n in face), tri_ke=ke, tri_ka=ka, tri_kd=0, tri_drag=0, tri_lift=0
            )
        inputs.append(
            SolverMonolithic.ClothInput(
                triangle_ids=tuple(range(triangle, triangle + len(faces))),
                membrane_stiffness=given["membrane"] if woven else None,
                bending=given["bending"] if given["bending"] is BENDING else (alpha, beta),
                warp=given["warp"],
                thickness=1e-3,
                surface_density=density,
            )
        )
    model = builder.finalize(device=device)
    rest = model.particle_q.numpy().astype(float)
    moved = rest * [1.05, 0.97, 1.0]
    moved[:, 0] += 0.1 * rest[:, 1]
    moved[:, 2] += 0.02 * np.cos(np.arange(len(rest)) * 1.7)
    for precision, limit in (("fp64", 1e-8), ("fp32", 2e-5)):
        solver = SolverMonolithic(model, cloth_inputs=inputs, friction_velocity_scale=0.1, precision=precision)
        shell = solver._cloth_batch.objective
        energies, residuals, _ = shell.evaluate_host(moved)
        for face, stencil in enumerate(shell.stencils.numpy()):
            with test.subTest(precision=precision, face=face):
                given = sheets[face // len(faces)]
                warp = given["warp"][face % len(faces)] if given["warp"] is turning else given["warp"]
                missing = tuple(stencil[3:] < 0)
                oracle = (rest[stencil], moved[stencil], given["membrane"], given["bending"], np.array(warp))
                energy = orthotropic_energy(*oracle, boundary=missing)
                residual = orthotropic_residual(*oracle, boundary=missing)
                residual[3:][list(missing)] = 0
                np.testing.assert_allclose(energies[face], energy, rtol=limit)
                error = np.linalg.norm(residuals[face].reshape(6, 3) - residual)
                test.assertLess(error, limit * np.linalg.norm(residual))


def test_strips_pulled_in_the_solver(test, device):
    """Three strips cut at 0, 45 and 90 degrees from the warp and an isotropic one, all in one solve, extend under
    known end loads by the classical moduli."""
    length, width, strain = 0.2, 0.1, 1e-3
    lam, mu = 30.0, 40.0
    moduli = [orthotropic_modulus(MEMBRANES["woven"], np.radians(a)) for a in (0, 45, 90)]
    moduli.append(4 * mu * (lam + mu) / (lam + 2 * mu))
    builder, inputs, loads = newton.ModelBuilder(gravity=(0, 0, 0)), [], []
    grid = np.array([(length * i / 4, width * j / 2) for j in range(3) for i in range(5)])
    corners = [j * 5 + i for j in range(2) for i in range(4)]
    faces = [face for a in corners for face in ((a, a + 1, a + 6), (a, a + 6, a + 5))]
    ends = (np.isclose(grid[:, 0], length) * 1.0 - np.isclose(grid[:, 0], 0)) * np.repeat((0.25, 0.5, 0.25), 5)
    for strip, modulus in enumerate(moduli):
        first, triangle = builder.particle_count, builder.tri_count
        for x, y in grid:
            builder.add_particle(wp.vec3(x, y + 0.3 * strip, 0.0), wp.vec3(), 0.0)
        for face in faces:
            woven = strip < 3
            stiffness = {"tri_ke": 0 if woven else mu, "tri_ka": 0 if woven else lam}
            builder.add_triangle(*(first + n for n in face), **stiffness, tri_kd=0, tri_drag=0, tri_lift=0)
            for node in face:
                builder.particle_mass[first + node] += 0.2 * length * width / len(faces) / 3
        angle = np.radians(45 * strip)
        inputs.append(
            SolverMonolithic.ClothInput(
                triangle_ids=tuple(range(triangle, triangle + len(faces))),
                bending=(1e-4, 1e-4),
                thickness=1e-3,
                surface_density=0.2,
                **(
                    {"membrane_stiffness": MEMBRANES["woven"], "warp": (np.cos(angle), np.sin(angle), 0)}
                    if woven
                    else {}
                ),
            )
        )
        loads.append(np.outer(ends * modulus * strain * width, (1, 0, 0)))
    for precision in ("fp64", "fp32"):
        with test.subTest(precision=precision):
            solver = SolverMonolithic(
                builder.finalize(device=device),
                cloth_inputs=inputs,
                friction_velocity_scale=0.1,
                precision=precision,
                pcg_mode="production",
                use_cuda_graph=wp.get_device(device).is_cuda,
            )
            state = solver.create_state(dt=0.1)
            rest = state.particle_q.numpy().astype(float)
            for _ in range(3):
                state.particle_f.assign(np.concatenate(loads).astype(np.float32))
                solver.step(state, state, solver.create_control(), dt=0.1)
                test.assertTrue(solver.last_stats.converged, solver.last_stats.failure_reason)
            moved = (state.particle_q.numpy() - rest).reshape(4, 15, 3)
            for strip, displacement in enumerate(moved):
                fit = np.linalg.lstsq(np.c_[grid, np.ones(15)], displacement[:, 0], rcond=None)[0]
                test.assertAlmostEqual(fit[0] / strain, 1, delta=5e-3, msg=f"strip {strip}")


class TestClothOrthotropic(unittest.TestCase):
    MEMBRANE = (900.0, 400.0, 60.0, 15.0)

    def test_inputs(self):
        """Every unusable input is refused with the sheet it belongs to."""
        good = {"membrane_stiffness": self.MEMBRANE, "bending": BENDING, "warp": (1, 1, 0)}
        model, item = sheet("cpu", stiffness=(0, 0), **good)
        fields = _MaterialInputs(model, [item]).cloth[0]
        np.testing.assert_allclose(fields["warp"], np.tile([0.5**0.5, 0.5**0.5, 0], (4, 1)))
        cases = (
            ("four finite stiffnesses", {"membrane_stiffness": (1, 2, 3)}),
            ("four finite stiffnesses", {"membrane_stiffness": (900, 400, np.nan, 15)}),
            ("C66 > 0", {"membrane_stiffness": (900, 400, 60, 0)}),
            ("C12 < min", {"membrane_stiffness": (900, 400, 400, 15)}),
            ("C12 > -min", {"membrane_stiffness": (900, 400, -15, 15)}),
            ("positive definite, but", {"membrane_stiffness": (100, 30, 35, 10)}),
            (r"C12\) / 2\)$", {"membrane_stiffness": (100, 30, 60, 10)}),
            ("not shape .3,", {"bending": (0.09, 0.03, 0.01)}),
            ("alpha > -beta/2", {"bending": (-0.03, 0.05)}),
            ("B66 > 0", {"bending": (0.09, 0.03, 0.01, 0)}),
            ("B11 > 0", {"bending": (-0.09, -0.03, 0.01, 0.01)}),
            ("B12.2", {"bending": (0.09, 0.03, 0.06, 0.01)}),
            ("without a warp", {"warp": None}),
            ("one finite 3D direction", {"warp": (1, 0)}),
            ("one finite 3D direction", {"warp": ((1, 0, 0),) * 3}),
            ("one finite 3D direction", {"warp": (np.inf, 0, 0)}),
            ("normal to the sheet at triangle 0", {"warp": (0, 0, 1)}),
            ("normal to the sheet at triangle 2", {"warp": ((1, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0))}),
        )
        for message, values in cases:
            with self.subTest(values=values):
                model, item = sheet("cpu", stiffness=(0, 0), **(good | values))
                with self.assertRaisesRegex(ValueError, message):
                    _MaterialInputs(model, [item])
                if "warp" not in values or values["warp"] is not None:
                    with self.assertRaisesRegex(ValueError, r"cloth_inputs\[0\]"):
                        _MaterialInputs(model, [item])
        model, item = sheet("cpu", warp=(1, 0, 0))
        with self.assertRaisesRegex(ValueError, "neither response is orthotropic"):
            _MaterialInputs(model, [item])
        model, item = sheet("cpu", **good)
        with self.assertRaisesRegex(ValueError, "zero tri_ke and tri_ka"):
            _MaterialInputs(model, [item])

    def test_one_response_and_identity(self):
        """Either response alone may be orthotropic; an isotropic sheet keeps its frozen fields."""
        model, item = sheet("cpu")
        plain = _MaterialInputs(model, [item]).cloth[0]
        self.assertFalse({"warp", "added_stiffness", "membrane_stiffness", "orthotropic_bending"} & set(plain))
        model, item = sheet("cpu", bending=BENDING, warp=(1, 0, 0))
        bent = _MaterialInputs(model, [item]).cloth[0]
        np.testing.assert_array_equal(bent["membrane"], plain["membrane"])
        np.testing.assert_array_equal(bent["added_stiffness"][:3], 0)
        model, item = sheet("cpu", stiffness=(0, 0), membrane_stiffness=self.MEMBRANE, warp=(1, 0, 0))
        first = _MaterialInputs(model, [item])
        np.testing.assert_array_equal(first.cloth[0]["added_stiffness"][3:], 0)
        model, item = sheet("cpu", stiffness=(0, 0), membrane_stiffness=self.MEMBRANE, warp=(1, 0.1, 0))
        self.assertNotEqual(first.identity, _MaterialInputs(model, [item]).identity)

    def test_usd_export_is_refused(self):
        model, item = sheet("cpu", bending=BENDING, warp=(1, 0, 0))
        with self.assertRaisesRegex(ValueError, "no attributes for orthotropic cloth"):
            export_materials_usd("unused.usda", model, cloth_inputs=[item])


for device in get_test_devices():
    for function in (
        test_element_matches_the_stiffnesses,
        test_rounding_covers_the_response_in_float32,
        test_off_axis_moduli,
        test_cylindrical_bending,
        test_twist_depends_on_the_mesh,
        test_inputs_reach_the_elements,
        test_isotropic_numbers_give_the_isotropic_sheet,
        test_strips_pulled_in_the_solver,
    ):
        add_function_test(TestClothOrthotropic, function.__name__, function, devices=[device])

if __name__ == "__main__":
    unittest.main(verbosity=2)
