# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Torsional and rolling friction between rigid bodies and links (P9f PR3b): the pair law, its tangent, torques
and arithmetic magnitudes. The pair kinematics and step-start loads are tested in
``test_monolithic_contact_angular_kinematics``."""

import itertools
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic.contact import ContactStatus
from newton._src.solvers.monolithic.contact_angular import _AngularFriction
from newton.solvers.experimental.monolithic import SolverMonolithic
from newton.tests.test_monolithic_contact_angular_kinematics import (
    CUDA,
    _Configuration,
    _ordered,
    _quat_exp,
    _quat_mul,
    mixed_scene,
    resting_scene,
    solver_for,
)

wp.set_module_options({"fuse_fp": False})

DT = 0.01  # with the default 0.1 rad/s velocity scale, the falloff angle is 1e-3 rad
FALLOFF = 1e-3


def _mollifier(x):
    """psi(x), psi'(x), psi''(x) of the C-IE mollifier with the test falloff."""
    if x < FALLOFF:
        return (
            x * x / FALLOFF - x**3 / (3 * FALLOFF**2),
            2 * x / FALLOFF - x * x / FALLOFF**2,
            2 / FALLOFF - 2 * x / FALLOFF**2,
        )
    return x - FALLOFF / 3, 1.0, 0.0


def _inject(angular, seed):
    """Loads, unit normals and coherences of every pair (the law's step-start inputs)."""
    rng = np.random.default_rng(seed)
    native = angular.numpy_dtype
    normals = rng.standard_normal((angular.count, 3))
    normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(native)
    loads = rng.uniform(1.0, 20.0, angular.count).astype(native)
    coherence = rng.uniform(0.5, 1.0, angular.count).astype(native)
    angular.load.assign(loads)
    angular.normal.assign(normals)
    angular.coherence.assign(coherence)
    return loads.astype(np.float64) * coherence.astype(np.float64), normals.astype(np.float64)


def _evaluate(angular, config, configuration, dt=DT):
    """Total pair energy, residual rows and the pool candidates of one configuration."""
    angular.evaluate(*_ordered(config.steps(*configuration)), dt)
    return float(angular.energy.numpy()[1]), angular.pool.residual.result.numpy().astype(np.float64)


def _scaled_configuration(config, seed, scale):
    rng = np.random.default_rng(seed)
    q = config.q0 + scale * rng.standard_normal(config.q0.shape)
    roots = (
        None
        if config.roots0 is None
        else np.asarray([_quat_mul(_quat_exp(scale * rng.standard_normal(3)), r) for r in config.roots0])
    )
    rigid = np.asarray([_quat_mul(_quat_exp(scale * rng.standard_normal(3)), r) for r in config.rigid0])
    return q, roots, rigid


def _pair_matrices(angular):
    """Per pair: the support columns, the assembled 3-factor block sum_c w_c f_c f_c^T, phi and J."""
    candidates = angular.pool.candidates
    offsets = angular.support_offsets.numpy()
    weights, factors = candidates.weights.numpy().astype(np.float64), candidates.factors.numpy().astype(np.float64)
    jacobian, rotation = angular.jacobian.numpy().astype(np.float64), angular.rotation.numpy().astype(np.float64)
    result = []
    for p in range(angular.count):
        k = offsets[p + 1] - offsets[p]
        f = factors[p, :, :k]
        block = sum(weights[p, c] * np.outer(f[c], f[c]) for c in range(3))
        result.append((block, rotation[p], jacobian[offsets[p] : offsets[p + 1]], weights[p], f))
    return result


def _gauss_newton(phi, normal, amplitude, mu):
    """Independent Gauss-Newton Hessian of mu_t N psi(|n.phi|) + mu_r N psi(|phi_r|) in rotation-vector space."""
    twist = normal @ phi
    _psi, _f1, f2 = _mollifier(abs(twist))
    hessian = mu[0] * amplitude * f2 * np.outer(normal, normal)
    v = phi - twist * normal
    rho = np.linalg.norm(v)
    if rho > 0:
        t = v / rho
        _psi_r, f1_r, f2_r = _mollifier(rho)
        across = np.cross(normal, t)
        hessian += mu[1] * amplitude * (f2_r * np.outer(t, t) + f1_r / rho * np.outer(across, across))
    else:
        hessian += mu[1] * amplitude * (2 / FALLOFF) * (np.eye(3) - np.outer(normal, normal))
    return hessian


class TestAngularFrictionLaw(unittest.TestCase):
    def test_energy_and_residual_match_finite_differences(self):
        """T5: the residual is the energy gradient along every support column, for torsion and rolling mixed, with
        relative rotations well beyond the falloff angle and around it."""
        model, _ = mixed_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        _inject(angular, 0)
        config = _Configuration(run)
        for scale in (0.3, 1e-3):
            with self.subTest(scale=scale):
                configuration = _scaled_configuration(config, 1, scale)
                _energy, residual = _evaluate(angular, config, configuration)
                self.assertEqual(int(angular.flags.numpy()[0]), 0)
                phi = angular.rotation.numpy()
                if scale < 0.01:
                    # Both sides of the falloff angle occur.
                    sizes = np.linalg.norm(phi, axis=1)
                    self.assertTrue((sizes < FALLOFF).any() and (sizes > FALLOFF).any())
                h = 1e-7 if scale < 0.01 else 1e-6
                for row in sorted(config.rows):
                    energies = []
                    for sign in (1, -1):
                        energies.append(_evaluate(angular, config, config.perturb(row, sign * h, *configuration))[0])
                    derivative = (energies[0] - energies[1]) / (2 * h)
                    tolerance = 1e-6 * max(1.0, np.abs(residual).max())
                    self.assertAlmostEqual(residual[row], derivative, delta=tolerance, msg=f"row {row}")

    def test_tangent_is_the_gauss_newton_block(self):
        """T6, T7: each pair's three weighted factors assemble J^T H_GN J of an independent Gauss-Newton Hessian
        (FP64 to 1e-9; FP32 to 2e-5 of the block, about 170 FP32 epsilons for the mollifier, normalisation and
        products), and the weights are nonnegative, so the assembled block sum_c w_c f_c f_c^T is positive
        semidefinite (checked on the rebuilt block; it holds by construction once the weights are)."""
        model, _ = mixed_scene()
        for precision, match, psd in (
            (SolverMonolithic.Precision.FP64, 1e-9, 1e-12),
            (SolverMonolithic.Precision.FP32, 2e-5, 2e-6),
        ):
            run = solver_for(model, precision=precision)
            angular = _AngularFriction(run._contact, run._friction)
            amplitudes, normals = _inject(angular, 2)
            config = _Configuration(run)
            mu = angular.pair_mu.numpy().astype(np.float64)
            for scale in (0.3, 1e-3):
                with self.subTest(precision=precision.value, scale=scale):
                    _evaluate(angular, config, _scaled_configuration(config, 3, scale))
                    self.assertEqual(int(angular.flags.numpy()[0]), 0)
                    for p, (block, phi, jacobian, weights, _f) in enumerate(_pair_matrices(angular)):
                        reference = jacobian @ _gauss_newton(phi, normals[p], amplitudes[p], mu[p]) @ jacobian.T
                        scale_b = max(1.0, np.abs(reference).max())
                        np.testing.assert_allclose(block, reference, atol=match * scale_b, err_msg=f"pair {p}")
                        self.assertTrue(np.all(weights >= 0))
                        self.assertGreaterEqual(np.linalg.eigvalsh(block).min(), -psd * scale_b)

    def test_tangent_at_rest_is_exact(self):
        """T6: with a body against static ground at phi = 0 the Gauss-Newton block is the exact Hessian: it matches
        central differences of the residual."""
        model, _ = resting_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        _inject(angular, 4)
        config = _Configuration(run)
        rest = (config.q0, config.roots0, config.rigid0)
        _evaluate(angular, config, rest)
        block = _pair_matrices(angular)[0][0]
        columns = angular.support_columns.numpy()
        # Central differences of the residual carry a truncation error h / (2 falloff) relative to the curvature
        # (the residual's |x| x term inside the falloff).
        h = 1e-9
        for j, row in enumerate(columns):
            residuals = [_evaluate(angular, config, config.perturb(row, s * h, *rest))[1][columns] for s in (1, -1)]
            np.testing.assert_allclose(
                (residuals[0] - residuals[1]) / (2 * h), block[:, j], atol=1e-5 * np.abs(block).max()
            )

    def test_reversed_components_take_the_upper_bound(self):
        """U17: a torsion or rolling component that reversed against the previous Newton iterate takes the curvature
        of the quadratic upper bound; the energy and residual do not depend on the history."""
        model, _ = resting_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        angular.load.assign([10.0])
        angular.normal.assign([[0.0, 0.0, 1.0]])
        angular.coherence.assign([1.0])
        config = _Configuration(run)
        mu = angular.pair_mu.numpy().astype(np.float64)[0]
        phi = np.array([0.002, -0.004, 0.3])  # rolling and torsion both beyond the falloff angle
        rigid = np.asarray([_quat_mul(_quat_exp(phi), config.rigid0[0])])
        configuration = (config.q0, config.roots0, rigid)
        energy, residual = _evaluate(angular, config, configuration)
        weights = angular.pool.candidates.weights.numpy()[0].astype(np.float64)
        rho = np.linalg.norm(phi[:2])
        np.testing.assert_allclose(weights, [0.0, 0.0, mu[1] * 10 / rho], rtol=1e-9)
        # Each component reverses on its own: torsion against the previous twist, rolling against the previous
        # tangential rotation.
        for previous, expected in (
            (phi * [1.0, 1.0, -1.0], [mu[0] * 10 / 0.3, 0.0, mu[1] * 10 / rho]),
            (phi * [-1.0, -1.0, 1.0], [0.0, mu[1] * 10 / rho, mu[1] * 10 / rho]),
            (-phi, [mu[0] * 10 / 0.3, mu[1] * 10 / rho, mu[1] * 10 / rho]),
        ):
            with self.subTest(previous=previous.tolist()):
                angular.previous_rotation.assign([previous])
                reversed_energy, reversed_residual = _evaluate(angular, config, configuration)
                weights = angular.pool.candidates.weights.numpy()[0].astype(np.float64)
                np.testing.assert_allclose(weights, expected, rtol=1e-9)
                self.assertEqual(reversed_energy, energy)
                np.testing.assert_array_equal(reversed_residual, residual)
        # The history advances only on accept: a trial evaluation keeps it, an iterate evaluation records phi.
        angular.reset_step_history()
        angular.evaluate(*_ordered(config.steps(*configuration)), DT, build_tangent=False)
        np.testing.assert_array_equal(angular.iterate_rotation.numpy(), 0.0)
        angular.evaluate(*_ordered(config.steps(*configuration)), DT)
        np.testing.assert_allclose(angular.iterate_rotation.numpy()[0], phi, atol=1e-12)
        np.testing.assert_array_equal(angular.previous_rotation.numpy(), 0.0)
        angular.accept_iterate()
        np.testing.assert_array_equal(angular.previous_rotation.numpy(), angular.iterate_rotation.numpy())

    def test_negative_weights_are_rejected_by_the_pool(self):
        """T7: the pool flags a candidate whose torsion weight is negative."""
        model, _ = resting_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        _inject(angular, 5)
        config = _Configuration(run)
        _evaluate(angular, config, _scaled_configuration(config, 6, 0.3))
        self.assertEqual(int(angular.pool.records.flags.numpy()[0]), 0)
        weights = angular.pool.candidates.weights.numpy()
        weights[0, 0] = -1.0
        angular.pool.candidates.weights.assign(weights)
        angular.pool.evaluate()
        # Bit 4 is the pool's invalid-weight report; the producer raises NONFINITE on it.
        self.assertTrue(int(angular.pool.records.flags.numpy()[0]) & 4)

    def test_negative_coefficients_are_reported(self):
        """T7: the law kernel reports a negative torsion or rolling weight (code 1, the producer's NONFINITE)
        instead of writing it. Coefficients are validated at construction; this assigns them directly."""
        model, _ = resting_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        angular.load.assign([10.0])
        angular.normal.assign([[0.0, 0.0, 1.0]])
        angular.coherence.assign([1.0])
        config = _Configuration(run)
        # Inside the falloff angle both the torsion and the rolling curvature are positive.
        rigid = np.asarray([_quat_mul(_quat_exp(np.array([2e-4, 0.0, 3e-4])), config.rigid0[0])])
        configuration = (config.q0, config.roots0, rigid)
        for mu in ([0.01, 0.002], [-0.01, 0.002], [0.01, -0.002]):
            with self.subTest(mu=mu):
                angular.pair_mu.assign(np.array([mu], dtype=angular.numpy_dtype))
                _evaluate(angular, config, configuration)
                self.assertEqual(int(angular.flags.numpy()[0]), 0 if min(mu) > 0 else 1)

    def _check_single_pair_torque(self, device, precision):
        """T9 (law level): a box on static ground turned about the normal or a horizontal axis carries
        |tau| = mu N f1(theta) about that axis, against the turn; zero load gives no candidate."""
        model, _ = resting_scene(device)
        run = solver_for(model, precision=precision)
        angular = _AngularFriction(run._contact, run._friction)
        config = _Configuration(run)
        mu = angular.pair_mu.numpy().astype(np.float64)[0]
        tolerance = 1e-12 if precision == SolverMonolithic.Precision.FP64 else 2e-6
        for amplitude in (10.0, 0.0):
            angular.load.assign([amplitude])
            angular.normal.assign([[0.0, 0.0, 1.0]])
            angular.coherence.assign([1.0])
            for axis, coefficient in ((np.array([0.0, 0.0, 1.0]), mu[0]), (np.array([1.0, 0.0, 0.0]), mu[1])):
                for theta in (0.3, 5e-4, -0.3, -5e-4):
                    with self.subTest(amplitude=amplitude, axis=axis.tolist(), theta=theta):
                        rigid = np.asarray([_quat_mul(_quat_exp(theta * axis), config.rigid0[0])])
                        _evaluate(angular, config, (config.q0, config.roots0, rigid))
                        torque = angular.pool.force.result.numpy().astype(np.float64)[3:6]
                        _psi, f1, _f2 = _mollifier(abs(theta))
                        expected = -np.sign(theta) * coefficient * amplitude * f1 * axis
                        np.testing.assert_allclose(torque, expected, atol=tolerance * max(1.0, abs(expected).max()))
                        self.assertEqual(int(angular.pool.records.count.numpy()[0]), int(amplitude > 0))

    def test_single_pair_torque(self):
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            with self.subTest(precision=precision.value):
                self._check_single_pair_torque("cpu", precision)

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_single_pair_torque_cuda(self):
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            with self.subTest(precision=precision.value):
                self._check_single_pair_torque("cuda:0", precision)


class TestAngularFrictionMagnitude(unittest.TestCase):
    """T15: the stated arithmetic magnitudes bound the FP32 evaluation error against FP64 on the same inputs."""

    def _pair(self, precision, model):
        run = solver_for(model, precision=precision)
        return run, _AngularFriction(run._contact, run._friction), _Configuration(run)

    def test_fp32_error_within_magnitude(self):
        model, _ = mixed_scene()
        _run32, angular32, config32 = self._pair(SolverMonolithic.Precision.FP32, model)
        run64, angular64, _config64 = self._pair(SolverMonolithic.Precision.FP64, model)
        rng = np.random.default_rng(7)
        loads = rng.uniform(1.0, 20.0, angular32.count).astype(np.float32)
        normals = rng.standard_normal((angular32.count, 3))
        normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True)).astype(np.float32)
        coherence = rng.uniform(0.5, 1.0, angular32.count).astype(np.float32)
        for angular in (angular32, angular64):
            angular.load.assign(loads.astype(np.float64) if angular is angular64 else loads)
            angular.normal.assign(normals.astype(np.float64) if angular is angular64 else normals)
            angular.coherence.assign(coherence.astype(np.float64) if angular is angular64 else coherence)
        eps = np.finfo(np.float32).eps
        for name, configuration in (
            ("large", _scaled_configuration(config32, 8, 0.3)),
            ("falloff", _scaled_configuration(config32, 9, 1e-3)),
            ("near zero", _scaled_configuration(config32, 10, 1e-6)),
        ):
            with self.subTest(configuration=name):
                e, r, jw = config32.steps(*configuration)
                angular32.evaluate(jw, e, r, DT)
                device = run64.model.device
                angular64.evaluate(
                    wp.array(jw.numpy().astype(np.float64), dtype=wp.vec3d, device=device),
                    wp.array(e.numpy().astype(np.float64), dtype=wp.mat33d, device=device),
                    wp.array(r.numpy().astype(np.float64), dtype=wp.quatd, device=device),
                    DT,
                )
                c32, c64 = angular32.pool.candidates, angular64.pool.candidates
                residual32, residual64 = c32.residual.numpy().astype(np.float64), c64.residual.numpy()
                bound = 32 * eps * np.maximum(np.abs(residual32), c32.magnitude.numpy().astype(np.float64))
                self.assertTrue(
                    np.all(np.abs(residual32 - residual64) <= bound), np.max(np.abs(residual32 - residual64) - bound)
                )
                energy32, energy64 = c32.energy.numpy()[:, 1].astype(np.float64), c64.energy.numpy()[:, 1]
                bound = 32 * eps * np.maximum(np.abs(energy32), c32.energy_magnitude.numpy()[:, 1].astype(np.float64))
                self.assertTrue(np.all(np.abs(energy32 - energy64) <= bound))
                phi32, phi64 = angular32.rotation.numpy().astype(np.float64), angular64.rotation.numpy()
                bound = 32 * eps * np.maximum(np.abs(phi32), angular32.rotation_magnitude.numpy().astype(np.float64))
                self.assertTrue(np.all(np.abs(phi32 - phi64) <= bound))

    def _check_pair_with_torsion_factor_has_a_rounding_length(self, device):
        """A pair with a torsion factor has the rounding length |a_phi| max_j |f0_j| / max_cj |f_cj| (the coordinate
        size whose rounding moves phi by its magnitude), which is positive."""
        model, _ = resting_scene(device)
        for precision, rtol in ((SolverMonolithic.Precision.FP64, 1e-12), (SolverMonolithic.Precision.FP32, 1e-6)):
            with self.subTest(precision=precision.value):
                run = solver_for(model, precision=precision)
                angular = _AngularFriction(run._contact, run._friction)
                angular.load.assign([10.0])
                angular.normal.assign([[0.0, 0.0, 1.0]])
                angular.coherence.assign([1.0])
                config = _Configuration(run)
                rigid = np.asarray([_quat_mul(_quat_exp(np.array([0.002, -0.004, 0.3])), config.rigid0[0])])
                _evaluate(angular, config, (config.q0, config.roots0, rigid))
                candidates = angular.pool.candidates
                offsets = angular.support_offsets.numpy()
                factors = candidates.factors.numpy()[0, :, : offsets[1] - offsets[0]].astype(np.float64)
                magnitude = np.linalg.norm(angular.rotation_magnitude.numpy()[0].astype(np.float64))
                expected = magnitude * np.abs(factors[0]).max() / np.abs(factors).max()
                self.assertGreater(expected, 0.0)
                self.assertAlmostEqual(float(candidates.rounding.numpy()[0]), expected, delta=rtol * expected)

    def test_pair_with_torsion_factor_has_a_rounding_length(self):
        self._check_pair_with_torsion_factor_has_a_rounding_length("cpu")

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_pair_with_torsion_factor_has_a_rounding_length_cuda(self):
        self._check_pair_with_torsion_factor_has_a_rounding_length("cuda:0")

    def test_fp32_error_within_magnitude_when_turning_together(self):
        """T15: two stacked boxes turning together by 1.2 rad: the R-R pair's phi cancels to rounding, and the FP32
        evaluation stays within the stated magnitudes of FP64 (the box under them turns by the full angle)."""
        model, _ = resting_scene(stack=True)
        _run32, angular32, config32 = self._pair(SolverMonolithic.Precision.FP32, model)
        run64, angular64, _config64 = self._pair(SolverMonolithic.Precision.FP64, model)
        for angular in (angular32, angular64):
            angular.load.assign(np.full(angular.count, 10.0, dtype=angular.numpy_dtype))
            angular.normal.assign(np.tile(np.array([0.0, 0.0, 1.0], dtype=angular.numpy_dtype), (angular.count, 1)))
            angular.coherence.assign(np.ones(angular.count, dtype=angular.numpy_dtype))
        turn = _quat_exp(np.array([0.3, -0.5, 1.0]) * 1.2 / np.linalg.norm([0.3, -0.5, 1.0]))
        rigid = np.asarray([_quat_mul(turn, r) for r in config32.rigid0])
        e, r, jw = config32.steps(config32.q0, config32.roots0, rigid)
        angular32.evaluate(jw, e, r, DT)
        device = run64.model.device
        angular64.evaluate(
            wp.array(jw.numpy().astype(np.float64), dtype=wp.vec3d, device=device),
            wp.array(e.numpy().astype(np.float64), dtype=wp.mat33d, device=device),
            wp.array(r.numpy().astype(np.float64), dtype=wp.quatd, device=device),
            DT,
        )
        phi32, phi64 = angular32.rotation.numpy().astype(np.float64), angular64.rotation.numpy()
        sizes = np.linalg.norm(phi64, axis=1)
        self.assertLess(sizes.min(), 1e-12)  # the pair turning together
        self.assertGreater(sizes.max(), 1.0)  # the pair against the ground
        eps = np.finfo(np.float32).eps
        bound = 32 * eps * np.maximum(np.abs(phi32), angular32.rotation_magnitude.numpy().astype(np.float64))
        self.assertTrue(np.all(np.abs(phi32 - phi64) <= bound))
        c32, c64 = angular32.pool.candidates, angular64.pool.candidates
        residual32, residual64 = c32.residual.numpy().astype(np.float64), c64.residual.numpy()
        bound = 32 * eps * np.maximum(np.abs(residual32), c32.magnitude.numpy().astype(np.float64))
        self.assertTrue(np.all(np.abs(residual32 - residual64) <= bound))
        energy32, energy64 = c32.energy.numpy()[:, 1].astype(np.float64), c64.energy.numpy()[:, 1]
        bound = 32 * eps * np.maximum(np.abs(energy32), c32.energy_magnitude.numpy()[:, 1].astype(np.float64))
        self.assertTrue(np.all(np.abs(energy32 - energy64) <= bound))

    def test_pair_without_torsion_factor_has_no_rounding_length(self):
        """A pair whose every column is perpendicular to the normal (a hinge about x against a z normal) has no
        rounding length."""
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cfg = builder.ShapeConfig(mu=0.4, mu_torsional=0.01, mu_rolling=0.002)
        builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.05, cfg=cfg, label="ground")
        link = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=1.0, inertia=wp.diag(wp.vec3(0.01))
        )
        builder.add_shape_box(link, hx=0.05, hy=0.05, hz=0.05, cfg=cfg, label="hinge")
        joint = builder.add_joint_revolute(
            -1,
            link,
            axis=(1, 0, 0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
            child_xform=wp.transform_identity(),
            limit_ke=0.0,
            limit_kd=0.0,
        )
        builder.add_articulation([joint])
        model = builder.finalize(device="cpu")
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        angular.load.assign([10.0])
        angular.normal.assign([[0.0, 0.0, 1.0]])
        angular.coherence.assign([1.0])
        config = _Configuration(run)
        _evaluate(angular, config, (config.q0, config.roots0, config.rigid0))
        candidates = angular.pool.candidates
        np.testing.assert_array_equal(candidates.factors.numpy()[0, 0, :1], 0.0)
        self.assertEqual(float(candidates.rounding.numpy()[0]), 0.0)


R = 0.05  # [m] sphere radius
MASS = 1.0
INERTIA = 0.4 * MASS * R * R


def sphere_scene(device="cpu", *, mu=(0.5, 0.01, 0.002), gravity=-9.81, height=None, rotation=None):
    """A free sphere resting 0.1 mm into static ground (or at ``height``, turned by ``rotation``), Model
    coefficients ``mu``."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    cfg = builder.ShapeConfig(mu=mu[0], mu_torsional=mu[1], mu_rolling=mu[2])
    builder.add_shape_box(-1, hx=2.0, hy=2.0, hz=0.05, cfg=cfg, label="ground")
    z = 0.05 + R - 1e-4 if height is None else height
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity() if rotation is None else rotation),
        mass=MASS,
        inertia=wp.diag(wp.vec3(INERTIA)),
        label="ball",
    )
    builder.add_shape_sphere(body, radius=R, cfg=cfg, label="ball")
    builder.add_articulation([builder.add_joint_free(body)])
    return builder.finalize(device=device)


def sphere_solver(model, device="cpu", precision="fp64", graph=False, **options):
    options.setdefault("contact_friction", {"source": "model"})
    if graph:
        options.setdefault("pcg_mode", SolverMonolithic.PCGMode.PRODUCTION)
    return solver_for(model, precision=SolverMonolithic.Precision(precision), use_cuda_graph=graph, **options)


def _settle(run, steps=40, dt=0.002):
    state, control = run.create_state(dt=dt), run.create_control()
    for _ in range(steps):
        run.step(state, state, control, dt=dt)
    return state, control


def _spin(run, state, omega, dt=0.002):
    """Set the sphere's world angular velocity [rad/s] (linear velocity zero) and reset the history."""
    qd = state.joint_qd.numpy()
    qd[:] = 0.0
    qd[3:6] = omega
    state.joint_qd.assign(qd)
    run.reset_state(state, dt=dt)


class TestAngularFrictionSolver(unittest.TestCase):
    """The angular friction producer in the solver step."""

    def test_scenes_without_angular_coefficients_build_nothing(self):
        """T10: global and default modes, and material mode with zero torsional and rolling coefficients, build no
        angular term, producer or identity field; material mode with coefficients builds them, last."""
        model = sphere_scene()
        for options in ({"contact_friction": None}, {"contact_friction": {"source": "global"}}):
            with self.subTest(options=options):
                run = sphere_solver(model, **options)
                self.assertIsNone(run._angular)
                self.assertNotIn("contact_angular", run._coupled_config)
                self.assertNotIn("angular_friction", [p.name for p in run._problem.producers])
        zero = sphere_scene(mu=(0.5, 0.0, 0.0))
        run = sphere_solver(zero)
        self.assertIsNone(run._angular)
        run = sphere_solver(model)
        self.assertIsNotNone(run._angular)
        self.assertIn("contact_angular", run._coupled_config)
        self.assertEqual(run._problem.producers[-1].name, "angular_friction")

    def test_velocity_scale_is_validated(self):
        model = sphere_scene()
        for value in (0.0, -1.0, float("nan")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "angular_friction_velocity_scale"):
                sphere_solver(model, angular_friction_velocity_scale=value)

    def _check_coulomb_steps(self, device, precision, graph, axis, column):
        """T9: with no translational friction, a sphere turning about ``axis`` while it slides (relative rotation per
        step 10 times the falloff angle) carries the pair torque -mu N about that axis in every step's final
        evaluation, with the step-start pair load N frozen for the step (mu_t about the normal, mu_r about a
        horizontal axis), and loses I omega by mu N dt per step against a twin run whose coefficient is
        negligible. The twin shares the vertical motion (and so the loads), the integrator's own spin
        dissipation (about omega (omega dt)^2 per step) and, when rolling, the torque of the discrete samples'
        normal penalty forces as the sphere turns; the slow turn (2e-3 rad per step) keeps their differences
        below 1e-3 of the friction change."""
        coefficient = 0.001 if column == 5 else 0.002
        runs = []
        for value in (coefficient, 1e-12):
            mu = (0.0, value, 0.0) if column == 5 else (0.0, 0.0, value)
            model = sphere_scene(device, mu=mu)
            run = sphere_solver(model, device, precision, graph, friction_coefficient=0.0)
            state, control = _settle(run)
            _spin(run, state, tuple(np.asarray(axis, dtype=float)))
            runs.append((run, state, control))
        inertia = float(runs[0][0].model.body_inertia.numpy()[0][column - 3, column - 3])
        exact = 1e-12 if precision == "fp64" else 1e-5
        rate = 2e-3 if precision == "fp64" else 1e-2
        checked = 0
        for _ in range(10):
            changes = []
            for run, state, control in runs:
                before = float(state.joint_qd.numpy()[column])
                run.step(state, state, control, dt=0.002)
                stats = run.last_stats
                self.assertTrue(stats.converged, f"{stats.status}: {stats.failure_reason}")
                self.assertFalse(stats.rolled_back)
                changes.append(float(state.joint_qd.numpy()[column]) - before)
            angular = runs[0][0]._angular
            # The Model stores the coefficient in FP32.
            coefficient = float(angular.pair_mu.numpy().astype(np.float64)[0, 0 if column == 5 else 1])
            load = float(angular.load.numpy()[0] * angular.coherence.numpy()[0])
            if load > 0:
                # Sliding: the torque has the size mu N exactly; it points against the turn (the sphere's tiny
                # wobble tilts the turn by about 1e-8, FP32 rounding by about 1e-6).
                torque = angular.pool.force.result.numpy().astype(np.float64)[3:6]
                self.assertAlmostEqual(np.linalg.norm(torque) / (coefficient * load), 1.0, delta=max(exact, 1e-12))
                direction = 1e-6 if precision == "fp64" else 1e-5
                np.testing.assert_allclose(torque / np.linalg.norm(torque), -np.asarray(axis), atol=direction)
                expected = -coefficient * load * 0.002 / inertia
                self.assertAlmostEqual((changes[0] - changes[1]) / expected, 1.0, delta=rate)
                checked += 1
        self.assertGreater(checked, 5)

    def test_coulomb_torque_per_step(self):
        for name, axis, column in (("torsion", (0.0, 0.0, 1.0), 5), ("rolling", (0.0, 1.0, 0.0), 4)):
            with self.subTest(friction=name):
                self._check_coulomb_steps("cpu", "fp64", False, axis, column)

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_coulomb_torque_per_step_cuda(self):
        for name, axis, column in (("torsion", (0.0, 0.0, 1.0), 5), ("rolling", (0.0, 1.0, 0.0), 4)):
            with self.subTest(friction=name):
                self._check_coulomb_steps("cuda:0", "fp32", True, axis, column)

    def test_spin_stops_and_creeps(self):
        """A spinning sphere stops under torsional friction and then creeps below the velocity scale."""
        model = sphere_scene(mu=(0.0, 0.01, 0.0))
        run = sphere_solver(model, friction_coefficient=0.0)
        state, control = _settle(run)
        _spin(run, state, (0.0, 0.0, 2.0))
        for _ in range(60):
            run.step(state, state, control, dt=0.002)
            self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
        self.assertLess(abs(float(state.joint_qd.numpy()[5])), 0.1)

    def check_stiff_stick(self, device, graph):
        """T20: k = mu_t N dt / (I omega_s) above 100: a spin that torsional friction stops within one step
        converges within the default Newton limit in FP64 and does not roll back in FP32; the sphere then sticks
        (its rate is the regularized creep, below the velocity scale)."""
        scale = 1e-3
        for precision in ("fp64", "fp32"):
            with self.subTest(precision=precision):
                model = sphere_scene(device, mu=(0.0, 0.05, 0.0))
                inertia = float(model.body_inertia.numpy()[0][2, 2])
                run = sphere_solver(
                    model,
                    device,
                    precision,
                    graph,
                    friction_coefficient=0.0,
                    angular_friction_velocity_scale=scale,
                )
                state, control = _settle(run)
                _spin(run, state, (0.0, 0.0, 0.02))
                run.step(state, state, control, dt=0.002)
                stats = run.last_stats
                load = float(run._angular.load.numpy()[0])
                self.assertGreater(0.05 * load * 0.002 / (inertia * scale), 100.0)
                self.assertGreater(0.05 * load * 0.002 / inertia, 0.02)  # friction can stop the spin in one step
                self.assertFalse(stats.rolled_back)
                if precision == "fp64":
                    self.assertTrue(stats.converged, f"{stats.status}: {stats.failure_reason}")
                self.assertLess(abs(float(state.joint_qd.numpy()[5])), scale)

    def test_stiff_stick_converges_in_one_step(self):
        self.check_stiff_stick("cpu", False)

    def test_final_validation_reproduces_the_loop_tangent(self):
        """T20 (U17): in the stiff stick step the first accepted Newton step reverses the spin against the
        prediction, so the accepted iterate's torsion weight is the upper-bound curvature mu_t N kappa psi'(x)/x.
        Rejecting every later trial ends the step (published under ``last_accepted``); the final validation
        re-evaluates that iterate and must assemble the same weights, because only accepting a trial moves the
        history."""
        from newton._src.solvers.monolithic import iteration  # noqa: PLC0415

        scale = 1e-3
        for precision in ("fp64", "fp32"):
            with self.subTest(precision=precision):
                model = sphere_scene(mu=(0.0, 0.05, 0.0))
                run = sphere_solver(
                    model,
                    precision=precision,
                    friction_coefficient=0.0,
                    angular_friction_velocity_scale=scale,
                    publish_policy="last_accepted",
                )
                state, control = _settle(run)
                _spin(run, state, (0.0, 0.0, 0.02))
                angular, problem = run._angular, run._problem
                snapshots, accepts = [], []
                evaluate_accepted, accept_iterate, acceptance = (
                    problem.evaluate_accepted,
                    angular.accept_iterate,
                    iteration.acceptance,
                )

                def recorded(dt, evaluate_accepted=evaluate_accepted, snapshots=snapshots, angular=angular, **kwargs):
                    result = evaluate_accepted(dt, **kwargs)
                    snapshots.append(
                        (
                            angular.pool.candidates.weights.numpy()[0].astype(np.float64).copy(),
                            angular.rotation.numpy()[0].astype(np.float64).copy(),
                        )
                    )
                    return result

                def counted(accept_iterate=accept_iterate, accepts=accepts):
                    accepts.append(1)
                    accept_iterate()

                def first_only(*args, acceptance=acceptance, accepts=accepts, **kwargs):
                    passes, *rest = acceptance(*args, **kwargs)
                    return (passes and not accepts, *rest)

                with (
                    patch.object(problem, "evaluate_accepted", side_effect=recorded),
                    patch.object(angular, "accept_iterate", side_effect=counted),
                    patch.object(iteration, "acceptance", side_effect=first_only),
                ):
                    run.step(state, state, control, dt=0.002)
                stats = run.last_stats
                self.assertFalse(stats.rolled_back, f"{stats.status}: {stats.failure_reason}")
                self.assertEqual(len(accepts), 1)
                # The prediction, the accepted iterate, then the final validation of that iterate.
                self.assertEqual(len(snapshots), 3)
                (_, predicted), (loop, phi), (final, final_phi) = snapshots
                self.assertLess(predicted[2] * phi[2], 0.0)  # the spin reversed against the prediction
                load = float(angular.load.numpy()[0] * angular.coherence.numpy()[0])
                x, falloff = abs(phi[2]), scale * 0.002
                h = (2 / falloff - x / falloff**2) if x < falloff else 1 / x
                mu_t = float(angular.pair_mu.numpy()[0, 0])
                self.assertAlmostEqual(loop[0] / (mu_t * load * h), 1.0, delta=1e-9 if precision == "fp64" else 1e-5)
                np.testing.assert_array_equal(final_phi, phi)
                np.testing.assert_array_equal(final, loop)

    def check_publication_adds_pair_torques(self, device):
        """T17: the published body force is the shape contact's plus the pair torques, opposite on the two boxes;
        a link's joint force adds -r."""
        model, shapes = resting_scene(device, stack=True)
        run = sphere_solver(model, device)
        state, control = run.create_state(dt=0.002), run.create_control()
        qd = state.joint_qd.numpy()
        qd[11] = 1.0  # the upper box spins about z
        state.joint_qd.assign(qd)
        run.reset_state(state, dt=0.002)
        run.step(state, state, control, dt=0.002)
        self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
        angular = run._angular
        torques = angular.pool.force.result.numpy().reshape(-1, 6)
        contact = run._contact.pool.force.result.numpy()[3 * model.particle_count :].reshape(-1, 6)
        published = state._monolithic_coupled.contact_body_force.numpy().reshape(-1, 6)
        np.testing.assert_array_equal(published, contact + torques)
        p = next(i for i, pair in enumerate(angular.pairs) if set(pair) == {shapes["low"], shapes["high"]})
        pairs = angular.pool.candidates.pairs.numpy()[p]
        self.assertGreater(np.abs(pairs[0, 3:]).max(), 0.0)
        np.testing.assert_array_equal(pairs[0, 3:], -pairs[1, 3:])

    def test_publication_adds_pair_torques(self):
        self.check_publication_adds_pair_torques("cpu")

    def check_link_publication_adds_joint_force(self, device):
        """T17: on a link pair the published joint force is minus the shape contact and angular residuals."""
        from newton.tests.test_monolithic_contact_angular_kinematics import link_target_scene  # noqa: PLC0415

        model, _ = link_target_scene(device)
        run = sphere_solver(model, device)
        state, control = run.create_state(dt=0.002), run.create_control()
        qd = state.joint_qd.numpy()
        qd[-1] = 1.0  # the free cube spins about z
        state.joint_qd.assign(qd)
        run.reset_state(state, dt=0.002)
        run.step(state, state, control, dt=0.002)
        self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
        rows = run._contact._model_rows.numpy()
        contact, angular = run._contact.residual.numpy(), run._angular.pool.residual.result.numpy()
        published = state._monolithic_coupled.contact_joint_force.numpy()
        expected = np.where(rows >= 0, -contact[np.maximum(rows, 0)] - angular[np.maximum(rows, 0)], 0.0)
        np.testing.assert_allclose(published, expected, rtol=0, atol=0)
        self.assertGreater(np.abs(angular[rows[rows >= 0]]).max(), 0.0)

    def test_link_publication_adds_joint_force(self):
        self.check_link_publication_adds_joint_force("cpu")

    def check_floating_root_rows(self, device):
        """T17: a floating root's rows 3-5 of the published joint force carry the pair torque in the world frame: a
        sphere turned 90 degrees about x spins about world z, and its angular rows hold (0, 0, -mu_t N kappa), not the
        body-frame components."""
        turn = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
        model = sphere_scene(device, mu=(0.0, 0.01, 0.0), rotation=turn)
        run = sphere_solver(model, device, friction_coefficient=0.0)
        state, control = _settle(run, steps=10)
        _spin(run, state, (0.0, 0.0, 2.0))
        run.step(state, state, control, dt=0.002)
        self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
        angular = run._angular
        rows = run._contact._model_rows.numpy()[3:6]
        side = angular.pair_shapes.numpy()[0].tolist().index(1)  # shape 1 is the sphere
        torque = angular.pool.candidates.pairs.numpy()[0, side, 3:].astype(np.float64)
        bound = float(angular.pair_mu.numpy()[0, 0]) * float(angular.load.numpy()[0] * angular.coherence.numpy()[0])
        np.testing.assert_allclose(torque, [0.0, 0.0, -bound], atol=1e-9 * bound)
        published = state._monolithic_coupled.contact_joint_force.numpy().astype(np.float64)[3:6]
        contact = run._contact.residual.numpy().astype(np.float64)[rows]
        np.testing.assert_allclose(published + contact, torque, rtol=1e-12, atol=1e-15)

    def test_floating_root_rows_are_world_torques(self):
        self.check_floating_root_rows("cpu")

    def test_energy_acceptance_stays_variational(self):
        """T19: with no translational friction the angular term keeps the acceptance variational."""
        model = sphere_scene(mu=(0.0, 0.01, 0.002))
        run = sphere_solver(model, friction_coefficient=0.0)
        self.assertTrue(run._conservative_energy())
        state, control = _settle(run, steps=5)
        _spin(run, state, (0.0, 0.0, 2.0))
        run.step(state, state, control, dt=0.002)
        stats = run.last_stats
        self.assertEqual(stats.variational["energy_acceptance"], "variational")
        trials = [t for t in stats.variational["trials"] if t.get("accepted")]
        self.assertGreater(len(trials), 0)
        # Each accepted trial lowers the energy (within its stated noise).
        for trial in trials:
            self.assertLessEqual(trial["energy_change"], trial["energy_noise"], trial)
        energies = [t["energy"] for t in trials]
        noise = max(t["energy_noise"] for t in trials)
        self.assertTrue(all(b <= a + noise for a, b in itertools.pairwise(energies)), energies)

    def test_checkpoint_identity(self):
        """T14: the pair table, coefficients and velocity scale bind states and checkpoints; the schema version
        does not change."""
        model = sphere_scene()
        run = sphere_solver(model)
        state = run.create_state(dt=0.002)
        run.step(state, state, run.create_control(), dt=0.002)
        sphere_solver(model)._states.validate(state)
        others = {
            "scale": sphere_solver(model, angular_friction_velocity_scale=0.2),
            "coefficient": sphere_solver(
                model,
                contact_friction={
                    "source": "model",
                    "overrides": [{"pair": ("ball", "ground"), "mu": 0.5, "mu_torsional": 0.02}],
                },
            ),
            "rolling": sphere_solver(
                model,
                contact_friction={
                    "source": "model",
                    "overrides": [{"pair": ("ball", "ground"), "mu": 0.5, "mu_torsional": 0.01, "mu_rolling": 0.004}],
                },
            ),
            # Material mode without angular coefficients (PR2's material mode): no angular term, no identity field.
            "material": sphere_solver(
                model,
                contact_friction={
                    "source": "model",
                    "overrides": [{"pair": ("ball", "ground"), "mu": 0.5, "mu_torsional": 0.0, "mu_rolling": 0.0}],
                },
            ),
            "off": sphere_solver(model, contact_friction=None),
        }
        self.assertIsNone(others["material"]._angular)
        for name, other in others.items():
            with self.subTest(other=name), self.assertRaises(ValueError):
                other._states.validate(state)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            run.save_checkpoint(state, path)
            target = others["scale"]
            with self.assertRaises(ValueError):
                target.load_checkpoint(target.create_state(dt=0.002), path)
            same = sphere_solver(model)
            same.load_checkpoint(same.create_state(dt=0.002), path)
            version = int(np.load(path)["history.schema_version"][0])
            # A checkpoint of material mode without angular friction is rejected once angular friction is on.
            material = others["material"]
            material_path = Path(directory) / "material.npz"
            material_state = material.create_state(dt=0.002)
            material.step(material_state, material_state, material.create_control(), dt=0.002)
            material.save_checkpoint(material_state, material_path)
            # Its configuration lacks the angular identity field (the friction table differs as well).
            self.assertIn("contact_angular", same._coupled_config)
            self.assertNotIn("contact_angular", material._coupled_config)
            with self.assertRaisesRegex(ValueError, "Incompatible articulation state configuration"):
                same.load_checkpoint(same.create_state(dt=0.002), material_path)
            off = others["off"]
            off_path = Path(directory) / "off.npz"
            off_state = off.create_state(dt=0.002)
            off.save_checkpoint(off_state, off_path)
            self.assertEqual(version, int(np.load(off_path)["history.schema_version"][0]))

    def test_same_tree_pairs_carry_no_common_row_torque(self):
        """T2: on an A-self pair the angular residual on the common root path rows is exactly zero."""
        from newton.tests.test_monolithic_contact_self_collision import make_solver, two_branch_tree  # noqa: PLC0415

        for root in ("revolute", "free"):
            for precision in ("fp64", "fp32"):
                with self.subTest(root=root, precision=precision):
                    model = two_branch_tree("cpu", root=root)
                    model.shape_material_mu_torsional.fill_(0.01)
                    model.shape_material_mu_rolling.fill_(0.002)
                    run = make_solver(model, precision, contact_friction={"source": "model"})
                    hub = next(a for a in run._actors.actors if a.kind == "articulation")
                    shared = range(hub.dof_start, hub.dof_start + (6 if root == "free" else 1))
                    state, control = run.create_state(dt=1e-3), run.create_control()
                    touched = False
                    for _ in range(60):
                        run.step(state, state, control, dt=1e-3)
                        self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
                        residual = run._angular.pool.residual.result.numpy()
                        touched |= bool(np.abs(residual).max() > 0)
                        np.testing.assert_array_equal(residual[list(shared)], 0.0)
                    self.assertTrue(touched)

    def check_new_contact(self, device):
        """T8: a pair unloaded at the step start contributes nothing in that step, however deep it gets: no record,
        no triplet and a zero residual; it contributes from the next step."""
        model = sphere_scene(device, height=0.05 + R + 2e-4)
        run = sphere_solver(model, device)
        state, control = run.create_state(dt=0.002), run.create_control()
        seen = []
        for _ in range(40):
            run.step(state, state, control, dt=0.002)
            self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
            records = run._angular.pool.records
            residual = np.abs(run._angular.pool.residual.result.numpy()).max()
            seen.append(
                (
                    float(run._angular.load.numpy()[0]),
                    int(records.count.numpy()[0]),
                    int(records.triplet_count.numpy()[0]),
                )
            )
            if seen[-1][0] == 0.0:
                self.assertEqual(seen[-1][1:], (0, 0))
                self.assertEqual(residual, 0.0)
            else:
                self.assertEqual(seen[-1][1], 1)
                self.assertGreater(seen[-1][2], 0)
        self.assertEqual(seen[0], (0.0, 0, 0))
        self.assertTrue(any(load > 0 for load, _, _ in seen))

    def test_new_contact_waits_for_the_next_step(self):
        self.check_new_contact("cpu")

    def test_translational_friction_adds_to_the_pair_torque(self):
        """T9: a sphere sliding along x while it spins about z: the pair torque keeps the size mu_t N kappa and points
        against the normal (the angular term does not see the slip; the torque is -(I + E_b) J_l^-T g, so a phi
        that is not along n, here the roll friction starts within the step, tilts it by at most |phi| and changes
        its size at second order); the shape contact's friction force opposes the slide within mu times the
        step-start load, and the published torque about z opposes the spin."""
        for precision, exact in (("fp64", 1e-12), ("fp32", 2e-6)):
            with self.subTest(precision=precision):
                model = sphere_scene(mu=(0.5, 0.01, 0.0))
                run = sphere_solver(model, precision=precision)
                state, control = _settle(run, steps=20)
                qd = state.joint_qd.numpy()
                qd[:] = 0.0
                qd[0], qd[5] = 0.2, 2.0
                state.joint_qd.assign(qd)
                run.reset_state(state, dt=0.002)
                run.step(state, state, control, dt=0.002)
                self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
                angular = run._angular
                bound = float(angular.pair_mu.numpy()[0, 0]) * float(
                    angular.load.numpy()[0] * angular.coherence.numpy()[0]
                )
                torque = angular.pool.force.result.numpy().astype(np.float64)[3:6]
                size = np.linalg.norm(angular.rotation.numpy()[0].astype(np.float64))
                normal = angular.normal.numpy()[0].astype(np.float64)
                self.assertAlmostEqual(np.linalg.norm(torque) / bound, 1.0, delta=max(exact, size * size))
                self.assertGreaterEqual(-(torque @ normal) / np.linalg.norm(torque), np.cos(size))
                published = state._monolithic_coupled.contact_body_force.numpy().astype(np.float64).reshape(-1)[:6]
                force = published[:3]
                self.assertGreater(force[2], 0.0)
                self.assertLess(force[0], 0.0)
                # Friction carries the lagged step-start load (the pair's N under the guard policy), not the
                # published normal force of this still settling sphere.
                # The slide (0.2 m/s) is far beyond the friction falloff, so the law is saturated: |F_t| = mu N up to
                # the spread of slip directions the spin adds across the patch.
                load = float(angular.load.numpy()[0])
                self.assertLessEqual(np.linalg.norm(force[:2]), 0.5 * load * (1 + 1e-5))
                self.assertGreaterEqual(np.linalg.norm(force[:2]), 0.99 * 0.5 * load)
                self.assertLess(published[5], 0.0)

    def test_contact_start_failure_restarts_as_without_angular_friction(self):
        """T13: a failed shape-contact step start is the contact check's failure alone, with or without angular
        friction: the step takes the same contact-geometry restart and ends the same way. The angular term zeroes
        its pairs and records the inherited failure apart from its own checks."""
        from newton.tests.test_monolithic_solver_predictor_fallback import _report_sample  # noqa: PLC0415

        outcomes = {}
        for name, mu in (("on", (0.5, 0.01, 0.002)), ("off", (0.5, 0.0, 0.0))):
            run = sphere_solver(sphere_scene(mu=mu))
            state, control = _settle(run, steps=5)
            batch = run._contact._batch
            begin = batch.begin_step

            def failed_start(*args, begin=begin, batch=batch, **kwargs):
                begin(*args, **kwargs)
                code = int(ContactStatus.INVALID_GEOMETRY)
                wp.launch(_report_sample, 1, [batch.start_flags, 0, code], device=batch.device)

            with patch.object(batch, "begin_step", side_effect=failed_start):
                run.step(state, state, control, dt=0.002)
            stats = run.last_stats
            outcomes[name] = (stats.rolled_back, stats.status, stats.predictor_fallbacks)
            if run._angular is not None:
                angular = run._angular
        self.assertEqual(outcomes["on"], outcomes["off"])
        self.assertTrue(outcomes["off"][0])
        self.assertEqual(outcomes["off"][2], 1)
        self.assertEqual(int(angular.contact_start_failed.numpy()[0]), 1)
        np.testing.assert_array_equal(angular.start_flags.numpy(), [0, 2147483647, 0])
        np.testing.assert_array_equal(angular.load.numpy(), 0.0)

    def test_angular_failure_does_not_restart(self):
        """T13: an angular friction failure at the inertial prediction ends the step without the contact-geometry
        restart."""
        from newton.tests.test_monolithic_solver_predictor_fallback import _report_sample  # noqa: PLC0415

        run = sphere_solver(sphere_scene())
        state, control = _settle(run, steps=5)
        _spin(run, state, (0.0, 0.0, 2.0))
        angular = run._angular
        kinematics, calls = angular._kinematics, []

        def failed_kinematics(*args, kinematics=kinematics, calls=calls, **kwargs):
            kinematics(*args, **kwargs)
            calls.append(1)
            if len(calls) == 1:
                wp.launch(_report_sample, 1, [angular.flags, 0, 1], device=angular.device)

        with patch.object(angular, "_kinematics", side_effect=failed_kinematics):
            run.step(state, state, control, dt=0.002)
        stats = run.last_stats
        self.assertTrue(stats.rolled_back)
        self.assertEqual(stats.status, run.Status.NONFINITE)
        self.assertEqual(stats.predictor_fallbacks, 0)
        self.assertIn("angular friction", stats.failure_reason)

    def check_restart_paths(self, device, precisions, graph):
        """T13: with angular friction on, the contact-geometry and the domain restart publish the same step."""
        from newton.tests.test_monolithic_solver_coupled import snapshot  # noqa: PLC0415
        from newton.tests.test_monolithic_solver_predictor_fallback import _report_sample  # noqa: PLC0415

        for precision in precisions:
            with self.subTest(precision=precision):
                published = {}
                for trigger in ("contact_geometry", "domain"):
                    model = sphere_scene(device)
                    run = sphere_solver(model, device, precision, graph)
                    state, control = _settle(run, steps=10)
                    _spin(run, state, (0.0, 0.0, 2.0))
                    batch = run._contact._batch
                    evaluate, calls = batch.evaluate, []

                    def rejected_prediction(*args, evaluate=evaluate, calls=calls, batch=batch, **kwargs):
                        evaluate(*args, **kwargs)
                        calls.append(1)
                        if len(calls) == 1:
                            wp.launch(
                                _report_sample,
                                1,
                                [batch.flags, 0, int(ContactStatus.INVALID_GEOMETRY)],
                                device=batch.device,
                            )

                    original, domain_calls = run._domain, []

                    def first_outside(candidate, original=original, domain_calls=domain_calls):
                        domain_calls.append(candidate)
                        return False if len(domain_calls) == 1 else original(candidate)

                    with ExitStack() as stack:
                        if trigger == "contact_geometry":
                            stack.enter_context(patch.object(batch, "evaluate", side_effect=rejected_prediction))
                        else:
                            stack.enter_context(patch.object(run, "_domain", side_effect=first_outside))
                        run.step(state, state, control, dt=0.002)
                    stats = run.last_stats
                    self.assertTrue(stats.converged, f"{trigger}: {stats.status}: {stats.failure_reason}")
                    self.assertEqual(stats.predictor_fallbacks, 1)
                    self.assertGreater(float(run._angular.load.numpy()[0]), 0.0)
                    published[trigger] = (snapshot(state), stats.nonlinear_iterations)
                geometry, domain = published["contact_geometry"], published["domain"]
                self.assertEqual(geometry[1], domain[1])
                for key, value in domain[0].items():
                    np.testing.assert_array_equal(geometry[0][key], value, err_msg=key)

    def test_restart_paths_agree(self):
        self.check_restart_paths("cpu", ("fp64", "fp32"), False)


@unittest.skipUnless(CUDA, "CUDA unavailable")
class TestAngularFrictionDevices(unittest.TestCase):
    def test_graph_keys_and_storage_hold_across_dt_cuda(self):
        """T11: CUDA graphs keep their count and match the eager path bit for bit across three dt values (FP32 and
        FP64)."""
        for precision in ("fp32", "fp64"):
            with self.subTest(precision=precision):
                self.check_graph_keys(precision)

    def check_graph_keys(self, precision):
        results = {}
        for graph in (True, False):
            model = sphere_scene("cuda:0")
            run = sphere_solver(model, "cuda:0", precision, graph)
            state, control = _settle(run, steps=5)
            _spin(run, state, (0.0, 0.0, 2.0))
            rows = []
            counts = []
            for dt in (0.002, 0.001, 0.003, 0.002, 0.001, 0.003):
                run.step(state, state, control, dt=dt)
                self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
                rows.append(state.joint_qd.numpy().copy())
                summary = run._angular.graphs.summary()["segments"]
                counts.append({name: value["resident_graphs"] for name, value in summary.items()})
            results[graph] = rows
            if graph:
                self.assertEqual(counts[2], counts[-1])
                self.assertTrue(all(v <= 6 for v in counts[-1].values()))
        for a, b in zip(results[True], results[False], strict=True):
            np.testing.assert_array_equal(a, b)

    def test_new_contact_waits_for_the_next_step_cuda(self):
        TestAngularFrictionSolver.check_new_contact(self, "cuda:0")

    def test_restart_paths_agree_cuda_graph(self):
        TestAngularFrictionSolver.check_restart_paths(self, "cuda:0", ("fp32",), True)

    def test_publication_cuda(self):
        TestAngularFrictionSolver.check_publication_adds_pair_torques(self, "cuda:0")
        TestAngularFrictionSolver.check_link_publication_adds_joint_force(self, "cuda:0")
        TestAngularFrictionSolver.check_floating_root_rows(self, "cuda:0")

    def test_stiff_stick_converges_in_one_step_cuda_graph(self):
        TestAngularFrictionSolver.check_stiff_stick(self, "cuda:0", True)

    def test_checkpoints_move_between_cpu_and_cuda(self):
        """T14: a checkpoint written on one device loads on the other (FP64), with the same state."""
        with tempfile.TemporaryDirectory() as directory:
            runs = {device: sphere_solver(sphere_scene(device), device) for device in ("cpu", "cuda:0")}
            for source, target in (("cpu", "cuda:0"), ("cuda:0", "cpu")):
                with self.subTest(source=source):
                    run = runs[source]
                    state, _control = _settle(run, steps=3)
                    path = Path(directory) / f"{source.replace(':', '')}.npz"
                    run.save_checkpoint(state, path)
                    loaded = runs[target].create_state(dt=0.002)
                    runs[target].load_checkpoint(loaded, path)
                    np.testing.assert_array_equal(loaded.joint_q.numpy(), state.joint_q.numpy())
                    np.testing.assert_array_equal(loaded.joint_qd.numpy(), state.joint_qd.numpy())

    def test_disc_face_adds_its_lever_to_the_pair_torque_cuda(self):
        """T9 (U7, D6): a flat disc spinning on its face with mu > 0 carries mu_t N + (2/3) mu R N about the normal:
        the pair torque plus the distributed translational friction of the face, N the step-start load both carry
        (CUDA texture SDF, FP32 graph; measured 0.1-0.2% low, the 48-gon face's sampled lever)."""
        from newton.solvers.experimental.monolithic import build_smooth_sdf  # noqa: PLC0415

        radius, half, mu, mu_t = 0.03, 0.005, 0.1, 2e-4
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = builder.ShapeConfig(density=0.0, mu=mu, mu_torsional=mu_t, mu_rolling=0.0)
        builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.05, cfg=cfg, label="ground")
        mesh = newton.Mesh.create_cylinder(radius, half, up_axis=newton.Axis.Z, segments=48)
        mesh.build_sdf(
            device="cuda:0",
            max_resolution=128,
            margin=0.02,
            narrow_band_range=(-0.05, 0.05),
            texture_format="float32",
            sign_method="winding",
        )
        disc = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + half), wp.quat_identity()),
            mass=0.1,
            inertia=wp.diag(wp.vec3(2.3333e-5, 2.3333e-5, 4.5e-5)),
            label="disc",
        )
        builder.add_shape_convex_hull(disc, mesh=mesh, cfg=cfg, label="disc")
        builder.add_articulation([builder.add_joint_free(disc)])
        model = builder.finalize(device="cuda:0")
        run = sphere_solver(
            model,
            "cuda:0",
            "fp32",
            True,
            contact_stiffness=5e9,
            friction_velocity_scale=0.001,
            smooth_sdf=build_smooth_sdf(model),
        )
        state, control = _settle(run, steps=25)
        _spin(run, state, (0.0, 0.0, 6.0))
        for _ in range(3):
            run.step(state, state, control, dt=0.002)
            self.assertTrue(run.last_stats.converged, run.last_stats.failure_reason)
            published = state._monolithic_coupled.contact_body_force.numpy().astype(np.float64).reshape(-1)[:6]
            # Both terms carry the lagged step-start load N (the pair's, with coherence 1 on a flat face).
            load = float(run._angular.load.numpy()[0] * run._angular.coherence.numpy()[0])
            expected = -(mu_t + 2.0 / 3.0 * mu * radius) * load
            self.assertAlmostEqual(published[5] / expected, 1.0, delta=0.01)

    def test_cpu_and_cuda_agree(self):
        """T18: one FP64 step of the spinning sphere on CPU and CUDA: residual and energy agree to 1e-12."""
        values = {}
        for device in ("cpu", "cuda:0"):
            model = sphere_scene(device)
            run = sphere_solver(model, device)
            state, control = _settle(run, steps=10)
            _spin(run, state, (0.0, 0.0, 2.0))
            run.step(state, state, control, dt=0.002)
            values[device] = (
                run._angular.pool.residual.result.numpy().copy(),
                run._angular.energy.numpy().copy(),
                state.joint_qd.numpy().copy(),
            )
        for cpu, cuda in zip(values["cpu"], values["cuda:0"], strict=True):
            np.testing.assert_allclose(cuda, cpu, rtol=1e-12, atol=1e-14 * max(1.0, np.abs(cpu).max()))


if __name__ == "__main__":
    unittest.main()
