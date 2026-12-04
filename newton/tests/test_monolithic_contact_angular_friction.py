# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Torsional and rolling friction between rigid bodies and links (P9f PR3b): the pair law, its tangent, torques
and arithmetic magnitudes. The pair kinematics and step-start loads are tested in
``test_monolithic_contact_angular_kinematics``."""

import unittest

import numpy as np
import warp as wp

import newton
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
    normals = rng.standard_normal((angular.count, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    loads, coherence = rng.uniform(1.0, 20.0, angular.count), rng.uniform(0.5, 1.0, angular.count)
    angular.load.assign(loads)
    angular.normal.assign(normals)
    angular.coherence.assign(coherence)
    return loads * coherence, normals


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
        """T6, T7: each pair's three weighted factors assemble J^T H_GN J of an independent Gauss-Newton Hessian;
        weights are nonnegative and the block is positive semidefinite."""
        model, _ = mixed_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        amplitudes, normals = _inject(angular, 2)
        config = _Configuration(run)
        mu = angular.pair_mu.numpy().astype(np.float64)
        for scale in (0.3, 1e-3):
            with self.subTest(scale=scale):
                _evaluate(angular, config, _scaled_configuration(config, 3, scale))
                for p, (block, phi, jacobian, weights, _f) in enumerate(_pair_matrices(angular)):
                    reference = jacobian @ _gauss_newton(phi, normals[p], amplitudes[p], mu[p]) @ jacobian.T
                    scale_b = max(1.0, np.abs(reference).max())
                    np.testing.assert_allclose(block, reference, atol=1e-9 * scale_b, err_msg=f"pair {p}")
                    self.assertTrue(np.all(weights >= 0))
                    self.assertGreaterEqual(np.linalg.eigvalsh(block).min(), -1e-12 * scale_b)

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
        angular.previous_rotation.assign([-phi])
        reversed_energy, reversed_residual = _evaluate(angular, config, configuration)
        weights = angular.pool.candidates.weights.numpy()[0].astype(np.float64)
        np.testing.assert_allclose(weights, [mu[0] * 10 / 0.3, mu[1] * 10 / rho, mu[1] * 10 / rho], rtol=1e-9)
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
        self.assertNotEqual(int(angular.pool.records.flags.numpy()[0]), 0)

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

    def test_pair_without_torsion_factor_does_not_raise_coordinates(self):
        """A pair whose every column is perpendicular to the normal (a hinge about x against a z normal) writes no
        coordinate rounding."""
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


if __name__ == "__main__":
    unittest.main()
