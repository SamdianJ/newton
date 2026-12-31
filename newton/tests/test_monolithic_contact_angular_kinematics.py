# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pair kinematics of torsional and rolling friction: pair table, relative rotation, angular Jacobian and
step-start pair load (P9f PR3a). The friction law and its producer are not part of these tests."""

import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import warp as wp

import newton
from newton._src.solvers.monolithic import producers
from newton._src.solvers.monolithic.contact_angular import (
    _AngularFriction,
    angular_falloff,
    angular_velocity_scale,
    relative_rotation,
)
from newton.solvers.experimental.monolithic import SolverMonolithic

# Like the module under test: the antisymmetry check of the relative rotation is bit for bit.
wp.set_module_options({"fuse_fp": False})

CUDA = wp.is_cuda_available()
MU = 0.4, 0.01, 0.002  # sliding, torsional [m], rolling [m]


def _cfg(builder, mu=MU):
    return builder.ShapeConfig(mu=mu[0], mu_torsional=mu[1], mu_rolling=mu[2])


def mixed_scene(device="cpu"):
    """Static ground, a fixed-base chain (revolute z, revolute x, prismatic y, revolute y), a floating tree
    (FREE root and a revolute child) and a free sphere: every rigid/link pair kind except A-self. Shapes are far
    apart; the kinematics do not need contact."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _cfg(builder)
    inertia = wp.diag(wp.vec3(0.01))
    shapes = {
        "ground": builder.add_shape_box(
            -1,
            xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()),
            hx=3.0,
            hy=3.0,
            hz=0.05,
            cfg=cfg,
            label="ground",
        )
    }
    parent, joints = -1, []
    for i, (kind, axis) in enumerate(
        (("revolute", (0, 0, 1)), ("revolute", (1, 0, 0)), ("prismatic", (0, 1, 0)), ("revolute", (0, 1, 0)))
    ):
        link = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.2 * (i + 1)), wp.quat_identity()),
            mass=1.0,
            inertia=inertia,
            label=f"chain_{i}",
        )
        shapes[f"chain_{i}"] = builder.add_shape_box(link, hx=0.04, hy=0.04, hz=0.04, cfg=cfg, label=f"chain_{i}")
        add = builder.add_joint_revolute if kind == "revolute" else builder.add_joint_prismatic
        joints.append(
            add(
                parent,
                link,
                axis=axis,
                limit_ke=0.0,
                limit_kd=0.0,
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()),
                child_xform=wp.transform_identity(),
            )
        )
        parent = link
    builder.add_articulation(joints)
    root = builder.add_link(
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.5), wp.quat_identity()), mass=1.0, inertia=inertia, label="float_root"
    )
    shapes["float_root"] = builder.add_shape_box(root, hx=0.04, hy=0.04, hz=0.04, cfg=cfg, label="float_root")
    child = builder.add_link(
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.7), wp.quat_identity()), mass=1.0, inertia=inertia, label="float_child"
    )
    shapes["float_child"] = builder.add_shape_box(child, hx=0.04, hy=0.04, hz=0.04, cfg=cfg, label="float_child")
    builder.add_articulation(
        [
            builder.add_joint_free(root),
            builder.add_joint_revolute(
                root,
                child,
                axis=(1, 0, 0),
                limit_ke=0.0,
                limit_kd=0.0,
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()),
                child_xform=wp.transform_identity(),
            ),
        ]
    )
    ball = builder.add_link(
        xform=wp.transform(wp.vec3(-1.0, 0.0, 0.5), wp.quat_identity()), mass=1.0, inertia=inertia, label="ball"
    )
    shapes["ball"] = builder.add_shape_sphere(ball, radius=0.05, cfg=cfg, label="ball")
    builder.add_articulation([builder.add_joint_free(ball)])
    return builder.finalize(device=device), shapes


def resting_scene(device="cpu", *, stack=False, mu=MU):
    """A box resting on static ground (rigid-static), with ``stack`` a second box on it (R-R), pressed 0.2 mm."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _cfg(builder, mu)
    shapes = {"ground": builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.05, cfg=cfg, label="ground")}
    h = 0.05
    for i, name in enumerate(("low", "high")[: 2 if stack else 1]):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + h + 2 * h * i - 2e-4 * (i + 1)), wp.quat_identity()),
            mass=1.0,
            inertia=wp.diag(wp.vec3(2 * h * h / 3)),
            label=name,
        )
        shapes[name] = builder.add_shape_box(body, hx=h, hy=h, hz=h, cfg=cfg, label=name)
        builder.add_articulation([builder.add_joint_free(body)])
    return builder.finalize(device=device), shapes


def rotated_scene(device="cpu"):
    """Frames that differ from the world: the static ground's shape transform turns it 90 degrees about x (its
    thin axis is local y), the lower cube starts turned 90 degrees about x and the upper one 90 degrees about y."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _cfg(builder)
    h = 0.05
    turn_x = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
    turn_y = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi)
    shapes = {
        "ground": builder.add_shape_box(
            -1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), turn_x), hx=1.0, hy=0.05, hz=1.0, cfg=cfg, label="ground"
        )
    }
    for i, (name, turn) in enumerate((("low", turn_x), ("high", turn_y))):
        body = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + h + 2 * h * i - 2e-4 * (i + 1)), turn),
            mass=1.0,
            inertia=wp.diag(wp.vec3(2 * h * h / 3)),
            label=name,
        )
        shapes[name] = builder.add_shape_box(body, hx=h, hy=h, hz=h, cfg=cfg, label=name)
        builder.add_articulation([builder.add_joint_free(body)])
    return builder.finalize(device=device), shapes


def link_target_scene(device="cpu"):
    """A link as a contact target: a fixed-base revolute link at 90 degrees about x carries a cube, and a free cube
    turned 30 degrees about z rests on it (A-R, with samples on the link as target)."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _cfg(builder)
    h = 0.05
    turn_x = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
    arm = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), turn_x), mass=1.0, inertia=wp.diag(wp.vec3(0.01)), label="arm"
    )
    shapes = {"arm": builder.add_shape_box(arm, hx=h, hy=h, hz=h, cfg=cfg, label="arm")}
    joint = builder.add_joint_revolute(
        -1,
        arm,
        axis=(1, 0, 0),
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform_identity(),
        limit_ke=0.0,
        limit_kd=0.0,
    )
    builder.joint_q[-1] = 0.5 * np.pi
    builder.add_articulation([joint])
    free = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2 * h - 2e-4), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), np.pi / 6)),
        mass=1.0,
        inertia=wp.diag(wp.vec3(2 * h * h / 3)),
        label="free",
    )
    shapes["free"] = builder.add_shape_box(free, hx=h, hy=h, hz=h, cfg=cfg, label="free")
    builder.add_articulation([builder.add_joint_free(free)])
    return builder.finalize(device=device), shapes


def two_patch_scene(device="cpu"):
    """One free mesh of two disjoint cubes (0.4 m apart) resting on static ground: one pair, two contact patches."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    h, x = 0.05, 0.2
    cube = np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)])
    faces = np.array(
        [
            (0, 1, 3),
            (0, 3, 2),
            (4, 6, 7),
            (4, 7, 5),
            (0, 4, 5),
            (0, 5, 1),
            (2, 3, 7),
            (2, 7, 6),
            (0, 2, 6),
            (0, 6, 4),
            (1, 5, 7),
            (1, 7, 3),
        ]
    )
    offset = np.array([x, 0.0, 0.0])
    mesh = newton.Mesh(np.concatenate((cube - offset, cube + offset)), np.concatenate((faces, faces + 8)).ravel())
    shapes = {"ground": builder.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.05, cfg=_cfg(builder), label="ground")}
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + h - 2e-4), wp.quat_identity()),
        mass=1.0,
        inertia=wp.diag(wp.vec3(0.01)),
        label="pair",
    )
    # Not a particle target: a mesh target needs CUDA SDF textures.
    cfg = builder.ShapeConfig(mu=MU[0], mu_torsional=MU[1], mu_rolling=MU[2], has_particle_collision=False)
    shapes["pair"] = builder.add_shape_mesh(body, mesh=mesh, cfg=cfg, label="pair")
    builder.add_articulation([builder.add_joint_free(body)])
    return builder.finalize(device=device), shapes


def _shape_heights(model):
    """World height of every shape's body (zero for static shapes)."""
    bodies, body_q = model.shape_body.numpy(), model.body_q.numpy()
    return [0.0 if body < 0 else body_q[body][2] for body in bodies]


def solver_for(model, **options):
    options.setdefault("friction_velocity_scale", 0.01)
    options.setdefault("mass_mode", "lumped")
    options.setdefault("contact_friction", {"source": "model"})
    return SolverMonolithic(model, **options)


def _quat_exp(v):
    """Quaternion (x, y, z, w) of the rotation vector v."""
    angle = np.linalg.norm(v)
    if angle == 0:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = v / angle
    return np.concatenate((np.sin(angle / 2) * axis, [np.cos(angle / 2)]))


def _quat_mul(a, b):
    av, aw, bv, bw = a[:3], a[3], b[:3], b[3]
    return np.concatenate((aw * bv + bw * av + np.cross(av, bv), [aw * bw - av @ bv]))


def _quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _quat_matrix(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _log(rotation):
    """Reference rotation vector of a rotation matrix, through its quaternion (independent of the module)."""
    m = rotation
    trace = np.trace(m)
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = np.zeros(4)
        q[i], q[j], q[k] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
        q[3] = (m[k, j] - m[j, k]) / s
    if q[3] < 0:
        q = -q
    v = np.linalg.norm(q[:3])
    return np.zeros(3) if v == 0 else 2 * np.arctan2(v, q[3]) * q[:3] / v


class _Configuration:
    """Drive a solver's private kinematics to configurations relative to its initial (step-start) state."""

    def __init__(self, solver):
        self.solver, self.k = solver, solver._kinematics
        self.state = solver.create_state(dt=0.002)
        history = self.state._monolithic_coupled
        self.history = history
        self.q0 = self.state.joint_q.numpy().copy()
        roots = getattr(history, "floating_rotation", None)
        self.roots0 = None if roots is None else roots.numpy().copy()
        self.rigid0 = history.rigid_rotation.numpy().astype(np.float64)
        self.links0 = self.links(self.q0, self.roots0)[0]
        model = solver.model
        self.types, self.parents = model.joint_type.numpy(), model.joint_parent.numpy()
        self.q_start, self.qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        self.rows = {}
        rigid_local = 0
        for actor in solver._actors.actors:
            if actor.kind == "rigid":
                for j in range(6):
                    self.rows[actor.dof_start + j] = ("rigid", rigid_local, j)
                rigid_local += 1
            elif actor.kind == "articulation":
                for j, dof in enumerate(actor.dof_indices):
                    self.rows[actor.dof_start + j] = ("articulation", int(dof), j)

    def links(self, q, roots):
        self.state.joint_q.assign(q)
        if roots is not None:
            self.history.floating_rotation.assign(roots)
        k = self.k
        k.evaluate(k.gather_q(self.state), roots=k.state_roots(self.state))
        return k.rotations.numpy().astype(np.float64), wp.clone(k.jw)

    def steps(self, q, roots, rigid):
        """Link rotation steps E, rigid rotation step quaternions and jw of a configuration."""
        rotations, jw = self.links(q, roots)
        e = np.einsum("bij,bkj->bik", rotations, self.links0) - np.eye(3)
        dtype = self.solver._dtype
        matrix, quat = (wp.mat33d, wp.quatd) if dtype == wp.float64 else (wp.mat33, wp.quat)
        device = self.solver.model.device
        steps = np.asarray([_quat_mul(r, _quat_conj(r0)) for r, r0 in zip(rigid, self.rigid0, strict=True)])
        return (
            wp.array(e, dtype=matrix, device=device),
            wp.array(steps.reshape(-1, 4), dtype=quat, device=device),
            jw,
        )

    def perturb(self, row, h, q, roots, rigid):
        """Copies of the configuration with the DoF of global row ``row`` moved by ``h`` (a left rotation for
        rotation rows of rigid bodies and floating roots, none for their translation rows)."""
        q, roots, rigid = q.copy(), None if roots is None else roots.copy(), rigid.copy()
        kind, index, j = self.rows[row]
        if kind == "rigid":
            if j >= 3:
                rigid[index] = _quat_mul(_quat_exp(h * np.eye(3)[j - 3]), rigid[index])
            return q, roots, rigid
        joint = int(np.searchsorted(self.qd_start, index, side="right") - 1)
        local = index - int(self.qd_start[joint])
        if self.types[joint] == newton.JointType.FREE and self.parents[joint] == -1:
            if local >= 3:
                roots[0] = _quat_mul(_quat_exp(h * np.eye(3)[local - 3]), roots[0])
            return q, roots, rigid
        q[int(self.q_start[joint]) + local] += h
        return q, roots, rigid


class TestAngularPairTable(unittest.TestCase):
    """Which pairs carry angular friction, their coefficients and their support columns."""

    def test_pair_kinds_coefficients_and_support(self):
        model, _shapes = mixed_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        kinds = run._contact.actor_samples.pair_kinds
        expected = {pair for pair, kind in kinds.items() if kind in ("rigid-static", "R-R", "A-static", "A-A", "A-R")}
        self.assertEqual({tuple(sorted(p)) for p in angular.pairs}, expected)
        self.assertEqual(set(angular.kinds), {"rigid-static", "A-static", "A-A", "A-R"})
        # Model coefficients are FP32.
        np.testing.assert_array_equal(angular.pair_mu.numpy(), np.tile(np.float32(MU[1:]), (angular.count, 1)))
        # Each pair's samples are one run of the actor samples; the canonical first side is a.
        samples, legacy = run._contact.actor_samples, run._contact.legacy_count
        keys = angular.sample_keys.numpy() - legacy
        signs = angular.sample_signs.numpy()
        sample_offsets = angular.sample_offsets.numpy()
        first = 0
        for p, (a, b) in enumerate(angular.pairs):
            mine = np.flatnonzero(
                (np.minimum(samples.source_shapes, samples.targets) == min(a, b))
                & (np.maximum(samples.source_shapes, samples.targets) == max(a, b))
            )
            self.assertEqual((sample_offsets[p], sample_offsets[p + 1]), (first, first + len(mine)))
            np.testing.assert_array_equal(keys[first : first + len(mine)], mine)
            np.testing.assert_array_equal(signs[first : first + len(mine)], np.where(samples.targets[mine] == b, 1, -1))
            first += len(mine)
            # Support: a's columns then b's, the union of both ends' DoFs.
            begin, end = angular.support_offsets.numpy()[p : p + 2]
            columns = angular.support_columns.numpy()[begin:end]
            sides = angular.support_end.numpy()[begin:end]
            for side, shape in enumerate((a, b)):
                body = int(model.shape_body.numpy()[shape])
                support = run._contact._batch.support
                lo, hi = support.offsets.numpy()[body : body + 2] if body >= 0 else (0, 0)
                np.testing.assert_array_equal(columns[sides == side], support.columns.numpy()[lo:hi])
        self.assertEqual(first, len(keys))

    def test_global_source_and_zero_coefficients_build_no_pairs(self):
        model, _ = mixed_scene()
        for options in ({"contact_friction": None}, {"contact_friction": {"source": "global"}}):
            with self.subTest(options=options):
                run = solver_for(model, **options)
                self.assertEqual(_AngularFriction(run._contact, run._friction).count, 0)
        model, _ = resting_scene(mu=(0.4, 0.0, 0.0))
        run = solver_for(model)
        self.assertEqual(_AngularFriction(run._contact, run._friction).count, 0)
        # An override can turn one pair on.
        run = solver_for(
            model,
            contact_friction={
                "source": "model",
                "overrides": [{"pair": ("low", "ground"), "mu": 0.4, "mu_rolling": 0.003}],
            },
        )
        angular = _AngularFriction(run._contact, run._friction)
        self.assertEqual(angular.count, 1)
        np.testing.assert_array_equal(angular.pair_mu.numpy(), [[0.0, 0.003]])
        # In global mode the shape sides have no angular coefficients; an explicit override still gives its pair
        # angular friction (P9f plan U22).
        run = solver_for(
            model,
            contact_friction={"overrides": [{"pair": ("low", "ground"), "mu": 0.4, "mu_torsional": 0.01}]},
        )
        angular = _AngularFriction(run._contact, run._friction)
        self.assertEqual(angular.count, 1)
        np.testing.assert_array_equal(angular.pair_mu.numpy(), [[0.01, 0.0]])

    def test_split_pair_samples_are_rejected(self):
        """A pair whose samples are not one run of the actor samples is rejected with its shapes."""
        model, _ = resting_scene(stack=True)
        run = solver_for(model)
        samples = run._contact.actor_samples
        first = _AngularFriction(run._contact, run._friction)
        offsets = first.sample_offsets.numpy() - first.sample_offsets.numpy()[0]
        legacy = run._contact.legacy_count
        boundary = int(first.sample_keys.numpy()[offsets[1] - 1]) - legacy
        # Swap the last sample of the first pair with the first sample of the next run.
        for name in ("source_shapes", "targets"):
            values = getattr(samples, name).copy()
            values[[boundary, boundary + 1]] = values[[boundary + 1, boundary]]
            setattr(samples, name, values)
        with self.assertRaisesRegex(ValueError, r"shape pair \(.*\) are not contiguous"):
            _AngularFriction(run._contact, run._friction)

    def test_unrepresentable_coefficients_name_the_pair(self):
        """T12: an override coefficient that overflows or rounds to zero in FP32 is rejected with its shape pair
        when the solver builds its angular term (Model coefficients are already FP32)."""
        model, _ = resting_scene()
        for value in (1e39, 1e-50):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, r"shape pair \('low', 'ground'\).*float32"),
            ):
                solver_for(
                    model,
                    precision=SolverMonolithic.Precision.FP32,
                    contact_friction={
                        "source": "model",
                        "overrides": [{"pair": ("low", "ground"), "mu": 0.4, "mu_torsional": value}],
                    },
                )
        run = solver_for(
            model,
            contact_friction={
                "source": "model",
                "overrides": [{"pair": ("low", "ground"), "mu": 0.4, "mu_torsional": 1e-50}],
            },
        )
        np.testing.assert_array_equal(
            _AngularFriction(run._contact, run._friction).pair_mu.numpy(), [[1e-50, np.float32(0.002)]]
        )

    def test_velocity_scale_and_falloff_are_validated(self):
        """T12: the angular velocity scale and the falloff angle name the parameter."""
        for value in (-0.1, 0.0, float("nan"), float("inf"), True, "0.1"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "angular_friction_velocity_scale"):
                angular_velocity_scale(value, np.float64)
        with self.assertRaisesRegex(ValueError, "not representable in float32"):
            angular_velocity_scale(1e39, np.float32)
        with self.assertRaisesRegex(ValueError, "not representable in float32"):
            angular_velocity_scale(1e-50, np.float32)
        with self.assertRaisesRegex(ValueError, "angular_friction_velocity_scale"):
            angular_velocity_scale(10**400, np.float64)
        self.assertEqual(angular_velocity_scale(0.1, np.float32), np.float32(0.1))
        self.assertEqual(angular_falloff(0.1, 0.002, np.float64), np.float64(0.1) * np.float64(0.002))
        with self.assertRaisesRegex(ValueError, "falloff angle"):
            angular_falloff(1e-30, 1e-30, np.float32)


def _check_jacobian(test, run, *, h=1e-6, seed=0, shared_rows=()):
    """T1: every support column of every pair against central differences of phi; DoFs outside a pair's support
    leave its phi unchanged (to rounding, for the shared columns of same-tree pairs)."""
    angular = _AngularFriction(run._contact, run._friction)
    config = _Configuration(run)
    rng = np.random.default_rng(seed)
    q = config.q0 + 0.3 * rng.standard_normal(config.q0.shape)
    roots = (
        None
        if config.roots0 is None
        else np.asarray([_quat_mul(_quat_exp(0.4 * rng.standard_normal(3)), r) for r in config.roots0])
    )
    rigid = np.asarray([_quat_mul(_quat_exp(0.4 * rng.standard_normal(3)), r) for r in config.rigid0])
    e, r, jw = config.steps(q, roots, rigid)
    angular.kinematics(jw, e, r)
    phi = angular.rotation.numpy().copy()
    jacobian = angular.jacobian.numpy().copy()
    test.assertTrue(np.isfinite(phi).all() and np.isfinite(jacobian).all())
    test.assertEqual(int(angular.flags.numpy()[0]), 0)
    offsets, columns = angular.support_offsets.numpy(), angular.support_columns.numpy()
    checked = 0
    for row in sorted(config.rows):
        values = []
        for sign in (1, -1):
            e, r, jw = config.steps(*config.perturb(row, sign * h, q, roots, rigid))
            angular.kinematics(jw, e, r)
            values.append(angular.rotation.numpy().copy())
        derivative = (values[0] - values[1]) / (2 * h)
        for p in range(angular.count):
            mine = np.flatnonzero(columns[offsets[p] : offsets[p + 1]] == row)
            expected = jacobian[offsets[p] + mine[0]] if len(mine) else np.zeros(3)
            tolerance = 1e-6 * max(1.0, np.abs(expected).max())
            np.testing.assert_allclose(derivative[p], expected, atol=tolerance, err_msg=f"pair {p} row {row}")
            checked += len(mine)
            if row in shared_rows:
                np.testing.assert_allclose(values[0][p], phi[p], atol=1e-13, err_msg=f"shared row {row} pair {p}")
    test.assertEqual(checked, len(columns))


def _random_configuration(config, seed):
    rng = np.random.default_rng(seed)
    q = config.q0 + 0.3 * rng.standard_normal(config.q0.shape)
    roots = (
        None
        if config.roots0 is None
        else np.asarray([_quat_mul(_quat_exp(0.4 * rng.standard_normal(3)), r) for r in config.roots0])
    )
    rigid = np.asarray([_quat_mul(_quat_exp(0.4 * rng.standard_normal(3)), r) for r in config.rigid0])
    return q, roots, rigid


class TestAngularKinematics(unittest.TestCase):
    def test_jacobian_matches_finite_differences(self):
        """T1: free rigid body, fixed-base chain with a prismatic joint, floating root (six columns), A-A, A-R and
        static sides."""
        model, _ = mixed_scene()
        _check_jacobian(self, solver_for(model))

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_jacobian_matches_finite_differences_cuda(self):
        model, _ = mixed_scene("cuda:0")
        _check_jacobian(self, solver_for(model))

    def test_same_tree_pairs_drop_their_common_columns(self):
        """T2: an A-self pair has no column on the common root path, and moving that path leaves phi unchanged."""
        from newton.tests.test_monolithic_contact_self_collision import make_solver, two_branch_tree  # noqa: PLC0415

        for root in ("revolute", "free"):
            with self.subTest(root=root):
                model = two_branch_tree("cpu", root=root)
                model.shape_material_mu_torsional.fill_(0.01)
                model.shape_material_mu_rolling.fill_(0.002)
                run = make_solver(model, contact_friction={"source": "model"})
                angular = _AngularFriction(run._contact, run._friction)
                self.assertEqual(set(angular.kinds), {"A-self"})
                hub = next(a for a in run._actors.actors if a.kind == "articulation")
                # The hub's own DoFs (its world joint, or the floating root's six) are on both branches' paths.
                shared = set(range(hub.dof_start, hub.dof_start + (6 if root == "free" else 1)))
                self.assertFalse(shared & set(angular.support_columns.numpy().tolist()))
                _check_jacobian(self, run, shared_rows=shared)
                # FP32: moving the common path changes phi only by FP32 rounding.
                run = make_solver(model, "fp32", contact_friction={"source": "model"})
                angular = _AngularFriction(run._contact, run._friction)
                config = _Configuration(run)
                q, roots, rigid = _random_configuration(config, 1)
                angular.kinematics(*_ordered(config.steps(q, roots, rigid)))
                phi = angular.rotation.numpy().astype(np.float64)
                for row in sorted(shared):
                    for sign in (1, -1):
                        angular.kinematics(*_ordered(config.steps(*config.perturb(row, sign * 0.05, q, roots, rigid))))
                        np.testing.assert_allclose(angular.rotation.numpy(), phi, atol=4e-6, err_msg=f"row {row}")

    def test_fp32_kinematics_follow_fp64(self):
        """The FP32 kernel instance: phi and every Jacobian column agree with FP64 to FP32 rounding."""
        model, _ = mixed_scene()
        results = []
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            run = solver_for(model, precision=precision)
            angular = _AngularFriction(run._contact, run._friction)
            config = _Configuration(run)
            angular.kinematics(*_ordered(config.steps(*_random_configuration(config, 2))))
            self.assertEqual(int(angular.flags.numpy()[0]), 0)
            results.append((angular.rotation.numpy().astype(np.float64), angular.jacobian.numpy().astype(np.float64)))
        np.testing.assert_allclose(results[1][0], results[0][0], atol=2e-5)
        np.testing.assert_allclose(results[1][1], results[0][1], atol=2e-5)

    def test_kinematics_failure_is_reported_per_call(self):
        """A nonfinite rotation step flags its call and zeroes the pair; the next finite call starts clean."""
        model, shapes = mixed_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        config = _Configuration(run)
        q, roots, rigid = _random_configuration(config, 4)
        bad = rigid.copy()
        bad[0] = np.nan
        angular.kinematics(*_ordered(config.steps(q, roots, bad)))
        self.assertEqual(int(angular.flags.numpy()[0]), 1)
        ball = [p for p, pair in enumerate(angular.pairs) if shapes["ball"] in pair]
        self.assertTrue(ball)
        np.testing.assert_array_equal(angular.rotation.numpy()[ball], 0.0)
        offsets = angular.support_offsets.numpy()
        for p in ball:
            np.testing.assert_array_equal(angular.jacobian.numpy()[offsets[p] : offsets[p + 1]], 0.0)
        angular.kinematics(*_ordered(config.steps(q, roots, rigid)))
        self.assertEqual(int(angular.flags.numpy()[0]), 0)
        self.assertTrue(np.isfinite(angular.rotation.numpy()).all())

    def _check_relative_rotation(self, device):
        """T3: against a quaternion reference; antisymmetric bit for bit; zero for a common rotation; finite and
        accurate near zero in FP32 and near the domain edge."""
        rng = np.random.default_rng(3)
        pairs = []
        for _ in range(64):
            pairs.append(
                [
                    _quat_matrix(_quat_exp(rng.uniform(-1.5, 1.5) * u / np.linalg.norm(u)))
                    for u in rng.standard_normal((2, 3))
                ]
            )
        axis = np.array([0.0, 0.6, 0.8])
        common = _quat_matrix(_quat_exp(1.2 * axis))
        pairs.append([common, common])
        pairs.append([_quat_matrix(_quat_exp(1.5 * axis)), _quat_matrix(_quat_exp(-1.5 * axis))])
        pairs.append([_quat_matrix(_quat_exp(1e-7 * axis)), np.eye(3)])
        ea = np.asarray([p[0] - np.eye(3) for p in pairs])
        eb = np.asarray([p[1] - np.eye(3) for p in pairs])
        reference = np.asarray([_log(p[1].T @ p[0]) for p in pairs])
        for dtype, tolerance in ((wp.float64, 1e-12), (wp.float32, 2e-6)):
            with self.subTest(device=device, dtype=dtype.__name__):
                phi, swapped = _evaluate_relative(ea, eb, dtype, device)
                np.testing.assert_array_equal(swapped, -phi)
                self.assertTrue(np.isfinite(phi).all())
                np.testing.assert_allclose(phi[:-3], reference[:-3], atol=tolerance * 4, rtol=tolerance)
                self.assertLessEqual(np.abs(phi[-3]).max(), tolerance)
                np.testing.assert_allclose(phi[-2], reference[-2], rtol=tolerance * 4)
                np.testing.assert_allclose(phi[-1], reference[-1], rtol=1e-4 if dtype == wp.float32 else 1e-9)

    def _check_relative_rotation_edges(self, device):
        """A nonfinite entry on either side, on or off the diagonal, gives a nonfinite rotation; a zero step and an
        exact half turn give zero."""
        rng = np.random.default_rng(5)
        base = _quat_matrix(_quat_exp(np.array([0.3, -0.2, 0.5]))) - np.eye(3)
        ea, eb, expect_finite = [], [], []
        for side in (0, 1):
            for index in ((0, 0), (1, 2)):
                for value in (np.nan, np.inf, -np.inf):
                    bad = base.copy()
                    bad[index] = value
                    other = _quat_matrix(_quat_exp(0.4 * rng.standard_normal(3))) - np.eye(3)
                    ea.append(bad if side == 0 else other)
                    eb.append(other if side == 0 else bad)
                    expect_finite.append(False)
        ea.append(np.zeros((3, 3)))
        eb.append(np.zeros((3, 3)))
        ea.append(np.diag([0.0, -2.0, -2.0]))
        eb.append(np.zeros((3, 3)))
        expect_finite += [True, True]
        for dtype in (wp.float64, wp.float32):
            with self.subTest(device=device, dtype=dtype.__name__):
                phi, swapped = _evaluate_relative(np.asarray(ea), np.asarray(eb), dtype, device)
                finite = np.isfinite(phi).all(axis=1)
                np.testing.assert_array_equal(finite, expect_finite)
                np.testing.assert_array_equal(np.isfinite(swapped).all(axis=1), expect_finite)
                np.testing.assert_array_equal(phi[-2:], 0.0)

    def test_relative_rotation(self):
        self._check_relative_rotation("cpu")
        self._check_relative_rotation_edges("cpu")

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_relative_rotation_cuda(self):
        self._check_relative_rotation("cuda:0")
        self._check_relative_rotation_edges("cuda:0")


@wp.kernel
def _relative_kernel(ea: wp.array[Any], eb: wp.array[Any], out: wp.array[Any], swapped: wp.array[Any]):
    i = wp.tid()
    out[i] = relative_rotation(ea[i], eb[i])
    swapped[i] = relative_rotation(eb[i], ea[i])


def _ordered(steps):
    """(E, rigid steps, jw) from ``_Configuration.steps`` in the order ``kinematics`` takes them."""
    e, rigid, jw = steps
    return jw, e, rigid


def _evaluate_relative(ea, eb, dtype, device):
    matrix, vector = (wp.mat33d, wp.vec3d) if dtype == wp.float64 else (wp.mat33, wp.vec3)
    a = wp.array(ea, dtype=matrix, device=device)
    b = wp.array(eb, dtype=matrix, device=device)
    out, swapped = (wp.zeros(len(ea), dtype=vector, device=device) for _ in range(2))
    wp.launch(_relative_kernel, len(ea), [a, b, out, swapped], device=device)
    return out.numpy().astype(np.float64), swapped.numpy().astype(np.float64)


def _reference_samples(run, angular):
    """Independent per-sample weighted loads and world normals (sigma n), from the contact batch's step-start arrays
    and the documented rules, in the order of ``angular.sample_keys``."""
    batch, contact = run._contact._batch, run._contact
    start, samples = batch.start, batch.all_samples
    distance, gaps, area = start.distance.numpy(), samples.gaps.numpy(), samples.area.numpy()
    gradient, soft_normal = start.gradient.numpy(), start.soft_normal.numpy()
    orientation, uncertified = start.orientation.numpy(), start.uncertified.numpy()
    targets, shape_body = samples.targets.numpy(), run.model.shape_body.numpy()
    stiffness, smoothing = contact.parameters[0], contact.parameters[3]
    policy = contact._alignment_policy
    transforms, poses = contact.transforms.numpy(), batch._start_poses.numpy()
    rigid_rotation = batch._start_rigid_rotation.numpy()
    kinds, indices = batch.support.kinds.numpy(), batch.support.indices.numpy()

    def target_rotation(shape):
        body = int(shape_body[shape])
        q = np.array([0.0, 0.0, 0.0, 1.0])
        if body >= 0:
            q = rigid_rotation[indices[body]] if kinds[body] == 1 else poses[indices[body]][3:]
        return _quat_matrix(_quat_mul(np.asarray(q, float), transforms[shape][3:].astype(float)))

    keys, signs = angular.sample_keys.numpy(), angular.sample_signs.numpy()
    values, normals = np.zeros(len(keys)), np.zeros((len(keys), 3))
    for i, key in enumerate(keys):
        g = gradient[key].astype(float)
        length = np.linalg.norm(g)
        if uncertified[key] or length == 0:
            continue
        u = -(float(distance[key]) - float(gaps[key]))
        if u >= smoothing:
            penalty, slope = u, 1.0
        elif u > -smoothing:
            t = (u + smoothing) / (2 * smoothing)
            penalty, slope = smoothing * t**3 * (2 - t), t * t * (3 - 2 * t)
        else:
            penalty, slope = 0.0, 0.0
        weight = 1.0
        if policy == "mask" and soft_normal[key] @ g > 0:
            weight = 0.0
        elif policy in ("frozen", "projected"):
            weight = max(float(orientation[key]), 0.0) * length
        value = weight * stiffness * float(area[key]) * penalty * slope
        if value > 0:
            values[i] = value
            normals[i] = signs[i] * (target_rotation(int(targets[key])) @ (g / length))
    return values, normals


def _reference_loads(run, angular):
    """Pair loads and normals from the per-sample reference."""
    values, sample_normals = _reference_samples(run, angular)
    offsets = angular.sample_offsets.numpy()
    loads, normals = np.zeros(angular.count), np.zeros((angular.count, 3))
    for p in range(angular.count):
        group = slice(offsets[p], offsets[p + 1])
        loads[p] = values[group].sum()
        vector = (values[group, None] * sample_normals[group]).sum(axis=0)
        size = np.linalg.norm(vector)
        if loads[p] > 0 and size > 0:
            normals[p] = vector / size
    return loads, normals


def _step_and_load(run, angular):
    """Run one solver step with the pair load written right after the contact's own begin_step; return the loads
    and normals written then, and the contact's step start for the reference."""
    written = {}
    original = producers.ContactProducer.begin_step

    def begin_step(self, solver, state_in):
        original(self, solver, state_in)
        angular.begin_step()
        written["load"], written["normal"] = angular.load.numpy().copy(), angular.normal.numpy().copy()
        written["coherence"] = angular.coherence.numpy().copy()

    state, control = run.create_state(dt=0.002), run.create_control()
    with patch.object(producers.ContactProducer, "begin_step", begin_step):
        run.step(state, state, control, dt=0.002)
    return written


class TestAngularPairLoad(unittest.TestCase):
    """T4: the step-start pair load and normal."""

    def _check(self, device, precision, policy, stack):
        model, shapes = resting_scene(device, stack=stack)
        run = solver_for(model, precision=precision, alignment_policy=policy)
        angular = _AngularFriction(run._contact, run._friction)
        written = _step_and_load(run, angular)
        self.assertEqual(int(angular.start_flags.numpy()[0]), 0)
        loads, normals = _reference_loads(run, angular)
        tolerance = 1e-12 if precision == SolverMonolithic.Precision.FP64 else 2e-5
        np.testing.assert_allclose(written["load"], loads, rtol=tolerance)
        np.testing.assert_allclose(written["normal"], normals, atol=tolerance)
        # The ground also pairs with the upper box, which it does not touch: no load and no normal.
        touching = np.array([set(pair) != {shapes["ground"], shapes.get("high")} for pair in angular.pairs])
        self.assertTrue(np.all(written["load"][touching] > 0))
        np.testing.assert_array_equal(written["load"][~touching], 0.0)
        np.testing.assert_array_equal(written["normal"][~touching], 0.0)
        # Flat contacts: every sample normal is vertical, from b to a, so the coherence is one.
        heights = {shape: float(z) for shape, z in zip(range(model.shape_count), _shape_heights(model), strict=True)}
        expected = np.array([[0.0, 0.0, np.sign(heights[a] - heights[b])] for a, b in angular.pairs])
        np.testing.assert_allclose(written["normal"][touching], expected[touching], atol=tolerance)
        np.testing.assert_allclose(written["coherence"][touching], 1.0, atol=tolerance)
        # Later Newton refreshes of the step do not change the step start: recomputing gives the same bits.
        angular.begin_step()
        np.testing.assert_array_equal(angular.load.numpy(), written["load"])
        np.testing.assert_array_equal(angular.normal.numpy(), written["normal"])
        return run, angular, shapes

    def test_resting_pairs_by_policy(self):
        for policy in ("guard", "mask", "frozen", "projected"):
            for stack in (False, True):
                for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
                    with self.subTest(policy=policy, stack=stack, precision=precision.value):
                        _run, angular, shapes = self._check("cpu", precision, policy, stack)
                        if stack:
                            # The R-R pair has samples in both directions; both orientations agree.
                            p = next(
                                i
                                for i, pair in enumerate(angular.pairs)
                                if set(pair) == {shapes["low"], shapes["high"]}
                            )
                            self.assertEqual(angular.kinds[p], "R-R")
                            signs = angular.sample_signs.numpy()
                            self.assertTrue((signs > 0).any() and (signs < 0).any())

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_resting_pairs_cuda(self):
        for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
            with self.subTest(precision=precision.value):
                self._check("cuda:0", precision, "guard", True)

    def _check_vertical(self, run, angular, model, precision):
        """Loaded pairs: the reference load, a vertical normal from b to a and coherence one."""
        written = _step_and_load(run, angular)
        self.assertEqual(int(angular.start_flags.numpy()[0]), 0)
        loads, normals = _reference_loads(run, angular)
        tolerance = 1e-12 if precision == SolverMonolithic.Precision.FP64 else 2e-5
        np.testing.assert_allclose(written["load"], loads, rtol=tolerance)
        np.testing.assert_allclose(written["normal"], normals, atol=tolerance)
        heights = _shape_heights(model)
        touching = written["load"] > 0
        self.assertTrue(touching.any())
        expected = np.array([[0.0, 0.0, np.sign(heights[a] - heights[b])] for a, b in angular.pairs])
        # Model joint coordinates are FP32: a link at 90 degrees is turned by float32(pi / 2), off by 4e-8 rad.
        np.testing.assert_allclose(written["normal"][touching], expected[touching], atol=max(tolerance, 1e-7))
        np.testing.assert_allclose(written["coherence"][touching], 1.0, atol=tolerance)
        return written

    def test_rotated_frames(self):
        """The world normal uses the step-start target pose and shape transform: rotated static ground, rotated
        rigid bodies and a rotated link target all give the vertical normal."""
        for name, build in (("rotated", rotated_scene), ("link", link_target_scene)):
            for precision in (SolverMonolithic.Precision.FP64, SolverMonolithic.Precision.FP32):
                with self.subTest(scene=name, precision=precision.value):
                    model, shapes = build()
                    run = solver_for(model, precision=precision)
                    angular = _AngularFriction(run._contact, run._friction)
                    written = self._check_vertical(run, angular, model, precision)
                    # The local gradients are not the world normal: the frames are used, not assumed identity.
                    keys = angular.sample_keys.numpy()
                    gradients = run._contact._batch.start.gradient.numpy()[keys][
                        _reference_samples(run, angular)[0] > 0
                    ]
                    self.assertTrue(np.any(np.abs(gradients[:, 2]) < 0.5))
                    if name == "link":
                        self.assertEqual(angular.kinds, ("A-R",))
                        # Samples on the link as target and on the free cube as target.
                        signs = angular.sample_signs.numpy()
                        self.assertTrue((signs > 0).any() and (signs < 0).any())
                    del written, shapes

    @unittest.skipUnless(CUDA, "CUDA unavailable")
    def test_rotated_frames_cuda(self):
        for build in (rotated_scene, link_target_scene):
            with self.subTest(scene=build.__name__):
                model, _ = build("cuda:0")
                run = solver_for(model, precision=SolverMonolithic.Precision.FP32)
                self._check_vertical(run, _AngularFriction(run._contact, run._friction), model, run._precision)

    def test_two_patches_of_one_pair_merge(self):
        """Two disjoint contact patches of one shape pair add into one load with one normal (D5)."""
        model, shapes = two_patch_scene()
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        self.assertEqual(angular.pairs, ((shapes["pair"], shapes["ground"]),))
        written = self._check_vertical(run, angular, model, SolverMonolithic.Precision.FP64)
        values, _normals = _reference_samples(run, angular)
        points = run._contact._batch.all_samples.points.numpy()[angular.sample_keys.numpy()]
        left, right = values[points[:, 0] < 0].sum(), values[points[:, 0] > 0].sum()
        self.assertGreater(left, 0.0)
        self.assertGreater(right, 0.0)
        np.testing.assert_allclose(written["load"][0], left + right, rtol=1e-12)

    def test_failed_contact_start_zeroes_every_pair(self):
        """A failed contact step start leaves stale geometry: every pair is zero and the inherited failure is
        recorded apart from the angular term's own checks (the shape contact reports it)."""
        model, _ = resting_scene(stack=True)
        run = solver_for(model)
        angular = _AngularFriction(run._contact, run._friction)
        written = _step_and_load(run, angular)
        self.assertTrue((written["load"] > 0).any())
        flags = run._contact._batch.start_flags
        saved = flags.numpy().copy()
        flags.assign(np.array([2, 7, 1 << 2], dtype=np.int32))
        angular.begin_step()
        self.assertEqual(int(angular.contact_start_failed.numpy()[0]), 1)
        self.assertEqual(int(angular.start_flags.numpy()[0]), 0)
        np.testing.assert_array_equal(angular.load.numpy(), 0.0)
        np.testing.assert_array_equal(angular.normal.numpy(), 0.0)
        np.testing.assert_array_equal(angular.coherence.numpy(), 0.0)
        self.assertEqual(int(angular.cancelled.numpy()[0]), 0)
        flags.assign(saved)
        angular.begin_step()
        self.assertEqual(int(angular.contact_start_failed.numpy()[0]), 0)
        self.assertEqual(int(angular.start_flags.numpy()[0]), 0)
        np.testing.assert_array_equal(angular.load.numpy(), written["load"])

    def test_sample_weights_and_cancelling_normals(self):
        """Masked, uncertified and frozen-sentinel samples carry no load; frozen weights scale it by w |g|;
        loads of opposite normals cancel to a zero normal with the load kept."""
        for policy in ("guard", "mask", "frozen", "projected"):
            with self.subTest(policy=policy):
                model, _ = resting_scene(stack=False)
                run = solver_for(model, alignment_policy=policy)
                angular = _AngularFriction(run._contact, run._friction)
                _step_and_load(run, angular)
                batch = run._contact._batch
                start, samples = batch.start, batch.all_samples
                keys = angular.sample_keys.numpy()
                # Copies: on the CPU numpy() shares the device memory.
                distance, gradient = start.distance.numpy().copy(), start.gradient.numpy().copy()
                loaded = keys[np.argsort(distance[keys])[:6]]
                position = {int(k): i for i, k in enumerate(keys)}
                base = _reference_samples(run, angular)[0]
                altered = [position[int(k)] for k in loaded[:5]]
                # Every altered sample carries load before it is altered.
                self.assertTrue(np.all(base[altered] > 0))
                soft_normal, orientation = start.soft_normal.numpy().copy(), start.orientation.numpy().copy()
                uncertified = start.uncertified.numpy().copy()
                uncertified[loaded[0]] = 1
                soft_normal[loaded[1]] = gradient[loaded[1]]  # masked under "mask"
                orientation[loaded[2]] = -1.0  # the undefined-normal sentinel of the weighted policies
                orientation[loaded[3]] = 0.25
                gradient[loaded[4]] *= 2.0  # |g| enters the frozen weight
                for array, values in (
                    (start.uncertified, uncertified),
                    (start.soft_normal, soft_normal),
                    (start.orientation, orientation),
                    (start.gradient, gradient),
                ):
                    array.assign(values)
                angular.begin_step()
                loads, normals = _reference_loads(run, angular)
                np.testing.assert_allclose(angular.load.numpy(), loads, rtol=1e-12)
                np.testing.assert_allclose(angular.normal.numpy(), normals, atol=1e-12)
                # Each alteration's effect under this policy, from the unaltered per-sample loads.
                frozen, masked = policy in ("frozen", "projected"), policy == "mask"
                factors = [0.0, 0.0 if masked else 1.0, 0.0 if frozen else 1.0, 0.25 if frozen else 1.0]
                factors.append(2.0 if frozen else 1.0)
                expected = base.copy()
                expected[altered] *= factors
                np.testing.assert_allclose(angular.load.numpy()[0], expected.sum(), rtol=1e-12)
                # Two loaded samples of equal load and opposite normals, every other sample far away.
                first, second = loaded[5], keys[np.argsort(distance[keys])[6]]
                depth = distance[first]
                distance[:] = 1.0
                distance[first] = distance[second] = depth
                gradient[second] = -gradient[first]
                soft_normal[[first, second]] = -gradient[[first, second]]
                uncertified[:] = 0
                orientation[:] = 1.0
                area, gaps = samples.area.numpy().copy(), samples.gaps.numpy().copy()
                area[second], gaps[second] = area[first], gaps[first]
                for array, values in (
                    (start.distance, distance),
                    (start.gradient, gradient),
                    (start.soft_normal, soft_normal),
                    (start.uncertified, uncertified),
                    (start.orientation, orientation),
                    (samples.area, area),
                    (samples.gaps, gaps),
                ):
                    array.assign(values)
                angular.begin_step()
                self.assertGreater(float(angular.load.numpy()[0]), 0.0)
                np.testing.assert_array_equal(angular.normal.numpy()[0], 0.0)
                self.assertEqual(float(angular.coherence.numpy()[0]), 0.0)
                self.assertEqual(int(angular.cancelled.numpy()[0]), 1)


if __name__ == "__main__":
    unittest.main()
