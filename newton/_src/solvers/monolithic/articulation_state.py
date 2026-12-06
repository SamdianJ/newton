# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Private, explicitly owned native-precision articulation integration history."""

from typing import Any

import numpy as np
import warp as wp

from ...sim import JointType, Model
from . import state_checks, world_admission
from .articulation import _packed_column
from .numeric_parameters import scalar_value
from .world_fields import STANDARD, WorldPartition, keep_first, world_failures


@wp.func
def _skew(v: Any):
    return wp.matrix(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0, shape=(3, 3), dtype=type(v[0]))


@wp.func
def _store_symmetric(a: Any, values: wp.array2d[Any], i: int):
    values[i, 0] = a[0, 0]
    values[i, 1] = a[1, 1]
    values[i, 2] = a[2, 2]
    values[i, 3] = (a[0, 1] + a[1, 0]) * type(a[0, 0])(0.5)
    values[i, 4] = (a[0, 2] + a[2, 0]) * type(a[0, 0])(0.5)
    values[i, 5] = (a[1, 2] + a[2, 1]) * type(a[0, 0])(0.5)


@wp.func
def _load_symmetric(values: wp.array2d[Any], i: int):
    return wp.matrix(
        values[i, 0],
        values[i, 3],
        values[i, 4],
        values[i, 3],
        values[i, 1],
        values[i, 5],
        values[i, 4],
        values[i, 5],
        values[i, 2],
        shape=(3, 3),
        dtype=type(values[0, 0]),
    )


@wp.kernel
def _initial_link_rates(
    jt: wp.array2d[Any],
    jw: wp.array2d[Any],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    body_dof_counts: wp.array[int],
    qd: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
):
    b = wp.tid()
    linear, angular = type(v[0])(0.0), type(v[0])(0.0)
    for local in range(body_dof_counts[b]):
        i = body_dof_starts[b] + local
        linear += _packed_column(jt, jac_offsets[b] + local) * qd[i]
        angular += _packed_column(jw, jac_offsets[b] + local) * qd[i]
    v[b] = linear
    omega[b] = angular


@wp.kernel
def _check_link_rates(
    jw: wp.array2d[Any],
    jac_offsets: wp.array[int],
    body_dof_starts: wp.array[int],
    body_dof_counts: wp.array[int],
    qd: wp.array[Any],
    h: Any,
    link_world: wp.array[int],
    flags: wp.array[int],
):
    """Flag the world of a link whose initial angular velocity is nonfinite or has ``h * |omega| >= 1``.

    The angular velocity is summed as :func:`_initial_link_rates` sums it.
    """
    b = wp.tid()
    angular = type(jw[0, 0])()
    for local in range(body_dof_counts[b]):
        angular += _packed_column(jw, jac_offsets[b] + local) * qd[body_dof_starts[b] + local]
    # Written so that a NaN fails.
    if not (h * wp.length(angular) < type(h)(1.0)):
        wp.atomic_max(flags, link_world[b], 1)


@wp.kernel
def _check_revolute_rates(
    types: wp.array[int],
    dof_joint: wp.array[int],
    qd: wp.array[Any],
    h: Any,
    dof_world: wp.array[int],
    flags: wp.array[int],
):
    """Flag the world of a revolute coordinate whose initial rate has ``h * |qd| >= 1``."""
    i = wp.tid()
    if types[dof_joint[i]] == JointType.REVOLUTE and h * wp.abs(qd[i]) >= type(h)(1.0):
        wp.atomic_max(flags, dof_world[i], 1)


@wp.kernel
def _initial_joint_rates(
    types: wp.array[int],
    starts: wp.array[int],
    axes: wp.array[Any],
    qd: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
):
    j = wp.tid()
    v[j] = type(v[0])(0.0)
    omega[j] = type(v[0])(0.0)
    s = starts[j]
    if types[j] == JointType.REVOLUTE:
        omega[j] = axes[s] * qd[s]
    elif types[j] == JointType.PRISMATIC:
        v[j] = axes[s] * qd[s]
    elif types[j] == JointType.FREE:
        # Floating-root rates are gathered as world COM velocity and angular velocity.
        v[j] = type(v[0])(qd[s], qd[s + 1], qd[s + 2])
        omega[j] = type(v[0])(qd[s + 3], qd[s + 4], qd[s + 5])


@wp.kernel
def _initial_symmetric(omega: wp.array[Any], h: Any, sym: wp.array2d[Any]):
    i = wp.tid()
    cross = _skew(omega[i])
    value = h * (cross * cross) / (type(h)(1.0) + wp.sqrt(type(h)(1.0) - h * h * wp.dot(omega[i], omega[i])))
    _store_symmetric(value, sym, i)


@wp.func
def _store_rates(step: Any, e: Any, h: Any, i: int, v: wp.array[Any], omega: wp.array[Any], sym: wp.array2d[Any]):
    # R = (I + E) R_n, so (R - R_n) R^T = E (I + E)^T.
    v[i] = step / h
    a = e * wp.transpose(e + wp.identity(n=3, dtype=type(h))) / h
    omega[i] = type(step)(a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]) * type(h)(0.5)
    _store_symmetric(a, sym, i)


@wp.kernel
def _recover_step(
    step: wp.array[Any],
    rotation_step: wp.array[Any],
    h_arg: Any,
    v: wp.array[Any],
    omega: wp.array[Any],
    sym: wp.array2d[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    _store_rates(step[i], rotation_step[i], h, i, v, omega, sym)


@wp.kernel
def _predict(
    t: wp.array[Any],
    r: wp.array[Any],
    v: wp.array[Any],
    omega: wp.array[Any],
    sym: wp.array2d[Any],
    h_arg: Any,
    predicted_t: wp.array[Any],
    predicted_r: wp.array[Any],
    step_t: wp.array[Any],
    step_r: wp.array[Any],
):
    h = scalar_value(h_arg)
    i = wp.tid()
    # The predicted increments are kept exactly; R_p = (I + step_r) R_n.
    step_t[i] = h * v[i]
    step_r[i] = h * (_skew(omega[i]) + _load_symmetric(sym, i))
    predicted_t[i] = t[i] + step_t[i]
    predicted_r[i] = r[i] + step_r[i] * r[i]


class ArticulationState:
    """Allocate and validate the complete version-one private State schema."""

    namespace = "_monolithic_articulation"
    version = 1

    def __init__(self, kinematics, world_count=1):
        self.kinematics = kinematics
        world_count = int(world_count)
        self.dtype, self.vector = kinematics.dtype, kinematics.vector
        self.model, self.device = kinematics.model, kinematics.device
        j, b = kinematics.joints, kinematics.bodies
        self._validation_status = None
        self._flag_packet = state_checks.FlagPacket(self.device)
        self._validation_digest = wp.array(
            np.frombuffer(kinematics.digest, dtype=np.uint8), dtype=wp.uint8, device=self.device
        )
        self._graphs = None
        self._array_names = None
        self.schema = {
            "joint_v": ((j,), self.vector),
            "joint_omega": ((j,), self.vector),
            "joint_vsym": ((j, 6), self.dtype),
            "link_v_com": ((b,), self.vector),
            "link_omega": ((b,), self.vector),
            "link_vsym": ((b, 6), self.dtype),
            "bound_q": ((self.model.joint_coord_count,), self.dtype),
            "bound_qd": ((self.model.joint_dof_count,), self.dtype),
            "last_dt": ((world_count,), self.dtype),
            "schema_version": ((1,), wp.int32),
            "valid": ((world_count,), wp.int32),
            "config_digest": ((32,), wp.uint8),
        }
        # Element class of every schema field (see ``world_fields``); it gives the world of each element.
        self.classes = {
            "joint_v": "tree_joint",
            "joint_omega": "tree_joint",
            "joint_vsym": "tree_joint",
            "link_v_com": "link",
            "link_omega": "link",
            "link_vsym": "link",
            "bound_q": "joint_coord",
            "bound_qd": "joint_dof",
            "last_dt": "world",
            "schema_version": "batch",
            "valid": "world",
            "config_digest": "batch",
        }
        # The world of every element, by class. With one world every element is in world 0; with several
        # the Model lists the elements of each class world by world. A subclass declares the classes of
        # its own fields.
        self.worlds = WorldPartition(world_count, device=self.device)
        several = world_count > 1
        for element_class, size in (
            ("particle", self.model.particle_count),
            ("body", self.model.body_count),
            ("joint_coord", self.model.joint_coord_count),
            ("joint_dof", self.model.joint_dof_count),
        ):
            worlds = world_admission.element_worlds(self.model, element_class) if several else None
            self.worlds.declare(element_class, size, worlds)
        trees = kinematics.element_worlds(world_count)
        for element_class, size in (
            ("tree_joint", j),
            ("tree_dof", kinematics.count),
            ("link", b),
            ("tree", kinematics.tree_count),
        ):
            self.worlds.declare(element_class, size, trees[element_class] if several else None)
        self._bind_worlds()

    def _bind_worlds(self):
        """Give the checks the partition's worlds and one row of flags per world."""
        self.kinematics.bind_worlds(self.worlds)
        # One flag per world for the initial-rate check of ``reset``.
        self._rate_flags = wp.zeros(self.worlds.count, dtype=int, device=self.device)

    def create(self, *, dt, source=None):
        """Initialize from coordinates/rates, never silently inherit old history."""
        state = self.model.state()
        source = self.model if source is None else source
        self._copy_coordinates(state, source)
        if getattr(source, "body_f", None) is not None:
            wp.copy(state.body_f, source.body_f)
        history = Model.AttributeNamespace(self.namespace)
        for name, (shape, dtype) in self.schema.items():
            setattr(history, name, wp.zeros(shape, dtype=dtype, device=self.device))
        setattr(state, self.namespace, history)
        self._initialize_history(state, source)
        self.reset(state, dt=dt)
        return state

    def _initialize_history(self, state, source):
        """Initialize nonzero component history before the first reset."""

    def copy(self, source):
        """Allocate an exact continuation without applying initialization rules."""
        self.validate(source)
        return self._copy_unchecked(source)

    def _copy_unchecked(self, source):
        state = self.model.state()
        self._copy_coordinates(state, source)
        history = Model.AttributeNamespace(self.namespace)
        previous = getattr(source, self.namespace, None)
        for name in self.schema:
            value = getattr(previous, name, None)
            if not isinstance(value, wp.array):
                raise ValueError(f"Invalid articulation history schema: missing {name}")
            setattr(history, name, wp.clone(value))
        setattr(state, self.namespace, history)
        state.assign(source)
        return state

    def copy_fields(self, source, target):
        """Return ``(name, source array, target array, element class)`` for every array of two states."""
        if self._array_names is None:
            # The set of standard arrays is fixed by the Model; read it once.
            self._array_names = tuple(name for name, value in vars(source).items() if isinstance(value, wp.array))
        fields = [
            (name, getattr(source, name), getattr(target, name, None), STANDARD.get(name)) for name in self._array_names
        ]
        mine, theirs = getattr(source, self.namespace), getattr(target, self.namespace)
        fields.extend(
            (f"{self.namespace}.{name}", getattr(mine, name), getattr(theirs, name), self.classes.get(name))
            for name in self.schema
        )
        return fields

    def _copy_coordinates(self, state, source):
        for name in ("joint_q", "joint_qd"):
            setattr(state, name, wp.array(getattr(source, name).numpy(), dtype=self.dtype, device=self.device))

    def _particle_schema(self):
        return dict.fromkeys(("particle_q", "particle_qd", "particle_f"), ((0,), wp.vec3))

    def save_checkpoint(self, state, path):
        """Save standard arrays and the complete owned history without pickles."""
        history = self.validate(state)
        arrays = {name: value.numpy() for name, value in vars(state).items() if isinstance(value, wp.array)}
        arrays.update({"history." + name: getattr(history, name).numpy() for name in self.schema})
        np.savez(path, **arrays)

    def load_checkpoint(self, state, path):
        """Validate a complete checkpoint in scratch before replacing its target."""
        scratch = self.copy(state)
        arrays = {name: value for name, value in vars(scratch).items() if isinstance(value, wp.array)}
        arrays.update({"history." + name: getattr(getattr(scratch, self.namespace), name) for name in self.schema})
        with np.load(path, allow_pickle=False) as checkpoint:
            if set(checkpoint.files) != arrays.keys():
                raise ValueError("Checkpoint must contain complete articulation state and history")
            for name, array in arrays.items():
                value, expected = checkpoint[name], array.numpy()
                if value.shape != expected.shape or value.dtype != expected.dtype:
                    raise ValueError(f"Invalid checkpoint field: {name}")
                array.assign(value)
        self.validate(scratch)
        state.assign(scratch)

    def validate(self, state, *, bound=True, extra=(), by_world=False):
        """Reject incomplete, incompatible, nonfinite or externally edited states.

        The structure of the state is checked on the host. Its values are checked
        on the device, and one read brings the outcome of every check; the first
        failure, in the order the checks are made, is raised.

        ``extra`` holds ``(int32 array, handler)`` pairs: the arrays are read
        with the flags and, once every check has passed (with ``by_world``:
        once the checks of the batch have), each handler receives its array's
        values.

        With ``by_world`` the failed value checks are not raised: the message of
        each world's first failed check is returned, ``None`` for a world whose
        values pass. What describes the whole batch is still raised.
        """
        packet = self._flag_packet
        packet.begin()
        report = self.stage(state, packet, bound=bound)
        group = packet.stage([array for array, _ in extra])
        values = packet.read()
        if by_world:
            failures = report(values, by_world=True)
            for (_, handler), value in zip(extra, values[group], strict=True):
                handler(value)
            return failures
        history = report(values)
        for (_, handler), value in zip(extra, values[group], strict=True):
            handler(value)
        return history

    def stage(self, state, packet, *, bound=True):
        """Launch the checks of ``state`` and stage their flags in ``packet``.

        Returns the function that, given the values :meth:`FlagPacket.read`
        returned, raises the first failure and otherwise returns the history.
        The caller may stage other checks in the same packet before reading it.
        """
        history, checks = self._check(state, bound=bound)
        group = packet.stage([flags for flags, _ in checks])

        def report(values, by_world=False):
            if by_world:
                failures = self._report_worlds(checks, values[group])
                self._check_host(state, history, bound=bound)
                return failures
            for (_, raise_failure), value in zip(checks, values[group], strict=True):
                raise_failure(value)
            self._check_host(state, history, bound=bound)
            return history

        return report

    def _report_worlds(self, checks, values):
        """Return the message of each world's first failed check, in the order of the checks, or ``None``.

        Every flag array holds one row per world, and a report reads the rows it
        is given. A report marked ``batch`` describes the whole batch (the actor
        layout) and is raised.
        """
        for (_, raise_failure), value in zip(checks, values, strict=True):
            if getattr(raise_failure, "batch", False):
                raise_failure(value)
        failures = []
        for world in range(self.worlds.count):
            try:
                for (_, raise_failure), value in zip(checks, values, strict=True):
                    if not getattr(raise_failure, "batch", False):
                        raise_failure(value[world : world + 1])
            except ValueError as error:
                structural = {text for _, each in checks for text in getattr(each, "batch_messages", ())}
                if str(error) in structural:
                    raise
                failures.append(str(error))
            else:
                failures.append(None)
        return failures

    def _check_host(self, state, history, *, bound):
        """Checks made on the host after every device check has passed."""

    def _check(self, state, *, bound):
        """Check the structure on the host and launch the value checks.

        Returns the history and the ``(flags, report)`` pair of every value
        check in the order of their reports; ``report`` raises for flags read back.
        """
        k = self.kinematics
        history = getattr(state, self.namespace, None)
        if not isinstance(history, Model.AttributeNamespace):
            raise ValueError("Monolithic requires a complete articulation state")
        actual = {name for name, value in vars(history).items() if isinstance(value, wp.array)}
        if actual != self.schema.keys():
            raise ValueError("Invalid articulation history schema")
        fields = {name: (getattr(history, name), shape, dtype) for name, (shape, dtype) in self.schema.items()}
        for name in ("joint_q", "joint_qd"):
            count = self.model.joint_coord_count if name == "joint_q" else self.model.joint_dof_count
            fields[name] = (getattr(state, name, None), (count,), self.dtype)
        standard = {"joint_q", "joint_qd", "body_q", "body_qd", "body_f", "particle_q", "particle_qd", "particle_f"}
        for name, dtype in (("body_q", wp.transform), ("body_qd", wp.spatial_vector), ("body_f", wp.spatial_vector)):
            fields[name] = (getattr(state, name, None), (self.model.body_count,), dtype)
        for name, (shape, dtype) in self._particle_schema().items():
            value = getattr(state, name, None)
            if value is not None:
                fields[name] = (value, shape, dtype)
        for name, value in vars(state).items():
            if isinstance(value, wp.array) and name not in standard:
                raise ValueError(f"Unsupported articulation state array: {name}")
            if isinstance(value, Model.AttributeNamespace) and name != self.namespace:
                raise ValueError(f"Unsupported articulation state namespace: {name}")
        for name, (array, shape, dtype) in fields.items():
            if not isinstance(array, wp.array) or (array.shape, array.dtype, array.device) != (
                shape,
                dtype,
                self.device,
            ):
                raise ValueError(f"Invalid articulation state array: {name}")
        size = len(fields)
        worlds = self.worlds
        if self._validation_status is None or self._validation_status.shape != (worlds.count, size + 3):
            self._validation_status = wp.zeros((worlds.count, size + 3), dtype=int, device=self.device)
        status = self._validation_status
        # (slot, scalar values, values per element, world of every element); a field of the whole
        # batch has no world map.
        checks = []
        for index, (name, (array, _, _)) in enumerate(fields.items()):
            if getattr(array.dtype, "_wp_scalar_type_", array.dtype) not in (wp.float32, wp.float64):
                continue
            values = state_checks.scalar_view(array)
            element_class = self.classes.get(name) or STANDARD[name]
            if element_class == "batch" or not values.size:
                checks.append((index, values, 0, None))
            else:
                checks.append((index, values, values.size // worlds.sizes[element_class], worlds.world(element_class)))

        def validate_device():
            status.zero_()
            for index, values, width, world in checks:
                if not values.size:
                    continue
                if world is None:
                    wp.launch(state_checks.finite_in_batch, values.size, [values, status, index], device=self.device)
                else:
                    wp.launch(
                        state_checks.finite_in_world,
                        values.size,
                        [values, width, world, status, index],
                        device=self.device,
                    )
            if bound:
                wp.launch(
                    state_checks.history_check,
                    max(32, worlds.count, state.joint_q.size, state.joint_qd.size),
                    [
                        history.schema_version,
                        history.valid,
                        history.last_dt,
                        history.config_digest,
                        self._validation_digest,
                        self.version,
                        state.joint_q,
                        state.joint_qd,
                        history.bound_q,
                        history.bound_qd,
                        worlds.world("joint_coord"),
                        worlds.world("joint_dof"),
                        status,
                        size,
                    ],
                    device=self.device,
                )

        if self._graphs is None:
            validate_device()
        else:
            buffers = [
                status,
                self._validation_digest,
                *(item[0] for item in fields.values()),
                *(check[1] for check in checks),
                *worlds.buffers(),
            ]
            self._graphs.run("state_validate", (bound, self.version), buffers, validate_device)
        names = tuple(fields)

        def report(flags):
            # A failure in any world fails the state; the worlds stay apart in the flags.
            result = flags.any(axis=0)
            for index, name in enumerate(names):
                if result[index]:
                    raise ValueError(f"Nonfinite articulation state: {name}")
            for index, message in enumerate(
                (
                    "Invalid articulation state version/validity",
                    "Incompatible articulation state configuration",
                    "Coordinates/rates changed; explicitly reset articulation history",
                )
            ):
                if result[size + index]:
                    raise ValueError(message)

        # A state of another schema or configuration is no single world's failure.
        report.batch_messages = (
            "Invalid articulation state version/validity",
            "Incompatible articulation state configuration",
        )

        # The kinematics are evaluated and their inertia checked before the flags above are read: a
        # state that fails them is still reported by its first failed check.
        k.evaluate_state(state)
        k.check_inertia()
        return history, [(status, report), (k.inertia_flags, k.report_inertia)]

    def reset(self, state, *, dt, failures=None):
        """Explicitly initialize discrete velocities from physical q/qd and dt.

        With ``failures`` (one entry per world, ``None`` or a message), a world
        whose values fail a check is not raised: its first failure, in the
        order the checks are made, is kept there, and every world is reset. The
        caller takes only the worlds without a failure; it gives a state it may
        spoil. What describes the whole batch is still raised.
        """
        k = self.kinematics
        dt = k.timestep(dt)
        self._initialize_roots(state, failures)
        if failures is None:
            history = self.validate(state, bound=False)
        else:
            keep_first(failures, self.validate(state, bound=False, by_world=True))
            history = getattr(state, self.namespace)
        # Validate before modifying any published state, including on reset failure.
        local_qd = k.gather_qd(state)
        self.check_rates(local_qd, dt)
        flags = self._rate_flags.numpy()
        if failures is None:
            self.report_rates(flags)
        else:
            keep_first(failures, world_failures(self.report_rates, flags, self.worlds.count))
        wp.launch(
            _initial_link_rates,
            k.bodies,
            [
                k.jt,
                k.jw,
                k.jac_offsets,
                k.body_dof_starts,
                k.body_dof_counts,
                local_qd,
                history.link_v_com,
                history.link_omega,
            ],
            device=self.device,
        )
        wp.launch(
            _initial_joint_rates,
            k.joints,
            [k.types, k.starts, k.axes, local_qd, history.joint_v, history.joint_omega],
            device=self.device,
        )
        for prefix, count in (("joint", k.joints), ("link", k.bodies)):
            wp.launch(
                _initial_symmetric,
                count,
                [getattr(history, prefix + "_omega"), self.dtype(dt), getattr(history, prefix + "_vsym")],
                device=self.device,
            )
        k.evaluate_state(state, publish=True)
        self.bind(state, dt=dt)

    def check_rates(self, qd, dt):
        """Check ``dt * |omega| < 1`` for every link and revolute rate on the device; the outcome is in ``_rate_flags``."""
        k = self.kinematics
        self._rate_flags.zero_()
        h = self.dtype(dt)
        if k.bodies:
            wp.launch(
                _check_link_rates,
                k.bodies,
                [k.jw, k.jac_offsets, k.body_dof_starts, k.body_dof_counts, qd, h, k.link_world, self._rate_flags],
                device=self.device,
            )
        if k.count:
            wp.launch(
                _check_revolute_rates,
                k.count,
                [k.types, k.dof_joint, qd, h, k.dof_world, self._rate_flags],
                device=self.device,
            )

    @staticmethod
    def report_rates(flags):
        """Raise for the rate flags of :meth:`check_rates`, read back."""
        if flags.any():
            raise ValueError("Initial angular velocity requires dt * |omega| < 1")

    def rates_valid_host(self, qd, dt):
        """Host form of :meth:`check_rates`: the reference of the device check; reads the Jacobian."""
        k = self.kinematics
        jac, velocity = k.jw.numpy().reshape(-1, 3), qd.numpy()
        omega = np.zeros((k.bodies, 3), dtype=k.numpy_dtype)
        body, dof, offset = 0, 0, 0
        for bodies, _, count in k._tree_sizes:
            omega[body : body + bodies] = np.einsum(
                "bni,n->bi",
                jac[offset : offset + bodies * count].reshape(bodies, count, 3),
                velocity[dof : dof + count],
            )
            body, dof, offset = body + bodies, dof + count, offset + bodies * count
        return not (
            not np.isfinite(omega).all()
            or np.any(dt * np.linalg.norm(omega, axis=1) >= 1)
            or np.any(dt * abs(velocity[k.values["joint_type"][k.dof_joint.numpy()] == JointType.REVOLUTE]) >= 1)
        )

    def _initialize_roots(self, state, failures=None):
        """Initialize native floating-root poses from coordinates before validation reads them."""

    def bind(self, state, *, dt):
        """Bind metadata after complete initialization or physical-step recovery."""
        history = getattr(state, self.namespace)
        wp.copy(history.bound_q, state.joint_q)
        wp.copy(history.bound_qd, state.joint_qd)
        history.last_dt.fill_(dt)
        history.schema_version.fill_(self.version)
        history.valid.fill_(1)
        history.config_digest.assign(np.frombuffer(self.kinematics.digest, dtype=np.uint8))
