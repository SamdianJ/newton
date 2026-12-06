# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Complete private q/x continuation and final contact-force publication fields."""

import numpy as np
import warp as wp

from ...sim import Model
from . import state_checks
from .articulation_state import ArticulationState
from .material_inputs import _cable_geometry, _rounding_tilt, _shell_geometry
from .world_fields import keep_first


class CoupledState(ArticulationState):
    """Extend PR2 ownership with authoritative native-precision particles and force generations."""

    # Kept by ``reset_worlds``: its scratch state, the copy of the selected worlds and their selection.
    _reset_scratch = _reset_plan = _reset_mask = None

    namespace = "_monolithic_coupled"
    version = 4

    def __init__(
        self,
        kinematics,
        actors,
        rigid=None,
        materials=None,
        *,
        cloth_contact=False,
        cable_contact=False,
        tet_contact=False,
        floating=None,
    ):
        self.actors = actors
        self.rigid = rigid
        self.floating = floating
        self.materials = materials
        self._cloth_neighbors = []
        if materials is not None:
            for obj in materials.cloth:
                faces = {tuple(sorted(face)): index for index, face in enumerate(obj["triangles"])}
                pairs = []
                for face, stencil in enumerate(obj["stencils"]):
                    for edge, opposite in enumerate(stencil[3:]):
                        if opposite >= 0:
                            other = faces[tuple(sorted((stencil[(edge + 1) % 3], stencil[(edge + 2) % 3], opposite)))]
                            if face < other:
                                pairs.append((face, other))
                # Derived topology is immutable and is not a new physics/checkpoint field.
                pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
                self._cloth_neighbors.append(np.frombuffer(pairs.tobytes(), dtype=np.int32).reshape(-1, 2))
        self._cloth_neighbors = tuple(self._cloth_neighbors)
        if materials is not None:
            self.version = 6
        if kinematics.tree_count > 1:
            self.version = 7
        self.layout_metadata = {
            "layout_version": np.array([2 if materials is not None else 1], dtype=np.int32),
            "layout_digest": np.frombuffer(bytes.fromhex(actors.identity), dtype=np.uint8),
            "actor_layout": np.frombuffer(actors.layout_payload(), dtype=np.uint8),
        }
        super().__init__(kinematics, actors.world_count)
        n, b, q = self.model.particle_count, self.model.body_count, self.model.joint_dof_count
        self.schema.update(
            bound_x=((n,), self.vector),
            bound_v=((n,), self.vector),
            contact_particle_force=((n,), self.vector),
            contact_body_force=((b,), wp.spatial_vectord if self.dtype == wp.float64 else wp.spatial_vector),
            contact_joint_force=((q,), self.dtype),
            force_generation=((self.worlds.count,), wp.int64),
            force_valid=((self.worlds.count,), wp.int32),
            precision=((1,), wp.int32),
        )
        self.classes.update(
            bound_x="particle",
            bound_v="particle",
            contact_particle_force="particle",
            contact_body_force="body",
            contact_joint_force="joint_dof",
            force_generation="world",
            force_valid="world",
            precision="batch",
        )
        self.cloth_contact = cloth_contact
        if cloth_contact:
            self.version = 8
            self.schema.update(
                cloth_contact_particle_force=((n,), self.vector),
                cloth_contact_summary=((6,), self.dtype),
            )
            self.classes.update(cloth_contact_particle_force="particle", cloth_contact_summary="batch")
        # Cable contact supersedes 6/7/8 as cloth contact supersedes 6/7: 9 alone, 10 with cloth contact.
        self.cable_contact = cable_contact
        if cable_contact:
            self.version = 10 if cloth_contact else 9
            self.schema.update(
                cable_contact_particle_force=((n,), self.vector),
                cable_contact_summary=((8,), self.dtype),
            )
            self.classes.update(cable_contact_particle_force="particle", cable_contact_summary="batch")
        edges = twists = 0
        if materials is not None:
            edges = materials.theta_count
            twists = sum(len(obj["ref_twist"]) for obj in materials.cable)
            for name, shape, dtype in (
                ("contact_cable_torque", (edges,), self.dtype),
                ("cable_theta", (edges,), self.dtype),
                ("cable_ref_director", (edges,), self.vector),
                ("cable_ref_twist", (twists,), self.dtype),
                ("cable_bound_theta", (edges,), self.dtype),
                ("cable_bound_ref_director", (edges,), self.vector),
                ("cable_bound_ref_twist", (twists,), self.dtype),
            ):
                self.schema[name] = (shape, dtype)
                self.classes[name] = "cable_twist" if name.endswith("ref_twist") else "cable_theta"
        for name, value in self.layout_metadata.items():
            self.schema[name] = (value.shape, wp.int32 if value.dtype == np.int32 else wp.uint8)
            self.classes[name] = "batch"
        count = 0 if rigid is None else rigid.count
        self.schema.update(
            rigid_com=((count,), self.vector),
            rigid_rotation=((count,), wp.quatd if self.dtype == wp.float64 else wp.quat),
            rigid_v_com=((count,), self.vector),
            rigid_omega=((count,), self.vector),
            rigid_vsym=((count, 6), self.dtype),
            rigid_bound_com=((count,), self.vector),
            rigid_bound_rotation=((count,), wp.quatd if self.dtype == wp.float64 else wp.quat),
        )
        self.classes.update(dict.fromkeys((name for name in self.schema if name.startswith("rigid_")), "rigid"))
        # Tet-tet contact adds 200 to every version (P9e plan K2): base + 100 floating + 200 tet contact decodes
        # uniquely. Several tets without tet contact keep the version (their layout metadata differs already).
        self.tet_contact = tet_contact
        if tet_contact:
            self.version += 200
            self.schema.update(
                tet_contact_particle_force=((n,), self.vector),
                tet_contact_summary=((5,), self.dtype),
            )
            self.classes.update(tet_contact_particle_force="particle", tet_contact_summary="batch")
        if floating is not None and floating.count:
            # Floating-base schemas are disjoint from every fixed-base version.
            self.version += 100
            quaternion = wp.quatd if self.dtype == wp.float64 else wp.quat
            self.schema.update(
                floating_com=((floating.count,), self.vector),
                floating_rotation=((floating.count,), quaternion),
                floating_bound_com=((floating.count,), self.vector),
                floating_bound_rotation=((floating.count,), quaternion),
            )
            self.classes.update(
                dict.fromkeys((name for name in self.schema if name.startswith("floating_")), "floating_root")
            )
        undeclared = sorted(set(self.schema) - set(self.classes))
        if undeclared:
            raise ValueError(f"State fields without an element class: {undeclared}")
        # The classes of this state's own fields, added to the partition of the articulation state.
        several = self.worlds.count > 1
        own = {}
        if several:
            # A rigid actor lies in the world of its body, a floating root in that of its tree's links.
            bodies = self.worlds.world("body").numpy()
            links = self.worlds.world("link").numpy()
            own["rigid"] = bodies[np.asarray(rigid.body_indices, dtype=np.int64)] if count else np.zeros(0, np.int32)
            if floating is not None and floating.count:
                own["floating_root"] = links[floating.bodies.numpy()]
        for element_class, size in (
            ("rigid", count),
            ("floating_root", 0 if floating is None else floating.count),
            ("cable_theta", edges),
            ("cable_twist", twists),
        ):
            self.worlds.declare(element_class, size, own.get(element_class) if several and size else None)
        # The checks of the native actors flag failures in the partition's worlds.
        if rigid is not None:
            rigid.bind_worlds(self.worlds)
        if floating is not None:
            floating.bind_worlds(self.worlds)
        for name, (shape, _) in self.schema.items():
            element_class = self.classes[name]
            if element_class != "batch" and shape[0] != self.worlds.sizes[element_class]:
                raise ValueError(
                    f"State field {name} has {shape[0]} elements, "
                    f"its class {element_class} has {self.worlds.sizes[element_class]}"
                )
        self._layout_expected = {
            name: wp.array(value, dtype=self.schema[name][1], device=self.device)
            for name, value in self.layout_metadata.items()
        }
        self._layout_status = wp.zeros((self.worlds.count, len(self.layout_metadata)), dtype=int, device=self.device)
        self.fixed = self.model.particle_inv_mass.numpy() == 0
        if materials is not None:
            for obj in (*materials.cloth, *materials.cable):
                self.fixed[obj["particle_ids"]] = obj["fixed"]
        # Cable Dirichlet coordinates may move through step controls. Their
        # committed values are authenticated by bound_x/bound_v, not Model rest.
        if materials is not None:
            for obj in materials.cable:
                self.fixed[obj["particle_ids"]] = False
        self.fixed_positions = self.model.particle_q.numpy().astype(kinematics.numpy_dtype)[self.fixed].copy()
        self._fixed_ids = wp.array(np.flatnonzero(self.fixed), dtype=int, device=self.device)
        self._fixed_positions = wp.array(self.fixed_positions, dtype=self.vector, device=self.device)
        self._particle_status = wp.zeros((self.worlds.count, 4), dtype=int, device=self.device)

    def create(self, *, dt, source=None):
        if source is not None:
            for name, value in vars(source).items():
                if isinstance(value, Model.AttributeNamespace) and name != self.namespace:
                    raise ValueError("Explicit coupled initialization cannot import legacy history")
        return super().create(dt=dt, source=source)

    def _initialize_history(self, state, source):
        if self.materials is None:
            return
        history = getattr(state, self.namespace)
        if source is not self.model:
            previous = getattr(source, self.namespace, None)
            if previous is None:
                if not self.materials.theta_count:
                    return
                raise ValueError("Explicit material initialization requires theta and compatible reference frames")
            identity = getattr(previous, "config_digest", None)
            if not isinstance(identity, wp.array) or not np.array_equal(
                identity.numpy(), np.frombuffer(self.kinematics.digest, dtype=np.uint8)
            ):
                raise ValueError("Explicit material initialization requires matching physics and layout")
            for name in self.schema:
                if name.startswith("cable_"):
                    array = getattr(previous, name, None)
                    shape, dtype = self.schema[name]
                    if not isinstance(array, wp.array) or (array.shape, array.dtype, array.device) != (
                        shape,
                        dtype,
                        self.device,
                    ):
                        raise ValueError(f"Invalid material initialization field: {name}")
                    wp.copy(getattr(history, name), array)
        else:
            for name, field in (("theta", "rest_theta"), ("ref_director", "rest_director"), ("ref_twist", "ref_twist")):
                values = [obj[field] for obj in self.materials.cable]
                if values:
                    getattr(history, "cable_" + name).assign(np.concatenate(values).astype(self.kinematics.numpy_dtype))

    def _copy_coordinates(self, state, source):
        # Model.state() leaves arrays of absent kinds as None; keep complete empty arrays.
        if not self.model.joint_count:
            state.joint_q = wp.zeros(0, dtype=self.dtype, device=self.device)
            state.joint_qd = wp.zeros(0, dtype=self.dtype, device=self.device)
        else:
            super()._copy_coordinates(state, source)
        if not self.model.body_count:
            for name, dtype in (
                ("body_q", wp.transform),
                ("body_qd", wp.spatial_vector),
                ("body_f", wp.spatial_vector),
            ):
                setattr(state, name, wp.zeros(0, dtype=dtype, device=self.device))
        if not self.model.particle_count:
            for name in ("particle_q", "particle_qd"):
                setattr(state, name, wp.zeros(0, dtype=self.vector, device=self.device))
            state.particle_f = wp.zeros(0, dtype=wp.vec3, device=self.device)
            return
        for name in ("particle_q", "particle_qd"):
            setattr(state, name, wp.array(getattr(source, name).numpy(), dtype=self.vector, device=self.device))
        if getattr(source, "particle_f", None) is not None:
            wp.copy(state.particle_f, source.particle_f)

    def _particle_schema(self):
        n = self.model.particle_count
        return {"particle_q": ((n,), self.vector), "particle_qd": ((n,), self.vector), "particle_f": ((n,), wp.vec3)}

    def _check_host(self, state, history, *, bound):
        # The material history is checked on the host, after the device checks.
        if self.materials is not None:
            self._validate_material_history(state, history, bound=bound)

    def _check(self, state, *, bound):
        for name in self._particle_schema():
            if getattr(state, name, None) is None:
                raise ValueError(f"Missing coupled state array: {name}")
        history, checks = super()._check(state, bound=bound)
        bits = self.precision_bits if "precision" in self.schema else 0
        precision = history.precision if bits else history.force_valid
        buffers = [
            state.particle_q,
            state.particle_qd,
            self._fixed_ids,
            self._fixed_positions,
            history.bound_x,
            history.bound_v,
            precision,
            history.force_valid,
            history.force_generation,
            self._particle_status,
            self.worlds.world("particle"),
        ]

        def validate_device():
            self._particle_status.zero_()
            wp.launch(
                state_checks.particle_check,
                max(self.worlds.count, self.model.particle_count),
                [*buffers[:7], bits, *buffers[7:9], bound, buffers[10], self._particle_status],
                device=self.device,
            )

        if self._graphs is None:
            validate_device()
        else:
            self._graphs.run("particle_state_validate", (bound, bits), buffers, validate_device)

        def report_particles(flags):
            result = flags.any(axis=0)
            for index, message in enumerate(
                (
                    "Fixed particles must retain their position and zero velocity",
                    "Incompatible state precision",
                    "Particle coordinates/rates changed; explicitly reset coupled history",
                    "Invalid coupled force generation",
                )
            ):
                if result[index]:
                    raise ValueError(message)

        report_particles.batch_messages = ("Incompatible state precision",)
        checks.append((self._particle_status, report_particles))
        if bound:
            if self.rigid is not None and self.rigid.count:
                self.rigid.check_state(state)
                checks.append((self.rigid.state_flags, self.rigid.report_state))
            if self.floating is not None and self.floating.count:
                self.floating.check_state(state)
                checks.append((self.floating.state_flags, self.floating.report_state))
            self._layout_status.zero_()
            for index, (name, expected) in enumerate(self._layout_expected.items()):
                if name in self.schema:
                    wp.launch(
                        state_checks.equal_in_batch,
                        expected.size,
                        [getattr(history, name), expected, self._layout_status, index],
                        device=self.device,
                    )
            names = tuple(self.layout_metadata)

            def report_layout(flags):
                for index, failed in enumerate(flags.any(axis=0)):
                    if failed:
                        raise ValueError(f"Incompatible actor layout: {names[index]}")

            # The layout is that of the whole batch: a mismatch is no single world's.
            report_layout.batch = True
            checks.append((self._layout_status, report_layout))
        return history, checks

    def _validate_material_history(self, state, history, *, bound):
        positions = state.particle_q.numpy()
        for obj, neighbors in zip(self.materials.cloth, self._cloth_neighbors, strict=True):
            areas = _shell_geometry(obj["triangles"], positions, neighbors)
            if np.any(areas / obj["areas"] <= 1e-8):
                raise ValueError("Cloth state has collapsed triangles")
        theta = history.cable_theta.numpy()
        directors, twists = history.cable_ref_director.numpy(), history.cable_ref_twist.numpy()
        cursor = 0
        tolerance = 2e-6 if self.dtype == wp.float32 else 1e-6
        # Frames follow the exact increment-form edges, not the rounded stored positions.
        roundoff = np.finfo(self.kinematics.numpy_dtype).eps / 2
        for obj in self.materials.cable:
            offset, count = int(obj["theta_offset"]), len(obj["rest_theta"])
            part = slice(offset, offset + count)
            tilt = _rounding_tilt(positions[obj["particle_ids"]], roundoff)
            lengths, _, _, principal = _cable_geometry(positions[obj["particle_ids"]], directors[part], tilt=tilt)
            if np.any(lengths / obj["rest_lengths"] <= 1e-8):
                raise ValueError("Cable state has collapsed edges")
            branch = twists[cursor : cursor + len(principal)]
            error = np.remainder(branch - principal + np.pi, 2 * np.pi) - np.pi
            # Each twist compares the frames of two edges.
            if np.any(abs(error) > tolerance + 2 * (tilt[:-1] + tilt[1:])):
                raise ValueError("Cable reference twist is inconsistent with its directors")
            if bool(obj["gauge"]) and theta[offset] != obj["rest_theta"][0].astype(self.kinematics.numpy_dtype):
                raise ValueError("Cable state changed its permanent theta gauge")
            cursor += len(principal)
        if bound:
            for name in ("theta", "ref_director", "ref_twist"):
                if not np.array_equal(
                    getattr(history, "cable_" + name).numpy(), getattr(history, "cable_bound_" + name).numpy()
                ):
                    raise ValueError("Cable coordinates/frames changed; explicitly reset coupled history")

    def reset(self, state, *, dt):
        # Native poses (rigid actors, floating roots) are initialized before validation, so reset
        # them in scratch: a failed reset leaves the state untouched.
        native = (self.rigid is not None and self.rigid.count) or (self.floating is not None and self.floating.count)
        if self.materials is not None or native:
            scratch = self._copy_unchecked(state)
            self._reset(scratch, dt=dt)
            if self.rigid is not None and self.rigid.count:
                self.rigid.initialize(scratch, dt)
            self.bind(scratch, dt=dt)
            self.validate(scratch)
            state.assign(scratch)
        else:
            self._reset(state, dt=dt)

    def reset_worlds(self, state, selected, *, dt):
        """Reset the selected worlds of ``state`` at their coordinates; no byte of any other world is written.

        The whole batch is reset in scratch and the selected worlds are taken
        from it. Returns ``{world: message}`` for the selected worlds whose
        values failed a check; if there is one, nothing is taken and ``state``
        is as it was. A world that is not selected may hold anything: its
        failure is not reported. What describes the whole batch is raised.

        A reset of every world makes any state of the right layout this
        solver's, as ``reset`` does. A reset of some worlds does not: the
        fields that describe the whole batch (schema version, configuration
        and layout identity) must already be this solver's, since the worlds
        left alone keep the history they have.
        """
        count = self.worlds.count
        if len(selected) != count:
            raise ValueError(f"A reset names {count} worlds")
        # The scratch state, the copy and the selection are kept: a reset allocates nothing after the first,
        # and the checks of the scratch state replay their graphs.
        scratch = self._reset_scratch
        if scratch is None:
            scratch = self._reset_scratch = self._copy_unchecked(state)
            self._reset_mask = wp.zeros(count, dtype=int, device=self.device)
        else:
            scratch.assign(state)
        failures = [None] * count
        self._reset(scratch, dt=dt, failures=failures)
        if self.rigid is not None and self.rigid.count:
            self.rigid.initialize(scratch, dt, failures)
        self.bind(scratch, dt=dt)
        keep_first(failures, self.validate(scratch, by_world=True))
        fields = self.copy_fields(scratch, state)
        if not all(selected):
            for name, mine, theirs, element_class in fields:
                if element_class == "batch" and not np.array_equal(mine.numpy(), theirs.numpy()):
                    raise ValueError(
                        f"A reset of some worlds needs a state of this solver: {name} is not this solver's. "
                        "Reset every world to adopt the state"
                    )
        refused = {world: failures[world] for world in range(count) if selected[world] and failures[world] is not None}
        if not refused:
            self._reset_mask.assign(np.asarray(selected, dtype=np.int32))
            if self._reset_plan is None or not self._reset_plan.matches(fields):
                self._reset_plan = self.worlds.plan(fields)
            self._reset_plan.run(self._reset_mask)
        return refused

    def _initialize_roots(self, state, failures=None):
        if self.floating is not None:
            self.floating.initialize(state, failures)

    def _reset(self, state, *, dt, failures=None):
        super().reset(state, dt=dt, failures=failures)
        history = getattr(state, self.namespace)
        if self.materials is not None:
            history.contact_cable_torque.zero_()
        if self.cloth_contact:
            history.cloth_contact_particle_force.zero_()
            history.cloth_contact_summary.zero_()
        if self.cable_contact:
            history.cable_contact_particle_force.zero_()
            history.cable_contact_summary.zero_()
        if self.tet_contact:
            history.tet_contact_particle_force.zero_()
            history.tet_contact_summary.zero_()
        for name in (
            "contact_particle_force",
            "contact_body_force",
            "contact_joint_force",
            "force_generation",
            "force_valid",
        ):
            getattr(history, name).zero_()

    @property
    def precision_bits(self):
        return 64 if self.dtype == wp.float64 else 32

    def load_checkpoint(self, state, path):
        """Accept only this schema version; older schemas are not migrated."""
        with np.load(path, allow_pickle=False) as checkpoint:
            if "history.schema_version" not in checkpoint.files:
                raise ValueError("Missing checkpoint schema version")
            version = checkpoint["history.schema_version"]
            if version.shape != (1,) or version.dtype != np.int32 or version[0] != self.version:
                raise ValueError("Unsupported checkpoint schema version")
        return super().load_checkpoint(state, path)

    def bind(self, state, *, dt):
        super().bind(state, dt=dt)
        history = getattr(state, self.namespace)
        for name, value in self.layout_metadata.items():
            getattr(history, name).assign(value)
        if "precision" in self.schema:
            history.precision.fill_(self.precision_bits)
        wp.copy(history.bound_x, state.particle_q)
        wp.copy(history.bound_v, state.particle_qd)
        for name in ("com", "rotation"):
            wp.copy(getattr(history, "rigid_bound_" + name), getattr(history, "rigid_" + name))
            if self.floating is not None and self.floating.count:
                wp.copy(getattr(history, "floating_bound_" + name), getattr(history, "floating_" + name))
        if self.materials is not None:
            for name in ("theta", "ref_director", "ref_twist"):
                wp.copy(getattr(history, "cable_bound_" + name), getattr(history, "cable_" + name))
