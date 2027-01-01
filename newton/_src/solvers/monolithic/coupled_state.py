# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Complete private q/x continuation and final contact-force publication fields."""

import numpy as np
import warp as wp

from ...sim import Model
from . import state_checks
from .articulation_state import SYMMETRIC_ENTRIES, ArticulationState
from .material_inputs import _cable_geometry, _rounding_tilt


class CoupledState(ArticulationState):
    """Extend PR2 ownership with authoritative native-precision particles and force generations."""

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
        mimic=None,
        connections=None,
        prescribed=None,
        attachment=None,
    ):
        self.mimic = mimic
        self.attachment = attachment
        self.connections = connections
        self.actors = actors
        self.rigid = rigid
        self.floating = floating
        self.materials = materials
        self._material_host = {}
        faces_before, triangles, sheets, areas, neighbors = 0, [], [], [], []
        if materials is not None:
            for sheet, obj in enumerate(materials.cloth):
                faces = {tuple(sorted(face)): index for index, face in enumerate(obj["triangles"])}
                pairs = []
                for face, stencil in enumerate(obj["stencils"]):
                    for edge, opposite in enumerate(stencil[3:]):
                        if opposite >= 0:
                            other = faces[tuple(sorted((stencil[(edge + 1) % 3], stencil[(edge + 2) % 3], opposite)))]
                            if face < other:
                                pairs.append((face, other))
                triangles.append(obj["triangles"])
                sheets.append(np.full(len(faces), sheet))
                areas.append(obj["areas"])
                neighbors.append(np.asarray(pairs, dtype=np.int32).reshape(-1, 2) + faces_before)
                faces_before += len(faces)
        if materials is not None:
            self.version = 6
        if kinematics.tree_count > 1:
            self.version = 7
        self.layout_metadata = {
            "layout_version": np.array([2 if materials is not None else 1], dtype=np.int32),
            "layout_digest": np.frombuffer(bytes.fromhex(actors.identity), dtype=np.uint8),
            "actor_layout": np.frombuffer(actors.layout_payload(), dtype=np.uint8),
        }
        super().__init__(kinematics)
        n, b, q = self.model.particle_count, self.model.body_count, self.model.joint_dof_count
        self.schema.update(
            bound_x=((n,), self.vector),
            bound_v=((n,), self.vector),
            contact_particle_force=((n,), self.vector),
            contact_body_force=((b,), wp.spatial_vectord if self.dtype == wp.float64 else wp.spatial_vector),
            contact_joint_force=((q,), self.dtype),
            force_generation=((1,), wp.int64),
            force_valid=((1,), wp.int32),
            precision=((1,), wp.int32),
        )
        if connections is not None:
            self.schema["connection_force"] = ((len(connections.rows),), self.vector)
            if connections.scalar is not None:
                self.schema["scalar_force"] = ((len(connections.scalar.rows),), self.dtype)
            if connections.distance is not None:
                self.schema["distance_normal"] = ((len(connections.distance.rows),), self.vector)
            if connections.has_weld:
                self.schema["connection_torque"] = ((len(connections.rows),), self.vector)
        if mimic is not None:
            # No version change: the checkpoint field set (mimic_force present or not) and the configuration digest
            # (which carries the mimic relations) already reject a checkpoint from a different transmission.
            self.schema["mimic_force"] = ((mimic.rows.size,), self.dtype)
        if attachment is not None:
            # No version change either: the field and the bonded vertices in the configuration digest separate it.
            wrench = wp.spatial_vectord if self.dtype == wp.float64 else wp.spatial_vector
            self.schema["attachment_wrench"] = ((len(attachment.bonds.tets),), wrench)
        self.cloth_contact = cloth_contact
        if cloth_contact:
            self.version = 8
            self.schema.update(
                cloth_contact_particle_force=((n,), self.vector),
                cloth_contact_summary=((6,), self.dtype),
            )
        # Cable contact supersedes 6/7/8 as cloth contact supersedes 6/7: 9 alone, 10 with cloth contact.
        self.cable_contact = cable_contact
        if cable_contact:
            self.version = 10 if cloth_contact else 9
            self.schema.update(
                cable_contact_particle_force=((n,), self.vector),
                cable_contact_summary=((8,), self.dtype),
            )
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
        for name, value in self.layout_metadata.items():
            self.schema[name] = (value.shape, wp.int32 if value.dtype == np.int32 else wp.uint8)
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
        # Tet-tet contact adds 200 to every version (P9e plan K2): base + 100 floating + 200 tet contact decodes
        # uniquely. Several tets without tet contact keep the version (their layout metadata differs already).
        self.tet_contact = tet_contact
        if tet_contact:
            self.version += 200
            self.schema.update(
                tet_contact_particle_force=((n,), self.vector),
                tet_contact_summary=((5,), self.dtype),
            )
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
        self._layout_expected = {
            name: wp.array(value, dtype=self.schema[name][1], device=self.device)
            for name, value in self.layout_metadata.items()
        }
        self._layout_status = wp.zeros(len(self.layout_metadata), dtype=int, device=self.device)
        self.fixed = self.model.particle_inv_mass.numpy() == 0
        if materials is not None:
            for obj in (*materials.cloth, *materials.cable):
                self.fixed[obj["particle_ids"]] = obj["fixed"]
        # Cable Dirichlet coordinates may move through step controls. Their
        # committed values are authenticated by bound_x/bound_v, not Model rest.
        if materials is not None:
            for obj in materials.cable:
                self.fixed[obj["particle_ids"]] = False
        # Fixed tet and cloth vertices follow per-step targets (``control._monolithic_tet``,
        # ``control._monolithic_cloth``) in the same way once a step has moved them; an explicit initialization
        # (create_state, reset_state) still starts them at their Model positions at rest, so a Model velocity on a
        # fixed vertex is refused, not turned into an impulse on its neighbours.
        model_x = self.model.particle_q.numpy().astype(kinematics.numpy_dtype)
        reset_fixed = self.fixed.copy()
        if prescribed is not None:
            self.fixed[np.asarray(prescribed, dtype=bool)] = False
        self.fixed_positions = model_x[self.fixed].copy()
        self._fixed_ids = wp.array(np.flatnonzero(self.fixed), dtype=int, device=self.device)
        self._fixed_positions = wp.array(self.fixed_positions, dtype=self.vector, device=self.device)
        self._reset_fixed_ids = wp.array(np.flatnonzero(reset_fixed), dtype=int, device=self.device)
        self._reset_fixed_positions = wp.array(model_x[reset_fixed], dtype=self.vector, device=self.device)
        self._particle_status = wp.zeros(4, dtype=int, device=self.device)
        self._cloth_status = None
        if triangles:
            # Derived topology is immutable and is not a new physics/checkpoint field.
            self._cloth_triangles = wp.array(np.concatenate(triangles), dtype=int, device=self.device)
            self._cloth_sheets = wp.array(np.concatenate(sheets), dtype=int, device=self.device)
            self._cloth_areas = wp.array(np.concatenate(areas), dtype=wp.float64, device=self.device)
            self._cloth_pairs = wp.array(np.concatenate(neighbors), dtype=int, device=self.device)
            self._cloth_status = wp.zeros(
                len(triangles) * len(state_checks.CLOTH_ERRORS), dtype=int, device=self.device
            )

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

    def validate(self, state, *, bound=True, checks=None):
        checks = self._checks if checks is None else checks
        with checks.batch():
            return self._validate_coupled(state, bound, checks)

    def _validate_coupled(self, state, bound, checks):
        for name in self._particle_schema():
            if getattr(state, name, None) is None:
                raise ValueError(f"Missing coupled state array: {name}")
        history = super().validate(state, bound=bound, checks=checks)
        bits = self.precision_bits if "precision" in self.schema else 0
        precision = history.precision if bits else history.force_valid
        # Continuations authenticate moved fixed tet and cloth vertices by their history; initializations hold every
        # fixed particle at its Model position at rest.
        buffers = [
            state.particle_q,
            state.particle_qd,
            self._fixed_ids if bound else self._reset_fixed_ids,
            self._fixed_positions if bound else self._reset_fixed_positions,
            history.bound_x,
            history.bound_v,
            precision,
            history.force_valid,
            history.force_generation,
            self._particle_status,
        ]
        cloth = self._cloth_status
        if cloth is not None:
            buffers.append(cloth)

        def validate_device():
            self._particle_status.zero_()
            wp.launch(
                state_checks.particle_check,
                max(1, self.model.particle_count),
                [*buffers[:7], bits, *buffers[7:9], bound, self._particle_status],
                device=self.device,
            )
            if cloth is not None:
                cloth.zero_()
                wp.launch(
                    state_checks.cloth_check,
                    max(self._cloth_triangles.shape[0], self._cloth_pairs.shape[0]),
                    [
                        state.particle_q,
                        self._cloth_triangles,
                        self._cloth_sheets,
                        self._cloth_areas,
                        self._cloth_pairs,
                        cloth,
                    ],
                    device=self.device,
                )

        if self._graphs is None:
            validate_device()
        else:
            self._graphs.run("particle_state_validate", (bound, bits), buffers, validate_device)

        def particles(result):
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

        checks.add(self._particle_status, particles)
        if bound:
            if self.rigid is not None and self.rigid.count:
                # Its host checks read on their own; the checks before them report first.
                checks.run()
                self.rigid.validate(state)
            if self.floating is not None and self.floating.count:
                self.floating.validate(state, checks)
            self._layout_status.zero_()
            for index, (name, expected) in enumerate(self._layout_expected.items()):
                if name in self.schema:
                    wp.launch(
                        state_checks.equal,
                        expected.size,
                        [getattr(history, name), expected, self._layout_status, index],
                        device=self.device,
                    )

            def layout(result):
                for index, failed in enumerate(result):
                    if failed:
                        raise ValueError(f"Incompatible actor layout: {tuple(self.layout_metadata)[index]}")

            checks.add(self._layout_status, layout)
        if cloth is not None:

            def sheets(result):
                # The first sheet with an error reports its first one.
                failed = np.flatnonzero(result)
                if failed.size:
                    raise ValueError(state_checks.CLOTH_ERRORS[failed[0] % len(state_checks.CLOTH_ERRORS)])

            checks.add(cloth, sheets)
        if self.materials is not None and self.materials.cable:
            # Cable histories are judged on the host, after the checks above.
            checks.run()
            self._validate_cable_history(state, history, bound=bound)
        return history

    def _read_cable_history(self, state, history, bound):
        sources = {"positions": state.particle_q}
        for name in ("theta", "ref_director", "ref_twist"):
            sources[name] = getattr(history, "cable_" + name)
            if bound:
                sources["bound_" + name] = getattr(history, "cable_bound_" + name)
        if not self.device.is_cuda or not all(array.is_contiguous for array in sources.values()):
            return {name: array.numpy() for name, array in sources.items()}

        # Host geometry checks consume one snapshot. Submit all D2H transfers on the
        # same stream and wait once before exposing the reusable pinned views.
        for name, array in sources.items():
            if name not in self._material_host:
                self._material_host[name] = wp.empty(array.shape, dtype=array.dtype, device="cpu", pinned=True)
        destinations = tuple(self._material_host[name] for name in sources)

        def readback():
            for destination, source in zip(destinations, sources.values(), strict=True):
                wp.copy(destination, source)

        if self._graphs is None:
            readback()
        else:
            self._graphs.run(
                "material_history_read", (bound,), (*sources.values(), *destinations), readback, warmup=False
            )
        wp.synchronize_stream(wp.get_stream(self.device))
        return {name: self._material_host[name].numpy() for name in sources}

    def _validate_cable_history(self, state, history, *, bound):
        snapshot = self._read_cable_history(state, history, bound)
        positions = snapshot["positions"]
        theta = snapshot["theta"]
        directors, twists = snapshot["ref_director"], snapshot["ref_twist"]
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
                if not np.array_equal(snapshot[name], snapshot["bound_" + name]):
                    raise ValueError("Cable coordinates/frames changed; explicitly reset coupled history")

    def reset(self, state, *, dt):
        # Native poses (rigid actors, floating roots) are initialized before validation, so reset
        # them in scratch: a failed reset leaves the state untouched.
        native = (
            self.kinematics.relative_rotation_count
            or (self.rigid is not None and self.rigid.count)
            or (self.floating is not None and self.floating.count)
        )
        if (
            self.materials is not None
            or native
            or self.mimic is not None
            or self.connections is not None
            or self.attachment is not None
        ):
            scratch = self._copy_unchecked(state)
            self._reset(scratch, dt=dt)
            if self.rigid is not None and self.rigid.count:
                self.rigid.initialize(scratch, dt)
            if self.connections is not None:
                self.connections.reset(scratch)
            self.bind(scratch, dt=dt)
            self.validate(scratch)
            state.assign(scratch)
        else:
            self._reset(state, dt=dt)

    def _initialize_roots(self, state):
        if self.floating is not None:
            self.floating.initialize(state)

    def _reset(self, state, *, dt):
        if self.connections is not None:
            getattr(state, self.namespace).connection_force.zero_()
            if self.connections.scalar is not None:
                getattr(state, self.namespace).scalar_force.zero_()
            if self.connections.distance is not None:
                getattr(state, self.namespace).distance_normal.zero_()
            if self.connections.has_weld:
                getattr(state, self.namespace).connection_torque.zero_()
        if self.mimic is not None:
            self.mimic.check_state(state)
            self.mimic.expand(state)
            getattr(state, self.namespace).mimic_force.zero_()
        super().reset(state, dt=dt)
        history = getattr(state, self.namespace)
        if self.attachment is not None:
            self._settle_attachment(state, dt)
            history.attachment_wrench.zero_()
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

    def _link_motion(self, history):
        """Host link motion at the last evaluated pose: COM, rotation, and the rates the first step continues."""
        k = self.kinematics
        sym = history.link_vsym.numpy().astype(np.float64)
        matrix = np.empty((len(sym), 3, 3))
        for index, (i, j) in enumerate(SYMMETRIC_ENTRIES):
            matrix[:, i, j] = matrix[:, j, i] = sym[:, index]
        return (
            k.com.numpy().astype(np.float64),
            k.rotations.numpy().astype(np.float64),
            history.link_v_com.numpy().astype(np.float64),
            history.link_omega.numpy().astype(np.float64),
            matrix,
        )

    def _settle_attachment(self, state, dt):
        """Check the bonded vertices of an initialized state and write their links' exact motion."""
        k = self.kinematics
        rates, starts = np.abs(k.gather_qd(state).numpy().astype(np.float64)), k.body_dof_starts.numpy()
        offsets, counts = k.jac_offsets.numpy(), k.body_dof_counts.numpy()
        speeds = []
        for jacobian in (k.jt, k.jw):
            columns = np.linalg.norm(jacobian.numpy().reshape(-1, 3).astype(np.float64), axis=1)
            speeds.append(
                np.array(
                    [
                        columns[offset : offset + n] @ rates[start : start + n]
                        for offset, start, n in zip(offsets[: k.bodies], starts[: k.bodies], counts, strict=False)
                    ]
                )
            )
        position, velocity = state.particle_q.numpy(), state.particle_qd.numpy()
        self.attachment.settle_initial(
            self._link_motion(getattr(state, self.namespace)), speeds, position, velocity, float(dt)
        )
        state.particle_q.assign(position)
        state.particle_qd.assign(velocity)

    def place_attachment(self, state, dt):
        """Write the bonded tets of any state of this Model rigidly placed on their links' poses and rates."""
        k = self.kinematics
        dt = k.timestep(dt)
        scratch = self.model.state()
        self._copy_coordinates(scratch, state)
        k.check_unit_quaternions(scratch.joint_q.numpy(), tolerance=1.0e-5)
        history = Model.AttributeNamespace(self.namespace)
        for name, (shape, dtype) in self.schema.items():
            setattr(history, name, wp.zeros(shape, dtype=dtype, device=self.device))
        setattr(scratch, self.namespace, history)
        if self.mimic is not None:
            self.mimic.check_state(scratch)
            self.mimic.expand(scratch)
        self._initialize_roots(scratch)
        k.evaluate_state(scratch)
        self._initial_rates(history, k.gather_qd(scratch), dt)
        ids, x, v = self.attachment.placed(self._link_motion(history))
        if not np.isfinite(x).all() or not np.isfinite(v).all():
            raise ValueError("place_attached_tets requires finite joint coordinates and rates with dt * |omega| < 1")
        for name, values in (("particle_q", x), ("particle_qd", v)):
            array = getattr(state, name)
            current = array.numpy()
            current[ids] = values
            array.assign(current)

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
