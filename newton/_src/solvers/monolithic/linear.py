# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Workspace ownership and dispatch for monolithic linear solves."""

from functools import partial

import numpy as np
import warp as wp
import warp.sparse as sparse
from warp.optim.linear import LinearOperator

from . import bsr, preconditioner
from .bsr import (
    ASSEMBLY_STRUCTS,
    MonolithicLinearAssembly,
    _clear_failed_aq,
    _create_triplets,
    _monolithic_scaled_matvec,
    _pack_assembly_counts,
    _pack_assembly_result,
    _validate_aq_finite,
    _validate_bsr_finite,
    _validate_triplets,
)
from .bsr_reduction import (
    _clear_failed_world_blocks,
    _fixed_bsr_publish_status,
    _FixedInternalBsrReduction,
    _FixedScalarBsrReduction,
    _ScalarBsrReduction,
)
from .cable_preconditioner import CablePreconditioner
from .cloth_preconditioner import ClothPreconditioner
from .linear_types import (
    MonolithicDenseLinearOracle,
    MonolithicLinearBuildResult,
    MonolithicLinearCapacities,
    MonolithicLinearGeneration,
    MonolithicLinearLayout,
    MonolithicLinearSolveResult,
    MonolithicLinearStatus,
    MonolithicPcgConfig,
    MonolithicPcgWarmStart,
)
from .pcg_common import group_data, row_worlds
from .pcg_production import solve_pcg_production
from .preconditioner import _monolithic_preconditioner_matvec


class MonolithicLinearWorkspace:
    """Own one current assembly with fixed producer slots and guarded appends.

    Fixed-slot producers write the current assembly's reserved prefix. Contact
    producers reserve slots with guarded helpers. Raw array writes require the
    caller to enforce the current generation; only helper writes are token-guarded.

    The solver sizes the global scalar triplet capacity as the fixed owner
    pattern plus the ``triplet_capacity`` of every contact pool that appends to
    it: spatial contact, then cloth, cable and tet contact. A pool reserves
    3 * max_support entries per support slot (three factors); a tet-tet contact
    has up to 30 support columns (``tet_contact.SUPPORT_WIDTH``) and fills all
    three factors (Gauss-Newton and two soft-minimum curvature directions), up to
    3 * 30 * 30 entries.
    """

    def __init__(
        self,
        layout: MonolithicLinearLayout,
        capacities: MonolithicLinearCapacities,
        particle_to_dynamic: wp.array[int],
        *,
        device: wp.DeviceLike,
        pcg_mode: str = "diagnostic",
        use_cuda_graph: bool = False,
        contact_support=None,
        cable_row_order=None,
        material_operator=None,
        cable_contact=False,
        dtype=wp.float32,
    ):
        if dtype not in ASSEMBLY_STRUCTS:
            raise ValueError("The linear workspace stores float32 or float64 values")
        if layout.world_count > 1 and (layout.material_ranges or material_operator is not None):
            # Their preconditioners, element operator and status act on one world.
            raise ValueError(
                f"A linear workspace of {layout.world_count} worlds does not support cloth or cable actors"
            )
        if any(k == "cable" for k, *_ in layout.material_ranges) and cable_row_order is None:
            raise ValueError("Material layouts require an explicit cable preconditioner ordering")
        if pcg_mode not in ("diagnostic", "production"):
            raise ValueError("pcg_mode must be diagnostic or production")
        if type(use_cuda_graph) is not bool or (
            use_cuda_graph and (pcg_mode != "production" or not wp.get_device(device).is_cuda)
        ):
            raise ValueError("use_cuda_graph requires CUDA production PCG and a bool")
        if contact_support is None and capacities.contact_factor_count * (layout.q_dof_count + 9) >= 2**31:
            raise ValueError("Contact scalar support exceeds int32 capacity")
        if capacities.global_scalar_triplet_count >= 2**30:
            raise ValueError("Scalar sort scratch exceeds int32 capacity")
        self.use_cuda_graph = use_cuda_graph
        self.dtype = dtype
        """Scalar type of every stored matrix, scaling, factor and PCG value."""
        self.matrix_type = wp.mat33d if dtype == wp.float64 else wp.mat33
        self._native = np.float64 if dtype == wp.float64 else np.float32
        structs = ASSEMBLY_STRUCTS[dtype]
        self._pcg_mode = pcg_mode
        self._pcg_active = False
        self._rhs_norms_cached = False
        self.layout = layout
        self._layout_identity = layout
        membership, aliases = group_data(layout)
        self.group_count = len(layout.world_groups)
        self.row_groups = wp.array(membership, dtype=int, device=device)
        worlds = row_worlds(layout)
        self.row_world = wp.array(worlds, dtype=int, device=device)
        # World of every dynamic particle, for the particle block triplets.
        self._particle_world = wp.array(worlds[layout.particle_rows()], dtype=int, device=device)
        # World of every row of the dense tree blocks: one tree's rows, or the packed entries of every tree.
        blocks = layout.articulation_ranges
        if len(blocks) <= 1:
            dense_world = np.full(layout.q_matrix_shape[0], worlds[blocks[0][1]] if blocks else 0, dtype=np.int32)
        else:
            dense_world = np.concatenate([np.full(count * count, worlds[start]) for _, start, count in blocks])
        self._dense_world = wp.array(dense_world.astype(np.int32), dtype=int, device=device)
        # Where each world holds its tet rows (tet_rows.py); one block for one world.
        self.x_step = wp.vec2i(*layout.tet_row_step())
        self.compat_groups = wp.array(aliases, dtype=int, device=device)
        self.group_floors = wp.ones(self.group_count, dtype=float, device=device)
        self.group_limits = wp.full(self.group_count, float("inf"), dtype=float, device=device)
        self.capacities = capacities
        self.device = wp.get_device(device)
        # Element tangents applied outside the assembled matrix (cable_operator).
        self._material_operator = material_operator
        self._cable_preconditioner = (
            CablePreconditioner(
                layout,
                cable_row_order,
                device=self.device,
                dtype=dtype,
                operator=material_operator,
                contact_template=cable_contact,
            )
            if any(k == "cable" for k, *_ in layout.material_ranges)
            else None
        )
        self._cloth_preconditioner = (
            ClothPreconditioner(layout, device=self.device, dtype=dtype)
            if any(k == "cloth" for k, *_ in layout.material_ranges)
            else None
        )
        if (
            particle_to_dynamic.device != self.device
            or particle_to_dynamic.dtype != wp.int32
            or particle_to_dynamic.ndim != 1
        ):
            raise ValueError("particle_to_dynamic must be an int array on the workspace device")
        mapping = particle_to_dynamic.numpy()
        if np.any(mapping < -1) or not np.array_equal(
            np.sort(mapping[mapping >= 0]), np.arange(layout.dynamic_particle_count)
        ):
            raise ValueError("particle_to_dynamic must map each dynamic particle exactly once")
        self.particle_to_dynamic = particle_to_dynamic
        q_rows = layout.articulation_indices()
        q_local = np.full(layout.scalar_dof_count, -1, dtype=np.int32)
        q_local[q_rows] = np.arange(layout.q_dof_count)
        self.q_rows = wp.array(q_rows, dtype=int, device=device)
        self.q_local = wp.array(q_local, dtype=int, device=device)
        self.aq_actor_dense = wp.zeros(layout.q_matrix_shape, dtype=dtype, device=device)
        self.q_blocks = wp.array(
            np.asarray(layout.q_blocks, dtype=np.int32).reshape(-1, 3), dtype=wp.vec3i, device=device
        )
        self.q_pair_rows = wp.array(
            [i for _, start, n in layout.articulation_ranges for i in range(start, start + n) for _ in range(n)],
            dtype=int,
            device=device,
        )
        self.q_pair_columns = wp.array(
            [j for _, start, n in layout.articulation_ranges for _ in range(n) for j in range(start, start + n)],
            dtype=int,
            device=device,
        )
        self.k_global_scalar_bsr = sparse.bsr_zeros(
            layout.scalar_dof_count, layout.scalar_dof_count, dtype, device=device
        )
        self.ax_internal_bsr3 = sparse.bsr_zeros(
            layout.dynamic_particle_count, layout.dynamic_particle_count, self.matrix_type, device=device
        )
        self._active_token = wp.zeros(1, dtype=int, device=device)
        self._segment_graphs = None
        self._token = 0
        self._generation = None
        self._sealed = True
        self._valid = False
        self._fixed_patterns = None
        self._fixed_bsr = None
        self._global = _create_triplets(
            structs.scalar,
            capacities.global_scalar_triplet_count,
            layout.scalar_dof_count,
            dtype,
            device,
            self._active_token,
            0,
            worlds=layout.world_count,
        )
        self._scalar_reduction = _ScalarBsrReduction(
            capacities.global_scalar_triplet_count, self.device, use_cuda_graph=use_cuda_graph, dtype=dtype
        )
        self._internal = _create_triplets(
            structs.mat33,
            capacities.internal_mat33_triplet_count,
            layout.dynamic_particle_count,
            self.matrix_type,
            device,
            self._active_token,
            0,
            worlds=layout.world_count,
        )
        factors = structs.factors()
        if contact_support is None:
            # Standalone component producers declare their own factor support.
            width = layout.q_dof_count + 9
            offsets = np.arange(capacities.contact_factor_count + 1, dtype=np.int64) * width
            columns = np.zeros(int(offsets[-1]), dtype=np.int32)
            local_indices = np.zeros_like(columns)
        else:
            offsets, columns, local_indices = contact_support
            slots = capacities.contact_factor_count
            if slots < len(offsets) - 1:
                columns, local_indices = columns[: offsets[slots]], local_indices[: offsets[slots]]
                offsets = offsets[: slots + 1]
            elif slots > len(offsets) - 1:
                offsets = np.r_[offsets, np.full(slots - len(offsets) + 1, offsets[-1])]
        if offsets[-1] >= 2**31:
            raise ValueError("Contact scalar support exceeds int32 capacity")
        factors.offsets = wp.array(offsets.astype(np.int32), dtype=int, device=device)
        factors.columns = wp.array(columns, dtype=int, device=device)
        factors.local_indices = wp.array(local_indices, dtype=int, device=device)
        factors.values = wp.zeros(len(columns), dtype=dtype, device=device)
        factors.weights = wp.zeros(capacities.contact_factor_count, dtype=dtype, device=device)
        factors.kind = wp.zeros(capacities.contact_factor_count, dtype=int, device=device)
        factors.candidate_tid = wp.full(capacities.contact_factor_count, -1, dtype=int, device=device)
        factors.count = wp.zeros(1, dtype=int, device=device)
        factors.status = wp.zeros(1, dtype=int, device=device)
        factors.capacity = capacities.contact_factor_count
        factors.scalar_dof_count = layout.scalar_dof_count
        factors.active_token = self._active_token
        factors.token = 0
        self._factors = factors
        self._assembly_counts = wp.zeros(6, dtype=int, device=device)
        # Stored entries of both matrices, then every world's status and every world's validation outcome.
        self._assembly_result = wp.zeros(2 + 2 * layout.world_count, dtype=int, device=device)
        #: Status of the last assembly, world by world.
        self.assembly_statuses = (MonolithicLinearStatus.SUCCESS,) * layout.world_count
        # Outcome of the triplet validation when the fixed builders run without waiting for it.
        self._validation = wp.zeros(layout.world_count, dtype=int, device=device)
        n = layout.scalar_dof_count
        for name in (
            "dynamic_diagonal",
            "diagonal",
            "scale",
            "_matrix_diagonal",
            "_scaled_x",
            "_k_scaled",
            "_preconditioned",
        ):
            setattr(self, name, wp.zeros(n, dtype=dtype, device=device))
        self.factor_setup_count = 0
        self.factor_failure_count = 0
        self.factor_last_status = None
        # One status word per world: scaling and factorization fail the world of the offending row or block.
        # The scaling keeps its own, so that a world it failed stays out of every later factorization and solve.
        self._scaling_status = wp.zeros(layout.world_count, dtype=int, device=device)
        self._status = wp.zeros(layout.world_count, dtype=int, device=device)
        self.world_statuses = (MonolithicLinearStatus.SUCCESS,) * layout.world_count
        self._scaling_codes = (0,) * layout.world_count
        # Worlds whose rows of the last solution may start the next solve of the same system.
        self._warm_worlds = (False,) * layout.world_count
        # Of "scaling" and "factor": those whose statuses were left on the device for the next solve to report.
        self._status_pending = set()
        #: Worlds the next solve is for, one flag each; a caller that iterates worlds separately writes
        #: it on the device. A world left out is neither read nor written by the solve.
        self.participation = wp.ones(layout.world_count, dtype=int, device=device)
        self.floor_count = wp.zeros(1, dtype=int, device=device)
        self._q_preconditioner = wp.zeros_like(self.aq_actor_dense)
        self._q_cholesky = wp.zeros_like(self.aq_actor_dense)
        self._x_preconditioner = wp.zeros(layout.dynamic_particle_count, dtype=self.matrix_type, device=device)
        self._x_cholesky = wp.zeros_like(self._x_preconditioner)
        rigid_rows = np.array([range(start, start + 6) for _, start in layout.rigid_ranges], dtype=np.int32).reshape(
            -1, 6
        )
        self.rigid_rows = wp.array(rigid_rows, dtype=int, device=device)
        self._rigid_preconditioner = wp.zeros((len(layout.rigid_ranges), 6, 6), dtype=dtype, device=device)
        self._rigid_cholesky = wp.zeros_like(self._rigid_preconditioner)
        self._scaling_valid = False
        self._factor_valid = False
        self._factor_binding = None
        self._lambda = 0.0
        self._warm_start_key = None
        self.operator = LinearOperator((n, n), dtype, self.device, partial(_monolithic_scaled_matvec, self))
        self.preconditioner = LinearOperator(
            (n, n), dtype, self.device, partial(_monolithic_preconditioner_matvec, self)
        )

    def _set_fixed_triplet_pattern(
        self,
        *,
        global_rows: np.ndarray,
        global_columns: np.ndarray,
        internal_rows: np.ndarray,
        internal_columns: np.ndarray,
    ) -> None:
        """Reserve immutable owner patterns once, before the first assembly."""
        if self._generation is not None or self._fixed_patterns is not None:
            raise ValueError("Fixed triplet patterns must be configured once before assembly")
        patterns = []
        for row_indices, column_indices, buffer in [
            (global_rows, global_columns, self._global),
            (internal_rows, internal_columns, self._internal),
        ]:
            rows, columns = np.asarray(row_indices), np.asarray(column_indices)
            if (
                rows.ndim != 1
                or columns.shape != rows.shape
                or not np.issubdtype(rows.dtype, np.integer)
                or not np.issubdtype(columns.dtype, np.integer)
                or rows.size > buffer.capacity
                or np.any(rows < 0)
                or np.any(rows >= buffer.row_count)
                or np.any(columns < 0)
                or np.any(columns >= buffer.column_count)
            ):
                raise ValueError("Fixed triplet pattern must contain in-range integer pairs within capacity")
            # Worlds are not coupled: a pattern entry lies in one world's block.
            worlds = (self.row_world if buffer is self._global else self._particle_world).numpy()
            coupled = np.flatnonzero(worlds[rows] != worlds[columns])
            if coupled.size:
                slot = int(coupled[0])
                kind = "global" if buffer is self._global else "internal"
                raise ValueError(
                    f"Fixed {kind} triplet pattern entry {slot} at ({int(rows[slot])}, {int(columns[slot])}) "
                    f"couples worlds {int(worlds[rows[slot]])} and {int(worlds[columns[slot]])}"
                )
            patterns.append((rows.astype(np.int32, copy=True), columns.astype(np.int32, copy=True)))
        self._fixed_patterns = tuple(
            tuple(wp.array(indices, dtype=int, device=self.device) for indices in pattern) for pattern in patterns
        )

    def _enable_fixed_bsr_storage(self):
        """Bind fixed CUDA builders once for a complete immutable owner pattern."""
        if self._generation is not None or self._fixed_bsr is not None or self._fixed_patterns is None:
            raise ValueError("Fixed BSR storage requires an unused workspace with owner patterns")
        rows, columns = self._fixed_patterns[1]
        if rows.size != self._internal.capacity:
            raise ValueError("Fixed BSR storage requires the complete internal owner capacity")
        # Release unused legacy scratch before allocating its fixed replacements.
        self._scalar_reduction = None
        scalar = _FixedScalarBsrReduction(
            self.layout.scalar_dof_count,
            self._global.capacity,
            self.device,
            use_cuda_graph=self.use_cuda_graph,
            dtype=self.dtype,
            world_segments=self.layout.world_segments,
        )
        internal = _FixedInternalBsrReduction(
            self.layout.dynamic_particle_count,
            rows.numpy(),
            columns.numpy(),
            self.device,
            use_cuda_graph=self.use_cuda_graph,
            dtype=self.dtype,
            row_world=self._particle_world.numpy() if self.layout.world_count > 1 else None,
            world_count=self.layout.world_count,
        )
        self._fixed_bsr = scalar, internal
        self.k_global_scalar_bsr, self.ax_internal_bsr3 = scalar.matrix, internal.matrix

    def begin_assembly(self, generation: MonolithicLinearGeneration) -> MonolithicLinearAssembly:
        if self.layout != self._layout_identity:
            raise ValueError("Actor layout changed; rebuild the linear workspace")
        if self._generation is not None and (generation.step_index, generation.assembly_sequence) <= (
            self._generation.step_index,
            self._generation.assembly_sequence,
        ):
            raise ValueError("Assembly sequence must increase within each step")
        self._token += 1
        self._active_token.fill_(self._token)
        self._generation = generation
        self._sealed = False
        self._valid = False
        self.factor_setup_count = 0
        self.factor_failure_count = 0
        self.factor_last_status = None
        self._scaling_valid = False
        self._factor_valid = False
        self._warm_start_key = None
        # Copy only struct descriptors: old views retain their captured token.
        structs = ASSEMBLY_STRUCTS[self.dtype]
        for name, struct_type, fields in [
            (
                "_global",
                structs.scalar,
                (
                    "rows",
                    "columns",
                    "values",
                    "count",
                    "status",
                    "capacity",
                    "row_count",
                    "column_count",
                    "active_token",
                ),
            ),
            (
                "_internal",
                structs.mat33,
                (
                    "rows",
                    "columns",
                    "values",
                    "count",
                    "status",
                    "capacity",
                    "row_count",
                    "column_count",
                    "active_token",
                ),
            ),
            (
                "_factors",
                structs.factors,
                (
                    "offsets",
                    "columns",
                    "local_indices",
                    "values",
                    "weights",
                    "kind",
                    "candidate_tid",
                    "count",
                    "status",
                    "capacity",
                    "scalar_dof_count",
                    "active_token",
                ),
            ),
        ]:
            previous = getattr(self, name)
            current = struct_type()
            for field in fields:
                setattr(current, field, getattr(previous, field))
            current.token = self._token
            setattr(self, name, current)
        if self._segment_graphs is None:
            self._initialize_assembly_device()
        else:
            buffers = [
                self.aq_actor_dense,
                self._factors.offsets,
                self._factors.columns,
                self._factors.local_indices,
                self._factors.values,
                self._factors.weights,
                self._factors.count,
                self._factors.status,
            ]
            for buffer in (self._global, self._internal):
                buffers.extend((buffer.rows, buffer.columns, buffer.values, buffer.count, buffer.status))
            if self._fixed_patterns is not None:
                buffers.extend(array for pattern in self._fixed_patterns for array in pattern)
            self._segment_graphs.run(
                "assembly_initialize", (self.layout.identity,), buffers, self._initialize_assembly_device
            )
        return MonolithicLinearAssembly(generation, self.aq_actor_dense, self._internal, self._factors, self._global)

    def _initialize_assembly_device(self):
        self.aq_actor_dense.zero_()
        for buffer in (self._global, self._internal, self._factors):
            buffer.count.zero_()
            buffer.status.zero_()
        for index, buffer in enumerate((self._global, self._internal)):
            if self._fixed_patterns is not None:
                rows, columns = self._fixed_patterns[index]
                count = rows.size
                if count:
                    # Appended entries overwrite their values; only reserved slots need clearing.
                    buffer.values[:count].zero_()
                    wp.copy(buffer.rows, rows, count=count)
                    wp.copy(buffer.columns, columns, count=count)
                buffer.count.fill_(count)
        self._factors.values.zero_()
        self._factors.weights.zero_()

    def finalize_assembly(self, *, generation: MonolithicLinearGeneration) -> MonolithicLinearBuildResult:
        if generation != self._generation or self._sealed:
            return MonolithicLinearBuildResult(MonolithicLinearStatus.STALE_GENERATION, generation, 0, 0, 0, 0, 0)
        self._sealed = True
        self._active_token.zero_()
        wp.launch(
            _pack_assembly_counts,
            1,
            [self._global, self._internal, self._factors, self._assembly_counts],
            device=self.device,
        )
        packet = self._assembly_counts.numpy()
        counts = [int(value) for value in packet[:3]]
        nnz = (0, 0)
        status = MonolithicLinearStatus.SUCCESS
        worlds = self.layout.world_count
        # Until the result below says otherwise, a failure is that of every world.
        world_codes = None
        for index, (buffer, overflow) in enumerate(
            [
                (self._global, MonolithicLinearStatus.GLOBAL_TRIPLET_OVERFLOW),
                (self._internal, MonolithicLinearStatus.INTERNAL_TRIPLET_OVERFLOW),
                (self._factors, MonolithicLinearStatus.CONTACT_FACTOR_OVERFLOW),
            ]
        ):
            code = int(packet[3 + index])
            if code:
                status = MonolithicLinearStatus(code)
                if worlds > 1 and buffer.status.shape[0] == worlds:
                    # Every world failed in this buffer, each with its own status (read on this failure path).
                    world_codes = [int(value) for value in buffer.status.numpy()]
                break
            minimum = self._fixed_patterns[index][0].size if self._fixed_patterns is not None and index < 2 else 0
            if counts[index] < minimum:
                status = MonolithicLinearStatus.INVALID_ARGUMENT
                break
            if counts[index] > buffer.capacity:
                status = overflow
                break
        # The fixed builders check every entry themselves and leave an empty matrix on failure, so
        # they run without waiting for the validation: its outcome is read with the result below.
        # The legacy builders sort whatever they are given and need it first.
        deferred = self._fixed_bsr is not None
        if status == MonolithicLinearStatus.SUCCESS:
            validation = self._validation if deferred else self._global.status
            self._validation.zero_()
            # Fixed-slot kernels write raw arrays, bypassing append-time validation.
            checked = tuple(
                zip((self._global, self._internal), counts[:2], (self.row_world, self._particle_world), strict=True)
            )
            for buffer, count, worlds_of in checked:
                if count:
                    wp.launch(
                        _validate_triplets,
                        count,
                        [buffer.rows, buffer.columns, buffer.values, buffer.row_count, worlds_of, validation],
                        device=self.device,
                    )
            if not deferred:
                # The assembly stops here when no world is left; a world that failed alone is carried on.
                codes = self._global.status.numpy()
                if codes.all():
                    status = MonolithicLinearStatus(int(codes[0]))
                    world_codes = [int(value) for value in codes]
        if status == MonolithicLinearStatus.SUCCESS:
            try:
                for (matrix, triplets), count in zip(
                    [(self.k_global_scalar_bsr, self._global), (self.ax_internal_bsr3, self._internal)],
                    counts[:2],
                    strict=True,
                ):
                    if self._fixed_bsr is not None:
                        reduction = self._fixed_bsr[0] if matrix is self.k_global_scalar_bsr else self._fixed_bsr[1]
                        if matrix is self.k_global_scalar_bsr:
                            reduction.build(triplets, layout_identity=self.layout.identity, active_count=count)
                        else:
                            reduction.build(triplets, layout_identity=self.layout.identity)
                        if matrix is self.ax_internal_bsr3:
                            wp.launch(
                                _fixed_bsr_publish_status,
                                worlds,
                                [triplets.status, self._global.status],
                                device=self.device,
                            )
                        continue
                    if matrix is self.k_global_scalar_bsr:
                        self._scalar_reduction.build(
                            matrix,
                            triplets,
                            count,
                            layout_identity=self.layout.identity,
                            graphs=self._segment_graphs,
                            row_world=self.row_world,
                        )
                        continue
                    arrays = (triplets.rows, triplets.columns, triplets.values)
                    # Warp sorts by array length; device count only masks the tail.
                    # Keep empty-capacity arrays intact: slicing them is unsupported.
                    if count < triplets.capacity:
                        arrays = tuple(array[:count] for array in arrays)
                    sparse.bsr_set_from_triplets(matrix, *arrays, count=triplets.count)
            except RuntimeError:
                status = MonolithicLinearStatus.BSR_BUILD_FAILURE
                if deferred:
                    # Entries that failed validation are reported as such, as when it was awaited.
                    failed = [int(code) for code in self._validation.numpy() if code]
                    status = MonolithicLinearStatus(failed[0] if failed else int(status))
        if status == MonolithicLinearStatus.SUCCESS:
            # Finite local terms can overflow during owner or duplicate reductions.
            blocks = (
                (self.k_global_scalar_bsr, self.row_world),
                (self.ax_internal_bsr3, self._particle_world),
            )
            for matrix, worlds_of in blocks:
                if matrix.nrow:
                    wp.launch(
                        _validate_bsr_finite,
                        matrix.nrow,
                        [matrix.offsets, matrix.values, worlds_of, self._global.status],
                        device=self.device,
                    )
            wp.launch(
                _validate_aq_finite,
                self.aq_actor_dense.shape,
                [self.aq_actor_dense, self._dense_world, self._global.status],
                device=self.device,
            )
            if worlds > 1:
                if not deferred:
                    # A world that failed in the particle blocks alone is a failed world.
                    wp.launch(
                        _fixed_bsr_publish_status,
                        worlds,
                        [self._internal.status, self._global.status],
                        device=self.device,
                    )
                # A world that failed keeps no block: the values of its rows are zeroed in the two matrices and
                # the dense blocks. The builders check what the validation checks, so their status names every
                # world the validation names.
                for matrix, worlds_of in blocks:
                    if matrix.nrow:
                        wp.launch(
                            _clear_failed_world_blocks,
                            matrix.nrow,
                            [matrix.offsets, matrix.values, worlds_of, self._global.status],
                            device=self.device,
                        )
                wp.launch(
                    _clear_failed_aq,
                    self.aq_actor_dense.shape,
                    [self.aq_actor_dense, self._dense_world, self._global.status],
                    device=self.device,
                )
            wp.launch(
                _pack_assembly_result,
                1,
                [
                    self._global.status,
                    self._validation,
                    self.k_global_scalar_bsr.offsets,
                    self.ax_internal_bsr3.offsets,
                    self._assembly_result,
                ],
                device=self.device,
            )
            result = self._assembly_result.numpy()
            # A failed validation is the status of its world, as when the builders waited for it.
            world_codes = [int(result[2 + worlds + world]) or int(result[2 + world]) for world in range(worlds)]
            status = MonolithicLinearStatus(next((code for code in world_codes if code), 0))
            if not all(world_codes):
                # The matrices serve the worlds that assembled.
                nnz = (int(result[0]), int(result[1]))
        if world_codes is None:
            world_codes = [int(status)] * worlds
        self.assembly_statuses = tuple(MonolithicLinearStatus(code) for code in world_codes)
        # The matrices serve the worlds that assembled; the returned status is that of the first that did not.
        self._valid = any(code == 0 for code in world_codes)
        return MonolithicLinearBuildResult(
            status,
            generation,
            *counts,
            *nnz,
        )

    def _current(self, generation) -> bool:
        return self.layout == self._layout_identity and generation == self._generation and self._sealed and self._valid

    def _solve_binding(self, y):
        """Bind warm starts to layout, precision and actual operator/factor storage."""
        matrix = self.k_global_scalar_bsr
        arrays = (
            matrix.offsets,
            matrix.columns,
            matrix.values,
            self.scale,
            self._q_cholesky,
            self.q_blocks,
            self._x_cholesky,
            self._rigid_cholesky,
            self.rigid_rows,
            self.row_groups,
        )
        if self._cable_preconditioner is not None:
            arrays += self._cable_preconditioner.buffers()
        if self._cloth_preconditioner is not None:
            arrays += self._cloth_preconditioner.buffers()
        if self._material_operator is not None:
            arrays += self._material_operator.buffers()
        return (
            self._generation,
            y.ptr,
            self.layout,
            tuple((a.ptr, a.shape, a.strides, str(a.dtype), str(a.device)) for a in arrays),
        )

    def _factor_is_current(self):
        return self._factor_valid and self._factor_binding == self._factor_storage_binding()

    def _factor_storage_binding(self):
        arrays = (
            self.scale,
            self._q_cholesky,
            self.q_blocks,
            self.q_pair_rows,
            self.q_pair_columns,
            self._x_cholesky,
            self._rigid_cholesky,
            self.rigid_rows,
        )
        if self._cable_preconditioner is not None:
            arrays += self._cable_preconditioner.buffers()
        if self._cloth_preconditioner is not None:
            arrays += self._cloth_preconditioner.buffers()
        return self._generation, self.layout, tuple((a.ptr, a.shape, a.strides, a.dtype, a.device) for a in arrays)

    def _vector_valid(self, vector) -> bool:
        return (
            isinstance(vector, wp.array)
            and vector.dtype == self.dtype
            and vector.device == self.device
            and vector.shape == (self.layout.scalar_dof_count,)
            and vector.is_contiguous
        )

    def _require_precision(self, *vectors) -> None:
        """Reject vectors stored in another precision before any kernel is specialized for them."""
        if any(vector.dtype != self.dtype for vector in vectors):
            raise ValueError(f"Linear operator vectors must be {self.dtype.__name__}")

    def _read_status(self, status) -> MonolithicLinearStatus:
        """Read every world's entry of ``status`` in one read; return that of the first world that did not succeed.

        The statuses of all worlds stay in :attr:`world_statuses`. A world whose
        scaling failed keeps that status through the factorizations that follow.
        """
        codes = [int(value) for value in status.numpy()]
        if status is self._scaling_status:
            self._scaling_codes = tuple(codes)
            self._status_pending.discard("scaling")
        else:
            if "scaling" in self._status_pending:
                # The scaling's outcome was left on the device: this factorization reads it with its own.
                self._scaling_codes = tuple(int(value) for value in self._scaling_status.numpy())
                self._status_pending.discard("scaling")
            self._status_pending.discard("factor")
            codes = [scaled or code for scaled, code in zip(self._scaling_codes, codes, strict=True)]
        self.world_statuses = tuple(MonolithicLinearStatus(code) for code in codes)
        return next(
            (status for status in self.world_statuses if status != MonolithicLinearStatus.SUCCESS),
            MonolithicLinearStatus.SUCCESS,
        )

    def _any_world(self) -> bool:
        """Whether the last status read left a world to go on with."""
        return any(status == MonolithicLinearStatus.SUCCESS for status in self.world_statuses)

    def _record_entry_statuses(self, results) -> None:
        """Take the scaling and factorization statuses a solve found from its result packet.

        A scaling or factorization made with ``read=False`` leaves its outcome
        on the device; the solve that follows reports it for every world, and
        the host records are completed here.
        """
        if not self._status_pending:
            return
        scaling = tuple(result.scaling_status for result in results)
        codes = [scaled or result.factor_status for scaled, result in zip(scaling, results, strict=True)]
        self._scaling_codes = scaling
        self.world_statuses = tuple(MonolithicLinearStatus(code) for code in codes)
        if "factor" in self._status_pending:
            status = next(
                (s for s in self.world_statuses if s != MonolithicLinearStatus.SUCCESS), self.world_statuses[0]
            )
            self.factor_last_status = status
            self.factor_failure_count += int(status != MonolithicLinearStatus.SUCCESS)
        self._status_pending = set()

    def build_scaling(
        self,
        dynamic_diagonal: wp.array,
        *,
        epsilon_d: float,
        generation: MonolithicLinearGeneration,
        read: bool = True,
    ) -> MonolithicLinearStatus:
        """Freeze D and S for the current assembly and return the status of the first world that failed.

        With ``read`` cleared the outcome stays on the device (``_scaling_status``,
        one entry per world) and SUCCESS is returned unless the call itself is
        invalid: a caller that concludes worlds on the device reads it there, and
        the next solve reports it with its result.
        """
        return bsr.build_scaling(self, dynamic_diagonal, epsilon_d=epsilon_d, generation=generation, read=read)

    def _build_scaling_device(self, dynamic_diagonal, epsilon_d):
        return bsr._build_scaling_device(self, dynamic_diagonal, epsilon_d)

    def build_mixed_scaling(
        self,
        dynamic_diagonal: wp.array,
        coordinate_scale: wp.array,
        coordinate_mask: wp.array[wp.int32],
        *,
        epsilon_d: float,
        generation: MonolithicLinearGeneration,
        read: bool = True,
    ) -> MonolithicLinearStatus:
        """Scale diagonal-policy rows from D and masked rows by fixed coordinate units; ``read`` as in
        :meth:`build_scaling`."""
        return bsr.build_mixed_scaling(
            self,
            dynamic_diagonal,
            coordinate_scale,
            coordinate_mask,
            epsilon_d=epsilon_d,
            generation=generation,
            read=read,
        )

    def build_coordinate_scaling(self, scale, *, generation):
        """Bind an explicit positive change of units for massless material angles."""
        if not self._current(generation):
            return MonolithicLinearStatus.STALE_GENERATION
        self._scaling_valid = False
        self._factor_valid = False
        self._warm_start_key = None
        failed = next((code for code in self.assembly_statuses if code != MonolithicLinearStatus.SUCCESS), None)
        if failed is not None:
            # This scaling does not look at the matrix: a world whose assembly failed would go on unnoticed.
            return failed
        values = np.asarray(scale, dtype=self._native)
        if values.shape != self.scale.shape or not np.isfinite(values).all() or np.any(values <= 0):
            return MonolithicLinearStatus.INVALID_ARGUMENT
        diagonal = 1.0 / values**2
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
            return MonolithicLinearStatus.INVALID_ARGUMENT
        self.scale.assign(values)
        self.diagonal.assign(diagonal)
        self.dynamic_diagonal.assign(diagonal)
        self._scaling_status.zero_()
        self._scaling_codes = (0,) * self.layout.world_count
        self._status_pending.discard("scaling")
        self._scaling_valid = True
        return MonolithicLinearStatus.SUCCESS

    def set_regularization(
        self, lambda_value: float, *, generation: MonolithicLinearGeneration
    ) -> MonolithicLinearStatus:
        if not self._current(generation) or not self._scaling_valid:
            return MonolithicLinearStatus.STALE_GENERATION
        if not np.isfinite(lambda_value) or lambda_value < 0 or lambda_value > np.finfo(self._native).max:
            return MonolithicLinearStatus.INVALID_ARGUMENT
        if lambda_value != self._lambda:
            self._factor_valid = False
        self._lambda = float(lambda_value)
        return MonolithicLinearStatus.SUCCESS

    def factor_actor_preconditioner(
        self, *, generation: MonolithicLinearGeneration, pivot_tolerance: float, read: bool = True
    ) -> MonolithicLinearStatus:
        """Factor every world's actor blocks and return the status of the first world that failed.

        With ``read`` cleared the outcome stays on the device and SUCCESS is
        returned unless the call itself is invalid; the solve that follows leaves
        out the worlds that failed and reports their status with its result.
        """
        return preconditioner.factor_actor_preconditioner(
            self, generation=generation, pivot_tolerance=pivot_tolerance, read=read
        )

    def _factor_actor_device(self, pivot_tolerance):
        return preconditioner._factor_actor_device(self, pivot_tolerance)

    @property
    def pcg_mode(self) -> str:
        """Return the immutable execution mode selected at construction."""
        return self._pcg_mode

    def solve_pcg(
        self,
        rhs_hat: wp.array,
        y: wp.array,
        *,
        generation: MonolithicLinearGeneration,
        warm_start: MonolithicPcgWarmStart,
        config: MonolithicPcgConfig,
        delta: wp.array | None = None,
        limits: tuple | None = None,
    ) -> MonolithicLinearSolveResult:
        """Solve Khat*y=rhs_hat using the current operator and actor preconditioner.

        SAME_GENERATION reuses only the last successful solution array for this
        unchanged K/D/S. Lambda may change, but requires refactorization first.
        Every solve recomputes its initial true residual, including warm starts.
        Both PCG modes run the same masked kernels; the diagnostic mode only
        records every checkpoint's true-residual group norms.
        ``limits`` supplies the absolute tolerance and the group residual limits
        as single-precision device arrays, replacing those of ``config``; a
        pair that does not fit the plan's limit storage raises ``ValueError``.
        """
        return solve_pcg_production(
            self,
            rhs_hat,
            y,
            generation=generation,
            warm_start=warm_start,
            config=config,
            delta=delta,
            use_graph=self.use_cuda_graph,
            observe=self.pcg_mode == "diagnostic",
            limits=limits,
        )

    def densify_for_test(self, *, generation: MonolithicLinearGeneration) -> MonolithicDenseLinearOracle:
        """Copy the finalized production BSR to a host dense debug oracle."""
        if generation != self._generation or not self._sealed or not self._valid:
            raise ValueError("Dense oracle requires the current valid sealed generation")
        matrix = self.k_global_scalar_bsr
        offsets, columns, values = matrix.offsets.numpy(), matrix.columns.numpy(), matrix.values.numpy()
        dense = np.zeros((matrix.nrow, matrix.ncol), dtype=np.float64)
        for row in range(matrix.nrow):
            start, end = offsets[row], offsets[row + 1]
            dense[row, columns[start:end]] = values[start:end]
        if self._material_operator is not None:
            dense += self._material_operator.dense()
        if not self._scaling_valid:
            return MonolithicDenseLinearOracle(dense)
        diagonal, scale = self.diagonal.numpy().astype(np.float64), self.scale.numpy().astype(np.float64)
        regularized = dense + self._lambda * np.diag(diagonal)
        # Match the production S*K*S + lambda*I operator, avoiding a second assembly.
        scaled = scale[:, None] * dense * scale[None, :] + self._lambda * np.eye(matrix.nrow)
        return MonolithicDenseLinearOracle(dense, self.dynamic_diagonal.numpy(), scale, regularized, scaled)
