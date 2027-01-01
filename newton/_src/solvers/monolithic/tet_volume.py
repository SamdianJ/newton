# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Average the volume change of nearly incompressible tetrahedra over their vertices.

A linear tetrahedron has one volume change per element, more constraints than a
mesh has free vertices: near Poisson's ratio 1/2 the elements lock and the solid
is too stiff. With averaging the volumetric energy of the bulk modulus
``k = lambda + 2 mu / 3`` is evaluated once per vertex instead,

    E = sum_n V_n k / 2 dbar_n^2,   dbar_n = sum_e w_ne d_e,   w_ne = (V_e / 4) / V_n,

with ``d_e = det F_e - 1`` and ``V_n`` a quarter of the volume of the elements at
the vertex. The rest of the Smith energy, ``mu / 12 d_e^2 - mu d_e`` included,
stays with the element, and so does the check of its ``det F``. Elements of
different material constants never share an average.

The element kernels run unchanged on the constants ``mu, -2 mu / 3``
(:attr:`VolumeAverage.materials`), a material without bulk modulus. Leaving it
less, such as no quadratic volume term at all, would make every element
indefinite at rest, and the projection would then spoil the tangent where Newton
converges. The volumetric stress of an element is ``k`` times the mean of its four
averages; its geometric stiffness joins the element Hessian before the
projection. Under pressure the projection clamps more than without averaging,
because the element's dilation has no bulk stiffness of its own left to offset
that geometric stiffness: Newton then takes more iterations, to the same
solution. The remaining tangent

    K = sum_n k V_n b_n b_n^T,   b_n = d dbar_n / dx,

couples every pair of vertices around a vertex. Only its 3x3 diagonal blocks are
assembled, where scaling and preconditioners see them; :class:`VolumeOperator`
supplies the rest to the matrix-vector products.
"""

from typing import Any

import numpy as np
import warp as wp

from .residual import _row_gather_map
from .tet_material import (
    _abs_matrix,
    _cofactor_offset,
    _cofactor_operands,
    _compute_cofactor,
    _compute_cofactor_derivative,
    _compute_rest_volume,
    _elastic_state,
    _nodal_hessian,
    _project_element_psd,
    _shape_gradient,
    _volume_change,
)

# Keep the 12x12 Jacobi sweeps as loops (see ``tet_assembly``).
wp.set_module_options({"max_unroll": 4, "enable_backward": False})


@wp.func
def _edges(values: wp.array[Any], indices: wp.array2d[int], element: int):
    """Matrix of the element's three edge vectors of a vertex field."""
    origin = values[indices[element, 0]]
    return wp.matrix_from_cols(
        values[indices[element, 1]] - origin,
        values[indices[element, 2]] - origin,
        values[indices[element, 3]] - origin,
    )


@wp.kernel
def _element_volumes(
    xn: wp.array[Any],
    x: wp.array[Any],
    displacement: bool,
    indices: wp.array2d[int],
    poses: wp.array[wp.mat33],
    change: wp.array[Any],
    size: wp.array[Any],
):
    """Write ``det F - 1`` and the size of the terms it rounds with; ``x`` holds displacements or positions."""
    e = wp.tid()
    pose = wp.matrix(poses[e], shape=(3, 3), dtype=change.dtype)
    start = _edges(xn, indices, e)
    step = _edges(x, indices, e)
    if not displacement:
        step = step - start
    d, d_size = _volume_change(start * pose - wp.identity(n=3, dtype=change.dtype), step * pose)
    change[e] = d
    size[e] = wp.abs(d) + d_size


@wp.kernel
def _average_volumes(
    offsets: wp.array[int],
    slots: wp.array[int],
    weights: wp.array[Any],
    change: wp.array[Any],
    size: wp.array[Any],
    average: wp.array[Any],
    average_size: wp.array[Any],
):
    n = wp.tid()
    total = average.dtype(0.0)
    bound = average.dtype(0.0)
    for k in range(offsets[n], offsets[n + 1]):
        slot = slots[k]
        total += weights[slot] * change[slot // 4]
        bound += weights[slot] * size[slot // 4]
    average[n] = total
    average_size[n] = bound


@wp.func
def _element_means(nodes: wp.array2d[int], average: wp.array[Any], e: int):
    """Mean and mean square of the averages at the element's four vertices."""
    quarter = average.dtype(0.25)
    mean = average.dtype(0.0)
    square = average.dtype(0.0)
    for a in range(4):
        value = average[nodes[e, a]]
        mean += quarter * value
        square += quarter * value * value
    return mean, square


@wp.kernel
def _add_volume_terms(
    xn: wp.array[Any],
    dx: wp.array[Any],
    indices: wp.array2d[int],
    poses: wp.array[wp.mat33],
    mapping: wp.array[int],
    nodes: wp.array2d[int],
    modulus: wp.array[Any],
    average: wp.array[Any],
    average_size: wp.array[Any],
    terms: wp.array[Any],
    absolute_terms: wp.array[Any],
    parts: wp.array2d[Any],
    flags: wp.array[int],
):
    """Add the averaged volumetric energy, forces and their rounding sizes to the element terms."""
    e = wp.tid()
    pose = wp.matrix(poses[e], shape=(3, 3), dtype=modulus.dtype)
    identity = wp.identity(n=3, dtype=modulus.dtype)
    h = (_edges(xn, indices, e) * pose - identity) + _edges(dx, indices, e) * pose
    offset = _cofactor_offset(h)
    scale = _compute_rest_volume(pose) * modulus[e]
    mean, square = _element_means(nodes, average, e)
    size, _unused = _element_means(nodes, average_size, e)
    energy = modulus.dtype(0.5) * scale * square
    if not wp.isfinite(energy) or not wp.isfinite(wp.ddot(offset, offset)):
        wp.atomic_max(flags, 0, 2)
        return
    parts[1, e] = parts[1, e] + energy
    # The averages round with their operands, the cofactor with its own (see ``_stress_operands``).
    rounding = scale * (size * _abs_matrix(identity + offset) + wp.abs(mean) * (identity + _cofactor_operands(h)))
    for a in range(4):
        if mapping[indices[e, a]] < 0:
            continue
        g = _shape_gradient(pose, a)
        terms[4 * e + a] = terms[4 * e + a] + scale * mean * (g + offset * g)
        absolute_terms[4 * e + a] = absolute_terms[4 * e + a] + rounding * wp.abs(g)


@wp.kernel
def _prepare_elements(
    guard: Any,
    positions: wp.array[Any],
    indices: wp.array2d[int],
    poses: wp.array[wp.mat33],
    materials: wp.array2d[float],
    nodes: wp.array2d[int],
    modulus: wp.array[Any],
    average: wp.array[Any],
    energy: wp.array[Any],
    min_det: wp.array[Any],
    flags: wp.array[int],
    nodal: wp.array[Any],
    stresses: wp.array[Any],
    valid: wp.array[int],
    gradients: wp.array[Any],
):
    """Write each element's stress, nodal Hessian without the averages' rank-one part, and volume gradients."""
    e = wp.tid()
    ok, stress, raw = _elastic_state(e, 1, guard, positions, indices, poses, materials, energy, min_det, flags, True)
    valid[e] = int(ok)
    pose = wp.matrix(poses[e], shape=(3, 3), dtype=modulus.dtype)
    if not ok:
        for a in range(4):
            gradients[4 * e + a] = gradients.dtype()
        return
    f = _edges(positions, indices, e) * pose
    volume = _compute_rest_volume(pose)
    scale = volume * modulus[e]
    mean, square = _element_means(nodes, average, e)
    cofactor = _compute_cofactor(f)
    energy[e] = energy[e] + modulus.dtype(0.5) * scale * square
    stresses[e] = stress + scale * mean * cofactor
    nodal[e] = _nodal_hessian(raw + scale * mean * _compute_cofactor_derivative(f), pose)
    for a in range(4):
        gradients[4 * e + a] = modulus.dtype(0.25) * volume * (cofactor * _shape_gradient(pose, a))


# Specializing another kernel must not recompile the Jacobi sweep.
@wp.kernel(module="unique", module_options={"max_unroll": 4, "enable_backward": False})
def _project_elements(nodal: wp.array[Any], valid: wp.array[int], flags: wp.array[int], epsilon: Any):
    e = wp.tid()
    if valid[e] == 0:
        return
    projected, converged = _project_element_psd(nodal[e], epsilon)
    if not converged:
        wp.atomic_max(flags, 0, 5)
        valid[e] = 0
        return
    nodal[e] = projected


@wp.kernel
def _gather_gradients(
    offsets: wp.array[int],
    contributions: wp.array[int],
    rows: wp.array[int],
    root: wp.array[Any],
    gradients: wp.array[Any],
    values: wp.array[Any],
):
    """Write ``sqrt(k V_n) d dbar_n / dx_j`` of each pair (n, j) of vertices around a vertex."""
    k = wp.tid()
    total = values.dtype()
    for i in range(offsets[k], offsets[k + 1]):
        total += gradients[contributions[i]]
    values[k] = root[rows[k]] * total


@wp.kernel
def _add_diagonal_blocks(
    offsets: wp.array[int],
    slots: wp.array[int],
    values: wp.array[Any],
    blocks: wp.array[Any],
    scalars: wp.array[Any],
):
    j = wp.tid()
    block = blocks[j]
    for k in range(offsets[j], offsets[j + 1]):
        value = values[slots[k]]
        block += wp.outer(value, value)
    blocks[j] = block
    for row in range(3):
        for col in range(3):
            scalars[9 * j + 3 * row + col] = block[row, col]


@wp.func
def _scaled_entry(x: wp.array[Any], scale: wp.array[Any], row: int):
    return wp.vector(scale[row] * x[row], scale[row + 1] * x[row + 1], scale[row + 2] * x[row + 2])


@wp.func
def _absolute(v: Any):
    return type(v)(wp.abs(v[0]), wp.abs(v[1]), wp.abs(v[2]))


@wp.kernel
def _vertex_products(
    offsets: wp.array[int],
    columns: wp.array[int],
    values: wp.array[Any],
    first_row: int,
    absolute: bool,
    x: wp.array[Any],
    scale: wp.array[Any],
    active: wp.array[int],
    products: wp.array[Any],
):
    if active[0] == 0:
        return
    n = wp.tid()
    total = products.dtype(0.0)
    for k in range(offsets[n], offsets[n + 1]):
        entry = _scaled_entry(x, scale, first_row + 3 * columns[k])
        if absolute:
            total += wp.dot(_absolute(values[k]), _absolute(entry))
        else:
            total += wp.dot(values[k], entry)
    products[n] = total


@wp.kernel
def _add_transposed_products(
    offsets: wp.array[int],
    slots: wp.array[int],
    rows: wp.array[int],
    values: wp.array[Any],
    first_row: int,
    absolute: bool,
    x: wp.array[Any],
    scale: wp.array[Any],
    active: wp.array[int],
    products: wp.array[Any],
    out: wp.array[Any],
    error: wp.array[int],
    code: int,
):
    """Add ``sum_n c_nj (c_n . x - c_nj . x_j)``: the diagonal block of vertex j is in the assembled matrix."""
    if active[0] == 0:
        return
    j = wp.tid()
    row = first_row + 3 * j
    own = _scaled_entry(x, scale, row)
    if absolute:
        own = _absolute(own)
    total = values.dtype()
    for k in range(offsets[j], offsets[j + 1]):
        value = values[slots[k]]
        if absolute:
            value = _absolute(value)
        total += (products[rows[slots[k]]] - wp.dot(value, own)) * value
    for axis in range(3):
        result = out[row + axis] + scale[row + axis] * total[axis]
        out[row + axis] = result
        if not wp.isfinite(result):
            wp.atomic_max(error, 0, code)


class VolumeAverage:
    """Own the vertex averages of the volume change and add their energy and forces to the element terms."""

    def __init__(self, physics, mapping, *, dtype):
        """``physics`` is the ``TetPhysicsWorkspace``; ``mapping`` maps particles to dynamic rows (-1: fixed)."""
        if physics.material_model != "smith_log_stabilized":
            raise ValueError("tet_volume_average requires material_model='smith_log_stabilized'")
        native = np.float64 if dtype == wp.float64 else np.float32
        device = physics.indices.device
        self.device, self.dtype, self.physics, self.mapping = device, dtype, physics, mapping
        indices, materials = physics.indices.numpy(), physics.materials.numpy()
        self.element_count = len(indices)
        # The elements keep lambda = -2 mu / 3 as rounded to FP32; the averages take the exact rest.
        remainder = materials.copy()
        remainder[:, 1] = -(np.float32(2) * materials[:, 0] / np.float32(3))
        self.materials = wp.array(remainder, dtype=float, device=device)
        modulus = materials[:, 1].astype(native) - remainder[:, 1].astype(native)
        if np.any(modulus < 0):
            raise ValueError("tet_volume_average requires a nonnegative bulk modulus lambda + 2 mu / 3")
        # A vertex has one average per distinct pair of material constants among its elements.
        _, material = np.unique(materials[:, :2], axis=0, return_inverse=True)
        key = material.reshape(-1, 1).astype(np.int64) * physics.model.particle_count + indices
        self.keys, nodes = np.unique(key, return_inverse=True)
        self.nodes_host = nodes = nodes.reshape(-1, 4).astype(np.int32)
        self.node_count = len(self.keys)
        volume = 1 / (6 * np.linalg.det(physics.poses.numpy().astype(np.float64)))
        quarter = np.repeat(volume / 4, 4)
        self.volumes_host = np.bincount(nodes.ravel(), quarter, minlength=self.node_count)
        self.modulus_host = np.zeros(self.node_count)
        self.modulus_host[nodes.ravel()] = np.repeat(modulus.astype(np.float64), 4)
        self.nodes = wp.array(nodes, dtype=int, device=device)
        self.modulus = wp.array(modulus, dtype=dtype, device=device)
        self.weights = wp.array((quarter / self.volumes_host[nodes.ravel()]).astype(native), dtype=dtype, device=device)
        self.offsets, self.slots = _row_gather_map(nodes.ravel(), self.node_count, device)
        self.change = wp.zeros(self.element_count, dtype=dtype, device=device)
        self.size = wp.zeros_like(self.change)
        self.average = wp.zeros(self.node_count, dtype=dtype, device=device)
        self.average_size = wp.zeros_like(self.average)

    def update(self, xn, x, *, displacement):
        """Average the volume changes at the step displacements (``displacement``) or positions ``x``."""
        physics = self.physics
        wp.launch(
            _element_volumes,
            self.element_count,
            [xn, x, displacement, physics.indices, physics.poses, self.change, self.size],
            device=self.device,
        )
        wp.launch(
            _average_volumes,
            self.node_count,
            [self.offsets, self.slots, self.weights, self.change, self.size, self.average, self.average_size],
            device=self.device,
        )

    def add_terms(self, xn, displacement, terms, absolute_terms, parts, flags):
        """Add the averaged energy and forces to the element terms of ``TetObjective``."""
        self.update(xn, displacement, displacement=True)
        physics = self.physics
        wp.launch(
            _add_volume_terms,
            self.element_count,
            [
                xn,
                displacement,
                physics.indices,
                physics.poses,
                self.mapping,
                self.nodes,
                self.modulus,
                self.average,
                self.average_size,
                terms,
                absolute_terms,
                parts,
                flags,
            ],
            device=self.device,
        )


class VolumeOperator:
    """Own the tangent of the averages: diagonal blocks for the assembly, the rest as matrix-vector products.

    The interface is that of :class:`~.cable_operator.CableOperator`."""

    cables = ()

    def __init__(self, volume, *, first_row, size, mapping=None):
        """``first_row`` is the scalar row of the first dynamic particle, ``size`` the order of the global matrix.

        ``mapping`` maps particles to dynamic rows; by default it is that of ``volume``, which with bonded particles
        (``tet_attachment``) also counts these."""
        self.volume, self.first_row, self.size = volume, int(first_row), int(size)
        self.bond = None
        """Joint columns of the averages with bonded neighbors (``tet_attachment.BondedVolume``)."""
        self.device, self.dtype = volume.device, volume.dtype
        native = np.float64 if self.dtype == wp.float64 else np.float32
        vector = wp.vec3d if self.dtype == wp.float64 else wp.vec3
        mapping = volume.mapping.numpy() if mapping is None else mapping
        columns = mapping[volume.physics.indices.numpy()]
        self.dynamic_count = int(mapping.max(initial=-1)) + 1
        # Every pair (vertex a, vertex b) of an element contributes b's volume gradient to a's average.
        node = np.repeat(volume.nodes_host, 4, axis=1).ravel().astype(np.int64)
        column = np.tile(columns, (1, 4)).ravel()
        source = np.tile(np.arange(columns.size).reshape(-1, 4), (1, 4)).ravel()
        free = column >= 0
        key = node[free] * self.dynamic_count + column[free]
        entries, entry = np.unique(key, return_inverse=True)
        if len(entries) >= 2**31 or len(key) >= 2**31:
            raise ValueError("The averaged volume tangent exceeds int32 capacity")
        order = np.argsort(entry, kind="stable")
        self.rows_host = (entries // self.dynamic_count).astype(np.int32)
        self.columns_host = (entries % self.dynamic_count).astype(np.int32)
        self.entry_count = len(entries)
        self.rows = self.first_row + np.arange(3 * self.dynamic_count)

        def integers(values):
            return wp.array(np.asarray(values, dtype=np.int32), dtype=int, device=self.device)

        self._contribution_offsets = integers(np.r_[0, np.cumsum(np.bincount(entry, minlength=len(entries)))])
        self._contributions = integers(source[free][order])
        self._rows = integers(self.rows_host)
        self._columns = integers(self.columns_host)
        self._row_offsets = integers(np.r_[0, np.cumsum(np.bincount(self.rows_host, minlength=volume.node_count))])
        self._column_offsets, self._column_slots = _row_gather_map(self.columns_host, self.dynamic_count, self.device)
        root = np.sqrt(volume.modulus_host / volume.volumes_host)
        self._root = wp.array(root.astype(native), dtype=self.dtype, device=self.device)
        self.gradients = wp.zeros(4 * volume.element_count, dtype=vector, device=self.device)
        """Quarter volume times ``cof F grad N_a`` of each (element, vertex), written by the assembly."""
        self.values = wp.zeros(self.entry_count, dtype=vector, device=self.device)
        self.products = wp.zeros(volume.node_count, dtype=self.dtype, device=self.device)
        self.ones = wp.ones(self.size, dtype=self.dtype, device=self.device)
        self.always = wp.ones(1, dtype=int, device=self.device)
        self.error = wp.zeros(1, dtype=int, device=self.device)

    def bind(self, bond):
        """Add the joint columns ``bond`` to the products."""
        self.bond = bond
        self.rows = np.union1d(self.rows, bond.rows_host)

    def prepare(self, xn, x, guard, workspace, scatter):
        """Write the element stresses and Hessians of ``workspace`` (``TetAssemblyWorkspace``) at positions ``x``,
        form the tangent of the averages and add its diagonal blocks to the inertia slots of ``scatter``."""
        volume, physics = self.volume, self.volume.physics
        volume.update(xn, x, displacement=False)
        wp.launch(
            _prepare_elements,
            volume.element_count,
            [
                guard,
                x,
                physics.indices,
                physics.poses,
                volume.materials,
                volume.nodes,
                volume.modulus,
                volume.average,
                workspace.tet_energy,
                workspace.min_det_f,
                workspace.failure_flags,
                workspace.smith_nodal,
                workspace.smith_stress,
                workspace.smith_valid,
                self.gradients,
            ],
            device=self.device,
        )
        wp.launch(
            _gather_gradients,
            self.entry_count,
            [
                self._contribution_offsets,
                self._contributions,
                self._rows,
                self._root,
                self.gradients,
                self.values,
            ],
            device=self.device,
        )
        wp.launch(
            _add_diagonal_blocks,
            self.dynamic_count,
            [self._column_offsets, self._column_slots, self.values, scatter.ax_values, scatter.global_values],
            device=self.device,
        )

    def buffers(self):
        """Return every owned array for plan and graph binding."""
        return (
            self.ones,
            self.always,
            self.error,
            self._row_offsets,
            self._columns,
            self._rows,
            self._column_offsets,
            self._column_slots,
            self.values,
            self.products,
            *(() if self.bond is None else self.bond.buffers()),
        )

    def signature(self):
        return tuple((a.ptr, a.shape, a.strides, a.dtype, a.device) for a in self.buffers())

    def _add(self, x, scale, out, absolute, active, error, code):
        wp.launch(
            _vertex_products,
            self.volume.node_count,
            [
                self._row_offsets,
                self._columns,
                self.values,
                self.first_row,
                absolute,
                x,
                scale,
                active,
                self.products,
            ],
            device=self.device,
        )
        if self.bond is not None:
            self.bond.add(x, scale, out, absolute, active, self.products, error, code)
        wp.launch(
            _add_transposed_products,
            self.dynamic_count,
            [
                self._column_offsets,
                self._column_slots,
                self._rows,
                self.values,
                self.first_row,
                absolute,
                x,
                scale,
                active,
                self.products,
                out,
                error,
                code,
            ],
            device=self.device,
        )

    def add_product(self, x, scale, out, *, magnitude=None, active=None, error=None, code=0):
        """Add ``S K S x`` without the assembled diagonal blocks to ``out``, and ``S |K| |S x|`` to ``magnitude``."""
        active = self.always if active is None else active
        error = self.error if error is None else error
        self._add(x, scale, out, False, active, error, code)
        if magnitude is not None:
            self._add(x, scale, magnitude, True, active, error, code)

    def add_abs_coordinates(self, coordinates, out):
        """Add ``|K| |u|`` without the assembled diagonal blocks, a term of the rounding magnitude."""
        self._add(coordinates, self.ones, out, True, self.always, self.error, 0)

    def dense(self):
        """Return the part outside the assembled matrix as a dense matrix, for tests and diagnostics."""
        factor = np.zeros((self.volume.node_count, 3 * self.dynamic_count))
        for axis, values in enumerate(self.values.numpy().astype(np.float64).T):
            factor[self.rows_host, 3 * self.columns_host + axis] = values
        rows = self.first_row + np.arange(3 * self.dynamic_count)
        if self.bond is not None:
            bond, nodes = self.bond, self.bond.nodes.numpy()
            joints = np.zeros((self.volume.node_count, len(bond.rows_host)))
            columns = np.searchsorted(bond.rows_host, bond.entry_rows_host)
            joints[nodes[bond.entry_nodes_host], columns] = bond.values.numpy()
            factor, rows = np.hstack((factor, joints)), np.r_[rows, bond.rows_host]
        product = factor.T @ factor
        for j in range(self.dynamic_count):
            product[3 * j : 3 * j + 3, 3 * j : 3 * j + 3] = 0.0
        product[3 * self.dynamic_count :, 3 * self.dynamic_count :] = 0.0
        result = np.zeros((self.size, self.size))
        result[np.ix_(rows, rows)] = product
        return result


class OperatorSum:
    """Apply several element operators as one ``material_operator`` of the linear workspace."""

    def __init__(self, parts):
        self.parts = tuple(parts)
        self.ones = self.parts[0].ones
        self.cables = [cable for part in self.parts for cable in part.cables]
        self.rows = np.unique(np.concatenate([part.rows for part in self.parts]))

    def buffers(self):
        return tuple(array for part in self.parts for array in part.buffers())

    def signature(self):
        return tuple(entry for part in self.parts for entry in part.signature())

    def add_product(self, x, scale, out, **options):
        for part in self.parts:
            part.add_product(x, scale, out, **options)

    def add_abs_coordinates(self, coordinates, out):
        for part in self.parts:
            part.add_abs_coordinates(coordinates, out)

    def dense(self):
        return sum(part.dense() for part in self.parts)


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype, vector, matrix in ((wp.float32, wp.vec3f, wp.mat33f), (wp.float64, wp.vec3d, wp.mat33d)):
        s, v, m = wp.array[dtype], wp.array[vector], wp.array[matrix]
        nodal = wp.array[wp.types.matrix(shape=(12, 12), dtype=dtype)]
        wp.overload(_element_volumes, {"xn": v, "x": v, "change": s, "size": s})
        wp.overload(_average_volumes, {"weights": s, "change": s, "size": s, "average": s, "average_size": s})
        wp.overload(
            _add_volume_terms,
            {"xn": v, "dx": v, "modulus": s, "average": s, "average_size": s, "terms": v, "absolute_terms": v}
            | {"parts": wp.array2d[dtype]},
        )
        wp.overload(
            _prepare_elements,
            {"guard": dtype, "positions": v, "modulus": s, "average": s, "energy": s, "min_det": s}
            | {"nodal": nodal, "stresses": m, "gradients": v},
        )
        wp.overload(_project_elements, {"nodal": nodal, "epsilon": dtype})
        wp.overload(_gather_gradients, {"root": s, "gradients": v, "values": v})
        wp.overload(_add_diagonal_blocks, {"values": v, "blocks": m, "scalars": s})
        wp.overload(_vertex_products, {"values": v, "x": s, "scale": s, "products": s})
        wp.overload(_add_transposed_products, {"values": v, "x": s, "scale": s, "products": s, "out": s})


_declare_overloads()
