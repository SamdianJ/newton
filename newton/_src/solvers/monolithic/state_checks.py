# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device checks for mutable state, history and published force arrays."""

from typing import Any

import numpy as np
import warp as wp


class FlagPacket:
    """Read several small integer flag arrays of one device with one blocking read.

    Arrays are staged in groups. Staging copies an array on the device into the
    packet, so the launches that follow may write it again; ``read`` then reads
    the packet once and returns the values of every group, each array in its
    own shape. The values are copies: they stay valid after later reads.
    """

    def __init__(self, device):
        self.device = device
        self._buffer = None
        self._groups, self._offset = [], 0

    def begin(self):
        """Discard what is staged."""
        self._groups, self._offset = [], 0

    def stage(self, arrays):
        """Copy ``arrays`` into the packet; return the index of this group in the result of :meth:`read`."""
        group = []
        for array in arrays:
            if array.dtype != wp.int32 or array.device != self.device:
                raise ValueError("Flag arrays must be int32 arrays on the packet's device")
            size = array.size
            self._reserve(self._offset + size)
            if size:
                source = array if array.ndim == 1 else array.flatten()
                wp.copy(self._buffer, source, dest_offset=self._offset, count=size)
            group.append((self._offset, array.shape))
            self._offset += size
        self._groups.append(group)
        return len(self._groups) - 1

    def _reserve(self, size):
        if self._buffer is not None and self._buffer.size >= size:
            return
        # Grows while the first packets are staged, not per read.
        buffer = wp.zeros(max(16, 2 * size), dtype=int, device=self.device)
        if self._buffer is not None and self._offset:
            wp.copy(buffer, self._buffer, count=self._offset)
        self._buffer = buffer

    def read(self, arrays=None):
        """Read the packet once; return the values of every staged group and discard them.

        With ``arrays``, stage them alone and return their values.
        """
        if arrays is not None:
            self.begin()
            self.stage(arrays)
        if self._offset:
            values = self._buffer.numpy()[: self._offset].copy()
        else:
            values = np.zeros(0, dtype=np.int32)
        result = [
            [values[offset : offset + int(np.prod(shape))].reshape(shape) for offset, shape in group]
            for group in self._groups
        ]
        self.begin()
        return result[0] if arrays is not None else result


def scalar_view(array):
    """Retain strided input support while exposing scalar components for checks."""
    if array.ndim == 1 and array.dtype in (wp.float32, wp.float64):
        # Keep output bindings live until the producer has written them.
        return array
    dtype = getattr(array.dtype, "_wp_scalar_type_", array.dtype)
    return array.contiguous().view(dtype).flatten()


@wp.kernel
def finite(values: wp.array[Any], flags: wp.array[int], slot: int):
    if not wp.isfinite(values[wp.tid()]):
        wp.atomic_max(flags, slot, 1)


@wp.kernel
def finite_in_world(values: wp.array[Any], width: int, world: wp.array[int], flags: wp.array2d[int], slot: int):
    """Flag a value that is not finite in the world of its element; an element holds ``width`` values."""
    i = wp.tid()
    if not wp.isfinite(values[i]):
        wp.atomic_max(flags, world[i // width], slot, 1)


@wp.kernel
def finite_in_batch(values: wp.array[Any], flags: wp.array2d[int], slot: int):
    """Flag every world for a value of the whole batch that is not finite."""
    if not wp.isfinite(values[wp.tid()]):
        for w in range(flags.shape[0]):
            wp.atomic_max(flags, w, slot, 1)


@wp.kernel
def material_control(
    theta: wp.array[Any], torque: wp.array[Any], position: wp.array[Any], fixed: wp.array[int], flags: wp.array[int]
):
    i = wp.tid()
    if i < theta.shape[0]:
        if not wp.isfinite(theta[i]):
            wp.atomic_max(flags, 0, 1)
        if not wp.isfinite(torque[i]):
            wp.atomic_max(flags, 1, 1)
        if fixed[i] != 0 and torque[i] != type(torque[i])(0):
            wp.atomic_max(flags, 3, 1)
    if i < position.shape[0]:
        for axis in range(3):
            if not wp.isfinite(position[i][axis]):
                wp.atomic_max(flags, 2, 1)


@wp.kernel
def history_check(
    version: wp.array[int],
    valid: wp.array[int],
    dt: wp.array[Any],
    digest: wp.array[wp.uint8],
    expected: wp.array[wp.uint8],
    expected_version: int,
    q: wp.array[Any],
    qd: wp.array[Any],
    bound_q: wp.array[Any],
    bound_qd: wp.array[Any],
    coord_world: wp.array[int],
    dof_world: wp.array[int],
    flags: wp.array2d[int],
    base: int,
):
    """Check the history of every world; a failure is flagged in its world.

    ``valid`` and ``dt`` hold one element per world. The schema version and
    the configuration digest describe the whole batch: their failure is
    flagged in every world. Coordinates and rates are flagged in their world.
    """
    i = wp.tid()
    if i < flags.shape[0]:
        if version[0] != expected_version or valid[i] != 1:
            flags[i, base] = 1
        if dt[i] <= type(dt[0])(0.0):
            wp.atomic_max(flags, i, base + 1, 1)
    if i < digest.shape[0] and digest[i] != expected[i]:
        for w in range(flags.shape[0]):
            wp.atomic_max(flags, w, base + 1, 1)
    if i < q.shape[0]:
        if q[i] != bound_q[i]:
            wp.atomic_max(flags, coord_world[i], base + 2, 1)
    if i < qd.shape[0] and qd[i] != bound_qd[i]:
        wp.atomic_max(flags, dof_world[i], base + 2, 1)


@wp.kernel
def particle_check(
    x: wp.array[Any],
    v: wp.array[Any],
    ids: wp.array[int],
    fixed: wp.array[Any],
    bound_x: wp.array[Any],
    bound_v: wp.array[Any],
    precision: wp.array[int],
    bits: int,
    valid: wp.array[int],
    generation: wp.array[wp.int64],
    bound: bool,
    particle_world: wp.array[int],
    flags: wp.array2d[int],
):
    """Check the particles and the force record of every world; a failure is flagged in its world.

    ``valid`` and ``generation`` hold one element per world. The precision
    describes the whole batch: its failure is flagged in every world.
    """
    i = wp.tid()
    if i < ids.shape[0]:
        j = ids[i]
        for axis in range(3):
            if x[j][axis] != fixed[i][axis] or v[j][axis] != type(v[0][0])(0.0):
                wp.atomic_max(flags, particle_world[j], 0, 1)
    if bound:
        if i < flags.shape[0]:
            if bits != 0 and precision[0] != bits:
                flags[i, 1] = 1
            if (
                (valid[i] != 0 and valid[i] != 1)
                or generation[i] < wp.int64(0)
                or (valid[i] != 0 and generation[i] == wp.int64(0))
            ):
                flags[i, 3] = 1
        if i < x.shape[0]:
            for axis in range(3):
                if x[i][axis] != bound_x[i][axis] or v[i][axis] != bound_v[i][axis]:
                    wp.atomic_max(flags, particle_world[i], 2, 1)


@wp.kernel
def equal_in_batch(values: wp.array[Any], expected: wp.array[Any], flags: wp.array2d[int], slot: int):
    """Flag every world when a value describing the whole batch is not the expected one."""
    i = wp.tid()
    if values[i] != expected[i]:
        for w in range(flags.shape[0]):
            wp.atomic_max(flags, w, slot, 1)


@wp.kernel
def generation_ceiling(first: wp.array[wp.int64], second: wp.array[wp.int64], out: wp.array[int]):
    """Write the largest force generation of two states for the step's input packet.

    The generation arrays stay int64; the step's start continues from one value,
    so the packet (int32) carries it. ``out[1]`` is set when the largest value
    does not fit the packet, instead of a silently wrapped one.
    """
    highest = wp.int64(0)
    for i in range(first.shape[0]):
        highest = wp.max(highest, first[i])
    for i in range(second.shape[0]):
        highest = wp.max(highest, second[i])
    out[0] = wp.int32(wp.min(highest, wp.int64(2147483647)))
    out[1] = wp.int32(highest > wp.int64(2147483647))
