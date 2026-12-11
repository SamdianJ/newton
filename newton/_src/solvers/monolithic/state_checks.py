# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device checks for mutable state, history and published force arrays."""

from contextlib import contextmanager
from typing import Any

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})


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
    flags: wp.array[int],
    base: int,
):
    i = wp.tid()
    if i == 0:
        if version[0] != expected_version or valid[0] != 1:
            flags[base] = 1
        if dt[0] <= type(dt[0])(0.0):
            wp.atomic_max(flags, base + 1, 1)
    if i < digest.shape[0] and digest[i] != expected[i]:
        wp.atomic_max(flags, base + 1, 1)
    if i < q.shape[0]:
        if q[i] != bound_q[i]:
            wp.atomic_max(flags, base + 2, 1)
    if i < qd.shape[0] and qd[i] != bound_qd[i]:
        wp.atomic_max(flags, base + 2, 1)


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
    flags: wp.array[int],
):
    i = wp.tid()
    if i < ids.shape[0]:
        j = ids[i]
        for axis in range(3):
            if x[j][axis] != fixed[i][axis] or v[j][axis] != type(v[0][0])(0.0):
                wp.atomic_max(flags, 0, 1)
    if bound:
        if i == 0:
            if bits != 0 and precision[0] != bits:
                flags[1] = 1
            if (
                (valid[0] != 0 and valid[0] != 1)
                or generation[0] < wp.int64(0)
                or (valid[0] != 0 and generation[0] == wp.int64(0))
            ):
                flags[3] = 1
        if i < x.shape[0]:
            for axis in range(3):
                if x[i][axis] != bound_x[i][axis] or v[i][axis] != bound_v[i][axis]:
                    wp.atomic_max(flags, 2, 1)


@wp.kernel
def equal(values: wp.array[Any], expected: wp.array[Any], flags: wp.array[int], slot: int):
    i = wp.tid()
    if values[i] != expected[i]:
        wp.atomic_max(flags, slot, 1)


@wp.kernel
def pack(values: wp.array[Any], packet: wp.array[wp.float64], offset: int):
    i = wp.tid()
    packet[offset + i] = wp.float64(values[i])


class Checks:
    """Device statuses and small values of several checks, read back together and judged in order.

    ``add`` copies arrays' current values into one FP64 packet at once (FP64 holds every int flag, an int64
    generation below 2**53 and every FP32 value exactly), so the arrays may be reused afterwards. Inside ``batch``
    the judges wait; when the outermost batch ends, ``run`` reads the packet once and calls each judge, in the order
    added, with the arrays' values in their own dtypes. A judge raises its check's error, or continues work that
    waited for the check. An error raised inside a batch first runs the pending judges, so a check added earlier
    reports first, as when each read at once.
    """

    def __init__(self, device):
        self.device = wp.get_device(device)
        self._packet = self._host = None
        self._pending, self._size, self._depth = [], 0, 0

    def add(self, arrays, judge):
        """Pack ``arrays`` (one array or a sequence; empty for a host judge) for ``judge(*values)``."""
        arrays = (arrays,) if isinstance(arrays, wp.array) else tuple(arrays)
        slots = []
        for array in arrays:
            self._reserve(self._size + array.size)
            if array.size:
                wp.launch(pack, array.size, [array, self._packet, self._size], device=self.device)
            slots.append((self._size, array.size, wp.dtype_to_numpy(array.dtype)))
            self._size += array.size
        self._pending.append((slots, judge))
        if not self._depth:
            self.run()

    def _reserve(self, size):
        if self._packet is not None and self._packet.size >= size:
            return
        packet = wp.zeros(max(64, 2 * size), dtype=wp.float64, device=self.device)
        if self._size:
            wp.copy(packet, self._packet, count=self._size)
        self._packet = packet
        self._host = wp.zeros_like(packet, device="cpu", pinned=True) if self.device.is_cuda else None

    def run(self):
        """Read the pending values once and judge them in order."""
        pending, size = self._pending, self._size
        self._pending, self._size = [], 0
        if not size:
            values = np.zeros(0)
        elif self._host is None:
            values = self._packet.numpy()
        else:
            wp.copy(self._host, self._packet, count=size)
            wp.synchronize_stream(wp.get_stream(self.device))
            values = self._host.numpy()
        for slots, judge in pending:
            judge(*(values[start : start + n].astype(dtype) for start, n, dtype in slots))

    @contextmanager
    def batch(self):
        self._depth += 1
        try:
            yield self
        except BaseException:
            self._depth -= 1
            self.run()
            raise
        self._depth -= 1
        if not self._depth:
            self.run()


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.int32, wp.int64, wp.float32, wp.float64):
        wp.overload(pack, {"values": wp.array[dtype]})
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        wp.overload(finite, {"values": scalars})
        wp.overload(material_control, {"theta": scalars, "torque": scalars, "position": vectors})
        wp.overload(
            history_check, {"dt": scalars, "q": scalars, "qd": scalars, "bound_q": scalars, "bound_qd": scalars}
        )
        wp.overload(
            particle_check, {"x": vectors, "v": vectors, "fixed": vectors, "bound_x": vectors, "bound_v": vectors}
        )
    # Layout arrays are int32 or uint8.
    for values in (wp.array[wp.int32], wp.array[wp.uint8]):
        wp.overload(equal, {"values": values, "expected": values})


_declare_overloads()
