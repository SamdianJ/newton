# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Device checks for mutable state, history and published force arrays."""

from collections import OrderedDict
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


#: Errors of one sheet's current geometry, in the order they are reported.
CLOTH_ERRORS = (
    "Cloth state requires finite nondegenerate triangles",
    "Cloth state has an ill-conditioned triangle",
    "Cloth state has an edge folded flat: its normals are antiparallel",
    "Cloth state has collapsed triangles",
)


@wp.func
def _corner(x: wp.array[Any], triangles: wp.array2d[int], face: int, corner: int):
    return wp.vec3d(x[triangles[face, corner]])


@wp.func
def _normal(x: wp.array[Any], triangles: wp.array2d[int], face: int):
    a = _corner(x, triangles, face, 0)
    return wp.normalize(wp.cross(_corner(x, triangles, face, 1) - a, _corner(x, triangles, face, 2) - a))


@wp.kernel
def finite(values: wp.array[Any], flags: wp.array[int], slot: int):
    if not wp.isfinite(values[wp.tid()]):
        wp.atomic_max(flags, slot, 1)


@wp.kernel
def material_control(
    theta: wp.array[Any],
    torque: wp.array[Any],
    position: wp.array[Any],
    fixed: wp.array[int],
    model_x: wp.array[Any],
    cable: wp.array[int],
    flags: wp.array[int],
):
    """Check a cable control. ``flags``: nonfinite theta, torque and position, torque on a fixed angle, and n - i for
    the lowest particle i of n that is not a cable vertex (``cable``) but has a target off its Model position."""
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
            elif cable[i] == 0 and position[i][axis] != model_x[i][axis]:
                wp.atomic_max(flags, 4, position.shape[0] - i)


@wp.kernel
def cloth_model_values(
    faces: wp.array[int],
    edges: wp.array[int],
    particles: wp.array[int],
    materials: wp.array2d[float],
    materials0: wp.array2d[float],
    bending: wp.array2d[float],
    bending0: wp.array2d[float],
    mass: wp.array[float],
    mass0: wp.array[float],
    inv_mass: wp.array[float],
    inv_mass0: wp.array[float],
    active: wp.array[int],
    active0: wp.array[int],
    status: wp.array[int],
):
    """Set the status slot of each Model array (``model_values.NAMES``) with an entry of a cloth that differs."""
    i = wp.tid()
    if i < faces.shape[0]:
        for k in range(materials.shape[1]):
            if materials[faces[i], k] != materials0[faces[i], k]:
                wp.atomic_max(status, 0, 1)
    if i < edges.shape[0]:
        for k in range(bending.shape[1]):
            if bending[edges[i], k] != bending0[edges[i], k]:
                wp.atomic_max(status, 1, 1)
    if i < particles.shape[0]:
        p = particles[i]
        if mass[p] != mass0[p]:
            wp.atomic_max(status, 2, 1)
        if inv_mass[p] != inv_mass0[p]:
            wp.atomic_max(status, 3, 1)
        if active[p] != active0[p]:
            wp.atomic_max(status, 4, 1)


@wp.kernel
def vertex_targets(
    source: wp.array[Any],
    model_x: wp.array[Any],
    prescribed: wp.array[int],
    status: wp.array[int],
):
    """Check a tet or cloth control's per-particle targets [m].

    ``status`` starts at (n, n, 0) and receives the lowest particle with a nonfinite target, the lowest
    particle that is not a fixed vertex of that kind but has a target off its Model position, and the count of
    those.
    """
    i = wp.tid()
    value = source[i]
    if not (wp.isfinite(value[0]) and wp.isfinite(value[1]) and wp.isfinite(value[2])):
        wp.atomic_min(status, 0, i)
    elif prescribed[i] == 0 and (value[0] != model_x[i][0] or value[1] != model_x[i][1] or value[2] != model_x[i][2]):
        wp.atomic_min(status, 1, i)
        wp.atomic_add(status, 2, 1)


@wp.kernel
def fixed_off_model(x: wp.array[Any], model_x: wp.array[Any], prescribed: wp.array[int], status: wp.array[int]):
    """Find fixed vertices off their Model positions: ``status`` starts at (n, n, 0) and receives the lowest
    such particle in slot 1 and their count in slot 2."""
    i = wp.tid()
    if prescribed[i] != 0 and (x[i][0] != model_x[i][0] or x[i][1] != model_x[i][1] or x[i][2] != model_x[i][2]):
        wp.atomic_min(status, 1, i)
        wp.atomic_add(status, 2, 1)


@wp.kernel
def apply_vertex_targets(
    source: wp.array[Any],
    model_x: wp.array[Any],
    prescribed: wp.array[int],
    use_source: int,
    status: wp.array[int],
    target: wp.array[Any],
):
    """Set the fixed vertices' step targets: the checked control (``use_source``) or the Model positions.

    A control that failed ``vertex_targets`` leaves the targets unchanged; its step raises when judged."""
    i = wp.tid()
    if prescribed[i] == 0:
        return
    if use_source == 0:
        target[i] = model_x[i]
    elif status[0] == source.shape[0] and status[1] == source.shape[0]:
        target[i] = source[i]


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
def cloth_check(
    x: wp.array[Any],
    triangles: wp.array2d[int],
    sheets: wp.array[int],
    areas: wp.array[wp.float64],
    pairs: wp.array2d[int],
    flags: wp.array[int],
):
    """Set each sheet's flags of ``CLOTH_ERRORS``: the limits of ``material_inputs._shell_geometry`` and the collapse
    of a triangle against its reference area, evaluated in FP64 from the stored positions."""
    i = wp.tid()
    limit = wp.float64(1e-8)
    if i < triangles.shape[0]:
        a, b, c = _corner(x, triangles, i, 0), _corner(x, triangles, i, 1), _corner(x, triangles, i, 2)
        u, v, w = wp.length(b - a), wp.length(c - a), wp.length(c - b)
        twice_area = wp.length(wp.cross(b - a, c - a))
        slot = 4 * sheets[i]
        if not (wp.isfinite(twice_area) and twice_area > wp.float64(0.0)):
            wp.atomic_max(flags, slot, 1)
        else:
            if twice_area <= limit * wp.max(u * v, wp.max(u * w, v * w)):
                wp.atomic_max(flags, slot + 1, 1)
            if wp.float64(0.5) * twice_area <= limit * areas[i]:
                wp.atomic_max(flags, slot + 3, 1)
    if i < pairs.shape[0]:
        if wp.length_sq(_normal(x, triangles, pairs[i, 0]) + _normal(x, triangles, pairs[i, 1])) <= limit:
            wp.atomic_max(flags, 4 * sheets[pairs[i, 0]] + 2, 1)


@wp.kernel
def equal(values: wp.array[Any], expected: wp.array[Any], flags: wp.array[int], slot: int):
    i = wp.tid()
    if values[i] != expected[i]:
        wp.atomic_max(flags, slot, 1)


@wp.kernel
def pack(values: wp.array[Any], packet: wp.array[wp.float64], offset: int):
    i = wp.tid()
    packet[offset + i] = wp.float64(values[i])


@wp.kernel
def pack_int64(values: wp.array[wp.int64], packet: wp.array[wp.float64], offset: int):
    """Each value as its signed high and unsigned low 32-bit halves, both exact in FP64."""
    i = wp.tid()
    high = values[i] >> wp.int64(32)
    packet[offset + 2 * i] = wp.float64(high)
    packet[offset + 2 * i + 1] = wp.float64(values[i] - (high << wp.int64(32)))


class Checks:
    """Device statuses and small values of several checks, read back together and judged in order.

    ``add`` copies arrays' current values into one FP64 packet at once (FP64 holds every int32 and FP32 value
    exactly; an int64 takes two entries, its 32-bit halves), so the arrays may be reused afterwards. Inside ``batch``
    the judges wait; when the outermost batch ends, ``run`` reads the packet once and calls each judge, in the order
    added, with the arrays' values in their own dtypes. A judge raises its check's error, or continues work that
    waited for the check. An error raised inside a batch first runs the pending judges, so a check added earlier
    reports first, as when each read at once.

    A pack launch is recorded the second time its (array storage and layout, packet place, packet) is seen and replayed
    after: the step checks pack the same arrays at the same places every step, and Warp's argument packing costs
    several times a replayed launch. A recording keeps its array and packet alive until it is evicted (least recently
    used first, beyond ``LAUNCHES``); an array packed once is launched plainly and kept by nothing. A fresh array that
    lands on a freed address with the same layout counts as seen again, so at most ``LAUNCHES`` such arrays are kept.
    Replays bypass ``wp.launch``'s diagnostics (``wp.config.print_launches``, ``verify_cuda``, tape recording).
    """

    #: Recorded pack launches kept, and keys remembered as seen once (least recently used dropped first).
    LAUNCHES = 512

    def __init__(self, device):
        self.device = wp.get_device(device)
        self._packet = self._host = None
        self._pending, self._size, self._depth = [], 0, 0
        self._launches, self._seen = OrderedDict(), OrderedDict()

    def add(self, arrays, judge):
        """Pack ``arrays`` (one array or a sequence; empty for a host judge) for ``judge(*values)``."""
        arrays = (arrays,) if isinstance(arrays, wp.array) else tuple(arrays)
        slots = []
        for array in arrays:
            if array.dtype not in (wp.int32, wp.int64, wp.float32, wp.float64) or array.ndim != 1:
                raise TypeError(f"Checks pack one-dimensional int32, int64, float32 or float64 arrays, not {array}")
            width = 2 if array.dtype == wp.int64 else 1
            self._reserve(self._size + width * array.size)
            if array.size:
                self._pack(array, width)
            slots.append((self._size, array.size, array.dtype))
            self._size += width * array.size
        self._pending.append((slots, judge))
        if not self._depth:
            self.run()

    def _pack(self, array, width):
        """Copy ``array`` into the packet at the current place (a replayed launch once recorded)."""
        key = (array.ptr, array.shape, array.strides, array.dtype, self._size, self._packet.ptr)
        command = self._launches.get(key)
        if command is not None:
            self._launches.move_to_end(key)
            command.launch()
            return
        kernel = pack_int64 if width == 2 else pack
        inputs = [array, self._packet, self._size]
        if self._seen.pop(key, None) is None:
            # Seen once: launch plainly and remember the key only.
            wp.launch(kernel, array.size, inputs, device=self.device)
            self._seen[key] = True
            if len(self._seen) > self.LAUNCHES:
                self._seen.popitem(last=False)
            return
        command = wp.launch(kernel, array.size, inputs, device=self.device, record_cmd=True)
        self._launches[key] = command
        if len(self._launches) > self.LAUNCHES:
            self._launches.popitem(last=False)
        command.launch()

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
            values = self._packet.numpy()[:size].copy()
        else:
            wp.copy(self._host, self._packet, count=size)
            wp.synchronize_stream(wp.get_stream(self.device))
            # Owned: a judge may add or run again and overwrite the packet.
            values = self._host.numpy()[:size].copy()
        for slots, judge in pending:
            judge(*(_unpack(values, start, n, dtype) for start, n, dtype in slots))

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


def _unpack(values, start, n, dtype):
    if dtype == wp.int64:
        halves = values[start : start + 2 * n].reshape(n, 2).astype(np.int64)
        return (halves[:, 0] << 32) + halves[:, 1]
    return values[start : start + n].astype(wp.dtype_to_numpy(dtype))


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.int32, wp.float32, wp.float64):
        wp.overload(pack, {"values": wp.array[dtype]})
    for dtype, vector in ((wp.float32, wp.vec3f), (wp.float64, wp.vec3d)):
        scalars = wp.array[dtype]
        vectors = wp.array[vector]
        wp.overload(finite, {"values": scalars})
        wp.overload(material_control, {"theta": scalars, "torque": scalars, "position": vectors, "model_x": vectors})
        wp.overload(vertex_targets, {"source": vectors, "model_x": vectors})
        wp.overload(apply_vertex_targets, {"source": vectors, "model_x": vectors, "target": vectors})
        wp.overload(fixed_off_model, {"x": vectors, "model_x": vectors})
        wp.overload(
            history_check, {"dt": scalars, "q": scalars, "qd": scalars, "bound_q": scalars, "bound_qd": scalars}
        )
        wp.overload(
            particle_check, {"x": vectors, "v": vectors, "fixed": vectors, "bound_x": vectors, "bound_v": vectors}
        )
        wp.overload(cloth_check, {"x": vectors})
    # Layout arrays are int32 or uint8.
    for values in (wp.array[wp.int32], wp.array[wp.uint8]):
        wp.overload(equal, {"values": values, "expected": values})


_declare_overloads()
