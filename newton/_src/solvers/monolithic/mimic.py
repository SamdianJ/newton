# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Import scalar affine relations and restrict the coupled equations to their tangent space."""

from typing import Any

import numpy as np
import warp as wp

from ...sim import JointType
from ..mujoco.enums import EqType
from ..mujoco.equality import MjcEqualityTargetKind
from .actors import _joint_motion_types
from .bsr import ASSEMBLY_STRUCTS
from .scalar_constraints import ScalarRelation

wp.set_module_options({"enable_backward": False})


def scalar_relations(model):
    """Read authoritative raw rows first. Only a linked projection represents the same constraint."""
    ns = getattr(model, "mujoco", None)
    types = getattr(ns, "equality_constraint_type", None)
    relations, projected = [], set()
    native = {}
    if model.constraint_mimic_count:
        native = {
            k: getattr(model, "constraint_mimic_" + k).numpy()
            for k in ("joint0", "joint1", "coef0", "coef1", "enabled")
        }
    if types is not None and types.size:

        def column(name):
            value = getattr(ns, "equality_constraint_" + name)
            return value.numpy() if isinstance(value, wp.array) else value

        kinds, targets, enabled = (column(k) for k in ("target_kind", "target", "enabled"))
        labels = column("label")
        j1, j2, b1, b2, poly = (column(k) for k in ("joint1", "joint2", "body1", "body2", "polycoef"))
        for i, value in enumerate(types.numpy()):
            kind = EqType(int(value))
            joint = kind == EqType.JOINT
            ends = (int(j1[i]), int(j2[i])) if joint else (int(b1[i]), int(b2[i]))
            name = f"MJCF {kind.name} {labels[i]!r} row {i}, endpoints {ends}, projection {int(kinds[i])}/{int(targets[i])}"
            if kinds[i] == MjcEqualityTargetKind.MIMIC:
                target = int(targets[i])
                if not 0 <= target < model.constraint_mimic_count or target in projected:
                    raise ValueError(f"Invalid or repeated mimic projection: {name}")
                if not joint or ends != (native["joint0"][target], native["joint1"][target]):
                    raise ValueError(f"Mimic projection endpoints disagree: {name}")
                projected.add(target)
            elif kinds[i] == MjcEqualityTargetKind.JOINT:
                if joint or not 0 <= targets[i] < model.joint_count:
                    raise ValueError(f"Invalid loop projection: {name}")
            elif kinds[i] != MjcEqualityTargetKind.NONE or targets[i] != -1:
                raise ValueError(f"Unknown equality projection: {name}")
            if not enabled[i] or kind in (EqType.CONNECT, EqType.WELD):
                continue
            if not joint:
                raise ValueError(f"Unsupported {name}")
            # Newton scalar joint_q already equals MuJoCo qpos minus its reference.
            relations.append(ScalarRelation(*ends, tuple(map(float, poly[i])), name))
    if native:
        f, l, b, a, enabled = (native[k] for k in ("joint0", "joint1", "coef0", "coef1", "enabled"))
        for i in np.flatnonzero(enabled):
            if i not in projected:
                name = f"Newton mimic {model.constraint_mimic_label[i]!r} row {i}, endpoints ({f[i]}, {l[i]})"
                relations.append(ScalarRelation(int(f[i]), int(l[i]), (float(b[i]), float(a[i]), 0.0, 0.0, 0.0), name))
    return relations


@wp.kernel
def _expand_state(
    ids: wp.array2d[int],
    coeff: wp.array2d[Any],
    q: wp.array[Any],
    v: wp.array[Any],
    step: wp.array[Any],
    with_step: bool,
):
    i = wp.tid()
    q[ids[i, 0]] = coeff[i, 0] + coeff[i, 1] * q[ids[i, 1]]
    v[ids[i, 2]] = coeff[i, 1] * v[ids[i, 3]]
    if with_step:
        step[ids[i, 4]] = coeff[i, 1] * step[ids[i, 5]]


@wp.kernel
def _reduce(
    groups: wp.array[int],
    offsets: wp.array[int],
    members: wp.array[int],
    ratio: wp.array[Any],
    raw: wp.array[Any],
    absolute: wp.array[Any],
    result: wp.array[Any],
):
    i = wp.tid()
    r, a = raw.dtype(0), raw.dtype(0)
    for j in range(offsets[i], offsets[i + 1]):
        row = members[j]
        r += ratio[row] * raw[row]
        a += wp.abs(ratio[row]) * absolute[row]
        if row != groups[i]:
            result[row] = raw.dtype(0)
            absolute[row] = raw.dtype(0)
    result[groups[i]] = r
    absolute[groups[i]] = a


@wp.kernel
def _scale_diagonal(
    groups: wp.array[int], offsets: wp.array[int], members: wp.array[int], ratio: wp.array[Any], diagonal: wp.array[Any]
):
    i = wp.tid()
    value = diagonal.dtype(0)
    for k in range(offsets[i], offsets[i + 1]):
        row = members[k]
        value += ratio[row] * ratio[row] * diagonal[row]
        if row != groups[i]:
            diagonal[row] = diagonal.dtype(1)
    diagonal[groups[i]] = value


@wp.kernel
def _restrict_triplets(triplets: Any, master: wp.array[int], ratio: wp.array[Any], padding: int, count: int):
    i = wp.tid()
    if i < triplets.count[0]:
        if i >= padding and i < padding + count:
            triplets.values[i] = ratio.dtype(1)
        else:
            r, c = triplets.rows[i], triplets.columns[i]
            if r >= 0 and r < master.shape[0] and c >= 0 and c < master.shape[0]:
                # Warp element references alias the input slots until overwritten.
                triplets.values[i] = triplets.values[i] * (ratio[r] * ratio[c])
                triplets.rows[i] = master[r]
                triplets.columns[i] = master[c]


@wp.kernel
def _reaction(
    rows: wp.array[int],
    order: wp.array[int],
    parents: wp.array[int],
    coef: wp.array[Any],
    raw: wp.array[Any],
    out: wp.array[Any],
):
    # A child's constraint applies -a * lambda to its direct parent.
    for k in range(order.shape[0]):
        i = order[k]
        out[i] = raw[rows[i]]
    for k in range(order.shape[0]):
        i = order[k]
        if parents[i] >= 0:
            out[parents[i]] = out[parents[i]] + coef[i] * out[i]


class ScalarMimic:
    """Use independent leader increments with inert, unit-diagonal padding in the existing packed workspace."""

    def __init__(self, model, actors, view, relations, dtype):
        device = model.device
        types = _joint_motion_types(model.joint_type.numpy(), model.joint_dof_dim.numpy())
        qs, vs = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        owner = actors.maps["joint_owner"]
        global_rows = actors.maps["joint_dof_to_global"]
        local = {d: i for i, d in enumerate(view.dof_indices)}
        by_follower = {}
        for f, l, b, a, name in relations:
            if (
                min(f, l) < 0
                or max(f, l) >= len(types)
                or owner[f] < 0
                or owner[f] != owner[l]
                or any(types[j] not in (JointType.REVOLUTE, JointType.PRISMATIC) for j in (f, l))
            ):
                raise ValueError(f"Expected same-tree scalar joints: {name}")
            if f in by_follower or not np.isfinite([a, b]).all():
                raise ValueError(f"Conflicting or nonfinite definition: {name}")
            by_follower[f] = (l, b, a)
        low, high = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
        intervals, ids, coefficients, depth = {}, [], [], []
        master = np.arange(actors.scalar_dof_count, dtype=np.int32)
        ratio = np.ones(len(master))
        groups = {}
        self.names = tuple(r[-1] for r in relations)
        for f in by_follower:
            j, offset, scale = f, 0.0, 1.0
            path = set()
            while j in by_follower:
                if j in path:
                    raise ValueError(f"Cyclic mimic dependency at joint {model.joint_label[j]!r}")
                path.add(j)
                j, b, a = by_follower[j]
                offset, scale = offset + scale * b, scale * a
            if not np.isfinite([offset, scale]).all():
                raise ValueError(f"Nonfinite composed mimic for joint {f}")
            fd, ld = vs[f], vs[j]
            row, root = global_rows[fd], global_rows[ld]
            master[row], ratio[row] = root, scale
            groups.setdefault(root, [root]).append(row)
            ids.append([qs[f], qs[j], fd, ld, local[fd], local[ld]])
            coefficients.append((offset, scale))
            depth.append(len(path))
            lo, hi = intervals.get(j, (float(low[ld]), float(high[ld])))
            if scale:
                bounds = sorted(((float(low[fd]) - offset) / scale, (float(high[fd]) - offset) / scale))
                lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
            elif not low[fd] <= offset <= high[fd]:
                raise ValueError(f"Fixed mimic joint {f} violates its limits")
            if lo > hi:
                raise ValueError(f"Empty mimic limit intersection at joint {f}")
            intervals[j] = lo, hi
        self.ids_host, self.coeff_host = np.asarray(ids), np.asarray(coefficients)
        native_dtype = np.float32 if dtype == wp.float32 else np.float64
        native_coeff = self.coeff_host.astype(native_dtype)
        if not np.isfinite(native_coeff).all() or np.any((native_coeff == 0) & (self.coeff_host != 0)):
            raise ValueError("Composed mimic relation is unrepresentable in solver precision")
        self.check_state(model)

        def arr(v, t=int):
            return wp.array(v, dtype=t, device=device)

        self.ids, self.coeff = arr(ids), arr(coefficients, dtype)
        self.master, self.ratio = arr(master), arr(ratio, dtype)
        self.projections = {}
        for actor in actors.actors:
            if actor.kind != "articulation":
                continue
            block = np.arange(actor.dof_start, actor.dof_start + actor.dof_count)
            if np.any(master[block] != block):
                keep = block[master[block] == block]
                self.projections[actor.source_index] = (master[block, None] == keep) * ratio[block, None]
        self.rows_host = [global_rows[vs[f]] for f in by_follower]
        self.rows = arr(self.rows_host)
        indices = {f: i for i, f in enumerate(by_follower)}
        self.parents = arr([indices.get(l, -1) for l, _, _ in by_follower.values()])
        self.direct_ratio = arr([a for _, _, a in by_follower.values()], dtype)
        self.order = arr(np.argsort(depth)[::-1].copy())
        self.groups = arr(list(groups))
        self.offsets = arr(np.r_[0, np.cumsum([len(g) for g in groups.values()])])
        self.members = arr([row for group in groups.values() for row in group])
        self.raw = wp.zeros(len(master), dtype=dtype, device=device)
        self.identity = np.array([r[:4] for r in relations], dtype=np.float64)
        self.device = device

    def check_state(self, state):
        q, v = state.joint_q.numpy(), state.joint_qd.numpy()
        f, l, fd, ld = self.ids_host[:, :4].T
        b, a = self.coeff_host.T
        # Model coordinates and coefficients may already carry independent float32 rounding.
        eps = 4 * np.finfo(np.float32).eps
        for actual, expected, magnitude in (
            (q[f], b + a * q[l], abs(b) + abs(a * q[l])),
            (v[fd], a * v[ld], abs(a * v[ld])),
        ):
            if not np.all(abs(actual - expected) <= eps * np.maximum(1e-12, magnitude)):
                raise ValueError("Inconsistent mimic positions or velocities")

    def expand(self, state, step=None):
        wp.launch(
            _expand_state,
            self.ids.shape[0],
            [
                self.ids,
                self.coeff,
                state.joint_q,
                state.joint_qd,
                state.joint_qd if step is None else step,
                step is not None,
            ],
            device=self.device,
        )

    def reduce(self, residual, absolute):
        wp.copy(self.raw, residual)
        wp.launch(
            _reduce,
            self.groups.size,
            [self.groups, self.offsets, self.members, self.ratio, self.raw, absolute, residual],
            device=self.device,
        )

    def restrict_matrix(self, triplets):
        wp.launch(
            _restrict_triplets,
            triplets.capacity,
            [triplets, self.master, self.ratio, self.padding, self.rows.size],
            device=self.device,
        )

    def scale_diagonal(self, diagonal):
        wp.launch(
            _scale_diagonal,
            self.groups.size,
            [self.groups, self.offsets, self.members, self.ratio, diagonal],
            device=self.device,
        )

    def publish(self, out):
        wp.launch(
            _reaction, 1, [self.rows, self.order, self.parents, self.direct_ratio, self.raw, out], device=self.device
        )


def _declare_overloads():
    """Declare all generic kernel overloads at import; one first created at a launch would rebuild the module."""
    for dtype in (wp.float32, wp.float64):
        scalars = wp.array[dtype]
        wp.overload(_expand_state, {"coeff": wp.array2d[dtype], "q": scalars, "v": scalars, "step": scalars})
        wp.overload(_reduce, {"ratio": scalars, "raw": scalars, "absolute": scalars, "result": scalars})
        wp.overload(_scale_diagonal, {"ratio": scalars, "diagonal": scalars})
        wp.overload(_restrict_triplets, {"triplets": ASSEMBLY_STRUCTS[dtype].scalar, "ratio": scalars})
        wp.overload(_reaction, {"coef": scalars, "raw": scalars, "out": scalars})


_declare_overloads()
