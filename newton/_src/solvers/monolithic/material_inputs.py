# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Owned host topology, reference geometry and material data for shells and rods."""

import hashlib
from types import MappingProxyType

import numpy as np

from ...geometry.flags import ParticleFlags, ShapeFlags
from .contact_friction import input_coefficient
from .solver_types import CableInput, ClothInput


def _ids(value, size, name):
    ids = np.asarray(value)
    if (
        ids.ndim != 1
        or not ids.size
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= size)
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError(f"{name} requires nonempty, unique, in-range integer IDs")
    return ids.astype(np.int32)


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive finite scalar") from error
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")
    return result


def _freeze(fields):
    # Bytes-backed storage cannot be made writable by a caller retaining a view.
    return MappingProxyType(
        {
            name: np.frombuffer(np.asarray(value).tobytes(), dtype=np.asarray(value).dtype).reshape(np.shape(value))
            for name, value in fields.items()
        }
    )


def _rounding_tilt(positions, roundoff):
    """Bound the edge direction change [rad] from rounding stored ``positions`` with unit ``roundoff``.

    Each stored endpoint lies within ``roundoff * |x|`` of the exact increment-form
    coordinate that the cable frames follow.
    """
    positions = np.asarray(positions, dtype=float)
    norms = np.linalg.norm(positions, axis=1)
    return roundoff * (norms[:-1] + norms[1:]) / np.linalg.norm(np.diff(positions, axis=0), axis=1)


def _cable_geometry(positions, director, *, tilt=0.0):
    """Return edge lengths, tangents, curvature binormals and the frames' principal twist.

    ``tilt`` bounds each edge's direction error from rounded positions; the
    orthogonality test admits twice that error.
    """
    edges = np.diff(positions, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("Cable requires finite nonzero edges")
    tangent = edges / lengths[:, None]
    if (
        director.shape != tangent.shape
        or not np.isfinite(director).all()
        or np.any(abs(np.linalg.norm(director, axis=1) - 1) > 1e-6)
        or np.any(abs(np.sum(tangent * director, axis=1)) > 1e-6 + 2 * np.asarray(tilt))
    ):
        raise ValueError("Cable directors must be unit and perpendicular to their edges")
    dot = np.sum(tangent[:-1] * tangent[1:], axis=1)
    if np.any(1 + dot <= 1e-10):
        raise ValueError("Cable has antiparallel adjacent edges")
    cross = np.cross(tangent[:-1], tangent[1:])
    carried = director[:-1] + np.cross(cross, director[:-1])
    carried += np.cross(cross, np.cross(cross, director[:-1])) / (1 + dot[:, None])
    twist = np.arctan2(
        np.sum(tangent[1:] * np.cross(carried, director[1:]), axis=1),
        np.sum(carried * director[1:], axis=1),
    )
    return lengths, tangent, 2 * cross / (1 + dot[:, None]), twist


def _shell_adjacency(triangles, positions):
    if any(len(set(face)) != 3 for face in triangles) or len({tuple(sorted(f)) for f in triangles}) != len(triangles):
        raise ValueError("Cloth has duplicate or degenerate triangles")
    edges, neighbors = {}, [set() for _ in triangles]
    stencils = np.full((len(triangles), 6), -1, dtype=np.int32)
    stencils[:, :3] = triangles
    for face, tri in enumerate(triangles):
        for opposite in range(3):
            a, b = tri[(opposite + 1) % 3], tri[(opposite + 2) % 3]
            key = tuple(sorted((a, b)))
            incident = edges.setdefault(key, [])
            if len(incident) == 2 or (incident and incident[0][2:] != (b, a)):
                raise ValueError("Cloth requires consistently oriented manifold edges")
            if incident:
                other, slot, _, _ = incident[0]
                neighbors[face].add(other)
                neighbors[other].add(face)
                stencils[face, 3 + opposite] = triangles[other, slot]
                stencils[other, 3 + slot] = tri[opposite]
            incident.append((face, opposite, a, b))
    reached, pending = set(), [0]
    while pending:
        face = pending.pop()
        if face not in reached:
            reached.add(face)
            pending.extend(neighbors[face] - reached)
    if len(reached) != len(triangles):
        raise ValueError("Each cloth input must be edge-connected")
    # Reject pinched vertex fans even when the mesh is connected elsewhere.
    around = {}
    for face, tri in enumerate(np.asarray(triangles).tolist()):
        for vertex in tri:
            around.setdefault(vertex, set()).add(face)
    for incident in around.values():
        fan, pending = set(), [next(iter(incident))]
        while pending:
            face = pending.pop()
            if face not in fan:
                fan.add(face)
                pending.extend((neighbors[face] & incident) - fan)
        if fan != incident:
            raise ValueError("Cloth has a nonmanifold vertex")
    pairs = np.asarray(
        [(face, other) for face, adjacent in enumerate(neighbors) for other in adjacent if face < other], dtype=np.int32
    ).reshape(-1, 2)
    return stencils, _shell_geometry(triangles, positions, pairs)


def _shell_geometry(triangles, positions, neighbors):
    """Validate current geometry using face indices from already validated topology."""
    xyz = positions[triangles]
    e1, e2 = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    normal = np.cross(e1, e2)
    twice_area = np.linalg.norm(normal, axis=1)
    if not np.isfinite(twice_area).all() or np.any(twice_area <= 0):
        raise ValueError("Cloth requires finite nondegenerate reference triangles")
    for corner in range(3):
        left, right = xyz[:, (corner + 1) % 3] - xyz[:, corner], xyz[:, (corner + 2) % 3] - xyz[:, corner]
        if np.any(twice_area / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)) <= 1e-8):
            raise ValueError("Cloth reference triangle is ill-conditioned")
    normals = normal / twice_area[:, None]
    if np.any(np.sum((normals[neighbors[:, 0]] + normals[neighbors[:, 1]]) ** 2, axis=1) <= 1e-8):
        raise ValueError("Cloth reference normals are antiparallel")
    return twice_area / 2


def _stiffness(value, name):
    """Four finite stiffnesses (11, 22, 12, 66)."""
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} requires four finite stiffnesses (11, 22, 12, 66)") from error
    if result.shape != (4,) or not np.isfinite(result).all():
        raise ValueError(f"{name} requires four finite stiffnesses (11, 22, 12, 66)")
    return result


def _damping(item, label):
    """The relaxation times of the membrane and the bending [s] and the normal and tangential drag [kg/m^3]."""
    values = []
    for name, count in (("membrane_damping", 1), ("bending_damping", 1), ("air_drag", 2)):
        value = getattr(item, name)
        try:
            numbers = np.asarray(value, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            numbers = np.empty(0)
        if len(numbers) != count or np.ndim(value) != count - 1 or not np.isfinite(numbers).all() or min(numbers) < 0:
            wanted = "one finite nonnegative time [s]" if count == 1 else "two finite nonnegative numbers [kg/m^3]"
            raise ValueError(f"{label} {name} requires {wanted}, got {value!r}")
        values.extend(numbers)
    return np.asarray(values)


def orthotropic_membrane(stiffness, name):
    """Split (C11, C22, C12, C66) into the isotropic ``(mu, lambda)`` and the added ``(warp, weft, shear)``.

    The isotropic part takes C12 and as much shear as both directions allow, so the added stiffnesses are
    nonnegative and vanish for an isotropic sheet: its energy stays bounded below at any strain.
    """
    c11, c22, c12, c66 = stiffness
    smaller = min(c11, c22)
    mu = min(c66, (smaller - c12) / 2)
    if mu <= 0 or c12 <= -mu:
        reason = "" if c66 <= 0 or c11 <= 0 or c11 * c22 <= c12 * c12 else "; the matrix is positive definite, but "
        reason += "the large-strain energy does not support it" if reason else ""
        raise ValueError(
            f"{name} requires C66 > 0, C12 < min(C11, C22) and C12 > -min(C66, (min(C11, C22) - C12) / 2){reason}"
        )
    # An isotropic sheet given by four numbers has added stiffnesses of their rounding, which may be negative.
    added = np.array([c11 - c12 - 2 * mu, c22 - c12 - 2 * mu, c66 - mu])
    return np.array([mu, c12]), np.maximum(added, 0.0)


def orthotropic_bending(stiffness, name):
    """Split (B11, B22, B12, B66) into the isotropic ``(alpha, beta)`` and the added ``(warp, weft)``, of any sign."""
    b11, b22, b12, b66 = stiffness
    if b11 <= 0 or b66 <= 0 or b11 * b22 <= b12 * b12:
        raise ValueError(f"{name} requires B11 > 0, B66 > 0 and B11 * B22 > B12^2")
    return np.array([b12, 2 * b66]), np.array([b11 - b12 - 2 * b66, b22 - b12 - 2 * b66])


def _warp_directions(value, faces, positions, name):
    """One unit warp direction per triangle, in its rest plane."""
    try:
        warp = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} requires one 3D direction, or one per triangle") from error
    if warp.shape == (3,):
        warp = np.broadcast_to(warp, (len(faces), 3))
    if warp.shape != (len(faces), 3) or not np.isfinite(warp).all():
        raise ValueError(f"{name} requires one finite 3D direction, or one per triangle ({len(faces)})")
    xyz = positions[faces]
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    length = np.linalg.norm(warp, axis=1)
    inside = warp - np.sum(warp * normal, axis=1)[:, None] * normal
    size = np.linalg.norm(inside, axis=1)
    bad = np.flatnonzero(~(size > 1e-3 * length))
    if bad.size:
        raise ValueError(f"{name} is zero or normal to the sheet at triangle {bad[0]} of triangle_ids")
    return inside / size[:, None]


def _rest_shape(value, ids, positions, name):
    """All positions, with those of the vertices ``ids`` taken from ``value``."""
    try:
        rest = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} requires one 3D position per vertex of the sheet") from error
    if rest.shape != (len(ids), 3) or not np.isfinite(rest).all():
        raise ValueError(f"{name} requires one finite 3D position for each of the {len(ids)} vertices of the sheet")
    result = positions.copy()
    result[ids] = rest
    return result


class _MaterialInputs:
    """Validate once and freeze all material-owned Model data without device work."""

    def __init__(self, model, cloth_inputs=(), cable_inputs=()):
        self.cloth, self.cable = [], []
        # Per cable, interior vertices whose rest curvature is rounding of a straight shape; outside the identity.
        self.cable_straight = []
        self.theta_count = 0
        stored = model.particle_q.numpy()
        positions = stored.astype(np.float64)
        # Unit roundoff of the stored rest positions (Model positions are float32; integer test data is exact).
        roundoff = np.finfo(stored.dtype).eps / 2 if np.issubdtype(stored.dtype, np.floating) else 0.0
        inv_mass, masses = model.particle_inv_mass.numpy(), model.particle_mass.numpy()
        worlds = model.particle_world.numpy()
        flags = model.particle_flags.numpy()
        occupied = set() if model.tet_indices is None else set(model.tet_indices.numpy().ravel())
        triangles = np.empty((0, 3), dtype=np.int32) if model.tri_indices is None else model.tri_indices.numpy()

        def common(ids, mass, rest=positions):
            if occupied.intersection(ids):
                raise ValueError("Tet, cloth and cable particle ownership must be disjoint")
            occupied.update(ids)
            if not np.isfinite(positions[ids]).all():
                raise ValueError("Material reference positions must be finite")
            world = worlds[ids]
            if len(np.unique(world)) != 1 or world[0] < -1 or world[0] >= model.world_count:
                raise ValueError("A material object must belong to one valid world")
            dynamic = (inv_mass[ids] > 0) & ((flags[ids] & int(ParticleFlags.ACTIVE)) != 0)
            if not np.isin(flags[ids], [0, int(ParticleFlags.ACTIVE)]).all():
                raise ValueError("Material particles require supported non-proxy flags")
            if (
                not np.isfinite(inv_mass[ids]).all()
                or np.any(inv_mass[ids] < 0)
                or not np.isfinite(masses[ids]).all()
                or np.any(masses[ids] < 0)
                or not np.isfinite(mass).all()
                or np.any(mass <= 0)
                or not np.allclose(masses[ids][dynamic], mass[dynamic], rtol=5e-6, atol=0)
                or not np.allclose(inv_mass[ids][dynamic] * masses[ids][dynamic], 1, rtol=5e-6, atol=0)
            ):
                raise ValueError("Dynamic particle mass must match material reference lumped mass")
            if model.spring_indices is not None:
                spring_ids = model.spring_indices.numpy()
                selected = np.any(np.isin(spring_ids, ids), axis=1)
                for name in ("spring_stiffness", "spring_damping"):
                    if np.any(getattr(model, name).numpy()[selected] != 0):
                        raise ValueError("Material particles cannot carry native spring forces")
            if model.edge_indices is not None:
                native_edges = model.edge_indices.numpy()
                selected = np.any(np.isin(native_edges, ids), axis=1)
                if np.any(model.edge_bending_properties.numpy()[selected] != 0):
                    raise ValueError("Material native hinge stiffness and damping must be zero")
            return {
                "particle_ids": ids,
                "positions": rest[ids],
                "mass": mass,
                "fixed": ~dynamic,
                "world": world[0],
            }

        for item in cloth_inputs:
            if not isinstance(item, ClothInput):
                raise ValueError("cloth_inputs requires SolverMonolithic.ClothInput objects")
            face_ids = _ids(item.triangle_ids, len(triangles), "triangle_ids")
            faces = triangles[face_ids]
            if faces.shape != (len(face_ids), 3) or np.any(faces < 0) or np.any(faces >= len(positions)):
                raise ValueError("Invalid cloth triangle vertices")
            label = f"cloth_inputs[{len(self.cloth)}]"
            rest = positions
            if item.rest_positions is not None:
                rest = _rest_shape(item.rest_positions, np.unique(faces), positions, f"{label} rest_positions")
            stencils, areas = _shell_adjacency(faces, rest)
            orthotropic = {}
            if item.membrane_stiffness is not None:
                orthotropic["membrane_stiffness"] = _stiffness(item.membrane_stiffness, f"{label} membrane_stiffness")
            size = np.shape(item.bending)
            if size not in ((2,), (4,)):
                raise ValueError(f"{label} bending requires (alpha, beta) or (B11, B22, B12, B66), not shape {size}")
            if size == (4,):
                orthotropic["orthotropic_bending"] = _stiffness(item.bending, f"{label} bending")
                bending, bending_added = orthotropic_bending(orthotropic["orthotropic_bending"], f"{label} bending")
            else:
                bending, bending_added = np.asarray(item.bending, dtype=float), np.zeros(2)
                if not np.isfinite(bending).all() or bending[1] <= 0 or bending[0] <= -bending[1] / 2:
                    raise ValueError(f"{label} bending requires beta > 0 and alpha > -beta/2")
            if orthotropic and item.warp is None:
                raise ValueError(f"{label} has orthotropic stiffnesses without a warp direction")
            if not orthotropic and item.warp is not None:
                raise ValueError(f"{label} has a warp direction but neither response is orthotropic")
            thickness = _positive(item.thickness, "thickness")
            density = _positive(item.surface_density, "surface_density")
            material = model.tri_materials.numpy()[face_ids].astype(float)
            membrane_added = np.zeros(3)
            if item.membrane_stiffness is not None:
                if np.any(material[:, :2] != 0):
                    raise ValueError(f"{label} membrane_stiffness needs zero tri_ke and tri_ka on its Model triangles")
                base, membrane_added = orthotropic_membrane(
                    orthotropic["membrane_stiffness"], f"{label} membrane_stiffness"
                )
                material[:, :2] = base
            if (
                material.shape != (len(faces), 5)
                or not np.isfinite(material).all()
                or np.any(material[:, 0] <= 0)
                or np.any(material[:, 1] <= -material[:, 0])
                or np.any(material[:, 2:] != 0)
                or np.any(model.tri_activations.numpy()[face_ids] != 0)
            ):
                raise ValueError(
                    "Cloth requires valid membrane coefficients and zero native damping/drag/lift/activation"
                )
            ids, local = np.unique(faces, return_inverse=True)
            mass = np.zeros(len(ids))
            np.add.at(mass, local.ravel(), np.repeat(areas * density / 3, 3))
            fields = common(ids, mass, rest)
            fields.update(
                triangle_ids=face_ids,
                triangles=faces,
                stencils=stencils,
                areas=areas,
                membrane=material[:, :2],
                bending=bending,
                thickness=thickness,
                surface_density=density,
            )
            # Only given data join the frozen fields, so existing inputs keep their identity.
            if orthotropic:
                fields.update(
                    orthotropic,
                    warp=_warp_directions(item.warp, faces, rest, f"{label} warp"),
                    added_stiffness=np.r_[membrane_added, bending_added],
                )
            if item.rest_positions is not None:
                fields["start"] = positions[ids]
            damping = _damping(item, label)
            if damping.any():
                fields["damping"] = damping
            mu = input_coefficient(item.friction_coefficient, f"cloth_inputs[{len(self.cloth)}] friction_coefficient")
            if mu is not None:
                fields["friction_coefficient"] = mu
            self.cloth.append(_freeze(fields))

        for item in cable_inputs:
            if not isinstance(item, CableInput):
                raise ValueError("cable_inputs requires SolverMonolithic.CableInput objects")
            ids = _ids(item.particle_ids, len(positions), "particle_ids")
            if len(ids) < 2:
                raise ValueError("Cable requires at least two vertices")
            fields = {name: _positive(getattr(item, name), name) for name in ("EA", "GJ", "radius", "linear_density")}
            bending = np.asarray(item.bending, dtype=float)
            if (
                bending.shape != (2, 2)
                or not np.isfinite(bending).all()
                or not np.array_equal(bending, bending.T)
                or np.linalg.eigvalsh(bending).min() <= 0
            ):
                raise ValueError("Cable bending must be a symmetric positive definite 2x2 tensor")
            theta, director = np.asarray(item.rest_theta, dtype=float), np.asarray(item.rest_director, dtype=float)
            fixed = np.asarray(item.fixed_theta)
            ne = len(ids) - 1
            if theta.shape != (ne,) or not np.isfinite(theta).all() or fixed.shape != (ne,) or fixed.dtype != np.bool_:
                raise ValueError("Cable requires finite per-edge theta and boolean fixed_theta")
            lengths, tangent, kb, twist = _cable_geometry(positions[ids], director)
            d2 = np.cross(tangent, director)
            m1 = np.cos(theta[:, None]) * director + np.sin(theta[:, None]) * d2
            m2 = -np.sin(theta[:, None]) * director + np.cos(theta[:, None]) * d2
            curvature = (
                np.stack((np.sum(kb * (m2[:-1] + m2[1:]), axis=1), -np.sum(kb * (m1[:-1] + m1[1:]), axis=1)), axis=1)
                / 2
            )
            # A straight rest shape stored in rounded positions keeps a curvature within its edges' direction error.
            # The energy keeps it (the stored shape is at rest), but it does not constrain the free common spin.
            # The bound assumes one rounding of each stored coordinate; a shape rounded more than once (local points
            # offset into another world) can exceed it and is then treated as curved, as before.
            tilt = _rounding_tilt(positions[ids], roundoff)
            straight = np.linalg.norm(curvature, axis=1) <= 2 * (tilt[:-1] + tilt[1:])
            straight.setflags(write=False)
            mass = np.zeros(len(ids))
            mass[:-1] += lengths * fields["linear_density"] / 2
            mass[1:] += lengths * fields["linear_density"] / 2
            fields.update(common(ids, mass))
            gauge = np.array_equal(bending, np.eye(2) * bending[0, 0]) and np.all(straight) and not fixed.any()
            # Surface friction and finite quadrature can constrain common spin.
            if np.any(model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_PARTICLES)):
                gauge = False
            eliminated = fixed.copy()
            if gauge:
                eliminated[0] = True
            fields.update(
                bending=bending,
                rest_theta=theta,
                rest_director=director,
                fixed_theta=fixed,
                rest_lengths=lengths,
                rest_curvature=curvature,
                rest_twist=np.diff(theta) + twist,
                ref_twist=twist,
                free_theta=np.flatnonzero(~eliminated).astype(np.int32),
                gauge=gauge,
                theta_offset=self.theta_count,
                length_scale=np.median(lengths),
            )
            mu = input_coefficient(item.friction_coefficient, f"cable_inputs[{len(self.cable)}] friction_coefficient")
            if mu is not None:
                fields["friction_coefficient"] = mu
            self.theta_count += ne
            self.cable.append(_freeze(fields))
            self.cable_straight.append(straight)
        self.cloth, self.cable = tuple(self.cloth), tuple(self.cable)
        self.cable_straight = tuple(self.cable_straight)
        digest = hashlib.sha256()
        for kind, objects in (("cloth", self.cloth), ("cable", self.cable)):
            for index, fields in enumerate(objects):
                for name, value in sorted(fields.items()):
                    digest.update(f"{kind}/{index}/{name}/{value.dtype.str}/{value.shape}:".encode())
                    digest.update(value.tobytes())
        self.identity = digest.hexdigest()
