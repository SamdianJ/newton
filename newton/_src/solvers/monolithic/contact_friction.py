# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-shape and per-pair friction coefficients of the coupled contact.

Every contact side has three coefficients: ``mu`` (dimensionless), ``mu_torsional`` and ``mu_rolling`` (m).
A shape takes them from the Model's ``shape_material_*`` arrays (``source="model"``) or uses the global
``friction_coefficient`` with no angular friction of its own (``source="global"``, the default; an override can
still give a pair angular friction). Cloth and cable inputs use
their own ``friction_coefficient`` or the global one; every tet body uses the option's one ``tet`` entry or the
global one (tet-tet contact is frictionless and not resolved here); deformable inputs have no angular friction.
A pair uses its override when one is given, otherwise the combination rule applied to its two sides. Overrides
name a tet side as ``"tet"`` (every tet body) or ``("tet", i)`` (tet body ``i``, numbered by its smallest
particle id like the tet actors); a body's own override wins over a ``"tet"`` override of the same shape. Contact
samples and point-cloud pairs never change their sides, so every coefficient is resolved once at construction;
changing ``Model.shape_material_mu`` or an input afterwards needs a new solver (like every Model input, runtime
changes are not checked).
"""

import hashlib
import math
import warnings

import numpy as np

from .self_collision import _short

FIELDS = ("mu", "mu_torsional", "mu_rolling")
COMBINE = {
    "max": np.maximum,
    "min": np.minimum,
    "mean": lambda a, b: 0.5 * (a + b),
    "geometric": lambda a, b: np.sqrt(a * b),
}
OPTION_KEYS = frozenset(("source", "combine", "tet", "overrides"))
# Model material fields the coupled contact does not read, with the ModelBuilder defaults (P9f D4).
UNREAD_DEFAULTS = (
    ("shape_material_ke", 2.5e3),
    ("shape_material_kd", 100.0),
    ("shape_material_kf", 1000.0),
    ("shape_material_ka", 0.0),
    ("shape_material_restitution", 0.0),
    ("shape_material_kh", 1.0e10),
    ("shape_gap", 0.1),
)


def _coefficient(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{what} must be a finite nonnegative number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{what} must be a finite nonnegative number, got {value!r}")
    return value


def input_coefficient(value, what):
    """Validate a deformable input's ``friction_coefficient`` (``None`` means the global coefficient)."""
    return None if value is None else _coefficient(value, what)


class ContactFriction:
    """Resolve and record the friction coefficient of every contact side and pair."""

    def __init__(self, model, option, *, materials, global_mu, face_tet=None, tet_count=0):
        option = {} if option is None else option
        if not isinstance(option, dict):
            raise ValueError(f"contact_friction must be a dict, got {type(option).__name__}")
        unknown = set(option) - OPTION_KEYS
        if unknown:
            raise ValueError(f"contact_friction has unknown keys {sorted(unknown)}; allowed: {sorted(OPTION_KEYS)}")
        self.source = option.get("source", "global")
        if self.source not in ("global", "model"):
            raise ValueError(f"contact_friction source must be 'global' or 'model', got {self.source!r}")
        self.combine = option.get("combine", "max")
        if self.combine not in COMBINE:
            raise ValueError(f"contact_friction combine must be one of {sorted(COMBINE)}, got {self.combine!r}")
        self.global_mu = _coefficient(global_mu, "friction_coefficient")
        self._labels = list(model.shape_label)
        self._shape_count = int(model.shape_count)
        self._cloth = () if materials is None else materials.cloth
        self._cable = () if materials is None else materials.cable
        # Tet number of each Model triangle (-1 for a face of no tet body), the actors' face_tet.
        self._tet_count = int(tet_count)
        self._face_tet = np.asarray(() if face_tet is None else face_tet, dtype=np.int64)
        numbers = self._face_tet
        if self._tet_count < 0 or (numbers.size and (numbers.min() < -1 or numbers.max() >= self._tet_count)):
            raise ValueError(f"Tet face numbers in [-1, {self._tet_count}) expected for {self._tet_count} tet bodies")
        self._has_tet = self._tet_count > 0
        # Side coefficients: shapes as an array, deformable inputs by key.
        if self.source == "model":
            shapes = np.zeros((self._shape_count, 3))
            for column, name in enumerate(
                ("shape_material_mu", "shape_material_mu_torsional", "shape_material_mu_rolling")
            ):
                values = getattr(model, name)
                if self._shape_count and values is None:
                    raise ValueError(f"contact_friction source 'model' needs Model.{name}")
                if self._shape_count:
                    shapes[:, column] = values.numpy().astype(np.float64)
            bad = np.flatnonzero(~np.isfinite(shapes).all(axis=1) | (shapes < 0).any(axis=1))
            if bad.size:
                i = int(bad[0])
                raise ValueError(
                    f"contact_friction source 'model': shape {i} ({self._labels[i]!r}) has friction coefficients "
                    f"{shapes[i].tolist()}; they must be finite and nonnegative"
                )
            self._warn_unread(model)
        else:
            shapes = np.zeros((self._shape_count, 3))
            shapes[:, 0] = self.global_mu
        self._shapes = shapes
        self._sides = {}
        for kind, inputs in (("cloth", self._cloth), ("cable", self._cable)):
            for i, fields in enumerate(inputs):
                mu = fields.get("friction_coefficient")
                self._sides[(kind, i)] = np.array([self.global_mu if mu is None else float(mu), 0.0, 0.0])
        tet = option.get("tet")
        if tet is not None:
            if not self._has_tet:
                raise ValueError("contact_friction tet is given but the scene has no tet")
            if not isinstance(tet, dict) or set(tet) - {"mu"} or "mu" not in tet:
                raise ValueError(f"contact_friction tet must be {{'mu': value}}, got {tet!r}")
        tet_mu = self.global_mu if tet is None else _coefficient(tet["mu"], "contact_friction tet mu")
        self._sides[("tet",)] = np.array([tet_mu, 0.0, 0.0])
        self._overrides, self._entries = {}, []
        overrides = option.get("overrides", ())
        if not isinstance(overrides, (list, tuple)):
            raise ValueError(f"contact_friction overrides must be a list of entries, got {type(overrides).__name__}")
        for index, entry in enumerate(overrides):
            self._add_override(index, entry)
        self.used = set()
        self.enabled = bool(option) or any(
            fields.get("friction_coefficient") is not None for fields in (*self._cloth, *self._cable)
        )

    # -- keys -----------------------------------------------------------------------------------------------
    def key(self, value, where):
        """The side key of a shape index or label, ``('cloth', i)``, ``('cable', i)``, ``'tet'`` or ``('tet', i)``."""
        if isinstance(value, bool):
            raise ValueError(f"{where}: key {value!r} is not a shape index, label or input reference")
        if isinstance(value, (int, np.integer)):
            if not 0 <= int(value) < self._shape_count:
                raise ValueError(f"{where}: shape index {int(value)} is outside [0, {self._shape_count})")
            return ("shape", int(value))
        if isinstance(value, str):
            matches = [i for i, full in enumerate(self._labels) if value in (full, _short(full))]
            if value == "tet":
                if matches:
                    raise ValueError(f"{where}: 'tet' is also a shape label; give that shape by index")
                if not self._has_tet:
                    raise ValueError(f"{where}: 'tet' given but the scene has no tet")
                return ("tet",)
            if len(matches) != 1:
                reason = "no shape" if not matches else f"{len(matches)} shapes"
                raise ValueError(f"{where}: shape label {value!r} matches {reason}; labels must be unique")
            return ("shape", matches[0])
        if isinstance(value, (list, tuple)) and len(value) == 2 and value[0] == "tet":
            i = value[1]
            if not self._has_tet:
                raise ValueError(f"{where}: tet body {i!r} given but the scene has no tet")
            if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= int(i) < self._tet_count:
                raise ValueError(f"{where}: tet body {i!r} is outside [0, {self._tet_count})")
            return ("tet", int(i))
        if isinstance(value, (list, tuple)) and len(value) == 2 and value[0] in ("cloth", "cable"):
            kind, i = value
            inputs = self._cloth if kind == "cloth" else self._cable
            if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= int(i) < len(inputs):
                raise ValueError(f"{where}: {kind} input {i!r} is outside [0, {len(inputs)})")
            return (kind, int(i))
        raise ValueError(
            f"{where}: key {value!r} is not a shape index, shape label, ('cloth', i), ('cable', i), 'tet' or ('tet', i)"
        )

    def _add_override(self, index, entry):
        where = f"contact_friction overrides[{index}]"
        if not isinstance(entry, dict) or "pair" not in entry or "mu" not in entry or set(entry) - {"pair", *FIELDS}:
            raise ValueError(f"{where} must be {{'pair': (a, b), 'mu': value[, 'mu_torsional', 'mu_rolling']}}")
        pair = entry["pair"]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{where}: pair must be two keys, got {pair!r}")
        a, b = self.key(pair[0], where), self.key(pair[1], where)
        if a[0] == "tet" and b[0] == "tet":
            raise ValueError(
                f"{where}: contact between tet bodies (tet_contact) is frictionless; the tet sides cover only "
                "tet-shape contact"
            )
        if a == b:
            raise ValueError(f"{where}: a side cannot be paired with itself ({pair!r})")
        if a[0] == "cable" and b[0] == "cable":
            raise ValueError(f"{where}: cable-cable friction uses cable_contact['friction_coefficient']")
        key = frozenset((a, b))
        if key in self._overrides:
            raise ValueError(f"{where}: the pair {pair!r} repeats overrides[{self._overrides[key][1]}]")
        values = [None if name not in entry else _coefficient(entry[name], f"{where} {name}") for name in FIELDS]
        self._overrides[key] = (values, index)
        self._entries.append((index, pair))

    @property
    def angular(self):
        """Whether any shape side or override carries torsional or rolling friction (only rigid and link pairs can)."""
        overrides = (v for values, _index in self._overrides.values() for v in values[1:])
        return bool(np.any(self._shapes[:, 1:] > 0)) or any(v is not None and v > 0 for v in overrides)

    # -- resolution -----------------------------------------------------------------------------------------
    def side(self, key):
        if key[0] == "shape":
            return self._shapes[key[1]]
        # Every tet body has the one "tet" coefficient; ("tet", i) differs only through overrides.
        return self._sides[("tet",) if key[0] == "tet" else key]

    def pair(self, a, b, *, reachable=True):
        """Coefficients ``(mu, mu_torsional, mu_rolling)`` of the pair of sides ``a`` and ``b``.

        Only a ``reachable`` pair (one the scene can form) counts as a use of its override.
        """
        combined = COMBINE[self.combine](self.side(a), self.side(b)) if a != b else self.side(a).copy()
        override = self._overrides.get(frozenset((a, b)))
        general = tuple(("tet",) if key[0] == "tet" else key for key in (a, b))
        if override is None and general != (a, b):
            # Tet body i without an override of its own takes the "tet" override of the pair.
            override = self._overrides.get(frozenset(general))
        if override is None:
            return combined
        if reachable:
            self.used.add(override[1])
        return np.array([c if v is None else v for v, c in zip(override[0], combined, strict=True)])

    def sample_mu(self, sources, targets, faces, cable_edges=None):
        """Friction coefficient of each contact sample, see :meth:`sample_pairs`."""
        pairs, inverse = self.sample_pairs(sources, targets, faces, cable_edges)
        return np.array([self.pair(a, b)[0] for a, b in pairs])[inverse] if pairs else np.empty(0)

    def sample_pairs(self, sources, targets, faces, cable_edges=None):
        """The distinct pairs of side keys of the contact samples and the pair number of each sample.

        Source -1 is a tet (its face is a Model triangle, numbered by tet body), -2 cloth (global triangle), -3 cable
        (edge)."""
        sources, targets, faces = (np.asarray(a, dtype=np.int64) for a in (sources, targets, faces))
        if not len(sources):
            return [], np.empty(0, dtype=np.int64)
        # Producers validate these; a changed producer must fail here instead of resolving another side.
        bad = np.flatnonzero(
            (sources >= self._shape_count) | (sources < -3) | (targets < 0) | (targets >= self._shape_count)
        )
        if bad.size:
            n = int(bad[0])
            raise ValueError(
                f"Contact sample {n} has source {int(sources[n])} and target {int(targets[n])}; "
                f"shapes are [0, {self._shape_count}) and sources -1, -2, -3"
            )
        deformable = sources <= -2
        if np.any(faces[deformable] < 0):
            n = int(np.flatnonzero(deformable & (faces < 0))[0])
            raise ValueError(f"Contact sample {n} has a negative face {int(faces[n])}")
        if np.any(sources == -3) and cable_edges is None:
            raise ValueError("Cable contact samples need their cable edge table")
        # One side id per sample: shapes keep their index, then tet bodies (one shared "tet" side without a tet body:
        # fixed Model triangles), cloth inputs and cable inputs follow.
        n_shapes, n_tet, n_cloth = self._shape_count, max(self._tet_count, 1), len(self._cloth)
        side = np.full(len(sources), -1, dtype=np.int64)
        side[sources >= 0] = sources[sources >= 0]
        tet = sources == -1
        if tet.any():
            side[tet] = n_shapes + self._tet_body(faces[tet], np.flatnonzero(tet))
        cloth = sources == -2
        if cloth.any():
            owner = np.full(int(faces[cloth].max()) + 1, -1, dtype=np.int64)
            for i, fields in enumerate(self._cloth):
                ids = np.asarray(fields["triangle_ids"], dtype=np.int64)
                owner[ids[ids < len(owner)]] = i
            if np.any(owner[faces[cloth]] < 0):
                n = int(np.flatnonzero(cloth)[np.flatnonzero(owner[faces[cloth]] < 0)[0]])
                raise ValueError(f"Contact sample {n}: triangle {int(faces[n])} belongs to no cloth input")
            side[cloth] = n_shapes + n_tet + owner[faces[cloth]]
        cable = sources == -3
        if cable.any():
            edges = np.asarray(cable_edges, dtype=np.int64).reshape(-1, 3)
            if np.any(faces[cable] >= len(edges)):
                n = int(np.flatnonzero(cable & (faces >= len(edges)))[0])
                raise ValueError(f"Contact sample {n}: cable edge {int(faces[n])} is outside the {len(edges)} edges")
            particles = edges[faces[cable], 0]
            owner = np.full(int(particles.max()) + 1, -1, dtype=np.int64)
            for i, fields in enumerate(self._cable):
                ids = np.asarray(fields["particle_ids"], dtype=np.int64)
                owner[ids[ids < len(owner)]] = i
            if np.any(owner[particles] < 0):
                n = int(np.flatnonzero(cable)[np.flatnonzero(owner[particles] < 0)[0]])
                raise ValueError(f"Contact sample {n}: cable edge {int(faces[n])} belongs to no cable input")
            side[cable] = n_shapes + n_tet + n_cloth + owner[particles]

        def key(index):
            if index < n_shapes:
                return ("shape", int(index))
            if index < n_shapes + n_tet:
                return ("tet", int(index - n_shapes)) if self._tet_count else ("tet",)
            if index < n_shapes + n_tet + n_cloth:
                return ("cloth", int(index - n_shapes - n_tet))
            return ("cable", int(index - n_shapes - n_tet - n_cloth))

        pairs, inverse = np.unique(np.stack((side, targets), axis=1), axis=0, return_inverse=True)
        return [(key(a), ("shape", int(t))) for a, t in pairs], inverse.reshape(-1)

    def _tet_body(self, faces, samples):
        """Tet body of each tet sample's Model triangle; a face of no tet body fails with its sample. Without any tet
        body (fixed Model triangles) every such sample takes body 0, the shared "tet" side."""
        faces = np.asarray(faces, dtype=np.int64)
        if not self._tet_count:
            return np.zeros(len(faces), dtype=np.int64)
        outside = (faces < 0) | (faces >= len(self._face_tet))
        bodies = np.full(len(faces), -1, dtype=np.int64)
        bodies[~outside] = self._face_tet[faces[~outside]]
        if np.any(bodies < 0):
            n = int(np.flatnonzero(bodies < 0)[0])
            raise ValueError(f"Contact sample {int(samples[n])}: triangle {int(faces[n])} belongs to no tet body")
        return bodies

    def legacy_mu(self, triangles, shapes, keep=None):
        """Friction coefficient of each legacy tet sample, see :meth:`legacy_values`."""
        return self.legacy_values(triangles, shapes, lambda a, b: self.pair(a, b)[0], keep)

    def legacy_values(self, triangles, shapes, pair, keep=None):
        """``pair(tet side, shape side)`` of each legacy tet sample, in the legacy table's order: each of the
        ``triangles`` (Model triangle ids), its three quadrature slots, then every target of ``shapes``. ``keep``
        marks the samples that exist; pairs without any are not resolved."""
        shapes = np.asarray(shapes, dtype=np.int64)
        triangles = np.asarray(triangles, dtype=np.int64)
        bodies = self._tet_body(triangles, np.arange(len(triangles)) * 3 * len(shapes))
        sides = [("tet", k) for k in range(self._tet_count)] or [("tet",)]
        met = np.ones((len(sides), len(shapes)), dtype=bool)
        if keep is not None:
            existing = keep.reshape(len(triangles), 3, len(shapes)).any(axis=1)
            met = np.array([existing[bodies == side].any(axis=0) for side in range(len(sides))])
        table = np.array(
            [
                [pair(side, ("shape", int(s))) if met[i, j] else 0.0 for j, s in enumerate(shapes)]
                for i, side in enumerate(sides)
            ]
        ).reshape(len(sides), len(shapes))
        values = np.repeat(table[bodies], 3, axis=0).reshape(-1)
        return values if keep is None else values[keep]

    def cloth_table(self, *, inter=True):
        """Point-cloud friction coefficient of each (cloth input, cloth input) pair, row-major.

        Two different inputs touch only with inter contact on and in compatible worlds (either is -1 or both equal).
        """
        n = len(self._cloth)
        worlds = [int(fields["world"]) for fields in self._cloth]
        table = []
        for i in range(n):
            for j in range(n):
                reachable = i == j or (inter and (worlds[i] == -1 or worlds[j] == -1 or worlds[i] == worlds[j]))
                table.append(self.pair(("cloth", i), ("cloth", j), reachable=reachable)[0])
        return np.array(table)

    def check_overrides(self):
        """Every override must reach a contact sample or a point-cloud pair of the scene."""
        for index, pair in self._entries:
            if index not in self.used:
                raise ValueError(
                    f"contact_friction overrides[{index}] {pair!r} matches no contact sample or point-cloud pair "
                    "of this scene (static pair, filtered pair or wrong key)"
                )

    def identity(self, sample_mu, cloth_table=None):
        """Digest of the settings and the resolved coefficients; only enabled scenes carry it."""
        digest = hashlib.sha256()
        digest.update(f"{self.source}/{self.combine}/{self.global_mu!r}".encode())
        digest.update(np.ascontiguousarray(self._shapes, dtype=np.float64).tobytes())
        for key in sorted(self._sides):
            digest.update(f"{key}:".encode() + self._sides[key].tobytes())
        for key, (values, index) in sorted(self._overrides.items(), key=lambda item: item[1][1]):
            digest.update(f"{sorted(key)}/{values}/{index}".encode())
        digest.update(np.ascontiguousarray(sample_mu, dtype=np.float64).tobytes())
        if cloth_table is not None:
            digest.update(np.ascontiguousarray(cloth_table, dtype=np.float64).tobytes())
        return np.frombuffer(digest.digest(), dtype=np.uint8)

    def _warn_unread(self, model):
        changed = []
        for name, default in UNREAD_DEFAULTS:
            values = getattr(model, name, None)
            if values is None or not self._shape_count:
                continue
            count = int(np.count_nonzero(values.numpy() != np.float32(default)))
            if count:
                changed.append(f"{name} ({count} shapes)")
        if changed:
            # The warnings module's default filter shows a message once per text and calling line per process.
            warnings.warn(
                "contact_friction source 'model' reads only shape_material_mu, shape_material_mu_torsional and "
                "shape_material_mu_rolling; these Model fields differ from the ModelBuilder defaults and are "
                f"ignored by SolverMonolithic: {', '.join(changed)}",
                UserWarning,
                stacklevel=4,
            )
