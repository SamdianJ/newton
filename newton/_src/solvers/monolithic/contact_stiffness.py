# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact stiffness of single sides and pairs of the coupled contact.

``contact_stiffness`` is one number [Pa/m] for every contact, or a table

    {"default": k, "sides": {key: k}, "overrides": [{"pair": (a, b), "stiffness": k}]}

with the side keys of ``contact_friction`` (:meth:`ContactFriction.key`). A pair takes its override, else the
stiffness of the side that has one, else the default. Two sides with different stiffnesses need an override: the
larger, the smaller and the series value are all plausible, so none is assumed. As with friction, every contact
sample is resolved once at construction, and an entry whose side or pair has no sample is an error. Contact between
cloths, cables and tets has a stiffness of its own (``cloth_contact``, ``cable_contact``, ``tet_contact``) and is not
covered.
"""

import hashlib
import math

import numpy as np

OPTION_KEYS = frozenset(("default", "sides", "overrides"))


def stiffness_value(value, what="contact_stiffness"):
    """A finite positive stiffness [Pa/m] as a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{what} must be a finite positive number, got {value!r}")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be a finite positive number, got {value!r}")
    return value


def default_stiffness(option):
    """The stiffness of every contact a table does not name; a plain number is returned as given."""
    if not isinstance(option, dict):
        return option
    unknown = set(option) - OPTION_KEYS
    if unknown:
        raise ValueError(
            f"contact_stiffness has unknown keys {sorted(map(str, unknown))}; allowed: {sorted(OPTION_KEYS)}"
        )
    if "default" not in option:
        raise ValueError("contact_stiffness needs a 'default'")
    return stiffness_value(option["default"], "contact_stiffness default")


class ContactStiffness:
    """Resolve and record the stiffness of every contact sample of a table.

    ``sides`` is the scene's :class:`ContactFriction`, which owns the side keys and the sides of the samples.
    """

    def __init__(self, sides, option):
        self.default = default_stiffness(option)
        self._scene = sides
        self._sides, self._overrides, self._names = {}, {}, {}
        table = option.get("sides", {})
        if not isinstance(table, dict):
            raise ValueError(f"contact_stiffness sides must be a dict, got {type(table).__name__}")
        for name, value in table.items():
            where = f"contact_stiffness sides[{name!r}]"
            key = sides.key(name, where)
            if key in self._sides:
                raise ValueError(f"{where} repeats {self._names[key]}")
            self._sides[key], self._names[key] = stiffness_value(value, where), where
        entries = option.get("overrides", ())
        if not isinstance(entries, (list, tuple)):
            raise ValueError(f"contact_stiffness overrides must be a list of entries, got {type(entries).__name__}")
        for index, entry in enumerate(entries):
            where = f"contact_stiffness overrides[{index}]"
            if not isinstance(entry, dict) or set(entry) != {"pair", "stiffness"}:
                raise ValueError(f"{where} must be {{'pair': (a, b), 'stiffness': value}}")
            pair = entry["pair"]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"{where}: pair must be two keys, got {pair!r}")
            a, b = (sides.key(name, where) for name in pair)
            if a == b:
                raise ValueError(f"{where}: a side cannot be paired with itself ({pair!r})")
            if a[0] != "shape" and b[0] != "shape":
                raise ValueError(
                    f"{where}: one side must be a shape; contact between deformables has its own stiffness"
                )
            key = frozenset((a, b))
            if key in self._overrides:
                raise ValueError(f"{where}: the pair {pair!r} repeats {self._names[key]}")
            self._overrides[key], self._names[key] = stiffness_value(entry["stiffness"], where), where
        self.used = set()

    def _side(self, key):
        """The entry of a side: a tet body's own, else the ``"tet"`` one."""
        for name in (key, ("tet",)) if key[0] == "tet" else (key,):
            if name in self._sides:
                return name
        return None

    def pair(self, a, b):
        """Stiffness [Pa/m] of contact between the sides ``a`` and ``b``."""
        found = {name for name in (self._side(a), self._side(b)) if name is not None}
        general = tuple(("tet",) if key[0] == "tet" else key for key in (a, b))
        reached = [key for key in (frozenset((a, b)), frozenset(general)) if key in self._overrides]
        # Every entry these sides reach counts as used, also one that a more specific entry overrides.
        self.used.update(found, reached, (name for name in general if name in self._sides))
        if reached:
            return self._overrides[reached[0]]
        values = {self._sides[name] for name in found}
        if len(values) > 1:
            first, second = (self._names[self._side(k)] for k in (a, b))
            raise ValueError(
                f"{first} and {second} differ ({self._sides[self._side(a)]!r}, {self._sides[self._side(b)]!r}) and "
                "there are contact samples between them; give the pair an entry in contact_stiffness overrides"
            )
        return values.pop() if values else self.default

    def samples(self, sources, targets, faces, cable_edges=None):
        """Stiffness of each contact sample (:meth:`ContactFriction.sample_pairs`)."""
        pairs, inverse = self._scene.sample_pairs(sources, targets, faces, cable_edges)
        return np.array([self.pair(a, b) for a, b in pairs])[inverse] if pairs else np.empty(0)

    def legacy(self, triangles, shapes, keep=None):
        """Stiffness of each legacy tet sample (:meth:`ContactFriction.legacy_values`)."""
        return self._scene.legacy_values(triangles, shapes, self.pair, keep)

    def check_used(self):
        """Every entry must reach a contact sample of the scene."""
        for key, where in self._names.items():
            if key not in self.used:
                raise ValueError(f"{where} matches no contact sample of this scene (filtered pair or wrong key)")

    def identity(self, samples):
        """Digest of the default and the resolved stiffnesses."""
        digest = hashlib.sha256(f"{self.default!r}/".encode())
        digest.update(np.ascontiguousarray(samples, dtype=np.float64).tobytes())
        return np.frombuffer(digest.digest(), dtype=np.uint8)
