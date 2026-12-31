# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Refuse a step after a Model value that the cloth took at construction has changed."""

import numpy as np
import warp as wp

from . import state_checks

#: The Model arrays the cloth inputs are read from or checked against, in the order of the status slots.
NAMES = ("tri_materials", "edge_bending_properties", "particle_mass", "particle_inv_mass", "particle_flags")


class ClothModelValues:
    """The entries of ``NAMES`` that belong to a cloth, as they were when the solver was built.

    The solver keeps its own copies of the materials, the masses and which vertices are free, so a later change of the
    Model would have no effect and the step would still report success."""

    def __init__(self, model, cloths):
        particles = np.unique(np.concatenate([obj["particle_ids"] for obj in cloths]))
        faces = np.concatenate([obj["triangle_ids"] for obj in cloths])
        edges = np.empty(0, dtype=np.int32)
        if model.edge_indices is not None and model.edge_indices.size:
            edges = np.flatnonzero(np.isin(model.edge_indices.numpy(), particles).any(axis=1))
        device = model.device
        self._ids = [wp.array(ids, dtype=int, device=device) for ids in (faces, edges, particles)]
        self._values = [wp.clone(self._array(model, name)) for name in NAMES]
        self._status = wp.zeros(len(NAMES), dtype=int, device=device)

    @staticmethod
    def _array(model, name):
        array = getattr(model, name)
        if array is None:
            array = wp.zeros((0, 2), dtype=float, device=model.device)
        return array

    def check(self, model, checks):
        """Compare the Model with the values at construction, judged with the step's input checks (no read of its
        own)."""
        arrays = [self._array(model, name) for name in NAMES]
        for name, now, then in zip(NAMES, arrays, self._values, strict=True):
            if (now.shape, now.dtype, now.device) != (then.shape, then.dtype, then.device):
                raise ValueError(self._message(name))
        self._status.zero_()
        pairs = [array for pair in zip(arrays, self._values, strict=True) for array in pair]
        wp.launch(
            state_checks.cloth_model_values,
            max(ids.size for ids in self._ids),
            [*self._ids, *pairs, self._status],
            device=model.device,
        )

        def judge(status):
            for name, changed in zip(NAMES, status, strict=True):
                if changed:
                    raise ValueError(self._message(name))

        checks.add(self._status, judge)

    @staticmethod
    def _message(name):
        return (
            f"Model.{name} of a cloth changed after the solver was built; the solver keeps the values it was built "
            "with, so build a new one"
        )
