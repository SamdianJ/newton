# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Scalar rows of the dynamic tet particles of a layout whose worlds each hold their own tet rows.

Dynamic particles are numbered world by world, ``P`` in every world, and each
world holds its ``3 * P`` tet rows at the same place among its own rows. A
row is the layout's tet offset plus the particle's scalar plus the world's
share of ``gap`` rows, the rows of a world that are not tet rows. The pair
``(P, gap)`` is :meth:`MonolithicLinearLayout.tet_row_step`; one block of tet
rows is ``(max(particles, 1), 0)``, for which every row is offset plus scalar.
"""

import warp as wp


@wp.func
def particle_row(start: int, particle: int, step: wp.vec2i) -> int:
    """First scalar row of dynamic particle ``particle``."""
    return start + 3 * particle + (particle / step[0]) * step[1]


@wp.func
def scalar_row(start: int, scalar: int, step: wp.vec2i) -> int:
    """Row of scalar ``scalar`` (three per dynamic particle, in particle order)."""
    return start + scalar + (scalar / (3 * step[0])) * step[1]


@wp.func
def row_scalar(start: int, row: int, step: wp.vec2i, scalars: int) -> int:
    """Scalar held by ``row``, or -1 when it is not a tet row of the ``scalars`` scalars."""
    relative = row - start
    if relative < 0:
        return -1
    block = 3 * step[0]
    world = relative / (block + step[1])
    local = relative - world * (block + step[1])
    scalar = world * block + local
    if local >= block or scalar >= scalars:
        return -1
    return scalar
