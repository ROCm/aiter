# SPDX-License-Identifier: MIT
"""gfx950 IOD scheduling and GUI W13 addressing shared by FlyDSL readers."""

import flydsl.expr as fx

from ..moe_iod import RUNTIME_XCC


def iod_side(linear, rotation):
    """Choose a side once at tile dispatch, never inside the K loop."""
    if rotation == RUNTIME_XCC:
        from .communication_ops_utils import hw_xcc_id

        return (hw_xcc_id() >> fx.Int32(2)) & fx.Int32(1)
    return ((fx.Int32(linear) + fx.Int32(rotation)) >> fx.Int32(2)) & fx.Int32(1)


def panel_base(col, panel_k):
    """Pair number of the first K step, for 28 steps per logical column."""
    c = fx.Uint32(col)
    if panel_k == 8:
        return fx.Int32((c >> 3) * 224 + (c & 7) * 8)
    return fx.Int32((c >> 3) * 224 + (c & 3) * 8 + (c & 4))


def wave_k4_base(col, wave):
    """First pair for this wave. Seven K groups, eight pairs apart."""
    c = fx.Uint32(col)
    return fx.Int32((c >> 1) * 56 + fx.Uint32(wave) * 2 + (c & 1))


def scale_dw(group, intra, mask):
    """Recover the dword address of one shuffled scale in a 14 KiB tile."""
    start = (fx.Uint32(group) >> 1) * 3584
    logical = start + fx.Uint32(intra)
    pair = logical >> 11
    bit = pair - (start >> 11) + 28
    side = (fx.Uint32(mask) >> bit) & 1
    return fx.Int32(pair * 4096 + side * 2048 + (logical & 2047))


def strip_pair(pair, count, cols, strip):
    """Transpose full strips only; the partial strip keeps its original order."""
    p = fx.Uint32(pair)
    span = cols * strip
    start = (p // span) * span
    pos = p - start
    alt = start + (pos % strip) * cols + pos // strip
    return fx.Int32((start + span <= fx.Uint32(count)).select(alt, p))
