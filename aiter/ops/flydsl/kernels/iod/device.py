# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device helpers of the kernels that read IOD-placed weights (gfx1250)."""

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.typing import T

#: hwreg(HW_REG_HW_ID2, offset 0, size 6): QUEUE_ID [3:0], PIPE_ID [5:4].
_HW_ID2_QUEUE_PIPE = 24 | (0 << 6) | ((6 - 1) << 11)


def launch_rotation():
    """Rotation c of the running launch: workgroup b is on IOD domain ((b + c) & 7) >= 4.

    The dispatch of a launch starts on the XCC its hardware queue slot selects:
    c = 4 - PIPE_ID - 4 QUEUE_ID mod 8. Domain d runs on home d ^ 1
    (``compact_math.origin_half``). Read from HW_ID2, it is the same for every
    workgroup of a launch.
    """
    # Raw: neither fx nor the ROCDL dialect of the pinned FlyDSL has s_getreg.
    imm = fx.Int32(_HW_ID2_QUEUE_PIPE).ir_value()
    v = fx.Int32(_llvm.call_intrinsic(T.i32, "llvm.amdgcn.s.getreg", [imm], [], []))
    return (fx.Int32(4) - (v >> 4) - (v << 2)) & 7


def loc_sel(c, a, b):
    """``a if c else b`` on traced or Python ints (``iod_locality.domain_tile``,
    ``compact_math``)."""
    if isinstance(c, bool):
        return a if c else b
    return c.select(fx.Int32(a), fx.Int32(b))


def unit_offsets(plan, a, ka):
    """Byte offsets (B, scale) of k-block ``a`` of a column, ``plan`` its
    ``compact_math.column_plan``, in the placed weight and scale."""
    from .compact_math import compact_units, origin_half

    d, q, u = compact_units(plan, a, ka, loc_sel)
    qs = u >> 4
    b_off = (fx.Int64(q) << 15) + fx.Int64(origin_half(q, d) << 14)
    s_off = (fx.Int64(qs) << 15) + fx.Int64(
        (origin_half(qs, d) << 14) + ((u & 15) << 10)
    )
    return b_off, s_off


def _u64(lo, hi):
    return (fx.Int64(lo) & 0xFFFFFFFF) | (fx.Int64(hi) << 32)


def loc1_offsets(w, a):
    """Byte offsets (B, scale) of k-block ``a`` of a column in the placed weight
    and scale, from words 0..9 of the column's phase-table entry ``w``
    (``iod_locality.unit_offsets`` on the host)."""
    split = w[2] != 0
    d1 = split.select(a & 1, (w[0] < 0).select(fx.Int32(1), fx.Int32(0))) == 1
    j = split.select(a >> 1, a)
    g0 = d1.select(w[1], w[0])
    g = g0 + j
    mb = d1.select(_u64(w[6], w[7]), _u64(w[4], w[5]))
    ms = fx.Int64(d1.select(w[9], w[8])) & 0xFFFFFFFF
    b_off = (fx.Int64(g) << 15) + (((mb >> fx.Int64(j)) & 1) << 14)
    sg = g >> 4
    s_bit = (ms >> fx.Int64(sg - (g0 >> 4))) & 1
    s_off = (fx.Int64(sg) << 15) + (s_bit << 14) + fx.Int64((g & 15) << 10)
    return b_off, s_off
