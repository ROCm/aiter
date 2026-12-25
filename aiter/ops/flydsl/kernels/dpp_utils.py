# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors


import flydsl.expr as fx


def update_dpp_i32(
    old,
    src,
    dpp_ctrl: int,
    row_mask: int = 0xF,
    bank_mask: int = 0xF,
    bound_ctrl: bool = False,
    **kw,
):
    """Wrapper for ``llvm.amdgcn.update.dpp.i32``.

    DPP controls are immediate operands. Common CDNA values:
    280/264 for row xor-8, 276/260 for row xor-4, 78 for xor-2,
    and 177 for xor-1 within a 16-lane row.
    """
    return fx.rocdl.update_dpp(
        fx.Int32.ir_type,
        fx.Int32(old).ir_value(),
        fx.Int32(src).ir_value(),
        dpp_ctrl,
        row_mask,
        bank_mask,
        bound_ctrl,
        **kw,
    )


def dpp_xor_f32(src, offset: int, **kw):
    """Return ``src`` from the lane selected by a 16-lane XOR DPP pattern."""
    from flydsl.expr.typing import T

    src_i32 = fx.Float32(src).bitcast(fx.Int32)
    if offset == 8:
        out_i32 = update_dpp_i32(src_i32, src_i32, 280, 0xF, 0xC, False, **kw)
        out_i32 = update_dpp_i32(out_i32, src_i32, 264, 0xF, 0x3, False, **kw)
    elif offset == 4:
        out_i32 = update_dpp_i32(src_i32, src_i32, 276, 0xF, 0xA, False, **kw)
        out_i32 = update_dpp_i32(out_i32, src_i32, 260, 0xF, 0x5, False, **kw)
    elif offset == 2:
        out_i32 = update_dpp_i32(src_i32, src_i32, 78, 0xF, 0xF, False, **kw)
    elif offset == 1:
        out_i32 = update_dpp_i32(src_i32, src_i32, 177, 0xF, 0xF, False, **kw)
    else:
        raise ValueError(
            f"dpp_xor_f32 only supports 16-lane offsets 1, 2, 4, 8; got {offset}"
        )
    return out_i32.bitcast(T.f32)


def quad_umax_f32(m):
    """max over each lane quad of a non-negative f32, as an unsigned max whose DPP moves fold into it."""
    m = fx.Float32(m).bitcast(fx.Uint32)
    for ctrl in (177, 78):
        d = fx.Uint32(update_dpp_i32(fx.Int32(0), m, ctrl, 0xF, 0xF, True))
        m = (m > d).select(m, d)
    return m.bitcast(fx.Float32)


# DPP controls of the row sum, one per doubling of the group: xor-1, xor-2, row
# half-mirror, row mirror
_ROW_SUM_CTRLS = {2: 177, 4: 78, 8: 0x141, 16: 0x140}


def row_sum_f32(x, lanes: int = 16):
    """Sum of an f32 over each aligned group of ``lanes`` (1, 2, 4, 8 or 16) lanes
    of a DPP row, left in every lane of the group."""
    if lanes != 1 and lanes not in _ROW_SUM_CTRLS:
        raise ValueError(f"row_sum_f32 supports 1, 2, 4, 8 or 16 lanes; got {lanes}")
    for group, ctrl in _ROW_SUM_CTRLS.items():
        if group > lanes:
            break
        i = fx.Float32(x).bitcast(fx.Int32)
        x = fx.Float32(x) + fx.Int32(update_dpp_i32(i, i, ctrl)).bitcast(fx.Float32)
    return x


def row16_sum_f32(x):
    """Sum of an f32 over the 16 lanes of a DPP row, left in every lane."""
    return row_sum_f32(x, 16)


def swap_max_f32(m):
    """max of ``m`` over the lanes ``lane ^ 16`` and ``lane ^ 32``: both halves of a permlane swap of two copies."""
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import llvm as _llvm
    from flydsl.expr.typing import T

    pair = ir.Type.parse("!llvm.struct<(i32, i32)>")
    for permlane_swap in (fx.rocdl.permlane16_swap, fx.rocdl.permlane32_swap):
        v = fx.Float32(m).bitcast(fx.Int32).ir_value()
        swap = permlane_swap(pair, v, v, False, False)
        a = fx.Int32(_llvm.extractvalue(T.i32, swap, [0])).bitcast(fx.Float32)
        b = fx.Int32(_llvm.extractvalue(T.i32, swap, [1])).bitcast(fx.Float32)
        m = a.maximumf(b)
    return m
