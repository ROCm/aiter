# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Wire codecs (``fp8``, ``bf16``, and opt-in ``int4``) for MegaMoeTP BigM v2.

All formats are 16-byte row-aligned per D-window of width ``d_win``:
- ``"fp8"`` (default): MXFP8 ``1x32`` E4M3FN + 16B-padded E8M0 scales (``1.03125 B/val``).
- ``"bf16"``: lossless BF16 (``2.0 B/val``).
- ``"int4"`` (opt-in, ``d_win % 512 == 0``): group-16 / wave-512 blockwise INT4
  (``~0.57 B/val``):
    - ``[0, d_win // 2)``: packed offset-8 uint4 nibbles (256 B / 512-col block).
    - ``[d_win // 2, d_win // 2 + d_win // 16)``: per-16 signed 7-bit log-step bytes ``gb``.
    - ``[d_win // 2 + d_win // 16, ...)``: per-512 wave-shared exponents ``ew`` in ``[19, 254]``
      padded to 16 B.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from ..dpp_utils import swap_max_f32, update_dpp_i32
from ..kernels_common import ceildiv
from ..mxfp4_gemm_common import _e8m0_from_amax
from ..mxfp4_gemm_common import _fabs_f32 as fabs_f32
from .common import (
    V2I,
    V4I,
    amax,
    bf16x8_to_f32,
    bld,
    bst,
    e8_scale,
    fp8x4_pack,
    fp8x4_unpack,
    i32,
    pack_bf16x8,
    scales4,
    swap16,
    uni,
)

__all__ = [
    "INT4_BLOCK_COLS",
    "INT4_EW_MAX",
    "INT4_EW_MIN",
    "VALID_WIRE_FMTS",
    "bcast_gb_even_to_pair",
    "decode_int4_x8_raw",
    "decode_step16d_f32",
    "decode_wire_blk",
    "decode_wire_pair",
    "encode_wire_blk",
    "encode_wire_pair",
    "ld_wire_pair",
    "quant_int4_1x16",
    "quant_int4_1x16_pair",
    "unpack_wire_pair",
    "wire_row_bytes",
]

VALID_WIRE_FMTS = ("fp8", "bf16", "int4")
INT4_BLOCK_COLS = 512
INT4_EW_MIN = 19
INT4_EW_MAX = 254
MX_SCALE_GROUP = 32
WIRE_DROP_OFF = 0x7F000000


def _s8_stride(d_win: int) -> int:
    return ceildiv(int(d_win) // MX_SCALE_GROUP, 16) * 16


def wire_row_bytes(d_win: int, fmt: str) -> int:
    """16-byte-aligned wire byte stride for one row of a ``d_win``-wide window."""
    dw = int(d_win)
    if dw <= 0 or dw % 256 != 0:
        raise ValueError(f"d_win must be a positive multiple of 256, got {dw}")
    if fmt == "bf16":
        return 2 * dw
    if fmt == "fp8":
        return dw + _s8_stride(dw)
    if fmt == "int4":
        if dw % INT4_BLOCK_COLS != 0:
            raise ValueError(
                f"int4 wire format requires d_win % {INT4_BLOCK_COLS} == 0, got {dw}"
            )
        nb = dw // INT4_BLOCK_COLS
        return dw // 2 + dw // 16 + ceildiv(nb, 16) * 16
    raise ValueError(
        f"unsupported wire format {fmt!r}, expected one of {VALID_WIRE_FMTS}"
    )


def _clamp_i32(x: fx.Int32, lo: int, hi: int) -> fx.Int32:
    lo_v = i32(lo)
    hi_v = i32(hi)
    return (x < lo_v).select(lo_v, (x > hi_v).select(hi_v, x))


def _mxfp8x8_safe(vals):
    """Quantize 8 f32/lane (4 lanes = 32-elem MXFP8 group) with NaN-safe e8 >= 1."""
    am = amax(vals)
    am = am.maximumf(am.shuffle_xor(i32(1), i32(64)))
    am = am.maximumf(am.shuffle_xor(i32(2), i32(64)))
    e8, _ = _e8m0_from_amax(am, max_norm=448.0)
    e8 = fx.max(i32(e8), i32(1))
    qs = (e8 << i32(23)).bitcast(fx.Float32)
    d0 = fp8x4_pack(vals[0:4], qs)
    d1 = fp8x4_pack(vals[4:8], qs)
    return d0, d1, e8 & i32(0xFF)


def quant_int4_1x16(vals):
    """Quantize 8 float32 values per lane (512 values across 64 lanes = 32 groups of 16).

    Returns ``(nib_word, gb, gb_quad, ew)``:
      - ``nib_word`` (i32): 8 packed offset-8 uint4 nibbles for this lane's 8 elements.
      - ``gb`` (i32): this lane's unsigned group-scale byte in ``[0, 255]``.
      - ``gb_quad`` (i32): on lanes ``(lane & 7) == 0``, 4 consecutive ``gb`` bytes.
      - ``ew`` (i32): wave-uniform shared exponent in ``[19, 254]``.
    """
    assert len(vals) == 8
    mx01 = vals[0].maximumf(vals[1])
    mx23 = vals[2].maximumf(vals[3])
    mx45 = vals[4].maximumf(vals[5])
    mx67 = vals[6].maximumf(vals[7])
    mx8 = mx01.maximumf(mx23).maximumf(mx45.maximumf(mx67))

    mn01 = vals[0].minimumf(vals[1])
    mn23 = vals[2].minimumf(vals[3])
    mn45 = vals[4].minimumf(vals[5])
    mn67 = vals[6].minimumf(vals[7])
    mn8 = mn01.minimumf(mn23).minimumf(mn45.minimumf(mn67))

    mx_p = i32(
        update_dpp_i32(i32(0), mx8.bitcast(fx.Int32), 0xB1, 0xF, 0xF, True)
    ).bitcast(fx.Float32)
    mn_p = i32(
        update_dpp_i32(i32(0), mn8.bitcast(fx.Int32), 0xB1, 0xF, 0xF, True)
    ).bitcast(fx.Float32)
    mx = mx8.maximumf(mx_p)
    mn = mn8.minimumf(mn_p)

    abs_mx = fabs_f32(mx)
    abs_mn = fabs_f32(mn)
    ext = (abs_mx >= abs_mn).select(mx, mn)
    agrp = abs_mx.maximumf(abs_mn)

    w_u = agrp.bitcast(fx.Uint32)
    for ctrl in (0x4E, 0x141, 0x140):
        peer = fx.Uint32(update_dpp_i32(i32(0), w_u, ctrl, 0xF, 0xF, True))
        w_u = (w_u > peer).select(w_u, peer)
    w_amax = swap_max_f32(w_u.bitcast(fx.Float32))

    w_bits = uni(w_amax.bitcast(fx.Int32))
    ew_raw = ((w_bits + i32(0x080000)).shrui(i32(23))) & i32(0xFF)
    ew = uni(_clamp_i32(ew_raw, INT4_EW_MIN, INT4_EW_MAX))

    f_scale = ((i32(269) - ew) << i32(23)).bitcast(fx.Float32)
    f_val = agrp * f_scale
    em_raw = ((f_val.bitcast(fx.Int32) + i32(0x80000)).shrui(i32(20))) - i32(127 << 3)
    em = _clamp_i32(em_raw, 0, 127)

    sign_gb = (ext < fx.Float32(0.0)).select(i32(0x80), i32(0))
    gb = sign_gb | em

    ew_base = (ew << i32(3)) - i32(144)
    d_exp = ew_base + em
    d_bits = ((sign_gb ^ i32(0x80)) << i32(24)) | (d_exp << i32(20))
    d_f32 = d_bits.bitcast(fx.Float32)
    inv_d = fx.Float32(rocdl.rcp(T.f32, d_f32.ir_value()))

    q_raw = fx.Vector(
        fx.math.fma(
            fx.Vector.from_elements(vals, fx.Float32),
            fx.Vector.from_elements([inv_d] * 8, fx.Float32),
            fx.Vector.filled(8, 8.0, fx.Float32),
        )
    )
    c0 = fx.Float32(0.0).ir_value()
    c15 = fx.Float32(15.0).ir_value()
    clamped = fx.Vector.from_elements(
        [
            fx.Float32(rocdl.fmed3(T.f32, fx.Float32(q_raw[i]).ir_value(), c0, c15))
            for i in range_constexpr(8)
        ],
        fx.Float32,
    )
    q_bits = (clamped + fx.Float32(12582912.0)).bitcast(fx.Int32)
    bytes4 = [
        (i32(q_bits[2 * p]) & i32(0xF)) | (i32(q_bits[2 * p + 1]) << i32(4))
        for p in range_constexpr(4)
    ]
    lo = i32(rocdl.perm_b32(bytes4[1], bytes4[0], i32(0x0C0C0400)))
    hi = i32(rocdl.perm_b32(bytes4[3], bytes4[2], i32(0x0C0C0400)))
    nib_word = (hi << i32(16)) | lo

    gb_x2 = i32(update_dpp_i32(i32(0), gb, 0x4E, 0xF, 0xF, True))
    gb_pair = gb | (gb_x2 << i32(8))
    gb_hi = i32(update_dpp_i32(i32(0), gb_pair, 0x104, 0xF, 0xF, True))
    gb_quad = gb_pair | (gb_hi << i32(16))
    return nib_word, gb, gb_quad, ew


def quant_int4_1x16_pair(vals16):
    """Quantize 16 float32 values per lane (1024 values = 2 x 512-col INT4 blocks).

    Lanes ``0..31`` form block ``2 * pair_idx`` (``ew0``); lanes ``32..63`` form
    block ``2 * pair_idx + 1`` (``ew1``). Each lane owns one full 16-element group
    so no intra-group DPP exchange is needed.
    """
    assert len(vals16) == 16
    mx4 = [
        vals16[4 * q]
        .maximumf(vals16[4 * q + 1])
        .maximumf(vals16[4 * q + 2].maximumf(vals16[4 * q + 3]))
        for q in range_constexpr(4)
    ]
    mn4 = [
        vals16[4 * q]
        .minimumf(vals16[4 * q + 1])
        .minimumf(vals16[4 * q + 2].minimumf(vals16[4 * q + 3]))
        for q in range_constexpr(4)
    ]
    mx = mx4[0].maximumf(mx4[1]).maximumf(mx4[2].maximumf(mx4[3]))
    mn = mn4[0].minimumf(mn4[1]).minimumf(mn4[2].minimumf(mn4[3]))

    abs_mx = fabs_f32(mx)
    abs_mn = fabs_f32(mn)
    ext = (abs_mx >= abs_mn).select(mx, mn)
    agrp = abs_mx.maximumf(abs_mn)

    # Independent 32-lane half-wave max (lanes 0..31 and lanes 32..63 never mix)
    w_u = agrp.bitcast(fx.Uint32)
    for ctrl in (0xB1, 0x4E, 0x141, 0x140):
        peer = fx.Uint32(update_dpp_i32(i32(0), w_u, ctrl, 0xF, 0xF, True))
        w_u = (w_u > peer).select(w_u, peer)
    sw_a, sw_b = swap16(w_u.bitcast(fx.Int32), w_u.bitcast(fx.Int32))
    w_amax = sw_a.bitcast(fx.Float32).maximumf(sw_b.bitcast(fx.Float32))

    w_bits = w_amax.bitcast(fx.Int32)
    ew_raw = ((w_bits + i32(0x080000)).shrui(i32(23))) & i32(0xFF)
    ew = _clamp_i32(ew_raw, INT4_EW_MIN, INT4_EW_MAX)

    f_scale = ((i32(269) - ew) << i32(23)).bitcast(fx.Float32)
    f_val = agrp * f_scale
    em_raw = ((f_val.bitcast(fx.Int32) + i32(0x80000)).shrui(i32(20))) - i32(127 << 3)
    em = _clamp_i32(em_raw, 0, 127)

    sign_gb = (ext < fx.Float32(0.0)).select(i32(0x80), i32(0))
    gb = sign_gb | em

    ew_base = (ew << i32(3)) - i32(144)
    d_exp = ew_base + em
    d_bits = ((sign_gb ^ i32(0x80)) << i32(24)) | (d_exp << i32(20))
    d_f32 = d_bits.bitcast(fx.Float32)
    inv_d = fx.Float32(rocdl.rcp(T.f32, d_f32.ir_value()))

    c0 = fx.Float32(0.0).ir_value()
    c15 = fx.Float32(15.0).ir_value()
    nibs = []
    for half in range_constexpr(2):
        sub = vals16[half * 8 : half * 8 + 8]
        q_raw = fx.Vector(
            fx.math.fma(
                fx.Vector.from_elements(sub, fx.Float32),
                fx.Vector.from_elements([inv_d] * 8, fx.Float32),
                fx.Vector.filled(8, 8.0, fx.Float32),
            )
        )
        clamped = fx.Vector.from_elements(
            [
                fx.Float32(rocdl.fmed3(T.f32, fx.Float32(q_raw[i]).ir_value(), c0, c15))
                for i in range_constexpr(8)
            ],
            fx.Float32,
        )
        q_bits = (clamped + fx.Float32(12582912.0)).bitcast(fx.Int32)
        bytes4 = [
            (i32(q_bits[2 * p]) & i32(0xF)) | (i32(q_bits[2 * p + 1]) << i32(4))
            for p in range_constexpr(4)
        ]
        lo = i32(rocdl.perm_b32(bytes4[1], bytes4[0], i32(0x0C0C0400)))
        hi = i32(rocdl.perm_b32(bytes4[3], bytes4[2], i32(0x0C0C0400)))
        nibs.append((hi << i32(16)) | lo)

    gb_x1 = i32(update_dpp_i32(i32(0), gb, 0xB1, 0xF, 0xF, True))
    gb_pair = gb | (gb_x1 << i32(8))
    gb_hi = i32(update_dpp_i32(i32(0), gb_pair, 0x4E, 0xF, 0xF, True))
    gb_quad = gb_pair | (gb_hi << i32(16))
    return nibs[0], nibs[1], gb, gb_quad, ew


def bcast_gb_even_to_pair(gb_even: fx.Int32) -> fx.Int32:
    """Broadcast ``gb`` loaded on even lanes ``2g`` to ``(2g, 2g+1)`` in 1 DPP move."""
    return i32(update_dpp_i32(i32(0), gb_even, 0xA0, 0xF, 0xF, True))


def decode_step16d_f32(gb_i32: fx.Int32, ew_i32: fx.Int32) -> fx.Float32:
    """NaN-safe group step ``16 * d`` from unsigned ``gb`` byte and wave ``ew``."""
    mant = gb_i32 & i32(0x7F)
    pk = _clamp_i32((ew_i32 << i32(3)) + mant - i32(112), 0, 0x7F7)
    sign_shifted = ((gb_i32 & i32(0x80)) ^ i32(0x80)) << i32(24)
    return (sign_shifted | (pk << i32(20))).bitcast(fx.Float32)


def decode_int4_x8_raw(raw_i32: fx.Int32) -> fx.Vector:
    """Decode 8 offset-8 uint4 nibbles into ``vec<8, f32>`` in ``[-0.5, 0.4375]``."""
    even = i32(raw_i32) ^ i32(-0x77777778)
    odd = even.shrui(i32(4))
    elems = []
    for j in range_constexpr(4):
        elems.append(fx.Float32(rocdl.cvt_off_f32_i4(even.ir_value(), byte_sel=j)))
        elems.append(fx.Float32(rocdl.cvt_off_f32_i4(odd.ir_value(), byte_sel=j)))
    return fx.Vector.from_elements(elems, fx.Float32)


def encode_wire_blk(
    vals8: list[fx.Float32],
    lane: fx.Int32,
    rbuf,
    row_byte_off: fx.Int32,
    blk_idx: int,
    d_win: int,
    fmt: str,
    aux: int,
    *,
    half_256: bool = False,
    return_rt: bool = False,
):
    """Encode 512 cols (or 256 cols when ``half_256=True``) from 8 f32/lane into ``rbuf``.

    When ``return_rt=True``, returns the exact round-tripped decoded ``list[Float32]``
    so rank-local AR outputs are bit-identical to remote peers' unpacked slices.
    """
    if const_expr(fmt == "bf16"):
        yb = pack_bf16x8(vals8)
        voff = row_byte_off + i32(blk_idx * 1024) + lane * i32(16)
        if const_expr(half_256):
            voff = (lane < i32(32)).select(voff, i32(WIRE_DROP_OFF))
        bst(yb, rbuf, voff, 0, aux)
        return bf16x8_to_f32(yb) if const_expr(return_rt) else None

    if const_expr(fmt == "fp8"):
        d0, d1, e8 = _mxfp8x8_safe(vals8)
        sc4 = scales4(e8)
        dv = fx.Vector.from_elements([d0, d1], fx.Int32)
        d_off = row_byte_off + i32(blk_idx * 512) + lane * i32(8)
        if const_expr(half_256):
            d_off = (lane < i32(32)).select(d_off, i32(WIRE_DROP_OFF))
        bst(dv, rbuf, d_off, 0, aux)
        # Gather 4 (or 2) scale dwords into a single coalesced 16B (or 8B) store on lane 0
        if const_expr(half_256):
            sw0 = i32(rocdl.readlane(T.i32, sc4, i32(0)))
            sw1 = i32(rocdl.readlane(T.i32, sc4, i32(16)))
            sv = fx.Vector.from_elements([sw0, sw1], fx.Int32)
            s_off = (lane == i32(0)).select(
                row_byte_off + i32(d_win + blk_idx * 16), i32(WIRE_DROP_OFF)
            )
            bst(sv, rbuf, s_off, 0, aux)
        else:
            sv = fx.Vector.from_elements(
                [i32(rocdl.readlane(T.i32, sc4, i32(16 * q))) for q in range(4)],
                fx.Int32,
            )
            s_off = (lane == i32(0)).select(
                row_byte_off + i32(d_win + blk_idx * 16), i32(WIRE_DROP_OFF)
            )
            bst(sv, rbuf, s_off, 0, aux)
        if const_expr(return_rt):
            sc = e8_scale(e8)
            return fp8x4_unpack(d0, sc) + fp8x4_unpack(d1, sc)
        return None

    if const_expr(fmt == "int4"):
        assert not half_256, "int4 requires d_win % 512 == 0"
        nib_word, gb, gb_quad, ew = quant_int4_1x16(vals8)
        bst(
            nib_word,
            rbuf,
            row_byte_off + i32(blk_idx * 256) + lane * i32(4),
            0,
            aux,
        )
        # Coalesce 8 gb_quad dwords (32 B) into two 16B V4I stores on lane 0 (2 vs 8 AUX_SYS ops)
        gb_v0 = fx.Vector.from_elements(
            [i32(rocdl.readlane(T.i32, gb_quad, i32(8 * q))) for q in range(4)],
            fx.Int32,
        )
        gb_v1 = fx.Vector.from_elements(
            [i32(rocdl.readlane(T.i32, gb_quad, i32(32 + 8 * q))) for q in range(4)],
            fx.Int32,
        )
        gb_base = row_byte_off + i32(d_win // 2 + blk_idx * 32)
        l0 = lane == i32(0)
        bst(gb_v0, rbuf, l0.select(gb_base, i32(WIRE_DROP_OFF)), 0, aux)
        bst(gb_v1, rbuf, l0.select(gb_base + i32(16), i32(WIRE_DROP_OFF)), 0, aux)
        ew_off = row_byte_off + i32(d_win // 2 + d_win // 16 + blk_idx)
        bst(
            fx.Int8(ew),
            rbuf,
            l0.select(ew_off, i32(WIRE_DROP_OFF)),
            0,
            aux,
        )
        if const_expr(return_rt):
            step16d = decode_step16d_f32(gb, ew)
            raw8 = decode_int4_x8_raw(nib_word)
            return [fx.Float32(raw8[i]) * step16d for i in range_constexpr(8)]
        return None

    raise ValueError(f"unsupported wire format {fmt!r}")


def encode_wire_pair(
    vals16: list[fx.Float32],
    lane: fx.Int32,
    rbuf,
    row_byte_off: fx.Int32,
    pair_idx: int,
    d_win: int,
    fmt: str,
    aux: int,
    *,
    return_rt: bool = False,
):
    """Encode 1024 contiguous cols (16 f32/lane) into two 512-col blocks of ``rbuf``.

    Bit-exact with two consecutive ``encode_wire_blk`` calls for ``2*pair_idx`` and
    ``2*pair_idx + 1``, while halving VMEM store issue count.
    """
    if const_expr(fmt == "bf16"):
        yb0 = pack_bf16x8(vals16[0:8])
        yb1 = pack_bf16x8(vals16[8:16])
        voff = row_byte_off + i32(pair_idx * 2048) + lane * i32(32)
        bst(yb0, rbuf, voff, 0, aux)
        bst(yb1, rbuf, voff + i32(16), 0, aux)
        return (
            (bf16x8_to_f32(yb0) + bf16x8_to_f32(yb1)) if const_expr(return_rt) else None
        )

    if const_expr(fmt == "fp8"):
        am = amax(vals16)
        am = am.maximumf(am.shuffle_xor(i32(1), i32(64)))
        e8_raw, _ = _e8m0_from_amax(am, max_norm=448.0)
        e8 = fx.max(i32(e8_raw), i32(1)) & i32(0xFF)
        qs = (e8 << i32(23)).bitcast(fx.Float32)
        d_words = [fp8x4_pack(vals16[4 * q : 4 * q + 4], qs) for q in range(4)]
        dv = fx.Vector.from_elements(d_words, fx.Int32)
        bst(dv, rbuf, row_byte_off + i32(pair_idx * 1024) + lane * i32(16), 0, aux)
        # 32 group scales on even lanes -> pack 4 groups onto lanes 0, 8, 16, ..., 56
        e8_x2 = i32(update_dpp_i32(i32(0), e8, 0x4E, 0xF, 0xF, True))
        e8_pair = e8 | (e8_x2 << i32(8))
        e8_hi = i32(update_dpp_i32(i32(0), e8_pair, 0x104, 0xF, 0xF, True))
        e8_quad = e8_pair | (e8_hi << i32(16))
        sv0 = fx.Vector.from_elements(
            [i32(rocdl.readlane(T.i32, e8_quad, i32(8 * q))) for q in range(4)],
            fx.Int32,
        )
        sv1 = fx.Vector.from_elements(
            [i32(rocdl.readlane(T.i32, e8_quad, i32(32 + 8 * q))) for q in range(4)],
            fx.Int32,
        )
        s_base = row_byte_off + i32(d_win + pair_idx * 32)
        l0 = lane == i32(0)
        bst(sv0, rbuf, l0.select(s_base, i32(WIRE_DROP_OFF)), 0, aux)
        bst(sv1, rbuf, l0.select(s_base + i32(16), i32(WIRE_DROP_OFF)), 0, aux)
        if const_expr(return_rt):
            sc = e8_scale(e8)
            return (
                fp8x4_unpack(d_words[0], sc)
                + fp8x4_unpack(d_words[1], sc)
                + fp8x4_unpack(d_words[2], sc)
                + fp8x4_unpack(d_words[3], sc)
            )
        return None

    if const_expr(fmt == "int4"):
        nib0, nib1, gb, gb_quad, ew = quant_int4_1x16_pair(vals16)
        nv = fx.Vector.from_elements([nib0, nib1], fx.Int32)
        bst(nv, rbuf, row_byte_off + i32(pair_idx * 512) + lane * i32(8), 0, aux)
        gb_base = row_byte_off + i32(d_win // 2 + pair_idx * 64)
        l0 = lane == i32(0)
        for v_i in range_constexpr(4):
            gv = fx.Vector.from_elements(
                [
                    i32(rocdl.readlane(T.i32, gb_quad, i32(16 * v_i + 4 * q)))
                    for q in range(4)
                ],
                fx.Int32,
            )
            bst(
                gv, rbuf, l0.select(gb_base + i32(16 * v_i), i32(WIRE_DROP_OFF)), 0, aux
            )
        ew0 = i32(rocdl.readlane(T.i32, ew, i32(0))) & i32(0xFF)
        ew1 = i32(rocdl.readlane(T.i32, ew, i32(32))) & i32(0xFF)
        ew_pair = fx.Int16(ew0 | (ew1 << i32(8)))
        ew_off = row_byte_off + i32(d_win // 2 + d_win // 16 + pair_idx * 2)
        bst(ew_pair, rbuf, l0.select(ew_off, i32(WIRE_DROP_OFF)), 0, aux)
        if const_expr(return_rt):
            step16d = decode_step16d_f32(gb, ew)
            raw0 = decode_int4_x8_raw(nib0)
            raw1 = decode_int4_x8_raw(nib1)
            return [fx.Float32(raw0[i]) * step16d for i in range_constexpr(8)] + [
                fx.Float32(raw1[i]) * step16d for i in range_constexpr(8)
            ]
        return None

    raise ValueError(f"unsupported wire format {fmt!r}")


def ld_wire_pair(
    lane: fx.Int32,
    rbuf,
    row_byte_off: fx.Int32,
    pair_idx: int,
    d_win: int,
    fmt: str,
    aux: int,
):
    """Issue raw VMEM loads for one 1024-col wire pair (2 x 512-col blocks)."""
    meta_aux = aux & ~2  # coherent non-NT for shared metadata (scales / gb / ew)
    if const_expr(fmt == "bf16"):
        voff = row_byte_off + i32(pair_idx * 2048) + lane * i32(32)
        return (bld(rbuf, voff, 0, V4I, aux), bld(rbuf, voff + i32(16), 0, V4I, aux))
    if const_expr(fmt == "fp8"):
        dv = bld(
            rbuf, row_byte_off + i32(pair_idx * 1024) + lane * i32(16), 0, V4I, aux
        )
        sc_w = i32(
            bld(
                rbuf,
                row_byte_off + i32(d_win + pair_idx * 32) + lane.shrui(i32(3)) * i32(4),
                0,
                T.i32,
                meta_aux,
            )
        )
        return (dv, sc_w)
    if const_expr(fmt == "int4"):
        nv = bld(rbuf, row_byte_off + i32(pair_idx * 512) + lane * i32(8), 0, V2I, aux)
        gb_w = i32(
            bld(
                rbuf,
                row_byte_off
                + i32(d_win // 2 + pair_idx * 64)
                + lane.shrui(i32(2)) * i32(4),
                0,
                T.i32,
                meta_aux,
            )
        )
        ew16 = i32(
            bld(
                rbuf,
                row_byte_off + i32(d_win // 2 + d_win // 16 + pair_idx * 2),
                0,
                T.i16,
                meta_aux,
            )
        )
        return (nv, gb_w, ew16)
    raise ValueError(f"unsupported wire format {fmt!r}")


def unpack_wire_pair(raw, lane: fx.Int32, fmt: str) -> list[fx.Float32]:
    """Decode raw loads from ``ld_wire_pair`` -> 16 f32/lane."""
    if const_expr(fmt == "bf16"):
        return bf16x8_to_f32(raw[0]) + bf16x8_to_f32(raw[1])
    if const_expr(fmt == "fp8"):
        dv = fx.Vector(raw[0])
        b_sh = ((lane.shrui(i32(1))) & i32(3)) * i32(8)
        sc = e8_scale(i32(raw[1]).shrui(b_sh))
        return (
            fp8x4_unpack(i32(dv[0]), sc)
            + fp8x4_unpack(i32(dv[1]), sc)
            + fp8x4_unpack(i32(dv[2]), sc)
            + fp8x4_unpack(i32(dv[3]), sc)
        )
    if const_expr(fmt == "int4"):
        nv = fx.Vector(raw[0])
        gb_bsh = (lane & i32(3)) * i32(8)
        gb = (i32(raw[1]).shrui(gb_bsh)) & i32(0xFF)
        ew16 = i32(raw[2])
        ew = (lane < i32(32)).select(ew16 & i32(0xFF), (ew16.shrui(i32(8))) & i32(0xFF))
        step16d = decode_step16d_f32(gb, ew)
        raw0 = decode_int4_x8_raw(i32(nv[0]))
        raw1 = decode_int4_x8_raw(i32(nv[1]))
        return [fx.Float32(raw0[i]) * step16d for i in range_constexpr(8)] + [
            fx.Float32(raw1[i]) * step16d for i in range_constexpr(8)
        ]
    raise ValueError(f"unsupported wire format {fmt!r}")


def decode_wire_pair(
    lane: fx.Int32,
    rbuf,
    row_byte_off: fx.Int32,
    pair_idx: int,
    d_win: int,
    fmt: str,
    aux: int,
) -> list[fx.Float32]:
    """Load and decode 1024 contiguous cols -> 16 f32/lane."""
    return unpack_wire_pair(
        ld_wire_pair(lane, rbuf, row_byte_off, pair_idx, d_win, fmt, aux), lane, fmt
    )


def decode_wire_blk(
    lane: fx.Int32,
    rbuf,
    row_byte_off: fx.Int32,
    blk_idx: int,
    d_win: int,
    fmt: str,
    aux: int,
    *,
    half_256: bool = False,
) -> list[fx.Float32]:
    """Load and decode 512 cols (or 256 cols when ``half_256=True``) -> 8 f32/lane."""
    lane_c = (lane & i32(31)) if const_expr(half_256) else lane
    if const_expr(fmt == "bf16"):
        raw = bld(
            rbuf,
            row_byte_off + i32(blk_idx * 1024) + lane_c * i32(16),
            0,
            V4I,
            aux,
        )
        return bf16x8_to_f32(raw)

    if const_expr(fmt == "fp8"):
        dv = fx.Vector(
            bld(
                rbuf,
                row_byte_off + i32(blk_idx * 512) + lane_c * i32(8),
                0,
                V2I,
                aux,
            )
        )
        sc_w = i32(
            bld(
                rbuf,
                row_byte_off
                + i32(d_win + blk_idx * 16)
                + lane_c.shrui(i32(4)) * i32(4),
                0,
                T.i32,
                aux,
            )
        )
        b_sh = ((lane_c.shrui(i32(2))) & i32(3)) * i32(8)
        sc = e8_scale(sc_w.shrui(b_sh))
        return fp8x4_unpack(i32(dv[0]), sc) + fp8x4_unpack(i32(dv[1]), sc)

    if const_expr(fmt == "int4"):
        assert not half_256, "int4 requires d_win % 512 == 0"
        nib_word = i32(
            bld(
                rbuf,
                row_byte_off + i32(blk_idx * 256) + lane * i32(4),
                0,
                T.i32,
                aux,
            )
        )
        gb_w = i32(
            bld(
                rbuf,
                row_byte_off
                + i32(d_win // 2 + blk_idx * 32)
                + lane.shrui(i32(3)) * i32(4),
                0,
                T.i32,
                aux,
            )
        )
        gb_bsh = ((lane.shrui(i32(1))) & i32(3)) * i32(8)
        gb = (gb_w.shrui(gb_bsh)) & i32(0xFF)
        ew_b = i32(
            bld(
                rbuf,
                row_byte_off + i32(d_win // 2 + d_win // 16 + blk_idx),
                0,
                T.i8,
                aux,
            )
        ) & i32(0xFF)
        ew = uni(ew_b)
        step16d = decode_step16d_f32(gb, ew)
        raw8 = decode_int4_x8_raw(nib_word)
        return [fx.Float32(raw8[i]) * step16d for i in range_constexpr(8)]

    raise ValueError(f"unsupported wire format {fmt!r}")
