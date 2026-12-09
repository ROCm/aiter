# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Device helpers of large_M's GEMM tasks and the loader of a8w4's fd2 W."""

import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..cvt import _channel_factor, _fp4x8_to_fp8x8_fast, _fp8_lut_predelta, _perm_u32
from ..mem import _load_i32, _rsrc_of, raw_load


def pack_bf16x2_rne(values):
    """Four FP32 -> two BF16x2 dwords, rounded to nearest even (pack_bf16x2 truncates normal values)."""
    bits = [fx.Float32(values[index]).bitcast(fx.Int32) for index in range(4)]
    rounded = [bit + (0x7FFF + (bit >> 16 & 1)) for bit in bits]
    return [
        rounded[pair * 2] >> 16 & 0xFFFF | rounded[pair * 2 + 1] & -65536
        for pair in range(2)
    ]


def set_priority(level):
    """s_setprio `level` for the waves of this workgroup."""
    # Raw: FlyDSL 0.5.3 has no stable s_setprio (not in fx.rocdl.__all__).
    fx.rocdl.s_setprio(level)


def _fp8_fragment(word):
    """MFMA operand fragment: the 8 FP8 values of an i64."""
    fragment = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Float8E4M3FNUZ)
    fragment.store(Vec.from_elements([word], fx.Int64).bitcast(fx.Float8E4M3FNUZ))
    return fragment


def mfma_fp8(target, a, b, accumulate):
    """target (4 x f32) = a x b (+ target if accumulate), one 16x16x32 FP8 MFMA; a and b
    are i64 words of 8 FP8 values."""
    if not accumulate:
        target.store(Vec.filled(4, 0.0, fx.Float32))
    atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))
    fx.gemm(atom, target, _fp8_fragment(a), _fp8_fragment(b), target)


# a8w4's fd2 W (weights.prepare_weights): a 16-row group's 128-K chunk is 1 KiB, lane q * 16 + r
# holding row r's 32-K group q, 8 nibbles per dword in K order. The scales of 32-row pair p and
# 256-K block b are dword p * (K / 4) + b * 64 + lane, byte (k_block % 2) * 2 + group % 2.
FD2_CHUNK_BYTES = 1024


def fd2_lane_offsets(wave, lane):
    """Byte voffsets (weights, scales) of the fd2 data a loader thread loads: row lane %
    16 of 32-K group wave % 2 * 2 + lane // 32, half lane // 16 % 2."""
    unit_lane = (wave % 2 * 2 + lane // 32) * 16 + lane % 16
    return unit_lane * 16 + lane // 16 % 2 * 8, unit_lane * 4


def load_fd2(w_rsrc, scale_rsrc, voffsets, soffsets, k_block):
    """[w0, w1, scale dword, scale dword] of a packet in K block ``k_block``; soffsets:
    its wave-uniform (weights, scales) byte offsets."""
    w_soffset = k_block * FD2_CHUNK_BYTES + soffsets[0]
    w = Vec(raw_load(T.i32x2, w_rsrc, voffsets[0], w_soffset))
    s = fx.Int32(
        raw_load(T.i32, scale_rsrc, voffsets[1], (k_block >> 1) * 256 + soffsets[1])
    )
    return Vec.from_elements([fx.Int32(w[0]), fx.Int32(w[1]), s, s], fx.Int32)


def decode_fd2(value, selector):
    """load_fd2's [w0, w1, scale dword, -] -> 16 B of fp8 with the group scale folded in;
    `selector` replicates the index of the scale byte."""
    v = Vec(value)
    p = fx.Uint32(fx.Int32(v[2]))
    lut = _fp8_lut_predelta(_perm_u32(p, p, fx.Uint32(selector)))
    words = []
    for i in range_constexpr(2):
        pair = Vec(_fp4x8_to_fp8x8_fast(fx.Int32(v[i]), lut)).bitcast(fx.Int32)
        words += [fx.Int32(pair[0]), fx.Int32(pair[1])]
    return Vec.from_elements(words, fx.Int32)


def fp8_lane_offset(wave, lane):
    """Byte voffset of the fp8 W (aiter's (16, 16) preshuffle: per 16-row group and 32-K
    group [half 2][row 16][16 B]) a loader thread copies: row lane % 16, 16 B column
    wave % 2 * 4 + lane // 16 of a 128-K block, as fd2_lane_offsets' units."""
    column = wave % 2 * 4 + lane // 16
    return column // 2 * 512 + column % 2 * 256 + lane % 16 * 16


def fp8_channel_factors(scale_ptr, *, rows, first_columns):
    """f32 per-channel scales of columns c .. c + 3 for each c in first_columns, from
    the f32 [rows] at ``scale_ptr``."""
    rsrc = _rsrc_of(scale_ptr, rows * 4)
    return [
        [
            fx.Float32(raw_load(T.f32, rsrc, (column + element) * 4))
            for element in range_constexpr(4)
        ]
        for column in first_columns
    ]


def fd2_channel_factors(scale_ptr, *, rows, K, first_columns):
    """f32 2**(exp - 132) of columns c .. c + 3 for each c in first_columns; the int32 exponents
    of all `rows` weight rows follow their block scales."""
    exp_rsrc = _rsrc_of(scale_ptr + fx.Int64(rows * K // 128), rows * 4)
    return [
        [
            _channel_factor(_load_i32(exp_rsrc, (column + element) * 4))
            for element in range_constexpr(4)
        ]
        for column in first_columns
    ]
