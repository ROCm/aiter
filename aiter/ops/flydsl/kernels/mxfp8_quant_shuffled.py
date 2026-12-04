# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Ported from amd-kernels (inferact/amd-kernels, SPDX-License-Identifier: Apache-2.0, Copyright
# contributors to the amd-kernels project): gemm/mxfp8_common/mxfp8_quant.py, its shuffled-code mode
# (the activation quantizer of the decode MXFP8 GEMM). The row-major-code mode is not ported.
"""gfx950 MXFP8 activation quantizer for ``mxfp8_gemm_decode``: bf16 [M, K] row-major -> fp8 e4m3
codes in the weight's (16, 16) preshuffled layout + e8m0 scales in ``shuffle_scale_a16w4`` order.

Code byte (m, k) lands at (m // 16) * 16K + (k // 64) * 1024 + ((k % 64) // 16) * 256 + (m % 16) * 16
+ k % 16: the 1 KB block one ``buffer_load`` of the decode GEMM brings into a wave. The code buffer
holds the row count padded to the GEMM's row tile; rows beyond M read zero and get zero codes.
Scales: [ceil(M / 32) * 32, K / 32] bytes, [M/32, K/256, klane 4, mlane 16, kpack 2, mpack 2].

A workgroup per 32-row x 256-K tile, 16 waves of one row pair each: a load covers 2 rows x 512
contiguous bytes (lanes 0-31 row 2j, 32-63 row 2j + 1, a lane one 16-byte piece = 8 values, a 32-K
group = 4 adjacent lanes), then the per-32 maximum on the packed bf16 patterns completed over the quad
with two DPP shuffles, the scale byte clamp(ceil(log2(amax / 448)) + 127, 1, 254) (the Triton MXFP8
quantizer's byte above a block maximum of 1.75 * 2^-119) and 8 codes per lane from ``v_cvt_scalef32_pk_fp8_bf16`` (round to nearest even). One
lane per group drops its scale byte into the tile's 256-byte chunk of the shuffled layout in LDS; after
a barrier wave 0 stores the chunk.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.mxfp8_gemm_decode import W_CACHE_MOD, _raw

QUAD_SWAP_ADJ = 0xB1  # dpp quad_perm [1, 0, 3, 2]
QUAD_SWAP_PAIR = 0x4E  # dpp quad_perm [2, 3, 0, 1]
RPW = 2  # rows per wave: 16 waves share one 32-row tile (many short chains at decode row counts)


def _i32_max(a, b):
    return (a > b).select(a, b)


def _pk_max_u16(a, b):
    """per-16-bit-half unsigned max (v_pk_max_u16): on sign-cleared bf16 patterns that is
    the value order."""
    va = llvm.BitcastOp(T.i16x2, _raw(fx.Int32(a))).result
    vb = llvm.BitcastOp(T.i16x2, _raw(fx.Int32(b))).result
    return fx.Int32(llvm.BitcastOp(T.i32, llvm.intr_umax(va, vb)).result)


def _amax_bf16(dwords):
    """max |x| over the 2 * len(dwords) bf16 values, as a 16-bit bf16 pattern in an i32."""
    m = None
    for d in dwords:
        a = fx.Int32(d) & fx.Int32(0x7FFF7FFF)
        m = a if m is None else _pk_max_u16(m, a)
    lo, hi = m & fx.Int32(0xFFFF), m >> 16
    return (lo > hi).select(lo, hi)


def _e8m0_bf16(amax_bits):
    """(scale byte, conversion scale) of a block from the bf16 pattern of its maximum. The
    byte is clamp(ceil(log2(amax / 448)) + 127, 1, 254): with amax = 2^e * m,
    ceil(log2(amax / 448)) = e - 8 + [m > 1.75], so it is the exponent field - 8 +
    [mantissa > 0x60], which (a + 0x1F) >> 7 gives in one carry. Zero, denormal and tiny
    maxima (below 1.75 * 2^-119) take byte 1, never 0, so the conversion scale 2^(byte - 127)
    is always the scale the byte encodes (a byte-0 block would need 2^-127, a denormal the
    conversion cannot take). Every block maximum above 1.75 * 2^-119 gets the Triton MXFP8
    quantizer's byte."""
    t = (fx.Int32(amax_bits) + fx.Int32(0x1F)) >> 7
    sb = _i32_max(t, fx.Int32(9)) - fx.Int32(8)
    scale = (sb << 23).bitcast(fx.Float32)
    return sb, scale


def _quant_bf16(dwords, scale):
    """dwords of bf16 pairs -> half as many dwords of fp8 codes: x / scale, round to nearest
    even (v_cvt_scalef32_pk_fp8_bf16, the scale is 2^(sb - 127))."""
    out = []
    for i in range(0, len(dwords), 2):
        pair0 = llvm.BitcastOp(T.bf16x2, _raw(fx.Int32(dwords[i]))).result
        pair1 = llvm.BitcastOp(T.bf16x2, _raw(fx.Int32(dwords[i + 1]))).result
        # the first conversion's other half is overwritten by the second
        w = fx.rocdl.cvt_scalef32_pk_fp8_bf16(
            T.i16x2, llvm.mlir_undef(T.i16x2), pair0, _raw(scale), False
        )
        w = fx.rocdl.cvt_scalef32_pk_fp8_bf16(T.i16x2, w, pair1, _raw(scale), True)
        out.append(fx.Int32(llvm.BitcastOp(T.i32, w).result))
    return Vec.from_elements(out, fx.Int32)


def _dpp(v, ctrl):
    return fx.Int32(
        fx.rocdl.update_dpp(
            T.i32, _raw(fx.Int32(0)), _raw(fx.Int32(v)), ctrl, 0xF, 0xF, True
        )
    )


def _quad_max(v):
    """max over the 4 lanes of a quad, in every lane of it"""
    m = _i32_max(v, _dpp(v, QUAD_SWAP_ADJ))
    return _i32_max(m, _dpp(m, QUAD_SWAP_PAIR))


@functools.cache
def compile_mxfp8_quant_shuffled(*, K: int):
    """One workgroup of ``32 // RPW`` waves per 32-row x 256-K tile. Grid = ceil(M / 32) * K / 256."""
    if K % 256:
        raise ValueError(f"mxfp8_quant_shuffled: K % 256 != 0 ({K})")
    KB = K // 256  # 256-K blocks per row
    JP = RPW // 2  # row pairs per wave
    WAVES = 32 // RPW  # waves per tile
    name = f"flydsl_mxfp8_quant_k{K}_w{WAVES}_t1_sh_r{RPW}"

    @fx.struct
    class Shared:
        sc: fx.Array[fx.Uint8, 256, 16]

    @flyc.kernel(name=name, known_block_size=[64 * WAVES, 1, 1])
    def kernel(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i32_m: fx.Int32,
        q_rows: fx.Int32,
        n_tiles: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, tile = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        half, piece = lane // 32, lane % 32  # row of the pair, 16-byte piece of its 512
        group = piece // 4  # 32-K group of the 256-K block (0..7)
        wrow = wave * RPW  # this wave's rows of the tile: wrow .. wrow + RPW
        mb, kb = tile // KB, tile % KB
        x_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_x, num_records_bytes=i32_m * (2 * K)
        )
        q_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_q, num_records_bytes=q_rows * K
        )
        s_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_s, num_records_bytes=n_tiles * 256
        )
        row0 = (
            mb * 32 + wrow + half
        )  # this lane's row in its first row pair (pair j: + 2j)
        x_dw = (row0 * (2 * K) + kb * 512 + piece * 16) // 4
        # this lane's 8 codes: K-chunk of 64 (kb * 4 + piece // 8), 16-chunk (piece % 8) // 2,
        # byte (piece % 2) * 8; the row part is added per row pair below
        q_off = (
            (kb * 4 + piece // 8) * 1024 + ((piece % 8) // 2) * 256 + (piece % 2) * 8
        )
        lds_base = fx.Int32(fx.ptrtoint(smem.sc.ptr))
        # the scale byte of (group, row): shuffled chunk position
        # ((klane * 16 + mlane) * 2 + kpack) * 2 + mpack
        sc_pos = ((group % 4) * 16) * 4 + (group // 4) * 2

        def lds_ptr(byte_off):
            return llvm.inttoptr(
                ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(lds_base + byte_off))
            )

        raw = [
            buffer_ops.buffer_load(
                x_rsrc,
                x_dw,
                vec_width=4,
                dtype=fx.Int32,
                soffset_bytes=j * (2 * 2 * K),
                cache_modifier=W_CACHE_MOD,
            )
            for j in range_constexpr(JP)
        ]
        for j in range_constexpr(JP):
            vals = [Vec(raw[j])[i] for i in range(4)]
            sb, scale = _e8m0_bf16(_quad_max(_amax_bf16(vals)))
            row = row0 + 2 * j
            q_addr = q_off + (row // 16) * (16 * K) + (row % 16) * 16
            buffer_ops.buffer_store(
                _quant_bf16(vals, scale), q_rsrc, q_addr, offset_is_bytes=True
            )
            # row of the tile wrow + 2j + half -> mlane (.) % 16, mpack (.) // 16
            m_row = wrow + 2 * j + half
            if piece % 4 == 0:
                llvm.StoreOp(
                    llvm.TruncOp(T.i8, _raw(sb), llvm.IntegerOverflowFlags.none).result,
                    lds_ptr(sc_pos + (m_row % 16) * 4 + m_row // 16),
                )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        fx.gpu.barrier()
        if wave == 0:
            s_val = fx.Int32(llvm.load(T.i32, lds_ptr(lane * 4), alignment=4))
            buffer_ops.buffer_store(
                s_val, s_rsrc, (tile * 64 + lane) * 4, offset_is_bytes=True
            )

    @flyc.jit
    def launch(
        arg_x: fx.Int64,
        arg_q: fx.Int64,
        arg_s: fx.Int64,
        i32_m: fx.Int32,
        q_rows: fx.Int32,
        n_tiles: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(arg_x, arg_q, arg_s, i32_m, q_rows, n_tiles).launch(
            grid=(fx.Int64(grid), 1, 1), block=(64 * WAVES, 1, 1), stream=stream
        )

    launch.kernel_name = name
    return launch
