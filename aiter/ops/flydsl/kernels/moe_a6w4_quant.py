# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Row quantizer of the W4A6 MoE (gfx950): bf16 [R, K] -> packed MXFP6 E2M3.

Each 32-element K block becomes 24 B: its 32 codes packed 6 bits each (element j at
bits [6j, 6j+6)), so a row is K/32 blocks of 24 B = 3K/4 bytes. An even block is
stored as its six code dwords in order, an odd block as [d4 d5 | d0..d3], so that in
both the 16 B part starts on a 16 B boundary (the layout the MXMOE GEMM1 reads for
prequantized fp6 input). The E8M0 scale byte of block kb of row r goes to S[r, kb]
(natural layout; aiter.ops.quant.mxfp4_moe_sort_fwd sorts it into the GEMM tile layout).

Numerics: scale = 2^ceil(log2(amax / 7.5)) (the MXMOE inline quantizer's formula with
the E2M3 maximum), codes by v_cvt_scalef32_pk32_fp6_bf16 (RNE, saturating).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr

from .mxfp4_gemm_common import _e8m0_from_amax, _pkmax_u16
from .quant_utils import emit_bf16_to_e2m3_native
from .tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor

FP6_E2M3_MAX = 7.5


def _i64(p):
    return fx.Int64(fx.ptrtoint(p))


def _abs_max_bits(words):
    """Bit pattern (i32) of the largest |bf16| among 32 bf16 held in 16 dwords."""
    acc = None
    for w in words:
        a = w & fx.Int32(0x7FFF7FFF)
        acc = a if acc is None else _pkmax_u16(acc, a)
    m = fx.Int32(acc)
    return fx.max(m & fx.Int32(0xFFFF), fx.Int32(fx.Uint32(m) >> fx.Uint32(16)))


def compile_moe_a6w4_quant_rows(K: int, rows_per_thread: int = 8):
    """launch(X, Y, S, rows, stream): X bf16 [rows, K] -> Y u8 [rows, 3K/4] packed
    codes and S u8 [rows, K/32] E8M0 scales.

    A thread owns block kb of ``rows_per_thread`` consecutive rows: all of its loads
    are issued before the first convert, so their latencies overlap and a wave does
    enough work to amortize its launch. Rows past the end are clamped to the last
    row (those threads rewrite it with the same bytes)."""
    assert K % 64 == 0
    NB = K // 32
    WPB = 64  # threads per block
    U = rows_per_thread

    @flyc.kernel(name=f"moe_a6w4_quant_rows_k{K}_u{U}", known_block_size=[WPB, 1, 1])
    def qk(X: fx.Pointer, Y: fx.Pointer, S: fx.Pointer, R: fx.Int32):
        tid = fx.thread_idx.x
        kb = fx.block_idx.x * fx.Int32(WPB) + tid
        if kb < fx.Int32(NB):
            rows = [
                fx.min(fx.block_idx.y * fx.Int32(U) + fx.Int32(u), R - fx.Int32(1))
                for u in range_constexpr(U)
            ]
            words = []
            for u in range_constexpr(U):
                # row bases folded into 64-bit addresses: per-row offsets stay small
                xt = ptr_buf_tensor(
                    _i64(X) + fx.Int64(rows[u]) * fx.Int64(K * 2),
                    fx.Int32,
                    unit_elems=4,
                    unit_stride=1,
                )
                w = []
                for c in range_constexpr(4):
                    v = buf_copy_load(
                        xt, kb * fx.Int32(16) + fx.Int32(4 * c), fx.Int32, 4
                    )
                    w += [fx.Int32(v[i]) for i in range(4)]
                words.append(w)
            for u in range_constexpr(U):
                y_base = _i64(Y) + fx.Int64(rows[u]) * fx.Int64(K * 3 // 4)
                s_base = _i64(S) + fx.Int64(rows[u]) * fx.Int64(NB)
                amax = (_abs_max_bits(words[u]) << fx.Int32(16)).bitcast(fx.Float32)
                e8m0, scale = _e8m0_from_amax(amax, max_norm=FP6_E2M3_MAX)
                src = fx.Vector.from_elements(words[u], fx.Int32).bitcast(fx.BFloat16)
                packed = emit_bf16_to_e2m3_native(src, scale)
                y4 = ptr_buf_tensor(y_base, fx.Int32, unit_elems=4, unit_stride=1)
                y2 = ptr_buf_tensor(y_base, fx.Int32, unit_elems=2, unit_stride=1)
                # Packed 24 B cells. An odd cell is stored [d4 d5 | d0..d3]: its
                # 16 B part then starts on a 16 B boundary, like an even cell's.
                odd = kb & fx.Int32(1)
                y_dw = kb * fx.Int32(6)
                buf_copy_store(
                    y4,
                    y_dw + odd * fx.Int32(2),
                    packed.shuffle(packed, [0, 1, 2, 3]),
                    fx.Int32,
                    4,
                )
                buf_copy_store(
                    y2,
                    y_dw + fx.Int32(4) - odd * fx.Int32(4),
                    packed.shuffle(packed, [4, 5]),
                    fx.Int32,
                    2,
                )
                buf_copy_store(
                    ptr_buf_tensor(s_base, fx.Int8), kb, fx.Int8(e8m0), fx.Int8, 1
                )

    @flyc.jit
    def launch(
        X: fx.Pointer, Y: fx.Pointer, S: fx.Pointer, rows: fx.Int32, stream: fx.Stream
    ):
        qk(X, Y, S, rows).launch(
            grid=((NB + WPB - 1) // WPB, (rows + U - 1) // U, 1),
            block=(WPB, 1, 1),
            stream=stream,
        )

    return launch
