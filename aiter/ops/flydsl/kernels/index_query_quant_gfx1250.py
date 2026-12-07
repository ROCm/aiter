# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused index-query RoPE + per-row FP8 quant + head-weight scale fold (gfx1250).

One launch for what the DeepSeek-V4.1 indexer's FP8 query path does in three
(``rope_cached_positions_fwd_inplace``, ``dynamic_per_token_scaled_quant`` and
ATOM's ``scale_indexer_weights``). For a query ``q`` [T, H, D] bf16:

* GPT-J (interleaved) RoPE on the last ``rope_dim`` dims, pair ``i`` rotated by
  the bf16 ``cos_cache`` / ``sin_cache`` row ``positions[t]`` column ``i``, in
  fp32 and rounded to bf16 (as the in-place RoPE writes it back).
* Per (token, head) row: ``scale = max(amax, 1e-10) * fp32(1 / 448)``,
  ``q_fp8 = e4m3(clamp(x * (1 / scale), +-448))``.
* ``weights_out[t, h] = fp32(weights[t, h]) * scale * weights_scale``.

Every product in the RoPE is of two bf16 values, exact in fp32, so the result
does not depend on FMA contraction and the outputs match the three-launch path
bit for bit.

Layout: a row of ``D`` bf16 is ``D / 8`` lanes of one 16-byte vector each; a
256-thread block owns ``256 / (D / 8)`` consecutive heads of one token
(grid = (T, ceil(H / rows))). Buffer descriptors are sized to the block's live
rows, so a partial head block needs no branch on the data path.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

# Raw-address buffer descriptors (the gfx1250 rmsnorm's helpers): a launch keyed on
# no tensor layout, and descriptors sized per block clip a partial head block.
from .mega_moe_tp.common import bld, bst, rsrc

_THREADS = 256
_WAVE = 32
_VEC = 8  # bf16 per lane: one 128-bit load
_FP8_MAX = 448.0  # e4m3fn
_AMAX_FLOOR = 1e-10  # aiter kAmaxFloor


def _round_to_bf16(x):
    """``x`` rounded to bf16 (RNE) and widened back, from the fp32 value.

    ``x.to(BFloat16)`` of an ``a - b`` lets LLVM fold the subtraction and the
    truncation into one ``v_fma_mixlo_bf16``, which rounds the exact difference
    to bf16 once; the three-launch path rounds to fp32 first. The two differ on
    fp32 results that land on a bf16 tie (gfx1250 ISA, about 1 element in 10^8),
    so the rounding is done on the fp32 bits. Finite inputs only.
    """
    bits = x.bitcast(fx.Int32)
    bits = (bits + fx.Int32(0x7FFF) + ((bits >> 16) & fx.Int32(1))) & fx.Int32(-65536)
    return bits.bitcast(fx.Float32)


def geometry_supported(head_dim: int, rope_dim: int) -> bool:
    """A row is a power-of-two number (<= one wave) of 8-wide lanes; RoPE covers
    whole lanes at the end of it."""
    lanes = head_dim // _VEC
    return (
        head_dim % _VEC == 0
        and 0 < lanes <= _WAVE
        and lanes & (lanes - 1) == 0
        and rope_dim % _VEC == 0
        and 0 < rope_dim <= head_dim
    )


def heads_per_block(head_dim: int) -> int:
    return _THREADS // (head_dim // _VEC)


@functools.cache
def build_index_query_quant_gfx1250(
    head_dim: int,
    rope_dim: int,
    pos_bytes: int,
    weights_bytes: int,
):
    """Build the fused kernel for one geometry.

    ``pos_bytes`` is 4 (int32) or 8 (int64) positions; ``weights_bytes`` is 2
    (bf16) or 4 (fp32) head weights.
    """
    if not geometry_supported(head_dim, rope_dim):
        raise ValueError(f"unsupported head_dim {head_dim} / rope_dim {rope_dim}")
    lanes = head_dim // _VEC
    if pos_bytes not in (4, 8) or weights_bytes not in (2, 4):
        raise ValueError("positions must be int32/int64, weights bf16/fp32")
    rows = _THREADS // lanes  # heads per block
    row_bytes = head_dim * 2
    nope_lanes = (head_dim - rope_dim) // _VEC
    half_rope = rope_dim // 2
    xor_offsets = tuple(lanes >> (i + 1) for i in range(lanes.bit_length() - 1))

    @flyc.kernel(
        name=f"index_query_quant_d{head_dim}_r{rope_dim}_p{pos_bytes}"
        f"_w{weights_bytes}_gfx1250",
        known_block_size=[_THREADS, 1, 1],
    )
    def kernel(
        q_addr: Int64,  # [T, H, D] bf16, row stride D, token stride q_stride
        pos_addr: Int64,  # [T] int32 / int64
        cos_addr: Int64,  # [max_pos, rope_dim / 2] bf16
        sin_addr: Int64,
        w_addr: Int64,  # [T, H] bf16 / fp32, token stride w_stride
        q_out_addr: Int64,  # [T, H, D] fp8 contiguous
        scale_out_addr: Int64,  # [T, H] fp32 contiguous
        w_out_addr: Int64,  # [T, H] fp32 contiguous
        heads: Int32,
        q_stride: Int32,
        w_stride: Int32,
        weights_scale: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        token = fx.Int32(gpu.block_id("x"))
        head0 = fx.Int32(gpu.block_id("y")) * fx.Int32(rows)
        lane = tid % fx.Int32(lanes)
        left = heads - head0
        live_rows = fx.min(left, fx.Int32(rows))

        tok64 = fx.Int64(token)
        q_rs = rsrc(
            q_addr + (tok64 * fx.Int64(q_stride) + fx.Int64(head0) * head_dim) * 2,
            live_rows * fx.Int32(row_bytes),
        )
        out_row0 = tok64 * fx.Int64(heads) + fx.Int64(head0)
        q_out_rs = rsrc(
            q_out_addr + out_row0 * head_dim, live_rows * fx.Int32(head_dim)
        )

        x = (
            fx.Vector(bld(q_rs, tid * fx.Int32(_VEC * 2), 0, T.vec(4, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        vals = [x[e] for e in range_constexpr(_VEC)]

        # ---- RoPE (GPT-J pairs) on the lanes holding the last rope_dim dims.
        # Positions are non-negative and below 2^31: an int64's low dword is enough.
        pos = fx.Int32(bld(rsrc(pos_addr), token * fx.Int32(pos_bytes), 0, T.i32))
        is_rope = lane >= fx.Int32(nope_lanes)
        # Each lane's 4 pairs use cos / sin columns [4 * (lane - nope_lanes), +4).
        f0 = is_rope.select(lane - fx.Int32(nope_lanes), fx.Int32(0)) * fx.Int32(8)
        freq_row_bytes = fx.Int64(pos) * (half_rope * 2)  # bf16 rows
        cs = (
            fx.Vector(bld(rsrc(cos_addr + freq_row_bytes), f0, 0, T.vec(2, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        sn = (
            fx.Vector(bld(rsrc(sin_addr + freq_row_bytes), f0, 0, T.vec(2, T.i32)))
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
        )
        for p in range_constexpr(_VEC // 2):
            x0 = vals[2 * p]
            x1 = vals[2 * p + 1]
            # bf16 * bf16 is exact in fp32, so FMA contraction cannot change these.
            r0 = _round_to_bf16(x0 * cs[p] - x1 * sn[p])
            r1 = _round_to_bf16(x1 * cs[p] + x0 * sn[p])
            vals[2 * p] = is_rope.select(r0, x0)
            vals[2 * p + 1] = is_rope.select(r1, x1)

        # ---- per-row amax over the row's lanes (an aligned group within a wave).
        amax = fx.Float32(_AMAX_FLOOR)
        for e in range_constexpr(_VEC):
            amax = fx.max(amax, fmath.absf(vals[e]))
        for off in xor_offsets:
            amax = fx.max(amax, amax.shuffle_xor(off, _WAVE))
        scale = amax * fx.Float32(1.0 / _FP8_MAX)
        inv = fx.Float32(1.0) / scale

        words = []
        for wi in range_constexpr(_VEC // 4):
            c = [
                fx.min(fx.max(vals[4 * wi + e] * inv, fx.Float32(-_FP8_MAX)),
                       fx.Float32(_FP8_MAX))
                for e in range_constexpr(4)
            ]
            # No typed packed-FP8 conversion in FlyDSL 0.5.5: v_cvt_pk_fp8_f32.
            lo = rocdl.cvt_pk_fp8_f32(
                T.i32, c[0].ir_value(), c[1].ir_value(), fx.Int32(0).ir_value(), 0
            )
            words.append(
                fx.Int32(rocdl.cvt_pk_fp8_f32(
                    T.i32, c[2].ir_value(), c[3].ir_value(), lo, 1
                ))
            )
        bst(fx.Vector.from_elements(words, fx.Int32), q_out_rs,
            tid * fx.Int32(_VEC), 0)

        # ---- one lane a row: scale and the folded head weight. Buffer bases are
        # wave-uniform (``rsrc`` takes them through readfirstlane), so the row
        # goes in the per-lane offset; the descriptors' sizes drop rows past H.
        row = tid // fx.Int32(lanes)
        w_rs = rsrc(
            w_addr + (tok64 * fx.Int64(w_stride) + fx.Int64(head0)) * weights_bytes,
            live_rows * fx.Int32(weights_bytes),
        )
        w_off = row * fx.Int32(weights_bytes)
        if const_expr(weights_bytes == 2):
            w = fx.BFloat16(bld(w_rs, w_off, 0, T.bf16)).to(fx.Float32)
        else:
            w = fx.Float32(bld(w_rs, w_off, 0, T.f32))
        if lane == fx.Int32(0):
            out_base = out_row0 * 4
            out_bytes = live_rows * fx.Int32(4)
            bst(scale, rsrc(scale_out_addr + out_base, out_bytes), row * fx.Int32(4), 0)
            bst(
                (w * scale) * weights_scale,
                rsrc(w_out_addr + out_base, out_bytes),
                row * fx.Int32(4),
                0,
            )

    @flyc.jit
    def launch(
        q_addr: Int64,
        pos_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        w_addr: Int64,
        q_out_addr: Int64,
        scale_out_addr: Int64,
        w_out_addr: Int64,
        tokens: Int32,
        heads: Int32,
        q_stride: Int32,
        w_stride: Int32,
        weights_scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            q_addr,
            pos_addr,
            cos_addr,
            sin_addr,
            w_addr,
            q_out_addr,
            scale_out_addr,
            w_out_addr,
            heads,
            q_stride,
            w_stride,
            weights_scale,
        ).launch(
            grid=(fx.Int64(tokens), fx.Int64((heads + (rows - 1)) // rows), 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    return launch
