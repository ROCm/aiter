# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused index-key RMSNorm + RoPE + power-of-two FP8 quant + paged scatter (gfx1250).

One launch for what the DeepSeek-V4.1 indexer does to its compressed index keys
in three (``rmsnorm2d_fwd`` for ``k_norm``, ``rope_cached_positions_fwd_inplace``
on the last ``rope_dim`` dims, and ATOM's triton ``_write_index_kernel``). For
plan row ``r`` (``plan[r] = [ragged, batch, position, -]``, a negative batch a
sentinel that writes nothing) and its key ``keys[r]`` [D] bf16:

* RMSNorm as aiter's HIP kernel (``add_rmsnorm_quant_kernel<.., 64, 8>``)
  computes it: the sum of squares sequentially over each run of 8 dims, the 16
  partials in a pairwise tree, ``mean = sum * (1 / D)``, ``rstd =
  v_rsq_f32(fp32(fp64(mean) + eps))``, ``y = bf16((x * w) * rstd)``.
* GPT-J RoPE on the last ``rope_dim`` dims at position ``(pos // ratio) *
  ratio`` (the plan's ``key_rope_positions``): fp32 from the bf16 tables, each
  output rounded to bf16 as the in-place RoPE writes it back.
* ``scale = 2^ceil(log2(max(amax, 1e-10) / 448))`` (ue8m0) and
  ``e4m3(clamp(y * (1 / scale), +-448))``.
* Stored at the row's pool slot ``block_tables[batch][row // per_page] *
  per_page + row % per_page`` (``row = pos // ratio``) of the paged FP8 index
  plane: blocks of ``TILE`` rows, ``[TILE x D fp8 preshuffled][TILE fp32
  scales]``, the data in groups of ``min(TILE, 16)`` rows by 16 columns.

Every value is computed the way the three-launch path computes it, so the plane
bytes match it bit for bit.

Layout: one wave a plan row (so every buffer base is wave-uniform), a lane 4
consecutive dims; 8 rows a 256-thread block.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from .mega_moe_tp.common import bld, bst, rsrc

_THREADS = 256
_WAVE = 32
_ROWS = _THREADS // _WAVE  # plan rows a block
HEAD_DIM = 128  # one wave a row, 4 dims a lane
_DIMS = HEAD_DIM // _WAVE
_MFMA_N = 16  # columns one preshuffled group interleaves
_FP8_MAX = 448.0  # e4m3fn
_AMAX_FLOOR = 1e-10


def _round_to_bf16(x):
    """``x`` rounded to bf16 (RNE) and widened back, on the fp32 bits.

    An ``fptrunc`` of an ``a - b`` / ``a * b`` may be folded by LLVM into one
    ``v_fma_mix*`` that rounds the exact result to bf16 once; the three-launch
    path rounds to fp32 first. Finite inputs only.
    """
    bits = x.bitcast(fx.Int32)
    bits = (bits + fx.Int32(0x7FFF) + ((bits >> 16) & fx.Int32(1))) & fx.Int32(-65536)
    return bits.bitcast(fx.Float32)


def _bf16_pair(word):
    """The two bf16 of a 32-bit word, widened to fp32 (low half first)."""
    return (
        (word << 16).bitcast(fx.Float32),
        (word & fx.Int32(-65536)).bitcast(fx.Float32),
    )


def geometry_supported(head_dim: int, rope_dim: int, tile: int) -> bool:
    """D = 128 (a wave a row); the rotated tail starts on a lane boundary (a
    lane's 4 dims are 2 whole pairs); any positive block height."""
    return (
        head_dim == HEAD_DIM
        and rope_dim % _DIMS == 0
        and 0 < rope_dim <= head_dim
        and tile > 0
    )


@functools.cache
def build_index_key_write_gfx1250(rope_dim: int, ratio: int, tile: int):
    """Build the fused writer for one RoPE width, compression ratio and block
    height (``tile`` rows a block of the plane)."""
    if not geometry_supported(HEAD_DIM, rope_dim, tile):
        raise ValueError(f"unsupported rope_dim {rope_dim} / tile {tile}")
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")
    shuffle = min(tile, _MFMA_N)
    nope_lanes = (HEAD_DIM - rope_dim) // _DIMS
    half_rope = rope_dim // 2
    data_bytes = tile * HEAD_DIM  # a block's fp8 data; its fp32 scales follow

    @flyc.kernel(
        name=f"index_key_write_d{HEAD_DIM}_r{rope_dim}_x{ratio}_t{tile}_gfx1250",
        known_block_size=[_THREADS, 1, 1],
    )
    def kernel(
        keys_addr: Int64,  # [rows, D] bf16, row stride key_stride
        weight_addr: Int64,  # [D] bf16
        cos_addr: Int64,  # [max_pos, rope_dim / 2] bf16
        sin_addr: Int64,
        plane_addr: Int64,  # the paged index plane, bytes
        plan_addr: Int64,  # [rows, 4] int32
        table_addr: Int64,  # [batch, table_stride] int32
        rows: Int32,
        key_stride: Int32,
        per_page: Int32,
        table_stride: Int32,
        block_bytes: Int32,
        eps_bits: Int64,  # the fp64 epsilon's bits
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(_WAVE)
        # Wave-uniform: every base below goes through readfirstlane.
        row = fx.Int32(gpu.block_id("x")) * fx.Int32(_ROWS) + tid // fx.Int32(_WAVE)

        # A row past the plan reads zeros (descriptor bound) and is dropped below.
        plan = fx.Vector(
            bld(rsrc(plan_addr, rows * fx.Int32(16)), row * fx.Int32(16), 0,
                T.vec(4, T.i32))
        )
        batch = fx.Int32(plan[1])
        if (row < rows) & (batch >= fx.Int32(0)):
            crow = fx.Int32(plan[2]) // fx.Int32(ratio)  # compressed row
            rope_pos = crow * fx.Int32(ratio)
            table_row = table_addr + fx.Int64(batch) * fx.Int64(table_stride) * 4
            page = fx.Int32(
                bld(rsrc(table_row), (crow // per_page) * fx.Int32(4), 0, T.i32)
            )
            flat = fx.Int64(page) * fx.Int64(per_page) + fx.Int64(crow % per_page)
            block_base = (flat // fx.Int64(tile)) * fx.Int64(block_bytes)
            in_tile = fx.Int32(flat % fx.Int64(tile))

            # ---- loads: this lane's 4 dims of the key and the norm weight.
            kw = fx.Vector(
                bld(
                    rsrc(keys_addr + fx.Int64(row) * fx.Int64(key_stride) * 2,
                         HEAD_DIM * 2),
                    lane * fx.Int32(_DIMS * 2),
                    0,
                    T.vec(2, T.i32),
                )
            )
            ww = fx.Vector(
                bld(rsrc(weight_addr, HEAD_DIM * 2), lane * fx.Int32(_DIMS * 2), 0,
                    T.vec(2, T.i32))
            )
            x = [*_bf16_pair(fx.Int32(kw[0])), *_bf16_pair(fx.Int32(kw[1]))]
            w = [*_bf16_pair(fx.Int32(ww[0])), *_bf16_pair(fx.Int32(ww[1]))]
            # RoPE lanes: pairs 2 (lane - nope_lanes) and the next one.
            is_rope = lane >= fx.Int32(nope_lanes)
            f_off = is_rope.select(lane - fx.Int32(nope_lanes), fx.Int32(0)) * fx.Int32(4)
            freq_row = fx.Int64(rope_pos) * (half_rope * 2)
            cs = _bf16_pair(fx.Int32(bld(rsrc(cos_addr + freq_row), f_off, 0, T.i32)))
            sn = _bf16_pair(fx.Int32(bld(rsrc(sin_addr + freq_row), f_off, 0, T.i32)))

            # ---- RMSNorm. The HIP kernel's thread k sums dims 8k..8k+7 in
            # order: lane 2k's 4, then (from that partial) lane 2k+1's 4. Its
            # 16 partials then meet in a pairwise tree (lanes xor 2, 4, 8, 16
            # here); the zeros of its idle threads add nothing.
            part = x[0] * x[0]
            for e in range_constexpr(1, _DIMS):
                part = part + x[e] * x[e]
            odd = (lane & fx.Int32(1)) == fx.Int32(1)
            part2 = part.shuffle_xor(1, _WAVE)
            for e in range_constexpr(_DIMS):
                part2 = part2 + x[e] * x[e]
            ss = odd.select(part2, part)
            for xor in (2, 4, 8, 16):
                ss = ss + ss.shuffle_xor(xor, _WAVE)
            ss = odd.select(ss, ss.shuffle_xor(1, _WAVE))  # odd lanes hold the sum
            # mean + eps in fp64, rounded to fp32, then v_rsq_f32 (as the HIP
            # kernel's rsqrtf(sum / n + (double)eps) compiles).
            mean = ss * fx.Float32(1.0 / HEAD_DIM)
            var = (mean.to(fx.Float64) + eps_bits.bitcast(fx.Float64)).to(fx.Float32)
            rstd = fx.Float32(
                llvm.call_intrinsic(
                    T.f32, "llvm.amdgcn.rsq.f32", [var.ir_value()], [], []
                )
            )
            # (x * w) * rstd: the HIP kernel's product order (x * w is exact).
            # It applies the weight as ``w + weight_offset`` (0 here) at run
            # time, which turns a -0.0 weight into +0.0 and so decides the sign
            # of a zero; keep the ``+ 0.0``.
            y = [_round_to_bf16((x[e] * (w[e] + fx.Float32(0.0))) * rstd)
                 for e in range_constexpr(_DIMS)]

            # ---- RoPE (GPT-J pairs); bf16 * bf16 is exact in fp32.
            for p in range_constexpr(_DIMS // 2):
                e0 = y[2 * p]
                o0 = y[2 * p + 1]
                r0 = _round_to_bf16(e0 * cs[p] - o0 * sn[p])
                r1 = _round_to_bf16(o0 * cs[p] + e0 * sn[p])
                y[2 * p] = is_rope.select(r0, e0)
                y[2 * p + 1] = is_rope.select(r1, o0)

            # ---- ue8m0 scale. amax is a bf16 value (or the floor), so
            # amax / 448 = (m / 1.75) 2^(E - 8) with an 8-bit mantissa m: it is
            # a power of two only at m = 1.75, and otherwise at least 2^-8 away
            # from one in log2; ceil(log2(.)) is E - 8, plus one past m = 1.75.
            amax = fx.Float32(_AMAX_FLOOR)
            for e in range_constexpr(_DIMS):
                amax = fx.max(amax, fmath.absf(y[e]))
            for xor in (16, 8, 4, 2, 1):
                amax = fx.max(amax, amax.shuffle_xor(xor, _WAVE))
            abits = amax.bitcast(fx.Int32)
            log2_scale = (abits >> 23) - fx.Int32(127 + 8) + (
                (abits & fx.Int32(0x7FFFFF)) > fx.Int32(0x600000)
            ).select(fx.Int32(1), fx.Int32(0))
            scale = ((log2_scale + fx.Int32(127)) << 23).bitcast(fx.Float32)
            inv = ((fx.Int32(127) - log2_scale) << 23).bitcast(fx.Float32)

            c = [
                fx.min(fx.max(y[e] * inv, fx.Float32(-_FP8_MAX)), fx.Float32(_FP8_MAX))
                for e in range_constexpr(_DIMS)
            ]
            # No typed packed-FP8 conversion in FlyDSL 0.5.5: v_cvt_pk_fp8_f32.
            lo = rocdl.cvt_pk_fp8_f32(
                T.i32, c[0].ir_value(), c[1].ir_value(), fx.Int32(0).ir_value(), 0
            )
            word = fx.Int32(
                rocdl.cvt_pk_fp8_f32(T.i32, c[2].ir_value(), c[3].ir_value(), lo, 1)
            )

            # ---- store: dims 4 lane .. into the block's preshuffled data,
            # the scale (lane 0) past all of it, at row in_tile.
            block = rsrc(plane_addr + block_base, block_bytes)
            d0 = lane * fx.Int32(_DIMS)
            data_off = (
                (d0 // fx.Int32(_MFMA_N)) * fx.Int32(shuffle * _MFMA_N)
                + (in_tile % fx.Int32(shuffle)) * fx.Int32(_MFMA_N)
                + (in_tile // fx.Int32(shuffle)) * fx.Int32(shuffle * HEAD_DIM)
                + d0 % fx.Int32(_MFMA_N)
            )
            bst(word, block, data_off, 0)
            if lane == fx.Int32(0):
                bst(scale, block, fx.Int32(data_bytes) + in_tile * fx.Int32(4), 0)

    @flyc.jit
    def launch(
        keys_addr: Int64,
        weight_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        plane_addr: Int64,
        plan_addr: Int64,
        table_addr: Int64,
        rows: Int32,
        key_stride: Int32,
        per_page: Int32,
        table_stride: Int32,
        block_bytes: Int32,
        eps_bits: Int64,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            keys_addr,
            weight_addr,
            cos_addr,
            sin_addr,
            plane_addr,
            plan_addr,
            table_addr,
            rows,
            key_stride,
            per_page,
            table_stride,
            block_bytes,
            eps_bits,
        ).launch(
            grid=(fx.Int64((rows + (_ROWS - 1)) // _ROWS), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    return launch
