# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Inverse RoPE fused with MXFP8 group quant (FlyDSL, gfx1250).

FlyDSL port of ``csrc/kernels/inverse_rope_group_quant.cu`` for the layout the
DeepSeek-V4.1 ``wo_a`` path uses: ``o`` ``[S, H, head_dim]`` bf16, the rope on
the last ``RD`` dims of each head (GPT-J interleaved pairs, inverse rotation),
the row flattened to ``[S, G, D]`` and quantized to FP8 E4M3 in groups of
``GS`` with a RoundUp e8m0 scale per group, stored row-major ``[S, G, D/GS]``.

Each lane owns ``VEC = 8`` contiguous elements (one 16-byte load); the
``GS / VEC`` adjacent lanes of a quant group reduce its amax over DPP. A block
of ``BLOCK`` lanes makes ``PASSES`` passes, each over the next ``BLOCK * VEC``
contiguous elements of one row, so every load and store of a pass coalesces
and the row (hence the position and its cos/sin row) is block-uniform.

The math is the HIP kernel's, op for op, so for finite inputs the output is
bit-identical to it (a NaN in a group is dropped by the amax here where HIP
saturates the group's scale):
rotation ``even' = fma(even, c, odd * s)``, ``odd' = fma(odd, c, -(even * s))``
in fp32; group amax floored at ``AMAX_FLOOR``; RoundUp e8m0 of
``amax * (1 / 448)``; ``v_cvt_scalef32_pk8_fp8_f32`` with the dequant scale.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.dpp_utils import dpp_xor_f32
from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp8_f32,
    emit_mx_e8m0_scale,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    buf_scalar_load,
    ptr_buf_tensor,
)
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

WAVE = 32  # gfx1250
VEC = 8  # bf16 per lane per pass: one 16-byte load, one 8-byte fp8 store
# Mirrors aiter::kAmaxFloor (csrc/include/quant_amax_floor.h): an all-zero
# group still gets a finite scale.
AMAX_FLOOR = 1e-10


def _inv_rope_pairs(vals, cs, sn):
    """Inverse GPT-J rotation of VEC values (VEC // 2 pairs), fp32.

    Same contraction as the HIP kernel's ``{e,o}*{c,c} + {o,e}*{s,-s}``.
    """
    out = []
    for i in range_constexpr(VEC // 2):
        even, odd = vals[2 * i], vals[2 * i + 1]
        out.append(fx.fma(even, cs[i], odd * sn[i]))
        out.append(fx.fma(odd, cs[i], -(even * sn[i])))
    return out


def _amax(vals):
    vals = [fx.absf(v) for v in vals]
    while len(vals) > 1:
        vals = [fx.maxnumf(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
    return vals[0]


@cache
def build_inverse_rope_group_quant(
    heads: int,
    head_dim: int,
    rope_dim: int,
    group_size: int,
    cos_fp32: bool,
    block: int,
    passes: int,
):
    """Launcher for one geometry; grid = ``S * row // (block * VEC * passes)``.

    Pass ``k`` of a block covers the next ``block * VEC`` contiguous elements
    of one row, so every load and store coalesces and the row (hence the
    position) is block-uniform. ``block * VEC`` is a whole number of heads, so
    the slice of a head a wave covers is the same on every pass: a wave whose
    slice misses the rope tail is pure quant and never touches cos/sin -- the
    branch is wave-uniform. (Ablating the rotation entirely was worth ~17% at
    S=16384, nearly all of it nope lanes loading cos/sin to discard it.)
    """
    row = heads * head_dim
    wave_elems = WAVE * VEC
    blk_elems = block * VEC * passes
    assert block % WAVE == 0 and (block * VEC) % head_dim == 0
    assert head_dim % wave_elems == 0 and row % blk_elems == 0
    assert (head_dim - rope_dim) % VEC == 0 and group_size % VEC == 0
    chunks = row // blk_elems
    row_units = row // VEC  # 16-byte input units per row == 8-byte fp8 units
    lanes_per_group = group_size // VEC
    rope_start = head_dim - rope_dim
    half_rd = rope_dim // 2
    # cos/sin units: 4 fp32 (16 B) or 4 bf16 (8 B) -- the VEC // 2 pairs a lane needs.
    cos_unit_words = 4 if cos_fp32 else 2  # in i32 words
    ctype = fx.Float32 if cos_fp32 else fx.BFloat16

    @flyc.kernel(known_block_size=[block, 1, 1])
    def inverse_rope_group_quant_kernel(
        o: fx.Pointer,
        xq: fx.Pointer,
        xs: fx.Pointer,
        positions: fx.Pointer,
        cos_cache: fx.Pointer,
        sin_cache: fx.Pointer,
        max_pos: fx.Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        s = bid // chunks
        chunk = bid % chunks
        # Offset in its head of the lane's VEC elements: pass-invariant.
        hd = (tid * VEC) % head_dim
        wave_hd = ((tid // WAVE) * wave_elems) % head_dim

        o_buf = ptr_buf_tensor(o, fx.Int32, unit_elems=4)
        xq_buf = ptr_buf_tensor(xq, fx.Int32, unit_elems=2)
        xs_buf = ptr_buf_tensor(xs, fx.Int8)
        unit0 = s * row_units + chunk * (block * passes) + tid

        def body(rope: bool):
            # Issue every payload load of the block before any math.
            raw = [
                buf_copy_load(o_buf, unit0 + k * block, fx.Int32, 4)
                for k in range_constexpr(passes)
            ]
            if const_expr(rope):
                # positions[s], clamped to the cache like the HIP kernel. int64
                # read as two scalar dwords so the cos/sin row stays in SGPRs.
                pos_buf = ptr_buf_tensor(positions, fx.Int32)
                pos_lo = fx.Int32(buf_scalar_load(pos_buf, s * 2))
                pos_hi = fx.Int32(buf_scalar_load(pos_buf, s * 2 + 1))
                pos = (fx.Int64(pos_hi) << 32) | (fx.Int64(pos_lo) & 0xFFFFFFFF)
                pos = fx.min(fx.max(pos, fx.Int64(0)), fx.Int64(max_pos) - 1)
                # A rope lane is in the same place of its head on every pass,
                # so one cos/sin load serves all of them. Lanes before the
                # tail read the row's first unit and discard it.
                is_rope = hd >= rope_start
                cunit = (
                    fx.Int32(pos) * (half_rd // 4)
                    + is_rope.select(hd - rope_start, 0) // VEC
                )
                cos_buf = ptr_buf_tensor(cos_cache, fx.Int32, unit_elems=cos_unit_words)
                sin_buf = ptr_buf_tensor(sin_cache, fx.Int32, unit_elems=cos_unit_words)
                cv = fx.Vector(
                    buf_copy_load(cos_buf, cunit, fx.Int32, cos_unit_words)
                ).bitcast(ctype)
                sv = fx.Vector(
                    buf_copy_load(sin_buf, cunit, fx.Int32, cos_unit_words)
                ).bitcast(ctype)
                cs = [cv[i].to(fx.Float32) for i in range_constexpr(VEC // 2)]
                sn = [sv[i].to(fx.Float32) for i in range_constexpr(VEC // 2)]

            for k in range_constexpr(passes):
                xv = fx.Vector(raw[k]).bitcast(fx.BFloat16)
                vals = [xv[i].to(fx.Float32) for i in range_constexpr(VEC)]
                if const_expr(rope):
                    rot = _inv_rope_pairs(vals, cs, sn)
                    vals = [
                        is_rope.select(rot[i], vals[i]) for i in range_constexpr(VEC)
                    ]

                amax = _amax(vals)
                for off in range_constexpr(lanes_per_group.bit_length() - 1):
                    amax = fx.maxnumf(amax, dpp_xor_f32(amax, 1 << off))
                amax = fx.maxnumf(amax, fx.Float32(AMAX_FLOOR))
                e8m0 = fx.Int32(
                    emit_mx_e8m0_scale(
                        amax,
                        mode=MxScaleRoundModeInt.RoundUp,
                        dtype=MxDtypeInt.FP8_E4M3,
                    )
                )
                dq_scale = (e8m0 << 23).bitcast(fx.Float32)
                packed = emit_cvt_scalef32_pk8_fp8_f32(
                    fx.Vector.from_elements(vals, fx.Float32),
                    dq_scale,
                    v2i32_ty=T.i32x2,
                    rocdl=fx.rocdl,
                )
                out_unit = unit0 + k * block
                buf_copy_store(xq_buf, out_unit, fx.Vector(packed), fx.Int32, 2)
                # Every lane of the group stores the same byte: cheaper than a mask.
                buf_copy_store(
                    xs_buf, out_unit // lanes_per_group, e8m0.to(fx.Int8), fx.Int8
                )

        # Wave-uniform: only waves whose head slice reaches the tail rotate.
        if wave_hd + wave_elems > rope_start:
            body(True)
        else:
            body(False)

    @flyc.jit
    def launch(
        o: fx.Pointer,
        xq: fx.Pointer,
        xs: fx.Pointer,
        positions: fx.Pointer,
        cos_cache: fx.Pointer,
        sin_cache: fx.Pointer,
        max_pos: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        inverse_rope_group_quant_kernel(
            o, xq, xs, positions, cos_cache, sin_cache, max_pos
        ).launch(grid=(grid_x, 1, 1), block=(block, 1, 1), stream=stream)

    return launch
