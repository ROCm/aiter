# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Shared wave-64 post-combine RMSNorm / Add+RMSNorm and 1x32 MXFP8 quant helpers."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Vector as Vec

from .. import communication_ops_utils as comm_ops
from ..quant_utils import emit_mxfp8_quant_bf16_words
from .mega_moe_fused_gemm import AddrBuffer, load_at, store_at


def wave_uniform_row_addr(base: fx.Int64, row: fx.Int32, row_bytes: int) -> fx.Int64:
    """Compute wave-uniform byte address ``base + row * row_bytes`` in SGPRs."""
    return fx.Int64(
        comm_ops.wave_uniform_i64(base + fx.Int64(row) * fx.Int64(row_bytes))
    )


@flyc.jit
def add_residual_and_sq(
    acc_f32: fx.Vector,
    col_i32: fx.Int32,
    sq_acc: fx.Float32,
    res_in_row: fx.Int64,
    res_out_row: fx.Int64,
    has_res_out: fx.Boolean,
    vec_words: fx.Constexpr[int],
    add_residual: fx.Constexpr[bool],
    res_words=None,
):
    """Optionally add BF16 residual (writing ``residual_out`` if enabled) and accumulate ``sum(h^2)``."""
    h = fx.Vector(acc_f32)
    if const_expr(add_residual):
        rw = (
            res_words
            if res_words is not None
            else load_at(
                AddrBuffer(res_in_row), col_i32, fx.Int32, vec_words, cache_modifier=0
            )
        )
        res_f32 = fx.Vector(rw).bitcast(fx.BFloat16).to(fx.Float32)
        h = h + res_f32
        if has_res_out:
            store_at(
                h.to(fx.BFloat16).bitcast(fx.Int32),
                AddrBuffer(res_out_row),
                col_i32,
                cache_modifier=0,
            )
    hh = h * h
    n_elems = vec_words * 2
    if const_expr(n_elems == 8):
        part = (
            (fx.Float32(hh[0]) + fx.Float32(hh[1]))
            + (fx.Float32(hh[2]) + fx.Float32(hh[3]))
        ) + (
            (fx.Float32(hh[4]) + fx.Float32(hh[5]))
            + (fx.Float32(hh[6]) + fx.Float32(hh[7]))
        )
    elif const_expr(n_elems == 4):
        part = (fx.Float32(hh[0]) + fx.Float32(hh[1])) + (
            fx.Float32(hh[2]) + fx.Float32(hh[3])
        )
    else:
        part = fx.Float32(0.0)
        for e in range_constexpr(n_elems):
            part = part + fx.Float32(hh[e])
    return h.to(fx.BFloat16).bitcast(fx.Int32), sq_acc + part


@flyc.jit
def wave_inv_rms(
    sq_acc: fx.Float32, model_dim: fx.Constexpr[int], eps: fx.Float32
) -> fx.Float32:
    """Compute wave-uniform ``rsqrt(mean(h^2) + eps)`` across 64 lanes."""
    total_sq = fx.coop.warp_sum(fx.Float32(sq_acc))
    mean_sq = total_sq * fx.Float32(1.0 / float(model_dim))
    return fx.Float32(fmath.rsqrt(mean_sq + fx.Float32(eps)))


@flyc.jit
def inv_rms_from_total_sq(
    total_sq: fx.Float32, model_dim: fx.Constexpr[int], eps: fx.Float32
) -> fx.Float32:
    """Compute ``rsqrt(total_sq / model_dim + eps)`` from an already-reduced row square sum."""
    mean_sq = fx.Float32(total_sq) * fx.Float32(1.0 / float(model_dim))
    return fx.Float32(fmath.rsqrt(mean_sq + fx.Float32(eps)))


@flyc.jit
def store_normed_chunk(
    h_bf16_i32: fx.Vector,
    inv_rms: fx.Float32,
    col_i32: fx.Int32,
    lane: fx.Int32,
    gain_addr: fx.Int64,
    out_bf16_row: fx.Int64,
    out_fp8_row: fx.Int64,
    out_scale_row: fx.Int64,
    vec_words: fx.Constexpr[int],
    zero_centered: fx.Constexpr[bool],
    quant_fp8: fx.Constexpr[bool],
    out_store_cm: fx.Constexpr[int] = 2,
    gain_words=None,
) -> None:
    """Apply RMSNorm gain, store BF16 ``y``, and optionally quantize & store 1x32 MXFP8."""
    n_elems = vec_words * 2
    gw = (
        gain_words
        if gain_words is not None
        else load_at(
            AddrBuffer(gain_addr), col_i32, fx.Int32, vec_words, cache_modifier=0
        )
    )
    g = fx.Vector(gw).bitcast(fx.BFloat16).to(fx.Float32)
    if const_expr(zero_centered):
        g = g + Vec.filled(n_elems, 1.0, fx.Float32)
    h_f32 = fx.Vector(h_bf16_i32).bitcast(fx.BFloat16).to(fx.Float32)
    y_f32 = h_f32 * Vec.filled(n_elems, inv_rms, fx.Float32) * g
    y_i32 = y_f32.to(fx.BFloat16).bitcast(fx.Int32)
    store_at(y_i32, AddrBuffer(out_bf16_row), col_i32, cache_modifier=out_store_cm)
    if const_expr(quant_fp8):
        group_lanes = 32 // n_elems
        y_words = [fx.Int32(y_i32[w]) for w in range_constexpr(vec_words)]
        codes, e8 = emit_mxfp8_quant_bf16_words(
            y_words,
            reduce_amax=lambda a: fx.coop.warp_max(a, width=group_lanes),
        )
        fp8_val = (
            codes[0]
            if const_expr(vec_words == 2)
            else Vec.from_elements(codes, fx.Int32)
        )
        store_at(
            fp8_val, AddrBuffer(out_fp8_row), col_i32 // fx.Int32(2), cache_modifier=0
        )
        if (lane & fx.Int32(group_lanes - 1)) == fx.Int32(0):
            store_at(
                e8.to(fx.Int8),
                AddrBuffer(out_scale_row),
                col_i32 // fx.Int32(16),
                cache_modifier=0,
            )
