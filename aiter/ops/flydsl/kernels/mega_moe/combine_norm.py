# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Shared wave-64 post-combine RMSNorm / Add+RMSNorm and 1x32 MXFP8 quant helpers.

When ``quant_fp8=True``, ``out_scale`` is written in unswizzled row-major
``[rows, model_dim // 32]`` E8M0 layout (matching ``per_1x32_mx_quant``, not
``e8m0_shuffle``).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T
from flydsl.expr.typing import Vector as Vec

from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

from .. import communication_ops_utils as comm_ops
from ..quant_utils import emit_mx_e8m0_scale
from .mega_moe_fused_gemm import AddrBuffer, load_at, store_at


def wave_uniform_row_addr(base: fx.Int64, row: fx.Int32, row_bytes: int) -> fx.Int64:
    """Compute wave-uniform byte address ``base + row * row_bytes`` in SGPRs."""
    return fx.Int64(
        comm_ops.wave_uniform_i64(base + fx.Int64(row) * fx.Int64(row_bytes))
    )


def _pairwise_sum(vals):
    while len(vals) > 1:
        vals = [
            vals[i] + vals[i + 1] if i + 1 < len(vals) else vals[i]
            for i in range(0, len(vals), 2)
        ]
    return vals[0]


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
    """Optionally add BF16 residual (writing ``residual_out``) and accumulate ``sum(h^2)``.

    Returns unrounded FP32 ``h`` so numerator and denominator share the same FP32 value.
    """
    h = fx.Vector(acc_f32)
    if const_expr(add_residual):
        rw = res_words
        if rw is None:
            rw = load_at(AddrBuffer(res_in_row), col_i32, fx.Int32, vec_words, 0)
        h = h + fx.Vector(rw).bitcast(fx.BFloat16).to(fx.Float32)
        if has_res_out:
            h_w = h.to(fx.BFloat16).bitcast(fx.Int32)
            store_at(h_w, AddrBuffer(res_out_row), col_i32, 0)
    hh = h * h
    sq = _pairwise_sum([fx.Float32(hh[e]) for e in range_constexpr(vec_words * 2)])
    return h, sq_acc + sq


@flyc.jit
def inv_rms_from_total_sq(
    total_sq: fx.Float32, model_dim: fx.Constexpr[int], eps: fx.Float32
) -> fx.Float32:
    """Compute ``rsqrt(total_sq / model_dim + eps)`` from a reduced row square sum."""
    mean_sq = fx.Float32(total_sq) * fx.Float32(1.0 / float(model_dim))
    return fx.Float32(fmath.rsqrt(mean_sq + fx.Float32(eps)))


@flyc.jit
def store_normed_chunk(
    h_f32: fx.Vector,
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
    """Apply RMSNorm gain to FP32 ``h``, store BF16 ``y``, and optionally 1x32 MXFP8."""
    n_elems = vec_words * 2
    gw = gain_words
    if gw is None:
        gw = load_at(AddrBuffer(gain_addr), col_i32, fx.Int32, vec_words, 0)
    g = fx.Vector(gw).bitcast(fx.BFloat16).to(fx.Float32)
    if const_expr(zero_centered):
        g = g + Vec.filled(n_elems, 1.0, fx.Float32)
    y_f32 = fx.Vector(h_f32) * Vec.filled(n_elems, inv_rms, fx.Float32) * g
    y_i32 = y_f32.to(fx.BFloat16).bitcast(fx.Int32)
    store_at(y_i32, AddrBuffer(out_bf16_row), col_i32, out_store_cm)
    if const_expr(quant_fp8):
        # Match mega_moe.quant.per_1x32_mx_quant verbatim, including E8M0=255 on BF16 Inf overflow.
        gl = 32 // n_elems
        act = y_i32.bitcast(fx.BFloat16).to(fx.Float32)
        amax = fx.Float32(1e-10).maximumf(fmath.absf(act).reduce(ReductionOp.MAX))
        for sh in range_constexpr(gl.bit_length() - 1):
            amax = amax.maximumf(amax.shuffle_xor(1 << sh, 64))
        e8 = fx.Int32(
            emit_mx_e8m0_scale(
                amax, mode=MxScaleRoundModeInt.RoundUp, dtype=MxDtypeInt.FP8_E4M3
            )
        )
        qscale = ((fx.Int32(254) - e8) << fx.Int32(23)).bitcast(fx.Float32)
        scaled = [fx.Float32(act[e]) * qscale for e in range_constexpr(n_elems)]
        codes = []
        for w in range_constexpr(vec_words // 2):
            b = w * 4
            # raw rocdl: FlyDSL has no typed 4xf32->i32 packed FP8 convert.
            pk = rocdl.cvt_pk_fp8_f32(T.i32, scaled[b], scaled[b + 1], fx.Int32(0), 0)
            pk = rocdl.cvt_pk_fp8_f32(T.i32, scaled[b + 2], scaled[b + 3], pk, 1)
            codes.append(fx.Int32(pk))
        fp8 = (
            codes[0]
            if const_expr(vec_words == 2)
            else Vec.from_elements(codes, fx.Int32)
        )
        store_at(fp8, AddrBuffer(out_fp8_row), col_i32 // fx.Int32(2), 0)
        if (lane & fx.Int32(gl - 1)) == fx.Int32(0):
            store_at(
                e8.to(fx.Int8), AddrBuffer(out_scale_row), col_i32 // fx.Int32(16), 0
            )
