# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``silu_and_mul`` with a group-32 MXFP8 output in one launch (FlyDSL, gfx1250).

For ``input`` ``[T, 2 * d]`` bf16 (``[gate | up]``) and an optional SwiGLU
clamp ``limit`` (> 0: ``gate <= limit``, ``up`` in ``[-limit, limit]``):

    mid   = bf16(silu(gate) * up)                      # aiter silu_and_mul
    e8m0  = ceil_pow2(max(amax_32(mid), 1e-10) / 448)  # one per 32 columns
    out   = e4m3_rne(mid / 2^(e8m0 - 127))

``out`` is ``[T, d]`` fp8 e4m3 and ``scale`` ``[T, d / 32]`` E8M0 bytes, row
major -- the gfx950 HIP ``silu_and_mul_mxfp8`` contract: for finite results bit
for bit HIP ``silu_and_mul`` followed by a group-32 MXFP8 quant of its bf16
output (ATOM ``quantize_fp8``). Like the gfx950 kernel the E8M0 is capped at
254, so a group whose bf16 product overflowed (only without a clamp) gets 0xFE
where ``quantize_fp8`` writes 0xFF.

Layout: a block owns ``rows`` consecutive rows; a lane owns 8 consecutive
columns of each (one 16-byte load of the gate half and one of the up half),
four adjacent lanes one 32-column group
(``quant_utils.emit_mxfp8_quant_bf16_words_gfx1250`` with a quad amax
reduction). Buffer descriptors span the block's live rows: a partial last block
reads zeros and drops its stores past ``T``, and lanes past ``d`` (when
``d / 8`` is not a multiple of the block) aim past the descriptors.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from .mega_moe_tp.common import bld, bst, rsrc
from .quant_utils import emit_mxfp8_quant_bf16_words_gfx1250

_WAVE = 32
_VEC = 8  # bf16 per lane: one 128-bit load per half
_MAX_THREADS = 512
# Every (row, iteration) of a block keeps its loads in registers: bound both.
MAX_D = 16384
MAX_ROWS = 8
_OOB = 1 << 30  # an offset past every descriptor: the access is dropped


def geometry(d: int):
    """``(threads, iterations)`` of the block that owns one row of ``d`` outputs."""
    if d <= 0 or d % 32 or d > MAX_D:
        raise ValueError(
            f"silu_and_mul_mxfp8: d must be a positive multiple of 32 up to {MAX_D},"
            f" got {d}"
        )
    lanes = d // _VEC
    threads = min(-(-lanes // _WAVE) * _WAVE, _MAX_THREADS)
    return threads, -(-lanes // threads)


def silu_mul_hip(g, u, limits=None):
    """HIP ``silu_and_mul``'s f32 result for one (gate, up) pair, bit for bit.

    ``limits`` is ``(gate_limit, limit)``: HIP caps the gate at ``limit``
    (``fminf``) and rounds it back to bf16, which is ``min(gate, gate_limit)``
    with ``gate_limit = bf16(limit)`` for a bf16 gate (NaN gates included), and
    bounds the up value to ``[-limit, limit]`` (``fmed3``) in f32. The HIP
    kernel (``-ffast-math``) computes ``__ocml_exp_f32`` as the accurate
    ``llvm.exp.f32`` expansion (not ``v_exp_f32`` alone), takes ``v_rcp_f32``
    of ``1 + exp(-g)`` and reassociates ``g * rcp * u`` into ``(g * u) * rcp``;
    this does the same, so the bf16 rounding of the product agrees too
    (``act.silu_mul_batch``'s ``exp2``-based sigmoid differs in the last bit for
    some gates).
    """
    if limits is not None:
        gate_limit, limit = limits
        g = fx.minnumf(g, gate_limit)
        u = fx.minnumf(fx.maxnumf(u, -limit), limit)
    e = fmath.exp(-g)
    r = fx.Float32(rocdl.rcp(T.f32, (fx.Float32(1.0) + e).ir_value()))
    return (g * u) * r


def _quad_amax(amax):
    for off in (1, 2):
        amax = fx.maxnumf(amax, amax.shuffle_xor(off, _WAVE))
    return amax


@functools.cache
def build_silu_and_mul_mxfp8_gfx1250(d: int, rows: int = 1, has_limit: bool = True):
    """Build the fused kernel for an output width ``d`` (a multiple of 32), with
    ``rows`` consecutive rows a block (every load of them issued up front) and
    the SwiGLU clamp (``has_limit``, HIP's ``limit > 0``) or none."""
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"silu_and_mul_mxfp8: rows must be 1..{MAX_ROWS}, got {rows}")
    threads, iters = geometry(d)
    lanes = d // _VEC
    groups = d // 32
    in_row = 4 * d  # bytes: gate + up bf16
    ragged = lanes % threads != 0  # the last iteration has lanes past the row

    @flyc.kernel(
        name=f"silu_and_mul_mxfp8_d{d}_r{rows}_l{int(has_limit)}_gfx1250",
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        in_addr: Int64,  # [T, 2 * d] bf16 contiguous
        out_addr: Int64,  # [T, d] fp8 contiguous
        scale_addr: Int64,  # [T, d / 32] e8m0 contiguous
        tokens: Int32,
        gate_limit: fx.Float32,  # bf16(limit); both read only with has_limit
        limit: fx.Float32,
    ):
        tid = Int32(gpu.thread_id("x"))
        limits = (gate_limit, limit) if const_expr(has_limit) else None
        row0 = Int32(gpu.block_id("x")) * Int32(rows)
        live = fx.min(tokens - row0, Int32(rows))  # rows of this block
        r64 = Int64(row0)
        # Descriptors span the block's live rows: a partial last block reads 0
        # and drops its stores past T.
        in_rs = rsrc(in_addr + r64 * in_row, live * Int32(in_row))
        out_rs = rsrc(out_addr + r64 * d, live * Int32(d))
        scale_rs = rsrc(scale_addr + r64 * groups, live * Int32(groups))

        # Issue every load first: gate / up of each (row, iteration).
        slots = []
        for r in range_constexpr(rows):
            for it in range_constexpr(iters):
                lane = tid + Int32(it * threads)
                off = lane * Int32(_VEC * 2) + Int32(r * in_row)
                if const_expr(ragged and it == iters - 1):
                    off = (lane < Int32(lanes)).select(off, Int32(_OOB))
                g = bld(in_rs, off, 0, T.vec(4, T.i32))
                u = bld(in_rs, off + Int32(2 * d), 0, T.vec(4, T.i32))
                slots.append((r, it, lane, g, u))

        for r, it, lane, g, u in slots:
            gf = fx.Vector(g).bitcast(fx.BFloat16).to(fx.Float32)
            uf = fx.Vector(u).bitcast(fx.BFloat16).to(fx.Float32)
            act = [silu_mul_hip(gf[e], uf[e], limits) for e in range_constexpr(_VEC)]
            mid = fx.Vector.from_elements(
                [a.to(fx.BFloat16) for a in act], fx.BFloat16
            ).bitcast(fx.Int32)
            codes, e8 = emit_mxfp8_quant_bf16_words_gfx1250(
                [mid[w] for w in range_constexpr(_VEC // 2)], reduce_amax=_quad_amax
            )
            q_off = lane * Int32(_VEC) + Int32(r * d)
            # The quad's first lane stores the exponent; the others aim past the
            # block, where the descriptor bound drops the store (no divergence).
            s_off = ((lane & Int32(3)) == Int32(0)).select(
                (lane >> 2) + Int32(r * groups), Int32(_OOB)
            )
            if const_expr(ragged and it == iters - 1):
                q_off = (lane < Int32(lanes)).select(q_off, Int32(_OOB))
                s_off = (lane < Int32(lanes)).select(s_off, Int32(_OOB))
            bst(fx.Vector.from_elements(codes, fx.Int32), out_rs, q_off, 0)
            bst(fx.Int8(e8), scale_rs, s_off, 0)

    @flyc.jit
    def launch(
        in_addr: Int64,
        out_addr: Int64,
        scale_addr: Int64,
        tokens: Int32,
        gate_limit: fx.Float32,
        limit: fx.Float32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(in_addr, out_addr, scale_addr, tokens, gate_limit, limit).launch(
            grid=(fx.Int64((tokens + (rows - 1)) // rows), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch
