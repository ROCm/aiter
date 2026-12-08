# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sqrtsoftplus top-k router for the DeepSeek-V4 / V4.1 MoE gate (gfx1250).

The wave32 port of ``sqrtsoftplus_topk.py`` (gfx950) for the target model's
router, 384 experts top-6. Bit for bit the HIP kernel gfx1250 runs for it,
``topk_gating_kernel_opt_vwave<DTYPE_I, DTYPE_B, 384, 2, renorm, sqrtsoftplus>``
(csrc/include/topk_gating_kernels.cuh).

One wave a row. Lane ``p`` holds two lists of six, list ``c = 2 p + g`` (g < 2)
being the experts ``64 i + c``: the experts with ``e % 64 == c``. Each list is
sorted descending by ``score + bias`` with the HIP kernel's ``sort_network_desc<6>``.
Each top-k round takes the lane's best list front (lowest ``g`` on a tie), the wave
max of those (the HIP DPP chain) and the lowest lane at the max, so equal scores
resolve as in HIP: lowest ``e % 64`` first, then the sort network's order. The
weights are the winners' unbiased scores (NaN -> 0), summed in selection order for
the renorm. Rows at or past ``num_valid_rows[0]`` get id -1 / weight 0.

Logits are bf16 or fp32, the bias fp32 or bf16. A lane reads its two adjacent
logits (and bias entries) as one access, so the caller guarantees rows and bias
aligned to two elements: HIP's vector-load condition, plus one row at any stride
(HIP: its scalar-load variant there, same results).
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import Float32, Int32, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.dpp_utils import update_dpp_i32
from aiter.ops.flydsl.kernels.kernels_common import kernel_signature
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor
from aiter.ops.flydsl.kernels.topk.sqrtsoftplus_topk import (
    _FLT_MAX,
    _SORT6,
    _flush_fp32_denormals,
    _hw,
    _sqrt_normal_nonnegative,
    _writelane,
)

WAVE = 32
# (experts, top-k) verified against the gfx1250 HIP kernel
SQRTSOFTPLUS_TOPK_GFX1250_SHAPES = ((384, 6),)
LISTS = 2  # lists a lane holds: HIP's WPT for 384 experts on gfx1250
EPT = 6  # list length, 384 / (WAVE * LISTS)

# DPP controls of multithread_reduce_max_dpp<32> on gfx10+: quad_perm [1,0,3,2],
# quad_perm [2,3,0,1], row_half_mirror, row_mirror (then the row swap below)
_DPP_MAX_CONTROLS = (0xB1, 0x4E, 0x141, 0x140)
# v_permlanex16 selects for lane i <- lane i ^ 16
_XOR16_SEL_LO = 0x76543210
_XOR16_SEL_HI = 0xFEDCBA98 - (1 << 32)

_DTYPES = {"bf16": fx.BFloat16, "f32": Float32}


def _wave_max(value):
    """multithread_reduce_max_dpp<32>: every lane gets the wave's maxNum."""
    for control in _DPP_MAX_CONTROLS:
        bits = value.bitcast(Int32)
        moved = Int32(update_dpp_i32(bits, bits, control, 0xF, 0xF, True))
        value = fx.maxnumf(value, moved.bitcast(Float32))
    # Raw rocdl: fx has no cross-row lane swap; shuffle_xor(16) goes through LDS
    # (ds_bpermute), this is one VALU op, as HIP's warp_permlanex16.
    sel_lo = Int32(_XOR16_SEL_LO).ir_value()
    sel_hi = Int32(_XOR16_SEL_HI).ir_value()
    src = value.ir_value()
    other = Float32(rocdl.permlanex16(T.f32, src, src, sel_lo, sel_hi, False, False))
    return fx.maxnumf(value, other)


def _load_lists(ptr, elem, base, lane):
    """out[g][i] = ptr[base + 64 i + 2 lane + g] as fp32, one access per pair
    (``base`` even)."""
    out = [[None] * EPT for _ in range(LISTS)]
    pair = (base >> Int32(1)) + lane
    if const_expr(elem is fx.BFloat16):
        buf = ptr_buf_tensor(ptr, elem=Int32)
        for i in range_constexpr(EPT):
            word = buf[pair + Int32(WAVE * i)]
            # bf16 -> fp32 is the 16 bits moved to the top
            out[0][i] = (word << Int32(16)).bitcast(Float32)
            out[1][i] = (word & Int32(-65536)).bitcast(Float32)
    else:
        buf = ptr_buf_tensor(ptr, elem=Float32, unit_elems=2)
        for i in range_constexpr(EPT):
            v = buf_copy_load(buf, pair + Int32(WAVE * i), elem=Float32, unit_elems=2)
            out[0][i], out[1][i] = v[0], v[1]
    return out


def _sqrtsoftplus(x):
    # compute_score<SCORE_SQRTSOFTPLUS, true>: only +Inf is clamped, a NaN stays one
    x = (x > Float32(_FLT_MAX)).select(Float32(_FLT_MAX), x)
    sp = _hw(
        Float32(1.0) + _hw(x * Float32(1.4426950408889634), "llvm.amdgcn.exp2.f32"),
        "llvm.amdgcn.log.f32",
    ) * Float32(0.6931471805599453)
    sp = (x > Float32(20.0)).select(x, sp)
    return _sqrt_normal_nonnegative(sp)


def _select(xs, bs, lane, topk, scale, renorm):
    """One row -> (ow, oi, factor): lane k < topk holds the k-th selected expert's
    unbiased score ``ow`` and id ``oi``; ``factor`` scales every weight."""
    vals = [[None] * EPT for _ in range(LISTS)]
    orig = [[None] * EPT for _ in range(LISTS)]
    ids = [[None] * EPT for _ in range(LISTS)]
    for g in range_constexpr(LISTS):
        for i in range_constexpr(EPT):
            score = _sqrtsoftplus(xs[g][i])
            orig[g][i] = fx.isnan(score).select(Float32(0.0), score)
            # NaN to the bottom, as fmaxf(v, -INFINITY)
            vals[g][i] = fx.maxnumf(score + bs[g][i], Float32(float("-inf")))
            ids[g][i] = lane * Int32(LISTS) + Int32(WAVE * LISTS * i + g)
        v, o, d = vals[g], orig[g], ids[g]
        for p, q in _SORT6:
            sw = v[p] < v[q]
            v[p], v[q] = sw.select(v[q], v[p]), sw.select(v[p], v[q])
            o[p], o[q] = sw.select(o[q], o[p]), sw.select(o[p], o[q])
            d[p], d[q] = sw.select(d[q], d[p]), sw.select(d[p], d[q])

    ow = Int32(0)
    oi = Int32(0)
    total = Float32(0.0)  # HIP's renorm sum
    for k in range_constexpr(topk):
        # the lane's best list front, list 0 on a tie or once list 1 ran out
        take = (vals[1][0] > vals[0][0]) | fx.isnan(vals[0][0])
        cv = take.select(vals[1][0], vals[0][0])
        cw = take.select(orig[1][0], orig[0][0])
        ci = take.select(ids[1][0], ids[0][0])
        best = _wave_max(cv)
        # the first lane at the max, as HIP's ballot + ctz (lane 0 if none).
        # Raw rocdl ballot / readlane: fx has no wave ballot, nor a readlane at a
        # runtime lane (the gfx950 kernel uses the same ops).
        mask = Int32(rocdl.ballot(T.i32, (cv == best).ir_value()))
        win = (mask == Int32(0)).select(Int32(0), Int32(fx.cttz(mask)))
        weight = Int32(
            rocdl.readlane(T.i32, cw.bitcast(Int32).ir_value(), win.ir_value())
        )
        wid = Int32(rocdl.readlane(T.i32, ci.ir_value(), win.ir_value()))
        # the winning lane pops the list its candidate came from; an emptied list
        # heads NaN (HIP's TAKEN)
        won = lane == win
        for g in range_constexpr(LISTS):
            pop = won & (take if const_expr(g == 1) else ~take)
            for i in range_constexpr(EPT - 1):
                vals[g][i] = pop.select(vals[g][i + 1], vals[g][i])
                orig[g][i] = pop.select(orig[g][i + 1], orig[g][i])
                ids[g][i] = pop.select(ids[g][i + 1], ids[g][i])
            vals[g][EPT - 1] = pop.select(Float32(float("nan")), vals[g][EPT - 1])
            orig[g][EPT - 1] = pop.select(Float32(0.0), orig[g][EPT - 1])
            ids[g][EPT - 1] = pop.select(Int32(0), ids[g][EPT - 1])
        if const_expr(renorm):
            total = total + weight.bitcast(Float32)
        ow = _writelane(weight, k, ow)
        oi = _writelane(wid, k, oi)
    factor = scale
    if const_expr(renorm):
        factor = factor / fx.maxnumf(total, Float32(1e-20))
    return ow.bitcast(Float32), oi, factor


@cache
def build_sqrtsoftplus_topk_gfx1250_module(
    experts: int,
    topk: int,
    has_valid: bool,
    renorm: bool,
    x_dtype: str,
    bias_dtype: str,
):
    """The launcher of one configuration. Arguments: gating (``x_dtype`` [rows,
    experts], row stride ``x_stride`` elements, even), bias (``bias_dtype``
    [experts]), weights (fp32) and ids (int32), both [rows, >= topk] with row
    stride ``out_stride``, num_valid_rows (int32, read when ``has_valid``),
    routed_scaling_factor (fp32), rows. ``x_dtype`` / ``bias_dtype``: "bf16" or
    "f32"; gating and bias aligned to two elements."""
    if (experts, topk) not in SQRTSOFTPLUS_TOPK_GFX1250_SHAPES:
        raise ValueError(f"unsupported sqrtsoftplus top-k shape {(experts, topk)}")
    x_elem, b_elem = _DTYPES[x_dtype], _DTYPES[bias_dtype]

    name = "sqrtsoftplus_topk_gfx1250_" + kernel_signature(
        e=experts, k=topk, nv=has_valid, rn=renorm, x=x_dtype, b=bias_dtype
    )

    @flyc.kernel(name=name, known_block_size=[WAVE, 1, 1])
    def sqrtsoftplus_topk_gfx1250_kernel(
        x: fx.Int64,
        bias: fx.Int64,
        out_w: fx.Int64,
        out_i: fx.Int64,
        nvr: fx.Int64,
        x_stride: Int32,
        out_stride: Int32,
        scale: Float32,
    ):
        _flush_fp32_denormals()
        lane = fx.thread_idx.x
        row = fx.block_idx.x
        # Every load goes out before any compute, as in HIP: left alone, the
        # scheduler sinks the bias loads past the logits' wait, two memory round
        # trips in a row. A padded row is computed too and its outputs replaced,
        # so the count's load needs no wait of its own ahead of a branch.
        bs = _load_lists(bias, b_elem, Int32(0), lane)
        xs = _load_lists(x, x_elem, row * x_stride, lane)
        if const_expr(has_valid):
            valid = ptr_buf_tensor(nvr, elem=Int32)[0]
        # Raw rocdl: fx has no scheduling barrier.
        rocdl.sched_barrier(0)
        ow, oi, factor = _select(xs, bs, lane, topk, scale, renorm)
        w = ow * factor
        if const_expr(has_valid):
            live = row < valid
            w = live.select(w, Float32(0.0))
            oi = live.select(oi, Int32(-1))
        if lane < topk:
            out_at = row * out_stride + lane
            ptr_buf_tensor(out_w, elem=Float32)[out_at] = w
            ptr_buf_tensor(out_i, elem=Int32)[out_at] = oi

    @flyc.jit
    def launch(
        x: fx.Int64,
        bias: fx.Int64,
        out_w: fx.Int64,
        out_i: fx.Int64,
        nvr: fx.Int64,
        x_stride: Int32,
        out_stride: Int32,
        scale: Float32,
        rows: Int32,
        stream: fx.Stream,
    ):
        sqrtsoftplus_topk_gfx1250_kernel(
            x, bias, out_w, out_i, nvr, x_stride, out_stride, scale
        ).launch(grid=(rows, 1, 1), block=(WAVE, 1, 1), stream=stream)

    launch.func.__name__ = f"launch_{name}"
    return launch
